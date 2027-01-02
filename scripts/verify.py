#!/usr/bin/env python3
"""Cross-platform real-model & hardware verification runner for Aila (stdlib only).

Decoupled from `scripts/aila.py` (which owns builds, Portable CI, unit tests, and
fake-worker server suites), `scripts/verify.py` is the unified entry point for
real-model GPU verification across all Aila model families:
  - qwen3, qwen35, qwen4_exp, muse_glimmer, mistral_large5, dory2, dflash2, voxcpm2, yolo26

Verification tiers (`--tier`):
  - fast   : zero-weight GPU operator / synthetic model tests for the selected family
  - real   : real-model C++ module/tolerance/session checks + deterministic CLI smoke
  - server : real-model AilaServer HTTP/SSE single-stream vs continuous-batching parity
  - bench  : real-model prefill & decode throughput measurement (`Aila --bench`)
  - all    : fast -> real -> server -> bench
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import dataclasses
import http.client
import json
import os
import platform
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
IS_WIN = platform.system() == "Windows"
DEFAULT_MANIFEST_NAME = ".aila-models.local.json"

STANDARD_GPU_ENV_DEFAULTS: dict[str, str] = {
    "UR_L0_USE_COPY_ENGINE": "1",
    "SYCL_PI_LEVEL_ZERO_USE_COPY_ENGINE": "1",
    "UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0",
    "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS": "0",
    "SYCL_UR_USE_LEVEL_ZERO_V2": "0",
    "UR_L0_BATCH_SIZE": "64",
    "SYCL_PI_LEVEL_ZERO_BATCH_SIZE": "64",
}

DEFAULT_SMOKE_PROMPTS: tuple[str, ...] = (
    "Reply with a single short sentence explaining what 2 + 2 equals.",
    "Name three primary colors in one short sentence.",
    "Give a one-sentence definition of a prime number.",
    "Write one short sentence describing what a compiler does.",
)


@dataclasses.dataclass(frozen=True)
class FamilySpec:
    name: str
    modality: str  # "llm", "speculative", "tts", "vision"
    env_vars: tuple[str, ...]
    default_context: int
    default_batch: int
    supports_server_batch: bool
    fast_targets: tuple[str, ...]
    real_targets: tuple[str, ...]
    default_bench_pp: int = 512
    default_bench_tg: int = 64


FAMILY_SPECS: dict[str, FamilySpec] = {
    "qwen3": FamilySpec(
        name="qwen3",
        modality="llm",
        env_vars=("AILA_QWEN3_TEST_MODEL", "AILA_QWEN3_MODEL_DIR"),
        default_context=2048,
        default_batch=2,
        supports_server_batch=True,
        fast_targets=(
            "AilaSessionBatchTests",
            "AilaBatchSlotManagerTests",
            "AilaBnb4BitLinearKernelTests",
        ),
        real_targets=("Aila", "AilaQwen3SessionTests"),
    ),
    "qwen35": FamilySpec(
        name="qwen35",
        modality="llm",
        env_vars=("AILA_QWEN35_TEST_MODEL", "AILA_QWEN35_MODEL_DIR"),
        default_context=2048,
        default_batch=2,
        supports_server_batch=True,
        fast_targets=(
            "AilaSessionBatchTests",
            "AilaGdnChunkTests",
            "AilaQwen35VisionWeightsTests",
            "AilaBnb4BitLinearKernelTests",
        ),
        real_targets=("Aila", "AilaQwen35SessionTests"),
    ),
    "qwen4_exp": FamilySpec(
        name="qwen4_exp",
        modality="llm",
        env_vars=("AILA_QWEN4EXP_MODEL_DIR",),
        default_context=2048,
        default_batch=2,
        supports_server_batch=True,
        fast_targets=(
            "AilaBnb4BitLinearKernelTests",
            "AilaGdnChunkTests",
            "AilaMoeExpertXmxTests",
            "AilaQwen4ExpHostArenaTests",
            "AilaQwen4ExpArenaVerifyTests",
            "AilaQwen4ExpExpertReaderTests",
        ),
        real_targets=("Aila", "AilaQwen4ExpModuleTests", "AilaQwen4ExpToleranceTests"),
        default_bench_pp=2048,
        default_bench_tg=64,
    ),
    "muse_glimmer": FamilySpec(
        name="muse_glimmer",
        modality="llm",
        env_vars=("AILA_MUSE_GLIMMER_MODEL_DIR",),
        default_context=4096,  # sliding_window=2048 requires kv_cap >= 2048
        default_batch=2,
        supports_server_batch=True,
        fast_targets=("AilaMuseGlimmerTests", "AilaMuseGlimmerW4A8PrefillTests"),
        real_targets=("Aila", "AilaMuseGlimmerTests"),
    ),
    "mistral_large5": FamilySpec(
        name="mistral_large5",
        modality="llm",
        env_vars=("AILA_MISTRAL_LARGE5_MODEL_DIR",),
        default_context=2048,
        default_batch=1,
        supports_server_batch=False,
        fast_targets=("AilaMistralLarge5Tests",),
        real_targets=("Aila", "AilaMistralLarge5Tests"),
    ),
    "dory2": FamilySpec(
        name="dory2",
        modality="llm",
        env_vars=("AILA_DORY2_MODEL_DIR",),
        default_context=2048,
        default_batch=1,
        supports_server_batch=False,
        fast_targets=("AilaSessionMemoryTests",),
        real_targets=("Aila",),
    ),
    "dflash2": FamilySpec(
        name="dflash2",
        modality="speculative",
        env_vars=("AILA_DFLASH2_Q4_MODEL_DIR", "AILA_DFLASH2_Q35_MODEL_DIR", "AILA_DFLASH2_MODEL"),
        default_context=2048,
        default_batch=1,
        supports_server_batch=False,
        fast_targets=("AilaDFlash2DraftTests",),
        real_targets=("AilaDFlash2Qwen4E2ETests", "AilaDFlash2Qwen35E2ETests"),
    ),
    "voxcpm2": FamilySpec(
        name="voxcpm2",
        modality="tts",
        env_vars=("AILA_VOXCPM2_MODEL_DIR",),
        default_context=2048,
        default_batch=1,
        supports_server_batch=False,
        fast_targets=("AilaConvOpsKernelTests",),
        real_targets=("Aila",),
    ),
    "yolo26": FamilySpec(
        name="yolo26",
        modality="vision",
        env_vars=("AILA_YOLO26_MODEL_DIR",),
        default_context=0,
        default_batch=1,
        supports_server_batch=False,
        fast_targets=("AilaYolo26ModelSpecTests",),
        real_targets=("Aila",),
    ),
}


@dataclasses.dataclass
class VerificationStep:
    name: str
    family: str
    tier: str
    kind: str  # "exec", "cli_smoke", "server_batch", "bench", "voxcpm2_smoke", "yolo26_smoke"
    cmd: list[str] = dataclasses.field(default_factory=list)
    env_overrides: dict[str, str] = dataclasses.field(default_factory=dict)
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class StepResult:
    name: str
    family: str
    tier: str
    status: str  # "PASS", "FAIL", "SKIP", "DRY_RUN"
    seconds: float
    detail: str = ""
    metrics: dict[str, Any] = dataclasses.field(default_factory=dict)


def exe_name(base: str, is_win: bool = IS_WIN) -> str:
    return f"{base}.exe" if is_win else base


def default_build_dir(profile: str = "release", is_win: bool = IS_WIN) -> str:
    if is_win:
        return {
            "dev": "build-dev",
            "dev-aot": "build-aot",
            "release": "build-release",
        }[profile]
    return {
        "dev": "build-dg2",
        "dev-aot": "build-dg2",
        "release": "build-dg2-release",
    }[profile]


def resolve_repo_path(raw: str | Path, repo_root: Path = REPO_ROOT) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return (repo_root / p).resolve()


def resolve_server_dir(
    build_dir: Path,
    explicit_server_dir: str | None,
    repo_root: Path = REPO_ROOT,
) -> Path:
    if explicit_server_dir:
        return resolve_repo_path(explicit_server_dir, repo_root)
    sibling = build_dir.parent / f"{build_dir.name}-server"
    if sibling.is_dir():
        return sibling
    return repo_root / "build-server"


def _strip_diagnostic_env(env: dict[str, str]) -> list[str]:
    """Remove diagnostic/tracing env vars that distort production timing measurements."""
    cleared: list[str] = []
    diag_q4e_parts = ("DIAGNOSTIC", "TRACE", "WORK_SUMMARY", "PROFILE_COMPONENTS", "HISTOGRAM")
    diag_exact = {
        "AILA_SERVER_WORKER_LOG",
        "DNNL_VERBOSE",
        "ONEDNN_VERBOSE",
        "SYCL_PI_TRACE",
        "UR_LOG_LEVEL",
    }
    for key in list(env):
        if (
            key.startswith(("AILA_DEBUG_", "AILA_PROFILE_"))
            or (key.startswith("AILA_Q4E_") and any(part in key for part in diag_q4e_parts))
            or key in diag_exact
        ):
            cleared.append(key)
            env.pop(key, None)
    return sorted(cleared)


def build_gpu_env(
    base_env: dict[str, str] | None = None,
    gpu_mask: str | None = None,
    extra_env: dict[str, str] | None = None,
    *,
    production_timing: bool = False,
) -> dict[str, str]:
    """Build sanitized SYCL / Level Zero environment for real-GPU verification.

    - Forces SYCL_CACHE_PERSISTENT=0 unless AILA_KEEP_SYCL_CACHE_PERSISTENT=1.
    - Applies standard Level Zero Copy Engine and command-list defaults.
    - Never silently disables default warmup (rejects AILA_INIT_WARMUP=0 from env).
    - Optionally strips diagnostic/trace env vars when production_timing=True.
    """
    env = dict(os.environ if base_env is None else base_env)
    if production_timing:
        _strip_diagnostic_env(env)
    if env.get("AILA_KEEP_SYCL_CACHE_PERSISTENT") != "1":
        env["SYCL_CACHE_PERSISTENT"] = "0"
    for k, v in STANDARD_GPU_ENV_DEFAULTS.items():
        env[k] = v
    if env.get("AILA_INIT_WARMUP") in ("0", "false", "FALSE"):
        env.pop("AILA_INIT_WARMUP", None)
    if gpu_mask:
        env["ZE_AFFINITY_MASK"] = gpu_mask
    if extra_env:
        for k, v in extra_env.items():
            if k == "AILA_INIT_WARMUP" and v in ("0", "false", "FALSE"):
                raise ValueError("Refusing to disable default warmup (AILA_INIT_WARMUP=0) in real-GPU verification.")
            env[k] = v
    return env


def parse_int_list(values: list[str] | list[int] | None) -> list[int]:
    """Parse comma-separated or repeated positive integer CLI arguments."""
    if not values:
        return []
    parsed: list[int] = []
    for item in values:
        for token in str(item).split(","):
            tok = token.strip()
            if not tok:
                continue
            val = int(tok)
            if val <= 0:
                raise ValueError(f"Expected positive integer, got: {tok}")
            parsed.append(val)
    return parsed


def parse_env_overrides(entries: list[str] | None) -> dict[str, str]:
    """Parse repeated KEY=VALUE CLI arguments into an environment override dict."""
    overrides: dict[str, str] = {}
    for raw in entries or []:
        if "=" not in raw:
            raise ValueError(f"Invalid --env value (expected KEY=VALUE): {raw}")
        k, v = raw.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Empty environment variable name in --env: {raw}")
        overrides[k] = v
    return overrides


def infer_model_family(model_dir: Path) -> str | None:
    """Infer canonical Aila verification family from a model directory."""
    if not model_dir.exists() or not model_dir.is_dir():
        return None

    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            cfg = {}
        if isinstance(cfg, dict):
            archs = cfg.get("architectures") or []
            arch_str = " ".join(str(a) for a in archs).lower() if isinstance(archs, list) else str(archs).lower()
            mt = str(cfg.get("model_type") or "").lower()
            tcfg = cfg.get("text_config")
            tmt = str(tcfg.get("model_type") or "").lower() if isinstance(tcfg, dict) else ""

            # Check DFlash2 draft models BEFORE qwen3 because DFlash2 configs reuse model_type="qwen3".
            if "dflash2" in arch_str or "dflash2" in mt:
                return "dflash2"
            if "qwen4" in mt or "qwen4" in tmt or "qwen4" in arch_str:
                return "qwen4_exp"
            if "muse_glimmer" in mt or "muse_glimmer" in tmt or "museglimmer" in arch_str:
                return "muse_glimmer"
            if "mistral_large5" in mt or "mistral_large5" in tmt or "mistrallarge5" in arch_str:
                return "mistral_large5"
            if "dory2" in mt or "dory2" in tmt or "dory2" in arch_str:
                return "dory2"
            if mt.startswith("qwen3_5") or tmt.startswith("qwen3_5") or "qwen3_5" in arch_str:
                return "qwen35"
            if mt == "qwen3" or tmt == "qwen3" or "qwen3forcausallm" in arch_str:
                return "qwen3"
            if "yolo26" in mt or "yolo" in mt or "yolo26" in arch_str:
                return "yolo26"
            if any(k in cfg for k in ("dit_config", "audiovae", "lm_config")) and (
                (model_dir / "audiovae.pth").is_file() or "voxcpm" in model_dir.name.lower()
            ):
                return "voxcpm2"

    # File-based fallbacks when config.json omits model_type (e.g., VoxCPM2 or YOLO26).
    # Require config.json or model.safetensors alongside VAE weights so VAE-only sidecar dirs
    # (e.g., VoxCPM2-aila) are not misidentified as standalone runnable model directories.
    has_vox_vae = (model_dir / "audiovae.pth").is_file() or (model_dir / "vae_f32.safetensors").is_file()
    if has_vox_vae and ((model_dir / "config.json").is_file() or (model_dir / "model.safetensors").is_file()):
        return "voxcpm2"
    if any("yolo" in p.name.lower() for p in model_dir.glob("*.safetensors")):
        return "yolo26"
    return None


def infer_model_quant(model_dir: Path | None) -> str:
    """Classify model weight storage format: 'int4sym', 'mlx', 'bnb_nf4', or 'dense'."""
    if model_dir is None or not model_dir.is_dir():
        return "dense"
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return "dense"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return "dense"
    if not isinstance(cfg, dict):
        return "dense"

    qc = cfg.get("quantization_config")
    if isinstance(qc, dict):
        qm = str(qc.get("quant_method") or "").lower()
        qt = str(qc.get("quant_type") or qc.get("bnb_4bit_quant_type") or "").lower()
        if "int4sym" in qm or "int4sym" in qt:
            return "int4sym"
        if qm == "bitsandbytes" or qt == "nf4":
            return "bnb_nf4"
        if "group_size" in qc and "bits" in qc:
            return "mlx"
    if isinstance(cfg.get("quantization"), dict):
        return "mlx"
    return "dense"


def load_models_manifest(manifest_path: Path | None, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    path = manifest_path or (repo_root / DEFAULT_MANIFEST_NAME)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Models manifest {path} must be a JSON object")
    return raw


def resolve_model_dir(
    family: str,
    explicit_model: str | None,
    manifest: dict[str, Any],
    env: dict[str, str],
) -> Path | None:
    if explicit_model:
        return Path(explicit_model).expanduser().resolve()
    spec = FAMILY_SPECS[family]
    for var in spec.env_vars:
        val = env.get(var, "").strip()
        if val:
            return Path(val).expanduser().resolve()
    models_map = manifest.get("models") if isinstance(manifest.get("models"), dict) else manifest
    if isinstance(models_map, dict):
        entry = models_map.get(family)
        if isinstance(entry, str) and entry.strip():
            return Path(entry).expanduser().resolve()
        if isinstance(entry, dict) and isinstance(entry.get("path"), str) and entry["path"].strip():
            return Path(entry["path"]).expanduser().resolve()
    return None


def scan_model_directories(scan_roots: list[Path]) -> dict[str, list[Path]]:
    discovered: dict[str, list[Path]] = {k: [] for k in FAMILY_SPECS}
    for root in scan_roots:
        if not root.is_dir():
            continue
        direct = infer_model_family(root)
        if direct:
            discovered[direct].append(root)
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            fam = infer_model_family(child)
            if fam:
                discovered[fam].append(child)
    return discovered


def required_build_targets(families: list[str], tier: str) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        if name not in seen:
            seen.add(name)
            targets.append(name)

    for fam in families:
        spec = FAMILY_SPECS[fam]
        if tier in ("fast", "all"):
            for t in spec.fast_targets:
                add(t)
        if tier in ("real", "all"):
            for t in spec.real_targets:
                add(t)
        if tier in ("server", "all") and spec.modality == "llm":
            add("AilaWorker")
        if tier in ("bench", "all") and spec.modality == "llm":
            add("Aila")
    return targets


def plan_steps(
    family: str,
    tier: str,
    build_dir: Path,
    server_dir: Path,
    model_dir: Path | None,
    *,
    target_model_dir: Path | None = None,
    context: int | None = None,
    batch: int | None = None,
    decode_batch_size: int | None = None,
    max_tokens: int = 32,
    bench_pp: int | None = None,
    bench_tg: int | None = None,
    bench_iters: int = 1,
    bench_warmup: int = 1,
    prefill_ladder: list[int] | None = None,
    prefill_chunk: int | None = None,
    decode_ladder: list[int] | None = None,
    decode_profile: bool = False,
    context_probe: list[int] | None = None,
    cancel_recover: bool = False,
    skip_parity: bool = False,
    pp_devices: str | None = None,
    pp_split: str | None = None,
    pp_prefill_micro_chunk: int | None = None,
    dflash2_model: Path | None = None,
    dflash2_quant: str | None = None,
    kvqsa_model: Path | None = None,
    kvqsa_topk: int | None = None,
    vision: bool = False,
    vision_image: Path | None = None,
    skip_heavy_tolerance: bool = False,
    is_win: bool = IS_WIN,
) -> list[VerificationStep]:
    spec = FAMILY_SPECS[family]
    steps: list[VerificationStep] = []
    eff_context = context if context is not None else spec.default_context
    eff_batch = batch if batch is not None else spec.default_batch

    def bin_path(name: str, directory: Path = build_dir) -> str:
        return str(directory / exe_name(name, is_win))

    shared_cli_args: list[str] = []
    if pp_devices:
        shared_cli_args += ["--pp-devices", pp_devices]
    if pp_split:
        shared_cli_args += ["--pp-split", pp_split]
    if pp_prefill_micro_chunk is not None:
        shared_cli_args += ["--pp-prefill-micro-chunk", str(pp_prefill_micro_chunk)]
    if dflash2_model is not None:
        shared_cli_args += ["--dflash2-model", str(dflash2_model)]
    if dflash2_quant:
        shared_cli_args += ["--dflash2-quant", dflash2_quant]

    shared_env_overrides: dict[str, str] = {}
    if prefill_chunk is not None:
        shared_env_overrides["AILA_Q35_PREFILL_CHUNK"] = str(prefill_chunk)
    if kvqsa_model is not None:
        shared_env_overrides["AILA_MUSE_KVQSA_MODEL"] = str(kvqsa_model)
        shared_env_overrides["AILA_MUSE_KVQSA_PREFILL"] = "1"
        if kvqsa_topk is not None:
            shared_env_overrides["AILA_MUSE_KVQSA_TOPK"] = str(kvqsa_topk)
    if vision or vision_image is not None:
        shared_env_overrides["AILA_MUSE_VISION"] = "1"

    if tier in ("fast", "all"):
        for tgt in spec.fast_targets:
            args = ["--all"] if tgt == "AilaGdnChunkTests" else []
            steps.append(VerificationStep(
                name=f"{family}:fast:{tgt}",
                family=family,
                tier="fast",
                kind="exec",
                cmd=[bin_path(tgt), *args],
            ))

    if tier in ("real", "all"):
        if model_dir is None:
            raise ValueError(
                f"Real-model tier for '{family}' requires a model directory. "
                f"Pass --model <path>, set {' or '.join(spec.env_vars)}, or configure {DEFAULT_MANIFEST_NAME}."
            )
        mstr = str(model_dir)
        quant = infer_model_quant(model_dir)
        if family == "qwen4_exp":
            steps.append(VerificationStep(
                name="qwen4_exp:real:AilaQwen4ExpModuleTests",
                family=family,
                tier="real",
                kind="exec",
                cmd=[bin_path("AilaQwen4ExpModuleTests"), "--real-model"],
                env_overrides={"AILA_QWEN4EXP_MODEL_DIR": mstr},
            ))
            if not skip_heavy_tolerance and quant != "mlx":
                steps.append(VerificationStep(
                    name="qwen4_exp:real:AilaQwen4ExpToleranceTests(--model)",
                    family=family,
                    tier="real",
                    kind="exec",
                    cmd=[bin_path("AilaQwen4ExpToleranceTests"), "--model", mstr],
                ))
                steps.append(VerificationStep(
                    name="qwen4_exp:real:AilaQwen4ExpToleranceTests(--preset-model)",
                    family=family,
                    tier="real",
                    kind="exec",
                    cmd=[bin_path("AilaQwen4ExpToleranceTests"), "--preset-model", mstr],
                ))
        elif family == "muse_glimmer":
            if quant not in ("int4sym", "bnb_nf4"):
                steps.append(VerificationStep(
                    name="muse_glimmer:real:AilaMuseGlimmerTests",
                    family=family,
                    tier="real",
                    kind="exec",
                    cmd=[bin_path("AilaMuseGlimmerTests"), "--real-only", "--model", mstr],
                ))
        elif family == "mistral_large5":
            steps.append(VerificationStep(
                name="mistral_large5:real:AilaMistralLarge5Tests",
                family=family,
                tier="real",
                kind="exec",
                cmd=[bin_path("AilaMistralLarge5Tests"), "--real-only", "--model", mstr],
            ))
        elif family == "qwen3":
            # Qwen3SessionTests loads via LoadedModel::LoadQwen3Nf4 only; dense/MLX models use CLI/Server/Bench.
            if quant == "bnb_nf4":
                steps.append(VerificationStep(
                    name="qwen3:real:AilaQwen3SessionTests",
                    family=family,
                    tier="real",
                    kind="exec",
                    cmd=[bin_path("AilaQwen3SessionTests"), "--model", mstr],
                ))
        elif family == "qwen35":
            # Qwen35SessionTests defaults to NF4 and requires --storage bf16 for dense checkpoints; MLX uses CLI/Server/Bench.
            if quant in ("bnb_nf4", "dense"):
                storage_args = ["--storage", "bf16"] if quant == "dense" else ["--storage", "nf4"]
                steps.append(VerificationStep(
                    name="qwen35:real:AilaQwen35SessionTests",
                    family=family,
                    tier="real",
                    kind="exec",
                    cmd=[bin_path("AilaQwen35SessionTests"), "--model", mstr, *storage_args],
                ))
        elif family == "dflash2":
            if target_model_dir is None:
                raise ValueError(
                    "Real-model tier for 'dflash2' requires --target-model <path> "
                    "(or AILA_QWEN4EXP_MODEL_DIR / AILA_QWEN35_MODEL_DIR)."
                )
            tfam = infer_model_family(target_model_dir) or "qwen4_exp"
            e2e_bin = "AilaDFlash2Qwen35E2ETests" if tfam == "qwen35" else "AilaDFlash2Qwen4E2ETests"
            steps.append(VerificationStep(
                name=f"dflash2:real:{e2e_bin}",
                family=family,
                tier="real",
                kind="exec",
                cmd=[
                    bin_path(e2e_bin),
                    "--target-model", str(target_model_dir),
                    "--draft-model", mstr,
                ],
            ))

        # Modality-specific CLI end-to-end smoke
        if spec.modality == "llm":
            steps.append(VerificationStep(
                name=f"{family}:real:cli_smoke",
                family=family,
                tier="real",
                kind="cli_smoke",
                cmd=[
                    bin_path("Aila"),
                    "--model", mstr,
                    "--max-seq", str(eff_context),
                    "--greedy",
                    "--max-new-tokens", str(max_tokens),
                    "--chat-output-json",
                    *shared_cli_args,
                ],
                env_overrides=dict(shared_env_overrides),
                meta={"model": mstr, "context": eff_context, "max_tokens": max_tokens},
            ))
            if vision or vision_image is not None:
                steps.append(VerificationStep(
                    name=f"{family}:real:cli_vision_smoke",
                    family=family,
                    tier="real",
                    kind="cli_vision_smoke",
                    cmd=[
                        bin_path("Aila"),
                        "--model", mstr,
                        "--max-seq", str(eff_context),
                        "--greedy",
                        "--max-new-tokens", str(max_tokens),
                        "--chat-output-json",
                        *shared_cli_args,
                    ],
                    env_overrides=dict(shared_env_overrides),
                    meta={
                        "model": mstr,
                        "context": eff_context,
                        "max_tokens": max_tokens,
                        "vision_image": str(vision_image) if vision_image is not None else "",
                    },
                ))
        elif family == "voxcpm2":
            steps.append(VerificationStep(
                name="voxcpm2:real:cli_tts_smoke",
                family=family,
                tier="real",
                kind="voxcpm2_smoke",
                cmd=[bin_path("Aila"), "--model", mstr],
                meta={"model": mstr},
            ))
        elif family == "yolo26":
            steps.append(VerificationStep(
                name="yolo26:real:cli_detect_smoke",
                family=family,
                tier="real",
                kind="yolo26_smoke",
                cmd=[bin_path("Aila"), "--model", mstr],
                meta={"model": mstr},
            ))

    if tier in ("server", "all") and spec.modality == "llm":
        if model_dir is None:
            raise ValueError(
                f"Server tier for '{family}' requires a model directory. "
                f"Pass --model <path> or set {' or '.join(spec.env_vars)}."
            )
        clamped_batch = max(1, min(16, eff_batch))
        eff_decode_batch = (
            max(1, min(clamped_batch, decode_batch_size))
            if decode_batch_size is not None
            else (clamped_batch if spec.supports_server_batch else 1)
        )
        srv_context = eff_context
        if context_probe:
            srv_context = max(srv_context, max(context_probe) + max_tokens + 512)
        steps.append(VerificationStep(
            name=f"{family}:server:http_batch(B={clamped_batch})",
            family=family,
            tier="server",
            kind="server_batch",
            env_overrides=dict(shared_env_overrides),
            meta={
                "server_bin": bin_path("AilaServer", server_dir),
                "worker_bin": bin_path("AilaWorker", build_dir),
                "model": str(model_dir),
                "context": srv_context,
                "batch": clamped_batch,
                "decode_batch_size": eff_decode_batch,
                "max_tokens": max_tokens,
                "supports_server_batch": spec.supports_server_batch,
                "skip_parity": bool(skip_parity or dflash2_model is not None),
                "extra_server_args": list(shared_cli_args),
                "context_probe": list(context_probe or []),
                "cancel_recover": bool(cancel_recover),
                "prefill_chunk": prefill_chunk,
            },
        ))

    if tier in ("bench", "all") and spec.modality == "llm":
        if model_dir is None:
            raise ValueError(
                f"Bench tier for '{family}' requires a model directory. "
                f"Pass --model <path> or set {' or '.join(spec.env_vars)}."
            )
        if prefill_ladder:
            ladder_ctx = max(eff_context, max(prefill_ladder) + 512)
            steps.append(VerificationStep(
                name=f"{family}:bench:prefill_ladder({','.join(str(x) for x in prefill_ladder)})",
                family=family,
                tier="bench",
                kind="prefill_ladder",
                cmd=[bin_path("Aila"), "--model", str(model_dir), "--max-seq", str(ladder_ctx), *shared_cli_args],
                env_overrides=dict(shared_env_overrides),
                meta={"tokens": list(prefill_ladder), "context": ladder_ctx, "prefill_chunk": prefill_chunk},
            ))
        if decode_ladder:
            ladder_ctx = max(eff_context, max(decode_ladder) + 512)
            dec_env = dict(shared_env_overrides)
            if decode_profile or family == "qwen4_exp":
                dec_env["AILA_Q4E_WORK_SUMMARY"] = "1"
            steps.append(VerificationStep(
                name=f"{family}:bench:decode_ladder({','.join(str(x) for x in decode_ladder)})",
                family=family,
                tier="bench",
                kind="decode_ladder",
                cmd=[bin_path("Aila"), "--model", str(model_dir), "--max-seq", str(ladder_ctx), *shared_cli_args],
                env_overrides=dec_env,
                meta={"max_tokens_list": list(decode_ladder), "context": ladder_ctx, "decode_profile": bool(decode_profile or family == "qwen4_exp")},
            ))
        if not prefill_ladder and not decode_ladder:
            pp = bench_pp if bench_pp is not None else spec.default_bench_pp
            tg = bench_tg if bench_tg is not None else spec.default_bench_tg
            bench_ctx = max(eff_context, pp + tg + 64)
            steps.append(VerificationStep(
                name=f"{family}:bench:pp{pp}_tg{tg}",
                family=family,
                tier="bench",
                kind="bench",
                cmd=[
                    bin_path("Aila"),
                    "--model", str(model_dir),
                    "--max-seq", str(bench_ctx),
                    "--bench",
                    "--bench-pp", str(pp),
                    "--bench-tg", str(tg),
                    "--bench-iters", str(bench_iters),
                    "--bench-warmup", str(bench_warmup),
                    "--bench-greedy",
                    *shared_cli_args,
                ],
                env_overrides=dict(shared_env_overrides),
                meta={"pp": pp, "tg": tg, "context": bench_ctx},
            ))

    return steps


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tail_text(path: Path, max_lines: int = 35) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def is_health_ready(status_code: int, body: dict[str, Any]) -> bool:
    if status_code != 200 or not isinstance(body, dict):
        return False
    if body.get("ready") is True:
        return True
    state = str(body.get("status") or "").lower()
    return state in ("ok", "degraded") and not bool(body.get("initializing"))


def _http_json(
    opener: urllib.request.OpenerDirector,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with opener.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = {"raw": body}
        return exc.code, parsed


def _run_cli_smoke(step: VerificationStep, env: dict[str, str], artifact_dir: Path) -> StepResult:
    t0 = time.monotonic()
    exe = Path(step.cmd[0])
    if not exe.is_file():
        return StepResult(step.name, step.family, step.tier, "FAIL", 0.0, f"Missing executable: {exe}")

    msg_file = artifact_dir / f"{step.family}_smoke_messages.json"
    msg_file.write_text(
        json.dumps([{"role": "user", "content": DEFAULT_SMOKE_PROMPTS[0]}], ensure_ascii=False),
        encoding="utf-8",
    )
    cmd = [*step.cmd, "--messages-json", str(msg_file)]
    print(f"[verify.py] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-25:])
        return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, f"exit={proc.returncode}\n{tail}")

    # Parse last JSON object printed by --chat-output-json
    parsed = None
    for line in reversed(proc.stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                break
            except ValueError:
                continue
    if not isinstance(parsed, dict):
        return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, "No JSON payload found in --chat-output-json output")

    text = str(parsed.get("content") or parsed.get("text") or parsed.get("reasoning_content") or "").strip()
    if not text:
        return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, f"Empty assistant output: {parsed}")
    return StepResult(
        step.name,
        step.family,
        step.tier,
        "PASS",
        elapsed,
        f"ok ({len(text)} chars)",
        metrics={"output_chars": len(text), "preview": text[:80]},
    )


def _write_red_circle_bmp(path: Path, width: int = 256, height: int = 256) -> None:
    """Write a 24-bit BGR BMP with a red background and centered white circle for vision smoke tests."""
    row_stride = (width * 3 + 3) & ~3
    pixel_bytes = row_stride * height
    file_size = 14 + 40 + pixel_bytes
    file_header = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, 54)
    info_header = struct.pack("<IIIHHIIIIII", 40, width, height, 1, 24, 0, pixel_bytes, 2835, 2835, 0, 0)
    cx, cy = width / 2.0, height / 2.0
    r2 = (min(width, height) * 0.28) ** 2
    buf = bytearray()
    pad = bytes(row_stride - width * 3)
    for y in range(height):
        dy = y - cy
        for x in range(width):
            dx = x - cx
            if dx * dx + dy * dy <= r2:
                buf.extend((255, 255, 255))  # white (BGR)
            else:
                buf.extend((20, 20, 220))    # red (BGR)
        buf.extend(pad)
    path.write_bytes(file_header + info_header + bytes(buf))


def _run_cli_vision_smoke(step: VerificationStep, env: dict[str, str], artifact_dir: Path) -> StepResult:
    t0 = time.monotonic()
    exe = Path(step.cmd[0])
    if not exe.is_file():
        return StepResult(step.name, step.family, step.tier, "FAIL", 0.0, f"Missing executable: {exe}")

    img_raw = str(step.meta.get("vision_image") or "").strip()
    if img_raw:
        img_path = Path(img_raw).expanduser().resolve()
        if not img_path.is_file():
            return StepResult(step.name, step.family, step.tier, "FAIL", 0.0, f"Missing vision image: {img_path}")
    else:
        img_path = artifact_dir / f"{step.family}_vision_red_circle.bmp"
        _write_red_circle_bmp(img_path, 256, 256)

    msg_file = artifact_dir / f"{step.family}_vision_messages.json"
    payload = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": str(img_path)}},
                {"type": "text", "text": "Briefly describe the background color and shape in this image."},
            ],
        }
    ]
    msg_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    cmd = [*step.cmd, "--messages-json", str(msg_file)]
    print(f"[verify.py] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-25:])
        return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, f"exit={proc.returncode}\n{tail}")

    parsed = None
    for line in reversed(proc.stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                break
            except ValueError:
                continue
    if not isinstance(parsed, dict):
        return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, "No JSON payload found in --chat-output-json output")

    text_out = str(parsed.get("content") or parsed.get("text") or parsed.get("reasoning_content") or "").strip()
    if not text_out:
        return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, f"Empty vision assistant output: {parsed}")
    return StepResult(
        step.name,
        step.family,
        step.tier,
        "PASS",
        elapsed,
        f"vision ok ({len(text_out)} chars)",
        metrics={"output_chars": len(text_out), "image": str(img_path), "preview": text_out[:100]},
    )


def _run_voxcpm2_smoke(step: VerificationStep, env: dict[str, str], artifact_dir: Path) -> StepResult:
    t0 = time.monotonic()
    exe = Path(step.cmd[0])
    if not exe.is_file():
        return StepResult(step.name, step.family, step.tier, "FAIL", 0.0, f"Missing executable: {exe}")

    out_wav = artifact_dir / "voxcpm2_smoke.wav"
    cmd = [
        *step.cmd,
        "--synthesize", "Hello from Aila verification.",
        "--output-wav", str(out_wav),
        "--seed", "42",
    ]
    print(f"[verify.py] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-25:])
        return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, f"exit={proc.returncode}\n{tail}")
    if not out_wav.is_file() or out_wav.stat().st_size <= 44:
        return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, f"Missing or empty WAV: {out_wav}")
    hdr = out_wav.read_bytes()[:12]
    if hdr[:4] != b"RIFF" or hdr[8:12] != b"WAVE":
        return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, "Output file is not a valid RIFF/WAVE file")
    size = out_wav.stat().st_size
    return StepResult(step.name, step.family, step.tier, "PASS", elapsed, f"WAV ok ({size} bytes)", metrics={"wav_bytes": size})


def _write_synthetic_bmp(path: Path, width: int = 64, height: int = 64) -> None:
    """Write a valid uncompressed 24-bit BGR BMP decodable by Windows WIC and standard decoders."""
    row_stride = (width * 3 + 3) & ~3
    pixel_bytes = row_stride * height
    file_size = 14 + 40 + pixel_bytes
    file_header = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, 54)
    info_header = struct.pack("<IIIHHIIIIII", 40, width, height, 1, 24, 0, pixel_bytes, 2835, 2835, 0, 0)
    row = (bytes([192, 64, 128]) * width) + bytes(row_stride - width * 3)
    path.write_bytes(file_header + info_header + row * height)


def _run_yolo26_smoke(step: VerificationStep, env: dict[str, str], artifact_dir: Path) -> StepResult:
    t0 = time.monotonic()
    if not IS_WIN:
        return StepResult(
            step.name,
            step.family,
            step.tier,
            "FAIL",
            0.0,
            "YOLO26 --detect file decoding requires Windows WIC (unsupported on non-Windows hosts)",
        )
    exe = Path(step.cmd[0])
    if not exe.is_file():
        return StepResult(step.name, step.family, step.tier, "FAIL", 0.0, f"Missing executable: {exe}")

    bmp_path = artifact_dir / "yolo26_synthetic_64x64.bmp"
    _write_synthetic_bmp(bmp_path, 64, 64)
    cmd = [*step.cmd, "--detect", str(bmp_path)]
    print(f"[verify.py] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-25:])
        return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, f"exit={proc.returncode}\n{tail}")
    return StepResult(step.name, step.family, step.tier, "PASS", elapsed, "YOLO26 detect smoke ok")


def _run_server_batch(step: VerificationStep, env: dict[str, str], artifact_dir: Path) -> StepResult:
    t0 = time.monotonic()
    m = step.meta
    server_bin = Path(m["server_bin"])
    worker_bin = Path(m["worker_bin"])
    for label, path in (("AilaServer", server_bin), ("AilaWorker", worker_bin)):
        if not path.is_file():
            return StepResult(step.name, step.family, step.tier, "FAIL", 0.0, f"Missing {label}: {path}")

    port = _pick_free_port()
    batch = int(m["batch"])
    context = int(m["context"])
    max_tokens = int(m["max_tokens"])

    srv_dir = artifact_dir / f"{step.family}_server"
    srv_dir.mkdir(parents=True, exist_ok=True)
    stdout_log = srv_dir / "stdout.log"
    stderr_log = srv_dir / "stderr.log"

    decode_batch = int(m.get("decode_batch_size") or (batch if m.get("supports_server_batch") else 1))
    cmd = [
        str(server_bin),
        "--model", m["model"],
        "--backend", "auto",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--context", str(context),
        "--sessions", str(max(batch, 1)),
        "--decode-batch-size", str(decode_batch),
        "--worker", str(worker_bin),
        "--no-webui",
    ]
    if m.get("prefill_chunk") is not None:
        cmd += ["--prefill-chunk-size", str(int(m["prefill_chunk"]))]
    cmd += [str(a) for a in (m.get("extra_server_args") or [])]
    print(f"[verify.py] $ {' '.join(cmd)}", flush=True)

    # Always bypass any system HTTP_PROXY for loopback 127.0.0.1 calls.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base_url = f"http://127.0.0.1:{port}"

    with stdout_log.open("wb") as out_f, stderr_log.open("wb") as err_f:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=out_f, stderr=err_f)
        try:
            # Poll /health until ready (large 30B-95B models + default warmup can take up to 240s).
            deadline = time.monotonic() + 300.0
            ready = False
            model_id = "default"
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    tail = _tail_text(stderr_log)
                    return StepResult(
                        step.name, step.family, step.tier, "FAIL", time.monotonic() - t0,
                        f"AilaServer exited early (rc={proc.returncode})\n{tail}",
                    )
                try:
                    code, body = _http_json(opener, f"{base_url}/health", timeout=5.0)
                    if is_health_ready(code, body):
                        ready = True
                        for key in ("model", "model_id"):
                            val = body.get(key)
                            if isinstance(val, str) and val:
                                model_id = val
                                break
                        if model_id == "default":
                            try:
                                mcode, mbody = _http_json(opener, f"{base_url}/v1/models", timeout=5.0)
                                data = mbody.get("data") if mcode == 200 and isinstance(mbody, dict) else None
                                if isinstance(data, list) and data and isinstance(data[0], dict) and data[0].get("id"):
                                    model_id = str(data[0]["id"])
                            except Exception:
                                pass
                        break
                except Exception:
                    pass
                time.sleep(0.5)

            if not ready:
                tail = _tail_text(stderr_log)
                return StepResult(
                    step.name, step.family, step.tier, "FAIL", time.monotonic() - t0,
                    f"Timed out waiting for AilaServer /health ready\n{tail}",
                )

            prompts = [DEFAULT_SMOKE_PROMPTS[i % len(DEFAULT_SMOKE_PROMPTS)] for i in range(batch)]
            skip_parity = bool(m.get("skip_parity", False))

            def send_messages(messages: list[dict[str, Any]], req_max_tokens: int = max_tokens) -> tuple[str, int, int, float]:
                t_req = time.monotonic()
                code, resp = _http_json(
                    opener,
                    f"{base_url}/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": messages,
                        "temperature": 0.0,
                        "max_tokens": req_max_tokens,
                        "stream": False,
                    },
                    timeout=360.0,
                )
                dt = time.monotonic() - t_req
                if code != 200:
                    raise RuntimeError(f"HTTP {code}: {resp}")
                choices = resp.get("choices") or []
                msg = choices[0].get("message", {}) if choices else {}
                content = str(msg.get("content") or "") + str(msg.get("reasoning_content") or "")
                usage = resp.get("usage") or {}
                prompt_toks = int(usage.get("prompt_tokens") or 0)
                comp_toks = int(usage.get("completion_tokens") or 0)
                if not content.strip() and comp_toks <= 0:
                    raise RuntimeError(f"Empty completion payload: {resp}")
                return content, prompt_toks, comp_toks, dt

            def send_one(prompt_text: str) -> tuple[str, int, float]:
                txt, _pt, toks, dt = send_messages([{"role": "user", "content": prompt_text}])
                return txt, toks, dt

            # Round 1: Serial deterministic baseline (single probe when skip_parity and batch > 1)
            baseline_texts: list[str] = []
            baseline_toks = 0
            baseline_s = 0.0
            serial_prompts = prompts[:1] if (skip_parity and batch > 1) else prompts
            for p_text in serial_prompts:
                txt, toks, dt = send_one(p_text)
                baseline_texts.append(txt)
                baseline_toks += toks
                baseline_s += dt
            single_tps = baseline_toks / baseline_s if baseline_s > 0 else 0.0

            metrics: dict[str, Any] = {
                "batch": batch,
                "decode_batch_size": decode_batch,
                "single_tok_s": round(single_tps, 2),
                "baseline_tokens": baseline_toks,
            }
            detail = f"serial={single_tps:.2f} tok/s"

            # Round 2: Concurrent batch parity / throughput check when batch > 1
            if batch > 1:
                t_conc = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
                    futs = [pool.submit(send_one, p_text) for p_text in prompts]
                    conc_results = [f.result() for f in futs]
                conc_wall = time.monotonic() - t_conc
                conc_toks = sum(r[1] for r in conc_results)
                agg_tps = conc_toks / conc_wall if conc_wall > 0 else 0.0
                speedup = (agg_tps / single_tps) if single_tps > 0 else 0.0
                metrics.update({
                    "batch_agg_tok_s": round(agg_tps, 2),
                    "batch_tokens": conc_toks,
                    "batch_wall_s": round(conc_wall, 3),
                    "speedup": round(speedup, 2),
                })
                if skip_parity:
                    detail = f"serial={single_tps:.2f} tok/s, batch(B={batch})={agg_tps:.2f} tok/s ({speedup:.2f}x)"
                else:
                    exact_matches = sum(1 for i, r in enumerate(conc_results) if r[0] == baseline_texts[i])
                    metrics["exact_parity"] = f"{exact_matches}/{batch}"
                    detail = (
                        f"serial={single_tps:.2f} tok/s, batch(B={batch})={agg_tps:.2f} tok/s "
                        f"({speedup:.2f}x), parity={exact_matches}/{batch}"
                    )
                    if exact_matches != batch:
                        return StepResult(
                            step.name, step.family, step.tier, "FAIL", time.monotonic() - t0,
                            f"Batch parity mismatch ({detail})", metrics=metrics,
                        )

            # Optional Round 3: Long-context + multi-turn prefix reuse probe
            probe_targets = [int(x) for x in (m.get("context_probe") or [])]
            if probe_targets:
                probe_rows: list[dict[str, Any]] = []
                for target_tok in probe_targets:
                    long_prompt = _build_synthetic_prompt(target_tok)
                    txt1, pt1, ct1, dt1 = send_messages([{"role": "user", "content": long_prompt}])
                    txt2, pt2, ct2, dt2 = send_messages([
                        {"role": "user", "content": long_prompt},
                        {"role": "assistant", "content": txt1},
                        {"role": "user", "content": "Summarize the topic above in one brief sentence."},
                    ])
                    probe_rows.append({
                        "target_tokens": target_tok,
                        "turn1_prompt_tokens": pt1,
                        "turn1_completion_tokens": ct1,
                        "turn1_wall_s": round(dt1, 3),
                        "turn2_prompt_tokens": pt2,
                        "turn2_completion_tokens": ct2,
                        "turn2_wall_s": round(dt2, 3),
                        "turn2_non_empty": bool(txt2.strip()),
                    })
                metrics["context_probe"] = probe_rows
                detail += f", context_probe={len(probe_rows)} ok"

            # Optional Round 4: Stream cancellation + recovery probe
            if m.get("cancel_recover"):
                body_bytes = json.dumps({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Count slowly from 1 to 200 with one number per line."}],
                    "temperature": 0.0,
                    "max_tokens": max(64, max_tokens),
                    "stream": True,
                }).encode("utf-8")
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120.0)
                first_chunk_seen = False
                try:
                    conn.request("POST", "/v1/chat/completions", body=body_bytes, headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    if resp.status != 200:
                        raise RuntimeError(f"cancel_recover stream HTTP {resp.status}")
                    while True:
                        line = resp.fp.readline()
                        if not line:
                            break
                        if line.startswith(b"data:"):
                            first_chunk_seen = True
                            break
                finally:
                    conn.close()
                rec_txt, _pt, rec_toks, rec_dt = send_messages(
                    [{"role": "user", "content": "Reply with the single word OK."}],
                    req_max_tokens=16,
                )
                metrics["cancel_recover"] = {
                    "first_chunk_seen": first_chunk_seen,
                    "recovery_tokens": rec_toks,
                    "recovery_wall_s": round(rec_dt, 3),
                    "recovery_preview": rec_txt[:40],
                }
                detail += ", cancel_recover=ok"

            return StepResult(step.name, step.family, step.tier, "PASS", time.monotonic() - t0, detail, metrics=metrics)
        except Exception as exc:
            tail = _tail_text(stderr_log)
            return StepResult(
                step.name, step.family, step.tier, "FAIL", time.monotonic() - t0,
                f"{exc}\n{tail}",
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def parse_bench_metrics(stdout: str) -> dict[str, float]:
    """Extract prefill tok/s, decode tok/s, and TTFT ms from `Aila --bench` output."""
    metrics: dict[str, float] = {}
    pp_row = re.search(r"(?m)^\s*pp\s+\d+\s+([0-9]+(?:\.[0-9]+)?)\b", stdout)
    tg_row = re.search(r"(?m)^\s*tg\s+\d+\s+([0-9]+(?:\.[0-9]+)?)\b", stdout)
    ttft_row = re.search(r"(?m)^\s*ttft\s+\d+\s+-\s+-\s+([0-9]+(?:\.[0-9]+)?)\b", stdout)
    if pp_row:
        metrics["prefill_tok_s"] = float(pp_row.group(1))
    else:
        pp_m = re.search(r"prefill[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*tok/s", stdout, re.I)
        if pp_m:
            metrics["prefill_tok_s"] = float(pp_m.group(1))
    if tg_row:
        metrics["decode_tok_s"] = float(tg_row.group(1))
    else:
        tg_m = re.search(r"decode[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*tok/s", stdout, re.I)
        if tg_m:
            metrics["decode_tok_s"] = float(tg_m.group(1))
    if ttft_row:
        metrics["ttft_ms"] = float(ttft_row.group(1))
    return metrics


_SYNTHETIC_BENCH_SENTENCE = (
    "The quick brown fox jumps over the lazy dog and then writes a long report about inference engines. "
)


def _build_synthetic_prompt(target_tokens: int) -> str:
    """Construct a deterministic repeated-sentence prompt targeting approximately `target_tokens` tokens."""
    reps = max(1, round(target_tokens / 19.3))
    return _SYNTHETIC_BENCH_SENTENCE * reps


def parse_generate_messages_metrics(output: str) -> dict[str, float]:
    """Parse `[GenerateMessages]` prompt tokens, generated tokens, and wall ms from Aila CLI logs."""
    metrics: dict[str, float] = {}
    full_m = re.search(r"Full prefill:\s*(\d+)\s*tokens", output)
    if full_m:
        metrics["prefill_tokens"] = float(int(full_m.group(1)))
    gen_matches = re.findall(
        r"\[GenerateMessages\]\s*Prompt=(\d+)\s+Generated=(\d+)\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*ms",
        output,
    )
    if gen_matches:
        p_tok, g_tok, wall_ms = gen_matches[-1]
        metrics["prompt_tokens"] = float(int(p_tok))
        metrics["generated_tokens"] = float(int(g_tok))
        metrics["wall_ms"] = float(wall_ms)
        if "prefill_tokens" not in metrics:
            metrics["prefill_tokens"] = float(int(p_tok))
    return metrics


def compute_prefill_marginal(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Compute marginal ms/token, marginal tok/s, and fixed overhead ms from first/last prefill ladder rows."""
    if len(rows) < 2:
        return {}
    a, b = rows[0], rows[-1]
    dtok = float(b["tokens"]) - float(a["tokens"])
    if dtok <= 0:
        return {}
    slope_ms = (float(b["wall_ms"]) - float(a["wall_ms"])) / dtok
    fixed_ms = float(a["wall_ms"]) - slope_ms * float(a["tokens"])
    result: dict[str, float] = {
        "marginal_ms_per_tok": round(slope_ms, 3),
        "fixed_ms": round(fixed_ms, 1),
    }
    if slope_ms > 0:
        result["marginal_tok_s"] = round(1000.0 / slope_ms, 1)
    return result


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    idx = int(round((pct / 100.0) * (len(sorted_vals) - 1)))
    idx = max(0, min(len(sorted_vals) - 1, idx))
    return sorted_vals[idx]


def _segment_rate(samples_ms: list[float], start_1based: int, end_1based: int) -> float | None:
    if len(samples_ms) < start_1based:
        return None
    end_idx = min(len(samples_ms), end_1based)
    seg = samples_ms[start_1based - 1 : end_idx]
    total_ms = sum(seg)
    if not seg or total_ms <= 0:
        return None
    return len(seg) / (total_ms / 1000.0)


def parse_decode_profile_log(output: str) -> dict[str, Any]:
    """Parse `[Q4E AdaptiveWork]` / `[Q4E MTPWindow]` per-step decode latency distribution from Aila CLI logs."""
    lines = output.splitlines()
    banner_idx = -1
    for i, line in enumerate(lines):
        if "Engine ready!" in line:
            banner_idx = i
    active_lines = lines[banner_idx + 1 :] if banner_idx >= 0 else lines

    def _field(line: str, name: str) -> float | None:
        m = re.search(rf"\b{re.escape(name)}=([0-9]+(?:\.[0-9]+)?)", line)
        return float(m.group(1)) if m else None

    decode_ms: list[float] = []
    prefill_ms = 0.0
    router_wait_ms = 0.0
    cpu_compute_ms = 0.0
    cpu_join_ms = 0.0
    hits = 0.0
    misses = 0.0
    last_verify_line: str | None = None
    last_verify_pos = -1
    last_verify_submitted = 0.0

    for line in active_lines:
        mtp = re.search(r"\[Q4E MTPWindow\]\s+pos=(\d+).*?emitted=(\d+).*?window_ms=([0-9]+(?:\.[0-9]+)?)", line)
        if mtp:
            win_pos = int(mtp.group(1))
            emitted = int(mtp.group(2))
            win_ms = float(mtp.group(3))
            if emitted > 0:
                if last_verify_line is not None and last_verify_pos == win_pos:
                    prefill_ms = max(0.0, prefill_ms - last_verify_submitted)
                    v = _field(last_verify_line, "router_wait_ms")
                    if v is not None:
                        router_wait_ms += v
                    v = _field(last_verify_line, "cpu_compute_ms")
                    if v is not None:
                        cpu_compute_ms += v
                    v = _field(last_verify_line, "cpu_join_ms")
                    if v is not None:
                        cpu_join_ms += v
                    v = _field(last_verify_line, "hits")
                    if v is not None:
                        hits += v
                    v = _field(last_verify_line, "misses")
                    if v is not None:
                        misses += v
                    last_verify_line = None
                per_tok = win_ms / emitted
                decode_ms.extend([per_tok] * emitted)
            continue

        aw = re.search(r"\[Q4E AdaptiveWork\]\s+pos=(\d+)\s+count=(\d+)", line)
        if not aw:
            continue
        pos = int(aw.group(1))
        count = int(aw.group(2))
        submitted = _field(line, "submitted_ms")
        if submitted is None:
            continue
        if count != 1:
            prefill_ms += submitted
            last_verify_line = line
            last_verify_pos = pos
            last_verify_submitted = submitted
            continue
        decode_ms.append(submitted)
        v = _field(line, "router_wait_ms")
        if v is not None:
            router_wait_ms += v
        v = _field(line, "cpu_compute_ms")
        if v is not None:
            cpu_compute_ms += v
        v = _field(line, "cpu_join_ms")
        if v is not None:
            cpu_join_ms += v
        v = _field(line, "hits")
        if v is not None:
            hits += v
        v = _field(line, "misses")
        if v is not None:
            misses += v

    gm = parse_generate_messages_metrics(output)
    row: dict[str, Any] = {
        "prompt_tokens": int(gm.get("prompt_tokens", 0)),
        "generated": int(gm.get("generated_tokens", 0)),
        "wall_ms": round(gm["wall_ms"], 1) if "wall_ms" in gm else None,
    }
    if decode_ms:
        sorted_ms = sorted(decode_ms)
        decode_sum_ms = sum(decode_ms)
        n = len(decode_ms)
        mean_ms = decode_sum_ms / n
        tok_s = n / (decode_sum_ms / 1000.0) if decode_sum_ms > 0 else 0.0
        accesses = hits + misses
        row.update({
            "decode_steps": n,
            "prefill_ms": round(prefill_ms, 1),
            "decode_sum_ms": round(decode_sum_ms, 1),
            "mean_ms_per_tok": round(mean_ms, 3),
            "tok_s": round(tok_s, 1),
            "p50_ms": round(_percentile(sorted_ms, 50) or 0.0, 3),
            "p90_ms": round(_percentile(sorted_ms, 90) or 0.0, 3),
            "min_ms": round(sorted_ms[0], 3),
            "max_ms": round(sorted_ms[-1], 3),
            "mean_router_wait_ms": round(router_wait_ms / n, 3),
            "mean_cpu_compute_ms": round(cpu_compute_ms / n, 3),
            "mean_cpu_join_ms": round(cpu_join_ms / n, 3),
            "hit_rate_pct": round(100.0 * hits / accesses, 1) if accesses > 0 else None,
            "tok_1_64": round(r, 1) if (r := _segment_rate(decode_ms, 1, 64)) is not None else None,
            "tok_65_256": round(r, 1) if (r := _segment_rate(decode_ms, 65, 256)) is not None else None,
            "tok_257_512": round(r, 1) if (r := _segment_rate(decode_ms, 257, 512)) is not None else None,
        })
    elif row["generated"] > 0 and row["wall_ms"] and row["wall_ms"] > 0:
        row["tok_s"] = round(row["generated"] / (row["wall_ms"] / 1000.0), 1)
        row["mean_ms_per_tok"] = round(row["wall_ms"] / row["generated"], 3)
    return row


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for k in row:
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_prefill_ladder(step: VerificationStep, env: dict[str, str], artifact_dir: Path) -> StepResult:
    t0 = time.monotonic()
    exe = Path(step.cmd[0])
    if not exe.is_file():
        return StepResult(step.name, step.family, step.tier, "FAIL", 0.0, f"Missing executable: {exe}")

    targets = [int(x) for x in (step.meta.get("tokens") or [])]
    rows: list[dict[str, Any]] = []
    for target in targets:
        prompt_file = artifact_dir / f"{step.family}_prefill_{target}.json"
        body = {"messages": [{"role": "user", "content": _build_synthetic_prompt(target)}], "max_tokens": 1}
        prompt_file.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        cmd = [
            *step.cmd,
            "--greedy",
            "--thinking-budget", "0",
            "--max-tokens", "1",
            "--messages-json", str(prompt_file),
            "--no-stream",
            "--chat-output-json",
            "--log-level", "info",
        ]
        print(f"[verify.py] $ {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        (artifact_dir / f"{step.family}_prefill_{target}.log").write_text(combined, encoding="utf-8")
        if proc.returncode != 0:
            tail = "\n".join(combined.splitlines()[-25:])
            return StepResult(step.name, step.family, step.tier, "FAIL", time.monotonic() - t0, f"target={target} exit={proc.returncode}\n{tail}")
        gm = parse_generate_messages_metrics(combined)
        n_tok = int(gm.get("prefill_tokens", 0))
        wall_ms = float(gm.get("wall_ms", 0.0))
        if n_tok <= 0 or wall_ms <= 0:
            return StepResult(step.name, step.family, step.tier, "FAIL", time.monotonic() - t0, f"Could not parse prefill metrics for target={target}")
        rows.append({
            "target": target,
            "tokens": n_tok,
            "wall_ms": round(wall_ms, 1),
            "ms_per_tok": round(wall_ms / n_tok, 3),
            "tok_s": round(n_tok / (wall_ms / 1000.0), 1),
        })

    _write_csv(artifact_dir / f"{step.family}_prefill_ladder.csv", rows)
    marginal = compute_prefill_marginal(rows)
    metrics: dict[str, Any] = {"rows": rows, **marginal}
    parts = [f"pp{r['tokens']}={r['tok_s']:.1f} tok/s" for r in rows]
    if "marginal_tok_s" in marginal:
        parts.append(f"marginal={marginal['marginal_tok_s']:.1f} tok/s")
    return StepResult(step.name, step.family, step.tier, "PASS", time.monotonic() - t0, ", ".join(parts), metrics=metrics)


def _run_decode_ladder(step: VerificationStep, env: dict[str, str], artifact_dir: Path) -> StepResult:
    t0 = time.monotonic()
    exe = Path(step.cmd[0])
    if not exe.is_file():
        return StepResult(step.name, step.family, step.tier, "FAIL", 0.0, f"Missing executable: {exe}")

    targets = [int(x) for x in (step.meta.get("max_tokens_list") or [])]
    prompt_file = artifact_dir / f"{step.family}_decode_prompt.json"
    prompt_text = (
        "Write a detailed, well-structured technical essay explaining how modern GPU inference engines "
        "schedule prefill, KV-cache paging, and autoregressive decode across multiple layers."
    )
    prompt_file.write_text(json.dumps({"messages": [{"role": "user", "content": prompt_text}]}, ensure_ascii=False), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for target in targets:
        cmd = [
            *step.cmd,
            "--greedy",
            "--thinking-budget", "0",
            "--max-tokens", str(target),
            "--messages-json", str(prompt_file),
            "--no-stream",
            "--chat-output-json",
            "--log-level", "info",
        ]
        print(f"[verify.py] $ {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        (artifact_dir / f"{step.family}_decode_{target}.log").write_text(combined, encoding="utf-8")
        if proc.returncode != 0:
            tail = "\n".join(combined.splitlines()[-25:])
            return StepResult(step.name, step.family, step.tier, "FAIL", time.monotonic() - t0, f"target={target} exit={proc.returncode}\n{tail}")
        row = parse_decode_profile_log(combined)
        row["target_tokens"] = target
        if row.get("tok_s") is None:
            return StepResult(step.name, step.family, step.tier, "FAIL", time.monotonic() - t0, f"Could not parse decode metrics for target={target}")
        rows.append(row)

    _write_csv(artifact_dir / f"{step.family}_decode_ladder.csv", rows)
    parts = []
    for r in rows:
        seg = f"tg{r['target_tokens']}={r['tok_s']:.1f} tok/s"
        if r.get("p50_ms") is not None and r.get("p90_ms") is not None:
            seg += f" (p50={r['p50_ms']:.2f}ms, p90={r['p90_ms']:.2f}ms)"
        parts.append(seg)
    return StepResult(step.name, step.family, step.tier, "PASS", time.monotonic() - t0, ", ".join(parts), metrics={"rows": rows})


def _run_exec_or_bench(step: VerificationStep, env: dict[str, str]) -> StepResult:
    t0 = time.monotonic()
    exe = Path(step.cmd[0])
    if not exe.is_file():
        return StepResult(step.name, step.family, step.tier, "FAIL", 0.0, f"Missing executable: {exe}")
    print(f"[verify.py] $ {' '.join(step.cmd)}", flush=True)
    if step.kind == "bench":
        proc = subprocess.run(step.cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        elapsed = time.monotonic() - t0
        if proc.stdout:
            print(proc.stdout, end="", flush=True)
        if proc.returncode != 0:
            tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-25:])
            return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, f"exit={proc.returncode}\n{tail}")
        metrics = parse_bench_metrics(proc.stdout)
        parts = []
        if "prefill_tok_s" in metrics:
            parts.append(f"pp={metrics['prefill_tok_s']:.2f} tok/s")
        if "decode_tok_s" in metrics:
            parts.append(f"tg={metrics['decode_tok_s']:.2f} tok/s")
        if "ttft_ms" in metrics:
            parts.append(f"ttft={metrics['ttft_ms']:.2f} ms")
        detail = ", ".join(parts) or "bench ok"
        return StepResult(step.name, step.family, step.tier, "PASS", elapsed, detail, metrics=metrics)

    proc = subprocess.run(step.cmd, cwd=str(REPO_ROOT), env=env)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        return StepResult(step.name, step.family, step.tier, "FAIL", elapsed, f"exit={proc.returncode}")
    return StepResult(step.name, step.family, step.tier, "PASS", elapsed, "ok")


def execute_step(
    step: VerificationStep,
    base_gpu_env: dict[str, str],
    artifact_dir: Path,
    dry_run: bool = False,
) -> StepResult:
    if dry_run:
        preview = " ".join(step.cmd) if step.cmd else json.dumps(step.meta, ensure_ascii=False)
        print(f"[verify.py][dry-run] {step.name}: {preview}", flush=True)
        return StepResult(step.name, step.family, step.tier, "DRY_RUN", 0.0, preview)

    step_env = build_gpu_env(base_gpu_env, extra_env=step.env_overrides)
    if step.kind == "cli_smoke":
        return _run_cli_smoke(step, step_env, artifact_dir)
    if step.kind == "cli_vision_smoke":
        return _run_cli_vision_smoke(step, step_env, artifact_dir)
    if step.kind == "voxcpm2_smoke":
        return _run_voxcpm2_smoke(step, step_env, artifact_dir)
    if step.kind == "yolo26_smoke":
        return _run_yolo26_smoke(step, step_env, artifact_dir)
    if step.kind == "server_batch":
        return _run_server_batch(step, step_env, artifact_dir)
    if step.kind == "prefill_ladder":
        return _run_prefill_ladder(step, step_env, artifact_dir)
    if step.kind == "decode_ladder":
        return _run_decode_ladder(step, step_env, artifact_dir)
    return _run_exec_or_bench(step, step_env)


def cmd_list(args: argparse.Namespace) -> int:
    manifest = load_models_manifest(Path(args.models_file) if args.models_file else None)
    env = dict(os.environ)
    scanned = scan_model_directories([Path(s).expanduser().resolve() for s in (args.scan or [])])

    print("Registered Aila verification families:")
    for fam, spec in FAMILY_SPECS.items():
        resolved = resolve_model_dir(fam, None, manifest, env)
        env_hint = ", ".join(spec.env_vars)
        print(f"  - {fam:16s} modality={spec.modality:11s} default_ctx={spec.default_context:4d} "
              f"batch={spec.default_batch} env=[{env_hint}]")
        if resolved:
            exists = "OK" if resolved.is_dir() else "MISSING"
            print(f"      configured: {resolved} ({exists})")
        for found in scanned.get(fam, []):
            print(f"      scanned   : {found}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    manifest = load_models_manifest(Path(args.models_file) if args.models_file else None)
    env = dict(os.environ)
    build_dir = resolve_repo_path(args.build_dir or default_build_dir(args.profile))
    server_dir = resolve_server_dir(build_dir, args.server_dir)

    explicit_model = Path(args.model).expanduser().resolve() if args.model else None
    target_model = Path(args.target_model).expanduser().resolve() if args.target_model else None

    if args.family == "auto":
        if explicit_model is None:
            print("[verify.py] Error: --family auto requires --model <path> (or pass an explicit --family).", file=sys.stderr)
            return 2
        inferred = infer_model_family(explicit_model)
        if not inferred:
            print(f"[verify.py] Error: could not infer model family from '{explicit_model}'. Pass --family explicitly.", file=sys.stderr)
            return 2
        families = [inferred]
    elif args.family == "all":
        families = []
        for fam in FAMILY_SPECS:
            if args.tier == "fast" or resolve_model_dir(fam, None, manifest, env) is not None:
                families.append(fam)
        if not families:
            print(f"[verify.py] Error: no models configured for --family all (set env vars or create {DEFAULT_MANIFEST_NAME}).", file=sys.stderr)
            return 2
    else:
        families = [args.family]

    # Optional incremental build via scripts/aila.py build
    if args.build and not args.dry_run:
        targets = required_build_targets(families, args.tier)
        need_server = args.tier in ("server", "all") and any(FAMILY_SPECS[f].modality == "llm" for f in families)
        bld_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "aila.py"),
            "build",
            "--profile", args.profile,
            "--build-dir", str(build_dir),
            "--server-dir", str(server_dir),
        ]
        if need_server:
            bld_cmd.append("--with-server")
        elif targets:
            bld_cmd += ["--targets", *targets]
        print(f"[verify.py] $ {' '.join(bld_cmd)}", flush=True)
        rc = subprocess.run(bld_cmd, cwd=str(REPO_ROOT)).returncode
        if rc != 0:
            return rc

    try:
        prefill_ladder = parse_int_list(args.prefill_ladder)
        decode_ladder = parse_int_list(args.decode_ladder)
        context_probe = parse_int_list(args.context_probe)
        cli_env_overrides = parse_env_overrides(args.env)
    except ValueError as exc:
        print(f"[verify.py] Error: {exc}", file=sys.stderr)
        return 2

    dflash2_model = Path(args.dflash2_model).expanduser().resolve() if args.dflash2_model else None
    kvqsa_model = Path(args.kvqsa_model).expanduser().resolve() if args.kvqsa_model else None
    vision_image = Path(args.vision_image).expanduser().resolve() if args.vision_image else None

    steps: list[VerificationStep] = []
    for fam in families:
        mdir = explicit_model if (explicit_model is not None and len(families) == 1) else resolve_model_dir(fam, None, manifest, env)
        tdir = target_model
        if fam == "dflash2" and tdir is None:
            tdir = resolve_model_dir("qwen4_exp", None, manifest, env) or resolve_model_dir("qwen35", None, manifest, env)
        try:
            steps.extend(plan_steps(
                fam,
                args.tier,
                build_dir,
                server_dir,
                mdir,
                target_model_dir=tdir,
                context=args.context,
                batch=args.batch,
                decode_batch_size=args.decode_batch_size,
                max_tokens=args.max_tokens,
                bench_pp=args.bench_pp,
                bench_tg=args.bench_tg,
                bench_iters=args.bench_iters,
                bench_warmup=args.bench_warmup,
                prefill_ladder=prefill_ladder or None,
                prefill_chunk=args.prefill_chunk,
                decode_ladder=decode_ladder or None,
                decode_profile=args.decode_profile,
                context_probe=context_probe or None,
                cancel_recover=args.cancel_recover,
                skip_parity=args.skip_parity,
                pp_devices=args.pp_devices,
                pp_split=args.pp_split,
                pp_prefill_micro_chunk=args.pp_prefill_micro_chunk,
                dflash2_model=dflash2_model,
                dflash2_quant=args.dflash2_quant,
                kvqsa_model=kvqsa_model,
                kvqsa_topk=args.kvqsa_topk,
                vision=args.vision,
                vision_image=vision_image,
                skip_heavy_tolerance=args.quick,
            ))
        except ValueError as exc:
            print(f"[verify.py] Error: {exc}", file=sys.stderr)
            return 2

    if not steps:
        print(f"[verify.py] No steps planned for families={families} tier={args.tier}.")
        return 0

    try:
        gpu_env = build_gpu_env(
            env,
            gpu_mask=args.gpu,
            extra_env=cli_env_overrides or None,
            production_timing=args.production_timing,
        )
    except ValueError as exc:
        print(f"[verify.py] Error: {exc}", file=sys.stderr)
        return 2
    results: list[StepResult] = []
    out_path = Path(args.output).expanduser().resolve() if args.output else None

    with tempfile.TemporaryDirectory(prefix="aila_verify_") as tmp_dir:
        artifact_dir = out_path.parent if (out_path and out_path.suffix == ".json") else (out_path or Path(tmp_dir))
        artifact_dir.mkdir(parents=True, exist_ok=True)
        for step in steps:
            res = execute_step(step, gpu_env, artifact_dir, dry_run=args.dry_run)
            results.append(res)
            print(f"  [{res.status}] {res.name} ({res.seconds:.1f}s) {res.detail}", flush=True)
            if res.status == "FAIL" and not args.keep_going:
                break

    print("\n" + "=" * 72)
    print(f"  Aila Real-Model Verification Summary (tier={args.tier}, families={','.join(families)})")
    print("=" * 72)
    for r in results:
        print(f"  {r.status:7s} | {r.seconds:6.1f}s | {r.name:44s} | {r.detail.splitlines()[0] if r.detail else ''}")

    failed = [r for r in results if r.status == "FAIL"]
    if out_path:
        report_file = out_path if out_path.suffix == ".json" else (out_path / "verify_report.json")
        report_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tier": args.tier,
            "families": families,
            "build_dir": str(build_dir),
            "server_dir": str(server_dir),
            "passed": len(failed) == 0,
            "results": [dataclasses.asdict(r) for r in results],
        }
        report_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[verify.py] Report written to {report_file}")

    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="verify.py",
        description="Unified cross-platform real-model & GPU verification entry point for Aila.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="List supported model families and discover local models")
    pl.add_argument("--models-file", help=f"Path to local models JSON manifest (default: {DEFAULT_MANIFEST_NAME})")
    pl.add_argument("--scan", nargs="*", help="Directory paths to scan for compatible models")
    pl.set_defaults(func=cmd_list)

    pr = sub.add_parser("run", help="Run real-model / GPU verification tiers")
    pr.add_argument(
        "--family",
        choices=["auto", "all", *FAMILY_SPECS.keys()],
        default="auto",
        help="Target model family (default: auto-infer from --model)",
    )
    pr.add_argument("--model", help="Path to real model directory (overrides env / manifest)")
    pr.add_argument("--target-model", help="Target model directory when verifying --family dflash2")
    pr.add_argument(
        "--tier",
        choices=["fast", "real", "server", "bench", "all"],
        default="real",
        help="Verification tier: fast | real | server | bench | all",
    )
    pr.add_argument("--build-dir", help="Override worker/core build directory (defaults to profile dir matching scripts/aila.py)")
    pr.add_argument("--server-dir", help="Override server build directory")
    pr.add_argument("--profile", choices=["dev", "dev-aot", "release"], default="release")
    pr.add_argument("--build", action="store_true", help="Run incremental build before verification")
    pr.add_argument("--context", type=int, help="Override context length for CLI/server verification")
    pr.add_argument("--batch", type=int, help="Concurrent request batch size (1..16) for server tier")
    pr.add_argument("--decode-batch-size", type=int, help="Override AilaServer --decode-batch-size (e.g. 4 for PairPP at --batch 8)")
    pr.add_argument("--skip-parity", action="store_true", help="Skip exact text parity check in server batch tier (throughput mode)")
    pr.add_argument("--max-tokens", type=int, default=32, help="Max generated tokens for smoke/server checks")
    pr.add_argument("--bench-pp", type=int, help="Override prefill prompt length for bench tier")
    pr.add_argument("--bench-tg", type=int, help="Override decode token count for bench tier")
    pr.add_argument("--bench-iters", type=int, default=1, help="Benchmark iterations")
    pr.add_argument("--bench-warmup", type=int, default=1, help="Benchmark warmup iterations")
    pr.add_argument("--prefill-ladder", action="append", help="Comma-separated prompt token targets for CLI prefill ladder (e.g. 1024,2048,4096)")
    pr.add_argument("--prefill-chunk", type=int, help="Override prefill chunk size (AILA_Q35_PREFILL_CHUNK / --prefill-chunk-size)")
    pr.add_argument("--decode-ladder", action="append", help="Comma-separated generation lengths for CLI decode ladder (e.g. 128,256,512)")
    pr.add_argument("--decode-profile", action="store_true", help="Enable per-step decode latency distribution parsing (AILA_Q4E_WORK_SUMMARY=1)")
    pr.add_argument("--context-probe", action="append", help="Comma-separated prompt token targets for server long-context + prefix-reuse probe")
    pr.add_argument("--cancel-recover", action="store_true", help="In server tier, cancel an active SSE stream and verify clean recovery")
    pr.add_argument("--pp-devices", help="Pipeline-parallel GPU device ordinals (e.g. 0,1)")
    pr.add_argument("--pp-split", help="Pipeline-parallel layer split across devices (e.g. 26,26 or 30,22)")
    pr.add_argument("--pp-prefill-micro-chunk", type=int, help="Override --pp-prefill-micro-chunk for PP runs")
    pr.add_argument("--dflash2-model", help="Optional DFlash-2 draft model directory for speculative decoding")
    pr.add_argument("--dflash2-quant", help="Optional DFlash-2 quantization mode (e.g. int4sym-all)")
    pr.add_argument("--kvqsa-model", help="Optional KVQSA-13Global sparse attention adapter directory")
    pr.add_argument("--kvqsa-topk", type=int, help="Optional KVQSA top-K value (e.g. 256 or 512)")
    pr.add_argument("--vision", action="store_true", help="Enable opt-in vision smoke test (uses synthetic image unless --vision-image is set)")
    pr.add_argument("--vision-image", help="Image path for CLI vision smoke test (implies --vision)")
    pr.add_argument("--env", action="append", help="Extra KEY=VALUE environment override (repeatable)")
    pr.add_argument("--production-timing", action="store_true", help="Clear diagnostic/trace env vars before running GPU workloads")
    pr.add_argument("--quick", action="store_true", help="Skip long tolerance/preset passes in qwen4_exp real tier")
    pr.add_argument("--gpu", help="Optional ZE_AFFINITY_MASK GPU selection (e.g. 0 or 0,1)")
    pr.add_argument("--models-file", help=f"Path to local models JSON manifest (default: {DEFAULT_MANIFEST_NAME})")
    pr.add_argument("--output", help="Output directory or .json file for structured verification report")
    pr.add_argument("--dry-run", action="store_true", help="Print planned commands without launching GPU workloads")
    pr.add_argument("--keep-going", action="store_true", help="Continue remaining steps after a failure")
    pr.set_defaults(func=cmd_run)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
