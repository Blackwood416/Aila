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
import dataclasses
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
        fast_targets=("AilaMuseGlimmerTests",),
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


def build_gpu_env(
    base_env: dict[str, str] | None = None,
    gpu_mask: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build sanitized SYCL / Level Zero environment for real-GPU verification.

    - Forces SYCL_CACHE_PERSISTENT=0 unless AILA_KEEP_SYCL_CACHE_PERSISTENT=1.
    - Applies standard Level Zero Copy Engine and command-list defaults.
    - Never silently disables default warmup (rejects AILA_INIT_WARMUP=0 from env).
    """
    env = dict(os.environ if base_env is None else base_env)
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
    """Classify model weight storage format: 'mlx', 'bnb_nf4', or 'dense'."""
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
        if qm == "bitsandbytes" or str(qc.get("bnb_4bit_quant_type") or "").lower() == "nf4":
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
    max_tokens: int = 32,
    bench_pp: int | None = None,
    bench_tg: int | None = None,
    bench_iters: int = 1,
    bench_warmup: int = 1,
    skip_heavy_tolerance: bool = False,
    is_win: bool = IS_WIN,
) -> list[VerificationStep]:
    spec = FAMILY_SPECS[family]
    steps: list[VerificationStep] = []
    eff_context = context if context is not None else spec.default_context
    eff_batch = batch if batch is not None else spec.default_batch

    def bin_path(name: str, directory: Path = build_dir) -> str:
        return str(directory / exe_name(name, is_win))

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
                ],
                meta={"model": mstr, "context": eff_context, "max_tokens": max_tokens},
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
        steps.append(VerificationStep(
            name=f"{family}:server:http_batch(B={eff_batch})",
            family=family,
            tier="server",
            kind="server_batch",
            meta={
                "server_bin": bin_path("AilaServer", server_dir),
                "worker_bin": bin_path("AilaWorker", build_dir),
                "model": str(model_dir),
                "context": eff_context,
                "batch": max(1, min(4, eff_batch)),
                "max_tokens": max_tokens,
                "supports_server_batch": spec.supports_server_batch,
            },
        ))

    if tier in ("bench", "all") and spec.modality == "llm":
        if model_dir is None:
            raise ValueError(
                f"Bench tier for '{family}' requires a model directory. "
                f"Pass --model <path> or set {' or '.join(spec.env_vars)}."
            )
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
            ],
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

    cmd = [
        str(server_bin),
        "--model", m["model"],
        "--backend", "auto",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--context", str(context),
        "--sessions", str(max(batch, 1)),
        "--decode-batch-size", str(batch if m.get("supports_server_batch") else 1),
        "--worker", str(worker_bin),
        "--no-webui",
    ]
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

            def send_one(prompt_text: str) -> tuple[str, int, float]:
                t_req = time.monotonic()
                code, resp = _http_json(
                    opener,
                    f"{base_url}/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": prompt_text}],
                        "temperature": 0.0,
                        "max_tokens": max_tokens,
                        "stream": False,
                    },
                    timeout=180.0,
                )
                dt = time.monotonic() - t_req
                if code != 200:
                    raise RuntimeError(f"HTTP {code}: {resp}")
                choices = resp.get("choices") or []
                msg = choices[0].get("message", {}) if choices else {}
                content = str(msg.get("content") or "") + str(msg.get("reasoning_content") or "")
                usage = resp.get("usage") or {}
                comp_toks = int(usage.get("completion_tokens") or 0)
                if not content.strip() and comp_toks <= 0:
                    raise RuntimeError(f"Empty completion payload: {resp}")
                return content, comp_toks, dt

            # Round 1: Serial deterministic baseline
            baseline_texts: list[str] = []
            baseline_toks = 0
            baseline_s = 0.0
            for p_text in prompts:
                txt, toks, dt = send_one(p_text)
                baseline_texts.append(txt)
                baseline_toks += toks
                baseline_s += dt
            single_tps = baseline_toks / baseline_s if baseline_s > 0 else 0.0

            metrics: dict[str, Any] = {
                "batch": batch,
                "single_tok_s": round(single_tps, 2),
                "baseline_tokens": baseline_toks,
            }
            detail = f"serial={single_tps:.2f} tok/s"

            # Round 2: Concurrent batch parity check when batch > 1
            if batch > 1:
                t_conc = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
                    futs = [pool.submit(send_one, p_text) for p_text in prompts]
                    conc_results = [f.result() for f in futs]
                conc_wall = time.monotonic() - t_conc
                conc_toks = sum(r[1] for r in conc_results)
                agg_tps = conc_toks / conc_wall if conc_wall > 0 else 0.0
                exact_matches = sum(1 for i, r in enumerate(conc_results) if r[0] == baseline_texts[i])
                speedup = (agg_tps / single_tps) if single_tps > 0 else 0.0
                metrics.update({
                    "batch_agg_tok_s": round(agg_tps, 2),
                    "speedup": round(speedup, 2),
                    "exact_parity": f"{exact_matches}/{batch}",
                })
                detail = (
                    f"serial={single_tps:.2f} tok/s, batch(B={batch})={agg_tps:.2f} tok/s "
                    f"({speedup:.2f}x), parity={exact_matches}/{batch}"
                )
                if exact_matches != batch:
                    return StepResult(
                        step.name, step.family, step.tier, "FAIL", time.monotonic() - t0,
                        f"Batch parity mismatch ({detail})", metrics=metrics,
                    )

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
    if step.kind == "voxcpm2_smoke":
        return _run_voxcpm2_smoke(step, step_env, artifact_dir)
    if step.kind == "yolo26_smoke":
        return _run_yolo26_smoke(step, step_env, artifact_dir)
    if step.kind == "server_batch":
        return _run_server_batch(step, step_env, artifact_dir)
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
                max_tokens=args.max_tokens,
                bench_pp=args.bench_pp,
                bench_tg=args.bench_tg,
                bench_iters=args.bench_iters,
                bench_warmup=args.bench_warmup,
                skip_heavy_tolerance=args.quick,
            ))
        except ValueError as exc:
            print(f"[verify.py] Error: {exc}", file=sys.stderr)
            return 2

    if not steps:
        print(f"[verify.py] No steps planned for families={families} tier={args.tier}.")
        return 0

    gpu_env = build_gpu_env(env, gpu_mask=args.gpu)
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
    pr.add_argument("--batch", type=int, help="Concurrent batch size (1..4) for server tier")
    pr.add_argument("--max-tokens", type=int, default=32, help="Max generated tokens for smoke/server checks")
    pr.add_argument("--bench-pp", type=int, help="Override prefill prompt length for bench tier")
    pr.add_argument("--bench-tg", type=int, help="Override decode token count for bench tier")
    pr.add_argument("--bench-iters", type=int, default=1, help="Benchmark iterations")
    pr.add_argument("--bench-warmup", type=int, default=1, help="Benchmark warmup iterations")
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
