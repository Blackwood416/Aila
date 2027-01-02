"""Portable doc-drift checks for model quickstart guides.

Pure stdlib unittest suite (no GPU, network, or model weights required).
Executed by `python scripts/aila.py test --suite python` on Linux and Windows.
"""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

MODEL_GUIDES: tuple[str, ...] = (
    "docs/models/YOLO26.md",
    "docs/models/DiffusionGemma_A770.md",
    "docs/models/VoxCPM2_A770.md",
    "docs/models/Qwen4Exp_A770.md",
    "docs/models/MuseGlimmer_A770.md",
    "docs/models/MuseGlimmer_INT4Sym.md",
    "docs/models/MistralLarge5_A770.md",
    "docs/models/MLX_Quantization.md",
)

GUIDES_WITH_REPO_PATHS: frozenset[str] = frozenset(
    {
        "docs/models/YOLO26.md",
        "docs/models/VoxCPM2_A770.md",
        "docs/models/Qwen4Exp_A770.md",
        "docs/models/MuseGlimmer_A770.md",
    }
)

REPO_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./\\-])((?:tools|src|tests)[/\\][A-Za-z0-9_./\\*-]+)"
)


def extract_repo_paths(markdown: str) -> list[str]:
    """Extract unique repository-relative tools/, src/, and tests/ paths from Markdown."""
    seen: set[str] = set()
    paths: list[str] = []
    for match in REPO_PATH_RE.finditer(markdown):
        raw = match.group(1).replace("\\", "/")
        # Strip trailing sentence punctuation (e.g. "tools/foo.py.") without stripping ".*".
        while raw.endswith("."):
            raw = raw[:-1]
        if raw and raw not in seen:
            seen.add(raw)
            paths.append(raw)
    return paths


def find_missing_repo_paths(markdown: str, repo_root: Path = REPO_ROOT) -> list[str]:
    """Return any referenced tools/, src/, or tests/ paths that do not exist."""
    missing: list[str] = []
    for rel_path in extract_repo_paths(markdown):
        if "*" in rel_path:
            if not any(p.is_file() for p in repo_root.glob(rel_path)):
                missing.append(rel_path)
        else:
            if not (repo_root / rel_path).exists():
                missing.append(rel_path)
    return missing


def parse_cpp_env_flag_default(cpp_source: str, env_name: str) -> bool:
    """Extract the boolean default passed to aila::env::read_flag(env_name, <default>)."""
    pattern = re.compile(
        rf'aila::env::read_flag\(\s*"{re.escape(env_name)}"\s*,\s*(true|false)\s*\)',
        re.DOTALL,
    )
    match = pattern.search(cpp_source)
    if not match:
        raise ValueError(f"Could not find aila::env::read_flag default for {env_name}")
    return match.group(1) == "true"


def parse_cpp_env_int_default(cpp_source: str, env_name: str) -> int:
    """Extract the integer literal default passed to aila::env::read_int or aila::config::Resolve*."""
    pattern = re.compile(
        rf'(?:aila::env::read_int\(\s*"{re.escape(env_name)}"\s*,\s*(-?[0-9]+)\s*\)'
        rf'|aila::config::Resolve\w+\(\s*(-?[0-9]+)\s*,\s*"{re.escape(env_name)}"\s*\))',
        re.DOTALL,
    )
    match = pattern.search(cpp_source)
    if not match:
        raise ValueError(f"Could not find aila::env::read_int / aila::config::Resolve* default for {env_name}")
    return int(match.group(1) or match.group(2))


def parse_muse_glimmer_cpu_threads_cap(cpp_source: str) -> int:
    """Extract the default thread cap N from std::min(N, ...PhysicalCoreCount()) before AILA_MG_CPU_THREADS."""
    pattern = re.compile(
        r"default_threads\s*=\s*std::min\(\s*([0-9]+)\s*,[\s\S]*?PhysicalCoreCount\(\)[\s\S]*?"
        r'(?:aila::env::read_int\(\s*"AILA_MG_CPU_THREADS"\s*,\s*default_threads\s*\)'
        r'|aila::config::ResolveCpuThreads\(\s*default_threads\s*,\s*"AILA_MG_CPU_THREADS"\s*\))',
    )
    match = pattern.search(cpp_source)
    if not match:
        raise ValueError("Could not find AILA_MG_CPU_THREADS default cap in MuseGlimmerBackend.cpp")
    return int(match.group(1))


def parse_python_arg_default(py_source: str, flag_name: str) -> float:
    """Extract the numeric default for an argparse add_argument(flag_name, default=...) call."""
    tree = ast.parse(py_source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
            continue
        flag_args = [
            arg.value
            for arg in node.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        ]
        if flag_name not in flag_args:
            continue
        for kw in node.keywords:
            if kw.arg == "default":
                value = ast.literal_eval(kw.value)
                return float(value)
    raise ValueError(f"Could not find argparse default for {flag_name}")


def validate_diffusion_gemma_flag_docs(
    guide_md: str,
    env_vars_md: str,
    env_name: str,
    default_enabled: bool,
) -> list[str]:
    """Validate that DiffusionGemma_A770.md and Environment_Variables.md match C++ default."""
    errors: list[str] = []
    num_str = "1" if default_enabled else "0"
    bool_str = "true" if default_enabled else "false"

    # Check the bullet line in DiffusionGemma_A770.md Active Environment Variables section.
    bullet_lines = [
        line
        for line in guide_md.splitlines()
        if line.lstrip().startswith("-") and f"`{env_name}`" in line
    ]
    if not bullet_lines:
        errors.append(f"Missing bullet documenting {env_name} in DiffusionGemma_A770.md")
    else:
        bullet = bullet_lines[0]
        default_pat = re.compile(
            rf"default\s+`?{num_str}`?\s*\(`?{bool_str}`?\)",
            re.IGNORECASE,
        )
        if not default_pat.search(bullet):
            errors.append(
                f"DiffusionGemma_A770.md bullet for {env_name} does not state "
                f"default `{num_str}` (`{bool_str}`): {bullet!r}"
            )

    # Check the Environment_Variables.md registry table row.
    table_row_pat = re.compile(
        rf"^\|\s*`{re.escape(env_name)}`\s*\|\s*bool\s*\|\s*`{num_str}`\s*\({bool_str}\)\s*\|",
        re.MULTILINE,
    )
    if not table_row_pat.search(env_vars_md):
        errors.append(
            f"docs/internals/Environment_Variables.md does not list {env_name} with default "
            f"`{num_str}` ({bool_str})"
        )

    # If opt-in (default False), quickstart must explicitly enable it.
    if not default_enabled:
        quickstart_pat = re.compile(
            rf'^\$env:{re.escape(env_name)}\s*=\s*"1"\s*$',
            re.MULTILINE,
        )
        if not quickstart_pat.search(guide_md):
            errors.append(
                f"DiffusionGemma_A770.md quickstart must explicitly set "
                f'$env:{env_name} = "1" when C++ default is false'
            )

    return errors


def validate_yolo26_max_ap_loss_doc(guide_md: str, expected_default: float) -> list[str]:
    """Validate that docs/models/YOLO26.md documents the exact --max-ap-loss default."""
    errors: list[str] = []
    gate_pat = re.compile(
        r"max\s+`?([0-9]+(?:\.[0-9]+)?)`?\s+absolute\s+box\s+mAP50-95\s+loss",
        re.IGNORECASE,
    )
    match = gate_pat.search(guide_md)
    if not match:
        errors.append(
            "docs/models/YOLO26.md is missing the 'max <value> absolute box mAP50-95 loss' gate statement"
        )
        return errors

    documented = float(match.group(1))
    if abs(documented - expected_default) > 1e-12:
        errors.append(
            f"docs/models/YOLO26.md documents max absolute box mAP50-95 loss as {match.group(1)}, "
            f"but tools/eval/validate_yolo26_coco.py --max-ap-loss defaults to {expected_default:g}"
        )

    flag_pat = re.compile(r"--max-ap-loss\s+([0-9]+(?:\.[0-9]+)?)")
    flag_match = flag_pat.search(guide_md)
    if flag_match and abs(float(flag_match.group(1)) - expected_default) > 1e-12:
        errors.append(
            f"docs/models/YOLO26.md cites --max-ap-loss {flag_match.group(1)}, "
            f"expected {expected_default:g}"
        )

    return errors


def validate_qwen4exp_vram_reserve_doc(guide_md: str, expected_mb: int) -> list[str]:
    """Validate that docs/models/Qwen4Exp_A770.md consistently states the built-in AILA_VRAM_RESERVE_MB default."""
    errors: list[str] = []
    expected_str = str(expected_mb)

    inline_matches = re.findall(r"AILA_VRAM_RESERVE_MB\s*=\s*([0-9]+)", guide_md)
    # Ignore explicit 256K override examples (e.g. "setting `AILA_VRAM_RESERVE_MB=1800`").
    builtin_default_lines = [
        line
        for line in guide_md.splitlines()
        if "AILA_VRAM_RESERVE_MB" in line
        and ("headroom reserve" in line.lower() or "built-in" in line.lower())
    ]
    if len(builtin_default_lines) < 2:
        errors.append(
            "docs/models/Qwen4Exp_A770.md must document built-in AILA_VRAM_RESERVE_MB default "
            "in both architecture and default configuration sections"
        )
    for line in builtin_default_lines:
        vals = re.findall(r"AILA_VRAM_RESERVE_MB\s*=\s*([0-9]+)", line)
        if not vals or any(v != expected_str for v in vals):
            errors.append(
                f"docs/models/Qwen4Exp_A770.md built-in AILA_VRAM_RESERVE_MB line does not match "
                f"C++ default {expected_mb}: {line!r}"
            )

    wddm_pat = re.compile(
        r"WDDM VRAM Reserve \(`AILA_VRAM_RESERVE_MB`[^\n]*\n\s*-\s*The built-in default \(`([0-9]+)\s*MB`",
        re.IGNORECASE,
    )
    wddm_match = wddm_pat.search(guide_md)
    if not wddm_match:
        errors.append(
            "docs/models/Qwen4Exp_A770.md is missing the WDDM VRAM Reserve built-in default statement"
        )
    elif wddm_match.group(1) != expected_str:
        errors.append(
            f"docs/models/Qwen4Exp_A770.md WDDM VRAM Reserve built-in default states "
            f"{wddm_match.group(1)} MB, expected {expected_mb} MB"
        )

    if not inline_matches:
        errors.append("docs/models/Qwen4Exp_A770.md has no AILA_VRAM_RESERVE_MB assignments")

    return errors


def validate_muse_glimmer_defaults_doc(
    guide_md: str,
    expected_reserve_mb: int,
    expected_cpu_threads_cap: int,
) -> list[str]:
    """Validate canonical AILA_VRAM_RESERVE_MB and AILA_CPU_THREADS defaults in MuseGlimmer_A770.md."""
    errors: list[str] = []

    reserve_row = re.search(
        r"^\|\s*`AILA_VRAM_RESERVE_MB`\s*\|\s*`([0-9]+)`\s*\|",
        guide_md,
        re.MULTILINE,
    )
    if not reserve_row:
        errors.append("docs/models/MuseGlimmer_A770.md table is missing AILA_VRAM_RESERVE_MB default")
    elif int(reserve_row.group(1)) != expected_reserve_mb:
        errors.append(
            f"docs/models/MuseGlimmer_A770.md table lists AILA_VRAM_RESERVE_MB={reserve_row.group(1)}, "
            f"expected {expected_reserve_mb}"
        )

    reserve_prose = re.search(
        r"`AILA_VRAM_RESERVE_MB`[^\n]*?Defaults to `([0-9]+)` MiB",
        guide_md,
        re.IGNORECASE,
    )
    if not reserve_prose:
        errors.append("docs/models/MuseGlimmer_A770.md prose is missing AILA_VRAM_RESERVE_MB default")
    elif int(reserve_prose.group(1)) != expected_reserve_mb:
        errors.append(
            f"docs/models/MuseGlimmer_A770.md prose states AILA_VRAM_RESERVE_MB={reserve_prose.group(1)}, "
            f"expected {expected_reserve_mb}"
        )

    threads_row = re.search(
        r"^\|\s*`AILA_CPU_THREADS`\s*\|\s*`min\(\s*([0-9]+)\s*,\s*PhysicalCoreCount\s*\)`\s*\|",
        guide_md,
        re.MULTILINE,
    )
    if not threads_row:
        errors.append(
            "docs/models/MuseGlimmer_A770.md table must list AILA_CPU_THREADS as "
            f"`min({expected_cpu_threads_cap}, PhysicalCoreCount)`"
        )
    elif int(threads_row.group(1)) != expected_cpu_threads_cap:
        errors.append(
            f"docs/models/MuseGlimmer_A770.md table lists AILA_CPU_THREADS cap {threads_row.group(1)}, "
            f"expected {expected_cpu_threads_cap}"
        )

    threads_prose = re.search(
        r"`AILA_CPU_THREADS`[^\n]*?min\(\s*([0-9]+)\s*,\s*PhysicalCoreCount\s*\)",
        guide_md,
    )
    if not threads_prose:
        errors.append(
            "docs/models/MuseGlimmer_A770.md prose must state AILA_CPU_THREADS default "
            f"min({expected_cpu_threads_cap}, PhysicalCoreCount)"
        )
    elif int(threads_prose.group(1)) != expected_cpu_threads_cap:
        errors.append(
            f"docs/models/MuseGlimmer_A770.md prose states AILA_CPU_THREADS cap {threads_prose.group(1)}, "
            f"expected {expected_cpu_threads_cap}"
        )

    return errors


def parse_deprecated_aliases(catalog_text: str) -> dict[str, str]:
    """Extract {legacy_alias: canonical_key} mappings from src/server/EnvCatalog.cpp."""
    match = re.search(r"kCatalog\s*=\s*\{(?P<body>[\s\S]*?)\n\s*\};", catalog_text)
    body = match.group("body") if match else catalog_text
    token_re = re.compile(
        r"""
        (?P<line_comment>//[^\n]*)
        | (?P<block_comment>/\*[\s\S]*?\*/)
        | (?P<str>(?:u8|u|U|L)?"(?P<str_body>(?:\\.|[^"\\\n])*)")
        | (?P<brace>[{}])
        """,
        re.VERBOSE,
    )
    aliases: dict[str, str] = {}
    depth = 0
    current_strings: list[str] = []
    for tok in token_re.finditer(body):
        brace = tok.group("brace")
        if brace == "{":
            if depth == 0:
                current_strings = []
            depth += 1
        elif brace == "}":
            depth = max(0, depth - 1)
            if depth == 0 and len(current_strings) >= 7 and current_strings[6]:
                aliases[current_strings[0]] = current_strings[6]
            current_strings = []
        elif depth == 1:
            str_body = tok.group("str_body")
            if str_body is not None:
                current_strings.append(str_body)
    return aliases


def find_deprecated_aliases_in_guide(
    guide_md: str,
    deprecated_aliases: dict[str, str],
) -> list[str]:
    """Return any deprecated legacy aliases referenced in a user-facing model guide."""
    findings: list[str] = []
    for alias in sorted(deprecated_aliases):
        if re.search(rf"\b{re.escape(alias)}\b", guide_md):
            findings.append(f"{alias} (prefer {deprecated_aliases[alias]})")
    return findings


def validate_readme_vram_reserve_flag(readme_md: str, filename: str) -> list[str]:
    """Validate that a README documents the Standard --vram-reserve-mb CLI flag."""
    if not re.search(r"--vram-reserve-mb\b", readme_md):
        return [f"{filename} must document the --vram-reserve-mb CLI flag"]
    return []


class ModelGuidesDocDriftTests(unittest.TestCase):
    def test_model_guides_list_covers_all_docs_models_files(self) -> None:
        discovered = sorted(
            p.relative_to(REPO_ROOT).as_posix()
            for p in (REPO_ROOT / "docs" / "models").glob("*.md")
        )
        self.assertEqual(sorted(MODEL_GUIDES), discovered)

    def test_referenced_repo_paths_exist(self) -> None:
        for rel_guide in MODEL_GUIDES:
            guide_path = REPO_ROOT / rel_guide
            self.assertTrue(guide_path.is_file(), f"Guide not found: {rel_guide}")
            markdown = guide_path.read_text(encoding="utf-8")
            extracted = extract_repo_paths(markdown)
            if rel_guide in GUIDES_WITH_REPO_PATHS:
                self.assertTrue(
                    extracted,
                    f"Expected at least one tools/, src/, or tests/ path in {rel_guide}",
                )
            missing = find_missing_repo_paths(markdown, REPO_ROOT)
            self.assertEqual(
                missing,
                [],
                f"{rel_guide} references nonexistent repository paths: {missing}",
            )

    def test_qwen4exp_vram_reserve_default_matches_code(self) -> None:
        loader_src = (REPO_ROOT / "src/models/qwen4_exp/Qwen4ExpLoader.cpp").read_text(encoding="utf-8")
        expected_reserve = parse_cpp_env_int_default(loader_src, "AILA_Q4E_VRAM_RESERVE_MB")
        guide_md = (REPO_ROOT / "docs/models/Qwen4Exp_A770.md").read_text(encoding="utf-8")
        errors = validate_qwen4exp_vram_reserve_doc(guide_md, expected_reserve)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_muse_glimmer_defaults_match_code(self) -> None:
        backend_src = (REPO_ROOT / "src/models/muse_glimmer/MuseGlimmerBackend.cpp").read_text(encoding="utf-8")
        expected_reserve = parse_cpp_env_int_default(backend_src, "AILA_MG_VRAM_RESERVE_MB")
        expected_threads_cap = parse_muse_glimmer_cpu_threads_cap(backend_src)
        guide_md = (REPO_ROOT / "docs/models/MuseGlimmer_A770.md").read_text(encoding="utf-8")
        errors = validate_muse_glimmer_defaults_doc(
            guide_md, expected_reserve, expected_threads_cap
        )
        self.assertEqual(errors, [], "\n".join(errors))

    def test_yolo26_max_ap_loss_default_matches_code(self) -> None:
        validator_src = (REPO_ROOT / "tools/eval/validate_yolo26_coco.py").read_text(encoding="utf-8")
        expected_default = parse_python_arg_default(validator_src, "--max-ap-loss")
        guide_md = (REPO_ROOT / "docs/models/YOLO26.md").read_text(encoding="utf-8")
        errors = validate_yolo26_max_ap_loss_doc(guide_md, expected_default)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_diffusion_gemma_gpu_flag_defaults_match_code(self) -> None:
        guide_md = (REPO_ROOT / "docs/models/DiffusionGemma_A770.md").read_text(encoding="utf-8")
        env_vars_md = (REPO_ROOT / "docs/internals/Environment_Variables.md").read_text(encoding="utf-8")

        moe_src = (REPO_ROOT / "src/models/diffusion_gemma/DiffusionGemmaBnb4Backend.cpp").read_text(
            encoding="utf-8"
        )
        moe_default = parse_cpp_env_flag_default(moe_src, "AILA_DG_MOE_GPU")
        moe_errors = validate_diffusion_gemma_flag_docs(
            guide_md, env_vars_md, "AILA_DG_MOE_GPU", moe_default
        )
        self.assertEqual(moe_errors, [], "\n".join(moe_errors))

        sampling_src = (REPO_ROOT / "src/generation/DiffusionGemmaGenerator.cpp").read_text(
            encoding="utf-8"
        )
        sampling_default = parse_cpp_env_flag_default(sampling_src, "AILA_DG_GPU_SAMPLING")
        sampling_errors = validate_diffusion_gemma_flag_docs(
            guide_md, env_vars_md, "AILA_DG_GPU_SAMPLING", sampling_default
        )
        self.assertEqual(sampling_errors, [], "\n".join(sampling_errors))

    def test_voxcpm2_namespace_and_cli_flags_match_code(self) -> None:
        guide_md = (REPO_ROOT / "docs/models/VoxCPM2_A770.md").read_text(encoding="utf-8")
        engine_hpp = (REPO_ROOT / "src/models/audio/voxcpm2/VoxCPM2Engine.hpp").read_text(encoding="utf-8")
        cli_cpp = (REPO_ROOT / "src/cli/CLI.cpp").read_text(encoding="utf-8")
        tts_cpp = (REPO_ROOT / "tools/audio/voxcpm2_tts.cpp").read_text(encoding="utf-8")

        self.assertIn("namespace voxcpm2 {", engine_hpp)
        self.assertIn("voxcpm2::Engine::SynthesisOptions::on_audio", guide_md)
        self.assertNotIn("VoxCPM2::", guide_md)

        # Aila.exe owns --stream-tts and --output-wav; AilaVoxCPM2Tts.exe does not.
        self.assertIn('arg == "--stream-tts"', cli_cpp)
        self.assertIn('arg == "--output-wav"', cli_cpp)
        self.assertNotIn('"--stream-tts"', tts_cpp)
        self.assertNotIn('"--output-wav"', tts_cpp)

        standalone_flags = (
            "--model-dir",
            "--text",
            "--out",
            "--ref",
            "--ref-text",
            "--control",
            "--seed",
            "--repeat",
        )
        for flag in standalone_flags:
            self.assertIn(f'arg == "{flag}"', tts_cpp)
            self.assertIn(f"`{flag}`", guide_md)

    def test_model_guides_do_not_prescribe_deprecated_aliases(self) -> None:
        catalog_text = (REPO_ROOT / "src/server/EnvCatalog.cpp").read_text(encoding="utf-8")
        deprecated_aliases = parse_deprecated_aliases(catalog_text)
        self.assertGreaterEqual(
            len(deprecated_aliases),
            22,
            "Expected at least 22 deprecated legacy aliases in EnvCatalog.cpp",
        )
        violations: list[str] = []
        for rel_guide in MODEL_GUIDES:
            guide_md = (REPO_ROOT / rel_guide).read_text(encoding="utf-8")
            hits = find_deprecated_aliases_in_guide(guide_md, deprecated_aliases)
            if hits:
                violations.append(f"{rel_guide}: {', '.join(hits)}")
        self.assertEqual(
            violations,
            [],
            "User-facing model guides must not prescribe deprecated legacy aliases:\n"
            + "\n".join(violations),
        )

    def test_readmes_document_vram_reserve_mb_flag(self) -> None:
        errors: list[str] = []
        for filename in ("README.md", "README_zh.md"):
            readme_md = (REPO_ROOT / filename).read_text(encoding="utf-8")
            errors.extend(validate_readme_vram_reserve_flag(readme_md, filename))
        self.assertEqual(errors, [], "\n".join(errors))

    def test_negative_missing_repo_paths_are_detected(self) -> None:
        stale_md = (
            "Run `tools/download_coco_val2017.py` and check "
            "`src/models/VoxCPM2AudioVAE.*` and `tests/does_not_exist.cpp`."
        )
        missing = find_missing_repo_paths(stale_md, REPO_ROOT)
        self.assertEqual(
            missing,
            [
                "tools/download_coco_val2017.py",
                "src/models/VoxCPM2AudioVAE.*",
                "tests/does_not_exist.cpp",
            ],
        )

    def test_negative_mismatched_defaults_are_detected(self) -> None:
        bad_yolo_md = "Full COCO val2017 gate (max `0.5` absolute box mAP50-95 loss):"
        self.assertTrue(validate_yolo26_max_ap_loss_doc(bad_yolo_md, 0.005))

        bad_dg_md = "- `AILA_DG_MOE_GPU` — GPU-resident MoE execution.\n"
        env_vars_md = (REPO_ROOT / "docs/internals/Environment_Variables.md").read_text(encoding="utf-8")
        dg_errors = validate_diffusion_gemma_flag_docs(
            bad_dg_md, env_vars_md, "AILA_DG_MOE_GPU", False
        )
        self.assertGreaterEqual(len(dg_errors), 2)

        bad_q4e_md = (
            "- headroom reserve (`AILA_VRAM_RESERVE_MB = 1050`)\n"
            "- **Built-in `Qwen4Exp` Defaults**: `AILA_VRAM_RESERVE_MB=1400`.\n"
            "- **WDDM VRAM Reserve (`AILA_VRAM_RESERVE_MB`)**:\n"
            "  - The built-in default (`1400 MB`) is comfortable at `128K`.\n"
        )
        q4e_errors = validate_qwen4exp_vram_reserve_doc(bad_q4e_md, 1050)
        self.assertGreaterEqual(len(q4e_errors), 2)

        bad_mg_md = (
            "- **VRAM Budgeting (`AILA_VRAM_RESERVE_MB`):** Defaults to `1800` MiB.\n"
            "- (`AILA_CPU_THREADS`, defaulting to `min(8, PhysicalCoreCount)`).\n"
            "| `AILA_VRAM_RESERVE_MB` | `1800` | reserve |\n"
            "| `AILA_CPU_THREADS` | `min(8, PhysicalCoreCount)` | threads |\n"
        )
        mg_errors = validate_muse_glimmer_defaults_doc(bad_mg_md, 1400, 16)
        self.assertEqual(len(mg_errors), 4)

    def test_negative_deprecated_aliases_and_missing_readme_flag_are_detected(self) -> None:
        deprecated = {
            "AILA_Q4E_VRAM_RESERVE_MB": "AILA_VRAM_RESERVE_MB",
            "AILA_DG_RELEASE_VISION": "AILA_SKIP_VISION",
        }
        stale_guide = "Set `AILA_Q4E_VRAM_RESERVE_MB=1050` and `AILA_DG_RELEASE_VISION=1`."
        self.assertEqual(
            find_deprecated_aliases_in_guide(stale_guide, deprecated),
            [
                "AILA_DG_RELEASE_VISION (prefer AILA_SKIP_VISION)",
                "AILA_Q4E_VRAM_RESERVE_MB (prefer AILA_VRAM_RESERVE_MB)",
            ],
        )
        self.assertEqual(
            find_deprecated_aliases_in_guide("Set `AILA_VRAM_RESERVE_MB=1050`.", deprecated),
            [],
        )

        self.assertEqual(
            validate_readme_vram_reserve_flag("- `--cpu-threads <N>`\n", "README.md"),
            ["README.md must document the --vram-reserve-mb CLI flag"],
        )
        self.assertEqual(
            validate_readme_vram_reserve_flag("- `--vram-reserve-mb <N>`\n", "README.md"),
            [],
        )


if __name__ == "__main__":
    unittest.main()
