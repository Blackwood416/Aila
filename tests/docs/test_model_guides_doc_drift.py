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
            f"but tools/validate_yolo26_coco.py --max-ap-loss defaults to {expected_default:g}"
        )

    flag_pat = re.compile(r"--max-ap-loss\s+([0-9]+(?:\.[0-9]+)?)")
    flag_match = flag_pat.search(guide_md)
    if flag_match and abs(float(flag_match.group(1)) - expected_default) > 1e-12:
        errors.append(
            f"docs/models/YOLO26.md cites --max-ap-loss {flag_match.group(1)}, "
            f"expected {expected_default:g}"
        )

    return errors


class ModelGuidesDocDriftTests(unittest.TestCase):
    def test_referenced_repo_paths_exist(self) -> None:
        for rel_guide in MODEL_GUIDES:
            guide_path = REPO_ROOT / rel_guide
            self.assertTrue(guide_path.is_file(), f"Guide not found: {rel_guide}")
            markdown = guide_path.read_text(encoding="utf-8")
            extracted = extract_repo_paths(markdown)
            if rel_guide != "docs/models/DiffusionGemma_A770.md":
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

    def test_yolo26_max_ap_loss_default_matches_code(self) -> None:
        validator_src = (REPO_ROOT / "tools/validate_yolo26_coco.py").read_text(encoding="utf-8")
        expected_default = parse_python_arg_default(validator_src, "--max-ap-loss")
        guide_md = (REPO_ROOT / "docs/models/YOLO26.md").read_text(encoding="utf-8")
        errors = validate_yolo26_max_ap_loss_doc(guide_md, expected_default)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_diffusion_gemma_gpu_flag_defaults_match_code(self) -> None:
        guide_md = (REPO_ROOT / "docs/models/DiffusionGemma_A770.md").read_text(encoding="utf-8")
        env_vars_md = (REPO_ROOT / "docs/internals/Environment_Variables.md").read_text(encoding="utf-8")

        moe_src = (REPO_ROOT / "src/models/DiffusionGemmaBnb4Backend.cpp").read_text(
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
        engine_hpp = (REPO_ROOT / "src/models/VoxCPM2Engine.hpp").read_text(encoding="utf-8")
        cli_cpp = (REPO_ROOT / "src/cli/CLI.cpp").read_text(encoding="utf-8")
        tts_cpp = (REPO_ROOT / "tools/voxcpm2/voxcpm2_tts.cpp").read_text(encoding="utf-8")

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


if __name__ == "__main__":
    unittest.main()
