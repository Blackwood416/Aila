"""CPU-only smoke tests for active script source paths, preset defaults, and CLI hygiene."""

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]


class ScriptPathAndDefaultTests(unittest.TestCase):
    def test_shared_session_bench_source_paths_exist(self):
        script_path = REPO_ROOT / "perf/shared-session-bench.ps1"
        content = script_path.read_text(encoding="utf-8")
        match = re.search(r"\$sourcePaths\s*=\s*@\((.*?)\)", content, re.DOTALL)
        self.assertIsNotNone(match, "Could not locate $sourcePaths array in perf/shared-session-bench.ps1")
        paths = re.findall(r"'([^']+)'", match.group(1))
        self.assertGreaterEqual(len(paths), 5)
        for rel_path in paths:
            self.assertTrue(
                (REPO_ROOT / rel_path).is_file(),
                f"Missing $sourcePaths entry in perf/shared-session-bench.ps1: {rel_path}",
            )
        self.assertIn("[string]$BuildDir = 'build-aot'", content)

    def test_verify_cli_help_from_outside_repo(self):
        script_path = REPO_ROOT / "scripts/verify.py"
        result = subprocess.run(
            [sys.executable, str(script_path), "run", "--help"],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        for flag in (
            "--prefill-ladder",
            "--decode-ladder",
            "--context-probe",
            "--cancel-recover",
            "--pp-devices",
            "--pp-split",
            "--dflash2-model",
            "--kvqsa-model",
            "--vision",
            "--production-timing",
        ):
            self.assertIn(flag, result.stdout)

    def test_scripts_have_no_personal_model_or_build_refactor_defaults(self):
        active_scripts = [
            "perf/shared-session-bench.ps1",
            "tools/server/start-qwen38.ps1",
            "tools/server/start_muse_glimmer_2xa770.ps1",
            "scripts/verify.py",
        ]
        for rel_path in active_scripts:
            text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
            self.assertNotIn("D:/QwenModels", text, f"Personal model path still present in {rel_path}")
            self.assertNotIn("build-refactor", text, f"Stale build-refactor default still present in {rel_path}")

        for rel_path in (
            "tools/server/start-qwen38.ps1",
            "scripts/verify.py",
        ):
            text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
            self.assertIn("AILA_QWEN4EXP_MODEL_DIR", text, f"Missing env fallback in {rel_path}")
            self.assertIn("build-aot", text, f"Missing build-aot default in {rel_path}")

    def test_tests_have_no_personal_machine_paths(self):
        personal_root_re = re.compile(
            r"(?:C:(?:/|\\{1,2})aila(?:/|\\{1,2})_research|T:(?:/|\\{1,2})models)",
            re.IGNORECASE,
        )
        source_exts = {".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx", ".py"}
        tests_dir = REPO_ROOT / "tests"
        violations = []
        for path in sorted(tests_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in source_exts:
                continue
            rel_path = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                match = personal_root_re.search(line)
                if match:
                    violations.append(f"{rel_path}:{lineno}: {match.group(0)}")
        self.assertEqual(
            violations,
            [],
            "Hardcoded personal machine paths found under tests/:\n" + "\n".join(violations),
        )


if __name__ == "__main__":
    unittest.main()
