"""CPU-only smoke tests for script source paths, preset defaults, and CLI overrides."""

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import freeze_qwen38_agent_inputs as freeze_inputs
import qwen38_context_probe as context_probe


REPO_ROOT = Path(__file__).resolve().parents[2]


class ScriptPathAndDefaultTests(unittest.TestCase):
    def test_freeze_qwen38_agent_inputs_sources_exist_and_exceed_threshold(self):
        self.assertGreater(len(freeze_inputs.SOURCES), 0)
        sections = []
        for rel_path, begin, end in freeze_inputs.SOURCES:
            full_path = REPO_ROOT / rel_path
            self.assertTrue(full_path.is_file(), f"Missing SOURCES entry: {rel_path}")
            lines = full_path.read_text(encoding="utf-8-sig").splitlines()
            self.assertGreaterEqual(begin, 0, f"Negative start line for {rel_path}")
            self.assertLess(begin, end, f"Empty line range for {rel_path}: {begin}-{end}")
            self.assertLessEqual(end, len(lines), f"End line {end} exceeds {len(lines)} lines in {rel_path}")
            excerpt = "\n".join(lines[begin:end])
            self.assertTrue(excerpt.strip(), f"Excerpt for {rel_path} is empty")
            sections.append(f"\n--- {rel_path}, lines {begin + 1}-{end} ---\n{excerpt}\n")

        corpus = "Repository source and diagnostic evidence for review.\n" + "".join(sections)
        rough_tokens = len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", corpus))
        self.assertGreaterEqual(
            rough_tokens,
            14000,
            f"Assembled corpus should comfortably exceed 14,000 tokens (got ~{rough_tokens})",
        )
        self.assertGreaterEqual(len(corpus), 70000)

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

    def test_qwen38_context_probe_help_from_outside_repo(self):
        script_path = REPO_ROOT / "tools/server/qwen38_context_probe.py"
        result = subprocess.run(
            [sys.executable, str(script_path), "--help"],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        for flag in ("--build-dir", "--server-dir", "--server", "--worker", "--model", "--output"):
            self.assertIn(flag, result.stdout)

    def test_qwen38_context_probe_binary_path_defaults_and_overrides(self):
        parser = context_probe.build_parser()
        base_args = ["--model", "dummy-model", "--output", "dummy-out"]

        cli_default = parser.parse_args(base_args)
        win_server, win_worker = context_probe.resolve_binary_paths(cli_default, is_windows=True)
        self.assertEqual(win_server, REPO_ROOT / "build-server" / "AilaServer.exe")
        self.assertEqual(win_worker, REPO_ROOT / "build-aot" / "AilaWorker.exe")

        lin_server, lin_worker = context_probe.resolve_binary_paths(cli_default, is_windows=False)
        self.assertEqual(lin_server, REPO_ROOT / "build-server" / "AilaServer")
        self.assertEqual(lin_worker, REPO_ROOT / "build-dg2" / "AilaWorker")

        cli_rel_build = parser.parse_args(base_args + ["--build-dir", "custom-build", "--server-dir", "custom-server"])
        server, worker = context_probe.resolve_binary_paths(cli_rel_build, is_windows=True)
        self.assertEqual(server, REPO_ROOT / "custom-server" / "AilaServer.exe")
        self.assertEqual(worker, REPO_ROOT / "custom-build" / "AilaWorker.exe")

        abs_build = (Path(tempfile.gettempdir()).resolve() / "aila-build-test")
        abs_srv = (Path(tempfile.gettempdir()).resolve() / "aila-server-test")
        cli_abs_build = parser.parse_args(base_args + ["--build-dir", str(abs_build), "--server-dir", str(abs_srv)])
        server, worker = context_probe.resolve_binary_paths(cli_abs_build, is_windows=False)
        self.assertEqual(server, abs_srv / "AilaServer")
        self.assertEqual(worker, abs_build / "AilaWorker")

        abs_server = abs_build / "custom-server"
        cli_explicit = parser.parse_args(
            base_args
            + [
                "--build-dir",
                "ignored-build",
                "--server",
                str(abs_server),
                "--worker",
                "alt-dir/AilaWorker.exe",
            ]
        )
        server, worker = context_probe.resolve_binary_paths(cli_explicit, is_windows=True)
        self.assertEqual(server, abs_server)
        self.assertEqual(worker, REPO_ROOT / "alt-dir/AilaWorker.exe")

    def test_scripts_have_no_personal_model_or_build_refactor_defaults(self):
        updated_scripts = [
            "tools/server/freeze_qwen38_agent_inputs.py",
            "perf/shared-session-bench.ps1",
            "tools/server/start-qwen38.ps1",
            "tools/server/qwen38_context_probe.py",
            "tools/bench/decode-bench.ps1",
            "tools/bench/prefill-bench.ps1",
            "scripts/verify.py",
        ]
        for rel_path in updated_scripts:
            text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
            self.assertNotIn("D:/QwenModels", text, f"Personal model path still present in {rel_path}")
            self.assertNotIn("build-refactor", text, f"Stale build-refactor default still present in {rel_path}")

        for rel_path in (
            "tools/server/start-qwen38.ps1",
            "tools/bench/decode-bench.ps1",
            "tools/bench/prefill-bench.ps1",
            "scripts/verify.py",
        ):
            text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
            self.assertIn("AILA_QWEN4EXP_MODEL_DIR", text, f"Missing env fallback in {rel_path}")
            self.assertIn("build-aot", text, f"Missing build-aot default in {rel_path}")


if __name__ == "__main__":
    unittest.main()
