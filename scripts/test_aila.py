"""Regression tests for scripts/aila.py, CMakePresets.json, and CTest label routing."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import aila


REPO_ROOT = aila.REPO_ROOT
CPU_ABI_TESTS = (
    "AilaInferenceCHeaderTests",
    "AilaInferenceCApiTests",
    "AilaLegacyTextApiTests",
    "AilaLegacyTextSessionTests",
    "AilaProxyAbiTests",
)
GPU_ABI_TEST = "AilaInferenceCApiGpuTests"
GPU_SMOKE_TESTS = {
    "AilaBnb4BitLinearKernelTests",
    "AilaInterGpuTransportTests",
    "AilaConvOpsKernelTests",
    "AilaMoeCacheGpuTests",
    "AilaStageChannelTests",
}


def parse_cmake_test_labels(cmake_text: str) -> dict[str, tuple[str, ...]]:
    """Extract test name -> CTest LABELS tuple from set_tests_properties and Aila test helpers."""
    test_labels: dict[str, tuple[str, ...]] = {}
    pattern = re.compile(r"set_tests_properties\s*\((.*?)\)", re.DOTALL)
    labels_pattern = re.compile(r'LABELS\s+(?:"([^"]+)"|([^\s)]+))')

    for match in pattern.finditer(cmake_text):
        body = match.group(1)
        if "PROPERTIES" not in body:
            continue
        names_part, props_part = body.split("PROPERTIES", 1)
        label_match = labels_pattern.search(props_part)
        if not label_match:
            continue
        raw_labels = label_match.group(1) or label_match.group(2)
        labels = tuple(label for label in raw_labels.split(";") if label)
        for name in names_part.split():
            test_labels[name] = labels

    helper_pattern = re.compile(r"aila_add_(?:host|gpu)_test\s*\(\s*([^\s)]+)(.*?)\)", re.DOTALL)
    for match in helper_pattern.finditer(cmake_text):
        name, body = match.group(1), match.group(2)
        if "NO_REGISTER" in body:
            continue
        label_match = labels_pattern.search(body)
        if not label_match:
            continue
        raw_labels = label_match.group(1) or label_match.group(2)
        labels = tuple(label for label in raw_labels.split(";") if label)
        test_labels[name] = labels

    return test_labels


def ctest_label_matches(
    labels: tuple[str, ...],
    include_regex: str | None = None,
    exclude_regex: str | None = None,
) -> bool:
    """Mirror CTest -L (include) and -LE (exclude) label regex filtering."""
    if include_regex is not None:
        inc = re.compile(include_regex)
        if not any(inc.search(label) for label in labels):
            return False
    if exclude_regex is not None:
        exc = re.compile(exclude_regex)
        if any(exc.search(label) for label in labels):
            return False
    return True


class CTestRunnerFlagsTests(unittest.TestCase):
    def _run_cmd_test(self, argv: list[str], *, is_win: bool) -> tuple[int, list[list[str]]]:
        recorded: list[list[str]] = []

        def fake_run(cmd: list[str], cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> int:
            recorded.append(list(cmd))
            return 0

        args = aila.build_parser().parse_args(argv)
        with mock.patch.object(aila, "IS_WIN", is_win), mock.patch.object(aila, "run", side_effect=fake_run):
            rc = aila.cmd_test(args)
        return rc, recorded

    def test_cpu_suite_flags_on_windows_and_linux(self) -> None:
        for is_win in (False, True):
            with self.subTest(is_win=is_win):
                rc, cmds = self._run_cmd_test(["test", "--suite", "cpu", "--build-dir", "build-x"], is_win=is_win)
                self.assertEqual(rc, 0)
                self.assertEqual(len(cmds), 1)
                cmd = cmds[0]
                self.assertEqual(cmd[0], "ctest")
                self.assertIn("--no-tests=error", cmd)
                self.assertIn("--output-on-failure", cmd)
                self.assertEqual(cmd[cmd.index("-L") + 1], "cpu")
                self.assertEqual(cmd[cmd.index("-LE") + 1], "gpu")
                self.assertNotIn("cpu|abi", cmd)

    def test_gpu_smoke_suite_flags_on_windows_and_linux(self) -> None:
        for is_win in (False, True):
            with self.subTest(is_win=is_win):
                rc, cmds = self._run_cmd_test(["test", "--suite", "gpu-smoke", "--build-dir", "build-x"], is_win=is_win)
                self.assertEqual(rc, 0)
                self.assertEqual(len(cmds), 1)
                cmd = cmds[0]
                self.assertEqual(cmd[0], "ctest")
                self.assertEqual(cmd[cmd.index("--test-dir") + 1], "build-x")
                self.assertEqual(cmd[cmd.index("-L") + 1], "gpu_smoke")
                self.assertIn("--no-tests=error", cmd)
                self.assertIn("--output-on-failure", cmd)

    def test_portable_suite_runs_only_zero_build_suites(self) -> None:
        recorded: list[list[str]] = []

        def fake_run(cmd: list[str], cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> int:
            recorded.append(list(cmd))
            return 0

        args = aila.build_parser().parse_args(["test", "--suite", "portable"])
        with (
            mock.patch.object(aila, "IS_WIN", False),
            mock.patch.object(aila.shutil, "which", return_value="/usr/bin/node"),
            mock.patch.object(aila, "run", side_effect=fake_run),
        ):
            rc = aila.cmd_test(args)

        self.assertEqual(rc, 0)
        expected_count = len(aila.PYTHON_TEST_SUITES) + len(aila.CMAKE_SCRIPT_TESTS) + len(aila.WEBUI_TEST_SUITES)
        self.assertEqual(len(recorded), expected_count)
        self.assertFalse(any(cmd[0] == "ctest" for cmd in recorded))
        self.assertFalse(any("socket_tests.py" in " ".join(cmd) for cmd in recorded))
        self.assertFalse(any("webui_delete_a11y_test.py" in " ".join(cmd) for cmd in recorded))

    def test_server_all_suite_runs_server_and_socket_fake(self) -> None:
        for is_win in (False, True):
            with self.subTest(is_win=is_win):
                rc, cmds = self._run_cmd_test(
                    ["test", "--suite", "server-all", "--build-dir", "build-x", "--server-dir", "srv-x"],
                    is_win=is_win,
                )
                self.assertEqual(rc, 0)
                self.assertEqual(len(cmds), 1 + len(aila.SOCKET_FAKE_SUITES))
                ctest_cmd = cmds[0]
                self.assertEqual(ctest_cmd[0], "ctest")
                self.assertEqual(ctest_cmd[ctest_cmd.index("--test-dir") + 1], "srv-x")
                self.assertIn("--no-tests=error", ctest_cmd)
                if is_win:
                    self.assertEqual(ctest_cmd[ctest_cmd.index("-C") + 1], "Release")
                else:
                    self.assertNotIn("-C", ctest_cmd)
                for cmd, (_, script, _) in zip(cmds[1:], aila.SOCKET_FAKE_SUITES):
                    self.assertTrue(cmd[1].endswith(script.replace("/", os.sep)))

    def test_qwen4exp_suite_flags(self) -> None:
        rc, cmds = self._run_cmd_test(["test", "--suite", "qwen4exp", "--build-dir", "build-x"], is_win=False)
        self.assertEqual(rc, 0)
        self.assertEqual(len(cmds), 1)
        cmd = cmds[0]
        self.assertEqual(cmd[0], "ctest")
        self.assertEqual(cmd[cmd.index("-L") + 1], "qwen4_exp")
        self.assertIn("--no-tests=error", cmd)
        self.assertIn("--output-on-failure", cmd)

    def test_server_suite_flags_on_windows_and_linux(self) -> None:
        for is_win in (False, True):
            with self.subTest(is_win=is_win):
                rc, cmds = self._run_cmd_test(["test", "--suite", "server", "--server-dir", "srv-x"], is_win=is_win)
                self.assertEqual(rc, 0)
                self.assertEqual(len(cmds), 1)
                cmd = cmds[0]
                self.assertEqual(cmd[0], "ctest")
                self.assertIn("--no-tests=error", cmd)
                self.assertIn("--output-on-failure", cmd)
                if is_win:
                    self.assertEqual(cmd[cmd.index("-C") + 1], "Release")
                else:
                    self.assertNotIn("-C", cmd)

    def test_empty_directory_fails_loudly_for_all_ctest_suites(self) -> None:
        if not shutil.which("ctest"):
            self.skipTest("ctest executable not found in PATH")

        with tempfile.TemporaryDirectory() as empty_dir:
            for suite in ("server", "server-all", "cpu", "gpu-smoke", "qwen4exp"):
                with self.subTest(suite=suite):
                    res = subprocess.run(
                        [
                            sys.executable,
                            str(REPO_ROOT / "scripts" / "aila.py"),
                            "test",
                            "--suite",
                            suite,
                            "--build-dir",
                            empty_dir,
                            "--server-dir",
                            empty_dir,
                        ],
                        cwd=str(REPO_ROOT),
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")
                    self.assertIn("[aila.py] FAIL:", res.stderr)
                    self.assertNotIn("[aila.py] PASS", res.stdout)


class CMakePresetsAndLabelRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.presets = json.loads((REPO_ROOT / "CMakePresets.json").read_text(encoding="utf-8"))
        self.test_presets = {entry["name"]: entry for entry in self.presets.get("testPresets", [])}

    def test_presets_schema_and_no_tests_action(self) -> None:
        self.assertEqual(self.presets.get("version"), 6)
        self.assertEqual(
            self.presets.get("cmakeMinimumRequired"),
            {"major": 3, "minor": 24, "patch": 0},
        )
        self.assertGreaterEqual(len(self.test_presets), 4)
        for name in ("win-cpu", "win-gpu-smoke", "win-qwen4exp", "linux-cpu"):
            self.assertIn(name, self.test_presets)
        for name, preset in self.test_presets.items():
            with self.subTest(preset=name):
                self.assertEqual(preset.get("execution", {}).get("noTestsAction"), "error")

    def test_gpu_smoke_preset_and_cmake_label_routing(self) -> None:
        preset = self.test_presets["win-gpu-smoke"]
        self.assertEqual(preset.get("execution", {}).get("noTestsAction"), "error")
        self.assertEqual(preset.get("filter", {}).get("include", {}).get("label"), "gpu_smoke")

        cmake_parts = [(REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")]
        tests_cmake = REPO_ROOT / "tests" / "CMakeLists.txt"
        if tests_cmake.is_file():
            cmake_parts.append(tests_cmake.read_text(encoding="utf-8"))
        test_labels = parse_cmake_test_labels("\n".join(cmake_parts))

        selected = {
            name
            for name, labels in test_labels.items()
            if ctest_label_matches(labels, include_regex="gpu_smoke")
        }
        self.assertEqual(selected, GPU_SMOKE_TESTS)

    def test_cpu_presets_filter_cpu_and_exclude_gpu(self) -> None:
        for name in ("win-cpu", "linux-cpu"):
            with self.subTest(preset=name):
                filt = self.test_presets[name].get("filter", {})
                self.assertEqual(filt.get("include", {}).get("label"), "cpu")
                self.assertEqual(filt.get("exclude", {}).get("label"), "gpu")

    def test_cmake_label_routing_includes_cpu_abi_and_excludes_gpu(self) -> None:
        cmake_parts = [(REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")]
        tests_cmake = REPO_ROOT / "tests" / "CMakeLists.txt"
        if tests_cmake.is_file():
            cmake_parts.append(tests_cmake.read_text(encoding="utf-8"))
        cmake_text = "\n".join(cmake_parts)
        test_labels = parse_cmake_test_labels(cmake_text)

        for test_name in CPU_ABI_TESTS:
            self.assertIn(test_name, test_labels)
            self.assertIn("cpu", test_labels[test_name])
            self.assertIn("abi", test_labels[test_name])
            self.assertNotIn("gpu", test_labels[test_name])

        self.assertIn(GPU_ABI_TEST, test_labels)
        self.assertIn("gpu", test_labels[GPU_ABI_TEST])
        self.assertIn("abi", test_labels[GPU_ABI_TEST])
        self.assertNotIn("cpu", test_labels[GPU_ABI_TEST])

        for preset_name in ("win-cpu", "linux-cpu"):
            filt = self.test_presets[preset_name]["filter"]
            include_label = filt["include"]["label"]
            exclude_label = filt["exclude"]["label"]
            selected = {
                name
                for name, labels in test_labels.items()
                if ctest_label_matches(labels, include_label, exclude_label)
            }
            for test_name in CPU_ABI_TESTS:
                self.assertIn(test_name, selected, msg=f"{preset_name} must select {test_name}")
            self.assertNotIn(GPU_ABI_TEST, selected, msg=f"{preset_name} must not select {GPU_ABI_TEST}")
            gpu_selected = [name for name in selected if "gpu" in test_labels[name]]
            self.assertEqual(gpu_selected, [], msg=f"{preset_name} selected GPU tests: {gpu_selected}")


class CleanPathSafetyTests(unittest.TestCase):
    def test_resolve_clean_target_accepts_strict_descendants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            self.assertEqual(aila.resolve_clean_target("build-dg2", root), (root / "build-dg2").resolve())
            self.assertEqual(
                aila.resolve_clean_target("nested/build-dir", root),
                (root / "nested" / "build-dir").resolve(),
            )
            abs_child = str((root / "build-abs").resolve())
            self.assertEqual(aila.resolve_clean_target(abs_child, root), (root / "build-abs").resolve())

    def test_resolve_clean_target_rejects_root_and_outside_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "repo"
            outside = tmp_path / "outside"
            root.mkdir()
            outside.mkdir()

            bad_inputs = [
                ".",
                "",
                "..",
                "../outside",
                "build-dg2/..",
                str(root.resolve()),
                str(outside.resolve()),
            ]
            for bad in bad_inputs:
                with self.subTest(worker_dir=bad):
                    with self.assertRaises(ValueError):
                        aila.resolve_clean_target(bad, root)

    def test_resolve_clean_target_rejects_escaping_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "repo"
            outside = tmp_path / "outside"
            root.mkdir()
            outside.mkdir()
            link = root / "escape-link"
            try:
                os.symlink(outside, link, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("directory symlinks are not available in this environment")

            with self.assertRaises(ValueError):
                aila.resolve_clean_target("escape-link", root)

    def test_cmd_build_clean_rejects_unsafe_paths_without_deleting(self) -> None:
        with tempfile.TemporaryDirectory() as external_dir:
            sentinel = Path(external_dir) / "sentinel.txt"
            sentinel.write_text("keep", encoding="utf-8")

            for bad_dir in (".", "..", external_dir):
                for is_win in (False, True):
                    with self.subTest(bad_dir=bad_dir, is_win=is_win):
                        args = aila.build_parser().parse_args(["build", "--clean", "--build-dir", bad_dir])
                        with (
                            mock.patch.object(aila, "IS_WIN", is_win),
                            mock.patch.object(aila.shutil, "rmtree") as mock_rmtree,
                            mock.patch.object(aila, "run") as mock_run,
                        ):
                            rc = aila.cmd_build(args)
                        self.assertNotEqual(rc, 0)
                        mock_rmtree.assert_not_called()
                        mock_run.assert_not_called()
                        self.assertTrue(sentinel.exists())

    def test_cli_build_clean_rejects_unsafe_paths(self) -> None:
        with tempfile.TemporaryDirectory() as external_dir:
            sentinel = Path(external_dir) / "sentinel.txt"
            sentinel.write_text("keep", encoding="utf-8")

            for bad_dir in (".", "..", external_dir):
                with self.subTest(bad_dir=bad_dir):
                    res = subprocess.run(
                        [
                            sys.executable,
                            str(REPO_ROOT / "scripts" / "aila.py"),
                            "build",
                            "--clean",
                            "--build-dir",
                            bad_dir,
                        ],
                        cwd=str(REPO_ROOT),
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(res.returncode, 0)
                    self.assertIn("Refusing to --clean", res.stderr)
                    self.assertTrue(sentinel.exists())


class ServerOnlyBuildTests(unittest.TestCase):
    def test_linux_server_only_invokes_build_linux_script(self) -> None:
        recorded: list[tuple[list[str], dict[str, str] | None]] = []

        def fake_run(cmd: list[str], cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> int:
            recorded.append((list(cmd), env))
            return 0

        args = aila.build_parser().parse_args([
            "build",
            "--server-only",
            "--server-dir",
            "build-server",
            "--deps-dir",
            "/tmp/deps-prefix",
            "-j",
            "8",
        ])
        with mock.patch.object(aila, "IS_WIN", False), mock.patch.object(aila, "run", side_effect=fake_run):
            rc = aila.cmd_build(args)

        self.assertEqual(rc, 0)
        self.assertEqual(len(recorded), 1)
        cmd, env = recorded[0]
        self.assertEqual(
            cmd,
            [
                "bash",
                str(REPO_ROOT / "tools" / "server" / "build-linux.sh"),
                "--server-only",
                "build-server",
                "/tmp/deps-prefix",
            ],
        )
        self.assertIsNotNone(env)
        assert env is not None
        self.assertEqual(env.get("JOBS"), "8")

    def test_server_only_rejects_incompatible_worker_flags(self) -> None:
        cases = [
            (["build", "--server-only", "--build-dir", "build-dg2"], "--build-dir"),
            (["build", "--server-only", "--aurex-dir", "../Aurex"], "--aurex-dir"),
            (["build", "--server-only", "--with-server"], "--with-server"),
            (["build", "--server-only", "--targets", "AilaWorker"], "--targets"),
            (["build", "--server-only", "--clean"], "--clean"),
        ]
        for argv, flag in cases:
            with self.subTest(flag=flag):
                args = aila.build_parser().parse_args(argv)
                with (
                    mock.patch.object(aila, "IS_WIN", False),
                    mock.patch.object(aila, "run") as mock_run,
                ):
                    rc = aila.cmd_build(args)
                self.assertEqual(rc, 2)
                mock_run.assert_not_called()

    def test_server_only_rejects_windows(self) -> None:
        args = aila.build_parser().parse_args(["build", "--server-only", "--server-dir", "build-server"])
        with mock.patch.object(aila, "IS_WIN", True), mock.patch.object(aila, "run") as mock_run:
            rc = aila.cmd_build(args)
        self.assertEqual(rc, 2)
        mock_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
