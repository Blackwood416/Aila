#!/usr/bin/env python3
"""Cross-platform build & test coordinator for Aila (stdlib only).

Wraps the platform-native build scripts (build.ps1 / tools/server/build.ps1 on Windows,
cmake + tools/server/build-linux.sh on Linux) behind one consistent CLI so developers
and worktrees do not need to memorize per-OS flags or directory names.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
IS_WIN = platform.system() == "Windows"


def run(cmd: list[str], cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> int:
    print(f"[aila.py] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(cwd), env=env)
    return res.returncode


def default_worker_dir(profile: str) -> str:
    if IS_WIN:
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


def default_server_dir(worker_dir: str) -> str:
    if worker_dir.endswith("-main"):
        return "build-main-server"
    if worker_dir == "build-refactor":
        return "build-refactor-server"
    return "build-server"


def resolve_clean_target(worker_dir: str, repo_root: Path = REPO_ROOT) -> Path:
    root = repo_root.resolve()
    candidate = (root / worker_dir).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise ValueError(
            f"Refusing to --clean '{worker_dir}' (resolved to '{candidate}'): "
            f"target must be a subdirectory inside repository root '{root}'."
        )
    return candidate


def cmd_build(args: argparse.Namespace) -> int:
    worker_dir = args.build_dir or default_worker_dir(args.profile)
    server_dir = args.server_dir or default_server_dir(worker_dir)

    if args.server_only:
        incompatible = []
        if args.build_dir:
            incompatible.append("--build-dir")
        if args.aurex_dir:
            incompatible.append("--aurex-dir")
        if args.with_server:
            incompatible.append("--with-server")
        if args.targets:
            incompatible.append("--targets")
        if args.clean:
            incompatible.append("--clean")
        if incompatible:
            print(
                "[aila.py] Error: --server-only cannot be combined with worker-only "
                f"flag(s): {', '.join(incompatible)}.",
                file=sys.stderr,
                flush=True,
            )
            return 2
        if IS_WIN:
            print(
                "[aila.py] Error: --server-only is currently only supported on Linux "
                "(Windows tools/server/build.ps1 requires a worker build directory).",
                file=sys.stderr,
                flush=True,
            )
            return 2
        srv_env = os.environ.copy()
        if args.jobs:
            srv_env["JOBS"] = str(args.jobs)
        srv_cmd = [
            "bash",
            str(REPO_ROOT / "tools" / "server" / "build-linux.sh"),
            "--server-only",
            server_dir,
        ]
        if args.deps_dir:
            srv_cmd.append(args.deps_dir)
        return run(srv_cmd, env=srv_env)

    clean_target: Path | None = None
    if args.clean:
        try:
            clean_target = resolve_clean_target(worker_dir)
        except ValueError as exc:
            print(f"[aila.py] Error: {exc}", file=sys.stderr, flush=True)
            return 2

    if IS_WIN:
        pwsh = shutil.which("pwsh")
        if not pwsh:
            print("[aila.py] Error: PowerShell 7 (pwsh) not found in PATH.", file=sys.stderr)
            return 2

        ps_profile = {"dev": "Dev", "dev-aot": "Dev-AOT", "release": "Release"}[args.profile]
        cmd = [pwsh, "-NoProfile", "-File", str(REPO_ROOT / "build.ps1"),
               "-BuildDir", worker_dir, "-Profile", ps_profile]
        if args.jobs:
            cmd += ["-Jobs", str(args.jobs)]
        if args.aurex_dir:
            cmd += ["-AurexDir", args.aurex_dir]
        if args.targets:
            cmd += ["-Targets", ",".join(args.targets)]
        if args.clean:
            cmd.append("-Clean")

        rc = run(cmd)
        if rc != 0:
            return rc

        if args.with_server:
            srv_cmd = [
                pwsh, "-NoProfile", "-File", str(REPO_ROOT / "tools" / "server" / "build.ps1"),
                "-WorkerBuildDir", worker_dir,
                "-BuildRoot", server_dir,
            ]
            if args.deps_dir:
                srv_cmd += ["-DependencyRoot", args.deps_dir]
            if args.skip_deps:
                srv_cmd.append("-SkipDependencies")
            if args.fresh_server:
                srv_cmd.append("-Fresh")
            if args.jobs:
                srv_cmd += ["-Parallelism", str(args.jobs)]
            rc = run(srv_cmd)
            if rc != 0:
                return rc
        return 0

    # Linux build
    if args.profile == "dev":
        print("[aila.py] Note: Linux uses DG2 AOT preset (linux-dev-aot) for --profile dev.", flush=True)
    preset = "linux-release" if args.profile == "release" else "linux-dev-aot"
    if clean_target is not None and clean_target.exists():
        shutil.rmtree(clean_target)
    cfg_cmd = ["cmake", "--preset", preset, "-B", worker_dir]
    if args.aurex_dir:
        cfg_cmd.append(f"-DAILA_AUREX_DIR={args.aurex_dir}")
    rc = run(cfg_cmd)
    if rc != 0:
        return rc

    bld_cmd = ["cmake", "--build", worker_dir]
    if args.jobs:
        bld_cmd += ["-j", str(args.jobs)]
    if args.targets:
        bld_cmd += ["--target", *args.targets]
    rc = run(bld_cmd)
    if rc != 0:
        return rc

    if args.with_server:
        srv_env = os.environ.copy()
        if args.jobs:
            srv_env["JOBS"] = str(args.jobs)
        srv_cmd = ["bash", str(REPO_ROOT / "tools" / "server" / "build-linux.sh"), worker_dir, server_dir]
        if args.deps_dir:
            srv_cmd.append(args.deps_dir)
        rc = run(srv_cmd, env=srv_env)
        if rc != 0:
            return rc
    return 0


PYTHON_TEST_SUITES: tuple[tuple[str, str], ...] = (
    ("scripts", "test_aila.py"),
    ("scripts", "test_check_include_graph.py"),
    ("scripts", "test_verify.py"),
    ("tests/docs", "test_model_guides_doc_drift.py"),
    ("tests/docs", "test_c_api_docs.py"),
    ("tests/docs", "test_serving_ipc_docs.py"),
    ("tests/python", "test_env_var_docs.py"),
    ("tools/diagnostics", "test_doc_hygiene.py"),
    ("tools/diagnostics", "test_execution_trace.py"),
    ("tools/server", "test_gpu_run_guard.py"),
    ("tools/server", "test_script_defaults.py"),
    ("tools/server", "test_service_baseline.py"),
    ("tools/server", "test_service_benchmark.py"),
)

CMAKE_SCRIPT_TESTS: tuple[str, ...] = (
    "tests/cmake/RuntimeDllSelectionTests.cmake",
    "tests/cmake/LayeredSublibsTopologyTests.cmake",
)

WEBUI_TEST_SUITES: tuple[str, ...] = (
    "tests/server/webui_streaming_scanners_test.js",
    "tests/server/webui_markdown_test.js",
    "tests/server/webui_markdown_cache_test.js",
    "tests/server/webui_targeted_updates_test.js",
    "tests/server/webui_i18n_test.js",
    "tests/server/webui_health_pill_test.js",
    "tests/server/webui_drawer_reflow_test.js",
    "tests/server/webui_pollers_test.js",
    "tests/server/webui_monitor_render_test.js",
    "tests/server/webui_edit_storage_test.js",
    "tests/server/webui_clipboard_test.js",
    "tests/server/webui_media_config_sync_test.js",
    "tests/server/webui_env_tier_test.js",
    "tests/server/webui_env_panel_test.js",
    "tests/server/webui_vision_image_test.js",
    "tests/server/webui_mic_lifecycle_test.js",
    "tests/server/webui_tts_lifecycle_test.js",
    "tests/server/webui_media_lab_lifecycle_test.js",
    "tests/server/webui_sse_stream_test.js",
)

WEBUI_BROWSER_TEST_SUITES: tuple[str, ...] = (
    "tests/server/webui_delete_a11y_test.py",
    "tests/server/webui_env_tier_a11y_test.py",
    "tests/server/webui_katex_lazy_test.py",
    "tests/server/webui_vision_image_browser_test.py",
)

SOCKET_FAKE_SUITES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("socket", "tests/server/socket_tests.py", ("--mode", "fake")),
    ("config-models", "tests/server/config_models_socket_tests.py", ()),
    ("dp", "tests/server/dp_socket_tests.py", ()),
    ("tool", "tests/server/tool_socket_tests.py", ("--mode", "fake")),
    ("batching", "tests/server/batching_socket_tests.py", ()),
    ("memory", "tests/server/memory_socket_tests.py", ()),
    ("pd", "tests/server/pd_socket_tests.py", ()),
)


def has_playwright() -> bool:
    if importlib.util.find_spec("playwright") is None:
        return False
    return importlib.util.find_spec("playwright.sync_api") is not None


def cmd_test(args: argparse.Namespace) -> int:
    worker_dir = args.build_dir or default_worker_dir(args.profile)
    server_dir = args.server_dir or default_server_dir(worker_dir)
    ran_steps: list[str] = []

    def fail(step: str, code: int) -> int:
        print(f"[aila.py] FAIL: {step} exited with code {code}", file=sys.stderr, flush=True)
        return code

    if args.suite in ("python", "portable", "all"):
        for directory, pattern in PYTHON_TEST_SUITES:
            step = f"python:{directory}/{pattern}"
            rc = run([
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                str(REPO_ROOT / directory),
                "-p",
                pattern,
                "-v",
            ])
            if rc != 0:
                return fail(step, rc)
            ran_steps.append(step)

    if args.suite in ("cmake-scripts", "portable", "all"):
        for script in CMAKE_SCRIPT_TESTS:
            step = f"cmake-scripts:{script}"
            rc = run(["cmake", "-P", str(REPO_ROOT / script)])
            if rc != 0:
                return fail(step, rc)
            ran_steps.append(step)

    if args.suite in ("webui", "portable", "all"):
        node = shutil.which("node")
        if not node:
            print("[aila.py] Error: Node.js (node) not found in PATH.", file=sys.stderr, flush=True)
            return fail("webui", 2)
        for script in WEBUI_TEST_SUITES:
            step = f"webui:{script}"
            rc = run([node, str(REPO_ROOT / script)])
            if rc != 0:
                return fail(step, rc)
            ran_steps.append(step)

    if args.suite == "webui-browser":
        if not has_playwright():
            print(
                "[aila.py] Error: Python package 'playwright' is not installed.\n"
                "Install Playwright and Chromium before running --suite webui-browser:\n"
                f"  {sys.executable} -m pip install playwright\n"
                f"  {sys.executable} -m playwright install chromium",
                file=sys.stderr,
                flush=True,
            )
            return fail("webui-browser", 2)
        for script in WEBUI_BROWSER_TEST_SUITES:
            script_path = REPO_ROOT / script
            step = f"webui-browser:{script}"
            rc = run([
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                str(script_path.parent),
                "-p",
                script_path.name,
                "-v",
            ])
            if rc != 0:
                return fail(step, rc)
            ran_steps.append(step)

    if args.suite in ("cpu", "all"):
        rc = run([
            "ctest",
            "--test-dir",
            worker_dir,
            "-L",
            "cpu",
            "-LE",
            "gpu",
            "--output-on-failure",
            "--no-tests=error",
        ])
        if rc != 0:
            return fail("cpu", rc)
        ran_steps.append("cpu")

    if args.suite in ("gpu-smoke",):
        rc = run([
            "ctest",
            "--test-dir",
            worker_dir,
            "-L",
            "gpu_smoke",
            "--output-on-failure",
            "--no-tests=error",
        ])
        if rc != 0:
            return fail("gpu-smoke", rc)
        ran_steps.append("gpu-smoke")

    if args.suite in ("qwen4exp",):
        rc = run([
            "ctest",
            "--test-dir",
            worker_dir,
            "-L",
            "qwen4_exp",
            "--output-on-failure",
            "--no-tests=error",
        ])
        if rc != 0:
            return fail("qwen4exp", rc)
        ran_steps.append("qwen4exp")

    if args.suite in ("server", "server-all", "all"):
        cmd = ["ctest", "--test-dir", server_dir, "--output-on-failure", "--no-tests=error"]
        if IS_WIN:
            cmd += ["-C", "Release"]
        rc = run(cmd)
        if rc != 0:
            return fail("server", rc)
        ran_steps.append("server")

    if args.suite in ("socket-fake", "server-all", "all"):
        srv_bin = Path(server_dir) / ("AilaServer.exe" if IS_WIN else "AilaServer")
        fake_bin = (Path(worker_dir) / "AilaFakeInferenceWorker.exe") if IS_WIN else (Path(server_dir) / "AilaFakeInferenceWorker")
        output_root = Path(server_dir) / "socket-tests-fake"
        for name, script, extra_args in SOCKET_FAKE_SUITES:
            suite_output = output_root / name
            if suite_output.exists():
                shutil.rmtree(suite_output)
            step = f"socket-fake:{name}"
            rc = run([
                sys.executable,
                str(REPO_ROOT / script),
                "--server", str(srv_bin),
                "--worker", str(fake_bin),
                *extra_args,
                "--output", str(suite_output),
            ])
            if rc != 0:
                return fail(step, rc)
            ran_steps.append(step)

    print(f"[aila.py] PASS ({args.suite}): {', '.join(ran_steps)}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aila.py", description="Unified Aila build & test coordinator.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Build Aila runtime/worker and optionally AilaServer")
    pb.add_argument("--profile", choices=["dev", "dev-aot", "release"], default="dev-aot")
    pb.add_argument("--build-dir", help="Override worker/core build directory")
    pb.add_argument("--server-dir", help="Override server build directory")
    pb.add_argument("--deps-dir", help="Override server dependency root (Win -DependencyRoot / Linux deps-prefix)")
    pb.add_argument("--aurex-dir", help="Override path to sibling Aurex repo")
    pb.add_argument("--with-server", action="store_true", help="Also build AilaServer")
    pb.add_argument(
        "--server-only",
        action="store_true",
        help="Build host-only AilaServer without building AilaWorker (Linux)",
    )
    pb.add_argument("--skip-deps", action="store_true", help="Skip server dependency bootstrap (Windows)")
    pb.add_argument("--fresh-server", action="store_true", help="Force --fresh on server CMake configure (Windows)")
    pb.add_argument("--clean", action="store_true", help="Clean worker build directory first")
    pb.add_argument("-j", "--jobs", type=int, help="Parallel build jobs")
    pb.add_argument("--targets", nargs="*", help="Specific CMake targets to build")
    pb.set_defaults(func=cmd_build)

    pt = sub.add_parser(
        "test",
        help="Run Python, CMake script, WebUI, WebUI browser, CTest, and fake-worker socket test suites",
    )
    pt.add_argument(
        "--suite",
        choices=[
            "python",
            "cmake-scripts",
            "webui",
            "webui-browser",
            "portable",
            "cpu",
            "server",
            "socket-fake",
            "server-all",
            "gpu-smoke",
            "qwen4exp",
            "all",
        ],
        default="all",
    )
    pt.add_argument("--profile", choices=["dev", "dev-aot", "release"], default="dev-aot")
    pt.add_argument("--build-dir", help="Override worker/core build directory")
    pt.add_argument("--server-dir", help="Override server build directory")
    pt.set_defaults(func=cmd_test)

    return p


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
