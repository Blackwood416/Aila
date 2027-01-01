#!/usr/bin/env python3
"""Unit and regression tests for scripts/check_include_graph.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import check_include_graph as cig

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write(root: Path, rel: str, content: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


class CheckIncludeGraphTests(unittest.TestCase):
    def test_real_repository_is_acyclic_and_clean(self) -> None:
        report = cig.check_repo(REPO_ROOT)
        self.assertEqual(report.cycles, [], cig.format_report(report))
        self.assertEqual(report.violations, [], cig.format_report(report))
        self.assertTrue(report.ok, cig.format_report(report))
        self.assertIn("src/base", report.modules)
        self.assertIn("include/types", report.modules)
        self.assertIn("include/engine", report.modules)

    def test_detects_injected_cross_module_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/core/A.hpp", '#pragma once\n#include "utils/B.hpp"\n')
            _write(root, "src/utils/B.hpp", '#pragma once\n#include "core/A.hpp"\n')

            report = cig.check_repo(root)
            self.assertFalse(report.ok)
            self.assertEqual(report.cycles, [["src/core", "src/utils"]])
            formatted = cig.format_report(report)
            self.assertIn("src/core/A.hpp:2", formatted)
            self.assertIn("src/utils/B.hpp:2", formatted)

    def test_detects_engine_header_src_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/core/Context.hpp", "#pragma once\n")
            _write(root, "include/engine/Engine.hpp", '#pragma once\n#include "../src/core/Context.hpp"\n')

            report = cig.check_repo(root)
            self.assertFalse(report.ok)
            self.assertTrue(any("Public header leak" in v for v in report.violations))

    def test_detects_ipc_forbidden_ops_and_generation_includes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/ops/CpuTilePool.hpp", "#pragma once\n")
            _write(root, "src/generation/ThinkingBudget.hpp", "#pragma once\n")
            _write(root, "src/ipc/SharedMemorySegment.cpp", '#include "ops/CpuTilePool.hpp"\n')
            _write(root, "src/ipc/InferenceProtocol.hpp", '#include "generation/ThinkingBudget.hpp"\n')

            report = cig.check_repo(root)
            self.assertFalse(report.ok)
            self.assertEqual(len(report.violations), 2)
            self.assertTrue(any("src/ops" in v for v in report.violations))
            self.assertTrue(any("src/generation" in v for v in report.violations))

    def test_detects_base_outgoing_edge_and_sycl_include(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/core/Context.hpp", "#pragma once\n")
            _write(
                root,
                "src/base/BadBase.hpp",
                '#pragma once\n#include <sycl/sycl.hpp>\n#include "core/Context.hpp"\n',
            )

            report = cig.check_repo(root)
            self.assertFalse(report.ok)
            self.assertTrue(any("forbidden compute header" in v for v in report.violations))
            self.assertTrue(any("zero outgoing internal module edges" in v for v in report.violations))

    def test_ignores_commented_out_includes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/core/A.hpp", '#pragma once\n// #include "utils/B.hpp"\n')
            _write(root, "src/utils/B.hpp", '#pragma once\n/* #include "core/A.hpp" */\n')

            report = cig.check_repo(root)
            self.assertTrue(report.ok, cig.format_report(report))


    def test_detects_submodule_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/core/Context.hpp", '#pragma once\n#include "core/pipeline/Pipe.hpp"\n')
            _write(root, "src/core/pipeline/Pipe.hpp", '#pragma once\n#include "core/Context.hpp"\n')

            report = cig.check_repo(root)
            self.assertFalse(report.ok)
            self.assertEqual(report.cycles, [["src/core", "src/core/pipeline"]])

    def test_detects_server_core_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/core/Context.hpp", "#pragma once\n")
            _write(root, "src/server/HttpServer.cpp", '#include "core/Context.hpp"\n')

            report = cig.check_repo(root)
            self.assertFalse(report.ok)
            self.assertTrue(any("src/server/ must not depend on src/core/" in v for v in report.violations))

    def test_detects_cross_family_private_ops_violation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/ops/qwen4_exp/QsaIndexerOps.hpp", "#pragma once\n")
            _write(root, "src/models/qwen3/Qwen3Backend.cpp", '#include "ops/qwen4_exp/QsaIndexerOps.hpp"\n')
            _write(root, "src/ops/Ops.hpp", '#pragma once\n#include "ops/qwen4_exp/QsaIndexerOps.hpp"\n')

            report = cig.check_repo(root)
            self.assertFalse(report.ok)
            self.assertEqual(len(report.violations), 2)
            self.assertTrue(all("Cross-family private ops violation" in v for v in report.violations))

    def test_detects_non_engine_public_header_src_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/core/Context.hpp", "#pragma once\n")
            _write(
                root,
                "include/types/Types.hpp",
                '#pragma once\n#include "../src/core/Context.hpp"\n#include "core/Context.hpp"\n',
            )

            report = cig.check_repo(root)
            self.assertFalse(report.ok)
            self.assertEqual(len(report.violations), 2)
            self.assertTrue(all("Public header leak: include/types/Types.hpp:" in v for v in report.violations))

    def test_detects_server_forbidden_compute_and_inference_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/models/qwen3/Qwen3Backend.hpp", "#pragma once\n")
            _write(root, "src/ops/Ops.hpp", "#pragma once\n")
            _write(root, "src/ops/moe/MoeOps.hpp", "#pragma once\n")
            _write(root, "src/engine/BackendFactory.hpp", "#pragma once\n")
            _write(root, "src/inference/Session.hpp", "#pragma once\n")
            _write(root, "src/memory/KvSlotTable.hpp", "#pragma once\n")
            _write(root, "src/memory/moe_cache/VramBudget.hpp", "#pragma once\n")
            _write(
                root,
                "src/server/HttpServer.cpp",
                (
                    '#include "models/qwen3/Qwen3Backend.hpp"\n'
                    '#include "ops/Ops.hpp"\n'
                    '#include "ops/moe/MoeOps.hpp"\n'
                    '#include "engine/BackendFactory.hpp"\n'
                    '#include "inference/Session.hpp"\n'
                    '#include "memory/KvSlotTable.hpp"\n'
                    '#include "memory/moe_cache/VramBudget.hpp"\n'
                ),
            )

            report = cig.check_repo(root)
            self.assertFalse(report.ok)
            self.assertEqual(len(report.violations), 7)
            for forbidden in ("src/models/", "src/ops/", "src/engine/", "src/inference/", "src/memory/"):
                self.assertTrue(
                    any(f"src/server/ must not depend on {forbidden}" in v for v in report.violations),
                    f"Missing violation for {forbidden}: {report.violations}",
                )

    def test_allows_permitted_server_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/base/VisionLimits.hpp", "#pragma once\n")
            _write(root, "src/chat/ChatCodec.hpp", "#pragma once\n")
            _write(root, "src/ipc/InferenceProtocol.hpp", "#pragma once\n")
            _write(root, "src/runtime/InferenceClient.hpp", "#pragma once\n")
            _write(root, "src/utils/Logger.hpp", "#pragma once\n")
            _write(
                root,
                "src/server/HttpServer.cpp",
                (
                    '#include "base/VisionLimits.hpp"\n'
                    '#include "chat/ChatCodec.hpp"\n'
                    '#include "ipc/InferenceProtocol.hpp"\n'
                    '#include "runtime/InferenceClient.hpp"\n'
                    '#include "utils/Logger.hpp"\n'
                ),
            )

            report = cig.check_repo(root)
            self.assertTrue(report.ok, cig.format_report(report))

    def test_detects_inference_ipc_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/ipc/InferenceProtocol.hpp", "#pragma once\n")
            _write(root, "src/inference/Session.cpp", '#include "ipc/InferenceProtocol.hpp"\n')

            report = cig.check_repo(root)
            self.assertFalse(report.ok)
            self.assertEqual(len(report.violations), 1)
            self.assertTrue(any("src/inference/ must not depend on src/ipc/" in v for v in report.violations))

    def test_detects_dory2_cross_family_private_ops_violation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/ops/dory2/Dory2Ops.hpp", "#pragma once\n")
            _write(root, "src/models/dory2/Dory2Backend.cpp", '#include "ops/dory2/Dory2Ops.hpp"\n')
            _write(root, "src/models/qwen3/Qwen3Backend.cpp", '#include "ops/dory2/Dory2Ops.hpp"\n')
            _write(root, "src/ops/Ops.hpp", '#pragma once\n#include "ops/dory2/Dory2Ops.hpp"\n')

            report = cig.check_repo(root)
            self.assertFalse(report.ok)
            self.assertEqual(len(report.violations), 2)
            self.assertTrue(all("Cross-family private ops violation" in v for v in report.violations))
            self.assertTrue(any("src/models/qwen3/Qwen3Backend.cpp" in v for v in report.violations))
            self.assertTrue(any("src/ops/Ops.hpp" in v for v in report.violations))


if __name__ == "__main__":
    unittest.main()
