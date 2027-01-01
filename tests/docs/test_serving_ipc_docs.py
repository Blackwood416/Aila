#!/usr/bin/env python3
"""Portable CI drift checks for serving, multi-GPU, IPC v2, and scheduling docs.

Uses Python 3.12 standard library modules only so it runs cleanly on both
ubuntu-latest and windows-latest in Portable CI without building C++ targets.
"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

IPC_PROTOCOL_HPP = REPO_ROOT / "src" / "ipc" / "InferenceProtocol.hpp"
IPC_PROTOCOL_CPP = REPO_ROOT / "src" / "ipc" / "InferenceProtocol.cpp"
BACKEND_CATALOG_HPP = REPO_ROOT / "src" / "runtime" / "BackendCatalog.hpp"
BACKEND_CATALOG_CPP = REPO_ROOT / "src" / "runtime" / "BackendCatalog.cpp"
SERVER_CONFIG_CPP = REPO_ROOT / "src" / "server" / "ServerConfig.cpp"
SERVER_CONFIG_STORE_CPP = REPO_ROOT / "src" / "server" / "ServerConfigStore.cpp"
SERVER_CLI_RESOLVER_CPP = REPO_ROOT / "src" / "server" / "ServerCliResolver.cpp"
REQUEST_RUNNER_CPP = REPO_ROOT / "src" / "server" / "RequestRunner.cpp"
ENV_CATALOG_CPP = REPO_ROOT / "src" / "server" / "EnvCatalog.cpp"
THINKING_BUDGET_HPP = REPO_ROOT / "src" / "base" / "ThinkingBudget.hpp"
MODELS_DIR = REPO_ROOT / "src" / "models"
KV_SLOT_TABLE_HPP = REPO_ROOT / "src" / "memory" / "KvSlotTable.hpp"
BATCH_SLOT_MANAGER_HPP = REPO_ROOT / "src" / "memory" / "BatchSlotManager.hpp"
TESTS_CMAKE = REPO_ROOT / "tests" / "CMakeLists.txt"

IPC_V2_MD = REPO_ROOT / "docs" / "serving" / "ipc-v2.md"
INFERENCE_SERVER_MD = REPO_ROOT / "docs" / "serving" / "inference-server.md"
MULTI_GPU_MD = REPO_ROOT / "docs" / "serving" / "multi-gpu.md"
SESSIONS_SCHEDULING_MD = REPO_ROOT / "docs" / "internals" / "sessions-and-scheduling.md"

BATCH_DECODE_CLASS_RE = re.compile(
    r"\b(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:[^{]*\bIBatchDecodeCapability\b",
    re.DOTALL,
)
SUPPORTS_DECODE_BATCH_IMPL_RE = re.compile(
    r"bool\s+SupportsDecodeBatch\s*\(\s*\)\s*const(?:\s+noexcept)?\s+override\s*\{\s*return\s+(true|false)\s*;\s*\}"
)
P3B_BATCH_SUBSTRATE_SYMBOLS = {
    "KvSlotTable",
    "BatchSlotManager",
    "BatchSlotHandle",
    "PrepareBatch",
    "CommitBatch",
    "BatchPlanCache",
    "BatchArgmaxBuffer",
}
P3B_BATCH_TEST_TARGETS = {
    "AilaBatchSlotManagerTests",
    "AilaMuseGlimmerTests",
}


def strip_cpp_comments(source: str) -> str:
    """Remove C/C++ block and line comments while preserving string literals and newlines."""
    pattern = re.compile(
        r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*',
        re.DOTALL,
    )

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith(("/*", "//")):
            return "\n" * token.count("\n")
        return token

    return pattern.sub(_replace, source)


def extract_brace_block(source: str, open_brace_index: int) -> str:
    """Return the content inside balanced braces starting at open_brace_index."""
    if open_brace_index < 0 or open_brace_index >= len(source) or source[open_brace_index] != "{":
        raise ValueError("open_brace_index must point to '{'")
    depth = 0
    in_string: str | None = None
    escaped = False
    for idx in range(open_brace_index, len(source)):
        ch = source[idx]
        if in_string is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_string:
                in_string = None
            continue
        if ch in ('"', "'"):
            in_string = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[open_brace_index + 1 : idx]
    raise ValueError("Unbalanced braces while parsing C++ source")


def extract_function_body(source: str, signature_pattern: str) -> str:
    """Extract the brace-delimited body of a C++ function matching signature_pattern."""
    cleaned = strip_cpp_comments(source)
    match = re.search(signature_pattern + r"[^{]*\{", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"Could not find function matching {signature_pattern!r}")
    return extract_brace_block(cleaned, match.end() - 1)


def extract_string_view_constants(hpp_source: str) -> dict[str, str]:
    """Extract constexpr std::string_view constants from a C++ header."""
    cleaned = strip_cpp_comments(hpp_source)
    constants: dict[str, str] = {}
    for match in re.finditer(
        r'\bconstexpr\s+std::string_view\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"([^"]+)"\s*;',
        cleaned,
    ):
        constants[match.group(1)] = match.group(2)
    return constants


def extract_ipc_capabilities(cpp_source: str, hpp_source: str) -> set[str]:
    """Extract all capabilities from default_capabilities(), supported_capabilities(), and model_capability()."""
    constants = extract_string_view_constants(hpp_source)
    capabilities: set[str] = set()

    default_body = extract_function_body(cpp_source, r"std::vector<std::string>\s+default_capabilities\s*\(\s*\)")
    for literal in re.findall(r'"([^"]+)"', default_body):
        capabilities.add(literal)

    supported_body = extract_function_body(cpp_source, r"std::vector<std::string>\s+supported_capabilities\s*\(\s*\)")
    for match in re.finditer(r'emplace_back\s*\(\s*(?:"([^"]+)"|([A-Za-z_][A-Za-z0-9_]*))\s*\)', supported_body):
        literal, ident = match.group(1), match.group(2)
        if literal is not None:
            capabilities.add(literal)
        elif ident in constants:
            capabilities.add(constants[ident])
        else:
            raise ValueError(f"Unknown capability constant in supported_capabilities(): {ident}")

    model_body = extract_function_body(cpp_source, r"std::string_view\s+model_capability\s*\([^)]*\)")
    for match in re.finditer(r'\breturn\s+"([^"]+)"\s*;', model_body):
        capabilities.add(match.group(1))

    return capabilities


def extract_ipc_method_names(cpp_source: str) -> set[str]:
    """Extract all wire method names from MethodNames[] in InferenceProtocol.cpp."""
    cleaned = strip_cpp_comments(cpp_source)
    match = re.search(r"\bMethodNames\s*\[\s*\]\s*=\s*\{", cleaned)
    if not match:
        raise ValueError("Could not find MethodNames[] in InferenceProtocol.cpp")
    body = extract_brace_block(cleaned, match.end() - 1)
    return set(re.findall(r'"([^"]+)"', body))


def extract_server_backends(cpp_source: str) -> set[str]:
    """Extract all concrete backend names from IsConcreteBackend() in ServerConfig.cpp."""
    body = extract_function_body(cpp_source, r"\bbool\s+IsConcreteBackend\s*\([^)]*\)")
    return set(re.findall(r'value\s*==\s*"([^"]+)"', body))


def extract_dflash2_quants(cpp_source: str) -> set[str]:
    """Extract all accepted --dflash2-quant values from ServerConfig.cpp."""
    cleaned = strip_cpp_comments(cpp_source)
    match = re.search(r'name\s*==\s*"--dflash2-quant"\s*\)\s*\{', cleaned)
    if not match:
        raise ValueError("Could not find --dflash2-quant parser branch in ServerConfig.cpp")
    body = extract_brace_block(cleaned, match.end() - 1)
    return set(re.findall(r'ql\s*!=\s*"([^"]+)"', body))


def extract_sessions_bounds(cpp_source: str) -> tuple[int, int]:
    """Extract (min_sessions, max_sessions) for restart_required.sessions in ServerConfig.cpp."""
    cleaned = strip_cpp_comments(cpp_source)
    match = re.search(
        r"if\s*\(\s*config\.sessions\s*<\s*(\d+)\s*\|\|\s*config\.sessions\s*>\s*(\d+)\s*\)\s*\{[^}]*restart_required\.sessions",
        cleaned,
        re.DOTALL,
    )
    if not match:
        raise ValueError("Could not find restart_required.sessions bounds in ServerConfig.cpp")
    return int(match.group(1)), int(match.group(2))


def extract_backend_catalog_entries(cpp_source: str, hpp_source: str) -> list[tuple[str, str, bool]]:
    """Extract (backend_id, modality, supports_pd) entries from GetBackendCatalog()."""
    constants = extract_string_view_constants(hpp_source)
    body = extract_function_body(cpp_source, r"GetBackendCatalog\s*\(\s*\)")
    match = re.search(r"\bkCatalog\s*=\s*\{", body)
    if not match:
        raise ValueError("Could not find kCatalog initializer in BackendCatalog.cpp")
    catalog_body = extract_brace_block(body, match.end() - 1)
    entries: list[tuple[str, str, bool]] = []
    idx = 0
    while idx < len(catalog_body):
        open_idx = catalog_body.find("{", idx)
        if open_idx == -1:
            break
        entry_body = extract_brace_block(catalog_body, open_idx)
        idx = open_idx + len(entry_body) + 2
        fields = [f.strip() for f in entry_body.split(",") if f.strip()]
        if len(fields) < 16:
            continue
        id_token = fields[0]
        if id_token.startswith('"') and id_token.endswith('"'):
            backend_id = id_token[1:-1]
        elif id_token in constants:
            backend_id = constants[id_token]
        else:
            raise ValueError(f"Unknown backend ID token in BackendCatalog.cpp: {id_token}")
        modality = fields[2]
        supports_pd = fields[14] == "true"
        entries.append((backend_id, modality, supports_pd))
    if not entries:
        raise ValueError("Could not extract any entries from BackendCatalog.cpp")
    return entries


def extract_pd_rejected_backends(cpp_source: str, hpp_source: str) -> set[str]:
    """Extract LLM backends with supportsPd=false from BackendCatalog.cpp."""
    entries = extract_backend_catalog_entries(cpp_source, hpp_source)
    return {
        backend_id
        for backend_id, modality, supports_pd in entries
        if modality == "BackendModality::Llm" and not supports_pd
    }


def extract_thinking_budget_fields(hpp_source: str) -> set[str]:
    """Extract member field names from struct ThinkingBudgetOptions."""
    cleaned = strip_cpp_comments(hpp_source)
    match = re.search(r"\bstruct\s+ThinkingBudgetOptions\s*\{", cleaned)
    if not match:
        raise ValueError("Could not find struct ThinkingBudgetOptions")
    body = extract_brace_block(cleaned, match.end() - 1)
    fields: set[str] = set()
    for line in body.splitlines():
        stmt = line.strip()
        if not stmt or not stmt.endswith(";"):
            continue
        field_match = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:=[^;]*)?;$", stmt)
        if field_match:
            fields.add(field_match.group(1))
    return fields


def find_missing_tokens(tokens: set[str], doc_text: str) -> list[str]:
    """Return sorted tokens not present as standalone code/identifier tokens in doc_text."""
    missing: list[str] = []
    for token in sorted(tokens):
        pattern = rf"(?<![A-Za-z0-9_.-]){re.escape(token)}(?![A-Za-z0-9_.-])"
        if not re.search(pattern, doc_text):
            missing.append(token)
    return missing


def discover_batch_decode_backends(models_dir: Path = MODELS_DIR) -> set[str]:
    """Scan src/models/**/*.hpp for classes implementing IBatchDecodeCapability."""
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Expected models directory at {models_dir}")
    backends: set[str] = set()
    for header_path in sorted(models_dir.rglob("*.hpp")):
        if header_path.name in {"BackendCapabilities.hpp", "IModelBackend.hpp"}:
            continue
        cleaned = strip_cpp_comments(header_path.read_text(encoding="utf-8"))
        matches = list(BATCH_DECODE_CLASS_RE.finditer(cleaned))
        if not matches:
            continue
        override_match = SUPPORTS_DECODE_BATCH_IMPL_RE.search(cleaned)
        if override_match and override_match.group(1) == "false":
            continue
        for match in matches:
            backends.add(match.group(1))
    return backends


def extract_env_catalog_default(env_catalog_cpp: str, var_name: str) -> str:
    """Extract the default value string for var_name from src/server/EnvCatalog.cpp."""
    cleaned = strip_cpp_comments(env_catalog_cpp)
    pattern = re.compile(
        rf'\{{\s*"{re.escape(var_name)}"\s*,\s*"[^"]*"\s*,\s*"[^"]*"\s*,\s*"([^"]*)"',
        re.DOTALL,
    )
    match = pattern.search(cleaned)
    if not match:
        raise ValueError(f"Could not find {var_name} entry in EnvCatalog.cpp")
    return match.group(1)


def validate_sessions_batch_docs(doc_text: str, batch_backends: set[str]) -> list[str]:
    """Verify sessions-and-scheduling.md documents P3-B substrate, batch backends, and tests."""
    errors: list[str] = []
    missing_symbols = find_missing_tokens(P3B_BATCH_SUBSTRATE_SYMBOLS, doc_text)
    if missing_symbols:
        errors.append(f"Missing P3-B batching substrate symbols: {missing_symbols}")

    missing_backends = find_missing_tokens(batch_backends, doc_text)
    if missing_backends:
        errors.append(f"Missing IBatchDecodeCapability backends: {missing_backends}")

    missing_tests = find_missing_tokens(P3B_BATCH_TEST_TARGETS, doc_text)
    if missing_tests:
        errors.append(f"Missing batch verification CTest targets: {missing_tests}")

    return errors


def validate_q35_prefill_env_docs(doc_text: str, expected_step_default: str = "64") -> list[str]:
    """Verify sessions-and-scheduling.md accurately distinguishes AILA_PREFILL_CHUNK and AILA_Q35_PREFILL_STEP."""
    errors: list[str] = []
    missing_vars = find_missing_tokens(
        {"AILA_PREFILL_CHUNK", "AILA_Q35_PREFILL_CHUNK", "AILA_Q35_PREFILL_STEP"},
        doc_text,
    )
    if missing_vars:
        errors.append(f"Missing Qwen3.5 prefill environment variables: {missing_vars}")

    if re.search(r"AILA_Q35_PREFILL_STEP[^.\n;]*prefill\s+chunk", doc_text, re.IGNORECASE):
        errors.append(
            "docs/internals/sessions-and-scheduling.md must not describe AILA_Q35_PREFILL_STEP as prefill chunking"
        )

    if not re.search(
        r"AILA_PREFILL_CHUNK[^\n]*prefill\s+chunk",
        doc_text,
        re.IGNORECASE,
    ):
        errors.append(
            "docs/internals/sessions-and-scheduling.md must document AILA_PREFILL_CHUNK as configuring prefill chunking"
        )

    if not re.search(
        rf"AILA_Q35_PREFILL_STEP[^\n]*checkpoint\s+interval[^\n]*`?{re.escape(expected_step_default)}`?",
        doc_text,
        re.IGNORECASE,
    ):
        errors.append(
            "docs/internals/sessions-and-scheduling.md must document AILA_Q35_PREFILL_STEP as "
            f"the DeltaNet recurrent-state checkpoint interval (default {expected_step_default})"
        )

    return errors


class ServingAndIpcDocsDriftTests(unittest.TestCase):
    def test_ipc_v2_capabilities_methods_and_telemetry_documented(self) -> None:
        hpp = IPC_PROTOCOL_HPP.read_text(encoding="utf-8")
        cpp = IPC_PROTOCOL_CPP.read_text(encoding="utf-8")
        doc = IPC_V2_MD.read_text(encoding="utf-8")

        capabilities = extract_ipc_capabilities(cpp, hpp)
        methods = extract_ipc_method_names(cpp)

        self.assertGreaterEqual(len(capabilities), 25, f"Expected >= 25 IPC v2 capabilities, got {len(capabilities)}")
        self.assertGreaterEqual(len(methods), 20, f"Expected >= 20 IPC v2 methods, got {len(methods)}")

        missing_caps = find_missing_tokens(capabilities, doc)
        self.assertEqual(
            missing_caps,
            [],
            f"Undocumented IPC v2 capabilities in docs/serving/ipc-v2.md: {missing_caps}",
        )

        missing_methods = find_missing_tokens(methods, doc)
        self.assertEqual(
            missing_methods,
            [],
            f"Undocumented IPC v2 MethodNames in docs/serving/ipc-v2.md: {missing_methods}",
        )

        for symbol in ("EventKind::Telemetry", "ModelInfo.telemetry", "toolCallGuard"):
            self.assertIn(
                symbol,
                doc,
                f"docs/serving/ipc-v2.md must document {symbol}",
            )

    def test_inference_server_backends_dflash2_and_sessions_documented(self) -> None:
        catalog_hpp = BACKEND_CATALOG_HPP.read_text(encoding="utf-8")
        catalog_cpp = BACKEND_CATALOG_CPP.read_text(encoding="utf-8")
        cli_cpp = SERVER_CLI_RESOLVER_CPP.read_text(encoding="utf-8")
        store_cpp = SERVER_CONFIG_STORE_CPP.read_text(encoding="utf-8")
        doc = INFERENCE_SERVER_MD.read_text(encoding="utf-8")

        backends = {entry[0] for entry in extract_backend_catalog_entries(catalog_cpp, catalog_hpp)} | {"auto"}
        self.assertGreaterEqual(len(backends), 14, f"Expected >= 14 backends, got {len(backends)}")
        missing_backends = find_missing_tokens(backends, doc)
        self.assertEqual(
            missing_backends,
            [],
            f"Undocumented --backend values in docs/serving/inference-server.md: {missing_backends}",
        )

        quants = extract_dflash2_quants(cli_cpp)
        self.assertGreaterEqual(len(quants), 14, f"Expected >= 14 --dflash2-quant values, got {len(quants)}")
        missing_quants = find_missing_tokens(quants, doc)
        self.assertEqual(
            missing_quants,
            [],
            f"Undocumented --dflash2-quant values in docs/serving/inference-server.md: {missing_quants}",
        )

        min_s, max_s = extract_sessions_bounds(store_cpp)
        expected_range = f"{min_s}..{max_s}"
        self.assertRegex(
            doc,
            rf"restart_required\.sessions[^\n]*`?{re.escape(expected_range)}`?",
            f"docs/serving/inference-server.md must document restart_required.sessions range {expected_range}",
        )
        self.assertNotRegex(
            doc,
            r"restart_required\.sessions`?\s+capped\s+at\s+`?1\.\.4`?",
            "docs/serving/inference-server.md must not contain stale 1..4 restart_required.sessions cap",
        )

    def test_multi_gpu_pd_restrictions_and_health_dp_workers_documented(self) -> None:
        catalog_hpp = BACKEND_CATALOG_HPP.read_text(encoding="utf-8")
        catalog_cpp = BACKEND_CATALOG_CPP.read_text(encoding="utf-8")
        runner_cpp = strip_cpp_comments(REQUEST_RUNNER_CPP.read_text(encoding="utf-8"))
        doc = MULTI_GPU_MD.read_text(encoding="utf-8")

        pd_rejected = extract_pd_rejected_backends(catalog_cpp, catalog_hpp)
        self.assertGreaterEqual(len(pd_rejected), 3, f"Expected >= 3 PD-rejected backends, got {pd_rejected}")
        missing_pd = find_missing_tokens(pd_rejected, doc)
        self.assertEqual(
            missing_pd,
            [],
            f"Undocumented PD-rejected backends in docs/serving/multi-gpu.md: {missing_pd}",
        )

        self.assertRegex(
            runner_cpp,
            r'value\["dp_workers"\]\s*=',
            "Expected RequestRunner.cpp to serialize GET /health worker array under dp_workers",
        )
        self.assertIn(
            "dp_workers[]",
            doc,
            "docs/serving/multi-gpu.md must document GET /health dp_workers[]",
        )
        self.assertIn(
            "workers[]",
            doc,
            "docs/serving/multi-gpu.md must document GET /api/telemetry workers[]",
        )

    def test_thinking_budget_options_fields_documented(self) -> None:
        hpp = THINKING_BUDGET_HPP.read_text(encoding="utf-8")
        doc = SESSIONS_SCHEDULING_MD.read_text(encoding="utf-8")

        fields = extract_thinking_budget_fields(hpp)
        self.assertIn("closeOnce", fields)
        missing_fields = find_missing_tokens(fields, doc)
        self.assertEqual(
            missing_fields,
            [],
            f"Undocumented ThinkingBudgetOptions fields in docs/internals/sessions-and-scheduling.md: {missing_fields}",
        )

    def test_sessions_scheduling_p3b_batching_and_backends_documented(self) -> None:
        self.assertTrue(KV_SLOT_TABLE_HPP.is_file(), "Expected src/memory/KvSlotTable.hpp to exist")
        manager_hpp = strip_cpp_comments(BATCH_SLOT_MANAGER_HPP.read_text(encoding="utf-8"))
        for symbol in P3B_BATCH_SUBSTRATE_SYMBOLS - {"KvSlotTable"}:
            self.assertIn(symbol, manager_hpp, f"Expected {symbol} in src/memory/BatchSlotManager.hpp")

        cmake_text = TESTS_CMAKE.read_text(encoding="utf-8")
        for target in P3B_BATCH_TEST_TARGETS:
            self.assertIn(target, cmake_text, f"Expected {target} in tests/CMakeLists.txt")

        batch_backends = discover_batch_decode_backends(MODELS_DIR)
        self.assertGreaterEqual(len(batch_backends), 4, f"Expected >= 4 batch backends, got {batch_backends}")
        self.assertIn("MuseGlimmerBackend", batch_backends)

        doc = SESSIONS_SCHEDULING_MD.read_text(encoding="utf-8")
        errors = validate_sessions_batch_docs(doc, batch_backends)
        self.assertEqual(
            errors,
            [],
            "P3-B batching drift in docs/internals/sessions-and-scheduling.md:\n" + "\n".join(errors),
        )

    def test_sessions_scheduling_q35_prefill_env_vars_accurate(self) -> None:
        env_catalog_cpp = ENV_CATALOG_CPP.read_text(encoding="utf-8")
        expected_step_default = extract_env_catalog_default(env_catalog_cpp, "AILA_Q35_PREFILL_STEP")
        self.assertEqual(expected_step_default, "64")

        doc = SESSIONS_SCHEDULING_MD.read_text(encoding="utf-8")
        errors = validate_q35_prefill_env_docs(doc, expected_step_default)
        self.assertEqual(
            errors,
            [],
            "Qwen3.5 prefill env drift in docs/internals/sessions-and-scheduling.md:\n" + "\n".join(errors),
        )

    def test_negative_p3b_batching_and_prefill_step_scanners(self) -> None:
        stale_batch_doc = (
            "Uses `BatchSlotManager` for `Qwen3Backend` and `Qwen35HybridBackend`.\n"
            "Run `AilaBatchSlotManagerTests`.\n"
        )
        batch_errors = validate_sessions_batch_docs(
            stale_batch_doc,
            {"Qwen3Backend", "Qwen35HybridBackend", "MuseGlimmerBackend"},
        )
        self.assertEqual(len(batch_errors), 3)
        self.assertTrue(any("PrepareBatch" in err for err in batch_errors))
        self.assertTrue(any("MuseGlimmerBackend" in err for err in batch_errors))
        self.assertTrue(any("AilaMuseGlimmerTests" in err for err in batch_errors))

        stale_prefill_doc = (
            "- Each session isolates KV cache (`AILA_Q35_PREFILL_STEP` configures prefill chunking).\n"
        )
        prefill_errors = validate_q35_prefill_env_docs(stale_prefill_doc, "64")
        self.assertGreaterEqual(len(prefill_errors), 3)
        self.assertTrue(any("must not describe AILA_Q35_PREFILL_STEP as prefill chunking" in err for err in prefill_errors))
        self.assertTrue(any("AILA_PREFILL_CHUNK" in err for err in prefill_errors))
        self.assertTrue(any("checkpoint interval" in err for err in prefill_errors))

        with tempfile.TemporaryDirectory() as tmpdir:
            models = Path(tmpdir)
            (models / "a").mkdir()
            (models / "b").mkdir()
            (models / "a" / "RealBackend.hpp").write_text(
                "class RealBackend : public IBatchDecodeCapability {\n"
                "    bool SupportsDecodeBatch() const noexcept override { return true; }\n"
                "};\n",
                encoding="utf-8",
            )
            (models / "b" / "FalseBackend.hpp").write_text(
                "// class CommentedBackend : public IBatchDecodeCapability {};\n"
                "class FalseBackend : public IBatchDecodeCapability {\n"
                "    bool SupportsDecodeBatch() const noexcept override { return false; }\n"
                "};\n",
                encoding="utf-8",
            )
            self.assertEqual(discover_batch_decode_backends(models), {"RealBackend"})

    def test_negative_comment_stripping_and_missing_token_detection(self) -> None:
        sample_cpp = """
        bool IsConcreteBackend(std::string_view value) noexcept {
            // value == "commented_out_backend"
            /* value == "block_comment_backend" */
            return value == "real_backend_a" || value == "real_backend_b";
        }
        """
        self.assertEqual(
            extract_server_backends(sample_cpp),
            {"real_backend_a", "real_backend_b"},
        )
        self.assertEqual(
            find_missing_tokens({"real_backend_a", "real_backend_b"}, "Supports `real_backend_a` only."),
            ["real_backend_b"],
        )


if __name__ == "__main__":
    unittest.main()
