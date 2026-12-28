#!/usr/bin/env python3
"""CI drift check ensuring C API headers and reference docs stay aligned.

Uses Python 3.12 standard library modules only so it runs cleanly on both
ubuntu-latest and windows-latest in Portable CI without building C++ targets.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
AILA_API_H = REPO_ROOT / "include" / "aila_api.h"
AILA_INFERENCE_H = REPO_ROOT / "include" / "aila_inference.h"
C_API_MD = REPO_ROOT / "docs" / "serving" / "C_API.md"
ASYNC_C_API_MD = REPO_ROOT / "docs" / "serving" / "async-c-api.md"
CHAT_FORMATTING_MD = REPO_ROOT / "docs" / "serving" / "Chat_Formatting.md"


def strip_c_comments(source: str) -> str:
    """Remove C/C++ block and line comments while preserving newlines."""
    pattern = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
    return pattern.sub(lambda m: "\n" * m.group(0).count("\n"), source)


def extract_exported_functions(header_text: str, export_macro: str) -> set[str]:
    """Extract exported C function names prefixed by export_macro."""
    cleaned = strip_c_comments(header_text)
    # Remove preprocessor directive lines (#define, #ifdef, #include, etc.)
    no_pp = re.sub(r"^\s*#.*$", "", cleaned, flags=re.MULTILINE)
    pattern = re.compile(
        rf"\b{re.escape(export_macro)}\b[^;]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        re.DOTALL,
    )
    return {match.group(1) for match in pattern.finditer(no_pp)}


def extract_public_types(header_text: str) -> tuple[set[str], set[str]]:
    """Extract public enum and struct names from a C header.

    Returns (enum_names, struct_names).
    """
    cleaned = strip_c_comments(header_text)
    no_pp = re.sub(r"^\s*#.*$", "", cleaned, flags=re.MULTILINE)

    enum_names: set[str] = set()
    # typedef enum [Tag] { ... } Alias;
    for match in re.finditer(
        r"\btypedef\s+enum(?:\s+[A-Za-z_][A-Za-z0-9_]*)?\s*\{[^}]*\}\s*([A-Za-z_][A-Za-z0-9_]*)\s*;",
        no_pp,
        re.DOTALL,
    ):
        enum_names.add(match.group(1))
    # Standalone: enum Name { ... };
    for match in re.finditer(
        r"(?<!typedef\s)\benum\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{",
        no_pp,
    ):
        enum_names.add(match.group(1))

    struct_names: set[str] = set()
    # typedef struct [Tag] { ... } Alias;
    for match in re.finditer(
        r"\btypedef\s+struct(?:\s+[A-Za-z_][A-Za-z0-9_]*)?\s*\{[^}]*\}\s*([A-Za-z_][A-Za-z0-9_]*)\s*;",
        no_pp,
        re.DOTALL,
    ):
        struct_names.add(match.group(1))
    # Opaque: typedef struct Tag Alias;
    for match in re.finditer(
        r"\btypedef\s+struct\s+[A-Za-z_][A-Za-z0-9_]*\s+([A-Za-z_][A-Za-z0-9_]*)\s*;",
        no_pp,
    ):
        struct_names.add(match.group(1))

    return enum_names, struct_names


def extract_enum_enumerators(header_text: str, enum_name: str) -> dict[str, int]:
    """Extract enumerator names and integer values for a named C enum."""
    cleaned = strip_c_comments(header_text)
    no_pp = re.sub(r"^\s*#.*$", "", cleaned, flags=re.MULTILINE)
    match = re.search(
        rf"\benum\s+{re.escape(enum_name)}\s*\{{([^}}]*)\}}",
        no_pp,
        re.DOTALL,
    )
    if not match:
        raise ValueError(f"Could not find enum {enum_name} in header")
    body = match.group(1)
    enumerators: dict[str, int] = {}
    next_value = 0
    for raw_entry in body.split(","):
        entry = raw_entry.strip()
        if not entry:
            continue
        item_match = re.match(
            r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*=\s*(-?(?:0x[0-9A-Fa-f]+|\d+)))?$",
            entry,
        )
        if not item_match:
            raise ValueError(f"Unparseable enumerator entry in {enum_name}: {entry!r}")
        name = item_match.group(1)
        val = int(item_match.group(2), 0) if item_match.group(2) is not None else next_value
        enumerators[name] = val
        next_value = val + 1
    return enumerators


def find_missing_symbols(symbols: set[str], doc_text: str) -> list[str]:
    """Return sorted symbols not appearing as whole identifiers in doc_text."""
    missing: list[str] = []
    for sym in sorted(symbols):
        if not re.search(rf"\b{re.escape(sym)}\b", doc_text):
            missing.append(sym)
    return missing


class CApiDocsDriftTests(unittest.TestCase):
    def test_aila_api_header_symbols_documented_in_c_api_md(self) -> None:
        header = AILA_API_H.read_text(encoding="utf-8")
        doc = C_API_MD.read_text(encoding="utf-8")

        functions = extract_exported_functions(header, "AILA_API")
        enums, structs = extract_public_types(header)

        self.assertGreaterEqual(len(functions), 45, "Expected at least 45 AILA_API functions")
        self.assertGreaterEqual(len(enums), 4, "Expected at least 4 public enums in aila_api.h")
        self.assertGreaterEqual(len(structs), 10, "Expected at least 10 public structs in aila_api.h")

        missing_funcs = find_missing_symbols(functions, doc)
        missing_enums = find_missing_symbols(enums, doc)
        missing_structs = find_missing_symbols(structs, doc)

        self.assertEqual(
            missing_funcs,
            [],
            f"Undocumented AILA_API functions in docs/serving/C_API.md: {missing_funcs}",
        )
        self.assertEqual(
            missing_enums,
            [],
            f"Undocumented enums from include/aila_api.h in docs/serving/C_API.md: {missing_enums}",
        )
        self.assertEqual(
            missing_structs,
            [],
            f"Undocumented structs from include/aila_api.h in docs/serving/C_API.md: {missing_structs}",
        )

    def test_aila_inference_header_symbols_documented_in_async_c_api_md(self) -> None:
        header = AILA_INFERENCE_H.read_text(encoding="utf-8")
        doc = ASYNC_C_API_MD.read_text(encoding="utf-8")

        self.assertIn(
            "include/aila_inference.h",
            doc,
            "docs/serving/async-c-api.md must explicitly name include/aila_inference.h",
        )

        functions = extract_exported_functions(header, "AILA_INFERENCE_API")
        enums, structs = extract_public_types(header)

        self.assertEqual(len(functions), 28, f"Expected 28 AILA_INFERENCE_API functions, got {len(functions)}")
        self.assertEqual(len(enums), 11, f"Expected 11 enums in aila_inference.h, got {len(enums)}")
        self.assertEqual(len(structs), 13, f"Expected 13 structs in aila_inference.h, got {len(structs)}")

        missing_funcs = find_missing_symbols(functions, doc)
        missing_enums = find_missing_symbols(enums, doc)
        missing_structs = find_missing_symbols(structs, doc)

        self.assertEqual(
            missing_funcs,
            [],
            f"Undocumented AILA_INFERENCE_API functions in docs/serving/async-c-api.md: {missing_funcs}",
        )
        self.assertEqual(
            missing_enums,
            [],
            f"Undocumented enums from include/aila_inference.h in docs/serving/async-c-api.md: {missing_enums}",
        )
        self.assertEqual(
            missing_structs,
            [],
            f"Undocumented structs from include/aila_inference.h in docs/serving/async-c-api.md: {missing_structs}",
        )

    def test_aila_inference_backend_enumerators_documented_in_async_c_api_md(self) -> None:
        header = AILA_INFERENCE_H.read_text(encoding="utf-8")
        doc = ASYNC_C_API_MD.read_text(encoding="utf-8")

        backends = extract_enum_enumerators(header, "AilaInferenceBackend")
        self.assertGreaterEqual(
            len(backends),
            7,
            f"Expected at least 7 AilaInferenceBackend enumerators, got {len(backends)}",
        )

        missing_names = find_missing_symbols(set(backends.keys()), doc)
        self.assertEqual(
            missing_names,
            [],
            f"Undocumented AilaInferenceBackend enumerators in docs/serving/async-c-api.md: {missing_names}",
        )

        missing_assignments: list[str] = []
        for name, value in sorted(backends.items(), key=lambda kv: kv[1]):
            if not re.search(rf"\b{re.escape(name)}\s*=\s*{value}\b", doc):
                missing_assignments.append(f"{name} = {value}")
        self.assertEqual(
            missing_assignments,
            [],
            f"AilaInferenceBackend value mismatches in docs/serving/async-c-api.md: {missing_assignments}",
        )

    def test_forbidden_stale_references_absent(self) -> None:
        async_doc = ASYNC_C_API_MD.read_text(encoding="utf-8")
        c_api_doc = C_API_MD.read_text(encoding="utf-8")
        chat_doc = CHAT_FORMATTING_MD.read_text(encoding="utf-8")

        self.assertNotRegex(
            async_doc,
            r"\baila_set_log_level\b",
            "docs/serving/async-c-api.md must not reference aila_set_log_level (use aila_inference_client_set_log_level)",
        )
        self.assertNotRegex(
            async_doc,
            r"media\s+rejections?[^.\n]*\bAILA_ERR_INVALID_ARGUMENT\b",
            "docs/serving/async-c-api.md must not claim plain-text media rejections return AILA_ERR_INVALID_ARGUMENT",
        )
        self.assertRegex(
            async_doc,
            r"media\s+rejections?[^.\n]*\bAILA_ERR_MODEL_CAPABILITY\b",
            "docs/serving/async-c-api.md must state that plain-text media rejections return AILA_ERR_MODEL_CAPABILITY",
        )

        for stale in ("builtin:qwen3.5-fixed", "qwen3.5-hybrid"):
            self.assertNotIn(
                stale,
                c_api_doc,
                f"docs/serving/C_API.md must not contain stale metadata string {stale!r}",
            )
            self.assertNotIn(
                stale,
                chat_doc,
                f"docs/serving/Chat_Formatting.md must not contain stale metadata string {stale!r}",
            )

    def test_missing_symbol_detection_reports_symbol_name(self) -> None:
        sample_doc = "Only aila_version is documented here."
        missing = find_missing_symbols({"aila_version", "aila_detect_file"}, sample_doc)
        self.assertEqual(missing, ["aila_detect_file"])

    def test_enum_extractor_ignores_comments(self) -> None:
        sample_header = """
        enum DemoBackend {
            /* DEMO_COMMENTED_OUT = 99, */
            DEMO_A = 1, // DEMO_LINE_COMMENT = 2
            DEMO_B = 2
        };
        """
        self.assertEqual(
            extract_enum_enumerators(sample_header, "DemoBackend"),
            {"DEMO_A": 1, "DEMO_B": 2},
        )


if __name__ == "__main__":
    unittest.main()
