"""Stdlib-only drift check between C++ AILA_* env vars, EnvCatalog.cpp, and docs/internals/Environment_Variables.md."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DOCS_ENV_PATH = REPO_ROOT / "docs" / "internals" / "Environment_Variables.md"
CATALOG_PATH = REPO_ROOT / "src" / "server" / "EnvCatalog.cpp"
SOURCE_DIRS = ("src", "include")
CPP_EXTENSIONS = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl"})

# Explicit allowlist for active AILA_* identifiers intentionally excluded from
# docs/internals/Environment_Variables.md tables. Currently empty because internal and
# diagnostic flags are documented in the "Internal and Diagnostic Flags" table.
INTERNAL_ALLOWLIST: frozenset[str] = frozenset()

AILA_VAR_RE = re.compile(r"AILA_[A-Z0-9_]+")
DOC_TABLE_ROW_RE = re.compile(r"^\|\s*`(AILA_[A-Z0-9_]+)`\s*\|")

# Lex C/C++ source so comments, raw string literals, numeric digit separators
# (e.g., 1'000'000), and character literals never corrupt string literal parsing.
CPP_TOKEN_RE = re.compile(
    r"""
    (?P<line_comment>//[^\n]*)
    | (?P<block_comment>/\*[\s\S]*?\*/)
    | (?P<raw_str>(?:u8|u|U|L)?R"([^\s()\\]{0,16})\([\s\S]*?\)\4")
    | (?P<str>(?:u8|u|U|L)?"(?P<str_body>(?:\\.|[^"\\\n])*)")
    | (?P<num>0[xXbB][0-9a-fA-F']+|[0-9][0-9']*)
    | (?P<char>(?:u8|u|U|L)?'(?:\\.|[^'\\\n]){1,4}')
    """,
    re.VERBOSE,
)


def extract_aila_literals_from_cpp(text: str) -> set[str]:
    """Return exact AILA_* string literals from C/C++ source, ignoring comments."""
    found: set[str] = set()
    for match in CPP_TOKEN_RE.finditer(text):
        body = match.group("str_body")
        if body is not None and AILA_VAR_RE.fullmatch(body):
            found.add(body)
    return found


def scan_active_env_vars(
    repo_root: Path,
    exclude_paths: frozenset[Path] = frozenset(),
) -> dict[str, list[str]]:
    """Scan src/ and include/ for active AILA_* string literals."""
    excluded = {p.resolve() for p in exclude_paths}
    active: dict[str, list[str]] = {}
    for rel_dir in SOURCE_DIRS:
        base_dir = repo_root / rel_dir
        if not base_dir.is_dir():
            continue
        for path in sorted(base_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in CPP_EXTENSIONS:
                continue
            if path.resolve() in excluded:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            rel_posix = path.relative_to(repo_root).as_posix()
            for var in extract_aila_literals_from_cpp(text):
                active.setdefault(var, []).append(rel_posix)
    return active


def parse_doc_table_vars(doc_text: str) -> list[tuple[str, int]]:
    """Return (var_name, 1-based line_number) for every AILA_* markdown table row."""
    rows: list[tuple[str, int]] = []
    for lineno, line in enumerate(doc_text.splitlines(), 1):
        match = DOC_TABLE_ROW_RE.match(line)
        if match:
            rows.append((match.group(1), lineno))
    return rows


def parse_catalog_aila_vars(catalog_text: str) -> set[str]:
    """Return all AILA_* keys registered in GetEnvCatalog() inside EnvCatalog.cpp."""
    match = re.search(
        r"kCatalog\s*=\s*\{(?P<body>[\s\S]*?)\n\s*\};",
        catalog_text,
    )
    scope = match.group("body") if match else catalog_text
    return extract_aila_literals_from_cpp(scope)


def validate_env_var_docs(
    repo_root: Path = REPO_ROOT,
    docs_path: Path | None = None,
    catalog_path: Path | None = None,
    internal_allowlist: frozenset[str] = INTERNAL_ALLOWLIST,
) -> dict[str, object]:
    """Collect all drift diagnostics between code, EnvCatalog.cpp, and docs."""
    docs_file = docs_path or (repo_root / "docs" / "internals" / "Environment_Variables.md")
    cat_file = catalog_path or (repo_root / "src" / "server" / "EnvCatalog.cpp")

    doc_rows = parse_doc_table_vars(docs_file.read_text(encoding="utf-8"))
    counts = Counter(var for var, _ in doc_rows)
    duplicates = {
        var: [line for name, line in doc_rows if name == var]
        for var, count in sorted(counts.items())
        if count > 1
    }
    doc_vars = set(counts)

    active_all = scan_active_env_vars(repo_root)
    active_non_catalog = scan_active_env_vars(repo_root, exclude_paths=frozenset({cat_file}))
    catalog_vars = parse_catalog_aila_vars(cat_file.read_text(encoding="utf-8"))

    catalog_undocumented = sorted(catalog_vars - doc_vars)
    catalog_inactive = sorted(catalog_vars - set(active_non_catalog))
    stale_doc_vars = sorted(doc_vars - set(active_all))
    undocumented_active = sorted(set(active_all) - doc_vars - internal_allowlist)

    return {
        "duplicates": duplicates,
        "catalog_undocumented": catalog_undocumented,
        "catalog_inactive": catalog_inactive,
        "stale_doc_vars": stale_doc_vars,
        "undocumented_active": undocumented_active,
        "active_all": active_all,
        "doc_vars": doc_vars,
        "catalog_vars": catalog_vars,
    }


class EnvVarDocsSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = validate_env_var_docs(REPO_ROOT, DOCS_ENV_PATH, CATALOG_PATH)

    def test_catalog_entries_are_documented_and_active_in_code(self) -> None:
        undoc = self.report["catalog_undocumented"]
        inactive = self.report["catalog_inactive"]
        self.assertEqual(
            undoc,
            [],
            f"EnvCatalog.cpp AILA_* entries missing from docs/internals/Environment_Variables.md tables: {undoc}",
        )
        self.assertEqual(
            inactive,
            [],
            f"EnvCatalog.cpp AILA_* entries not referenced in src/ or include/ outside EnvCatalog.cpp: {inactive}",
        )

    def test_docs_have_no_duplicate_variable_rows(self) -> None:
        duplicates = self.report["duplicates"]
        self.assertEqual(
            duplicates,
            {},
            f"Duplicate AILA_* rows in docs/internals/Environment_Variables.md: {duplicates}",
        )

    def test_documented_variables_exist_in_code(self) -> None:
        stale = self.report["stale_doc_vars"]
        self.assertEqual(
            stale,
            [],
            f"Stale AILA_* variables in docs/internals/Environment_Variables.md not found in src/ or include/: {stale}",
        )

    def test_active_variables_are_documented_or_allowlisted(self) -> None:
        missing = self.report["undocumented_active"]
        active_all = self.report["active_all"]
        details = [f"{var} ({', '.join(active_all[var][:3])})" for var in missing]
        self.assertEqual(
            missing,
            [],
            "Active AILA_* variables in src/ or include/ missing from docs/internals/Environment_Variables.md "
            f"(or INTERNAL_ALLOWLIST): {details}",
        )


class EnvVarScannerUnitTests(unittest.TestCase):
    def test_cpp_lexer_ignores_comments_digit_separators_and_raw_strings(self) -> None:
        sample = r'''
        // "AILA_COMMENT_LINE"
        /* "AILA_COMMENT_BLOCK" */
        const int budget = 1'000'000;
        const char* active_a = "AILA_REAL_VAR";
        const wchar_t* active_w = L"AILA_WIDE_VAR";
        const char* raw_doc = R"( "AILA_RAW_STRING_IGNORED" )";
        const char* msg = "See AILA_IN_SENTENCE for details";
        '''
        self.assertEqual(
            extract_aila_literals_from_cpp(sample),
            {"AILA_REAL_VAR", "AILA_WIDE_VAR"},
        )

    def test_drift_detection_flags_missing_duplicate_and_stale_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "server").mkdir(parents=True)
            (root / "include").mkdir(parents=True)
            (root / "docs").mkdir(parents=True)
            (root / "tests").mkdir(parents=True)

            (root / "src" / "app.cpp").write_text(
                'const char* a = "AILA_KNOWN";\nconst char* b = "AILA_UNDOC";\n',
                encoding="utf-8",
            )
            # Test-only mock variable under tests/ must be ignored.
            (root / "tests" / "mock.cpp").write_text(
                'const char* m = "AILA_TEST_ONLY_MOCK";\n',
                encoding="utf-8",
            )
            (root / "src" / "server" / "EnvCatalog.cpp").write_text(
                'const std::vector<Spec> kCatalog = {\n'
                '    {"AILA_KNOWN", "General", "bool", "1", "desc", ""},\n'
                '    {"AILA_DEAD_CAT", "General", "bool", "0", "desc", ""},\n'
                '};\n',
                encoding="utf-8",
            )
            (root / "docs" / "internals").mkdir(parents=True, exist_ok=True)
            (root / "docs" / "internals" / "Environment_Variables.md").write_text(
                "| Variable | Type | Default | Description |\n"
                "|----------|------|---------|-------------|\n"
                "| `AILA_KNOWN` | bool | `1` | first |\n"
                "| `AILA_KNOWN` | bool | `1` | dup |\n"
                "| `AILA_STALE` | bool | `0` | removed |\n",
                encoding="utf-8",
            )

            report = validate_env_var_docs(root)
            self.assertEqual(report["duplicates"], {"AILA_KNOWN": [3, 4]})
            self.assertEqual(report["stale_doc_vars"], ["AILA_STALE"])
            self.assertEqual(report["undocumented_active"], ["AILA_DEAD_CAT", "AILA_UNDOC"])
            self.assertEqual(report["catalog_undocumented"], ["AILA_DEAD_CAT"])
            self.assertEqual(report["catalog_inactive"], ["AILA_DEAD_CAT"])
            self.assertNotIn("AILA_TEST_ONLY_MOCK", report["active_all"])


if __name__ == "__main__":
    unittest.main()
