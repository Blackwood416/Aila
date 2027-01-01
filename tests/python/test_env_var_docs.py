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
DOC_TABLE_DEFAULT_ROW_RE = re.compile(
    r"^\|\s*`(AILA_[A-Z0-9_]+)`\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|"
)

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

CPP_CATALOG_TOKEN_RE = re.compile(
    r"""
    (?P<line_comment>//[^\n]*)
    | (?P<block_comment>/\*[\s\S]*?\*/)
    | (?P<str>(?:u8|u|U|L)?"(?P<str_body>(?:\\.|[^"\\\n])*)")
    | (?P<tier>\bConfigTier::(?P<tier_name>Standard|Experimental|Test)\b)
    | (?P<brace>[{}])
    """,
    re.VERBOSE,
)

_UNSET_OR_DYNAMIC_DOC_MARKERS = frozenset(
    {"", "unset", "empty", "auto", "inherits global", "from config"}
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


def parse_doc_table_defaults(doc_text: str) -> dict[str, str]:
    """Return {var_name: raw_default_cell} for every AILA_* markdown table row."""
    defaults: dict[str, str] = {}
    for line in doc_text.splitlines():
        match = DOC_TABLE_DEFAULT_ROW_RE.match(line)
        if match:
            var_name = match.group(1)
            defaults.setdefault(var_name, match.group(3).strip())
    return defaults


def parse_doc_table_descriptions(doc_text: str) -> dict[str, str]:
    """Return {var_name: description_cell} for every 4-column AILA_* markdown table row."""
    descriptions: dict[str, str] = {}
    row_re = re.compile(
        r"^\|\s*`(AILA_[A-Z0-9_]+)`\s*\|\s*[^|]+?\s*\|\s*[^|]+?\s*\|\s*(?P<desc>.*)\|\s*$"
    )
    for line in doc_text.splitlines():
        match = row_re.match(line)
        if match:
            descriptions.setdefault(match.group(1), match.group("desc").strip())
    return descriptions


def parse_section_table_vars(doc_text: str, heading: str) -> list[str]:
    """Return AILA_* variable names listed in markdown tables under a specific heading."""
    in_section = False
    section_vars: list[str] = []
    heading_re = re.compile(rf"^#{{1,6}}\s+{re.escape(heading)}\s*$")
    any_heading_re = re.compile(r"^#{1,6}\s+")
    hr_re = re.compile(r"^---\s*$")

    for line in doc_text.splitlines():
        if not in_section:
            if heading_re.match(line):
                in_section = True
            continue
        if any_heading_re.match(line) or hr_re.match(line):
            break
        match = DOC_TABLE_ROW_RE.match(line)
        if match:
            section_vars.append(match.group(1))
    return section_vars


def _catalog_body(catalog_text: str) -> str:
    match = re.search(
        r"kCatalog\s*=\s*\{(?P<body>[\s\S]*?)\n\s*\};",
        catalog_text,
    )
    return match.group("body") if match else catalog_text


def parse_catalog_aila_vars(catalog_text: str) -> set[str]:
    """Return all AILA_* keys registered in GetEnvCatalog() inside EnvCatalog.cpp."""
    return extract_aila_literals_from_cpp(_catalog_body(catalog_text))


def parse_catalog_entries(catalog_text: str) -> dict[str, dict[str, str]]:
    """Return {key: {type, default, description, tier, canonical_key}} for AILA_* entries in kCatalog."""
    body = _catalog_body(catalog_text)
    entries: dict[str, dict[str, str]] = {}
    depth = 0
    current_strings: list[str] = []
    current_tier = ""

    for match in CPP_CATALOG_TOKEN_RE.finditer(body):
        brace = match.group("brace")
        if brace == "{":
            if depth == 0:
                current_strings = []
                current_tier = ""
            depth += 1
        elif brace == "}":
            depth = max(0, depth - 1)
            if depth == 0 and len(current_strings) >= 5:
                key = current_strings[0]
                if AILA_VAR_RE.fullmatch(key):
                    entries[key] = {
                        "type": current_strings[2],
                        "default": current_strings[3],
                        "description": current_strings[4],
                        "tier": current_tier,
                        "canonical_key": current_strings[6] if len(current_strings) >= 7 else "",
                    }
            current_strings = []
            current_tier = ""
        elif depth == 1:
            str_body = match.group("str_body")
            if str_body is not None:
                current_strings.append(str_body)
            else:
                tier_name = match.group("tier_name")
                if tier_name is not None:
                    current_tier = tier_name
    return entries


def _normalize_scalar(value: str) -> str:
    """Normalize a single scalar default token (strip quotes/backticks, bool->0/1)."""
    cleaned = value.strip().strip("`").strip().strip('"').strip("'").strip()
    lower = cleaned.lower()
    if lower == "true":
        return "1"
    if lower == "false":
        return "0"
    return lower


def _is_dynamic_or_unset_doc_default(raw_doc: str) -> bool:
    """Return True if a doc default cell denotes an unset, auto, or formula default."""
    cleaned = raw_doc.strip()
    unwrapped = cleaned.strip("`").strip().strip('"').strip("'").strip().lower()
    if unwrapped in _UNSET_OR_DYNAMIC_DOC_MARKERS:
        return True
    if unwrapped.startswith(("auto ", "auto(", "unset ", "unset(", "clamp(", "from config")):
        return True
    if re.match(r"^`?(?:auto|unset)`?(?:\s*\(|$)", cleaned, re.IGNORECASE):
        return True
    return False


def defaults_match(catalog_default: str, doc_default: str, catalog_desc: str = "") -> bool:
    """Compare a catalog default against a docs/internals/Environment_Variables.md cell.

    Normalizes boolean strings (1/true, 0/false), backticks/quotes, leading numeric
    tokens before parenthetical notes, and unset/auto annotations while rejecting
    genuine value mismatches.
    """
    cat_norm = _normalize_scalar(catalog_default)
    raw_doc = doc_default.strip()

    # Empty catalog default means unset/auto/inherited/dynamic.
    if cat_norm == "":
        return _is_dynamic_or_unset_doc_default(raw_doc)

    # Extract leading backticked token when present (e.g., "`1050` (DFlash 2 auto: ...)").
    lead_bt = re.match(r"^`([^`]+)`", raw_doc)
    if lead_bt:
        lead_token = lead_bt.group(1).strip()
        lead_norm = _normalize_scalar(lead_token)
        if lead_norm == cat_norm:
            return True
        # Formula upper bound such as `min(model config, 25)` matching catalog `"25"`.
        min_match = re.fullmatch(r"min\([^,]+,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*\)", lead_token, re.IGNORECASE)
        if min_match and _normalize_scalar(min_match.group(1)) == cat_norm:
            return True
        # Dynamic `clamp(...)` formula when catalog uses 0 as explicit sentinel (0=auto).
        if (
            cat_norm == "0"
            and re.search(r"\b0\s*=\s*(?:auto|disabled|all cores)", catalog_desc, re.IGNORECASE)
            and lead_token.lower().startswith("clamp(")
        ):
            return True
        return False

    # Plain scalar or leading token before parenthetical note (e.g., "single-GPU: `3456`/...").
    if _normalize_scalar(raw_doc) == cat_norm:
        return True

    # Structured prefix with backticked primary value (e.g., "single-GPU: `3456`/`3360`...").
    prefixed_bt = re.match(r"^[A-Za-z0-9_-]+:\s*`([^`]+)`", raw_doc)
    if prefixed_bt and _normalize_scalar(prefixed_bt.group(1)) == cat_norm:
        return True

    # Leading numeric/word token before parenthetical note without backticks.
    lead_plain = re.match(r"^(-?[A-Za-z0-9_.-]+)\s*\(", raw_doc)
    if lead_plain and _normalize_scalar(lead_plain.group(1)) == cat_norm:
        return True

    # `unset (`0`)` or `unset (all cores)` when catalog encodes sentinel 0=auto/disabled/all cores.
    if (
        cat_norm == "0"
        and re.search(r"\b0\s*=\s*(?:auto|disabled|all cores)", catalog_desc, re.IGNORECASE)
        and _is_dynamic_or_unset_doc_default(raw_doc)
    ):
        return True

    return False


def validate_env_var_docs(
    repo_root: Path = REPO_ROOT,
    docs_path: Path | None = None,
    catalog_path: Path | None = None,
    internal_allowlist: frozenset[str] = INTERNAL_ALLOWLIST,
) -> dict[str, object]:
    """Collect all drift diagnostics between code, EnvCatalog.cpp, and docs."""
    docs_file = docs_path or (repo_root / "docs" / "internals" / "Environment_Variables.md")
    cat_file = catalog_path or (repo_root / "src" / "server" / "EnvCatalog.cpp")

    doc_text = docs_file.read_text(encoding="utf-8")
    cat_text = cat_file.read_text(encoding="utf-8")

    doc_rows = parse_doc_table_vars(doc_text)
    doc_defaults = parse_doc_table_defaults(doc_text)
    doc_descriptions = parse_doc_table_descriptions(doc_text)
    standard_tier_table_vars = parse_section_table_vars(
        doc_text, "Global Resources (Standard Tier)"
    )
    counts = Counter(var for var, _ in doc_rows)
    duplicates = {
        var: [line for name, line in doc_rows if name == var]
        for var, count in sorted(counts.items())
        if count > 1
    }
    doc_vars = set(counts)

    active_all = scan_active_env_vars(repo_root)
    active_non_catalog = scan_active_env_vars(repo_root, exclude_paths=frozenset({cat_file}))
    catalog_vars = parse_catalog_aila_vars(cat_text)
    catalog_entries = parse_catalog_entries(cat_text)

    catalog_undocumented = sorted(catalog_vars - doc_vars)
    catalog_inactive = sorted(catalog_vars - set(active_non_catalog))
    stale_doc_vars = sorted(doc_vars - set(active_all))
    undocumented_active = sorted(set(active_all) - doc_vars - internal_allowlist)

    default_mismatches: list[str] = []
    for var in sorted(catalog_entries):
        if var not in doc_defaults:
            continue
        entry = catalog_entries[var]
        if not defaults_match(entry["default"], doc_defaults[var], entry["description"]):
            default_mismatches.append(
                f"{var}: EnvCatalog.cpp={entry['default']!r} vs docs={doc_defaults[var]!r}"
            )

    standard_tier_violations: list[str] = []
    for var in standard_tier_table_vars:
        entry = catalog_entries.get(var)
        if entry is None:
            standard_tier_violations.append(f"{var} (unregistered in EnvCatalog.cpp)")
        elif entry["tier"] and entry["tier"] != "Standard":
            standard_tier_violations.append(f"{var} (ConfigTier::{entry['tier']})")

    alias_missing_canonical: list[str] = []
    deprecated_aliases: dict[str, str] = {}
    for var in sorted(catalog_entries):
        canonical = catalog_entries[var]["canonical_key"]
        if not canonical:
            continue
        deprecated_aliases[var] = canonical
        desc = doc_descriptions.get(var, "")
        if not re.search(rf"\b{re.escape(canonical)}\b", desc):
            alias_missing_canonical.append(
                f"{var}: docs row must reference canonical replacement {canonical}"
            )

    return {
        "duplicates": duplicates,
        "catalog_undocumented": catalog_undocumented,
        "catalog_inactive": catalog_inactive,
        "stale_doc_vars": stale_doc_vars,
        "undocumented_active": undocumented_active,
        "default_mismatches": default_mismatches,
        "standard_tier_table_vars": standard_tier_table_vars,
        "standard_tier_violations": standard_tier_violations,
        "deprecated_aliases": deprecated_aliases,
        "alias_missing_canonical": alias_missing_canonical,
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

    def test_catalog_defaults_match_docs(self) -> None:
        mismatches = self.report["default_mismatches"]
        self.assertEqual(
            mismatches,
            [],
            "EnvCatalog.cpp defaults diverge from docs/internals/Environment_Variables.md:\n"
            + "\n".join(mismatches),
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



    def test_catalog_entries_declare_valid_tiers_and_canonical_aliases(self) -> None:
        cat_text = CATALOG_PATH.read_text(encoding="utf-8")
        body = _catalog_body(cat_text)
        # Every brace-delimited entry inside kCatalog must explicitly specify
        # ConfigTier::Standard, ConfigTier::Experimental, or ConfigTier::Test.
        entry_blocks = re.findall(r"\{[^{}]*\}", body, re.DOTALL)
        self.assertGreater(len(entry_blocks), 100, "Expected >100 EnvCatalog entries")
        all_keys: set[str] = set()
        alias_pairs: list[tuple[str, str]] = []
        missing_tier: list[str] = []
        for blk in entry_blocks:
            strs = [m.group("str_body") for m in CPP_CATALOG_TOKEN_RE.finditer(blk) if m.group("str_body") is not None]
            if len(strs) < 6:
                continue
            key = strs[0]
            all_keys.add(key)
            if not re.search(r"\bConfigTier::(Standard|Experimental|Test)\b", blk):
                missing_tier.append(key)
            if len(strs) >= 7 and strs[6]:
                alias_pairs.append((key, strs[6]))
        self.assertEqual(
            missing_tier,
            [],
            f"EnvCatalog.cpp entries missing explicit ConfigTier classification: {missing_tier}",
        )
        broken_aliases = [(k, c) for k, c in alias_pairs if c not in all_keys]
        self.assertEqual(
            broken_aliases,
            [],
            f"EnvCatalog.cpp deprecated aliases pointing to unregistered canonical keys: {broken_aliases}",
        )

    def test_global_resources_standard_tier_table_contains_only_standard_vars(self) -> None:
        table_vars = self.report["standard_tier_table_vars"]
        self.assertTrue(
            table_vars,
            "Expected non-empty 'Global Resources (Standard Tier)' table in docs/internals/Environment_Variables.md",
        )
        violations = self.report["standard_tier_violations"]
        self.assertEqual(
            violations,
            [],
            "Non-Standard variables found in 'Global Resources (Standard Tier)' table:\n"
            + "\n".join(violations),
        )

    def test_deprecated_alias_rows_reference_canonical_keys(self) -> None:
        deprecated_aliases = self.report["deprecated_aliases"]
        self.assertGreaterEqual(
            len(deprecated_aliases),
            22,
            "Expected at least 22 deprecated legacy aliases in EnvCatalog.cpp",
        )
        missing = self.report["alias_missing_canonical"]
        self.assertEqual(
            missing,
            [],
            "Deprecated alias rows in docs/internals/Environment_Variables.md missing canonical replacement:\n"
            + "\n".join(missing),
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

    def test_defaults_match_normalization_and_mismatch_detection(self) -> None:
        self.assertTrue(defaults_match("1", "`true`"))
        self.assertTrue(defaults_match("0", "`false`"))
        self.assertTrue(defaults_match("1050", "`1050` (DFlash 2 auto: `1320`/`1620` NF4)"))
        self.assertTrue(defaults_match("16", "`16` (clamped to cores)"))
        self.assertTrue(defaults_match("nf4", '`"nf4"`'))
        self.assertTrue(defaults_match("", "unset"))
        self.assertTrue(defaults_match("", "`auto` (`16384` fallback)"))

        self.assertFalse(defaults_match("1800", "`1400`"))
        self.assertFalse(defaults_match("0", "`16` (clamped to cores)", "threads (0=auto)"))
        self.assertFalse(defaults_match("128", "`1024`"))
        self.assertFalse(defaults_match("8", "`4`"))
        self.assertFalse(defaults_match("1", "`false`"))
        self.assertFalse(defaults_match("", "`42`"))

    def test_drift_detection_flags_missing_duplicate_stale_and_mismatched_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "server").mkdir(parents=True)
            (root / "include").mkdir(parents=True)
            (root / "docs" / "internals").mkdir(parents=True)
            (root / "tests").mkdir(parents=True)

            (root / "src" / "app.cpp").write_text(
                'const char* a = "AILA_KNOWN";\n'
                'const char* b = "AILA_UNDOC";\n'
                'const char* c = "AILA_DRIFT_DEFAULT";\n',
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
                '    {"AILA_DRIFT_DEFAULT", "General", "int", "1800", "desc", ""},\n'
                '    {"AILA_DEAD_CAT", "General", "bool", "0", "desc", ""},\n'
                '};\n',
                encoding="utf-8",
            )
            (root / "docs" / "internals" / "Environment_Variables.md").write_text(
                "| Variable | Type | Default | Description |\n"
                "|----------|------|---------|-------------|\n"
                "| `AILA_KNOWN` | bool | `true` | first |\n"
                "| `AILA_KNOWN` | bool | `1` | dup |\n"
                "| `AILA_DRIFT_DEFAULT` | int | `1400` | drifted default |\n"
                "| `AILA_STALE` | bool | `0` | removed |\n",
                encoding="utf-8",
            )

            report = validate_env_var_docs(root)
            self.assertEqual(report["duplicates"], {"AILA_KNOWN": [3, 4]})
            self.assertEqual(report["stale_doc_vars"], ["AILA_STALE"])
            self.assertEqual(report["undocumented_active"], ["AILA_DEAD_CAT", "AILA_UNDOC"])
            self.assertEqual(report["catalog_undocumented"], ["AILA_DEAD_CAT"])
            self.assertEqual(report["catalog_inactive"], ["AILA_DEAD_CAT"])
            self.assertEqual(
                report["default_mismatches"],
                ["AILA_DRIFT_DEFAULT: EnvCatalog.cpp='1800' vs docs='`1400`'"],
            )
            self.assertNotIn("AILA_TEST_ONLY_MOCK", report["active_all"])

    def test_standard_tier_membership_and_alias_canonical_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "server").mkdir(parents=True)
            (root / "docs" / "internals").mkdir(parents=True)

            (root / "src" / "app.cpp").write_text(
                'const char* a = "AILA_STD_GLOBAL";\n'
                'const char* b = "AILA_EXP_GLOBAL";\n'
                'const char* c = "AILA_TEST_FLAG";\n'
                'const char* d = "AILA_LEGACY_ALIAS";\n',
                encoding="utf-8",
            )
            (root / "src" / "server" / "EnvCatalog.cpp").write_text(
                'const std::vector<Spec> kCatalog = {\n'
                '    {"AILA_STD_GLOBAL", "Global Resources", "int", "0", "std", "", ConfigTier::Standard, ""},\n'
                '    {"AILA_EXP_GLOBAL", "Global Resources", "int", "4", "exp", "", ConfigTier::Experimental, ""},\n'
                '    {"AILA_TEST_FLAG", "Debug", "bool", "0", "test", "", ConfigTier::Test, ""},\n'
                '    {"AILA_LEGACY_ALIAS", "Backend", "int", "0", "legacy", "", ConfigTier::Experimental, "AILA_STD_GLOBAL"},\n'
                '};\n',
                encoding="utf-8",
            )

            # Positive case: Standard table has only Standard vars, alias row names canonical key.
            (root / "docs" / "internals" / "Environment_Variables.md").write_text(
                "## Global Resources (Standard Tier)\n\n"
                "| Variable | Type | Default | Description |\n"
                "|----------|------|---------|-------------|\n"
                "| `AILA_STD_GLOBAL` | int | `0` | Canonical global control. |\n\n"
                "## Global Resources (Experimental Tier)\n\n"
                "| Variable | Type | Default | Description |\n"
                "|----------|------|---------|-------------|\n"
                "| `AILA_EXP_GLOBAL` | int | `4` | Experimental global control. |\n\n"
                "## Other\n\n"
                "| Variable | Type | Default | Description |\n"
                "|----------|------|---------|-------------|\n"
                "| `AILA_TEST_FLAG` | bool | `0` | Test flag. |\n"
                "| `AILA_LEGACY_ALIAS` | int | `0` | Deprecated alias (prefer `AILA_STD_GLOBAL`). |\n",
                encoding="utf-8",
            )
            good_report = validate_env_var_docs(root)
            self.assertEqual(good_report["standard_tier_table_vars"], ["AILA_STD_GLOBAL"])
            self.assertEqual(good_report["standard_tier_violations"], [])
            self.assertEqual(good_report["alias_missing_canonical"], [])

            # Negative case: Experimental and Test vars leak into Standard table, alias omits canonical key.
            (root / "docs" / "internals" / "Environment_Variables.md").write_text(
                "## Global Resources (Standard Tier)\n\n"
                "| Variable | Type | Default | Description |\n"
                "|----------|------|---------|-------------|\n"
                "| `AILA_STD_GLOBAL` | int | `0` | Canonical global control. |\n"
                "| `AILA_EXP_GLOBAL` | int | `4` | Misclassified experimental control. |\n"
                "| `AILA_TEST_FLAG` | bool | `0` | Misclassified test control. |\n\n"
                "## Other\n\n"
                "| Variable | Type | Default | Description |\n"
                "|----------|------|---------|-------------|\n"
                "| `AILA_LEGACY_ALIAS` | int | `0` | Legacy setting without replacement note. |\n",
                encoding="utf-8",
            )
            bad_report = validate_env_var_docs(root)
            self.assertEqual(
                bad_report["standard_tier_violations"],
                [
                    "AILA_EXP_GLOBAL (ConfigTier::Experimental)",
                    "AILA_TEST_FLAG (ConfigTier::Test)",
                ],
            )
            self.assertEqual(
                bad_report["alias_missing_canonical"],
                ["AILA_LEGACY_ALIAS: docs row must reference canonical replacement AILA_STD_GLOBAL"],
            )


if __name__ == "__main__":
    unittest.main()
