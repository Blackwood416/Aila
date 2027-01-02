"""Portable stdlib-only documentation hygiene checks for Aila."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Iterator
import unittest
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[2]

NON_SYSTEM_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[D-Zd-z]:[\\/]")
PERSONAL_HOME_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:~/src/|/home/[A-Za-z0-9._-]+/|C:[\\/]Users[\\/][A-Za-z0-9._-]+[\\/])"
)
SUMMARY_COUNT_RE = re.compile(r"<summary>.*?\b(\d+)\b.*?</summary>", re.DOTALL)
AVATAR_HANDLE_RE = re.compile(r'href="https://github\.com/([A-Za-z0-9-]+)"\s+title="@([A-Za-z0-9-]+)"')
TABLE_HANDLE_RE = re.compile(r"^\|\s*\*\*\[@([A-Za-z0-9-]+)\]\(https://github\.com/\1\)\*\*\s*\|")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
INLINE_CODE_OR_LINK_RE = re.compile(
    r"(?P<code>`+[^`]*`+)|!?\[(?P<label>[^\]]+)\]\((?P<target>[^)]+)\)"
)
FLAT_DOCS_LABEL_RE = re.compile(r"^docs/[^/]+\.md$")
EXTERNAL_SCHEME_RE = re.compile(r"^(?:https?|mailto|ftp|tel):", re.IGNORECASE)
SUPPORTS_DECODE_BATCH_IMPL_RE = re.compile(
    r"bool\s+SupportsDecodeBatch\s*\(\s*\)\s*const(?:\s+noexcept)?\s+override\s*\{\s*return\s+(true|false)\s*;\s*\}"
)
STALE_SUPPORTS_DECODE_BATCH_FALSE_RE = re.compile(
    r"SupportsDecodeBatch\s*\(\s*\)\s*==\s*false", re.IGNORECASE
)
REMOVED_SCRIPT_REFS: tuple[str, ...] = (
    "convert_vae_weights.py",
    "verify-q4e.ps1",
    "tools/perf/ab_receipt.py",
)
REMOVED_SCRIPT_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:"
    + "|".join(re.escape(ref) for ref in REMOVED_SCRIPT_REFS)
    + r")(?![A-Za-z0-9_.-])"
)
BENCH_SCRIPT_SUFFIXES: frozenset[str] = frozenset({".py", ".ps1", ".sh"})

STALE_WARMUP_ENV_RE = re.compile(r"\bAILA_Q4E_SKIP_WARMUP\b")
REMOVED_VERIFY_TIER_FLAG_RE = re.compile(
    r"(?<![A-Za-z0-9_-])-Tier\s+(?:fast|ctest|real)\b", re.IGNORECASE
)
CMAKE_GPU_TEST_CALL_RE = re.compile(r"\baila_add_gpu_test\s*\(\s*([A-Za-z0-9_]+)\b")
CMAKE_GPU_TEST_KEYWORDS = frozenset(
    {
        "SOURCES",
        "DEFINES",
        "INCLUDES",
        "LIBS",
        "LABELS",
        "TIMEOUT",
        "ARGS",
        "LINK_LEVEL_ZERO",
        "ENABLE_SYCL_PCH",
        "WORKING_DIRECTORY",
        "PROPERTIES",
    }
)

CPP_COMMENT_OR_STRING_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*',
    re.DOTALL,
)
BATCH_DECODE_CLASS_RE = re.compile(
    r"\b(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:[^{]*\bIBatchDecodeCapability\b",
    re.DOTALL,
)
BATCH_DECODE_DOC_MAP: dict[str, dict[str, object]] = {
    "Qwen3Backend": {
        "supported_models_family": "qwen3",
        "readme_token": "qwen3*",
        "agents_tokens": ("qwen3_nf4", "qwen3_bf16"),
    },
    "Qwen35HybridBackend": {
        "supported_models_family": "qwen35",
        "readme_token": "qwen35*",
        "agents_tokens": ("qwen35_nf4", "qwen35_bf16"),
    },
    "Qwen4ExpBnb4Backend": {
        "supported_models_family": "qwen4exp",
        "readme_token": "qwen4exp_nf4",
        "agents_tokens": ("qwen4exp_nf4",),
    },
    "MuseGlimmerBackend": {
        "supported_models_family": "muse_glimmer",
        "readme_token": "muse_glimmer_mlx4",
        "agents_tokens": ("muse_glimmer_mlx4",),
    },
    "MuseGlimmerBnb4Backend": {
        "supported_models_family": "muse_glimmer",
        "readme_token": "muse_glimmer_nf4",
        "agents_tokens": ("muse_glimmer_nf4",),
    },
}


def list_tracked_markdown_files(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Return tracked Markdown files using git ls-files, with filesystem fallback."""
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--", "*.md"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        files = [
            repo_root / line.strip()
            for line in proc.stdout.splitlines()
            if line.strip() and (repo_root / line.strip()).is_file()
        ]
        if files:
            return sorted(files)
    except (OSError, subprocess.SubprocessError):
        pass

    excluded = {".git", "tmp", "build", "node_modules"}
    return sorted(
        path
        for path in repo_root.rglob("*.md")
        if not any(part in excluded or part.startswith("build-") for part in path.relative_to(repo_root).parts)
    )


def find_nonportable_paths(text: str) -> list[tuple[int, str]]:
    """Return (1-based line number, line) tuples for hardcoded local/personal paths."""
    findings: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if NON_SYSTEM_DRIVE_RE.search(line) or PERSONAL_HOME_RE.search(line):
            findings.append((lineno, line.strip()))
    return findings


def parse_readme_contributors(text: str) -> tuple[int, list[str], list[str]]:
    """Extract (declared_count, avatar_handles, table_handles) from a README."""
    details_start = text.find("<details>")
    details_end = text.find("</details>", details_start)
    if details_start == -1 or details_end == -1:
        raise ValueError("Missing <details>...</details> contributor section")

    details_block = text[details_start:details_end]
    summary_match = SUMMARY_COUNT_RE.search(details_block)
    if not summary_match:
        raise ValueError("Missing contributor count in <summary>")
    declared_count = int(summary_match.group(1))

    avatar_handles = [
        match.group(1)
        for match in AVATAR_HANDLE_RE.finditer(text[:details_start])
    ]
    table_handles = [
        match.group(1)
        for line in details_block.splitlines()
        if (match := TABLE_HANDLE_RE.match(line.strip()))
    ]
    return declared_count, avatar_handles, table_handles


def get_aila_test_suites(repo_root: Path = REPO_ROOT) -> list[str]:
    """Load scripts/aila.py and return the --suite choices of the `test` subcommand."""
    aila_path = repo_root / "scripts" / "aila.py"
    spec = importlib.util.spec_from_file_location("aila_cli_module", aila_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {aila_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    parser: argparse.ArgumentParser = module.build_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            test_parser = action.choices.get("test")
            if test_parser is not None:
                for test_action in test_parser._actions:
                    if "--suite" in test_action.option_strings and test_action.choices:
                        return list(test_action.choices)
    raise RuntimeError("Could not locate `test --suite` choices in scripts/aila.py")


def iter_non_fenced_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield (1-based line number, line) tuples outside fenced code blocks."""
    fence_char = ""
    fence_len = 0
    for lineno, line in enumerate(text.splitlines(), start=1):
        match = FENCE_RE.match(line)
        if match:
            marker = match.group(1)
            if not fence_char:
                fence_char = marker[0]
                fence_len = len(marker)
                continue
            if marker[0] == fence_char and len(marker) >= fence_len and line[match.end():].strip() == "":
                fence_char = ""
                fence_len = 0
                continue
        if not fence_char:
            yield lineno, line


def _normalize_markdown_target(raw_target: str) -> str:
    """Extract the URL/path portion from a markdown link target."""
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        return target[1:target.index(">")].strip()
    # Strip optional title suffix such as: path/to/file.md "Title"
    parts = target.split(None, 1)
    return parts[0] if parts else ""


def extract_markdown_links(text: str) -> list[tuple[int, str, str]]:
    """Return (1-based line number, label, target) for links outside fenced/inline code."""
    links: list[tuple[int, str, str]] = []
    for lineno, line in iter_non_fenced_lines(text):
        for match in INLINE_CODE_OR_LINK_RE.finditer(line):
            if match.group("code") is not None:
                continue
            label = match.group("label")
            target = _normalize_markdown_target(match.group("target"))
            if target:
                links.append((lineno, label, target))
    return links


def _resolve_relative_link_target(target: str, source_path: Path) -> Path | None:
    """Resolve an internal relative link target against source_path, or None if external/anchor."""
    if not target or target.startswith("#") or EXTERNAL_SCHEME_RE.match(target):
        return None
    path_part = unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not path_part:
        return None
    return (source_path.parent / path_part).resolve()


def find_broken_relative_links(text: str, source_path: Path) -> list[tuple[int, str, str]]:
    """Return (line, label, target) tuples for internal relative links whose targets do not exist."""
    broken: list[tuple[int, str, str]] = []
    for lineno, label, target in extract_markdown_links(text):
        resolved = _resolve_relative_link_target(target, source_path)
        if resolved is not None and not resolved.exists():
            broken.append((lineno, label, target))
    return broken


def find_flat_docs_labels(
    text: str,
    source_path: Path,
    repo_root: Path = REPO_ROOT,
) -> list[tuple[int, str, str, str]]:
    """Return (line, label, target, rel_resolved) for flat docs/<file>.md labels targeting a docs/ subdir."""
    findings: list[tuple[int, str, str, str]] = []
    resolved_root = repo_root.resolve()
    for lineno, label, target in extract_markdown_links(text):
        clean_label = label.strip().strip("`*_")
        if not FLAT_DOCS_LABEL_RE.fullmatch(clean_label):
            continue
        resolved = _resolve_relative_link_target(target, source_path)
        if resolved is None:
            continue
        try:
            rel_resolved = resolved.relative_to(resolved_root).as_posix()
        except ValueError:
            continue
        if rel_resolved.startswith("docs/") and rel_resolved.count("/") >= 2:
            findings.append((lineno, label, target, rel_resolved))
    return findings


def qwen4exp_supports_decode_batch(repo_root: Path = REPO_ROOT) -> bool:
    """Read Qwen4ExpBnb4Backend::SupportsDecodeBatch() return value from C++ header."""
    header_path = repo_root / "src" / "models" / "qwen4_exp" / "Qwen4ExpBnb4Backend.hpp"
    header_text = header_path.read_text(encoding="utf-8")
    match = SUPPORTS_DECODE_BATCH_IMPL_RE.search(header_text)
    if not match:
        raise ValueError(f"Could not locate SupportsDecodeBatch() override in {header_path}")
    return match.group(1) == "true"


def find_stale_qwen4exp_decode_batch_claims(text: str) -> list[tuple[int, str]]:
    """Return (line, text) tuples claiming qwen4exp_nf4 has SupportsDecodeBatch() == false."""
    findings: list[tuple[int, str]] = []
    for lineno, line in iter_non_fenced_lines(text):
        if "qwen4exp" in line.lower() and STALE_SUPPORTS_DECODE_BATCH_FALSE_RE.search(line):
            findings.append((lineno, line.strip()))
    return findings


def find_removed_script_references(text: str) -> list[tuple[int, str, str]]:
    """Return (line, ref, text) tuples for removed pre-refactor script references outside fences.

    Skips retired-scripts blockquote notes (such as perf/README.md) to avoid false positives.
    """
    findings: list[tuple[int, str, str]] = []
    for lineno, line in iter_non_fenced_lines(text):
        stripped = line.lstrip()
        if stripped.startswith(">") and "retired" in stripped.lower():
            continue
        for match in REMOVED_SCRIPT_REF_RE.finditer(line):
            findings.append((lineno, match.group(0), line.strip()))
    return findings


def list_active_bench_scripts(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Return sorted active script files (.py, .ps1, .sh) directly inside tools/bench/."""
    bench_dir = repo_root / "tools" / "bench"
    if not bench_dir.is_dir():
        return []
    return sorted(
        path.resolve()
        for path in bench_dir.iterdir()
        if path.is_file() and path.suffix.lower() in BENCH_SCRIPT_SUFFIXES
    )


def find_unindexed_bench_scripts(
    perf_readme_text: str,
    perf_readme_path: Path,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Return repo-relative POSIX paths of tools/bench/ scripts missing a valid link in perf/README.md."""
    resolved_root = repo_root.resolve()
    linked_targets: set[Path] = set()
    for _, _, target in extract_markdown_links(perf_readme_text):
        resolved = _resolve_relative_link_target(target, perf_readme_path)
        if resolved is not None and resolved.is_file():
            linked_targets.add(resolved)

    missing: list[str] = []
    for script_path in list_active_bench_scripts(repo_root):
        if script_path not in linked_targets:
            missing.append(script_path.relative_to(resolved_root).as_posix())
    return missing

def find_stale_warmup_env_refs(text: str) -> list[tuple[int, str]]:
    """Return (line, text) tuples citing removed AILA_Q4E_SKIP_WARMUP outside fenced blocks."""
    findings: list[tuple[int, str]] = []
    for lineno, line in iter_non_fenced_lines(text):
        if STALE_WARMUP_ENV_RE.search(line):
            findings.append((lineno, line.strip()))
    return findings


def find_removed_verify_tier_flags(text: str) -> list[tuple[int, str]]:
    """Return (line, text) tuples citing removed -Tier fast|ctest|real flags outside fenced blocks."""
    findings: list[tuple[int, str]] = []
    for lineno, line in iter_non_fenced_lines(text):
        if REMOVED_VERIFY_TIER_FLAG_RE.search(line):
            findings.append((lineno, line.strip()))
    return findings


def _strip_cmake_comments(text: str) -> str:
    """Strip CMake `#` line comments outside double-quoted strings."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        in_quotes = False
        escaped = False
        cut_at = len(line)
        for idx, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_quotes:
                escaped = True
                continue
            if ch == '"':
                in_quotes = not in_quotes
                continue
            if ch == "#" and not in_quotes:
                cut_at = idx
                break
        cleaned_lines.append(line[:cut_at])
    return "\n".join(cleaned_lines)


def _tokenize_cmake_args(body: str) -> list[str]:
    """Split a CMake argument block into tokens, preserving quoted strings."""
    tokens: list[str] = []
    idx = 0
    length = len(body)
    while idx < length:
        while idx < length and body[idx].isspace():
            idx += 1
        if idx >= length:
            break
        if body[idx] == '"':
            idx += 1
            buf: list[str] = []
            while idx < length and body[idx] != '"':
                if body[idx] == "\\" and idx + 1 < length:
                    idx += 1
                buf.append(body[idx])
                idx += 1
            if idx < length and body[idx] == '"':
                idx += 1
            tokens.append("".join(buf))
        else:
            start = idx
            while idx < length and not body[idx].isspace():
                idx += 1
            tokens.append(body[start:idx])
    return tokens


def extract_cmake_gpu_smoke_targets(cmake_text: str) -> list[str]:
    """Extract target names registered via aila_add_gpu_test(...) with the gpu_smoke label."""
    cleaned = _strip_cmake_comments(cmake_text)
    targets: list[str] = []
    for match in CMAKE_GPU_TEST_CALL_RE.finditer(cleaned):
        target_name = match.group(1)
        pos = match.end()
        depth = 1
        in_quotes = False
        escaped = False
        while pos < len(cleaned) and depth > 0:
            ch = cleaned[pos]
            if escaped:
                escaped = False
            elif ch == "\\" and in_quotes:
                escaped = True
            elif ch == '"':
                in_quotes = not in_quotes
            elif not in_quotes:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            pos += 1
        if depth != 0:
            continue

        arg_body = cleaned[match.end() : pos - 1]
        tokens = _tokenize_cmake_args(arg_body)
        labels: set[str] = set()
        idx = 0
        while idx < len(tokens):
            if tokens[idx] == "LABELS":
                idx += 1
                while idx < len(tokens) and tokens[idx] not in CMAKE_GPU_TEST_KEYWORDS:
                    for item in tokens[idx].split(";"):
                        item = item.strip()
                        if item:
                            labels.add(item)
                    idx += 1
            else:
                idx += 1
        if "gpu_smoke" in labels and target_name not in targets:
            targets.append(target_name)
    return targets

def strip_cpp_comments(source: str) -> str:
    """Remove C/C++ comments while preserving string literals and newlines."""
    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith(("/*", "//")):
            return "\n" * token.count("\n")
        return token

    return CPP_COMMENT_OR_STRING_RE.sub(_replace, source)


def discover_batch_decode_backends(repo_root: Path = REPO_ROOT) -> set[str]:
    """Scan src/models/**/*.hpp for classes implementing IBatchDecodeCapability."""
    models_dir = repo_root / "src" / "models"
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


def find_supported_models_batch_mismatches(
    supported_models_md: str,
    batch_backends: set[str],
) -> list[str]:
    """Verify Supported_Models.md marks every batch-capable backend as supported (1..4)."""
    family_rows: dict[str, list[str]] = {}
    for _, line in iter_non_fenced_lines(supported_models_md):
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 7:
            continue
        family_match = re.search(r"`([a-z0-9_]+)`", cells[0])
        if family_match:
            family_rows[family_match.group(1)] = cells

    errors: list[str] = []
    for backend in sorted(batch_backends):
        spec = BATCH_DECODE_DOC_MAP.get(backend)
        if spec is None:
            errors.append(
                f"Unmapped IBatchDecodeCapability backend {backend}: register it in "
                "BATCH_DECODE_DOC_MAP and docs/getting-started/Supported_Models.md"
            )
            continue
        family = str(spec["supported_models_family"])
        cells = family_rows.get(family)
        if cells is None:
            errors.append(
                f"docs/getting-started/Supported_Models.md is missing feature matrix row for `{family}` ({backend})"
            )
            continue
        batch_col = cells[6]
        if "❌" in batch_col or "✅" not in batch_col or "--decode-batch-size 1..4" not in batch_col:
            errors.append(
                f"docs/getting-started/Supported_Models.md row `{family}` ({backend}) has stale "
                f"Continuous Batching cell: {batch_col!r}"
            )
    return errors


def find_readme_batch_mismatches(
    docs_readme_md: str,
    batch_backends: set[str],
) -> list[str]:
    """Verify docs/README.md Continuous Decode Batching row lists every batch-capable backend."""
    batch_row = None
    for _, line in iter_non_fenced_lines(docs_readme_md):
        if line.strip().startswith("| Continuous Decode Batching"):
            batch_row = line.strip()
            break
    if batch_row is None:
        return ["docs/README.md is missing the Continuous Decode Batching capability row"]

    errors: list[str] = []
    for backend in sorted(batch_backends):
        spec = BATCH_DECODE_DOC_MAP.get(backend)
        if spec is None:
            errors.append(
                f"Unmapped IBatchDecodeCapability backend {backend}: register it in "
                "BATCH_DECODE_DOC_MAP and docs/README.md"
            )
            continue
        token = str(spec["readme_token"])
        if f"`{token}`" not in batch_row:
            errors.append(
                f"docs/README.md Continuous Decode Batching row is missing `{token}` ({backend})"
            )
    return errors


def find_agents_batch_mismatches(
    agents_md: str,
    batch_backends: set[str],
) -> list[str]:
    """Verify AGENTS.md --decode-batch-size 1..4 list includes every batch-capable backend."""
    batch_line = None
    for _, line in iter_non_fenced_lines(agents_md):
        if "--decode-batch-size 1..4" in line and "**Batch Bounds**" in line:
            batch_line = line.strip()
            break
    if batch_line is None:
        return ["AGENTS.md is missing the **Batch Bounds** --decode-batch-size 1..4 line"]

    errors: list[str] = []
    for backend in sorted(batch_backends):
        spec = BATCH_DECODE_DOC_MAP.get(backend)
        if spec is None:
            errors.append(
                f"Unmapped IBatchDecodeCapability backend {backend}: register it in "
                "BATCH_DECODE_DOC_MAP and AGENTS.md"
            )
            continue
        for token in spec["agents_tokens"]:  # type: ignore[union-attr]
            if f"`{token}`" not in batch_line:
                errors.append(
                    f"AGENTS.md --decode-batch-size 1..4 list is missing `{token}` ({backend})"
                )
    return errors


class DocHygieneTests(unittest.TestCase):
    def test_no_hardcoded_local_paths_in_tracked_markdown(self) -> None:
        markdown_files = list_tracked_markdown_files(REPO_ROOT)
        self.assertGreater(len(markdown_files), 0, "Expected tracked markdown files")

        violations: list[str] = []
        for path in markdown_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            for lineno, line in find_nonportable_paths(text):
                violations.append(f"{rel}:{lineno}: {line}")

        self.assertEqual(
            violations,
            [],
            "Found hardcoded local/personal paths in tracked markdown files:\n"
            + "\n".join(violations),
        )

    def test_readme_contributors_match_declared_counts_and_parity(self) -> None:
        en_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        zh_text = (REPO_ROOT / "README_zh.md").read_text(encoding="utf-8")

        en_count, en_avatars, en_table = parse_readme_contributors(en_text)
        zh_count, zh_avatars, zh_table = parse_readme_contributors(zh_text)

        self.assertEqual(en_count, len(en_avatars), "README.md summary count != avatar count")
        self.assertEqual(en_count, len(en_table), "README.md summary count != table row count")
        self.assertEqual(en_avatars, en_table, "README.md avatars and table handles differ")

        self.assertEqual(zh_count, len(zh_avatars), "README_zh.md summary count != avatar count")
        self.assertEqual(zh_count, len(zh_table), "README_zh.md summary count != table row count")
        self.assertEqual(zh_avatars, zh_table, "README_zh.md avatars and table handles differ")

        self.assertEqual(en_count, zh_count, "README.md and README_zh.md contributor counts differ")
        self.assertEqual(en_table, zh_table, "README.md and README_zh.md contributor tables differ")

    def test_all_aila_test_suites_documented(self) -> None:
        suites = get_aila_test_suites(REPO_ROOT)
        self.assertGreater(len(suites), 0, "Expected at least one --suite choice")

        for doc_name in ("CONTRIBUTING.md", "AGENTS.md"):
            content = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
            missing = [suite for suite in suites if f"`{suite}`" not in content]
            self.assertEqual(
                missing,
                [],
                f"{doc_name} is missing scripts/aila.py test --suite choices: {missing}",
            )

    def test_path_scanner_rejects_local_paths_and_allows_valid_placeholders(self) -> None:
        sample = "\n".join(
            [
                r'.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4',
                r'-DAILA_LEVEL_ZERO_ROOT="C:/Program Files/LevelZeroSDK/<ver>"',
                r'Copy `tools/server/aila.service` to `~/.config/systemd/user/aila.service`',
                r'.\AilaServer.exe --model D:\models\Qwen4-35B-A3B-BNB-NF4',
                r'--model D:/models/Qwen4-35B-A3B-BNB-NF4',
                r'find ~/src/Aurex ~/src/Aila -newer "$NOW"',
            ]
        )
        findings = find_nonportable_paths(sample)
        self.assertEqual([lineno for lineno, _ in findings], [4, 5, 6])

    def test_contributor_parser_detects_count_mismatch(self) -> None:
        sample = "\n".join(
            [
                '<p>',
                '  <a href="https://github.com/alice" title="@alice"></a>',
                '  <a href="https://github.com/bob" title="@bob"></a>',
                '</p>',
                '<details>',
                '<summary>View all 2 contributors</summary>',
                '| Contributor | PRs | Key Contributions |',
                '| :--- | :---: | :--- |',
                '| **[@alice](https://github.com/alice)** | **1** | Feature |',
                '</details>',
            ]
        )
        declared, avatars, table = parse_readme_contributors(sample)
        self.assertEqual(declared, 2)
        self.assertEqual(avatars, ["alice", "bob"])
        self.assertEqual(table, ["alice"])
        self.assertNotEqual(declared, len(table))

    def test_relative_markdown_links_resolve_in_tracked_markdown(self) -> None:
        markdown_files = list_tracked_markdown_files(REPO_ROOT)
        self.assertGreater(len(markdown_files), 0, "Expected tracked markdown files")

        violations: list[str] = []
        for path in markdown_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            for lineno, label, target in find_broken_relative_links(text, path):
                violations.append(f"{rel}:{lineno}: [{label}]({target})")

        self.assertEqual(
            violations,
            [],
            "Found broken internal relative markdown links:\n" + "\n".join(violations),
        )

    def test_no_flat_docs_labels_for_subdirectory_targets(self) -> None:
        markdown_files = list_tracked_markdown_files(REPO_ROOT)
        self.assertGreater(len(markdown_files), 0, "Expected tracked markdown files")

        violations: list[str] = []
        for path in markdown_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            for lineno, label, target, rel_resolved in find_flat_docs_labels(text, path, REPO_ROOT):
                violations.append(f"{rel}:{lineno}: [{label}]({target}) -> {rel_resolved}")

        self.assertEqual(
            violations,
            [],
            "Found stale flat docs/<file>.md link labels targeting docs subdirectories:\n"
            + "\n".join(violations),
        )

    def test_no_stale_qwen4exp_decode_batch_false_claims(self) -> None:
        if not qwen4exp_supports_decode_batch(REPO_ROOT):
            return

        markdown_files = list_tracked_markdown_files(REPO_ROOT)
        violations: list[str] = []
        for path in markdown_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            for lineno, line in find_stale_qwen4exp_decode_batch_claims(text):
                violations.append(f"{rel}:{lineno}: {line}")

        self.assertEqual(
            violations,
            [],
            "Found stale qwen4exp_nf4 SupportsDecodeBatch() == false claims:\n"
            + "\n".join(violations),
        )

    def test_no_removed_script_references_in_tracked_markdown(self) -> None:
        markdown_files = list_tracked_markdown_files(REPO_ROOT)
        self.assertGreater(len(markdown_files), 0, "Expected tracked markdown files")

        violations: list[str] = []
        for path in markdown_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            for lineno, ref, line in find_removed_script_references(text):
                violations.append(f"{rel}:{lineno}: [{ref}] {line}")

        self.assertEqual(
            violations,
            [],
            "Found references to removed pre-refactor scripts in tracked markdown files:\n"
            + "\n".join(violations),
        )

    def test_all_bench_scripts_indexed_in_perf_readme(self) -> None:
        bench_scripts = list_active_bench_scripts(REPO_ROOT)
        self.assertGreater(len(bench_scripts), 0, "Expected active scripts in tools/bench/")

        perf_readme = REPO_ROOT / "perf" / "README.md"
        text = perf_readme.read_text(encoding="utf-8")
        missing = find_unindexed_bench_scripts(text, perf_readme, REPO_ROOT)
        self.assertEqual(
            missing,
            [],
            "Active scripts in tools/bench/ missing a valid relative link in perf/README.md:\n"
            + "\n".join(missing),
        )

    def test_relative_link_checker_validates_targets_and_ignores_fences_and_urls(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "docs" / "getting-started").mkdir(parents=True)
            (root / "docs" / "getting-started" / "Guide.md").write_text("# Guide\n", encoding="utf-8")
            source = root / "README.md"
            sample = "\n".join(
                [
                    "Valid file: [Guide](docs/getting-started/Guide.md#intro)",
                    "Valid dir: [Getting Started](docs/getting-started/)",
                    "External: [GitHub](https://example.com/missing.md) and [HTTP](http://example.com/x)",
                    "Anchor only: [Section](#overview) and inline `[Bad](missing.md)`",
                    "```markdown",
                    "Fenced link should be ignored: [Ignored](does/not/exist.md)",
                    "```",
                    "~~~",
                    "Tilde fenced link ignored: [Ignored2](also/missing.md)",
                    "~~~",
                    "Broken link: [Missing](docs/getting-started/Nope.md)",
                    "Broken with anchor: [Missing2](missing_dir/file.md#sec)",
                ]
            )
            broken = find_broken_relative_links(sample, source)
            self.assertEqual(
                broken,
                [
                    (11, "Missing", "docs/getting-started/Nope.md"),
                    (12, "Missing2", "missing_dir/file.md#sec"),
                ],
            )

    def test_flat_docs_label_checker_detects_stale_labels_and_allows_valid_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "docs" / "getting-started").mkdir(parents=True)
            (root / "docs" / "README.md").write_text("# Index\n", encoding="utf-8")
            (root / "docs" / "getting-started" / "Linux-A770.md").write_text("# Linux\n", encoding="utf-8")
            source = root / "README.md"
            sample = "\n".join(
                [
                    "Valid subdir label: [docs/getting-started/Linux-A770.md](docs/getting-started/Linux-A770.md)",
                    "Valid root docs label: [docs/README.md](docs/README.md)",
                    "Valid prose label: [Linux Guide](docs/getting-started/Linux-A770.md)",
                    "```markdown",
                    "Fenced flat label ignored: [docs/Linux-A770.md](docs/getting-started/Linux-A770.md)",
                    "```",
                    "Stale flat label: [docs/Linux-A770.md](docs/getting-started/Linux-A770.md)",
                    "Stale code flat label: [`docs/Linux-A770.md`](docs/getting-started/Linux-A770.md)",
                ]
            )
            findings = find_flat_docs_labels(sample, source, root)
            self.assertEqual(
                findings,
                [
                    (7, "docs/Linux-A770.md", "docs/getting-started/Linux-A770.md", "docs/getting-started/Linux-A770.md"),
                    (8, "`docs/Linux-A770.md`", "docs/getting-started/Linux-A770.md", "docs/getting-started/Linux-A770.md"),
                ],
            )

    def test_stale_qwen4exp_decode_batch_scanner_detects_false_claims_and_allows_true(self) -> None:
        sample = "\n".join(
            [
                "`qwen4exp_nf4` returns `true` from `SupportsDecodeBatch()`.",
                "```text",
                "qwen4exp_nf4 keeps SupportsDecodeBatch() == false",
                "```",
                "(`qwen4exp_nf4` keeps `SupportsDecodeBatch() == false`).",
            ]
        )
        findings = find_stale_qwen4exp_decode_batch_claims(sample)
        self.assertEqual([lineno for lineno, _ in findings], [5])

    def test_removed_script_scanner_rejects_stale_names_and_ignores_fences_and_retired_notes(self) -> None:
        sample = "\n".join(
            [
                "Use [`tools/export/convert_voxcpm2_vae.py`](../../tools/export/convert_voxcpm2_vae.py).",
                "```bash",
                "python tools/voxcpm2/convert_vae_weights.py",
                "python tools/perf/ab_receipt.py",
                "```",
                "> Retired pre-refactor scripts (`convert_vae_weights.py`, `verify-q4e.ps1`) were removed.",
                "Requires derived AudioVAE weights (`convert_vae_weights.py`).",
                "Run `tools/perf/ab_receipt.py` or `verify-q4e.ps1`.",
            ]
        )
        findings = find_removed_script_references(sample)
        self.assertEqual(
            [(lineno, ref) for lineno, ref, _ in findings],
            [
                (7, "convert_vae_weights.py"),
                (8, "tools/perf/ab_receipt.py"),
                (8, "verify-q4e.ps1"),
            ],
        )

    def test_bench_script_index_checker_detects_omitted_scripts_and_ignores_non_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bench_dir = root / "tools" / "bench"
            bench_dir.mkdir(parents=True)
            (bench_dir / "prefill-bench.ps1").write_text("# prefill\n", encoding="utf-8")
            (bench_dir / "ab_receipt.py").write_text("# ab\n", encoding="utf-8")
            (bench_dir / "run_smoke.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            (bench_dir / "README.md").write_text("# ignored\n", encoding="utf-8")
            (bench_dir / "__pycache__").mkdir()
            (bench_dir / "__pycache__" / "ab_receipt.cpython-312.pyc").write_bytes(b"")
            (bench_dir / "helpers").mkdir()
            (bench_dir / "helpers" / "helper.py").write_text("# helper\n", encoding="utf-8")

            perf_dir = root / "perf"
            perf_dir.mkdir(parents=True)
            perf_readme = perf_dir / "README.md"
            sample = "\n".join(
                [
                    "| Script | Purpose |",
                    "| :--- | :--- |",
                    "| [`tools/bench/prefill-bench.ps1`](../tools/bench/prefill-bench.ps1) | Prefill |",
                    "Mentioning `tools/bench/ab_receipt.py` without a link does not count.",
                    "```markdown",
                    "[`tools/bench/run_smoke.sh`](../tools/bench/run_smoke.sh)",
                    "```",
                ]
            )
            perf_readme.write_text(sample, encoding="utf-8")

            missing = find_unindexed_bench_scripts(sample, perf_readme, root)
            self.assertEqual(
                missing,
                [
                    "tools/bench/ab_receipt.py",
                    "tools/bench/run_smoke.sh",
                ],
            )

    def test_no_stale_warmup_env_in_tracked_markdown(self) -> None:
        markdown_files = list_tracked_markdown_files(REPO_ROOT)
        self.assertGreater(len(markdown_files), 0, "Expected tracked markdown files")

        violations: list[str] = []
        for path in markdown_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            for lineno, line in find_stale_warmup_env_refs(text):
                violations.append(f"{rel}:{lineno}: {line}")

        self.assertEqual(
            violations,
            [],
            "Found removed AILA_Q4E_SKIP_WARMUP references in tracked markdown files:\n"
            + "\n".join(violations),
        )

    def test_no_removed_verify_tier_flags_in_tracked_markdown(self) -> None:
        markdown_files = list_tracked_markdown_files(REPO_ROOT)
        self.assertGreater(len(markdown_files), 0, "Expected tracked markdown files")

        violations: list[str] = []
        for path in markdown_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            for lineno, line in find_removed_verify_tier_flags(text):
                violations.append(f"{rel}:{lineno}: {line}")

        self.assertEqual(
            violations,
            [],
            "Found removed -Tier fast|ctest|real flags in tracked markdown files:\n"
            + "\n".join(violations),
        )

    def test_all_gpu_smoke_targets_documented_in_agents(self) -> None:
        cmake_text = (REPO_ROOT / "tests" / "CMakeLists.txt").read_text(encoding="utf-8")
        gpu_smoke_targets = extract_cmake_gpu_smoke_targets(cmake_text)
        self.assertGreater(len(gpu_smoke_targets), 0, "Expected at least one gpu_smoke target")

        agents_text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
        missing = [target for target in gpu_smoke_targets if f"`{target}`" not in agents_text]
        self.assertEqual(
            missing,
            [],
            f"AGENTS.md is missing gpu_smoke targets from tests/CMakeLists.txt: {missing}",
        )

    def test_stale_warmup_env_scanner_detects_stale_and_ignores_fences(self) -> None:
        sample = "\n".join(
            [
                "Keep `AILA_INIT_WARMUP` enabled by default.",
                "```powershell",
                "$env:AILA_Q4E_SKIP_WARMUP = '1'",
                "```",
                "~~~",
                "Legacy example: AILA_Q4E_SKIP_WARMUP",
                "~~~",
                "Leave `AILA_Q4E_SKIP_WARMUP` off.",
            ]
        )
        findings = find_stale_warmup_env_refs(sample)
        self.assertEqual([lineno for lineno, _ in findings], [8])

    def test_removed_verify_tier_flag_scanner_detects_legacy_and_allows_cli_flags(self) -> None:
        sample = "\n".join(
            [
                "python scripts/verify.py run --family qwen4_exp --tier fast",
                "python scripts/verify.py run --family qwen4_exp --tier real --model m",
                "```powershell",
                "pwsh -File tools/verify-q4e.ps1 -Tier fast",
                "pwsh -File tools/verify-q4e.ps1 -Tier ctest",
                "```",
                "Run `-Tier fast` during iteration.",
                "Run `-Tier ctest` before commit.",
                "Run `-tier real` before changing defaults.",
            ]
        )
        findings = find_removed_verify_tier_flags(sample)
        self.assertEqual([lineno for lineno, _ in findings], [7, 8, 9])

    def test_cmake_gpu_smoke_extractor_handles_multiline_labels_and_comments(self) -> None:
        sample = "\n".join(
            [
                "# aila_add_gpu_test(CommentedOutTest LABELS \"gpu;gpu_smoke\")",
                "aila_add_gpu_test(AilaSingleLineSmoke",
                '    SOURCES "a.cpp"',
                '    LABELS "gpu;ops;gpu_smoke"',
                "    TIMEOUT 60",
                ")",
                "aila_add_gpu_test(AilaMultiLineSmoke",
                '    SOURCES "b.cpp"',
                "    LABELS",
                '        "gpu;core"',
                "        gpu_smoke  # inline comment",
                "    TIMEOUT 120",
                ")",
                "aila_add_gpu_test(AilaNonSmokeGpu",
                '    SOURCES "c.cpp"',
                '    LABELS "gpu;ops" # gpu_smoke in comment must be ignored',
                "    TIMEOUT 90",
                ")",
            ]
        )
        self.assertEqual(
            extract_cmake_gpu_smoke_targets(sample),
            ["AilaSingleLineSmoke", "AilaMultiLineSmoke"],
        )

    def test_batch_decode_backends_synchronized_across_docs(self) -> None:
        backends = discover_batch_decode_backends(REPO_ROOT)
        self.assertGreaterEqual(len(backends), 4, f"Expected >= 4 batch backends, got {backends}")
        self.assertIn("MuseGlimmerBackend", backends)
        self.assertIn("Qwen4ExpBnb4Backend", backends)

        supported_md = (REPO_ROOT / "docs" / "getting-started" / "Supported_Models.md").read_text(encoding="utf-8")
        readme_md = (REPO_ROOT / "docs" / "README.md").read_text(encoding="utf-8")
        agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")

        errors = (
            find_supported_models_batch_mismatches(supported_md, backends)
            + find_readme_batch_mismatches(readme_md, backends)
            + find_agents_batch_mismatches(agents_md, backends)
        )
        self.assertEqual(
            errors,
            [],
            "Continuous decode batching documentation drift detected:\n" + "\n".join(errors),
        )

    def test_batch_decode_discovery_ignores_comments_and_false_impl(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            models = root / "src" / "models"
            (models / "good").mkdir(parents=True)
            (models / "disabled").mkdir(parents=True)
            (models / "commented").mkdir(parents=True)

            (models / "BackendCapabilities.hpp").write_text(
                "class IBatchDecodeCapability {};\n", encoding="utf-8"
            )
            (models / "good" / "GoodBackend.hpp").write_text(
                "class GoodBackend : public IModelBackend, public IBatchDecodeCapability {\n"
                "    bool SupportsDecodeBatch() const noexcept override { return ready_; }\n"
                "};\n",
                encoding="utf-8",
            )
            (models / "disabled" / "DisabledBackend.hpp").write_text(
                "class DisabledBackend : public IBatchDecodeCapability {\n"
                "    bool SupportsDecodeBatch() const noexcept override { return false; }\n"
                "};\n",
                encoding="utf-8",
            )
            (models / "commented" / "CommentedBackend.hpp").write_text(
                "// class CommentedLine : public IBatchDecodeCapability {};\n"
                "/* class CommentedBlock : public IBatchDecodeCapability {}; */\n",
                encoding="utf-8",
            )
            self.assertEqual(discover_batch_decode_backends(root), {"GoodBackend"})

    def test_batch_decode_doc_scanners_detect_regressions(self) -> None:
        backends = {"MuseGlimmerBackend", "UnmappedFutureBackend"}

        stale_supported = (
            "| **`muse_glimmer`** | MLX affine | `muse_glimmer_mlx4` | ✅ | ✅ | ❌ | ❌ | `DP` |\n"
        )
        supported_errors = find_supported_models_batch_mismatches(stale_supported, backends)
        self.assertEqual(len(supported_errors), 2)
        self.assertTrue(any("muse_glimmer" in err for err in supported_errors))
        self.assertTrue(any("UnmappedFutureBackend" in err for err in supported_errors))

        stale_readme = (
            "| Continuous Decode Batching (`qwen3*`, `qwen35*`, `qwen4exp_nf4`) | Supported | Supported | Notes |\n"
        )
        readme_errors = find_readme_batch_mismatches(stale_readme, backends)
        self.assertEqual(len(readme_errors), 2)
        self.assertTrue(any("muse_glimmer_mlx4" in err for err in readme_errors))
        self.assertTrue(any("UnmappedFutureBackend" in err for err in readme_errors))

        stale_agents = (
            "- **Batch Bounds**: Configurable via `--decode-batch-size 1..4` for `qwen3_nf4`, `qwen4exp_nf4`.\n"
        )
        agents_errors = find_agents_batch_mismatches(stale_agents, backends)
        self.assertEqual(len(agents_errors), 2)
        self.assertTrue(any("muse_glimmer_mlx4" in err for err in agents_errors))
        self.assertTrue(any("UnmappedFutureBackend" in err for err in agents_errors))


if __name__ == "__main__":
    unittest.main()
