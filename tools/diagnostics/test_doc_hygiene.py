"""Portable stdlib-only documentation hygiene checks for Aila."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import re
import subprocess
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]

NON_SYSTEM_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[D-Zd-z]:[\\/]")
PERSONAL_HOME_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:~/src/|/home/[A-Za-z0-9._-]+/|C:[\\/]Users[\\/][A-Za-z0-9._-]+[\\/])"
)
SUMMARY_COUNT_RE = re.compile(r"<summary>.*?\b(\d+)\b.*?</summary>", re.DOTALL)
AVATAR_HANDLE_RE = re.compile(r'href="https://github\.com/([A-Za-z0-9-]+)"\s+title="@([A-Za-z0-9-]+)"')
TABLE_HANDLE_RE = re.compile(r"^\|\s*\*\*\[@([A-Za-z0-9-]+)\]\(https://github\.com/\1\)\*\*\s*\|")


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


if __name__ == "__main__":
    unittest.main()
