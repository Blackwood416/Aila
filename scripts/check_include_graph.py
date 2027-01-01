#!/usr/bin/env python3
"""Static C/C++ module include-graph verifier for Aila (stdlib only).

Enforces the layered acyclic module architecture across `include/` and `src/`:
1. Zero non-trivial strongly connected components (Tarjan SCC size >= 2) at sub-module granularity
   (including `src/core/*`, `src/memory/*`, `src/ops/*`, and `src/models/*`).
2. Zero `src/` (including `../src/`) includes in any public header under `include/`.
3. Zero outgoing internal module edges and zero SYCL/oneDNN includes in `src/base/`.
4. Zero `src/ops/` or `src/generation/` includes in `src/ipc/` (only `src/base/`
   is permitted among internal modules).
5. Zero `src/inference/Session.hpp` include in `src/models/qwen4_exp/Qwen4ExpMtpRuntime.hpp`.
6. Zero `src/core/`, `src/models/`, `src/ops/`, `src/engine/`, `src/inference/`, or `src/memory/`
   (including sub-modules under those roots) includes in `src/server/` (host-only server boundary).
7. Zero `src/ipc/` includes in `src/inference/`.
8. Strict family-private ops isolation: `src/models/<A>/` and `src/ops/<A>/` may never include
   another family's private ops under `src/ops/{qwen4_exp,mistral_large5,muse_glimmer,dory2,audio}/`.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import re
import sys
from pathlib import Path

SOURCE_SUFFIXES = frozenset({".h", ".hpp", ".c", ".cpp"})

# Relative include search roots matching CMakeLists.txt.
SEARCH_ROOTS = (
    "include",
    "src",
    "src/utils",
    "src/core",
    "src/ops",
    "src/memory",
    "src/models",
    "src/audio",
    "src/bench",
    "src/lora",
    "src/templates/jinja",
)

# Strip C/C++ block and line comments while preserving newlines for line numbers.
_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_QUOTED_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_ANGLE_INCLUDE_RE = re.compile(r"^\s*#\s*include\s*<([^>]+)>", re.MULTILINE)

_FORBIDDEN_BASE_SYSTEM_PREFIXES = (
    "sycl/",
    "CL/sycl",
    "dnnl",
    "oneapi/dnnl",
)


@dataclasses.dataclass(frozen=True)
class IncludeEdge:
    src_file: str
    line: int
    raw_include: str
    dst_file: str
    src_module: str
    dst_module: str


@dataclasses.dataclass
class CheckReport:
    modules: list[str]
    cross_module_edges: list[IncludeEdge]
    cycles: list[list[str]]
    violations: list[str]

    @property
    def ok(self) -> bool:
        return not self.cycles and not self.violations


def _strip_comments_preserve_lines(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    return _COMMENT_RE.sub(_repl, text)


_SUBMODULE_ROOTS = frozenset({"core", "memory", "ops", "models"})
_PRIVATE_OP_FAMILIES = frozenset({"qwen4_exp", "mistral_large5", "muse_glimmer", "dory2", "audio"})
_FORBIDDEN_SERVER_MODULE_ROOTS = (
    "src/core",
    "src/models",
    "src/ops",
    "src/engine",
    "src/inference",
    "src/memory",
)


def _matching_module_root(mod: str, roots: tuple[str, ...]) -> str | None:
    for root_mod in roots:
        if mod == root_mod or mod.startswith(f"{root_mod}/"):
            return root_mod
    return None


def module_of(rel_posix: str) -> str:
    parts = rel_posix.split("/")
    if len(parts) >= 4 and parts[0] == "src" and parts[1] in _SUBMODULE_ROOTS:
        return f"{parts[0]}/{parts[1]}/{parts[2]}"
    if len(parts) >= 3:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


def _resolve_include(root: Path, src_file: Path, inc: str, search_dirs: list[Path]) -> Path | None:
    candidate = (src_file.parent / inc).resolve()
    if candidate.is_file() and candidate.is_relative_to(root):
        return candidate
    for search_dir in search_dirs:
        candidate = (search_dir / inc).resolve()
        if candidate.is_file() and candidate.is_relative_to(root):
            return candidate
    return None


def tarjan_scc(modules: set[str], adjacency: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    # Iterative Tarjan avoids recursion depth issues on large graphs.
    def strongconnect(start: str) -> None:
        nonlocal index
        call_stack: list[tuple[str, list[str], int]] = []
        indices[start] = index
        lowlink[start] = index
        index += 1
        stack.append(start)
        on_stack.add(start)
        call_stack.append((start, sorted(adjacency.get(start, ())), 0))

        while call_stack:
            v, neighbors, idx = call_stack[-1]
            if idx < len(neighbors):
                call_stack[-1] = (v, neighbors, idx + 1)
                w = neighbors[idx]
                if w not in indices:
                    indices[w] = index
                    lowlink[w] = index
                    index += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, sorted(adjacency.get(w, ())), 0))
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[v])
                if lowlink[v] == indices[v]:
                    component: list[str] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        component.append(w)
                        if w == v:
                            break
                    sccs.append(sorted(component))

    for mod in sorted(modules):
        if mod not in indices:
            strongconnect(mod)
    return sccs


def check_repo(root: Path) -> CheckReport:
    root = root.resolve()
    search_dirs = [(root / rel).resolve() for rel in SEARCH_ROOTS]

    files: list[Path] = []
    for base in ("include", "src"):
        base_path = root / base
        if not base_path.is_dir():
            continue
        for path in sorted(base_path.rglob("*")):
            if path.is_file() and path.suffix in SOURCE_SUFFIXES:
                files.append(path)

    modules: set[str] = set()
    adjacency: dict[str, set[str]] = collections.defaultdict(set)
    cross_module_edges: list[IncludeEdge] = []
    violations: list[str] = []

    for path in files:
        rel_from = path.relative_to(root).as_posix()
        mod_from = module_of(rel_from)
        modules.add(mod_from)

        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        cleaned = _strip_comments_preserve_lines(raw_text)

        # Check forbidden system headers inside src/base/
        if mod_from == "src/base":
            for m in _ANGLE_INCLUDE_RE.finditer(cleaned):
                sys_inc = m.group(1)
                if any(sys_inc.startswith(prefix) for prefix in _FORBIDDEN_BASE_SYSTEM_PREFIXES):
                    line_no = cleaned.count("\n", 0, m.start()) + 1
                    violations.append(
                        f"src/base/ forbidden compute header: {rel_from}:{line_no} includes <{sys_inc}>"
                    )

        for m in _QUOTED_INCLUDE_RE.finditer(cleaned):
            inc = m.group(1)
            line_no = cleaned.count("\n", 0, m.start()) + 1

            # Explicit syntax guard on public headers under include/ for src/ and ../src/
            if rel_from.startswith("include/") and ("../src/" in inc or inc.startswith("src/")):
                violations.append(
                    f"Public header leak: {rel_from}:{line_no} includes \"{inc}\""
                )

            target = _resolve_include(root, path, inc, search_dirs)
            if target is None:
                continue
            rel_to = target.relative_to(root).as_posix()
            if not (rel_to.startswith("include/") or rel_to.startswith("src/")):
                continue

            mod_to = module_of(rel_to)
            modules.add(mod_to)

            if rel_from.startswith("include/") and rel_to.startswith("src/"):
                msg = f"Public header leak: {rel_from}:{line_no} includes \"{inc}\" -> {rel_to}"
                if not any(f"{rel_from}:{line_no}" in v for v in violations):
                    violations.append(msg)

            if rel_from == "src/models/qwen4_exp/Qwen4ExpMtpRuntime.hpp" and rel_to == "src/inference/Session.hpp":
                violations.append(
                    f"Forbidden back-edge: {rel_from}:{line_no} includes \"{inc}\" -> {rel_to}"
                )

            if mod_from != mod_to:
                edge = IncludeEdge(
                    src_file=rel_from,
                    line=line_no,
                    raw_include=inc,
                    dst_file=rel_to,
                    src_module=mod_from,
                    dst_module=mod_to,
                )
                cross_module_edges.append(edge)
                adjacency[mod_from].add(mod_to)

                if mod_from == "src/base":
                    violations.append(
                        f"src/base/ must have zero outgoing internal module edges: "
                        f"{rel_from}:{line_no} includes \"{inc}\" -> {rel_to} ({mod_to})"
                    )
                elif mod_from == "src/ipc" and mod_to != "src/base":
                    violations.append(
                        f"src/ipc/ may only depend on src/base/: "
                        f"{rel_from}:{line_no} includes \"{inc}\" -> {rel_to} ({mod_to})"
                    )
                elif mod_from == "src/server" and (
                    forbidden_root := _matching_module_root(mod_to, _FORBIDDEN_SERVER_MODULE_ROOTS)
                ):
                    violations.append(
                        f"src/server/ must not depend on {forbidden_root}/: "
                        f"{rel_from}:{line_no} includes \"{inc}\" -> {rel_to} ({mod_to})"
                    )
                elif mod_from == "src/inference" and (mod_to == "src/ipc" or mod_to.startswith("src/ipc/")):
                    violations.append(
                        f"src/inference/ must not depend on src/ipc/: "
                        f"{rel_from}:{line_no} includes \"{inc}\" -> {rel_to} ({mod_to})"
                    )
                elif mod_to.startswith("src/ops/"):
                    dst_family = mod_to.split("/", 2)[2]
                    if dst_family in _PRIVATE_OP_FAMILIES:
                        if mod_from.startswith("src/models/"):
                            src_family = mod_from.split("/", 2)[2]
                            if src_family != dst_family:
                                violations.append(
                                    f"Cross-family private ops violation: "
                                    f"{rel_from}:{line_no} ({mod_from}) includes \"{inc}\" -> {rel_to} ({mod_to})"
                                )
                        elif mod_from == "src/ops" or mod_from.startswith("src/ops/"):
                            src_family = mod_from.split("/", 2)[2] if mod_from.startswith("src/ops/") else ""
                            if src_family != dst_family:
                                violations.append(
                                    f"Cross-family private ops violation: "
                                    f"{rel_from}:{line_no} ({mod_from}) includes \"{inc}\" -> {rel_to} ({mod_to})"
                                )

    sccs = tarjan_scc(modules, adjacency)
    cycles = [scc for scc in sccs if len(scc) >= 2]
    return CheckReport(
        modules=sorted(modules),
        cross_module_edges=cross_module_edges,
        cycles=cycles,
        violations=violations,
    )


def format_report(report: CheckReport) -> str:
    lines: list[str] = [
        f"Include-graph check: {len(report.modules)} modules, "
        f"{len(report.cross_module_edges)} cross-module edges, "
        f"{len(report.cycles)} cycle(s), {len(report.violations)} policy violation(s)."
    ]
    if report.cycles:
        lines.append("\nDetected dependency cycles (strongly connected components of size >= 2):")
        for idx, scc in enumerate(report.cycles, 1):
            scc_set = set(scc)
            lines.append(f"  Cycle {idx} (size {len(scc)}): {', '.join(scc)}")
            for edge in report.cross_module_edges:
                if edge.src_module in scc_set and edge.dst_module in scc_set:
                    lines.append(
                        f"    {edge.src_module} -> {edge.dst_module}: "
                        f"{edge.src_file}:{edge.line} (#include \"{edge.raw_include}\" -> {edge.dst_file})"
                    )
    if report.violations:
        lines.append("\nDetected boundary violations:")
        for v in report.violations:
            lines.append(f"  - {v}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Aila C/C++ module include graph is acyclic.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root containing include/ and src/ (default: repo root)",
    )
    args = parser.parse_args(argv)
    report = check_repo(args.root)
    print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
