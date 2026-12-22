#!/usr/bin/env python3
"""
Score `codesage impact` against compiler-resolved references from a SCIP index.

`impact-oracle.py` derives truth from text and covers JS/TS and PHP. This one
reads a SCIP artifact (scip-python, scip-typescript, scip-go, rust-analyzer,
scip-java, scip-clang, ...), so it covers any language with an indexer and
separates same-named definitions that a text match cannot.

For each sampled definition the truth is the set of indexed files, other than
the defining file(s), holding a non-definition occurrence of that SCIP symbol.
It is compared with the files `codesage impact <handle> --depth 1` returns.
Scores are micro-averaged and split by symbol kind and by whether the name has
one or several definitions in the CodeSage index.

Reading the numbers:
  - Returned files with no SCIP document are dropped: the oracle cannot judge
    them. Referencing files CodeSage did not index are dropped from the truth.
  - An indexer records nothing for a receiver it cannot type, so in dynamic
    languages an `extra` file may be a real call. Precision is a lower bound.
  - `unbound` counts referenced SCIP definitions with no CodeSage symbol of
    that name at that line. They are reported, never scored as misses.

The artifact must be built from the same tree as the CodeSage index. Scoring
stops if a sampled definition's name is not on its recorded line.

Usage:
  scip-python index . --project-name click --output /tmp/click.scip
  codesage init && codesage index --no-semantic
  bench/scip-oracle.py --repo . --scip /tmp/click.scip --binary codesage \
      [--limit 200] [--seed 100] [--show-diff] [--json out.json]

`--scip` may be repeated, one artifact per toolchain. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sqlite3
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

DEFINITION = 1


def _varint(buf: memoryview, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


def fields(buf: memoryview) -> Iterator[tuple[int, int | memoryview]]:
    """Yield (field number, value) for one protobuf message."""
    pos, end = 0, len(buf)
    while pos < end:
        tag, pos = _varint(buf, pos)
        number, wire = tag >> 3, tag & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
            yield number, value
        elif wire == 2:
            size, pos = _varint(buf, pos)
            if pos + size > end:
                raise ValueError("truncated SCIP message")
            yield number, buf[pos : pos + size]
            pos += size
        elif wire in (1, 5):
            pos += 8 if wire == 1 else 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")


def _occurrence(buf: memoryview) -> tuple[int, str, int]:
    """Return (1-based start line, symbol, role bits)."""
    line, symbol, roles = -1, "", 0
    for number, value in fields(buf):
        if number == 1 and isinstance(value, memoryview):
            line = _varint(value, 0)[0] if len(value) else line
        elif number in (8, 9) and isinstance(value, memoryview):
            # single_line_range / multi_line_range: field 1 is the start line,
            # and proto3 omits it when it is zero.
            line = next((v for n, v in fields(value) if n == 1), 0)
        elif number == 2:
            symbol = bytes(value).decode("utf-8")
        elif number == 3:
            roles = value
    return line + 1, symbol, roles


def documents(path: Path) -> Iterator[tuple[str, list[tuple[int, str, int]]]]:
    for number, value in fields(memoryview(path.read_bytes())):
        if number != 2:
            continue
        rel, occurrences = "", []
        for inner, item in fields(value):
            if inner == 1:
                rel = bytes(item).decode("utf-8")
            elif inner == 2:
                occurrences.append(_occurrence(item))
        yield rel, occurrences


def symbol_name(symbol: str) -> str | None:
    """Bare name of a type, term, method, or macro symbol; None for the rest."""
    if symbol.startswith("local "):
        return None
    if symbol.endswith(")."):
        end = symbol.rfind("(")
    elif symbol.endswith(("#", ".", "!")):
        end = len(symbol) - 1
    else:
        return None
    if end <= 0:
        return None
    if symbol[end - 1] == "`":
        start = symbol.rfind("`", 0, end - 1)
        return symbol[start + 1 : end - 1] or None if start >= 0 else None
    start = end
    while start > 0 and symbol[start - 1] not in "/#.]` ":
        start -= 1
    return symbol[start:end] or None


@dataclass
class Definition:
    name: str
    sites: list[tuple[str, int]] = field(default_factory=list)
    referencing: set[str] = field(default_factory=set)

    @property
    def files(self) -> set[str]:
        return {path for path, _ in self.sites}


def canonical(symbol: str) -> str:
    """Join one Python module's symbols across package identities.

    scip-python names a module by its path from the project root and by the
    package that provides it, so a checkout's `src.click.core` and the
    `click.core` its tests import (often an installed copy) never match.
    """
    parts = symbol.split(" ", 4)
    if len(parts) < 5 or parts[0] != "scip-python":
        return symbol
    descriptors = parts[4]
    for prefix in ("`src.", "src."):
        if descriptors.startswith(prefix):
            descriptors = prefix[:-4] + descriptors[len(prefix) :]
            break
    module, slash, rest = descriptors.partition("/")
    return f"scip-python {module.strip('`')}{slash}{rest}"


def load_scip(paths: list[Path]) -> tuple[dict[str, Definition], set[str]]:
    """Return in-project definitions by SCIP symbol, and the covered files."""
    definitions: dict[str, Definition] = {}
    references: dict[str, set[str]] = defaultdict(set)
    covered: set[str] = set()
    for path in paths:
        for rel, occurrences in documents(path):
            covered.add(rel)
            for line, symbol, roles in occurrences:
                name = symbol_name(symbol)
                if name is None or line < 1:
                    continue
                symbol = canonical(symbol)
                if roles & DEFINITION:
                    definitions.setdefault(symbol, Definition(name)).sites.append((rel, line))
                else:
                    references[symbol].add(rel)
    for symbol, definition in definitions.items():
        definition.referencing = references.get(symbol, set())
    return definitions, covered


@dataclass(frozen=True)
class Indexed:
    name: str
    qualified: str
    kind: str
    path: str
    start: int
    end: int


def load_index(repo: Path) -> tuple[set[str], dict[tuple[str, str], list[Indexed]], dict[str, int]]:
    db = repo / ".codesage" / "index.db"
    if not db.exists():
        sys.exit(f"no index at {db}; run `codesage init && codesage index --no-semantic`")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        files = {row[0] for row in con.execute("SELECT path FROM files")}
        by_site: dict[tuple[str, str], list[Indexed]] = defaultdict(list)
        owners: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for row in con.execute(
            "SELECT s.name, s.qualified_name, s.kind, f.path, s.line_start, s.line_end"
            " FROM symbols s JOIN files f ON f.id = s.file_id"
        ):
            symbol = Indexed(*row)
            by_site[symbol.path, symbol.name].append(symbol)
            owners[symbol.name].add((symbol.path, symbol.qualified))
    finally:
        con.close()
    return files, by_site, {name: len(where) for name, where in owners.items()}


def bind(definition: Definition, by_site: dict[tuple[str, str], list[Indexed]]) -> list[Indexed]:
    """CodeSage symbols for one definition; empty when none matches.

    The match is the innermost same-named symbol whose span holds a definition
    site. SCIP gives overload stubs and conditional redefinitions one symbol,
    so every CodeSage symbol sharing that qualified name in the file counts.
    """
    for path, line in definition.sites:
        named = by_site.get((path, definition.name), [])
        spans = [s for s in named if s.start <= line <= s.end]
        if spans:
            best = min(spans, key=lambda s: (s.end - s.start, s.start))
            return [s for s in named if (s.qualified, s.kind) == (best.qualified, best.kind)]
    return []


def query(binary: str, repo: Path, *args: str) -> list[dict]:
    proc = subprocess.run([binary, *args, "--json"], cwd=repo, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"{binary} {' '.join(args)} failed ({proc.returncode}):\n{proc.stderr}")
    results = json.loads(proc.stdout).get("results")
    if not isinstance(results, list):
        sys.exit(f"{args[0]} returned no results list")
    return results


def handles_for(binary: str, repo: Path, symbols: list[Indexed]) -> list[str]:
    wanted = {(s.path, s.start, s.kind) for s in symbols}
    rows = query(binary, repo, "find-symbol", symbols[0].name)
    found = {(r["file_path"], r["line_start"], r["kind"]): r["handle"] for r in rows}
    if not wanted <= found.keys():
        sys.exit(f"find-symbol did not return indexed symbols {sorted(wanted - found.keys())}")
    return sorted({found[key] for key in wanted})


def check_fresh(repo: Path, definition: Definition) -> None:
    path, line = definition.sites[0]
    try:
        text = (repo / path).read_text(encoding="utf-8", errors="replace").splitlines()[line - 1]
    except (OSError, IndexError):
        text = ""
    if definition.name not in text:
        sys.exit(f"SCIP artifact does not match the tree: {definition.name!r} is not at {path}:{line}")


@dataclass
class Tally:
    symbols: int = 0
    truth: int = 0
    returned: int = 0
    hit: int = 0

    def add(self, truth: set[str], returned: set[str]) -> None:
        self.symbols += 1
        self.truth += len(truth)
        self.returned += len(returned)
        self.hit += len(truth & returned)

    def row(self) -> dict[str, float]:
        precision = self.hit / self.returned if self.returned else 0.0
        recall = self.hit / self.truth if self.truth else 0.0
        return {**vars(self), "precision": precision, "recall": recall}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--scip", required=True, type=Path, action="append")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--limit", type=int, default=200, help="definitions to sample; 0 scores all")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--show-diff", action="store_true", help="list missed and extra files per symbol")
    ap.add_argument("--json", type=Path, help="write per-symbol sets and scores here")
    args = ap.parse_args()

    repo = args.repo.resolve()
    binary = shutil.which(args.binary) or sys.exit(f"no such binary: {args.binary}")
    binary = str(Path(binary).resolve())

    definitions, covered = load_scip(args.scip)
    files, by_site, name_counts = load_index(repo)
    judged = covered & files
    if not judged:
        sys.exit("no SCIP document path matches an indexed file; build the artifact from the repo root")

    eligible: list[tuple[str, Definition, list[Indexed]]] = []
    unbound = 0
    for symbol, definition in sorted(definitions.items()):
        if not (definition.referencing - definition.files) & judged:
            continue
        indexed = bind(definition, by_site)
        if indexed:
            eligible.append((symbol, definition, indexed))
        else:
            unbound += 1
    sample = eligible
    if args.limit and len(eligible) > args.limit:
        sample = random.Random(args.seed).sample(eligible, args.limit)

    tallies: dict[str, Tally] = defaultdict(Tally)
    report: dict[str, dict] = {}
    for symbol, definition, indexed in sample:
        check_fresh(repo, definition)
        truth = (definition.referencing - definition.files) & judged
        handles = handles_for(binary, repo, indexed)
        rows = [r for h in handles for r in query(binary, repo, "impact", h, "--symbol", "--depth", "1")]
        returned = ({row["file_path"] for row in rows} - definition.files) & judged
        shared = "shared name" if name_counts[definition.name] > 1 else "unique name"
        for bucket in ("TOTAL", f"kind {indexed[0].kind}", shared):
            tallies[bucket].add(truth, returned)
        report[symbol] = {
            "handles": handles,
            "missed": sorted(truth - returned),
            "extra": sorted(returned - truth),
            "hit": sorted(truth & returned),
        }
        if args.show_diff and truth != returned:
            print(" ".join(handles))
            for path in sorted(truth - returned):
                print(f"    missed  {path}")
            for path in sorted(returned - truth):
                print(f"    extra   {path}")

    print(f"files judged {len(judged)}, eligible {len(eligible)}, sampled {len(sample)}, unbound {unbound}")
    print(f"{'bucket':<20} {'syms':>5} {'truth':>6} {'ret':>6} {'hit':>6}  {'P':>5} {'R':>5}")
    for bucket in sorted(tallies, key=lambda b: (b == "TOTAL", b)):
        row = tallies[bucket].row()
        print(
            f"{bucket:<20} {row['symbols']:>5} {row['truth']:>6} {row['returned']:>6} {row['hit']:>6}"
            f"  {row['precision']:>5.2f} {row['recall']:>5.2f}"
        )
    if args.json:
        summary = {bucket: tally.row() for bucket, tally in tallies.items()}
        args.json.write_text(json.dumps({"summary": summary, "unbound": unbound, "symbols": report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
