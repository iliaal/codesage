#!/usr/bin/env python3
"""SCIP-oracle regressions. Run: python3 bench/test_scip_oracle.py"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sqlite3
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("scip_oracle", HERE / "scip-oracle.py")
oracle = importlib.util.module_from_spec(spec)
sys.modules["scip_oracle"] = oracle
spec.loader.exec_module(oracle)
failures: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        failures.append(label)


def varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def blob(number: int, payload: bytes) -> bytes:
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def occurrence(line: int, symbol: str, definition: bool = False, modern: bool = False) -> bytes:
    if modern:
        out = blob(8, varint(1 << 3) + varint(line - 1) if line > 1 else b"")
    else:
        out = blob(1, varint(line - 1) + varint(4) + varint(9))
    out += blob(2, symbol.encode())
    return out + (varint(3 << 3) + varint(1) if definition else b"")


def document(path: str, *occurrences: bytes) -> bytes:
    return blob(2, blob(1, path.encode()) + b"".join(blob(2, o) for o in occurrences))


for symbol, name in {
    "scip-go gomod x v1 `x/y`/Router#Handle().": "Handle",
    "scip-go gomod x v1 `x/y`/Router#": "Router",
    "rust-analyzer cargo x 1 macros/vec!": "vec",
    "rust-analyzer cargo x 1 de/impl#[Content][Drop]drop().": "drop",
    "rust-analyzer cargo x 1 de/impl#[`Seq<T>`]next().": "next",
    "scip-typescript npm x 1 src/`a.ts`/`odd name`().": "odd name",
    "scip-typescript npm x 1 src/`a.ts`/LIMIT.": "LIMIT",
    "scip-python python x 1 `x.y`/f().(arg)": None,
    "scip-python python x 1 `x.y`/": None,
    "local 4": None,
}.items():
    check(oracle.symbol_name(symbol) == name, f"symbol name of {symbol}")

check(
    oracle.canonical("scip-python python app 1 `src.app.core`/run().")
    == oracle.canonical("scip-python python app 8.3.1 `app.core`/run()."),
    "src-layout checkout and installed copy share one identity",
)
go = "scip-go gomod x v1 `x/y`/Run()."
check(oracle.canonical(go) == go, "other indexers keep their package identity")

RUN = "scip-go gomod x v1 x/Run()."
OTHER = "scip-go gomod x v1 z/Run()."
GONE = "scip-go gomod x v1 x/Gone()."
artifact = b"".join(
    [
        blob(1, b""),
        document("a.go", occurrence(1, RUN, definition=True, modern=True), occurrence(9, GONE, definition=True)),
        document("z.go", occurrence(300, OTHER, definition=True)),
        document("b.go", occurrence(2, RUN, modern=True), occurrence(3, GONE)),
        document("c.go", occurrence(4, OTHER), occurrence(5, "local 1")),
        document("unindexed.go", occurrence(2, RUN)),
    ]
)

with tempfile.TemporaryDirectory() as tmp:
    repo = Path(tmp)
    scip = repo / "index.scip"
    scip.write_bytes(artifact)
    (repo / "a.go").write_text("func Run() {}\n")
    (repo / "z.go").write_text("\n" * 299 + "func Run() {}\n")
    (repo / ".codesage").mkdir()
    con = sqlite3.connect(repo / ".codesage" / "index.db")
    con.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, path TEXT)")
    con.execute(
        "CREATE TABLE symbols (file_id INT, name TEXT, qualified_name TEXT, kind TEXT, line_start INT, line_end INT)"
    )
    con.executemany(
        "INSERT INTO files VALUES (?, ?)", [(1, "a.go"), (2, "b.go"), (3, "c.go"), (4, "z.go"), (5, "nodoc.go")]
    )
    con.executemany(
        "INSERT INTO symbols VALUES (?, 'Run', 'Run', 'function', ?, ?)", [(1, 1, 1), (4, 300, 300)]
    )
    con.commit()
    con.close()

    definitions, covered = oracle.load_scip([scip])
    check(definitions[RUN].sites == [("a.go", 1)], "an omitted zero start line reads as line 1")
    check(definitions[OTHER].sites == [("z.go", 300)], "multi-byte lines decode")
    check(definitions[RUN].referencing == {"b.go", "unindexed.go"}, "references stay with their own symbol")
    check(covered == {"a.go", "b.go", "c.go", "z.go", "unindexed.go"}, "every document counts as covered")

    # The tool under test credits both definitions with c.go, and reports a
    # file the artifact never covered.
    def fake_query(binary: str, root: Path, *args: str) -> list[dict]:
        if args[0] == "find-symbol":
            return [
                {"file_path": "a.go", "line_start": 1, "kind": "function", "handle": "sym:a.go#Run"},
                {"file_path": "z.go", "line_start": 300, "kind": "function", "handle": "sym:z.go#Run"},
            ]
        files = {"sym:a.go#Run": ["b.go", "c.go", "nodoc.go"], "sym:z.go#Run": ["c.go"]}[args[1]]
        return [{"file_path": path} for path in files]

    out = repo / "out.json"
    argv = ["scip-oracle.py", "--repo", tmp, "--scip", str(scip), "--binary", sys.executable, "--json", str(out)]
    with patch.object(oracle, "query", fake_query), patch.object(sys, "argv", argv):
        with contextlib.redirect_stdout(io.StringIO()):
            oracle.main()
        report = json.loads(out.read_text())
        total = report["summary"]["TOTAL"]
        check((total["truth"], total["returned"], total["hit"]) == (2, 3, 2), "totals exclude unjudgeable files")
        check(report["symbols"][RUN]["extra"] == ["c.go"], "a homonym's caller counts as extra")
        check(report["symbols"][OTHER]["missed"] == [], "the homonym keeps its own caller")
        check(report["summary"]["shared name"]["symbols"] == 2, "same-named definitions land in the shared bucket")
        check(report["unbound"] == 1, "a definition CodeSage lacks is reported, not scored")

        (repo / "a.go").write_text("package moved\n")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                oracle.main()
            check(False, "a stale artifact stops scoring")
        except SystemExit as exc:
            check("does not match the tree" in str(exc), "a stale artifact names the mismatch")

if failures:
    sys.exit("FAILED:\n" + "\n".join(f"  {label}" for label in failures))
print("scip-oracle regressions passed")
