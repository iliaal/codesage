#!/usr/bin/env python3
"""Export training sources and mine CodeSage hard-negative candidate pools.

Strictly restricted to `split == "train"` repositories. Refuses any `dev` or
`holdout` repository to make evaluation leakage impossible by construction.

Stages:
  1. `export-sources`:
       Reads indexed `train` repos and writes:
         - `<work_dir>/datasets/train_sources.jsonl.gz` (for Colab query gen)
         - `<work_dir>/datasets/train_git_queries.jsonl.gz` (real git queries)
  2. `mine-candidates`:
       Combines `train_git_queries.jsonl.gz` + Colab-produced
       `train_llm_queries.jsonl.gz`, runs CodeSage's pre-rerank search (warm
       daemon, Jina + BM25 hybrid + boosts, top-50 candidates), enriches every
       candidate with both raw `content` and normalized `header_content`, and
       writes `<work_dir>/datasets/train_candidates.jsonl.gz`.

Usage:
    python3 bench/reranker_distill/mine_training_data.py --stage export-sources
    python3 bench/reranker_distill/mine_training_data.py --stage mine-candidates \
        --llm-queries ~/ai/codesage-model-opt/datasets/train_llm_queries.jsonl.gz
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import random
import re
import shutil
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reranker_distill.build_eval_corpora import (  # noqa: E402
    extract_git_commit_cases,
    indexed_semantic_files,
    is_eligible_eval_path,
)
from reranker_distill.common import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_WORK_DIR,
    RepoEntry,
    atomic_write_text,
    format_rerank_header_text,
    load_manifest,
    sha256_file,
)
from reranker_distill.prepare_repos import parse_json_output  # noqa: E402

MAX_SOURCE_CHARS = 12_000
MIN_SOURCE_LINES = 25
MAX_SOURCE_LINES = 600


def _write_jsonl_gz(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")
    tmp.replace(path)
    return sha256_file(path)


def _read_jsonl_gz(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_symbols_by_file(repo_dir: Path) -> dict[str, list[tuple[str, str, int, int]]]:
    db_path = repo_dir / ".codesage" / "index.db"
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            """
            SELECT f.path, s.name, s.qualified_name, s.kind, s.line_start, s.line_end
            FROM symbols s
            JOIN files f ON f.id = s.file_id
            ORDER BY f.path, s.line_start
            """
        ).fetchall()
    finally:
        con.close()

    by_file: dict[str, list[tuple[str, str, int, int]]] = defaultdict(list)
    for path, name, qname, kind, start, end in rows:
        display = qname if qname and qname != name else name
        by_file[path].append((display, kind, int(start), int(end)))
    return by_file


def overlapping_symbols(
    file_symbols: list[tuple[str, str, int, int]],
    start_line: int,
    end_line: int,
) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for name, kind, s_start, s_end in file_symbols:
        if s_start <= s_end and s_start <= end_line and s_end >= start_line:
            out.append((name, kind))
    return out


def fetch_chunks_for_file(repo_dir: Path, rel_path: str, limit: int = 2) -> list[dict]:
    """Read stored chunks for `rel_path` from the index's FTS content table."""
    db_path = repo_dir / ".codesage" / "index.db"
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = [
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'chunks_%_fts_content'"
            ).fetchall()
        ]
        if not tables:
            return []
        table = tables[0]
        rows = con.execute(
            f'SELECT c0, c1, c2, c3, c4 FROM "{table}" WHERE c1 = ? ORDER BY CAST(c3 AS INTEGER) LIMIT ?',
            (rel_path, limit),
        ).fetchall()
        return [
            {
                "content": str(c0),
                "file_path": str(c1),
                "language": str(c2),
                "start_line": int(c3),
                "end_line": int(c4),
            }
            for c0, c1, c2, c3, c4 in rows
        ]
    finally:
        con.close()


def assert_train_only(entries: list[RepoEntry]) -> None:
    non_train = [e.slug for e in entries if e.split != "train"]
    if non_train:
        raise ValueError(
            f"refusing to mine non-train repositories (leakage guard): {non_train}"
        )


def stage_export_sources(
    entries: list[RepoEntry],
    work_dir: Path,
    *,
    files_per_repo: int,
    git_per_repo: int,
    seed: int,
) -> int:
    assert_train_only(entries)
    source_rows: list[dict] = []
    git_rows: list[dict] = []

    for i, entry in enumerate(entries, start=1):
        repo_dir = entry.local_dir(work_dir)
        if not repo_dir.is_dir():
            raise FileNotFoundError(f"missing train repo checkout: {repo_dir}")

        indexed = indexed_semantic_files(repo_dir)
        by_file_syms = load_symbols_by_file(repo_dir)

        eligible_paths: list[str] = []
        for rel in sorted(indexed):
            if not is_eligible_eval_path(rel, entry.language):
                continue
            full = repo_dir / rel
            if not full.is_file():
                continue
            try:
                text = full.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            line_count = text.count("\n") + 1
            if MIN_SOURCE_LINES <= line_count <= MAX_SOURCE_LINES:
                eligible_paths.append(rel)

        rng = random.Random(seed + sum(ord(ch) for ch in entry.slug))
        rng.shuffle(eligible_paths)
        sampled = eligible_paths[:files_per_repo]

        for rel in sampled:
            text = (repo_dir / rel).read_text(encoding="utf-8", errors="ignore")
            if len(text) > MAX_SOURCE_CHARS:
                text = text[:MAX_SOURCE_CHARS] + "\n... (truncated)\n"
            syms = [
                f"{name} ({kind})"
                for name, kind, _, _ in by_file_syms.get(rel, [])[:30]
            ]
            source_rows.append(
                {
                    "repo_slug": entry.slug,
                    "repo_id": entry.repo_id,
                    "language": entry.language,
                    "commit": entry.commit,
                    "rel_path": rel,
                    "symbols": syms,
                    "content": text,
                }
            )

        git_cases = extract_git_commit_cases(
            repo_dir,
            entry.language,
            indexed,
            max_cases=git_per_repo,
            max_commits=250,
            seed=seed + i,
        )
        for c in git_cases:
            git_rows.append(
                {
                    "query_id": f"{entry.repo_id}__{c['id']}",
                    "repo_slug": entry.slug,
                    "repo_id": entry.repo_id,
                    "language": entry.language,
                    "query": c["query"],
                    "query_type": "git_commit",
                    "expected_files": c["expected_files"],
                }
            )

        print(
            f"  [{i:2d}/{len(entries)}] {entry.slug:28} ({entry.language:10}): "
            f"{len(sampled)} sources, {len(git_cases)} git queries",
            file=sys.stderr,
        )

    ds_dir = work_dir / "datasets"
    sources_path = ds_dir / "train_sources.jsonl.gz"
    git_path = ds_dir / "train_git_queries.jsonl.gz"
    sources_sha = _write_jsonl_gz(sources_path, source_rows)
    git_sha = _write_jsonl_gz(git_path, git_rows)

    meta = {
        "stage": "export-sources",
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repos": len(entries),
        "sources_count": len(source_rows),
        "sources_path": str(sources_path),
        "sources_sha256": sources_sha,
        "git_queries_count": len(git_rows),
        "git_queries_path": str(git_path),
        "git_queries_sha256": git_sha,
    }
    atomic_write_text(ds_dir / "export_manifest.json", json.dumps(meta, indent=2) + "\n")
    print(
        f"\nExported {len(source_rows)} source files and {len(git_rows)} git queries to {ds_dir}",
        file=sys.stderr,
    )
    return 0


def assert_no_reranker_configured(repo_dir: Path) -> None:
    cfg = (repo_dir / ".codesage" / "config.toml").read_text(encoding="utf-8")
    if re.search(r"^\s*reranker\s*=", cfg, re.M):
        raise RuntimeError(
            f"{repo_dir} has a reranker configured in .codesage/config.toml; "
            "training candidate mining requires pre-rerank retrieval (rerun prepare_repos.py --split train)"
        )


def run_pre_rerank_search(
    codesage_bin: str,
    repo_dir: Path,
    query: str,
    limit: int,
) -> list[dict]:
    proc = subprocess.run(
        [codesage_bin, "search", "--json", "--limit", str(limit), query],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"codesage search failed (rc={proc.returncode}): {proc.stderr.strip()[:300]}")
    payload = parse_json_output(proc.stdout)
    results = payload.get("results") if isinstance(payload, dict) else payload
    if not isinstance(results, list):
        raise ValueError(f"unexpected search JSON shape: {type(payload)}")
    return results


def stage_mine_candidates(
    entries: list[RepoEntry],
    work_dir: Path,
    *,
    codesage_bin: str,
    git_queries_path: Path,
    llm_queries_path: Path | None,
    limit: int,
    inject_missing_positives: bool,
) -> int:
    assert_train_only(entries)
    entry_by_slug = {e.slug: e for e in entries}

    queries: list[dict] = []
    if git_queries_path.is_file():
        queries.extend(_read_jsonl_gz(git_queries_path))
    if llm_queries_path is not None:
        if not llm_queries_path.is_file():
            raise FileNotFoundError(f"missing --llm-queries file: {llm_queries_path}")
        queries.extend(_read_jsonl_gz(llm_queries_path))

    if not queries:
        raise ValueError("no training queries found to mine")

    by_repo: dict[str, list[dict]] = defaultdict(list)
    for q in queries:
        slug = q.get("repo_slug")
        if slug not in entry_by_slug:
            raise ValueError(
                f"query {q.get('query_id')!r} targets non-train or unknown repo {slug!r}"
            )
        by_repo[slug].append(q)

    mined_groups: list[dict] = []
    total_pairs = 0
    hits_before_inject = 0
    injected_count = 0
    search_errors = 0

    for r_idx, entry in enumerate(entries, start=1):
        repo_queries = by_repo.get(entry.slug, [])
        if not repo_queries:
            continue
        repo_dir = entry.local_dir(work_dir)
        assert_no_reranker_configured(repo_dir)
        by_file_syms = load_symbols_by_file(repo_dir)

        repo_groups = 0
        for q in repo_queries:
            expected = set(q.get("expected_files") or [])
            if not expected:
                continue
            try:
                rows = run_pre_rerank_search(codesage_bin, repo_dir, q["query"], limit)
            except Exception as exc:
                search_errors += 1
                print(f"  ! search error on {entry.slug} ({q.get('query_id')}): {exc}", file=sys.stderr)
                continue
            if not rows:
                continue

            candidates: list[dict] = []
            seen_keys: set[tuple[str, int, int]] = set()
            has_expected = False
            for rank, row in enumerate(rows, start=1):
                fp = str(row["file_path"])
                sl = int(row["start_line"])
                el = int(row["end_line"])
                key = (fp, sl, el)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                raw_content = str(row["content"])
                syms = overlapping_symbols(by_file_syms.get(fp, []), sl, el)
                header_content = format_rerank_header_text(fp, syms, raw_content)
                is_exp = fp in expected
                if is_exp:
                    has_expected = True
                candidates.append(
                    {
                        "rank": rank,
                        "file_path": fp,
                        "start_line": sl,
                        "end_line": el,
                        "language": str(row.get("language", entry.language)),
                        "pre_rerank_score": float(row.get("score", 0.0)),
                        "is_expected_file": is_exp,
                        "injected_positive": False,
                        "content": raw_content,
                        "header_content": header_content,
                    }
                )

            if has_expected:
                hits_before_inject += 1
            elif inject_missing_positives:
                for exp_path in sorted(expected):
                    for chunk in fetch_chunks_for_file(repo_dir, exp_path, limit=2):
                        key = (chunk["file_path"], chunk["start_line"], chunk["end_line"])
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        syms = overlapping_symbols(
                            by_file_syms.get(chunk["file_path"], []),
                            chunk["start_line"],
                            chunk["end_line"],
                        )
                        candidates.append(
                            {
                                "rank": len(candidates) + 1,
                                "file_path": chunk["file_path"],
                                "start_line": chunk["start_line"],
                                "end_line": chunk["end_line"],
                                "language": chunk["language"],
                                "pre_rerank_score": 0.0,
                                "is_expected_file": True,
                                "injected_positive": True,
                                "content": chunk["content"],
                                "header_content": format_rerank_header_text(
                                    chunk["file_path"], syms, chunk["content"]
                                ),
                            }
                        )
                        injected_count += 1
                        has_expected = True

            if len(candidates) < 2:
                continue

            mined_groups.append(
                {
                    "query_id": q["query_id"],
                    "repo_slug": entry.slug,
                    "language": entry.language,
                    "query": q["query"],
                    "query_type": q.get("query_type", "unknown"),
                    "expected_files": sorted(expected),
                    "expected_in_retrieved": any(
                        c["is_expected_file"] and not c["injected_positive"] for c in candidates
                    ),
                    "candidates": candidates,
                }
            )
            total_pairs += len(candidates)
            repo_groups += 1

        print(
            f"  [{r_idx:2d}/{len(entries)}] {entry.slug:28}: mined {repo_groups} query groups",
            file=sys.stderr,
        )

    ds_dir = work_dir / "datasets"
    out_path = ds_dir / "train_candidates.jsonl.gz"
    out_sha = _write_jsonl_gz(out_path, mined_groups)

    meta = {
        "stage": "mine-candidates",
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "groups": len(mined_groups),
        "total_pairs": total_pairs,
        "hits_in_top_k": hits_before_inject,
        "injected_positive_chunks": injected_count,
        "search_errors": search_errors,
        "limit": limit,
        "path": str(out_path),
        "sha256": out_sha,
    }
    atomic_write_text(ds_dir / "candidates_manifest.json", json.dumps(meta, indent=2) + "\n")
    print(
        f"\nMined {len(mined_groups)} groups ({total_pairs} pairs, "
        f"top-{limit} hit={hits_before_inject}/{len(mined_groups)}, errors={search_errors}) -> {out_path}",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=("export-sources", "mine-candidates"))
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--files-per-repo", type=int, default=150)
    ap.add_argument("--git-per-repo", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--codesage-bin", default=shutil.which("codesage") or "codesage")
    ap.add_argument("--git-queries", type=Path, default=None)
    ap.add_argument("--llm-queries", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--no-inject-positives", action="store_true")
    args = ap.parse_args(argv)

    train_entries = [e for e in load_manifest(args.manifest) if e.split == "train"]
    if args.stage == "export-sources":
        return stage_export_sources(
            train_entries,
            args.work_dir,
            files_per_repo=args.files_per_repo,
            git_per_repo=args.git_per_repo,
            seed=args.seed,
        )

    git_path = args.git_queries or (args.work_dir / "datasets" / "train_git_queries.jsonl.gz")
    return stage_mine_candidates(
        train_entries,
        args.work_dir,
        codesage_bin=args.codesage_bin,
        git_queries_path=git_path,
        llm_queries_path=args.llm_queries,
        limit=args.limit,
        inject_missing_positives=not args.no_inject_positives,
    )


if __name__ == "__main__":
    sys.exit(main())
