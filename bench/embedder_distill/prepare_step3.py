#!/usr/bin/env python3
"""Clone Step 3 repos, build CPU-only structural indexes, export Train data, and seal Holdout v2.

Keeps local GPU idle: all 16 new Train repos and 8 Holdout v2 repos are indexed
structurally via `codesage index --no-semantic`, and chunks are materialized in Python
via `chunker.py` (byte-identical to `crates/embed/src/chunk.rs` + `semantic.rs`).

Stages:
  - `clone-index`: clone/sync `--split` (`train`, `holdout_v2`, or `all_new`) and
                   run CPU-only `codesage index --no-semantic` when `index.db` is missing.
  - `export-train`: strictly `split == "train"` (32 repos). Exports:
                      * `<work_dir>/step3/train_sources.jsonl.gz` (for Colab query gen)
                      * `<work_dir>/step3/train_git_queries.jsonl.gz` (real git queries)
                      * `<work_dir>/step3/train_chunks.jsonl.gz` (chunk pool per repo)
                      * `<work_dir>/step3/export_manifest.json`
  - `build-holdout-v2`: builds 160 repo-disjoint cases (10 git + 10 codex per repo)
                        for the 8 `holdout_v2` repos and writes `SEAL_V2.json`.

Usage:
    python3 bench/embedder_distill/prepare_step3.py --stage clone-index --split all_new
    python3 bench/embedder_distill/prepare_step3.py --stage export-train
    python3 bench/embedder_distill/prepare_step3.py --stage build-holdout-v2
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gzip
import json
import random
import shutil
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from embedder_distill.chunker import augment_chunk_text, chunk_text  # noqa: E402
from embedder_distill.manifest import DEFAULT_MANIFEST_V3, load_manifest_v3  # noqa: E402
from reranker_distill.build_eval_corpora import (  # noqa: E402
    extract_git_commit_cases,
    format_eval_yaml,
    generate_codex_llm_cases,
    is_eligible_eval_path,
)
from reranker_distill.common import (  # noqa: E402
    DEFAULT_WORK_DIR,
    RepoEntry,
    atomic_write_text,
    format_rerank_header_text,
    sha256_file,
)
from reranker_distill.mine_training_data import assert_train_only, load_symbols_by_file  # noqa: E402
from reranker_distill.prepare_repos import clone_or_sync_repo, write_codesage_config  # noqa: E402

SHIPPED_RERANKER = "IA0x00/codesage-reranker-minilm-l6-header"
MAX_SOURCE_CHARS = 12_000
MIN_SOURCE_LINES = 25
MAX_SOURCE_LINES = 800
MAX_FILE_BYTES = 512_000


def _write_jsonl_gz(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")
    tmp.replace(path)
    return sha256_file(path)


def has_structural_index(repo_dir: Path) -> bool:
    db_path = repo_dir / ".codesage" / "index.db"
    if not db_path.is_file():
        return False
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            count = con.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            return int(count) > 0
        finally:
            con.close()
    except sqlite3.Error:
        return False


def index_structural_only(codesage_bin: str, repo_dir: Path, *, force: bool = False) -> dict:
    if not force and has_structural_index(repo_dir):
        return {"skipped": True}
    cmd = [codesage_bin, "index", "--no-semantic"]
    if force:
        cmd.append("--full")
    proc = subprocess.run(
        cmd,
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"codesage index --no-semantic failed in {repo_dir} (rc={proc.returncode}):\n"
            f"{proc.stderr.strip()[-800:]}"
        )
    if not has_structural_index(repo_dir):
        raise RuntimeError(f"structural index produced 0 files in {repo_dir}")
    con = sqlite3.connect(f"file:{repo_dir / '.codesage' / 'index.db'}?mode=ro", uri=True)
    try:
        n_files = int(con.execute("SELECT COUNT(*) FROM files").fetchone()[0])
    finally:
        con.close()
    return {"skipped": False, "files": n_files}


def load_indexed_files(repo_dir: Path) -> list[tuple[str, str]]:
    """Return sorted (path, language) rows from the structural `files` table."""
    db_path = repo_dir / ".codesage" / "index.db"
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT path, language FROM files WHERE path IS NOT NULL ORDER BY path"
        ).fetchall()
    finally:
        con.close()
    return [(str(p), str(lang or "")) for p, lang in rows]


def load_full_symbols_by_file(repo_dir: Path) -> dict[str, list[dict]]:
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

    by_file: dict[str, list[dict]] = defaultdict(list)
    for path, name, qname, kind, ls, le in rows:
        by_file[str(path)].append(
            {
                "name": str(name),
                "qualified_name": str(qname) if qname else "",
                "kind": str(kind),
                "line_start": int(ls),
                "line_end": int(le),
            }
        )
    return by_file


def chunkable_files_for_repo(repo_dir: Path) -> set[str]:
    """Return paths that exist on disk and yield >= 1 non-literal CodeSage chunk."""
    out: set[str] = set()
    for rel, _lang in load_indexed_files(repo_dir):
        full = repo_dir / rel
        if not full.is_file():
            continue
        try:
            if full.stat().st_size > MAX_FILE_BYTES:
                continue
            text = full.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if chunk_text(text):
            out.add(rel)
    return out


def extract_repo_chunks(
    entry: RepoEntry,
    repo_dir: Path,
    *,
    priority_files: set[str],
    max_chunks_per_repo: int,
    seed: int,
) -> list[dict]:
    """Materialize CodeSage-identical chunks for a train repo, prioritizing target + sibling files."""
    files_with_lang = load_indexed_files(repo_dir)
    syms_by_file = load_full_symbols_by_file(repo_dir)

    priority_dirs = {str(Path(rel).parent) for rel in priority_files}
    priority_stems = {Path(rel).stem.lower() for rel in priority_files if len(Path(rel).stem) >= 4}

    tier0: list[tuple[str, str]] = []  # Gold query/git target files (always kept)
    tier1: list[tuple[str, str]] = []  # Same-directory siblings & matching test stems (hard negs!)
    tier2: list[tuple[str, str]] = []  # Rest of the repo (global distractors)

    for rel, lang in files_with_lang:
        if rel in priority_files:
            tier0.append((rel, lang))
        elif str(Path(rel).parent) in priority_dirs or any(
            stem in Path(rel).stem.lower() for stem in priority_stems
        ):
            tier1.append((rel, lang))
        else:
            tier2.append((rel, lang))

    rng = random.Random(seed + sum(ord(ch) for ch in entry.slug))
    rng.shuffle(tier1)
    rng.shuffle(tier2)

    chunks_out: list[dict] = []
    chunk_id = 0

    def emit_file(rel: str, lang: str, force: bool) -> bool:
        nonlocal chunk_id
        if not force and len(chunks_out) >= max_chunks_per_repo:
            return False
        full = repo_dir / rel
        if not full.is_file():
            return True
        try:
            if full.stat().st_size > MAX_FILE_BYTES:
                return True
            text = full.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return True
        file_chunks = chunk_text(text)
        if not file_chunks:
            return True
        file_syms = syms_by_file.get(rel, [])
        eff_lang = lang or entry.language
        for ch in file_chunks:
            if not force and len(chunks_out) >= max_chunks_per_repo:
                return False
            content = augment_chunk_text(rel, eff_lang, ch, file_syms)
            ov_syms = [
                (
                    (s["qualified_name"] if s["qualified_name"] and s["qualified_name"] != s["name"] else s["name"]),
                    s["kind"],
                )
                for s in file_syms
                if s["line_start"] <= ch.end_line and s["line_end"] >= ch.start_line
            ]
            hdr = format_rerank_header_text(rel, ov_syms, content)
            chunks_out.append(
                {
                    "chunk_idx": chunk_id,
                    "repo_slug": entry.slug,
                    "repo_id": entry.repo_id,
                    "language": eff_lang,
                    "file_path": rel,
                    "start_line": ch.start_line,
                    "end_line": ch.end_line,
                    "content": content,
                    "header_content": hdr,
                }
            )
            chunk_id += 1
        return True

    for rel, lang in tier0:
        emit_file(rel, lang, force=True)
    for rel, lang in tier1:
        if not emit_file(rel, lang, force=False):
            break
    for rel, lang in tier2:
        if not emit_file(rel, lang, force=False):
            break

    return chunks_out


def stage_clone_index(args: argparse.Namespace) -> int:
    entries = load_manifest_v3(args.manifest)
    if args.split == "all_new":
        selected = [e for e in entries if e.split in ("train", "holdout_v2")]
    else:
        selected = [e for e in entries if e.split == args.split]
    if args.repo:
        selected = [e for e in selected if e.slug in args.repo or e.name in args.repo]
    if not selected:
        sys.exit("no repositories matched --split / --repo")

    print(f"Cloning/syncing {len(selected)} repos (split={args.split})...", file=sys.stderr)
    cloned: dict[str, Path] = {}
    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.clone_workers)) as pool:
        futs = {
            pool.submit(clone_or_sync_repo, e, args.work_dir, depth=args.depth): e
            for e in selected
        }
        for fut in concurrent.futures.as_completed(futs):
            e = futs[fut]
            try:
                p = fut.result()
                rr = None if e.split == "train" else SHIPPED_RERANKER
                write_codesage_config(e, p, device="gpu", reranker=rr)
                cloned[e.slug] = p
                print(f"  [clone ok] {e.split:10} {e.language:10} {e.slug}", file=sys.stderr)
            except Exception as exc:
                failures.append(f"clone {e.slug}: {exc}")
                print(f"  [clone FAIL] {e.slug}: {exc}", file=sys.stderr)

    if failures:
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print(f"\nBuilding CPU-only structural indexes (--no-semantic) for {len(selected)} repos...", file=sys.stderr)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.index_workers)) as pool:
        futs = {
            pool.submit(index_structural_only, args.codesage_bin, cloned[e.slug], force=args.reindex): e
            for e in selected
        }
        for fut in concurrent.futures.as_completed(futs):
            e = futs[fut]
            try:
                info = fut.result()
                tag = "cached" if info.get("skipped") else f"indexed ({info.get('files')} files)"
                print(f"  [struct ok] {e.split:10} {e.language:10} {e.slug}: {tag}", file=sys.stderr)
            except Exception as exc:
                failures.append(f"index {e.slug}: {exc}")
                print(f"  [struct FAIL] {e.slug}: {exc}", file=sys.stderr)

    if failures:
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    print(f"Prepared {len(selected)} repos structurally cleanly.", file=sys.stderr)
    return 0


def stage_export_train(args: argparse.Namespace) -> int:
    entries = [e for e in load_manifest_v3(args.manifest) if e.split == "train"]
    assert_train_only(entries)
    if args.repo:
        entries = [e for e in entries if e.slug in args.repo or e.name in args.repo]

    source_rows: list[dict] = []
    git_rows: list[dict] = []
    chunk_rows: list[dict] = []
    repo_stats: list[dict] = []

    for i, entry in enumerate(entries, start=1):
        repo_dir = entry.local_dir(args.work_dir)
        if not repo_dir.is_dir() or not has_structural_index(repo_dir):
            raise FileNotFoundError(f"missing structural index for {entry.slug} at {repo_dir}")

        files_with_lang = load_indexed_files(repo_dir)
        by_file_syms = load_symbols_by_file(repo_dir)

        eligible_paths: list[str] = []
        chunkable: set[str] = set()
        for rel, _lang in files_with_lang:
            full = repo_dir / rel
            if not full.is_file():
                continue
            try:
                if full.stat().st_size > MAX_FILE_BYTES:
                    continue
                text = full.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not chunk_text(text):
                continue
            chunkable.add(rel)
            if not is_eligible_eval_path(rel, entry.language):
                continue
            line_count = text.count("\n") + 1
            if MIN_SOURCE_LINES <= line_count <= MAX_SOURCE_LINES:
                eligible_paths.append(rel)

        rng = random.Random(args.seed + sum(ord(ch) for ch in entry.slug))
        rng.shuffle(eligible_paths)
        sampled = eligible_paths[: args.files_per_repo]

        for rel in sampled:
            text = (repo_dir / rel).read_text(encoding="utf-8", errors="ignore")
            if len(text) > MAX_SOURCE_CHARS:
                text = text[:MAX_SOURCE_CHARS] + "\n... (truncated)\n"
            syms = [f"{name} ({kind})" for name, kind, _, _ in by_file_syms.get(rel, [])[:30]]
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
            chunkable,
            max_cases=args.git_per_repo,
            max_commits=args.depth,
            seed=args.seed + i,
        )
        git_files: set[str] = set()
        for c in git_cases:
            git_files.update(c["expected_files"])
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

        priority_files = set(sampled) | git_files
        repo_chunks = extract_repo_chunks(
            entry,
            repo_dir,
            priority_files=priority_files,
            max_chunks_per_repo=args.max_chunks_per_repo,
            seed=args.seed,
        )
        chunk_rows.extend(repo_chunks)

        stat = {
            "slug": entry.slug,
            "language": entry.language,
            "indexed_files": len(files_with_lang),
            "chunkable_files": len(chunkable),
            "sampled_sources": len(sampled),
            "git_queries": len(git_cases),
            "exported_chunks": len(repo_chunks),
        }
        repo_stats.append(stat)
        print(
            f"  [{i:2d}/{len(entries)}] {entry.slug:28} ({entry.language:10}): "
            f"sources={len(sampled):3d} git={len(git_cases):3d} chunks={len(repo_chunks):5d} "
            f"(chunkable={len(chunkable):4d})",
            file=sys.stderr,
        )

    out_dir = args.work_dir / "step3"
    sources_path = out_dir / "train_sources.jsonl.gz"
    git_path = out_dir / "train_git_queries.jsonl.gz"
    chunks_path = out_dir / "train_chunks.jsonl.gz"

    sources_sha = _write_jsonl_gz(sources_path, source_rows)
    git_sha = _write_jsonl_gz(git_path, git_rows)
    chunks_sha = _write_jsonl_gz(chunks_path, chunk_rows)

    meta = {
        "stage": "export-train-step3",
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest": str(args.manifest.resolve()),
        "repos": len(entries),
        "sources_count": len(source_rows),
        "sources_sha256": sources_sha,
        "git_queries_count": len(git_rows),
        "git_queries_sha256": git_sha,
        "chunks_count": len(chunk_rows),
        "chunks_sha256": chunks_sha,
        "max_chunks_per_repo": args.max_chunks_per_repo,
        "repo_stats": repo_stats,
    }
    atomic_write_text(out_dir / "export_manifest.json", json.dumps(meta, indent=2) + "\n")
    print(
        f"\nExported {len(source_rows):,} sources, {len(git_rows):,} git queries, "
        f"{len(chunk_rows):,} chunks across {len(entries)} train repos -> {out_dir}",
        file=sys.stderr,
    )
    return 0


def stage_build_holdout_v2(args: argparse.Namespace) -> int:
    entries = [e for e in load_manifest_v3(args.manifest) if e.split == "holdout_v2"]
    out_dir = args.work_dir / "corpora" / "holdout_v2"
    seal_path = out_dir / "SEAL_V2.json"
    if seal_path.is_file() and not args.force_reseal:
        sys.exit(f"refusing to overwrite sealed holdout v2 at {seal_path}; pass --force-reseal only if intended")

    records: list[dict] = []
    for i, entry in enumerate(entries, start=1):
        repo_dir = entry.local_dir(args.work_dir)
        if not repo_dir.is_dir() or not has_structural_index(repo_dir):
            raise FileNotFoundError(f"missing structural index for {entry.slug} at {repo_dir}")

        print(f"[{i:2d}/{len(entries)}] Building holdout_v2 corpus for {entry.slug} ({entry.language})...", file=sys.stderr)
        indexed = chunkable_files_for_repo(repo_dir)
        if not indexed:
            raise RuntimeError(f"{entry.slug}: zero chunkable files")

        repo_seed = args.seed + sum(ord(ch) for ch in entry.slug)
        git_cases = extract_git_commit_cases(
            repo_dir,
            entry.language,
            indexed,
            max_cases=args.git_eval_per_repo,
            max_commits=args.depth,
            seed=repo_seed,
        )
        git_files = {f for c in git_cases for f in c["expected_files"]}
        effective_llm = args.llm_eval_per_repo + max(0, args.git_eval_per_repo - len(git_cases))
        ckpt = out_dir / ".checkpoints" / f"{entry.repo_id}.jsonl"
        llm_cases = generate_codex_llm_cases(
            repo_dir,
            entry.language,
            indexed,
            git_files,
            ckpt,
            target_cases=effective_llm,
            seed=repo_seed,
            workers=args.codex_workers,
        )
        all_cases = git_cases + llm_cases
        if len(all_cases) < 10:
            raise RuntimeError(f"{entry.slug}: only produced {len(all_cases)} cases (< 10)")

        for c in all_cases:
            c["id"] = f"{entry.repo_id}__{c['id']}"

        yaml_path = out_dir / f"{entry.language}__{entry.name}.yaml"
        atomic_write_text(yaml_path, format_eval_yaml(repo_dir, all_cases))
        rec = {
            "slug": entry.slug,
            "repo_id": entry.repo_id,
            "language": entry.language,
            "commit": entry.commit,
            "yaml_path": str(yaml_path),
            "yaml_sha256": sha256_file(yaml_path),
            "case_count": len(all_cases),
            "git_count": len(git_cases),
            "llm_count": len(llm_cases),
        }
        records.append(rec)
        print(
            f"  -> {rec['case_count']} cases (git={rec['git_count']}, codex={rec['llm_count']})",
            file=sys.stderr,
        )

    summary = {
        "split": "holdout_v2",
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_path": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "seed": args.seed,
        "total_repos": len(records),
        "total_cases": sum(r["case_count"] for r in records),
        "total_git_cases": sum(r["git_count"] for r in records),
        "total_llm_cases": sum(r["llm_count"] for r in records),
        "sealed": True,
        "consumed": False,
        "consumption_records": [],
        "repositories": records,
    }
    atomic_write_text(seal_path, json.dumps(summary, indent=2) + "\n")
    print(
        f"\nSealed holdout_v2 written to {seal_path}: "
        f"{summary['total_cases']} cases across {summary['total_repos']} repos.",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--stage",
        required=True,
        choices=("clone-index", "export-train", "build-holdout-v2"),
    )
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_V3)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--split", default="all_new", choices=("train", "holdout_v2", "all_new"))
    ap.add_argument("--repo", action="append", default=[])
    ap.add_argument(
        "--codesage-bin",
        default=shutil.which("codesage") or str(Path.home() / ".local" / "bin" / "codesage"),
    )
    ap.add_argument("--depth", type=int, default=250)
    ap.add_argument("--clone-workers", type=int, default=6)
    ap.add_argument("--index-workers", type=int, default=4)
    ap.add_argument("--reindex", action="store_true")
    ap.add_argument("--files-per-repo", type=int, default=350)
    ap.add_argument("--git-per-repo", type=int, default=120)
    ap.add_argument("--max-chunks-per-repo", type=int, default=12_000)
    ap.add_argument("--git-eval-per-repo", type=int, default=10)
    ap.add_argument("--llm-eval-per-repo", type=int, default=10)
    ap.add_argument("--codex-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--force-reseal", action="store_true")
    args = ap.parse_args(argv)

    if args.stage == "clone-index":
        return stage_clone_index(args)
    if args.stage == "export-train":
        return stage_export_train(args)
    return stage_build_holdout_v2(args)


if __name__ == "__main__":
    raise SystemExit(main())
