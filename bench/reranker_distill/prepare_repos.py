#!/usr/bin/env python3
"""Clone pinned repositories and build CodeSage indexes outside the git tree.

Usage:
    python3 bench/reranker_distill/prepare_repos.py --split dev
    python3 bench/reranker_distill/prepare_repos.py --split holdout
    python3 bench/reranker_distill/prepare_repos.py --split train
    python3 bench/reranker_distill/prepare_repos.py --split all --work-dir ~/ai/codesage-model-opt
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reranker_distill.common import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_WORK_DIR,
    VALID_SPLITS,
    RepoEntry,
    atomic_write_text,
    load_manifest,
)

DEFAULT_EMBED_MODEL = "jinaai/jina-embeddings-v2-base-code"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"


def clean_git_env() -> dict[str, str]:
    drop = {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_PREFIX",
    }
    return {k: v for k, v in os.environ.items() if k not in drop}


def run_git(args: list[str], *, cwd: Path | None = None, timeout: int = 300) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=clean_git_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def current_head(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    try:
        return run_git(["rev-parse", "HEAD"], cwd=repo_dir, timeout=30)
    except RuntimeError:
        return None


def clone_or_sync_repo(entry: RepoEntry, work_dir: Path, *, depth: int = 250) -> Path:
    dest = entry.local_dir(work_dir)
    if current_head(dest) == entry.commit:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not (dest / ".git").exists():
        shutil.rmtree(dest)

    if not dest.exists():
        run_git(["init", "-q", str(dest)], timeout=30)
        run_git(["remote", "add", "origin", entry.clone_url], cwd=dest, timeout=30)

    # Fetch the exact pinned commit with bounded commit history for git-commit
    # query extraction; fall back to shallow default fetch if a server refuses
    # fetching by raw SHA.
    try:
        run_git(
            ["fetch", "--depth", str(depth), "origin", entry.commit],
            cwd=dest,
            timeout=300,
        )
    except RuntimeError:
        run_git(["fetch", "--depth", str(depth), "origin"], cwd=dest, timeout=300)

    run_git(["checkout", "--detach", "--force", entry.commit], cwd=dest, timeout=120)
    head = current_head(dest)
    if head != entry.commit:
        raise RuntimeError(
            f"{entry.slug}: expected HEAD {entry.commit}, got {head}"
        )
    return dest


def write_codesage_config(
    entry: RepoEntry,
    repo_dir: Path,
    *,
    device: str = "gpu",
    embed_model: str = DEFAULT_EMBED_MODEL,
    reranker: str | None = DEFAULT_RERANKER,
) -> Path:
    cfg_path = repo_dir / ".codesage" / "config.toml"
    lines = [
        "[project]",
        f'name = "{entry.name}"',
        "",
        "[embedding]",
        f'model = "{embed_model}"',
        f'device = "{device}"',
    ]
    # Training repos mine pre-rerank candidates via the warm daemon, so keeping
    # reranker unset avoids paying reranker latency or contaminating candidate
    # order during mining.
    if reranker and entry.split != "train":
        lines.append(f'reranker = "{reranker}"')
    lines.extend(["", "[index]", "watch = false", ""])
    atomic_write_text(cfg_path, "\n".join(lines))
    return cfg_path


def parse_json_output(raw: str) -> dict:
    start = raw.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in output: {raw[:200]!r}")
    return json.loads(raw[start:])


def extract_semantic_counts(status: dict) -> tuple[int, bool]:
    """Return (indexed_files, is_fresh) from `codesage status --json`."""
    sem = status.get("semantic")
    if isinstance(sem, dict):
        indexed = sem.get("indexed_files")
        if indexed is None:
            indexed = sem.get("files", 0)
        stale = sem.get("stale_files", 0)
        missing = sem.get("missing_files", 0)
        state = sem.get("state")
        fresh = (
            isinstance(indexed, int)
            and indexed > 0
            and stale == 0
            and missing == 0
            and (state is None or state == "fresh")
        )
        return (int(indexed) if isinstance(indexed, int) else 0), fresh
    return 0, False


def is_index_fresh(codesage_bin: str, repo_dir: Path) -> bool:
    db_path = repo_dir / ".codesage" / "index.db"
    if not db_path.is_file():
        return False
    proc = subprocess.run(
        [codesage_bin, "status", "--json"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        return False
    try:
        status = parse_json_output(proc.stdout)
    except (ValueError, json.JSONDecodeError):
        return False
    _, fresh = extract_semantic_counts(status)
    return fresh


def index_repo(
    codesage_bin: str,
    repo_dir: Path,
    *,
    force: bool = False,
    timeout: int = 1800,
) -> dict:
    if not force and is_index_fresh(codesage_bin, repo_dir):
        return {"skipped": True}

    cmd = [codesage_bin, "index"]
    if force:
        cmd.append("--full")
    proc = subprocess.run(
        cmd,
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"codesage index failed in {repo_dir} (rc={proc.returncode}):\n"
            f"{proc.stderr.strip()[-1000:]}"
        )

    status_proc = subprocess.run(
        [codesage_bin, "status", "--json"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if status_proc.returncode != 0:
        raise RuntimeError(
            f"codesage status failed in {repo_dir}: {status_proc.stderr.strip()}"
        )
    status = parse_json_output(status_proc.stdout)
    sem_files, _ = extract_semantic_counts(status)
    if sem_files <= 0:
        raise RuntimeError(
            f"indexing produced zero semantic files in {repo_dir}: {status}"
        )
    return {"skipped": False, "semantic_files": sem_files}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--split",
        required=True,
        choices=(*VALID_SPLITS, "all"),
        help="manifest split to clone and index",
    )
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--repo", action="append", default=[], help="filter to specific slug(s)")
    ap.add_argument("--device", default="gpu", choices=("gpu", "cpu", "coreml"))
    ap.add_argument("--codesage-bin", default=shutil.which("codesage") or "codesage")
    ap.add_argument("--depth", type=int, default=250)
    ap.add_argument("--clone-workers", type=int, default=4)
    ap.add_argument("--clone-only", action="store_true")
    ap.add_argument("--reindex", action="store_true")
    args = ap.parse_args(argv)

    entries = load_manifest(args.manifest)
    selected = [
        e
        for e in entries
        if (args.split == "all" or e.split == args.split)
        and (not args.repo or e.slug in args.repo)
    ]
    if not selected:
        sys.exit("no repositories matched --split / --repo")

    print(
        f"Preparing {len(selected)} repos (split={args.split}) under {args.work_dir}",
        file=sys.stderr,
    )

    cloned: dict[str, Path] = {}
    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.clone_workers)) as pool:
        futs = {
            pool.submit(clone_or_sync_repo, entry, args.work_dir, depth=args.depth): entry
            for entry in selected
        }
        for fut in concurrent.futures.as_completed(futs):
            entry = futs[fut]
            try:
                path = fut.result()
                write_codesage_config(entry, path, device=args.device)
                cloned[entry.slug] = path
                print(f"  [clone ok] {entry.split:7} {entry.language:10} {entry.slug}", file=sys.stderr)
            except Exception as exc:
                failures.append(f"clone {entry.slug}: {exc}")
                print(f"  [clone FAIL] {entry.slug}: {exc}", file=sys.stderr)

    if failures:
        print(f"\n{len(failures)} clone failure(s):", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    if args.clone_only:
        print("Clone-only complete.", file=sys.stderr)
        return 0

    for i, entry in enumerate(selected, start=1):
        repo_dir = cloned[entry.slug]
        try:
            info = index_repo(args.codesage_bin, repo_dir, force=args.reindex)
            tag = "cached" if info.get("skipped") else f"indexed ({info.get('semantic_files')} files)"
            print(
                f"  [{i:2d}/{len(selected)}] [index ok] {entry.split:7} {entry.language:10} "
                f"{entry.slug}: {tag}",
                file=sys.stderr,
            )
        except Exception as exc:
            failures.append(f"index {entry.slug}: {exc}")
            print(f"  [{i:2d}/{len(selected)}] [index FAIL] {entry.slug}: {exc}", file=sys.stderr)

    if failures:
        print(f"\n{len(failures)} index failure(s):", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print(f"Prepared {len(selected)} repos cleanly.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
