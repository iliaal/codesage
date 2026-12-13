#!/usr/bin/env python3
"""Build repo-disjoint Dev and sealed Holdout evaluation corpora.

Combines two distinct query sources per repository:
  1. Real git-commit bug/feature queries (`source: "git"`), cleaned and filtered
     against mechanical noise and path/filename leaks.
  2. Independent natural-language behavior queries (`source: "codex-llm"`)
     generated via `codex exec` with `bench/generate-llm-corpus.py`'s strict
     leak filter (no paths, stems, or declared symbols).

When `--split holdout` completes, writes `SEAL.json` recording SHA-256 digests
of every corpus YAML and pinned commit, plus `consumed: false`.

Usage:
    python3 bench/reranker_distill/build_eval_corpora.py --split dev
    python3 bench/reranker_distill/build_eval_corpora.py --split holdout
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import importlib.util
import json
import random
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reranker_distill.common import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_WORK_DIR,
    LANG_EXTENSIONS,
    LocalEvalEntry,
    RepoEntry,
    atomic_write_text,
    load_local_eval_manifest,
    load_manifest,
    sha256_file,
)
from reranker_distill.prepare_repos import clean_git_env  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent.parent


def _load_generate_llm_module():
    path = BENCH_DIR / "generate-llm-corpus.py"
    spec = importlib.util.spec_from_file_location("codesage_generate_llm_corpus", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GEN_LLM = _load_generate_llm_module()

CONVENTIONAL_PREFIX_RE = re.compile(
    r"^(?:(?:build|chore|ci|docs|feat|feature|fix|perf|refactor|revert|style|test)"
    r"(?:\([^)]*\))?!?:\s*|\[[^\]]+\]\s*)+",
    re.I,
)
PR_SUFFIX_RE = re.compile(r"\s*(?:\(#\d+\)|\[#\d+\]|fixes\s+#\d+|closes\s+#\d+)\s*$", re.I)
NOISE_COMMIT_RE = re.compile(
    r"\b(?:bump|release|changelog|typo|typos|lint|linter|format|formatting|prettier|"
    r"clippy|rustfmt|rubocop|eslint|ci|workflow|github actions|dependabot|renovate|"
    r"merge pull request|merge branch|revert|wip|todo|copyright|license|readme|"
    r"version|tag|prepare v?\d|update deps|dependencies|lockfile|submodule)\b",
    re.I,
)
SKIP_EVAL_PATH_RE = re.compile(
    r"(^|/)("
    r"tests?|__tests__|spec|specs|benches|benchmarks?|examples?|samples?|fixtures?|"
    r"testdata|test_data|docs?|doc|scripts?|tools?|vendor|third_party|node_modules|"
    r"target|build|dist|out|migrations?|generated|__pycache__"
    r")(/|$)",
    re.I,
)
SKIP_EVAL_NAME_RE = re.compile(
    r"(?:_test\.[^.]+|\.test\.[^.]+|\.spec\.[^.]+|Test\.java|Tests\.java|"
    r"Test\.php|test_[^/]+\.py|\.min\.js|\.d\.ts)$",
    re.I,
)


def is_eligible_eval_path(rel_path: str, language: str) -> bool:
    if not rel_path or rel_path.startswith("."):
        return False
    if SKIP_EVAL_PATH_RE.search(rel_path):
        return False
    if SKIP_EVAL_NAME_RE.search(rel_path):
        return False
    exts = LANG_EXTENSIONS.get(language, ())
    if exts and not rel_path.endswith(exts):
        return False
    return True


def indexed_semantic_files(repo_dir: Path) -> set[str]:
    """Return paths present in BOTH semantic_files AND actual chunk rows (excluding zero-chunk data tables)."""
    db_path = repo_dir / ".codesage" / "index.db"
    if not db_path.is_file():
        raise FileNotFoundError(f"missing index database at {db_path}")
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = [
            row[0]
            for row in con.execute(
                "SELECT chunk_table FROM semantic_models ORDER BY chunk_table"
            ).fetchall()
            if isinstance(row[0], str)
        ]
        if not tables:
            rows = con.execute("SELECT DISTINCT path FROM semantic_files").fetchall()
            return {row[0] for row in rows if isinstance(row[0], str)}
        eligible: set[str] = set()
        for table in tables:
            sem = {
                row[0]
                for row in con.execute(
                    "SELECT path FROM semantic_files WHERE chunk_table = ?", (table,)
                ).fetchall()
                if isinstance(row[0], str)
            }
            fts_table = '"' + (table + "_fts").replace('"', '""') + '"'
            chunked = {
                row[0]
                for row in con.execute(f"SELECT DISTINCT file_path FROM {fts_table}").fetchall()
                if isinstance(row[0], str)
            }
            eligible.update(sem & chunked)
        return eligible
    finally:
        con.close()


def clean_commit_subject(raw_subject: str) -> str:
    s = raw_subject.strip()
    s = CONVENTIONAL_PREFIX_RE.sub("", s).strip()
    while True:
        updated = PR_SUFFIX_RE.sub("", s).strip()
        if updated == s:
            break
        s = updated
    s = re.sub(r"\s+", " ", s).strip(" .:-`\"'")
    return s


def commit_query_rejection_reason(query: str, target_files: list[str]) -> str | None:
    if not query:
        return "empty after cleaning"
    if "\n" in query or "\r" in query:
        return "multiline"
    if "/" in query or "\\" in query:
        return "contains path separator"
    words = query.split()
    if len(words) < 4 or len(words) > 18:
        return f"word count {len(words)} outside 4..18"
    if NOISE_COMMIT_RE.search(query):
        return "mechanical or maintenance commit"
    if re.search(r"https?://", query, re.I):
        return "contains URL"

    q_lower = query.lower()
    for rel in target_files:
        p = Path(rel)
        for term in (rel.lower(), p.name.lower(), p.stem.lower()):
            if len(term) >= 3 and re.search(rf"(?<!\w){re.escape(term)}(?!\w)", q_lower):
                return f"leaks target file term {term!r}"
    return None


def extract_git_commit_cases(
    repo_dir: Path,
    language: str,
    indexed_files: set[str],
    *,
    max_cases: int,
    max_commits: int = 250,
    seed: int = 42,
) -> list[dict]:
    proc = subprocess.run(
        [
            "git",
            "log",
            "--no-merges",
            f"-n{max_commits}",
            "--format=COMMIT%x1f%H%x1f%s",
            "--name-status",
        ],
        cwd=repo_dir,
        env=clean_git_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git log failed in {repo_dir}: {proc.stderr.strip()}")

    commits: list[tuple[str, str, list[str]]] = []
    cur_sha: str | None = None
    cur_subject = ""
    cur_files: list[str] = []

    def flush() -> None:
        if cur_sha is not None:
            commits.append((cur_sha, cur_subject, list(cur_files)))

    for line in proc.stdout.splitlines():
        if line.startswith("COMMIT\x1f"):
            flush()
            parts = line.split("\x1f", 2)
            cur_sha = parts[1]
            cur_subject = parts[2] if len(parts) > 2 else ""
            cur_files = []
        elif line.strip() and cur_sha is not None:
            cols = line.split("\t")
            status = cols[0]
            if status.startswith(("A", "M")) and len(cols) >= 2:
                cur_files.append(cols[1])
            elif status.startswith("R") and len(cols) >= 3:
                cur_files.append(cols[2])
    flush()

    candidates: list[dict] = []
    seen_queries: set[str] = set()
    seen_file_sets: set[tuple[str, ...]] = set()
    for sha, raw_subject, changed in commits:
        eligible = sorted(
            {
                rel
                for rel in changed
                if is_eligible_eval_path(rel, language)
                and rel in indexed_files
                and (repo_dir / rel).is_file()
            }
        )
        # Only keep focused changes (1-3 non-test source files) so expected_files
        # represents a genuine localized target rather than a repo-wide sweep.
        if not (1 <= len(eligible) <= 3):
            continue
        cleaned = clean_commit_subject(raw_subject)
        if commit_query_rejection_reason(cleaned, eligible) is not None:
            continue
        norm_q = cleaned.lower()
        file_key = tuple(eligible)
        if norm_q in seen_queries or file_key in seen_file_sets:
            continue
        seen_queries.add(norm_q)
        seen_file_sets.add(file_key)
        candidates.append(
            {
                "id": f"git-{sha[:10]}",
                "query": cleaned,
                "expected_files": eligible,
                "source": f"git:{sha[:12]}",
            }
        )

    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:max_cases]


def _load_checkpoint(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        rel = rec.get("rel_path")
        if isinstance(rel, str):
            out[rel] = rec
    return out


def _append_checkpoint(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=True) + "\n")
        fh.flush()


def generate_codex_llm_cases(
    repo_dir: Path,
    language: str,
    indexed_files: set[str],
    exclude_files: set[str],
    checkpoint_path: Path,
    *,
    target_cases: int,
    seed: int = 42,
    workers: int = 4,
) -> list[dict]:
    if target_cases <= 0:
        return []

    raw_candidates = GEN_LLM.candidate_files(repo_dir)
    pool_files: list[Path] = []
    for p in raw_candidates:
        rel = p.relative_to(repo_dir).as_posix()
        if not is_eligible_eval_path(rel, language):
            continue
        if rel not in indexed_files:
            continue
        if rel in exclude_files:
            continue
        pool_files.append(p)

    # Fall back to allowing overlap with git files only if the repo has very few
    # distinct eligible files.
    if len(pool_files) < target_cases:
        for p in raw_candidates:
            rel = p.relative_to(repo_dir).as_posix()
            if (
                is_eligible_eval_path(rel, language)
                and rel in indexed_files
                and p not in pool_files
            ):
                pool_files.append(p)

    rng = random.Random(seed + 1009)
    rng.shuffle(pool_files)

    cached = _load_checkpoint(checkpoint_path)
    cases: list[dict] = []
    seen_queries: set[str] = set()

    def collect_cached() -> list[Path]:
        remaining: list[Path] = []
        for p in pool_files:
            rel = p.relative_to(repo_dir).as_posix()
            if rel in cached:
                q = cached[rel].get("query")
                if isinstance(q, str) and q and q.lower() not in seen_queries:
                    seen_queries.add(q.lower())
                    cases.append(
                        {
                            "id": f"codex-{len(cases) + 1:03d}-{p.stem}",
                            "query": q,
                            "expected_files": [rel],
                            "source": "codex-llm",
                        }
                    )
            else:
                remaining.append(p)
        return remaining

    remaining = collect_cached()
    if len(cases) >= target_cases or not remaining:
        return cases[:target_cases]

    idx = 0
    while len(cases) < target_cases and idx < len(remaining):
        needed = target_cases - len(cases)
        # Oversample slightly to absorb codex leak rejections without an extra wave.
        batch_size = min(len(remaining) - idx, max(workers, int(needed * 1.5) + 1))
        batch = remaining[idx : idx + batch_size]
        idx += batch_size

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(GEN_LLM.generate_query, p, repo_dir): p for p in batch}
            for fut in concurrent.futures.as_completed(futs):
                p = futs[fut]
                rel = p.relative_to(repo_dir).as_posix()
                try:
                    q = fut.result()
                except Exception as exc:
                    print(f"  ! codex error on {rel}: {exc}", file=sys.stderr)
                    q = None
                _append_checkpoint(checkpoint_path, {"rel_path": rel, "query": q})
                if isinstance(q, str) and q and q.lower() not in seen_queries:
                    seen_queries.add(q.lower())
                    cases.append(
                        {
                            "id": f"codex-{len(cases) + 1:03d}-{p.stem}",
                            "query": q,
                            "expected_files": [rel],
                            "source": "codex-llm",
                        }
                    )
                    if len(cases) >= target_cases:
                        break

    # Renumber IDs deterministically after parallel completion.
    cases.sort(key=lambda c: (c["expected_files"][0], c["query"]))
    final = cases[:target_cases]
    for i, c in enumerate(final, start=1):
        stem = Path(c["expected_files"][0]).stem
        c["id"] = f"codex-{i:03d}-{stem}"
    return final


def format_eval_yaml(project_root: Path, cases: list[dict]) -> str:
    lines = [f"project_root: {GEN_LLM.yaml_path(str(project_root))}", "cases:"]
    for case in cases:
        lines.append(f"  - id: {GEN_LLM.yaml_sq(case['id'])}")
        lines.append(f"    query: {GEN_LLM.yaml_sq(case['query'])}")
        lines.append(f"    source: {GEN_LLM.yaml_sq(case['source'])}")
        lines.append("    expected_files:")
        for rel in case["expected_files"]:
            lines.append(f"      - {GEN_LLM.yaml_path(rel)}")
    return "\n".join(lines) + "\n"


def build_repo_corpus(
    entry: RepoEntry | LocalEvalEntry,
    work_dir: Path,
    out_dir: Path,
    *,
    git_per_repo: int,
    llm_per_repo: int,
    seed: int,
    codex_workers: int,
) -> dict:
    repo_dir = entry.local_dir(work_dir)
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"missing repo checkout at {repo_dir}; run prepare_repos.py first")

    indexed = indexed_semantic_files(repo_dir)
    if not indexed:
        raise RuntimeError(f"{entry.slug}: no semantic_files indexed")

    repo_seed = seed + sum(ord(ch) for ch in entry.slug)
    git_cases = extract_git_commit_cases(
        repo_dir,
        entry.language,
        indexed,
        max_cases=git_per_repo,
        seed=repo_seed,
    )
    git_files = {f for c in git_cases for f in c["expected_files"]}

    # If a repo has fewer clean git commits than requested, top up with codex
    # queries so every repo cluster has strong sample size (n >= 10).
    effective_llm = llm_per_repo + max(0, git_per_repo - len(git_cases))
    ckpt = out_dir / ".checkpoints" / f"{entry.repo_id}.jsonl"
    llm_cases = generate_codex_llm_cases(
        repo_dir,
        entry.language,
        indexed,
        git_files,
        ckpt,
        target_cases=effective_llm,
        seed=repo_seed,
        workers=codex_workers,
    )

    all_cases = git_cases + llm_cases
    if len(all_cases) < 5:
        raise RuntimeError(
            f"{entry.slug}: only produced {len(all_cases)} cases (< 5 minimum cluster size)"
        )

    # Namespace case IDs by repo_id so concatenated multi-repo runs in
    # compare-runs.py never collide on case IDs.
    for case in all_cases:
        case["id"] = f"{entry.repo_id}__{case['id']}"

    yaml_path = out_dir / f"{entry.language}__{entry.name}.yaml"
    atomic_write_text(yaml_path, format_eval_yaml(repo_dir, all_cases))
    return {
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", required=True, choices=("dev", "holdout", "local"))
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--local-manifest", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--repo", action="append", default=[], help="filter to specific slug/name(s)")
    ap.add_argument("--git-per-repo", type=int, default=None)
    ap.add_argument("--llm-per-repo", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--codex-workers", type=int, default=4)
    ap.add_argument("--force-reseal", action="store_true")
    args = ap.parse_args(argv)

    git_n = args.git_per_repo if args.git_per_repo is not None else (10 if args.split in ("dev", "holdout") else 8)
    llm_n = args.llm_per_repo if args.llm_per_repo is not None else (10 if args.split in ("dev", "holdout") else 8)

    out_dir = args.work_dir / "corpora" / args.split
    seal_path = out_dir / "SEAL.json"
    if args.split == "holdout" and seal_path.is_file() and not args.force_reseal:
        sys.exit(
            f"refusing to overwrite sealed holdout at {seal_path}; pass --force-reseal only if intended"
        )

    if args.split == "local":
        local_manifest = args.local_manifest or (args.work_dir / "local-eval-manifest.yaml")
        all_entries: list[RepoEntry | LocalEvalEntry] = list(load_local_eval_manifest(local_manifest))
        manifest_src = local_manifest
    else:
        all_entries = [e for e in load_manifest(args.manifest) if e.split == args.split]
        manifest_src = args.manifest

    entries = [
        e
        for e in all_entries
        if not args.repo or e.slug in args.repo or e.name in args.repo
    ]
    if not entries:
        sys.exit("no repositories matched --split / --repo")

    records: list[dict] = []
    for i, entry in enumerate(entries, start=1):
        print(
            f"[{i:2d}/{len(entries)}] Building {args.split} corpus for {entry.slug} ({entry.language})...",
            file=sys.stderr,
        )
        rec = build_repo_corpus(
            entry,
            args.work_dir,
            out_dir,
            git_per_repo=git_n,
            llm_per_repo=llm_n,
            seed=args.seed,
            codex_workers=args.codex_workers,
        )
        records.append(rec)
        print(
            f"  -> {rec['case_count']} cases (git={rec['git_count']}, codex={rec['llm_count']})",
            file=sys.stderr,
        )

    summary = {
        "split": args.split,
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_path": str(manifest_src.resolve()),
        "manifest_sha256": sha256_file(manifest_src),
        "seed": args.seed,
        "total_repos": len(records),
        "total_cases": sum(r["case_count"] for r in records),
        "total_git_cases": sum(r["git_count"] for r in records),
        "total_llm_cases": sum(r["llm_count"] for r in records),
        "repositories": records,
    }
    if args.split == "holdout":
        summary["sealed"] = True
        summary["consumed"] = False
        summary["consumption_records"] = []
        atomic_write_text(seal_path, json.dumps(summary, indent=2) + "\n")
        print(
            f"\nSealed holdout written to {seal_path}: "
            f"{summary['total_cases']} cases across {summary['total_repos']} repos.",
            file=sys.stderr,
        )
    else:
        meta_path = out_dir / "MANIFEST.json"
        atomic_write_text(meta_path, json.dumps(summary, indent=2) + "\n")
        print(
            f"\nDev corpus written to {meta_path}: "
            f"{summary['total_cases']} cases across {summary['total_repos']} repos.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
