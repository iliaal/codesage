#!/usr/bin/env python3
"""End-to-end Step 3 embedder evaluation across Dev, Local, and Sealed Holdout v2.

Indexes each repository into its model-specific sqlite-vec table using the target
`codesage` binary (recording wall-clock indexing throughput), executes
`bench/codesage-bench-runner` paired with CodeSage's shipped reranker
(`IA0x00/codesage-reranker-minilm-l6-header`), restores `.codesage/config.toml`
byte-for-byte in `finally`, and enforces `SEAL_V2.json` on `holdout_v2`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from embedder_distill.manifest import DEFAULT_MANIFEST_V3, load_manifest_v3  # noqa: E402
from reranker_distill.common import (  # noqa: E402
    DEFAULT_WORK_DIR,
    atomic_write_text,
    load_local_eval_manifest,
    sha256_file,
)
from reranker_distill.eval_suite import (  # noqa: E402
    BENCH_RUNNER,
    COMPARE_RUNS,
    replace_reranker_in_config,
    summarize_results,
)

SHIPPED_RERANKER = "IA0x00/codesage-reranker-minilm-l6-header"
BASELINE_EMBEDDER = "jinaai/jina-embeddings-v2-base-code"


def remove_reranker_in_config(config_text: str) -> str:
    """Remove `reranker = ...` line from `[embedding]`."""
    return re.sub(r"^\s*reranker\s*=[^\n]*\n?", "", config_text, flags=re.M)


def replace_embed_model_in_config(config_text: str, embed_model: str) -> str:
    """Replace `model = ...` inside `[embedding]` without modifying other sections."""
    lines = config_text.splitlines(keepends=True)
    in_embed = False
    replaced = False
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            in_embed = stripped == "[embedding]"
        elif in_embed and not replaced and re.match(r"^\s*model\s*=", line):
            line = re.sub(r'^(\s*model\s*=\s*).*$', rf'\1"{embed_model}"', line)
            replaced = True
        out.append(line)
    if not replaced:
        raise ValueError("could not find `model = ...` under `[embedding]`")
    return "".join(out)


def verify_holdout_v2_seal(corpora_dir: Path, *, allow_reconsume: bool = False) -> dict:
    seal_path = corpora_dir / "SEAL_V2.json"
    if not seal_path.is_file():
        raise FileNotFoundError(f"missing holdout_v2 seal at {seal_path}")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if not seal.get("sealed"):
        raise ValueError(f"holdout_v2 seal at {seal_path} is not marked sealed")
    if seal.get("consumed") and not allow_reconsume:
        raise RuntimeError(
            f"sealed holdout_v2 at {seal_path} was already consumed; "
            "pass --allow-reconsume only for post-hoc audit, never for model selection"
        )
    for rec in seal.get("repositories", []):
        yp = Path(rec["yaml_path"])
        if not yp.is_file():
            raise FileNotFoundError(f"missing sealed holdout_v2 YAML: {yp}")
        got = sha256_file(yp)
        if got != rec["yaml_sha256"]:
            raise ValueError(f"sealed holdout_v2 YAML modified: {yp}")
    return seal


def record_holdout_v2_consumption(corpora_dir: Path, arm: str, run_dir: Path) -> None:
    seal_path = corpora_dir / "SEAL_V2.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    seal.setdefault("consumption_records", []).append(
        {
            "arm": arm,
            "run_dir": str(run_dir),
            "recorded_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )
    if arm != "baseline":
        seal["consumed"] = True
    atomic_write_text(seal_path, json.dumps(seal, indent=2) + "\n")


def count_model_chunks(repo_dir: Path, model_name: str) -> int:
    db_path = repo_dir / ".codesage" / "index.db"
    if not db_path.is_file():
        return 0
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT chunk_table FROM semantic_models WHERE model = ?", (model_name,)
        ).fetchall()
        if not rows:
            return 0
        fts = '"' + (rows[0][0] + "_fts").replace('"', '""') + '"'
        return int(con.execute(f"SELECT COUNT(*) FROM {fts}").fetchone()[0])
    except sqlite3.Error:
        return 0
    finally:
        con.close()


def drop_model_tables(repo_dir: Path, codesage_bin: str) -> None:
    """Drop non-active sqlite-vec model tables using `codesage cleanup` (loads vec0)."""
    subprocess.run(
        [codesage_bin, "cleanup"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("dev", "local", "holdout_v2"), required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--embed-model", default=BASELINE_EMBEDDER)
    ap.add_argument("--reranker-model", default=SHIPPED_RERANKER)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_V3)
    ap.add_argument("--local-manifest", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument(
        "--codesage-bin",
        default=shutil.which("codesage") or str(Path.home() / ".local" / "bin" / "codesage"),
    )
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--force-reindex", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cleanup-staging-tables", action="store_true")
    ap.add_argument("--compare-baseline", type=Path, default=None)
    ap.add_argument("--allow-reconsume", action="store_true")
    args = ap.parse_args(argv)

    corpora_dir = args.work_dir / "corpora" / args.split
    if args.split == "holdout_v2":
        verify_holdout_v2_seal(corpora_dir, allow_reconsume=args.allow_reconsume)

    if args.split == "local":
        local_manifest = args.local_manifest or (args.work_dir / "local-eval-manifest.yaml")
        entries = load_local_eval_manifest(local_manifest)
    else:
        entries = [e for e in load_manifest_v3(args.manifest) if e.split == args.split]

    run_dir = args.work_dir / "eval-runs-step3" / args.split / args.arm
    run_dir.mkdir(parents=True, exist_ok=True)

    # Stop any running codesage daemon so it picks up the exact eval binary & updated config cleanly.
    subprocess.run([args.codesage_bin, "daemon", "stop"], capture_output=True, text=True)

    out_files: list[Path] = []
    index_timings: list[dict] = []

    for i, entry in enumerate(entries, start=1):
        yaml_path = corpora_dir / f"{entry.language}__{entry.name}.yaml"
        if not yaml_path.is_file():
            sys.exit(f"missing corpus YAML: {yaml_path}")
        out_json = run_dir / f"{entry.language}__{entry.name}.json"
        out_files.append(out_json)

        if out_json.is_file() and not args.force:
            existing = json.loads(out_json.read_text(encoding="utf-8"))
            if existing.get("complete") is True and existing.get("meta", {}).get("search_failures") == 0:
                print(f"  [{i:2d}/{len(entries)}] [cached] {entry.slug}", file=sys.stderr)
                continue

        repo_dir = entry.local_dir(args.work_dir)
        cfg_path = repo_dir / ".codesage" / "config.toml"
        original_cfg = cfg_path.read_text(encoding="utf-8")
        new_cfg = replace_embed_model_in_config(original_cfg, args.embed_model)
        if args.reranker_model.lower() in ("none", "off", ""):
            new_cfg = remove_reranker_in_config(new_cfg)
        else:
            new_cfg = replace_reranker_in_config(new_cfg, args.reranker_model)

        try:
            if new_cfg != original_cfg:
                atomic_write_text(cfg_path, new_cfg)

            t0 = time.perf_counter()
            idx_cmd = [args.codesage_bin, "index"]
            if args.force_reindex:
                idx_cmd.append("--full")
            idx_proc = subprocess.run(idx_cmd, cwd=repo_dir, capture_output=True, text=True, timeout=3600)
            if idx_proc.returncode != 0:
                sys.exit(f"codesage index failed for {entry.slug}:\n{idx_proc.stderr[-1000:]}")
            idx_s = round(time.perf_counter() - t0, 2)
            n_chunks = count_model_chunks(repo_dir, args.embed_model)
            index_timings.append(
                {
                    "slug": entry.slug,
                    "index_s": idx_s,
                    "chunks": n_chunks,
                    "chunks_per_sec": round(n_chunks / max(idx_s, 1e-6), 1),
                }
            )
            print(
                f"  [{i:2d}/{len(entries)}] [indexed] {entry.slug:28} {n_chunks:6d} chunks in {idx_s:6.1f}s "
                f"({n_chunks/max(idx_s,1e-6):6.1f} ch/s)",
                file=sys.stderr,
            )

            cmd = [
                sys.executable,
                str(BENCH_RUNNER),
                str(yaml_path),
                "--limit",
                str(args.limit),
                "--codesage-bin",
                args.codesage_bin,
                "--results-json",
                str(out_json),
            ]
            if args.reranker_model.lower() not in ("none", "off", ""):
                cmd.append("--auto-reranker-artifacts")
            proc = subprocess.run(cmd, env=dict(os.environ), text=True)
            if proc.returncode != 0:
                sys.exit(f"bench runner failed for {entry.slug} (rc={proc.returncode})")
        finally:
            atomic_write_text(cfg_path, original_cfg)
            if args.cleanup_staging_tables and args.embed_model != BASELINE_EMBEDDER:
                subprocess.run([args.codesage_bin, "daemon", "stop"], capture_output=True, text=True)
                drop_model_tables(repo_dir, args.codesage_bin)

    summary = summarize_results(out_files)
    summary["embed_model"] = args.embed_model
    summary["reranker_model"] = args.reranker_model
    summary["index_timings"] = index_timings
    atomic_write_text(run_dir / "SUMMARY.json", json.dumps(summary, indent=2) + "\n")
    print(f"\nArm '{args.arm}' ({args.split}) summary:")
    print(json.dumps(summary, indent=2))

    if args.split == "holdout_v2":
        record_holdout_v2_consumption(corpora_dir, args.arm, run_dir)

    if args.compare_baseline is not None:
        base_files = sorted(p for p in args.compare_baseline.glob("*.json") if p.name != "SUMMARY.json")
        cand_files = sorted(p for p in run_dir.glob("*.json") if p.name != "SUMMARY.json")
        cmp_cmd = [
            sys.executable,
            str(COMPARE_RUNS),
            "--baseline",
            *[str(p) for p in base_files],
            "--candidate",
            *[str(p) for p in cand_files],
            "--cluster-key",
            "repo",
            "--gate",
            "--allow-mismatch",
        ]
        print("\nRunning gated paired comparison (compare-runs.py):", file=sys.stderr)
        cmp_proc = subprocess.run(cmp_cmd)
        return cmp_proc.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
