#!/usr/bin/env python3
"""Run multi-repo Dev or one-time sealed Holdout evaluations and gated comparisons.

Wraps `bench/codesage-bench-runner` and `bench/compare-runs.py --cluster-key repo --gate`
across every repository in a split while enforcing `SEAL.json` integrity on `holdout`.

Usage:
    python3 bench/reranker_distill/eval_suite.py --split dev --arm baseline
    python3 bench/reranker_distill/eval_suite.py --split dev --arm headers \
        --compare-baseline ~/ai/codesage-model-opt/eval-runs/dev/baseline
    python3 bench/reranker_distill/eval_suite.py --split dev --arm candidate \
        --reranker-model IA0x00/codesage-reranker-minilm-l6-staging \
        --reranker-artifact /path/to/tokenizer.json \
        --reranker-artifact /path/to/onnx/model_cuda_fp16.onnx \
        --compare-baseline ~/ai/codesage-model-opt/eval-runs/dev/baseline
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reranker_distill.common import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_WORK_DIR,
    atomic_write_text,
    load_local_eval_manifest,
    load_manifest,
    sha256_file,
)
from reranker_distill.prepare_repos import DEFAULT_RERANKER  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent.parent
BENCH_RUNNER = BENCH_DIR / "codesage-bench-runner"
COMPARE_RUNS = BENCH_DIR / "compare-runs.py"


def verify_holdout_seal(corpora_dir: Path, *, allow_reconsume: bool = False) -> dict:
    seal_path = corpora_dir / "SEAL.json"
    if not seal_path.is_file():
        raise FileNotFoundError(
            f"missing holdout seal at {seal_path}; build the holdout with build_eval_corpora.py first"
        )
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if not seal.get("sealed"):
        raise ValueError(f"holdout seal at {seal_path} is not marked sealed")
    if seal.get("consumed") and not allow_reconsume:
        raise RuntimeError(
            f"sealed holdout at {seal_path} was already consumed; "
            "pass --allow-reconsume only for post-hoc audit, never for model selection"
        )
    for rec in seal.get("repositories", []):
        yp = Path(rec["yaml_path"])
        if not yp.is_file():
            raise FileNotFoundError(f"missing sealed holdout YAML: {yp}")
        got = sha256_file(yp)
        if got != rec["yaml_sha256"]:
            raise ValueError(
                f"sealed holdout YAML modified: {yp} (expected {rec['yaml_sha256']}, got {got})"
            )
    return seal


def record_holdout_consumption(corpora_dir: Path, arm: str, run_dir: Path) -> None:
    seal_path = corpora_dir / "SEAL.json"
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


def summarize_results(json_files: list[Path]) -> dict:
    by_lang: dict[str, list[dict]] = defaultdict(list)
    all_records: list[dict] = []
    for jf in json_files:
        lang = jf.stem.split("__", 1)[0]
        data = json.loads(jf.read_text(encoding="utf-8"))
        for rec in data.get("records", []):
            by_lang[lang].append(rec)
            all_records.append(rec)

    def metrics(recs: list[dict]) -> dict:
        n = len(recs)
        if n == 0:
            return {"n": 0, "recall@10": 0.0, "mrr": 0.0, "miss_rate": 0.0}
        r10_sum = 0.0
        mrr_sum = 0.0
        misses = 0
        for r in recs:
            exp = set(r["expected_files"])
            hits = r["hits"][:10]
            r10_sum += len(exp.intersection(hits)) / len(exp)
            rank = r.get("first_hit_rank")
            if rank is None:
                misses += 1
            else:
                mrr_sum += 1.0 / rank
        return {
            "n": n,
            "recall@10": round(r10_sum / n, 4),
            "mrr": round(mrr_sum / n, 4),
            "miss_rate": round(misses / n, 4),
        }

    return {
        "overall": metrics(all_records),
        "by_language": {lang: metrics(recs) for lang, recs in sorted(by_lang.items())},
    }


def run_speed_bench(onnx_path: Path, tokenizer_path: Path, *, batches: int = 20, docs: int = 50) -> dict:
    """Measure warm GPU reranker inference latency on synthetic code-like pairs."""
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.enable_truncation(max_length=512)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    sess = ort.InferenceSession(
        str(onnx_path),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    active_ep = sess.get_providers()[0]
    input_names = {inp.name for inp in sess.get_inputs()}

    query = "retry http connection pool timeout when upstream closes socket"
    doc = "def send_request(pool, url, timeout=30):\n    " + ("conn = pool.acquire(url)\n    " * 20)
    enc = tok.encode_batch([(query, doc)] * docs)
    ids = np.array([e.ids for e in enc], dtype=np.int64)
    mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
    feeds = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in input_names:
        feeds["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)

    # Warmup
    for _ in range(3):
        sess.run(None, feeds)

    latencies_ms: list[float] = []
    for _ in range(batches):
        t0 = time.perf_counter()
        sess.run(None, feeds)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    latencies_ms.sort()
    return {
        "onnx": str(onnx_path),
        "provider": active_ep,
        "docs_per_query": docs,
        "batches": batches,
        "median_ms": round(latencies_ms[len(latencies_ms) // 2], 3),
        "p95_ms": round(latencies_ms[int(len(latencies_ms) * 0.95)], 3),
    }


def replace_reranker_in_config(config_text: str, reranker_model: str) -> str:
    """Replace or insert `reranker = ...` under `[embedding]` without disturbing other keys."""
    import re

    if re.search(r"^\s*reranker\s*=", config_text, re.M):
        return re.sub(
            r'^(\s*reranker\s*=\s*).*$',
            rf'\1"{reranker_model}"',
            config_text,
            count=1,
            flags=re.M,
        )
    return re.sub(
        r"^(\[embedding\][^\n]*\n)",
        rf'\1reranker = "{reranker_model}"\n',
        config_text,
        count=1,
        flags=re.M,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("dev", "holdout", "local"), default="dev")
    ap.add_argument("--arm", default="baseline", help="label for this evaluation arm")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--local-manifest", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--codesage-bin", default=shutil.which("codesage") or "codesage")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    ap.add_argument("--reranker-artifact", action="append", default=[])
    ap.add_argument("--headers", action="store_true", help="set CODESAGE_RERANK_HEADERS=1")
    ap.add_argument("--fused", action="store_true", help="set CODESAGE_FUSED_RERANK=1")
    ap.add_argument("--allow-any-model", action="store_true", help="set CODESAGE_ALLOW_ANY_MODEL=1")
    ap.add_argument("--compare-baseline", type=Path, default=None)
    ap.add_argument("--allow-reconsume", action="store_true")
    ap.add_argument("--force", action="store_true", help="rerun repos even if JSON already exists")
    ap.add_argument("--speed-bench-onnx", type=Path, default=None)
    ap.add_argument("--speed-bench-tokenizer", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.speed_bench_onnx is not None:
        if args.speed_bench_tokenizer is None:
            sys.exit("--speed-bench-onnx requires --speed-bench-tokenizer")
        stats = run_speed_bench(args.speed_bench_onnx, args.speed_bench_tokenizer)
        print(json.dumps(stats, indent=2))
        return 0

    corpora_dir = args.work_dir / "corpora" / args.split
    if args.split == "holdout":
        verify_holdout_seal(corpora_dir, allow_reconsume=args.allow_reconsume)

    if args.split == "local":
        local_manifest = args.local_manifest or (args.work_dir / "local-eval-manifest.yaml")
        entries = load_local_eval_manifest(local_manifest)
    else:
        entries = [e for e in load_manifest(args.manifest) if e.split == args.split]
    run_dir = args.work_dir / "eval-runs" / args.split / args.arm
    run_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["CODESAGE_RERANK_HEADERS"] = "1" if args.headers else "0"
    env["CODESAGE_FUSED_RERANK"] = "1" if args.fused else "0"
    tmp_xdg_dir: tempfile.TemporaryDirectory | None = None
    if args.allow_any_model:
        env["CODESAGE_ALLOW_ANY_MODEL"] = "1"
        tmp_xdg_dir = tempfile.TemporaryDirectory(prefix="codesage-eval-xdg-")
        allow_file = Path(tmp_xdg_dir.name) / "codesage" / "allowed-models"
        allow_lines = [str(e.local_dir(args.work_dir).resolve()) for e in entries]
        atomic_write_text(allow_file, "\n".join(allow_lines) + "\n")
        env["XDG_CONFIG_HOME"] = tmp_xdg_dir.name

    out_files: list[Path] = []
    try:
        for i, entry in enumerate(entries, start=1):
            yaml_path = corpora_dir / f"{entry.language}__{entry.name}.yaml"
            if not yaml_path.is_file():
                sys.exit(f"missing corpus YAML: {yaml_path}")
            out_json = run_dir / f"{entry.language}__{entry.name}.json"
            out_files.append(out_json)

            if out_json.is_file() and not args.force:
                existing = json.loads(out_json.read_text(encoding="utf-8"))
                if existing.get("complete") is True and existing.get("meta", {}).get("search_failures") == 0:
                    print(
                        f"  [{i:2d}/{len(entries)}] [cached] {entry.slug}",
                        file=sys.stderr,
                    )
                    continue

            repo_dir = entry.local_dir(args.work_dir)
            cfg_path = repo_dir / ".codesage" / "config.toml"
            original_cfg = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else None
            swapped_cfg = args.reranker_model != DEFAULT_RERANKER and original_cfg is not None
            if swapped_cfg:
                atomic_write_text(cfg_path, replace_reranker_in_config(original_cfg, args.reranker_model))
            try:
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
                if args.reranker_artifact:
                    for art in args.reranker_artifact:
                        cmd.extend(["--reranker-artifact", art])
                else:
                    cmd.append("--auto-reranker-artifacts")

                print(
                    f"  [{i:2d}/{len(entries)}] [run] {entry.slug} ({entry.language}) arm={args.arm}",
                    file=sys.stderr,
                )
                proc = subprocess.run(cmd, env=env, text=True)
                if proc.returncode != 0:
                    sys.exit(f"bench runner failed for {entry.slug} (rc={proc.returncode})")
            finally:
                if swapped_cfg and original_cfg is not None:
                    atomic_write_text(cfg_path, original_cfg)
    finally:
        if tmp_xdg_dir is not None:
            tmp_xdg_dir.cleanup()

    summary = summarize_results(out_files)
    atomic_write_text(run_dir / "SUMMARY.json", json.dumps(summary, indent=2) + "\n")
    print(f"\nArm '{args.arm}' ({args.split}) summary:")
    print(json.dumps(summary, indent=2))

    if args.split == "holdout":
        record_holdout_consumption(corpora_dir, args.arm, run_dir)

    if args.compare_baseline is not None:
        base_files = sorted(
            p for p in args.compare_baseline.glob("*.json") if p.name != "SUMMARY.json"
        )
        cand_files = sorted(
            p for p in run_dir.glob("*.json") if p.name != "SUMMARY.json"
        )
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
    sys.exit(main())
