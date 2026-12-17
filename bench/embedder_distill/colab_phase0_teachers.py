#!/usr/bin/env python3
"""Colab A100 Phase 0 teacher ceiling evaluation on the strictly public Dev split.

Evaluates Apache-2.0 large code embedding teachers (`Qwen/Qwen3-Embedding-8B`
and `nomic-ai/nomic-embed-code`) on the 8 public Dev repos (7,917 chunks, 160
queries) using exact file-level retrieval metrics matching `phase0_bakeoff.py`.
"""

from __future__ import annotations

import gc
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

TEACHERS = [
    {
        "name": "qwen3-4b",
        "model_id": "Qwen/Qwen3-Embedding-4B",
        "pooling": "lasttoken",
        "query_prefix": (
            "Instruct: Given a code search query, retrieve relevant code chunks that answer the query\n"
            "Query: "
        ),
        "batch_size": 16,
        "use_headers": False,
    },
    {
        "name": "qwen3-8b",
        "model_id": "Qwen/Qwen3-Embedding-8B",
        "pooling": "lasttoken",
        "query_prefix": (
            "Instruct: Given a code search query, retrieve relevant code chunks that answer the query\n"
            "Query: "
        ),
        "batch_size": 16,
        "use_headers": False,
    },
    {
        "name": "qwen3-8b-hdr",
        "model_id": "Qwen/Qwen3-Embedding-8B",
        "pooling": "lasttoken",
        "query_prefix": (
            "Instruct: Given a code search query, retrieve relevant code chunks that answer the query\n"
            "Query: "
        ),
        "batch_size": 16,
        "use_headers": True,
    },
    {
        "name": "nomic-embed-code-7b",
        "model_id": "nomic-ai/nomic-embed-code",
        "pooling": "lasttoken",
        "query_prefix": "Represent this query for searching relevant code: ",
        "batch_size": 16,
        "use_headers": False,
    },
]


def last_token_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    return last_hidden[torch.arange(last_hidden.shape[0], device=last_hidden.device), seq_lens]


def encode_texts(model, tokenizer, texts: list[str], *, batch_size: int, max_length: int = 1024) -> np.ndarray:
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    chunks_out: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch = [texts[i] for i in idxs]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.cuda() for k, v in enc.items()}
            out = model(**enc)
            pooled = last_token_pool(out.last_hidden_state, enc["attention_mask"])
            pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
            chunks_out.append(pooled.cpu().numpy())
    stacked = np.concatenate(chunks_out, axis=0)
    restored = np.empty_like(stacked)
    for pos, orig_idx in enumerate(order):
        restored[orig_idx] = stacked[pos]
    return restored


def distinct_files(indices: np.ndarray, chunks: list[dict], defining_file: str | None = None) -> list[str]:
    seen = {defining_file} if defining_file else set()
    out: list[str] = []
    for idx in indices:
        fp = chunks[int(idx)]["file_path"]
        if fp not in seen:
            seen.add(fp)
            out.append(fp)
    return out


def eval_teacher(cfg: dict, bundle: list[dict], loaded_cache: dict) -> dict:
    mid = cfg["model_id"]
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    if total_vram_gb < 20.0 and "4b" not in cfg["name"]:
        print(f"[skip] {cfg['name']} requires >=20 GB VRAM (have {total_vram_gb:.1f} GB)", flush=True)
        return None
    if mid not in loaded_cache:
        loaded_cache.clear()
        gc.collect()
        torch.cuda.empty_cache()
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(mid)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModel.from_pretrained(mid, torch_dtype=dtype).cuda()
        model.eval()
        loaded_cache[mid] = (model, tok)
        print(f"[loaded] {mid} ({dtype}) in {time.perf_counter() - t0:.1f}s", file=sys.stderr, flush=True)
    model, tok = loaded_cache[mid]

    use_hdr = cfg["use_headers"]
    total_chunks = 0
    total_s = 0.0
    all_recs: list[dict] = []
    by_repo: dict[str, dict] = {}

    if total_vram_gb >= 38.0:
        bs = cfg["batch_size"]
    elif "4b" in cfg["name"]:
        bs = 8
    else:
        bs = 4
    for repo in bundle:
        chunks = repo["chunks"]
        cases = repo["cases"]
        doc_texts = [c["hdr"] if use_hdr else c["raw"] for c in chunks]
        q_texts = [cfg["query_prefix"] + c["query"] for c in cases]

        t0 = time.perf_counter()
        doc_embs = encode_texts(model, tok, doc_texts, batch_size=bs)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        total_chunks += len(doc_texts)
        total_s += dt
        print(f"  {cfg['name']} {repo['key']}: {len(doc_texts)} chunks in {dt:.1f}s", flush=True)

        q_embs = encode_texts(model, tok, q_texts, batch_size=bs)
        torch.cuda.empty_cache()
        sims = q_embs @ doc_embs.T

        repo_recs: list[dict] = []
        for qi, case in enumerate(cases):
            exp = set(case["expected_files"])
            def_file = case.get("defining_file")
            row = sims[qi]
            k_max = min(200, len(chunks))
            top_idx = np.argpartition(-row, k_max - 1)[:k_max]
            top_idx = top_idx[np.argsort(-row[top_idx])]

            files = distinct_files(top_idx, chunks, def_file)
            r5 = len(exp & set(files[:5])) / len(exp)
            r10 = len(exp & set(files[:10])) / len(exp)
            first = next((i for i, f in enumerate(files[:10], 1) if f in exp), None)
            rec = {
                "dense_r@5": r5,
                "dense_r@10": r10,
                "dense_mrr@10": 0.0 if first is None else 1.0 / first,
                "dense_miss@10": 1.0 if first is None else 0.0,
            }
            for win in (50, 100, 200):
                wf = set(distinct_files(top_idx[: min(win, len(top_idx))], chunks, def_file))
                rec[f"pool_r@{win}"] = len(exp & wf) / len(exp)
                rec[f"pool_miss@{win}"] = 0.0 if (exp & wf) else 1.0
            repo_recs.append(rec)
            all_recs.append(rec)

        by_repo[repo["key"]] = {
            k: round(sum(r[k] for r in repo_recs) / len(repo_recs), 4) for k in repo_recs[0]
        }

    overall = {k: round(sum(r[k] for r in all_recs) / len(all_recs), 4) for k in all_recs[0]}
    overall["n"] = len(all_recs)
    return {
        "model": cfg["name"],
        "model_id": mid,
        "use_headers": use_hdr,
        "total_chunks": total_chunks,
        "embed_s": round(total_s, 2),
        "chunks_per_sec": round(total_chunks / max(total_s, 1e-6), 1),
        "overall": overall,
        "by_repo": by_repo,
    }


def main() -> int:
    bundle_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    with gzip.open(bundle_path, "rt", encoding="utf-8") as fh:
        bundle = json.load(fh)
    print(f"Loaded {len(bundle)} public dev repos on {torch.cuda.get_device_name(0)}", flush=True)

    results = []
    cache: dict = {}
    for cfg in TEACHERS:
        res = eval_teacher(cfg, bundle, cache)
        if res is None:
            continue
        results.append(res)
        ov = res["overall"]
        print(
            f"[{res['model']:20s}] {res['chunks_per_sec']:6.1f} ch/s | "
            f"dense r@5={ov['dense_r@5']:.4f} r@10={ov['dense_r@10']:.4f} mrr={ov['dense_mrr@10']:.4f} | "
            f"pool r@50={ov['pool_r@50']:.4f} r@100={ov['pool_r@100']:.4f} r@200={ov['pool_r@200']:.4f}",
            flush=True,
        )
        out_path.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
