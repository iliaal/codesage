#!/usr/bin/env python3
"""Phase 0 zero-shot embedder bakeoff on Dev, Local, or exported public chunks.

Measures per-model encoding throughput, peak GPU memory, pure dense retrieval
(`recall@10`, chunk-window `recall@50`/`@100`/`@200`, `MRR@10`), and reranked
retrieval using the shipped `IA0x00/codesage-reranker-minilm-l6-header` CUDA
FP16 graph at both 50-chunk (current 5x overfetch) and 100-chunk (10x overfetch)
candidate windows.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sqlite3
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reranker_distill.common import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_WORK_DIR,
    atomic_write_text,
    format_rerank_header_text,
    load_local_eval_manifest,
    load_manifest,
)

JINA_MODEL_NAME = "jinaai/jina-embeddings-v2-base-code"
JINA_PIN_REPO = "IA0x00/jina-embeddings-v2-base-code-codesage"
JINA_PIN_REV = "211266c1a2fdf1191f617611af2cbef9b7a96944"

SHIPPED_RERANKER_REPO = "IA0x00/codesage-reranker-minilm-l6-header"
SHIPPED_RERANKER_REV = "082d5bf9f19f85d182433d94b8cd469a40a12dfb"

QWEN3_QUERY_INSTRUCT = (
    "Instruct: Given a code search query, retrieve relevant code chunks that answer the query\n"
    "Query: "
)


@dataclass
class ChunkRow:
    file_path: str
    start_line: int
    end_line: int
    raw_content: str
    header_content: str


def load_repo_chunks(repo_dir: Path) -> list[ChunkRow]:
    db_path = repo_dir / ".codesage" / "index.db"
    with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as conn:
        row = conn.execute(
            "SELECT chunk_table FROM semantic_models WHERE model = ?",
            (JINA_MODEL_NAME,),
        ).fetchone()
        if not row:
            row = conn.execute("SELECT chunk_table FROM semantic_models LIMIT 1").fetchone()
        if not row:
            raise RuntimeError(f"no semantic_models row in {db_path}")
        fts = '"' + (row[0] + "_fts").replace('"', '""') + '"'
        raw_rows = list(
            conn.execute(
                f"SELECT file_path, content, start_line, end_line FROM {fts} ORDER BY rowid"
            )
        )
        sym_rows = list(
            conn.execute(
                "SELECT f.path, s.name, s.qualified_name, s.kind, s.line_start, s.line_end "
                "FROM symbols s JOIN files f ON f.id = s.file_id"
            )
        )

    syms_by_file: dict[str, list[dict]] = defaultdict(list)
    for fp, name, qname, kind, ls, le in sym_rows:
        syms_by_file[fp].append(
            {
                "name": name or "",
                "qualified_name": qname or "",
                "kind": kind or "",
                "line_start": int(ls or 0),
                "line_end": int(le or 0),
            }
        )

    chunks: list[ChunkRow] = []
    for fp, content, sl, el in raw_rows:
        sl_i, el_i = int(sl or 0), int(el or 0)
        overlapping = [
            (
                s["qualified_name"]
                if s["qualified_name"] and s["qualified_name"] != s["name"]
                else s["name"],
                s["kind"],
            )
            for s in syms_by_file.get(fp, ())
            if s["line_start"] <= s["line_end"]
            and s["line_start"] <= el_i
            and s["line_end"] >= sl_i
        ]
        hdr = format_rerank_header_text(fp, overlapping, content)
        chunks.append(
            ChunkRow(
                file_path=fp,
                start_line=sl_i,
                end_line=el_i,
                raw_content=content,
                header_content=hdr,
            )
        )
    return chunks


def load_eval_cases(yaml_path: Path) -> list[dict]:
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    return list(data.get("cases", []))


class ShippedOnnxReranker:
    """Runs CodeSage's pinned IA0x00/codesage-reranker-minilm-l6-header CUDA FP16 graph."""

    def __init__(self, batch_size: int = 32) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()

        tok_path = hf_hub_download(
            SHIPPED_RERANKER_REPO, "tokenizer.json", revision=SHIPPED_RERANKER_REV
        )
        onnx_path = hf_hub_download(
            SHIPPED_RERANKER_REPO, "onnx/model_cuda_fp16.onnx", revision=SHIPPED_RERANKER_REV
        )
        self.tok = Tokenizer.from_file(tok_path)
        self.tok.enable_truncation(max_length=512)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.sess = ort.InferenceSession(
            onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.sess.get_inputs()}
        self.provider = self.sess.get_providers()[0]
        self.batch_size = batch_size

    def score(self, query: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros((0,), dtype=np.float32)
        out_scores: list[np.ndarray] = []
        for i in range(0, len(docs), self.batch_size):
            batch = docs[i : i + self.batch_size]
            enc = self.tok.encode_batch([(query, d) for d in batch])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            logits = self.sess.run(None, feeds)[0]
            logits = np.asarray(logits, dtype=np.float32)
            if logits.ndim == 2:
                logits = logits[:, -1]
            out_scores.append(logits.reshape(-1))
        return np.concatenate(out_scores, axis=0)


class JinaOnnxEncoder:
    """Runs CodeSage's exact pinned Jina v2 base-code CUDA FP16 ONNX graph."""

    def __init__(self, max_length: int = 1024, batch_size: int = 64) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()

        tok_path = hf_hub_download(JINA_PIN_REPO, "tokenizer.json", revision=JINA_PIN_REV)
        onnx_path = hf_hub_download(
            JINA_PIN_REPO, "onnx/model_cuda_fp16.onnx", revision=JINA_PIN_REV
        )
        self.tok = Tokenizer.from_file(tok_path)
        self.tok.enable_truncation(max_length=max_length)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.sess = ort.InferenceSession(
            onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self.provider = self.sess.get_providers()[0]
        self.batch_size = batch_size

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        del is_query
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vecs: list[np.ndarray] = []
        for start in range(0, len(order), self.batch_size):
            idxs = order[start : start + self.batch_size]
            batch = [texts[i] for i in idxs]
            enc = self.tok.encode_batch(batch)
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            emb = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            vecs.append(np.asarray(emb, dtype=np.float32))
        stacked = np.concatenate(vecs, axis=0)
        restored = np.empty_like(stacked)
        for pos, orig_idx in enumerate(order):
            restored[orig_idx] = stacked[pos]
        norms = np.linalg.norm(restored, axis=1, keepdims=True)
        return restored / np.maximum(norms, 1e-12)


class HfTorchEncoder:
    """Runs PyTorch Hugging Face bi-encoders on CUDA with exact pooling & normalization."""

    def __init__(
        self,
        model_id: str,
        *,
        pooling: str,
        max_length: int = 1024,
        batch_size: int = 32,
        query_prefix: str = "",
        trust_remote_code: bool = False,
        dtype_name: str = "bf16",
    ) -> None:
        import torch
        import transformers.modeling_utils as _tmu
        import transformers.pytorch_utils as _tpu
        from transformers import AutoModel, AutoTokenizer

        if not hasattr(_tmu, "Conv1D") and hasattr(_tpu, "Conv1D"):
            _tmu.Conv1D = _tpu.Conv1D

        self.torch = torch
        self.pooling = pooling
        self.max_length = max_length
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (dtype_name == "bf16" and self.device == "cuda") else (
            torch.float16 if self.device == "cuda" else torch.float32
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )
        if pooling == "lasttoken":
            self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        load_kwargs: dict = {
            "trust_remote_code": trust_remote_code,
            "dtype": dtype,
        }
        if "modernbert" in model_id.lower():
            load_kwargs["reference_compile"] = False
        self.model = AutoModel.from_pretrained(model_id, **load_kwargs).to(self.device)
        self.model.eval()
        self.provider = f"torch-{self.device}-{dtype_name}"

    def _pool(self, last_hidden, attention_mask):
        torch = self.torch
        if self.pooling == "cls":
            return last_hidden[:, 0]
        if self.pooling == "lasttoken":
            left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
            if left_padding:
                return last_hidden[:, -1]
            seq_lens = attention_mask.sum(dim=1) - 1
            return last_hidden[torch.arange(last_hidden.shape[0], device=last_hidden.device), seq_lens]
        # mean pooling
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        summed = (last_hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-9)
        return summed / denom

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        torch = self.torch
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                idxs = order[start : start + self.batch_size]
                batch = [texts[i] for i in idxs]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                outputs = self.model(**enc)
                pooled = self._pool(outputs.last_hidden_state, enc["attention_mask"])
                pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
                out_chunks.append(pooled.cpu().numpy())
        stacked = np.concatenate(out_chunks, axis=0)
        restored = np.empty_like(stacked)
        for pos, orig_idx in enumerate(order):
            restored[orig_idx] = stacked[pos]
        return restored


MODEL_SPECS: dict[str, dict] = {
    "jina-raw": {
        "kind": "jina-onnx",
        "use_headers": False,
        "batch_size": 64,
        "max_length": 1024,
    },
    "jina-hdr": {
        "kind": "jina-onnx",
        "use_headers": True,
        "batch_size": 64,
        "max_length": 1024,
    },
    "gte-modernbert": {
        "kind": "hf",
        "model_id": "Alibaba-NLP/gte-modernbert-base",
        "pooling": "cls",
        "use_headers": False,
        "batch_size": 32,
        "max_length": 1024,
        "query_prefix": "",
        "trust_remote_code": False,
        "dtype": "bf16",
    },
    "codesage-small": {
        "kind": "hf",
        "model_id": "codesage/codesage-small-v2",
        "pooling": "mean",
        "use_headers": False,
        "batch_size": 32,
        "max_length": 1024,
        "query_prefix": "",
        "trust_remote_code": True,
        "dtype": "fp16",
    },
    "codesage-base": {
        "kind": "hf",
        "model_id": "codesage/codesage-base-v2",
        "pooling": "mean",
        "use_headers": False,
        "batch_size": 16,
        "max_length": 1024,
        "query_prefix": "",
        "trust_remote_code": True,
        "dtype": "fp16",
    },
    "qwen3-0.6b": {
        "kind": "hf",
        "model_id": "Qwen/Qwen3-Embedding-0.6B",
        "pooling": "lasttoken",
        "use_headers": False,
        "batch_size": 16,
        "max_length": 1024,
        "query_prefix": QWEN3_QUERY_INSTRUCT,
        "trust_remote_code": False,
        "dtype": "bf16",
    },
    "qwen3-4b": {
        "kind": "hf",
        "model_id": "Qwen/Qwen3-Embedding-4B",
        "pooling": "lasttoken",
        "use_headers": False,
        "batch_size": 16,
        "max_length": 1024,
        "query_prefix": QWEN3_QUERY_INSTRUCT,
        "trust_remote_code": False,
        "dtype": "bf16",
    },
    "qwen3-8b": {
        "kind": "hf",
        "model_id": "Qwen/Qwen3-Embedding-8B",
        "pooling": "lasttoken",
        "use_headers": False,
        "batch_size": 8,
        "max_length": 1024,
        "query_prefix": QWEN3_QUERY_INSTRUCT,
        "trust_remote_code": False,
        "dtype": "bf16",
    },
}


def build_encoder(spec_name: str, batch_override: int | None = None):
    spec = MODEL_SPECS[spec_name]
    bs = batch_override or spec["batch_size"]
    if spec["kind"] == "jina-onnx":
        return JinaOnnxEncoder(max_length=spec["max_length"], batch_size=bs)
    return HfTorchEncoder(
        spec["model_id"],
        pooling=spec["pooling"],
        max_length=spec["max_length"],
        batch_size=bs,
        query_prefix=spec["query_prefix"],
        trust_remote_code=spec["trust_remote_code"],
        dtype_name=spec["dtype"],
    )


def distinct_files(indices: np.ndarray, chunks: list[ChunkRow], defining_file: str | None = None) -> list[str]:
    seen = {defining_file} if defining_file else set()
    out: list[str] = []
    for idx in indices:
        fp = chunks[int(idx)].file_path
        if fp not in seen:
            seen.add(fp)
            out.append(fp)
    return out


def score_ranked_files(expected: set[str], files: list[str]) -> dict[str, float]:
    r5 = len(expected.intersection(files[:5])) / len(expected)
    r10 = len(expected.intersection(files[:10])) / len(expected)
    first_rank = next((i for i, f in enumerate(files[:10], 1) if f in expected), None)
    return {
        "r@5": r5,
        "r@10": r10,
        "mrr@10": 0.0 if first_rank is None else 1.0 / first_rank,
        "miss@10": 1.0 if first_rank is None else 0.0,
    }


def evaluate_model_on_repos(
    spec_name: str,
    repos_data: list[dict],
    reranker: ShippedOnnxReranker | None,
    *,
    batch_override: int | None = None,
    rerank_weight: float = 0.6,
) -> dict:
    import torch

    spec = MODEL_SPECS[spec_name]
    use_headers = spec["use_headers"]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    encoder = build_encoder(spec_name, batch_override=batch_override)
    load_s = time.perf_counter() - t_load0

    total_chunks = 0
    total_embed_s = 0.0
    all_case_metrics: list[dict] = []
    by_repo: dict[str, dict] = {}

    for rdata in repos_data:
        chunks: list[ChunkRow] = rdata["chunks"]
        cases: list[dict] = rdata["cases"]
        repo_key = rdata["key"]
        doc_texts = [c.header_content if use_headers else c.raw_content for c in chunks]
        q_texts = [c["query"] for c in cases]

        t0 = time.perf_counter()
        doc_embs = encoder.encode(doc_texts, is_query=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        embed_s = time.perf_counter() - t0
        total_chunks += len(doc_texts)
        total_embed_s += embed_s

        q_embs = encoder.encode(q_texts, is_query=True)
        sims = q_embs @ doc_embs.T  # [num_queries, num_chunks]

        repo_records: list[dict] = []
        for qi, case in enumerate(cases):
            exp = set(case["expected_files"])
            def_file = case.get("defining_file")
            row_sims = sims[qi]
            k_max = min(200, len(chunks))
            top_idx = np.argpartition(-row_sims, k_max - 1)[:k_max]
            top_idx = top_idx[np.argsort(-row_sims[top_idx])]

            # Pure dense metrics (file recall within top-K chunks, plus distinct top-10)
            dense_files = distinct_files(top_idx, chunks, def_file)
            dense_top10 = score_ranked_files(exp, dense_files)
            rec = {
                "repo": repo_key,
                "language": rdata["language"],
                "id": case["id"],
                "dense_r@5": dense_top10["r@5"],
                "dense_r@10": dense_top10["r@10"],
                "dense_mrr@10": dense_top10["mrr@10"],
                "dense_miss@10": dense_top10["miss@10"],
            }
            for win in (50, 100, 200):
                win_files = set(distinct_files(top_idx[: min(win, len(top_idx))], chunks, def_file))
                rec[f"pool_r@{win}"] = len(exp & win_files) / len(exp)
                rec[f"pool_miss@{win}"] = 0.0 if (exp & win_files) else 1.0

            if reranker is not None:
                # Score top-100 chunks once with shipped header reranker, then slice top-50 vs top-100
                rr_n = min(100, len(top_idx))
                cand_idx = top_idx[:rr_n]
                cand_docs = [chunks[int(idx)].header_content for idx in cand_idx]
                ce_raw = reranker.score(case["query"], cand_docs)
                dense_sub = row_sims[cand_idx]
                for win in (50, 100):
                    w_n = min(win, rr_n)
                    ce_w = ce_raw[:w_n]
                    cmin, cmax = float(ce_w.min()), float(ce_w.max())
                    ce_norm = (ce_w - cmin) / (cmax - cmin) if (cmax - cmin) > 1e-6 else np.full_like(ce_w, 0.5)
                    blended = (1.0 - rerank_weight) * dense_sub[:w_n] + rerank_weight * ce_norm
                    order = np.argsort(-blended)
                    rr_files = distinct_files(cand_idx[order], chunks, def_file)
                    rr_m = score_ranked_files(exp, rr_files)
                    rec[f"rr{win}_r@5"] = rr_m["r@5"]
                    rec[f"rr{win}_r@10"] = rr_m["r@10"]
                    rec[f"rr{win}_mrr@10"] = rr_m["mrr@10"]
                    rec[f"rr{win}_miss@10"] = rr_m["miss@10"]

            repo_records.append(rec)
            all_case_metrics.append(rec)

        by_repo[repo_key] = _aggregate(repo_records)
        by_repo[repo_key]["chunks"] = len(chunks)
        by_repo[repo_key]["embed_s"] = round(embed_s, 2)

    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    del encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": spec_name,
        "use_headers": use_headers,
        "total_chunks": total_chunks,
        "load_s": round(load_s, 2),
        "embed_s": round(total_embed_s, 2),
        "chunks_per_sec": round(total_chunks / max(total_embed_s, 1e-6), 1),
        "peak_torch_vram_mib": peak_vram_mib,
        "overall": _aggregate(all_case_metrics),
        "by_repo": by_repo,
    }


def _aggregate(records: list[dict]) -> dict[str, float]:
    if not records:
        return {"n": 0}
    keys = [k for k in records[0] if k not in ("repo", "language", "id")]
    agg: dict[str, float] = {"n": len(records)}
    for k in keys:
        agg[k] = round(sum(r[k] for r in records) / len(records), 4)
    return agg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("dev", "local"), default="dev")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--local-manifest", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument(
        "--models",
        nargs="+",
        default=["jina-raw", "jina-hdr", "gte-modernbert", "codesage-small", "qwen3-0.6b"],
        choices=sorted(MODEL_SPECS.keys()),
    )
    ap.add_argument("--repo-filter", nargs="*", default=None, help="restrict to named repo basenames")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--append", action="store_true", help="preserve existing models in --out-json")
    args = ap.parse_args(argv)

    corpora_dir = args.work_dir / "corpora" / args.split
    if args.split == "local":
        lm = args.local_manifest or (args.work_dir / "local-eval-manifest.yaml")
        entries = load_local_eval_manifest(lm)
    else:
        entries = [e for e in load_manifest(args.manifest) if e.split == args.split]

    if args.repo_filter:
        allow = set(args.repo_filter)
        entries = [e for e in entries if e.name in allow]
        if not entries:
            sys.exit(f"no repos matched --repo-filter {sorted(allow)}")

    repos_data: list[dict] = []
    for e in entries:
        repo_dir = e.local_dir(args.work_dir)
        yaml_path = corpora_dir / f"{e.language}__{e.name}.yaml"
        chunks = load_repo_chunks(repo_dir)
        cases = load_eval_cases(yaml_path)
        repos_data.append(
            {
                "key": f"{e.language}__{e.name}",
                "language": e.language,
                "name": e.name,
                "chunks": chunks,
                "cases": cases,
            }
        )
        print(
            f"[loaded] {e.language}__{e.name}: {len(chunks)} chunks, {len(cases)} cases",
            file=sys.stderr,
        )

    reranker = None if args.no_rerank else ShippedOnnxReranker()
    if reranker is not None:
        print(f"[reranker] loaded {SHIPPED_RERANKER_REPO} ({reranker.provider})", file=sys.stderr)

    out_path = args.out_json or (args.work_dir / "phase0" / f"{args.split}_bakeoff.json")
    results: list[dict] = []
    if args.append and out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        results = [r for r in existing.get("results", []) if r.get("model") not in set(args.models)]
    for name in args.models:
        print(f"\n=== Evaluating {name} ({args.split}) ===", file=sys.stderr)
        res = evaluate_model_on_repos(
            name, repos_data, reranker, batch_override=args.batch_size
        )
        results.append(res)
        atomic_write_text(
            out_path, json.dumps({"split": args.split, "results": results}, indent=2) + "\n"
        )
        ov = res["overall"]
        print(
            f"  [{name:15s}] {res['chunks_per_sec']:6.1f} ch/s | "
            f"dense r@10={ov['dense_r@10']:.4f} mrr={ov['dense_mrr@10']:.4f} | "
            f"pool r@50={ov['pool_r@50']:.4f} r@100={ov['pool_r@100']:.4f} r@200={ov['pool_r@200']:.4f}"
            + (
                f" | rr50 r@10={ov['rr50_r@10']:.4f} mrr={ov['rr50_mrr@10']:.4f} "
                f"| rr100 r@10={ov['rr100_r@10']:.4f} mrr={ov['rr100_mrr@10']:.4f}"
                if reranker is not None
                else ""
            ),
            file=sys.stderr,
        )

    print(f"\nSaved report to {out_path}", file=sys.stderr)

    print("\n## Summary")
    header = "| model | ch/s | dense r@10 | pool r@50 | pool r@100 | rr50 r@10 | rr50 MRR | rr100 r@10 | rr100 MRR |"
    print(header)
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for res in results:
        ov = res["overall"]
        print(
            f"| {res['model']} | {res['chunks_per_sec']:.1f} | "
            f"{ov['dense_r@10']:.4f} | {ov['pool_r@50']:.4f} | {ov['pool_r@100']:.4f} | "
            f"{ov.get('rr50_r@10', 0.0):.4f} | {ov.get('rr50_mrr@10', 0.0):.4f} | "
            f"{ov.get('rr100_r@10', 0.0):.4f} | {ov.get('rr100_mrr@10', 0.0):.4f} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
