#!/usr/bin/env python3
"""Colab Stage 1: query generation, multi-source hard-negative mining, and dual-teacher scoring.

Runs completely on Google Colab GPUs (RTX PRO 6000 / H100 / A100 / L4) using strictly
Apache-2.0 models and ONLY the 32 public Train repositories from private HF dataset
`IA0x00/codesage-embedder-distill-data`.

Resumable across disconnects via per-stage & per-repo checkpoints stored on HF:
  - Phase 1A (`vllm` subprocess): Qwen2.5-Coder-14B-Instruct generates 3 queries
    (`intent`, `bug`, `api`) per train source file with strict leak filtering.
    -> `stage1/train_llm_queries.jsonl.gz`
  - Phase 1B (`embed_mine` subprocess): Qwen3-Embedding-8B (BF16) + baseline
    jina-embeddings-v2-base-code (FP16) + code-aware BM25 mine 16 candidates per
    query (gold positives + Jina mistakes + Qwen3-8B semantic negs + BM25 lexical
    negs + same-dir siblings) and record exact Qwen3-8B & Jina cosine sims.
    -> `stage1/mined_by_repo/<repo_id>.jsonl.gz`
  - Phase 1C (`rerank_score` subprocess): Qwen3-Reranker-4B (BF16, logits_to_keep=1)
    scores all 16 candidates per query using privileged `# file_path` + `# symbol`
    header text.
    -> `stage1/reranked_by_repo/<repo_id>.jsonl.gz`
    -> merged `stage1/embedder_train_scored.jsonl.gz`

Running each GPU phase in a clean child subprocess guarantees vLLM / PyTorch release
100% of CUDA memory between phases.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import inspect
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

WORK_DIR = Path(os.environ.get("STEP3_WORK_DIR", "/content/step3"))
HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "IA0x00/codesage-embedder-distill-data")
SEED = 20261213

QGEN_MODEL = os.environ.get("QGEN_MODEL", "Qwen/Qwen2.5-Coder-14B-Instruct")
TEACHER_EMB_MODEL = "Qwen/Qwen3-Embedding-8B"
BASELINE_EMB_MODEL = "jinaai/jina-embeddings-v2-base-code"
BASELINE_EMB_REV = "516f4baf13dec4ddddda8631e019b5737c8bc250"
BASELINE_ONNX_REPO = "IA0x00/jina-embeddings-v2-base-code-codesage"
BASELINE_ONNX_REV = "211266c1a2fdf1191f617611af2cbef9b7a96944"
TEACHER_RERANK_MODEL = os.environ.get("TEACHER_RERANK_MODEL", "Qwen/Qwen3-Reranker-4B")

GROUP_SIZE = int(os.environ.get("STEP3_GROUP_SIZE", "16"))
EMB_MAX_LEN = 1024
RERANK_MAX_LEN = 1024

QWEN_EMB_QUERY_PREFIX = (
    "Instruct: Given a code search query, retrieve relevant code chunks that answer the query\n"
    "Query: "
)
RERANK_TASK_INSTRUCT = (
    "Given a developer code search query, judge whether the source code snippet "
    "implements or directly answers the query"
)
RERANK_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

QGEN_SYSTEM_PROMPT = (
    "You create realistic developer code-search queries for training a code embedding model. "
    "Return ONLY valid JSON with keys `intent`, `bug`, and `api`."
)
QGEN_USER_TEMPLATE = """Given this {language} source file, write 3 distinct realistic search queries a developer would type to find this code:

1. `intent` (5-15 words): Natural-language query describing WHAT this code does or its responsibility.
   STRICT RULES for `intent`: Do NOT include the filename, path, or any verbatim class/function/constant name from the file.
2. `bug` (5-16 words): Troubleshooting or edge-case symptom query a developer types when debugging a bug in this logic.
   STRICT RULES for `bug`: Do NOT include the filename or path.
3. `api` (3-12 words): Concrete developer query mixing plain words with 1-2 real symbol/type/concept names from this file.

Return ONLY one JSON object: {{"intent": "...", "bug": "...", "api": "..."}}

File: {rel_path}
Symbols: {symbols}
```{language}
{content}
```"""

DECLARED_SYMBOL_RE = re.compile(
    r"^[ \t]*(?:(?:pub(?:\([^)]*\))?|export|default|async|static|extern|typedef|"
    r"abstract|final|private|protected|public|inline|constexpr|const|unsafe)\s+)*"
    r"(?:class|def|enum|fn|function|interface|struct|trait|type)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.M,
)
IDENT_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\b)|\d+")


def hf_api():
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or None
    return HfApi(token=token)


def hf_download_if_exists(remote_path: str, local_path: Path) -> bool:
    if local_path.is_file() and local_path.stat().st_size > 0:
        return True
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError

    local_path.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None
    try:
        cached = hf_hub_download(
            repo_id=HF_DATASET_REPO,
            filename=remote_path,
            repo_type="dataset",
            token=token,
        )
        local_path.write_bytes(Path(cached).read_bytes())
        return True
    except (EntryNotFoundError, HfHubHTTPError):
        return False


def hf_upload(local_path: Path, remote_path: str) -> None:
    api = hf_api()
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=HF_DATASET_REPO,
        repo_type="dataset",
    )


def hf_list_prefix(prefix: str) -> set[str]:
    api = hf_api()
    files = api.list_repo_files(repo_id=HF_DATASET_REPO, repo_type="dataset")
    return {f for f in files if f.startswith(prefix)}


def write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    tmp.replace(path)


def read_jsonl_gz(path: Path) -> list[dict]:
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------------- Phase 1A: vLLM Bulk Query Generation ----------------


def build_qgen_messages(row: dict, max_chars: int = 6000) -> list[dict]:
    syms = ", ".join((row.get("symbols") or [])[:15]) or "(none)"
    content = (row.get("content") or "")[:max_chars]
    user = QGEN_USER_TEMPLATE.format(
        language=row["language"],
        rel_path=row["rel_path"],
        symbols=syms,
        content=content,
    )
    return [
        {"role": "system", "content": QGEN_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def render_bounded_prompt(tok, row: dict, max_prompt_tokens: int = 7600) -> str:
    """Render chat prompt guaranteed to stay strictly under `max_prompt_tokens`."""
    for limit in (6000, 4000, 2500, 1500, 800):
        prompt = tok.apply_chat_template(
            build_qgen_messages(row, max_chars=limit),
            tokenize=False,
            add_generation_prompt=True,
        )
        if len(tok.encode(prompt, add_special_tokens=False)) <= max_prompt_tokens:
            return prompt
    ids = tok.encode(prompt, add_special_tokens=False)[:max_prompt_tokens]
    return tok.decode(ids, skip_special_tokens=False)


def validate_query(qtype: str, query: str, rel_path: str, content: str) -> str | None:
    if not isinstance(query, str):
        return None
    q = re.sub(r"\s+", " ", query).strip().strip('"').strip("'").rstrip(".")
    if not q or "\n" in q or "/" in q or "\\" in q:
        return None
    words = q.split()
    min_w = 3 if qtype == "api" else 4
    if not (min_w <= len(words) <= 18):
        return None
    q_lc = q.lower()
    p = Path(rel_path)
    if qtype in ("intent", "bug"):
        for term in (rel_path.lower(), p.name.lower(), p.stem.lower()):
            if len(term) >= 3 and re.search(rf"(?<!\w){re.escape(term)}(?!\w)", q_lc):
                return None
    if qtype == "intent":
        for m in DECLARED_SYMBOL_RE.finditer(content):
            sym = m.group(1).lower()
            if len(sym) >= 3 and re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])", q_lc
            ):
                return None
    return q


def extract_json_obj(text: str) -> dict | None:
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def run_phase_qgen() -> None:
    import torch

    out_path = WORK_DIR / "stage1" / "train_llm_queries.jsonl.gz"
    if hf_download_if_exists("stage1/train_llm_queries.jsonl.gz", out_path):
        print(f"[1A] Resumed existing train_llm_queries from HF ({out_path.stat().st_size/1e6:.2f} MB)", flush=True)
        return

    sources_path = WORK_DIR / "raw" / "train_sources.jsonl.gz"
    if not hf_download_if_exists("raw/train_sources.jsonl.gz", sources_path):
        raise FileNotFoundError("missing raw/train_sources.jsonl.gz in HF dataset")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    if os.environ.get("QGEN_MODEL"):
        model_id = os.environ["QGEN_MODEL"]
        vllm_dtype = "bfloat16"
    elif vram_gb >= 35.0:
        model_id = "Qwen/Qwen2.5-Coder-14B-Instruct"
        vllm_dtype = "bfloat16"
    else:
        model_id = "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ"
        vllm_dtype = "float16"

    print(f"[1A] GPU={gpu_name} ({vram_gb:.1f} GiB) | model={model_id} (dtype={vllm_dtype})", flush=True)
    sources = read_jsonl_gz(sources_path)
    print(f"[1A] Generating queries for {len(sources):,} source files...", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    prompts = [render_bounded_prompt(tok, row, max_prompt_tokens=7600) for row in sources]

    t0 = time.perf_counter()
    llm = LLM(
        model=model_id,
        dtype=vllm_dtype,
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        seed=SEED,
    )
    sampling = SamplingParams(temperature=0.4, top_p=0.9, max_tokens=220, seed=SEED)
    outputs = llm.generate(prompts, sampling)
    dt = time.perf_counter() - t0
    print(f"[1A] vLLM finished {len(outputs):,} prompts in {dt:.1f}s ({len(outputs)/max(dt,1e-6):.1f} files/s)", flush=True)

    queries: list[dict] = []
    seen: set[tuple[str, str]] = set()
    rejected: Counter[str] = Counter()
    by_type: Counter[str] = Counter()
    by_lang: Counter[str] = Counter()

    for idx, (row, out) in enumerate(zip(sources, outputs)):
        raw_text = out.outputs[0].text if out.outputs else ""
        parsed = extract_json_obj(raw_text)
        if not parsed:
            rejected["json_parse"] += 1
            continue
        for qtype in ("intent", "bug", "api"):
            cleaned = validate_query(qtype, parsed.get(qtype, ""), row["rel_path"], row["content"])
            if not cleaned:
                rejected[f"filter_{qtype}"] += 1
                continue
            key = (row["repo_slug"], cleaned.lower())
            if key in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(key)
            queries.append(
                {
                    "query_id": f"{row['repo_id']}__qwen_{qtype}_{idx:05d}",
                    "repo_slug": row["repo_slug"],
                    "repo_id": row["repo_id"],
                    "language": row["language"],
                    "query": cleaned,
                    "query_type": f"llm_{qtype}",
                    "expected_files": [row["rel_path"]],
                }
            )
            by_type[qtype] += 1
            by_lang[row["language"]] += 1

    write_jsonl_gz(out_path, queries)
    hf_upload(out_path, "stage1/train_llm_queries.jsonl.gz")
    print(
        f"[1A] Uploaded {len(queries):,} LLM queries | by_type={dict(by_type)} | "
        f"by_lang={dict(sorted(by_lang.items()))} | rejected={dict(rejected)}",
        flush=True,
    )


# ---------------- Phase 1B: Dual-Embedder + BM25 Hard-Negative Mining ----------------


def tokenize_code(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in IDENT_TOKEN_RE.findall(text):
        low = raw.lower()
        if len(low) >= 2:
            tokens.append(low)
        if "_" in raw:
            for part in raw.split("_"):
                p = part.lower()
                if len(p) >= 2 and p != low:
                    tokens.append(p)
        else:
            sub = CAMEL_SPLIT_RE.findall(raw)
            if len(sub) > 1:
                for part in sub:
                    p = part.lower()
                    if len(p) >= 2:
                        tokens.append(p)
    return tokens


class FastBM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.n_docs = len(docs)
        self.k1 = k1
        self.b = b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_lens: list[int] = []
        total_len = 0
        for doc_id, text in enumerate(docs):
            toks = tokenize_code(text)
            self.doc_lens.append(len(toks))
            total_len += len(toks)
            tf = Counter(toks)
            for term, cnt in tf.items():
                self.postings[term].append((doc_id, cnt))
        self.avgdl = total_len / max(1, self.n_docs)
        self.idf = {
            term: math.log(1.0 + (self.n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def top_k(self, query: str, k: int) -> list[int]:
        q_toks = set(tokenize_code(query))
        scores: dict[int, float] = defaultdict(float)
        for term in q_toks:
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_id, tf in plist:
                dl = self.doc_lens[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[doc_id] += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-9)
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [doc_id for doc_id, _ in ranked[:k]]


def last_token_pool(last_hidden, attention_mask):
    import torch

    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    return last_hidden[torch.arange(last_hidden.shape[0], device=last_hidden.device), seq_lens]


def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-12)


def encode_texts(
    model,
    tok,
    texts: list[str],
    *,
    pooling: str,
    batch_size: int,
    max_length: int,
    bf16_autocast: bool = False,
    token_budget: int | None = None,
    heartbeat_label: str | None = None,
) -> "np.ndarray":
    import numpy as np
    import torch
    import torch.nn.functional as F

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = []

    def run_sub(batch: list[str]) -> np.ndarray:
        enc = tok(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.cuda(non_blocking=True) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        if bf16_autocast:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**enc)
        else:
            out = model(**enc)
        if pooling == "lasttoken":
            pooled = last_token_pool(out.last_hidden_state, enc["attention_mask"])
        else:
            pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
        pooled = F.normalize(pooled.float(), p=2, dim=-1)
        return pooled.cpu().numpy().astype(np.float32)

    # Build length-sorted batches (optionally using a dynamic token budget to pack shorter chunks wider).
    batches: list[list[int]] = []
    pos = 0
    n_tot = len(order)
    while pos < n_tot:
        if token_budget is None:
            batches.append(order[pos : pos + batch_size])
            pos += batch_size
        else:
            max_bs = batch_size
            est_toks_first = max(32, min(max_length, len(texts[order[pos]]) // 3 + 16))
            dyn_bs = max(1, min(max_bs, token_budget // est_toks_first))
            # Check worst-case length at the end of the slice so padded batch stays inside token_budget.
            end = min(n_tot, pos + dyn_bs)
            est_toks_last = max(32, min(max_length, len(texts[order[end - 1]]) // 3 + 16))
            dyn_bs = max(1, min(dyn_bs, token_budget // est_toks_last))
            batches.append(order[pos : pos + dyn_bs])
            pos += dyn_bs

    done = 0
    last_hb = time.perf_counter()
    t_start = last_hb
    with torch.inference_mode():
        for idxs in batches:
            batch = [texts[i] for i in idxs]
            try:
                outs.append(run_sub(batch))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                sub = max(1, len(batch) // 4)
                for s in range(0, len(batch), sub):
                    try:
                        outs.append(run_sub(batch[s : s + sub]))
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        for item in batch[s : s + sub]:
                            outs.append(run_sub([item]))
            done += len(batch)
            now = time.perf_counter()
            if heartbeat_label and (now - last_hb >= 90.0):
                rate = done / max(now - t_start, 1e-6)
                print(
                    f"    [hb] {heartbeat_label}: {done}/{n_tot} ({rate:.1f}/s)",
                    flush=True,
                )
                last_hb = now

    stacked = np.concatenate(outs, axis=0)
    restored = np.empty_like(stacked)
    for pos, orig_idx in enumerate(order):
        restored[orig_idx] = stacked[pos]
    return restored


def try_build_jina_onnx_encoder(batch_size: int = 64):
    """Try loading CodeSage's pinned fused CUDA FP16 ONNX Jina graph for ~4x faster Pass 1."""
    try:
        import numpy as np
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        tok_path = hf_hub_download(BASELINE_ONNX_REPO, "tokenizer.json", revision=BASELINE_ONNX_REV)
        onnx_path = hf_hub_download(BASELINE_ONNX_REPO, "onnx/model_cuda_fp16.onnx", revision=BASELINE_ONNX_REV)
        sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider"])
        if "CUDAExecutionProvider" not in sess.get_providers():
            return None
        tok = Tokenizer.from_file(tok_path)
        tok.enable_truncation(max_length=EMB_MAX_LEN)
        tok.enable_padding(pad_id=0, pad_token="[PAD]")

        def encode_onnx(texts: list[str]) -> np.ndarray:
            order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            outs = []
            for start in range(0, len(order), batch_size):
                idxs = order[start : start + batch_size]
                enc = tok.encode_batch([texts[i] for i in idxs])
                ids = np.array([e.ids for e in enc], dtype=np.int64)
                mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
                emb = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
                outs.append(np.asarray(emb, dtype=np.float32))
            stacked = np.concatenate(outs, axis=0)
            restored = np.empty_like(stacked)
            for p, oi in enumerate(order):
                restored[oi] = stacked[p]
            return restored

        return encode_onnx, sess
    except Exception as exc:
        print(f"[1B] Fused ONNX Jina unavailable ({exc}); using PyTorch Jina fallback", flush=True)
        return None


def run_phase_embed_mine() -> None:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    chunks_path = WORK_DIR / "raw" / "train_chunks.jsonl.gz"
    git_path = WORK_DIR / "raw" / "train_git_queries.jsonl.gz"
    llm_path = WORK_DIR / "stage1" / "train_llm_queries.jsonl.gz"
    for remote, local in (
        ("raw/train_chunks.jsonl.gz", chunks_path),
        ("raw/train_git_queries.jsonl.gz", git_path),
        ("stage1/train_llm_queries.jsonl.gz", llm_path),
    ):
        if not hf_download_if_exists(remote, local):
            raise FileNotFoundError(f"missing {remote} on HF dataset")

    remote_mined = hf_list_prefix("stage1/mined_by_repo/")

    chunks_by_repo: dict[str, list[dict]] = defaultdict(list)
    for ch in read_jsonl_gz(chunks_path):
        chunks_by_repo[ch["repo_id"]].append(ch)
    for rid in chunks_by_repo:
        chunks_by_repo[rid].sort(key=lambda c: int(c["chunk_idx"]))

    queries_by_repo: dict[str, list[dict]] = defaultdict(list)
    for q in read_jsonl_gz(git_path) + read_jsonl_gz(llm_path):
        queries_by_repo[q["repo_id"]].append(q)

    all_repo_ids = sorted(queries_by_repo)
    todo_repos = [
        rid
        for rid in all_repo_ids
        if f"stage1/mined_by_repo/{rid}.jsonl.gz" not in remote_mined
        and not (WORK_DIR / "stage1" / "mined_by_repo" / f"{rid}.jsonl.gz").is_file()
    ]
    print(f"[1B] Mining needed for {len(todo_repos)}/{len(all_repo_ids)} train repos", flush=True)
    if not todo_repos:
        return

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    qwen_bs = 64 if vram_gb >= 65.0 else (32 if vram_gb >= 35.0 else 16)
    qwen_tok_budget = 32768 if vram_gb >= 65.0 else (16384 if vram_gb >= 35.0 else 5120)
    jina_bs = 64 if vram_gb >= 35.0 else 16
    print(
        f"[1B] GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB) | "
        f"qwen_max_bs={qwen_bs} tok_budget={qwen_tok_budget} jina_bs={jina_bs}",
        flush=True,
    )

    # Pass 1: run baseline Jina across remaining todo repos (prefer fused CUDA FP16 ONNX),
    # cache FP16 embeddings on disk, then free VRAM completely before loading Qwen3-Embedding-8B.
    tmp_jina_dir = WORK_DIR / "stage1" / "tmp_jina_embs"
    tmp_jina_dir.mkdir(parents=True, exist_ok=True)
    need_jina = [rid for rid in todo_repos if not (tmp_jina_dir / f"{rid}_doc.npy").is_file()]
    if need_jina:
        t_j0 = time.perf_counter()
        onnx_pair = try_build_jina_onnx_encoder(batch_size=64)
        if onnx_pair is not None:
            encode_jina_fn, onnx_sess = onnx_pair
            print(f"[1B] Using fused CUDA FP16 ONNX Jina for {len(need_jina)} repos", flush=True)
            for j_i, rid in enumerate(need_jina, start=1):
                repo_chunks = chunks_by_repo[rid]
                repo_queries = queries_by_repo[rid]
                if not repo_chunks or not repo_queries:
                    continue
                t_r = time.perf_counter()
                j_doc = encode_jina_fn([c["content"] for c in repo_chunks])
                j_q = encode_jina_fn([q["query"] for q in repo_queries])
                np.save(tmp_jina_dir / f"{rid}_doc.npy", j_doc.astype(np.float16))
                np.save(tmp_jina_dir / f"{rid}_q.npy", j_q.astype(np.float16))
                print(
                    f"  [1B-jina {j_i:2d}/{len(need_jina)}] {rid:30s}: {len(repo_chunks):5d} ch in {time.perf_counter()-t_r:.1f}s",
                    flush=True,
                )
            del onnx_sess, encode_jina_fn, onnx_pair
        else:
            jina_tok = AutoTokenizer.from_pretrained(BASELINE_EMB_MODEL, revision=BASELINE_EMB_REV)
            jina_model = AutoModel.from_pretrained(
                BASELINE_EMB_MODEL,
                revision=BASELINE_EMB_REV,
                trust_remote_code=True,
            ).cuda().eval()
            for j_i, rid in enumerate(need_jina, start=1):
                repo_chunks = chunks_by_repo[rid]
                repo_queries = queries_by_repo[rid]
                if not repo_chunks or not repo_queries:
                    continue
                t_r = time.perf_counter()
                j_doc = encode_texts(
                    jina_model, jina_tok, [c["content"] for c in repo_chunks],
                    pooling="mean", batch_size=jina_bs, max_length=EMB_MAX_LEN,
                    bf16_autocast=True, heartbeat_label=f"jina/{rid}",
                )
                j_q = encode_texts(
                    jina_model, jina_tok, [q["query"] for q in repo_queries],
                    pooling="mean", batch_size=jina_bs, max_length=EMB_MAX_LEN, bf16_autocast=True,
                )
                np.save(tmp_jina_dir / f"{rid}_doc.npy", j_doc.astype(np.float16))
                np.save(tmp_jina_dir / f"{rid}_q.npy", j_q.astype(np.float16))
                print(
                    f"  [1B-jina {j_i:2d}/{len(need_jina)}] {rid:30s}: {len(repo_chunks):5d} ch in {time.perf_counter()-t_r:.1f}s",
                    flush=True,
                )
            del jina_model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[1B] Baseline Jina embedded {len(need_jina)} repos in {time.perf_counter() - t_j0:.1f}s", flush=True)

    # Pass 2: load Qwen3-Embedding-8B with 100% of GPU VRAM free and mine + checkpoint per repo.
    qwen_tok = AutoTokenizer.from_pretrained(TEACHER_EMB_MODEL)
    qwen_tok.padding_side = "left"
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    qwen_model = AutoModel.from_pretrained(
        TEACHER_EMB_MODEL, dtype=torch.bfloat16
    ).cuda().eval()

    for r_i, rid in enumerate(todo_repos, start=1):
        t0 = time.perf_counter()
        repo_chunks = chunks_by_repo[rid]
        repo_queries = queries_by_repo[rid]
        if not repo_chunks or not repo_queries:
            continue

        doc_texts = [c["content"] for c in repo_chunks]
        q_raw = [q["query"] for q in repo_queries]
        q_prefixed = [QWEN_EMB_QUERY_PREFIX + t for t in q_raw]

        qwen_doc = encode_texts(
            qwen_model, qwen_tok, doc_texts,
            pooling="lasttoken", batch_size=qwen_bs, max_length=EMB_MAX_LEN,
            token_budget=qwen_tok_budget, heartbeat_label=f"qwen8b/{rid}",
        )
        qwen_q = encode_texts(
            qwen_model, qwen_tok, q_prefixed,
            pooling="lasttoken", batch_size=qwen_bs, max_length=EMB_MAX_LEN,
            token_budget=qwen_tok_budget,
        )
        jina_doc = np.load(tmp_jina_dir / f"{rid}_doc.npy").astype(np.float32)
        jina_q = np.load(tmp_jina_dir / f"{rid}_q.npy").astype(np.float32)

        # Compute similarity matrices on CPU numpy so Qwen3-8B keeps full VRAM headroom on 22GB L4.
        qwen_sims = qwen_q @ qwen_doc.T
        jina_sims = jina_q @ jina_doc.T
        torch.cuda.empty_cache()

        bm25 = FastBM25(doc_texts)

        by_file: dict[str, list[int]] = defaultdict(list)
        by_dir: dict[str, list[int]] = defaultdict(list)
        for pos, ch in enumerate(repo_chunks):
            fp = ch["file_path"]
            by_file[fp].append(pos)
            by_dir[str(Path(fp).parent)].append(pos)

        mined_rows: list[dict] = []
        jina_r50_hits = 0
        qwen_r50_hits = 0

        for qi, q in enumerate(repo_queries):
            expected = set(q.get("expected_files") or [])
            exp_positions = [pos for fp in expected for pos in by_file.get(fp, [])]
            if not exp_positions:
                continue

            q_row = qwen_sims[qi]
            j_row = jina_sims[qi]

            # Track baseline vs teacher top-50 recall on this repo for diagnostics.
            k50 = min(50, len(repo_chunks))
            j_top50 = np.argpartition(-j_row, k50 - 1)[:k50]
            j_top50 = j_top50[np.argsort(-j_row[j_top50])]
            q_top50 = np.argpartition(-q_row, k50 - 1)[:k50]
            q_top50 = q_top50[np.argsort(-q_row[q_top50])]
            if any(repo_chunks[int(p)]["file_path"] in expected for p in j_top50):
                jina_r50_hits += 1
            if any(repo_chunks[int(p)]["file_path"] in expected for p in q_top50):
                qwen_r50_hits += 1

            # 1. Select gold positives (best Qwen3-8B chunk from expected_files + up to 1 secondary)
            exp_sorted = sorted(exp_positions, key=lambda p: float(q_row[p]), reverse=True)
            best_pos = exp_sorted[0]
            best_pos_sim = float(q_row[best_pos])

            selected: list[tuple[int, str]] = [(best_pos, "gold_best")]
            selected_set: set[int] = {best_pos}
            for p in exp_sorted[1:]:
                if len(selected) >= 2:
                    break
                if float(q_row[p]) >= best_pos_sim - 0.08:
                    selected.append((p, "gold_sec"))
                    selected_set.add(p)

            def add_neg(pos: int, tag: str) -> bool:
                if pos in selected_set or repo_chunks[pos]["file_path"] in expected:
                    return False
                selected.append((pos, tag))
                selected_set.add(pos)
                return True

            # 2. Baseline Jina mistake hard negatives (up to 5)
            added = 0
            for p in j_top50:
                if add_neg(int(p), "jina_hard"):
                    added += 1
                    if added >= 5:
                        break

            # 3. Qwen3-8B semantic hard negatives (up to 4)
            added = 0
            for p in q_top50:
                if add_neg(int(p), "qwen_hard"):
                    added += 1
                    if added >= 4:
                        break

            # 4. BM25 lexical hard negatives (up to 3)
            added = 0
            for p in bm25.top_k(q["query"], 30):
                if add_neg(int(p), "bm25_hard"):
                    added += 1
                    if added >= 3:
                        break

            # 5. Same-directory sibling-file hard negatives (up to 3, ranked by Jina sim)
            sib_positions: list[int] = []
            for fp in expected:
                sib_positions.extend(by_dir.get(str(Path(fp).parent), []))
            sib_positions = [p for p in set(sib_positions) if p not in selected_set and repo_chunks[p]["file_path"] not in expected]
            sib_positions.sort(key=lambda p: float(j_row[p]), reverse=True)
            for p in sib_positions[:3]:
                if len(selected) >= GROUP_SIZE:
                    break
                add_neg(p, "sibling_hard")

            # 6. Top up to GROUP_SIZE from remaining Qwen/Jina top-50 if needed
            for p in list(q_top50) + list(j_top50):
                if len(selected) >= GROUP_SIZE:
                    break
                add_neg(int(p), "fill_hard")

            if len(selected) < 4:
                continue

            cands = []
            for pos, tag in selected[:GROUP_SIZE]:
                ch = repo_chunks[pos]
                cands.append(
                    {
                        "chunk_idx": int(ch["chunk_idx"]),
                        "file_path": ch["file_path"],
                        "is_expected_file": ch["file_path"] in expected,
                        "source": tag,
                        "qwen_emb_sim": round(float(q_row[pos]), 5),
                        "jina_base_sim": round(float(j_row[pos]), 5),
                    }
                )
            mined_rows.append(
                {
                    "query_id": q["query_id"],
                    "repo_slug": q["repo_slug"],
                    "repo_id": rid,
                    "language": q["language"],
                    "query": q["query"],
                    "query_type": q.get("query_type", "unknown"),
                    "expected_files": sorted(expected),
                    "candidates": cands,
                }
            )

        out_file = WORK_DIR / "stage1" / "mined_by_repo" / f"{rid}.jsonl.gz"
        write_jsonl_gz(out_file, mined_rows)
        hf_upload(out_file, f"stage1/mined_by_repo/{rid}.jsonl.gz")
        dt = time.perf_counter() - t0
        n_q = max(1, len(mined_rows))
        print(
            f"  [1B {r_i:2d}/{len(todo_repos)}] {rid:30s}: {len(repo_chunks):5d} ch, "
            f"{len(mined_rows):4d} q | top50 hit jina={jina_r50_hits/n_q:.3f} qwen8b={qwen_r50_hits/n_q:.3f} ({dt:.1f}s)",
            flush=True,
        )


# ---------------- Phase 1C: Qwen3-Reranker-4B Privileged Scoring ----------------


def run_phase_rerank_score() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    chunks_path = WORK_DIR / "raw" / "train_chunks.jsonl.gz"
    if not hf_download_if_exists("raw/train_chunks.jsonl.gz", chunks_path):
        raise FileNotFoundError("missing raw/train_chunks.jsonl.gz")

    remote_mined = sorted(hf_list_prefix("stage1/mined_by_repo/"))
    remote_reranked = hf_list_prefix("stage1/reranked_by_repo/")

    repo_ids = [Path(p).name.removesuffix(".jsonl.gz") for p in remote_mined if p.endswith(".jsonl.gz")]
    todo_repos = [
        rid
        for rid in repo_ids
        if f"stage1/reranked_by_repo/{rid}.jsonl.gz" not in remote_reranked
        and not (WORK_DIR / "stage1" / "reranked_by_repo" / f"{rid}.jsonl.gz").is_file()
    ]
    print(f"[1C] Reranker scoring needed for {len(todo_repos)}/{len(repo_ids)} repos", flush=True)

    if todo_repos:
        hdr_by_repo_chunk: dict[str, dict[int, str]] = defaultdict(dict)
        todo_set = set(todo_repos)
        for ch in read_jsonl_gz(chunks_path):
            rid = ch["repo_id"]
            if rid in todo_set:
                hdr_by_repo_chunk[rid][int(ch["chunk_idx"])] = ch["header_content"]

        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        batch_size = int(os.environ.get("RERANK_BATCH_SIZE", "96" if vram_gb >= 65.0 else ("48" if vram_gb >= 35.0 else "24")))
        print(
            f"[1C] GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB) | "
            f"teacher={TEACHER_RERANK_MODEL} (bs={batch_size})",
            flush=True,
        )

        tok = AutoTokenizer.from_pretrained(TEACHER_RERANK_MODEL, padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            TEACHER_RERANK_MODEL,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
        ).eval()

        tok_yes = tok.convert_tokens_to_ids("yes")
        tok_no = tok.convert_tokens_to_ids("no")
        prefix_ids = tok.encode(RERANK_PREFIX, add_special_tokens=False)
        suffix_ids = tok.encode(RERANK_SUFFIX, add_special_tokens=False)
        inner_budget = RERANK_MAX_LEN - len(prefix_ids) - len(suffix_ids)
        supports_ltk = "logits_to_keep" in inspect.signature(model.forward).parameters

        def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
            formatted = [
                f"<Instruct>: {RERANK_TASK_INSTRUCT}\n\n<Query>: {q}\n\n<Document>: {d}"
                for q, d in pairs
            ]
            enc = tok(
                formatted,
                padding=False,
                truncation="longest_first",
                return_attention_mask=False,
                max_length=inner_budget,
            )["input_ids"]
            full_ids = [prefix_ids + ids + suffix_ids for ids in enc]
            order = sorted(range(len(full_ids)), key=lambda i: len(full_ids[i]))
            margins = [0.0] * len(full_ids)
            def run_rerank_batch(b_idx: list[int]) -> list[float]:
                b_in = tok.pad(
                    {"input_ids": [full_ids[i] for i in b_idx]},
                    padding=True,
                    return_tensors="pt",
                )
                b_in = {k: v.to(model.device) for k, v in b_in.items()}
                if supports_ltk:
                    logits = model(**b_in, logits_to_keep=1).logits[:, -1, :]
                else:
                    logits = model(**b_in).logits[:, -1, :]
                return (logits[:, tok_yes].float() - logits[:, tok_no].float()).cpu().tolist()

            done_p = 0
            last_hb = time.perf_counter()
            t_start = last_hb
            with torch.inference_mode():
                for start in range(0, len(order), batch_size):
                    b_idx = order[start : start + batch_size]
                    try:
                        vals = run_rerank_batch(b_idx)
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        vals = []
                        sub_bs = max(1, len(b_idx) // 4)
                        for s in range(0, len(b_idx), sub_bs):
                            vals.extend(run_rerank_batch(b_idx[s : s + sub_bs]))
                    for orig_i, val in zip(b_idx, vals):
                        margins[orig_i] = round(float(val), 4)
                    done_p += len(b_idx)
                    now = time.perf_counter()
                    if now - last_hb >= 90.0:
                        print(
                            f"    [hb-1C] {done_p}/{len(order)} pairs ({done_p/max(now-t_start,1e-6):.0f} p/s)",
                            flush=True,
                        )
                        last_hb = now
            return margins

        for i, rid in enumerate(todo_repos, start=1):
            t0 = time.perf_counter()
            mined_local = WORK_DIR / "stage1" / "mined_by_repo" / f"{rid}.jsonl.gz"
            hf_download_if_exists(f"stage1/mined_by_repo/{rid}.jsonl.gz", mined_local)
            groups = read_jsonl_gz(mined_local)
            hdr_map = hdr_by_repo_chunk[rid]

            flat_pairs: list[tuple[str, str]] = []
            slices: list[tuple[int, int]] = []
            for g in groups:
                s0 = len(flat_pairs)
                for c in g["candidates"]:
                    flat_pairs.append((g["query"], hdr_map[int(c["chunk_idx"])]))
                slices.append((s0, len(flat_pairs)))

            scores = score_pairs(flat_pairs)
            scored_groups = []
            for g, (s0, s1) in zip(groups, slices):
                gc_row = dict(g)
                gc_row["candidates"] = [
                    {**c, "qwen_rerank_logit": sc}
                    for c, sc in zip(g["candidates"], scores[s0:s1])
                ]
                scored_groups.append(gc_row)

            out_file = WORK_DIR / "stage1" / "reranked_by_repo" / f"{rid}.jsonl.gz"
            write_jsonl_gz(out_file, scored_groups)
            hf_upload(out_file, f"stage1/reranked_by_repo/{rid}.jsonl.gz")
            dt = time.perf_counter() - t0
            print(
                f"  [1C {i:2d}/{len(todo_repos)}] {rid:30s}: {len(flat_pairs):6,} pairs in {dt:.1f}s "
                f"({len(flat_pairs)/max(dt,1e-6):.0f} p/s)",
                flush=True,
            )

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Merge all 32 per-repo scored files into one clean training dataset on HF.
    merged: list[dict] = []
    for rid in repo_ids:
        local = WORK_DIR / "stage1" / "reranked_by_repo" / f"{rid}.jsonl.gz"
        if not hf_download_if_exists(f"stage1/reranked_by_repo/{rid}.jsonl.gz", local):
            raise FileNotFoundError(f"missing reranked checkpoint for {rid}")
        merged.extend(read_jsonl_gz(local))

    merged_path = WORK_DIR / "stage1" / "embedder_train_scored.jsonl.gz"
    write_jsonl_gz(merged_path, merged)
    hf_upload(merged_path, "stage1/embedder_train_scored.jsonl.gz")
    total_cands = sum(len(g["candidates"]) for g in merged)
    print(
        f"[1C] COMPLETE: {len(merged):,} scored query groups ({total_cands:,} candidates) "
        f"-> HF {HF_DATASET_REPO}/stage1/embedder_train_scored.jsonl.gz ({merged_path.stat().st_size/1e6:.2f} MB)",
        flush=True,
    )


def install_phase_deps(phase: str) -> None:
    """Install pip dependencies BEFORE launching a fresh child Python process.

    Running pip in the parent process prevents in-process `sys.modules` version
    skew (e.g., `vllm` upgrading `huggingface_hub` after it was already imported).
    """
    if os.environ.get("STEP3_SKIP_PIP") == "1":
        return
    if phase == "qgen":
        print("[deps] Installing vllm + tqdm for Phase 1A...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm", "tqdm"])
    elif phase in ("embed_mine", "rerank_score", "resume_1bc"):
        print(f"[deps] Ensuring transformers<5 + accelerate + ort for Phase {phase}...", flush=True)
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--upgrade",
                "transformers>=4.51.0,<5.0.0",
                "huggingface_hub>=0.34.0,<2.0",
                "accelerate",
                "onnxruntime-gpu==1.24.4",
                "tqdm",
            ]
        )


def run_child_phase(script: str, sub: str) -> None:
    print(f"\n================ Stage 1 phase: {sub} ================", flush=True)
    env = dict(os.environ, STEP3_SKIP_PIP="1", STEP3_CHILD="1")
    proc = subprocess.Popen(
        [sys.executable, "-u", script, "--phase", sub],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise SystemExit(proc.returncode)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        default="all",
        choices=("all", "resume_1bc", "qgen", "embed_mine", "rerank_score"),
    )
    args = ap.parse_args(argv)

    script = str(Path(__file__).resolve())
    if args.phase == "all":
        install_phase_deps("qgen")
        run_child_phase(script, "qgen")
        install_phase_deps("embed_mine")
        run_child_phase(script, "embed_mine")
        run_child_phase(script, "rerank_score")
        return 0
    if args.phase == "resume_1bc":
        install_phase_deps("embed_mine")
        run_child_phase(script, "embed_mine")
        run_child_phase(script, "rerank_score")
        return 0

    if os.environ.get("STEP3_CHILD") != "1":
        install_phase_deps(args.phase)
        run_child_phase(script, args.phase)
        return 0

    if args.phase == "qgen":
        run_phase_qgen()
    elif args.phase == "embed_mine":
        run_phase_embed_mine()
    elif args.phase == "rerank_score":
        run_phase_rerank_score()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
