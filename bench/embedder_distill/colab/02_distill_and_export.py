#!/usr/bin/env python3
"""Colab Stage 2: Matryoshka dual-teacher distillation of 12L & 6L Jina v2 embedders + ONNX export.

Downloads strictly public Train data (`raw/train_chunks.jsonl.gz` +
`stage1/embedder_train_scored.jsonl.gz`) and public Dev validation bundle
(`raw/dev_public_bundle.json.gz`) from private HF dataset `IA0x00/codesage-embedder-distill-data`.

Trains two Apache-2.0 bi-encoder students with joint:
  - Cross-encoder listwise KL (`Qwen/Qwen3-Reranker-4B` privileged teacher, T=2.0)
  - Dense 8B distribution KL + Cosine MarginMSE (`Qwen/Qwen3-Embedding-8B`)
  - False-negative-safe in-batch InfoNCE (global uniformity / sqlite-vec geometry)
  - Matryoshka Representation Learning (MRL) over dims `(768, 512, 384, 256)`

Arms:
  1. `12l` (161M): initialized from `jinaai/jina-embeddings-v2-base-code`
  2. `6l`  (~95M): initialized from layers `[0, 2, 4, 6, 8, 10]` of the best trained `12l`

Exports both `768d` and `384d` FP32 + fused CUDA FP16 ONNX graphs directly on Colab
via deterministic weight transplant (`export_jina_onnx.py`), verifies PyTorch/FP32/FP16
parity and CUDA FP16 throughput, and uploads to private HF staging repos:
  - `IA0x00/codesage-embed-jina-v2-12l-staging`
  - `IA0x00/codesage-embed-jina-v2-12l-384d-staging`
  - `IA0x00/codesage-embed-jina-v2-6l-staging`
  - `IA0x00/codesage-embed-jina-v2-6l-384d-staging`
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

WORK_DIR = Path(os.environ.get("STEP3_WORK_DIR", "/content/step3"))
HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "IA0x00/codesage-embedder-distill-data")
HF_OWNER = os.environ.get("HF_OWNER", "IA0x00")
BASE_MODEL = "jinaai/jina-embeddings-v2-base-code"
BASE_REV = "516f4baf13dec4ddddda8631e019b5737c8bc250"

SEED = 20261213
MAX_LEN = int(os.environ.get("STEP3_MAX_LEN", "1024"))
GROUP_K = int(os.environ.get("STEP3_GROUP_K", "12"))
MRL_DIMS = (768, 512, 384, 256)
MRL_WEIGHTS = (1.0, 0.35, 0.65, 0.25)

COS_SCALE = 20.0
CE_TEMP = 2.0
W_CE_KL = 0.45
W_DENSE = 0.30
W_INFONCE = 0.25

EPOCHS_12L = int(os.environ.get("EPOCHS_12L", "3"))
EPOCHS_6L = int(os.environ.get("EPOCHS_6L", "4"))
LR_12L = float(os.environ.get("LR_12L", "2.5e-5"))
LR_6L = float(os.environ.get("LR_6L", "4.0e-5"))
WARMUP_RATIO = 0.06
WEIGHT_DECAY = 0.01
EFFECTIVE_BATCH_GROUPS = int(os.environ.get("EFFECTIVE_BATCH_GROUPS", "32"))
SIX_LAYER_INDICES = (0, 2, 4, 6, 8, 10)


def ensure_deps() -> None:
    if os.environ.get("STEP3_SKIP_PIP") == "1":
        return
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
            "onnx==1.21.0",
            "onnxruntime-gpu==1.24.4",
            "tqdm",
        ]
    )


def hf_api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ.get("HF_TOKEN") or None)


def hf_download_dataset_file(remote_path: str, local_path: Path) -> Path:
    if local_path.is_file() and local_path.stat().st_size > 0:
        return local_path
    from huggingface_hub import hf_hub_download

    local_path.parent.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(
        repo_id=HF_DATASET_REPO,
        filename=remote_path,
        repo_type="dataset",
        token=os.environ.get("HF_TOKEN") or None,
    )
    local_path.write_bytes(Path(cached).read_bytes())
    return local_path


def read_jsonl_gz(path: Path) -> list[dict]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-12)


def distinct_files(indices, chunks: list[dict], defining_file: str | None = None) -> list[str]:
    seen = {defining_file} if defining_file else set()
    out = []
    for idx in indices:
        fp = chunks[int(idx)]["file_path"]
        if fp not in seen:
            seen.add(fp)
            out.append(fp)
    return out


def eval_on_dev_bundle(model, tok, dev_bundle: list[dict], *, dims=(768, 384), batch_size: int = 16) -> dict:
    """Evaluate PyTorch Jina student on the 8 public Dev repos across Matryoshka dims."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    model.eval()

    def run_sub(batch: list[str]) -> np.ndarray:
        enc = tok(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        enc = {k: v.cuda(non_blocking=True) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model(**enc).last_hidden_state
        pooled = mean_pool(h, enc["attention_mask"])
        return pooled.cpu().numpy().astype(np.float32)

    def encode_raw(texts: list[str]) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        outs = []
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                idxs = order[start : start + batch_size]
                batch = [texts[i] for i in idxs]
                try:
                    outs.append(run_sub(batch))
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    sub = max(1, len(batch) // 4)
                    for s in range(0, len(batch), sub):
                        outs.append(run_sub(batch[s : s + sub]))
        stacked = np.concatenate(outs, axis=0)
        restored = np.empty_like(stacked)
        for pos, orig_idx in enumerate(order):
            restored[orig_idx] = stacked[pos]
        return restored

    per_dim_recs: dict[int, list[dict]] = {d: [] for d in dims}
    per_dim_by_repo: dict[int, dict[str, dict]] = {d: {} for d in dims}

    for repo in dev_bundle:
        chunks = repo["chunks"]
        cases = repo["cases"]
        doc_raw = encode_raw([c["raw"] for c in chunks])
        q_raw = encode_raw([c["query"] for c in cases])

        for d in dims:
            d_vec = doc_raw[:, :d]
            d_vec = d_vec / np.maximum(np.linalg.norm(d_vec, axis=1, keepdims=True), 1e-12)
            q_vec = q_raw[:, :d]
            q_vec = q_vec / np.maximum(np.linalg.norm(q_vec, axis=1, keepdims=True), 1e-12)
            sims = q_vec @ d_vec.T

            repo_recs = []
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
                for win in (50, 100):
                    wf = set(distinct_files(top_idx[: min(win, len(top_idx))], chunks, def_file))
                    rec[f"pool_r@{win}"] = len(exp & wf) / len(exp)
                    rec[f"pool_miss@{win}"] = 0.0 if (exp & wf) else 1.0
                repo_recs.append(rec)
                per_dim_recs[d].append(rec)

            per_dim_by_repo[d][repo["key"]] = {
                k: round(sum(r[k] for r in repo_recs) / len(repo_recs), 4) for k in repo_recs[0]
            }

    out: dict[str, dict] = {}
    for d in dims:
        recs = per_dim_recs[d]
        ov = {k: round(sum(r[k] for r in recs) / len(recs), 4) for k in recs[0]}
        ov["selection_score"] = round(
            0.5 * ov["pool_r@50"] + 0.3 * ov["dense_r@10"] + 0.2 * ov["dense_mrr@10"], 5
        )
        out[str(d)] = {"overall": ov, "by_repo": per_dim_by_repo[d]}
    return out


def prepare_group_sample(group: dict, chunk_text_map: dict[tuple[str, int], str], k: int, rng: random.Random) -> dict | None:
    """Select `k` candidates with candidate 0 guaranteed to be the top teacher-scored positive."""
    rid = group["repo_id"]
    cands = group["candidates"]
    positives = [c for c in cands if c.get("is_expected_file")]
    negatives = [c for c in cands if not c.get("is_expected_file")]
    if not positives or not negatives:
        return None

    # Rank expected chunks by combined teacher relevance so candidate 0 is cleanest gold chunk.
    positives.sort(
        key=lambda c: float(c.get("qwen_rerank_logit", 0.0)) + 8.0 * float(c.get("qwen_emb_sim", 0.0)),
        reverse=True,
    )
    best_pos = positives[0]

    # Sort negatives by hardness (high Jina baseline mistake OR high cross-encoder score).
    negatives.sort(
        key=lambda c: max(float(c.get("jina_base_sim", 0.0)) * 10.0, float(c.get("qwen_rerank_logit", -10.0))),
        reverse=True,
    )

    picked = [best_pos]
    used_idx = {int(best_pos["chunk_idx"])}

    # Include up to 1 secondary positive if available (masked in InfoNCE, supervised in KL).
    for c in positives[1:2]:
        if len(picked) < k and int(c["chunk_idx"]) not in used_idx:
            picked.append(c)
            used_idx.add(int(c["chunk_idx"]))

    # Keep top-5 hardest negatives deterministically, then sample from the rest for diversity.
    hard_keep = min(5, len(negatives))
    for c in negatives[:hard_keep]:
        if len(picked) < k and int(c["chunk_idx"]) not in used_idx:
            picked.append(c)
            used_idx.add(int(c["chunk_idx"]))

    rem = [c for c in negatives[hard_keep:] if int(c["chunk_idx"]) not in used_idx]
    rng.shuffle(rem)
    for c in rem:
        if len(picked) >= k:
            break
        picked.append(c)
        used_idx.add(int(c["chunk_idx"]))

    if len(picked) < 4:
        return None
    # Pad cleanly to exact k by repeating tail negative (rare, only on tiny files) so tensor shapes stay rectangular.
    while len(picked) < k:
        picked.append(picked[-1])

    docs = [chunk_text_map[(rid, int(c["chunk_idx"]))] for c in picked]
    return {
        "repo_id": rid,
        "query": group["query"],
        "expected_files": set(group.get("expected_files") or []),
        "docs": docs,
        "file_paths": [c["file_path"] for c in picked],
        "is_expected": [bool(c.get("is_expected_file")) for c in picked],
        "qwen_emb_sim": [float(c["qwen_emb_sim"]) for c in picked],
        "qwen_rerank_logit": [float(c["qwen_rerank_logit"]) for c in picked],
    }


def compute_mrl_dual_teacher_loss(q_raw, p_raw, batch_samples: list[dict]):
    import torch
    import torch.nn.functional as F

    bsz = len(batch_samples)
    k = len(batch_samples[0]["docs"])
    device = q_raw.device

    t_ce = torch.tensor([s["qwen_rerank_logit"] for s in batch_samples], dtype=torch.float32, device=device)
    t_dense = torch.tensor([s["qwen_emb_sim"] for s in batch_samples], dtype=torch.float32, device=device)

    # Precompute false-negative mask over the B x (B*K) in-batch similarity matrix.
    # Target for query i is column i*K + 0 (best positive).
    fn_mask = torch.zeros((bsz, bsz * k), dtype=torch.bool, device=device)
    all_keys = [
        (s["repo_id"], fp)
        for s in batch_samples
        for fp in s["file_paths"]
    ]
    for i, s in enumerate(batch_samples):
        rid = s["repo_id"]
        exp_files = s["expected_files"]
        pos_qwen = s["qwen_emb_sim"][0]
        pos_ce = s["qwen_rerank_logit"][0]
        target_col = i * k
        # Mask same-repo expected files across the whole batch (except target_col itself).
        for col, (c_rid, c_fp) in enumerate(all_keys):
            if col == target_col:
                continue
            if c_rid == rid and c_fp in exp_files:
                fn_mask[i, col] = True
        # Mask intra-group candidates that either teacher rates nearly as high as the gold positive.
        for j in range(1, k):
            if (
                s["is_expected"][j]
                or s["qwen_emb_sim"][j] > pos_qwen - 0.02
                or s["qwen_rerank_logit"][j] > pos_ce - 0.5
            ):
                fn_mask[i, i * k + j] = True

    targets = torch.arange(bsz, device=device, dtype=torch.long) * k
    p_ce_teacher = F.softmax(t_ce / CE_TEMP, dim=-1)
    p_dense_teacher = F.softmax(t_dense * COS_SCALE, dim=-1)
    t_dense_diff = t_dense.unsqueeze(2) - t_dense.unsqueeze(1)

    total_loss = q_raw.new_zeros(())
    weight_sum = sum(MRL_WEIGHTS)
    stats = {"ce_kl": 0.0, "dense": 0.0, "infonce": 0.0}

    p_reshaped = p_raw.view(bsz, k, -1)
    for dim, w in zip(MRL_DIMS, MRL_WEIGHTS):
        q_d = F.normalize(q_raw[:, :dim], p=2, dim=-1)
        p_d = F.normalize(p_reshaped[:, :, :dim], p=2, dim=-1)

        s_group = (q_d.unsqueeze(1) * p_d).sum(dim=-1)  # [B, K]
        s_group_scaled = s_group * COS_SCALE

        ce_kl = F.kl_div(F.log_softmax(s_group_scaled, dim=-1), p_ce_teacher, reduction="batchmean")

        dense_kl = F.kl_div(F.log_softmax(s_group_scaled, dim=-1), p_dense_teacher, reduction="batchmean")
        s_diff = s_group.unsqueeze(2) - s_group.unsqueeze(1)
        dense_mmse = F.mse_loss(s_diff, t_dense_diff) * COS_SCALE
        dense_loss = 0.7 * dense_kl + 0.3 * dense_mmse

        s_all = (q_d @ p_d.reshape(bsz * k, dim).T) * COS_SCALE
        s_all = s_all.masked_fill(fn_mask, -1e4)
        infonce = F.cross_entropy(s_all, targets)

        dim_loss = W_CE_KL * ce_kl + W_DENSE * dense_loss + W_INFONCE * infonce
        norm_w = w / weight_sum
        total_loss = total_loss + norm_w * dim_loss
        stats["ce_kl"] += norm_w * float(ce_kl.item())
        stats["dense"] += norm_w * float(dense_loss.item())
        stats["infonce"] += norm_w * float(infonce.item())

    return total_loss, stats


def benchmark_onnx_cuda_throughput(onnx_fp16_path: Path, tok, dev_bundle: list[dict], batch_size: int = 64) -> float:
    import numpy as np
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    sess = ort.InferenceSession(str(onnx_fp16_path), providers=["CUDAExecutionProvider"])
    texts = [c["raw"] for repo in dev_bundle for c in repo["chunks"]][:1024]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    batches = []
    for start in range(0, len(order), batch_size):
        b_texts = [texts[i] for i in order[start : start + batch_size]]
        enc = tok(b_texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="np")
        batches.append(
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            }
        )
    # Warmup
    sess.run(None, batches[0])
    t0 = time.perf_counter()
    for feed in batches:
        sess.run(None, feed)
    dt = time.perf_counter() - t0
    return round(len(texts) / max(dt, 1e-6), 1)


def push_staging_repo(export_dir: Path, repo_name: str, summary_card: str) -> str:
    api = hf_api()
    repo_id = f"{HF_OWNER}/{repo_name}"
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    (export_dir / "README.md").write_text(summary_card, encoding="utf-8")
    commit = api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload Step 3 staging ONNX export ({repo_name})",
    )
    rev = getattr(commit, "oid", None) or api.model_info(repo_id).sha
    print(f"[HF] Pushed private staging repo {repo_id} @ {rev}", flush=True)
    return str(rev)


def train_arm(
    arm_name: str,
    model,
    tok,
    scored_groups: list[dict],
    chunk_text_map: dict[tuple[str, int], str],
    dev_bundle: list[dict],
    *,
    epochs: int,
    lr: float,
    batch_groups: int,
    grad_accum: int,
    micro_bs: int,
    eval_bs: int,
    save_dir: Path,
) -> dict:
    import numpy as np
    import torch
    from transformers import get_cosine_schedule_with_warmup

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    model = model.cuda()
    try:
        model.gradient_checkpointing_enable()
        print(f"[{arm_name}] gradient checkpointing enabled", flush=True)
    except Exception as exc:
        print(f"[{arm_name}] gradient checkpointing unavailable ({exc}); using standard BF16", flush=True)

    history: list[dict] = []
    e0 = eval_on_dev_bundle(model, tok, dev_bundle, dims=(768, 384), batch_size=eval_bs)
    history.append({"epoch": 0.0, "dev": e0})
    print(
        f"[{arm_name}] epoch 0.0 | 768d: r@10={e0['768']['overall']['dense_r@10']:.4f} "
        f"mrr={e0['768']['overall']['dense_mrr@10']:.4f} pool50={e0['768']['overall']['pool_r@50']:.4f} "
        f"sel={e0['768']['overall']['selection_score']:.4f} | "
        f"384d: r@10={e0['384']['overall']['dense_r@10']:.4f} pool50={e0['384']['overall']['pool_r@50']:.4f}",
        flush=True,
    )

    best_sel = e0["768"]["overall"]["selection_score"]
    best_epoch = 0.0
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(scored_groups) / batch_groups)
    opt_steps_total = math.ceil(steps_per_epoch * epochs / grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(opt_steps_total * WARMUP_RATIO),
        num_training_steps=opt_steps_total,
    )

    def encode_in_chunks(texts: list[str], chunk_bs: int):
        """Tokenize & encode each micro-batch independently so short docs aren't padded to outlier lengths."""
        parts = []
        for s in range(0, len(texts), chunk_bs):
            sub_texts = texts[s : s + chunk_bs]
            enc = tok(sub_texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            enc = {k: v.cuda(non_blocking=True) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            out = model(**enc)
            parts.append(mean_pool(out.last_hidden_state, enc["attention_mask"]))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def maybe_save(tag: float, avg_loss: float, comp: dict) -> None:
        nonlocal best_sel, best_epoch
        dev_res = eval_on_dev_bundle(model, tok, dev_bundle, dims=(768, 384), batch_size=eval_bs)
        sel = dev_res["768"]["overall"]["selection_score"]
        history.append({"epoch": tag, "train_loss": round(avg_loss, 5), "loss_parts": comp, "dev": dev_res})
        print(
            f"[{arm_name}] epoch {tag:.1f}/{epochs} | loss={avg_loss:.4f} "
            f"(ce={comp['ce_kl']:.3f} d8b={comp['dense']:.3f} nce={comp['infonce']:.3f}) | "
            f"768d: r@10={dev_res['768']['overall']['dense_r@10']:.4f} "
            f"mrr={dev_res['768']['overall']['dense_mrr@10']:.4f} "
            f"pool50={dev_res['768']['overall']['pool_r@50']:.4f} sel={sel:.4f} | "
            f"384d: r@10={dev_res['384']['overall']['dense_r@10']:.4f} "
            f"pool50={dev_res['384']['overall']['pool_r@50']:.4f}",
            flush=True,
        )
        if sel > best_sel:
            best_sel = sel
            best_epoch = tag
            model.save_pretrained(save_dir)
            tok.save_pretrained(save_dir)
            print(f"  -> new best {arm_name} checkpoint saved (epoch {tag:.1f}, sel={sel:.4f})", flush=True)
        model.train()

    for epoch in range(1, epochs + 1):
        rng = random.Random(SEED + epoch * 997)
        samples = []
        for g in scored_groups:
            s = prepare_group_sample(g, chunk_text_map, GROUP_K, rng)
            if s is not None:
                samples.append(s)
        rng.shuffle(samples)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        n_batches = math.ceil(len(samples) / batch_groups)
        half_batch = max(1, n_batches // 2)
        running_loss = 0.0
        running_parts = {"ce_kl": 0.0, "dense": 0.0, "infonce": 0.0}
        t_ep = time.perf_counter()
        last_hb = t_ep

        for b_idx in range(n_batches):
            batch = samples[b_idx * batch_groups : (b_idx + 1) * batch_groups]
            if len(batch) < 2:
                continue
            queries = [s["query"] for s in batch]
            docs = [d for s in batch for d in s["docs"]]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_raw = encode_in_chunks(queries, chunk_bs=max(16, micro_bs))
                p_raw = encode_in_chunks(docs, chunk_bs=micro_bs)
                loss, parts = compute_mrl_dual_teacher_loss(q_raw, p_raw, batch)
                scaled_loss = loss / grad_accum

            scaled_loss.backward()
            running_loss += float(loss.item())
            for k_part in running_parts:
                running_parts[k_part] += parts[k_part]

            step_num = b_idx + 1
            if step_num % grad_accum == 0 or step_num == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            now = time.perf_counter()
            if now - last_hb >= 120.0:
                print(
                    f"  [hb-{arm_name}] ep {epoch} batch {step_num}/{n_batches} "
                    f"loss={running_loss/step_num:.4f} ({step_num/max(now-t_ep,1e-6):.2f} b/s)",
                    flush=True,
                )
                last_hb = now

            if step_num == half_batch:
                avg_parts = {k_part: round(v / step_num, 4) for k_part, v in running_parts.items()}
                maybe_save(epoch - 0.5, running_loss / step_num, avg_parts)

        avg_parts = {k_part: round(v / max(1, n_batches), 4) for k_part, v in running_parts.items()}
        print(f"[{arm_name}] epoch {epoch} trained in {time.perf_counter() - t_ep:.1f}s", flush=True)
        maybe_save(float(epoch), running_loss / max(1, n_batches), avg_parts)

    return {
        "arm": arm_name,
        "best_epoch": best_epoch,
        "best_selection_score": best_sel,
        "history": history,
    }


def export_and_stage(
    arm_name: str,
    pt_dir: Path,
    layers: int,
    dev_bundle: list[dict],
    train_info: dict,
) -> dict:
    import torch
    from transformers import AutoModel, AutoTokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from export_jina_onnx import export_jina_state_dict, verify_onnx_parity

    tok = AutoTokenizer.from_pretrained(str(pt_dir))
    pt_model = AutoModel.from_pretrained(str(pt_dir), trust_remote_code=True).eval().cuda()

    # Confirm exact final best-checkpoint Dev metrics before exporting.
    best_dev = eval_on_dev_bundle(pt_model, tok, dev_bundle, dims=(768, 384))
    sd = pt_model.state_dict()
    exports: dict[str, dict] = {}

    for dim, suffix in ((768, ""), (384, "-384d")):
        repo_name = f"codesage-embed-jina-v2-{arm_name}{suffix}-staging"
        out_dir = WORK_DIR / "exports" / f"{arm_name}_{dim}d"
        info = export_jina_state_dict(sd, out_dir, layers=layers, output_dim=dim)
        parity = verify_onnx_parity(pt_model, tok, out_dir, output_dim=dim, check_cuda=True)
        ch_per_sec = benchmark_onnx_cuda_throughput(
            out_dir / "onnx" / "model_cuda_fp16.onnx", tok, dev_bundle
        )
        info["parity"] = parity
        info["colab_cuda_fp16_chunks_per_sec"] = ch_per_sec
        info["dev_metrics"] = best_dev[str(dim)]
        info["train_summary"] = {
            "arm": arm_name,
            "layers": layers,
            "output_dim": dim,
            "best_epoch": train_info["best_epoch"],
            "best_selection_score": train_info["best_selection_score"],
            "base_model": BASE_MODEL,
            "base_revision": BASE_REV,
        }
        (out_dir / "distill_manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

        ov = best_dev[str(dim)]["overall"]
        card = (
            f"---\nlicense: apache-2.0\n---\n\n"
            f"# {repo_name} (private staging)\n\n"
            f"Distilled {layers}-layer Jina v2 code embedder ({dim}d MRL, Apache-2.0).\n"
            f"- Dev dense r@10: `{ov['dense_r@10']}` | MRR: `{ov['dense_mrr@10']}` | pool r@50: `{ov['pool_r@50']}`\n"
            f"- Parity: FP32 max diff `{parity['fp32_max_abs_diff']:.2e}`, FP16 min cosine `{parity['fp16_min_cosine']:.6f}`\n"
            f"- Colab CUDA FP16 speed: `{ch_per_sec} chunks/s`\n"
        )
        rev = push_staging_repo(out_dir, repo_name, card)
        info["hf_repo"] = f"{HF_OWNER}/{repo_name}"
        info["hf_revision"] = rev
        exports[str(dim)] = info
        print(
            f"[EXPORT {arm_name}-{dim}d] fp32_diff={parity['fp32_max_abs_diff']:.2e} "
            f"fp16_cos={parity['fp16_min_cosine']:.6f} speed={ch_per_sec} ch/s -> {repo_name}@{rev[:10]}",
            flush=True,
        )

    del pt_model
    gc.collect()
    torch.cuda.empty_cache()
    return exports


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", default="all", choices=("all", "12l", "6l"))
    args = ap.parse_args(argv)

    ensure_deps()
    import torch
    import torch.nn as nn
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required")

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    batch_groups = 16 if vram_gb >= 65.0 else (8 if vram_gb >= 35.0 else 4)
    micro_bs = 32 if vram_gb >= 65.0 else (16 if vram_gb >= 35.0 else 8)
    eval_bs = 64 if vram_gb >= 65.0 else (32 if vram_gb >= 35.0 else 16)
    grad_accum = max(1, EFFECTIVE_BATCH_GROUPS // batch_groups)
    print(
        f"[Stage 2] GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB) | "
        f"batch_groups={batch_groups} micro_bs={micro_bs} eval_bs={eval_bs} grad_accum={grad_accum} (eff={batch_groups*grad_accum}) "
        f"group_k={GROUP_K} max_len={MAX_LEN}",
        flush=True,
    )

    chunks_path = hf_download_dataset_file("raw/train_chunks.jsonl.gz", WORK_DIR / "raw" / "train_chunks.jsonl.gz")
    scored_path = hf_download_dataset_file("stage1/embedder_train_scored.jsonl.gz", WORK_DIR / "stage1" / "embedder_train_scored.jsonl.gz")
    dev_path = hf_download_dataset_file("raw/dev_public_bundle.json.gz", WORK_DIR / "raw" / "dev_public_bundle.json.gz")

    chunk_text_map: dict[tuple[str, int], str] = {}
    for ch in read_jsonl_gz(chunks_path):
        chunk_text_map[(ch["repo_id"], int(ch["chunk_idx"]))] = ch["content"]
    scored_groups = read_jsonl_gz(scored_path)
    with gzip.open(dev_path, "rt", encoding="utf-8") as fh:
        dev_bundle = json.load(fh)
    print(
        f"[Stage 2] Loaded {len(chunk_text_map):,} chunks, {len(scored_groups):,} scored groups, "
        f"{len(dev_bundle)} Dev repos",
        flush=True,
    )

    summary_out: dict = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(vram_gb, 1),
        "train_groups": len(scored_groups),
        "arms": {},
    }

    pt_12l_dir = WORK_DIR / "pt" / "12l_best"
    pt_6l_dir = WORK_DIR / "pt" / "6l_best"

    if args.arm in ("all", "12l"):
        tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REV)
        m12 = AutoModel.from_pretrained(BASE_MODEL, revision=BASE_REV, trust_remote_code=True)
        tr12 = train_arm(
            "12l",
            m12,
            tok,
            scored_groups,
            chunk_text_map,
            dev_bundle,
            epochs=EPOCHS_12L,
            lr=LR_12L,
            batch_groups=batch_groups,
            grad_accum=grad_accum,
            micro_bs=micro_bs,
            eval_bs=eval_bs,
            save_dir=pt_12l_dir,
        )
        del m12
        gc.collect()
        torch.cuda.empty_cache()
        ex12 = export_and_stage("12l", pt_12l_dir, 12, dev_bundle, tr12)
        # Checkpoint compact BF16 12L state_dict to private HF so 6L can always resume standalone.
        best_m12 = AutoModel.from_pretrained(str(pt_12l_dir), trust_remote_code=True)
        sd_12l_path = WORK_DIR / "pt" / "12l_best_bf16.pt"
        torch.save({k: v.to(torch.bfloat16).cpu() for k, v in best_m12.state_dict().items()}, sd_12l_path)
        del best_m12
        hf_api().upload_file(
            path_or_fileobj=str(sd_12l_path),
            path_in_repo="stage2/12l_best_bf16.pt",
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
        )
        summary_out["arms"]["12l"] = {"train": tr12, "exports": ex12}

    if args.arm in ("all", "6l"):
        if pt_12l_dir.is_dir():
            tok = AutoTokenizer.from_pretrained(str(pt_12l_dir))
            m6 = AutoModel.from_pretrained(str(pt_12l_dir), trust_remote_code=True)
        else:
            sd_12l_path = hf_download_dataset_file("stage2/12l_best_bf16.pt", WORK_DIR / "pt" / "12l_best_bf16.pt")
            tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REV)
            m6 = AutoModel.from_pretrained(BASE_MODEL, revision=BASE_REV, trust_remote_code=True)
            m6.load_state_dict({k: v.float() for k, v in torch.load(sd_12l_path, map_location="cpu").items()})
        # Strided layer initialization [0, 2, 4, 6, 8, 10] from best trained 12L student.
        m6.encoder.layer = nn.ModuleList([m6.encoder.layer[i] for i in SIX_LAYER_INDICES])
        m6.config.num_hidden_layers = len(SIX_LAYER_INDICES)
        tr6 = train_arm(
            "6l",
            m6,
            tok,
            scored_groups,
            chunk_text_map,
            dev_bundle,
            epochs=EPOCHS_6L,
            lr=LR_6L,
            batch_groups=batch_groups,
            grad_accum=grad_accum,
            micro_bs=micro_bs,
            eval_bs=eval_bs,
            save_dir=pt_6l_dir,
        )
        del m6
        gc.collect()
        torch.cuda.empty_cache()
        ex6 = export_and_stage("6l", pt_6l_dir, 6, dev_bundle, tr6)
        summary_out["arms"]["6l"] = {"train": tr6, "exports": ex6}

    summary_path = WORK_DIR / "stage2_training_summary.json"
    summary_path.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    hf_api().upload_file(
        path_or_fileobj=str(summary_path),
        path_in_repo="stage2/training_summary.json",
        repo_id=HF_DATASET_REPO,
        repo_type="dataset",
    )
    print(f"[Stage 2] ALL DONE. Summary uploaded to {HF_DATASET_REPO}/stage2/training_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
