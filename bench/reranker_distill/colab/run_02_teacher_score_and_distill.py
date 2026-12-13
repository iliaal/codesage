#!/usr/bin/env python3
"""Colab CLI script (Step 2): teacher scoring, distillation & ONNX FP32/FP16 export.

Expects `/content/distill/train_candidates.jsonl.gz` uploaded via `colab upload`.
Writes `/content/distill/exports.tar.gz` containing both `student-raw/` and
`student-header/` (`tokenizer.json`, `onnx/model.onnx`, `onnx/model_cuda_fp16.onnx`,
and `distill_manifest.json`) for `colab download`.
Uses strictly Apache-2.0 models (`Qwen/Qwen3-Reranker-8B` on >=65GB VRAM else `4B`
-> `cross-encoder/ms-marco-MiniLM-L6-v2`).
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import inspect
import json
import math
import os
import random
import subprocess
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

WORK_DIR = Path(os.environ.get("DISTILL_WORK_DIR", "/content/distill"))
CAND_PATH = WORK_DIR / "train_candidates.jsonl.gz"
CKPT_DIR = WORK_DIR / "teacher_ckpts"
TEACHER_SCORED_PATH = Path(
    os.environ.get("TEACHER_SCORED_PATH", str(WORK_DIR / "teacher_scored.jsonl.gz"))
)
EXPORT_ARCHIVE = WORK_DIR / "exports.tar.gz"

STAGE = os.environ.get("DISTILL_STAGE", "all")  # "teacher", "distill", or "all"
STUDENT_BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"
TEACHER_MAX_LEN = 1536
STUDENT_MAX_LEN = 512

TRAIN_EPOCHS = int(os.environ.get("TRAIN_EPOCHS", "3"))
LR = float(os.environ.get("DISTILL_LR", "2e-5"))
WARMUP_RATIO = 0.08
KL_TEMP = 2.0
ALPHA_KL = 0.7
ALPHA_MARGIN_MSE = 0.3
GROUP_SIZE = 24
GRAD_ACCUM_STEPS = 4
SEED = 20261212

TASK_INSTRUCT = (
    "Given a developer code search query, judge whether the source code snippet "
    "implements or directly answers the query"
)
PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def ensure_deps() -> None:
    if os.environ.get("DISTILL_SKIP_PIP") == "1":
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
            "accelerate",
            "onnx==1.21.0",
            "onnxruntime-gpu==1.24.4",
            "scipy",
            "tqdm",
        ]
    )


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def select_group_candidates(cands: list[dict], k: int) -> list[dict]:
    if len(cands) <= k:
        return cands
    by_teacher = sorted(cands, key=lambda c: c["teacher_logit"], reverse=True)
    picked = []
    seen = set()

    def add(c: dict) -> None:
        key = (c["file_path"], c["start_line"], c["end_line"])
        if key not in seen and len(picked) < k:
            seen.add(key)
            picked.append(c)

    for c in by_teacher[: max(4, k // 3)]:
        add(c)
    for c in cands:
        if c.get("is_expected_file"):
            add(c)
    for c in cands[: k // 2]:
        add(c)
    for c in reversed(by_teacher):
        if len(picked) >= k:
            break
        add(c)
    return picked


def group_rank_metrics(groups: list[dict], scores_by_group: list[list[float]]) -> dict:
    """Compute file-level MRR@10 and Recall@10 over candidate groups."""
    n = 0
    mrr_sum = 0.0
    r10_sum = 0.0
    for g, scores in zip(groups, scores_by_group):
        expected = set(g.get("expected_files") or [])
        if not expected or not scores:
            continue
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        seen_files = []
        seen_set = set()
        for idx in order:
            fp = g["candidates"][idx]["file_path"]
            if fp not in seen_set:
                seen_set.add(fp)
                seen_files.append(fp)
                if len(seen_files) >= 10:
                    break
        n += 1
        r10_sum += len(expected.intersection(seen_files)) / len(expected)
        for rank, fp in enumerate(seen_files, start=1):
            if fp in expected:
                mrr_sum += 1.0 / rank
                break
    return {
        "n": n,
        "recall@10": round(r10_sum / max(1, n), 4),
        "mrr@10": round(mrr_sum / max(1, n), 4),
    }


def main() -> int:
    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required")
    if STAGE in ("teacher", "all") and not CAND_PATH.is_file():
        sys.exit(f"missing {CAND_PATH}; upload train_candidates.jsonl.gz first")

    ensure_deps()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch.nn.functional as F
    from onnxruntime.transformers.optimizer import optimize_model
    from scipy.stats import spearmanr
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    teacher_model = os.environ.get(
        "TEACHER_MODEL",
        "Qwen/Qwen3-Reranker-8B" if vram_gb >= 65.0 else "Qwen/Qwen3-Reranker-4B",
    )
    teacher_batch = int(
        os.environ.get("TEACHER_BATCH_SIZE", "48" if vram_gb >= 65.0 else "32")
    )
    print(
        f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB) | "
        f"stage={STAGE} | teacher={teacher_model} (batch={teacher_batch})",
        flush=True,
    )

    if STAGE in ("teacher", "all"):
        groups = []
        with gzip.open(CAND_PATH, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    groups.append(json.loads(line))
        total_pairs = sum(len(g["candidates"]) for g in groups)
        print(f"Loaded {len(groups)} query groups ({total_pairs:,} pairs)", flush=True)

        # --- Stage A: Privileged Teacher Scoring ---
        by_repo = defaultdict(list)
        for g in groups:
            by_repo[g["repo_slug"]].append(g)

        missing_repos = [
            slug
            for slug in sorted(by_repo)
            if not (CKPT_DIR / f"{slug.replace('/', '__')}.jsonl.gz").is_file()
        ]
        print(f"Teacher scoring needed for {len(missing_repos)}/{len(by_repo)} repos", flush=True)

        if missing_repos:
            t_tok = AutoTokenizer.from_pretrained(teacher_model, padding_side="left")
            if t_tok.pad_token_id is None:
                t_tok.pad_token = t_tok.eos_token
            t_model = AutoModelForCausalLM.from_pretrained(
                teacher_model,
                dtype=torch.bfloat16,
                device_map="auto",
                attn_implementation="sdpa",
            ).eval()

            tok_yes = t_tok.convert_tokens_to_ids("yes")
            tok_no = t_tok.convert_tokens_to_ids("no")
            prefix_ids = t_tok.encode(PREFIX, add_special_tokens=False)
            suffix_ids = t_tok.encode(SUFFIX, add_special_tokens=False)
            inner_budget = TEACHER_MAX_LEN - len(prefix_ids) - len(suffix_ids)
            supports_logits_to_keep = "logits_to_keep" in inspect.signature(t_model.forward).parameters

            def score_pairs_length_sorted(pairs: list[tuple[str, str]]) -> list[float]:
                formatted = [
                    f"<Instruct>: {TASK_INSTRUCT}\n\n<Query>: {q}\n\n<Document>: {d}"
                    for q, d in pairs
                ]
                enc = t_tok(
                    formatted,
                    padding=False,
                    truncation="longest_first",
                    return_attention_mask=False,
                    max_length=inner_budget,
                )["input_ids"]
                full_ids = [prefix_ids + ids + suffix_ids for ids in enc]
                order = sorted(range(len(full_ids)), key=lambda i: len(full_ids[i]))
                margins = [0.0] * len(full_ids)
                with torch.inference_mode():
                    for start in range(0, len(order), teacher_batch):
                        batch_idx = order[start : start + teacher_batch]
                        batch_inputs = t_tok.pad(
                            {"input_ids": [full_ids[i] for i in batch_idx]},
                            padding=True,
                            return_tensors="pt",
                        )
                        batch_inputs = {k: v.to(t_model.device) for k, v in batch_inputs.items()}
                        if supports_logits_to_keep:
                            logits = t_model(**batch_inputs, logits_to_keep=1).logits[:, -1, :]
                        else:
                            logits = t_model(**batch_inputs).logits[:, -1, :]
                        batch_margins = (
                            logits[:, tok_yes].float() - logits[:, tok_no].float()
                        ).cpu().tolist()
                        for orig_i, val in zip(batch_idx, batch_margins):
                            margins[orig_i] = float(val)
                return margins

            for i, slug in enumerate(missing_repos, start=1):
                repo_groups = by_repo[slug]
                flat_pairs = []
                slices = []
                for g in repo_groups:
                    s0 = len(flat_pairs)
                    for c in g["candidates"]:
                        flat_pairs.append((g["query"], c["header_content"]))
                    slices.append((s0, len(flat_pairs)))
                flat_scores = score_pairs_length_sorted(flat_pairs)
                scored = []
                for g, (s0, s1) in zip(repo_groups, slices):
                    g_copy = dict(g)
                    g_copy["candidates"] = [
                        {**c, "teacher_logit": sc}
                        for c, sc in zip(g["candidates"], flat_scores[s0:s1])
                    ]
                    scored.append(g_copy)
                ckpt_file = CKPT_DIR / f"{slug.replace('/', '__')}.jsonl.gz"
                with gzip.open(ckpt_file, "wt", encoding="utf-8") as fh:
                    for sg in scored:
                        fh.write(json.dumps(sg, ensure_ascii=True) + "\n")
                repo_teacher_metrics = group_rank_metrics(
                    scored, [[c["teacher_logit"] for c in sg["candidates"]] for sg in scored]
                )
                print(
                    f"  [teacher {i:2d}/{len(missing_repos)}] {slug:28}: "
                    f"{len(flat_pairs):6,} pairs | teacher {repo_teacher_metrics}",
                    flush=True,
                )

            del t_model
            gc.collect()
            torch.cuda.empty_cache()

        scored_groups = []
        for slug in sorted(by_repo):
            ckpt_file = CKPT_DIR / f"{slug.replace('/', '__')}.jsonl.gz"
            with gzip.open(ckpt_file, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        scored_groups.append(json.loads(line))
        with gzip.open(TEACHER_SCORED_PATH, "wt", encoding="utf-8") as fh:
            for sg in scored_groups:
                fh.write(json.dumps(sg, ensure_ascii=True) + "\n")
        print(
            f"Teacher scoring complete: {len(scored_groups)} groups saved to "
            f"{TEACHER_SCORED_PATH} ({TEACHER_SCORED_PATH.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
        if STAGE == "teacher":
            return 0
    else:
        if not TEACHER_SCORED_PATH.is_file():
            sys.exit(f"missing {TEACHER_SCORED_PATH}; run STAGE=teacher first")
        scored_groups = []
        with gzip.open(TEACHER_SCORED_PATH, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    scored_groups.append(json.loads(line))
        print(f"Loaded {len(scored_groups)} pre-scored groups from {TEACHER_SCORED_PATH}", flush=True)

    # --- Stage B: Student Distillation ---
    class RerankGroupDataset(Dataset):
        def __init__(self, items: list[dict], content_field: str, group_size: int):
            self.items = [g for g in items if len(g["candidates"]) >= 2]
            self.content_field = content_field
            self.group_size = group_size

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict:
            g = self.items[idx]
            cands = select_group_candidates(g["candidates"], self.group_size)
            return {
                "query": g["query"],
                "docs": [c[self.content_field] for c in cands],
                "teacher_logits": [float(c["teacher_logit"]) for c in cands],
            }

    def distillation_loss(s_logits: torch.Tensor, t_logits: torch.Tensor) -> torch.Tensor:
        t_probs = F.softmax(t_logits / KL_TEMP, dim=-1)
        s_log_probs = F.log_softmax(s_logits / KL_TEMP, dim=-1)
        kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (KL_TEMP**2)
        s_diff = s_logits.unsqueeze(1) - s_logits.unsqueeze(0)
        t_diff = t_logits.unsqueeze(1) - t_logits.unsqueeze(0)
        return ALPHA_KL * kl + ALPHA_MARGIN_MSE * F.mse_loss(s_diff, t_diff)

    all_slugs = sorted({g["repo_slug"] for g in scored_groups})
    val_slugs = set(all_slugs[::8]) if len(all_slugs) >= 8 else set()
    train_split = [g for g in scored_groups if g["repo_slug"] not in val_slugs]
    val_split = [g for g in scored_groups if g["repo_slug"] in val_slugs]
    teacher_val_metrics = group_rank_metrics(
        val_split, [[c["teacher_logit"] for c in g["candidates"]] for g in val_split]
    )
    print(
        f"Internal train={len(train_split)}, internal val={len(val_split)} ({sorted(val_slugs)}) | "
        f"teacher ceiling on internal val: {teacher_val_metrics}",
        flush=True,
    )

    def eval_student_on_val(model, tok, content_field: str) -> tuple[float, dict]:
        model.eval()
        val_losses = []
        all_scores = []
        with torch.inference_mode():
            for g in val_split:
                docs = [c[content_field] for c in g["candidates"]]
                t_logits = torch.tensor(
                    [float(c["teacher_logit"]) for c in g["candidates"]],
                    dtype=torch.float32,
                    device="cuda",
                )
                enc = tok(
                    [g["query"]] * len(docs),
                    docs,
                    padding=True,
                    truncation="longest_first",
                    max_length=STUDENT_MAX_LEN,
                    return_tensors="pt",
                )
                enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_logits = model(**enc).logits.squeeze(-1).float()
                val_losses.append(float(distillation_loss(s_logits, t_logits).item()))
                all_scores.append(s_logits.cpu().tolist())
        mean_val = float(np.mean(val_losses)) if val_losses else 0.0
        return mean_val, group_rank_metrics(val_split, all_scores)

    def train_and_export(arm_name: str, content_field: str) -> Path:
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

        tok = AutoTokenizer.from_pretrained(STUDENT_BASE)
        model = AutoModelForSequenceClassification.from_pretrained(
            STUDENT_BASE, num_labels=1
        ).cuda()

        e0_loss, e0_metrics = eval_student_on_val(model, tok, content_field)
        print(
            f"[{arm_name}] epoch 0 (ms-marco baseline): val_loss={e0_loss:.4f} {e0_metrics}",
            flush=True,
        )

        ds = RerankGroupDataset(train_split, content_field, GROUP_SIZE)
        loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=lambda b: b[0])
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        total_steps = math.ceil(len(loader) * TRAIN_EPOCHS / GRAD_ACCUM_STEPS)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * WARMUP_RATIO),
            num_training_steps=total_steps,
        )

        arm_dir = WORK_DIR / "models" / arm_name
        pt_dir = arm_dir / "pt"
        out_dir = arm_dir / "export"
        pt_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "onnx").mkdir(parents=True, exist_ok=True)
        best_val = float("inf")
        best_tag = "0.0"
        half_step = max(1, len(loader) // 2)

        def check_and_save(tag: str, tr_loss: float) -> None:
            nonlocal best_val, best_tag
            vl_loss, vl_metrics = eval_student_on_val(model, tok, content_field)
            print(
                f"[{arm_name}] epoch {tag}/{TRAIN_EPOCHS}: train={tr_loss:.4f} "
                f"val_loss={vl_loss:.4f} {vl_metrics}",
                flush=True,
            )
            if vl_loss <= best_val:
                best_val = vl_loss
                best_tag = tag
                model.save_pretrained(pt_dir)
                tok.save_pretrained(pt_dir)
            model.train()

        for epoch in range(1, TRAIN_EPOCHS + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running = 0.0
            for step, batch in enumerate(loader, start=1):
                enc = tok(
                    [batch["query"]] * len(batch["docs"]),
                    batch["docs"],
                    padding=True,
                    truncation="longest_first",
                    max_length=STUDENT_MAX_LEN,
                    return_tensors="pt",
                )
                enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
                t_logits = torch.tensor(batch["teacher_logits"], dtype=torch.float32, device="cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_logits = model(**enc).logits.squeeze(-1).float()
                    loss = distillation_loss(s_logits, t_logits) / GRAD_ACCUM_STEPS
                loss.backward()
                running += float(loss.item()) * GRAD_ACCUM_STEPS
                if step % GRAD_ACCUM_STEPS == 0 or step == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if step == half_step:
                    check_and_save(f"{epoch - 0.5:.1f}", running / step)

            check_and_save(f"{epoch}.0", running / max(1, len(loader)))

        print(f"[{arm_name}] selected best checkpoint from epoch {best_tag} (val_loss={best_val:.4f})", flush=True)

        # --- Stage C: ONNX FP32 + CUDA fused FP16 export & parity check ---
        tok = AutoTokenizer.from_pretrained(pt_dir)
        tok.save_pretrained(out_dir)
        assert (out_dir / "tokenizer.json").is_file()

        # Eager attention is required so ORT's BERT optimizer fuses Attention + EmbedLayerNormalization.
        cpu_model = AutoModelForSequenceClassification.from_pretrained(
            pt_dir, attn_implementation="eager"
        ).eval().cpu()
        sample = tok(
            ["retry http pool timeout", "parse json token"],
            ["def retry(): pass", "class Parser: pass"],
            padding=True,
            truncation=True,
            max_length=STUDENT_MAX_LEN,
            return_tensors="pt",
        )
        fp32_path = out_dir / "onnx" / "model.onnx"
        export_kwargs = dict(
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "token_type_ids": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"},
            },
            opset_version=14,
            do_constant_folding=True,
        )
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
        torch.onnx.export(
            cpu_model,
            (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"]),
            str(fp32_path),
            **export_kwargs,
        )
        onnx.checker.check_model(str(fp32_path))

        fused = optimize_model(
            str(fp32_path),
            model_type="bert",
            num_heads=12,
            hidden_size=384,
            opt_level=0,
            use_gpu=True,
        )
        stats = fused.get_fused_operator_statistics()
        assert stats.get("Attention") == 6 and stats.get("EmbedLayerNormalization") == 1, stats
        fused.convert_float_to_float16(keep_io_types=True)
        fp16_path = out_dir / "onnx" / "model_cuda_fp16.onnx"
        fused.save_model_to_file(str(fp16_path))

        probe = val_split[0] if val_split else train_split[0]
        test_q = [probe["query"]] * min(32, len(probe["candidates"]))
        test_d = [c[content_field] for c in probe["candidates"][: len(test_q)]]
        pt_in = tok(
            test_q,
            test_d,
            padding=True,
            truncation=True,
            max_length=STUDENT_MAX_LEN,
            return_tensors="pt",
        )
        with torch.inference_mode():
            pt_logits = cpu_model(**pt_in).logits.squeeze(-1).numpy()
        feeds = {
            "input_ids": pt_in["input_ids"].numpy().astype(np.int64),
            "attention_mask": pt_in["attention_mask"].numpy().astype(np.int64),
            "token_type_ids": pt_in["token_type_ids"].numpy().astype(np.int64),
        }
        ort_fp32 = ort.InferenceSession(
            str(fp32_path), providers=["CPUExecutionProvider"]
        ).run(None, feeds)[0].reshape(-1)
        ort_fp16 = ort.InferenceSession(
            str(fp16_path), providers=["CUDAExecutionProvider"]
        ).run(None, feeds)[0].reshape(-1)

        diff32 = float(np.max(np.abs(pt_logits - ort_fp32)))
        diff16 = float(np.max(np.abs(pt_logits - ort_fp16)))
        rho16 = float(spearmanr(pt_logits, ort_fp16).statistic)
        print(
            f"[{arm_name}] ONNX parity: fp32_diff={diff32:.2e} fp16_diff={diff16:.4f} rho={rho16:.6f}",
            flush=True,
        )
        assert diff32 < 1e-3 and rho16 > 0.995

        manifest = {
            "arm": arm_name,
            "student_base": STUDENT_BASE,
            "teacher_model": teacher_model,
            "best_epoch": best_tag,
            "best_val_loss": round(best_val, 5),
            "epoch0_baseline": e0_metrics,
            "teacher_val_ceiling": teacher_val_metrics,
            "fused_ops": stats,
            "parity": {"fp32_max_diff": diff32, "fp16_max_diff": diff16, "fp16_spearman": rho16},
            "sha256": {
                "tokenizer.json": sha256_path(out_dir / "tokenizer.json"),
                "onnx/model.onnx": sha256_path(fp32_path),
                "onnx/model_cuda_fp16.onnx": sha256_path(fp16_path),
            },
        }
        (out_dir / "distill_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return out_dir

    raw_export = train_and_export("student-raw", "content")
    header_export = train_and_export("student-header", "header_content")

    with tarfile.open(EXPORT_ARCHIVE, "w:gz") as tar:
        tar.add(raw_export, arcname="student-raw")
        tar.add(header_export, arcname="student-header")
    print(
        f"Packed both ONNX exports to {EXPORT_ARCHIVE} ({EXPORT_ARCHIVE.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
