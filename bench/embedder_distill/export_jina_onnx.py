#!/usr/bin/env python3
"""Deterministic ONNX FP32 + fused CUDA FP16 exporter for fine-tuned Jina v2 embedders.

Instead of relying on fragile `torch.onnx.export` over Jina's custom ALiBi + QK-LayerNorm
remote code, this module transplants trained PyTorch `state_dict` tensors directly into
the pinned, SHA-256-verified upstream `jinaai/jina-embeddings-v2-base-code` ONNX graph
(where every one of the 256 initializers maps 1-to-1 to the PyTorch encoder weights),
supports depth truncation (e.g. 12-layer or 6-layer speed variant) and Matryoshka output
truncation (`output_dim` in {768, 512, 384, 256}), and applies the exact fused CUDA FP16
graph rewrites from `scripts/derive-jina-onnx.py`.

Usage:
    python3 bench/embedder_distill/export_jina_onnx.py \
        --pt-dir /path/to/checkpoint \
        --out-dir /path/to/export \
        --layers 12 \
        --output-dim 768
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

UPSTREAM = "jinaai/jina-embeddings-v2-base-code"
REVISION = "516f4baf13dec4ddddda8631e019b5737c8bc250"
UPSTREAM_SHA256 = {
    "tokenizer.json": "b01c78a902aa4facb2f47f95449f48e2f7bbfea5d2472ee2f6ce92323c6f86e5",  # gitleaks:allow
    "onnx/model.onnx": "63363fc178428b74620c6f3780cbc7191883fa5c7f84c0945c45eb5c4256733b",
}
UPSTREAM_LAYERS = 12
HEADS = 12
HIDDEN = 768
MLP_GATED_DIM = 6144
MASK_FILL = -10000.0

MATMUL_SUFFIX_TO_PT_KEY = {
    "/attention/self/query/MatMul": "attention.self.query.weight",
    "/attention/self/key/MatMul": "attention.self.key.weight",
    "/attention/self/value/MatMul": "attention.self.value.weight",
    "/attention/output/dense/MatMul": "attention.output.dense.weight",
    "/mlp/up_gated_layer/MatMul": "mlp.up_gated_layer.weight",
    "/mlp/down_layer/MatMul": "mlp.down_layer.weight",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_upstream(name: str) -> Path:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(UPSTREAM, name, revision=REVISION))
    got = sha256_file(path)
    expected = UPSTREAM_SHA256[name]
    if got != expected:
        raise RuntimeError(f"{name}: sha256 {got} does not match pinned {expected}")
    return path


def _const(name: str, value: float) -> onnx.NodeProto:
    return helper.make_node(
        "Constant",
        [],
        [name],
        value=numpy_helper.from_array(np.array(value, np.float32)),
    )


def prune_and_sort(model: onnx.ModelProto) -> None:
    g = model.graph
    while True:
        used = {o.name for o in g.output}
        for n in g.node:
            used.update(n.input)
        dead = [n for n in g.node if not any(o in used for o in n.output)]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    used_inits = {inp for n in g.node for inp in n.input}
    keep_inits = [t for t in g.initializer if t.name in used_inits]
    del g.initializer[:]
    g.initializer.extend(keep_inits)

    ready = {i.name for i in g.input} | {t.name for t in g.initializer} | {""}
    pending, ordered = list(g.node), []
    while pending:
        rest = []
        for n in pending:
            if all(i in ready for i in n.input):
                ordered.append(n)
                ready.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(pending):
            raise RuntimeError("graph has unresolvable inputs after rewriting")
        pending = rest
    del g.node[:]
    g.node.extend(ordered)
    onnx.checker.check_model(model)


def truncate_encoder_layers(model: onnx.ModelProto, layers: int) -> None:
    """Truncate the 12-layer Jina encoder graph to `layers` (1..12) by rewiring output[0]."""
    if not (1 <= layers <= UPSTREAM_LAYERS):
        raise ValueError(f"layers must be in 1..{UPSTREAM_LAYERS}, got {layers}")
    if layers == UPSTREAM_LAYERS:
        return
    g = model.graph
    target_node = f"/encoder/layer.{layers - 1}/layer_norm_2/Add_1"
    matches = [n for n in g.node if n.name == target_node]
    if len(matches) != 1:
        raise RuntimeError(f"expected one node named {target_node}, found {len(matches)}")
    target_tensor = matches[0].output[0]
    g.output[0].name = target_tensor
    prune_and_sort(model)


def normalize_state_dict(state_dict: dict[str, Any]) -> dict[str, np.ndarray]:
    """Convert a PyTorch or numpy state_dict into float32 numpy arrays with clean keys."""
    out: dict[str, np.ndarray] = {}
    for key, val in state_dict.items():
        clean = key
        for prefix in ("module.", "model.", "encoder_model."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        if hasattr(val, "detach"):
            arr = val.detach().float().cpu().numpy()
        else:
            arr = np.asarray(val, dtype=np.float32)
        out[clean] = np.ascontiguousarray(arr, dtype=np.float32)
    return out


def transplant_weights(
    model: onnx.ModelProto,
    state_dict: dict[str, Any],
    *,
    layers: int = UPSTREAM_LAYERS,
) -> dict[str, int]:
    """Transplant all encoder weights from `state_dict` into the ONNX graph.

    Truncates to `layers` first (if < 12), then verifies that 100% of remaining
    initializers in the graph are updated from `state_dict`.
    """
    truncate_encoder_layers(model, layers)
    sd = normalize_state_dict(state_dict)
    g = model.graph
    inits = {t.name: t for t in g.initializer}

    matmul_init_to_pt: dict[str, str] = {}
    for n in g.node:
        if n.op_type != "MatMul":
            continue
        for i in range(layers):
            prefix = f"/encoder/layer.{i}"
            if not n.name.startswith(prefix + "/"):
                continue
            suffix = n.name[len(prefix) :]
            pt_suffix = MATMUL_SUFFIX_TO_PT_KEY.get(suffix)
            if pt_suffix is None:
                continue
            w_inits = [inp for inp in n.input if inp in inits]
            if len(w_inits) != 1:
                raise RuntimeError(f"expected 1 weight initializer on {n.name}, found {w_inits}")
            matmul_init_to_pt[w_inits[0]] = f"encoder.layer.{i}.{pt_suffix}"

    expected_matmuls = layers * len(MATMUL_SUFFIX_TO_PT_KEY)
    if len(matmul_init_to_pt) != expected_matmuls:
        raise RuntimeError(
            f"mapped {len(matmul_init_to_pt)} MatMul weights, expected {expected_matmuls} for {layers} layers"
        )

    direct_count = 0
    transposed_count = 0
    unmapped: list[str] = []

    for init_name, init_proto in inits.items():
        expected_shape = tuple(init_proto.dims)
        if init_name in matmul_init_to_pt:
            pt_key = matmul_init_to_pt[init_name]
            if pt_key not in sd:
                raise KeyError(f"missing MatMul weight {pt_key!r} in state_dict")
            arr = np.ascontiguousarray(sd[pt_key].T, dtype=np.float32)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"shape mismatch for {pt_key}.T -> {init_name}: got {arr.shape}, expected {expected_shape}"
                )
            init_proto.CopyFrom(numpy_helper.from_array(arr, init_name))
            transposed_count += 1
        elif init_name in sd:
            arr = sd[init_name]
            if arr.shape != expected_shape:
                raise ValueError(
                    f"shape mismatch for {init_name}: got {arr.shape}, expected {expected_shape}"
                )
            init_proto.CopyFrom(numpy_helper.from_array(arr, init_name))
            direct_count += 1
        else:
            unmapped.append(init_name)

    if unmapped:
        raise RuntimeError(
            f"refusing export with {len(unmapped)} unmapped ONNX initializer(s): {unmapped[:8]}"
        )

    return {
        "total_initializers": len(inits),
        "direct_copied": direct_count,
        "transposed_matmul": transposed_count,
    }


def fold_token_type_embeddings(model: onnx.ModelProto) -> None:
    """Fold constant zero token_type_embeddings[0] into word_embeddings.weight."""
    g = model.graph
    inits = {t.name: t for t in g.initializer}
    consts = {
        n.output[0]: numpy_helper.to_array(a.t)
        for n in g.node
        if n.op_type == "Constant"
        for a in n.attribute
        if a.name == "value"
    }
    zeros_table = consts.get("onnx::Slice_268")
    if zeros_table is None or not np.all(zeros_table == 0):
        raise RuntimeError("expected all-zero token_type_ids table onnx::Slice_268 before folding")
    w_emb = numpy_helper.to_array(inits["embeddings.word_embeddings.weight"]).copy()
    tt_emb = numpy_helper.to_array(inits["embeddings.token_type_embeddings.weight"])
    w_emb += tt_emb[0:1, :]
    inits["embeddings.word_embeddings.weight"].CopyFrom(
        numpy_helper.from_array(w_emb, "embeddings.word_embeddings.weight")
    )
    rewired = 0
    for n in g.node:
        for idx, inp in enumerate(n.input):
            if inp == "/embeddings/Add_output_0":
                n.input[idx] = "/embeddings/word_embeddings/Gather_output_0"
                rewired += 1
    if rewired == 0:
        raise RuntimeError("failed to rewire /embeddings/Add_output_0 consumers")


def fuse_attention(model: onnx.ModelProto, *, layers: int = UPSTREAM_LAYERS) -> None:
    g = model.graph
    nodes = [
        helper.make_node("Cast", ["attention_mask"], ["mha_mask_f"], to=TensorProto.FLOAT),
        _const("mha_one", 1.0),
        _const("mha_fill", MASK_FILL),
        helper.make_node("Sub", ["mha_one", "mha_mask_f"], ["mha_pad"]),
        helper.make_node("Mul", ["mha_pad", "mha_fill"], ["mha_pad_bias"]),
        helper.make_node("Unsqueeze", ["mha_pad_bias"], ["mha_pad_bias4"], axes=[1, 2]),
        helper.make_node("Add", ["/encoder/Cast_2_output_0", "mha_pad_bias4"], ["mha_bias"]),
    ]
    for i in range(layers):
        p = f"/encoder/layer.{i}/attention/self/"
        context = p + "Reshape_3_output_0"
        producers = [n for n in g.node if context in n.output]
        if len(producers) != 1:
            raise RuntimeError(f"layer {i}: expected one producer of {context}, found {len(producers)}")
        g.node.remove(producers[0])
        nodes.append(
            helper.make_node(
                "MultiHeadAttention",
                [
                    p + "layer_norm_q/Add_1_output_0",
                    p + "layer_norm_k/Add_1_output_0",
                    p + "value/Add_output_0",
                    "",
                    "",
                    "mha_bias",
                ],
                [context],
                domain="com.microsoft",
                num_heads=HEADS,
                name=f"MultiHeadAttention_{i}",
            )
        )
    g.node.extend(nodes)
    if not any(o.domain == "com.microsoft" for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))


def fuse_bias_split_gelu(model: onnx.ModelProto, *, layers: int = UPSTREAM_LAYERS) -> None:
    g = model.graph
    g.initializer.append(
        numpy_helper.from_array(np.zeros((MLP_GATED_DIM,), dtype=np.float32), "geglu_zero_bias")
    )
    for i in range(layers):
        p = f"/encoder/layer.{i}/mlp/"
        up_out = p + "up_gated_layer/MatMul_output_0"
        mul_out = p + "Mul_output_0"
        producers = [n for n in g.node if mul_out in n.output]
        if len(producers) != 1:
            raise RuntimeError(f"layer {i}: expected one producer of {mul_out}, found {len(producers)}")
        g.node.remove(producers[0])
        g.node.append(
            helper.make_node(
                "BiasSplitGelu",
                [up_out, "geglu_zero_bias"],
                [mul_out],
                domain="com.microsoft",
                name=f"BiasSplitGelu_{i}",
            )
        )


def _split_matmul_bias(node, inits, by_out, hidden):
    if not node or node.op_type != "Add" or len(node.input) != 2:
        return None
    for bi, mi in ((0, 1), (1, 0)):
        b_name, m_name = node.input[bi], node.input[mi]
        if b_name in inits and list(inits[b_name].dims) == [hidden]:
            m_node = by_out.get(m_name)
            if m_node and m_node.op_type == "MatMul":
                return b_name, m_name
    return None


def fuse_skip_layer_norm_biases(model: onnx.ModelProto, *, layers: int = UPSTREAM_LAYERS) -> None:
    g = model.graph
    by_out = {o: n for n in g.node for o in n.output}
    inits = {t.name: t for t in g.initializer}
    consts = {
        n.output[0]: numpy_helper.to_array(a.t)
        for n in g.node
        if n.op_type == "Constant"
        for a in n.attribute
        if a.name == "value"
    }
    for i in range(layers):
        for target in (
            f"/encoder/layer.{i}/attention/output/LayerNorm/Add_1",
            f"/encoder/layer.{i}/layer_norm_2/Add_1",
        ):
            matches = [n for n in g.node if n.name == target]
            if len(matches) != 1:
                raise RuntimeError(f"expected one node named {target}, found {len(matches)}")
            ln_add = matches[0]
            ln_mul = by_out[ln_add.input[0]]
            ln_div = by_out[ln_mul.input[0]]
            ln_sub = by_out[ln_div.input[0]]
            ln_sqrt = by_out[ln_div.input[1]]
            ln_eps_add = by_out[ln_sqrt.input[0]]
            eps_name = ln_eps_add.input[1] if ln_eps_add.input[1] in consts else ln_eps_add.input[0]
            eps = float(consts[eps_name].item())
            res_add = by_out[ln_sub.input[0]]
            a0, a1 = res_add.input[0], res_add.input[1]
            p0, p1 = by_out.get(a0), by_out.get(a1)
            bias_in, inp0, inp1 = None, a0, a1
            if found := _split_matmul_bias(p0, inits, by_out, HIDDEN):
                bias_in, inp0 = found
            elif found := _split_matmul_bias(p1, inits, by_out, HIDDEN):
                bias_in, inp1 = found
            if bias_in is None:
                raise RuntimeError(f"could not locate {HIDDEN}-dim MatMul bias feeding {target}")
            g.node.remove(ln_add)
            g.node.append(
                helper.make_node(
                    "SkipLayerNormalization",
                    [inp0, inp1, ln_mul.input[1], ln_add.input[1], bias_in],
                    [ln_add.output[0]],
                    domain="com.microsoft",
                    epsilon=eps,
                    name=f"SkipLN_{target}",
                )
            )


def fold_pooling(
    model: onnx.ModelProto,
    *,
    output_dim: int = HIDDEN,
    cast_hidden_fp32: bool = False,
) -> None:
    """Append fp32 masked mean pooling, optional MRL prefix slice, and L2 normalization."""
    if not (1 <= output_dim <= HIDDEN):
        raise ValueError(f"output_dim must be in 1..{HIDDEN}, got {output_dim}")
    g = model.graph
    hidden = g.output[0].name
    g.initializer.append(numpy_helper.from_array(np.array([1e-12], dtype=np.float32), "pool_eps"))
    h_in = hidden
    if cast_hidden_fp32:
        g.node.append(helper.make_node("Cast", [hidden], ["pool_hidden_f32"], to=TensorProto.FLOAT))
        h_in = "pool_hidden_f32"

    g.node.extend(
        [
            helper.make_node("Cast", ["attention_mask"], ["pool_mask"], to=TensorProto.FLOAT),
            helper.make_node("Unsqueeze", ["pool_mask"], ["pool_mask3"], axes=[2]),
            helper.make_node("Mul", [h_in, "pool_mask3"], ["pool_masked"]),
            helper.make_node("ReduceSum", ["pool_masked"], ["pool_sum"], axes=[1], keepdims=0),
            helper.make_node("ReduceSum", ["pool_mask3"], ["pool_count"], axes=[1], keepdims=0),
            helper.make_node("Max", ["pool_count", "pool_eps"], ["pool_count_safe"]),
            helper.make_node("Div", ["pool_sum", "pool_count_safe"], ["pool_mean"]),
        ]
    )

    vec_in = "pool_mean"
    if output_dim < HIDDEN:
        g.initializer.extend(
            [
                numpy_helper.from_array(np.array([0], dtype=np.int64), "mrl_starts"),
                numpy_helper.from_array(np.array([output_dim], dtype=np.int64), "mrl_ends"),
                numpy_helper.from_array(np.array([1], dtype=np.int64), "mrl_axes"),
            ]
        )
        g.node.append(
            helper.make_node(
                "Slice",
                ["pool_mean", "mrl_starts", "mrl_ends", "mrl_axes"],
                ["pool_mrl"],
            )
        )
        vec_in = "pool_mrl"

    g.node.extend(
        [
            helper.make_node("Mul", [vec_in, vec_in], ["pool_sq"]),
            helper.make_node("ReduceSum", ["pool_sq"], ["pool_ss"], axes=[1], keepdims=1),
            helper.make_node("Sqrt", ["pool_ss"], ["pool_norm"]),
            helper.make_node("Max", ["pool_norm", "pool_eps"], ["pool_norm_safe"]),
            helper.make_node("Div", [vec_in, "pool_norm_safe"], ["sentence_embedding"]),
        ]
    )
    del g.output[:]
    g.output.append(
        helper.make_tensor_value_info("sentence_embedding", TensorProto.FLOAT, ["batch", output_dim])
    )


def export_jina_state_dict(
    state_dict: dict[str, Any],
    out_dir: Path,
    *,
    layers: int = UPSTREAM_LAYERS,
    output_dim: int = HIDDEN,
    upstream_onnx: Path | None = None,
    upstream_tokenizer: Path | None = None,
) -> dict[str, Any]:
    """Export transplanted weights to portable FP32 + fused CUDA FP16 ONNX graphs."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    out_dir = Path(out_dir)
    (out_dir / "onnx").mkdir(parents=True, exist_ok=True)

    tok_src = upstream_tokenizer or fetch_upstream("tokenizer.json")
    onnx_src = upstream_onnx or fetch_upstream("onnx/model.onnx")
    shutil.copyfile(tok_src, out_dir / "tokenizer.json")

    pooled = onnx.load(str(onnx_src))
    transplant_stats = transplant_weights(pooled, state_dict, layers=layers)
    fold_token_type_embeddings(pooled)
    fold_pooling(pooled, output_dim=output_dim, cast_hidden_fp32=False)
    prune_and_sort(pooled)
    fp32_path = out_dir / "onnx" / "model.onnx"
    onnx.save(pooled, str(fp32_path))

    fused = onnx.load(str(onnx_src))
    transplant_weights(fused, state_dict, layers=layers)
    fold_token_type_embeddings(fused)
    fuse_attention(fused, layers=layers)
    fuse_bias_split_gelu(fused, layers=layers)
    fuse_skip_layer_norm_biases(fused, layers=layers)
    prune_and_sort(fused)
    if any(n.op_type == "Softmax" for n in fused.graph.node):
        raise RuntimeError("attention fusion left a Softmax behind")
    if any(n.op_type == "Erf" for n in fused.graph.node):
        raise RuntimeError("GEGLU fusion left an Erf behind")
    mha_count = sum(1 for n in fused.graph.node if n.op_type == "MultiHeadAttention")
    geglu_count = sum(1 for n in fused.graph.node if n.op_type == "BiasSplitGelu")
    skipln_count = sum(1 for n in fused.graph.node if n.op_type == "SkipLayerNormalization")
    if mha_count != layers or geglu_count != layers or skipln_count != 2 * layers:
        raise RuntimeError(
            f"unexpected fused op counts for {layers} layers: "
            f"MHA={mha_count}, BiasSplitGelu={geglu_count}, SkipLN={skipln_count}"
        )

    fused = convert_float_to_float16(fused, keep_io_types=False)
    fold_pooling(fused, output_dim=output_dim, cast_hidden_fp32=True)
    prune_and_sort(fused)
    fp16_path = out_dir / "onnx" / "model_cuda_fp16.onnx"
    onnx.save(fused, str(fp16_path))

    return {
        "layers": layers,
        "output_dim": output_dim,
        "transplant": transplant_stats,
        "fused_ops": {
            "MultiHeadAttention": mha_count,
            "BiasSplitGelu": geglu_count,
            "SkipLayerNormalization": skipln_count,
        },
        "sha256": {
            "tokenizer.json": sha256_file(out_dir / "tokenizer.json"),
            "onnx/model.onnx": sha256_file(fp32_path),
            "onnx/model_cuda_fp16.onnx": sha256_file(fp16_path),
        },
        "bytes": {
            "onnx/model.onnx": fp32_path.stat().st_size,
            "onnx/model_cuda_fp16.onnx": fp16_path.stat().st_size,
        },
    }


def verify_onnx_parity(
    pt_model,
    tokenizer,
    out_dir: Path,
    *,
    output_dim: int = HIDDEN,
    check_cuda: bool = False,
) -> dict[str, float]:
    """Compare PyTorch mean-pool+L2 embeddings against exported FP32 (and CUDA FP16) ONNX."""
    import onnxruntime as ort
    import torch
    import torch.nn.functional as F

    texts = [
        "retry pooled HTTP connection reset on idle keepalive timeout",
        "# src/http/pool.rs\nfn acquire_conn(pool: &mut Pool) -> Option<Conn> { pool.pop() }",
        "static int zend_parse_arg_long(zval *arg, zend_long *dest) { return 1; }",
        "export async function validateSessionToken(token: string): Promise<boolean> { return !!token; }",
    ]
    enc = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    device = next(pt_model.parameters()).device
    with torch.inference_mode():
        pt_in = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        out = pt_model(**pt_in).last_hidden_state.float()
        mask = pt_in["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-12)
        if output_dim < pooled.shape[-1]:
            pooled = pooled[:, :output_dim]
        pt_emb = F.normalize(pooled, p=2, dim=-1).cpu().numpy()

    feeds = {
        "input_ids": enc["input_ids"].numpy().astype(np.int64),
        "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
    }

    fp32_sess = ort.InferenceSession(
        str(out_dir / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    fp32_emb = fp32_sess.run(None, feeds)[0]
    if fp32_emb.shape != (len(texts), output_dim):
        raise RuntimeError(f"FP32 shape mismatch: got {fp32_emb.shape}, expected {(len(texts), output_dim)}")

    fp32_max_diff = float(np.max(np.abs(pt_emb - fp32_emb)))
    fp32_min_cos = float(np.min(np.sum(pt_emb * fp32_emb, axis=1)))
    metrics: dict[str, float] = {
        "fp32_max_abs_diff": fp32_max_diff,
        "fp32_min_cosine": fp32_min_cos,
    }
    if fp32_max_diff > 1e-4 or fp32_min_cos < 0.99999:
        raise RuntimeError(f"FP32 ONNX parity failed: {metrics}")

    if check_cuda:
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        fp16_sess = ort.InferenceSession(
            str(out_dir / "onnx" / "model_cuda_fp16.onnx"),
            providers=["CUDAExecutionProvider"],
        )
        fp16_emb = fp16_sess.run(None, feeds)[0]
        if fp16_emb.shape != (len(texts), output_dim):
            raise RuntimeError(f"FP16 shape mismatch: got {fp16_emb.shape}")
        fp16_max_diff = float(np.max(np.abs(pt_emb - fp16_emb)))
        fp16_min_cos = float(np.min(np.sum(pt_emb * fp16_emb, axis=1)))
        metrics["fp16_max_abs_diff"] = fp16_max_diff
        metrics["fp16_min_cosine"] = fp16_min_cos
        if fp16_min_cos < 0.9995:
            raise RuntimeError(f"CUDA FP16 ONNX parity failed: {metrics}")

    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pt-dir", type=Path, required=True, help="PyTorch checkpoint directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output export directory")
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--output-dim", type=int, default=768)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--verify-cuda", action="store_true")
    args = ap.parse_args(argv)

    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(str(args.pt_dir), trust_remote_code=True).eval()
    info = export_jina_state_dict(
        model.state_dict(),
        args.out_dir,
        layers=args.layers,
        output_dim=args.output_dim,
    )
    if args.verify or args.verify_cuda:
        tok = AutoTokenizer.from_pretrained(str(args.pt_dir))
        info["parity"] = verify_onnx_parity(
            model, tok, args.out_dir, output_dim=args.output_dim, check_cuda=args.verify_cuda
        )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
