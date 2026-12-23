#!/usr/bin/env python3
"""Derive the CUDA graph of CodeSage's 22-layer ModernBERT code reranker.

Reads the trained weights (sha256-verified) and writes:

  onnx/model_cuda_fp16.onnx  the cross-encoder with attention expressed as
                             com.microsoft MultiHeadAttention and
                             RotaryEmbedding, padding and the 128-token local
                             window passed as attention_bias, fp16 backbone
                             weights, and fp32 mean pooling and classifier.
                             Inputs are limited to 512 tokens. For the CUDA
                             execution provider only.
  tokenizer.json             copied unchanged from the weights' repository.

ONNX Runtime's transformer optimizer has no ModernBERT fusions, so an exported
graph runs every attention layer as separate MatMul, Softmax, and rotary
operators. This script builds the graph from the weights instead.

Usage: scripts/derive-modernbert-reranker-onnx.py OUT_DIR [WEIGHTS_DIR]
WEIGHTS_DIR holds model.safetensors and tokenizer.json; without it they are
downloaded from REPO.
Requires: numpy, onnx, safetensors, huggingface_hub.
The pinned hash was generated with onnx==1.21.0 and numpy==1.26.4.
"""

import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from huggingface_hub import hf_hub_download
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import load_file

REPO = "IA0x00/codesage-reranker-modernbert-l22-header"
SOURCE_SHA256 = {
    "tokenizer.json": "2aea6ff4701d063e7e029b6be695a1659f2caaa2ae4fb0e8b18285818271becd",  # gitleaks:allow (sha256 pin, not a credential)
    "model.safetensors": "51891ab1d2e4a3b26e4ca548c71ac3194a3a39e9cdce827bbf61dd50cecc0870",
}
LAYERS = 22
HEADS = 12
HEAD_DIM = 64
GLOBAL_EVERY = 3
LOCAL_REACH = 64
ROPE_THETA = {"global": 160000.0, "local": 10000.0}
NORM_EPS = 1e-5
MAX_TOKENS = 512
# Finite so that it survives fp16.
MASK_FILL = -10000.0
MS = "com.microsoft"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source(name, weights_dir):
    path = weights_dir / name if weights_dir else hf_hub_download(REPO, name)
    got = sha256(path)
    if got != SOURCE_SHA256[name]:
        sys.exit(f"{name}: sha256 {got}, expected {SOURCE_SHA256[name]}")
    return path


class Graph:
    def __init__(self):
        self.nodes = []
        self.initializers = []

    def const(self, name, array, dtype):
        array = np.ascontiguousarray(np.asarray(array).astype(dtype))
        self.initializers.append(numpy_helper.from_array(array, name))
        return name

    def op(self, op_type, inputs, outputs=None, domain="", **attributes):
        outputs = outputs or [f"{op_type}_{len(self.nodes)}"]
        self.nodes.append(helper.make_node(op_type, inputs, outputs, domain=domain, **attributes))
        return outputs[0] if len(outputs) == 1 else outputs


def add_attention_biases(g):
    """Return the attention_bias tensor of the global and of the local layers."""
    one = g.const("one", [1], np.int64)
    distance = np.abs(np.arange(MAX_TOKENS)[:, None] - np.arange(MAX_TOKENS)[None])
    windows = {
        "global": np.zeros_like(distance, dtype=np.float32),
        "local": np.where(distance <= LOCAL_REACH, 0.0, MASK_FILL),
    }
    length = g.op("Gather", [g.op("Shape", ["input_ids"]), one], axis=0)
    ends = g.op("Concat", [length, length], axis=0)
    starts = g.const("window_starts", [0, 0], np.int64)
    axes = g.const("window_axes", [2, 3], np.int64)
    is_token = g.op("Cast", ["attention_mask"], to=TensorProto.FLOAT16)
    is_padding = g.op("Sub", [g.const("fp16_one", 1, np.float16), is_token])
    padding = g.op("Mul", [is_padding, g.const("mask_fill", MASK_FILL, np.float16)])
    padding = g.op("Unsqueeze", [padding, g.const("padding_axes", [1, 2], np.int64)])
    biases = {}
    for kind, window in windows.items():
        full = g.const(f"{kind}_window", window[None, None], np.float16)
        biases[kind] = g.op("Add", [g.op("Slice", [full, starts, ends, axes]), padding])
    return biases


def build(weights):
    g = Graph()

    def weight(name, dtype=np.float16, transpose=False):
        return g.const(name, weights[name].T if transpose else weights[name], dtype)

    def linear(x, name, dtype=np.float16):
        return g.op("MatMul", [x, weight(name, dtype, transpose=True)])

    def norm(x, name, dtype=np.float16):
        return g.op("LayerNormalization", [x, weight(name, dtype)], axis=-1, epsilon=NORM_EPS)

    first_position = g.const("first_position", [0], np.int64)
    for kind, theta in ROPE_THETA.items():
        inverse = 1.0 / theta ** (np.arange(0, HEAD_DIM, 2) / HEAD_DIM)
        angles = np.outer(np.arange(MAX_TOKENS), inverse)
        g.const(f"cos_{kind}", np.cos(angles), np.float16)
        g.const(f"sin_{kind}", np.sin(angles), np.float16)
    biases = add_attention_biases(g)

    x = g.op("Gather", [weight("model.embeddings.tok_embeddings.weight"), "input_ids"], axis=0)
    x = norm(x, "model.embeddings.norm.weight")
    for i in range(LAYERS):
        prefix = f"model.layers.{i}."
        kind = "global" if i % GLOBAL_EVERY == 0 else "local"
        # Layer 0 follows the embedding norm directly.
        h = x if i == 0 else norm(x, prefix + "attn_norm.weight")
        q, k, v = g.op(
            "Split",
            [linear(h, prefix + "attn.Wqkv.weight")],
            [f"query_{i}", f"key_{i}", f"value_{i}"],
            axis=-1,
            num_outputs=3,
        )
        q, k = (
            g.op("RotaryEmbedding", [t, first_position, f"cos_{kind}", f"sin_{kind}"], domain=MS)
            for t in (q, k)
        )
        h = g.op("MultiHeadAttention", [q, k, v, "", "", biases[kind]], domain=MS, num_heads=HEADS)
        x = g.op("Add", [x, linear(h, prefix + "attn.Wo.weight")])

        h = linear(norm(x, prefix + "mlp_norm.weight"), prefix + "mlp.Wi.weight")
        h, gate = g.op("Split", [h], [f"mlp_{i}", f"gate_{i}"], axis=-1, num_outputs=2)
        h = g.op("Mul", [g.op("Gelu", [h], domain=MS), gate])
        x = g.op("Add", [x, linear(h, prefix + "mlp.Wo.weight")])

    x = g.op("Cast", [norm(x, "model.final_norm.weight")], to=TensorProto.FLOAT)
    mask = g.op("Cast", ["attention_mask"], to=TensorProto.FLOAT)
    mask = g.op("Unsqueeze", [mask, g.const("mask_axis", [2], np.int64)])
    total = g.op("ReduceSum", [g.op("Mul", [x, mask]), "one"], keepdims=0)
    x = g.op("Div", [total, g.op("ReduceSum", [mask, "one"], keepdims=0)])
    x = g.op("Gelu", [linear(x, "head.dense.weight", np.float32)], domain=MS)
    x = linear(norm(x, "head.norm.weight", np.float32), "classifier.weight", np.float32)
    g.op("Add", [x, weight("classifier.bias", np.float32)], ["logits"])

    graph = helper.make_graph(
        g.nodes,
        "codesage_reranker_modernbert_l22_header",
        [
            helper.make_tensor_value_info(name, TensorProto.INT64, ["batch", "sequence"])
            for name in ("input_ids", "attention_mask")
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 1])],
        g.initializers,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(MS, 1)],
        ir_version=9,
        producer_name="codesage",
    )


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    weights_dir = Path(sys.argv[2]) if len(sys.argv) == 3 else None
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source("tokenizer.json", weights_dir), out / "tokenizer.json")
    weights = load_file(source("model.safetensors", weights_dir))
    onnx.save(build(weights), out / "onnx/model_cuda_fp16.onnx")
    for name in ("tokenizer.json", "onnx/model_cuda_fp16.onnx"):
        print(f"{sha256(out / name)}  {name}")


if __name__ == "__main__":
    main()
