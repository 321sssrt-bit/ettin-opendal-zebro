#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Export FP32 PyTorch checkpoint to 7-bit safe INT8 ONNX (reduce_range=True) + .catalog.npz."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer

from model_lib import (
    LOCAL_WINDOW_K,
    MODEL_ID,
    CatalogFeatureExtractorV2,
    OpenDalMicroDeciderV2,
)


class Int8ExportLowRankEmbedding(nn.Module):
    def __init__(self, left_weight: torch.Tensor, proj_weight: torch.Tensor):
        super().__init__()
        with torch.no_grad():
            w = left_weight.float()
            scale = (w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0).to(torch.float16)
            q_left = torch.round(w / scale.float()).clamp(-127, 127).to(torch.int8)
        self.register_buffer("q_left", q_left)
        self.register_buffer("scale", scale)
        self.proj = nn.Linear(left_weight.shape[1], proj_weight.shape[0], bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(proj_weight.float())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        q = F.embedding(input_ids, self.q_left).to(torch.float32)
        s = F.embedding(input_ids, self.scale).to(torch.float32)
        return self.proj(q * s)


class UnifiedV2OnnxModule(nn.Module):
    def __init__(self, decider: OpenDalMicroDeciderV2):
        super().__init__()
        self.decider = decider

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        item_feats: torch.Tensor,
        comp_feats: torch.Tensor,
        comp_tok_idx: torch.Tensor,
        comp_tok_mask: torch.Tensor,
        z_cat_raw: torch.Tensor,
        z_cat_proj: torch.Tensor,
    ):
        hidden, z_text = self.decider.encode_tokens(input_ids, attention_mask)
        out = self.decider.forward_from_hidden(
            hidden, z_text, item_feats, comp_feats, comp_tok_idx, comp_tok_mask, z_cat_raw, z_cat_proj
        )
        z_text_norm = F.normalize(z_text.float(), dim=-1)
        z_cat_proj_norm = F.normalize(self.decider.cat_proj(z_text).float(), dim=-1)
        return (
            out["pr_cat_logits"],
            out["issue_cat_logits"],
            out["comp_logits"],
            out["breaking_logits"],
            z_text_norm,
            z_cat_proj_norm,
        )


def export_checkpoint(
    ckpt_path: Path,
    catalog_path: Path,
    out_onnx: Path,
    reduce_range: bool = True,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rank = int(ckpt["config"].get("rank", 256))
    model_id = str(ckpt["config"].get("model_id", MODEL_ID))
    catalog_entries = json.loads(catalog_path.read_text(encoding="utf-8"))["components"]
    catalog_descs = [c["description"] for c in catalog_entries]

    model = OpenDalMicroDeciderV2(rank=rank, attn_impl="eager", model_id=model_id)
    dim = int(model.dim)
    sd = {k: v.float() for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.eval()

    emb = model.encoder.embeddings.tok_embeddings
    model.encoder.embeddings.tok_embeddings = Int8ExportLowRankEmbedding(emb.left.weight, emb.proj.weight)
    unified = UnifiedV2OnnxModule(model).eval()

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    fp32_path = out_onnx.with_suffix(".fp32.onnx")
    B, L, C = 1, 128, len(catalog_descs)
    dummy = (
        torch.randint(0, 1000, (B, L), dtype=torch.long),
        torch.ones((B, L), dtype=torch.long),
        torch.zeros((B, CatalogFeatureExtractorV2.ITEM_FEAT_DIM), dtype=torch.float32),
        torch.zeros((B, C, CatalogFeatureExtractorV2.COMP_FEAT_DIM), dtype=torch.float32),
        torch.zeros((B, C, LOCAL_WINDOW_K), dtype=torch.long),
        torch.zeros((B, C, LOCAL_WINDOW_K), dtype=torch.float32),
        torch.randn((C, dim), dtype=torch.float32),
        torch.randn((C, dim), dtype=torch.float32),
    )
    torch.onnx.export(
        unified,
        dummy,
        str(fp32_path),
        opset_version=17,
        input_names=[
            "input_ids", "attention_mask", "item_feats", "comp_feats",
            "comp_tok_idx", "comp_tok_mask", "z_cat_raw", "z_cat_proj",
        ],
        output_names=[
            "pr_cat_logits", "issue_cat_logits", "comp_logits", "breaking_logits",
            "z_text_norm", "z_cat_proj_norm",
        ],
        dynamic_axes={
            "input_ids": {0: "B", 1: "L"},
            "attention_mask": {0: "B", 1: "L"},
            "item_feats": {0: "B"},
            "comp_feats": {0: "B", 1: "C"},
            "comp_tok_idx": {0: "B", 1: "C"},
            "comp_tok_mask": {0: "B", 1: "C"},
            "z_cat_raw": {0: "C"},
            "z_cat_proj": {0: "C"},
        },
        dynamo=False,
    )
    quantize_dynamic(
        str(fp32_path),
        str(out_onnx),
        weight_type=QuantType.QInt8,
        reduce_range=reduce_range,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    fp32_path.unlink(missing_ok=True)

    # Precompute catalog vectors using the exact exported INT8 ONNX model
    local_only = os.environ.get("HF_LOCAL_ONLY", "0") == "1"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    cat_enc = tok(catalog_descs, padding=True, truncation=True, max_length=96, return_tensors="np")
    z_raw_list, z_proj_list = [], []
    zero_raw = np.zeros((1, dim), dtype=np.float32)
    zero_proj = np.zeros((1, dim), dtype=np.float32)
    for i in range(len(catalog_descs)):
        outs = sess.run(
            None,
            {
                "input_ids": cat_enc["input_ids"][i : i + 1].astype(np.int64),
                "attention_mask": cat_enc["attention_mask"][i : i + 1].astype(np.int64),
                "item_feats": np.zeros((1, CatalogFeatureExtractorV2.ITEM_FEAT_DIM), dtype=np.float32),
                "comp_feats": np.zeros((1, 1, CatalogFeatureExtractorV2.COMP_FEAT_DIM), dtype=np.float32),
                "comp_tok_idx": np.zeros((1, 1, LOCAL_WINDOW_K), dtype=np.int64),
                "comp_tok_mask": np.zeros((1, 1, LOCAL_WINDOW_K), dtype=np.float32),
                "z_cat_raw": zero_raw,
                "z_cat_proj": zero_proj,
            },
        )
        z_raw_list.append(outs[4][0])
        z_proj_list.append(outs[5][0])

    cat_npz = out_onnx.with_suffix(".catalog.npz")
    np.savez_compressed(
        cat_npz,
        z_cat_raw=np.stack(z_raw_list).astype(np.float32),
        z_cat_proj=np.stack(z_proj_list).astype(np.float32),
    )
    return {
        "model_id": model_id,
        "rank": rank,
        "hidden_size": dim,
        "reduce_range": reduce_range,
        "onnx_path": str(out_onnx),
        "onnx_bytes": out_onnx.stat().st_size,
        "onnx_sha256": hashlib.sha256(out_onnx.read_bytes()).hexdigest(),
        "catalog_npz": str(cat_npz),
        "catalog_sha256": hashlib.sha256(cat_npz.read_bytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoint to 7-bit safe INT8 ONNX (reduce_range=True).")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-reduce-range", action="store_true", help="Disable 7-bit reduce_range (NOT recommended for non-VNNI x86_64)")
    args = parser.parse_args()

    meta = export_checkpoint(args.ckpt, args.catalog, args.out, reduce_range=(not args.no_reduce_range))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
