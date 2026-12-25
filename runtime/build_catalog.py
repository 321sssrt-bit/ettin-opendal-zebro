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
"""Recompute pre-encoded catalog vectors (.catalog.npz) using pure ONNX Runtime (zero PyTorch).

When Apache OpenDAL adds a new service, binding, or integration, run this script to
refresh `catalog_descriptions.json` (optionally from a local OpenDAL checkout) and
re-encode `z_cat_raw` + `z_cat_proj` directly from the released INT8 ONNX model
(~0.7 s for 17M / ~1.4 s for 32M on 1-core ARM64 CPU, zero PyTorch).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def discover_opendal_catalog(repo_root: Path, existing_entries: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Sync component entries from an Apache OpenDAL repository checkout."""
    by_label = {e["label"]: dict(e) for e in (existing_entries or [])}
    discovered: list[tuple[str, str, list[str]]] = [
        ("core", "core: Apache OpenDAL Rust core runtime, layers, types, raw operator API, and HTTP transports.", ["core", "opendal-core", "layers"]),
        ("website", "website: Apache OpenDAL project website, Docusaurus pages, and documentation site assets.", ["website", "docs site"]),
    ]

    services_json = repo_root / "website/data/services.json"
    if services_json.exists():
        services = json.loads(services_json.read_text(encoding="utf-8")).get("services", [])
        for svc in services:
            raw = str(svc["name"])
            suffix = "huggingface" if raw == "hf" else raw.replace("-", "_")
            label = f"services/{suffix}"
            aliases = sorted({raw, suffix, suffix.replace("_", "-"), label})
            desc = f"{label}: Apache OpenDAL {raw} storage service backend implementation, config, and tests."
            discovered.append((label, desc, aliases))

    for group, noun in (("bindings", "language binding"), ("integrations", "ecosystem integration")):
        gdir = repo_root / group
        if gdir.is_dir():
            for child in sorted(gdir.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    name = child.name
                    label = f"{group}/{name}"
                    aliases = sorted({name, label})
                    desc = f"{label}: Apache OpenDAL {name} {noun}."
                    discovered.append((label, desc, aliases))

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for label, desc, aliases in sorted(discovered, key=lambda x: x[0]):
        if label in seen:
            continue
        seen.add(label)
        if label in by_label:
            merged.append(by_label[label])
        else:
            merged.append({"label": label, "description": desc, "aliases": aliases})
    return merged


def encode_catalog_onnx(
    onnx_path: Path,
    tokenizer_path: Path,
    catalog_entries: list[dict[str, Any]],
    threads: int = 1,
    max_length: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode all catalog descriptions via the ONNX model's z_text_norm & z_cat_proj_norm outputs."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.enable_truncation(max_length=max_length)
    pad_id = tok.token_to_id("[PAD]")
    if pad_id is None:
        pad_id = 0
    tok.enable_padding(pad_id=pad_id, pad_token="[PAD]")

    descs = [e["description"] for e in catalog_entries]
    encs = tok.encode_batch(descs)

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(threads))
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    dim = int(sess.get_inputs()[6].shape[1])
    zero_item = np.zeros((1, 20), dtype=np.float32)
    zero_comp = np.zeros((1, 1, 9), dtype=np.float32)
    zero_tidx = np.zeros((1, 1, 6), dtype=np.int64)
    zero_tmask = np.zeros((1, 1, 6), dtype=np.float32)
    zero_raw = np.zeros((1, dim), dtype=np.float32)
    zero_proj = np.zeros((1, dim), dtype=np.float32)

    z_raw_list: list[np.ndarray] = []
    z_proj_list: list[np.ndarray] = []
    for enc in encs:
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        outs = sess.run(
            None,
            {
                "input_ids": ids,
                "attention_mask": mask,
                "item_feats": zero_item,
                "comp_feats": zero_comp,
                "comp_tok_idx": zero_tidx,
                "comp_tok_mask": zero_tmask,
                "z_cat_raw": zero_raw,
                "z_cat_proj": zero_proj,
            },
        )
        z_raw_list.append(outs[4][0])
        z_proj_list.append(outs[5][0])

    return np.stack(z_raw_list).astype(np.float32), np.stack(z_proj_list).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute .catalog.npz vectors directly from an ONNX model (zero PyTorch).")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to released INT8 ONNX model")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Path to offline tokenizer.json")
    parser.add_argument("--catalog", type=Path, required=True, help="Path to catalog_descriptions.json")
    parser.add_argument("--out", type=Path, required=True, help="Output .catalog.npz path")
    parser.add_argument("--opendal-repo", type=Path, default=None, help="Optional Apache OpenDAL repo checkout to discover new components")
    parser.add_argument("--write-catalog", type=Path, default=None, help="Optional path to write updated catalog_descriptions.json")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    t0 = time.perf_counter()
    catalog_doc = json.loads(args.catalog.read_text(encoding="utf-8"))
    entries = catalog_doc["components"]
    if args.opendal_repo is not None:
        entries = discover_opendal_catalog(args.opendal_repo, existing_entries=entries)
        if args.write_catalog is not None:
            args.write_catalog.write_text(
                json.dumps({"components": entries}, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    z_raw, z_proj = encode_catalog_onnx(
        onnx_path=args.onnx,
        tokenizer_path=args.tokenizer,
        catalog_entries=entries,
        threads=args.threads,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, z_cat_raw=z_raw, z_cat_proj=z_proj)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(
        json.dumps(
            {
                "components": len(entries),
                "dim": int(z_raw.shape[1]),
                "out": str(args.out),
                "size_kb": round(args.out.stat().st_size / 1024.0, 1),
                "elapsed_ms": round(dt_ms, 1),
            }
        )
    )


if __name__ == "__main__":
    main()
