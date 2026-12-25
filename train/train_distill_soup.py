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
"""
v3 Precision-Disciplined Training Script (surgical upgrade over 04_train_distill_v2.py):
1. Loads optional full-catalog 3-state LLM relabels 123-catalog labels (relabel_precutoff.jsonl: 8,344 items, 0 cal/test overlap)
   + v3_synthetic_and_cf_pool.jsonl (3,003 items incl. 800 sibling-exclusion & bulk-PR precision guards).
2. Fixes v2 negative starvation & 14x positive over-weight:
   - Balanced BCE weights: pos=6.0 (gold/syn) / 5.5 (3-state LLM relabel confirmed), bg_neg=1.0, incidental/sibling hard_neg=6.0.
   - Trains empty-component 3-state LLM relabel items (`direct=[]`) as valid negative supervision too!
   - Online Hard-Negative Mining (top-6 highest-scoring confirmed negatives) inside pairwise ranking loss.
3. Phase 2 fine-tuning includes BOTH `cf_` AND `v3cf:` precision-guard counterfactuals.
4. Non-degenerate `th_bc_auto` sweep (189-grid, >=0.90 prec w/ tp>=2 -> fallback >=0.85 prec -> max-F1),
   100% drop-in compatible with 05_eval_v2_dual_tracks.py, runtime/label_onnx_v2.py, and Rust CLI.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from model_lib import (
    ARTIFACTS_DIR,
    WORK_DIR,
    ISSUE_CATS,
    ISSUE_CAT_TO_IDX,
    LOCAL_WINDOW_K,
    MODEL_ID,
    PR_CATS,
    PR_CAT_TO_IDX,
    CatalogFeatureExtractorV2,
    OpenDalMicroDeciderV2,
    apply_high_conf_pr_rule,
    mirror_row_core_to_rust,
)

CKPT_DIR = WORK_DIR / "checkpoints"
RESULTS_DIR = WORK_DIR / "results"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_v3_data(syn_pool_path: str | None = None, relabel_jsonl: str | None = None, require_full_relabel: bool = False) -> dict[str, Any]:
    v1_art = ARTIFACTS_DIR
    manifest_v1 = json.loads((v1_art / "splits_manifest.json").read_text(encoding="utf-8"))
    manifest_v2 = json.loads((ARTIFACTS_DIR / "v2_manifest.json").read_text(encoding="utf-8"))
    catalog = json.loads((v1_art / "catalog_descriptions.json").read_text(encoding="utf-8"))["components"]
    incidental_eval = json.loads((v1_art / "incidental_issue_eval.json").read_text(encoding="utf-8"))["cases"]
    rows_by_id = pickle.load((v1_art / "cutoff_rows.pkl").open("rb"))

    aux_probs_by_id: dict[str, dict[str, Any]] = {}
    aux_probs_path = v1_art / "aux_teacher_probs.jsonl"
    if aux_probs_path.exists():
        for ln in aux_probs_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                aux_probs_by_id[rec["id"]] = rec

    relabel_by_id: dict[str, dict[str, Any]] = {}
    relabel_path = Path(relabel_jsonl) if relabel_jsonl else (ARTIFACTS_DIR / "relabel_precutoff.jsonl")
    if relabel_path.exists():
        for ln in relabel_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if "error" not in rec:
                    relabel_by_id[rec["id"]] = rec
    elif require_full_relabel:
        raise FileNotFoundError(f"--require-full-relabel set, but missing {relabel_path}")
    if require_full_relabel and len(relabel_by_id) < 8300:
        raise RuntimeError(f"--require-full-relabel failed: only {len(relabel_by_id)} valid rows in {relabel_path} (expected >= 8300)")

    adjudicated_by_id: dict[str, dict[str, Any]] = {}
    adj_path = ARTIFACTS_DIR / "adjudicated_labels.json"
    if adj_path.exists():
        adjudicated_by_id = json.loads(adj_path.read_text(encoding="utf-8"))

    hist_pr_truth = json.loads((ARTIFACTS_DIR / "hist_pr_path_truth.json").read_text(encoding="utf-8"))
    issue_pr_links = json.loads((ARTIFACTS_DIR / "issue_pr_links.json").read_text(encoding="utf-8"))

    syn_rows: list[dict[str, Any]] = []
    if syn_pool_path:
        syn_path = Path(syn_pool_path)
        if not syn_path.exists():
            raise FileNotFoundError(f"Explicit --syn-pool not found: {syn_path}")
    else:
        syn_path = ARTIFACTS_DIR / "v3_synthetic_and_cf_pool.jsonl"
        if not syn_path.exists():
            syn_path = ARTIFACTS_DIR / "v2_synthetic_and_cf_pool.jsonl"
    if syn_path.exists():
        for ln in syn_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                syn_rows.append(json.loads(ln))

    return {
        "manifest_v1": manifest_v1,
        "manifest_v2": manifest_v2,
        "catalog": catalog,
        "incidental_eval": incidental_eval,
        "rows_by_id": rows_by_id,
        "aux_probs_by_id": aux_probs_by_id,
        "relabel_by_id": relabel_by_id,
        "adjudicated_by_id": adjudicated_by_id,
        "hist_pr_truth": hist_pr_truth,
        "issue_pr_links": issue_pr_links,
        "syn_rows": syn_rows,
        "syn_pool_path": str(syn_path),
        "relabel_path": str(relabel_path),
    }


def build_v3_example(
    row: dict[str, Any],
    extractor: CatalogFeatureExtractorV2,
    aux_probs: dict[str, Any] | None,
    relabel: dict[str, Any] | None,
    adj: dict[str, Any] | None,
    pr_path_sig: dict[str, Any] | None,
    issue_links: list[dict[str, Any]] | None,
    sample_weight: float = 1.0,
    author_bc_weights: dict[str, float] | None = None,
    is_synthetic: bool = False,
    masked_comps: set[str] | None = None,
) -> dict[str, Any]:
    n_c = len(extractor.labels)
    kind = row["kind"]
    split_src = row.get("split_src", "synthetic" if is_synthetic else "train")
    text = extractor.build_model_text(row)
    item_feat = extractor.extract_item_features(row)
    comp_feat = extractor.extract_comp_features(row)

    # ---------------- 1. Category target ----------------
    cat_probs = np.zeros(len(PR_CATS) if kind == "pr" else len(ISSUE_CATS), dtype=np.float32)
    cat_weight = 0.0
    is_trusted_cat = False

    if is_synthetic:
        cmap = PR_CAT_TO_IDX if kind == "pr" else ISSUE_CAT_TO_IDX
        c = row.get("category")
        if c in cmap:
            cat_probs[cmap[c]] = 1.0
            cat_weight = sample_weight
            is_trusted_cat = True
    elif adj and adj.get("category"):
        cmap = PR_CAT_TO_IDX if kind == "pr" else ISSUE_CAT_TO_IDX
        if adj["category"] in cmap:
            cat_probs[cmap[adj["category"]]] = 1.0
            cat_weight = sample_weight * 1.5
            is_trusted_cat = True
    else:
        true_cat = row.get("category")
        if kind == "pr":
            is_legacy_deps = (row.get("era") == "legacy" and item_feat[10] > 0.5 and true_cat == "chore")
            if true_cat in PR_CAT_TO_IDX and not is_legacy_deps:
                cat_probs[PR_CAT_TO_IDX[true_cat]] = 1.0
                cat_weight = sample_weight
                is_trusted_cat = (row.get("era") == "current")
            else:
                k_cat = relabel.get("category") if relabel else None
                l_probs = (aux_probs or {}).get("dec_category_probs") or {}
                if k_cat in PR_CAT_TO_IDX and l_probs:
                    for k, v in l_probs.items():
                        if k in PR_CAT_TO_IDX:
                            cat_probs[PR_CAT_TO_IDX[k]] = 0.45 * float(v)
                    cat_probs[PR_CAT_TO_IDX[k_cat]] += 0.55
                    cat_probs /= cat_probs.sum()
                    cat_weight = sample_weight * 0.85
                elif k_cat in PR_CAT_TO_IDX:
                    cat_probs[PR_CAT_TO_IDX[k_cat]] = 1.0
                    cat_weight = sample_weight * 0.75
                elif l_probs:
                    for k, v in l_probs.items():
                        if k in PR_CAT_TO_IDX:
                            cat_probs[PR_CAT_TO_IDX[k]] = float(v)
                    if cat_probs.sum() > 0:
                        cat_probs /= cat_probs.sum()
                        cat_weight = sample_weight * 0.65
        else:
            if split_src in {"train", "validation"} and row.get("era") == "current":
                lbl = true_cat if true_cat in ISSUE_CAT_TO_IDX else "unclassified"
                cat_probs[ISSUE_CAT_TO_IDX[lbl]] = 1.0
                cat_weight = sample_weight
                is_trusted_cat = True
            elif true_cat in ISSUE_CAT_TO_IDX:
                cat_probs[ISSUE_CAT_TO_IDX[true_cat]] = 1.0
                cat_weight = sample_weight * 0.90
                is_trusted_cat = True
            else:
                k_cat = relabel.get("category") if relabel else None
                l_probs = (aux_probs or {}).get("dec_category_probs") or {}
                l_top = max(l_probs.items(), key=lambda kv: kv[1])[0] if l_probs else None
                if k_cat in ISSUE_CAT_TO_IDX and l_probs:
                    if k_cat == l_top:
                        for k, v in l_probs.items():
                            if k in ISSUE_CAT_TO_IDX:
                                cat_probs[ISSUE_CAT_TO_IDX[k]] = 0.35 * float(v)
                        cat_probs[ISSUE_CAT_TO_IDX[k_cat]] += 0.65
                        cat_probs /= cat_probs.sum()
                        cat_weight = sample_weight * (0.90 if k_cat != "unclassified" else 0.50)
                    elif k_cat != "unclassified":
                        cat_probs[ISSUE_CAT_TO_IDX[k_cat]] = 0.85
                        if l_top in ISSUE_CAT_TO_IDX:
                            cat_probs[ISSUE_CAT_TO_IDX[l_top]] += 0.15
                        cat_weight = sample_weight * 0.70
                    else:
                        cat_weight = 0.0
                elif k_cat in ISSUE_CAT_TO_IDX:
                    cat_probs[ISSUE_CAT_TO_IDX[k_cat]] = 1.0
                    cat_weight = sample_weight * (0.75 if k_cat != "unclassified" else 0.40)
                elif l_probs:
                    for k, v in l_probs.items():
                        if k in ISSUE_CAT_TO_IDX:
                            cat_probs[ISSUE_CAT_TO_IDX[k]] = float(v)
                    if cat_probs.sum() > 0:
                        cat_probs /= cat_probs.sum()
                        cat_weight = sample_weight * (0.25 if l_top == "unclassified" else 0.60)

    # ---------------- 2. v3 Balanced 3-State Components (Zero Negative Starvation!) ----------------
    comp_target = np.zeros(n_c, dtype=np.float32)
    comp_elem_w = np.zeros(n_c, dtype=np.float32)
    comp_pos_mask = np.zeros(n_c, dtype=np.float32)
    comp_hard_neg_mask = np.zeros(n_c, dtype=np.float32)
    comp_valid = 0.0
    is_trusted_comp = False

    mentioned = (comp_feat[:, 0] > 0) | (comp_feat[:, 1] > 0) | (comp_feat[:, 3] > 0) | (comp_feat[:, 4] > 0)

    if is_synthetic:
        virt = row.get("virtual_catalog_entry")
        if virt is None or not any(c not in extractor.catalog_set for c in (row.get("components") or [])):
            comp_valid = sample_weight
            comp_elem_w[:] = 1.0
            for c in (row.get("components") or []):
                if c in extractor.label_to_idx:
                    idx = extractor.label_to_idx[c]
                    comp_target[idx] = 1.0
                    comp_elem_w[idx] = 6.0
                    comp_pos_mask[idx] = 1.0
            for c in (row.get("incidental_mentions") or []):
                if c in extractor.label_to_idx and comp_target[extractor.label_to_idx[c]] == 0:
                    idx = extractor.label_to_idx[c]
                    comp_elem_w[idx] = 6.0
                    comp_hard_neg_mask[idx] = 1.0
            is_trusted_comp = True
    elif adj and adj.get("components") is not None:
        comp_valid = sample_weight * 1.5
        comp_elem_w[:] = 1.0
        for c in adj["components"]:
            if c in extractor.label_to_idx:
                idx = extractor.label_to_idx[c]
                comp_target[idx] = 1.0
                comp_elem_w[idx] = 6.5
                comp_pos_mask[idx] = 1.0
        for c in (adj.get("incidental_mentions") or []):
            if c in extractor.label_to_idx and comp_target[extractor.label_to_idx[c]] == 0:
                idx = extractor.label_to_idx[c]
                comp_elem_w[idx] = 6.0
                comp_hard_neg_mask[idx] = 1.0
        is_trusted_comp = True
    elif row.get("components") is not None:
        comp_valid = sample_weight
        comp_elem_w[:] = 1.0
        for c in row["components"]:
            if c in extractor.label_to_idx:
                idx = extractor.label_to_idx[c]
                comp_target[idx] = 1.0
                comp_elem_w[idx] = 6.0
                comp_pos_mask[idx] = 1.0
        hard_neg = (comp_target == 0) & mentioned
        comp_elem_w = np.where(hard_neg, 5.0, comp_elem_w)
        comp_hard_neg_mask = np.where(hard_neg, 1.0, comp_hard_neg_mask)
        inc_set = set((relabel or {}).get("incidental_mentions") or (relabel or {}).get("incidental_components") or (aux_probs or {}).get("incidental_mentions") or [])
        for c in inc_set:
            if c in extractor.label_to_idx and comp_target[extractor.label_to_idx[c]] == 0:
                idx = extractor.label_to_idx[c]
                comp_elem_w[idx] = 6.0
                comp_hard_neg_mask[idx] = 1.0
        is_trusted_comp = True
    else:
        # Full 123-catalog 3-state LLM relabel 3-state supervision (now covers ~99.8% of pre-cutoff pool!)
        k_pos = set((relabel or {}).get("direct_components") or []) if relabel is not None else None
        k_inc = set((relabel or {}).get("incidental_mentions") or (relabel or {}).get("incidental_components") or []) if relabel is not None else set()
        l_pos = set((aux_probs or {}).get("holistic_components") or []) if aux_probs else set()
        l_inc = set((aux_probs or {}).get("incidental_mentions") or []) if aux_probs else set()

        anchor_pos: set[str] = set()
        anchor_reliable = False
        if kind == "pr" and pr_path_sig and not pr_path_sig.get("is_bulk", False):
            anchor_pos = set(pr_path_sig.get("high_components") or [])
            anchor_reliable = True
        elif kind == "issue" and issue_links:
            for pl in issue_links:
                if not pl.get("pr_is_bulk"):
                    anchor_pos.update(pl["pr_gold_components"] if pl["pr_gold_components"] is not None else pl["pr_high_components"])
            anchor_reliable = len(anchor_pos) > 0

        confirmed_pos: set[str] = set()
        soft_pos: set[str] = set()
        unknown_mask_set: set[str] = set()
        confirmed_neg: set[str] = set(k_inc | l_inc)

        if k_pos is not None:
            # 3-state LLM relabel saw full 123 catalog -> even empty direct_components=[] is valid negative supervision!
            confirmed_pos = k_pos & (anchor_pos | l_pos) if (anchor_reliable or l_pos) else k_pos
            soft_pos = k_pos - confirmed_pos
            unknown_mask_set = (anchor_pos | l_pos) - k_pos - confirmed_neg
            comp_valid = sample_weight * 0.85
            comp_elem_w[:] = 1.0  # FULL clean background negatives across all 123 components!
        else:
            # Tiny ~0.2% fallback (only ~13 transient 3-state LLM relabel errors)
            if anchor_reliable:
                confirmed_pos = anchor_pos & l_pos
                unknown_mask_set = (anchor_pos ^ l_pos) - confirmed_neg
            else:
                soft_pos = l_pos
            if confirmed_pos or soft_pos or confirmed_neg:
                comp_valid = sample_weight * 0.55
                comp_elem_w[:] = 0.5

        if comp_valid > 0:
            for c in confirmed_pos:
                if c in extractor.label_to_idx:
                    idx = extractor.label_to_idx[c]
                    comp_target[idx] = 0.96
                    comp_elem_w[idx] = 5.5
                    comp_pos_mask[idx] = 1.0
            for c in soft_pos:
                if c in extractor.label_to_idx:
                    idx = extractor.label_to_idx[c]
                    comp_target[idx] = 0.85
                    comp_elem_w[idx] = 3.5
                    comp_pos_mask[idx] = 1.0
            for c in confirmed_neg:
                if c in extractor.label_to_idx and comp_target[extractor.label_to_idx[c]] == 0:
                    idx = extractor.label_to_idx[c]
                    comp_target[idx] = 0.0
                    comp_elem_w[idx] = 6.0
                    comp_hard_neg_mask[idx] = 1.0
            for c in unknown_mask_set:
                if c in extractor.label_to_idx:
                    comp_elem_w[extractor.label_to_idx[c]] = 0.0
            # On 3-state LLM relabel rows, mentioned non-pos not in conflict stays mild negative (0.5) instead of 0.0!
            for i in range(n_c):
                lbl = extractor.labels[i]
                if mentioned[i] and comp_target[i] == 0 and lbl not in confirmed_neg and lbl not in unknown_mask_set:
                    comp_elem_w[i] = 0.5 if k_pos is not None else 0.0

    if masked_comps:
        for mc in masked_comps:
            if mc in extractor.label_to_idx:
                idx = extractor.label_to_idx[mc]
                comp_target[idx] = 0.0
                comp_elem_w[idx] = 0.0
                comp_pos_mask[idx] = 0.0
                comp_hard_neg_mask[idx] = 0.0

    # ---------------- 3. Breaking Change Target ----------------
    bc_target = 0.0
    bc_weight = 0.0
    is_trusted_bc = False
    if kind == "pr":
        if is_synthetic:
            bc_target = 1.0 if row.get("breaking_change") else 0.0
            bc_weight = sample_weight * (4.0 if bc_target > 0.5 else 2.0)
            is_trusted_bc = True
        elif adj and adj.get("breaking_change") is not None:
            bc_target = 1.0 if adj["breaking_change"] else 0.0
            bc_weight = sample_weight * (8.0 if bc_target > 0.5 else 3.0)
            is_trusted_bc = True
        elif row.get("breaking_change") is True:
            bc_target = 1.0
            auth = row.get("author") or "unknown"
            a_w = (author_bc_weights or {}).get(auth, 1.0) if split_src == "unlabeled" else 1.0
            bc_weight = sample_weight * 10.0 * a_w
            is_trusted_bc = (row.get("era") == "current")
        elif row.get("era") == "current" and row.get("breaking_change") is False:
            bc_target = 0.0
            is_hard = (item_feat[9] > 0.5 or item_feat[11] > 0.5 or item_feat[10] > 0.5 or "breaking" in (row.get("body") or "").lower())
            bc_weight = sample_weight * (3.5 if is_hard else 1.0)
            is_trusted_bc = True
        else:
            l_p = float((aux_probs or {}).get("dec_breaking_prob") or 0.0)
            k_bc = bool(relabel.get("breaking_change")) if relabel else None
            if k_bc is True and l_p >= 0.85:
                bc_target = 0.90
                bc_weight = sample_weight * 4.0
            elif (k_bc is False and l_p < 0.40) or (k_bc is None and l_p < 0.25):
                bc_target = 0.0
                is_hard = (item_feat[10] > 0.5 or item_feat[11] > 0.5 or "breaking" in (row.get("body") or "").lower())
                bc_weight = sample_weight * (2.5 if is_hard else 0.8)
            else:
                bc_weight = 0.0

    is_trusted_stage2 = is_synthetic or (adj is not None) or (
        split_src in {"train", "validation"} and (is_trusted_cat or is_trusted_comp or is_trusted_bc)
    )

    return {
        "id": row["id"],
        "kind": kind,
        "text": text,
        "item_feat": item_feat,
        "comp_feat": comp_feat,
        "cat_probs": cat_probs,
        "cat_weight": float(cat_weight),
        "comp_target": comp_target,
        "comp_elem_w": comp_elem_w,
        "comp_pos_mask": comp_pos_mask,
        "comp_hard_neg_mask": comp_hard_neg_mask,
        "comp_valid": float(comp_valid),
        "bc_target": float(bc_target),
        "bc_weight": float(bc_weight),
        "sample_weight": float(sample_weight),
        "has_kd": 0.0,
        "kd_pr": np.zeros(len(PR_CATS), dtype=np.float32),
        "kd_iss": np.zeros(len(ISSUE_CATS), dtype=np.float32),
        "kd_comp": np.zeros(n_c, dtype=np.float32),
        "kd_comp_elig": np.zeros(n_c, dtype=np.float32),
        "kd_bc": 0.0,
        "is_trusted_stage2": bool(is_trusted_stage2),
        "raw_row": row,
    }


def pretokenize_v3(examples: list[dict[str, Any]], tok: Any, extractor: CatalogFeatureExtractorV2, max_len: int = 384) -> None:
    texts = [x["text"] for x in examples]
    enc = tok(texts, truncation=True, max_length=max_len, padding=False, return_offsets_mapping=True)
    for x, ids, offsets in zip(examples, enc["input_ids"], enc["offset_mapping"]):
        x["tok_ids"] = ids
        t_idx, t_mask = extractor.extract_local_span_indices(x["text"], offsets, max_k=LOCAL_WINDOW_K)
        x["comp_tok_idx"] = t_idx
        x["comp_tok_mask"] = t_mask


class DeciderV3Dataset(Dataset):
    def __init__(self, examples: list[dict[str, Any]]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.examples[idx]


def collate_v3(batch: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    max_l = max(len(x["tok_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_l), dtype=torch.long)
    for i, x in enumerate(batch):
        ids = x["tok_ids"]
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, : len(ids)] = 1

    pr_probs = np.zeros((bsz, len(PR_CATS)), dtype=np.float32)
    iss_probs = np.zeros((bsz, len(ISSUE_CATS)), dtype=np.float32)
    for i, x in enumerate(batch):
        if x["kind"] == "pr":
            pr_probs[i] = x["cat_probs"]
        else:
            iss_probs[i] = x["cat_probs"]

    return {
        "ids": [x["id"] for x in batch],
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "is_pr": torch.tensor([1 if x["kind"] == "pr" else 0 for x in batch], dtype=torch.bool),
        "item_feats": torch.tensor(np.stack([x["item_feat"] for x in batch]), dtype=torch.float32),
        "comp_feats": torch.tensor(np.stack([x["comp_feat"] for x in batch]), dtype=torch.float32),
        "comp_tok_idx": torch.tensor(np.stack([x["comp_tok_idx"] for x in batch]), dtype=torch.long),
        "comp_tok_mask": torch.tensor(np.stack([x["comp_tok_mask"] for x in batch]), dtype=torch.float32),
        "pr_cat_probs": torch.tensor(pr_probs, dtype=torch.float32),
        "iss_cat_probs": torch.tensor(iss_probs, dtype=torch.float32),
        "cat_weight": torch.tensor([x["cat_weight"] for x in batch], dtype=torch.float32),
        "comp_target": torch.tensor(np.stack([x["comp_target"] for x in batch]), dtype=torch.float32),
        "comp_elem_w": torch.tensor(np.stack([x["comp_elem_w"] for x in batch]), dtype=torch.float32),
        "comp_pos_mask": torch.tensor(np.stack([x["comp_pos_mask"] for x in batch]), dtype=torch.float32),
        "comp_hard_neg_mask": torch.tensor(np.stack([x["comp_hard_neg_mask"] for x in batch]), dtype=torch.float32),
        "comp_valid": torch.tensor([x["comp_valid"] for x in batch], dtype=torch.float32),
        "bc_target": torch.tensor([x["bc_target"] for x in batch], dtype=torch.float32),
        "bc_weight": torch.tensor([x["bc_weight"] for x in batch], dtype=torch.float32),
        "sample_weight": torch.tensor([x["sample_weight"] for x in batch], dtype=torch.float32),
        "has_kd": torch.tensor([x["has_kd"] for x in batch], dtype=torch.float32),
        "kd_pr": torch.tensor(np.stack([x["kd_pr"] for x in batch]), dtype=torch.float32),
        "kd_iss": torch.tensor(np.stack([x["kd_iss"] for x in batch]), dtype=torch.float32),
        "kd_comp": torch.tensor(np.stack([x["kd_comp"] for x in batch]), dtype=torch.float32),
        "kd_comp_elig": torch.tensor(np.stack([x["kd_comp_elig"] for x in batch]), dtype=torch.float32),
        "kd_bc": torch.tensor([x["kd_bc"] for x in batch], dtype=torch.float32),
    }


def _categorical_kl_from_logits(logits: torch.Tensor, q_target: torch.Tensor, temp: float) -> torch.Tensor:
    log_p = F.log_softmax(logits / temp, dim=-1)
    q_c = q_target.clamp(min=1e-7)
    return (q_target * (torch.log(q_c) - log_p)).sum(dim=-1).clamp(min=0.0)


def _bernoulli_kl_from_logits(logits: torch.Tensor, q_target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, q_target, reduction="none")
    q_c = q_target.clamp(min=1e-6, max=1.0 - 1e-6)
    ent = -(q_c * torch.log(q_c) + (1.0 - q_c) * torch.log(1.0 - q_c))
    return (bce - ent).clamp(min=0.0)


def average_state_dicts_exact_svd(
    branch_sds: list[dict[str, torch.Tensor]],
    rank: int,
    device: str,
) -> dict[str, torch.Tensor]:
    """
    FP32 uniform average across same-basin Phase-2 branches + exact FP32 SVD refactorization
    of TrainableLowRankEmbedding (E = L @ P^T) to eliminate bilinear cross-term error.
    """
    assert len(branch_sds) >= 1
    if len(branch_sds) == 1:
        return {k: v.clone() for k, v in branch_sds[0].items()}

    k_left = "encoder.embeddings.tok_embeddings.left.weight"
    k_proj = "encoder.embeddings.tok_embeddings.proj.weight"
    n = float(len(branch_sds))
    avg_sd: dict[str, torch.Tensor] = {}
    for k, v0 in branch_sds[0].items():
        if k in (k_left, k_proj):
            continue
        if torch.is_floating_point(v0):
            acc = torch.zeros_like(v0, dtype=torch.float32)
            for sd in branch_sds:
                acc.add_(sd[k].float())
            avg_sd[k] = (acc / n).to(v0.dtype)
        else:
            avg_sd[k] = v0.clone()

    if k_left in branch_sds[0] and k_proj in branch_sds[0]:
        svd_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        with torch.no_grad():
            e_avg = None
            for sd in branch_sds:
                l_m = sd[k_left].float().to(svd_dev)
                p_m = sd[k_proj].float().to(svd_dev)
                e_k = l_m @ p_m.t()  # [V, D]
                e_avg = e_k if e_avg is None else (e_avg + e_k)
            e_avg = e_avg / n
            u, s, vh = torch.linalg.svd(e_avg, full_matrices=False)
            r = min(rank, s.shape[0])
            sq = torch.sqrt(s[:r].clamp(min=0.0))
            avg_sd[k_left] = (u[:, :r] * sq.unsqueeze(0)).cpu()
            avg_sd[k_proj] = (sq.unsqueeze(1) * vh[:r, :]).t().cpu()
    return avg_sd


def pairwise_ranking_loss_v3(
    logits: torch.Tensor,
    pos_mask: torch.Tensor,
    hard_neg_mask: torch.Tensor,
    comp_target: torch.Tensor,
    comp_elem_w: torch.Tensor,
    top_k_neg: int = 6,
) -> torch.Tensor:
    """
    v3 Hard-Negative-Mined Pairwise Margin Loss:
    Ranks confirmed positives above BOTH explicit incidental/sibling hard negatives
    AND the online top-K highest-logit confirmed negatives (eliminating sibling spray & bulk-PR FPs!).
    """
    valid_neg = (comp_target < 0.05) & (comp_elem_w > 0.0)
    neg_logits = logits.detach().masked_fill(~valid_neg, -1e4)
    _, topk_idx = torch.topk(neg_logits, k=min(top_k_neg, logits.size(1)), dim=-1)
    online_hard_neg = torch.zeros_like(hard_neg_mask)
    online_hard_neg.scatter_(1, topk_idx, 1.0)
    online_hard_neg = online_hard_neg * valid_neg.float()

    combined_neg = torch.clamp(hard_neg_mask + online_hard_neg, 0.0, 1.0)
    pair_mask = pos_mask.unsqueeze(2) * combined_neg.unsqueeze(1)
    denom = pair_mask.sum()
    if denom.item() < 1.0:
        return torch.tensor(0.0, device=logits.device)
    diff = logits.unsqueeze(1) - logits.unsqueeze(2) + 0.65
    return (F.softplus(diff) * pair_mask).sum() / denom.clamp(min=1.0)


def train_two_stage_model(
    phase1_examples: list[dict[str, Any]],
    phase2_examples: list[dict[str, Any]],
    val_examples: list[dict[str, Any]],
    catalog_descs: list[str],
    track: str,
    seed: int,
    preadapt_seed: int,
    rank: int,
    phase1_epochs: int,
    phase2_epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    model_id: str | None = None,
    model_tag: str = "",
    preadapt_suffix: str = "",
    use_phase1_kd: bool = False,
    kd_cat_w: float = 0.30,
    kd_comp_w: float = 0.20,
    kd_bc_w: float = 0.10,
    kd_cat_temp: float = 2.0,
    phase2_soup_k: int = 1,
) -> tuple[OpenDalMicroDeciderV2, dict[str, dict[str, Any]]]:
    set_seed(seed)
    local_only = os.environ.get("HF_LOCAL_ONLY", "0") == "1"
    mid = model_id or MODEL_ID
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=local_only)
    model = OpenDalMicroDeciderV2(rank=rank, attn_impl="sdpa" if device.startswith("cuda") else "eager", model_id=mid).to(device)

    if track != "a":
        mtag = f"{model_tag}_" if model_tag else ""
        ckpt_path = CKPT_DIR / f"preadapt_{mtag}{track}_r{rank}_s{preadapt_seed}{preadapt_suffix}.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = {k: v.float() for k, v in ckpt["state_dict"].items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected, f"Unexpected keys in {ckpt_path}: {unexpected}"

    cat_enc = tok(catalog_descs, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
    n_c = len(catalog_descs)
    pad_id = tok.pad_token_id

    use_cuda = device.startswith("cuda")
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    head_params = (
        list(model.predictor.parameters())
        + list(model.impact_proj.parameters())
        + list(model.cat_proj.parameters())
        + list(model.local_proj.parameters())
        + list(model.local_role_head.parameters())
        + list(model.comp_scorer.parameters())
        + [model.comp_sim_scale]
        + list(model.pr_cat_head.parameters())
        + list(model.pr_struct_skip.parameters())
        + list(model.issue_cat_head.parameters())
        + list(model.breaking_head.parameters())
        + list(model.breaking_struct_skip.parameters())
    )
    head_ids = {id(p) for p in head_params}
    enc_params = [p for p in model.parameters() if id(p) not in head_ids]

    def run_phase(examples: list[dict[str, Any]], epochs: int, phase_lr: float, enable_kd: bool = False) -> None:
        if epochs <= 0 or not examples:
            return
        opt = torch.optim.AdamW(
            [{"params": enc_params, "lr": phase_lr}, {"params": head_params, "lr": phase_lr * 3.5}],
            weight_decay=0.02,
        )
        dl = DataLoader(
            DeciderV3Dataset(examples),
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            collate_fn=lambda b: collate_v3(b, pad_id),
        )
        total_steps = max(len(dl) * epochs, 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[phase_lr, phase_lr * 3.5], total_steps=total_steps, pct_start=0.1)
        model.train()

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                cached_cat_z = model.encode(cat_enc["input_ids"], cat_enc["attention_mask"]).detach()

        step = 0
        for _ in range(epochs):
            for batch in dl:
                step += 1
                if step % 20 == 0:
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            cached_cat_z = model.encode(cat_enc["input_ids"], cat_enc["attention_mask"]).detach()

                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                is_pr = batch["is_pr"].to(device, non_blocking=True)
                item_feats = batch["item_feats"].to(device, non_blocking=True)
                comp_feats = batch["comp_feats"].to(device, non_blocking=True)
                comp_tok_idx = batch["comp_tok_idx"].to(device, non_blocking=True)
                comp_tok_mask = batch["comp_tok_mask"].to(device, non_blocking=True)
                pr_cat_probs = batch["pr_cat_probs"].to(device, non_blocking=True)
                iss_cat_probs = batch["iss_cat_probs"].to(device, non_blocking=True)
                cat_weight = batch["cat_weight"].to(device, non_blocking=True)
                comp_target = batch["comp_target"].to(device, non_blocking=True)
                comp_elem_w = batch["comp_elem_w"].to(device, non_blocking=True)
                comp_pos_mask = batch["comp_pos_mask"].to(device, non_blocking=True)
                comp_hard_neg_mask = batch["comp_hard_neg_mask"].to(device, non_blocking=True)
                comp_valid = batch["comp_valid"].to(device, non_blocking=True)
                bc_target = batch["bc_target"].to(device, non_blocking=True)
                bc_weight = batch["bc_weight"].to(device, non_blocking=True)
                sample_weight = batch["sample_weight"].to(device, non_blocking=True)
                has_kd = batch["has_kd"].to(device, non_blocking=True)
                kd_pr = batch["kd_pr"].to(device, non_blocking=True)
                kd_iss = batch["kd_iss"].to(device, non_blocking=True)
                kd_comp = batch["kd_comp"].to(device, non_blocking=True)
                kd_comp_elig = batch["kd_comp_elig"].to(device, non_blocking=True)
                kd_bc = batch["kd_bc"].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    z_cat_all = cached_cat_z.clone()
                    if step % 4 == 1:
                        active_mask = (comp_target > 0.1).any(dim=0) | (comp_hard_neg_mask > 0.5).any(dim=0)
                        active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1).tolist()
                        if len(active_idx) > 32:
                            active_idx = random.sample(active_idx, 32)
                        else:
                            active_idx = sorted(set(active_idx) | set(random.sample(range(n_c), k=min(8, n_c))))[:36]
                        active_t = torch.tensor(active_idx, dtype=torch.long, device=device)
                        z_cat_active = model.encode(cat_enc["input_ids"][active_t], cat_enc["attention_mask"][active_t])
                        z_cat_all[active_t] = z_cat_active.to(z_cat_all.dtype)
                        cached_cat_z[active_t] = z_cat_active.detach().to(cached_cat_z.dtype)

                    z_cat_raw = F.normalize(z_cat_all.float(), dim=-1)
                    z_cat_proj = F.normalize(model.cat_proj(z_cat_all).float(), dim=-1)

                    hidden, z_text = model.encode_tokens(input_ids, attention_mask)
                    out = model.forward_from_hidden(
                        hidden, z_text, item_feats, comp_feats, comp_tok_idx, comp_tok_mask, z_cat_raw, z_cat_proj
                    )

                    loss = torch.tensor(0.0, device=device)

                    pr_m = is_pr & (cat_weight > 0)
                    if pr_m.any():
                        pr_logits_m = out["pr_cat_logits"][pr_m].float()
                        logp = F.log_softmax(pr_logits_m, dim=-1)
                        ce = -(pr_cat_probs[pr_m] * logp).sum(dim=-1)
                        denom_pr = cat_weight[pr_m].sum().clamp(min=1e-6)
                        loss = loss + 1.2 * (ce * cat_weight[pr_m]).sum() / denom_pr
                        if enable_kd and kd_cat_w > 0:
                            u_pr = cat_weight[pr_m] * has_kd[pr_m]
                            if u_pr.sum().item() > 0:
                                kl_pr = _categorical_kl_from_logits(pr_logits_m, kd_pr[pr_m], kd_cat_temp)
                                d_pr = (kd_cat_temp ** 2) * (kl_pr * u_pr).sum() / denom_pr
                                loss = loss + 1.2 * kd_cat_w * d_pr

                    iss_m = (~is_pr) & (cat_weight > 0)
                    if iss_m.any():
                        iss_logits_m = out["issue_cat_logits"][iss_m].float()
                        logp = F.log_softmax(iss_logits_m, dim=-1)
                        ce = -(iss_cat_probs[iss_m] * logp).sum(dim=-1)
                        denom_iss = cat_weight[iss_m].sum().clamp(min=1e-6)
                        loss = loss + 1.3 * (ce * cat_weight[iss_m]).sum() / denom_iss
                        if enable_kd and kd_cat_w > 0:
                            u_iss = cat_weight[iss_m] * has_kd[iss_m]
                            if u_iss.sum().item() > 0:
                                kl_iss = _categorical_kl_from_logits(iss_logits_m, kd_iss[iss_m], kd_cat_temp)
                                d_iss = (kd_cat_temp ** 2) * (kl_iss * u_iss).sum() / denom_iss
                                loss = loss + 1.3 * kd_cat_w * d_iss

                    cm = comp_valid > 0
                    if cm.any():
                        c_logits = out["comp_logits"][cm].float()
                        c_t = comp_target[cm]
                        c_w = comp_elem_w[cm]
                        bce = F.binary_cross_entropy_with_logits(c_logits, c_t, reduction="none")
                        w = c_w * comp_valid[cm].unsqueeze(-1)
                        denom_c = w.sum().clamp(min=1e-6)
                        comp_bce = (bce * w).sum() / denom_c * 9.0
                        pair_l = pairwise_ranking_loss_v3(
                            c_logits, comp_pos_mask[cm], comp_hard_neg_mask[cm], c_t, c_w, top_k_neg=6
                        )
                        loss = loss + comp_bce + 0.75 * pair_l
                        if enable_kd and kd_comp_w > 0:
                            # Capped at <=1.0 (never re-multiplies 6x asymmetric bias; 0 on unknown/masked/unsupported)
                            u_c = comp_valid[cm].unsqueeze(-1) * c_w.clamp(max=1.0) * kd_comp_elig[cm] * has_kd[cm].unsqueeze(-1)
                            if u_c.sum().item() > 0:
                                kl_c = _bernoulli_kl_from_logits(c_logits, kd_comp[cm])
                                d_c = (kl_c * u_c).sum() / denom_c
                                loss = loss + 9.0 * kd_comp_w * d_c

                    bm = is_pr & (bc_weight > 0)
                    if bm.any():
                        bc_logits_m = out["breaking_logits"][bm].float()
                        bce_bc = F.binary_cross_entropy_with_logits(bc_logits_m, bc_target[bm], reduction="none")
                        denom_bc = bc_weight[bm].sum().clamp(min=1e-6)
                        loss = loss + 2.2 * (bce_bc * bc_weight[bm]).sum() / denom_bc
                        if enable_kd and kd_bc_w > 0:
                            u_bc = torch.minimum(bc_weight[bm], sample_weight[bm]) * has_kd[bm]
                            if u_bc.sum().item() > 0:
                                kl_bc = _bernoulli_kl_from_logits(bc_logits_m, kd_bc[bm])
                                d_bc = (kl_bc * u_bc).sum() / denom_bc
                                loss = loss + 2.2 * kd_bc_w * d_bc

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()

    run_phase(phase1_examples, phase1_epochs, lr, enable_kd=use_phase1_kd)

    if phase2_soup_k <= 1:
        run_phase(phase2_examples, phase2_epochs, lr * 0.25, enable_kd=False)
    else:
        # Same-basin Phase-2 Model Soup: clone FP32 Phase-1 state, branch K times, exact FP32+SVD average
        p1_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
        branch_sds: list[dict[str, torch.Tensor]] = []
        for b in range(phase2_soup_k):
            model.load_state_dict(p1_sd, strict=True)
            set_seed(seed + b * 997)
            run_phase(phase2_examples, phase2_epochs, lr * 0.25, enable_kd=False)
            branch_sds.append({k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()})
        avg_sd = average_state_dicts_exact_svd(branch_sds, rank=rank, device=device)
        model.load_state_dict(avg_sd, strict=True)

    preds: dict[str, dict[str, Any]] = {}
    if val_examples:
        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                z_cat_raw, z_cat_proj = model.encode_catalog(cat_enc["input_ids"], cat_enc["attention_mask"])
            vdl = DataLoader(DeciderV3Dataset(val_examples), batch_size=64, shuffle=False, collate_fn=lambda b: collate_v3(b, pad_id))
            for batch in vdl:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    out = model(
                        batch["input_ids"].to(device),
                        batch["attention_mask"].to(device),
                        batch["item_feats"].to(device),
                        batch["comp_feats"].to(device),
                        batch["comp_tok_idx"].to(device),
                        batch["comp_tok_mask"].to(device),
                        z_cat_raw.float(),
                        z_cat_proj.float(),
                    )
                for i, item_id in enumerate(batch["ids"]):
                    preds[item_id] = {
                        "pr_cat_logits": out["pr_cat_logits"][i].float().cpu().numpy().tolist(),
                        "issue_cat_logits": out["issue_cat_logits"][i].float().cpu().numpy().tolist(),
                        "comp_logits": out["comp_logits"][i].float().cpu().numpy().tolist(),
                        "breaking_logit": float(out["breaking_logits"][i].float().cpu().item()),
                    }
    return model, preds


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.4, 3.0, 53):
        p = softmax(logits, float(t))
        nll = -np.log(np.clip(p[np.arange(len(labels)), labels], 1e-7, 1.0)).mean()
        if nll < best_nll:
            best_nll, best_t = float(nll), float(t)
    return round(best_t, 3)


def fit_selective_threshold(probs: np.ndarray, labels: np.ndarray, target_prec: float = 0.95) -> tuple[float, float, float]:
    confs = probs.max(axis=1)
    hats = probs.argmax(axis=1)
    # Fail-closed default (> 1.0) so unachievable target_prec disables selective auto-accept cleanly
    best_th, best_cov, best_p = 1.01, 0.0, 0.0
    for th in np.linspace(0.35, 0.98, 64):
        m = confs >= th
        n = int(m.sum())
        if n < 5:
            continue
        p = float((hats[m] == labels[m]).mean())
        cov = n / len(labels)
        if p >= target_prec and cov > best_cov:
            best_th, best_cov, best_p = float(th), float(cov), p
    return round(best_th, 3), round(best_cov, 4), round(best_p, 4)


def calibrate_and_score_oof_v3(
    oof_preds: dict[str, dict[str, Any]],
    rows_by_id: dict[str, dict[str, Any]],
    extractor: CatalogFeatureExtractorV2,
    incidental_cases: list[dict[str, Any]],
    prereg_cold: set[str],
) -> dict[str, Any]:
    pr_ids = [k for k in oof_preds if rows_by_id[k]["kind"] == "pr"]
    iss_ids = [k for k in oof_preds if rows_by_id[k]["kind"] == "issue"]

    pr_logits = np.stack([oof_preds[k]["pr_cat_logits"] for k in pr_ids])
    pr_true = np.array([PR_CAT_TO_IDX[rows_by_id[k]["category"]] for k in pr_ids])
    t_pr = fit_temperature(pr_logits, pr_true)
    pr_probs = softmax(pr_logits, t_pr)
    pr_hat_neural = pr_probs.argmax(axis=1)
    pr_acc_neural = float((pr_hat_neural == pr_true).mean())

    pr_hat_fused = pr_hat_neural.copy()
    pr_probs_fused = pr_probs.copy()
    rule_hits = rule_ok = 0
    for i, k in enumerate(pr_ids):
        rcat, _ = apply_high_conf_pr_rule(rows_by_id[k])
        if rcat is not None:
            rule_hits += 1
            ridx = PR_CAT_TO_IDX[rcat]
            pr_hat_fused[i] = ridx
            pr_probs_fused[i] = 0.0
            pr_probs_fused[i, ridx] = 0.99
            if ridx == pr_true[i]:
                rule_ok += 1
    pr_acc_fused = float((pr_hat_fused == pr_true).mean())

    b_idx = PR_CAT_TO_IDX["build"]
    b_tp = int(((pr_true == b_idx) & (pr_hat_fused == b_idx)).sum())
    b_fp = int(((pr_true != b_idx) & (pr_hat_fused == b_idx)).sum())
    b_fn = int(((pr_true == b_idx) & (pr_hat_fused != b_idx)).sum())
    build_f1 = 2 * b_tp / max(2 * b_tp + b_fp + b_fn, 1)
    pr_th95, pr_cov95, pr_p95 = fit_selective_threshold(pr_probs_fused, pr_true, 0.95)

    iss_logits = np.stack([oof_preds[k]["issue_cat_logits"] for k in iss_ids])
    iss_true = np.array([ISSUE_CAT_TO_IDX[rows_by_id[k]["category"] or "unclassified"] for k in iss_ids])
    t_iss = fit_temperature(iss_logits, iss_true)
    iss_probs = softmax(iss_logits, t_iss)
    iss_acc = float((iss_probs.argmax(axis=1) == iss_true).mean())
    iss_th95, iss_cov95, iss_p95 = fit_selective_threshold(iss_probs, iss_true, 0.95)

    def tune_comp_th(ids_sub: list[str]) -> tuple[float, dict[str, Any]]:
        best_th, best_m = 0.5, {}
        best_f1 = -1.0
        for th in np.linspace(0.20, 0.90, 29):
            tp = fp = fn = ex = 0
            for k in ids_sub:
                probs = sigmoid(np.array(oof_preds[k]["comp_logits"]))
                p_set = {extractor.labels[i] for i, p in enumerate(probs) if p >= th}
                t_set = set(rows_by_id[k]["components"] or [])
                tp += len(t_set & p_set)
                fp += len(p_set - t_set)
                fn += len(t_set - p_set)
                ex += int(t_set == p_set)
            p_val = tp / max(tp + fp, 1)
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if (f1 > best_f1 + 1e-9) or (abs(f1 - best_f1) <= 1e-9 and p_val > best_m.get("p", -1.0)):
                best_f1, best_th = f1, float(th)
                best_m = {
                    "n": len(ids_sub),
                    "p": round(p_val, 4),
                    "r": round(tp / max(tp + fn, 1), 4),
                    "f1": round(f1, 4),
                    "exact": round(ex / max(len(ids_sub), 1), 4),
                    "tp": tp, "fp": fp, "fn": fn,
                }
        return round(best_th, 3), best_m

    th_comp_pr, m_comp_pr = tune_comp_th(pr_ids)
    th_comp_iss, m_comp_iss = tune_comp_th(iss_ids)
    all_tp = m_comp_pr["tp"] + m_comp_iss["tp"]
    all_fp = m_comp_pr["fp"] + m_comp_iss["fp"]
    all_fn = m_comp_pr["fn"] + m_comp_iss["fn"]
    comp_all_f1 = 2 * all_tp / max(2 * all_tp + all_fp + all_fn, 1)
    comp_all_exact = round(
        (m_comp_pr["exact"] * len(pr_ids) + m_comp_iss["exact"] * len(iss_ids)) / max(len(pr_ids) + len(iss_ids), 1), 4
    )

    neg_tot = neg_vetoed = inc_tp = inc_fp = inc_fn = inc_exact = 0
    for c in incidental_cases:
        if c["id"] not in oof_preds:
            continue
        probs = sigmoid(np.array(oof_preds[c["id"]]["comp_logits"]))
        p_set = {extractor.labels[i] for i, p in enumerate(probs) if p >= th_comp_iss}
        t_set = set(c["true_components"])
        inc_tp += len(t_set & p_set)
        inc_fp += len(p_set - t_set)
        inc_fn += len(t_set - p_set)
        inc_exact += int(t_set == p_set)
        for nm in c.get("mentioned_non_affected", []):
            neg_tot += 1
            if nm not in p_set:
                neg_vetoed += 1
    inc_veto = neg_vetoed / max(neg_tot, 1)
    inc_f1 = 2 * inc_tp / max(2 * inc_tp + inc_fp + inc_fn, 1)
    inc_rec = inc_tp / max(inc_tp + inc_fn, 1)

    cold_tp = cold_fp = cold_fn = 0
    for k in oof_preds:
        th = th_comp_pr if rows_by_id[k]["kind"] == "pr" else th_comp_iss
        probs = sigmoid(np.array(oof_preds[k]["comp_logits"]))
        p_set = {extractor.labels[i] for i, p in enumerate(probs) if p >= th}
        t_set = set(rows_by_id[k]["components"] or [])
        cold_tp += len((t_set & p_set) & prereg_cold)
        cold_fp += len((p_set - t_set) & prereg_cold)
        cold_fn += len((t_set - p_set) & prereg_cold)

    # Fail-closed breaking-change calibration (189-point grid):
    # - review threshold: independent max-F1 (tie-break toward higher precision / threshold)
    # - auto threshold: STRICT precision >= 0.90 AND tp >= 3 AND th >= th_review; if infeasible, FAIL CLOSED (th=1.01, enabled=False)
    bc_true = np.array([1 if rows_by_id[k].get("breaking_change") is True else 0 for k in pr_ids])
    bc_probs = sigmoid(np.array([oof_preds[k]["breaking_logit"] for k in pr_ids]))
    grid = np.linspace(0.05, 0.99, 189)

    best_review_th, best_review_f1, best_review_m = 0.5, -1.0, {}
    for th in grid:
        hat = (bc_probs >= th).astype(np.int64)
        tp = int(((bc_true == 1) & (hat == 1)).sum())
        fp = int(((bc_true == 0) & (hat == 1)).sum())
        fn = int(((bc_true == 1) & (hat == 0)).sum())
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if (f1 > best_review_f1 + 1e-9) or (abs(f1 - best_review_f1) <= 1e-9 and float(th) > best_review_th):
            best_review_f1, best_review_th = f1, float(th)
            best_review_m = {"tp": tp, "fp": fp, "fn": fn, "p": round(p, 4), "r": round(r, 4), "f1": round(f1, 4)}

    best_auto_th = 1.01
    bc_auto_enabled = False
    best_auto_m: dict[str, Any] = {
        "tp": 0,
        "fp": 0,
        "fn": int((bc_true == 1).sum()),
        "p": 0.0,
        "r": 0.0,
        "f1": 0.0,
        "enabled": False,
        "fallback_reason": "infeasible_p90_tp3",
    }
    best_auto_key: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    for th in grid:
        if float(th) < best_review_th - 1e-9:
            continue
        hat = (bc_probs >= th).astype(np.int64)
        tp = int(((bc_true == 1) & (hat == 1)).sum())
        fp = int(((bc_true == 0) & (hat == 1)).sum())
        fn = int(((bc_true == 1) & (hat == 0)).sum())
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if tp >= 3 and p >= 0.90:
            key = (r, p, float(th))
            if key > best_auto_key:
                best_auto_key = key
                best_auto_th = float(th)
                bc_auto_enabled = True
                best_auto_m = {
                    "tp": tp, "fp": fp, "fn": fn,
                    "p": round(p, 4), "r": round(r, 4), "f1": round(f1, 4),
                    "enabled": True,
                }

    composite = (
        0.22 * pr_acc_fused
        + 0.22 * iss_acc
        + 0.30 * comp_all_f1
        + 0.14 * inc_f1
        + 0.12 * best_review_m["f1"]
    )
    return {
        "composite_oof_score": round(composite, 4),
        "calibration": {
            "T_pr": t_pr,
            "T_iss": t_iss,
            "pr_abstain_th_95p": pr_th95,
            "iss_abstain_th_95p": iss_th95,
            "th_comp_pr": th_comp_pr,
            "th_comp_iss": th_comp_iss,
            "th_bc_auto": round(best_auto_th, 3),
            "bc_auto_enabled": bc_auto_enabled,
            "th_bc_review": round(best_review_th, 3),
        },
        "oof_metrics": {
            "pr_cat_acc_neural": round(pr_acc_neural, 4),
            "pr_cat_acc_fused": round(pr_acc_fused, 4),
            "pr_rule_coverage": round(rule_hits / max(len(pr_ids), 1), 4),
            "pr_rule_precision": round(rule_ok / max(rule_hits, 1), 4),
            "pr_build_f1": round(build_f1, 4),
            "pr_cov_at_95p": pr_cov95,
            "issue_cat_acc": round(iss_acc, 4),
            "issue_cov_at_95p": iss_cov95,
            "comp_all_f1": round(comp_all_f1, 4),
            "comp_all_exact": comp_all_exact,
            "comp_pr": m_comp_pr,
            "comp_issue": m_comp_iss,
            "incidental_issue_120": {
                "neg_mentions_total": neg_tot,
                "neg_mentions_vetoed": neg_vetoed,
                "veto_rate": round(inc_veto, 4),
                "true_target_recall": round(inc_rec, 4),
                "micro_f1": round(inc_f1, 4),
                "exact_n": inc_exact,
            },
            "prereg_cold4_oof": {
                "tp": cold_tp, "fp": cold_fp, "fn": cold_fn,
                "p": round(cold_tp / max(cold_tp + cold_fp, 1), 4),
                "r": round(cold_tp / max(cold_tp + cold_fn, 1), 4),
            },
            "breaking_auto_90p": best_auto_m,
            "breaking_review_f1": best_review_m,
        },
    }


def build_grouped_base_folds(
    base_ids: list[str],
    rows_by_id: dict[str, dict[str, Any]],
    issue_pr_links: dict[str, list[dict[str, Any]]],
    n_folds: int = 2,
    seed: int = 20261224,
) -> dict[str, int]:
    """
    Group linked Issue-PR pairs and identical-title duplicates via Union-Find,
    then assign groups deterministically into balanced stratified folds.
    """
    base_set = set(base_ids)
    parent = {rid: rid for rid in base_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Link issues with their fixing PRs inside base
    for iss_id, links in issue_pr_links.items():
        if iss_id not in base_set:
            continue
        for pl in links:
            pr_id = pl.get("pr_id")
            if pr_id in base_set:
                union(iss_id, pr_id)

    # Link exact normalized-title duplicates inside base
    title_first: dict[tuple[str, str], str] = {}
    for rid in base_ids:
        r = rows_by_id[rid]
        t_norm = (r.get("title") or "").strip().lower()
        if len(t_norm) >= 12:
            key = (r["kind"], t_norm)
            if key in title_first:
                union(title_first[key], rid)
            else:
                title_first[key] = rid

    groups: dict[str, list[str]] = {}
    for rid in base_ids:
        groups.setdefault(find(rid), []).append(rid)

    grp_list = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    rng = random.Random(seed)
    # Shuffle ties of equal size deterministically
    by_sz: dict[int, list[list[str]]] = {}
    for g in grp_list:
        by_sz.setdefault(len(g), []).append(g)
    ordered_grps: list[list[str]] = []
    for sz in sorted(by_sz.keys(), reverse=True):
        bucket = by_sz[sz]
        rng.shuffle(bucket)
        ordered_grps.extend(bucket)

    fold_counts = [0] * n_folds
    fold_of: dict[str, int] = {}
    for g in ordered_grps:
        f = min(range(n_folds), key=lambda i: fold_counts[i])
        for rid in g:
            fold_of[rid] = f
        fold_counts[f] += len(g)
    return fold_of


def parse_teacher_specs(spec_str: str) -> list[dict[str, Any]]:
    """
    Format: 'model_tag:model_id:rank:track:seed:preadapt_seed:lr:weight,...'
    Example: '68m:jhu-clsp/ettin-encoder-68m:320:infonce:42:42:1.5e-4:1.5'
    """
    out: list[dict[str, Any]] = []
    for chunk in spec_str.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(":")
        assert len(parts) == 8, f"Bad teacher spec (need 8 colon fields): {chunk}"
        mtag, mid, rank_s, track, seed_s, pseed_s, lr_s, w_s = parts
        out.append({
            "model_tag": "" if mtag in ("17m", "none", "-") else mtag,
            "display_tag": mtag,
            "model_id": mid,
            "rank": int(rank_s),
            "track": track,
            "seed": int(seed_s),
            "preadapt_seed": int(pseed_s),
            "lr": float(lr_s),
            "weight": float(w_s),
        })
    return out


def attach_teacher_bank(
    base_examples: list[dict[str, Any]],
    bank_path: Path,
    extractor: CatalogFeatureExtractorV2,
    masked_comps: set[str],
    expected_kd_cat_temp: float | None = None,
    expected_teacher_weight: float = 0.0,
) -> int:
    npz = np.load(bank_path, allow_pickle=False)
    ids = [str(x) for x in npz["ids"].tolist()]
    id_to_pos = {rid: i for i, rid in enumerate(ids)}
    if "catalog_labels" in npz.files:
        bank_labels = [str(x) for x in npz["catalog_labels"].tolist()]
        assert bank_labels == extractor.labels, "Teacher bank catalog_labels order/content mismatch!"
    if expected_kd_cat_temp is not None and "kd_cat_temp" in npz.files:
        bank_temp = float(npz["kd_cat_temp"][0])
        assert abs(bank_temp - expected_kd_cat_temp) < 1e-4, (
            f"Teacher bank kd_cat_temp={bank_temp} != student --kd-cat-temp={expected_kd_cat_temp}"
        )
    if expected_teacher_weight > 0.0 and "w_base_total" in npz.files:
        w_tot = npz["w_base_total"].astype(np.float64)
        assert np.allclose(w_tot, expected_teacher_weight, atol=1e-4), (
            f"Teacher bank weight mismatch: min={w_tot.min():.4f}, max={w_tot.max():.4f}, expected={expected_teacher_weight}"
        )

    q_pr = npz["q_pr"].astype(np.float32)
    q_iss = npz["q_iss"].astype(np.float32)
    q_comp = npz["q_comp"].astype(np.float32)
    q_bc = npz["q_bc"].astype(np.float32)
    elig = npz["comp_kd_eligible"].astype(np.float32)
    for name, arr in (("q_pr", q_pr), ("q_iss", q_iss), ("q_comp", q_comp), ("q_bc", q_bc)):
        assert np.all(np.isfinite(arr)), f"Non-finite values in teacher bank array {name}!"

    matched = 0
    missing_ids: list[str] = []
    for ex in base_examples:
        pos = id_to_pos.get(ex["id"])
        if pos is None:
            missing_ids.append(ex["id"])
            continue
        ex["has_kd"] = 1.0
        ex["kd_pr"] = q_pr[pos].copy()
        ex["kd_iss"] = q_iss[pos].copy()
        ex["kd_comp"] = q_comp[pos].copy()
        e_vec = elig[pos].copy()
        for mc in masked_comps:
            if mc in extractor.label_to_idx:
                e_vec[extractor.label_to_idx[mc]] = 0.0
        ex["kd_comp_elig"] = e_vec
        ex["kd_bc"] = float(q_bc[pos])
        matched += 1
    assert not missing_ids, (
        f"Teacher bank {bank_path} missing {len(missing_ids)}/{len(base_examples)} base rows! "
        f"Sample missing: {missing_ids[:5]}"
    )
    return matched


def run_build_teacher_bank(
    args: argparse.Namespace,
    data: dict[str, Any],
    extractor: CatalogFeatureExtractorV2,
    catalog_descs: list[str],
    base_ids: list[str],
    cal_set: set[str],
    masked_comps: set[str],
) -> None:
    """
    Zero-leakage grouped K-fold cross-fitted teacher bank over `base` ONLY.
    - ZERO exposure to all 567 `cal_set` items in every teacher fit.
    - Grouped Issue-PR links and duplicate titles stay in the same fold.
    - Links pointing outside the training fold are pruned, and author_bc_weights recomputed per fold.
    - Computes softened ensemble probabilities (T_cat=kd_cat_temp, T_comp=1.0, T_bc=1.0)
      plus per-fold positive-support eligibility mask and a zero-exposure cal_set OOF audit.
    """
    t0 = time.perf_counter()
    rows_by_id = data["rows_by_id"]
    teachers = parse_teacher_specs(args.teacher_specs)
    assert teachers, "Provide --teacher-specs for build_teacher_bank"
    n_folds = args.teacher_folds
    fold_of = build_grouped_base_folds(base_ids, rows_by_id, data["issue_pr_links"], n_folds=n_folds)
    n_base = len(base_ids)
    n_c = len(extractor.labels)
    id_to_idx = {rid: i for i, rid in enumerate(base_ids)}

    q_pr_acc = np.zeros((n_base, len(PR_CATS)), dtype=np.float64)
    q_iss_acc = np.zeros((n_base, len(ISSUE_CATS)), dtype=np.float64)
    q_comp_acc = np.zeros((n_base, n_c), dtype=np.float64)
    q_bc_acc = np.zeros((n_base,), dtype=np.float64)
    w_base_acc = np.zeros((n_base,), dtype=np.float64)
    elig_base = np.zeros((n_base, n_c), dtype=np.float32)

    # Also track zero-exposure predictions on cal_set (averaged across all teachers & folds)
    cal_ids = sorted(cal_set)
    cal_pr_logits_acc = {k: np.zeros(len(PR_CATS), dtype=np.float64) for k in cal_ids}
    cal_iss_logits_acc = {k: np.zeros(len(ISSUE_CATS), dtype=np.float64) for k in cal_ids}
    cal_comp_logits_acc = {k: np.zeros(n_c, dtype=np.float64) for k in cal_ids}
    cal_bc_logits_acc = {k: 0.0 for k in cal_ids}
    cal_w_total = 0.0

    local_only = os.environ.get("HF_LOCAL_ONLY", "0") == "1"
    tok = AutoTokenizer.from_pretrained(teachers[0]["model_id"], local_files_only=local_only)

    rng_syn = random.Random(args.seed + 777)
    syn_pool = list(data["syn_rows"])
    if args.require_full_relabel and args.syn_count > 0:
        assert len(syn_pool) >= args.syn_count, (
            f"syn_pool ({data['syn_pool_path']}) has only {len(syn_pool)} rows < requested --syn-count {args.syn_count}"
        )
    rng_syn.shuffle(syn_pool)
    chosen_syn = syn_pool if args.syn_count < 0 else syn_pool[: min(args.syn_count, len(syn_pool))]
    n_v4cf = sum(1 for r in chosen_syn if str(r.get("id", "")).startswith("v4cf:"))
    fold_stats: list[dict[str, int]] = []
    for f in range(n_folds):
        f_ids = [rid for rid in base_ids if fold_of[rid] == f]
        fold_stats.append({
            "fold": f,
            "total": len(f_ids),
            "pr": sum(1 for rid in f_ids if rows_by_id[rid]["kind"] == "pr"),
            "issue": sum(1 for rid in f_ids if rows_by_id[rid]["kind"] == "issue"),
            "build_pr": sum(1 for rid in f_ids if rows_by_id[rid]["kind"] == "pr" and rows_by_id[rid].get("category") == "build"),
            "bc_pos": sum(1 for rid in f_ids if rows_by_id[rid].get("breaking_change") is True),
        })

    # Pre-build & tokenize cal_set once for zero-exposure teacher evaluation
    cal_eval_ex = [
        build_v3_example(
            rows_by_id[k], extractor,
            aux_probs=None, relabel=None, adj=None, pr_path_sig=None, issue_links=None,
            sample_weight=1.0, author_bc_weights={}, is_synthetic=False,
            masked_comps=masked_comps or None,
        )
        for k in cal_ids
    ]
    pretokenize_v3(cal_eval_ex, tok, extractor, max_len=384)

    print(
        f"[TEACHER BANK] Building {n_folds}-fold grouped cross-fit bank: "
        f"base={n_base}, zero_exposure_cal={len(cal_ids)}, syn={len(chosen_syn)} (v4cf={n_v4cf}), "
        f"teachers={len(teachers)}, syn_pool={data['syn_pool_path']}\n"
        f"  fold balance: {fold_stats}",
        flush=True,
    )

    for fold in range(n_folds):
        val_ids = [rid for rid in base_ids if fold_of[rid] == fold]
        tr_ids = [rid for rid in base_ids if fold_of[rid] != fold]
        tr_set = set(tr_ids)

        # Recompute author_bc_weights strictly on tr_ids
        a_cnt = Counter(
            rows_by_id[k].get("author") or "unknown"
            for k in tr_ids
            if rows_by_id[k]["kind"] == "pr"
            and rows_by_id[k].get("split_src") == "unlabeled"
            and rows_by_id[k].get("breaking_change") is True
        )
        fold_author_w = {a: 1.0 / math.sqrt(cnt) for a, cnt in a_cnt.items()}

        # Prune issue_pr_links so training fold never imports gold from held-out or cal PRs
        def _safe_links(rid: str) -> list[dict[str, Any]] | None:
            lks = data["issue_pr_links"].get(rid)
            if not lks:
                return None
            kept = [pl for pl in lks if pl.get("pr_id") in tr_set]
            return kept or None

        rng_m = random.Random(20261224 + fold)
        tr_ex = [
            build_v3_example(
                mirror_row_core_to_rust(rows_by_id[k]) if (args.rust_mirror_prob > 0 and rng_m.random() < args.rust_mirror_prob) else rows_by_id[k],
                extractor,
                aux_probs=data["aux_probs_by_id"].get(k),
                relabel=data["relabel_by_id"].get(k),
                adj=data["adjudicated_by_id"].get(k),
                pr_path_sig=data["hist_pr_truth"].get(k),
                issue_links=_safe_links(k),
                sample_weight=1.0,
                author_bc_weights=fold_author_w,
                is_synthetic=False,
                masked_comps=masked_comps or None,
            )
            for k in tr_ids
        ]
        syn_ex = [
            build_v3_example(
                r, extractor,
                aux_probs=None, relabel=None, adj=None, pr_path_sig=None, issue_links=None,
                sample_weight=0.90, author_bc_weights=fold_author_w,
                is_synthetic=True, masked_comps=masked_comps or None,
            )
            for r in chosen_syn
        ]
        val_ex = [
            build_v3_example(
                rows_by_id[k], extractor,
                aux_probs=None, relabel=None, adj=None, pr_path_sig=None, issue_links=None,
                sample_weight=1.0, author_bc_weights={},
                is_synthetic=False, masked_comps=masked_comps or None,
            )
            for k in val_ids
        ]
        pretokenize_v3(tr_ex + syn_ex + val_ex, tok, extractor, max_len=384)

        # Positive-support eligibility per component in this training fold (audit safeguard)
        pos_counts = np.zeros(n_c, dtype=np.float32)
        for ex in tr_ex + syn_ex:
            if ex["comp_valid"] > 0:
                pos_counts += ex["comp_pos_mask"]
        fold_elig = (pos_counts >= 1.0).astype(np.float32)
        for mc in masked_comps:
            if mc in extractor.label_to_idx:
                fold_elig[extractor.label_to_idx[mc]] = 0.0
        for rid in val_ids:
            elig_base[id_to_idx[rid]] = fold_elig

        phase1_ex = tr_ex + syn_ex
        phase2_ex = [x for x in tr_ex if x["is_trusted_stage2"]] + [
            x for x in syn_ex if x["id"].startswith(("cf_", "v3cf:", "v4cf:"))
        ]
        eval_combined = val_ex + cal_eval_ex

        for ti, ts in enumerate(teachers):
            tf = time.perf_counter()
            _, preds = train_two_stage_model(
                phase1_ex, phase2_ex, eval_combined, catalog_descs,
                track=ts["track"],
                seed=ts["seed"] + fold * 13,
                preadapt_seed=ts["preadapt_seed"],
                rank=ts["rank"],
                phase1_epochs=args.phase1_epochs,
                phase2_epochs=args.phase2_epochs,
                batch_size=args.batch_size,
                lr=ts["lr"],
                device=args.device,
                model_id=ts["model_id"],
                model_tag=ts["model_tag"],
                preadapt_suffix=args.preadapt_suffix,
                use_phase1_kd=False,
                phase2_soup_k=1,
            )
            w = ts["weight"]
            for rid in val_ids:
                p = preds[rid]
                idx = id_to_idx[rid]
                q_pr_acc[idx] += w * softmax(np.array(p["pr_cat_logits"], dtype=np.float64), args.kd_cat_temp)
                q_iss_acc[idx] += w * softmax(np.array(p["issue_cat_logits"], dtype=np.float64), args.kd_cat_temp)
                q_comp_acc[idx] += w * sigmoid(np.array(p["comp_logits"], dtype=np.float64))
                q_bc_acc[idx] += w * float(sigmoid(np.array(p["breaking_logit"], dtype=np.float64)))
                w_base_acc[idx] += w

            for cid in cal_ids:
                p = preds[cid]
                cal_pr_logits_acc[cid] += w * np.array(p["pr_cat_logits"], dtype=np.float64)
                cal_iss_logits_acc[cid] += w * np.array(p["issue_cat_logits"], dtype=np.float64)
                cal_comp_logits_acc[cid] += w * np.array(p["comp_logits"], dtype=np.float64)
                cal_bc_logits_acc[cid] += w * float(p["breaking_logit"])
            cal_w_total += w

            print(
                f"  [TEACHER fold {fold}/{n_folds-1} ({ti+1}/{len(teachers)}) "
                f"{ts['display_tag']}_{ts['track']}_s{ts['seed']} w={w}] "
                f"done in {time.perf_counter() - tf:.1f}s (train={len(tr_ids)}, pred_base={len(val_ids)})",
                flush=True,
            )

    assert np.all(w_base_acc > 0), "Every base item must receive out-of-sample teacher predictions!"
    for name, arr in (("q_pr_acc", q_pr_acc), ("q_iss_acc", q_iss_acc), ("q_comp_acc", q_comp_acc), ("q_bc_acc", q_bc_acc)):
        assert np.all(np.isfinite(arr)), f"Non-finite values in teacher accumulator {name}!"
    part_tag = args.part_tag or Path(args.teacher_part_out or args.teacher_bank_out).stem
    if args.teacher_part_out:
        part_p = Path(args.teacher_part_out)
        part_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            part_p,
            ids=np.array(base_ids),
            catalog_labels=np.array(extractor.labels),
            part_tag=np.array([part_tag]),
            n_folds=np.array([n_folds], dtype=np.int32),
            syn_pool_count=np.array([len(chosen_syn)], dtype=np.int32),
            syn_pool_name=np.array([Path(data["syn_pool_path"]).name]),
            teacher_specs_str=np.array([args.teacher_specs]),
            q_pr_acc=q_pr_acc.astype(np.float32),
            q_iss_acc=q_iss_acc.astype(np.float32),
            q_comp_acc=q_comp_acc.astype(np.float32),
            q_bc_acc=q_bc_acc.astype(np.float32),
            w_base_acc=w_base_acc.astype(np.float32),
            comp_kd_eligible=elig_base.astype(np.uint8),
            cal_ids=np.array(cal_ids),
            cal_pr_acc=np.stack([cal_pr_logits_acc[c] for c in cal_ids]).astype(np.float32),
            cal_iss_acc=np.stack([cal_iss_logits_acc[c] for c in cal_ids]).astype(np.float32),
            cal_comp_acc=np.stack([cal_comp_logits_acc[c] for c in cal_ids]).astype(np.float32),
            cal_bc_acc=np.array([cal_bc_logits_acc[c] for c in cal_ids], dtype=np.float32),
            cal_w_total=np.array([cal_w_total], dtype=np.float64),
            kd_cat_temp=np.array([args.kd_cat_temp], dtype=np.float32),
        )
        print(f"Saved partial teacher accumulator {part_p} (part_tag={part_tag}, {part_p.stat().st_size / (1024*1024):.2f} MB)", flush=True)

    q_pr = (q_pr_acc / w_base_acc[:, None]).astype(np.float16)
    q_iss = (q_iss_acc / w_base_acc[:, None]).astype(np.float16)
    q_comp = (q_comp_acc / w_base_acc[:, None]).astype(np.float16)
    q_bc = (q_bc_acc / w_base_acc).astype(np.float16)

    out_path = Path(args.teacher_bank_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        ids=np.array(base_ids),
        catalog_labels=np.array(extractor.labels),
        part_tags=np.array([part_tag]),
        n_folds=np.array([n_folds], dtype=np.int32),
        syn_pool_count=np.array([len(chosen_syn)], dtype=np.int32),
        w_base_total=w_base_acc.astype(np.float32),
        q_pr=q_pr,
        q_iss=q_iss,
        q_comp=q_comp,
        q_bc=q_bc,
        comp_kd_eligible=elig_base.astype(np.uint8),
        kd_cat_temp=np.array([args.kd_cat_temp], dtype=np.float32),
    )

    # Zero-exposure cal_set audit (NO teacher ever saw a single cal_set row!)
    cal_ens_preds = {
        cid: {
            "pr_cat_logits": (cal_pr_logits_acc[cid] / cal_w_total).tolist(),
            "issue_cat_logits": (cal_iss_logits_acc[cid] / cal_w_total).tolist(),
            "comp_logits": (cal_comp_logits_acc[cid] / cal_w_total).tolist(),
            "breaking_logit": float(cal_bc_logits_acc[cid] / cal_w_total),
        }
        for cid in cal_ids
    }
    cal_audit = calibrate_and_score_oof_v3(
        cal_ens_preds, rows_by_id, extractor, data["incidental_eval"],
        set(data["manifest_v2"]["preregistered_dev_cold_holdout"]),
    )
    cal_audit["teacher_specs"] = teachers
    cal_audit["n_folds"] = n_folds
    cal_audit["n_base"] = n_base
    cal_audit["bank_path"] = str(out_path)
    cal_audit["bank_size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 2)
    cal_audit["elapsed_s"] = round(time.perf_counter() - t0, 1)
    audit_path = RESULTS_DIR / f"teacher_bank_zero_cal_audit{args.tag_suffix}.json"
    audit_path.write_text(json.dumps(cal_audit, indent=2), encoding="utf-8")
    print(
        f"\n=== TEACHER BANK COMPLETE ({out_path}, {cal_audit['bank_size_mb']} MB, {cal_audit['elapsed_s']}s) ===\n"
        f"Zero-exposure cal_set OOF={cal_audit['composite_oof_score']:.4f} | "
        f"PR={cal_audit['oof_metrics']['pr_cat_acc_fused']:.4f} | "
        f"Iss={cal_audit['oof_metrics']['issue_cat_acc']:.4f} | "
        f"Comp={cal_audit['oof_metrics']['comp_all_f1']:.4f} | "
        f"Veto={cal_audit['oof_metrics']['incidental_issue_120']['veto_rate']:.4f} | "
        f"BC_rev={cal_audit['oof_metrics']['breaking_review_f1']['f1']:.4f}",
        flush=True,
    )


def run_merge_teacher_banks(
    args: argparse.Namespace,
    data: dict[str, Any],
    extractor: CatalogFeatureExtractorV2,
) -> None:
    part_paths = [Path(p.strip()) for p in args.teacher_parts.split(",") if p.strip()]
    assert len(part_paths) >= 2, f"Need >=2 parts to merge, got {part_paths}"
    parts = [np.load(p, allow_pickle=False) for p in part_paths]
    ids = [str(x) for x in parts[0]["ids"].tolist()]
    cal_ids = [str(x) for x in parts[0]["cal_ids"].tolist()]
    t0 = float(parts[0]["kd_cat_temp"][0])
    seen_tags: set[str] = set()
    part_tags: list[str] = []
    n_folds_0 = int(parts[0]["n_folds"][0]) if "n_folds" in parts[0].files else None
    syn_cnt_0 = int(parts[0]["syn_pool_count"][0]) if "syn_pool_count" in parts[0].files else None
    cat_labels_0 = [str(x) for x in parts[0]["catalog_labels"].tolist()] if "catalog_labels" in parts[0].files else extractor.labels
    assert cat_labels_0 == extractor.labels, "Part 0 catalog_labels != current extractor catalog!"

    for idx, pt in enumerate(parts):
        assert [str(x) for x in pt["ids"].tolist()] == ids, f"base ids mismatch in part {idx}"
        assert [str(x) for x in pt["cal_ids"].tolist()] == cal_ids, f"cal ids mismatch in part {idx}"
        t_i = float(pt["kd_cat_temp"][0])
        assert abs(t_i - t0) < 1e-4, f"kd_cat_temp mismatch in part {idx}: {t_i} vs {t0}"
        if "catalog_labels" in pt.files:
            assert [str(x) for x in pt["catalog_labels"].tolist()] == cat_labels_0, f"catalog_labels mismatch in part {idx}"
        if n_folds_0 is not None and "n_folds" in pt.files:
            assert int(pt["n_folds"][0]) == n_folds_0, f"n_folds mismatch in part {idx}: {int(pt['n_folds'][0])} vs {n_folds_0}"
        if syn_cnt_0 is not None and "syn_pool_count" in pt.files:
            assert int(pt["syn_pool_count"][0]) == syn_cnt_0, f"syn_pool_count mismatch in part {idx}"
        ptag = str(pt["part_tag"][0]) if "part_tag" in pt.files else part_paths[idx].stem
        assert ptag not in seen_tags, f"Duplicate teacher part_tag detected during merge: {ptag}"
        seen_tags.add(ptag)
        part_tags.append(ptag)
        for arr_k in ("q_pr_acc", "q_iss_acc", "q_comp_acc", "q_bc_acc", "w_base_acc"):
            assert np.all(np.isfinite(pt[arr_k])), f"Non-finite values in part {idx} ({ptag}) array {arr_k}"

    q_pr_acc = sum(pt["q_pr_acc"].astype(np.float64) for pt in parts)
    q_iss_acc = sum(pt["q_iss_acc"].astype(np.float64) for pt in parts)
    q_comp_acc = sum(pt["q_comp_acc"].astype(np.float64) for pt in parts)
    q_bc_acc = sum(pt["q_bc_acc"].astype(np.float64) for pt in parts)
    w_base_acc = sum(pt["w_base_acc"].astype(np.float64) for pt in parts)
    assert np.all(w_base_acc > 0), "Merged teacher bank has zero weight on some base items!"
    if args.expected_teacher_weight > 0.0:
        assert np.allclose(w_base_acc, args.expected_teacher_weight, atol=1e-4), (
            f"Merged weight mismatch: min={w_base_acc.min():.4f}, max={w_base_acc.max():.4f}, expected={args.expected_teacher_weight}"
        )
    elig = np.minimum.reduce([pt["comp_kd_eligible"].astype(np.uint8) for pt in parts])

    out_path = Path(args.teacher_bank_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        ids=np.array(ids),
        catalog_labels=np.array(cat_labels_0),
        part_tags=np.array(part_tags),
        n_folds=np.array([n_folds_0 or args.teacher_folds], dtype=np.int32),
        syn_pool_count=np.array([syn_cnt_0 or 0], dtype=np.int32),
        w_base_total=w_base_acc.astype(np.float32),
        q_pr=(q_pr_acc / w_base_acc[:, None]).astype(np.float16),
        q_iss=(q_iss_acc / w_base_acc[:, None]).astype(np.float16),
        q_comp=(q_comp_acc / w_base_acc[:, None]).astype(np.float16),
        q_bc=(q_bc_acc / w_base_acc).astype(np.float16),
        comp_kd_eligible=elig,
        kd_cat_temp=parts[0]["kd_cat_temp"],
    )

    cal_pr = sum(pt["cal_pr_acc"].astype(np.float64) for pt in parts)
    cal_iss = sum(pt["cal_iss_acc"].astype(np.float64) for pt in parts)
    cal_comp = sum(pt["cal_comp_acc"].astype(np.float64) for pt in parts)
    cal_bc = sum(pt["cal_bc_acc"].astype(np.float64) for pt in parts)
    cal_w = float(sum(float(pt["cal_w_total"][0]) for pt in parts))
    cal_ens_preds = {
        cid: {
            "pr_cat_logits": (cal_pr[i] / cal_w).tolist(),
            "issue_cat_logits": (cal_iss[i] / cal_w).tolist(),
            "comp_logits": (cal_comp[i] / cal_w).tolist(),
            "breaking_logit": float(cal_bc[i] / cal_w),
        }
        for i, cid in enumerate(cal_ids)
    }
    cal_audit = calibrate_and_score_oof_v3(
        cal_ens_preds, data["rows_by_id"], extractor, data["incidental_eval"],
        set(data["manifest_v2"]["preregistered_dev_cold_holdout"]),
    )
    cal_audit["merged_parts"] = [str(p) for p in part_paths]
    cal_audit["bank_path"] = str(out_path)
    cal_audit["bank_size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 2)
    audit_path = RESULTS_DIR / f"teacher_bank_zero_cal_audit{args.tag_suffix}.json"
    audit_path.write_text(json.dumps(cal_audit, indent=2), encoding="utf-8")
    print(
        f"=== MERGED TEACHER BANK ({out_path}, {cal_audit['bank_size_mb']} MB, parts={len(parts)}) ===\n"
        f"Zero-exposure cal_set OOF={cal_audit['composite_oof_score']:.4f} | "
        f"PR={cal_audit['oof_metrics']['pr_cat_acc_fused']:.4f} | "
        f"Iss={cal_audit['oof_metrics']['issue_cat_acc']:.4f} | "
        f"Comp={cal_audit['oof_metrics']['comp_all_f1']:.4f} | "
        f"Veto={cal_audit['oof_metrics']['incidental_issue_120']['veto_rate']:.4f} | "
        f"BC_rev={cal_audit['oof_metrics']['breaking_review_f1']['f1']:.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["a", "jepa", "mlm_then_jepa", "jepa_mlm", "infonce"], default="infonce")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preadapt-seed", type=int, default=None)
    parser.add_argument("--syn-count", type=int, default=3503)
    parser.add_argument("--syn-pool", type=str, default="")
    parser.add_argument("--preadapt-suffix", type=str, default="")
    parser.add_argument("--rust-mirror-prob", type=float, default=0.0)
    parser.add_argument("--phase1-epochs", type=int, default=3)
    parser.add_argument("--phase2-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--rank", type=int, default=208)
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--model-tag", type=str, default="")
    parser.add_argument("--mode", choices=["oof", "final", "build_teacher_bank", "merge_teacher_banks"], required=True)
    parser.add_argument("--mask-prereg-cold", action="store_true")
    parser.add_argument("--mask-cold4", action="store_true")
    parser.add_argument("--tag-suffix", type=str, default="")
    parser.add_argument("--teacher-specs", type=str, default="")
    parser.add_argument("--teacher-folds", type=int, default=2)
    parser.add_argument("--teacher-bank-out", type=str, default=str(ARTIFACTS_DIR / "teacher_bank_multiscale_v3.npz"))
    parser.add_argument("--teacher-part-out", type=str, default="")
    parser.add_argument("--part-tag", type=str, default="")
    parser.add_argument("--expected-teacher-weight", type=float, default=0.0)
    parser.add_argument("--relabel-jsonl", type=str, default="", help="Optional pre-cutoff 3-state relabel JSONL from relabel_openai_compat.py")
    parser.add_argument("--require-full-relabel", action="store_true")
    parser.add_argument("--teacher-parts", type=str, default="")
    parser.add_argument("--teacher-bank", type=str, default="")
    parser.add_argument("--kd-cat-w", type=float, default=0.30)
    parser.add_argument("--kd-comp-w", type=float, default=0.20)
    parser.add_argument("--kd-bc-w", type=float, default=0.10)
    parser.add_argument("--kd-cat-temp", type=float, default=2.0)
    parser.add_argument("--phase2-soup-k", type=int, default=1)
    parser.add_argument("--save-fp32", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.device.startswith("cuda") and torch.cuda.is_available():
        _warm = torch.zeros(1, device="cuda")
        del _warm

    preadapt_seed = args.preadapt_seed if args.preadapt_seed is not None else args.seed
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_v3_data(syn_pool_path=args.syn_pool or None, relabel_jsonl=args.relabel_jsonl or None, require_full_relabel=args.require_full_relabel)
    catalog = data["catalog"]
    catalog_descs = [c["description"] for c in catalog]
    extractor = CatalogFeatureExtractorV2(catalog)
    rows_by_id = data["rows_by_id"]
    manifest_v1 = data["manifest_v1"]
    manifest_v2 = data["manifest_v2"]

    masked_comps: set[str] = set()
    if args.mask_prereg_cold:
        masked_comps |= set(manifest_v2["preregistered_dev_cold_holdout"])
    if args.mask_cold4:
        masked_comps |= set(manifest_v1["cold_start"]["test_unseen_in_kept_train_and_val"])

    cal_folds = manifest_v1["oof_5fold"]["assignments"]
    cal_set = set(manifest_v1["ids"]["calibration_pool"])
    assert set(cal_folds.keys()) == cal_set and len(cal_folds) == len(cal_set), (
        f"cal_folds ({len(cal_folds)}) does not exactly cover cal_set ({len(cal_set)})!"
    )
    cal_ids_sorted = sorted(cal_set)
    base_ids = sorted(k for k in rows_by_id.keys() if k not in cal_set)
    base_set = set(base_ids)

    if args.mode == "build_teacher_bank":
        run_build_teacher_bank(args, data, extractor, catalog_descs, base_ids, cal_set, masked_comps)
        return
    if args.mode == "merge_teacher_banks":
        run_merge_teacher_banks(args, data, extractor)
        return

    author_counts = Counter(
        rows_by_id[k].get("author") or "unknown"
        for k in base_ids
        if rows_by_id[k]["kind"] == "pr"
        and rows_by_id[k].get("split_src") == "unlabeled"
        and rows_by_id[k].get("breaking_change") is True
    )
    author_bc_weights = {a: 1.0 / math.sqrt(cnt) for a, cnt in author_counts.items()}

    print(
        f"Building v3 full-3-state LLM relabel features: base={len(base_ids)}, relabel_covered={len(data['relabel_by_id'])} ({Path(data['relabel_path']).name}), "
        f"cal={len(cal_set)}, syn_pool={len(data['syn_rows'])} ({Path(data['syn_pool_path']).name})...",
        flush=True,
    )
    local_only = os.environ.get("HF_LOCAL_ONLY", "0") == "1"
    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=local_only)

    # Zero-cal-leakage guard: prune base Issue-PR links strictly to base_set (never import held-out cal_set PR gold!)
    pruned_cal_links = 0
    safe_base_links: dict[str, list[dict[str, Any]]] = {}
    for rid in base_ids:
        raw_lks = data["issue_pr_links"].get(rid)
        if not raw_lks:
            continue
        kept = [pl for pl in raw_lks if pl.get("pr_id") in base_set]
        pruned_cal_links += sum(1 for pl in raw_lks if pl.get("pr_id") in cal_set)
        if kept:
            safe_base_links[rid] = kept
    assert all(
        pl.get("pr_id") not in cal_set
        for lks in safe_base_links.values()
        for pl in lks
    ), "BUG: cal_set PR leaked into base Issue links!"
    if pruned_cal_links > 0:
        print(f"  [ZERO-LEAK GUARD] Pruned {pruned_cal_links} base->cal Issue-PR links from student base supervision.", flush=True)

    def make_ex(r: dict[str, Any], w: float, is_syn: bool = False, allow_links: bool = True) -> dict[str, Any]:
        rid = r["id"]
        return build_v3_example(
            r,
            extractor=extractor,
            aux_probs=data["aux_probs_by_id"].get(rid),
            relabel=data["relabel_by_id"].get(rid),
            adj=data["adjudicated_by_id"].get(rid),
            pr_path_sig=data["hist_pr_truth"].get(rid),
            issue_links=(safe_base_links.get(rid) if (allow_links and not is_syn) else None),
            sample_weight=w,
            author_bc_weights=author_bc_weights,
            is_synthetic=is_syn,
            masked_comps=masked_comps or None,
        )

    rng_mirror = random.Random(args.seed + 20261224)
    base_examples = [
        make_ex(
            mirror_row_core_to_rust(rows_by_id[k]) if (args.rust_mirror_prob > 0 and rng_mirror.random() < args.rust_mirror_prob) else rows_by_id[k],
            1.0,
            allow_links=True,
        )
        for k in base_ids
    ]
    cal_examples_by_id = {k: make_ex(rows_by_id[k], 3.0, allow_links=False) for k in cal_ids_sorted}

    use_phase1_kd = bool(args.teacher_bank)
    if use_phase1_kd:
        matched_kd = attach_teacher_bank(
            base_examples,
            Path(args.teacher_bank),
            extractor,
            masked_comps,
            expected_kd_cat_temp=args.kd_cat_temp,
            expected_teacher_weight=args.expected_teacher_weight,
        )
        print(f"Attached zero-leakage teacher bank ({args.teacher_bank}): matched {matched_kd}/{len(base_examples)} base rows (cal & syn stay pure ground truth)", flush=True)

    rng = random.Random(args.seed + 777)
    syn_pool = list(data["syn_rows"])
    if args.require_full_relabel and args.syn_count > 0:
        assert len(syn_pool) >= args.syn_count, (
            f"syn_pool ({data['syn_pool_path']}) has only {len(syn_pool)} rows < requested --syn-count {args.syn_count}"
        )
    rng.shuffle(syn_pool)
    chosen_syn = syn_pool if args.syn_count < 0 else syn_pool[: min(args.syn_count, len(syn_pool))]
    syn_examples = [make_ex(r, 0.90, is_syn=True, allow_links=False) for r in chosen_syn]

    all_to_tok = base_examples + list(cal_examples_by_id.values()) + syn_examples
    pretokenize_v3(all_to_tok, tok, extractor, max_len=384)

    cold_tag = ("_prereg" if args.mask_prereg_cold else "") + ("_cold4" if args.mask_cold4 else "")
    mtag = f"{args.model_tag}_" if args.model_tag else ""
    tag = f"v3_{mtag}{args.track}_s{args.seed}{cold_tag}{args.tag_suffix}"
    print(
        f"Running v3 tag={tag} | model={args.model_id} rank={args.rank} | mode={args.mode} | "
        f"kd={use_phase1_kd} soup_k={args.phase2_soup_k} | syn={len(chosen_syn)} | phase1={args.phase1_epochs}ep phase2={args.phase2_epochs}ep",
        flush=True,
    )

    t0 = time.perf_counter()
    if args.mode == "oof":
        oof_preds: dict[str, dict[str, Any]] = {}
        for fold in range(5):
            tf = time.perf_counter()
            val_ids = [k for k, f in cal_folds.items() if f == fold]
            tr_cal_ids = [k for k, f in cal_folds.items() if f != fold]

            phase1_ex = base_examples + [cal_examples_by_id[k] for k in tr_cal_ids] + syn_examples
            phase2_ex = (
                [x for x in base_examples if x["is_trusted_stage2"]]
                + [cal_examples_by_id[k] for k in tr_cal_ids]
                + [x for x in syn_examples if x["id"].startswith(("cf_", "v3cf:", "v4cf:"))]
            )
            val_ex = [cal_examples_by_id[k] for k in val_ids]

            _, fold_preds = train_two_stage_model(
                phase1_ex, phase2_ex, val_ex, catalog_descs,
                args.track, args.seed + fold, preadapt_seed, args.rank,
                args.phase1_epochs, args.phase2_epochs, args.batch_size, args.lr, args.device,
                model_id=args.model_id, model_tag=args.model_tag,
                preadapt_suffix=args.preadapt_suffix,
                use_phase1_kd=use_phase1_kd,
                kd_cat_w=args.kd_cat_w,
                kd_comp_w=args.kd_comp_w,
                kd_bc_w=args.kd_bc_w,
                kd_cat_temp=args.kd_cat_temp,
                phase2_soup_k=args.phase2_soup_k,
            )
            oof_preds.update(fold_preds)
            print(f"  [v3 OOF fold {fold}/4] done in {time.perf_counter() - tf:.1f}s (val={len(val_ids)})", flush=True)

        summary = calibrate_and_score_oof_v3(
            oof_preds, rows_by_id, extractor, data["incidental_eval"],
            set(manifest_v2["preregistered_dev_cold_holdout"]),
        )
        summary["config"] = vars(args)
        summary["n_base"] = len(base_examples)
        summary["n_relabel"] = len(data["relabel_by_id"])
        summary["n_syn"] = len(syn_examples)
        summary["elapsed_s"] = round(time.perf_counter() - t0, 1)

        (RESULTS_DIR / f"oof_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (RESULTS_DIR / f"oof_preds_{tag}.json").write_text(json.dumps(oof_preds), encoding="utf-8")
        print(f"\n=== V3 OOF SUMMARY [{tag}] ===")
        print(json.dumps(summary, indent=2), flush=True)
    else:
        phase1_ex = base_examples + list(cal_examples_by_id.values()) + syn_examples
        phase2_ex = (
            [x for x in base_examples if x["is_trusted_stage2"]]
            + list(cal_examples_by_id.values())
            + [x for x in syn_examples if x["id"].startswith(("cf_", "v3cf:", "v4cf:"))]
        )
        model, _ = train_two_stage_model(
            phase1_ex, phase2_ex, [], catalog_descs,
            args.track, args.seed, preadapt_seed, args.rank,
            args.phase1_epochs, args.phase2_epochs, args.batch_size, args.lr, args.device,
            model_id=args.model_id, model_tag=args.model_tag,
            preadapt_suffix=args.preadapt_suffix,
            use_phase1_kd=use_phase1_kd,
            kd_cat_w=args.kd_cat_w,
            kd_comp_w=args.kd_comp_w,
            kd_bc_w=args.kd_bc_w,
            kd_cat_temp=args.kd_cat_temp,
            phase2_soup_k=args.phase2_soup_k,
        )
        ckpt_out = CKPT_DIR / f"final_{tag}.pt"
        save_fp32 = args.save_fp32 or use_phase1_kd or (args.phase2_soup_k > 1)
        torch.save({
            "config": vars(args),
            "state_dict": {k: (v.float().cpu() if save_fp32 else v.half().cpu()) for k, v in model.state_dict().items()},
        }, ckpt_out)
        print(f"Saved final v3 checkpoint {ckpt_out} (fp32={save_fp32}) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
