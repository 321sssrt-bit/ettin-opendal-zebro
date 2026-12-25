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
"""Unified zero-PyTorch single-core CPU evaluator across all frozen OpenDAL windows."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "runtime"))
from label_onnx import OpenDalOnnxLabeler  # noqa: E402


def norm_cat(raw: str | None, kind: str) -> str:
    if not raw:
        return "unclassified" if kind == "issue" else ""
    s = str(raw).strip().lower()
    if s.startswith("releases-note/"):
        s = s.split("/", 1)[1]
    if kind == "issue" and s == "abstain":
        return "unclassified"
    return s


def score_window(rows: list[dict[str, Any]], preds: dict[str, dict[str, Any]], require_labeled: bool = False) -> dict[str, Any]:
    pr_rows = [r for r in rows if r["kind"] == "pr" and r.get("category")]
    iss_rows = [r for r in rows if r["kind"] == "issue" and (not require_labeled or r.get("category"))]
    pr_comp = [r for r in rows if r["kind"] == "pr" and (not require_labeled or bool(r.get("category") or r.get("components")))]
    iss_comp = [r for r in rows if r["kind"] == "issue" and (not require_labeled or bool(r.get("category") or r.get("components")))]

    pr_ok = b_tp = b_fp = b_fn = 0
    for r in pr_rows:
        rid = r.get("id") or f"pr:{int(r['number'])}"
        p_cat = norm_cat(preds[rid]["category"], "pr")
        t_cat = r["category"]
        if p_cat == t_cat:
            pr_ok += 1
        if t_cat == "build" and p_cat == "build": b_tp += 1
        elif t_cat != "build" and p_cat == "build": b_fp += 1
        elif t_cat == "build" and p_cat != "build": b_fn += 1

    iss_ok = 0
    for r in iss_rows:
        rid = r.get("id") or f"issue:{int(r['number'])}"
        p_cat = norm_cat(preds[rid]["predicted_class"], "issue")
        t_cat = r.get("category") or "unclassified"
        if p_cat == t_cat:
            iss_ok += 1

    def eval_c(sub: list[dict[str, Any]]) -> dict[str, Any]:
        tp = fp = fn = ex = 0
        for r in sub:
            rid = r.get("id") or f"{r['kind']}:{int(r['number'])}"
            p_set = set(preds[rid]["components"])
            t_set = set(r.get("components") or [])
            tp += len(t_set & p_set)
            fp += len(p_set - t_set)
            fn += len(t_set - p_set)
            ex += int(t_set == p_set)
        return {
            "n": len(sub),
            "p": round(tp / max(tp + fp, 1), 4),
            "r": round(tp / max(tp + fn, 1), 4),
            "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4),
            "exact": round(ex / max(len(sub), 1), 4),
            "tp": tp, "fp": fp, "fn": fn,
        }

    bc_auto_tp = bc_auto_fp = bc_auto_fn = 0
    bc_rev_tp = bc_rev_fp = bc_rev_fn = 0
    for r in pr_rows:
        rid = r.get("id") or f"pr:{int(r['number'])}"
        t_bc = bool(r.get("breaking_change"))
        p_auto = bool(preds[rid].get("breaking_change_auto"))
        p_rev = bool(preds[rid].get("breaking_change_review_hint"))
        if t_bc and p_auto: bc_auto_tp += 1
        elif (not t_bc) and p_auto: bc_auto_fp += 1
        elif t_bc and (not p_auto): bc_auto_fn += 1
        if t_bc and p_rev: bc_rev_tp += 1
        elif (not t_bc) and p_rev: bc_rev_fp += 1
        elif t_bc and (not p_rev): bc_rev_fn += 1

    return {
        "n_pr": len(pr_rows),
        "n_iss": len(iss_rows),
        "pr_acc": round(pr_ok / max(len(pr_rows), 1), 4),
        "pr_build_f1": round(2 * b_tp / max(2 * b_tp + b_fp + b_fn, 1), 4),
        "iss_acc": round(iss_ok / max(len(iss_rows), 1), 4),
        "comp_all": eval_c(pr_comp + iss_comp),
        "comp_pr": eval_c(pr_comp),
        "comp_iss": eval_c(iss_comp),
        "bc_auto": {
            "tp": bc_auto_tp, "fp": bc_auto_fp, "fn": bc_auto_fn,
            "p": round(bc_auto_tp / max(bc_auto_tp + bc_auto_fp, 1), 4),
            "r": round(bc_auto_tp / max(bc_auto_tp + bc_auto_fn, 1), 4),
        },
        "bc_review": {
            "tp": bc_rev_tp, "fp": bc_rev_fp, "fn": bc_rev_fn,
            "f1": round(2 * bc_rev_tp / max(2 * bc_rev_tp + bc_rev_fp + bc_rev_fn, 1), 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate released ettin-opendal-zebro models across frozen OpenDAL windows.")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "eval/data")
    parser.add_argument("--test-lance", type=Path, default=None, help="Optional opendal/github-labels test.lance path")
    parser.add_argument("--tiers", type=str, default="32m,17m")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    track_b = json.loads((args.data_dir / "track_b_9915_10019.json").read_text())["items"]
    live_raw = json.loads((args.data_dir / "live_refactor_10020_10084.json").read_text())["items"]
    live_42 = [r for r in live_raw if bool(r.get("category") or r.get("components"))]
    live_post = [r for r in live_42 if int(r["number"]) >= 10064]
    tc_raw = json.loads((args.data_dir / "track_c_10085_10141.json").read_text())["items"]
    track_c_50 = [r for r in tc_raw if bool(r.get("category") or r.get("components"))]

    datasets: dict[str, tuple[list[dict[str, Any]], bool]] = {
        "track_b_102": (track_b, True),
        "live_42": (live_42, True),
        "live_post_rust_21": (live_post, True),
        "track_c_50": (track_c_50, True),
    }
    if args.test_lance is not None and args.test_lance.exists():
        import lance
        test_a = lance.dataset(str(args.test_lance)).to_table().to_pylist()
        datasets = {
            "track_a_280": (test_a, False),
            "strict_166": ([r for r in test_a if int(r["number"]) >= 9715], False),
            **datasets,
        }

    cal_all = json.loads((args.weights_dir / "calibration.json").read_text(encoding="utf-8"))
    out_results = []
    for tier in [t.strip() for t in args.tiers.split(",") if t.strip()]:
        model_key = f"ettin-{tier}-opendal-zebro"
        t_load = time.perf_counter()
        labeler = OpenDalOnnxLabeler(
            onnx_path=args.weights_dir / f"{model_key}-int8.onnx",
            tokenizer_path=args.weights_dir / "tokenizer.json",
            catalog_path=args.weights_dir / "catalog_descriptions.json",
            calibration=cal_all[model_key]["calibration"],
            catalog_npz=args.weights_dir / f"{model_key}-int8.catalog.npz",
            threads=args.threads,
            max_components=None,
        )
        cold_ms = round((time.perf_counter() - t_load) * 1000.0, 2)

        latencies: list[float] = []
        win_scores: dict[str, Any] = {}
        pred_cache: dict[str, dict[str, Any]] = {}
        for wname, (rows, req_lbl) in datasets.items():
            preds = {}
            for r in rows:
                rid = r.get("id") or f"{r['kind']}:{int(r['number'])}"
                if rid not in pred_cache:
                    p = labeler.predict(r)
                    pred_cache[rid] = p
                    latencies.append(p["latency_ms"])
                preds[rid] = pred_cache[rid]
            win_scores[wname] = score_window(rows, preds, require_labeled=req_lbl)

        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        out_results.append(
            {
                "tier": tier,
                "threads": args.threads,
                "cold_load_ms": cold_ms,
                "p50_ms": round(float(np.percentile(latencies, 50)), 2),
                "p95_ms": round(float(np.percentile(latencies, 95)), 2),
                "peak_rss_mb": rss_mb,
                "torch_loaded": "torch" in sys.modules,
                "windows": win_scores,
            }
        )

    text = json.dumps({"results": out_results}, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
