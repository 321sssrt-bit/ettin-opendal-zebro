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
"""Reproducible 10-PR random blind audit evaluator (fixed seed=42)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "runtime"))
from label_onnx import OpenDalOnnxLabeler  # noqa: E402


def load_prospective_prs(data_dir: Path) -> dict[int, dict[str, Any]]:
    pool: dict[int, dict[str, Any]] = {}
    for fn in [
        "track_b_9915_10019.json",
        "live_refactor_10020_10084.json",
        "track_c_10085_10141.json",
    ]:
        items = json.loads((data_dir / fn).read_text(encoding="utf-8"))["items"]
        for it in items:
            if it.get("kind") == "pr" and (it.get("category") or it.get("components")):
                pool.setdefault(int(it["number"]), it)
    return pool


def evaluate_tier(
    weights_dir: Path,
    tier: str,
    pool: dict[int, dict[str, Any]],
    audit_items: list[dict[str, Any]],
) -> dict[str, Any]:
    model_key = f"ettin-{tier}-opendal-zebro"
    cal = json.loads((weights_dir / "calibration.json").read_text(encoding="utf-8"))[model_key]["calibration"]
    labeler = OpenDalOnnxLabeler(
        onnx_path=weights_dir / f"{model_key}-int8.onnx",
        tokenizer_path=weights_dir / "tokenizer.json",
        catalog_path=weights_dir / "catalog_descriptions.json",
        calibration=cal,
        catalog_npz=weights_dir / f"{model_key}-int8.catalog.npz",
        threads=1,
        max_components=None,
    )

    tp = fp = fn = exact = cat_ok = bc_fp = bc_errors = 0
    live_tp = live_fp = live_fn = live_exact = live_cat_ok = 0
    rows_out = []
    for gt in audit_items:
        num = int(gt["number"])
        item = pool[num]
        pred = labeler.predict(item)
        p_set = set(pred["components"])
        t_set = set(gt["components"])
        l_set = set(item.get("components") or [])

        tp += len(p_set & t_set)
        fp += len(p_set - t_set)
        fn += len(t_set - p_set)
        exact += int(p_set == t_set)
        cat_ok += int(pred["category"] == gt["category"])
        p_bc = bool(pred["breaking_change_auto"])
        t_bc = bool(gt["breaking_change"])
        bc_fp += int(p_bc and not t_bc)
        bc_errors += int(p_bc != t_bc)

        live_tp += len(p_set & l_set)
        live_fp += len(p_set - l_set)
        live_fn += len(l_set - p_set)
        live_exact += int(p_set == l_set)
        live_cat_ok += int(pred["category"] == item.get("category"))

        rows_out.append(
            {
                "number": num,
                "title": item["title"],
                "audit_gt": {"category": gt["category"], "components": gt["components"], "breaking_change": gt["breaking_change"]},
                "live_github": {"category": item.get("category"), "components": item.get("components") or []},
                "prediction": {
                    "category": pred["category"],
                    "category_confidence": pred["category_confidence"],
                    "components": pred["components"],
                    "breaking_change_auto": pred["breaking_change_auto"],
                },
            }
        )

    def _prf(t: int, f_p: int, f_n: int, ex: int) -> dict[str, Any]:
        p = t / max(t + f_p, 1)
        r = t / max(t + f_n, 1)
        f1 = 2 * t / max(2 * t + f_p + f_n, 1)
        return {
            "tp": t,
            "fp": f_p,
            "fn": f_n,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "exact_match": f"{ex}/{len(audit_items)}",
        }

    return {
        "tier": tier,
        "vs_manual_audit": {
            "components": _prf(tp, fp, fn, exact),
            "pr_category_acc": f"{cat_ok}/{len(audit_items)}",
            "breaking_change_fp": f"{bc_fp}/{len(audit_items)}",
            "breaking_change_errors": f"{bc_errors}/{len(audit_items)}",
        },
        "vs_live_github_labels": {
            "components": _prf(live_tp, live_fp, live_fn, live_exact),
            "pr_category_acc": f"{live_cat_ok}/{len(audit_items)}",
        },
        "per_pr": rows_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate released models on the fixed-seed 10-PR blind audit.")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "eval/data")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    pool = load_prospective_prs(args.data_dir)
    audit_doc = json.loads((args.data_dir / "audit_10pr_seed42.json").read_text(encoding="utf-8"))
    seed = int(audit_doc["sampling"]["seed"])
    expected_nums = list(audit_doc["sampling"]["sampled_pr_numbers"])
    actual_nums = sorted(random.Random(seed).sample(sorted(pool.keys()), 10))
    assert actual_nums == expected_nums, f"Sampling mismatch: {actual_nums} != {expected_nums}"

    results = [evaluate_tier(args.weights_dir, tier, pool, audit_doc["items"]) for tier in ("32m", "17m")]
    payload = {"sampling": audit_doc["sampling"], "results": results}
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
