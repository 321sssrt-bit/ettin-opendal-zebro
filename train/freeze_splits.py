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
"""Stage 0: Chronological double-cutoff split freezer & grouped 5-fold OOF builder.

Builds leakage-free artifacts directly from Hugging Face `opendal/github-labels`
Lance files (`train.lance`, `validation.lance`, `unlabeled.lance`, `test.lance`):
  - Enforces dual cutoff: created_at < cutoff_utc AND (merged_at is None or merged_at < cutoff_utc).
  - Calibration pool = kept `train` items with era == "current" (329) + kept `validation` (159) = 488.
  - Base pool = remaining kept `train` + `unlabeled` items = 8,357.
  - Groups linked/near-duplicate calibration items via Union-Find into 5 stratified OOF folds.
  - Extracts historical PR path truth and Issue->PR repair links (pruning base->cal leakage).
  - Generates deterministic incidental-mention Issue validation cases on the calibration pool.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lance

from model_lib import CatalogFeatureExtractorV2, is_generated_file, map_path_v2

REF_RE = re.compile(r"#(\d{3,6})")
FIX_LINK_RE = re.compile(r"\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?|part\s+of)\s+#(\d{3,6})\b", re.IGNORECASE)


def to_utc(ts: Any) -> datetime | None:
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    if isinstance(ts, str):
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    raise TypeError(f"Unsupported timestamp: {type(ts)} {ts}")


def passes_cutoff(row: dict[str, Any], cutoff_utc: datetime) -> bool:
    c_at = to_utc(row.get("created_at"))
    m_at = to_utc(row.get("merged_at"))
    if c_at is None or c_at >= cutoff_utc:
        return False
    if m_at is not None and m_at >= cutoff_utc:
        return False
    return True


class UnionFind:
    def __init__(self, items: list[tuple[str, int]]):
        self.parent = {x: x for x in items}

    def find(self, x: tuple[str, int]) -> tuple[str, int]:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: tuple[str, int], b: tuple[str, int]) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def normalize_template_key(title: str) -> str:
    t = title.lower().strip()
    t = re.sub(r"\b\d+(?:\.\d+)+\b", "<ver>", t)
    t = re.sub(r"\b\d+\b", "<n>", t)
    t = re.sub(r"\s+", " ", t)
    return t[:64]


def build_grouped_5folds(cal_rows: list[dict[str, Any]], n_folds: int = 5) -> dict[str, Any]:
    keys = [(r["kind"], int(r["number"])) for r in cal_rows]
    num_to_keys: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for k in keys:
        num_to_keys[k[1]].append(k)

    uf = UnionFind(keys)

    # 1. Cross-references (#number) within calibration pool (skip umbrella refs >= 5)
    for r in cal_rows:
        src = (r["kind"], int(r["number"]))
        text = f"{r.get('title') or ''} {(r.get('body') or '')[:2000]}"
        refs = {int(m) for m in REF_RE.findall(text) if int(m) in num_to_keys and int(m) != int(r["number"])}
        if 1 <= len(refs) <= 4:
            for ref_num in sorted(refs):
                for dst in num_to_keys[ref_num]:
                    uf.union(src, dst)

    # 2. Near-duplicate normalized title templates
    tmpl_buckets: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for r in cal_rows:
        src = (r["kind"], int(r["number"]))
        tkey = normalize_template_key((r.get("title") or "").strip())
        if len(tkey) >= 24:
            tmpl_buckets[(r["kind"], tkey)].append(src)
    for bucket in tmpl_buckets.values():
        if 2 <= len(bucket) <= 12:
            head = bucket[0]
            for other in bucket[1:]:
                uf.union(head, other)

    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in cal_rows:
        root = uf.find((r["kind"], int(r["number"])))
        groups[root].append(r)

    def item_strata(r: dict[str, Any]) -> list[str]:
        cat = r.get("category") or "unclassified"
        tags = [f"{r['kind']}:{cat}", f"kind:{r['kind']}"]
        if r["kind"] == "pr" and r.get("breaking_change") is True:
            tags.append("pr:breaking")
        return tags

    global_counts = Counter()
    for r in cal_rows:
        for t in item_strata(r):
            global_counts[t] += 1

    def group_priority(item: tuple[tuple[str, int], list[dict[str, Any]]]) -> tuple[int, int, tuple[str, int]]:
        root, rows = item
        min_freq = min(global_counts[t] for r in rows for t in item_strata(r))
        return (min_freq, -len(rows), root)

    sorted_groups = sorted(groups.items(), key=group_priority)
    fold_strata = [Counter() for _ in range(n_folds)]
    fold_sizes = [0] * n_folds
    fold_assign: dict[str, int] = {}

    for _, rows in sorted_groups:
        g_counts = Counter()
        for r in rows:
            for t in item_strata(r):
                g_counts[t] += 1
        best_fold = 0
        best_score = float("inf")
        for f in range(n_folds):
            score = 0.0
            for t, c in g_counts.items():
                target = global_counts[t] / n_folds
                before = fold_strata[f][t]
                after = before + c
                w = 10.0 / max(target, 0.5)
                score += w * ((after - target) ** 2 - (before - target) ** 2)
            size_target = len(cal_rows) / n_folds
            score += 0.5 * (((fold_sizes[f] + len(rows)) - size_target) ** 2 - (fold_sizes[f] - size_target) ** 2)
            if score < best_score:
                best_score = score
                best_fold = f
        for t, c in g_counts.items():
            fold_strata[best_fold][t] += c
        fold_sizes[best_fold] += len(rows)
        for r in rows:
            fold_assign[f"{r['kind']}:{int(r['number'])}"] = best_fold

    return {
        "n_folds": n_folds,
        "n_groups": len(groups),
        "max_group_size": max(len(v) for v in groups.values()),
        "fold_sizes": fold_sizes,
        "assignments": fold_assign,
    }


def load_lance_rows(path: Path, split_src: str) -> list[dict[str, Any]]:
    rows = lance.dataset(str(path)).to_table().to_pylist()
    out = []
    for r in rows:
        item = dict(r)
        item["split_src"] = split_src
        item["id"] = item.get("id") or f"{item['kind']}:{int(item['number'])}"
        out.append(item)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze dual-cutoff splits and grouped 5-fold OOF manifest.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with opendal/github-labels *.lance files")
    parser.add_argument("--catalog", type=Path, required=True, help="Path to catalog_descriptions.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output artifacts directory")
    parser.add_argument("--cutoff-utc", type=str, default="2026-12-01T00:00:00Z")
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()

    cutoff_utc = datetime.fromisoformat(args.cutoff_utc.replace("Z", "+00:00"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    catalog_entries = json.loads(args.catalog.read_text(encoding="utf-8"))["components"]
    catalog_set = {e["label"] for e in catalog_entries}

    val_file = args.data_dir / "validation.lance"
    if not val_file.exists():
        val_file = args.data_dir / "val.lance"

    train_rows = load_lance_rows(args.data_dir / "train.lance", "train")
    val_rows = load_lance_rows(val_file, "validation")
    unlabeled_rows = load_lance_rows(args.data_dir / "unlabeled.lance", "unlabeled")
    test_rows = load_lance_rows(args.data_dir / "test.lance", "test")
    test_ids = {(r["kind"], int(r["number"])) for r in test_rows}

    kept_train = [r for r in train_rows if (r["kind"], int(r["number"])) not in test_ids and passes_cutoff(r, cutoff_utc)]
    kept_val = [r for r in val_rows if (r["kind"], int(r["number"])) not in test_ids and passes_cutoff(r, cutoff_utc)]
    kept_unlab = [r for r in unlabeled_rows if (r["kind"], int(r["number"])) not in test_ids and passes_cutoff(r, cutoff_utc)]

    kept_by_id: dict[str, dict[str, Any]] = {}
    for r in kept_train + kept_val + kept_unlab:
        kept_by_id[r["id"]] = r

    # Calibration pool = kept current-era train (329) + kept validation (159) = 488
    cal_pool = [r for r in kept_train if r.get("era") == "current"] + kept_val
    cal_ids = [r["id"] for r in cal_pool]
    cal_set = set(cal_ids)
    folds = build_grouped_5folds(cal_pool, n_folds=args.n_folds)

    # Historical PR path truth & leakage-free Issue -> PR links (prune base -> cal edges)
    hist_pr_truth: dict[str, dict[str, list[str]]] = {}
    issue_by_num = {int(r["number"]): rid for rid, r in kept_by_id.items() if r["kind"] == "issue"}
    issue_pr_links: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rid, r in kept_by_id.items():
        if r["kind"] != "pr":
            continue
        hi, med = set(), set()
        for f in r.get("files") or []:
            p = f.get("path") or ""
            if is_generated_file(p):
                continue
            comps, tier = map_path_v2(p, catalog_set)
            if tier == "high":
                hi.update(comps)
            elif tier == "medium":
                med.update(comps)
        hist_pr_truth[rid] = {"high": sorted(hi), "medium": sorted(med - hi)}
        txt = f"{r.get('title') or ''}\n{r.get('body') or ''}"
        for m in FIX_LINK_RE.findall(txt):
            inum = int(m)
            if inum in issue_by_num:
                iid = issue_by_num[inum]
                # Never link a base-pool Issue to a calibration-pool PR
                if iid not in cal_set and rid in cal_set:
                    continue
                issue_pr_links[iid].append({"pr_id": rid, "high_comps": sorted(hi)})

    # Cold-start component analysis (train-only 7 components & strict train+val 4 services)
    train_comps = {c for r in kept_train for c in (r.get("components") or [])}
    train_val_comps = set(train_comps) | {c for r in kept_val for c in (r.get("components") or [])}
    test_comps = {c for r in test_rows for c in (r.get("components") or [])}
    cold_train_only = sorted(test_comps - train_comps)
    cold_train_val = sorted(test_comps - train_val_comps)

    # Deterministic incidental-mention Issue validation set on calibration pool
    fext = CatalogFeatureExtractorV2(catalog_entries)
    inc_cases = []
    for r in cal_pool:
        if r["kind"] != "issue" or not r.get("components"):
            continue
        t_set = set(r["components"])
        comp_feats = fext.extract_comp_features(r)
        # comp_feats columns 3/4 correspond to title/body alias hits
        mentioned_neg = sorted(
            fext.labels[idx]
            for idx in range(len(fext.labels))
            if fext.labels[idx] not in t_set and (comp_feats[idx, 3] > 0.0 or comp_feats[idx, 4] > 0.0)
        )
        if mentioned_neg:
            inc_cases.append(
                {
                    "id": r["id"],
                    "split": r["split_src"],
                    "title": r["title"],
                    "true_components": sorted(t_set),
                    "mentioned_non_affected": mentioned_neg,
                }
            )

    cal_comp_counts = Counter(c for r in cal_pool for c in (r.get("components") or []))
    prereg_cold = sorted([c for c, cnt in cal_comp_counts.items() if c.startswith("services/") and cnt >= 2][:4])

    base_ids = sorted(k for k in kept_by_id if k not in cal_set)
    manifest_v1 = {
        "cutoff_utc": args.cutoff_utc,
        "ids": {
            "train": [r["id"] for r in kept_train],
            "validation": [r["id"] for r in kept_val],
            "unlabeled": [r["id"] for r in kept_unlab],
            "base_pool": base_ids,
            "calibration_pool": cal_ids,
        },
        "oof_5fold": folds,
        "cold_start": {
            "test_unseen_in_kept_train_baseline_parity": cold_train_only,
            "test_unseen_in_kept_train_and_val": cold_train_val,
        },
    }
    manifest_v2 = {"preregistered_dev_cold_holdout": prereg_cold}

    (args.out_dir / "cutoff_rows.pkl").write_bytes(pickle.dumps(kept_by_id))
    (args.out_dir / "splits_manifest.json").write_text(json.dumps(manifest_v1, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "v2_manifest.json").write_text(json.dumps(manifest_v2, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "hist_pr_path_truth.json").write_text(json.dumps(hist_pr_truth, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "issue_pr_links.json").write_text(json.dumps(issue_pr_links, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "incidental_issue_eval.json").write_text(
        json.dumps({"count": len(inc_cases), "cases": inc_cases}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if (args.out_dir / "catalog_descriptions.json").resolve() != args.catalog.resolve():
        (args.out_dir / "catalog_descriptions.json").write_text(args.catalog.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "kept_total": len(kept_by_id),
                "base_pool": len(base_ids),
                "calibration_pool": len(cal_ids),
                "oof_groups": folds["n_groups"],
                "fold_sizes": folds["fold_sizes"],
                "incidental_eval_cases": len(inc_cases),
                "cold_train_only_7": cold_train_only,
                "cold_train_val_4": cold_train_val,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
