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
"""Generate Precision-Recall (PR-AUC) curves for ettin-{32m,17m}-opendal-zebro ONNX models."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "runtime"))
from label_onnx import OpenDalOnnxLabeler, sigmoid  # noqa: E402


def collect_scores(labeler: OpenDalOnnxLabeler, rows: list[dict[str, Any]]) -> dict[str, Any]:
    y_true_c, y_score_c = [], []
    y_true_c_pr, y_score_c_pr = [], []
    y_true_c_iss, y_score_c_iss = [], []
    y_true_bc, y_score_bc = [], []
    tp = fp = fn = 0
    bc_auto_tp = bc_auto_fp = bc_auto_fn = 0
    bc_rev_tp = bc_rev_fp = bc_rev_fn = 0

    for r in rows:
        feed, _ = labeler._build_inputs(r)
        outs = labeler.sess.run(None, feed)
        probs = sigmoid(outs[2][0])
        t_set = set(r.get("components") or [])
        t_vec = np.array([1 if lbl in t_set else 0 for lbl in labeler.labels], dtype=np.int32)
        y_true_c.append(t_vec)
        y_score_c.append(probs)
        if r["kind"] == "pr":
            y_true_c_pr.append(t_vec)
            y_score_c_pr.append(probs)
        else:
            y_true_c_iss.append(t_vec)
            y_score_c_iss.append(probs)

        th = labeler.calibration["th_comp_pr"] if r["kind"] == "pr" else labeler.calibration["th_comp_iss"]
        p_set = {labeler.labels[i] for i, p in enumerate(probs) if p >= th}
        tp += len(p_set & t_set)
        fp += len(p_set - t_set)
        fn += len(t_set - p_set)

        if r["kind"] == "pr":
            bc_t = int(bool(r.get("breaking_change")))
            bc_p = float(sigmoid(np.array([outs[3][0]]))[0])
            y_true_bc.append(bc_t)
            y_score_bc.append(bc_p)
            p_auto = bc_p >= labeler.calibration["th_bc_auto"]
            p_rev = bc_p >= labeler.calibration["th_bc_review"]
            if bc_t and p_auto: bc_auto_tp += 1
            elif (not bc_t) and p_auto: bc_auto_fp += 1
            elif bc_t and (not p_auto): bc_auto_fn += 1
            if bc_t and p_rev: bc_rev_tp += 1
            elif (not bc_t) and p_rev: bc_rev_fp += 1
            elif bc_t and (not p_rev): bc_rev_fn += 1

    yt = np.concatenate(y_true_c)
    ys = np.concatenate(y_score_c)
    prec, rec, _ = precision_recall_curve(yt, ys)
    ap = float(average_precision_score(yt, ys))

    out: dict[str, Any] = {
        "comp_ap": round(ap, 4),
        "comp_pr_ap": round(float(average_precision_score(np.concatenate(y_true_c_pr), np.concatenate(y_score_c_pr))), 4) if y_true_c_pr and int(np.sum(y_true_c_pr)) > 0 else None,
        "comp_iss_ap": round(float(average_precision_score(np.concatenate(y_true_c_iss), np.concatenate(y_score_c_iss))), 4) if y_true_c_iss and int(np.sum(y_true_c_iss)) > 0 else None,
        "comp_prec": prec,
        "comp_rec": rec,
        "op_p": tp / max(tp + fp, 1),
        "op_r": tp / max(tp + fn, 1),
        "op_f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4),
    }
    if sum(y_true_bc) > 0:
        b_prec, b_rec, _ = precision_recall_curve(y_true_bc, y_score_bc)
        out["bc_ap"] = round(float(average_precision_score(y_true_bc, y_score_bc)), 4)
        out["bc_prec"] = b_prec
        out["bc_rec"] = b_rec
        out["bc_pos"] = int(sum(y_true_bc))
        out["bc_auto_op"] = (
            bc_auto_tp / max(bc_auto_tp + bc_auto_fp, 1),
            bc_auto_tp / max(bc_auto_tp + bc_auto_fn, 1),
        )
        out["bc_rev_op"] = (
            bc_rev_tp / max(bc_rev_tp + bc_rev_fp, 1),
            bc_rev_tp / max(bc_rev_tp + bc_rev_fn, 1),
        )
    return out


def configure_fonts(lang: str) -> None:
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = [
            "Noto Sans CJK SC",
            "Noto Sans CJK JP",
            "Droid Sans Fallback",
            "DejaVu Sans",
        ]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def render_pr_auc_figure(
    scores: dict[str, dict[str, Any]],
    has_lance: bool,
    out_png: Path,
    lang: str,
) -> None:
    is_zh = lang == "zh"
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    configure_fonts(lang)

    tier_meta = [
        ("32m", "ettin-32m-opendal-zebro（25.88 MiB）" if is_zh else "ettin-32m-opendal-zebro (25.88 MiB)", "#1b4f9c", "-"),
        ("17m", "ettin-17m-opendal-zebro（14.69 MiB）" if is_zh else "ettin-17m-opendal-zebro (14.69 MiB)", "#4e9ce6", "--"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.0), dpi=180)
    arch = platform.machine()
    fig.suptitle(
        f"ettin-opendal-zebro — Precision-Recall (PR-AUC) 曲线\n单核纯 CPU（{arch}），零 PyTorch 7-bit 安全 INT8 ONNX"
        if is_zh
        else f"ettin-opendal-zebro — Precision-Recall (PR-AUC) Curves\n1-Core CPU ({arch}), Zero-PyTorch 7-Bit Safe INT8 ONNX",
        fontsize=12.4,
        fontweight="bold",
        y=0.975,
    )

    if has_lance:
        panel_specs = (
            [
                (axes[0, 0], "strict_166", "comp", "A. 123 路组件\nStrict 166 严口径零重叠（#9715–#9914，n=166）"),
                (axes[0, 1], "prospective_167", "comp", "B. 123 路组件\n前瞻未见窗合并（#9915–#10141，n=167）"),
                (axes[1, 0], "track_c_50", "comp", "C. 123 路组件\n零接触盲测 Track C（#10085–#10141，n=50）"),
                (axes[1, 1], "track_a_280", "bc", "D. Breaking-Changes（PR）\nTrack A PR 子集（200 条 PR，pos=8）"),
            ]
            if is_zh
            else [
                (axes[0, 0], "strict_166", "comp", "A. 123-Way Components\nStrict Zero-Overlap (#9715–#9914, n=166)"),
                (axes[0, 1], "prospective_167", "comp", "B. 123-Way Components\nProspective Unseen (#9915–#10141, n=167)"),
                (axes[1, 0], "track_c_50", "comp", "C. 123-Way Components\nZero-Look Blind Track C (#10085–#10141, n=50)"),
                (axes[1, 1], "track_a_280", "bc", "D. Breaking-Changes (PRs)\nTrack A PR Subset (200 PRs, pos=8)"),
            ]
        )
    else:
        panel_specs = (
            [
                (axes[0, 0], "track_b_75", "comp", "A. 123 路组件\nTrack B（#9915–#10019，n=75）"),
                (axes[0, 1], "live_42", "comp", "B. 123 路组件\nLive 重构窗（#10020–#10084，n=42）"),
                (axes[1, 0], "track_c_50", "comp", "C. 123 路组件\n零接触盲测 Track C（#10085–#10141，n=50）"),
                (axes[1, 1], "prospective_167", "comp", "D. 123 路组件\n前瞻未见窗合并（n=167）"),
            ]
            if is_zh
            else [
                (axes[0, 0], "track_b_75", "comp", "A. 123-Way Components\nTrack B (#9915–#10019, n=75)"),
                (axes[0, 1], "live_42", "comp", "B. 123-Way Components\nLive Refactor (#10020–#10084, n=42)"),
                (axes[1, 0], "track_c_50", "comp", "C. 123-Way Components\nZero-Look Blind Track C (#10085–#10141, n=50)"),
                (axes[1, 1], "prospective_167", "comp", "D. 123-Way Components\nCombined Prospective (n=167)"),
            ]
        )

    for ax, wname, kind, title in panel_specs:
        for tier, label, color, ls in tier_meta:
            s = scores[tier][wname]
            if kind == "comp":
                ax.step(
                    s["comp_rec"], s["comp_prec"], where="post", color=color, linestyle=ls, linewidth=2.0,
                    label=f"{label}  (PR-AUC = {s['comp_ap']:.3f}, F1 = {s['op_f1']*100:.1f}%)",
                )
                ax.scatter([s["op_r"]], [s["op_p"]], color=color, s=46, zorder=5, edgecolor="white", linewidth=0.9)
            else:
                ax.step(
                    s["bc_rec"], s["bc_prec"], where="post", color=color, linestyle=ls, linewidth=2.0,
                    label=f"{label}  (PR-AUC = {s['bc_ap']:.3f})",
                )
                p_a, r_a = s["bc_auto_op"]
                ax.scatter([r_a], [p_a], color=color, marker="o", s=54, zorder=5, edgecolor="white", linewidth=0.9)
        ax.set_title(title, pad=8)
        ax.set_xlabel("召回率（Recall）" if is_zh else "Recall")
        ax.set_ylabel("精确率（Precision）" if is_zh else "Precision")
        ax.set_xlim(0.0, 1.03)
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.4 if is_zh else 8.8)

    fig.text(
        0.5, 0.012,
        f"注：曲线与圆点（OOF 冻结工作点）在单核 {arch} CPU 实测（与 x86_64 主表在边界样本上有 ≤0.7 pp 后端差异）；动态量化线性层开启 reduce_range=True。"
        if is_zh
        else f"Curves and dots (OOF-frozen operating points) evaluated on 1-core {arch} CPU (≤0.7 pp backend delta vs. x86_64 main table); linear MatMul/Gemm quantized with reduce_range=True.",
        ha="center", fontsize=8.8, color="#444444",
    )
    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.925], h_pad=2.2, w_pad=2.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute PR-AUC metrics and render PR curves PNG (en/zh/both).")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "eval/data")
    parser.add_argument("--test-lance", type=Path, default=None, help="Optional path to opendal/github-labels test.lance")
    parser.add_argument("--lang", choices=["en", "zh", "both"], default="both")
    parser.add_argument("--out-png", type=Path, default=REPO_ROOT / "docs/assets/pr_auc_curves.png")
    parser.add_argument("--out-png-zh", type=Path, default=REPO_ROOT / "docs/assets/zh-CN/pr_auc_curves.png")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    track_b = [r for r in json.loads((args.data_dir / "track_b_9915_10019.json").read_text())["items"] if r.get("category") or r.get("components")]
    live_42 = [r for r in json.loads((args.data_dir / "live_refactor_10020_10084.json").read_text())["items"] if r.get("category") or r.get("components")]
    track_c = [r for r in json.loads((args.data_dir / "track_c_10085_10141.json").read_text())["items"] if r.get("category") or r.get("components")]

    windows: dict[str, list[dict[str, Any]]] = {
        "prospective_167": track_b + live_42 + track_c,
        "track_b_75": track_b,
        "live_42": live_42,
        "track_c_50": track_c,
    }
    has_lance = args.test_lance is not None and args.test_lance.exists()
    if has_lance:
        import lance
        test_a = lance.dataset(str(args.test_lance)).to_table().to_pylist()
        windows["track_a_280"] = test_a
        windows["strict_166"] = [r for r in test_a if int(r["number"]) >= 9715]

    cal_all = json.loads((args.weights_dir / "calibration.json").read_text(encoding="utf-8"))
    scores: dict[str, dict[str, Any]] = {}
    summary: dict[str, dict[str, Any]] = {}
    for tier in ("32m", "17m"):
        model_key = f"ettin-{tier}-opendal-zebro"
        labeler = OpenDalOnnxLabeler(
            onnx_path=args.weights_dir / f"{model_key}-int8.onnx",
            tokenizer_path=args.weights_dir / "tokenizer.json",
            catalog_path=args.weights_dir / "catalog_descriptions.json",
            calibration=cal_all[model_key]["calibration"],
            catalog_npz=args.weights_dir / f"{model_key}-int8.catalog.npz",
            threads=1,
            max_components=None,
        )
        scores[tier] = {}
        summary[tier] = {}
        for wname, rows in windows.items():
            s = collect_scores(labeler, rows)
            scores[tier][wname] = s
            summary[tier][wname] = {
                "n": len(rows),
                "comp_pr_auc": s["comp_ap"],
                "comp_pr_only_pr_auc": s["comp_pr_ap"],
                "comp_issue_only_pr_auc": s["comp_iss_ap"],
                "comp_op_p": round(s["op_p"], 4),
                "comp_op_r": round(s["op_r"], 4),
                "comp_op_f1": s["op_f1"],
                **({"bc_pr_auc": s["bc_ap"], "bc_pos": s["bc_pos"]} if "bc_ap" in s else {}),
            }

    rendered: dict[str, str] = {}
    if args.lang in {"en", "both"}:
        render_pr_auc_figure(scores, has_lance, args.out_png, "en")
        try:
            rendered["en"] = str(args.out_png.resolve().relative_to(REPO_ROOT.resolve()))
        except ValueError:
            rendered["en"] = args.out_png.name
    if args.lang in {"zh", "both"}:
        render_pr_auc_figure(scores, has_lance, args.out_png_zh, "zh")
        try:
            rendered["zh"] = str(args.out_png_zh.resolve().relative_to(REPO_ROOT.resolve()))
        except ValueError:
            rendered["zh"] = args.out_png_zh.name

    out_text = json.dumps({"platform": platform.machine(), "png": rendered, "summary": summary}, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out_text + "\n", encoding="utf-8")
    print(out_text)


if __name__ == "__main__":
    main()
