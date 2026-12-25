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
"""Render baseline comparison chart (docs/assets/baseline_comparison.png).

Compares our two released CPU models (ettin-{32m,17m}-opendal-zebro) against:
  - Self-built deterministic rules baseline per #9913 Option 1 (0 MB CPU)
  - Local 35B LLM ceiling (Qwen4-35B-A3B, 20+ GB GPU, Zero-Shot)
  - Cloud decision API ceiling (Google Gemini Decision 2)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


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


def render_chart(out_png: Path, lang: str) -> None:
    plt.rcParams.update({
        "font.size": 9.8,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    configure_fonts(lang)

    is_zh = lang == "zh"
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 6.0), dpi=180, gridspec_kw={"width_ratios": [1.18, 1.12]}
    )
    fig.suptitle(
        "基线横向比对 — ettin-opendal-zebro 纯 CPU 模型 vs 纯规则、本地 35B LLM 与 Gemini Decision 2"
        if is_zh
        else "Baseline Comparison — ettin-opendal-zebro CPU Models vs. Rules, Local 35B LLM, and Gemini Decision 2",
        fontsize=12.4 if is_zh else 12.6,
        fontweight="bold",
        y=0.985,
    )

    windows = (
        [
            "Track A 280\n（#9487–#9914）",
            "Strict 166\n（#9715–#9914）",
            "Track B 75\n（对齐现网标签）",
            "Post-Rust 21\n（#10064+ 目录重构）",
        ]
        if is_zh
        else [
            "Track A 280\n(#9487–#9914)",
            "Strict 166\n(#9715–#9914)",
            "Track B 75\n(vs Live Labels)",
            "Post-Rust 21\n(#10064+ Refactor)",
        ]
    )
    series = [
        ("纯规则基线（自建，0 MiB CPU）" if is_zh else "Deterministic Rules (Self-Built, 0 MiB CPU)", [66.8, 76.2, 64.8, 48.5], "#8c8c8c", ""),
        ("Qwen4-35B-A3B（20+ GB GPU）" if is_zh else "Qwen4-35B-A3B (20+ GB GPU)",                  [80.5, 89.6, 95.9, 81.1], "#d97706", "//"),
        ("Gemini Decision 2（Cloud API）" if is_zh else "Gemini Decision 2 (Cloud API)",            [70.0, 88.4, 92.4, np.nan], "#4d9a5b", ".."),
        ("ettin-17m-opendal-zebro（14.69 MiB CPU）" if is_zh else "ettin-17m-opendal-zebro (14.69 MiB CPU)", [75.0, 80.8, 94.3, 91.3], "#5ca4ea", ""),
        ("ettin-32m-opendal-zebro（25.88 MiB CPU）" if is_zh else "ettin-32m-opendal-zebro (25.88 MiB CPU)", [76.0, 84.8, 96.2, 95.2], "#1b4f9c", ""),
    ]

    x = np.arange(len(windows))
    width = 0.16
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * width

    legend_handles = []
    legend_labels = []
    for idx, (label, vals, color, hatch) in enumerate(series):
        bars = ax1.bar(
            x + offsets[idx],
            [v if not np.isnan(v) else 0.0 for v in vals],
            width=width * 0.90,
            label=label,
            color=color,
            hatch=hatch,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        legend_handles.append(bars[0])
        legend_labels.append(label)
        for b, v in zip(bars, vals):
            if np.isnan(v):
                b.set_alpha(0.0)
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    44.0,
                    "未测" if is_zh else "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#777777",
                    rotation=90,
                )
            else:
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.9,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold" if "ettin-32m" in label else "normal",
                    color="#222222",
                )

    ax1.set_title(
        "A. 各评测窗 123 路组件 Micro-F1（%）" if is_zh else "A. 123-Way Component Micro-F1 (%) Across Evaluation Windows",
        pad=10,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(windows)
    ax1.set_ylabel("组件 Micro-F1（%）" if is_zh else "Component Micro-F1 (%)")
    ax1.set_ylim(40, 105)
    ax1.set_axisbelow(True)

    tasks = (
        [
            "Strict 166\nPR 类别准确率",
            "Strict 166\nIssue 类别准确率",
            "Track B\nExact Match",
            "Track A 280\nBreaking F1",
        ]
        if is_zh
        else [
            "Strict 166\nPR Cat Acc",
            "Strict 166\nIssue Cat Acc",
            "Track B\nExact Match",
            "Track A 280\nBreaking F1",
        ]
    )
    series_b = [
        ("Rules (Self-Built)",        [93.1, 78.0, 52.0,  8.4], "#8c8c8c", ""),
        ("Qwen4-35B",                 [94.0, 98.0, 92.0, 82.4], "#d97706", "//"),
        ("Gemini D2",                 [94.0, 96.0, 88.0, 84.2], "#4d9a5b", ".."),
        ("ettin-17m-opendal-zebro",   [94.8, 94.0, 85.3, 61.5], "#5ca4ea", ""),
        ("ettin-32m-opendal-zebro",   [95.7, 92.0, 89.3, 80.0], "#1b4f9c", ""),
    ]
    xb = np.arange(len(tasks))
    for idx, (label, vals, color, hatch) in enumerate(series_b):
        bars = ax2.bar(
            xb + offsets[idx],
            vals,
            width=width * 0.90,
            color=color,
            hatch=hatch,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            y_off = 1.4 if idx % 2 == 0 else 4.2
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                v + (1.3 if v < 88 else y_off),
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold" if label == "ettin-32m-opendal-zebro" else "normal",
                color="#222222",
            )

    ax2.set_title("B. 多任务核心指标拆解（%）" if is_zh else "B. Multi-Task Breakdown (%)", pad=10)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(tasks)
    ax2.set_ylabel("得分（%）" if is_zh else "Score (%)")
    ax2.set_ylim(0, 110)
    ax2.set_axisbelow(True)

    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=8.6,
        columnspacing=1.6,
    )
    fig.text(
        0.5,
        0.010,
        "注：纯规则基线为按 #9913 方案 1 自建（路径映射+标题前缀+目录关键词，非官方脚本）；Track B 为对照 OpenDAL 现网 GitHub 标签（默认工作流为 Qwen 3.8 27B）；\nettin-{32m,17m}-opendal-zebro 实测于单核非 VNNI x86_64 Xeon（Colab CPU，零 PyTorch，reduce_range=True）。"
        if is_zh
        else "Note: Deterministic Rules is self-built per #9913 Option 1 (path mapping + title prefix + catalog keywords, not an official OpenDAL script). Track B compares against live\nOpenDAL GitHub labels (default workflow: Qwen 3.8 27B). ettin-{32m,17m}-opendal-zebro measured on 1-core non-VNNI x86_64 Colab Xeon (zero-PyTorch, reduce_range=True).",
        ha="center",
        fontsize=8.3,
        color="#444444",
    )
    plt.tight_layout(rect=[0.005, 0.052, 0.995, 0.84], w_pad=2.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved [{lang}] -> {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render baseline comparison PNG chart (en/zh/both).")
    parser.add_argument("--lang", choices=["en", "zh", "both"], default="both")
    parser.add_argument("--out-en", type=Path, default=REPO_ROOT / "docs/assets/baseline_comparison.png")
    parser.add_argument("--out-zh", type=Path, default=REPO_ROOT / "docs/assets/zh-CN/baseline_comparison.png")
    args = parser.parse_args()

    if args.lang in {"en", "both"}:
        render_chart(args.out_en, "en")
    if args.lang in {"zh", "both"}:
        render_chart(args.out_zh, "zh")


if __name__ == "__main__":
    main()
