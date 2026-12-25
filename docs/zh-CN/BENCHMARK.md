# 评测基准（Benchmark）

[English](../BENCHMARK.md) | **简体中文**

面向 Apache OpenDAL [#9913](https://github.com/apache/opendal/discussions/9913) 的单核纯 CPU、零 PyTorch 基准测试。

## 1. 基线横向比对

![基线横向比对](../assets/zh-CN/baseline_comparison.png)

| 模型 / 基线 | 体积与环境¹ | 单核延迟 / RSS | 280 组件 / BC F1 | Strict 166 组件 / PR / Iss | Track B（Exact）² | Post-Rust 21 | Track C（Exact） |
|---|---|---:|---:|---:|---:|---:|---:|
| 自建纯规则基线³ | 0 MiB CPU | 0.76 ms 均值 / — | 66.8% / 8.4% | 76.2% / 93.1% / 78.0% | 64.8%（52.0%） | 48.5% | 78.4%（60.0%） |
| 自建线性基线（TF-IDF）³ | CPU | — | 57.8% / 48.5% | — | — | — | — |
| Qwen4-35B-A3B（Zero-Shot） | 20+ GB GPU | — | **80.5%** / 82.4% | **89.6%** / 94.0% / **98.0%** | 95.9%（**92.0%**） | 81.1% | — |
| Google Gemini Decision 2 | Cloud API | — | 70.0% / **84.2%** | 88.4% / 94.0% / 96.0% | 92.4%（88.0%） | — | — |
| **ettin-17m-opendal-zebro** | **14.69 MiB CPU** | **102.7 ms** P50 / **134.8 MiB** | 75.0% / 61.5% (fp=1) | 80.8% / 94.8% / 94.0% | 94.3%（85.3%） | 91.3% | 84.0%（78.0%） |
| **ettin-32m-opendal-zebro** | **25.88 MiB CPU** | 226.0 ms P50 / 154.8 MiB | 76.0% / 80.0% (fp=1) | 84.8% / **95.7%** / 92.0% | **96.2%**（89.3%） | **95.2%** | **84.8%**（**86.0%**） |

> ¹ 体积采用 1024 进制（`1 MiB = 1024² B`，`1 KiB = 1024 B`）。两款模型适用线性层 `MatMul`/`Gemm` 均开启 `reduce_range=True`（7-bit 安全 INT8），主表实测于无 `avx512_vnni` 的 Intel Xeon 2.20 GHz 单核 CPU（Colab 环境，未观察到 INT8 饱和掉点；32M 2T 为 217.4 ms P50，各窗汇总指标与 1T 一致）。离线 PR 类别准确率统计高置信规则融合后的类别（`runtime/label_onnx.py`），离线 Issue 类别准确率按适配器弃权前 argmax 统计；Strict 166 上 `build` F1 均为 100.0%。  
> ² Track B（#9915–#10019）为对照 OpenDAL 现网 GitHub 标签的一致度（默认生产工作流为 Cloudflare Workers AI `@cf/qwen/qwen3.8-27b`，`ettin-32m-opendal-zebro` 组件一致度达 96.2%）。Post-Rust 21 包含 #10064–#10084 共 21 条已标注样本（20 PR + 1 Issue）。  
> ³ 纯规则（PR 路径映射 + Conventional Commits 标题前缀 + 目录关键词匹配）与 TF-IDF 均为按 `#9913` 对比方案自建的零深度学习对照，非 OpenDAL 官方脚本。

---

## 2. PR-AUC 曲线

![PR-AUC 曲线](../assets/zh-CN/pr_auc_curves.png)

> 曲线与圆点（OOF 冻结工作点，零测试集调参）在单核 ARM64（`aarch64`）上实测，因此冻结阈值下工作点 F1 与上方 x86_64 主表在边界样本上存在轻微跨后端差异（≤0.7 pp，例如 Strict 166 F1 在 ARM64 为 85.1% / 80.2%，x86_64 为 84.8% / 80.8%；Track B 32M 为 95.7% vs 96.2%）。合并全部前瞻未见窗（#9915–#10141，n=167）123 路组件 PR-AUC：**ettin-32m-opendal-zebro = 0.9647**（PR 0.9852 / Issue 0.9227），**ettin-17m-opendal-zebro = 0.9478**（PR 0.9748 / Issue 0.9247）。完整分项指标与平台记录见 [eval/pr_auc_summary.json](../../eval/pr_auc_summary.json)。

---

## 3. 随机 10 条未见 PR 盲审（seed=42）

从全部前瞻未见已标注 PR 池（#9915–#10134，n=119）用 `random.Random(42)` 抽样 10 条，在不看模型预测与现网标签的前提下严格依据 `.github/LABELS.md` 与实际 diff 盲审定标，再在单核 ARM64 上评估两款模型（清单见 [eval/data/audit_10pr_seed42.json](../../eval/data/audit_10pr_seed42.json)）：

- **对照独立盲审真值**：两款模型组件均达 **Precision 100.0%（9/9）/ Recall 100.0%（9/9）/ F1 100.0% / Exact 10/10**，breaking-changes 误报 **0/10**，PR 类别 **7/10**（常规标题 PR 7/7，3 条失手均为标题写 `fix:` 实增 API 的 PR）。
- **对照 GitHub 现网标签**：两款模型组件 **Precision 100.0%（9/9）/ Recall 90.0%（9/10）/ F1 94.7% / Exact 9/10**（唯一差异为 #9953 未入目录的 azure-common，现网标 core）。

| PR | 核心改动路径 | 盲审真值 | 现网标签 | ettin-32m-opendal-zebro | ettin-17m-opendal-zebro |
|---|---|---|---|---|---|
| [#9922](https://github.com/apache/opendal/pull/9922) | .github/workflows/discussion-thread-link.yml | ci, [] | ci, [] | ci (0.99), [] | ci (0.99), [] |
| [#9952](https://github.com/apache/opendal/pull/9952) | core/core/..., core/layers/concurrent-limit/... | fix, core | fix, core | fix (0.99), core | fix (1.00), core |
| [#9953](https://github.com/apache/opendal/pull/9953) | core/services/azure-common/src/lib.rs | fix, [] | fix, core | fix (1.00), [] | fix (1.00), [] |
| [#9958](https://github.com/apache/opendal/pull/9958) | core/services/webdav/src/lister.rs | fix, services/webdav | fix, services/webdav | fix (1.00), services/webdav | fix (0.99), services/webdav |
| [#10005](https://github.com/apache/opendal/pull/10005) | bindings/c/*, bindings/go/*（标题 fix: 实增 API） | feat, bindings/c & go | feat, bindings/c & go | fix (0.95), bindings/c & go | fix (1.00), bindings/c & go |
| [#10011](https://github.com/apache/opendal/pull/10011) | integrations/dav-server/* | fix, integrations/dav-server | fix, integrations/dav-server | fix (1.00), integrations/dav-server | fix (1.00), integrations/dav-server |
| [#10015](https://github.com/apache/opendal/pull/10015) | integrations/object_store/* | fix, integrations/object_store | fix, integrations/object_store | fix (0.99), integrations/object_store | fix (0.99), integrations/object_store |
| [#10087](https://github.com/apache/opendal/pull/10087) | bindings/zig/src/opendal.zig（标题 fix: 实增 API） | feat, bindings/zig | feat, bindings/zig | fix (0.97), bindings/zig | fix (0.99), bindings/zig |
| [#10092](https://github.com/apache/opendal/pull/10092) | bindings/zig/src/opendal.zig（标题 fix: 实增 API） | feat, bindings/zig | feat, bindings/zig | fix (0.94), bindings/zig | fix (0.98), bindings/zig |
| [#10101](https://github.com/apache/opendal/pull/10101) | rust/services/webdav/*, rust/opendal/tests/* | fix, services/webdav | fix, services/webdav | fix (0.99), services/webdav | fix (0.99), services/webdav |

---

## 4. 评测口径、复现与已知边界

- **截断与窗口**：训练与校准池严格双截断于 2026-12-01 00:00 UTC（`created_at` 与 `merged_at`），温度与阈值在 5 折分组 OOF 冻结。评测窗包括 Track A 280（#9487–#9914，含 200 条 PR 与 80 条 Issue）、Strict 166（#9715–#9914）、Track B（#9915–#10019，n=75）、Post-Rust 21（#10064–#10084，20 PR + 1 Issue）与 Track C（#10085–#10141，n=50 零接触盲测）。
- **已知边界**：
  - **标题前缀漂移**：Track C 中 27/40 条 PR 标题带 `fix(bindings/...)` 前缀但标为 `feat`（其中 26 条含 `expose`，其余 13 条 13/13 全对），建议配合 Conventional Commits Lint 约束。
  - **零样本冷启动与超长汇总单**：按传统训练集划分，7 个未见组件（6 个服务 + `integrations/parquet`）共 12 次正例命中 6 次（召回 50%）；严格排除训练与验证集已见组件后，4 个零监督服务共 6 次正例命中 3 次（召回 50%），全部漏召均发生在含 12–17 个组件的超长汇总 Issue 或全仓同步 PR 中。
  - **目录刷新与大 PR 护栏**：新增服务合入后可用 [runtime/build_catalog.py](../../runtime/build_catalog.py) 免重训刷新目录向量（单核 ARM64 实测 17M 约 0.7 s、32M 约 1.4 s）；巨型跨目录 PR 建议启用 `max_components=6`（见 [INTEGRATION.md](INTEGRATION.md)）。

```bash
pip install -r runtime/requirements.txt -r eval/requirements.txt
# 如需复现含 Track A / Strict 166 历史窗的四面板图，另安装 `pylance` 并传入 Hugging Face `opendal/github-labels` 的 `test.lance`
python3 runtime/verify_release.py --weights-dir /path/to/release_v0.1.0 --tiers 32m,17m
python3 eval/eval_windows.py --weights-dir /path/to/release_v0.1.0 --test-lance /path/to/test.lance
python3 eval/plot_pr_auc.py --weights-dir /path/to/release_v0.1.0 --test-lance /path/to/test.lance --lang both --out-json eval/pr_auc_summary.json
python3 eval/audit_10pr.py --weights-dir /path/to/release_v0.1.0 --out eval/audit_10pr_results.json
python3 eval/plot_baselines.py --lang both
```
