# ettin-opendal-zebro

[English](README.md) | **简体中文**

面向 Apache OpenDAL（[#9913](https://github.com/apache/opendal/discussions/9913)）的零 PyTorch、免外部密钥、单核纯 CPU 自动打标模型，基于 Apache-2.0 Ettin 编码器构建并导出为 7-bit 安全范围 INT8 ONNX（`reduce_range=True`）。

## 发布模型（Release v0.1.0）

| 模型 | ONNX（整包）¹ | 单核 x86_64 P50 / RSS | Strict 166 | Track B（对齐现网标签） | Post-Rust 21 | 前瞻合并 PR-AUC² |
|---|---:|---:|---:|---:|---:|---:|
| **ettin-32m-opendal-zebro** | 25.88 MiB（28.3 MiB） | 226.0 ms / 154.8 MiB | **84.8%** | **96.2%**（Exact 89.3%） | **95.2%** | **0.9647** |
| **ettin-17m-opendal-zebro** | 14.69 MiB（17.0 MiB） | **102.7 ms** / **134.8 MiB** | 80.8% | 94.3%（Exact 85.3%） | 91.3% | 0.9478 |

- ¹ 体积采用 1024 进制（`1 MiB = 1024² B`）。主表实测于单核非 `avx512_vnni` x86_64 Colab Xeon（`threads=1`，零 PyTorch，未观察到 INT8 饱和掉点）；目标运行环境为 GitHub Actions `ubuntu-slim`。
- ² 前瞻合并 PR-AUC（#9915–#10141，n=167）与随机 10 条未见 PR 盲审（`seed=42`）在单核 ARM64 上复算（见 `eval/pr_auc_summary.json`）。随机 10-PR 盲审中，两款模型组件均为 **100% 精确率 / 100% 召回率 / 10/10 全对**，breaking-changes 误报 **0/10**。

## 优势与已知边界

**核心优势**
- **免密钥单核纯 CPU**：仅依赖 3 个轻包（`onnxruntime`、`tokenizers`、`numpy`）离线运行；适用线性层 `MatMul`/`Gemm` 开启 `reduce_range=True`，保障非 `avx512_vnni` x86_64 稳定性。
- **低误报且抗目录重构**：Track B 对照 OpenDAL 现网 GitHub 标签（默认工作流为 `@cf/qwen/qwen3.8-27b`）组件一致度达 96.2%（仅 `FP=2`），`#10064` 迁入 `rust/` 后 21 条已标注样本（20 PR + 1 Issue）仍达 95.2%，`breaking-changes` 采用 Fail-Closed 校准（`TP=6, FP=1`）。
- **免重训更新组件目录**：新增服务后可直接用 `runtime/build_catalog.py` 纯 ONNX 重算 123 路目录向量（单核 ARM64 实测 17M 约 0.7 s、32M 约 1.4 s，`max_abs_diff = 0.0`）。

**已知局限**
- **标题前缀漂移**：集中出现 `fix(bindings/...)` 前缀但标为 `feat` 的 PR 时，PR 类别会受前缀先验影响（Track C 占 27/40 条，其中 26 条含 `expose`），建议配合 Conventional Commits Lint 约束。
- **超长汇总 Issue 与全仓大 PR**：32M 为严控误报采用较高 Issue 阈值（`0.70`），对含 12–17 个组件的汇总追踪 Issue 和全仓同步大 PR 召回偏保守。按传统训练集划分，7 个未见组件共 12 次正例命中 6 次（召回 50%）；严格排除训练与验证集已见组件后，4 个零监督服务共 6 次正例命中 3 次（召回 50%），全部漏召均发生在 12–17 组件的超大单中。跨多目录大 PR 建议保持 `max_components=6`。
- **新服务目录同步与高危复核**：新增服务合入后需运行 `runtime/build_catalog.py` 纳入目录向量；`breaking-changes` 自动告警不替代维护者人工签核。

## 快速开始

从 [Releases](https://github.com/321sssrt-bit/ettin-opendal-zebro/releases/tag/v0.1.0) 下载固定版本 `v0.1.0` 权重与 `SHA256SUMS.txt` 后，离线校验并运行：

```bash
pip install -r runtime/requirements.txt
python3 runtime/verify_release.py --weights-dir /path/to/release_v0.1.0 --tiers 32m,17m
cat samples.jsonl | python3 runtime/label_onnx.py --weights-dir /path/to/release_v0.1.0 --tier 32m --max-components 6
```

## 文档入口

- [评测基准（Benchmark）](docs/zh-CN/BENCHMARK.md) — 基线横向比对、PR-AUC 曲线、随机 10 条 PR 盲审与复现命令
- [模型卡片（Model Card）](docs/zh-CN/MODEL_CARD.md) — 架构规格、Apache-2.0 溯源、`v0.1.0` SHA-256 校验与适用边界
- [接入指南（Integration）](docs/zh-CN/INTEGRATION.md) — `dev/scripts/label.py` 适配、GitHub Actions 配置、目录刷新与 Shadow Mode

## 目录结构

- `runtime/` — 零 PyTorch ONNX 推理、OpenDAL 适配器、纯 ONNX 目录重算与离线发布自检
- `eval/` — 多窗评测、PR-AUC 与基线绘图、随机 10-PR 盲审及公开 GitHub 盲测快照
- `train/` — 训练参考实现：预适配、蒸馏、Model Soup 与 7-bit 安全 INT8 ONNX 导出流水线
- `docs/` — 英文与中文（`docs/zh-CN/`）文档及评测图表

## 许可协议

[Apache-2.0](LICENSE)
