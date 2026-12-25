# 模型卡片（Model Card）

[English](../MODEL_CARD.md) | **简体中文**

基于 jhu-clsp/ettin-encoder-32m 与 jhu-clsp/ettin-encoder-17m（Apache-2.0）构建的两款 7-bit 安全范围 INT8 ONNX 模型：**ettin-32m-opendal-zebro**（25.88 MiB）与 **ettin-17m-opendal-zebro**（14.69 MiB），面向 Apache OpenDAL（[#9913](https://github.com/apache/opendal/discussions/9913)）的 GitHub Actions 免密钥单核纯 CPU 自动打标。

## 1. 模型清单（Release v0.1.0）

两款模型共用同一推理接口，并对适用线性层 `MatMul`/`Gemm` 开启 `reduce_range=True`（7-bit 安全动态量化），在无 `avx512_vnni` 的 x86_64 Colab Xeon CPU 上未观察到饱和掉点（目标 CI 环境为 GitHub Actions `ubuntu-slim`）：

| 模型 | 底座与体积¹ | x86_64 1T P50 / RSS | 核心指标摘要 |
|---|---|---:|---|
| **ettin-32m-opendal-zebro** | Ettin-32M · 25.88 MiB（整包 28.3 MiB） | 226.0 ms / 154.8 MiB | OOF 0.8077；Strict 166 84.8%（PR 类别 95.7%）、Track B 96.2%、Post-Rust 95.2%、Track C Exact 86.0%、前瞻合并 PR-AUC 0.9647（ARM64）；breaking-changes 自动打标 TP=6, FP=1（F1 80.0%）。 |
| **ettin-17m-opendal-zebro** | Ettin-17M · 14.69 MiB（整包 17.0 MiB） | 102.7 ms / 134.8 MiB | 体积减 40%、单核提速 2.2×；OOF 0.8111；Track B 94.3%（Issue 类别准确率 100%）、Post-Rust 91.3%、Track C Exact 78.0%、前瞻合并 PR-AUC 0.9478（ARM64）。 |

> ¹ 体积采用 1024 进制（`1 MiB = 1024² B`，`1 KiB = 1024 B`）。离线 PR 类别准确率统计高置信规则融合后的类别（`runtime/label_onnx.py`），离线 Issue 类别准确率按适配器弃权前 argmax 统计。

---

## 2. 架构与量化规格

| 模块 | ettin-32m-opendal-zebro | ettin-17m-opendal-zebro | 说明 |
|---|---:|---:|---|
| 词表低秩嵌入 | 50,368 × 256 + 256 × 384（左矩阵逐行 INT8） | 50,368 × 208 + 208 × 256（左矩阵逐行 INT8） | 保留完整 50,368 subword 词表 |
| ModernBERT 编码主干 | 10 层（hidden=384） | 7 层（hidden=256） | 适用线性层 `MatMul`/`Gemm` 开启 `reduce_range=True`（58 / 46 个 `MatMulInteger`，保留 23 / 17 个 FP32 `MatMul`） |
| 局部上下文与目录编码头 | 单次前向输出 4 路 logits + z_text_norm / z_cat_proj_norm | 同左 | 支持 `runtime/build_catalog.py` 零 PyTorch 免重训刷新目录向量（单核 ARM64 实测 32M 约 1.4 s、17M 约 0.7 s） |
| 外部配套资产 | .catalog.npz（342.3 KiB）+ tokenizer.json（2.03 MiB） | .catalog.npz（228.4 KiB）+ tokenizer.json（2.03 MiB） | 离线冷启动、零联网、零 torch / transformers 依赖 |

---

## 3. 上游溯源与合规声明

- **上游底座与许可**：基于 jhu-clsp/ettin-encoder-32m 与 jhu-clsp/ettin-encoder-17m（均为 Apache-2.0）；本仓库代码、文档与发布权重统一采用 Apache-2.0，不含个人资料、内部凭据或第三方商业标注数据集。
- **训练数据与防泄漏口径**：基于公开数据集 `opendal/github-labels` 执行 2026-12-01 00:00 UTC 双重截断（`created_at` 与 `merged_at`），共 8,357 条基础训练集与 488 条分组校准池（329 条近阶段 train + 159 条 validation；5 折分组 OOF 冻结全部温度与阈值，零测试集调参），另使用基于截断前数据构造的 3,543 条合成与反事实训练样本。参考训练与导出脚本见 [train/](../../train/)。
- **Fail-Closed 高危校准**：breaking-changes 自动打标严格要求 OOF 满足 Precision ≥ 90% 且 TP ≥ 3，否则自动置阈值 1.01 关闭自动打标。

---

## 4. Release v0.1.0 资产与 SHA-256 校验清单

CI 中可执行 `sha256sum -c SHA256SUMS.txt` 或运行 [runtime/verify_release.py](../../runtime/verify_release.py) 完成离线校验：

| 文件名 | 用途 | 精确大小 | SHA-256 |
|---|---|---:|---|
| `ettin-32m-opendal-zebro-int8.onnx` | 32M 7-bit 安全 INT8 ONNX 模型 | 27,131,923 B (25.88 MiB) | `1f55e40c7a648ca3fefb5de37395d3c72b8238eab42ac596b7b848abb9775f66` |
| `ettin-32m-opendal-zebro-int8.catalog.npz` | 32M 123 路目录预编码向量 | 350,546 B (342.3 KiB) | `0929d816698ebacf51a7d82f539a6adebf2107aa754932182124550139e15fc1` |
| `ettin-17m-opendal-zebro-int8.onnx` | 17M 7-bit 安全 INT8 ONNX 模型 | 15,401,068 B (14.69 MiB) | `143378655d85c9bc61dc8e8b76bb25a3cafa395e8885b17675f4c58163101def` |
| `ettin-17m-opendal-zebro-int8.catalog.npz` | 17M 123 路目录预编码向量 | 233,852 B (228.4 KiB) | `246d81650002e450c2dd82a4f2a32b103c6436fb209c8744dad32524130cfdcf` |
| `tokenizer.json` | 离线分词器（两款共用） | 2,132,967 B (2.03 MiB) | `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1` |
| `catalog_descriptions.json` | 123 路 OpenDAL 组件目录定义 | 61,516 B (60.1 KiB) | `104c6498d17afc515ecf6cade275ed966698d02c96cf9edc4add6f5d4ac576c6` |
| `calibration.json` | 两款 OOF 冻结温度与各任务阈值 | 691 B (0.7 KiB) | `b129a755467e3af02152f574056764eb145fbab035fb64efe290b041c546d608` |

---

## 5. 适用范围与限制

- **适用**：Apache OpenDAL 在无 GPU、无外部 API 密钥的 GitHub Actions `ubuntu-slim` 纯 CPU Runner 上执行 PR/Issue 分类、123 路动态组件多标签归属及 breaking-changes 预警；推荐配合 Issue 弃权与 `max_components=6` 使用。
- **不适用**：短期集中出现的强标题前缀漂移（如 `fix(bindings/...)` 需归类 `feat`），应交由仓库 Conventional Commits Lint 约束；跨技术栈仓库 Zero-Shot 迁移需按 [train/](../../train/) 重训；不替代维护者对 breaking-changes 的最终人工签核。
