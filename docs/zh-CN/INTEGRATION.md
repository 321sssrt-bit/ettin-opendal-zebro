# GitHub Actions 零密钥接入指南

[English](../INTEGRATION.md) | **简体中文**

本文说明如何将 **ettin-32m-opendal-zebro** / **ettin-17m-opendal-zebro** 接入 Apache OpenDAL 的自动打标工作流（`.github/workflows/label.yml` 与 `dev/scripts/label.py`），在 `ubuntu-slim` 单核纯 CPU 环境下仅用仓库自带 `GITHUB_TOKEN` 完成打标，移除对个人 Cloudflare 账号与外部 API 密钥的依赖。

## 1. 与现网 `dev/scripts/label.py` 契约对齐

现网 `dev/scripts/label.py` 已将推理调用抽象为可注入函数 `classify(body)`（由 `selected_labels()` 校验返回 JSON Schema），默认不带 `--apply` 即为 Dry-Run 模式。通过适配器 [runtime/opendal_adapter.py](../../runtime/opendal_adapter.py) 可直接替换 `classify()` 而无需改动外层 GitHub 事件解析与标签写入逻辑：

- **移除的外部凭据**：删除 `CLOUDFLARE_ACCOUNT_ID` 与 `CLOUDFLARE_API_TOKEN`，仅保留工作流自带 `GH_TOKEN`。
- **对齐 `.github/LABELS.md` 的四类输出**：
  - **PR 类别（7 选 1）**：releases-note/{feat, fix, refactor, docs, ci, build, chore}。
  - **Issue 类别（5 选 1 + unclassified 弃权）**：bug、enhancement、documentation、research、release；置信度低于 OOF 弃权门槛时，适配器返回 `unclassified`，不施加类别标签。
  - **动态组件（123 路）**：对齐 `website/data/services.json`、`bindings/`、`integrations/`，基于 `sigmoid` 得分与 OOF 校准的 PR/Issue 阈值判定，默认启用 `max_components=6` 护栏。
  - **破坏性变更（PR 专用，双阈值）**：`breaking_change_auto` 采用 Fail-Closed 高精确阈值（OOF Precision ≥ 90% 且 TP ≥ 3），可与 `dev/scripts/release_impact.py` 互补；`breaking_change_review_hint` 与 PR `low_confidence_abstain` 保留在 `runtime/label_onnx.py` 原始输出中（不进入 `dev/scripts/label.py` 适配器返回值）。

---

## 2. ASF 合规的外链拉取、缓存与 SHA-256 校验

为满足 Apache 软件基金会（ASF）对源码仓库与发行包的要求，**二进制模型权重绝不提交到 apache/opendal 源码树**，而在 GitHub Actions 中按固定 Release 版本号拉取缓存（`ettin-32m-opendal-zebro` 整包 28.3 MiB，`ettin-17m-opendal-zebro` 整包 17.0 MiB），并在每次运行（含缓存命中时）强制校验 `SHA256SUMS.txt`：

```yaml
      - name: Cache labeler model weights
        id: model-cache
        uses: actions/cache@v4
        with:
          path: .cache/ettin-opendal-zebro
          key: ettin-32m-opendal-zebro-v0.1.0

      - name: Fetch pinned 32M weights on cache miss
        if: steps.model-cache.outputs.cache-hit != 'true'
        env:
          RELEASE_BASE: https://github.com/321sssrt-bit/ettin-opendal-zebro/releases/download/v0.1.0
        run: |
          mkdir -p .cache/ettin-opendal-zebro
          cd .cache/ettin-opendal-zebro
          curl -fsSLO "$RELEASE_BASE/SHA256SUMS.txt"
          curl -fsSLO "$RELEASE_BASE/ettin-32m-opendal-zebro-int8.onnx"
          curl -fsSLO "$RELEASE_BASE/ettin-32m-opendal-zebro-int8.catalog.npz"
          curl -fsSLO "$RELEASE_BASE/tokenizer.json"
          curl -fsSLO "$RELEASE_BASE/catalog_descriptions.json"
          curl -fsSLO "$RELEASE_BASE/calibration.json"

      - name: Verify pinned weights (SHA-256, always runs)
        run: |
          cd .cache/ettin-opendal-zebro
          grep -E "(ettin-32m-opendal-zebro|tokenizer|catalog_descriptions|calibration)" SHA256SUMS.txt | sha256sum -c -
```

> 任一字节不匹配即中止 CI（缓存命中同样校验）；也可运行 [runtime/verify_release.py](../../runtime/verify_release.py)（单档 5 文件传 `--tiers 32m`，全量 7 文件传 `--tiers 32m,17m`）在断网、阻断 `torch`/`transformers` 导入的严格离线环境下完成校验与行为断言。

---

## 3. `ubuntu-slim` 零 PyTorch 运行时与调用方式

[runtime/label_onnx.py](../../runtime/label_onnx.py) 仅依赖三个轻包（见 [runtime/requirements.txt](../../runtime/requirements.txt)：onnxruntime、tokenizers、numpy），零 torch、零 transformers、零外网请求：

| 模型（threads=1，非 VNNI x86_64 Colab Xeon） | 整包体积 | 单条延迟 P50 / P95 | 独立峰值 RSS |
|---|---:|---:|---:|
| **ettin-32m-opendal-zebro** | 28.3 MiB | 226.0 / 352.0 ms | 154.8 MiB |
| **ettin-17m-opendal-zebro** | 17.0 MiB | 102.7 / 159.7 ms | 134.8 MiB |

> 两款模型适用线性层 `MatMul`/`Gemm` 均开启 `reduce_range=True`（7-bit 安全量化），在无 `avx512_vnni` 的 x86_64 AVX2 Xeon 上未观察到饱和掉点（见 [BENCHMARK.md](BENCHMARK.md)）。

### 方式 A：注入 `dev/scripts/label.py`

```python
from runtime.opendal_adapter import make_classify_fn

local_classify = make_classify_fn(
    weights_dir=".cache/ettin-opendal-zebro",
    tier="32m",         # "32m" -> ettin-32m-opendal-zebro, "17m" -> ettin-17m-opendal-zebro
    threads=1,
    max_components=6,
)
# 直接注入 dev/scripts/label.py 的 label_event(..., infer=local_classify) / label_pr(..., infer=local_classify)
```

### 方式 B：命令行 JSONL 推理与离线自检

```bash
# 上方 5 文件单档目录传 `--tiers 32m`；全量 7 文件目录传 `--tiers 32m,17m`
python3 runtime/verify_release.py --weights-dir .cache/ettin-opendal-zebro --tiers 32m
cat samples.jsonl | python3 runtime/label_onnx.py --weights-dir .cache/ettin-opendal-zebro --tier 32m --max-components 6
```

---

## 4. 生产护栏与免重训动态目录演进

1. **Selective Abstention**：类别 logits 经 OOF 温度缩放校准；低于 `pr_abstain_th_95p` 或 `iss_abstain_th_95p` 时在 `label_onnx.py` 原始输出中标记 `low_confidence_abstain=True`，`opendal_adapter.py` 将低置信 Issue 转为 `unclassified`（[BENCHMARK.md](BENCHMARK.md) 中离线 PR 类别准确率统计 `runtime/label_onnx.py` 规则融合后的类别，离线 Issue 类别准确率按适配器弃权前 argmax 统计）。
2. **大 PR 组件上限护栏（`max_components=6`）**：防止跨数十目录重构 PR 刷屏组件标签；离线评测时置 `max_components=None` 保留全量输出。
3. **目录重构兼容与纯 ONNX 免重训刷新目录向量**：路径解析同时兼容历史布局（core/services/*、core/core/src/services/*、core/layers/*）与 #10064 后的 rust/ 虚拟工作区布局（rust/services/*、rust/layers/*、rust/core/*）及 .github/workflows/*、.github/services/*；新增服务时无需重训模型、无需 PyTorch，直接用 ONNX 重算 `.catalog.npz`（单核 ARM64 实测 123 路目录 17M 约 0.7 s、32M 约 1.4 s，与随包向量 `max_abs_diff = 0.0`）：

```bash
python3 runtime/build_catalog.py \
  --onnx .cache/ettin-opendal-zebro/ettin-32m-opendal-zebro-int8.onnx \
  --tokenizer .cache/ettin-opendal-zebro/tokenizer.json \
  --catalog .cache/ettin-opendal-zebro/catalog_descriptions.json \
  --opendal-repo /path/to/apache-opendal \
  --write-catalog .cache/ettin-opendal-zebro/catalog_descriptions.json \
  --out .cache/ettin-opendal-zebro/ettin-32m-opendal-zebro-int8.catalog.npz
```

---

## 5. 推荐上线节奏：Shadow Mode 两阶段切流

1. **第一阶段 · Shadow Mode（1–2 周）**：保持现有工作流不变，并行新增干跑步骤（不加 `--apply`），将预测与现网标签差异打印到 GitHub Actions Job Summary，重点观察多后端对比 Issue、大型跨目录 PR 与非常规前缀 PR。
2. **第二阶段 · 切流并移除外部密钥**：确认精确率与误报率符合 PMC 预期后启用 `--apply`，删除 `CLOUDFLARE_ACCOUNT_ID` 与 `CLOUDFLARE_API_TOKEN`。后续如遇分布漂移，按 [train/](../../train/) 离线更新权重并更新 `label.yml` 中的 Release 版本号与 `SHA256SUMS.txt`。
