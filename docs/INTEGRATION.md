# Zero-Secret GitHub Actions Integration Guide

**English** | [简体中文](zh-CN/INTEGRATION.md)

This guide explains how to integrate **ettin-32m-opendal-zebro** / **ettin-17m-opendal-zebro** into Apache OpenDAL's labeling workflow (`.github/workflows/label.yml` and `dev/scripts/label.py`) on `ubuntu-slim` single-core CPU runners using only `GITHUB_TOKEN`, removing the dependency on personal Cloudflare credentials and external API secrets.

## 1. Drop-In Alignment with `dev/scripts/label.py`

OpenDAL's `dev/scripts/label.py` already isolates model inference behind an injectable `classify(body)` callable (validated by `selected_labels()`), and defaults to dry-run mode unless `--apply` is passed. [runtime/opendal_adapter.py](../runtime/opendal_adapter.py) provides a drop-in replacement without touching GitHub event parsing or label mutation logic:

- **Removed External Secrets**: Delete `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`; keep only the workflow-scoped `GH_TOKEN`.
- **Outputs Aligned with `.github/LABELS.md`**:
  - **PR Categories (7-way)**: `releases-note/{feat, fix, refactor, docs, ci, build, chore}`.
  - **Issue Categories (5-way + `unclassified` abstention)**: `bug`, `enhancement`, `documentation`, `research`, `release`; the adapter maps Issues below the OOF abstention threshold to `unclassified` (no category label applied).
  - **Dynamic Components (123-way)**: Aligned with `website/data/services.json`, `bindings/`, and `integrations/`, using `sigmoid` scores with OOF-calibrated PR/Issue thresholds and `max_components=6` enabled by default.
  - **Breaking Changes (PR-only, dual threshold)**: `breaking_change_auto` uses a Fail-Closed high-precision threshold (OOF Precision ≥ 90% and TP ≥ 3) complementing `dev/scripts/release_impact.py`; `breaking_change_review_hint` and PR `low_confidence_abstain` are available on raw `runtime/label_onnx.py` output (not emitted in the `dev/scripts/label.py` schema).

---

## 2. ASF-Friendly External Weight Fetch, Caching & SHA-256 Verification

To comply with Apache Software Foundation (ASF) source-release policy, **binary model weights are never committed to the `apache/opendal` source tree**. Instead, GitHub Actions fetches pinned release assets (28.3 MiB bundle for `ettin-32m-opendal-zebro`, 17.0 MiB for `ettin-17m-opendal-zebro`) and verifies `SHA256SUMS.txt` on every run (including cache hits):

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

> Any byte mismatch fails CI immediately, even on cache hits. You can also run [runtime/verify_release.py](../runtime/verify_release.py) (`--tiers 32m` for the 5-file 32M bundle, or `--tiers 32m,17m` when all 7 assets are downloaded) with network sockets blocked and `torch`/`transformers` imports forbidden.

---

## 3. Zero-PyTorch `ubuntu-slim` Runtime & Usage

[runtime/label_onnx.py](../runtime/label_onnx.py) depends on only three lightweight packages ([runtime/requirements.txt](../runtime/requirements.txt): `onnxruntime`, `tokenizers`, `numpy`) — zero `torch`, zero `transformers`, zero outbound network calls:

| Model (`threads=1`, non-VNNI x86_64 Colab Xeon) | Bundle Size | Latency P50 / P95 | Peak Isolated RSS |
|---|---:|---:|---:|
| **ettin-32m-opendal-zebro** | 28.3 MiB | 226.0 / 352.0 ms | 154.8 MiB |
| **ettin-17m-opendal-zebro** | 17.0 MiB | 102.7 / 159.7 ms | 134.8 MiB |

> Both models apply `reduce_range=True` (7-bit safe INT8) to applicable linear `MatMul`/`Gemm` ops, with no saturation degradation observed on non-`avx512_vnni` x86_64 AVX2 Xeon (see [BENCHMARK.md](BENCHMARK.md)).

### Option A: Inject into `dev/scripts/label.py`

```python
from runtime.opendal_adapter import make_classify_fn

local_classify = make_classify_fn(
    weights_dir=".cache/ettin-opendal-zebro",
    tier="32m",         # "32m" -> ettin-32m-opendal-zebro, "17m" -> ettin-17m-opendal-zebro
    threads=1,
    max_components=6,
)
# Pass directly into dev/scripts/label.py: label_event(..., infer=local_classify) / label_pr(..., infer=local_classify)
```

### Option B: CLI JSONL Inference & Offline Self-Check

```bash
# Use `--tiers 32m` for the 5-file single-tier bundle above, or `--tiers 32m,17m` if all 7 files are present
python3 runtime/verify_release.py --weights-dir .cache/ettin-opendal-zebro --tiers 32m
cat samples.jsonl | python3 runtime/label_onnx.py --weights-dir .cache/ettin-opendal-zebro --tier 32m --max-components 6
```

---

## 4. Production Guardrails & Retrain-Free Catalog Updates

1. **Selective Abstention**: Category logits are temperature-scaled on OOF; predictions below `pr_abstain_th_95p` or `iss_abstain_th_95p` set `low_confidence_abstain=True` on raw `label_onnx.py` output, and `opendal_adapter.py` maps low-confidence Issues to `unclassified`. (In [BENCHMARK.md](BENCHMARK.md), offline PR category accuracy reports rule-fused categories from `runtime/label_onnx.py`, while offline Issue category accuracy reports pre-abstention argmax.)
2. **Large-PR Component Cap (`max_components=6`)**: Prevents sweeping cross-directory refactor PRs from flooding dozens of component labels; offline evaluation sets `max_components=None` to measure full recall.
3. **Refactor-Resilient Paths & Pure-ONNX Catalog Vector Rebuild**: Path normalization handles both legacy layouts (`core/services/*`, `core/core/src/services/*`, `core/layers/*`) and the post-#10064 `rust/` workspace layout (`rust/services/*`, `rust/layers/*`, `rust/core/*`), plus `.github/workflows/*` and `.github/services/*`. When new services are added, rebuild `.catalog.npz` directly with ONNX without PyTorch or retraining (1-core ARM64 measured: ~0.7 s for 17M, ~1.4 s for 32M across all 123 components, `max_abs_diff = 0.0` vs. shipped vectors):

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

## 5. Recommended Rollout: Two-Phase Shadow Mode

1. **Phase 1 — Shadow Mode (1–2 weeks)**: Keep the existing workflow intact and add a parallel dry-run step (without `--apply`) that prints diffs against live labels to the GitHub Actions Job Summary, monitoring multi-backend comparison Issues, sweeping refactor PRs, and non-conventional PR titles.
2. **Phase 2 — Cutover & Secret Removal**: Once precision and false-positive rates satisfy PMC expectations, enable `--apply` and remove `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`. Future refreshes only require retraining offline via [train/](../train/) and bumping the pinned release tag and `SHA256SUMS.txt` in `label.yml`.
