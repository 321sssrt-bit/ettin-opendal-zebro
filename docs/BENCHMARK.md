# Benchmark

**English** | [简体中文](zh-CN/BENCHMARK.md)

Single-core CPU, zero-PyTorch benchmark for Apache OpenDAL [#9913](https://github.com/apache/opendal/discussions/9913).

## 1. Baseline Comparison

![Baseline Comparison](assets/baseline_comparison.png)

| Model / Baseline | Size & Runtime¹ | 1-Core Latency / RSS | 280 Comp / BC F1 | Strict 166 Comp / PR / Iss | Track B (Exact)² | Post-Rust 21 | Track C (Exact) |
|---|---|---:|---:|---:|---:|---:|---:|
| Deterministic Rules (Self-Built)³ | 0 MiB CPU | 0.76 ms mean / — | 66.8% / 8.4% | 76.2% / 93.1% / 78.0% | 64.8% (52.0%) | 48.5% | 78.4% (60.0%) |
| Linear Baseline (Self-Built TF-IDF)³ | CPU | — | 57.8% / 48.5% | — | — | — | — |
| Qwen4-35B-A3B (Zero-Shot) | 20+ GB GPU | — | **80.5%** / 82.4% | **89.6%** / 94.0% / **98.0%** | 95.9% (**92.0%**) | 81.1% | — |
| Google Gemini Decision 2 | Cloud API | — | 70.0% / **84.2%** | 88.4% / 94.0% / 96.0% | 92.4% (88.0%) | — | — |
| **ettin-17m-opendal-zebro** | **14.69 MiB CPU** | **102.7 ms** P50 / **134.8 MiB** | 75.0% / 61.5% (fp=1) | 80.8% / 94.8% / 94.0% | 94.3% (85.3%) | 91.3% | 84.0% (78.0%) |
| **ettin-32m-opendal-zebro** | **25.88 MiB CPU** | 226.0 ms P50 / 154.8 MiB | 76.0% / 80.0% (fp=1) | 84.8% / **95.7%** / 92.0% | **96.2%** (89.3%) | **95.2%** | **84.8%** (**86.0%**) |

> ¹ Binary units (`1 MiB = 1024² B`, `1 KiB = 1024 B`). Both models use `reduce_range=True` (7-bit safe INT8) on applicable linear `MatMul`/`Gemm` ops and are measured in this table on a 1-core non-`avx512_vnni` x86_64 Intel Xeon 2.20 GHz (Colab CPU; no saturation degradation observed; 32M at 2T runs in 217.4 ms P50 with matching aggregate window metrics to 1T). Offline PR category accuracy uses rule-fused categories (`runtime/label_onnx.py`), while offline Issue category accuracy uses pre-abstention argmax; both models achieve 100.0% `build` F1 on Strict 166.  
> ² Track B (#9915–#10019) compares against live OpenDAL GitHub labels (whose default production workflow runs `@cf/qwen/qwen3.8-27b` on Cloudflare Workers AI; `ettin-32m-opendal-zebro` reaches 96.2% component agreement). Post-Rust 21 covers 21 labeled items (20 PRs + 1 Issue) from #10064–#10084.  
> ³ Both Deterministic Rules (PR file-path mapping + Conventional Commits title prefixes + catalog keywords) and TF-IDF are self-built non-neural baselines following the alternatives in `#9913`, not official OpenDAL scripts.

---

## 2. PR-AUC Curves

![PR-AUC Curves](assets/pr_auc_curves.png)

> Curves and operating-point dots (OOF-frozen thresholds, zero test-set tuning) are evaluated on 1-core ARM64 (`aarch64`), so operating-point F1 exhibits minor cross-backend delta (≤0.7 pp on boundary items) vs. the x86_64 main table above (e.g., Strict 166 F1: 85.1% / 80.2% on ARM64 vs. 84.8% / 80.8% on x86_64; Track B 32M: 95.7% vs. 96.2%). Combined across all prospective unseen windows (#9915–#10141, n=167), 123-way component PR-AUC is **0.9647** for **ettin-32m-opendal-zebro** (PR 0.9852 / Issue 0.9227) and **0.9478** for **ettin-17m-opendal-zebro** (PR 0.9748 / Issue 0.9247). Full metrics and platform metadata are recorded in [eval/pr_auc_summary.json](../eval/pr_auc_summary.json).

---

## 3. Random 10-PR Blind Audit (seed=42)

Ten PRs were sampled via `random.Random(42)` from the full prospective unseen labeled PR pool (#9915–#10134, n=119) and independently audited blind to both model predictions and live GitHub labels using `.github/LABELS.md` and actual diffs (manifest in [eval/data/audit_10pr_seed42.json](../eval/data/audit_10pr_seed42.json), evaluated on 1-core ARM64):

- **Against blind manual ground truth**: both models achieve **Precision 100.0% (9/9) / Recall 100.0% (9/9) / F1 100.0% / Exact 10/10** on components, **0/10** breaking-changes false positives, and **7/10** on PR category (7/7 on conventional titles; all 3 misses are `fix:`-titled PRs that expose new APIs).
- **Against live GitHub labels**: both models achieve **Precision 100.0% (9/9) / Recall 90.0% (9/10) / F1 94.7% / Exact 9/10** (the sole difference is #9953 touching uncatalogued `azure-common`, labeled `core` live).

| PR | Primary Changed Paths | Blind Ground Truth | Live GitHub | ettin-32m-opendal-zebro | ettin-17m-opendal-zebro |
|---|---|---|---|---|---|
| [#9922](https://github.com/apache/opendal/pull/9922) | .github/workflows/discussion-thread-link.yml | ci, [] | ci, [] | ci (0.99), [] | ci (0.99), [] |
| [#9952](https://github.com/apache/opendal/pull/9952) | core/core/..., core/layers/concurrent-limit/... | fix, core | fix, core | fix (0.99), core | fix (1.00), core |
| [#9953](https://github.com/apache/opendal/pull/9953) | core/services/azure-common/src/lib.rs | fix, [] | fix, core | fix (1.00), [] | fix (1.00), [] |
| [#9958](https://github.com/apache/opendal/pull/9958) | core/services/webdav/src/lister.rs | fix, services/webdav | fix, services/webdav | fix (1.00), services/webdav | fix (0.99), services/webdav |
| [#10005](https://github.com/apache/opendal/pull/10005) | bindings/c/*, bindings/go/* (`fix:` title exposing API) | feat, bindings/c & go | feat, bindings/c & go | fix (0.95), bindings/c & go | fix (1.00), bindings/c & go |
| [#10011](https://github.com/apache/opendal/pull/10011) | integrations/dav-server/* | fix, integrations/dav-server | fix, integrations/dav-server | fix (1.00), integrations/dav-server | fix (1.00), integrations/dav-server |
| [#10015](https://github.com/apache/opendal/pull/10015) | integrations/object_store/* | fix, integrations/object_store | fix, integrations/object_store | fix (0.99), integrations/object_store | fix (0.99), integrations/object_store |
| [#10087](https://github.com/apache/opendal/pull/10087) | bindings/zig/src/opendal.zig (`fix:` title exposing API) | feat, bindings/zig | feat, bindings/zig | fix (0.97), bindings/zig | fix (0.99), bindings/zig |
| [#10092](https://github.com/apache/opendal/pull/10092) | bindings/zig/src/opendal.zig (`fix:` title exposing API) | feat, bindings/zig | feat, bindings/zig | fix (0.94), bindings/zig | fix (0.98), bindings/zig |
| [#10101](https://github.com/apache/opendal/pull/10101) | rust/services/webdav/*, rust/opendal/tests/* | fix, services/webdav | fix, services/webdav | fix (0.99), services/webdav | fix (0.99), services/webdav |

---

## 4. Evaluation Protocol, Reproduction, and Known Limits

- **Cutoff & Windows**: Training and calibration data are strictly double-cut off before 2026-12-01 00:00 UTC (`created_at` and `merged_at`); all temperatures and thresholds are frozen on 5-fold grouped OOF. Evaluation windows cover Track A 280 (#9487–#9914, containing 200 PRs and 80 Issues), Strict 166 (#9715–#9914), Track B (#9915–#10019, n=75), Post-Rust 21 (#10064–#10084, 20 PRs + 1 Issue), and Track C (#10085–#10141, n=50 zero-look blind).
- **Known Limits**:
  - **Title-prefix drift**: In Track C, 27 of 40 PRs carry a `fix(bindings/...)` title prefix while labeled `feat` (26 contain `expose`; all remaining 13 PRs are 13/13 accurate), so pairing with Conventional Commits lint is recommended.
  - **Zero-shot cold-start & umbrella items**: Under the baseline train split, 7 unseen components (6 services + `integrations/parquet`) have 12 test positives with 6 hits (50% recall); excluding both train and validation leaves 4 strict zero-supervision services with 6 positives and 3 hits (50% recall). All misses occur inside 12–17 component umbrella tracking Issues or repo-wide sync PRs.
  - **Catalog updates & large-PR guard**: After merging a brand-new service, run [runtime/build_catalog.py](../runtime/build_catalog.py) (~0.7 s for 17M / ~1.4 s for 32M on 1-core ARM64, no retraining) to refresh catalog vectors; sweeping cross-directory PRs should keep `max_components=6` enabled (see [INTEGRATION.md](INTEGRATION.md)).

```bash
pip install -r runtime/requirements.txt -r eval/requirements.txt
# Install `pylance` as well if passing `--test-lance` from Hugging Face `opendal/github-labels`
python3 runtime/verify_release.py --weights-dir /path/to/release_v0.1.0 --tiers 32m,17m
python3 eval/eval_windows.py --weights-dir /path/to/release_v0.1.0 --test-lance /path/to/test.lance
python3 eval/plot_pr_auc.py --weights-dir /path/to/release_v0.1.0 --test-lance /path/to/test.lance --lang both --out-json eval/pr_auc_summary.json
python3 eval/audit_10pr.py --weights-dir /path/to/release_v0.1.0 --out eval/audit_10pr_results.json
python3 eval/plot_baselines.py --lang both
```
