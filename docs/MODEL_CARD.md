# Model Card

**English** | [简体中文](zh-CN/MODEL_CARD.md)

Two 7-bit reduced-range INT8 ONNX models built on jhu-clsp/ettin-encoder-32m and jhu-clsp/ettin-encoder-17m (Apache-2.0): **ettin-32m-opendal-zebro** (25.88 MiB) and **ettin-17m-opendal-zebro** (14.69 MiB), targeting secret-free, single-core CPU auto-labeling in Apache OpenDAL GitHub Actions ([#9913](https://github.com/apache/opendal/discussions/9913)).

## 1. Released Models (Release v0.1.0)

Both models share the same inference interface and apply `reduce_range=True` (7-bit safe dynamic INT8) to applicable linear `MatMul`/`Gemm` ops, verified with no saturation degradation on a non-`avx512_vnni` x86_64 Colab Xeon CPU (target CI runner: GitHub Actions `ubuntu-slim`):

| Model | Base & Footprint¹ | x86_64 1T P50 / RSS | Key Metrics Summary |
|---|---|---:|---|
| **ettin-32m-opendal-zebro** | Ettin-32M · 25.88 MiB (28.3 MiB bundle) | 226.0 ms / 154.8 MiB | OOF 0.8077; Strict 166 84.8% (PR Cat 95.7%), Track B 96.2%, Post-Rust 95.2%, Track C Exact 86.0%, combined prospective PR-AUC 0.9647 (ARM64); breaking-changes auto TP=6, FP=1 (F1 80.0%). |
| **ettin-17m-opendal-zebro** | Ettin-17M · 14.69 MiB (17.0 MiB bundle) | 102.7 ms / 134.8 MiB | 40% smaller, 2.2× faster on 1 CPU core; OOF 0.8111; Track B 94.3% (Issue Cat Acc 100%), Post-Rust 91.3%, Track C Exact 78.0%, combined prospective PR-AUC 0.9478 (ARM64). |

> ¹ Binary units (`1 MiB = 1024² B`, `1 KiB = 1024 B`). Offline PR category accuracy uses rule-fused categories (`runtime/label_onnx.py`); offline Issue category accuracy reflects pre-abstention argmax.

---

## 2. Architecture & Quantization Specs

| Component | ettin-32m-opendal-zebro | ettin-17m-opendal-zebro | Notes |
|---|---:|---:|---|
| Low-Rank Token Embedding | 50,368 × 256 + 256 × 384 (row-wise INT8 left factor) | 50,368 × 208 + 208 × 256 (row-wise INT8 left factor) | Preserves the full 50,368 subword vocabulary |
| ModernBERT Encoder Backbone | 10 layers (hidden=384) | 7 layers (hidden=256) | Applicable linear `MatMul`/`Gemm` ops quantized with `reduce_range=True` (58 / 46 `MatMulInteger` ops; 23 / 17 FP32 `MatMul` ops retained) |
| Local Context & Catalog Heads | Single forward pass outputs 4 task logits + z_text_norm / z_cat_proj_norm | Same | Enables zero-PyTorch catalog vector rebuilds via `runtime/build_catalog.py` (~1.4 s for 32M / ~0.7 s for 17M on 1-core ARM64) |
| Companion Assets | .catalog.npz (342.3 KiB) + tokenizer.json (2.03 MiB) | .catalog.npz (228.4 KiB) + tokenizer.json (2.03 MiB) | Fully offline cold start; zero network, zero torch / transformers |

---

## 3. Provenance & Compliance

- **Upstream Bases & License**: Derived from jhu-clsp/ettin-encoder-32m and jhu-clsp/ettin-encoder-17m (both Apache-2.0). All repository code, documentation, and released weights are licensed under Apache-2.0, with zero personal data, internal credentials, or third-party commercial relabel datasets.
- **Training Data & Leakage Discipline**: Built from the public `opendal/github-labels` dataset with a strict double time cutoff before 2026-12-01 00:00 UTC (`created_at` and `merged_at`), yielding 8,357 base training items and a 488-item grouped calibration pool (329 current-era train + 159 validation; 5-fold grouped OOF freezes all temperatures and thresholds with zero test-set tuning), plus 3,543 synthetic and counterfactual training examples constructed strictly from pre-cutoff data. Reference training and export scripts live in [train/](../train/).
- **Fail-Closed High-Risk Calibration**: Automatic `breaking-changes` labeling requires OOF Precision ≥ 90% and TP ≥ 3; otherwise the threshold is automatically locked to 1.01 (disabled).

---

## 4. Release v0.1.0 Assets & SHA-256 Checksums

Verify locally or in CI with `sha256sum -c SHA256SUMS.txt` or [runtime/verify_release.py](../runtime/verify_release.py):

| Filename | Purpose | Exact Size | SHA-256 |
|---|---|---:|---|
| `ettin-32m-opendal-zebro-int8.onnx` | 32M 7-bit safe INT8 ONNX model | 27,131,923 B (25.88 MiB) | `1f55e40c7a648ca3fefb5de37395d3c72b8238eab42ac596b7b848abb9775f66` |
| `ettin-32m-opendal-zebro-int8.catalog.npz` | 32M pre-encoded 123-way catalog vectors | 350,546 B (342.3 KiB) | `0929d816698ebacf51a7d82f539a6adebf2107aa754932182124550139e15fc1` |
| `ettin-17m-opendal-zebro-int8.onnx` | 17M 7-bit safe INT8 ONNX model | 15,401,068 B (14.69 MiB) | `143378655d85c9bc61dc8e8b76bb25a3cafa395e8885b17675f4c58163101def` |
| `ettin-17m-opendal-zebro-int8.catalog.npz` | 17M pre-encoded 123-way catalog vectors | 233,852 B (228.4 KiB) | `246d81650002e450c2dd82a4f2a32b103c6436fb209c8744dad32524130cfdcf` |
| `tokenizer.json` | Offline tokenizer (shared by both models) | 2,132,967 B (2.03 MiB) | `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1` |
| `catalog_descriptions.json` | 123-way OpenDAL component catalog | 61,516 B (60.1 KiB) | `104c6498d17afc515ecf6cade275ed966698d02c96cf9edc4add6f5d4ac576c6` |
| `calibration.json` | OOF-frozen temperatures & task thresholds | 691 B (0.7 KiB) | `b129a755467e3af02152f574056764eb145fbab035fb64efe290b041c546d608` |

---

## 5. Intended Use & Limitations

- **Intended Use**: PR/Issue category classification, 123-way dynamic component labeling, and `breaking-changes` alerting for Apache OpenDAL on secret-free `ubuntu-slim` CPU GitHub Actions runners; recommended with Issue abstention and `max_components=6`.
- **Out of Scope**: Concentrated title-prefix drift (e.g., `fix(bindings/...)` PRs expected as `feat`) should be enforced by Conventional Commits lint; zero-shot transfer to unrelated repositories requires retraining via [train/](../train/); automated alerts do not replace maintainer sign-off on breaking changes.
