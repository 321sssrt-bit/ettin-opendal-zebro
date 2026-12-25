# ettin-opendal-zebro

**English** | [简体中文](README.zh-CN.md)

Zero-PyTorch, secret-free, single-core CPU auto-labeler for Apache OpenDAL ([#9913](https://github.com/apache/opendal/discussions/9913)), built on Apache-2.0 Ettin encoders and exported as 7-bit reduced-range INT8 ONNX (`reduce_range=True`).

## Models (Release v0.1.0)

| Model | ONNX (Bundle)¹ | 1-Core x86_64 P50 / RSS | Strict 166 | Track B (vs Live Labels) | Post-Rust 21 | Prospective PR-AUC² |
|---|---:|---:|---:|---:|---:|---:|
| **ettin-32m-opendal-zebro** | 25.88 MiB (28.3 MiB) | 226.0 ms / 154.8 MiB | **84.8%** | **96.2%** (Exact 89.3%) | **95.2%** | **0.9647** |
| **ettin-17m-opendal-zebro** | 14.69 MiB (17.0 MiB) | **102.7 ms** / **134.8 MiB** | 80.8% | 94.3% (Exact 85.3%) | 91.3% | 0.9478 |

- ¹ Binary units (`1 MiB = 1024² B`). Main table measured on 1-core non-`avx512_vnni` x86_64 Colab Xeon (`threads=1`, zero PyTorch, no INT8 saturation degradation observed); target CI runtime is GitHub Actions `ubuntu-slim`.
- ² Combined prospective PR-AUC (#9915–#10141, n=167) and random 10-PR blind audit (`seed=42`) are evaluated on 1-core ARM64 (`eval/pr_auc_summary.json`). On the 10-PR blind audit, both models achieve **100% P / 100% R / 10/10 Exact** on components and **0/10** breaking-changes false positives.

## Strengths & Known Limitations

**Strengths**
- **Zero-secret, single-core CPU**: Runs offline with 3 lightweight packages (`onnxruntime`, `tokenizers`, `numpy`); applicable linear `MatMul`/`Gemm` layers use `reduce_range=True` for non-`avx512_vnni` x86_64 stability.
- **Low false positives & refactor-resilient**: 96.2% component agreement with live OpenDAL GitHub labels on Track B (`FP=2`; default workflow runs `@cf/qwen/qwen3.8-27b`), 95.2% on post-`#10064` `rust/` refactor items (20 PRs + 1 Issue), and Fail-Closed `breaking-changes` (`TP=6, FP=1`).
- **Retrain-free catalog updates**: Refresh all 123 component vectors directly with pure ONNX via `runtime/build_catalog.py` (~0.7 s for 17M / ~1.4 s for 32M on 1-core ARM64 CPU, `max_abs_diff = 0.0`).

**Known Limitations**
- **Title-prefix drift**: Concentrated `fix(bindings/...)` PRs labeled `feat` lower PR category accuracy (27/40 PRs in Track C, 26 containing `expose`); pair with Conventional Commits lint.
- **Umbrella tracking Issues & sweeping PRs**: High-precision Issue thresholds (`0.70` on 32M) trade recall on 12–17 component umbrella tracking Issues and repo-wide sync PRs for low false positives. Under the baseline train split, 7 unseen components have 12 test positives with 6 hits (50% recall); excluding both train and validation leaves 4 strict zero-supervision services with 6 positives and 3 hits (50% recall), with all misses occurring inside 12–17 component items. Sweeping PRs should keep `max_components=6`.
- **Catalog sync & human sign-off**: Brand-new services require running `runtime/build_catalog.py` after merge to enter the catalog; automated `breaking-changes` alerts do not replace maintainer sign-off.

## Quick Start

Fetch the pinned `v0.1.0` ONNX bundle and `SHA256SUMS.txt` from [Releases](https://github.com/321sssrt-bit/ettin-opendal-zebro/releases/tag/v0.1.0), then verify and run offline:

```bash
pip install -r runtime/requirements.txt
python3 runtime/verify_release.py --weights-dir /path/to/release_v0.1.0 --tiers 32m,17m
cat samples.jsonl | python3 runtime/label_onnx.py --weights-dir /path/to/release_v0.1.0 --tier 32m --max-components 6
```

## Documentation

- [Benchmark](docs/BENCHMARK.md) — Baseline comparison, PR-AUC curves, random 10-PR blind audit, reproduction commands
- [Model Card](docs/MODEL_CARD.md) — Architecture, Apache-2.0 provenance, `v0.1.0` SHA-256 checksums, limitations
- [Integration Guide](docs/INTEGRATION.md) — Drop-in `dev/scripts/label.py` adapter, GitHub Actions YAML, catalog rebuild, Shadow Mode

## Repository Layout

- `runtime/` — Zero-PyTorch ONNX inference, OpenDAL adapter, pure-ONNX catalog rebuilder, offline release verifier
- `eval/` — Window evaluation, PR-AUC and baseline plotting, random 10-PR audit, public GitHub blind snapshots
- `train/` — Reference training, pre-adaptation, distillation, model soup, and 7-bit safe INT8 ONNX export pipeline
- `docs/` — English and Chinese (`docs/zh-CN/`) documentation and benchmark charts

## License

[Apache-2.0](LICENSE)
