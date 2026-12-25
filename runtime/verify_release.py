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
"""Offline zero-PyTorch verification harness for v0.1.0 release assets.

Checks performed in strict offline mode (network sockets blocked, torch/transformers blocked):
  1. Verifies SHA-256 checksums for every file listed in SHA256SUMS.txt.
  2. Verifies zero-PyTorch single-core CPU inference for both released tiers (32M and 17M).
  3. Runs deterministic behavioral assertions (post-#10064 rust/ paths, CI rule fusion,
     incidental-mention veto, uncatalogued crate omission, max_components=6 guard,
     and dev/scripts/label.py adapter contract parity).
  4. Verifies runtime/build_catalog.py reproduces the precomputed .catalog.npz vectors.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.abc
import json
import sys
from pathlib import Path
from typing import Any


class _BlockForbiddenImports(importlib.abc.MetaPathFinder):
    FORBIDDEN = {"torch", "transformers"}

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> None:
        root = fullname.split(".", 1)[0]
        if root in self.FORBIDDEN:
            raise ImportError(f"Blocked forbidden runtime dependency: {fullname}")
        return None


def _install_offline_guards() -> None:
    sys.meta_path.insert(0, _BlockForbiddenImports())

    def _audit_hook(event: str, _args: Any) -> None:
        if event in {"socket.connect", "socket.getaddrinfo", "urllib.Request"}:
            raise RuntimeError(f"Blocked network operation in offline verification: {event}")

    sys.addaudithook(_audit_hook)


def verify_sha256sums(weights_dir: Path, tiers: list[str]) -> dict[str, str]:
    sums_path = weights_dir / "SHA256SUMS.txt"
    if not sums_path.exists():
        raise FileNotFoundError(f"Missing {sums_path}")
    required = {
        "tokenizer.json",
        "catalog_descriptions.json",
        "calibration.json",
    }
    for tier in tiers:
        model_key = f"ettin-{tier}-opendal-zebro"
        required.add(f"{model_key}-int8.onnx")
        required.add(f"{model_key}-int8.catalog.npz")

    listed: dict[str, str] = {}
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        expected, fname = ln.split(None, 1)
        listed[fname.strip()] = expected

    missing_from_sums = sorted(required - set(listed.keys()))
    if missing_from_sums:
        raise KeyError(f"Required files missing from SHA256SUMS.txt: {missing_from_sums}")

    verified: dict[str, str] = {}
    for fname, expected in listed.items():
        fpath = weights_dir / fname
        if fname in required and not fpath.exists():
            raise FileNotFoundError(f"Missing required asset listed in SHA256SUMS.txt: {fpath}")
        if not fpath.exists():
            continue
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {fname}: expected {expected}, got {actual}")
        verified[fname] = actual
    return verified


def run_sanity_suite(weights_dir: Path, tier: str, expected_onnx_sha: str) -> dict[str, Any]:
    import numpy as np
    from build_catalog import encode_catalog_onnx
    from label_onnx import OpenDalOnnxLabeler
    from opendal_adapter import format_for_opendal, make_classify_fn

    model_key = f"ettin-{tier}-opendal-zebro"
    cal_all = json.loads((weights_dir / "calibration.json").read_text(encoding="utf-8"))
    cal = cal_all[model_key]["calibration"]
    onnx_path = weights_dir / f"{model_key}-int8.onnx"
    npz_path = weights_dir / f"{model_key}-int8.catalog.npz"
    tok_path = weights_dir / "tokenizer.json"
    cat_path = weights_dir / "catalog_descriptions.json"

    labeler = OpenDalOnnxLabeler(
        onnx_path=onnx_path,
        tokenizer_path=tok_path,
        catalog_path=cat_path,
        calibration=cal,
        catalog_npz=npz_path,
        expected_sha256=expected_onnx_sha,
        threads=1,
        max_components=6,
    )

    # 1. Post-#10064 rust/services/* refactor path check
    pr_rust = labeler.predict(
        {
            "kind": "pr",
            "title": "fix(services/webdav): reject overwriting a directory on rename",
            "body": "Checks destination before COPY/MOVE.\n\n# Breaking changes\nNone.",
            "files": [{"path": "rust/services/webdav/src/core.rs", "additions": 24, "deletions": 2}],
        }
    )
    assert pr_rust["category"] == "fix", f"[{tier}] Expected fix, got {pr_rust}"
    assert "services/webdav" in pr_rust["components"], f"[{tier}] Missing services/webdav: {pr_rust}"
    assert pr_rust["breaking_change_auto"] is False, f"[{tier}] Unexpected breaking_change_auto: {pr_rust}"

    # 2. Strict CI rule check
    pr_ci = labeler.predict(
        {
            "kind": "pr",
            "title": "ci: pin workflow action digest",
            "body": "Updates GitHub Actions workflow.",
            "files": [{"path": ".github/workflows/ci_core.yml", "additions": 4, "deletions": 4}],
        }
    )
    assert pr_ci["category"] == "ci" and pr_ci["category_source"] == "rule_only_ci_files", pr_ci

    # 3. Incidental-mention Issue veto (works fine on S3, fails on GCS)
    iss_inc = labeler.predict(
        {
            "kind": "issue",
            "title": "GCS returns 403 on presign write",
            "body": "The exact same code works fine on S3 and minio, but fails with 403 on Google Cloud Storage (gcs).",
        }
    )
    assert iss_inc["predicted_class"] == "bug", f"[{tier}] Expected bug, got {iss_inc}"
    assert "services/gcs" in iss_inc["components"], f"[{tier}] Missing services/gcs: {iss_inc}"
    assert "services/s3" not in iss_inc["components"], f"[{tier}] Incidental services/s3 not vetoed: {iss_inc}"

    # 3b. Uncatalogued helper crate omission check (#9953 azure-common -> [])
    pr_uncat = labeler.predict(
        {
            "kind": "pr",
            "title": "fix(services/azure-common): omit credentials from AzureStorageConfig debug output",
            "body": "Redacts secret fields in Debug impl.",
            "files": [{"path": "core/services/azure-common/src/lib.rs", "additions": 12, "deletions": 4}],
        }
    )
    assert pr_uncat["category"] == "fix", f"[{tier}] Expected fix on #9953, got {pr_uncat}"
    assert pr_uncat["components"] == [], f"[{tier}] Uncatalogued azure-common should map to [], got {pr_uncat['components']}"

    # 4. Large cross-cutting PR max_components=6 guard
    many_files = [{"path": f"rust/services/{s}/src/core.rs", "additions": 10, "deletions": 2} for s in [
        "s3", "gcs", "oss", "azblob", "fs", "http", "webdav", "sftp", "redis", "memory"
    ]]
    pr_bulk = labeler.predict(
        {
            "kind": "pr",
            "title": "refactor(services): unify shared retry helper",
            "body": "Updates 10 services.",
            "files": many_files,
        }
    )
    assert len(pr_bulk["components"]) <= 6, f"[{tier}] max_components=6 violated: {pr_bulk['components']}"

    # 5. Adapter contract check against dev/scripts/label.py schema
    classify = make_classify_fn(weights_dir=weights_dir, tier=tier, threads=1, max_components=6)
    pr_body = {
        "messages": [
            {"role": "system", "content": "classify"},
            {"role": "user", "content": json.dumps({
                "title": "feat(services/s3): support conditional write",
                "body": "Adds if-none-match support.",
                "files": ["rust/services/s3/src/writer.rs"],
                "partial_diff": [],
            })},
        ],
        "response_format": {
            "json_schema": {"schema": {"properties": {"category": {}, "components": {}, "breaking_change": {}}}}
        },
    }
    adapted = classify(pr_body)
    assert set(adapted.keys()) == {"category", "components", "breaking_change"}, adapted
    assert adapted["category"] == "feat" and "services/s3" in adapted["components"], adapted
    iss_adapted = format_for_opendal(iss_inc)
    assert set(iss_adapted.keys()) == {"category", "components"}, iss_adapted

    # 6. Catalog rebuild parity check (pure ONNX, zero PyTorch)
    entries = json.loads(cat_path.read_text(encoding="utf-8"))["components"]
    z_raw_re, z_proj_re = encode_catalog_onnx(onnx_path, tok_path, entries, threads=1)
    shipped = np.load(npz_path)
    raw_diff = float(np.max(np.abs(z_raw_re - shipped["z_cat_raw"])))
    proj_diff = float(np.max(np.abs(z_proj_re - shipped["z_cat_proj"])))
    assert raw_diff < 1e-4 and proj_diff < 1e-4, f"[{tier}] Catalog parity drift: raw={raw_diff}, proj={proj_diff}"

    return {
        "tier": tier,
        "onnx_mib": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "sample_pr_ms": pr_rust["latency_ms"],
        "sample_issue_ms": iss_inc["latency_ms"],
        "catalog_rebuild_max_abs_diff": round(max(raw_diff, proj_diff), 7),
        "torch_loaded": "torch" in sys.modules,
        "transformers_loaded": "transformers" in sys.modules,
    }


def main() -> None:
    _install_offline_guards()
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    parser = argparse.ArgumentParser(description="Verify v0.1.0 release checksums and offline zero-PyTorch execution.")
    parser.add_argument("--weights-dir", type=Path, required=True, help="Directory with v0.1.0 release files and SHA256SUMS.txt")
    parser.add_argument("--tiers", type=str, default="32m,17m", help="Comma-separated tiers to test")
    args = parser.parse_args()

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    verified = verify_sha256sums(args.weights_dir, tiers)
    summaries = []
    for tier in tiers:
        fname = f"ettin-{tier}-opendal-zebro-int8.onnx"
        summaries.append(run_sanity_suite(args.weights_dir, tier, verified[fname]))

    print(
        json.dumps(
            {
                "status": "PASS",
                "verified_files": len(verified),
                "tiers": summaries,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
