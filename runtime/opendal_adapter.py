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
"""Drop-in local CPU classifier adapter for Apache OpenDAL dev/scripts/label.py.

Replaces Cloudflare Workers AI (`CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_API_TOKEN`)
in `dev/scripts/label.py` while preserving the exact `classify(body)` contract and
strict JSON output schema validated by `selected_labels()`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

try:
    from .label_onnx import OpenDalOnnxLabeler
except ImportError:
    from label_onnx import OpenDalOnnxLabeler


def _normalize_files(files: list[Any]) -> list[dict[str, Any]]:
    norm: list[dict[str, Any]] = []
    for f in files or []:
        if isinstance(f, str):
            norm.append({"path": f})
        elif isinstance(f, dict):
            path = f.get("path") or f.get("filename") or ""
            norm.append(
                {
                    "path": path,
                    "additions": int(f.get("additions") or 0),
                    "deletions": int(f.get("deletions") or 0),
                }
            )
    return norm


def build_labeler_from_dir(
    weights_dir: Path | str,
    tier: str = "32m",
    threads: int = 1,
    max_components: int | None = 6,
    expected_sha256: str | None = None,
) -> OpenDalOnnxLabeler:
    """Instantiate an OpenDalOnnxLabeler from a pinned v0.1.0 weights directory."""
    wdir = Path(weights_dir)
    model_key = f"ettin-{tier}-opendal-zebro"
    cal_all = json.loads((wdir / "calibration.json").read_text(encoding="utf-8"))
    if model_key not in cal_all:
        raise KeyError(f"Model key {model_key!r} not found in {wdir / 'calibration.json'}")
    return OpenDalOnnxLabeler(
        onnx_path=wdir / f"{model_key}-int8.onnx",
        tokenizer_path=wdir / "tokenizer.json",
        catalog_path=wdir / "catalog_descriptions.json",
        calibration=cal_all[model_key]["calibration"],
        catalog_npz=wdir / f"{model_key}-int8.catalog.npz",
        expected_sha256=expected_sha256,
        threads=threads,
        max_components=max_components,
    )


def format_for_opendal(pred: dict[str, Any], abstain_issue_to_unclassified: bool = True) -> dict[str, Any]:
    """Convert OpenDalOnnxLabeler.predict() output into dev/scripts/label.py schema."""
    if pred["kind"] == "pr":
        return {
            "category": pred["category"],
            "components": list(pred["components"]),
            "breaking_change": bool(pred["breaking_change_auto"]),
        }
    cat = pred.get("predicted_class") or "unclassified"
    if abstain_issue_to_unclassified and pred.get("low_confidence_abstain"):
        cat = "unclassified"
    return {
        "category": cat,
        "components": list(pred["components"]),
    }


def make_classify_fn(
    weights_dir: Path | str | None = None,
    tier: str = "32m",
    threads: int = 1,
    max_components: int | None = 6,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a drop-in `classify(body)` callable for `dev/scripts/label.py`'s `infer=` parameter."""
    resolved_dir = Path(weights_dir or os.environ.get("OPENDAL_LABELER_DIR", ".cache/ettin-opendal-zebro"))
    labeler = build_labeler_from_dir(
        weights_dir=resolved_dir,
        tier=tier,
        threads=threads,
        max_components=max_components,
    )

    def classify(body: dict[str, Any]) -> dict[str, Any]:
        schema_props = (
            body.get("response_format", {})
            .get("json_schema", {})
            .get("schema", {})
            .get("properties", {})
        )
        is_pr = "breaking_change" in schema_props
        user_msg = next(
            (m["content"] for m in reversed(body.get("messages", [])) if m.get("role") == "user"),
            "{}",
        )
        payload = json.loads(user_msg) if isinstance(user_msg, str) else user_msg
        item = {
            "kind": "pr" if is_pr else "issue",
            "title": payload.get("title") or "",
            "body": payload.get("body") or "",
            "files": _normalize_files(payload.get("files") or []),
            "partial_diff": payload.get("partial_diff") or [],
        }
        pred = labeler.predict(item)
        return format_for_opendal(pred)

    return classify


def classify_github_item(
    labeler: OpenDalOnnxLabeler,
    item: dict[str, Any],
    files: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Direct interface accepting raw GitHub item + PR files (preserves line churn counts)."""
    is_pr = "pull_request" in item
    partial_diff = []
    for f in files or []:
        patch = f.get("patch") or ""
        if patch:
            partial_diff.append({"path": f.get("filename") or f.get("path") or "", "patch": patch})
    row = {
        "kind": "pr" if is_pr else "issue",
        "title": item.get("title") or "",
        "body": item.get("body") or "",
        "files": _normalize_files(files or []),
        "partial_diff": partial_diff,
    }
    pred = labeler.predict(row)
    return format_for_opendal(pred)
