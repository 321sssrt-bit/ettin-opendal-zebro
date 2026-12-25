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
"""Optional pre-cutoff 123-catalog 3-state relabeling script via any OpenAI-compatible endpoint.

Configure via environment variables:
  OPENAI_BASE_URL   (e.g., https://api.openai.com/v1 or a local vLLM/SGLang server)
  OPENAI_API_KEY    (bearer token)
  OPENAI_MODEL      (model identifier)

Strictly processes ONLY pre-cutoff base_pool items (zero calibration/test overlap).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from model_lib import ISSUE_CATS, PR_CATS, clean_body_for_model, is_generated_file


def build_prompt(row: dict[str, Any], catalog_labels: list[str]) -> list[dict[str, str]]:
    kind = row["kind"]
    cats = PR_CATS if kind == "pr" else ISSUE_CATS
    files = [f.get("path", "") for f in (row.get("files") or []) if not is_generated_file(f.get("path", ""))][:25]
    sys_msg = (
        "You label Apache OpenDAL GitHub items strictly from title, body, and changed paths.\n"
        f"Valid categories ({kind}): {json.dumps(cats)}\n"
        f"Valid catalog components ({len(catalog_labels)}): {json.dumps(catalog_labels)}\n"
        "Return strict JSON with keys: category (string), direct_components (list[str]), "
        "incidental_mentions (list[str] of catalog components mentioned only as comparison/baseline/examples)."
    )
    user_payload = {
        "kind": kind,
        "title": (row.get("title") or "").strip(),
        "body": clean_body_for_model(row.get("body"), limit=2000),
        **({"files": files} if kind == "pr" else {}),
    }
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def call_openai_compat(base_url: str, api_key: str, model: str, messages: list[dict[str, str]], timeout: int = 60) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional 3-state LLM relabeling strictly on pre-cutoff base_pool.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL", ""))
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--model", type=str, default=os.environ.get("OPENAI_MODEL", ""))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="0 processes all base_pool items")
    args = parser.parse_args()

    if not args.base_url or not args.model:
        raise ValueError("Set --base-url / OPENAI_BASE_URL and --model / OPENAI_MODEL")

    manifest = json.loads((args.artifacts_dir / "splits_manifest.json").read_text(encoding="utf-8"))
    catalog = json.loads((args.artifacts_dir / "catalog_descriptions.json").read_text(encoding="utf-8"))["components"]
    catalog_labels = [c["label"] for c in catalog]
    catalog_set = set(catalog_labels)
    rows_by_id = pickle.loads((args.artifacts_dir / "cutoff_rows.pkl").read_bytes())

    done_ids: set[str] = set()
    if args.out.exists():
        for ln in args.out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])

    todo_ids = [rid for rid in manifest["ids"]["base_pool"] if rid not in done_ids]
    if args.limit > 0:
        todo_ids = todo_ids[: args.limit]
    print(f"Relabeling {len(todo_ids)} pre-cutoff base_pool items (skipping {len(done_ids)} already done)...")

    def _work(rid: str) -> dict[str, Any]:
        row = rows_by_id[rid]
        msgs = build_prompt(row, catalog_labels)
        for attempt in range(3):
            try:
                parsed = call_openai_compat(args.base_url, args.api_key, args.model, msgs)
                direct = sorted(c for c in (parsed.get("direct_components") or []) if c in catalog_set)
                inc = sorted(c for c in (parsed.get("incidental_mentions") or []) if c in catalog_set and c not in direct)
                return {
                    "id": rid,
                    "kind": row["kind"],
                    "number": int(row["number"]),
                    "category": parsed.get("category"),
                    "direct_components": direct,
                    "incidental_mentions": inc,
                }
            except Exception as exc:
                if attempt == 2:
                    return {"id": rid, "error": str(exc)}
                time.sleep(2 ** attempt)
        return {"id": rid, "error": "exhausted"}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_work, rid) for rid in todo_ids]
        for idx, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 200 == 0 or idx == len(todo_ids):
                fout.flush()
                print(f"  progress {idx}/{len(todo_ids)}", flush=True)


if __name__ == "__main__":
    main()
