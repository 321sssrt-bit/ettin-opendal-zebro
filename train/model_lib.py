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
"""
v2 Shared feature extraction, Per-Component Local Context Micro-Decider (7-bit safe INT8 ONNX),
and High-Confidence PR Rule Fusion layer.

Key v2 upgrades over v1 :
1. Time-aware historical path mapper (src/services/*, core/src/services/*, core/services/*,
   core/core/*, .github/services/*, ci_bindings_*, ci_service_*).
2. Richer item features (dim=20): adds CC scope (ci/deps/docs), tightened only_ci_files,
   only_lock_or_manifest_files, and diff public-API removal cue.
3. Richer component features (dim=9): adds path_line_share, CC scope hit, and local
   baseline/incidental vs error/target context cues.
4. P1-1 Per-Component Local Token Context Matching (single encoder pass, standard ONNX Gather):
   gathers K=6 local token hidden states around each component's mention span -> z_local [B, C, D]
   -> local_role_proj (8-d) + local-to-catalog cosine sim, eliminating average-pooling washout!
5. P0-2 Auditable High-Confidence PR Rule Prior layer (only overrides clear unambiguous PRs;
   conflicts and mixed PRs stay 100% neural).
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

WORK_DIR = Path(os.environ.get("OPENDAL_WORK_DIR", "."))
ARTIFACTS_DIR = WORK_DIR / "artifacts"
MODEL_ID = os.environ.get("OPENDAL_MODEL_ID", "jhu-clsp/ettin-encoder-17m")

PR_CATS = ["feat", "fix", "refactor", "docs", "ci", "build", "chore"]
ISSUE_CATS = ["bug", "enhancement", "documentation", "research", "release", "unclassified"]
PR_CAT_TO_IDX = {c: i for i, c in enumerate(PR_CATS)}
ISSUE_CAT_TO_IDX = {c: i for i, c in enumerate(ISSUE_CATS)}

COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
CC_RE = re.compile(r"^(feat|fix|refactor|docs|ci|build|chore|perf|test|style|revert)(?:\(([^)]*)\))?(!)?\s*:", re.IGNORECASE)
DEPS_RE = re.compile(r"\b(?:deps|deps-dev|dependabot|bump|upgrade|update .* requirement)\b", re.IGNORECASE)
BC_HEADER_RE = re.compile(r"(?:^|\n)#{1,4}\s*breaking\s+changes?\b(.*?)(?:\n#{1,4}\s|\Z)", re.IGNORECASE | re.DOTALL)
BC_EMPTY_RE = re.compile(r"^\s*(?:none|n/?a|no|nothing|nil|-|\*|tbd|no breaking changes?)?\s*\.?\s*$", re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
PUB_REMOVE_RE = re.compile(r"^-\s*pub(?:\s*\([^)]*\))?\s+(?:async\s+)?(?:fn|struct|enum|trait|type|mod)\s+(\w+)", re.MULTILINE)
PUB_ADD_RE = re.compile(r"^\+\s*pub(?:\s*\([^)]*\))?\s+(?:async\s+)?(?:fn|struct|enum|trait|type|mod)\s+(\w+)", re.MULTILINE)

INCIDENTAL_CTX_RE = re.compile(
    r"\b(?:works?\s+(?:fine|well|properly|ok|as\s+expected)?\s*(?:on|with|for|in)|"
    r"fine\s+(?:on|with)|unlike|compared\s+(?:to|with)|similar\s+to|same\s+as|"
    r"for\s+example|e\.g\.|such\s+as|instead\s+of|not\s+affected|already\s+(?:has|supports?|works?)|"
    r"reference|baseline|like\s+how)\b",
    re.IGNORECASE,
)
TARGET_CTX_RE = re.compile(
    r"\b(?:fail(?:s|ed|ing|ure)?|error|bug|panic|crash|broken|issue\s+(?:with|in|on)|"
    r"403|404|500|502|503|timeout|hang|freeze|incorrect|wrong|missing|doesn'?t\s+work|"
    r"cannot|can'?t|unable\s+to|support\s+(?:for)?|add\s+support|implement|fix)\b",
    re.IGNORECASE,
)

SERVICE_PATH_ALIASES = {
    "hf": "huggingface",
    "mini-moka": "mini_moka",
    "vercel-artifacts": "vercel_artifacts",
    "vercel-blob": "vercel_blob",
    "cloudflare-kv": "cloudflare_kv",
    "aliyun-drive": "aliyun_drive",
    "baidu-netdisk": "baidu_netdisk",
    "yandex-disk": "yandex_disk",
    "lakefs-s3": "lakefs_s3",
    "hdfs-native": "hdfs_native",
    "gcs-grpc": "gcs_grpc",
    "nebula-graph": "nebula_graph",
    "s3-express": "s3_express",
    "s3-tables": "s3_tables",
    "fs-native": "fs_native",
}

LOCAL_WINDOW_K = 6


def is_generated_file(path: str) -> bool:
    name = Path(path).name
    return (
        name.endswith(".lock")
        or name in {"pnpm-lock.yaml", "package-lock.json", "services.json", "generated.js", "capabilities.json"}
        or name.startswith("DEPENDENCIES.")
    )


def is_lock_or_manifest(path: str) -> bool:
    name = Path(path).name
    return is_generated_file(path) or name in {
        "Cargo.toml", "package.json", "pyproject.toml", "pom.xml", "go.mod", "go.sum",
        "Gemfile", "Gemfile.lock", "pubspec.yaml", "composer.json", "build.gradle",
    }


def norm_rel_path(path: str) -> str:
    """Strip leading './' and '/' without stripping leading '.' from dotfiles like '.github/'."""
    p = path.strip()
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def is_strict_ci_file(path: str) -> bool:
    p = norm_rel_path(path)
    if p.startswith((".github/workflows/", ".github/services/", ".github/actions/", ".github/scripts/", "fixtures/")):
        return True
    if p in {".github/dependabot.yml", ".github/dependabot.yaml", "justfile", "Makefile"}:
        return True
    return False


def is_docs_file(path: str) -> bool:
    p = norm_rel_path(path)
    return p.endswith((".md", ".mdx", ".rst", ".txt")) or p.startswith(("website/", "docs/", "core/src/docs/", "rust/core/src/docs/"))


def mirror_core_to_rust_path(path: str) -> str:
    """Mirror historical core/* paths to #10064 rust/* layout while preserving exact component identity."""
    p = norm_rel_path(path)
    if p.startswith("core/services/"):
        return "rust/services/" + p[len("core/services/"):]
    for svc_pref in ("core/core/src/services/", "core/src/services/"):
        if p.startswith(svc_pref):
            rest = p[len(svc_pref):]
            if rest in {"mod.rs", "lib.rs"}:
                return "rust/core/src/services/" + rest
            if "/" in rest:
                svc, tail = rest.split("/", 1)
                return f"rust/services/{svc}/src/{tail}"
            return f"rust/services/{rest.removesuffix('.rs')}/src/mod.rs"
    if p.startswith("core/layers/"):
        return "rust/layers/" + p[len("core/layers/"):]
    if p.startswith("core/core/"):
        return "rust/core/" + p[len("core/core/"):]
    if p.startswith("core/src/"):
        return "rust/core/src/" + p[len("core/src/"):]
    if p.startswith("core/"):
        return "rust/" + p[len("core/"):]
    return path


def mirror_row_core_to_rust(row: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of a PR row with core/* file & diff paths mirrored to rust/*."""
    if row.get("kind") != "pr":
        return row
    files = row.get("files") or []
    if not any(norm_rel_path(f.get("path") or "").startswith("core/") for f in files):
        return row
    r2 = dict(row)
    r2["files"] = [{**f, "path": mirror_core_to_rust_path(f.get("path") or "")} for f in files]
    if row.get("partial_diff"):
        r2["partial_diff"] = [{**d, "path": mirror_core_to_rust_path(d.get("path") or "")} for d in row["partial_diff"]]
    if row.get("title"):
        r2["title"] = re.sub(r"\bin\s+/core(?=$|\s|[.,;:\)])", "in /rust", r2["title"])
    return r2


def clean_body_for_model(text: str | None, limit: int = 1800) -> str:
    if not text:
        return ""
    s = COMMENT_RE.sub(" ", text)

    def _trim_fence(m: re.Match[str]) -> str:
        blk = m.group(0)
        return blk if len(blk) <= 320 else blk[:220] + "\n... [trimmed] ...\n```"

    s = CODE_FENCE_RE.sub(_trim_fence, s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s[:limit]


def has_substantive_breaking_section(body: str | None) -> float:
    if not body:
        return 0.0
    clean = COMMENT_RE.sub(" ", body)
    m = BC_HEADER_RE.search(clean)
    if not m:
        return 0.0
    content = m.group(1).strip()
    if not content or BC_EMPTY_RE.match(content):
        return 0.0
    return 1.0


def has_pub_api_removal(partial_diff: list[dict[str, Any]] | None) -> float:
    if not partial_diff:
        return 0.0
    removed: set[str] = set()
    added: set[str] = set()
    for d in partial_diff:
        p = d.get("path") or ""
        if is_generated_file(p) or "test" in p.lower():
            continue
        patch = d.get("patch") or ""
        removed.update(PUB_REMOVE_RE.findall(patch))
        added.update(PUB_ADD_RE.findall(patch))
    return 1.0 if (removed - added) else 0.0


def map_path_v2(path: str, catalog_set: set[str]) -> tuple[list[str], str]:
    p = norm_rel_path(path)
    if is_generated_file(p):
        return [], "gen"

    if p.startswith("website/"):
        return (["website"] if "website" in catalog_set else []), "high"
    if p.startswith(".github/workflows/docs"):
        return (["website"] if "website" in catalog_set else []), "medium"

    if p.startswith("bindings/"):
        parts = p.split("/")
        if len(parts) >= 2:
            cand = f"bindings/{parts[1]}"
            if cand in catalog_set:
                tier = "medium" if (len(parts) == 3 and parts[2] in {"Cargo.toml", "package.json", "pyproject.toml", "pom.xml"}) else "high"
                return [cand], tier
    if p.startswith("integrations/"):
        parts = p.split("/")
        if len(parts) >= 2:
            cand = f"integrations/{parts[1]}"
            if cand in catalog_set:
                tier = "medium" if (len(parts) == 3 and parts[2] == "Cargo.toml") else "high"
                return [cand], tier

    for prefix, tier in [
        ("rust/services/", "high"),
        ("rust/core/src/services/", "high"),
        ("core/services/", "high"),
        ("core/core/src/services/", "high"),
        ("core/src/services/", "high"),
        ("src/services/", "high"),
        (".github/services/", "medium"),
        ("fixtures/", "medium"),
    ]:
        if p.startswith(prefix):
            rest = p[len(prefix):].split("/")
            if rest and rest[0]:
                raw = rest[0].removesuffix(".rs")
                norm = SERVICE_PATH_ALIASES.get(raw, raw.replace("-", "_"))
                cand = f"services/{norm}"
                if cand in catalog_set:
                    return [cand], tier

    if p.startswith(".github/workflows/ci_bindings_"):
        lang = Path(p).stem.removeprefix("ci_bindings_")
        cand = f"bindings/{lang}"
        if cand in catalog_set:
            return [cand], "medium"
    if p.startswith(".github/workflows/ci_service_"):
        raw = Path(p).stem.removeprefix("ci_service_")
        norm = SERVICE_PATH_ALIASES.get(raw, raw.replace("-", "_"))
        cand = f"services/{norm}"
        if cand in catalog_set:
            return [cand], "medium"

    if p.startswith(("rust/core/", "rust/layers/", "rust/edge/", "rust/tests/", "rust/benches/", "rust/fuzz/")):
        return (["core"] if "core" in catalog_set else []), "high"
    if p.startswith(("core/core/", "core/layers/", "core/edge/", "core/tests/", "core/benches/", "core/fuzz/", "core/src/")):
        return (["core"] if "core" in catalog_set else []), "high"
    if p in {"core/src/lib.rs", "src/lib.rs"} or p.startswith(("src/raw/", "src/types/", "src/layers/", "src/ops/", "src/error")):
        return (["core"] if "core" in catalog_set else []), "high"
    if p.startswith(("rust/", "core/")):
        return (["core"] if "core" in catalog_set else []), "medium"
    return [], "none"


def apply_high_conf_pr_rule(row: dict[str, Any]) -> tuple[str | None, str]:
    """
    P0-2 Auditable High-Confidence PR Category Rule layer.
    Returns (predicted_category_or_None, rule_name).
    Only fires on clear, unambiguous PRs; conflicts/mixed PRs return (None, 'neural').
    """
    if row.get("kind") != "pr":
        return None, "neural"
    title = (row.get("title") or "").strip()
    m = CC_RE.match(title)
    pref = m.group(1).lower() if m else ""
    scope = (m.group(2) or "").lower() if m else ""
    files_raw = [f.get("path", "") for f in (row.get("files") or [])]
    src_files = [p for p in files_raw if not is_generated_file(p)]

    # 1. Clear dependency bump -> build (OpenDAL .github/LABELS.md explicit rule)
    if DEPS_RE.search(title) and (
        scope in {"deps", "deps-dev", "build"}
        or (files_raw and all(is_lock_or_manifest(p) or p.endswith(".csv") for p in files_raw))
    ):
        return "build", "rule_deps_build"

    # 2. Pure CI workflow / CI infra changes (fixes fix(ci): / chore(ci):!)
    if src_files and all(is_strict_ci_file(p) for p in src_files):
        if pref not in {"docs", "build"} and not DEPS_RE.search(title):
            return "ci", "rule_only_ci_files"

    # 3. Pure docs / website markdown changes (unless title explicitly says ci/build)
    if src_files and all(is_docs_file(p) for p in src_files):
        if pref in {"", "docs", "chore", "fix", "feat", "refactor"} and not DEPS_RE.search(title):
            # Website JS/TS code under website/src/ could be feat/fix; restrict pure rule to .md/.mdx/.rst
            if all(p.endswith((".md", ".mdx", ".rst", ".txt")) for p in src_files):
                return "docs", "rule_only_markdown_docs"

    # 4. Explicit perf: prefix -> refactor (OpenDAL convention)
    if pref == "perf":
        return "refactor", "rule_perf_refactor"

    return None, "neural"


class CatalogFeatureExtractorV2:
    ITEM_FEAT_DIM = 20
    COMP_FEAT_DIM = 9

    def __init__(self, catalog_entries: list[dict[str, Any]]):
        self.entries = catalog_entries
        self.labels = [e["label"] for e in catalog_entries]
        self.label_to_idx = {lbl: i for i, lbl in enumerate(self.labels)}
        self.catalog_set = set(self.labels)
        self.alias_patterns: list[re.Pattern[str]] = []

        extra = {
            "bindings/cpp": {"c++", "cpp"},
            "bindings/dotnet": {".net", "csharp", "c#", "dotnet"},
            "bindings/nodejs": {"node", "node.js", "nodejs", "typescript", "napi"},
            "bindings/python": {"python", "pyo3", "pypi"},
            "bindings/java": {"java", "jvm", "jni", "maven"},
            "bindings/go": {"golang", "bindings/go"},
            "bindings/c": {"bindings/c", "libopendal_c", "opendal.h"},
            "bindings/d": {"bindings/d", "dlang"},
            "services/fs": {"services/fs", "filesystem", "local fs"},
            "services/http": {"services/http", "http backend", "http service"},
            "services/memory": {"services/memory", "in-memory", "memory service"},
            "services/azblob": {"azblob", "azure blob", "azurite"},
            "services/azdls": {"azdls", "azure data lake", "adls"},
            "services/gcs": {"gcs", "google cloud storage"},
            "services/oss": {"services/oss", "aliyun oss", "alibaba oss", "oss"},
            "services/s3": {"s3", "aws s3", "minio", "r2"},
        }
        # Symmetrical safe phrase regexes for the 2 single-letter binding names (bindings/c, bindings/d)
        # Blocks 'C++', 'C#', standalone variable names; newline-safe so title & full-text match identically!
        peer_langs = r"(?:go|golang|python|java|nodejs|node\.js|rust|cpp|c\+\+|ruby|lua|php|zig|swift|dart|dotnet|haskell|ocaml|c|d)"
        end_bound = r"(?=\s+(?:binding|bindings|api|sdk|wrapper)|\s*$|\s*\n|[.,;:\)])"
        safe_phrase_extra = {
            "bindings/c": [
                r"c\s+(?:binding|bindings|api|sdk|wrapper|ffi|header)",
                rf"c(?:\s*,\s*|\s+and\s+){peer_langs}\s+(?:binding|bindings|api|sdk)",
                rf"(?:in|for|to)\s+(?:the\s+)?(?:generated\s+)?c(?:\s+(?:binding|bindings|api|sdk)|(?:\s*,\s*|\s+and\s+){peer_langs}|{end_bound})",
                rf"{peer_langs}(?:\s*,\s*|\s+and\s+)c{end_bound}",
                r"c\s*,\s*go",
                r"go\s*,\s*c(?![a-z0-9_+#])",
            ],
            "bindings/d": [
                r"d\s+(?:binding|bindings|api|sdk|wrapper)",
                rf"d(?:\s*,\s*|\s+and\s+){peer_langs}\s+(?:binding|bindings|api|sdk)",
                rf"(?:in|for|to)\s+(?:the\s+)?(?:generated\s+)?d(?:\s+(?:binding|bindings|api|sdk)|(?:\s*,\s*|\s+and\s+){peer_langs}|{end_bound})",
                rf"{peer_langs}(?:\s*,\s*|\s+and\s+)d{end_bound}",
            ],
        }
        for e in catalog_entries:
            lbl = e["label"]
            als = set(a.lower() for a in e.get("aliases", []))
            als.add(lbl.lower())
            als.update(extra.get(lbl, set()))
            filtered = [a for a in als if len(a) >= 2 or "/" in a]
            parts = [re.escape(a) for a in sorted(filtered, key=len, reverse=True)]
            parts.extend(safe_phrase_extra.get(lbl, []))
            pat = "|".join(parts)
            # Negative lookahead blocks '+' and '#' right after 'c' so 'C++' / 'C#' never trigger bindings/c
            tail_guard = r"(?![a-z0-9_+#])" if lbl == "bindings/c" else r"(?![a-z0-9_])"
            self.alias_patterns.append(re.compile(rf"(?<![a-z0-9_])(?:{pat}){tail_guard}", re.IGNORECASE))

    def build_model_text(self, row: dict[str, Any]) -> str:
        kind = row["kind"]
        title = (row.get("title") or "").strip()
        body = clean_body_for_model(row.get("body"), limit=1500)
        if kind == "pr":
            files = row.get("files") or []
            src = [f["path"] for f in files if not is_generated_file(f.get("path", ""))]
            gen = [f["path"] for f in files if is_generated_file(f.get("path", ""))]
            file_line = "Files: " + ", ".join(src[:22]) if src else "Files: (none)"
            if gen:
                file_line += f" | Generated: {', '.join(gen[:6])}"
            diff_snip = ""
            if row.get("diff_summary"):
                diff_snip = f"\nDiff: {str(row['diff_summary'])[:500]}"
            elif row.get("partial_diff"):
                chunks = []
                for d in row["partial_diff"]:
                    p = d.get("path") or ""
                    if is_generated_file(p):
                        continue
                    patch = (d.get("patch") or "")[:300]
                    if patch:
                        chunks.append(f"{p}: {patch}")
                    if sum(len(x) for x in chunks) >= 600:
                        break
                if chunks:
                    diff_snip = "\nDiff: " + "\n".join(chunks)[:650]
            return f"[PR] {title}\n{file_line}\n{body}{diff_snip}"
        return f"[ISSUE] {title}\n{body}"

    def extract_item_features(self, row: dict[str, Any]) -> np.ndarray:
        feat = np.zeros(self.ITEM_FEAT_DIM, dtype=np.float32)
        title = (row.get("title") or "").strip()
        body = row.get("body") or ""
        m = CC_RE.match(title)
        scope = ""
        if m:
            pref = m.group(1).lower()
            scope = (m.group(2) or "").lower()
            if pref in PR_CAT_TO_IDX:
                feat[PR_CAT_TO_IDX[pref]] = 1.0
            elif pref == "test":
                feat[7] = 1.0
            else:
                feat[8] = 1.0
            if m.group(3) == "!":
                feat[9] = 1.0
        if DEPS_RE.search(title):
            feat[10] = 1.0
        feat[11] = has_substantive_breaking_section(body)
        if row["kind"] == "pr":
            feat[19] = 1.0
            files_all = [f.get("path", "") for f in (row.get("files") or [])]
            files_src = [p for p in files_all if not is_generated_file(p)]
            if files_src:
                if all(is_docs_file(p) for p in files_src):
                    feat[12] = 1.0
                if all(is_strict_ci_file(p) for p in files_src):
                    feat[13] = 1.0
            if files_all and all(is_lock_or_manifest(p) or p.endswith(".csv") for p in files_all):
                feat[17] = 1.0
            if scope == "ci" or scope.startswith("ci/"):
                feat[14] = 1.0
            if scope in {"deps", "deps-dev", "build"}:
                feat[15] = 1.0
            if scope in {"docs", "website"}:
                feat[16] = 1.0
            feat[18] = has_pub_api_removal(row.get("partial_diff"))
        return feat

    def extract_comp_features(self, row: dict[str, Any]) -> np.ndarray:
        n_c = len(self.labels)
        cf = np.zeros((n_c, self.COMP_FEAT_DIM), dtype=np.float32)
        title = (row.get("title") or "").strip()
        body = clean_body_for_model(row.get("body"), limit=1500)

        m = CC_RE.match(title)
        scope = (m.group(2) or "").lower() if m else ""

        # Path signals using upgraded v2 time-aware path mapper
        if row["kind"] == "pr":
            hi_lines = np.zeros(n_c, dtype=np.float32)
            med_hits = np.zeros(n_c, dtype=np.float32)
            total_lines = 0.0
            for f in (row.get("files") or []):
                p = f.get("path", "")
                comps, tier = map_path_v2(p, self.catalog_set)
                if tier == "gen":
                    continue
                chg = float(max(int(f.get("additions") or 0) + int(f.get("deletions") or 0), 1))
                total_lines += chg
                for c in comps:
                    idx = self.label_to_idx[c]
                    if tier == "high":
                        cf[idx, 0] = 1.0
                        hi_lines[idx] += chg
                    elif tier == "medium":
                        med_hits[idx] = 1.0
            for i in range(n_c):
                if cf[i, 0] == 0 and med_hits[i] > 0:
                    cf[i, 1] = 1.0
                if total_lines > 0 and hi_lines[i] > 0:
                    cf[i, 2] = min(hi_lines[i] / total_lines, 1.0)

        # Text alias + local baseline vs error cue features
        full_txt = f"{title}\n{body}"
        for i, pat in enumerate(self.alias_patterns):
            t_hits = list(pat.finditer(title))
            b_hits = list(pat.finditer(body))
            if t_hits:
                cf[i, 3] = 1.0
            if b_hits:
                cf[i, 4] = 1.0
            if scope and pat.search(scope):
                cf[i, 5] = 1.0
            total_m = len(t_hits) + len(b_hits)
            if total_m > 0:
                cf[i, 6] = min(math.log1p(total_m) / 3.0, 1.0)
                # Inspect +-55 char windows around mentions for baseline/incidental vs error/target cues
                inc_hit = 0.0
                tgt_hit = 0.0
                for mt in (t_hits[:2] + b_hits[:3]):
                    src_s = title if mt in t_hits else body
                    w = src_s[max(0, mt.start() - 55): min(len(src_s), mt.end() + 55)]
                    if INCIDENTAL_CTX_RE.search(w):
                        inc_hit = 1.0
                    if TARGET_CTX_RE.search(w):
                        tgt_hit = 1.0
                cf[i, 7] = inc_hit
                cf[i, 8] = tgt_hit
        return cf

    def extract_local_span_indices(
        self,
        text: str,
        offsets: list[tuple[int, int]],
        max_k: int = LOCAL_WINDOW_K,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        P1-1: Map each component's text mentions to up to K=6 local token indices around the mention span!
        Works identically with both HuggingFace AutoTokenizer (return_offsets_mapping=True) and Rust `tokenizers`.
        Returns:
          comp_tok_idx  : int64   [C, K] (clamped to valid seq length)
          comp_tok_mask : float32 [C, K] (1.0 for active local tokens, 0.0 if component unmentioned)
        """
        n_c = len(self.labels)
        seq_len = len(offsets)
        tok_idx = np.zeros((n_c, max_k), dtype=np.int64)
        tok_mask = np.zeros((n_c, max_k), dtype=np.float32)
        if seq_len <= 2:
            return tok_idx, tok_mask

        # Precompute character start array for fast binary-like scan
        starts = np.array([o[0] for o in offsets], dtype=np.int32)
        ends = np.array([o[1] for o in offsets], dtype=np.int32)
        valid_tok = ends > starts  # excludes special tokens [CLS]/[SEP] with (0, 0)

        for i, pat in enumerate(self.alias_patterns):
            m = pat.search(text)
            if not m:
                continue
            c_start, c_end = m.start(), m.end()
            # Find first overlapping token
            hits = np.nonzero(valid_tok & (ends > c_start) & (starts < c_end))[0]
            if len(hits) == 0:
                continue
            center = int(hits[0])
            # Take a local window [center-2, center-1, center, center+1, center+2, center+3]
            win = [t for t in range(max(1, center - 2), min(seq_len - 1, center + 4))][:max_k]
            for j, t in enumerate(win):
                tok_idx[i, j] = t
                tok_mask[i, j] = 1.0
        return tok_idx, tok_mask


class TrainableLowRankEmbedding(nn.Module):
    def __init__(self, weight_fp32: torch.Tensor, rank: int = 208):
        super().__init__()
        vocab_size, dim = weight_fp32.shape
        self.rank = rank
        self.left = nn.Embedding(vocab_size, rank)
        self.proj = nn.Linear(rank, dim, bias=False)
        with torch.no_grad():
            u, s, vh = torch.linalg.svd(weight_fp32.float(), full_matrices=False)
            sqrt_s = torch.sqrt(s[:rank])
            self.left.weight.copy_(u[:, :rank] * sqrt_s.unsqueeze(0))
            self.proj.weight.copy_((sqrt_s.unsqueeze(1) * vh[:rank, :]).t())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.proj(self.left(input_ids))


class CodeImpactPredictor(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.net(z)


class OpenDalMicroDeciderV2(nn.Module):
    """
    v2 Unified <=16 MB decision model with Per-Component Local Token Context Matching:
      - Encodes item ONCE -> token hidden states H [B, L, D] + mean-pooled z_text [B, D]
      - JEPA residual predictor maps z_text -> z_impact [B, D]
      - Gathers K=6 local token states around each component's mention -> z_local [B, C, D]
      - Projects z_local into compact 8-d role embedding + local-to-catalog cosine sim
      - Scores ALL C catalog components in one pass with zero Top-K truncation!
    """

    def __init__(
        self,
        rank: int = 208,
        item_feat_dim: int = CatalogFeatureExtractorV2.ITEM_FEAT_DIM,
        comp_feat_dim: int = CatalogFeatureExtractorV2.COMP_FEAT_DIM,
        attn_impl: str = "sdpa",
        model_id: str | None = None,
    ):
        super().__init__()
        local_only = os.environ.get("HF_LOCAL_ONLY", "0") == "1"
        mid = model_id or MODEL_ID
        base = AutoModel.from_pretrained(mid, attn_implementation=attn_impl, local_files_only=local_only)
        emb_w = base.embeddings.tok_embeddings.weight.detach().clone()
        base.embeddings.tok_embeddings = TrainableLowRankEmbedding(emb_w, rank=rank)
        self.encoder = base
        self.dim = base.config.hidden_size
        self.predictor = CodeImpactPredictor(self.dim)

        self.impact_proj = nn.Linear(self.dim, self.dim)
        self.cat_proj = nn.Linear(self.dim, self.dim)
        self.local_proj = nn.Linear(self.dim, self.dim)
        self.local_role_head = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, 32),
            nn.GELU(),
            nn.Linear(32, 8),
        )
        nn.init.eye_(self.impact_proj.weight)
        nn.init.zeros_(self.impact_proj.bias)
        nn.init.eye_(self.cat_proj.weight)
        nn.init.zeros_(self.cat_proj.bias)
        nn.init.eye_(self.local_proj.weight)
        nn.init.zeros_(self.local_proj.bias)

        # Per-component scorer inputs:
        # 6 sims/crosses (sim_impact, sim_raw, sim_local, sim_impact*path_hi, sim_local*title, sim_local*body)
        # + 8 local_role_emb + 1 has_local_mask + 9 comp_feats = 24 dims
        comp_in_dim = 6 + 8 + 1 + comp_feat_dim
        self.comp_scorer = nn.Sequential(
            nn.LayerNorm(comp_in_dim),
            nn.Linear(comp_in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.comp_sim_scale = nn.Parameter(torch.tensor(4.0))

        in_dim = self.dim * 2 + item_feat_dim
        self.pr_cat_head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, len(PR_CATS)),
        )
        self.pr_struct_skip = nn.Linear(item_feat_dim, len(PR_CATS))
        self.issue_cat_head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, len(ISSUE_CATS)),
        )
        self.breaking_head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
        self.breaking_struct_skip = nn.Linear(item_feat_dim, 1)

    def encode_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # [B, L, D]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        z_text = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-4)
        return hidden, z_text

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        _, z_text = self.encode_tokens(input_ids, attention_mask)
        return z_text

    def encode_catalog(self, cat_ids: torch.Tensor, cat_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_cat = self.encode(cat_ids, cat_mask)
        z_cat_raw = F.normalize(z_cat.float(), dim=-1)
        z_cat_proj = F.normalize(self.cat_proj(z_cat).float(), dim=-1)
        return z_cat_raw, z_cat_proj

    def gather_local_context(
        self,
        hidden: torch.Tensor,
        comp_tok_idx: torch.Tensor,
        comp_tok_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure ONNX-friendly batched gather: hidden [B, L, D], comp_tok_idx [B, C, K] -> z_local [B, C, D]."""
        bsz, seq_len, dim = hidden.shape
        n_c, k = comp_tok_idx.shape[1], comp_tok_idx.shape[2]
        flat_idx = comp_tok_idx.clamp(min=0, max=seq_len - 1).reshape(bsz, n_c * k).unsqueeze(-1).expand(-1, -1, dim)
        gathered = torch.gather(hidden, dim=1, index=flat_idx).reshape(bsz, n_c, k, dim)
        w = comp_tok_mask.to(hidden.dtype).unsqueeze(-1)  # [B, C, K, 1]
        denom = w.sum(dim=2).clamp(min=1e-4)              # [B, C, 1]
        z_local = (gathered * w).sum(dim=2) / denom       # [B, C, D]
        has_local = (comp_tok_mask.sum(dim=2, keepdim=True) > 0).to(hidden.dtype)  # [B, C, 1]
        return z_local * has_local, has_local

    def forward_from_hidden(
        self,
        hidden: torch.Tensor,
        z_text: torch.Tensor,
        item_feats: torch.Tensor,
        comp_feats: torch.Tensor,
        comp_tok_idx: torch.Tensor,
        comp_tok_mask: torch.Tensor,
        z_cat_raw: torch.Tensor,
        z_cat_proj: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z_impact = self.predictor(z_text)
        q_impact = F.normalize(self.impact_proj(z_impact).float(), dim=-1)  # [B, D]
        q_raw = F.normalize(z_text.float(), dim=-1)                         # [B, D]

        sim_impact = torch.matmul(q_impact, z_cat_proj.float().t())         # [B, C]
        sim_raw = torch.matmul(q_raw, z_cat_raw.float().t())                # [B, C]

        z_local, has_local = self.gather_local_context(hidden, comp_tok_idx, comp_tok_mask)
        q_local = F.normalize(self.local_proj(z_local).float(), dim=-1)     # [B, C, D]
        # Per-component dot product with its own catalog vector [C, D]
        sim_local = (q_local * z_cat_proj.float().unsqueeze(0)).sum(dim=-1) * has_local.squeeze(-1).float()
        local_role = self.local_role_head(z_local).float() * has_local.float()  # [B, C, 8]

        cf = comp_feats.float()
        comp_in = torch.cat([
            sim_impact.unsqueeze(-1),
            sim_raw.unsqueeze(-1),
            sim_local.unsqueeze(-1),
            (sim_impact * cf[:, :, 0]).unsqueeze(-1),
            (sim_local * cf[:, :, 3]).unsqueeze(-1),
            (sim_local * cf[:, :, 4]).unsqueeze(-1),
            local_role,
            has_local.float(),
            cf,
        ], dim=-1)  # [B, C, 24]
        comp_logits = self.comp_scorer(comp_in).squeeze(-1) + self.comp_sim_scale.float() * sim_impact

        joint = torch.cat([z_text.float(), z_impact.float(), item_feats.float()], dim=-1)
        pr_cat_logits = self.pr_cat_head(joint) + self.pr_struct_skip(item_feats.float())
        issue_cat_logits = self.issue_cat_head(joint)
        breaking_logits = (self.breaking_head(joint) + self.breaking_struct_skip(item_feats.float())).squeeze(-1)

        return {
            "pr_cat_logits": pr_cat_logits,
            "issue_cat_logits": issue_cat_logits,
            "comp_logits": comp_logits,
            "breaking_logits": breaking_logits,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        item_feats: torch.Tensor,
        comp_feats: torch.Tensor,
        comp_tok_idx: torch.Tensor,
        comp_tok_mask: torch.Tensor,
        z_cat_raw: torch.Tensor,
        z_cat_proj: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        hidden, z_text = self.encode_tokens(input_ids, attention_mask)
        return self.forward_from_hidden(
            hidden, z_text, item_feats, comp_feats, comp_tok_idx, comp_tok_mask, z_cat_raw, z_cat_proj
        )
