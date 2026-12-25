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
"""Zero-PyTorch single-core CPU inference runtime for ettin-opendal-zebro.

Supports both released 7-bit safe INT8 ONNX models (reduce_range=True):
  - ettin-32m-opendal-zebro-int8.onnx (25.88 MB)
  - ettin-17m-opendal-zebro-int8.onnx (14.69 MB)

Capabilities:
  - Per-Component Local Token Context Matching (single encoder pass, ONNX Gather)
  - Auditable High-Confidence PR Rule Fusion (reports category_source alongside confidence)
  - Dual Breaking-Change outputs: breaking_change_auto (fail-closed >=90% P) vs
    breaking_change_review_hint (max-F1 review prompt)
  - Explicit unclassified vs low_confidence_abstain separation
  - Zero torch, zero transformers (requires only onnxruntime, tokenizers, numpy)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

PR_CATS = ["feat", "fix", "refactor", "docs", "ci", "build", "chore"]
ISSUE_CATS = ["bug", "enhancement", "documentation", "research", "release", "unclassified"]
PR_CAT_TO_IDX = {c: i for i, c in enumerate(PR_CATS)}
LOCAL_WINDOW_K = 6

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
    "hf": "huggingface", "mini-moka": "mini_moka", "vercel-artifacts": "vercel_artifacts",
    "vercel-blob": "vercel_blob", "cloudflare-kv": "cloudflare_kv", "aliyun-drive": "aliyun_drive",
    "baidu-netdisk": "baidu_netdisk", "yandex-disk": "yandex_disk", "lakefs-s3": "lakefs_s3",
    "hdfs-native": "hdfs_native", "gcs-grpc": "gcs_grpc", "nebula-graph": "nebula_graph",
    "s3-express": "s3_express", "s3-tables": "s3_tables", "fs-native": "fs_native",
}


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
    p = path.strip()
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def is_strict_ci_file(path: str) -> bool:
    p = norm_rel_path(path)
    return p.startswith((".github/workflows/", ".github/services/", ".github/actions/", ".github/scripts/", "fixtures/")) or p in {
        ".github/dependabot.yml", ".github/dependabot.yaml", "justfile", "Makefile"
    }


def is_docs_file(path: str) -> bool:
    p = norm_rel_path(path)
    return p.endswith((".md", ".mdx", ".rst", ".txt")) or p.startswith(("website/", "docs/", "core/src/docs/", "rust/core/src/docs/"))


def clean_body(text: str | None, limit: int = 1500) -> str:
    if not text:
        return ""
    s = COMMENT_RE.sub(" ", text)
    s = CODE_FENCE_RE.sub(lambda m: m.group(0) if len(m.group(0)) <= 320 else m.group(0)[:220] + "\n... [trimmed] ...\n```", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()[:limit]


def has_substantive_breaking_section(body: str | None) -> float:
    if not body:
        return 0.0
    m = BC_HEADER_RE.search(COMMENT_RE.sub(" ", body))
    if not m:
        return 0.0
    c = m.group(1).strip()
    return 0.0 if (not c or BC_EMPTY_RE.match(c)) else 1.0


def has_pub_api_removal(partial_diff: list[dict[str, Any]] | None) -> float:
    if not partial_diff:
        return 0.0
    rem, add = set(), set()
    for d in partial_diff:
        p = d.get("path") or ""
        if is_generated_file(p) or "test" in p.lower():
            continue
        patch = d.get("patch") or ""
        rem.update(PUB_REMOVE_RE.findall(patch))
        add.update(PUB_ADD_RE.findall(patch))
    return 1.0 if (rem - add) else 0.0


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
        if len(parts) >= 2 and f"bindings/{parts[1]}" in catalog_set:
            tier = "medium" if (len(parts) == 3 and parts[2] in {"Cargo.toml", "package.json", "pyproject.toml", "pom.xml"}) else "high"
            return [f"bindings/{parts[1]}"], tier
    if p.startswith("integrations/"):
        parts = p.split("/")
        if len(parts) >= 2 and f"integrations/{parts[1]}" in catalog_set:
            tier = "medium" if (len(parts) == 3 and parts[2] == "Cargo.toml") else "high"
            return [f"integrations/{parts[1]}"], tier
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
                cand = f"services/{SERVICE_PATH_ALIASES.get(raw, raw.replace('-', '_'))}"
                if cand in catalog_set:
                    return [cand], tier
    if p.startswith(".github/workflows/ci_bindings_"):
        cand = f"bindings/{Path(p).stem.removeprefix('ci_bindings_')}"
        if cand in catalog_set:
            return [cand], "medium"
    if p.startswith(".github/workflows/ci_service_"):
        raw = Path(p).stem.removeprefix("ci_service_")
        cand = f"services/{SERVICE_PATH_ALIASES.get(raw, raw.replace('-', '_'))}"
        if cand in catalog_set:
            return [cand], "medium"
    if p.startswith((
        "rust/core/", "rust/layers/", "rust/edge/", "rust/tests/", "rust/benches/", "rust/fuzz/",
        "core/core/", "core/layers/", "core/edge/", "core/tests/", "core/benches/", "core/fuzz/",
        "core/src/", "src/raw/", "src/types/", "src/layers/", "src/ops/", "src/error",
    )) or p in {"core/src/lib.rs", "src/lib.rs"}:
        return (["core"] if "core" in catalog_set else []), "high"
    if p.startswith(("rust/", "core/")):
        return (["core"] if "core" in catalog_set else []), "medium"
    return [], "none"


def apply_high_conf_pr_rule(row: dict[str, Any]) -> tuple[str | None, str]:
    if row.get("kind") != "pr":
        return None, "neural"
    title = (row.get("title") or "").strip()
    m = CC_RE.match(title)
    pref = m.group(1).lower() if m else ""
    scope = (m.group(2) or "").lower() if m else ""
    files_raw = [f.get("path", "") for f in (row.get("files") or [])]
    src_files = [p for p in files_raw if not is_generated_file(p)]
    if DEPS_RE.search(title) and (
        scope in {"deps", "deps-dev", "build"}
        or (files_raw and all(is_lock_or_manifest(p) or p.endswith(".csv") for p in files_raw))
    ):
        return "build", "rule_deps_build"
    if src_files and all(is_strict_ci_file(p) for p in src_files) and pref not in {"docs", "build"} and not DEPS_RE.search(title):
        return "ci", "rule_only_ci_files"
    if src_files and all(p.endswith((".md", ".mdx", ".rst", ".txt")) for p in src_files) and pref in {"", "docs", "chore", "fix", "feat", "refactor"} and not DEPS_RE.search(title):
        return "docs", "rule_only_markdown_docs"
    if pref == "perf":
        return "refactor", "rule_perf_refactor"
    return None, "neural"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class OpenDalOnnxLabeler:
    def __init__(
        self,
        onnx_path: Path | str,
        tokenizer_path: Path | str,
        catalog_path: Path | str,
        calibration: dict[str, float],
        catalog_npz: Path | str | None = None,
        expected_sha256: str | None = None,
        threads: int = 1,
        max_components: int | None = None,
    ):
        onnx_path = Path(onnx_path)
        tokenizer_path = Path(tokenizer_path)
        catalog_path = Path(catalog_path)
        catalog_npz_path = Path(catalog_npz) if catalog_npz is not None else None

        if expected_sha256:
            actual = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
            if actual != expected_sha256:
                raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual}")

        self.calibration = calibration
        self.max_components = max_components
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.tok.enable_truncation(max_length=384)
        self.tok.no_padding()

        entries = json.loads(catalog_path.read_text(encoding="utf-8"))["components"]
        self.labels = [e["label"] for e in entries]
        self.label_to_idx = {l: i for i, l in enumerate(self.labels)}
        self.catalog_set = set(self.labels)
        self.alias_patterns = self._compile_aliases(entries)

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

        if catalog_npz_path is not None and catalog_npz_path.exists():
            npz = np.load(catalog_npz_path)
            self.z_cat_raw = npz["z_cat_raw"].astype(np.float32)
            self.z_cat_proj = npz["z_cat_proj"].astype(np.float32)
        else:
            raise FileNotFoundError(
                "Precomputed catalog_npz required for fast startup; build it via runtime/build_catalog.py"
            )

    def _compile_aliases(self, entries: list[dict[str, Any]]) -> list[re.Pattern[str]]:
        extra = {
            "bindings/cpp": {"c++", "cpp"}, "bindings/dotnet": {".net", "csharp", "c#", "dotnet"},
            "bindings/nodejs": {"node", "node.js", "nodejs", "typescript", "napi"},
            "bindings/python": {"python", "pyo3", "pypi"}, "bindings/java": {"java", "jvm", "jni", "maven"},
            "bindings/go": {"golang", "bindings/go"}, "bindings/c": {"bindings/c", "libopendal_c", "opendal.h"},
            "bindings/d": {"bindings/d", "dlang"}, "services/fs": {"services/fs", "filesystem", "local fs"},
            "services/http": {"services/http", "http backend", "http service"},
            "services/memory": {"services/memory", "in-memory", "memory service"},
            "services/azblob": {"azblob", "azure blob", "azurite"}, "services/azdls": {"azdls", "azure data lake", "adls"},
            "services/gcs": {"gcs", "google cloud storage"}, "services/oss": {"services/oss", "aliyun oss", "alibaba oss", "oss"},
            "services/s3": {"s3", "aws s3", "minio", "r2"},
        }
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
        pats = []
        for e in entries:
            lbl = e["label"]
            als = {a.lower() for a in e.get("aliases", [])} | {lbl.lower()} | extra.get(lbl, set())
            filtered = [a for a in als if len(a) >= 2 or "/" in a]
            parts = [re.escape(a) for a in sorted(filtered, key=len, reverse=True)]
            parts.extend(safe_phrase_extra.get(lbl, []))
            tail_guard = r"(?![a-z0-9_+#])" if lbl == "bindings/c" else r"(?![a-z0-9_])"
            pats.append(re.compile(rf"(?<![a-z0-9_])(?:{'|'.join(parts)}){tail_guard}", re.IGNORECASE))
        return pats

    def _build_inputs(self, item: dict[str, Any]) -> tuple[dict[str, np.ndarray], str]:
        kind = item["kind"]
        title = (item.get("title") or "").strip()
        body = clean_body(item.get("body"), limit=1500)
        if kind == "pr":
            files = item.get("files") or []
            src = [f["path"] for f in files if not is_generated_file(f.get("path", ""))]
            gen = [f["path"] for f in files if is_generated_file(f.get("path", ""))]
            file_line = "Files: " + ", ".join(src[:22]) if src else "Files: (none)"
            if gen:
                file_line += f" | Generated: {', '.join(gen[:6])}"
            diff_snip = ""
            if item.get("diff_summary"):
                diff_snip = f"\nDiff: {str(item['diff_summary'])[:500]}"
            else:
                diff_chunks = []
                for d in (item.get("partial_diff") or []):
                    p = d.get("path") or ""
                    if is_generated_file(p):
                        continue
                    patch = (d.get("patch") or "")[:300]
                    if patch:
                        diff_chunks.append(f"{p}: {patch}")
                    if sum(len(x) for x in diff_chunks) >= 600:
                        break
                if diff_chunks:
                    diff_snip = "\nDiff: " + "\n".join(diff_chunks)[:650]
            text = f"[PR] {title}\n{file_line}\n{body}{diff_snip}"
        else:
            text = f"[ISSUE] {title}\n{body}"

        enc = self.tok.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.ones_like(ids, dtype=np.int64)
        offsets = enc.offsets

        feat = np.zeros(20, dtype=np.float32)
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
        feat[11] = has_substantive_breaking_section(item.get("body"))
        if kind == "pr":
            feat[19] = 1.0
            files_all = [f.get("path", "") for f in (item.get("files") or [])]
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
            feat[18] = has_pub_api_removal(item.get("partial_diff"))

        n_c = len(self.labels)
        cf = np.zeros((n_c, 9), dtype=np.float32)
        if kind == "pr":
            hi_lines = np.zeros(n_c, dtype=np.float32)
            med_hits = np.zeros(n_c, dtype=np.float32)
            tot_lines = 0.0
            for f in (item.get("files") or []):
                comps, tier = map_path_v2(f.get("path", ""), self.catalog_set)
                if tier == "gen":
                    continue
                chg = float(max(int(f.get("additions") or 0) + int(f.get("deletions") or 0), 1))
                tot_lines += chg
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
                if tot_lines > 0 and hi_lines[i] > 0:
                    cf[i, 2] = min(hi_lines[i] / tot_lines, 1.0)

        starts = np.array([o[0] for o in offsets], dtype=np.int32)
        ends = np.array([o[1] for o in offsets], dtype=np.int32)
        valid_tok = ends > starts
        seq_len = len(offsets)
        tok_idx = np.zeros((n_c, LOCAL_WINDOW_K), dtype=np.int64)
        tok_mask = np.zeros((n_c, LOCAL_WINDOW_K), dtype=np.float32)

        for i, pat in enumerate(self.alias_patterns):
            t_hits = list(pat.finditer(title))
            b_hits = list(pat.finditer(body))
            if t_hits:
                cf[i, 3] = 1.0
            if b_hits:
                cf[i, 4] = 1.0
            if scope and pat.search(scope):
                cf[i, 5] = 1.0
            tot_m = len(t_hits) + len(b_hits)
            if tot_m > 0:
                cf[i, 6] = min(math.log1p(tot_m) / 3.0, 1.0)
                for mt in (t_hits[:2] + b_hits[:3]):
                    src_s = title if mt in t_hits else body
                    w = src_s[max(0, mt.start() - 55): min(len(src_s), mt.end() + 55)]
                    if INCIDENTAL_CTX_RE.search(w):
                        cf[i, 7] = 1.0
                    if TARGET_CTX_RE.search(w):
                        cf[i, 8] = 1.0
            m_txt = pat.search(text)
            if m_txt and seq_len > 2:
                hits = np.nonzero(valid_tok & (ends > m_txt.start()) & (starts < m_txt.end()))[0]
                if len(hits) > 0:
                    center = int(hits[0])
                    win = [t for t in range(max(1, center - 2), min(seq_len - 1, center + 4))][:LOCAL_WINDOW_K]
                    for j, t in enumerate(win):
                        tok_idx[i, j] = t
                        tok_mask[i, j] = 1.0

        return {
            "input_ids": ids,
            "attention_mask": mask,
            "item_feats": feat[None, :],
            "comp_feats": cf[None, :, :],
            "comp_tok_idx": tok_idx[None, :, :],
            "comp_tok_mask": tok_mask[None, :, :],
            "z_cat_raw": self.z_cat_raw,
            "z_cat_proj": self.z_cat_proj,
        }, text

    def predict(self, item: dict[str, Any], return_scores: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        feed, _ = self._build_inputs(item)
        outs = self.sess.run(None, feed)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        kind = item["kind"]
        comp_probs = sigmoid(outs[2][0])
        th_c = self.calibration["th_comp_pr"] if kind == "pr" else self.calibration["th_comp_iss"]
        scored_comps = [(self.labels[i], float(p)) for i, p in enumerate(comp_probs) if p >= th_c]
        if self.max_components is not None and len(scored_comps) > self.max_components:
            scored_comps = sorted(scored_comps, key=lambda kv: (-kv[1], kv[0]))[: self.max_components]
        comps = [lbl for lbl, _ in scored_comps]

        if kind == "pr":
            rcat, rsrc = apply_high_conf_pr_rule(item)
            probs = softmax(outs[0][0], self.calibration["T_pr"])
            if rcat is not None:
                cat, conf, abstain = rcat, 0.99, False
            else:
                idx = int(probs.argmax())
                cat, conf = PR_CATS[idx], float(probs[idx])
                abstain = conf < self.calibration["pr_abstain_th_95p"]
            bc_prob = float(sigmoid(np.array([outs[3][0]]))[0])
            res: dict[str, Any] = {
                "kind": "pr",
                "category": cat,
                "category_source": rsrc,
                "category_confidence": round(conf, 4),
                "low_confidence_abstain": bool(abstain),
                "components": comps,
                "breaking_change_auto": bool(bc_prob >= self.calibration["th_bc_auto"]),
                "breaking_change_review_hint": bool(bc_prob >= self.calibration["th_bc_review"]),
                "breaking_change_prob": round(bc_prob, 4),
                "latency_ms": dt_ms,
            }
        else:
            probs = softmax(outs[1][0], self.calibration["T_iss"])
            idx = int(probs.argmax())
            cat, conf = ISSUE_CATS[idx], float(probs[idx])
            abstain = conf < self.calibration["iss_abstain_th_95p"]
            res = {
                "kind": "issue",
                "category": None if cat == "unclassified" else cat,
                "predicted_class": cat,
                "category_confidence": round(conf, 4),
                "low_confidence_abstain": bool(abstain),
                "components": comps,
                "breaking_change_auto": None,
                "breaking_change_review_hint": None,
                "breaking_change_prob": None,
                "latency_ms": dt_ms,
            }
        if return_scores:
            res["component_scores"] = {self.labels[i]: round(float(comp_probs[i]), 6) for i in range(len(self.labels))}
        return res


# Backward-compatible alias
OpenDalV2OnnxLabeler = OpenDalOnnxLabeler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-PyTorch ONNX labeling on JSONL from stdin or file.")
    parser.add_argument("--weights-dir", type=Path, required=True, help="Directory containing v0.1.0 release assets")
    parser.add_argument(
        "--tier",
        choices=["32m", "17m"],
        default="32m",
        help="Model size: 32m (ettin-32m-opendal-zebro, 25.88 MB) or 17m (ettin-17m-opendal-zebro, 14.69 MB)",
    )
    parser.add_argument("--input", type=Path, default=None, help="Input JSONL file (defaults to stdin)")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-components", type=int, default=6, help="Production guard cap (0 disables)")
    parser.add_argument("--return-scores", action="store_true")
    args = parser.parse_args()

    model_key = f"ettin-{args.tier}-opendal-zebro"
    cal_all = json.loads((args.weights_dir / "calibration.json").read_text(encoding="utf-8"))
    cal = cal_all[model_key]["calibration"]
    labeler = OpenDalOnnxLabeler(
        onnx_path=args.weights_dir / f"{model_key}-int8.onnx",
        tokenizer_path=args.weights_dir / "tokenizer.json",
        catalog_path=args.weights_dir / "catalog_descriptions.json",
        calibration=cal,
        catalog_npz=args.weights_dir / f"{model_key}-int8.catalog.npz",
        threads=args.threads,
        max_components=(args.max_components if args.max_components > 0 else None),
    )

    stream = args.input.open("r", encoding="utf-8") if args.input else sys.stdin
    try:
        for ln in stream:
            ln = ln.strip()
            if not ln:
                continue
            item = json.loads(ln)
            out = labeler.predict(item, return_scores=args.return_scores)
            print(json.dumps(out, ensure_ascii=False))
    finally:
        if args.input:
            stream.close()


if __name__ == "__main__":
    main()
