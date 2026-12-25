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
v3 Data Pool Builder:
Combines clean v2 synthetic+CF pool (2,203 items) with 800 targeted v3 precision-guard counterfactuals
(strictly ZERO leakage of ALL 8 cold-start holdout services: test cold4 + dev prereg cold4):
  - 400 bindings/* sibling-exclusion Issues (e.g. "expose <Option> in C and Go" -> ONLY named bindings positive,
    all other sibling bindings/* + integrations/object_store explicit hard negatives!)
  - 200 services/* sibling-exclusion & incidental-mention Issues
  - 200 selective bulk-PR precision guards ("refactor(services): ..." touching 4-10 specific services in files ->
    ONLY touched services positive, untouched services/* explicit hard negatives!)
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import os
ART_DIR = Path(os.environ.get("OPENDAL_WORK_DIR", ".")) / "artifacts"

BINDING_DISPLAY = {
    "bindings/c": "C",
    "bindings/cpp": "C++",
    "bindings/d": "D",
    "bindings/dart": "Dart",
    "bindings/dotnet": ".NET",
    "bindings/go": "Go",
    "bindings/haskell": "Haskell",
    "bindings/java": "Java",
    "bindings/lua": "Lua",
    "bindings/nodejs": "Node.js",
    "bindings/ocaml": "OCaml",
    "bindings/php": "PHP",
    "bindings/python": "Python",
    "bindings/ruby": "Ruby",
    "bindings/swift": "Swift",
    "bindings/zig": "Zig",
}

BINDING_OPTIONS = [
    "CopyOptions.if_not_changed",
    "CopyOptions.destination_content_type",
    "CopyOptions.user_metadata",
    "WriteOptions.if_not_exists",
    "WriteOptions.cache_control",
    "ReadOptions.version",
    "ReadOptions.if_match",
    "StatOptions.if_unmodified_since",
    "DeleteOptions.recursive",
    "DeleterOptions.concurrent",
    "RenameOptions.if_not_exists",
    "ListOptions.versions",
    "PresignOptions.expire",
]

BULK_PR_TITLES = [
    "refactor(services): return factory results directly",
    "refactor(services): unify error context mapping across backends",
    "feat(services): implement storage capability hints for selected backends",
    "chore(services): align config builder defaults across backends",
    "fix(services): propagate retryable flag in stat and read",
    "refactor(services): migrate HTTP request builder to shared helper",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", type=Path, default=ART_DIR, help="Artifacts directory from freeze_splits.py")
    parser.add_argument("--base-pool", type=Path, default=None, help="Optional base counterfactual JSONL to extend")
    parser.add_argument("--v4", action="store_true", help="Build v4 pool (v3 + 540 targeted v4 counterfactuals)")
    args = parser.parse_args()
    art_dir = args.artifacts_dir

    rng = random.Random(2026122403)
    catalog = json.loads((art_dir / "catalog_descriptions.json").read_text(encoding="utf-8"))["components"]
    manifest_v1 = json.loads((art_dir / "splits_manifest.json").read_text(encoding="utf-8"))
    manifest_v2 = json.loads((art_dir / "v2_manifest.json").read_text(encoding="utf-8"))

    forbidden = (
        set(manifest_v1["cold_start"]["test_unseen_in_kept_train_and_val"])
        | set(manifest_v2["preregistered_dev_cold_holdout"])
    )
    allowed_services = sorted(c["label"] for c in catalog if c["label"].startswith("services/") and c["label"] not in forbidden)
    allowed_bindings = sorted(c["label"] for c in catalog if c["label"].startswith("bindings/") and c["label"] not in forbidden)
    all_bindings_plus_obj = allowed_bindings + ["integrations/object_store"]

    base_items: list[dict[str, Any]] = []
    base_p = args.base_pool or (art_dir / "v2_synthetic_and_cf_pool.jsonl")
    if base_p.exists():
        for ln in base_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                base_items.append(json.loads(ln))

    v3_new: list[dict[str, Any]] = []
    seq = 0

    # 1. 400 bindings/* sibling-exclusion Issues (fixes Track B "in C and Go" spray!)
    for i in range(400):
        seq += 1
        k = rng.choices([1, 2, 3], weights=[0.35, 0.55, 0.10])[0]
        # Give extra weight to C + Go and popular binding pairs
        if i < 100 and k == 2:
            chosen = ["bindings/c", "bindings/go"]
        else:
            chosen = sorted(rng.sample(allowed_bindings, k))
        names = [BINDING_DISPLAY.get(b, b.split("/", 1)[1]) for b in chosen]
        names_str = " and ".join(names) if len(names) <= 2 else (", ".join(names[:-1]) + f", and {names[-1]}")
        opt = rng.choice(BINDING_OPTIONS)
        is_bug = (i % 4 == 0)
        cat = "bug" if is_bug else "enhancement"
        if is_bug:
            title = f"bug({','.join(chosen)}): {opt} ignored in {names_str} bindings"
            body = (
                f"When passing `{opt}` through the {names_str} binding(s), the option is silently dropped "
                f"before reaching the underlying operator call. Other language bindings are not part of this ticket."
            )
        else:
            style = i % 3
            if style == 0:
                title = f"new feature: expose {opt} in the generated {names_str} bindings"
            elif style == 1:
                title = f"feat: expose {opt} in {names_str}"
            else:
                title = f"Expose {opt} when creating an operator in {names_str} bindings"
            body = (
                f"Please expose `{opt}` in the {names_str} binding API and add corresponding tests under "
                + ", ".join(f"`{b}/`" for b in chosen)
                + ". Scope is strictly limited to " + names_str + "."
            )
        sib_negs = [b for b in all_bindings_plus_obj if b not in chosen]
        v3_new.append({
            "id": f"v3cf:bind_excl:{seq}",
            "kind": "issue",
            "number": 900000 + seq,
            "era": "synthetic",
            "title": title,
            "body": body,
            "category": cat,
            "components": chosen,
            "incidental_mentions": sib_negs,
            "breaking_change": None,
            "source_tag": "v3_cf_binding_sibling_exclusion",
        })

    # 2. 200 services/* sibling-exclusion & incidental-mention Issues
    for i in range(200):
        seq += 1
        target_svc = rng.choice(allowed_services)
        others = [s for s in allowed_services if s != target_svc]
        baseline_svcs = rng.sample(others, 2)
        extra_sib_negs = rng.sample([s for s in others if s not in baseline_svcs], 10)
        t_name = target_svc.split("/", 1)[1]
        b0, b1 = baseline_svcs[0].split("/", 1)[1], baseline_svcs[1].split("/", 1)[1]
        is_bug = (i % 2 == 0)
        if is_bug:
            title = f"{target_svc}: fails on conditional write (works fine on {b0} and {b1})"
            body = (
                f"Reproduced only against `{t_name}` (`{target_svc}`). "
                f"The exact same code path passes on `{b0}` and `{b1}` without error. "
                f"No other service backend is affected."
            )
            cat = "bug"
        else:
            title = f"feat({target_svc}): support custom presign headers like {b0}"
            body = (
                f"`{b0}` and `{b1}` already support custom presign query headers. "
                f"Please add the same support to `{target_svc}`."
            )
            cat = "enhancement"
        v3_new.append({
            "id": f"v3cf:svc_excl:{seq}",
            "kind": "issue",
            "number": 900000 + seq,
            "era": "synthetic",
            "title": title,
            "body": body,
            "category": cat,
            "components": [target_svc],
            "incidental_mentions": sorted(set(baseline_svcs + extra_sib_negs)),
            "breaking_change": None,
            "source_tag": "v3_cf_service_sibling_exclusion",
        })

    # 3. 200 selective bulk-PR precision guards (fixes #9610 / #9701 multi-service FP spray!)
    for i in range(200):
        seq += 1
        k = rng.randint(3, 10)
        touched = sorted(rng.sample(allowed_services, k))
        untouched = sorted(rng.sample([s for s in allowed_services if s not in touched], 18))
        title = rng.choice(BULK_PR_TITLES)
        cat = "refactor" if title.startswith("refactor") else ("feat" if title.startswith("feat") else ("fix" if title.startswith("fix") else "chore"))
        files = []
        diffs = []
        for s in touched:
            sname = s.split("/", 1)[1]
            p = f"core/services/{sname}/src/backend.rs"
            files.append({"path": p, "status": "modified", "additions": rng.randint(8, 45), "deletions": rng.randint(4, 25)})
            if len(diffs) < 4:
                diffs.append({"path": p, "patch": f"@@ -10,4 +10,5 @@\n-    Ok(Self::new())\n+    Ok(Self::build_direct()?)"})
        # Also add a realistic non-affected lock/Cargo.toml touch on half of them
        if i % 2 == 0:
            files.append({"path": "core/Cargo.toml", "status": "modified", "additions": 1, "deletions": 1})
        body = (
            f"Updates ONLY the {k} backends listed in the changed files ("
            + ", ".join(s.split("/", 1)[1] for s in touched)
            + "). Remaining services will be migrated in follow-up PRs.\n\n# Breaking changes\n\nNone."
        )
        v3_new.append({
            "id": f"v3cf:bulk_pr:{seq}",
            "kind": "pr",
            "number": 900000 + seq,
            "era": "synthetic",
            "title": title,
            "body": body,
            "files": files,
            "partial_diff": diffs,
            "category": cat,
            "components": touched,
            "incidental_mentions": untouched,
            "breaking_change": False,
            "source_tag": "v3_cf_bulk_pr_precision",
        })

    # Verify ZERO leakage of forbidden cold-start services across ALL items!
    full_pool = base_items + v3_new

    if args.v4:
        rng4 = random.Random(2026122404)
        v4_new: list[dict[str, Any]] = []
        v4_seq = 0

        # 4a. 200 MATCHED-PAIR Prefix-vs-Intent PR counterfactuals (100 fix->feat + 100 genuine fix->fix)
        # Same binding, same filename pool, same option pool, overlapping diff sizes -> ZERO shortcut!
        bind_files = ["src/options.rs", "src/lib.rs", "src/operator.rs", "src/types.rs", "src/reader.rs"]
        api_verbs = ["expose", "add", "support", "accept", "enable", "surface", "implement"]
        api_opts = [
            "ReadOptions.version", "WriteOptions.if_not_exists", "CopyOptions.if_match",
            "ListOptions.recursive", "StatOptions.if_none_match", "RenameOptions.overwrite",
            "DeleterOptions.concurrent", "PresignOptions.headers", "Operator.batch_delete",
            "Metadata.checksum", "ReaderOptions.range", "ListerOptions.limit",
            "WriteOptions.content_disposition", "StatOptions.override_content_type",
        ]
        fix_templates = [
            ("fix({sc}): fix null pointer dereference when passing {opt}",
             "Guards against NULL pointer dereference in `{opt}` marshalling without introducing new API options."),
            ("fix({sc}): add missing bounds check when handling {opt}",
             "Adds missing validation check for `{opt}` to prevent out-of-bounds panic; no new API surface."),
            ("fix({sc}): support empty payload without crashing in {opt}",
             "Fixes crash when empty buffer is supplied alongside `{opt}`; restores documented behavior."),
            ("fix({sc}): enable proper error propagation for {opt} failures",
             "Fixes swallowed error return code when `{opt}` fails at runtime; existing API unchanged."),
            ("fix({sc}): expose underlying error message on {opt} timeout",
             "Fixes opaque error string bug during `{opt}` timeout so existing error handling reports root cause."),
            ("fix({sc}): fix memory leak when dropping handle with {opt}",
             "Frees leaked allocation on error path when `{opt}` is configured; bug fix only."),
            ("fix({sc}): fix race condition in concurrent {opt} calls",
             "Synchronizes shared handle state to eliminate data race during `{opt}`; no new capability."),
        ]
        feat_templates = [
            ("fix({sc}): {verb} {opt} in binding API",
             "Introduces new user-facing option `{opt}` to the {names} binding API so callers can configure it."),
            ("fix({sc}): {verb} {opt} through Operator",
             "Adds new public `{opt}` capability and binding wiring for {names} callers."),
            ("fix({sc}): {verb} optional {opt} parameter",
             "Exposes new `{opt}` setting in the {names} wrapper so users can pass it to storage calls."),
        ]
        for i in range(100):
            k = rng4.choices([1, 2], weights=[0.55, 0.45])[0]
            chosen = ["bindings/c", "bindings/go"] if (i < 30 and k == 2) else sorted(rng4.sample(allowed_bindings, k))
            scope_str = ",".join(chosen) if len(chosen) == 1 else f"bindings/{','.join(b.split('/')[1] for b in chosen)}"
            names = ", ".join(BINDING_DISPLAY.get(b, b) for b in chosen)
            fname = rng4.choice(bind_files)
            opt = rng4.choice(api_opts)
            adds = rng4.randint(12, 55)
            dels = rng4.randint(2, 18)
            sib_negs = [b for b in all_bindings_plus_obj if b not in chosen]

            # Matched feature PR (prefix says fix:, intent is feat)
            v4_seq += 1
            ft_t, ft_b = rng4.choice(feat_templates)
            verb = rng4.choice(api_verbs)
            v4_new.append({
                "id": f"v4cf:prefix_feat:{v4_seq}",
                "kind": "pr", "number": 950000 + v4_seq, "era": "synthetic",
                "title": ft_t.format(sc=scope_str, verb=verb, opt=opt),
                "body": ft_b.format(opt=opt, names=names) + "\n\n# Breaking changes\n\nNone.",
                "files": [{"path": f"{b}/{fname}", "status": "modified", "additions": adds, "deletions": dels} for b in chosen],
                "category": "feat", "components": chosen,
                "incidental_mentions": sib_negs, "breaking_change": False,
                "source_tag": "v4_cf_prefix_fix_to_feat",
            })

            # Matched genuine bugfix PR (same binding, same filename, same option, overlapping size!)
            v4_seq += 1
            fx_t, fx_b = rng4.choice(fix_templates)
            v4_new.append({
                "id": f"v4cf:prefix_truefix:{v4_seq}",
                "kind": "pr", "number": 950000 + v4_seq, "era": "synthetic",
                "title": fx_t.format(sc=scope_str, opt=opt),
                "body": fx_b.format(opt=opt) + "\n\n# Breaking changes\n\nNone.",
                "files": [{"path": f"{b}/{fname}", "status": "modified", "additions": max(6, adds - rng4.randint(0, 10)), "deletions": dels + rng4.randint(0, 6)} for b in chosen],
                "category": "fix", "components": chosen,
                "incidental_mentions": sib_negs, "breaking_change": False,
                "source_tag": "v4_cf_prefix_true_fix",
            })

        # 4b. 40 Diverse test-prefix PRs (20 test->ci + 20 test->fix, every single row distinct!)
        test_ci_topics = [
            "header parsing", "retry backoff", "range read", "conditional copy", "batch delete",
            "list pagination", "stat metadata", "presign url", "concurrent writer", "etag validation",
            "symlink resolution", "empty file read", "streaming upload", "error mapping", "timeout cancellation",
            "buffer pooling", "path normalization", "utf8 key encoding", "multipart abort", "metrics labels",
        ]
        test_fix_cases = [
            ("rust/core/src/raw/http_util/client.rs", "install default TLS crypto provider for integration harness", "Fixes missing TLS provider panic when running transport tests."),
            ("rust/core/src/raw/oio/read/buffer_reader.rs", "fix EOF boundary bug uncovered by buffer reader tests", "Fixes off-by-one EOF handling in core reader implementation."),
            ("rust/layers/retry/src/lib.rs", "fix retry interceptor dropping idempotent flag in test suite", "Fixes production retry layer bug caught during unit testing."),
            ("rust/layers/logging/src/lib.rs", "prevent panic on non-utf8 header in logging layer", "Fixes runtime panic in logging layer alongside regression test."),
            ("rust/core/src/types/operator/operator.rs", "fix double-close hang in operator writer shutdown", "Fixes deadlock in operator writer close path."),
            ("rust/core/src/raw/http_util/body.rs", "fix chunk length calculation in streaming request body", "Fixes corrupted content-length bug found by transport tests."),
            ("rust/core/src/raw/path.rs", "preserve trailing slash for directory keys in path helper", "Fixes directory path stripping bug in core raw path module."),
            ("rust/layers/timeout/src/lib.rs", "ensure timeout layer cancels stalled read futures", "Fixes leaked future on read timeout in timeout layer."),
            ("rust/layers/metrics/src/lib.rs", "fix duplicate metric label registration crash", "Fixes runtime panic when metrics layer initializes twice."),
            ("rust/core/src/types/error.rs", "preserve source error chain in Unexpected wrapper", "Fixes lost error context in core Error conversion."),
        ]
        for i in range(20):
            v4_seq += 1
            svc = rng4.choice(allowed_services)
            sname = svc.split("/", 1)[1]
            topic = test_ci_topics[i]
            v4_new.append({
                "id": f"v4cf:test_ci:{v4_seq}",
                "kind": "pr", "number": 950000 + v4_seq, "era": "synthetic",
                "title": f"test({svc}): add unit tests for {topic}",
                "body": f"Adds test-only unit coverage for `{topic}` without altering production code.",
                "files": [{"path": f"rust/services/{sname}/tests/{topic.replace(' ', '_')}.rs", "status": "added", "additions": rng4.randint(35, 110), "deletions": 0}],
                "category": "ci", "components": [svc],
                "incidental_mentions": rng4.sample([s for s in allowed_services if s != svc], 8),
                "breaking_change": False, "source_tag": "v4_cf_test_ci",
            })
        for i in range(20):
            v4_seq += 1
            if i < len(test_fix_cases):
                fpath, tdesc, bdesc = test_fix_cases[i]
                comps, inc_m = ["core"], rng4.sample(allowed_services, 6)
                scope = "core"
            else:
                svc = rng4.choice(allowed_services)
                sname = svc.split("/", 1)[1]
                topic = test_ci_topics[i - len(test_fix_cases)]
                fpath = f"rust/services/{sname}/src/backend.rs"
                tdesc = f"fix {topic} regression exposed by behavior tests"
                bdesc = f"Fixes production bug in `{svc}` backend `{topic}` discovered by CI behavior tests."
                comps, inc_m = [svc], rng4.sample([s for s in allowed_services if s != svc], 6) + ["core"]
                scope = svc
            v4_new.append({
                "id": f"v4cf:test_fix:{v4_seq}",
                "kind": "pr", "number": 950000 + v4_seq, "era": "synthetic",
                "title": f"test({scope}): {tdesc}",
                "body": bdesc + "\n\n# Breaking changes\n\nNone.",
                "files": [{"path": fpath, "status": "modified", "additions": rng4.randint(8, 30), "deletions": rng4.randint(2, 12)}],
                "category": "fix", "components": comps,
                "incidental_mentions": inc_m,
                "breaking_change": False, "source_tag": "v4_cf_test_fix",
            })

        # 4c. 150 Diverse bindings/c & bindings/d phrase Issues (enhancements + bugs; pure C++, C negation, mixed C+C++)
        for i in range(150):
            v4_seq += 1
            opt = rng4.choice(BINDING_OPTIONS)
            is_bug = (i % 4 == 0)
            cat = "bug" if is_bug else "enhancement"
            if i < 15:
                # Pure C++ with NO mention of 'C' at all
                title = (f"bug(bindings/cpp): {opt} segfaults in C++ wrapper" if is_bug
                         else f"feat(bindings/cpp): expose {opt} in C++ binding")
                body = f"{'Fixes crash' if is_bug else 'Adds support'} for `{opt}` under `bindings/cpp` for C++20 users."
                v4_new.append({
                    "id": f"v4cf:cpp_pure:{v4_seq}",
                    "kind": "issue", "number": 950000 + v4_seq, "era": "synthetic",
                    "title": title, "body": body, "category": cat, "components": ["bindings/cpp"],
                    "incidental_mentions": ["bindings/c", "bindings/go", "bindings/python"],
                    "breaking_change": None, "source_tag": "v4_cf_cpp_pure",
                })
            elif i < 25:
                # Explicit C negation on C++ issue
                v4_new.append({
                    "id": f"v4cf:cpp_not_c:{v4_seq}",
                    "kind": "issue", "number": 950000 + v4_seq, "era": "synthetic",
                    "title": f"feat(bindings/cpp): expose {opt} in C++ binding",
                    "body": f"Add `{opt}` to `bindings/cpp`. Note: C binding already works; this issue is C++ only.",
                    "category": "enhancement", "components": ["bindings/cpp"],
                    "incidental_mentions": ["bindings/c", "bindings/go", "bindings/python"],
                    "breaking_change": None, "source_tag": "v4_cf_cpp_not_c",
                })
            elif i < 35:
                # Genuine mixed C and C++ issue
                v4_new.append({
                    "id": f"v4cf:c_and_cpp:{v4_seq}",
                    "kind": "issue", "number": 950000 + v4_seq, "era": "synthetic",
                    "title": f"{'bug' if is_bug else 'feat'}: {'fix' if is_bug else 'expose'} {opt} in C and C++ bindings",
                    "body": f"Applies to both the C binding (`bindings/c`) and the C++ binding (`bindings/cpp`).",
                    "category": cat, "components": ["bindings/c", "bindings/cpp"],
                    "incidental_mentions": [b for b in all_bindings_plus_obj if b not in ("bindings/c", "bindings/cpp")],
                    "breaking_change": None, "source_tag": "v4_cf_c_and_cpp",
                })
            elif i < 120:
                peer = rng4.choice([b for b in allowed_bindings if b not in ("bindings/c", "bindings/cpp")])
                pname = BINDING_DISPLAY.get(peer, peer.split("/")[1])
                style = i % 5
                if style == 0:
                    chosen = ["bindings/c"]
                    title = f"{'bug' if is_bug else 'new feature'}: {'handle' if is_bug else 'expose'} {opt} in the generated C binding"
                    body = f"Target is the C binding (`opendal.h`). {'Fails with null handle.' if is_bug else 'Expose option cleanly.'}"
                elif style == 1:
                    chosen = ["bindings/c"]
                    title = f"{'bug' if is_bug else 'feat'}: {opt} {'broken' if is_bug else 'support'} in C"
                    body = f"Affects only the C API wrapper; other language bindings are unaffected."
                elif style == 2:
                    chosen = sorted(["bindings/c", peer])
                    title = f"{'bug' if is_bug else 'new feature'}: {'fix' if is_bug else 'expose'} {opt} in C and {pname}"
                    body = f"Please address this in the C and {pname} bindings only."
                elif style == 3:
                    chosen = sorted(["bindings/c", peer])
                    title = f"{'bug' if is_bug else 'feat'}: C and {pname} bindings missing {opt}"
                    body = f"Both C and {pname} wrappers need `{opt}` wired up."
                else:
                    chosen = sorted(["bindings/c", peer])
                    title = f"{'bug' if is_bug else 'feat'}: {'fix' if is_bug else 'expose'} {opt} in {pname} and C"
                    body = f"Scoped strictly to {pname} and C bindings."
                v4_new.append({
                    "id": f"v4cf:c_phrase:{v4_seq}",
                    "kind": "issue", "number": 950000 + v4_seq, "era": "synthetic",
                    "title": title, "body": body, "category": cat, "components": chosen,
                    "incidental_mentions": [b for b in all_bindings_plus_obj if b not in chosen],
                    "breaking_change": None, "source_tag": "v4_cf_c_phrase",
                })
            else:
                peer = rng4.choice([b for b in allowed_bindings if b != "bindings/d"])
                pname = BINDING_DISPLAY.get(peer, peer.split("/")[1])
                if i % 2 == 0:
                    chosen = ["bindings/d"]
                    title = f"{'bug' if is_bug else 'feat'}: {'fix' if is_bug else 'expose'} {opt} in the D binding"
                    body = "Affects only `bindings/d` (D binding). Other bindings are out of scope."
                else:
                    chosen = sorted(["bindings/d", peer])
                    title = f"{'bug' if is_bug else 'feat'}: {'fix' if is_bug else 'expose'} {opt} in D and {pname}"
                    body = f"Affects D and {pname} bindings only."
                v4_new.append({
                    "id": f"v4cf:d_phrase:{v4_seq}",
                    "kind": "issue", "number": 950000 + v4_seq, "era": "synthetic",
                    "title": title, "body": body, "category": cat, "components": chosen,
                    "incidental_mentions": [b for b in all_bindings_plus_obj if b not in chosen],
                    "breaking_change": None, "source_tag": "v4_cf_d_phrase",
                })

        # 4d. 150 Diverse rust/ workspace PRs (incl. distinct rust/core modules, deps, services, breaking pairs)
        crates = ["rand", "quick-xml", "getrandom", "tokio", "reqwest", "bytes", "serde", "http", "futures", "percent-encoding", "chrono", "backon"]
        rust_core_modules = [
            ("rust/layers/retry/src/lib.rs", "refactor(core)", "simplify backoff jitter in retry layer", "refactor", False),
            ("rust/layers/logging/src/lib.rs", "feat(core)", "add structured span fields to logging layer", "feat", False),
            ("rust/layers/timeout/src/lib.rs", "fix(core)", "propagate io timeout on stat operation", "fix", False),
            ("rust/layers/metrics/src/lib.rs", "feat(core)", "record bytes histogram in metrics layer", "feat", False),
            ("rust/layers/prometheus/src/lib.rs", "fix(core)", "fix label cardinality leak in prometheus layer", "fix", False),
            ("rust/layers/oteltrace/src/lib.rs", "refactor(core)", "align otel trace attributes with semconv", "refactor", False),
            ("rust/layers/throttle/src/lib.rs", "fix(core)", "fix burst quota calculation in throttle layer", "fix", False),
            ("rust/layers/concurrent-limit/src/lib.rs", "refactor(core)", "use semaphore permit guard in concurrent limit", "refactor", False),
            ("rust/layers/chaos/src/lib.rs", "feat(core)", "support deterministic seed in chaos layer", "feat", False),
            ("rust/layers/blocking/src/lib.rs", "fix(core)", "avoid nested runtime panic in blocking layer", "fix", False),
            ("rust/core/src/raw/oio/read/range_read.rs", "fix(core)", "handle suffix range on empty object", "fix", False),
            ("rust/core/src/raw/oio/write/multipart_write.rs", "refactor(core)", "deduplicate part buffer queue in multipart writer", "refactor", False),
            ("rust/core/src/raw/oio/list/flat_list.rs", "fix(core)", "stop emitting duplicate prefix entry in flat lister", "fix", False),
            ("rust/core/src/raw/http_util/client.rs", "feat(core)", "allow custom DNS resolver in core http client", "feat", False),
            ("rust/core/src/types/buffer.rs", "refactor(core)", "optimize zero-copy slice split on Buffer", "refactor", False),
            ("rust/core/src/types/metadata.rs", "feat(core)", "add content_encoding getter to Metadata", "feat", False),
            ("rust/core/src/types/error.rs", "refactor(core)", "compact Error context formatting", "refactor", False),
            ("rust/core/src/types/operator/operator.rs", "feat(core)!", "remove deprecated Operator::via_map constructor", "feat", True),
            ("rust/core/src/types/scheme.rs", "refactor(core)!", "make Scheme enum non-exhaustive", "refactor", True),
            ("rust/core/src/raw/accessor.rs", "refactor(core)!", "change Accessor::info signature to return Arc<AccessorInfo>", "refactor", True),
            ("rust/core/src/types/capability.rs", "refactor(core)!", "rename Capability::write_can_multi to write_multipart", "refactor", True),
            ("rust/core/src/raw/layer.rs", "refactor(core)!", "require Send + Sync on Layer::Layered associated type", "refactor", True),
            ("rust/core/src/types/read/reader.rs", "fix(core)", "reset cursor offset after seek failure", "fix", False),
            ("rust/core/src/types/write/writer.rs", "fix(core)", "flush pending chunks before closing writer", "fix", False),
            ("rust/core/src/types/list/lister.rs", "refactor(core)", "simplify metakey filtering in Lister", "refactor", False),
            ("rust/core/src/raw/ops.rs", "feat(core)", "add OpStat::with_override_cache_control", "feat", False),
            ("rust/core/src/raw/path.rs", "fix(core)", "normalize repeated slashes in get_parent", "fix", False),
            ("rust/core/src/raw/rps.rs", "refactor(core)", "inline small response parser helpers", "refactor", False),
            ("rust/core/src/types/context/read.rs", "fix(core)", "preserve user metadata on read context clone", "fix", False),
            ("rust/core/src/types/entry.rs", "feat(core)", "expose Entry::into_parts helper", "feat", False),
        ]
        for i in range(40):
            v4_seq += 1
            cr = crates[i % len(crates)]
            v_old = f"0.{rng4.randint(2, 9)}.{rng4.randint(0, 5)}"
            v_new = f"0.{rng4.randint(10, 15)}.{rng4.randint(0, 3)}"
            v4_new.append({
                "id": f"v4cf:rust_deps:{v4_seq}",
                "kind": "pr", "number": 950000 + v4_seq, "era": "synthetic",
                "title": f"chore(deps): bump {cr} from {v_old} to {v_new} in /rust",
                "body": f"Updates `{cr}` dependency in `/rust/Cargo.toml` and workspace lockfile.\n\n# Breaking changes\n\nNone.",
                "files": [
                    {"path": "rust/Cargo.toml", "status": "modified", "additions": 1, "deletions": 1},
                    {"path": "rust/Cargo.lock", "status": "modified", "additions": rng4.randint(8, 30), "deletions": rng4.randint(6, 25)},
                ],
                "category": "build", "components": ["core"],
                "incidental_mentions": rng4.sample(allowed_services, 6),
                "breaking_change": False, "source_tag": "v4_cf_rust_deps",
            })
        for i in range(80):
            v4_seq += 1
            k = rng4.choices([1, 2, 3], weights=[0.5, 0.35, 0.15])[0]
            svcs = sorted(rng4.sample(allowed_services, k))
            files = [{"path": f"rust/services/{s.split('/')[1]}/src/{rng4.choice(['backend.rs', 'core.rs', 'writer.rs', 'lister.rs'])}", "status": "modified", "additions": rng4.randint(10, 60), "deletions": rng4.randint(3, 25)} for s in svcs]
            is_bc = (i < 10)
            cat = rng4.choice(["fix", "feat", "refactor"])
            bang = "!" if is_bc else ""
            bc_body = "\n\n# Breaking changes\n\nRemoved deprecated config field on builder." if is_bc else "\n\n# Breaking changes\n\nNone."
            v4_new.append({
                "id": f"v4cf:rust_svc:{v4_seq}",
                "kind": "pr", "number": 950000 + v4_seq, "era": "synthetic",
                "title": f"{cat}({','.join(svcs)}){bang}: {'remove deprecated config field' if is_bc else 'update request handling under rust/ workspace'}",
                "body": f"Modifies only {', '.join(svcs)} under `rust/services/`.{bc_body}",
                "files": files, "category": cat, "components": svcs,
                "incidental_mentions": rng4.sample([s for s in allowed_services if s not in svcs], 10) + ["core"],
                "breaking_change": is_bc, "source_tag": "v4_cf_rust_svc",
            })
        for fpath, pref, desc, cat, is_bc in rust_core_modules:
            v4_seq += 1
            bc_body = "\n\n# Breaking changes\n\nPublic Rust API signature changed; downstream crates must update." if is_bc else "\n\n# Breaking changes\n\nNone."
            v4_new.append({
                "id": f"v4cf:rust_core:{v4_seq}",
                "kind": "pr", "number": 950000 + v4_seq, "era": "synthetic",
                "title": f"{pref}: {desc}",
                "body": f"Updates `{fpath}` in the Rust workspace.{bc_body}",
                "files": [{"path": fpath, "status": "modified", "additions": rng4.randint(10, 45), "deletions": rng4.randint(4, 25)}],
                "category": cat, "components": ["core"],
                "incidental_mentions": rng4.sample(allowed_services, 8),
                "breaking_change": is_bc, "source_tag": "v4_cf_rust_core",
            })

        full_pool = full_pool + v4_new

    for item in full_pool:
        comps = set(item.get("components") or []) | set(item.get("incidental_mentions") or [])
        leaked = comps & forbidden
        assert not leaked, f"Cold-start leak in {item['id']}: {leaked}"

    out_path = art_dir / ("v4_synthetic_and_cf_pool.jsonl" if args.v4 else "v3_synthetic_and_cf_pool.jsonl")
    with out_path.open("w", encoding="utf-8") as f:
        for item in full_pool:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote {len(full_pool)} items to {out_path} (base={len(base_items)}, v3_new={len(v3_new)}, extra_v4={len(full_pool)-len(base_items)-len(v3_new)}, forbidden_leaks=0)")
    print("Source breakdown:", Counter(x.get("source_tag", "v2_base") for x in full_pool))


if __name__ == "__main__":
    main()
