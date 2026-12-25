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
v2 Step 4: Upgraded Stage 2a Pre-Adaptation supporting:
  - PR Dual-View (Text -> Code-Impact) + Issue<->Linked-Fixing-PR Cross-View (Issue Text -> Fixing PR Code-Impact!)
  - Single-pass View B encoding (reuses z_b for differentiable SIGReg and z_b.detach() for JEPA target)
  - In-batch View-A -> View-B Top-1 & Top-5 retrieval accuracy diagnostic (proves per-sample alignment, not just high cosine!)
  - Modes: 'jepa', 'mlm_then_jepa', 'jepa_mlm', 'mlm'
  - Auto BF16 (G4/A100/L4) vs FP16 + GradScaler (T4)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from model_lib import (
    ARTIFACTS_DIR,
    WORK_DIR,
    MODEL_ID,
    CodeImpactPredictor,
    TrainableLowRankEmbedding,
    clean_body_for_model,
    is_generated_file,
    mirror_row_core_to_rust,
)

CKPT_DIR = WORK_DIR / "checkpoints"
SYMBOL_LINE_RE = re.compile(
    r"^[+-]\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|mod|type|const|class|def|interface|func|export)\b.*"
)


def build_view_a_pr(row: dict[str, Any]) -> str:
    return f"[PR_TEXT] {(row.get('title') or '').strip()}\n{clean_body_for_model(row.get('body'), limit=1800)}"


def build_view_a_issue(row: dict[str, Any]) -> str:
    return f"[ISSUE_TEXT] {(row.get('title') or '').strip()}\n{clean_body_for_model(row.get('body'), limit=1800)}"


def build_view_b_code_impact(pr_row: dict[str, Any]) -> str:
    files = [f for f in (pr_row.get("files") or []) if not is_generated_file(f.get("path", ""))]
    path_lines = [
        f"{f.get('status', 'mod')}:{f['path']} (+{f.get('additions', 0)}/-{f.get('deletions', 0)})"
        for f in files[:25]
    ]
    sym_lines: list[str] = []
    other_diff: list[str] = []
    for d in (pr_row.get("partial_diff") or []):
        p = d.get("path") or ""
        if is_generated_file(p):
            continue
        for ln in (d.get("patch") or "").splitlines():
            if SYMBOL_LINE_RE.match(ln):
                sym_lines.append(f"{p}: {ln.strip()[:120]}")
            elif (ln.startswith("+") or ln.startswith("-")) and not ln.startswith("+++") and not ln.startswith("---"):
                st = ln.strip()
                if len(st) > 6 and len(other_diff) < 18:
                    other_diff.append(f"{p}: {st[:100]}")
        if len(sym_lines) >= 24:
            break
    parts = ["[CODE_IMPACT]"]
    if path_lines:
        parts.append("Files:\n" + "\n".join(path_lines))
    if sym_lines:
        parts.append("Symbols:\n" + "\n".join(sym_lines[:24]))
    elif other_diff:
        parts.append("Diff:\n" + "\n".join(other_diff[:16]))
    return "\n".join(parts)[:2400]


class EttinJepaBackboneV2(nn.Module):
    def __init__(self, rank: int = 208, model_id: str | None = None):
        super().__init__()
        local_only = os.environ.get("HF_LOCAL_ONLY", "0") == "1"
        mid = model_id or MODEL_ID
        base = AutoModel.from_pretrained(mid, attn_implementation="sdpa", local_files_only=local_only)
        emb_w = base.embeddings.tok_embeddings.weight.detach().clone()
        base.embeddings.tok_embeddings = TrainableLowRankEmbedding(emb_w, rank=rank)
        self.encoder = base
        self.dim = base.config.hidden_size
        self.predictor = CodeImpactPredictor(self.dim)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(out.dtype)
        return (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-4)


def sigreg_loss(z: torch.Tensor, num_slices: int = 256, num_knots: int = 17) -> torch.Tensor:
    z = z.float()
    b, d = z.shape
    dirs = F.normalize(torch.randn(d, num_slices, device=z.device, dtype=torch.float32), dim=0)
    proj = z @ dirs
    t = torch.linspace(0.0, 3.0, num_knots, device=z.device, dtype=torch.float32)
    target_cf = torch.exp(-0.5 * (t ** 2))
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)
    ecf_cos = torch.cos(angles).mean(dim=0)
    ecf_sin = torch.sin(angles).mean(dim=0)
    diff_sq = (ecf_cos - target_cf.view(1, -1)) ** 2 + (ecf_sin ** 2)
    return (diff_sq * target_cf.view(1, -1)).mean() * b


@torch.no_grad()
def effective_rank(z: torch.Tensor) -> float:
    zc = z.float() - z.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zc)
    p = (s ** 2) / (s ** 2).sum().clamp(min=1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()).item())


@torch.no_grad()
def retrieval_metrics(z_pred: torch.Tensor, z_target: torch.Tensor) -> tuple[float, float]:
    """In-batch View-A -> View-B Top-1 & Top-5 retrieval accuracy (mismatched-view diagnostic)."""
    q = F.normalize(z_pred.float(), dim=-1)
    k = F.normalize(z_target.float(), dim=-1)
    sim = q @ k.t()  # [B, B]
    bsz = sim.shape[0]
    labels = torch.arange(bsz, device=sim.device)
    top1 = float((sim.argmax(dim=1) == labels).float().mean().item())
    top5 = float((sim.topk(min(5, bsz), dim=1).indices == labels.unsqueeze(1)).any(dim=1).float().mean().item())
    return top1, top5


class DualViewPairDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str, str]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str, str]:
        return self.pairs[idx]


def load_v2_preadapt_pairs(
    include_issue_links: bool = True,
    issue_repeat: int = 3,
    rust_mirror_prob: float = 0.0,
    mirror_seed: int = 20261224,
) -> tuple[list[tuple[str, str, str]], dict[str, int]]:
    # Support both local layout and Colab extracted layout
    v1_art = ARTIFACTS_DIR
    manifest = json.loads((v1_art / "splits_manifest.json").read_text(encoding="utf-8"))
    cal_set = set(manifest["ids"]["calibration_pool"])
    dual_ids = set(manifest["ids"]["dual_view_prs"]) - cal_set
    rows_by_id = pickle.load((v1_art / "cutoff_rows.pkl").open("rb"))
    rng_m = random.Random(mirror_seed)

    def _maybe_mirror(pr_row: dict[str, Any]) -> dict[str, Any]:
        if rust_mirror_prob > 0.0 and rng_m.random() < rust_mirror_prob:
            return mirror_row_core_to_rust(pr_row)
        return pr_row

    pr_pairs: list[tuple[str, str, str]] = []
    mirrored_n = 0
    for k in sorted(dual_ids):
        if k in rows_by_id:
            r = rows_by_id[k]
            r_use = _maybe_mirror(r)
            if r_use is not r:
                mirrored_n += 1
            # View-B-only rust/ mirroring: View A stays original natural PR text, View B mirrors code-impact paths!
            pr_pairs.append((build_view_a_pr(r), build_view_b_code_impact(r_use), k))

    issue_pairs: list[tuple[str, str, str]] = []
    links_path = ARTIFACTS_DIR / "issue_pr_links.json"
    if include_issue_links and links_path.exists():
        links = json.loads(links_path.read_text(encoding="utf-8"))
        for iid, pr_list in sorted(links.items()):
            if iid in cal_set or iid not in rows_by_id:
                continue
            ir = rows_by_id[iid]
            # Pick first non-bulk fixing PR strictly NOT in cal_set
            chosen_pr = None
            for pl in pr_list:
                if not pl.get("pr_is_bulk") and pl["pr_id"] not in cal_set and pl["pr_id"] in rows_by_id:
                    chosen_pr = rows_by_id[pl["pr_id"]]
                    break
            if chosen_pr is not None:
                c_use = _maybe_mirror(chosen_pr)
                issue_pairs.append((build_view_a_issue(ir), build_view_b_code_impact(c_use), chosen_pr["id"]))

    all_pairs = pr_pairs + (issue_pairs * issue_repeat)
    stats = {
        "n_pr_pairs": len(pr_pairs),
        "n_issue_pr_pairs": len(issue_pairs),
        "n_rust_mirrored_prs": mirrored_n,
        "total_sampled_pairs": len(all_pairs),
    }
    return all_pairs, stats


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_preadapt(
    pairs: list[tuple[str, str, str]],
    mode: str,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    sigreg_w: float,
    mlm_w: float,
    rank: int,
    device: str,
    model_id: str | None = None,
    model_tag: str = "",
    tag_suffix: str = "",
) -> Path:
    set_seed(seed)
    local_only = os.environ.get("HF_LOCAL_ONLY", "0") == "1"
    mid = model_id or MODEL_ID
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=local_only)
    mask_id = tok.mask_token_id
    vocab_size = len(tok)

    model = EttinJepaBackboneV2(rank=rank, model_id=mid).to(device)
    lm_head = nn.Sequential(
        nn.Linear(model.dim, model.dim),
        nn.GELU(),
        nn.LayerNorm(model.dim),
        nn.Linear(model.dim, vocab_size, bias=False),
    ).to(device)
    logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), device=device, dtype=torch.float32))
    model.train()
    lm_head.train()

    dl = DataLoader(DualViewPairDataset(pairs), batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    params = list(model.parameters()) + list(lm_head.parameters())
    param_groups = [
        {"params": params, "weight_decay": 0.02},
        {"params": [logit_scale], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(param_groups, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    use_cuda = device.startswith("cuda")
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    mlm_phase_steps = steps // 3 if mode == "mlm_then_jepa" else (steps if mode == "mlm" else 0)

    step = 0
    logs = []
    t0 = time.perf_counter()

    def compute_mlm_loss(view_a: list[str], view_b: list[str]) -> torch.Tensor:
        combined = [f"{a}\n{b}" for a, b in zip(view_a, view_b)]
        enc = tok(combined, padding=True, truncation=True, max_length=320, return_tensors="pt").to(device)
        input_ids = enc["input_ids"].clone()
        labels = torch.full_like(input_ids, -100)
        prob_mat = torch.full(input_ids.shape, 0.15, device=device)
        special = (input_ids == tok.pad_token_id) | (input_ids == tok.cls_token_id) | (input_ids == tok.sep_token_id)
        prob_mat.masked_fill_(special, 0.0)
        masked = torch.bernoulli(prob_mat).bool()
        labels[masked] = input_ids[masked]
        input_ids[masked] = mask_id
        hidden = model.encoder(input_ids=input_ids, attention_mask=enc["attention_mask"]).last_hidden_state
        if not masked.any():
            return torch.tensor(0.0, device=device, requires_grad=True)
        logits = lm_head(hidden[masked])
        return F.cross_entropy(logits.float(), labels[masked])

    while step < steps:
        for view_a, view_b, target_ids in dl:
            if step >= steps:
                break
            va_list, vb_list, tid_list = list(view_a), list(view_b), list(target_ids)
            opt.zero_grad(set_to_none=True)

            do_mlm_only = (mode == "mlm") or (mode == "mlm_then_jepa" and step < mlm_phase_steps)
            do_joint = (mode == "jepa_mlm")
            do_infonce = (mode == "infonce")

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                if do_mlm_only:
                    m_loss = compute_mlm_loss(va_list, vb_list)
                    loss = m_loss
                    z_a = z_b = z_pred = None
                    p_loss = r_loss = None
                elif do_infonce:
                    enc_a = tok(va_list, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                    enc_b = tok(vb_list, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                    z_a = model.encode(enc_a["input_ids"], enc_a["attention_mask"])
                    z_pred = model.predictor(z_a)
                    z_b = model.encode(enc_b["input_ids"], enc_b["attention_mask"])
                    q = F.normalize(z_pred.float(), dim=-1)
                    k = F.normalize(z_b.float(), dim=-1)
                    scale = logit_scale.float().exp().clamp(1.0, 100.0)
                    logits = scale * (q @ k.t())
                    bsz = logits.shape[0]
                    # Mask off-diagonal duplicate View-B target IDs so 3x repeated Issue-PR pairs never act as false negatives
                    dup_mask = torch.tensor(
                        [[i != j and tid_list[i] == tid_list[j] for j in range(bsz)] for i in range(bsz)],
                        dtype=torch.bool,
                        device=device,
                    )
                    logits_masked = logits.masked_fill(dup_mask, -1e4)
                    labels = torch.arange(bsz, device=device)
                    loss = 0.5 * (F.cross_entropy(logits_masked, labels) + F.cross_entropy(logits_masked.t(), labels))
                    p_loss = (1.0 - F.cosine_similarity(z_pred.detach().float(), z_b.detach().float(), dim=-1)).mean()
                    r_loss = None
                    m_loss = None
                else:
                    enc_a = tok(va_list, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                    enc_b = tok(vb_list, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                    z_a = model.encode(enc_a["input_ids"], enc_a["attention_mask"])
                    z_pred = model.predictor(z_a)
                    # Single-pass View B: differentiable for SIGReg, .detach() for JEPA prediction target!
                    z_b = model.encode(enc_b["input_ids"], enc_b["attention_mask"])
                    p_loss = (1.0 - F.cosine_similarity(z_pred.float(), z_b.detach().float(), dim=-1)).mean()
                    r_loss = 0.5 * (sigreg_loss(z_a) + sigreg_loss(z_b))
                    loss = p_loss + sigreg_w * r_loss
                    m_loss = None
                    if do_joint:
                        m_loss = compute_mlm_loss(va_list, vb_list)
                        loss = loss + mlm_w * m_loss

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params + [logit_scale], 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                logit_scale.clamp_(math.log(1.0), math.log(100.0))
            sched.step()
            step += 1

            if step % 200 == 0 or step == steps:
                rec: dict[str, Any] = {"step": step, "loss": round(float(loss.item()), 4), "elapsed_s": round(time.perf_counter() - t0, 1)}
                if p_loss is not None and z_a is not None and z_b is not None and z_pred is not None:
                    cos_ab = float(F.cosine_similarity(z_pred.detach().float(), z_b.detach().float(), dim=-1).mean().item())
                    t1, t5 = retrieval_metrics(z_pred.detach(), z_b.detach())
                    rec.update({
                        "pred_loss": round(float(p_loss.item()), 4),
                        "cos_pred_to_code": round(cos_ab, 4),
                        "retr_top1": round(t1, 4),
                        "retr_top5": round(t5, 4),
                        "eff_rank_a": round(effective_rank(z_a.detach()), 2),
                        "eff_rank_b": round(effective_rank(z_b.detach()), 2),
                    })
                    if r_loss is not None:
                        rec["sigreg"] = round(float(r_loss.item()), 4)
                    if do_infonce:
                        rec["temp"] = round(float(1.0 / logit_scale.detach().float().exp().clamp(1.0, 100.0).item()), 4)
                if m_loss is not None:
                    rec["mlm_loss"] = round(float(m_loss.item()), 4)
                logs.append(rec)
                print(f"[{mode.upper()} s{seed}] {rec}", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    mtag = f"{model_tag}_" if model_tag else ""
    out_path = CKPT_DIR / f"preadapt_{mtag}{mode}_r{rank}_s{seed}{tag_suffix}.pt"
    torch.save({
        "model_id": mid,
        "model_tag": model_tag,
        "mode": mode,
        "rank": rank,
        "seed": seed,
        "steps": steps,
        "state_dict": {k: v.half().cpu() for k, v in model.state_dict().items()},
        "logs": logs,
    }, out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["jepa", "mlm_then_jepa", "jepa_mlm", "mlm", "infonce"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--sigreg-w", type=float, default=0.25)
    parser.add_argument("--mlm-w", type=float, default=0.15)
    parser.add_argument("--rank", type=int, default=208)
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--model-tag", type=str, default="")
    parser.add_argument("--tag-suffix", type=str, default="")
    parser.add_argument("--rust-mirror-prob", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.device.startswith("cuda") and torch.cuda.is_available():
        _warm = torch.zeros(1, device="cuda")
        del _warm

    pairs, stats = load_v2_preadapt_pairs(
        include_issue_links=True,
        issue_repeat=3,
        rust_mirror_prob=args.rust_mirror_prob,
        mirror_seed=args.seed + 20261224,
    )
    print(f"Loaded v2 pre-adapt pairs: {stats} | model={args.model_id} ({args.model_tag or '17m'}) mode={args.mode} rank={args.rank} device={args.device}", flush=True)
    out = run_preadapt(
        pairs, args.mode, args.seed, args.steps, args.batch_size, args.lr,
        args.sigreg_w, args.mlm_w, args.rank, args.device,
        model_id=args.model_id, model_tag=args.model_tag, tag_suffix=args.tag_suffix,
    )
    print(f"Saved: {out}", flush=True)


if __name__ == "__main__":
    main()
