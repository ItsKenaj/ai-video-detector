#!/usr/bin/env python3
"""
CS 230 temporal-head bake-off on frozen per-frame SWAG features.

WHY THIS FILE EXISTS
--------------------
Summer work already answered "does a frozen encoder beat the trained 5-channel CNN?"
(yes) and "does contiguous RGB‖diff help on frontier generators?" (yes; finding 10).
Every summer head *mean-pools* the frame axis, so frame *order* never enters the
model. DeCoF (arXiv:2402.02085) warns that many "temporal" detectors are secretly
spatial; He et al. (arXiv:2405.04133) and MPF-Net (arXiv:2601.21408) argue the
remaining signal lives in consecutive-frame structure. CS 230 asks the residual
question: does an *order-aware* head on the *same* frozen features beat mean-pooled
B2 on 17 unseen frontier generators?

STAGE DISCIPLINE
----------------
  Stage 1: reproduce B1 (RGB avg) and B2 (both avg) under the 5-seed operating-point
    protocol that produced HANDOFF 0.9549 / 0.8614. Gate before funding new heads.
  Stage 2: B3 hand-built temporal stats on the same RGB frame embeddings —
    D3 (ICCV 2025; std of second-order inter-frame distances, training-free) and
    ReStraV (NeurIPS 2025; stepwise distance + turning-angle curvature → small LR).
    Purpose: does *learning* beat simple temporal math before we build a transformer?
  Stage 3: M1a / M1b / M1c + frame-scramble control.
  Stage 4: M2 learned channel-attention fusion of RGB + diff branches
    (He et al. arXiv:2405.04133) — the untested rung after concat reproduced +0.96.

WHY WE REUSE operating_point's THREE-WAY SPLIT
---------------------------------------------
The locked B2 number comes from operating_point_both.json (5 seeds, train/val/test).
Matching that protocol is what "reproduce the gate" means.

CACHES (all already unpooled; mean-pool is a view, not a re-extract)
  train RGB/diff : results/temporal_probe/features_seq_{rgb,diff_a10}.npz
  frontier RGB/diff : results/canonical/frontier_pristine_{rgb,diff_a10}.npz
                   mean-pooling these is bit-identical to features_frontier.npz.

Usage:
    python -m training.temporal_head --heads b1 b2 --gate
    python -m training.temporal_head --heads b3_d3 b3_restrav
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy import stats as scipy_stats

from training.cross_generator_experiment import load_manifest, get_videos_by_generator
from training.operating_point import three_way_split, threshold_at_fpr

TARGET_FPR = 0.05

DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)

# --- paths: pristine train + frontier, matching the locked B2 measurement ---
RGB_CACHE = Path("results/temporal_probe/features_seq_rgb.npz")
DIFF_CACHE = Path("results/temporal_probe/features_seq_diff_a10.npz")
FRONTIER_RGB = Path("results/canonical/frontier_pristine_rgb.npz")
FRONTIER_DIFF = Path("results/canonical/frontier_pristine_diff_a10.npz")
OUT_DIR = Path("results/temporal_head")

# Gate from HANDOFF / operating_point_both.json: mean over 5 seeds of (per-seed
# mean over 17 frontier gens), and mean over 5 seeds of (per-seed min).
GATE_BOTH_MEAN = 0.9549
GATE_BOTH_MIN = 0.8614
GATE_TOL = 0.002  # allow ~0.2 pt drift from float / key-intersection noise

DEFAULT_SEEDS = (42, 123, 7, 2024, 31337)

# Generators that appear in the training pool — everything else under
# data/eval_frontier/videos/ is frontier.
TRAIN_GENERATORS = {
    "BDAnimateDiffLightning", "CogVideoX5B", "DynamicCrafter", "Latte",
    "ModelScope", "OpenSora", "Pika", "RunwayML", "SEINE", "SVD",
    "StableDiffusion", "Text2VideoZero", "Veo", "VideoCrafter2", "VideoPoet",
    "ZeroScope",
}


# ---------------------------------------------------------------------------
# Feature loading / pooling
# ---------------------------------------------------------------------------

def load_npz(path: Path) -> dict[str, np.ndarray]:
    """Load an npz as {key: array}. Keys stay strings (feature dirs or mp4 paths)."""
    if not path.exists():
        raise SystemExit(f"Missing cache {path}. Extract it before running the bake-off.")
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def mean_pool(rgb: np.ndarray, dif: np.ndarray | None, config: str) -> np.ndarray:
    """Collapse the frame axis the way every summer head did.

    B1 = mean over 8 RGB frames -> 768-d.
    B2 = that concatenated with mean over 7 diff frames -> 1536-d.
    Order is destroyed here on purpose: this is the bar an order-aware head must beat.
    """
    v = rgb.mean(axis=0)
    if config == "both":
        if dif is None:
            raise ValueError("config=both requires diff features")
        v = np.concatenate([v, dif.mean(axis=0)])
    return v.astype(np.float32)


def stack_train(rgb, dif, keys, config: str) -> np.ndarray:
    return np.stack([mean_pool(rgb[k], dif[k] if dif is not None else None, config) for k in keys])


def frontier_by_generator(fr_rgb, fr_dif, config: str) -> dict[str, np.ndarray]:
    """Group frontier clips by parent folder name; return mean-pooled feature matrices."""
    out: dict[str, list[np.ndarray]] = {}
    for k in fr_rgb:
        if k not in fr_dif and config == "both":
            continue
        gen = Path(k).parent.name
        out.setdefault(gen, []).append(
            mean_pool(fr_rgb[k], fr_dif[k] if config == "both" else None, config)
        )
    return {g: np.stack(vs) for g, vs in out.items()}


# ---------------------------------------------------------------------------
# B1 / B2: logistic regression on mean-pooled features
# ---------------------------------------------------------------------------

def fit_logreg(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    # class_weight=balanced matches every phase-4 frozen fit: generators differ ~20x
    # in clip count / length, and an unweighted fit would quietly weight by length.
    return LogisticRegression(max_iter=5000, class_weight="balanced").fit(X, y)


def eval_frontier_auc(clf, front_X: dict[str, np.ndarray], real_scores: np.ndarray) -> dict[str, float]:
    """One negative class for every generator: the held-out real test scores."""
    aucs = {}
    for g, X in front_X.items():
        s = clf.predict_proba(X)[:, 1]
        labels = [1] * len(s) + [0] * len(real_scores)
        aucs[g] = float(roc_auc_score(labels, list(s) + list(real_scores)))
    return aucs


def eval_frontier_tpr_from_scores(
    front_scores: dict[str, np.ndarray], thresh: float
) -> dict[str, float]:
    """Per-generator TPR at a threshold chosen on real validation only."""
    return {g: float((np.asarray(s) > thresh).mean()) for g, s in front_scores.items()}


def run_pooled_head(name: str, config: str, rgb, dif, man, by_gen, front_X, seeds):
    """Fit mean-pooled LR for one config over matched seeds; return per-seed frontier AUCs."""
    gens = sorted(g for g in by_gen if g != "real")
    per_seed = []
    for seed in seeds:
        tr, va, te = three_way_split(by_gen, seed)
        fit_vids = tr["real"] + [v for g in gens for v in tr[g]]
        X = stack_train(rgb, dif, fit_vids, config)
        y = np.array([man[k]["label"] for k in fit_vids])
        clf = fit_logreg(X, y)
        real_val = clf.predict_proba(stack_train(rgb, dif, va["real"], config))[:, 1]
        real_test = clf.predict_proba(stack_train(rgb, dif, te["real"], config))[:, 1]
        thresh = threshold_at_fpr(real_val, TARGET_FPR)
        aucs = eval_frontier_auc(clf, front_X, real_test)
        # Restrict to frontier folders (exclude accidental train-generator name collisions).
        front_aucs = {g: a for g, a in aucs.items() if g not in TRAIN_GENERATORS}
        front_scores = {
            g: clf.predict_proba(X)[:, 1]
            for g, X in front_X.items() if g not in TRAIN_GENERATORS
        }
        tprs = eval_frontier_tpr_from_scores(front_scores, thresh)
        per_seed.append({
            "seed": seed,
            "auc": front_aucs,
            "tpr_at_5fpr": tprs,
            "threshold_5fpr": thresh,
            "realised_fpr_test": float((real_test > thresh).mean()),
        })
        mean_s = float(np.mean(list(front_aucs.values())))
        min_s = float(np.min(list(front_aucs.values())))
        worst = min(front_aucs, key=front_aucs.get)
        mean_tpr = float(np.mean(list(tprs.values())))
        min_tpr = float(np.min(list(tprs.values())))
        print(f"  [{name}] seed={seed}: frontier mean={mean_s:.4f}  "
              f"min={min_s:.4f} ({worst})  "
              f"TPR@5%FPR mean={mean_tpr:.4f} min={min_tpr:.4f}")
    return per_seed


def summarize(per_seed):
    """Across-seed mean of per-seed frontier-mean, and across-seed mean of per-seed min.

    Matches how HANDOFF quotes 0.9549 / 0.8614 from operating_point_both.json.
    Also aggregates TPR@5%FPR when present (deployment metric).
    """
    means = [float(np.mean(list(r["auc"].values()))) for r in per_seed]
    mins = [float(np.min(list(r["auc"].values()))) for r in per_seed]
    gens = sorted(per_seed[0]["auc"])
    per_gen = {g: float(np.mean([r["auc"][g] for r in per_seed])) for g in gens}
    out = {
        "frontier_mean": float(np.mean(means)),
        "frontier_min_mean": float(np.mean(mins)),
        "per_generator_mean_auc": per_gen,
        "worst_generator": min(per_gen, key=per_gen.get),
    }
    if "tpr_at_5fpr" in per_seed[0]:
        tpr_means = [float(np.mean(list(r["tpr_at_5fpr"].values()))) for r in per_seed]
        tpr_mins = [float(np.min(list(r["tpr_at_5fpr"].values()))) for r in per_seed]
        per_gen_tpr = {
            g: float(np.mean([r["tpr_at_5fpr"][g] for r in per_seed])) for g in gens
        }
        out.update({
            "tpr_at_5fpr_mean": float(np.mean(tpr_means)),
            "tpr_at_5fpr_min_mean": float(np.mean(tpr_mins)),
            "per_generator_mean_tpr_at_5fpr": per_gen_tpr,
            "worst_generator_tpr": min(per_gen_tpr, key=per_gen_tpr.get),
        })
    return out


def paired_seed_test(per_a, per_b, label_a: str, label_b: str) -> dict:
    """Paired across matched seeds: mean(AUC_a - AUC_b) and Wilcoxon signed-rank.

    Caveat for the report: seeds share the same real test pool per split, so 5/5
    wins are not five independent draws of the negative class.
    """
    seeds_a = {r["seed"]: float(np.mean(list(r["auc"].values()))) for r in per_a}
    seeds_b = {r["seed"]: float(np.mean(list(r["auc"].values()))) for r in per_b}
    common = sorted(set(seeds_a) & set(seeds_b))
    diffs = np.array([seeds_a[s] - seeds_b[s] for s in common])
    # Wilcoxon needs nonzero diffs; if all zero, p is undefined.
    if len(diffs) >= 3 and np.any(diffs != 0):
        try:
            stat, p = scipy_stats.wilcoxon(diffs)
            p = float(p)
            stat = float(stat)
        except ValueError:
            stat, p = None, None
    else:
        stat, p = None, None
    return {
        "a": label_a,
        "b": label_b,
        "seeds": common,
        "per_seed_diff_mean_auc": {str(s): float(seeds_a[s] - seeds_b[s]) for s in common},
        "mean_diff": float(diffs.mean()) if len(diffs) else None,
        "n_a_wins": int((diffs > 0).sum()),
        "n_b_wins": int((diffs < 0).sum()),
        "wilcoxon_stat": stat,
        "wilcoxon_p": p,
        "caveat": "splits share one real test set per seed; wins are not fully independent",
    }


def check_gate(summary: dict) -> bool:
    dm = abs(summary["frontier_mean"] - GATE_BOTH_MEAN)
    dn = abs(summary["frontier_min_mean"] - GATE_BOTH_MIN)
    ok = dm <= GATE_TOL and dn <= GATE_TOL
    print(f"\n  GATE B2: mean {summary['frontier_mean']:.4f} "
          f"(target {GATE_BOTH_MEAN:.4f}, |Δ|={dm:.4f})  "
          f"min {summary['frontier_min_mean']:.4f} "
          f"(target {GATE_BOTH_MIN:.4f}, |Δ|={dn:.4f})  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# Stage 2 — B3 hand-built temporal statistics (on RGB frame embeddings only)
# ---------------------------------------------------------------------------
# Why RGB embeddings, not the amplified pixel-diff branch: D3 and ReStraV both
# define their geometry on a sequence of *frame* representations F_0..F_{T-1}.
# Our diff cache is already a first-order pixel residual pushed through SWAG;
# feeding that into D3 would double-difference a different signal than the papers
# measure. Keep the comparison apples-to-apples with their zero-order features.

def d3_score(frames: np.ndarray) -> float:
    """D3 (Zheng et al., ICCV 2025): std of second-order inter-frame L2 distances.

    Pipeline matching the paper's feature-space instantiation:
      F1[k] = ||F0[k+1] - F0[k]||_2          (first-order; Δt = 1)
      F2[k] = (F1[k+1] - F1[k-1]) / 2        (central second difference)
      score_volatility = std(F2)

    Real videos are *more* volatile, so the AI-likeness score we feed to AUC is
    -std (label 1 = AI). Training-free: no parameters fit on our data.
    """
    f0 = frames.astype(np.float64)
    if len(f0) < 4:
        return 0.0
    f1 = np.linalg.norm(f0[1:] - f0[:-1], axis=1)
    # central difference needs at least 3 first-order samples → k = 1 .. len-2
    f2 = (f1[2:] - f1[:-2]) / 2.0
    return -float(np.std(f2))


def restrav_features(frames: np.ndarray) -> np.ndarray:
    """ReStraV-style trajectory geometry on frozen embeddings (NeurIPS 2025).

    Paper uses DINOv2; we reuse SWAG so the encoder is matched to B1/B2 and the
    only variable is the temporal readout. For L=8:
      7 stepwise L2 distances, 6 turning angles (deg), plus mean/min/max/var of
      each → 7+6+8 = 21 dimensions (same layout as their public feature builder).
    """
    z = frames.astype(np.float64)
    delta = z[1:] - z[:-1]                          # [T-1, D]
    d = np.linalg.norm(delta, axis=1)               # [T-1]
    # turning angle between consecutive displacement vectors
    a, b = delta[:-1], delta[1:]
    cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
    theta = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))  # [T-2]
    # pad / truncate to the 7+6 early slots their builder expects
    d7 = np.zeros(7, dtype=np.float64)
    t6 = np.zeros(6, dtype=np.float64)
    d7[: min(7, len(d))] = d[:7]
    t6[: min(6, len(theta))] = theta[:6]
    stats = np.array([
        d.mean(), d.min(), d.max(), d.var(),
        theta.mean() if len(theta) else 0.0,
        theta.min() if len(theta) else 0.0,
        theta.max() if len(theta) else 0.0,
        theta.var() if len(theta) else 0.0,
    ], dtype=np.float64)
    return np.concatenate([d7, t6, stats]).astype(np.float32)


def run_d3(rgb, man, by_gen, fr_rgb, seeds):
    """Training-free D3: only the real_test negative set changes across seeds."""
    gens = sorted(g for g in by_gen if g != "real")
    # Precompute all scores once — the statistic does not depend on the split.
    train_scores = {k: d3_score(rgb[k]) for k in rgb if k in man}
    front_scores = {}
    for k, frames in fr_rgb.items():
        g = Path(k).parent.name
        if g in TRAIN_GENERATORS:
            continue
        front_scores.setdefault(g, []).append(d3_score(frames))
    front_scores = {g: np.asarray(v, dtype=np.float64) for g, v in front_scores.items()}

    per_seed = []
    for seed in seeds:
        tr, va, te = three_way_split(by_gen, seed)
        real_test = np.array([train_scores[k] for k in te["real"]])
        aucs = {}
        for g, s in front_scores.items():
            labels = [1] * len(s) + [0] * len(real_test)
            aucs[g] = float(roc_auc_score(labels, list(s) + list(real_test)))
        per_seed.append({"seed": seed, "auc": aucs})
        mean_s = float(np.mean(list(aucs.values())))
        min_s = float(np.min(list(aucs.values())))
        worst = min(aucs, key=aucs.get)
        print(f"  [b3_d3] seed={seed}: frontier mean={mean_s:.4f}  "
              f"min={min_s:.4f} ({worst})")
    return per_seed


def run_restrav(rgb, man, by_gen, fr_rgb, seeds):
    """ReStraV geometry → logistic regression (same fit protocol as B1/B2)."""
    gens = sorted(g for g in by_gen if g != "real")
    feats = {k: restrav_features(rgb[k]) for k in rgb if k in man}
    front_X = {}
    for k, frames in fr_rgb.items():
        g = Path(k).parent.name
        if g in TRAIN_GENERATORS:
            continue
        front_X.setdefault(g, []).append(restrav_features(frames))
    front_X = {g: np.stack(v) for g, v in front_X.items()}

    per_seed = []
    for seed in seeds:
        tr, va, te = three_way_split(by_gen, seed)
        fit_vids = tr["real"] + [v for g in gens for v in tr[g]]
        X = np.stack([feats[k] for k in fit_vids])
        y = np.array([man[k]["label"] for k in fit_vids])
        clf = fit_logreg(X, y)
        real_test = clf.predict_proba(np.stack([feats[k] for k in te["real"]]))[:, 1]
        aucs = eval_frontier_auc(clf, front_X, real_test)
        per_seed.append({"seed": seed, "auc": aucs})
        mean_s = float(np.mean(list(aucs.values())))
        min_s = float(np.min(list(aucs.values())))
        worst = min(aucs, key=aucs.get)
        print(f"  [b3_restrav] seed={seed}: frontier mean={mean_s:.4f}  "
              f"min={min_s:.4f} ({worst})")
    return per_seed


# ---------------------------------------------------------------------------
# Stage 3 — learned heads M1a / M1b / M1c (+ DeCoF frame-scramble control)
# ---------------------------------------------------------------------------
# Design choices (locked to the Nov-6 state doc):
#   • Operate on the RGB frame sequence [8, 768]. Diff signal is optionally
#     concatenated *after* temporal aggregation (mean / attn / CLS) so order is
#     tested on frames while B2's residual channel remains available — M2's
#     learned CA fusion of the two branches stays deferred.
#   • M1a = bigger head only (mean-pool → MLP). If this matches M1c, capacity
#     not order is doing the work.
#   • M1b = attention pooling, NO positions. If this matches M1c, smarter
#     weighting without order is enough.
#   • M1c = 2-layer transformer + learnable [CLS] + positional encoding
#     (DeCoF template). The only head that can use order.
#   • M2  = He et al. channel-attention fusion of a global (RGB) branch and a
#     local (diff) branch: ρ⊙f_local + (1−ρ)⊙f_glob, then MLP. M1a *concatenates*
#     the two 768-d means; M2 *learns* how to mix them. That is the ablation
#     their paper credits for the remaining ~3 pts after concat.
#   • Scramble control: permute frames at test. A real order signal must shrink
#     under scramble; a disguised frame model will not (DeCoF's warning).

class ChannelAttentionFusion(nn.Module):
    """He et al. CA fusion (reduction ratio 4). Branches must share dim D."""

    def __init__(self, dim=768, reduction=4):
        super().__init__()
        hidden = max(dim // reduction, 32)
        # f_t = [f_local || f_glob] -> W1 -> ReLU -> W2 -> sigmoid -> ρ in R^D
        self.fc = nn.Sequential(
            nn.Linear(dim * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
            nn.Sigmoid(),
        )

    def forward(self, f_glob: torch.Tensor, f_local: torch.Tensor) -> torch.Tensor:
        # Eq. (2)–(3) in He et al.: ρ weights local, (1−ρ) weights global.
        rho = self.fc(torch.cat([f_local, f_glob], dim=-1))
        return rho * f_local + (1.0 - rho) * f_glob


class MeanMLP(nn.Module):
    """M1a: destroy order by averaging, then a small MLP."""

    def __init__(self, dim=768, diff_dim=0, hidden=256):
        super().__init__()
        self.diff_dim = diff_dim
        self.mlp = nn.Sequential(
            nn.Linear(dim + diff_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

    def forward(self, frames, diff_vec=None):
        # frames: [B, T, D]
        h = frames.mean(dim=1)
        if self.diff_dim:
            h = torch.cat([h, diff_vec], dim=-1)
        return self.mlp(h).squeeze(-1)


class AttnPool(nn.Module):
    """M1b: content-based attention weights, no positional encoding."""

    def __init__(self, dim=768, diff_dim=0, hidden=256):
        super().__init__()
        self.diff_dim = diff_dim
        self.score = nn.Linear(dim, 1)
        self.mlp = nn.Sequential(
            nn.Linear(dim + diff_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

    def forward(self, frames, diff_vec=None):
        w = torch.softmax(self.score(frames), dim=1)       # [B, T, 1]
        h = (w * frames).sum(dim=1)
        if self.diff_dim:
            h = torch.cat([h, diff_vec], dim=-1)
        return self.mlp(h).squeeze(-1)


class TemporalTransformer(nn.Module):
    """M1c: DeCoF-style 2-layer transformer over frame tokens + [CLS] + positions."""

    def __init__(self, dim=768, diff_dim=0, nhead=4, nlayers=2, hidden=256, max_len=16):
        super().__init__()
        self.diff_dim = diff_dim
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 1, dim))
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=nhead, dim_feedforward=dim * 2,
            dropout=0.1, batch_first=True, activation="gelu",
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.mlp = nn.Sequential(
            nn.Linear(dim + diff_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

    def forward(self, frames, diff_vec=None):
        b, t, d = frames.shape
        cls = self.cls.expand(b, -1, -1)
        x = torch.cat([cls, frames], dim=1) + self.pos[:, : t + 1]
        h = self.enc(x)[:, 0]                              # CLS
        if self.diff_dim:
            h = torch.cat([h, diff_vec], dim=-1)
        return self.mlp(h).squeeze(-1)


class LearnedFusionMean(nn.Module):
    """M2: mean-pool both branches, He-style CA fusion, then MLP.

    Direct contrast to M1a (same inputs, concat instead of CA). Order-free by
    construction — this stage asks about *fusion*, not order.
    """

    def __init__(self, dim=768, hidden=256):
        super().__init__()
        self.fuse = ChannelAttentionFusion(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

    def forward(self, frames, diff_vec=None):
        if diff_vec is None:
            raise ValueError("M2 requires the difference branch")
        f_glob = frames.mean(dim=1)
        f_a = self.fuse(f_glob, diff_vec)
        return self.mlp(f_a).squeeze(-1)


class LearnedFusionTransformer(nn.Module):
    """M2c: transformer global branch + mean-pooled diff local branch + CA fusion.

    Closest to proposal candidate 4 (DeCoF-style global + residual local + CA).
    """

    def __init__(self, dim=768, nhead=4, nlayers=2, hidden=256, max_len=16):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 1, dim))
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=nhead, dim_feedforward=dim * 2,
            dropout=0.1, batch_first=True, activation="gelu",
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.fuse = ChannelAttentionFusion(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

    def forward(self, frames, diff_vec=None):
        if diff_vec is None:
            raise ValueError("M2c requires the difference branch")
        b, t, _ = frames.shape
        x = torch.cat([self.cls.expand(b, -1, -1), frames], dim=1) + self.pos[:, : t + 1]
        f_glob = self.enc(x)[:, 0]
        f_a = self.fuse(f_glob, diff_vec)
        return self.mlp(f_a).squeeze(-1)


def _build_head(name: str, use_diff: bool, dim: int = 768) -> nn.Module:
    # M3 encoders may emit D≠768 (e.g. ViT-L/16 → 1024); heads must match.
    diff_dim = dim if use_diff else 0
    if name == "m1a":
        return MeanMLP(dim=dim, diff_dim=diff_dim)
    if name == "m1b":
        return AttnPool(dim=dim, diff_dim=diff_dim)
    if name == "m1c":
        return TemporalTransformer(dim=dim, diff_dim=diff_dim)
    if name == "m2":
        return LearnedFusionMean(dim=dim)
    if name == "m2c":
        return LearnedFusionTransformer(dim=dim)
    raise ValueError(name)


def _pack_batch(keys, rgb, dif, man, use_diff, scramble=False, scramble_rng=None):
    frames, diffs, labels = [], [], []
    for k in keys:
        f = rgb[k].astype(np.float32)
        if scramble:
            idx = scramble_rng.permutation(len(f))
            f = f[idx]
        frames.append(f)
        if use_diff:
            diffs.append(dif[k].mean(0).astype(np.float32))
        labels.append(float(man[k]["label"]))
    ft = torch.from_numpy(np.stack(frames))
    dt = torch.from_numpy(np.stack(diffs)) if use_diff else None
    yt = torch.tensor(labels, dtype=torch.float32)
    return ft, dt, yt


@torch.no_grad()
def _score_keys(model, keys, rgb, dif, use_diff, scramble=False, seed=0):
    model.eval()
    rng = random.Random(seed)
    scores = []
    # score in chunks to keep MPS memory flat
    bs = 64
    for i in range(0, len(keys), bs):
        chunk = keys[i:i + bs]
        # labels unused; pass a dummy man-less path via zeros
        frames = []
        diffs = []
        for k in chunk:
            f = rgb[k].astype(np.float32)
            if scramble:
                f = f[rng.permutation(len(f))]
            frames.append(f)
            if use_diff:
                diffs.append(dif[k].mean(0).astype(np.float32))
        ft = torch.from_numpy(np.stack(frames)).to(DEVICE)
        dt = torch.from_numpy(np.stack(diffs)).to(DEVICE) if use_diff else None
        logits = model(ft, dt)
        scores.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(scores)


def _frontier_lists(fr_rgb, fr_dif, use_diff):
    """{gen: (frames_list_as_stacked, diff_mean_stacked)} for frontier folders."""
    by = {}
    for k, frames in fr_rgb.items():
        g = Path(k).parent.name
        if g in TRAIN_GENERATORS:
            continue
        by.setdefault(g, {"rgb": [], "dif": [], "keys": []})
        by[g]["rgb"].append(frames.astype(np.float32))
        by[g]["keys"].append(k)
        if use_diff:
            by[g]["dif"].append(fr_dif[k].mean(0).astype(np.float32))
    out = {}
    for g, d in by.items():
        out[g] = {
            "rgb": np.stack(d["rgb"]),
            "dif": np.stack(d["dif"]) if use_diff else None,
            "keys": d["keys"],
        }
    return out


@torch.no_grad()
def _score_frontier_matrix(model, rgb_mat, dif_mat, scramble=False, seed=0):
    model.eval()
    rng = np.random.default_rng(seed)
    x = rgb_mat.copy()
    if scramble:
        for i in range(len(x)):
            x[i] = x[i][rng.permutation(len(x[i]))]
    scores = []
    bs = 64
    for i in range(0, len(x), bs):
        ft = torch.from_numpy(x[i:i + bs]).to(DEVICE)
        dt = (torch.from_numpy(dif_mat[i:i + bs]).to(DEVICE) if dif_mat is not None else None)
        scores.append(torch.sigmoid(model(ft, dt)).cpu().numpy())
    return np.concatenate(scores)


def train_m1_one_seed(name, rgb, dif, man, by_gen, fr_rgb, fr_dif, seed,
                      use_diff=True, epochs=30, lr=1e-3, patience=6):
    """Train one M1 head; return frontier AUCs with and without scramble."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    gens = sorted(g for g in by_gen if g != "real")
    tr, va, te = three_way_split(by_gen, seed)
    fit_vids = tr["real"] + [v for g in gens for v in tr[g]]
    val_vids = va["real"] + [v for g in gens for v in va[g]]

    # Infer embedding dim from a training video (SWAG=768; ViT-L=1024; CLIP varies).
    sample_key = next(iter(rgb))
    feat_dim = int(rgb[sample_key].shape[-1])
    model = _build_head(name, use_diff, dim=feat_dim).to(DEVICE)
    # class imbalance: weight positive class like balanced LR would
    n_pos = sum(man[k]["label"] for k in fit_vids)
    n_neg = len(fit_vids) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_state, best_val, stall = None, -1.0, 0
    for ep in range(epochs):
        model.train()
        rng = random.Random(seed + ep)
        order = fit_vids[:]
        rng.shuffle(order)
        total = 0.0
        for i in range(0, len(order), 32):
            ft, dt, yt = _pack_batch(order[i:i + 32], rgb, dif, man, use_diff)
            ft, yt = ft.to(DEVICE), yt.to(DEVICE)
            dt = dt.to(DEVICE) if dt is not None else None
            opt.zero_grad()
            loss = loss_fn(model(ft, dt), yt)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(yt)
        # val AUC for early stopping (in-distribution val, never frontier)
        val_s = _score_keys(model, val_vids, rgb, dif, use_diff)
        val_y = np.array([man[k]["label"] for k in val_vids])
        val_auc = float(roc_auc_score(val_y, val_s)) if len(np.unique(val_y)) > 1 else 0.0
        if val_auc > best_val:
            best_val, best_state, stall = val_auc, {k: v.detach().cpu().clone()
                                                    for k, v in model.state_dict().items()}, 0
        else:
            stall += 1
            if stall >= patience:
                break
    model.load_state_dict(best_state)
    model.to(DEVICE)

    # Threshold on real *validation* only (same discipline as operating_point.py).
    real_val = _score_keys(model, va["real"], rgb, dif, use_diff)
    thresh = threshold_at_fpr(real_val, TARGET_FPR)
    real_test = _score_keys(model, te["real"], rgb, dif, use_diff)
    front = _frontier_lists(fr_rgb, fr_dif, use_diff)
    aucs, aucs_scr, tprs = {}, {}, {}
    for g, blob in front.items():
        s = _score_frontier_matrix(model, blob["rgb"], blob["dif"], scramble=False)
        ss = _score_frontier_matrix(model, blob["rgb"], blob["dif"], scramble=True, seed=seed)
        labels = [1] * len(s) + [0] * len(real_test)
        aucs[g] = float(roc_auc_score(labels, list(s) + list(real_test)))
        # scramble uses the same real_test scores (reals are not scrambled — only
        # the positive class order is destroyed, matching DeCoF's control).
        aucs_scr[g] = float(roc_auc_score(labels, list(ss) + list(real_test)))
        tprs[g] = float((np.asarray(s) > thresh).mean())
    meta = {
        "threshold_5fpr": thresh,
        "realised_fpr_test": float((real_test > thresh).mean()),
        "tpr_at_5fpr": tprs,
    }
    return aucs, aucs_scr, best_val, meta


def run_m1(name, rgb, dif, man, by_gen, fr_rgb, fr_dif, seeds, use_diff=True):
    per_seed, per_seed_scr = [], []
    for seed in seeds:
        aucs, aucs_scr, val_auc, meta = train_m1_one_seed(
            name, rgb, dif, man, by_gen, fr_rgb, fr_dif, seed, use_diff=use_diff)
        per_seed.append({
            "seed": seed, "auc": aucs, "val_auc": val_auc,
            "tpr_at_5fpr": meta["tpr_at_5fpr"],
            "threshold_5fpr": meta["threshold_5fpr"],
            "realised_fpr_test": meta["realised_fpr_test"],
        })
        per_seed_scr.append({"seed": seed, "auc": aucs_scr})
        mean_s = float(np.mean(list(aucs.values())))
        min_s = float(np.min(list(aucs.values())))
        mean_scr = float(np.mean(list(aucs_scr.values())))
        worst = min(aucs, key=aucs.get)
        mean_tpr = float(np.mean(list(meta["tpr_at_5fpr"].values())))
        min_tpr = float(np.min(list(meta["tpr_at_5fpr"].values())))
        print(f"  [{name}] seed={seed}: frontier mean={mean_s:.4f}  "
              f"min={min_s:.4f} ({worst})  "
              f"scramble_mean={mean_scr:.4f}  Δ={mean_s - mean_scr:+.4f}  "
              f"TPR@5%FPR mean={mean_tpr:.4f} min={min_tpr:.4f}  "
              f"val_auc={val_auc:.4f}")
    return per_seed, per_seed_scr


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="CS230 temporal-head bake-off")
    ap.add_argument("--heads", nargs="+", default=["b1", "b2"],
                    choices=("b1", "b2", "b3_d3", "b3_restrav",
                             "m1a", "m1b", "m1c", "m2", "m2c"),
                    help="stage 1: b1/b2; stage 2: b3_*; stage 3: m1*; stage 4: m2*")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--gate", action="store_true",
                    help="require B2 to match HANDOFF 0.9549/0.8614 within tolerance")
    ap.add_argument("--no-diff", action="store_true",
                    help="M1* on RGB sequence only (no late-concat of mean-pooled diff)")
    ap.add_argument("--tag", default="bakeoff")
    # M3: point these at results/m3/<encoder>/{indist,frontier}_*.npz to compare
    # encoders without rewriting the bake-off. Defaults = locked SWAG caches.
    ap.add_argument("--rgb-cache", type=Path, default=RGB_CACHE)
    ap.add_argument("--diff-cache", type=Path, default=DIFF_CACHE)
    ap.add_argument("--frontier-rgb", type=Path, default=FRONTIER_RGB)
    ap.add_argument("--frontier-diff", type=Path, default=FRONTIER_DIFF)
    args = ap.parse_args()
    if args.no_diff and any(h in args.heads for h in ("m2", "m2c")):
        raise SystemExit("M2/M2c require the difference branch; drop --no-diff.")
    # M3 overrides: keep module defaults for SWAG; use locals so we never
    # reassign names that argparse already read as defaults (SyntaxError).
    rgb_cache, diff_cache = args.rgb_cache, args.diff_cache
    frontier_rgb, frontier_diff = args.frontier_rgb, args.frontier_diff

    print("Temporal-head bake-off on frozen feature caches.")
    print("Literature: DeCoF; He et al. / MPF-Net; D3; ReStraV.")
    print(f"seeds={args.seeds}  heads={args.heads}")
    print(f"caches: rgb={rgb_cache}  dif={diff_cache}")
    print(f"        frontier_rgb={frontier_rgb}  frontier_dif={frontier_diff}")

    man = load_manifest()
    rgb = load_npz(rgb_cache)
    dif = load_npz(diff_cache)
    keys = [k for k in rgb if k in man and k in dif]
    by_gen = get_videos_by_generator({k: man[k] for k in keys})
    print(f"train cache: {len(keys)} videos with both rgb+diff "
          f"(rgb={rgb_cache.name}, dif={diff_cache.name})")

    fr_rgb = load_npz(frontier_rgb)
    fr_dif = load_npz(frontier_diff)
    print(f"frontier cache: {len(fr_rgb)} rgb / {len(fr_dif)} diff "
          f"({frontier_rgb.name})")

    results = {"seeds": args.seeds, "heads": {}}
    gate_ok = True

    if "b1" in args.heads:
        print("\n-- B1: frozen SWAG + LR, RGB mean-pooled (no temporal branch) --")
        front_X = frontier_by_generator(fr_rgb, fr_dif, "rgb")
        front_X = {g: X for g, X in front_X.items() if g not in TRAIN_GENERATORS}
        per = run_pooled_head("b1", "rgb", rgb, dif, man, by_gen, front_X, args.seeds)
        summary = summarize(per)
        print(f"  B1 aggregate: frontier mean={summary['frontier_mean']:.4f}  "
              f"min={summary['frontier_min_mean']:.4f}  "
              f"worst={summary['worst_generator']}")
        if "tpr_at_5fpr_mean" in summary:
            print(f"  B1 TPR@5%FPR: mean={summary['tpr_at_5fpr_mean']:.4f}  "
                  f"min={summary['tpr_at_5fpr_min_mean']:.4f}  "
                  f"worst={summary['worst_generator_tpr']}")
        results["heads"]["b1"] = {"per_seed": per, "summary": summary}

    if "b2" in args.heads:
        print("\n-- B2: frozen SWAG + LR, both=RGB‖diff mean-pooled (served baseline) --")
        front_X = frontier_by_generator(fr_rgb, fr_dif, "both")
        front_X = {g: X for g, X in front_X.items() if g not in TRAIN_GENERATORS}
        print(f"  frontier generators ({len(front_X)}): {', '.join(sorted(front_X))}")
        per = run_pooled_head("b2", "both", rgb, dif, man, by_gen, front_X, args.seeds)
        summary = summarize(per)
        print(f"  B2 aggregate: frontier mean={summary['frontier_mean']:.4f}  "
              f"min={summary['frontier_min_mean']:.4f}  "
              f"worst={summary['worst_generator']}")
        if "tpr_at_5fpr_mean" in summary:
            print(f"  B2 TPR@5%FPR: mean={summary['tpr_at_5fpr_mean']:.4f}  "
                  f"min={summary['tpr_at_5fpr_min_mean']:.4f}  "
                  f"worst={summary['worst_generator_tpr']}")
        results["heads"]["b2"] = {"per_seed": per, "summary": summary}
        if args.gate:
            gate_ok = check_gate(summary)

    if "b3_d3" in args.heads:
        print("\n-- B3/D3: training-free std of 2nd-order L2 distances (Zheng et al.) --")
        print("  Why: tests whether hand-built temporal math on frozen features already")
        print("  beats B2; if yes, a learned transformer has a high bar; if no, learning")
        print("  may still help — which is what M1c asks next.")
        per = run_d3(rgb, man, by_gen, fr_rgb, args.seeds)
        summary = summarize(per)
        print(f"  B3/D3 aggregate: frontier mean={summary['frontier_mean']:.4f}  "
              f"min={summary['frontier_min_mean']:.4f}  "
              f"worst={summary['worst_generator']}")
        results["heads"]["b3_d3"] = {"per_seed": per, "summary": summary}

    if "b3_restrav" in args.heads:
        print("\n-- B3/ReStraV: distance+curvature stats → LR (Interno et al.) --")
        print("  Why: same geometry idea as D3 but with a tiny learned head; isolates")
        print("  'do trajectory features help' from 'do we need a sequence model'.")
        per = run_restrav(rgb, man, by_gen, fr_rgb, args.seeds)
        summary = summarize(per)
        print(f"  B3/ReStraV aggregate: frontier mean={summary['frontier_mean']:.4f}  "
              f"min={summary['frontier_min_mean']:.4f}  "
              f"worst={summary['worst_generator']}")
        results["heads"]["b3_restrav"] = {"per_seed": per, "summary": summary}

    use_diff = not args.no_diff
    learned_specs = {
        "m1a": ("M1a: mean-pool → MLP (capacity control; order destroyed)", use_diff),
        "m1b": ("M1b: attention pool, no positions (weighting without order)", use_diff),
        "m1c": ("M1c: 2-layer transformer + [CLS] + positions (DeCoF; order-aware)", use_diff),
        "m2": (
            "M2: He et al. CA fusion of mean-pooled RGB + diff (vs M1a concat)",
            True,
        ),
        "m2c": (
            "M2c: transformer global + mean diff local + CA fusion (proposal cand. 4)",
            True,
        ),
    }
    for name, (title, need_diff) in learned_specs.items():
        if name not in args.heads:
            continue
        print(f"\n-- {title} --")
        print(f"  device={DEVICE}  diff_branch={'yes' if need_diff else 'no'}")
        print("  Scramble: permute RGB frame order at test.")
        per, per_scr = run_m1(
            name, rgb, dif, man, by_gen, fr_rgb, fr_dif, args.seeds, use_diff=need_diff)
        summary = summarize(per)
        summary_scr = summarize(per_scr)
        print(f"  {name} aggregate: frontier mean={summary['frontier_mean']:.4f}  "
              f"min={summary['frontier_min_mean']:.4f}  "
              f"worst={summary['worst_generator']}")
        if "tpr_at_5fpr_mean" in summary:
            print(f"  {name} TPR@5%FPR: mean={summary['tpr_at_5fpr_mean']:.4f}  "
                  f"min={summary['tpr_at_5fpr_min_mean']:.4f}  "
                  f"worst={summary['worst_generator_tpr']}")
        print(f"  {name} scramble:   frontier mean={summary_scr['frontier_mean']:.4f}  "
              f"Δ(order−scrambled)={summary['frontier_mean'] - summary_scr['frontier_mean']:+.4f}")
        results["heads"][name] = {
            "per_seed": per, "summary": summary,
            "scramble": {"per_seed": per_scr, "summary": summary_scr},
            "use_diff": need_diff,
        }

    # Paired seed tests when both sides of a planned contrast are in this run.
    paired = []
    heads = results["heads"]
    if "m1a" in heads and "b2" in heads:
        paired.append(paired_seed_test(
            heads["m1a"]["per_seed"], heads["b2"]["per_seed"], "m1a", "b2"))
    if "m2" in heads and "m1a" in heads:
        paired.append(paired_seed_test(
            heads["m2"]["per_seed"], heads["m1a"]["per_seed"], "m2", "m1a"))
    if paired:
        results["paired_tests"] = paired
        print("\n-- paired seed tests (shared real-test caveat) --")
        for p in paired:
            print(f"  {p['a']}−{p['b']}: mean_Δ={p['mean_diff']:+.4f}  "
                  f"wins={p['n_a_wins']}/{len(p['seeds'])}  "
                  f"wilcoxon_p={p['wilcoxon_p']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"bakeoff_{args.tag}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n  wrote {out}")

    if args.gate and not gate_ok:
        raise SystemExit("B2 gate FAILED — fix data loading before adding temporal heads.")


if __name__ == "__main__":
    main()

