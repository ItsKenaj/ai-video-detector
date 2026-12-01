#!/usr/bin/env python3
"""
Minimal V-PVP *claim* probe on frozen SWAG patch tokens.

WHY
---
Our bake-off mean-pools CLS vectors over time. V-PVP (arXiv:2607.15321) argues
the forensic signal lives in per-patch velocities
    v_t^(p) = z_{t+1}^(p) - z_t^(p)
and that CLS/GAP erase inter-patch structure and dilute |v|. This script tests
that claim without reimplementing the paper's gated dual stream:

  1. Expose SWAG patch tokens (not CLS) for the locked L=8 windows.
  2. Hand-craft a small velocity-summary vector per video.
  3. Fit logistic regression under the same 5-seed three-way split as B2.
  4. Compare frontier mean/min AUC to locked SWAG B2 (0.9549 / 0.8614).

If this loses or ties B2, CLS collapse is not obviously the remaining lever on
this backbone; full V-PVP stays future work. If it wins, the claim is supported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from inference.encoder import DEVICE, build_encoder
from training.cross_generator_experiment import load_manifest, get_videos_by_generator
from training.operating_point import three_way_split, threshold_at_fpr
from training.temporal_head import (
    TRAIN_GENERATORS,
    DEFAULT_SEEDS,
    TARGET_FPR,
    summarize,
)
from training.temporal_residual_probe import seq_videos, frames_of

SEQ_ROOT = Path("data/features_seq")
FRONTIER_VIDEOS = Path("data/eval_frontier/videos")
OUT_DIR = Path("results/patch_probe")
CACHE = OUT_DIR / "velocity_stats.npz"
FRONTIER_CACHE = OUT_DIR / "frontier_velocity_stats.npz"


class PatchTokenViT(nn.Module):
    """Wrap torchvision ViT so forward returns patch tokens [B, P, D], not CLS."""

    def __init__(self, vit: nn.Module):
        super().__init__()
        self.vit = vit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mirror torchvision.models.vision_transformer.VisionTransformer.forward
        # but keep all non-CLS tokens after the encoder.
        vit = self.vit
        x = vit._process_input(x)
        n = x.shape[0]
        batch_class_token = vit.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = vit.encoder(x)
        # Drop CLS -> [B, P, D]
        return x[:, 1:, :]


def build_patch_encoder():
    model, tf, dim = build_encoder("vit_b_16_swag")
    # build_encoder already set heads=Identity and froze params; wrap for patches.
    return PatchTokenViT(model).to(DEVICE).eval(), tf, dim


def velocity_summary(tokens: np.ndarray) -> np.ndarray:
    """tokens: [T, P, D] -> fixed-length hand-crafted vector.

    Features (intentionally simple; this is a claim probe, not V-PVP):
      - mean / std of ||v_t^p|| over all t,p
      - mean / std of per-frame mean ||v|| (temporal fluctuation of magnitude)
      - mean spectral condition number of V_t = [v_t^1; ...; v_t^P] (P x D),
        truncated SVD via largest/smallest singular values (capped)
      - mean CLS-free GAP velocity magnitude (for contrast with CLS path)
    """
    t, p, d = tokens.shape
    if t < 2:
        return np.zeros(8, dtype=np.float32)
    v = tokens[1:] - tokens[:-1]  # [T-1, P, D]
    norms = np.linalg.norm(v, axis=-1)  # [T-1, P]
    per_frame_mean = norms.mean(axis=1)
    # GAP then temporal diff magnitude (the collapse V-PVP criticizes)
    gap = tokens.mean(axis=1)  # [T, D]
    gap_v = np.linalg.norm(gap[1:] - gap[:-1], axis=-1)

    conds = []
    for ti in range(v.shape[0]):
        mat = v[ti]  # [P, D]
        # economy SVD; condition of velocity matrix
        s = np.linalg.svd(mat, compute_uv=False)
        s = s[s > 1e-8]
        if len(s) < 2:
            conds.append(1.0)
        else:
            conds.append(float(s[0] / s[-1]))
    conds = np.asarray(conds, dtype=np.float64)
    # Cap extreme condition numbers so LR isn't dominated by a few frames.
    conds = np.clip(conds, 1.0, 1e4)

    feat = np.array([
        norms.mean(),
        norms.std(),
        per_frame_mean.mean(),
        per_frame_mean.std(),
        gap_v.mean(),
        gap_v.std(),
        conds.mean(),
        conds.std(),
    ], dtype=np.float32)
    return feat


@torch.no_grad()
def encode_dir(patch_model, tf, frame_dir: Path, batch_size: int = 8) -> np.ndarray:
    imgs = [Image.open(f).convert("RGB") for f in frames_of(str(frame_dir))]
    if not imgs:
        raise ValueError(f"no frames in {frame_dir}")
    tokens = []
    for i in range(0, len(imgs), batch_size):
        batch = torch.stack([tf(im) for im in imgs[i:i + batch_size]]).to(DEVICE)
        tokens.append(patch_model(batch).cpu().numpy())
    return np.concatenate(tokens, axis=0).astype(np.float32)  # [T, P, D]


def extract_stats(vid_paths: dict[str, str], cache: Path, limit: int | None = None):
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}

    patch_model, tf, _ = build_patch_encoder()
    items = sorted(vid_paths.items())
    if limit is not None:
        items = items[:limit]
    feats = {}
    for key, seq_path in tqdm(items, desc="patch-velocity", ncols=80):
        tok = encode_dir(patch_model, tf, Path(seq_path))
        feats[key] = velocity_summary(tok)

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **feats)
    print(f"wrote {cache} ({len(feats)} videos)")
    return feats


def extract_frontier(cache: Path, limit: int | None = None):
    """On-the-fly L=8 dump from frontier mp4s -> velocity stats (no JPEG tree)."""
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}

    from preprocessing.extract_sequences import plan_video, extract_one
    import random
    import tempfile
    import shutil

    patch_model, tf, _ = build_patch_encoder()
    clips = sorted(FRONTIER_VIDEOS.rglob("*.mp4"))
    if limit is not None:
        clips = clips[:limit]
    feats = {}
    skipped = 0
    for vp in tqdm(clips, desc="frontier-patch", ncols=80):
        plan = plan_video(vp, 8, 8.0)
        if plan is None:
            skipped += 1
            continue
        tmp = Path(tempfile.mkdtemp(prefix="patch_fr_"))
        try:
            if extract_one(vp, tmp, plan, 8, random.Random(42)) is None:
                skipped += 1
                continue
            tok = encode_dir(patch_model, tf, tmp)
            feats[str(vp)] = velocity_summary(tok)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **feats)
    print(f"wrote {cache} ({len(feats)} clips, skipped={skipped})")
    return feats


def frontier_by_gen(feats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, list] = {}
    for k, v in feats.items():
        gen = Path(k).parent.name
        if gen in TRAIN_GENERATORS:
            continue
        out.setdefault(gen, []).append(v)
    return {g: np.stack(vs) for g, vs in out.items()}


def run_probe(indist, man, by_gen, front, seeds):
    gens = sorted(g for g in by_gen if g != "real")
    per_seed = []
    for seed in seeds:
        tr, va, te = three_way_split(by_gen, seed)
        fit_vids = tr["real"] + [v for g in gens for v in tr[g]]
        fit_vids = [v for v in fit_vids if v in indist]
        X = np.stack([indist[v] for v in fit_vids])
        y = np.array([man[v]["label"] for v in fit_vids])
        clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(X, y)

        real_val = [v for v in va["real"] if v in indist]
        real_te = [v for v in te["real"] if v in indist]
        real_val_s = clf.predict_proba(np.stack([indist[v] for v in real_val]))[:, 1]
        real_te_s = clf.predict_proba(np.stack([indist[v] for v in real_te]))[:, 1]
        thresh = threshold_at_fpr(real_val_s, TARGET_FPR)

        aucs, tprs = {}, {}
        for g, Xg in front.items():
            s = clf.predict_proba(Xg)[:, 1]
            labels = [1] * len(s) + [0] * len(real_te_s)
            aucs[g] = float(roc_auc_score(labels, list(s) + list(real_te_s)))
            tprs[g] = float((s > thresh).mean())
        per_seed.append({
            "seed": seed, "auc": aucs, "tpr_at_5fpr": tprs,
            "threshold_5fpr": thresh,
            "realised_fpr_test": float((real_te_s > thresh).mean()),
        })
        print(f"  [patch_vel] seed={seed}: mean={np.mean(list(aucs.values())):.4f}  "
              f"min={np.min(list(aucs.values())):.4f}  "
              f"TPR@5%FPR mean={np.mean(list(tprs.values())):.4f}")
    return per_seed


def main():
    ap = argparse.ArgumentParser(description="Minimal patch-velocity probe (V-PVP claim)")
    ap.add_argument("--limit", type=int, default=None, help="debug: cap videos")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = ap.parse_args()

    man = load_manifest()
    vid_paths = seq_videos(man, SEQ_ROOT)
    indist = extract_stats(vid_paths, CACHE, args.limit)
    front_feats = extract_frontier(FRONTIER_CACHE, args.limit)
    front = frontier_by_gen(front_feats)

    keys = [k for k in indist if k in man]
    by_gen = get_videos_by_generator({k: man[k] for k in keys})
    print(f"indist={len(keys)}  frontier_gens={len(front)}")

    per = run_probe(indist, man, by_gen, front, args.seeds)
    summary = summarize(per)
    payload = {
        "experiment": "patch_velocity_probe",
        "reference_b2": {"frontier_mean": 0.9549, "frontier_min_mean": 0.8614},
        "per_seed": per,
        "summary": summary,
        "note": "hand-crafted patch-velocity stats on SWAG tokens; not full V-PVP",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "probe_results.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\npatch-velocity aggregate: mean={summary['frontier_mean']:.4f}  "
          f"min={summary['frontier_min_mean']:.4f}  worst={summary['worst_generator']}")
    if "tpr_at_5fpr_mean" in summary:
        print(f"TPR@5%FPR: mean={summary['tpr_at_5fpr_mean']:.4f}  "
              f"min={summary['tpr_at_5fpr_min_mean']:.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
