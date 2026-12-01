#!/usr/bin/env python3
"""
Ingredient probe 3 — do INTER-frame residuals carry generator-agnostic signal?

Why this exists instead of building He et al.'s two-branch model directly. Both leading temporal
methods rest on the same premise:

  - He et al. 2024 (arXiv:2405.04133): a frame predictor trained only on real video has small
    prediction error on real video and large error on generated video.
  - MPF-Net 2026 (arXiv:2601.21408): because a generator's decoder is frozen at inference, its
    Jacobian is a fixed basis, so `dI_t = D(z_t + dz) - D(z_t) ~ J_D(z_t)dz` is *structured*.
    Real residuals are `T(theta,I) + eta_phys + R_motion` — sensor noise, jitter, subject motion
    — i.e. high-entropy. AI = structured residuals, real = chaotic residuals.

Both need a full architecture (a pretrained frame predictor, or a LoRA-adapted VFM) before they
produce a number. This probe extracts the shared premise and tests it for the cost of one feature
pass, using the harness that already works: frozen ViT-SWAG + logistic regression + 16-fold
leave-one-generator-out. Every cheap probe in phase 4 has out-earned the expensive plan it
preceded (frozen encoders beat the whole trained pipeline; the FFT/residual channels turned out
inert cross-generator) — this applies the same discipline before funding a two-branch build.

**Two arms, because one would be uninterpretable.** `data/features_seq/` samples 8 *contiguous*
frames, while the cached `features_*.npz` used ~30 *strided* frames across the whole clip. So a
raw diff-vs-cache comparison would confound the differencing with the sampling change:

    seq_rgb   8 contiguous frames, plain RGB      <- CONTROL, isolates the sampling change
    seq_diff  7 adjacent-frame differences        <- the temporal arm

Only `seq_diff - seq_rgb` is a clean read on what differencing itself buys.

**Pre-committed interpretation of a null result** (stated before running, so it cannot be
rationalised afterwards): MPF-Net's authors warn that MPF efficacy "is highly correlated with the
video's frame rate (FPS) and generation quality." Our short generators run at 7-8 fps. So
`seq_diff ~ chance` is genuinely ambiguous between "inter-frame residuals carry no
generator-agnostic signal" and "our clips are too low-fps to carry it," and must NOT be reported
as a clean refutation of the temporal hypothesis. A per-generator split by source fps (recorded in
`data/features_seq/sequence_manifest.json`) is the follow-up that would separate them.

Representation note: MPF-Net contrast-enhances the difference as `Clamp(alpha*Diff, 0, 255)`,
which rectifies negative changes to zero. We keep the sign — `Clamp(alpha*Diff + 128, 0, 255)` —
because discarding the sign throws away half the residual structure the theory is about. Deviation
from the paper is deliberate and flagged; `--alpha` exposes the amplification.

Usage:
    python -m training.temporal_residual_probe --arm seq_rgb
    python -m training.temporal_residual_probe --arm seq_diff
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from training.cross_generator_experiment import load_manifest, get_videos_by_generator
from training.frozen_encoder_probe import build_encoder, DEVICE
from training.transfer_matrix_experiment import split_videos

SEQ_ROOT = Path("data/features_seq")
OUT_DIR = Path("results/temporal_probe")
ARMS = ("seq_rgb", "seq_diff")


def seq_videos(manifest, seq_root: Path = SEQ_ROOT):
    """Sequence-manifest videos mapped onto the main manifest's keys.

    Sequence dumps mirror `data/features/` under `.../frames/...`, whether the root is
    `data/features_seq` or `data/features_seq_l16`. Map via the `/frames/` suffix so an
    `_l16` suffix cannot produce `data/features_l16/...`.
    """
    seq = json.loads((seq_root / "sequence_manifest.json").read_text())["videos"]
    out = {}
    for seq_path in sorted(seq):
        idx = seq_path.find("/frames/")
        if idx < 0:
            continue
        key = "data/features" + seq_path[idx:]
        if key in manifest:
            out[key] = seq_path
    return out


def frames_of(seq_path):
    return sorted(Path(seq_path).glob("frame_*.jpg"))


def build_inputs(seq_path, arm, alpha):
    """Return the list of PIL images this arm feeds to the frozen encoder."""
    imgs = [Image.open(f).convert("RGB") for f in frames_of(seq_path)]
    if arm == "seq_rgb":
        return imgs
    # float32 before subtracting: uint8 arithmetic would wrap around on negative differences
    # (250 - 5 = 245, but 5 - 250 = 11), silently turning "got darker" into "got much brighter".
    arrs = [np.asarray(im, dtype=np.float32) for im in imgs]
    out = []
    for a, b in zip(arrs, arrs[1:]):
        # +128 re-centres so the sign survives: 128 = no change, >128 brighter, <128 darker.
        # MPF-Net's literal Clamp(alpha*Diff, 0, 255) rectifies negatives to zero and throws away
        # half the residual structure the decoder-Jacobian argument is actually about.
        # alpha amplifies because the interesting differences are sub-perceptual -- without it,
        # a 1-2 level change would quantise to the same JPEG bucket as no change at all.
        d = np.clip(alpha * (b - a) + 128.0, 0, 255).astype(np.uint8)
        out.append(Image.fromarray(d))
    # N frames yield N-1 differences, which is why this arm cannot be concatenated per-frame with
    # seq_rgb -- the fusion test in HANDOFF.md mean-pools to video level to get around that.
    return out


def extract(arm, vid_paths, cache_path, alpha, batch_size=32):
    """Extract and cache one [n_inputs, 768] frozen-feature matrix per video."""
    if cache_path.exists():
        print(f"[cache] loading {cache_path.name}")
        d = np.load(cache_path, allow_pickle=True)
        return {k: d[k] for k in d.files}

    model, tf, _ = build_encoder("vit_b_16_swag")
    feats = {}
    for key, seq_path in tqdm(sorted(vid_paths.items()), desc=f"extract[{arm}]", ncols=80):
        imgs = build_inputs(seq_path, arm, alpha)
        if not imgs:
            continue
        out = []
        for i in range(0, len(imgs), batch_size):
            batch = torch.stack([tf(im) for im in imgs[i:i + batch_size]])
            with torch.no_grad():
                out.append(model(batch.to(DEVICE)).cpu().numpy())
        feats[key] = np.concatenate(out).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **feats)
    print(f"[cache] wrote {cache_path} ({len(feats)} videos)")
    return feats


def main():
    ap = argparse.ArgumentParser(description="Inter-frame residual probe (frozen ViT-SWAG + LR)")
    ap.add_argument("--arm", default="seq_diff", choices=ARMS)
    ap.add_argument("--alpha", type=float, default=10.0, help="difference amplification factor")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seq-root", type=Path, default=SEQ_ROOT,
                    help="frame dump root (data/features_seq_l16 for the L=16 ablation)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR,
                    help="npz cache directory (results/temporal_probe_l16 for L=16)")
    ap.add_argument("--extract-only", action="store_true",
                    help="write the feature cache and exit (skip LOGO probe)")
    args = ap.parse_args()

    manifest = load_manifest()
    vid_paths = seq_videos(manifest, args.seq_root)
    tag = args.arm if args.arm == "seq_rgb" else f"{args.arm}_a{args.alpha:g}"
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    feats = extract(args.arm, vid_paths, out_dir / f"features_{tag}.npz", args.alpha)
    if args.extract_only:
        print(f"extract-only: {len(feats)} videos -> {out_dir / f'features_{tag}.npz'}")
        return

    by_gen = get_videos_by_generator({k: manifest[k] for k in feats})
    gens = sorted(g for g in by_gen if g != "real")
    # Same fixed-split machinery as Step F, so this arm's LOGO mean is directly comparable to the
    # transfer matrix's 0.9342 rather than to D1's differently-sampled folds.
    train, test = split_videos(by_gen, feats, args.seed)
    real_train, real_test = train["real"], test["real"]
    print(f"arm={args.arm}  alpha={args.alpha}  videos={len(feats)}  "
          f"real {len(real_train)}/{len(real_test)}  gens={len(gens)}\n")

    results = {}
    for held_out in gens:
        train_vids = real_train + [v for g in gens if g != held_out for v in train[g]]
        X = np.concatenate([feats[v] for v in train_vids])
        y = np.concatenate([np.full(len(feats[v]), manifest[v]["label"]) for v in train_vids])
        clf = LogisticRegression(max_iter=2000, C=args.C, n_jobs=-1, class_weight="balanced")
        clf.fit(X, y)

        vids = test[held_out] + real_test
        scores = [float(clf.predict_proba(feats[v])[:, 1].mean()) for v in vids]
        labels = [manifest[v]["label"] for v in vids]
        auc = float(roc_auc_score(labels, scores))
        results[held_out] = auc
        print(f"  {held_out:24s} AUC={auc:.4f}")

    aucs = list(results.values())
    payload = {"experiment": "temporal-residual-probe", "arm": args.arm, "alpha": args.alpha,
               "seed": args.seed, "C": args.C, "encoder": "vit_b_16_swag",
               "n_videos": len(feats), "per_generator": results,
               "mean_auc": float(np.mean(aucs)), "median_auc": float(np.median(aucs)),
               "std_auc": float(np.std(aucs))}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"probe_{tag}_seed{args.seed}.json").write_text(json.dumps(payload, indent=2))

    print(f"\n  MEAN AUC = {payload['mean_auc']:.4f}   median = {payload['median_auc']:.4f}   "
          f"std = {payload['std_auc']:.4f}")
    print("  reference: Step F LOGO on 30 strided RGB frames = 0.9342")


if __name__ == "__main__":
    main()
