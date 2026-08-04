#!/usr/bin/env python3
"""
Fit and PERSIST a frozen-encoder detector.

Why this script exists: every frozen-feature result in phase 4 (the probes, Step F, the fusion
test) fits a logistic regression, reads a number off it, and throws the model away. Nothing has
ever been saved. That is fine for measurement and useless for anything else — it means the best
model we have measured (frozen ViT-SWAG, cross-generator mean 0.9456-0.9610 depending on
configuration) cannot be run on a new video at all.

This is the prerequisite for both remaining ship-blockers:
  - evaluating on frontier generators (Sora / Veo 3 / Kling), which needs a scorer for new data;
  - replacing the stale serving artifact (`artifacts/resnet18_v1/`, a resnet18 whose
    cross-generator performance has never been measured).

Unlike the probes, this fits on **all 16 generators** — there is no held-out generator, because
this is the deployable model rather than a generalization estimate. Its expected performance on an
unseen generator is the LOGO number from the probes, NOT anything measurable from this fit.

Configurations, from `results/temporal_probe/` (16-fold leave-one-generator-out):

    rgb    video-level mean-pooled RGB          mean 0.9514  std 0.0468  min 0.8216
    both   video-level [RGB || inter-frame diff] mean 0.9610  std 0.0540  min 0.8040

`both` wins on the mean (+0.96, p=0.018) and loses on the floor, regressing exactly Veo and Latte.
Which matters depends on whether you are optimizing the average case or the worst case; for
shipping, the floor is the relevant number, so `rgb` is the default here. Keep both available —
the frontier-generator eval should report both rather than assume.

Usage:
    python -m training.fit_frozen_model --config rgb
    python -m training.fit_frozen_model --config both
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from training.cross_generator_experiment import load_manifest

RGB_CACHE = Path("results/temporal_probe/features_seq_rgb.npz")
DIFF_CACHE = Path("results/temporal_probe/features_seq_diff_a10.npz")
CONFIGS = ("rgb", "both")


def build_matrix(config):
    """Video-level feature matrix: one mean-pooled vector per video.

    Mean-pooling to video level (rather than the frame-level LR the probes used) is what allows the
    RGB and diff branches to be concatenated at all — a video has 8 RGB frames but only 7
    differences, so they cannot be stacked per-frame. The `rgb` config uses the same video-level
    aggregation for consistency, which is also why its number here (0.9514) differs slightly from
    the frame-level probe's (0.9456).
    """
    man = load_manifest()
    rgb = np.load(RGB_CACHE, allow_pickle=True)
    dif = np.load(DIFF_CACHE, allow_pickle=True) if config == "both" else None

    keys = [k for k in rgb.files if k in man and (dif is None or k in dif.files)]
    # sorted() so the row order is deterministic across runs -- the fit is order-independent, but a
    # stable order makes any future per-video diffing of two artifacts meaningful.
    X, y, vids = [], [], []
    for k in sorted(keys):
        # Mean over the 8 frames. Matches how every phase-4 number was computed (video-level score
        # = mean of per-frame outputs), so the persisted model inherits those measurements.
        v = rgb[k].mean(0)
        if dif is not None:
            # RGB first, diff second -- predict_video_frozen relies on this order to slice the
            # rgb half out of a combined cache. Do not reorder.
            v = np.concatenate([v, dif[k].mean(0)])
        X.append(v)
        y.append(man[k]["label"])
        vids.append(k)
    return np.stack(X), np.array(y), vids


def main():
    ap = argparse.ArgumentParser(description="Fit and persist a frozen-encoder detector")
    ap.add_argument("--config", default="rgb", choices=CONFIGS)
    ap.add_argument("--out", default=None, help="artifact dir (default artifacts/frozen_swag_<config>)")
    args = ap.parse_args()

    X, y, vids = build_matrix(args.config)
    print(f"config={args.config}  videos={len(vids)}  dim={X.shape[1]}  "
          f"real={int((y == 0).sum())}  synthetic={int((y == 1).sum())}")

    # class_weight balanced matches every phase-4 frozen-feature fit, so the persisted model is the
    # same estimator the reported numbers came from.
    clf = LogisticRegression(max_iter=5000, class_weight="balanced")
    clf.fit(X, y)
    print(f"train accuracy = {clf.score(X, y):.4f}  (in-sample, NOT a generalization estimate)")

    out = Path(args.out or f"artifacts/frozen_swag_{args.config}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "logreg.npz", coef=clf.coef_, intercept=clf.intercept_, classes=clf.classes_)

    manifest = {
        "model": "frozen-encoder + logistic regression",
        "encoder": "vit_b_16_swag",
        "encoder_weights": "torchvision ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1",
        "config": args.config,
        "feature_dim": int(X.shape[1]),
        "seq_len": 8,
        "target_fps": 8.0,
        "diff_alpha": 10.0 if args.config == "both" else None,
        "aggregation": "mean-pool frozen features over frames, then logistic regression",
        "n_train_videos": len(vids),
        "trained_on_all_generators": True,
        "created": datetime.now(timezone.utc).isoformat(),
        # Measured elsewhere, recorded here so nobody reads the in-sample accuracy as performance.
        "cross_generator_logo": {"rgb": {"mean": 0.9514, "std": 0.0468, "min": 0.8216},
                                 "both": {"mean": 0.9610, "std": 0.0540, "min": 0.8040}}[args.config],
        "caveat": ("Cross-generator numbers are 16-fold leave-one-generator-out on the 16 training "
                   "generators. Performance on a generator outside those 16 is NOT predictable "
                   "from them -- see Latte in HANDOFF.md."),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out}/logreg.npz and {out}/manifest.json")


if __name__ == "__main__":
    main()
