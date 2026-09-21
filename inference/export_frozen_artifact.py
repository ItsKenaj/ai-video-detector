#!/usr/bin/env python3
"""
Export a complete serving bundle for the frozen-encoder detector.

Builds what `web/backend/app/main.py` serves. It replaced `artifacts/resnet18_v1/` on 2026-08-04 —
a resnet18 whose **cross-generator performance was never measured at all** (D1's 0.8615 was
efficientnet_b0), and whose in-distribution 0.9551 is not a generalization number. The model
exported here is measured on 17 unseen frontier generators.

WHAT MAKES THIS A *SERVING* ARTIFACT RATHER THAN JUST WEIGHTS -- three things the old one lacked:

1. **A calibrator.** Raw scores are overconfident (ECE 0.042 in-distribution, 0.077 on frontier
   generators). Isotonic recalibration cuts frontier ECE to 0.052.
2. **A chosen threshold**, instead of a hardcoded `> 0.5`. `evaluate_videos.py:129` has always used
   0.5, which lands at an arbitrary false-positive rate. Here the threshold is chosen to hit a
   target FPR on real validation videos.
3. **The measured per-generator TPR table**, so the service can disclose what it actually does
   rather than a single number that describes none of its behaviour.

WHY THE MODEL IS FIT ON *TRAIN ONLY* AND NOT ON EVERYTHING:

Tempting to fit the shipped model on all 2389 videos for maximum data. But then the calibrator and
threshold -- which must come from data the model has not seen -- would have nowhere to live, and a
calibrator fitted on in-sample scores is worse than none at all (the model separates its own
training set perfectly, so it would learn that every score is correct). Keeping train/val/test
distinct means the shipped numbers are the *measured* ones from `operating_point.py`, not
optimistic re-estimates. Error bars showed performance is stable across splits, so the unused 40%
costs little.

4. **A canonical input profile.** The artifact records the encoding its threshold was derived on,
   and `predict_video_frozen.py` re-encodes every input to it before scoring. Without this the
   threshold is only valid for pristine input: re-encoding costs just 3.7 AUC points but 40 points
   of TPR at a fixed threshold, because it shifts the whole score distribution down. Uploads are
   always re-encoded by something, so an uncontrolled input encoding meant the shipped FPR/TPR
   described a case that essentially never occurs. See preprocessing/extract_canonical_features.py.

NO PICKLES. Coefficients go to npz and the isotonic fit is stored as its interpolation knots, so
the artifact has no version coupling to whatever sklearn produced it. Loading is `np.interp`.

Usage:
    python -m inference.export_frozen_artifact
    python -m inference.export_frozen_artifact --target-fpr 0.01 --out artifacts/frozen_swag_strict
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from training.cross_generator_experiment import load_manifest, get_videos_by_generator
from preprocessing.extract_canonical_features import PRESET, THREADS
from training.operating_point import three_way_split, vec

RGB_CACHE = Path("results/temporal_probe/features_seq_rgb.npz")
DIFF_CACHE = Path("results/temporal_probe/features_seq_diff_a10.npz")
FRONTIER_CACHE = Path("results/frontier_eval/features_frontier.npz")


def main():
    ap = argparse.ArgumentParser(description="Export the frozen-encoder serving artifact")
    ap.add_argument("--out", default="artifacts/frozen_swag_v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default="both", choices=("rgb", "both"))
    # 5% is a documented DEFAULT, not a recommendation. Falsely flagging a real video as
    # AI-generated is the more damaging error for a public tool, which argues for a lower FPR; but
    # at 1% the detector catches only ~26% of unwatermarked Sora 2. That trade is a product
    # decision -- it is exposed here so it stays visible and reversible rather than baked in.
    ap.add_argument("--target-fpr", type=float, default=0.05)
    # Caches and canonical profile travel together: the profile recorded in the manifest MUST be the
    # one the features were extracted at, or the threshold is derived on one encoding and applied to
    # another -- exactly the bug being fixed. Passing them as separate flags keeps that pairing
    # visible at the call site rather than hiding it in a default.
    ap.add_argument("--rgb-cache", default=str(RGB_CACHE))
    ap.add_argument("--diff-cache", default=str(DIFF_CACHE))
    ap.add_argument("--frontier-cache", default=str(FRONTIER_CACHE))
    ap.add_argument("--canonical-height", type=int, default=None)
    ap.add_argument("--canonical-bitrate", default=None)
    ap.add_argument("--canonical-crf", type=int, default=None)
    args = ap.parse_args()

    canonical = None
    if args.canonical_height:
        canonical = {"container": "mp4", "codec": "libx264", "height": args.canonical_height,
                     "bitrate": args.canonical_bitrate, "crf": args.canonical_crf,
                     "rate_control": "cbr" if args.canonical_bitrate else "crf",
                     # preset/threads are recorded because they change the OUTPUT BITS, not just
                     # the speed: threads>1 makes x264 nondeterministic and made 4% of clips flip
                     # verdict between two scorings of the same file. An artifact that did not pin
                     # these would not fully describe the encoding its threshold was derived at.
                     "preset": PRESET, "threads": THREADS,
                     "audio": "dropped", "fps": "source (not resampled)"}

    man = load_manifest()
    rgb = np.load(args.rgb_cache, allow_pickle=True)
    dif = np.load(args.diff_cache, allow_pickle=True)
    keys = [k for k in rgb.files if k in man and k in dif.files]
    by_gen = get_videos_by_generator({k: man[k] for k in keys})
    gens = sorted(g for g in by_gen if g != "real")
    tr, va, te = three_way_split(by_gen, args.seed)

    fit_vids = tr["real"] + [v for g in gens for v in tr[g]]
    X = np.stack([vec(rgb, dif, k, args.config) for k in fit_vids])
    y = np.array([man[k]["label"] for k in fit_vids])
    clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(X, y)
    score = lambda ks: clf.predict_proba(np.stack([vec(rgb, dif, k, args.config) for k in ks]))[:, 1]

    # --- calibrator and threshold, both from validation ---
    val_real, val_fake = score(va["real"]), np.concatenate([score(va[g]) for g in gens])
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        np.concatenate([val_real, val_fake]),
        np.concatenate([np.zeros(len(val_real)), np.ones(len(val_fake))]))
    # Threshold on the RAW score at the (1 - target_fpr) quantile of real validation scores.
    # Applied before calibration because isotonic is monotonic -- calibrating first and
    # thresholding after would give the identical decision, so this keeps the decision path simpler.
    threshold = float(np.quantile(val_real, 1.0 - args.target_fpr))

    # --- measure on test + frontier, for the manifest's disclosure block ---
    real_test = score(te["real"])
    realised_fpr = float((real_test > threshold).mean())

    per_gen = {}
    for g in gens:
        s = score(te[g])
        per_gen[g] = {"auc": float(roc_auc_score([1] * len(s) + [0] * len(real_test),
                                                 list(s) + list(real_test))),
                      "tpr_at_threshold": float((s > threshold).mean()),
                      "n_test": len(s), "in_training": True}

    front = np.load(args.frontier_cache, allow_pickle=True)
    fb = {}
    for k in front.files:
        fb.setdefault(Path(k).parent.name, []).append(front[k])
    dim = X.shape[1]
    for g, v in fb.items():
        V = np.stack(v)
        s = clf.predict_proba(V[:, :dim] if args.config == "rgb" else V)[:, 1]
        per_gen[g] = {"auc": float(roc_auc_score([1] * len(s) + [0] * len(real_test),
                                                 list(s) + list(real_test))),
                      "tpr_at_threshold": float((s > threshold).mean()),
                      "n_test": len(s), "in_training": False}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "logreg.npz", coef=clf.coef_, intercept=clf.intercept_)
    # Isotonic stored as interpolation knots -> reloadable with np.interp, no sklearn dependency
    # and no pickle. See load_calibrator() in inference/predict_video_frozen.py.
    np.savez(out / "calibrator.npz", x=iso.X_thresholds_, y=iso.y_thresholds_)

    unseen = [v["tpr_at_threshold"] for v in per_gen.values() if not v["in_training"]]
    manifest = {
        "artifact_name": Path(args.out).name,
        "model": "frozen ViT-B/16 SWAG + logistic regression",
        "encoder": "vit_b_16_swag",
        "encoder_weights": "torchvision ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1",
        "config": args.config,
        "feature_dim": int(dim),
        "seq_len": 8, "target_fps": 8.0,
        "diff_alpha": 10.0 if args.config == "both" else None,
        "aggregation": "mean-pool frozen features over 8 contiguous frames, then logistic regression",
        "calibrator": "isotonic, fit on validation",
        # Read by FrozenDetector at serving time; absent means "score the input as supplied".
        "canonical_profile": canonical,
        "feature_caches": {"rgb": args.rgb_cache, "diff": args.diff_cache,
                           "frontier": args.frontier_cache},
        "threshold": threshold,
        "target_fpr": args.target_fpr,
        "realised_fpr_on_test": realised_fpr,
        "seed": args.seed,
        "n_train_videos": len(fit_vids),
        "created": datetime.now(timezone.utc).isoformat(),
        "per_generator": per_gen,
        "summary": {
            "frontier_generators_evaluated": len(unseen),
            "frontier_tpr_mean": float(np.mean(unseen)),
            "frontier_tpr_min": float(min(unseen)),
        },
        # Displayed by the service. Every claim here is measured; see HANDOFF.md.
        "known_limitations": [
            "Performance on a generator outside those measured is NOT predictable from these "
            "numbers. Detectability is pairwise: a generator with no close relative in training "
            "can score near chance (Latte scored 0.53-0.66 until its own data was included).",
            f"At the shipped threshold ({args.target_fpr:.0%} target false-positive rate), "
            f"detection ranges from {min(unseen):.0%} to {max(unseen):.0%} across the 17 unseen "
            "frontier generators tested. The weakest is unwatermarked Sora 2.",
            "Confidence is calibrated on generators seen in training. On unseen generators "
            "calibration error is roughly 2.4x higher, and when the model is wrong it is still "
            "about 60% confident. Treat the confidence band as indicative, not as a probability.",
            "A real video wrongly flagged as AI-generated is the more damaging error; the "
            f"threshold targets a {args.target_fpr:.0%} false-positive rate and realised "
            f"{realised_fpr:.1%} on held-out real video.",
        ],
    }
    if canonical:
        # Measured in training/compression_robustness.py --pre-mangle. Stated as a limitation rather
        # than fixed, because the failure is in the SAFE direction: across every compression level
        # tested the real-video false-positive rate stayed at or below target (0.027-0.073), so
        # compression makes the detector miss AI video rather than falsely accuse real video.
        manifest["known_limitations"].append(
            "Video that was already compressed before upload is detected LESS often. Detection "
            "falls from 76% on pristine video to about 63% after a high-quality re-encode and 48% "
            "after an aggressive one. Re-encoding cannot be undone by our own re-encoding. "
            "Importantly the false-positive rate does NOT rise with compression, so the effect is "
            "missed AI video, not real video wrongly flagged. Most video downloaded from a social "
            "platform has already been re-encoded.")
        manifest["known_limitations"].append(
            "Uploaded video is re-encoded to a fixed profile "
            f"({canonical['height']}p, "
            f"{canonical['bitrate'] + ' CBR' if canonical['bitrate'] else 'CRF ' + str(canonical['crf'])}) "
            "before scoring. This is what makes the false-positive rate above valid for real "
            "uploads, whose original encoding is unknown: a threshold is only meaningful at the "
            "encoding it was derived on, and re-encoding shifts scores enough to move detection by "
            "40 points at a fixed threshold. Measured cost of the re-encode itself is 0.1 AUC "
            "points on average, and it improves the worst-case generator.")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"config={args.config}  fit on {len(fit_vids)} videos  dim={dim}")
    print(f"canonical profile: {canonical or 'NONE (input scored as supplied)'}")
    print(f"threshold={threshold:.4f}  target FPR={args.target_fpr:.0%}  "
          f"realised on test={realised_fpr:.2%}")
    print(f"frontier TPR: mean {np.mean(unseen):.3f}  min {min(unseen):.3f}  "
          f"over {len(unseen)} unseen generators")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
