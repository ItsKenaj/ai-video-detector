#!/usr/bin/env python3
"""
Step F — the 16x16 generator transfer matrix.

The question (user, 2026-08-03): "which combination of training data leads to the best
performance on each generator." Exhaustive subset search is 2^16 and unnecessary: D0 showed the
dominant structure is *pairwise lineage proximity*, not a combinatorial interaction. So the
efficient form is the pairwise matrix — train on generator A alone, evaluate on every generator B
— from which any subset's expected performance can be estimated to first order.

Why this is nearly free: `results/frozen_probe/features_vit_b_16_swag.npz` is already cached
(2393 videos x [n_frames, 768]), so each cell is a logistic-regression fit measured in seconds
rather than a training run measured in hours. That is a concrete payoff from the frozen-encoder
result beyond raw accuracy.

Three design decisions that differ from D1 / frozen_encoder_probe.py, each deliberate:

1. **One fixed real train/test split across every cell**, not D1's per-fold resampling. The value
   of a matrix is internal comparison between cells, and per-cell real subsets would make columns
   incomparable to each other. Cost: these numbers are NOT 1:1 comparable to D1's 0.8615 or the
   probe's 0.9392, which used per-fold real sampling. The `logo` baseline below is the in-matrix
   equivalent to compare against instead.

2. **Every generator is split 2/3 train / 1/3 test, including on the off-diagonal.** The obvious
   alternative — train on all 75 of A, test on all 75 of B, and special-case the diagonal — makes
   the diagonal train-on-test (reads ~1.0) or makes it the only cell with a different test size.
   Splitting uniformly means all 256 cells are train/test disjoint AND share an identical test set
   per column, so the diagonal is honest and every cell is directly comparable.

3. **`class_weight="balanced"`.** Training on one generator alone is severely frame-imbalanced:
   Text2VideoZero contributes ~50 frames against ~22k real training frames (0.2% positives). The
   cached frame counts per generator span 75 to 1950 — see the frame-count confound in HANDOFF.md
   — so an unweighted fit would be dominated by the real class and would additionally make rows
   incomparable to each other purely as a function of clip length. Exposed as `--no-class-weight`
   so the choice stays measurable rather than assumed.

Reading the output:
  - **row mean (excl. diagonal)** = how well training on A transfers *outward*.
  - **column mean (excl. diagonal)** = how detectable B is from generators other than itself.
    This is the diagnostic column. A generator whose diagonal is high but whose column is at
    chance is not "hard" — it is *shared with nothing*, which is the structural condition the
    frontier generators (Sora, Veo 3, Kling) will be in.
  - **logo** = trained on all 15 others (leave-one-generator-out), the realistic upper bound for
    "detectable without having seen it."
  - **all** = trained on all 16 including B, the in-distribution reference.

Usage:
    python -m training.transfer_matrix_experiment
    python -m training.transfer_matrix_experiment --encoder vit_b_16_swag --seed 42
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from training.cross_generator_experiment import load_manifest, get_videos_by_generator
from training.frozen_encoder_probe import ENCODERS

FEATURE_DIR = Path("results/frozen_probe")
OUT_DIR = Path("results/transfer_matrix")


def load_features(encoder):
    """Load the cached frozen-encoder features. This script never extracts — the cache is a
    prerequisite, because the whole point of Step F is that it costs no GPU time."""
    path = FEATURE_DIR / f"features_{encoder}.npz"
    if not path.exists():
        raise SystemExit(
            f"Missing feature cache {path}.\n"
            f"Build it first:  python -m training.frozen_encoder_probe --encoder {encoder}"
        )
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def split_videos(by_gen, feats, seed):
    """Deterministic 2/3 train / 1/3 test split within every generator and within real.

    Sorted-then-shuffled so the split is reproducible independent of dict ordering, mirroring the
    determinism discipline in cross_generator_experiment.py (whose fold seeds derive from sorted
    generator position rather than hash(), which Python salts per process).
    """
    rng = random.Random(seed)
    train, test = {}, {}
    for group, vids in by_gen.items():
        avail = sorted(v for v in vids if v in feats)
        rng.shuffle(avail)
        n_test = len(avail) // 3
        test[group] = avail[:n_test]
        train[group] = avail[n_test:]
    return train, test


def stack(vids, feats, manifest):
    """Frame-level design matrix and labels for a list of videos."""
    X = [feats[v] for v in vids]
    y = [np.full(len(feats[v]), manifest[v]["label"]) for v in vids]
    return np.concatenate(X), np.concatenate(y)


def fit(train_vids, feats, manifest, C, balanced):
    X, y = stack(train_vids, feats, manifest)
    clf = LogisticRegression(
        max_iter=2000, C=C, n_jobs=-1,
        class_weight="balanced" if balanced else None,
    )
    clf.fit(X, y)
    return clf


def score_column(clf, gen_test, real_test, feats, manifest):
    """Video-level AUC for one held-out generator against the shared real test set.

    Video score = mean of per-frame probabilities, the same aggregation used by
    evaluate_videos.py and frozen_encoder_probe.py.
    """
    vids = gen_test + real_test
    scores = [float(clf.predict_proba(feats[v])[:, 1].mean()) for v in vids]
    labels = [manifest[v]["label"] for v in vids]
    return float(roc_auc_score(labels, scores))


def main():
    ap = argparse.ArgumentParser(description="Step F — 16x16 generator transfer matrix")
    ap.add_argument("--encoder", default="vit_b_16_swag", choices=ENCODERS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--no-class-weight", action="store_true",
                    help="fit unweighted; see design note 3 in the module docstring")
    args = ap.parse_args()
    balanced = not args.no_class_weight

    manifest = load_manifest()
    feats = load_features(args.encoder)
    by_gen = get_videos_by_generator(manifest)
    gens = sorted(g for g in by_gen if g != "real")

    train, test = split_videos(by_gen, feats, args.seed)
    real_train, real_test = train["real"], test["real"]
    print(f"encoder={args.encoder}  seed={args.seed}  C={args.C}  balanced={balanced}")
    print(f"real: {len(real_train)} train / {len(real_test)} test videos")
    print(f"generators: {len(gens)}, each {len(train[gens[0]])} train / {len(test[gens[0]])} test\n")

    matrix = {}

    # --- the matrix proper: one fit per training generator, evaluated against every column ---
    # 16 fits, not 256: the classifier depends only on the TRAINING generator, so each row's model
    # is reused across all 16 columns. That is what makes the whole matrix a ~40s job.
    for a in gens:
        clf = fit(real_train + train[a], feats, manifest, args.C, balanced)
        row = {b: score_column(clf, test[b], real_test, feats, manifest) for b in gens}
        matrix[a] = row
        # Exclude the diagonal from the row mean -- including it would mix "transfers to others"
        # with "detects itself", and the diagonal is ~0.98 for everyone, swamping the signal.
        off = [v for b, v in row.items() if b != a]
        print(f"  train={a:24s} diag={row[a]:.4f}  row mean (excl diag)={np.mean(off):.4f}")

    # --- baselines: leave-one-out (realistic ceiling for unseen) and all-16 (in-distribution) ---
    # These two anchor the matrix. Without them a cell of 0.83 has no scale: is that good? `logo`
    # says what pooling every other generator achieves, `all` says what having seen B achieves.
    logo, all_row = {}, {}
    clf_all = fit(real_train + [v for g in gens for v in train[g]], feats, manifest, args.C, balanced)
    for b in gens:
        all_row[b] = score_column(clf_all, test[b], real_test, feats, manifest)
        clf_b = fit(real_train + [v for g in gens if g != b for v in train[g]],
                    feats, manifest, args.C, balanced)
        logo[b] = score_column(clf_b, test[b], real_test, feats, manifest)

    # --- summary ---
    # Column mean = "how detectable is B from generators other than itself" (the diagnostic:
    # a low column with a high diagonal means B is isolated, not hard). Row mean = "how far does
    # training on A generalize outward". Both exclude the diagonal for the reason above.
    col_mean = {b: float(np.mean([matrix[a][b] for a in gens if a != b])) for b in gens}
    row_mean = {a: float(np.mean([matrix[a][b] for b in gens if b != a])) for a in gens}
    diag = {a: matrix[a][a] for a in gens}

    print("\n  generator                 diag    col-mean   logo    all")
    for b in sorted(gens, key=lambda g: col_mean[g]):
        print(f"  {b:24s} {diag[b]:.4f}  {col_mean[b]:.4f}  {logo[b]:.4f}  {all_row[b]:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "step-f-transfer-matrix",
        "encoder": args.encoder, "seed": args.seed, "C": args.C, "class_weight_balanced": balanced,
        "generators": gens,
        "n_real_train": len(real_train), "n_real_test": len(real_test),
        "matrix": matrix, "diagonal": diag,
        "row_mean_excl_diag": row_mean, "col_mean_excl_diag": col_mean,
        "logo_baseline": logo, "all_generators_baseline": all_row,
        "mean_off_diagonal": float(np.mean([matrix[a][b] for a in gens for b in gens if a != b])),
        "mean_diagonal": float(np.mean(list(diag.values()))),
        "mean_logo": float(np.mean(list(logo.values()))),
        "mean_all": float(np.mean(list(all_row.values()))),
    }
    out = OUT_DIR / f"transfer_matrix_{args.encoder}_seed{args.seed}{'' if balanced else '_unweighted'}.json"
    out.write_text(json.dumps(payload, indent=2))

    print(f"\n  mean diagonal      = {payload['mean_diagonal']:.4f}   (train and test on same generator)")
    print(f"  mean off-diagonal  = {payload['mean_off_diagonal']:.4f}   (single-generator transfer)")
    print(f"  mean LOGO          = {payload['mean_logo']:.4f}   (trained on the other 15)")
    print(f"  mean all-16        = {payload['mean_all']:.4f}   (in-distribution reference)")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
