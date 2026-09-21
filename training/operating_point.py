#!/usr/bin/env python3
"""
Operating point + error bars — turning a good ranking into a usable verdict.

Two gaps this closes at once, deliberately combined because they are entangled.

**Gap 1: every frozen-feature number in phase 4 is a SINGLE split.** Step F, probe 3, the fusion
test and the frontier eval all use one 2/3-1/3 draw at seed 42. The logistic regression is
deterministic so there is no seed noise in the *fit*, but the split itself is a sample, and this
project has already been burned once by reading a single draw as a stable quantity (Step B's
"noise floor", which produced a sign error on resnet50). Nothing here can be trusted as a ranking
until it survives reseeding.

**Gap 2: AUC is not the deployment metric, and the threshold has never been tuned.** The frontier
eval found Sora2-it2v-nowatermark at 0.8586 AUC but only **51.5% caught** at the default 0.5
threshold -- coin-flip in practice on the hardest generator. `evaluate_videos.py:129` hardcodes
0.5 and always has. For a service where someone uploads one video and gets one verdict, where the
threshold sits matters more than AUC does.

These are entangled because a threshold picked on one split is exactly the kind of number that
moves under reseeding. Measuring both together is the only way to know if the operating point is
stable.

WHAT THIS DOES DIFFERENTLY FROM EVERY PRIOR SCRIPT:

1. **Three-way split, not two.** Prior scripts split train/test. Choosing a threshold needs a third
   set: pick it on validation, measure it on test. Reusing test to both choose and evaluate the
   threshold would report an optimistically biased operating point.
2. **The threshold is chosen on REAL VALIDATION VIDEOS ONLY**, at a target false-positive rate.
   Never on frontier clips -- those are the thing being measured, and touching them with threshold
   selection would leak. Also never on synthetic data: the FPR is a property of the real class, and
   it is the error that actually matters here (falsely calling a real video AI-generated is the
   more damaging mistake for a public tool).
3. **Reports TPR at fixed FPR**, which is the question a deployer actually asks: "if I accept
   flagging 5% of real videos, what fraction of Sora 2 do I catch?" `caught@0.5` answers this only
   by accident, at whatever FPR 0.5 happens to land on.
4. **Calibration.** Raw `predict_proba` outputs are overconfident -- measured ECE 0.042 on held-out
   in-distribution video. Platt and isotonic fit on validation roughly halve that, which is what the
   agreed disclosure framing needs. (Note: a model fit on *all* data separates its training set
   perfectly, but that is not the model measured here, and its calibration was never measured --
   do not conflate the two.)

No FPR level is baked in as "the" answer -- the full curve is reported at 1%, 5% and 10% so the
product decision stays with the user.

Usage:
    python -m training.operating_point
    python -m training.operating_point --seeds 42 123 7 2024 31337 --config both
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

from training.cross_generator_experiment import load_manifest, get_videos_by_generator

RGB_CACHE = Path("results/temporal_probe/features_seq_rgb.npz")
DIFF_CACHE = Path("results/temporal_probe/features_seq_diff_a10.npz")
FRONTIER_CACHE = Path("results/frontier_eval/features_frontier.npz")
EVAL_ROOT = Path("data/eval_frontier/videos")
OUT_DIR = Path("results/operating_point")
TARGET_FPRS = (0.01, 0.05, 0.10)


def three_way_split(by_gen, seed, frac_val=0.2, frac_test=0.2):
    """Split every generator (and real) into train/val/test.

    Stratified per generator rather than globally so that a small generator cannot land entirely in
    one fold -- with 75 videos each, a global shuffle would routinely give some generator zero test
    videos and make its per-generator metric undefined.
    """
    rng = random.Random(seed)
    tr, va, te = {}, {}, {}
    for group, vids in by_gen.items():
        v = sorted(vids)          # sort before shuffling so the split depends only on the seed,
        rng.shuffle(v)            # never on dict/filesystem ordering
        n_val, n_test = int(len(v) * frac_val), int(len(v) * frac_test)
        va[group], te[group] = v[:n_val], v[n_val:n_val + n_test]
        tr[group] = v[n_val + n_test:]
    return tr, va, te


def vec(rgb, dif, k, config):
    v = rgb[k].mean(0)
    # RGB first, diff second -- same ordering as export_frozen_artifact and frontier_eval, which the
    # frontier cache slicing below depends on.
    return np.concatenate([v, dif[k].mean(0)]) if config == "both" else v


def threshold_at_fpr(real_val_scores, target_fpr):
    """Smallest threshold whose false-positive rate on real validation videos is <= target.

    Uses the empirical quantile of the REAL scores: at FPR t we accept flagging a t-fraction of
    real videos, so the threshold is the (1-t) quantile of their scores. Computed on validation
    only; the realised FPR on test is reported separately and will differ, which is the whole
    reason for keeping the two sets apart.
    """
    return float(np.quantile(real_val_scores, 1.0 - target_fpr))


def expected_calibration_error(probs, labels, n_bins=10):
    """ECE: average gap between confidence and accuracy, weighted by bin population.

    Reported because Brier score alone conflates calibration with discrimination -- a model can
    have a good Brier score while being systematically overconfident.
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs > lo) & (probs <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(probs)) * abs(probs[m].mean() - labels[m].mean())
    return float(ece)


def main():
    ap = argparse.ArgumentParser(description="Operating point + error bars")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 7, 2024, 31337])
    ap.add_argument("--config", default="both", choices=("rgb", "both"))
    # Cache overrides exist so this script can be re-run against features extracted from
    # CANONICALLY RE-ENCODED video (preprocessing/extract_canonical_features.py) without
    # duplicating any of the split/threshold/calibration logic below -- the whole point of the
    # canonicalization fix is that the threshold must be derived on the encoding it will be
    # applied to, and that is a change of input features, not a change of method.
    ap.add_argument("--rgb-cache", default=str(RGB_CACHE))
    ap.add_argument("--diff-cache", default=str(DIFF_CACHE))
    ap.add_argument("--frontier-cache", default=str(FRONTIER_CACHE))
    # Matched-n guard. The canonical caches contain 4 Veo clips the pristine ones do not: the
    # transcode repaired videos the original extraction failed to decode. Comparing a canonical run
    # against a pristine run without this would change the encoding AND add clips to one generator,
    # and Veo is one of the historically hard ones -- exactly the underpowered-comparison trap this
    # project has been caught by before. Point this at the other arm's cache to intersect key sets.
    ap.add_argument("--restrict-to-cache", default=None,
                    help="keep only videos also present in this npz, so two arms compare on equal n")
    ap.add_argument("--tag", default=None, help="suffix for the output filename")
    args = ap.parse_args()

    man = load_manifest()
    rgb = np.load(args.rgb_cache, allow_pickle=True)
    dif = np.load(args.diff_cache, allow_pickle=True)
    keys = [k for k in rgb.files if k in man and k in dif.files]
    if args.restrict_to_cache:
        keep = set(np.load(args.restrict_to_cache, allow_pickle=True).files)
        dropped = len(keys) - len([k for k in keys if k in keep])
        keys = [k for k in keys if k in keep]
        print(f"[restrict] {args.restrict_to_cache}: kept {len(keys)}, dropped {dropped}")
    by_gen = get_videos_by_generator({k: man[k] for k in keys})
    gens = sorted(g for g in by_gen if g != "real")

    front_raw = np.load(args.frontier_cache, allow_pickle=True)
    front_by_gen = {}
    for k in front_raw.files:
        front_by_gen.setdefault(Path(k).parent.name, []).append(front_raw[k])
    front_by_gen = {g: np.stack(v) for g, v in front_by_gen.items()}

    per_seed = []
    for seed in args.seeds:
        tr, va, te = three_way_split(by_gen, seed)
        fit_vids = tr["real"] + [v for g in gens for v in tr[g]]
        X = np.stack([vec(rgb, dif, k, args.config) for k in fit_vids])
        y = np.array([man[k]["label"] for k in fit_vids])
        clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(X, y)
        dim = X.shape[1]

        def score(ks):
            return clf.predict_proba(np.stack([vec(rgb, dif, k, args.config) for k in ks]))[:, 1]

        real_val, real_test = score(va["real"]), score(te["real"])
        # Frontier cache always stores [rgb||diff]; slice to match the fitted dimensionality.
        front_scores = {g: clf.predict_proba(V[:, :dim] if args.config == "rgb" else V)[:, 1]
                        for g, V in front_by_gen.items()}
        ours_scores = {g: score(te[g]) for g in gens}

        thresholds = {f: threshold_at_fpr(real_val, f) for f in TARGET_FPRS}

        rec = {"seed": seed, "thresholds": thresholds,
               "realised_fpr": {str(f): float((real_test > t).mean()) for f, t in thresholds.items()},
               "auc": {}, "tpr": {}}
        for g, s in list(front_scores.items()) + list(ours_scores.items()):
            lab = [1] * len(s) + [0] * len(real_test)
            rec["auc"][g] = float(roc_auc_score(lab, list(s) + list(real_test)))
            rec["tpr"][g] = {str(f): float((s > t).mean()) for f, t in thresholds.items()}

        # --- calibration: Platt (logistic on the score) and isotonic, both fit on validation ---
        val_all = np.concatenate([real_val, np.concatenate([score(va[g]) for g in gens])])
        val_lab = np.concatenate([np.zeros(len(real_val)),
                                  np.ones(sum(len(va[g]) for g in gens))])
        test_all = np.concatenate([real_test, np.concatenate([ours_scores[g] for g in gens])])
        test_lab = np.concatenate([np.zeros(len(real_test)),
                                   np.ones(sum(len(te[g]) for g in gens))])
        # Platt on the LOGIT of the score, not the score itself: the raw scores are saturated at
        # 0/1, and a logistic fit on a saturated input cannot spread them back out.
        eps = 1e-6
        vl = np.log(np.clip(val_all, eps, 1 - eps) / (1 - np.clip(val_all, eps, 1 - eps)))
        tl = np.log(np.clip(test_all, eps, 1 - eps) / (1 - np.clip(test_all, eps, 1 - eps)))
        platt = LogisticRegression().fit(vl.reshape(-1, 1), val_lab)
        iso = IsotonicRegression(out_of_bounds="clip").fit(val_all, val_lab)
        rec["calibration"] = {
            "raw": {"ece": expected_calibration_error(test_all, test_lab),
                    "brier": float(brier_score_loss(test_lab, test_all))},
            "platt": {"ece": expected_calibration_error(platt.predict_proba(tl.reshape(-1, 1))[:, 1], test_lab),
                      "brier": float(brier_score_loss(test_lab, platt.predict_proba(tl.reshape(-1, 1))[:, 1]))},
            "isotonic": {"ece": expected_calibration_error(iso.predict(test_all), test_lab),
                         "brier": float(brier_score_loss(test_lab, iso.predict(test_all)))},
        }
        per_seed.append(rec)
        print(f"  seed {seed}: thresholds "
              + ", ".join(f"FPR{int(f*100)}%={t:.4f}" for f, t in thresholds.items()))

    # ---- aggregate across seeds ----
    all_gens = sorted(per_seed[0]["auc"])
    frontier = sorted(front_by_gen)

    def agg(path_fn):
        return {g: (float(np.mean([path_fn(r, g) for r in per_seed])),
                    float(np.std([path_fn(r, g) for r in per_seed]))) for g in all_gens}

    auc_agg = agg(lambda r, g: r["auc"][g])

    print(f"\n=== config={args.config}, {len(args.seeds)} splits ===")
    print(f"    features: {Path(args.rgb_cache).name} | {Path(args.frontier_cache).name}")
    print("\n-- FRONTIER generators: AUC and TPR at fixed FPR (mean +/- sd over splits) --")
    print(f"{'generator':26s}{'AUC':>16s}{'TPR@1%':>15s}{'TPR@5%':>15s}{'TPR@10%':>15s}")
    for g in sorted(frontier, key=lambda g: -auc_agg[g][0]):
        row = f"{g:26s}{auc_agg[g][0]:.4f}+/-{auc_agg[g][1]:.4f}"
        for f in TARGET_FPRS:
            m = np.mean([r["tpr"][g][str(f)] for r in per_seed])
            s = np.std([r["tpr"][g][str(f)] for r in per_seed])
            row += f"   {m:.3f}+/-{s:.3f}"
        print(row)

    print("\n-- realised FPR on the real TEST set (threshold chosen on val) --")
    for f in TARGET_FPRS:
        v = [r["realised_fpr"][str(f)] for r in per_seed]
        print(f"  target {f:.0%}  ->  realised {np.mean(v):.4f} +/- {np.std(v):.4f}")

    print("\n-- calibration on our 16 generators' test videos --")
    for m in ("raw", "platt", "isotonic"):
        e = [r["calibration"][m]["ece"] for r in per_seed]
        b = [r["calibration"][m]["brier"] for r in per_seed]
        print(f"  {m:9s} ECE {np.mean(e):.4f}+/-{np.std(e):.4f}   Brier {np.mean(b):.4f}+/-{np.std(b):.4f}")

    fa = [auc_agg[g][0] for g in frontier]
    print(f"\n  frontier mean AUC {np.mean(fa):.4f}  min {min(fa):.4f}  "
          f"(max per-generator sd {max(auc_agg[g][1] for g in frontier):.4f})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"operating_point_{args.config}{'_' + args.tag if args.tag else ''}.json"
    out.write_text(json.dumps({"config": args.config, "seeds": args.seeds,
                               "rgb_cache": args.rgb_cache, "diff_cache": args.diff_cache,
                               "frontier_cache": args.frontier_cache,
                               "target_fprs": list(TARGET_FPRS), "per_seed": per_seed,
                               "auc_mean_sd": auc_agg}, indent=2))
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
