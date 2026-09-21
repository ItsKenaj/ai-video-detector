#!/usr/bin/env python3
"""
Does calibration TRANSFER out of distribution?

`training/operating_point.py` measured ECE 0.0422 raw -> 0.0220 isotonic. Both numbers were
computed on our own 16 generators' test videos, i.e. **in distribution**. That is precisely the
mistake this whole phase exists to correct: the shipped 0.9551 AUC was in-distribution and
misleading; the FFT/residual channels looked useful in-distribution and contribute nothing outside
it. There is no reason to assume a calibrator fit on ModelScope and VideoCrafter2 emits honest
probabilities on a Sora 2 clip, and the standard result in the literature is that calibrators
degrade under distribution shift, usually toward OVERCONFIDENCE -- the dangerous direction for a
tool that shows a user a confidence number.

This asks the question directly, and gates a real design decision: if calibration transfers, the
service can display a confidence figure; if it does not, the service should show a verdict plus the
per-generator TPR table and no confidence number at all.

**BASE-RATE CONTROL, without which the comparison would be meaningless.** ECE depends on the class
mix of the evaluation set. Our in-distribution test set is roughly balanced, while the frontier set
is 1786 fake against 397 real (82% fake). Comparing those two directly would measure the base-rate
difference as much as the distribution shift. So every generator -- ours and frontier alike -- is
evaluated against an equal-sized random sample of real test videos, making every number a balanced
binary problem and the two groups directly comparable.

Reported per generator and pooled:
  - ECE raw / Platt / isotonic
  - mean predicted probability on the fake side (how confident it is that they are fake)
  - **mean confidence on MISCLASSIFIED clips** -- the phase-4 trap expressed as one number. The
    false negative that started this phase was wrong *at MEDIUM confidence*; this is the statistic
    that would have caught it.

Usage:
    python -m training.calibration_check
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from training.cross_generator_experiment import load_manifest, get_videos_by_generator
from training.operating_point import three_way_split, vec, expected_calibration_error

RGB_CACHE = Path("results/temporal_probe/features_seq_rgb.npz")
DIFF_CACHE = Path("results/temporal_probe/features_seq_diff_a10.npz")
FRONTIER_CACHE = Path("results/frontier_eval/features_frontier.npz")
OUT_DIR = Path("results/calibration")
EPS = 1e-6


def to_logit(p):
    """Platt is fit on log-odds, not on the probability.

    The raw scores pile up near 0 and 1. A logistic function applied to an already-sigmoid-shaped
    input cannot spread it back out, so fitting on p directly yields almost no correction. Working
    in log-odds space gives the two Platt parameters room to actually rescale.
    """
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser(description="Does calibration transfer out of distribution?")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 7, 2024, 31337])
    ap.add_argument("--config", default="both", choices=("rgb", "both"))
    # See operating_point.py: lets this run against canonically re-encoded features unchanged.
    ap.add_argument("--rgb-cache", default=str(RGB_CACHE))
    ap.add_argument("--diff-cache", default=str(DIFF_CACHE))
    ap.add_argument("--frontier-cache", default=str(FRONTIER_CACHE))
    ap.add_argument("--tag", default=None, help="suffix for the output filename")
    args = ap.parse_args()

    man = load_manifest()
    rgb = np.load(args.rgb_cache, allow_pickle=True)
    dif = np.load(args.diff_cache, allow_pickle=True)
    keys = [k for k in rgb.files if k in man and k in dif.files]
    by_gen = get_videos_by_generator({k: man[k] for k in keys})
    gens = sorted(g for g in by_gen if g != "real")

    front_raw = np.load(args.frontier_cache, allow_pickle=True)
    front_by_gen = {}
    for k in front_raw.files:
        front_by_gen.setdefault(Path(k).parent.name, []).append(front_raw[k])
    front_by_gen = {g: np.stack(v) for g, v in front_by_gen.items()}
    frontier = sorted(front_by_gen)

    rows = []
    for seed in args.seeds:
        tr, va, te = three_way_split(by_gen, seed)
        fit_vids = tr["real"] + [v for g in gens for v in tr[g]]
        X = np.stack([vec(rgb, dif, k, args.config) for k in fit_vids])
        y = np.array([man[k]["label"] for k in fit_vids])
        clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(X, y)
        dim = X.shape[1]

        def score(ks):
            return clf.predict_proba(np.stack([vec(rgb, dif, k, args.config) for k in ks]))[:, 1]

        # Calibrators are fit ONLY on in-distribution validation data. That is the whole premise
        # being tested: we are asking whether an in-distribution calibrator generalizes, so fitting
        # it on anything frontier-adjacent would answer a different (and easier) question.
        val_real = score(va["real"])
        val_fake = np.concatenate([score(va[g]) for g in gens])
        val_all = np.concatenate([val_real, val_fake])
        val_lab = np.concatenate([np.zeros(len(val_real)), np.ones(len(val_fake))])
        platt = LogisticRegression().fit(to_logit(val_all).reshape(-1, 1), val_lab)
        iso = IsotonicRegression(out_of_bounds="clip").fit(val_all, val_lab)

        real_test_scores = score(te["real"])
        rng = random.Random(seed)

        def evaluate(name, fake_scores, group):
            """Balanced ECE for one generator: its clips vs an equal number of real test videos."""
            n = min(len(fake_scores), len(real_test_scores))
            reals = np.array(rng.sample(list(real_test_scores), n))
            fakes = np.array(fake_scores[:n] if len(fake_scores) <= n
                             else rng.sample(list(fake_scores), n))
            s = np.concatenate([fakes, reals])
            lab = np.concatenate([np.ones(n), np.zeros(n)])
            out = {"generator": name, "group": group, "seed": seed, "n_each": n}
            for tag, p in (("raw", s),
                           ("platt", platt.predict_proba(to_logit(s).reshape(-1, 1))[:, 1]),
                           ("iso", iso.predict(s))):
                out[f"ece_{tag}"] = expected_calibration_error(p, lab)
                # Confidence = distance from 0.5, doubled -- the same definition the live service
                # shows the user (inference/predict_video.py:215-230), so this number is directly
                # the thing a user would see.
                conf = np.abs(p - 0.5) * 2
                wrong = (p > 0.5) != (lab > 0.5)
                out[f"meanp_fake_{tag}"] = float(p[:n].mean())
                out[f"conf_when_wrong_{tag}"] = float(conf[wrong].mean()) if wrong.any() else None
                out[f"err_rate_{tag}"] = float(wrong.mean())
            rows.append(out)

        for g in gens:
            evaluate(g, score(te[g]), "ours")
        for g in frontier:
            V = front_by_gen[g]
            evaluate(g, clf.predict_proba(V[:, :dim] if args.config == "rgb" else V)[:, 1], "frontier")

        # ---- POOLED comparison, matched on sample size as well as base rate ----
        # The per-generator loop above is underpowered for OUR generators: each has ~15 test clips,
        # so 30 samples across 10 ECE bins is ~3 per bin, i.e. noise. Frontier generators have
        # 73-160. Comparing the two group means would therefore compare precision, not calibration.
        # Pooling both sides and subsampling to a common n fixes it -- this is the number to quote.
        ours_pool = np.concatenate([score(te[g]) for g in gens])
        front_pool = np.concatenate([clf.predict_proba(front_by_gen[g][:, :dim] if args.config == "rgb"
                                                       else front_by_gen[g])[:, 1] for g in frontier])
        n = min(len(ours_pool), len(front_pool), len(real_test_scores))
        reals = np.array(rng.sample(list(real_test_scores), n))
        for name, fk in (("ours", ours_pool), ("frontier", front_pool)):
            fakes = np.array(rng.sample(list(fk), n))
            s = np.concatenate([fakes, reals])
            lab = np.concatenate([np.ones(n), np.zeros(n)])
            rec = {"generator": f"POOLED_{name}", "group": f"pooled_{name}",
                   "seed": seed, "n_each": n}
            for tag, p in (("raw", s),
                           ("platt", platt.predict_proba(to_logit(s).reshape(-1, 1))[:, 1]),
                           ("iso", iso.predict(s))):
                rec[f"ece_{tag}"] = expected_calibration_error(p, lab)
                conf = np.abs(p - 0.5) * 2
                wrong = (p > 0.5) != (lab > 0.5)
                rec[f"meanp_fake_{tag}"] = float(p[:n].mean())
                rec[f"conf_when_wrong_{tag}"] = float(conf[wrong].mean()) if wrong.any() else None
                rec[f"err_rate_{tag}"] = float(wrong.mean())
            rows.append(rec)

    # ---------- aggregate ----------
    def pool(group, field):
        v = [r[field] for r in rows if r["group"] == group and r[field] is not None]
        return float(np.mean(v)), float(np.std(v))

    print(f"=== config={args.config}, {len(args.seeds)} splits, base-rate balanced ===\n")
    print("POOLED (matched sample size AND base rate) -- quote these:")
    print(f"{'':10s}{'ECE raw':>18s}{'ECE platt':>18s}{'ECE isotonic':>18s}")
    for grp in ("pooled_ours", "pooled_frontier"):
        line = f"{grp.replace('pooled_', ''):10s}"
        for tag in ("raw", "platt", "iso"):
            m, s = pool(grp, f"ece_{tag}")
            line += f"   {m:.4f}+/-{s:.4f}"
        print(line)
    for tag in ("raw", "platt", "iso"):
        print(f"    {tag:6s} frontier - ours = "
              f"{pool('pooled_frontier', f'ece_{tag}')[0] - pool('pooled_ours', f'ece_{tag}')[0]:+.4f}")

    print("\nPER-GENERATOR AVERAGE (ours is underpowered at ~15 clips/generator -- see note):")
    print(f"{'':10s}{'ECE raw':>18s}{'ECE platt':>18s}{'ECE isotonic':>18s}")
    for grp in ("ours", "frontier"):
        line = f"{grp:10s}"
        for tag in ("raw", "platt", "iso"):
            m, s = pool(grp, f"ece_{tag}")
            line += f"   {m:.4f}+/-{s:.4f}"
        print(line)

    print(f"\n{'':10s}{'err rate':>16s}{'confidence WHEN WRONG (isotonic)':>36s}")
    for grp in ("ours", "frontier"):
        e, es = pool(grp, "err_rate_iso")
        c, cs = pool(grp, "conf_when_wrong_iso")
        print(f"{grp:10s}   {e:.4f}+/-{es:.4f}            {c:.4f}+/-{cs:.4f}")

    print("\n-- per frontier generator (isotonic, mean over splits) --")
    print(f"{'generator':26s}{'ECE':>9s}{'err rate':>11s}{'conf when wrong':>17s}{'mean p(fake)':>14s}")
    per = {}
    for g in frontier:
        rs = [r for r in rows if r["generator"] == g]
        per[g] = {k: float(np.mean([r[k] for r in rs if r[k] is not None]))
                  for k in ("ece_iso", "err_rate_iso", "conf_when_wrong_iso", "meanp_fake_iso")}
        print(f"{g:26s}{per[g]['ece_iso']:9.4f}{per[g]['err_rate_iso']:11.4f}"
              f"{per[g]['conf_when_wrong_iso']:17.4f}{per[g]['meanp_fake_iso']:14.4f}")

    print("\n-- our 16, same treatment, for comparison --")
    for g in gens:
        rs = [r for r in rows if r["generator"] == g]
        vals = {k: float(np.mean([r[k] for r in rs if r[k] is not None]))
                for k in ("ece_iso", "err_rate_iso", "conf_when_wrong_iso", "meanp_fake_iso")}
        per[g] = vals
        print(f"{g:26s}{vals['ece_iso']:9.4f}{vals['err_rate_iso']:11.4f}"
              f"{vals['conf_when_wrong_iso']:17.4f}{vals['meanp_fake_iso']:14.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"calibration_transfer_{args.config}.json"
    out.write_text(json.dumps({"config": args.config, "seeds": args.seeds,
                               "rows": rows, "per_generator": per}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
