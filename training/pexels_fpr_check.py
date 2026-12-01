"""Content-shortcut check for the M3 CLIP result.

Question: is CLIP's frontier gain from generation artifacts, or from recognising
"prompted cinematic content" vs Kinetics action footage?

Probe: Pexels reals are cinematic stock footage, the closest real-world look to
generator output (and the source once mislabeled as AI). For B2 (mean-pooled
RGB||diff -> logistic regression), set the 5%-FPR threshold on ALL real
validation videos, then compare on the held-out real test set:
  * false-positive rate on Pexels reals vs Kinetics reals
  * frontier AUC with only Kinetics reals as negatives vs only Pexels reals
for each encoder. If CLIP flags Pexels far more than Kinetics (and far more
than SWAG does), part of its gain is content, not forensics.

Caveats to report: ~15 Pexels test clips per split (75 total in the pool), and
the 5 splits reshuffle one pool, so pooled counts are not independent draws.

Self-check: frontier AUC vs ALL test reals must reproduce the logged B2 numbers
(SWAG 0.9549 / 0.8614; CLIP as in bakeoff_m3_clip_vit_l_14.json).

Run from the repo root:
    python -m training.pexels_fpr_check
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from training.cross_generator_experiment import load_manifest, get_videos_by_generator
from training.operating_point import three_way_split, threshold_at_fpr
from training.temporal_head import (
    DEFAULT_SEEDS, TARGET_FPR, TRAIN_GENERATORS,
    load_npz, stack_train, fit_logreg, frontier_by_generator,
)

ENCODERS = {
    "swag_b16": dict(
        rgb="results/temporal_probe/features_seq_rgb.npz",
        dif="results/temporal_probe/features_seq_diff_a10.npz",
        frgb="results/canonical/frontier_pristine_rgb.npz",
        fdif="results/canonical/frontier_pristine_diff_a10.npz"),
    # Current CLIP caches (OpenAI weights loaded as "ViT-L-14": GELU, not QuickGELU).
    "clip_l14_gelu": dict(
        rgb="results/m3/clip_vit_l_14/indist_rgb.npz",
        dif="results/m3/clip_vit_l_14/indist_diff_a10.npz",
        frgb="results/m3/clip_vit_l_14/frontier_rgb.npz",
        fdif="results/m3/clip_vit_l_14/frontier_diff_a10.npz"),
    # Corrected re-extraction ("ViT-L-14-quickgelu"); skipped if not extracted yet.
    "clip_l14_quickgelu": dict(
        rgb="results/m3/clip_vit_l_14_quickgelu/indist_rgb.npz",
        dif="results/m3/clip_vit_l_14_quickgelu/indist_diff_a10.npz",
        frgb="results/m3/clip_vit_l_14_quickgelu/frontier_rgb.npz",
        fdif="results/m3/clip_vit_l_14_quickgelu/frontier_diff_a10.npz"),
}
SOURCES = ("kinetics", "pexels")


def real_source(vid: str) -> str:
    """Real-video source from its manifest path."""
    if "/Pexels/" in vid:
        return "pexels"
    if "kinetics" in vid:
        return "kinetics"
    return "other"


def frontier_aucs(front_scores, neg):
    return [roc_auc_score([1] * len(p) + [0] * len(neg), list(p) + list(neg))
            for p in front_scores.values()]


def run_encoder(name, paths, seeds, man):
    rgb, dif = load_npz(Path(paths["rgb"])), load_npz(Path(paths["dif"]))
    keys = [k for k in rgb if k in man and k in dif]
    by_gen = get_videos_by_generator({k: man[k] for k in keys})
    gens = sorted(g for g in by_gen if g != "real")
    front_X = frontier_by_generator(load_npz(Path(paths["frgb"])),
                                    load_npz(Path(paths["fdif"])), "both")
    front_X = {g: X for g, X in front_X.items() if g not in TRAIN_GENERATORS}
    print(f"\n=== {name}: {len(keys)} train-pool videos, {len(front_X)} frontier generators")

    per_seed = []
    for seed in seeds:
        tr, va, te = three_way_split(by_gen, seed)
        fit = tr["real"] + [v for g in gens for v in tr[g]]
        clf = fit_logreg(stack_train(rgb, dif, fit, "both"),
                         np.array([man[k]["label"] for k in fit]))
        val_scores = clf.predict_proba(stack_train(rgb, dif, va["real"], "both"))[:, 1]
        thr = threshold_at_fpr(val_scores, TARGET_FPR)

        test = te["real"]
        s = clf.predict_proba(stack_train(rgb, dif, test, "both"))[:, 1]
        src = np.array([real_source(v) for v in test])
        fs = {g: clf.predict_proba(X)[:, 1] for g, X in front_X.items()}

        all_aucs = frontier_aucs(fs, s)
        row = {"seed": seed, "threshold": float(thr),
               "frontier_auc_vs_all_reals": {"mean": float(np.mean(all_aucs)),
                                             "min": float(np.min(all_aucs))}}
        for sname in SOURCES:
            m = src == sname
            flagged = int((s[m] > thr).sum())
            aucs = frontier_aucs(fs, s[m]) if m.any() else [float("nan")]
            row[sname] = {
                "n_test": int(m.sum()),
                "flagged": flagged,
                "fpr": flagged / int(m.sum()) if m.any() else None,
                "median_score": float(np.median(s[m])) if m.any() else None,
                "frontier_auc_mean": float(np.mean(aucs)),
                "frontier_auc_min": float(np.min(aucs)),
            }
        per_seed.append(row)
        k, p = row["kinetics"], row["pexels"]
        print(f"  seed={seed}: gate frontier mean/min="
              f"{row['frontier_auc_vs_all_reals']['mean']:.4f}/"
              f"{row['frontier_auc_vs_all_reals']['min']:.4f} | "
              f"FPR kinetics {k['flagged']}/{k['n_test']}  pexels {p['flagged']}/{p['n_test']} | "
              f"frontier AUC vs kinetics {k['frontier_auc_mean']:.3f}  vs pexels {p['frontier_auc_mean']:.3f}")

    pooled = {}
    for sname in SOURCES:
        n = sum(r[sname]["n_test"] for r in per_seed)
        f = sum(r[sname]["flagged"] for r in per_seed)
        pooled[sname] = {
            "flagged": f, "n_test": n, "fpr": f / n if n else None,
            "frontier_auc_mean": float(np.mean([r[sname]["frontier_auc_mean"] for r in per_seed])),
            "frontier_auc_min": float(np.mean([r[sname]["frontier_auc_min"] for r in per_seed])),
        }
    gate = {k: float(np.mean([r["frontier_auc_vs_all_reals"][k] for r in per_seed]))
            for k in ("mean", "min")}
    print(f"  POOLED over {len(seeds)} splits: gate {gate['mean']:.4f}/{gate['min']:.4f} | "
          f"FPR kinetics {pooled['kinetics']['flagged']}/{pooled['kinetics']['n_test']} "
          f"({pooled['kinetics']['fpr']:.3f})  pexels {pooled['pexels']['flagged']}/"
          f"{pooled['pexels']['n_test']} ({pooled['pexels']['fpr']:.3f})")
    return {"per_seed": per_seed, "pooled": pooled, "gate_frontier_auc_vs_all_reals": gate}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--out", type=Path, default=Path("results/temporal_head/pexels_fpr_check.json"))
    args = ap.parse_args()

    man = load_manifest()
    out = {"target_fpr": TARGET_FPR, "seeds": args.seeds, "head": "b2 (mean-pool both -> LR)",
           "caveat": "~15 Pexels test clips per split; splits reshuffle one pool, so pooled "
                     "counts are not independent", "encoders": {}}
    for name in args.encoders:
        paths = ENCODERS[name]
        missing = [p for p in paths.values() if not Path(p).exists()]
        if missing:
            print(f"\n=== {name}: skipped (missing {missing[0]})")
            continue
        out["encoders"][name] = run_encoder(name, paths, args.seeds, man)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")
    print("Read it as: if CLIP's Pexels FPR is far above its Kinetics FPR (and above SWAG's "
          "Pexels FPR), or CLIP's frontier AUC drops sharply against Pexels-only negatives, "
          "part of CLIP's gain is content. Similar rates = the claim stands.")


if __name__ == "__main__":
    main()
