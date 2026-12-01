#!/usr/bin/env python3
"""
Secondary GenVidBench-style eval for locked SWAG B2 (and optional M1a).

Primary story remains the 17-generator frontier set. This script answers
"how do we look next to published detectors on a public split?" without
retraining.

Modes:
  --local-overlap  Score train-pool generators that also appear in GenVidBench
                   literature tables (Pika, ModelScope, Text2VideoZero,
                   VideoCrafter2, ...), held out via LOGO-style folds. This is a
                   *proxy* when the full 143k dump is unavailable (Baidu/HF size).
  --feature-cache  Score an external feature npz keyed like frontier caches.

Never trains on GenVidBench / never writes into the train pool.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from training.cross_generator_experiment import load_manifest, get_videos_by_generator
from training.operating_point import three_way_split, threshold_at_fpr
from training.temporal_head import (
    DEFAULT_SEEDS,
    TARGET_FPR,
    load_npz,
    mean_pool,
    RGB_CACHE,
    DIFF_CACHE,
)

# Generators that GenVidBench / related papers commonly report and that we have locally.
OVERLAP_GENERATORS = (
    "Pika", "ModelScope", "Text2VideoZero", "VideoCrafter2",
    "StableDiffusion", "ZeroScope", "SVD", "Latte", "SEINE", "DynamicCrafter",
)

OUT = Path("results/genvidbench")


def stack_both(rgb, dif, keys):
    return np.stack([mean_pool(rgb[k], dif[k], "both") for k in keys])


def run_local_overlap(seeds):
    man = load_manifest()
    rgb, dif = load_npz(RGB_CACHE), load_npz(DIFF_CACHE)
    keys = [k for k in rgb if k in man and k in dif]
    by_gen = get_videos_by_generator({k: man[k] for k in keys})
    gens = [g for g in OVERLAP_GENERATORS if g in by_gen]
    print(f"local-overlap generators ({len(gens)}): {', '.join(gens)}")

    per_seed = []
    for seed in seeds:
        tr, va, te = three_way_split(by_gen, seed)
        # Train on reals + all non-overlap synth; eval each overlap gen vs held-out reals.
        train_gens = [g for g in by_gen if g not in ("real", *gens)]
        fit = tr["real"] + [v for g in train_gens for v in tr[g]]
        X = stack_both(rgb, dif, fit)
        y = np.array([man[k]["label"] for k in fit])
        clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(X, y)
        real_val = clf.predict_proba(stack_both(rgb, dif, va["real"]))[:, 1]
        real_te = clf.predict_proba(stack_both(rgb, dif, te["real"]))[:, 1]
        thresh = threshold_at_fpr(real_val, TARGET_FPR)
        aucs, tprs = {}, {}
        for g in gens:
            vids = [v for v in te[g] if v in rgb]
            if not vids:
                continue
            s = clf.predict_proba(stack_both(rgb, dif, vids))[:, 1]
            labels = [1] * len(s) + [0] * len(real_te)
            aucs[g] = float(roc_auc_score(labels, list(s) + list(real_te)))
            tprs[g] = float((s > thresh).mean())
        per_seed.append({"seed": seed, "auc": aucs, "tpr_at_5fpr": tprs})
        print(f"  seed={seed}: mean_auc={np.mean(list(aucs.values())):.4f}  "
              f"mean_tpr@5%={np.mean(list(tprs.values())):.4f}")

    gens_u = sorted(per_seed[0]["auc"])
    summary = {
        "mean_auc": float(np.mean([np.mean(list(r["auc"].values())) for r in per_seed])),
        "per_generator_mean_auc": {
            g: float(np.mean([r["auc"][g] for r in per_seed])) for g in gens_u
        },
        "mean_tpr_at_5fpr": float(
            np.mean([np.mean(list(r["tpr_at_5fpr"].values())) for r in per_seed])
        ),
    }
    return {"mode": "local_overlap", "generators": gens, "per_seed": per_seed,
            "summary": summary,
            "caveat": "Proxy: LOGO-style holdout of GenVidBench-overlapping train gens; "
                      "not the official GenVidBench-143k split."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-overlap", action="store_true", default=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = ap.parse_args()

    payload = run_local_overlap(args.seeds)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "secondary_local_overlap.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nsummary mean_auc={payload['summary']['mean_auc']:.4f}  "
          f"mean_tpr@5%={payload['summary']['mean_tpr_at_5fpr']:.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
