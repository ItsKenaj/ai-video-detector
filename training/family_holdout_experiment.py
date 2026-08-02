"""
Generator-family hold-out experiment.

Motivation (docs/EXPERIMENT_PLAN.md, Step D1 result):
    D1's leave-one-generator-out sweep found that the three transformer/DiT-based
    generators in the dataset (Latte, OpenSora, CogVideoX5B) were exactly the three
    hardest held-out folds of the twelve whose architecture family is known, while the
    nine U-Net latent-diffusion generators filled the entire easy end. That pattern was
    found post-hoc, so it needs a test rather than a conclusion.

    Hypothesis: held-out performance on a generator depends on whether generators of the
    same architecture family were present in training — more than on how many generators
    were present.

Design (two arms, each holding out three generators at once):
    A. Remove ALL transformer-family generators from training, test on them.
    B. Remove three U-Net-family generators from training, test on them. Six U-Net
       generators remain in training, so the hypothesis predicts little or no drop here.

    Arm B is the control for the mechanical effect of holding out three generators
    (225 fewer training videos) rather than the one that D1 held out. The comparison of
    interest is the *drop from each generator's D1 fold AUC*, not arm A vs arm B directly
    (their held-out sets differ, so their absolute AUCs are not comparable).

Each held-out generator is scored separately against a shared real test subset, so the
result is per-generator and lines up 1:1 with the D1 folds.
"""

import argparse
import json
import random
from pathlib import Path

import torch

from training.models import ARCHITECTURES
from training.cross_generator_experiment import (
    EPOCHS,
    load_manifest,
    get_videos_by_generator,
    train_model,
    evaluate_model,
)

# D1 per-fold AUCs (results/cross_generator/folds/), for the drop-vs-D1 comparison.
D1_FOLD_AUC = {
    "Latte": 0.5261, "Veo": 0.5714, "OpenSora": 0.6693, "Pika": 0.7480,
    "CogVideoX5B": 0.8278, "RunwayML": 0.8788, "ZeroScope": 0.8947,
    "ModelScope": 0.8999, "VideoPoet": 0.9330, "Text2VideoZero": 0.9630,
    "SEINE": 0.9669, "SVD": 0.9715, "BDAnimateDiffLightning": 0.9734,
    "DynamicCrafter": 0.9832, "VideoCrafter2": 0.9873, "StableDiffusion": 0.9896,
}

# Family labels are external knowledge about these generators, NOT measured in this repo.
# Veo / Pika / RunwayML are closed-source and deliberately left unlabelled.
ARMS = {
    "transformer": ["Latte", "OpenSora", "CogVideoX5B"],
    # The three U-Net generators with the most headroom to drop, so the control is
    # conservative: if a mechanical data-quantity effect exists, it shows up here.
    "unet": ["ZeroScope", "ModelScope", "Text2VideoZero"],
}


def main():
    parser = argparse.ArgumentParser(description="Generator-family hold-out experiment")
    parser.add_argument("--arm", type=str, required=True, choices=sorted(ARMS),
                        help="Which family to hold out")
    parser.add_argument("--arch", type=str, default="efficientnet_b0", choices=ARCHITECTURES,
                        help="Backbone (default: efficientnet_b0, the Step B2 winner)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    holdout = ARMS[args.arm]
    out_dir = Path("results/family_holdout")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.arm}_{args.arch}_seed{args.seed}.json"
    if out_path.exists():
        print(f"[skip] {out_path} already exists")
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 70)
    print(f"FAMILY HOLD-OUT: arm={args.arm} | arch={args.arch} | seed={args.seed}")
    print(f"Held out: {', '.join(holdout)}")
    print("=" * 70)

    manifest = load_manifest()
    by_gen = get_videos_by_generator(manifest)
    generators = [g for g in by_gen if g != "real"]

    missing = [g for g in holdout if g not in generators]
    if missing:
        raise SystemExit(f"Generators not found in manifest: {missing}")

    # Same real-test construction as cross_generator_experiment: one third of real
    # videos, shared across every held-out generator in this arm so their AUCs are
    # directly comparable to each other and to the D1 folds.
    real_test = random.sample(by_gen["real"], len(by_gen["real"]) // 3)
    real_test_set = set(real_test)

    train_videos = [v for v in by_gen["real"] if v not in real_test_set]
    for gen in generators:
        if gen not in holdout:
            train_videos.extend(by_gen[gen])

    print(f"Train: {len(train_videos)} videos ({len(generators) - len(holdout)} generators + real)")
    print(f"Training for {EPOCHS} epochs...")
    model = train_model(train_videos, manifest, use_flow=False, epochs=EPOCHS, arch=args.arch)

    results = {}
    for gen in holdout:
        auc, acc, n = evaluate_model(model, by_gen[gen] + real_test, manifest, use_flow=False)
        d1 = D1_FOLD_AUC.get(gen)
        drop = (d1 - auc) if (auc is not None and d1 is not None) else None
        results[gen] = {"auc": auc, "accuracy": acc, "n_test_videos": n,
                        "d1_fold_auc": d1, "drop_vs_d1": drop}
        print(f"  {gen:24s} AUC={auc:.4f}  (D1 fold {d1:.4f}, drop {drop:+.4f})"
              if auc is not None else f"  {gen:24s} AUC=None")

    drops = [r["drop_vs_d1"] for r in results.values() if r["drop_vs_d1"] is not None]
    mean_drop = sum(drops) / len(drops) if drops else None

    payload = {"experiment": "family-holdout", "arm": args.arm, "held_out": holdout,
               "arch": args.arch, "seed": args.seed, "epochs": EPOCHS,
               "per_generator": results, "mean_drop_vs_d1": mean_drop}
    out_path.write_text(json.dumps(payload, indent=2))

    print(f"\nMean drop vs D1: {mean_drop:+.4f}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
