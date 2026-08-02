"""
Step D0 — generator-coverage sweep.

Question: does the NUMBER of training generators predict generalization to generators
never seen in training? `single_generator_experiment.py` (train on 1) and
`cross_generator_experiment.py` (train on 15) are the two endpoints; nobody has swept the
middle.

Design decisions, and why (see HANDOFF.md for the results that forced them):

  * FIXED held-out set across every k. Held-out generators are never in any training
    subset, so every point on the curve is measured against the same target. D1 showed
    per-generator AUC ranges 0.53-0.99, so a varying target would swamp the coverage
    signal entirely.

  * PER-HELD-OUT-GENERATOR reporting, not a single averaged curve. The family hold-out
    experiment showed a held-out generator's score depends heavily on whether a close
    relative is present in training (ZeroScope collapsed 24 points when its parent
    ModelScope was removed). Averaging would hide exactly that effect.

  * MULTIPLE DRAWS per k. "Sample k generators" varies by seed *and* by which generators
    are drawn, and D1 suggests the draw matters far more. One draw per k would produce a
    curve that is mostly noise.

The held-out set spans D1's full difficulty range (Latte 0.5261, Pika 0.7480,
ModelScope 0.8999, StableDiffusion 0.9896). ModelScope is deliberately included: its
derivative ZeroScope is in the training pool, so draws that happen to include ZeroScope
act as a direct probe of the lineage effect.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score

from training.models import ARCHITECTURES, build_model
from training.cross_generator_experiment import (
    BATCH_SIZE,
    DEVICE,
    EPOCHS,
    CrossGenDataset,
    load_manifest,
    get_videos_by_generator,
    train_model,
)


def evaluate_held_out(model, held_out, by_gen, real_test, manifest):
    """Score every held-out generator from a SINGLE inference pass.

    `cross_generator_experiment.evaluate_model` scores one generator at a time, which
    re-runs inference over the shared real test set once per generator -- with four
    held-out generators against 397 real videos that is ~2.7x more work than needed.
    Here the union is scored once and split afterwards, which is exact rather than
    approximate: the model is in eval mode, so each frame's forward pass is independent
    of what else shares its batch.

    Splitting by generator is safe because a video's frame-parent directory is exactly
    its manifest key (verified), so `manifest[video_id]["generator"]` attributes it.
    """
    videos = list(real_test)
    for g in held_out:
        videos.extend(by_gen[g])

    ds = CrossGenDataset(videos, manifest, use_flow=False)
    if len(ds) == 0:
        return {g: {"auc": None, "accuracy": None, "n_test_videos": 0} for g in held_out}

    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model.eval()
    frame_scores, video_label = {}, {}
    idx = 0
    with torch.no_grad():
        for x, _ in dl:
            probs = torch.sigmoid(model(x.to(DEVICE))).cpu().numpy().ravel()
            for p in probs:
                frame_path, _, _, _, label = ds.samples[idx]
                vid = str(Path(frame_path).parent)
                frame_scores.setdefault(vid, []).append(p)
                video_label[vid] = label
                idx += 1

    mean_score = {v: float(np.mean(s)) for v, s in frame_scores.items()}
    real_ids = [v for v in mean_score if video_label[v] == 0]

    out = {}
    for g in held_out:
        gen_ids = [v for v in mean_score
                   if video_label[v] == 1 and manifest[v]["generator"] == g]
        labels = [0] * len(real_ids) + [1] * len(gen_ids)
        scores = [mean_score[v] for v in real_ids] + [mean_score[v] for v in gen_ids]
        auc = roc_auc_score(labels, scores) if len(set(labels)) > 1 else None
        preds = (np.array(scores) > 0.5).astype(int)
        out[g] = {"auc": auc,
                  "accuracy": float(accuracy_score(labels, preds)),
                  "n_test_videos": len(labels)}
    return out

HELD_OUT = ["Latte", "Pika", "ModelScope", "StableDiffusion"]
K_VALUES = [1, 2, 4, 8, 12]
DRAWS_PER_K = 3


def main():
    parser = argparse.ArgumentParser(description="Step D0 generator-coverage sweep")
    parser.add_argument("--arch", type=str, default="efficientnet_b0", choices=ARCHITECTURES,
                        help="Backbone (default: efficientnet_b0, the Step B2 winner)")
    parser.add_argument("--seed", type=int, default=42, help="Base seed (default: 42)")
    args = parser.parse_args()

    out_dir = Path("results/generator_coverage")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    by_gen = get_videos_by_generator(manifest)
    all_gens = [g for g in by_gen if g != "real"]

    missing = [g for g in HELD_OUT if g not in all_gens]
    if missing:
        raise SystemExit(f"Held-out generators not in manifest: {missing}")

    pool = sorted(g for g in all_gens if g not in HELD_OUT)
    print(f"Held out (fixed): {HELD_OUT}")
    print(f"Training pool ({len(pool)}): {pool}\n")

    # The real test split is fixed across every run in this sweep so all points are
    # scored against identical real videos. Drawn before any per-run seeding.
    random.seed(args.seed)
    real_test = random.sample(by_gen["real"], len(by_gen["real"]) // 3)
    real_test_set = set(real_test)
    real_train = [v for v in by_gen["real"] if v not in real_test_set]

    jobs = []
    for k in K_VALUES:
        n_draws = 1 if k >= len(pool) else DRAWS_PER_K
        for draw in range(n_draws):
            jobs.append((k, draw))

    print(f"{len(jobs)} runs planned: {jobs}\n")

    for k, draw in jobs:
        out_path = out_dir / f"k{k:02d}_draw{draw}_{args.arch}_seed{args.seed}.json"
        if out_path.exists():
            print(f"[skip] k={k} draw={draw} already done")
            continue

        # Seed derived from (k, draw) so each run is reproducible independently of how
        # many ran before it -- the sweep is resumable after an external kill.
        run_seed = args.seed + 1000 * k + 17 * draw
        random.seed(run_seed)
        torch.manual_seed(run_seed)

        train_gens = sorted(random.sample(pool, min(k, len(pool))))
        train_videos = list(real_train)
        for g in train_gens:
            train_videos.extend(by_gen[g])

        print("=" * 70)
        print(f"k={k} draw={draw} | train generators: {train_gens}")

        # Training is by far the expensive part, and evaluating four held-out
        # generators afterwards is long enough that an external kill can land mid-
        # evaluation and discard the trained model. Checkpoint straight after training
        # and reload it on resume, so a killed run never repeats work it finished.
        ckpt_dir = out_dir / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"k{k:02d}_draw{draw}_{args.arch}_seed{args.seed}.pt"
        partial_path = out_dir / f"k{k:02d}_draw{draw}_{args.arch}_seed{args.seed}.partial.json"

        if ckpt_path.exists():
            print(f"[resume] loading trained model from {ckpt_path.name}")
            model = build_model(arch=args.arch, in_channels=5).to(DEVICE)
            model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        else:
            print(f"Train: {len(train_videos)} videos | training {EPOCHS} epochs...")
            model = train_model(train_videos, manifest, use_flow=False,
                                epochs=EPOCHS, arch=args.arch)
            torch.save(model.state_dict(), ckpt_path)

        # All four held-out generators come from one inference pass, so the partial
        # file is all-or-nothing: reuse it only if every generator is present.
        cached = json.loads(partial_path.read_text()) if partial_path.exists() else {}
        if all(g in cached for g in HELD_OUT):
            per_gen = cached
            print("  [cached] reusing held-out scores")
        else:
            per_gen = evaluate_held_out(model, HELD_OUT, by_gen, real_test, manifest)
            partial_path.write_text(json.dumps(per_gen, indent=2))
        for gen in HELD_OUT:
            auc = per_gen[gen]["auc"]
            print(f"  {gen:24s} AUC={auc:.4f}" if auc is not None
                  else f"  {gen:24s} AUC=None")

        aucs = [r["auc"] for r in per_gen.values() if r["auc"] is not None]
        payload = {"experiment": "generator-coverage", "k": k, "draw": draw,
                   "train_generators": train_gens, "held_out": HELD_OUT,
                   "arch": args.arch, "seed": run_seed, "epochs": EPOCHS,
                   "per_generator": per_gen,
                   "mean_auc": sum(aucs) / len(aucs) if aucs else None}
        out_path.write_text(json.dumps(payload, indent=2))
        # Run is complete: drop the partial file and the checkpoint (only needed to
        # survive a kill; keeping 13 of them would cost ~200MB for nothing).
        partial_path.unlink(missing_ok=True)
        ckpt_path.unlink(missing_ok=True)
        print(f"  mean AUC over held-out: {payload['mean_auc']:.4f}")
        print(f"  saved {out_path}")

    print("\n=== SWEEP COMPLETE ===")


if __name__ == "__main__":
    main()
