"""
Ingredient probe 1 — does a FROZEN general-purpose encoder generalize better than our
end-to-end-trained 5-channel CNN?

Motivation (docs/TEMPORAL_ARCHITECTURE_SURVEY.md §5): every surveyed method that reports good
unseen-generator performance freezes a large pretrained encoder rather than training a feature
extractor. He et al. state the reason directly — training the encoder on fake frames overfits to
generator-specific patterns. DeCoF's argument is that the encoder should be one that "was not
trained to capture spatial artifacts, but only encodes the image into a feature space." An
ImageNet/SWAG-pretrained ViT satisfies that just as well as CLIP does; SWAG (weakly supervised on
~3.6B images) is the closest analogue available in torchvision, and no new dependency is needed.

Protocol is deliberately identical to D1 (cross_generator_experiment.py) so the headline number is
directly comparable to its 0.8615 mean:
  - leave one generator out, all 16 folds
  - test set = held-out generator's videos + the same 1/3 real subset, drawn with the same
    per-fold seed derivation, so the folds line up 1:1
  - video-level score = mean of per-frame probabilities (same aggregation as evaluate_videos.py)

The only trainable component is a logistic-regression head on frozen features, so once features
are cached all 16 folds fit in seconds.

Caveat this probe does NOT resolve on its own: it changes two things at once versus our baseline
(frozen-vs-trained AND rgb-vs-5-channel). Probe 2 (cross-generator --rgb-only) supplies the third
corner needed to separate them.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm import tqdm

from training.cross_generator_experiment import load_manifest, get_videos_by_generator

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# One candidate and two controls. Our baseline is efficientnet_b0 trained end-to-end, so a win
# for vit_b_16_swag alone would be confounded three ways (freezing vs architecture vs pretraining
# scale). The controls peel those apart, each changing exactly one thing:
#
#   baseline (efficientnet_b0)  TRAINED   effnet_b0  ImageNet->finetuned  <- what we ship today
#   efficientnet_b0_in1k        FROZEN    effnet_b0  ImageNet             <- isolates FREEZING ONLY
#   vit_b_16_in1k               frozen    ViT-B/16   ImageNet             <- + architecture
#   vit_b_16_swag               frozen    ViT-B/16   SWAG (~3.6B images)  <- + pretraining scale
#
# efficientnet_b0_in1k is the load-bearing control: same architecture and capacity as the model
# we ship, differing only in whether the backbone was trained on our data. If the frozen version
# generalizes BETTER to unseen generators, that says our end-to-end training is actively costing
# us generalization -- precisely the mechanism DeCoF and He et al. describe.
#
# (ResNet50 was in this list initially and was dropped: it changes architecture *and* freezing at
# once, i.e. the exact confound this set exists to avoid.)
#
# Run order: vit_b_16_swag first (strongest form of the hypothesis -- if even that loses to the
# 0.8615 D1 baseline, the frozen-encoder thesis is dead for our data and the controls are moot),
# then efficientnet_b0_in1k to attribute any win to freezing rather than to ViT/SWAG.
#
# Note one variable this set does NOT hold constant: frozen encoders take 3-channel RGB, while the
# baseline takes our 5-channel stack. Probe 2 (cross-generator --rgb-only) supplies that corner.
ENCODERS = ("vit_b_16_swag", "vit_b_16_in1k", "efficientnet_b0_in1k")


def build_encoder(name):
    """Return (frozen feature extractor, preprocessing transform, feature dim)."""
    import torchvision.models as tvm

    if name == "vit_b_16_swag":
        w = tvm.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
        model = tvm.vit_b_16(weights=w)
        model.heads = torch.nn.Identity()
        dim = 768
    elif name == "vit_b_16_in1k":
        w = tvm.ViT_B_16_Weights.IMAGENET1K_V1
        model = tvm.vit_b_16(weights=w)
        model.heads = torch.nn.Identity()
        dim = 768
    elif name == "efficientnet_b0_in1k":
        # Same architecture as the trained baseline, so this arm isolates freezing alone.
        w = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = tvm.efficientnet_b0(weights=w)
        model.classifier = torch.nn.Identity()
        dim = 1280
    else:
        raise ValueError(name)

    model.eval().to(DEVICE)
    for p in model.parameters():
        p.requires_grad = False
    return model, w.transforms(), dim


def extract_features(encoder_name, manifest, cache_path, batch_size=32):
    """Extract and cache one mean-pooled-per-frame feature matrix per video."""
    if cache_path.exists():
        print(f"[cache] loading {cache_path.name}")
        d = np.load(cache_path, allow_pickle=True)
        return {k: d[k] for k in d.files}

    model, tf, dim = build_encoder(encoder_name)
    feats = {}
    for vid in tqdm(sorted(manifest), desc=f"extract[{encoder_name}]", ncols=80):
        frames = sorted(Path(vid).glob("frame_*.jpg"))
        if not frames:
            continue
        out = []
        for i in range(0, len(frames), batch_size):
            batch = torch.stack([tf(Image.open(f).convert("RGB")) for f in frames[i:i + batch_size]])
            with torch.no_grad():
                out.append(model(batch.to(DEVICE)).cpu().numpy())
        feats[vid] = np.concatenate(out).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **feats)
    print(f"[cache] wrote {cache_path} ({len(feats)} videos)")
    return feats


def main():
    ap = argparse.ArgumentParser(description="Frozen-encoder cross-generator probe")
    ap.add_argument("--encoder", default="vit_b_16_swag", choices=ENCODERS)
    ap.add_argument("--seed", type=int, default=42, help="base seed; fold seeds derived as in D1")
    ap.add_argument("--C", type=float, default=1.0, help="logistic regression inverse reg strength")
    args = ap.parse_args()

    manifest = load_manifest()
    by_gen = get_videos_by_generator(manifest)
    generators = [g for g in by_gen if g != "real"]
    fold_order = sorted(generators)

    out_dir = Path("results/frozen_probe")
    out_dir.mkdir(parents=True, exist_ok=True)
    feats = extract_features(args.encoder, manifest,
                             out_dir / f"features_{args.encoder}.npz")

    results = {}
    for held_out in fold_order:
        # Mirror cross_generator_experiment's per-fold seeding so the real test subset
        # matches D1's fold exactly and the two numbers are comparable.
        fold_seed = args.seed + 1000 * (fold_order.index(held_out) + 1)
        random.seed(fold_seed)
        real_test = random.sample(by_gen["real"], len(by_gen["real"]) // 3)
        real_test_set = set(real_test)

        train_vids = [v for v in by_gen["real"] if v not in real_test_set]
        for g in generators:
            if g != held_out:
                train_vids.extend(by_gen[g])

        X, y = [], []
        for v in train_vids:
            if v in feats:
                X.append(feats[v])
                y.append(np.full(len(feats[v]), manifest[v]["label"]))
        X = np.concatenate(X); y = np.concatenate(y)

        clf = LogisticRegression(max_iter=2000, C=args.C, n_jobs=-1)
        clf.fit(X, y)

        scores, labels = [], []
        for v in by_gen[held_out] + real_test:
            if v not in feats:
                continue
            scores.append(float(clf.predict_proba(feats[v])[:, 1].mean()))
            labels.append(manifest[v]["label"])

        auc = roc_auc_score(labels, scores) if len(set(labels)) > 1 else None
        acc = accuracy_score(labels, (np.array(scores) > 0.5).astype(int))
        results[held_out] = {"auc": auc, "accuracy": float(acc), "n_test_videos": len(labels)}
        print(f"  {held_out:24s} AUC={auc:.4f}  Acc={acc:.4f}  (n={len(labels)})")

    aucs = [r["auc"] for r in results.values() if r["auc"] is not None]
    payload = {"experiment": "frozen-encoder-probe", "encoder": args.encoder,
               "seed": args.seed, "C": args.C, "per_generator": results,
               "mean_auc": float(np.mean(aucs)), "median_auc": float(np.median(aucs)),
               "std_auc": float(np.std(aucs))}
    (out_dir / f"probe_{args.encoder}_seed{args.seed}.json").write_text(json.dumps(payload, indent=2))

    print(f"\n  MEAN AUC = {payload['mean_auc']:.4f}   median = {payload['median_auc']:.4f}   "
          f"std = {payload['std_auc']:.4f}")
    print(f"  (D1 baseline, trained 5-channel efficientnet_b0: mean 0.8615)")


if __name__ == "__main__":
    main()
