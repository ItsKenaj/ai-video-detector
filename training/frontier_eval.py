#!/usr/bin/env python3
"""
Frontier-generator evaluation — the last unanswered version of the phase-4 question.

Phase 4 asked "does this detector work on generators it was not trained on." Every answer so far
(D1, Step F, the probes) came from leave-one-generator-out over our own 16, all of which are
open-source and mostly older. This script asks it of the generators someone would actually upload:
Sora, Sora 2, Kling 2.1, Veo 2/3/3.1, Wan 2.1, Hunyuan, Mochi 1, Luma Ray2, Seedance 1 Pro,
Moonvalley Marey, Runway Gen-3 Alpha.

WHY THIS FITS ITS OWN MODEL RATHER THAN LOADING artifacts/frozen_swag_*:
`training/fit_frozen_model.py` fits on ALL 2389 videos including every real video, because that is
the correct deployable model. Using it here would score our real class in-sample -- it separates
the training set perfectly -- and every AUC would be inflated to near 1.0 by the real side alone.
So this fits on (real_train + all 16 generators) using the same fixed split as Step F, and scores
frontier clips against the 397 real videos the model never saw.

TWO CONTROLS, BOTH LOAD-BEARING. Read them before reading any headline number.

1. **Pika anchor (provenance).** Rapidata ships no real videos, so frontier clips are scored
   against OUR real class -- meaning real and fake differ in source corpus as well as in being
   generated. A high AUC could be provenance, not generation. But Rapidata also ships `pika` and
   `pika2.2`, and Pika is one of our 16. Our-Pika vs Rapidata-Pika, same model, bounds the shift.
   If Rapidata-Pika collapses relative to our-Pika (which scores ~0.99 held-out), the whole eval is
   measuring provenance and NO frontier number here may be reported.
   This bounds the shift for one generator; it is evidence, not proof, for the other twelve.

2. **Bitrate-only baseline.** The single most common shortcut in this literature (and the reason
   the kanzeus set was quarantined). If bitrate alone separates frontier clips from our real class
   nearly as well as the model does, the model's number is not about generation artifacts.

Also reported: the `Sora2-it2v` vs `Sora2-it2v-wo-watermark` pair, a free control for whether the
detector is keying on visible watermarks rather than generation traces.

Per project rule, results are reported PER GENERATOR. The mean over frontier generators is printed
last and should not be quoted alone.

Usage:
    python -m training.frontier_eval
    python -m training.frontier_eval --config both
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from preprocessing.extract_sequences import plan_video, extract_one
from training.cross_generator_experiment import load_manifest, get_videos_by_generator
from training.frozen_encoder_probe import build_encoder, DEVICE
from training.transfer_matrix_experiment import split_videos

EVAL_ROOT = Path("data/eval_frontier/videos")
OUT_DIR = Path("results/frontier_eval")
RGB_CACHE = Path("results/temporal_probe/features_seq_rgb.npz")
DIFF_CACHE = Path("results/temporal_probe/features_seq_diff_a10.npz")
SEQ_LEN, TARGET_FPS, ALPHA = 8, 8.0, 10.0


def video_vector(rgb_feats, diff_feats, key, config):
    v = rgb_feats[key].mean(0)
    if config == "both":
        v = np.concatenate([v, diff_feats[key].mean(0)])
    return v


def extract_frontier(config, cache_path):
    """Raw frontier videos -> one mean-pooled feature vector each.

    Uses the same plan_video/extract_one as training so the window length, stride and JPEG
    quantisation match what the encoder was fit on.
    """
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        print(f"[cache] {cache_path.name}: {len(d.files)} clips")
        return {k: d[k] for k in d.files}

    import random, shutil, tempfile
    encoder, tf, _ = build_encoder("vit_b_16_swag")
    feats, skipped = {}, 0
    vids = sorted(EVAL_ROOT.rglob("*.mp4"))
    for vp in tqdm(vids, desc="frontier", ncols=80):
        plan = plan_video(vp, SEQ_LEN, TARGET_FPS)
        if plan is None:
            skipped += 1
            continue
        tmp = Path(tempfile.mkdtemp(prefix="frontier_"))
        try:
            if extract_one(vp, tmp, plan, SEQ_LEN, random.Random(42)) is None:
                skipped += 1
                continue
            imgs = [Image.open(f).convert("RGB") for f in sorted(tmp.glob("frame_*.jpg"))]
            with torch.no_grad():
                rgb = encoder(torch.stack([tf(i) for i in imgs]).to(DEVICE)).cpu().numpy()
            vec = rgb.mean(0)
            arrs = [np.asarray(i, dtype=np.float32) for i in imgs]
            diffs = [Image.fromarray(np.clip(ALPHA * (b - a) + 128.0, 0, 255).astype(np.uint8))
                     for a, b in zip(arrs, arrs[1:])]
            with torch.no_grad():
                dv = encoder(torch.stack([tf(i) for i in diffs]).to(DEVICE)).cpu().numpy()
            # Always cache both halves so --config can change without re-extracting.
            feats[str(vp)] = np.concatenate([vec, dv.mean(0)]).astype(np.float32)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **feats)
    print(f"[cache] wrote {cache_path} ({len(feats)} clips, {skipped} skipped as too short)")
    return feats


def bitrate_of(path):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=bit_rate",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out) if out and out != "N/A" else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="Frontier-generator evaluation")
    ap.add_argument("--config", default="rgb", choices=("rgb", "both"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    man = load_manifest()
    rgb = np.load(RGB_CACHE, allow_pickle=True)
    dif = np.load(DIFF_CACHE, allow_pickle=True)
    # Require a video to be present in BOTH caches even in rgb mode, so the --config arms are fit
    # on an identical video set. Otherwise an rgb-vs-both comparison would differ in sample as well
    # as in features -- the same trap `--rgb-only` was written to avoid in cross_generator_experiment.
    keys = [k for k in rgb.files if k in man and k in dif.files]

    by_gen = get_videos_by_generator({k: man[k] for k in keys})
    gens = sorted(g for g in by_gen if g != "real")
    # Reuse Step F's split helper (not D1's per-fold resampling) so real_test here is the SAME 397
    # videos that the transfer matrix held out. That makes the "our 16 generators" reference block
    # below directly comparable to the Step F numbers already in HANDOFF.md.
    train, test = split_videos(by_gen, {k: 1 for k in keys}, args.seed)
    real_train, real_test = train["real"], test["real"]

    # Fit on real_train + ALL 16 generators -- no generator is held out, because the held-out
    # generators in this experiment are the frontier ones, which live outside the manifest entirely.
    tv = real_train + [v for g in gens for v in train[g]]
    X = np.stack([video_vector(rgb, dif, k, args.config) for k in tv])
    y = np.array([man[k]["label"] for k in tv])
    # class_weight balanced matches every other phase-4 frozen-feature fit; frames/clips per
    # generator vary ~20x, so an unweighted fit would silently weight generators by clip length.
    clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(X, y)
    print(f"config={args.config}  fit on {len(tv)} videos  |  real_test held out: {len(real_test)}")

    # ONE negative class for every AUC in this script -- our 397 held-out real videos. Every
    # generator (ours and frontier) is scored against the same negatives, which is what makes the
    # frontier-vs-ours comparison meaningful rather than two unrelated numbers.
    real_X = np.stack([video_vector(rgb, dif, k, args.config) for k in real_test])
    real_scores = clf.predict_proba(real_X)[:, 1]

    # In-distribution reference. These generators ARE in training, so these are upper bounds, not
    # generalization estimates -- their job is to give the frontier numbers a same-model, same-
    # negatives yardstick, and to supply the our-Pika half of the provenance anchor below.
    print("\n-- reference: our 16 training generators (held-out videos) --")
    ours = {}
    for g in gens:
        gX = np.stack([video_vector(rgb, dif, k, args.config) for k in test[g]])
        s = clf.predict_proba(gX)[:, 1]
        ours[g] = float(roc_auc_score([1] * len(s) + [0] * len(real_scores),
                                      list(s) + list(real_scores)))
    for g in sorted(ours, key=lambda g: -ours[g]):
        print(f"  {g:28s}{ours[g]:.4f}")

    # Frontier
    dim = X.shape[1]
    ff = extract_frontier(args.config, OUT_DIR / "features_frontier.npz")
    print(f"\n-- frontier generators (never trained on) --")
    front, per_clip = {}, {}
    for gdir in sorted(EVAL_ROOT.iterdir()):
        if not gdir.is_dir():
            continue
        # Directory name is the generator label; the ingest script derived it from the Rapidata
        # filename convention or the Video_Reality_Test folder name.
        vecs = [ff[k] for k in ff if Path(k).parent.name == gdir.name]
        if not vecs:
            continue
        V = np.stack(vecs)
        # The cache always stores [rgb || diff] so --config can change without re-extracting
        # (extraction is the expensive step). In rgb mode, slice off the diff half to match the
        # fitted model's dimensionality -- rgb occupies the FIRST `dim` columns by construction.
        V = V[:, :dim] if args.config == "rgb" else V
        s = clf.predict_proba(V)[:, 1]
        front[gdir.name] = {
            "auc": float(roc_auc_score([1] * len(s) + [0] * len(real_scores),
                                       list(s) + list(real_scores))),
            "n": len(s), "mean_score": float(s.mean()),
            "detected_at_0.5": float((s > 0.5).mean()),
        }
        per_clip[gdir.name] = [float(v) for v in s]
    for g in sorted(front, key=lambda g: -front[g]["auc"]):
        r = front[g]
        print(f"  {g:28s}AUC={r['auc']:.4f}  n={r['n']:4d}  "
              f"mean_score={r['mean_score']:.3f}  caught@0.5={r['detected_at_0.5']:.1%}")

    # --- Control 1: Pika anchor ---
    print("\n-- CONTROL 1: Pika anchor (provenance shift) --")
    anchor = {"ours_Pika": ours.get("Pika")}
    for k in ("pika", "pika2.2"):
        if k in front:
            anchor[f"rapidata_{k}"] = front[k]["auc"]
    for k, v in anchor.items():
        print(f"  {k:28s}{v if v is None else f'{v:.4f}'}")
    if anchor.get("ours_Pika") and anchor.get("rapidata_pika"):
        shift = anchor["rapidata_pika"] - anchor["ours_Pika"]
        print(f"  provenance shift (rapidata_pika - ours_Pika) = {shift:+.4f}")
        print("  -> frontier numbers are interpretable only if this is small." if abs(shift) < 0.10
              else "  -> LARGE SHIFT: treat every frontier number here as unreliable.")

    # --- Control 2: bitrate-only baseline ---
    print("\n-- CONTROL 2: bitrate-only baseline --")
    # The frame caches are keyed by extracted-frame directory, not by source mp4, so recover the
    # original file paths from the sequence manifest in order to ffprobe them.
    seq = json.loads(Path("data/features_seq/sequence_manifest.json").read_text())["videos"]
    src = {p.replace("features_seq", "features"): info["source_video"] for p, info in seq.items()}
    real_br = [b for b in (bitrate_of(src[k]) for k in real_test if k in src) if b]
    br = {}
    for gdir in sorted(EVAL_ROOT.iterdir()):
        if not gdir.is_dir():
            continue
        gb = [b for b in (bitrate_of(p) for p in sorted(gdir.glob("*.mp4"))) if b]
        if gb and real_br:
            br[gdir.name] = float(roc_auc_score([1] * len(gb) + [0] * len(real_br), gb + real_br))
    for g in sorted(br, key=lambda g: -br[g]):
        gap = front[g]["auc"] - br[g] if g in front else None
        print(f"  {g:28s}bitrate-AUC={br[g]:.4f}" + (f"   model-minus-bitrate={gap:+.4f}" if gap is not None else ""))

    aucs = [v["auc"] for v in front.values()]
    print(f"\n  frontier mean AUC = {np.mean(aucs):.4f}   median = {np.median(aucs):.4f}   "
          f"min = {min(aucs):.4f}   (report per-generator, not this mean)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"frontier_eval_{args.config}_seed{args.seed}.json").write_text(json.dumps(
        {"config": args.config, "seed": args.seed, "our_generators": ours,
         "frontier": front, "pika_anchor": anchor, "bitrate_baseline": br,
         "per_clip_scores": per_clip, "n_real_test": len(real_test)}, indent=2))
    print(f"  wrote {OUT_DIR}/frontier_eval_{args.config}_seed{args.seed}.json")


if __name__ == "__main__":
    main()
