#!/usr/bin/env python3
"""
Compression robustness — the last untested axis, and the clean settlement of the bitrate confound.

TWO QUESTIONS, ONE EXPERIMENT.

**1. Does the detector survive re-encoding?** Every real upload is transcoded — by the platform it
came from, by the browser, by our own pipeline. The model reads sub-perceptual structure (the
inter-frame difference branch especially), and lossy re-encoding is exactly the operation that
destroys sub-perceptual structure. This has never been tested. He et al. specifically report that
temporal features survive H.265 compression better than spatial ones; if that holds here it matters,
because our best model is mostly spatial.

**2. Is the frontier result contaminated by bitrate?** The frontier eval found that raw bitrate
alone separates several generators from our real class *better than the model does* (kling 0.9915
vs model 0.9556; also seedance, marey, Sora2-it2v). Three indirect arguments said the model is not
exploiting it — r(bitrate-AUC, model-AUC) = 0.008 across 17 generators; where bitrate is at chance
the model still scores 0.979; and across the Sora2 watermark pair bitrate-AUC collapses 28 points
while the model drops 5.4. Those are strong but circumstantial.

**Transcoding every clip to one common encoding profile settles it directly.** Afterwards bitrate
carries no generator information by construction, so any surviving AUC cannot be a compression
shortcut. If the numbers hold up, the indirect arguments are confirmed; if they collapse on exactly
the contaminated generators, we learned the eval was measuring encoding after all.

DESIGN NOTES:

- **Real videos are transcoded too, with identical settings.** Transcoding only the AI clips would
  replace one encoding asymmetry with another, in the opposite direction. The point is a common
  profile, not lighter compression.
- **A fixed output resolution.** Bitrate and resolution are correlated in the source data (1920x1080
  kling at 21.5 Mbps vs 336x192 OpensoraV2 at 0.48 Mbps); normalising bitrate while leaving
  resolution free would leave the confound half-open.
- **Two CRF levels**, not one: a mild one representing ordinary platform re-encoding and an
  aggressive one representing a worst case. A single level cannot distinguish "robust" from "we
  happened to pick a harmless setting".
- **Subsampled per generator** to keep the run to ~1 hour. Sampling is seeded and takes the first N
  after a seeded shuffle, so re-runs hit the same clips.

Usage:
    python -m training.compression_robustness --per-generator 40
    python -m training.compression_robustness --crfs 28 --per-generator 20   # quick pass
"""

import argparse
import json
import random
import shutil
import subprocess
import tempfile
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
from training.operating_point import three_way_split, vec, threshold_at_fpr

EVAL_ROOT = Path("data/eval_frontier/videos")
RGB_CACHE = Path("results/temporal_probe/features_seq_rgb.npz")
DIFF_CACHE = Path("results/temporal_probe/features_seq_diff_a10.npz")
OUT_DIR = Path("results/compression")
SEQ_LEN, TARGET_FPS, ALPHA = 8, 8.0, 10.0


def transcode(src, dst, crf, height):
    """Re-encode to a common profile: H.264, fixed height, fixed CRF, fixed fps.

    `-vf scale=-2:H` keeps the aspect ratio while forcing the height (the -2 rounds width to an even
    number, which H.264 requires). Audio is dropped: it is never read by the model and only adds
    time. `-preset veryfast` because encoding quality of the *transcode itself* is not the variable
    under study -- CRF is.
    """
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-vf", f"scale=-2:{height}", "-c:v", "libx264", "-crf", str(crf),
         "-preset", "veryfast", "-an", str(dst)],
        capture_output=True, text=True, timeout=180)
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 0


def encode_clip(encoder, tf, path):
    """Raw video -> [rgb || diff] video-level vector, identical pipeline to the frontier eval."""
    plan = plan_video(path, SEQ_LEN, TARGET_FPS)
    if plan is None:
        return None
    tmp = Path(tempfile.mkdtemp(prefix="crf_"))
    try:
        if extract_one(path, tmp, plan, SEQ_LEN, random.Random(42)) is None:
            return None
        imgs = [Image.open(f).convert("RGB") for f in sorted(tmp.glob("frame_*.jpg"))]
        with torch.no_grad():
            rgb = encoder(torch.stack([tf(i) for i in imgs]).to(DEVICE)).cpu().numpy()
        arrs = [np.asarray(i, dtype=np.float32) for i in imgs]
        diffs = [Image.fromarray(np.clip(ALPHA * (b - a) + 128.0, 0, 255).astype(np.uint8))
                 for a, b in zip(arrs, arrs[1:])]
        with torch.no_grad():
            dv = encoder(torch.stack([tf(i) for i in diffs]).to(DEVICE)).cpu().numpy()
        return np.concatenate([rgb.mean(0), dv.mean(0)]).astype(np.float32)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def bitrate_of(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=bit_rate",
                              "-of", "default=nw=1:nk=1", str(path)],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out) if out and out != "N/A" else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="Compression robustness / bitrate-confound settlement")
    ap.add_argument("--crfs", type=int, nargs="+", default=[28, 38],
                    help="28 ~ ordinary platform re-encode; 38 ~ aggressive worst case")
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--per-generator", type=int, default=40)
    ap.add_argument("--n-real", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    man = load_manifest()
    rgb_c = np.load(RGB_CACHE, allow_pickle=True)
    dif_c = np.load(DIFF_CACHE, allow_pickle=True)
    keys = [k for k in rgb_c.files if k in man and k in dif_c.files]
    by_gen = get_videos_by_generator({k: man[k] for k in keys})
    gens = sorted(g for g in by_gen if g != "real")
    tr, va, te = three_way_split(by_gen, args.seed)

    # Same model as the shipped artifact: fit on train, threshold from real validation at 5% FPR.
    fit_vids = tr["real"] + [v for g in gens for v in tr[g]]
    X = np.stack([vec(rgb_c, dif_c, k, "both") for k in fit_vids])
    y = np.array([man[k]["label"] for k in fit_vids])
    clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(X, y)
    threshold = threshold_at_fpr(
        clf.predict_proba(np.stack([vec(rgb_c, dif_c, k, "both") for k in va["real"]]))[:, 1], 0.05)
    print(f"model fit on {len(fit_vids)} videos; threshold={threshold:.4f} (5% FPR on val)\n")

    # --- choose the clips ---
    rng = random.Random(args.seed)
    seq = json.loads(Path("data/features_seq/sequence_manifest.json").read_text())["videos"]
    src_of = {p.replace("features_seq", "features"): i["source_video"] for p, i in seq.items()}
    real_paths = [Path(src_of[k]) for k in te["real"] if k in src_of]
    rng.shuffle(real_paths)
    real_paths = real_paths[:args.n_real]

    gen_paths = {}
    for gdir in sorted(EVAL_ROOT.iterdir()):
        if not gdir.is_dir():
            continue
        v = sorted(gdir.glob("*.mp4"))
        rng.shuffle(v)
        gen_paths[gdir.name] = v[:args.per_generator]

    encoder, tf, _ = build_encoder("vit_b_16_swag")
    work = Path(tempfile.mkdtemp(prefix="crf_work_"))
    results = {}

    try:
        # arm "original" reuses the source files; each CRF arm transcodes them first
        for arm in ["original"] + [f"crf{c}" for c in args.crfs]:
            crf = None if arm == "original" else int(arm[3:])
            scores, brs = {}, {}

            def process(name, paths):
                out_s, out_b = [], []
                for p in tqdm(paths, desc=f"{arm}/{name}", ncols=80, leave=False):
                    use = p
                    if crf is not None:
                        dst = work / f"{name}_{p.stem}_{crf}.mp4"
                        if not transcode(p, dst, crf, args.height):
                            continue
                        use = dst
                    v = encode_clip(encoder, tf, use)
                    if v is None:
                        continue
                    out_s.append(float(clf.predict_proba(v.reshape(1, -1))[0, 1]))
                    b = bitrate_of(use)
                    if b:
                        out_b.append(b)
                    if crf is not None:
                        use.unlink(missing_ok=True)   # keep peak disk usage flat
                return out_s, out_b

            scores["real"], brs["real"] = process("real", real_paths)
            for g, paths in gen_paths.items():
                scores[g], brs[g] = process(g, paths)

            arm_res = {}
            for g in gen_paths:
                s, r = scores[g], scores["real"]
                if not s or not r:
                    continue
                lab = [1] * len(s) + [0] * len(r)
                arm_res[g] = {
                    "auc": float(roc_auc_score(lab, s + r)),
                    "tpr_at_threshold": float(np.mean(np.array(s) > threshold)),
                    # Bitrate AUC on the SAME clips. After transcoding this should collapse toward
                    # 0.5 by construction -- if it does not, the common profile did not take.
                    "bitrate_auc": (float(roc_auc_score([1] * len(brs[g]) + [0] * len(brs["real"]),
                                                        brs[g] + brs["real"]))
                                    if brs[g] and brs["real"] else None),
                    "n": len(s),
                }
            arm_res["_real_fpr"] = float(np.mean(np.array(scores["real"]) > threshold))
            results[arm] = arm_res
            aucs = [v["auc"] for k, v in arm_res.items() if not k.startswith("_")]
            print(f"{arm:10s} mean AUC {np.mean(aucs):.4f}  min {min(aucs):.4f}  "
                  f"real FPR {arm_res['_real_fpr']:.3f}")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    # ---- report ----
    arms = list(results)
    print(f"\n{'generator':26s}" + "".join(f"{a:>12s}" for a in arms) + f"{'bitrate-AUC (orig -> last)':>30s}")
    for g in sorted(gen_paths, key=lambda g: results[arms[0]].get(g, {}).get("auc", 0)):
        if g not in results[arms[0]]:
            continue
        row = f"{g:26s}" + "".join(f"{results[a][g]['auc']:12.4f}" for a in arms)
        b0, b1 = results[arms[0]][g]["bitrate_auc"], results[arms[-1]][g]["bitrate_auc"]
        row += f"{b0:19.4f} -> {b1:.4f}" if b0 and b1 else ""
        print(row)

    print(f"\n{'':26s}" + "".join(f"{a:>12s}" for a in arms))
    for label, fn in (("mean AUC", np.mean), ("min AUC", min)):
        print(f"{label:26s}" + "".join(
            f"{fn([v['auc'] for k, v in results[a].items() if not k.startswith('_')]):12.4f}"
            for a in arms))
    print(f"{'mean bitrate-AUC':26s}" + "".join(
        f"{np.mean([v['bitrate_auc'] for k, v in results[a].items() if not k.startswith('_') and v['bitrate_auc']]):12.4f}"
        for a in arms))
    print(f"{'real-video FPR':26s}" + "".join(f"{results[a]['_real_fpr']:12.4f}" for a in arms))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"compression_h{args.height}_seed{args.seed}.json"
    out.write_text(json.dumps({"crfs": args.crfs, "height": args.height,
                               "per_generator": args.per_generator, "n_real": len(real_paths),
                               "threshold": threshold, "results": results}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
