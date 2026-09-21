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

PROFILE SWEEP (added 2026-08-19): the original run fixed the height at 360 and varied only CRF,
which answers "does it survive compression" but not "which single profile should we canonicalize
*to*". Those are different questions: canonicalization needs the profile that removes bitrate as an
information channel while destroying the least signal, and 360p was chosen here as a stress test,
not as a candidate. `--profiles H:CRF ...` sweeps (height, CRF) pairs so the canon is picked on
measurement. `--crfs`/`--height` still work and are equivalent to a sweep at one height.

`H:bRATE` (e.g. `720:b2M`) selects a CONSTANT-BITRATE profile instead. Added 2026-08-19 because the
first sweep failed its own gate: mean bitrate-AUC fell 0.8182 -> 0.58 under CRF, but the **max**
across generators stayed at 0.79-0.81, i.e. no CRF profile removed the encoding channel everywhere.
CRF holds quality constant, not rate, so a complex clip still emits more bits and content
complexity keeps leaking into bitrate. CBR pins the rate and should collapse the max too. Two rates
are swept rather than one for the same reason two CRF levels were: a single rate cannot separate
"CBR works" from "that rate happened to be harmless".

Usage:
    python -m training.compression_robustness --per-generator 40
    python -m training.compression_robustness --crfs 28 --per-generator 20   # quick pass
    python -m training.compression_robustness --profiles 720:23 480:23 360:28   # canon selection
"""

import argparse
import json
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

# One definition of transcode(), shared with the serving path, so this experiment and the
# deployed detector provably cannot drift apart in how they re-encode video.
from preprocessing.extract_canonical_features import transcode
from preprocessing.extract_sequences import plan_video, extract_one
from training.cross_generator_experiment import load_manifest, get_videos_by_generator
from training.frozen_encoder_probe import build_encoder, DEVICE
from training.operating_point import three_way_split, vec, threshold_at_fpr

EVAL_ROOT = Path("data/eval_frontier/videos")
RGB_CACHE = Path("results/temporal_probe/features_seq_rgb.npz")
DIFF_CACHE = Path("results/temporal_probe/features_seq_diff_a10.npz")
OUT_DIR = Path("results/compression")
SEQ_LEN, TARGET_FPS, ALPHA = 8, 8.0, 10.0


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
    ap.add_argument("--profiles", nargs="+", default=None, metavar="H:CRF",
                    help="candidate canonical profiles, e.g. 720:23 480:23 360:28. "
                         "Overrides --crfs/--height when given.")
    ap.add_argument("--per-generator", type=int, default=40)
    ap.add_argument("--n-real", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None, help="suffix for the output filename")
    # Cache overrides, so the model/threshold can come from CANONICAL features rather than pristine
    # ones -- required for the control below, which must use the threshold it is testing.
    ap.add_argument("--rgb-cache", default=str(RGB_CACHE))
    ap.add_argument("--diff-cache", default=str(DIFF_CACHE))
    # THE FALSIFYING CONTROL for input canonicalization. Validation clips are canonicalized from a
    # PRISTINE source, but a real upload has already been mangled by the platform it came from
    # before we ever see it -- so serving applies the canon transcode to degraded input, which is
    # not what the threshold was fitted on. If canonicalization genuinely absorbs encoding history,
    # mangling first and then canonicalizing must land on the same score distribution as
    # canonicalizing a pristine file. If it does not, canonicalization has only MOVED the problem
    # and the approach fails. Pass e.g. --pre-mangle 360:28.
    ap.add_argument("--pre-mangle", default=None, metavar="H:CRF",
                    help="degrade every clip through this profile BEFORE the arm's own transcode")
    args = ap.parse_args()

    # An "arm" is (name, height, crf); crf=None means score the source file untouched. Building the
    # list up front keeps the scoring loop below identical for both the CRF-sweep and profile-sweep
    # entry points -- the two differ only in which arms they enumerate.
    def parse_profile(spec):
        h, q = spec.split(":")
        if q.lower().startswith("b"):                 # e.g. 720:b2M -> constant 2 Mbps
            return (f"h{h}_{q}", int(h), None, q[1:])
        return (f"h{h}_crf{int(q)}", int(h), int(q), None)

    if args.profiles:
        arms = [("original", None, None, None)] + [parse_profile(p) for p in args.profiles]
    else:
        arms = [("original", None, None, None)] + [(f"crf{c}", args.height, c, None)
                                                   for c in args.crfs]

    man = load_manifest()
    rgb_c = np.load(args.rgb_cache, allow_pickle=True)
    dif_c = np.load(args.diff_cache, allow_pickle=True)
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
    print(f"model fit on {len(fit_vids)} videos; threshold={threshold:.4f} (5% FPR on val)")
    print(f"features: {Path(args.rgb_cache).name}"
          + (f"   PRE-MANGLE: {args.pre_mangle}" if args.pre_mangle else "") + "\n")

    mangle = None
    if args.pre_mangle:
        mh, mc = args.pre_mangle.split(":")
        mangle = (int(mh), int(mc))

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
        # arm "original" reuses the source files; every other arm transcodes them first
        for arm, height, crf, rate in arms:
            scores, brs = {}, {}
            # Wall-clock per transcode becomes per-request latency once a profile is canonicalized,
            # so it is a selection criterion, not just diagnostics.
            t_spent, t_count = 0.0, 0

            def process(name, paths):
                nonlocal t_spent, t_count
                out_s, out_b = [], []
                for p in tqdm(paths, desc=f"{arm}/{name}", ncols=80, leave=False):
                    use = p
                    if mangle is not None:
                        # Simulate the platform re-encode an upload has already suffered. Applied to
                        # EVERY arm including "original", so the arms differ only in what we do on
                        # top of it -- which is the comparison the control needs.
                        mdst = work / f"{name}_{p.stem}_{arm}_mangled.mp4"
                        if not transcode(p, mdst, mangle[1], mangle[0]):
                            continue
                        use = mdst
                    if height is not None:
                        dst = work / f"{name}_{p.stem}_{arm}.mp4"
                        t0 = time.time()
                        ok = transcode(use, dst, crf, height, rate)
                        t_spent += time.time() - t0
                        t_count += 1
                        if mangle is not None:
                            use.unlink(missing_ok=True)
                        if not ok:
                            continue
                        use = dst
                    v = encode_clip(encoder, tf, use)
                    if v is None:
                        continue
                    out_s.append(float(clf.predict_proba(v.reshape(1, -1))[0, 1]))
                    b = bitrate_of(use)
                    if b:
                        out_b.append(b)
                    if height is not None or mangle is not None:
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
            arm_res["_height"], arm_res["_crf"], arm_res["_bitrate"] = height, crf, rate
            arm_res["_transcode_sec_per_clip"] = (t_spent / t_count) if t_count else 0.0
            results[arm] = arm_res
            aucs = [v["auc"] for k, v in arm_res.items() if not k.startswith("_")]
            print(f"{arm:12s} mean AUC {np.mean(aucs):.4f}  min {min(aucs):.4f}  "
                  f"real FPR {arm_res['_real_fpr']:.3f}  "
                  f"transcode {arm_res['_transcode_sec_per_clip']:.2f}s/clip")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    # ---- report ----
    arm_names = list(results)
    aucs_of = lambda a: [v["auc"] for k, v in results[a].items() if not k.startswith("_")]
    brs_of = lambda a: [v["bitrate_auc"] for k, v in results[a].items()
                        if not k.startswith("_") and v["bitrate_auc"]]

    print(f"\n{'generator':26s}" + "".join(f"{a:>12s}" for a in arm_names) + f"{'bitrate-AUC (orig -> last)':>30s}")
    for g in sorted(gen_paths, key=lambda g: results[arm_names[0]].get(g, {}).get("auc", 0)):
        if g not in results[arm_names[0]]:
            continue
        row = f"{g:26s}" + "".join(f"{results[a][g]['auc']:12.4f}" for a in arm_names)
        b0, b1 = results[arm_names[0]][g]["bitrate_auc"], results[arm_names[-1]][g]["bitrate_auc"]
        row += f"{b0:19.4f} -> {b1:.4f}" if b0 and b1 else ""
        print(row)

    print(f"\n{'':26s}" + "".join(f"{a:>12s}" for a in arm_names))
    for label, fn in (("mean AUC", np.mean), ("min AUC", min)):
        print(f"{label:26s}" + "".join(f"{fn(aucs_of(a)):12.4f}" for a in arm_names))
    # Mean AND max bitrate-AUC: canonicalization requires bitrate to carry no generator information,
    # and a mean near 0.5 can still hide one generator the profile failed to normalize. The max is
    # the gating number for choosing a canonical profile.
    for label, fn in (("mean bitrate-AUC", np.mean), ("max bitrate-AUC", max)):
        print(f"{label:26s}" + "".join(f"{fn(brs_of(a)):12.4f}" for a in arm_names))
    print(f"{'real-video FPR':26s}" + "".join(f"{results[a]['_real_fpr']:12.4f}" for a in arm_names))
    print(f"{'transcode sec/clip':26s}" + "".join(
        f"{results[a]['_transcode_sec_per_clip']:12.2f}" for a in arm_names))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.tag or (f"profiles_seed{args.seed}" if args.profiles else f"h{args.height}_seed{args.seed}")
    out = OUT_DIR / f"compression_{tag}.json"
    out.write_text(json.dumps({"arms": [{"name": n, "height": h, "crf": c, "bitrate": b}
                                        for n, h, c, b in arms],
                               "crfs": args.crfs, "height": args.height, "profiles": args.profiles,
                               "pre_mangle": args.pre_mangle, "rgb_cache": args.rgb_cache,
                               "per_generator": args.per_generator, "n_real": len(real_paths),
                               "threshold": threshold, "results": results}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
