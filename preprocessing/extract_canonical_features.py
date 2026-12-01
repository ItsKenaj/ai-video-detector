#!/usr/bin/env python3
"""
Extract features from video CANONICALIZED to one fixed encoding profile.

WHY THIS EXISTS — the ship-blocker it is built to close.

`training/compression_robustness.py` measured that under ordinary re-encoding the model's mean AUC
falls only 3.7 points (0.9338 -> 0.9012) but **TPR at the shipped threshold falls 40 points**
(0.804 -> 0.629), because compression shifts the entire score distribution downward. The shipped
threshold was picked at `inference/export_frozen_artifact.py:90` as a quantile of *pristine* real
validation scores, and re-encoding is the normal case for an upload, not an edge case. So the live
service has been operating at an FPR/TPR its own manifest does not describe.

WHY CANONICALIZATION RATHER THAN JUST RE-DERIVING THE THRESHOLD ON COMPRESSED DATA.

The obvious fix is to refit the threshold on transcoded validation video. That fails in the mirror
direction. Compression pushes scores *down*, so a threshold fitted on compressed real video sits
*lower*; feed it a pristine upload and the false-positive rate rises above target — falsely calling
a real video AI-generated, which this project has repeatedly identified as the more damaging error.
Re-fitting one number trades one failure mode for its reflection, because the underlying problem is
not where the cut sits but that the *input encoding is uncontrolled*.

Transcoding every input to one fixed profile removes the free variable. If the threshold and
calibrator are derived on validation video passed through the identical transcode this module
applies at serving time, then train-time and serve-time encoding are matched **by construction**,
and the FPR guarantee holds for every input regardless of how it was encoded before it reached us.

THE PRICE. Going in, this was expected to cost the pristine-input operating point (~3.3 AUC points,
`original` 0.9338 vs `crf28` 0.9012) and to be worth paying anyway, on the grounds that a guarantee
holding for every input beats a better number holding only for inputs we never receive. **The
profile sweep below made that trade almost moot**: at the selected canon the mean cost is 0.08
points and the worst-generator AUC actually IMPROVES by 4.9. The remaining real cost is one
transcode per request, measured at 0.36s/clip. The original reasoning is kept here because it is
why the sweep was run at all -- had the cost been 3.3 points, canonicalizing would still have been
the right call.

MATCHING THE EXISTING CACHES, so a canonical-vs-pristine comparison isolates the encoding.

- In-distribution clips reuse the **start offset recorded in `sequence_manifest.json`** rather than
  redrawing one. `extract_one` normally picks a random start, so a fresh draw would make the
  canonical cache differ from the pristine cache in *two* ways — transcode and window position —
  and no clean read on the transcode would be possible. Keys and array shapes match
  `results/temporal_probe/features_seq_{rgb,diff_a10}.npz` exactly, so downstream scripts need a
  path change and nothing else.
- Frontier clips redraw with `random.Random(42)`, which is precisely what
  `training/frontier_eval.py:95` did, so that cache is matched by construction too.

THE SELECTED CANON IS 720p / 8 Mbps CBR, chosen by sweeping profiles through
`training/compression_robustness.py` (results/compression/compression_{profiles,cbr,cbr8}_seed42.json):

    profile          mean AUC   min AUC   max bitrate-AUC
    untranscoded      0.9338     0.7938        0.9792
    720p / CRF 23     0.9109     0.7623        0.8072
    720p / 4M CBR     0.9263     0.8403        0.5818
    720p / 8M CBR     0.9330     0.8430        0.6100   <- canon

At 8M the mean AUC has saturated back to the untranscoded value (a 0.08-point cost, not the ~3.3
points a 360p/CRF28 canon would have cost) and the MINIMUM is 4.9 points BETTER than untranscoded,
because normalising the encoding removes a confound that was actively depressing the worst
generator. Canonicalization is close to free here; that is a measured result, not an assumption.

Usage:
    python -m preprocessing.extract_canonical_features --height 720 --bitrate 8M
    python -m preprocessing.extract_canonical_features --height 720 --bitrate 8M --set frontier
    python -m preprocessing.extract_canonical_features                      # control: no transcode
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

from preprocessing.extract_sequences import plan_video, extract_one
from inference.encoder import build_encoder, DEVICE

EVAL_ROOT = Path("data/eval_frontier/videos")
SEQ_MANIFEST = Path("data/features_seq/sequence_manifest.json")
OUT_DIR = Path("results/canonical")
SEQ_LEN_DEFAULT, TARGET_FPS, ALPHA = 8, 8.0, 10.0
# Module-level so clip_features / encode_frames stay call-site light; main() may override
# for the L=16 ablation without forking this file.
SEQ_LEN = SEQ_LEN_DEFAULT
# Deterministic-by-construction encoder settings; see transcode() for why threads=1 is required.
PRESET, THREADS = "veryfast", 1
FLUSH_EVERY = 200          # videos between cache flushes; see the resume note in extract_set()


def transcode(src, dst, crf, height, rate=None, preset=PRESET, threads=THREADS):
    """Re-encode to a common profile: H.264, fixed height, fixed bitrate (or fixed CRF).

    `-vf scale=-2:H` keeps the aspect ratio while forcing the height (the -2 rounds width to an even
    number, which H.264 requires). Audio is dropped: it is never read by the model and only adds
    time.

    **`-threads 1` IS LOAD-BEARING, not a performance knob.** x264's frame-level threading is
    nondeterministic: encoding the same input three times produced three different md5s, so the same
    upload scored differently on each attempt -- measured spread 0.026 on a borderline clip, and
    **4% of clips flipped verdict when scored twice**. That breaks the reproducibility this file's
    callers assume and would let a public service answer "AI" and "real" for one file. Neither
    `sliced-threads=1` nor x264's `deterministic=1` fixed it; only `-threads 1` did (bit-exact over
    three runs). `-preset ultrafast` was tried as a way to buy the speed back (0.55 s/clip single-threaded
    vs 1.92 for veryfast) and REJECTED on measurement: it holds the CBR target less tightly, so
    bitrate variance returns (max bitrate-AUC 0.62 -> 0.90) and mean AUC drops 1.3 points. The
    encoder preset is not a free performance knob here -- it changes how well the rate is pinned,
    which is the whole mechanism canonicalization relies on. 1.92 s/clip is the honest cost.

    Frame rate is deliberately NOT forced. plan_video() derives its stride from the source fps to
    time-match the window across clips; resampling fps here would change which frames a clip yields
    and confound the encoding change with a sampling change.
    """
    if rate is not None:
        # CONSTANT bitrate, which is what the profile sweep selected. CRF holds *quality* constant,
        # so a complex clip still emits more bits and content complexity keeps leaking into bitrate
        # -- measured: max bitrate-AUC stayed at 0.81 under CRF but fell to 0.61 under CBR. CBR also
        # turned out to preserve MORE signal, not less (mean AUC 0.9330 at 720p/8M vs 0.9109 at
        # 720p/CRF23), because CRF transcoding introduced a fresh confound in the opposite
        # direction: Sora 2 content is cheap to encode, so at fixed quality it landed at lower
        # bitrate than real video and its AUC was actively depressed.
        q = ["-b:v", rate, "-minrate", rate, "-maxrate", rate, "-bufsize", rate]
    else:
        q = ["-crf", str(crf)]
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-vf", f"scale=-2:{height}", "-c:v", "libx264", *q,
         "-preset", preset, "-threads", str(threads), "-an", str(dst)],
        capture_output=True, text=True, timeout=180)
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 0


class _FixedStart:
    """An rng stand-in that hands `extract_one` a predetermined start offset.

    `extract_one(..., rng)` draws `start = rng.randint(0, total - span)`. Passing this instead of a
    real Random reuses the offset recorded when `data/features_seq/` was built, which is what keeps
    the canonical cache comparable to the pristine one. The clamp matters because a transcode can
    change the reported frame count by a frame or two (container rounding), and an out-of-range
    start would silently truncate the window.
    """

    def __init__(self, start):
        self.start = start

    def randint(self, lo, hi):
        return max(lo, min(self.start, hi))


def encode_frames(encoder, tf, frame_dir):
    """Frame directory -> (rgb [T,768], diff [T-1,768]) frozen-encoder features.

    Both halves are always computed and cached so that `--config rgb` vs `both` can change later
    without re-extracting -- the same reasoning as frontier_eval.py:107.
    """
    imgs = [Image.open(f).convert("RGB") for f in sorted(frame_dir.glob("frame_*.jpg"))]
    with torch.no_grad():
        rgb = encoder(torch.stack([tf(i) for i in imgs]).to(DEVICE)).cpu().numpy()
    arrs = [np.asarray(i, dtype=np.float32) for i in imgs]
    diffs = [Image.fromarray(np.clip(ALPHA * (b - a) + 128.0, 0, 255).astype(np.uint8))
             for a, b in zip(arrs, arrs[1:])]
    with torch.no_grad():
        dv = encoder(torch.stack([tf(i) for i in diffs]).to(DEVICE)).cpu().numpy()
    return rgb.astype(np.float32), dv.astype(np.float32)


def clip_features(encoder, tf, video_path, rng, crf, height, work_dir, rate=None):
    """Transcode (if a profile is given) then extract -> (rgb, diff), or None if unusable.

    Returns None rather than falling back to the untranscoded file when the transcode fails: a
    silent fallback would put features from an uncontrolled encoding into a cache whose entire
    purpose is that every entry shares one encoding.
    """
    use, tmp_mp4 = video_path, None
    if height is not None:                 # height=None means "no transcode" (the control arm)
        tmp_mp4 = work_dir / f"{abs(hash(str(video_path)))}.mp4"
        if not transcode(video_path, tmp_mp4, crf, height, rate):
            return None
        use = tmp_mp4
    try:
        plan = plan_video(use, SEQ_LEN, TARGET_FPS)
        if plan is None:
            return None
        tmp = Path(tempfile.mkdtemp(prefix="canon_"))
        try:
            if extract_one(use, tmp, plan, SEQ_LEN, rng) is None:
                return None
            return encode_frames(encoder, tf, tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    finally:
        if tmp_mp4 is not None:
            tmp_mp4.unlink(missing_ok=True)


def _flush(paths, stores):
    for p, s in zip(paths, stores):
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **s)


def extract_set(jobs, out_paths, crf, height, concat, rate=None):
    """Run extraction over `jobs` = {key: (source_path, rng)}, caching to `out_paths`.

    RESUMABLE, because this is a ~1-2 hour job and long jobs on this machine get killed externally
    (documented in HANDOFF.md). npz cannot be appended, so the whole store is rewritten every
    FLUSH_EVERY videos and already-present keys are skipped on restart. A rewrite costs a few
    seconds against ~5 minutes of work, which is the right side of that trade.

    `concat` selects the output shape: True gives one mean-pooled 1536-d vector per clip (the
    format of the older frontier caches, e.g. results/frontier_eval/features_frontier.npz), False
    gives separate per-frame rgb/diff arrays. Both sets now use False; True is kept so the old
    format can still be regenerated for scripts that read it.
    """
    stores = [dict(np.load(p, allow_pickle=True)) if p.exists() else {} for p in out_paths]
    done = set(stores[0])
    todo = [(k, v) for k, v in sorted(jobs.items()) if k not in done]
    if done:
        print(f"[resume] {len(done)} already cached, {len(todo)} remaining")

    encoder, tf, _ = build_encoder("vit_b_16_swag")
    work = Path(tempfile.mkdtemp(prefix="canon_work_"))
    skipped = 0
    try:
        # Imported here rather than at module level: `transcode` above is on the serving path
        # (inference/predict_video_frozen.py), and serving should not pull a progress-bar
        # dependency it never uses. Same reason build_encoder moved to inference/encoder.py.
        from tqdm import tqdm

        for i, (key, (src, rng)) in enumerate(tqdm(todo, desc="canonical", ncols=80), 1):
            out = clip_features(encoder, tf, Path(src), rng, crf, height, work, rate)
            if out is None:
                skipped += 1
                continue
            rgb, dv = out
            if concat:
                stores[0][key] = np.concatenate([rgb.mean(0), dv.mean(0)]).astype(np.float32)
            else:
                stores[0][key], stores[1][key] = rgb, dv
            if i % FLUSH_EVERY == 0:
                _flush(out_paths, stores)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        _flush(out_paths, stores)

    print(f"wrote {', '.join(str(p) for p in out_paths)} "
          f"({len(stores[0])} clips, {skipped} skipped this pass)")
    return stores[0]


def indist_jobs():
    """{cache_key: (source_mp4, rng)} for the 2394 in-distribution videos.

    The key rewrite `features_seq -> features` matches how the existing caches are keyed (by the old
    strided pipeline's frame directory, which is also what splits/video_manifest.json uses) -- the
    same mapping compression_robustness.py:150 relies on.
    """
    seq = json.loads(SEQ_MANIFEST.read_text())["videos"]
    return {p.replace("features_seq", "features"): (i["source_video"], _FixedStart(i["start"]))
            for p, i in seq.items()}


def frontier_jobs():
    """{mp4_path_str: (mp4_path, rng)} for the frontier eval clips.

    data/eval_frontier/ is EVAL ONLY -- read here, never trained on.
    """
    return {str(p): (p, random.Random(42)) for p in sorted(EVAL_ROOT.rglob("*.mp4"))}


def main():
    ap = argparse.ArgumentParser(description="Extract features from canonically re-encoded video")
    ap.add_argument("--height", type=int, default=None,
                    help="output height; omit to skip transcoding entirely (the control arm)")
    ap.add_argument("--crf", default=None, help="integer CRF (quality-targeted)")
    ap.add_argument("--bitrate", default=None,
                    help="constant bitrate, e.g. 8M. The selected canon is --height 720 "
                         "--bitrate 8M; see the sweep in results/compression/.")
    ap.add_argument("--set", default="indist", choices=("indist", "frontier"))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN_DEFAULT,
                    help="contiguous window length (use 16 for the L=16 ablation; write to a "
                         "separate --out-dir so L=8 pristine caches stay locked)")
    args = ap.parse_args()

    if args.height is not None and (args.crf is None) == (args.bitrate is None):
        ap.error("with --height, pass exactly one of --crf or --bitrate")
    global SEQ_LEN
    SEQ_LEN = args.seq_len
    crf = int(args.crf) if args.crf is not None else None
    tag = ("pristine" if args.height is None else
           f"h{args.height}_b{args.bitrate}" if args.bitrate else f"h{args.height}_crf{crf}")
    out = Path(args.out_dir)
    print(f"seq_len={SEQ_LEN}")

    if args.set == "indist":
        jobs = indist_jobs()
        paths = [out / f"indist_{tag}_rgb.npz", out / f"indist_{tag}_diff_a10.npz"]
        concat = False
    else:
        jobs = frontier_jobs()
        # Per-frame rgb [8,768] / diff [7,768], NOT the old mean-pooled 1536-d vector: the temporal
        # candidates (transformer over frame embeddings, learned fusion) need the frame axis, and
        # mean-pooling these arrays reproduces the old vector, so nothing is lost. The filenames
        # deliberately differ from the old `frontier_{tag}.npz`: extract_set() resumes from whatever
        # store sits at the output path, so reusing the old name would load the pooled 1536-d
        # entries, skip every clip as "already cached", and silently yield a mixed-format file.
        paths = [out / f"frontier_{tag}_rgb.npz", out / f"frontier_{tag}_diff_a10.npz"]
        concat = False

    print(f"set={args.set}  profile={tag}  videos={len(jobs)}  device={DEVICE}")
    extract_set(jobs, paths, crf, args.height, concat, args.bitrate)


if __name__ == "__main__":
    main()
