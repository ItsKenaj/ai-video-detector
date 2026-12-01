"""
Micro-sequential frame extraction for the temporal branch (Step C prerequisite).

WHY THIS EXISTS — the existing pipeline cannot support any temporal architecture:

  `run_preprocessing.py:7` uses EVERY_N_FRAMES = 10, i.e. uniform striding. MPF-Net
  (arXiv:2601.21408) names this exact choice as counterproductive: "uniform sampling, which
  extracts frames at fixed intervals (e.g., every 10th frame) is counterproductive ... as it
  destroys the fine-grained continuity required to observe the MPF." Both leading temporal
  methods key on residuals between *adjacent* frames -- He et al. (arXiv:2405.04133) via
  prediction error from a real-trained predictor, MPF-Net via decoder-Jacobian structure -- and
  we have never retained consecutive frames. See docs/TEMPORAL_ARCHITECTURE_SURVEY.md §3.

DESIGN, and the finding behind each choice:

  1. CONTIGUOUS segments, not strided.       -> adjacent-frame residuals become computable
  2. FIXED sequence length L for every video -> clip length cannot leak. Frame count alone
                                                predicts the label at AUC 0.9466 in the current
                                                feature set (HANDOFF.md), so any variable-length
                                                representation hands the model a shortcut.
  3. TIME-MATCHED window via a target fps.   -> short generators run 7-8 fps, real video ~29 fps.
                                                Index-based sampling would compare 2s of motion
                                                against 0.5s. An fps confound has already cost
                                                this project a debugging round on the flow branch
                                                (docs/PIPELINE.md, "fps-normalized flow").
  4. STOCHASTIC start offset, recorded.      -> MPF-Net's answer to "artifacts can occur anywhere"
                                                without thinning samples or leaking length. Each
                                                epoch can see a different window; the offset is
                                                stored so runs stay reproducible.
  5. RGB frames only (no FFT/residual).      -> probe 2 showed the FFT and residual channels
                                                contribute nothing cross-generator (paired
                                                p=0.64) and are actively harmful on Veo (+0.248
                                                from dropping them). Cheaper, and trivially
                                                extended later if that changes.
  6. Writes to data/features_seq/, NOT       -> every existing result (Step B2, D1, D0, the
     data/features/.                            probes) was measured on data/features/. Nothing
                                                is overwritten and nothing needs re-running.

Usage:
    python -m preprocessing.extract_sequences --dry-run          # how many videos can supply L
    python -m preprocessing.extract_sequences                    # extract with defaults
    python -m preprocessing.extract_sequences --seq-len 16       # longer window
"""

import argparse
import json
import os
import random
from pathlib import Path

import cv2

REAL_VIDEOS_DIR = "data/real"
SYNTHETIC_VIDEOS_DIR = "data/synthetic"
OUT_ROOT = "data/features_seq"

# 8 fps matches the native rate of the short generators (7-8 fps measured) and is what STALL
# (arXiv:2603.15026) independently converged on: 8-16 frames at 8 fps over ~2s.
TARGET_FPS = 8.0
SEQ_LEN = 8          # frames per video; 8 @ 8fps = a ~1s window every generator can supply
SEED = 42


def plan_video(video_path, seq_len, target_fps):
    """Decide the (stride, start, n_available) for one video without decoding it fully.

    Returns None if the clip cannot supply `seq_len` contiguous samples even at stride 1.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    cap.release()
    if total <= 0:
        return None

    # Stride that brings this clip to ~target_fps, so the window spans the same wall-clock
    # duration regardless of the source frame rate.
    stride = max(1, round(fps / target_fps))
    span = (seq_len - 1) * stride + 1
    if total < span:
        stride = 1                       # fall back: keep the window, lose the time-matching
        span = seq_len
    if total < span:
        return None                      # genuinely too short -- excluded, and logged
    return {"stride": stride, "span": span, "total": total, "fps": float(fps)}


def extract_one(video_path, out_dir, plan, seq_len, rng):
    """Write `seq_len` contiguous (at `stride`) frames starting from a random offset."""
    start = rng.randint(0, plan["total"] - plan["span"])
    wanted = {start + i * plan["stride"]: i for i in range(seq_len)}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    out_dir.mkdir(parents=True, exist_ok=True)

    idx, written = 0, 0
    while written < seq_len:
        ret, frame = cap.read()
        if not ret:
            break
        if idx in wanted:
            cv2.imwrite(str(out_dir / f"frame_{wanted[idx]:05d}.jpg"), frame)
            written += 1
        idx += 1
    cap.release()

    if written != seq_len:               # truncated/corrupt decode: don't leave a partial video
        for f in out_dir.glob("frame_*.jpg"):
            f.unlink()
        return None
    return {"start": start, "stride": plan["stride"], "fps": plan["fps"],
            "total_frames": plan["total"], "seq_len": seq_len}


def walk(video_dir, label):
    for root, _, files in os.walk(video_dir):
        for f in sorted(files):
            if f.endswith(".mp4"):
                yield Path(root) / f, label, os.path.relpath(root, video_dir), Path(f).stem


def load_true_labels(out_root: Path):
    """Authoritative label per video, keyed by the extracted-frame directory.

    The directory tree is NOT a reliable label source: `data/synthetic/deepaction_v1/Pexels/`
    holds 75 *real* stock clips, because the DeepAction dataset ships its own real class inside
    the synthetic tree. Deriving the label from the top-level folder (as this script originally
    did) silently recorded all 75 as synthetic, reporting 1119 real / 1271 synthetic where the
    truth is 1193 / 1196.

    `splits/video_manifest.json` has them right, so use it as the source of truth and treat the
    directory only as a fallback. Keys there are `data/features/frames/...`; this script writes
    `{out_root}/frames/...`, so we remap the features/ prefix onto out_root.

    No result was ever affected -- every training/eval script joins on the video manifest rather
    than on this script's output -- but the sequence manifest is the obvious thing to read a label
    from, so it must not lie.
    """
    path = Path("splits/video_manifest.json")
    if not path.exists():
        print("  WARNING: splits/video_manifest.json missing; falling back to directory labels")
        return {}
    root = str(out_root).rstrip("/") + "/"
    return {d["video_id"].replace("data/features/", root): d["label"]
            for d in json.loads(path.read_text())}


def main():
    ap = argparse.ArgumentParser(description="Micro-sequential frame extraction")
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN)
    ap.add_argument("--target-fps", type=float, default=TARGET_FPS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-root", default=OUT_ROOT,
                    help="frame dump root; use data/features_seq_l16 for L=16 so L=8 stays locked")
    ap.add_argument("--dry-run", action="store_true",
                    help="report how many videos can supply the sequence, extract nothing")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_root = Path(args.out_root)
    index, skipped = {}, []
    counts = {"real": 0, "synthetic": 0}
    true_labels = load_true_labels(out_root)
    relabelled = 0          # count of videos whose directory disagrees with the manifest
    # Previous manifest, if any -- read so a resumed run can preserve each video's original random
    # start offset instead of inventing a new one that does not match the frames on disk.
    prev_path = out_root / "sequence_manifest.json"
    old_index = json.loads(prev_path.read_text())["videos"] if prev_path.exists() else {}

    sources = []
    if os.path.exists(REAL_VIDEOS_DIR):
        sources.append((REAL_VIDEOS_DIR, "real"))
    if os.path.exists(SYNTHETIC_VIDEOS_DIR):
        sources.append((SYNTHETIC_VIDEOS_DIR, "synthetic"))

    for video_dir, label in sources:
        for path, lab, rel, stem in walk(video_dir, label):
            plan = plan_video(path, args.seq_len, args.target_fps)
            if plan is None:
                skipped.append(str(path))
                continue
            out_dir = out_root / "frames" / lab / rel / stem

            # Label from the manifest, not from `lab` (the directory). See load_true_labels().
            # The output PATH still follows the directory tree so existing frames stay valid and
            # the resume check below keeps working -- only the recorded label is corrected.
            dir_label = 0 if lab == "real" else 1
            true_label = true_labels.get(str(out_dir), dir_label)
            if true_label != dir_label:
                relabelled += 1
            counts["real" if true_label == 0 else "synthetic"] += 1

            if args.dry_run:
                continue
            if out_dir.is_dir() and len(list(out_dir.glob("frame_*.jpg"))) == args.seq_len:
                # Resume: frames already extracted. Still record metadata, because a re-run may be
                # happening precisely to correct the manifest (as it was for the Pexels mislabel),
                # and skipping outright would leave the old wrong entry in place.
                #
                # Carry `start` forward from the previous manifest rather than recomputing it: the
                # frames on disk were written at that offset, so a fresh random draw would record
                # an offset that does not describe the actual files, silently breaking the
                # reproducibility guarantee this manifest exists to provide.
                prev = old_index.get(str(out_dir), {})
                index[str(out_dir)] = {"start": prev.get("start"), "stride": plan["stride"],
                                       "fps": plan["fps"], "total_frames": plan["total"],
                                       "seq_len": args.seq_len, "label": true_label,
                                       "source_video": str(path), "resumed": True}
                continue
            meta = extract_one(path, out_dir, plan, args.seq_len, rng)
            if meta is None:
                skipped.append(str(path))
                counts["real" if true_label == 0 else "synthetic"] -= 1
                continue
            meta.update({"label": true_label, "source_video": str(path)})
            index[str(out_dir)] = meta
            if len(index) % 200 == 0:
                print(f"  ...{len(index)} videos extracted")

    total_ok = counts["real"] + counts["synthetic"]
    print(f"\nseq_len={args.seq_len} target_fps={args.target_fps}")
    print(f"  usable : {total_ok}  (real {counts['real']}, synthetic {counts['synthetic']})")
    print(f"  skipped: {len(skipped)}  (too short to supply {args.seq_len} frames)")
    if relabelled:
        print(f"  relabelled from manifest: {relabelled} "
              f"(videos whose directory disagrees with splits/video_manifest.json)")

    if not args.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "sequence_manifest.json").write_text(json.dumps(
            {"seq_len": args.seq_len, "target_fps": args.target_fps, "seed": args.seed,
             "videos": index, "skipped": skipped}, indent=2))
        print(f"  wrote {out_root}/sequence_manifest.json")


if __name__ == "__main__":
    main()
