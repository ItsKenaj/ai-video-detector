#!/usr/bin/env python3
"""
=============================================================================
Per-Channel Normalization Statistics
=============================================================================

Computes per-channel mean/std for RGB, FFT, residual, and optical flow,
using the TRAINING split only, and writes them to
splits/normalization_stats.json.

Why this exists: dataset_loader.py and predict_video.py previously
concatenated RGB (normalized to [0,1]) with FFT (raw log-magnitude,
unbounded), residual (raw 0-255 diff), and flow (raw signed pixel
displacement, unbounded) with NO normalization on the last three. Feeding
that directly into a randomly-initialized conv1 lets whichever channel has
the largest scale dominate early training — flow, computed from real
motion, has by far the largest and most volatile scale of the four. This
script computes proper z-score statistics so every channel enters the
model on a comparable scale, without changing what information any
channel carries.

Statistics are computed AFTER the same resize-to-224 step used at both
training and inference time, so they reflect the actual numeric scale the
model sees.

Usage:
    python -m preprocessing.compute_normalization_stats
=============================================================================
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from preprocessing.features import CHANNEL_NAMES, resize_flow

TARGET_SIZE = (224, 224)


def load_manifest():
    with open("splits/video_manifest.json") as f:
        data = json.load(f)
    return {d["video_id"]: d for d in data}


def iter_train_samples():
    """
    Yield (frame_path, fft_path, res_path, flow_path_or_None) for every
    frame in the training split. Mirrors the sample-construction logic in
    training/dataset_loader.py's VideoSplitFrameDataset.
    """
    with open("splits/train_videos.txt") as f:
        video_dirs = [line.strip() for line in f]

    for video_dir in video_dirs:
        frame_root = Path(video_dir)
        rel = frame_root.relative_to("data/features/frames")
        fft_root = Path("data/features/fft") / rel
        res_root = Path("data/features/residuals") / rel
        flow_root = Path("data/features/flow") / rel

        for frame_path in sorted(frame_root.glob("frame_*.jpg")):
            base = frame_path.stem.replace("frame_", "")
            fft_path = fft_root / f"frame_{base}_fft.npy"
            res_path = res_root / f"frame_{base}_residual.npy"
            flow_path = flow_root / f"frame_{base}_flow.npy"

            if fft_path.exists() and res_path.exists():
                yield frame_path, fft_path, res_path, (flow_path if flow_path.exists() else None)


def main():
    samples = list(iter_train_samples())
    print(f"Computing normalization stats over {len(samples)} training frames...")
    assert samples, "No training samples found — run preprocessing/build_video_manifest/create_splits first."

    # Running sum / sum-of-squares per channel. Flow has its own count
    # since only frames with a preceding frame have a flow file.
    sums = np.zeros(7, dtype=np.float64)
    sums_sq = np.zeros(7, dtype=np.float64)
    counts = np.zeros(7, dtype=np.float64)

    for frame_path, fft_path, res_path, flow_path in tqdm(samples, ncols=80):
        rgb = np.array(Image.open(frame_path).convert("RGB")).astype(np.float32) / 255.0
        rgb = cv2.resize(rgb, TARGET_SIZE, interpolation=cv2.INTER_AREA)

        fft = cv2.resize(np.load(fft_path).astype(np.float32), TARGET_SIZE, interpolation=cv2.INTER_AREA)
        res = cv2.resize(np.load(res_path).astype(np.float32), TARGET_SIZE, interpolation=cv2.INTER_AREA)

        for c in range(3):
            sums[c] += rgb[..., c].sum()
            sums_sq[c] += np.square(rgb[..., c], dtype=np.float64).sum()
            counts[c] += rgb[..., c].size

        sums[3] += fft.sum()
        sums_sq[3] += np.square(fft, dtype=np.float64).sum()
        counts[3] += fft.size

        sums[4] += res.sum()
        sums_sq[4] += np.square(res, dtype=np.float64).sum()
        counts[4] += res.size

        if flow_path is not None:
            flow = resize_flow(np.load(flow_path).astype(np.float32), TARGET_SIZE)
            for c in range(2):
                ch = 5 + c
                sums[ch] += flow[..., c].sum()
                sums_sq[ch] += np.square(flow[..., c], dtype=np.float64).sum()
                counts[ch] += flow[..., c].size

    mean = sums / counts
    var = sums_sq / counts - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-8))

    stats = {
        "channels": CHANNEL_NAMES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "n_frames": len(samples),
    }

    out_path = Path("splits/normalization_stats.json")
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nWrote {out_path}")
    for name, m, s in zip(CHANNEL_NAMES, mean, std):
        print(f"  {name:10s} mean={m:10.4f}  std={s:10.4f}")


if __name__ == "__main__":
    main()
