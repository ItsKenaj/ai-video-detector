#!/usr/bin/env python3
"""
M3 feature extraction — frozen encoder swap on the *same* contiguous windows.

WHY THIS EXISTS
---------------
docs/M3_ENCODER_SCALING.md: summer attributed most of the frozen-encoder win to
pretraining scale, and M1/M2 showed order/fusion do not beat mean-pooled SWAG.
M3 re-encodes the existing L=8 RGB frames and α=10 adjacent-frame diffs with a
different frozen backbone, then reuses training/temporal_head.py for B2/M1a.

WHY WE REUSE features_seq FRAMES (not re-decode video)
----------------------------------------------------
Keeps the *sampling* identical to the SWAG caches (same start offsets, same
stride). The only changed variable is the encoder + its native preprocess.
Re-decoding would confound encoder choice with a new random window.

Usage:
  python -m training.extract_m3_features --encoder vit_l_16_in1k --set indist
  python -m training.extract_m3_features --encoder vit_l_16_in1k --set frontier
  python -m training.extract_m3_features --encoder clip_vit_l_14 --set indist
  # corrected CLIP build (QuickGELU, matches the OpenAI weights); the output directory is
  # results/m3/<encoder name>/, so this writes results/m3/clip_vit_l_14_quickgelu/
  python -m training.extract_m3_features --encoder clip_vit_l_14_quickgelu --set indist
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from inference.encoder import DEVICE, SUPPORTED_ENCODERS, build_encoder
from training.cross_generator_experiment import load_manifest

SEQ_ROOT = Path("data/features_seq")
SEQ_MANIFEST = SEQ_ROOT / "sequence_manifest.json"
EVAL_ROOT = Path("data/eval_frontier/videos")
OUT_ROOT = Path("results/m3")
ALPHA = 10.0
FLUSH_EVERY = 50


def amplified_diff_images(frames: list[Image.Image]) -> list[Image.Image]:
    arrs = [np.asarray(im, dtype=np.float32) for im in frames]
    out = []
    for a, b in zip(arrs, arrs[1:]):
        d = np.clip(ALPHA * (b - a) + 128.0, 0, 255).astype(np.uint8)
        out.append(Image.fromarray(d))
    return out


def encode_pils(model, tf, images, batch_size=16) -> np.ndarray:
    chunks = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([tf(im) for im in images[i:i + batch_size]]).to(DEVICE)
        with torch.no_grad():
            chunks.append(model(batch).float().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def indist_jobs():
    """Keys match temporal_probe / operating_point (features/… paths)."""
    man = load_manifest()
    seq = json.loads(SEQ_MANIFEST.read_text())["videos"]
    jobs = {}
    for seq_path, info in seq.items():
        key = seq_path.replace("features_seq", "features")
        if key not in man:
            continue
        jobs[key] = Path(seq_path)
    return jobs


def frontier_jobs():
    """Keys = mp4 path strings, matching frontier_pristine_*.npz."""
    # Prefer already-extracted pristine frames if present under a mirror; else decode
    # from the same plan as extract_sequences via cached JPEGs when available.
    # For M3 we re-use the contiguous JPEG dumps written next to eval when present;
    # otherwise fall back to reading mp4 through extract_sequences helpers.
    from preprocessing.extract_sequences import plan_video, extract_one
    import random
    import tempfile
    import shutil

    jobs = {}
    for vp in sorted(EVAL_ROOT.rglob("*.mp4")):
        jobs[str(vp)] = vp
    return jobs, plan_video, extract_one, random, tempfile, shutil


def _flush(paths, stores):
    for p, s in zip(paths, stores):
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **s)


def extract_indist(encoder_name: str, out_dir: Path, limit: int | None):
    model, tf, dim = build_encoder(encoder_name)
    jobs = indist_jobs()
    rgb_path = out_dir / f"indist_rgb.npz"
    dif_path = out_dir / f"indist_diff_a10.npz"
    stores = [
        dict(np.load(rgb_path, allow_pickle=True)) if rgb_path.exists() else {},
        dict(np.load(dif_path, allow_pickle=True)) if dif_path.exists() else {},
    ]
    done = set(stores[0]) & set(stores[1])
    todo = [(k, p) for k, p in sorted(jobs.items()) if k not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"[indist] encoder={encoder_name} dim={dim} device={DEVICE} "
          f"cached={len(done)} todo={len(todo)}")

    for i, (key, seq_dir) in enumerate(tqdm(todo, desc="m3-indist", ncols=80), 1):
        frames = [Image.open(f).convert("RGB") for f in sorted(seq_dir.glob("frame_*.jpg"))]
        if len(frames) < 2:
            continue
        rgb = encode_pils(model, tf, frames)
        dif = encode_pils(model, tf, amplified_diff_images(frames))
        stores[0][key] = rgb
        stores[1][key] = dif
        if i % FLUSH_EVERY == 0:
            _flush([rgb_path, dif_path], stores)
    _flush([rgb_path, dif_path], stores)
    print(f"wrote {rgb_path} ({len(stores[0])}) and {dif_path} ({len(stores[1])})")


def extract_frontier(encoder_name: str, out_dir: Path, limit: int | None):
    model, tf, dim = build_encoder(encoder_name)
    jobs, plan_video, extract_one, random, tempfile, shutil = frontier_jobs()
    rgb_path = out_dir / f"frontier_rgb.npz"
    dif_path = out_dir / f"frontier_diff_a10.npz"
    stores = [
        dict(np.load(rgb_path, allow_pickle=True)) if rgb_path.exists() else {},
        dict(np.load(dif_path, allow_pickle=True)) if dif_path.exists() else {},
    ]
    done = set(stores[0]) & set(stores[1])
    todo = [(k, p) for k, p in sorted(jobs.items()) if k not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"[frontier] encoder={encoder_name} dim={dim} device={DEVICE} "
          f"cached={len(done)} todo={len(todo)}")

    skipped = 0
    for i, (key, vp) in enumerate(tqdm(todo, desc="m3-frontier", ncols=80), 1):
        plan = plan_video(vp, 8, 8.0)
        if plan is None:
            skipped += 1
            continue
        tmp = Path(tempfile.mkdtemp(prefix="m3_front_"))
        try:
            if extract_one(vp, tmp, plan, 8, random.Random(42)) is None:
                skipped += 1
                continue
            frames = [Image.open(f).convert("RGB") for f in sorted(tmp.glob("frame_*.jpg"))]
            if len(frames) < 2:
                skipped += 1
                continue
            stores[0][key] = encode_pils(model, tf, frames)
            stores[1][key] = encode_pils(model, tf, amplified_diff_images(frames))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if i % FLUSH_EVERY == 0:
            _flush([rgb_path, dif_path], stores)
    _flush([rgb_path, dif_path], stores)
    print(f"wrote {rgb_path} ({len(stores[0])}) and {dif_path} ({len(stores[1])}); "
          f"skipped={skipped}")


def main():
    ap = argparse.ArgumentParser(description="M3: extract sequence features with a new frozen encoder")
    ap.add_argument("--encoder", required=True, choices=SUPPORTED_ENCODERS)
    ap.add_argument("--set", choices=("indist", "frontier", "both"), default="both")
    ap.add_argument("--limit", type=int, default=None, help="debug: only first N videos")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    out_dir = args.out_root / args.encoder
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"M3 extraction → {out_dir}")
    print("See docs/M3_ENCODER_SCALING.md for why this encoder and how it can fail.")

    if args.set in ("indist", "both"):
        extract_indist(args.encoder, out_dir, args.limit)
    if args.set in ("frontier", "both"):
        extract_frontier(args.encoder, out_dir, args.limit)


if __name__ == "__main__":
    main()
