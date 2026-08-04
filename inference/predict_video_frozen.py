#!/usr/bin/env python3
"""
Score raw video files with a persisted frozen-encoder detector.

This is the missing link between the phase-4 measurements and anything outside them. Until now the
frozen-SWAG results existed only as leave-one-generator-out numbers computed from cached features
of `data/features_seq/`; there was no way to point the good model at a new video file. That blocked
both remaining ship-blockers (frontier-generator evaluation, and replacing the stale
`artifacts/resnet18_v1/` serving artifact, which is a resnet18 whose cross-generator performance
has never been measured at all).

**Preprocessing is deliberately byte-identical to training.** It reuses `plan_video` / `extract_one`
from `preprocessing/extract_sequences.py` and writes real JPEGs to a temp directory rather than
keeping decoded frames in memory. That looks wasteful and is not: the cached training features were
extracted from JPEGs written by exactly that code, so keeping frames in memory would feed the
encoder subtly different pixels (no JPEG quantisation) than it was fit on. Same reason the stride /
target-fps / seq-len defaults are read from the artifact manifest instead of being hardcoded here.

Scores are `predict_proba`, but note the fitted model separates the training set perfectly, so
those probabilities are saturated near 0 and 1 and are NOT calibrated confidence. Use the score for
ranking and thresholding; do not show it to a user as a confidence percentage. (This is the same
trap `inference/predict_video.py:215-230` already falls into with `abs(score-0.5)*2`.)

Usage:
    python -m inference.predict_video_frozen video.mp4
    python -m inference.predict_video_frozen --artifact artifacts/frozen_swag_both clips/*.mp4
    python -m inference.predict_video_frozen --dir some/folder --json out.json
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from preprocessing.extract_sequences import plan_video, extract_one
from training.frozen_encoder_probe import build_encoder, DEVICE


class FrozenDetector:
    def __init__(self, artifact_dir):
        self.dir = Path(artifact_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        w = np.load(self.dir / "logreg.npz")
        self.coef, self.intercept = w["coef"], w["intercept"]
        self.config = self.manifest["config"]
        self.seq_len = self.manifest["seq_len"]
        self.target_fps = self.manifest["target_fps"]
        self.alpha = self.manifest.get("diff_alpha") or 10.0
        self.encoder, self.tf, _ = build_encoder(self.manifest["encoder"])

    def _encode(self, imgs):
        batch = torch.stack([self.tf(im) for im in imgs])
        with torch.no_grad():
            return self.encoder(batch.to(DEVICE)).cpu().numpy()

    def features(self, frame_paths):
        """Video-level feature vector, matching training_fit's aggregation exactly."""
        imgs = [Image.open(p).convert("RGB") for p in frame_paths]
        vec = self._encode(imgs).mean(0)
        if self.config == "both":
            arrs = [np.asarray(im, dtype=np.float32) for im in imgs]
            diffs = [Image.fromarray(np.clip(self.alpha * (b - a) + 128.0, 0, 255).astype(np.uint8))
                     for a, b in zip(arrs, arrs[1:])]
            vec = np.concatenate([vec, self._encode(diffs).mean(0)])
        return vec

    def score_video(self, video_path):
        """Return (score, info) or (None, reason) if the clip cannot supply seq_len frames."""
        plan = plan_video(video_path, self.seq_len, self.target_fps)
        if plan is None:
            # A clip shorter than seq_len frames cannot be scored at all. Returning None rather
            # than padding is deliberate: padding would feed the model duplicate frames, whose
            # inter-frame difference is exactly zero -- a signal no real video ever produces.
            return None, "too short or undecodable"
        tmp = Path(tempfile.mkdtemp(prefix="frozen_pred_"))
        try:
            import random
            # Fixed seed so scoring the same file twice gives the same answer. Training used a
            # random start offset per video (MPF-Net's stochastic start, to avoid learning intros);
            # at inference reproducibility matters more, so the offset is pinned. Consequence worth
            # knowing: this scores ONE ~1s window, so a clip with artifacts only elsewhere can be
            # missed. Averaging several offsets would trade determinism for coverage.
            meta = extract_one(video_path, tmp, plan, self.seq_len, random.Random(42))
            if meta is None:
                return None, "frame extraction failed"
            frames = sorted(tmp.glob("frame_*.jpg"))
            x = self.features(frames)
            # Apply the persisted logistic regression by hand rather than reconstructing a sklearn
            # estimator -- keeps the artifact a plain npz with no pickle and no version coupling to
            # whatever sklearn built it. Verified to match predict_proba to 0.0 absolute difference.
            logit = float(x @ self.coef[0] + self.intercept[0])
            return 1.0 / (1.0 + np.exp(-logit)), {"fps": meta["fps"], "stride": meta["stride"],
                                                  "total_frames": meta["total_frames"]}
        finally:
            # Always clean up: a long batch run would otherwise leave one temp dir per video.
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Score videos with a frozen-encoder detector")
    ap.add_argument("videos", nargs="*", help="video files")
    ap.add_argument("--artifact", default="artifacts/frozen_swag_rgb")
    ap.add_argument("--dir", help="score every .mp4 under this directory instead")
    ap.add_argument("--json", help="write per-video results here")
    args = ap.parse_args()

    paths = [Path(v) for v in args.videos]
    if args.dir:
        paths += sorted(Path(args.dir).rglob("*.mp4"))
    if not paths:
        ap.error("no videos given (pass files or --dir)")

    det = FrozenDetector(args.artifact)
    print(f"artifact={args.artifact}  encoder={det.manifest['encoder']}  config={det.config}")
    print(f"expected cross-generator AUC on TRAINED generators: "
          f"{det.manifest['cross_generator_logo']}\n")

    out = {}
    for p in paths:
        score, info = det.score_video(p)
        if score is None:
            print(f"  {p.name:50s} SKIPPED ({info})")
            out[str(p)] = {"score": None, "reason": info}
        else:
            print(f"  {p.name:50s} score={score:.4f}  {'AI' if score > 0.5 else 'REAL'}")
            out[str(p)] = {"score": score, **info}

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
