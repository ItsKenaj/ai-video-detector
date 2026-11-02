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

Raw `predict_proba` outputs are overconfident (measured ECE 0.042 in-distribution, 0.077 on unseen
generators). A serving artifact therefore ships an isotonic calibrator, applied here, which roughly
halves that. Even so the calibrated probability is reported as a coarse BAND rather than a
percentage -- see `confidence_band()` for why. Do not show the raw score to a user as confidence;
that is the trap `inference/predict_video.py:215-230` falls into with `abs(score-0.5)*2`.

Usage:
    python -m inference.predict_video_frozen video.mp4
    python -m inference.predict_video_frozen --artifact artifacts/frozen_swag_v1 clips/*.mp4
    python -m inference.predict_video_frozen --dir some/folder --json out.json
"""

import argparse
import base64
import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from preprocessing.extract_canonical_features import transcode
from preprocessing.extract_sequences import plan_video, extract_one
from inference.encoder import build_encoder, DEVICE


def confidence_band(p):
    """Coarse band, deliberately NOT a percentage.

    Calibration was measured at ECE 0.022 in-distribution but 0.052 on unseen generators, and when
    the model is wrong on a frontier generator it is still ~60% confident. Displaying "87% sure"
    would imply a precision the model does not have on exactly the videos users care about. Three
    bands degrade gracefully under that much calibration error; a percentage does not.
    """
    c = max(p, 1.0 - p)          # confidence in whichever verdict was reached
    return "high" if c >= 0.90 else "moderate" if c >= 0.70 else "low"


def probe_input(path):
    """Describe the upload's own encoding, BEFORE canonicalization rewrites it.

    Measured motivation: video that was already compressed before it reached us is detected 13-28
    points less often (the severity curve in training/compression_robustness.py --pre-mangle), and
    re-encoding cannot undo it -- mangle->canon recovers 0.4824 -> 0.4794 mean TPR, i.e. nothing.
    So input quality genuinely changes what a verdict is worth, and a user deserves to see the one
    piece of it we can observe.

    What we can observe is only the *current* encoding, never the encode history. A pristine-looking
    file may have been re-encoded at high quality; a low-bitrate file may be a cheap original. The
    bucket below is therefore a metadata HEURISTIC and is labelled as one everywhere it surfaces --
    it is not a measured predictor of this clip's accuracy, and no TPR number is attached to it.
    """
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=height,width,avg_frame_rate:format=bit_rate,duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30)
        d = json.loads(out.stdout or "{}")
    except Exception:
        return None
    stream = (d.get("streams") or [{}])[0]
    fmt = d.get("format") or {}

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    height, width = num(stream.get("height")), num(stream.get("width"))
    bitrate, duration = num(fmt.get("bit_rate")), num(fmt.get("duration"))
    if not height or not width:
        return None

    # Bits per pixel per second normalises bitrate against frame size, so a 4K clip and a 480p clip
    # are comparable. The cut points are round numbers chosen to separate obviously-heavy from
    # obviously-light encodes; they are not fitted to anything and must not be presented as if they
    # were. Everything below the canonical profile's own ~0.58 bpps gets flagged, since that is the
    # encoding the threshold was derived at.
    bpps = bitrate / (width * height) if bitrate else None
    if bpps is None:
        bucket, note = "unknown", "Could not read this file's bitrate."
    elif bpps >= 0.30:
        bucket, note = "high", "This file is encoded at a high bitrate for its frame size."
    elif bpps >= 0.10:
        bucket, note = "moderate", "This file's bitrate suggests it has been compressed at least once."
    else:
        bucket, note = "low", "This file is heavily compressed for its frame size."
    return {"width": int(width), "height": int(height), "bitrate_bps": bitrate,
            "duration_s": duration, "bits_per_pixel_second": bpps,
            "quality_bucket": bucket, "quality_note": note,
            "basis": "file metadata heuristic, not a measured accuracy predictor"}


def thumb_data_uri(img, width=320, quality=72):
    """Downscale a PIL image to a base64 JPEG data URI for display.

    Only the *presentation* is reduced -- the encoder already saw the full-resolution original.
    320px is wide enough to read motion structure in a difference frame and small enough that
    fifteen of them do not dominate the response.
    """
    w, h = img.size
    small = img.resize((width, max(1, round(h * width / w))), Image.BILINEAR) if w > width else img
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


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
        # Threshold defaults to 0.5 only for artifacts that predate threshold selection. Anything
        # built by export_frozen_artifact always carries an explicitly chosen one.
        self.threshold = float(self.manifest.get("threshold", 0.5))
        # Input canonicalization. Absent for artifacts built before 2026-08-19, which then behave
        # exactly as they always did -- same fallback pattern as the threshold default above.
        self.canonical = self.manifest.get("canonical_profile")
        # Isotonic calibrator stored as interpolation knots rather than a pickle -- no sklearn
        # import at serving time and no version coupling to whatever fitted it.
        cal = self.dir / "calibrator.npz"
        if cal.exists():
            c = np.load(cal)
            self.cal_x, self.cal_y = c["x"], c["y"]
        else:
            self.cal_x = self.cal_y = None
        self.encoder, self.tf, _ = build_encoder(self.manifest["encoder"])

    def calibrate(self, raw):
        """Map a raw score to a calibrated probability. Identity if no calibrator is present."""
        if self.cal_x is None:
            return raw
        # np.interp reproduces sklearn's isotonic prediction: piecewise-linear between knots,
        # clamped outside their range (matching out_of_bounds="clip" at fit time).
        return float(np.interp(raw, self.cal_x, self.cal_y))

    def _encode(self, imgs):
        batch = torch.stack([self.tf(im) for im in imgs])
        with torch.no_grad():
            return self.encoder(batch.to(DEVICE)).cpu().numpy()

    def features(self, frame_paths, capture=None):
        """Video-level feature vector, matching training_fit's aggregation exactly.

        `capture`, when a dict is passed, is filled with the exact PIL images that were fed to
        the encoder. The UI shows these, so what a user looks at is literally the model's input
        rather than a second rendering of it that could drift from what was scored.
        """
        imgs = [Image.open(p).convert("RGB") for p in frame_paths]
        vec = self._encode(imgs).mean(0)
        diffs = []
        if self.config == "both":
            arrs = [np.asarray(im, dtype=np.float32) for im in imgs]
            diffs = [Image.fromarray(np.clip(self.alpha * (b - a) + 128.0, 0, 255).astype(np.uint8))
                     for a, b in zip(arrs, arrs[1:])]
            vec = np.concatenate([vec, self._encode(diffs).mean(0)])
        if capture is not None:
            capture["rgb"], capture["diff"] = imgs, diffs
        return vec

    def score_video(self, video_path, with_preview=False):
        """Return (score, info) or (None, reason) if the clip cannot be scored.

        `with_preview` additionally returns the eight frames and seven inter-frame differences
        the model actually read, as data URIs. Off by default so batch scoring stays lean.

        If the artifact declares a canonical profile, the input is RE-ENCODED to it first. This is
        not cosmetic: compression shifts the whole score distribution downward, so measured on
        re-encoded video the mean AUC falls only 3.7 points while TPR at a threshold chosen on
        pristine video falls 40 (see training/compression_robustness.py). The threshold is only
        meaningful at the encoding it was derived on, and an upload's encoding history is unknown
        and unknowable -- it has been through the platform it came from, the browser, and us.
        Normalising every input to one profile makes the serving encoding match the encoding the
        threshold and calibrator were fitted on, by construction, whatever arrived.
        """
        # Probe BEFORE canonicalization: afterwards every file reports the canonical profile's own
        # 720p/8M, which says nothing about what arrived.
        input_quality = probe_input(video_path)

        canon_tmp = None
        if self.canonical:
            c = self.canonical
            canon_tmp = Path(tempfile.mkdtemp(prefix="canon_in_")) / "canon.mp4"
            if not transcode(video_path, canon_tmp, c.get("crf"), c["height"], c.get("bitrate"),
                             c.get("preset", "ultrafast"), c.get("threads", 1)):
                shutil.rmtree(canon_tmp.parent, ignore_errors=True)
                # Deliberately an error, not a fall back to the original file: scoring an
                # untranscoded input against a threshold derived on transcoded video is precisely
                # the bug this canonicalization exists to remove.
                return None, "could not re-encode input to the canonical profile"
            video_path = canon_tmp

        try:
            score, info = self._score_canonical(video_path, with_preview=with_preview)
            if score is not None:
                info["input_quality"] = input_quality
            return score, info
        finally:
            if canon_tmp is not None:
                shutil.rmtree(canon_tmp.parent, ignore_errors=True)

    def _score_canonical(self, video_path, with_preview=False):
        """Score a file that is ALREADY at the canonical encoding (or an artifact without one)."""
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
            capture = {} if with_preview else None
            x = self.features(frames, capture=capture)
            # Apply the persisted logistic regression by hand rather than reconstructing a sklearn
            # estimator -- keeps the artifact a plain npz with no pickle and no version coupling to
            # whatever sklearn built it. Verified to match predict_proba to 0.0 absolute difference.
            logit = float(x @ self.coef[0] + self.intercept[0])
            raw = 1.0 / (1.0 + np.exp(-logit))
            # Decide on the RAW score against the tuned threshold, and report the CALIBRATED
            # probability. Isotonic is monotonic, so thresholding either one gives the same verdict;
            # doing it this way keeps the threshold in the units it was chosen in.
            calibrated = self.calibrate(raw)
            preview = None
            if capture:
                # The amplified difference frames are the interesting half: alpha=10 around a
                # 128 grey midpoint, so static regions sit flat grey and only motion shows.
                # Difference frames are high-entropy noise, which JPEG encodes badly -- at the
                # same settings they came out 3x the size of the RGB frames and dominated the
                # response. They are also mostly flat grey, so they tolerate a lower quality
                # setting without losing the motion structure that makes them worth showing.
                preview = {
                    "frames": [thumb_data_uri(i) for i in capture["rgb"]],
                    "diffs": [thumb_data_uri(i, width=300, quality=55) for i in capture["diff"]],
                    "diff_alpha": self.alpha,
                }
            return raw, {"raw_score": raw, "calibrated_probability": calibrated,
                         "preview": preview,
                         "is_ai": bool(raw > self.threshold),
                         "confidence_band": confidence_band(calibrated),
                         "threshold": self.threshold,
                         "fps": meta["fps"], "stride": meta["stride"],
                         "total_frames": meta["total_frames"]}
        finally:
            # Always clean up: a long batch run would otherwise leave one temp dir per video.
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Score videos with a frozen-encoder detector")
    ap.add_argument("videos", nargs="*", help="video files")
    ap.add_argument("--artifact", default="artifacts/frozen_swag_v2")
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
    print(f"threshold={det.threshold:.4f}  calibrator={'isotonic' if det.cal_x is not None else 'none'}")
    if "summary" in det.manifest:
        s = det.manifest["summary"]
        print(f"measured on {s['frontier_generators_evaluated']} UNSEEN frontier generators: "
              f"detection {s['frontier_tpr_min']:.0%}-{s['frontier_tpr_mean']:.0%} (min-mean)\n")

    out = {}
    for p in paths:
        score, info = det.score_video(p)
        if score is None:
            print(f"  {p.name:46s} SKIPPED ({info})")
            out[str(p)] = {"score": None, "reason": info}
        else:
            verdict = "AI-generated" if info["is_ai"] else "real"
            print(f"  {p.name:46s} {verdict:13s} p={info['calibrated_probability']:.3f}  "
                  f"confidence={info['confidence_band']}")
            out[str(p)] = info

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
