"""
Shared feature-extraction functions used by both the offline batch
preprocessing pipeline (preprocessing/run_preprocessing.py) and the
inference path (inference/predict_video.py).

Keeping this logic in exactly one place is what guarantees training and
inference see features computed the same way (same scale, same resize
order, same flow temporal baseline). See docs/PIPELINE.md for the
rationale behind each choice here.
"""

import json
import cv2
import numpy as np
from pathlib import Path

# Channel order for the fully-stacked (7-channel) feature tensor. Matches
# the concatenation order in build_frame_stack / dataset_loader.py.
CHANNEL_NAMES = ["r", "g", "b", "fft", "residual", "flow_x", "flow_y"]

# On-disk storage size for FFT/residual/flow arrays. FFT/residual are
# computed at native frame resolution (see compute_fft/compute_residual
# docstrings — that's required for correct frequency content), then
# resized down to this size before saving. Storing at native resolution
# instead (e.g. 720x1280 float32, ~3.7MB per FFT frame) blew up disk usage
# to ~30x what's needed; resizing here is mathematically identical to
# resizing at load time (same cv2.resize/resize_flow call, just earlier),
# so it doesn't change any numbers, only storage.
STORAGE_SIZE = (224, 224)

# Reference frame rate flow displacement is normalized to. Real videos in
# this dataset run ~24-28fps while synthetic sources range from ~7-24fps;
# since flow measures displacement across one native-frame gap, a 7fps
# source's per-frame gap covers ~4x more real-world time than a 25fps
# source's, so raw flow magnitude is confounded with each source's native
# fps rather than reflecting actual motion speed. Scaling by
# (native_fps / FLOW_REFERENCE_FPS) puts every source's flow on a
# comparable real-world-time basis. See docs/PIPELINE.md for how this was
# found (a known failure mode in motion-based AI-video-detection
# literature: detectors learning fps/frame-rate dataset artifacts instead
# of genuine motion anomalies).
FLOW_REFERENCE_FPS = 25.0

FARNEBACK_PARAMS = dict(
    pyr_scale=0.5,
    levels=3,
    winsize=15,
    iterations=3,
    poly_n=5,
    poly_sigma=1.2,
    flags=0,
)


def compute_fft(gray):
    """
    Log-magnitude FFT spectrum.

    `gray` must be a raw uint8 grayscale image (0-255), at native
    resolution — i.e. computed *before* any resize to the model's input
    size. Resizing first changes the frequency content being measured.
    """
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    return np.log(np.abs(fshift) + 1).astype(np.float32)


def compute_residual(gray):
    """
    High-frequency residual map: original minus a Gaussian-blurred version.

    `gray` must be raw uint8 grayscale at native resolution, for the same
    reason as compute_fft.
    """
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.absdiff(gray, blurred).astype(np.float32)


def compute_flow(prev_gray, curr_gray, fps):
    """
    Dense Farneback optical flow between two CONSECUTIVE grayscale frames,
    at native resolution, before either has been JPEG-encoded.

    Farneback's params here (winsize=15 etc.) are tuned for small,
    consecutive-frame displacements. Feeding it frames that are several
    raw-video-frames apart, or that have already been through lossy JPEG
    compression, both corrupt the resulting field — see docs/PIPELINE.md.

    `fps` (the source video's native frame rate) is required and used to
    scale the raw displacement to FLOW_REFERENCE_FPS, so flow magnitude
    reflects real-world motion speed rather than being confounded with
    each source's native fps (real videos here run ~24-28fps, synthetic
    sources ~7-24fps — without this, flow trivially separates sources by
    frame rate rather than by "unnatural motion").
    """
    flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, **FARNEBACK_PARAMS).astype(np.float32)
    flow *= (fps / FLOW_REFERENCE_FPS)
    return flow


def resize_flow(flow, target_size):
    """
    Resize a (H, W, 2) flow field to `target_size` (w, h), rescaling the
    dx/dy magnitudes by the resize ratio so displacement values stay
    consistent with the new pixel grid.
    """
    orig_h, orig_w = flow.shape[:2]
    target_w, target_h = target_size
    resized = cv2.resize(flow, target_size, interpolation=cv2.INTER_AREA)
    resized[..., 0] *= target_w / orig_w
    resized[..., 1] *= target_h / orig_h
    return resized


def extract_video_features(video_path, frame_dir, fft_dir, res_dir, flow_dir, every_n_frames=10):
    """
    Decode a video once. For every `every_n_frames`-th raw frame:
      - save the frame as JPEG (frame_dir) — unchanged from before
      - compute + save FFT magnitude (fft_dir)
      - compute + save residual map (res_dir)
      - compute + save optical flow against the immediately preceding RAW
        frame (flow_dir) — the flow's temporal baseline is always 1 raw
        video frame, computed pre-JPEG-encoding, regardless of
        `every_n_frames`.

    The first sampled frame of a video has no preceding frame, so it gets
    no flow file — matches prior behavior, and VideoSplitFrameDataset
    already filters samples on flow-file existence.
    """
    frame_dir, fft_dir, res_dir, flow_dir = (Path(frame_dir), Path(fft_dir), Path(res_dir), Path(flow_dir))
    for d in (frame_dir, fft_dir, res_dir, flow_dir):
        d.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or FLOW_REFERENCE_FPS

    frame_idx = 0
    saved = 0
    prev_gray = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame_idx % every_n_frames == 0:
            frame_name = f"frame_{saved:05d}"
            cv2.imwrite(str(frame_dir / f"{frame_name}.jpg"), frame)

            fft = cv2.resize(compute_fft(gray), STORAGE_SIZE, interpolation=cv2.INTER_AREA)
            np.save(fft_dir / f"{frame_name}_fft.npy", fft)

            res = cv2.resize(compute_residual(gray), STORAGE_SIZE, interpolation=cv2.INTER_AREA)
            np.save(res_dir / f"{frame_name}_residual.npy", res)

            if prev_gray is not None:
                flow = resize_flow(compute_flow(prev_gray, gray, fps), STORAGE_SIZE)
                np.save(flow_dir / f"{frame_name}_flow.npy", flow)
            saved += 1

        prev_gray = gray
        frame_idx += 1

    cap.release()
    print(f"Extracted {saved} frames (+features) from {video_path} -> {frame_dir}")


def build_frame_stack(frame_bgr, prev_frame_bgr=None, use_flow=False, rgb_only=False,
                       target_size=(224, 224), fps=FLOW_REFERENCE_FPS):
    """
    Build the unnormalized (H, W, C) feature stack for a single frame, for
    use at inference time. Mirrors extract_video_features's per-frame logic
    exactly (same FFT/residual formulas, same native-resolution-then-resize
    order, same flow convention) so inference sees the same features
    training was computed on. Normalization (z-score) is applied by the
    caller using the stats saved by preprocessing/compute_normalization_stats.py.

    Args:
        frame_bgr: current frame, BGR uint8, native resolution
        prev_frame_bgr: immediately preceding raw frame, BGR uint8, native
            resolution (required if use_flow=True)
        use_flow: include the 2-channel flow field
        rgb_only: return only the 3-channel RGB stack
        target_size: (w, h) to resize all channels to
        fps: native fps of the source video, used to normalize flow
            magnitude to FLOW_REFERENCE_FPS (see compute_flow)

    Returns:
        np.ndarray of shape (target_h, target_w, C), float32
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)

    if rgb_only:
        return rgb

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    fft = cv2.resize(compute_fft(gray), target_size, interpolation=cv2.INTER_AREA)
    res = cv2.resize(compute_residual(gray), target_size, interpolation=cv2.INTER_AREA)

    if use_flow and prev_frame_bgr is not None:
        prev_gray = cv2.cvtColor(prev_frame_bgr, cv2.COLOR_BGR2GRAY)
        flow = resize_flow(compute_flow(prev_gray, gray, fps), target_size)
        return np.concatenate([rgb, fft[..., None], res[..., None], flow], axis=2)

    return np.concatenate([rgb, fft[..., None], res[..., None]], axis=2)


REPO_ROOT = Path(__file__).resolve().parent.parent

def load_normalization_stats(path=None):
    """
    Load per-channel mean/std computed over the training split by
    preprocessing/compute_normalization_stats.py.

    `path` defaults to splits/normalization_stats.json resolved relative to
    the repo root (this file's location), not the caller's cwd — a service
    process importing this module won't generally be launched with the repo
    root as its working directory.

    Returns:
        (mean, std): float32 arrays of length 7, ordered per CHANNEL_NAMES
    """
    if path is None:
        path = REPO_ROOT / "splits" / "normalization_stats.json"
    with open(path) as f:
        stats = json.load(f)
    mean = np.array(stats["mean"], dtype=np.float32)
    std = np.array(stats["std"], dtype=np.float32)
    return mean, std


def normalize_stack(x, mean, std):
    """
    Z-score normalize a (H, W, C) feature stack, channel-by-channel.

    `mean`/`std` must be at least length C; only the first C entries are
    used, so the same stats array works whether `x` is 3, 5, or 7 channels
    (RGB / RGB+FFT+Residual / +Flow) since CHANNEL_NAMES order matches the
    concatenation order used everywhere channels are stacked.
    """
    c = x.shape[-1]
    return (x - mean[:c]) / std[:c]
