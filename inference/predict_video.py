#!/usr/bin/env python3
"""
=============================================================================
Single Video Prediction Script
=============================================================================

Run AI-generated video detection on a single video file using a trained model.

This script:
    1. Loads a trained ResNet18 model checkpoint
    2. Extracts frames from the input video
    3. Computes forensic features (FFT, residual, optical flow) on-the-fly
    4. Runs inference on each frame
    5. Aggregates predictions using mean pooling
    6. Outputs a final probability and classification

Usage:
    # Default model (5-channel: RGB + FFT + Residual)
    python -m inference.predict_video path/to/video.mp4
    
    # Specify a different checkpoint
    python -m inference.predict_video path/to/video.mp4 --model resnet18_flow.pt --use-flow
    
    # RGB-only model
    python -m inference.predict_video path/to/video.mp4 --model resnet18_rgb.pt --rgb-only

Output:
    Prints classification result with confidence score.

=============================================================================
"""

import argparse
import torch
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

from preprocessing.features import build_frame_stack, normalize_stack, load_normalization_stats
from training.models import ARCHITECTURES, load_checkpoint

# =============================================================================
# Configuration
# =============================================================================
DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
DEFAULT_MODEL = "resnet18.pt"


# =============================================================================
# Model Loading
# =============================================================================
def load_model(weights_path, in_channels, arch="resnet18"):
    """
    Load a trained model from checkpoint.

    Args:
        weights_path: Path to the .pt checkpoint file
        in_channels: Number of input channels (3, 5, or 7)
        arch: backbone architecture, one of training.models.ARCHITECTURES

    Returns:
        Model in evaluation mode on appropriate device
    """
    return load_checkpoint(weights_path, arch=arch, in_channels=in_channels, device=DEVICE)


# =============================================================================
# Feature Extraction
# =============================================================================
def preprocess_frame(frame, prev_frame=None, use_flow=False, rgb_only=False, norm_stats=None, fps=None):
    """
    Build the model-input tensor for a single frame.

    Delegates the actual feature computation to
    preprocessing.features.build_frame_stack, the same function the batch
    preprocessing pipeline uses for training data — this is what keeps
    inference-time features consistent with what the model was trained on
    (same FFT/residual formulas, same native-resolution-then-resize order,
    same flow convention, same fps-normalized flow magnitude). Normalization
    uses the same train-split stats training used, via
    preprocessing.features.normalize_stack.

    Args:
        frame: BGR frame from OpenCV (uint8), native resolution
        prev_frame: immediately preceding raw BGR frame, native resolution
            (required for optical flow)
        use_flow: Whether to compute optical flow
        rgb_only: Whether to use only RGB channels
        norm_stats: (mean, std) tuple from load_normalization_stats();
            required unless rgb_only=True
        fps: native fps of the source video, required if use_flow=True

    Returns:
        Tensor of shape [1, C, 224, 224] ready for model input
    """
    kwargs = {"fps": fps} if fps is not None else {}
    x = build_frame_stack(frame, prev_frame_bgr=prev_frame, use_flow=use_flow, rgb_only=rgb_only, **kwargs)

    if not rgb_only:
        mean, std = norm_stats
        x = normalize_stack(x, mean, std)

    # Convert to PyTorch format: [H, W, C] -> [1, C, H, W]
    x = np.transpose(x, (2, 0, 1))
    x = torch.from_numpy(x).float().unsqueeze(0).to(DEVICE)

    return x


# =============================================================================
# Video Prediction
# =============================================================================
def predict_video(video_path, model, use_flow=False, rgb_only=False, sample_rate=1,
                   norm_stats_path=None):
    """
    Run prediction on a video file.

    Args:
        video_path: Path to video file
        model: Loaded PyTorch model
        use_flow: Whether model uses optical flow
        rgb_only: Whether model uses only RGB
        sample_rate: Process every Nth frame (default: 1 = all frames)
        norm_stats_path: Path to normalization_stats.json; defaults to
            splits/normalization_stats.json (see load_normalization_stats).
            Callers using an exported artifact bundle should pass its
            bundled copy instead, so the artifact is self-contained.

    Returns:
        Dictionary containing:
            - mean_score: Average probability across frames
            - frame_scores: List of per-frame probabilities
            - num_frames: Total frames processed
            - classification: "SYNTHETIC" or "REAL"
    """
    norm_stats = None if rgb_only else load_normalization_stats(norm_stats_path)

    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    frame_scores = []
    prev_frame = None
    frame_idx = 0
    
    pbar = tqdm(total=total_frames, desc="Processing frames")
    
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Sample frames according to sample_rate
            if frame_idx % sample_rate == 0:
                # Preprocess frame
                x = preprocess_frame(
                    frame,
                    prev_frame=prev_frame if use_flow else None,
                    use_flow=use_flow,
                    rgb_only=rgb_only,
                    norm_stats=norm_stats,
                    fps=fps,
                )
                
                # Run inference
                logit = model(x)
                prob = torch.sigmoid(logit).item()
                frame_scores.append(prob)
            
            # Store for optical flow computation
            if use_flow:
                prev_frame = frame.copy()
            
            frame_idx += 1
            pbar.update(1)
    
    cap.release()
    pbar.close()
    
    # Aggregate frame predictions
    mean_score = float(np.mean(frame_scores)) if frame_scores else 0.0
    classification = "SYNTHETIC" if mean_score > 0.5 else "REAL"
    
    return {
        "mean_score": mean_score,
        "frame_scores": frame_scores,
        "num_frames": len(frame_scores),
        "total_video_frames": total_frames,
        "fps": fps,
        "classification": classification,
        "confidence": confidence_bucket(mean_score),
    }


def confidence_bucket(mean_score):
    """
    Bucket a mean synthetic-score into a HIGH/MEDIUM/LOW confidence label.

    Distance from 0.5 (maximum uncertainty) scaled to [0, 1]. Shared between
    the CLI and any API caller so the two never drift apart on what counts
    as "confident."
    """
    confidence = abs(mean_score - 0.5) * 2
    if confidence > 0.8:
        label = "HIGH"
    elif confidence > 0.5:
        label = "MEDIUM"
    else:
        label = "LOW"
    return {"label": label, "score": confidence}


# =============================================================================
# Main Entry Point
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Predict whether a video is AI-generated or real",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python -m inference.predict_video video.mp4
    python -m inference.predict_video video.mp4 --model resnet18_flow.pt --use-flow
    python -m inference.predict_video video.mp4 --model resnet18_rgb.pt --rgb-only
    python -m inference.predict_video video.mp4 --sample-rate 10  # Every 10th frame
        """
    )
    
    parser.add_argument("video", type=str, help="Path to video file")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"Model checkpoint in results/checkpoints/ (default: {DEFAULT_MODEL})")
    parser.add_argument("--use-flow", action="store_true",
                        help="Use optical flow features (7 channels)")
    parser.add_argument("--rgb-only", action="store_true",
                        help="Use only RGB features (3 channels)")
    parser.add_argument("--arch", type=str, default="resnet18", choices=ARCHITECTURES,
                        help="Backbone architecture the checkpoint was trained with "
                             "(default: resnet18)")
    parser.add_argument("--sample-rate", type=int, default=1,
                        help="Process every Nth frame (default: 1)")
    parser.add_argument("--verbose", action="store_true",
                        help="Show per-frame scores")
    
    args = parser.parse_args()
    
    # Validate inputs
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        return 1
    
    if args.use_flow and args.rgb_only:
        print("Error: Cannot use both --use-flow and --rgb-only")
        return 1
    
    # Determine model path and channels
    ckpt_path = Path("results/checkpoints") / args.model
    if not ckpt_path.exists():
        print(f"Error: Model checkpoint not found: {ckpt_path}")
        return 1
    
    if args.rgb_only:
        in_channels = 3
        mode = "RGB-only (3ch)"
    elif args.use_flow:
        in_channels = 7
        mode = "Full (7ch with optical flow)"
    else:
        in_channels = 5
        mode = "Baseline (5ch: RGB + FFT + Residual)"
    
    # Print header
    print("\n" + "="*60)
    print("AI-Generated Video Detection")
    print("="*60)
    print(f"Video:    {video_path.name}")
    print(f"Model:    {args.model}")
    print(f"Mode:     {mode}")
    print(f"Device:   {DEVICE}")
    print("="*60 + "\n")
    
    # Load model
    print("Loading model...")
    model = load_model(ckpt_path, in_channels, arch=args.arch)
    
    # Run prediction
    print("Running inference...\n")
    results = predict_video(
        video_path, model,
        use_flow=args.use_flow,
        rgb_only=args.rgb_only,
        sample_rate=args.sample_rate
    )
    
    # Print results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Frames analyzed:    {results['num_frames']} / {results['total_video_frames']}")
    print(f"Video FPS:          {results['fps']:.1f}")
    print(f"\nSynthetic score:    {results['mean_score']:.4f}")
    print(f"Classification:     {results['classification']}")
    
    # Confidence interpretation
    conf = results["confidence"]
    print(f"Confidence:         {conf['label']} ({conf['score']:.1%})")
    print("="*60 + "\n")
    
    # Verbose output
    if args.verbose and results['frame_scores']:
        print("Per-frame scores (first 20):")
        for i, score in enumerate(results['frame_scores'][:20]):
            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
            print(f"  Frame {i:4d}: {score:.3f} [{bar}]")
        if len(results['frame_scores']) > 20:
            print(f"  ... and {len(results['frame_scores']) - 20} more frames")
        print()
    
    return 0


if __name__ == "__main__":
    exit(main())
