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
import torch.nn as nn
import cv2
import numpy as np
from pathlib import Path
import torchvision.models as models
from tqdm import tqdm

# =============================================================================
# Configuration
# =============================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_MODEL = "resnet18.pt"


# =============================================================================
# Model Loading
# =============================================================================
def load_model(weights_path, in_channels):
    """
    Load a trained ResNet18 model from checkpoint.
    
    Args:
        weights_path: Path to the .pt checkpoint file
        in_channels: Number of input channels (3, 5, or 7)
    
    Returns:
        Model in evaluation mode on appropriate device
    """
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 1)
    
    state = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    
    model.to(DEVICE)
    model.eval()
    
    return model


# =============================================================================
# Feature Extraction
# =============================================================================
def compute_fft(gray):
    """
    Compute log-magnitude FFT spectrum from grayscale image.
    
    Args:
        gray: Grayscale image normalized to [0, 1]
    
    Returns:
        Log-magnitude FFT spectrum (centered)
    """
    f = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.log(np.abs(f) + 1e-8)
    return magnitude.astype(np.float32)


def compute_residual(gray):
    """
    Compute high-frequency residual using Laplacian filter.
    
    Args:
        gray: Grayscale image normalized to [0, 1]
    
    Returns:
        Laplacian residual map
    """
    residual = cv2.Laplacian(gray, cv2.CV_32F)
    return residual


def compute_optical_flow(prev_gray, curr_gray):
    """
    Compute optical flow between consecutive frames using Farneback method.
    
    Args:
        prev_gray: Previous frame (grayscale, uint8)
        curr_gray: Current frame (grayscale, uint8)
    
    Returns:
        Flow array of shape [H, W, 2] (dx, dy)
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray,
        flow=None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )
    return flow.astype(np.float32)


def preprocess_frame(frame, prev_frame=None, use_flow=False, rgb_only=False):
    """
    Preprocess a single frame and compute forensic features.
    
    Processing Pipeline:
        1. Resize to 224x224
        2. Normalize RGB to [0, 1]
        3. Compute FFT and residual from grayscale
        4. Optionally compute optical flow
        5. Stack channels and convert to tensor
    
    Args:
        frame: BGR frame from OpenCV (uint8)
        prev_frame: Previous frame for optical flow (optional)
        use_flow: Whether to compute optical flow
        rgb_only: Whether to use only RGB channels
    
    Returns:
        Tensor of shape [1, C, 224, 224] ready for model input
    """
    # Resize frame
    frame_resized = cv2.resize(frame, (224, 224))
    
    # Convert to RGB and normalize
    rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    
    if rgb_only:
        # 3-channel mode
        x = rgb
    else:
        # Compute grayscale for forensic features
        gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        
        # Compute FFT and residual
        fft = compute_fft(gray)
        residual = compute_residual(gray)
        
        # Resize features to match (they should already be 224x224)
        fft = cv2.resize(fft, (224, 224))
        residual = cv2.resize(residual, (224, 224))
        
        if use_flow and prev_frame is not None:
            # Compute optical flow between previous and current frame
            prev_gray = cv2.cvtColor(cv2.resize(prev_frame, (224, 224)), cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
            flow = compute_optical_flow(prev_gray, curr_gray)
            
            # 7-channel mode: RGB(3) + FFT(1) + Residual(1) + Flow(2)
            x = np.concatenate([rgb, fft[..., None], residual[..., None], flow], axis=2)
        else:
            # 5-channel mode: RGB(3) + FFT(1) + Residual(1)
            x = np.concatenate([rgb, fft[..., None], residual[..., None]], axis=2)
    
    # Convert to PyTorch format: [H, W, C] -> [1, C, H, W]
    x = np.transpose(x, (2, 0, 1))
    x = torch.from_numpy(x).float().unsqueeze(0).to(DEVICE)
    
    return x


# =============================================================================
# Video Prediction
# =============================================================================
def predict_video(video_path, model, use_flow=False, rgb_only=False, sample_rate=1):
    """
    Run prediction on a video file.
    
    Args:
        video_path: Path to video file
        model: Loaded PyTorch model
        use_flow: Whether model uses optical flow
        rgb_only: Whether model uses only RGB
        sample_rate: Process every Nth frame (default: 1 = all frames)
    
    Returns:
        Dictionary containing:
            - mean_score: Average probability across frames
            - frame_scores: List of per-frame probabilities
            - num_frames: Total frames processed
            - classification: "SYNTHETIC" or "REAL"
    """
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
                    rgb_only=rgb_only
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
        "classification": classification
    }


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
    model = load_model(ckpt_path, in_channels)
    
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
    confidence = abs(results['mean_score'] - 0.5) * 2  # Scale to [0, 1]
    if confidence > 0.8:
        conf_str = "HIGH"
    elif confidence > 0.5:
        conf_str = "MEDIUM"
    else:
        conf_str = "LOW"
    print(f"Confidence:         {conf_str} ({confidence:.1%})")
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
