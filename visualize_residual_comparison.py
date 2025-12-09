#!/usr/bin/env python3
"""
Generate residual comparison visualization for poster.
Shows real vs synthetic residual maps side-by-side.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import cv2

def compute_residual(image, sigma=1.0):
    """Compute residual map: |I - G_sigma * I|"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    residual = np.abs(gray.astype(np.float32) - blurred.astype(np.float32))
    return residual

def main():
    # Find a real and synthetic frame
    real_frames_dir = Path("data/features/frames/real")
    synthetic_frames_dir = Path("data/features/frames/synthetic")
    
    # Get first available real frame
    real_frame_path = None
    for video_dir in sorted(real_frames_dir.rglob("*")):
        if video_dir.is_dir():
            frames = list(video_dir.glob("frame_*.jpg"))
            if frames:
                real_frame_path = sorted(frames)[0]
                break
    
    # Get first available synthetic frame
    synthetic_frame_path = None
    for video_dir in sorted(synthetic_frames_dir.rglob("*")):
        if video_dir.is_dir():
            frames = list(video_dir.glob("frame_*.jpg"))
            if frames:
                synthetic_frame_path = sorted(frames)[0]
                break
    
    if real_frame_path is None or synthetic_frame_path is None:
        print("Could not find frames!")
        print(f"Real: {real_frame_path}")
        print(f"Synthetic: {synthetic_frame_path}")
        return
    
    print(f"Real frame: {real_frame_path}")
    print(f"Synthetic frame: {synthetic_frame_path}")
    
    # Load frames
    real_img = np.array(Image.open(real_frame_path).convert("RGB"))
    synthetic_img = np.array(Image.open(synthetic_frame_path).convert("RGB"))
    
    # Compute residuals
    real_residual = compute_residual(real_img)
    synthetic_residual = compute_residual(synthetic_img)
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    
    # Real frame and residual
    axes[0, 0].imshow(real_img)
    axes[0, 0].set_title("Real Frame", fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(real_residual, cmap='hot')
    axes[0, 1].set_title("Real Residual", fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Synthetic frame and residual
    axes[1, 0].imshow(synthetic_img)
    axes[1, 0].set_title("Synthetic Frame", fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(synthetic_residual, cmap='hot')
    axes[1, 1].set_title("Synthetic Residual", fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    # Save to poster directory
    output_path = Path("poster/residual_comparison.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved to {output_path}")
    
    # Also save to report directory if it exists
    report_path = Path("report/residual_comparison.png")
    if report_path.parent.exists():
        plt.savefig(report_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Also saved to {report_path}")
    
    plt.close()

if __name__ == "__main__":
    main()

