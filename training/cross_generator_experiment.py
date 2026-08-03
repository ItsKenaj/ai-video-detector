#!/usr/bin/env python3
"""
=============================================================================
Cross-Generator Generalization Experiment
=============================================================================

This script implements a leave-one-generator-out experiment to evaluate
whether a model trained on some AI video generators can detect videos
from unseen generators.

Experiment Design:
    For each generator G in {Veo, RunwayML, CogVideoX5B, ...}:
        1. TRAIN on: all real videos + all synthetic videos EXCEPT from G
        2. TEST on: synthetic videos from G + subset of real videos
        3. RECORD: AUC and accuracy for generator G

Key Research Questions:
    - Do FFT+Residual features capture generator-agnostic artifacts?
    - Which generators are hardest/easiest to detect?
    - Does the model overfit to specific generator patterns?

Output:
    - Per-generator AUC and accuracy
    - Average generalization performance
    - LaTeX table for paper
    - JSON results file

Usage:
    python -m training.cross_generator_experiment
    python -m training.cross_generator_experiment --use-flow
=============================================================================
"""

import json
import os
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score
from PIL import Image
import cv2

from preprocessing.features import resize_flow, normalize_stack, load_normalization_stats
from training.models import ARCHITECTURES, build_model

# =============================================================================
# Configuration
# =============================================================================
DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
EPOCHS = 3      # Fewer epochs for faster experiments (7 models to train)
BATCH_SIZE = 16
LR = 1e-4       # Learning rate for Adam optimizer


# =============================================================================
# Dataset Class
# =============================================================================
class CrossGenDataset(Dataset):
    """
    Custom PyTorch Dataset for cross-generator experiments.
    
    Unlike VideoSplitFrameDataset, this class accepts an arbitrary list of
    video directories rather than reading from split files. This allows
    flexible train/test splits for leave-one-out experiments.
    
    Args:
        video_list: List of video directory paths (e.g., 'data/features/frames/synthetic/...')
        manifest: Dictionary mapping video_id -> {label, generator, ...}
        use_flow: Whether to include optical flow (default: False)
    
    Returns per sample:
        x: Tensor of shape [5, 224, 224] or [7, 224, 224] (with flow),
           z-score normalized using splits/normalization_stats.json
        y: Label (0=real, 1=synthetic)
    """

    def __init__(self, video_list, manifest, use_flow=False, rgb_only=False):
        self.samples = []
        self.use_flow = use_flow
        self.rgb_only = rgb_only
        # Matches dataset_loader.VideoSplitFrameDataset: normalization stats exist to stop
        # FFT/residual scales from swamping RGB, so rgb_only mode doesn't need them.
        if not rgb_only:
            self.norm_mean, self.norm_std = load_normalization_stats()

        # Iterate through each video directory and collect valid frame samples
        for video_dir in video_list:
            label = manifest[video_dir]["label"]
            frame_root = Path(video_dir)
            
            # Construct paths for other modalities using relative path mapping
            # Example: data/features/frames/synthetic/... -> data/features/fft/synthetic/...
            rel = frame_root.relative_to("data/features/frames")
            fft_root = Path("data/features/fft") / rel
            res_root = Path("data/features/residuals") / rel
            flow_root = Path("data/features/flow") / rel
            
            # Find all frame files and check if corresponding features exist
            for frame_path in sorted(frame_root.glob("frame_*.jpg")):
                base = frame_path.stem.replace("frame_", "")  # Extract frame number
                fft_path = fft_root / f"frame_{base}_fft.npy"
                res_path = res_root / f"frame_{base}_residual.npy"
                flow_path = flow_root / f"frame_{base}_flow.npy"
                
                # Only include samples where all required features exist. In rgb_only mode
                # the frame alone is enough -- but we still require fft/res so the sample
                # set is IDENTICAL to the 5-channel run, otherwise an rgb-vs-5ch comparison
                # would silently differ in which frames it trains on as well as in channels.
                if fft_path.exists() and res_path.exists():
                    if not self.use_flow or flow_path.exists():
                        self.samples.append((frame_path, fft_path, res_path, flow_path, label))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Load and preprocess a single frame with all modalities.

        Processing steps:
            1. Load RGB image, normalize to [0, 1]
            2. Load FFT magnitude spectrum (numpy array)
            3. Load residual map (numpy array)
            4. Optionally load optical flow (rescaled on resize)
            5. Resize all to 224x224 for ResNet
            6. Concatenate into a 5- or 7-channel tensor
            7. Z-score normalize using train-split statistics
            8. Convert to PyTorch tensor (channels-first format)
        """
        frame_path, fft_path, res_path, flow_path, label = self.samples[idx]

        # Load and preprocess RGB image
        rgb = np.array(Image.open(frame_path).convert("RGB")).astype(np.float32) / 255.0
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)

        if self.rgb_only:
            x = rgb
        else:
            # Load FFT and residual features (stored as numpy arrays)
            fft = np.load(fft_path).astype(np.float32)
            res = np.load(res_path).astype(np.float32)

            # Resize features to match RGB dimensions
            fft = cv2.resize(fft, (224, 224), interpolation=cv2.INTER_AREA)
            res = cv2.resize(res, (224, 224), interpolation=cv2.INTER_AREA)

            if self.use_flow and flow_path.exists():
                flow = np.load(flow_path).astype(np.float32)
                flow = resize_flow(flow, (224, 224))
                x = np.concatenate([rgb, fft[..., None], res[..., None], flow], axis=2)
            else:
                x = np.concatenate([rgb, fft[..., None], res[..., None]], axis=2)

            x = normalize_stack(x, self.norm_mean, self.norm_std)

        # Convert to PyTorch format: [H, W, C] -> [C, H, W]
        x = np.transpose(x, (2, 0, 1))
        x = torch.from_numpy(x).float()
        y = torch.tensor(label, dtype=torch.float32)

        return x, y


# =============================================================================
# Data Loading Utilities
# =============================================================================
def load_manifest():
    """
    Load the video manifest containing metadata for all videos.
    
    Returns:
        Dictionary mapping video_id -> {video_id, label, generator, num_frames}
    """
    with open("splits/video_manifest.json") as f:
        data = json.load(f)
    return {d["video_id"]: d for d in data}


def get_generators(manifest):
    """
    Extract list of unique AI generators from the manifest.
    
    Args:
        manifest: Video manifest dictionary
    
    Returns:
        Sorted list of generator names (e.g., ['CogVideoX5B', 'RunwayML', 'Veo', ...])
    """
    generators = set()
    for vid, info in manifest.items():
        if info["label"] == 1:  # Only synthetic videos have generators
            generators.add(info["generator"])
    return sorted(list(generators))


def get_videos_by_generator(manifest):
    """
    Group video IDs by their generator (or 'real' for real videos).
    
    Args:
        manifest: Video manifest dictionary
    
    Returns:
        Dictionary mapping generator_name -> list of video_ids
        Special key 'real' contains all real videos
    """
    by_gen = {"real": []}
    for vid, info in manifest.items():
        if info["label"] == 0:
            by_gen["real"].append(vid)
        else:
            gen = info["generator"]
            if gen not in by_gen:
                by_gen[gen] = []
            by_gen[gen].append(vid)
    return by_gen


def train_model(train_videos, manifest, use_flow=False, epochs=EPOCHS, arch="resnet18",
                rgb_only=False):
    """
    Train a model on the given video list.

    Args:
        train_videos: List of video directory paths for training
        manifest: Video manifest for label lookup
        use_flow: Include optical flow (7 channels) instead of 5
        epochs: Number of training epochs
        arch: backbone architecture, one of training.models.ARCHITECTURES
        rgb_only: 3 channels (RGB only), for the ingredient probe measuring what the
            FFT/residual channels actually contribute to cross-generator generalization

    Returns:
        Trained PyTorch model
    """
    # Create dataset and dataloader
    train_ds = CrossGenDataset(train_videos, manifest, use_flow=use_flow, rgb_only=rgb_only)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    # Initialize model, loss function, and optimizer
    in_channels = 3 if rgb_only else (7 if use_flow else 5)
    model = build_model(arch=arch, in_channels=in_channels).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()  # Binary cross-entropy with logits
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    # Training loop
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for x, y in train_dl:
            # Move data to GPU if available
            x, y = x.to(DEVICE), y.to(DEVICE).unsqueeze(1)
            
            # Forward pass
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
    
    return model


def evaluate_model(model, test_videos, manifest, use_flow=False, rgb_only=False):
    """
    Evaluate model on test videos using video-level aggregation.

    Evaluation process:
        1. Run inference on all frames from test videos
        2. Group predictions by video (parent directory)
        3. Compute mean probability per video (aggregation)
        4. Calculate video-level AUC and accuracy

    Args:
        model: Trained PyTorch model
        test_videos: List of video directory paths for testing
        manifest: Video manifest for label lookup
        use_flow: Whether the model was trained with optical flow

    Returns:
        Tuple of (auc, accuracy, num_videos)
        Note: auc may be None if only one class is present in test set
    """
    test_ds = CrossGenDataset(test_videos, manifest, use_flow=use_flow, rgb_only=rgb_only)
    
    # Handle empty test set
    if len(test_ds) == 0:
        return None, None, 0
    
    # Use shuffle=False and num_workers=0 for deterministic sample ordering
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    model.eval()
    video_scores = {}   # video_dir -> list of frame probabilities
    video_labels = {}   # video_dir -> label
    
    sample_idx = 0  # Track current sample for correct mapping
    with torch.no_grad():
        for x, y in test_dl:
            x = x.to(DEVICE)
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            
            # Map each prediction to its video using tracked index
            for prob in probs:
                frame_path, _, _, _, label = test_ds.samples[sample_idx]
                video_dir = str(Path(frame_path).parent)
                
                if video_dir not in video_scores:
                    video_scores[video_dir] = []
                    video_labels[video_dir] = label
                video_scores[video_dir].append(prob)
                sample_idx += 1
    
    # Aggregate frame predictions to video level using mean
    final_scores = []
    final_labels = []
    for vid, scores in video_scores.items():
        final_scores.append(float(np.mean(scores)))
        final_labels.append(video_labels[vid])
    
    # Handle case where only one class is present (can't compute AUC)
    if len(set(final_labels)) < 2:
        preds = (np.array(final_scores) > 0.5).astype(int)
        acc = accuracy_score(final_labels, preds)
        return None, acc, len(final_labels)
    
    # Compute metrics
    auc = roc_auc_score(final_labels, final_scores)
    preds = (np.array(final_scores) > 0.5).astype(int)
    acc = accuracy_score(final_labels, preds)
    
    return auc, acc, len(final_labels)


# =============================================================================
# Main Experiment
# =============================================================================
def main():
    """
    Run the complete cross-generator generalization experiment.

    Experiment loop:
        For each generator G:
            1. Create train set: all real + synthetic (except G)
            2. Create test set: G synthetic + subset of real
            3. Train model from scratch
            4. Evaluate on test set
            5. Record results
    """
    parser = argparse.ArgumentParser(description="Cross-generator generalization experiment")
    parser.add_argument("--use-flow", action="store_true", help="Include optical flow (7 channels)")
    parser.add_argument("--arch", type=str, default="resnet18", choices=ARCHITECTURES,
                        help="Backbone architecture (default: resnet18)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base random seed. Each fold derives its own seed from "
                             "this plus the held-out generator's position, so a resumed "
                             "run reproduces the same folds as an uninterrupted one "
                             "(default: 42)")
    parser.add_argument("--rgb-only", action="store_true",
                        help="Use only RGB (3 channels), dropping FFT/residual. Ingredient "
                             "probe 2: measures what those channels contribute to "
                             "cross-generator generalization (see HANDOFF.md)")
    args = parser.parse_args()
    use_flow = args.use_flow
    arch = args.arch
    seed = args.seed
    rgb_only = args.rgb_only
    if use_flow and rgb_only:
        raise ValueError("Cannot use both --use-flow and --rgb-only. Choose one.")

    print("\n" + "=" * 70)
    print("CROSS-GENERATOR GENERALIZATION EXPERIMENT")
    print("Leave-One-Generator-Out Training")
    mode_label = "RGB-only (3ch)" if rgb_only else ("With Flow (7ch)" if use_flow else "No Flow (5ch)")
    print(f"Mode: {mode_label} | Arch: {arch}")
    print("=" * 70)

    # Set random seeds for reproducibility. Each fold re-seeds from a derived
    # per-fold seed inside the loop below, so that resuming a partially
    # completed run yields the same folds as an uninterrupted one.
    random.seed(seed)
    torch.manual_seed(seed)
    
    # Load data
    manifest = load_manifest()
    videos_by_gen = get_videos_by_generator(manifest)
    generators = [g for g in videos_by_gen.keys() if g != "real"]
    
    # Print dataset statistics
    print(f"\nFound {len(generators)} generators:")
    for gen in generators:
        print(f"  - {gen}: {len(videos_by_gen[gen])} videos")
    print(f"  - real: {len(videos_by_gen['real'])} videos")
    
    results = []
    
    # Each fold is written to its own file as soon as it finishes, so an
    # interrupted run resumes instead of losing everything: long jobs on this
    # machine get killed externally (HANDOFF.md) and a 16-fold run is hours.
    fold_suffix = "_rgb" if rgb_only else ("_flow" if use_flow else "")
    fold_dir = Path("results/cross_generator/folds")
    fold_dir.mkdir(parents=True, exist_ok=True)

    def fold_path(gen):
        return fold_dir / f"{arch}{fold_suffix}_seed{seed}_{gen}.json"

    for gen in generators:
        if fold_path(gen).exists():
            results.append(json.loads(fold_path(gen).read_text()))
            print(f"  [resume] {gen}: already complete, skipping")
    done = {r["generator"] for r in results}

    # Fold seeds are derived from a stable sorted position rather than the
    # generator's hash: Python salts str hashes per process, which would make
    # the fold seed differ between runs.
    fold_order = sorted(generators)

    # Main experiment loop: iterate through each generator as held-out
    for held_out_gen in generators:
        if held_out_gen in done:
            continue
        print(f"\n{'='*70}")
        print(f"HELD OUT: {held_out_gen}")
        print(f"{'='*70}")

        # Re-seed per fold so this fold's real_test sample and weight init do
        # not depend on how many folds ran earlier in this process.
        fold_seed = seed + 1000 * (fold_order.index(held_out_gen) + 1)
        random.seed(fold_seed)
        torch.manual_seed(fold_seed)

        # Build training set: all real + all synthetic EXCEPT held_out_gen
        train_videos = videos_by_gen["real"].copy()
        for gen in generators:
            if gen != held_out_gen:
                train_videos.extend(videos_by_gen[gen])
        
        # Build test set: held_out_gen + subset of real (need both classes for AUC)
        # Use 1/3 of real videos for testing to ensure class balance
        real_test = random.sample(videos_by_gen["real"], len(videos_by_gen["real"]) // 3)
        test_videos = videos_by_gen[held_out_gen] + real_test
        
        # Remove test real videos from training to avoid leakage
        train_videos = [v for v in train_videos if v not in real_test]
        
        print(f"Train: {len(train_videos)} videos")
        print(f"Test: {len(test_videos)} videos ({len(videos_by_gen[held_out_gen])} {held_out_gen} + {len(real_test)} real)")
        
        # Train model
        print(f"Training for {EPOCHS} epochs...")
        model = train_model(train_videos, manifest, use_flow=use_flow, epochs=EPOCHS,
                            arch=arch, rgb_only=rgb_only)

        # Evaluate
        print("Evaluating on held-out generator...")
        auc, acc, n_videos = evaluate_model(model, test_videos, manifest, use_flow=use_flow,
                                            rgb_only=rgb_only)
        
        # Record results
        if auc is not None:
            print(f"Results: AUC={auc:.4f}, Acc={acc:.4f}")
            results.append({
                "generator": held_out_gen,
                "auc": auc,
                "accuracy": acc,
                "n_test_videos": n_videos
            })
        else:
            print(f"Results: AUC=N/A (single class), Acc={acc:.4f}")
            results.append({
                "generator": held_out_gen,
                "auc": None,
                "accuracy": acc,
                "n_test_videos": n_videos
            })

        # Persist this fold before starting the next one, so an external kill
        # costs at most the fold in flight.
        fold_path(held_out_gen).write_text(json.dumps(results[-1], indent=2))
    
    # ==========================================================================
    # Print Summary Results
    # ==========================================================================
    print("\n" + "=" * 70)
    print("CROSS-GENERATOR GENERALIZATION RESULTS")
    print("=" * 70)
    print(f"\n{'Held-Out Generator':<25} {'AUC':<10} {'Accuracy':<10} {'N Videos':<10}")
    print("-" * 55)
    
    valid_aucs = []
    for r in results:
        auc_str = f"{r['auc']:.4f}" if r['auc'] is not None else "N/A"
        print(f"{r['generator']:<25} {auc_str:<10} {r['accuracy']:.4f}     {r['n_test_videos']:<10}")
        if r['auc'] is not None:
            valid_aucs.append(r['auc'])
    
    print("-" * 55)
    if valid_aucs:
        avg_auc = np.mean(valid_aucs)
        std_auc = np.std(valid_aucs)
        print(f"{'AVERAGE':<25} {avg_auc:.4f}     (±{std_auc:.4f})")
    
    # ==========================================================================
    # Analysis and Interpretation
    # ==========================================================================
    print("\nANALYSIS:")
    if valid_aucs:
        best = max(results, key=lambda x: x['auc'] if x['auc'] else 0)
        worst = min([r for r in results if r['auc']], key=lambda x: x['auc'])
        print(f"  Easiest to detect: {best['generator']} (AUC={best['auc']:.4f})")
        print(f"  Hardest to detect: {worst['generator']} (AUC={worst['auc']:.4f})")
        print(f"  Average generalization: {avg_auc:.4f} +/- {std_auc:.4f}")
        
        # Interpret generalization quality
        if avg_auc > 0.85:
            print("\n  [GOOD] Model generalizes well across generators")
            print("         FFT+Residual features capture generator-agnostic artifacts")
        elif avg_auc > 0.70:
            print("\n  [MODERATE] Moderate generalization across generators")
            print("             Some generator-specific patterns may exist")
        else:
            print("\n  [POOR] Poor generalization across generators")
            print("         Model may be overfitting to specific generator artifacts")
    
    # ==========================================================================
    # Save Results
    # ==========================================================================
    out_dir = Path("results/cross_generator")
    out_dir.mkdir(parents=True, exist_ok=True)

    # arch always included so multi-backbone sweeps (docs/EXPERIMENT_PLAN.md
    # Step D1) don't overwrite each other's results.
    suffix = "_rgb" if rgb_only else ("_flow" if use_flow else "")
    out_name = f"results_{arch}{suffix}.json"
    with open(out_dir / out_name, "w") as f:
        json.dump({
            "experiment": "leave-one-generator-out",
            "use_flow": use_flow,
            "rgb_only": rgb_only,
            "arch": arch,
            "epochs": EPOCHS,
            "results": results,
            "average_auc": float(np.mean(valid_aucs)) if valid_aucs else None,
            "std_auc": float(np.std(valid_aucs)) if valid_aucs else None
        }, f, indent=2)

    print(f"\nResults saved to {out_dir}/{out_name}")
    
    # ==========================================================================
    # LaTeX Table Output
    # ==========================================================================
    print("\nLATEX TABLE (copy to paper):")
    print("-" * 55)
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\begin{tabular}{lcc}")
    print(r"\toprule")
    print(r"Held-Out Generator & AUC & Accuracy \\")
    print(r"\midrule")
    for r in results:
        auc_str = f"{r['auc']:.4f}" if r['auc'] else "N/A"
        print(f"{r['generator']} & {auc_str} & {r['accuracy']:.4f} \\\\")
    print(r"\midrule")
    if valid_aucs:
        print(f"Average & {np.mean(valid_aucs):.4f} & -- \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{Cross-generator generalization results. Model trained on N-1 generators, tested on held-out generator.}")
    print(r"\label{tab:cross-gen}")
    print(r"\end{table}")
    print("-" * 55)


if __name__ == "__main__":
    main()