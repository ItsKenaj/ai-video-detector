#!/usr/bin/env python3
"""
=============================================================================
Single-to-Cross Generator Experiment
=============================================================================

This script tests whether a model trained on a SINGLE generator can
generalize to detect videos from OTHER generators it has never seen.

Hypothesis:
    If FFT+Residual features capture generator-agnostic artifacts, then
    a model trained on just one generator should still detect others.
    Conversely, if generators have unique signatures, single-generator
    training will fail on unseen generators.

Experiment Design:
    For each generator G:
        1. TRAIN on: real videos + synthetic videos FROM G ONLY
        2. TEST on: real videos + synthetic videos FROM ALL OTHER generators
        3. RECORD: Overall AUC + per-generator breakdown

Research Questions:
    - Can a single-generator model generalize to unseen generators?
    - Which generator produces the most generalizable detector?
    - Do some generators share similar artifacts?

Usage:
    python -m training.single_generator_experiment
    python -m training.single_generator_experiment --use-flow
=============================================================================
"""

import json
import random
from pathlib import Path
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score, accuracy_score
from PIL import Image
import cv2

from training.models import ARCHITECTURES, build_model

# =============================================================================
# Configuration
# =============================================================================
DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
EPOCHS = 5
BATCH_SIZE = 16
LR = 1e-4


# =============================================================================
# Dataset Class
# =============================================================================
class SingleGenDataset(Dataset):
    """Dataset that loads videos from a custom list with optional flow."""
    
    def __init__(self, video_list, manifest, use_flow=False):
        self.samples = []
        self.use_flow = use_flow
        
        for video_dir in video_list:
            label = manifest[video_dir]["label"]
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
                    if not self.use_flow or flow_path.exists():
                        self.samples.append((frame_path, fft_path, res_path, flow_path, label))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        frame_path, fft_path, res_path, flow_path, label = self.samples[idx]
        
        # RGB
        rgb = np.array(Image.open(frame_path).convert("RGB")).astype(np.float32) / 255.0
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        
        # FFT + residual
        fft = np.load(fft_path).astype(np.float32)
        res = np.load(res_path).astype(np.float32)
        fft = cv2.resize(fft, (224, 224), interpolation=cv2.INTER_AREA)
        res = cv2.resize(res, (224, 224), interpolation=cv2.INTER_AREA)
        
        if self.use_flow and flow_path.exists():
            # 7-channel: RGB + FFT + Residual + Flow
            flow = np.load(flow_path).astype(np.float32)
            flow = cv2.resize(flow, (224, 224), interpolation=cv2.INTER_AREA)
            x = np.concatenate([rgb, fft[..., None], res[..., None], flow], axis=2)
        else:
            # 5-channel: RGB + FFT + Residual
            x = np.concatenate([rgb, fft[..., None], res[..., None]], axis=2)
        
        x = np.transpose(x, (2, 0, 1))
        x = torch.from_numpy(x).float()
        y = torch.tensor(label, dtype=torch.float32)
        
        return x, y


# =============================================================================
# Helper Functions
# =============================================================================
def load_manifest():
    with open("splits/video_manifest.json") as f:
        data = json.load(f)
    return {d["video_id"]: d for d in data}


def get_videos_by_generator(manifest):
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


def train_model(train_videos, manifest, use_flow=False, epochs=EPOCHS, arch="resnet18"):
    train_ds = SingleGenDataset(train_videos, manifest, use_flow=use_flow)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    in_channels = 7 if use_flow else 5
    model = build_model(arch=arch, in_channels=in_channels).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    model.train()
    for epoch in range(epochs):
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE).unsqueeze(1)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
    
    return model


def evaluate_model(model, test_videos, manifest, use_flow=False):
    """Evaluate and return overall metrics."""
    test_ds = SingleGenDataset(test_videos, manifest, use_flow=use_flow)
    
    if len(test_ds) == 0:
        return None, None, 0
    
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    model.eval()
    video_scores = {}
    video_labels = {}
    
    sample_idx = 0
    with torch.no_grad():
        for x, y in test_dl:
            x = x.to(DEVICE)
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            
            for prob in probs:
                frame_path, _, _, _, label = test_ds.samples[sample_idx]
                video_dir = str(Path(frame_path).parent)
                if video_dir not in video_scores:
                    video_scores[video_dir] = []
                    video_labels[video_dir] = label
                video_scores[video_dir].append(prob)
                sample_idx += 1
    
    final_scores = []
    final_labels = []
    for vid, scores in video_scores.items():
        final_scores.append(float(np.mean(scores)))
        final_labels.append(video_labels[vid])
    
    if len(set(final_labels)) < 2:
        preds = (np.array(final_scores) > 0.5).astype(int)
        acc = accuracy_score(final_labels, preds)
        return None, acc, len(final_labels)
    
    auc = roc_auc_score(final_labels, final_scores)
    preds = (np.array(final_scores) > 0.5).astype(int)
    acc = accuracy_score(final_labels, preds)
    
    return auc, acc, len(final_labels)


def evaluate_per_generator(model, test_videos_by_gen, real_test, manifest, use_flow=False):
    """
    Evaluate model separately on each generator for detailed breakdown.
    
    Returns dict: {generator_name: {'auc': X, 'acc': Y, 'n': Z}}
    """
    results = {}
    
    for gen, gen_videos in test_videos_by_gen.items():
        # Test set: this generator's videos + real videos
        test_videos = gen_videos + real_test
        auc, acc, n = evaluate_model(model, test_videos, manifest, use_flow=use_flow)
        results[gen] = {'auc': auc, 'accuracy': acc, 'n_videos': n}
    
    return results


# =============================================================================
# Main Experiment
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Single-to-Cross generator experiment")
    parser.add_argument("--use-flow", action="store_true", help="Include optical flow (7 channels)")
    parser.add_argument("--arch", type=str, default="resnet18", choices=ARCHITECTURES,
                        help="Backbone architecture (default: resnet18)")
    args = parser.parse_args()

    use_flow = args.use_flow
    arch = args.arch

    print("\n" + "=" * 70)
    print("SINGLE-TO-CROSS GENERATOR EXPERIMENT")
    print(f"Mode: {'With Flow (7ch)' if use_flow else 'No Flow (5ch)'} | Arch: {arch}")
    print("Train on ONE generator -> Test on ALL OTHER generators")
    print("=" * 70)
    
    random.seed(42)
    torch.manual_seed(42)
    
    manifest = load_manifest()
    videos_by_gen = get_videos_by_generator(manifest)
    generators = [g for g in videos_by_gen.keys() if g != "real"]
    
    print(f"\nFound {len(generators)} generators:")
    for gen in generators:
        print(f"  - {gen}: {len(videos_by_gen[gen])} videos")
    print(f"  - real: {len(videos_by_gen['real'])} videos")
    
    # Split real videos once (70% train, 30% test)
    real_videos = videos_by_gen["real"].copy()
    random.shuffle(real_videos)
    n_real_train = int(0.7 * len(real_videos))
    real_train = real_videos[:n_real_train]
    real_test = real_videos[n_real_train:]
    
    all_results = []
    
    # Main experiment: for each generator, train ONLY on that generator
    for train_gen in generators:
        print(f"\n{'='*70}")
        print(f"TRAINING ON: {train_gen}")
        print(f"{'='*70}")
        
        # Train set: real + ONLY this generator
        train_videos = real_train + videos_by_gen[train_gen]
        random.shuffle(train_videos)
        
        print(f"Train: {len(train_videos)} videos ({len(real_train)} real + {len(videos_by_gen[train_gen])} {train_gen})")
        
        # Train
        print(f"Training for {EPOCHS} epochs...")
        model = train_model(train_videos, manifest, use_flow=use_flow, epochs=EPOCHS, arch=arch)
        
        # Test on ALL OTHER generators
        other_generators = [g for g in generators if g != train_gen]
        test_videos_by_gen = {g: videos_by_gen[g] for g in other_generators}
        
        # Overall test set: all other generators + real test
        all_test_synthetic = []
        for g in other_generators:
            all_test_synthetic.extend(videos_by_gen[g])
        all_test_videos = real_test + all_test_synthetic
        
        print(f"Test: {len(all_test_videos)} videos ({len(real_test)} real + {len(all_test_synthetic)} synthetic from {len(other_generators)} other generators)")
        
        # Evaluate overall
        print("Evaluating on ALL other generators...")
        overall_auc, overall_acc, n_videos = evaluate_model(model, all_test_videos, manifest, use_flow=use_flow)
        
        # Evaluate per-generator breakdown
        print("Evaluating per-generator breakdown...")
        per_gen_results = evaluate_per_generator(model, test_videos_by_gen, real_test, manifest, use_flow=use_flow)
        
        # Print results
        if overall_auc is not None:
            print(f"\nOVERALL: AUC={overall_auc:.4f}, Acc={overall_acc:.4f}")
        else:
            print(f"\nOVERALL: AUC=N/A, Acc={overall_acc:.4f}")
        
        print(f"\nPer-generator breakdown (model trained on {train_gen}):")
        print(f"  {'Test Generator':<25} {'AUC':<10} {'Acc':<10}")
        print(f"  {'-'*45}")
        for test_gen, metrics in per_gen_results.items():
            auc_str = f"{metrics['auc']:.4f}" if metrics['auc'] else "N/A"
            print(f"  {test_gen:<25} {auc_str:<10} {metrics['accuracy']:.4f}")
        
        all_results.append({
            "train_generator": train_gen,
            "overall_auc": overall_auc,
            "overall_accuracy": overall_acc,
            "n_test_videos": n_videos,
            "per_generator": per_gen_results
        })
    
    # ==========================================================================
    # Summary
    # ==========================================================================
    print("\n" + "=" * 70)
    print("SINGLE-TO-CROSS GENERATOR SUMMARY")
    print(f"Mode: {'With Flow (7ch)' if use_flow else 'No Flow (5ch)'}")
    print("=" * 70)
    
    print(f"\n{'Train Generator':<25} {'Overall AUC':<15} {'Overall Acc':<15}")
    print("-" * 55)
    
    valid_aucs = []
    for r in all_results:
        auc_str = f"{r['overall_auc']:.4f}" if r['overall_auc'] else "N/A"
        print(f"{r['train_generator']:<25} {auc_str:<15} {r['overall_accuracy']:.4f}")
        if r['overall_auc']:
            valid_aucs.append(r['overall_auc'])
    
    print("-" * 55)
    if valid_aucs:
        avg_auc = np.mean(valid_aucs)
        std_auc = np.std(valid_aucs)
        print(f"{'AVERAGE':<25} {avg_auc:.4f}         (+/- {std_auc:.4f})")
        
        # Find best and worst
        best = max([r for r in all_results if r['overall_auc']], key=lambda x: x['overall_auc'])
        worst = min([r for r in all_results if r['overall_auc']], key=lambda x: x['overall_auc'])
        print(f"\nBest single-gen model: {best['train_generator']} (AUC={best['overall_auc']:.4f})")
        print(f"Worst single-gen model: {worst['train_generator']} (AUC={worst['overall_auc']:.4f})")
        
        # Interpretation
        if avg_auc > 0.80:
            print("\n[GOOD] Single-generator training generalizes well!")
            print("       FFT+Residual features capture cross-generator artifacts.")
        elif avg_auc > 0.65:
            print("\n[MODERATE] Partial generalization from single-generator training.")
            print("           Some generator-specific patterns may exist.")
        else:
            print("\n[POOR] Single-generator training does NOT generalize.")
            print("       Each generator has unique artifacts requiring diverse training.")
    
    # ==========================================================================
    # Save Results
    # ==========================================================================
    out_dir = Path("results/single_to_cross")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # arch always included so multi-backbone sweeps (docs/EXPERIMENT_PLAN.md
    # Step D1) don't overwrite each other's results.
    suffix = "_flow" if use_flow else ""
    out_name = f"results_{arch}{suffix}.json"

    # Convert per_generator results for JSON serialization
    json_results = []
    for r in all_results:
        jr = {
            "train_generator": r["train_generator"],
            "overall_auc": r["overall_auc"],
            "overall_accuracy": r["overall_accuracy"],
            "n_test_videos": r["n_test_videos"],
            "per_generator": {}
        }
        for gen, metrics in r["per_generator"].items():
            jr["per_generator"][gen] = {
                "auc": metrics["auc"],
                "accuracy": metrics["accuracy"],
                "n_videos": metrics["n_videos"]
            }
        json_results.append(jr)
    
    with open(out_dir / out_name, "w") as f:
        json.dump({
            "experiment": "single-to-cross-generator",
            "use_flow": use_flow,
            "arch": arch,
            "epochs": EPOCHS,
            "results": json_results,
            "average_auc": float(np.mean(valid_aucs)) if valid_aucs else None,
            "std_auc": float(np.std(valid_aucs)) if valid_aucs else None
        }, f, indent=2)

    print(f"\nResults saved to {out_dir}/{out_name}")
    
    # ==========================================================================
    # LaTeX Table
    # ==========================================================================
    print("\nLATEX TABLE (copy to paper):")
    print("-" * 55)
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\small")
    print(r"\begin{tabular}{lcc}")
    print(r"\toprule")
    print(r"\textbf{Train Generator} & \textbf{Cross-Gen AUC} & \textbf{Acc} \\")
    print(r"\midrule")
    for r in all_results:
        auc_str = f"{r['overall_auc']:.3f}" if r['overall_auc'] else "N/A"
        print(f"{r['train_generator']} & {auc_str} & {r['overall_accuracy']:.3f} \\\\")
    print(r"\midrule")
    if valid_aucs:
        print(f"Average & {np.mean(valid_aucs):.3f} & -- \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{Single-to-cross generalization: Train on one generator, test on all others.}")
    print(r"\label{tab:single-cross}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
