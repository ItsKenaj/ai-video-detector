#!/usr/bin/env python3
"""
=============================================================================
Model Artifact Export
=============================================================================

Bundle the shipped checkpoint, its normalization stats, and a manifest
describing how to use them into a single self-contained directory under
artifacts/. This is what a serving process (web/backend) loads — it should
never need to know about results/checkpoints/ or splits/ directly, since
those are training-pipeline working directories, not a stable serving
contract.

Usage:
    python -m inference.export_artifact
=============================================================================
"""

import json
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Phase 2 decision (see HANDOFF.md / docs/PIPELINE.md): ship the 5-channel
# model (RGB+FFT+Residual, no optical flow). Metrics below are the real
# logged test-set numbers at 75 videos/generator (docs/PIPELINE.md line 389),
# not estimates.
ARTIFACT_NAME = "resnet18_v1"
SOURCE_CHECKPOINT = REPO_ROOT / "results" / "checkpoints" / "resnet18.pt"
SOURCE_NORM_STATS = REPO_ROOT / "splits" / "normalization_stats.json"

MANIFEST = {
    "artifact_name": ARTIFACT_NAME,
    "architecture": "resnet18",
    "in_channels": 5,
    "channels": ["r", "g", "b", "fft", "residual"],
    "use_flow": False,
    "rgb_only": False,
    "input_size": [224, 224],
    "checkpoint_file": "model.pt",
    "normalization_stats_file": "normalization_stats.json",
    "trained_on": {
        "num_videos": 2393,
        "num_real": 1193,
        "num_synthetic": 1200,
        "num_generators": 16,
        "videos_per_generator": 75,
    },
    "test_metrics": {
        "auc": 0.9551,
        "accuracy": 0.9030,
    },
    "known_limitations": (
        "Generalization to generators not represented in training is "
        "unvalidated; treat predictions as indicative, not certain, "
        "especially for video sources unlike the 16 generators trained on."
    ),
}


def export():
    if not SOURCE_CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {SOURCE_CHECKPOINT}")
    if not SOURCE_NORM_STATS.exists():
        raise FileNotFoundError(f"Normalization stats not found: {SOURCE_NORM_STATS}")

    artifact_dir = REPO_ROOT / "artifacts" / ARTIFACT_NAME
    artifact_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(SOURCE_CHECKPOINT, artifact_dir / "model.pt")
    shutil.copy2(SOURCE_NORM_STATS, artifact_dir / "normalization_stats.json")

    manifest = dict(MANIFEST)
    try:
        manifest["source_git_commit"] = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except subprocess.CalledProcessError:
        manifest["source_git_commit"] = None

    with open(artifact_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Exported artifact to {artifact_dir}")


if __name__ == "__main__":
    export()
