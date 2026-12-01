#!/usr/bin/env python3
"""
Download GenVidBench labels (+ optional video subset) for the CS 230 secondary eval.

GenVidBench-143k is the published split other detectors report on. Full video
hosting is awkward (Baidu for 143k; HuggingFace holds the newer ~6.78M dump at
https://huggingface.co/datasets/jian-0/GenVidBench). This script:

  1. Always pulls Pair1/Pair2 label files from the HF repo into
     data/eval_genvidbench/labels/.
  2. Optionally pulls a capped set of .mp4s if --videos is set (large!).
  3. Never mixes these clips into the training pool.

Usage:
    python -m preprocessing.download_genvidbench
    python -m preprocessing.download_genvidbench --videos --max-per-split 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT = Path("data/eval_genvidbench")
HF_REPO = "jian-0/GenVidBench"
LABEL_FILES = (
    "GenVidBench/Pair1_labels.txt",
    "GenVidBench/Pair2_labels.txt",
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", action="store_true",
                    help="also download video archives (very large; prefer labels-only)")
    ap.add_argument("--max-gb", type=float, default=30.0,
                    help="soft cap when --videos is set (informational; HF may still pull more)")
    args = ap.parse_args()

    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError as e:
        raise SystemExit("pip install huggingface_hub") from e

    OUT.mkdir(parents=True, exist_ok=True)
    lab_dir = OUT / "labels"
    lab_dir.mkdir(exist_ok=True)

    meta = {"repo": HF_REPO, "label_files": [], "note": (
        "Full GenVidBench-143k videos historically lived on Baidu "
        "(pan.baidu.com, code 6Bb4). HF hosts the expanded release. "
        "Secondary eval scores locked SWAG B2/M1a; never trains on this set."
    )}

    for rel in LABEL_FILES:
        print(f"fetch {rel}")
        path = hf_hub_download(repo_id=HF_REPO, filename=rel, repo_type="dataset",
                               local_dir=str(OUT / "hf"))
        dest = lab_dir / Path(rel).name
        dest.write_bytes(Path(path).read_bytes())
        meta["label_files"].append(str(dest))
        print(f"  -> {dest}")

    if args.videos:
        print(f"--videos set (soft cap ~{args.max_gb} GB). Listing repo files...")
        files = [f for f in list_repo_files(HF_REPO, repo_type="dataset")
                 if f.endswith((".mp4", ".tar", ".zip")) and "GenVidBench" in f]
        meta["video_candidates"] = files[:50]
        print(f"  found {len(files)} video/archive paths; "
              f"download manually from HF if needed (too large to auto-pull safely).")
        print("  Prefer: score generators already in data/synthetic that overlap "
              "GenVidBench (VidProM / GenVideo) via training/genvidbench_eval.py "
              "--local-overlap")

    (OUT / "download_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {OUT / 'download_meta.json'}")


if __name__ == "__main__":
    main()
