#!/usr/bin/env python3
"""
Download the frontier-generator EVALUATION set.

Purpose: every one of our 16 training generators is open-source and mostly older. We have zero
measurements on the models that produce what a real user would upload. This script assembles a
never-trained-on eval slice covering Sora, Sora 2, Kling, Veo 2/3/3.1, Wan, Hunyuan, Mochi,
Luma Ray2, Seedance, Moonvalley Marey and Runway Gen-3 Alpha.

**EVAL ONLY. Nothing here may enter training.** Two independent reasons:
  1. These sets ship no real videos of their own (Rapidata) or a badly encoding-mismatched real
     class (Video_Reality_Test), so they cannot form a balanced training pair.
  2. Their whole value is being unseen. Training on them destroys the only measurement we have of
     frontier-generator generalization.

**The provenance confound, and the control for it.** Rapidata is AI-only, so scoring it against our
Kinetics/Pexels real class means real and fake differ in source corpus as well as in being
generated -- a high AUC could reflect provenance rather than generation artifacts. The control is
that Rapidata ships `pika` and `pika2.2`, and Pika is one of our 16 training generators. Scoring
our Pika and Rapidata's Pika with the same model bounds the provenance shift directly. If
Rapidata-Pika collapses relative to our Pika, every frontier number from this set is
uninterpretable and must not be reported. Run that anchor before reading anything else.

Sources and why these specific ones:
  - Rapidata moonvalley-marey (Apache-2.0, 1413 mp4, 13 generators) and veo3.1 (Apache-2.0, 79
    mp4). Native h264, ffprobe-verified, ungated. Highest lineage novelty per GB available.
  - Video_Reality_Test (MIT, ungated) -- ONLY the three Sora2 folders. Rapidata's own `sora-2` and
    `sora-2-pro` repos ship parquet-of-URLs pointing at .gif; palettised GIF is 256-colour and
    destroys precisely the compression/frequency artifacts a detector reads, so they are unusable.
    `34data/gen-videos-sora2` has mp4s but no declared license and no README, which is not a
    defensible basis for a portfolio-facing number.
    NOTE this slice carries a measured encoding confound (real ASMR clips are far lower bitrate
    than the frontier fakes) and is narrow-domain ASMR/culinary footage. We take only the *fake*
    Sora2 folders and pair them against our own real class, which sidesteps the within-set
    real/fake bitrate split -- but the domain narrowness still applies to the Sora 2 numbers.
    `Sora2-it2v` vs `Sora2-it2v-wo-watermark` is a free control for watermark-keying.

Usage:
    python -m preprocessing.download_frontier_eval            # download + organize
    python -m preprocessing.download_frontier_eval --plan     # show what would be fetched
"""

import argparse
import re
import shutil
import time
from collections import Counter
from pathlib import Path

from huggingface_hub import snapshot_download

RAW = Path("data/eval_frontier/raw")
OUT = Path("data/eval_frontier/videos")

SOURCES = [
    ("Rapidata/text-2-video-human-preferences-moonvalley-marey", ["Videos/*.mp4"], "rapidata_marey"),
    ("Rapidata/text-2-video-human-preferences-veo3.1", ["videos/*.mp4"], "rapidata_veo31"),
    ("kolerk/Video_Reality_Test",
     ["Sora2-t2v/**", "Sora2-it2v/**", "Sora2-it2v-wo-watermark/**"], "vrt_sora2"),
]

# Video_Reality_Test is folder-per-generator; Rapidata encodes the generator in the filename.
VRT_FOLDERS = {"Sora2-t2v": "Sora2-t2v",
               "Sora2-it2v": "Sora2-it2v",
               "Sora2-it2v-wo-watermark": "Sora2-it2v-nowatermark"}


def parse_rapidata_generator(basename):
    """Rapidata uses two filename conventions:
         <gen>_NNNN_<hash>.mp4              e.g. sora_0000_357741999.mp4
         <gen>-<D>-<M>-<YY>_<n>_<k>.mp4     e.g. mochi-1-24-7-25_13_0.mp4
    Both end in _<int>_<int>.mp4; the second also carries a trailing date to strip.
    """
    name = re.sub(r"_\d+_\d+\.mp4$", "", basename)
    name = re.sub(r"-\d{1,2}-\d{1,2}-\d{2,4}$", "", name)
    return name


def organize():
    """Copy every downloaded mp4 into videos/<generator>/, deduping by basename.

    Dedupe matters: the Rapidata arena repos overlap heavily (each is a pairwise comparison
    containing the named model AND its opponents), so the same clip appears under several repos.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    seen, counts, dupes = set(), Counter(), 0

    for mp4 in sorted(RAW.rglob("*.mp4")):
        rel = mp4.relative_to(RAW)
        src = rel.parts[0]
        if src == "vrt_sora2":
            folder = next((v for k, v in VRT_FOLDERS.items() if k in rel.parts), None)
            if folder is None:
                continue
            gen = folder
        else:
            gen = parse_rapidata_generator(mp4.name)

        # Dedupe key is SOURCE-DEPENDENT, and getting this wrong silently destroys data.
        #
        # Rapidata: the arena repos genuinely overlap (each repo holds the named model AND its
        # opponents), so the same clip really does appear under several repos with one basename.
        # Dedupe globally by basename.
        #
        # Video_Reality_Test: files are named video0.mp4, video1.mp4 ... *within each folder*, so
        # `Sora2-it2v/video0.mp4` and `Sora2-it2v-wo-watermark/video0.mp4` are DIFFERENT videos
        # that share a basename. A global basename dedupe silently discarded ~194 of them and wiped
        # out the watermark-control pair, which is one of the main reasons to take this set.
        # Key on generator+basename instead.
        key = mp4.name if src != "vrt_sora2" else f"{gen}/{mp4.name}"
        if key in seen:
            dupes += 1
            continue
        seen.add(key)

        dst_dir = OUT / gen
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / mp4.name
        if not dst.exists():
            shutil.copy2(mp4, dst)
        counts[gen] += 1

    print(f"\norganized {sum(counts.values())} clips into {OUT} ({dupes} duplicate basenames skipped)")
    for g, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {g:28s}{n}")
    return counts


def main():
    ap = argparse.ArgumentParser(description="Download the frontier-generator eval set")
    ap.add_argument("--plan", action="store_true", help="list sources and exit")
    ap.add_argument("--organize-only", action="store_true", help="skip download, just re-organize")
    ap.add_argument("--workers", type=int, default=2, help="parallel downloads (low avoids HF 429s)")
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--backoff", type=int, default=60, help="seconds, multiplied by attempt number")
    args = ap.parse_args()

    if args.plan:
        for repo, pats, tag in SOURCES:
            print(f"{tag:18s} {repo}  patterns={pats}")
        return

    if not args.organize_only:
        for repo, pats, tag in SOURCES:
            dest = RAW / tag
            print(f"\n=== {repo} -> {dest}")
            # Anonymous HF access rate-limits aggressively (429) on repos this size. Keep the
            # worker count low and retry with backoff rather than failing the whole run --
            # snapshot_download resumes from what is already on disk, so a retry only fetches the
            # files still missing and costs nothing for the ones already fetched.
            for attempt in range(args.retries):
                try:
                    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest),
                                      allow_patterns=pats, max_workers=args.workers)
                    break
                except Exception as e:
                    wait = args.backoff * (attempt + 1)
                    print(f"  attempt {attempt + 1}/{args.retries} failed ({type(e).__name__}); "
                          f"retrying in {wait}s")
                    if attempt == args.retries - 1:
                        print(f"  GIVING UP on {repo}; partial data kept, re-run to resume")
                    else:
                        time.sleep(wait)

    organize()
    print("\nEVAL ONLY -- do not add these to data/synthetic or any training split.")


if __name__ == "__main__":
    main()
