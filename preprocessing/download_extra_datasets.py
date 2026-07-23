# preprocessing/download_extra_datasets.py
"""
Download a small sample from two additional AI-generated video sources,
covering generators not already present in DeepAction v1:

- VidProM (huggingface.co/datasets/WenhaoWang/VidProM): ModelScope, Pika,
  Text2Video-Zero, VideoCrafter2, OpenSora
- GenVideo-100K (modelscope.cn/datasets/cccnju/GenVideo-100K): Latte, SVD,
  ZeroScope, SEINE, DynamicCrafter

Both sources only host their videos in large multi-GB tar/tar.gz archives —
there's no per-video download endpoint. Downloading a full archive just to
keep ~15 videos would be wasteful (some are 30GB+), so this streams each
archive over HTTP and extracts videos on the fly via `tarfile`'s streaming
mode, stopping as soon as enough valid videos are saved. The connection is
closed without reading the rest of the archive.

Usage:
    python -m preprocessing.download_extra_datasets --per-source 15
"""
import argparse
import shutil
import tarfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_url
from modelscope.hub.api import HubApi

from preprocessing.download_datasets import check_disk

SYNTH_VIDPROM_DIR = Path("data/synthetic/vidprom")
SYNTH_GENVIDEO_DIR = Path("data/synthetic/genvideo")

# display name -> VidProM's example-tar filename prefix
VIDPROM_SOURCES = {
    "ModelScope": "ms",
    "Pika": "pika",
    "Text2VideoZero": "t2vz",
    "VideoCrafter2": "vc2",
    "OpenSora": "opensora",
}

# display name -> GenVideo-100K's tar.gz filename
GENVIDEO_SOURCES = {
    "Latte": "Latte.tar.gz",
    "SVD": "SVD.tar.gz",
    "ZeroScope": "ZeroScope.tar.gz",
    "SEINE": "SEINE.tar.gz",
    "DynamicCrafter": "DynamicCrafter.tar.gz",
}

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".webm")


def _stream_extract_videos(url, dest_dir, count, overwrite=False, min_bytes=1024, timeout=60):
    """
    Stream a (possibly gzipped) tar archive over HTTP and extract up to
    `count` non-empty video files, without downloading the rest of the
    archive once enough have been saved.

    Returns the number of videos present in dest_dir after this call.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in dest_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    if len(existing) >= count and not overwrite:
        return len(existing)

    saved = 0 if overwrite else len(existing)
    resp = requests.get(url, stream=True, timeout=timeout)
    resp.raise_for_status()
    try:
        tf = tarfile.open(fileobj=resp.raw, mode="r|*")
        for member in tf:
            if saved >= count:
                break
            if not member.isfile() or member.size < min_bytes:
                continue
            suffix = Path(member.name).suffix.lower()
            if suffix not in VIDEO_EXTENSIONS:
                continue
            fileobj = tf.extractfile(member)
            if fileobj is None:
                continue
            data = fileobj.read()
            (dest_dir / f"{saved:03d}{suffix}").write_bytes(data)
            saved += 1
    finally:
        resp.close()
    return saved


def download_vidprom(per_source=15, overwrite=False):
    print("[vidprom] Downloading VidProM example videos (streamed, not full archives) …")
    for name, code in VIDPROM_SOURCES.items():
        dest = SYNTH_VIDPROM_DIR / name
        url = hf_hub_url(
            repo_id="WenhaoWang/VidProM",
            filename=f"example/{code}_videos_example.tar",
            repo_type="dataset",
        )
        try:
            saved = _stream_extract_videos(url, dest, per_source, overwrite=overwrite)
            print(f"  [vidprom] {name}: {saved}/{per_source} saved.")
        except Exception as e:
            print(f"  [vidprom] {name}: failed ({e})")
    print(f"[vidprom] Finished. Videos under {SYNTH_VIDPROM_DIR}")


def download_genvideo(per_source=15, overwrite=False):
    print("[genvideo] Downloading GenVideo-100K videos (streamed, not full archives) …")
    api = HubApi()
    for name, filename in GENVIDEO_SOURCES.items():
        dest = SYNTH_GENVIDEO_DIR / name
        url = api.get_dataset_file_url(
            file_name=filename, dataset_name="GenVideo-100K", namespace="cccnju", revision="master",
        )
        try:
            saved = _stream_extract_videos(url, dest, per_source, overwrite=overwrite)
            print(f"  [genvideo] {name}: {saved}/{per_source} saved.")
        except Exception as e:
            print(f"  [genvideo] {name}: failed ({e})")
    print(f"[genvideo] Finished. Videos under {SYNTH_GENVIDEO_DIR}")


def parse_args():
    p = argparse.ArgumentParser(description="Download extra AI-generated video sources (VidProM + GenVideo-100K).")
    p.add_argument("--per-source", type=int, default=15, help="Videos per generator")
    p.add_argument("--min-free-gb", type=float, default=10.0, help="Required free space to proceed")
    p.add_argument("--overwrite", action="store_true", help="Re-download even if files exist")
    p.add_argument("--skip-vidprom", action="store_true", help="Skip the VidProM sources")
    p.add_argument("--skip-genvideo", action="store_true", help="Skip the GenVideo-100K sources")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("=== Extra dataset download (VidProM + GenVideo-100K) ===")
    check_disk(args.min_free_gb)
    if not args.skip_vidprom:
        download_vidprom(per_source=args.per_source, overwrite=args.overwrite)
    if not args.skip_genvideo:
        download_genvideo(per_source=args.per_source, overwrite=args.overwrite)
    print("Extra dataset download complete — ready for preprocessing.")
