import os
import json

FRAME_ROOT = "data/features/frames"

manifest = []

# -----------------------------------------------------------
# Helper: does this directory contain at least 1 JPG frame?
# -----------------------------------------------------------
def contains_frames(path):
    try:
        for f in os.listdir(path):
            if f.endswith(".jpg"):
                return True
    except:
        return False
    return False


# -----------------------------------------------------------
# Helper: recursively find all "video" directories (folders containing .jpg)
# -----------------------------------------------------------
def find_video_dirs(root):
    video_dirs = []
    for dirpath, dirnames, filenames in os.walk(root):
        # If directory contains jpg frames → it's a video folder
        if any(f.endswith(".jpg") for f in filenames):
            video_dirs.append(dirpath)
    return video_dirs


# -----------------------------------------------------------
# REAL VIDEOS
# -----------------------------------------------------------
real_root = os.path.join(FRAME_ROOT, "real")
synthetic_root = os.path.join(FRAME_ROOT, "synthetic")

# (source, generator) pairs that are actually real footage, not AI-generated,
# despite living under a synthetic-source's directory tree. Pexels is
# DeepAction v1's matched-real baseline, not a generator — see docs/PIPELINE.md.
REAL_EXCEPTIONS = {("deepaction_v1", "Pexels")}

real_subsets = [
    os.path.join(real_root, "kinetics_full"),
    os.path.join(real_root, "kinetics_mini"),
] + [os.path.join(synthetic_root, source, gen) for source, gen in REAL_EXCEPTIONS]

for subset in real_subsets:
    if not os.path.isdir(subset):
        continue
    video_dirs = find_video_dirs(subset)
    for vd in video_dirs:
        manifest.append({
            "video_id": vd,
            "label": 0,
            "generator": "real",
            "num_frames": len([f for f in os.listdir(vd) if f.endswith(".jpg")]),
        })


# -----------------------------------------------------------
# SYNTHETIC VIDEOS
# -----------------------------------------------------------
# Walk every source under data/features/frames/synthetic/ (deepaction_v1,
# vidprom, genvideo, or any future addition) and treat each of its
# subdirectories as a generator name, so adding a new source is just a
# matter of dropping videos under a new data/synthetic/<source>/<generator>/
# folder — no edit needed here.
if os.path.isdir(synthetic_root):
    for source in sorted(os.listdir(synthetic_root)):
        source_path = os.path.join(synthetic_root, source)
        if not os.path.isdir(source_path):
            continue

        for gen in sorted(os.listdir(source_path)):
            if (source, gen) in REAL_EXCEPTIONS:
                continue  # handled as real, above

            gen_path = os.path.join(source_path, gen)
            if not os.path.isdir(gen_path):
                continue

            video_dirs = find_video_dirs(gen_path)
            for vd in video_dirs:
                manifest.append({
                    "video_id": vd,
                    "label": 1,
                    "generator": gen,
                    "source": source,
                    "num_frames": len([f for f in os.listdir(vd) if f.endswith(".jpg")]),
                })


# -----------------------------------------------------------
# Remove duplicates once
# -----------------------------------------------------------
unique = {}
for entry in manifest:
    unique[entry["video_id"]] = entry

final_manifest = list(unique.values())

print("Real videos:", len([m for m in final_manifest if m["label"] == 0]))
print("Synthetic videos:", len([m for m in final_manifest if m["label"] == 1]))
print("TOTAL videos:", len(final_manifest))

os.makedirs("splits", exist_ok=True)
with open("splits/video_manifest.json", "w") as f:
    json.dump(final_manifest, f, indent=2)

print("Wrote splits/video_manifest.json")
