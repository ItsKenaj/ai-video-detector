import json
import random
import os
from collections import defaultdict

MANIFEST = "splits/video_manifest.json"
OUT_DIR = "splits"

os.makedirs(OUT_DIR, exist_ok=True)

with open(MANIFEST, "r") as f:
    data = json.load(f)

# Remove duplicates by video_id
unique = {}
for item in data:
    unique[item["video_id"]] = item

data = list(unique.values())
print("Unique videos:", len(data))

random.seed(42)


def stratified_split(items, train_ratio=0.70, val_ratio=0.15):
    """Split items into train/val/test with given ratios."""
    n = len(items)
    train_end = int(train_ratio * n)
    val_end = int((train_ratio + val_ratio) * n)
    return items[:train_end], items[train_end:val_end], items[val_end:]


# -----------------------------------------------------------
# Stratified split: balance real/synthetic AND, within synthetic,
# balance by generator. Splitting each generator's videos separately
# (rather than the whole synthetic pool at once) guarantees every
# generator is proportionally represented in train/val/test, instead of
# leaving it to chance which generators land where.
# -----------------------------------------------------------
real_videos = [v for v in data if v["label"] == 0]
random.shuffle(real_videos)
real_train, real_val, real_test = stratified_split(real_videos)

train = list(real_train)
val = list(real_val)
test = list(real_test)

by_generator = defaultdict(list)
for v in data:
    if v["label"] == 1:
        by_generator[v["generator"]].append(v)

for gen, videos in sorted(by_generator.items()):
    random.shuffle(videos)
    gen_train, gen_val, gen_test = stratified_split(videos)
    train += gen_train
    val += gen_val
    test += gen_test

random.shuffle(train)
random.shuffle(val)
random.shuffle(test)


def write_file(name, items):
    with open(os.path.join(OUT_DIR, name), "w") as f:
        for x in items:
            f.write(x["video_id"] + "\n")


write_file("train_videos.txt", train)
write_file("val_videos.txt", val)
write_file("test_videos.txt", test)


# Print split statistics
def count_labels(items):
    real = sum(1 for x in items if x["label"] == 0)
    syn = sum(1 for x in items if x["label"] == 1)
    return real, syn


def count_by_generator(items):
    counts = defaultdict(int)
    for x in items:
        if x["label"] == 1:
            counts[x["generator"]] += 1
    return dict(sorted(counts.items()))


print(f"\nTrain: {len(train)} videos (real: {count_labels(train)[0]}, synthetic: {count_labels(train)[1]})")
print(f"  by generator: {count_by_generator(train)}")
print(f"Val:   {len(val)} videos (real: {count_labels(val)[0]}, synthetic: {count_labels(val)[1]})")
print(f"  by generator: {count_by_generator(val)}")
print(f"Test:  {len(test)} videos (real: {count_labels(test)[0]}, synthetic: {count_labels(test)[1]})")
print(f"  by generator: {count_by_generator(test)}")
