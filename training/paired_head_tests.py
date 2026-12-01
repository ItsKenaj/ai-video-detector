#!/usr/bin/env python3
"""Paired seed tests across temporal-head bake-off JSON files.

Reads existing results/temporal_head/bakeoff_*.json and reports mean Δ AUC
and Wilcoxon signed-rank for planned contrasts (M1a vs B2, M2 vs M1a).

Caveat (print + store): the five seeds share one real test set per split, so
5/5 wins are not five independent draws of the negative class.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.temporal_head import paired_seed_test

OUT = Path("results/temporal_head/paired_tests.json")


def load_head(path: Path, name: str):
    data = json.loads(path.read_text())
    if name not in data["heads"]:
        raise SystemExit(f"{path} has no head {name!r}; have {list(data['heads'])}")
    return data["heads"][name]["per_seed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2", type=Path, default=Path("results/temporal_head/bakeoff_stage1.json"))
    ap.add_argument("--m1", type=Path, default=Path("results/temporal_head/bakeoff_stage3_m1_5seed.json"))
    ap.add_argument("--m2", type=Path, default=Path("results/temporal_head/bakeoff_stage4_m2_5seed.json"))
    args = ap.parse_args()

    paired = [
        paired_seed_test(load_head(args.m1, "m1a"), load_head(args.b2, "b2"), "m1a", "b2"),
        paired_seed_test(load_head(args.m2, "m2"), load_head(args.m1, "m1a"), "m2", "m1a"),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"paired_tests": paired}, indent=2))
    print(f"wrote {OUT}")
    for p in paired:
        print(f"  {p['a']}−{p['b']}: mean_Δ={p['mean_diff']:+.4f}  "
              f"wins={p['n_a_wins']}/{len(p['seeds'])}  "
              f"wilcoxon_p={p['wilcoxon_p']}")
        print(f"    caveat: {p['caveat']}")


if __name__ == "__main__":
    main()
