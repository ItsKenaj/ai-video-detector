#!/usr/bin/env python3
"""
Per-generator frontier AUC: SWAG B2 vs CLIP B2 (QuickGELU).

Dots = mean AUC over 5 seeds; whiskers = min–max across those seeds.
Generators are sorted by SWAG mean AUC with the hardest at the bottom.

Usage:
  python -m scripts.make_frontier_figure
  python -m scripts.make_frontier_figure --out cs230/final/figures/frontier_per_generator.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SWAG_JSON = Path("results/temporal_head/bakeoff_stage1_tpr.json")
CLIP_JSON = Path("results/temporal_head/bakeoff_m3_clip_quickgelu.json")
OUT_DEFAULT = Path("cs230/final/figures/frontier_per_generator.pdf")

# Display names for crowded single-column y-ticks (keys stay as in the JSON).
LABELS = {
    "Sora2-it2v-nowatermark": "Sora 2 (i2v, no WM)",
    "Sora2-it2v": "Sora 2 (i2v)",
    "Sora2-t2v": "Sora 2 (t2v)",
    "seedance-1-pro": "Seedance 1 Pro",
    "kling-v2.1-master": "Kling v2.1",
    "wan2.1": "Wan 2.1",
    "mochi-1": "Mochi 1",
    "veo31": "Veo 3.1",
    "veo3": "Veo 3",
    "veo2": "Veo 2",
    "pika2.2": "Pika 2.2",
    "pika": "Pika",
    "ray2": "Ray2",
    "marey": "Marey",
    "hunyuan": "Hunyuan",
    "sora": "Sora",
    "alpha": "Alpha",
}


def per_seed_auc(path: Path, head: str = "b2") -> dict[str, np.ndarray]:
    """generator → array of per-seed AUCs."""
    data = json.loads(path.read_text())["heads"][head]["per_seed"]
    gens = sorted(data[0]["auc"])
    return {g: np.array([s["auc"][g] for s in data], dtype=float) for g in gens}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swag", type=Path, default=SWAG_JSON)
    ap.add_argument("--clip", type=Path, default=CLIP_JSON)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    swag = per_seed_auc(args.swag)
    clip = per_seed_auc(args.clip)
    if set(swag) != set(clip):
        raise SystemExit(
            f"generator mismatch: swag-only={set(swag)-set(clip)} "
            f"clip-only={set(clip)-set(swag)}"
        )

    # Hardest (lowest SWAG mean) at the bottom → ascending means, plotted bottom→top.
    gens = sorted(swag, key=lambda g: float(swag[g].mean()))
    y = np.arange(len(gens))

    sw_mean = np.array([swag[g].mean() for g in gens])
    sw_lo = np.array([swag[g].min() for g in gens])
    sw_hi = np.array([swag[g].max() for g in gens])
    cl_mean = np.array([clip[g].mean() for g in gens])
    cl_lo = np.array([clip[g].min() for g in gens])
    cl_hi = np.array([clip[g].max() for g in gens])

    # NeurIPS single-column width ≈ 3.25 in; tall enough for 17 readable ticks.
    fig, ax = plt.subplots(figsize=(3.25, 5.4))

    # Slight vertical offset so the two series don't sit on top of each other.
    dy = 0.14
    sw_color = "#2F4A6A"   # slate blue
    cl_color = "#C45C26"   # burnt orange (colorblind-friendly vs slate)

    ax.errorbar(
        sw_mean, y - dy,
        xerr=[sw_mean - sw_lo, sw_hi - sw_mean],
        fmt="o", ms=4.5, color=sw_color, ecolor=sw_color, elinewidth=0.9,
        capsize=2.0, label="SWAG ViT-B/16", zorder=3,
    )
    ax.errorbar(
        cl_mean, y + dy,
        xerr=[cl_mean - cl_lo, cl_hi - cl_mean],
        fmt="s", ms=4.0, color=cl_color, ecolor=cl_color, elinewidth=0.9,
        capsize=2.0, label="CLIP ViT-L/14", zorder=3,
    )

    ax.set_yticks(y)
    ax.set_yticklabels([LABELS.get(g, g) for g in gens], fontsize=7.5)
    ax.set_xlabel("Frontier AUC (5 seeds)", fontsize=8.5)
    ax.set_xlim(0.84, 1.005)
    ax.set_ylim(-0.6, len(gens) - 0.4)
    ax.grid(axis="x", color="0.88", lw=0.6, zorder=0)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.legend(loc="lower right", fontsize=7, frameon=True, fancybox=False,
              edgecolor="0.7", framealpha=0.95)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout(pad=0.3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=300)
    png = args.out.with_suffix(".png")
    fig.savefig(png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote {args.out}")
    print(f"wrote {png}")
    print(f"n_generators={len(gens)}  hardest={gens[0]}  easiest={gens[-1]}")


if __name__ == "__main__":
    main()
