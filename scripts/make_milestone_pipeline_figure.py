#!/usr/bin/env python3
"""
Milestone / report figure: real vs AI contiguous RGB window + amplified diffs.

Shows exactly what the current detector consumes (not the old FFT/residual stack):
  - L=8 contiguous RGB frames (~1 s after fps-matched stride)
  - 7 amplified adjacent-frame differences: clip(α·(f[t+1]-f[t]) + 128, 0, 255)
    with α=10, matching preprocessing/extract_canonical_features.py and the
    temporal residual probe.

Usage:
  python -m scripts.make_milestone_pipeline_figure
  python -m scripts.make_milestone_pipeline_figure \\
      --real data/features_seq/frames/real/kinetics_mini/sample_0 \\
      --fake data/features_seq/frames/synthetic/genvideo/Latte/000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ALPHA = 10.0
OUT_DEFAULT = Path("cs230/milestone/figures/pipeline_real_vs_ai.pdf")


def load_frames(seq_dir: Path, n: int = 8) -> list[np.ndarray]:
    paths = sorted(seq_dir.glob("frame_*.jpg"))[:n]
    if len(paths) < n:
        raise SystemExit(f"{seq_dir}: need {n} frames, found {len(paths)}")
    return [np.asarray(Image.open(p).convert("RGB")) for p in paths]


def amplified_diffs(frames: list[np.ndarray], alpha: float = ALPHA) -> list[np.ndarray]:
    out = []
    for a, b in zip(frames, frames[1:]):
        d = np.clip(alpha * (b.astype(np.float32) - a.astype(np.float32)) + 128.0, 0, 255)
        out.append(d.astype(np.uint8))
    return out


def panel(ax, img: np.ndarray, title: str | None = None):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, pad=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=Path,
                    default=Path("data/features_seq/frames/real/kinetics_mini/sample_0"))
    ap.add_argument("--fake", type=Path,
                    default=Path("data/features_seq/frames/synthetic/genvideo/Latte/000"))
    ap.add_argument("--real-label", default="Real (Kinetics)")
    ap.add_argument("--fake-label", default="AI (Latte)")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    real = load_frames(args.real)
    fake = load_frames(args.fake)
    real_d = amplified_diffs(real)
    fake_d = amplified_diffs(fake)

    # 4 rows × 8 cols: real RGB, real diffs (+ spacer col conceptually via empty last),
    # fake RGB, fake diffs. Diffs only have 7 frames — leave last cell blank with label.
    fig, axes = plt.subplots(4, 8, figsize=(11.0, 5.2), constrained_layout=True)

    for c in range(8):
        panel(axes[0, c], real[c], title=f"$t{c}$" if c < 8 else None)
        if c < 7:
            panel(axes[1, c], real_d[c], title=rf"$\Delta{c}\!\!\to\!\!{c+1}$")
        else:
            axes[1, c].axis("off")
            axes[1, c].text(0.5, 0.5, "mean-pool\n→ 768-d", ha="center", va="center",
                            fontsize=8, transform=axes[1, c].transAxes, color="0.35")

        panel(axes[2, c], fake[c])
        if c < 7:
            panel(axes[3, c], fake_d[c])
        else:
            axes[3, c].axis("off")
            axes[3, c].text(0.5, 0.5, "mean-pool\n→ 768-d", ha="center", va="center",
                            fontsize=8, transform=axes[3, c].transAxes, color="0.35")

    axes[0, 0].set_ylabel(f"{args.real_label}\nRGB", fontsize=9, rotation=0, labelpad=48, va="center")
    axes[1, 0].set_ylabel(f"{args.real_label}\namplified diff\n"+r"($\alpha{=}10$)", fontsize=8,
                          rotation=0, labelpad=48, va="center")
    axes[2, 0].set_ylabel(f"{args.fake_label}\nRGB", fontsize=9, rotation=0, labelpad=48, va="center")
    axes[3, 0].set_ylabel(f"{args.fake_label}\namplified diff\n"+r"($\alpha{=}10$)", fontsize=8,
                          rotation=0, labelpad=48, va="center")

    fig.suptitle(
        "What the detector sees: contiguous 8-frame window and amplified adjacent-frame differences",
        fontsize=11, y=1.02,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=200)
    # PNG preview for quick eyeballing in the IDE / Gradescope-friendly backup
    png = args.out.with_suffix(".png")
    fig.savefig(png, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {args.out}")
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
