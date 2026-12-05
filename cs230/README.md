# CS 230 (Fall 2026) deliverables

**Order Doesn't Help, the Encoder Does: Frozen-Feature Detection of AI-Generated Video from Unseen Generators**
Kenaj Washington · kkenajj@stanford.edu

- Final report: [`final/main.pdf`](final/main.pdf) (LaTeX source alongside)
- Milestone: [`milestone/`](milestone/) · Proposal: [`proposal/proposal.pdf`](proposal/proposal.pdf)

## What was done in CS 230

This repo started as my CS 229 project (Fall 2025). Work done before the quarter (the leave-one-generator-out audit, the frozen SWAG encoder, the 17-generator frontier evaluation set, and input canonicalization) is the baseline the report builds on. CS 230 added:

| Experiment | Script | Results |
|---|---|---|
| Temporal-head bake-off (B1–B3, M1a–c, M2/M2c) and frame-shuffle control | `training/temporal_head.py` | `results/temporal_head/bakeoff_stage{1,2,3,4}*.json` |
| TPR at 5% FPR, paired seed tests | `training/temporal_head.py`, `training/paired_head_tests.py` | `bakeoff_stage1_tpr.json`, `paired_tests.json` |
| B0: CS 229 ResNet-18 retrained, leave-one-generator-out | `training/cross_generator_experiment.py` | `results/cross_generator/results_resnet18.json` |
| L=16 window ablation | `preprocessing/extract_sequences.py --seq-len 16`, `training/temporal_head.py` | `bakeoff_l16.json` |
| Encoder swap: ImageNet ViT-L/16, CLIP ViT-L/14 | `training/extract_m3_features.py`, `training/temporal_head.py` | `bakeoff_m3_vit_l_16_in1k.json`, `bakeoff_m3_clip_quickgelu.json` |
| Patch-velocity probe (cheap test of the V-PVP claim) | `training/patch_velocity_probe.py` | `results/patch_probe/probe_results.json` |
| GenVidBench proxy (not the official split) | `training/genvidbench_eval.py` | `results/genvidbench/secondary_local_overlap.json` |
| Pexels false-positive check (content-shortcut test) | `training/pexels_fpr_check.py` | `pexels_fpr_check.json` |
| Per-generator figure | `scripts/make_frontier_figure.py` | `final/figures/frontier_per_generator.pdf` |

Result files without a directory are in `results/temporal_head/`. Every number in the report traces to one of these files.

`bakeoff_m3_clip_vit_l_14.json` is the first CLIP run, which loaded the OpenAI weights with the wrong activation (GELU instead of QuickGELU). The report uses the corrected `bakeoff_m3_clip_quickgelu.json`.

## Main results

Frontier AUC over 17 unseen commercial generators, mean over 5 seeds:

| Model | Encoder | Mean / worst generator |
|---|---|---|
| B2: averaged RGB + frame differences → logistic regression | SWAG ViT-B/16 | 0.955 / 0.861 |
| M1a: averaged features → MLP (best SWAG head) | SWAG ViT-B/16 | 0.965 / 0.878 |
| M1c: transformer with positions (shuffle gap ≈ 0) | SWAG ViT-B/16 | 0.925 / 0.754 |
| B2 | CLIP ViT-L/14 | 0.984 / 0.963 |

Both encoders flag about half of held-out Pexels stock footage as AI at a nominal 5% false-positive rate; see the report's limitations.

## Reproducing

Python 3.9: `pip install -r requirements.txt`.

Videos and feature caches are not in the repo because of their size and source licenses. Download scripts are in `preprocessing/download_*.py`. The bake-off runs from cached per-frame features:

```
python -m preprocessing.extract_sequences                  # 8-frame windows from the training pool
python -m training.temporal_residual_probe --arm seq_rgb   # SWAG RGB cache
python -m training.temporal_residual_probe --arm seq_diff  # SWAG frame-difference cache
python -m training.temporal_head --heads b1 b2 --gate      # must reproduce 0.9549 / 0.8614
python -m training.temporal_head --heads b3_d3 b3_restrav m1a m1b m1c m2 m2c
```

Each script's docstring lists its inputs, outputs and options.

## Rest of the repo

- `web/` and `inference/`: a FastAPI demo service, not part of the course experiments.
- `HANDOFF.md`: running lab notes from the pre-quarter and CS 230 work.
- The top-level `README.md` describes the original CS 229 project. Its headline claims were revised: the 97.9% AUC was measured in-distribution, and the frequency features did not generalize to unseen generators.
