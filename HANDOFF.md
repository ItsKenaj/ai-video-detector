# Session handoff — 2026-07-26

Written at a clean breakpoint (phase 2 decision made, phase 3 not started) so a fresh
session can pick up with full context and no chat-history dependency. Everything load-
bearing is in git commits and `docs/`, not this file — this is a map to that, plus
operational gotchas that aren't written down anywhere else.

## Where things stand

- **Phase 1 (diagnose) and phase 2 (fix/decide) are done.** Phase 3 (web service) has
  **not started** — CLAUDE.md requires the user's explicit go-ahead before starting it,
  and that hasn't been given yet. Don't start building the web service without asking.
- **Model decision**: ship `results/checkpoints/resnet18.pt` (5-channel: RGB+FFT+Residual,
  no optical flow). Test video-level AUC 0.955, Acc 0.903, on a 2393-video dataset
  (1193 real / 1200 synthetic, 16 generators, 75 videos/generator).
- **Flow branch**: kept in the codebase (`resnet18_flow.pt`, `--use-flow` flags
  throughout `training/`), not shipped. It consistently costs ~4-5 AUC/accuracy points
  even after every pipeline bug found was fixed. The user wants to keep pursuing an
  architecture that makes flow a genuine net positive — this is an explicit, ongoing
  goal, not something to drop. Two concrete next approaches are recorded in
  `docs/PROVENANCE.md` under "Architecturally relevant — active future-work track":
  AIGVDet-style late fusion (independent flow branch, decision-level fusion) and
  flow-residual representations (deviation from expected motion, not raw displacement).

## Read these first, in order

1. `CLAUDE.md` — project instructions, phase structure, how the user wants to work.
2. `docs/PIPELINE.md` — every bug found and fixed in the pipeline, in order, each with
   the code-level "why." Ends with the phase 2 decision and the full results
   progression table (below).
3. `docs/PROVENANCE.md` — external sources (datasets, papers) with citations and what
   was taken from each. This is where the flow-architecture future-work track lives.

## Results progression (the headline numbers)

| Stage | 5ch AUC/Acc | 7ch (+flow) AUC/Acc | Gap (AUC / Acc) |
|-------|-------------|----------------------|------------------|
| Original README (pre-fix), 205 videos | 0.979 / 0.903 | 0.950 / 0.774 | -2.9 / -12.9 |
| Post-fix, 205 videos, 6 generators | 0.938 / 0.750 | 0.929 / 0.806 | -0.9 / +5.6 |
| Expanded to 480 videos, 16 generators, last-epoch ckpt | 0.828 / 0.726 | 0.738 / 0.531 | -9.0 / -19.5 |
| + best-checkpoint selection | 0.804 / 0.667 | 0.740 / 0.617 | -6.4 / -5.0 |
| + fps-normalized flow | 0.829 / 0.655 | 0.791 / 0.691 | -3.8 / +3.7 |
| **Scaled to 2393 videos, 75/generator (current)** | **0.955 / 0.903** | **0.915 / 0.852** | **-4.0 / -5.1** |

The 480-video numbers bounced around a lot because of two real bugs (no best-checkpoint
selection; flow confounded with each source's native fps) plus a too-small test set
(3 videos/generator) that made some of the apparent swings noise. The 75/generator
result is the trustworthy one — 12 test videos/generator, every known bug fixed.

## Repo / environment state

- **Git**: 19 commits ahead of `origin/main`, nothing pushed. All local commits —
  **never add a `Co-Authored-By: Claude` line**, the user explicitly rejected that
  early on (see `~/.claude/projects/.../memory/feedback_no_coauthor.md`).
- **Python environment**: use the `cs229` conda env, **not** a venv.
  `source /Users/kkenajj/miniconda3/etc/profile.d/conda.sh && conda activate cs229`.
  A venv on system Python 3.13 was tried first and hit dead ends (numpy/torch/pyarrow
  version conflicts with `datasets==2.14.6`, which needs `pyarrow<15` — already fixed
  in `requirements.txt`, but Python 3.13 more broadly doesn't have working wheels for
  the old `pyarrow`/`datasets` combo this pinned stack needs). `cs229` has everything
  installed and verified working, including MPS (Apple Silicon GPU) support.
- **MPS device**: `train_baseline.py`/`evaluate_videos.py`/etc. use
  `cuda > mps > cpu` fallback (added this session — originally only checked CUDA).
- **Long-running background jobs get killed externally**, no error, no pattern tied to
  our code (confirmed by running the same command in the foreground successfully after
  a background kill). Workaround that's worked reliably: run training/preprocessing
  commands directly (not backgrounded); the Bash tool auto-backgrounds them after its
  own ~590s timeout, and that auto-backgrounded process reliably runs to completion.
  If a job dies with an empty output file and no `ps aux` entry, just restart the same
  command — don't spend time root-causing it further, it's an environment quirk.
- **`preprocessing/run_preprocessing.py` now resumes** (skips videos with existing
  extracted frames) — added after repeated kills wasted hours of reprocessing.
  Restarting it after an interruption is now cheap.
- **Disk**: was a real problem (`data/features` hit 122GB from a resize-order bug,
  now fixed — resize happens before saving, not after loading). Currently ~100GB+ free
  after the fix; watch it if the dataset grows much further.
- **`splits/` is untracked** (not in `.gitignore` either, just never added) — contains
  `video_manifest.json`, `train/val/test_videos.txt`, `normalization_stats.json`, all
  regenerable from the scripts in `scripts/`/`preprocessing/`. Don't worry about losing
  it; re-running `scripts/build_video_manifest.py` → `scripts/create_splits.py` →
  `preprocessing/compute_normalization_stats.py` rebuilds it deterministically (fixed
  `random.seed(42)`).

## Data currently on disk

2393 videos total: 1193 real (1125 Kinetics + 75 Pexels downloaded, a handful failed to
decode during preprocessing and were silently skipped) and 1200 synthetic across 16
generators at 75 videos/generator: BDAnimateDiffLightning, CogVideoX5B, RunwayML,
StableDiffusion, Veo, VideoPoet (DeepAction v1); ModelScope, Pika, Text2VideoZero,
VideoCrafter2, OpenSora (VidProM); Latte, SVD, ZeroScope, SEINE, DynamicCrafter
(GenVideo-100K). Downloaded via `preprocessing/download_datasets.py` and
`preprocessing/download_extra_datasets.py`.

## User working preferences (from this session)

- Wants to be walked through reasoning, not handed conclusions — explain *why* before
  proposing a fix, cite the actual code/data.
- Explicit, real, logged numbers only — never estimate or fabricate a metric.
- Don't silently expand scope; flag tangential findings, ask before fixing them (though
  in this session, once "fix everything" / "auto mode" was granted, fixes were applied
  directly with a clear commit message rather than re-asking each time).
- Local git commits are used as checkpoints throughout long autonomous stretches, but
  nothing gets pushed to GitHub without explicit request.
- Comfortable with long autonomous background-job stretches (auto mode was used
  multiple times this session for multi-hour download/training runs) — but exited auto
  mode partway through, so default back to checking in before big new autonomous pushes
  unless re-granted.

## Immediate next step

Ask the user: are they ready to start phase 3 (web service — clean inference function,
model export, upload → inference → result flow), or is there more model-side work
first (e.g., updating `README.md`/`poster/main.tex`'s stale numbers, starting the
flow-architecture experiments now instead of after phase 3)? Do not start phase 3 code
without an explicit go-ahead — this is a hard rule from `CLAUDE.md`, not a soft
preference.
