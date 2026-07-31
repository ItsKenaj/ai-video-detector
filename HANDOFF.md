# Session handoff — 2026-07-30 (updated late night, Step B complete)

Written at a clean breakpoint (Step A and Step B of the experiment plan both done;
Step B's results are in and raise a real question the user needs to weigh in on before
Step C starts) so a fresh session can pick up with full context and no chat-history
dependency. Everything load-bearing is in git commits and `docs/`, not this file — this
is a map to that, plus operational gotchas that aren't written down anywhere else.

**Do not start Step C, Step D0, or Step D without the user's explicit go-ahead** — this
was an explicit instruction while they stepped away (auto mode was scoped to Step B
only), not a soft preference.

## Where things stand

- **Phases 1 and 2 (diagnose/fix the flow branch) are done.** See `docs/PIPELINE.md`.
- **Phase 3 (web service) is built and working.** FastAPI backend (`web/backend/app/main.py`,
  one `POST /api/predict` endpoint) + a single-page frontend (`web/frontend/index.html`).
  Serves `artifacts/resnet18_v1/` (checkpoint + normalization stats + manifest, built by
  `inference/export_artifact.py`). Verified end-to-end via curl and a real browser
  session (drag-drop upload → result rendered).
- **Critical finding that changed the plan**: a video from a generator outside our 16
  training generators (Kaggle `kanzeus/realai-video-dataset`, sourced from Runway/Kling/
  Sora) came back a **false negative at MEDIUM confidence** through the live web service.
  Investigating this led to the biggest correction of the session:
  **the shipped 0.9551 AUC / 0.9030 Acc is an in-distribution number, not a
  generalization number.** `scripts/create_splits.py` splits *within* each generator
  (each generator's own videos go 70/15/15 independently), so all 16 generators appear
  in train, val, AND test. The false negative wasn't a fluke — it's the expected
  consequence of a metric that has never measured "does this work on an unseen
  generator." `training/cross_generator_experiment.py` (leave-one-generator-out) is the
  real generalization estimate, and it's currently **stale** (only 6 pre-expansion
  generators, no best-checkpoint selection) — needs a re-run.
- **User is not shipping/advertising this model publicly until confident in its
  generalization ability.** This is explicit and should gate any "looks done" framing.
- **`docs/EXPERIMENT_PLAN.md`** (on the `experiment-plan` branch, see below) is the
  active plan: a phased architecture/data search (Steps A–E) to close that gap before
  anything ships. Read it in full before doing any further model work — it has
  code-grounded corrections to several assumptions from earlier in this session
  (confidence label isn't calibrated; EfficientNet needs different stem/head surgery
  than ResNet; the 5-channel stem currently discards pretrained RGB kernels entirely).
- **Step A is done and regression-verified**: `training/models.py` (new) consolidates
  what was six duplicated `get_model()`/`load_model()` definitions into one factory
  (`build_model()` for training, `load_checkpoint()` for eval/inference), supporting
  `resnet18`/`resnet34`/`resnet50`/`efficientnet_b0` via a new `--arch` flag on
  `train_baseline.py`, `evaluate_videos.py`, `predict_video.py`,
  `cross_generator_experiment.py`, `single_generator_experiment.py`. Also added: the
  pretrained-stem-inflation A/B option (default off, Step A2), `arch` recorded in the
  artifact manifest and ablation table. `training/evaluate_models.py` was deleted
  (confirmed broken, superseded by `evaluate_videos.py`). **Regression test passed
  exactly**: `evaluate_videos.py` with no `--arch` reproduces AUC 0.9551 / Acc 0.9030 on
  `resnet18.pt` — the refactor is inert for existing behavior.
- **Cloud deployment/hosting decisions (AzureML vs. Fly.io vs. HF Spaces, async job
  pattern) are explicitly deferred** until the model's generalization is validated —
  don't build serving infra ahead of that. Measured fact worth keeping: CPU inference
  is fast (3.52s for a 250-frame/10s video on this machine's CPU, no GPU needed), so
  when that decision does come up, GPU serving is not a constraint.
- **Cloud *training* compute (AWS/GCP spot GPU) is recommended and scoped** in
  `docs/EXPERIMENT_PLAN.md`'s "Compute" section, for Steps B′ (16-fold cross-generator
  × multiple backbones), C (temporal architecture), and any future CMTA/CLIP+BLIP
  work — not needed for the cheap Step B backbone sweep, which should run fine on
  local MPS.

## Read these first, in order

1. `CLAUDE.md` — project instructions, phase structure, how the user wants to work.
2. `docs/EXPERIMENT_PLAN.md` — the active plan (Steps A–E), on the `experiment-plan`
   branch. Has the in-distribution-vs-cross-generator correction and exact file:line
   citations for everything it claims.
3. `docs/PIPELINE.md` — every pipeline bug found and fixed, phase 2's decision, and the
   full results progression table (below).
4. `docs/PROVENANCE.md` — external sources/citations; the flow-architecture future-work
   track (AIGVDet, CMTA, flow-residual) lives here.

## Git / branch state

- `main`: has phase 3 (web service) merged in, pushed to `origin/main`.
- `experiment-plan` branch (current, pushed to `origin/experiment-plan`): has
  `docs/EXPERIMENT_PLAN.md` + Step A's model-factory refactor on top of `main`. **Not
  yet merged to `main`** — ask the user before merging; last explicit instruction was
  to keep Step A on this branch and merge later.
- **Never add a `Co-Authored-By: Claude` line** to any commit — explicit standing rule.
- Commits/pushes this session all went through **explicit user approval each time** —
  don't assume standing permission to push; ask.

## Results progression (the headline numbers — all in-distribution, see caveat above)

| Stage | 5ch AUC/Acc | 7ch (+flow) AUC/Acc | Gap (AUC / Acc) |
|-------|-------------|----------------------|------------------|
| Original README (pre-fix), 205 videos | 0.979 / 0.903 | 0.950 / 0.774 | -2.9 / -12.9 |
| Post-fix, 205 videos, 6 generators | 0.938 / 0.750 | 0.929 / 0.806 | -0.9 / +5.6 |
| Expanded to 480 videos, 16 generators, last-epoch ckpt | 0.828 / 0.726 | 0.738 / 0.531 | -9.0 / -19.5 |
| + best-checkpoint selection | 0.804 / 0.667 | 0.740 / 0.617 | -6.4 / -5.0 |
| + fps-normalized flow | 0.829 / 0.655 | 0.791 / 0.691 | -3.8 / +3.7 |
| **Scaled to 2393 videos, 75/generator (current, in-distribution)** | **0.955 / 0.903** | **0.915 / 0.852** | **-4.0 / -5.1** |

Every number in this table is in-distribution (test videos from generators also in
train). No trustworthy cross-generator/generalization number currently exists —
`results/cross_generator/results_flow.json` predates the 16-generator expansion (only
6 generators, no best-checkpoint selection) and should not be cited. Re-running it
(Step D1 of the experiment plan) is the next thing that produces a real one.

## Repo / environment state

- **Python environment**: use the `cs229` conda env, **not** a venv.
  `source /Users/kkenajj/miniconda3/etc/profile.d/conda.sh && conda activate cs229`.
  Has torch/torchvision/OpenCV/FastAPI/uvicorn/kaggle CLI etc. all installed and
  verified working, including MPS (Apple Silicon GPU) support.
- **MPS device**: training/eval/inference scripts use `cuda > mps > cpu` fallback.
- **Long-running background jobs get killed externally** sometimes, no error, no
  pattern tied to our code. Workaround that's worked reliably all session: run
  commands directly (not backgrounded); the Bash tool auto-backgrounds them after its
  own ~120-590s timeout, and that auto-backgrounded process reliably runs to
  completion — wait for the completion notification rather than polling.
- **`preprocessing/run_preprocessing.py` resumes** (skips videos with existing
  extracted frames) — cheap to restart after an interruption.
- **Disk**: `data/features/` is currently **39GB for 2393 videos** (~16.6MB/video —
  note this is higher than the 4.8GB/205-video figure in `docs/PIPELINE.md`, which
  predates the 16-generator expansion; re-measure before trusting an old per-video
  estimate). **~77GB free** as of this writing (`df -h /`) — a 2-3x data scale-up would
  need 40-80GB more and does not currently fit. `docs/EXPERIMENT_PLAN.md` flags cloud
  storage/compute as the answer if a real scale-up becomes necessary; local disk is the
  hard constraint for now.
- **`splits/` is untracked** (not in `.gitignore`, just never added) — contains
  `video_manifest.json`, `train/val/test_videos.txt`, `normalization_stats.json`, all
  regenerable via `scripts/build_video_manifest.py` → `scripts/create_splits.py` →
  `preprocessing/compute_normalization_stats.py` (deterministic, `random.seed(42)`).
- **`artifacts/`** (gitignored except `.gitkeep`) holds the exported serving bundle
  (`resnet18_v1/`) — regenerate with `python -m inference.export_artifact` any time the
  shipped checkpoint or manifest schema changes.
- **Kaggle CLI is authenticated** on this machine (`~/.kaggle/credentials.json`) — used
  to pull `kanzeus/realai-video-dataset` for generalization testing. That dataset (66
  videos: 33 Runway/Kling/Sora AI clips, 33 real Pexels/YouTube clips) has a **measured
  resolution/bitrate confound** (AI clips avg 6.1MB, real clips avg 80.6MB, via ffprobe)
  — usable only as a held-out eval set (Step D2), never for training, unless
  transcoded/matched first.

## Data currently on disk

2393 videos total: 1193 real (1125 Kinetics + 75 Pexels, a handful failed to decode
during preprocessing and were silently skipped) and 1200 synthetic across 16 generators
at 75 videos/generator: BDAnimateDiffLightning, CogVideoX5B, RunwayML, StableDiffusion,
Veo, VideoPoet (DeepAction v1); ModelScope, Pika, Text2VideoZero, VideoCrafter2,
OpenSora (VidProM); Latte, SVD, ZeroScope, SEINE, DynamicCrafter (GenVideo-100K).
Downloaded via `preprocessing/download_datasets.py` and
`preprocessing/download_extra_datasets.py`. No new training data has been added this
session — the Kaggle set is eval-only, not ingested into `data/synthetic`/`data/real`.

## User working preferences

- Wants to be walked through reasoning, not handed conclusions — explain *why* before
  proposing a fix, cite the actual code/data (file:line where possible).
- Explicit, real, logged numbers only — never estimate or fabricate a metric. Verify
  claims (including ones from other tools/agents/cloud sessions) against the actual
  code before trusting them — this saved us once this session when a cloud Ultraplan
  agent's "verification" turned out to be checking a stale/unpushed clone, not evidence
  the plan was fabricated.
- Don't silently expand scope; flag tangential findings, ask before fixing them.
- Push back when the user's own suggestion is wrong or introduces a bug — don't just
  comply (e.g. the evaluate_models.py deletion-vs-fix call this session).
- Commits/pushes need explicit per-action approval — don't assume standing permission
  from one earlier "yes."
- Never add `Co-Authored-By: Claude` to commits.
- AskUserQuestion is preferred over guessing at design tradeoffs (backend framework,
  frontend scope, disk-vs-cloud tradeoffs, branch/merge targets were all resolved this
  way this session).

## Step B results (real, logged, 2026-07-30 late night)

All arms: 5-channel (RGB+FFT+Residual), same 2393-video dataset/splits, same
hyperparameters (5 epochs, batch 16, lr 1e-4), `--seed 42` unless noted. Trained via
`train_baseline.py --arch <x>`, evaluated via `evaluate_videos.py --arch <x>` (video-level
mean-pooled AUC/Acc on the 371-video test split — same metric as the 0.9551/0.9030
baseline). Table also in `results/ablation_results.json` /
`training/generate_ablation_table.py`'s `MODELS` list.

| Arm | Test AUC | Test Acc | Train wall-clock (MPS) |
|---|---|---|---|
| resnet18 (control, seed=42) | 0.9551 | 0.9030 | not re-timed (pre-existing ckpt) |
| **resnet18 (seed=123, noise floor)** | **0.9221** | **0.8518** | 25m21s |
| resnet34 | 0.8916 | 0.8086 | 28m01s |
| resnet50 | 0.9485 | 0.8868 | 32m47s |
| efficientnet_b0 | 0.9667 | 0.9137 | 27m42s |
| resnet18 + inflated stem (A2) | 0.9459 | 0.8733 | 25m30s |

**The critical finding: the noise floor is large.** Just re-running resnet18 with a
different seed (nothing else changed) swung AUC by **3.3 points and accuracy by 5.1
points** (0.9551→0.9221, 0.9030→0.8518) on this 371-video test split. That means:
- resnet34's drop (-6.35 AUC vs. control) is almost certainly a real, large effect —
  well outside the ~3.3-point noise band.
- resnet50's drop (-0.66 AUC) and the inflated-stem drop (-0.92 AUC) are **within or
  barely outside noise** — cannot confidently call either "worse than control" off one
  run each.
- efficientnet_b0's gain (+1.16 AUC) is also **within the measured noise band** — it's
  the best number in the table, but one seed's worth of "best" isn't enough to call it
  a real win over resnet18 given a 3.3-point floor already observed.

**Implication, not yet acted on**: before trusting any Step B ranking (and definitely
before picking a "winner" to carry into Step D0/D), efficientnet_b0 and resnet50 need at
least one more seed each to see if their results replicate — one run per arm is not
enough evidence given the measured noise floor. This should be the first thing discussed
with the user, not assumed.

## Immediate next step

**Stop and wait for the user.** Auto mode was explicitly scoped to "train the Step B
models and evaluate them" only — do not start Step C (temporal CNN+LSTM), Step D0
(generator-diversity sweep, added to `docs/EXPERIMENT_PLAN.md` this session — see that
file), or Step D (cross-generator re-run) without their go-ahead. The noise-floor
finding above is the first thing to raise with them: it changes how much confidence to
place in "efficientnet_b0 won," and probably means at least one more seed per top
candidate before picking what moves on to Step D0/C.

Also uncommitted at this point (gitignored `results/checkpoints/*`, `results/video_eval/*`
don't need committing, but two source files do): `training/train_baseline.py` (added
`--seed` flag) and `training/generate_ablation_table.py` (added the 5 new MODELS
entries). Left uncommitted intentionally per this session's "explicit per-action
approval before commit/push" convention.
