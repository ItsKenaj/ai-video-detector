# Architecture & data search before public ship

## Context

Phase 3 (FastAPI backend in `web/backend/app/main.py`, vanilla-JS frontend in `web/frontend/index.html`)
is built and serving the 5-channel ResNet18 (RGB+FFT+Residual) via the `artifacts/resnet18_v1/`
manifest contract. Reported test metrics: **AUC 0.9551 / Acc 0.9030** on 2393 videos / 16 generators,
371-video test split (`docs/PIPELINE.md:366-369`).

A video from a generator outside the 16 (Runway/Kling/Sora, Kaggle `kanzeus/realai-video-dataset`)
came back a **false negative at MEDIUM confidence**. Before shipping publicly, we want a
comprehensive architecture/data search: sweep backbones, widen generator coverage, try a temporal
architecture, and consider serving an ensemble.

### Four corrections from reading the actual code — these reshape the plan

**1. The 0.9551 AUC is an in-distribution number, and the false negative is the expected consequence.**
`scripts/create_splits.py:48-58` splits *within* each generator (each generator's own videos go
70/15/15). All 16 generators appear in train, val, AND test. So the headline metric measures
"held-out videos from generators the model trained on" — it has never been a generalization number.
The real unseen-generator estimate already in the repo is `training/cross_generator_experiment.py`
(leave-one-generator-out). **Step D should treat cross-generator AUC as the primary metric to
optimize, not test-split AUC** — otherwise the whole sweep optimizes the number that isn't the problem.

**2. "MEDIUM confidence" carries no calibration information.** `inference/predict_video.py:215-230`
computes `confidence = abs(mean_score - 0.5) * 2` — a deterministic re-scaling of the score, not a
learned or calibrated confidence. MEDIUM means `mean_score` landed in roughly [0.10, 0.25]; the model
was *fairly confidently wrong*, not hedging. This is exactly the trap CLAUDE.md flags for phase 3.
Worth deciding whether calibration belongs in this workstream or a separate one.

**3. `efficientnet_b0` is not a drop-in.** Every model-construction site uses the ResNet attribute
names `model.conv1` / `model.fc`. EfficientNet uses `model.features[0][0]` / `model.classifier[1]`.
The factory has to special-case this.

**4. The 5-channel `conv1` is randomly initialized — ImageNet stem weights are discarded.**
`nn.Conv2d(in_channels, 64, ...)` replaces the pretrained 3-channel stem wholesale at
`train_baseline.py:82` (and 4 other sites). Nothing transplants the pretrained RGB kernels into the
first 3 channels. **This is a cheap, untested hypothesis that isn't in the current plan** and may
matter more than the backbone choice — see Step A2.

### Smaller notes
- `data/features/` per-video size: repo documents 4.8GB / 205 videos ≈ 23.4MB/video
  (`docs/PIPELINE.md:128-146`); the 16.6MB/video figure isn't recorded anywhere. Re-measure before
  budgeting disk for a larger dataset.
- `cross_generator_experiment.py:60` uses `EPOCHS = 3` vs `train_baseline.py:50` `EPOCHS = 5`.
  Fine as-is, but don't compare the two scripts' numbers directly.
- `HANDOFF.md:64-70`: long-running backgrounded jobs get killed silently. Run sweeps in foreground.
- No Kaggle ingestion code exists anywhere in the repo (zero matches for `kaggle`/`kanzeus`).
- `README.md` numbers are stale (still shows the 205-video 0.979/0.950). Out of scope, but it'll
  confuse anyone reading the repo publicly.

---

## Step A — model factory + `--arch` flag

`get_model()` is duplicated verbatim in **5 files**: `training/train_baseline.py:58-88`,
`training/cross_generator_experiment.py:222-245`, `training/single_generator_experiment.py:143-147`,
`training/evaluate_videos.py:54-85`, `inference/predict_video.py:58-79` (plus
`training/evaluate_models.py:19`).

**A1.** New `training/models.py` exposing `build_model(arch, in_channels)`:
- `arch` in `{resnet18, resnet34, resnet50, efficientnet_b0}` — all in the pinned
  `torchvision==0.20.0` (`requirements.txt:34`), no new deps.
- Branch on family for stem/head surgery (ResNet: `conv1`/`fc`; EfficientNet:
  `features[0][0]`/`classifier[1]`). Single binary output logit, as today.
- Replace all 6 call sites with an import. Keep `resnet18` as the default everywhere so existing
  commands and `artifacts/resnet18_v1/` behave identically.
- Add `--arch` via the established argparse pattern (`type=str, default="resnet18", choices=[...]`),
  matching the manual post-`parse_args()` validation style already used at `train_baseline.py:278-279`.

**A2.** Add an optional pretrained-stem-inflation path in the factory (default **off**, so it's a
measurable A/B rather than a silent change): copy the pretrained 3-channel RGB kernels into the first
3 input channels of the new conv, initialize the FFT/residual channels separately. Test this as its
own arm in Step B — it's a one-line-ish change that could plausibly outweigh backbone size.

**A3.** Checkpoints must record their architecture. Today `load_model()` guesses `resnet18` and only
`in_channels` is stored (`inference/export_artifact.py` manifest). Add `arch` to the artifact manifest
and to whatever the sweep writes, so Steps D/E can load a non-ResNet18 checkpoint without editing code.

**A4.** `training/generate_ablation_table.py:41-66` — the `MODELS` list has `name`/`display`/
`channels`/`description` but **no `arch` field**; architecture is implicit in the results directory
name. Add an `arch` field so the comparison table can distinguish backbones.

**Verification for A:** with no `--arch` passed, `evaluate_videos.py` on the existing `resnet18.pt`
must reproduce AUC 0.9551 / Acc 0.9030 exactly. That's the regression test that the refactor is inert.

## Step B — backbone sweep on the existing dataset

Arms: `resnet18` (control), `resnet34`, `resnet50`, `efficientnet_b0`, plus `resnet18 + inflated stem`
(A2). All at 5 channels, same 2393-video dataset, same splits, same hyperparameters.

Harness: `training/train_baseline.py --arch X` → `training/evaluate_videos.py` →
`training/generate_ablation_table.py`. Reuse as-is; that chain already exists.

Record for each arm: test AUC/Acc **and** wall-clock train time on MPS (feeds the Step C/cloud
decision). Fix the seed, or run the control twice, so we know the run-to-run noise floor before
reading any difference as real — on a 371-video test split, a 1-point AUC gap may be nothing.

## Step C — temporal architecture (CNN+LSTM)

Bigger lift: needs a new dataset path yielding frame *sequences* rather than the independent-frame
sampling in `training/dataset_loader.py:146-217`, and video-level loss instead of frame-level.
Do not start until B's results are in — if B shows backbone choice barely moves cross-generator
performance, that's evidence the ceiling is representational, which *strengthens* the case for C
(and for the `docs/PROVENANCE.md:48-67` candidates: AIGVDet late fusion, CMTA).

Decision point to discuss when we get here: CNN+LSTM vs. going straight to AIGVDet-style two-branch
late fusion, which would also re-open the optical-flow question that phase 2 parked.

## Step D0 — generator-diversity sweep (data composition, not architecture)

Added after discussion during Step B: a distinct axis from backbone choice — does
*training-generator coverage* (not dataset size) predict cross-generator generalization,
independent of architecture? `training/single_generator_experiment.py` (train on 1
generator) and `training/cross_generator_experiment.py` (train on 15 of 16) are already
the two endpoints of this curve; nobody has swept the middle (2, 4, 8 generators).

Run this on the single winning architecture from Step B (not swept per-arch — combinatorial
cost on local hardware). For k in {1, 2, 4, 8, 15}: randomly sample k training generators
(fixed held-out test generators across all k, so results are comparable), train, evaluate
AUC on the held-out generators. If AUC keeps climbing all the way to k=15, more generator
coverage is still the bottleneck and argues for real data expansion (cloud storage/compute,
per the Compute section below) before further architecture work. If it plateaus early (e.g.
by k=4-8), the false-negative gap is more likely representational — strengthens the case for
Step C/AIGVDet/CMTA over just adding more generators.

Needs a small new script (`training/generator_coverage_experiment.py`), adapting
`CrossGenDataset`/`get_videos_by_generator` from `cross_generator_experiment.py` to sample
an arbitrary train-generator subset instead of always "all but one." Separate from D1 below,
though its result should inform whether D1's full leave-one-out re-run is the best use of
compute or whether a smaller generator subset already captures most of the benefit.

## Step D — generalization validation (the metric that actually matters)

**D1. Cross-generator, in-repo.** Re-run `training/cross_generator_experiment.py --arch X` for the
top 2-3 candidates from B. This is the primary ranking signal.

**D2. External Kaggle set — report raw AND confound-controlled (decided).**
Needs net-new ingestion (`preprocessing/download_kaggle_dataset.py`, following the existing
`download_datasets.py` / `download_extra_datasets.py` pattern). Held-out eval only, never training.

Report **two** evals side by side, so the bitrate confound (real ~80.6MB vs AI ~6.1MB) is isolated
rather than assumed away:
- *Raw:* run `predict_video()` over all 66 clips as-is → confusion matrix, AUC, per-clip confidence.
- *Confound-controlled:* transcode the real clips **down** to the AI clips' bitrate/resolution profile
  (ffmpeg, target the ~6MB profile) and re-run. The gap between the two evals is the compression-shortcut
  contribution; the controlled number is the one that speaks to genuine generalization.

Also sanity-check whether `mean_score` correlates with file size/bitrate *within* the real clips alone
and *within* the AI clips alone — a strong within-group correlation is direct evidence the model reads
compression artifacts. With 66 videos this is a smoke test for catastrophic failure, not a metric to
publish; treat the originally-misclassified Runway/Kling/Sora clip as a named regression case and log
its confidence under both evals.

**D3.** Report cross-generator numbers, not just test-split numbers, wherever these results get
written up.

## Step E — ensemble, only if it earns it

Serve an ensemble only if it beats the single best model **on cross-generator AUC (D1)**, not on the
test split. The backend is strictly single-model today: `web/backend/app/main.py:27-47` holds one
`STATE["model"]`. The `manifest.json` abstraction is the natural extension point (list of artifacts +
a score-fusion step); `web/frontend/index.html:130-144` `renderResult()` is the only display change.
Weigh the latency and complexity cost against the measured gain before committing.

## Compute — cloud spot GPU (decided)

Execution venue is an **AWS/GCP spot GPU** (e.g. `g5.xlarge` / GCP L4). No device-code changes needed:
`cuda > mps > cpu` fallback already exists at `train_baseline.py:45-49` and two other sites, so it will
pick up the instance's CUDA GPU automatically. Practical notes:
- **Step A** needs no GPU (pure refactor + CPU smoke test); do it before provisioning anything.
- **Step B** is light (4-5 arms × the ~5-epoch recipe) — cheapest to fold into the same spot session as
  B′, or run on local MPS to spare the paid instance. Still record wall-clock per arm.
- **Steps B′ (16-fold cross-generator × several backbones), C, and any CMTA/CLIP+BLIP run** are the real
  cost — size the instance for these and **checkpoint each run** so a spot reclaim doesn't lose progress.
- **Data sync is a prerequisite, not an afterthought:** `data/features/` (~39GB, gitignored, local-only)
  must be rsync'd/uploaded to the instance — or regenerated there from raw downloads via the
  preprocessing scripts — *before* the first GPU run, so the paid instance isn't idle waiting on data.
- `HANDOFF.md:64-70`: long-running backgrounded jobs get killed silently — run sweeps in the foreground
  (or under a durable session/`tmux` on the instance).

## Out of scope (flagged, not fixed)

Stale `README.md` / `poster/main.tex` numbers; empty `utils/config.py` and `utils/plot_metrics.py`;
the duplicated 5-channel stack construction in `cross_generator_experiment.py:150-152` and
`single_generator_experiment.py:109-112` that reimplements `preprocessing/features.py:build_frame_stack()`
instead of importing it.

## This session / handoff

Plan only — no code. `data/features/` is gitignored and empty in this cloud sandbox and torchvision
isn't installed, so nothing in B/C/D can execute or be verified here anyway. Step A is implementable
whenever you want to start it.

**Handoff to your terminal session:** yes — this brief is written to be self-contained precisely so a
fresh session can execute it without re-deriving repo state. Once approved, take this file into your
local Claude Code terminal session, which drives the spot-GPU work (provision, sync `data/features/`,
run A→E). Optionally, as a follow-up outside plan mode, commit it as `docs/EXPERIMENT_PLAN.md` on a
branch so the terminal/cloud session clones it with the repo instead of pasting.
