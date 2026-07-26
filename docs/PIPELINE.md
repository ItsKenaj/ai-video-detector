# Pipeline notes: optical flow branch + data integrity fixes

This is a living document tracking why the pipeline looks the way it does after the
flow-branch diagnosis and fix pass. It's meant to be the reference for phase 3 (web
service), so both the "why" and the current shape of things are recorded here, not
just in commit messages.

## Background: why any of this changed

The optical flow branch (RGB+FFT+Residual+Flow, 7 channels) measurably degraded model
performance relative to the 5-channel baseline (RGB+FFT+Residual): AUC 0.950 vs 0.979,
accuracy 0.774 vs 0.903 (numbers as of the original README, before this fix pass — see
"Re-validation" below for what changes after the fixes). Tracing the flow branch's
code path end-to-end turned up several compounding bugs, plus two more found while
tracing the pipeline as a whole. This doc records each one, the fix, and where to look
in the code.

## 1. Flow's temporal sampling and lossy-encoding order

**Problem:** `extract_frames.py` (now retired, see below) sampled every 10th raw video
frame and saved it as JPEG. The old `compute_optical_flow.py` then ran Farneback flow
on those already-JPEG-encoded, 10-frames-apart images. Farneback's tuning (`winsize=15`
etc.) assumes small, consecutive-frame displacements; at a 10-frame gap it's
estimating large displacements from lossy input, which both destroys subtle
frame-to-frame motion cues and injects JPEG-compression noise into the flow field.

**Fix:** `preprocessing/features.py::extract_video_features` decodes the video once
and computes flow between the currently-sampled frame and the raw frame immediately
preceding it, **before** either is JPEG-encoded. The representative-frame sampling
stride (`every_n_frames`, still 10 by default) is unchanged for RGB/FFT/residual; only
flow's temporal baseline changed, to always be 1 raw frame. One flow `.npy` is still
saved per sampled frame (the first frame of a video has no preceding frame, so it gets
no flow file — unchanged from before, and `VideoSplitFrameDataset` already filters on
flow-file existence).

## 2. Flow resize-magnitude bug

**Problem:** Flow fields were resized to 224x224 with a plain `cv2.resize`, which
resamples the array but does not rescale the dx/dy *values* — so after resizing, a
flow field's displacement numbers were still expressed in the original image's pixel
units while sitting on a different-sized grid.

**Fix:** `preprocessing/features.py::resize_flow` rescales dx/dy by the resize ratio.
Used everywhere a flow field is resized: `training/dataset_loader.py`,
`training/cross_generator_experiment.py`, and `preprocessing/features.py::build_frame_stack`
(inference path).

## 3. No per-channel normalization before fusion

**Problem:** RGB was normalized to `[0,1]`; FFT (raw log-magnitude), residual (raw
0-255 diff), and flow (raw signed pixel displacement) were not normalized at all, then
all channels were concatenated and fed into a **randomly-initialized** `Conv2d(C, 64,
...)` (the ResNet18 conv1 is always re-initialized when `C != 3`). With no
normalization, whichever channel has the largest raw scale — flow, since it measures
real-world pixel displacement — can dominate this layer's early gradients regardless
of whether it carries useful signal.

**Fix:** `preprocessing/compute_normalization_stats.py` computes per-channel mean/std
over the **training split only**, after the same resize-to-224 step used everywhere
else, and writes `splits/normalization_stats.json`. `features.normalize_stack` applies
z-score normalization uniformly to whatever channels are present (3, 5, or 7).
`training/dataset_loader.py`, `inference/predict_video.py`, and
`training/cross_generator_experiment.py` all load these stats and apply them the same
way. Flow is still the full 2-channel `(dx, dy)` field — normalization changes scale,
not what information the channel carries.

Run `python -m preprocessing.compute_normalization_stats` after `create_splits.py`
and before training. It must be re-run any time the training split changes (including
when the dataset is expanded later).

## 4. Data integrity: Pexels mislabeled as synthetic

**Problem:** `scripts/build_video_manifest.py` treated every video under
`data/features/frames/synthetic/deepaction_v1/Pexels` as label=1 (synthetic),
generator="Pexels". Per the DeepAction dataset card
(huggingface.co/datasets/faridlab/deepaction_v1), Pexels is DeepAction's real-video
subset (the matched-real baseline), not a generator. This wasn't flow-specific — it
corrupted every model's train/val/test labels.

**Fix:** Pexels videos are now folded into the real-video manifest entries
(`label: 0, generator: "real"`), alongside the Kinetics subsets. Physical file
location on disk is unchanged; only the manifest's label/generator fields changed.

## 5. Generator-stratified splits

**Problem:** `scripts/create_splits.py` stratified only by real/synthetic label. The
synthetic pool was split as one group, so it was down to chance whether every
generator was proportionally represented in train/val/test — a route by which flow's
degradation could have been (partly) a generator-mix artifact rather than a property
of flow itself.

**Fix:** Each generator's videos are now split independently at the same train/val/test
ratios, then combined, so every split gets proportional coverage of every generator.
This complements — doesn't replace — the already-completed
`single_generator_experiment.py` runs, which showed flow hurts even holding generator
diversity fixed (see "What we already knew" below).

## 6. Train/serve feature skew

**Problem:** `inference/predict_video.py` reimplemented FFT, residual, and flow
computation independently of the training pipeline, and diverged in three ways:
residual used a Laplacian filter instead of training's Gaussian-blur absdiff; FFT was
computed on a `[0,1]`-normalized grayscale image instead of training's raw 0-255
grayscale (different numeric scale); and frames were resized to 224x224 *before*
computing FFT/residual/flow, instead of at native resolution with resize as the last
step. Whatever the model learned from training-time features, inference was feeding it
something numerically different.

**Fix:** `preprocessing/features.py` is now the single source of truth for
`compute_fft`, `compute_residual`, `compute_flow`, and `resize_flow`, used by both
`preprocessing/run_preprocessing.py` (training data) and `inference/predict_video.py`
(via `build_frame_stack`). `extract_frames.py`, `compute_fft.py`, `compute_residuals.py`,
and `compute_optical_flow.py` were removed — nothing else imported them.

## 7. cross_generator_experiment.py's dead flow flag

**Problem:** `CrossGenDataset` accepted `use_flow` and filtered samples on flow-file
existence, but `__getitem__` never actually loaded or concatenated flow — it always
built a 5-channel tensor. `train_model` also hardcoded `in_channels=5`. Any
"cross-generation + flow" numbers produced by this script weren't testing flow at all.

**Fix:** `CrossGenDataset.__getitem__` now loads and rescales flow
(`features.resize_flow`) and applies normalization (`features.normalize_stack`) when
`use_flow=True`; `get_model`/`train_model`/`evaluate_model` use the correct
`in_channels`; a `--use-flow` CLI flag threads through to the saved results file
(`results/cross_generator/results_flow.json` vs `results.json`).

## 8. Feature storage size (found during dataset expansion)

**Problem:** `extract_video_features` computed FFT/residual/flow at native frame
resolution (correctly — see item 1/6) but then saved them to disk at that same native
resolution, only resizing down to 224x224 at load time (`dataset_loader.py`,
`predict_video.py`). For a 205-video dataset this meant `data/features` grew to
**122GB** (a single FFT array at 720x1280 float32 is ~3.7MB; with ~4400 sampled frames
across fft/residual/flow that adds up fast). This surfaced as a hard blocker when
trying to expand the dataset — only 17GB of disk was left.

**Fix:** `preprocessing/features.py::extract_video_features` now resizes FFT/residual
(`cv2.resize`) and flow (`resize_flow`, so magnitudes stay correctly rescaled) down to
`STORAGE_SIZE` (224x224) immediately before saving. This is mathematically identical
to resizing at load time — same resize call, just moved earlier, with no lossy step in
between — verified numerically identical on a sample frame, and confirmed by
recomputing `normalization_stats.json` after regenerating all features: byte-identical
to the pre-fix stats. Existing checkpoints/results are unaffected — this only changes
where the resize happens, not what it produces. Shrank `data/features` from 122GB to
**4.8GB** for the same 205 videos.

## 9. Dataset expansion: VidProM + GenVideo-100K

Beyond DeepAction v1's 6 generators, added 10 more generators (15 videos each) from
two sources, chosen for having zero name-overlap with DeepAction's generators and
being directly downloadable (unlike GenVidBench, whose HF viewer was broken at the
time, or TrueVision, which has no public download):

- **VidProM** ([WenhaoWang/VidProM](https://huggingface.co/datasets/WenhaoWang/VidProM)):
  ModelScope, Pika, Text2VideoZero, VideoCrafter2, OpenSora. Mixed licenses per
  generator — CC BY-NC 4.0 (Pika-derived), Apache (VideoCrafter2), CreativeML Open
  RAIL-M (ModelScope), per the dataset's own documentation.
- **GenVideo-100K** ([cccnju/GenVideo-100K](https://modelscope.cn/datasets/cccnju/GenVideo-100K)
  on ModelScope, not HF): Latte, SVD, ZeroScope, SEINE, DynamicCrafter. Each video
  inherits its original generator's license (not separately re-licensed by GenVideo).

Both sources only host videos inside large (2-32GB) tar/tar.gz archives with no
per-video download endpoint. `preprocessing/download_extra_datasets.py` streams each
archive over HTTP and extracts videos via `tarfile`'s streaming mode
(`mode="r|*"`), stopping the read as soon as enough valid videos are saved instead of
downloading the full archive.

Real videos were also scaled up proportionally (100 → 225 Kinetics clips via the
existing `download_datasets.py --n-real`) to keep the real:synthetic ratio balanced
after adding 150 new synthetic videos.

Licensing note for phase 3: training a classifier on these videos isn't a
redistribution concern, but if the web service ever surfaces sample clips publicly,
the CC BY-NC (non-commercial) terms on some VidProM-derived videos would need
respecting.

## What we already knew before this pass

`training/single_generator_experiment.py` (train on one generator, test on all others)
already showed flow hurts even in a single-generator setting: -1.2% AUC in the
multi-generator split, -7.4% in the single-generator split (see `poster/main.tex`).
This is why the generator-confound hypothesis was deprioritized relative to the
preprocessing/scale-mismatch fixes above — flow was already shown to hurt independent
of generator mixing.

## Explicitly deferred

- **Flow representation** (e.g. collapsing to magnitude-only, or adding a
  temporal-consistency channel) is deliberately not changed in this pass. The 2-channel
  `(dx, dy)` field preserves motion *direction*, which is where an "unnatural motion"
  signal would most plausibly live (a generator producing locally incoherent motion
  looks identical to smooth panning under magnitude alone). Representation changes are
  only worth exploring if flow still underperforms after the fixes above — otherwise
  we can't tell which change actually helped.
- **Dataset expansion** — a separate, user-driven future step. Nothing above hardcodes
  assumptions about dataset size; manifest, splits, and normalization stats are all
  recomputed from whatever data exists at run time.

## Re-validation

Re-run end to end on 2026-07-21 with the fixes above (preprocessing → manifest →
splits → normalization stats → train_baseline 5ch/7ch → evaluate_videos →
generate_ablation_table), on the same-size dataset as the original README
(`--n-real 100 --per-source 15`, 205 videos total after Pexels relabeling: 115 real /
90 synthetic across 6 generators). Video-level test-split results, from
`results/ablation_results.json`:

| Model | Channels | AUC | Accuracy |
|-------|----------|-----|----------|
| ResNet18 (RGB+FFT+Res) | 5 | 0.9383 | 0.7500 |
| ResNet18 (RGB+FFT+Res+Flow) | 7 | 0.9290 | 0.8056 |

For comparison, the original (pre-fix) numbers from the README were AUC 0.979 (5ch) vs
0.950 (7ch), accuracy 0.903 vs 0.774 — a 12.9-point accuracy gap. After the fixes, the
gap is +5.6 points in flow's favor on accuracy, and -0.9 points on AUC (essentially
noise on a 36-video test split, 18 of them synthetic).

**Reading this carefully:** absolute AUC/accuracy also dropped for the 5ch baseline
relative to the original README (0.979 → 0.938 AUC), not just for flow. That's expected
and not a regression: the test set composition changed (Pexels moved from "synthetic"
to "real", and splits are now generator-stratified), so this run isn't directly
comparable video-for-video to the original — it's a fresh split. The meaningful
comparison is 5ch vs 7ch *within this run*, which is what changed dramatically: flow
went from clearly hurting (-2.9 AUC points, -12.9 accuracy points) to roughly
even/favorable (-0.9 AUC points, +5.6 accuracy points) on the same corrected pipeline.

This doesn't yet prove flow is a net positive — the test set is small (36 videos), so
neither direction should be treated as conclusive. But it's consistent with the
diagnosis: most of flow's original degradation looks like it came from the
preprocessing/scale-mismatch bugs, not from flow being fundamentally unsuitable as a
signal. Larger-dataset re-validation (below) is the next real test of that.

### Re-validation on the expanded dataset (16 generators)

Re-run again on 2026-07-23 after expanding the dataset (see "Dataset expansion"
below): 480 videos, 240 real / 240 synthetic across 16 generators (the original 6 from
DeepAction v1, plus 10 new ones — 15 videos each — from VidProM and GenVideo-100K).
Video-level test-split results (84 test videos):

| Model | Channels | AUC | Accuracy |
|-------|----------|-----|----------|
| ResNet18 (RGB+FFT+Res) | 5 | 0.8281 | 0.7262 |
| ResNet18 (RGB+FFT+Res+Flow) | 7 | 0.7383 | 0.5309 |

**This reverses the previous finding**: flow now hurts by -9.0 AUC points and -19.5
accuracy points — a bigger gap than even the original (pre-fix) README numbers. Report
this honestly rather than picking whichever run supports the earlier hypothesis:

- The 205-video result (flow roughly even/favorable) was likely partly noise from a
  36-video test split, as flagged above.
- But the reversal on more data, not less, also means it isn't simply "more data fixes
  it." A plausible explanation: the 10 new generators are far more heterogeneous in
  motion/resolution/style than DeepAction's set, each represented by only 15 videos.
  That's a harder generalization problem for any branch, but flow — which is sensitive
  to exact motion characteristics — may be disproportionately hurt by thin,
  high-variance per-generator coverage, relative to FFT/residual features that likely
  vary less across generators.
- Both real numbers are now on record. The honest conclusion at this point is: flow's
  degradation is not fully explained by the preprocessing/scale bugs fixed in this
  pass — something about generator diversity or per-generator sample size still hurts
  it, and that needs its own investigation before deciding flow's fate for phase 2.

### Investigating the reversal: checkpoint selection was a real confound

Digging into the 16-generator result with a per-generator accuracy breakdown (5ch vs
7ch on the test split) turned up something unrelated to generator diversity:
`train_baseline.py` had **no best-checkpoint selection** — it always saved whatever the
*last* epoch's weights were. The training logs for both models showed non-monotonic
validation AUC (a small-dataset noisy-optimization signature), and epoch 5 was not the
best epoch for either model:

```
5ch:  epoch1 0.895  epoch2 0.952  epoch3 0.888  epoch4 0.922  epoch5 0.908  (saved)
7ch:  epoch1 0.895  epoch2 0.914  epoch3 0.912  epoch4 0.857  epoch5 0.871  (saved)
```

The per-generator breakdown at last-epoch checkpoints also showed a suspicious pattern:
*every single generator* — including original DeepAction ones like RunwayML and
CogVideoX5B that scored fine in the 205-video run — got worse or flat with flow, and
the 7ch model's mean predicted score for `real` videos dropped to 0.065 (very
confidently real) while every synthetic generator's score also dropped. That's a
global bias shift, not a per-generator generalization failure, which doesn't fit a
"new generators are harder" story.

**Fix**: added best-validation-AUC checkpoint tracking to `train_baseline.py` (saves
whichever epoch scored best on validation, not just the last one). Re-running both
models and re-evaluating:

| Model | Channels | AUC | Accuracy |
|-------|----------|-----|----------|
| ResNet18 (RGB+FFT+Res), best-epoch | 5 | 0.8038 | 0.6667 |
| ResNet18 (RGB+FFT+Res+Flow), best-epoch | 7 | 0.7395 | 0.6173 |

The gap shrank substantially — from -9.0 AUC / -19.5 accuracy points (last-epoch
checkpoints) to **-6.4 AUC / -5.0 accuracy points** (best-epoch checkpoints). Checkpoint
selection explains a large fraction of the apparent reversal, but not all of it — a
real gap remains.

Re-running the per-generator breakdown on the best-epoch checkpoints shows a much more
mixed pattern than before: some new-source generators actually improved with flow
(ZeroScope, ModelScope: +0.33 accuracy each), most others got worse or stayed flat
across both old and new generators, with no clean split between "original DeepAction
generators" and "new VidProM/GenVideo generators." **With only 3 test videos per
generator, this breakdown is too small-sample to support a specific causal story** (a
single flipped video moves a generator's accuracy by 33 points) — it would take a
larger test set per generator to say anything confident about *which* generators drive
the remaining gap, let alone why.

**Where this leaves things:** the checkpoint-selection bug was a real, meaningful
confound (not specific to flow — it affects every model trained with this script) and
should stay fixed regardless of flow's fate. The remaining -6.4 AUC / -5.0 accuracy gap
is smaller than originally reported but still real, and isn't yet explained by anything
found in this codebase — it's not clearly generator-specific, and the earlier
preprocessing/scale-mismatch fixes were already applied before this dataset expansion.
Next step, if pursued: either a larger per-generator test set to get a reliable
per-generator breakdown, or literature review on how other AI-video-detection work
handles temporal/motion features across generator-diverse datasets (see below).

### fps-normalization: a source-level confound, found via literature review

Literature review (see `docs/PROVENANCE.md` for full citations) surfaced "Dataset
Biases and Shortcut Learning in Motion-Based AI-Generated Video Detection"
([arXiv:2607.00948](https://arxiv.org/html/2607.00948)), which documents motion-based
detectors commonly learning fps/resolution/duration dataset artifacts instead of
genuine "unnatural motion" signatures. Checked this against our own videos:

```
source                        fps    frames   duration
real_kinetics                 27.6    266.0    9.63s
real_pexels                    27.0    487.9   18.38s
deepaction_RunwayML            24.0    256.0   10.67s
deepaction_StableDiffusion      7.0     25.0    3.57s
vidprom (avg)                  12.5     58.7    3.42s
genvideo (avg)                  7.9     27.9    3.56s
```

Real videos run ~24-28fps; every synthetic source runs ~7-24fps, mostly clustered at
7-12fps. Since flow measures displacement across one native-frame gap, a 7fps source's
gap covers ~4x more real-world time than a 25fps source's — raw flow magnitude was
confounded with each source's frame rate, making real-vs-synthetic trivially separable
by fps alone rather than by actual motion content.

**Fix**: `compute_flow` now requires the source's native fps and scales displacement by
`(native_fps / FLOW_REFERENCE_FPS=25)`, giving every source's flow a comparable
real-world-time basis. Re-running (still on the 205-video/16-generator, 15/generator
dataset):

| Model | Channels | AUC | Accuracy |
|-------|----------|-----|----------|
| ResNet18 (RGB+FFT+Res) | 5 | 0.8287 | 0.6548 |
| ResNet18 (RGB+FFT+Res+Flow), fps-normalized | 7 | 0.7907 | 0.6914 |

Gap shrank further: -6.4 AUC / -5.0 accuracy (best-checkpoint only) → **-3.8 AUC / +3.7
accuracy** (best-checkpoint + fps-normalized flow). AUC gap roughly halved; accuracy
flipped to favor flow.

### Scaling to 75 videos/generator: the real gap, measured reliably

The 15-videos-per-generator test set (3 test videos/generator) was too small to trust
either direction confidently. Scaled the same pipeline (DeepAction + VidProM +
GenVideo-100K + Kinetics) up to 75 videos/generator — 2393 videos total (1193 real /
1200 synthetic across 16 generators), giving a 371-video test split (12
videos/generator). Same fixes applied (best-checkpoint selection, fps-normalized flow).

| Model | Channels | AUC | Accuracy |
|-------|----------|-----|----------|
| ResNet18 (RGB+FFT+Res) | 5 | 0.9551 | 0.9030 |
| ResNet18 (RGB+FFT+Res+Flow), fps-normalized | 7 | 0.9148 | 0.8524 |

**This settles the question**: the -3.8 AUC gap at 15/generator was real, not noise —
but the +3.7 accuracy-favors-flow result *was* noise (a 3-videos-per-generator test set
flips easily). With a statistically reliable test set, flow consistently hurts by
about **-4.0 AUC / -5.1 accuracy points**, even with every bug fixed so far
(preprocessing order, resize-magnitude, per-channel normalization, Pexels mislabeling,
generator-stratified splits, checkpoint selection, fps normalization, storage). Both
models' absolute scores also improved substantially with more data (5ch AUC 0.829 →
0.955) — more data helped everything, just not enough to close flow's gap.

**Conclusion**: the remaining ~4-5 point gap now looks like a property of the current
architecture/representation (early channel-concatenation fusion, raw flow field) rather
than a fixable data-quality bug. Full progression:

| Stage | 5ch AUC/Acc | 7ch AUC/Acc | Gap (AUC / Acc) |
|-------|-------------|-------------|------------------|
| Last-epoch checkpoints, 15/gen | 0.828 / 0.726 | 0.738 / 0.531 | -9.0 / -19.5 |
| + best-checkpoint, 15/gen | 0.804 / 0.667 | 0.740 / 0.617 | -6.4 / -5.0 |
| + fps-normalized flow, 15/gen | 0.829 / 0.655 | 0.791 / 0.691 | -3.8 / +3.7 |
| + scaled to 75/gen (2393 videos) | 0.955 / 0.903 | 0.915 / 0.852 | -4.0 / -5.1 |

Next step: reconsider the fusion architecture (see `docs/PROVENANCE.md` — AIGVDet's
late-fusion two-branch design, CMTA's semantic-level temporal features) or the flow
representation itself (flow residuals instead of raw displacement), rather than further
pipeline bug-hunting.

## Phase 2 decision: drop flow for now, ship the 5-channel model

Per CLAUDE.md's phase 2 framing ("decide together whether to fix the flow branch,
change how it's fused, or drop it"), decided on 2026-07-25: **ship the 5-channel
(RGB+FFT+Residual) model, `resnet18.pt`, for phase 3.** It's the strongest model
measured (AUC 0.955, Acc 0.903 at 75/generator) and the simplest for a web service —
no need to buffer/track a previous frame at inference time, one less failure mode.

This is **not** a conclusion that flow is a dead end — three options were on the table:

1. **Drop flow** (chosen for now) — ship 5ch, simplest, matches the actual data.
2. **Change the fusion mechanism** (AIGVDet-style late fusion: independent flow branch,
   combine scores at the decision level instead of early channel-concatenation into one
   shared conv1) — not yet tried.
3. **Change the flow representation** (flow residuals — deviation from expected/smoothed
   motion — instead of raw `(dx, dy)` displacement) — not yet tried.

The user wants to keep pursuing flow as a genuine performance boost, not abandon it —
options 2 and 3 are recorded as a future research track in `docs/PROVENANCE.md`, to
revisit after the web service (phase 3) is up. The flow branch's code
(`preprocessing/features.py`'s `compute_flow`/`resize_flow`, `--use-flow` flags
throughout `training/`) stays in the codebase, untouched, for that purpose — nothing
about this decision involves deleting or degrading the flow-related code, only which
checkpoint gets shipped.
