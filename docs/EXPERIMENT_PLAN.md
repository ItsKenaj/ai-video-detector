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

### Result: DONE, but one seed per arm was not enough (see Step B2)

Running the control twice was the right instinct and it *did* catch a large noise floor — but
the way that number was then used was wrong. The 3.3-point resnet18 spread was treated as a
global property of the setup and every other arm's margin was judged against it. It is not
global: it is resnet18's. Judging arm B's margin against arm A's variance is the wrong reference
distribution. **The correct comparison is the paired per-seed difference between arms**, which
requires the same seed set on every arm.

**Amendment to this step's method, for reuse in D0/D1 and anywhere else:** run ≥3 *matched*
seeds per arm and compare paired differences. Do not carry a single global "noise floor" number
between architectures. Also prefer AUC over accuracy@0.5 for ranking — the hardcoded threshold
(`evaluate_videos.py:129`) makes accuracy the noisier metric (FP and FN slide in opposite
directions across seeds), and it inflates the apparent floor.

## Step B2 — 3 matched seeds per arm (DONE)

Pruned to `resnet18` / `resnet50` / `efficientnet_b0` (resnet34 was already out at -6.35 AUC;
the inflated stem is a stem-init question orthogonal to backbone choice, to be re-tested on the
winner). Seeds {42, 123, 7}, matched. Full table and statistics in `HANDOFF.md`.

**Winner: `efficientnet_b0`** — mean AUC 0.9625 (SD 0.40 pts) vs resnet50's 0.9452 (0.29) and
resnet18's 0.9391 (1.65). Wins 6/6 matched-seed comparisons; its worst seed beats the others'
best. Paired t vs resnet50: -1.72 pts, p=0.0063. Also the lowest false-negative counts (22-25),
faster than resnet50, and a 16MB checkpoint vs 94MB.

Two corrections this forces on the rest of the plan:
- **resnet50 was a sign error under one seed** (read as -0.66 below control; actually +0.61
  above across three seeds, because resnet18's seed 42 was its own high outlier).
- **Step D0's "single winning architecture" assumption (below) now holds** — there is a clear
  winner. It would not have held on the single-seed table.

Still in-distribution. Nothing here speaks to unseen-generator performance; that is D1.

## Step F — proposed: per-generator training-composition experiment (NOT STARTED)

User's proposal (2026-08-03): "a comprehensive experiment testing which combination of training
data leads to the best performance on each generator."

**Assessment: right question, but exhaustive search is the wrong shape and is unnecessary.**
There are 2^16 training subsets; even sampling them is expensive, and D0 already showed the
dominant structure is *pairwise lineage proximity* rather than a combinatorial interaction.

**The efficient form is a 16x16 transfer matrix:** train on generator A alone, evaluate on every
generator B. That directly answers "which training data helps which target" and gives the building
blocks from which any subset's expected performance can be estimated, without enumerating subsets.

**With frozen features this is nearly free.** `results/frozen_probe/features_*.npz` are already
cached, so each cell is a logistic-regression fit measured in seconds — the whole 16x16 matrix runs
in minutes on CPU, versus ~16 training runs (many hours) the old way. This is a concrete payoff
from the frozen-encoder result beyond raw accuracy.

Caveat to state when reporting it: pairwise transfer does not capture non-additive interactions
(A+B jointly beating what A and B predict separately). It is the correct first-order structure —
and D0's evidence is that the dominant effect *is* pairwise — but a handful of the best predicted
subsets should be verified directly before any of it is acted on.

### RESULT (DONE, 2026-08-03, `training/transfer_matrix_experiment.py`, 37s on CPU)

mean diagonal **0.9818** · mean off-diagonal **0.8379** · mean LOGO **0.9342** · mean all-16
**0.9667**. The LOGO mean reproduces the frozen probe's 0.9392 under a different real split.
Full tables and the four findings in `HANDOFF.md`.

**The headline: Latte is explained.** Its diagonal is **0.9735** — train on Latte, detect Latte.
It was never undetectable; it is *isolated*. It is the only generator where pooling all 15 others
(0.6599) is worse than its best single donor (ModelScope, 0.8176) — **−15.8 points** — and the
only one whose LOGO falls below its own column mean. **Coverage does not merely fail to help a
novel generator; it actively dilutes.**

**The caveat above was correct and is now quantified.** Veo has the lowest column mean of all 16
(0.6734) and one of the strongest LOGO scores (0.9346) — a +26.1-point non-additive gain. So the
matrix must not be used to estimate subset performance at the top end. Its reliable use is
structural: identifying isolated generators versus clusters. Transfer is also strongly directional
(mean |A→B − B→A| = 0.068, max 0.399) and the worst cells are *below chance*
(Latte→Veo 0.3346) — training on the wrong single generator inverts.

**Consequence for data sourcing (Step D2 / new datasets):** the question to ask of a candidate
dataset is not "how many generators does it add" but "does it add an *isolated* generator, or
another member of the SEINE/SVD/DynamicCrafter/VideoCrafter2/Pika cluster" — five generators that
transfer to each other at 0.97–0.997 and therefore buy roughly one generator's worth of coverage.

## Step C — temporal architecture (CNN+LSTM)

Bigger lift: needs a new dataset path yielding frame *sequences* rather than the independent-frame
sampling in `training/dataset_loader.py:146-217`, and video-level loss instead of frame-level.
Do not start until B's results are in — if B shows backbone choice barely moves cross-generator
performance, that's evidence the ceiling is representational, which *strengthens* the case for C
(and for the `docs/PROVENANCE.md:48-67` candidates: AIGVDet late fusion, CMTA).

**Ordering correction: this step is numbered before D but must run after D1.** Its own
precondition above is phrased in terms of *cross-generator* performance, and Step B only ever
produced in-distribution numbers — so the gate was never evaluable from B alone. D1 is what
supplies the evidence that decides whether C is worth its (large) cost. Numbering here is not
execution order; the real order is A → B → B2 → D1 → (C or D0, informed by D1).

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

### RESULT (DONE, efficientnet_b0, 13 runs) — coverage helps the average, not the failures

Fixed held-out set (Latte, Pika, ModelScope, StableDiffusion), k in {1,2,4,8,12}, 3 draws per k.
Mean held-out AUC: **0.5215 (k=1) -> 0.5594 -> 0.6657 -> 0.7255 -> 0.7609 (k=12)**.

Taken alone that curve endorses "train on more generators." The per-generator split does not:
**StableDiffusion +0.392, ModelScope +0.389, Pika +0.230, Latte -0.052** from k=1 to k=12.
The climb tracks whether a held-out generator gains a *lineage relative* in the training pool
(SVD for StableDiffusion; ZeroScope for ModelScope, present in all k>=8 draws and no k<=4 draw).
Latte has no relative in the pool and is flat at chance across a 12x increase in generator count,
never clearing 0.58 in any of the 13 runs.

**Conclusion: generator coverage raises the aggregate metric and does nothing for a genuinely
novel generator.** Since the generators that matter commercially (Sora, Veo, Kling, Runway Gen-3)
are the least likely to have close relatives in open datasets, data expansion is worth doing but
must not be sold as a fix for the phase-4 failure mode. Report per-generator, never the mean alone.

This also retires the k-sweep's original framing: the interesting variable turned out to be
*lineage proximity between training and target*, not generator count. A future version of this
experiment should sweep proximity directly rather than k.

**Blockers / design fixes before this is worth any compute:**
1. ~~`single_generator_experiment.py` is broken and D0 depends on it.~~ **Retracted** — that
   script is only a conceptual endpoint here, not a dependency. The new
   `generator_coverage_experiment.py` adapts `CrossGenDataset`/`get_videos_by_generator`/
   `train_model`/`evaluate_model` from `cross_generator_experiment.py`, which was fixed and made
   resumable during D1. (`single_generator_experiment.py:149` *is* still broken — missing `nn`
   import — but it gates nothing currently planned.)
2. **The design has two stacked variance sources, not one.** "Randomly sample k training
   generators" varies by seed *and* by which generators got drawn, and generator-choice variance
   is probably the larger of the two. As written, the k = {1,2,4,8,15} curve could be pure noise.
   It needs multiple generator draws per k *and* multiple seeds per draw — which multiplies the
   cost substantially and should be re-sized before committing. Step B2 established the seed
   half of this empirically; the generator-draw half is still unmeasured.

## Step D — generalization validation (the metric that actually matters)

**D1. Cross-generator, in-repo.** Re-run `training/cross_generator_experiment.py --arch X` for the
top 2-3 candidates from B. This is the primary ranking signal.

### RESULT (DONE, efficientnet_b0, 16/16 folds)

**mean 0.8615 · median 0.9165 · std 0.1476 · range 0.5261–0.9896. 4/16 folds below 0.75 AUC.**
Worst: Latte 0.5261, Veo 0.5714, OpenSora 0.6693, Pika 0.7480. Best: StableDiffusion 0.9896,
VideoCrafter2 0.9873, DynamicCrafter 0.9832. Full table in `HANDOFF.md`; per-fold JSON in
`results/cross_generator/folds/`.

Against Step B2's 0.9625 in-distribution, that is a ~10-point drop on average and near-chance
performance on two of sixteen generators. **This is the number this plan was written to produce,
and it says the model does not generalize well enough to ship.** It also retroactively explains
the Runway/Kling/Sora false negative that triggered phase 4 — not a fluke, but the expected
behaviour on a quarter of unseen generators.

Two methodological notes for anyone reading these numbers:
- **The per-generator std (0.1476) is ~10-50x the Step B2 seed noise floors (0.29-1.65 pts).**
  Which generator is held out matters vastly more than which seed is used. Any future
  cross-generator comparison must control for generator identity before seed.
- **Per-fold accuracy is near-meaningless** — each fold tests 75 synthetic against 397 real, so
  predicting "all real" scores 0.841. Only AUC is readable. (This is a pre-existing property of
  the script's test-set construction, not something introduced here.)

*Three changes were needed to make this script runnable at all* — details in `HANDOFF.md`:
- **It was broken.** `NameError: name 'nn' is not defined` — Step A removed the `nn` import along
  with this file's local `get_model()`, but `train_model()` still needs it for the loss. The
  script had not been executed since the refactor, so the break went unnoticed; Step A's
  regression test only covered `evaluate_videos.py`.
- **`--seed` added** (was hardcoded to 42). Given Step B2, per-fold numbers from a single
  unvaryable seed would have unknown error bars.
- **Per-fold resume added.** Results were written only after all 16 folds; a ~5h run against this
  machine's ~60min external kill would never have completed. Folds now persist individually and
  are skipped on restart, with fold seeds derived from sorted generator position (not `hash()`,
  which Python salts per process) so resumed runs reproduce uninterrupted ones.

Note the metric asymmetry when reading the result: D1 folds hold out ~75 synthetic videos each,
far smaller than the 371-video test split, so per-fold noise is likely *worse* than the Step B2
floors. Trust the 16-fold mean well before any individual fold.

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
