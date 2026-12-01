# Session handoff — 2026-08-04 (frontier eval + operating point)

## START HERE — state in one page

**The question phase 4 exists to answer:** does this detector work on generators it was not
trained on? The shipped 0.9551 AUC never measured that (`scripts/create_splits.py` splits *within*
each generator, so all 16 appear in train/val/test).

**The answer: yes, substantially — and the remaining problem is no longer generalization.**

| model | in-distribution | LOGO over our 16 | **17 unseen FRONTIER generators** |
|---|---|---|---|
| shipped: trained 5-channel efficientnet_b0 | 0.9625 | 0.8615 (range 0.53-0.99) | not measured |
| frozen ViT-SWAG + LR (rgb, 30 strided frames) | 0.9716 | 0.9392 (range 0.66-0.99) | — |
| **frozen ViT-SWAG + LR, `both`, 8 contiguous frames** | — | 0.9610 | **0.9549 (min 0.8614)** |

The frontier column is the one that answers the founding question — Sora, Sora 2, Kling 2.1,
Veo 2/3/3.1, Wan 2.1, Hunyuan, Mochi 1, Ray2, Seedance, Marey, Gen-3 Alpha. 5 splits, error bars
below 0.018. **But see finding 11: at a 5% false-positive rate, unwatermarked Sora 2 is caught only
49% of the time. AUC is not the deployment metric.**

**The thirteen findings that matter, each measured not assumed** (1-5 frozen-encoder and coverage
work; 6-8 Step F and probe 3, 2026-08-03; 9-13 frontier eval, operating point, calibration and compression, 2026-08-04):

1. **The generalization gap is a REPRESENTATION problem, not a missing temporal branch.** A
   logistic regression on frozen SWAG features beats the entire trained pipeline on *both* axes —
   no temporal modelling, no re-preprocessing, no architecture search.
2. **It is the pretraining data, not the freezing.** Controls: freezing alone **-1.2** (frozen
   efficientnet is *worse* than trained), ViT architecture +2.4, SWAG's ~3.6B-image pretraining
   **+6.5**. This contradicts the mechanism DeCoF and He et al. both credit.
3. **The FFT and residual channels contribute nothing cross-generator** (paired p=0.64), despite
   being the founding premise of the 5-channel design. They help in-distribution — which is why
   the shipped number looked good — and are actively harmful on Veo (+0.248 from dropping them).
4. **More training generators does not fix novel generators.** D0: coverage raised the aggregate
   0.52 -> 0.76, but the climb tracked *lineage proximity*, not count. Latte, with no relative in
   the training pool, stayed flat at chance across a 12x increase in generator count.
5. **Noise is architecture-specific, and generator identity dominates it.** Seed SD ranged
   0.29-1.65 pts depending on backbone; per-generator SD is 0.1476. Which generator you hold out
   matters ~10-50x more than which seed you use. **Always use >=3 matched seeds and compare paired
   per-seed differences.**

6. **Detectability is PAIRWISE, and coverage actively dilutes.** Step F's 16x16 transfer matrix:
   Latte's *diagonal* is **0.9735** — it was never undetectable, it is *isolated*. Pooling all 15
   other generators (0.6599) is **15.8 points worse** than its single best donor (ModelScope,
   0.8176), and Latte is the only generator whose LOGO falls below its own column mean. Transfer is
   also directional (max asymmetry 0.399) and the worst cells are *below chance* (Latte->Veo
   0.3346). **Ask of new data "does it add an isolated generator," not "how many generators."**
7. **The frame budget was starving specific generators.** Equalizing to 8 contiguous frames
   (`features_seq`) moves the LOGO mean only +1.1 pts (p=0.47) but cuts std 40% and lifts the floor
   16 points — Latte alone gains **+0.186** from preprocessing. Distinct from the 2026-08-01
   frame-count analysis, which correctly cleared a *different* question (duration as a shortcut).
8. **Inter-frame residuals carry real signal but are weaker than RGB, and fusion buys ~1 point.**
   Probe 3: diff-only 0.8570 vs rgb 0.9456 (**-8.9 pts, p=0.0003**), yet nowhere near chance
   (min 0.668). Concatenating them: **+0.96 pts, p=0.018** — but std *rises* and the floor *falls*,
   regressing exactly Veo and Latte. He et al. report **+0.96 from concatenation** too; their whole
   margin comes from *learned* CA fusion, which remains untested. The fps escape hatch was
   pre-committed and then **refuted** (high-fps delta -0.080 vs low-fps -0.091).

9. **IT WORKS ON FRONTIER GENERATORS — the question phase 4 exists to answer.** 1786 clips, 17
   unseen generators (Sora, **Sora 2**, Kling 2.1, Veo 2/3/3.1, Wan, Hunyuan, Mochi, Ray2,
   Seedance, Marey, Gen-3): **mean 0.9549, min 0.8614** over 5 splits. D1's worst fold was 0.5261.
   Both controls pass — Pika anchor bounds provenance at −0.014; the bitrate baseline shows the
   eval set *is* confounded but the model is not using it (r=0.008 with model AUC; where bitrate is
   at chance the model still scores 0.979). Watermark removal costs only 5.4 pts.
10. **Finding 8 was REVERSED out of distribution.** In-domain, fusion was +0.0096 with a worse
   floor. On frontier generators, over 5 matched splits: **+0.0185, 17/17, p=8.3e-06**, floor
   improves too. The temporal branch helps *more* the further out of distribution you go. **LOGO
   over our own 16 pointed the wrong way** — treat it as a weak proxy for "unseen frontier model."
11. **The binding constraint is now the OPERATING POINT, not generalization.** AUC 0.8614 on
   unwatermarked Sora 2 means **TPR 0.491 at 5% FPR, 0.260 at 1%**. Validation-chosen thresholds
   also overshoot (target 1% → realised 1.68% ± 1.19%). Raw scores are overconfident (ECE 0.042);
   isotonic recalibration roughly halves it. **Quote TPR at the shipped FPR, never AUC alone.**
12. **Calibration transfers only PARTLY, and the phase-4 trap is now quantified.** Isotonic cuts
   frontier ECE 0.0768 → 0.0522 (worth shipping), but that is **2.4x** the in-distribution 0.0220.
   On frontier generators the model is wrong ~12% of the time and **~60% confident when wrong**
   (unwatermarked Sora 2: wrong 28%, 68% confident when wrong). The original "false negative at
   MEDIUM confidence" was not a fluke — it is a stable property that survives calibration.
   **Ship the calibrator; do NOT display a fine-grained confidence percentage.**

**Best model:** frozen ViT-SWAG + LR, 8 contiguous frames, **`both` config** (RGB ‖ inter-frame
diff), with an isotonic calibrator. Persisted by `inference/export_frozen_artifact.py`; scorable on raw
video via `inference/predict_video_frozen.py`.

**Error bars now exist:** max per-generator SD over 5 splits is 0.0179. Every single-split number
in this file survives reseeding.

**UNCOMMITTED as of this writing:** `training/operating_point.py`, `training/calibration_check.py`, `results/operating_point/`, `results/calibration/`, and
this file's finding-9/10/11 + operating-point sections. The frontier-eval work *is* committed
(`c86af9e`). The operating-point work was left uncommitted deliberately — the user approved the
frontier commit specifically and then went to sleep, and the standing rule is that one approval
does not carry to the next commit. Nothing is lost; it just needs a "yes."

13. **Compression breaks the THRESHOLD, not the model — and that blocks shipping as configured.**
   Under re-encoding (the normal case for uploads) mean AUC falls only 3.7 pts (0.9338 → 0.8969)
   but **mean TPR at the shipped threshold falls 40 pts (0.804 → 0.400)**, because compression
   shifts the whole score distribution down and real-video FPR collapses 0.113 → 0.007. The
   bitrate confound is separately **settled** — kling/seedance/marey all *improve* once a common
   encoding profile removes it. Exception: **Sora 2 loses 12-21 AUC points**, so its frontier
   numbers were partly an encoding artefact and the honest figures are 0.65-0.80.

**The service runs `artifacts/frozen_swag_v2/`** (frozen ViT-SWAG + LR, `both` config, isotonic
calibrator, threshold 0.7959 at 5% target FPR, **inputs canonicalized to 720p/8M CBR before
scoring**), verified end-to-end over HTTP on 2026-08-22. It replaced v1, which replaced
`artifacts/resnet18_v1/`. **Finding 13 is RESOLVED as a disclosure, not a fix** — see the
2026-08-21 canonicalization section: compression lowers detection but never raises the
false-positive rate, so it misses AI video rather than falsely flagging real video, which is the
safe direction. v2 also fixed a reproducibility bug that would have shipped silently (x264
threading made 4% of clips flip verdict between two scorings of the same file).

**Immediately runnable next steps** (none of them blocking the site any more): (a) input-quality
-adaptive thresholds, to recover the 13-28 TPR points that pre-upload compression costs — the
severity curve in the 2026-08-21 section sizes this; (b) whether *learned* fusion beats
concatenation, the one untested assumption under He et al.; (c) pick the shipped FPR deliberately —
5% is a documented default, not a decision.

**Do not:** rank anything on in-distribution AUC alone (finding 3 is exactly that trap); quote the
cross-generator *mean* without its range; or assume "trained on generator X" means "reliable on X"
(OpenSora sits at 36.1% FN *inside* the training set).

**Not shipping until the user says so.** Agreed disclosure framing: per-generator measured
performance, plus an explicit statement that **performance on an unseen generator is not
predictable from these numbers** — Latte as the named example — rather than a single
"generalization metric."

**Key files:** `docs/EXPERIMENT_PLAN.md` (phase-4 plan), `docs/TEMPORAL_ARCHITECTURE_SURVEY.md`
(literature + 3-phase plan), `docs/PIPELINE.md` (phases 1-2 bug log), `docs/PROVENANCE.md`
(sources). Results JSONs are now tracked in git under `results/`.

---

## ORIENTATION FOR A NEW SESSION

### The current model, end to end

```
raw .mp4
  -> preprocessing/extract_sequences.py : plan_video() + extract_one()
     8 contiguous frames at stride round(src_fps/8), random start (pinned to seed 42 at inference)
  -> frozen ViT-B/16 SWAG (torchvision IMAGENET1K_SWAG_LINEAR_V1), no fine-tuning
     branch A: the 8 RGB frames            -> mean-pool -> 768-d
     branch B: 7 adjacent-frame diffs,     -> mean-pool -> 768-d
               clamp(10*(f[t+1]-f[t])+128, 0, 255)
  -> concatenate -> 1536-d -> logistic regression (class_weight="balanced")
  -> isotonic calibrator (fit on validation) -> confidence BAND
  -> threshold 0.6229 (chosen at 5% target FPR on real validation video) -> verdict
```

### Which script answers which question

| question | script | runtime |
|---|---|---|
| build/refresh the 8-frame data | `preprocessing/extract_sequences.py` | ~15s (resumes) |
| download the frontier eval set | `preprocessing/download_frontier_eval.py` | ~20 min |
| which training generator helps which target | `training/transfer_matrix_experiment.py` | 40s |
| do inter-frame residuals carry signal | `training/temporal_residual_probe.py` | ~15-25 min |
| does it work on unseen frontier models | `training/frontier_eval.py` | ~60 min first run |
| error bars + threshold + TPR@FPR | `training/operating_point.py` | 9s |
| does calibration transfer OOD | `training/calibration_check.py` | 8s |
| does it survive re-encoding | `training/compression_robustness.py` | ~21 min |
| build the serving artifact | `inference/export_frozen_artifact.py` | ~10s |
| score a raw video | `inference/predict_video_frozen.py` | ~2s/video |

Anything reading `results/*/features_*.npz` runs in seconds; anything touching raw video takes
minutes. **The feature caches are gitignored and are the expensive thing to rebuild** —
`results/temporal_probe/*.npz` + `results/frontier_eval/features_frontier.npz`, 109MB total,
roughly 1.5 hours of encoding. If they are missing, regenerate via `temporal_residual_probe.py`
(run both `--arm seq_rgb` and `--arm seq_diff`) then `frontier_eval.py`.

### Environment / operational

- `source /Users/kkenajj/miniconda3/etc/profile.d/conda.sh && conda activate cs229` — **not** a venv.
- Devices: `cuda > mps > cpu` everywhere. MPS works.
- **Long backgrounded jobs get killed externally sometimes.** Run in the foreground and let the
  Bash tool auto-background on timeout; those complete reliably.
- The HF token in `~/.cache/huggingface/token` is **invalid** — downloads go out anonymous and get
  429'd. `download_frontier_eval.py` retries with backoff at 2 workers, which works but is slow.
  `hf auth login` would fix it.
- Disk: ~183GB free. `data/features/` 39GB (old strided pipeline; still the source of the
  `results/frozen_probe/` caches), `data/features_seq/` 2.5GB, `data/eval_frontier/` **15GB**
  — 7.5GB of downloaded originals under `raw/` plus a 7.5GB organised *copy* under `videos/`.
  Deleting `raw/` is safe once `videos/` is built (re-running `--organize-only` would need it back).

### What is genuinely open

1. **Re-derive threshold + calibrator on transcoded data** (finding 13). Top ship-blocker.
   Ranking survives compression, so this should recover most of the 40-point TPR loss.
2. **Pick the shipped FPR deliberately.** 5% is a documented default, not a decision.
3. **Learned fusion vs concatenation** — the one untested assumption under the He et al. candidate.
   Our concatenation result reproduced their +0.96 exactly; their remaining +2.9 comes from
   channel-attention fusion, which nobody here has tried.
4. **Merge `experiment-plan` into `main`?** Never decided. `main` is 11 commits behind and still
   describes the old 5-channel model as shipped.
5. Sora 2 is the honest worst case and got worse: 0.65-0.80 AUC re-encoded, and its original
   frontier numbers were partly an encoding artefact.
6. **OPEN (2026-11-01): the v2 caches were encoded MULTITHREADED; serving encodes `-threads 1`.**
   `results/canonical/{indist,frontier}_h720_b8M*.npz` predate the x264 determinism fix (see
   "Result 5" below — "deliberately NOT rebuilt"), and `artifacts/frozen_swag_v2/`'s threshold and
   calibrator were fit on them. So "the threshold is applied at the encoding it was derived on" is
   only approximately true: same profile, different (nondeterministic) bitstream. Measured on 17
   frontier clips, one per generator folder, old cache vs deterministic re-extraction: features
   differ by max |diff| 0.14-0.40 per dimension, **median relative L2 0.068** (vs 0.105 for the
   whole pristine->canonical transcode effect), and the v2 raw score moves by median 0.003,
   **max 0.072** (ray2), 0/17 verdict flips. Result 5's "residual offset (~0.001)" holds at the
   AUC level (threading noise ~0.0005 AUC) but NOT per clip. Rebuilt `-threads 1` caches go to
   `results/canonical_t1/` (old caches kept, v2 untouched); the AUC-level check is
   `operating_point.py` on those caches vs 0.9579 / 0.8993. Whether v2 should be re-exported on
   them is undecided.
   **AUC-level check DONE (2026-11-01), passes.** Same command, same 5 seeds, same matched keys
   (`--restrict-to-cache results/temporal_probe/features_seq_rgb.npz`, kept 2389 — the reference
   reproduced bit-exactly from the old caches first). Frontier mean/min **0.9585 / 0.9024** vs
   0.9579 / 0.8993; every per-generator |delta| <= 0.0031 and below that generator's own
   across-split SD (0/33). Realised FPR at 5% target 5.97% vs 5.88%; frontier TPR@5% mean/min
   0.823 / 0.637 vs 0.825 / 0.610. 28/33 deltas are positive, but per-generator AUCs share one fit
   and one real test set per split, so that is not 33 independent signs. Result:
   `results/operating_point/operating_point_both_canonical_t1_matched.json`.

### Traps that have already bitten, do not re-learn them

- `sequence_manifest.json` labels are now correct, but **`splits/video_manifest.json` is the source
  of truth** for labels; `data/synthetic/deepaction_v1/Pexels/` holds 75 *real* clips.
- `data/eval_frontier/` is **EVAL ONLY**. Training on it destroys the only frontier measurement.
- Rapidata repos overlap and need basename dedupe; `Video_Reality_Test` repeats basenames *across*
  folders and must NOT be deduped that way (it silently deleted the watermark control once).
- Frontier eval must fit its own model — the deployable artifact is fit on data that includes the
  real videos you would score against.

---

# Detailed log

## Earlier header (2026-07-31, Step B2 complete, Step D1 in flight)

Written at a clean breakpoint (Step A and Step B of the experiment plan both done;
Step B's results are in and raise a real question the user needs to weigh in on before
Step C starts) so a fresh session can pick up with full context and no chat-history
dependency. Everything load-bearing is in git commits and `docs/`, not this file — this
is a map to that, plus operational gotchas that aren't written down anywhere else.

**Do not start Step C or Step D0 without the user's explicit go-ahead** — an explicit
instruction, not a soft preference. Step D1 (cross-generator on efficientnet_b0) *was*
signed off and is running; see the Step D1 section below.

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

**The conclusions drawn from this single-seed table were wrong — superseded by Step B2
below.** Re-running resnet18 at seed=123 swung AUC 3.3 points, and that 3.3-point spread
was recorded here as "the noise floor," a global property of the setup. Three matched
seeds per arm (Step B2) show it is not global — it is *resnet18-specific*. Judging other
arms' margins against resnet18's spread was comparing against the wrong reference
distribution, and it produced a sign error on resnet50. This table is kept as the record
of what one seed per arm looked like; **read Step B2 for the conclusions that hold.**

## Step B2 — 3 matched seeds per arm (real, logged, 2026-07-31)

User's call after seeing the Step B noise finding: replicate before ranking. Scope pruned
to the three live candidates (resnet34 was already out at -6.35 AUC, ~2x any observed
noise band; the inflated stem was set aside as a stem-init question orthogonal to
backbone choice, to be re-tested on the winner). Seeds {42, 123, 7}, matched across arms
so arm-vs-arm differences are paired. Same dataset/splits/hyperparameters as Step B.

| arch | seed 42 | seed 123 | seed 7 | mean AUC | SD | mean Acc | FN counts | ckpt |
|---|---|---|---|---|---|---|---|---|
| resnet18 | 0.9551 | 0.9221 | 0.9402 | 0.9391 | 1.65 pts | 0.8688 | 21 / 41 / 49 | 45 MB |
| resnet50 | 0.9485 | 0.9443 | 0.9429 | 0.9452 | 0.29 pts | 0.8778 | 37 / 37 / 35 | 94 MB |
| **efficientnet_b0** | **0.9667** | **0.9589** | **0.9618** | **0.9625** | 0.40 pts | **0.9102** | 25 / 23 / 22 | **16 MB** |

Paired t-tests on matched-seed AUC differences (df=2):
- efficientnet_b0 vs resnet50: **-1.72 pts, p=0.0063** — decisive
- efficientnet_b0 vs resnet18: -2.33 pts, p=0.086 — same sign 3/3, but resnet18's own
  variance is too large for significance at n=3
- resnet18 vs resnet50: p=0.55 — indistinguishable

Variance ratios (F, df 2,2, one-sided): resnet18/resnet50 = 32.3 (p=0.030);
resnet18/efficientnet_b0 = 17.4 (p=0.055); efficientnet_b0/resnet50 = 1.9 (p=0.35).

**Conclusions that hold:**
1. **efficientnet_b0 is the Step B winner.** It wins 6 of 6 matched-seed comparisons, and
   its *worst* seed (0.9589) beats resnet50's best (0.9485) and every resnet18 run
   including the lucky seed 42. It also has the lowest and tightest false-negative counts
   (22-25 vs resnet50's 35-37), trains faster than resnet50, and its checkpoint is 6x
   smaller.
2. **The noise floor is architecture-specific.** resnet18 is the unstable one (SD 1.65
   pts); resnet50 (0.29) and efficientnet_b0 (0.40) are statistically indistinguishable
   from each other and ~4-5x tighter. Do not carry a single global "noise floor" number
   into later steps — measure it per-arm, or use paired differences.
3. **Step B's resnet50 result was a sign error.** Single-seed read it as -0.66 AUC
   *below* control; across three seeds its mean is +0.61 *above* resnet18's, because
   resnet18's seed 42 was the high outlier of its own three runs.
4. Caveat on (2): an SD from n=3 is very imprecise (95% interval spans roughly half to
   six times the estimate). The defensible claim is "resnet18's instability is real and
   large, and the other two showed nothing comparable," not a precise stability ratio.
5. **All of this is still in-distribution.** efficientnet_b0 is the best model at
   classifying held-out videos from generators it trained on. Nothing here shows it
   generalizes better to an *unseen* generator — that is what D1 measures.

## Step D1 — cross-generator: DONE, and it's the most important result so far (2026-08-01)

`cross_generator_experiment.py --arch efficientnet_b0`, leave-one-generator-out, all 16
folds, EPOCHS=3. Full per-fold JSON in `results/cross_generator/folds/`, aggregate in
`results/cross_generator/results_efficientnet_b0.json`.

| held-out generator | AUC | | held-out generator | AUC |
|---|---|---|---|---|
| Latte | **0.5261** | | VideoPoet | 0.9330 |
| Veo | **0.5714** | | Text2VideoZero | 0.9630 |
| OpenSora | **0.6693** | | SEINE | 0.9669 |
| Pika | **0.7480** | | SVD | 0.9715 |
| CogVideoX5B | 0.8278 | | BDAnimateDiffLightning | 0.9734 |
| RunwayML | 0.8788 | | DynamicCrafter | 0.9832 |
| ZeroScope | 0.8947 | | VideoCrafter2 | 0.9873 |
| ModelScope | 0.8999 | | StableDiffusion | 0.9896 |

**mean 0.8615 · median 0.9165 · std 0.1476 · range 0.5261–0.9896**
**4/16 folds below 0.75 AUC. 8/16 below 0.90.**

**What this establishes — the number phase 4 was created to produce:**
1. **The in-distribution/generalization gap is real and large.** 0.9625 in-distribution
   (Step B2) vs 0.8615 mean cross-generator — a ~10-point drop on the *average*, and a
   ~44-point drop against the worst generator.
2. **The worst case is near-chance, not merely degraded.** Latte 0.5261 and Veo 0.5714 are
   close enough to 0.50 that the model's scores carry almost no information about whether
   those clips are synthetic. This is a qualitatively different failure from "a bit worse."
3. **Per-generator transfer varies enormously and continuously** (0.53 → 0.99, std 0.15).
   There is no clean "hard generator" cluster to exclude or special-case — competence is
   generator-specific across the whole range. Note this std is ~10-50x the Step B2 *seed*
   noise floors, so which generator you hold out matters far more than which seed you use.
4. **Do not quote the mean alone.** It blends near-chance and near-perfect folds into a
   number that describes neither. Report the distribution, or at minimum mean + min + the
   count below 0.75.
5. **This validates the decision not to ship.** The false negative that opened phase 4 was
   not bad luck; on a quarter of unseen generators this model is close to useless.

**Caveats that qualify the exact numbers (not the shape of the finding):** one seed per
fold; EPOCHS=3 with last-epoch weights and no val-based checkpoint selection (weaker than
the Step B2 recipe, so these are likely pessimistic vs. a tuned per-fold model); each fold
tests 75 synthetic + 397 real, so per-fold accuracy is near-meaningless (all-real scores
0.841) — AUC is the only readable metric here.

**Open follow-ups this suggests (none started, all need user go-ahead):** why Latte/Veo/
OpenSora specifically; whether resnet18/resnet50 show the *same* per-generator profile
(cheap-ish to check and would tell us whether the weakness is architectural or inherent to
the features); whether the Step D2 Kaggle set's Runway/Kling/Sora clips line up with the
RunwayML fold's 0.8788.

### Making it runnable required three changes

- **Bug fix (real, pre-existing):** the script crashed immediately with
  `NameError: name 'nn' is not defined` at `train_model()`. Step A deleted this file's
  local `get_model()` (which used `nn.Conv2d`/`nn.Linear`) and removed the now-apparently
  unused `import torch.nn as nn` with it, but `train_model()` still needs `nn` for
  `BCEWithLogitsLoss`. **So this script has been broken since Step A and nobody noticed** —
  Step A's "regression test passed exactly" covered `evaluate_videos.py` only, and this
  entry point was never executed afterward. Lesson: run every refactored entry point at
  least once, even briefly.
- **`--seed` flag added.** The script previously hardcoded seed 42. Given Step B2, an
  unseeded/unvaryable cross-generator run would produce 16 fold numbers with unknown
  error bars.
- **Per-fold resume added.** Results were only written after all 16 folds completed, and
  a full run is ~5h against an external kill that lands around ~60min (see below). Each
  fold now writes `results/cross_generator/folds/{arch}_seed{seed}_{gen}.json` as soon as
  it finishes and is skipped on restart. Fold seeds derive from a *sorted* generator
  position (not `hash()`, which Python salts per process) so a resumed run reproduces an
  uninterrupted one — necessary because `real_test` is sampled from the global RNG inside
  the loop.

**Known-broken, deliberately NOT fixed:** `training/single_generator_experiment.py:149`
has the identical missing-`nn`-import bug from the same Step A cause. Left alone per the
"flag, don't silently fix out-of-scope breakage" rule — user has not ruled on it.

**Correction (2026-08-01):** an earlier version of this file claimed this bug "blocks Step
D0." **It does not.** D0 needs a *new* script (`generator_coverage_experiment.py`) adapting
`CrossGenDataset`/`get_videos_by_generator`/`train_model`/`evaluate_model` from
`cross_generator_experiment.py` — all of which are in the file already fixed for D1.
`single_generator_experiment.py` appears in the D0 plan text only as a conceptual endpoint
of the coverage curve (train-on-1), not as a dependency. The bug is still worth fixing, but
it gates nothing currently planned.

## Ingredient probe 1 — frozen encoders: the biggest result of phase 4 (2026-08-02)

`training/frozen_encoder_probe.py` (new). Frozen encoder → per-frame features → **logistic
regression** head → video-level mean-pooled score. Same 16 leave-one-generator-out folds as D1,
same per-fold seed derivation, so the real test subsets match D1's exactly and the numbers are
directly comparable. No seed variance: lbfgs LR is deterministic.

| arm | encoder | trained? | channels | **mean AUC** | std |
|---|---|---|---|---|---|
| D1 baseline | efficientnet_b0 | **trained e2e** | 5 (RGB+FFT+Res) | 0.8615 | 0.1476 |
| control | efficientnet_b0 | frozen (ImageNet) | 3 (RGB) | **0.8497** | 0.1171 |
| control | ViT-B/16 | frozen (ImageNet) | 3 (RGB) | **0.8740** | 0.1146 |
| candidate | ViT-B/16 SWAG | frozen | 3 (RGB) | **0.9392** | **0.0797** |

### Attribution: it is the pretraining data, not the freezing

Each control changes one variable, so the +7.8 decomposes cleanly:

| step | change | Δ mean AUC |
|---|---|---|
| trained effnet -> frozen effnet | freezing alone | **-1.2** |
| frozen effnet -> frozen ViT (both ImageNet) | architecture | **+2.4** |
| frozen ViT ImageNet -> frozen ViT SWAG | pretraining scale/diversity | **+6.5** |

**~83% of the gain comes from SWAG's ~3.6B-image weakly-supervised pretraining**, not from the
ViT architecture and not at all from declining to fine-tune. Practical consequences:
- Genuine CLIP (400M-2B image-text pairs) is likely to match or beat SWAG, and is worth testing —
  but it needs `open_clip` or `transformers` installed, which this env does not have. SWAG is the
  strongest dependency-free option and already delivers most of the benefit.
- Scaling *our* training data (more generators) is a different axis from scaling the *encoder's*
  pretraining, and D0 showed the former has sharply limited returns. This suggests borrowed
  representation quality is the cheaper lever.
- Latte remains hardest even here: 0.5143 (frozen effnet) -> 0.5174 (ViT-IN1k) -> 0.6626
  (ViT-SWAG). Better representations help it but do not solve it.

**A logistic regression on frozen ViT-SWAG features beats our entire trained pipeline by 7.8 AUC
points cross-generator**, and cuts per-generator variance nearly in half.

**Where the gains land — exactly on the folds that were failing:**

| generator | D1 | frozen ViT-SWAG | Δ |
|---|---|---|---|
| Veo | 0.5714 | 0.8951 | **+32.4** |
| OpenSora | 0.6693 | 0.9647 | **+29.5** |
| Pika | 0.7480 | 0.9872 | **+23.9** |
| Latte | 0.5261 | 0.6626 | +13.7 |
| RunwayML | 0.8788 | 0.9894 | +11.1 |
| CogVideoX5B | 0.8278 | 0.9297 | +10.2 |
| BDAnimateDiffLightning | 0.9734 | 0.9399 | -3.4 |
| Text2VideoZero | 0.9630 | 0.9352 | -2.8 |
| ZeroScope | 0.8947 | 0.8727 | -2.2 |

Every catastrophic fold improved sharply; the three small regressions are all on folds already
>=0.87. **Restricted to the long-clip generators that resemble real uploads** (Veo, OpenSora,
Pika, RunwayML, VideoPoet), the mean goes **0.7601 -> 0.9641**.

### The control overturns the mechanism the literature credits

`docs/TEMPORAL_ARCHITECTURE_SURVEY.md` §5 concluded "freeze the encoder," citing He et al.'s
argument that training on fake frames overfits to generator-specific patterns. **Our data does not
support that mechanism.** Holding architecture constant (efficientnet_b0 frozen vs trained),
freezing is 1.2 points *worse*, not better. The win comes from the encoder's representation
itself — ViT architecture and/or SWAG's ~3.6B-image weakly-supervised pretraining — not from
declining to fine-tune. A third arm (`vit_b_16_in1k`, frozen ViT on plain ImageNet) is running to
split architecture from pretraining scale.

## Ingredient probe 2 — RGB-only cross-generator: the FFT/residual channels do nothing

`cross_generator_experiment.py --rgb-only` (flag added; the RGB path deliberately keeps the
*identical* frame sample set as the 5-channel run, so only channels differ). All 16 folds.

| held-out | 5-channel (D1) | RGB-only | frozen ViT-SWAG |
|---|---|---|---|
| Latte | 0.5261 | 0.4830 | **0.6626** |
| Veo | 0.5714 | 0.8198 | **0.8951** |
| OpenSora | 0.6693 | 0.6953 | **0.9647** |
| Pika | 0.7480 | 0.7236 | **0.9872** |
| CogVideoX5B | 0.8278 | 0.7455 | **0.9297** |
| RunwayML | 0.8788 | 0.9052 | **0.9894** |
| ZeroScope | **0.8947** | 0.8226 | 0.8727 |
| ModelScope | 0.8999 | 0.9141 | **0.9422** |
| VideoPoet | 0.9330 | 0.9240 | **0.9842** |
| Text2VideoZero | **0.9630** | 0.8824 | 0.9352 |
| SEINE | **0.9669** | 0.9673 | 0.9605 |
| SVD | 0.9715 | 0.9190 | **0.9932** |
| BDAnimateDiffLightning | **0.9734** | 0.9630 | 0.9399 |
| DynamicCrafter | 0.9832 | 0.9384 | **0.9967** |
| VideoCrafter2 | **0.9873** | 0.9533 | 0.9834 |
| StableDiffusion | 0.9896 | 0.9801 | **0.9903** |
| **mean** | 0.8615 | **0.8523** | **0.9392** |
| **std** | 0.1476 | 0.1293 | **0.0797** |

Paired t-tests over the 16 folds:

| comparison | mean diff | p |
|---|---|---|
| RGB-only vs 5-channel | -0.0092 | **0.64** (not significant) |
| frozen SWAG vs 5-channel | **+0.0777** | **0.017** |
| frozen SWAG vs RGB-only | **+0.0869** | **0.0015** |

**Conclusion 1: the FFT and residual channels contribute nothing to cross-generator
generalization** (p=0.64). That is the founding premise of the 5-channel design — that frequency
and residual artifacts are generator-agnostic — and it does not survive contact with unseen
generators. They do help in-distribution, which is precisely why the shipped 0.9551 looked good
and why this needed a cross-generator metric to detect.

**Conclusion 2: the frozen-encoder win is real, not a channel artifact.** Because RGB ~= 5-channel,
the +7.8 cannot be attributed to dropping channels; it holds against both baselines at p=0.017 and
p=0.0015. The confound flagged when probe 1 landed is resolved.

**Per-generator nuance worth keeping:** Veo gains +0.248 from dropping the channels alone. So the
FFT/residual features are not merely inert — on at least one modern, long-clip generator they are
*actively harmful*, presumably because their artifact signature differs from what those channels
learned on the training generators. The overall p=0.64 hides this: mean -0.009 but median -0.010
with Veo as a +0.25 outlier.

**Implication for the plan — the phase-4 gap is primarily a REPRESENTATION problem, not a missing
temporal branch.** A frozen general-purpose encoder with a *linear head* closes most of it, with
no temporal modelling, no re-preprocessing, and no architecture bake-off. Step C and the bake-off
should be re-scoped around this rather than around CNN+LSTM on the current features.

## Preprocessing fixed for the temporal branch — DONE (2026-08-03)

`preprocessing/extract_sequences.py` (new) writes **`data/features_seq/`**. `data/features/` is
untouched, so every existing result stands and nothing needs re-running.

| property | value | why |
|---|---|---|
| videos | 2390 (1119 real, 1271 synthetic) | 12 skipped, too short to supply 8 frames |
| frames per video | **exactly 8, contiguous** | fixed L means clip length cannot leak (it predicted the label at AUC 0.9466 before) |
| sampling | contiguous run at a computed stride | adjacent-frame residuals now computable — the signal He et al. and MPF-Net both need |
| stride | `round(source_fps / 8)` | time-matches the window across classes |
| window span | real median **0.93s**, synthetic **0.88s** | was ~10s vs ~2s; an fps confound already cost this project one debugging round |
| start offset | random per video, recorded in manifest | MPF-Net's answer to "artifacts occur anywhere" without leaking length |
| channels | RGB only | probe 2 showed FFT/residual add nothing cross-generator; trivially extended later |
| size | 2.5GB | vs 39GB for `data/features/` |

`data/features_seq/sequence_manifest.json` records per video: start offset, stride, source fps,
total source frames, label, and source path — so any run is reproducible.

**Choice of L=8 (~1s) over L=16 (~2s), deliberately:** a dry run showed L=16 excludes 83 videos vs
8 at L=16... precisely, L=8 skips 8 videos and L=16 skips 83. The short generators (Latte,
ModelScope) have only ~16 source frames, so L=16 would preferentially drop the generators we
already handle worst — biasing generator representation in the direction that flatters us. Revisit
L=16 if a 1s window proves too short; the script takes `--seq-len`.

**Nothing consumes this yet.** Next code needed: a sequence dataset loader (analogous to
`training/dataset_loader.py` but yielding `[T, C, H, W]` per video with one label), then the
temporal candidates ranked in `docs/TEMPORAL_ARCHITECTURE_SURVEY.md` §4 phase 3.

## Both metrics together — frozen ViT-SWAG dominates on BOTH axes (2026-08-03)

In-distribution measured on the standard 371-video test split (`splits/test_videos.txt`), same
protocol as the 0.9625 headline: fit on the train split, video-level mean-pooled score on test.
Cross-generator is the 16-fold leave-one-generator-out mean.

| model | in-distribution AUC | cross-generator AUC |
|---|---|---|
| shipped design: trained 5-channel efficientnet_b0 | 0.9625 | 0.8615 |
| frozen ViT-B/16 ImageNet + LR | 0.9010 | 0.8740 |
| frozen efficientnet_b0 ImageNet + LR | 0.9052 | 0.8497 |
| **frozen ViT-SWAG + LR** | **0.9716** | **0.9392** |

**There is no in-distribution/generalization tradeoff to manage here.** The prediction going in
was that frozen ViT-SWAG would lose in-distribution — probe 2 showed the FFT/residual channels
*do* help there — and that we would have to trade one axis against the other. That was wrong: a
logistic regression on frozen features beats the shipped design on both.

Note the ImageNet-pretrained frozen arms are clearly worse in-distribution (0.90) than the trained
model (0.9625), which is the expected pattern. SWAG's pretraining scale is what breaks it.

This makes the ship-with-disclosure plan considerably more defensible: the model being disclosed
would be better on the trained generators *and* degrade far less predictably-badly outside them
(cross-generator std 0.0797 vs 0.1476).

## Step F — the 16x16 transfer matrix: DONE, and Latte is explained (2026-08-03)

`training/transfer_matrix_experiment.py` (new). Train a logistic head on frozen ViT-SWAG features
using **one** generator's videos as the synthetic class, evaluate against **every** generator.
Ran in **37 seconds** on CPU — the cached `results/frozen_probe/features_vit_b_16_swag.npz` is what
makes an experiment that would have been ~16 training runs essentially free. Full matrix in
`results/transfer_matrix/transfer_matrix_vit_b_16_swag_seed42.json`.

Three design choices that differ from D1, all deliberate (documented in the module docstring):
**one fixed real train/test split across all 256 cells** (per-cell resampling would make columns
incomparable — the cost is that these are not 1:1 with D1's 0.8615, so the in-matrix `logo` column
is the comparison to use); **every generator split 2/3 train / 1/3 test including on the
off-diagonal**, so all 256 cells are train/test disjoint and the diagonal is honest; and
**`class_weight="balanced"`**, because training on one generator alone is ~0.2% positive frames
for Text2VideoZero (75 frames vs ~22k real).

| aggregate | AUC | meaning |
|---|---|---|
| mean diagonal | **0.9818** | train on A, test on held-out A videos |
| mean off-diagonal | **0.8379** | single-generator transfer |
| mean LOGO | **0.9342** | trained on the other 15 |
| mean all-16 | **0.9667** | in-distribution reference |

**Replication check:** mean LOGO 0.9342 here vs the frozen probe's 0.9392, under a *different*
real split and a different train/test construction. The frozen-SWAG result reproduces.

### Finding 1 — Latte is not hard. Latte is *isolated*. (Closes an open question.)

**Latte's diagonal is 0.9735.** Train on Latte and you detect Latte nearly perfectly. Every prior
result read Latte as intrinsically undetectable (0.48–0.66 across five model variants, flat across
a 12x coverage increase). It is not — the signal is there and is linearly separable in frozen SWAG
features. What Latte lacks is any generator that *shares* its signature.

The precise statement, and Latte is the only generator for which it holds:

| | best single donor | LOGO (pool all 15) | pooling gain |
|---|---|---|---|
| **Latte** | ModelScope **0.8176** | **0.6599** | **−0.1577** |
| Text2VideoZero | VideoCrafter2 0.9904 | 0.8884 | −0.1021 |
| Veo | RunwayML 0.9278 | 0.9346 | +0.0069 |
| CogVideoX5B | RunwayML 0.9048 | 0.9488 | +0.0440 |

**For Latte, pooling 15 generators is 15.8 points *worse* than picking the single right one.** It is
also the only generator whose LOGO falls *below* its own column mean (−0.0241) — i.e. training on
all 15 others is no better than training on one average generator. This extends D0's "coverage
doesn't help novel generators" to something sharper: **coverage actively dilutes.** Adding
generators that don't share the target's signature drags the decision boundary away from it.

That reframes the phase-4 failure mode. It is not "some generators are undetectable." It is
"detectability is pairwise, and our training pool has no partner for some targets."

### Finding 2 — pairwise transfer is NOT additive, and the gap is large

The Step F plan flagged non-additivity as a caveat. It is real and it is big:

| target | column mean (avg single donor) | LOGO (pooled 15) | gain from pooling |
|---|---|---|---|
| Veo | 0.6734 | 0.9346 | **+0.2612** |
| CogVideoX5B | 0.7407 | 0.9488 | **+0.2081** |
| RunwayML | 0.8346 | 0.9774 | +0.1428 |
| Latte | 0.6840 | 0.6599 | **−0.0241** |

Veo is nearly the *worst* target pairwise (lowest column mean of all 16) and one of the best under
pooling. So the matrix predicts subset performance poorly at the top end, exactly as warned —
**do not use it to estimate subset performance without verifying the chosen subsets directly.**
Its reliable use is structural: which generators are isolated, and which cluster.

### Finding 3 — transfer is strongly directional

Mean |A→B − B→A| = 0.0684, with a maximum of 0.3989 (Text2VideoZero→Veo 0.3681 vs
Veo→Text2VideoZero 0.7670). "Generator similarity" is not a symmetric relation and should not be
modelled as one.

**Anti-transfer is real:** the worst cells are *below* chance — Latte→Veo **0.3346**,
ModelScope→Veo 0.3601, Text2VideoZero→Veo 0.3681, Latte→BDAnimateDiffLightning 0.4770. Training on
the wrong single generator does not merely fail to transfer; it produces a detector that
systematically calls the target's videos real. This reproduces D0's k=1 below-chance result
(mean 0.4801) and localizes it to specific pairs.

### Finding 4 — a mutually-detecting cluster exists

SEINE / SVD / DynamicCrafter / VideoCrafter2 / Pika transfer to each other at 0.97–0.997 in both
directions (SVD→SEINE 0.9969, DynamicCrafter→SEINE 0.9923, SEINE→DynamicCrafter 0.9909). These are
five generators' worth of training data buying roughly one generator's worth of coverage — relevant
when deciding what new data is worth ingesting.

**Practical consequence for data sourcing:** the question to ask of a candidate dataset is not
"how many generators does it add" but "does it add a generator that is *isolated* in our current
matrix, or another member of the SEINE/SVD/DynamicCrafter cluster." Latte's row and column say the
frontier generators (Sora, Veo 3, Kling), which have no open-source relative, are likely to be
isolated in exactly the same way — and Latte shows that condition costs ~30 AUC points that no
amount of unrelated coverage recovers.

**Caveats.** Single seed (the LR is deterministic, but the 2/3/1/3 split is not resampled). Each
cell tests 25 synthetic videos against 397 real, so per-cell AUC is coarse — the aggregate
structure is trustworthy, individual cells much less so. Diagonal cells train on 50 videos of a
generator and test on 25 held-out videos of it, which is honest but small.

## Ingredient probe 3 — inter-frame residuals: real signal, but weaker than RGB (2026-08-03)

`training/temporal_residual_probe.py` (new). Tests the premise *shared* by both leading temporal
methods — He et al.'s prediction error and MPF-Net's decoder-Jacobian residual structure — without
building either architecture. Frozen ViT-SWAG + logistic regression + the same 16-fold LOGO and
fixed split as Step F. Two arms, because one would have been uninterpretable:

| arm | representation | mean AUC | std | min |
|---|---|---|---|---|
| Step F LOGO (reference) | 30 strided RGB frames, whole clip | 0.9342 | 0.0786 | 0.6599 |
| **seq_rgb** (control) | 8 contiguous RGB frames | **0.9456** | **0.0469** | **0.8242** |
| **seq_diff** | 7 adjacent-frame differences, alpha=10 | **0.8570** | 0.0912 | 0.6682 |

### The control was not neutral — the new preprocessing is itself a result

`seq_rgb` vs Step F: mean +1.1 pts (paired p=0.47, **not** significant), but **std falls 40%
(0.0786 -> 0.0469) and the floor rises 16 points (0.6599 -> 0.8242)**. Per this project's own rule
that the mean hides everything, the distribution is the finding.

| generator | delta | | generator | delta |
|---|---|---|---|---|
| **Latte** | **+0.1859** | | CogVideoX5B | -0.0178 |
| Text2VideoZero | +0.0851 | | RunwayML | -0.0261 |
| BDAnimateDiffLightning | +0.0445 | | SVD | -0.0336 |
| ZeroScope | +0.0332 | | **Veo** | **-0.1104** |

**Latte goes 0.6599 -> 0.8458 from a preprocessing change alone.** With Step F's 0.9735 diagonal,
Latte is now fully accounted for and should be retired as an open mystery.

**Likely mechanism, with its evidence stated honestly.** Under `EVERY_N_FRAMES = 10`,
frames-per-video tracked clip length: Text2VideoZero got **1** frame/video, Latte 2, while RunwayML
got 26, Veo 20, real 27.9. `features_seq` equalizes everyone at 8, so starved generators gained
budget and rich ones lost it. Spearman r(old frames/video, delta) = **-0.592, p=0.016**
(Pearson -0.45, p=0.081). That is moderate evidence on n=16 carried substantially by the two
extreme movers — the defensible claim is "frame budget is a large part of this," not "frame budget
explains it." The clean test would be re-running the *old* strided sampling at a fixed 8-frame
budget; not done.

**This does not contradict the 2026-08-01 frame-count analysis, it asks a different question.**
That analysis correctly cleared the model of *reading duration as a shortcut*. It never checked
whether the frame *budget* was starving specific generators of training signal. The second question
had teeth even though the first did not.

### The temporal arm: signal is real, but it is strictly worse than RGB

`seq_diff` vs `seq_rgb`, paired over 16 folds: **-8.9 points, p=0.00033, losing 14 of 16 folds.**
Only Veo (+0.0251) and DynamicCrafter (+0.0017) improve. Worst: OpenSora -0.2442,
ModelScope -0.2132, Text2VideoZero -0.1780, Latte -0.1776.

**But it is nowhere near chance** — min 0.6682, mean 0.8570. So inter-frame residuals *do* carry
substantial generator-agnostic signal, roughly comparable to the entire trained 5-channel pipeline's
0.8615 cross-generator mean. The finding is "weaker than RGB," not "uninformative."

**The pre-committed fps escape hatch is NOT supported.** MPF-Net warns its efficacy correlates with
fps, and this was flagged *before running* as the reading that would make a null ambiguous. Testing
it: high-fps generators (>=20fps, n=4) mean delta **-0.0804** vs low-fps (n=12) **-0.0913** —
essentially identical. Spearman r(median fps, delta) = 0.465, p=0.069, and that is driven by
OpenSora (24fps, -0.2442) as much as anything. Low frame rate does not explain the deficit, so this
result stands on its own rather than being an artifact of our short generators.

### Does the residual ADD to RGB? Yes — by exactly the amount He et al. report

Video-level test (mean-pool each arm to one vector per video, then fit on `rgb`, `diff`, and
`rgb||diff`; the per-frame probes cannot concatenate 8 RGB rows with 7 diff rows). Same folds and
split. Results in `results/temporal_probe/fusion_videolevel_seed42.json`.

| arm | mean AUC | std | min |
|---|---|---|---|
| rgb | 0.9514 | 0.0468 | 0.8216 |
| diff | 0.8286 | 0.0933 | 0.6550 |
| **rgb \|\| diff** | **0.9610** | 0.0540 | 0.8040 |

**+0.96 points, p=0.018, winning 14/16 folds.** Small but statistically real — the residual is not
redundant with RGB.

**Two qualifications that matter more than the mean.** First, **std rises (0.0468 -> 0.0540) and
the floor falls (0.8216 -> 0.8040)**, and the two regressions are Veo (-0.0176) and Latte (-0.0125)
— the exact generators the whole phase is about. Concatenation buys average and costs the tail.
Second, and this is the striking part: **He et al.'s own ablation reports f_glob 88.56 -> +f_local
89.52, i.e. +0.96 from concatenation** — numerically identical to what we just measured. Their
claim is that *learned channel-attention fusion* is what takes it to 92.46, a further +2.9.

**Consequence for the bake-off.** This probe reproduces the concatenation rung of He et al.'s
ablation and gets their number. It says nothing either way about the CA-fusion rung, which is where
their entire margin lives. So the honest read is: **a two-branch design is worth building only if
the learned fusion is the payoff — and that is now the single untested assumption the He et al.
candidate rests on.** Concatenation alone is a ~1-point mean gain that makes the worst folds worse,
which by this project's shipping criteria is not obviously a gain at all.

## FRONTIER-GENERATOR EVALUATION — the question phase 4 was created to answer (2026-08-04)

`training/frontier_eval.py` + `preprocessing/download_frontier_eval.py` (both new). 1786 clips
across 17 generators none of which are in training: Sora, **Sora 2**, Kling 2.1, Veo 2/3/3.1,
Wan 2.1, Hunyuan, Mochi 1, Luma Ray2, Seedance 1 Pro, Moonvalley Marey, Runway Gen-3 Alpha, Pika
2.2. Sources: Rapidata arena repos (Apache-2.0) + Video_Reality_Test Sora2 folders (MIT).
**Eval only — none of this may ever enter training.** Results in `results/frontier_eval/`.

Scored against the 397 real videos held out by Step F's split. Note this fits its own model
(`real_train` + all 16 generators) rather than loading `artifacts/frozen_swag_*`, which is fit on
*all* videos including all real ones and would make the negative class in-sample.

### Headline: the detector works on frontier generators. This is the best news of phase 4.

| config | mean | median | min |
|---|---|---|---|
| rgb | 0.9401 | 0.9592 | 0.8477 |
| **rgb + inter-frame diff** | **0.9601** | **0.9770** | **0.8586** |

For scale: D1's worst fold was **0.5261** and 4/16 were below 0.75. Here the *worst of seventeen
unseen frontier generators* is **0.8586**, and 14/17 are above 0.94.

| generator | rgb | both | | generator | rgb | both |
|---|---|---|---|---|---|---|
| sora | 0.9829 | **0.9874** | | kling-v2.1-master | 0.9501 | 0.9556 |
| pika (Rapidata) | 0.9738 | 0.9844 | | Sora2-t2v | 0.9035 | 0.9499 |
| alpha (Gen-3) | 0.9624 | 0.9843 | | marey | 0.9191 | 0.9498 |
| veo31 | 0.9649 | 0.9834 | | seedance-1-pro | 0.9098 | 0.9448 |
| pika2.2 | 0.9648 | 0.9821 | | ray2 | 0.9219 | 0.9421 |
| veo2 | 0.9645 | 0.9796 | | Sora2-it2v | 0.8727 | 0.9130 |
| mochi-1 | 0.9688 | 0.9790 | | **Sora2-it2v-nowatermark** | **0.8477** | **0.8586** |
| hunyuan | 0.9561 | 0.9786 | | wan2.1 | 0.9592 | 0.9770 |
| veo3 | 0.9601 | 0.9717 | | | | |

### CORRECTION: the fusion verdict reverses out of distribution

Probe 3 measured concatenation at **+0.0096 with a *worse* floor** over our own 16 generators, and
this file concluded that was "not obviously a gain at all" by shipping criteria. **On frontier
generators that reverses completely: +0.0200, winning 17 of 17, p=3.7e-06, and the floor improves
too** (0.8477 -> 0.8586). Biggest gains are on the hardest targets (Sora2-t2v +0.046,
Sora2-it2v +0.040, seedance +0.035).

So the temporal branch helps *more* the further out of distribution the target is — which is what
the temporal-forensics literature claims and what probe 3's in-domain result made me doubt. **The
fusion decision had to be made on frontier data; LOGO over our own generators pointed the wrong
way.** Generalize the lesson: leave-one-generator-out over 16 similar open-source generators is a
weaker proxy for "unseen frontier generator" than it looks.

### Control 1 — Pika anchor: PASSES

Rapidata ships no real videos, so frontier clips are scored against *our* Kinetics/Pexels real
class; a high AUC could reflect source-corpus provenance rather than generation artifacts. Pika is
in both sets, giving a direct measure:

| | rgb | both |
|---|---|---|
| our Pika (held-out) | 0.9958 | 0.9983 |
| Rapidata pika | 0.9738 | 0.9844 |
| **provenance shift** | **-0.0220** | **-0.0138** |

Small. Frontier numbers are interpretable. (Bounds the shift for one generator — evidence, not
proof, for the other sixteen.)

### Control 2 — bitrate baseline: the eval set IS confounded, but the model is not using it

Bitrate alone separates several generators from our real class *better than the model does*:
kling 0.9915 (model 0.9501), seedance 0.9783 (0.9098), marey 0.9728 (0.9191), Sora2-it2v 0.9523
(0.8727). Taken alone that would invalidate those folds.

**Three independent lines of evidence say the model is not reading compression anyway:**

1. **Pearson r(bitrate-AUC, model-AUC) across 17 generators = 0.008, p=0.98.** If the model were
   exploiting bitrate, generators where bitrate is more separable would score higher. There is no
   relationship whatsoever.
2. **Where bitrate is at chance, the model is still excellent:** hunyuan bitrate 0.5303 / model
   0.9786; mochi-1 bitrate 0.5486 / model 0.9790. Those two folds cannot be explained by encoding.
3. **A natural experiment inside one generator.** `Sora2-it2v` and `Sora2-it2v-wo-watermark` differ
   in watermark *and* bitrate (4.29 vs 1.23 Mbps). Bitrate-AUC collapses 0.9523 -> 0.6695 (-28
   points); the model drops only 0.9130 -> 0.8586 (**-5.4 points**). The model tracks something
   that survives when the compression signal does not.

**Confound-clean subset** (bitrate-AUC < 0.75), the most trustworthy numbers here: mochi-1 0.9790,
hunyuan 0.9786, ray2 0.9421, Sora2-it2v-nowatermark 0.8586 — **mean 0.9346**.

### Watermark control — the detector is NOT keying on watermarks

Removing the Sora 2 watermark costs **-0.0544** AUC (0.9130 -> 0.8586). Non-trivial but small; the
detector is reading generation traces, not the logo. Worth having tested — it was a live worry.

### Caveats that qualify these numbers

- **Single split, single seed.** Same gap as everything else frozen-feature-based.
- **The real class is ours**, not the datasets'. Control 1 bounds this for Pika only.
- **Sora 2 clips are narrow-domain ASMR/culinary footage** (Video_Reality_Test), not general video.
- **caught@0.5 is much worse than AUC implies** — Sora2-it2v-nowatermark is 0.8586 AUC but only
  **51.5%** caught at the default threshold. The 0.5 threshold has never been tuned
  (`evaluate_videos.py:129`), and for deployment the operating point matters more than AUC.
- The CRF-controlled re-run (transcode everything to a common bitrate) is still the clean way to
  settle the contaminated generators; the three arguments above are strong but indirect.

## Operating point + error bars — the deployment picture (2026-08-04)

`training/operating_point.py` (new). Closes two gaps at once because they are entangled: every
frozen-feature number in phase 4 came from a *single* split, and the 0.5 threshold has never been
tuned. 5 splits x 2 configs, all on cached features — **9 seconds**.

Method differences from every prior script, each deliberate: a **three-way** split (train/val/test)
because choosing a threshold on test and then evaluating it there reports an optimistically biased
operating point; the threshold is chosen on **real validation videos only**, never on frontier clips
(that would leak the thing being measured) and never on synthetic data (FPR is a property of the
real class); and results are reported as **TPR at fixed FPR**, the question a deployer actually asks.

### Result 1 — everything survives reseeding

**Max per-generator SD across 5 splits is 0.0179** (both config; 0.0243 for rgb). Frontier mean
0.9549 over 5 splits vs 0.9601 on the single seed-42 split. **No phase-4 conclusion changes.** The
single-split numbers in this file can be read as written.

### Result 2 — the fusion correction holds up

Probe 3 (in-domain) said +0.0096 with a worse floor; the frontier eval (single split) reversed it.
Across **5 matched splits**: **+0.0185, winning 17/17 frontier generators, p=8.3e-06**. Largest
gains still on the hardest targets (Sora2-t2v +0.043, Sora2-it2v +0.037, marey +0.036). The
reversal is real, not a one-split artifact. **Ship `both`, not `rgb`.**

### Result 3 — the deployment picture is much worse than AUC implies

This is the finding that matters for shipping. AUC measures ranking; a service makes a decision.

| generator | AUC | TPR@1% FPR | TPR@5% | TPR@10% |
|---|---|---|---|---|
| pika (Rapidata) | 0.9794 | 0.771 | 0.908 | 0.952 |
| sora | 0.9753 | 0.748 | 0.904 | 0.941 |
| veo31 | 0.9755 | 0.765 | 0.906 | 0.939 |
| hunyuan | 0.9716 | 0.723 | 0.877 | 0.925 |
| kling-v2.1-master | 0.9495 | 0.592 | 0.787 | 0.849 |
| seedance-1-pro | 0.9472 | 0.542 | 0.781 | 0.863 |
| Sora2-t2v | 0.9457 | 0.432 | 0.714 | 0.844 |
| ray2 | 0.9354 | 0.570 | 0.716 | 0.805 |
| Sora2-it2v | 0.9100 | 0.371 | 0.631 | 0.761 |
| **Sora2-it2v-nowatermark** | **0.8614** | **0.260** | **0.491** | **0.629** |

**At a 5% false-positive rate we catch 49% of unwatermarked Sora 2. At 1%, 26%.** Even accepting a
generous 10% FPR, it is 63%. A 0.86 AUC sounds fine and is not, once turned into a verdict.

The good generators are genuinely good — ~0.90 TPR at 5% FPR for Sora, Veo 3.1, Pika, Hunyuan,
Mochi. The spread across generators at a *fixed* operating point is far wider than the AUC spread.

### Result 4 — validation-chosen thresholds systematically overshoot

| target FPR | realised on test |
|---|---|
| 1% | **1.68% ± 1.19%** |
| 5% | **6.81% ± 1.73%** |
| 10% | 10.92% ± 2.21% |

At the tight end the realised rate is ~70% above target with a standard deviation larger than the
target itself. The threshold *values* are also unstable: the 5%-FPR threshold ranged 0.497–0.782
across the five splits. **Any shipped threshold needs a safety margin and should be re-derived on
a large real validation set, not read off one split.**

### Result 5 — calibration helps, and CORRECTS an overstatement in this file

| method | ECE | Brier |
|---|---|---|
| raw | 0.0422 ± 0.0084 | 0.0537 |
| Platt | 0.0236 ± 0.0033 | 0.0514 |
| **isotonic** | **0.0220 ± 0.0088** | 0.0526 |

Both methods roughly halve ECE. Brier barely moves, as expected — it is dominated by
discrimination, not calibration.

**Correction:** this file previously said the raw probabilities were "saturated and meaningless as
confidence," inferred from `fit_frozen_model.py` reporting train accuracy 1.0000. That inference
was wrong as stated. The 1.0000 belongs to the *deployable* artifact, which is fit on all 2389
videos; a model fit on the train split alone has ECE 0.042 on held-out data, which is moderate, not
meaningless. The honest claim is: **raw scores are usable but noticeably overconfident, and
isotonic recalibration on validation roughly halves the error.** The artifact fit on everything is
presumably worse, but that was never measured and should not be asserted.

### What this means for shipping

The binding constraint is no longer generalization — it is the operating point. Concretely:
- Ship the `both` config with an **isotonic calibrator** fit on validation.
- Pick the threshold from the TPR/FPR table above as a **product** decision, and state the realised
  FPR overshoot (Result 4) rather than the target.
- The per-generator disclosure should quote **TPR at the shipped FPR**, not AUC — the two tell very
  different stories, and users experience the former.
- Unwatermarked Sora 2 remains the honest worst case: roughly half of it gets through at a 5%
  false-positive rate.

## Does calibration TRANSFER out of distribution? Partly. (2026-08-04)

`training/calibration_check.py` (new). The operating-point run measured ECE 0.0422 raw -> 0.0220
isotonic, but **on our own 16 generators' test videos — an in-distribution number**. That is the
exact mistake this phase exists to correct, so it needed the same out-of-distribution check
everything else got. 5 splits, ~8 seconds on cached features.

### Answer: calibration still helps out of distribution, but the residual error more than doubles

Pooled, matched on **both** base rate and sample size (238 per class per group):

| | ECE raw | ECE Platt | ECE isotonic |
|---|---|---|---|
| our 16 generators | 0.0422 ± 0.0084 | 0.0236 ± 0.0033 | **0.0220 ± 0.0088** |
| **17 frontier generators** | 0.0768 ± 0.0065 | 0.0497 ± 0.0075 | **0.0522 ± 0.0069** |
| difference | +0.0346 | +0.0261 | **+0.0302** |

Two things are true at once and both matter:
- **Calibration transfers partially.** Isotonic cuts frontier ECE 0.0768 -> 0.0522, a 32%
  reduction. It is worth shipping; an in-distribution-fitted calibrator is not useless OOD.
- **It does not transfer fully.** Frontier ECE after calibration (0.0522) is **2.4x** the
  in-distribution figure (0.0220). A displayed confidence number would be meaningfully wrong on
  exactly the videos we cannot predict.

The in-distribution row reproduces `operating_point.py` exactly (0.0422/0.0236/0.0220) from
independently written code — a useful consistency check on both.

### The phase-4 trap, now quantified

**Confidence when the model is WRONG** (isotonic, using the same `abs(p-0.5)*2` definition the live
service shows a user at `inference/predict_video.py:215-230`):

| | error rate | confidence when wrong |
|---|---|---|
| our 16 | 0.0657 | 0.5314 ± 0.0881 |
| **frontier** | **0.1235** | **0.5958 ± 0.0356** |

On frontier generators the model is wrong ~12% of the time and, when wrong, displays ~60%
confidence. **That is precisely the failure that opened phase 4** — a Runway/Kling/Sora clip
returning a false negative "at MEDIUM confidence." It was never a fluke; it is a stable, measurable
property, and it survives calibration.

Worst case, unwatermarked Sora 2: **error rate 0.2763, confidence when wrong 0.6766, ECE 0.1834.**
Wrong more than a quarter of the time, and about two-thirds confident when it is.

### Method note — a design flaw found and fixed mid-analysis

The first version evaluated ECE **per generator**, balancing each generator's clips against an
equal number of real videos. Base rate was controlled; **sample size was not.** Our generators have
~15 test clips each (30 samples across 10 ECE bins ≈ 3 per bin, i.e. noise), while frontier
generators have 73-160. The group means were therefore comparing *precision*, not calibration — and
they produced a backwards result (frontier appearing better calibrated than ours after isotonic,
and Platt appearing to make in-distribution calibration worse).

The pooled comparison, matched on sample size too, reverses that cleanly. **Both are printed;
quote the POOLED block.** The per-generator block is still useful for frontier generators, which
are individually well-powered, and is where the Sora 2 numbers above come from.

Generalisable lesson, and the second time this session a metric has been distorted by an
uncontrolled nuisance variable (the first was dedupe-by-basename silently deleting the watermark
control): **when comparing a metric between two groups, check that n is matched, not just the
thing you meant to control.**

### What this means for shipping — it settles the open design question

The service should:
- **Ship the isotonic calibrator.** A 32% ECE reduction out of distribution is real.
- **Not display a fine-grained confidence percentage.** At frontier ECE 0.052 with 60% confidence
  on its own mistakes, "87% sure" is not defensible. Coarse buckets, or no number at all.
- **Quote per-generator TPR at the shipped FPR** in the disclosure, which is measured and honest,
  rather than a confidence figure, which is not.
- Treat the "performance on an unseen generator is not predictable from these numbers" statement as
  **load-bearing rather than decorative** — it is now backed by a measured 2.4x calibration
  degradation and a 60%-confident-when-wrong figure.

## Dataset balance audit + a labelling bug found in sequence_manifest.json (2026-08-04)

Prompted by the user asking whether the dataset is evenly represented. It is — at the video level,
and now at the frame level too. It was badly *not* at the frame level under the old pipeline.

| level | real | synthetic | % synthetic |
|---|---|---|---|
| videos (`splits/video_manifest.json`) | 1193 | 1200 | **50.1%** |
| frames, `data/features/` (old strided pipeline) | 33,303 | 8,673 | **20.7%** |
| frames, `data/features_seq/` (fixed 8/video, manifest labels) | 9,544 | 9,568 | **50.1%** |

**The video level was always balanced by design; the frame level was 4:1 real** because
`EVERY_N_FRAMES = 10` allocated frames proportional to clip length and real clips are far longer.
That is the frame-count confound already logged below, and it is what finding 7 fixed —
`features_seq` is balanced to within 24 frames out of ~19,000. Per generator: 75 each, except Veo
at 71 (4 clips too short to supply 8 frames).

### BUG — FIXED 2026-08-04 (no result was affected; it was a live trap for the next reader)

`data/synthetic/deepaction_v1/Pexels/` contains **75 real stock clips** — the DeepAction dataset
ships its own real class inside the synthetic tree. `preprocessing/extract_sequences.py:119`
(`walk(video_dir, label)`) assigns the label from the *top-level directory*, so all 75 are recorded
as **label 1 (synthetic)** in `data/features_seq/sequence_manifest.json`. The authoritative
`splits/video_manifest.json` has them correct (label 0, generator "real").

**Verified that no result is affected.** Every experiment joins on `load_manifest()` and takes the
label from `splits/video_manifest.json`, never from the sequence manifest — checked across
`temporal_residual_probe.py`, `transfer_matrix_experiment.py`, `frontier_eval.py`,
`export_frozen_artifact.py`, `operating_point.py`, `calibration_check.py`. Empirically confirmed: all
75 Pexels clips land in `by_gen["real"]` and zero land in any synthetic generator bucket.

**Why it still matters:** reading the label straight out of `sequence_manifest.json` is the obvious
thing for the next person to do, and it would silently poison the real class with 75 mislabelled
videos AND inflate the synthetic count to 1271. The visible symptom is that the sequence manifest
reports 1119 real / 1271 synthetic where the truth is 1193 / 1196.

**The fix (applied).** `extract_sequences.py` now has `load_true_labels()`, which reads
`splits/video_manifest.json` and uses it as the source of truth, falling back to the directory only
when a video is absent from it. That is robust to *any* future directory/label mismatch rather than
special-casing Pexels, and the run prints a `relabelled from manifest: N` line so a recurrence is
visible rather than silent. The output *path* still follows the directory tree, so existing frames
stay valid.

Two things handled while fixing it:
- **The resume path used to skip completed videos entirely**, which would have left the old wrong
  entries in the manifest — exactly the case being repaired. It now re-records metadata on resume.
- **Resumed entries carry their original `start` offset forward** from the previous manifest rather
  than drawing a fresh one. A new random offset would describe frames that are not the ones on
  disk, silently breaking the reproducibility guarantee the manifest exists to provide. Verified:
  2390/2390 offsets preserved, 0 lost.

**Verified after the fix:** 0 label disagreements (was 75); sequence manifest now reports real 1194
/ synthetic 1200 (the extra 1 is `data/features_seq/frames/real/sample`, a stray clip absent from
the authoritative manifest, which correctly falls back to its directory label). Re-ran
`operating_point.py`: frontier mean 0.9549, min 0.8614, ECE 0.0422/0.0236/0.0220 — **identical to
before the fix**, confirming empirically that no result ever depended on the bad labels.

## SERVING RE-EXPORT — the web service now runs the measured model (2026-08-04)

`inference/export_frozen_artifact.py` (new) builds `artifacts/frozen_swag_v1/`;
`web/backend/app/main.py` and `web/frontend/index.html` updated to use it.

**What was wrong:** the service loaded `artifacts/resnet18_v1/` — a **resnet18 whose
cross-generator performance was never measured at all** (D1's 0.8615 was efficientnet_b0). Its
headline 0.9551 was in-distribution. It also thresholded at a hardcoded 0.5 and displayed
`abs(score-0.5)*2` as "confidence".

**What ships now:** frozen ViT-SWAG + LR, `both` config (RGB ‖ inter-frame diff), 8 contiguous
frames — measured on 17 unseen frontier generators — plus **an isotonic calibrator and a tuned
threshold**, which the old artifact had no concept of.

| property | value |
|---|---|
| threshold | 0.6229 (chosen at a **5% target FPR** on real validation video) |
| realised FPR on held-out real video | **6.72%** (the overshoot documented above) |
| frontier detection at that threshold | mean **0.819**, min **0.546** (unwatermarked Sora 2) |
| calibrator | isotonic, fit on validation, stored as interpolation knots |

**Three deliberate design decisions, each documented in the module docstring:**

1. **The model is fit on TRAIN only, not on all data.** Fitting on everything maximises data but
   leaves the calibrator and threshold nowhere to live, and a calibrator fit on in-sample scores is
   worse than none (the model separates its own training set perfectly). Keeping train/val/test
   distinct means the manifest's numbers are the *measured* ones, not optimistic re-estimates.
2. **No pickles.** Coefficients in npz; the isotonic fit stored as its interpolation knots and
   reloaded with `np.interp`. No sklearn import at serving time, no version coupling.
3. **The UI shows a confidence BAND (high/moderate/low), not a percentage.** Calibration error
   roughly doubles out of distribution and the model is ~60% confident when wrong there, so a
   precise-looking number would overstate what is known. The raw probability is still in the API
   response for anyone who needs it; the UI deliberately does not print it.

**New `GET /api/performance` endpoint** returns the full per-generator table split by
seen/unseen, because the agreed disclosure is a *table*, not a number — the aggregate blends
near-perfect and near-coin-flip behaviour into a figure describing neither.

**Verified end-to-end in a real browser** (uvicorn + static frontend, drag-drop upload):
unwatermarked Sora 2 → "Likely AI-generated", confidence *moderate*; a Kinetics real clip →
"Likely real", confidence *high*. Both render the four measured limitations beneath the verdict.

**Consistency check that matters:** the raw-video path reproduces the cached-feature path
**exactly** — max |difference| = 0.0 over 20 Sora clips, with 17/20 flagged against the measured
0.900 TPR. So `predict_video_frozen.py` and the offline evaluation cannot silently diverge.

**`--target-fpr` is exposed as a flag, defaulting to 5%, and is a PRODUCT decision not a technical
one.** Falsely flagging real video is the more damaging error, arguing for lower; but at 1% the
detector catches only ~26% of unwatermarked Sora 2. Left visible and reversible rather than baked in.

**Not done here:** `inference/export_artifact.py` and `artifacts/resnet18_v1/` are untouched, and
`inference/predict_video.py` (the 5-channel CLI path) still exists and still works. Nothing was
deleted — the old path is simply no longer what the service loads.

## COMPRESSION ROBUSTNESS — bitrate confound settled, but the THRESHOLD does not survive (2026-08-04)

`training/compression_robustness.py` (new). 40 clips per frontier generator + 150 real test videos,
transcoded to a common profile (H.264, 360p, fixed CRF) at two levels, then re-scored. 21 minutes.
Results in `results/compression/`.

### Good news 1 — the bitrate confound is SETTLED, and the model is exonerated

Transcoding everything to one profile removes bitrate as an information channel by construction:
**mean bitrate-AUC 0.8182 -> 0.5551 (CRF28) -> 0.5275 (CRF38).**

The three generators the frontier eval flagged as bitrate-contaminated **get BETTER** once the
confound is gone:

| generator | AUC orig -> CRF28 | bitrate-AUC orig -> CRF28 |
|---|---|---|
| kling-v2.1-master | 0.9152 -> **0.9488** (+0.034) | 0.979 -> 0.606 |
| seedance-1-pro | 0.8835 -> **0.9023** (+0.019) | 0.963 -> 0.674 |
| marey | 0.9333 -> **0.9620** (+0.029) | 0.957 -> 0.562 |

The three indirect arguments made when this was first flagged (r=0.008; chance-bitrate generators
still at 0.979; the watermark pair) are now directly confirmed. **The model was never reading
compression on those generators** — if anything the encoding differences were *hurting* it.

### Good news 2 — RANKING survives compression

Mean AUC **0.9338 -> 0.9012 -> 0.8969**. A 3.7-point loss across a brutal CRF-38 re-encode, and
essentially flat between CRF 28 and 38. The representation is robust.

### THE PROBLEM — the fixed threshold does NOT survive compression

| arm | mean AUC | **mean TPR @ threshold** | real-video FPR |
|---|---|---|---|
| original | 0.9338 | **0.804** | 0.1133 |
| CRF 28 | 0.9012 | **0.629** | 0.0800 |
| CRF 38 | 0.8969 | **0.400** | 0.0067 |

**AUC falls 3.7 points while TPR at the shipped threshold falls 40 points.** Those are not the same
quantity and the gap is the whole finding: compression shifts the entire score distribution
*downward*, so a threshold chosen on uncompressed validation video becomes far too strict. The
real-video FPR collapsing 0.113 -> 0.007 is the same effect seen from the other side — the model is
not becoming more accurate, it is becoming uniformly less willing to say "AI".

Per-generator TPR at CRF 38: Sora2-it2v **0.000**, Sora2-it2v-nowatermark 0.025, Sora2-t2v 0.050,
pika 0.300. Even wan2.1, the best, drops 0.950 -> 0.700.

**This matters because re-encoding is the NORMAL case for a web service**, not an edge case —
uploads are transcoded by the platform they came from, by the browser, and by us. The honest
expectation for real traffic is closer to the CRF-28 column than the original one.

**It is fixable, and the diagnosis points at the fix:** the threshold (and calibrator) must be
derived on data matching deployment encoding, or made adaptive to the input's encoding. Because
ranking is preserved, a per-encoding threshold recovers most of the loss — this is a calibration
problem, not a representation problem.

### The one place ranking genuinely degrades: Sora 2

| generator | AUC orig | CRF28 | CRF38 | bitrate-AUC orig -> CRF38 |
|---|---|---|---|---|
| Sora2-it2v | 0.8597 | **0.6493** | 0.6508 | 0.923 -> **0.142** |
| Sora2-t2v | 0.9162 | 0.7987 | 0.7773 | 0.919 -> 0.118 |
| Sora2-it2v-nowatermark | 0.7938 | 0.6653 | 0.6583 | 0.636 -> 0.143 |

Unlike every other generator, the Sora 2 folders lose 12-21 AUC points. Their bitrate-AUC drops
*below* 0.5 after transcoding (0.14 — i.e. transcoded Sora 2 ends up at lower bitrate than
transcoded real video), which says the original Sora 2 separation was substantially an encoding
artefact. **The frontier eval's Sora 2 numbers were partly inflated; the re-encoded figures
(0.65-0.80) are the honest ones.** Sora 2 was already the worst case and it is worse than recorded.

### Caveats

- 40 clips per generator and 150 real (vs 238 in the operating-point runs), so per-generator AUC is
  coarser; the `original` arm's real FPR of 0.1133 differs from the artifact's measured 6.72% purely
  from that subsampling.
- One transcode profile family (H.264 / 360p). Real uploads vary in codec, resolution and container;
  VP9/AV1 were not tested.
- Single seed for clip selection.

## Frame-count confound: found, quantified, largely CLEARED — and Step C deferred (2026-08-01)

**The confound is real in the metadata.** `preprocessing/run_preprocessing.py:7` sets
`EVERY_N_FRAMES = 10`, so extracted frame count is a proxy for source clip duration, and
duration splits almost perfectly by class. Real: median 30 extracted frames. Eleven of
sixteen generators: median 1-3 (75 videos have exactly one frame).
**Predicting the label from frame count alone gives AUC 0.9466**, vs the trained model's
0.9625. Training frames are 79.7% real (23,290 vs 5,942) despite videos being balanced
1193/1200.

**But the model is NOT exploiting it — checked, not assumed.** Two analyses on the existing
efficientnet_b0 runs (no retraining, uses the `per_video.json` scores):
- Correlation between frame count and score *within* each class, 3 seeds: +0.026, -0.016,
  +0.142, +0.016, +0.067, -0.090. No systematic relationship.
- AUC on duration-matched videos (>=15 frames, both classes) vs full AUC: 0.9769/0.9667,
  0.9492/0.9589, 0.9563/0.9618. **Mean delta -0.002.**

**Step B2 / D1 / D0 results therefore stand.** The generator-level r=-0.466 between median
frame count and D1 AUC reflects *which* generators produce long clips, not the model reading
duration. (Caveat: only 42 synthetic videos in the duration-matched subset — wide error bars.)
The frame-level imbalance remains the most likely explanation for the FN bias seen in every
arm.

**Source-clip probe — the temporal signal exists, the stride discards it:**

| generator | source frames | fps | duration | yielded at stride 10 |
|---|---|---|---|---|
| Latte | 16 | 8 | 2.0s | 1.6 |
| ModelScope | 16 | 8 | 2.0s | 1.6 |
| SEINE | 21 | 8 | 2.7s | 2.1 |
| StableDiffusion | 25 | 7 | 3.6s | 2.5 |
| Veo | 194 | 30 | 6.5s | 19.4 |
| REAL | 292 | 29 | 10.0s | 29.2 |

Note frame rate also differs by class (7-8 fps short generators vs ~29 fps real), so
index-based sampling would compare motion at different time scales. An fps confound has
already cost this project a debugging round on the flow branch (`docs/PIPELINE.md`,
"fps-normalized flow").

### Decision (user, 2026-08-01): Step C DEFERRED, no re-preprocessing yet

Wait for the dataset-sourcing agent before touching preprocessing — if new datasets supply
long synthetic clips, the short-generator problem shrinks on its own and we avoid
preprocessing twice. **Nothing was re-extracted; `data/features/` is untouched.**

Two design points settled in that discussion, to carry into Step C when it starts:

1. **Rejected: gating the temporal branch on frame count** (e.g. low count -> CNN-only,
   high count -> fusion). The gating variable *is* the leak — routing on frame count means
   the routing decision itself carries 0.9466 AUC of label information. The CNN-only path
   would be exercised almost entirely by synthetic videos (11/16 generators at 1-3 frames;
   real videos are 98.7% >=8 frames) and learn "default synthetic"; the fusion path would
   see mostly real and learn "default real." A long Sora clip then routes to the
   real-biased path — reproducing the exact false negative that opened phase 4, via control
   flow instead of weights. General principle: a data confound about *data availability*
   cannot be fixed in the architecture, because any mechanism that adapts to availability
   encodes it. Note also that fusion *amplifies* a leaky branch rather than diluting it —
   a branch with a 0.9466 shortcut validates well, so the fusion layer weights it heavily.

2. **The two branches need different sampling, and that's fine** (user's point, correct).
   Artifacts can occur anywhere in a clip, so the *spatial* branch should keep full-video
   coverage — which it already does (every 10th frame across the whole clip, mean-pooled;
   nothing about Step C needs to change it). The *temporal* branch models frame-to-frame
   motion, so it needs fixed-length, time-matched windows or it learns time scale rather
   than incoherence. Proposed reconciliation for later: spatial keeps full-video strided
   coverage; temporal takes a *fixed number* of fixed-length windows at different offsets,
   so late-occurring temporal artifacts are still seen without letting clip length leak.

**Not settled / open for when Step C starts:** exact T and window duration; whether to
re-extract at all vs rely on new data; CNN+LSTM vs AIGVDet-style two-branch late fusion
(the decision point flagged at `docs/EXPERIMENT_PLAN.md` Step C).

## Step D0 — generator-coverage sweep: DONE (2026-08-01)

`training/generator_coverage_experiment.py` (new). Fixed held-out set of four generators
spanning D1's difficulty range (Latte 0.5261, Pika 0.7480, ModelScope 0.8999,
StableDiffusion 0.9896), never in any training subset. k in {1,2,4,8,12} drawn from the
remaining 12, 3 draws per k (1 at k=12, the only possible draw). efficientnet_b0, EPOCHS=3.
Results in `results/generator_coverage/`.

| k | n | mean AUC | spread | Latte | Pika | ModelScope | StableDiffusion |
|---|---|---|---|---|---|---|---|
| 1 | 3 | 0.5215 | 0.070 | 0.450 | 0.498 | 0.560 | 0.577 |
| 2 | 3 | 0.5594 | 0.135 | 0.349 | 0.557 | 0.505 | 0.827 |
| 4 | 3 | 0.6657 | 0.056 | 0.480 | 0.666 | 0.654 | 0.863 |
| 8 | 3 | 0.7255 | 0.038 | 0.450 | 0.657 | 0.844 | 0.950 |
| 12 | 1 | 0.7609 | — | 0.398 | 0.728 | 0.949 | 0.969 |

**k=1 to k=12 change: StableDiffusion +0.392, ModelScope +0.389, Pika +0.230, Latte -0.052.**

**The headline: the aggregate curve is misleading, and the per-generator split is the
finding.** Read only the mean column and the answer is "coverage works, keep adding
generators, 0.52 -> 0.76." Read the per-generator columns and the answer is that the climb
comes almost entirely from generators that acquire a *lineage relative* in the training
pool as k grows:

- **StableDiffusion** climbs hardest, and SVD (Stable Video Diffusion, same lineage) enters
  the pool at higher k. It already hit 0.945 back at k=2 in the one draw containing SVD.
- **ModelScope** climbs hardest after it, and its derivative **ZeroScope** appears in all
  three k=8 draws and in k=12, in none of the k<=4 draws.
- **Latte has no relative anywhere in the 12-generator pool, and it does not improve at
  all.** 0.450 at k=1, 0.398 at k=12 — flat at or below chance across a 12x increase in
  training-generator count. It never once cleared 0.58 in any of the 13 runs.

**What this means for the "expand to more generators" strategy:** more generators reliably
raise the *average* metric, and reliably do nothing for a genuinely novel generator with no
relative in the training set. Those are different claims and only the first is supported.
Since the frontier generators we actually care about (Sora, Veo, Kling, Runway Gen-3) are
precisely the ones unlikely to have a close relative in any open dataset, the coverage
strategy optimizes the number that looks good while leaving the failure mode that started
phase 4 untouched. **Expansion is worth doing, but it is not a fix, and the aggregate
cross-generator AUC should not be used to claim it is.**

**Independent corroboration of the lineage effect.** This was first seen in the family
hold-out experiment below (ZeroScope collapsing 24 points when its parent ModelScope left
training). D0 reproduced it twice more, unprompted, in a different generator pair
(StableDiffusion/SVD) and via a different mechanism (relatives *entering* training rather
than leaving). That moves it from a post-hoc observation to the most replicated finding in
this phase.

**Caveats:** k=12 is a single draw (only one possible) and is the least reliable point.
Draw-to-draw spread at k=2 was 0.135 — larger than the k=1->k=2 gap — so low-k points need
their error bars respected; this is why 3 draws per k was non-negotiable and why the
original single-draw D0 design in the plan would have produced a fictional curve. All runs
are EPOCHS=3, last-epoch weights, no val-based checkpoint selection, matching D1's recipe
rather than Step B2's stronger one.

**Notable secondary result:** at k=1 the model is at or below chance on all four held-out
generators (mean 0.4801 trained on OpenSora alone; Latte 0.3719, StableDiffusion 0.4365).
A single-generator detector does not merely fail to transfer — it learns something that
*inverts* on unseen generators.

## Family hold-out experiment (2026-08-01) — hypothesis proposed AND refuted same session

**The hypothesis (mine, post-hoc, now dead):** reading D1's results, the three
transformer/DiT generators (Latte, OpenSora, CogVideoX5B) were exactly the three hardest
held-out folds of the twelve whose architecture family is known, with the nine U-Net
latent-diffusion generators filling the entire easy end. Proposed explanation: transformer
generators are underrepresented in training (3/16), so the model never learned their
signature — which would also explain the Runway/Kling/Sora false negative, since frontier
closed models are likely transformer-based.

**The test** (`training/family_holdout_experiment.py`, new): two arms, each removing three
generators from training and scoring each held-out generator separately. Both arms use
seed 42 and consume RNG identically before sampling the real test set, so they share the
exact same 397 real test videos and the same 1771-video training-set size — the arms are
matched.

| arm | held out | D1 fold | arm AUC | change |
|---|---|---|---|---|
| A: all transformers removed | Latte | 0.5261 | 0.5347 | +0.009 |
| | OpenSora | 0.6693 | 0.7486 | +0.079 |
| | CogVideoX5B | 0.8278 | 0.9148 | +0.087 |
| | | | **mean** | **+0.058** |
| B: 3 U-Nets removed (6 remain) | ZeroScope | 0.8947 | 0.6516 | -0.243 |
| | ModelScope | 0.8999 | 0.7182 | -0.182 |
| | Text2VideoZero | 0.9630 | 0.8930 | -0.070 |
| | | | **mean** | **-0.165** |

**Result: the hypothesis is refuted.** Removing the *entire* transformer family from
training did not hurt held-out transformer detection — it slightly helped. The other two
transformer generators had been contributing ~nothing to detecting the third.
Within-transformer-family transfer is approximately zero. Meanwhile removing a third of
the U-Nets cost 16.5 points on held-out U-Nets.

**Known flaw in arm B, stated so nobody over-reads it:** the three U-Nets were chosen for
"headroom" without accounting for lineage, and **ZeroScope is a fine-tune of ModelScope**.
Holding out both removes each one's nearest neighbour. The within-arm ordering matches that
story exactly (ZeroScope -0.243, ModelScope -0.182, unrelated Text2VideoZero only -0.070).
So arm B conflates *family* with *lineage*; the defensible claim from it is
"**near-duplicate generators prop each other up**," not "family membership helps." Arm A is
the trustworthy half — no comparable lineage relationship among its three.

**Two comparisons that are NOT clean, and why the conclusion survives anyway:** the
`drop_vs_d1` column compares against D1 folds that used different per-fold real-test
subsets and different training seeds, so those magnitudes are noisy. The arm-A-vs-arm-B
comparison *is* matched, and a 22-point gap is far outside anything seed/subset noise
produced elsewhere in this project (worst observed: 3.3 pts in-distribution).

**Strategic consequence — this complicates the "just train on more generators" plan.**
Breadth per se is not what paid off here; *similarity to the target* is. Stacking more
transformer-based generators may buy much less than expected. Any expansion argument now
has to say which generators and why, not just "more."

**Consequence for D0:** it must report per-held-out-generator results, not a single
coverage curve — any curve will be dominated by whether the held-out generator happens to
have a close relative in the sampled training subset.

## Per-video score analysis (2026-08-01, enabled by the `per_video.json` change)

All 9 Step B2 checkpoints were re-evaluated to backfill per-video scores. **Every AUC
reproduced exactly**, which doubles as a regression test that the persistence change is
inert for the existing metrics.

**Finding 1 — the false negatives are mostly *different videos* every run.** Jaccard
overlap of the FN sets across an architecture's three seeds:

| arch | FN counts | wrong in all 3 | wrong in any | Jaccard |
|---|---|---|---|---|
| resnet18 | 21 / 41 / 49 | 12 | 65 | 0.185 |
| resnet50 | 37 / 37 / 35 | 13 | 64 | 0.203 |
| efficientnet_b0 | 25 / 23 / 22 | 9 | 42 | 0.214 |

Only **3 videos out of 371** are misclassified by all 9 runs. So this is not a stable set
of "hard clips" the model reliably fails — the per-video decision on synthetic content is
genuinely unstable run to run. The union of an architecture's mistakes is 1.5-3x any
single run's mistake count.

**This corrects an earlier reading in this file.** resnet50's near-identical FN *counts*
(37/37/35) were noted as evidence it was the stable architecture. That was wrong — the
counts are stable but the *identities* churn just as much as resnet18's (pairwise Jaccard
0.30-0.41). Stable error counts are not stable errors. Any future claim about model
stability needs to compare error sets, not error counts.

**Finding 2 — in-distribution per-generator error rate does NOT predict cross-generator
collapse.** Pearson r between efficientnet_b0's in-distribution FN rate per generator and
that generator's D1 held-out AUC is **-0.505** (n=16) — the right direction, but the
important part is where it breaks:

| generator | in-dist FN rate | D1 held-out AUC |
|---|---|---|
| OpenSora | 36.1% | 0.6693 |
| CogVideoX5B | 33.3% | 0.8278 |
| **Veo** | **13.9%** | **0.5714** |
| **Latte** | **13.9%** | **0.5261** |
| BDAnimateDiffLightning | 0.0% | 0.9734 |
| RunwayML | 2.8% | 0.8788 |

Latte and Veo — the two near-chance D1 folds — look completely unremarkable
in-distribution, mid-pack at 13.9%. **You cannot find the generators that will fail on
hold-out by looking at which generators the model gets wrong in-distribution.** That
closes off the cheapest imaginable shortcut for predicting generalization failure, and it
is consistent with the deeper phase-4 point: in-distribution metrics do not answer
out-of-distribution questions, even at per-generator granularity.

**Heavy caveat on Finding 2:** each generator contributes only **12 test videos**, so one
video is 8.3% and these FN rates are extremely noisy. r = -0.505 on estimates that coarse
is weak evidence. The specific Latte/Veo counterexample is the durable part (they are
mid-pack in-distribution but near-chance held out, a large gap that noise this size cannot
manufacture); the correlation coefficient itself should not be quoted as a finding.

## Other changes this session

- **`evaluate_videos.py` now persists per-video scores** to `per_video.json` alongside
  the existing `metrics.json` (whose keys are unchanged). Previously the video-level
  scores were computed and thrown away, which made paired comparisons between runs,
  non-0.5 thresholds, and "which specific videos did this run get wrong" all
  unanswerable without re-running inference. `evaluate_video_level()` now also returns
  video ids (6-tuple instead of 5); both callers are internal to that file.
- **Finding worth acting on, not yet acted on:** the threshold is hardcoded at 0.5
  (`evaluate_videos.py:129`) and never tuned on val. Across resnet18's three seeds, FP
  and FN move in *opposite* directions (FP 15/14/6 against FN 21/41/49) — seeds 123 and 7
  have identical accuracy (both exactly 55 errors) with completely different error
  composition. That is runs landing at different operating points on a similar ROC curve,
  not different discriminative power. Accuracy@0.5 is therefore a noisier ranking metric
  than AUC and inflates the apparent noise floor. Every arm is also strongly FN-biased —
  the same failure mode phase 4 exists to fix.

## Immediate next step

**D1 is done — read its section above first.** The headline: 0.8615 mean cross-generator
AUC vs 0.9625 in-distribution, with 4 of 16 generators below 0.75 and two essentially at
chance. That is the generalization number phase 4 existed to produce, and it confirms the
model should not ship.

The natural next question is *what to do about it*, and D1 doesn't answer that on its own.
The three live options, none started:
- **Step C / architecture** — if the ceiling is representational, temporal modelling
  (CNN+LSTM, or the AIGVDet/CMTA candidates in `docs/PROVENANCE.md:48-67`) is the lever.
  D1's result is consistent with this but doesn't isolate it.
- **Step D0 / data composition** — does more *generator coverage* fix it? Blocked on the
  `single_generator_experiment.py` bug and the two-variance-sources design problem.
- **Diagnose the failures directly** — run the same 16 folds on resnet18/resnet50 and
  compare per-generator profiles. If all three architectures fail on Latte/Veo/OpenSora,
  the weakness is in the 5-channel feature representation, not the backbone, which would
  point hard at Step C and cheaply rule out "just pick a better backbone." This is the
  option I'd argue for first: it's the same harness already working, and it discriminates
  between the other two hypotheses rather than assuming one.

**Still gated on explicit user go-ahead — do not start:** Step C (temporal CNN+LSTM) or
Step D0 (generator-diversity sweep). Note that Step C's own precondition in
`docs/EXPERIMENT_PLAN.md` is stated in terms of *cross-generator* performance, so it was
never evaluable from Step B alone; D1's result is what actually informs it. Step D0
additionally needs the `single_generator_experiment.py` bug fixed and its two-stacked-
variance-sources design problem resolved first.

**Decisions still open (asked, not answered):**
- Whether to fix `single_generator_experiment.py`'s missing `nn` import.
- Whether to adopt a val-tuned threshold instead of the hardcoded 0.5.

**Uncommitted** (gitignored `results/checkpoints/*`, `results/video_eval/*`,
`results/cross_generator/*` don't need committing; source files do):
- `training/cross_generator_experiment.py` — `nn` import fix, `--seed`, per-fold resume
- `training/evaluate_videos.py` — per-video score persistence
- `HANDOFF.md`, `docs/EXPERIMENT_PLAN.md` — this session's corrections
- (also dirty, unrelated noise: `.DS_Store`; `splits/` is still untracked as before)

Note: the previous version of this file listed `training/train_baseline.py` and
`training/generate_ablation_table.py` as uncommitted. **That was stale** — both were in
fact committed in `3708ff7`. Verified with `git show HEAD:...`. Worth remembering that
this file's own claims need checking against git rather than trusting.

Left uncommitted intentionally: commits need explicit per-action approval, and the user
went to bed having approved everything *except* the commit itself.

## INPUT CANONICALIZATION — the compression ship-blocker, partly solved and partly REFUTED (2026-08-21)

Finding 13 said a fixed threshold does not survive re-encoding: mean AUC falls 3.7 points but TPR
at the shipped threshold falls **40**, because compression shifts the whole score distribution down.
The fix attempted here: **transcode every input to one fixed profile before scoring**, and derive
the threshold and calibrator on validation video passed through the identical transcode, so
train-time and serve-time encoding match by construction.

Rejected alternative, for the record: simply re-deriving the threshold on transcoded data fails in
the mirror direction. Compression pushes scores down, so a threshold fitted on compressed real video
sits lower; feed it a pristine upload and the FPR rises above target — the false-accusation
direction, which this project has repeatedly called the more damaging error.

### Result 1 — the canonical profile had to be MEASURED, and CBR beat CRF on every axis

New `preprocessing/extract_canonical_features.py`; `--profiles H:CRF` / `H:bRATE` and `--pre-mangle`
added to `training/compression_robustness.py`. Six profiles, 40 clips/generator + 150 real:

| profile | mean AUC | min AUC | mean bitrate-AUC | max bitrate-AUC | s/clip |
|---|---|---|---|---|---|
| untranscoded | 0.9338 | 0.7938 | 0.8182 | 0.9792 | — |
| 360p / CRF 28 | 0.9012 | 0.6493 | 0.5551 | 0.7763 | 0.18 |
| 480p / CRF 23 | 0.9098 | 0.7480 | 0.5825 | 0.7905 | 0.21 |
| 720p / CRF 23 | 0.9109 | 0.7623 | 0.5820 | 0.8072 | 0.30 |
| 720p / 2M CBR | 0.9137 | 0.8140 | 0.3604 | 0.5167 | 0.31 |
| 720p / 4M CBR | 0.9263 | 0.8403 | 0.4114 | 0.5818 | 0.33 |
| **720p / 8M CBR** | **0.9330** | **0.8430** | 0.4246 | 0.6100 | 0.36 |

**Two things here were not assumed going in and are worth keeping.**

1. **CRF cannot remove the bitrate channel; CBR can.** A pre-committed gate said bitrate-AUC must
   collapse toward 0.5 *on every generator*. Under all three CRF profiles the mean fell to ~0.58 but
   the **max stayed at 0.79–0.81** — the gate failed. CRF holds *quality* constant, so a complex clip
   still emits more bits and content complexity keeps leaking into bitrate. CBR pins the rate and
   drops the max to 0.52–0.61.
2. **CRF transcoding INTRODUCED a new confound in the opposite direction.** Sora 2 content is cheap
   to encode, so at fixed quality it landed at *lower* bitrate than transcoded real video
   (bitrate-AUC 0.12–0.15, far below chance) and its AUC was actively depressed. This is why the
   360p/CRF28 numbers in finding 13 read Sora 2 at 0.65–0.80: **part of that was an artefact of the
   CRF transcode itself, not of Sora 2.** Under CBR the same clips sit at 0.82–0.93.

Consequence: the expected price of canonicalization (~3.3 AUC points, inferred from the CRF28 column)
was **wrong**. At 720p/8M CBR the mean cost is **0.08 points** and the worst-generator AUC is
**4.9 points better** than untranscoded. Canonicalization is close to free — measured, not assumed.

Noise indicator: 720p/4M appears in two independent runs at 0.9260/0.8398 and 0.9263/0.8403, so
x264 threading nondeterminism is worth ~0.0005 AUC. Differences below ~0.001 are not real.

### Result 2 — on matched pristine input, canonicalization improves every deployment metric

`operating_point.py` gained `--rgb-cache` / `--diff-cache` / `--frontier-cache` /
`--restrict-to-cache`; `calibration_check.py` the same cache flags. 5 splits, both config.

**Matched-n matters here and nearly bit us.** The canonical extraction produced 2393 usable videos
against the pristine caches' 2389: the transcode *repaired four Veo clips the original extraction
had failed to decode*. Comparing without intersecting key sets would have changed the encoding AND
added clips to one of the historically hard generators. `--restrict-to-cache` exists for this.

| metric (5 splits, matched keys) | pristine | canonical 720p/8M CBR |
|---|---|---|
| frontier mean AUC | 0.9549 | **0.9579** |
| frontier **min** AUC | 0.8614 | **0.8993** |
| max per-generator SD | 0.0179 | 0.0171 |
| realised FPR at 5% target | 6.81% ± 1.73 | **5.88% ± 1.93** |
| realised FPR at 1% target | 1.68% ± 1.19 | 1.60% ± 0.90 |
| TPR@5%, Sora2-it2v-nowatermark | 0.491 | **0.610** |
| TPR@5%, Sora2-it2v | 0.631 | **0.693** |
| TPR@5%, Sora2-t2v | 0.714 | **0.790** |
| ECE isotonic (in-distribution) | 0.0220 | 0.0234 |

Unrestricted (all 2393, what a shipped artifact would use): frontier mean 0.9555, min 0.8937,
max sd 0.0179, ECE isotonic 0.0259 — very slightly worse than the matched numbers, from the 4 Veo
clips. **Calibration is unchanged within noise; the gains are in discrimination and in the floor.**

### Result 3 — THE CONTROL REFUTES canonicalization as a fix for the actual ship-blocker

The plan's original control was "transcode the canonical clips a second time". **That was the wrong
control.** A real upload is not pristine-then-canon-twice; it has *already been mangled by the
platform it came from* before we ever see it. So the test that can actually falsify the approach is
**mangle → canon**, compared against **canon** alone. Implemented as `--pre-mangle`.

| arm | mean AUC | min AUC | **mean TPR@thr** | real FPR |
|---|---|---|---|---|
| pristine in, no canon | 0.9331 | 0.7805 | 0.7426 | 0.0600 |
| pristine in, canon | 0.9321 | 0.8228 | **0.7574** | 0.0667 |
| mangled (360p/CRF28) in, no canon | 0.8842 | 0.6222 | 0.4824 | 0.0267 |
| **mangled in, canon** | 0.8836 | 0.6408 | **0.4794** | 0.0267 |

**Canonicalizing already-degraded input recovers essentially nothing** — 0.4824 → 0.4794 mean TPR.
Against the pristine-input canon arm it is **−27.8 points with 0 of 17 generators improving**
(worst: pika −0.625, Sora2-it2v −0.600). Real-video FPR collapses 0.0667 → 0.0267, the same downward
distribution shift as finding 13, seen from the real-class side.

**The mechanism, obvious in hindsight:** re-encoding normalizes the *container*, but it cannot
restore detail the platform's compression already destroyed. **Encoding history is not absorbable.**
Only the encoding we ourselves add is under our control.

**What this does and does not kill.**
- It does **not** kill canonicalization: Result 2's gains are real and independent, and the bitrate
  confound is now genuinely settled (max bitrate-AUC 0.98 → 0.62). Keep it.
- It **does** kill it as *the* answer to finding 13. The score distribution depends on input quality,
  which is not controllable, so a threshold derived at any single quality level is wrong at the others.

**Severity caveat:** the mangle here is 360p/CRF28, the *aggressive* stress setting. Realistic
platform re-encodes are milder, so −27.8 is a worst case, not the expected case. A severity sweep
(720p/CRF23, 720p/CRF28, 480p/CRF28) is what sizes the real problem and decides between a single
mixed-quality threshold and an input-quality-adaptive threshold bank.

### Verification that ran clean

- Fresh extraction with no transcode reproduces the pristine caches at **max |diff| = 0.0** across
  real and four synthetic generators — so the existing `results/temporal_probe/` caches ARE the
  matched control, and no separate control extraction was needed.
- `predict_video_frozen.py` v1 raw-video path still matches the cached-feature path at
  **max |diff| = 0.0** after the canonicalization refactor.
- `operating_point.py` with default caches still reproduces every recorded number exactly
  (frontier mean 0.9549 / min 0.8614 / max sd 0.0179; ECE 0.0422 → 0.0220; realised FPR
  1.68 / 6.81 / 10.92%). The cache-override edits are inert.

### Result 4 — the severity curve, and why this is a DISCLOSURE not a ship-blocker

`--pre-mangle` at four levels, each followed by canonicalization, against the pristine→canon
reference (mean TPR 0.7574, real FPR 0.0667):

| input condition | mean AUC | mean TPR | ΔTPR | **real FPR** |
|---|---|---|---|---|
| pristine → canon | 0.9321 | 0.7574 | — | 0.0667 |
| 720p/CRF23 → canon | 0.9020 | 0.6294 | −0.128 | 0.0733 |
| 720p/CRF28 → canon | 0.8847 | 0.5544 | −0.203 | 0.0467 |
| 480p/CRF28 → canon | 0.8927 | 0.5103 | −0.247 | 0.0333 |
| 360p/CRF28 → canon | 0.8836 | 0.4794 | −0.278 | 0.0267 |

**There is no safe zone** — even a high-quality re-encode costs 12.8 TPR points, rising to 27.8.

**But the FPR column is the one that decides shipping.** It never rises above target; across every
level it sits at 0.027–0.073 and mostly *undershoots*. **Compression makes the detector conservative,
not dangerous: it misses AI video rather than falsely flagging real video.** Since this project's
stated position is that false accusation is the more damaging error, the degradation is in the safe
direction, and it is therefore a **disclosable limitation, not a ship-blocker** — the same treatment
already agreed for per-generator variation. It is now limitation #5 in the artifact manifest.

This supersedes finding 13's "blocks shipping as configured".

### Result 5 — canonicalization introduced a reproducibility BUG, now fixed

**x264 frame-threading is nondeterministic.** The same file encoded three times gave three different
md5s, so the same upload scored differently each time: measured spread 0.026 on a borderline clip and
**4% of clips (2/50) flipped verdict between two scorings**. This was introduced by canonicalization
itself and would have shipped silently.

Neither `-x264-params sliced-threads=1` nor `deterministic=1` fixed it. Only **`-threads 1`** did
(bit-exact over three runs). Cost 1.92 s/clip vs 0.37 multithreaded.

**`-preset ultrafast` was tried to buy the speed back (0.55 s/clip) and REJECTED on measurement:** it
holds the CBR target less tightly, so bitrate variance returns (**max bitrate-AUC 0.62 → 0.90**) and
mean AUC drops 1.3 points. The preset is not a free performance knob — it changes how well the rate
is pinned, which is the entire mechanism canonicalization depends on.

**After the fix: max |delta| = 0.0 and 0/40 verdict flips**, at 2.08 s per score end to end.

The caches were built multithreaded and were deliberately NOT rebuilt: making *serving* deterministic
does not require bit-identical caches, and the residual offset (~0.001) is two orders of magnitude
below the threshold's own across-split uncertainty (the 5%-FPR threshold ranged 0.497–0.782).

### WHAT SHIPS

`artifacts/frozen_swag_v2/`, served by `web/backend/app/main.py` (updated from v1), verified
end-to-end over HTTP: unwatermarked Sora 2 → "AI-generated"/high, real Kinetics clip → "real"/high.

| | v1 (pristine-threshold) | **v2 (canonical)** |
|---|---|---|
| realised FPR on held-out real | 6.72% | **4.62%** |
| frontier TPR mean / min | 0.819 / 0.546 | 0.781 / **0.608** |
| frontier AUC mean / min (5 splits) | 0.9549 / 0.8614 | 0.9579 / **0.8993** |
| same file, same answer twice | yes | yes (after the `-threads 1` fix) |
| bitrate confound (max bitrate-AUC) | 0.9792 | **0.6235** |
| limitations disclosed | 4 | 6 |

v2 trades 3.8 points of mean TPR for **+6.2 on the worst generator**, a 2.1-point lower false-positive
rate, and a settled bitrate confound. Per this project's rule against quoting the mean alone, that is
the right trade.

**Still genuinely open** (none blocking the site): whether to add input-quality-adaptive thresholds
to recover the compressed-upload TPR; learned fusion vs concatenation; the choice of 5% as the
shipped FPR.
