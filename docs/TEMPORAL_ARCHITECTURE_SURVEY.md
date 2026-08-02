# How other synthetic-video detectors handle the temporal branch

Literature review done 2026-08-02, ahead of Step C (`docs/EXPERIMENT_PLAN.md`). Scope is
deliberately narrower than `docs/PROVENANCE.md`: that file logs *what we drew on* across the
whole project, this one goes deep on one question — **what temporal architecture do other
groups actually use, and does it buy cross-generator generalization?**

Overlaps with PROVENANCE (AIGVDet, CMTA, NSG-VD are logged there) are summarized rather than
repeated. Everything below is from papers actually fetched and read unless explicitly marked
otherwise; a "could not verify" section at the bottom lists what didn't extract.

---

## 1. The central finding, and it is not the one we expected

The strongest result in this literature is **negative**, and it lands directly on the
architecture we were about to build.

**Spatial-artifact detectors collapse to chance on unseen generators.** DeCoF
([arXiv:2402.02085](https://arxiv.org/abs/2402.02085)) ran a probe: train a detector on
*repeated single frames* (destroying all temporal information, leaving only spatial artifacts).
It scores **~86% accuracy on generators seen in training and ~50% — chance — on unseen ones.**
Their frequency analysis shows why: spatial artifacts are generator-specific signatures
("parallel slashes appearing in T2V and bright spots appearing in Show-1"), not a universal
property of generation.

**And standard spatiotemporal networks do not escape this — they quietly become spatial
detectors.** DeCoF tested I3D on frame-scrambled video (temporal order destroyed): accuracy
fell to **51.17%**, versus **86.67%** from spatial artifacts alone. Their conclusion is that
I3D, SlowFast, and ViT-based video classifiers "overly rely on spatial artifacts, degrading
the AI-generated video detection into a 2D problem." STALL
([arXiv:2603.15026](https://arxiv.org/abs/2603.15026)) reports the same failure mode from the
other direction: supervised video detectors "generalize poorly to unseen generators," including
**below-0.5 AUC collapses**.

### Important qualification, added 2026-08-02 after reading NAMP

DeCoF's claim is **too strong as stated**, and NAMP ([arXiv:2606.16742](https://arxiv.org/abs/2606.16742),
§2.9 below) is the counterexample. NAMP is built on *low bit-plane noise* — a spatial-artifact
representation — fed to **I3D**, the very network DeCoF measured collapsing. Yet on two genuinely
unseen generators it reaches **84.00% (WANX) and 75.33% (LTX-Video)**, where plain I3D scores
**30.6% and 42.0%** (i.e. *below chance* on WANX, matching the collapse pattern).

So the accurate statement is not "spatial artifacts don't generalize." It is:

> **Naively learned spatial artifacts don't generalize. Deliberately isolated and amplified
> low-level ones can.**

The distinction matters enormously for us, because our FFT and residual channels are in the
*same family* as NAMP's bit-planes. The lesson is therefore not "abandon the spatial branch" but
"our spatial representation may be under-amplified and under-resolved" — see §4.

### Why this matters for us specifically

Our D1 result is this finding, reproduced independently:

| | our measurement |
|---|---|
| in-distribution AUC (Step B2) | 0.9625 |
| cross-generator mean (D1, 16 folds) | 0.8615 |
| worst folds | Latte **0.5261**, Veo **0.5714** |

DeCoF's spatial-only probe: ~86% seen, ~50% unseen. Ours: 0.96 seen, 0.53 unseen. Same shape.

**This reframes our feature design, not just our architecture.** The 5-channel stack is
RGB + **FFT magnitude** + **residual** — and the FFT and residual channels are *spatial artifact
detectors by construction*. They exist to expose frequency-domain and local-noise signatures of
synthesis. That is precisely the class of feature the literature says is generator-specific and
does not transfer. Our cross-generator numbers are what this literature predicts our
architecture should produce.

The uncomfortable implication: **a CNN+LSTM built on top of the current 5-channel features is
the approach most likely to reproduce the problem rather than fix it.** The LSTM would sit on a
feature extractor already optimized to find generator-specific spatial artifacts, and per
DeCoF's I3D result, that is what temporal models end up leaning on anyway.

---

## 2. What the methods that *do* generalize have in common

Every approach below that reports strong unseen-generator performance shares one property:
**it never lets a trainable feature extractor look for spatial artifacts.** They either freeze a
semantic encoder, or compute a statistic instead of training at all.

### 2.1 Frozen semantic encoder + small temporal head — DeCoF

- **Encoder:** CLIP **ViT-L/14, frozen**. Chosen precisely because it "was not trained to capture
  spatial artifacts, but only encodes the image into a feature space" — freezing suppresses the
  shortcut rather than relying on the temporal head to ignore it.
- **Temporal head:** 2 transformer layers + MLP. 768-dim features, 4 attention heads, dropout 0.1,
  learnable class token + positional encoding.
- **Sampling:** **8 frames uniformly sampled from the first 32 frames**, center-cropped to 224×224.
- **Mechanism:** frames map into a space where inter-feature distance is inversely related to image
  similarity, so inter-frame *inconsistency* becomes measurable while spatial artifacts are
  suppressed by construction.
- **Reported cross-generator:** trained on Text2Video-Zero → average **81.44% ACC / 97.02% AUC** on
  unseen models (Show1 95.83 AUC, ModelScope 96.13, ZeroScope 96.13). Commercial: Sora 100.00 AUC,
  Veo 98.91, Kling 99.72.

> **Read those commercial numbers skeptically.** 100.00 AUC on Sora is the kind of figure that
> usually reflects a small or non-adversarial test set, and the paper's own cross-generator
> averages (81% ACC) are far more modest. Treat the *direction* as evidence, not the magnitudes.

### 2.2 Training-free statistical — STALL

- **No training at all**, and never sees generated data during development. Calibrates on real
  video only: PCA-whitens embeddings, estimates mean μ and covariance Σ from a real calibration set,
  converts test scores to percentile ranks against that distribution.
- **Temporal model:** normalized frame-to-frame transition vectors — consecutive embedding
  differences projected to the unit sphere, which induces approximate Gaussianity (they invoke the
  Maxwell–Poincaré lemma).
- **Sampling:** **8–16 frames at 8 fps over ~2 seconds.**
- **Reported:** average **AUC 0.83** across 11 generators on VideoFeedback, and — the claim that
  matters — no below-0.5 collapses on any generator.

**Note the sampling convention.** STALL's 8–16 frames at 8fps over ~2s is, independently, the exact
sampling scheme proposed in this project's own Step C discussion (fixed count, fixed wall-clock
window). It also happens to match the native frame rate of our short generators (7–8 fps). That is
a useful external check on a decision we had reached from first principles.

### 2.3 State-space sequence model — DeMamba (the GenVideo-100K authors)

Relevant because **we already use their dataset** for 5 of our 16 generators.

- **Architecture:** Mamba / structured state-space model. Frames are partitioned into s² spatial
  zones; a "continuous scan" orders spatial tokens by proximity, then aligns them sequentially
  across successive frames.
- **Sampling:** the paper **does not specify frame count or sampling rate** for the detector.
- **Reported:** many-to-many (train 10 generators, test unseen) **94.42% ACC / 97.10% AP** for
  DeMamba-XCLIP, +10.43 over the XCLIP baseline. Hardest generators: HotShot 65.43%,
  Sora 58.93% (pre-finetuning), OpenSora 55.36% (one-to-many).
- Note it is built on **XCLIP** — again a large pretrained encoder, not a from-scratch CNN.

**Their dataset statistics corroborate our confound finding.** DeMamba reports generator fps
varying **8–24** and clips of **2–6 seconds** (test set up to ~60s for Sora). That is the same
structural mismatch we measured locally (7–8 fps / ~2s synthetic vs ~29 fps / ~10s real). Their
mitigation was scale (1M+ videos) rather than sampling design, and they give no explicit
duration-bias analysis — so this is a known-but-unaddressed issue in the field, not just ours.

### 2.4 Cross-modal semantic drift — CMTA *(logged in PROVENANCE, summarized here)*

Abandons pixel-level motion entirely: CLIP + BLIP embeddings, temporal fluctuation of cross-modal
alignment modeled with a GRU (coarse) and Transformer (fine). Premise is that real video has
natural semantic drift while generated video is suspiciously *stable*, being conditioned on one
fixed prompt. Fits the pattern above — frozen large encoders, temporal head on top.

### 2.5 Two-branch late fusion — AIGVDet *(logged in PROVENANCE)*

Separate spatial and optical-flow ResNet sub-detectors fused at the **decision** level, not the
channel level. This is the alternative to CNN+LSTM flagged at `EXPERIMENT_PLAN.md` Step C. Note it
does *not* share the frozen-encoder property, and it trains both branches — so by the DeCoF
argument it is more exposed to the spatial-shortcut failure than the CLIP-based methods.

### 2.6 Training-free physics/likelihood — NSG-VD *(logged in PROVENANCE)*

Normalized Spatiotemporal Gradient from a pretrained diffusion model, compared to real-video
statistics via MMD. Same family as STALL: no training, statistic relative to real data.

---

### 2.7 Local + global temporal defects, channel-attention fusion — He et al. 2024

[arXiv:2405.04133](https://arxiv.org/abs/2405.04133). **The closest analogue to our situation
in this whole survey** — a two-branch fusion design evaluated exactly the way D1 evaluates.

- **Local branch (f_local):** a *frame predictor pre-trained only on real video* predicts frame
  `f_{t+2}` from `f_t, f_{t+1}`; the prediction error `r_t = f̂_t − f_t` is the signal. Premise:
  real video has high temporal redundancy so prediction error is small; generated video is less
  predictable. Errors are then **temporally aggregated into a single 2D map**
  (`R̄(i,j) = 1/(T−2) Σ r_t(i,j)`) and fed to a ResNet50. The aggregation is explicitly to
  "maintain long-range information and mitigate the influence of various spatio-temporal contents
  [that] may degrade the generalization capability."
- **Global branch (f_glob):** frozen **BEiT v2** image encoder → trainable temporal transformer.
  Their stated reason for freezing is verbatim our concern: they use a pretrained encoder
  "instead of training it directly on fake frames, which aims to mitigate the overfitting to
  specific generation patterns."
- **Fusion:** channel attention, `ρ_a = δ(BN(W₂·ReLU(BN(W₁·f_t))))`,
  `f_a = ρ_a ⊗ f_local + (1−ρ_a) ⊗ f_glob` — a *learned per-channel* blend, not a fixed weight.
- **Data:** 7 temporally adjacent frames per clip; 24 frames per fake sample; real from MSVD;
  4 generators (ali-vilab, zeroscope, potat1, T2V-zero).

**Cross-generator results (Table I, clip accuracy %) — read the T2V-zero row:**

| train → test | Ali-vilab | Potat1 | ZScope | T2V-zero | avg |
|---|---|---|---|---|---|
| CNNSpot (spatial) trained on T2V-zero | 50.00 | 50.02 | 50.04 | 100.00 | 62.52 |
| I3D trained on T2V-zero | 50.00 | 51.01 | 50.34 | 100.00 | 62.84 |
| **Ours** trained on T2V-zero | 86.88 | 95.29 | 88.56 | 99.33 | **92.52** |

Spatial detectors score **exactly 50.00 — pure chance** on all three unseen generators while
scoring 100.00 in-distribution. That is our D1 result (0.96 → 0.53) in a different lab.

**Ablation (Table III):** f_glob alone 88.56 → +f_local 89.52 → +CA fusion **92.46**. So the
second branch adds ~1 point by concatenation but ~3 once fusion is *learned* — evidence that
**how** you fuse matters more than merely having two branches.

**Robustness (Table II):** under H.265 CRF/ABR compression and bit errors, their method holds
84–91% while spatial baselines degrade further. Their explanation: "temporal forensics clues …
are more likely to survive under lossy operations." Directly relevant to our bitrate-confound
worries — a temporal branch is *less* sensitive to the encoding asymmetries that plague these
datasets.

### 2.8 Hierarchical manifold + micro-temporal fluctuation — MPF-Net 2026

[arXiv:2601.21408](https://arxiv.org/abs/2601.21408). Targets exactly the generators we fail on
(Sora 2, Veo, Wan), and contains the single most actionable finding in this survey (§3).

- **Theory.** An AI frame is a decoder projection `I_t = D(z_t)`. Consecutive-frame residual
  `ΔI_{t+1} = D(z_t + Δz_{t+1}) − D(z_t) ≈ J_D(z_t)·Δz_{t+1}`. Because the decoder is *frozen at
  inference*, its Jacobian `J_D` is a **fixed basis** — so temporal residuals are constrained,
  structured, homogeneous. Real video residuals are
  `ΔI_real = T(θ_t, I_t) + η_phys + R_motion` — sensor noise, jitter, subject motion — i.e.
  high-entropy and unstructured. **AI = structured residuals, real = chaotic residuals.**
- **Architecture — a sequential filter, not a parallel fusion:**
  - *Branch 1, Static Manifold Deviation:* frozen Vision Foundation Model + a linear head
    pre-optimized on ImageNet (natural) vs Stable Diffusion v1.4 (synthetic). Mean logits over
    frames; if above threshold τ → call it AI and **stop**. Catches low-fidelity "off-manifold"
    fakes cheaply.
  - *Branch 2, Micro-Temporal Fluctuation:* only for high-fidelity videos that survive Branch 1.
    Consecutive-frame differences, contrast-enhanced (`Clamp(α·Diff, 0, 255)`), through a frozen
    VFM backbone adapted with **LoRA**, [CLS] tokens concatenated → linear classifier.
- **Stochastic Starting Index:** training samples the segment start `k ~ Uniform(0, T−L)` to
  avoid overfitting to intros/outros; fixed `k=0` at test for reproducibility.
- **Caveat they state themselves:** MPF efficacy "is highly correlated with the video's frame
  rate (FPS) and generation quality" — for low-fps, low-resolution clips the micro-temporal
  signal is swamped. Given our short generators run at **7–8 fps**, this is a direct warning that
  an MPF-style branch may not work on much of our current data.

### 2.9 Bit-plane noise amplification — NAMP 2026

[arXiv:2606.16742](https://arxiv.org/abs/2606.16742). The counterexample to the "spatial doesn't
generalize" claim, and the source of a cheap idea we are not using.

- **Representation:** bit-plane slicing. Keep only the **three lowest bit-planes**
  (`z = 4·x₂ + 2·x₁ + x₀`) — the sub-perceptual noise floor where generator traces live.
- **Three amplifications:** (1) *intensity* — rescale the 0–7 low-bit range to 0–255;
  (2) *spatial* — split the frame into 16×16 patches, score each by a gradient-divergence measure
  over four directional kernels, **take the single highest-scoring patch and upsample it to
  224×224**; (3) *temporal* — "voxel-based" aggregation reuses the patch location from frame 1
  across all frames, preserving motion, and beats per-frame patch selection (91.92 vs 86.25).
- **Discriminator:** plain I3D. 16 frames/video, patches 16×16 → 224×224, lr 1e-4, batch 8.

**Results.** GenVidBench average accuracy: I3D alone **49.23** → NAMP+I3D **91.92**
(SlowFast 41.66 → 90.18). Unseen generators (Table 4): NAMP **84.00** on WANX and **75.33** on
LTX-Video, vs I3D 30.6/42.0 and TimeSformer 50.33/55.33.

**The ablations are the useful part:**

| variant | avg acc |
|---|---|
| neither noise extraction nor patch selection | 38.10 |
| noise only | 53.39 |
| **patch selection only** | **66.74** |
| both | **91.92** |

| bit-planes used | avg acc | | patch size | avg acc | | patch selection rule | avg acc |
|---|---|---|---|---|---|---|---|
| bit 0 | 54.40 | | 8×8 | 21.44 | | motion-based | 81.66 |
| 0–1 | 44.42 | | **16×16** | **91.92** | | **flow-based** | **83.10** |
| **0–2** | **91.92** | | 24×24 | 82.44 | | **gradient-based** | **91.92** |
| 0–3 | 85.90 | | 32×32 | 82.07 | | | |

Three things worth carrying: **bit-3 hurts** (adds scene detail, dilutes artifact); patch size is
sharply tuned; and **flow-based patch selection underperforms gradient-based by 8.8 points** —
another independent data point against optical flow being the right motion signal here, echoing
this project's own phase-2 conclusion.

**Dataset caution.** Their HardGVD real subset (YT-BI) is listed in Table 1 with frames, fps
*and* resolution all "Random", while every AI subset is fixed (48 frames / 12 fps / 224×224,
etc.). They balance real vs fake *counts* but not encoding characteristics — the same confound
class we found locally and that the sourcing agent flagged in Video_Reality_Test. Treat HardGVD
numbers accordingly.

## 3. Sampling and preprocessing conventions across the field

Directly relevant to our open Step C question (fixed T vs. whole-video coverage):

| method | frames per clip | sampling strategy |
|---|---|---|
| DeCoF | 8 | uniform from first 32 frames |
| STALL | 8–16 | ~2 s at 8 fps |
| He et al. | 7 | **temporally adjacent** (contiguous) |
| MPF-Net | L (contiguous) | **contiguous segment, random start** |
| NAMP | 16 | unspecified; 16×16 patch crop, not full frame |
| DeMamba | unspecified | unspecified |

**Nobody feeds variable-length sequences to the temporal model.** All specify a fixed frame
count, consistent with the leak argument in `HANDOFF.md`.

### ⚠ MPF-Net names our exact preprocessing parameter as counterproductive

> "We argue that uniform sampling, which extracts frames at fixed intervals (**e.g., every 10th
> frame**) is counterproductive for identifying high-fidelity forgeries, as it destroys the
> fine-grained continuity required to observe the MPF."

`preprocessing/run_preprocessing.py:7` is `EVERY_N_FRAMES = 10`. They abandon uniform striding in
favour of **Micro-Sequential Sampling** — a *contiguous* run `S = {I_k, I_{k+1}, …, I_{k+L−1}}`
with a stochastic start — precisely so that `ΔI_t = I_{t+1} − I_t` is a true consecutive-frame
residual and the decoder Jacobian stays locally smooth across the segment.

This is the sharpest practical finding in the survey. **Our current features cannot support
He et al.'s or MPF-Net's core signal at all**, because both depend on residuals between
*adjacent* frames and we only ever retain every 10th. Whatever we sampled, it was never
consecutive.

Note the tension with the coverage instinct (artifacts can occur anywhere): MPF-Net resolves it
not by spreading samples thinly across the clip but by taking a *dense contiguous window at a
random offset*, so different epochs see different parts of the video while every window preserves
frame-to-frame continuity. That is a better answer than either fixed-window or uniform-stride,
and it is what we should adopt. DeCoF's "first 32 frames only" is the weakness *not* to copy.

---

## 4. What this suggests for our Step C

The goal is a **bake-off** — build several candidates and let cross-generator AUC (the D1 harness)
pick the winner. The sequencing below exists because most candidates cannot even be *built* on the
current feature set, so a naive bake-off today would measure which architecture best tolerates
broken input rather than which architecture is best.

### Phase 1 — ingredient probes (cheap, no re-preprocessing, run these first)

Four papers converge on a handful of ingredients. Each is individually testable and each is a
standalone hypothesis about why we fail. Far higher information per GPU-hour than implementing
three full architectures.

1. **Frozen encoder probe.** Extract frozen CLIP (or BEiT v2) features for our existing frames,
   train only a linear/MLP head, evaluate with the D1 harness. If frozen features beat our trained
   5-channel CNN cross-generator, the problem is our *representation*, not the missing temporal
   branch — and that reorders everything downstream. **No preprocessing change needed.**
2. **Cross-generator RGB-only vs 5-channel ablation.** `--rgb-only` already exists; the only new
   thing is scoring it cross-generator instead of in-distribution. Tests directly whether the
   FFT/residual channels help or hurt generalization.
3. **Patch-crop vs full-frame resize** (from NAMP). We downsample whole frames to 224×224, which
   plausibly destroys the very high-frequency artifacts the FFT channel exists to capture. NAMP's
   ablation puts patch selection alone at 66.74 vs 38.10 for neither — the single largest component
   in their system. Cheap to test on existing frames.
4. **Amplification of the low-bit signal** (from NAMP). Their bit-plane + intensity rescale is a
   close cousin of our residual channel but deliberately amplified; ours is not.

### Phase 2 — fix the data path (prerequisite for any temporal candidate)

`EVERY_N_FRAMES = 10` must go. Both leading temporal methods depend on **consecutive-frame**
residuals, which we have never retained. Adopt MPF-Net's **micro-sequential sampling**: a
contiguous run of L frames from a stochastic start, which simultaneously
(a) gives true adjacent-frame residuals, (b) keeps clip length from leaking (fixed L),
and (c) covers different parts of the video across epochs, answering the artifacts-anywhere
concern without thinning the samples.

Match the *time span* across classes too, or motion is compared at different scales (our short
generators run 7–8 fps, real ~29 fps).

### Phase 3 — the bake-off

Only now do full architectures make sense. Ranked by expected value for our situation:

| candidate | why | cost |
|---|---|---|
| **He et al. two-branch + CA fusion** | closest analogue to our setup; strongest cross-generator numbers of the fusion designs; robust to compression; modest (ResNet50 + small transformer) | medium |
| **NAMP-style bit-plane + patch + I3D** | proves spatial *can* generalize; reuses our existing artifact intuition; simplest to implement | low |
| **MPF-Net hierarchical** | targets exactly the generators we fail on (Sora/Veo/Wan); but its own authors warn efficacy correlates with fps, and our short generators are 7–8 fps | high |
| **STALL training-free** | control, not a contender — if a no-training statistic matches our trained detector, that tells us how much supervision is actually contributing | very low |

**Bake-off discipline, learned the hard way in Step B2:** rank on cross-generator AUC, never
in-distribution; use ≥3 matched seeds per candidate and compare paired per-seed differences; and
expect the noise floor to be architecture-specific rather than global.

---

## 5. Convergent findings across all six methods

Where independent groups agree, the signal is stronger than any single paper:

1. **Freeze the encoder.** DeCoF (CLIP ViT-L/14), He et al. (BEiT v2), MPF-Net (VFM + LoRA),
   CMTA (CLIP+BLIP), DeMamba (XCLIP). He et al. state the reason explicitly: training the encoder
   on fake frames overfits to specific generation patterns. **We train ours end-to-end.**
2. **Consecutive-frame residuals are the dominant temporal signal.** He et al. (prediction error
   vs a real-trained predictor) and MPF-Net (decoder-Jacobian residual structure) arrive at it
   from completely different theory — anomaly detection vs manifold geometry. **Our residual
   channel is a per-frame *spatial* residual, not an inter-frame one.**
3. **Spatial-only detectors hit exactly chance on unseen generators.** DeCoF ~50%, He et al.
   exactly 50.00, NAMP's I3D baseline 30.6 (below chance). **Our D1: Latte 0.5261, Veo 0.5714.**
4. **Optical flow keeps losing.** NAMP's flow-based patch selection trails gradient-based by 8.8
   points; AIGVDet needs a bespoke two-branch design to make flow pay. Consistent with this
   project's own phase-2 finding that flow costs 4–5 points.
5. **These datasets are riddled with encoding confounds.** NAMP's HardGVD has "Random"
   frames/fps/resolution for real vs fixed for AI; DeMamba spans 8–24 fps and 2–60s clips. Nobody
   controls it properly. Our frame-count check (AUC 0.9466 from metadata alone) is the kind of
   audit this field generally skips.

## 6. Residual uncertainty

- Cross-paper numbers are **not** apples-to-apples — different benchmarks, generator sets, and
  metrics (accuracy vs AUC). Do not rank these methods against each other from the figures quoted
  here; use them for direction, not for ranking.
- DeCoF's commercial-model figures (Sora 100.00 AUC) remain implausibly high against its own 81%
  cross-generator average; likely a small or non-adversarial test set.
- MPF-Net and NAMP are 2026 preprints; neither's numbers are independently replicated.
- MPF-Net's own caveat — that MPF efficacy correlates with fps and generation quality — means its
  approach may simply not transfer to our 7–8 fps short-clip generators. Untested either way.

---

## Sources

- [DeCoF: Detecting AI-Generated Video via Frame Consistency (arXiv:2402.02085)](https://arxiv.org/abs/2402.02085) — [HTML v7](https://arxiv.org/html/2402.02085v7), [GitHub](https://github.com/wuwuwuyue/DeCoF)
- [STALL: Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods (arXiv:2603.15026)](https://arxiv.org/html/2603.15026)
- [GenVideo / DeMamba (arXiv:2405.19707)](https://arxiv.org/html/2405.19707v2)
- [CMTA: Cross-Modal Temporal Artifacts (arXiv:2605.00630)](https://arxiv.org/pdf/2605.00630)
- [AIGVDet / Spatio-Temporal Anomaly Learning (arXiv:2403.16638)](https://arxiv.org/abs/2403.16638)
- [MPF-Net: Hierarchical Manifold Deviation and Micro-Temporal Fluctuations (arXiv:2601.21408)](https://arxiv.org/abs/2601.21408) — read in full 2026-08-02
- [Exposing AI-generated Videos: Local-and-Global Temporal Defect (arXiv:2405.04133)](https://arxiv.org/abs/2405.04133) — read in full 2026-08-02
- [Revealing Artifacts via Noise Amplification / NAMP (arXiv:2606.16742)](https://arxiv.org/abs/2606.16742) — read in full 2026-08-02
- [Survey on AI-Generated Media Detection: From Non-MLLM to MLLM (arXiv:2502.05240)](https://arxiv.org/pdf/2502.05240)
- [Awesome-AI-Generated-Video-Detection](https://github.com/chenhaoxing/Awesome-AI-Generated-Video-Detection)
