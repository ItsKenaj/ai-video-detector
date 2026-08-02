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

## 3. Sampling and preprocessing conventions across the field

Directly relevant to our open Step C question (fixed T vs. whole-video coverage):

| method | frames per clip | sampling window |
|---|---|---|
| DeCoF | 8 | uniform from first 32 frames |
| STALL | 8–16 | ~2 s at 8 fps |
| DeMamba | unspecified | unspecified |

**Nobody in this set feeds variable-length sequences to the temporal model.** All specify a fixed
frame count. This is consistent with the leak argument in `HANDOFF.md` — sequence length is
label-correlated in most of these datasets too, and a fixed count removes it for free.

DeCoF's "first 32 frames" is worth flagging as a *weakness* we should not copy: it only ever sees
the opening ~1s of a clip, so a temporal artifact later in a long generation is invisible to it.
That is exactly the coverage objection raised in this project's Step C discussion, and it appears
to be an unexamined limitation in the paper rather than a considered choice.

---

## 4. What this suggests for our Step C

Ordered by expected value, not by effort.

1. **Test the frozen-encoder hypothesis before building a temporal model at all.** The single
   highest-information cheap experiment: extract frozen CLIP ViT features for our existing frames
   and train *only* a linear/MLP head, then evaluate cross-generator with the D1 harness. If frozen
   CLIP features beat our trained 5-channel CNN on unseen generators, the problem is our *feature
   representation*, not the absence of temporal modeling — and that reorders the entire remaining
   plan. This needs no re-preprocessing and no sequence data.

2. **Prefer a frozen encoder + small temporal head over end-to-end CNN+LSTM.** Every method
   reporting good cross-generator numbers does this; the from-scratch spatiotemporal models (I3D,
   SlowFast) are the ones measured collapsing to chance.

3. **Treat our FFT/residual channels as suspect for generalization.** They are spatial-artifact
   features by design. They may well be *why* in-distribution AUC is 0.96 and unseen-generator AUC
   is 0.53. Worth an explicit ablation: RGB-only vs 5-channel, scored **cross-generator** rather
   than in-distribution. Note the existing `--rgb-only` flag already supports this, so it is cheap.

4. **If we build a sequence model, use a fixed frame count over a fixed wall-clock window** —
   converged on independently by us and by STALL. Take *several* windows per long clip (a fixed
   number of them) to avoid DeCoF's opening-second blind spot without letting length leak.

5. **Consider a training-free baseline (STALL-style) as a control.** It requires only real-video
   calibration, and if a no-training statistic matches our trained detector cross-generator, that
   is a strong signal about how much our supervised training is actually contributing.

---

## 5. Could not verify

Listed so nobody re-does this work assuming it was checked.

- **MPF-Net** ([arXiv:2601.21408](https://arxiv.org/abs/2601.21408)) — "hierarchical manifold
  deviation and micro-temporal fluctuations." PDF did not extract; architecture, frame counts, and
  all numbers unverified. Appears to analyze geometric deviation in feature space rather than
  learned temporal patterns — potentially interesting, needs a real read.
- **Local-and-Global Temporal Defect** ([arXiv:2405.04133](https://arxiv.org/abs/2405.04133)) —
  PDF did not extract; abstract mentions "adaptively learning local motion information and global
  appearance variation" but defines nothing further. Also introduces a benchmark dataset that may
  be relevant to the sourcing agent's work.
- **Noise Amplification** ([arXiv:2606.16742](https://arxiv.org/abs/2606.16742)) — PDF did not
  extract. Unclear whether the method is spatial-only or hybrid; would be a useful data point on
  whether a purely spatial method can generalize, which would contradict DeCoF's probe.
- Cross-paper number comparisons are **not** apples-to-apples: DeCoF, STALL, and DeMamba use
  different benchmarks, generator sets, and metrics. Do not rank them against each other from the
  figures quoted here.

---

## Sources

- [DeCoF: Detecting AI-Generated Video via Frame Consistency (arXiv:2402.02085)](https://arxiv.org/abs/2402.02085) — [HTML v7](https://arxiv.org/html/2402.02085v7), [GitHub](https://github.com/wuwuwuyue/DeCoF)
- [STALL: Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods (arXiv:2603.15026)](https://arxiv.org/html/2603.15026)
- [GenVideo / DeMamba (arXiv:2405.19707)](https://arxiv.org/html/2405.19707v2)
- [CMTA: Cross-Modal Temporal Artifacts (arXiv:2605.00630)](https://arxiv.org/pdf/2605.00630)
- [AIGVDet / Spatio-Temporal Anomaly Learning (arXiv:2403.16638)](https://arxiv.org/abs/2403.16638)
- [MPF-Net (arXiv:2601.21408)](https://arxiv.org/pdf/2601.21408) — unverified
- [Local-and-Global Temporal Defect (arXiv:2405.04133)](https://arxiv.org/abs/2405.04133) — unverified
- [Revealing Artifacts via Noise Amplification (arXiv:2606.16742)](https://arxiv.org/pdf/2606.16742) — unverified
- [Survey on AI-Generated Media Detection: From Non-MLLM to MLLM (arXiv:2502.05240)](https://arxiv.org/pdf/2502.05240)
- [Awesome-AI-Generated-Video-Detection](https://github.com/chenhaoxing/Awesome-AI-Generated-Video-Detection)
