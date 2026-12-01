# Provenance: external sources, citations, and research notes

Running log of external sources (papers, repos, datasets) referenced while working on
this project, and what was actually taken from each. Kept separate from
`docs/PIPELINE.md` (which documents *our own* pipeline's bugs/fixes) — this file is
about *other people's* work we drew on or compared against. Add to it whenever new
outside material informs a decision; don't let citations live only in chat history.

**CS 230 experimental decisions** (why this arm, what we expected, based on what,
what it measured) live in [`docs/CS230_DECISION_LOG.md`](CS230_DECISION_LOG.md).
Update that file when a new bake-off JSON lands; do not invent outcomes.

## Datasets

| Source | Link | Used for | License |
|---|---|---|---|
| Kinetics (via nateraw/kinetics) | [huggingface.co/datasets/nateraw/kinetics](https://huggingface.co/datasets/nateraw/kinetics) | Real-video source | per Kinetics terms |
| DeepAction v1 | [huggingface.co/datasets/faridlab/deepaction_v1](https://huggingface.co/datasets/faridlab/deepaction_v1) | 6 generators (BDAnimateDiffLightning, CogVideoX5B, RunwayML, StableDiffusion, Veo, VideoPoet) + Pexels real subset | CC BY 4.0 (generated), Pexels license (real) |
| VidProM | [huggingface.co/datasets/WenhaoWang/VidProM](https://huggingface.co/datasets/WenhaoWang/VidProM) | 5 generators (ModelScope, Pika, Text2VideoZero, VideoCrafter2, OpenSora) | mixed: CC BY-NC 4.0 (Pika-derived), Apache (VideoCrafter2), CreativeML Open RAIL-M (ModelScope) — see paper ([arXiv:2403.06098](https://arxiv.org/abs/2403.06098)) |
| GenVideo-100K | [modelscope.cn/datasets/cccnju/GenVideo-100K](https://modelscope.cn/datasets/cccnju/GenVideo-100K) (via [chenhaoxing/DeMamba](https://github.com/chenhaoxing/DeMamba)) | 5 generators (Latte, SVD, ZeroScope, SEINE, DynamicCrafter) | inherits each original generator's license |

## Literature: AI-generated video detection methods

Reviewed 2026-07-23 while investigating why the optical flow branch's degradation got
*worse* after expanding to 16 generators (see `docs/PIPELINE.md` re-validation
sections for the internal investigation this fed into).

### Directly actionable

- **"Dataset Biases and Shortcut Learning in Motion-Based AI-Generated Video
  Detection"** — [arXiv:2607.00948](https://arxiv.org/html/2607.00948). Core finding:
  motion-based detectors frequently learn dataset-composition artifacts (fps,
  resolution, duration mismatches between real and synthetic sources) rather than
  genuine "unnatural motion" signatures; on a bias-controlled dataset (GenBuster++),
  performance "collapse[s] to near-random." Recommends matching technical
  characteristics between real/synthetic before computing motion features.
  **Directly led to**: verifying our own real vs. synthetic sources' native fps (real
  ~24-28fps, synthetic ~7-24fps) and adding fps-normalization to `compute_flow` in
  `preprocessing/features.py` (see PIPELINE.md item on fps-normalized flow).

### Architecturally relevant — active future-work track

**Status as of 2026-07-25**: after full validation at scale (75 videos/generator,
2393 videos, 12 test videos/generator — see PIPELINE.md), flow consistently costs
~4-5 AUC/accuracy points even with every pipeline bug fixed (preprocessing order,
resize-magnitude, per-channel normalization, checkpoint selection, fps-normalization).
Decided to ship the 5-channel model without flow for phase 3 (the web service), but
the goal is still to find an architecture/representation that makes flow a genuine
net positive, not to abandon it. AIGVDet and the flow-residual paper below are the
two concrete candidates to try next, after phase 3 ships:

- **AIGVDet** — [arXiv:2403.16638](https://arxiv.org/abs/2403.16638) /
  [Springer](https://link.springer.com/chapter/10.1007/978-981-97-8792-0_32). Two
  independent ResNet sub-detectors (spatial, optical flow), fused at the *decision*
  level (scores combined after separate processing), not our early/channel-concat
  fusion (all channels stacked before a single shared conv1). Also notes: "generated
  video optical flow maps exhibit less smoothness and blurry contours compared to real
  ones" — motivates flow-smoothness features over raw magnitude/direction. Built the
  GVD benchmark dataset. **Not yet acted on** — would mean restructuring the fusion
  architecture (two-branch + late fusion instead of the current 7-channel single
  input), a bigger change than anything done so far. Worth considering only after the
  current early-fusion + fps-normalized flow approach has been fully evaluated.
- **CMTA** — [arXiv:2605.00630](https://arxiv.org/abs/2605.00630). Skips pixel-level
  motion entirely: extracts frame captions (BLIP) and visual-textual embeddings
  (CLIP), models temporal fluctuations in cross-modal alignment with a GRU (coarse)
  and Transformer (fine-grained). Premise: real videos have natural semantic drift
  frame-to-frame; AI-generated videos have suspiciously *stable* semantic trajectories
  (because they're conditioned on a fixed prompt throughout). Reports strong
  cross-generator generalization across GenVideo/EvalCrafter/VideoPhy/VidProM. Heavier
  (needs CLIP+BLIP), fundamentally different signal than raw flow — a candidate
  direction if flow's degradation turns out not to be fully fixable.
- **NSG-VD** — [arXiv:2510.08073](https://arxiv.org/abs/2510.08073) /
  [GitHub](https://github.com/ZSHsh98/NSG-VD), NeurIPS 2025 Spotlight. Physics-driven:
  Normalized Spatiotemporal Gradient, ratio of spatial probability gradients to
  temporal density changes from a pretrained diffusion model, compared via MMD against
  real-video statistics. Training-free. Different enough (needs a pretrained diffusion
  model as a density estimator) that it's not a drop-in replacement for our flow
  branch, but the underlying idea — measuring *deviation from expected* motion/density
  rather than raw motion — echoes the "flow residuals" framing below.
- **Video Forgery Detection with Optical Flow Residuals** —
  [arXiv:2508.00397](https://arxiv.org/pdf/2508.00397). Uses "flow residuals" (deviation
  of observed flow from an expected/smooth motion model) rather than raw displacement,
  to "reveal subtle motion anomalies caused by imperfect temporal synthesis." Couldn't
  get full methodology (PDF didn't extract cleanly), but the framing directly matches
  this project's original CLAUDE.md hypothesis: raw flow includes ordinary
  camera/subject motion, while a residual/anomaly representation might isolate just
  the "unnatural" component. This is the kind of representation change flagged as
  deferred in PIPELINE.md ("Explicitly deferred" section) — worth revisiting if
  fps-normalized raw flow still underperforms after more testing.

### Temporal-architecture deep dive → `docs/TEMPORAL_ARCHITECTURE_SURVEY.md`

Reviewed 2026-08-02 ahead of Step C. Rather than duplicate it here, that file goes deep on
one question: what temporal architecture other groups use, and whether it buys
cross-generator generalization. Headline for anyone deciding whether to open it — the
central result is **negative and directly relevant**: DeCoF's probe experiments find
spatial-artifact detectors score ~86% on trained generators and **~50% (chance) on unseen
ones**, and standard spatiotemporal networks (I3D, SlowFast) do not escape this — I3D on
frame-scrambled video scores 51.17% vs 86.67% from spatial artifacts alone, i.e. they
"degrade the AI-generated video detection into a 2D problem." Every method reviewed that
*does* generalize uses a **frozen** pretrained encoder (CLIP/XCLIP) or no training at all,
never a from-scratch feature extractor. Newly cited there: DeCoF
([arXiv:2402.02085](https://arxiv.org/abs/2402.02085)) and STALL
([arXiv:2603.15026](https://arxiv.org/abs/2603.15026)).

### Benchmarks/surveys referenced but not deeply used

- **GenVideo / DeMamba** — [arXiv:2405.19707](https://arxiv.org/html/2405.19707v2),
  [GitHub](https://github.com/chenhaoxing/DeMamba). Source of the GenVideo-100K dataset
  used for expansion; the DeMamba detector itself (Mamba-based) not otherwise examined.
- **GenVidBench** — [genvidbench.github.io](https://genvidbench.github.io/),
  [arXiv:2501.11340](https://arxiv.org/pdf/2501.11340). Considered as a dataset source,
  deprioritized (see PIPELINE.md) — 4/11 generators just re-host VidProM, HF viewer
  broken at time of check.
- **TrueVision** — mentioned in a PSU REU exhibition writeup, includes Sora-2/Kling
  v2/Veo 3.1/Runway (the most modern generator lineup found), but no public download —
  would require contacting the researchers directly.
- **Awesome-AI-Generated-Video-Detection** —
  [github.com/chenhaoxing/Awesome-AI-Generated-Video-Detection](https://github.com/chenhaoxing/Awesome-AI-Generated-Video-Detection) —
  curated paper list, used as a starting point for this search; also surfaces
  ComGenVid, ActivityForensics, IVY-FAKE, FaceForensics (face-manipulation-specific,
  not directly relevant to this project's full-frame-generation scope).
