# ai-video-detector — Project Context for Claude Code

## What this project is
A pipeline (originally a CS 229 final project) that classifies video as real vs.
AI-generated, and a FastAPI web service around it.

**The architecture changed in phase 4 and the old description no longer applies.** The
original design fused three hand-built signals — spatial CNN embeddings, optical flow,
and frequency-domain (FFT) features — into a trained 5-channel CNN. What actually ships
now is a **frozen ViT-B/16 SWAG encoder + a logistic-regression head**, over 8
contiguous RGB frames concatenated with amplified inter-frame differences. The
hand-built branches were measured and dropped: flow cost 4-5 points (phase 2), and the
FFT/residual channels were shown to contribute *nothing* cross-generator (p=0.64). The
old 5-channel code still exists and still runs; it is simply no longer what is served.

## Status — phase 4 substantially ANSWERED; one ship-blocker remains

Phases 1-3 (diagnose the flow branch → fix/decide → build the web service) are complete;
see `docs/PIPELINE.md`. Phase 4 asked the question the earlier metrics never did: **does
this work on generators it was not trained on?** It now has an answer.

**Where the numbers stand** (full detail in `HANDOFF.md`, which is the authoritative
current-state document and is more up to date than this file):

| | cross-generator | notes |
|---|---|---|
| old shipped 5-channel model | 0.8615 mean, **0.5261 worst** | 4/16 generators below 0.75 |
| current model, 17 UNSEEN frontier generators | **0.9549 mean, 0.8614 worst** | Sora, Sora 2, Kling, Veo 3.1, Wan, Hunyuan… |

So the founding failure — near-chance on a quarter of unseen generators — is gone.

**The operating point is now RESOLVED (2026-08-22) and nothing blocks the site.** Inputs are
canonicalized to 720p/8M CBR before scoring, and the threshold and calibrator are derived on that
same encoding. Two measured findings still shape how it must be described:
1. **AUC is not the deployment metric.** Quote TPR at the shipped FPR, never AUC alone.
   On v2 the worst unseen generator is caught 61% of the time at a 4.6% false-positive rate.
2. **Compression lowers detection but NOT precision.** Video already compressed before
   upload is detected 13-28 points less often. But across every level tested the real-video
   false-positive rate stayed at or below target — it misses AI video rather than falsely
   flagging real video. That is the safe direction, so it ships as a disclosed limitation.
   Recovering that TPR with input-quality-adaptive thresholds is the top open task, not a
   blocker.

**What is currently served:** `artifacts/frozen_swag_v2/` via `web/backend/app/main.py`
(built by `inference/export_frozen_artifact.py`, scored by
`inference/predict_video_frozen.py`). It carries an isotonic calibrator, a threshold
chosen at a 5% target FPR, and a canonical input profile (every upload is re-encoded to
720p/8M CBR before scoring, so the threshold is applied at the encoding it was derived
on). The UI shows a **confidence band, never a percentage** —
because calibration error roughly doubles on unseen generators and the model is ~60%
confident when wrong there. `artifacts/resnet18_v1/` and `inference/predict_video.py`
are untouched but no longer used by the service.

**Plans:** `docs/EXPERIMENT_PLAN.md` (Steps A-F) and
`docs/TEMPORAL_ARCHITECTURE_SURVEY.md` (literature + bake-off ranking), both on the
`experiment-plan` branch, **not yet merged to `main`** — check branch state before
assuming which is current. Both are partly superseded by results in `HANDOFF.md`; note
in particular that the survey's "freeze the encoder" rationale was **refuted** by our
own controls, so its candidate ranking is stale.

**I am not shipping/advertising this model publicly until I say so.** Don't frame it as
done or portfolio-ready. The agreed disclosure framing is per-generator measured
performance plus an explicit statement that performance on an unseen generator is not
predictable from these numbers — not a single headline metric.

## How I want to work
- **I learn by being walked through reasoning, not handed answers.** When you find something,
  explain *why* it's a problem and *how* you know from the code, before proposing the fix.
  Ask me questions when there's a design tradeoff rather than silently picking one.
- **Don't silently expand scope.** If you notice something else wrong outside of the current
  phase (e.g. a bug in the frequency branch while diagnosing optical flow), flag it, don't fix
  it yet.
- **Push back on me too.** If I suggest something that's wrong or would introduce a bug,
  say so directly — don't just comply.
- **No unstated assumptions about results.** Only report a metric or before/after number if
  you actually ran it or read it from a real logged result. Don't estimate/fabricate numbers.
- **Preserve my existing code style and structure** where it's not the thing being fixed.
  Light-touch edits, not rewrites, unless a rewrite is the agreed-upon fix.
- **Commits/pushes need explicit per-action approval.** One earlier "yes" doesn't carry
  forward to the next commit or push — ask each time. Never add a `Co-Authored-By: Claude`
  line to any commit.
- **Ask, don't guess, on design tradeoffs** (backend framework, branch/merge targets,
  disk-vs-cloud calls, sequencing of a new experiment vs. what's already running) —
  use AskUserQuestion rather than silently picking one.
- **Verify claims before trusting them**, including ones from other tools, subagents, or
  cloud sessions — this caught a real issue once already (a cloud Ultraplan session's
  "verification" that phase 3 didn't exist was actually just checking a stale/unpushed
  clone, not evidence anything was fabricated).

## Useful context
- Original project scope: CS 229 final project, built independently.
- Long-term goal beyond this repo: turn this into a shipped web service (upload video →
  get a classification) as a portfolio project demonstrating deployed AI work. The
  service itself is built (see Status above); what's not resolved is whether the model
  behind it is good enough to put in front of anyone.
- **The known trap arrived for real, not hypothetically**: don't ship an over-confident
  binary REAL/FAKE verdict without calibration/confidence. This is measured, not a
  caveat to plan around later — on unseen generators the model is wrong ~12% of the time
  and **~60% confident when wrong**. The service therefore shows a confidence *band* and
  a four-point limitations list, never a percentage. Cloud deployment/hosting decisions
  (which provider, async job pattern) remain deferred; measured fact for when that comes
  up: CPU inference is fast, so compute cost isn't the blocker.

### Measurement discipline that repeatedly caught real errors — keep it
Written down because it has overturned confident conclusions many times in this project,
including several of mine and several of the user's:
- **Rank on cross-generator (ideally frontier) AUC, never in-distribution alone.** The
  FFT/residual channels are exactly that trap: helpful in-distribution, worthless outside.
- **Leave-one-generator-out over our own 16 is a weak proxy for "unseen frontier model."**
  The RGB-vs-fusion decision came out the *opposite way* under LOGO vs frontier data.
- **Use ≥3 matched seeds/splits and compare paired differences.** A single-seed reading
  already produced one sign error here; noise is architecture-specific (0.29-1.65 pts).
- **When comparing a metric between two groups, check that *n* is matched, not just the
  thing you meant to control.** An underpowered per-generator ECE comparison produced a
  backwards result before this was caught.
- **Run a control that could falsify the claim.** The Pika anchor, the bitrate baseline,
  the seq_rgb control and the watermark pair each changed or confirmed a conclusion.

## Session start checklist
1. Read this file in full.
2. Read `HANDOFF.md` — **the authoritative current-state document**. Its "START HERE"
   section is one page and lists the thirteen measured findings; it is more current than
   anything in this file or in `docs/`.
3. Skim `docs/EXPERIMENT_PLAN.md` (Steps A-F) and
   `docs/TEMPORAL_ARCHITECTURE_SURVEY.md` before proposing model-side work — but note
   both are partly superseded by `HANDOFF.md`, and the survey's central "freeze the
   encoder" rationale was refuted by our own controls.
4. Report back what you find *before* proposing changes.
