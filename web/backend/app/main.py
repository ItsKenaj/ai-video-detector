"""
FastAPI service wrapping the video-detector model for upload -> inference ->
result requests.

Loads the exported artifact (artifacts/frozen_swag_v1/, see
inference/export_frozen_artifact.py) once at startup, then reuses the same
FrozenDetector the CLI (inference/predict_video_frozen.py) uses, so the API and
CLI can never diverge on how a video is scored.

Switched off artifacts/resnet18_v1/ on 2026-08-04. That artifact was a resnet18
whose cross-generator performance had never been measured at all — its headline
0.9551 AUC was in-distribution (all 16 generators appear in train AND test). The
model served now is measured on 17 generators it has never seen, including
Sora 2, Kling 2.1 and Veo 3.1, and ships a tuned threshold plus an isotonic
calibrator instead of a hardcoded `> 0.5`.
"""

import json
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from inference.predict_video_frozen import FrozenDetector

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "frozen_swag_v1"

# Detector + manifest are loaded once at startup and stashed here, rather than
# reloaded per-request — building the frozen encoder is the expensive part.
STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    manifest_path = ARTIFACT_DIR / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(
            f"No model artifact at {ARTIFACT_DIR}. Run "
            "`python -m inference.export_frozen_artifact` first."
        )
    with open(manifest_path) as f:
        manifest = json.load(f)

    STATE["manifest"] = manifest
    STATE["detector"] = FrozenDetector(ARTIFACT_DIR)
    yield
    STATE.clear()


app = FastAPI(title="AI Video Detector", lifespan=lifespan)

# Wide open for local development against the static frontend; tighten
# origins before any real deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok", "artifact": STATE["manifest"]["artifact_name"]}


@app.get("/api/performance")
def performance():
    """Per-generator measured performance, split by whether the generator was in training.

    Exposed as its own endpoint because the agreed disclosure is a *table*, not a number: the
    aggregate blends near-perfect and near-coin-flip behaviour into a figure that describes
    neither. A client that wants to be honest with its users needs the breakdown.
    """
    m = STATE["manifest"]
    return {
        "threshold": m["threshold"],
        "target_fpr": m["target_fpr"],
        "realised_fpr_on_held_out_real_video": m["realised_fpr_on_test"],
        "per_generator": m["per_generator"],
        "summary": m["summary"],
        "known_limitations": m["known_limitations"],
    }


@app.post("/api/predict")
async def predict(video: UploadFile = File(...)):
    manifest = STATE["manifest"]

    suffix = Path(video.filename or "upload").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(video.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        raw, info = STATE["detector"].score_video(tmp_path)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not process video: {exc}")
    finally:
        tmp_path.unlink(missing_ok=True)

    # score_video returns (None, reason) for clips too short to supply 8 frames. That is a
    # legitimate outcome, not a crash — say so rather than returning a meaningless verdict.
    if raw is None:
        raise HTTPException(status_code=422, detail=f"Could not process video: {info}")

    return {
        "classification": "AI-generated" if info["is_ai"] else "real",
        "probability": info["calibrated_probability"],
        # Deliberately a band, not a percentage. Calibration error roughly doubles on generators
        # outside training, and when the model is wrong there it is still ~60% confident, so a
        # precise-looking number would overstate what is known. See known_limitations.
        "confidence_band": info["confidence_band"],
        "threshold": info["threshold"],
        "frames_analyzed": manifest["seq_len"],
        "total_video_frames": info["total_frames"],
        "model": manifest["artifact_name"],
        "caveat": manifest["known_limitations"],
    }
