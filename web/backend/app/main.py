"""
FastAPI service wrapping the video-detector model for upload -> inference ->
result requests.

Loads the exported artifact (artifacts/resnet18_v1/, see
inference/export_artifact.py) once at startup, then reuses the same
predict_video()/load_model() functions the CLI (inference/predict_video.py)
uses, so the API and CLI can never diverge on how a video is scored.
"""

import json
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from inference.predict_video import load_model, predict_video

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "resnet18_v1"

# Model + manifest are loaded once at startup and stashed here, rather than
# reloaded per-request — the checkpoint load is the expensive part.
STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    manifest_path = ARTIFACT_DIR / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(
            f"No model artifact at {ARTIFACT_DIR}. Run "
            "`python -m inference.export_artifact` first."
        )
    with open(manifest_path) as f:
        manifest = json.load(f)

    STATE["manifest"] = manifest
    STATE["model"] = load_model(
        ARTIFACT_DIR / manifest["checkpoint_file"],
        in_channels=manifest["in_channels"],
        arch=manifest.get("arch", "resnet18"),
    )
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


@app.post("/api/predict")
async def predict(video: UploadFile = File(...)):
    manifest = STATE["manifest"]

    suffix = Path(video.filename or "upload").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(video.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        results = predict_video(
            tmp_path,
            STATE["model"],
            use_flow=manifest["use_flow"],
            rgb_only=manifest["rgb_only"],
            norm_stats_path=ARTIFACT_DIR / manifest["normalization_stats_file"],
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not process video: {exc}")
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "classification": results["classification"],
        "score": results["mean_score"],
        "confidence": results["confidence"],
        "frames_analyzed": results["num_frames"],
        "total_video_frames": results["total_video_frames"],
        "model": manifest["artifact_name"],
        "caveat": manifest["known_limitations"],
    }
