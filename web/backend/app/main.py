"""
FastAPI service wrapping the video-detector model for upload -> inference ->
result requests.

Loads the exported artifact (artifacts/frozen_swag_v2/, see
inference/export_frozen_artifact.py) once at startup, then reuses the same
FrozenDetector the CLI (inference/predict_video_frozen.py) uses, so the API and
CLI can never diverge on how a video is scored.

Switched off artifacts/resnet18_v1/ on 2026-08-04. That artifact was a resnet18
whose cross-generator performance had never been measured at all — its headline
0.9551 AUC was in-distribution (all 16 generators appear in train AND test). The
model served now is measured on 17 generators it has never seen, including
Sora 2, Kling 2.1 and Veo 3.1, and ships a tuned threshold plus an isotonic
calibrator instead of a hardcoded `> 0.5`.

DEPLOYMENT POSTURE. This is built to run behind a public URL but is NOT open to
the public: if DETECTOR_ACCESS_TOKEN is set, every scoring request must present
it. Unset (the local-development default) the gate is off entirely, so nothing
about running it on a laptop changes. The gate exists because the model's own
disclosure says performance on an unseen generator is not predictable from its
numbers — that is a defensible thing to show people you have chosen, and a
harder thing to put in front of anonymous traffic.
"""

import json
import os
import secrets
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from inference.predict_video_frozen import FrozenDetector

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
ARTIFACT_DIR = Path(os.environ.get("DETECTOR_ARTIFACT", REPO_ROOT / "artifacts" / "frozen_swag_v2"))
FRONTEND_DIR = REPO_ROOT / "web" / "frontend"

# Unset => no gate, which is what a local run wants. Set => required on every scoring request.
ACCESS_TOKEN = os.environ.get("DETECTOR_ACCESS_TOKEN", "").strip()
COOKIE_NAME = "detector_access"

# A cap is load-bearing, not hygiene: uploads are streamed to a temp file and then handed to
# ffmpeg, so without one a single request can fill the container's disk. 150MB is generous for
# the ~10s clips this model reads — it scores ONE ~1s window regardless of length.
MAX_UPLOAD_BYTES = int(os.environ.get("DETECTOR_MAX_UPLOAD_MB", "150")) * 1024 * 1024
CHUNK = 1024 * 1024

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

# Same-origin by default now that FastAPI serves the frontend itself, so no wildcard is needed.
# DETECTOR_CORS_ORIGINS stays available for running the frontend from a separate dev server.
_origins = [o for o in os.environ.get("DETECTOR_CORS_ORIGINS", "").split(",") if o.strip()]
if _origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def require_access(request: Request):
    """Gate scoring behind a shared secret when one is configured.

    compare_digest rather than `==` so the comparison does not leak the token's prefix through
    timing. Accepts either the cookie set by /api/unlock or an X-Access-Token header, so the page
    and a curl/CI caller work the same way.
    """
    if not ACCESS_TOKEN:
        return
    supplied = request.headers.get("X-Access-Token") or request.cookies.get(COOKIE_NAME) or ""
    if not secrets.compare_digest(supplied, ACCESS_TOKEN):
        raise HTTPException(status_code=401, detail="Access code required.")


@app.get("/api/health")
def health():
    """Open deliberately: this is the platform's health check, and it reveals nothing."""
    return {"status": "ok", "artifact": STATE["manifest"]["artifact_name"]}


@app.get("/api/config")
def config():
    """What the page needs before it can render: whether to ask for an access code at all."""
    return {"gated": bool(ACCESS_TOKEN), "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024)}


@app.post("/api/unlock")
def unlock(response: Response, payload: dict):
    if not ACCESS_TOKEN:
        return {"ok": True}
    if not secrets.compare_digest(str(payload.get("token", "")), ACCESS_TOKEN):
        raise HTTPException(status_code=401, detail="That access code is not valid.")
    # HttpOnly so page scripts cannot read it back out; SameSite=Lax is enough for a form post
    # from the same origin. secure=True once it is behind Fly's TLS, which it always is.
    response.set_cookie(COOKIE_NAME, ACCESS_TOKEN, httponly=True, samesite="lax",
                        secure=bool(os.environ.get("DETECTOR_HTTPS")), max_age=60 * 60 * 24 * 30)
    return {"ok": True}


@app.get("/api/performance", dependencies=[Depends(require_access)])
def performance():
    """Per-generator measured performance, split by whether the generator was in training.

    Exposed as its own endpoint because the agreed disclosure is a *table*, not a number: the
    aggregate blends near-perfect and near-coin-flip behaviour into a figure that describes
    neither. A client that wants to be honest with its users needs the breakdown.
    """
    m = STATE["manifest"]
    return {
        "artifact_name": m["artifact_name"],
        "threshold": m["threshold"],
        "target_fpr": m["target_fpr"],
        "realised_fpr_on_held_out_real_video": m["realised_fpr_on_test"],
        "per_generator": m["per_generator"],
        "summary": m["summary"],
        "known_limitations": m["known_limitations"],
        "canonical_profile": m.get("canonical_profile"),
    }


@app.post("/api/predict", dependencies=[Depends(require_access)])
async def predict(video: UploadFile = File(...)):
    manifest = STATE["manifest"]

    suffix = Path(video.filename or "upload").suffix or ".mp4"
    written = 0
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        # Streamed with a running total rather than shutil.copyfileobj, so an oversized upload is
        # refused partway instead of after the whole thing has landed on disk.
        while chunk := await video.read(CHUNK):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                tmp.close()
                tmp_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"Video is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)}MB limit.")
            tmp.write(chunk)

    try:
        raw, info = STATE["detector"].score_video(tmp_path, with_preview=True)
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
        # The upload's own encoding, measured before canonicalization rewrote it. Carries its own
        # `basis` field saying it is a metadata heuristic — the UI must not imply otherwise.
        "input_quality": info.get("input_quality"),
        # The eight frames and seven inter-frame differences the model actually read. Shown in
        # the UI so a verdict is accompanied by its evidence rather than asserted alone.
        "preview": info.get("preview"),
        "model": manifest["artifact_name"],
        "caveat": manifest["known_limitations"],
    }


# Mounted last so the API routes above win. The frontend is served from the same origin as the
# API, which removes the hardcoded localhost:8000 the standalone page used to carry.
if FRONTEND_DIR.exists():
    @app.get("/")
    def index():
        return FileResponse(FRONTEND_DIR / "index.html")

    app.mount("/", StaticFiles(directory=FRONTEND_DIR), name="frontend")
