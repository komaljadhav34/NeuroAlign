"""
NeuroAlign — FastAPI server.

Pipeline per chat message:
  message + keystrokes + facial frames
  → emotion detection (text / keystroke / facial)
  → confidence-weighted fusion (per session)
  → emotionally adapted LLM response
"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Header, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    FRONTEND_DIR, CORS_ORIGINS, HOST, PORT,
    MAX_MESSAGE_CHARS, MAX_KEYSTROKE_EVENTS, MAX_FACIAL_FRAMES, MAX_FRAME_BYTES,
)
import facial_engine  # noqa: E402
import keystroke_engine  # noqa: E402
import llm_client  # noqa: E402
from text_analyzer import analyze_text  # noqa: E402
from keystroke_engine import predict_keystroke_emotion  # noqa: E402
from facial_engine import predict_facial_emotion  # noqa: E402
from llm_adapter import generate_response  # noqa: E402
from sessions import session_store, normalize_session_id  # noqa: E402

log = logging.getLogger("neuroalign")

APP_NAME = "NeuroAlign"
APP_VERSION = "1.1.0"


# ── App lifecycle ──
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("=" * 56)
    log.info("  %s v%s starting", APP_NAME, APP_VERSION)
    log.info("  Keystroke model: %s", "loaded" if keystroke_engine.KS_AVAILABLE else "UNAVAILABLE")
    log.info("  Gemini: %s", "configured" if llm_client.is_configured() else "offline fallback")
    # Pre-load DeepFace weights in a worker thread so the loop stays responsive.
    await run_in_threadpool(facial_engine.warmup)
    log.info("  Ready (API docs at /docs)")
    log.info("=" * 56)
    yield


app = FastAPI(title=APP_NAME, version=APP_VERSION, lifespan=lifespan)

if CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Session-ID"],
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    log.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# ── Request models ──
class KeystrokeEvent(BaseModel):
    keyCode: int = Field(0, ge=0, le=1024)
    keyDown: float
    keyUp:   Optional[float] = None


class ChatRequest(BaseModel):
    message:          str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    keystroke_events: List[KeystrokeEvent] = Field(default_factory=list, max_length=MAX_KEYSTROKE_EVENTS)
    facial_frames:    List[str] = Field(default_factory=list, max_length=MAX_FACIAL_FRAMES)
    session_id:       Optional[str] = None

    @field_validator("message")
    @classmethod
    def message_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message must not be blank")
        return v

    @field_validator("facial_frames")
    @classmethod
    def frames_not_too_large(cls, v: List[str]) -> List[str]:
        for frame in v:
            if len(frame) > MAX_FRAME_BYTES:
                raise ValueError(f"each facial frame must be at most {MAX_FRAME_BYTES} bytes")
        return v


class TelemetryRequest(BaseModel):
    events:     List[KeystrokeEvent] = Field(default_factory=list, max_length=MAX_KEYSTROKE_EVENTS)
    session_id: Optional[str] = None


def _resolve_session_id(header_value: Optional[str], body_value: Optional[str] = None) -> str:
    return normalize_session_id(body_value or header_value)


# ── Chat endpoint ──
def _run_chat_pipeline(req: ChatRequest, session_id: str) -> dict:
    """Blocking pipeline (model inference + LLM call); runs in a worker thread."""
    session = session_store.get(session_id)
    events = [e.model_dump() for e in req.keystroke_events]

    # Signal 1: text sentiment
    text_result = analyze_text(req.message)
    signals = [text_result]

    # Signal 2: keystroke dynamics
    ks_result = None
    if events:
        ks_result = predict_keystroke_emotion(events, uid=session.session_id)
        signals.append(ks_result)

    # Signal 3: facial expression (only fused when the camera produced a real read)
    facial_result = predict_facial_emotion(req.facial_frames)
    if facial_result.get("camera_active") and facial_result.get("confidence", 0) > 0:
        signals.append(facial_result)

    # Fusion + LLM are serialised per session so turns stay ordered.
    with session.lock:
        fused_state = session.fusion.fuse(signals)
        llm_result = generate_response(req.message, fused_state, list(session.history))
        session.add_turn(req.message, llm_result["response"])

    return {
        "response":        llm_result["response"],
        "emotional_state": fused_state,
        "adaptation":      llm_result["adaptation"],
        "signals": {
            "text":      text_result,
            "keystroke": ks_result,
            "facial":    facial_result,
        },
        "session_id": session.session_id,
    }


@app.post("/api/chat")
async def chat(request: ChatRequest, x_session_id: Optional[str] = Header(None)):
    session_id = _resolve_session_id(x_session_id, request.session_id)
    return await run_in_threadpool(_run_chat_pipeline, request, session_id)


# ── Background telemetry (desktop tracker) ──
@app.post("/api/telemetry/keystrokes")
async def background_keystrokes(payload: TelemetryRequest,
                                x_session_id: Optional[str] = Header(None)):
    """
    Receives keystrokes from the optional desktop tracker (global_tracker.py).
    Updates the rolling typing baseline without invoking the LLM.
    """
    session_id = _resolve_session_id(x_session_id, payload.session_id)
    events = [e.model_dump() for e in payload.events]
    accepted = len(keystroke_engine.sanitize_events(events))
    if accepted:
        await run_in_threadpool(predict_keystroke_emotion, events, session_id)
    return {"status": "success", "accepted": accepted, "session_id": session_id}


# ── Status / health ──
@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "version": APP_VERSION,
        "components": {
            "keystroke_model": keystroke_engine.KS_AVAILABLE,
            "facial_model":    facial_engine.is_available(),
            "gemini":          llm_client.is_configured(),
        },
    }


@app.get("/api/status")
async def status(x_session_id: Optional[str] = Header(None)):
    session = session_store.get(_resolve_session_id(x_session_id))
    with session.lock:
        return {
            "emotional_state": session.fusion.current_state(),
            "fusion_history":  session.fusion.history[-10:],
        }


# ── Reset ──
@app.post("/api/reset")
async def reset(x_session_id: Optional[str] = Header(None)):
    session = session_store.get(_resolve_session_id(x_session_id))
    with session.lock:
        session.reset()
    keystroke_engine.reset_user_baseline(session.session_id)
    return {"status": "reset"}


# ── Serve frontend ──
@app.get("/", include_in_schema=False)
async def serve_frontend():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return JSONResponse({"message": "Frontend not found. API running.", "docs": "/docs"})


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=HOST, port=PORT)
