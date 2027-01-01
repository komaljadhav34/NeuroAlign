"""
NeuroAlign configuration.
All constants, paths, runtime settings and tuning parameters live here.
Runtime settings are read from environment variables (or a `.env` file
in the project root).
"""
import logging
import os
import sys
from pathlib import Path

# Third-party libs (e.g. DeepFace) log emoji; on Windows consoles using a
# legacy code page (cp1252) that raises UnicodeEncodeError mid-inference.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

from dotenv import load_dotenv

# ── Paths ──
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"

load_dotenv(BASE_DIR / ".env")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# ── Logging ──
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
)

# ── Server ──
HOST = os.getenv("HOST", "0.0.0.0")
PORT = _env_int("PORT", 8000)
# Comma-separated list of allowed CORS origins. Empty = same-origin only.
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]

# ── Feature flags ──
FACIAL_ENABLED = _env_bool("FACIAL_ENABLED", True)

# ── Request limits ──
MAX_MESSAGE_CHARS = _env_int("MAX_MESSAGE_CHARS", 4000)
MAX_KEYSTROKE_EVENTS = _env_int("MAX_KEYSTROKE_EVENTS", 2000)
MAX_FACIAL_FRAMES = _env_int("MAX_FACIAL_FRAMES", 8)
MAX_FRAME_BYTES = _env_int("MAX_FRAME_BYTES", 500_000)   # per base64 frame

# ── Sessions ──
SESSION_TTL_SECONDS = _env_int("SESSION_TTL_SECONDS", 3600)
MAX_SESSIONS = _env_int("MAX_SESSIONS", 1000)
MAX_HISTORY_MESSAGES = 40

# ── Gemini API ──
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
GEMINI_TIMEOUT_MS = _env_int("GEMINI_TIMEOUT_MS", 30_000)

# ── Keystroke DL model paths (CNN-LSTM, 4-class) ──
KEYSTROKE_DEPLOY_MODEL_PATH   = MODELS_DIR / "keystroke_deploy_model.pt"
KEYSTROKE_SEQ_MEAN_PATH       = MODELS_DIR / "keystroke_seq_mean.npy"
KEYSTROKE_SEQ_STD_PATH        = MODELS_DIR / "keystroke_seq_std.npy"
KEYSTROKE_STAT_MEAN_PATH      = MODELS_DIR / "keystroke_stat_mean.npy"
KEYSTROKE_STAT_STD_PATH       = MODELS_DIR / "keystroke_stat_std.npy"
KEYSTROKE_LABEL_ENCODER_PATH  = MODELS_DIR / "keystroke_label_encoder.pkl"
KEYSTROKE_USER_BASELINES_PATH = MODELS_DIR / "keystroke_user_baselines.pkl"

# ── Keystroke model constants (must match training) ──
MAX_SEQ_LEN  = 100
SEQ_FEAT_DIM = 12     # 7 timing + 4 key_type_onehot + 1 textType_flag
STAT_DIM     = 21     # mean + std + median for 7 timing cols
N_CLASSES    = 4

# ── Emotion → Valence/Arousal mapping ──
# Valence: -1 (negative) to +1 (positive)
# Arousal: -1 (calm) to +1 (excited/agitated)
EMOTION_VA_MAP = {
    # Keystroke 4-class emotions (CNN-LSTM model)
    "positive":    {"valence":  0.7, "arousal":  0.6},
    "angry":       {"valence": -0.6, "arousal":  0.9},
    "sad":         {"valence": -0.7, "arousal": -0.5},
    "neutral":     {"valence":  0.0, "arousal":  0.0},
    # Facial expression emotions (DeepFace)
    "happy":       {"valence":  0.8, "arousal":  0.7},
    # Text-derived (Gemini classifier / keyword fallback)
    "frustration": {"valence": -0.6, "arousal":  0.8},
    "anxiety":     {"valence": -0.5, "arousal":  0.6},
    "curiosity":   {"valence":  0.3, "arousal":  0.4},
    "excitement":  {"valence":  0.9, "arousal":  0.9},
    "joy":         {"valence":  0.8, "arousal":  0.7},
    "sadness":     {"valence": -0.7, "arousal": -0.5},
    "fear":        {"valence": -0.5, "arousal":  0.6},
    "disgust":     {"valence": -0.8, "arousal":  0.3},
    "anger":       {"valence": -0.6, "arousal":  0.9},
}

# ── Fusion: Dual-Scale Temporal Smoothing ──
#   Message-scale (fast): tracks moment-to-moment reactions
#   Session-scale (slow): tracks overall conversation mood
MESSAGE_ALPHA = 0.4    # Fast EMA — reacts to individual messages
SESSION_ALPHA = 0.1    # Slow EMA — captures session-level mood
SCALE_BLEND = 0.6      # 60% message-scale + 40% session-scale

# Signals below this dynamic confidence are discarded entirely
CONFIDENCE_THRESHOLD = 0.3
