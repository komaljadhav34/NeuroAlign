"""
Facial Expression Engine — NeuroAlign
Uses the DeepFace pretrained emotion model. No training needed.
Returns signals in the same format as the keystroke engine
so fusion.py can consume them directly.
"""
import base64
import binascii
import logging
import threading
from collections import Counter

import numpy as np

from config import FACIAL_ENABLED, MAX_FRAME_BYTES

log = logging.getLogger("facial_engine")

# Lazy import — DeepFace loads slowly, do it once on first call.
_deepface = None
_available = FACIAL_ENABLED
_import_lock = threading.Lock()
_analyze_lock = threading.Lock()   # serialise model calls (shared session, bounded memory)


def _get_deepface():
    global _deepface, _available
    if _deepface is None:
        with _import_lock:
            if _deepface is None:
                try:
                    from deepface import DeepFace
                    _deepface = DeepFace
                except Exception as e:
                    _available = False
                    log.error("DeepFace unavailable - facial detection disabled: %s", e)
                    raise
    return _deepface


def is_available() -> bool:
    return _available


# DeepFace 7 emotions → your 4 classes → valence/arousal
EMOTION_MAP = {
    'happy':    ('positive_high',  0.7,  0.6),
    'surprise': ('positive_high',  0.5,  0.7),
    'neutral':  ('neutral',        0.0,  0.0),
    'sad':      ('negative_low',  -0.5, -0.4),
    'fear':     ('negative_low',  -0.4, -0.3),
    'angry':    ('negative_high', -0.6,  0.8),
    'disgust':  ('negative_high', -0.5,  0.6),
}


def _decode_frame(b64_string: str):
    """Decode base64 JPEG from browser canvas → OpenCV BGR numpy array."""
    try:
        import cv2
        if not isinstance(b64_string, str) or len(b64_string) > MAX_FRAME_BYTES:
            return None
        if ',' in b64_string:
            b64_string = b64_string.split(',', 1)[1]
        img_bytes = base64.b64decode(b64_string, validate=False)
        if not img_bytes:
            return None
        nparr = np.frombuffer(img_bytes, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except (binascii.Error, ValueError, Exception):
        return None


def _preprocess(frame):
    """CLAHE lighting normalization — handles dark rooms and bright windows."""
    try:
        import cv2
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    except Exception:
        return frame


def _analyze_frame(frame):
    """
    Analyze one frame. Returns (zone, valence, arousal, confidence)
    or neutral fallback on any failure.
    """
    if frame is None or not isinstance(frame, np.ndarray):
        return 'neutral', 0.0, 0.0, 0.0
    try:
        frame = _preprocess(frame)
        deepface = _get_deepface()
        with _analyze_lock:
            result = deepface.analyze(
                frame,
                actions=['emotion'],
                enforce_detection=False,
                silent=True
            )
        if isinstance(result, list):
            result = result[0]
        # With enforce_detection=False DeepFace classifies the WHOLE image when
        # no face is found (face_confidence == 0) and can return a confident
        # but meaningless emotion (e.g. a black frame → "angry 81%"). Discard it.
        if float(result.get('face_confidence', 1.0) or 0.0) <= 0.0:
            return 'neutral', 0.0, 0.0, 0.0
        emotions   = result['emotion']              # {emotion: score 0-100}
        if not emotions:
            return 'neutral', 0.0, 0.0, 0.0
        dominant   = max(emotions, key=emotions.get)
        confidence = emotions[dominant] / 100.0

        if confidence < 0.40:                       # ambiguous — no clear face
            return 'neutral', 0.0, 0.0, confidence * 0.3

        zone, valence, arousal = EMOTION_MAP.get(
            dominant, ('neutral', 0.0, 0.0)
        )
        return zone, valence, arousal, confidence

    except Exception as e:
        log.debug("Frame analysis failed: %s", e)
        return 'neutral', 0.0, 0.0, 0.0


def predict_facial_emotion(b64_frames: list) -> dict:
    """
    Main entry point called from main.py.

    b64_frames: list of base64 JPEG strings captured from browser webcam.

    Returns a signal dict in the SAME FORMAT as keystroke engine
    so fusion.py.fuse() works with zero changes:
      {
        source, emotion, zone, valence, arousal,
        confidence, dynamic_confidence (set by fusion),
        n_frames, camera_active
      }
    """
    if not b64_frames:
        return _neutral_signal(camera_active=False)
    if not _available:
        return _neutral_signal(camera_active=True, available=False)

    results = []
    for b64 in b64_frames:
        frame = _decode_frame(b64)
        if frame is not None:
            results.append(_analyze_frame(frame))

    # Keep only confident reads
    valid = [r for r in results if r[3] > 0.30]

    if not valid:
        return _neutral_signal(camera_active=True)

    # Weighted average by confidence
    total_conf = sum(r[3] for r in valid)
    avg_v      = sum(r[1] * r[3] for r in valid) / total_conf
    avg_a      = sum(r[2] * r[3] for r in valid) / total_conf
    avg_conf   = total_conf / len(valid)

    # Dominant zone by weighted vote
    votes = Counter()
    for zone, v, a, c in valid:
        votes[zone] += c
    dominant_zone = votes.most_common(1)[0][0]

    # Map zone back to simple emotion label for display
    zone_to_emotion = {
        'positive_high': 'positive',
        'positive_low':  'positive',
        'negative_high': 'angry',
        'negative_low':  'sad',
        'neutral':       'neutral',
    }

    return {
        'source':        'facial',
        'emotion':       zone_to_emotion.get(dominant_zone, 'neutral'),
        'zone':          dominant_zone,
        'valence':       round(float(avg_v), 3),
        'arousal':       round(float(avg_a), 3),
        'confidence':    round(float(avg_conf), 3),
        'n_frames':      len(valid),
        'camera_active': True,
        'available':     True,
    }


def _neutral_signal(camera_active: bool, available: bool = True) -> dict:
    return {
        'available':     available,
        'source':        'facial',
        'emotion':       'neutral',
        'zone':          'neutral',
        'valence':       0.0,
        'arousal':       0.0,
        'confidence':    0.0,
        'n_frames':      0,
        'camera_active': camera_active,
    }


def warmup():
    """Pre-load DeepFace weights at server startup (first call downloads/loads the model)."""
    global _available
    if not FACIAL_ENABLED:
        log.info("Facial detection disabled via FACIAL_ENABLED=false")
        return
    try:
        log.info("Warming up DeepFace model...")
        dummy = np.zeros((240, 320, 3), dtype=np.uint8)
        deepface = _get_deepface()
        with _analyze_lock:
            deepface.analyze(dummy, actions=['emotion'], enforce_detection=False, silent=True)
        log.info("DeepFace ready")
    except Exception as e:
        _available = False
        log.error("DeepFace warmup failed - facial detection disabled: %s", e)
