"""
Multimodal Fusion Engine — merges emotion signals from text, keystroke,
and facial into a unified emotional state (valence / arousal / zone).

One FusionEngine instance is kept per user session (see sessions.py).
"""
import math

from config import (
    MESSAGE_ALPHA, SESSION_ALPHA, SCALE_BLEND,
    CONFIDENCE_THRESHOLD,
)

MAX_FUSION_HISTORY = 100


def _num(value, default: float = 0.0, lo: float = -1.0, hi: float = 1.0) -> float:
    """Coerce to a finite float clamped to [lo, hi]."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(lo, min(hi, f))


def _source_family(signal: dict) -> str:
    return str(signal.get("source") or "unknown").split("_")[0]


class FusionEngine:
    def __init__(self):
        self.reset()

    def reset(self):
        self.msg_valence     = 0.0
        self.msg_arousal     = 0.0
        self.ses_valence     = 0.0
        self.ses_arousal     = 0.0
        self.current_valence = 0.0
        self.current_arousal = 0.0
        self.current_emotion = "neutral"
        self.history: list[dict] = []

    def _compute_dynamic_confidence(self, signal: dict) -> float:
        source     = _source_family(signal)
        model_conf = _num(signal.get("confidence", 0.5), 0.0, 0.0, 1.0)

        if source == "text":
            msg_len       = _num(signal.get("message_length", 20), 20, 0, 1e9)
            length_factor = min(msg_len / 20.0, 1.0)
            return model_conf * length_factor

        if source == "keystroke":
            n_keys        = _num(signal.get("n_keystrokes", 0), 0, 0, 1e9)
            key_factor    = min(n_keys / 50.0, 1.0)
            error_ratio   = _num(signal.get("error_ratio", 0.0), 0.0, 0.0, 1.0)
            error_penalty = max(1.0 - (error_ratio * 0.3), 0.5)
            return model_conf * key_factor * error_penalty

        if source == "facial":
            # More frames = more stable read; peaks at 3 frames
            n_frames     = _num(signal.get("n_frames", 1), 1, 0, 1e9)
            frame_factor = min(n_frames / 3.0, 1.0)
            return model_conf * frame_factor

        return model_conf * 0.3

    def fuse(self, signals: list) -> dict:
        if not signals:
            return self.current_state()

        # Step 1: Dynamic confidence per signal (and sanitised VA values)
        enriched = []
        for s in signals:
            enriched.append({
                **s,
                "valence": _num(s.get("valence", 0.0)),
                "arousal": _num(s.get("arousal", 0.0)),
                "dynamic_confidence": self._compute_dynamic_confidence(s),
            })

        # Step 2: Filter by threshold
        valid = [s for s in enriched if s["dynamic_confidence"] >= CONFIDENCE_THRESHOLD]
        if not valid:
            return self.current_state(signals=enriched)

        # Step 3: Confidence-weighted average in VA space
        total_weight = sum(s["dynamic_confidence"] for s in valid)
        raw_valence  = sum(s["dynamic_confidence"] * s["valence"] for s in valid) / total_weight
        raw_arousal  = sum(s["dynamic_confidence"] * s["arousal"] for s in valid) / total_weight
        best_emotion = max(valid, key=lambda s: s["dynamic_confidence"]).get("emotion") or "neutral"

        # Step 4: Dual-scale EMA smoothing
        self.msg_valence = MESSAGE_ALPHA * raw_valence + (1 - MESSAGE_ALPHA) * self.msg_valence
        self.msg_arousal = MESSAGE_ALPHA * raw_arousal + (1 - MESSAGE_ALPHA) * self.msg_arousal
        self.ses_valence = SESSION_ALPHA * raw_valence + (1 - SESSION_ALPHA) * self.ses_valence
        self.ses_arousal = SESSION_ALPHA * raw_arousal + (1 - SESSION_ALPHA) * self.ses_arousal

        self.current_valence = SCALE_BLEND * self.msg_valence + (1 - SCALE_BLEND) * self.ses_valence
        self.current_arousal = SCALE_BLEND * self.msg_arousal + (1 - SCALE_BLEND) * self.ses_arousal
        self.current_emotion = best_emotion

        # Step 5: Effective weights — signals discarded in step 2 contribute 0
        valid_ids = {id(s) for s in valid}
        effective_weights: dict[str, float] = {}
        for s in enriched:
            src = _source_family(s)
            w = s["dynamic_confidence"] / total_weight if id(s) in valid_ids else 0.0
            effective_weights[src] = round(effective_weights.get(src, 0.0) + w, 3)

        state = self.current_state(signals=enriched, effective_weights=effective_weights)
        self.history.append(state)
        if len(self.history) > MAX_FUSION_HISTORY:
            self.history = self.history[-MAX_FUSION_HISTORY:]
        return state

    @staticmethod
    def classify_zone(valence: float, arousal: float) -> str:
        if valence > 0.15:
            return "positive_high" if arousal > 0.0 else "positive_low"
        if valence < -0.15:
            return "negative_high" if arousal > 0.0 else "negative_low"
        return "neutral"

    # Backwards-compatible alias
    _classify_zone = classify_zone

    def current_state(self, signals: list | None = None,
                      effective_weights: dict | None = None) -> dict:
        return {
            "valence":  round(self.current_valence, 3),
            "arousal":  round(self.current_arousal, 3),
            "emotion":  self.current_emotion,
            "zone":     self.classify_zone(self.current_valence, self.current_arousal),
            "signals":  [
                {
                    "source":             s.get("source"),
                    "emotion":            s.get("emotion"),
                    "confidence":         round(_num(s.get("confidence", 0), 0.0, 0.0, 1.0), 3),
                    "dynamic_confidence": round(s.get("dynamic_confidence", 0.0), 3),
                }
                for s in (signals or [])
            ],
            "effective_weights": effective_weights or {},
            "smoothing": {
                "message_scale": {
                    "valence": round(self.msg_valence, 3),
                    "arousal": round(self.msg_arousal, 3),
                },
                "session_scale": {
                    "valence": round(self.ses_valence, 3),
                    "arousal": round(self.ses_arousal, 3),
                },
            },
        }

    # Backwards-compatible alias
    _current_state = current_state
