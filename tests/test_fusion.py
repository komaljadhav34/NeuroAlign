import pytest

from fusion import FusionEngine


def sig(source, emotion, v, a, conf, **extra):
    return {"source": source, "emotion": emotion, "valence": v, "arousal": a,
            "confidence": conf, **extra}


def test_empty_signals_returns_neutral_state():
    state = FusionEngine().fuse([])
    assert state["zone"] == "neutral"
    assert state["valence"] == 0.0


def test_strong_negative_text_moves_to_negative_high():
    fe = FusionEngine()
    for _ in range(5):
        state = fe.fuse([sig("text", "frustration", -0.6, 0.8, 0.9, message_length=40)])
    assert state["zone"] == "negative_high"
    assert state["emotion"] == "frustration"
    assert state["effective_weights"] == {"text": 1.0}


def test_filtered_signal_gets_zero_effective_weight():
    fe = FusionEngine()
    state = fe.fuse([
        sig("text", "joy", 0.8, 0.7, 0.9, message_length=40),
        sig("keystroke", "sad", -0.7, -0.5, 0.9, n_keystrokes=2),  # too few keys → filtered
    ])
    assert state["effective_weights"]["keystroke"] == 0.0
    assert state["effective_weights"]["text"] == 1.0


def test_all_signals_below_threshold_keeps_previous_state():
    fe = FusionEngine()
    state = fe.fuse([sig("text", "joy", 0.8, 0.7, 0.9, message_length=1)])
    assert state["valence"] == 0.0
    assert fe.history == []


@pytest.mark.parametrize("bad", [None, "abc", float("nan"), float("inf"), 5.0])
def test_garbage_values_are_sanitised(bad):
    fe = FusionEngine()
    state = fe.fuse([sig("text", "joy", bad, bad, 0.9, message_length=40)])
    assert -1.0 <= state["valence"] <= 1.0
    assert -1.0 <= state["arousal"] <= 1.0


def test_zone_boundaries():
    z = FusionEngine.classify_zone
    assert z(0.2, 0.1) == "positive_high"
    assert z(0.2, -0.1) == "positive_low"
    assert z(-0.2, 0.1) == "negative_high"
    assert z(-0.2, -0.1) == "negative_low"
    assert z(0.0, 0.9) == "neutral"


def test_reset_and_history_cap():
    fe = FusionEngine()
    for _ in range(150):
        fe.fuse([sig("text", "joy", 0.8, 0.7, 0.9, message_length=40)])
    assert len(fe.history) == 100
    fe.reset()
    assert fe.history == [] and fe.current_valence == 0.0
