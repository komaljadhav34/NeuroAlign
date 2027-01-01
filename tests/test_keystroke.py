import random

import pytest

import keystroke_engine as ke

pytestmark = pytest.mark.skipif(not ke.KS_AVAILABLE, reason="keystroke model not loadable")


def make_events(n=60, seed=0, dwell=(0.06, 0.12), gap=(0.08, 0.2)):
    rng = random.Random(seed)
    t, out = 0.0, []
    for _ in range(n):
        d = rng.uniform(*dwell)
        out.append({"keyCode": rng.choice(range(65, 91)), "keyDown": t, "keyUp": t + d})
        t += rng.uniform(*gap)
    return out


def test_prediction_shape_and_label():
    r = ke.predict_keystroke_emotion(make_events(), uid="test_user_1", update_baseline=False)
    assert r["source"] == "keystroke"
    assert r["emotion"] in set(ke.ks_label_encoder.classes_)
    assert 0.0 <= r["confidence"] <= 1.0
    assert r["n_keystrokes"] == 60


def test_insufficient_data():
    r = ke.predict_keystroke_emotion(make_events(3), uid="test_user_2")
    assert r["source"] == "keystroke_insufficient_data"
    assert r["confidence"] == 0.0


def test_malformed_events_are_dropped():
    events = make_events(10) + [
        {"keyCode": "x", "keyDown": 1, "keyUp": 2},
        {"keyCode": 65, "keyDown": None, "keyUp": 1},
        {"keyCode": 65, "keyDown": 5.0, "keyUp": 4.0},       # up before down
        {"keyCode": 65, "keyDown": 0.0, "keyUp": 99.0},      # stuck key
        {"keyCode": 65, "keyDown": float("nan"), "keyUp": 1},
        "not-a-dict",
    ]
    assert len(ke.sanitize_events(events)) == 10
    r = ke.predict_keystroke_emotion(events, uid="test_user_3")
    assert r["n_keystrokes"] == 10


def test_unsorted_events_are_sorted():
    ev = make_events(20)
    shuffled = ev[:]
    random.Random(1).shuffle(shuffled)
    assert ke.sanitize_events(shuffled) == ke.sanitize_events(ev)


def test_rolling_baseline_updates_and_resets():
    uid = "test_user_baseline"
    ke.reset_user_baseline(uid)
    before = ke._get_baseline(uid).copy()
    ke.predict_keystroke_emotion(make_events(), uid=uid)
    after = ke._get_baseline(uid)
    assert not (before == after).all()
    ke.reset_user_baseline(uid)
    assert (ke._get_baseline(uid) == before).all()
