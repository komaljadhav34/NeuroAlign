import base64

import cv2
import numpy as np
import pytest

import facial_engine as fe


def jpeg_b64(img):
    ok, buf = cv2.imencode(".jpg", img)
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


class FakeDeepFace:
    def __init__(self, result):
        self.result = result

    def analyze(self, *a, **k):
        return self.result


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(fe, "_available", True)
    return monkeypatch


def test_no_frames_means_camera_off():
    r = fe.predict_facial_emotion([])
    assert r["camera_active"] is False and r["confidence"] == 0.0


def test_disabled_reports_unavailable():
    r = fe.predict_facial_emotion([jpeg_b64(np.zeros((10, 10, 3), np.uint8))])
    assert r["available"] is False


def test_happy_face_read(enabled):
    enabled.setattr(fe, "_deepface", FakeDeepFace([{
        "emotion": {"happy": 90.0, "neutral": 10.0}, "face_confidence": 0.9}]))
    frame = jpeg_b64(np.full((240, 320, 3), 128, np.uint8))
    r = fe.predict_facial_emotion([frame] * 3)
    assert r["emotion"] == "positive" and r["n_frames"] == 3
    assert r["valence"] > 0 and r["confidence"] == pytest.approx(0.9)


def test_no_face_detected_is_discarded(enabled):
    # DeepFace with enforce_detection=False returns confident junk when no face is found
    enabled.setattr(fe, "_deepface", FakeDeepFace([{
        "emotion": {"angry": 81.0, "neutral": 19.0}, "face_confidence": 0.0}]))
    r = fe.predict_facial_emotion([jpeg_b64(np.zeros((240, 320, 3), np.uint8))])
    assert r["confidence"] == 0.0 and r["camera_active"] is True


@pytest.mark.parametrize("bad", ["", "garbage!!", "data:image/jpeg;base64,AAAA", "x" * 600_000, None])
def test_bad_frames_do_not_crash(enabled, bad):
    enabled.setattr(fe, "_deepface", FakeDeepFace([{"emotion": {"happy": 99.0}, "face_confidence": 1.0}]))
    r = fe.predict_facial_emotion([bad])
    assert r["confidence"] == 0.0
