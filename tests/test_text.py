import pytest

import llm_client
from text_analyzer import analyze_text


def test_offline_mode_active():
    assert not llm_client.is_configured()


@pytest.mark.parametrize("msg,emotion", [
    ("ugh this stupid error again", "frustration"),
    ("I feel so sad and hopeless", "sadness"),
    ("wow this is awesome!", "joy"),
    ("I'm worried and overwhelmed", "anxiety"),
    ("what is the capital of France", "neutral"),
    ("whatever you think", "neutral"),  # 'hate' must not match inside 'whatever'
])
def test_keyword_fallback(msg, emotion):
    r = analyze_text(msg)
    assert r["emotion"] == emotion
    assert r["message_length"] == len(msg)
    assert r["source"].startswith("text")


def test_empty_message():
    assert analyze_text("   ")["source"] == "text_empty"


@pytest.mark.parametrize("raw,expected", [
    ('{"emotion":"joy","valence":0.8,"arousal":0.7,"confidence":0.9}', "joy"),
    ('```json\n{"emotion":"anger","valence":-0.6,"arousal":0.9}\n```', "anger"),
    ('Sure! {"emotion":"rage","valence":"x","arousal":9}', "neutral"),
])
def test_classifier_parsing_and_normalisation(raw, expected):
    r = llm_client._normalize_classification(llm_client._parse_gemini_response(raw))
    assert r["emotion"] == expected
    assert -1 <= r["valence"] <= 1 and -1 <= r["arousal"] <= 1
    assert 0 <= r["confidence"] <= 1


@pytest.mark.parametrize("raw", [None, "", "no json here", "[1,2]"])
def test_classifier_parse_errors(raw):
    with pytest.raises(Exception):
        llm_client._parse_gemini_response(raw)


def test_mock_response_never_empty():
    assert llm_client.generate_chat_response([{"role": "user", "content": "hi"}])
    assert llm_client.generate_chat_response([])
