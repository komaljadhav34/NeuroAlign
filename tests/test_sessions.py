import time

from sessions import SessionStore, normalize_session_id


def test_normalize():
    assert normalize_session_id("abcdefgh") == "abcdefgh"
    assert normalize_session_id("short") == "default"
    assert normalize_session_id(None) == "default"
    assert normalize_session_id("bad id with spaces!") == "default"


def test_lru_cap():
    store = SessionStore(ttl_seconds=3600, max_sessions=3)
    for i in range(5):
        store.get(f"session{i:04d}")
    assert len(store) == 3


def test_ttl_expiry():
    store = SessionStore(ttl_seconds=1, max_sessions=10)
    s = store.get("sessionTTL01")
    s.history.append({"role": "user", "content": "x"})
    s.last_seen -= 5
    assert store.get("sessionTTL01").history == []


def test_history_cap():
    s = SessionStore().get("sessionCAP01")
    for i in range(50):
        s.add_turn(f"u{i}", f"a{i}")
    assert len(s.history) == 40
    assert s.history[-1]["content"] == "a49"
