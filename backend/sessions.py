"""
Per-user session store.

Each browser session gets its own fusion state and conversation history,
so concurrent users never see or influence each other's emotional state.
Sessions expire after SESSION_TTL_SECONDS of inactivity and the store is
capped at MAX_SESSIONS (least-recently-used sessions are evicted first).
"""
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from config import SESSION_TTL_SECONDS, MAX_SESSIONS, MAX_HISTORY_MESSAGES
from fusion import FusionEngine

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
DEFAULT_SESSION_ID = "default"


def normalize_session_id(raw: str | None) -> str:
    """Return a safe session id; anything malformed maps to the default."""
    if raw and SESSION_ID_RE.match(raw):
        return raw
    return DEFAULT_SESSION_ID


@dataclass
class Session:
    session_id: str
    fusion: FusionEngine = field(default_factory=FusionEngine)
    history: list = field(default_factory=list)
    last_seen: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": assistant_message})
        if len(self.history) > MAX_HISTORY_MESSAGES:
            del self.history[:-MAX_HISTORY_MESSAGES]

    def reset(self) -> None:
        self.fusion.reset()
        self.history.clear()


class SessionStore:
    def __init__(self, ttl_seconds: int = SESSION_TTL_SECONDS, max_sessions: int = MAX_SESSIONS):
        self._ttl = ttl_seconds
        self._max = max(1, max_sessions)
        self._sessions: "OrderedDict[str, Session]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str | None) -> Session:
        sid = normalize_session_id(session_id)
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            session = self._sessions.get(sid)
            if session is None:
                session = Session(session_id=sid)
                self._sessions[sid] = session
                while len(self._sessions) > self._max:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(sid)
            session.last_seen = now
            return session

    def drop(self, session_id: str | None) -> None:
        with self._lock:
            self._sessions.pop(normalize_session_id(session_id), None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _evict_expired(self, now: float) -> None:
        if self._ttl <= 0:
            return
        expired = [sid for sid, s in self._sessions.items() if now - s.last_seen > self._ttl]
        for sid in expired:
            del self._sessions[sid]


session_store = SessionStore()
