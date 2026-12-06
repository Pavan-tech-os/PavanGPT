"""In-memory conversation sessions, isolated by session id (unguessable random ids from the client).

This is deliberately simple and ready to be swapped for a database: the rest of the app only
uses get / set / clear. Sessions expire after a TTL and the oldest are evicted at max_sessions.
"""
import threading
import time
from collections import OrderedDict
from typing import List, Tuple

Turn = Tuple[str, str]  # (role, content)


class SessionStore:
    def __init__(self, ttl_seconds: int = 3600, max_sessions: int = 1000, max_turns: int = 40):
        self.ttl, self.max_sessions, self.max_turns = ttl_seconds, max_sessions, max_turns
        self._data: "OrderedDict[str, tuple[float, List[Turn]]]" = OrderedDict()
        self._lock = threading.Lock()

    def _purge(self) -> None:
        now = time.monotonic()
        for sid in [s for s, (ts, _) in self._data.items() if now - ts > self.ttl]:
            del self._data[sid]
        while len(self._data) > self.max_sessions:
            self._data.popitem(last=False)  # evict least recently updated

    def get(self, session_id: str) -> List[Turn]:
        with self._lock:
            self._purge()
            entry = self._data.get(session_id)
            return list(entry[1]) if entry else []

    def set(self, session_id: str, turns: List[Turn]) -> None:
        with self._lock:
            self._data[session_id] = (time.monotonic(), list(turns[-self.max_turns:]))
            self._data.move_to_end(session_id)
            self._purge()

    def clear(self, session_id: str) -> bool:
        with self._lock:
            return self._data.pop(session_id, None) is not None

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)
