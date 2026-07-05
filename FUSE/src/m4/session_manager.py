"""
SessionManager - M4 Session Lifecycle Management

TTL-based expiry and M3 history cleanup with LRU eviction.
"""

import time
from typing import Dict, List, Optional, Any
from collections import OrderedDict


class SessionManager:
    """Session lifecycle management with TTL and M3 history cleanup."""

    def __init__(self, ttl_seconds: int = 1800, max_sessions: int = 1000):
        self.ttl: int = ttl_seconds
        self.max_sessions: int = max_sessions
        self._timestamps: Dict[str, float] = {}
        self._data: OrderedDict[str, dict] = OrderedDict()

    def touch(self, session_id: str) -> None:
        """Update session active timestamp."""
        self._timestamps[session_id] = time.time()

    def get(self, session_id: str) -> Optional[dict]:
        """Get cached data for session."""
        return self._data.get(session_id)

    def put(self, session_id: str, data: dict) -> None:
        """Store session data with LRU eviction."""
        if session_id in self._data:
            self._data.move_to_end(session_id)
        self._data[session_id] = data
        self.touch(session_id)
        while len(self._data) > self.max_sessions:
            evicted_id: str
            evicted_id, _ = self._data.popitem(last=False)
            self._timestamps.pop(evicted_id, None)

    def cleanup_expired(self) -> List[str]:
        """Clean up expired sessions. Returns list of expired session_ids."""
        now: float = time.time()
        expired: List[str] = [
            sid for sid, ts in self._timestamps.items() if now - ts > self.ttl
        ]
        for sid in expired:
            self._timestamps.pop(sid, None)
            self._data.pop(sid, None)
        return expired

    def cleanup_m3_histories(
        self, m3_pipeline: Any, expired_session_ids: List[str]
    ) -> None:
        """Synchronously clean M3 CognitivePipeline histories."""
        for sid in expired_session_ids:
            m3_pipeline.histories.pop(sid, None)

    def get_history(self, session_id: str) -> Optional[dict]:
        """Alias for get(). Used by /history endpoint."""
        return self.get(session_id)
