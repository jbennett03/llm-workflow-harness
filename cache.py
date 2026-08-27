"""A small in-process TTL cache for model responses.

Keeps repeated or near-duplicate prompts from re-triggering a full model
call, which cuts both latency and cost on workflows that reuse the same
sub-prompts across steps.
"""

from __future__ import annotations

import hashlib
import time
from typing import Optional

from src.config import settings


class TTLCache:
    def __init__(self, ttl_seconds: int | None = None) -> None:
        self.ttl_seconds = settings.cache_ttl_seconds if ttl_seconds is None else ttl_seconds
        self._store: dict[str, tuple[float, str]] = {}

    @staticmethod
    def make_key(*parts: str) -> str:
        joined = "||".join(parts)
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[str]:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: str, value: str) -> None:
        self._store[key] = (time.monotonic() + self.ttl_seconds, value)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


response_cache = TTLCache()
