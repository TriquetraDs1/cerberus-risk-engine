"""A small in-process answer cache.

The key includes a fingerprint of the data behind the answer (latest decision, report files,
graph status), so "how many were blocked" is never served from before the latest block. Only
opening questions are cached: a follow-up depends on the conversation before it.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict


def make_key(role: str, question: str, data_version: str) -> str:
    normalised = re.sub(r"\s+", " ", question.lower()).strip(" ?.!")
    return hashlib.sha256(f"{role}\x00{data_version}\x00{normalised}".encode()).hexdigest()


class AnswerCache:
    def __init__(self, ttl_seconds: float = 300, max_entries: int = 256) -> None:
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._items: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str, now: float | None = None):
        now = time.monotonic() if now is None else now
        with self._lock:
            item = self._items.get(key)
            if item is None or now - item[0] >= self.ttl:
                self._items.pop(key, None)
                return None
            self._items.move_to_end(key)
            return item[1]

    def put(self, key: str, value: object, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            self._items[key] = (now, value)
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)
