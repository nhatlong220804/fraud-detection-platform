"""Velocity counters with one shared semantic, offline and online.

The Python count and the Redis count must produce the same number for the same
events. Any difference is training/serving skew, which is invisible until the
model quietly underperforms in production.
"""

from __future__ import annotations

import bisect
from collections import defaultdict, deque
from collections.abc import Iterable


def count_in_window(timestamps: Iterable[int], now: int, window: int) -> int:
    """Events with `now - window < t <= now`. The boundary is half open on purpose."""
    ordered = sorted(timestamps)
    start = bisect.bisect_right(ordered, now - window)
    end = bisect.bisect_right(ordered, now)
    return max(end - start, 0)


class InMemoryVelocity:
    """Reference implementation. The Redis version must match its numbers."""

    def __init__(self, windows: tuple[int, ...] = (60, 3600, 86_400)) -> None:
        self.windows = windows
        self._events: dict[str, deque[int]] = defaultdict(deque)

    def add(self, entity: str, timestamp: int) -> None:
        events = self._events[entity]
        events.append(timestamp)
        if len(events) > 1 and events[-2] > timestamp:
            ordered = sorted(events)
            events.clear()
            events.extend(ordered)

    def count(self, entity: str, now: int, window: int) -> int:
        events = self._events[entity]
        if not events:
            return 0
        # Prune against the largest window only: dropping what a 60s query does not
        # need would silently break the 1h query on the same entity.
        horizon = now - max(self.windows)
        while events and events[0] <= horizon:
            events.popleft()
        return sum(1 for timestamp in events if now - window < timestamp <= now)

    def counts(self, entity: str, now: int) -> dict[str, int]:
        return {f"velocity_{window}s": self.count(entity, now, window) for window in self.windows}
