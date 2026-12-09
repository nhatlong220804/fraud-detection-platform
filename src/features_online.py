"""Velocity counters with one shared semantic, offline and online.

The Python count and the Redis count must produce the same number for the same
events. Any difference is training/serving skew, which is invisible until the
model quietly underperforms in production.
"""

from __future__ import annotations

import bisect
from collections import defaultdict, deque
from collections.abc import Iterable

import pandas as pd


def count_in_window(timestamps: Iterable[int], now: int, window: int) -> int:
    """Events with `now - window < t <= now`. The boundary is half open on purpose."""
    ordered = sorted(timestamps)
    start = bisect.bisect_right(ordered, now - window)
    end = bisect.bisect_right(ordered, now)
    return max(end - start, 0)


class RedisVelocity:
    """Same contract as InMemoryVelocity, shared across processes.

    Members are unique per event so two transactions in the same second both count.
    """

    def __init__(
        self,
        client,
        prefix: str = "velocity",
        windows: tuple[int, ...] = (60, 3600, 86_400),
    ) -> None:
        self.client = client
        self.prefix = prefix
        self.windows = windows
        self._members: dict[str, int] = {}

    def _key(self, entity: str) -> str:
        return f"{self.prefix}:{entity}"

    def add(self, entity: str, timestamp: int) -> None:
        self._members[entity] = self._members.get(entity, 0) + 1
        member = f"{timestamp}:{entity}:{self._members[entity]}"
        self.client.zadd(self._key(entity), {member: timestamp})

    def count(self, entity: str, now: int, window: int) -> int:
        key = self._key(entity)
        self.client.zremrangebyscore(key, "-inf", now - max(self.windows))
        return int(self.client.zcount(key, now - window + 1, now))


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


def add_velocity_features(
    frame: pd.DataFrame,
    windows: tuple[int, ...] = (3600, 86_400),
    entity_col: str = "card1",
    time_col: str = "TransactionDT",
) -> pd.DataFrame:
    """Per-row count of *earlier* transactions by the same entity inside each window.

    Offline training and online serving must produce the same columns; the
    parity test compares this against the in-memory store.
    """
    import pandas as pd

    ordered = frame.sort_values(time_col, kind="mergesort")
    result = pd.DataFrame(index=frame.index)
    history: dict[object, deque[int]] = defaultdict(deque)

    for window in windows:
        result[f"velocity_{window}s"] = 0

    counters: dict[tuple[object, int], int] = {}

    for index, row in ordered.iterrows():
        entity = row[entity_col]
        timestamp = int(row[time_col])
        events = history[entity]

        for window in windows:
            horizon = timestamp - window
            while events and events[0] <= horizon:
                events.popleft()
            counters[(index, window)] = len(events)

        events.append(timestamp)

    for (index, window), value in counters.items():
        result.loc[index, f"velocity_{window}s"] = value

    return result.astype("float32")
