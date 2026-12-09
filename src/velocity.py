"""Wire the velocity store: Redis when available, in-memory otherwise.

A missing Redis must degrade the service, not stop it. The failure mode is measured
by scripts/chaos.py: the API keeps answering with `degraded: true`.
"""

from __future__ import annotations

import os


def make_velocity(windows: tuple[int, ...] = (3600, 86_400)):
    """Return (store, description). Never raises for a missing server."""
    from src.features_online import InMemoryVelocity, RedisVelocity

    url = os.environ.get("REDIS_URL")
    if not url:
        return InMemoryVelocity(windows=windows), "memory"

    try:
        import redis

        client = redis.Redis.from_url(url, socket_connect_timeout=1, socket_timeout=1)
        client.ping()
        return RedisVelocity(client, windows=windows), "redis"
    except Exception:
        return InMemoryVelocity(windows=windows), "memory-fallback"
