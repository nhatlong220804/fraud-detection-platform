"""Velocity features: how many transactions this card made in the last N minutes.

Offline and online must agree exactly, or the model sees one distribution in
training and another in production. The parity test is the contract.
"""

from collections import defaultdict

from src.features_online import InMemoryVelocity, count_in_window


def test_counts_only_events_inside_the_window():
    timestamps = [0, 10, 59, 60, 61]

    assert count_in_window(timestamps, now=60, window=60) == 3  # 0 is outside (0, 60]


def test_window_is_half_open_so_an_event_never_counts_twice():
    timestamps = [100]

    assert count_in_window(timestamps, now=160, window=60) == 0
    assert count_in_window(timestamps, now=159, window=60) == 1


def test_empty_history_counts_zero():
    assert count_in_window([], now=10, window=60) == 0


def make_events(n: int = 200, seed: int = 11) -> list[tuple[str, int]]:
    generator = __import__("numpy").random.default_rng(seed)
    cards = ["a", "b", "c"]
    return [
        (str(cards[int(generator.integers(0, len(cards)))]), int(generator.integers(0, 500)))
        for _ in range(n)
    ]


def test_online_store_matches_offline_bruteforce():
    events = make_events()
    store = InMemoryVelocity(windows=(60, 3600))
    for card, timestamp in events:
        store.add(card, timestamp)

    by_card: dict[str, list[int]] = defaultdict(list)
    for card, timestamp in events:
        by_card[card].append(timestamp)

    for card, history in by_card.items():
        for now in (100, 250, 499):
            for window in (60, 3600):
                assert store.count(card, now, window) == count_in_window(history, now, window)


def test_store_prunes_events_that_can_no_longer_count():
    store = InMemoryVelocity(windows=(60,))
    for timestamp in range(0, 100, 10):
        store.add("a", timestamp)

    store.count("a", now=1000, window=60)

    assert len(store._events["a"]) == 0

def test_offline_velocity_matches_bruteforce():
    import pandas as pd

    from src.features_online import add_velocity_features

    frame = pd.DataFrame(
        {
            "TransactionDT": [0, 100, 200, 4000, 4100],
            "card1": [1, 1, 1, 1, 2],
        }
    )

    result = add_velocity_features(frame, windows=(1000,), entity_col="card1")
    counts = result["velocity_1000s"].tolist()

    expected = []
    for _index, row in frame.iterrows():
        prior = frame[
            (frame["card1"] == row["card1"])
            & (frame["TransactionDT"] < row["TransactionDT"])
            & (frame["TransactionDT"] > row["TransactionDT"] - 1000)
        ]
        expected.append(len(prior))

    assert counts == expected

def test_redis_store_matches_the_in_memory_store():
    import fakeredis

    from src.features_online import RedisVelocity

    client = fakeredis.FakeStrictRedis()
    redis_store = RedisVelocity(client, windows=(60, 3600))
    memory_store = InMemoryVelocity(windows=(60, 3600))

    events = make_events()
    for card, timestamp in events:
        redis_store.add(card, timestamp)
        memory_store.add(card, timestamp)

    for card, _ in events[:20]:
        for now in (100, 250, 499):
            for window in (60, 3600):
                assert redis_store.count(card, now, window) == memory_store.count(
                    card, now, window
                )


def test_redis_store_counts_two_events_in_the_same_second():
    import fakeredis

    from src.features_online import RedisVelocity

    store = RedisVelocity(fakeredis.FakeStrictRedis(), windows=(60,))
    store.add("a", 100)
    store.add("a", 100)

    assert store.count("a", 100, 60) == 2
