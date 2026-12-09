"""Feature transforms shared by both datasets.

Each transform is a pure function so the ablation in week 2 can turn it on and off
and attribute the metric change to exactly one thing.
"""

import numpy as np
import pandas as pd
import pytest

from src.features import cyclical_hour, hour_of_day, log_amount


def test_hour_of_day_wraps_the_second_day():
    seconds = pd.Series([0, 3599, 3600, 86_400 + 7200])

    assert hour_of_day(seconds).tolist() == [0, 0, 1, 2]


def test_cyclical_hour_is_a_unit_vector():
    hours = pd.Series([0, 6, 12, 18, 23])
    sine, cosine = cyclical_hour(hours)

    assert np.allclose(sine**2 + cosine**2, 1.0)


def test_cyclical_hour_puts_midnight_next_to_23h():
    sine, cosine = cyclical_hour(pd.Series([0, 23]))

    # Midnight and 23:00 must be close in the encoded space, unlike raw integers.
    distance = np.hypot(sine.iloc[0] - sine.iloc[1], cosine.iloc[0] - cosine.iloc[1])
    assert distance < 0.6


def test_log_amount_is_zero_for_zero_and_compresses_large_values():
    amounts = pd.Series([0.0, 10.0, 10_000.0])
    transformed = log_amount(amounts)

    assert transformed.iloc[0] == pytest.approx(0.0)
    assert transformed.is_monotonic_increasing
    assert transformed.iloc[2] < amounts.iloc[2]


def test_log_amount_rejects_negative_values():
    with pytest.raises(ValueError, match="negative"):
        log_amount(pd.Series([1.0, -5.0]))
