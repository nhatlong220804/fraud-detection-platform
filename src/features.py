"""Feature transforms, one pure function per idea.

Week 2 turns each of these on and off separately so the ablation can attribute a
metric change to a single transform instead of a bundle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SECONDS_PER_HOUR = 3600
HOURS_PER_DAY = 24


def hour_of_day(seconds: pd.Series) -> pd.Series:
    """Merchant-local hour from a seconds offset, wrapping every 24 hours."""
    return (seconds // SECONDS_PER_HOUR) % HOURS_PER_DAY


def cyclical_hour(hours: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Encode the hour as a point on a circle, so 23:00 and 00:00 stay neighbours."""
    angle = 2 * np.pi * hours.astype(float) / HOURS_PER_DAY
    return np.sin(angle), np.cos(angle)


def log_amount(amounts: pd.Series) -> pd.Series:
    """Compress the long tail of transaction amounts; rejects negative input."""
    values = amounts.astype(float)
    if (values < 0).any():
        raise ValueError("amount must not be negative")
    return np.log1p(values)
