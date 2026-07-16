"""Deterministic case-level percentile bootstrap utilities."""

from __future__ import annotations

import math

import numpy as np


DEFAULT_SEED = 42
DEFAULT_SAMPLES = 10_000


def percentile_ci(
    values: np.ndarray,
    *,
    rng: np.random.Generator,
    samples: int = DEFAULT_SAMPLES,
    center: float | None = None,
) -> tuple[float, float, float, float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or np.all(np.isnan(array)):
        return math.nan, math.nan, math.nan, math.nan
    sample_indices = rng.integers(0, array.size, size=(samples, array.size))
    with np.errstate(all="ignore"):
        bootstrap = np.nanmean(array[sample_indices], axis=1)
    low, high = np.nanpercentile(bootstrap, [2.5, 97.5])
    mean = float(np.nanmean(array)) if center is None else float(center)
    half = (float(high) - float(low)) / 2.0
    return mean, float(low), float(high), half


def format_number(value: float) -> str:
    return "" if math.isnan(float(value)) else f"{float(value):.4f}"


def format_pm(mean: float, half: float) -> str:
    if math.isnan(float(mean)) or math.isnan(float(half)):
        return "N/A"
    return f"{mean:.4f}±{half:.4f}"
