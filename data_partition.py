"""Deterministic data partition helpers for frequency-magnitude experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SplitIndices:
    """Train/validation/test indices for response-matrix records."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def deterministic_random_split(
    count: int,
    *,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    seed: int = 20260616,
) -> SplitIndices:
    """Split records reproducibly without storing any dataset content."""

    if count <= 0:
        raise ValueError("count must be positive")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be in (0, 1)")
    if not 0.0 <= validation_ratio < 1.0:
        raise ValueError("validation_ratio must be in [0, 1)")
    if train_ratio + validation_ratio >= 1.0:
        raise ValueError("train_ratio + validation_ratio must be < 1")

    rng = np.random.default_rng(seed)
    indices = np.arange(int(count))
    rng.shuffle(indices)
    train_end = int(round(count * train_ratio))
    validation_end = train_end + int(round(count * validation_ratio))
    return SplitIndices(
        train=np.sort(indices[:train_end]),
        validation=np.sort(indices[train_end:validation_end]),
        test=np.sort(indices[validation_end:]),
    )


def hold_out_by_frequency(
    frequencies_hz: Sequence[float],
    holdout_frequencies_hz: Sequence[float],
    *,
    atol_hz: float = 1e-9,
) -> SplitIndices:
    """Hold out selected frequency rows for interpolation/extrapolation checks."""

    freq = np.asarray(frequencies_hz, dtype=float).reshape(-1)
    holdouts = np.asarray(holdout_frequencies_hz, dtype=float).reshape(-1)
    test_mask = np.zeros(freq.shape, dtype=bool)
    for value in holdouts:
        test_mask |= np.isclose(freq, value, atol=atol_hz, rtol=0.0)
    train = np.flatnonzero(~test_mask)
    test = np.flatnonzero(test_mask)
    return SplitIndices(train=train, validation=np.array([], dtype=int), test=test)


def group_indices_by_frequency_magnitude(
    frequencies_hz: Sequence[float],
    magnitudes: Sequence[float],
) -> dict[tuple[float, float], np.ndarray]:
    """Group record indices by frequency-magnitude keys."""

    freq = np.asarray(frequencies_hz, dtype=float).reshape(-1)
    mag = np.asarray(magnitudes, dtype=float).reshape(-1)
    if freq.size != mag.size:
        raise ValueError("frequencies_hz and magnitudes must have the same length")
    groups: dict[tuple[float, float], list[int]] = {}
    for index, key in enumerate(zip(freq.tolist(), mag.tolist())):
        groups.setdefault((float(key[0]), float(key[1])), []).append(index)
    return {key: np.asarray(value, dtype=int) for key, value in groups.items()}
