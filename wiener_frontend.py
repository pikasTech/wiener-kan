"""Wiener linear front-end based on parallel second-order IIR kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


ArrayLike = Sequence[float] | np.ndarray


@dataclass(frozen=True)
class Biquad:
    """Normalized second-order IIR section.

    The denominator is normalized as ``1 + a1 z^-1 + a2 z^-2``:

    ``y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]``.
    """

    b0: float
    b1: float
    b2: float
    a1: float
    a2: float


@dataclass
class BiquadBankState:
    """Runtime state for a parallel bank of second-order IIR kernels."""

    x1: np.ndarray
    x2: np.ndarray
    y1: np.ndarray
    y2: np.ndarray


def as_biquad_list(filters: Iterable[Biquad]) -> list[Biquad]:
    """Materialize and validate a non-empty sequence of filters."""

    result = list(filters)
    if not result:
        raise ValueError("at least one biquad filter is required")
    return result


def reset_biquad_bank(filter_count: int) -> BiquadBankState:
    """Create zero state for a parallel IIR bank."""

    zeros = np.zeros(int(filter_count), dtype=float)
    return BiquadBankState(
        x1=zeros.copy(),
        x2=zeros.copy(),
        y1=zeros.copy(),
        y2=zeros.copy(),
    )


def apply_biquad_bank_step(
    sample: float,
    filters: Iterable[Biquad],
    state: BiquadBankState,
) -> np.ndarray:
    """Run one input sample through all parallel IIR kernels."""

    filter_list = as_biquad_list(filters)
    if state.x1.shape[0] != len(filter_list):
        raise ValueError("state length does not match filter count")

    x0 = float(sample)
    output = np.empty(len(filter_list), dtype=float)
    for index, coeff in enumerate(filter_list):
        y0 = (
            coeff.b0 * x0
            + coeff.b1 * state.x1[index]
            + coeff.b2 * state.x2[index]
            - coeff.a1 * state.y1[index]
            - coeff.a2 * state.y2[index]
        )
        state.x2[index] = state.x1[index]
        state.x1[index] = x0
        state.y2[index] = state.y1[index]
        state.y1[index] = y0
        output[index] = y0
    return output


def apply_biquad_bank_sequence(
    samples: ArrayLike,
    filters: Iterable[Biquad],
    state: BiquadBankState | None = None,
) -> tuple[np.ndarray, BiquadBankState]:
    """Run a one-dimensional sequence through the parallel IIR bank."""

    filter_list = as_biquad_list(filters)
    x = np.asarray(samples, dtype=float).reshape(-1)
    if state is None:
        state = reset_biquad_bank(len(filter_list))

    features = np.empty((x.size, len(filter_list)), dtype=float)
    for index, sample in enumerate(x):
        features[index] = apply_biquad_bank_step(sample, filter_list, state)
    return features, state


def biquad_frequency_response(
    coeff: Biquad,
    frequency_hz: ArrayLike,
    sample_rate_hz: float,
) -> np.ndarray:
    """Evaluate the digital biquad response at selected frequencies."""

    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be positive")
    freq = np.asarray(frequency_hz, dtype=float)
    z1 = np.exp(-1j * 2.0 * np.pi * freq / float(sample_rate_hz))
    z2 = z1 * z1
    numerator = coeff.b0 + coeff.b1 * z1 + coeff.b2 * z2
    denominator = 1.0 + coeff.a1 * z1 + coeff.a2 * z2
    return numerator / np.where(np.abs(denominator) == 0.0, np.finfo(float).eps, denominator)
