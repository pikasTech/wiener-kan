"""Frequency-response utilities for Wiener-KAN initialization."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from wiener_frontend import Biquad, biquad_frequency_response


ArrayLike = Sequence[float] | np.ndarray


def relative_response(target_response: ArrayLike, measured_response: ArrayLike) -> np.ndarray:
    """Return target/measured complex response for local Wiener initialization."""

    target = np.asarray(target_response, dtype=complex)
    measured = np.asarray(measured_response, dtype=complex)
    if target.shape != measured.shape:
        raise ValueError("target_response and measured_response must have the same shape")
    safe_measured = np.where(np.abs(measured) == 0.0, np.finfo(float).eps, measured)
    return target / safe_measured


def stabilize_biquad(coeff: Biquad, pole_radius: float = 0.98) -> Biquad:
    """Clip denominator poles into a stable radius inside the unit circle."""

    if not 0.0 < pole_radius < 1.0:
        raise ValueError("pole_radius must be in (0, 1)")

    roots = np.roots([1.0, coeff.a1, coeff.a2]).astype(complex)
    clipped = []
    for root in roots:
        magnitude = abs(root)
        clipped.append(root if magnitude < pole_radius else root / magnitude * pole_radius)
    roots = np.asarray(clipped, dtype=complex)
    a1 = -np.sum(roots)
    a2 = np.prod(roots)
    return Biquad(coeff.b0, coeff.b1, coeff.b2, float(np.real(a1)), float(np.real(a2)))


def fit_biquad_to_complex_response(
    frequency_hz: ArrayLike,
    response: ArrayLike,
    sample_rate_hz: float,
    weights: ArrayLike | None = None,
    stabilize: bool = True,
    pole_radius: float = 0.98,
) -> Biquad:
    """Fit a second-order digital IIR section to a complex response.

    It solves the linear least-squares form of:
    ``H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)``.
    """

    freq = np.asarray(frequency_hz, dtype=float).reshape(-1)
    target = np.asarray(response, dtype=complex).reshape(-1)
    if freq.size != target.size:
        raise ValueError("frequency_hz and response must have the same length")
    if freq.size < 5:
        raise ValueError("at least five frequency samples are required")
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be positive")

    omega = 2.0 * np.pi * freq / float(sample_rate_hz)
    z1 = np.exp(-1j * omega)
    z2 = np.exp(-2j * omega)
    matrix = np.column_stack([np.ones_like(z1), z1, z2, -target * z1, -target * z2])

    if weights is not None:
        w = np.sqrt(np.asarray(weights, dtype=float).reshape(-1))
        if w.size != freq.size:
            raise ValueError("weights must have the same length as frequency_hz")
        matrix = matrix * w[:, None]
        target = target * w

    coeffs, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    coeff = Biquad(
        b0=float(np.real(coeffs[0])),
        b1=float(np.real(coeffs[1])),
        b2=float(np.real(coeffs[2])),
        a1=float(np.real(coeffs[3])),
        a2=float(np.real(coeffs[4])),
    )
    return stabilize_biquad(coeff, pole_radius) if stabilize else coeff


def fit_relative_biquad(
    frequency_hz: ArrayLike,
    target_response: ArrayLike,
    measured_response: ArrayLike,
    sample_rate_hz: float,
    weights: ArrayLike | None = None,
) -> Biquad:
    """Fit one local Wiener kernel from target and measured responses."""

    return fit_biquad_to_complex_response(
        frequency_hz,
        relative_response(target_response, measured_response),
        sample_rate_hz,
        weights=weights,
    )


def second_order_ws_gain(
    frequency_hz: ArrayLike,
    A: float,
    B: float,
    C: float,
) -> np.ndarray:
    """Magnitude of the fitted WS model A*s/(s^2 + C*s + B)."""

    omega = 2.0 * np.pi * np.asarray(frequency_hz, dtype=float)
    s = 1j * omega
    response = float(A) * s / (s * s + float(C) * s + float(B))
    return np.abs(response)


def center_frequency_from_ws_params(
    params: Sequence[float],
    min_frequency_hz: float | None = 10.0,
    max_frequency_hz: float | None = 128.0,
) -> float:
    """Recover band-limited center frequency from fitted (A, B, C)."""

    if len(params) < 2:
        raise ValueError("params must contain at least A and B")
    b_value = float(params[1])
    if b_value <= 0.0:
        raise ValueError("B must be positive")
    value = np.sqrt(b_value) / (2.0 * np.pi)
    if min_frequency_hz is not None:
        value = max(float(min_frequency_hz), value)
    if max_frequency_hz is not None:
        value = min(float(max_frequency_hz), value)
    return float(value)


def response_gain_at_frequency(
    frequency_hz: ArrayLike,
    gain: ArrayLike,
    target_frequency_hz: float,
) -> float:
    """Interpolate a gain curve at a target frequency."""

    freq = np.asarray(frequency_hz, dtype=float).reshape(-1)
    values = np.asarray(gain, dtype=float).reshape(-1)
    valid = np.isfinite(freq) & np.isfinite(values)
    if not np.any(valid):
        raise ValueError("no finite response samples")
    return float(np.interp(float(target_frequency_hz), freq[valid], values[valid]))


__all__ = [
    "Biquad",
    "biquad_frequency_response",
    "center_frequency_from_ws_params",
    "fit_biquad_to_complex_response",
    "fit_relative_biquad",
    "relative_response",
    "response_gain_at_frequency",
    "second_order_ws_gain",
    "stabilize_biquad",
]
