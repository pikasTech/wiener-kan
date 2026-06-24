"""Physical response metrics reported for Wiener-KAN."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from frequency_response import center_frequency_from_ws_params, response_gain_at_frequency


ArrayLike = Sequence[float] | np.ndarray


def median_centered_drift(values: ArrayLike) -> float:
    """Return max(|max-median|, |median-min|)."""

    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("no finite values")
    median = float(np.median(arr))
    return float(max(abs(np.max(arr) - median), abs(median - np.min(arr))))


def frequency_drift_from_fit_params(
    fit_params_list: Sequence[Sequence[float]],
    *,
    min_frequency_hz: float = 10.0,
    max_frequency_hz: float = 128.0,
) -> float:
    """Freq Drift (Hz) from fitted WS parameters across magnitudes."""

    centers = [
        center_frequency_from_ws_params(
            params,
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=max_frequency_hz,
        )
        for params in fit_params_list
    ]
    return median_centered_drift(centers)


def sensitivity_drift_at_frequency(
    frequency_hz: ArrayLike,
    gain_curves: Sequence[ArrayLike],
    *,
    target_frequency_hz: float = 100.0,
) -> float:
    """Sensitivity drift in V*s/m at a target frequency."""

    sensitivities = [
        response_gain_at_frequency(frequency_hz, gain, target_frequency_hz)
        for gain in gain_curves
    ]
    return median_centered_drift(sensitivities)


def standard_r2(x: ArrayLike, y: ArrayLike) -> tuple[float, dict[str, float]]:
    """Coefficient of determination for a fitted line y = a*x + b."""

    x_arr = np.asarray(x, dtype=float).reshape(-1)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if x_arr.size != y_arr.size:
        raise ValueError("x and y must have the same length")
    if x_arr.size < 2:
        return 0.0, {}

    y_mean = float(np.mean(y_arr))
    ss_tot = float(np.sum((y_arr - y_mean) ** 2))
    if ss_tot < 1e-12:
        return 1.0, {"ss_tot": 0.0, "ss_res": 0.0, "slope": 0.0, "intercept": y_mean}

    matrix = np.column_stack([x_arr, np.ones_like(x_arr)])
    slope, intercept = np.linalg.lstsq(matrix, y_arr, rcond=None)[0]
    y_fit = slope * x_arr + intercept
    ss_res = float(np.sum((y_arr - y_fit) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    return float(r2), {
        "ss_tot": ss_tot,
        "ss_res": ss_res,
        "slope": float(slope),
        "intercept": float(intercept),
    }


def linearity_by_frequency(
    input_rms_by_freq: Sequence[ArrayLike],
    output_rms_by_freq: Sequence[ArrayLike],
    frequencies_hz: ArrayLike,
) -> list[dict[str, float]]:
    """Compute per-frequency R^2 from output RMS versus input RMS."""

    frequencies = np.asarray(frequencies_hz, dtype=float).reshape(-1)
    if len(input_rms_by_freq) != len(output_rms_by_freq) or len(input_rms_by_freq) != frequencies.size:
        raise ValueError("input, output, and frequency arrays must have matching first dimension")

    rows = []
    for index, freq in enumerate(frequencies):
        r2, details = standard_r2(input_rms_by_freq[index], output_rms_by_freq[index])
        rows.append({
            "frequency_hz": float(freq),
            "r_squared": float(r2),
            "nonlinearity_error": float(1.0 - r2),
            **{f"fit_{key}": float(value) for key, value in details.items()},
        })
    return rows


def inband_linearity_percent(
    r_squared_by_frequency: Sequence[tuple[float, float]] | Sequence[dict[str, float]],
    *,
    max_frequency_hz: float = 128.0,
) -> float:
    """Linearity (%) used in the paper: mean(1 - R^2) over in-band points."""

    errors = []
    for item in r_squared_by_frequency:
        if isinstance(item, dict):
            frequency = float(item["frequency_hz"])
            r2 = float(item.get("r_squared", item.get("r_squared_comped", 0.0)))
        else:
            frequency, r2 = item
            frequency = float(frequency)
            r2 = float(r2)
        if frequency <= max_frequency_hz:
            errors.append(1.0 - r2)
    if not errors:
        raise ValueError("no in-band R^2 values")
    return float(np.mean(errors) * 100.0)
