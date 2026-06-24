"""End-to-end Wiener-KAN pointwise feedforward inference."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from kan_spline import KanLayer
from lut_inference import LutKanLayer, lut_layer_forward
from wiener_frontend import (
    Biquad,
    BiquadBankState,
    apply_biquad_bank_step,
    as_biquad_list,
    reset_biquad_bank,
)


ArrayLike = Sequence[float] | np.ndarray


def wiener_kan_forward(
    samples: ArrayLike,
    filters: Iterable[Biquad],
    layers: Sequence[KanLayer],
    *,
    input_scale: float = 1.0,
    output_scale: float = 1.0,
    state: BiquadBankState | None = None,
) -> np.ndarray:
    """Run full Wiener-KAN inference with spline evaluation."""

    filter_list = as_biquad_list(filters)
    x = np.asarray(samples, dtype=float).reshape(-1)
    if state is None:
        state = reset_biquad_bank(len(filter_list))

    y = np.empty(x.size, dtype=float)
    scale_in = 1.0 if input_scale == 0.0 else float(input_scale)
    for index, sample in enumerate(x):
        current = apply_biquad_bank_step(sample / scale_in, filter_list, state)
        for layer in layers:
            current = layer.forward(current)
        y[index] = current.reshape(-1)[0] * float(output_scale)
    return y


def wiener_kan_forward_lut(
    samples: ArrayLike,
    filters: Iterable[Biquad],
    layers: Sequence[LutKanLayer],
    *,
    input_scale: float = 1.0,
    output_scale: float = 1.0,
    state: BiquadBankState | None = None,
) -> np.ndarray:
    """Run full Wiener-KAN inference with precomputed KAN LUT layers."""

    filter_list = as_biquad_list(filters)
    x = np.asarray(samples, dtype=float).reshape(-1)
    if state is None:
        state = reset_biquad_bank(len(filter_list))

    y = np.empty(x.size, dtype=float)
    scale_in = 1.0 if input_scale == 0.0 else float(input_scale)
    for index, sample in enumerate(x):
        current = apply_biquad_bank_step(sample / scale_in, filter_list, state)
        for layer in layers:
            current = lut_layer_forward(current, layer)
        y[index] = current.reshape(-1)[0] * float(output_scale)
    return y
