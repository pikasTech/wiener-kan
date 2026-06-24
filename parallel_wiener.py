"""Three-branch parallel Wiener equivalent model used for mechanism analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from wiener_frontend import Biquad, apply_biquad_bank_sequence


ArrayLike = Sequence[float] | np.ndarray
StaticMap = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ParallelWienerBranch:
    """One branch h_i followed by static mapping f_i."""

    linear_kernel: Biquad
    static_map: StaticMap
    weight: float = 1.0


def identity_static(x: np.ndarray) -> np.ndarray:
    """Identity static nonlinearity."""

    return x


def polynomial_static(coefficients: Sequence[float]) -> StaticMap:
    """Create f(x)=c0 + c1*x + c2*x^2 + ... for a branch nonlinearity."""

    coeff = np.asarray(coefficients, dtype=float).reshape(-1)

    def _map(x: np.ndarray) -> np.ndarray:
        y = np.zeros_like(x, dtype=float)
        power = np.ones_like(x, dtype=float)
        for c in coeff:
            y = y + float(c) * power
            power = power * x
        return y

    return _map


def odd_polynomial_static(linear: float = 1.0, cubic: float = 0.0, quintic: float = 0.0) -> StaticMap:
    """Create an odd static map for sensor-like symmetric nonlinearities."""

    def _map(x: np.ndarray) -> np.ndarray:
        return float(linear) * x + float(cubic) * x**3 + float(quintic) * x**5

    return _map


def parallel_wiener_forward(samples: ArrayLike, branches: Iterable[ParallelWienerBranch]) -> np.ndarray:
    """Run a sum of local dynamic kernels and static nonlinear maps."""

    branch_list = list(branches)
    if not branch_list:
        raise ValueError("at least one branch is required")
    x = np.asarray(samples, dtype=float).reshape(-1)
    y = np.zeros_like(x, dtype=float)
    for branch in branch_list:
        z, _ = apply_biquad_bank_sequence(x, [branch.linear_kernel])
        y = y + float(branch.weight) * branch.static_map(z[:, 0])
    return y


def branch_gain_weights_from_amplitude(
    amplitude: float,
    centers: Sequence[float],
    width: float,
) -> np.ndarray:
    """Smoothly activate low/mid/high branches by input amplitude."""

    centers_arr = np.asarray(centers, dtype=float).reshape(-1)
    if width <= 0.0:
        raise ValueError("width must be positive")
    weights = np.exp(-0.5 * ((float(amplitude) - centers_arr) / float(width)) ** 2)
    total = float(np.sum(weights))
    return weights / total if total > 0.0 else np.ones_like(weights) / weights.size
