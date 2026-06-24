"""Constrained KAN spline edge functions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


ArrayLike = Sequence[float] | np.ndarray


def expanded_uniform_grid(
    grid_range: tuple[float, float],
    grid_size: int,
    spline_order: int,
) -> np.ndarray:
    """Build the expanded DenseKAN knot grid."""

    if grid_size <= 0:
        raise ValueError("grid_size must be positive")
    if spline_order < 0:
        raise ValueError("spline_order must be non-negative")
    left, right = map(float, grid_range)
    if right <= left:
        raise ValueError("grid_range must be increasing")
    width = right - left
    return np.linspace(
        left - spline_order * width / grid_size,
        right + spline_order * width / grid_size,
        grid_size + 2 * spline_order + 1,
        dtype=float,
    )


def bspline_basis(x: ArrayLike, grid: ArrayLike, spline_order: int) -> np.ndarray:
    """Evaluate B-spline basis functions on a one-dimensional knot grid."""

    values = np.asarray(x, dtype=float)
    flat = values.reshape(-1)
    knots = np.asarray(grid, dtype=float).reshape(-1)
    if spline_order < 0:
        raise ValueError("spline_order must be non-negative")
    if knots.size < spline_order + 2:
        raise ValueError("grid is too short for the requested spline order")

    bases = ((flat[:, None] >= knots[:-1]) & (flat[:, None] < knots[1:])).astype(float)
    bases[flat == knots[-1], -1] = 1.0

    active = bases.shape[1]
    for order in range(1, spline_order + 1):
        next_active = active - 1
        next_bases = np.zeros((flat.size, next_active), dtype=float)
        for basis_index in range(next_active):
            left_den = knots[basis_index + order] - knots[basis_index]
            right_den = knots[basis_index + order + 1] - knots[basis_index + 1]
            left = 0.0
            right = 0.0
            if left_den != 0.0:
                left = ((flat - knots[basis_index]) / left_den) * bases[:, basis_index]
            if right_den != 0.0:
                right = (
                    (knots[basis_index + order + 1] - flat)
                    / right_den
                    * bases[:, basis_index + 1]
                )
            next_bases[:, basis_index] = left + right
        bases = next_bases
        active = next_active

    return bases.reshape(values.shape + (active,))


def _basis_activation(name: str | None, x: np.ndarray) -> np.ndarray:
    """Small activation set used by the KAN edge reference implementation."""

    if name is None or name == "linear":
        return x
    if name == "silu":
        return x / (1.0 + np.exp(-x))
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    raise ValueError(f"unsupported basis activation: {name}")


def evaluate_kan_edge(
    x: ArrayLike,
    grid: ArrayLike,
    spline_order: int,
    coefficients: ArrayLike,
    *,
    scale: float = 1.0,
    basis_activation: str | None = None,
    disable_basis_activation: bool = True,
    use_symmetry: bool = True,
    only_positive: bool = True,
    use_even: bool = False,
) -> np.ndarray:
    """Evaluate one sign/symmetry-conditioned KAN edge function.

    With ``use_symmetry=True``, the spline is evaluated on ``abs(x)``. If
    ``use_even=False``, the input sign is restored, giving an odd-symmetric edge.
    ``only_positive=True`` applies the direction-preserving positive-basis
    constraint by using absolute spline coefficients.
    """

    x_arr = np.asarray(x, dtype=float)
    work_x = np.abs(x_arr) if use_symmetry else x_arr
    coeff = np.asarray(coefficients, dtype=float).reshape(-1)
    if only_positive:
        coeff = np.abs(coeff)

    basis = bspline_basis(work_x, grid, spline_order)
    if basis.shape[-1] != coeff.size:
        raise ValueError(
            f"coefficient length {coeff.size} does not match basis length {basis.shape[-1]}"
        )
    y = np.tensordot(basis, coeff, axes=([-1], [0]))
    if not disable_basis_activation:
        y = y + _basis_activation(basis_activation, work_x)
    y = y * float(scale)
    if use_symmetry and not use_even:
        y = y * np.sign(x_arr)
    return y


@dataclass
class KanLayer:
    """DenseKAN-style layer made from independent one-dimensional edge splines."""

    coefficients: np.ndarray
    bias: np.ndarray
    grid: np.ndarray
    spline_order: int
    scale_factor: np.ndarray | None = None
    basis_activation: str | None = None
    disable_basis_activation: bool = True
    use_symmetry: bool = True
    only_positive: bool = True
    use_even: bool = False

    def __post_init__(self) -> None:
        self.coefficients = np.asarray(self.coefficients, dtype=float)
        self.bias = np.asarray(self.bias, dtype=float).reshape(-1)
        self.grid = np.asarray(self.grid, dtype=float).reshape(-1)
        if self.coefficients.ndim != 3:
            raise ValueError("coefficients must have shape (input_dim, basis_count, output_dim)")
        input_dim, _, output_dim = self.coefficients.shape
        if self.bias.size != output_dim:
            raise ValueError("bias length must match output_dim")
        if self.scale_factor is None:
            self.scale_factor = np.ones((input_dim, output_dim), dtype=float)
        else:
            self.scale_factor = np.asarray(self.scale_factor, dtype=float)
        if self.scale_factor.shape != (input_dim, output_dim):
            raise ValueError("scale_factor must have shape (input_dim, output_dim)")

    @property
    def input_dim(self) -> int:
        return int(self.coefficients.shape[0])

    @property
    def output_dim(self) -> int:
        return int(self.coefficients.shape[2])

    def forward(self, x: ArrayLike) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        if values.shape[-1] != self.input_dim:
            raise ValueError(f"expected last dimension {self.input_dim}, got {values.shape[-1]}")

        out = np.broadcast_to(self.bias, values.shape[:-1] + (self.output_dim,)).copy()
        for output_index in range(self.output_dim):
            for input_index in range(self.input_dim):
                out[..., output_index] += evaluate_kan_edge(
                    values[..., input_index],
                    self.grid,
                    self.spline_order,
                    self.coefficients[input_index, :, output_index],
                    scale=float(self.scale_factor[input_index, output_index]),
                    basis_activation=self.basis_activation,
                    disable_basis_activation=self.disable_basis_activation,
                    use_symmetry=self.use_symmetry,
                    only_positive=self.only_positive,
                    use_even=self.use_even,
                )
        return out
