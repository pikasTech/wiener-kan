"""Core Wiener-KAN reference functions.

This module is a compact, dependency-light implementation of the core algorithm:

1. Fit or define local second-order IIR kernels for the Wiener front-end.
2. Run a parallel bank of biquad filters on the input signal.
3. Evaluate constrained DenseKAN-style B-spline edge functions.
4. Precompute spline edges as lookup tables for embedded inference.
5. Compute AFMAE-style amplitude-frequency training losses.

It is not a full training framework and does not include datasets or experiment
management code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


ArrayLike = Sequence[float] | np.ndarray


@dataclass(frozen=True)
class Biquad:
    """Normalized second-order IIR section.

    The denominator is normalized as ``1 + a1 z^-1 + a2 z^-2`` and the runtime
    difference equation is:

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


def reset_biquad_bank(filter_count: int) -> BiquadBankState:
    """Create zero state for a parallel biquad bank."""

    zeros = np.zeros(int(filter_count), dtype=float)
    return BiquadBankState(
        x1=zeros.copy(),
        x2=zeros.copy(),
        y1=zeros.copy(),
        y2=zeros.copy(),
    )


def _as_biquad_list(filters: Iterable[Biquad]) -> list[Biquad]:
    result = list(filters)
    if not result:
        raise ValueError("at least one biquad filter is required")
    return result


def apply_biquad_bank_step(
    sample: float,
    filters: Iterable[Biquad],
    state: BiquadBankState,
) -> np.ndarray:
    """Run one input sample through all parallel IIR kernels."""

    filter_list = _as_biquad_list(filters)
    if state.x1.shape[0] != len(filter_list):
        raise ValueError("state length does not match filter count")

    output = np.empty(len(filter_list), dtype=float)
    x0 = float(sample)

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
    """Run a one-dimensional sequence through a parallel IIR bank."""

    filter_list = _as_biquad_list(filters)
    x = np.asarray(samples, dtype=float).reshape(-1)
    if state is None:
        state = reset_biquad_bank(len(filter_list))

    features = np.empty((x.size, len(filter_list)), dtype=float)
    for index, sample in enumerate(x):
        features[index] = apply_biquad_bank_step(sample, filter_list, state)
    return features, state


def fit_biquad_to_complex_response(
    frequency_hz: ArrayLike,
    response: ArrayLike,
    sample_rate_hz: float,
    weights: ArrayLike | None = None,
    stabilize: bool = True,
    pole_radius: float = 0.98,
) -> Biquad:
    """Fit one digital biquad to a sampled complex frequency response.

    This solves the linear least-squares form of

    ``H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)``.

    The fitted response is commonly the local relative transfer function between
    the target reference response and the measured sensor response at a fixed
    input magnitude.
    """

    f = np.asarray(frequency_hz, dtype=float).reshape(-1)
    h = np.asarray(response, dtype=complex).reshape(-1)
    if f.size != h.size:
        raise ValueError("frequency_hz and response must have the same length")
    if f.size < 5:
        raise ValueError("at least five frequency samples are required")
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be positive")

    omega = 2.0 * np.pi * f / float(sample_rate_hz)
    z1 = np.exp(-1j * omega)
    z2 = np.exp(-2j * omega)
    matrix = np.column_stack([np.ones_like(z1), z1, z2, -h * z1, -h * z2])
    target = h

    if weights is not None:
        w = np.sqrt(np.asarray(weights, dtype=float).reshape(-1))
        if w.size != f.size:
            raise ValueError("weights must have the same length as frequency_hz")
        matrix = matrix * w[:, None]
        target = target * w

    coeffs, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    biquad = Biquad(
        b0=float(np.real(coeffs[0])),
        b1=float(np.real(coeffs[1])),
        b2=float(np.real(coeffs[2])),
        a1=float(np.real(coeffs[3])),
        a2=float(np.real(coeffs[4])),
    )
    return stabilize_biquad(biquad, pole_radius) if stabilize else biquad


def stabilize_biquad(coeff: Biquad, pole_radius: float = 0.98) -> Biquad:
    """Keep denominator poles inside a chosen radius of the unit circle."""

    if not 0.0 < pole_radius < 1.0:
        raise ValueError("pole_radius must be in (0, 1)")

    roots = np.roots([1.0, coeff.a1, coeff.a2]).astype(complex)
    clipped = []
    for root in roots:
        magnitude = abs(root)
        clipped.append(root if magnitude < pole_radius else root / magnitude * pole_radius)

    clipped_roots = np.asarray(clipped, dtype=complex)
    a1 = -np.sum(clipped_roots)
    a2 = np.prod(clipped_roots)
    return Biquad(
        b0=coeff.b0,
        b1=coeff.b1,
        b2=coeff.b2,
        a1=float(np.real(a1)),
        a2=float(np.real(a2)),
    )


def relative_response(target_response: ArrayLike, measured_response: ArrayLike) -> np.ndarray:
    """Return the complex relative response used to initialize a Wiener kernel."""

    target = np.asarray(target_response, dtype=complex)
    measured = np.asarray(measured_response, dtype=complex)
    if target.shape != measured.shape:
        raise ValueError("target_response and measured_response must have the same shape")
    return target / np.where(np.abs(measured) == 0.0, np.finfo(float).eps, measured)


def expanded_uniform_grid(
    grid_range: tuple[float, float],
    grid_size: int,
    spline_order: int,
) -> np.ndarray:
    """Build the expanded DenseKAN grid used by the spline basis."""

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
    """Evaluate B-spline basis functions on a one-dimensional grid."""

    values = np.asarray(x, dtype=float)
    flat = values.reshape(-1)
    knots = np.asarray(grid, dtype=float).reshape(-1)
    if knots.ndim != 1:
        raise ValueError("grid must be one-dimensional")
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
                left = (
                    (flat - knots[basis_index])
                    / left_den
                    * bases[:, basis_index]
                )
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


def _activation(name: str | None, x: np.ndarray) -> np.ndarray:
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
    """Evaluate one constrained KAN edge function.

    With ``use_symmetry=True``, the spline is evaluated at ``abs(x)``. When
    ``use_even=False``, the sign of the original input is restored to obtain an
    odd-symmetric edge function. ``only_positive=True`` constrains the spline
    coefficient signs by using their absolute values at evaluation time.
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
        y = y + _activation(basis_activation, work_x)
    y = y * float(scale)

    if use_symmetry and not use_even:
        y = y * np.sign(x_arr)
    return y


@dataclass
class KanLayer:
    """DenseKAN-style layer composed of one-dimensional spline edge functions."""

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


@dataclass(frozen=True)
class KanEdgeLUT:
    """Precomputed table for one KAN edge function."""

    support_min: float
    support_max: float
    values: np.ndarray
    use_symmetry: bool = True
    use_even: bool = False


def build_kan_edge_lut(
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
    points: int = 256,
    support: tuple[float, float] | None = None,
) -> KanEdgeLUT:
    """Precompute one KAN edge function as a lookup table."""

    if points < 2:
        raise ValueError("points must be at least 2")
    knot_vector = np.asarray(grid, dtype=float).reshape(-1)
    if support is None:
        if use_symmetry:
            support = (0.0, float(np.max(np.abs(knot_vector))))
        else:
            support = (float(knot_vector[0]), float(knot_vector[-1]))
    x_table = np.linspace(float(support[0]), float(support[1]), int(points))
    y_table = evaluate_kan_edge(
        x_table,
        knot_vector,
        spline_order,
        coefficients,
        scale=scale,
        basis_activation=basis_activation,
        disable_basis_activation=disable_basis_activation,
        use_symmetry=use_symmetry,
        only_positive=only_positive,
        use_even=use_even,
    )
    return KanEdgeLUT(
        support_min=float(support[0]),
        support_max=float(support[1]),
        values=np.asarray(y_table, dtype=float),
        use_symmetry=use_symmetry,
        use_even=use_even,
    )


def lookup_kan_edge_lut(
    lut: KanEdgeLUT,
    x: ArrayLike,
    *,
    interpolation: bool = True,
) -> np.ndarray:
    """Evaluate a precomputed KAN edge table."""

    x_arr = np.asarray(x, dtype=float)
    work_x = np.abs(x_arr) if lut.use_symmetry else x_arr
    span = lut.support_max - lut.support_min
    if span <= 0.0:
        raise ValueError("invalid LUT support range")

    position = (work_x - lut.support_min) / span * (lut.values.size - 1)
    position = np.clip(position, 0.0, lut.values.size - 1)
    lower = np.floor(position).astype(int)

    if interpolation:
        upper = np.minimum(lower + 1, lut.values.size - 1)
        weight = position - lower
        y = lut.values[lower] * (1.0 - weight) + lut.values[upper] * weight
    else:
        y = lut.values[lower]

    if lut.use_symmetry and not lut.use_even:
        y = y * np.sign(x_arr)
    return y


def build_layer_luts(layer: KanLayer, points: int = 256) -> list[list[KanEdgeLUT]]:
    """Build LUTs for all edge functions of a KAN layer."""

    tables: list[list[KanEdgeLUT]] = []
    for input_index in range(layer.input_dim):
        row = []
        for output_index in range(layer.output_dim):
            row.append(
                build_kan_edge_lut(
                    layer.grid,
                    layer.spline_order,
                    layer.coefficients[input_index, :, output_index],
                    scale=float(layer.scale_factor[input_index, output_index]),
                    basis_activation=layer.basis_activation,
                    disable_basis_activation=layer.disable_basis_activation,
                    use_symmetry=layer.use_symmetry,
                    only_positive=layer.only_positive,
                    use_even=layer.use_even,
                    points=points,
                )
            )
        tables.append(row)
    return tables


def kan_layer_forward_lut(
    x: ArrayLike,
    luts: list[list[KanEdgeLUT]],
    bias: ArrayLike,
    *,
    interpolation: bool = True,
) -> np.ndarray:
    """Run one KAN layer using precomputed LUTs."""

    values = np.asarray(x, dtype=float)
    bias_arr = np.asarray(bias, dtype=float).reshape(-1)
    input_dim = len(luts)
    output_dim = len(luts[0]) if input_dim else 0
    if values.shape[-1] != input_dim:
        raise ValueError(f"expected last dimension {input_dim}, got {values.shape[-1]}")
    if bias_arr.size != output_dim:
        raise ValueError("bias length must match LUT output dimension")

    out = np.broadcast_to(bias_arr, values.shape[:-1] + (output_dim,)).copy()
    for output_index in range(output_dim):
        for input_index in range(input_dim):
            out[..., output_index] += lookup_kan_edge_lut(
                luts[input_index][output_index],
                values[..., input_index],
                interpolation=interpolation,
            )
    return out


def wiener_kan_forward(
    samples: ArrayLike,
    filters: Iterable[Biquad],
    layers: Sequence[KanLayer],
    *,
    input_scale: float = 1.0,
    output_scale: float = 1.0,
    state: BiquadBankState | None = None,
) -> np.ndarray:
    """Run reference Wiener-KAN inference on a one-dimensional sequence."""

    filter_list = _as_biquad_list(filters)
    x = np.asarray(samples, dtype=float).reshape(-1)
    if state is None:
        state = reset_biquad_bank(len(filter_list))

    y = np.empty(x.size, dtype=float)
    scale_in = 1.0 if input_scale == 0.0 else float(input_scale)
    for index, sample in enumerate(x):
        features = apply_biquad_bank_step(sample / scale_in, filter_list, state)
        current = features
        for layer in layers:
            current = layer.forward(current)
        y[index] = current.reshape(-1)[0] * float(output_scale)
    return y


def amplitude_frequency_mae(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    group_points: int,
    eps: float = 1e-8,
) -> float:
    """AFMAE-style log-amplitude error over fixed-length waveform groups."""

    if group_points <= 0:
        raise ValueError("group_points must be positive")
    true = np.asarray(y_true, dtype=float).reshape(-1, group_points)
    pred = np.asarray(y_pred, dtype=float).reshape(-1, group_points)
    true_power = np.sum(np.abs(true), axis=1)
    pred_power = np.sum(np.abs(pred), axis=1)
    return float(np.mean(np.abs(np.log(true_power + eps) - np.log(pred_power + eps))))


def mae_plus_afmae(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    group_points: int,
    afmae_weight: float = 0.2,
    eps: float = 1e-8,
) -> float:
    """Combined pointwise MAE and AFMAE loss used for balanced training."""

    if not 0.0 <= afmae_weight <= 1.0:
        raise ValueError("afmae_weight must be in [0, 1]")
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    mae = float(np.mean(np.abs(true - pred)))
    afmae = amplitude_frequency_mae(true, pred, group_points=group_points, eps=eps)
    return afmae_weight * afmae + (1.0 - afmae_weight) * mae
