"""Precomputed LUT inference for KAN spline edge functions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from kan_spline import KanLayer, evaluate_kan_edge


ArrayLike = Sequence[float] | np.ndarray


@dataclass(frozen=True)
class KanEdgeLUT:
    """Precomputed table for one KAN edge function."""

    support_min: float
    support_max: float
    values: np.ndarray
    use_symmetry: bool = True
    use_even: bool = False


@dataclass(frozen=True)
class LutKanLayer:
    """Runtime representation of one KAN layer using edge LUTs."""

    luts: list[list[KanEdgeLUT]]
    bias: np.ndarray
    interpolation: bool = True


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
    """Precompute one KAN spline edge as a lookup table."""

    if points < 2:
        raise ValueError("points must be at least 2")
    knot_vector = np.asarray(grid, dtype=float).reshape(-1)
    if support is None:
        support = (0.0, float(np.max(np.abs(knot_vector)))) if use_symmetry else (
            float(knot_vector[0]),
            float(knot_vector[-1]),
        )
    x_table = np.linspace(float(support[0]), float(support[1]), int(points))
    values = evaluate_kan_edge(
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
        values=np.asarray(values, dtype=float),
        use_symmetry=use_symmetry,
        use_even=use_even,
    )


def lookup_kan_edge_lut(
    lut: KanEdgeLUT,
    x: ArrayLike,
    *,
    interpolation: bool = True,
) -> np.ndarray:
    """Evaluate one precomputed KAN edge LUT."""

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
    """Build LUTs for every input-output edge of a KAN layer."""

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


def build_lut_layer(
    layer: KanLayer,
    points: int = 256,
    interpolation: bool = True,
) -> LutKanLayer:
    """Build one runtime LUT layer from a train-time KAN layer."""

    return LutKanLayer(
        luts=build_layer_luts(layer, points=points),
        bias=layer.bias.copy(),
        interpolation=bool(interpolation),
    )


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


def lut_layer_forward(x: ArrayLike, layer: LutKanLayer) -> np.ndarray:
    """Run one ``LutKanLayer``."""

    return kan_layer_forward_lut(
        x,
        layer.luts,
        layer.bias,
        interpolation=layer.interpolation,
    )
