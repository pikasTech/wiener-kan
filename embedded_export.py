"""Small C-export helpers for embedded Wiener-KAN inference artifacts."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from lut_inference import KanEdgeLUT
from wiener_frontend import Biquad


def c_float_array(name: str, values: Sequence[float], *, c_type: str = "float") -> str:
    """Render a one-dimensional C array."""

    arr = np.asarray(values, dtype=float).reshape(-1)
    body = ", ".join(f"{value:.9g}f" for value in arr)
    return f"const {c_type} {name}[{arr.size}] = {{ {body} }};"


def export_biquad_bank(prefix: str, filters: Iterable[Biquad]) -> str:
    """Render coefficient arrays for a parallel IIR bank."""

    filter_list = list(filters)
    if not filter_list:
        raise ValueError("at least one filter is required")
    fields = {
        "b0": [item.b0 for item in filter_list],
        "b1": [item.b1 for item in filter_list],
        "b2": [item.b2 for item in filter_list],
        "a1": [item.a1 for item in filter_list],
        "a2": [item.a2 for item in filter_list],
    }
    return "\n".join(c_float_array(f"{prefix}_{name}", values) for name, values in fields.items())


def export_lut(prefix: str, lut: KanEdgeLUT) -> str:
    """Render one KAN edge LUT and its support metadata."""

    lines = [
        c_float_array(f"{prefix}_values", lut.values),
        f"const float {prefix}_support_min = {lut.support_min:.9g}f;",
        f"const float {prefix}_support_max = {lut.support_max:.9g}f;",
        f"const unsigned {prefix}_use_symmetry = {1 if lut.use_symmetry else 0}u;",
        f"const unsigned {prefix}_use_even = {1 if lut.use_even else 0}u;",
    ]
    return "\n".join(lines)


def estimate_lut_ram_bytes(lut_layers: Sequence[Sequence[Sequence[KanEdgeLUT]]], *, bytes_per_value: int = 4) -> int:
    """Estimate RAM/Flash occupied by LUT values only."""

    total_values = 0
    for layer in lut_layers:
        for row in layer:
            for lut in row:
                total_values += int(lut.values.size)
    return total_values * int(bytes_per_value)
