# Wiener-KAN Reference Code

This repository contains a compact public reference implementation of the core
Wiener-KAN algorithm used for nonlinear compensation of an electrochemical
seismometer.

The code is intentionally small: it preserves the algorithmic parts needed to
understand and reproduce the model structure, while omitting the internal
training project, experiment management scripts, generated artifacts, and
datasets.

## Contents

- `wiener_kan_core.py` - NumPy implementation of the core functions:
  - local frequency-response fitting to second-order IIR kernels;
  - Wiener linear front-end inference with a parallel biquad bank;
  - constrained KAN spline edge functions with odd/even symmetry options;
  - LUT construction and lookup for embedded inference;
  - amplitude-frequency MAE (AFMAE) style loss utilities.

## Model Summary

Wiener-KAN combines a local dynamic front-end and a nonlinear spline network.
For each input sample, a bank of IIR kernels extracts magnitude-conditioned
frequency-response features:

```text
z_j[n] = b0_j x[n] + b1_j x[n-1] + b2_j x[n-2]
         - a1_j z_j[n-1] - a2_j z_j[n-2]
```

The resulting feature vector is passed through DenseKAN-style layers. Each
edge is represented as a one-dimensional B-spline activation. In the constrained
setting, the spline is evaluated on the absolute input and the sign is restored
afterward, giving an odd-symmetric mapping; the same machinery can also express
even-symmetric or unconstrained variants.

For embedded deployment, each spline edge can be precomputed as a lookup table.
Runtime inference then consists of IIR state updates, table lookup, optional
linear interpolation, and summation over KAN edges.

## Minimal Usage

```python
import numpy as np
from wiener_kan_core import (
    Biquad,
    KanLayer,
    expanded_uniform_grid,
    wiener_kan_forward,
)

filters = [
    Biquad(b0=0.12, b1=0.03, b2=-0.01, a1=-1.2, a2=0.35),
    Biquad(b0=0.08, b1=0.02, b2=-0.02, a1=-1.0, a2=0.25),
]

grid = expanded_uniform_grid((0.0, 1.0), grid_size=8, spline_order=2)
coefficients = np.ones((2, 10, 1), dtype=float) * 0.01

layers = [
    KanLayer(
        coefficients=coefficients,
        bias=np.zeros(1, dtype=float),
        grid=grid,
        spline_order=2,
        scale_factor=np.ones((2, 1), dtype=float),
    )
]

x = np.sin(np.linspace(0.0, 2.0 * np.pi, 512))
y = wiener_kan_forward(x, filters, layers)
```

## Data

The dataset associated with this work is available on IEEE DataPort:
[MET nonlinear](https://ieee-dataport.org/documents/met-nonlinear).

This GitHub repository does not mirror or redistribute the dataset. It remains
a code-only reference implementation of the method rather than the full
internal research workspace.
