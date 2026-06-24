# Wiener-KAN Reference Code

This repository contains a compact public reference implementation of the core
Wiener-KAN algorithm used for nonlinear compensation of an electrochemical
seismometer.

The code is intentionally small: it preserves the algorithmic parts needed to
understand and reproduce the model structure.

## Contents

Each core algorithm mentioned in the manuscript is kept in a separate Python
module:

- `frequency_response.py` - relative frequency response, second-order WS gain,
  and local biquad fitting for Wiener front-end initialization.
- `wiener_frontend.py` - parallel second-order IIR/Wiener linear layer.
- `kan_spline.py` - sign-, symmetry-, and positivity-constrained KAN spline
  edge functions.
- `wiener_kan.py` - end-to-end pointwise Wiener-KAN feedforward inference.
- `lut_inference.py` - precomputed KAN lookup-table construction and runtime
  lookup.
- `losses.py` - MAE, AFMAE, AF-MSE, and MAE+AFMAE training objectives.
- `metrics.py` - frequency drift, sensitivity drift, and in-band linearity
  metrics.
- `parallel_wiener.py` - three-branch parallel Wiener equivalent model used
  for large-signal mechanism analysis.
- `data_partition.py` - deterministic split helpers for frequency-magnitude
  response-matrix experiments.
- `embedded_export.py` - small C-array export helpers for IIR and LUT artifacts.
- `wiener_kan_core.py` - compatibility import surface that re-exports the
  split modules.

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

## Data

The dataset associated with this work is available on IEEE DataPort:
[MET nonlinear](https://ieee-dataport.org/documents/met-nonlinear).

This GitHub repository does not mirror or redistribute the dataset. It remains
a code-only reference implementation of the method rather than the full
internal research workspace.
