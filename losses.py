"""Loss functions used in Wiener-KAN training and evaluation."""

from __future__ import annotations

from typing import Sequence

import numpy as np


ArrayLike = Sequence[float] | np.ndarray


def pointwise_mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Standard pointwise mean absolute error."""

    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return float(np.mean(np.abs(true - pred)))


def _group_waveforms(y_true: ArrayLike, y_pred: ArrayLike, group_points: int) -> tuple[np.ndarray, np.ndarray]:
    if group_points <= 0:
        raise ValueError("group_points must be positive")
    true = np.asarray(y_true, dtype=float).reshape(-1)
    pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same number of samples")
    if true.size % group_points != 0:
        raise ValueError("sample count must be divisible by group_points")
    return true.reshape(-1, group_points), pred.reshape(-1, group_points)


def amplitude_frequency_mae(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    group_points: int,
    eps: float = 1e-8,
) -> float:
    """AFMAE: log-amplitude error over fixed frequency/magnitude groups."""

    true, pred = _group_waveforms(y_true, y_pred, group_points)
    true_power = np.sum(np.abs(true), axis=1)
    pred_power = np.sum(np.abs(pred), axis=1)
    return float(np.mean(np.abs(np.log(true_power + eps) - np.log(pred_power + eps))))


def amplitude_frequency_mse(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    group_points: int,
    eps: float = 1e-8,
) -> float:
    """Squared AF loss variant used for pure frequency-statistic ablations."""

    true, pred = _group_waveforms(y_true, y_pred, group_points)
    true_power = np.sum(np.abs(true), axis=1)
    pred_power = np.sum(np.abs(pred), axis=1)
    diff = np.log(true_power + eps) - np.log(pred_power + eps)
    return float(np.mean(diff * diff))


def mae_plus_afmae(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    group_points: int,
    afmae_weight: float = 0.2,
    eps: float = 1e-8,
) -> float:
    """Combined time-domain MAE and AFMAE objective."""

    if not 0.0 <= afmae_weight <= 1.0:
        raise ValueError("afmae_weight must be in [0, 1]")
    mae = pointwise_mae(y_true, y_pred)
    afmae = amplitude_frequency_mae(y_true, y_pred, group_points=group_points, eps=eps)
    return float(afmae_weight * afmae + (1.0 - afmae_weight) * mae)


def balanced_mae_plus_afmae(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    group_points: int,
    afmae_weight: float = 0.2,
    balance_scale: float = 350.0,
    eps: float = 1e-8,
) -> float:
    """Reference NumPy form of the balanced MAE+AFMAE loss used in ablations."""

    if not 0.0 <= afmae_weight <= 1.0:
        raise ValueError("afmae_weight must be in [0, 1]")
    true, pred = _group_waveforms(y_true, y_pred, group_points)
    true_power = np.sum(np.abs(true), axis=1)
    pred_power = np.sum(np.abs(pred), axis=1)
    afmae_terms = np.abs(np.log(true_power + eps) - np.log(pred_power + eps))
    mae_terms = np.mean(np.abs(true - pred), axis=1)
    balanced_mae_terms = mae_terms / np.maximum(true_power, eps) * float(balance_scale)
    return float(
        afmae_weight * np.mean(afmae_terms)
        + (1.0 - afmae_weight) * np.mean(balanced_mae_terms)
    )
