from __future__ import annotations
from typing import Dict
import numpy as np


def selective_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    reliability_prob: np.ndarray,
    diagnosis_threshold: float = 0.5,
    reliability_threshold: float = 0.8,
) -> Dict[str, float]:
    accepted = reliability_prob >= reliability_threshold
    pred = y_prob >= diagnosis_threshold
    correct = pred == y_true.astype(bool)

    coverage = float(accepted.mean())
    if accepted.sum() == 0:
        selective_risk = float("nan")
    else:
        selective_risk = float(1.0 - correct[accepted].mean())

    return {
        "coverage": coverage,
        "selective_risk": selective_risk,
    }
