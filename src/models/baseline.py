"""Naive baseline: predict next value as the previous observation."""

from __future__ import annotations

import numpy as np


def naive_forecast(y_history: np.ndarray) -> float:
    return float(y_history[-1])


def run_baseline(y_test: np.ndarray, lookback: int = 1) -> np.ndarray:
    predictions = []
    history = list(y_test[:lookback])
    for i in range(lookback, len(y_test)):
        pred = naive_forecast(np.array(history))
        predictions.append(pred)
        history.append(y_test[i])
    return np.array(predictions)
