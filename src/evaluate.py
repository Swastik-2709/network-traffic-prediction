"""Evaluation metrics and visualization helpers."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1))) * 100)
    return {"rmse": rmse, "mae": mae, "r2": r2, "mape": mape}


def save_metrics(all_metrics: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(all_metrics, f, indent=2)


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    save_path: str | Path | None = None,
    max_points: int = 500,
) -> None:
    n = min(len(y_true), max_points)
    plt.figure(figsize=(12, 4))
    plt.plot(y_true[:n], label="Actual", alpha=0.8)
    plt.plot(y_pred[:n], label="Predicted", alpha=0.8)
    plt.title(title)
    plt.xlabel("Time step")
    plt.ylabel("Bytes")
    plt.legend()
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()


def print_metrics_table(all_metrics: dict) -> None:
    print("\n" + "=" * 60)
    print(f"{'Model':<22} {'RMSE':>12} {'MAE':>12} {'R²':>8} {'MAPE%':>8}")
    print("-" * 60)
    for name, metrics in all_metrics.items():
        print(
            f"{name:<22} {metrics['rmse']:>12,.0f} {metrics['mae']:>12,.0f} "
            f"{metrics['r2']:>8.4f} {metrics['mape']:>8.2f}"
        )
    print("=" * 60)
