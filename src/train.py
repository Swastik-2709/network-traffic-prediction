"""
End-to-end training pipeline for network traffic prediction.

Usage:
    python -m src.train
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_generator import save_traffic_data
from src.evaluate import compute_metrics, plot_predictions, print_metrics_table, save_metrics
from src.models.baseline import run_baseline
from src.models.lstm_model import save_lstm, train_lstm
from src.models.ml_models import build_models
from src.preprocessing import create_lstm_sequences, prepare_ml_dataset


def load_config() -> dict:
    config_path = ROOT / "config" / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def ensure_data(config: dict) -> Path:
    raw_path = ROOT / config["data"]["raw_path"]
    if not raw_path.exists():
        print("Generating synthetic network traffic data...")
        save_traffic_data(
            raw_path,
            n_samples=config["data"]["n_samples"],
            start_date=config["data"]["start_date"],
            freq=config["data"]["freq"],
        )
    return raw_path


def train_all(config: dict) -> dict:
    raw_path = ensure_data(config)
    feat_cfg = config["features"]
    model_cfg = config["model"]
    out_cfg = config["output"]

    models_dir = ROOT / out_cfg["models_dir"]
    figures_dir = ROOT / out_cfg["figures_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    splits, scaler, feature_names = prepare_ml_dataset(
        str(raw_path),
        target_col=feat_cfg["target_column"],
        lag_features=feat_cfg["lag_features"],
        rolling_windows=feat_cfg["rolling_windows"],
        test_size=model_cfg["test_size"],
        val_size=model_cfg["validation_size"],
    )

    all_metrics = {}

    # --- Baseline (naive persistence) ---
    y_test_raw = splits["y_test"].values
    baseline_preds = run_baseline(y_test_raw, lookback=1)
    baseline_true = y_test_raw[1:]
    all_metrics["baseline_naive"] = compute_metrics(baseline_true, baseline_preds)
    plot_predictions(
        baseline_true,
        baseline_preds,
        "Baseline: Naive Persistence",
        figures_dir / "baseline_predictions.png",
    )

    # --- Classical ML models ---
    for bundle in build_models(random_state=model_cfg["random_state"]):
        print(f"\nTraining {bundle.name}...")
        bundle.model.fit(splits["X_train_scaled"], splits["y_train"])
        preds = bundle.predict(splits["X_test_scaled"])
        all_metrics[bundle.name] = compute_metrics(splits["y_test"].values, preds)
        bundle.save(models_dir / f"{bundle.name}.pkl")
        plot_predictions(
            splits["y_test"].values,
            preds,
            f"{bundle.name.replace('_', ' ').title()} Predictions",
            figures_dir / f"{bundle.name}_predictions.png",
        )

    # --- LSTM ---
    print("\nTraining LSTM...")
    lookback = model_cfg["lstm"]["lookback"]
    target_series = np.concatenate(
        [splits["y_train"].values, splits["y_val"].values, splits["y_test"].values]
    )

    # Scale target for LSTM stability
    target_mean, target_std = target_series.mean(), target_series.std()
    scaled = (target_series - target_mean) / target_std

    n_train = len(splits["y_train"])
    n_val = len(splits["y_val"])

    train_scaled = scaled[:n_train]
    val_scaled = scaled[n_train : n_train + n_val]
    test_scaled = scaled[n_train + n_val :]

    X_lstm_train, y_lstm_train = create_lstm_sequences(train_scaled, lookback)
    X_lstm_val, y_lstm_val = create_lstm_sequences(
        np.concatenate([train_scaled[-lookback:], val_scaled]), lookback
    )
    X_lstm_test, y_lstm_test = create_lstm_sequences(
        np.concatenate([scaled[n_train + n_val - lookback : n_train + n_val], test_scaled]),
        lookback,
    )

    X_lstm_train = X_lstm_train.reshape(-1, lookback, 1)
    X_lstm_val = X_lstm_val.reshape(-1, lookback, 1)
    X_lstm_test = X_lstm_test.reshape(-1, lookback, 1)

    lstm = train_lstm(
        X_lstm_train,
        y_lstm_train,
        X_lstm_val,
        y_lstm_val,
        lookback=lookback,
        units=model_cfg["lstm"]["units"],
        epochs=model_cfg["lstm"]["epochs"],
        batch_size=model_cfg["lstm"]["batch_size"],
    )

    lstm_preds_scaled = lstm.predict(X_lstm_test, verbose=0).flatten()
    lstm_preds = lstm_preds_scaled * target_std + target_mean
    lstm_true = y_lstm_test * target_std + target_mean

    all_metrics["lstm"] = compute_metrics(lstm_true, lstm_preds)
    save_lstm(lstm, models_dir / "lstm.keras")
    plot_predictions(
        lstm_true,
        lstm_preds,
        "LSTM Predictions",
        figures_dir / "lstm_predictions.png",
    )

    # Save scaler and feature list for inference
    import joblib

    joblib.dump(scaler, models_dir / "scaler.pkl")
    joblib.dump(feature_names, models_dir / "feature_names.pkl")

    metrics_path = ROOT / out_cfg["metrics_path"]
    save_metrics(all_metrics, metrics_path)
    print_metrics_table(all_metrics)
    print(f"\nModels saved to: {models_dir}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Figures saved to: {figures_dir}")

    return all_metrics


if __name__ == "__main__":
    cfg = load_config()
    train_all(cfg)
