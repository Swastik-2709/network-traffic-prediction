"""Feature engineering and train/test splitting for traffic prediction."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_raw_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical time encodings and calendar features."""
    out = df.copy()
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7)
    return out


def add_lag_features(
    df: pd.DataFrame,
    target_col: str,
    lags: list[int],
    rolling_windows: list[int],
) -> pd.DataFrame:
    """Create lag and rolling statistics for the target variable."""
    out = df.copy()
    for lag in lags:
        out[f"{target_col}_lag_{lag}"] = out[target_col].shift(lag)

    for window in rolling_windows:
        out[f"{target_col}_roll_mean_{window}"] = (
            out[target_col].shift(1).rolling(window).mean()
        )
        out[f"{target_col}_roll_std_{window}"] = (
            out[target_col].shift(1).rolling(window).std()
        )

    return out.dropna().reset_index(drop=True)


def build_feature_matrix(
    df: pd.DataFrame,
    target_col: str,
    exclude_cols: list[str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    exclude = set(exclude_cols or [])
    exclude.update({"timestamp", target_col})

    feature_cols = [c for c in df.columns if c not in exclude]
    X = df[feature_cols]
    y = df[target_col]
    return X, y


def time_series_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    val_size: float = 0.1,
) -> dict:
    """Chronological split — no shuffling for time series."""
    n = len(X)
    test_start = int(n * (1 - test_size))
    val_start = int(test_start * (1 - val_size))

    splits = {
        "X_train": X.iloc[:val_start],
        "y_train": y.iloc[:val_start],
        "X_val": X.iloc[val_start:test_start],
        "y_val": y.iloc[val_start:test_start],
        "X_test": X.iloc[test_start:],
        "y_test": y.iloc[test_start:],
    }
    return splits


def scale_features(splits: dict) -> Tuple[dict, StandardScaler]:
    scaler = StandardScaler()
    splits["X_train_scaled"] = pd.DataFrame(
        scaler.fit_transform(splits["X_train"]),
        columns=splits["X_train"].columns,
        index=splits["X_train"].index,
    )
    splits["X_val_scaled"] = pd.DataFrame(
        scaler.transform(splits["X_val"]),
        columns=splits["X_val"].columns,
        index=splits["X_val"].index,
    )
    splits["X_test_scaled"] = pd.DataFrame(
        scaler.transform(splits["X_test"]),
        columns=splits["X_test"].columns,
        index=splits["X_test"].index,
    )
    return splits, scaler


def prepare_ml_dataset(
    raw_path: str,
    target_col: str,
    lag_features: list[int],
    rolling_windows: list[int],
    test_size: float = 0.2,
    val_size: float = 0.1,
) -> Tuple[dict, StandardScaler, list[str]]:
    df = load_raw_data(raw_path)
    df = add_time_features(df)
    df = add_lag_features(df, target_col, lag_features, rolling_windows)
    X, y = build_feature_matrix(df, target_col)
    splits = time_series_split(X, y, test_size, val_size)
    splits, scaler = scale_features(splits)
    return splits, scaler, list(X.columns)


def create_lstm_sequences(
    series: np.ndarray,
    lookback: int,
) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(lookback, len(series)):
        X.append(series[i - lookback : i])
        y.append(series[i])
    return np.array(X), np.array(y)
