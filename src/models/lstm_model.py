"""LSTM neural network for sequential traffic forecasting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


def build_lstm_model(
    lookback: int,
    units: int = 64,
    learning_rate: float = 1e-3,
) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(lookback, 1)),
            layers.LSTM(units, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(units // 2),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def train_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    lookback: int,
    units: int = 64,
    epochs: int = 30,
    batch_size: int = 32,
) -> keras.Model:
    model = build_lstm_model(lookback=lookback, units=units)
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )
    return model


def save_lstm(model: keras.Model, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    model.save(path)


def load_lstm(path: str | Path) -> keras.Model:
    return keras.models.load_model(path)
