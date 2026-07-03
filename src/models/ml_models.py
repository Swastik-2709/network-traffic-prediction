"""Classical ML models for traffic volume regression."""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge


@dataclass
class MLModelBundle:
    name: str
    model: object

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def save(self, path: str) -> None:
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: str, name: str = "loaded") -> "MLModelBundle":
        return cls(name=name, model=joblib.load(path))


def build_models(random_state: int = 42) -> list[MLModelBundle]:
    return [
        MLModelBundle(
            name="ridge",
            model=Ridge(alpha=1.0),
        ),
        MLModelBundle(
            name="random_forest",
            model=RandomForestRegressor(
                n_estimators=100,
                max_depth=12,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        MLModelBundle(
            name="gradient_boosting",
            model=GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=random_state,
            ),
        ),
    ]
