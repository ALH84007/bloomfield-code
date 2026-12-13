"""
models/trivial.py
Trivial lower-bound baselines:
  ClimateMean — per-station training-set mean (falls back to global mean).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class ClimateMean:
    """
    Predicts each station's CHL as its mean over the training split.
    Zero-shot: no scene-level information used.
    """

    def __init__(self):
        self._means: pd.Series | None = None
        self._global_mean: float = 0.0

    def fit(self, train_df: pd.DataFrame, chl_col: str = "chl_mg_m3") -> "ClimateMean":
        self._means = train_df.groupby("station_name")[chl_col].mean()
        self._global_mean = float(train_df[chl_col].mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([
            float(self._means.get(stn, self._global_mean))
            for stn in df["station_name"]
        ])
