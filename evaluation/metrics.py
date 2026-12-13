"""
evaluation/metrics.py
Standard metrics for the Taihu CHL benchmark.
All functions operate on mg/m³ values.

Reported metrics
----------------
MAE      Mean Absolute Error (mg/m³)          absolute scale
Bias     Mean signed error (mg/m³)             positive = over-prediction
RMSE     Root-Mean-Squared Error (mg/m³)
rRMSE    RMSE / mean(y_true) × 100 %          relative to CHL mean
logMAE   MAE in log1p(CHL) space              emphasises low-CHL accuracy
R2       Coefficient of determination          negative → worse than mean
SS       Skill Score = (1 – MAE/MAE_clim)×100 improvement over climate mean
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

# Climate-mean MAE on the test set, computed by 01_run_spatial.py.
# Update this value if the test set changes.
_CLIMATE_MEAN_MAE = 7.997   # mg/m³  (n=6399)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    climate_mae: float = _CLIMATE_MEAN_MAE,
) -> dict:
    """
    Compute the full metric suite for the Taihu benchmark.

    Parameters
    ----------
    y_true, y_pred : array-like, mg/m³ (non-negative)
    climate_mae    : MAE of the climate-mean baseline (for Skill Score)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    res = y_pred - y_true

    mae  = float(np.abs(res).mean())
    rmse = float(np.sqrt((res ** 2).mean()))
    mean_true = float(y_true.mean())

    return {
        "MAE":    mae,
        "Bias":   float(res.mean()),
        "RMSE":   rmse,
        "rRMSE":  rmse / mean_true * 100.0 if mean_true > 0 else float("nan"),
        "logMAE": float(np.abs(np.log1p(y_true) - np.log1p(y_pred)).mean()),
        "R2":     float(r2_score(y_true, y_pred)),
        "SS":     (1.0 - mae / climate_mae) * 100.0 if climate_mae > 0 else float("nan"),
        "n":      int(len(y_true)),
    }


def per_group_metrics(
    df: pd.DataFrame,
    y_col: str,
    yhat_col: str,
    group_col: str,
) -> pd.DataFrame:
    """Compute metrics for each group (e.g., per station or per season)."""
    rows = []
    for grp_name, sub in df.groupby(group_col):
        m = compute_metrics(sub[y_col].values, sub[yhat_col].values)
        m[group_col] = grp_name
        rows.append(m)
    return pd.DataFrame(rows).set_index(group_col)


def print_table(results: list[dict], title: str = "Results") -> None:
    """Print a formatted comparison table from a list of metric dicts."""
    df = pd.DataFrame(results)
    if "method" in df.columns:
        df = df.set_index("method")
    fmt = {"MAE": ".2f", "Bias": "+.2f", "RMSE": ".2f",
           "rRMSE": ".1f", "logMAE": ".3f", "R2": ".3f", "SS": "+.1f"}
    for col, f in fmt.items():
        if col in df.columns:
            df[col] = df[col].map(lambda x, f=f: format(x, f) if np.isfinite(x) else "—")
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    print(df.to_string())
    print(f"{'='*70}\n")


def crps_gaussian(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> float:
    """Closed-form CRPS for a Gaussian predictive distribution (lower is better).

    CRPS(N(mu, sigma^2), y) = sigma * [z(2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi)],
    with z = (y - mu) / sigma. Shared helper for models that emit (mu, sigma).
    """
    from scipy.stats import norm
    sigma = np.maximum(np.asarray(sigma, np.float64), 1e-9)
    z = (np.asarray(y, np.float64) - np.asarray(mu, np.float64)) / sigma
    crps = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(crps.mean())
