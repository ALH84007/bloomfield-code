"""
models/gp.py
Gaussian Process Regression for spatial CHL interpolation.

  GaussianProcessC1  — GPR on (lat, lon); C1 config, probabilistic
  RegressionKrigingC3 — OK on GPR residuals with GOCI at station as covariate; C3

Both use sklearn.gaussian_process.GaussianProcessRegressor in log1p(CHL) space.
GPR optimises the RBF + WhiteKernel hyperparameters per scene (n=8 points, fast).

Uncertainty output: predictive std σ in log1p space → CRPS computable.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from pykrige.ok import OrdinaryKriging
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from dataset.lake_dataset import LakeDataset
from dataset.scene import H_ORIG, W_ORIG

# Degree-to-km scale at lake latitude (~31–33°N): 1° lat ≈ 111 km, 1° lon ≈ 95 km
_KM_PER_DEG_LAT = 111.0
_KM_PER_DEG_LON = 95.0  # cos(31°) × 111 km


def _latlon_to_km(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Convert (lat, lon) arrays to (km_y, km_x) centred at first point."""
    return np.stack([
        (lats - lats[0]) * _KM_PER_DEG_LAT,
        (lons - lons[0]) * _KM_PER_DEG_LON,
    ], axis=1)


def _build_kernel():
    """Initial kernel: amplitude × RBF(length_scale≈10km) + WhiteNoise."""
    return (
        ConstantKernel(1.0, (0.01, 100.0))
        * RBF(length_scale=10.0, length_scale_bounds=(1.0, 200.0))
        + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-4, 10.0))
    )


class GaussianProcessC1:
    """
    Per-scene Gaussian Process Regression in log1p(CHL) space (C1).

    Fits a spatial RBF GP to 8 context stations (LOO) per scene.
    Predicts (μ, σ) at the target station and, optionally, all lake pixels.
    """

    def __init__(self, n_restarts: int = 1):
        self.n_restarts = n_restarts
        self._fallback_log: dict[str, float] = {}
        self._global_log: float = 0.0

    def fit(self, train_df: pd.DataFrame, chl_col: str = "chl_mg_m3") -> "GaussianProcessC1":
        log_vals = np.log1p(train_df[chl_col].values)
        self._fallback_log = (
            train_df.assign(_log=log_vals)
            .groupby("station_name")["_log"].mean().to_dict()
        )
        self._global_log = float(log_vals.mean())
        return self

    def _fit_gpr(
        self,
        c_lats: np.ndarray,
        c_lons: np.ndarray,
        c_log: np.ndarray,
    ) -> GaussianProcessRegressor | None:
        if len(c_lats) < 2:
            return None
        X = np.stack([c_lats * _KM_PER_DEG_LAT, c_lons * _KM_PER_DEG_LON], axis=1)
        gpr = GaussianProcessRegressor(
            kernel=_build_kernel(),
            n_restarts_optimizer=self.n_restarts,
            normalize_y=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gpr.fit(X, c_log)
        return gpr

    def predict(
        self,
        dataset: LakeDataset,
        eval_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (y_pred_mg, mu_log, sigma_log) for each row in eval_df.
        y_pred_mg is the point estimate in mg/m³ (expm1 of mu_log, clipped ≥0).
        """
        n = len(eval_df)
        y_pred   = np.empty(n)
        mu_log   = np.empty(n)
        sigma_log = np.zeros(n)

        for i, (_, row) in enumerate(eval_df.iterrows()):
            scene  = row["scene_time_beijing"]
            target = row["station_name"]
            ctx    = dataset.context_at(scene, target)
            fb_log = self._fallback_log.get(target, self._global_log)

            if len(ctx) == 0:
                mu_log[i]    = fb_log
                sigma_log[i] = 1.0   # wide fallback uncertainty
                y_pred[i]    = float(np.expm1(fb_log))
                continue

            c_lats = dataset.station_meta.loc[ctx.index, "station_lat"].values.astype(float)
            c_lons = dataset.station_meta.loc[ctx.index, "station_lon"].values.astype(float)
            c_log_ = np.log1p(ctx.values.astype(float))
            t_lat  = float(row["station_lat"])
            t_lon  = float(row["station_lon"])

            gpr = self._fit_gpr(c_lats, c_lons, c_log_)
            if gpr is None:
                mu_log[i]    = c_log_[0]
                sigma_log[i] = 0.5
                y_pred[i]    = float(np.expm1(mu_log[i]))
                continue

            X_q   = np.array([[(t_lat - c_lats[0]) * _KM_PER_DEG_LAT,
                                (t_lon - c_lons[0]) * _KM_PER_DEG_LON]])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mu, sig = gpr.predict(X_q, return_std=True)

            mu_log[i]    = float(mu[0])
            sigma_log[i] = max(float(sig[0]), 1e-4)
            y_pred[i]    = max(float(np.expm1(mu_log[i])), 0.0)

        return y_pred, mu_log, sigma_log

    def predict_field(
        self,
        dataset: LakeDataset,
        scene_time: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Full-field prediction for a single scene.
        Returns (field_mg, sigma_log) both (H_ORIG, W_ORIG); NaN outside lake.
        """
        rows, cols, p_lats, p_lons = dataset.lake_pixels
        ctx = dataset.context_for_field(scene_time)

        field = np.full((H_ORIG, W_ORIG), np.nan)
        sig_f = np.full((H_ORIG, W_ORIG), np.nan)

        if len(ctx) == 0:
            field[rows, cols] = float(np.expm1(self._global_log))
            return field, sig_f

        c_lats = dataset.station_meta.loc[ctx.index, "station_lat"].values.astype(float)
        c_lons = dataset.station_meta.loc[ctx.index, "station_lon"].values.astype(float)
        c_log_ = np.log1p(ctx.values.astype(float))

        gpr = self._fit_gpr(c_lats, c_lons, c_log_)
        if gpr is None:
            field[rows, cols] = float(np.expm1(c_log_[0]))
            return field, sig_f

        X_q = np.stack([
            (p_lats - c_lats[0]) * _KM_PER_DEG_LAT,
            (p_lons - c_lons[0]) * _KM_PER_DEG_LON,
        ], axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu, sig = gpr.predict(X_q, return_std=True)

        field[rows, cols] = np.clip(np.expm1(mu), 0.0, None)
        sig_f[rows, cols] = np.maximum(sig, 1e-4)
        return field, sig_f


class RegressionKrigingC3:
    """
    Regression Kriging C3: OLS on GOCI_bc at station locations, then
    OrdinaryKriging on residuals in log1p space.

    For scenes where GOCI is missing at the target pixel, falls back to GPC1.
    Reference: Hengl et al. (2007) "About regression-kriging"
    """

    def __init__(self, variogram_model: str = "spherical"):
        self.variogram_model = variogram_model
        self._fallback_log: dict[str, float] = {}
        self._global_log: float = 0.0

    def fit(self, train_df: pd.DataFrame, chl_col: str = "chl_mg_m3") -> "RegressionKrigingC3":
        log_vals = np.log1p(train_df[chl_col].values)
        self._fallback_log = (
            train_df.assign(_log=log_vals)
            .groupby("station_name")["_log"].mean().to_dict()
        )
        self._global_log = float(log_vals.mean())
        # Clip bounds: allow ±1.5 log unit beyond training range
        self._log_min = float(log_vals.min()) - 1.5
        self._log_max = float(log_vals.max()) + 1.5
        return self

    def _linear_fit(
        self,
        c_goci: np.ndarray,
        c_log: np.ndarray,
    ) -> tuple[float, float]:
        """Fit intercept + slope in log1p(CHL) ~ log1p(GOCI_bc)."""
        if len(c_goci) < 2 or c_goci.std() < 1e-6:
            return float(c_log.mean()), 0.0
        X = np.stack([np.ones_like(c_goci), c_goci], axis=1)
        coef, *_ = np.linalg.lstsq(X, c_log, rcond=None)
        return float(coef[0]), float(coef[1])

    def predict(
        self,
        dataset: LakeDataset,
        eval_df: pd.DataFrame,
        goci_at_stations: pd.DataFrame,   # scene × station → log1p(GOCI_bc)
    ) -> np.ndarray:
        """
        Scalar LOO prediction at each test row.

        goci_at_stations: DataFrame indexed by (scene_time_beijing, station_name)
        with column 'goci_log1p'.
        """
        preds = np.empty(len(eval_df))
        for i, (_, row) in enumerate(eval_df.iterrows()):
            scene  = row["scene_time_beijing"]
            target = row["station_name"]
            ctx    = dataset.context_at(scene, target)
            fb_log = self._fallback_log.get(target, self._global_log)

            if len(ctx) == 0:
                preds[i] = float(np.expm1(fb_log))
                continue

            c_lats  = dataset.station_meta.loc[ctx.index, "station_lat"].values.astype(float)
            c_lons  = dataset.station_meta.loc[ctx.index, "station_lon"].values.astype(float)
            c_log_  = np.log1p(ctx.values.astype(float))

            # GOCI at context stations
            c_goci = np.array([
                goci_at_stations.get((scene, sn), 0.0)
                for sn in ctx.index
            ], dtype=np.float32)
            # GOCI at target station
            t_goci = float(goci_at_stations.get((scene, target), 0.0))

            # Linear trend
            a, b = self._linear_fit(c_goci, c_log_)
            c_resid = c_log_ - (a + b * c_goci)

            # Kriging on residuals
            t_lon = float(row["station_lon"])
            t_lat = float(row["station_lat"])

            if len(ctx) < 2:
                pred_log = float(np.clip(a + b * t_goci + float(c_resid[0]),
                                         self._log_min, self._log_max))
                preds[i] = max(0.0, float(np.expm1(pred_log)))
                continue

            try:
                ok = OrdinaryKriging(
                    c_lons, c_lats, c_resid,
                    variogram_model=self.variogram_model,
                    verbose=False, enable_plotting=False,
                )
                resid_pred, _ = ok.execute("points", [t_lon], [t_lat])
                # Clip residual to ±3 sigma of context residuals to prevent kriging blow-up
                resid_std = float(c_resid.std()) + 1e-6
                resid_clipped = float(np.clip(resid_pred[0], -3 * resid_std, 3 * resid_std))
                pred_log = float(np.clip(a + b * t_goci + resid_clipped,
                                         self._log_min, self._log_max))
                preds[i] = max(0.0, float(np.expm1(pred_log)))
            except Exception:
                pred_log = float(np.clip(a + b * t_goci + float(c_resid.mean()),
                                         self._log_min, self._log_max))
                preds[i] = max(0.0, float(np.expm1(pred_log)))

        return preds
