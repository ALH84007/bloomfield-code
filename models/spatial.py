"""
models/spatial.py
Leave-target-out spatial interpolation baselines (C1 configuration).
  IDWInterpolator        — inverse distance weighting, power p (default 2)
  OrdinaryKrigingInterpolator — PyKrige OrdinaryKriging, linear variogram

Both support:
  predict()       — scalar prediction at target station pixel (LOO protocol)
  predict_field() — full H_ORIG×W_ORIG CHL field at all lake pixels
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pykrige.ok import OrdinaryKriging

from dataset.lake_dataset import LakeDataset
from dataset.scene import H_ORIG, W_ORIG


def _idw_scalar(
    target_lon: float,
    target_lat: float,
    ctx_lons: np.ndarray,
    ctx_lats: np.ndarray,
    ctx_vals: np.ndarray,
    p: float = 2.0,
) -> float:
    dlat  = target_lat - ctx_lats
    dlon  = (target_lon - ctx_lons) * np.cos(np.radians(target_lat))
    dists = np.maximum(np.sqrt(dlat ** 2 + dlon ** 2), 1e-8)
    w = 1.0 / dists ** p
    return float(np.dot(w, ctx_vals) / w.sum())


def _idw_batch(
    query_lons: np.ndarray,
    query_lats: np.ndarray,
    ctx_lons: np.ndarray,
    ctx_lats: np.ndarray,
    ctx_vals: np.ndarray,
    p: float = 2.0,
) -> np.ndarray:
    """Vectorised IDW: (n_query,) prediction given (n_ctx,) control points."""
    dlat  = query_lats[:, None] - ctx_lats[None, :]
    dlon  = (query_lons[:, None] - ctx_lons[None, :]) * np.cos(np.radians(query_lats[:, None]))
    dists = np.maximum(np.sqrt(dlat ** 2 + dlon ** 2), 1e-8)
    w = 1.0 / dists ** p
    return (w * ctx_vals[None, :]).sum(axis=1) / w.sum(axis=1)


class IDWInterpolator:
    """Inverse distance weighting (p=2 default)."""

    def __init__(self, p: float = 2.0):
        self.p = p
        self._fallback_vals: dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame, chl_col: str = "chl_mg_m3") -> "IDWInterpolator":
        self._fallback_vals = train_df.groupby("station_name")[chl_col].mean().to_dict()
        self._global_fallback = float(train_df[chl_col].mean())
        return self

    def predict(self, dataset: LakeDataset, eval_df: pd.DataFrame) -> np.ndarray:
        """Scalar LOO prediction at each (scene, target_station) pair."""
        preds = np.empty(len(eval_df))
        has_extra = "extra_holdout" in eval_df.columns
        for i, (_, row) in enumerate(eval_df.iterrows()):
            scene  = row["scene_time_beijing"]
            target = row["station_name"]
            extra  = tuple(row["extra_holdout"]) if has_extra else ()
            ctx    = dataset.context_at(scene, target, extra)

            if len(ctx) == 0:
                preds[i] = self._fallback_vals.get(target, self._global_fallback)
                continue

            c_lons = dataset.station_meta.loc[ctx.index, "station_lon"].values.astype(float)
            c_lats = dataset.station_meta.loc[ctx.index, "station_lat"].values.astype(float)
            preds[i] = _idw_scalar(
                float(row["station_lon"]), float(row["station_lat"]),
                c_lons, c_lats, ctx.values.astype(float), p=self.p,
            )
        return preds

    def predict_field(
        self,
        dataset: LakeDataset,
        scene_time: str,
        extra_holdout: tuple[str, ...] = (),
    ) -> np.ndarray:
        """
        Full-field prediction for a single scene.

        Returns a (H_ORIG, W_ORIG) array; NaN outside the lake mask.
        dataset.load_lake_meta() must have been called beforehand.
        """
        rows, cols, p_lats, p_lons = dataset.lake_pixels
        ctx = dataset.context_for_field(scene_time, extra_holdout)

        field = np.full((H_ORIG, W_ORIG), np.nan)
        if len(ctx) == 0:
            field[rows, cols] = self._global_fallback
            return field

        c_lons = dataset.station_meta.loc[ctx.index, "station_lon"].values.astype(float)
        c_lats = dataset.station_meta.loc[ctx.index, "station_lat"].values.astype(float)
        c_vals = ctx.values.astype(float)

        pred_pixels = _idw_batch(p_lons, p_lats, c_lons, c_lats, c_vals, p=self.p)
        field[rows, cols] = np.clip(pred_pixels, 0.0, None)
        return field


class OrdinaryKrigingInterpolator:
    """
    Ordinary Kriging via PyKrige.
    variogram_model='spherical' handles spatial decay well; falls back to IDW
    on failure (identical coordinates, degenerate matrix, etc.).
    """

    def __init__(self, variogram_model: str = "spherical"):
        self.variogram_model = variogram_model
        self._fallback_vals: dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame, chl_col: str = "chl_mg_m3") -> "OrdinaryKrigingInterpolator":
        self._fallback_vals = train_df.groupby("station_name")[chl_col].mean().to_dict()
        self._global_fallback = float(train_df[chl_col].mean())
        return self

    def predict(self, dataset: LakeDataset, eval_df: pd.DataFrame) -> np.ndarray:
        """Scalar LOO prediction at each (scene, target_station) pair."""
        preds = np.empty(len(eval_df))
        has_extra = "extra_holdout" in eval_df.columns
        for i, (_, row) in enumerate(eval_df.iterrows()):
            scene  = row["scene_time_beijing"]
            target = row["station_name"]
            extra  = tuple(row["extra_holdout"]) if has_extra else ()
            ctx    = dataset.context_at(scene, target, extra)

            if len(ctx) == 0:
                preds[i] = self._fallback_vals.get(target, self._global_fallback)
                continue

            c_lons = dataset.station_meta.loc[ctx.index, "station_lon"].values.astype(float)
            c_lats = dataset.station_meta.loc[ctx.index, "station_lat"].values.astype(float)
            c_vals = ctx.values.astype(float)
            t_lon  = float(row["station_lon"])
            t_lat  = float(row["station_lat"])

            if len(ctx) == 1:
                preds[i] = float(c_vals[0])
                continue

            try:
                ok = OrdinaryKriging(
                    c_lons, c_lats, c_vals,
                    variogram_model=self.variogram_model,
                    verbose=False, enable_plotting=False,
                )
                z, _ = ok.execute("points", [t_lon], [t_lat])
                preds[i] = float(np.clip(z[0], 0.0, None))
            except Exception:
                preds[i] = _idw_scalar(t_lon, t_lat, c_lons, c_lats, c_vals, p=2.0)

        return preds

    def predict_field(
        self,
        dataset: LakeDataset,
        scene_time: str,
        extra_holdout: tuple[str, ...] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Full-field prediction for a single scene.

        Returns (field, sigma) both (H_ORIG, W_ORIG); NaN outside the lake mask.
        sigma is the Kriging standard deviation (uncertainty map).
        dataset.load_lake_meta() must have been called beforehand.
        """
        rows, cols, p_lats, p_lons = dataset.lake_pixels
        ctx = dataset.context_for_field(scene_time, extra_holdout)

        field = np.full((H_ORIG, W_ORIG), np.nan)
        sigma = np.full((H_ORIG, W_ORIG), np.nan)

        if len(ctx) == 0:
            field[rows, cols] = self._global_fallback
            return field, sigma

        c_lons = dataset.station_meta.loc[ctx.index, "station_lon"].values.astype(float)
        c_lats = dataset.station_meta.loc[ctx.index, "station_lat"].values.astype(float)
        c_vals = ctx.values.astype(float)

        if len(ctx) < 2:
            pred_pixels = _idw_batch(p_lons, p_lats, c_lons, c_lats, c_vals, p=2.0)
            field[rows, cols] = np.clip(pred_pixels, 0.0, None)
            return field, sigma

        try:
            ok = OrdinaryKriging(
                c_lons, c_lats, c_vals,
                variogram_model=self.variogram_model,
                verbose=False, enable_plotting=False,
            )
            z, ss = ok.execute("points", p_lons.tolist(), p_lats.tolist())
            field[rows, cols] = np.clip(np.array(z), 0.0, None)
            sigma[rows, cols] = np.sqrt(np.clip(np.array(ss), 0.0, None))
        except Exception:
            pred_pixels = _idw_batch(p_lons, p_lats, c_lons, c_lats, c_vals, p=2.0)
            field[rows, cols] = np.clip(pred_pixels, 0.0, None)

        return field, sigma
