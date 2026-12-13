"""
dataset/taihu.py
Loads split_index.csv and provides per-split DataFrames plus fast context lookup.

Environment variable SCENE_DATA_ROOT overrides the default path to the data directory.
Default: two levels above this file (i.e.  <repo_root>/../../data  when the repo
is placed at  chl/benchmarks/ ).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

_DEFAULT_DATA_ROOT = Path(os.environ.get(
    "SCENE_DATA_ROOT",
    Path(__file__).parents[2] / "data",
))
_DEFAULT_LAKE_META = Path(os.environ.get(
    "SCENE_META",
    Path(__file__).parents[2] / "data" / "tai" / "goci" / "full" / "lake_meta_taihu.npz",
))


class LakeDataset:
    """
    Aligned (scene × station) pairs for the Taihu CHL reconstruction benchmark.

    Parameters
    ----------
    split_csv : path-like, optional
        Path to split_index.csv.  Defaults to <SCENE_DATA_ROOT>/split_index.csv.
    """

    SPLITS = ("train", "val", "test")

    @classmethod
    def from_lake(cls, name: str = "tai"):
        """Construct via the multi-lake registry (dataset/lakes.py).

        Resolves the split table, lake-meta, and satellite caches for `name`, so the
        same benchmark code runs on Taihu / Chaohu / Hongze by changing one string.
        Lake-specific paths (meta, GOCI features) are pre-bound onto the instance as
        `.cfg` and auto-used by load_lake_meta()/load_goci_features() when called
        without arguments.
        """
        from dataset.lakes import get_lake
        cfg = get_lake(name)
        ds = cls(split_csv=cfg.split_csv)
        ds.cfg = cfg
        return ds

    def __init__(self, split_csv: Path | str | None = None):
        self.cfg = None
        if split_csv is None:
            split_csv = _DEFAULT_DATA_ROOT / "split_index.csv"
        df = pd.read_csv(split_csv)
        df["chl_mg_m3"] = df["chl_value"] * 1000.0       # mg/L → mg/m³
        df["scene_dt"] = pd.to_datetime(
            df["scene_time_beijing"].astype(str), format="%Y%m%d_%H%M%S"
        )
        df["doy"]  = df["scene_dt"].dt.dayofyear
        df["hour"] = df["scene_dt"].dt.hour + df["scene_dt"].dt.minute / 60.0
        self._df = df

        # scene_time × station_name → chl_mg_m3  (for context lookup)
        self._pivot = df.pivot_table(
            index="scene_time_beijing",
            columns="station_name",
            values="chl_mg_m3",
            aggfunc="first",
        )
        self._log_pivot = np.log1p(self._pivot)

        self.stations: list[str] = sorted(df["station_name"].unique())
        self.station_meta: pd.DataFrame = (
            df[["station_name", "station_lon", "station_lat"]]
            .drop_duplicates()
            .set_index("station_name")
        )

    # ------------------------------------------------------------------
    # Split accessors
    # ------------------------------------------------------------------

    @property
    def train(self) -> pd.DataFrame:
        return self._split("train")

    @property
    def val(self) -> pd.DataFrame:
        return self._split("val")

    @property
    def test(self) -> pd.DataFrame:
        return self._split("test")

    def _split(self, name: str) -> pd.DataFrame:
        return self._df[self._df["split"] == name].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Context lookup
    # ------------------------------------------------------------------

    def context_at(
        self,
        scene_time: str,
        exclude_station: str,
        extra_holdout: tuple[str, ...] = (),
    ) -> pd.Series:
        """
        CHL (mg/m³) of context stations at scene_time.

        exclude_station  : the target (always excluded — LOO protocol)
        extra_holdout    : additional stations to withhold, simulating a
                           sparser network (Leave-K-out when len > 0)
        """
        if scene_time in self._pivot.index:
            drop = {exclude_station, *extra_holdout}
            ctx = self._pivot.loc[scene_time].drop(list(drop), errors="ignore")
        else:
            ctx = pd.Series(dtype=float)
        return ctx.dropna()

    def log_pivot(self) -> pd.DataFrame:
        """log1p-transformed pivot table (for GBM features)."""
        return self._log_pivot

    # ------------------------------------------------------------------
    # Lake mask / pixel grid
    # ------------------------------------------------------------------

    def load_lake_meta(self, lake_meta_path: Path | str | None = None) -> None:
        """
        Load lake_meta_taihu.npz to enable full-field prediction.

        Expected keys: lake_mask (H,W bool), lat (H,W), lon (H,W).
        After loading, ``dataset.lake_pixels`` is available.
        """
        if lake_meta_path is None:
            lake_meta_path = self.cfg.lake_meta_npz if self.cfg else _DEFAULT_LAKE_META
        meta = np.load(lake_meta_path)
        self._lake_mask: np.ndarray = meta["lake_mask"].astype(bool)
        self._lake_lat: np.ndarray = meta["lat"].astype(np.float64)
        self._lake_lon: np.ndarray = meta["lon"].astype(np.float64)
        rows, cols = np.where(self._lake_mask)
        self._lake_rows: np.ndarray = rows
        self._lake_cols: np.ndarray = cols

    @property
    def lake_pixels(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (row_idx, col_idx, lats, lons) for all in-lake pixels.
        Raises RuntimeError if load_lake_meta() has not been called.
        """
        if not hasattr(self, "_lake_rows"):
            raise RuntimeError("Call dataset.load_lake_meta() first.")
        return (
            self._lake_rows,
            self._lake_cols,
            self._lake_lat[self._lake_rows, self._lake_cols],
            self._lake_lon[self._lake_rows, self._lake_cols],
        )

    def context_for_field(
        self,
        scene_time: str,
        extra_holdout: tuple[str, ...] = (),
    ) -> pd.Series:
        """
        CHL (mg/m³) of all available stations at scene_time.

        Unlike context_at(), no station is excluded as 'target' — this is for
        full-field prediction where query points are arbitrary lake pixels.
        extra_holdout can still remove stations to simulate sparser networks.
        """
        if scene_time in self._pivot.index:
            ctx = self._pivot.loc[scene_time]
            if extra_holdout:
                ctx = ctx.drop(list(extra_holdout), errors="ignore")
            return ctx.dropna()
        return pd.Series(dtype=float)

    # ------------------------------------------------------------------
    # GOCI satellite features at station pixels
    # ------------------------------------------------------------------

    def load_goci_features(self, goci_csv: Path | str | None = None) -> None:
        """
        Load pre-computed GOCI features at station pixels.
        Call this once before building C2/C3 feature matrices.
        Default path: <SCENE_DATA_ROOT>/goci_station_features.csv
        """
        if goci_csv is None:
            if self.cfg is not None:
                goci_csv = self.cfg.sat().station_features_csv
            else:
                goci_csv = _DEFAULT_DATA_ROOT / "goci_station_features.csv"
        gf = pd.read_csv(goci_csv)
        # Index by (scene_time, station) for O(1) lookup
        self._goci = gf.set_index(["scene_time_beijing", "station_name"])

    def goci_features_at(self, scene_time: str, station: str) -> dict:
        """
        Return GOCI features for one (scene, station) pair.
        Returns NaN fields if not available or load_goci_features not called.
        """
        _nan = {
            "goci_chl_pixel":  float("nan"),
            "goci_flag_pixel": float("nan"),
            "goci_chl_local":  float("nan"),
            "goci_frac_local": 0.0,
            "valid_ratio":     float("nan"),
        }
        if not hasattr(self, "_goci"):
            return _nan
        try:
            row = self._goci.loc[(scene_time, station)]
            return {
                "goci_chl_pixel":  row["goci_chl_pixel"],
                "goci_flag_pixel": row["goci_flag_pixel"],
                "goci_chl_local":  row["goci_chl_local"],
                "goci_frac_local": row["goci_frac_local"],
                "valid_ratio":     row["valid_ratio"],
            }
        except KeyError:
            return _nan
