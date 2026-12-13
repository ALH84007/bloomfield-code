"""dataset/lakes.py -- Lake registry for the multi-lake benchmark.

One `LakeConfig` bundles everything a single lake needs so the rest of the code is
lake-agnostic: split table, lake-mask/grid geometry, the (variable-size) pixel grid,
satellite caches, and the station-pixel feature table. To add Chaohu / Hongze, register
a new `LakeConfig` here and drop its files in place -- no code changes elsewhere.

Design intent (see paper/multi_lake_design.md):
  * Grid (H, W) is PER LAKE (Taihu is 215x272; Chaohu/Hongze will differ). Any module
    that currently hardcodes 215x272 must read it from the active LakeConfig.
  * A satellite is named ('goci' | 's3_olci' | ...). A lake may carry several; each has
    its own cache + station-feature table so cross-sensor comparison is a config switch.
  * chl_unit_scale converts the split file's CHL column to mg/m^3 (Taihu stores mg/L).
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).parents[1]          # chl/benchmarks
_REPO = Path(__file__).parents[2]          # chl


@dataclass(frozen=True)
class SatelliteSource:
    """One satellite for one lake: per-scene value+mask cache and station features."""
    name: str                              # 'goci', 's3_olci', 's2_msi'
    cache_npy: Path                        # (N_scenes, 2, H, W) float16: [value, mask]
    cache_json: Path                       # scene_time -> row index
    station_features_csv: Path | None = None   # precomputed sat features at stations
    normalize: str = "scene_norm"          # per-scene zero-mean/unit-var (goci_norm rule)


@dataclass(frozen=True)
class LakeConfig:
    name: str
    split_csv: Path                        # split_index.csv (train/val/test by time)
    lake_meta_npz: Path                    # keys: lake_mask (H,W bool), lat, lon (H,W)
    grid_hw: tuple[int, int]               # (H, W) -- PER LAKE, do not assume 215x272
    satellites: dict[str, SatelliteSource] = field(default_factory=dict)
    chl_unit_scale: float = 1000.0         # split CHL column -> mg/m^3
    primary_satellite: str = "goci"        # default sensor for single-sensor runs

    def sat(self, name: str | None = None) -> SatelliteSource:
        return self.satellites[name or self.primary_satellite]


# --------------------------------------------------------------------------------------
# Registry.  Taihu paths mirror the current hardcoded locations in taihu.py / scene.py.
# --------------------------------------------------------------------------------------
def _taihu() -> LakeConfig:
    data = Path(os.environ.get("SCENE_DATA_ROOT", _REPO / "data" / "tai"))
    meta = Path(os.environ.get("SCENE_META", _REPO / "data" / "tai" / "goci" / "full" / "lake_meta_taihu.npz"))
    return LakeConfig(
        name="tai",
        split_csv=data / "split_index.csv",
        lake_meta_npz=meta,
        grid_hw=(215, 272),
        chl_unit_scale=1000.0,
        primary_satellite="goci",
        satellites={
            "goci": SatelliteSource(
                name="goci",
                cache_npy=data / "goci_cache.npy",
                cache_json=data / "goci_scenes.json",
                station_features_csv=data / "goci_station_features.csv",
            ),
        },
    )


def _new_lake(short: str, grid_hw: tuple[int, int]) -> LakeConfig:
    """Chaohu/Hongze: per-lake data consolidated under data/<short>/ (reorg 2026-07);
    split_index.csv + station_meta.csv at the root; per-lake geolocation in
    data/<short>/goci/full/lake_meta_taihu.npz; GOCI rasters are per-scene npz under
    data/<short>/goci/full/scene_npz/ (cache_npy built on demand)."""
    data = _REPO / "data" / short
    return LakeConfig(
        name=short,
        split_csv=data / "split_index.csv",
        lake_meta_npz=data / "goci" / "full" / "lake_meta_taihu.npz",
        grid_hw=grid_hw,
        chl_unit_scale=1000.0,
        primary_satellite="goci",
        satellites={
            "goci": SatelliteSource(
                name="goci",
                cache_npy=data / "goci_cache.npy",        # built on demand (scene_npz -> cache)
                cache_json=data / "goci_scenes.json",
                station_features_csv=data / "goci_station_features.csv",
            ),
        },
    )
# Sentinel-3 OLCI added as a second SatelliteSource per lake when that data lands.

_REGISTRY: dict[str, "LakeConfig"] = {}


def register(cfg: LakeConfig) -> None:
    _REGISTRY[cfg.name] = cfg


def get_lake(name: str = "tai") -> LakeConfig:
    if name not in _REGISTRY:
        raise KeyError(f"lake '{name}' not registered; have {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available() -> list[str]:
    return sorted(_REGISTRY)


register(_taihu())
register(_new_lake("chao", (99, 201)))
register(_new_lake("hongze", (189, 241)))
