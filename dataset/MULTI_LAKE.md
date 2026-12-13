# Multi-lake integration manifest

`dataset/lakes.py` makes the benchmark lake-agnostic. To add **Chaohu / Hongze** (and a
second satellite **Sentinel-3 OLCI**), provide the files below and register a
`LakeConfig` — no other code should need editing *except* the one-time `scene.py`
parameterization noted at the bottom.

## Per-lake data manifest (what each new lake must provide)

| file | shape / schema | notes |
|---|---|---|
| `split_index.csv` | rows = (scene_time_beijing, station_name, station_lon, station_lat, chl_value, grid_row, grid_col, split) | same columns as Taihu; `split` ∈ {train,val,test} by time; `chl_value` in mg/L (set `chl_unit_scale` if different) |
| `lake_meta_<lake>.npz` | keys `lake_mask (H,W bool)`, `lat (H,W)`, `lon (H,W)` | **H,W are the lake's own grid** — set `grid_hw` from this shape |
| `<sat>_cache.npy` | `(N_scenes, 2, H, W)` float16 = [value, mask] | one per satellite; produced by the caching script |
| `<sat>_scenes.json` | `{scene_time: row_index}` | index into the cache |
| `<sat>_station_features.csv` | (scene_time_beijing, station_name, `<sat>`_chl_pixel/flag/local/frac, valid_ratio) | satellite features sampled at station pixels |

Register in `dataset/lakes.py` (uncomment the `_chaohu()` / `_hongze()` skeletons),
then `TaihuDataset.from_lake("chaohu")` just works.

## Satellite / architecture branches (decide once GOCI coverage is confirmed)
- If **GOCI covers all three lakes**: register both `goci` and `s3_olci` per lake → full
  cross-lake × cross-sensor matrix.
- If **GOCI only covers Taihu** (likely): make **`s3_olci` the common `primary_satellite`
  across all three lakes** (enables cross-lake), keep **`goci` on Taihu only** (cross-sensor
  + the high-cadence panorama story). Set `primary_satellite="s3_olci"` on Chaohu/Hongze.

## Sentinel-3 OLCI ingestion (day-3 data)
- Retrieval over Case-2 water: do **not** trust the official L2 CHL; use C2RCC / an
  inland-water algorithm or a band-ratio index, then apply the **same per-scene
  normalization** (`scene_norm`, the goci_norm rule) so cross-sensor comparison is fair.
- Cadence note: S3 is ~daily (A+B), GOCI ~8×/day. Keep GOCI for the "high-frequency
  panorama" claim; S3 carries the cross-lake + cross-sensor claims.
- Alignment: reuse the station×overpass ±2h matching used for Taihu GOCI.

## One-time `scene.py` parameterization (do WHEN first non-Taihu data lands)
`dataset/scene.py` still hardcodes Taihu-only constants; these must read from the active
`LakeConfig` before a second lake runs. Deferred deliberately so it is done against the
real file format (avoids rework):
- Module constants `_META_NPZ`, `_DATA_ROOT`, `_CACHE_NPY`, `_CACHE_JSON` → take from `cfg`.
- **Grid `H, W` = 215, 272 is hardcoded** in the static-feature builder and elsewhere →
  read `cfg.grid_hw`. This is the main change; a different-sized lake breaks silently
  otherwise.
- `TaihuSceneDataset.__init__` should accept a `LakeConfig` (or lake name) and pass its
  paths/grid down.

Grep before that pass: `grep -rn "215\|272\|_CACHE_NPY\|_META_NPZ" dataset/ baselines/ scripts/`.

## Core replication set (do NOT run all ~20 models × 3 lakes × 2 sensors)
Per the diagnosis: **IGNNK · IDW · one channel model (U-Net/ConvCNP) · climatology ·
persistence · the reference method** — ~6 models × 3 lakes reproduces the three findings
and reports the cross-lake variation of the accuracy ceiling. Full roster stays on Taihu.
