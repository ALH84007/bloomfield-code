"""Shared station-graph builder (Gaussian kNN) used by the graph/kriging models."""
import numpy as np
import pandas as pd
import torch

def _build_graph(station_meta: pd.DataFrame):
    stations = list(station_meta.index)
    n = len(stations)
    lon = station_meta["station_lon"].values.astype(float)
    lat = station_meta["station_lat"].values.astype(float)
    dist = np.zeros((n, n))
    for i in range(n):
        dist[i] = _haversine_km(lon[i], lat[i], lon, lat)
    sigma = np.median(dist[dist > 0])
    w = np.exp(-(dist ** 2) / (sigma ** 2))
    np.fill_diagonal(w, 0.0)

    src, dst, weight = [], [], []
    for i in range(n):
        for j in range(n):
            if i != j:
                src.append(i)
                dst.append(j)
                weight.append(w[i, j])
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_weight = torch.tensor(weight, dtype=torch.float32)
    return stations, edge_index, edge_weight, sigma


def _haversine_km(lon1, lat1, lon2, lat2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))
