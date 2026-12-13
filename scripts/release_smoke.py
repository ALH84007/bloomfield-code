"""Read an aggregate example and optionally inspect a few authorized archive rows."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--lake-dir', type=Path, help='optional authorized submitted lake directory')
    options = arg.parse_args()
    counts = ROOT/'reproduction/frozen/paper/submitted_split_counts.csv'
    with counts.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        assert sum(int(row[c]) for c in ('train_rows','val_rows','test_rows')) == int(row['total_rows'])
    assert sum(int(row['total_rows']) for row in rows) == 209696
    spec = json.loads((ROOT/'reproduction/spec_p3.json').read_text())
    assert set(spec) == {r['lake'] for r in rows}
    assert all(not Path(p).is_absolute() for models in spec.values() for p in models.values())
    print('Aggregate sample and P3 relative configuration verified (209696 indexed records).')
    if options.lake_dir:
        lake = options.lake_dir
        sample = pd.read_csv(lake/'split_index.csv', nrows=6)
        assert len(sample) == 6 and sample['split'].isin(['train','val','test']).all()
        pd.to_datetime(sample['scene_time_beijing'], format='%Y%m%d_%H%M%S', errors='raise')
        with np.load(lake/'goci/full/lake_meta_taihu.npz', allow_pickle=False) as meta:
            grid = meta['lake_mask'].shape
        for cache, key in (('goci_cache.npy','goci_scenes.json'),('olci_cache.npy','olci_dates.json')):
            reader = np.load(lake/cache, mmap_mode='r', allow_pickle=False)
            index = json.loads((lake/key).read_text())
            assert reader.shape == (len(index),2,*grid)
            assert np.isin(reader[0,1],(0,1)).all()
        print('Authorized lake index sample, cached mask channels and grid dimensions verified.')


if __name__ == '__main__':
    main()
