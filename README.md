# BloomField

**Benchmarking Whole-Lake Chlorophyll-a Field Reconstruction from Trusted Stations and Biased Satellites**

Ke Yu, Yu Shen, Yuwei Huang, Ziyue Li, Huan Zhang, and Shen Qu · AAAI-27 AI for Social Impact, submission 858

BloomField benchmarks scene-time chlorophyll-a (CHL) reconstruction on Lakes Tai, Chao, and Hongze. Sparse in-situ readings supply a concentration reference at monitored locations. GOCI-II and Sentinel-3 OLCI provide retrievals used as covariates and spatial proxies. The [companion data card](https://huggingface.co/datasets/ALH84001/bloomfield/blob/341902fd6e2ebace6b12c5e7ef97ce4d9cc177f4/README.md) describes the 2021–2024 benchmark and routes for acquiring authorized inputs. Citation metadata is in [CITATION.cff](CITATION.cff).

## Install and inspect

Use Python 3.12. For the read-only sample and frozen-result checks, install the small dependency set in a virtual environment. For model runners, install PyTorch appropriate to your operating system and accelerator first, then `requirements.txt`. Some baseline diagnostics additionally use `diffusers`, `tqdm`, and `einops`. The vendored packages retain their upstream dependency lists and terms.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduction.txt
python scripts/release_smoke.py
```

The sample is an aggregate table, requiring neither weights nor station files. With an authorized data snapshot, pass `--lake-dir inputs/data/submitted/tai` to the same smoke command to check a few input rows and the raster headers. To load one lake in the historical model code, set both lake variables before importing `dataset.scene`.

```bash
export BLOOMFIELD_INPUT_ROOT="$PWD/inputs"
export BLOOMFIELD_OUTPUT_ROOT="$PWD/runs"
export SCENE_DATA_ROOT="$BLOOMFIELD_INPUT_ROOT/data/submitted/tai"
export SCENE_META="$SCENE_DATA_ROOT/goci/full/lake_meta_taihu.npz"
export SCENE_OUT="$BLOOMFIELD_OUTPUT_ROOT/tai"
python -c 'from dataset.lake_dataset import LakeDataset; d = LakeDataset(); print(len(d.train), len(d.val), len(d.test))'
```

Input directories and per-file acquisition paths are documented in the data card and [reproduction index](reproduction/README.md). Stage exact approved assets rather than generating new match-ups. The historical `run_lake.sh` builds missing caches and launches model pipelines. Use it with a writable working copy of the inputs when those operations are intended.

## Configurations and results

| Configuration | Inputs |
| --- | --- |
| C1 | Available context station readings and location/time features, as implemented by each model |
| C2 | C1 plus scene-indexed GOCI-II |
| C3 | C2 plus the Beijing-day Sentinel-3 OLCI composite |
| C4 | Supported runners add a causal history stack to the C3 input family |

Leave-one-station-out tests exclude the target station from context. Model families retain different objectives and missing-input fallbacks. Sentinel-3 is held out of C2 inputs and the reported GOCI gradient loss. It contributes to C3 inputs, so its C3 structure score measures agreement after fusion. The reported U-Net/FNO runs use GOCI-only cosine Sobel loss at weight 0.5 or the matching no-gradient arm at weight 0. The optional `scene_rt.csv` gate was inactive in those runs.

Submission Table 2, the station rankings, and SI Table 16 can be checked against the [frozen tables](reproduction/frozen/paper/). Main Figs. 4–5 depend on frozen model fields and scene inputs. The map panels describe scene-time spatial structure and an illustrative risk layer. The six supplementary analysis groups and the original SI Fig. 10 are mapped to scripts and tables in the [reproduction index](reproduction/README.md).

## License and dependencies

The anonymous code snapshot carries an [MIT license](LICENSE) for BloomField author code. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for upstream terms and [vendor scope](VENDOR_SCOPE.md) for modules requiring permissions. The author-supplied research-analysis additions await confirmation under the same release terms. Data and pretrained weights have separate terms.
