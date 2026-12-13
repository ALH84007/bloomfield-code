#!/usr/bin/env bash
# =============================================================================
# run_lake.sh -- ONE command to run the whole benchmark for one or more lakes.
#
# For each lake it: (1) builds the GOCI/OLCI caches if missing, (2) runs every
# model x its valid configs x every seed (resumable), (3) evaluates. Outputs are
# isolated per lake in  outputs/<lake>/  so results never collide and stay
# directly comparable across lakes and across servers.
#
# Usage (activate the venv first):
#     ./run_lake.sh                 # the 2 remaining lakes: chao then hongze
#     ./run_lake.sh chao            # just one lake
#     ./run_lake.sh chao hongze tai # explicit list, in order
#
# Knobs (env vars):
#     GPUS=2 PER_GPU=4 MIN_FREE_MB=8000 SEEDS="1 2 3" ./run_lake.sh chao
#     PYTHON=/path/to/python ./run_lake.sh          # override interpreter
#   GPUS defaults to the detected count. PER_GPU = max jobs packed per GPU (models are small,
#   ~3-8 GB, so 3-4 is fine and holds tens of GB). MIN_FREE_MB = only launch on a card with at
#   least this much FREE VRAM -> lets the run SHARE GPUs with other users, grabbing free memory
#   as it appears and never OOMing (set 0 for a dedicated GPU). Resumable: re-run the same command
#   to continue where it stopped (per-lake .done markers under outputs/<lake>/train_logs/).
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")"                       # -> benchmarks/
REPO="$(cd .. && pwd)"
PYTHON="${PYTHON:-python}"

LAKES=("$@"); [ ${#LAKES[@]} -eq 0 ] && LAKES=(chao hongze)
GPUS="${GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l)}"; [ "${GPUS:-0}" -lt 1 ] && GPUS=1
GPU_IDS="${GPU_IDS:-}"   # optional: comma-sep physical GPU indices to pin to (e.g. GPU_IDS=1 for GPU1 only)
PER_GPU="${PER_GPU:-2}"             # max jobs/GPU (heavy diffusion UNets use ~14-16GB each)
MIN_FREE_MB="${MIN_FREE_MB:-24000}"  # only launch on a card with >=24GB free (a heavy diffusion job's
                                     # TRUE footprint; 15GB let 24GB jobs launch into too little VRAM -> OOM)
TINY_FREE_MB="${TINY_FREE_MB:-3500}"  # smaller gate for the ~1-3GB graph/station models -> they squeeze
                                      # into a card nearly full for another user (a few GB free)
SEEDS="${SEEDS:-1 2 3}"

# Curated model set (18) — selected on data-fit + recency + reviewer coverage (see paper
# model-selection rationale). Generative/diffusion (diffrecon pristi sda fm), fusion GNN
# (ignnk_sat ggnet mmgn vnnet), CNN/operator/attention (unet fno perceiver), recent imputer baselines
# (darkfarseer imputeformer), classical/assimilation anchors (spatial gp ignnk da). The full REG
# stays available in run.py; override here, e.g. MODELS="unet ignnk_sat diffrecon".
MODELS="${MODELS:-diffrecon pristi sda fm ignnk_sat ggnet mmgn vnnet unet unet0 fno fno0 perceiver darkfarseer imputeformer spatial gp ignnk da}"

echo "########  lakes=[${LAKES[*]}]  gpus=$GPUS  per-gpu=$PER_GPU  seeds=$SEEDS  ########"
echo "########  models=[$MODELS]  ########"

for L in "${LAKES[@]}"; do
    root="$REPO/data/$L"
    if [ ! -d "$root" ]; then echo ">>> skip $L : no data/$L"; continue; fi
    export SCENE_DATA_ROOT="$root"
    export SCENE_META="$root/goci/full/lake_meta_taihu.npz"
    export SCENE_OUT="$PWD/outputs/$L"
    export SCENE_DUMP_FIELDS=1        # field runners dump sampled fields for struct_axes (opt-in)
    mkdir -p "$SCENE_OUT"
    echo ""
    echo "==================  LAKE: $L  ->  $SCENE_OUT  =================="

    # 1) one-time caches + station-feature tables (built if missing, each independently)
    [ -f "$root/goci_cache.npy" ] || "$PYTHON" scripts/cache_goci.py || { echo "cache_goci FAILED for $L"; continue; }
    [ -f "$root/olci_cache.npy" ] || "$PYTHON" scripts/cache_olci.py || echo "cache_olci failed (OLCI/C3 degraded)"
    # station-feature covariates are TRAINING inputs for the fusion GNN (ggnet C2/C3) -- build if missing
    [ -f "$root/goci_station_features.csv" ] || "$PYTHON" scripts/extract_goci_features.py || echo "extract_goci_features failed"
    [ -f "$root/olci_station_features.csv" ] || "$PYTHON" scripts/extract_olci_features.py || echo "extract_olci_features failed"

    # 2) full model suite (all models x valid configs x seeds), resumable
    echo "--- training/inference: all models ---"
    "$PYTHON" scripts/run.py --gpus "$GPUS" --per-gpu "$PER_GPU" --min-free-mb "$MIN_FREE_MB" \
        --tiny-free-mb "$TINY_FREE_MB" ${GPU_IDS:+--gpu-ids "$GPU_IDS"} \
        --seeds $SEEDS --only $MODELS \
        --lock-name ".orch_${L}.lock" || echo "run.py reported some model failures (see $SCENE_OUT/train_logs); continuing to eval"

    # 3) evaluation: station axes (CRPS/Brier_c/PICP/r_struct) + dense two-satellite structure
    echo "--- evaluation: station axes (ci_axes) + dense two-satellite structure (struct_axes) ---"
    "$PYTHON" scripts/ci_axes.py     || echo "ci_axes failed for $L"
    "$PYTHON" scripts/struct_axes.py || echo "struct_axes failed for $L"
    echo "==================  DONE: $L  (results: $SCENE_OUT/ci_axes.csv + struct_axes.csv)  =================="
done

echo ""
echo "########  all requested lakes finished. Per-lake results under outputs/<lake>/  ########"
