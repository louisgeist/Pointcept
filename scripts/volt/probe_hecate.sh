#!/usr/bin/env bash
# Volt-S downstream probes on hecate (one GPU, datasets one after the other), same protocol as the
# other backbones: tools/sweep_then_seeds.py (12-lr grid -> 10 seeds) on DALES / H3D / ECLAIR /
# OpenGF, then tools/probe_pureforest.py (L-BFGS). Idempotent: re-running skips finished phases and
# resumes an interrupted one (sweep_then_seeds), so it can simply be started again after a crash.
#
#   GPU=0 VARIANT=dec-blk12 TAG=tfix-ep190 scripts/volt/probe_hecate.sh [dales h3d eclair opengf pureforest]
#
# Run it in tmux; logs go to $ROOT/<ds>.log, one line per dataset to $ROOT/status.txt.
set -u
cd "$(dirname "$0")/../.."

GPU=${GPU:-0}
VARIANT=${VARIANT:-dec-blk12}
TAG=${TAG:-tfix-ep190}
WEIGHT=${WEIGHT:-ckpt/volt-tfix/model_ep190_ema.pth}
EXTRA=${EXTRA:-num_worker=12}  # hecate: 40 cores / 62 GB shared with other jobs
PY=${PY:-/home/lgeist/.local/share/mamba/envs/pointcept/bin/python}
ROOT=exp/volt_probe/$TAG-$VARIANT
DATASETS=("$@")
[ ${#DATASETS[@]} -eq 0 ] && DATASETS=(dales h3d eclair opengf pureforest)

mkdir -p "$ROOT"
export CUDA_VISIBLE_DEVICES=$GPU
# numpy madvise(MADV_HUGEPAGE) + fragmented RAM on hecate = failing synchronous compaction on every
# page fault: GridSample on a DALES subtile 25 s -> 0,4 s with it off (2026-12-01).
export NUMPY_MADVISE_HUGEPAGE=0
# probe_pureforest.py imports pointcept in-process (sweep_then_seeds now inserts sys.path itself).
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
stamp() { date "+%F %T"; }

for ds in "${DATASETS[@]}"; do
    echo "$(stamp) $ds start (GPU $GPU)" >> "$ROOT/status.txt"
    if [ "$ds" = pureforest ]; then
        "$PY" tools/probe_pureforest.py \
            --config-file "configs/pureforest/probe-volt-s-v1m0-pureforest-$VARIANT.py" \
            --work-dir "$ROOT/pureforest" --amp --options weight="$WEIGHT" \
            >> "$ROOT/$ds.log" 2>&1
    else
        "$PY" tools/sweep_then_seeds.py \
            --grid-config "configs/$ds/volt-s-v1m0-$ds-lin-grid-$VARIANT.py" \
            --weight "$WEIGHT" --save-root "$ROOT/$ds" --n-seeds 10 \
            --wandb-group "volt-$TAG-$VARIANT-$ds" --extra-options "$EXTRA" \
            >> "$ROOT/$ds.log" 2>&1
    fi
    rc=$?
    echo "$(stamp) $ds exit $rc" >> "$ROOT/status.txt"
done
