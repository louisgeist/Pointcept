#!/bin/bash
# Inference-speed bench of Volt-S (pool3-k5-tfix) on MALiBU3D, in the conditions of the paper's
# Tab. 2 throughput reruns (JZ 1659402/1659403): 1x A100 gpu_p5, 8 CPUs, batch 1, random init,
# test split of data/malibu3d (= $WORK/Pointcept/data/flair3d_plus_v2), the same 200 tiles as
# job 1442893 (--tile-names-from), 10 warmup tiles, cache warmup, fp32.
#
# Two passes on the same node:
#   1. fp32: LitePT-B + SpUNet (controls, to compare with 1659402) + Volt;
#   2. Volt with --amp-from-config (enable_amp_eval, float16 = what its tester really runs).
#
# Submit from the Pointcept-volt repo root, in a login shell:
#   mkdir -p logs/slurm && sbatch scripts/volt/sbatch_bench_inference_speed.sh
#   NUM_TILES=12 NUM_WARMUP=2 FP32_BACKBONES=volt sbatch --time=00:20:00 scripts/volt/sbatch_bench_inference_speed.sh
#
#SBATCH -A uhn@a100
#SBATCH -C a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --comment=volt,evaluate
#SBATCH --output=/lustre/fswork/projects/rech/unv/usi32yh/Pointcept-volt/logs/slurm/bench_inf_%j.out
#SBATCH --error=/lustre/fswork/projects/rech/unv/usi32yh/Pointcept-volt/logs/slurm/bench_inf_%j.err
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --job-name=volt-bench_inf

# No `set -u`: conda activate.d scripts may reference unset vars.
set -eo pipefail

REPO_ROOT=/lustre/fswork/projects/rech/unv/usi32yh/Pointcept-volt
TILE_NAMES_FROM=${TILE_NAMES_FROM:-/lustre/fswork/projects/rech/unv/usi32yh/Pointcept/stats/flair3d/inference_speed_bench/1442893/summary.json}
NUM_TILES=${NUM_TILES:-}            # empty = all tiles of TILE_NAMES_FROM
NUM_WARMUP=${NUM_WARMUP:-10}
FP32_BACKBONES=${FP32_BACKBONES:-"litept_b spunet volt"}
AMP_BACKBONES=${AMP_BACKBONES:-"volt"}
OUT_ROOT=${OUT_ROOT:-$REPO_ROOT/stats/malibu3d/inference_speed_bench/$SLURM_JOB_ID}

module purge
module load arch/a100
module load cuda/12.1.0
module load miniforge/24.9.0
conda deactivate && while [ -n "$CONDA_DEFAULT_ENV" ]; do conda deactivate; done
conda activate pointcept_124

export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$REPO_ROOT"
POINTOPS_PATH=/lustre/fswork/projects/rech/unv/usi32yh/Pointcept/pointops_build_a100/lib/python3.10/site-packages/pointops-1.0-py3.10-linux-x86_64.egg
export PYTHONPATH="$REPO_ROOT:$POINTOPS_PATH${PYTHONPATH:+:$PYTHONPATH}"

echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ -n "$NUM_TILES" ]; then
    # Smoke: first NUM_TILES names of TILE_NAMES_FROM.
    mkdir -p "$OUT_ROOT"
    python -c "import json,sys; d=json.load(open(sys.argv[1])); d['tile_names']=d['tile_names'][:int(sys.argv[2])]; json.dump(d,open(sys.argv[3],'w'))" \
        "$TILE_NAMES_FROM" "$NUM_TILES" "$OUT_ROOT/tile_names.json"
    TILE_NAMES_FROM=$OUT_ROOT/tile_names.json
fi

common=(--split test --num-warmup "$NUM_WARMUP" --seed 42 --device cuda:0 --tile-names-from "$TILE_NAMES_FROM")
STATUS=0
if [ -n "$FP32_BACKBONES" ]; then
    # shellcheck disable=SC2086
    python tools/bench_inference_speed.py "${common[@]}" --backbones $FP32_BACKBONES \
        --out-dir "$OUT_ROOT/fp32" || STATUS=$?
fi
if [ -n "$AMP_BACKBONES" ]; then
    # shellcheck disable=SC2086
    python tools/bench_inference_speed.py "${common[@]}" --backbones $AMP_BACKBONES \
        --amp-from-config --out-dir "$OUT_ROOT/amp_config" || STATUS=$?
fi
echo "done (status $STATUS), results under $OUT_ROOT"
exit $STATUS
