#!/bin/bash
# Build faiss-cuda wheels on TGI RAILS.
#
# Usage:
#   sbatch --account=<PROJECT> scripts/rails.sbatch
#   sbatch --account=<PROJECT> --export=ALL,VARIANTS="cuda12" scripts/rails.sbatch
#
# Build is CPU-only: nvcc emits cubins without touching a GPU. cpu_amd gives us
# 64 AMD EPYC cores at 0.4 SU/core/hr (~5x cheaper than gpu_a100 with a GPU).
# Override with --partition=cpu (Sapphire Rapids, 96 cores) for max speed at 2.5x cost.
#
#SBATCH --job-name=faiss-cuda-build
#SBATCH --partition=cpu_amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

set -euo pipefail
mkdir -p logs

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Per-job node-local scratch for compiler intermediates (.s, .o, .fatbin, etc).
# Node /tmp is 1.9-3.84TB and node-local; namespace by job id and wipe on exit.
JOB_TMP="/tmp/faiss-cuda-${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
export TMPDIR="$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT

: "${VARIANTS:=cuda12 cuda13}"
: "${PY_VERSION:=3.12}"
: "${CACHE_ROOT:=$HOME/.faiss-cuda-cache}"

export PY_VERSION CACHE_ROOT
export NJOB="${SLURM_CPUS_PER_TASK:-$(nproc --all)}"

echo "==> faiss-cuda build on $(hostname)"
echo "    variants=${VARIANTS}  python=${PY_VERSION}  njob=${NJOB}"
echo "    cache=${CACHE_ROOT}"

# Serialize submodule init across concurrent jobs to avoid .git lock races.
(
    flock -w 120 9 || { echo "ERROR: could not acquire submodule lock" >&2; exit 1; }
    git submodule update --init --recursive
) 9>"$HOME/.faiss-submodule-init.lock"

bash scripts/rails_build.sh ${VARIANTS}
