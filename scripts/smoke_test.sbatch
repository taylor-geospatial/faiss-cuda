#!/bin/bash
# Smoke-test a built faiss-cuda wheel: install into a fresh venv on a GPU
# node, run a tiny GPU index search to confirm the runtime CUDA preload
# + extension import + GPU kernel invocation all work end-to-end.
#
# Usage:
#   sbatch --account=<PROJECT> scripts/smoke_test.sbatch <path/to/wheel.whl>
#
#SBATCH --job-name=faiss-cuda-smoke
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

set -euo pipefail
mkdir -p logs

cd "${SLURM_SUBMIT_DIR:-$PWD}"

WHEEL="${1:?usage: smoke_test.sbatch <wheel-path>}"
[ -f "$WHEEL" ] || { echo "wheel not found: $WHEEL" >&2; exit 1; }

# Pick the matching extras based on wheel filename.
case "$(basename "$WHEEL")" in
    faiss_cuda-*)         EXTRAS="" ;;       # CUDA 13 default package
    faiss_cuda_cu128-*)   EXTRAS="" ;;       # CUDA 12.8
    *) echo "unknown wheel name: $WHEEL" >&2; exit 1 ;;
esac

source /etc/profile.d/lmod.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash 2>/dev/null || true
module unload cuda 2>/dev/null || true

VENV="$(mktemp -d "/tmp/faiss-smoke-${SLURM_JOB_ID:-$$}-XXX")/venv"
uv venv --python "$PY_VERSION" "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# Make sure spack gcc's libstdc++ is on LD_LIBRARY_PATH at runtime — RAILS
# RHEL 8 ships libstdc++ too old for our GLIBCXX_3.4.29 (needs gcc >= 11).
GCC_LIBDIR="/sw/spack/v1/apps/gcc/11.4.0-gcc-8.5.0-d6zlqss/lib64"
[ -d "$GCC_LIBDIR" ] && export LD_LIBRARY_PATH="$GCC_LIBDIR:${LD_LIBRARY_PATH:-}"

echo "==> Installing $WHEEL"
# RAILS is glibc 2.28; our wheel tags manylinux_2_34 so neither pip nor uv will
# install it on this host. Bypass: install deps via pip, then unzip the wheel
# directly into site-packages (a wheel IS a zip).
SITE_PACKAGES="$(python -c 'import site; print(site.getsitepackages()[0])')"
WHEEL_DEPS=$(python - "$WHEEL" <<'PY'
import sys, zipfile, re
with zipfile.ZipFile(sys.argv[1]) as z:
    meta = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
    text = z.read(meta).decode()
deps = []
for line in text.splitlines():
    if line.startswith("Requires-Dist:"):
        # Skip extras (e.g. fix-cuda).
        if ";" in line and "extra ==" in line:
            continue
        deps.append(line.split(":",1)[1].strip())
print(" ".join(deps))
PY
)
echo "Resolved runtime deps: $WHEEL_DEPS"
uv pip install --quiet $WHEEL_DEPS
echo "Unzipping wheel into $SITE_PACKAGES"
unzip -oq "$WHEEL" -d "$SITE_PACKAGES"

echo "==> Running GPU smoke test on $(hostname)"
nvidia-smi -L
python - <<'PY'
import faiss
import numpy as np
print("faiss", faiss.__version__)
print("num gpus:", faiss.get_num_gpus())
res = faiss.StandardGpuResources()
d, nb, nq = 64, 10000, 5
xb = np.random.random((nb, d)).astype("float32")
xq = np.random.random((nq, d)).astype("float32")
index = faiss.GpuIndexFlatL2(res, d)
index.add(xb)
D, I = index.search(xq, 4)
print("search OK, indices shape:", I.shape, "dists shape:", D.shape)
print("first row:", I[0].tolist())
print("ALL GOOD")
PY

deactivate
echo "==> smoke test passed"
