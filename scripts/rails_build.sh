#!/usr/bin/env bash
# Native faiss-cuda wheel build on TGI RAILS (or any RHEL 8 / glibc 2.28 host).
# No container. Uses system CUDA toolkit + system openblas-devel + system gcc.
# auditwheel post-processes into manylinux_2_28; CUDA libs are excluded from the
# wheel and resupplied at user install time via nvidia-*-cuXX PyPI deps.
#
# Usage:
#   scripts/rails_build.sh                 # both packages (cuda13 needs CUDA 13 toolkit)
#   scripts/rails_build.sh cuda12          # single package
#
# Env knobs:
#   CUDA_HOME=/usr/local/cuda          path to CUDA toolkit install (must match package)
#   PY_VERSION=3.12
#   NJOB=$(nproc)
#   CACHE_ROOT=$HOME/.faiss-cuda-cache
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CACHE_ROOT="${CACHE_ROOT:-$HOME/.faiss-cuda-cache}"
PY_VERSION="${PY_VERSION:-3.12}"
NJOB="${NJOB:-$(nproc --all)}"

mkdir -p "$CACHE_ROOT" "$REPO_DIR/wheelhouse" "$REPO_DIR/wheelhouse-raw"

# RAILS modules: bring in modern gcc. CUDA module is intentionally NOT loaded;
# we point CMake explicitly at the toolkit version that matches each package.
source /etc/profile.d/lmod.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash 2>/dev/null || true
if command -v module >/dev/null 2>&1; then
    module unload cuda 2>/dev/null || true
    module load gcc/11.4.0 2>/dev/null || true
fi

# ccache is optional; only enable if installed and executable.
if command -v ccache >/dev/null 2>&1 && [ -x "$(command -v ccache)" ]; then
    export CCACHE_DIR="${CACHE_ROOT}/ccache"
    export CMAKE_C_COMPILER_LAUNCHER=ccache
    export CMAKE_CXX_COMPILER_LAUNCHER=ccache
    export CMAKE_CUDA_COMPILER_LAUNCHER=ccache
    mkdir -p "$CCACHE_DIR"
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required (https://docs.astral.sh/uv/). Install with: pip install --user uv" >&2
    exit 1
fi

variants=("$@")
[ ${#variants[@]} -eq 0 ] && variants=(cuda12 cuda13)

resolve_cuda_home() {
    # Pick a CUDA toolkit matching the requested package major. cuda12 needs
    # nvcc >= 12.8: sm_100/sm_120 targets don't exist in older toolkits, so the
    # spack v1.1 tree (12.8.x) must win over v1 (12.2.x).
    local pkg="$1"
    local desired_major
    case "$pkg" in
        cuda12) desired_major=12 ;;
        cuda13) desired_major=13 ;;
    esac

    # 1. Honor explicit CUDA_HOME if it matches.
    if [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then
        local v; v=$("$CUDA_HOME/bin/nvcc" --version | grep -oE 'release [0-9]+' | head -1 | awk '{print $2}')
        if [ "$v" = "$desired_major" ]; then
            echo "$CUDA_HOME"
            return 0
        fi
    fi

    # 2. RAILS-specific spack paths (preferred — older, faiss-compatible toolkits).
    #    v1 has cuda 12.2.x; v1.1 has cuda 12.8.x and 13.0.x.
    local candidate
    local spack_globs=(
        "/sw/spack/v1.1/apps/cuda/${desired_major}.*"
        "/sw/spack/v1/apps/cuda/${desired_major}.*"
    )
    local root
    for root in "${spack_globs[@]}"; do
        for candidate in $root; do
            if [ -x "$candidate/bin/nvcc" ]; then
                local v; v=$("$candidate/bin/nvcc" --version | grep -oE 'release [0-9]+' | head -1 | awk '{print $2}')
                if [ "$v" = "$desired_major" ]; then
                    echo "$candidate"
                    return 0
                fi
            fi
        done
    done

    # 3. Generic /usr/local fallback (only matching major, not minor).
    for candidate in /usr/local/cuda-${desired_major}.* /usr/local/cuda-${desired_major} /usr/local/cuda; do
        if [ -x "$candidate/bin/nvcc" ]; then
            local v; v=$("$candidate/bin/nvcc" --version | grep -oE 'release [0-9]+' | head -1 | awk '{print $2}')
            if [ "$v" = "$desired_major" ]; then
                echo "$candidate"
                return 0
            fi
        fi
    done
    return 1
}

apply_faiss_patch() {
    (
        flock -w 120 9 || { echo "ERROR: could not acquire patch lock" >&2; exit 1; }
        git -C "$REPO_DIR/faiss" reset --hard HEAD >/dev/null
        git -C "$REPO_DIR" apply "$REPO_DIR/patches/disable-faiss-example-module.patch"
    ) 9>"$HOME/.faiss-patch.lock"
}

build_one() {
    local pkg="$1"
    local cuda_archs cudart_lib cublas_lib cublaslt_lib

    case "$pkg" in
        cuda12)
            # sm_70 (V100) lives here only — CUDA 13 dropped Volta. Plain "120"
            # (SASS+PTX) gives forward-compat JIT on future arches.
            cuda_archs="70-real;75-real;80-real;86-real;89-real;90-real;100-real;120"
            cudart_lib="libcudart.so.12"
            cublas_lib="libcublas.so.12"
            cublaslt_lib="libcublasLt.so.12"
            ;;
        cuda13)
            cuda_archs="75-real;80-real;86-real;89-real;90-real;100-real;103-real;120"
            cudart_lib="libcudart.so.13"
            cublas_lib="libcublas.so.13"
            cublaslt_lib="libcublasLt.so.13"
            ;;
        *)
            echo "Unknown package: $pkg (expected cuda12 or cuda13)" >&2
            return 1
            ;;
    esac

    local cuda_home
    if ! cuda_home=$(resolve_cuda_home "$pkg"); then
        echo "ERROR: no CUDA toolkit matching $pkg found on host." >&2
        echo "       Set CUDA_HOME=/path/to/cuda-${pkg#cuda} or install matching toolkit." >&2
        return 1
    fi
    echo "==> $pkg using CUDA toolkit at $cuda_home"

    # Namespace per (package, python) so parallel jobs don't clobber each other.
    local pytag; pytag="py${PY_VERSION//./}"
    local venv="${CACHE_ROOT}/venv-${pkg}-${pytag}"
    local install_prefix="${CACHE_ROOT}/faiss-install-${pkg}-${pytag}"
    local build_dir="${CACHE_ROOT}/build-${pkg}-${pytag}"

    rm -rf "$install_prefix" "$build_dir"
    mkdir -p "$install_prefix" "$build_dir"

    if [ ! -d "$venv" ]; then
        echo "==> Creating venv $venv (python $PY_VERSION)"
        uv venv --python "$PY_VERSION" "$venv"
    fi
    # shellcheck disable=SC1091
    source "$venv/bin/activate"

    echo "==> Provisioning Python build deps"
    uv pip install --quiet \
        "swig" "scikit-build-core" "numpy>=2,<3" \
        "build" "auditwheel" "patchelf"

    export CUDA_HOME="$cuda_home"
    export CUDACXX="$cuda_home/bin/nvcc"
    export PATH="$cuda_home/bin:$PATH"

    apply_faiss_patch

    echo "==> Building C++ faiss for $pkg (archs: $cuda_archs, jobs: $NJOB)"
    # -static-libstdc++ / -static-libgcc bake the C++ runtime into libfaiss.so
    # so the wheel has no external libstdc++ dependency and can be tagged
    # manylinux_2_28 even though it was compiled with GCC 11.
    cmake -S "$REPO_DIR/faiss" -B "$build_dir" \
        -DFAISS_OPT_LEVEL=generic \
        -DFAISS_ENABLE_GPU=ON \
        -DFAISS_ENABLE_CUVS=OFF \
        -DFAISS_ENABLE_RAFT=OFF \
        -DFAISS_ENABLE_ROCM=OFF \
        -DFAISS_ENABLE_PYTHON=OFF \
        -DBUILD_TESTING=OFF \
        -DBUILD_SHARED_LIBS=ON \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="$cuda_archs" \
        -DCMAKE_CUDA_FLAGS="--threads 0" \
        -DCMAKE_INSTALL_PREFIX="$install_prefix" \
        -DCUDAToolkit_ROOT="$cuda_home" \
        -DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc"
    cmake --build "$build_dir" -j "$NJOB"
    cmake --install "$build_dir"
    command -v ccache >/dev/null 2>&1 && ccache --show-stats || true

    echo "==> Building Python wheel for $pkg"
    export CMAKE_PREFIX_PATH="${install_prefix}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
    # Pin variant dir name so the inner cmake doesn't try to re-detect CUDA.
    export FAISS_CUDA_PKG="$pkg"
    export CUDAToolkit_ROOT="$cuda_home"
    # Statically link C++ runtime in the SWIG extension too so the manylinux_2_28
    # tag holds end-to-end.
    export LDFLAGS="-static-libstdc++ -static-libgcc"
    # Per-(pkg,py) raw wheel staging dir so concurrent jobs (different py
    # versions on different nodes) don't clobber each other's wheel before
    # auditwheel sees it.
    local raw_dir="$REPO_DIR/wheelhouse-raw/${pkg}-${pytag}"
    rm -rf "$raw_dir"
    mkdir -p "$raw_dir"
    pushd "$REPO_DIR/packages/${pkg}" >/dev/null
    python -m build --wheel --outdir "$raw_dir"
    popd >/dev/null

    echo "==> auditwheel repair → manylinux_2_28"
    # auditwheel walks the wheel's .so DT_NEEDED list and needs libfaiss.so on
    # the linker search path (we just installed it to user-prefix).
    export LD_LIBRARY_PATH="${install_prefix}/lib64:${install_prefix}/lib:${LD_LIBRARY_PATH:-}"
    auditwheel repair \
        --plat manylinux_2_28_x86_64 \
        -w "$REPO_DIR/wheelhouse" \
        --exclude "$cudart_lib" \
        --exclude "$cublas_lib" \
        --exclude "$cublaslt_lib" \
        "$raw_dir"/*.whl

    deactivate
    echo "==> $pkg done"
}

for v in "${variants[@]}"; do
    build_one "$v"
done

echo
echo "==> All builds done. Wheels:"
ls -lh "$REPO_DIR/wheelhouse/"
