# SPDX-FileCopyrightText: 2023 - 2025 NeoN authors
#
# SPDX-License-Identifier: Unlicense

#!/usr/bin/env bash
set -euo pipefail

# Fail fast on a bad/expired credential instead of letting git block on a terminal
# prompt: a stale github.com entry turns an anonymous-OK public clone into a 401,
# which otherwise surfaces as three silent retries that read like a network fault.
export GIT_TERMINAL_PROMPT=0

# Dependency clones (Kokkos, libdwarf via cpptrace, ...) are public and need no
# credentials. A stale credential in the runner's git config makes GitHub answer
# 401 to them, so disable any configured helper for every git call in this job.
# GIT_CONFIG_* is applied last, overriding the system and global config.
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=credential.helper
export GIT_CONFIG_VALUE_0=

# Report where credential/insteadOf config comes from should the above not be
# enough (an insteadOf URL rewrite carries its own token). --name-only drops
# values, but a rewrite embeds its token in the key itself
# (url.https://<token>@github.com/.insteadOf), so strip any URL userinfo too.
echo "=== git credential configuration ==="
git config --list --show-origin --name-only \
    | grep -Ei 'credential|insteadof' \
    | sed -E 's#//[^/@[:space:]]*@#//***@#g' \
    || echo "none"

# Check required environment variables
GPU_VENDOR=${GPU_VENDOR:?Error: Must set GPU vendor (nvidia|amd|intel)}
NEON_BRANCH=${NEON_BRANCH:?Error: Must set NeoN branch}
PRESET="develop"

echo "=== GPU vendor=$GPU_VENDOR, NeoN branch=$NEON_BRANCH ==="
# -------------------------
# Step 0: GPU/Compiler/Tool Info
# -------------------------
# The runner sets its own PATH, so the PATH entries of the image are lost: add the
# GPU-aware MPICH of the Ginkgo images and the CUDA toolkit back (missing dirs are harmless).
export PATH="/opt/mpich/bin:/usr/local/cuda/bin:${PATH}"

# Launch everything with MPICH's own mpiexec, matching the libmpi that NeoN, NeoFOAM and
# OpenFOAM link, and start the ranks locally: inside the Slurm allocation hydra would
# otherwise bootstrap through srun, and every rank comes up as a singleton.
export HYDRA_BOOTSTRAP=fork
export MPIEXEC="$(command -v mpiexec.mpich || command -v mpiexec || true)"

echo "=== Tool versions ==="
cmake --version
echo "MPI launcher: ${MPIEXEC}"
[ -n "${MPIEXEC}" ] && { "${MPIEXEC}" --version | head -4 || true; }
g++ --version || clang++ --version

# python3 in the CUDA and SYCL images has no headers (Python.h), which the Python package below
# is compiled against, so uv provides a Python that ships them. Everything goes into the job directory
# on /scratch: $HOME on the runners is small and full.
python3 -m venv .venv-uv
.venv-uv/bin/pip install --no-cache-dir --quiet uv
UV_CACHE_DIR="$PWD/.uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/.uv-python" \
    .venv-uv/bin/uv venv --seed --managed-python --python 3.12 .venv-ci
source .venv-ci/bin/activate
# Benchmark generation (benchmarks/benchmarkSuite/createStudies.py) needs pandas
pip install --no-cache-dir --quiet pandas

# use host buffer since no gpu aware mpi is available
export NEON_FORCE_HOST_BUFFER=1

if [[ "$GPU_VENDOR" == "nvidia" ]]; then
    echo "=== NVIDIA GPU info ==="
    nvidia-smi --query-gpu=gpu_name,memory.total,driver_version --format=csv
    echo "=== NVIDIA compiler driver info ==="
    nvcc --version

elif [[ "$GPU_VENDOR" == "amd" ]]; then
    # Set up environment
    export CXX_COMPILER_PATH="$(which g++)"
    export CXX_SOURCE="${CXX_COMPILER_PATH%/*/*}"
    export CXX_LIBDIR="${CXX_SOURCE}/lib64"
    export LD_LIBRARY_PATH=${CXX_LIBDIR}:${LD_LIBRARY_PATH}

    echo "=== AMD GPU info ==="
    rocminfo | grep "Marketing Name.*AMD"
    echo "=== AMD compiler driver info ==="
    hipcc --version

elif [[ "$GPU_VENDOR" == "intel" ]]; then
    SYCL_PI_TRACE=1
    sycl-ls 2>/dev/null | grep '^\[level_zero:gpu\]'
    # Compiler info (non-fatal)
    icpx --version 2>/dev/null | head -1 || echo "icpx not found"
    # Intel PVC has two tiles and implicit scaling routes work across them;
    # sycl::queue::wait() only drains the root-device queue and misses
    # in-flight work on tile 1, causing GPU page faults on freed USM memory.
    # COMPOSITE hierarchy exposes each tile as a separate L0 device so Kokkos
    # selects a single tile — all work and synchronisation stay on one tile.
    export ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE
    # Single node: use shared memory, verbs fails MPI_Init on the low memlock limit
    export I_MPI_FABRICS=shm

else
    echo "Unsupported GPU vendor: $GPU_VENDOR"
    exit 1
fi

# -------------------------
# Step 1: Prepare NeoN
# -------------------------
NEON_URL=https://gitlab-ce.lrz.de/greole/neon.git

# A coordinated NeoN branch only lives as long as its PR: once that is merged the
# branch is deleted, but NEON_BRANCH still names it. Fall back to develop instead of
# failing the clone -- develop is what the submodule pin tracks anyway.
if ! git ls-remote --exit-code --heads "$NEON_URL" "$NEON_BRANCH" >/dev/null 2>&1; then
    echo "NeoN branch '$NEON_BRANCH' does not exist; falling back to develop"
    NEON_BRANCH=develop
fi

echo "=== Cloning NeoN (branch=$NEON_BRANCH) ==="
git clone --depth 1 --single-branch --branch "$NEON_BRANCH" \
    "$NEON_URL" ../NeoN

# -------------------------
# Step 2: Configure and build NeoFOAM
# -------------------------
echo "=== Configuring NeoFOAM against NeoN ==="

if [[ "$GPU_VENDOR" == "nvidia" ]]; then
    cmake --preset $PRESET \
        -DNEOFOAM_NEON_DIR=../NeoN \
        -DCMAKE_CUDA_ARCHITECTURES=89 \
        -DNeoN_WITH_THREADS=OFF \
        -DNEOFOAM_WITH_MPI=ON \
        -DMPIEXEC_EXECUTABLE="${MPIEXEC}" \
        -DNEOFOAM_BUILD_BENCHMARKS=ON \
        -DPython_EXECUTABLE="$(command -v python3)"
elif [[ "$GPU_VENDOR" == "amd" ]]; then
    cmake --preset $PRESET \
        -DNEOFOAM_NEON_DIR=../NeoN \
        -DCMAKE_PREFIX_PATH=/opt/rocm \
        -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
        -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
        -DCMAKE_CXX_FLAGS="--gcc-toolchain=${CXX_SOURCE}" \
        -DCMAKE_EXE_LINKER_FLAGS="-L${CXX_LIBDIR}" \
        -DCMAKE_HIP_ARCHITECTURES=gfx90a \
        -DKokkos_ARCH_AMD_GFX90A=ON \
        -DNeoN_WITH_THREADS=OFF \
        -DNEOFOAM_WITH_MPI=ON \
        -DMPIEXEC_EXECUTABLE="${MPIEXEC}" \
        -DNEOFOAM_BUILD_BENCHMARKS=ON \
        -DPython_EXECUTABLE="$(command -v python3)"
elif [[ "$GPU_VENDOR" == "intel" ]]; then
    cmake --preset $PRESET \
        -DNEOFOAM_NEON_DIR=../NeoN \
        -DCMAKE_CXX_COMPILER=icpx \
        -DCMAKE_CXX_FLAGS="-Wno-deprecated-declarations -Wno-sycl-2020-compat -ffp-model=precise" \
        -DKokkos_ENABLE_SYCL=ON \
        -DKokkos_ARCH_INTEL_PVC=ON \
        -DNeoN_WITH_THREADS=OFF \
        -DNEOFOAM_WITH_MPI=ON \
        -DMPIEXEC_EXECUTABLE="${MPIEXEC}" \
        -DCMAKE_BUILD_TYPE="release" \
        -DNEOFOAM_BUILD_BENCHMARKS=ON \
        -DPython_EXECUTABLE="$(command -v python3)"
fi

echo "=== Building NeoFOAM against NeoN ==="
cmake --build --preset $PRESET

# The C++ tests' cases are built by test/_cases/cpp.py with casebuild, which needs the neofoam
# package and pybFoam; only the pip build provides pybFoam. No test runs its kernels, so it is a
# CPU build: with a device enabled, NeoN needs the compiler and flags of the CMake build above.
# The images' Ginkgo is a device build and hands its flags (-fsycl) on, so NeoN builds its own.
echo "=== Installing the NeoFOAM Python package ==="
pip install --no-cache-dir ".[all]" \
    -Ccmake.define.NEOFOAM_NEON_DIR="$PWD/../NeoN" \
    -Ccmake.define.Kokkos_ENABLE_CUDA=OFF \
    -Ccmake.define.Kokkos_ENABLE_HIP=OFF \
    -Ccmake.define.Kokkos_ENABLE_SYCL=OFF \
    -Ccmake.define.CMAKE_DISABLE_FIND_PACKAGE_Ginkgo=ON

# -------------------------
# Step 3: Run Tests
# -------------------------
echo "=== Running NeoFOAM tests ==="
ctest --preset $PRESET -R neofoam --output-on-failure
