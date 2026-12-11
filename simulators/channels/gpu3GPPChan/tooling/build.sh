#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ==============================================================================
# gpu3gppchan — Standalone build script
#
# The repo has CMakeLists.txt at the root, so no file swapping is needed.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/detect_environment.sh"

# Defaults
BUILD_DIR="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-${REPO_ROOT}/build.$(uname -m)}"
BUILD_TYPE="Release"
CUDA_ARCHS="80;86;89;90;100;120;121"
JOBS=$(nproc)
BUILD_PYTHON=OFF
BUILD_MATLAB=OFF
BUILD_TESTS=OFF
TR38901_REL18_PARAMS=OFF
PYTHON_REQUEST="${PYTHON_BIN:-}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

log()  { echo -e "${GREEN}[gpu3gppchan]${NC} $*"; }
warn() { echo -e "${YELLOW}[gpu3gppchan WARN]${NC} $*"; }
err()  { echo -e "${RED}[gpu3gppchan ERROR]${NC} $*"; exit 1; }

absolute_path() {
    local path="$1"
    local parent

    [[ -n "$path" ]] || err "path must not be empty"
    parent="$(dirname "$path")"
    parent="$(cd "$parent" && pwd -P)" || err "cannot resolve parent directory for: $path"
    printf '%s/%s\n' "$parent" "$(basename "$path")"
}

require_safe_clean_directory() {
    local path="$1"

    case "$path" in
        /|"$REPO_ROOT"|"$SCRIPT_DIR")
            err "refusing to clean unsafe directory: $path"
            ;;
    esac

    if [[ ! -d "$path" || ! -d "$path/CMakeFiles" || ! -f "$path/CMakeCache.txt" ]] || \
            ! grep -qx 'CMAKE_PROJECT_NAME:STATIC=gpu3gppchan' "$path/CMakeCache.txt"; then
        err "refusing to clean non-gpu3gppchan build directory: $path"
    fi
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Build the gpu3gppchan library, examples, and optional language bindings.

Options:
  --clean            Remove build directory before building
  --cuda-archs ARCHS CUDA architectures (default: "80;86;89;90;100;120;121")
  --jobs N           Parallel build jobs (default: $(nproc))
  --python           Enable the standalone nanobind Python module
  --matlab           Enable optional MATLAB/Octave MEX examples
  --tests            Enable native channel-model regression tests
  --rel18            Use TR 38.901 Rel-18 parameter values (pre-Rel-19 calibration)
  --release          Release build (default)
  --debug            Debug build
  -h, --help         Show this help message
EOF
    exit 0
}

require_option_value() {
    if [[ $# -lt 2 ]] || [[ $2 == -* ]]; then
        err "$1 requires a value"
    fi
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean)       CLEAN=1; shift ;;
        --cuda-archs)  require_option_value "$@"; CUDA_ARCHS="$2"; shift 2 ;;
        --jobs)        require_option_value "$@"; JOBS="$2"; shift 2 ;;
        --python)      BUILD_PYTHON=ON; shift ;;
        --matlab)      BUILD_MATLAB=ON; shift ;;
        --tests)       BUILD_TESTS=ON; shift ;;
        --rel18)       TR38901_REL18_PARAMS=ON; shift ;;
        --release)     BUILD_TYPE=Release; shift ;;
        --debug)       BUILD_TYPE=Debug; shift ;;
        -h|--help)     usage ;;
        *)             err "Unknown option: $1 (use -h for help)" ;;
    esac
done

mkdir -p -- "$(dirname "$BUILD_DIR")"
BUILD_DIR="$(absolute_path "$BUILD_DIR")"

# ==============================================================================
# Clean
# ==============================================================================
if [[ "${CLEAN:-0}" == "1" ]]; then
    require_safe_clean_directory "$BUILD_DIR"
    log "Cleaning build directory: ${BUILD_DIR}"
    rm -rf -- "${BUILD_DIR}"
fi

# ==============================================================================
# Configure
# ==============================================================================
gpu3gppchan_prepare_cuda_environment
log "Configuring (${BUILD_TYPE}, archs=${CUDA_ARCHS}, jobs=${JOBS})"
[[ "$BUILD_PYTHON" == "ON" ]] && log "  Python bindings: ON"
[[ "$BUILD_MATLAB" == "ON" ]] && log "  MATLAB/Octave MEX examples: ON"

# Auto-detect build generator: prefer Ninja, fall back to Make
if command -v ninja &>/dev/null; then
    GENERATOR="Ninja"
else
    GENERATOR="Unix Makefiles"
    log "Ninja not found, using Make"
fi

CMAKE_ARGS=(
    -S "${REPO_ROOT}"
    -B "${BUILD_DIR}"
    -G "${GENERATOR}"
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}"
    -DACAR_GPU3GPPCHAN_BUILD_EXAMPLES=ON
)

[[ "$BUILD_TESTS" == "ON" ]] && CMAKE_ARGS+=(-DACAR_GPU3GPPCHAN_BUILD_TESTS=ON)

if [[ "$BUILD_PYTHON" == "ON" ]]; then
    gpu3gppchan_detect_runtime || exit 1
    gpu3gppchan_detect_python "$PYTHON_REQUEST" || exit 1
    PYTHON_EXE="$GPU3GPPCHAN_PYTHON_BIN"
    log "  Python: $PYTHON_EXE ($GPU3GPPCHAN_RUNTIME_KIND)"
    CMAKE_ARGS+=(
        -DACAR_GPU3GPPCHAN_BUILD_NANOBIND=ON
        "-DPython3_EXECUTABLE=${PYTHON_EXE}"
        "-DPython_EXECUTABLE=${PYTHON_EXE}"
    )
    # The Python bindings use nanobind, which ships its CMake config inside the
    # installed pip package — point CMake at it.
    NANOBIND_DIR=$("$PYTHON_EXE" -c "import nanobind; print(nanobind.cmake_dir())" 2>/dev/null || true)
    if [[ -n "$NANOBIND_DIR" ]]; then
        CMAKE_ARGS+=("-Dnanobind_DIR=${NANOBIND_DIR}")
    else
        warn "nanobind not found in $PYTHON_EXE; Python configure may fail"
        gpu3gppchan_print_venv_hint "$PYTHON_EXE"
    fi
fi
CMAKE_ARGS+=("-DACAR_GPU3GPPCHAN_BUILD_MATLAB=${BUILD_MATLAB}")
[[ "$TR38901_REL18_PARAMS" == "ON" ]] && CMAKE_ARGS+=(-DTR38901_REL18_PARAMS=ON)
if MATHDX_DIR=$(gpu3gppchan_find_mathdx_dir); then
    CMAKE_ARGS+=("-Dmathdx_DIR=${MATHDX_DIR}")
else
    warn "mathdx CMake package not found; set GPU3GPPCHAN_MATHDX_ROOT or mathdx_DIR"
fi

cmake "${CMAKE_ARGS[@]}"

# ==============================================================================
# Build
# ==============================================================================
log "Building with ${JOBS} parallel jobs …"
cmake --build "${BUILD_DIR}" -j "${JOBS}"

# ==============================================================================
# Summary
# ==============================================================================
echo ""
echo -e "${CYAN}============================================================${NC}"
log "Build complete!"
echo -e "${CYAN}============================================================${NC}"
echo ""

LIB_PATH="${BUILD_DIR}/src"
EXAMPLES_PATH="${BUILD_DIR}/examples"

echo "  Library:"
find "${LIB_PATH}" -name '*.so' -o -name '*.a' 2>/dev/null | while read -r f; do
    echo "    ${f}"
done

echo ""
echo "  Examples:"
find "${EXAMPLES_PATH}" -mindepth 2 -executable -type f -name '*_ex' 2>/dev/null | while read -r f; do
    echo "    ${f}"
done

if [[ "$BUILD_PYTHON" == "ON" ]]; then
    echo ""
    echo "  Python package:"
    find "${BUILD_DIR}/python" -name '*.so' 2>/dev/null | while read -r f; do
        echo "    ${f}"
    done
fi

echo ""
echo "  Usage:"
echo "    # Run an example"
echo "    ${EXAMPLES_PATH}/sls_chan/sls_chan_ex -h"
echo ""
if [[ "$BUILD_PYTHON" == "ON" ]]; then
    echo "    # Python"
    echo "    pip install -e ${REPO_ROOT}/python"
    echo "    python -c 'import gpu3gppchan; print(gpu3gppchan.__version__)'"
    echo ""
fi
echo -e "${CYAN}============================================================${NC}"
