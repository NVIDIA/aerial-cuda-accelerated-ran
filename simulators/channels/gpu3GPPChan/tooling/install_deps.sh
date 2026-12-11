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
# gpu3gppchan — Dependency installer
#
# Installs only the non-CUDA dependencies needed to build the standalone library.
# CUDA Toolkit 13.3.x, 13.4.x or 13.5.x must be installed separately; this script only validates it.
# Without root privileges, checks dependencies without changing the host.
# Use --python to also install Python binding dependencies.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/detect_environment.sh"
ARCH=$(uname -m)   # x86_64 or aarch64
JOBS=$(nproc)
INSTALL_PYTHON=false
CHECK_ONLY=false
CHECK_FAILED=false
PYTHON_REQUEST="${PYTHON_BIN:-}"
ORIGINAL_CUDA_HOME="${CUDA_HOME:-}"
ORIGINAL_PATH="$PATH"
ORIGINAL_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
TEMP_PATHS=()

cleanup_temp_paths() {
    local temp_path

    for temp_path in "${TEMP_PATHS[@]}"; do
        [[ -n "$temp_path" ]] || continue
        if [[ -d "$temp_path" && ! -L "$temp_path" ]]; then
            rm -rf -- "$temp_path"
        else
            rm -f -- "$temp_path"
        fi
    done
}
trap cleanup_temp_paths EXIT

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log()  { echo -e "${GREEN}[gpu3gppchan]${NC} $*"; }
warn() { echo -e "${YELLOW}[gpu3gppchan WARN]${NC} $*"; }
err()  { echo -e "${RED}[gpu3gppchan ERROR]${NC} $*"; exit 1; }

usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --python    Also install Python binding dependencies (nanobind, NumPy, CuPy, …)"
    echo "  --check     Check dependencies without installing or changing the host"
    echo "  --help      Show this help message"
    exit 0
}

for arg in "$@"; do
    case "$arg" in
        --python)   INSTALL_PYTHON=true ;;
        --check)    CHECK_ONLY=true ;;
        --help|-h)  usage ;;
        *)          err "Unknown option: $arg (use --help)" ;;
    esac
done

# ==============================================================================
# 0. Pre-flight checks
# ==============================================================================
if [[ $EUID -ne 0 && "$CHECK_ONLY" == false ]]; then
    warn "Not running as root; switching to check-only mode."
    CHECK_ONLY=true
fi
log "Architecture: $ARCH"
log "Parallel jobs: $JOBS"
if [[ "$CHECK_ONLY" == true ]]; then
    [[ "$INSTALL_PYTHON" == true ]] && log "Mode: check C++ + Python dependencies" || \
        log "Mode: check C++ dependencies"
else
    [[ "$INSTALL_PYTHON" == true ]] && log "Mode: install C++ + Python dependencies" || \
        log "Mode: install C++ dependencies"
fi

mark_check_failure() {
    warn "$*"
    CHECK_FAILED=true
}

same_directory() {
    local first="$1"
    local second="$2"

    [[ -d "$first" && -d "$second" ]] || return 1
    [[ "$(cd "$first" && pwd -P)" == "$(cd "$second" && pwd -P)" ]]
}

path_list_contains_directory() {
    local path_list="$1"
    local required_directory="$2"
    local entry
    local -a entries=()

    IFS=: read -r -a entries <<< "$path_list"
    for entry in "${entries[@]}"; do
        [[ -n "$entry" ]] || continue
        if same_directory "$entry" "$required_directory"; then
            return 0
        fi
    done

    return 1
}

# ==============================================================================
# 1. APT system packages
# ==============================================================================
APT_PKGS=(
    build-essential
    curl
    wget
    git
    pkg-config
    ninja-build
    ccache
    cppcheck
    libhdf5-dev
    hdf5-tools
)

if [[ "$INSTALL_PYTHON" == true ]]; then
    APT_PKGS+=(
        python3-dev
        python3-pip
        python3-venv
    )
fi

if [[ "$CHECK_ONLY" == true ]]; then
    log "=== Checking system packages ==="
    MISSING_APT_PKGS=()
    for package in "${APT_PKGS[@]}"; do
        if ! dpkg-query -W -f='${Status}' "$package" 2>/dev/null | \
                grep -q '^install ok installed$'; then
            MISSING_APT_PKGS+=("$package")
        fi
    done
    if (( ${#MISSING_APT_PKGS[@]} > 0 )); then
        mark_check_failure "Missing system packages: ${MISSING_APT_PKGS[*]}"
    else
        log "All requested system packages are installed."
    fi
else
    log "=== Installing system packages via apt ==="
    apt-get update -y
    apt-get install -y --no-install-recommends "${APT_PKGS[@]}"
    log "System packages installed."
fi

# ==============================================================================
# 2. CMake >= 3.25
# ==============================================================================
CMAKE_REQUIRED="3.25"
CMAKE_INSTALL="3.26.6"

check_cmake() {
    if command -v cmake &>/dev/null; then
        local ver
        ver=$(cmake --version | head -1 | grep -oP '\d+\.\d+\.\d+')
        if [[ "$(printf '%s\n' "$CMAKE_REQUIRED" "$ver" | sort -V | head -1)" == "$CMAKE_REQUIRED" ]]; then
            log "CMake $ver is available (>= $CMAKE_REQUIRED)."
            return 0
        fi
    fi
    return 1
}

if ! check_cmake; then
    if [[ "$CHECK_ONLY" == true ]]; then
        mark_check_failure "CMake $CMAKE_REQUIRED or newer is not available."
    else
        log "=== Installing CMake $CMAKE_INSTALL ==="
        CMAKE_TAR=$(mktemp "${TMPDIR:-/tmp}/gpu3gppchan-cmake.XXXXXX.tar.gz")
        TEMP_PATHS+=("$CMAKE_TAR")
        wget -q "https://github.com/Kitware/CMake/releases/download/v${CMAKE_INSTALL}/cmake-${CMAKE_INSTALL}-linux-${ARCH}.tar.gz" \
            -O "$CMAKE_TAR"
        tar xzf "$CMAKE_TAR" -C /usr/local --strip-components=1
        log "CMake $(cmake --version | head -1) installed."
    fi
fi

# ==============================================================================
# 3. GCC 12
# ==============================================================================
GCC_REQUIRED=12

check_gcc() {
    if command -v gcc-${GCC_REQUIRED} &>/dev/null && \
            command -v g++-${GCC_REQUIRED} &>/dev/null; then
        log "gcc-${GCC_REQUIRED} and g++-${GCC_REQUIRED} are available."
        return 0
    fi
    return 1
}

if ! check_gcc; then
    if [[ "$CHECK_ONLY" == true ]]; then
        mark_check_failure "gcc-$GCC_REQUIRED and g++-$GCC_REQUIRED are not available."
    else
        log "=== Installing GCC $GCC_REQUIRED ==="
        apt-get install -y gcc-${GCC_REQUIRED} g++-${GCC_REQUIRED}
        update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-${GCC_REQUIRED} 100
        update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-${GCC_REQUIRED} 100
        log "GCC $(gcc --version | head -1) installed."
    fi
fi

# ==============================================================================
# 4. CUDA Toolkit 13.3 / 13.4 / 13.5
# ==============================================================================
CUDA_REQUIRED="13.3.x, 13.4.x or 13.5.x"
CUDA_ROOT=""

check_cuda() {
    local ver

    gpu3gppchan_prepare_cuda_environment
    if [[ -z "${GPU3GPPCHAN_CUDA_ROOT:-}" ]]; then
        return 1
    fi
    CUDA_ROOT="$GPU3GPPCHAN_CUDA_ROOT"
    ver=$(nvcc --version | grep -oP 'V\K[\d.]+')
    if [[ "$ver" == 13.3.* || "$ver" == 13.4.* || "$ver" == 13.5.* ]]; then
        log "CUDA $ver is available at $CUDA_ROOT."
        return 0
    fi
    warn "CUDA $ver found at $CUDA_ROOT, but CUDA ${CUDA_REQUIRED} is required."
    return 1
}

if ! check_cuda; then
    log "=== CUDA Toolkit $CUDA_REQUIRED not found ==="
    log "No compatible CUDA Toolkit installation containing bin/nvcc was found."
    log "Please download and install CUDA Toolkit $CUDA_REQUIRED from:"
    log "  https://developer.nvidia.com/cuda-downloads"
    log ""
    if [[ "$CHECK_ONLY" == true ]]; then
        mark_check_failure "CUDA is required to build gpu3gppchan."
    else
        err "CUDA ${CUDA_REQUIRED} is required to build gpu3gppchan."
    fi
fi

# ==============================================================================
# 5. NVIDIA mathdx / cuFFTDx 26.03
# ==============================================================================
MATHDX_PATH="/usr/local/nvidia/mathdx/26.03"

if [[ -d "$MATHDX_PATH" ]]; then
    log "mathdx/cuFFTDx 26.03 is available at $MATHDX_PATH."
elif [[ "$CHECK_ONLY" == true ]]; then
    mark_check_failure "mathdx/cuFFTDx 26.03 is not installed at $MATHDX_PATH."
else
    log "=== Installing NVIDIA mathdx / cuFFTDx 26.03 ==="
    MATHDX_TAR="nvidia-mathdx-26.03.0-cuda13.tar.gz"
    MATHDX_TMP_TAR=$(mktemp "${TMPDIR:-/tmp}/gpu3gppchan-mathdx.XXXXXX.tar.gz")
    TEMP_PATHS+=("$MATHDX_TMP_TAR")
    wget -q "https://developer.nvidia.com/downloads/compute/cuFFTDx/redist/cuFFTDx/cuda13/${MATHDX_TAR}" \
        -O "$MATHDX_TMP_TAR"
    mkdir -p /usr/local/nvidia
    tar xzf "$MATHDX_TMP_TAR" -C /usr/local --strip-components=1
    if [[ -d "$MATHDX_PATH" ]]; then
        log "mathdx installed at $MATHDX_PATH"
    else
        warn "mathdx extracted but $MATHDX_PATH not found — check tar layout."
    fi
fi

# ==============================================================================
# 6. yaml-cpp 0.8.0
# ==============================================================================
if pkg-config --exists yaml-cpp 2>/dev/null || [[ -f /usr/local/lib/libyaml-cpp.a ]]; then
    log "yaml-cpp is available."
elif [[ "$CHECK_ONLY" == true ]]; then
    mark_check_failure "yaml-cpp is not available through pkg-config or /usr/local/lib."
else
    log "=== Building yaml-cpp 0.8.0 from source ==="
    YAML_CPP_TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/gpu3gppchan-yaml-cpp.XXXXXX")
    TEMP_PATHS+=("$YAML_CPP_TMP_DIR")
    git clone --depth 1 -b 0.8.0 \
        https://github.com/jbeder/yaml-cpp.git "$YAML_CPP_TMP_DIR"
    mkdir -p "$YAML_CPP_TMP_DIR/build"
    (
        cd "$YAML_CPP_TMP_DIR/build"
        cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5
        ninja -j"$JOBS"
        ninja install
    )
    ldconfig
    log "yaml-cpp installed."
fi

# ==============================================================================
# 7. Python virtual environment + packages (only with --python)
# ==============================================================================
VENV_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/.venv"
REQUIREMENTS_FILE="${SCRIPT_DIR}/requirements.txt"
PYTHON_BIN=""

check_python_packages() {
    local package
    local package_name
    local -a missing_packages=()

    if [[ ! -x "$PYTHON_BIN" ]]; then
        mark_check_failure "Python interpreter is not executable: ${PYTHON_BIN:-not found}."
        return
    fi

    while IFS= read -r package; do
        [[ -z "$package" || "$package" == \#* ]] && continue
        package_name="${package%%[=><!~@\[]*}"
        if ! "$PYTHON_BIN" -m pip show "$package_name" &>/dev/null; then
            missing_packages+=("$package")
        fi
    done < "$REQUIREMENTS_FILE"

    if (( ${#missing_packages[@]} > 0 )); then
        mark_check_failure "Missing Python packages in $PYTHON_BIN: ${missing_packages[*]}"
    elif ! "$PYTHON_BIN" -m pip check; then
        mark_check_failure "Python packages in $PYTHON_BIN have incompatible dependencies."
    else
        log "All Python requirements are installed in $PYTHON_BIN."
    fi
}

if [[ "$INSTALL_PYTHON" == true ]]; then
    if [[ "$CHECK_ONLY" == true ]]; then
        log "=== Checking Python interpreter and packages ==="
        gpu3gppchan_detect_runtime || exit 1
        if ! gpu3gppchan_detect_python "$PYTHON_REQUEST"; then
            mark_check_failure "No usable Python interpreter was detected."
        else
            PYTHON_BIN="$GPU3GPPCHAN_PYTHON_BIN"
        fi
        check_python_packages
    else
        log "=== Setting up Python virtual environment ==="
        gpu3gppchan_detect_runtime || exit 1
        gpu3gppchan_detect_python "$PYTHON_REQUEST" || exit 1
        BASE_PYTHON="$GPU3GPPCHAN_PYTHON_BIN"
        if [[ ! -d "$VENV_DIR" ]]; then
            "$BASE_PYTHON" -m venv "$VENV_DIR"
        fi
        PYTHON_BIN="$VENV_DIR/bin/python"

        "$PYTHON_BIN" -m pip install --upgrade pip setuptools wheel

        log "=== Installing Python packages from tooling/requirements.txt ==="
        "$PYTHON_BIN" -m pip install -r "$REQUIREMENTS_FILE"

        log "Python packages installed in $VENV_DIR"
    fi
else
    log "Skipping Python dependencies (use --python to install)."
fi

# ==============================================================================
# 8. Summary
# ==============================================================================
echo ""
echo "============================================================"
if [[ "$CHECK_ONLY" == true ]]; then
    log "gpu3gppchan dependency check complete!"
else
    log "gpu3gppchan dependency installation complete!"
fi
echo "============================================================"
echo ""
echo "Dependency checklist:"
echo "  [Build Tools]"
echo "    CMake .......... $(cmake --version 2>/dev/null | head -1 || echo 'NOT FOUND')"
echo "    GCC ............ $(gcc --version 2>/dev/null | head -1 || echo 'NOT FOUND')"
echo "    Ninja .......... $(ninja --version 2>/dev/null || echo 'NOT FOUND')"
echo ""
echo "  [CUDA / GPU]"
echo "    nvcc ........... $(nvcc --version 2>/dev/null | grep release || echo 'NOT FOUND')"
echo "    cuRAND ......... (bundled with CUDA toolkit)"
echo "    mathdx/cuFFTDx . $(test -d $MATHDX_PATH && echo 'OK at '$MATHDX_PATH || echo 'NOT FOUND')"
echo ""
echo "  [C++ Libraries]"
echo "    HDF5 ........... $(pkg-config --modversion hdf5 2>/dev/null || dpkg -s libhdf5-dev 2>/dev/null | grep Version || echo 'check with dpkg')"
echo "    yaml-cpp ....... $(pkg-config --modversion yaml-cpp 2>/dev/null || echo 'installed')"
echo "    cppcheck ....... $(cppcheck --version 2>/dev/null | head -1 || echo 'NOT FOUND')"
echo ""
if [[ "$INSTALL_PYTHON" == true ]]; then
echo "  [Python ($PYTHON_BIN)]"
echo "    numpy .......... $($PYTHON_BIN -c 'import numpy; print(numpy.__version__)' 2>/dev/null || echo 'NOT FOUND')"
echo "    cupy ........... $($PYTHON_BIN -c 'import cupy; print(cupy.__version__)' 2>/dev/null || echo 'NOT FOUND')"
echo "    cuda-bindings .. $($PYTHON_BIN -c 'from importlib.metadata import version; print(version("cuda-bindings"))' 2>/dev/null || echo 'NOT FOUND')"
echo "    h5py ........... $($PYTHON_BIN -c 'import h5py; print(h5py.__version__)' 2>/dev/null || echo 'NOT FOUND')"
echo "    nanobind ....... $($PYTHON_BIN -c 'import nanobind; print(nanobind.__version__)' 2>/dev/null || echo 'NOT FOUND')"
else
echo "  [Python]  skipped (use --python to install)"
fi
echo ""
echo "  [CUDA Environment]"
if [[ -n "$CUDA_ROOT" ]]; then
    CUDA_ENV_CHANGES=()
    if ! same_directory "$ORIGINAL_CUDA_HOME" "$CUDA_ROOT"; then
        CUDA_ENV_CHANGES+=("    export CUDA_HOME=$CUDA_ROOT")
    fi
    if ! path_list_contains_directory "$ORIGINAL_PATH" "$CUDA_ROOT/bin"; then
        CUDA_ENV_CHANGES+=("    export PATH=\$CUDA_HOME/bin:\$PATH")
    fi
    if ! path_list_contains_directory "$ORIGINAL_LD_LIBRARY_PATH" "$CUDA_ROOT/lib64" || \
            ! path_list_contains_directory "$ORIGINAL_LD_LIBRARY_PATH" /usr/local/lib; then
        CUDA_ENV_CHANGES+=("    export LD_LIBRARY_PATH=\$CUDA_HOME/lib64:/usr/local/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}")
    fi

    if (( ${#CUDA_ENV_CHANGES[@]} > 0 )); then
        echo "    Set the following missing or mismatched variables in your build shell:"
        printf '%s\n' "${CUDA_ENV_CHANGES[@]}"
        echo ""
        echo "    This script cannot modify its parent shell."
    else
        echo "    CUDA_HOME, PATH, and LD_LIBRARY_PATH are already configured."
    fi
else
    echo "    CUDA was not detected; install it from https://developer.nvidia.com/cuda-downloads"
fi
echo ""
if [[ "$INSTALL_PYTHON" == true && "$CHECK_ONLY" == false ]]; then
echo "To activate the Python venv:  source $VENV_DIR/bin/activate"
fi
echo "============================================================"

if [[ "$CHECK_ONLY" == true ]]; then
    if [[ "$CHECK_FAILED" == true ]]; then
        warn "Dependency check failed; install the missing dependencies listed above."
        exit 1
    fi
    log "All requested dependencies are available."
fi
