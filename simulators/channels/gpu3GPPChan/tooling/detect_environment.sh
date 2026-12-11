#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Shared host/Aerial-container environment detection for gpu3gppchan scripts.
# Explicit GPU3GPPCHAN_RUNTIME overrides detection; otherwise container marker
# files, container environment variables, and /proc/1 cgroups select container
# mode. All other environments use host mode. This file may be sourced or run.

GPU3GPPCHAN_ENV_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU3GPPCHAN_COMPONENT_ROOT="${GPU3GPPCHAN_COMPONENT_ROOT:-$(cd "$GPU3GPPCHAN_ENV_SCRIPT_DIR/.." && pwd)}"
GPU3GPPCHAN_SDK_ROOT="${GPU3GPPCHAN_SDK_ROOT:-$(cd "$GPU3GPPCHAN_COMPONENT_ROOT/../../.." && pwd)}"

gpu3gppchan_is_container() {
    if [[ -f /.dockerenv || -f /run/.containerenv ]]; then
        return 0
    fi
    if [[ -n "${container:-}" || -n "${APPTAINER_CONTAINER:-}" || \
          -n "${SINGULARITY_CONTAINER:-}" || -n "${ENROOT_ROOTFS:-}" || \
          -n "${ENROOT_RUNTIME_PATH:-}" ]]; then
        return 0
    fi
    if [[ -r /proc/1/cgroup ]] && \
            grep -Eq '(docker|containerd|kubepods|podman|lxc)' /proc/1/cgroup; then
        return 0
    fi
    return 1
}

gpu3gppchan_detect_runtime() {
    local requested="${GPU3GPPCHAN_RUNTIME:-auto}"

    case "$requested" in
        auto)
            if gpu3gppchan_is_container; then
                GPU3GPPCHAN_RUNTIME_KIND=container
            else
                GPU3GPPCHAN_RUNTIME_KIND=host
            fi
            ;;
        container|host) GPU3GPPCHAN_RUNTIME_KIND="$requested" ;;
        *)
            echo "ERROR: GPU3GPPCHAN_RUNTIME must be auto, container, or host (got '$requested')" >&2
            return 1
            ;;
    esac
}

gpu3gppchan_resolve_executable() {
    local candidate="$1"

    if [[ "$candidate" == */* ]]; then
        [[ -x "$candidate" ]] || return 1
        (cd "$(dirname "$candidate")" && printf '%s/%s\n' "$PWD" "$(basename "$candidate")")
        return 0
    fi
    command -v "$candidate" 2>/dev/null
}

gpu3gppchan_is_python3() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.version_info.major == 3 else 1)' \
        >/dev/null 2>&1
}

gpu3gppchan_find_cuda_root() {
    local candidate
    local nvcc_path
    local -a candidates=()
    local -a versioned_candidates=()

    if [[ -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/nvcc" ]]; then
        (cd "$CUDA_HOME" && pwd -P)
        return 0
    fi

    if nvcc_path=$(command -v nvcc 2>/dev/null); then
        nvcc_path=$(readlink -f "$nvcc_path")
        dirname "$(dirname "$nvcc_path")"
        return 0
    fi

    [[ -d /usr/local/cuda ]] && candidates+=(/usr/local/cuda)
    shopt -s nullglob
    versioned_candidates=(/usr/local/cuda-*)
    shopt -u nullglob
    if (( ${#versioned_candidates[@]} > 0 )); then
        while IFS= read -r candidate; do
            candidates+=("$candidate")
        done < <(printf '%s\n' "${versioned_candidates[@]}" | sort -Vr)
    fi

    for candidate in "${candidates[@]}"; do
        if [[ -x "$candidate/bin/nvcc" ]]; then
            (cd "$candidate" && pwd -P)
            return 0
        fi
    done
    return 1
}

gpu3gppchan_prepend_path_directory() {
    local variable_name="$1"
    local directory="$2"
    local current_value="${!variable_name:-}"

    case ":$current_value:" in
        *":$directory:"*) return 0 ;;
    esac
    if [[ -n "$current_value" ]]; then
        printf -v "$variable_name" '%s:%s' "$directory" "$current_value"
    else
        printf -v "$variable_name" '%s' "$directory"
    fi
    export "$variable_name"
}

gpu3gppchan_prepare_cuda_environment() {
    local cuda_root

    if ! cuda_root=$(gpu3gppchan_find_cuda_root); then
        GPU3GPPCHAN_CUDA_ROOT=""
        return 0
    fi

    GPU3GPPCHAN_CUDA_ROOT="$cuda_root"
    export CUDA_HOME="$cuda_root"
    gpu3gppchan_prepend_path_directory PATH "$cuda_root/bin"
    if [[ -d "$cuda_root/lib64" ]]; then
        gpu3gppchan_prepend_path_directory LD_LIBRARY_PATH "$cuda_root/lib64"
    fi
}

gpu3gppchan_find_mathdx_dir() {
    local root
    local config_dir
    local -a roots=()

    [[ -n "${GPU3GPPCHAN_MATHDX_ROOT:-}" ]] && roots+=("$GPU3GPPCHAN_MATHDX_ROOT")
    [[ -n "${MATHDX_ROOT:-}" ]] && roots+=("$MATHDX_ROOT")
    if [[ -d /usr/local/nvidia/mathdx ]]; then
        while IFS= read -r root; do
            roots+=("$root")
        done < <(find /usr/local/nvidia/mathdx -mindepth 1 -maxdepth 1 -type d | sort -Vr)
    fi

    for root in "${roots[@]}"; do
        config_dir="$root/lib/cmake/mathdx"
        if [[ -f "$config_dir/mathdx-config.cmake" || -f "$config_dir/mathdxConfig.cmake" ]]; then
            printf '%s\n' "$config_dir"
            return 0
        fi
    done
    return 1
}

gpu3gppchan_detect_python() {
    local explicit_python="${1:-${PYTHON_BIN:-}}"
    local candidate
    local resolved

    [[ -n "${GPU3GPPCHAN_RUNTIME_KIND:-}" ]] || gpu3gppchan_detect_runtime || return 1

    if [[ -n "$explicit_python" ]]; then
        if ! resolved=$(gpu3gppchan_resolve_executable "$explicit_python") || \
                ! gpu3gppchan_is_python3 "$resolved"; then
            echo "ERROR: requested Python interpreter is not executable Python 3: $explicit_python" >&2
            return 1
        fi
        GPU3GPPCHAN_PYTHON_BIN="$resolved"
        return 0
    fi

    if [[ "$GPU3GPPCHAN_RUNTIME_KIND" == container ]]; then
        candidate="${GPU3GPPCHAN_CONTAINER_PYTHON:-/usr/bin/python3}"
        if resolved=$(gpu3gppchan_resolve_executable "$candidate") && \
                gpu3gppchan_is_python3 "$resolved"; then
            GPU3GPPCHAN_PYTHON_BIN="$resolved"
            return 0
        fi
        echo "ERROR: Aerial container Python is not executable Python 3: $candidate" >&2
        echo "Set PYTHON_BIN to override it." >&2
        return 1
    fi

    for candidate in python python3; do
        if resolved=$(gpu3gppchan_resolve_executable "$candidate") && \
                gpu3gppchan_is_python3 "$resolved"; then
            GPU3GPPCHAN_PYTHON_BIN="$resolved"
            return 0
        fi
    done

    echo "ERROR: no host Python interpreter found (tried python and python3)." >&2
    echo "Set PYTHON_BIN to an executable interpreter." >&2
    return 1
}

gpu3gppchan_detect_build() {
    local explicit_build="${1:-${GPU3GPPCHAN_BUILD_DIR:-}}"

    [[ -n "${GPU3GPPCHAN_RUNTIME_KIND:-}" ]] || gpu3gppchan_detect_runtime || return 1

    if [[ -n "$explicit_build" ]]; then
        if [[ "$explicit_build" != /* ]]; then
            explicit_build="$PWD/$explicit_build"
        fi
        GPU3GPPCHAN_BUILD_ROOT="$explicit_build"
    elif [[ "$GPU3GPPCHAN_RUNTIME_KIND" == container ]]; then
        GPU3GPPCHAN_BUILD_ROOT="${GPU3GPPCHAN_COMPONENT_BUILD_DIR:-${GPU3GPPCHAN_SDK_BUILD_DIR:-$GPU3GPPCHAN_SDK_ROOT/build.$(uname -m)}/simulators/channels/gpu3GPPChan}"
    else
        GPU3GPPCHAN_BUILD_ROOT="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-$GPU3GPPCHAN_COMPONENT_ROOT/build.$(uname -m)}"
    fi

    if [[ -d "$GPU3GPPCHAN_BUILD_ROOT" ]]; then
        GPU3GPPCHAN_BUILD_ROOT="$(cd "$GPU3GPPCHAN_BUILD_ROOT" && pwd)"
    fi

    GPU3GPPCHAN_BUILD_LAYOUT=component
    GPU3GPPCHAN_EXAMPLES_DIR="$GPU3GPPCHAN_BUILD_ROOT/examples"
    GPU3GPPCHAN_SLS_CHAN_EX="$GPU3GPPCHAN_EXAMPLES_DIR/sls_chan/sls_chan_ex"
}

# Return the CMake build root for a gpu3gppchan component build directory.
# SDK builds keep CMakeCache.txt two levels above the component; standalone
# builds keep it in the component build directory itself.
gpu3gppchan_cmake_build_root() {  # <component_build_dir>
    local component_build_dir="$1"

    if [[ -f "$component_build_dir/CMakeCache.txt" ]]; then
        printf '%s\n' "$component_build_dir"
    elif [[ "$GPU3GPPCHAN_RUNTIME_KIND" == container ]]; then
        dirname "$(dirname "$(dirname "$component_build_dir")")"
    else
        printf '%s\n' "$component_build_dir"
    fi
}

gpu3gppchan_detect_environment() {
    gpu3gppchan_detect_runtime || return 1
    gpu3gppchan_prepare_cuda_environment || return 1
    gpu3gppchan_detect_python "${1:-}" || return 1
    gpu3gppchan_detect_build "${2:-}" || return 1
}

gpu3gppchan_print_environment() {
    printf 'runtime=%s\n' "$GPU3GPPCHAN_RUNTIME_KIND"
    printf 'python=%s\n' "$GPU3GPPCHAN_PYTHON_BIN"
    printf 'build_layout=%s\n' "$GPU3GPPCHAN_BUILD_LAYOUT"
    printf 'build_root=%s\n' "$GPU3GPPCHAN_BUILD_ROOT"
    printf 'examples_dir=%s\n' "$GPU3GPPCHAN_EXAMPLES_DIR"
    printf 'cuda_root=%s\n' "${GPU3GPPCHAN_CUDA_ROOT:-not-found}"
}

gpu3gppchan_print_venv_hint() {
    local python_command="${1:-python3}"

    echo "If you want an isolated host environment, run:" >&2
    echo "  $python_command -m venv $GPU3GPPCHAN_COMPONENT_ROOT/.venv" >&2
    echo "  source $GPU3GPPCHAN_COMPONENT_ROOT/.venv/bin/activate" >&2
    echo "  python -m pip install -r $GPU3GPPCHAN_COMPONENT_ROOT/tooling/requirements.txt" >&2
}

gpu3gppchan_require_python_imports() {
    local python_bin="$1"
    local imports="$2"

    if "$python_bin" -c "import $imports" >/dev/null 2>&1; then
        return 0
    fi
    echo "ERROR: required modules ($imports) are missing from $python_bin" >&2
    echo "Install them with: $python_bin -m pip install -r $GPU3GPPCHAN_COMPONENT_ROOT/tooling/requirements.txt" >&2
    gpu3gppchan_print_venv_hint "$python_bin"
    return 1
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    if [[ $# -gt 0 ]]; then
        echo "Usage: $0" >&2
        echo "Configure with PYTHON_BIN, GPU3GPPCHAN_RUNTIME, and GPU3GPPCHAN_BUILD_DIR." >&2
        exit 1
    fi
    gpu3gppchan_detect_environment
    gpu3gppchan_print_environment
fi
