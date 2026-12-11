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

# Run the MATLAB channel demos, or launch MATLAB interactively, with Ubuntu's
# libcurl loaded before MATLAB's bundled libcurl. The system HDF5 library used
# by gpu3gppchan requires CURL_OPENSSL_4, which MATLAB's private libcurl.so.4
# does not provide.

set -euo pipefail

MATLAB_BIN="${MATLAB_BIN:-matlab}"
SYSTEM_CURL="${GPU3GPPCHAN_SYSTEM_CURL:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPONENT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-${COMPONENT_ROOT}/build.$(uname -m)}"

if [[ -z "$SYSTEM_CURL" ]]; then
    if command -v gcc >/dev/null 2>&1; then
        MULTIARCH="$(gcc -print-multiarch)"
    elif command -v dpkg-architecture >/dev/null 2>&1; then
        MULTIARCH="$(dpkg-architecture -qDEB_HOST_MULTIARCH)"
    else
        echo "ERROR: cannot determine the system multiarch library directory." >&2
        echo "Install gcc or dpkg-dev, or set GPU3GPPCHAN_SYSTEM_CURL." >&2
        exit 1
    fi
    SYSTEM_CURL="/usr/lib/${MULTIARCH}/libcurl.so.4"
fi

if [[ ! -r "$SYSTEM_CURL" ]]; then
    echo "ERROR: system libcurl was not found at: $SYSTEM_CURL" >&2
    echo "Set GPU3GPPCHAN_SYSTEM_CURL to the system libcurl.so.4 path." >&2
    exit 1
fi

if ! command -v "$MATLAB_BIN" >/dev/null 2>&1; then
    echo "ERROR: MATLAB executable was not found: $MATLAB_BIN" >&2
    echo "Set MATLAB_BIN to the MATLAB executable path." >&2
    exit 1
fi

export LD_PRELOAD="${SYSTEM_CURL}${LD_PRELOAD:+:$LD_PRELOAD}"

if [[ "${1:-}" == "--interactive" ]]; then
    shift
    exec "$MATLAB_BIN" "$@"
fi

# Forward explicit MATLAB arguments unchanged. With no arguments, run the
# complete headless smoke suite from the component root.
if (( $# > 0 )); then
    exec "$MATLAB_BIN" "$@"
fi

if [[ ! -d "$BUILD_DIR/matlab" ]]; then
    echo "ERROR: MATLAB MEX directory was not found: $BUILD_DIR/matlab" >&2
    echo "Build it first with: bash tooling/build.sh --matlab" >&2
    exit 1
fi

# Locate the installed CUDA Toolkit (13.3.x, 13.4.x or 13.5.x) the same way the other
# standalone scripts do; it exports CUDA_HOME when a toolkit is found.
source "$COMPONENT_ROOT/tooling/detect_environment.sh"
gpu3gppchan_prepare_cuda_environment

export LD_LIBRARY_PATH="${BUILD_DIR}/src${CUDA_HOME:+:${CUDA_HOME}/lib64}:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd "$COMPONENT_ROOT"
exec "$MATLAB_BIN" -batch "\
set(groot, 'defaultFigureVisible', 'off'); \
addpath('${BUILD_DIR}/matlab'); \
run('matlab/examples/demo_tdl.m'); \
close all force; \
run('matlab/examples/demo_cdl.m'); \
close all force; \
addpath('matlab/examples'); \
demo_sls(); \
close all force; \
fprintf('ALL_MATLAB_CHANNEL_DEMOS_PASSED\\n');"
