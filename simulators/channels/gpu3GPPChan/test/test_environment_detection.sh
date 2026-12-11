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

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPONENT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DETECTOR="$COMPONENT_ROOT/tooling/detect_environment.sh"
TEST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/gpu3gppchan-env-test.XXXXXX")"
trap 'rm -rf -- "$TEST_TMP"' EXIT

assert_contains() {
    local output="$1"
    local expected="$2"
    if [[ "$output" != *"$expected"* ]]; then
        echo "ERROR: expected output to contain: $expected" >&2
        echo "--- output ---" >&2
        echo "$output" >&2
        exit 1
    fi
}

mkdir -p \
    "$TEST_TMP/cuda/bin" \
    "$TEST_TMP/cuda/lib64" \
    "$TEST_TMP/host-bin" \
    "$TEST_TMP/host-fallback-bin" \
    "$TEST_TMP/standalone-build/examples" \
    "$TEST_TMP/sdk-build/simulators/channels/gpu3GPPChan/examples"
ln -s "$(command -v python3)" "$TEST_TMP/host-bin/python"
ln -s "$(command -v python3)" "$TEST_TMP/host-fallback-bin/python3"
ln -s /usr/bin/false "$TEST_TMP/host-fallback-bin/python"
ln -s "$(command -v python3)" "$TEST_TMP/container-python"
ln -s "$(command -v python3)" "$TEST_TMP/explicit-python"
ln -s "$(command -v bash)" "$TEST_TMP/cuda/bin/nvcc"
ln -s "$(command -v bash)" "$TEST_TMP/cuda/bin/compute-sanitizer"

host_output=$(env \
    GPU3GPPCHAN_RUNTIME=host \
    GPU3GPPCHAN_STANDALONE_BUILD_DIR="$TEST_TMP/standalone-build" \
    PYTHON_BIN= \
    PATH="$TEST_TMP/host-bin:/usr/bin:/bin" \
    bash "$DETECTOR")
assert_contains "$host_output" "runtime=host"
assert_contains "$host_output" "python=$TEST_TMP/host-bin/python"
assert_contains "$host_output" "build_layout=component"
assert_contains "$host_output" "build_root=$TEST_TMP/standalone-build"
assert_contains "$host_output" "examples_dir=$TEST_TMP/standalone-build/examples"

host_fallback_output=$(env \
    GPU3GPPCHAN_RUNTIME=host \
    GPU3GPPCHAN_STANDALONE_BUILD_DIR="$TEST_TMP/standalone-build" \
    PYTHON_BIN= \
    PATH="$TEST_TMP/host-fallback-bin:/usr/bin:/bin" \
    bash "$DETECTOR")
assert_contains "$host_fallback_output" \
    "python=$TEST_TMP/host-fallback-bin/python3"

if invalid_explicit_output=$(env \
        GPU3GPPCHAN_RUNTIME=host \
        PYTHON_BIN="$TEST_TMP/host-fallback-bin/python" \
        PATH=/usr/bin:/bin \
        bash "$DETECTOR" 2>&1); then
    echo "ERROR: explicit non-Python-3 executable was accepted" >&2
    exit 1
fi
assert_contains "$invalid_explicit_output" \
    "requested Python interpreter is not executable Python 3"

if invalid_container_output=$(env \
        GPU3GPPCHAN_RUNTIME=container \
        GPU3GPPCHAN_CONTAINER_PYTHON="$TEST_TMP/host-fallback-bin/python" \
        PYTHON_BIN= \
        PATH=/usr/bin:/bin \
        bash "$DETECTOR" 2>&1); then
    echo "ERROR: container non-Python-3 executable was accepted" >&2
    exit 1
fi
assert_contains "$invalid_container_output" \
    "Aerial container Python is not executable Python 3"

cuda_output=$(env \
    CUDA_HOME="$TEST_TMP/cuda" \
    GPU3GPPCHAN_RUNTIME=host \
    GPU3GPPCHAN_STANDALONE_BUILD_DIR="$TEST_TMP/standalone-build" \
    PYTHON_BIN= \
    PATH="$TEST_TMP/host-bin:/usr/bin:/bin" \
    bash -c '
        source "$1"
        gpu3gppchan_detect_environment
        gpu3gppchan_print_environment
        printf "sanitizer=%s\n" "$(command -v compute-sanitizer)"
    ' _ "$DETECTOR")
assert_contains "$cuda_output" "cuda_root=$TEST_TMP/cuda"
assert_contains "$cuda_output" "sanitizer=$TEST_TMP/cuda/bin/compute-sanitizer"

auto_host_output=$(env \
    GPU3GPPCHAN_RUNTIME=auto \
    GPU3GPPCHAN_CONTAINER_PYTHON="$TEST_TMP/container-python" \
    GPU3GPPCHAN_STANDALONE_BUILD_DIR="$TEST_TMP/standalone-build" \
    PYTHON_BIN= \
    PATH="$TEST_TMP/host-bin:/usr/bin:/bin" \
    bash -c '
        source "$1"
        gpu3gppchan_is_container() { return 1; }
        gpu3gppchan_detect_environment
        gpu3gppchan_print_environment
    ' _ "$DETECTOR")
assert_contains "$auto_host_output" "runtime=host"
assert_contains "$auto_host_output" "python=$TEST_TMP/host-bin/python"

container_output=$(env \
    GPU3GPPCHAN_RUNTIME=container \
    GPU3GPPCHAN_CONTAINER_PYTHON="$TEST_TMP/container-python" \
    GPU3GPPCHAN_SDK_BUILD_DIR="$TEST_TMP/sdk-build" \
    PYTHON_BIN= \
    PATH=/usr/bin:/bin \
    bash "$DETECTOR")
assert_contains "$container_output" "runtime=container"
assert_contains "$container_output" "python=$TEST_TMP/container-python"
assert_contains "$container_output" "build_layout=component"
assert_contains "$container_output" "build_root=$TEST_TMP/sdk-build/simulators/channels/gpu3GPPChan"
assert_contains "$container_output" \
    "examples_dir=$TEST_TMP/sdk-build/simulators/channels/gpu3GPPChan/examples"

container_system_python_output=$(env \
    GPU3GPPCHAN_RUNTIME=container \
    GPU3GPPCHAN_CONTAINER_PYTHON= \
    PYTHON_BIN= \
    PATH=/usr/bin:/bin \
    bash "$DETECTOR")
assert_contains "$container_system_python_output" "python=/usr/bin/python3"

auto_container_output=$(env \
    GPU3GPPCHAN_RUNTIME=auto \
    GPU3GPPCHAN_CONTAINER_PYTHON="$TEST_TMP/missing-container-python" \
    PATH=/usr/bin:/bin \
    bash -c '
        source "$1"
        gpu3gppchan_is_container() { return 0; }
        gpu3gppchan_detect_runtime
        printf "runtime=%s\n" "$GPU3GPPCHAN_RUNTIME_KIND"
    ' _ "$DETECTOR")
assert_contains "$auto_container_output" "runtime=container"

override_output=$(env \
    GPU3GPPCHAN_RUNTIME=container \
    GPU3GPPCHAN_CONTAINER_PYTHON="$TEST_TMP/container-python" \
    GPU3GPPCHAN_BUILD_DIR="$TEST_TMP/standalone-build" \
    PYTHON_BIN="$TEST_TMP/explicit-python" \
    PATH=/usr/bin:/bin \
    bash "$DETECTOR")
assert_contains "$override_output" "python=$TEST_TMP/explicit-python"
assert_contains "$override_output" "build_layout=component"
assert_contains "$override_output" "build_root=$TEST_TMP/standalone-build"

relative_build_output=$(
    cd "$TEST_TMP"
    env \
        GPU3GPPCHAN_RUNTIME=host \
        GPU3GPPCHAN_BUILD_DIR=standalone-build \
        PYTHON_BIN="$TEST_TMP/explicit-python" \
        PATH=/usr/bin:/bin \
        bash "$DETECTOR"
)
assert_contains "$relative_build_output" "build_layout=component"
assert_contains "$relative_build_output" "build_root=$TEST_TMP/standalone-build"

cuda_relative_build_output=$(
    cd "$TEST_TMP"
    env \
        CUDA_HOME="$TEST_TMP/cuda" \
        GPU3GPPCHAN_RUNTIME=host \
        GPU3GPPCHAN_BUILD_DIR=standalone-build \
        PYTHON_BIN="$TEST_TMP/explicit-python" \
        PATH=/usr/bin:/bin \
        bash "$DETECTOR"
)
assert_contains "$cuda_relative_build_output" "cuda_root=$TEST_TMP/cuda"
assert_contains "$cuda_relative_build_output" "build_root=$TEST_TMP/standalone-build"

echo "gpu3gppchan environment detection: PASS"
