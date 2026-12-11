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

# Rebuild cuPHY libraries and the PDSCH TX benchmark binary after agent source changes.
#
# Targets:
#   cuphy                          - libcuphy.so (GPU kernels, utils)
#   cuphy_channels                 - static lib containing pdsch_tx.cpp (setup orchestration)
#   cuphy_ex_pdsch_tx_multi_cell   - benchmark binary
#
# Discovers the build directory at runtime so it works regardless of what
# BUILD_AERIAL_PARAMS produced (e.g., build.perf.aarch64/).

set -e

cd /opt/nvidia/cuBB

shopt -s nullglob
BUILD_DIRS=(build.*/)
if [ "${#BUILD_DIRS[@]}" -ne 1 ]; then
    echo "ERROR: Expected exactly one build.*/ directory under /opt/nvidia/cuBB/, found ${#BUILD_DIRS[@]}: ${BUILD_DIRS[*]}" >&2
    exit 1
fi
BUILD_DIR=${BUILD_DIRS[0]}

JOBS="${NINJA_JOBS:-$(nproc)}"
cmake --build "$BUILD_DIR" --target cuphy cuphy_channels cuphy_ex_pdsch_tx_multi_cell -- -j"$JOBS"
