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

# Rebuild the LDPC decode library and the standalone cuphy_ex_ldpc benchmark
# after agent source changes.
#
# Single build configuration (no validate/perf split): the standalone
# cuphy_ex_ldpc benchmark self-checks BER/BLER by comparing decoded bits to
# the known source bits, so no soft-output dump / golden reference is needed.
#
# Targets:
#   cuphy_ldpc    - LDPC decode kernels (error_correction/*.cu)
#   cuphy         - libcuphy.so (all CUDA kernels including LDPC)
#   cuphy_ex_ldpc - standalone LDPC decoder benchmark (relinks against cuphy)

set -e

cd /opt/nvidia/cuBB

BUILD_DIR=$(ls -d build.perf.*/ 2>/dev/null | head -1)

if [ -z "$BUILD_DIR" ]; then
    echo "ERROR: No build.perf.* directory found under /opt/nvidia/cuBB/" >&2
    exit 1
fi

JOBS="${NINJA_JOBS:-$(nproc)}"
cmake --build "$BUILD_DIR" --target cuphy_ldpc cuphy cuphy_ex_ldpc -- -j"$JOBS"
