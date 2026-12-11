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

channel=$1
# LEVEL options:
#   0 = FULL
#   1 = COMPACT (default)
#   2 = representative daily subset
#   3 = representative smoke subset
level=${2:-1}
TV_WORKDIR=${TV_WORKDIR:-$PWD}
lls_project="${cuBB_SDK:?cuBB_SDK must point to the SDK checkout}/simulators/lls"
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-${TMPDIR:-/tmp}/aerial_lls-venv}

uv sync --locked --no-dev --python 3.12 --project "$lls_project"
echo "LLS TV generation: channel=$channel; level=$level"
exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m aerial_lls.test.runRegression \
    --level "$level" --channel "$channel" --mode gentv --workdir "$TV_WORKDIR" \
    --device cpu --execution exact --precision fp64 --noise-backend threefry
