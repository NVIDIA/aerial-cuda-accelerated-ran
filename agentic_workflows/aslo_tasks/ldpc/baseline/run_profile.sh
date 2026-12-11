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

# Score/profile an LDPC sweep candidate via an agent (worker.py profile mode).
# Thin wrapper that activates the agent_wrappers venv and forwards arguments.
#
# Runs run_evaluation() + run_measurement_only() + run_nsys_profile() +
# run_cuda_disasm() + run_on_gpu() + get_metric_info() against the frozen
# baseline (exercising every worker-facing eval MCP tool), and optionally
# run_ncu_profile() with --ncu and run_ncu_source() with --ncu-source.
# run_on_gpu() replays the eval's logged operating-point timing command through
# the GPU lock; its result is in run_on_gpu.txt and summary.txt.
# run_cuda_disasm() dumps PTX+SASS to /workspace/cuda_disasm_<name>.{sass,ptx}.txt.
# run_ncu_source() writes /workspace/ncu_source_<name>.txt (per-instruction
# warp-stall sampling fused with source lines).
# Requires eval/baseline_ref.json to exist (run ./run_baseline.sh --freeze first).
#
# Usage:
#   ./run_profile.sh [--label <label>] [--patch <file>] \
#       [--config-id <id>] [--ncu [--ncu-kernels <substrs>]] [--ncu-source] \
#       [--cuda-disasm-source <name>] --backend claude|codex \
#       --claude-token-file <path> (or --codex-token-file <path> with codex)
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# This task ships inside the cuBB SDK tree, so the ASLO checkout is not an
# ancestor of this script. ASLO_ROOT must name the ASLO checkout (the dir
# containing mcp_utils/); worker.py reads it to mount mcp_utils into the
# container, and it locates the agent_wrappers venv here.
if [ -z "${ASLO_ROOT:-}" ]; then
    echo "ERROR: ASLO_ROOT is not set. Point it at your ASLO checkout, e.g." >&2
    echo "  ASLO_ROOT=/path/to/aslo $0 $*" >&2
    exit 1
fi
ASLO_ROOT="$(cd "$ASLO_ROOT" && pwd)"
export ASLO_ROOT
for v in "${ASLO_ROOT}/.venv" "${ASLO_ROOT}/../agent_wrappers/.venv" "${ASLO_ROOT}/agent_wrappers/.venv"; do
    if [ -f "$v/bin/activate" ]; then source "$v/bin/activate"; break; fi
done
exec python3 "$SCRIPT_DIR/worker.py" profile "$@"
