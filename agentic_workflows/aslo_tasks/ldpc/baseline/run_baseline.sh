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

# Establish the pristine LDPC baseline via an agent (worker.py baseline mode).
# Thin wrapper that activates the agent_wrappers venv and forwards arguments.
#
# Measures the baseline in the same container candidates run in, writes
# baseline_ref.json + per-config CSVs into baseline/runs/<label>/, and (with
# --freeze) promotes it to eval/baseline_ref.json as the official baseline.
# The benchmark flags come from eval/configs/sweep.json (forced -a when a config
# sets 'algo', else library auto-select + -t), so the baseline is measured on the
# same kernel the candidates are scored on.
#
# Usage:
#   ./run_baseline.sh [--label <label>] --backend claude|codex [--freeze] \
#       --claude-token-file <path> (or --codex-token-file <path> with codex)
#
# Typical flow:
#   ./run_baseline.sh --label baseline_try1 --backend claude --claude-token-file <path>  # measure + inspect
#   ./run_baseline.sh --label baseline_official --backend claude --claude-token-file <path> --freeze
#
# Without --label the run is named <mode>_<backend>_<YYYYMMDD_HHMMSS>.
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
exec python3 "$SCRIPT_DIR/worker.py" baseline "$@"
