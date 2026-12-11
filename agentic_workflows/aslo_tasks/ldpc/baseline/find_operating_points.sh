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

# Generate eval/configs/sweep.json by calibrating LDPC operating points -- run
# occasionally (e.g. after editing baseline/sweep_spec.json). Launches
# find_operating_points.py in the task container (where the prebuilt
# cuphy_ex_ldpc lives). Deterministic, no LLM, no MCP server.
#
# Reads baseline/sweep_spec.json (the single BG1/Z384/mb4 forced-algo103 config;
# override with $SPEC_FILE) and writes
# baseline/runs/<label>/{sweep.json, operating_points.json}. With
# --freeze it also promotes the generated sweep.json to eval/configs/sweep.json
# on success (host-side copy, since eval/ is mounted read-only in the container
# -- mirrors `worker.py baseline --freeze`).
#
# Usage:
#   ./find_operating_points.sh [--label <label>] [--freeze] [-- <extra .py args>]
#
# Without --label the run is named operating_points_<YYYYMMDD_HHMMSS>.
#
# Examples:
#   ./find_operating_points.sh --label op1
#   ./find_operating_points.sh --label op1 --freeze
#   ./find_operating_points.sh --label op_bg1 -- --config-id BG1_Z384_mb4_algo103
#   ./find_operating_points.sh --label op_cheap -- --targets 0.5,0.1,0.01 --gate-bler 0.01
#   SPEC_FILE=/path/to/other_spec.json ./find_operating_points.sh --label op_alt
#
# Output: baseline/runs/<label>/sweep.json + operating_points.json  (+ console table).
set -e

IMAGE="agent_ldpc"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EVAL_DIR="$(cd "$SCRIPT_DIR/../eval" && pwd)"
SPEC_FILE="${SPEC_FILE:-$SCRIPT_DIR/sweep_spec.json}"
# docker -v requires an absolute source path; a relative SPEC_FILE would be
# treated as a volume name and mounted as an empty dir. Resolve it (relative
# paths are taken against the script dir, matching the default) to an abspath.
case "$SPEC_FILE" in
    /*) : ;;  # already absolute
    *)  if [ -f "$SCRIPT_DIR/$SPEC_FILE" ]; then
            SPEC_FILE="$SCRIPT_DIR/$SPEC_FILE"
        elif [ -f "$PWD/$SPEC_FILE" ]; then
            SPEC_FILE="$PWD/$SPEC_FILE"
        fi
        ;;
esac
SPEC_FILE="$(cd "$(dirname "$SPEC_FILE")" 2>/dev/null && pwd)/$(basename "$SPEC_FILE")"

# Pin calibration to the same GPU the eval harness scores on (mcp_server.py
# EVAL_GPU). GH200 is a single-GPU node, so device 0 is the only H100 present.
# Override with GPU=<idx>.
GPU="${GPU:-0}"

# Pull out wrapper-only flags (--label, --freeze) and drop bare "--" separators;
# the rest is passed through to find_operating_points.py.
LABEL=""
FREEZE=0
PASS_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --label)   LABEL="${2:?--label needs a value}"; shift ;;
        --label=*) LABEL="${1#--label=}" ;;
        --freeze)  FREEZE=1 ;;
        --)        ;;  # separator, ignore
        *)         PASS_ARGS+=("$1") ;;
    esac
    shift
done
LABEL="${LABEL:-operating_points_$(date +%Y%m%d_%H%M%S)}"

OUTDIR="$SCRIPT_DIR/runs/$LABEL"
if [ -e "$OUTDIR" ]; then
    echo "ERROR: output dir already exists: $OUTDIR (choose another label)" >&2
    exit 1
fi
if [ ! -f "$SPEC_FILE" ]; then
    echo "ERROR: spec file not found: $SPEC_FILE" >&2
    exit 1
fi
mkdir -p "$OUTDIR"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "ERROR: docker image '$IMAGE' not found. Build it via docker/build_agent_container.sh" >&2
    exit 1
fi

echo "Container: $IMAGE"
echo "Spec:      $SPEC_FILE"
echo "Output:    $OUTDIR/sweep.json (+ operating_points.json)"
echo "GPU:       CUDA_VISIBLE_DEVICES=$GPU (matches eval EVAL_GPU)"
[ "$FREEZE" = "1" ] && echo "Freeze:    will promote to $EVAL_DIR/configs/sweep.json on success"

set +e
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
    -e "CUDA_VISIBLE_DEVICES=$GPU" \
    -v "$OUTDIR":/work/out \
    -v "$SCRIPT_DIR":/work/scripts:ro \
    -v "$SPEC_FILE":/work/spec/sweep_spec.json:ro \
    -v "$EVAL_DIR":/work/eval:ro \
    -w /opt/nvidia/cuBB \
    "$IMAGE" \
    python3 -u /work/scripts/find_operating_points.py \
        --spec /work/spec/sweep_spec.json \
        --spec-name "$(basename "$SPEC_FILE")" \
        --out /work/out/operating_points.json \
        --out-sweep /work/out/sweep.json \
        "${PASS_ARGS[@]}"
RC=$?
set -e

if [ "$RC" -ne 0 ]; then
    echo "find_operating_points.py exited with code $RC; not freezing." >&2
    exit "$RC"
fi

if [ "$FREEZE" = "1" ]; then
    if [ -f "$OUTDIR/sweep.json" ]; then
        cp "$OUTDIR/sweep.json" "$EVAL_DIR/configs/sweep.json"
        echo "FROZEN: $EVAL_DIR/configs/sweep.json"
        echo "Next: re-freeze the baseline so baseline_ref.json matches the new configs:"
        echo "  $SCRIPT_DIR/run_baseline.sh --label ${LABEL}_ref --backend claude --claude-token-file PATH --freeze"
    else
        echo "WARNING: --freeze set but $OUTDIR/sweep.json not found; nothing promoted." >&2
        exit 1
    fi
fi
