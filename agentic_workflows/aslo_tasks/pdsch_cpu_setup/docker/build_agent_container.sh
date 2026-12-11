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

# Build the Docker image for the PDSCH TX setup inplace optimization task.
#
# Usage: ./build_agent_container.sh [path_to_cubb_sdk]
#
# This task ships inside the cuBB SDK at agentic_workflows/aslo_tasks/<task>/docker/,
# so the SDK root defaults to the enclosing checkout. Pass an explicit path to
# build the image from a different checkout.
#
# The base image is the Aerial build devel container named by
# cuPHY-CP/container/setup.sh (AERIAL_REPO, AERIAL_IMAGE_NAME,
# AERIAL_VERSION_TAG; each can be overridden from the environment, as with
# run_aerial.sh). An empty AERIAL_REPO names a locally built image; build it
# first with cuPHY-CP/container/build_base.sh and build_devel.sh. Set
# BASE_IMAGE to use another image outright, e.g. one pinned by digest. The
# image records its base in the aslo.base_image* labels.
#
# The build context is what the SDK's root .dockerignore allows, without .git
# and top-level build* folders (../../agent_container_exclude.dockerignore);
# untracked files inside the allowed folders (the test vectors among them) are
# copied.
#
# The PDSCH DLMIX cuPHY test vectors must already be in <cubb_sdk>/testVectors/;
# agentic_workflows/aslo_tasks/README.md ("Generating test vectors") shows how
# to generate them with LLS.
#   Pattern 103 (the task's default FOCUS_PATTERNS), required:
#     DLMIX 7520-7539, 7560-7579, 7600-7619
#   Pattern 79, needed only to evaluate the Pattern 79 configs (a warning, not
#   an error, when missing):
#     DLMIX 13067-13072, 13082-13087, 13097-13102, 13112-13117, 13127-13132

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CUBB_SDK=$(cd "${1:-$SCRIPT_DIR/../../../..}" && pwd)

IMAGE_NAME="agent_pdsch_cpu_setup"

echo "cuBB SDK:   $CUBB_SDK"
echo "Image:      $IMAGE_NAME"
echo

# Generate build params via phase 4 scripts if available
PARAMS_FILE=$(mktemp)
trap 'rm -f "$PARAMS_FILE"' EXIT

PARAMS_SCRIPT="$CUBB_SDK/testBenches/phase4_test_scripts/parse_test_config_params.sh"
if [ -f "$PARAMS_SCRIPT" ]; then
    # Use a representative test case for build params
    # The available 12C case selects compatible build parameters only; the
    # task's benchmark YAMLs intentionally exercise 20 cells.
    "$PARAMS_SCRIPT" "F08_12C_103_BFP9_NOPOST_NS600000_1P" "CG1_R750" "$PARAMS_FILE" 2>/dev/null || true
    source "$PARAMS_FILE" 2>/dev/null || true
fi

# Ensure both Hopper and Blackwell archs
BUILD_AERIAL_PARAMS="${BUILD_AERIAL_PARAMS:+$BUILD_AERIAL_PARAMS }--cuda-archs 90 120"

echo "BUILD_AERIAL_PARAMS: $BUILD_AERIAL_PARAMS"
echo

# Check the cuPHY-format TVs that the Pattern 103 and 79 YAMLs reference.
require_tv_range() {
    local start=$1
    local end=$2
    local suffix=$3
    local id
    for id in $(seq "$start" "$end"); do
        local tv="$CUBB_SDK/testVectors/TVnr_DLMIX_${id}_PDSCH_gNB_CUPHY_${suffix}.h5"
        if [ ! -f "$tv" ]; then
            echo "ERROR: required PDSCH test vector not found: $tv" >&2
            exit 1
        fi
    done
}

total_p79=0
missing_p79=0
count_missing_p79_range() {
    local id
    for id in $(seq "$1" "$2"); do
        total_p79=$((total_p79 + 1))
        [ -f "$CUBB_SDK/testVectors/TVnr_DLMIX_${id}_PDSCH_gNB_CUPHY_${3}.h5" ] ||
            missing_p79=$((missing_p79 + 1))
    done
}

require_tv_range 7520 7539 s0p5
require_tv_range 7560 7579 s0p5
require_tv_range 7600 7619 s0p5

count_missing_p79_range 13067 13072 s0p15
count_missing_p79_range 13082 13087 s0p15
count_missing_p79_range 13097 13102 s0p15
count_missing_p79_range 13112 13117 s0p15
count_missing_p79_range 13127 13132 s0p16
if [ "$missing_p79" -gt 0 ]; then
    echo "WARNING: $missing_p79 of $total_p79 Pattern 79 PDSCH test vectors are missing" \
         "from $CUBB_SDK/testVectors; Pattern 79 configs that use them cannot be" \
         "evaluated in this image." >&2
fi

# Resolve the base image only after the test-vector checks, so a checkout
# without vectors fails before any multi-GB pull.
if [ -z "${BASE_IMAGE:-}" ]; then
    # setup.sh only sets variables; source it in a subshell so it cannot touch
    # this script's environment.
    BASE_IMAGE=$(
        # shellcheck source=/dev/null
        source "$CUBB_SDK/cuPHY-CP/container/setup.sh" >&2 &&
        echo "${AERIAL_REPO}${AERIAL_IMAGE_NAME}:${AERIAL_VERSION_TAG}"
    )
fi
if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
    case "$BASE_IMAGE" in
        */*) docker pull "$BASE_IMAGE" ;;
        *)   echo "ERROR: base image $BASE_IMAGE not found. Build it with" \
                  "cuPHY-CP/container/build_base.sh and build_devel.sh." >&2
             exit 1 ;;
    esac
fi
BASE_IMAGE_ID=$(docker image inspect --format '{{.Id}}' "$BASE_IMAGE")
echo
echo "Base image: $BASE_IMAGE"
echo "Base ID:    $BASE_IMAGE_ID"
echo
echo "Building Docker image..."

# Build context: the SDK's own list (the root .dockerignore) with
# ../../agent_container_exclude.dockerignore appended, so a folder the SDK adds
# to its list reaches this image too, and .git and top-level build* folders
# stay out. BuildKit reads <Dockerfile>.dockerignore next to the Dockerfile it
# is given, so both go into a temporary folder and the checkout is not written
# to. BuildKit is required: the legacy builder ignores that file, falls back to
# the root .dockerignore and copies .git into a layer. With DOCKER_BUILDKIT=1 a
# host without buildx fails here instead.
BUILD_TMP=$(mktemp -d)
trap 'rm -rf "$PARAMS_FILE" "$BUILD_TMP"' EXIT
cp "$SCRIPT_DIR/dockerfile_agent_container" "$BUILD_TMP/"
{ cat "$CUBB_SDK/.dockerignore"; echo; cat "$SCRIPT_DIR/../../agent_container_exclude.dockerignore"; } \
    > "$BUILD_TMP/dockerfile_agent_container.dockerignore"
DOCKER_BUILDKIT=1 docker build \
    -t "$IMAGE_NAME" \
    -f "$BUILD_TMP/dockerfile_agent_container" \
    --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --build-arg BUILD_AERIAL_PARAMS="$BUILD_AERIAL_PARAMS" \
    --label "aslo.base_image=$BASE_IMAGE" \
    --label "aslo.base_image_id=$BASE_IMAGE_ID" \
    "$CUBB_SDK"

echo
echo "Image built: $IMAGE_NAME"
echo "To test: docker run --rm --gpus all -it $IMAGE_NAME /bin/bash"
