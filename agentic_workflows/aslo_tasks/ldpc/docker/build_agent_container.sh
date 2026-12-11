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

# Build the Docker image for the LDPC standalone-decoder sweep task (inplace).
#
# Usage: ./build_agent_container.sh [path_to_cubb_sdk]
#
# This task ships inside the cuBB SDK at agentic_workflows/aslo_tasks/<task>/docker/,
# so the SDK root defaults to the enclosing checkout. Pass an explicit path to
# build the image from a different checkout. The build context is what that
# checkout's root .dockerignore allows, without .git and top-level build*
# folders (../../agent_container_exclude.dockerignore). Untracked files inside
# the allowed folders are copied, so build from a clean checkout.
#
# The base image is the Aerial build devel container named by
# cuPHY-CP/container/setup.sh (AERIAL_REPO, AERIAL_IMAGE_NAME,
# AERIAL_VERSION_TAG; each can be overridden from the environment, as with
# run_aerial.sh). An empty AERIAL_REPO names a locally built image; build it
# first with cuPHY-CP/container/build_base.sh and build_devel.sh. Set
# BASE_IMAGE to use another image outright, e.g. one pinned by digest.
#
# Targets GH200 / sm90. The frozen baseline (eval/baseline_ref.json) was
# measured on this tree and one base image; a candidate is only comparable
# against the tree and base the baseline was measured on, so re-establish the
# baseline (see README.md) after the LDPC sources or the base image change.
# The image records its base in the aslo.base_image* labels.
#
# This is a SINGLE-PHASE build:
#   - one build configuration (build.perf.*)
#   - no test vectors (the standalone benchmark synthesizes its own random
#     codewords on the GPU)
#   - no golden-H5 generation phase (no GPU needed at build time)

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

CUBB_SDK=$(cd "${1:-$SCRIPT_DIR/../../../..}" && pwd)

# Test case / host config are only used to derive build flags via the phase 4
# parser. The LDPC standalone benchmark does not consume these test vectors;
# we reuse a known-good config string just to produce valid BUILD_AERIAL_PARAMS.
TEST_CASE="F08_20C_59c_BFP9_STT455000_EH_1P"
HOST_CONFIG="CG1_R750"
IMAGE_NAME="agent_ldpc"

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

echo "cuBB SDK:   $CUBB_SDK"
echo "Base image: $BASE_IMAGE"
echo "Base ID:    $BASE_IMAGE_ID"
echo "Test case:  $TEST_CASE  (build-flags only)"
echo "Image:      $IMAGE_NAME"
echo

# Generate build params via phase 4 scripts
PARAMS_FILE=$(mktemp)
trap 'rm -f "$PARAMS_FILE"' EXIT

"$CUBB_SDK/testBenches/phase4_test_scripts/parse_test_config_params.sh" \
    "$TEST_CASE" "$HOST_CONFIG" "$PARAMS_FILE"
source "$PARAMS_FILE"

# GH200 only (Hopper H100 = sm90). Keeping this to a single arch roughly halves
# the LDPC kernel compile time, which dominates every candidate rebuild.
BUILD_AERIAL_PARAMS="$BUILD_AERIAL_PARAMS --cuda-archs 90"

echo "BUILD_AERIAL_PARAMS: $BUILD_AERIAL_PARAMS"
echo
echo "=== Building Docker image (single perf build) ==="
echo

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
