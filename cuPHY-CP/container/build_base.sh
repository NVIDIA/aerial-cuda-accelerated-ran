#!/bin/bash -e

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

IMAGE_NAME=aerial_base


# Switch to SCRIPT_DIR directory
SCRIPT=$(readlink -f $0)
SCRIPT_DIR=$(dirname $SCRIPT)
echo $SCRIPT starting...
cd $SCRIPT_DIR
source ./versions.sh

# With a registry in AERIAL_REPO, the default tag names the image that run_aerial.sh pulls; building
# under it would overwrite that image, so a custom tag is required. An empty AERIAL_REPO names a local image only.
if [[ -n "$AERIAL_REPO" && "$AERIAL_VERSION_TAG" == "$(unset AERIAL_VERSION_TAG && source ./setup.sh && echo $AERIAL_VERSION_TAG)" ]]
then
    echo "Error: AERIAL_REPO is set to a registry. Set AERIAL_VERSION_TAG to a custom tag so that the registry image is not overwritten"
    exit 1
fi

TARGETARCH=$(basename $AERIAL_PLATFORM)
case "$TARGETARCH" in
    "amd64")
        CPU_TARGET=x86_64
        ;;
    "arm64")
        CPU_TARGET=aarch64
        ;;
    *)
        echo "Unsupported target architecture"
        exit 1
        ;;
esac

NGC_ORG_TEAM=${NGC_ORG_TEAM:-nvidia/team/aerial}
export_container_build_versions

CURL_AUTH_ARGS=()
if [[ -n "${NGC_API_KEY:-}" ]]; then
    # An NGC_API_KEY is only needed for resources that are not public. It selects the
    # authenticated org/team path below.
    # https://docs.nvidia.com/ngc/latest/ngc-catalog-user-guide.html#download-resources-via-wget-authenticated-access
    CURL_AUTH_ARGS=(-H "Authorization: Bearer ${NGC_API_KEY}")
    DOCA_RESOURCE_PATH="org/${NGC_ORG_TEAM}/resources"
else
    # Public resources are downloadable anonymously through /v2/resources/<org>/<team>/...;
    # the /v2/org/<org>/team/<team>/... form returns 401 without credentials.
    DOCA_RESOURCE_PATH="resources/${NGC_ORG_TEAM/\/team\//\/}"
fi

if [[ ! -f doca-for-aerial-${TARGETARCH}.tgz ]]; then
    echo "Downloading doca-for-aerial.tgz..."
    curl --fail "${CURL_AUTH_ARGS[@]}" -H "Content-Type: application/json" -L -o doca-for-aerial-${TARGETARCH}.tgz "https://api.ngc.nvidia.com/v2/${DOCA_RESOURCE_PATH}/doca-for-aerial/versions/${DOCA_FOR_AERIAL_VERSION}-${TARGETARCH}/files/doca-for-aerial-${TARGETARCH}.tgz"
fi

HPCCM_USERARGS=""
if [[ -n "$DPDK_TAG" ]]; then
    HPCCM_USERARGS="--userarg DPDK_TAG=$DPDK_TAG"
fi
hpccm --recipe aerial_base_recipe.py --cpu-target $CPU_TARGET --format docker $HPCCM_USERARGS > Dockerfile_tmp
if [[ -n "$AERIAL_BUILDER" ]]
then
    docker buildx build --builder $AERIAL_BUILDER --load --platform $AERIAL_PLATFORM -t $AERIAL_REPO$IMAGE_NAME:${AERIAL_VERSION_TAG} -f Dockerfile_tmp .
else
    DOCKER_BUILDKIT=1 docker buildx build --network host --no-cache-filter externals --no-cache-filter base --platform $AERIAL_PLATFORM -t $AERIAL_REPO$IMAGE_NAME:${AERIAL_VERSION_TAG} -f Dockerfile_tmp .
fi
rm Dockerfile_tmp
