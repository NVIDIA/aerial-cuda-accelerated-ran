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

ARG WHEEL_ARCH=aarch64
ARG X86_PLATFORM=linux/amd64
ARG ARM_PLATFORM=linux/arm64
FROM --platform=${X86_PLATFORM} quay.io/pypa/manylinux_2_34_x86_64@sha256:b9bb1e7780cebc4a8375c032428411ee1a78c4cd0b8edd1313983166dd3d6cf1 AS base_x86_64
FROM --platform=${ARM_PLATFORM} quay.io/pypa/manylinux_2_34_aarch64@sha256:a742af40e8c0afb854962bde958a40b784408577a2dbdd9998740dac1dd0e9ec AS base_aarch64
FROM base_${WHEEL_ARCH} AS wheel_build

ARG WHEEL_ARCH
RUN case "$WHEEL_ARCH" in \
        aarch64) cuda_arch=sbsa ;; \
        x86_64) cuda_arch=x86_64 ;; \
        *) exit 1 ;; \
    esac && \
    dnf install -y dnf-plugins-core-4.3.0-26.el9.noarch epel-release-9-11.el9.noarch && \
    dnf config-manager --add-repo \
        "https://developer.download.nvidia.com/compute/cuda/repos/rhel9/${cuda_arch}/cuda-rhel9.repo" && \
    dnf install -y \
        "cuda-toolkit-13-3-13.3.1-1.${WHEEL_ARCH}" \
        "yaml-cpp-devel-0.6.3-5.el9.${WHEEL_ARCH}" \
        "ninja-build-1.10.2-6.el9.${WHEEL_ARCH}" && \
    dnf clean all

ENV CUDA_HOME=/usr/local/cuda-13.3 \
    PATH=/usr/local/cuda-13.3/bin:/opt/python/cp312-cp312/bin:${PATH} \
    UV_PYTHON_DOWNLOADS=never \
    UV_CACHE_DIR=/tmp/gpu3gppchan-uv-cache \
    UV_PYTHON_INSTALL_DIR=/tmp/gpu3gppchan-uv-python \
    CCACHE_DISABLE=1

COPY entrypoint.sh /usr/local/bin/build-wheel-container
RUN sed -i 's/\r$//' /usr/local/bin/build-wheel-container
ENTRYPOINT ["bash", "/usr/local/bin/build-wheel-container"]
