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

ARG BASE_IMAGE=quay.io/pypa/manylinux_2_34_x86_64@sha256:4445b04a60fceea54903816d223af9af5b89b0548e8605a1b7e349527c88c3e4
FROM ${BASE_IMAGE}
ARG CUDA_REPO_ARCH=x86_64
ARG JOBS=8

# Install the toolkit, never a driver. GPU access is supplied by the host.
RUN curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/rhel9/${CUDA_REPO_ARCH}/cuda-rhel9.repo" -o /etc/yum.repos.d/cuda.repo \
    && dnf install -y cuda-nvcc-13-3 cuda-cudart-devel-13-3 cuda-driver-devel-13-3 \
        cuda-cccl-13-3 cuda-cupti-13-3 cuda-nvrtc-13-3 \
        libcublas-devel-13-3 libcufft-devel-13-3 libcurand-devel-13-3 \
        hdf5-devel libyaml-devel libuuid-devel numactl-devel ninja-build \
    && dnf clean all

ENV PATH="/opt/pyaerial-build/bin:/usr/local/cuda-13.3/bin:${PATH}"
ENV CUDA_HOME=/usr/local/cuda-13.3 CCACHE_DISABLE=1
ENV PYAERIAL_WHEEL_TOOLS_PYTHON=/opt/pyaerial-build/bin/python
COPY wheel-tools-requirements.lock /tmp/wheel-tools-requirements.lock
# The companion wheel uses this setuptools without build isolation.
RUN /opt/python/cp312-cp312/bin/python -m venv /opt/pyaerial-build \
    && python -m pip install --no-cache-dir setuptools==82.0.1 \
        nanobind==2.14.0 \
    && python -m pip install --no-cache-dir --require-hashes -r /tmp/wheel-tools-requirements.lock \
    && rm /tmp/wheel-tools-requirements.lock

RUN curl -fsSL https://developer.nvidia.com/downloads/compute/cuFFTDx/redist/cuFFTDx/cuda13/nvidia-mathdx-26.03.0-cuda13.tar.gz -o /tmp/mathdx.tar.gz \
    && echo '95c274405102f6a263f79eb04447bd7539f66ce649779bd8e225fcb8cc71594d  /tmp/mathdx.tar.gz' | sha256sum --check - \
    && tar -xzf /tmp/mathdx.tar.gz --strip-components=1 -C /usr/local \
    && test -f /usr/local/nvidia/mathdx/26.03/lib/cmake/mathdx/mathdx-config.cmake \
    && rm /tmp/mathdx.tar.gz

# The build context is assembled by build_manylinux_wheel.sh.
COPY install_deps.sh fmtlog.patch /tmp/builder/
RUN bash /tmp/builder/install_deps.sh "${JOBS}" && rm -rf /tmp/builder
WORKDIR /work
