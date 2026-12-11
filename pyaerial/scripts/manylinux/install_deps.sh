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

JOBS="${1:-8}"

fetch_verified_source() {
    local repository="$1" revision="$2" checksum="$3" destination="$4"
    local fetch_dir
    fetch_dir=$(mktemp -d)
    git init -q "$fetch_dir"
    git -C "$fetch_dir" fetch --depth 1 "$repository" "$revision"
    # Verify the uncompressed source archive before extracting any build inputs.
    git -C "$fetch_dir" -c tar.umask=0000 archive --format=tar "$revision" > "$fetch_dir/source.tar"
    printf '%s  %s\n' "$checksum" "$fetch_dir/source.tar" | sha256sum -c -
    mkdir -p "$destination"
    tar -xf "$fetch_dir/source.tar" -C "$destination"
    rm -r "$fetch_dir"
}

build_dependency() {
    local repository="$1" revision="$2" name="$3" checksum="$4"
    shift 4
    fetch_verified_source "$repository" "$revision" "$checksum" "/tmp/${name}"
    if [[ "$name" == fmtlog ]]; then
        git -C /tmp/fmtlog apply /tmp/builder/fmtlog.patch
        cp /tmp/fmtlog/fmtlog{,-inl}.h /usr/local/include/
    fi
    cmake -S "/tmp/${name}" -B "/tmp/${name}-build" -G Ninja \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        "$@"
    cmake --build "/tmp/${name}-build" -j "$JOBS"
    cmake --install "/tmp/${name}-build"
    rm -rf "/tmp/${name}" "/tmp/${name}-build"
}

# Match the SDK's pinned header/library dependencies.
build_dependency https://github.com/fmtlib/fmt.git e69e5f977d458f2650bb346dadf2ad30c5320281 fmt \
    72f9f10eb4e4b4f56dee94db2b27336493e538067f8c73a843d3675e9ab99509 \
    -DBUILD_SHARED_LIBS=ON -DFMT_TEST=OFF
build_dependency https://github.com/MengRao/fmtlog.git acd521b1a64480354136a745c511358da1ec7dc5 fmtlog \
    357f4ce7abcc819221c9bdeda37844e4e4a21e4785f8df8207e95475f0c23cf8
build_dependency https://github.com/jbeder/yaml-cpp.git f7320141120f720aecc4c32be25586e7da9eb978 yaml-cpp \
    22b2e576cd1c8982de67628af4805ff90538cebe7d44975574716a5d8bda3dc0 \
    -DYAML_BUILD_SHARED_LIBS=OFF -DYAML_CPP_BUILD_TESTS=OFF -DYAML_CPP_BUILD_TOOLS=OFF
build_dependency https://github.com/CLIUtils/CLI11.git 4160d259d961cd393fd8d67590a8c7d210207348 CLI11 \
    43b87166181f1b15574c04c22454c5dc967caa6111aed9a97ce020ff98aae277 \
    -DCLI11_BUILD_TESTS=OFF -DCLI11_BUILD_EXAMPLES=OFF
build_dependency https://github.com/gsl-lite/gsl-lite.git 56dab5ce071c4ca17d3e0dbbda9a94bd5a1cbca1 gsl-lite \
    7f9abbaf7720fb3fb1cd74fc93fb8d5272625e879aacd8c8c7c27dbefc799bf7 \
    -DGSL_LITE_OPT_BUILD_TESTS=OFF
build_dependency https://github.com/quicknir/wise_enum.git 34ac79f7ea2658a148359ce82508cc9301e31dd3 wise_enum \
    5e91fa3253aa249af9fec2cd9d58f4278cf6eeda1250ced386147438ee0928e1 \
    -DBUILD_TESTING=OFF
build_dependency https://github.com/TartanLlama/expected.git 1770e3559f2f6ea4a5fb4f577ad22aeb30fbd8e4 expected \
    531ae6c8570be22c6b99e0879fd37d9b929800af4b9406346a4483ef37088371 \
    -DBUILD_TESTING=OFF
build_dependency https://github.com/joboccara/NamedType.git 76668abe09807f92a695ee5e868f9719e888e65f NamedType \
    8533995bd5723624d25c450367914ba356d5bd9e2a566134e46629dfa37374c5 \
    -DENABLE_TEST=OFF

build_dependency https://github.com/greg7mdp/parallel-hashmap.git 2ec799017610ef831f4dc29c21fb3cce7e4a19b9 parallel-hashmap \
    a1819ba6bda84a7a522a92a723b61f33081b947a31ea814ec6dbf3e89ba96d4f \
    -DPHMAP_BUILD_TESTS=OFF -DPHMAP_BUILD_EXAMPLES=OFF

# TensorRT headers are needed at build time. The runtime is loaded on demand.
TENSORRT_TMP_DIR="$(mktemp -d)"
trap 'rm -rf -- "$TENSORRT_TMP_DIR"' EXIT
fetch_verified_source https://github.com/NVIDIA/TensorRT.git 3b4ddc1d45f11167f2ea53dc6046bba8df800e2d \
    e0a4db5bbc74a6389265104fbfedfefedaf9640c4a79e8a93f79b493f9e7da7b "$TENSORRT_TMP_DIR"
cp "$TENSORRT_TMP_DIR"/include/*.h /usr/local/include/
printf '%s\n' /usr/local/lib > /etc/ld.so.conf.d/pyaerial-build.conf
ldconfig
