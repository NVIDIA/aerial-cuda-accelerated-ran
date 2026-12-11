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
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../../../.." && pwd)"
out_dir="$script_dir/../dist-manylinux234"
arch=auto
jobs=2
smoke=1
build_args=()
if [[ -n "${GPU3GPPCHAN_CUDA_ARCHS:-}" ]]; then
    build_args+=(--cuda-archs "$GPU3GPPCHAN_CUDA_ARCHS")
fi

usage() {
    cat <<'EOF'
Usage: build_wheel_container.sh [OPTIONS]

Build Linux wheels in quay.io/pypa/manylinux_2_34_<arch> with CUDA 13.3.
Requires a local Linux Docker daemon of the target architecture. Smoke tests
also require an NVIDIA GPU, compatible driver, and NVIDIA Container Toolkit.

  --arch auto|x86_64|aarch64  Target architecture (default: Docker daemon arch)
  --out-dir DIR              Host output root (default: component/dist-manylinux234)
                            Wheels go in <DIR>/<arch>/, raw files in <DIR>/<arch>-raw/
  --jobs N                   Native compile jobs (default: 2)
  --gpu INDEX|UUID|all       Override CUDA_VISIBLE_DEVICES for smoke tests
  --python-versions VERS     Space/comma-separated interpreters (default: "3.12 3.14t")
  --cuda-archs ARCHS         Semicolon-separated GPU architectures
  --clean                   Clean this architecture's wheel output before building
  --no-smoke                Build without GPU access or smoke tests
  --no-abi3                 Build version-specific wheels
  -h, --help                Show help

Environment:
  CUDA_VISIBLE_DEVICES      CUDA devices used by smoke tests (default: all)
  CUDA_DEVICE_ORDER         CUDA enumeration order (default: PCI_BUS_ID)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch|--out-dir|--jobs|--gpu|--python-versions|--cuda-archs)
            [[ $# -ge 2 && -n "$2" && "$2" != -* ]] || { echo "$1 requires a value" >&2; exit 1; }
            case "$1" in
                --arch) arch="$2" ;;
                --out-dir) out_dir="$2" ;;
                --jobs) jobs="$2" ;;
                --gpu)
                    [[ "$2" == all || "$2" =~ ^[0-9]+$ || "$2" =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || {
                        echo "--gpu must be a single GPU index, GPU UUID, or all" >&2; exit 1;
                    }
                    build_args+=("$1" "$2") ;;
                --python-versions)
                    IFS=', ' read -ra python_versions <<< "$2"
                    [[ ${#python_versions[@]} -gt 0 ]] || { echo "--python-versions must not be empty" >&2; exit 1; }
                    for python_version in "${python_versions[@]}"; do
                        [[ "$python_version" =~ ^([0-9]+)\.([0-9]+)(\.[0-9]+)?t?$ ]] || {
                            echo "Invalid Python version: $python_version (expected e.g. 3.12, 3.12.12, or 3.14t)" >&2
                            exit 1
                        }
                    done
                    build_args+=("$1" "$2") ;;
                *) build_args+=("$1" "$2") ;;
            esac
            shift 2 ;;
        --no-smoke) smoke=0; build_args+=("$1"); shift ;;
        --clean|--no-abi3) build_args+=("$1"); shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo "--jobs must be a positive integer" >&2; exit 1; }
command -v docker >/dev/null || { echo "Docker is required" >&2; exit 1; }
daemon="$(docker info --format '{{.OSType}} {{.Architecture}}')"
case "$daemon" in
    'linux aarch64'|'linux arm64') native_arch=aarch64; platform=linux/arm64 ;;
    'linux x86_64'|'linux amd64') native_arch=x86_64; platform=linux/amd64 ;;
    *) echo "Unsupported Docker daemon: $daemon. Select Linux containers." >&2; exit 1 ;;
esac
[[ "$arch" != auto ]] || arch="$native_arch"
[[ "$arch" == "$native_arch" ]] || { echo "Use a native $arch Docker daemon; current daemon is $native_arch" >&2; exit 1; }
mkdir -p -- "$out_dir"
out_dir="$(cd "$out_dir" && pwd -P)"
[[ "$out_dir" != / && "$out_dir" != "$repo_root" ]] || { echo "Choose a dedicated output directory" >&2; exit 1; }
for output_path in "$out_dir" "$out_dir/$arch" "$out_dir/${arch}-raw"; do
    if [[ -e "$output_path" && ( ! -d "$output_path" || ! -w "$output_path" || ! -x "$output_path" ) ]]; then
        echo "Output directory is not writable by the current user: $output_path" >&2
        echo "Choose a writable --out-dir or correct ownership of the existing output directory." >&2
        exit 1
    fi
done
image="gpu3gppchan-wheel:manylinux_2_34-${arch}-cuda13.3"
docker build --platform "$platform" --build-arg "WHEEL_ARCH=$arch" \
    --tag "$image" "$script_dir/wheel_container"
run_args=(--rm --platform "$platform" --user "$(id -u):$(id -g)"
    --env "CMAKE_BUILD_PARALLEL_LEVEL=$jobs"
    --mount "type=bind,source=$repo_root,target=/source,readonly"
    --mount "type=bind,source=$out_dir,target=/output")
if [[ "$smoke" == 1 ]]; then
    run_args+=(--gpus all --env "CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}")
    if [[ -v CUDA_VISIBLE_DEVICES ]]; then
        run_args+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
    fi
fi
docker run "${run_args[@]}" "$image" "${build_args[@]}"
echo "Wheels: $out_dir/$arch"
