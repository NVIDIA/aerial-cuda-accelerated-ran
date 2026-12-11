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

# Parse the complete launcher before running Docker, so editing this file during
# a long build cannot change the commands that follow the image build.
main() {
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUTPUT=""
BASE_IMAGE=""
JOBS=8
CUDA_ARCHS='80;90-real;100-real;120-real'
usage() {
    cat <<'EOF'
Usage: build_manylinux_wheel.sh [OPTIONS]

Build standalone PyAerial and gpu3gppchan wheels on glibc 2.34.
Produces cp312-abi3 wheels for GIL-enabled CPython, not free-threaded wheels.
Run on a native x86_64 or aarch64 Linux host with Docker and NVIDIA Container Toolkit.
The aarch64 build path is pending native GPU qualification.
GPU access is required for the isolated wheel import check.

  --build-dir DIR    New, empty directory for wheels, source, builds and logs
  --base-image REF   Pullable native manylinux_2_34 base image (tag or digest)
  --jobs N           Build parallelism (default: 8)
  --cuda-archs LIST  CUDA architectures (default: '80;90-real;100-real;120-real')
  -h, --help         Show this help

Uses tracked working files and the builder scripts, including local edits.
Does not modify the checkout, publish wheels, or upload artifacts.
EOF
}
die() { echo "ERROR: $*" >&2; exit 1; }
value() { [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 requires a value"; }
while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir) value "$@"; OUTPUT="$2"; shift 2 ;;
        --base-image) value "$@"; BASE_IMAGE="$2"; shift 2 ;;
        --jobs) value "$@"; JOBS="$2"; shift 2 ;;
        --cuda-archs) value "$@"; CUDA_ARCHS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1" ;;
    esac
done
[[ -z $(git -C "$REPO" rev-parse --show-prefix) && -f "$REPO/aerial-sdk-version" ]] ||
    die "Expected an Aerial SDK Git checkout"
[[ $(uname -s) == Linux ]] || die "Linux host required"
case "$(uname -m)" in
    x86_64)
        ARCH=x86_64
        CUDA_REPO_ARCH=x86_64
        DOCKER_ARCH=amd64
        DEFAULT_BASE_DIGEST=4445b04a60fceea54903816d223af9af5b89b0548e8605a1b7e349527c88c3e4
        ;;
    aarch64)
        ARCH=aarch64
        CUDA_REPO_ARCH=sbsa
        DOCKER_ARCH=arm64
        DEFAULT_BASE_DIGEST=0cbadf5620dce87bd811860a3bf5c7fea1b641f1c869bf75a6178e0fa2c1cbd6
        ;;
    *) die "Unsupported CPU architecture: $(uname -m)" ;;
esac
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive integer"
[[ "$CUDA_ARCHS" =~ ^[0-9]+(-real|-virtual)?(\;[0-9]+(-real|-virtual)?)*$ ]] || die "Invalid CUDA architecture list"
for command in docker git tar realpath; do command -v "$command" >/dev/null || die "Missing $command"; done
OUTPUT="${OUTPUT:-$REPO/pyaerial/dist-manylinux-$ARCH-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$OUTPUT"
OUTPUT="$(realpath "$OUTPUT")"
[[ -z $(ls -A "$OUTPUT") ]] || die "Build directory must be empty: $OUTPUT"
[[ "$OUTPUT" != *,* && "$SCRIPT_DIR" != *,* ]] || die "Docker mount paths cannot contain commas"
git -C "$REPO" rev-parse HEAD > "$OUTPUT/source-commit.txt"
git -C "$REPO" diff HEAD --binary > "$OUTPUT/source-changes.patch"
git -C "$REPO" ls-files -z -- CMakeLists.txt aerial-sdk-version cmake cuPHY aerial_common pyaerial simulators/channels/gpu3GPPChan |
    while IFS= read -r -d '' path; do
        if [[ -e "$REPO/$path" || -L "$REPO/$path" ]]; then
            printf '%s\0' "$path"
        fi
    done | tar -C "$REPO" --null -T - -cf "$OUTPUT/source.tar"
cp "$SCRIPT_DIR/manylinux/run.sh" "$OUTPUT/run.sh"
cp "$SCRIPT_DIR/manylinux/check_runtime.sh" "$OUTPUT/check_runtime.sh"
sha256sum "$OUTPUT/source.tar" > "$OUTPUT/source-sha256.txt"
mkdir "$OUTPUT/image-context"
cp "$SCRIPT_DIR/manylinux/Dockerfile" "$SCRIPT_DIR/manylinux/install_deps.sh" "$OUTPUT/image-context/"
cp "$SCRIPT_DIR/wheel-tools-requirements.lock" "$OUTPUT/image-context/"
cp "$REPO/cuPHY-CP/container/patches/fmtlog.patch" "$OUTPUT/image-context/"
BASE_IMAGE="${BASE_IMAGE:-quay.io/pypa/manylinux_2_34_${ARCH}@sha256:${DEFAULT_BASE_DIGEST}}"
docker pull --platform "linux/$DOCKER_ARCH" "$BASE_IMAGE"
BASE_ID="$(docker image inspect "$BASE_IMAGE" --format '{{.Id}}')"
docker image inspect "$BASE_ID" --format '{{json .RepoDigests}}' > "$OUTPUT/base-image-digests.json"
BASE_DIGEST="$(docker image inspect "$BASE_ID" --format '{{index .RepoDigests 0}}')"
[[ $(docker image inspect "$BASE_ID" --format '{{.Architecture}}') == "$DOCKER_ARCH" ]] || die "Base image must match host architecture"
docker build --platform "linux/$DOCKER_ARCH" --iidfile "$OUTPUT/builder-image.txt" \
    --build-arg "BASE_IMAGE=$BASE_DIGEST" --build-arg "CUDA_REPO_ARCH=$CUDA_REPO_ARCH" \
    --build-arg "JOBS=$JOBS" \
    "$OUTPUT/image-context" 2>&1 | tee "$OUTPUT/image-build.log"
BUILDER_ID=$(<"$OUTPUT/builder-image.txt")
cleanup() {
    local status=$?
    trap - EXIT INT TERM
    for cidfile in "$OUTPUT/builder.cid" "$OUTPUT/runtime.cid"; do
        if [[ -s "$cidfile" ]]; then
            docker stop "$(<"$cidfile")" >/dev/null 2>&1 || true
            docker rm --force "$(<"$cidfile")" >/dev/null 2>&1 || true
        fi
    done
    docker run --rm --mount "type=bind,src=$OUTPUT,dst=/output" "$BASE_ID" \
        chown -R "$(id -u):$(id -g)" /output || true
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
run_container() {
    local cidfile="$1" log="$2"
    shift 2
    docker create --init --cidfile "$cidfile" --gpus all \
        --mount "type=bind,src=$OUTPUT,dst=/output" "$@" >/dev/null
    # A signal can interrupt wait immediately. The trap can then stop the owned container.
    docker start --attach "$(<"$cidfile")" 2>&1 | tee "$log" &
    wait "$!"
}
run_container "$OUTPUT/builder.cid" "$OUTPUT/build.log" \
    -e "PYAERIAL_JOBS=$JOBS" -e "PYAERIAL_CUDA_ARCHS=$CUDA_ARCHS" \
    "$BUILDER_ID" bash /output/run.sh
run_container "$OUTPUT/runtime.cid" "$OUTPUT/runtime.log" \
    "$BASE_ID" bash /output/check_runtime.sh
echo "Wheels and validation records: $OUTPUT/dist"
}

main "$@"
