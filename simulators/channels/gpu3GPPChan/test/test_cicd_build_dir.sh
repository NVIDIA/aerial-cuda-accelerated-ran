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

# Hermetic regression test for --build-dir resolution in the parameter sweep.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="$SCRIPT_DIR/run_param_sweep.sh"
TEST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/gpu3gppchan-build-dir-test.XXXXXX")"
trap 'rm -rf -- "$TEST_TMP"' EXIT

FAKE_BIN="$TEST_TMP/bin"
FAKE_PYTHON="$FAKE_BIN/python"
FAKE_CMAKE="$FAKE_BIN/cmake"
CM_LOG="$TEST_TMP/cmake.log"
RUN_LOG="$TEST_TMP/run.log"
mkdir -p "$FAKE_BIN"

cat > "$FAKE_PYTHON" <<'EOF'
#!/bin/bash
if [[ "$1" == "-c" ]]; then
    exit 0
fi
out=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) out="$2"; shift 2 ;;
        *) shift ;;
    esac
done
mkdir -p "$out"
config="$out/baseline_s0.yaml"
printf 'n_site: 1\nscenario: UMa\n' > "$config"
printf 'baseline_s0\t%s\tbaseline\n' "$config"
EOF

cat > "$FAKE_CMAKE" <<'EOF'
#!/bin/bash
printf '%s\n' "$*" >> "$GPU3GPPCHAN_TEST_CMAKE_LOG"
EOF
chmod +x "$FAKE_PYTHON" "$FAKE_CMAKE"

make_fake_build() {
    local build_dir="$1"

    mkdir -p "$build_dir/examples/sls_chan"
    : > "$build_dir/CMakeCache.txt"
    cat > "$build_dir/examples/sls_chan/sls_chan_ex" <<'EOF'
#!/bin/bash
printf '%s\n' "$0" >> "$GPU3GPPCHAN_TEST_RUN_LOG"
EOF
    chmod +x "$build_dir/examples/sls_chan/sls_chan_ex"
}

run_sweep() {
    local runtime="$1"
    local build_dir="$2"
    local output_dir="$3"

    env \
        GPU3GPPCHAN_RUNTIME="$runtime" \
        GPU3GPPCHAN_TEST_CMAKE_LOG="$CM_LOG" \
        GPU3GPPCHAN_TEST_RUN_LOG="$RUN_LOG" \
        PYTHON_BIN="$FAKE_PYTHON" \
        PATH="$FAKE_BIN:/usr/bin:/bin" \
        bash "$RUNNER" --build-dir "$build_dir" --output-dir "$output_dir" \
            --case baseline_s0 --tool none
}

host_build="$TEST_TMP/host-build"
make_fake_build "$host_build"
(
    cd "$TEST_TMP"
    run_sweep host host-build "$TEST_TMP/host-results"
)
grep -Fx -- "--build $host_build --target sls_chan_ex" "$CM_LOG"
grep -Fx "$host_build/examples/sls_chan/sls_chan_ex" "$RUN_LOG"

: > "$CM_LOG"
container_root="$TEST_TMP/container-sdk-build"
container_component="$container_root/simulators/channels/gpu3GPPChan"
mkdir -p "$container_component/examples/sls_chan"
: > "$container_root/CMakeCache.txt"
cp "$host_build/examples/sls_chan/sls_chan_ex" "$container_component/examples/sls_chan/sls_chan_ex"
run_sweep container "$container_component" "$TEST_TMP/container-results"
grep -Fx -- "--build $container_root --target sls_chan_ex" "$CM_LOG"
grep -Fx "$container_component/examples/sls_chan/sls_chan_ex" "$RUN_LOG"

echo "gpu3gppchan CICD build-directory resolution: PASS"
