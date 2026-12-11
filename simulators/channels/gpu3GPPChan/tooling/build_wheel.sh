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

# ==============================================================================
# gpu3gppchan multi-Python wheel builder
#
# Uses `uv build --python X.Y` to build one wheel per Python version.
# uv installs the interpreter automatically if it is not already cached.
# If uv is unavailable, falls back to python3.X on PATH.
#
# CUDA architectures (semicolon-separated CMAKE_CUDA_ARCHITECTURES values):
#   80  – Ampere       (A100, A30)
#   86  – Ampere       (RTX 3000, A10, A40)
#   89  – Ada Lovelace (L4, L40, RTX 4000)
#   90  – Hopper       (H100, H200)
#   100 – Blackwell (SM 10.0)
#   120 – Blackwell (SM 12.0)
#   121 – Blackwell (SM 12.1, GB10 / DGX Spark)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DIST_DIR="${REPO_ROOT}/dist"

CUDA_ARCHS="${GPU3GPPCHAN_CUDA_ARCHS:-80;86;89;90;100;120;121}"
PYTHON_VERSIONS=("3.12" "3.14t")
RUN_SMOKE=1
CLEAN=0
REPAIR=1
REPAIR_DIR=""
BUILD_TAG=""
ABI3=1
GPU=""

case "$(uname -m)" in
    x86_64|amd64) HOST_WHEEL_ARCH="x86_64" ;;
    aarch64|arm64) HOST_WHEEL_ARCH="aarch64" ;;
    *)
        echo "Unsupported wheel architecture: $(uname -m)" >&2
        exit 1
        ;;
esac

# Target manylinux platform tag for auditwheel repair. In auto mode auditwheel
# selects the oldest policy compatible with the wheel's versioned symbols.
# Producing a wheel for an explicitly older policy still requires compiling in
# a build environment whose toolchain and system libraries meet that policy.
PLAT="${GPU3GPPCHAN_MANYLINUX_PLAT:-auto}"

# CUDA libraries that are shipped as PyPI runtime dependencies
# (nvidia-cuda-runtime -> libcudart.so.13, nvidia-curand -> libcurand.so.10,
# nvidia-cufft -> libcufft.so.12)
# or are host-provided (the driver, libcuda.so.1). These are excluded from
# auditwheel vendoring so wheels stay small and share the CUDA stack via pip.
CUDA_EXCLUDES=("libcudart.so.13" "libcurand.so.10" "libcufft.so.12" "libcuda.so.1")

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
log()  { echo -e "${GREEN}[gpu3gppchan]${NC} $*"; }
warn() { echo -e "${YELLOW}[gpu3gppchan WARN]${NC} $*"; }

absolute_path() {
    local path="$1"
    local parent

    [[ -n "$path" ]] || { echo "output path must not be empty" >&2; exit 1; }
    parent="$(dirname "$path")"
    parent="$(cd "$parent" && pwd -P)" || {
        echo "cannot resolve parent directory for: $path" >&2
        exit 1
    }
    printf '%s/%s\n' "$parent" "$(basename "$path")"
}

require_safe_clean_directory() {
    local path="$1"

    case "$path" in
        /|"$REPO_ROOT"|"$SCRIPT_DIR")
            echo "refusing to clean unsafe directory: $path" >&2
            exit 1
            ;;
    esac
}

resolve_python_bin() {
    local python_version="$1"
    local base="${python_version%t}"
    local major
    local minor

    IFS='.' read -r major minor _ <<< "$base"
    if command -v "python${python_version}" &>/dev/null; then
        printf 'python%s\n' "$python_version"
    elif [[ "$python_version" != *t ]] && command -v "python${major}.${minor}" &>/dev/null; then
        printf 'python%s.%s\n' "$major" "$minor"
    else
        return 1
    fi
}

create_smoke_venv() {
    local python_version="$1"
    local venv_dir="$2"
    local python_bin

    if command -v uv &>/dev/null; then
        if uv venv --python "${python_version}" "${venv_dir}"; then
            return 0
        fi
    elif python_bin="$(resolve_python_bin "${python_version}")"; then
        if "${python_bin}" -m venv "${venv_dir}"; then
            return 0
        fi
    else
        warn "Skipping smoke test for Python ${python_version}: uv and python${python_version} are unavailable"
    fi
    if [[ "${GPU3GPPCHAN_REQUIRE_GPU:-0}" == 1 ]]; then
        echo "Cannot create required smoke-test environment for Python ${python_version}" >&2
        exit 1
    fi
    return 1
}

install_smoke_package() {
    local venv_dir="$1"
    shift

    if command -v uv &>/dev/null; then
        uv pip install --python "${venv_dir}" --quiet "$@"
    else
        "${venv_dir}/bin/python" -m pip install --quiet "$@"
    fi
}

run_smoke_python() {
    local venv_dir="$1"
    shift

    # Installed wheels must resolve their pip dependencies without build paths.
    env -u LD_LIBRARY_PATH -u PYTHONPATH "${venv_dir}/bin/python" "$@"
}

require_smoke_gpu() {
    local venv_dir="$1"

    [[ "${GPU3GPPCHAN_REQUIRE_GPU:-0}" == 1 ]] || return 0
    run_smoke_python "$venv_dir" - <<'PY'
import cupy

if cupy.cuda.runtime.getDeviceCount() < 1:
    raise RuntimeError("Container smoke tests require a visible CUDA device; use --no-smoke to opt out")
with cupy.cuda.Device(0):
    result = cupy.arange(4, dtype=cupy.int32) + 1
    cupy.cuda.get_current_stream().synchronize()
    if result.tolist() != [1, 2, 3, 4]:
        raise RuntimeError("GPU smoke preflight returned an unexpected result")
print("GPU smoke preflight passed")
PY
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Build pip-installable gpu3gppchan wheels for Python 3.12 (abi3) and 3.14t by default.
Requires uv (https://docs.astral.sh/uv/); falls back to python3.X on PATH.

Wheels are repaired with auditwheel into a manylinux-compliant,
PyPI-uploadable form (CUDA runtime libs excluded; provided via the
nvidia-cuda-runtime / nvidia-curand pip dependencies instead).

Options:
  --clean                  Remove output directory before building
  --no-smoke               Skip the import smoke-test
  --no-repair              Skip the auditwheel manylinux repair step
  --abi3 / --no-abi3       Merge non-FT >=3.12 into one cp312-abi3 wheel
                           (default: --abi3). --no-abi3 builds one wheel per
                           version.
  --plat TAG               manylinux platform tag for auditwheel repair
                           (default: ${PLAT})
  --out-dir DIR            Output directory for final wheels (default: dist/)
  --repair-dir DIR         Output directory for repaired manylinux wheels
                           (default: <out-dir>)
  --cuda-archs ARCHS       Semicolon-separated CUDA arch list
                           (default: ${CUDA_ARCHS})
  --gpu INDEX|UUID|all     Override CUDA_VISIBLE_DEVICES for smoke tests
  --python-versions VERS   Space- or comma-separated versions to build
                           (default: ${PYTHON_VERSIONS[*]})
  --build-tag TAG          Optional wheel build tag (must start with a digit)
  -h, --help               Show this help message

Environment:
  GPU3GPPCHAN_CUDA_ARCHS    Override default CUDA architectures
  GPU3GPPCHAN_MANYLINUX_PLAT  Override default manylinux platform tag
  CUDA_VISIBLE_DEVICES      CUDA devices used when --gpu is omitted
  CUDA_DEVICE_ORDER         CUDA enumeration order (default: PCI_BUS_ID)
EOF
}

require_option_value() {
    if [[ $# -lt 2 ]] || [[ $2 == -* ]]; then
        echo "ERROR: $1 requires a value" >&2
        usage >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean)           CLEAN=1; shift ;;
        --no-smoke)        RUN_SMOKE=0; shift ;;
        --no-repair)       REPAIR=0; shift ;;
        --abi3)            ABI3=1; shift ;;
        --no-abi3)         ABI3=0; shift ;;
        --plat)            require_option_value "$@"; PLAT="$2"; shift 2 ;;
        --repair-dir)      require_option_value "$@"; REPAIR_DIR="$2"; shift 2 ;;
        --out-dir)         require_option_value "$@"; DIST_DIR="$2"; shift 2 ;;
        --cuda-archs)      require_option_value "$@"; CUDA_ARCHS="$2"; shift 2 ;;
        --gpu)
            require_option_value "$@"
            [[ "$2" == all || "$2" =~ ^[0-9]+$ || "$2" =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || {
                echo "--gpu must be a single GPU index, GPU UUID, or all" >&2; exit 1;
            }
            GPU="$2"; shift 2 ;;
        --python-versions) require_option_value "$@"; IFS=', ' read -ra PYTHON_VERSIONS <<< "$2"; shift 2 ;;
        --build-tag)       require_option_value "$@"; BUILD_TAG="$2"; shift 2 ;;
        -h|--help)         usage; exit 0 ;;
        *)                 echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ "$GPU" == all ]]; then
    unset CUDA_VISIBLE_DEVICES
elif [[ -n "$GPU" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
fi
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"

mkdir -p -- "$(dirname "$DIST_DIR")"
DIST_DIR="$(absolute_path "$DIST_DIR")"

if [[ "${CLEAN}" -eq 1 ]]; then
    require_safe_clean_directory "$DIST_DIR"
    log "Cleaning ${DIST_DIR}"
    rm -rf -- "${DIST_DIR}"
fi
mkdir -p "${DIST_DIR}"

REPAIR_DIR="${REPAIR_DIR:-${DIST_DIR}}"
RAW_DIR="${DIST_DIR}"
if [[ "${REPAIR}" -eq 1 ]]; then
    RAW_DIR="${DIST_DIR}-raw"
    [[ "${RAW_DIR}" != "${REPAIR_DIR}" ]] || { echo "Raw and repaired directories must differ" >&2; exit 1; }
    if [[ "${CLEAN}" -eq 1 ]]; then
        require_safe_clean_directory "$RAW_DIR"
        rm -rf -- "$RAW_DIR"
    fi
    mkdir -p "$RAW_DIR"
fi
mkdir -p -- "$(dirname "$REPAIR_DIR")"
REPAIR_DIR="$(absolute_path "$REPAIR_DIR")"
if [[ "${REPAIR}" -eq 1 ]]; then
    [[ "${RAW_DIR}" != "${REPAIR_DIR}" ]] || {
        echo "Raw and repaired directories must differ" >&2
        exit 1
    }
    if [[ "${CLEAN}" -eq 1 ]]; then
        require_safe_clean_directory "$REPAIR_DIR"
        rm -rf -- "${REPAIR_DIR}"
    fi
    mkdir -p "${REPAIR_DIR}"
fi

export GPU3GPPCHAN_CUDA_ARCHS="${CUDA_ARCHS}"

log "CUDA architectures : ${CUDA_ARCHS}"
log "Python versions    : ${PYTHON_VERSIONS[*]}"
if [[ -n "${BUILD_TAG}" ]]; then
    log "Wheel build tag   : ${BUILD_TAG}"
fi
if [[ "${REPAIR}" -eq 1 ]]; then
    log "manylinux repair   : ${PLAT} -> ${REPAIR_DIR}"
    log "CUDA excludes      : ${CUDA_EXCLUDES[*]}"
fi
echo ""

WHEEL_TAGGER=()
if [[ -n "${BUILD_TAG}" ]]; then
    if command -v wheel &>/dev/null; then
        WHEEL_TAGGER=(wheel)
    elif command -v uvx &>/dev/null; then
        WHEEL_TAGGER=(uvx --from wheel wheel)
    else
        echo "A wheel CLI or uvx is required when --build-tag is set" >&2
        exit 1
    fi
fi

BUILT_WHEELS=()
BUILT_PYVERS=()
SKIPPED=()

# ── Partition requested versions into build specs ────────────────────────────
# abi3 spec: one wheel (built with the lowest non-FT >=3.12 version) that covers
# every non-FT >=3.12 interpreter. versioned specs: one wheel each (< 3.12 and
# all free-threaded builds, which cannot use the stable ABI).
ABI3_VERSIONS=()
VERSIONED_VERSIONS=()
for pyver in "${PYTHON_VERSIONS[@]}"; do
    base="${pyver%t}"
    if [[ ! "$pyver" =~ ^([0-9]+)\.([0-9]+)(\.[0-9]+)?t?$ ]]; then
        echo "Invalid Python version: $pyver (expected e.g. 3.12, 3.12.12, or 3.14t)" >&2
        exit 1
    fi
    major="${BASH_REMATCH[1]}"
    minor="${BASH_REMATCH[2]}"
    if [[ "${ABI3}" -eq 1 && "${pyver}" != *t \
          && "${major}" -eq 3 && "${minor}" -ge 12 ]]; then
        ABI3_VERSIONS+=("${pyver}")
    else
        VERSIONED_VERSIONS+=("${pyver}")
    fi
done

SPEC_BUILDVER=(); SPEC_PYTAG=(); SPEC_ABITAG=(); SPEC_LIMITED=(); SPEC_SMOKEVERS=()
if [[ ${#ABI3_VERSIONS[@]} -gt 0 ]]; then
    minver="$(printf '%s\n' "${ABI3_VERSIONS[@]}" | sort -V | head -n1)"
    IFS='.' read -r mintag_major mintag_minor _ <<< "${minver%t}"
    mintag="cp${mintag_major}${mintag_minor}"
    SPEC_BUILDVER+=("${minver}")
    SPEC_PYTAG+=("${mintag}")
    SPEC_ABITAG+=("abi3")
    SPEC_LIMITED+=("${mintag}")
    SPEC_SMOKEVERS+=("${ABI3_VERSIONS[*]}")
fi
for pyver in "${VERSIONED_VERSIONS[@]}"; do
    base="${pyver%t}"
    IFS='.' read -r tag_major tag_minor _ <<< "$base"
    tag="cp${tag_major}${tag_minor}"
    abit="${tag}"
    [[ "${pyver}" == *t ]] && abit="${tag}t"
    SPEC_BUILDVER+=("${pyver}")
    SPEC_PYTAG+=("${tag}")
    SPEC_ABITAG+=("${abit}")
    SPEC_LIMITED+=("")
    SPEC_SMOKEVERS+=("${pyver}")
done

for i in "${!SPEC_BUILDVER[@]}"; do
    buildver="${SPEC_BUILDVER[$i]}"
    pytag="${SPEC_PYTAG[$i]}"
    abitag="${SPEC_ABITAG[$i]}"
    limited="${SPEC_LIMITED[$i]}"
    log "── Building ${pytag}-${abitag} (interpreter ${buildver}) ──────────"

    if [[ -n "${limited}" ]]; then
        export GPU3GPPCHAN_LIMITED_API="${limited}"
    else
        unset GPU3GPPCHAN_LIMITED_API 2>/dev/null || true
    fi

    if command -v uv &>/dev/null; then
        uv build --python "${buildver}" --wheel --out-dir "${RAW_DIR}" "${REPO_ROOT}/python"
    elif python_bin="$(resolve_python_bin "${buildver}")"; then
        warn "uv not found; using ${python_bin} directly (deps must be pre-installed)"
        "${python_bin}" -m build --wheel --outdir "${RAW_DIR}" "${REPO_ROOT}/python"
    else
        warn "Skipping ${pytag}-${abitag}: uv not available and python${buildver} not on PATH"
        # Record every version this spec would have covered (the abi3 spec covers
        # the whole non-FT >=3.12 set), not just the build interpreter.
        SKIPPED+=(${SPEC_SMOKEVERS[$i]})
        unset GPU3GPPCHAN_LIMITED_API 2>/dev/null || true
        echo ""
        continue
    fi
    unset GPU3GPPCHAN_LIMITED_API 2>/dev/null || true

    WHEEL="$(ls -t "${RAW_DIR}"/gpu3gppchan-*-"${pytag}"-"${abitag}"-*.whl 2>/dev/null | head -n 1 || true)"
    if [[ -z "${WHEEL}" ]]; then
        echo "Could not locate wheel for ${pytag}-${abitag}" >&2
        exit 1
    fi

    if [[ -n "${BUILD_TAG}" ]]; then
        TAGGED_NAME="$("${WHEEL_TAGGER[@]}" tags --build "${BUILD_TAG}" --remove "${WHEEL}")"
        WHEEL="$(dirname "${WHEEL}")/$(basename "${TAGGED_NAME}")"
    fi

    log "  Built: $(basename "${WHEEL}")"
    BUILT_WHEELS+=("${WHEEL}")
    BUILT_PYVERS+=("${SPEC_SMOKEVERS[$i]}")

    if [[ "${RUN_SMOKE}" -eq 1 && "${REPAIR}" -eq 0 ]]; then
        for sv in ${SPEC_SMOKEVERS[$i]}; do
            SMOKE_VENV="$(mktemp -d "/tmp/gpu3gppchan-smoke-${sv}.XXXXXX")"
            log "  Smoke-testing ${abitag} wheel on Python ${sv} in ${SMOKE_VENV}"
            if ! create_smoke_venv "${sv}" "${SMOKE_VENV}"; then
                rm -rf "${SMOKE_VENV}"
                continue
            fi
            install_smoke_package "${SMOKE_VENV}" "${WHEEL}"
            require_smoke_gpu "${SMOKE_VENV}"
            run_smoke_python "${SMOKE_VENV}" "${REPO_ROOT}/tooling/use_python_wheel.py"
            rm -rf "${SMOKE_VENV}"
        done
    fi

    echo ""
done

if [[ ${#BUILT_WHEELS[@]} -eq 0 ]]; then
    echo "No wheels were built; install uv or provide the requested Python interpreter(s)." >&2
    exit 1
fi

# ── auditwheel repair → manylinux ──────────────────────────────────────────────
# Bundle non-CUDA third-party libs (e.g. libhdf5_serial) into the wheel while
# leaving the CUDA runtime (libcudart/libcurand) and the driver (libcuda)
# external — those are satisfied by the nvidia-* pip dependencies / the host.
REPAIRED_WHEELS=()
if [[ "${REPAIR}" -eq 1 && ${#BUILT_WHEELS[@]} -gt 0 ]]; then
    log "── auditwheel repair (${PLAT}) ──────────────────────────────"

    EXCLUDE_ARGS=()
    for lib in "${CUDA_EXCLUDES[@]}"; do EXCLUDE_ARGS+=(--exclude "${lib}"); done

    # auditwheel needs the `patchelf` binary on PATH. Prefer a system install
    # if both are present; otherwise run via uvx, pulling patchelf (PyPI ships
    # the binary as a wheel) into the same ephemeral environment.
    if command -v auditwheel &>/dev/null && command -v patchelf &>/dev/null; then
        AUDITWHEEL=(auditwheel)
    elif command -v uvx &>/dev/null; then
        AUDITWHEEL=(uvx --from auditwheel --with patchelf auditwheel)
    else
        AUDITWHEEL=()
    fi

    if [[ ${#AUDITWHEEL[@]} -eq 0 ]]; then
        warn "auditwheel/uvx not found; skipping manylinux repair"
        warn "raw wheels remain in ${RAW_DIR} (tagged linux_${HOST_WHEEL_ARCH}, NOT PyPI-uploadable)"
    else

        for i in "${!BUILT_WHEELS[@]}"; do
            whl="${BUILT_WHEELS[$i]}"
            smokevers="${BUILT_PYVERS[$i]}"
            log "  Repairing $(basename "${whl}")"
            "${AUDITWHEEL[@]}" repair --plat "${PLAT}" "${EXCLUDE_ARGS[@]}" \
                "${whl}" -w "${REPAIR_DIR}"

            # Derive tag (…-<pytag>-<abitag>-<plat>.whl) straight from the source
            # wheel name so abi3 vs version-specific is handled uniformly.
            base_whl="$(basename "${whl}")"
            pytag="$(echo "${base_whl}" | sed -E 's/.*-(cp[0-9]+t?)-([a-z0-9]+)-.*/\1/')"
            abitag="$(echo "${base_whl}" | sed -E 's/.*-(cp[0-9]+t?)-([a-z0-9]+)-.*/\2/')"
            RWHEEL="$(ls -t "${REPAIR_DIR}"/gpu3gppchan-*-"${pytag}"-"${abitag}"-*.whl 2>/dev/null | head -n 1 || true)"
            if [[ -z "${RWHEEL}" ]]; then
                echo "Could not locate repaired wheel for ${pytag}-${abitag}" >&2
                exit 1
            fi
            log "  Repaired: $(basename "${RWHEEL}")"
            REPAIRED_WHEELS+=("${RWHEEL}")

            if [[ "${RUN_SMOKE}" -eq 1 ]]; then
                for sv in ${smokevers}; do
                    SMOKE_VENV="$(mktemp -d "/tmp/gpu3gppchan-smoke-${sv}.XXXXXX")"
                    log "  Smoke-testing repaired ${abitag} wheel on Python ${sv} in ${SMOKE_VENV}"
                    if ! create_smoke_venv "${sv}" "${SMOKE_VENV}"; then
                        rm -rf "${SMOKE_VENV}"
                        continue
                    fi
                    install_smoke_package "${SMOKE_VENV}" "${RWHEEL}"
                    require_smoke_gpu "${SMOKE_VENV}"
                    if install_smoke_package "${SMOKE_VENV}" pytest 2>/dev/null; then
                        run_smoke_python "${SMOKE_VENV}" -m pytest \
                            "${REPO_ROOT}/python/tests/test_wheel_smoke.py" -v
                    else
                        run_smoke_python "${SMOKE_VENV}" "${REPO_ROOT}/tooling/use_python_wheel.py"
                    fi
                    rm -rf "${SMOKE_VENV}"
                done
            fi
            echo ""
        done
    fi
fi

# Remove only this run's raw wheels after all repairs and requested tests pass.
# Failures exit before this point, retaining the raw wheels for diagnosis.
if [[ ${#BUILT_WHEELS[@]} -gt 0 && ${#REPAIRED_WHEELS[@]} -eq ${#BUILT_WHEELS[@]} ]]; then
    rm -- "${BUILT_WHEELS[@]}"
    # Other runs may have left files here; preserve them.
    if [[ -z $(ls -A "$RAW_DIR") ]]; then
        rmdir -- "$RAW_DIR"
    fi
fi

# ── Summary ──────────────────────────────────────────────────────────────────
echo -e "${CYAN}============================================================${NC}"
log "Build complete!"
echo -e "${CYAN}============================================================${NC}"
if [[ ${#REPAIRED_WHEELS[@]} -gt 0 ]]; then
    echo ""
    echo "  manylinux wheels (PyPI-uploadable):"
    for w in "${REPAIRED_WHEELS[@]}"; do
        echo "    ${w}"
    done
    echo ""
    echo "  Install: pip install <manylinux-wheel>"
elif [[ ${#BUILT_WHEELS[@]} -gt 0 ]]; then
    echo ""
    echo "  Wheels:"
    for w in "${BUILT_WHEELS[@]}"; do
        echo "    ${w}"
    done
    echo ""
    echo "  Install: pip install <wheel>"
fi

if [[ ${#SKIPPED[@]} -gt 0 ]]; then
    echo ""
    warn "Skipped: ${SKIPPED[*]}"
    warn "Install uv to have missing interpreters fetched automatically."
fi

echo ""
echo -e "${CYAN}============================================================${NC}"
