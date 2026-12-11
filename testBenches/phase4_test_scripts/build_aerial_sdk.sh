#!/bin/bash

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

#-----------------------------------------------------------------------------------
#This script is to build Aerial SDK
#The build directory is distinct based on the system architecture (aarch64|x86_64)
#-----------------------------------------------------------------------------------

# Identify SCRIPT_DIR
SCRIPT=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT")

cuBB_SDK=${cuBB_SDK:-$(realpath "$SCRIPT_DIR/../..")}

ARCH=$(uname -m)
TOOLCHAIN_FILE=""

CUDA_ARCHITECTURES=""
DEFAULT_CUDA_ARCHITECTURES="80;90;100;120;121"

valid_tc_files=("bf3" "devkit" "grace-cross" "native" "r750" "x86-64")

# Jenkins discovers Phase4 profiles from this compatibility contract.
# CMakePresets.json remains the source of truth for phase4 build policy.
valid_presets=("perf" "perf_mlchest" "perf_mlbfw" "10_02" "10_04" "10_04_TM" "10_04_low_memory" "10_02_SRS_10_04" "10_04_MLBFW")

show_usage() {
  echo "Usage: $0 [options]"
  echo "Options:"
  echo "  --build_dir <dir>, -b <dir>   Specify the build directory to use."
  echo
  echo "  --toolchain <tc_file>, -t <tc_file>"
  echo "                                Specify the CMake toolchain file, which can be one of:"
  echo "                                ${valid_tc_files[*]}"
  echo
  echo "  --cuda-archs <arch1 arch2...>"
  echo "                                Specify the CUDA architectures"
  echo "                                Examples: --cuda-archs 90"
  echo "                                          --cuda-archs 90 100"
  echo
  echo "  --build-only                  Allows skipping configuration and running only the build phase"
  echo
  echo "  --targets <target1 target2...>"
  echo "                                Specify build targets to pass to cmake --build"
  echo "                                Example: --targets target1 target2"
  echo
  echo "  --preset, -p <profile>        Specify the Phase4 build profile."
  echo "                                ${valid_presets[*]}"
  echo "                                Resolves to phase4-<profile>-\$(uname -m) in CMakePresets.json."
  echo
  echo "  --dry-run, -d                 Display the CMake command without executing it"
  echo
  echo "  -- [cmake_options]            Pass additional options to CMake"
  echo "                                Takes precedence over CMake preset cache variables"
  echo
  echo "  -h, --help                    Show this help message and exit"
  echo
  echo "Default Values:"
  echo "  Build directory: <cuBB_SDK>/build.\$ARCH"
  echo "  Preset: perf"
  echo "  Toolchain preset defaults: grace-cross (for aarch64) or devkit (for x86_64)"
  echo "  CUDA_ARCHITECTURES: \"$DEFAULT_CUDA_ARCHITECTURES\""
  echo "  BUILD_JOBS: Ninja default (nproc); auto-read ACAR_RECOMMENDED_BUILD_JOBS from"
  echo "             job_pool_config.txt when the build was configured with Ninja job pools, or set BUILD_JOBS=<n>."
  echo
  echo "Examples:"
  echo "  $0 --build_dir build --toolchain native --preset perf -- -DCMAKE_BUILD_TYPE=Debug"
  echo "                                Configures a build in 'build' with the native toolchain using the phase4 perf preset and Debug mode."
  echo
  echo "  $0 --build-only --targets my_target1 my_target2"
  echo "                                Builds only the specified targets without reconfiguring."
}

quote_cmd() {
  local arg quoted_arg output=""
  for arg in "$@"; do
    printf -v quoted_arg "%q" "$arg"
    output+="${output:+ }$quoted_arg"
  done
  printf "%s" "$output"
}

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --build_dir|-b)
      if [[ -z "$2" || "$2" == -* ]]; then
        echo "Error: Missing value for --build_dir option"
        show_usage
        exit 1
      fi
      BUILD_DIR="$2"
      shift 2
      ;;
    --toolchain|-t)
      if [[ -n "$2" && ! "$2" =~ ^- ]]; then
        TOOLCHAIN_FILE="$cuBB_SDK/cuPHY/cmake/toolchains/$2"
        if [[ ! " ${valid_tc_files[*]} " =~ $2 ]]; then
            echo "Error: Invalid toolchain '$2'. Please provide one of the following: ${valid_tc_files[*]}"
            exit 1
        fi
        shift 2
      else
        echo "Error: --toolchain requires a non-empty argument."
        show_usage
        exit 1
      fi
      ;;
    --cuda-archs)
      shift
      while [[ $# -gt 0 && ! "$1" =~ ^- ]]; do
        CUDA_ARCHITECTURES+="$1;"
        shift
      done
      CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES%;}" # remove trailing semicolon from the end of the string
      if [[ -z "$CUDA_ARCHITECTURES" ]]; then
        echo "Error: --cuda-archs requires at least one architecture"
        show_usage
        exit 1
      fi
      ;;
    --build-only)
      BUILD_ONLY=1
      shift
      ;;
    --targets)
      shift
      BUILD_TARGETS=()
      while [[ $# -gt 0 && ! "$1" =~ ^- ]]; do
        BUILD_TARGETS+=("$1")
        shift
      done
      if [[ ${#BUILD_TARGETS[@]} -eq 0 ]]; then
        echo "Error: --targets requires at least one target"
        show_usage
        exit 1
      fi
      ;;
    --preset|-p)
      if [[ -n "$2" && ! "$2" =~ ^- ]]; then
        PRESET="$2"
        shift 2
      else
        echo "Error: --preset requires a non-empty argument."
        show_usage
        exit 1
      fi
      ;;
    --dry-run|-d)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      show_usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      echo "Unknown option: $1"
      show_usage
      exit 1
      ;;
  esac
done

# Capture additional CMake options
extra_cmake_options=("$@")

# Set default values
BUILD_ONLY=${BUILD_ONLY:-0}
PRESET=${PRESET:-perf}
CMAKE_PRESET="phase4-${PRESET}-${ARCH}"

if [ ! -f "/.dockerenv" ]; then
  echo "You need to run this script inside the container"
  echo "Please run the following command to build the SDK:"
  echo " ./cuPHY-CP/container/run_aerial.sh"
  echo "  and then run this script"
  echo "  testBenches/phase4_test_scripts/build_aerial_sdk.sh"
  exit 1
fi

if ! cmake -S "$cuBB_SDK" --list-presets 2>/dev/null | grep -Fq "\"$CMAKE_PRESET\""; then
  echo "Error: Unknown CMake preset '$CMAKE_PRESET'."
  exit 1
fi

# Initialize BUILD_DIR if not set via argument
if [[ -z "$BUILD_DIR" ]]; then
  BUILD_DIR="build.$ARCH"
fi

CMAKE_CONFIGURE_ARGS=(-S "$cuBB_SDK" --preset "$CMAKE_PRESET" -B "$BUILD_DIR" --log-level=debug)
if [[ -n "$TOOLCHAIN_FILE" ]]; then
  CMAKE_CONFIGURE_ARGS+=("-DCMAKE_TOOLCHAIN_FILE=$TOOLCHAIN_FILE")
fi
if [[ -n "$CUDA_ARCHITECTURES" ]]; then
  CMAKE_CONFIGURE_ARGS+=("-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES")
fi
if [[ ${#extra_cmake_options[@]} -gt 0 ]]; then
  CMAKE_CONFIGURE_ARGS+=("${extra_cmake_options[@]}")
fi
CONFIGURE_CMD=$(quote_cmd cmake "${CMAKE_CONFIGURE_ARGS[@]}")

rt_wrapper() {
    local uid gid
    uid=$(id -u)
    gid=$(id -g)

    sudo -E chrt -r 30 taskset --cpu-list "$(cat /sys/devices/system/cpu/isolated)" \
        setpriv --reuid "$uid" --regid "$gid" --init-groups env PATH=$PATH LD_LIBRARY_PATH=$LD_LIBRARY_PATH "$@" || "$@"
}

prepare_build_command() {
  BUILD_ARGS=(cmake --build "$BUILD_DIR")
  if [[ -n "${BUILD_TARGETS:-}" && ${#BUILD_TARGETS[@]} -gt 0 ]]; then
    BUILD_ARGS+=(--target "${BUILD_TARGETS[@]}")
  fi
  # If BUILD_JOBS is set explicitly, honor it. Otherwise use the recommendation
  # produced by the completed configure, or fall back to Ninja's default.
  if [[ -n "${BUILD_JOBS:-}" ]]; then
    if ! [[ "${BUILD_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
      echo "Error: BUILD_JOBS must be a positive integer, got '${BUILD_JOBS}'." >&2
      exit 1
    fi
    BUILD_ARGS+=(--parallel "$BUILD_JOBS")
  elif [[ -f "${BUILD_DIR}/job_pool_config.txt" ]]; then
    _rec=$(awk -F= '/^ACAR_RECOMMENDED_BUILD_JOBS=/{print $2}' "${BUILD_DIR}/job_pool_config.txt")
    if [[ -n "${_rec:-}" ]]; then
      if ! [[ "${_rec}" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: invalid ACAR_RECOMMENDED_BUILD_JOBS in ${BUILD_DIR}/job_pool_config.txt: '${_rec}'." >&2
        exit 1
      fi
      BUILD_ARGS+=(--parallel "${_rec}")
    else
      BUILD_ARGS+=(--parallel)
    fi
  else
    BUILD_ARGS+=(--parallel)
  fi
  BUILD_CMD="rt_wrapper $(quote_cmd "${BUILD_ARGS[@]}")"
}


# Pre-configure sanity check of the build path.  CMake's first configure step
# (mkdir of CMakeFiles/pkgRedirects) fails with a cryptic
# "Unable to (re)create the private pkgRedirects directory" error when the
# build dir or the source checkout is not usable by the current user
# (root-owned leftovers, foreign-uid ownership, non-directory entries).
# Exits with an actionable message; auto-heals stale leaf artifacts.
check_build_path() {
  local p
  # An ancestor path existing as a non-directory (regular file, dangling
  # symlink - e.g. a --build_dir typo, or a stray CMakeFiles file) fails
  # CMake's mkdir with ENOTDIR and would otherwise be misreported below.
  for p in "${BUILD_DIR}" "${BUILD_DIR}/CMakeFiles"; do
    if [[ ( -e "$p" || -L "$p" ) && ! -d "$p" ]]; then
      echo "Error: '$p' exists but is not a directory."
      echo "  Fix: rm -f '$p' (or point --build_dir elsewhere)."
      exit 1
    fi
  done
  mkdir -p "${BUILD_DIR}/CMakeFiles" 2>/dev/null
  # Clear any leftover probe entry first: a stale file (e.g. root-owned after
  # an interrupted run under sudo) must not cause a false "not writable" error.
  rm -f "${BUILD_DIR}/CMakeFiles/.writability_probe" 2>/dev/null
  if ! touch "${BUILD_DIR}/CMakeFiles/.writability_probe" 2>/dev/null; then
    echo "Error: Cannot write to '${BUILD_DIR}/CMakeFiles' - build path not writable."
    echo "  Source checkout owner: $(stat -c '%U(%u):%G %a' "$cuBB_SDK" 2>/dev/null || echo 'unavailable')"
    echo "  Build dir owner:       $(stat -c '%U(%u):%G %a' "$BUILD_DIR" 2>/dev/null || echo 'does not exist (parent unwritable?)')"
    echo "  Current user:          $(id -un)($(id -u):$(id -g))"
    echo "  Fix: sudo chown -R $(id -u):$(id -g) \"${BUILD_DIR}\" \"${cuBB_SDK}\" (or align your uid with the owner(s))."
    exit 1
  fi
  rm -f "${BUILD_DIR}/CMakeFiles/.writability_probe"
  # CMake also recreates CMakeFiles/pkgRedirects on every configure and fails
  # with the same cryptic error if it exists as something other than a directory.
  if [[ ( -e "${BUILD_DIR}/CMakeFiles/pkgRedirects" || -L "${BUILD_DIR}/CMakeFiles/pkgRedirects" ) && ! -d "${BUILD_DIR}/CMakeFiles/pkgRedirects" ]]; then
    # Stale non-directory entry at a path CMake must recreate.  Remove it: the
    # writability probe above already established this user can write to CMakeFiles.
    if ! rm -f "${BUILD_DIR}/CMakeFiles/pkgRedirects"; then
      echo "Error: Cannot remove stale non-directory '${BUILD_DIR}/CMakeFiles/pkgRedirects'."
      echo "  Fix: rm -f '${BUILD_DIR}/CMakeFiles/pkgRedirects' (or remove it with appropriate privileges)."
      exit 1
    fi
    echo "Warning: removed stale non-directory entry '${BUILD_DIR}/CMakeFiles/pkgRedirects'."
  fi
}

if [[ -z "${DRY_RUN:-}" || "$DRY_RUN" != "1" ]]; then

  check_build_path
  # Detect and clear a stale CMakeCache.  This check runs even in --build-only
  # mode because cmake --build invokes Ninja, which automatically tries to
  # re-run cmake when build.ninja is stale.  If the cache references a source
  # path that no longer exists (e.g. a Docker image built by a CI agent at
  # /home/jenkins/...) that automatic re-run fails fatally.  When a stale
  # cache is found in --build-only mode we fall back to a full configure+build
  # so cmake can regenerate build.ninja against the current source directory. 
  if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    cached_src=$(grep "^CMAKE_HOME_DIRECTORY:INTERNAL=" "${BUILD_DIR}/CMakeCache.txt" \
                 | sed 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//')
    current_src="$(realpath "$cuBB_SDK")"
    if [[ "${cached_src}" != "${current_src}" ]]; then
      echo "Stale CMakeCache detected."
      echo "  Cache was built at: ${cached_src}"
      echo "  Current source dir: ${current_src}"
      echo "  Clearing ${BUILD_DIR}/CMakeCache.txt and CMakeFiles/ for a clean reconfigure..."
      rm -f  "${BUILD_DIR}/CMakeCache.txt"
      rm -rf "${BUILD_DIR}/CMakeFiles"
      if [[ "$BUILD_ONLY" == "1" ]]; then
        echo "  --build-only cannot be honoured with a stale cache; falling back to configure+build."
        BUILD_ONLY=0
      fi
    fi
  fi

  if [[ "$BUILD_ONLY" != "1" ]]; then
    if ! eval "$CONFIGURE_CMD"; then
      echo "Error: Configure failed."
      exit 1
    fi
  fi

  # Configure writes job_pool_config.txt, so resolve build parallelism only now.
  prepare_build_command
  if ! eval "$BUILD_CMD"; then
    echo "Error: Build failed."
    exit 1
  fi
  echo "Build completed successfully."
else
  prepare_build_command
  echo "Dry run:"
  if [[ "$BUILD_ONLY" != "1" ]]; then
    echo "$CONFIGURE_CMD"
  fi
  echo "$BUILD_CMD"
fi
