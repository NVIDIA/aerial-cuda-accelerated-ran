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

# Ninja job pools that bound build peak memory, with pool depths and the global Ninja
# -j derived from the host's RAM at configure time. The shared model and
# effective-memory selection live in cmake/JobPoolModel.cmake.
#
# Three classes: heavy (channel_eq.cu 10.4 GiB + ch_est.cu 4.3 GiB + ml_bfw_body.cu ~10 GiB, own OBJECT lib; depth 1 default -> they
# serialize, no 14.7 GiB spike; override to 2 iff the modeled budget affords it), cuda (rest of cuphy,
# cuphy_ldpc, cuphydriver, cumac; sized for the ~3.5 GiB next-tier peak), and
# light (all remaining compiles, including host; separate pool when the budget
# permits, otherwise shares cuda). Pools/config are defined from validated MODEL outputs,
# never from raw request knobs.
#
# Request knobs (ACAR_*_POOL_JOBS, ACAR_RECOMMENDED_BUILD_JOBS) default to "AUTO" and STAY "AUTO" in the cache across
# reconfigures (we never FORCE-write numbers into them), so outputs re-derive every configure.  Override
# any with -D.  ACAR_ENABLE_JOB_POOLS=OFF disables everything.

include_guard(GLOBAL)
include(${CMAKE_CURRENT_LIST_DIR}/JobPoolModel.cmake)

option(ACAR_ENABLE_JOB_POOLS "Use Ninja job pools to bound peak compile memory" ON)

# --- tunable budget knobs (MiB / % / count) -----------------------------------
set(ACAR_CUDA_HUGE1_TU_MIB   10400 CACHE STRING "Peak RAM of the largest CUDA TU (MiB): channel_eq.cu")
set(ACAR_CUDA_HUGE2_TU_MIB   10400 CACHE STRING "Peak RAM of the 2nd CUDA TU (MiB): ml_bfw_body.cu")
set(ACAR_CUDA_TU_MIB          3500 CACHE STRING "Peak RAM per cuda-pool slot (MiB): srs tier")
set(ACAR_LIGHT_HOST_TU_MIB    200 CACHE STRING "Peak RAM per light host TU (MiB); NOT arch-scaled (host compiles)")
set(ACAR_POOL_HEADROOM_PCT      25 CACHE STRING "Percent of avail RAM reserved for OS/links/buffers (0..99)")
set(ACAR_CUDA_POOL_SHARE_PCT     80 CACHE STRING "POLICY: percent of post-heavy budget to the cuda pool (rest -> light); default 80")
set(ACAR_CUDA_COMPILE_POOL_JOBS_MAX 0  CACHE STRING "Optional cap on cuda depth (0 = no cap; always validated through the invariant)")
set(ACAR_CUDA_BUDGET_ARCHES        5  CACHE STRING "CUDA arch count the budgets were calibrated for")
# request knobs (AUTO = re-derive every configure; never overwritten in cache)
set(ACAR_EFFECTIVE_MEM_MIB          "AUTO" CACHE STRING "Effective RAM (MiB); AUTO = query host (TOTAL_PHYSICAL min cgroup)")
set(ACAR_HEAVY_COMPILE_POOL_JOBS    "AUTO" CACHE STRING "heavy pool depth request (AUTO = derive; 1 or 2 override)")
set(ACAR_CUDA_COMPILE_POOL_JOBS    "AUTO" CACHE STRING "cuda pool depth request (AUTO = derive; explicit int = cap)")
set(ACAR_RECOMMENDED_BUILD_JOBS "AUTO" CACHE STRING "global Ninja -j request (AUTO = derive; explicit int = cap)")

if(ACAR_ENABLE_JOB_POOLS AND CMAKE_GENERATOR MATCHES "Ninja")

    # Validate cache inputs used before jobpool_model() gets a chance to check
    # its already-scaled arguments. In particular, calibration arches is a
    # divisor below and must never be zero.
    foreach(_budget IN ITEMS
            ACAR_CUDA_HUGE1_TU_MIB
            ACAR_CUDA_HUGE2_TU_MIB
            ACAR_CUDA_TU_MIB
            ACAR_LIGHT_HOST_TU_MIB
            ACAR_CUDA_BUDGET_ARCHES)
        if(NOT "${${_budget}}" MATCHES "^[0-9]+$")
            message(FATAL_ERROR
                "JobPools: ${_budget} must be a positive integer, got '${${_budget}}'")
        elseif(${${_budget}} EQUAL 0)
            message(FATAL_ERROR
                "JobPools: ${_budget} must be a positive integer, got '${${_budget}}'")
        endif()
    endforeach()

    # --- effective memory (stable TOTAL min cgroup; explicit override) ----------------
    jobpool_effective_mem(OVERRIDE_MIB "${ACAR_EFFECTIVE_MEM_MIB}")
    set(_mem_mb ${EFFECTIVE_MEM_MIB})

    # --- core count ----------------------------------------------------------
    set(_nproc 1)
    if(COMMAND cmake_host_system_information)
        cmake_host_system_information(RESULT _nproc QUERY NUMBER_OF_LOGICAL_CORES)
    endif()
    if(NOT _nproc)
        set(_nproc 4)
    endif()

    # --- per-TU budgets: rational per-budget arch scaling ceil(base*N/calib) for CUDA TUs; LIGHT not scaled ---
    set(_arch_count 0)
    if("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "native")
        set(_arch_count 1)
    elseif("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "all")
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES_ALL OR
           "${CMAKE_CUDA_ARCHITECTURES_ALL}" STREQUAL "")
            message(FATAL_ERROR "JobPools: CMake did not provide the CUDA 'all' architecture list")
        endif()
        list(LENGTH CMAKE_CUDA_ARCHITECTURES_ALL _arch_count)
    elseif("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "all-major")
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR OR
           "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}" STREQUAL "")
            message(FATAL_ERROR "JobPools: CMake did not provide the CUDA 'all-major' architecture list")
        endif()
        list(LENGTH CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR _arch_count)
    elseif(CMAKE_CUDA_ARCHITECTURES)
        string(REPLACE ";" " " _al "${CMAKE_CUDA_ARCHITECTURES}")
        separate_arguments(_al UNIX_COMMAND "${_al}")
        list(LENGTH _al _arch_count)
    endif()
    if(_arch_count EQUAL 0)
        set(_arch_count ${ACAR_CUDA_BUDGET_ARCHES})
        message(STATUS "JobPools: CUDA arch count unknown; using calibration count ${_arch_count}")
    endif()
    # clamp UP to the calibration count: fewer-arch fixed overhead does not shrink linearly, so down-scaling would under-reserve.
    if(_arch_count LESS ${ACAR_CUDA_BUDGET_ARCHES})
        set(_arch_count ${ACAR_CUDA_BUDGET_ARCHES})
    endif()
    math(EXPR _H1 "(${ACAR_CUDA_HUGE1_TU_MIB} * ${_arch_count} + ${ACAR_CUDA_BUDGET_ARCHES} - 1) / ${ACAR_CUDA_BUDGET_ARCHES}")
    math(EXPR _H2 "(${ACAR_CUDA_HUGE2_TU_MIB} * ${_arch_count} + ${ACAR_CUDA_BUDGET_ARCHES} - 1) / ${ACAR_CUDA_BUDGET_ARCHES}")
    math(EXPR _S  "(${ACAR_CUDA_TU_MIB}       * ${_arch_count} + ${ACAR_CUDA_BUDGET_ARCHES} - 1) / ${ACAR_CUDA_BUDGET_ARCHES}")
    set(_L  ${ACAR_LIGHT_HOST_TU_MIB})            # host compiles -> NOT arch-scaled
    if(NOT _arch_count EQUAL ${ACAR_CUDA_BUDGET_ARCHES})
        message(STATUS "JobPools: scaling CUDA per-TU budgets by arches=${_arch_count} (calibrated for ${ACAR_CUDA_BUDGET_ARCHES})")
    endif()

    # --- validate explicit overrides as positive integers BEFORE numeric if() expansion ------------
    # (AUTO is a non-numeric sentinel; an explicit value must be >0 so it cannot create Ninja depth 0 or -j0)
    foreach(_ov IN ITEMS ACAR_CUDA_COMPILE_POOL_JOBS ACAR_RECOMMENDED_BUILD_JOBS)
        if(NOT ("${${_ov}}" STREQUAL "AUTO"))
            if(NOT ("${${_ov}}" MATCHES "^[0-9]+$") OR ${${_ov}} EQUAL 0)
                message(FATAL_ERROR "JobPools: ${_ov} must be AUTO or a positive integer, got '${${_ov}}'")
            endif()
        endif()
    endforeach()

    if(NOT ("${ACAR_HEAVY_COMPILE_POOL_JOBS}" STREQUAL "AUTO") AND
       NOT ("${ACAR_HEAVY_COMPILE_POOL_JOBS}" MATCHES "^[12]$"))
        message(FATAL_ERROR "JobPools: ACAR_HEAVY_COMPILE_POOL_JOBS must be AUTO, 1, or 2, got '${ACAR_HEAVY_COMPILE_POOL_JOBS}'")
    endif()

    # --- resolve request overrides -> validated inputs to the model ----------------
    # HEAVY_DEPTH: AUTO => 1 (default); explicit 1 or 2 honored by the model iff affordable (model returns 1 if 2 unaffordable)
    set(_hd_req 1)
    if(NOT ("${ACAR_HEAVY_COMPILE_POOL_JOBS}" STREQUAL "AUTO"))
        set(_hd_req ${ACAR_HEAVY_COMPILE_POOL_JOBS})
    endif()

    # --- run the model (it caps cuda at cores/budget via CUDA_MAX; validates the invariant) ---
    jobpool_model(MEM_MIB ${_mem_mb} CORES ${_nproc} HEADROOM_PCT ${ACAR_POOL_HEADROOM_PCT}
        HUGE1 ${_H1} HUGE2 ${_H2} SLOT ${_S} LIGHT ${_L}
        CUDA_SHARE_PCT ${ACAR_CUDA_POOL_SHARE_PCT} HEAVY_DEPTH ${_hd_req} CUDA_MAX ${ACAR_CUDA_COMPILE_POOL_JOBS_MAX})

    # --- apply explicit cuda/jobs CAPS (never raise above model; raising violates invariant) ---
    set(_cuda_depth ${CUDA_DEPTH})
    if(NOT ("${ACAR_CUDA_COMPILE_POOL_JOBS}" STREQUAL "AUTO") AND ${ACAR_CUDA_COMPILE_POOL_JOBS} LESS ${_cuda_depth})
        set(_cuda_depth ${ACAR_CUDA_COMPILE_POOL_JOBS})
    endif()
    set(_jobs ${JOBS})
    if(NOT ("${ACAR_RECOMMENDED_BUILD_JOBS}" STREQUAL "AUTO") AND ${ACAR_RECOMMENDED_BUILD_JOBS} LESS ${_jobs})
        set(_jobs ${ACAR_RECOMMENDED_BUILD_JOBS})
    endif()

    # --- define pools from VALIDATED MODEL OUTPUTS (never from raw request knobs) ---
    set(_job_pools
        "heavy=${HEAVY_DEPTH}"
        "cuda=${_cuda_depth}")
    if(LIGHT_DEPTH GREATER 0)
        list(APPEND _job_pools "light=${LIGHT_DEPTH}")
        set(CMAKE_JOB_POOL_COMPILE light)
    else()
        # A zero-depth Ninja pool is invalid. Sharing the cuda pool is safe:
        # each light compile consumes a slot budgeted for a larger CUDA TU.
        set(CMAKE_JOB_POOL_COMPILE cuda)
    endif()
    set_property(GLOBAL PROPERTY JOB_POOLS ${_job_pools})

    # cuphy_target_compile_pool(<target> <pool>): route a target's compiles into a pool.
    # Use ${ACAR_HEAVY_POOL_NAME} for the monster OBJECT lib, ${ACAR_CUDA_POOL_NAME} for the rest.
    function(cuphy_target_compile_pool target pool)
        if(NOT pool)
            set(pool cuda)
        endif()
        if(TARGET ${target})
            set_target_properties(${target} PROPERTIES JOB_POOL_COMPILE ${pool})
        endif()
    endfunction()

    # --- machine-readable config for build scripts / CI (uses validated model outputs) ---
    math(EXPR _mem_gb "(${_mem_mb} + 1023) / 1024")
    file(WRITE "${CMAKE_BINARY_DIR}/job_pool_config.txt"
         "# Auto-generated by cmake/JobPools.cmake -- override with -D.\n"
         "# effective_RAM_GiB=${_mem_gb} nproc=${_nproc} arches=${_arch_count} regime=${REGIME}\n"
         "ACAR_HEAVY_COMPILE_POOL_JOBS=${HEAVY_DEPTH}\n"
         "ACAR_CUDA_COMPILE_POOL_JOBS=${_cuda_depth}\n"
         "ACAR_RECOMMENDED_BUILD_JOBS=${_jobs}\n")
    # expose computed pool NAMES (merged regime -> both "cuda")
    # computed pool names: normal (non-cache) vars; recomputed every configure; visible to subdirectories.
    # unset stale cache entries from earlier FORCE versions so existing build trees migrate cleanly.
    unset(ACAR_HEAVY_POOL_NAME CACHE)
    unset(ACAR_CUDA_POOL_NAME CACHE)
    set(ACAR_HEAVY_POOL_NAME ${HEAVY_POOL_NAME})
    set(ACAR_CUDA_POOL_NAME  ${CUDA_POOL_NAME})

    message(STATUS "Job pools (from ${_mem_gb}GiB / ${_nproc} cores / ${_arch_count} arches): "
                   "regime=${REGIME} heavy=${HEAVY_DEPTH} cuda=${_cuda_depth} light=${LIGHT_DEPTH} "
                   "global-j=${_jobs}")

else()
    file(REMOVE "${CMAKE_BINARY_DIR}/job_pool_config.txt")
    function(cuphy_target_compile_pool target pool)
    endfunction()
    set(ACAR_HEAVY_POOL_NAME  "")
    set(ACAR_CUDA_POOL_NAME   "")
endif()
