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

# Pure (no side effects) model: effective-RAM/core budget + measured per-TU peak memory ->
# Ninja job-pool depths and the global Ninja -j. Single source of truth used by
# cmake/JobPools.cmake.
#
# Memory invariant: with h heavy, c cuda, l light jobs running concurrently,
#   h <= HEAVY_DEPTH, c <= CUDA_DEPTH, h + c + l <= JOBS (global -j),
# the worst-case resident memory is
#   M = heavy_part(h) + c*SLOT + l*LIGHT,
#   heavy_part(2)=HUGE1+HUGE2, heavy_part(1)=HUGE1, weights ordered HUGE1>HUGE2>SLOT>LIGHT.
# The worst case fills allowed heavy jobs first (heaviest), then cuda, then light, up to JOBS.
# We choose HEAVY_DEPTH, CUDA_DEPTH, JOBS so this worst case <= TARGET and JOBS <= CORES.
#
# All values are integer MiB so CMake math(EXPR) can parse them.
#
# Usage:
#   jobpool_model(
#       MEM_MIB <mib> CORES <n> HEADROOM_PCT <p>
#       HUGE1 <mib> HUGE2 <mib> SLOT <mib> LIGHT <mib>
#       CUDA_SHARE_PCT <p>             # POLICY: % of post-heavy budget to the cuda pool (rest -> light); default 80
#       HEAVY_DEPTH <1|2>               # default 1; override to 2 honored iff the modeled budget affords it
#       CUDA_MAX <n|0>                # 0 = no cap
#   )
# Sets (PARENT_SCOPE): JOBS, HEAVY_DEPTH, CUDA_DEPTH, LIGHT_DEPTH,
#   HEAVY_POOL_NAME, CUDA_POOL_NAME, REGIME, HEAVY_PART_MIB, WORST_MIB,
#   TARGET_MIB
#
# Policy: heavy depth defaults to 1 (the two monster TUs serialize, so the
# worst footprint is HUGE1, not HUGE1+HUGE2).  Override to 2 only where the box can
# afford both monsters concurrently AND the medium tier is not starved.  The medium
# cuda tier (the ~100+ cuphy/cuphy_ldpc/cuphydriver/cumac compiles) is the dominant build phase,
# so the cuda pool gets the WHOLE post-heavy budget; light host takes the remainder
# (which may be 0 -- light work is small and runs in slack).  This avoids serializing the
# medium tier to make room for light (a 50/50 split did so, e.g. 32GiB -> cuda=1).
# Per-TU budgets were measured with nvcc --threads 0 (multi-threaded per-TU codegen);
# on very-high-core hosts --threads 0 may raise the per-TU footprint, so consider
# re-calibrating the budgets (or pinning --threads) there.

include_guard(GLOBAL)

function(jobpool_model)
    cmake_parse_arguments(JPM ""
        "MEM_MIB;CORES;HEADROOM_PCT;HUGE1;HUGE2;SLOT;LIGHT;HEAVY_DEPTH;CUDA_SHARE_PCT;CUDA_MAX"
        "" ${ARGN})

    # --- validate inputs ---------------------------------------------------------
    # required positive integers
    foreach(v IN ITEMS MEM_MIB CORES HUGE1 HUGE2 SLOT LIGHT)
        set(_val "${JPM_${v}}")
        if(NOT (_val MATCHES "^[0-9]+$") OR _val EQUAL 0)
            message(FATAL_ERROR "jobpool_model: ${v} must be a positive integer, got '${_val}'")
        endif()
    endforeach()
    # HEADROOM_PCT in [0,99]
    set(HR "${JPM_HEADROOM_PCT}")
    if(NOT (HR MATCHES "^[0-9]+$") OR HR GREATER 99)
        message(FATAL_ERROR "jobpool_model: HEADROOM_PCT must be an integer in [0,99], got '${HR}'")
    endif()
    # HEAVY_DEPTH override: default 1; explicit must be exactly 1 or 2 (only 2 is honored iff affordable)
    set(_hd_req 1)
    if(DEFINED JPM_HEAVY_DEPTH)
        if(NOT (JPM_HEAVY_DEPTH EQUAL 1 OR JPM_HEAVY_DEPTH EQUAL 2))
            message(FATAL_ERROR "jobpool_model: HEAVY_DEPTH must be 1 or 2, got '${JPM_HEAVY_DEPTH}'")
        endif()
        set(_hd_req ${JPM_HEAVY_DEPTH})
    endif()
    # CUDA_SHARE_PCT in [0,100] -- POLICY knob (balances CUDA TUs vs light-phase parallelism), NOT a safety boundary
    set(SH 80)
    if(DEFINED JPM_CUDA_SHARE_PCT)
        set(SH "${JPM_CUDA_SHARE_PCT}")
    endif()
    if(NOT (SH MATCHES "^[0-9]+$") OR SH GREATER 100)
        message(FATAL_ERROR "jobpool_model: CUDA_SHARE_PCT must be an integer in [0,100], got '${SH}'")
    endif()
    # CUDA_MAX = 0 (no cap) or a positive integer
    set(CMAX 0)
    if(DEFINED JPM_CUDA_MAX)
        set(CMAX "${JPM_CUDA_MAX}")
    endif()
    if(NOT (CMAX MATCHES "^[0-9]+$"))
        message(FATAL_ERROR "jobpool_model: CUDA_MAX must be a non-negative integer (0=no cap), got '${CMAX}'")
    endif()

    set(MEM   ${JPM_MEM_MIB})
    set(NP    ${JPM_CORES})
    set(H1    ${JPM_HUGE1})
    set(H2    ${JPM_HUGE2})
    set(S     ${JPM_SLOT})
    set(L     ${JPM_LIGHT})

    # --- target (headroom); if it can't fit a single heavy, drop headroom; if still no, fail ---
    math(EXPR T "${MEM} * (100 - ${HR}) / 100")
    if(T LESS H1)
        message(WARNING "jobpool_model: target ${T} MiB < one heavy TU (${H1} MiB); dropping headroom")
        set(T ${MEM})
        if(T LESS H1)
            message(FATAL_ERROR "jobpool_model: effective memory ${MEM} MiB < single heavy TU peak ${H1} MiB; "
                                  "no invariant is possible (need more RAM or fewer CUDA arches)")
        endif()
    endif()

    # --- regime + heavy depth, derived from budget inequalities (not a fixed cutoff) ---
    math(EXPR _split_need   "${H1} + ${S} + ${L}")          # 1 heavy + 1 cuda + 1 light
    math(EXPR _heavy2_need  "${H1} + ${H2} + ${S} + ${L}") # 2 heavy + 1 cuda + 1 light

    set(_regime split)
    set(_hdepth 1)
    set(_hpart ${H1})
    if(T LESS _split_need)
        set(_regime merged)
    elseif(_hd_req GREATER_EQUAL 2 AND T GREATER_EQUAL _heavy2_need)
        set(_hdepth 2)             # explicit override honored iff affordable
        math(EXPR _hpart "${H1} + ${H2}")
    else()
        set(_hdepth 1)
        set(_hpart ${H1})
    endif()

    if(_regime STREQUAL split)
        # cuda budget = chosen POLICY fraction of the POST-heavy budget (the medium cuda tier is the dominant build phase; light host takes the remainder, which may be 0 -- light work runs in slack).  The share balances ~100+ CUDA TUs against light-phase parallelism; it is NOT a safety boundary (safety = WORST<=TARGET, independent of share).  100% severely caps light-only phases (e.g. 32GiB -> J=5) and is not build-time optimal.
        math(EXPR _post_h "${T} - ${_hpart}")
        math(EXPR _cbud "${_post_h} * ${SH} / 100")
        math(EXPR _cdepth "${_cbud} / ${S}")
        if(_cdepth LESS 1)
            set(_cdepth 1)
        endif()
        if(CMAX GREATER 0 AND _cdepth GREATER CMAX)
            set(_cdepth ${CMAX})
        endif()
        # a cuda pool deeper than the core count is pointless (Ninja -j <= nproc)
        if(_cdepth GREATER ${NP})
            set(_cdepth ${NP})
        endif()
        math(EXPR _lightslots "((${T} - ${_hpart} - ${_cdepth} * ${S}) / ${L})")
        # NOTE: _lightslots may be 0 (cuda takes the post-heavy budget at high share); do NOT clamp (invariant holds with l=0).
        math(EXPR _jobs_raw "${_hdepth} + ${_cdepth} + ${_lightslots}")
        if(_jobs_raw GREATER ${NP})
            set(_jobs ${NP})
        else()
            set(_jobs ${_jobs_raw})
        endif()
        if(_jobs LESS 1)
            set(_jobs 1)
        endif()
        set(_hpname heavy)
        set(_cpname cuda)
    else()
        # merged: heavy and cuda targets share ONE pool (same name) so they serialize across each other.
        # One heavy-or-cuda slot (worst = max(H1,S) = H1) + the rest light, up to JOBS.
        set(_hdepth 1)
        set(_cdepth 1)
        set(_hpname cuda)        # BOTH heavy and cuda targets route to "cuda"
        set(_cpname cuda)
        math(EXPR _lightslots "((${T} - ${H1}) / ${L})")
        # NOTE: _lightslots may be 0 (e.g. T in [H1, H1+L)); JOBS then becomes 1. Do not clamp.
        math(EXPR _jobs_raw "1 + ${_lightslots}")
        if(_jobs_raw GREATER ${NP})
            set(_jobs ${NP})
        else()
            set(_jobs ${_jobs_raw})
        endif()
        if(_jobs LESS 1)
            set(_jobs 1)
        endif()
        set(_hpart ${H1})        # worst heavy-or-cuda slot
    endif()

    # --- worst-case memory under the invariant (heavy fills first, then cuda, then light) ---
    if(_regime STREQUAL merged)
        # one shared pool: 1 heavy-or-cuda slot (H1) + (JOBS-1) light slots
        math(EXPR _worst "${H1} + (${_jobs} - 1) * ${L}")
        set(_heavy_part ${H1})
    else()
        if(_hdepth LESS ${_jobs})
            set(_h ${_hdepth})
        else()
            set(_h ${_jobs})
        endif()
        math(EXPR _crem_slots "${_jobs} - ${_h}")
        if(_cdepth LESS _crem_slots)
            set(_cmax ${_cdepth})
        else()
            set(_cmax ${_crem_slots})
        endif()
        if(_cmax LESS 0)
            set(_cmax 0)
        endif()
        math(EXPR _light "${_jobs} - ${_h} - ${_cmax}")
        if(_light LESS 0)
            set(_light 0)
        endif()
        if(_h EQUAL 2)
            math(EXPR _heavy_part "${H1} + ${H2}")
        elseif(_h EQUAL 1)
            set(_heavy_part ${H1})
        else()
            set(_heavy_part 0)
        endif()
        math(EXPR _worst "${_heavy_part} + ${_cmax} * ${S} + ${_light} * ${L}")
    endif()

    set(TARGET_MIB        ${T}            PARENT_SCOPE)
    set(JOBS             ${_jobs}         PARENT_SCOPE)
    set(HEAVY_DEPTH      ${_hdepth}       PARENT_SCOPE)
    set(CUDA_DEPTH        ${_cdepth}      PARENT_SCOPE)
    set(LIGHT_DEPTH       ${_lightslots}  PARENT_SCOPE)
    set(HEAVY_POOL_NAME   ${_hpname}       PARENT_SCOPE)
    set(CUDA_POOL_NAME    ${_cpname}       PARENT_SCOPE)
    set(REGIME            ${_regime}        PARENT_SCOPE)
    set(HEAVY_PART_MIB    ${_heavy_part}    PARENT_SCOPE)
    # final safety net: no override may escape the invariant
    if(_worst GREATER ${T})
        message(FATAL_ERROR "jobpool_model: invariant violated: worst ${_worst} MiB > target ${T} MiB")
    endif()
    set(WORST_MIB         ${_worst}         PARENT_SCOPE)
endfunction()

# --- effective memory: min(TOTAL_PHYSICAL_MEMORY, cgroup capacity) unless overridden ---
# cgroup v2 /sys/fs/cgroup/memory.max ("max" = unlimited -> ignore); v1
# /sys/fs/cgroup/memory/memory.limit_in_bytes (always bytes; huge = unlimited -> min keeps physical).
# Bytes are divided by 1048576 to compare with cmake_host_system_information's MiB.
function(jobpool_bytes_to_mib bytes)
    if(NOT ("${bytes}" MATCHES "^[0-9]+$"))
        set(MIB 0 PARENT_SCOPE)
        return()
    endif()
    # math(EXPR) has no PARENT_SCOPE; compute to a local then publish.
    math(EXPR _mib "${bytes} / 1048576")
    set(MIB ${_mib} PARENT_SCOPE)
endfunction()

function(jobpool_effective_mem)
    # OVERRIDE_MIB (positive int) honored exactly; PHYS_MIB / CGROUP_MIB inject values (for tests) instead of querying.
    cmake_parse_arguments(JPM "" "OVERRIDE_MIB;PHYS_MIB;CGROUP_MIB" "" ${ARGN})
    # OVERRIDE_MIB: unset or "AUTO" => query host; a positive integer => use it exactly.
    if(DEFINED JPM_OVERRIDE_MIB)
        set(_ov "${JPM_OVERRIDE_MIB}")
        if(_ov STREQUAL "AUTO")
            # explicit AUTO => fall through to query
        elseif(_ov STREQUAL "" OR NOT (_ov MATCHES "^[0-9]+$") OR _ov EQUAL 0)
            message(FATAL_ERROR "jobpool_effective_mem: OVERRIDE_MIB must be AUTO or a positive integer (MiB), got '${_ov}'")
        else()
            set(EFFECTIVE_MEM_MIB ${_ov} PARENT_SCOPE)
            return()
        endif()
    endif()
    # physical: injected or queried (TOTAL_PHYSICAL_MEMORY = stable system capacity)
    set(_phys_mb 0)
    if(DEFINED JPM_PHYS_MIB AND NOT ("${JPM_PHYS_MIB}" STREQUAL ""))
        set(_phys_mb ${JPM_PHYS_MIB})
    elseif(COMMAND cmake_host_system_information)
        cmake_host_system_information(RESULT _phys_mb QUERY TOTAL_PHYSICAL_MEMORY)
    endif()
    # cgroup: injected or read from /proc (bytes -> MiB); v2 'max' sentinel ignored; v1 huge limit kept by min()
    set(_cg_mb 0)
    if(DEFINED JPM_CGROUP_MIB AND NOT ("${JPM_CGROUP_MIB}" STREQUAL ""))
        set(_cg_mb ${JPM_CGROUP_MIB})
    else()
        if(EXISTS "/sys/fs/cgroup/memory.max")
            file(READ "/sys/fs/cgroup/memory.max" _raw)
            string(STRIP "${_raw}" _raw)
            if(NOT (_raw STREQUAL "max"))
                jobpool_bytes_to_mib("${_raw}")
                set(_cg_mb ${MIB})
            endif()
        endif()
        if(EXISTS "/sys/fs/cgroup/memory/memory.limit_in_bytes")
            file(READ "/sys/fs/cgroup/memory/memory.limit_in_bytes" _raw)
            string(STRIP "${_raw}" _raw)
            jobpool_bytes_to_mib("${_raw}")
            set(_cg_mb2 ${MIB})
            if(_cg_mb2 GREATER 0 AND (_cg_mb EQUAL 0 OR _cg_mb2 LESS _cg_mb))
                set(_cg_mb ${_cg_mb2})
            endif()
        endif()
    endif()
    # effective = cgroup if valid (even if physical query returned 0), else physical, else fallback.
    set(_eff ${_phys_mb})
    if(_cg_mb GREATER 0)
        if(_eff EQUAL 0 OR _cg_mb LESS _eff)
            set(_eff ${_cg_mb})
        endif()
    endif()
    if(NOT _eff)
        set(_eff 16384)
        message(WARNING "jobpool_effective_mem: effective memory unavailable; using fallback 16GiB")
    endif()
    set(EFFECTIVE_MEM_MIB ${_eff} PARENT_SCOPE)
endfunction()

# Execute a compact regression check when this module is run directly with
# `cmake -P`; including it from a normal configure only defines the functions.
if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    function(_jobpool_expect name actual expected)
        if(NOT "${actual}" STREQUAL "${expected}")
            message(FATAL_ERROR
                "${name}: expected '${expected}', got '${actual}'")
        endif()
    endfunction()

    jobpool_model(
        MEM_MIB 32768 CORES 8 HEADROOM_PCT 25
        HUGE1 10400 HUGE2 4300 SLOT 3500 LIGHT 200
        CUDA_SHARE_PCT 80 HEAVY_DEPTH 1 CUDA_MAX 0)
    _jobpool_expect("split regime" "${REGIME}" "split")
    _jobpool_expect("split jobs" "${JOBS}" "8")
    _jobpool_expect("split cuda depth" "${CUDA_DEPTH}" "3")
    _jobpool_expect("split light depth" "${LIGHT_DEPTH}" "18")

    jobpool_model(
        MEM_MIB 15000 CORES 8 HEADROOM_PCT 25
        HUGE1 10400 HUGE2 4300 SLOT 3500 LIGHT 200)
    _jobpool_expect("merged regime" "${REGIME}" "merged")
    _jobpool_expect("merged jobs" "${JOBS}" "5")
    _jobpool_expect("merged pool" "${HEAVY_POOL_NAME}" "cuda")

    jobpool_model(
        MEM_MIB 65536 CORES 16 HEADROOM_PCT 25
        HUGE1 10400 HUGE2 4300 SLOT 3500 LIGHT 200
        HEAVY_DEPTH 2)
    _jobpool_expect("heavy depth override" "${HEAVY_DEPTH}" "2")

    message(STATUS "JobPoolModel self-test passed")
endif()
