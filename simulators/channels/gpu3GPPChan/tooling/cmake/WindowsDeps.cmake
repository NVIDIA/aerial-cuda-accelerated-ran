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

include_guard(GLOBAL)

# Windows-only dependency provisioning. Included from the top-level CMakeLists
# under if(WIN32) only; has no effect on the Linux build.
#
# Two gaps this closes:
#   1. HDF5 and yaml-cpp have no Windows distribution on PyPI, so they are
#      built from source via FetchContent.
#   2. NVIDIA's CUDA runtime wheels can omit import libraries, preventing
#      find_package(CUDAToolkit) from creating CUDA::curand or CUDA::cufft.
#      We synthesize import libraries from the DLL export tables using
#      dumpbin + lib (both ship with MSVC).

include(FetchContent)

# ── HDF5 + yaml-cpp ──────────────────────────────────────────────────────────
# Windows thread-safe HDF5 requires DLL lifecycle hooks. Bundle that DLL
# beside the extension; gpu3gppchan and yaml-cpp remain static.
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)

set(HDF5_BUILD_TOOLS      OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_EXAMPLES   OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_UTILS      OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_CPP_LIB    OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_HL_LIB     OFF CACHE BOOL "" FORCE)
set(HDF5_ENABLE_THREADSAFE ON CACHE BOOL "" FORCE)
set(HDF5_ENABLE_ZLIB_SUPPORT OFF CACHE BOOL "" FORCE)
set(HDF5_ENABLE_SZIP_SUPPORT  OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING         OFF CACHE BOOL "" FORCE)
set(BUILD_STATIC_LIBS     OFF CACHE BOOL "" FORCE)

# HDF5 2.2 requires the conforming MSVC preprocessor.  Request C11 explicitly
# on MSVC so CMake enables its conforming C preprocessor for the fetched HDF5
# sources instead of the legacy preprocessor mode.
if(DEFINED CMAKE_C_STANDARD)
    set(_gpu3gppchan_saved_c_standard "${CMAKE_C_STANDARD}")
    set(_gpu3gppchan_had_c_standard TRUE)
endif()
if(DEFINED CMAKE_C_STANDARD_REQUIRED)
    set(_gpu3gppchan_saved_c_standard_required "${CMAKE_C_STANDARD_REQUIRED}")
    set(_gpu3gppchan_had_c_standard_required TRUE)
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

FetchContent_Declare(hdf5
    GIT_REPOSITORY https://github.com/HDFGroup/hdf5.git
    GIT_TAG        49df1b4e5ca4108d56e80f06321a749da1535268
)

set(YAML_CPP_BUILD_TESTS   OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TOOLS   OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_CONTRIB OFF CACHE BOOL "" FORCE)
set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(yaml-cpp
    GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
    GIT_TAG        f7320141120f720aecc4c32be25586e7da9eb978
)

# yaml-cpp 0.8.0 opens with cmake_minimum_required(VERSION 3.4). CMake 4.0
# dropped compatibility with < 3.5, so that line is a hard error there, not a
# warning. This matters even though the pinned versions are fine under the
# CMake 3.x we configure with locally: the wheel build resolves its own CMake
# into an isolated build environment, and the `cmake` PyPI package is now 4.x.
# CMAKE_POLICY_VERSION_MINIMUM (CMake >= 3.31; harmlessly ignored before that)
# raises the floor those sub-projects are evaluated against, without touching
# the pinned versions.
#
# Set and restored around this one call so it cannot leak into the rest of the
# build — we do not want to silently relax policy handling for our own targets.
if(DEFINED CMAKE_POLICY_VERSION_MINIMUM)
    set(_cu3_saved_policy_version_minimum "${CMAKE_POLICY_VERSION_MINIMUM}")
endif()
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

FetchContent_MakeAvailable(hdf5)
# Give the bundled DLL a package-specific name to avoid selecting another
# application's HDF5 runtime (for example, h5py's) in the same process.
set_target_properties(hdf5-shared PROPERTIES
    OUTPUT_NAME "gpu3gppchan_hdf5"
    OUTPUT_NAME_DEBUG "gpu3gppchan_hdf5"
    OUTPUT_NAME_DEVELOPER "gpu3gppchan_hdf5"
    OUTPUT_NAME_RELEASE "gpu3gppchan_hdf5"
    OUTPUT_NAME_MINSIZEREL "gpu3gppchan_hdf5"
    OUTPUT_NAME_RELWITHDEBINFO "gpu3gppchan_hdf5"
    DEBUG_POSTFIX ""
)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(yaml-cpp)

if(_gpu3gppchan_had_c_standard)
    set(CMAKE_C_STANDARD "${_gpu3gppchan_saved_c_standard}")
    unset(_gpu3gppchan_saved_c_standard)
else()
    unset(CMAKE_C_STANDARD)
endif()
unset(_gpu3gppchan_had_c_standard)
if(_gpu3gppchan_had_c_standard_required)
    set(CMAKE_C_STANDARD_REQUIRED "${_gpu3gppchan_saved_c_standard_required}")
    unset(_gpu3gppchan_saved_c_standard_required)
else()
    unset(CMAKE_C_STANDARD_REQUIRED)
endif()
unset(_gpu3gppchan_had_c_standard_required)

# Upstream HDF5 requires the conforming preprocessor path.  Keep this
# local to HDF5 rather than injecting /Zc:preprocessor through CL, which would
# affect every C/C++ compilation launched by the wheel builder.
target_compile_options(hdf5-shared PRIVATE /Zc:preprocessor)

if(DEFINED _cu3_saved_policy_version_minimum)
    set(CMAKE_POLICY_VERSION_MINIMUM "${_cu3_saved_policy_version_minimum}")
    unset(_cu3_saved_policy_version_minimum)
else()
    unset(CMAKE_POLICY_VERSION_MINIMUM)
endif()

# src/CMakeLists.txt consumes these two variables verbatim; on Linux they are
# set by find_package(HDF5). Setting them here keeps that file untouched.
set(HDF5_C_LIBRARIES hdf5-shared)
set(HDF5_INCLUDE_DIRS
    "${hdf5_SOURCE_DIR}/src"
    "${hdf5_BINARY_DIR}/src"
    "${hdf5_BINARY_DIR}"
)

# Synthesize import libraries for CUDA runtime-only Windows wheels.
# Guarded: if a real toolkit already provided the target (e.g. a full CUDA
# install on a dev box), do nothing.
function(gpu3gppchan_generate_cuda_import_lib component dll_name)
    # NO_CACHE on all three lookups. find_* normally writes a global FILEPATH
    # cache entry — even when the call sits inside a function() — and a cached
    # result short-circuits the search on every later configure of the same
    # build tree. That would silently defeat the unconditional regeneration
    # below: re-configuring with a different -DCUDAToolkit_ROOT would reuse the
    # *previous* toolkit's DLL, build the implib from its export table, and
    # point IMPORTED_LOCATION at it, while still logging "parsed N exports" and
    # "Synthesized CUDA::${component}" as though it had succeeded. The same applies to
    # dumpbin/lib across an MSVC toolset upgrade.
    # The unset() calls clear entries left behind by configures that predate
    # this fix; without them an existing build tree keeps short-circuiting.
    unset(GPU3GPPCHAN_CUDA_COMPONENT_DLL CACHE)
    unset(GPU3GPPCHAN_DUMPBIN    CACHE)
    unset(GPU3GPPCHAN_LIB_EXE    CACHE)

    find_file(GPU3GPPCHAN_CUDA_COMPONENT_DLL
        NAMES ${dll_name}
        PATHS "${CUDAToolkit_BIN_DIR}" "${CUDAToolkit_BIN_DIR}/x86_64"
              "${CUDAToolkit_LIBRARY_ROOT}/bin/x86_64"
        NO_DEFAULT_PATH
        NO_CACHE
    )
    if(NOT GPU3GPPCHAN_CUDA_COMPONENT_DLL)
        message(FATAL_ERROR
            "${dll_name} not found under the CUDA toolkit bin dirs "
            "(searched ${CUDAToolkit_BIN_DIR} and .../x86_64). "
            "Install the nvidia-${component} pip package.")
    endif()

    find_program(GPU3GPPCHAN_DUMPBIN NAMES dumpbin REQUIRED NO_CACHE)
    find_program(GPU3GPPCHAN_LIB_EXE NAMES lib     REQUIRED NO_CACHE)

    set(_gen_dir "${CMAKE_BINARY_DIR}/${component}_implib")
    set(_def "${_gen_dir}/${component}.def")
    set(_lib "${_gen_dir}/${component}.lib")
    file(MAKE_DIRECTORY "${_gen_dir}")

    # Regenerated unconditionally on every configure. This is deliberate: the
    # whole operation is a sub-second dumpbin+lib pair that runs at configure
    # time only, whereas caching on `if(NOT EXISTS "${_lib}")` would silently
    # reuse an import library built against a different CUDA component after an
    # nvidia-${component} upgrade or a CUDAToolkit_ROOT change. Cheap enough that
    # correctness wins; it also guarantees the export-count diagnostic below
    # appears in every configure log.
    execute_process(
        COMMAND "${GPU3GPPCHAN_DUMPBIN}" /exports "${GPU3GPPCHAN_CUDA_COMPONENT_DLL}"
        OUTPUT_VARIABLE _exports
        RESULT_VARIABLE _rc
    )
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "dumpbin /exports failed on ${GPU3GPPCHAN_CUDA_COMPONENT_DLL}")
    endif()

    # Export table rows look like:  "    1    0 000012A0 curandCreateGenerator"
    set(_names "")
    string(REPLACE "\n" ";" _lines "${_exports}")
    foreach(_line IN LISTS _lines)
        if(_line MATCHES "^[ \t]+[0-9]+[ \t]+[0-9A-Fa-f]+[ \t]+[0-9A-Fa-f]+[ \t]+([A-Za-z_][A-Za-z0-9_]*)")
            list(APPEND _names "    ${CMAKE_MATCH_1}")
        endif()
    endforeach()
    list(LENGTH _names _count)
    if(_count LESS 1)
        message(FATAL_ERROR "Parsed 0 exports from ${GPU3GPPCHAN_CUDA_COMPONENT_DLL}")
    endif()
    message(STATUS "${component} import lib: parsed ${_count} exports")

    # The LIBRARY statement is required. Without it lib.exe derives the DLL name
    # recorded in the import library from the /out basename ("${component}.lib" ->
    # "${component}.dll"), which does not exist in the nvidia-${component} wheel — the link
    # would succeed and then fail at load time with a missing DLL. Deriving the
    # name from the DLL we actually found keeps the two in sync.
    get_filename_component(_dll_name "${GPU3GPPCHAN_CUDA_COMPONENT_DLL}" NAME)
    list(JOIN _names "\n" _body)
    file(WRITE "${_def}" "LIBRARY ${_dll_name}\nEXPORTS\n${_body}\n")

    # NOTE: the /def: and /out: arguments must be fully quoted as
    # "/def:${_def}", not /def:"${_def}". The latter is a CMake "legacy
    # unquoted argument", which keeps the literal double quotes in the
    # argument value; lib.exe then fails with
    #   LINK : fatal error LNK1104: cannot open file '"C:/.../${component}.def"'
    execute_process(
        COMMAND "${GPU3GPPCHAN_LIB_EXE}" "/def:${_def}" /machine:x64 "/out:${_lib}"
        RESULT_VARIABLE _rc
        OUTPUT_QUIET
    )
    if(NOT _rc EQUAL 0 OR NOT EXISTS "${_lib}")
        message(FATAL_ERROR "lib.exe failed to produce ${_lib}")
    endif()

    add_library(CUDA::${component} SHARED IMPORTED GLOBAL)
    set_target_properties(CUDA::${component} PROPERTIES
        IMPORTED_LOCATION "${GPU3GPPCHAN_CUDA_COMPONENT_DLL}"
        IMPORTED_IMPLIB   "${_lib}"
        INTERFACE_INCLUDE_DIRECTORIES "${CUDAToolkit_INCLUDE_DIRS}"
    )
    message(STATUS "Synthesized CUDA::${component} from ${GPU3GPPCHAN_CUDA_COMPONENT_DLL}")
endfunction()

function(gpu3gppchan_generate_curand_import_lib)
    gpu3gppchan_generate_cuda_import_lib(curand curand64_10.dll)
endfunction()

function(gpu3gppchan_generate_cufft_import_lib)
    gpu3gppchan_generate_cuda_import_lib(cufft cufft64_12.dll)
endfunction()
