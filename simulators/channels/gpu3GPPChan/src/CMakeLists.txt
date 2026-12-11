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

# Source files
set(GPU3GPPCHAN_SRC
    gpu3gppchan.cpp
    gpu3gppchanCommon.cpp
    fastFadingCommon.cu
    fading_chan.cu
    ofdm_src/ofdmMod.cu
    ofdm_src/ofdmDemod.cu
    tdl_chan_src/tdl_chan.cu
    cdl_chan_src/cdl_chan.cu
    sls_chan_src/sls_chan_crn.cu
    sls_chan_src/sls_chan.cu
    sls_chan_src/sls_chan_topology.cu
    sls_chan_src/sls_chan_large_scale.cu
    sls_chan_src/sls_chan_small_scale.cu
    sls_chan_src/sls_chan_large_scale_GPU.cu
    sls_chan_src/sls_chan_small_scale_GPU.cu
    sls_chan_src/sls_chan_isac.cpp
    sls_chan_src/sls_chan_ue_mobility.cpp
    gauNoiseAdder.cu
)

if(WIN32)
    include("${CMAKE_CURRENT_LIST_DIR}/../tooling/cmake/WindowsMathDx.cmake")
endif()

if(NOT TARGET mathdx::cufftdx)
    find_package(
        mathdx
        REQUIRED
        COMPONENTS cufftdx
        CONFIG
    )
endif()

# cuPHY adds this directory directly, before the component's CMakeLists.txt.
# Declare the option here so every entry point selects the same library type.
if(DEFINED BUILD_SHARED_LIBS)
    set(_gpu3gppchan_build_shared_default "${BUILD_SHARED_LIBS}")
else()
    set(_gpu3gppchan_build_shared_default ON)
endif()
option(
    ACAR_GPU3GPPCHAN_BUILD_SHARED_LIBS
    "Build gpu3gppchan libraries as shared"
    "${_gpu3gppchan_build_shared_default}"
)
unset(_gpu3gppchan_build_shared_default)

# Create library
if(ACAR_GPU3GPPCHAN_BUILD_SHARED_LIBS)
    add_library(gpu3gppchan SHARED ${GPU3GPPCHAN_SRC})
    # Optional K-factor controls change direct channel/configuration layouts.
    # Native consumers must rebuild with the matching headers.
    set_target_properties(gpu3gppchan PROPERTIES SOVERSION 4)
else()
    add_library(gpu3gppchan STATIC ${GPU3GPPCHAN_SRC})
endif()

# Set library properties
set_property(TARGET gpu3gppchan PROPERTY POSITION_INDEPENDENT_CODE ON)
if(ACAR_GPU3GPPCHAN_BUILD_SHARED_LIBS)
    set_property(TARGET gpu3gppchan PROPERTY CUDA_SEPARABLE_COMPILATION ON)
    set_property(TARGET gpu3gppchan PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()


# Link libraries
target_link_libraries(gpu3gppchan
    PUBLIC
    ${HDF5_C_LIBRARIES}
    CUDA::cuda_driver
    CUDA::curand
    yaml-cpp
    mathdx::cufftdx
)

target_link_libraries(gpu3gppchan PRIVATE CUDA::cufft)

# Include directories
target_include_directories(gpu3gppchan
    PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    # hdf5hpp.hpp is a shared Aerial SDK utility used by fading_chan.cuh.
    # Keep this path for standalone builds from an SDK checkout as well as for
    # the normal top-level SDK build.
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../cuPHY/examples/common
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES}
    ${HDF5_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/ofdm_src
    ${CMAKE_CURRENT_SOURCE_DIR}/tdl_chan_src
    ${CMAKE_CURRENT_SOURCE_DIR}/cdl_chan_src
    ${CMAKE_CURRENT_SOURCE_DIR}/sls_chan_src
)

# CUDA 13 moves libcudacxx under include/cccl.  The exported channel headers
# include it from host C++ translation units, so expose its include directory.
find_path(
    LIBCUDACXX_HOST_INCLUDE_DIR
    NAMES cuda/std/complex
    HINTS ${CUDAToolkit_INCLUDE_DIRS} ${CUDAToolkit_TARGET_DIR}/include
    PATH_SUFFIXES "" cccl
)
if(NOT LIBCUDACXX_HOST_INCLUDE_DIR)
    message(FATAL_ERROR "libcudacxx headers were not found under the CUDA toolkit")
endif()
target_include_directories(gpu3gppchan SYSTEM PUBLIC "${LIBCUDACXX_HOST_INCLUDE_DIR}")

# Add CUDA specific flags
if(CUDA_FOUND)
    set_target_properties(gpu3gppchan PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )

    # Set CUDA architectures if not already set
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 80-real 90-real)
    endif()
endif()

# Add compile definitions
target_compile_definitions(gpu3gppchan
    PRIVATE
    # MSVC only exposes the non-standard M_PI macro when this is set before
    # its math headers are included.  CUDA sources in this library use M_PI.
    $<$<CXX_COMPILER_ID:MSVC>:_USE_MATH_DEFINES>
    # Keep iso646.h macros from rewriting standard C++ alternative tokens.
    $<$<CXX_COMPILER_ID:MSVC>:_ISO646>
    $<$<CONFIG:Debug>:DEBUG>
    $<$<CONFIG:Release>:NDEBUG>
)
if(WIN32)
    foreach(_gpu3gppchan_cuda_option IN LISTS GPU3GPPCHAN_WINDOWS_CUDA_OPTIONS)
        target_compile_options(gpu3gppchan PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:${_gpu3gppchan_cuda_option}>")
    endforeach()
endif()

# CUDA 13's CCCL headers reject MSVC's legacy preprocessor for host C++
# translation units.  CUDA compilations receive the equivalent flag through
# CMAKE_CUDA_FLAGS at the top level; keep this C++-only so FetchContent HDF5
# remains isolated from the project compiler policy.
if(MSVC)
    target_compile_options(gpu3gppchan PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
        $<$<COMPILE_LANGUAGE:CXX>:/permissive->
    )
endif()

# Parameter vintage: default is TR 38.901 V19. Turn this ON to use the
# Rel-18 values for the parameters the Rel-19 7-24 GHz study changed (UMa/UMi
# Table 7.5-6 DS/ASD/ASA/ZSA marginals, UMa c_ASD, Table 7.4.3-1 L_IRRglass) — needed when
# calibrating against pre-Rel-19 references. ISAC (7.9) exists only from Rel-19, so ISAC
# runs should keep this OFF.
option(TR38901_REL18_PARAMS "Use 3GPP TR 38.901 Rel-18 parameter values (pre-Rel-19 calibration)" OFF)
if(TR38901_REL18_PARAMS)
    target_compile_definitions(gpu3gppchan PRIVATE SLS_38901_REL18_PARAM)
endif()

# The library must locate CUDA runtime wheels itself: ELF RUNPATH on the
# Python extension does not propagate to its indirect dependencies.
if(UNIX AND NOT APPLE)
    set_target_properties(gpu3gppchan PROPERTIES
        INSTALL_RPATH "$ORIGIN;$ORIGIN/../nvidia/cu13/lib"
        BUILD_WITH_INSTALL_RPATH ON)
endif()
