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
include(FetchContent)

# Keep the SDK headers unmodified. MathDx 26.06.1 removes the incomplete-type
# storage-size query that required a local workaround with older releases.
if(NOT TARGET mathdx::cufftdx)
    if(NOT DEFINED mathdx_DIR)
        FetchContent_Declare(gpu3gppchan_mathdx
            URL https://developer.nvidia.com/downloads/compute/cuFFTDx/redist/cuFFTDx/cuda13/nvidia-mathdx-26.06.1-cuda13.zip
            URL_HASH SHA256=c691252f1c7dc8bce2f96f4166604efe11eb11735998f492ffcf9bc2835e424f
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        FetchContent_MakeAvailable(gpu3gppchan_mathdx)
        set(mathdx_DIR
            "${gpu3gppchan_mathdx_SOURCE_DIR}/nvidia/mathdx/26.06/lib/cmake/mathdx")
    endif()
    find_package(mathdx 26.06.1 EXACT REQUIRED COMPONENTS cufftdx CONFIG)
endif()
if(DEFINED mathdx_VERSION AND NOT mathdx_VERSION VERSION_EQUAL "26.06.1")
    message(FATAL_ERROR "Windows gpu3gppchan builds require MathDx 26.06.1; found ${mathdx_VERSION}")
endif()

# NVCC's Windows frontend and MSVC must both recognize standard C++ tokens.
# Report the actual C++ dialect to CUTLASS instead of MSVC's legacy value.
set(GPU3GPPCHAN_WINDOWS_CUDA_OPTIONS
    -Xcudafe=--alternative_tokens
)
if(MSVC)
    list(APPEND GPU3GPPCHAN_WINDOWS_CUDA_OPTIONS
        -Xcompiler=/permissive-
        -Xcompiler=/Zc:__cplusplus
        -Xcompiler=/Zc:preprocessor
    )
endif()

function(gpu3gppchan_check_windows_cufftdx)
    include(CheckSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    # Only headers are needed. Importing the SDK target into a CUDA-only
    # try_compile also imports CXX features, although that project has no CXX compiler.
    get_target_property(CMAKE_REQUIRED_INCLUDES
        mathdx::cufftdx INTERFACE_INCLUDE_DIRECTORIES)
    if(TARGET nvidia::cutlass::cutlass)
        get_target_property(_gpu3gppchan_cutlass_includes
            nvidia::cutlass::cutlass INTERFACE_INCLUDE_DIRECTORIES)
        list(APPEND CMAKE_REQUIRED_INCLUDES ${_gpu3gppchan_cutlass_includes})
    elseif(DEFINED mathdx_cutlass_INCLUDE_DIR)
        list(APPEND CMAKE_REQUIRED_INCLUDES "${mathdx_cutlass_INCLUDE_DIR}")
    endif()
    set(CMAKE_REQUIRED_DEFINITIONS -D_ISO646 -D_USE_MATH_DEFINES)
    list(JOIN GPU3GPPCHAN_WINDOWS_CUDA_OPTIONS " " CMAKE_REQUIRED_FLAGS)
    # Recheck when the caller changes SDK or compiler in an existing build tree.
    unset(GPU3GPPCHAN_UNMODIFIED_CUFFTDX_COMPILES CACHE)
    check_source_compiles(CUDA [[
        #include <cufftdx.hpp>
        #include <cutlass/exmy_base.h>
        using namespace cufftdx;
        using FFT = decltype(Size<4096>() + Precision<float>() + Type<fft_type::c2c>()
            + Direction<fft_direction::forward>() + FFTsPerBlock<2>() + SM<800>() + Block());
        static_assert(FFT::storage_size > 0);
        static_assert(cutlass::platform::is_unsigned_v<unsigned int>);
        int main() { return 0; }
    ]] GPU3GPPCHAN_UNMODIFIED_CUFFTDX_COMPILES)
    cmake_pop_check_state()
    if(NOT GPU3GPPCHAN_UNMODIFIED_CUFFTDX_COMPILES)
        message(FATAL_ERROR
            "The Windows CUDA compiler cannot compile unmodified cuFFTDx headers. "
            "Use MathDx 26.06.1 with CUDA 13.3 and MSVC 2022; inspect the CMake "
            "configure log for the compiler diagnostics. SDK headers will not be patched.")
    endif()
endfunction()

gpu3gppchan_check_windows_cufftdx()
