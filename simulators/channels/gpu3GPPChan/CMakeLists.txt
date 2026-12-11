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

cmake_minimum_required(VERSION 3.25 FATAL_ERROR)

set(GPU3GPPCHAN_TOP_LEVEL OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(GPU3GPPCHAN_TOP_LEVEL ON)

    project(gpu3gppchan LANGUAGES C CXX CUDA)
    include(CTest)

    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 80-real 86-real 89-real 90-real 100-real 120-real 121-real)
    endif()

    # CUDA 13's CCCL headers require MSVC's conforming preprocessor.  The
    # headers are included from both CUDA and C++ translation units.  Do not
    # add this globally through CL, which also changes the fetched HDF5 C
    # source preprocessing.
    if(MSVC)
        string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:preprocessor")
        string(APPEND CMAKE_CXX_FLAGS " /Zc:preprocessor")
    endif()

    option(ACAR_GPU3GPPCHAN_BUILD_EXAMPLES "Build channel-model example executables" ON)
    option(ACAR_GPU3GPPCHAN_BUILD_NANOBIND "Build the standalone nanobind Python module" OFF)
    option(ACAR_GPU3GPPCHAN_BUILD_MATLAB "Build optional MATLAB/Octave MEX examples" OFF)
    option(ACAR_GPU3GPPCHAN_STATIC_HDF5
        "Linux: build HDF5 from source and link it statically (used by the wheel builder)" OFF)
    find_package(Threads REQUIRED)
    if(WIN32)
        include("${CMAKE_CURRENT_LIST_DIR}/tooling/cmake/WindowsDeps.cmake")
    elseif(ACAR_GPU3GPPCHAN_STATIC_HDF5)
        include("${CMAKE_CURRENT_LIST_DIR}/tooling/cmake/LinuxStaticHdf5.cmake")
    else()
        find_package(HDF5 REQUIRED COMPONENTS C)
    endif()
    find_package(CUDAToolkit 13.3 REQUIRED)
    if(NOT CUDAToolkit_VERSION MATCHES "^13\\.[345](\\.|$)")
        message(FATAL_ERROR
            "gpu3gppchan standalone builds require CUDA Toolkit 13.3.x, 13.4.x or 13.5.x; found ${CUDAToolkit_VERSION}")
    endif()
    if(WIN32)
        include("${CMAKE_CURRENT_LIST_DIR}/tooling/cmake/WindowsMathDx.cmake")
    endif()
    # Prefer a complete MathDx SDK when CMAKE_PREFIX_PATH or mathdx_DIR points
    # to one. The PyPI package is useful for its headers, but does not ship the
    # CMake package configuration used by the SDK.
    if(NOT TARGET mathdx::cufftdx)
        find_package(mathdx QUIET COMPONENTS cufftdx CONFIG)
    endif()
    # PyPI's nvidia-mathdx package supplies headers but no CMake package
    # configuration. setup.py passes this root from its isolated build
    # environment, so use it when a complete SDK was not discovered.
    if(NOT TARGET mathdx::cufftdx AND DEFINED GPU3GPPCHAN_MATHDX_ROOT)
        set(_gpu3gppchan_mathdx_include "${GPU3GPPCHAN_MATHDX_ROOT}/include")
        set(_gpu3gppchan_mathdx_cutlass "${GPU3GPPCHAN_MATHDX_ROOT}/external/cutlass/include")
        if(NOT EXISTS "${_gpu3gppchan_mathdx_include}/cufftdx.hpp")
            message(FATAL_ERROR
                "GPU3GPPCHAN_MATHDX_ROOT does not contain include/cufftdx.hpp: "
                "${GPU3GPPCHAN_MATHDX_ROOT}")
        endif()
        if(NOT EXISTS "${_gpu3gppchan_mathdx_cutlass}/cutlass/cutlass.h")
            message(FATAL_ERROR
                "GPU3GPPCHAN_MATHDX_ROOT does not contain CUTLASS headers: "
                "${GPU3GPPCHAN_MATHDX_ROOT}")
        endif()
        add_library(mathdx::cufftdx INTERFACE IMPORTED GLOBAL)
        set_target_properties(mathdx::cufftdx PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES
                "${_gpu3gppchan_mathdx_include};${_gpu3gppchan_mathdx_cutlass}")
    endif()
    if(WIN32 AND NOT TARGET CUDA::curand)
        gpu3gppchan_generate_curand_import_lib()
    endif()
    if(WIN32 AND NOT TARGET CUDA::cufft)
        gpu3gppchan_generate_cufft_import_lib()
    endif()
endif()

if(NOT TARGET yaml-cpp)
    find_package(yaml-cpp REQUIRED)
endif()

# build gpu3gppchan library if it does not exist
if(NOT TARGET gpu3gppchan)
    add_subdirectory(src)
endif()

# Keep the statically linked HDF5 private to libgpu3gppchan so it cannot
# interpose on, or be interposed by, the HDF5 bundled with h5py in the same
# process. ACAR_GPU3GPPCHAN_STATIC_HDF5 is only defined for top-level builds.
if(ACAR_GPU3GPPCHAN_STATIC_HDF5 AND UNIX)
    target_link_options(gpu3gppchan PRIVATE "LINKER:--exclude-libs,ALL")
endif()

if(NOT GPU3GPPCHAN_TOP_LEVEL OR ACAR_GPU3GPPCHAN_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(GPU3GPPCHAN_TOP_LEVEL AND ACAR_GPU3GPPCHAN_BUILD_NANOBIND)
    add_subdirectory(python)
endif()

if(GPU3GPPCHAN_TOP_LEVEL AND ACAR_GPU3GPPCHAN_BUILD_MATLAB)
    add_subdirectory(matlab)
endif()

option(ACAR_GPU3GPPCHAN_BUILD_TESTS "Build channel-model native regression tests" OFF)
if((ACAR_GPU3GPPCHAN_BUILD_TESTS OR BUILD_TESTING OR ENABLE_TESTS) AND NOT WIN32)
    if(GPU3GPPCHAN_TOP_LEVEL)
        enable_testing()
    endif()
    # Keep this standalone-capable test target on the same C++ standard,
    # warning, and sanitizer policy as SDK targets. The component can also
    # be configured directly, where the top-level SDK targets do not exist.
    if(TARGET sdk::options)
        if(NOT TARGET sdk::warnings)
            message(FATAL_ERROR
                "gpu3gppchan tests require both sdk::options and sdk::warnings targets")
        endif()
    elseif(TARGET sdk::warnings)
        message(FATAL_ERROR
            "gpu3gppchan tests require both sdk::options and sdk::warnings targets")
    else()
        include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/CompileOptions.cmake")
    endif()

    # Apply strict warnings to test sources while suppressing diagnostics
    # from existing channel headers.
    get_target_property(_gpu3gppchan_test_includes gpu3gppchan INTERFACE_INCLUDE_DIRECTORIES)
    add_executable(gpu3gppchan_ofdm_cp_test test/test_ofdm_cp.cpp)
    target_include_directories(gpu3gppchan_ofdm_cp_test SYSTEM PRIVATE ${_gpu3gppchan_test_includes})
    target_link_libraries(gpu3gppchan_ofdm_cp_test PRIVATE gpu3gppchan CUDA::cudart sdk::options sdk::warnings)
    add_test(NAME gpu3gppchan_ofdm_cp COMMAND gpu3gppchan_ofdm_cp_test)
    set_tests_properties(gpu3gppchan_ofdm_cp PROPERTIES LABELS "gpu3gppchan" TIMEOUT 30)

    # Fault shims live only in this ELF test executable. Embed production
    # objects so --wrap also covers statically linked HDF5 builds.
    if(UNIX AND NOT APPLE)
        # The SDK creates gpu3gppchan in cuPHY's directory scope. Make its
        # imported MathDx dependency visible to embedded-object test targets.
        if(NOT TARGET mathdx::cufftdx)
            find_package(mathdx REQUIRED COMPONENTS cufftdx CONFIG)
        endif()
        add_executable(gpu3gppchan_error_handling_test test/test_error_handling.cpp)
        target_sources(gpu3gppchan_error_handling_test PRIVATE $<TARGET_OBJECTS:gpu3gppchan>)
        target_link_libraries(gpu3gppchan_error_handling_test PRIVATE
            sdk::options sdk::warnings CUDA::cufft ${CMAKE_DL_LIBS}
            $<TARGET_PROPERTY:gpu3gppchan,INTERFACE_LINK_LIBRARIES>)
        target_include_directories(gpu3gppchan_error_handling_test SYSTEM PRIVATE ${_gpu3gppchan_test_includes})
        target_compile_definitions(gpu3gppchan_error_handling_test PRIVATE
            $<TARGET_PROPERTY:gpu3gppchan,INTERFACE_COMPILE_DEFINITIONS>)
        target_compile_options(gpu3gppchan_error_handling_test PRIVATE
            $<TARGET_PROPERTY:gpu3gppchan,INTERFACE_COMPILE_OPTIONS>)
        # Embed production objects so wrappers also intercept calls inside a
        # static CUDA Runtime/HDF5, without recompiling under test-only warnings.
        set_target_properties(gpu3gppchan_error_handling_test PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        target_link_options(gpu3gppchan_error_handling_test PRIVATE
            "LINKER:--wrap=H5Dwrite" "LINKER:--wrap=cudaMalloc"
            "LINKER:--wrap=cudaFree" "LINKER:--wrap=cudaMemcpyAsync"
            "LINKER:--wrap=cudaStreamSynchronize")
        add_test(NAME gpu3gppchan_error_handling COMMAND gpu3gppchan_error_handling_test)
        set_tests_properties(gpu3gppchan_error_handling PROPERTIES
            LABELS "gpu3gppchan;requires-gpu" TIMEOUT 120)
    endif()
    if(TARGET gpu3gppchan_examples)
        add_dependencies(gpu3gppchan_examples gpu3gppchan_ofdm_cp_test)
        if(TARGET gpu3gppchan_error_handling_test)
            add_dependencies(gpu3gppchan_examples gpu3gppchan_error_handling_test)
        endif()
    endif()

    add_subdirectory(examples/sls_chan_wraparound)
    add_subdirectory(examples/sls_chan_clause75)

    add_executable(gpu3gppchan_isac_selection_test test/test_isac_selection.cpp)
    target_include_directories(gpu3gppchan_isac_selection_test PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/src/sls_chan_src")
    target_link_libraries(gpu3gppchan_isac_selection_test PRIVATE sdk::options sdk::warnings)
    add_test(NAME gpu3gppchan_isac_selection COMMAND gpu3gppchan_isac_selection_test)
    set_tests_properties(gpu3gppchan_isac_selection PROPERTIES LABELS "gpu3gppchan")
    if(TARGET gpu3gppchan_examples)
        add_dependencies(gpu3gppchan_examples gpu3gppchan_isac_selection_test)
    endif()

    add_executable(gpu3gppchan_batch_timing_test test/test_batch_timing.cpp)
    target_include_directories(gpu3gppchan_batch_timing_test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
    target_link_libraries(gpu3gppchan_batch_timing_test PRIVATE sdk::options sdk::warnings)
    add_test(NAME gpu3gppchan_batch_timing COMMAND gpu3gppchan_batch_timing_test)
    set_tests_properties(gpu3gppchan_batch_timing PROPERTIES LABELS "gpu3gppchan")
    if(TARGET gpu3gppchan_examples)
        add_dependencies(gpu3gppchan_examples gpu3gppchan_batch_timing_test)
    endif()

    add_custom_target(gpu3gppchan_native_tests DEPENDS
        gpu3gppchan_ofdm_cp_test gpu3gppchan_isac_selection_test
        gpu3gppchan_batch_timing_test gpu3gppchan_wraparound_mobility_test
        gpu3gppchan_clause75_test)
    if(TARGET gpu3gppchan_error_handling_test)
        add_dependencies(gpu3gppchan_native_tests gpu3gppchan_error_handling_test)
    endif()

    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(
        NAME gpu3gppchan_cicd_entrypoint
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/test_cicd_entrypoint.py"
    )
    set_tests_properties(gpu3gppchan_cicd_entrypoint PROPERTIES LABELS "gpu3gppchan" TIMEOUT 120)

    add_test(
        NAME gpu3gppchan_environment_detection
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/test_environment_detection.sh"
    )
    add_test(
        NAME gpu3gppchan_cicd_build_dir
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/test_cicd_build_dir.sh"
    )
endif()
