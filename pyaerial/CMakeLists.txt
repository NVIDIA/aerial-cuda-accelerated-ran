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

project(pyaerial LANGUAGES C CXX ASM)

# Though this is mentioned in the root CMakeLists.txt, in some projects, this directory
# is being added with add_subdirectory() hence the root CMakeLists.txt is not used and
# these variables are not set.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

enable_language(CUDA)

# This is by default ON in cuPHY too.
option(ENABLE_PUSCH_PER_UE_PREQ_NOISE_VAR "Enable PUSCH per-UE pre-EQ noise-interference power reporting" ON)

if (ENABLE_PUSCH_PER_UE_PREQ_NOISE_VAR)
    add_definitions(-DUSE_PUSCH_PER_UE_PREQ_NOISE_VAR=1)
else (ENABLE_PUSCH_PER_UE_PREQ_NOISE_VAR)
    add_definitions(-DUSE_PUSCH_PER_UE_PREQ_NOISE_VAR=0)
endif (ENABLE_PUSCH_PER_UE_PREQ_NOISE_VAR)

if(ACAR_PYAERIAL_WHEEL_ONLY)
    # Standalone wheels require only Python's extension development files.
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
else()
    find_package(Python REQUIRED COMPONENTS Interpreter Development)
endif()
option(
    ACAR_PYAERIAL_STABLE_ABI
    "Build the PyAerial extension against the CPython Stable ABI (abi3, >=3.12)"
    OFF
)
set(PYAERIAL_NANOBIND_ARGS NB_STATIC NB_SUPPRESS_WARNINGS)
set(PYAERIAL_NANOBIND_LIBRARY nanobind-static)
set(PYAERIAL_PYTHON_MODULE Python::Module)
if(ACAR_PYAERIAL_STABLE_ABI)
    if(CMAKE_VERSION VERSION_LESS 3.26)
        message(FATAL_ERROR "PyAerial Stable ABI builds require CMake >= 3.26")
    endif()
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.SABIModule)
    if(NOT Python_INTERPRETER_ID STREQUAL "Python" OR Python_SOABI MATCHES "^cpython-[0-9]+t")
        message(FATAL_ERROR "PyAerial Stable ABI builds require GIL-enabled CPython")
    endif()
    list(APPEND PYAERIAL_NANOBIND_ARGS STABLE_ABI)
    set(PYAERIAL_NANOBIND_LIBRARY nanobind-static-abi3)
    set(PYAERIAL_PYTHON_MODULE Python::SABIModule)
endif()

if(NOT nanobind_DIR)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_VARIABLE nanobind_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
endif()
find_package(nanobind 2.5...<3 CONFIG REQUIRED)

set(PYCUPHY_COMMON_SOURCES nanobind/cuda_array_interface.cpp
                            nanobind/pycuphy_srs_chest.cpp
                            nanobind/pycuphy_srs_rx.cpp
                            nanobind/pycuphy_srs_tx.cpp
                            nanobind/pycuphy_srs_util.cpp
                            nanobind/pycuphy_csirs_tx.cpp
                            nanobind/pycuphy_csirs_rx.cpp
                            nanobind/pycuphy_csirs_util.cpp
                            nanobind/pycuphy_channel_est.cpp
                            nanobind/pycuphy_channel_eq.cpp
                            nanobind/pycuphy_noise_intf_est.cpp
                            nanobind/pycuphy_cfo_ta_est.cpp
                            nanobind/pycuphy_ldpc_decoder.cpp
                            nanobind/pycuphy_ldpc_derate_match.cpp
                            nanobind/pycuphy_rsrp.cpp
                            nanobind/pycuphy_pusch_params.cpp
                            nanobind/pycuphy_ldpc_util.cpp
                            nanobind/pycuphy_crc_encode.cpp
                            nanobind/pycuphy_crc_check.cpp
                            nanobind/pycuphy_util.cpp
                            nanobind/pycuphy_debug.cpp)
add_library(pycuphycpp STATIC ${PYCUPHY_COMMON_SOURCES})
set_target_properties(pycuphycpp PROPERTIES
                      POSITION_INDEPENDENT_CODE ON
                      CXX_VISIBILITY_PRESET hidden
                      VISIBILITY_INLINES_HIDDEN ON)
# These objects become part of _pycuphy, so retain nanobind's module size policy.
nanobind_opt_size(pycuphycpp)
target_link_libraries(pycuphycpp PUBLIC
                      cuphy_channels
                      cuphy
                      ${PYAERIAL_NANOBIND_LIBRARY}
                      ${PYAERIAL_PYTHON_MODULE})
target_include_directories(pycuphycpp PRIVATE ../cuPHY/examples/common)

set(PYCUPHY_MODULE_SOURCES nanobind/pycuphy_nanobind.cpp
                           nanobind/pycuphy_pdsch.cpp
                           nanobind/pycuphy_dmrs.cpp
                           nanobind/pycuphy_pusch.cpp
                           nanobind/pycuphy_pdsch_params.cpp
                           nanobind/pycuphy_ldpc_encoder.cpp
                           nanobind/pycuphy_ldpc_rate_match.cpp
                           nanobind/pycuphy_trt_engine.cpp
                           ../cuPHY/src/cuphy/tensor_desc.cpp
)

find_package(gsl-lite REQUIRED)
nanobind_add_module(_pycuphy ${PYAERIAL_NANOBIND_ARGS} ${PYCUPHY_MODULE_SOURCES})
target_link_libraries(_pycuphy PRIVATE
                      pycuphycpp
                      cuphy_channels
                      cuphy
                      gsl-lite::gsl-lite
                      CUDA::cudart)
target_include_directories(_pycuphy PRIVATE ../cuPHY/examples/common)

if (ENABLE_TESTS)
    add_subdirectory(tests/cpp)
    add_subdirectory(tests/nanobind)
endif()

set(PYAERIAL_PYCUPHY_PKG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/aerial/pycuphy")
set(PYAERIAL_EXTENSION_STAMP "${CMAKE_CURRENT_BINARY_DIR}/pyaerial_extension.stamp")
set(PYAERIAL_CLEAN_STAGED_LIBS_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CleanStagedLibs.cmake")

# Copy the compiled extension into the Python package tree before pip setup.
# Triggered automatically via pyaerial_extension.stamp when building
# pyaerial_setup (no separate CMake target). For editable installs the
# extension RPATH already points at the build tree, so the private shared
# libraries are resolved from there.
add_custom_command(
    OUTPUT "${PYAERIAL_EXTENSION_STAMP}"
    COMMAND "${CMAKE_COMMAND}"
        -DPYAERIAL_PYCUPHY_PKG_DIR="${PYAERIAL_PYCUPHY_PKG_DIR}"
        -P "${PYAERIAL_CLEAN_STAGED_LIBS_SCRIPT}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:_pycuphy>"
        "${PYAERIAL_PYCUPHY_PKG_DIR}/$<TARGET_FILE_NAME:_pycuphy>"
    COMMAND "${CMAKE_COMMAND}" -E touch "${PYAERIAL_EXTENSION_STAMP}"
    DEPENDS _pycuphy "${PYAERIAL_CLEAN_STAGED_LIBS_SCRIPT}"
    COMMENT "Staging _pycuphy extension into pyaerial/src/aerial/pycuphy/"
)

set(PYAERIAL_RAW_WHEEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/wheelhouse-raw")
set(PYAERIAL_WHEEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/wheelhouse")
add_custom_target(pyaerial_wheel
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_wheel.sh"
        "${Python_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${PYAERIAL_RAW_WHEEL_DIR}"
        "${PYAERIAL_WHEEL_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_wheel.py"
        "$<TARGET_PROPERTY:gpu3gppchan_wheel,GPU3GPPCHAN_WHEEL_DIR>"
        "$<TARGET_FILE:_pycuphy>"
    DEPENDS
        gpu3gppchan_wheel
        _pycuphy
        "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml"
        "${CMAKE_CURRENT_SOURCE_DIR}/setup.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_wheel.sh"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/wheel-tools-requirements.txt"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/wheel-tools-requirements.lock"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_wheel.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/wheel_notices.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_companion_wheel.py"
    COMMENT "Building standalone PyAerial wheel"
    VERBATIM
)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/PythonEnv.cmake)
if(NOT TARGET gpu3gppchan_wheel)
    if(NOT TARGET gpu3gppchan)
        message(FATAL_ERROR
            "pyAerial requires the existing gpu3gppchan native target"
        )
    endif()
    add_subdirectory(
        "${CMAKE_CURRENT_LIST_DIR}/../simulators/channels/gpu3GPPChan/python"
        "${CMAKE_CURRENT_BINARY_DIR}/gpu3gppchan-python"
    )
endif()
get_target_property(
    GPU3GPPCHAN_WHEEL_STAMP gpu3gppchan_wheel GPU3GPPCHAN_WHEEL_STAMP
)
get_target_property(
    GPU3GPPCHAN_WHEEL_DIR gpu3gppchan_wheel GPU3GPPCHAN_WHEEL_DIR
)
if(NOT GPU3GPPCHAN_WHEEL_STAMP OR NOT GPU3GPPCHAN_WHEEL_DIR)
    message(FATAL_ERROR "pyAerial requires the gpu3gppchan_wheel artifact target")
endif()
pyaerial_add_python_env_targets(
    "${PYAERIAL_EXTENSION_STAMP}"
    "${PYAERIAL_PYCUPHY_PKG_DIR}"
    "${PYAERIAL_CLEAN_STAGED_LIBS_SCRIPT}"
    "${GPU3GPPCHAN_WHEEL_STAMP}"
    "${GPU3GPPCHAN_WHEEL_DIR}"
)
