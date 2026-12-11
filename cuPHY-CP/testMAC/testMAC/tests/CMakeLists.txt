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

if (NOT TARGET GTest::gtest)
    message(STATUS "testmac_core tests: GTest not found, skipping test_testmac_core")
    return()
endif ()

# Synthetic compound HDF5 fixtures exercise the production TV reader without
# linking testmac_core, initializing CUDA, or requiring downloaded TV assets.
add_executable(test_bfw_tv_metadata test_bfw_tv_metadata.cpp)
target_include_directories(test_bfw_tv_metadata PRIVATE "${CMAKE_CURRENT_LIST_DIR}/..")
target_link_libraries(test_bfw_tv_metadata PRIVATE sdk::options sdk::warnings)
target_link_system_libraries(test_bfw_tv_metadata PRIVATE
    GTest::gtest_main hdf5hpp::hdf5hpp)
include(GoogleTest)
gtest_discover_tests(test_bfw_tv_metadata DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "parallel;cuphy-cp")

# ---------------------------------------------------------------------------
# GpuDataTb unit tests — fast, no TV fixtures
# ---------------------------------------------------------------------------
add_executable(test_gpu_data_tb
    test_gpu_data_tb.cpp)
target_include_directories(test_gpu_data_tb PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_gpu_data_tb PRIVATE
    testmac_core
    sdk::options)
target_link_system_libraries(test_gpu_data_tb PRIVATE GTest::gtest)

# Same binary; split CTest names so `ctest -R GpuDataTb` surfaces contract vs launch.
add_test(
    NAME GpuDataTb.contract
    COMMAND test_gpu_data_tb
        --gtest_filter=GpuDataTbContract.*
        --gtest_output=xml:test_gpu_data_tb_contract.xml
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(GpuDataTb.contract PROPERTIES LABELS "parallel;cuphy-cp")

add_test(
    NAME GpuDataTb.launch
    COMMAND test_gpu_data_tb
        --gtest_filter=GpuDataTbLaunch.*
        --gtest_output=xml:test_gpu_data_tb_launch.xml
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(GpuDataTb.launch PROPERTIES LABELS "parallel;cuphy-cp")

# Pool geometry must match test_config.sh literals (configure-time).
set(_GPU_TB_SCRIPT "${aerial_sdk_SOURCE_DIR}/testBenches/phase4_test_scripts/test_config.sh")
if(EXISTS "${_GPU_TB_SCRIPT}")
    file(STRINGS "${_GPU_TB_SCRIPT}" _gpu_tb_buf REGEX "^GPU_TB_BUF_SIZE=")
    file(STRINGS "${_GPU_TB_SCRIPT}" _gpu_tb_len REGEX "^GPU_TB_POOL_LEN=")
    string(REGEX REPLACE "^GPU_TB_BUF_SIZE=([0-9]+).*" "\\1" _GPU_TB_BUF_VAL "${_gpu_tb_buf}")
    string(REGEX REPLACE "^GPU_TB_POOL_LEN=([0-9]+).*" "\\1" _GPU_TB_LEN_VAL "${_gpu_tb_len}")
    if(NOT _GPU_TB_BUF_VAL STREQUAL "576000")
        message(FATAL_ERROR
            "GPU_DATA TB: test_config.sh GPU_TB_BUF_SIZE=${_GPU_TB_BUF_VAL} "
            "!= test_mac_configs::GPU_TB_DEFAULT_BUF_SIZE (576000). "
            "Keep fapi_tb_loc=3 / pdsch_tb_source pool geometry in sync.")
    endif()
    if(NOT _GPU_TB_LEN_VAL STREQUAL "50")
        message(FATAL_ERROR
            "GPU_DATA TB: test_config.sh GPU_TB_POOL_LEN=${_GPU_TB_LEN_VAL} "
            "!= test_mac_configs::GPU_TB_POOL_LEN_PER_CELL (50). "
            "Keep fapi_tb_loc=3 / pdsch_tb_source pool geometry in sync.")
    endif()
    # --gpu-tb=1 with --multi-l2 must hard-fail in test_config.sh
    add_test(
        NAME GpuDataTb.multi_l2_rejected
        COMMAND bash -c
            "grep -q 'gpu-tb=1 is not supported with --multi-l2' '${_GPU_TB_SCRIPT}'"
    )
    set_tests_properties(GpuDataTb.multi_l2_rejected PROPERTIES LABELS "parallel;cuphy-cp")
else()
    message(WARNING "GPU_DATA TB: ${_GPU_TB_SCRIPT} not found; skipped pool geometry check")
endif()

add_executable(test_testmac_core
    test_testmac_core.cpp)

# testmac_core propagates all required includes and libs via its PUBLIC links.
# sdk::warnings (–Werror) is intentionally omitted: test_testmac_core.cpp
# directly includes cuphy_hdf5.hpp / cuphy.hpp which carry pre-existing
# sign-conversion and unused-parameter warnings. Re-add sdk::warnings once
# those upstream headers are clean.
target_link_libraries(test_testmac_core PRIVATE
    testmac_core
    sdk::options)

target_include_directories(test_testmac_core PRIVATE
    ${aerial_sdk_SOURCE_DIR}/cuPHY-CP/scfl2adapter/lib/scf_5g_fapi
    ${aerial_sdk_SOURCE_DIR}/cuPHY-CP/gt_common_libs/slot_command/include
    ${aerial_sdk_SOURCE_DIR}/cuPHY-CP/gt_common_libs/slot_command/test/include
    ${aerial_sdk_SOURCE_DIR}/cuPHY-CP/aerial-fh-driver/include)

# GTest via target_link_system_libraries so its headers are treated as system
# includes and don't trigger project warning flags.
target_link_system_libraries(test_testmac_core PRIVATE GTest::gtest)

if (DEFINED ENV{cuBB_SDK})
    set(CUBB_HOME "$ENV{cuBB_SDK}")
else ()
    get_filename_component(CUBB_HOME "${aerial_sdk_SOURCE_DIR}" ABSOLUTE)
endif ()

add_test(
    NAME testmac_core.copy_tv
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/copy_testmac_ctest_tv.sh"
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_test(
    NAME testmac_core.unit_tests
    COMMAND test_testmac_core
        --gtest_catch_exceptions=0
        --gtest_output=xml:test_testmac_core.xml
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

set_tests_properties(testmac_core.copy_tv PROPERTIES
    FIXTURES_SETUP testmac_core_tv
    LABELS "cuphy-cp;requires-tvs;requires-gpu"
    ENVIRONMENT "cuBB_SDK=${CUBB_HOME}")

set_tests_properties(testmac_core.unit_tests PROPERTIES
    FIXTURES_REQUIRED testmac_core_tv
    LABELS "cuphy-cp;requires-tvs;requires-gpu"
    ENVIRONMENT "cuBB_SDK=${CUBB_HOME}")
