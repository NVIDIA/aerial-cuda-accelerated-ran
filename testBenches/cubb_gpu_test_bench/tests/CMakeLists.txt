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

cmake_minimum_required(VERSION 3.25)

# This entry point also runs the replay contract tests without a GPU or CUDA build.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    project(cubb_setup_replay_tests LANGUAGES C CXX)
    enable_testing()
    find_package(HDF5 REQUIRED COMPONENTS C)
endif()
if(NOT TARGET sdk::options)
    include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/CompileOptions.cmake")
endif()

add_executable(cubb_setup_replay_test setup_replay_test.cpp ../setup_replay.cpp)
target_include_directories(cubb_setup_replay_test PRIVATE .. ${HDF5_INCLUDE_DIRS})
target_link_libraries(cubb_setup_replay_test PRIVATE sdk::options sdk::warnings ${HDF5_C_LIBRARIES})
add_test(NAME cubb_setup_replay_cpu COMMAND cubb_setup_replay_test)

# CPU regression: physical SM IDs may be sparse and exceed partition-visible counts.
add_executable(cubb_sm_id_diagnostics_test sm_id_diagnostics_test.cpp)
target_include_directories(cubb_sm_id_diagnostics_test
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(cubb_sm_id_diagnostics_test PRIVATE sdk::options sdk::warnings)
add_test(NAME cubb_sm_id_diagnostics_cpu COMMAND cubb_sm_id_diagnostics_test)
set_tests_properties(cubb_sm_id_diagnostics_cpu PROPERTIES LABELS "cpu;cubb-benchmark")

if(NOT Python3_EXECUTABLE)
    foreach(venv IN ITEMS "../../perf/.venv" "../../../.venv")
        if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/${venv}/bin/python")
            set(Python3_EXECUTABLE "${CMAKE_CURRENT_LIST_DIR}/${venv}/bin/python")
            break()
        endif()
    endforeach()
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME cubb_setup_policy_python
    COMMAND "${Python3_EXECUTABLE}" -B -m unittest test_setup_policy)
set_tests_properties(cubb_setup_policy_python PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../../perf")
add_test(NAME cubb_dual_proc_python
    COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover -s tests)
set_tests_properties(cubb_dual_proc_python PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../../perf/cuPHYcuMAC_dualProc")

add_executable(cubb_bfw_mi_math_test bfw_mi_test.cpp)
target_include_directories(cubb_bfw_mi_math_test PRIVATE ..)
target_link_libraries(cubb_bfw_mi_math_test PRIVATE sdk::options sdk::warnings)
add_test(NAME cubb_bfw_mi_math_cpu COMMAND cubb_bfw_mi_math_test)
set_tests_properties(cubb_bfw_mi_math_cpu PROPERTIES LABELS "cpu;ml-bfw")

add_test(NAME cubb_ml_bfw_mi_cpu
    COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_LIST_DIR}/../../perf/ml_bfw/test_perf_ml_bfw_mi.py")
set_tests_properties(cubb_ml_bfw_mi_cpu PROPERTIES LABELS "cpu;ml-bfw;python")

add_test(NAME cubb_mps_gpu_selection_python
    COMMAND "${Python3_EXECUTABLE}" -B -m unittest
        test_tdd_mps_gpu_selection test_fdd_power_execute test_mps_startup)
set_tests_properties(cubb_mps_gpu_selection_python PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../../perf")

if(TARGET cubb_gpu_test_bench AND ENABLE_CUMAC)
    add_executable(cubb_cumac_preparation_test cumac_preparation_test.cpp
        $<TARGET_OBJECTS:cubb_gpu_test_bench_workers>)
    get_target_property(BENCHMARK_INCLUDES cubb_gpu_test_bench INCLUDE_DIRECTORIES)
    get_target_property(BENCHMARK_LIBRARIES cubb_gpu_test_bench LINK_LIBRARIES)
    target_include_directories(cubb_cumac_preparation_test SYSTEM PRIVATE .. ${BENCHMARK_INCLUDES})
    target_link_libraries(cubb_cumac_preparation_test PRIVATE
        sdk::options sdk::warnings ${BENCHMARK_LIBRARIES})
    add_test(NAME cubb_cumac_preparation_gpu
        COMMAND cubb_cumac_preparation_test
            "${aerial_sdk_SOURCE_DIR}/cuMAC/testVectors/4T4R_type0Alloc/TV_cumac_F08-MC-CC-8PC_DL.h5"
            "${aerial_sdk_SOURCE_DIR}/cuPHY/nvlog/config/nvlog_config.yaml")
    set_tests_properties(cubb_cumac_preparation_gpu PROPERTIES
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 90 LABELS "gpu;cumac;requires-gpu")
endif()

if(TARGET cubb_gpu_test_bench)
    if(ACAR_ENABLE_ML_BFW)
        add_test(NAME cubb_bfw_mi_integration_gpu
            COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_LIST_DIR}/bfw_mi_integration_test.py"
                "$<TARGET_FILE:cubb_gpu_test_bench>" "${aerial_sdk_SOURCE_DIR}")
        set_tests_properties(cubb_bfw_mi_integration_gpu PROPERTIES
            SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600
            LABELS "gpu;ml-bfw;requires-gpu;requires-tvs")
    endif()
    add_executable(cubb_cuphy_preparation_test cuphy_preparation_test.cpp
        $<TARGET_OBJECTS:cubb_gpu_test_bench_workers>
        $<TARGET_OBJECTS:cubb_gpu_test_bench_phy_workers>)
    get_target_property(BENCHMARK_INCLUDES cubb_gpu_test_bench INCLUDE_DIRECTORIES)
    get_target_property(BENCHMARK_LIBRARIES cubb_gpu_test_bench LINK_LIBRARIES)
    target_include_directories(cubb_cuphy_preparation_test SYSTEM PRIVATE .. ${BENCHMARK_INCLUDES})
    target_link_libraries(cubb_cuphy_preparation_test PRIVATE
        sdk::options sdk::warnings ${BENCHMARK_LIBRARIES})
    add_test(NAME cubb_cuphy_preparation_gpu
        COMMAND cubb_cuphy_preparation_test
            "${aerial_sdk_SOURCE_DIR}/testVectors/TVnr_ULMIX_8648_PRACH_gNB_CUPHY_s0p0.h5"
            "${aerial_sdk_SOURCE_DIR}/cuPHY/nvlog/config/nvlog_config.yaml")
    set_tests_properties(cubb_cuphy_preparation_gpu PROPERTIES
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 90 LABELS "gpu;cuphy;requires-gpu")
    foreach(channel IN ITEMS PDSCH PDCCH CSIRS SSB MAC)
        if(channel STREQUAL "MAC" AND NOT ENABLE_CUMAC)
            continue()
        endif()
        string(TOLOWER "${channel}" channel_lower)
        add_test(NAME cubb_slot_pattern_${channel_lower}_gpu
            COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_LIST_DIR}/slot_pattern_test.py"
                "$<TARGET_FILE:cubb_gpu_test_bench>" "${aerial_sdk_SOURCE_DIR}"
                --case "${channel}")
        set_tests_properties(cubb_slot_pattern_${channel_lower}_gpu PROPERTIES
            SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180 LABELS "gpu;slot-pattern;requires-gpu")
    endforeach()
endif()
