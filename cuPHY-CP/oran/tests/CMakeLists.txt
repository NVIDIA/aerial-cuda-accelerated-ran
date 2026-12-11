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

enable_testing()

add_library(fapi_test_helpers STATIC fapi_test_helpers.cpp)
add_library(aerial::fapi_test_helpers ALIAS fapi_test_helpers)
target_include_directories(fapi_test_helpers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_system_libraries(fapi_test_helpers PUBLIC GTest::gtest)
target_link_libraries(fapi_test_helpers PUBLIC sdk::warnings sdk::options aerial::oran)
# aerial::oran links DPDK PRIVATE; this header reaches <rte_ether.h>.
target_link_dpdk(fapi_test_helpers PRIVATE)

add_executable(
    oran_fapi_tests
    bfw_utils_tests.cpp
    oran_tests.cpp
    oran_utils_tests.cpp
    oran_sample_tests.cpp
    cplane_message_tests.cpp
    cplane_extension_tests.cpp
    cplane_beam_tests.cpp
    cplane_test_helpers.cpp
    cplane_dl_chunk_tests.cpp
    cplane_dl_conversion_tests.cpp
    cplane_to_uplane_tests.cpp
    cplane_mux_tests.cpp
    cplane_port_tests.cpp
    cplane_ul_chunk_tests.cpp
    cplane_ul_order_prb_tests.cpp
    cplane_ul_conversion_tests.cpp
    cplane_generator_tests.cpp
    packet_header_tests.cpp
    numerology_tests.cpp
    tdd_symbol_pattern_tests.cpp
    dpdk_buf_tests.cpp
    csi_rs_utils_tests.cpp
    ssb_utils_tests.cpp
    pdcch_utils_tests.cpp
    prach_utils_tests.cpp
    pmi_beam_utils_tests.cpp
    port_mask_tests.cpp
    srs_utils_tests.cpp
    modcomp_utils_tests.cpp
    ulpi_ext_utils_tests.cpp
    cplane_dl_modcomp_tests.cpp
    cplane_modcomp_section_tests.cpp
    oran_common_tests.cpp
    dpdk_env.cpp)
add_executable(aerial::oran_fapi_tests ALIAS oran_fapi_tests)
target_link_cuda(oran_fapi_tests)
target_link_system_libraries(oran_fapi_tests PRIVATE GTest::gtest_main)
target_link_libraries(oran_fapi_tests PRIVATE sdk::warnings sdk::options aerial::fapi_test_helpers)
target_link_system_libraries(oran_fapi_tests PRIVATE nvlog)
# dpdk_env.cpp calls rte_eal_init/rte_eal_cleanup; aerial::oran links DPDK PRIVATE.
target_link_dpdk(oran_fapi_tests PRIVATE)

add_test(
    NAME oran_fapi.all_tests
    COMMAND $<TARGET_FILE:oran_fapi_tests> --gtest_output=xml:oran_fapi_tests.xml
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(
    oran_fapi.all_tests PROPERTIES LABELS "parallel;cuphy-cp;oran_lib;sanitizer-oran"
                                   PROJECT_BUILD_TARGETS oran_fapi_tests)
sdk_register_test_build_targets()
