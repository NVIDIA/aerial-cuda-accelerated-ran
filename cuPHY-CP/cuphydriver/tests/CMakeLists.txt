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

# ---------------------------------------------------------------------------
# cuphydriver unit tests — single executable covering all test suites.
#
# The driver's own objects (PhyChannel, the aggregators, SlotMapDl) need a
# phydriver_handle, a GpuDevice and a CUDA stream to construct, so they cannot
# be instantiated here. Tests in this target therefore cover header-only logic
# and helpers extracted from the driver so they take plain values or are
# templated over the aggregator type. Adding a test that needs the whole
# cuphydriver library linked in is a sign the logic under test has not been
# extracted far enough.
# ---------------------------------------------------------------------------

add_executable(test_cuphydriver
    ${CMAKE_CURRENT_LIST_DIR}/../src/downlink/ml_bfw_config_loader.cpp
    test_ml_bfw_config_loader.cpp
    test_bfw_completion_gate.cpp
    test_bit_utils.cpp
    test_dbt_pdu_layout.cpp
    test_pucch_capacity.cpp
    test_slot_map_release.cpp
    test_slot_cell_membership.cpp
    test_order_rx_counts.cpp
    test_pusch_ulpi_split.cpp
    test_oran_ul_cplane.cpp
    test_ulpia_cplane_rx.cpp
    test_ulpia_st9_rx.cpp
    test_ulpia_st10_rx.cpp
    test_ulpia_meas_conv.cpp
    test_fill_regions.cpp)

target_include_directories(test_cuphydriver PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../include
    ${CMAKE_CURRENT_LIST_DIR}/../src/downlink
    ${CUPHYDRIVER_HOME}/../../cuPHY/src/cuphy)

target_include_directories(test_cuphydriver SYSTEM PRIVATE
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

target_link_libraries(test_cuphydriver PRIVATE
    sdk::options
    sdk::warnings)

# slot_command.hpp (the PUSCH slot parameters) as SYSTEM too: it predates sdk::warnings and is not
# clean under it, and the ULPI-A measurement tests build real pusch_params.
target_link_system_libraries(test_cuphydriver PRIVATE
    slot_command)

# GTest through target_link_system_libraries so its headers arrive as SYSTEM
# (-isystem) and sdk::warnings keeps -Werror on our sources only. Same pattern
# as test_scfl2adapter and the nvPHY test targets.
target_link_system_libraries(test_cuphydriver PRIVATE
    GTest::gtest_main
    yaml-cpp)

# oran.hpp (the O-RAN wire structs) through target_link_system_libraries as well: the header
# predates sdk::warnings and is not clean under it.
target_link_system_libraries(test_cuphydriver PRIVATE
    aerial-fh::oran_h)

# generic_kernel_functions.hpp (the fill-kernel launch helper) takes a gsl-lite span.
target_link_system_libraries(test_cuphydriver PRIVATE
    gsl-lite::gsl-lite)

# bfw_completion_gate.hpp declares its verdict with WISE_ENUM_CLASS. The container
# provides wise_enum under /usr/local/include, so link the target for its include
# path only when it exists -- same guard the nvPHY tests use for tl::expected.
if (TARGET wise_enum::wise_enum)
    target_link_system_libraries(test_cuphydriver PRIVATE wise_enum::wise_enum)
endif()

# Registered with add_test rather than gtest_discover_tests so the cuphy-cp label
# actually lands. gtest_discover_tests re-emits its PROPERTIES arguments into a
# generated file with the list unquoted, so "parallel;cuphy-cp" arrives there as
# two arguments and "cuphy-cp" is read as a property name instead of a second
# label -- the tests then never appear in the cuphy-cp ctest lane. Every test in
# this repository that does carry the label uses the pattern below.
add_test(
    NAME cuphydriver.unit_tests
    COMMAND test_cuphydriver --gtest_output=xml:test_cuphydriver.xml
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(cuphydriver.unit_tests PROPERTIES LABELS "parallel;cuphy-cp")
