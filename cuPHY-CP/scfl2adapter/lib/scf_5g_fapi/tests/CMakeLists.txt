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

# The target-SNR codec is version-independent. Keep it outside the 10.04 gate so
# every test preset compiles and exercises the wire contract.
add_executable(test_bfw_target_snr
    test_bfw_target_snr.cpp)

target_link_libraries(test_bfw_target_snr PRIVATE
    scf::scf_5g_fapi_h
    sdk::options
    sdk::warnings)

target_link_system_libraries(test_bfw_target_snr PRIVATE
    GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(test_bfw_target_snr
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS cuphy-cp)

# Header-only RX_DATA.ind TB compact (no FAPI 10.04 fields).
add_executable(test_rx_data_tb_pack test_rx_data_tb_pack.cpp)
target_include_directories(test_rx_data_tb_pack PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(test_rx_data_tb_pack PRIVATE sdk::options sdk::warnings)
target_link_system_libraries(test_rx_data_tb_pack PRIVATE GTest::gtest_main)
# PRE_TEST: TSan on aarch64 aborts under ASLR ("unexpected memory mapping") if the
# binary runs at POST_BUILD; run_ctest.sh runs ctest under setarch -R.
gtest_discover_tests(test_rx_data_tb_pack
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS cuphy-cp)

# ---------------------------------------------------------------------------
# SRS parser tests — built with and without the SCF_FAPI_10_04_SRS option.
# ---------------------------------------------------------------------------

if(ENABLE_TESTS)

add_executable(test_srs_pdu_parser
    test_srs_pdu_parser.cpp
    test_srs_pdu_checks.cpp
    test_stubs.cpp)

target_include_directories(test_srs_pdu_parser PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${PROJECT_SOURCE_DIR}/../cuphyl2adapter/lib/nvPHY
    ${PROJECT_SOURCE_DIR}/../cuphydriver/include)

# This target reuses legacy stubs and nvPHY/nvIPC headers that are not
# warning-clean under sdk::warnings; keep the project language/build options.
target_link_libraries(test_srs_pdu_parser PRIVATE
    sdk::options
    scf_5g_fapi_validate
    scf::scf_5g_fapi_h
    slot_command
    slot_command_test_support
    nvlog_static)

target_link_system_libraries(test_srs_pdu_parser PRIVATE GTest::gtest_main)

gtest_discover_tests(test_srs_pdu_parser
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS cuphy-cp)

# Beam-list capacity check (pure, header-only).
add_executable(test_beam_list_checks test_beam_list_checks.cpp)
target_include_directories(test_beam_list_checks PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
# sdk::warnings intentionally omitted: slot_command.hpp includes aerial-fh-driver/oran.hpp,
# whose GNU zero-length arrays trigger -Werror=pedantic (same as test_srs_pdu_parser).
target_link_libraries(test_beam_list_checks PRIVATE sdk::options slot_command)
target_link_system_libraries(test_beam_list_checks PRIVATE GTest::gtest_main)
gtest_discover_tests(test_beam_list_checks
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS cuphy-cp)

endif()

# ---------------------------------------------------------------------------
# scf_5g_fapi unit tests — single executable covering all test suites.
# ---------------------------------------------------------------------------

# These tests use FAPI-10.04-only fields (nPDUsOfEachType, DL_TTI_NPDUS_IDX_*),
# so they only compile when SCF_FAPI_10_04 is enabled.
if(ENABLE_TESTS AND SCF_FAPI_10_04)

add_executable(test_scfl2adapter
    test_tti_dispatch.cpp
    test_pdsch_pdu_parser.cpp
    test_ssb_pdu_parser.cpp
    test_pucch_pdu_parser.cpp
    test_prach_pdu_parser.cpp
    test_prach_dop.cpp
    test_prach_module_view.cpp
    test_pdcch_pdu_parser.cpp
    test_uci_config_parser.cpp
    test_pusch_ue_grouping.cpp
    test_pusch_pdu_validate.cpp
    test_lbrm.cpp
    test_l1_limits.cpp
    test_stubs.cpp
    test_slot_config_tlv_parser.cpp
    test_ul_msg_ownership.cpp
    # Parser under test compiled directly: it lives in the heavyweight scf_5g_fapi
    # sources, so pull just this translation unit in rather than linking that target.
    ${CMAKE_CURRENT_SOURCE_DIR}/../scf_5g_fapi_slot_config_tlv_parser.cpp)

target_include_directories(test_scfl2adapter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    # nvPHY public headers (nv_phy_mac_transport.hpp, nv_phy_config_option.hpp, etc.)
    # Not linking against the full nvphy target (avoids CUDA/gRPC) — just the include path.
    ${PROJECT_SOURCE_DIR}/../cuphyl2adapter/lib/nvPHY
    # ulpi_profile.hpp (try_allocate_ulpi_base_ue_id) used by the PUSCH parser.
    ${PROJECT_SOURCE_DIR}/../cuphydriver/include)

target_link_libraries(test_scfl2adapter PRIVATE
    scf_5g_fapi_uci_config_parser
    scf_5g_fapi_validate
    scf::scf_5g_fapi_h
    slot_command
    slot_command_test_support
    nvlog_static)

target_link_system_libraries(test_scfl2adapter PRIVATE
    GTest::gtest_main)

gtest_discover_tests(test_scfl2adapter PROPERTIES LABELS cuphy-cp)

endif()
