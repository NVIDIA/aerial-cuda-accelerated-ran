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
# cuphycontroller configuration unit tests for ML ChEst and ML-BFW settings, ULPI-A profiles, PUCCH
# capacities, and the checked YAML conversion used by the capacity reader.
# ---------------------------------------------------------------------------

add_executable(test_cuphycontroller_config
    test_ml_chest_settings.cpp
    test_ml_bfw_settings.cpp
    test_pucch_capacity_config.cpp
    test_ulpi_profile_parse.cpp
    test_yaml_checked.cpp
    # Reader under test compiled directly: it is one of the cuphycontroller_scf
    # sources, whose siblings pull in CUDA, DPDK and the PHY driver, so pull in
    # just this translation unit rather than linking that target.
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ulpi_profile_parse.cpp)

target_include_directories(test_cuphycontroller_config PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../cuphydriver/include)

# Absolute path to the shipped config directory, which the positive cases read
# so that the file that ships is the file that is tested. Absolute on purpose:
# it keeps the tests independent of the working directory ctest runs them from.
target_compile_definitions(test_cuphycontroller_config PRIVATE
    ULPI_TEST_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../config"
    ML_CHEST_TEST_SDK_ROOT="${aerial_sdk_SOURCE_DIR}"
    ML_BFW_TEST_SDK_ROOT="${aerial_sdk_SOURCE_DIR}")

# sdk::warnings intentionally omitted: the reader logs through NVLOG*_FMT, which
# pulls in fmtlog.h, and that header is not warning-clean (-Werror=unused-parameter
# in its decodeArgs templates). Marking nvlog_static SYSTEM below does not reach it,
# because SystemLink only marks the directories a target owns, not its dependencies'.
# Same rationale as test_config_tlv_decode in scfl2adapter/tests/scf_5g_fapi.
target_link_libraries(test_cuphycontroller_config PRIVATE
    sdk::options)

# nvlog_static carries the NVLOG symbols the reader logs through, and publishes both
# the include directory holding nvlog.h/yaml.hpp and the yaml/yaml-cpp libraries
# behind them, so it is the only functional dependency needed here. System-linked,
# with GoogleTest, to keep their header warnings out of this target.
target_link_system_libraries(test_cuphycontroller_config PRIVATE
    slot_command
    nvlog_static
    GTest::gtest_main)

# NVLOGE_FMT expands VectorCAST _Pragma() at the call site in ulpi_profile_parse.cpp,
# so -Wunknown-pragmas fires even with -isystem on nvlog; disable until NVLOG removes
# those pragmas from the macro path.
target_compile_options(test_cuphycontroller_config PRIVATE -Wno-unknown-pragmas)

include(GoogleTest)
# PRE_TEST: do not exec the binary at POST_BUILD. tsan-arm-debug instruments
# this target, and TSan on aarch64 aborts under ASLR ("unexpected memory
# mapping") when CMake runs --gtest_list_tests at link time. run_ctest.sh
# already wraps ctest in setarch -R for tsan-arm-*; discovery then happens
# in that same address space. Keeps per-case CTest names and the cuphy-cp
# label. CMake 3.18+; this project requires 3.25.
gtest_discover_tests(test_cuphycontroller_config
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS cuphy-cp)
