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

cmake_minimum_required(VERSION 3.25 FATAL_ERROR)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/Dpdk.cmake)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_subdirectory(lib)

if(ENABLE_TESTS AND ACAR_BUILD_ORAN_TESTS)
    add_subdirectory(tests)
endif()

# Static checks. Each call is a no-op unless its ENABLE_* option is ON. Format checks cover every
# file in this tree, including headers that no target lists.
enable_clang_format(oran_tree DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
enable_cmake_format(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

set(_oran_static_check_targets)
foreach(_oran_target IN ITEMS oran fapi_test_helpers oran_fapi_tests)
    if(TARGET ${_oran_target})
        enable_clang_tidy(${_oran_target})
        enable_cppcheck(${_oran_target})
        list(APPEND _oran_static_check_targets ${_oran_target})
    endif()
endforeach()

# Aggregate target so CI can build only the instrumented oran targets (not the full tree).
# Self-maintaining: adding a target to the loop above picks it up. Only defined when analysis is on
# so a misconfigured preset fails loudly ("unknown target") instead of silently building nothing.
if(ENABLE_CLANG_TIDY OR ENABLE_CPPCHECK)
    if(NOT _oran_static_check_targets)
        message(FATAL_ERROR "static_check_targets: no oran targets exist to instrument")
    endif()
    add_custom_target(static_check_targets)
    add_dependencies(static_check_targets ${_oran_static_check_targets})
    message(STATUS "static_check_targets: ${_oran_static_check_targets}")
endif()
