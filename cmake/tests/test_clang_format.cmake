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

# Run inside the development container: cmake -DMODULE_UNDER_TEST=$PWD/cmake/ClangFormat.cmake
# -DTEST_ROOT=/tmp/clang-format-test -P cmake/tests/test_clang_format.cmake

if(NOT DEFINED MODULE_UNDER_TEST OR NOT DEFINED TEST_ROOT)
    message(FATAL_ERROR "MODULE_UNDER_TEST and TEST_ROOT are required")
endif()
find_program(CLANG_FORMAT NAMES clang-format REQUIRED)
file(MAKE_DIRECTORY "${TEST_ROOT}/source/opted" "${TEST_ROOT}/source/outside")
file(WRITE "${TEST_ROOT}/source/.clang-format" "BasedOnStyle: LLVM\n")
file(WRITE "${TEST_ROOT}/source/opted/file.cpp" "int  main( ){return 0;}\n")
file(WRITE "${TEST_ROOT}/source/outside/file.cpp" "int  outside =  0;\n")
file(
    WRITE "${TEST_ROOT}/source/CMakeLists.txt"
    [=[
cmake_minimum_required(VERSION 3.25)
project(clang_format_fixture NONE)
include("${MODULE_UNDER_TEST}")
enable_clang_format(scoped DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/opted")
]=])
execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${TEST_ROOT}/source" -B "${TEST_ROOT}/build"
            "-DMODULE_UNDER_TEST=${MODULE_UNDER_TEST}" -DENABLE_CLANG_FORMAT=ON
    RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "Fixture configure failed")
endif()
file(READ "${TEST_ROOT}/source/opted/file.cpp" before)
file(READ "${TEST_ROOT}/source/outside/file.cpp" outside_before)
execute_process(
    COMMAND "${CMAKE_COMMAND}" --build "${TEST_ROOT}/build" --target clang-format-all
    RESULT_VARIABLE result
    OUTPUT_QUIET ERROR_QUIET)
if(result EQUAL 0)
    message(FATAL_ERROR "Diagnostic target accepted unformatted C++")
endif()
file(READ "${TEST_ROOT}/source/opted/file.cpp" after_check)
if(NOT before STREQUAL after_check)
    message(FATAL_ERROR "Diagnostic target rewrote C++")
endif()
foreach(target IN ITEMS scoped-clang-format-fix clang-format-fix-all)
    file(WRITE "${TEST_ROOT}/source/opted/file.cpp" "${before}")
    execute_process(COMMAND "${CMAKE_COMMAND}" --build "${TEST_ROOT}/build" --target "${target}"
                    RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "${target} failed")
    endif()
    file(READ "${TEST_ROOT}/source/opted/file.cpp" after_fix)
    file(READ "${TEST_ROOT}/source/outside/file.cpp" outside_after)
    if(before STREQUAL after_fix OR NOT outside_before STREQUAL outside_after)
        message(FATAL_ERROR "${target} must rewrite opted-in files only")
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" --build "${TEST_ROOT}/build" --target
                            clang-format-all RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "Diagnostic target failed after ${target}")
    endif()
endforeach()
message(STATUS "Clang-format diagnostic/fix scope regression passed")
