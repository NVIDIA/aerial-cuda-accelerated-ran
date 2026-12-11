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

include_guard(GLOBAL)

# Call after add_test() and set_tests_properties(), in the test's directory. CMake < 3.28 cannot
# query test properties across directories. Defer collection to the end of this directory, then
# assemble the aggregate at the project root.
function(sdk_register_test_build_targets)
    cmake_language(DEFER CALL _sdk_collect_directory_test_build_targets)
endfunction()

function(_sdk_collect_directory_test_build_targets)
    if(NOT ACAR_TEST_BUILD_LABEL)
        return()
    endif()
    get_property(
        tests
        DIRECTORY
        PROPERTY TESTS)
    foreach(test IN LISTS tests)
        get_property(
            labels
            TEST "${test}"
            PROPERTY LABELS)
        if(NOT "${ACAR_TEST_BUILD_LABEL}" IN_LIST labels)
            continue()
        endif()
        if("${ACAR_TEST_BUILD_LABEL}" STREQUAL "sanitizer-oran" AND "requires-tvs" IN_LIST labels)
            message(
                FATAL_ERROR "Selected sanitizer-oran test '${test}' must not carry requires-tvs")
        endif()
        get_property(
            required_targets
            TEST "${test}"
            PROPERTY PROJECT_BUILD_TARGETS)
        if(NOT required_targets)
            message(FATAL_ERROR "Selected test '${test}' must set PROJECT_BUILD_TARGETS")
        endif()
        foreach(required_target IN LISTS required_targets)
            if(NOT TARGET "${required_target}")
                message(
                    FATAL_ERROR
                        "Test '${test}' names unknown PROJECT_BUILD_TARGETS target '${required_target}'"
                )
            endif()
            set_property(GLOBAL APPEND PROPERTY SDK_TEST_BUILD_TARGETS "${required_target}")
        endforeach()
    endforeach()
endfunction()

# CMake supplies the transitive dependency closure. Only selected tests must provide metadata:
# unrelated legacy tests remain unchanged.
function(sdk_add_test_build_target target)
    get_property(build_targets GLOBAL PROPERTY SDK_TEST_BUILD_TARGETS)
    list(REMOVE_DUPLICATES build_targets)
    if(NOT build_targets)
        message(FATAL_ERROR "No build targets registered for test label '${ACAR_TEST_BUILD_LABEL}'")
    endif()
    add_custom_target("${target}")
    add_dependencies("${target}" ${build_targets})
    message(STATUS "Test build label '${ACAR_TEST_BUILD_LABEL}': ${build_targets}")
endfunction()
