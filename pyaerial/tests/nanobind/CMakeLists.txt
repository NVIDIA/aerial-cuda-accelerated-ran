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

set(PYAERIAL_RESULT_LIFETIME_ABI cpython)
if(ACAR_PYAERIAL_STABLE_ABI)
    set(PYAERIAL_RESULT_LIFETIME_ABI abi3)
endif()
nanobind_add_module(_pyaerial_result_lifetime_test ${PYAERIAL_NANOBIND_ARGS}
    result_lifetime.cpp)
foreach(policy_target IN ITEMS sdk::options sdk::warnings)
    if(TARGET ${policy_target})
        target_link_libraries(_pyaerial_result_lifetime_test PRIVATE ${policy_target})
    endif()
endforeach()
target_include_directories(_pyaerial_result_lifetime_test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../nanobind")
add_test(NAME pyaerial_build_result_lifetime
    COMMAND "${CMAKE_COMMAND}" --build "${CMAKE_BINARY_DIR}" --target _pyaerial_result_lifetime_test)
set_tests_properties(pyaerial_build_result_lifetime PROPERTIES
    FIXTURES_SETUP pyaerial_result_lifetime_ext LABELS "pyaerial" RESOURCE_LOCK pyaerial_build)
add_test(NAME pyaerial_result_lifetime
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/check_result_lifetime.py"
        "$<TARGET_FILE:_pyaerial_result_lifetime_test>" "${PYAERIAL_RESULT_LIFETIME_ABI}")
set_tests_properties(pyaerial_result_lifetime PROPERTIES
    FIXTURES_REQUIRED pyaerial_result_lifetime_ext LABELS "pyaerial")
