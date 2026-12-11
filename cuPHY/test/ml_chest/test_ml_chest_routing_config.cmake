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

# CTest script: configure the production plan definitions without CUDA or a compiler.
cmake_minimum_required(VERSION 3.25)
if (NOT DEFINED CUPHY_CMAKE_FILE OR NOT DEFINED TEST_ROOT OR TEST_ROOT STREQUAL "")
    message(FATAL_ERROR "CUPHY_CMAKE_FILE and a nonempty TEST_ROOT are required")
endif()
file(READ "${CUPHY_CMAKE_FILE}" contents)
string(FIND "${contents}" "set(ACAR_ML_CHEST_PLAN_MAX_PRBS " begin)
set(end_marker "target_compile_definitions(cuphy_ml_chest_plan_config INTERFACE \${_ml_chest_plan_definitions})")
string(FIND "${contents}" "${end_marker}" end)
if (begin LESS 0 OR end LESS_EQUAL begin)
    message(FATAL_ERROR "Cannot locate the production ML-based ChEst plan configuration")
endif()
string(LENGTH "${end_marker}" end_length)
math(EXPR length "${end} + ${end_length} - ${begin}")
string(SUBSTRING "${contents}" ${begin} ${length} plan_block)

set(source_dir "${TEST_ROOT}/source")
file(MAKE_DIRECTORY "${source_dir}")
file(WRITE "${source_dir}/plan-config.cmake" "${plan_block}\n")
file(WRITE "${source_dir}/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.25)
project(ml_chest_routing_fixture LANGUAGES NONE)
include("${CMAKE_CURRENT_LIST_DIR}/plan-config.cmake")

get_target_property(actual cuphy_ml_chest_plan_config INTERFACE_COMPILE_DEFINITIONS)
set(expected "")
foreach(index RANGE 0 3)
    list(GET EXPECTED_PLAN ${index} prb)
    list(APPEND expected "MLBASED_PLAN_${index}_MAX_PRB=${prb}")
endforeach()
foreach(index RANGE 0 3)
    list(GET EXPECTED_ROUTING ${index} ceiling)
    list(APPEND expected "MLBASED_PLAN_${index}_ROUTING_MAX_PRB=${ceiling}")
endforeach()
if (NOT "${actual}" STREQUAL "${expected}")
    message(FATAL_ERROR "Unexpected plan definitions: '${actual}', expected '${expected}'")
endif()
]=])

# check_routing(<name> <routing> <should_pass> [<expected routing>]): configure the production block with
# ACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS = <routing> (AUTO: the plan table's default)
function(check_routing name routing should_pass)
    set(expected_plan "32;64;128;273")
    set(expected_routing "${routing}")
    if (ARGC GREATER 3)
        set(expected_routing "${ARGV3}")
    endif()
    set(build_dir "${TEST_ROOT}/${name}")
    file(REMOVE_RECURSE "${build_dir}")
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${source_dir}" -B "${build_dir}"
        "-DACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS=${routing}"
        "-DEXPECTED_PLAN=${expected_plan}"
        "-DEXPECTED_ROUTING=${expected_routing}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if (should_pass)
        if (NOT "${result}" STREQUAL "0")
            message(FATAL_ERROR "${name}: valid routing failed (${result})\n${output}\n${error}")
        endif()
        message(STATUS "${name}: accepted with exact decimal compile definitions")
    else()
        if ("${result}" STREQUAL "0")
            message(FATAL_ERROR "${name}: invalid routing was accepted: ${routing}")
        endif()
        if (NOT "${error}" MATCHES "ACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS entry")
            message(FATAL_ERROR "${name}: configure failed outside routing validation\n${output}\n${error}")
        endif()
        message(STATUS "${name}: rejected by routing validation")
    endif()
endfunction()

check_routing(leading-zero-032 "032;48;116;273" OFF)
check_routing(leading-zero-048 "32;048;116;273" OFF)
check_routing(canonical-decimal "32;48;116;273" ON)
check_routing(default-margin "0;0;0;0" ON)
# AUTO: the table routes exactly up to each plan's physical ceiling (no edge margin)
check_routing(auto "AUTO" ON "32;64;128;273")
check_routing(above-plan "33;64;128;273" OFF)
