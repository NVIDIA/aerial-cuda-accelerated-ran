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
project(ml_bfw_loader_fixture LANGUAGES C CXX)

include("${SDK_SOURCE_DIR}/cmake/CompileOptions.cmake")
include(CTest)

# Evaluate the actual production property blocks, not copies of their logic.
function(apply_production_block path marker)
    file(READ "${path}" contents)
    string(FIND "${contents}" "${marker}" start)
    if (start LESS 0)
        message(FATAL_ERROR "Production loader block not found: ${marker}")
    endif()
    string(SUBSTRING "${contents}" ${start} -1 tail)
    string(FIND "${tail}" "endif()" end)
    if (end LESS 0)
        message(FATAL_ERROR "Production loader block is incomplete: ${marker}")
    endif()
    math(EXPR length "${end} + 7")
    string(SUBSTRING "${tail}" 0 ${length} block)
    cmake_language(EVAL CODE "${block}")
endfunction()

set(fixture_source "${CMAKE_CURRENT_LIST_DIR}/test_ml_bfw_loader_fixture.cpp")
add_library(cuphy "${fixture_source}")
add_library(loader_fixture::cuphy ALIAS cuphy)
target_compile_definitions(cuphy PRIVATE ML_BFW_LOADER_CALLER)
target_include_directories(cuphy PRIVATE "${SDK_SOURCE_DIR}/cuPHY/src/cuphy")
target_link_libraries(cuphy PRIVATE sdk::options sdk::warnings)
target_link_system_libraries(cuphy PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(cuphy PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

apply_production_block("${SDK_SOURCE_DIR}/cuPHY/src/cuphy/CMakeLists.txt"
    "# Add automatic runtime discovery")

if (ACAR_ENABLE_ML_BFW)
    add_library(ml_bfw_runtime SHARED "${fixture_source}")
    add_library(loader_fixture::runtime ALIAS ml_bfw_runtime)
    target_compile_definitions(ml_bfw_runtime PRIVATE ML_BFW_LOADER_RUNTIME ML_BFW_LOADER_ID=7)
    target_link_libraries(ml_bfw_runtime PRIVATE sdk::options sdk::warnings)
    set_target_properties(ml_bfw_runtime PROPERTIES OUTPUT_NAME "_ml_bfw_runtime"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/model")
    apply_production_block("${SDK_SOURCE_DIR}/cuPHY/src/cuphy/ml_bfw/CMakeLists.txt"
        "# dlopen() runs in cuphy")
    install(TARGETS ml_bfw_runtime LIBRARY DESTINATION lib)
endif()

# ID 42 independently identifies an intentional override instead of ID 7.
add_library(ml_bfw_override SHARED "${fixture_source}")
add_library(loader_fixture::override ALIAS ml_bfw_override)
target_compile_definitions(ml_bfw_override PRIVATE ML_BFW_LOADER_RUNTIME ML_BFW_LOADER_ID=42)
target_link_libraries(ml_bfw_override PRIVATE sdk::options sdk::warnings)
set_target_properties(ml_bfw_override PROPERTIES OUTPUT_NAME "_ml_bfw_runtime"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/override")

add_executable(loader_probe "${fixture_source}")
target_link_libraries(loader_probe PRIVATE loader_fixture::cuphy sdk::options sdk::warnings)
set_target_properties(loader_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    INSTALL_RPATH "$ORIGIN/../lib")
install(TARGETS cuphy LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
install(TARGETS loader_probe RUNTIME DESTINATION bin)

get_target_property(build_rpath cuphy BUILD_RPATH)
get_target_property(install_rpath cuphy INSTALL_RPATH)
get_target_property(link_options cuphy LINK_OPTIONS)
if (ACAR_ENABLE_ML_BFW AND BUILD_SHARED_LIBS)
    if (NOT build_rpath STREQUAL "$<TARGET_FILE_DIR:ml_bfw_runtime>"
        OR NOT install_rpath STREQUAL "$ORIGIN"
        OR NOT link_options STREQUAL "LINKER:--enable-new-dtags")
        message(FATAL_ERROR "Enabled shared build lost its loader settings")
    endif()
elseif (build_rpath OR install_rpath OR link_options)
    message(FATAL_ERROR "Disabled or static build acquired MLBF loader settings")
endif()

file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/paths.txt"
    CONTENT "$<TARGET_FILE:loader_probe>\n$<TARGET_FILE:ml_bfw_override>\n")
