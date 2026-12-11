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

# This entry point is a CTest script, not an includeable CMake module.
if (NOT CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "The library-search smoke test requires a Linux ELF loader")
endif()

function(checked_command)
    execute_process(COMMAND ${ARGN}
        WORKING_DIRECTORY "${TEST_BINARY_DIR}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "Loader test command failed (${result}): ${ARGN}\n${output}\n${error}")
    endif()
endfunction()

file(MAKE_DIRECTORY "${TEST_BINARY_DIR}")
set(fixture "${CMAKE_CURRENT_LIST_DIR}/test_library_search")
foreach(mode IN ITEMS shared_on shared_off static_on)
    set(enabled ON)
    set(shared ON)
    if (mode STREQUAL "shared_off")
        set(enabled OFF)
    elseif (mode STREQUAL "static_on")
        set(shared OFF)
    endif()
    set(build "${TEST_BINARY_DIR}/${mode}")
    set(prefix "${build}/installed")
    checked_command("${CMAKE_COMMAND}" -G "Unix Makefiles" -S "${fixture}" -B "${build}"
        "-DSDK_SOURCE_DIR=${SDK_SOURCE_DIR}" "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}"
        "-DACAR_ENABLE_ML_BFW=${enabled}" "-DBUILD_SHARED_LIBS=${shared}"
        "-DCMAKE_INSTALL_PREFIX=${prefix}" -DENABLE_CPPCHECK=OFF)
    # A targeted consumer build must produce the enabled runtime, even after a
    # previous all-target build. Keep the override outside this dependency chain.
    checked_command("${CMAKE_COMMAND}" --build "${build}" --target clean)
    checked_command("${CMAKE_COMMAND}" --build "${build}" --target loader_probe --parallel 2)
    if (enabled AND NOT EXISTS "${build}/model/lib_ml_bfw_runtime.so")
        message(FATAL_ERROR "Targeted consumer build omitted the enabled ML-BFW runtime")
    elseif (NOT enabled AND EXISTS "${build}/model/lib_ml_bfw_runtime.so")
        message(FATAL_ERROR "Disabled build unexpectedly produced the ML-BFW runtime")
    endif()
    checked_command("${CMAKE_COMMAND}" --build "${build}" --target ml_bfw_override --parallel 2)
    file(STRINGS "${build}/paths.txt" paths)
    list(GET paths 0 probe)
    list(GET paths 1 override)

    if (mode STREQUAL "shared_on")
        # The unrelated working directory contains neither model nor caller.
        checked_command("${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH
            "${probe}" lib_ml_bfw_runtime.so 7)
        checked_command("${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH
            "${probe}" "${build}/model/lib_ml_bfw_runtime.so" 7)
        file(RELATIVE_PATH relative "${TEST_BINARY_DIR}" "${build}/model/lib_ml_bfw_runtime.so")
        checked_command("${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH
            "${probe}" "./${relative}" 7)
        checked_command("${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH
            "${probe}" "./missing_ml_bfw_runtime.so" -1)

        find_program(readelf NAMES readelf llvm-readelf REQUIRED)
        execute_process(COMMAND "${readelf}" -d "${build}/lib/libcuphy.so"
            RESULT_VARIABLE result OUTPUT_VARIABLE elf ERROR_VARIABLE error)
        string(FIND "${elf}" "${build}/model" model_path_index)
        if (NOT result EQUAL 0 OR NOT elf MATCHES "\\(RUNPATH\\)"
            OR model_path_index EQUAL -1)
            message(FATAL_ERROR "Expected build-tree DT_RUNPATH missing:\n${elf}\n${error}")
        endif()
        get_filename_component(override_dir "${override}" DIRECTORY)
        checked_command("${CMAKE_COMMAND}" -E env "LD_LIBRARY_PATH=${override_dir}"
            "${probe}" lib_ml_bfw_runtime.so 42)

        checked_command("${CMAKE_COMMAND}" --install "${build}")
        # Copying the installation avoids changing or deleting any existing prefix.
        set(relocated "${build}/relocated")
        file(COPY "${prefix}/" DESTINATION "${relocated}")
        checked_command("${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH
            "${relocated}/bin/loader_probe" lib_ml_bfw_runtime.so 7)
        execute_process(COMMAND "${readelf}" -d "${relocated}/lib/libcuphy.so"
            RESULT_VARIABLE result OUTPUT_VARIABLE elf ERROR_VARIABLE error)
        string(FIND "${elf}" "${build}/model" model_path_index)
        if (NOT result EQUAL 0 OR NOT elf MATCHES "\\(RUNPATH\\).*\\$ORIGIN"
            OR NOT model_path_index EQUAL -1)
            message(FATAL_ERROR "Installed RUNPATH is not relocatable:\n${elf}\n${error}")
        endif()
    else()
        # Disabled/static builds can still use a deliberate absolute external path.
        checked_command("${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH
            "${probe}" "${override}" 42)
    endif()
endforeach()
message(STATUS "ML-BFW library-search smoke tests passed")
