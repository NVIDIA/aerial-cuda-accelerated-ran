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

# CTest script: evaluates the production search-path blocks with CPU-only fixtures.
if (NOT CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Run the loader regression inside the Linux Aerial container")
endif()
if (NOT DEFINED CUPHY_CMAKE_FILE OR NOT DEFINED RUNTIME_CMAKE_FILE OR NOT DEFINED TEST_ROOT)
    message(FATAL_ERROR "CUPHY_CMAKE_FILE, RUNTIME_CMAKE_FILE and TEST_ROOT are required")
endif()
get_filename_component(sdk_cmake_dir "${CUPHY_CMAKE_FILE}/../../../../cmake" ABSOLUTE)
find_program(readelf NAMES readelf llvm-readelf REQUIRED)

function(read_production_block path begin_marker end_marker result)
    file(READ "${path}" contents)
    string(FIND "${contents}" "${begin_marker}" begin)
    string(FIND "${contents}" "${end_marker}" end)
    if (begin LESS 0 OR end LESS_EQUAL begin)
        message(FATAL_ERROR "Cannot locate loader search-path block in ${path}")
    endif()
    math(EXPR length "${end} - ${begin}")
    string(SUBSTRING "${contents}" ${begin} ${length} block)
    set(${result} "${block}" PARENT_SCOPE)
endfunction()
read_production_block("${CUPHY_CMAKE_FILE}"
    "# ML-based ChEst loader search paths." "# End ML-based ChEst loader search paths." install_block)
read_production_block("${RUNTIME_CMAKE_FILE}"
    "# ML-based ChEst build loader search path." "# End ML-based ChEst build loader search path." build_block)

function(run_checked)
    execute_process(COMMAND ${ARGN} WORKING_DIRECTORY "${case_dir}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "Command failed (${result}): ${ARGN}\n${output}\n${error}")
    endif()
endfunction()

function(run_loader filename expected)
    run_checked("${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH --unset=LD_PRELOAD
        "${probe}" "${filename}" "${expected}")
endfunction()

foreach(shared IN ITEMS OFF ON)
    foreach(enabled IN ITEMS OFF ON)
        foreach(with_runtime IN ITEMS OFF ON)
            set(case_dir "${TEST_ROOT}/shared-${shared}-enabled-${enabled}-runtime-${with_runtime}")
            set(source_dir "${case_dir}/source")
            set(build_dir "${case_dir}/build")
            file(REMOVE_RECURSE "${case_dir}")
            file(MAKE_DIRECTORY "${source_dir}")
            file(WRITE "${source_dir}/install-path.cmake" "${install_block}")
            file(WRITE "${source_dir}/build-path.cmake" "${build_block}")
            file(WRITE "${source_dir}/runtime.cpp" [=[
extern "C" { extern int ml_chest_fixture_value; int ml_chest_fixture_value = FIXTURE_VALUE; }
]=])
            file(WRITE "${source_dir}/loader.cpp" [=[
#include <cstdio>
#include <dlfcn.h>
#include "ml_library_path.hpp"
extern "C" int chest_load(const char* filename, int expected);
extern "C" int chest_load(const char* filename, int expected)
{
    void* handle = dlopen(filename, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        if (expected == -1) { return 0; }
        std::fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    auto* value = static_cast<int*>(dlsym(handle, "ml_chest_fixture_value"));
    const bool matches = value != nullptr && *value == expected;
    bool warned{};
    const auto loaded = cuphy::detail::loadedLibraryPath(
        handle, filename, dlinfo, dlerror, [&warned](const char*) { warned = true; });
    return dlclose(handle) == 0 && matches && !warned && !loaded.empty() ? 0 : 1;
}
]=])
            file(WRITE "${source_dir}/main.cpp" [=[
#include <cstdlib>
extern "C" int chest_load(const char* filename, int expected);
int main(int argc, char** argv) { return argc == 3 ? chest_load(argv[1], std::atoi(argv[2])) : 1; }
]=])
            file(WRITE "${source_dir}/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.25)
project(ml_chest_loader_fixture LANGUAGES CXX)
set(ENABLE_CPPCHECK OFF CACHE BOOL "Fixture has no cppcheck targets")
include("${SDK_CMAKE_DIR}/CompileOptions.cmake")
add_library(cuphy loader.cpp)
add_library(loader_test::cuphy ALIAS cuphy)
target_link_libraries(cuphy PRIVATE sdk::options sdk::warnings)
target_include_directories(cuphy PRIVATE "${SDK_CMAKE_DIR}/../cuPHY/src/cuphy")
target_link_system_libraries(cuphy PRIVATE ${CMAKE_DL_LIBS})
set_property(TARGET cuphy PROPERTY LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
include("${CMAKE_CURRENT_LIST_DIR}/install-path.cmake")
install(TARGETS cuphy LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)

if (ACAR_ENABLE_ML_CHEST AND WITH_RUNTIME)
    set(runtime_target ml_chest_runtime)
else()
    set(runtime_target external_runtime)
endif()
add_library(${runtime_target} SHARED runtime.cpp)
add_library(loader_test::runtime ALIAS ${runtime_target})
target_link_libraries(${runtime_target} PRIVATE sdk::options sdk::warnings)
target_compile_definitions(${runtime_target} PRIVATE FIXTURE_VALUE=42)
set_target_properties(${runtime_target} PROPERTIES OUTPUT_NAME ml_chest_runtime
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/model/$<CONFIG>")
install(TARGETS ${runtime_target} LIBRARY DESTINATION lib)
if (TARGET ml_chest_runtime)
    include("${CMAKE_CURRENT_LIST_DIR}/build-path.cmake")
endif()

add_library(override_runtime SHARED runtime.cpp)
add_library(loader_test::override ALIAS override_runtime)
target_link_libraries(override_runtime PRIVATE sdk::options sdk::warnings)
target_compile_definitions(override_runtime PRIVATE FIXTURE_VALUE=84)
set_target_properties(override_runtime PROPERTIES OUTPUT_NAME ml_chest_runtime
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/override")

add_executable(loader_probe main.cpp)
target_link_libraries(loader_probe PRIVATE loader_test::cuphy sdk::options sdk::warnings)
if (BUILD_SHARED_LIBS)
    # Locate cuphy itself; model discovery belongs to cuphy's production RUNPATH.
    set_property(TARGET loader_probe PROPERTY INSTALL_RPATH "$ORIGIN/../lib")
endif()
install(TARGETS loader_probe RUNTIME DESTINATION bin)

get_target_property(build_rpath cuphy BUILD_RPATH)
get_target_property(install_rpath cuphy INSTALL_RPATH)
get_target_property(link_options cuphy LINK_OPTIONS)
if (ACAR_ENABLE_ML_CHEST AND BUILD_SHARED_LIBS)
    if (NOT install_rpath STREQUAL "$ORIGIN" OR NOT link_options STREQUAL "LINKER:--enable-new-dtags")
        message(FATAL_ERROR "Enabled shared build lost its install loader settings")
    endif()
    if (WITH_RUNTIME)
        if (NOT build_rpath STREQUAL "$<TARGET_FILE_DIR:ml_chest_runtime>")
            message(FATAL_ERROR "Build RUNPATH lost the runtime target directory")
        endif()
    elseif (build_rpath)
        message(FATAL_ERROR "Absent runtime acquired a build search path")
    endif()
elseif (build_rpath OR install_rpath OR link_options)
    message(FATAL_ERROR "Disabled or static build acquired ML ChEst loader settings")
endif()
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/paths-$<CONFIG>.cmake" CONTENT
    "set(probe \"$<TARGET_FILE:loader_probe>\")\nset(runtime_file \"$<TARGET_FILE:${runtime_target}>\")\nset(override_file \"$<TARGET_FILE:override_runtime>\")\n")
]=])
            run_checked("${CMAKE_COMMAND}" -S "${source_dir}" -B "${build_dir}"
                "-DSDK_CMAKE_DIR=${sdk_cmake_dir}" "-DBUILD_SHARED_LIBS=${shared}"
                "-DACAR_ENABLE_ML_CHEST=${enabled}" "-DWITH_RUNTIME=${with_runtime}"
                "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}" -DCMAKE_BUILD_TYPE=Release)
            run_checked("${CMAKE_COMMAND}" --build "${build_dir}" --config Release --parallel 2)
            include("${build_dir}/paths-Release.cmake")
            run_loader("${runtime_file}" 42)
            run_loader("${override_file}" 84)
            file(RELATIVE_PATH relative "${case_dir}" "${runtime_file}")
            run_loader("./${relative}" 42)
            run_loader("./missing_ml_chest_runtime.so" -1)

            if (shared AND enabled AND with_runtime)
                run_loader(libml_chest_runtime.so 42)
                get_filename_component(override_dir "${override_file}" DIRECTORY)
                run_checked("${CMAKE_COMMAND}" -E env --unset=LD_PRELOAD
                    "LD_LIBRARY_PATH=${override_dir}" "${probe}" libml_chest_runtime.so 84)
            else()
                run_loader(libml_chest_runtime.so -1)
            endif()

            run_checked("${CMAKE_COMMAND}" --install "${build_dir}" --config Release --prefix "${case_dir}/stage")
            file(RENAME "${case_dir}/stage" "${case_dir}/relocated")
            file(RENAME "${build_dir}" "${case_dir}/hidden-build")
            set(probe "${case_dir}/relocated/bin/loader_probe")
            set(runtime_file "${case_dir}/relocated/lib/libml_chest_runtime.so")
            run_loader("${runtime_file}" 42)
            if (shared AND enabled)
                run_loader(libml_chest_runtime.so 42)
            else()
                run_loader(libml_chest_runtime.so -1)
            endif()
            if (shared)
                execute_process(COMMAND "${readelf}" -d "${case_dir}/relocated/lib/libcuphy.so"
                    RESULT_VARIABLE elf_result OUTPUT_VARIABLE elf_info ERROR_VARIABLE elf_error)
                if (NOT elf_result EQUAL 0 OR elf_info MATCHES "${build_dir}" OR
                    elf_info MATCHES "NEEDED[^\n]*libml_chest_runtime")
                    message(FATAL_ERROR "Invalid installed loader metadata:\n${elf_info}\n${elf_error}")
                endif()
                if (enabled AND NOT elf_info MATCHES "\\(RUNPATH\\).*\\$ORIGIN")
                    message(FATAL_ERROR "Installed RUNPATH is not relocatable:\n${elf_info}")
                endif()
            endif()
            message(STATUS "ML ChEst loader: shared=${shared}, enabled=${enabled}, runtime=${with_runtime} passed")
        endforeach()
    endforeach()
endforeach()
