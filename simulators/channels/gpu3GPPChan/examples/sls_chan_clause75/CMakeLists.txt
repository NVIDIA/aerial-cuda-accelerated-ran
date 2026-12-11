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

# Included by the component's native-test gate, alongside the wrap-around bench.
add_executable(gpu3gppchan_clause75_test sls_clause75_regression.cu)
target_link_libraries(gpu3gppchan_clause75_test PRIVATE
    CUDA::cudart CUDA::cuda_driver CUDA::cufft sdk::options sdk::warnings)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Wrap the export calls before linking, including when HDF5 is static and
    # hidden inside the shared library. Reuse the production objects and flags.
    target_sources(gpu3gppchan_clause75_test PRIVATE $<TARGET_OBJECTS:gpu3gppchan>)
    target_include_directories(gpu3gppchan_clause75_test SYSTEM PRIVATE
        $<TARGET_PROPERTY:gpu3gppchan,INTERFACE_INCLUDE_DIRECTORIES>)
    target_compile_definitions(gpu3gppchan_clause75_test PRIVATE
        $<TARGET_PROPERTY:gpu3gppchan,INTERFACE_COMPILE_DEFINITIONS>)
    target_compile_options(gpu3gppchan_clause75_test PRIVATE
        $<TARGET_PROPERTY:gpu3gppchan,INTERFACE_COMPILE_OPTIONS>)
    target_link_libraries(gpu3gppchan_clause75_test PRIVATE
        $<TARGET_PROPERTY:gpu3gppchan,INTERFACE_LINK_LIBRARIES>)
    target_sources(gpu3gppchan_clause75_test PRIVATE crn_staging_regression.cpp)
    target_link_options(gpu3gppchan_clause75_test PRIVATE "LINKER:--wrap=H5Dwrite"
        "LINKER:--wrap=cuMemGetInfo_v2" "LINKER:--wrap=cuMemcpyDtoHAsync_v2")
    set_target_properties(gpu3gppchan_clause75_test PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
else()
    target_link_libraries(gpu3gppchan_clause75_test PRIVATE gpu3gppchan)
endif()

add_test(NAME gpu3gppchan_clause75 COMMAND gpu3gppchan_clause75_test)
add_test(NAME gpu3gppchan_clause75_gpu COMMAND gpu3gppchan_clause75_test --gpu)
set_tests_properties(gpu3gppchan_clause75 PROPERTIES LABELS "gpu3gppchan")
set_tests_properties(gpu3gppchan_clause75_gpu PROPERTIES
    LABELS "gpu3gppchan;GPU" SKIP_RETURN_CODE 77)

if(TARGET gpu3gppchan_examples)
    add_dependencies(gpu3gppchan_examples gpu3gppchan_clause75_test)
endif()
