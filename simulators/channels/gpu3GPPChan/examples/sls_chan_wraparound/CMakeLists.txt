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

# This CMake file is included only by the root test gate. Keep the native
# source near the system-level examples without making it a normal example
# build dependency.
add_executable(gpu3gppchan_wraparound_mobility_test
    sls_chan_wraparound_ex.cpp)
target_link_libraries(gpu3gppchan_wraparound_mobility_test
    PRIVATE
    gpu3gppchan
    CUDA::cudart
    sdk::options
    sdk::warnings)
target_link_system_library(gpu3gppchan_wraparound_mobility_test
    PRIVATE
    CUDA::cuda_driver)

add_test(
    NAME gpu3gppchan_wraparound_mobility
    COMMAND gpu3gppchan_wraparound_mobility_test)
add_test(
    NAME gpu3gppchan_wraparound_mobility_gpu
    COMMAND gpu3gppchan_wraparound_mobility_test --gpu)
set_tests_properties(
    gpu3gppchan_wraparound_mobility_gpu
    PROPERTIES
    LABELS "gpu3gppchan;GPU;requires-gpu"
    SKIP_RETURN_CODE 77)

# Keep the channel-model test lane independent of cuPHY-CP.
set_tests_properties(gpu3gppchan_wraparound_mobility
    PROPERTIES LABELS "gpu3gppchan")

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    get_target_property(_gpu3gppchan_library_type gpu3gppchan TYPE)
    add_test(NAME gpu3gppchan_sls_abi
        COMMAND ${CMAKE_COMMAND}
            "-DNM=${CMAKE_NM}"
            "-DREADELF=${CMAKE_READELF}"
            "-DLIBRARY_TYPE=${_gpu3gppchan_library_type}"
            "-DLIBRARY=$<TARGET_FILE:gpu3gppchan>"
            -P "${CMAKE_CURRENT_LIST_DIR}/../../test/check_sls_abi.cmake")
    set_tests_properties(gpu3gppchan_sls_abi
        PROPERTIES LABELS "gpu3gppchan")
endif()
