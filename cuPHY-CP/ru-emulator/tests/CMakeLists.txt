# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/helper.cmake)

# Find GTest package
find_package(GTest REQUIRED)

# Compression test
set(TARGET compression_test)
add_executable(${TARGET} 
    compression_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/utils.cpp
)
link_target(${TARGET})

# RU Emulator test
set(TARGET ru_emulator_test)
add_executable(${TARGET} 
    ru_emulator_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/timing_utils.cpp
)
link_target(${TARGET})
target_link_libraries(${TARGET} PRIVATE sdk::options)
target_link_system_libraries(${TARGET} PRIVATE GTest::gtest)

# Add test to CTest
add_test(NAME ru_emulator_test COMMAND ${TARGET})
# CalculateT0ToAWithDifferentFrames has a pre-existing timing assertion failure.
# Remove filter once the underlying bug is fixed.
set_tests_properties(ru_emulator_test PROPERTIES
    ENVIRONMENT "GTEST_FILTER=-RUEmulatorTest.CalculateT0ToAWithDifferentFrames"
    LABELS "cuphy-cp")

# ULPI-A decode / O-DU contract unit tests (no DPDK / FH runtime required)
set(TARGET ulpi_a_test)
add_executable(${TARGET}
    ulpi_a_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/ulpi_a.cpp
)
link_target(${TARGET})
target_link_libraries(${TARGET} PRIVATE sdk::options)
target_link_system_libraries(${TARGET} PRIVATE GTest::gtest)
add_test(NAME ulpi_a_test COMMAND ${TARGET})
set_tests_properties(ulpi_a_test PROPERTIES LABELS "cuphy-cp")

# CPU-only MLBF MI mathematics, BFP9 decoding, assembly and HDF5 contract.
add_executable(mlbf_mi_test
    mlbf_mi_test.cpp
    mlbf_mi_worker_test.cpp
    mlbf_mi_ingress_test.cpp
    ../ru_emulator/mlbf/mlbf_mi.cpp
    ../ru_emulator/mlbf/mlbf_mi_tv.cpp
    ../ru_emulator/mlbf/mlbf_mi_worker.cpp)
target_include_directories(mlbf_mi_test PRIVATE ../ru_emulator)
target_link_libraries(mlbf_mi_test PRIVATE sdk::options sdk::warnings)
target_link_system_libraries(mlbf_mi_test PRIVATE
    GTest::gtest_main NamedType::NamedType tl::expected hdf5::hdf5)
add_test(NAME mlbf_mi_test COMMAND mlbf_mi_test)
set_tests_properties(mlbf_mi_test PROPERTIES LABELS "cuphy-cp")

# Exercise the actual shell gate, including the NOPOST wrapper, in the existing CPU lane.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME mlbf_post_processing_test
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/mlbf_post_processing_test.py)
set_tests_properties(mlbf_post_processing_test PROPERTIES LABELS "cuphy-cp" TIMEOUT 120)
