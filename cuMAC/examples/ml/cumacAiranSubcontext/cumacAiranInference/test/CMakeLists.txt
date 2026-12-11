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

# Unit tests of cumac_airan_inference. The CPU-only tests (layout, ring, arenas with fake memory, MLP file, digests) run
# anywhere; the session tests need a CUDA device and TensorRT and skip without them.

# The Python MLP file writer (airan_mlp.py); skipped (exit code 77) without NumPy.
find_package(Python3 COMPONENTS Interpreter QUIET)
if (Python3_Interpreter_FOUND)
    add_test(NAME test_airan_mlp_py
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/test_airan_mlp.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(test_airan_mlp_py PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()

# GPU time per slot of each engine (not a CTest; see bench_airanEngines.cpp). It does not use GTest.
add_executable(bench_cumacAiranInference bench_airanEngines.cpp)
target_link_libraries(bench_cumacAiranInference PRIVATE cumac_airan_inference CUDA::cuda_driver)
if (TARGET sdk::warnings)
    target_link_libraries(bench_cumacAiranInference PRIVATE sdk::options sdk::warnings)
endif()

find_package(GTest QUIET)
if (NOT GTest_FOUND)
    message(STATUS "cumac_airan_inference: GTest not found, unit tests not built")
    return()
endif()

add_executable(test_cumacAiranInference
    test_airanArena.cpp
    test_airanCudaEngine.cpp
    test_airanIoPlan.cpp
    test_airanMlp.cpp
    test_airanRing.cpp
    test_airanSession.cpp
    test_airanUtil.cpp
)
target_link_libraries(test_cumacAiranInference PRIVATE
    cumac_airan_inference
    fmt::fmt
    GTest::gtest
    GTest::gtest_main
    CUDA::cudart
)
if (TARGET sdk::warnings)
    target_link_libraries(test_cumacAiranInference PRIVATE sdk::options sdk::warnings)
endif()
add_test(NAME test_cumacAiranInference COMMAND test_cumacAiranInference WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(test_cumacAiranInference PROPERTIES TIMEOUT 900)
