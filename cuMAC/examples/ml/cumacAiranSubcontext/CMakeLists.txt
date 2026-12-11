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

add_subdirectory(cumacAiranInference)

add_executable(cumacAiranSubcontext)
target_sources(cumacAiranSubcontext PRIVATE
    main.cpp
    ../trtEngine.cpp
    ../airanInferenceWorkload.cpp
    ../cumacAiranSubcontext.cpp
    ../airanTvUtil.cpp
)
target_link_libraries(cumacAiranSubcontext PRIVATE cumac_airan_inference CUDA::cudart CUDA::cuda_driver ${HDF5_CXX_LIBRARIES} ${NVINFER} ${NVONNXPARSER} nvlog nvipc)
target_include_directories(cumacAiranSubcontext PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${cumac_SOURCE_DIR}/src
    ${cumac_SOURCE_DIR}/examples/tools
    ${HDF5_CXX_INCLUDE_DIRS}
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

# Same infConfig.yaml / pt_to_onnx.py fallback as the trtEngine benchmark so the
# unit test runs with zero arguments from anywhere (resolves the bundled config
# in the source tree when none is found in the CWD or next to the binary).
target_compile_definitions(cumacAiranSubcontext PRIVATE CUMAC_ML_DIR="${CMAKE_CURRENT_SOURCE_DIR}/..")

# Self-checking tests of model kind "airan_inference" (CTest): both engines at 16 and 100 rows in every I/O mode, on a
# synthetic multilayer perceptron that the test checks against a CPU reference (exit code 1 on a mismatch). -k turns "this
# platform cannot run it" (no CUDA device, GDRCopy unusable for -i gdr, compute capability below 8.0 for -b cuda) into a
# CTest skip (exit code 77). Every case has its own TV and model file, so the cases can run in parallel (ctest -j).
foreach (AIRAN_BACKEND cuda tensorrt)
    foreach (AIRAN_ROWS 16 100)
        foreach (AIRAN_IO device host gdr)
            set(AIRAN_TEST cumacAiranSubcontext_inference_${AIRAN_BACKEND}_b${AIRAN_ROWS}_${AIRAN_IO})
            add_test(NAME ${AIRAN_TEST}
                COMMAND cumacAiranSubcontext -c ${CMAKE_CURRENT_SOURCE_DIR}/../infConfig.yaml -b ${AIRAN_BACKEND}
                        -B ${AIRAN_ROWS} -i ${AIRAN_IO} -t ${AIRAN_TEST}.h5 -s 2 -n 50 -k
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
            set_tests_properties(${AIRAN_TEST} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
        endforeach ()
    endforeach ()
endforeach ()
