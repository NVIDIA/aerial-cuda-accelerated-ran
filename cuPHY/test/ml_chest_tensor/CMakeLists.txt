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

enable_language(CUDA)

add_executable(ml_chest_tensor_tests ml_chest_tensor_tests.cu)
set_target_properties(ml_chest_tensor_tests PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON)
target_include_directories(ml_chest_tensor_tests SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/src/cuphy/ml_chest/model/third_party/core)
target_link_libraries(ml_chest_tensor_tests PRIVATE
    CUDA::cuda_driver
    CUDA::cudart
    gtest
    gtest_main
    sdk::options
    sdk::warnings)
target_link_cuda(ml_chest_tensor_tests)

add_test(NAME ml_chest_tensor_tests COMMAND ml_chest_tensor_tests)
set_tests_properties(ml_chest_tensor_tests PROPERTIES LABELS "gpu;mlbased")
cuphy_label_gpu_tests(ml_chest_tensor_tests)
