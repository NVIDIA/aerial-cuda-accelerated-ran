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

########################################################################
# test_uciOnPusch_segLLRs1
add_executable(test_uciOnPusch_segLLRs1 test_uciOnPusch_segLLRs1.cpp dummy.cu)
target_include_directories(test_uciOnPusch_segLLRs1 PRIVATE ${PROJECT_SOURCE_DIR}/src/cuphy)
target_link_libraries(test_uciOnPusch_segLLRs1 cuphy gtest gtest_main CUDA::cudart CUDA::cuda_driver)
target_compile_options(test_uciOnPusch_segLLRs1 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
                       -lineinfo
                       >)
add_test(NAME test_uciOnPusch_segLLRs1 COMMAND test_uciOnPusch_segLLRs1)
cuphy_label_gpu_tests(test_uciOnPusch_segLLRs1)
