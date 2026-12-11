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
# test_pusch_utils
add_executable(test_pusch_utils test_pusch_utils.cpp)
target_include_directories(test_pusch_utils PRIVATE
                           ${PROJECT_SOURCE_DIR}/examples/common
                           ${PROJECT_SOURCE_DIR}/src/cuphy_channels)
target_link_libraries(test_pusch_utils cuphy CUDA::cudart gtest gtest_main)
add_test(NAME test_pusch_utils COMMAND test_pusch_utils)

########################################################################
# Host-only CSI-P2 setup bounds checks; no CUDA context or test vectors required.
add_executable(test_pusch_csi2_validation test_pusch_csi2_validation.cpp)
# Legacy pipeline headers are not yet compatible with sdk::warnings.
target_include_directories(test_pusch_csi2_validation SYSTEM PRIVATE
                           ${PROJECT_SOURCE_DIR}/examples/common
                           ${PROJECT_SOURCE_DIR}/src/cuphy
                           ${PROJECT_SOURCE_DIR}/src/cuphy_channels)
target_link_libraries(test_pusch_csi2_validation PRIVATE
                      cuphy_channels gtest gtest_main sdk::options sdk::warnings)
add_test(NAME test_pusch_csi2_validation COMMAND test_pusch_csi2_validation)

########################################################################
# test_pusch_tb_fapi_pack
# Mixed host+GPU binary: the payload-only D2H tests need a CUDA device (they
# skip if none is present), while the pack-loop dest tests are host-only. The
# whole binary is labeled requires-gpu so CPU-only ctest lanes exclude it;
# the tradeoff is that the host-only pack-loop coverage is not exercised in
# GPU-less lanes. Splitting the host-only tests into a separate binary would
# recover that coverage but is left out of this labeling change.
add_executable(test_pusch_tb_fapi_pack test_pusch_tb_fapi_pack.cpp)
target_include_directories(test_pusch_tb_fapi_pack PRIVATE
                           ${PROJECT_SOURCE_DIR}/src/cuphy_channels)
target_link_libraries(test_pusch_tb_fapi_pack PRIVATE CUDA::cuda_driver gtest gtest_main sdk::options sdk::warnings)
add_test(NAME test_pusch_tb_fapi_pack COMMAND test_pusch_tb_fapi_pack)
cuphy_label_gpu_tests(test_pusch_tb_fapi_pack)

########################################################################
# test_pusch_graph_blueprint (host-only; no CUDA context / TV fixtures)
add_executable(test_pusch_graph_blueprint test_pusch_graph_blueprint.cpp)
target_include_directories(test_pusch_graph_blueprint PRIVATE
                           ${PROJECT_SOURCE_DIR}/src/cuphy_channels
                           ${PROJECT_SOURCE_DIR}/src/cuphy)
target_link_libraries(test_pusch_graph_blueprint gtest gtest_main)
add_test(NAME test_pusch_graph_blueprint COMMAND test_pusch_graph_blueprint)
