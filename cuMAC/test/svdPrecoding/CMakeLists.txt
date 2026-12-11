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

########################################################################
# test_svdPrecoding
add_executable(test_svdPrecoding
    test_svdPrecoding.cpp
    dummy.cu
)
target_include_directories(test_svdPrecoding PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/4T4R
    ${HDF5_CXX_INCLUDE_DIRS}
)
target_link_libraries(test_svdPrecoding PRIVATE
    cumac
    ${HDF5_CXX_LIBRARIES}
    GTest::gtest
    CUDA::cudart
)
target_compile_options(test_svdPrecoding PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)
add_test(NAME test_svdPrecoding COMMAND test_svdPrecoding)
