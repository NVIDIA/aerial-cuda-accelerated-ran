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

# Add example executable
add_executable(sls_chan_ex
    dummy.cu
    sls_chan_ex.cpp
)

# Link against required libraries
target_link_libraries(sls_chan_ex
    PRIVATE
    gpu3gppchan
    CUDA::cudart
    CUDA::curand
)

# Include directories
target_include_directories(sls_chan_ex
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${YAML_CPP_INCLUDE_DIRS}
    ../../src  # Relative path to gpu3gppchan source
    ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES}
)

gpu3gppchan_stage_example_hdf5(sls_chan_ex)
