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

add_library(aerial_containers INTERFACE)
add_library(aerial::containers ALIAS aerial_containers)

target_sources(
    aerial_containers
    INTERFACE FILE_SET
              HEADERS
              BASE_DIRS
              include
              FILES
              include/aerial/containers/flat_map.hpp)

target_link_system_libraries(aerial_containers INTERFACE wise_enum::wise_enum phmap::phmap)

if(ENABLE_TESTS)
    add_subdirectory(tests)
endif()
