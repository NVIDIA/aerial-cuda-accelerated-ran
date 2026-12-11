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

set(CMAKE_C_COMPILER gcc)
set(CMAKE_CXX_COMPILER g++)
if(CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "x86_64")
    set(AERIAL_ARCH_TUNE_FLAGS -march=x86-64 -mssse3)
elseif(CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "aarch64")
    set(AERIAL_ARCH_TUNE_FLAGS -march=armv8-a)
else()
    message(FATAL_ERROR "Unsupported manylinux CPU architecture: ${CMAKE_HOST_SYSTEM_PROCESSOR}")
endif()
set(AERIAL_FORTIFY_LEVEL "2" CACHE STRING "_FORTIFY_SOURCE level")
set(AERIAL_STACK_PROTECTOR "strong" CACHE STRING "Stack protector mode")
include("${CMAKE_CURRENT_LIST_DIR}/../../../cuPHY/cmake/toolchains/hardening.cmake")
