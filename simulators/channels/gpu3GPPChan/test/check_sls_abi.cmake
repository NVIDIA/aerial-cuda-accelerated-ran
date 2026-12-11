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

# An ABI-1 direct-construction client must never resolve its old class symbols
# to ABI-2 code: its allocation and member offsets describe a smaller object.
set(nm_options --defined-only --demangle)
if(LIBRARY_TYPE STREQUAL "SHARED_LIBRARY")
    list(APPEND nm_options --dynamic)
endif()
execute_process(
    COMMAND "${NM}" ${nm_options} "${LIBRARY}"
    RESULT_VARIABLE status
    OUTPUT_VARIABLE symbols
    ERROR_VARIABLE error)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Could not inspect SLS ABI symbols: ${error}")
endif()
if(symbols MATCHES "[ \n]slsChan<float, float2>::")
    message(FATAL_ERROR "ABI-1 concrete SLS symbols remain exported")
endif()
if(NOT symbols MATCHES "gpu3gppchan::slsChan<float, float2>::slsChan\\(")
    message(FATAL_ERROR "Missing ABI-2 concrete SLS constructor")
endif()

# The link-level configuration includes optional K-factor control. Both entry points
# must reject old-header callers before interpreting the changed layout.
if(symbols MATCHES "(createStatisChanModelFloat|statisChanModel<float, float2>::statisChanModel)\\([^\n]*[ ,](gpu3gppchan::abi_v2::)?LinkLevelConfig const\\*")
    message(FATAL_ERROR "Previous LinkLevelConfig construction symbols remain exported")
endif()
foreach(entry "createStatisChanModelFloat" "statisChanModel<float, float2>::statisChanModel")
    if(NOT symbols MATCHES "${entry}\\([^\n]*gpu3gppchan::abi_v3::LinkLevelConfig const\\*")
        message(FATAL_ERROR "Missing versioned LinkLevelConfig construction symbol: ${entry}")
    endif()
endforeach()

# SONAME 4 protects direct clients built against older configuration layouts.
if(LIBRARY_TYPE STREQUAL "SHARED_LIBRARY")
    execute_process(COMMAND "${READELF}" -d "${LIBRARY}"
        RESULT_VARIABLE status OUTPUT_VARIABLE dynamic ERROR_VARIABLE error)
    if(NOT status EQUAL 0 OR NOT dynamic MATCHES "SONAME[^\n]*\\[libgpu3gppchan\\.so\\.4\\]")
        message(FATAL_ERROR "Missing ABI-4 SONAME for direct native clients: ${error}")
    endif()
endif()
