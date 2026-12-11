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

include_guard(GLOBAL)

include(${aerial_sdk_SOURCE_DIR}/cmake/cubb-utils.cmake)

function(target_link_dpdk target visibility)
    if(NOT visibility MATCHES "^(PUBLIC|PRIVATE|INTERFACE)$")
        message(
            FATAL_ERROR
                "target_link_dpdk requires VISIBILITY argument (PUBLIC, PRIVATE, or INTERFACE). Usage: target_link_dpdk(target PUBLIC|PRIVATE|INTERFACE)"
        )
    endif()

    set(DPDK_VISIBILITY ${visibility})

    target_compile_definitions(${target} ${DPDK_VISIBILITY} ALLOW_EXPERIMENTAL_API)
    target_compile_options(${target} ${DPDK_VISIBILITY} ${DPDK_CFLAGS})
    target_include_directories(${target} SYSTEM ${DPDK_VISIBILITY} ${DPDK_INCLUDE_DIRS})
    target_link_directories(${target} ${DPDK_VISIBILITY} ${DPDK_LIBRARY_DIRS})
    target_link_dpdk_pmd_directories(${target})
    # Wrap DPDK libs in --no-as-needed / --as-needed so unused PMD archives still link.
    target_link_options(${target} ${DPDK_VISIBILITY} -Wl,--no-as-needed)
    target_link_system_libraries(
        ${target}
        ${DPDK_VISIBILITY}
        ${DPDK_LIBRARIES}
        rte_net_mlx5
        rte_bus_pci
        rte_bus_vdev
        rte_common_mlx5
        rte_bus_auxiliary)
    target_link_options(${target} ${DPDK_VISIBILITY} -Wl,--as-needed)
endfunction()
