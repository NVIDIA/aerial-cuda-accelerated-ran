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

cmake_minimum_required(VERSION 3.12 FATAL_ERROR)

if ("${ARCH}" STREQUAL "aarch64")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -D_GNU_SOURCE \
    -Werror=return-type -DALLOW_EXPERIMENTAL_API")
else ()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -D_GNU_SOURCE \
    -Werror=return-type -DALLOW_EXPERIMENTAL_API  -mcmodel=medium")
endif()

set(CMAKE_C_FLAGS ${CMAKE_CXX_FLAGS})

# The RU emulator runs as its own process and every one of its cell-indexed arrays is
# private to its translation units, but it embeds aerial-fh's Packet_Statistics, whose
# methods are compiled out of line in aerial-fh. Both sides must therefore agree on
# STAT_ARRAY_CELL_SIZE = MAX(MAX_CELLS_PER_SLOT, API_MAX_NUM_CELLS). The override is only
# applied in ENABLE_20C builds, where API_MAX_NUM_CELLS is 32 and any value <= 32 keeps
# that size at 32. In the no-ENABLE_20C fallback API_MAX_NUM_CELLS is 16 and aerial-fh
# compiles with MAX_CELLS_PER_SLOT = 20, so any override would change the layout.
# ENABLE_64C builds already allow more cells, so the override is skipped there too.
set(ACAR_RU_EMULATOR_MAX_CELLS 32 CACHE STRING
    "Maximum cells supported by the RU emulator; must be <= 32")

if(ACAR_RU_EMULATOR_MAX_CELLS GREATER 32)
    message(FATAL_ERROR
        "ACAR_RU_EMULATOR_MAX_CELLS (${ACAR_RU_EMULATOR_MAX_CELLS}) must be <= 32; "
        "larger values change STAT_ARRAY_CELL_SIZE and break the aerial-fh "
        "Packet_Statistics layout the prebuilt library was compiled with")
endif()

set(RU_EMULATOR_COMMON_SOURCES
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/ru_emulator.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/utils.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/config_parser.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/fh.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/oran.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/tv_parser.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/cplane_rx_cores.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/uplane_rx_cores.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/setup.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/pdsch.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/pbch.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/pdcch.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/csirs.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/packet_timings.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/standalone.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/timing_utils.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/sectionid_validation.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/ulpi_a.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/mlbf/mlbf_mi.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/mlbf/mlbf_mi_tv.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator/mlbf/mlbf_mi_worker.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../../cuphycontroller/src/ulpi_profile_parse.cpp
            )


function(link_target target)
    # ----------------------------------------------------------------------
    #  Cell-count ceiling. PRIVATE on purpose: consumers that link the RU emulator
    #  alongside libraries built at the default ceiling (dlc_test_bench links both
    #  ru_emulator_common and cuphydriver) must opt in per source file instead of
    #  inheriting this for their whole target.
    if(ENABLE_20C AND NOT ENABLE_64C)
        target_compile_definitions(${target}
            PRIVATE MAX_CELLS_PER_SLOT_OVERRIDE=${ACAR_RU_EMULATOR_MAX_CELLS})
    endif()

    # ----------------------------------------------------------------------
    #  Include directories
    target_include_directories(${target} PRIVATE /usr/local/include)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ru_emulator)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../cuphycontroller/include)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../cuphydriver/include)
    target_include_directories(${target} PUBLIC ${CUDA_INCLUDE_DIRS})
    target_include_directories(${target} PUBLIC ${HDF5_INCLUDE_DIRS})
    target_include_directories(${target} PRIVATE ${aerial_sdk_SOURCE_DIR}/cuPHY-CP/aerial-fh-driver/include)
    target_include_directories(${target} PRIVATE ${aerial_sdk_SOURCE_DIR}/cuPHY/src/cuphy)

    target_link_libraries(${target} PRIVATE CUDA::cuda_driver)

    #  Libraries
    target_link_libraries(${target} PRIVATE slot_command nvlog yaml aerial-fh cuphyoamlib app_config aerial_sdk_version perf_metrics)
    target_link_system_libraries(${target} PRIVATE NamedType::NamedType tl::expected)
    target_link_libraries(${target} PRIVATE  ${HDF5_C_LIBRARIES})

#Link to DOCA shared libraries
if (DOCA_GPU_DPDK)
    target_link_libraries(${target} PRIVATE -L${DOCA_LIBRARY_DIRS} -ldoca_gpunetio -ldoca_common -ldoca_argp -ldoca_eth)
endif(DOCA_GPU_DPDK)

    target_link_libraries(${target} PRIVATE -Wl,--no-as-needed)

    if(${SUBMODULE_BUILD})
        target_compile_definitions(${target} PRIVATE SUBMODULE_BUILD=1)
    endif()

    target_compile_options(${target} PRIVATE ${AERIAL_ARCH_TUNE_FLAGS})
endfunction()
