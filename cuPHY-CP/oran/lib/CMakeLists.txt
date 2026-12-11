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

include(GenerateExportHeader)

add_library(oran STATIC)
add_library(aerial::oran ALIAS oran)

target_sources(
    oran
    PRIVATE src/bfw_store.cpp
            src/bfw_utils.cpp
            src/cplane_to_uplane.cpp
            src/cplane_utils.cpp
            src/cplane_message.cpp
            src/cplane_generator.cpp
            src/fapi_to_cplane.cpp
            src/fapi_to_cplane_dl.cpp
            src/fapi_to_cplane_ul.cpp
            src/numerology.cpp
            src/dpdk_buf.cpp
            src/csi_rs_utils.cpp
            src/ssb_utils.cpp
            src/pdcch_utils.cpp
            src/prach_utils.cpp
            src/pmi_beam_utils.cpp
            src/srs_utils.cpp
            src/modcomp_utils.cpp
            src/tlv_helpers.cpp
            src/ulpi_ext_utils.cpp
    PUBLIC FILE_SET
           HEADERS
           BASE_DIRS
           include
           FILES
           include/oran/bfw_store.hpp
           include/oran/bfw_utils.hpp
           include/oran/cplane_generator.hpp
           include/oran/oran_common.hpp
           include/oran/oran_errors.hpp
           include/oran/cplane_to_uplane.hpp
           include/oran/oran_buf.hpp
           include/oran/vec_buf.hpp
           include/oran/cplane_types.hpp
           include/oran/cplane_utils.hpp
           include/oran/cplane_message.hpp
           include/oran/fapi_to_cplane.hpp
           include/oran/dpdk_buf.hpp
           include/oran/numerology.hpp
           include/oran/csi_rs_utils.hpp
           include/oran/ssb_utils.hpp
           include/oran/pdcch_utils.hpp
           include/oran/pmi_beam_utils.hpp
           include/oran/prach_utils.hpp
           include/oran/srs_utils.hpp
           include/oran/modcomp_utils.hpp
           include/oran/tlv_helpers.hpp
           include/oran/ulpi_ext_utils.hpp)
target_link_cuda(oran)
# Public headers pull types from aerial::containers and aerial::common — those links are PUBLIC.
# nvlog stays PRIVATE: no public oran header may include nvlog. fmt and tl::expected have no
# re-exporter, so PUBLIC.
target_link_libraries(
    oran
    PUBLIC aerial::containers aerial::common
    PRIVATE sdk::options sdk::warnings)
target_link_system_libraries(oran PRIVATE wise_enum::wise_enum nvlog)
# NVLOG*_FMT expands VectorCAST _Pragma() at each call site, so -Wunknown-pragmas fires even with
# nvlog as a SYSTEM include; disable it until nvlog removes those pragmas from the macro path. Set
# per source: a target-level flag comes before the -Wall that sdk::warnings adds, and compilers that
# apply warning flags in order let -Wall turn the warning back on. Source options come last.
get_target_property(_oran_sources oran SOURCES)
set_property(
    SOURCE ${_oran_sources}
    APPEND
    PROPERTY COMPILE_OPTIONS -Wno-unknown-pragmas)
target_link_system_libraries(
    oran
    PUBLIC
    fmt::fmt
    NamedType::NamedType
    gsl-lite::gsl-lite
    CUDA::cudart
    CUDA::cuda_driver
    scf_5g_fapi_h
    oran_h
    tl::expected)
target_link_dpdk(oran PRIVATE)

target_include_directories(
    oran
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/oran/details
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>)

set_target_properties(
    oran
    PROPERTIES VERSION ${AERIAL_COMMON_VERSION}
               CXX_VISIBILITY_PRESET hidden
               VISIBILITY_INLINES_HIDDEN YES)

install(
    TARGETS oran
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin)

install(
    DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/oran
    DESTINATION include/
    COMPONENT dev
    FILES_MATCHING
    PATTERN "*.hpp"
    PATTERN "*.h")

generate_export_header(oran EXPORT_FILE_NAME
                       ${CMAKE_CURRENT_BINARY_DIR}/include/oran/oran_export.hpp)

target_sources(oran PUBLIC FILE_SET HEADERS BASE_DIRS ${CMAKE_CURRENT_BINARY_DIR}/include FILES
                           ${CMAKE_CURRENT_BINARY_DIR}/include/oran/oran_export.hpp)

install(
    FILES ${CMAKE_CURRENT_BINARY_DIR}/include/oran/oran_export.hpp
    DESTINATION include/oran
    COMPONENT dev)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(oran PUBLIC ORAN_STATIC_DEFINE)
endif()
