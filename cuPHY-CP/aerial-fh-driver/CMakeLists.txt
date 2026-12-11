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

cmake_minimum_required(VERSION 3.25)
project(aerial-fh LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
ENABLE_TESTING()

if (DEFINED ENV{cuBB_SDK})
    set(CUBB_HOME $ENV{cuBB_SDK})
    message(STATUS "Setting CUBB_HOME to ${CUBB_HOME}")
else()
    message(FATAL_ERROR "You must define cuBB_SDK environment variable")
endif()

if (DEFINED DOCA_PATH)
	message(VERBOSE "DOCA_PATH cmake variable is seen from aeril-fh-drive cmake file doca include dirs Includes: ${DOCA_INCLUDE_DIRS}, Lib Dirs: ${DOCA_LIBRARY_DIRS} Libs:${DOCA_LIBRARIES} Cuda Driver Lib:${CUDA_DRIVER_LIBRARY} Cuda RT Lib:${CUDA_CUDART_LIBRARY}")
endif()

if (NOT DEFINED DOCA_PATH)
	message(FATAL_ERROR "DOCA_PATH cmake variable is not seen from aerial-fh-driver cmake file!")
endif()

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${CMAKE_COMMON_FLAGS}") # -G -lineinfo")

# set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -rdc=true") # -G -lineinfo")
set(CMAKE_CUDA_STANDARD 17)

option(BUILD_DOCS "Generate Doxygen documentation" OFF)
option(GTEST_POPULATE_CMAKE_TESTS "Populate CMake tests with GTest" ON)
option(ENABLE_DOCA_GPU_COMM "Enable DOCA GPU communication" ON)
# AUTO: detect doca_flow.h and use it if found; OFF: force legacy rte_flow;
# ON: require doca_flow.h (fail configure if missing).
set(ENABLE_DOCA_FLOW "AUTO" CACHE STRING "DOCA Flow integration: AUTO|ON|OFF")

add_compile_definitions("ALLOW_EXPERIMENTAL_API")
add_compile_definitions("DOCA_ALLOW_EXPERIMENTAL_API")

# Locate doca_flow.h so we can decide whether to compile the DOCA Flow path.
find_path(DOCA_FLOW_INCLUDE_DIR doca_flow.h
    HINTS ${DOCA_INCLUDE_DIRS} /opt/mellanox/doca/include /opt/doca/include
    NO_DEFAULT_PATH)
if (NOT DOCA_FLOW_INCLUDE_DIR)
    find_path(DOCA_FLOW_INCLUDE_DIR doca_flow.h)
endif()

if (ENABLE_DOCA_FLOW STREQUAL "ON" AND NOT DOCA_FLOW_INCLUDE_DIR)
    message(FATAL_ERROR "ENABLE_DOCA_FLOW=ON but doca_flow.h was not found. "
                        "Install the DOCA Flow SDK component (e.g. apt install doca-sdk-flow).")
endif()

if ((ENABLE_DOCA_FLOW STREQUAL "ON") OR
    (ENABLE_DOCA_FLOW STREQUAL "AUTO" AND DOCA_FLOW_INCLUDE_DIR))
    set(AERIAL_FH_USE_DOCA_FLOW ON)
    message(STATUS "DOCA Flow integration ENABLED (doca_flow.h at ${DOCA_FLOW_INCLUDE_DIR})")
else()
    set(AERIAL_FH_USE_DOCA_FLOW OFF)
    message(STATUS "DOCA Flow integration DISABLED - using legacy rte_flow path")
endif()

if (ENABLE_RIVERMAX)
	add_definitions(-DENABLE_RIVERMAX=1)
endif (ENABLE_RIVERMAX)

set(AERIAL_FH_SRCS
	lib/aerial_fh_driver.cpp
	lib/flow.cpp
    lib/fronthaul.cpp
    lib/fh_mutex.cpp
    lib/gpu_mempool.cpp
	lib/gpu.cpp
	lib/memreg.cpp
	lib/metrics.cpp
	lib/nic.cpp
	lib/pdump_client.cpp
	lib/peer.cpp
	lib/pcap_logger.cpp
	lib/queue_manager.cpp
	lib/queue.cpp
	lib/doca_obj.cpp
	lib/ring_buffer.cpp
	lib/time.cpp
	lib/fh_stats_dump.cpp
	lib/rivermax.cpp
	lib/gpu_comm.cpp
	lib/packet_stats.cpp
)

# Conditionally add DOCA GPU communication CUDA source
if (ENABLE_DOCA_GPU_COMM)
	list(APPEND AERIAL_FH_SRCS lib/gpu_comm_doca.cu)
	add_definitions(-DENABLE_DOCA_GPU_COMM)
	message(STATUS "DOCA GPU communication enabled")
else()
	message(STATUS "DOCA GPU communication disabled - using stubs in gpu_comm.cpp")
endif()

# DOCA Flow integration: compile the real wrapper when the SDK is present.
# When it is not, peer.cpp / flow.cpp / nic.cpp use their #else rte_flow paths.
if (AERIAL_FH_USE_DOCA_FLOW)
	list(APPEND AERIAL_FH_SRCS lib/doca_flow_obj.cpp lib/doca_flow_ecpri_flex.cpp)
	add_definitions(-DAERIAL_FH_USE_DOCA_FLOW)
	# Also publish on the target: dlc_test_bench (and any other TU that
	# includes peer.hpp / nic.hpp and does `new Peer` / MockPeer) must see
	# the same layout as libaerial-fh. Directory-scoped add_definitions
	# alone does not propagate to dependents.
	# DOCA 3.3 refactors pipe entry APIs to *_v1 types and renames entry
	# flags (DOCA_FLOW_NO_WAIT -> DOCA_FLOW_ENTRY_FLAGS_NO_WAIT). Probe the
	# installed header so one source tree builds against 3.2 and 3.3.
	set(_doca_flow_api_header "")
	if(DOCA_FLOW_INCLUDE_DIR)
		if(EXISTS "${DOCA_FLOW_INCLUDE_DIR}/doca_ctsd_flow.h")
			set(_doca_flow_api_header "${DOCA_FLOW_INCLUDE_DIR}/doca_ctsd_flow.h")
		elseif(EXISTS "${DOCA_FLOW_INCLUDE_DIR}/doca_flow.h")
			set(_doca_flow_api_header "${DOCA_FLOW_INCLUDE_DIR}/doca_flow.h")
		endif()
	endif()
	if(_doca_flow_api_header)
		file(READ "${_doca_flow_api_header}" _doca_flow_api_content)
		# DOCA 3.2 already declares a doca_flow_pipe_control_add_entry_v1 in
		# doca_ctsd_flow.h, so the 3.3 API also needs the renamed entry flags.
		set(_doca_flow_entry_flags_content "")
		if(EXISTS "${DOCA_FLOW_INCLUDE_DIR}/doca_flow.h")
			file(READ "${DOCA_FLOW_INCLUDE_DIR}/doca_flow.h" _doca_flow_entry_flags_content)
		endif()
		if(_doca_flow_api_content MATCHES "doca_flow_pipe_control_add_entry_v1" AND
		   _doca_flow_entry_flags_content MATCHES "DOCA_FLOW_ENTRY_FLAGS_NO_WAIT")
			add_definitions(-DHAVE_DOCA_FLOW_V1_API=1)
			message(STATUS "DOCA Flow: v1 entry API detected (DOCA 3.3+)")
		else()
			message(STATUS "DOCA Flow: legacy entry API (DOCA <= 3.2)")
		endif()
		if(_doca_flow_api_content MATCHES "doca_flow_pipe_basic_add_entry_v1")
			add_definitions(-DHAVE_DOCA_FLOW_BASIC_ADD_ENTRY_V1=1)
			message(STATUS "DOCA Flow: basic_add_entry_v1 detected")
		endif()
		# DOCA 3.5 ships the full v2 API and keeps the v1 symbols only as
		# compatibility shims over the v2 engine; the shims accept rules but
		# silently never steer packets. When the v2 entry points exist, the
		# driver programs pipes and entries natively with v2 end-to-end.
		if(_doca_flow_api_content MATCHES "doca_flow_pipe_cfg_set_match_v2" AND
		   _doca_flow_api_content MATCHES "doca_flow_pipe_create_v2" AND
		   _doca_flow_api_content MATCHES "doca_flow_pipe_basic_add_entry_v2" AND
		   _doca_flow_api_content MATCHES "doca_flow_pipe_control_add_entry_v2")
			add_definitions(-DHAVE_DOCA_FLOW_PIPE_V2_API=1)
			message(STATUS "DOCA Flow: v2 pipe match/create/entry API detected (DOCA 3.5+)")
		endif()
	endif()
	if(DOCA_FLOW_INCLUDE_DIR AND EXISTS "${DOCA_FLOW_INCLUDE_DIR}/doca_flow.h")
		file(READ "${DOCA_FLOW_INCLUDE_DIR}/doca_flow.h" _doca_flow_h_content)
		# The per-port resource API is declared from DOCA 3.2 and is required
		# from DOCA 3.5, which deprecates doca_flow_cfg_set_nr_counters().
		# Capacity moves to doca_flow_port_cfg_set_nr_resources() after port
		# resource mode.
		if(_doca_flow_h_content MATCHES "doca_flow_port_cfg_set_nr_resources" AND
		   _doca_flow_h_content MATCHES "doca_flow_cfg_set_resource_mode")
			add_definitions(-DHAVE_DOCA_FLOW_PORT_RESOURCES=1)
			message(STATUS "DOCA Flow: per-port resource API detected")
		endif()
	endif()
	# Custom Header + parse graph are split across two headers in DOCA 3.3+.
	if(DOCA_FLOW_INCLUDE_DIR
	   AND EXISTS "${DOCA_FLOW_INCLUDE_DIR}/doca_flow_custom_header.h"
	   AND EXISTS "${DOCA_FLOW_INCLUDE_DIR}/doca_flow_custom_header_graph.h")
		file(READ "${DOCA_FLOW_INCLUDE_DIR}/doca_flow_custom_header.h" _doca_flow_custom_header_content)
		file(READ "${DOCA_FLOW_INCLUDE_DIR}/doca_flow_custom_header_graph.h" _doca_flow_custom_header_graph_content)
		if(_doca_flow_custom_header_content MATCHES "doca_flow_custom_header_create"
		   AND _doca_flow_custom_header_graph_content MATCHES "doca_flow_custom_header_graph_create")
			add_definitions(-DHAVE_DOCA_FLOW_CUSTOM_HEADER=1)
			set(AERIAL_FH_HAVE_DOCA_FLOW_CUSTOM_HEADER ON)
			message(STATUS "DOCA Flow: Custom Header / eCPRI flex parser API detected")
			message(STATUS "DOCA Flow: parse graph uses MAC ethertype 0xAEFE -> FLEX "
			                "(802.1Q VLAN is handled by the native parser, no VLAN graph node)")
		endif()
	endif()
endif()

#---- building aerial-fh lib
set(AERIAL_FH_TARGET aerial-fh)
add_library(${AERIAL_FH_TARGET} SHARED ${AERIAL_FH_SRCS})
target_include_directories(${AERIAL_FH_TARGET} PUBLIC include/)
if (AERIAL_FH_USE_DOCA_FLOW)
	target_compile_definitions(${AERIAL_FH_TARGET} PUBLIC AERIAL_FH_USE_DOCA_FLOW)
endif()
target_link_libraries(${AERIAL_FH_TARGET} PRIVATE CUDA::cudart CUDA::cuda_driver nvlog cuphyoamlib app_config slot_command cuphy_pti aerial_utils cuda_driver_utils)#
target_include_directories(${AERIAL_FH_TARGET} PRIVATE $<BUILD_INTERFACE:${aerial_sdk_SOURCE_DIR}/cuPHY/examples/common>)

#-- DOCA TX
set_target_properties(${AERIAL_FH_TARGET} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
set_target_properties(${AERIAL_FH_TARGET} PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)

#-- RIVERMAX
if (ENABLE_RIVERMAX)
	target_include_directories(${AERIAL_FH_TARGET} PRIVATE /usr/local/include/mellanox/) 
	target_link_libraries(${AERIAL_FH_TARGET} PRIVATE rivermax)
endif (ENABLE_RIVERMAX)

# Link to DPDK shared libraries
target_compile_options(${AERIAL_FH_TARGET} PRIVATE ${DPDK_CFLAGS})
target_include_directories(${AERIAL_FH_TARGET} PRIVATE ${DPDK_INCLUDE_DIRS})
target_link_directories(${AERIAL_FH_TARGET} PRIVATE ${DPDK_LIBRARY_DIRS})
target_link_dpdk_pmd_directories(${AERIAL_FH_TARGET})
target_link_libraries(${AERIAL_FH_TARGET} PRIVATE -Wl,--no-as-needed)
target_link_libraries(${AERIAL_FH_TARGET} PRIVATE ${DPDK_LIBRARIES} -lrte_net_mlx5 -lrte_bus_pci -lrte_bus_vdev -lrte_common_mlx5 -lrte_bus_auxiliary -lrte_gpudev)

# Detect MLX5 PMD API differences by probing rte_pmd_mlx5.h.
# rte_pmd_mlx5_enable_steering and rte_pmd_mlx5_txpp_idx vary by DPDK/MLX5 PMD release.
foreach(_dpdk_inc_dir ${DPDK_INCLUDE_DIRS})
    if(EXISTS "${_dpdk_inc_dir}/rte_pmd_mlx5.h")
        set(_rte_pmd_mlx5_header "${_dpdk_inc_dir}/rte_pmd_mlx5.h")
        break()
    endif()
endforeach()
if(_rte_pmd_mlx5_header)
    file(READ "${_rte_pmd_mlx5_header}" _rte_pmd_mlx5_content)
    if(_rte_pmd_mlx5_content MATCHES "rte_pmd_mlx5_enable_steering")
        message(STATUS "DPDK MLX5: rte_pmd_mlx5_enable_steering found (newer API)")
        target_compile_definitions(${AERIAL_FH_TARGET} PRIVATE HAVE_RTE_PMD_MLX5_ENABLE_STEERING=1)
    else()
        message(STATUS "DPDK MLX5: using rte_pmd_mlx5_driver_enable_steering (legacy API)")
    endif()
    if(_rte_pmd_mlx5_content MATCHES "rte_pmd_mlx5_txpp_idx")
        message(STATUS "DPDK MLX5: rte_pmd_mlx5_txpp_idx found (legacy API)")
        target_compile_definitions(${AERIAL_FH_TARGET} PRIVATE HAVE_RTE_PMD_MLX5_TXPP_IDX=1)
    else()
        message(STATUS "DPDK MLX5: rte_pmd_mlx5_txpp_idx not available, qp_clock_id defaults to 0")
    endif()
    if(_rte_pmd_mlx5_content MATCHES "RTE_PMD_MLX5_EXTERNAL_RX_QUEUE_ID_MIN")
        message(STATUS "DPDK MLX5: RTE_PMD_MLX5_EXTERNAL_RX_QUEUE_ID_MIN found (renamed API)")
        target_compile_definitions(${AERIAL_FH_TARGET} PRIVATE HAVE_RTE_PMD_MLX5_EXTERNAL_RX_QUEUE_ID_MIN=1)
    else()
        message(STATUS "DPDK MLX5: using MLX5_EXTERNAL_RX_QUEUE_ID_MIN (legacy name)")
    endif()
else()
    message(WARNING "rte_pmd_mlx5.h not found in DPDK_INCLUDE_DIRS; assuming newer MLX5 PMD API")
    target_compile_definitions(${AERIAL_FH_TARGET} PRIVATE HAVE_RTE_PMD_MLX5_ENABLE_STEERING=1)
    target_compile_definitions(${AERIAL_FH_TARGET} PRIVATE HAVE_RTE_PMD_MLX5_EXTERNAL_RX_QUEUE_ID_MIN=1)
endif()

target_compile_options(${AERIAL_FH_TARGET} PRIVATE ${AERIAL_ARCH_TUNE_FLAGS})

# silence warning in dpdk headers
if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(${AERIAL_FH_TARGET} PRIVATE -Wno-deprecated-volatile)
endif()

#Link to DOCA shared libraries
target_compile_options(${AERIAL_FH_TARGET} PRIVATE ${DOCA_CFLAGS})
target_include_directories(${AERIAL_FH_TARGET} PUBLIC ${DOCA_INCLUDE_DIRS})
target_link_libraries(${AERIAL_FH_TARGET} PRIVATE json-c -L${DOCA_LIBRARY_DIRS} -ldoca_gpunetio -ldoca_common -ldoca_argp -ldoca_eth -ldoca_dpdk_bridge)
if (AERIAL_FH_USE_DOCA_FLOW)
	target_link_libraries(${AERIAL_FH_TARGET} PRIVATE -ldoca_flow)
	# doca_flow_definitions_* (custom-header field registration) lives in a
	# separate shared library from libdoca_flow in DOCA 3.4+.
	if (AERIAL_FH_HAVE_DOCA_FLOW_CUSTOM_HEADER)
		find_library(DOCA_FLOW_DEFINITIONS_LIB NAMES doca_flow_definitions
			HINTS ${DOCA_LIBRARY_DIRS} /opt/mellanox/doca/lib /opt/mellanox/doca/lib64
			NO_DEFAULT_PATH)
		if (NOT DOCA_FLOW_DEFINITIONS_LIB)
			find_library(DOCA_FLOW_DEFINITIONS_LIB NAMES doca_flow_definitions)
		endif()
		if (DOCA_FLOW_DEFINITIONS_LIB)
			target_link_libraries(${AERIAL_FH_TARGET} PRIVATE ${DOCA_FLOW_DEFINITIONS_LIB})
			message(STATUS "DOCA Flow: linking ${DOCA_FLOW_DEFINITIONS_LIB}")
		else()
			target_link_libraries(${AERIAL_FH_TARGET} PRIVATE -ldoca_flow_definitions)
			message(STATUS "DOCA Flow: linking -ldoca_flow_definitions (default)")
		endif()
	endif()
endif()
# 	target_link_libraries(${AERIAL_FH_TARGET} PRIVATE -Wl,--whole-archive ${DOCA_LIBRARY_DIRS}/libdoca_gpu_device.a  -Wl,--no-whole-archive)
# 	target_include_directories(${AERIAL_FH_TARGET} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../compression_decompression/comp_decomp_lib/include)

install(TARGETS ${AERIAL_FH_TARGET} ARCHIVE DESTINATION lib LIBRARY DESTINATION lib PUBLIC_HEADER DESTINATION include/aerial-fh-driver)

#---- Header-only INTERFACE library for oran.hpp
add_library(oran_h INTERFACE)
add_library(aerial-fh::oran_h ALIAS oran_h)

target_include_directories(oran_h INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Link to CUDA::cudart to get CUDA include directories (oran.hpp includes cuda.h)
target_link_libraries(oran_h INTERFACE CUDA::cudart)
target_compile_features(oran_h INTERFACE cxx_std_20)

#-- RIVERMAX
if (ENABLE_RIVERMAX)
	target_include_directories(${AERIAL_FH_MOCKED_TARGET} PRIVATE /usr/local/include/mellanox/) 
	target_link_libraries(${AERIAL_FH_MOCKED_TARGET} PRIVATE rivermax)
endif (ENABLE_RIVERMAX)

if(DEFINED DPDK_TARGET)
	add_dependencies(${AERIAL_FH_TARGET} ${DPDK_TARGET})
endif()

# if(DEFINED DOCA_TARGET)
#     add_dependencies(${AERIAL_FH_TARGET} ${DOCA_TARGET})
# 	add_dependencies(${AERIAL_FH_MOCKED_TARGET} ${DOCA_TARGET})
# endif()

#---- Submodules

if (ENABLE_RIVERMAX AND ENABLE_TESTS)
	add_subdirectory(test_rmax)
endif (ENABLE_RIVERMAX AND ENABLE_TESTS)

if (ENABLE_TESTS)
	add_subdirectory(test)
endif()

#---- generate documentation
# TODO FIXME: Disable buildling docs, this is currently unmaintained and generates many warnings.
if (0) #if (BUILD_DOCS)
	find_package(Doxygen)
	if (DOXYGEN_FOUND)
		set(DOXYGEN_IN  ${CMAKE_CURRENT_SOURCE_DIR}/docs/Doxyfile.in)
		set(DOXYGEN_OUT ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile)
		message(STATUS "Configuring ${DOXYGEN_OUT}")
		configure_file(${DOXYGEN_IN} ${DOXYGEN_OUT} @ONLY)
		add_custom_target(aerial_fh_docs_doxygen ALL
							COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_OUT}
							WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
							COMMENT "Generating API documentation (doxygen)"
							VERBATIM)
	else(DOXYGEN_FOUND)
		message(FATAL_ERROR "Documentation generation requested, but Doxygen package not found")
	endif(DOXYGEN_FOUND)
endif(0) #endif(BUILD_DOCS)

#---- Aerial metrics
if (AERIAL_METRICS)
	target_link_libraries(${AERIAL_FH_TARGET} PUBLIC aerial_metrics nvlog)
endif()

#---- FH traffic generator
add_subdirectory(app/fh_generator)
