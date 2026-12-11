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

# cumac_airan_inference: slot-based model inference (I/O arena, ring, lifecycle) with a direct CUDA engine and a TensorRT
# engine. See README.md.
if (TARGET cumac_airan_inference)
    return()
endif()

find_package(CUDAToolkit REQUIRED)
find_package(fmt REQUIRED)
find_library(NVINFER libnvinfer.so)
find_library(NVONNXPARSER libnvonnxparser.so)
if (NOT NVINFER OR NOT NVONNXPARSER)
    message(FATAL_ERROR "cumac_airan_inference needs TensorRT (libnvinfer, libnvonnxparser)")
endif()

add_library(cumac_airan_inference STATIC
    airanArena.cpp
    airanCudaEngine.cu
    airanEngine.cpp
    airanIoPlan.cpp
    airanKernels.cu
    airanMlp.cpp
    airanRing.cpp
    airanSession.cpp
    airanStage.cpp
    airanTrtEngine.cpp
    airanUtil.cpp
)
set_target_properties(cumac_airan_inference PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(cumac_airan_inference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cumac_airan_inference PRIVATE fmt::fmt ${CMAKE_DL_LIBS})
if (TARGET sdk::warnings)  # absent when a sub-project (for example the stand-alone test benches) builds the library
    target_link_libraries(cumac_airan_inference PRIVATE sdk::options sdk::warnings)
endif()
target_link_libraries(cumac_airan_inference PUBLIC CUDA::cudart CUDA::cuda_driver ${NVINFER} ${NVONNXPARSER})

# GDRCopy for IoMode::GdrCopy. The arena needs the gdrapi.h header (GDRCopy with gdr_pin_buffer_v2 and gdr_get_info_v2) at
# build time; libgdrapi itself is loaded with dlopen when an arena is created, so the library has no load-time dependency on
# it. Without the header the mode reports that it is unavailable, unless ACAR_AIRAN_REQUIRE_GDRCOPY is ON.
option(ACAR_AIRAN_REQUIRE_GDRCOPY
       "Fail the configure step when the GDRCopy header for the AI-RAN inference module is missing or too old"
       OFF)
find_path(AIRAN_GDRAPI_INCLUDE_DIR gdrapi.h
          HINTS ENV GDRCOPY_HOME /usr/local/gdrcopy
          PATH_SUFFIXES include)
find_library(AIRAN_GDRAPI_LIBRARY gdrapi
             HINTS ENV GDRCOPY_HOME /usr/local/gdrcopy
             PATH_SUFFIXES lib lib64)
if (AIRAN_GDRAPI_INCLUDE_DIR)
    # check_cxx_source_compiles() caches its result: probe again whenever the selected header changes.
    file(SHA256 "${AIRAN_GDRAPI_INCLUDE_DIR}/gdrapi.h" _airan_gdrapi_hash)
    if (NOT _airan_gdrapi_hash STREQUAL "${AIRAN_GDRAPI_PROBED_HASH}")
        unset(AIRAN_GDRAPI_USABLE CACHE)
        set(AIRAN_GDRAPI_PROBED_HASH "${_airan_gdrapi_hash}" CACHE INTERNAL "SHA-256 of the gdrapi.h the GDRCopy probe ran on")
    endif()
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_INCLUDES ${AIRAN_GDRAPI_INCLUDE_DIR})
    set(_airan_saved_try_target_type ${CMAKE_TRY_COMPILE_TARGET_TYPE})
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)  # compile only: the library is not linked
    check_cxx_source_compiles("
        #include <gdrapi.h>
        void probe(gdr_t g, gdr_mh_t h, gdr_info_v2_t* i, void** p) {
            (void)gdr_pin_buffer_v2(g, 0, 0, GDR_PIN_FLAG_DEFAULT, &h);
            (void)gdr_get_info_v2(g, h, i);
            (void)gdr_map(g, h, p, 0);
        }" AIRAN_GDRAPI_USABLE)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE ${_airan_saved_try_target_type})
    unset(CMAKE_REQUIRED_INCLUDES)
else()
    unset(AIRAN_GDRAPI_USABLE CACHE)  # a result for a header that is gone must not enable the mode
    unset(AIRAN_GDRAPI_PROBED_HASH CACHE)
endif()
if (AIRAN_GDRAPI_USABLE)
    message(STATUS "cumac_airan_inference: GDRCopy header found (${AIRAN_GDRAPI_INCLUDE_DIR}); libgdrapi is loaded at run time")
    target_compile_definitions(cumac_airan_inference PRIVATE AIRAN_HAVE_GDRCOPY=1)
    if (AIRAN_GDRAPI_LIBRARY)
        target_compile_definitions(cumac_airan_inference PRIVATE "AIRAN_GDRAPI_PATH=\"${AIRAN_GDRAPI_LIBRARY}\"")
    endif()
    target_include_directories(cumac_airan_inference SYSTEM PRIVATE ${AIRAN_GDRAPI_INCLUDE_DIR})
elseif (ACAR_AIRAN_REQUIRE_GDRCOPY)
    message(FATAL_ERROR "ACAR_AIRAN_REQUIRE_GDRCOPY is ON but a usable gdrapi.h (with gdr_pin_buffer_v2 and gdr_get_info_v2) "
                        "was not found. Set GDRCOPY_HOME or install GDRCopy.")
else()
    message(STATUS "cumac_airan_inference: usable GDRCopy header not found; IoMode::GdrCopy is unavailable")
endif()

if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/test/CMakeLists.txt)
    add_subdirectory(test)
endif()
