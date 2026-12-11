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

include_guard(GLOBAL)

# Optional Linux dependency provisioning for wheel builds. Included from the
# top-level CMakeLists only when ACAR_GPU3GPPCHAN_STATIC_HDF5 is ON (the wheel
# builder turns it on); SDK and standalone builds keep using the system HDF5
# found by find_package(HDF5).
#
# Distribution HDF5 packages are built with the S3 (ROS3) driver and link
# libcurl, libcrypto, libsz and their transitive dependencies. auditwheel then
# has to copy about thirty third-party libraries into the wheel. Building a
# static, C-only HDF5 without those features, as the Windows build already
# does (see WindowsDeps.cmake), leaves libgpu3gppchan.so with no HDF5 runtime
# dependency. This file does not touch WindowsDeps.cmake.

include(FetchContent)

set(HDF5_BUILD_TOOLS      OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_EXAMPLES   OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_UTILS      OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_CPP_LIB    OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_HL_LIB     OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_FORTRAN    OFF CACHE BOOL "" FORCE)
set(HDF5_ENABLE_THREADSAFE ON CACHE BOOL "" FORCE)
set(HDF5_ENABLE_ZLIB_SUPPORT OFF CACHE BOOL "" FORCE)
set(HDF5_ENABLE_SZIP_SUPPORT  OFF CACHE BOOL "" FORCE)
set(HDF5_ENABLE_ROS3_VFD      OFF CACHE BOOL "" FORCE)
set(HDF5_ENABLE_HDFS          OFF CACHE BOOL "" FORCE)

# Generic switches are set as plain variables, visible only to the fetched
# project, and restored below. Forcing BUILD_SHARED_LIBS OFF in the cache (as
# the Windows build does) would also turn libgpu3gppchan itself into a static
# library, which this Linux wheel layout does not want.
foreach(_gpu3gppchan_var BUILD_SHARED_LIBS BUILD_STATIC_LIBS BUILD_TESTING)
    if(DEFINED ${_gpu3gppchan_var})
        set(_gpu3gppchan_saved_${_gpu3gppchan_var} "${${_gpu3gppchan_var}}")
        set(_gpu3gppchan_had_${_gpu3gppchan_var} TRUE)
    endif()
endforeach()
set(BUILD_SHARED_LIBS OFF)
set(BUILD_STATIC_LIBS ON)
set(BUILD_TESTING     OFF)

# The static archive is linked into libgpu3gppchan.so.
set(_gpu3gppchan_saved_pic "${CMAKE_POSITION_INDEPENDENT_CODE}")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Same pinned HDF5 revision as the Windows build.
FetchContent_Declare(hdf5
    GIT_REPOSITORY https://github.com/HDFGroup/hdf5.git
    GIT_TAG        49df1b4e5ca4108d56e80f06321a749da1535268
)

# Sub-projects fetched here may declare an old cmake_minimum_required, which is
# a hard error in CMake 4.x (the wheel build resolves its own CMake from PyPI).
# Raise the floor only around this call.
if(DEFINED CMAKE_POLICY_VERSION_MINIMUM)
    set(_gpu3gppchan_saved_policy_version_minimum "${CMAKE_POLICY_VERSION_MINIMUM}")
endif()
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

FetchContent_MakeAvailable(hdf5)

if(DEFINED _gpu3gppchan_saved_policy_version_minimum)
    set(CMAKE_POLICY_VERSION_MINIMUM "${_gpu3gppchan_saved_policy_version_minimum}")
    unset(_gpu3gppchan_saved_policy_version_minimum)
else()
    unset(CMAKE_POLICY_VERSION_MINIMUM)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE "${_gpu3gppchan_saved_pic}")
unset(_gpu3gppchan_saved_pic)
foreach(_gpu3gppchan_var BUILD_SHARED_LIBS BUILD_STATIC_LIBS BUILD_TESTING)
    if(_gpu3gppchan_had_${_gpu3gppchan_var})
        set(${_gpu3gppchan_var} "${_gpu3gppchan_saved_${_gpu3gppchan_var}}")
        unset(_gpu3gppchan_saved_${_gpu3gppchan_var})
        unset(_gpu3gppchan_had_${_gpu3gppchan_var})
    else()
        unset(${_gpu3gppchan_var})
    endif()
endforeach()
unset(_gpu3gppchan_var)

# src/CMakeLists.txt consumes these two variables verbatim; find_package(HDF5)
# sets them on the default path.
set(HDF5_C_LIBRARIES hdf5-static)
set(HDF5_INCLUDE_DIRS
    "${hdf5_SOURCE_DIR}/src"
    "${hdf5_BINARY_DIR}/src"
    "${hdf5_BINARY_DIR}"
)
