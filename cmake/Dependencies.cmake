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
include(FetchContent)

function(_sdk_alias_header_only header_include_dir target_alias)
    if(NOT TARGET ${target_alias})
        add_library(${target_alias} INTERFACE IMPORTED)
        # IMPORTED SYSTEM includes do not fill INTERFACE_INCLUDE_DIRECTORIES;
        # target_include_system_library() reads that property for -isystem.
        set_target_properties(${target_alias} PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${header_include_dir}")
    endif()
endfunction()

find_package(fmt CONFIG REQUIRED)
find_package(tl-expected CONFIG QUIET)
if(NOT tl-expected_FOUND)
    find_package(tl-expected CONFIG REQUIRED NAMES tl-expected expected)
endif()
find_package(gsl-lite CONFIG REQUIRED)

_sdk_alias_header_only("/usr/local/include/wise_enum" wise_enum::wise_enum)
# Sources include <NamedType/named_type.hpp>, so the search path is /usr/local/include.
_sdk_alias_header_only("/usr/local/include" NamedType::NamedType)

if(NOT TARGET phmap::phmap)
    if(EXISTS "/usr/local/include/parallel_hashmap/phmap.h")
        _sdk_alias_header_only("/usr/local/include" phmap::phmap)
    else()
        if(NOT TARGET phmap)
            FetchContent_Declare(phmap
                GIT_REPOSITORY https://github.com/greg7mdp/parallel-hashmap.git
                GIT_TAG v2.0.0
                GIT_SHALLOW TRUE)
            FetchContent_MakeAvailable(phmap)
        endif()
        add_library(phmap::phmap INTERFACE IMPORTED)
        get_target_property(_phmap_iface_include_dirs phmap
            INTERFACE_INCLUDE_DIRECTORIES)
        if(_phmap_iface_include_dirs)
            target_include_directories(phmap::phmap SYSTEM INTERFACE
                ${_phmap_iface_include_dirs})
        endif()
    endif()
endif()
