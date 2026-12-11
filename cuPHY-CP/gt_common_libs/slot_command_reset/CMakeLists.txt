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

# Lib: slot_command_reset
#
# Occupancy-aware reset for slot commands. Kept out of the slot_command target
# because this header needs C++20 (std::span, std::cmp_greater, consteval,
# requires-expressions) while slot_command.hpp is pulled into CUDA translation
# units that nvcc compiles as C++17. Only C++20 targets may link this.
#
# Compiled, not INTERFACE: the header only keeps what genuinely must stay visible
# to every consumer (templates, consteval, cell_group_channel_traits). The
# non-template reset_active() overloads and CSI-RS detail helpers are compiled
# once here (src/slot_command_reset.cpp) instead of being re-parsed and
# re-instantiated in every translation unit that includes the header -- most of
# which only need a handful of the ten channel-type overloads.
#
# No STATIC/SHARED keyword: let this follow BUILD_SHARED_LIBS (root CMakeLists.txt
# defaults it ON -- "OFF resulted in significant increase in cuPHY build directory"),
# same as cumac, phy_ran_utils, and cuphy_ldpc. Nothing here needs static linkage --
# no global mutable state, just free functions.

add_library(slot_command_reset
    src/slot_command_reset.cpp)
add_library(slot_command_reset::slot_command_reset ALIAS slot_command_reset)
target_include_directories(slot_command_reset PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")

# PUBLIC, not PRIVATE: the header still keeps the parts that genuinely must stay
# visible to every consumer -- detail:: templates and the consteval trait/dispatch
# machinery. consteval and requires-expressions are C++20 *syntax*: any TU that
# #includes this header has to successfully parse them even if it never
# instantiates or calls into them directly (e.g. a consumer that only calls
# reset_active(pusch_params&)). PRIVATE here would silently stop enforcing C++20
# on consumers -- exactly the failure mode this target's isolation from
# slot_command exists to prevent. Belt-and-suspenders with the header's #error
# guard, which only fires once compilation is already underway.
target_compile_features(slot_command_reset PUBLIC cxx_std_20)

# aerial_common supplies assume_cast.
# <tl/expected.hpp> is a container system header; do not require the CMake target.
#
# PUBLIC, not PRIVATE: compiling src/slot_command_reset.cpp needs these same
# dependencies a consumer of the header would, and consumers still need slot_command's
# types (pusch_params, etc.) and aerial_common transitively through the header.
#
# Deliberately does NOT link sdk::options/sdk::warnings here: slot_command.hpp and the
# cuphy/oran headers behind it are not clean under sdk::warnings (e.g.
# vcast_dont_instrument pragmas trip -Werror on -Wunknown-pragmas), which would break
# compiling src/slot_command_reset.cpp itself, not just propagate into consumers.
# Consumers that want warnings coverage for this header add sdk::warnings themselves,
# as test_slot_command_reset/bench_slot_command_reset do.
target_link_libraries(slot_command_reset PUBLIC slot_command aerial_common)

# slot_command.hpp and the cuphy/oran headers behind it predate sdk::warnings and trip
# old-style-cast, reorder, missing-field-initializers, shadow and sign-conversion under
# -Werror. Re-advertise their include directories as SYSTEM so a consumer building with
# sdk::warnings enforces the strict set on its own sources and on this header -- which
# still arrives via plain -I -- but not on headers it merely consumes. Compiling
# src/slot_command_reset.cpp needs the same SYSTEM treatment for the same reason.
#
# This uses $<TARGET_PROPERTY:...> rather than target_link_system_libraries() on purpose:
# that helper copies INTERFACE_INCLUDE_DIRECTORIES at configure time and silently skips
# targets that do not exist yet, and aerial-fh-driver (oran_h) is added after
# gt_common_libs. Generator expressions are evaluated after every target is defined.
target_include_directories(slot_command_reset SYSTEM PUBLIC
    "$<TARGET_PROPERTY:slot_command,INTERFACE_INCLUDE_DIRECTORIES>"
    "$<TARGET_PROPERTY:cuphy_h,INTERFACE_INCLUDE_DIRECTORIES>"
    "$<TARGET_PROPERTY:oran_h,INTERFACE_INCLUDE_DIRECTORIES>")
