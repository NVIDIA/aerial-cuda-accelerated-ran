/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef AERIAL_ORAN_SRC_ORAN_LOG_HPP
#define AERIAL_ORAN_SRC_ORAN_LOG_HPP

// Private to oran/lib/src: public oran headers must not include nvlog.
#include <cstddef>
#include <span>
#include <type_traits>

#include <fmt/ranges.h>

#include "aerial_event_code.h"

// oran is built with -fvisibility=hidden. nvlog's inline g_nvlog_component_levels must stay
// default-visibility, or every binary linking oran gets a private copy that nvlog_fmtlog_init never
// configures and the nvlog yaml levels stop applying (to the whole binary, not just oran). The same
// goes for fmtlog's own inline state (fmtlogWrapper<>::impl): a private copy would never be polled
// and oran's logs would be lost. This only works if nothing includes nvlog.hpp before this header;
// tests/dpdk_env.cpp checks the level array is shared at runtime.
#pragma GCC visibility push(default)
#include "nvlog.hpp"
#pragma GCC visibility pop

namespace aerial::oran::detail {
template <typename> inline constexpr bool ALWAYS_FALSE = false;
} // namespace aerial::oran::detail

// fmtlog copies trivially copyable arguments into its async ring buffer and formats them later on
// another thread. A std::span is copied as pointer plus size, so the data it points at can be gone
// by then. Make logging one a compile error in every oran translation unit. fmt's own range
// formatter is disabled for spans so that this formatter is the only candidate.
template <typename T, std::size_t E, typename Char>
struct fmt::range_format_kind<std::span<T, E>, Char>
        : std::integral_constant<fmt::range_format, fmt::range_format::disabled> {};

template <typename T, std::size_t E>
struct fmt::formatter<std::span<T, E>> { // NOLINT(cert-dcl58-cpp)
    static_assert(
            aerial::oran::detail::ALWAYS_FALSE<T>,
            "std::span cannot be logged: fmtlog copies it (pointer and size) into its async ring "
            "buffer and the collector reads it later, after the data may be gone. Log .size() or "
            "the elements.");
};

namespace aerial::oran::log_tag {

inline constexpr int ORAN = NVLOG_TAG_BASE_ORAN + 0;   // "ORAN"
inline constexpr int CPLANE = NVLOG_TAG_BASE_ORAN + 1; // "ORAN.CPLANE"
inline constexpr int BUFFER = NVLOG_TAG_BASE_ORAN + 2; // "ORAN.BUFFER"
inline constexpr int FAPI = NVLOG_TAG_BASE_ORAN + 3;   // "ORAN.FAPI"

} // namespace aerial::oran::log_tag

#endif // AERIAL_ORAN_SRC_ORAN_LOG_HPP
