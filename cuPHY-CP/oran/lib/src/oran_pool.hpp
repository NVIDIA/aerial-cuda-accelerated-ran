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

#ifndef AERIAL_ORAN_SRC_ORAN_POOL_HPP
#define AERIAL_ORAN_SRC_ORAN_POOL_HPP

#include <cstddef>
#include <string_view>
#include <system_error>
#include <vector>

#include "oran/oran_errors.hpp"
#include "oran_log.hpp"

namespace aerial::oran {

/**
 * Check that appending elements to a pre-reserved vector will not reallocate.
 *
 * Uses the remaining capacity (`capacity - size`) so a large `additional` cannot wrap. Logs on the
 * ORAN.CPLANE tag when the pool is full.
 *
 * @param[in] vec Pool vector, reserved to its maximum size up front.
 * @param[in] additional Number of elements about to be appended.
 * @param[in] pool_name Pool name used in the log message.
 * @return An empty std::error_code if the elements fit without reallocating.
 * @return OranErrc::InsufficientBuffers if appending would reallocate.
 */
template <typename T>
[[nodiscard]] inline std::error_code ensure_vector_capacity(
        const std::vector<T> &vec,
        std::size_t additional,
        [[maybe_unused]] std::string_view pool_name) {
    if (additional <= (vec.capacity() - vec.size())) {
        return {};
    }
    NVLOGE_FMT(
            log_tag::CPLANE,
            AERIAL_MEMORY_EVENT,
            "Slot pool '{}' full: size={} capacity={} additional={} "
            "(refusing realloc)",
            pool_name,
            vec.size(),
            vec.capacity(),
            additional);
    return make_error_code(OranErrc::InsufficientBuffers);
}

/**
 * Check that appending one element to a pre-reserved vector will not reallocate.
 *
 * @param[in] vec Pool vector, reserved to its maximum size up front.
 * @param[in] pool_name Pool name used in the log message.
 * @return An empty std::error_code if the element fits without reallocating.
 * @return OranErrc::InsufficientBuffers if appending would reallocate.
 */
template <typename T>
[[nodiscard]] inline std::error_code
ensure_vector_capacity(const std::vector<T> &vec, std::string_view pool_name) {
    return ensure_vector_capacity(vec, std::size_t{1}, pool_name);
}

} // namespace aerial::oran

#endif // AERIAL_ORAN_SRC_ORAN_POOL_HPP
