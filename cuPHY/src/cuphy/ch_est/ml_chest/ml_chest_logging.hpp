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

#ifndef CUPHY_ML_CHEST_LOGGING_HPP
#define CUPHY_ML_CHEST_LOGGING_HPP

#include <cstdint>
#include <string_view>
#include <utility>

#include "nvlog.hpp"

#ifdef NVIPC_FMTLOG_ENABLE
namespace ch_est::detail {

/**
 * @brief Register or emit a typed log site through the producer's preallocated queue.
 * @tparam Site Unique site identifier combined with the argument types.
 * @tparam Args Forwarded argument types accepted by fmtlog.
 * @param[in] initializeOnly Register without emitting when true; emit when false.
 * @param[in] level Severity, also used during registration and runtime filtering.
 * @param[in] format Compile-time-checked format string with static lifetime.
 * @param[in] args Values serialized by fmtlog; borrowed string bytes are copied.
 * @note First-use registration is synchronized. Initialize each site with the same
 * argument types, format and severity before slot processing to keep registration
 * outside the critical phase. Producer threads must preallocate their log queues.
 */
template <auto Site, typename... Args>
void mlBasedLog(const bool initializeOnly, const fmtlog::LogLevel level,
                fmt::format_string<typename fmtlogdetail::UnrefPtr<fmt::remove_cvref_t<Args>>::type...> format,
                Args&&... args)
{
    // Suppressed emissions must not trigger first-use registration.
    if (!initializeOnly
        && !((level == fmtlog::ERR || level >= g_nvlog_component_levels[nvlog_get_component_id(NVLOG_PUSCH)])
             && fmtlog::checkLogLevel(level))) {
        return;
    }
    constexpr const char* location = "ml_chest";
    // Publish an immutable ID once. fmtlog's lazy-registration read is not
    // synchronized, so emissions use a private copy of the registered ID.
    static const uint32_t registeredId{[level, format] {
        uint32_t id{};
        fmtlog::registerLogInfo(id, fmtlog::formatTo<Args...>, "ml_chest", level, fmt::string_view(format));
        return id;
    }()};
    if (initializeOnly) {
        return;
    }
    auto& logger = fmtlogWrapper<>::impl;
    uint32_t logId{registeredId};
    logger.log(logId, logger.tscns.rdtsc(), location, level, format, std::forward<Args>(args)...);
}

static_assert(fmtlog::isString<std::string_view>(), "Deferred logs must copy string-view bytes into the queue");

} // namespace ch_est::detail
#endif

#endif // CUPHY_ML_CHEST_LOGGING_HPP
