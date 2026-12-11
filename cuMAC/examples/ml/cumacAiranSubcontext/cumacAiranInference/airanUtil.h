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

#ifndef CUMAC_AIRAN_INFERENCE_UTIL_H_
#define CUMAC_AIRAN_INFERENCE_UTIL_H_

// Logging, model file reading and hashing, the clock and the CUDA context helpers of cumacAiranInference. Control plane,
// except the rate-limited error log, which formats into a stack buffer and may run on the slot path.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <cuda.h>
#include <fmt/format.h>

#include "airanTypes.h"

namespace cumac_ml::airan {

void logError(const char* file, int line, std::string_view message) noexcept;
void logInfo(std::string_view message) noexcept;

inline constexpr std::size_t LOG_LIMITED_BYTES = 256;

/** Lower-case hex SHA-256 of a buffer. */
[[nodiscard]] std::string sha256Hex(const void* data, std::size_t bytes);

/**
 * Reads a whole file.
 *
 * @param[in]  path  the file
 * @param[out] bytes its contents
 * @return OK, or IO_ERROR when it cannot be read
 */
[[nodiscard]] Status readFile(const std::string& path, std::vector<uint8_t>* bytes);

/** CLOCK_MONOTONIC nanoseconds. */
[[nodiscard]] uint64_t monotonicNs() noexcept;

/** Name of a CUDA Driver API result, for logs (for example "CUDA_ERROR_INVALID_VALUE"). */
[[nodiscard]] const char* cuResultName(CUresult result) noexcept;

/**
 * Makes a context of CUDA device `ordinal` current on the calling thread. A current context of that device (for example a
 * Green Context) stays current; otherwise the device's primary context is retained, for the life of the process as the
 * CUDA Runtime keeps it, and made current.
 *
 * @param[in] ordinal the device
 * @return OK; UNSUPPORTED_PROFILE when CUDA cannot be initialized or the device cannot be used
 */
[[nodiscard]] Status makeDeviceCurrent(int32_t ordinal) noexcept;

/**
 * Ordinal of the device of the calling thread's current context.
 *
 * @param[out] ordinal the device; 0 when no context is current
 * @return OK; CUDA_ERROR when CUDA cannot be initialized or queried
 */
[[nodiscard]] Status currentDeviceOrdinal(int32_t* ordinal) noexcept;

}  // namespace cumac_ml::airan

#define AIRAN_LOGE(...) ::cumac_ml::airan::logError(__FILE__, __LINE__, ::fmt::format(__VA_ARGS__))
#define AIRAN_LOGI(...) ::cumac_ml::airan::logInfo(::fmt::format(__VA_ARGS__))

// Logs the first 10 occurrences of a site and then every 1000th, without allocating.
#define AIRAN_LOGE_LIMITED(...)                                                                         \
    do {                                                                                                \
        static std::atomic<uint64_t> airanLimitedCount{0};                                              \
        const uint64_t airanLimitedN = ++airanLimitedCount;                                             \
        if (airanLimitedN <= 10 || airanLimitedN % 1000 == 0) {                                         \
            char airanLimitedBuf[::cumac_ml::airan::LOG_LIMITED_BYTES];                                 \
            const auto airanLimitedRes = ::fmt::format_to_n(airanLimitedBuf, sizeof(airanLimitedBuf), __VA_ARGS__); \
            const std::size_t airanLimitedLen =                                                         \
                airanLimitedRes.size < sizeof(airanLimitedBuf) ? airanLimitedRes.size : sizeof(airanLimitedBuf); \
            ::cumac_ml::airan::logError(__FILE__, __LINE__, std::string_view(airanLimitedBuf, airanLimitedLen)); \
        }                                                                                               \
    } while (false)

#endif  // CUMAC_AIRAN_INFERENCE_UTIL_H_
