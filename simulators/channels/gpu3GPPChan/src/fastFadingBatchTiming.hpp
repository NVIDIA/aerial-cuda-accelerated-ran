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

#ifndef GPU3GPPCHAN_FAST_FADING_BATCH_TIMING_HPP_INCLUDED_
#define GPU3GPPCHAN_FAST_FADING_BATCH_TIMING_HPP_INCLUDED_

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace gpu3gppchan::detail {

/** Convert CP-inclusive batches to packed subcarriers without changing physical time.
 * @param[in,out] config TDL/CDL configuration with sample-domain batch lengths.
 * A zero signal length keeps signal processing disabled (channel coefficients only).
 */
template <typename Config>
void packFrequencyBatches(Config& config)
{
    config.batchTimes.resize(config.batchLen.size());
    std::uint64_t sampleOffset = 0;
    for (std::size_t batch = 0; batch < config.batchLen.size(); ++batch) {
        config.batchTimes[batch] = static_cast<double>(sampleOffset) / config.f_samp;
        sampleOffset += config.batchLen[batch];
    }
    config.batchLen.assign(config.batchLen.size(), config.N_sc);
    if (config.sigLenPerAnt != 0) {
        config.sigLenPerAnt = config.N_sc * static_cast<std::uint32_t>(config.batchLen.size());
    }
}

/** Validate physical first-sample offsets independently of channel state.
 * @param[in] times Batch offsets in seconds relative to the run reference time.
 * @param[in] expectedCount Required number of batch offsets.
 * @throws std::invalid_argument If the count, values or ordering are invalid.
 */
inline void validateBatchTimes(const std::vector<double>& times, std::size_t expectedCount)
{
    if (times.size() != expectedCount) {
        throw std::invalid_argument("batchTimes must contain one physical offset per batch");
    }
    if (std::any_of(times.begin(), times.end(), [](double time) {
            return !std::isfinite(time) || time < 0.0;
        }) || std::adjacent_find(times.begin(), times.end(), std::greater_equal<double>{}) != times.end()) {
        throw std::invalid_argument("batchTimes must be finite, non-negative and strictly increasing");
    }
}

/** Compute the CFO rotation at a batch's physical offset.
 * @param[in] offsetSeconds First-sample offset relative to the run reference time.
 * @param[in] cfoHz Carrier frequency offset in Hz.
 * @return Unit-magnitude float coefficient from a double-precision phase.
 */
[[nodiscard]] inline std::complex<float> batchCfoRotation(double offsetSeconds, float cfoHz) noexcept
{
    constexpr double pi = 3.14159265358979323846;
    const double phase = 2.0 * pi * offsetSeconds * static_cast<double>(cfoHz);
    return {static_cast<float>(std::cos(phase)), static_cast<float>(std::sin(phase))};
}

} // namespace gpu3gppchan::detail

#endif // GPU3GPPCHAN_FAST_FADING_BATCH_TIMING_HPP_INCLUDED_
