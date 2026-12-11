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

#include "fastFadingBatchTiming.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

/** Require a test condition to hold.
 * @param[in] condition Test condition.
 * @param[in] message Failure description.
 * @throws std::runtime_error If the condition is false.
 */
void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

/** Check acceptance and rejection of physical batch offsets. */
void validateOffsets()
{
    using gpu3gppchan::detail::validateBatchTimes;
    validateBatchTimes({}, 0);
    validateBatchTimes({0.0, 0.0001, 0.0003}, 3);
    validateBatchTimes({0.25, 0.5}, 2);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::array<std::vector<double>, 7> invalid{{
        {}, {0.0}, {-0.001, 0.0}, {0.0, nan},
        {0.0, inf}, {0.0, 0.0}, {0.001, 0.0}}};
    for (const auto& times : invalid) {
        bool rejected = false;
        try {
            validateBatchTimes(times, 2);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "Invalid batch offsets were accepted");
    }
}

/** Check batch CFO rotations against independently derived quarter-turns. */
void checkCfoRotations()
{
    // Hand-derived quarter-turns: 100 Hz over 2.5 ms is +pi/2 radians.
    struct Case final {
        double seconds{}; //!< Physical batch offset in seconds.
        float hertz{}; //!< Carrier frequency offset in hertz.
        float real{}; //!< Expected rotation real component.
        float imag{}; //!< Expected rotation imaginary component.
    };
    static constexpr std::array<Case, 6> cases{{
        {0.0, 100.0f, 1.0f, 0.0f}, {0.0025, 100.0f, 0.0f, 1.0f},
        {0.005, 100.0f, -1.0f, 0.0f}, {0.0075, 100.0f, 0.0f, -1.0f},
        {0.0025, -100.0f, 0.0f, -1.0f}, {0.125, 0.0f, 1.0f, 0.0f}}};
    for (const auto& test : cases) {
        const auto rotation = gpu3gppchan::detail::batchCfoRotation(test.seconds, test.hertz);
        require(std::abs(rotation.real() - test.real) < 1.0e-6f &&
                    std::abs(rotation.imag() - test.imag) < 1.0e-6f,
                "Batch CFO rotation does not match its physical offset");
    }
}

} // namespace

/** Run the batch timing checks.
 * @return Zero on success, or one if a check throws an exception.
 */
int main()
{
    try {
        validateOffsets();
        checkCfoRotations();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Batch timing regression failed: %s\n", error.what());
        return 1;
    }
    return 0;
}
