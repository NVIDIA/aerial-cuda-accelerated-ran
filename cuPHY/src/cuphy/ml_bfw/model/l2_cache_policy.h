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

#ifndef CUPHY_ML_BFW_L2_CACHE_POLICY_H_INCLUDED_
#define CUPHY_ML_BFW_L2_CACHE_POLICY_H_INCLUDED_

#include <algorithm>
#include <cstddef>

namespace ml_bfw::cache_policy {

/**
 * Bound a cache hint without changing the shared context reservation.
 * @param[in] channel Channel storage size in bytes.
 * @param[in] reserved Caller-reserved persisting L2 bytes; zero disables the hint.
 * @param[in] maximum Device access-policy window limit in bytes.
 * @return Window bytes fitting all three bounds.
 */
[[nodiscard]] constexpr std::size_t windowBytes(const std::size_t channel,
                                               const std::size_t reserved,
                                               const std::size_t maximum) noexcept
{
    return std::min({channel, reserved, maximum});
}

} // namespace ml_bfw::cache_policy

#endif // CUPHY_ML_BFW_L2_CACHE_POLICY_H_INCLUDED_
