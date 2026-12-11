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

#ifndef CUBB_SM_ID_DIAGNOSTICS_HPP_INCLUDED_
#define CUBB_SM_ID_DIAGNOSTICS_HPP_INCLUDED_

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <span>

namespace cubb::diagnostics {

// Physical SM IDs can be sparse and exceed a client's partition-visible SM count.
using WorkersPerSm = std::map<std::uint32_t, std::set<std::size_t>>;

/**
 * Record each worker/physical-SM association once, including repeated samples.
 *
 * @param[in,out] workersPerSm Membership table keyed by observed physical SM IDs.
 * @param[in] workerIndex Diagnostic index of the worker that produced the samples.
 * @param[in] smIds Sampled physical IDs; no ordering or contiguous-ID range is required.
 */
inline void addWorkerSmIds(WorkersPerSm& workersPerSm, std::size_t workerIndex,
                          std::span<const std::uint32_t> smIds)
{
    for(const auto smId : smIds)
    {
        workersPerSm[smId].insert(workerIndex);
    }
}

} // namespace cubb::diagnostics

#endif // CUBB_SM_ID_DIAGNOSTICS_HPP_INCLUDED_
