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

/**
 * @file nv_slot_ring_depth.hpp
 * @brief Sole definition of SLOT_STORAGE_DEPTH, kept dependency-free so both
 *        nv_slot_task_pool.hpp and nv_tx_data_ring_buffer.hpp can share it.
 */

#ifndef NV_SLOT_RING_DEPTH_HPP
#define NV_SLOT_RING_DEPTH_HPP

#include <cstddef>

namespace nv {

/// Number of simultaneously live slots tracked in the ring buffer. Pinned to 4.
///
/// Lower bound: the FAPI accept window spans [curr-2, curr+1], so four slots are live
/// at once and each needs its own ring entry.
/// Divisibility: the depth must divide the hyperframe length in slots
/// (FAPI_SFN_MAX * slot_per_frame), or the ring phase jumps at the SFN 1023 -> 0 wrap
/// and near-adjacent slots alias. That length is 1024 * 10 * 2^mu, which 4 divides for
/// every mu; 3 does not.
inline constexpr std::size_t SLOT_STORAGE_DEPTH = 4;

}  // namespace nv

#endif // NV_SLOT_RING_DEPTH_HPP
