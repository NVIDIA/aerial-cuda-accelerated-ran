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

#ifndef CUPHY_ML_CHEST_MODEL_ENTRY_ACTIVITY_H
#define CUPHY_ML_CHEST_MODEL_ENTRY_ACTIVITY_H

#include <cstdint>

namespace mlchest {

// Flags are passed explicitly with each launch; null preserves all-active standalone execution.
[[nodiscard]]
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool entryRangeIsActive(const uint32_t* flags, const int first, const int count) noexcept
{
    if (flags == nullptr) return count > 0;
    for (int sample = first; sample < first + count; ++sample) {
        if (flags[sample] != 0) return true;
    }
    return false;
}

#ifdef __CUDACC__
// Called uniformly by an entire CTA, and by both peers of a skipped cluster.
__device__ __forceinline__ void finishInactiveWork()
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#endif

} // namespace mlchest

#endif // CUPHY_ML_CHEST_MODEL_ENTRY_ACTIVITY_H
