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

#if !defined(ALIGNMENT_CHECK_HPP_INCLUDED_)
#define ALIGNMENT_CHECK_HPP_INCLUDED_

#include <cstddef>
#include <cstdint>

namespace cuphy
{
// True when ptr is a multiple of alignment_bytes; alignments of 0 and 1 always pass.
[[nodiscard]] inline bool is_aligned_to(const void* ptr, const std::size_t alignment_bytes) noexcept
{
    return alignment_bytes <= 1 || reinterpret_cast<std::uintptr_t>(ptr) % alignment_bytes == 0;
}

// True when every pointer meets the alignment required by T. Null pointers pass: callers check
// for null separately. Used by the setup APIs that take caller-allocated arrays of over-aligned
// parameter structs, whose kernels rely on that alignment for vector loads.
template <typename T, typename... Ptrs>
[[nodiscard]] inline bool is_aligned_for(const Ptrs*... ptrs) noexcept
{
    return (is_aligned_to(ptrs, alignof(T)) && ...);
}
} // namespace cuphy

#endif // !defined(ALIGNMENT_CHECK_HPP_INCLUDED_)
