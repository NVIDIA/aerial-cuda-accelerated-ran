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

#ifndef SLOT_COMMAND_CPLANE_TYPES_HPP
#define SLOT_COMMAND_CPLANE_TYPES_HPP

#include <NamedType/named_type.hpp>

#include <cstdint>

#include <type_traits>

namespace nv
{

using RingIdx = fluent::NamedType<std::uint32_t, struct RingIdxTag, fluent::Comparable>;
using PackedSlot = fluent::NamedType<std::uint32_t, struct PackedSlotTag, fluent::Comparable>;
using SlotCommandIdx = fluent::NamedType<std::uint32_t, struct SlotCommandIdxTag, fluent::Comparable>;

static_assert(sizeof(RingIdx) == sizeof(std::uint32_t), "RingIdx must be zero-cost vs uint32_t");
static_assert(sizeof(PackedSlot) == sizeof(std::uint32_t), "PackedSlot must be zero-cost vs uint32_t");
static_assert(sizeof(SlotCommandIdx) == sizeof(std::uint32_t), "SlotCommandIdx must be zero-cost vs uint32_t");
static_assert(std::is_standard_layout_v<RingIdx>, "RingIdx must be standard-layout");
static_assert(std::is_standard_layout_v<PackedSlot>, "PackedSlot must be standard-layout");
static_assert(std::is_standard_layout_v<SlotCommandIdx>, "SlotCommandIdx must be standard-layout");
// Byte-copy safety: guards the "same as a uint32_t" promise against a future
// NamedType skill or custom copy ctor silently dropping trivial copyability.
static_assert(std::is_trivially_copyable_v<RingIdx>, "RingIdx must stay trivially copyable");
static_assert(std::is_trivially_copyable_v<PackedSlot>, "PackedSlot must stay trivially copyable");
static_assert(std::is_trivially_copyable_v<SlotCommandIdx>, "SlotCommandIdx must stay trivially copyable");

} // namespace nv

#endif // SLOT_COMMAND_CPLANE_TYPES_HPP
