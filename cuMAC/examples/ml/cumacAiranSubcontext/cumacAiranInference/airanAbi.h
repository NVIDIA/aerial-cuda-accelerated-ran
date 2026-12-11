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

#ifndef CUMAC_AIRAN_INFERENCE_ABI_H_
#define CUMAC_AIRAN_INFERENCE_ABI_H_

// Versioned slot layout of cumacAiranInference: the bytes that cross the CPU/GPU boundary in the I/O arena. Fixed-width,
// trivially copyable, no pointers: every reference is a byte offset into the arena. Also included by CUDA (C++17)
// translation units.

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cumac_ml::airan {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the slot layout is little-endian");

inline constexpr uint32_t ABI_VERSION = 1;

/// RowRecord::flags.
inline constexpr uint32_t ROW_FLAG_ACTIVE = 1U << 0;  ///< The row takes part in the slot; inactive rows only echo their identity.
inline constexpr uint32_t ROW_FLAG_KNOWN  = ROW_FLAG_ACTIVE;

/// RowResult::argmax of a row without one (inactive, a non-finite input or output, or no argmax output).
inline constexpr int16_t NO_ARGMAX = -1;
/// Widest output an argmax can index.
inline constexpr uint32_t MAX_ARGMAX_WIDTH = 32767;

/// Byte range inside the I/O arena.
struct Span {
    uint64_t offsetBytes;
    uint64_t lengthBytes;
};

/// One per slot: identity, deadline and the arena regions of the slot's ring entry.
struct SlotHeader {
    uint32_t abiVersion;
    uint32_t headerBytes;
    uint64_t slotId;          ///< Caller's slot id; echoed in the result.
    uint64_t generation;      ///< Ticket generation; echoed in the result.
    uint64_t modelVersion;    ///< Version of the loaded model; echoed in the result.
    uint64_t deadlineMonoNs;  ///< CLOCK_MONOTONIC nanoseconds after which the result is of no use; 0 = none.
    uint32_t numRows;         ///< Rows of this slot, at most rowCapacity.
    uint32_t rowCapacity;
    uint32_t numTensors;      ///< TensorView descriptors (one per model input).
    uint32_t reserved;
    Span     rowRecords;
    Span     tensorViews;
    Span     inputPayload;
    Span     results;
};

/// One per row (sample) of the slot. The identity is the caller's and is echoed in the row's result.
struct RowRecord {
    uint32_t contextId;
    uint32_t generation;
    uint32_t groupId;
    uint32_t flags;  ///< ROW_FLAG_*.
};

/// Element types of the tensors.
enum class ScalarType : uint32_t { Unspecified = 0, F32 = 1, F16 = 2 };

/// Descriptor of one input tensor: rank 2, [numRows, width], dense rows. Every field is fixed by the session's layout except
/// extent[0]; acquire() prefills the record and setup() rejects one that differs.
struct TensorView {
    uint32_t tensorId;        //!< Index of the model input.
    uint32_t scalarType;      //!< ScalarType of the model input.
    uint32_t rank;            //!< Always 2.
    uint32_t flags;           //!< No flag is defined: always 0.
    uint64_t extent[4];       //!< {numRows, width, 0, 0}: the producer sets extent[0]; the unused entries are 0.
    uint64_t strideBytes[4];  //!< {width x scalar bytes, scalar bytes, 0, 0}: dense rows; the unused entries are 0.
    Span     payload;         //!< The input tensor's [rowCapacity, width] region of the arena.
};

/// What happened to a row.
enum class RowStatus : uint16_t {
    Ok,               ///< The row's outputs are valid.
    Inactive,         ///< The row is not active.
    NonFiniteInput,   ///< An input value of the row is NaN or infinite: its outputs are not valid.
    NonFiniteOutput,  ///< An output value of the row is NaN or infinite.
    Count             ///< Number of statuses; not a status.
};

inline constexpr uint32_t ROW_STATUS_COUNT = static_cast<uint32_t>(RowStatus::Count);

/// One per row of the result, in row order.
struct RowResult {
    uint32_t contextId;   ///< Echo of the row's RowRecord.
    uint32_t generation;
    uint32_t groupId;
    int16_t  argmax;      ///< Index of the largest value of the argmax output for an Ok row; NO_ARGMAX otherwise.
    uint16_t status;      ///< RowStatus.
};

/// Header of the result block: the RowResult rows follow it, then the output tensors.
struct ResultHeader {
    uint32_t abiVersion;
    uint32_t rowCount;  ///< numRows of the slot.
    uint32_t status;    ///< 0: the slot ran.
    uint32_t reserved;
    uint64_t slotId;
    uint64_t generation;
    uint64_t modelVersion;
};

// Any layout change must bump ABI_VERSION.
#define CUMAC_AIRAN_ABI_CHECK_TYPE(T)                                               \
    static_assert(std::is_standard_layout_v<T>, #T " must be standard layout");   \
    static_assert(std::is_trivially_copyable_v<T>, #T " must be trivially copyable")

CUMAC_AIRAN_ABI_CHECK_TYPE(Span);
CUMAC_AIRAN_ABI_CHECK_TYPE(SlotHeader);
CUMAC_AIRAN_ABI_CHECK_TYPE(RowRecord);
CUMAC_AIRAN_ABI_CHECK_TYPE(TensorView);
CUMAC_AIRAN_ABI_CHECK_TYPE(RowResult);
CUMAC_AIRAN_ABI_CHECK_TYPE(ResultHeader);
#undef CUMAC_AIRAN_ABI_CHECK_TYPE

static_assert(sizeof(Span) == 16 && alignof(Span) == 8);
static_assert(sizeof(SlotHeader) == 120 && alignof(SlotHeader) == 8);
static_assert(offsetof(SlotHeader, slotId) == 8);
static_assert(offsetof(SlotHeader, deadlineMonoNs) == 32);
static_assert(offsetof(SlotHeader, numRows) == 40);
static_assert(offsetof(SlotHeader, rowRecords) == 56);
static_assert(offsetof(SlotHeader, results) == 104);
static_assert(sizeof(RowRecord) == 16 && alignof(RowRecord) == 4);
static_assert(sizeof(TensorView) == 96 && alignof(TensorView) == 8);
static_assert(offsetof(TensorView, extent) == 16);
static_assert(offsetof(TensorView, strideBytes) == 48);
static_assert(offsetof(TensorView, payload) == 80);
static_assert(sizeof(RowResult) == 16 && alignof(RowResult) == 4);
static_assert(offsetof(RowResult, argmax) == 12);
static_assert(offsetof(RowResult, status) == 14);
static_assert(sizeof(ResultHeader) == 40 && alignof(ResultHeader) == 8);
static_assert(offsetof(ResultHeader, slotId) == 16);

}  // namespace cumac_ml::airan

#endif  // CUMAC_AIRAN_INFERENCE_ABI_H_
