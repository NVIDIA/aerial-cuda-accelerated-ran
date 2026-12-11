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

#ifndef CUMAC_AIRAN_INFERENCE_IO_PLAN_H_
#define CUMAC_AIRAN_INFERENCE_IO_PLAN_H_

// Byte layout of the I/O arena: one slice per ring entry with the slot metadata, the input tensors and the result block.
// Every input tensor has a fixed place, [rowCapacity, width] dense rows, so the engines read it without a descriptor.
// Pure arithmetic, no CUDA; every offset is relative to the arena base.

#include <array>
#include <cstdint>
#include <vector>

#include "airanAbi.h"
#include "airanTypes.h"

namespace cumac_ml::airan {

/// GPU page size that GDRCopy pins and maps; the arena is a whole number of pages.
inline constexpr uint64_t GPU_PAGE_BYTES = 65536;
/// Alignment of the entry slices, of the metadata, input and result blocks, and of every tensor. The records inside a block
/// (the SlotHeader, RowRecord and TensorView records of the metadata, the RowResult rows of the results) are packed after
/// the block's start, so the metadata stays one contiguous write.
inline constexpr uint64_t IO_ALIGN_BYTES = 256;

struct IoPlanRequest {
    uint32_t rowCapacity = 0;
    uint32_t ringDepth   = 0;
    std::vector<TensorSpec> inputs;
    std::vector<TensorSpec> outputs;
};

/// Regions of one ring entry, as arena-relative spans.
struct EntryIoLayout {
    Span slice;     ///< The whole entry.
    Span metadata;  ///< header, rows and tensor views back to back: published with one write.
    Span header;    ///< SlotHeader.
    Span rows;      ///< RowRecord[rowCapacity].
    Span tensors;   ///< TensorView[number of inputs].
    Span input;     ///< All input tensors.
    std::array<Span, MAX_TENSORS> inputTensors{};   ///< [rowCapacity, width] of every input.
    Span results;   ///< ResultHeader, RowResult[rowCapacity] and the output tensors: read with one read.
    Span resultRows;
    std::array<Span, MAX_TENSORS> outputTensors{};  ///< [rowCapacity, width] of every output.
};

struct IoPlan {
    uint32_t rowCapacity = 0;
    uint32_t numInputs   = 0;
    uint32_t numOutputs  = 0;
    uint64_t entryStrideBytes = 0;
    uint64_t usedBytes   = 0;  ///< ringDepth x entryStrideBytes.
    uint64_t mappedBytes = 0;  ///< usedBytes rounded up to the GPU page size.
    std::vector<EntryIoLayout> entries;
};

/**
 * Checked layout computation.
 *
 * @param[in]  request capacities and tensors
 * @param[out] plan    the layout (empty on failure)
 * @return OK; INVALID_INPUT on zero or oversize capacities, unknown types, too many tensors or an overflow
 */
[[nodiscard]] Status computeIoPlan(const IoPlanRequest& request, IoPlan* plan);

}  // namespace cumac_ml::airan

#endif  // CUMAC_AIRAN_INFERENCE_IO_PLAN_H_
