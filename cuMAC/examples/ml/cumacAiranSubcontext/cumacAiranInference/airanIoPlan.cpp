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

#include "airanIoPlan.h"

#include <new>

#include "airanUtil.h"

namespace cumac_ml::airan {

namespace {

constexpr uint64_t RECORD_ALIGN_BYTES = 8;  // records packed inside the metadata block

[[nodiscard]] bool checkedMul(uint64_t a, uint64_t b, uint64_t* out) noexcept
{
    return !__builtin_mul_overflow(a, b, out);
}

[[nodiscard]] bool checkedAdd(uint64_t a, uint64_t b, uint64_t* out) noexcept
{
    return !__builtin_add_overflow(a, b, out);
}

[[nodiscard]] bool alignUp(uint64_t value, uint64_t alignment, uint64_t* out) noexcept
{
    uint64_t sum = 0;
    if (!checkedAdd(value, alignment - 1U, &sum)) {
        return false;
    }
    *out = sum / alignment * alignment;
    return true;
}

/// Appends a region of count x elementBytes at the cursor, aligned to `alignment`.
[[nodiscard]] bool place(uint64_t* cursor, uint64_t count, uint64_t elementBytes, uint64_t alignment, Span* span) noexcept
{
    uint64_t bytes = 0;
    uint64_t start = 0;
    uint64_t end   = 0;
    if (!checkedMul(count, elementBytes, &bytes) || !alignUp(*cursor, alignment, &start) || !checkedAdd(start, bytes, &end)) {
        return false;
    }
    *span   = Span{start, bytes};
    *cursor = end;
    return true;
}

[[nodiscard]] bool validTensors(const std::vector<TensorSpec>& tensors) noexcept
{
    if (tensors.empty() || tensors.size() > MAX_TENSORS) {
        return false;
    }
    for (const TensorSpec& t : tensors) {
        if (scalarBytes(t.type) == 0 || t.width == 0 || t.width > MAX_TENSOR_WIDTH) {
            return false;
        }
    }
    return true;
}

}  // namespace

Status computeIoPlan(const IoPlanRequest& request, IoPlan* plan)
{
    if (plan == nullptr) {
        return Status::INVALID_INPUT;
    }
    *plan = IoPlan{};
    if (request.rowCapacity == 0 || request.rowCapacity > MAX_ROWS || request.ringDepth == 0 ||
        request.ringDepth > MAX_RING_DEPTH || !validTensors(request.inputs) || !validTensors(request.outputs)) {
        AIRAN_LOGE("invalid I/O plan request: rows={} ring={} inputs={} outputs={}", request.rowCapacity,
                   request.ringDepth, request.inputs.size(), request.outputs.size());
        return Status::INVALID_INPUT;
    }
    const uint64_t rows = request.rowCapacity;

    // Layout of entry 0; later entries are the same slice shifted by the stride.
    static_assert(sizeof(SlotHeader) % RECORD_ALIGN_BYTES == 0 && sizeof(RowRecord) % RECORD_ALIGN_BYTES == 0 &&
                      sizeof(TensorView) % RECORD_ALIGN_BYTES == 0,
                  "metadata records must keep 8-byte alignment when packed");
    static_assert(sizeof(ResultHeader) % alignof(RowResult) == 0, "the result rows follow the result header");
    EntryIoLayout first{};
    uint64_t cursor = 0;
    bool     ok     = place(&cursor, 1, sizeof(SlotHeader), IO_ALIGN_BYTES, &first.header) &&
               place(&cursor, rows, sizeof(RowRecord), RECORD_ALIGN_BYTES, &first.rows) &&
               place(&cursor, request.inputs.size(), sizeof(TensorView), RECORD_ALIGN_BYTES, &first.tensors);
    first.metadata = Span{first.header.offsetBytes, cursor - first.header.offsetBytes};

    uint64_t inputStart = 0;
    ok = ok && alignUp(cursor, IO_ALIGN_BYTES, &inputStart);
    cursor = inputStart;
    for (std::size_t i = 0; ok && i < request.inputs.size(); ++i) {
        const TensorSpec& t = request.inputs[i];
        ok = place(&cursor, rows * t.width, scalarBytes(t.type), IO_ALIGN_BYTES, &first.inputTensors[i]);
    }
    first.input = Span{inputStart, cursor - inputStart};

    Span     resultHeader{};
    uint64_t resultStart = 0;
    ok = ok && alignUp(cursor, IO_ALIGN_BYTES, &resultStart) &&
         place(&cursor, 1, sizeof(ResultHeader), IO_ALIGN_BYTES, &resultHeader) &&
         place(&cursor, rows, sizeof(RowResult), alignof(RowResult), &first.resultRows);
    for (std::size_t i = 0; ok && i < request.outputs.size(); ++i) {
        const TensorSpec& t = request.outputs[i];
        ok = place(&cursor, rows * t.width, scalarBytes(t.type), IO_ALIGN_BYTES, &first.outputTensors[i]);
    }
    first.results = Span{resultStart, cursor - resultStart};

    uint64_t stride  = 0;
    uint64_t used    = 0;
    uint64_t mapped  = 0;
    ok = ok && alignUp(cursor, IO_ALIGN_BYTES, &stride) && checkedMul(stride, request.ringDepth, &used) &&
         alignUp(used, GPU_PAGE_BYTES, &mapped);
    if (!ok) {
        AIRAN_LOGE("I/O plan arithmetic overflows: rows={} ring={}", request.rowCapacity, request.ringDepth);
        return Status::INVALID_INPUT;
    }

    plan->rowCapacity      = request.rowCapacity;
    plan->numInputs        = static_cast<uint32_t>(request.inputs.size());
    plan->numOutputs       = static_cast<uint32_t>(request.outputs.size());
    plan->entryStrideBytes = stride;
    plan->usedBytes        = used;
    plan->mappedBytes      = mapped;
    try {
        plan->entries.reserve(request.ringDepth);
        for (uint32_t e = 0; e < request.ringDepth; ++e) {
            const uint64_t shift = static_cast<uint64_t>(e) * stride;
            EntryIoLayout  entry = first;
            for (Span* span : {&entry.metadata, &entry.header, &entry.rows, &entry.tensors, &entry.input, &entry.results,
                               &entry.resultRows}) {
                span->offsetBytes += shift;
            }
            for (uint32_t i = 0; i < plan->numInputs; ++i) {
                entry.inputTensors[i].offsetBytes += shift;
            }
            for (uint32_t i = 0; i < plan->numOutputs; ++i) {
                entry.outputTensors[i].offsetBytes += shift;
            }
            entry.slice = Span{shift, stride};
            plan->entries.push_back(entry);
        }
    } catch (const std::bad_alloc&) {
        AIRAN_LOGE("the I/O plan of {} entries could not be allocated", request.ringDepth);
        *plan = IoPlan{};
        return Status::INVALID_INPUT;
    }
    return Status::OK;
}

}  // namespace cumac_ml::airan
