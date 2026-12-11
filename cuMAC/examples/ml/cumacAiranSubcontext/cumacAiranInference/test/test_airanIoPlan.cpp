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

#include <vector>

#include <gtest/gtest.h>

#include "airanIoPlan.h"

namespace cumac_ml::airan {
namespace {

IoPlanRequest makeRequest()
{
    IoPlanRequest r;
    r.rowCapacity = 32;
    r.ringDepth   = 3;
    r.inputs      = {TensorSpec{"a", ScalarType::F16, 24}, TensorSpec{"b", ScalarType::F32, 7}};
    r.outputs     = {TensorSpec{"y", ScalarType::F32, 10}, TensorSpec{"z", ScalarType::F16, 3}};
    return r;
}

uint64_t end(const Span& s)
{
    return s.offsetBytes + s.lengthBytes;
}

TEST(AiranIoPlan, LayoutOfOneEntry)
{
    IoPlan plan;
    ASSERT_EQ(computeIoPlan(makeRequest(), &plan), Status::OK);
    ASSERT_EQ(plan.entries.size(), 3U);
    const EntryIoLayout& e = plan.entries[0];
    EXPECT_EQ(e.header.offsetBytes % IO_ALIGN_BYTES, 0U);
    EXPECT_EQ(e.header.lengthBytes, sizeof(SlotHeader));
    EXPECT_EQ(e.rows.offsetBytes, end(e.header));
    EXPECT_EQ(e.rows.lengthBytes, 32U * sizeof(RowRecord));
    EXPECT_EQ(e.tensors.offsetBytes, end(e.rows));
    EXPECT_EQ(e.tensors.lengthBytes, 2U * sizeof(TensorView));
    EXPECT_EQ(e.metadata.offsetBytes, e.header.offsetBytes);
    EXPECT_EQ(end(e.metadata), end(e.tensors));

    EXPECT_EQ(e.inputTensors[0].lengthBytes, 32U * 24U * 2U);
    EXPECT_EQ(e.inputTensors[1].lengthBytes, 32U * 7U * 4U);
    EXPECT_GE(e.input.offsetBytes, end(e.metadata));
    for (const Span& t : {e.inputTensors[0], e.inputTensors[1], e.outputTensors[0], e.outputTensors[1]}) {
        EXPECT_EQ(t.offsetBytes % IO_ALIGN_BYTES, 0U);
    }
    EXPECT_GE(e.inputTensors[1].offsetBytes, end(e.inputTensors[0]));
    EXPECT_EQ(e.input.offsetBytes, e.inputTensors[0].offsetBytes);
    EXPECT_EQ(end(e.input), end(e.inputTensors[1]));

    EXPECT_EQ(e.results.offsetBytes % IO_ALIGN_BYTES, 0U);
    EXPECT_GE(e.results.offsetBytes, end(e.input));
    EXPECT_EQ(e.resultRows.offsetBytes, e.results.offsetBytes + sizeof(ResultHeader));
    EXPECT_EQ(e.resultRows.lengthBytes, 32U * sizeof(RowResult));
    EXPECT_GE(e.outputTensors[0].offsetBytes, end(e.resultRows));
    EXPECT_EQ(e.outputTensors[0].lengthBytes, 32U * 10U * 4U);
    EXPECT_GE(e.outputTensors[1].offsetBytes, end(e.outputTensors[0]));
    EXPECT_EQ(end(e.results), end(e.outputTensors[1]));
    EXPECT_EQ(e.inputTensors[2].lengthBytes, 0U);
    EXPECT_EQ(e.outputTensors[2].lengthBytes, 0U);
}

TEST(AiranIoPlan, EntriesAreShiftedSlices)
{
    IoPlan plan;
    ASSERT_EQ(computeIoPlan(makeRequest(), &plan), Status::OK);
    ASSERT_EQ(plan.entries.size(), 3U);
    EXPECT_EQ(plan.entryStrideBytes % IO_ALIGN_BYTES, 0U);
    EXPECT_GE(plan.entryStrideBytes, end(plan.entries[0].results));
    EXPECT_EQ(plan.usedBytes, 3U * plan.entryStrideBytes);
    EXPECT_EQ(plan.mappedBytes % GPU_PAGE_BYTES, 0U);
    EXPECT_GE(plan.mappedBytes, plan.usedBytes);
    for (std::size_t i = 1; i < plan.entries.size(); ++i) {
        const uint64_t shift = i * plan.entryStrideBytes;
        EXPECT_EQ(plan.entries[i].slice.offsetBytes, shift);
        EXPECT_EQ(plan.entries[i].header.offsetBytes, plan.entries[0].header.offsetBytes + shift);
        EXPECT_EQ(plan.entries[i].inputTensors[1].offsetBytes, plan.entries[0].inputTensors[1].offsetBytes + shift);
        EXPECT_EQ(plan.entries[i].outputTensors[1].offsetBytes, plan.entries[0].outputTensors[1].offsetBytes + shift);
        EXPECT_GE(plan.entries[i].header.offsetBytes, end(plan.entries[i - 1].results));
    }
}

TEST(AiranIoPlan, RejectsBadRequests)
{
    IoPlan plan;
    IoPlanRequest r = makeRequest();
    r.rowCapacity   = 0;
    EXPECT_EQ(computeIoPlan(r, &plan), Status::INVALID_INPUT);
    EXPECT_TRUE(plan.entries.empty());
    r             = makeRequest();
    r.rowCapacity = MAX_ROWS + 1U;
    EXPECT_EQ(computeIoPlan(r, &plan), Status::INVALID_INPUT);
    r           = makeRequest();
    r.ringDepth = 0;
    EXPECT_EQ(computeIoPlan(r, &plan), Status::INVALID_INPUT);
    r = makeRequest();
    r.inputs.clear();
    EXPECT_EQ(computeIoPlan(r, &plan), Status::INVALID_INPUT);
    r = makeRequest();
    r.outputs.assign(MAX_TENSORS + 1U, TensorSpec{"o", ScalarType::F32, 1});
    EXPECT_EQ(computeIoPlan(r, &plan), Status::INVALID_INPUT);
    r                  = makeRequest();
    r.inputs[0].width  = 0;
    EXPECT_EQ(computeIoPlan(r, &plan), Status::INVALID_INPUT);
    r                  = makeRequest();
    r.outputs[1].type  = ScalarType::Unspecified;
    EXPECT_EQ(computeIoPlan(r, &plan), Status::INVALID_INPUT);
    EXPECT_EQ(computeIoPlan(makeRequest(), nullptr), Status::INVALID_INPUT);
}

}  // namespace
}  // namespace cumac_ml::airan
