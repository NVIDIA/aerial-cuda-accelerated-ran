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

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "airanUtil.h"

namespace cumac_ml::airan {
namespace {

TEST(AiranUtil, Sha256KnownVectors)
{
    EXPECT_EQ(sha256Hex("", 0), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(sha256Hex("abc", 3), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string twoBlocks = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    EXPECT_EQ(sha256Hex(twoBlocks.data(), twoBlocks.size()),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

TEST(AiranUtil, ReadFileReportsMissingFile)
{
    std::vector<uint8_t> bytes;
    EXPECT_EQ(readFile("/nonexistent/airan/model.bin", &bytes), Status::IO_ERROR);
    EXPECT_EQ(readFile("/nonexistent", nullptr), Status::INVALID_INPUT);
}

TEST(AiranUtil, Names)
{
    EXPECT_STREQ(statusName(Status::RECOVERY_REQUIRED), "RECOVERY_REQUIRED");
    EXPECT_STREQ(ioModeName(IoMode::PinnedHost), "host");
    EXPECT_STREQ(backendName(Backend::CudaKernel), "cuda");
    EXPECT_EQ(scalarBytes(ScalarType::F16), 2U);
    EXPECT_EQ(scalarBytes(ScalarType::Unspecified), 0U);
}

}  // namespace
}  // namespace cumac_ml::airan
