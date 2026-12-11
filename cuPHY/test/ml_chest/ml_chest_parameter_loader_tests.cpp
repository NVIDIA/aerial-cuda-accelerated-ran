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

#include "ml_chest/model/third_party/chain/common/params_io.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>

namespace {

template <class F>
void rejects(F&& operation, std::string_view diagnostic)
{
    try {
        operation();
    } catch (const mlchest::ParameterError& e) {
        EXPECT_NE(std::string_view(e.what()).find(diagnostic), std::string_view::npos) << e.what();
        return;
    }
    FAIL() << "expected ParameterError: " << diagnostic;
}

class ParamFiles final {
public:
    ParamFiles()
    {
        auto pattern = (std::filesystem::temp_directory_path() / "ml_chest_params_XXXXXX").string();
        if (::mkdtemp(pattern.data()) == nullptr) { throw std::runtime_error("mkdtemp failed"); }
        directory_ = pattern;
    }
    ParamFiles(const ParamFiles&) = delete;
    ParamFiles& operator=(const ParamFiles&) = delete;
    ~ParamFiles() noexcept
    {
        std::error_code error;
        std::filesystem::remove_all(directory_, error);
    }
    [[nodiscard]] std::string prefix() const { return (directory_ / "params").string(); }
    void index(std::string_view text) const
    {
        std::ofstream out(prefix() + ".idx", std::ios::binary);
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!out) { throw std::runtime_error("write index failed"); }
    }
    void binary(std::span<const std::byte> bytes) const
    {
        std::ofstream out(prefix() + ".bin", std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!out) { throw std::runtime_error("write binary failed"); }
    }
private:
    std::filesystem::path directory_;
};

// Four f32 weights (16 B), one i32 scalar (4 B), four untyped bytes (4 B).
inline constexpr std::string_view CANONICAL = "w f32 0 2 2 2\nstep i32 16 0\nq u8 20 1 4\n";

std::array<std::byte, 24> payload()
{
    const std::array<float, 4> weights{1.25f, -2.5f, 3.f, 4.f};
    const int step{-17};
    const std::array<std::uint8_t, 4> codes{0, 1, 127, 255};
    std::array<std::byte, 24> bytes{};
    std::memcpy(bytes.data(), weights.data(), sizeof(weights));
    std::memcpy(bytes.data() + 16, &step, sizeof(step));
    std::memcpy(bytes.data() + 20, codes.data(), sizeof(codes));
    return bytes;
}

TEST(MlChestParameterLoader, MissingFiles)
{
    const ParamFiles files;
    rejects([&] { mlchest::Blob blob(files.prefix()); }, "cannot open");
    files.index(CANONICAL);
    rejects([&] { mlchest::Blob blob(files.prefix()); }, ".bin");
}

TEST(MlChestParameterLoader, ValidCommentedIndexAndTypedAccess)
{
    const ParamFiles files;
    files.index("# exported parameters\r\n \t\r\n"
                " w f32 0 2 2 2 # matrix\r\n"
                "step i32 16 0\r\nq u8 20 1 4"); // Last record need not end with a newline.
    files.binary(payload());
    const mlchest::Blob blob(files.prefix(), CANONICAL);
    EXPECT_EQ(blob.at("w").shape, (std::vector<int>{2, 2}));
    EXPECT_EQ(blob.at("w").numel(), 4u);
    EXPECT_EQ(blob.at("w").f, (std::vector<float>{1.25f, -2.5f, 3.f, 4.f}));
    EXPECT_TRUE(blob.at("step").shape.empty());
    EXPECT_EQ(blob.at("step").numel(), 1u);
    EXPECT_EQ(blob.at("step").i, std::vector<int>{-17});
    EXPECT_EQ(blob.at("q").u, (std::vector<std::uint8_t>{0, 1, 127, 255}));
    EXPECT_FLOAT_EQ(blob.f32("w")[0], 1.25f);
    EXPECT_EQ(blob.u8("q")[3], 255u);
    EXPECT_FALSE(blob.has("missing"));
    rejects([&] { (void)blob.at("missing"); }, "missing tensor");
    rejects([&] { (void)blob.f32("step"); }, "not f32");
    rejects([&] { (void)blob.u8("w"); }, "not u8");

    // Offsets are locations, not part of the tensor schema; overrides may reorder records/data.
    const mlchest::Blob relocated_schema(files.prefix(), "q u8 0 1 4\nw f32 4 2 2 2\nstep i32 20 0\n");
    EXPECT_FLOAT_EQ(relocated_schema.f32("w")[1], -2.5f);
}

TEST(MlChestParameterLoader, RejectsFp8NaNWeightCodes)
{
    static constexpr std::string_view names[]{
        "dec_stages.0.up.skip_geglu_dw.0.weight_q",
        "dec_stages.0.up.skip_geglu_v.weight_q",
        "dec_stages.0.up.skip_geglu_g.weight_q",
        "dec_stages.0.up.skip_post_conv.weight_q",
        "weight_q",
    };
    const ParamFiles files;
    for (const auto name : names) {
        const std::string schema = "w f32 0 2 2 2\nstep i32 16 0\n" + std::string(name) + " u8 20 1 4\n";
        files.index(schema);
        for (const auto code : {0x7fu, 0xffu}) {
            for (const std::size_t element : {0u, 2u, 3u}) {
                SCOPED_TRACE(::testing::Message() << name << " code " << code << " element " << element);
                auto bytes = payload();
                bytes[22] = std::byte{0x7e};
                bytes[23] = std::byte{0xfe};
                bytes[20 + element] = static_cast<std::byte>(code);
                files.binary(bytes);
                const std::string diagnostic = "FP8 E4M3 NaN weight code: " + std::string(name);
                rejects([&] { mlchest::Blob blob(files.prefix(), schema); }, diagnostic);
                rejects([&] { mlchest::Blob blob(files.prefix()); }, diagnostic);
            }
        }
    }
}

TEST(MlChestParameterLoader, AcceptsEveryFiniteFp8WeightCode)
{
    const std::string name = "dec_stages.0.up.skip_geglu_v.weight_q";
    const std::string schema = name + " u8 0 1 254\n";
    std::array<std::uint8_t, 254> codes{};
    std::size_t count{};
    for (unsigned int code = 0; code <= 0xff; ++code) {
        if (code == 0x7f || code == 0xff) { continue; }
        codes[count++] = static_cast<std::uint8_t>(code);
    }
    ASSERT_EQ(count, codes.size());
    const ParamFiles files;
    files.index(schema);
    files.binary(std::as_bytes(std::span(codes)));
    const std::vector<std::uint8_t> expected(codes.begin(), codes.end());
    // Includes signed zeros, subnormals, and the finite extrema 0x7e (+448) / 0xfe (-448).
    const mlchest::Blob blob(files.prefix(), schema);
    EXPECT_EQ(blob.at(name).u, expected);
    const mlchest::Blob without_schema(files.prefix());
    EXPECT_EQ(without_schema.at(name).u, expected);
}

struct InvalidCase final {
    std::string_view index;
    std::string_view diagnostic;
};

TEST(MlChestParameterLoader, MalformedIndexesAndBinaryExtents)
{
    static constexpr InvalidCase cases[]{
        {"", "empty tensor index"},
        {"# no tensors\n \t\r\n", "empty tensor index"},
        {"w", "truncated index entry"},
        {"w f32 0", "truncated index entry"},
        {"w f16 0 1 1", "unknown dtype"},
        {"w F32 0 1 1", "unknown dtype"},
        {"w f32 x 1 1", "invalid unsigned integer"},
        {"w f32 -1 1 1", "invalid unsigned integer"},
        {"w f32 0 -1", "invalid unsigned integer"},
        {"w f32 0 1x 1", "invalid unsigned integer"},
        {"w f32 0 999999999", "invalid rank"},
        {"w f32 0 2 1", "missing dimension"},
        {"w f32 0 1 0", "invalid dimension"},
        {"w f32 0 1 -1", "invalid unsigned integer"},
        {"w f32 0 1 2147483648", "invalid dimension"},
        {"w f32 0 3 2147483647 2147483647 2147483647", "element count overflow"},
        {"w f32 0 3 2147483647 2147483647 2", "byte count overflow"},
        {"w u8 0 3 2147483647 2147483647 3", "stream extent overflow"},
        {"w f32 18446744073709551616 0", "invalid unsigned integer"},
        {"w f32 18446744073709551615 0", "stream extent overflow"},
        {"w f32 0 1 1 junk", "trailing index fields"},
        {"w f32 0 0\nw f32 0 0", "duplicate tensor"},
        {"w f32 25 0", "binary extent out of range"},
        {"w f32 24 0", "binary extent out of range"},
        {"w f32 23 0", "binary extent out of range"},
        {"w u8 9223372036854775807 1 2", "binary extent out of range"},
        {"w f32 0 1 7", "binary extent out of range"},
        {"ok f32 0 0\nbad f32 1", "truncated index entry"},
    };
    const ParamFiles files;
    files.binary(payload());
    for (const auto& test : cases) {
        SCOPED_TRACE(test.index);
        files.index(test.index);
        rejects([&] { mlchest::Blob blob(files.prefix()); }, test.diagnostic);
    }
    files.index(CANONICAL);
    const auto bytes = payload();
    files.binary(std::span(bytes).first(bytes.size() - 1));
    rejects([&] { mlchest::Blob blob(files.prefix(), CANONICAL); }, "binary extent out of range");
}

TEST(MlChestParameterLoader, RequiredTensorSchemaMismatches)
{
    static constexpr InvalidCase cases[]{
        {"step i32 16 0\nq u8 20 1 4", "missing required tensor: w"},
        {"w f32 0 1 4\nstep i32 16 0\nq u8 20 1 4", "dtype/shape"}, // Same byte count, wrong rank.
        {"w f32 0 2 1 4\nstep i32 16 0\nq u8 20 1 4", "dtype/shape"}, // Same rank and byte count.
        {"w f32 0 2 1 2\nstep i32 16 0\nq u8 20 1 4", "dtype/shape"},
        {"w i32 0 2 2 2\nstep i32 16 0\nq u8 20 1 4", "dtype/shape"}, // Same-width wrong dtype.
        {"w f32 0 2 2 2\nstep i32 16 1 1\nq u8 20 1 4", "dtype/shape"}, // Scalar != length-one vector.
        {"w f32 0 2 2 2\nstep i32 16 0\nq u8 20 1 4\nextra f32 0 0", "absent from canonical"},
    };
    const ParamFiles files;
    files.binary(payload());
    for (const auto& test : cases) {
        SCOPED_TRACE(test.index);
        files.index(test.index);
        rejects([&] { mlchest::Blob blob(files.prefix(), CANONICAL); }, test.diagnostic);
    }
    files.index(CANONICAL);
    for (const auto schema : {"", "w f32 0 2 1", "w unknown 0 0"}) {
        SCOPED_TRACE(schema);
        rejects([&] { mlchest::Blob blob(files.prefix(), schema); }, "canonical parameter index");
    }
}

TEST(MlChestParameterLoader, SmoothOnlyAliasesRetainRecipeGate)
{
    const std::string pn = "dec_stages.1.up.skip_norm";
    const std::string smooth = pn + ".sm_lo f32 0 0\n" + pn + ".sm_hi f32 4 0\n" +
                               pn + ".sm_tlo f32 8 0\n" + pn + ".sm_thi f32 12 0\n";
    const std::string gate = pn + ".clamp_ta f32 16 0\n";
    const std::string schema = smooth + gate + pn + ".clamp_a f32 0 0\n" +
                               pn + ".clamp_b f32 4 0\n" + pn + ".clamp_tb f32 12 0\n";
    const ParamFiles files;
    files.binary(payload());
    files.index(smooth + gate);
    const mlchest::Blob blob(files.prefix(), schema);
    EXPECT_TRUE(blob.has(pn + ".sm_lo"));
    EXPECT_FALSE(blob.has(pn + ".clamp_a"));
    files.index(smooth);
    rejects([&] { mlchest::Blob missing_gate(files.prefix(), schema); }, "missing required tensor");
    files.index(pn + ".sm_lo f32 0 1 1\n" + smooth.substr(smooth.find('\n') + 1) + gate);
    rejects([&] { mlchest::Blob wrong_smooth(files.prefix(), schema); }, "dtype/shape");
    files.index(gate);
    rejects([&] { mlchest::Blob missing_replacement(files.prefix(), schema); }, "missing required tensor");
}

TEST(MlChestParameterLoader, ExportedManifest)
{
#ifdef ML_CHEST_TEST_WEIGHTS_DIR
    const std::string prefix = std::string(ML_CHEST_TEST_WEIGHTS_DIR) + "/params";
    std::ifstream in(prefix + ".idx");
    ASSERT_TRUE(in) << "cannot open exported manifest";
    std::ostringstream manifest;
    manifest << in.rdbuf();
    ASSERT_TRUE(manifest) << "cannot read exported manifest";
    ASSERT_FALSE(in.bad()) << "exported manifest read failed";
    const std::string schema = manifest.str();
    const mlchest::Blob blob(prefix, schema);
    EXPECT_TRUE(blob.has("PS1.abi_scale"));
    EXPECT_TRUE(blob.has("embed.proj.v4_dn.weight"));
#else
    GTEST_SKIP() << "ML_CHEST_TEST_WEIGHTS_DIR not supplied; synthetic loader tests need no model assets";
#endif
}

class MlChestRelativeIndex : public ::testing::TestWithParam<int> {};

TEST_P(MlChestRelativeIndex, AcceptsEdgesAndSignedComponentsWithValidSum)
{
    const int extent = GetParam();
    const int max = std::numeric_limits<int>::max();
    struct Case {
        int first;
        int second;
        int expected;
    };
    const Case cases[]{
        {0, 0, 0}, {extent - 1, 0, extent - 1}, {0, extent - 1, extent - 1},
        {-1, 1, 0}, {extent, -1, extent - 1}, {max, -max, 0},
        {max, -max + extent - 1, extent - 1},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(::testing::Message() << test.first << " + " << test.second);
        EXPECT_EQ(mlchest::checked_relative_index(test.first, test.second, extent, "test pack"), test.expected);
    }
}

TEST_P(MlChestRelativeIndex, RejectsBoundsAndSignedOverflowBeforeIndexing)
{
    const int extent = GetParam();
    const int max = std::numeric_limits<int>::max();
    const int min = std::numeric_limits<int>::min();
    struct Case {
        int first;
        int second;
        std::string_view diagnostic;
    };
    const Case cases[]{
        {-1, 0, "bounds"}, {0, -1, "bounds"}, {extent, 0, "bounds"},
        {extent - 1, 1, "bounds"}, {0, extent, "bounds"},
        {max, 0, "bounds"}, {min, 0, "bounds"}, {min, max, "bounds"},
        {max, 1, "sum overflow"}, {1, max, "sum overflow"},
        {min, -1, "sum overflow"}, {-1, min, "sum overflow"},
        {max, max, "sum overflow"}, {min, min, "sum overflow"},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(::testing::Message() << test.first << " + " << test.second);
        rejects([&] { (void)mlchest::checked_relative_index(test.first, test.second, extent, "test pack"); },
                std::string("test pack: relative index ") + std::string(test.diagnostic == "bounds"
                    ? "outside positional embedding bounds" : test.diagnostic));
    }
}

INSTANTIATE_TEST_SUITE_P(Window16And32, MlChestRelativeIndex, ::testing::Values(31, 63));

} // namespace
