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

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "airanMlp.h"
#include "airanUtil.h"

namespace cumac_ml::airan {
namespace {

/// A fresh directory under the temporary directory, removed with its files on every exit; empty when none could be made.
class ScratchDir final {
public:
    ScratchDir()
    {
        std::string pattern = (std::filesystem::temp_directory_path() / "airan_mlp_XXXXXX").string();
        if (::mkdtemp(pattern.data()) != nullptr) {
            path_ = pattern;
        }
    }
    ~ScratchDir()
    {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
    }
    ScratchDir(const ScratchDir&)            = delete;
    ScratchDir& operator=(const ScratchDir&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

TEST(AiranMlp, SerializeParseRoundTrip)
{
    const MlpModel model = makeSyntheticMlp(24, {32, 16, 5}, Activation::Silu, 7);
    ASSERT_EQ(model.layers.size(), 3U);
    EXPECT_EQ(model.inputWidth(), 24U);
    EXPECT_EQ(model.outputWidth(), 5U);
    EXPECT_EQ(model.layers[0].activation, Activation::Silu);
    EXPECT_EQ(model.layers[2].activation, Activation::None);
    const std::vector<uint8_t> bytes = serializeMlp(model);
    ASSERT_TRUE(isMlpFile(bytes.data(), bytes.size()));
    MlpModel parsed;
    ASSERT_EQ(parseMlp(bytes.data(), bytes.size(), &parsed), Status::OK);
    ASSERT_EQ(parsed.layers.size(), model.layers.size());
    for (std::size_t l = 0; l < model.layers.size(); ++l) {
        EXPECT_EQ(parsed.layers[l].inWidth, model.layers[l].inWidth);
        EXPECT_EQ(parsed.layers[l].outWidth, model.layers[l].outWidth);
        EXPECT_EQ(parsed.layers[l].activation, model.layers[l].activation);
        EXPECT_EQ(parsed.layers[l].weights, model.layers[l].weights);
        EXPECT_EQ(parsed.layers[l].bias, model.layers[l].bias);
    }
    EXPECT_EQ(serializeMlp(makeSyntheticMlp(24, {32, 16, 5}, Activation::Silu, 7)), bytes);  // deterministic
}

TEST(AiranMlp, LayerNormRoundTrip)
{
    const MlpModel model = makeSyntheticMlp(24, {32, 16, 5}, Activation::Silu, 7, 0b010U);
    EXPECT_FALSE(model.layers[0].layerNorm());
    ASSERT_TRUE(model.layers[1].layerNorm());
    EXPECT_EQ(model.layers[1].gamma.size(), 16U);
    EXPECT_EQ(model.layers[1].beta.size(), 16U);
    const std::vector<uint8_t> bytes = serializeMlp(model);
    EXPECT_EQ(bytes.size(), serializeMlp(makeSyntheticMlp(24, {32, 16, 5}, Activation::Silu, 7)).size() +
                                2U * 16U * sizeof(float));
    MlpModel parsed;
    ASSERT_EQ(parseMlp(bytes.data(), bytes.size(), &parsed), Status::OK);
    ASSERT_EQ(parsed.layers.size(), 3U);
    EXPECT_EQ(parsed.layers[1].flags, MLP_LAYER_NORM);
    EXPECT_EQ(parsed.layers[1].gamma, model.layers[1].gamma);
    EXPECT_EQ(parsed.layers[1].beta, model.layers[1].beta);
    EXPECT_TRUE(parsed.layers[0].gamma.empty());
    EXPECT_EQ(serializeMlp(parsed), bytes);
}

TEST(AiranMlp, RejectsBrokenFiles)
{
    const std::vector<uint8_t> good = serializeMlp(makeSyntheticMlp(4, {3}, Activation::Relu, 1));
    MlpModel parsed;
    std::vector<uint8_t> bad = good;
    bad[0]                   = 'X';
    EXPECT_FALSE(isMlpFile(bad.data(), bad.size()));
    EXPECT_EQ(parseMlp(bad.data(), bad.size(), &parsed), Status::INVALID_INPUT);
    bad = good;
    bad.pop_back();
    EXPECT_EQ(parseMlp(bad.data(), bad.size(), &parsed), Status::INVALID_INPUT);
    bad = good;
    bad.push_back(0);
    EXPECT_EQ(parseMlp(bad.data(), bad.size(), &parsed), Status::INVALID_INPUT);
    bad = good;
    const uint32_t unknownActivation = 9;
    std::memcpy(bad.data() + 16 + 8, &unknownActivation, sizeof(unknownActivation));
    EXPECT_EQ(parseMlp(bad.data(), bad.size(), &parsed), Status::INVALID_INPUT);
    bad = good;
    const uint32_t unknownFlag = 2;
    std::memcpy(bad.data() + 16 + 12, &unknownFlag, sizeof(unknownFlag));
    EXPECT_EQ(parseMlp(bad.data(), bad.size(), &parsed), Status::INVALID_INPUT);
    bad = good;
    std::memcpy(bad.data() + 16 + 12, &MLP_LAYER_NORM, sizeof(MLP_LAYER_NORM));  // no gamma and beta follow
    EXPECT_EQ(parseMlp(bad.data(), bad.size(), &parsed), Status::INVALID_INPUT);
    bad = good;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(bad.data() + bad.size() - sizeof(float), &nan, sizeof(nan));
    EXPECT_EQ(parseMlp(bad.data(), bad.size(), &parsed), Status::INVALID_INPUT);

    MlpModel unchained = makeSyntheticMlp(4, {3, 2}, Activation::Relu, 1);
    unchained.layers[1].inWidth = 5;
    EXPECT_EQ(writeMlpFile("/tmp/airan_unchained.bin", unchained), Status::INVALID_INPUT);
}

TEST(AiranMlp, ForwardPass)
{
    MlpModel m;
    MlpLayer l;
    l.inWidth    = 2;
    l.outWidth   = 2;
    l.activation = Activation::Relu;
    l.weights    = {1.0F, 2.0F, -1.0F, 0.5F};  // y0 = x0 + 2 x1, y1 = -x0 + 0.5 x1
    l.bias       = {0.5F, 0.0F};
    m.layers.push_back(l);
    const std::vector<float> x = {1.0F, 1.0F, 2.0F, -4.0F};
    const std::vector<float> y = mlpForward(m, x.data(), 2, false);
    ASSERT_EQ(y.size(), 4U);
    EXPECT_FLOAT_EQ(y[0], 3.5F);
    EXPECT_FLOAT_EQ(y[1], 0.0F);  // relu(-0.5)
    EXPECT_FLOAT_EQ(y[2], 0.0F);  // relu(2 - 8 + 0.5)
    EXPECT_FLOAT_EQ(y[3], 0.0F);  // relu(-2 - 2)
    m.layers[0].activation = Activation::Silu;
    const std::vector<float> s = mlpForward(m, x.data(), 1, false);
    EXPECT_NEAR(static_cast<double>(s[0]), 3.5 / (1.0 + std::exp(-3.5)), 1e-6);
}

// The same model and values as the LayerNorm case of the Python writer's test (test_airan_mlp.py), from NumPy.
TEST(AiranMlp, LayerNormForwardPass)
{
    MlpModel m;
    MlpLayer l;
    l.inWidth    = 2;
    l.outWidth   = 3;
    l.activation = Activation::Silu;
    l.flags      = MLP_LAYER_NORM;
    l.weights    = {1.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F};
    l.bias       = {0.0F, 0.0F, 0.0F};
    l.gamma      = {1.0F, 2.0F, 0.5F};
    l.beta       = {0.0F, 0.1F, -0.1F};
    m.layers.push_back(l);
    const std::vector<float> x = {1.0F, 2.0F};
    const std::vector<float> y = mlpForward(m, x.data(), 1, false);
    ASSERT_EQ(y.size(), 3U);
    EXPECT_NEAR(static_cast<double>(y[0]), -0.27814253, 1e-6);
    EXPECT_NEAR(static_cast<double>(y[1]), 0.05249792, 1e-6);
    EXPECT_NEAR(static_cast<double>(y[2]), 0.32041507, 1e-6);
}

TEST(AiranMlp, FileRoundTrip)
{
    const ScratchDir dir;
    ASSERT_FALSE(dir.path().empty()) << "cannot create a temporary directory";
    const std::filesystem::path path  = dir.path() / "model.mlp";
    const MlpModel              model = makeSyntheticMlp(8, {4}, Activation::None, 3);
    ASSERT_EQ(writeMlpFile(path.string(), model), Status::OK);
    std::vector<uint8_t> bytes;
    ASSERT_EQ(readFile(path.string(), &bytes), Status::OK);
    EXPECT_EQ(bytes, serializeMlp(model));
}

}  // namespace
}  // namespace cumac_ml::airan
