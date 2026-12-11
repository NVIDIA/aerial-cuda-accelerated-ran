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

#include "airanMlp.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <random>

#include <cuda_fp16.h>

#include "airanUtil.h"

namespace cumac_ml::airan {

namespace {

constexpr char        MAGIC[8]     = {'A', 'I', 'R', 'A', 'N', 'M', 'L', 'P'};
constexpr std::size_t HEADER_BYTES = sizeof(MAGIC) + 2 * sizeof(uint32_t);
constexpr std::size_t LAYER_BYTES  = 4 * sizeof(uint32_t);

uint32_t readU32(const uint8_t* p) noexcept
{
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void appendU32(std::vector<uint8_t>& out, uint32_t v)
{
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(v));
}

void appendFloats(std::vector<uint8_t>& out, const std::vector<float>& v)
{
    const auto* p = reinterpret_cast<const uint8_t*>(v.data());
    out.insert(out.end(), p, p + v.size() * sizeof(float));
}

float toHalfAndBack(float v) noexcept
{
    return __half2float(__float2half_rn(v));
}

float activate(Activation a, float x) noexcept
{
    switch (a) {
    case Activation::Relu: return x > 0.0F ? x : 0.0F;
    case Activation::Silu: return x / (1.0F + std::exp(-x));
    case Activation::None: break;
    }
    return x;
}

[[nodiscard]] bool consistent(const MlpModel& model) noexcept
{
    if (model.layers.empty() || model.layers.size() > MLP_MAX_LAYERS) {
        return false;
    }
    for (std::size_t l = 0; l < model.layers.size(); ++l) {
        const MlpLayer&   layer     = model.layers[l];
        const std::size_t normWidth = layer.layerNorm() ? layer.outWidth : 0U;
        if (layer.inWidth == 0 || layer.outWidth == 0 || layer.inWidth > MLP_MAX_WIDTH || layer.outWidth > MLP_MAX_WIDTH ||
            static_cast<uint32_t>(layer.activation) > static_cast<uint32_t>(Activation::Silu) ||
            (layer.flags & ~MLP_LAYER_NORM) != 0 ||
            layer.weights.size() != static_cast<std::size_t>(layer.inWidth) * layer.outWidth ||
            layer.bias.size() != layer.outWidth || layer.gamma.size() != normWidth || layer.beta.size() != normWidth ||
            (l > 0 && model.layers[l - 1].outWidth != layer.inWidth)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool allFinite(const std::vector<float>& values) noexcept
{
    for (const float v : values) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

void readFloats(const uint8_t* data, std::size_t* cursor, std::vector<float>* values, std::size_t count)
{
    values->resize(count);
    std::memcpy(values->data(), data + *cursor, count * sizeof(float));
    *cursor += count * sizeof(float);
}

}  // namespace

const char* activationName(Activation activation) noexcept
{
    switch (activation) {
    case Activation::None: return "none";
    case Activation::Relu: return "relu";
    case Activation::Silu: return "silu";
    }
    return "unknown";
}

bool isMlpFile(const uint8_t* data, std::size_t bytes) noexcept
{
    return data != nullptr && bytes >= HEADER_BYTES && std::memcmp(data, MAGIC, sizeof(MAGIC)) == 0 &&
           readU32(data + sizeof(MAGIC)) == MLP_VERSION;
}

Status parseMlp(const uint8_t* data, std::size_t bytes, MlpModel* model)
{
    if (model == nullptr) {
        return Status::INVALID_INPUT;
    }
    *model = MlpModel{};
    if (!isMlpFile(data, bytes)) {
        AIRAN_LOGE("not an MLP file (magic or version)");
        return Status::INVALID_INPUT;
    }
    const uint32_t layers = readU32(data + sizeof(MAGIC) + sizeof(uint32_t));
    if (layers == 0 || layers > MLP_MAX_LAYERS || bytes < HEADER_BYTES + layers * LAYER_BYTES) {
        AIRAN_LOGE("MLP file: bad layer count {}", layers);
        return Status::INVALID_INPUT;
    }
    MlpModel    m;
    std::size_t cursor = HEADER_BYTES;
    m.layers.resize(layers);
    uint64_t values      = 0;
    uint32_t previousOut = 0;
    for (MlpLayer& layer : m.layers) {
        layer.inWidth             = readU32(data + cursor);
        layer.outWidth            = readU32(data + cursor + 4);
        const uint32_t activation = readU32(data + cursor + 8);
        layer.flags               = readU32(data + cursor + 12);
        // Every layer description is checked before any parameter is read.
        if ((layer.flags & ~MLP_LAYER_NORM) != 0 || layer.inWidth == 0 || layer.outWidth == 0 ||
            layer.inWidth > MLP_MAX_WIDTH || layer.outWidth > MLP_MAX_WIDTH ||
            activation > static_cast<uint32_t>(Activation::Silu) || (previousOut != 0 && layer.inWidth != previousOut)) {
            AIRAN_LOGE("MLP file: bad layer description (widths, chaining, activation or flags)");
            return Status::INVALID_INPUT;
        }
        layer.activation = static_cast<Activation>(activation);
        previousOut      = layer.outWidth;
        values += static_cast<uint64_t>(layer.inWidth) * layer.outWidth + layer.outWidth +
                  (layer.layerNorm() ? 2U * static_cast<uint64_t>(layer.outWidth) : 0U);
        cursor += LAYER_BYTES;
    }
    if (bytes != cursor + values * sizeof(float)) {
        AIRAN_LOGE("MLP file: {} B, the layers need {} B", bytes, cursor + values * sizeof(float));
        return Status::INVALID_INPUT;
    }
    for (MlpLayer& layer : m.layers) {
        readFloats(data, &cursor, &layer.weights, static_cast<std::size_t>(layer.inWidth) * layer.outWidth);
        readFloats(data, &cursor, &layer.bias, layer.outWidth);
        if (layer.layerNorm()) {
            readFloats(data, &cursor, &layer.gamma, layer.outWidth);
            readFloats(data, &cursor, &layer.beta, layer.outWidth);
        }
        if (!allFinite(layer.weights) || !allFinite(layer.bias) || !allFinite(layer.gamma) || !allFinite(layer.beta)) {
            AIRAN_LOGE("MLP file: a non-finite value in a layer");
            return Status::INVALID_INPUT;
        }
    }
    if (!consistent(m)) {
        AIRAN_LOGE("MLP file: inconsistent layers (widths do not chain or an unknown activation)");
        return Status::INVALID_INPUT;
    }
    *model = std::move(m);
    return Status::OK;
}

std::vector<uint8_t> serializeMlp(const MlpModel& model)
{
    std::vector<uint8_t> out(MAGIC, MAGIC + sizeof(MAGIC));
    appendU32(out, MLP_VERSION);
    appendU32(out, static_cast<uint32_t>(model.layers.size()));
    for (const MlpLayer& layer : model.layers) {
        appendU32(out, layer.inWidth);
        appendU32(out, layer.outWidth);
        appendU32(out, static_cast<uint32_t>(layer.activation));
        appendU32(out, layer.flags);
    }
    for (const MlpLayer& layer : model.layers) {
        appendFloats(out, layer.weights);
        appendFloats(out, layer.bias);
        if (layer.layerNorm()) {
            appendFloats(out, layer.gamma);
            appendFloats(out, layer.beta);
        }
    }
    return out;
}

Status writeMlpFile(const std::string& path, const MlpModel& model)
{
    if (!consistent(model)) {
        return Status::INVALID_INPUT;
    }
    for (const MlpLayer& layer : model.layers) {
        if (!allFinite(layer.weights) || !allFinite(layer.bias) || !allFinite(layer.gamma) || !allFinite(layer.beta)) {
            AIRAN_LOGE("{} not written: a parameter of the model is not finite", path);
            return Status::INVALID_INPUT;
        }
    }
    const std::vector<uint8_t> bytes = serializeMlp(model);
    std::ofstream              out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        AIRAN_LOGE("cannot write {}", path);
        return Status::IO_ERROR;
    }
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();  // a buffered write can still fail here
    return out ? Status::OK : Status::IO_ERROR;
}

MlpModel makeSyntheticMlp(uint32_t inputWidth, const std::vector<uint32_t>& widths, Activation hidden, uint64_t seed,
                          uint32_t layerNormMask)
{
    MlpModel        model;
    std::mt19937_64 rng(seed);
    uint32_t        in = inputWidth;
    for (std::size_t l = 0; l < widths.size(); ++l) {
        MlpLayer layer;
        layer.inWidth    = in;
        layer.outWidth   = widths[l];
        layer.activation = l + 1 == widths.size() ? Activation::None : hidden;
        const float limit = std::sqrt(6.0F / static_cast<float>(layer.inWidth + layer.outWidth));
        std::uniform_real_distribution<float> w(-limit, limit);
        std::uniform_real_distribution<float> b(-0.1F, 0.1F);
        layer.weights.resize(static_cast<std::size_t>(layer.inWidth) * layer.outWidth);
        for (float& v : layer.weights) {
            v = w(rng);
        }
        layer.bias.resize(layer.outWidth);
        for (float& v : layer.bias) {
            v = b(rng);
        }
        if (l < 32 && ((layerNormMask >> l) & 1U) != 0) {
            std::uniform_real_distribution<float> g(0.8F, 1.2F);
            layer.flags = MLP_LAYER_NORM;
            layer.gamma.resize(layer.outWidth);
            layer.beta.resize(layer.outWidth);
            for (float& v : layer.gamma) {
                v = g(rng);
            }
            for (float& v : layer.beta) {
                v = b(rng);
            }
        }
        in = layer.outWidth;
        model.layers.push_back(std::move(layer));
    }
    return model;
}

std::vector<float> mlpForward(const MlpModel& model, const float* input, uint32_t rows, bool roundToHalf)
{
    const auto round = [roundToHalf](float v) { return roundToHalf ? toHalfAndBack(v) : v; };
    std::vector<float> x(input, input + static_cast<std::size_t>(rows) * model.inputWidth());
    for (float& v : x) {
        v = round(v);
    }
    std::vector<float> z;
    for (const MlpLayer& layer : model.layers) {
        std::vector<float> y(static_cast<std::size_t>(rows) * layer.outWidth);
        z.resize(layer.outWidth);
        for (uint32_t r = 0; r < rows; ++r) {
            const float* xr = x.data() + static_cast<std::size_t>(r) * layer.inWidth;
            for (uint32_t o = 0; o < layer.outWidth; ++o) {
                const float* wo  = layer.weights.data() + static_cast<std::size_t>(o) * layer.inWidth;
                float        acc = 0.0F;
                for (uint32_t i = 0; i < layer.inWidth; ++i) {
                    acc += round(wo[i]) * xr[i];
                }
                z[o] = acc + layer.bias[o];
            }
            if (layer.layerNorm()) {
                double mean = 0.0;
                for (const float v : z) {
                    mean += static_cast<double>(v);
                }
                mean /= static_cast<double>(layer.outWidth);
                double var = 0.0;
                for (const float v : z) {
                    var += (static_cast<double>(v) - mean) * (static_cast<double>(v) - mean);
                }
                var /= static_cast<double>(layer.outWidth);
                const double rstd = 1.0 / std::sqrt(var + static_cast<double>(MLP_LAYER_NORM_EPS));
                for (uint32_t o = 0; o < layer.outWidth; ++o) {
                    z[o] = static_cast<float>((static_cast<double>(z[o]) - mean) * rstd) * layer.gamma[o] + layer.beta[o];
                }
            }
            for (uint32_t o = 0; o < layer.outWidth; ++o) {
                y[static_cast<std::size_t>(r) * layer.outWidth + o] = round(activate(layer.activation, z[o]));
            }
        }
        x = std::move(y);
    }
    return x;
}

}  // namespace cumac_ml::airan
