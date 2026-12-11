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

#ifndef CUMAC_AIRAN_INFERENCE_MLP_H_
#define CUMAC_AIRAN_INFERENCE_MLP_H_

// The multilayer perceptron (MLP) file of cumacAiranInference: one model that both engines run, the direct CUDA engine and
// TensorRT (which builds a network from it). Layer l computes y = act(W_l x + b_l), or with MLP_LAYER_NORM
// y = act(LN(W_l x + b_l)), where LN(z) = (z - mean(z)) / sqrt(var(z) + MLP_LAYER_NORM_EPS) * gamma_l + beta_l over the
// outWidth values of a row (biased variance), as torch.nn.LayerNorm.
//
// File layout (little-endian):
//   char[8]  magic "AIRANMLP"
//   uint32   version (1)
//   uint32   number of layers L (1..MLP_MAX_LAYERS)
//   L x { uint32 inWidth, uint32 outWidth, uint32 activation (Activation), uint32 flags (MLP_LAYER_NORM or 0) }
//   L x { float32 weights[outWidth][inWidth], float32 bias[outWidth],
//         with MLP_LAYER_NORM also float32 gamma[outWidth], float32 beta[outWidth] }
// inWidth of layer l + 1 equals outWidth of layer l; nothing follows the last layer's values.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "airanTypes.h"

namespace cumac_ml::airan {

inline constexpr uint32_t MLP_VERSION        = 1;
inline constexpr uint32_t MLP_MAX_LAYERS     = 16;
inline constexpr uint32_t MLP_MAX_WIDTH      = 4096;
inline constexpr uint32_t MLP_LAYER_NORM     = 1U;     ///< MlpLayer::flags: LayerNorm before the activation
inline constexpr float    MLP_LAYER_NORM_EPS = 1e-5F;  ///< torch.nn.LayerNorm's default

enum class Activation : uint32_t { None = 0, Relu = 1, Silu = 2 };

[[nodiscard]] const char* activationName(Activation activation) noexcept;

struct MlpLayer {
    uint32_t           inWidth    = 0;
    uint32_t           outWidth   = 0;
    Activation         activation = Activation::None;
    uint32_t           flags      = 0;  ///< MLP_LAYER_NORM or 0
    std::vector<float> weights;  ///< [outWidth][inWidth]
    std::vector<float> bias;     ///< [outWidth]
    std::vector<float> gamma;    ///< [outWidth] with MLP_LAYER_NORM, else empty
    std::vector<float> beta;     ///< [outWidth] with MLP_LAYER_NORM, else empty

    [[nodiscard]] bool layerNorm() const noexcept { return (flags & MLP_LAYER_NORM) != 0; }
};

struct MlpModel {
    std::vector<MlpLayer> layers;

    [[nodiscard]] uint32_t inputWidth() const noexcept { return layers.empty() ? 0U : layers.front().inWidth; }
    [[nodiscard]] uint32_t outputWidth() const noexcept { return layers.empty() ? 0U : layers.back().outWidth; }
};

/** Whether a buffer starts like an MLP file (magic and version). */
[[nodiscard]] bool isMlpFile(const uint8_t* data, std::size_t bytes) noexcept;

/**
 * Parses and validates an MLP file. Every layer description is checked before any parameter is read.
 *
 * @param[in]  data  the file's bytes
 * @param[in]  bytes their count
 * @param[out] model the model; reset to an empty model first, so it stays empty on failure
 * @return OK; INVALID_INPUT for a null `model` or a buffer that is not a complete, consistent MLP file (layer count,
 *         widths, chaining, activations, flags, size, non-finite values)
 */
[[nodiscard]] Status parseMlp(const uint8_t* data, std::size_t bytes, MlpModel* model);

/** The file bytes of a model (validated by the caller). */
[[nodiscard]] std::vector<uint8_t> serializeMlp(const MlpModel& model);

/**
 * Writes the file of a model.
 *
 * @param[in] path  the file, replaced
 * @param[in] model the model
 * @return OK; INVALID_INPUT for an inconsistent model or a non-finite parameter (nothing is written); IO_ERROR when the
 *         file cannot be written completely
 */
[[nodiscard]] Status writeMlpFile(const std::string& path, const MlpModel& model);

/**
 * A deterministic MLP with uniform (Glorot) random weights: layer widths inputWidth -> widths[0] -> ... -> widths.back();
 * every layer but the last uses `hidden`, the last none. Bit l of `layerNormMask` gives layer l a LayerNorm with random
 * gamma (around 1) and beta (around 0).
 *
 * @param[in] inputWidth    1 to MLP_MAX_WIDTH
 * @param[in] widths        1 to MLP_MAX_LAYERS output widths, each 1 to MLP_MAX_WIDTH; other values give a model that
 *                          parseMlp() and writeMlpFile() reject
 * @param[in] hidden        the activation of every layer but the last
 * @param[in] seed          seed of the weights
 * @param[in] layerNormMask bit l: layer l has a LayerNorm
 */
[[nodiscard]] MlpModel makeSyntheticMlp(uint32_t inputWidth, const std::vector<uint32_t>& widths, Activation hidden,
                                        uint64_t seed, uint32_t layerNormMask = 0);

/**
 * Reference forward pass on the CPU in FP32.
 *
 * @param[in] model       a valid model (as parseMlp() returns or writeMlpFile() accepts); not checked
 * @param[in] input       rows * model.inputWidth() values: [rows, inputWidth]
 * @param[in] rows        rows of the input
 * @param[in] roundToHalf round the input, the weights and every layer's output to FP16 first, as the FP16 engines store
 *                        them (the arithmetic, the bias and the LayerNorm stay FP32)
 * @return [rows, outputWidth]
 */
[[nodiscard]] std::vector<float> mlpForward(const MlpModel& model, const float* input, uint32_t rows, bool roundToHalf);

}  // namespace cumac_ml::airan

#endif  // CUMAC_AIRAN_INFERENCE_MLP_H_
