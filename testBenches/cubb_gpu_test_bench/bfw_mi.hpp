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

#ifndef CUBB_BFW_MI_HPP_INCLUDED_
#define CUBB_BFW_MI_HPP_INCLUDED_

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace bfw_mi {

using Complex = std::complex<double>;
inline constexpr double max_loss_percent = 1.0;

/**
 * Enforce a numerical input or result condition.
 *
 * @param[in] valid Condition that must hold.
 * @param[in] message Error text used when the condition fails.
 * @throws std::runtime_error If valid is false.
 */
inline void require(bool valid, const char *message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

/**
 * Check both components of a complex value for finiteness.
 *
 * @param[in] value Complex value to inspect.
 * @return True if both components are finite, false otherwise.
 */
[[nodiscard]] inline bool finite(Complex value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

/**
 * Calculate signed mean-MI loss relative to the reference.
 *
 * @param[in] reference Positive, finite reference mean MI.
 * @param[in] candidate Nonnegative, finite candidate mean MI.
 * @return 100 * (reference - candidate) / reference; MI gains give negative loss.
 * @throws std::runtime_error If either mean violates its input constraints.
 */
[[nodiscard]] inline double loss_percent(double reference, double candidate) {
    require(std::isfinite(reference) && reference > 0 && std::isfinite(candidate) && candidate >= 0,
            "Invalid mean MI");
    return 100.0 * (reference - candidate) / reference;
}

/**
 * Decode one BFP9 antenna block.
 *
 * @param[in] block Exponent byte, optional two-byte beam ID, then big-endian
 *                 signed nine-bit IQ components. The exponent must be at most 31.
 * @param[in] antennas Number of complex coefficients; a positive multiple of four.
 * @param[in] beta Positive, finite compression scale.
 * @return Antenna-ordered complex coefficients scaled by 2^exponent / beta.
 * @throws std::runtime_error If dimensions, block length, exponent or beta are invalid.
 */
[[nodiscard]] inline std::vector<Complex>
decompress(std::span<const uint8_t> block, size_t antennas, double beta) {
    require(antennas > 0 && antennas % 4 == 0 && std::isfinite(beta) && beta > 0,
            "Invalid BFP9 dimensions or beta");
    const size_t payload = antennas * 18 / 8;
    require(block.size() == payload + 1 || block.size() == payload + 3, "Invalid BFP9 block size");
    require(block[0] <= 31, "Invalid BFP9 exponent");
    const size_t header = block.size() - payload;
    const double scale = std::ldexp(1.0, block[0]) / beta;
    std::vector<double> components(2 * antennas);
    for (size_t index = 0; index < components.size(); ++index) {
        unsigned value = 0;
        for (size_t bit = 0; bit < 9; ++bit) {
            const size_t position = index * 9 + bit;
            value = (value << 1) | ((block[header + position / 8] >> (7 - position % 8)) & 1U);
        }
        components[index] =
                (value >= 256 ? static_cast<int>(value) - 512 : static_cast<int>(value)) * scale;
    }
    std::vector<Complex> result(antennas);
    for (size_t antenna = 0; antenna < antennas; ++antenna) {
        result[antenna] = {components[2 * antenna], components[2 * antenna + 1]};
    }
    return result;
}

/**
 * Calculate the base-two log determinant of a positive-definite UE covariance.
 *
 * @param[in] matrix Row-major Hermitian covariance, copied for Cholesky factorization.
 * @param[in] rank Number of UE layers.
 * @return Base-two logarithm of the covariance determinant.
 * @pre rank is one through four and matrix has rank * rank elements.
 * @throws std::runtime_error If a Cholesky pivot is nonpositive or non-finite.
 */
[[nodiscard]] inline double logdet(std::vector<Complex> matrix, size_t rank) {
    double result = 0;
    for (size_t column = 0; column < rank; ++column) {
        double pivot = matrix[column * rank + column].real();
        for (size_t previous = 0; previous < column; ++previous) {
            pivot -= std::norm(matrix[column * rank + previous]);
        }
        require(std::isfinite(pivot) && pivot > 0, "MI covariance is not positive definite");
        const double root = std::sqrt(pivot);
        result += 2 * std::log2(root);
        matrix[column * rank + column] = root;
        for (size_t row = column + 1; row < rank; ++row) {
            Complex value = matrix[row * rank + column];
            for (size_t previous = 0; previous < column; ++previous) {
                value -=
                        matrix[row * rank + previous] * std::conj(matrix[column * rank + previous]);
            }
            matrix[row * rank + column] = value / root;
        }
    }
    return result;
}

/**
 * Build a selected UE's covariance with unit noise variance.
 *
 * @param[in] effective Row-major effective channel with users.size() rows and columns.
 * @param[in] users UE identifier for each layer; equal identifiers share a decoder.
 * @param[in] selected Layer indices belonging to the selected UE, in output order.
 * @param[in] include_signal True for signal plus interference and noise; false to
 *                           exclude the selected UE's streams.
 * @return Row-major selected.size() by selected.size() covariance.
 * @pre effective has users.size() squared elements. selected is nonempty and
 *      contains valid layer indices belonging to one UE.
 */
[[nodiscard]] inline std::vector<Complex> covariance(
        std::span<const Complex> effective,
        std::span<const uint16_t> users,
        std::span<const size_t> selected,
        bool include_signal) {
    const size_t rank = selected.size();
    std::vector<Complex> result(rank * rank);
    for (size_t row = 0; row < rank; ++row) {
        for (size_t column = 0; column < rank; ++column) {
            Complex value = row == column ? 1.0 : 0.0; // Fixed unit noise variance.
            for (size_t stream = 0; stream < users.size(); ++stream) {
                if (include_signal || users[stream] != users[selected[0]]) {
                    value += effective[selected[row] * users.size() + stream] *
                             std::conj(effective[selected[column] * users.size() + stream]);
                }
            }
            result[row * rank + column] = value;
        }
    }
    return result;
}

/**
 * Calculate H.T V after normalizing total precoder power.
 *
 * @param[in] channel Layer-major channel coefficients; antenna index varies fastest.
 * @param[in] weights Precoder coefficients with the same layout as channel.
 * @param[in] antennas Positive number of antennas per layer.
 * @param[in] layers Positive number of layers.
 * @return Row-major layers by layers effective channel. V is divided by
 *         sqrt(sum(abs(V)^2) + 1e-10); H is transposed without conjugation.
 * @throws std::runtime_error If dimensions differ, an input is non-finite, or
 *                           total precoder power is nonpositive or non-finite.
 */
[[nodiscard]] inline std::vector<Complex> effective_channel(
        std::span<const Complex> channel,
        std::span<const Complex> weights,
        size_t antennas,
        size_t layers) {
    require(antennas > 0 && layers > 0 && channel.size() == antennas * layers &&
                    weights.size() == channel.size(),
            "Invalid MI channel/weight dimensions");
    double power = 0;
    for (size_t index = 0; index < weights.size(); ++index) {
        require(finite(channel[index]) && finite(weights[index]), "MI inputs must be finite");
        power += std::norm(weights[index]);
    }
    require(std::isfinite(power) && power > 0, "MI precoder power must be positive and finite");
    const double normalization = std::sqrt(power + 1e-10);
    std::vector<Complex> result(layers * layers);
    for (size_t row = 0; row < layers; ++row) {
        for (size_t column = 0; column < layers; ++column) {
            for (size_t antenna = 0; antenna < antennas; ++antenna) {
                result[row * layers + column] +=
                        channel[row * antennas + antenna] *
                        (weights[column * antennas + antenna] / normalization);
            }
        }
    }
    return result;
}

/**
 * Calculate sum MI for one PRG with joint decoding of each UE's layers.
 *
 * @param[in] channel Layer-major channel coefficients; antenna index varies fastest.
 * @param[in] weights Precoder coefficients with the same layout as channel.
 * @param[in] antennas Positive number of antennas per layer.
 * @param[in] users UE identifier for each layer; each UE may have one through four layers.
 * @return Sum MI in bits per channel use, using normalized total precoder power,
 *         unit noise variance and other UEs' streams as interference.
 * @throws std::runtime_error If dimensions, finiteness, power, UE rank, covariance
 *                           pivots or calculated rates violate their constraints.
 */
[[nodiscard]] inline double
sum_mi(std::span<const Complex> channel,
       std::span<const Complex> weights,
       size_t antennas,
       std::span<const uint16_t> users) {
    const auto effective = effective_channel(channel, weights, antennas, users.size());
    std::vector<uint16_t> seen;
    double result = 0;
    for (const auto user : users) {
        if (std::find(seen.begin(), seen.end(), user) != seen.end()) {
            continue;
        }
        seen.push_back(user);
        std::vector<size_t> selected;
        for (size_t layer = 0; layer < users.size(); ++layer) {
            if (users[layer] == user) {
                selected.push_back(layer);
            }
        }
        require(selected.size() <= 4, "MI supports UE ranks 1 through 4");
        const double rate = logdet(covariance(effective, users, selected, true), selected.size()) -
                            logdet(covariance(effective, users, selected, false), selected.size());
        require(std::isfinite(rate) && rate >= -1e-12, "Invalid per-UE MI");
        result += std::max(0.0, rate);
    }
    return result;
}

/** Read-only host tensor; axis zero is contiguous, as in native BFW tensors. */
class TensorView final {
public:
    TensorView(std::span<const Complex> values, std::array<size_t, 3> dimensions)
            : m_values(values), m_dimensions(dimensions) {
        const auto [first, second, third] = dimensions;
        require(first > 0 && second > 0 && third > 0 && values.size() % first == 0 &&
                        (values.size() / first) % second == 0 &&
                        values.size() / first / second == third,
                "Invalid MI host tensor dimensions");
    }

    [[nodiscard]] size_t extent(size_t axis) const {
        return m_dimensions.at(axis);
    }

    [[nodiscard]] Complex operator()(size_t first, size_t second, size_t third) const {
        require(first < extent(0) && second < extent(1) && third < extent(2),
                "MI tensor index is outside its dimensions");
        return m_values[first + extent(0) * (second + extent(1) * third)];
    }

private:
    std::span<const Complex> m_values;
    std::array<size_t, 3> m_dimensions;
};

/** Native channel coordinates and the absolute range containing valid estimates. */
struct ChannelView {
    TensorView tensor;
    int start_prg;
    int prg_size;
    int first_valid_prg;
    int valid_prgs;
};

/** Channel-buffer identity also identifies which UE owns a beamforming layer. */
struct LayerMapping {
    std::uint16_t channel;
    std::uint16_t layer;
};

/** Host-only description of one native group's allocation and ordered layers. */
struct GroupView {
    size_t antennas;
    size_t prgs;
    int start_prb;
    int prg_size;
    std::span<const LayerMapping> layers;
    bool beam_ids;
};

struct GroupMeans {
    double reference;
    double candidate;
};

struct ReferenceSelection {
    std::string dataset;
    bool learned;
};

/** Select a cell-local reference name using the route actually chosen by cuPHY. */
[[nodiscard]] inline ReferenceSelection
select_reference(const GroupView &group, size_t local_group, bool ml_selected) {
    require(!group.layers.empty(), "MI group has no layers");
    const bool multi_user =
            std::any_of(group.layers.begin(), group.layers.end(), [&](const auto &layer) {
                return layer.channel != group.layers.front().channel;
            });
    const bool learned = ml_selected && multi_user;
    return {std::string(learned ? "bfwMlUeGrp" : "bfwBuf") + std::to_string(local_group), learned};
}

/**
 * Evaluate a complete group using host views only; no CUDA or file I/O occurs.
 *
 * @param[in] channels Channel views in native channel-buffer order, with tensor
 *                     axes PRG, antenna, UE layer and absolute PRG metadata.
 * @param[in] group Allocation and ordered channel/layer mappings for this group.
 * @param[in] reference Uncompressed weights with axes antenna, layer, PRG.
 * @param[in] packed BFP9 output in layer/PRG order, including each block's header.
 * @param[in] beta Positive, finite native compression scale.
 * @return Reference and received MI averaged across all allocated PRGs.
 * @throws std::runtime_error On missing coverage, invalid metadata or invalid MI.
 */
[[nodiscard]] inline GroupMeans group_means(
        std::span<const ChannelView> channels,
        const GroupView &group,
        const TensorView &reference,
        std::span<const uint8_t> packed,
        double beta) {
    const size_t layers = group.layers.size();
    require(group.antennas > 0 && group.antennas % 4 == 0 && group.prgs > 0 && layers > 0 &&
                    group.start_prb >= 0 && group.prg_size > 0,
            "Invalid MI group allocation");
    require(reference.extent(0) == group.antennas && reference.extent(1) == layers &&
                    reference.extent(2) == group.prgs,
            "MI reference must cover every PRG, layer and antenna");
    const size_t block = 1 + group.antennas * 18 / 8 + (group.beam_ids ? 2 : 0);
    require(packed.size() == block * layers * group.prgs, "Incomplete MI BFP9 output");
    std::vector<uint16_t> users;
    for (const auto &mapping : group.layers) {
        require(mapping.channel < channels.size(), "MI channel-buffer index is invalid");
        users.push_back(mapping.channel);
    }
    std::vector<Complex> channel(group.antennas * layers), expected(channel.size()),
            actual(channel.size());
    double reference_sum = 0, candidate_sum = 0;
    for (size_t prg = 0; prg < group.prgs; ++prg) {
        for (size_t layer = 0; layer < layers; ++layer) {
            const auto mapping = group.layers[layer];
            const auto &source = channels[mapping.channel];
            require(source.prg_size > 0 && group.prg_size >= source.prg_size &&
                            group.prg_size % source.prg_size == 0 &&
                            group.start_prb % source.prg_size == 0 && source.valid_prgs > 0,
                    "Unsupported MI PRG mapping");
            const auto stride = group.prg_size / source.prg_size;
            const auto absolute = std::clamp<std::int64_t>(
                    group.start_prb / source.prg_size + stride * static_cast<std::int64_t>(prg) +
                            stride / 2,
                    source.first_valid_prg,
                    static_cast<std::int64_t>(source.first_valid_prg) + source.valid_prgs - 1);
            const auto local = absolute - source.start_prg;
            require(local >= 0 && static_cast<size_t>(local) < source.tensor.extent(0) &&
                            group.antennas <= source.tensor.extent(1) &&
                            mapping.layer < source.tensor.extent(2),
                    "MI channel does not cover group allocation");
            const auto decoded = decompress(
                    packed.subspan(block * (layer * group.prgs + prg), block),
                    group.antennas,
                    beta);
            for (size_t antenna = 0; antenna < group.antennas; ++antenna) {
                const size_t index = layer * group.antennas + antenna;
                channel[index] = source.tensor(static_cast<size_t>(local), antenna, mapping.layer);
                expected[index] = reference(antenna, layer, prg);
                actual[index] = decoded[antenna];
            }
        }
        reference_sum += sum_mi(channel, expected, group.antennas, users);
        candidate_sum += sum_mi(channel, actual, group.antennas, users);
    }
    return {reference_sum / static_cast<double>(group.prgs),
            candidate_sum / static_cast<double>(group.prgs)};
}

/**
 * Record that this process requires native MLBF MI reference checks.
 *
 * @note Thread-safe; verdict state accumulates across workers, patterns and iterations.
 */
void request_checks() noexcept;

/**
 * Query whether native MLBF MI reference checks were requested.
 *
 * @return True after request_checks() has been called, false otherwise.
 * @note Thread-safe; does not imply that any execution has been validated.
 */
[[nodiscard]] bool checks_requested() noexcept;

/**
 * Query the accumulated numerical MI verdict.
 *
 * @return True if any scored group exceeded the permitted MI loss, false otherwise.
 * @note Thread-safe; execution errors are propagated separately by the benchmark.
 */
[[nodiscard]] bool checks_failed() noexcept;

/**
 * Query whether any measured DLBFW invocation was handled by the checker.
 *
 * @return True for a scored invocation or an explicit whole-invocation rZF fallback.
 * @note Thread-safe; fallback counts as handled but does not imply MI was scored.
 */
[[nodiscard]] bool checks_executed() noexcept;

/**
 * Query whether any measured UE group completed numerical MI evaluation.
 *
 * @return True after at least one group was scored, regardless of its pass/fail verdict.
 * @note Thread-safe; whole-invocation rZF fallback alone leaves this false.
 */
[[nodiscard]] bool checks_scored() noexcept;

} // namespace bfw_mi

#endif
