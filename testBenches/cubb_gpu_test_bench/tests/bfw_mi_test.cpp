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

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>

#include "bfw_mi.hpp"

namespace {

void close(double actual, double expected) {
    bfw_mi::require(std::abs(actual - expected) < 1e-9, "Unexpected MI value");
}

template <class Function> void rejects(Function function) {
    bool rejected = false;
    try {
        function();
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    bfw_mi::require(rejected, "Invalid MI input was accepted");
}

std::vector<uint8_t> pack(std::span<const int> components, bool beam_ids, uint8_t exponent) {
    std::vector<uint8_t> result(1 + (beam_ids ? 2 : 0) + components.size() * 9 / 8);
    result[0] = exponent;
    const size_t header = beam_ids ? 3 : 1;
    for (size_t index = 0; index < components.size(); ++index) {
        for (size_t bit = 0; bit < 9; ++bit) {
            result[header + (index * 9 + bit) / 8] |= static_cast<uint8_t>(
                    ((static_cast<unsigned>(components[index]) & 511U) >> (8 - bit) & 1U)
                    << (7 - (index * 9 + bit) % 8));
        }
    }
    return result;
}

void test_codec() {
    const std::array<int, 8> components{255, -256, -1, 1, -256, 255, 0, 0};
    for (bool beams : {false, true}) {
        const auto block = pack(components, beams, 3);
        const auto values = bfw_mi::decompress(block, 4, 8);
        for (size_t i = 0; i < 4; ++i) {
            bfw_mi::require(
                    values[i] == bfw_mi::Complex(components[2 * i], components[2 * i + 1]),
                    "BFP9 decode differs");
        }
    }
    rejects([&] {
        (void)bfw_mi::decompress(pack(components, false, 32), 4, 1);
    });
    rejects([&] {
        (void)bfw_mi::decompress(pack(components, false, 0), 4, 0);
    });
}

void test_joint_ranks_and_power() {
    for (size_t rank = 1; rank <= 4; ++rank) {
        std::vector<bfw_mi::Complex> channel(4 * rank), weights(4 * rank);
        std::vector<uint16_t> users(rank, 7);
        for (size_t layer = 0; layer < rank; ++layer) {
            channel[layer * 4 + layer] = 2;
            weights[layer * 4 + layer] = 1;
        }
        const double value = bfw_mi::sum_mi(channel, weights, 4, users);
        close(value,
              static_cast<double>(rank) * std::log2(1 + 4 / (static_cast<double>(rank) + 1e-10)));
        for (auto &weight : weights) {
            weight *= 100;
        }
        close(value, bfw_mi::sum_mi(channel, weights, 4, users));
    }
}

void test_complex_transpose_and_interference() {
    using bfw_mi::Complex;
    const std::vector<Complex> h{{1, 2}, 2, {0, 3}, {1, -1}}, v{1, {0, 0.5}, {0, 1}, 1};
    const std::vector<uint16_t> users{9, 2};
    const auto g = bfw_mi::effective_channel(h, v, 2, 2);
    double expected = 0;
    for (size_t u = 0; u < 2; ++u) {
        expected += std::log2(1 + std::norm(g[u * 2 + u]) / (1 + std::norm(g[u * 2 + 1 - u])));
    }
    close(bfw_mi::sum_mi(h, v, 2, users), expected);
    close(g[0].real(), 1 / std::sqrt(3.25 + 1e-10));
    close(g[0].imag(), 3 / std::sqrt(3.25 + 1e-10));
}

/**
 * Verify correlated rank-two joint decoding against an independent MI oracle.
 */
void test_correlated_joint_decoding() {
    using bfw_mi::Complex;
    const std::vector<Complex> channel{2, 1, 0, 0, Complex{0, 1}, 3, 0, 0};
    const std::vector<Complex> weights{1, 0, 0, 0, 0, 1, 0, 0};
    const std::array<std::uint16_t, 2> users{7, 7};
    // A = [[2, 1], [i, 3]] / sqrt(q), q = 2 + 1e-10.
    // det(I + A A^H) = 1 + 15/q + 37/q^2.
    constexpr double expected_mi{4.149747119399020};
    close(bfw_mi::sum_mi(channel, weights, 4, users), expected_mi);
}

/**
 * Verify correlated rank-two decoding with another UE's interfering stream.
 */
void test_correlated_joint_decoding_with_interference() {
    using bfw_mi::Complex;
    const std::vector<Complex> channel{
            2, 1, Complex{1, 1}, 0, Complex{0, 1}, 3, 2, 0, Complex{1, -1}, Complex{0, 1}, 2, 0};
    const std::vector<Complex> weights{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    const std::array<std::uint16_t, 3> users{7, 7, 9};
    // A = [[2, 1, 1+i], [i, 3, 2], [1-i, i, 2]] / sqrt(q), q = 3 + 1e-10.
    // UE 7: det(total)/det(noise+interference) = (1 + 21/q + 73/q^2)/(1 + 6/q).
    // UE 9: the determinant ratio is (q + 7)/(q + 3).
    constexpr double expected_mi{3.161987181970798};
    close(bfw_mi::sum_mi(channel, weights, 4, users), expected_mi);
}

void test_noncontiguous_users_and_invalid_data() {
    const std::vector<uint16_t> users{3, 5, 3, 5};
    std::vector<bfw_mi::Complex> h(16), v(16);
    for (size_t layer = 0; layer < 4; ++layer) {
        h[layer * 4 + layer] = 2;
        v[layer * 4 + layer] = 1;
    }
    close(bfw_mi::sum_mi(h, v, 4, users), 4 * std::log2(1 + 4 / (4 + 1e-10)));
    std::fill(v.begin(), v.end(), 0);
    rejects([&] {
        (void)bfw_mi::sum_mi(h, v, 4, users);
    });
    std::fill(v.begin(), v.end(), 1);
    h[0] = std::numeric_limits<double>::quiet_NaN();
    rejects([&] {
        (void)bfw_mi::sum_mi(h, v, 4, users);
    });
}

/** Check real group gathering with nonzero origins, PRG centering and edge clamping. */
void test_group_mapping_and_candidate_failures() {
    using bfw_mi::Complex;
    constexpr size_t antennas = 4, prgs = 3, layers = 2;
    std::vector<Complex> first(4 * antennas * 2), second(3 * antennas);
    // Axis zero is PRG. Only UE 0's layer 1 / antenna 0 and UE 1's
    // layer 0 / antenna 1 carry signal; the group reverses the two buffers.
    first[1 + 4 * (antennas * 1)] = 2;
    first[2 + 4 * (antennas * 1)] = 4;
    first[3 + 4 * (antennas * 1)] = 6;
    second[1 + 3 * 1] = 3;
    second[2 + 3 * 1] = 5;
    const std::array<bfw_mi::ChannelView, 2> channels{
            {{{first, {4, antennas, 2}}, 9, 2, 10, 3}, {{second, {3, antennas, 1}}, 10, 2, 11, 2}}};
    const std::array<bfw_mi::LayerMapping, layers> mappings{{{1, 0}, {0, 1}}};
    bfw_mi::GroupView group{antennas, prgs, 16, 4, mappings, false};
    std::vector<Complex> reference(antennas * layers * prgs);
    std::vector<uint8_t> packed;
    for (size_t layer = 0; layer < layers; ++layer) {
        std::array<int, 2 * antennas> components{};
        const size_t antenna = layer == 0 ? 1 : 0;
        components[2 * antenna] = 1;
        const auto block = pack(components, false, 0);
        for (size_t prg = 0; prg < prgs; ++prg) {
            packed.insert(packed.end(), block.begin(), block.end());
            reference[antenna + antennas * (layer + layers * prg)] = 1;
        }
    }
    const bfw_mi::TensorView reference_view(reference, {antennas, layers, prgs});
    const auto means = bfw_mi::group_means(channels, group, reference_view, packed, 1);
    // Physical PRGs 9,11,13 clamp independently to [10,12] and [11,12].
    // The effective channels are diagonal: (3,2), (3,4), (5,6), divided by sqrt(q).
    constexpr double q = 2 + 1e-10;
    const double expected =
            (std::log2(1 + 9 / q) + std::log2(1 + 4 / q) + std::log2(1 + 9 / q) +
             std::log2(1 + 16 / q) + std::log2(1 + 25 / q) + std::log2(1 + 36 / q)) /
            3;
    close(means.reference, expected);
    close(means.candidate, expected);

    // Swap whole layer blocks: finite, nonzero coefficients now beamform to
    // the other UE, so this is a numerical failure rather than invalid input.
    auto corrupted = packed;
    std::rotate(
            corrupted.begin(),
            corrupted.begin() + static_cast<std::ptrdiff_t>(packed.size() / 2),
            corrupted.end());
    const auto failed = bfw_mi::group_means(channels, group, reference_view, corrupted, 1);
    close(failed.candidate, 0);
    close(bfw_mi::loss_percent(failed.reference, failed.candidate), 100);
    rejects([&] {
        (void)bfw_mi::group_means(
                channels,
                group,
                reference_view,
                std::span<const uint8_t>(packed).first(packed.size() - 1),
                1);
    });
    corrupted = packed;
    corrupted[0] = 32;
    rejects([&] {
        (void)bfw_mi::group_means(channels, group, reference_view, corrupted, 1);
    });
    group.start_prb = 17;
    rejects([&] {
        (void)bfw_mi::group_means(channels, group, reference_view, packed, 1);
    });
    group.start_prb = 16;
    auto invalid_channels = channels;
    invalid_channels[0].start_prg = 100;
    rejects([&] {
        (void)bfw_mi::group_means(invalid_channels, group, reference_view, packed, 1);
    });
    invalid_channels = channels;
    invalid_channels[1].valid_prgs = 0;
    rejects([&] {
        (void)bfw_mi::group_means(invalid_channels, group, reference_view, packed, 1);
    });
}

/** Verify cell-local learned/SU selection and reject absent reference coverage. */
void test_group_reference_selection_and_coverage() {
    const std::array<bfw_mi::LayerMapping, 2> mu{{{9, 0}, {2, 1}}}, su{{{2, 0}, {2, 1}}};
    const bfw_mi::GroupView mu_group{4, 1, 0, 2, mu, false}, su_group{4, 1, 0, 2, su, false};
    // Channel-buffer IDs are global, whereas reference suffixes restart per cell.
    for (size_t local_group : {size_t{0}, size_t{1}}) {
        const auto learned = bfw_mi::select_reference(mu_group, local_group, true);
        bfw_mi::require(
                learned.learned && learned.dataset == "bfwMlUeGrp" + std::to_string(local_group),
                "Wrong learned cell-local reference");
        for (const auto &selection :
             {bfw_mi::select_reference(mu_group, local_group, false),
              bfw_mi::select_reference(su_group, local_group, true)}) {
            bfw_mi::require(
                    !selection.learned &&
                            selection.dataset == "bfwBuf" + std::to_string(local_group),
                    "Wrong classical cell-local reference");
        }
    }
    rejects([&] {
        (void)bfw_mi::TensorView({}, {4, 2, 1});
    });
    std::vector<bfw_mi::Complex> reference(4 * 2 * 2);
    rejects([&] {
        (void)bfw_mi::group_means({}, mu_group, {reference, {4, 2, 2}}, {}, 1);
    });
    reference.resize(4 * 2);
    std::vector<uint8_t> packed(20);
    rejects([&] {
        (void)bfw_mi::group_means({}, mu_group, {reference, {4, 2, 1}}, packed, 1);
    });
}

} // namespace

int main() {
    try {
        test_codec();
        test_joint_ranks_and_power();
        test_complex_transpose_and_interference();
        test_correlated_joint_decoding();
        test_correlated_joint_decoding_with_interference();
        test_noncontiguous_users_and_invalid_data();
        test_group_mapping_and_candidate_failures();
        test_group_reference_selection_and_coverage();
        close(bfw_mi::loss_percent(100, 99), 1);
        bfw_mi::require(bfw_mi::loss_percent(100, 98.99) > 1, "MI loss above boundary must fail");
        bfw_mi::require(bfw_mi::loss_percent(100, 101) < 0, "MI gains must pass");
        rejects([] {
            (void)bfw_mi::loss_percent(0, 1);
        });
        std::cout << "Native BFW MI math and BFP9 contracts passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
