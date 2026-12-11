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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "mlbf_mi.hpp"

namespace ru::mlbf {
namespace {

bool finite(const Complex value) noexcept {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

tl::expected<double, Error>
logdet(std::array<Complex, MAX_RANK * MAX_RANK> matrix, const std::size_t rank) noexcept {
    double result = 0;
    for (std::size_t row = 0; row < rank; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            auto value = matrix[row * rank + col];
            for (std::size_t inner = 0; inner < col; ++inner) {
                value -= matrix[row * rank + inner] * std::conj(matrix[col * rank + inner]);
            }
            if (row == col) {
                if (!finite(value) || value.real() <= 0) {
                    return tl::unexpected(Error::invalid_covariance);
                }
                matrix[row * rank + col] = std::sqrt(value.real());
                result += std::log2(value.real());
            } else {
                matrix[row * rank + col] = value / matrix[col * rank + col].real();
            }
        }
    }
    return result;
}

} // namespace

std::string_view error_name(const Error error) noexcept {
    switch (error) {
    case Error::invalid_dimensions:
        return "invalid_dimensions";
    case Error::nonfinite_weights:
        return "nonfinite_weights";
    case Error::nonfinite_power:
        return "nonfinite_power";
    case Error::invalid_covariance:
        return "invalid_covariance";
    case Error::nonfinite_mi:
        return "nonfinite_mi";
    case Error::invalid_comparison:
        return "invalid_comparison";
    case Error::invalid_bfp9:
        return "invalid_bfp9";
    case Error::invalid_location:
        return "invalid_location";
    case Error::stale_slot:
        return "stale_slot";
    case Error::conflicting_duplicate:
        return "conflicting_duplicate";
    case Error::queue_full:
        return "queue_full";
    case Error::scorer_stopped:
        return "scorer_stopped";
    case Error::ingress_contended:
        return "ingress_contended";
    }
    return "unknown";
}

Reference::Reference(ReferenceData data, const std::span<const Complex> weights)
        : data_(std::move(data)) {
    const auto &[antennas, prgs, ranks, beta, channel] = data_;
    layers_ = std::accumulate(ranks.begin(), ranks.end(), std::size_t{});
    if (antennas == 0 || antennas > MAX_ANTENNAS || prgs == 0 || prgs > MAX_PRGS || ranks.empty() ||
        ranks.size() > MAX_LAYERS || layers_ == 0 || layers_ > MAX_LAYERS || !std::isfinite(beta) ||
        beta <= 0 ||
        std::ranges::any_of(ranks, [](const auto rank) { return rank == 0 || rank > MAX_RANK; })) {
        throw std::runtime_error("MLBF MI reference topology or beta is invalid");
    }
    if (channel.size() != prgs * layers_ * antennas || weights.size() != channel.size() ||
        !std::ranges::all_of(channel, finite) || !std::ranges::all_of(weights, finite)) {
        throw std::runtime_error("MLBF MI reference tensor dimensions or values are invalid");
    }
    const auto result = mutual_information(weights);
    if (!result || !std::isfinite(*result) || *result <= 0) {
        throw std::runtime_error("MLBF MI reference must have positive finite MI");
    }
    mi_ = *result;
}

tl::expected<double, Error>
Reference::mutual_information(const std::span<const Complex> weights) const noexcept {
    const auto layers = layers_;
    const auto antennas = data_.antennas;
    if (weights.size() != samples()) {
        return tl::unexpected(Error::invalid_dimensions);
    }

    double sum = 0;
    // Antenna-major real/imaginary lanes vectorize without reassociating the antenna sum.
    alignas(64) std::array<double, MAX_ANTENNAS * MAX_LAYERS> wr{}, wi{};
    alignas(64) std::array<double, MAX_LAYERS * MAX_LAYERS> er{}, ei{};
    for (std::size_t prg = 0; prg < data_.prgs; ++prg) {
        const auto base = prg * layers * antennas;
        double power = 1e-10;
        for (std::size_t i = 0; i < layers * antennas; ++i) {
            if (!finite(weights[base + i])) {
                return tl::unexpected(Error::nonfinite_weights);
            }
            power += std::norm(weights[base + i]);
        }
        if (!std::isfinite(power)) {
            return tl::unexpected(Error::nonfinite_power);
        }
        const double scale = 1.0 / std::sqrt(power);
        for (std::size_t ant = 0; ant < antennas; ++ant) {
            for (std::size_t layer = 0; layer < layers; ++layer) {
                const auto value = weights[base + layer * antennas + ant] * scale;
                wr[ant * layers + layer] = value.real();
                wi[ant * layers + layer] = value.imag();
            }
        }
        std::fill_n(er.begin(), layers * layers, 0.0);
        std::fill_n(ei.begin(), layers * layers, 0.0);
        for (std::size_t row = 0; row < layers; ++row) {
            for (std::size_t ant = 0; ant < antennas; ++ant) {
                const auto h = data_.channel[base + row * antennas + ant];
                for (std::size_t col = 0; col < layers; ++col) {
                    er[row * layers + col] +=
                            h.real() * wr[ant * layers + col] - h.imag() * wi[ant * layers + col];
                    ei[row * layers + col] +=
                            h.real() * wi[ant * layers + col] + h.imag() * wr[ant * layers + col];
                }
            }
        }
        std::size_t offset = 0;
        for (const auto rank : data_.ranks) {
            std::array<Complex, MAX_RANK * MAX_RANK> total{};
            std::array<Complex, MAX_RANK * MAX_RANK> interference{};
            for (std::size_t row = 0; row < rank; ++row) {
                for (std::size_t col = 0; col < rank; ++col) {
                    Complex all = row == col ? 1.0 : 0.0;
                    Complex other = all;
                    for (std::size_t stream = 0; stream < layers; ++stream) {
                        const auto r = (offset + row) * layers + stream;
                        const auto c = (offset + col) * layers + stream;
                        const auto term = Complex(er[r], ei[r]) * Complex(er[c], -ei[c]);
                        all += term;
                        if (stream < offset || stream >= offset + rank) {
                            other += term;
                        }
                    }
                    total[row * rank + col] = all;
                    interference[row * rank + col] = other;
                }
            }
            const auto total_det = logdet(total, rank);
            const auto interference_det = logdet(interference, rank);
            if (!total_det) {
                return tl::unexpected(total_det.error());
            }
            if (!interference_det) {
                return tl::unexpected(interference_det.error());
            }
            sum += *total_det - *interference_det;
            offset += rank;
        }
    }
    const double result = sum / static_cast<double>(data_.prgs);
    if (!std::isfinite(result)) {
        return tl::unexpected(Error::nonfinite_mi);
    }
    return result;
}

tl::expected<double, Error>
loss_percent(const double reference_mi, const double received_mi) noexcept {
    if (!std::isfinite(reference_mi) || reference_mi <= 0 || !std::isfinite(received_mi) ||
        received_mi < 0) {
        return tl::unexpected(Error::invalid_comparison);
    }
    return 100.0 * (reference_mi - received_mi) / reference_mi;
}

bool passes(const double loss) noexcept { return std::isfinite(loss) && loss <= MAX_LOSS_PCT; }

tl::expected<void, Error> decode_bfp9(
        const std::span<const uint8_t> packed,
        const uint8_t exponent,
        const double beta,
        const std::span<Complex> output) noexcept {
    if (packed.size() * 8 != output.size() * 18 || exponent > 15 || !std::isfinite(beta) ||
        beta <= 0) {
        return tl::unexpected(Error::invalid_bfp9);
    }
    const double scale = std::ldexp(1.0, exponent) / beta;
    for (std::size_t ant = 0; ant < output.size(); ++ant) {
        std::array<int, 2> iq{};
        for (std::size_t component = 0; component < 2; ++component) {
            const auto start = (ant * 2 + component) * 9;
            const auto word =
                    (static_cast<unsigned>(packed[start / 8]) << 8) | packed[start / 8 + 1];
            iq[component] = static_cast<int>((word >> (7 - start % 8)) & 0x1ffU);
            if (iq[component] & 0x100) {
                iq[component] -= 0x200;
            }
        }
        output[ant] = Complex(iq[0] * scale, iq[1] * scale);
    }
    return {};
}

Validator::Validator(const RadioCycleSlots radio_cycle_slots, Schedule schedule)
        : schedule_(std::move(schedule)) {
    if (schedule_.empty() || radio_cycle_slots.get() == 0 ||
        radio_cycle_slots.get() % schedule_.size() != 0) {
        throw std::runtime_error("MLBF MI launch period must be nonzero and divide the radio-frame cycle");
    }
    std::size_t groups = 0, bundles = 0, bytes = 0, samples = 0;
    for (const auto &slot : schedule_) {
        groups = std::max(groups, slot.size());
        for (const auto *ref : slot) {
            if (ref == nullptr || ref->antennas() % 4 != 0) {
                throw std::runtime_error("MLBF MI schedule has an invalid reference");
            }
            bundles = std::max(bundles, ref->layers() * ref->prgs());
            bytes = std::max(bytes, ref->layers() * ref->prgs() * (1 + ref->antennas() * 9 / 4));
            samples = std::max(samples, ref->samples());
            max_delivery_bytes_ =
                    std::max(max_delivery_bytes_, ref->prgs() * (3 + ref->antennas() * 9 / 4));
            if (std::ranges::find(cache_, ref, &CachedScore::reference) == cache_.end()) {
                cache_.push_back(
                        {.reference = ref,
                         .packed = std::vector<uint8_t>(
                                 ref->layers() * ref->prgs() * (1 + ref->antennas() * 9 / 4)),
                         .loss = std::nullopt});
            }
        }
    }
    if (groups == 0) {
        throw std::runtime_error("MLBF MI schedule has no groups");
    }
    weights_.resize(samples);
    for (auto &slot : ring_) {
        slot.groups.resize(groups);
        for (auto &group : slot.groups) {
            group.packed.resize(bytes);
            group.seen.resize(bundles);
        }
    }
}

tl::expected<void, Error>
Validator::observe(const SlotEpoch slot, const PatternSlot pattern_slot) noexcept {
    const auto period = schedule_.size();
    if (pattern_slot.get() >= period) {
        reject();
        return tl::unexpected(Error::invalid_location);
    }
    const auto phase = (pattern_slot.get() + period - slot.get() % period) % period + 1;
    std::size_t absent{};
    if (!phase_plus_one_.compare_exchange_strong(absent, phase, std::memory_order_relaxed) &&
        absent != phase) {
        reject();
        return tl::unexpected(Error::invalid_location);
    }
    auto first = first_.load(std::memory_order_relaxed);
    while (slot.get() < first &&
           !first_.compare_exchange_weak(first, slot.get(), std::memory_order_relaxed)) {
    }
    auto last = last_.load(std::memory_order_relaxed);
    while (slot.get() > last &&
           !last_.compare_exchange_weak(last, slot.get(), std::memory_order_relaxed)) {
    }
    return {};
}

tl::expected<double, Error>
Validator::score_group(const Reference &ref, const std::span<const uint8_t> packed) noexcept {
    auto &cached = *std::ranges::find(cache_, &ref, &CachedScore::reference);
    if (cached.loss && std::ranges::equal(cached.packed, packed)) {
        ++totals_.cache_hits;
        return *cached.loss;
    }
    ++totals_.mi_evaluations;
    const auto calculate = [&]() -> tl::expected<double, Error> {
        const auto payload = ref.antennas() * 9 / 4;
        for (std::size_t prg = 0; prg < ref.prgs(); ++prg) {
            for (std::size_t stream = 0; stream < ref.layers(); ++stream) {
                const auto input =
                        packed.subspan((stream * ref.prgs() + prg) * (payload + 1), payload + 1);
                const auto decoded = decode_bfp9(
                        input.subspan(1),
                        input[0],
                        ref.beta(),
                        std::span(weights_).subspan(
                                (prg * ref.layers() + stream) * ref.antennas(), ref.antennas()));
                if (!decoded) {
                    return tl::unexpected(decoded.error());
                }
            }
        }
        const auto received = ref.mutual_information(std::span(weights_).first(ref.samples()));
        if (!received) {
            return tl::unexpected(received.error());
        }
        return loss_percent(ref.mi(), *received);
    };
    cached.loss = calculate();
    std::ranges::copy(packed, cached.packed.begin());
    return *cached.loss;
}

tl::expected<Result, Error>
Validator::consume(const BundleLocation location, const std::span<const uint8_t> bundles) noexcept {
    const auto slot = location.slot.get();
    const auto pattern_slot = location.pattern_slot.get();
    const auto group_index = location.group.get();
    const auto layer = location.layer.get();
    const auto first_prg = location.first_prg.get();
    const auto observed = observe(location.slot, location.pattern_slot);
    if (!observed) {
        return tl::unexpected(observed.error());
    }
    if (group_index >= schedule_[pattern_slot].size()) {
        reject();
        return tl::unexpected(Error::invalid_location);
    }
    const auto &refs = schedule_[pattern_slot];
    const auto &ref = *refs[group_index];
    const auto payload = ref.antennas() * 9 / 4;
    const auto stride = payload + 3;
    const auto count = bundles.size() / stride;
    if (layer >= ref.layers() || bundles.empty() || bundles.size() % stride != 0 ||
        first_prg >= ref.prgs() || count > ref.prgs() - first_prg) {
        reject();
        return tl::unexpected(Error::invalid_location);
    }
    auto &entry = ring_[slot % RING_SIZE];
    if ((entry.used && slot < entry.generation) ||
        (latest_consumed_ > slot && latest_consumed_ - slot >= RING_SIZE)) {
        reject();
        return tl::unexpected(
                Error::stale_slot); // Never revive a retired generation with a late packet.
    }
    latest_consumed_ = std::max(latest_consumed_, slot);
    if (!entry.used || entry.generation != slot) {
        entry.used = true;
        entry.generation = slot;
        entry.reported = false;
        for (auto &group : entry.groups) {
            std::fill(group.seen.begin(), group.seen.end(), 0);
            group.count = 0;
            group.done = group.failed = false;
        }
    }
    auto &state = entry.groups[group_index];
    for (std::size_t i = 0; i < count; ++i) {
        const auto incoming = bundles.subspan(i * stride, stride);
        const auto index = layer * ref.prgs() + first_prg + i;
        auto *stored = state.packed.data() + index * (payload + 1);
        if (state.seen[index]) {
            ++totals_.duplicates;
            if (stored[0] != incoming[0] ||
                !std::equal(incoming.begin() + 3, incoming.end(), stored + 1)) {
                reject();
                state.failed = true;
                return tl::unexpected(Error::conflicting_duplicate);
            }
            continue;
        }
        stored[0] = incoming[0];
        std::copy(incoming.begin() + 3, incoming.end(), stored + 1);
        state.seen[index] = 1;
        ++state.count;
    }
    if (!state.done && state.count == ref.layers() * ref.prgs()) {
        const auto start = std::chrono::steady_clock::now();
        const auto score = score_group(
                ref, std::span(state.packed).first(ref.layers() * ref.prgs() * (payload + 1)));
        if (score) {
            totals_.worst_loss_pct = std::max(totals_.worst_loss_pct, *score);
            state.failed = state.failed || !passes(*score);
        } else {
            reject();
            state.failed = true;
        }
        const auto elapsed =
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now() - start)
                                              .count());
        totals_.scoring_ns += elapsed;
        totals_.max_scoring_ns = std::max(totals_.max_scoring_ns, elapsed);
        state.done = true;
        ++totals_.completed;
        if (state.failed) {
            ++totals_.failed;
        }
        if (!score) {
            return tl::unexpected(score.error());
        }
    }
    if (entry.reported) {
        return Result::pending;
    }
    bool failed = false;
    for (std::size_t i = 0; i < refs.size(); ++i) {
        if (!entry.groups[i].done) {
            return Result::pending;
        }
        failed = failed || entry.groups[i].failed;
    }
    entry.reported = true;
    return failed ? Result::bad_slot : Result::good_slot;
}

Summary Validator::summary() const noexcept {
    auto result = totals_;
    result.errors = errors_.load(std::memory_order_relaxed);
    const auto phase = phase_plus_one_.load(std::memory_order_relaxed);
    if (phase != 0) {
        const auto first = first_.load(std::memory_order_relaxed);
        const auto last = last_.load(std::memory_order_relaxed);
        result.first_slot = first;
        result.last_slot = last;
        const auto start_pattern = (first % schedule_.size() + phase - 1) % schedule_.size();
        for (std::size_t pattern_slot = 0; pattern_slot < schedule_.size(); ++pattern_slot) {
            const auto delta = (pattern_slot + schedule_.size() - start_pattern) % schedule_.size();
            if (delta <= last - first) {
                result.expected += (1 + (last - first - delta) / schedule_.size()) *
                                   schedule_[pattern_slot].size();
            }
        }
    }
    result.missing = result.expected > result.completed ? result.expected - result.completed : 0;
    if (result.completed > result.expected) {
        ++result.errors;
    }
    return result;
}

} // namespace ru::mlbf
