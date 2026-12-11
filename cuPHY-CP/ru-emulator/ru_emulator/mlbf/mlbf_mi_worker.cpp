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
#include <latch>
#include <stdexcept>

#include <pthread.h>

#include "mlbf_mi_worker.hpp"

namespace ru::mlbf {

static_assert(std::atomic<std::size_t>::is_always_lock_free);
static_assert(std::atomic<uint64_t>::is_always_lock_free);

BackgroundValidator::BackgroundValidator(const RadioCycleSlots radio_cycle_slots,
                                       Validator::Schedule schedule, Completion completion)
        : validator_(radio_cycle_slots, std::move(schedule)), completion_(std::move(completion)) {
    if (!completion_) {
        throw std::runtime_error("MLBF MI requires a completion subscriber");
    }
    const auto bytes = validator_.max_delivery_bytes();
    for (std::size_t i = 0; i < queue_.size(); ++i) {
        queue_[i].sequence.store(i, std::memory_order_relaxed);
        queue_[i].bytes.resize(bytes);
    }
    std::latch started(1);
    int startup_error{};
    worker_ = std::jthread([this, &started, &startup_error](const std::stop_token stop) {
        // Do not inherit a real-time priority from the RU control thread.
        const sched_param normal_priority{};
        startup_error = pthread_setschedparam(pthread_self(), SCHED_OTHER, &normal_priority);
        if (startup_error == 0) {
            startup_error = pthread_setname_np(pthread_self(), "ru_mlbf_mi");
        }
        const bool ready = startup_error == 0;
        started.count_down();
        if (ready) {
            run(stop);
        }
    });
    started.wait();
    if (startup_error != 0) {
        throw std::runtime_error("MLBF MI cannot start a normal-priority scorer");
    }
}

BackgroundValidator::~BackgroundValidator() {
    if (worker_.joinable()) {
        close(); // std::jthread joins before any referenced state is destroyed.
    }
}

tl::expected<void, Error> BackgroundValidator::enter() noexcept {
    // ACQUIRE: pairs with close() publishing CLOSED and earlier admission releases.
    auto state = admission_.load(std::memory_order_acquire);
    constexpr unsigned MAX_CLAIM_ATTEMPTS = 32;
    for (unsigned attempt = 0; attempt < MAX_CLAIM_ATTEMPTS; ++attempt) {
        if ((state & CLOSED) != 0) {
            reject();
            return tl::unexpected(Error::scorer_stopped);
        }
        // ACQ_REL: couples this admission with close(); AdmissionGuard releases the claim.
        if (admission_.compare_exchange_weak(state, state + 1, std::memory_order_acq_rel)) {
            return {};
        }
    }
    reject();
    return tl::unexpected(Error::ingress_contended);
}

tl::expected<void, Error>
BackgroundValidator::observe(const SlotEpoch slot, const PatternSlot pattern_slot) noexcept {
    const auto admitted = enter();
    if (!admitted) {
        return admitted;
    }
    const AdmissionGuard guard(admission_);
    return validator_.observe(slot, pattern_slot);
}

tl::expected<void, Error> BackgroundValidator::enqueue(
        const BundleLocation location, const std::span<const uint8_t> bundles) noexcept {
    const auto admitted = enter();
    if (!admitted) {
        return admitted;
    }
    const AdmissionGuard guard(admission_);
    const auto observed = validator_.observe(location.slot, location.pattern_slot);
    if (!observed) {
        return observed;
    }
    if (bundles.empty() || bundles.size() > queue_.front().bytes.size()) {
        reject();
        return tl::unexpected(Error::invalid_dimensions);
    }
    auto position = enqueue_position_.load(std::memory_order_relaxed);
    // Bounded producer contention; failing admission is counted, never silently sampled.
    constexpr unsigned MAX_CLAIM_ATTEMPTS = 32;
    for (unsigned attempt = 0; attempt < MAX_CLAIM_ATTEMPTS; ++attempt) {
        auto &entry = queue_[position % QUEUE_CAPACITY];
        // ACQUIRE: run() releases this entry only after its payload has been consumed.
        const auto sequence = entry.sequence.load(std::memory_order_acquire);
        if (sequence == position) {
            if (enqueue_position_.compare_exchange_weak(
                        position, position + 1, std::memory_order_relaxed)) {
                entry.location = location;
                entry.size = bundles.size();
                std::ranges::copy(bundles, entry.bytes.begin());
                // RELEASE: run() acquires the ready sequence before reading payload/metadata.
                entry.sequence.store(position + 1, std::memory_order_release);
                ready_.release();
                return {};
            }
        } else {
            const auto next = enqueue_position_.load(std::memory_order_relaxed);
            if (next == position) {
                break;
            }
            position = next;
        }
    }
    reject();
    return tl::unexpected(Error::queue_full);
}

void BackgroundValidator::run(const std::stop_token stop) {
    for (;;) {
        ready_.acquire();
        const auto position = dequeue_position_;
        auto &entry = queue_[position % QUEUE_CAPACITY];
        // ACQUIRE: enqueue() publishes the payload with a release sequence store.
        while (entry.sequence.load(std::memory_order_acquire) != position + 1) {
            if (stop.stop_requested() &&
                position == enqueue_position_.load(std::memory_order_relaxed)) {
                return;
            }
            // A later producer can publish before the producer owning the FIFO head.
            std::this_thread::yield();
        }
        const auto result =
                validator_.consume(entry.location, std::span(entry.bytes).first(entry.size));
        try {
            completion_({.location = entry.location, .result = result});
        } catch (...) {
            reject(); // A subscriber failure cannot produce a passing summary.
        }
        // RELEASE: enqueue() acquires this sequence before reusing the payload storage.
        entry.sequence.store(position + QUEUE_CAPACITY, std::memory_order_release);
        dequeue_position_ = position + 1;
    }
}

Summary BackgroundValidator::finish() {
    if (worker_.joinable()) {
        close();
        worker_.join();
    }
    return validator_.summary();
}

void BackgroundValidator::close() noexcept {
    // ACQ_REL: enter() claims and this close are ordered on the same admission word.
    admission_.fetch_or(CLOSED, std::memory_order_acq_rel);
    // ACQUIRE: each AdmissionGuard releases its claim after publication/observation.
    auto state = admission_.load(std::memory_order_acquire);
    while ((state & ~CLOSED) != 0) {
        admission_.wait(state, std::memory_order_acquire);
        state = admission_.load(std::memory_order_acquire);
    }
    worker_.request_stop();
    ready_.release();
}

} // namespace ru::mlbf
