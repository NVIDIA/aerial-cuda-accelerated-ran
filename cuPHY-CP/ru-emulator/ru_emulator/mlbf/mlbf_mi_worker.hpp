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

#ifndef RU_EMULATOR_MLBF_MI_WORKER_HPP_INCLUDED_
#define RU_EMULATOR_MLBF_MI_WORKER_HPP_INCLUDED_

#include <atomic>
#include <functional>
#include <semaphore>
#include <thread>

#include "mlbf_mi.hpp"

namespace ru::mlbf {

struct ScoringEvent final {
    BundleLocation location;
    tl::expected<Result, Error> result;
};

/// Bounded MPSC ingress; one background consumer owns assembly/scoring.
/// Producers never wait for the scorer or retain packet-buffer aliases. References outlive this
/// object. finish() and destruction run on the control thread, never on a C-plane worker.
class BackgroundValidator final {
public:
    /// Invoked serially on the scoring worker for every consumed delivery, including
    /// pending results. Subscriber exceptions increment Summary::errors.
    using Completion = std::function<void(const ScoringEvent &)>;
    static constexpr std::size_t QUEUE_CAPACITY = 4096;

    /// @brief Preallocate ingress and start the scorer.
    /// @param[in] radio_cycle_slots Slots in the configured radio-frame cycle.
    /// @param[in] schedule Borrowed immutable references. @param[in] completion Notification wired
    /// once at startup.
    /// @pre completion and anything it captures remain valid until finish() returns.
    /// @throws std::runtime_error Invalid schedule; thread creation can also fail at startup.
    BackgroundValidator(RadioCycleSlots radio_cycle_slots, Validator::Schedule schedule,
                        Completion completion);
    BackgroundValidator(const BackgroundValidator &) = delete;
    BackgroundValidator(BackgroundValidator &&) = delete;
    BackgroundValidator &operator=(const BackgroundValidator &) = delete;
    BackgroundValidator &operator=(BackgroundValidator &&) = delete;
    ~BackgroundValidator();

    /// @brief Track the complete received DL window without queueing observation-only packets.
    /// @param[in] slot Extended epoch. @param[in] pattern_slot Launch-pattern position.
    /// @return Success or a counted pattern error. Thread safe, allocation free and nonblocking.
    [[nodiscard]] tl::expected<void, Error>
    observe(SlotEpoch slot, PatternSlot pattern_slot) noexcept;
    /// @brief Copy SE11 bundles into bounded owned storage.
    /// @param[in] location Index spaces. @param[in] bundles Network BFP9 bundles, including beam
    /// IDs.
    /// @return Success or a counted ingress error. Thread safe, allocation free and nonblocking.
    [[nodiscard]] tl::expected<void, Error>
    enqueue(BundleLocation location, std::span<const uint8_t> bundles) noexcept;
    /// @brief Count a packet rejected before ingress. Thread safe and allocation free.
    void reject() noexcept { validator_.reject(); }
    /// @brief Close ingress, drain all accepted packets, join and return full-coverage results.
    /// @return Stable scoring totals. Control-thread only; repeated calls are safe.
    [[nodiscard]] Summary finish();

private:
    class AdmissionGuard final {
    public:
        explicit AdmissionGuard(std::atomic<uint64_t> &state) noexcept : state_(state) {}
        AdmissionGuard(const AdmissionGuard &) = delete;
        AdmissionGuard(AdmissionGuard &&) = delete;
        AdmissionGuard &operator=(const AdmissionGuard &) = delete;
        AdmissionGuard &operator=(AdmissionGuard &&) = delete;
        ~AdmissionGuard() {
            // RELEASE: close() acquires the final admission decrement before draining.
            const auto previous = state_.fetch_sub(1, std::memory_order_release);
            if (previous == (CLOSED | 1)) {
                state_.notify_all();
            }
        }

    private:
        std::atomic<uint64_t> &state_;
    };
    struct Entry final {
        std::atomic<std::size_t> sequence{};
        BundleLocation location;
        std::vector<uint8_t> bytes;
        std::size_t size{};
    };
    void run(std::stop_token stop);
    void close() noexcept;
    [[nodiscard]] tl::expected<void, Error> enter() noexcept;
    Validator validator_;
    Completion completion_;
    std::array<Entry, QUEUE_CAPACITY> queue_;
    std::atomic<std::size_t> enqueue_position_{};
    std::size_t dequeue_position_{}; // Consumer-owned; producers use entry sequences.
    std::counting_semaphore<QUEUE_CAPACITY + 1> ready_{0};
    // One atomic couples shutdown with producer admission; no late producer can escape draining.
    static constexpr uint64_t CLOSED = uint64_t{1} << 63;
    std::atomic<uint64_t> admission_{};
    // Last member: joined before any storage or borrowed-reference consumer is destroyed.
    std::jthread worker_;
};

} // namespace ru::mlbf
#endif
