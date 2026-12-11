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

#include <atomic>
#include <chrono>
#include <latch>
#include <semaphore>
#include <stdexcept>

#include <pthread.h>

#include <gtest/gtest.h>

#include "mlbf/mlbf_mi_worker.hpp"

namespace {
using namespace ru::mlbf;

class MlbfMiWorker : public ::testing::Test {
protected:
    const ReferenceData data_{
            .antennas = 4, .prgs = 1, .ranks = {1}, .beta = 128, .channel = {1.0, 0.0, 0.0, 0.0}};
    const Reference reference_{data_, data_.channel};
    const std::array<uint8_t, 12> bytes_{0, 0, 0, 64}; // real mantissa 128, exponent 0

    static BundleLocation location(const uint64_t epoch = 0) { return {.slot = SlotEpoch(epoch)}; }
};

TEST_F(MlbfMiWorker, ScorerDoesNotBlockIngressAndOverflowFailsCoverage) {
    std::binary_semaphore entered(0);
    std::latch release(1);
    std::atomic<unsigned> events{};
    BackgroundValidator scorer(RadioCycleSlots(5120), {{&reference_}}, [&](const ScoringEvent &) {
        if (events.fetch_add(1) == 0) {
            entered.release();
            release.wait();
        }
    });
    const auto admitted = scorer.enqueue(location(), bytes_);
    const bool started = admitted && entered.try_acquire_for(std::chrono::seconds(5));
    if (!started) {
        release.count_down(); // Also release a callback that arrives after the timeout.
    }
    ASSERT_TRUE(started) << "Initial enqueue failed or scoring callback did not start";
    // The consumer is held in a callback. Producers must still return without waiting.
    for (std::size_t i = 1; i < BackgroundValidator::QUEUE_CAPACITY; ++i) {
        EXPECT_TRUE(scorer.enqueue(location(i), bytes_));
    }
    const auto overflow = scorer.enqueue(location(BackgroundValidator::QUEUE_CAPACITY), bytes_);
    EXPECT_FALSE(overflow);
    if (!overflow) {
        EXPECT_EQ(overflow.error(), Error::queue_full);
    }
    release.count_down();
    const auto summary = scorer.finish();
    EXPECT_EQ(events.load(), BackgroundValidator::QUEUE_CAPACITY);
    EXPECT_EQ(summary.expected, BackgroundValidator::QUEUE_CAPACITY + 1);
    EXPECT_EQ(summary.completed, BackgroundValidator::QUEUE_CAPACITY);
    EXPECT_EQ(summary.missing, 1);
    EXPECT_EQ(summary.errors, 1);
    EXPECT_EQ(summary.mi_evaluations, 1);
    EXPECT_EQ(summary.cache_hits, BackgroundValidator::QUEUE_CAPACITY - 1);
}

TEST_F(MlbfMiWorker, QueuedPayloadIsOwnedAndFinishDrainsIt) {
    std::binary_semaphore entered(0);
    std::latch release(1);
    unsigned events{};
    BackgroundValidator scorer(RadioCycleSlots(5120), {{&reference_}}, [&](const ScoringEvent &) {
        if (++events == 1) {
            entered.release();
            release.wait();
        }
    });
    const auto admitted = scorer.enqueue(location(), bytes_);
    const bool started = admitted && entered.try_acquire_for(std::chrono::seconds(5));
    if (!started) {
        release.count_down(); // Allow finish/destruction to join even on test failure.
    }
    ASSERT_TRUE(started) << "Initial enqueue failed or scoring callback did not start";
    auto transient = bytes_;
    EXPECT_TRUE(scorer.enqueue(location(1), transient));
    transient.fill(0); // Original packet can be reused before scoring begins.
    release.count_down();
    const auto summary = scorer.finish();
    EXPECT_EQ(summary.completed, 2);
    EXPECT_EQ(summary.failed, 0);
    EXPECT_EQ(summary.errors, 0);
    EXPECT_EQ(events, 2);
    EXPECT_EQ(scorer.finish().completed, 2);
}

TEST_F(MlbfMiWorker, ConcurrentProducersPublishExactlyOnce) {
    unsigned events{};
    BackgroundValidator scorer(
            RadioCycleSlots(5120), {{&reference_}}, [&](const ScoringEvent &) { ++events; });
    std::atomic<unsigned> rejected{};
    std::vector<std::jthread> producers;
    for (unsigned producer = 0; producer < 8; ++producer) {
        producers.emplace_back([&] {
            for (unsigned packet = 0; packet < 16; ++packet) {
                if (!scorer.enqueue(location(), bytes_)) {
                    ++rejected;
                }
            }
        });
    }
    producers.clear();
    const auto summary = scorer.finish();
    EXPECT_EQ(rejected.load(), 0);
    EXPECT_EQ(events, 128);
    EXPECT_EQ(summary.completed, 1);
    EXPECT_EQ(summary.duplicates, 127);
    EXPECT_EQ(summary.errors, 0);
}

TEST_F(MlbfMiWorker, ObservationOnlySlotsExtendCoverageAcrossRadioWrap) {
    BackgroundValidator scorer(
            RadioCycleSlots(5120), {{&reference_}, {}}, [](const ScoringEvent &) {});
    EXPECT_TRUE(scorer.observe(SlotEpoch(5118), PatternSlot(0)));
    EXPECT_TRUE(scorer.enqueue(location(5120), bytes_));
    EXPECT_TRUE(scorer.observe(SlotEpoch(5122), PatternSlot(0)));
    const auto summary = scorer.finish();
    EXPECT_EQ(summary.expected, 3);
    EXPECT_EQ(summary.first_slot, 5118);
    EXPECT_EQ(summary.last_slot, 5122);
    EXPECT_EQ(summary.completed, 1);
    EXPECT_EQ(summary.missing, 2);
}

TEST_F(MlbfMiWorker, ConcurrentFragmentDeliveryCountsOnce) {
    auto data = data_;
    data.prgs = 2;
    data.channel.resize(8);
    data.channel[4] = 1.0;
    const Reference reference(data, data.channel);
    BackgroundValidator scorer(RadioCycleSlots(5120), {{&reference}}, [](const ScoringEvent &) {});
    std::vector<std::jthread> producers;
    for (std::size_t i = 0; i < 8; ++i) {
        producers.emplace_back([&, i] {
            auto fragment = location();
            fragment.first_prg = PrgIndex(i % 2);
            EXPECT_TRUE(scorer.enqueue(fragment, bytes_));
        });
    }
    producers.clear();
    const auto summary = scorer.finish();
    EXPECT_EQ(summary.completed, 1);
    EXPECT_EQ(summary.duplicates, 6);
    EXPECT_EQ(summary.errors, 0);
}

TEST_F(MlbfMiWorker, PatternMismatchIsCountedOnceWithoutExtendingCoverage) {
    BackgroundValidator scorer(
            RadioCycleSlots(5120), {{&reference_}, {}}, [](const ScoringEvent &) {});
    EXPECT_TRUE(scorer.observe(SlotEpoch(0), PatternSlot(0)));
    auto invalid = location(2);
    invalid.pattern_slot = PatternSlot(1);
    EXPECT_EQ(scorer.enqueue(invalid, bytes_).error(), Error::invalid_location);
    const auto summary = scorer.finish();
    EXPECT_EQ(summary.expected, 1);
    EXPECT_EQ(summary.completed, 0);
    EXPECT_EQ(summary.missing, 1);
    EXPECT_EQ(summary.errors, 1);
}

TEST_F(MlbfMiWorker, ConcurrentRejectionsAndScoringShareFailureCount) {
    BackgroundValidator scorer(RadioCycleSlots(5120), {{&reference_}}, [](const ScoringEvent &) {});
    auto malformed = bytes_;
    malformed[0] = 16;
    EXPECT_TRUE(scorer.enqueue(location(), malformed));
    std::vector<std::jthread> producers;
    for (unsigned i = 0; i < 8; ++i) {
        producers.emplace_back([&] {
            for (unsigned failure = 0; failure < 16; ++failure) {
                scorer.reject();
            }
        });
    }
    producers.clear();
    const auto summary = scorer.finish();
    EXPECT_EQ(summary.completed, 1);
    EXPECT_EQ(summary.failed, 1);
    EXPECT_EQ(summary.errors, 129);
}

TEST_F(MlbfMiWorker, MalformedInputsAndStoppedIngressCannotPass) {
    std::optional<Error> error;
    BackgroundValidator scorer(
            RadioCycleSlots(5120), {{&reference_}}, [&](const ScoringEvent &event) {
        if (!event.result) {
            error = event.result.error();
        }
    });
    auto malformed = bytes_;
    malformed[0] = 16;
    EXPECT_TRUE(scorer.enqueue(location(), malformed));
    const auto summary = scorer.finish();
    EXPECT_EQ(error, Error::invalid_bfp9);
    EXPECT_EQ(summary.failed, 1);
    EXPECT_EQ(summary.errors, 1);
    EXPECT_EQ(scorer.enqueue(location(1), bytes_).error(), Error::scorer_stopped);
    EXPECT_EQ(scorer.finish().errors, 2);
}

TEST_F(MlbfMiWorker, AdmissionValidationAndSubscriberFailuresAreCounted) {
    BackgroundValidator scorer(RadioCycleSlots(5120), {{&reference_}}, [](const ScoringEvent &) {
        throw std::runtime_error("synthetic subscriber failure");
    });
    EXPECT_EQ(scorer.observe(SlotEpoch(0), PatternSlot(1)).error(), Error::invalid_location);
    EXPECT_EQ(scorer.enqueue(location(), {}).error(), Error::invalid_dimensions);
    EXPECT_TRUE(scorer.enqueue(location(), bytes_));
    scorer.reject();
    const auto summary = scorer.finish();
    EXPECT_EQ(summary.completed, 1);
    EXPECT_EQ(summary.errors, 4);
}

TEST_F(MlbfMiWorker, EmptyRunAndInvalidStartupCannotPass) {
    BackgroundValidator scorer(RadioCycleSlots(5120), {{&reference_}}, [](const ScoringEvent &) {});
    EXPECT_EQ(scorer.finish().expected, 0);
    EXPECT_THROW(
            (void)BackgroundValidator(RadioCycleSlots(5120), {}, [](const ScoringEvent &) {}),
            std::runtime_error);
    EXPECT_THROW(
            (void)BackgroundValidator(RadioCycleSlots(5120), {{&reference_}}, {}),
            std::runtime_error);
}

TEST_F(MlbfMiWorker, ShutdownRacingWithProducersDrainsEveryAcceptedPacket) {
    std::atomic<unsigned> events{}, accepted{}, rejected{};
    BackgroundValidator scorer(
            RadioCycleSlots(5120), {{&reference_}}, [&](const ScoringEvent &) { ++events; });
    EXPECT_TRUE(scorer.enqueue(location(), bytes_));
    ++accepted;
    std::vector<std::jthread> producers;
    std::latch start(1);
    for (unsigned i = 0; i < 4; ++i) {
        producers.emplace_back([&] {
            start.wait();
            for (unsigned packet = 0; packet < 100; ++packet) {
                if (scorer.enqueue(location(), bytes_)) {
                    ++accepted;
                } else {
                    ++rejected;
                }
            }
        });
    }
    start.count_down();
    (void)scorer.finish();
    producers.clear();
    const auto summary = scorer.finish();
    EXPECT_EQ(events.load(), accepted.load());
    EXPECT_EQ(summary.errors, rejected.load());
    EXPECT_EQ(summary.completed, 1);
}

TEST_F(MlbfMiWorker, WorkerUsesNormalPriorityAndDestructionDrainsAcceptedWork) {
    unsigned events{};
    int scheduling_result{-1}, policy{-1};
    {
        BackgroundValidator scorer(
                RadioCycleSlots(5120), {{&reference_}}, [&](const ScoringEvent &) {
            sched_param priority{};
            scheduling_result = pthread_getschedparam(pthread_self(), &policy, &priority);
            ++events;
        });
        EXPECT_TRUE(scorer.enqueue(location(), bytes_));
    }
    EXPECT_EQ(events, 1);
    EXPECT_EQ(scheduling_result, 0);
    EXPECT_EQ(policy, SCHED_OTHER);
}

} // namespace
