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

#ifndef SETUP_REPLAY_HPP_INCLUDED
#define SETUP_REPLAY_HPP_INCLUDED

#include "testbench_preparation.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <utility>

/**
 * Benchmark preparation caches, separate from measured GPU execution.
 *
 * Content serializes decoded HDF5 samples, dynamic configuration, and pipeline
 * initialization parameters. Only samples and configuration have hashes; exact
 * bytes confirm equality to protect against collisions. Initialization bytes
 * validate parameters fixed at pipeline creation. Identity preserves file/cell
 * order, while paths are only lookup keys for immutable files.
 *
 * ContentCache owns up to 64 recent decoded records. Its weak lookup also finds
 * records held by live identities without extending their lifetime. SampleCache
 * owns up to eight immutable sample sources independently of metadata; active
 * GPU input owners keep evicted sources alive as long as they are needed.
 * DatasetCache owns up to eight metadata/container sets and swaps whole outer
 * containers because dataset members contain pointers to their own storage.
 * Large GPU input/output buffers are owned separately by the benchmark datasets
 * and workers; these cache helpers do not own CUDA pipelines, contexts or graphs.
 *
 * Workers use the identities to choose load/restore, reset, and pipeline setup
 * according to the selected setup level. All cache operations happen during
 * preparation while the relevant pipeline is inactive, outside timed GPU runs.
 * Unsupported HDF5 content disables dynamic reuse and follows full setup.
 * Creation compatibility for unsupported content requires the same immutable record.
 */
namespace setup_replay {
/** Channels sharing one worker's context; each retains independent mutable instances. */
enum class Channel : size_t { Pusch, Pdsch, Pucch, Pdcch, Csirs, Ssb, Dlbfw, Ulbfw, Srs, Prach, Count };
/** Executable configuration beyond immutable TV content, owned by a channel resource set. */
struct EffectiveConfiguration final {
    std::vector<uint64_t> ordered_cells;
    uint64_t streams = 1;
    uint64_t instances = 1;
    std::vector<uint64_t> layout;
    std::vector<uint64_t> processing_overrides;
    bool reference = false;
    bool operator==(const EffectiveConfiguration &) const = default;
};

/** Decoded immutable TV data; filenames serve only as lookup keys. */
struct Content final {
    std::vector<uint8_t> samples; //!< Serialized input sample values and layout.
    std::vector<uint8_t> configuration; //!< Serialized dynamic configuration and reference data.
    std::array<std::vector<uint8_t>, static_cast<size_t>(Channel::Count)> initialization;
    //!< Ordered per-cell parameters consumed during pipeline creation.
    std::vector<uint8_t> bfw_first_cell_initialization; //!< BFW options consumed only from a group's first cell.
    std::vector<uint8_t> pucch_first_cell_initialization; //!< PUCCH polar list length from a group's first cell.
    std::optional<std::array<uint16_t, 2>> bfw_creation_bounds; //!< Per-cell antenna/PRB-group maxima.
    std::optional<std::array<uint16_t, 4>> pucch_creation_capacity; //!< Per-cell F0/F1 group and F2/F3 UCI counts.
    bool reusable = true; //!< False when HDF5 data cannot be represented completely.
    uint64_t sample_hash{}; //!< Sample hash; equality also requires matching bytes.
    uint64_t configuration_hash{}; //!< Configuration hash; equality also requires matching bytes.
};
using Identity = std::vector<std::shared_ptr<const Content>>;

/** Retain up to 64 recent decoded files, plus records owned by active identities. */
class ContentCache final {
public:
    /** Decode immutable files or reuse their live records, preserving input order. */
    [[nodiscard]] Identity identify(const std::vector<std::string> &files);
    /** Reject changed fixed inputs before pipeline setup; unsupported aliases are rejected. */
    void validate_initialized_inputs(
            const std::vector<std::vector<std::string>> &patterns, const char *channel);

private:
    static constexpr size_t max_retained_files = 64;
    std::unordered_map<std::string, std::weak_ptr<const Content>> files_; //!< Live-record lookup.
    std::deque<std::shared_ptr<const Content>> retained_; //!< Bounded FIFO of recent decoded files.
};
/** Compare sample hashes and exact bytes; unsupported content never matches. */
[[nodiscard]] bool same_samples(const Identity &lhs, const Identity &rhs);
/** Compare configuration hashes and exact bytes; unsupported content never matches. */
[[nodiscard]] bool same_configuration(const Identity &lhs, const Identity &rhs);
/** Compare both sample and configuration identities in order. */
[[nodiscard]] bool same_content(const Identity &lhs, const Identity &rhs);
/** Validate fixed inputs using the same immutable record or equal supported content.
 * This does not permit cache or warmup reuse for unsupported content.
 */
[[nodiscard]] bool same_initialized_input(const Identity &lhs, const Identity &rhs);
/** Compare creation inputs for contiguous groups of cells belonging to each pipeline instance.
 * BFW uses each group's maxima; PUCCH uses its aggregate capacities. First-cell
 * options and ordered per-cell static parameters are compared independently.
 * PRACH retains its complete input. Invalid grouping or unknown compatibility rejects.
 */
[[nodiscard]] bool same_initialization(
        const Identity &lhs, const Identity &rhs, Channel channel, size_t cells_per_instance = 1);
/** All records must be completely representable before dynamic reuse is permitted. */
[[nodiscard]] bool is_reusable(const Identity &identity);

/** Successful pipeline bindings are independent of cache activation and materialization. */
class BindingState final {
public:
    [[nodiscard]] bool matches(
            const Identity &identity,
            const EffectiveConfiguration &configuration,
            uint64_t storage_id,
            bool sample_updates_retain_bindings = false) const;
    /** Preparation failure must leave the resource set unavailable for execution. */
    void begin_preparation() {
        ready_ = false;
        failure_ = {};
    }
    /** Preserve the originating preparation/restoration failure for execution callers. */
    void require_ready() const {
        if (failure_)
            std::rethrow_exception(failure_);
        if (!ready_)
            throw std::logic_error("Channel execution requires successful preparation");
    }
    /** Restore selected resources without changing their identity, storage or bindings. */
    template <class Restore> void restore_current_trial(Restore &&restore) {
        require_ready();
        ready_ = false;
        try {
            std::forward<Restore>(restore)();
            ready_ = true;
        } catch (...) {
            invalidate(std::current_exception());
            throw;
        }
    }
    /** Publish bindings only after every preparation step succeeds. */
    void commit(const Identity &identity, const EffectiveConfiguration &configuration, uint64_t storage_id);
    void invalidate(std::exception_ptr failure = {}) {
        ready_ = false;
        bound_ = false;
        identity_.clear();
        failure_ = std::move(failure);
    }
    [[nodiscard]] bool ready() const { return ready_; }

private:
    Identity identity_;
    EffectiveConfiguration configuration_;
    uint64_t storage_id_{};
    bool bound_ = false;
    bool ready_ = false;
    std::exception_ptr failure_;
};

/** Retain eight immutable sample sets; live GPU input owners keep evicted sources valid. */
template <class Samples> class SampleCache final {
public:
    /** Return matching samples or load them on a miss; metadata differences are ignored. */
    template <class Loader>
    [[nodiscard]] std::shared_ptr<const Samples> get(const Identity &identity, Loader &&load) {
        for (const auto &entry : entries_) {
            if (same_samples(entry.identity, identity)) {
                return entry.samples;
            }
        }
        std::shared_ptr<const Samples> samples = std::forward<Loader>(load)();
        if (entries_.size() == max_cached_samples) {
            entries_.pop_front();
        }
        entries_.push_back({identity, samples});
        return samples;
    }
    /** Release cached owners; active input owners remain valid. */
    void clear() { entries_.clear(); }

private:
    static constexpr size_t max_cached_samples = 8;
    struct Entry final {
        Identity identity; //!< Identity used to compare sample data.
        std::shared_ptr<const Samples> samples; //!< Immutable sample source owner.
    };
    std::deque<Entry> entries_; //!< Bounded FIFO of reusable sample sources.
};

/** Retain eight metadata patterns by swapping whole containers to preserve self-pointers. */
template <class... Containers> class DatasetCache final {
public:
    /** Activate exact content; a miss leaves empty containers for loading. */
    [[nodiscard]] bool activate(const Identity &identity, Containers &...containers) {
        return activate_impl(identity, false, containers...);
    }
    /** Activate matching configuration while allowing different samples. */
    [[nodiscard]] bool activate_configuration(const Identity &identity, Containers &...containers) {
        return activate_impl(identity, true, containers...);
    }
    /** Check whether the currently exposed metadata matches this configuration. */
    [[nodiscard]] bool is_active_configuration(const Identity &identity) const {
        return active_ && active_->materialized && same_configuration(active_->identity, identity);
    }
    /** Check whether the currently exposed datasets match the complete content. */
    [[nodiscard]] bool is_active(const Identity &identity) const {
        return active_ && active_->materialized && same_content(active_->identity, identity);
    }
    /** Identify storage separately from immutable content and successful pipeline binding. */
    [[nodiscard]] uint64_t storage_id() const { return active_ ? active_->storage_id : 0; }
    /** A cache miss is reusable only after its owner finishes constructing the containers. */
    void mark_materialized() {
        if (active_)
            active_->materialized = true;
    }
    /** Release retained metadata; externally exposed containers remain owned by the caller. */
    void clear() {
        active_ = nullptr;
        entries_.clear();
    }

private:
    /** Move the active containers aside and restore or create the requested entry. */
    [[nodiscard]] bool
    activate_impl(const Identity &identity, bool configuration_only, Containers &...containers) {
        const auto matches = [&](const Identity &other) {
            return configuration_only ? same_configuration(other, identity)
                                      : same_content(other, identity);
        };
        if (active_ && active_->materialized && matches(active_->identity)) {
            active_->identity = identity;
            return true;
        }
        if (active_) {
            swap(*active_, containers...);
            if (!active_->materialized) {
                // A failed load must never be returned as retained on a later attempt.
                std::erase_if(entries_, [&](const auto &entry) { return entry.get() == active_; });
                active_ = nullptr;
            }
        }
        for (auto &entry : entries_) {
            if (entry->materialized && matches(entry->identity)) {
                active_ = entry.get();
                active_->identity = identity;
                swap(*active_, containers...);
                return true;
            }
        }
        // Bound metadata/workspace retention. IQ storage has independent ownership.
        constexpr size_t max_cached_patterns = 8;
        if (entries_.size() == max_cached_patterns) {
            active_ = nullptr;
            entries_.erase(entries_.begin());
        }
        entries_.push_back(std::make_unique<Entry>(Entry{identity, {}, ++last_storage_id_, false}));
        active_ = entries_.back().get();
        return false;
    }
    struct Entry {
        Identity identity; //!< Content associated with this retained metadata.
        std::tuple<Containers...> storage; //!< Whole containers owned while inactive.
        uint64_t storage_id; //!< Monotonic identity of this independently owned storage.
        bool materialized; //!< Construction completed successfully.
    };
    /** Exchange complete containers without relocating their dataset elements. */
    static void swap(Entry &entry, Containers &...containers) {
        auto targets = std::tie(containers...);
        [&]<size_t... I>(std::index_sequence<I...>) {
            (std::get<I>(entry.storage).swap(std::get<I>(targets)), ...);
        }(std::index_sequence_for<Containers...>{});
    }
    std::vector<std::unique_ptr<Entry>> entries_; //!< Retained metadata entries.
    Entry *active_{}; //!< Entry whose storage is currently exposed to the caller.
    uint64_t last_storage_id_{};
};
} // namespace setup_replay
#endif
