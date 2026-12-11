/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef AERIAL_CONTAINERS_FLAT_MAP_HPP
#define AERIAL_CONTAINERS_FLAT_MAP_HPP

#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

#include <parallel_hashmap/phmap.h>


namespace aerial::containers {

namespace detail {
// Forward declaration - implementation after validate_percentage
template <typename Map> std::size_t evict_percentage_impl(Map &map, std::size_t percentage);
} // namespace detail

/// Policy that allows the underlying container to grow unbounded.
/// This is a no-op - the phmap handles growth automatically.
struct AllocatePolicy final {
    /**
     * Capacity check hook (no-op for AllocatePolicy)
     * @tparam Map Map type
     * @param[in] map Map instance
     * @param[in] threshold Eviction threshold (unused)
     * @param[in] evict_pct Eviction percentage (unused)
     * @param[in] max_size Maximum size (unused)
     */
    template <typename Map>
    constexpr void operator()(
            [[maybe_unused]] Map &map,
            [[maybe_unused]] const std::size_t // NOLINT(bugprone-easily-swappable-parameters)
                    threshold,
            [[maybe_unused]] const std::size_t evict_pct,
            [[maybe_unused]] const std::size_t max_size) const noexcept {}

    /**
     * Pre-emplace hook (no-op for AllocatePolicy)
     * @tparam Map Map type
     * @param[in] map Map instance
     * @param[in] threshold Eviction threshold (unused)
     * @param[in] evict_pct Eviction percentage (unused)
     */
    template <typename Map>
    // cppcheck-suppress functionStatic
    constexpr void pre_emplace(
            [[maybe_unused]] Map &map,
            [[maybe_unused]] const std::size_t threshold,
            [[maybe_unused]] const std::size_t evict_pct) const noexcept {}

    /**
     * Post-emplace hook (no-op for AllocatePolicy)
     * @tparam Map Map type
     * @tparam Iterator Iterator type
     * @param[in] map Map instance
     * @param[in] it Iterator to inserted element
     * @param[in] max_size Maximum size (unused)
     */
    template <typename Map, typename Iterator>
    // cppcheck-suppress functionStatic
    constexpr void post_emplace(
            [[maybe_unused]] Map &map,
            [[maybe_unused]] Iterator it,
            [[maybe_unused]] const std::size_t max_size) const noexcept {}
};

/// Policy that evicts a percentage of entries when threshold is reached.
struct EvictPolicy final {
    /**
     * Capacity check hook - evicts entries if threshold reached
     * @tparam Map Map type
     * @param[in] map Map instance
     * @param[in] threshold Eviction threshold
     * @param[in] evict_pct Percentage of entries to evict
     * @param[in] max_size Maximum size (unused)
     */
    template <typename Map>
    void operator()(
            Map &map,
            const std::size_t threshold, // NOLINT(bugprone-easily-swappable-parameters)
            const std::size_t evict_pct,
            [[maybe_unused]] const std::size_t max_size) const {
        if (map.size() >= threshold) {
            detail::evict_percentage_impl(map, evict_pct);
        }
    }

    /**
     * Pre-emplace hook - evicts entries before insertion if threshold reached
     * @tparam Map Map type
     * @param[in] map Map instance
     * @param[in] threshold Eviction threshold
     * @param[in] evict_pct Percentage of entries to evict
     */
    template <typename Map>
    // cppcheck-suppress functionStatic
    void pre_emplace(Map &map, const std::size_t threshold, const std::size_t evict_pct) const {
        if (map.size() >= threshold) {
            detail::evict_percentage_impl(map, evict_pct);
        }
    }

    /**
     * Post-emplace hook (no-op for EvictPolicy)
     * @tparam Map Map type
     * @tparam Iterator Iterator type
     * @param[in] map Map instance
     * @param[in] it Iterator to inserted element
     * @param[in] max_size Maximum size (unused)
     */
    template <typename Map, typename Iterator>
    // cppcheck-suppress functionStatic
    constexpr void post_emplace(
            [[maybe_unused]] Map &map,
            [[maybe_unused]] Iterator it,
            [[maybe_unused]] const std::size_t max_size) const noexcept {}
};

/// Policy that throws when maximum capacity would be exceeded.
struct ThrowPolicy final {
    /**
     * Capacity check hook - throws if at or above max_size
     * @tparam Map Map type
     * @param[in] map Map instance
     * @param[in] threshold Eviction threshold (unused)
     * @param[in] evict_pct Eviction percentage (unused)
     * @param[in] max_size Maximum size
     * @throws std::length_error if map.size() >= max_size
     */
    template <typename Map>
    void operator()(
            Map &map,
            [[maybe_unused]] const std::size_t // NOLINT(bugprone-easily-swappable-parameters)
                    threshold,
            [[maybe_unused]] const std::size_t evict_pct,
            [[maybe_unused]] const std::size_t max_size) const {
        if (map.size() >= max_size) {
            throw std::length_error("FlatMap maximum capacity exceeded");
        }
    }

    /**
     * Pre-emplace hook (no-op for ThrowPolicy)
     * @tparam Map Map type
     * @param[in] map Map instance
     * @param[in] threshold Eviction threshold (unused)
     * @param[in] evict_pct Eviction percentage (unused)
     */
    template <typename Map>
    // cppcheck-suppress functionStatic
    constexpr void pre_emplace(
            [[maybe_unused]] Map &map,
            [[maybe_unused]] const std::size_t threshold,
            [[maybe_unused]] const std::size_t evict_pct) const noexcept {}

    /**
     * Post-emplace hook - checks capacity after insertion and rolls back if exceeded
     * @tparam Map Map type
     * @tparam Iterator Iterator type
     * @param[in] map Map instance
     * @param[in] it Iterator to inserted element
     * @param[in] max_size Maximum size
     * @throws std::length_error if map size exceeds max_size after insertion
     */
    template <typename Map, typename Iterator>
    // cppcheck-suppress functionStatic
    void post_emplace(Map &map, Iterator it, const std::size_t max_size) const {
        if (map.size() > max_size) { // Note: > not >=
            map.erase(it);
            throw std::length_error("FlatMap maximum capacity exceeded");
        }
    }
};

// Verify policies are stateless (zero overhead with [[no_unique_address]])
static_assert(std::is_empty_v<AllocatePolicy>, "AllocatePolicy must be stateless");
static_assert(std::is_empty_v<EvictPolicy>, "EvictPolicy must be stateless");
static_assert(std::is_empty_v<ThrowPolicy>, "ThrowPolicy must be stateless");

namespace detail {
/**
 * Validate that a percentage value is in the valid range (1-100)
 *
 * @param[in] percentage The percentage value to validate
 * @param[in] param_name The parameter name for error messages
 * @throws std::invalid_argument if percentage is not between 1 and 100
 */
inline void validate_percentage(const std::size_t percentage, const std::string_view param_name) {
    static constexpr std::size_t MAX_PERCENTAGE = 100;
    if (percentage == 0 || percentage > MAX_PERCENTAGE) {
        throw std::invalid_argument(std::string(param_name) + " must be between 1 and 100");
    }
}

/**
 * Validate that a size value is greater than zero
 *
 * @param[in] size The size value to validate
 * @param[in] param_name The parameter name for error messages
 * @throws std::invalid_argument if size is zero
 */
inline void validate_size(const std::size_t size, const std::string_view param_name) {
    if (size == 0) {
        throw std::invalid_argument(std::string(param_name) + " must be greater than 0");
    }
}

/**
 * Evict a percentage of entries from a map container
 *
 * @tparam Map Map type with size(), empty(), begin(), end(), erase() methods
 * @param[in] map The map to evict from
 * @param[in] percentage Percentage (1-100) of entries to remove
 * @return Number of entries removed. 0 if the map is empty or the percentage rounds down to no
 *         entries.
 */
template <typename Map>
inline std::size_t evict_percentage_impl(Map &map, const std::size_t percentage) {
    static constexpr std::size_t PERCENTAGE_DIVISOR = 100;
    validate_percentage(percentage, "percentage");
    if (map.empty()) {
        return 0;
    }

    const std::size_t target_removals = (map.size() * percentage) / PERCENTAGE_DIVISOR;
    if (target_removals == 0) {
        return 0;
    }
    const std::size_t skip_factor = map.size() / target_removals;

    if (skip_factor == 0) {
        return 0;
    }

    std::size_t removed_count = 0;
    std::size_t counter = 0;

    auto it = map.begin();
    while (it != map.end() && removed_count < target_removals) {
        if (counter % skip_factor == 0) {
            it = map.erase(it);
            ++removed_count;
        } else {
            ++it;
        }
        ++counter;
    }
    return removed_count;
}
} // namespace detail

/**
 * High-performance flat hash map with configurable growth strategies
 *
 * Uses phmap::flat_hash_map internally with configurable behavior when the
 * container reaches a threshold: Allocate (allow growth), Evict (remove
 * entries), or Throw (exception on overflow).
 */
template <typename Key, typename Value, typename GrowthPolicy = AllocatePolicy>
class FlatMap final {
public:
    // Standard container typedefs for compatibility with std algorithms
    // NOLINTBEGIN(readability-identifier-naming)
    using key_type = Key;                           //!< Type of keys in the map
    using mapped_type = Value;                      //!< Type of mapped values
    using value_type = std::pair<const Key, Value>; //!< Type of key-value pairs
    using policy_type = GrowthPolicy;               //!< The growth policy type
    // NOLINTEND(readability-identifier-naming)

private:
    // NOLINTNEXTLINE(readability-identifier-naming)
    using map_type = phmap::flat_hash_map<Key, Value>;

public:
    // NOLINTBEGIN(readability-identifier-naming)
    using iterator = typename map_type::iterator;             //!< Mutable iterator type
    using const_iterator = typename map_type::const_iterator; //!< Const iterator type
    // NOLINTEND(readability-identifier-naming)

private:
    map_type map_{};
    std::size_t max_size_{};
    std::size_t eviction_threshold_{};
    std::size_t eviction_percentage_{};
    [[no_unique_address]] GrowthPolicy policy_{}; //!< Zero bytes for stateless policies

    void handle_capacity() { policy_(map_, eviction_threshold_, eviction_percentage_, max_size_); }

    static constexpr std::size_t DEFAULT_MAX_SIZE = 64;
    static constexpr std::size_t DEFAULT_EVICTION_THRESHOLD_PERCENT = 90;
    static constexpr std::size_t DEFAULT_EVICTION_PERCENTAGE = 25;
    static constexpr std::size_t PERCENTAGE_DIVISOR = 100;

public:
    /**
     * Constructor
     *
     * @param[in] max_size Maximum number of entries for capacity calculations (must be > 0)
     * @note Growth behavior is determined by the GrowthPolicy template parameter:
     *       - AllocatePolicy: Allow container to grow (default)
     *       - EvictPolicy: Remove entries when threshold reached
     *       - ThrowPolicy: Throw exception when max_size exceeded
     */
    explicit FlatMap(const std::size_t max_size = DEFAULT_MAX_SIZE)
            : max_size_(max_size),
              eviction_threshold_(
                      (max_size * DEFAULT_EVICTION_THRESHOLD_PERCENT) / PERCENTAGE_DIVISOR),
              eviction_percentage_(DEFAULT_EVICTION_PERCENTAGE) {
        detail::validate_size(max_size, "max_size");
        map_.reserve(max_size_);
    }

    /**
     * Evict a percentage of entries from the container
     *
     * @param[in] percentage Percentage (1-100) of entries to remove
     * @return Number of entries removed. The caller decides whether to log it.
     * @note Evictions triggered automatically by EvictPolicy do not report a count.
     */
    std::size_t evict_percentage(const std::size_t percentage) {
        return detail::evict_percentage_impl(map_, percentage);
    }

    /**
     * Access element with automatic insertion if key doesn't exist
     * @param[in] key Key to access
     * @return Reference to the value associated with key
     */
    [[nodiscard]] Value &operator[](const Key &key) {
        if (const auto it = map_.find(key); it != map_.end()) {
            // Key exists, return existing value without capacity check
            return it->second;
        }

        // Key doesn't exist, check capacity before insertion
        handle_capacity();
        return map_[key]; // This will insert default-constructed value
    }

    /**
     * Insert key-value pair
     * @param[in] value Key-value pair to insert
     * @return Iterator to inserted element and success flag
     */
    std::pair<iterator, bool> insert(const std::pair<Key, Value> &value) {
        auto it = map_.find(value.first);
        if (it != map_.end()) {
            // Key already exists, return existing iterator with false flag
            return {it, false};
        }

        // Key doesn't exist, check capacity before insertion
        handle_capacity();
        return map_.insert(value);
    }

    /**
     * Insert key-value pair with hint
     * @param[in] hint Iterator hint for insertion position (ignored for hash maps)
     * @param[in] value Key-value pair to insert
     * @return Iterator to inserted or existing element
     */
    iterator insert(const_iterator hint, const std::pair<Key, Value> &value) {
        auto it = map_.find(value.first);
        if (it != map_.end()) {
            // Key already exists, return existing iterator
            return it;
        }

        // Key doesn't exist, check capacity before insertion
        handle_capacity();
        return map_.insert(hint, value);
    }

    /**
     * Emplace element with in-place construction
     * @param[in] args Arguments for constructing the element
     * @return Iterator to inserted element and success flag
     */
    template <typename... Args> std::pair<iterator, bool> emplace(Args &&...args) {
        // Pre-emplace hook (Evict strategy uses this to evict before insertion)
        // For Evict strategy, check capacity BEFORE insertion to avoid invalidating
        // the returned iterator (eviction could remove the newly inserted element).
        // Note: this may evict entries even if insertion later fails due to a
        // duplicate key.
        policy_.pre_emplace(map_, eviction_threshold_, eviction_percentage_);

        auto result = map_.emplace(std::forward<Args>(args)...);

        // Post-emplace hook only if actually inserted (Throw strategy uses this)
        if (result.second) {
            policy_.post_emplace(map_, result.first, max_size_);
        }

        return result;
    }

    /**
     * Find element by key (const version)
     * @param[in] key Key to find
     * @return Iterator to element if found
     */
    [[nodiscard]] auto find(const Key &key) const -> decltype(map_.find(key)) {
        return map_.find(key);
    }

    /**
     * Find element by key (non-const version)
     * @param[in] key Key to find
     * @return Iterator to element if found
     */
    [[nodiscard]] auto find(const Key &key) -> decltype(map_.find(key)) { return map_.find(key); }

    /**
     * Get const iterator to beginning
     * @return Const iterator to first element
     */
    [[nodiscard]] auto begin() const -> decltype(map_.begin()) { return map_.begin(); }

    /**
     * Get const iterator to end
     * @return Const iterator past last element
     */
    [[nodiscard]] auto end() const -> decltype(map_.end()) { return map_.end(); }

    /**
     * Get iterator to beginning
     * @return Iterator to first element
     */
    [[nodiscard]] auto begin() -> decltype(map_.begin()) { return map_.begin(); }

    /**
     * Get iterator to end
     * @return Iterator past last element
     */
    [[nodiscard]] auto end() -> decltype(map_.end()) { return map_.end(); }

    /**
     * Get number of elements
     * @return Number of elements in map
     */
    [[nodiscard]] std::size_t size() const { return map_.size(); }

    /**
     * Check if map is empty
     * @return True if map is empty
     */
    [[nodiscard]] bool empty() const { return map_.empty(); }

    /**
     * Get current capacity
     * @return Current capacity of underlying container
     */
    [[nodiscard]] std::size_t capacity() const { return map_.capacity(); }

    /**
     * Get maximum allowed size
     * @return Maximum number of elements allowed
     */
    [[nodiscard]] std::size_t max_size() const { return max_size_; }

    /**
     * Remove element by key
     * @param[in] key Key to remove
     */
    void erase(const Key &key) { map_.erase(key); }

    /// Clear all elements
    void clear() { map_.clear(); }

    /**
     * Get const reference to underlying map
     * @return Const reference to underlying phmap::flat_hash_map
     */
    [[nodiscard]] const map_type &underlying() const { return map_; }

    /**
     * Get reference to underlying map
     * @return Reference to underlying phmap::flat_hash_map
     */
    map_type &underlying() { return map_; }

    /**
     * Set maximum size
     * @param[in] new_max_size Maximum number of elements
     */
    void set_max_size(const std::size_t new_max_size) {
        detail::validate_size(new_max_size, "new_max_size");

        // Calculate current full_percentage before updating max_size_
        const std::size_t current_full_percentage =
                (eviction_threshold_ * PERCENTAGE_DIVISOR) / max_size_;

        max_size_ = new_max_size;

        // Recalculate eviction_threshold_ using the same percentage but new
        // max_size_
        eviction_threshold_ = (max_size_ * current_full_percentage) / PERCENTAGE_DIVISOR;

        map_.reserve(new_max_size);
    }

    /**
     * Set both eviction percentages for the Evict strategy
     * @param[in] full_percentage Percentage full (1-100) at which eviction
     * triggers
     * @param[in] evict_percentage Percentage (1-100) of entries to evict when
     * threshold reached
     * @throws std::invalid_argument if percentages are invalid
     */
    void set_eviction_percentages(
            const std::size_t full_percentage, const std::size_t evict_percentage) {
        detail::validate_percentage(full_percentage, "full_percentage");
        detail::validate_percentage(evict_percentage, "evict_percentage");

        eviction_threshold_ = (max_size_ * full_percentage) / PERCENTAGE_DIVISOR;
        eviction_percentage_ = evict_percentage;
    }
};

/// Type alias for FlatMap with Allocate policy (default, allows growth)
template <typename Key, typename Value> using FlatMapAllocate = FlatMap<Key, Value, AllocatePolicy>;

/// Type alias for FlatMap with Evict policy (bounded with automatic eviction)
template <typename Key, typename Value> using FlatMapEvict = FlatMap<Key, Value, EvictPolicy>;

/// Type alias for FlatMap with Throw policy (bounded, throws on overflow)
template <typename Key, typename Value> using FlatMapThrow = FlatMap<Key, Value, ThrowPolicy>;

} // namespace aerial::containers

#endif // AERIAL_CONTAINERS_FLAT_MAP_HPP
