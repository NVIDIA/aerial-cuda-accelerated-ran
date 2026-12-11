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

#ifndef AERIAL_ORAN_ORAN_COMMON_HPP
#define AERIAL_ORAN_ORAN_COMMON_HPP

#include <cstdint>
#include <limits>

#include <NamedType/named_type.hpp>
#include <gsl-lite/gsl-lite.hpp>

namespace aerial::oran {

// The NamedType tags below are deliberately undefined and carry an Oran prefix, so that they cannot
// match a same-named struct defined in another namespace (bugprone-forward-declaration-namespace).

/**
 * @brief Strong type for cell identifier
 *
 * Provides compile-time type safety to prevent mixing cell IDs with other
 * numeric identifiers. Uses fluent::NamedType for zero-overhead abstraction.
 *
 * Valid range: 0-65534 (65535 reserved for INVALID_ORAN_CELL_ID)
 *
 * @note Supports comparison, printing, and hashing operations
 * @see fluent::NamedType for implementation details
 */
using CellId = fluent::NamedType<
        std::uint16_t,
        struct OranCellIdTag,
        fluent::Comparable,
        fluent::Printable,
        fluent::Hashable>;

/// Invalid cell ID sentinel value
inline constexpr CellId INVALID_ORAN_CELL_ID = CellId{std::numeric_limits<std::uint16_t>::max()};

/**
 * @brief Strong type for frequency values in kilohertz
 *
 * Provides compile-time type safety to prevent unit confusion between
 * Hz, kHz, and MHz frequency values.
 *
 * Valid range: 0 to ~4.29 THz (uint32_t max in kHz)
 */
using FrequencyKhz = fluent::NamedType<
        std::uint32_t,
        struct OranFrequencyKhzTag,
        fluent::Comparable,
        fluent::Printable,
        fluent::Hashable>;

/**
 * @brief Strong type for antenna port identifier (eAxC ID)
 *
 * Provides compile-time type safety for O-RAN extended Antenna-Carrier IDs.
 * Each antenna port within a cell is identified by a unique eAxC ID.
 *
 * Valid range: 0-65535
 *
 * @note Supports comparison, printing, and hashing operations
 * @see fluent::NamedType for implementation details
 */
using AntennaPortId = fluent::NamedType<
        std::uint16_t,
        struct OranAntennaPortIdTag,
        fluent::Comparable,
        fluent::Printable,
        fluent::Hashable>;

inline namespace literals {
/**
 * @brief User-defined literal for cell IDs
 *
 * Enables convenient cell ID construction: auto id = 42_cellid;
 *
 * @param[in] value Cell ID value (will be cast to uint16_t)
 * @return CellId instance
 *
 * @note No range validation - developer responsibility
 */
[[nodiscard]] constexpr CellId operator""_cellid(unsigned long long value) {
    return CellId{static_cast<std::uint16_t>(value)};
}

/**
 * @brief User-defined literal for frequency in kHz
 * @param[in] value Frequency in kHz
 * @return FrequencyKhz instance
 */
[[nodiscard]] constexpr FrequencyKhz operator""_khz(unsigned long long value) {
    return FrequencyKhz{static_cast<std::uint32_t>(value)};
}

/**
 * @brief User-defined literal for antenna port IDs (eAxC)
 *
 * Enables convenient antenna port ID construction: auto port = 0_antport;
 *
 * @param[in] value Antenna port ID value (will be cast to uint16_t)
 * @return AntennaPortId instance
 *
 * @note No range validation - developer responsibility
 */
[[nodiscard]] constexpr AntennaPortId operator""_antport(unsigned long long value) {
    return AntennaPortId{static_cast<std::uint16_t>(value)};
}
} // namespace literals

/**
 * @brief Convert CellId to bit index for bitmap operations
 *
 * Explicit helper for clarity when using cell IDs as bit positions.
 *
 * @param[in] cell_id Cell identifier
 * @return Underlying uint16_t value suitable for bit shifting
 *
 * @code
 * CellId id = 5_cellid;
 * uint64_t mask = 1ULL << as_bit_index(id);
 * @endcode
 */
[[nodiscard]] constexpr std::uint16_t as_bit_index(const CellId &cell_id) noexcept {
    return cell_id.get();
}

/**
 * @brief Create CellId from FAPI message cell_id field
 *
 * Converts int32_t from FAPI messages to CellId with validation.
 *
 * @param[in] fapi_cell_id Cell ID from FAPI message (int32_t)
 * @return Valid CellId
 *
 * @pre fapi_cell_id >= 0
 * @pre fapi_cell_id < 65535
 * @throws Assertion failure if preconditions violated (debug mode)
 */
[[nodiscard]] inline CellId from_fapi_msg(const std::int32_t fapi_cell_id) {
    gsl_Expects(fapi_cell_id >= 0);
    gsl_Expects(fapi_cell_id < std::numeric_limits<std::uint16_t>::max());
    return CellId{static_cast<std::uint16_t>(fapi_cell_id)};
}

} // namespace aerial::oran

#endif // AERIAL_ORAN_ORAN_COMMON_HPP
