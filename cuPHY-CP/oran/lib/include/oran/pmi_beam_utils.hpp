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

#ifndef AERIAL_ORAN_PMI_BEAM_UTILS_HPP
#define AERIAL_ORAN_PMI_BEAM_UTILS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <system_error>

#include <aerial/containers/flat_map.hpp>
#include <scf_5g_fapi.h>

#include <gsl-lite/gsl-lite.hpp>
#include <tl/expected.hpp>

#include "oran/cplane_types.hpp"
#include "oran/oran_export.hpp"

namespace aerial::oran {

/// Default capacity for PM weight FlatMap
inline constexpr std::size_t DEFAULT_PMI_CAPACITY = 256;

/// Parsed precoding matrix configuration from CONFIG.request
/// Maps pmi_idx -> num_ant_ports via FlatMap for O(1) lookup.
class ORAN_EXPORT PmiConfig final {
public:
    /// @param[in] capacity Pre-allocated FlatMap capacity
    explicit PmiConfig(std::size_t capacity = DEFAULT_PMI_CAPACITY) : port_counts_(capacity) {}

    /// Add a PM weight entry (used by make_pmi_config during parsing)
    /// @param[in] pmi_idx PMI index
    /// @param[in] num_ant_ports Number of antenna ports for this PMI
    void add_entry(std::uint16_t pmi_idx, std::uint8_t num_ant_ports) {
        port_counts_.emplace(pmi_idx, num_ant_ports);
    }

    /// Get port count for a PMI index
    /// @param[in] pmi_idx PMI index (from pmwPrmIdx)
    /// @return Port count on success, OranErrc::PmiIndexNotFound if not in map
    [[nodiscard]] tl::expected<std::uint8_t, std::error_code>
    get_port_count(std::uint16_t pmi_idx) const noexcept;

    /// @return Number of valid entries
    [[nodiscard]] std::size_t num_entries() const noexcept { return port_counts_.size(); }

    /// @return True if no precoding TLVs were parsed
    [[nodiscard]] bool empty() const noexcept { return port_counts_.empty(); }

private:
    /// PMI index -> num_ant_ports (AllocatePolicy: grow-only, no eviction)
    aerial::containers::FlatMap<std::uint16_t, std::uint8_t> port_counts_;
};

/**
 * Extract PmiConfig from CONFIG.request TLVs
 *
 * Parses CONFIG_TLV_VENDOR_PRECODING_MATRIX (0xA011) TLVs and extracts
 * pmi_idx and num_ant_ports for each entry. Weight data is skipped.
 *
 * Returns an empty PmiConfig (num_entries=0) if no precoding TLVs are found,
 * which is a valid state (precoding not configured).
 *
 * @param[in] config CONFIG.request message
 * @param[in] body_len Body length for bounds checking
 * @return PmiConfig on success, error string on failure
 */
[[nodiscard]] ORAN_EXPORT tl::expected<PmiConfig, std::string>
make_pmi_config(const scf_fapi_config_request_msg_t &config, std::size_t body_len);

// ============================================================================
// Per-port beam ID mapping
// ============================================================================

/// Extract beamId for a specific antenna port from a beam mapping.
/// @param[in] mapping  Per-port beam IDs
/// @param[in] ap_idx   Antenna port index (0..MAX_BEAM_MAPPING_PORTS-1)
/// @pre ap_idx < MAX_BEAM_MAPPING_PORTS
[[nodiscard]] inline std::uint16_t
beam_id_for_port(const BeamMapping &mapping, std::uint8_t ap_idx) {
    gsl_Expects(ap_idx < MAX_BEAM_MAPPING_PORTS);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
    return mapping[ap_idx];
}

/// Build a beam mapping from a span of beam IDs (zero-padded beyond span length).
[[nodiscard]] inline BeamMapping make_beam_mapping(std::span<const std::uint16_t> beams) noexcept {
    BeamMapping m{};
    const auto n = std::min(beams.size(), static_cast<std::size_t>(MAX_BEAM_MAPPING_PORTS));
    std::copy_n(beams.begin(), n, m.begin());
    return m;
}

/// Build a beam mapping from 4 explicit beam IDs
[[nodiscard]] constexpr BeamMapping
make_beam_mapping(std::uint16_t b0, std::uint16_t b1, std::uint16_t b2, std::uint16_t b3) noexcept {
    BeamMapping m{};
    m[0] = b0;
    m[1] = b1;
    m[2] = b2;
    m[3] = b3;
    return m;
}

/**
 * Resolve per-port beam mapping from a raw beam array.
 *
 * Two resolution paths:
 *   1. CSI-RS: beam index tracks port number directly (beams[p % clamped]).
 *      Only ports below MAX_CSI_RS_BEAM_MAPPING_PORTS are written; higher
 *      ports stay beam id 0, and at most that many FAPI beam IDs are used.
 *   2. All other channels: beam index starts at countr_zero(port_mask),
 *      increments per active port (beams[beam_idx % clamped])
 *
 * @param[in] beams            Flattened beam IDs from FAPI BF struct (span size = beam count)
 * @param[in] port_mask        Active-port bitmask for this PDU
 * @param[in] num_antenna_ports Cell-level total antenna ports
 * @param[in] channel_type     Determines which resolution path to use
 * @return BeamMapping with beamId for each active port in its slot
 */
ORAN_EXPORT [[nodiscard]] BeamMapping resolve_beam_mapping(
        std::span<const std::uint16_t> beams,
        std::uint64_t port_mask,
        std::uint16_t num_antenna_ports,
        ChannelType channel_type);

} // namespace aerial::oran

#endif // AERIAL_ORAN_PMI_BEAM_UTILS_HPP
