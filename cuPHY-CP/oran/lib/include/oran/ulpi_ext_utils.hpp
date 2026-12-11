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

#ifndef AERIAL_ORAN_ULPI_EXT_UTILS_HPP
#define AERIAL_ORAN_ULPI_EXT_UTILS_HPP

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>

#include <tl/expected.hpp>

#include "oran/oran_errors.hpp"

namespace aerial::oran {

/// Maximum layers in one ULPI-A user group (SE10 port-list ceiling).
/// Matches cuphydriver `MAX_ULPI_LAYERS`; oran does not include that header.
inline constexpr std::size_t MAX_ULPI_LAYERS = 8;

/// Maximum YAML `rx-eaxc-id-group` entries. Matches cuphydriver `MAX_ULPI_EAXC_GROUPS`.
inline constexpr std::size_t MAX_ULPI_EAXC_GROUPS = 4;

/// 15-bit ST5/SE10 ueId width.
inline constexpr std::uint16_t ULPI_UEID_MAX = 0x7FFE;

/// IF-7 non-UE sentinel; not a valid scheduled-layer ueId.
inline constexpr std::uint16_t ULPI_UEID_NON_UE_SENTINEL = 0x7FFF;
static_assert(
        ULPI_UEID_NON_UE_SENTINEL > ULPI_UEID_MAX,
        "range checks against ULPI_UEID_MAX rely on the sentinel being above it");

/// Per-cell ULPI-A enable. Mirrors cuphydriver `ULPI_FLAGS_*`; oran does not include that header.
inline constexpr std::uint8_t ULPI_CPLANE_FLAGS_DISABLED = 0;
inline constexpr std::uint8_t ULPI_CPLANE_FLAGS_ENABLED = 1;

/// One YAML `rx-eaxc-id-group`: representative plus members (M-plane port list).
struct UlpiEaxcGroupConfig final {
    std::uint16_t representative_rx_eaxc_id{}; //!< eCPRI header / port-list index 1
    std::vector<std::uint16_t>
            member_rx_eaxc_id; //!< Remaining port-list entries, excluding the representative

    [[nodiscard]] std::size_t port_list_size() const noexcept {
        return member_rx_eaxc_id.size() + 1U;
    }
};

/// C-plane subset of a resolved ULPI-A profile, taken from the cell's config on each UL
/// prepare; oran does not include cuphydriver `ulpi_profile.hpp`.
struct UlpiCPlaneConfig final {
    std::uint8_t flags{ULPI_CPLANE_FLAGS_DISABLED}; //!< 0 = legacy ST1 PUSCH; 1 = ULPI-A
    std::vector<UlpiEaxcGroupConfig>
            rx_eaxc_id_groups; //!< YAML capacity pool; FAPI chooses how many groups a slot uses
    std::uint8_t ueid_layer_bits_configured{}; //!< L: low L bits of ueId are the layer index
    std::uint16_t max_num_ues_supported{};     //!< O-RU advertised UE capacity
    // No compression fields: the ST5 radio header always announces 9-bit BFP
    // (ULPI_UDCOMP_IQ_WIDTH), and the ULPI profile parser accepts only that format.

    [[nodiscard]] constexpr bool enabled() const noexcept {
        return flags != ULPI_CPLANE_FLAGS_DISABLED;
    }
};

/// Phase-1 SE24 constants (CUS 7.7.24). Not taken from FAPI.
inline constexpr std::uint8_t ULPI_SE24_UE_ID_RESET = 1;
inline constexpr std::uint8_t ULPI_SE24_CDM_WITHOUT_DATA = 2;

/// SCF FAPI `dmrs_config_type`: 0 = Type 1 (Phase-1 ULPI-A). Type 2 is rejected.
inline constexpr std::uint8_t ULPI_DMRS_CONFIG_TYPE_1 = 0;

/// Default L when the profile has not set `ueid_layer_bits_configured` (tests).
/// Keep in lockstep with cuphydriver `ULPI_DEFAULT_UEID_LAYER_BITS`.
inline constexpr std::uint8_t ULPI_DEFAULT_UEID_LAYER_BITS = 2;

/// 15-bit ST5 ueId width. Keep in lockstep with cuphydriver `MAX_ULPI_UEID_BITS`.
inline constexpr std::uint8_t ULPI_UEID_BITS = 15;

/**
 * Allocate the ULPI-A *base* ueId for a scheduled PUSCH UE (D1 / D2).
 *
 * Stores `(ue_index << L)` with the low L bits zero. Per-layer ST5/SE10 ids are
 * `base | layer`. Keep in lockstep with cuphydriver `try_allocate_ulpi_base_ue_id`
 * (oran must not include `ulpi_profile.hpp`).
 *
 * @param[in] ue_index              Ordinal of the UE among the slot's ULPI-A PUSCH UEs
 * @param[in] layer_bits_configured L, the low ueId bits holding the layer index; 0 selects
 *                                  ULPI_DEFAULT_UEID_LAYER_BITS
 * @param[in] max_num_ues_supported O-RU UE capacity; 0 means unlimited
 * @return The base ueId, or std::nullopt when L is not below ULPI_UEID_BITS, ue_index is at
 *         or above max_num_ues_supported, or the base's layer span would exceed ULPI_UEID_MAX
 */
[[nodiscard]] std::optional<std::uint16_t> try_allocate_ulpi_base_ue_id(
        std::uint16_t ue_index,
        std::uint8_t layer_bits_configured,
        std::uint16_t max_num_ues_supported) noexcept;

/// Phase-1 ST5 udCompHdr: 9-bit block floating point (D14).
inline constexpr std::uint8_t ULPI_UDCOMP_IQ_WIDTH = 9;

/// One scheduled layer in an ULPI-A user group.
struct UlpiLayerEntry final {
    std::uint16_t ue_id{};           //!< 15-bit ST5/SE10 ueId for this layer
    std::uint8_t port_list_index{};  //!< 1-based SE10 portListIndex (1 = representative)
    std::uint8_t dmrs_port_number{}; //!< SE24 dmrsPortNumber for this layer
    [[nodiscard]] auto operator<=>(const UlpiLayerEntry &) const = default;
};

/// Fixed-size per-section ULPI-A layer table. Not an owning container: the section
/// pool is preallocated and must not heap-allocate per slot.
struct UlpiLayerTable final {
    std::uint8_t num_layers{};
    std::array<UlpiLayerEntry, MAX_ULPI_LAYERS> layers{};
    [[nodiscard]] auto operator<=>(const UlpiLayerTable &) const = default;
};

/// SE24 fields shared by every entry in the table (lead entryType 2). Continuations
/// copy port number only. Phase-1 constants (dType, lambda, numUeSym, ...) are applied
/// inside populate, not carried here.
struct UlpiExt24Config final {
    std::uint16_t dmrs_symbol_mask{}; //!< FAPI ul_dmrs_sym_pos (14 bits)
    std::uint16_t scrambling{};       //!< FAPI ul_dmrs_scrambling_id
    std::uint8_t nscid{};             //!< FAPI scid (0 or 1)
    std::uint16_t first_prb{};        //!< Inclusive start of this section's PRB range
    std::uint16_t last_prb{};         //!< Inclusive end of this section's PRB range
    [[nodiscard]] auto operator<=>(const UlpiExt24Config &) const = default;
};

/// @return Unpadded SE10 size including `oran_cmsg_ext_hdr`. SE10 needs num_layers >= 2; the
///         member count is clamped at zero so a smaller value cannot underflow.
[[nodiscard]] constexpr std::size_t se10_unpadded_bytes(std::uint8_t num_layers) noexcept {
    const std::size_t members = (num_layers > 1U) ? static_cast<std::size_t>(num_layers) - 1U : 0U;
    return sizeof(oran_cmsg_ext_hdr) + sizeof(oran_cmsg_sect_ext_type_10) +
           sizeof(oran_cmsg_sect_ext_type_10_bgt11) +
           (sizeof(oran_cmsg_sect_ext_type_10_bgt11_member) * members);
}

/// @return Unpadded SE24 size including `oran_cmsg_ext_hdr`. SE24 needs num_layers >= 1; the
///         continuation count is clamped at zero so num_layers 0 cannot underflow.
[[nodiscard]] constexpr std::size_t se24_unpadded_bytes(std::uint8_t num_layers) noexcept {
    const std::size_t continuations =
            (num_layers > 1U) ? static_cast<std::size_t>(num_layers) - 1U : 0U;
    return sizeof(oran_cmsg_ext_hdr) + sizeof(oran_cmsg_sect_ext_type_24) +
           sizeof(oran_cmsg_sect_ext_type_24_entry_type_2) +
           (sizeof(oran_cmsg_sect_ext_type_24_entry_type_0_1) * continuations);
}

/// @return Extension byte length padded to a 4-byte boundary (CUS extLen units).
[[nodiscard]] constexpr std::size_t padded_extension_bytes(std::size_t unpadded) noexcept {
    return ((unpadded + 3U) / 4U) * 4U;
}

/// @return CUS extLen: padded size in 32-bit words, including the extension header byte.
[[nodiscard]] constexpr std::uint8_t extension_ext_len(std::size_t unpadded) noexcept {
    return static_cast<std::uint8_t>(padded_extension_bytes(unpadded) / 4U);
}

/// Serialized SE10 body (after `oran_cmsg_ext_hdr`). Layout is the oran.hpp structs
/// memcpy'd in order, then zero-padded so header+body is 4-byte aligned.
struct UlpiExt10Wire final {
    static constexpr std::size_t MAX_SIZE = padded_extension_bytes(se10_unpadded_bytes(
                                                    static_cast<std::uint8_t>(MAX_ULPI_LAYERS))) -
                                            sizeof(oran_cmsg_ext_hdr);

    std::uint8_t size{}; //!< Bytes to memcpy after ext10_hdr, including padding
    std::array<std::uint8_t, MAX_SIZE> data{};
};

/// Serialized SE24 body (after `oran_cmsg_ext_hdr`). Same packing rule as UlpiExt10Wire.
struct UlpiExt24Wire final {
    static constexpr std::size_t MAX_SIZE = padded_extension_bytes(se24_unpadded_bytes(
                                                    static_cast<std::uint8_t>(MAX_ULPI_LAYERS))) -
                                            sizeof(oran_cmsg_ext_hdr);

    std::uint8_t size{}; //!< Bytes to memcpy after ext24_hdr, including padding
    std::array<std::uint8_t, MAX_SIZE> data{};
};

static_assert(
        UlpiExt10Wire::MAX_SIZE >= 1U && UlpiExt24Wire::MAX_SIZE >= 1U,
        "ULPI extension wire buffers must hold at least extLen");

/// ST5 chain: SE10 (if present) then SE24. SE10 is omitted for a single-layer group.
/// @param[out] ext10_hdr SE10 header; zeroed when has_se10 is false
/// @param[out] ext24_hdr SE24 header, always the last extension (ef = 0)
/// @param[in]  has_se10  Whether the section carries SE10 (two or more layers)
void configure_ulpi_ext_headers(
        oran_cmsg_ext_hdr &ext10_hdr, oran_cmsg_ext_hdr &ext24_hdr, bool has_se10) noexcept;

/// Pack SE10 (beamGroupType 11b) from a scheduled layer table. Requires at least two layers.
/// @param[out] out    Serialized SE10 body; cleared on error
/// @param[in]  layers Scheduled layers, 2..MAX_ULPI_LAYERS, with valid port-list indices,
///                    ueIds and DMRS ports
/// @return Nothing on success; OranErrc::Ext10BuildFailed if the layer table is invalid or
///         the body does not fit
[[nodiscard]] tl::expected<void, std::error_code>
populate_se10(UlpiExt10Wire &out, const UlpiLayerTable &layers) noexcept;

/// Pack SE24: lead entryType 2, then entryType 1 continuations. Always emitted on ULPI-A.
/// @param[out] out    Serialized SE24 body; cleared on error
/// @param[in]  layers Scheduled layers, 1..MAX_ULPI_LAYERS
/// @param[in]  config DMRS symbol mask, scrambling, nscid and the section's PRB range
/// @return Nothing on success; OranErrc::Ext24BuildFailed if the layer table or config is
///         invalid (nscid > 1, mask above 14 bits, PRB above 511 or first > last) or the body
///         does not fit
[[nodiscard]] tl::expected<void, std::error_code> populate_se24(
        UlpiExt24Wire &out, const UlpiLayerTable &layers, const UlpiExt24Config &config) noexcept;

} // namespace aerial::oran

#endif // AERIAL_ORAN_ULPI_EXT_UTILS_HPP
