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

/**
 * @file ulpi_profile.hpp
 * ULPI-A (DMRS-BF-EQ) PUSCH profile types, limits, and per-cell runtime state.
 *
 * Types live here so cell_mplane_info and Cell can carry the resolved per-cell ULPI state without
 * the driver including cuphycontroller headers. The YAML reader stays in ulpi_profile_parse.hpp.
 *
 * Held here rather than in the aerial-framework ORAN library because the YAML parser must
 * bound-check a configured profile, and cuphycontroller cannot depend on aerial-framework, which
 * is gated on AERIAL_FRAMEWORK_AVAILABLE. The framework-side copies static_assert against these.
 */

#ifndef ULPI_PROFILE_H
#define ULPI_PROFILE_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

////////////////////////////////////////////////////////////////////////////////////////////////////////
//// ULPI-A (DMRS-BF-EQ) limits - Section Type 5 uplink C-plane
////////////////////////////////////////////////////////////////////////////////////////////////////////
static constexpr uint32_t MAX_ULPI_EAXC_GROUPS = 4;            ///< Maximum rx-eaxc-id-group entries in a profile
static constexpr uint32_t MAX_ULPI_LAYERS = 8;                 ///< Maximum UE layers per group; bounds the SE10 port list
static constexpr uint32_t MAX_ULPI_UEID_BITS = 15;             ///< Width of the ST5 ueId wire field
static constexpr uint16_t ULPI_UEID_NON_UE_SENTINEL = 0x7FFF;  ///< Reserved by IF-7 as the non-UE ST10 report identifier
/// Default L when `ueid_layer_bits_configured` is 0. Keep in lockstep with oran `ULPI_DEFAULT_UEID_LAYER_BITS`.
inline constexpr uint8_t  ULPI_DEFAULT_UEID_LAYER_BITS = 2;
static constexpr uint8_t  MAX_ULPI_IQ_BITWIDTH = 16;           ///< Equalized IQ width ceiling; udCompHdr encodes it in 4 bits with 0 meaning 16

// The equalized U-plane compression methods a profile may request, as the integer encoding used by
// the sibling dl_iq_data_fmt / ul_iq_data_fmt comp_meth keys. Held numerically so this header stays
// independent of aerial-fh; yamlparser.cpp static_asserts them against
// aerial_fh::UserDataCompressionMethod, which is the single point where both are visible.
static constexpr uint8_t ULPI_COMP_METH_NO_COMPRESSION = 0;
static constexpr uint8_t ULPI_COMP_METH_BLOCK_FLOATING_POINT = 1;
static constexpr uint8_t ULPI_COMP_METH_MODULATION_COMPRESSION = 4;

/// The only equalized U-plane format the ULPI-A C-plane can announce today: the oran ST5 radio
/// header always writes 9-bit BFP (aerial::oran::ULPI_UDCOMP_IQ_WIDTH), while the order kernel
/// decodes with the profile's own values. The profile parser accepts only this format so the
/// two cannot disagree. framework_cplane_service.cpp static_asserts it against oran.
inline constexpr uint8_t ULPI_CPLANE_COMP_METH  = ULPI_COMP_METH_BLOCK_FLOATING_POINT;
inline constexpr uint8_t ULPI_CPLANE_IQ_BITWIDTH = 9;

////////////////////////////////////////////////////////////////////////////////////////////////////////
//// ULPI-A uplink C-plane from the O-RU - Section Type 9 (post-EQ SINR) and Section Type 10 (RRM)
////////////////////////////////////////////////////////////////////////////////////////////////////////
/// The only SINR report format the O-DU decodes: uncompressed 16-bit values with no sinr-block-size,
/// one value per PRB, one report per allocation. The profile parser accepts only these values.
inline constexpr uint8_t  ULPI_SINR_COMPRESSION_METHOD = ULPI_COMP_METH_NO_COMPRESSION;  ///< sinr-compression-method
inline constexpr uint8_t  ULPI_SINR_BITWIDTH           = 16;   ///< sinr-bitwidth
inline constexpr uint8_t  ULPI_SINR_PER_PRB            = 1;    ///< sinr-per-prb
/// sinr-slot-mask: bit m starts a SINR report period at symbol S+m, counted from the allocation's
/// first symbol S. 0x1 gives one report for the whole allocation.
inline constexpr uint16_t ULPI_SINR_SLOT_MASK          = 0x1;

/// RRM measurements of Section Type 10, the PUSCH DMRS reports that the O-DU uses. Named after the
/// M-plane enumeration values (MEAS-UE-TAE and so on); each value is the measTypeId of that report.
enum class ulpi_rrm_meas : uint8_t
{
    ue_tae         = 1,  ///< MEAS-UE-TAE: UE timing advance error
    ue_layer_power = 2,  ///< MEAS-UE-LAYER-POWER: UE signal power per layer
    ue_freq_offset = 3,  ///< MEAS-UE-FREQ-OFFSET: UE frequency offset
};

/// The RRM measurements that every ULPI-A profile enables, in measTypeId order. ULPI-A always runs
/// with Section Type 9 and 10; the profile has no switch for them.
inline constexpr std::array<ulpi_rrm_meas, 3> ULPI_RRM_MEAS_ALL{{
    ulpi_rrm_meas::ue_tae, ulpi_rrm_meas::ue_layer_power, ulpi_rrm_meas::ue_freq_offset}};

/**
 * L, the ueId layer bits, from the profile's ueid-layer-bits-configured: 0 selects the default.
 *
 * @param[in] configured The profile's value.
 * @return Must be checked. The L that the O-DU uses for ueId.
 */
[[nodiscard]] constexpr uint8_t resolve_ulpi_ueid_layer_bits(const uint8_t configured) noexcept
{
    return (configured != 0U) ? configured : ULPI_DEFAULT_UEID_LAYER_BITS;
}

/// Per-cell YAML sentinel: omit ulpi_profile or set this name for legacy PUSCH (ulpi_flags = 0).
static constexpr char ULPI_PROFILE_DISABLED[] = "ulpi_disabled";

static constexpr uint8_t ULPI_FLAGS_DISABLED = 0;  ///< Legacy ST1 PUSCH
static constexpr uint8_t ULPI_FLAGS_ENABLED  = 1;  ///< ULPI-A path (ST5 + SE10 + SE24 C-plane)

/**
 * One statically provisioned ULPI-A eAxC group.
 *
 * M-plane counterpart: o-ran-uplane-conf rx-eaxc-id-group. The SE10 port list is the ordered
 * sequence [representative, members...], and portListIndex is the 1-based position within it, so
 * index 1 always denotes the representative and 0 is Reserved. Per M-plane the configured member
 * list excludes the representative; the parser rejects a group that repeats it.
 */
struct ulpi_eaxc_group
{
    uint16_t              representative_rx_eaxc_id{};  ///< List key; port-list entry 1; carried in the eCPRI header
    std::vector<uint16_t> member_rx_eaxc_id{};          ///< Remaining port-list entries, in order, excluding the representative

    /**
     * Port-list size: the representative plus its members, the group's layer capacity.
     *
     * @return Must be checked. The number of entries the SE10 port list will carry.
     */
    [[nodiscard]] std::size_t port_list_size() const noexcept { return member_rx_eaxc_id.size() + 1U; }
};

/**
 * Resolved ULPI-A parameter set.
 *
 * Every member is set by the parser, so the defaults here are placeholders rather than fallbacks; a
 * seeded default would only mask a key the parser failed to read.
 */
struct ulpi_profile_config
{
    std::string name{};                                  ///< Profile name, referenced by a cell's ulpi_profile key

    std::vector<ulpi_eaxc_group> rx_eaxc_id_groups{};    ///< eAxC grouping; at most MAX_ULPI_EAXC_GROUPS entries

    uint8_t  ueid_layer_bits_configured{};               ///< L: the low L bits of ueId hold the layer index
    uint16_t max_num_ues_supported{};                    ///< O-RU advertised UE capacity; bounds the UE index

    std::string equalization_data_scaling{};             ///< SF1/SF2 selector, e.g. SCALING-F-1
    float       eq_scale_offset_config{};                ///< Target value; the O-RU reports eq-scale-offset-used
    float       sinr_reference_level_config{};           ///< Target value; the O-RU reports sinr-reference-level-used

    /// Equalized U-plane format, kept separate from the cell's ul_iq_data_fmt; feeds udCompHdr.
    /// Integer-encoded per ULPI_COMP_METH_*, matching aerial_fh::UserDataCompressionMethod.
    uint8_t compression_method{};
    uint8_t iq_bitwidth{};                               ///< Equalized IQ width; replaces the deprecated M-plane 'bitwidth'

    uint64_t ta4_min_ns_ulpia{};                         ///< Ta4_up window minimum: U-plane + ST9
    uint64_t ta4_max_ns_ulpia{};                         ///< Ta4_up window maximum
    uint64_t ta4_min_ns_ulpia_2g{};                      ///< Ta4_2g window minimum: ST10 collect
    uint64_t ta4_max_ns_ulpia_2g{};                      ///< Ta4_2g window maximum
    uint64_t ul_order_kernel_launch_ulpia_ns{};          ///< Order kernel pre-fire offset (ns): kernel launches at T0 + this value, before U-plane completes

    bool     sinr_reporting_enabled{};                   ///< The O-RU sends post-EQ SINR in Section Type 9; always set for ULPI-A (no profile key)
    uint8_t  sinr_compression_method{};                  ///< SINR data format, encoded like compression_method (ULPI_COMP_METH_*)
    uint8_t  sinr_bitwidth{};                            ///< sinrValue width in bits
    uint8_t  sinr_per_prb{};                             ///< SINR values per PRB in Section Type 9
    uint16_t sinr_slot_mask{};                           ///< Bit m starts a SINR report period at symbol S+m (S: first allocated symbol)
    std::vector<ulpi_rrm_meas> rrm_meas_enabled{};       ///< Reports the O-RU sends in Section Type 10; always ULPI_RRM_MEAS_ALL for ULPI-A (no profile key)

    /**
     * Whether the O-RU sends uplink C-plane messages on the ULPI-A eAxCs: Section Type 9 (SINR)
     * or Section Type 10 (RRM measurements).
     *
     * @return Must be checked. True when the O-DU must receive eCPRI real-time control messages
     *         on the ULPI-A eAxCs.
     */
    [[nodiscard]] bool oru_sends_uplink_cplane() const noexcept
    {
        return sinr_reporting_enabled || !rrm_meas_enabled.empty();
    }
};

/**
 * Per-cell ULPI runtime state derived from the YAML ulpi_profile name.
 *
 * ulpi_flags is 1 only when ulpi_profile holds a resolved entry. Disabled cells keep flags 0 and
 * an empty optional so the two cannot disagree.
 */
struct ulpi_cell_state
{
    uint8_t                            ulpi_flags{ULPI_FLAGS_DISABLED};
    std::optional<ulpi_profile_config> ulpi_profile{};
};

/**
 * Allocate the ULPI-A *base* ueId for a scheduled PUSCH UE (D1 / D2).
 *
 * Stores `(ue_index << L)` with the low L bits zero. Per-layer ST5/SE10 ids are
 * `base | layer`. `L` is @p layer_bits_configured, or
 * @ref ULPI_DEFAULT_UEID_LAYER_BITS when that is 0.
 *
 * Keep the formula in lockstep with `aerial::oran::try_allocate_ulpi_base_ue_id`
 * in `cuPHY-CP/oran/lib/include/oran/ulpi_ext_utils.hpp` (oran must not include
 * this header).
 *
 * @return The 15-bit base id, or nullopt when L is too wide, @p ue_index
 *         exceeds @p max_num_ues_supported (when that is non-zero), the shifted
 *         value exceeds 15 bits, or the result is the IF-7 non-UE sentinel.
 */
[[nodiscard]] inline std::optional<uint16_t>
try_allocate_ulpi_base_ue_id(const uint16_t ue_index,
                             const uint8_t  layer_bits_configured,
                             const uint16_t max_num_ues_supported) noexcept
{
    const uint8_t layer_bits = (layer_bits_configured != 0U)
                                   ? layer_bits_configured
                                   : ULPI_DEFAULT_UEID_LAYER_BITS;
    if (layer_bits >= MAX_ULPI_UEID_BITS) {
        return std::nullopt;
    }
    if (max_num_ues_supported != 0U && ue_index >= max_num_ues_supported) {
        return std::nullopt;
    }
    const auto shifted = static_cast<uint32_t>(ue_index) << layer_bits;
    // Reject any base whose largest layer suffix would reach the sentinel: callers derive
    // per-layer ids as `base | layer`, so the whole `[base, base | max_suffix]` span must stay
    // within ULPI_UEID_MAX. Kept textually identical to
    // aerial::oran::try_allocate_ulpi_base_ue_id, which this must stay in lockstep with.
    static constexpr uint16_t ULPI_UEID_MAX_VALUE = 0x7FFE;
    const uint32_t max_layer_suffix = (uint32_t{1} << layer_bits) - 1U;
    if (shifted > static_cast<uint32_t>(ULPI_UEID_MAX_VALUE) - max_layer_suffix) {
        return std::nullopt;
    }
    return static_cast<uint16_t>(shifted);
}


#endif // ULPI_PROFILE_H
