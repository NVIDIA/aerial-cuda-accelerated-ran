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
 * @file ulpi_a.hpp
 * ULPI-A (DMRS-BF-EQ) helpers for the RU emulator: SE10/SE24 decode, O-DU contract
 * validation, association state, and the ST9 (SINR) and ST10 (RRM measurement) report builders.
 *
 * Gated by per-cell ulpi_profile (ulpi_disabled = off). Keeps decode/validate free of DPDK so unit
 * tests can exercise the O-DU contract without spinning up the full emulator.
 */

#ifndef RU_EMULATOR_ULPI_A_HPP
#define RU_EMULATOR_ULPI_A_HPP

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "aerial-fh-driver/oran.hpp"

////////////////////////////////////////////////////////////////////////////////////////////////////////
//// Limits (aligned with cuphycontroller ulpi_profile_parse.hpp)
////////////////////////////////////////////////////////////////////////////////////////////////////////
inline constexpr uint32_t RU_MAX_ULPI_EAXC_GROUPS = 4;
inline constexpr uint32_t RU_MAX_ULPI_LAYERS      = 8;
inline constexpr uint32_t RU_MAX_ULPI_UEID_BITS   = 15;
inline constexpr uint16_t RU_ULPI_UEID_NON_UE     = 0x7FFF;
inline constexpr uint8_t  RU_ULPI_SE25           = 25;
inline constexpr uint8_t  RU_ULPI_SE26           = 26;
inline constexpr uint8_t  RU_ULPI_SE27           = 27;
inline constexpr uint8_t  RU_ULPI_SE28           = 28;

inline constexpr uint8_t  RU_ULPI_DEFAULT_UEID_LAYER_BITS        = 2;
inline constexpr uint16_t RU_ULPI_DEFAULT_MAX_NUM_UES_SUPPORTED  = 32;
inline constexpr std::size_t RU_ULPI_RE_PER_PRB                  = 12;

/**
 * ST10 measurement reports that a cell sends: the profile's RRM measurements (with ULPI-A always TAE,
 * layer power and frequency offset). The RU emulator sends them in measTypeId order.
 */
struct ulpi_st10_reports final
{
    bool ue_tae{};          //!< MEAS_UE_TAE: one ueTae per UE
    bool ue_layer_power{};  //!< MEAS_UE_LAYER_POWER: one ueLayerPower per layer
    bool ue_freq_offset{};  //!< MEAS_UE_FREQ_OFFSET: one ueFreqOffset per UE

    /**
     * @return True when the cell sends ST10
     */
    [[nodiscard]] bool any() const noexcept { return ue_tae || ue_layer_power || ue_freq_offset; }

    /**
     * Enable the report with this measTypeId.
     *
     * @param[in] meas_type_id measTypeId of a UE report (O-RAN CUS Table 7.5.3.58-1)
     * @return False when the RU emulator does not send that report
     */
    [[nodiscard]] bool add(uint8_t meas_type_id) noexcept
    {
        switch(meas_type_id)
        {
        case ORAN_CMSG_MEAS_TYPE_UE_TAE: ue_tae = true; return true;
        case ORAN_CMSG_MEAS_TYPE_UE_LAYER_POWER: ue_layer_power = true; return true;
        case ORAN_CMSG_MEAS_TYPE_UE_FREQ_OFFSET: ue_freq_offset = true; return true;
        default: return false;
        }
    }

    /**
     * Add the reports of another set, for the emulator-wide union of the cells.
     *
     * @param[in] other Reports to add
     */
    void include(const ulpi_st10_reports& other) noexcept
    {
        ue_tae         = ue_tae || other.ue_tae;
        ue_layer_power = ue_layer_power || other.ue_layer_power;
        ue_freq_offset = ue_freq_offset || other.ue_freq_offset;
    }
};

/**
 * One statically provisioned ULPI-A eAxC group on the RU emulator.
 * Port list is [representative, members...]; portListIndex is 1-based.
 */
class ru_ulpi_eaxc_group final
{
public:
    ru_ulpi_eaxc_group() = default;

    /**
     * Build a group from its configured port list.
     *
     * @param[in] representative Representative RX eAxC ID (port list index 1)
     * @param[in] members        Remaining port-list member RX eAxC IDs, in port-list order
     */
    ru_ulpi_eaxc_group(uint16_t representative, std::vector<uint16_t> members)
        : representative_rx_eaxc_id_{representative}, member_rx_eaxc_id_{std::move(members)}
    {
    }

    /**
     * Representative RX eAxC ID.
     *
     * @return eAxC ID at port list index 1
     */
    [[nodiscard]] uint16_t representative() const noexcept
    {
        return representative_rx_eaxc_id_;
    }

    /**
     * Port-list members after the representative.
     *
     * @return Member RX eAxC IDs, in port-list order
     */
    [[nodiscard]] const std::vector<uint16_t>& members() const noexcept
    {
        return member_rx_eaxc_id_;
    }

    /**
     * Port-list length including the representative.
     *
     * @return Number of ports (members + 1).
     */
    [[nodiscard]] std::size_t port_list_size() const noexcept
    {
        return member_rx_eaxc_id_.size() + 1U;
    }

    /**
     * Resolve a 1-based portListIndex to an eAxC ID.
     *
     * @param[in] one_based_index 1-based index into the configured port list
     * @return Resolved eAxC ID, or 0xFFFF when the index is out of range
     */
    [[nodiscard]] uint16_t port_at(uint8_t one_based_index) const noexcept
    {
        if(one_based_index == 0 || one_based_index > port_list_size())
        {
            return 0xFFFF;
        }
        if(one_based_index == 1)
        {
            return representative_rx_eaxc_id_;
        }
        return member_rx_eaxc_id_[static_cast<std::size_t>(one_based_index) - 2U];
    }

private:
    uint16_t              representative_rx_eaxc_id_{};  //!< Representative RX eAxC ID (port list index 1)
    std::vector<uint16_t> member_rx_eaxc_id_;          //!< Remaining port-list member RX eAxC IDs
};

/**
 * RU-side ULPI-A profile (subset of the DU ulpi_profile_config used at runtime).
 */
struct ru_ulpi_a_config final
{
    int enabled{0};  //!< Feature gate (0=off)

    std::vector<ru_ulpi_eaxc_group> rx_eaxc_id_groups;  //!< Configured RX eAxC groups

    uint8_t  ueid_layer_bits_configured{RU_ULPI_DEFAULT_UEID_LAYER_BITS}; //!< L: low L bits of ueId = layer index
    uint16_t max_num_ues_supported{RU_ULPI_DEFAULT_MAX_NUM_UES_SUPPORTED}; //!< Maximum UE indices supported by this profile

    // Ta4 timing offsets (ns). Model RU DMRS-CE/BF/EQ latency vs baseline PUSCH.
    uint64_t ta4_min_ns_ulpia{823000};     //!< Ta4_up window min: U-plane + ST9
    uint64_t ta4_max_ns_ulpia{1240000};    //!< Ta4_up window max
    uint64_t ta4_min_ns_ulpia_2g{571000};  //!< Ta4_2g window min: ST10
    uint64_t ta4_max_ns_ulpia_2g{1440000}; //!< Ta4_2g window max

    // ST9, from the profile. The profile parser accepts one SINR format only: one uncompressed 16-bit
    // value per PRB and one report per allocation.
    bool  sinr_reporting_enabled{false};  //!< Send ST9 for every layer (always set with ULPI-A)
    float sinr_reference_level_db{};      //!< sinr-reference-level-config (dB): the RU uses it as sinr-reference-level-used

    // ST10, from the profile (with ULPI-A always the three UE reports). Empty means no ST10.
    ulpi_st10_reports st10_reports{};  //!< Reports sent for every UE

    // Port-reduced DMRS forwarding (Phase 1 = TRUE): keep all UL U-Plane symbols
    // uniform by forwarding port-reduced DMRS REs from the TV; O-DU ignores them.
    int port_reduced_dmrs_forwarding{1};  //!< 1 = forward port-reduced DMRS REs from the TV
};

/**
 * Decoded SE10 beamGroupType 11b member (or the representative carried in ST5).
 */
struct ulpi_se10_member final
{
    uint16_t ue_id{};            //!< 15-bit beamIdOrUeId / ST5 ueId
    uint8_t  port_list_index{};  //!< 1-based index into the configured port list
    uint16_t eaxc_id{};          //!< Resolved eAxC ID
    uint16_t ue_index{};         //!< UE index (MSBs of ueId)
    uint8_t  layer{};            //!< Layer index (LSBs of ueId)
};

/**
 * Decoded SE10 body for beamGroupType 11b.
 */
struct ulpi_se10_decoded final
{
    uint8_t beam_group_type{};            //!< SE10 beamGroupType field
    uint8_t num_portc{};                  //!< 0 encodes 64; Phase 1 expects group layer count
    uint8_t first_port_list_index{};      //!< 1-based portListIndex of the representative
    std::vector<ulpi_se10_member> members;  //!< Includes representative as members[0]
    bool valid{false};                    //!< True when decode succeeded
};

/**
 * One SE24 body entry (entryType 0/1/2/3).
 */
struct ulpi_se24_entry final
{
    uint8_t  entry_type{};         //!< SE24 entryType (0/1/2/3)
    uint8_t  dmrs_port_number{};   //!< DMRS port number
    uint8_t  ue_id_reset{};        //!< 1 when this entry starts a new UE mapping
    uint8_t  pos_meas{};           //!< Position-measurement flag (Phase 1 must be 0)
    uint16_t dmrs_symbol_mask{};   //!< Bitmask of DMRS OFDM symbols
    uint16_t scrambling{};         //!< DMRS scrambling identity
    uint8_t  nscid{};              //!< nSCID
    uint8_t  d_type{};             //!< entryType 2
    uint8_t  cdm_without_data{};   //!< entryType 2
    uint8_t  lambda{};             //!< entryType 2
    uint8_t  low_papr_type{};      //!< entryType 3
    uint8_t  hopping_mode{};       //!< entryType 3
    uint16_t first_prb{};          //!< First PRB of the allocation
    uint16_t last_prb{};           //!< Last PRB of the allocation
    uint8_t  num_ue_sym{};         //!< Number of OFDM symbols for the UE
};

/**
 * Decoded SE24 header + ordered entries.
 */
struct ulpi_se24_decoded final
{
    uint8_t user_group_size{};               //!< SE24 userGroupSize (Phase 1 expects 0)
    uint8_t user_group_id{};                 //!< SE24 userGroupId (Phase 1 expects 0)
    uint8_t a_ipn_per_sym{};                 //!< Per-symbol IPN measurement flag (Phase 1 must be 0)
    uint8_t ant_dmrs_snr{};                  //!< Antenna DMRS SNR measurement flag (Phase 1 must be 0)
    std::vector<ulpi_se24_entry> entries;  //!< Ordered SE24 entries (lead + continuations)
    bool valid{false};                       //!< True when decode succeeded
};

/**
 * Per-layer association between a received ST5+SE10+SE24 and the equalized
 * U-Plane / ST9 / ST10 that the RU will emit.
 */
struct ulpi_layer_assoc final
{
    uint16_t section_id{};        //!< C-Plane sectionId
    uint16_t start_prbc{};        //!< Allocation start PRB
    uint16_t num_prbc{};          //!< Allocation PRB count
    uint8_t  start_sym{};         //!< Allocation start OFDM symbol
    uint8_t  num_symbol{};        //!< Allocation symbol count
    uint8_t  rb{};                //!< rb (resource-block) indicator from ST5
    uint8_t  sym_inc{};           //!< Symbol increment from ST5

    uint16_t ue_id{};             //!< 15-bit ueId
    uint16_t ue_index{};          //!< UE index decoded from ueId
    uint8_t  layer{};             //!< Layer index decoded from ueId
    uint16_t eaxc_id{};           //!< Resolved RX eAxC ID for this layer
    uint8_t  port_list_index{};   //!< 1-based portListIndex

    uint16_t dmrs_symbol_mask{};  //!< DMRS symbol bitmask from SE24
    uint16_t scrambling{};        //!< DMRS scrambling identity from SE24
    uint8_t  nscid{};             //!< nSCID from SE24
    uint8_t  dmrs_port_number{};  //!< DMRS port number from SE24
    uint8_t  cdm_without_data{};  //!< CDM-without-data from SE24 entryType 2/3
    uint8_t  entry_type{};        //!< SE24 entryType that supplied this layer
    uint8_t  transform_precoding{};  //!< 1 when entryType==3

    int      tv_index{-1};        //!< Matched TV index, or -1 if unmatched
    int      pdu_index{-1};       //!< Index of the matched PUSCH PDU in the TV's pdu_infos, or -1 if unmatched
    bool     matched{false};      //!< True after a successful TV match
};

/**
 * Association state for one ST5 user-group section on the representative eAxC.
 */
struct ulpi_user_group_assoc final
{
    struct fssId final
    {
        uint8_t frameId{};     //!< Frame identifier
        uint8_t subframeId{};  //!< Subframe identifier
        uint8_t slotId{};      //!< Slot identifier
    } fss{};                   //!< Frame/subframe/slot of the ST5 section

    uint16_t representative_eaxc{};           //!< Representative RX eAxC ID
    uint16_t section_id{};                    //!< ST5 sectionId
    uint8_t  filter_index{};                  //!< filterIndex of the ST5 message; ST9 copies it
    ulpi_se10_decoded se10{};                 //!< Decoded SE10 for this section
    ulpi_se24_decoded se24{};                 //!< Decoded SE24 for this section
    std::vector<ulpi_layer_assoc> layers;   //!< Per-layer association records

    /**
     * @param[in] layer_index Index into layers
     * @return True when no earlier layer of the section belongs to the same UE
     */
    [[nodiscard]] bool is_first_layer_of_ue(std::size_t layer_index) const noexcept
    {
        if(layer_index >= layers.size())
        {
            return false;
        }
        const uint16_t ue_index = layers[layer_index].ue_index;
        return std::none_of(layers.begin(), layers.begin() + static_cast<std::ptrdiff_t>(layer_index),
                            [ue_index](const ulpi_layer_assoc& l) { return l.ue_index == ue_index; });
    }

    /**
     * @param[in] ue_index UE index, as decoded from the ueId
     * @return Number of layers of that UE in the section
     */
    [[nodiscard]] std::size_t num_layers_of_ue(uint16_t ue_index) const noexcept
    {
        return static_cast<std::size_t>(std::count_if(
            layers.begin(), layers.end(), [ue_index](const ulpi_layer_assoc& l) { return l.ue_index == ue_index; }));
    }
};

/**
 * Diagnostic counters for ULPI-A parse / contract / association failures.
 */
struct ulpi_a_diag_counters final
{
    uint64_t missing_se10{};               //!< ST5 missing required SE10
    uint64_t malformed_se10{};             //!< SE10 body failed decode
    uint64_t missing_se24{};               //!< ST5 missing required SE24
    uint64_t malformed_se24{};             //!< SE24 body failed decode
    uint64_t unsupported_extension{};      //!< Rejected SE25–SE28 or unknown extension
    uint64_t invalid_entry_type{};         //!< SE24 entryType not allowed in Phase 1
    uint64_t invalid_port_list_index{};    //!< portListIndex out of range
    uint64_t invalid_member_eaxc{};        //!< Resolved member eAxC not in the port list
    uint64_t bad_ue_layer_mapping{};       //!< ueId layer bits inconsistent with the group
    uint64_t invalid_payload_shape{};      //!< SE10/SE24 length or field packing invalid
    uint64_t association_miss{};           //!< Layer failed to associate with a TV
    uint64_t timing_miss{};                //!< Ta4 / TX-offset window miss
    uint64_t rejected_se25_28{};           //!< Count of rejected SE25–SE28 extensions
    uint64_t rejected_se24_meas_fields{};  //!< SE24 measurement fields set in Phase 1
    uint64_t st5_accepted{};               //!< ST5 sections that passed the O-DU contract
    // The three counters below are updated on the per-symbol U-plane transmit path, which runs
    // concurrently on one UL core per cell. They are atomic so that path needs no lock: a
    // single RU_Emulator-wide mutex taken per transmitted batch serialises every cell against
    // every other and shows up directly as ULPI-A U-plane drain time growing with cell count.
    // Relaxed ordering is sufficient — these are diagnostics, not synchronisation. Sent ST9
    // messages are counted with the TX timing statistics.
    std::atomic<uint64_t> st9_not_sent;   //!< ST9 messages not sent: no TV SINR, no C-plane flow, or not built
    std::atomic<uint64_t> st10_not_sent;  //!< ST10 messages not sent: no C-plane flow, or not built
    std::atomic<uint64_t> st10_no_tv_values; //!< ST10 messages sent with invalid values: the UE matched no TV PDU
    std::atomic<uint64_t> uplane_emitted; //!< Equalized U-plane sections emitted
};

/**
 * Add the plain (non-atomic) counters of @p src into @p dst.
 *
 * The ST5 decoders count into a caller-local ulpi_a_diag_counters so they can run with no lock
 * held; the caller then merges that copy into the shared counters under the lock that guards
 * them. The atomic counters are owned by the U-plane transmit path and are not touched by the
 * decoders, so they are not merged.
 *
 * @param[in,out] dst Shared counters (caller holds their lock)
 * @param[in]     src Local counters filled by the decoders
 */
inline void ulpi_merge_diag_counters(ulpi_a_diag_counters& dst, const ulpi_a_diag_counters& src)
{
    dst.missing_se10              += src.missing_se10;
    dst.malformed_se10            += src.malformed_se10;
    dst.missing_se24              += src.missing_se24;
    dst.malformed_se24            += src.malformed_se24;
    dst.unsupported_extension     += src.unsupported_extension;
    dst.invalid_entry_type        += src.invalid_entry_type;
    dst.invalid_port_list_index   += src.invalid_port_list_index;
    dst.invalid_member_eaxc       += src.invalid_member_eaxc;
    dst.bad_ue_layer_mapping      += src.bad_ue_layer_mapping;
    dst.invalid_payload_shape     += src.invalid_payload_shape;
    dst.association_miss          += src.association_miss;
    dst.timing_miss               += src.timing_miss;
    dst.rejected_se25_28          += src.rejected_se25_28;
    dst.rejected_se24_meas_fields += src.rejected_se24_meas_fields;
    dst.st5_accepted              += src.st5_accepted;
}

/**
 * Expected PUSCH TV metadata used to cross-check a decoded ULPI layer.
 */
struct ulpi_pusch_tv_layer_expect final
{
    uint16_t ue_index{};             //!< Expected UE index
    uint8_t  layer{};                //!< Expected layer index
    uint16_t start_prb{};            //!< Expected start PRB
    uint16_t num_prb{};              //!< Expected PRB count
    uint8_t  start_sym{};            //!< Expected start OFDM symbol
    uint8_t  num_sym{};              //!< Expected symbol count
    uint16_t dmrs_symbol_mask{};     //!< Expected DMRS symbol bitmask
    uint16_t scrambling{};           //!< Expected DMRS scrambling identity
    uint8_t  nscid{};                //!< Expected nSCID
    uint8_t  cdm_without_data{};     //!< Expected CDM-without-data
    uint8_t  transform_precoding{};  //!< Expected transform-precoding flag
    uint32_t dmrs_ports{};           //!< Expected DMRS port bitmap
    uint16_t section_id{};           //!< Expected C-Plane sectionId when section_id_present
    bool     section_id_present{};   //!< True when the TV supplied a sectionId (including 0)
    int      pdu_index{-1};          //!< Index of the PUSCH PDU in the TV's pdu_infos
};

////////////////////////////////////////////////////////////////////////////////////////////////////////
//// Decode helpers (pure)
////////////////////////////////////////////////////////////////////////////////////////////////////////

/**
 * Split a 15-bit ueId into (ue_index, layer) using L = ueid_layer_bits_configured.
 * ueId layout (7.5.3.10): UE-index in the MSBs, layer in the low L bits.
 *
 * @param[in] ue_id 15-bit ueId
 * @param[in] layer_bits L, number of low bits encoding the layer index
 * @param[out] ue_index UE index taken from the remaining MSBs
 * @param[out] layer Layer index taken from the low L bits
 */
inline void ulpi_decode_ue_id(uint16_t ue_id, uint8_t layer_bits,
                             uint16_t& ue_index, uint8_t& layer) noexcept
{
    const auto layer_mask = static_cast<uint16_t>((1U << layer_bits) - 1U);
    layer    = static_cast<uint8_t>(ue_id & layer_mask);
    ue_index = static_cast<uint16_t>(ue_id >> layer_bits);
}

/**
 * Encode (ue_index, layer) into a 15-bit ueId.
 *
 * @param[in] ue_index UE index placed in the MSBs
 * @param[in] layer Layer index placed in the low L bits
 * @param[in] layer_bits L, number of low bits reserved for the layer index
 * @return Packed 15-bit ueId
 */
[[nodiscard]] inline uint16_t ulpi_encode_ue_id(uint16_t ue_index, uint8_t layer,
                                                uint8_t layer_bits) noexcept
{
    return static_cast<uint16_t>((ue_index << layer_bits) | (layer & ((1U << layer_bits) - 1U)));
}

/**
 * Decode an SE10 extension body starting at @p ext_body (after oran_cmsg_ext_hdr).
 * @p section_ue_id is the ST5 ueId (representative).
 * @p group supplies the port list used to resolve portListIndex -> eAxC.
 *
 * @param[in] ext_body Pointer to the SE10 body (after the extension header)
 * @param[in] ext_body_len Length of @p ext_body in bytes
 * @param[in] section_ue_id ST5 representative ueId
 * @param[in] group Configured eAxC group used to resolve portListIndex
 * @param[in] layer_bits L used to split ueId into (ue_index, layer)
 * @param[out] out Decoded SE10 result
 * @param[in,out] diags Optional diagnostic counters updated on failure
 * @return 0 on success, non-zero on decode failure
 */
[[nodiscard]] int ulpi_decode_se10(const uint8_t* ext_body, size_t ext_body_len,
                                   uint16_t section_ue_id,
                                   const ru_ulpi_eaxc_group& group,
                                   uint8_t layer_bits,
                                   ulpi_se10_decoded& out,
                                   ulpi_a_diag_counters* diags = nullptr);

/**
 * Decode an SE24 extension body starting at @p ext_body (after oran_cmsg_ext_hdr).
 * Rejects measurement fields (posMeas / antDmrsSnr / aIpnPerSym) in Phase 1.
 *
 * @param[in] ext_body Pointer to the SE24 body (after the extension header)
 * @param[in] ext_body_len Length of @p ext_body in bytes
 * @param[out] out Decoded SE24 result
 * @param[in,out] diags Optional diagnostic counters updated on failure
 * @param[in] expected_entries Number of entries the section must carry, normally
 *            se10.members.size(). Anything after that count is extLen alignment padding.
 *            0 means unknown, in which case a trailing zero octet is assumed to be padding
 *            -- which cannot distinguish padding from a continuation entry whose entryType
 *            and dmrsPortNumber are both 0, so callers should supply the count.
 * @return 0 on success, non-zero on decode failure
 */
[[nodiscard]] int ulpi_decode_se24(const uint8_t* ext_body, size_t ext_body_len,
                                   ulpi_se24_decoded& out,
                                   ulpi_a_diag_counters* diags = nullptr,
                                   size_t expected_entries = 0);

/**
 * Validate the O-DU ULPI-A contract for one ST5 section that already carries
 * decoded SE10 + SE24. Returns 0 on success, -1 on contract failure (diags updated).
 *
 * @param[in] section_ue_id ST5 representative ueId
 * @param[in] section_ef ST5 extension-flag (must be set when SE10/SE24 are present)
 * @param[in] se10 Previously decoded SE10
 * @param[in] se24 Previously decoded SE24
 * @param[in] group Configured eAxC group for this representative
 * @param[in] layer_bits L used to split ueId into (ue_index, layer)
 * @param[in,out] diags Optional diagnostic counters updated on failure
 * @return 0 on success, -1 on contract failure
 */
[[nodiscard]] int ulpi_validate_odu_contract(uint16_t section_ue_id,
                                             uint8_t section_ef,
                                             const ulpi_se10_decoded& se10,
                                             const ulpi_se24_decoded& se24,
                                             const ru_ulpi_eaxc_group& group,
                                             uint8_t layer_bits,
                                             ulpi_a_diag_counters* diags = nullptr);

/**
 * Build per-layer association records from validated SE10 + SE24.
 * Ordering: ST5 ueId first, then SE10 member ueIds (SE24 entries follow the same order).
 *
 * @param[in] section_id C-Plane sectionId copied into each layer record
 * @param[in] start_prbc Allocation start PRB
 * @param[in] num_prbc Allocation PRB count
 * @param[in] start_sym Allocation start OFDM symbol
 * @param[in] num_symbol Allocation symbol count
 * @param[in] rb rb indicator from ST5
 * @param[in] sym_inc Symbol increment from ST5
 * @param[in] se10 Validated decoded SE10
 * @param[in] se24 Validated decoded SE24
 * @param[in] layer_bits L used to split ueId into (ue_index, layer)
 * @param[out] layers Populated per-layer association records
 * @param[in,out] diags Optional diagnostic counters updated on failure
 * @return 0 on success, non-zero on association failure
 */
[[nodiscard]] int ulpi_build_layer_assoc(uint16_t section_id,
                                          uint16_t start_prbc, uint16_t num_prbc,
                                          uint8_t start_sym, uint8_t num_symbol,
                                          uint8_t rb, uint8_t sym_inc,
                                          const ulpi_se10_decoded& se10,
                                          const ulpi_se24_decoded& se24,
                                          uint8_t layer_bits,
                                          std::vector<ulpi_layer_assoc>& layers,
                                          ulpi_a_diag_counters* diags = nullptr);

/**
 * Append the expected ULPI-A layers of one PUSCH PDU of a TV, numbered as the O-DU numbers them: the
 * UE's layers are 0, 1, ... in DMRS port order (ueId = base | layer, SE24 dmrsPortNumber = that
 * port). The UE index (the PDU's ordinal among the slot's PUSCH PDUs) and the other fields come
 * from @p pdu.
 *
 * @param[in] pdu Fields shared by the PDU's layers; layer is ignored
 * @param[in,out] expects One entry per DMRS port in pdu.dmrs_ports is appended
 */
void ulpi_append_pdu_layer_expects(const ulpi_pusch_tv_layer_expect& pdu,
                                   std::vector<ulpi_pusch_tv_layer_expect>& expects);

/**
 * Layer of @p layer in its user group: the layer index of the TV's X_ULPIA_input and
 * Ree_inv_ULPIA_input. The O-DU numbers the group's layers 1 to N in portListIndex, so this is
 * portListIndex - 1. In an SDMA group every one-layer UE has layer 0 in its ueId; only the
 * group layer tells the UEs apart. With one UE per group it equals the UE's layer.
 *
 * @param[in] layer Association record; port_list_index is 1-based and was checked at decode
 * @return Group layer index, 0 when port_list_index is 0
 */
[[nodiscard]] constexpr uint8_t ulpi_group_layer(const ulpi_layer_assoc& layer) noexcept
{
    return (layer.port_list_index > 0) ? static_cast<uint8_t>(layer.port_list_index - 1U) : uint8_t{0};
}

/**
 * ULPI-A U-plane TX queues of the RU: one queue per symbol, in two banks (one per launch-pattern
 * slot parity) when both fit under the per-peer cap after the legacy and split SRS queues, else
 * one bank.
 *
 * @param[in] legacy_and_srs_txqs U-plane TX queues that the legacy channels and the split SRS
 *                                queues take
 * @param[in] cap                 Per-peer U-plane TX queue cap
 * @return Two banks or one bank of ORAN_ALL_SYMBOLS queues; std::nullopt when not even one bank fits
 */
[[nodiscard]] constexpr std::optional<int> ulpi_num_txqs(const int legacy_and_srs_txqs, const int cap) noexcept
{
    constexpr int kBank = static_cast<int>(ORAN_ALL_SYMBOLS);
    if(legacy_and_srs_txqs + 2 * kBank <= cap)
    {
        return 2 * kBank;
    }
    if(legacy_and_srs_txqs + kBank <= cap)
    {
        return kBank;
    }
    return std::nullopt;
}

/**
 * Cross-check one associated layer against scheduled PUSCH TV metadata. The layer's section must
 * lie inside the PDU's PRB grant (the O-DU splits a grant wider than 255 PRBs into several
 * sections; numPrbc 0 means all PRBs) and cover the PDU's symbols.
 * Returns 0 when the layer matches an expect entry; -1 and increments diags otherwise.
 *
 * @param[in,out] layer Association record; tv/pdu indices and matched flag updated on success
 * @param[in] expects Expected PUSCH TV layer metadata
 * @param[in,out] diags Optional diagnostic counters updated on miss
 * @return 0 when the layer matches an expect entry, -1 otherwise
 */
[[nodiscard]] int ulpi_match_layer_to_tv(ulpi_layer_assoc& layer,
                                          const std::vector<ulpi_pusch_tv_layer_expect>& expects,
                                          ulpi_a_diag_counters* diags = nullptr);

/**
 * Look up the configured group whose representative matches @p eaxc.
 * Returns nullptr when not found.
 *
 * @param[in] cfg RU ULPI-A configuration
 * @param[in] eaxc Representative RX eAxC ID to look up
 * @return Pointer to the matching group, or nullptr when not found
 */
[[nodiscard]] const ru_ulpi_eaxc_group* ulpi_find_group_by_representative(
    const ru_ulpi_a_config& cfg, uint16_t eaxc) noexcept;

/**
 * True when @p eaxc appears in any configured ULPI-A port list (representative or member).
 *
 * @param[in] cfg RU ULPI-A configuration
 * @param[in] eaxc RX eAxC ID to search for
 * @return true when @p eaxc is in any configured port list
 */
[[nodiscard]] bool ulpi_eaxc_in_port_lists(const ru_ulpi_a_config& cfg, uint16_t eaxc) noexcept;

/**
 * Collect every unique eAxC from @p cfg.rx_eaxc_id_groups (representative + members),
 * in stable group order. Used for U-Plane TX flow create/bind (RU→DU).
 *
 * @param[in] cfg RU ULPI-A configuration
 * @return Unique eAxC IDs in stable group order
 */
[[nodiscard]] std::vector<uint16_t> ulpi_collect_port_list_eaxcs(const ru_ulpi_a_config& cfg);

/**
 * Collect unique representative-rx-eaxc-id values only.
 * Used for FH C-Plane RX rules (DU→RU): ST5 arrives only on the representative.
 *
 * @param[in] cfg RU ULPI-A configuration
 * @return Unique representative RX eAxC IDs
 */
[[nodiscard]] std::vector<uint16_t> ulpi_collect_representative_eaxcs(const ru_ulpi_a_config& cfg);

/// numSinrPerPrb code of the ST9 messages that the RU emulator builds: one sinrValue per PRB
/// (O-RAN CUS Table 7.5.2.19-1).
inline constexpr uint8_t RU_ULPI_ST9_NUM_SINR_PER_PRB_CODE = 0;
static_assert(oran_cmsg_sect9_sinr_values_per_prb(RU_ULPI_ST9_NUM_SINR_PER_PRB_CODE) == 1,
              "The RU emulator builds one sinrValue per PRB");

/// Largest ST9 message that the RU emulator builds: one section, one uncompressed sinrValue for
/// each PRB of the carrier.
inline constexpr std::size_t RU_ULPI_ST9_MAX_MESSAGE_BYTES =
    sizeof(oran_cmsg_sect9_common_hdr) + sizeof(oran_cmsg_sect9) +
    (std::size_t{ORAN_MAX_PRB_X_SLOT} * ORAN_CMSG_SECT9_SINR_UNCOMPRESSED_SIZE);

/// filterIndex bits in the first octet of the C-plane radio application header.
inline constexpr uint8_t RU_ULPI_FILTER_INDEX_MASK = 0x0F;

/**
 * filterIndex of a received C-plane message. ST9 copies it from the ST5 message that requested the
 * DMRS-BF-EQ reception (O-RAN CUS 7.4.11).
 *
 * @param[in] radio_app_hdr_octet0 First octet of the radio application header
 * @return filterIndex (4 bits)
 */
[[nodiscard]] constexpr uint8_t ulpi_cplane_filter_index(uint8_t radio_app_hdr_octet0) noexcept
{
    return static_cast<uint8_t>(radio_app_hdr_octet0 & RU_ULPI_FILTER_INDEX_MASK);
}

/**
 * Transform-precoding flag of a TV PUSCH PDU, in the convention of the SE24 entryType 3 match
 * (1 = enabled). The TV stores TransformPrecoding in the FAPI convention (0 = enabled).
 *
 * @param[in] fapi_transform_precoding TV TransformPrecoding (0 = enabled, 1 = disabled)
 * @return 1 when transform precoding is enabled, else 0
 */
[[nodiscard]] constexpr uint8_t ulpi_transform_precoding_flag(uint8_t fapi_transform_precoding) noexcept
{
    return (fapi_transform_precoding == 0) ? 1 : 0;
}

/**
 * Scale from linear post-equalization SINR to sinrValue units: 10^(-sinr-reference-level-used / 10).
 * The SINR at the reference level becomes 1, the interface resolution of the format
 * (O-RAN CUS 7.2.11).
 *
 * @param[in] sinr_reference_level_db sinr-reference-level-used (dB)
 * @return Scale for ulpi_st9_sinr_value()
 */
[[nodiscard]] float ulpi_st9_sinr_scale(float sinr_reference_level_db) noexcept;

/**
 * Uncompressed 16-bit sinrValue of a linear post-equalization SINR.
 *
 * @param[in] sinr_linear Post-equalization SINR (linear)
 * @param[in] scale Scale from ulpi_st9_sinr_scale()
 * @return sinr_linear x scale, rounded to the nearest integer and clamped to [0, INT16_MAX];
 *         0 for NaN
 */
[[nodiscard]] int16_t ulpi_st9_sinr_value(float sinr_linear, float scale) noexcept;

/**
 * Write one Section Type 9 message with one section (O-RAN CUS 7.4.11): the common header, the
 * section fields, then one uncompressed sinrValue per PRB, in network byte order.
 *
 * @param[in] hdr Radio application header fields; numberOfSections must be 1
 * @param[in] section Section fields; numPrbu 0 means all PRBs of the carrier
 * @param[in] sinr_linear Post-equalization SINR (linear) of each PRB of the section
 * @param[in] sinr_scale Scale from ulpi_st9_sinr_scale()
 * @param[out] out Message buffer
 * @return Message size in bytes, or 0 when numberOfSections is not 1, sinr_linear is empty or does
 *         not match numPrbu, or out is too small
 */
[[nodiscard]] std::size_t ulpi_build_st9_message(const oran_cmsg_ul_radio_hdr_fields& hdr,
                                                 const oran_cmsg_sect9_fields& section,
                                                 std::span<const float> sinr_linear, float sinr_scale,
                                                 std::span<uint8_t> out) noexcept;

/**
 * Post-equalization SINR (linear) of one TV, per layer and PRB: the values that ST9 reports.
 * Built once when the TV loads, then read-only.
 */
class ulpi_st9_sinr_table final
{
public:
    static constexpr std::size_t RE_PER_PRB = RU_ULPI_RE_PER_PRB;  //!< REs per PRB in the TV tensor

    ulpi_st9_sinr_table() = default;

    /**
     * Average the 5GModel 1/Ree tensor Ree_inv_ULPIA_input (linear post-equalization SINR per RE) into
     * one value per layer and PRB: one report per PRB and slot (O-RAN CUS 12.6.3.4, example 2). The
     * mean is over the 12 REs of the PRB and the DMRS positions of the layer's allocation. The TV
     * fills the positions above a PDU's DMRS count with zeros, so a position counts only when it
     * has a positive value.
     *
     * @param[in] ree_inv Tensor values in HDF5 order
     * @param[in] dims Tensor dimensions: [dmrs_pos][prb][layer][re], or [prb][layer][re] for one
     *                 DMRS position (the TV writer drops a trailing singleton dimension)
     * @return The table, or an empty table when dims has another rank, a dimension is 0, the last
     *         dimension is not 12, or ree_inv does not hold every value
     */
    [[nodiscard]] static ulpi_st9_sinr_table from_ree_inv(std::span<const float> ree_inv,
                                                          std::span<const std::size_t> dims);

    /**
     * @return True when the table holds no values
     */
    [[nodiscard]] bool empty() const noexcept { return values_.empty(); }

    /**
     * SINR of a PRB range of one layer.
     *
     * @param[in] layer Layer index, as in the layer dimension of the TV
     * @param[in] start_prb First PRB
     * @param[in] num_prb Number of PRBs
     * @return One value per PRB, or an empty span when the range is not inside the table
     */
    [[nodiscard]] std::span<const float> prbs(std::size_t layer, std::size_t start_prb,
                                              std::size_t num_prb) const noexcept
    {
        if(layer >= num_layers_ || num_prb == 0 || start_prb >= num_prb_ || num_prb > num_prb_ - start_prb)
        {
            return {};
        }
        return std::span<const float>(values_).subspan((layer * num_prb_) + start_prb, num_prb);
    }

private:
    ulpi_st9_sinr_table(std::size_t num_layers, std::size_t num_prb, std::vector<float> values) noexcept
        : num_layers_{num_layers}, num_prb_{num_prb}, values_{std::move(values)}
    {
    }

    std::size_t        num_layers_{};
    std::size_t        num_prb_{};
    std::vector<float> values_{};  //!< [layer][prb]
};

/// numSymbol of a DMRS-based ST10 section: the whole slot, with startSymbolId 0 (O-RAN CUS 9.2.1).
inline constexpr uint8_t RU_ULPI_ST10_NUM_SYMBOL = 14;

/// Octets of one ST10 measurement value (ueTae, ueLayerPower, ueFreqOffset, currUeFreqOffset).
inline constexpr std::size_t RU_ULPI_ST10_VALUE_BYTES = sizeof(int16_t);

/**
 * Octets of one ST10 measurement report, header and zero padding included (O-RAN CUS 7.4.12).
 *
 * @param[in] num_values 16-bit fields after the report header
 * @return Report size, a multiple of 4 octets
 */
[[nodiscard]] constexpr std::size_t ulpi_st10_report_bytes(std::size_t num_values) noexcept
{
    constexpr std::size_t kUnit = ORAN_CMSG_MEAS_DATA_SIZE_UNIT;
    const std::size_t     bytes = sizeof(oran_cmsg_sect10_meas_hdr) + (num_values * RU_ULPI_ST10_VALUE_BYTES);
    return ((bytes + kUnit - 1U) / kUnit) * kUnit;
}

/// MEAS_UE_TAE report: ueTae and 16 reserved bits.
inline constexpr std::size_t RU_ULPI_ST10_UE_TAE_REPORT_BYTES = ulpi_st10_report_bytes(2);
/// MEAS_UE_FREQ_OFFSET report: ueFreqOffset and currUeFreqOffset.
inline constexpr std::size_t RU_ULPI_ST10_UE_FREQ_OFFSET_REPORT_BYTES = ulpi_st10_report_bytes(2);

/// Largest ST10 message that the RU emulator builds: one section (one UE) with the three UE reports
/// for RU_MAX_ULPI_LAYERS layers.
inline constexpr std::size_t RU_ULPI_ST10_MAX_MESSAGE_BYTES =
    sizeof(oran_cmsg_sect10_common_hdr) + sizeof(oran_cmsg_sect10) + RU_ULPI_ST10_UE_TAE_REPORT_BYTES +
    ulpi_st10_report_bytes(RU_MAX_ULPI_LAYERS) + RU_ULPI_ST10_UE_FREQ_OFFSET_REPORT_BYTES;

/**
 * ST10 values of one UE in wire units. ORAN_CMSG_MEAS_VALUE_INVALID (0x8000) is the "invalid
 * measurement result" value.
 */
struct ulpi_st10_ue_values final
{
    int16_t ue_tae{ORAN_CMSG_MEAS_VALUE_INVALID};          //!< ueTae
    int16_t ue_layer_power{ORAN_CMSG_MEAS_VALUE_INVALID};  //!< ueLayerPower of each layer of the UE
    int16_t ue_freq_offset{ORAN_CMSG_MEAS_VALUE_INVALID};  //!< ueFreqOffset
};

/**
 * ST10 inputs of one PUSCH PDU (one UE) of a TV, with the cell values that the conversion needs.
 * A missing value gives an invalid report.
 */
struct ulpi_st10_tv_inputs final
{
    std::optional<float> timing_offset_us{};        //!< PDU toEstMicroSec; positive means the signal arrives late
    std::optional<float> freq_offset_hz{};          //!< PDU cfoEstHz
    std::optional<float> rsrp_db{};                 //!< PDU rsrpdB: cuPHY RSRP in raw dB, per RE and Rx antenna, summed over the UE's layers
    std::optional<float> ul_gain_calibration_db{};  //!< Cell ul_gain_calibration: raw dB minus this value is dBm
    uint32_t             num_layers{};              //!< UE layers (DMRS ports of the PDU)
    uint32_t             num_rx_ant{};              //!< Cell numRxAnt
    uint8_t              mu{};                      //!< Cell numerology
};

/**
 * ueTae (O-RAN CUS 7.5.3.60): the timing offset in steps of 2^(1 - mu) x Tc, with
 * Tc = 1 / (480 kHz x 4096). At mu = 1 one microsecond is 1966.08 steps.
 *
 * @param[in] timing_offset_us Timing offset (us); positive means the signal arrives late
 * @param[in] mu Numerology (0 to 6)
 * @return The rounded value, clamped to +-32767 (+-0.5 symbol); ORAN_CMSG_MEAS_VALUE_INVALID for NaN
 *         or mu above 6
 */
[[nodiscard]] int16_t ulpi_st10_ue_tae(float timing_offset_us, uint8_t mu) noexcept;

/**
 * ueFreqOffset (O-RAN CUS 7.5.3.62): the frequency offset in steps of 2^(mu - 2) Hz.
 *
 * @param[in] freq_offset_hz Frequency offset (Hz)
 * @param[in] mu Numerology (0 to 6)
 * @return The rounded value, clamped to +-30000 (+-0.5 subcarrier); ORAN_CMSG_MEAS_VALUE_INVALID for
 *         NaN or mu above 6
 */
[[nodiscard]] int16_t ulpi_st10_ue_freq_offset(float freq_offset_hz, uint8_t mu) noexcept;

/**
 * ueLayerPower (O-RAN CUS 7.5.3.61): the layer power in steps of 0.1 dBm/PRB.
 *
 * @param[in] power_dbm_per_prb Layer power (dBm/PRB)
 * @return The rounded value, clamped to [-2048, 2047]; ORAN_CMSG_MEAS_VALUE_INVALID for NaN
 */
[[nodiscard]] int16_t ulpi_st10_ue_layer_power(float power_dbm_per_prb) noexcept;

/**
 * Signal power of one layer in dBm per PRB, summed over the Rx antennas, from cuPHY's RSRP. This is
 * the inverse of the O-DU conversion RSRP = 10 log10(sum over layers of 10^(P / 10) / (12 x numRxAnt))
 * + ul_gain_calibration, with the UE power split equally across its layers.
 *
 * @param[in] rsrp_db cuPHY RSRP (raw dB)
 * @param[in] ul_gain_calibration_db Cell ul_gain_calibration (dB)
 * @param[in] num_rx_ant Rx antennas of the cell
 * @param[in] num_layers Layers of the UE
 * @return Layer power (dBm/PRB); NaN when num_rx_ant or num_layers is 0
 */
[[nodiscard]] float ulpi_st10_layer_power_dbm_per_prb(float rsrp_db, float ul_gain_calibration_db,
                                                      uint32_t num_rx_ant, uint32_t num_layers) noexcept;

/**
 * ST10 values of one UE from its TV inputs.
 *
 * @param[in] tv TV inputs of the UE
 * @return Wire values; invalid where an input is missing
 */
[[nodiscard]] ulpi_st10_ue_values ulpi_st10_values_from_tv(const ulpi_st10_tv_inputs& tv) noexcept;

/**
 * Write one Section Type 10 message with one section for one UE (O-RAN CUS 7.4.12): the common
 * header, the section fields, then the enabled reports in measTypeId order, with mf set on all but
 * the last. MEAS_UE_LAYER_POWER carries ue_layer_power for each of num_layers layers;
 * MEAS_UE_FREQ_OFFSET carries currUeFreqOffset 0 (current-slot reporting is not enabled).
 *
 * @param[in] hdr Radio application header fields; numberOfSections must be 1
 * @param[in] section Section fields
 * @param[in] reports Reports to send
 * @param[in] values Values of the UE
 * @param[in] num_layers Layers of the UE
 * @param[out] out Message buffer
 * @return Message size in bytes, or 0 when numberOfSections is not 1, no report is enabled,
 *         num_layers is not in [1, RU_MAX_ULPI_LAYERS], or out is too small
 */
[[nodiscard]] std::size_t ulpi_build_st10_message(const oran_cmsg_ul_radio_hdr_fields& hdr,
                                                  const oran_cmsg_sect10_fields& section,
                                                  const ulpi_st10_reports& reports,
                                                  const ulpi_st10_ue_values& values, std::size_t num_layers,
                                                  std::span<uint8_t> out) noexcept;

/**
 * Map an absolute OFDM symbol to the packed data-symbol index used by
 * 5GModel X_ULPIA_input (data symbols only, contiguous from 0).
 * Returns -1 when @p abs_sym is a DMRS symbol (bit set in @p dmrs_symbol_mask)
 * or outside [start_sym, start_sym+num_symbol).
 *
 * @param[in] abs_sym Absolute OFDM symbol index
 * @param[in] start_sym First symbol of the allocation
 * @param[in] num_symbol Number of symbols in the allocation
 * @param[in] dmrs_symbol_mask Bitmask of DMRS symbols
 * @return Packed data-symbol index, or -1 when @p abs_sym is DMRS or out of range
 */
[[nodiscard]] inline int ulpi_abs_sym_to_eq_data_idx(uint8_t abs_sym,
                                                     uint8_t start_sym,
                                                     uint8_t num_symbol,
                                                     uint16_t dmrs_symbol_mask) noexcept
{
    if(abs_sym < start_sym || abs_sym >= static_cast<uint16_t>(start_sym) + num_symbol)
    {
        return -1;
    }
    if((dmrs_symbol_mask & (1U << abs_sym)) != 0)
    {
        return -1;  // DMRS: no equalized IQ in X_ULPIA_input
    }
    int data_idx = 0;
    for(uint8_t s = start_sym; s < abs_sym; ++s)
    {
        if((dmrs_symbol_mask & (1U << s)) == 0)
        {
            ++data_idx;
        }
    }
    return data_idx;
}

#endif // RU_EMULATOR_ULPI_A_HPP
