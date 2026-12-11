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

#ifndef AERIAL_ORAN_CPLANE_GENERATOR_HPP
#define AERIAL_ORAN_CPLANE_GENERATOR_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <scf_5g_fapi.h>

#include <NamedType/named_type.hpp>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/cplane_message.hpp"
#include "oran/cplane_to_uplane.hpp"
#include "oran/cplane_types.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/numerology.hpp"
#include "oran/oran_buf.hpp"
#include "oran/oran_common.hpp"
#include "oran/oran_export.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/prach_utils.hpp"
#include "oran/ssb_utils.hpp"
#include "oran/ulpi_ext_utils.hpp"

struct rte_ether_addr;

namespace aerial::oran {

/// Flow categories for eAxC ID selection
enum class FlowCategory : std::uint8_t { Ul, Dl, Prach, Srs, Ulpi };

} // namespace aerial::oran

WISE_ENUM_ADAPT(aerial::oran::FlowCategory, Ul, Dl, Prach, Srs, Ulpi)

namespace aerial::oran {

/// Map ChannelType to FlowCategory
[[nodiscard]] constexpr FlowCategory to_flow_category(const ChannelType ch) noexcept {
    switch (ch) {
    case ChannelType::Pusch:
    case ChannelType::Pucch:
        return FlowCategory::Ul;
    case ChannelType::PuschUlpi:
        return FlowCategory::Ulpi;
    case ChannelType::Prach:
        return FlowCategory::Prach;
    case ChannelType::Srs:
        return FlowCategory::Srs;
    case ChannelType::Pdsch:
    case ChannelType::PdschDmrs:
    case ChannelType::CsiRs:
    case ChannelType::Ssb:
    case ChannelType::Pdcch:
        return FlowCategory::Dl;
    }
    return FlowCategory::Dl;
}

/// Look up the port count for a given flow category
[[nodiscard]] constexpr std::uint16_t
num_ports(const PortMaskConfig &config, const FlowCategory cat) noexcept {
    switch (cat) {
    case FlowCategory::Ul:
        return config.num_ul_ports;
    case FlowCategory::Dl:
        return config.num_dl_ports;
    case FlowCategory::Prach:
        return config.num_prach_ports;
    case FlowCategory::Srs:
        return config.num_srs_ports;
    case FlowCategory::Ulpi:
        return config.num_ulpi_ports;
    }
    return config.num_dl_ports; // unreachable
}

/// Per-cell eAxC IDs grouped by flow category.
/// Shared by fronthaul::CellConfig and CPlaneGeneratorCellConfig.
struct ORAN_EXPORT EaxcConfig final {
    std::vector<AntennaPortId> ul;    //!< UL eAxC IDs (PUSCH, PUCCH)
    std::vector<AntennaPortId> dl;    //!< DL eAxC IDs (PDSCH, PDCCH, SSB, CSI-RS)
    std::vector<AntennaPortId> prach; //!< PRACH eAxC IDs
    std::vector<AntennaPortId> srs;   //!< SRS eAxC IDs
    std::vector<AntennaPortId> ulpi;  //!< ULPI-A representative eAxC IDs (empty when unused)
};

/// Get eAxC IDs for a given FlowCategory
[[nodiscard]] inline const std::vector<AntennaPortId> &
get_eaxc_for_category(const EaxcConfig &eaxc, FlowCategory cat) {
    switch (cat) {
    case FlowCategory::Ul:
        return eaxc.ul;
    case FlowCategory::Dl:
        return eaxc.dl;
    case FlowCategory::Prach:
        return eaxc.prach;
    case FlowCategory::Srs:
        return eaxc.srs;
    case FlowCategory::Ulpi:
        return eaxc.ulpi;
    }
    __builtin_unreachable(); // all enumerators handled above
}

/// One TDD-pattern slot from the initial CONFIG.request. A start of -1 means
/// that direction has no symbols.
struct TddSlotSymbols final {
    std::int8_t dl_start{-1};
    std::uint8_t dl_symbols{0};
    std::int8_t ul_start{-1};
    std::uint8_t ul_symbols{0};
};

/// Per-cell TDD symbol pattern. slot_count 0 means the initial CONFIG.request did not supply one.
struct TddSymbolPattern final {
    static constexpr std::size_t MAX_SLOTS = 80; //!< Maximum supported TDD pattern length in slots.
    std::uint16_t slot_count{0};                 //!< Active rows; zero means no supplied pattern.
    std::array<TddSlotSymbols, MAX_SLOTS> slots{}; //!< TDD symbol rows indexed by pattern slot.
};

/// Which single-section span to take from a TDD row. The two directions use different fallbacks.
enum class SectionDirection : std::uint8_t { Downlink, Uplink };

/// Single-section span for one slot.
/// DL uses the row for send time only: a row with no DL region (start -1 or zero
/// symbols), or an empty pattern, keeps FAPI timing. UL uses the row as the
/// section body. An empty pattern or a zero UL count falls back to the full slot.
/// A present UL row keeps the legacy cast of a -1 start to 255.
[[nodiscard]] inline SingleSectionSpan section_span_for_slot(
        const TddSymbolPattern &pattern,
        const std::uint16_t slot,
        const SectionDirection direction) noexcept {
    constexpr std::uint8_t SYMBOLS_PER_SLOT = 14;
    const bool downlink = direction == SectionDirection::Downlink;
    if (pattern.slot_count == 0 || pattern.slot_count > TddSymbolPattern::MAX_SLOTS) {
        if (downlink) {
            return {};
        }
        return {.start_symbol = 0, .num_symbols = SYMBOLS_PER_SLOT};
    }
    // The guard ensures 1 <= slot_count <= MAX_SLOTS, which is also slots.size().
    // Thus slot % slot_count is in range: .at() cannot throw, preserving noexcept.
    const auto &row = pattern.slots.at(static_cast<std::size_t>(slot % pattern.slot_count));
    if (downlink) {
        if (row.dl_start < 0 || row.dl_symbols == 0) {
            return {};
        }
        return {.start_symbol = static_cast<std::uint8_t>(row.dl_start),
                .num_symbols = row.dl_symbols};
    }
    return {.start_symbol = static_cast<std::uint8_t>(row.ul_start),
            .num_symbols = row.ul_symbols == 0 ? SYMBOLS_PER_SLOT : row.ul_symbols};
}

/// Multi-section (ru_type 3) keeps the default span. Single-section uses the TDD row.
[[nodiscard]] inline SingleSectionSpan section_span_for_ru(
        const RuSectionMode mode,
        const TddSymbolPattern &pattern,
        const std::uint16_t slot,
        const SectionDirection direction) noexcept {
    if (mode != RuSectionMode::SingleSection) {
        return {};
    }
    return section_span_for_slot(pattern, slot, direction);
}

/// Per-cell C-plane generator configuration.
/// All fields are per-cell to future-proof for heterogeneous cell deployments.
// Cold per-cell config. Fields are grouped by purpose (network identity, numerology, BFW, ULPI,
// install state) rather than packed for size.
// NOLINTNEXTLINE(clang-analyzer-optin.performance.Padding)
struct ORAN_EXPORT CPlaneGeneratorCellConfig final {
    // Network identity
    std::string src_mac;      //!< NIC source MAC (e.g. "00:11:22:33:44:55")
    std::string dst_mac;      //!< Dest MAC (RU)
    std::uint16_t vlan_tci{}; //!< VLAN TCI

    // eAxC IDs per flow category
    EaxcConfig eaxc{}; //!< Per-category eAxC IDs

    // ORAN parameters
    static constexpr std::uint16_t DEFAULT_MTU = 1514;   //!< Default MTU size in bytes
    static constexpr std::uint8_t DEFAULT_SSB_L_MAX = 8; //!< Default L_max for SSB (freq <= 6 GHz)

    std::uint16_t mtu{DEFAULT_MTU}; //!< MTU size in bytes
    std::uint16_t bandwidth_prbs{}; //!< Cell bandwidth in PRBs
    OranNumerology numerology{};    //!< ORAN numerology (SCS)
    SsbCase ssb_case{};             //!< SSB pattern case (A/B/C/…)
    SubcarrierSpacing ssb_subcarrier_spacing{
            SubcarrierSpacing::Scs30Khz};      //!< SSB SCS, legacy sub_c_common
    std::uint8_t ssb_l_max{DEFAULT_SSB_L_MAX}; //!< Max SSB beams (L_max)

    // Per-cell PRACH/PMI/PortMask
    PrachConfig prach_config{}; //!< PRACH configuration
    PmiConfig pmi_config{}; //!< PMI beamforming config // NOLINT(readability-redundant-member-init)
                            //!< explicit ctor requires {}
    PortMaskConfig port_mask_config{}; //!< Antenna port mask config
    CompressionMethod dl_compression_method{
            CompressionMethod::None}; //!< DL user data compression (M-plane)
    BfwConfig bfw_config{};           //!< Per-cell BFW beam-ID ranges and send policy
    BfwDbtConfig bfw_dbt_config{};    //!< Owned DBT TLV payloads parsed from CONFIG.request
    bool enable_srs{true};            //!< When false, skip SRS PDUs in UL C-plane conversion
    UlpiCPlaneConfig ulpi{};          //!< Per-cell ULPI-A; default off (empty eAxC, flags=0)
    TddSymbolPattern tdd_pattern{};   //!< Initial CONFIG.request TDD rows, indexed by slot
    bool installed{true};             //!< false: index reserved, no flows, DBT, or prepare
};

/// Configuration for the CPlaneGenerator (all cells)
struct ORAN_EXPORT CPlaneGeneratorConfig final {
    std::vector<CPlaneGeneratorCellConfig> cells; //!< Per-cell configurations
    /// Number of concurrent transaction workspaces owned by the generator.
    /// Typically set to the number of C-plane worker threads that may issue
    /// prepare/generate calls in parallel; each worker claims one transaction
    /// slot for the duration of its call sequence.
    std::size_t max_concurrent_transactions{1};
    std::size_t max_dynamic_bfw_groups_per_slot{}; //!< Per-transaction dynamic BFW reserve
};

/// Build a PacketHeaderTemplate from MAC addresses, VLAN TCI, and eAxC ID
[[nodiscard]] ORAN_EXPORT PacketHeaderTemplate create_packet_header_template(
        const rte_ether_addr &src_mac,
        const rte_ether_addr &dest_mac,
        std::uint16_t vlan_tci,
        std::uint16_t enhanced_antenna_carrier);

/// Caller-visible transaction slot for in-flight C-plane work.
/// The caller assigns IDs so independent workers do not reuse the same ID concurrently.
/// Underlying value is a zero-based slot index in [0, max_concurrent_transactions).
using CPlaneTransactionId = fluent::NamedType<
        std::size_t,
        struct OranCPlaneTransactionIdTag,
        fluent::Comparable,
        fluent::Printable,
        fluent::Hashable>;

/// Non-owning UL FAPI request body passed to C-plane generation.
/// The referenced FAPI request must outlive the prepare/send call.
struct ORAN_EXPORT CPlaneUlRequestView final {
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
    const scf_fapi_ul_tti_req_t &ul_tti; //!< FAPI UL_TTI.request body (caller-owned)
    std::size_t body_len{};              //!< Length in bytes of the ul_tti body
    /// When set, overrides ul_tti.sfn for the ORAN C-plane frameId.
    /// Used by the ULPIA path to supply the real-time ORAN SFN instead of the stored TV SFN.
    // Keep the initializer for two-field aggregate callers under -Wmissing-field-initializers.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::optional<std::uint16_t> sfn_override{};
};

/// Non-owning DL FAPI request bodies passed to C-plane generation.
/// The referenced FAPI requests must outlive the prepare/send call.
struct ORAN_EXPORT CPlaneDlRequestView final {
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
    const scf_fapi_dl_tti_req_t &dl_tti; //!< FAPI DL_TTI.request body (caller-owned)
    std::size_t dl_body_len{};           //!< Length in bytes of the dl_tti body
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
    const scf_fapi_ul_dci_t &ul_dci; //!< FAPI UL_DCI.request body (caller-owned)
    std::size_t ul_dci_body_len{};   //!< Length in bytes of the ul_dci body
};

/// PUSCH and PUCCH PRB-times-port counts from one uplink C-plane slot.
/// One entry per OFDM symbol. PRACH, SRS, and ULPI-A are omitted so a later
/// channel is a new field plus one switch arm.
struct ORAN_EXPORT UlOrderPrbSummary final {
    std::array<std::uint32_t, MAX_SYMBOLS_PER_SLOT> pusch_prbs_per_sym{};
    std::array<std::uint32_t, MAX_SYMBOLS_PER_SLOT> pucch_prbs_per_sym{};
};

/// Count PUSCH and PUCCH PRBs already present in `slot_data`.
/// Each value is `numPrbc` times `popcount(port_mask)`, or `bandwidth_prbs`
/// times that popcount when `numPrbc == 0`. Every section is applied from the
/// message `startSymbolId` for `numSymbol` symbols; oran sets `symInc` to 0.
/// Sections are summed; overlapping PRBs must already have been merged.
[[nodiscard]] ORAN_EXPORT UlOrderPrbSummary
summarize_ul_order_prbs(const CPlaneSlotData &slot_data, std::uint16_t bandwidth_prbs) noexcept;

/// C-plane packet generator: converts FAPI to ORAN C-plane packets.
///
/// Phase 1 (prepare_ul/prepare_dl): FAPI -> CPlaneSlotData (section-level).
/// Phase 2 (generate_ul_packets/generate_dl_packets): CPlaneSlotData -> serialized packet buffers.
/// Phase 3 (convert_dl_cplane_to_uplane): CPlaneSlotData -> PartialUplaneSlotInfo.
///
/// @note Thread safety. Per-cell shared state is held in `flows_`, `peers_`,
///       `bfw_store_`, and `config_.cells` — each is a `std::vector` sized once
///       at construction, with per-cell element storage that is fully
///       independent across cells (`flows_[i]` / `peers_[i]` are distinct
///       arrays; `bfw_store_`'s per-cell maps and sent-flag vectors are
///       distinct heap allocations). As a result:
///       - Transactions targeting **different** `cell_index` values may run
///         concurrently on **different** `tx_id`s.
///       - Transactions targeting the **same** `cell_index` must be externally
///         serialized.
///       - The same `tx_id` must never be used by two threads simultaneously.
///       - Control operations (`update_port_mask_configs`, `store_dbt`,
///         `reset_bfw_sent_flags`, `replace_cell`) have their own @pre
///         quiescence requirements — see each method. `replace_cell` is
///         per-cell: no in-flight transaction may target that `cell_index`.
class ORAN_EXPORT CPlaneGenerator final {
public:
    /// Per-flow-category array of ORAN flows (one vector per FlowCategory).
    using ChannelFlowVec = std::array<std::vector<OranFlow>, wise_enum::size<FlowCategory>>;
    /// Per-flow-category array of ORAN peers (one vector per FlowCategory).
    using ChannelPeerVec = std::array<std::vector<OranPeer>, wise_enum::size<FlowCategory>>;

    /// @param[in] config Generator configuration (all cells).
    explicit CPlaneGenerator(CPlaneGeneratorConfig config);

    /// Phase 1 (UL): convert FAPI UL_TTI.request into transaction-local C-plane sections.
    /// @param[in] tx_id       Transaction workspace to use. Must not be used concurrently
    /// elsewhere.
    /// @param[in] request     UL FAPI request view (request + body length).
    /// @param[in] cell_index  Zero-based cell index.
    /// @param[in] tx_windows  Transmission window timing constraints.
    /// @param[in] ru_config   Per-call RU configuration (section mode + compression).
    /// @param[in] bfw         Per-slot BFW parameters (optional, default = no BFW).
    /// @return Required packet + chain-mbuf counts for this slot, or error.
    [[nodiscard]] tl::expected<CPlanePacketCount, std::error_code> prepare_ul(
            CPlaneTransactionId tx_id,
            CPlaneUlRequestView request,
            std::size_t cell_index,
            const OranTxWindows &tx_windows,
            const RuConfig &ru_config,
            const BfwSlotParams &bfw = {});

    /// PUSCH/PUCCH counts for a transaction `prepare_ul` has marked prepared.
    /// Call while this thread still owns `tx_id`. Fails if the transaction is
    /// missing, unprepared, or not uplink.
    [[nodiscard]] tl::expected<UlOrderPrbSummary, std::error_code>
    summarize_ul_order_prbs(CPlaneTransactionId tx_id) const noexcept;

    /// Phase 1 (DL): convert FAPI DL_TTI.request + UL_DCI into transaction-local
    /// C-plane sections.
    /// @param[in] tx_id       Transaction workspace to use. Must not be used concurrently
    /// elsewhere.
    /// @param[in] request     DL FAPI request view (DL TTI + UL DCI + body lengths).
    /// @param[in] cell_index  Zero-based cell index.
    /// @param[in] tx_windows  Transmission window timing constraints.
    /// @param[in] ru_config   Per-call RU configuration (section mode + compression).
    /// @param[in] bfw         Per-slot BFW parameters (optional, default = no BFW).
    /// @return Required packet + chain-mbuf counts for this slot, or error.
    [[nodiscard]] tl::expected<CPlanePacketCount, std::error_code> prepare_dl(
            CPlaneTransactionId tx_id,
            CPlaneDlRequestView request,
            std::size_t cell_index,
            const OranTxWindows &tx_windows,
            const RuConfig &ru_config,
            const BfwSlotParams &bfw = {});

    /// Phase 2 (UL): serialize transaction-local UL C-plane sections.
    /// Each MBuf must have been pre-initialized with a chain-mbuf pool (via
    /// `MBuf::init_chain_pool`) sized to accommodate ext11 chaining; the
    /// generator does not allocate chain mbufs. VecBuf buffers need no setup.
    /// @param[in]     tx_id    Transaction workspace to serialize.
    /// @param[in,out] buffers  Output buffer span to write serialized packets into.
    /// @return Number of packets written, or error.
    template <CPlaneBuffer BufferType>
    [[nodiscard]] tl::expected<std::size_t, std::error_code>
    generate_ul_packets(CPlaneTransactionId tx_id, std::span<BufferType> buffers);

    /// Phase 2 (DL): serialize transaction-local DL C-plane sections.
    /// Each MBuf must have been pre-initialized with a chain-mbuf pool (via
    /// `MBuf::init_chain_pool`) sized to accommodate ext11 chaining; the
    /// generator does not allocate chain mbufs. VecBuf buffers need no setup.
    /// @param[in]     tx_id    Transaction workspace to serialize.
    /// @param[in,out] buffers  Output buffer span to write serialized packets into.
    /// @return Number of packets written, or error.
    template <CPlaneBuffer BufferType>
    [[nodiscard]] tl::expected<std::size_t, std::error_code>
    generate_dl_packets(CPlaneTransactionId tx_id, std::span<BufferType> buffers);

    /// Phase 3 (DL only): convert transaction-local DL C-plane data to
    /// PartialUplaneSlotInfo and emit neutral modulation-compression config
    /// records for every section whose modcomp_scaling is populated.
    ///
    /// The transaction's cell binding is taken from the prior prepare_dl call;
    /// `params` must be built for that same cell via
    /// `make_uplane_conversion_params`. Not const: clears and repopulates the
    /// transaction's slot-local modcomp entry vector.
    ///
    /// @param[in]  tx_id   Transaction workspace previously prepared for DL.
    /// @param[in]  params  U-plane conversion parameters for the transaction's cell.
    /// @param[out] out     Populated U-plane slot info for the DL slot. The
    ///                     caller owns both `out` and any
    ///                     `out.message_info[sym].mod_comp_params` backing
    ///                     storage it attaches; the latter must be attached
    ///                     when any converted section has modcomp_scaling.
    /// @return Span of modcomp config records on success (empty for
    ///         non-modcomp slots). The span is a view into the transaction's
    ///         slot-local modcomp_uplane_entries vector; it is invalidated by
    ///         any subsequent call that clears or repopulates that
    ///         transaction's slot data. Callers must copy the entries if they
    ///         need to outlive the next prepare/convert cycle. An error_code
    ///         is returned on transaction, validation, or packetization failure.
    [[nodiscard]] tl::expected<std::span<const ModCompUplaneConfigEntry>, std::error_code>
    convert_dl_cplane_to_uplane(
            CPlaneTransactionId tx_id,
            const UplaneConversionParams &params,
            PartialUplaneSlotInfo &out);

    /// Build UplaneConversionParams for a given cell.
    /// @param[in] cell_index Zero-based cell index.
    /// @return Conversion parameters for the specified cell, or
    ///         OranErrc::InvalidCellId if cell_index is out of range.
    [[nodiscard]] tl::expected<UplaneConversionParams, std::error_code>
    make_uplane_conversion_params(std::size_t cell_index) const;

    /// Update port mask configs for all cells. Re-validates eAxC counts and re-reserves slot data.
    /// @param[in] configs Per-cell port mask configs (must match cell count).
    /// @throws std::invalid_argument if size mismatch or eAxC count exceeds new port count.
    /// @pre No C-plane transaction is in flight. This method mutates every
    ///      cell's config and every transaction's slot_data, so callers must
    ///      fully quiesce all workers before invocation.
    void update_port_mask_configs(const std::vector<PortMaskConfig> &configs);

    /// Reset sent flags for a cell (e.g., on FH reconnect or cell reconfiguration).
    /// @param[in] cell_index Cell to reset.
    /// @pre No in-flight transaction targets `cell_index`. Transactions on
    ///      other cells may continue.
    void reset_bfw_sent_flags(std::size_t cell_index);

    /**
     * Replace one cell's config, flows, peers, and DBT.
     * A failure leaves the previous config, flows, and beam table in place.
     *
     * @param[in] cell_index Cell to replace.
     * @param[in] cell Replacement per-cell configuration.
     * @throws std::invalid_argument on a bad index, invalid MAC/MTU/eAxC, or DBT load failure.
     * @pre No in-flight transaction targets cell_index. Other cells may be in prepare/generate.
     */
    void replace_cell(std::size_t cell_index, CPlaneGeneratorCellConfig cell);

    /**
     * TDD symbol pattern installed for one cell.
     *
     * @param[in] cell_index Cell to query.
     * @return The pattern installed from the initial CONFIG.request, or an empty
     *         pattern when cell_index is out of range.
     */
    [[nodiscard]] const TddSymbolPattern &tdd_pattern(std::size_t cell_index) const noexcept;

    /**
     * Get the number of stored DBT beams for one cell.
     *
     * @param[in] cell_index Cell to query.
     * @return Number of stored DBT beams, or error if cell_index out of range.
     */
    [[nodiscard]] tl::expected<std::size_t, std::error_code>
    beam_count(std::size_t cell_index) const noexcept;

    /**
     * Check whether one cell has an allocated BFW sent-flag vector.
     *
     * @param[in] cell_index Cell to query.
     * @return True if the cell's BFW sent-flag vector is allocated, or error if cell_index out
     *         of range.
     */
    [[nodiscard]] tl::expected<bool, std::error_code>
    has_sent_flags(std::size_t cell_index) const noexcept;

private:
    enum class TransactionDirection : std::uint8_t {
        None,
        Uplink,
        Downlink,
    };

    struct TransactionState final {
        CPlaneSlotData slot_data;
        std::size_t cell_index{};
        TransactionDirection direction{TransactionDirection::None};
        bool prepared{};
        /// Cell bandwidth captured in `prepare_ul`, before a later `replace_cell`.
        std::uint16_t bandwidth_prbs{};
    };

    [[nodiscard]] tl::expected<TransactionState *, std::error_code>
    transaction(CPlaneTransactionId tx_id) noexcept;

    [[nodiscard]] tl::expected<const TransactionState *, std::error_code>
    transaction(CPlaneTransactionId tx_id) const noexcept;

    CPlaneGeneratorConfig config_;
    std::vector<ChannelFlowVec> flows_;
    std::vector<ChannelPeerVec> peers_;
    std::vector<TransactionState> transactions_;
    BfwStore bfw_store_;
};

} // namespace aerial::oran

#endif // AERIAL_ORAN_CPLANE_GENERATOR_HPP
