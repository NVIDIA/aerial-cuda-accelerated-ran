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

#ifndef AERIAL_ORAN_BFW_UTILS_HPP
#define AERIAL_ORAN_BFW_UTILS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <system_error>

#include <scf_5g_fapi.h>

#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/bfw_store.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/oran_export.hpp"

namespace aerial::oran {

// Forward declarations
struct OranCPlaneSectionInfo;
struct CPlaneSlotData;
struct OranCPlaneConfig;
struct BfwSlotState;

// ============================================================================
// LayerOrder
// ============================================================================

/// Dense layer-to-port mapping for a UE group's BFW buffer.
/// layer_to_port[i] = port bit position for layer i in the GPU buffer.
/// Built by the caller to match cuPHY UE group setup order.
class ORAN_EXPORT LayerOrder final {
public:
    LayerOrder() = default;

    /// Construct with explicit layer-to-port mapping.
    /// @param[in] layers Layer-to-port mapping array
    /// @pre num_layers <= MAX_BEAM_MAPPING_PORTS
    explicit LayerOrder(std::span<const std::uint8_t> layers) noexcept
            : num_layers_(static_cast<std::uint8_t>(
                      std::min(layers.size(), static_cast<std::size_t>(MAX_BEAM_MAPPING_PORTS)))) {
        std::copy_n(layers.begin(), num_layers_, layer_to_port_.begin());
    }

    /// Find dense layer index for a given port bit. O(n), n <= MAX_BEAM_MAPPING_PORTS.
    /// @param[in] port_bit Antenna port bit position to look up
    /// @return Layer index, or num_layers() if not found
    [[nodiscard]] std::uint8_t layer_for_port(std::uint8_t port_bit) const noexcept {
        const auto *const it =
                std::find(layer_to_port_.begin(), layer_to_port_.begin() + num_layers_, port_bit);
        return (it != layer_to_port_.begin() + num_layers_)
                       ? static_cast<std::uint8_t>(std::distance(layer_to_port_.begin(), it))
                       : num_layers_;
    }

    /// @return Number of layers in the mapping
    [[nodiscard]] std::uint8_t num_layers() const noexcept { return num_layers_; }

private:
    std::array<std::uint8_t, MAX_BEAM_MAPPING_PORTS> layer_to_port_{};
    std::uint8_t num_layers_{};
};

// ============================================================================
// DynamicBfwSource
// ============================================================================

/// Completed SDK/L1 BFW metadata used to bind one UE allocation to its coefficient buffer.
struct ORAN_EXPORT DynamicBfwCompletionRecord final {
    std::uint16_t target_pdu_index{}; //!< FAPI BFW pduIndex (UE-group order); advisory
    std::uint16_t rnti{};             //!< UE RNTI from the BFW CVI

    std::uint16_t rb_start{}; //!< CVI PRB range start
    std::uint16_t rb_size{};  //!< CVI PRB range size
    std::uint16_t num_prgs{}; //!< Number of PRG bundles in buffer
    std::uint16_t prg_size{}; //!< PRBs per PRG

    std::array<std::uint8_t, MAX_BEAM_MAPPING_PORTS>
            ue_layer_indices{};      //!< UE-local layer to shared group-layer index
    std::uint8_t layer_base{};       //!< First group-layer index for this UE
    std::uint8_t num_layers{};       //!< UE layer count
    std::uint8_t group_num_layers{}; //!< Total layers in the shared BFW group

    const std::uint8_t *host_bfws{};   //!< SDK/L1-owned host coefficient buffer
    const std::uint8_t *device_bfws{}; //!< SDK/L1-owned device coefficient buffer
    std::uint64_t host_bfws_iova{};    //!< Optional base IOVA; 0 means resolve at attach time
    std::uint64_t device_bfws_iova{};  //!< Optional base IOVA; 0 means resolve at attach time

    std::uint16_t num_antenna_ports{}; //!< nGnbAnt (L_TRX)
    std::uint8_t bfw_iq_bitwidth{};    //!< BFP bit width (e.g., 9)
};

/// Current-slot FAPI allocation identity used to bind a completed SDK BFW record.
struct ORAN_EXPORT DynamicBfwDescriptorRequest final {
    std::uint16_t target_pdu_index{}; //!< PDSCH/PUSCH-only ordinal; disambiguator only
    std::uint16_t rnti{};             //!< UE RNTI from the FAPI PDU
    std::uint16_t rb_start{};         //!< Requested PRB range start
    std::uint16_t rb_size{};          //!< Requested PRB range size
    std::uint8_t num_layers{};        //!< UE layer count for this allocation
    std::uint8_t start_symbol{};      //!< Starting OFDM symbol
    std::uint8_t num_symbols{};       //!< Number of OFDM symbols
    std::uint64_t port_mask{};        //!< Antenna ports covered by the section
};

/// Framework transaction-local descriptor. The coefficient buffers are owned
/// by SDK/L1 and must remain valid until generate_*_packets() has completed
/// and the caller has sent or freed the generated mbufs.
///
/// @note `device_bfws` is consumed by the DL chaining path via
///       `MBuf::attach_external`, which resolves the pointer to an I/O
///       virtual address via `rte_mem_virt2iova`. That requires the buffer
///       to be DPDK/IOMMU translatable (e.g. DPDK-registered memory or
///       pinned memory registered for DMA). A raw, unregistered CUDA device
///       pointer is NOT supported and will be rejected at attach time with
///       `std::errc::bad_address`. Callers that cannot supply a translatable
///       device pointer must leave `device_bfws` null and supply `host_bfws`
///       instead; the chaining path will fall back to the host buffer.
struct ORAN_EXPORT DynamicBfwSource final {
    const std::uint8_t *host_bfws{};   //!< Pinned host memory (inline memcpy path)
    const std::uint8_t *device_bfws{}; //!< DPDK/IOMMU-translatable device memory
                                       //!< (chaining path); nullptr falls back to host_bfws
    std::uint64_t host_bfws_iova{};    //!< Optional base IOVA for host_bfws; 0 resolves on attach
    std::uint64_t device_bfws_iova{};  //!< Optional base IOVA for device_bfws; 0 resolves on attach

    std::uint8_t layer_base{};       //!< First group-layer index for this UE
    std::uint8_t group_num_layers{}; //!< Total layers in the shared BFW group

    std::uint16_t start_prb{};   //!< PRB range start
    std::uint16_t num_prbs{};    //!< PRB range size
    std::uint8_t start_symbol{}; //!< Starting OFDM symbol
    std::uint8_t num_symbols{};  //!< Number of OFDM symbols

    std::uint16_t num_prgs{};          //!< Number of PRG bundles in buffer
    std::uint16_t prg_size{};          //!< PRBs per PRG
    std::uint16_t bfw_iq_size{};       //!< Compressed IQ bytes per bundle (without BFP exponent)
    std::uint16_t num_antenna_ports{}; //!< nGnbAnt (L_TRX)
    std::uint8_t bfw_iq_bitwidth{};    //!< BFP bit width (e.g., 9)
    LayerOrder layer_order;            //!< Dense layer -> port bit mapping

    /// @return Per-PRG stride in the inline buffer = bfw_iq_size + 1 (exponent + IQ)
    [[nodiscard]] constexpr std::size_t inline_stride() const noexcept {
        return static_cast<std::size_t>(bfw_iq_size) + 1;
    }

    /// @return Per-PRG stride in the chaining buffer = bfw_iq_size + 3 (exponent + beamId + IQ)
    [[nodiscard]] constexpr std::size_t chaining_stride() const noexcept {
        return static_cast<std::size_t>(bfw_iq_size) + 3;
    }
};

/// @param[in] lhs First dynamic BFW source descriptor.
/// @param[in] rhs Second dynamic BFW source descriptor.
/// @return true when both sources can share one dynamic Ext11 section shape.
///
/// The dynamic chaining path indexes coefficient buffers from the source PRB
/// range and PRG count, so those fields must match the representative source
/// used for the shared section header.
[[nodiscard]] ORAN_EXPORT bool dynamic_sources_have_same_ext11_shape(
        const DynamicBfwSource &lhs, const DynamicBfwSource &rhs) noexcept;

/// Dynamic ext11 section parameters derived from the owning section/chunk.
struct ORAN_EXPORT DynamicBfwExt11Params final {
    std::uint64_t port_mask{};             //!< Antenna ports covered by this section
    std::uint16_t num_prbc{};              //!< Number of PRBs in the section
    std::uint16_t start_prbc{};            //!< Starting PRB index of the section
    std::uint16_t dynamic_beam_id_start{}; //!< Lower bound for allocated bundle beam IDs
    std::uint16_t dynamic_beam_id_end{};   //!< Upper bound for allocated bundle beam IDs
};

// ============================================================================
// PerPortBfwInfo
// ============================================================================

/// Per-port BFW data for both static and dynamic paths.
/// Same pattern as beam_mapping for per-port beamId patching.
struct PerPortBfwInfo final {
    std::uint16_t bundle_beam_id{}; //!< Static: first L2 bundle beam ID. Dynamic: synthetic base.
    const std::uint8_t *bfw_iq{};   //!< Static: base-bundle IQ from BfwStore. Dynamic: nullptr.
    std::uint16_t bfw_iq_size{};    //!< Static: IQ size per bundle. Dynamic: 0.
    const BfwStore *static_bfw_store{};  //!< Static: store used for per-bundle IQ lookup.
    std::size_t static_bfw_cell_index{}; //!< Static: cell index for `static_bfw_store`.
    std::uint8_t layer_index{};          //!< Dynamic: layer index into DynamicBfwSource.
                                         //!< Only valid when disable_bfws == false.
    bool disable_bfws{};                 //!< True = skip ext11 for this port
};

// ============================================================================
// BfwSlotParams
// ============================================================================

/// Per-slot BFW inputs. Separate from `BfwRuntimeConfig` (stable per carrier).
///
/// Completion records are direction-specific for the current slot transaction.
/// For a given direction, callers must not provide duplicate records with the
/// same PDU/RNTI identity and overlapping RB ranges; the conversion path treats
/// such matches as ambiguous.
///
/// Lifetimes:
/// - `completion_records` must remain valid for the duration of the prepare call.
/// - Buffers referenced by the resulting dynamic BFW descriptors on the chained DL
///   path (`chaining_enabled = true`) are zero-copied into chain mbufs and read
///   by the NIC asynchronously during TX. They must remain valid until TX
///   completion. Allocating them from a NIC-owned mempool keeps them alive
///   automatically: NIC tear-down stops the port before freeing mempools.
/// - On the inline path (`chaining_enabled = false`) the bytes are copied; release
///   after `send_*_cplane` returns is fine.
struct ORAN_EXPORT BfwSlotParams final {
    std::span<const DynamicBfwCompletionRecord>
            completion_records;                 //!< Previous-slot dynamic BFW completions
    std::uint16_t slot_dynamic_beam_id_start{}; //!< Absolute dynamic beam-ID counter start
    bool chaining_enabled{};                    //!< DL chaining mode
};

// ============================================================================
// BfwExt11Wire
// ============================================================================

/// ext11 section info: wire-ready header (bytes 0-5) + section metadata.
///
/// Wire header layout (bytes 0-5, memcpy'd to packet):
///   byte 0:    ext common header: ef(1) + extType(7) = 0x0B for ext11
///   byte 1-2:  extLen (uint16_t, big-endian, in 32-bit words)
///   byte 3:    disableBFWs(1) + RAD(1) + reserved(6)
///   byte 4:    numBundPrb (uint8_t)
///   byte 5:    bfwCompHdr
struct ORAN_EXPORT BfwExt11Wire final {
    static constexpr std::size_t HEADER_SIZE = 6;       //!< Wire header size in bytes
    static constexpr std::size_t NUM_BUND_PRB_BYTE = 4; //!< header[] index of numBundPrb

    std::array<std::uint8_t, HEADER_SIZE> header{}; //!< Wire-ready header bytes 0-5

    const std::uint8_t *bfw_iq{}; //!< Static: BfwStore pointer. Dynamic: nullptr.
    std::uint16_t bfw_iq_size{};  //!< IQ bytes per bundle
    std::uint16_t num_bundles{};  //!< Number of PRB bundles
    bool static_bfw{};            //!< True = static (inline from BfwStore), false = dynamic

    /// Index into the DynamicBfwSource span passed to prepare_dl/ul.
    /// Only meaningful when static_bfw == false.
    std::optional<std::uint16_t> bfw_source_index;

    /// PRG size used to map a wire bundle back to its source PRG.
    /// Static: FAPI BF PDU prg_size (0 means extraction didn't set it).
    /// Dynamic: set by populate_dynamic. A value wider than numBundPrb
    /// (8-bit cap, 255) tiles into several wire bundles. Those bundles
    /// share one PRG only when static_bfw_num_prgs is 1.
    std::uint16_t static_bfw_prg_size{};

    /// Static: FAPI BF PDU num_prgs (carried via PrbChunk).
    /// Dynamic: source PRG count passed to populate_dynamic. The 255-PRB
    /// tiles repeat that PRG only when this is 1; otherwise bundle i is PRG i.
    std::uint16_t static_bfw_num_prgs{};

    /// Populate for static BFW (uncompressed, may have multiple bundles).
    /// @param[in] num_prbc  Number of PRBs in the section
    /// @param[in] prg_size  PRBs per PRG bundle
    /// @param[in] bfw_iq_bitwidth IQ bit width (16 for static)
    /// @param[in] iq_size   IQ bytes per bundle
    /// @return OranErrc::InvalidParameter if both num_prbc and prg_size are zero
    [[nodiscard]] std::error_code populate_static(
            std::uint16_t num_prbc,
            std::uint16_t prg_size,
            std::uint8_t bfw_iq_bitwidth,
            std::uint16_t iq_size);

    /// Populate for dynamic BFW (BFP compressed, multiple bundles).
    /// @param[in] num_prbc        Number of PRBs in the section
    /// @param[in] prg_size        PRBs per PRG bundle
    /// @param[in] bfw_iq_bitwidth BFP bit width (e.g. 9)
    /// @param[in] iq_size         Compressed IQ bytes per bundle
    /// @param[in] num_prg_bundles Source PRG count. A PRG wider than the
    ///                            255-PRB numBundPrb cap is tiled into
    ///                            ceil(num_prbc/255) wire bundles that repeat it.
    /// @param[in] source_index    Index into DynamicBfwSource span
    void populate_dynamic(
            std::uint16_t num_prbc,
            std::uint16_t prg_size,
            std::uint8_t bfw_iq_bitwidth,
            std::uint16_t iq_size,
            std::uint16_t num_prg_bundles,
            std::uint16_t source_index) noexcept;

    /// Decoded header fields for testing/debug.
    struct HeaderFields final {
        std::uint8_t ext_type{};       //!< Extension type (should be 11)
        std::uint16_t ext_len_words{}; //!< Extension length in 32-bit words
        bool disable_bfws{};           //!< disableBFWs flag
        std::uint8_t rad{};            //!< RAD flag
        std::uint8_t num_bund_prb{};   //!< numBundPrb field
        std::uint8_t bfw_comp_meth{};  //!< BFW compression method
        std::uint8_t bfw_iq_width{};   //!< BFW IQ bit width
    };

    /// @return Decoded header fields from the wire bytes
    [[nodiscard]] HeaderFields extract() const noexcept;
};

static_assert(
        sizeof(BfwExt11Wire::header) == BfwExt11Wire::HEADER_SIZE,
        "BfwExt11Wire header must be exactly 6 bytes");

// ============================================================================
// StaticBfwResult
// ============================================================================

enum class StaticBfwResult : std::uint8_t {
    Ext11Populated,
    PredefinedBeam,
    AlreadySent,
};

// ============================================================================
// Free functions
// ============================================================================

/// Parse DBT TLVs from a CONFIG.request into an owned `BfwDbtConfig`.
/// Each DBT TLV's payload is deep-copied into a `BfwDbtPduConfig`, so the result
/// is independent of the original CONFIG.request / L2 IPC buffer lifetime.
/// Absence of DBT TLVs is success and returns an empty config.
/// @param[in] config   FAPI CONFIG.request message containing vendor TLVs.
/// @param[in] body_len Size in bytes of the vendor-specific body in @p config,
///                     i.e. the payload starting at `scf_fapi_config_request_body_t`.
///                     Must be at least `offsetof(scf_fapi_config_request_body_t, tlvs)`;
///                     otherwise the walk would underflow. Each discovered DBT TLV must
///                     further fit in its own advertised length (the 4-byte DBT header
///                     plus `numDigBeams × (2 + numTXRUs × 4)` of payload); mismatches
///                     are rejected.
/// @param[in] data_buf Optional out-of-line CONFIG data buffer. Parsed as one DBT PDU
///                     only when the CONFIG body contains a zero-length DBT TLV marker.
/// @return Owned per-cell DBT config on success, or an error message describing the
///         parse failure.
[[nodiscard]] ORAN_EXPORT tl::expected<BfwDbtConfig, std::string> make_bfw_dbt_config(
        const scf_fapi_config_request_msg_t &config,
        std::size_t body_len,
        std::span<const std::uint8_t> data_buf = {});

/// Whether a missing identity-matching completion record should log an error.
/// Other failures (ambiguous match, RB coverage, invalid record) always log.
enum class MissingCompletionLogPolicy { LogError, Suppress };

/// RNTI and PRB range of one current-slot data allocation. Used to see which
/// BFW records are already claimed when a single CVI RNTI disagrees with its
/// data PDU. BFW pduIndex and the data-PDU ordinal are different numbering
/// spaces and are not compared here.
struct ORAN_EXPORT DynamicBfwAllocationId final {
    std::uint16_t rnti{};
    std::uint16_t rb_start{};
    std::uint16_t rb_size{};
};

/**
 * Find the completed SDK BFW record matching a UE allocation and append a
 * transaction-local source descriptor to @p bfw.
 * Binding is by RNTI + covering CVI RB range. `target_pdu_index` is used only when
 * more than one record covers that same RNTI (live CVI stores FAPI BFW pduIndex,
 * which is not the current-slot PDSCH/PUSCH ordinal).
 * When no record has the request RNTI, the request binds only if the other
 * allocations in @p slot_allocations already claim every covering record except
 * one, and this request is the only unmatched allocation in that group.
 *
 * @param[in] completion_records Previous-slot SDK dynamic BFW completion records for one
 *                               direction. Duplicate overlapping matches for the same RNTI
 *                               (and pdu index, when needed to disambiguate) are rejected.
 * @param[in,out] bfw Per-slot BFW state receiving the source descriptor
 * @param[in] request Current-slot allocation identity and section port mask
 * @param[in] log_policy LogError logs when no identity-matching record exists.
 *                       Suppress skips that not-found log only.
 * @param[in] slot_allocations All dynamic-BFW data allocations in this slot,
 *                             including @p request. Empty disables the leftover bind.
 * @return Index of the appended descriptor in `bfw.dynamic_source_descriptors`.
 * @retval OranErrc::InvalidParameter Request, match, or descriptor state is invalid, or
 *         `bfw.dynamic_bfw_enabled` is false.
 * @retval OranErrc::DynamicBfwCompletionRecordNotFound No matching completion record exists.
 * @retval OranErrc::InsufficientBuffers No descriptor slot remains.
 */
[[nodiscard]] ORAN_EXPORT tl::expected<std::uint16_t, std::error_code>
append_dynamic_bfw_source_descriptor(
        std::span<const DynamicBfwCompletionRecord> completion_records,
        BfwSlotState &bfw,
        const DynamicBfwDescriptorRequest &request,
        MissingCompletionLogPolicy log_policy = MissingCompletionLogPolicy::LogError,
        std::span<const DynamicBfwAllocationId> slot_allocations = {});

[[nodiscard]] ORAN_EXPORT tl::expected<std::uint16_t, std::error_code>
dynamic_source_index_for_section_port(const OranCPlaneSectionInfo &section, std::uint8_t ap_idx);

/**
 * Source-relative PRG index of @p start_prbc.
 *
 * Floor-divides the PRB delta from @p source.start_prb by @p source.prg_size.
 * Mux and MTU splits may start inside a PRG; the containing PRG is used.
 *
 * @param[in] source Dynamic BFW source providing start_prb and prg_size.
 * @param[in] start_prbc Section or fragment start PRB.
 * @return Source-relative PRG index on success.
 * @retval OranErrc::InvalidParameter @p source.prg_size is zero or @p start_prbc
 *         is before @p source.start_prb.
 */
[[nodiscard]] ORAN_EXPORT tl::expected<std::uint16_t, std::error_code>
dynamic_bfw_source_prg_offset(const DynamicBfwSource &source, std::uint16_t start_prbc);

/// Populate static BFW ext11 on a section with per-port beam resolution.
[[nodiscard]] ORAN_EXPORT tl::expected<StaticBfwResult, std::error_code> populate_static_bfw_ext11(
        BfwStore &store,
        std::size_t cell_index,
        std::uint64_t port_mask,
        const BeamMapping &beam_mapping,
        OranCPlaneSectionInfo &section,
        std::uint16_t num_prbc,
        std::uint16_t prg_size);

/// Populate dynamic BFW ext11 on a section and fill per-port info.
/// @param[in]     source                 Dynamic BFW source descriptor for this UE group.
/// @param[in,out] section                Section to populate with ext11 wire state and per-port
/// info. `dynamic_bfw_source_mode` must be Scalar or PerPort before the call; `bfw_source_index`
/// is the scalar/representative source index.
/// @param[in,out] slot_data              Per-slot BFW tracking state (beam-ID counter, port
/// seen/beam-id tables).
/// @param[in]     params                 Dynamic ext11 section and beam-ID parameters.
[[nodiscard]] ORAN_EXPORT tl::expected<bool, std::error_code> populate_dynamic_bfw_ext11(
        const DynamicBfwSource &source,
        OranCPlaneSectionInfo &section,
        CPlaneSlotData &slot_data,
        const DynamicBfwExt11Params &params);

/// Post-pass: apply BFW ext11 to all sections in slot_data.
[[nodiscard]] ORAN_EXPORT std::error_code
apply_bfw_ext11_to_sections(const OranCPlaneConfig &config, CPlaneSlotData &slot_data);

} // namespace aerial::oran

WISE_ENUM_ADAPT(aerial::oran::StaticBfwResult, Ext11Populated, PredefinedBeam, AlreadySent)

#endif // AERIAL_ORAN_BFW_UTILS_HPP
