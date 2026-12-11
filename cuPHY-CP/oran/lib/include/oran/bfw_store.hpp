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

#ifndef AERIAL_ORAN_BFW_STORE_HPP
#define AERIAL_ORAN_BFW_STORE_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <system_error>
#include <unordered_map>
#include <vector>

#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/oran_export.hpp"

namespace aerial::oran {

/// SDK default beam ID range boundaries
inline constexpr std::uint16_t DEFAULT_STATIC_BEAM_ID_START = 1;
inline constexpr std::uint16_t DEFAULT_STATIC_BEAM_ID_END = 16527;
inline constexpr std::uint16_t DEFAULT_DYNAMIC_BEAM_ID_START = 16528;
inline constexpr std::uint16_t DEFAULT_DYNAMIC_BEAM_ID_END = 32767;

/// Owned copy of one CONFIG.request DBT TLV payload. Stores the raw DBT PDU
/// bytes (4-byte header + beam records) so the config object owns its data
/// independent of the source CONFIG.request lifetime.
struct ORAN_EXPORT BfwDbtPduConfig final {
    std::vector<std::uint8_t> payload; //!< Raw DBT PDU bytes (header + beam records)

    [[nodiscard]] bool operator==(const BfwDbtPduConfig &) const = default;
};

/// Per-cell DBT config parsed from CONFIG.request. Aggregates one or more
/// `BfwDbtPduConfig` payloads that BfwStore appends into a single cell beam table.
struct ORAN_EXPORT BfwDbtConfig final {
    std::vector<BfwDbtPduConfig> pdus; //!< Owned per-PDU payloads

    [[nodiscard]] bool operator==(const BfwDbtConfig &) const = default;
};

/// Configuration for static BFW beam ID ranges.
/// Antenna port count and IQ bitwidth are derived from the DBT PDU at parse time
/// (numTXRUs field). Static BFW is always uncompressed 16-bit IQ.
struct ORAN_EXPORT BfwConfig final {
    std::uint16_t static_beam_id_start{DEFAULT_STATIC_BEAM_ID_START};   //!< First static beam ID
    std::uint16_t static_beam_id_end{DEFAULT_STATIC_BEAM_ID_END};       //!< Last static beam ID
    std::uint16_t dynamic_beam_id_start{DEFAULT_DYNAMIC_BEAM_ID_START}; //!< First dynamic beam ID
    std::uint16_t dynamic_beam_id_end{DEFAULT_DYNAMIC_BEAM_ID_END};     //!< Last dynamic beam ID
    bool send_once_per_beam{false}; //!< (send_static_bfw_wt_all_cplane=1 -> resend every slot).
                                    //!< Caller sources from runtime config/YAML.

    [[nodiscard]] bool operator==(const BfwConfig &) const = default;
};

/// Explicit sent-flag result for BFW lookups
enum class BfwSentStatus : std::uint8_t {
    NotInDbt,    //!< Beam ID not in the Digital Beam Table (predefined beam)
    NotYetSent,  //!< Beam is in DBT but has not been sent yet
    AlreadySent, //!< Beam has already been sent this cycle
};

/// Static BFW storage per cell.
/// Stores digitally beamformed weights from CONFIG.request DBT TLVs.
/// Each registered cell carries its own BfwConfig (beam-ID ranges, send policy).
///
/// @note Thread safety. All per-cell state (`beams`, `sent`, `config`, etc.)
///       is owned by a `CellBfwData` element inside a `std::vector` resized
///       exactly once by `register_cells()`. Each cell's map buckets and
///       sent-flag storage live on independent heap blocks, so:
///       - Operations targeting **different** `cell_index` values may run
///         concurrently on different threads (hot-path `get_weights` /
///         `get_sent_status` / `mark_sent`, and per-cell control-plane
///         `store_dbt_config` / `reset_sent_flags`).
///       - Operations on the **same** `cell_index` must be externally
///         serialized — neither the `unordered_map` nor `vector<bool>` are
///         safe for same-container concurrent read/write.
///       - `register_cells()` mutates the outer `cells_` vector itself and
///         must only be called at initialization, with no other operation in
///         flight.
class ORAN_EXPORT BfwStore final {
public:
    BfwStore() = default;

    /// Load an owned per-cell DBT config into BfwStore.
    /// Always clears the cell's existing DBT table and sent flags first. An empty
    /// `config.pdus` is success and leaves the cell unconfigured (used to drop
    /// stale beams from a previous load). Multiple PDU payloads append into one
    /// per-cell beam table. All PDUs in a single cell config must share the same
    /// `numTXRUs`. Beams duplicated across PDUs follow the existing overwrite
    /// behavior: the later PDU wins. On any failure (malformed payload, out-of-range
    /// beam, numTXRUs mismatch) the cell is left unconfigured.
    /// @param[in] cell_index Cell to load DBT config into
    /// @param[in] config     Owned per-cell DBT config
    /// @return Error code on failure
    [[nodiscard]] std::error_code
    store_dbt_config(std::size_t cell_index, const BfwDbtConfig &config);

    /// Pre-allocate per-cell storage with explicit per-cell BFW configs.
    /// @param[in] cell_configs One BfwConfig per cell.
    void register_cells(std::span<const BfwConfig> cell_configs);

    /// Convenience: pre-allocate `num_cells` cells all sharing `shared_config`.
    /// @param[in] num_cells     Number of cells to allocate
    /// @param[in] shared_config BFW config applied to every cell
    void register_cells(std::size_t num_cells, const BfwConfig &shared_config = {});

    /// Assign this cell's BfwConfig. Does not clear beams or sent flags.
    /// @return OranErrc::BfwCellIndexOutOfRange when cell_index is past the table.
    [[nodiscard]] std::error_code
    update_cell_config(std::size_t cell_index, const BfwConfig &config);

    /// Look up stored BFW weights for a beam on a specific cell.
    /// @param[in] cell_index Cell to query
    /// @param[in] beam_id Beam ID to look up
    /// @return Span of IQ data on success, or error if cell_index out of range
    [[nodiscard]] tl::expected<std::span<const std::uint8_t>, std::error_code>
    get_weights(std::size_t cell_index, std::uint16_t beam_id) const;

    /// @param[in] cell_index Cell to query
    /// @param[in] beam_id Beam ID to check
    /// @return Sent status on success, or error if cell_index out of range
    [[nodiscard]] tl::expected<BfwSentStatus, std::error_code>
    get_sent_status(std::size_t cell_index, std::uint16_t beam_id) const;

    /// Mark a beam as sent for a cell (used with send_once_per_beam).
    /// @param[in] cell_index Cell to mark
    /// @param[in] beam_id Beam ID to mark as sent
    /// @return Error if cell_index or beam_id out of range
    [[nodiscard]] std::error_code mark_sent(std::size_t cell_index, std::uint16_t beam_id);

    /// @param[in] cell_index Cell to query
    /// @return True if beams stored, or error if cell_index out of range
    [[nodiscard]] tl::expected<bool, std::error_code> is_configured(std::size_t cell_index) const;

    /// Clear all sent flags for a cell (call at cycle boundary).
    /// @param[in] cell_index Cell to reset
    /// @return Error if cell_index out of range
    [[nodiscard]] std::error_code reset_sent_flags(std::size_t cell_index);

    /// @param[in] cell_index Cell to query
    /// @return The cell's BFW configuration
    /// @throws std::out_of_range if cell_index >= registered cells
    [[nodiscard]] const BfwConfig &cell_config(std::size_t cell_index) const;

    /// @param[in] cell_index Cell to query
    /// @return Number of beams on success, or error if cell_index out of range
    [[nodiscard]] tl::expected<std::size_t, std::error_code>
    beam_count(std::size_t cell_index) const noexcept;

    /// @param[in] cell_index Cell to query
    /// @return True if the cell's sent-flag vector is allocated, or error if cell_index is out of
    ///         range
    [[nodiscard]] tl::expected<bool, std::error_code>
    has_sent_flags(std::size_t cell_index) const noexcept;

    /// Stored IQ weights for one beam (network-order, wire-ready).
    struct BeamData final {
        std::vector<std::uint8_t> iq; //!< Big-endian IQ pairs (2*numTXRUs*int16)
    };

    /// Per-cell BFW state: config + beam storage + sent flags.
    struct CellBfwData final {
        BfwConfig config{}; //!< Per-cell BFW beam-ID ranges and send policy
        std::unordered_map<std::uint16_t, BeamData> beams; //!< Beam ID -> IQ
        std::vector<bool> sent;       //!< Sent flags indexed by beam_id - beam_id_base
        std::uint16_t beam_id_base{}; //!< First beam ID (= static_beam_id_start)
        std::uint16_t num_txrus{};    //!< From DBT PDU numTXRUs
    };

    /// Build one cell's DBT state. The live table is not touched.
    /// @param[in] cell_index Index used only in failure logs.
    /// @param[in] config Beam-ID ranges applied before the load.
    /// @param[in] dbt PDU payloads. Empty clears beams in the returned state.
    /// @return Staged state, or an error when the DBT load fails.
    [[nodiscard]] tl::expected<CellBfwData, std::error_code>
    make_cell_state(std::size_t cell_index, const BfwConfig &config, const BfwDbtConfig &dbt) const;

    /// Install a staged cell state. No-throw move into the live table.
    /// @return OranErrc::BfwCellIndexOutOfRange when cell_index is past the table.
    [[nodiscard]] std::error_code commit_cell_state(std::size_t cell_index, CellBfwData state);

private:
    std::vector<CellBfwData> cells_;
};

/// Per-carrier BFW runtime context: beam-ID ranges, optional static-DBT store,
/// and cell index. Stable across slots for a given carrier.
struct ORAN_EXPORT BfwRuntimeConfig final {
    BfwConfig config{};       //!< Beam-ID ranges and send policy.
    BfwStore *store{};        //!< Optional: non-null when static DBT is in use.
    std::size_t cell_index{}; //!< Cell index for per-cell BfwStore operations.
};

} // namespace aerial::oran

WISE_ENUM_ADAPT(aerial::oran::BfwSentStatus, NotInDbt, NotYetSent, AlreadySent)

#endif // AERIAL_ORAN_BFW_STORE_HPP
