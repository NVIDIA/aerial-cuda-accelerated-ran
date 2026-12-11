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

#ifndef DBT_PDU_LAYOUT_HPP
#define DBT_PDU_LAYOUT_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#include <tl/expected.hpp>
#include <wise_enum/wise_enum.h>

namespace nv {

// SCF FAPI Digital Beam Table PDU (SCF 222 10.02 Table 3-32), as L2 sends it in CONFIG.request:
//   uint16_t numDigBeams, uint16_t numTXRUs,
//   numDigBeams x { uint16_t beamIdx, numTXRUs x { int16_t re, int16_t im } }
// packed, in host byte order.
inline constexpr std::size_t DBT_HEADER_BYTES = 2 * sizeof(std::uint16_t);   //!< numDigBeams + numTXRUs
inline constexpr std::size_t DBT_BEAM_IDX_BYTES = sizeof(std::uint16_t);      //!< beamIdx of one beam entry
inline constexpr std::size_t DBT_WEIGHT_BYTES = 2 * sizeof(std::int16_t);     //!< one (re, im) weight

/// Reason a DBT PDU was rejected. Use wise_enum::to_string for the log-friendly name.
WISE_ENUM_CLASS((DbtPduError, std::uint8_t),
    TooShort,          //!< shorter than the numDigBeams/numTXRUs header
    Truncated,         //!< shorter than numDigBeams beam entries of numTXRUs weights each
    BeamIdOutOfRange,  //!< a beamIdx outside the configured static beam ID range
    NoFronthaul);      //!< no fronthaul to store it in; reported by the store path, never by validate_dbt_pdu()

/// Static beam IDs a DBT PDU may use, both ends inclusive.
struct StaticBeamIdRange final {
    std::uint16_t first{}; //!< lowest accepted beamIdx
    std::uint16_t last{};  //!< highest accepted beamIdx
};

/// Why a DBT PDU was rejected, with the value that decided it.
struct DbtPduFault final {
    DbtPduError error{};
    std::uint64_t value{}; //!< bytes required (TooShort, Truncated) or the offending beamIdx (BeamIdOutOfRange)
};

/// Shape of a DBT PDU that passed validate_dbt_pdu(); every offset it yields is inside the PDU.
struct DbtPduLayout final {
    std::uint16_t num_beams{}; //!< numDigBeams
    std::uint16_t num_txrus{}; //!< numTXRUs: weights per beam

    /// Bytes of one beam entry: beamIdx plus its weights.
    [[nodiscard]] constexpr std::size_t beam_stride_bytes() const noexcept
    {
        return DBT_BEAM_IDX_BYTES + std::size_t{num_txrus} * DBT_WEIGHT_BYTES;
    }

    /// Offset of beam entry @p beam (its beamIdx field) from the start of the PDU.
    [[nodiscard]] constexpr std::size_t beam_offset(const std::uint16_t beam) const noexcept
    {
        return DBT_HEADER_BYTES + std::size_t{beam} * beam_stride_bytes();
    }

    /// Offset of the first weight of beam entry @p beam from the start of the PDU.
    [[nodiscard]] constexpr std::size_t weights_offset(const std::uint16_t beam) const noexcept
    {
        return beam_offset(beam) + DBT_BEAM_IDX_BYTES;
    }
};

/// Read a host-order uint16_t at @p offset; the caller guarantees offset + 2 <= pdu.size().
[[nodiscard]] inline std::uint16_t read_dbt_u16(const std::span<const std::uint8_t> pdu,
                                                const std::size_t offset) noexcept
{
    std::uint16_t value{};
    std::memcpy(&value, pdu.data() + offset, sizeof(value));
    return value;
}

/**
 * Validate a DBT PDU before any of it is stored.
 *
 * The PDU is accepted only if it holds every beam entry its header announces and every beamIdx
 * lies in @p beam_ids. Checking all of it first lets the caller store the table all-or-nothing.
 *
 * @param[in] pdu      DBT PDU bytes, exactly as long as the buffer L2 sent
 * @param[in] beam_ids Accepted static beam IDs
 * @return the PDU's layout, or why it was rejected
 */
[[nodiscard]] inline tl::expected<DbtPduLayout, DbtPduFault>
validate_dbt_pdu(const std::span<const std::uint8_t> pdu, const StaticBeamIdRange beam_ids) noexcept
{
    if (pdu.size() < DBT_HEADER_BYTES)
    {
        return tl::unexpected(DbtPduFault{DbtPduError::TooShort, DBT_HEADER_BYTES});
    }
    const DbtPduLayout layout{read_dbt_u16(pdu, 0), read_dbt_u16(pdu, sizeof(std::uint16_t))};

    // 64-bit so numDigBeams x numTXRUs from the wire cannot wrap.
    const std::uint64_t needed_bytes =
        DBT_HEADER_BYTES + std::uint64_t{layout.num_beams} * layout.beam_stride_bytes();
    if (needed_bytes > pdu.size())
    {
        return tl::unexpected(DbtPduFault{DbtPduError::Truncated, needed_bytes});
    }

    for (std::uint16_t beam = 0; beam < layout.num_beams; ++beam)
    {
        const std::uint16_t beam_id = read_dbt_u16(pdu, layout.beam_offset(beam));
        if (beam_id < beam_ids.first || beam_id > beam_ids.last)
        {
            return tl::unexpected(DbtPduFault{DbtPduError::BeamIdOutOfRange, beam_id});
        }
    }
    return layout;
}

/**
 * Bytes to allocate for one stored static beam.
 *
 * Static SE11 sections always carry @p static_bfw_ports weights per beam, so a beam with fewer
 * TXRUs is stored zero-padded to that many; a beam with more keeps all of its weights.
 *
 * @param[in] num_txrus        numTXRUs of the DBT PDU
 * @param[in] static_bfw_ports Weights per beam the static SE11 sender reads
 */
[[nodiscard]] constexpr std::size_t static_beam_weight_bytes(const std::uint16_t num_txrus,
                                                             const std::size_t static_bfw_ports) noexcept
{
    return std::max(std::size_t{num_txrus}, static_bfw_ports) * DBT_WEIGHT_BYTES;
}

} // namespace nv

#endif // DBT_PDU_LAYOUT_HPP
