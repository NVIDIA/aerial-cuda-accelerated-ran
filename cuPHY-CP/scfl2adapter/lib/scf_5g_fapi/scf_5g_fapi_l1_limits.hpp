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

#if !defined(SCF_5G_FAPI_L1_LIMITS_HPP_INCLUDED_)
#define SCF_5G_FAPI_L1_LIMITS_HPP_INCLUDED_

/**
 * @file scf_5g_fapi_l1_limits.hpp
 * @brief Per-slot L1 PDU-limit admission and drop reporting.
 *
 * Each channel has a per-slot L1 capacity. A PDU over that capacity is
 * rejected, and every rejection is recorded so that the drops can be reported
 * per (cell, FAPI request) once the slot has been parsed.
 *
 * A channel enforces its capacity in one of two ways, fixed at compile time:
 * - Enforcement::HeaderQuota: L1AdmissionPlan grants each message a quota from
 *   the PDU counts in its request, and the message admits its first `quota`
 *   PDUs of the channel.
 * - Enforcement::RunningCount: admitted PDUs are counted per cell or cell group,
 *   and a PDU is admitted while the count is below the capacity.
 *
 * Header-only, with no logging, nvIPC or CUDA calls.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include <wise_enum/wise_enum.h>

#include "aerial/casts/casts.hpp"              // aerial::casts::assume_cast
#include "aerial/containers/static_vector.hpp" // aerial::static_vector
#include "nv_cell_id_types.hpp"                // nv::PhyCellId
#include "nv_fapi_tti_pdu_counts.hpp"          // nv::NvDlTtiPduCounts, nv::NvUlTtiPduCounts
#include "scf_5g_fapi.h"
#include "slot_command/slot_command.hpp"

namespace scf_5g_fapi
{

// ---------------------------------------------------------------------------
// Vocabulary
// ---------------------------------------------------------------------------

/// Verdict for one PDU.
WISE_ENUM_CLASS((Admission, std::uint8_t), Admitted, Rejected);

/// What a channel's capacity is counted over.
WISE_ENUM_CLASS((LimitScope, std::uint8_t),
    Cell,          //!< Each cell has its own capacity.
    CellGroup,     //!< One capacity shared by every cell of the group.
    CellAndGroup); //!< A capacity per cell, and one for the cell group.

/// FAPI request that carried a PDU.
WISE_ENUM_CLASS((FapiRequest, std::uint8_t), DlTti, UlTti, UlDci);

/// How a channel enforces its capacity (see the file comment).
WISE_ENUM_CLASS((Enforcement, std::uint8_t), HeaderQuota, RunningCount);

/// One value per (channel, request) with an L1 limit; also the channel's bit
/// in the dropped-channel mask.
WISE_ENUM_CLASS((L1Channel, std::uint8_t), Ssb, Pdcch, PdcchUlDci, Pdsch, Csirs, Pusch, Pucch, Srs, Prach);

/// Cache-line size for false-sharing prevention. A compile-time constant,
/// because GCC's -Werror=interference-size rejects
/// std::hardware_destructive_interference_size, whose value can vary with
/// -mtune/-mcpu. Both ARM Grace and x86-64 use 64-byte lines.
inline constexpr std::size_t CPU_CACHE_LINE_SIZE = 64U;

/// Messages per FAPI request type in one slot.
inline constexpr std::size_t L1_MAX_STORED_MSGS = static_cast<std::size_t>(MAX_CELLS_PER_SLOT);

/// Identities kept per channel and slot: rejected PDUs, and the truncated DCIs of
/// PDCCH PDUs past the report budget. Drop counts stay exact past this; only the
/// identity list stops growing.
inline constexpr std::size_t L1_MAX_DROP_RECORDS = 256U;

/// PUCCH formats 0 to 4.
inline constexpr std::size_t L1_PUCCH_FORMATS = 5U;

#if defined(SCF_FAPI_10_04)
/// 10.04 requests carry per-type PDU counts, so channels enforce through quotas.
inline constexpr Enforcement L1_DEFAULT_ENFORCEMENT = Enforcement::HeaderQuota;
#else
/// 10.02 requests carry no per-type PDU counts, so channels count PDU by PDU.
inline constexpr Enforcement L1_DEFAULT_ENFORCEMENT = Enforcement::RunningCount;
#endif

/// Identity of one rejected PDU, as the ERROR.indication extension lists it.
struct RejectedPdu final
{
    std::uint16_t pdu_type{};  //!< FAPI PDU type, e.g. DL_TTI_PDU_TYPE_SSB.
    std::uint16_t rnti{};      //!< RNTI, or 0 for a PDU without one.
    std::uint16_t pdu_index{}; //!< FAPI PDU index, or 0 for a PDU without one.
};

// ---------------------------------------------------------------------------
// Per-channel limits
// ---------------------------------------------------------------------------
//
// One traits type per (channel, request):
//   Pdu, Count          The FAPI PDU, and the admitted-count type; the capacity must fit Count.
//   CHANNEL, REQUEST    The channel, and the request whose report lists its drops.
//   SCOPE, CAPACITY     What the capacity is counted over, and the capacity: per cell for Cell
//                       and CellAndGroup, for the whole group for CellGroup.
//   GROUP_CAPACITY      CellAndGroup only: the cell-group capacity.
//   ENFORCEMENT         HeaderQuota or RunningCount.
//   ERROR_CODE          The channel's ERROR.indication code.
//   MAX_RECORDS         Identities kept per slot; 0 when the request's report lists none.
// Optional members:
//   identity(pdu), identity(pdu, pdu_bytes)
//                       One of them is required when MAX_RECORDS > 0. The second form reads
//                       past the fixed PDU body only within the PDU's pdu_bytes.
//   fits(pdu, pdu_bytes) A per-PDU bound that PDU counts cannot express; reads only within pdu_bytes.
//   weight(pdu), WEIGHT_CAPACITY
//                       A per-PDU weight, drawn from a cell-group pool of WEIGHT_CAPACITY.
//   report_amount(pdu), REPORT_BUDGET
//                       A per-cell budget of PDU amounts. A PDU that goes past it is reported
//                       like a dropped PDU, but is still admitted.
//   for_each_flagged_identity(pdu, pdu_bytes, fn)
//                       Required with REPORT_BUDGET: the identities listed for a PDU that goes
//                       past the budget.
//   drop_amount(pdu, cause)
//                       What a rejected PDU adds to the drops; one per PDU when absent.
//   Budget              The traits type whose capacity (and weight pool) this one draws on.
//   key(pdu), KEYS      Counts kept per key, each against its own configured capacity.

/// SSB/PBCH: CUPHY_SSB_MAX_SSBS_PER_CELL_PER_SLOT per cell.
struct SsbL1Limit final
{
    using Pdu   = scf_fapi_ssb_pdu_t;
    using Count = std::uint16_t;
    static constexpr L1Channel              CHANNEL     = L1Channel::Ssb;
    static constexpr FapiRequest            REQUEST     = FapiRequest::DlTti;
    static constexpr LimitScope             SCOPE       = LimitScope::Cell;
    static constexpr Enforcement            ENFORCEMENT = L1_DEFAULT_ENFORCEMENT;
    static constexpr std::uint32_t          CAPACITY    = CUPHY_SSB_MAX_SSBS_PER_CELL_PER_SLOT;
    static constexpr scf_fapi_error_codes_t ERROR_CODE  = SCF_FAPI_SSB_PBCH_L1_LIMIT_EXCEEDED;
    static constexpr std::size_t            MAX_RECORDS = L1_MAX_DROP_RECORDS;

    [[nodiscard]] static constexpr RejectedPdu identity(const Pdu& /*pdu*/) noexcept
    {
        return {.pdu_type = DL_TTI_PDU_TYPE_SSB};
    }
};

/// Why a rejected PDU was refused, as drop_amount() counts it.
enum class RejectCause : std::uint8_t
{
    DciList, ///< The cell group's DCI list had no room for the PDU's DCIs.
    Other,   ///< Refused for its CORESET count, its quota, or its bytes.
};

/// PDCCH in DL_TTI: CUPHY_PDCCH_N_MAX_CORESETS_PER_CELL PDUs (CORESETs) per
/// cell, and the DCIs of the whole cell group within the slot command's DCI
/// list. A PDU is admitted or rejected whole by its CORESET count and by the
/// room its DCIs find in that list. As in the legacy path (getDciToProcess,
/// validate_pdcch_pdu_l1_limits), a PDU with more than
/// CUPHY_PDCCH_MAX_DCIS_PER_CORESET DCIs is not rejected: its DCIs are
/// truncated, and only the DCIs it keeps count against the list. The DCIs a
/// cell's PDUs declare are counted against REPORT_BUDGET, and a PDU that goes
/// past it is reported but still processed. Its listed identities are the DCIs
/// it truncates, as the legacy path records them.
///
/// The boundary differs from the legacy path on purpose. validate_pdcch_pdu_l1_limits
/// admits a PDU only while dci_parsed + num_dl_dci < budget, so it also flags the PDU
/// that brings a cell to exactly REPORT_BUDGET. Here a PDU is flagged only when it
/// takes the cell's declared DCIs past REPORT_BUDGET, so a cell may declare
/// REPORT_BUDGET DCIs in all, and its ERROR.indication fires one DCI later than the
/// legacy one would.
struct PdcchL1Limit
{
    using Pdu   = scf_fapi_pdcch_pdu_t;
    using Count = std::uint16_t;
    static constexpr L1Channel              CHANNEL     = L1Channel::Pdcch;
    static constexpr FapiRequest            REQUEST     = FapiRequest::DlTti;
    static constexpr LimitScope             SCOPE       = LimitScope::Cell;
    static constexpr Enforcement            ENFORCEMENT = L1_DEFAULT_ENFORCEMENT;
    static constexpr std::uint32_t          CAPACITY    = CUPHY_PDCCH_N_MAX_CORESETS_PER_CELL;
    static constexpr scf_fapi_error_codes_t ERROR_CODE  = SCF_FAPI_PDCCH_L1_LIMIT_EXCEEDED;
    static constexpr std::size_t            MAX_RECORDS = L1_MAX_DROP_RECORDS;
    /// DCIs the cell group's DCI list holds, shared by DL_TTI and UL_DCI.
    static constexpr std::uint32_t WEIGHT_CAPACITY =
        static_cast<std::uint32_t>(std::tuple_size_v<slot_command_api::dci_param_list>);

    /// DCIs a cell's PDUs may declare before the report flags them: the legacy per-cell DCI
    /// budget, flagged only once it is exceeded, not on reaching it (see above).
    static constexpr std::uint32_t REPORT_BUDGET =
        static_cast<std::uint32_t>(CUPHY_PDCCH_MAX_DCIS_PER_CORESET) * CUPHY_PDCCH_N_MAX_CORESETS_PER_CELL;

    /**
     * Weight of a PDU in the cell group's DCI list.
     *
     * cuPHY sizes each CORESET's DCI buffers for CUPHY_PDCCH_MAX_DCIS_PER_CORESET
     * DCIs, and the legacy path keeps only that many of a PDU's DCIs. The weight
     * is therefore the DCIs the PDU takes, not the DCIs it declares.
     *
     * @param[in] pdu  The PDU.
     *
     * @return The PDU's kept DCI count: one list entry per DCI taken.
     */
    [[nodiscard]] static constexpr std::uint32_t weight(const Pdu& pdu) noexcept
    {
        return std::min<std::uint32_t>(pdu.num_dl_dci, CUPHY_PDCCH_MAX_DCIS_PER_CORESET);
    }

    /**
     * Amount of a PDU counted against REPORT_BUDGET.
     *
     * @param[in] pdu  The PDU.
     *
     * @return The DCIs the PDU declares, as the legacy path counts them.
     */
    [[nodiscard]] static constexpr std::uint32_t report_amount(const Pdu& pdu) noexcept { return pdu.num_dl_dci; }

    /**
     * What a rejected PDU adds to the drops, counted as the legacy path's ERROR.indication
     * does (coreset_errors + dci_errors). A PDU refused for its CORESET (its count or the
     * quota) adds one for the CORESET and its DCIs. A PDU refused for room in the cell
     * group's DCI list adds its DCIs.
     *
     * Two choices are made here on purpose:
     * - A PDU that the DCI list and the CORESET count would both refuse is counted as a
     *   list refusal: the list is checked first and the count is not consulted, so the
     *   report is one lower than the legacy count, which checks the CORESET first.
     * - The DCIs added are the ones the PDU declares, as in the legacy path, also for a
     *   PDU refused for running past its bytes. A malformed PDU can therefore inflate the
     *   reported drops; the sum saturates, and the report goes back to the sender.
     *
     * @param[in] pdu    The rejected PDU.
     * @param[in] cause  Why the PDU was refused.
     *
     * @return The amount added to the drops.
     */
    [[nodiscard]] static constexpr std::uint32_t drop_amount(const Pdu& pdu, const RejectCause cause) noexcept
    {
        const auto dcis = static_cast<std::uint32_t>(pdu.num_dl_dci);
        return cause == RejectCause::DciList ? dcis : 1U + dcis;
    }

    /**
     * End of the DCI that starts at @p offset. PdcchPduParser walks its DCIs with this function, so the
     * bound and the walk size each DCI the same way. The DCI is sized as follows:
     * the DCI header, precoding and beamforming, tx power info, then the payload.
     *
     * @param[in] bytes     The PDU's DCIs, from its first DCI.
     * @param[in] readable  Bytes of DCIs readable from @p bytes.
     * @param[in] offset    Start of the DCI; not past @p readable.
     *
     * @return Offset just past the DCI, or nothing when any part of the DCI runs past @p readable.
     */
    [[nodiscard]] static std::optional<std::size_t> dci_end(const std::uint8_t* bytes,
                                                            const std::size_t   readable,
                                                            const std::size_t   offset) noexcept
    {
        if (readable - offset < sizeof(scf_fapi_dl_dci_t))
        {
            return std::nullopt;
        }
        const std::size_t precoding_at = offset + sizeof(scf_fapi_dl_dci_t);
        if (readable - precoding_at < sizeof(scf_fapi_tx_precoding_beamforming_t))
        {
            return std::nullopt;
        }
        const auto* precoding = aerial::casts::assume_cast<scf_fapi_tx_precoding_beamforming_t>(bytes + precoding_at);
        const std::size_t precoding_bytes =
            sizeof(scf_fapi_tx_precoding_beamforming_t)
            + static_cast<std::size_t>(precoding->num_prgs) * sizeof(std::uint16_t)
            + static_cast<std::size_t>(precoding->num_prgs)
                * static_cast<std::size_t>(precoding->dig_bf_interfaces) * sizeof(std::uint16_t);
        if (readable - precoding_at < precoding_bytes + sizeof(scf_fapi_pdcch_tx_power_info_t)
                                          + sizeof(scf_fapi_pdcch_dci_payload_t))
        {
            return std::nullopt;
        }
        const std::size_t payload_at = precoding_at + precoding_bytes + sizeof(scf_fapi_pdcch_tx_power_info_t);
        const auto* payload = aerial::casts::assume_cast<scf_fapi_pdcch_dci_payload_t>(bytes + payload_at);
        const std::size_t payload_bytes = (static_cast<std::size_t>(payload->payload_size_bits) + 7U) / 8U;
        const std::size_t end = payload_at + sizeof(scf_fapi_pdcch_dci_payload_t) + payload_bytes;
        if (end > readable)
        {
            return std::nullopt;
        }
        return end;
    }

    /**
     * Whether every DCI the PDU declares lies within @p pdu_bytes. The parser sizes each declared
     * DCI to find the next one, so a PDU whose DCIs run past its bytes is not admitted. A PDU that
     * declares more DCIs than CUPHY_PDCCH_MAX_DCIS_PER_CORESET is admitted when its bytes hold them
     * all; the DCIs past that bound are truncated.
     *
     * @param[in] pdu        The PDU.
     * @param[in] pdu_bytes  Bytes of the PDU, from its first byte, known to be readable.
     *
     * @return True when all the PDU's declared DCIs lie within @p pdu_bytes.
     */
    [[nodiscard]] static bool fits(const Pdu& pdu, const std::size_t pdu_bytes) noexcept
    {
        const std::size_t readable = (pdu_bytes > sizeof(Pdu)) ? pdu_bytes - sizeof(Pdu) : 0U;
        const auto*       bytes    = reinterpret_cast<const std::uint8_t*>(pdu.dl_dci);
        std::size_t       offset   = 0U;
        for (std::uint16_t i = 0U; i < pdu.num_dl_dci; ++i)
        {
            const auto end = dci_end(bytes, readable, offset);
            if (!end)
            {
                return false;
            }
            offset = *end;
        }
        return true;
    }

    /**
     * Identities of a PDU that goes past REPORT_BUDGET: one per DCI past
     * CUPHY_PDCCH_MAX_DCIS_PER_CORESET, the DCIs the PDU's CORESET does not
     * carry, as the legacy path records them. A PDU with no DCI past that bound
     * lists none; its drops are still counted.
     *
     * Each DCI is read only within @p pdu_bytes. The walk stops at the first DCI
     * whose bytes run past them, so the DCIs after it are not listed.
     *
     * @param[in] pdu        The PDU.
     * @param[in] pdu_bytes  Bytes of the PDU, from its first byte, known to be readable.
     * @param[in] fn         Called as fn(const RejectedPdu&), once per identity.
     */
    template<std::invocable<const RejectedPdu&> Fn>
    static void for_each_flagged_identity(const Pdu& pdu, const std::size_t pdu_bytes, Fn&& fn)
        noexcept(std::is_nothrow_invocable_v<Fn&, const RejectedPdu&>)
    {
        const std::size_t readable = (pdu_bytes > sizeof(Pdu)) ? pdu_bytes - sizeof(Pdu) : 0U;
        const auto*       bytes    = reinterpret_cast<const std::uint8_t*>(pdu.dl_dci);
        std::size_t       offset   = 0U; // Start of the current DCI; never past readable.
        for (std::uint16_t i = 0U; i < pdu.num_dl_dci; ++i)
        {
            if (readable - offset < sizeof(scf_fapi_dl_dci_t))
            {
                break;
            }
            if (std::cmp_greater_equal(i, CUPHY_PDCCH_MAX_DCIS_PER_CORESET))
            {
                const auto* dci = aerial::casts::assume_cast<scf_fapi_dl_dci_t>(bytes + offset);
                fn(RejectedPdu{.pdu_type = DL_TTI_PDU_TYPE_PDCCH, .rnti = dci->rnti});
            }
            const auto end = dci_end(bytes, readable, offset);
            if (!end)
            {
                break;
            }
            offset = *end;
        }
    }

    /// Bytes of a PDU up to the end of its first DCI's RNTI.
    static constexpr std::size_t FIRST_RNTI_END =
        sizeof(Pdu) + offsetof(scf_fapi_dl_dci_t, rnti) + sizeof(scf_fapi_dl_dci_t::rnti);

    /**
     * Identity of a rejected PDU. A PDCCH PDU has no RNTI of its own; it
     * reports its first DCI's.
     *
     * @param[in] pdu        The PDU.
     * @param[in] pdu_bytes  Bytes of the PDU, from its first byte, known to be readable.
     *
     * @return The identity; RNTI 0 when the PDU has no DCI, or when @p pdu_bytes
     *         does not cover its first DCI's RNTI.
     */
    [[nodiscard]] static RejectedPdu identity(const Pdu& pdu, const std::size_t pdu_bytes) noexcept
    {
        std::uint16_t rnti = 0U;
        if (pdu.num_dl_dci > 0 && pdu_bytes >= FIRST_RNTI_END)
        {
            rnti = aerial::casts::assume_cast<scf_fapi_dl_dci_t>(pdu.dl_dci)->rnti;
        }
        return {.pdu_type = DL_TTI_PDU_TYPE_PDCCH, .rnti = rnti};
    }
};

/// PDCCH in UL_DCI: the DL_TTI PDCCH rule, drawing on the same per-cell CORESET
/// budget and cell-group DCI pool. Every UL_DCI PDU is a PDCCH PDU, so num_pdus is its count. Shares
/// PdcchL1Limit's counters, so both must be admitted by the same writer.
struct PdcchUlDciL1Limit final : PdcchL1Limit
{
    using Budget = PdcchL1Limit;
    static constexpr L1Channel   CHANNEL = L1Channel::PdcchUlDci;
    static constexpr FapiRequest REQUEST = FapiRequest::UlDci;
};

/// PDSCH: at most the smaller of the slot command's PDSCH UE array and cuPHY's
/// PDSCH_MAX_UES_PER_CELL_GROUP (cuphy.h) PDUs per cell group. A header quota on both FAPI
/// versions, so a message's PDSCH admission is known before its PDUs are parsed.
struct PdschL1Limit final
{
    using Pdu   = scf_fapi_pdsch_pdu_t;
    using Count = std::uint16_t;
    static constexpr L1Channel              CHANNEL     = L1Channel::Pdsch;
    static constexpr FapiRequest            REQUEST     = FapiRequest::DlTti;
    static constexpr LimitScope             SCOPE       = LimitScope::CellGroup;
    static constexpr Enforcement            ENFORCEMENT = Enforcement::HeaderQuota;
    static constexpr std::uint32_t          CAPACITY    = std::min(
        static_cast<std::uint32_t>(slot_command_api::MAX_PDSCH_UE_PER_TTI),
        static_cast<std::uint32_t>(PDSCH_MAX_UES_PER_CELL_GROUP));
    static constexpr scf_fapi_error_codes_t ERROR_CODE  = SCF_FAPI_PDSCH_L1_LIMIT_EXCEEDED;
    static constexpr std::size_t            MAX_RECORDS = L1_MAX_DROP_RECORDS;

    [[nodiscard]] static constexpr RejectedPdu identity(const Pdu& pdu) noexcept
    {
        return {.pdu_type = DL_TTI_PDU_TYPE_PDSCH, .rnti = pdu.rnti, .pdu_index = pdu.pdu_index};
    }
};

/// CSI-RS: CUPHY_CSIRS_MAX_NUM_PARAMS per cell, and the slot command's csirsList
/// size per cell group.
struct CsirsL1Limit final
{
    using Pdu   = scf_fapi_csi_rsi_pdu_t;
    using Count = std::uint16_t;
    static constexpr L1Channel              CHANNEL        = L1Channel::Csirs;
    static constexpr FapiRequest            REQUEST        = FapiRequest::DlTti;
    static constexpr LimitScope             SCOPE          = LimitScope::CellAndGroup;
    static constexpr Enforcement            ENFORCEMENT    = L1_DEFAULT_ENFORCEMENT;
    static constexpr std::uint32_t          CAPACITY       = CUPHY_CSIRS_MAX_NUM_PARAMS;
    static constexpr std::uint32_t          GROUP_CAPACITY =
        static_cast<std::uint32_t>(std::extent_v<decltype(slot_command_api::csirs_params::csirsList)>);
    static constexpr scf_fapi_error_codes_t ERROR_CODE     = SCF_FAPI_CSIRS_L1_LIMIT_EXCEEDED;
    static constexpr std::size_t            MAX_RECORDS    = L1_MAX_DROP_RECORDS;

    [[nodiscard]] static constexpr RejectedPdu identity(const Pdu& /*pdu*/) noexcept
    {
        return {.pdu_type = DL_TTI_PDU_TYPE_CSI_RS};
    }
};

/// PUSCH: one TB per PDU, per cell group, at most the smallest of the slot
/// command's UE array and cuPHY's TB limits.
struct PuschL1Limit final
{
    using Pdu   = scf_fapi_pusch_pdu_t;
    using Count = std::uint16_t;
    static constexpr L1Channel              CHANNEL     = L1Channel::Pusch;
    static constexpr FapiRequest            REQUEST     = FapiRequest::UlTti;
    static constexpr LimitScope             SCOPE       = LimitScope::CellGroup;
    static constexpr Enforcement            ENFORCEMENT = L1_DEFAULT_ENFORCEMENT;
    static constexpr std::uint32_t          CAPACITY    = std::min({
        static_cast<std::uint32_t>(slot_command_api::MAX_PUSCH_UE_PER_TTI),
        static_cast<std::uint32_t>(MAX_N_TBS_SUPPORTED),
        static_cast<std::uint32_t>(MAX_N_TBS_PER_CELL_GROUP_SUPPORTED)});
    static constexpr scf_fapi_error_codes_t ERROR_CODE  = SCF_FAPI_PUSCH_L1_LIMIT_EXCEEDED;
    static constexpr std::size_t            MAX_RECORDS = 0U;
};

/// PUCCH: per format, the cell group's configured UCI capacity. Always a
/// running count, because the FAPI counts lump formats 0/1 and 2/3/4 together.
struct PucchL1Limit final
{
    using Pdu   = scf_fapi_pucch_pdu_t;
    using Count = std::uint32_t;
    static constexpr L1Channel              CHANNEL     = L1Channel::Pucch;
    static constexpr FapiRequest            REQUEST     = FapiRequest::UlTti;
    static constexpr LimitScope             SCOPE       = LimitScope::CellGroup;
    static constexpr Enforcement            ENFORCEMENT = Enforcement::RunningCount;
    /// No fixed ceiling; each format's capacity is configured.
    static constexpr std::uint32_t          CAPACITY    = std::numeric_limits<Count>::max();
    static constexpr std::size_t            KEYS        = L1_PUCCH_FORMATS;
    static constexpr scf_fapi_error_codes_t ERROR_CODE  = SCF_FAPI_PUCCH_L1_LIMIT_EXCEEDED;
    static constexpr std::size_t            MAX_RECORDS = 0U;

    [[nodiscard]] static constexpr std::size_t key(const Pdu& pdu) noexcept { return pdu.format_type; }
};

/// SRS: MAX_SRS_PDU_PER_SLOT per cell, and CUPHY_SRS_MAX_N_USERS per cell group.
struct SrsL1Limit final
{
    using Pdu   = scf_fapi_srs_pdu_t;
    using Count = std::uint16_t;
    static constexpr L1Channel              CHANNEL        = L1Channel::Srs;
    static constexpr FapiRequest            REQUEST        = FapiRequest::UlTti;
    static constexpr LimitScope             SCOPE          = LimitScope::CellAndGroup;
    static constexpr Enforcement            ENFORCEMENT    = L1_DEFAULT_ENFORCEMENT;
    static constexpr std::uint32_t          CAPACITY       = slot_command_api::MAX_SRS_PDU_PER_SLOT;
    static constexpr std::uint32_t          GROUP_CAPACITY = CUPHY_SRS_MAX_N_USERS;
    static constexpr scf_fapi_error_codes_t ERROR_CODE     = SCF_FAPI_SRS_L1_LIMIT_EXCEEDED;
    static constexpr std::size_t            MAX_RECORDS    = 0U;
};

/// PRACH: one occasion per PDU. Per cell, the cell's configured occasions
/// (see L1AdmissionPlan::add_ul_tti); CAPACITY is their ceiling.
struct PrachL1Limit final
{
    using Pdu   = scf_fapi_prach_pdu_t;
    using Count = std::uint16_t;
    static constexpr L1Channel              CHANNEL     = L1Channel::Prach;
    static constexpr FapiRequest            REQUEST     = FapiRequest::UlTti;
    static constexpr LimitScope             SCOPE       = LimitScope::Cell;
    static constexpr Enforcement            ENFORCEMENT = L1_DEFAULT_ENFORCEMENT;
    static constexpr std::uint32_t          CAPACITY    = static_cast<std::uint32_t>(slot_command_api::MAX_PRACH_MAX_OCCASIONS_PER_CELL);
    static constexpr scf_fapi_error_codes_t ERROR_CODE  = SCF_FAPI_PRACH_L1_LIMIT_EXCEEDED;
    static constexpr std::size_t            MAX_RECORDS = 0U;
};

namespace detail
{

/// @return std::type_identity of T::Budget when @p T has one, otherwise of @p T.
template<typename T>
[[nodiscard]] constexpr auto budget_of() noexcept
{
    if constexpr (requires { typename T::Budget; })
    {
        return std::type_identity<typename T::Budget>{};
    }
    else
    {
        return std::type_identity<T>{};
    }
}

/// Counter keys of @p T: T::KEYS when it has them, otherwise 1.
template<typename T>
[[nodiscard]] constexpr std::size_t l1_keys() noexcept
{
    if constexpr (requires { T::KEYS; })
    {
        return T::KEYS;
    }
    else
    {
        return 1U;
    }
}

/// Cell-group capacity of @p T: its GROUP_CAPACITY for CellAndGroup, otherwise its CAPACITY.
template<typename T>
[[nodiscard]] constexpr std::uint32_t group_capacity() noexcept
{
    if constexpr (T::SCOPE == LimitScope::CellAndGroup)
    {
        return T::GROUP_CAPACITY;
    }
    else
    {
        return T::CAPACITY;
    }
}

} // namespace detail

/// The traits type whose capacity @p T draws on: T::Budget, otherwise T.
template<typename T>
using L1Budget = typename decltype(detail::budget_of<T>())::type;

/**
 * A channel's L1-limit traits (see "Per-channel limits" above). Checks at
 * compile time that the counter type can hold the capacity.
 */
template<typename T>
concept CountedL1Limit =
    requires {
        typename T::Pdu;
        typename T::Count;
    } &&
    std::unsigned_integral<typename T::Count> &&
    std::same_as<std::remove_cv_t<decltype(T::CHANNEL)>, L1Channel> &&
    std::same_as<std::remove_cv_t<decltype(T::REQUEST)>, FapiRequest> &&
    std::same_as<std::remove_cv_t<decltype(T::SCOPE)>, LimitScope> &&
    std::same_as<std::remove_cv_t<decltype(T::ENFORCEMENT)>, Enforcement> &&
    std::same_as<std::remove_cv_t<decltype(T::ERROR_CODE)>, scf_fapi_error_codes_t> &&
    std::same_as<std::remove_cv_t<decltype(T::CAPACITY)>, std::uint32_t> &&
    std::same_as<std::remove_cv_t<decltype(T::MAX_RECORDS)>, std::size_t> &&
    std::cmp_less_equal(T::CAPACITY, std::numeric_limits<typename T::Count>::max()) &&
    std::cmp_less_equal(detail::group_capacity<T>(), std::numeric_limits<typename T::Count>::max()) &&
    (T::MAX_RECORDS == 0U ||
     requires(const typename T::Pdu& pdu) {
         { T::identity(pdu) } noexcept -> std::same_as<RejectedPdu>;
     } ||
     requires(const typename T::Pdu& pdu, const std::size_t pdu_bytes) {
         { T::identity(pdu, pdu_bytes) } noexcept -> std::same_as<RejectedPdu>;
     });

namespace detail
{

/// True when @p T drops a PDU on its own content, besides its quota or count.
template<typename T>
concept HasPerPduBound = requires(const typename T::Pdu& pdu, const std::size_t pdu_bytes) {
    T::fits(pdu, pdu_bytes);
};

/**
 * Applies @p T's per-PDU bound; channels without one always pass.
 *
 * @param[in] pdu        The PDU.
 * @param[in] pdu_bytes  Bytes of the PDU, known to be readable.
 *
 * @return True when @p pdu passes @p T's per-PDU bound.
 */
template<CountedL1Limit T>
[[nodiscard]] constexpr bool fits(const typename T::Pdu& pdu, const std::size_t pdu_bytes) noexcept
{
    if constexpr (HasPerPduBound<T>)
    {
        return T::fits(pdu, pdu_bytes);
    }
    else
    {
        return true;
    }
}

/// True when @p T draws each PDU's weight from a cell-group pool.
template<typename T>
concept WeightedL1Limit = requires(const typename T::Pdu& pdu) {
    { T::weight(pdu) } noexcept -> std::same_as<std::uint32_t>;
    requires std::same_as<std::remove_cv_t<decltype(T::WEIGHT_CAPACITY)>, std::uint32_t>;
};

/// True when @p T counts each PDU's amount against a per-cell budget, and reports a PDU past it without
/// rejecting it. Such a PDU's identities come from for_each_flagged_identity, which admit() calls.
template<typename T>
concept ReportBudgetL1Limit = requires(const typename T::Pdu& pdu, const std::size_t pdu_bytes) {
    { T::report_amount(pdu) } noexcept -> std::same_as<std::uint32_t>;
    requires std::same_as<std::remove_cv_t<decltype(T::REPORT_BUDGET)>, std::uint32_t>;
    T::for_each_flagged_identity(pdu, pdu_bytes, [](const RejectedPdu&) noexcept {});
};

/// True when @p T sets what a rejected PDU adds to the drops, by whether the cell group's pool refused it.
template<typename T>
concept DropAmountL1Limit = requires(const typename T::Pdu& pdu, const RejectCause cause) {
    { T::drop_amount(pdu, cause) } noexcept -> std::same_as<std::uint32_t>;
};

/**
 * What one rejected PDU adds to its channel's drops: T::drop_amount when T sets
 * one, else one for the PDU.
 *
 * @tparam T  The channel's traits.
 *
 * @param[in] pdu            The rejected PDU.
 * @param[in] cause  Why the PDU was refused.
 *
 * @return The amount the rejection adds to the drops.
 */
template<CountedL1Limit T>
[[nodiscard]] constexpr std::uint32_t drop_amount_of(const typename T::Pdu& pdu, const RejectCause cause) noexcept
{
    if constexpr (DropAmountL1Limit<T>)
    {
        return T::drop_amount(pdu, cause);
    }
    else
    {
        static_cast<void>(pdu);
        static_cast<void>(cause);
        return 1U;
    }
}

/**
 * Weight of one PDU in its channel's cell-group pool.
 *
 * @tparam T  The channel's traits.
 *
 * @param[in] pdu  The PDU.
 *
 * @return T::weight(pdu), or 0 for a channel without a weight pool.
 */
template<CountedL1Limit T>
[[nodiscard]] constexpr std::uint32_t weight_of(const typename T::Pdu& pdu) noexcept
{
    if constexpr (WeightedL1Limit<T>)
    {
        return T::weight(pdu);
    }
    else
    {
        return 0U;
    }
}

/**
 * Identity of one rejected PDU, read only within its readable bytes.
 *
 * @tparam T  The channel's traits; MAX_RECORDS > 0.
 *
 * @param[in] pdu        The PDU.
 * @param[in] pdu_bytes  Bytes of the PDU, from its first byte, known to be readable.
 *
 * @return T::identity(pdu, pdu_bytes), or T::identity(pdu) for a channel whose
 *         identity lies within the fixed PDU body.
 */
template<CountedL1Limit T>
[[nodiscard]] RejectedPdu identity_of(const typename T::Pdu& pdu, const std::size_t pdu_bytes) noexcept
{
    if constexpr (requires { T::identity(pdu, pdu_bytes); })
    {
        return T::identity(pdu, pdu_bytes);
    }
    else
    {
        return T::identity(pdu);
    }
}

/// Counter key of @p pdu; 0 for channels without keys.
template<CountedL1Limit T>
[[nodiscard]] constexpr std::size_t key_of(const typename T::Pdu& pdu) noexcept
{
    if constexpr (requires(const typename T::Pdu& p) { T::key(p); })
    {
        return T::key(pdu);
    }
    else
    {
        return 0U;
    }
}

/// Bit of @p channel in the dropped-channel mask.
[[nodiscard]] constexpr std::uint16_t channel_bit(const L1Channel channel) noexcept
{
    return static_cast<std::uint16_t>(1U << static_cast<unsigned>(channel));
}

/// Per-cell arrays hold one extra slot, shared by every cell id outside
/// [0, MAX_CELLS_PER_SLOT). That slot has no capacity and is never reported.
inline constexpr std::size_t UNKNOWN_CELL_SLOT = static_cast<std::size_t>(MAX_CELLS_PER_SLOT);
inline constexpr std::size_t CELL_SLOTS        = UNKNOWN_CELL_SLOT + 1U;

/// Identity lists one report can hold: one per channel of its request that keeps identities.
inline constexpr std::size_t MAX_REPORT_RECORD_LISTS = 4U;

/// Index of @p cell in per-cell arrays.
[[nodiscard]] inline std::size_t cell_slot(const nv::PhyCellId cell) noexcept
{
    const std::int32_t id = cell.get();
    return (id >= 0 && id < MAX_CELLS_PER_SLOT) ? static_cast<std::size_t>(id) : UNKNOWN_CELL_SLOT;
}

/// @p capacity minus @p used, or 0 once @p used reaches it.
[[nodiscard]] constexpr std::uint32_t room_left(const std::uint32_t capacity, const std::uint32_t used) noexcept
{
    return (capacity > used) ? capacity - used : 0U;
}

/**
 * Adds to a 16-bit count without wrapping.
 *
 * @param[in] a  The count so far.
 * @param[in] b  The amount to add; may exceed what a 16-bit count holds.
 *
 * @return @p a + @p b, or the largest 16-bit value when the sum is greater.
 */
[[nodiscard]] constexpr std::uint16_t saturating_add(const std::uint16_t a, const std::uint32_t b) noexcept
{
    const std::uint64_t sum = std::uint64_t{a} + std::uint64_t{b};
    return static_cast<std::uint16_t>(std::min<std::uint64_t>(sum, std::numeric_limits<std::uint16_t>::max()));
}

} // namespace detail

// ---------------------------------------------------------------------------
// Admission rules
// ---------------------------------------------------------------------------

/**
 * The counting rule both strategies share: admit while @p admitted is below
 * @p limit.
 *
 * @param[in,out] admitted  PDUs admitted so far; incremented on admission.
 * @param[in]     limit     Capacity to admit against.
 *
 * @return Admission::Admitted, or Admission::Rejected with @p admitted unchanged.
 */
template<std::unsigned_integral C>
[[nodiscard]] constexpr Admission admit_counted(C& admitted, const std::uint32_t limit) noexcept
{
    // A limit above the counter's range must not wrap the counter.
    if (std::cmp_less(admitted, limit) && admitted < std::numeric_limits<C>::max()) [[likely]]
    {
        ++admitted;
        return Admission::Admitted;
    }
    return Admission::Rejected;
}

/// Header-quota rule for one message: admits its first `quota` PDUs of a channel.
class L1MessageQuota final
{
public:
    constexpr L1MessageQuota() noexcept = default;

    /// @param[in] quota  PDUs of the message to admit.
    constexpr explicit L1MessageQuota(const std::uint16_t quota) noexcept : quota_{quota} {}

    /// @return Admission::Admitted for the first `quota` calls, then Admission::Rejected.
    [[nodiscard]] constexpr Admission admit() noexcept { return admit_counted(admitted_, quota_); }

    /**
     * Tells whether the message's quota has a place left.
     *
     * @return True while admit() would admit.
     */
    [[nodiscard]] constexpr bool has_room() const noexcept { return admitted_ < quota_; }

private:
    std::uint16_t quota_{};
    std::uint16_t admitted_{};
};

namespace detail
{

/// A rejected PDU's identity, and the cell whose report lists it.
struct DropRecord final
{
    std::uint16_t cell{};
    RejectedPdu   pdu{};
};

/**
 * One channel's admission state for one slot.
 *
 * The running-count counters come first. The drop data, written only on a
 * rejection, starts on its own cache line.
 *
 * @thread_safety Not synchronized: one writer per slot. Readers must be
 * ordered after the writer has finished.
 */
template<CountedL1Limit T>
struct alignas(CPU_CACHE_LINE_SIZE) L1ChannelState final
{
    using Count = typename T::Count;

    std::array<Count, CELL_SLOTS>     cell_admitted{};  //!< Cell and CellAndGroup scopes.
    std::array<Count, l1_keys<T>()>   group_admitted{}; //!< CellGroup and CellAndGroup scopes, per key.
    std::uint32_t                     group_weight{};   //!< Weighted channels: the cell group's pool in use.
    /// Report-budget channels: the amount counted against each cell's budget.
    std::array<std::uint32_t, ReportBudgetL1Limit<T> ? CELL_SLOTS : 0U> cell_reported{};

    alignas(CPU_CACHE_LINE_SIZE) std::array<std::uint16_t, CELL_SLOTS> dropped{};
    bool                                              any_dropped{};
    aerial::static_vector<DropRecord, T::MAX_RECORDS> records;

    /**
     * Running count for one PDU.
     *
     * @param[in] cell   Cell slot of the PDU.
     * @param[in] key    Counter key of the PDU.
     * @param[in] limit  The cell's capacity (Cell, CellAndGroup), or the group's
     *                   capacity for @p key (CellGroup).
     *
     * @return The verdict; the counters move only on admission.
     */
    [[nodiscard]] Admission admit(const std::size_t cell, const std::size_t key, const std::uint32_t limit) noexcept
    {
        if constexpr (T::SCOPE == LimitScope::Cell)
        {
            return admit_counted(cell_admitted[cell], limit);
        }
        else if constexpr (T::SCOPE == LimitScope::CellGroup)
        {
            return admit_counted(group_admitted[key], limit);
        }
        else
        {
            if (!std::cmp_less(group_admitted[key], T::GROUP_CAPACITY)) [[unlikely]]
            {
                return Admission::Rejected;
            }
            const Admission verdict = admit_counted(cell_admitted[cell], limit);
            if (verdict == Admission::Admitted)
            {
                ++group_admitted[key];
            }
            return verdict;
        }
    }

    /**
     * Whether one PDU's weight fits in the cell group's pool.
     *
     * @param[in] weight  Weight of the PDU.
     *
     * @return True when @p weight fits in what the cell group's pool has left;
     *         always true for a channel without a weight pool.
     */
    [[nodiscard]] bool weight_fits(const std::uint32_t weight) const noexcept
    {
        if constexpr (WeightedL1Limit<T>)
        {
            return weight <= room_left(T::WEIGHT_CAPACITY, group_weight);
        }
        else
        {
            return true;
        }
    }

    /**
     * Takes an admitted PDU's weight from the cell group's pool.
     *
     * @param[in] weight  Weight of the PDU.
     *
     * @pre weight_fits(weight)
     */
    void take_weight(const std::uint32_t weight) noexcept
    {
        if constexpr (WeightedL1Limit<T>)
        {
            group_weight += weight;
        }
    }

    /**
     * Counts an admitted PDU's amount against its cell's report budget. A PDU
     * that does not fit is not counted, as in the legacy path. A PDU that
     * brings the cell to exactly the budget fits; the legacy path flags it.
     *
     * @param[in] cell    Cell slot of the PDU.
     * @param[in] amount  Amount of the PDU.
     *
     * @return True when @p amount fits in what the cell's budget has left;
     *         always true for a channel without a report budget.
     */
    [[nodiscard]] bool take_report_budget(const std::size_t cell, const std::uint32_t amount) noexcept
    {
        if constexpr (ReportBudgetL1Limit<T>)
        {
            if (amount > room_left(T::REPORT_BUDGET, cell_reported[cell]))
            {
                return false;
            }
            cell_reported[cell] += amount;
        }
        else
        {
            static_cast<void>(cell);
            static_cast<void>(amount);
        }
        return true;
    }

    /**
     * Tells whether the running count has a place left for a PDU.
     *
     * @param[in] cell   Cell slot of the PDU.
     * @param[in] key    Counter key of the PDU.
     * @param[in] limit  As for admit().
     *
     * @return True while admit() would admit a PDU of @p cell and @p key.
     */
    [[nodiscard]] bool has_room(const std::size_t cell, const std::size_t key, const std::uint32_t limit) const noexcept
    {
        if constexpr (T::SCOPE == LimitScope::Cell)
        {
            return std::cmp_less(cell_admitted[cell], limit);
        }
        else if constexpr (T::SCOPE == LimitScope::CellGroup)
        {
            return std::cmp_less(group_admitted[key], limit);
        }
        else
        {
            return std::cmp_less(group_admitted[key], T::GROUP_CAPACITY) && std::cmp_less(cell_admitted[cell], limit);
        }
    }

    /**
     * Counts a rejected PDU and keeps its identity while there is room. The
     * channel's first rejection in the slot sets its bit in @p dropped_channels.
     *
     * @param[in]     cell              Cell slot of the PDU.
     * @param[in]     pdu               The rejected PDU.
     * @param[in]     pdu_bytes         Bytes of the PDU, from its first byte, known to be readable.
     * @param[in]     amount            What the rejection adds to the drops: one for a PDU, or the
     *                                  channel's own count (see drop_amount_of()).
     * @param[in,out] dropped_channels  Dropped-channel mask of the slot.
     */
    void record_drop(const std::size_t cell, const typename T::Pdu& pdu, const std::size_t pdu_bytes,
                     const std::uint32_t amount, std::atomic<std::uint16_t>& dropped_channels) noexcept
    {
        count_drop(cell, amount, dropped_channels);
        if constexpr (T::MAX_RECORDS > 0U)
        {
            keep_identity(cell, identity_of<T>(pdu, pdu_bytes));
        }
        else
        {
            static_cast<void>(pdu);
            static_cast<void>(pdu_bytes);
        }
    }

    /**
     * Adds to a cell's drop count. The channel's first drop in the slot sets its
     * bit in @p dropped_channels.
     *
     * @param[in]     cell              Cell slot of the drop.
     * @param[in]     amount            What the drop adds to the count.
     * @param[in,out] dropped_channels  Dropped-channel mask of the slot.
     */
    void count_drop(const std::size_t cell, const std::uint32_t amount,
                    std::atomic<std::uint16_t>& dropped_channels) noexcept
    {
        dropped[cell] = saturating_add(dropped[cell], amount);
        if (!any_dropped)
        {
            any_dropped = true;
            // Relaxed: readers of the mask must be ordered after this writer
            // has finished, which also orders them after this update.
            dropped_channels.fetch_or(channel_bit(T::CHANNEL), std::memory_order_relaxed);
        }
    }

    /**
     * Keeps an identity for a cell's report while there is room. The drop
     * counts do not change.
     *
     * @param[in] cell      Cell slot the identity is listed under.
     * @param[in] identity  The identity.
     */
    void keep_identity(const std::size_t cell, const RejectedPdu& identity) noexcept
    {
        if constexpr (T::MAX_RECORDS > 0U)
        {
            if (!records.full())
            {
                records.push_back(DropRecord{.cell = static_cast<std::uint16_t>(cell), .pdu = identity});
            }
        }
        else
        {
            static_cast<void>(cell);
            static_cast<void>(identity);
        }
    }

    /// Clears the counters, and the drop data when there was a rejection.
    void reset() noexcept
    {
        cell_admitted  = {};
        group_admitted = {};
        group_weight   = 0U;
        cell_reported  = {};
        if (any_dropped)
        {
            dropped     = {};
            any_dropped = false;
            records.clear();
        }
    }
};

/// One state block per (channel, request), in L1Channel order.
using L1ChannelStates = std::tuple<L1ChannelState<SsbL1Limit>,
                                   L1ChannelState<PdcchL1Limit>,
                                   L1ChannelState<PdcchUlDciL1Limit>,
                                   L1ChannelState<PdschL1Limit>,
                                   L1ChannelState<CsirsL1Limit>,
                                   L1ChannelState<PuschL1Limit>,
                                   L1ChannelState<PucchL1Limit>,
                                   L1ChannelState<SrsL1Limit>,
                                   L1ChannelState<PrachL1Limit>>;

template<typename States>
struct RecordChannels;

/// Channels of one request that keep identities.
template<CountedL1Limit... Ts>
struct RecordChannels<std::tuple<L1ChannelState<Ts>...>> final
{
    [[nodiscard]] static constexpr std::size_t of(const FapiRequest request) noexcept
    {
        return ((Ts::REQUEST == request && Ts::MAX_RECORDS > 0U ? 1U : 0U) + ...);
    }
};

} // namespace detail

class SlotL1Admission;

/**
 * L1-limit admission for one channel's PDUs in one message. admit() decides
 * each PDU of the channel, in message order.
 *
 * Refers to the SlotL1Admission that handed it out, and is valid until that
 * slot's next begin_slot() or reset(). A default-constructed admission is
 * disabled.
 *
 * @tparam T  The channel's traits.
 * @tparam E  The enforcement strategy; T's by default.
 *
 * @thread_safety Not synchronized. admit() writes the slot state of @p T, which
 * must have one writer per slot.
 */
template<CountedL1Limit T, Enforcement E = T::ENFORCEMENT>
class L1Admission final
{
public:
    L1Admission() noexcept = default;

    /// @return True when the message is under L1-limit admission.
    [[nodiscard]] bool enabled() const noexcept { return ledger_ != nullptr; }

    /**
     * Decides one PDU of which only the fixed body is known to be readable.
     * A rejected PDU is counted and its identity kept for the slot's report;
     * an identity that lies past the fixed body is reported as unknown.
     *
     * Only for a channel without a per-PDU byte bound. A PDCCH PDU declares DCIs past its
     * fixed body, so for it this overload is not declared; pass the PDU's bytes to the
     * two-argument overload instead.
     *
     * @param[in] pdu  The PDU.
     *
     * @return The verdict.
     *
     * @pre enabled()
     */
    [[nodiscard]] Admission admit(const typename T::Pdu& pdu) noexcept
        requires(!detail::HasPerPduBound<T>)
    {
        return admit(pdu, sizeof(pdu));
    }

    /**
     * Decides one PDU. A rejected PDU is counted and its identity kept for the
     * slot's report.
     *
     * @param[in] pdu        The PDU.
     * @param[in] pdu_bytes  Bytes of the PDU, from its first byte, known to be
     *                       readable; the identity is read only within them.
     *
     * @return The verdict.
     *
     * @pre enabled()
     */
    [[nodiscard]] Admission admit(const typename T::Pdu& pdu, const std::size_t pdu_bytes) noexcept
    {
        Admission           verdict = Admission::Rejected;
        const std::uint32_t weight  = detail::weight_of<T>(pdu);
        // The PDU's own bound, and room for its weight in the cell group's pool.
        const bool pool_fits = counters_->weight_fits(weight);
        bool       candidate = detail::fits<T>(pdu, pdu_bytes) && pool_fits;
        if constexpr (E == Enforcement::HeaderQuota)
        {
            // A PDU that is not bounded still takes its quota place, so a
            // message never admits more than its quota.
            candidate = (quota_.admit() == Admission::Admitted) && candidate;
        }
        if (candidate) [[likely]]
        {
            const std::size_t key = detail::key_of<T>(pdu);
            if (key >= limits_.size()) [[unlikely]]
            {
                // A key without a configured capacity is not limited here.
                return Admission::Admitted;
            }
            // Both strategies spend the slot's running count, so a channel
            // admitted under both never goes past its capacity. Quotas are
            // granted within that capacity, so under quotas alone the count
            // never rejects.
            verdict = counters_->admit(cell_, key, limits_[key]);
        }
        if (verdict == Admission::Rejected) [[unlikely]]
        {
            ledger_->record_drop(cell_, pdu, pdu_bytes,
                                 detail::drop_amount_of<T>(pdu, pool_fits ? RejectCause::Other : RejectCause::DciList),
                                 *dropped_channels_);
            return verdict;
        }
        counters_->take_weight(weight);
        if constexpr (detail::ReportBudgetL1Limit<T>)
        {
            // The PDU is processed all the same; only the report tells that its cell
            // went past the budget (where the boundary sits is set out in PdcchL1Limit).
            // Its listed identities are the DCIs it truncates.
            if (!counters_->take_report_budget(cell_, T::report_amount(pdu))) [[unlikely]]
            {
                ledger_->count_drop(cell_, T::report_amount(pdu), *dropped_channels_);
                T::for_each_flagged_identity(pdu, pdu_bytes, [this](const RejectedPdu& identity) noexcept {
                    ledger_->keep_identity(cell_, identity);
                });
            }
        }
        return verdict;
    }

    /**
     * Tells whether the message can still admit a PDU.
     *
     * @return True while the next PDU would take a quota place (HeaderQuota)
     *         and a running-count place; false once every further PDU of the
     *         message is rejected.
     *
     * @pre enabled()
     */
    [[nodiscard]] bool has_room() const noexcept
        requires(detail::l1_keys<T>() == 1U)
    {
        const bool count_has_room = counters_->has_room(cell_, 0U, limits_[0]);
        if constexpr (E == Enforcement::HeaderQuota)
        {
            return quota_.has_room() && count_has_room;
        }
        else
        {
            return count_has_room;
        }
    }

private:
    friend class SlotL1Admission;

    using Limits = std::array<std::uint32_t, detail::l1_keys<T>()>;

    L1Admission(detail::L1ChannelState<L1Budget<T>>& counters,
                detail::L1ChannelState<T>&           ledger,
                std::atomic<std::uint16_t>&          dropped_channels,
                const std::size_t                    cell,
                const L1MessageQuota                 quota,
                const Limits&                        limits) noexcept
        : counters_{&counters},
          ledger_{&ledger},
          dropped_channels_{&dropped_channels},
          limits_{limits},
          quota_{quota},
          cell_{cell}
    {
    }

    detail::L1ChannelState<L1Budget<T>>* counters_{}; //!< Running count.
    detail::L1ChannelState<T>*           ledger_{};   //!< Drop counts and identities.
    std::atomic<std::uint16_t>*          dropped_channels_{};
    Limits                               limits_{};   //!< Running count, per key.
    L1MessageQuota                       quota_{};    //!< Header quota.
    std::size_t                          cell_{};
};

// ---------------------------------------------------------------------------
// Quota plan
// ---------------------------------------------------------------------------

/**
 * Per-message quotas for the header-quota channels, granted from the PDU
 * counts of the slot's requests.
 *
 * Messages are granted in the order they are added, each at most what its cell
 * and cell group have left. Every message is held to its own quota, so the PDUs
 * admitted per cell or group never exceed the capacity, even when a request's
 * counts are wrong. Each message is added once. A budget shared between
 * requests (PDCCH) goes first to the messages added first.
 *
 * Running-count channels get no quotas.
 *
 * @thread_safety Not synchronized: written by one thread before any reader
 * starts, read-only afterwards.
 */
class alignas(CPU_CACHE_LINE_SIZE) L1AdmissionPlan final
{
public:
    /**
     * Grants the channels of one DL_TTI.request message.
     *
     * @param[in] msg_idx  Index of the message among the slot's DL_TTI messages.
     * @param[in] cell     PHY cell of the message.
     * @param[in] counts   The message's PDU counts per type.
     */
    void add_dl_tti(const std::uint16_t msg_idx, const nv::PhyCellId cell, const nv::NvDlTtiPduCounts& counts) noexcept
    {
        if (std::cmp_greater_equal(msg_idx, L1_MAX_STORED_MSGS))
        {
            return;
        }
        dl_tti_planned_ = std::max(dl_tti_planned_, static_cast<std::uint16_t>(msg_idx + 1));
        const std::size_t slot = detail::cell_slot(cell);
        if (slot == detail::UNKNOWN_CELL_SLOT)
        {
            return;
        }
        grant<SsbL1Limit>(msg_idx, slot, counts.ssb());
        grant<PdcchL1Limit>(msg_idx, slot, counts.pdcch());
        grant<PdschL1Limit>(msg_idx, slot, counts.pdsch());
        grant<CsirsL1Limit>(msg_idx, slot, counts.csi_rs());
    }

    /**
     * Grants PDCCH for one UL_DCI.request message.
     *
     * @param[in] msg_idx   Index of the message among the slot's UL_DCI messages.
     * @param[in] cell      PHY cell of the message.
     * @param[in] num_pdus  The message's num_pdus.
     */
    void add_ul_dci(const std::uint16_t msg_idx, const nv::PhyCellId cell, const std::uint16_t num_pdus) noexcept
    {
        const std::size_t slot = detail::cell_slot(cell);
        if (std::cmp_greater_equal(msg_idx, L1_MAX_STORED_MSGS) || slot == detail::UNKNOWN_CELL_SLOT)
        {
            return;
        }
        grant<PdcchUlDciL1Limit>(msg_idx, slot, num_pdus);
    }

    /**
     * Grants the channels of one UL_TTI.request message. The cell's PRACH
     * capacity is the one given with its first message of the slot, so every
     * PRACH quota of the cell is granted against the same capacity.
     *
     * @param[in] msg_idx         Index of the message among the slot's UL_TTI messages.
     * @param[in] cell            PHY cell of the message.
     * @param[in] counts          The message's PDU counts per type.
     * @param[in] prach_capacity  PRACH occasions configured for the cell.
     */
    void add_ul_tti(const std::uint16_t msg_idx, const nv::PhyCellId cell, const nv::NvUlTtiPduCounts& counts,
                    const std::uint16_t prach_capacity) noexcept
    {
        const std::size_t slot = detail::cell_slot(cell);
        if (std::cmp_greater_equal(msg_idx, L1_MAX_STORED_MSGS) || slot == detail::UNKNOWN_CELL_SLOT)
        {
            return;
        }
        if (!prach_capacity_set_[slot])
        {
            prach_capacity_[slot] =
                static_cast<std::uint16_t>(std::min<std::uint32_t>(prach_capacity, PrachL1Limit::CAPACITY));
            prach_capacity_set_[slot] = true;
        }
        grant<PuschL1Limit>(msg_idx, slot, counts.pusch());
        grant<SrsL1Limit>(msg_idx, slot, counts.srs());
        grant<PrachL1Limit>(msg_idx, slot, counts.prach());
    }

    /**
     * @param[in] msg_idx  Index of the message among its request's messages.
     *
     * @return PDUs of @p T the message may admit; 0 for a message not granted.
     */
    template<CountedL1Limit T>
    [[nodiscard]] std::uint16_t quota(const std::uint16_t msg_idx) const noexcept
    {
        return std::cmp_less(msg_idx, L1_MAX_STORED_MSGS) ? quota_[channel_index<T>()][msg_idx] : std::uint16_t{0};
    }

    /**
     * @param[in] cell  PHY cell.
     *
     * @return @p T's capacity for @p cell: per cell for Cell and CellAndGroup,
     *         for the group for CellGroup; 0 for an unknown cell.
     */
    template<CountedL1Limit T>
    [[nodiscard]] std::uint32_t capacity(const nv::PhyCellId cell) const noexcept
    {
        return capacity_at<T>(detail::cell_slot(cell));
    }

    /// @return The PDSCH quota of each DL_TTI message, up to the last one added.
    [[nodiscard]] std::span<const std::uint16_t> pdsch_quotas() const noexcept
    {
        return std::span{quota_[channel_index<PdschL1Limit>()]}.first(dl_tti_planned_);
    }

    void reset() noexcept
    {
        quota_          = {};
        cell_granted_   = {};
        group_granted_  = {};
        prach_capacity_     = {};
        prach_capacity_set_ = {};
        dl_tti_planned_     = 0U;
    }

private:
    static constexpr std::size_t NUM_CHANNELS = wise_enum::size<L1Channel>;

    template<CountedL1Limit T>
    [[nodiscard]] static constexpr std::size_t channel_index() noexcept
    {
        return static_cast<std::size_t>(T::CHANNEL);
    }

    template<CountedL1Limit T>
    [[nodiscard]] std::uint32_t capacity_at(const std::size_t slot) const noexcept
    {
        if (slot == detail::UNKNOWN_CELL_SLOT)
        {
            return 0U;
        }
        if constexpr (std::same_as<T, PrachL1Limit>)
        {
            return prach_capacity_[slot];
        }
        else
        {
            return T::CAPACITY;
        }
    }

    /// Grants message @p msg_idx up to @p count PDUs of @p T, within what its
    /// cell and cell group have left.
    template<CountedL1Limit T>
    void grant(const std::uint16_t msg_idx, const std::size_t cell, const std::uint32_t count) noexcept
    {
        if constexpr (T::ENFORCEMENT == Enforcement::HeaderQuota)
        {
            constexpr std::size_t BUDGET = channel_index<L1Budget<T>>();
            std::uint32_t         room   = count;
            if constexpr (T::SCOPE != LimitScope::CellGroup)
            {
                room = std::min(room, detail::room_left(capacity_at<T>(cell), cell_granted_[BUDGET][cell]));
            }
            if constexpr (T::SCOPE != LimitScope::Cell)
            {
                room = std::min(room, detail::room_left(detail::group_capacity<T>(), group_granted_[BUDGET]));
            }
            quota_[channel_index<T>()][msg_idx] = static_cast<std::uint16_t>(room);
            if constexpr (T::SCOPE != LimitScope::CellGroup)
            {
                cell_granted_[BUDGET][cell] += room;
            }
            if constexpr (T::SCOPE != LimitScope::Cell)
            {
                group_granted_[BUDGET] += room;
            }
        }
    }

    std::array<std::array<std::uint16_t, L1_MAX_STORED_MSGS>, NUM_CHANNELS> quota_{}; //!< Per channel, per message.
    std::array<std::array<std::uint32_t, MAX_CELLS_PER_SLOT>, NUM_CHANNELS>  cell_granted_{};
    std::array<std::uint32_t, NUM_CHANNELS>                                  group_granted_{};
    std::array<std::uint16_t, MAX_CELLS_PER_SLOT>                            prach_capacity_{};
    std::array<bool, MAX_CELLS_PER_SLOT>                                     prach_capacity_set_{}; //!< Per cell: PRACH capacity recorded this slot.
    std::uint16_t                                                            dl_tti_planned_{};
};

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

/**
 * The drops of one cell in one request: the content of one ERROR.indication.
 * Valid only inside the callback that receives it.
 */
class L1LimitReport final
{
public:
    [[nodiscard]] nv::PhyCellId cell() const noexcept { return nv::PhyCellId{static_cast<std::int32_t>(cell_)}; }

    [[nodiscard]] FapiRequest request() const noexcept { return request_; }

    /// @return The FAPI message id of the request.
    [[nodiscard]] scf_fapi_message_id_e message_id() const noexcept
    {
        switch (request_)
        {
            case FapiRequest::DlTti: return SCF_FAPI_DL_TTI_REQUEST;
            case FapiRequest::UlTti: return SCF_FAPI_UL_TTI_REQUEST;
            case FapiRequest::UlDci: return SCF_FAPI_UL_DCI_REQUEST;
        }
        return SCF_FAPI_DL_TTI_REQUEST;
    }

    /// @return The OR of the error codes of the channels with drops.
    [[nodiscard]] std::uint8_t error_code() const noexcept { return error_code_; }

    /// @return Drops across those channels, in each channel's count: a PDU, or for PDCCH the
    ///         amount of its legacy count (see PdcchL1Limit::drop_amount); saturates at 65535.
    [[nodiscard]] std::uint16_t dropped() const noexcept { return dropped_; }

    /**
     * Calls @p fn with each kept identity of a dropped PDU, and the error code
     * of the PDU's channel. May list fewer PDUs than dropped().
     *
     * @param[in] fn  Called as fn(const RejectedPdu&, std::uint8_t error_code).
     */
    template<std::invocable<const RejectedPdu&, std::uint8_t> Fn>
    void for_each_pdu(Fn&& fn) const noexcept(std::is_nothrow_invocable_v<Fn&, const RejectedPdu&, std::uint8_t>)
    {
        for (std::size_t list = 0U; list < record_lists_; ++list)
        {
            for (const auto& record : records_[list])
            {
                if (record.cell == cell_)
                {
                    fn(record.pdu, record_codes_[list]);
                }
            }
        }
    }

#if defined(ENABLE_L2_SLT_RSP)
    /**
     * Writes the ERROR.indication extension of this report: npdus_all is
     * dropped(), discard_factor_all is error_code(), and pdu_info lists the
     * PDUs for_each_pdu() visits, as many as fit, each with its channel's
     * error code.
     *
     * @param[out] out  Room for the extension.
     *
     * @return Bytes written; 0, with nothing written, when @p out cannot hold
     *         the extension header.
     */
    [[nodiscard]] std::size_t write_error_extension(const std::span<std::uint8_t> out) const noexcept
    {
        if (out.size() < sizeof(scf_fapi_error_extension_t))
        {
            return 0U;
        }
        auto* const extension         = aerial::casts::assume_cast<scf_fapi_error_extension_t>(out.data());
        extension->npdus_all          = dropped_;
        extension->discard_factor_all = error_code_;

        const std::size_t room   = (out.size() - sizeof(scf_fapi_error_extension_t)) / sizeof(scf_fapi_error_pdu_info_t);
        std::size_t       listed = 0U;
        for_each_pdu([extension, room, &listed](const RejectedPdu& pdu, const std::uint8_t error_code) noexcept {
            if (listed == room)
            {
                return;
            }
            scf_fapi_error_pdu_info_t& info = extension->pdu_info[listed++];
            info.pdu_type = pdu.pdu_type;
            info.rnti     = pdu.rnti;
#if defined(SCF_FAPI_10_04)
            info.pdu_index = pdu.pdu_index;
#else
            info.pdu_index = static_cast<std::uint8_t>(pdu.pdu_index); // 10.02 lists 8-bit PDU indices.
#endif
            info.discard_factor_pdu = error_code;
        });
        return sizeof(scf_fapi_error_extension_t) + (listed * sizeof(scf_fapi_error_pdu_info_t));
    }
#endif

private:
    friend class SlotL1Admission;

    L1LimitReport(const std::uint16_t report_cell, const FapiRequest report_request) noexcept
        : cell_{report_cell}, request_{report_request}
    {
    }

    std::array<std::span<const detail::DropRecord>, detail::MAX_REPORT_RECORD_LISTS> records_{};
    std::array<std::uint8_t, detail::MAX_REPORT_RECORD_LISTS>                        record_codes_{}; //!< Each list's channel error code.
    std::size_t                                                                      record_lists_{};
    std::uint16_t                                                                    cell_{};
    std::uint16_t                                                                    dropped_{};
    FapiRequest                                                                      request_{};
    std::uint8_t                                                                     error_code_{};
};

static_assert(detail::RecordChannels<detail::L1ChannelStates>::of(FapiRequest::DlTti) <= detail::MAX_REPORT_RECORD_LISTS &&
              detail::RecordChannels<detail::L1ChannelStates>::of(FapiRequest::UlDci) <= detail::MAX_REPORT_RECORD_LISTS &&
              detail::RecordChannels<detail::L1ChannelStates>::of(FapiRequest::UlTti) <= detail::MAX_REPORT_RECORD_LISTS);

// ---------------------------------------------------------------------------
// Slot state
// ---------------------------------------------------------------------------

/**
 * L1-limit admission state of one slot: the enable flag, the quota plan, one
 * state block per channel, and the mask of channels with a rejection.
 *
 * Order of use in a slot: begin_slot() and the add_*() calls; then admission()
 * or pucch_admission() for each message of each channel; then
 * for_each_report(). A disabled slot plans nothing, hands out disabled
 * admissions and reports nothing.
 *
 * @thread_safety Not synchronized. The flag and the plan are written before any
 * admission is handed out, and are read-only afterwards. Each channel's state
 * must have one writer per slot. Channels that share a budget share its
 * counters, so they must have the same writer: PDCCH from DL_TTI and from
 * UL_DCI. Other channels may be written concurrently. begin_slot(),
 * for_each_report() and reset() must be ordered after every admission of the
 * slot.
 */
class alignas(CPU_CACHE_LINE_SIZE) SlotL1Admission final
{
public:
    /**
     * Starts a slot: clears what the previous slot left, then sets whether
     * this slot is under L1-limit admission.
     *
     * @param[in] enable  True to admit and report this slot.
     */
    void begin_slot(const bool enable) noexcept
    {
        reset();
        enabled_ = enable;
    }

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    /// See L1AdmissionPlan::add_dl_tti().
    void add_dl_tti(const std::uint16_t msg_idx, const nv::PhyCellId cell, const nv::NvDlTtiPduCounts& counts) noexcept
    {
        if (enabled_)
        {
            plan_.add_dl_tti(msg_idx, cell, counts);
        }
    }

    /// See L1AdmissionPlan::add_ul_dci().
    void add_ul_dci(const std::uint16_t msg_idx, const nv::PhyCellId cell, const std::uint16_t num_pdus) noexcept
    {
        if (enabled_)
        {
            plan_.add_ul_dci(msg_idx, cell, num_pdus);
        }
    }

    /// See L1AdmissionPlan::add_ul_tti().
    void add_ul_tti(const std::uint16_t msg_idx, const nv::PhyCellId cell, const nv::NvUlTtiPduCounts& counts,
                    const std::uint16_t prach_capacity) noexcept
    {
        if (enabled_)
        {
            plan_.add_ul_tti(msg_idx, cell, counts, prach_capacity);
        }
    }

    /**
     * @return The PDSCH quota of each DL_TTI message; a message with quota 0
     *         admits no PDSCH. Empty when the slot is disabled. Valid until
     *         the next begin_slot() or reset().
     */
    [[nodiscard]] std::span<const std::uint16_t> pdsch_quotas() const noexcept
    {
        return enabled_ ? plan_.pdsch_quotas() : std::span<const std::uint16_t>{};
    }

    /**
     * Hands out the admission for @p T's PDUs in one message.
     *
     * @tparam T  The channel's traits; PUCCH uses pucch_admission().
     * @tparam E  The enforcement strategy: T's, or RunningCount. The plan grants
     *            header quotas only to HeaderQuota channels, so a HeaderQuota
     *            override of a RunningCount channel does not compile. Both
     *            strategies spend the same running count, so admissions of
     *            one channel under both stay within its capacity.
     *
     * @param[in] cell     PHY cell of the message.
     * @param[in] msg_idx  Index of the message among its request's messages.
     *
     * @return The admission; disabled when the slot is.
     */
    template<CountedL1Limit T, Enforcement E = T::ENFORCEMENT>
        requires(detail::l1_keys<T>() == 1U && (E == T::ENFORCEMENT || E == Enforcement::RunningCount))
    [[nodiscard]] L1Admission<T, E> admission(const nv::PhyCellId cell, const std::uint16_t msg_idx) noexcept
    {
        if (!enabled_)
        {
            return {};
        }
        const std::size_t slot  = detail::cell_slot(cell);
        const auto        quota = (slot == detail::UNKNOWN_CELL_SLOT) ? std::uint16_t{0} : plan_.quota<T>(msg_idx);
        return L1Admission<T, E>{state<L1Budget<T>>(), state<T>(), dropped_channels_, slot,
                                 L1MessageQuota{quota}, {plan_.capacity<T>(cell)}};
    }

    /**
     * Hands out the PUCCH admission for one message.
     *
     * @param[in] cell      PHY cell of the message.
     * @param[in] capacity  The cell group's configured PUCCH capacity.
     *
     * @return The admission; disabled when the slot is.
     */
    [[nodiscard]] L1Admission<PucchL1Limit> pucch_admission(const nv::PhyCellId cell,
                                                            const slot_command_api::pucch_capacity& capacity) noexcept
    {
        if (!enabled_)
        {
            return {};
        }
        const std::size_t                           slot = detail::cell_slot(cell);
        std::array<std::uint32_t, L1_PUCCH_FORMATS> limits{};
        if (slot != detail::UNKNOWN_CELL_SLOT)
        {
            for (std::size_t format = 0U; format < limits.size(); ++format)
            {
                const std::size_t ucis =
                    slot_command_api::detail::pucch_uci_capacity(static_cast<std::uint8_t>(format), capacity);
                limits[format] = static_cast<std::uint32_t>(std::min<std::size_t>(ucis, PucchL1Limit::CAPACITY));
            }
        }
        auto& pucch = state<PucchL1Limit>();
        return L1Admission<PucchL1Limit>{pucch, pucch, dropped_channels_, slot, L1MessageQuota{}, limits};
    }

    /**
     * Calls @p fn once for each (cell, request) with a dropped PDU, by cell,
     * then in FapiRequest order.
     *
     * @param[in] fn  Called as fn(const L1LimitReport&).
     *
     * @pre Ordered after every admission of the slot.
     */
    template<std::invocable<const L1LimitReport&> Fn>
    void for_each_report(Fn&& fn) const noexcept(std::is_nothrow_invocable_v<Fn&, const L1LimitReport&>)
    {
        // Relaxed: the precondition orders this load after every update.
        const std::uint16_t mask = dropped_channels_.load(std::memory_order_relaxed);
        if (!enabled_ || mask == 0U)
        {
            return;
        }
        static constexpr std::array REQUESTS{FapiRequest::DlTti, FapiRequest::UlTti, FapiRequest::UlDci};
        for (std::size_t cell = 0U; cell < static_cast<std::size_t>(MAX_CELLS_PER_SLOT); ++cell)
        {
            for (const FapiRequest request : REQUESTS)
            {
                L1LimitReport report{static_cast<std::uint16_t>(cell), request};
                std::apply([&](const auto&... block) { (add_to_report(report, mask, block), ...); }, states_);
                if (report.dropped_ > 0U)
                {
                    fn(report);
                }
            }
        }
    }

    /// Clears the slot; does nothing for a disabled slot, which wrote nothing.
    void reset() noexcept
    {
        if (!enabled_)
        {
            return;
        }
        enabled_ = false;
        dropped_channels_.store(0U, std::memory_order_relaxed);
        plan_.reset();
        std::apply([](auto&... block) { (block.reset(), ...); }, states_);
    }

private:
    template<CountedL1Limit T>
    [[nodiscard]] detail::L1ChannelState<T>& state() noexcept
    {
        return std::get<detail::L1ChannelState<T>>(states_);
    }

    /// Adds @p block's drops for the report's cell, when its channel belongs to
    /// the report's request and dropped a PDU in the slot.
    template<CountedL1Limit T>
    static void add_to_report(L1LimitReport& report, const std::uint16_t mask,
                              const detail::L1ChannelState<T>& block) noexcept
    {
        if (T::REQUEST != report.request_ || (mask & detail::channel_bit(T::CHANNEL)) == 0U)
        {
            return;
        }
        const std::uint16_t dropped = block.dropped[report.cell_];
        if (dropped == 0U)
        {
            return;
        }
        report.error_code_ = static_cast<std::uint8_t>(report.error_code_ | static_cast<std::uint8_t>(T::ERROR_CODE));
        report.dropped_    = detail::saturating_add(report.dropped_, dropped);
        if constexpr (T::MAX_RECORDS > 0U)
        {
            report.record_codes_[report.record_lists_] = static_cast<std::uint8_t>(T::ERROR_CODE);
            report.records_[report.record_lists_++]    = std::span{block.records.data(), block.records.size()};
        }
    }

    bool                                                     enabled_{};
    alignas(CPU_CACHE_LINE_SIZE) std::atomic<std::uint16_t> dropped_channels_{};
    L1AdmissionPlan                                          plan_{};
    detail::L1ChannelStates                                  states_{};
};

static_assert(wise_enum::size<L1Channel> <= 16U, "one bit per channel in the 16-bit dropped-channel mask");
static_assert(std::tuple_size_v<detail::L1ChannelStates> == wise_enum::size<L1Channel>);
static_assert(MAX_CELLS_PER_SLOT < std::numeric_limits<std::uint16_t>::max(), "cell slots are stored as uint16_t");
static_assert(alignof(SlotL1Admission) == CPU_CACHE_LINE_SIZE);
static_assert(alignof(L1AdmissionPlan) == CPU_CACHE_LINE_SIZE);
static_assert(alignof(detail::L1ChannelState<SsbL1Limit>) == CPU_CACHE_LINE_SIZE);
// PDCCH relies on both hooks. If a signature drifts (a lost noexcept, another return type), the
// concept turns false and PDCCH would silently fall back to one drop per PDU and no report budget.
static_assert(detail::DropAmountL1Limit<PdcchL1Limit> && detail::ReportBudgetL1Limit<PdcchL1Limit>);
static_assert(detail::DropAmountL1Limit<PdcchUlDciL1Limit> && detail::ReportBudgetL1Limit<PdcchUlDciL1Limit>);

} // namespace scf_5g_fapi

#endif // SCF_5G_FAPI_L1_LIMITS_HPP_INCLUDED_
