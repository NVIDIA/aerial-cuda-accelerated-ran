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

#if !defined(SCF_5G_FAPI_UL_SLOT_PROCESSOR_HPP_INCLUDED_)
#define SCF_5G_FAPI_UL_SLOT_PROCESSOR_HPP_INCLUDED_

#include <cstdint>
#include <span>
#include <type_traits>

#include <gsl-lite/gsl-lite.hpp>

#include "scf_5g_fapi_l1_limits.hpp"
#include "scf_5g_fapi_parser_helpers.hpp"
#include "scf_5g_fapi_slot_concepts.hpp"
#include "scf_5g_fapi_tags.hpp"
#include "scf_5g_fapi_tti_dispatch.hpp"
#include "scf_5g_fapi_ul_pdu_parsers.hpp"
#include "nv_fapi_tti_pdu_counts.hpp"
#include "nv_phy_mac_transport.hpp"
#include "scf_5g_fapi.h"
#include "nvlog.h"

namespace scf_5g_fapi
{

namespace detail {

    /**
     * Map a UL TTI PDU type enum value to its nPDUsOfEachType[] array index.
     *
     * The SCF FAPI 10.04 array indices (UL_TTI_NPDUS_IDX_*) are distinct from
     * the per-PDU wire pdu_type values (scf_fapi_ul_tti_pdu_type_t).  In
     * particular UL_TTI_PDU_TYPE_SRS == 3 but UL_TTI_NPDUS_IDX_SRS == 4, so
     * casting the enum directly to an array index gives the wrong slot for SRS.
     *
     * @param[in] t  UL TTI PDU type.
     * @return       Corresponding UL_TTI_NPDUS_IDX_* value.
     *               Return value must be checked.
     */
    [[nodiscard]] inline constexpr uint16_t ul_npdus_idx(scf_fapi_ul_tti_pdu_type_t t) noexcept
    {
        switch (t)
        {
            case UL_TTI_PDU_TYPE_PRACH: return UL_TTI_NPDUS_IDX_PRACH;
            case UL_TTI_PDU_TYPE_PUSCH: return UL_TTI_NPDUS_IDX_PUSCH;
            case UL_TTI_PDU_TYPE_PUCCH: return UL_TTI_NPDUS_IDX_PUCCH_F01;
            case UL_TTI_PDU_TYPE_SRS:   return UL_TTI_NPDUS_IDX_SRS;
            case UL_TTI_PDU_TYPE_PUCCH_2_3_4: return UL_TTI_NPDUS_IDX_PUCCH_F234;
            case UL_TTI_PDU_TYPE_MsgA_PUSCH:  return UL_TTI_NPDUS_IDX_MsgA_PUSCH;

            default:                     return 0u;
        }
    }

    /**
     * PDUs of an active UL TTI PDU type in a message, from its store-time
     * counts. PUCCH counts both format lanes, as PucchPduParser parses every
     * format.
     *
     * @param[in] t       UL TTI PDU type.
     * @param[in] counts  The message's store-time PDU counts.
     * @return            PDUs of this type. Return value must be checked.
     */
    [[nodiscard]] constexpr uint16_t ul_stored_count(const scf_fapi_ul_tti_pdu_type_t t,
                                                     const nv::NvUlTtiPduCounts& counts) noexcept
    {
        return (t == UL_TTI_PDU_TYPE_PUCCH) ? counts.pucch() : counts.by_type[ul_npdus_idx(t)];
    }

#ifdef SCF_FAPI_10_04
    /**
     * Expected dispatch count for an active UL TTI PDU type.
     *
     * PUCCH formats 0/1 and 2/3/4 share the UL_TTI_PDU_TYPE_PUCCH wire type and are
     * both parsed by PucchPduParser (parse_pucch_pdu_common switches on format_type),
     * so its expected count spans both nPDUsOfEachType lanes (F01 + F234). Every other
     * type maps to its single lane.
     *
     * @param[in] t    UL TTI PDU type.
     * @param[in] req  UL TTI request carrying nPDUsOfEachType.
     * @return         Expected number of PDUs of this type. Return value must be checked.
     */
    [[nodiscard]] inline uint16_t ul_npdus_expected_count(scf_fapi_ul_tti_pdu_type_t t,
                                                          const scf_fapi_ul_tti_req_t& req) noexcept
    {
        if (t == UL_TTI_PDU_TYPE_PUCCH)
        {
            return static_cast<uint16_t>(req.nPDUsOfEachType[UL_TTI_NPDUS_IDX_PUCCH_F01]
                                         + req.nPDUsOfEachType[UL_TTI_NPDUS_IDX_PUCCH_F234]);
        }
        return req.nPDUsOfEachType[ul_npdus_idx(t)];
    }
#endif // SCF_FAPI_10_04
} // namespace detail

// ---------------------------------------------------------------------------
// ULSlotProcessor
// ---------------------------------------------------------------------------

/**
 * Processes a batch of UL_TTI.request IPC messages for one slot.
 *
 * Only PDUs whose type is listed in the ActiveTypes template parameter pack
 * are dispatched; all other PDU types in the message are silently skipped.
 *
 * With SCF_FAPI_10_04:
 *   1. Skips messages where none of the active types have any PDUs.
 *   2. Validates that sum(nPDUsOfEachType[0..5]) == num_pdus  (pre-check).
 *   3. Dispatches active-type PDUs via TtiDispatch::dispatch_pdus_typed.
 *   4. Verifies that per-active-type dispatch counts match nPDUsOfEachType  (post-check).
 *
 * Without SCF_FAPI_10_04:
 *   1. When the store-time per-type PDU counts are supplied (@c ul_counts),
 *      skips messages where none of the active types have any PDUs.
 *   2. Dispatches active-type PDUs via TtiDispatch::dispatch_pdus_typed
 *      (type filtering at dispatch_one level; no count validation).
 *
 * A PUSCH fapi_config_check_mask rejection is recorded and the remaining cell
 * messages in the batch are still parsed. process() then returns
 * @c SlotParseError::Code::FapiConfigCheck in both versions. The 10.04 count
 * check is skipped for the rejected message and is not required for that report.
 * If a later message fails, process() still stops there but returns the
 * recorded FapiConfigCheck rather than the later error. The store-replay caller uses the code to unregister an empty PUSCH channel.
 *
 * Returns success (empty @c SlotParseResult) on success, or @c tl::unexpected with
 * @c SlotParseError on the first failure.
 *
 * @tparam V  Type satisfying UlModuleView (e.g. PhyModuleView).
 */
template<UlModuleView V>
class ULSlotProcessor final
{
#ifdef SCF_FAPI_10_04
    using Dispatch = TtiDispatch<scf_fapi_ul_tti_pdu_type_t,
                                  PrachPduParser<V>,
                                  PuschPduParser<V>,
                                  PucchPduParser<V>,
                                  Pucch234PduParser<V>,
                                  SrsPduParser<V>,
                                  MsgAPuschPduParser<V>>;
#else
    using Dispatch = TtiDispatch<scf_fapi_ul_tti_pdu_type_t,
                                  PrachPduParser<V>,
                                  PuschPduParser<V>,
                                  PucchPduParser<V>,
                                  Pucch234PduParser<V>,
                                  SrsPduParser<V>>;
#endif
public:
#ifdef SCF_FAPI_10_04
    explicit ULSlotProcessor(V& view) noexcept
        : view_{&view}
        , dispatch_{PrachPduParser<V>{view},
                    PuschPduParser<V>{view},
                    PucchPduParser<V>{view},
                    Pucch234PduParser<V>{view},
                    SrsPduParser<V>{view},
                    MsgAPuschPduParser<V>{view}}
    {}
#else
    explicit ULSlotProcessor(V& view) noexcept
        : view_{&view}
        , dispatch_{PrachPduParser<V>{view},
                    PuschPduParser<V>{view},
                    PucchPduParser<V>{view},
                    Pucch234PduParser<V>{view},
                    SrsPduParser<V>{view}}
    {}
#endif

    /**
     * Process a batch of UL_TTI.request messages, dispatching only PDUs whose
     * type appears in the ActiveTypes template parameter pack.
     *
     * @tparam ActiveTypes  One or more UL TTI PDU type enum values to filter and process;
     *                      PDUs of all other types are silently skipped.
     * @param[in] msgs   Contiguous sequence of message descriptors to process
     *                   (@c std::span<const nv::phy_mac_msg_desc>); length is @c msgs.size().
     * @param[in] ul_counts  Optional store-time PDU-count sidecars parallel to
     *                   @p msgs; when supplied, messages without active-type
     *                   PDUs are skipped and the SRS setup reuses the cached
     *                   count instead of re-walking the payload (10.02). Empty
     *                   (default) for serial/test callers with no sidecar.
     * @param[in,out] l1 Optional L1-limit admission of the slot that @p msgs
     *                   belong to, planned with @p msgs in the same order. Each
     *                   active parser that enforces L1 limits gets its admission
     *                   for every message. Null (default) leaves the parsers'
     *                   own limit checks.
     * @return           Success (empty @c SlotParseResult), or
     *                   @c tl::unexpected(@c SlotParseError) on the first failure.
     *                   Return value must be checked.
     */
    template<scf_fapi_ul_tti_pdu_type_t... ActiveTypes>
    [[nodiscard]] SlotParseResult
    process(std::span<const nv::phy_mac_msg_desc>                msgs,
            [[maybe_unused]] std::span<const nv::NvUlTtiPduCounts> ul_counts = {},
            SlotL1Admission*                                     l1        = nullptr) noexcept
    {
        bool fapi_config_rejected = false;
        uint16_t fapi_config_sfn = 0;
        uint16_t fapi_config_slot = 0;
        // A recorded PUSCH rejection outranks a later message's error, so the
        // caller still sees FapiConfigCheck and can drop an empty PUSCH channel.
        const auto fail = [&](const SlotParseError later) noexcept -> SlotParseResult {
            if (fapi_config_rejected)
            {
                NVLOGW_FMT(detail::k_tag,
                           "ULSlotProcessor: {} at sfn={} slot={} after FapiConfigCheck; "
                           "reporting FapiConfigCheck",
                           to_string(later.code), later.sfn, later.slot);
                return tl::unexpected(SlotParseError{
                    SlotParseError::Code::FapiConfigCheck, fapi_config_sfn, fapi_config_slot});
            }
            return tl::unexpected(later);
        };
        for (const auto& msg : msgs)
        {
            const std::size_t msg_idx = static_cast<std::size_t>(&msg - msgs.data());
            // Skip a message without PDUs of the active types by its store-time
            // counts, before its body is read: a message stored with a missing
            // or short body has zero counts.
            if (msg_idx < ul_counts.size() &&
                ((detail::ul_stored_count(ActiveTypes, ul_counts[msg_idx]) == 0u) && ...))
            {
                continue;
            }
            const auto* req = detail::extract_req<scf_fapi_ul_tti_req_t>(msg);
            if (!req)
            {
                return fail(SlotParseError{SlotParseError::Code::NullBuffer, 0u, 0u});
            }
            const uint16_t log_sfn = req->sfn;
            const uint16_t log_slot = req->slot;
            [[maybe_unused]] const uint16_t log_num_pdus = req->num_pdus;

#ifdef SCF_FAPI_10_04
            NVLOGD_FMT(detail::k_tag,
                       "ULSlotProcessor: cell_id={} sfn={} slot={} num_pdus={} msg_len={} "
                       "nPusch={} nPrach={} nPucchF01={} nPucchF234={} nSrs={} nMsgA={}",
                       msg.cell_id, log_sfn, log_slot,
                       log_num_pdus, msg.msg_len,
                       req->nPDUsOfEachType[UL_TTI_NPDUS_IDX_PUSCH],
                       req->nPDUsOfEachType[UL_TTI_NPDUS_IDX_PRACH],
                       req->nPDUsOfEachType[UL_TTI_NPDUS_IDX_PUCCH_F01],
                       req->nPDUsOfEachType[UL_TTI_NPDUS_IDX_PUCCH_F234],
                       req->nPDUsOfEachType[UL_TTI_NPDUS_IDX_SRS],
                       req->nPDUsOfEachType[UL_TTI_NPDUS_IDX_MsgA_PUSCH]);
            // Skip message if none of the active types have any PDUs.
            if (((detail::ul_npdus_expected_count(ActiveTypes, *req) == 0u) && ...))
            {
                continue;
            }

            if (!validate_sum(req))
            {
                return fail(
                    SlotParseError{SlotParseError::Code::PduCountMismatch, req->sfn, req->slot});
            }
#else
            // Reuse the store-time sidecar counts when supplied.
            const bool has_counts = msg_idx < ul_counts.size();
#endif

            begin_l1_admission<ActiveTypes...>(l1, nv::PhyCellId{msg.cell_id},
                                               static_cast<std::uint16_t>(msg_idx));

            // Bind per-type parsers to this message's logical carrier index
            // before dispatch. Mirrors the PDSCH path's setup_cell — the PDUs
            // themselves carry phys_cell_id (3GPP PCI 0-1007), not the logical
            // idx, so parsers cannot derive the cell index from the PDU alone.
            //
            // SRS state-reset is idempotent per (sfn, slot, cell_id); a pre-10.04
            // request has no per-type PDU count to gate on, so without the
            // store-time counts the call runs on every UL slot. If the slot has
            // no SRS PDU, dispatch_pdus_typed below simply doesn't invoke
            // SrsPduParser::parse and the reset state goes unused. PRACH is
            // gated only on 10.04 since older flows didn't route PRACH through
            // this path.
#ifdef SCF_FAPI_10_04
            if constexpr (((UL_TTI_PDU_TYPE_SRS == ActiveTypes) || ...))
            {
                if (req->nPDUsOfEachType[UL_TTI_NPDUS_IDX_SRS] != 0u)
                {
                    dispatch_.template get_parser<SrsPduParser<V>>().setup_cell(*req, msg.cell_id);
                }
            }
            if constexpr (((UL_TTI_PDU_TYPE_PRACH == ActiveTypes) || ...))
            {
                if (req->nPDUsOfEachType[UL_TTI_NPDUS_IDX_PRACH] != 0u)
                {
                    dispatch_.template get_parser<PrachPduParser<V>>().setup_cell(msg.cell_id);
                }
            }
            if constexpr (((UL_TTI_PDU_TYPE_PUCCH == ActiveTypes) || ...))
            {
                // PUCCH F0/1 and F2/3/4 both arrive as UL_TTI_PDU_TYPE_PUCCH and are
                // parsed by PucchPduParser, so gate setup on either lane being non-empty.
                if (detail::ul_npdus_expected_count(UL_TTI_PDU_TYPE_PUCCH, *req) != 0u)
                {
                    dispatch_.template get_parser<PucchPduParser<V>>().setup_cell(*req, msg.cell_id);
                }
            }
            if constexpr (((UL_TTI_PDU_TYPE_PUCCH_2_3_4 == ActiveTypes) || ...))
            {
                if (req->nPDUsOfEachType[UL_TTI_NPDUS_IDX_PUCCH_F234] != 0u)
                {
                    dispatch_.template get_parser<Pucch234PduParser<V>>().setup_cell(*req, msg.cell_id);
                }
            }
#else
            if constexpr (((UL_TTI_PDU_TYPE_SRS == ActiveTypes) || ...))
            {
                // Reuse the store-time sidecar SRS count when the driver supplies
                // it; -1 (serial/test callers with no sidecar) falls back to a walk.
                const int32_t srs_from_sidecar =
                    has_counts ? static_cast<int32_t>(ul_counts[msg_idx].srs()) : -1;
                dispatch_.template get_parser<SrsPduParser<V>>().setup_cell(
                    *req, msg.cell_id, detail::tti_payload_end(msg), srs_from_sidecar);
            }
            if constexpr (((UL_TTI_PDU_TYPE_PRACH == ActiveTypes) || ...))
            {
                dispatch_.template get_parser<PrachPduParser<V>>().setup_cell(msg.cell_id);
            }
            if constexpr (((UL_TTI_PDU_TYPE_PUCCH == ActiveTypes) || ...))
            {
                dispatch_.template get_parser<PucchPduParser<V>>().setup_cell(*req, msg.cell_id);
            }
            if constexpr (((UL_TTI_PDU_TYPE_PUCCH_2_3_4 == ActiveTypes) || ...))
            {
                dispatch_.template get_parser<Pucch234PduParser<V>>().setup_cell(*req, msg.cell_id);
            }
#endif
            // Per-message cell setup: call setup_cell() on parsers that define it.
            // Independent `if constexpr` (not `else if`): SRS and PUSCH setup are
            // not mutually exclusive.  A future process<...SRS, PUSCH...>
            // instantiation must run both setups; chaining this to the SRS branch
            // above would silently skip PUSCH setup_cell whenever SRS is also active.
            // A message whose PUSCH PDUs are all rejected by L1-limit admission
            // gets no PUSCH cell; its PDUs are still dispatched to be rejected.
            if constexpr (((UL_TTI_PDU_TYPE_PUSCH == ActiveTypes) || ...))
            {
                auto& pusch = dispatch_.template get_parser<PuschPduParser<V>>();
#ifdef SCF_FAPI_10_04
                // Arm the field-check latch for every message, including one whose
                // declared PUSCH count is zero, so dispatch never sees the previous
                // message's rejection. setup_cell() re-arms it for PUSCH-bearing cells.
                pusch.arm_validate_state(msg.cell_id);
                if (req->nPDUsOfEachType[detail::ul_npdus_idx(UL_TTI_PDU_TYPE_PUSCH)] != 0u && pusch.may_admit())
                {
                    pusch.setup_cell(*req, msg.cell_id);
                }
#else
                if (pusch.may_admit())
                {
                    pusch.setup_cell(*req, msg.cell_id);
                }
#endif
            }

            const auto* payload_start = req->payload;
            if (payload_start == nullptr) [[unlikely]] {
                NVLOGW_FMT(detail::k_tag,
                           "UL slot processor: sfn={} slot={} payload=null — skipping",
                           req->sfn, req->slot);
                continue;
            }
            const auto* payload_end   =
                static_cast<const uint8_t*>(msg.msg_buf) + msg.msg_len;
            if (payload_end <= payload_start) [[unlikely]] {
                NVLOGW_FMT(detail::k_tag,
                           "UL slot processor: sfn={} slot={} invalid payload bounds — "
                           "msg_buf={} msg_len={} payload_start={} payload_end={} — skipping",
                           req->sfn, req->slot,
                           msg.msg_buf, msg.msg_len,
                           static_cast<void*>(const_cast<uint8_t*>(payload_start)),
                           static_cast<void*>(const_cast<uint8_t*>(payload_end)));
                continue;
            }
            const auto  payload_bytes =
                static_cast<std::size_t>(payload_end - payload_start);

            auto result = dispatch_.template dispatch_pdus_typed<ActiveTypes...>(
                req->sfn, req->slot,
                std::span{payload_start, payload_bytes},
                req->num_pdus);
            NVLOGD_FMT(detail::k_tag,
                       "ULSlotProcessor: cell_id={} sfn={} slot={} processed={} skipped_unknown={}",
                       msg.cell_id, log_sfn, log_slot, result.processed, result.skipped_unknown);

            // SCF_FAPI_10_04 defaults off. Record the rejection and keep parsing
            // later cells. The count check is skipped for this message because the
            // stopped parse would fail it. The caller unregisters PUSCH only when
            // this code is returned and the group has no accepted UEs.
            if constexpr (((UL_TTI_PDU_TYPE_PUSCH == ActiveTypes) || ...))
            {
                if (dispatch_.template get_parser<PuschPduParser<V>>().fapi_config_check_rejected())
                {
                    if (!fapi_config_rejected)
                    {
                        fapi_config_rejected = true;
                        fapi_config_sfn = req->sfn;
                        fapi_config_slot = req->slot;
                    }
                    continue;
                }
            }

#ifdef SCF_FAPI_10_04
            if (!verify_per_type_counts_typed<ActiveTypes...>(result, req))
            {
                return fail(
                    SlotParseError{SlotParseError::Code::PerTypeMismatch, req->sfn, req->slot});
            }
#endif
        }
        if (fapi_config_rejected)
        {
            return tl::unexpected(
                SlotParseError{SlotParseError::Code::FapiConfigCheck, fapi_config_sfn, fapi_config_slot});
        }
        return {};
    }

private:
    gsl_lite::not_null<V*> view_; //!< Non-owning; must outlive this processor.
    Dispatch dispatch_;

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    /**
     * Hands each active parser that enforces L1 limits its admission for the
     * PDUs of one message; without a slot admission, a disabled one, so the
     * parsers apply their own checks.
     *
     * @tparam ActiveTypes  UL TTI PDU type enum values being dispatched.
     * @param[in,out] l1       L1-limit admission of the slot, or null.
     * @param[in]     cell     PHY cell of the message.
     * @param[in]     msg_idx  Index of the message among the slot's UL_TTI messages.
     */
    template<scf_fapi_ul_tti_pdu_type_t... ActiveTypes>
    void begin_l1_admission(SlotL1Admission* const l1, const nv::PhyCellId cell, const std::uint16_t msg_idx) noexcept
    {
        if constexpr (((UL_TTI_PDU_TYPE_PUSCH == ActiveTypes) || ...))
        {
            dispatch_.template get_parser<PuschPduParser<V>>().set_l1_admission(
                l1 != nullptr ? l1->admission<PuschL1Limit>(cell, msg_idx) : L1Admission<PuschL1Limit>{});
        }
        if constexpr (((UL_TTI_PDU_TYPE_PRACH == ActiveTypes) || ...))
        {
            dispatch_.template get_parser<PrachPduParser<V>>().set_l1_admission(
                l1 != nullptr ? l1->admission<PrachL1Limit>(cell, msg_idx) : L1Admission<PrachL1Limit>{});
        }
        if constexpr (((UL_TTI_PDU_TYPE_SRS == ActiveTypes) || ...))
        {
            dispatch_.template get_parser<SrsPduParser<V>>().set_l1_admission(
                l1 != nullptr ? l1->admission<SrsL1Limit>(cell, msg_idx) : L1Admission<SrsL1Limit>{});
        }
        if constexpr (((UL_TTI_PDU_TYPE_PUCCH == ActiveTypes) || ...) ||
                      ((UL_TTI_PDU_TYPE_PUCCH_2_3_4 == ActiveTypes) || ...))
        {
            // PUCCH is limited by the cell group's configured capacity. Without
            // the group's PUCCH params, the parsers keep their own check.
            const auto* const group = view_->group_command();
            const auto admission = (l1 != nullptr && group != nullptr && group->pucch)
                                       ? l1->pucch_admission(cell, group->pucch->capacity)
                                       : L1Admission<PucchL1Limit>{};
            if constexpr (((UL_TTI_PDU_TYPE_PUCCH == ActiveTypes) || ...))
            {
                dispatch_.template get_parser<PucchPduParser<V>>().set_l1_admission(admission);
            }
            if constexpr (((UL_TTI_PDU_TYPE_PUCCH_2_3_4 == ActiveTypes) || ...))
            {
                dispatch_.template get_parser<Pucch234PduParser<V>>().set_l1_admission(admission);
            }
        }
    }


#ifdef SCF_FAPI_10_04
    /**
     * Pre-check: verify that the sum of all 6 PDU-type counts equals num_pdus.
     *
     * Only available when SCF_FAPI_10_04 is defined (requires nPDUsOfEachType).
     *
     * @param[in] req  UL TTI request to validate.
     * @return         true if the sum matches num_pdus; false otherwise.
     *                 Return value must be checked.
     */
    [[nodiscard]] static bool validate_sum(const scf_fapi_ul_tti_req_t* req) noexcept
    {
        // Per SCF 222.10.04 Table 3-46, nPDUsOfEachType carries six UL TTI PDU
        // counts (PRACH, PUSCH, PUCCH_F01, PUCCH_F234, SRS, MsgA-PUSCH).  Any
        // trailing array entries are not summable against num_pdus, so bound
        // the accumulator to the spec-defined PDU-type count to avoid false
        // PerTypeMismatch on releases that grow the array.
        static constexpr uint16_t k_ul_npdus_summable = 6u;
        uint32_t total = 0;
        for (uint16_t idx = 0; idx < k_ul_npdus_summable; ++idx)
        {
            total += req->nPDUsOfEachType[idx];
        }

        if (total != req->num_pdus)
        {
            NVLOGW_FMT(detail::k_tag,
                       "UL TTI sfn={} slot={}: nPDUsOfEachType sum={} != num_pdus={}",
                       req->sfn, req->slot, total, req->num_pdus);
            return false;
        }
        return true;
    }

    /**
     * Post-check: verify per-active-type dispatch counts against nPDUsOfEachType.
     *
     * Only parsers whose pdu_type is in ActiveTypes are checked; others are
     * compile-time no-ops. Only available when SCF_FAPI_10_04 is defined.
     *
     * @tparam ActiveTypes  UL TTI PDU type enum values that were dispatched.
     * @param[in] result    Dispatch result containing per-parser hit counts.
     * @param[in] req       UL TTI request containing the expected counts.
     * @return              true when all active-type counts match; false on first mismatch.
     *                      Return value must be checked.
     */
    template<scf_fapi_ul_tti_pdu_type_t... ActiveTypes>
    [[nodiscard]] static bool
    verify_per_type_counts_typed(const typename Dispatch::result_t& result,
                                  const scf_fapi_ul_tti_req_t* req) noexcept
    {
        bool err = false;

        [&]<std::size_t... Is>(std::index_sequence<Is...>)
        {
            (... || [&]
            {
                constexpr auto pt = Dispatch::template parser_pdu_type<Is>();
                // Only verify parsers in the active type set.
                if constexpr (!((pt == ActiveTypes) || ...)) { return false; }
                const uint16_t expected = detail::ul_npdus_expected_count(pt, *req);
                const uint16_t actual   = result.per_parser_counts[Is];
                if (expected != actual)
                {
                    NVLOGW_FMT(detail::k_tag,
                               "UL TTI sfn={} slot={} pdu_type={} expected={} got={}",
                               req->sfn, req->slot,
                               static_cast<std::underlying_type_t<scf_fapi_ul_tti_pdu_type_t>>(pt), expected, actual);
                    err = true;
                    return true;  // stop fold on first mismatch
                }
                return false;
            }());
        }(std::make_index_sequence<Dispatch::parser_count>{});

        return !err;
    }
#endif // SCF_FAPI_10_04
};

} // namespace scf_5g_fapi

#endif // SCF_5G_FAPI_UL_SLOT_PROCESSOR_HPP_INCLUDED_
