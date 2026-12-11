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
 * @file test_l1_limits.cpp
 * @brief Unit tests for scf_5g_fapi_l1_limits.hpp.
 *
 * Every group is table-driven:
 *   AdmitCountedTest     — the counting rule
 *   L1MessageQuotaTest   — the per-message quota
 *   L1PlanGrantTest      — quota grants per scope, shared budgets, configured PRACH
 *                          capacity, cell-group exhaustion, unknown cells and indices
 *   L1PlanCapacityTest   — the capacity the plan applies per channel and cell
 *   L1PdschQuotaTest     — the PDSCH quota of each DL_TTI message
 *   L1HeaderQuotaTest,
 *   L1RunningCountTest   — one row per channel type under each strategy: admitted
 *                          prefix, one report per (cell, request), code, message id,
 *                          identities
 *   L1ScenarioTest       — slots end to end: wrong header counts, the PDCCH DCI bound,
 *                          the CORESET budget shared by DL_TTI and UL_DCI, PUCCH formats,
 *                          report aggregation, identity filtering and bounds, unknown
 *                          cells, disabled slots, slot reuse
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "scf_5g_fapi_l1_limits.hpp"

namespace scf_5g_fapi
{
namespace
{

constexpr auto SSB_CAPACITY        = static_cast<std::uint16_t>(SsbL1Limit::CAPACITY);
constexpr auto PDCCH_CAPACITY      = static_cast<std::uint16_t>(PdcchL1Limit::CAPACITY); //!< CUPHY_PDCCH_N_MAX_CORESETS_PER_CELL.
// Coresets left for UL_DCI after a DL_TTI that leaves two free. Clamped so a small
// CUPHY_PDCCH_N_MAX_CORESETS_PER_CELL cannot wrap the unsigned subtraction.
constexpr auto PDCCH_UL_HEADROOM   = static_cast<std::uint16_t>(std::min<std::uint32_t>(2U, PDCCH_CAPACITY));
constexpr auto PDCCH_DL_USED       = static_cast<std::uint16_t>(PDCCH_CAPACITY - PDCCH_UL_HEADROOM);
constexpr auto PDCCH_UL_REJECTED   = static_cast<std::uint16_t>(5U - PDCCH_UL_HEADROOM); //!< Of the 5 UL_DCI PDUs.
// Their drops: each adds its CORESET and its one DCI, as the legacy count does.
constexpr auto PDCCH_UL_REJECTED_DROPS = static_cast<std::uint16_t>(2U * PDCCH_UL_REJECTED);
constexpr auto PDSCH_CAPACITY      = static_cast<std::uint16_t>(PdschL1Limit::CAPACITY); //!< Follows cuphy.h PDSCH_MAX_UES_PER_CELL_GROUP.
// PDSCH slots left for later messages after the first one in a shared group. Clamped so a small
// PDSCH_MAX_UES_PER_CELL_GROUP cannot wrap the unsigned subtraction.
constexpr auto PDSCH_SHARED_LEFT   = static_cast<std::uint16_t>(
    std::min<std::uint32_t>(10U, PDSCH_CAPACITY > 0U ? PDSCH_CAPACITY - 1U : 0U));
constexpr auto PDSCH_SHARED_FIRST  = static_cast<std::uint16_t>(PDSCH_CAPACITY - PDSCH_SHARED_LEFT);
constexpr auto CSIRS_CELL_CAPACITY = static_cast<std::uint16_t>(CsirsL1Limit::CAPACITY);
constexpr auto PUSCH_CAPACITY      = static_cast<std::uint16_t>(PuschL1Limit::CAPACITY);
constexpr auto SRS_CELL_CAPACITY   = static_cast<std::uint16_t>(SrsL1Limit::CAPACITY);
constexpr auto PRACH_CAPACITY      = static_cast<std::uint16_t>(PrachL1Limit::CAPACITY);
constexpr std::uint16_t PRACH_CONFIGURED = 2U; //!< Configured PRACH occasions unless a row sets its own.

constexpr auto SSB_CODE   = static_cast<std::uint8_t>(SCF_FAPI_SSB_PBCH_L1_LIMIT_EXCEEDED);
constexpr auto PDCCH_CODE = static_cast<std::uint8_t>(SCF_FAPI_PDCCH_L1_LIMIT_EXCEEDED);
constexpr auto PDSCH_CODE = static_cast<std::uint8_t>(SCF_FAPI_PDSCH_L1_LIMIT_EXCEEDED);
constexpr auto CSIRS_CODE = static_cast<std::uint8_t>(SCF_FAPI_CSIRS_L1_LIMIT_EXCEEDED);
constexpr auto PUSCH_CODE = static_cast<std::uint8_t>(SCF_FAPI_PUSCH_L1_LIMIT_EXCEEDED);
constexpr auto PUCCH_CODE = static_cast<std::uint8_t>(SCF_FAPI_PUCCH_L1_LIMIT_EXCEEDED);

constexpr std::uint16_t SSB_TYPE   = DL_TTI_PDU_TYPE_SSB;
constexpr std::uint16_t PDCCH_TYPE = DL_TTI_PDU_TYPE_PDCCH;
constexpr std::uint16_t PDSCH_TYPE = DL_TTI_PDU_TYPE_PDSCH;
constexpr std::uint16_t CSIRS_TYPE = DL_TTI_PDU_TYPE_CSI_RS;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Test name of a table row.
template<typename Case>
std::string case_name(const testing::TestParamInfo<Case>& param_info)
{
    return std::string{param_info.param.name};
}

/// Calls fn.template operator()<T>() with the traits type of @p channel.
template<typename Fn>
void with_traits(const L1Channel channel, Fn&& fn)
{
    switch (channel)
    {
        case L1Channel::Ssb: fn.template operator()<SsbL1Limit>(); return;
        case L1Channel::Pdcch: fn.template operator()<PdcchL1Limit>(); return;
        case L1Channel::PdcchUlDci: fn.template operator()<PdcchUlDciL1Limit>(); return;
        case L1Channel::Pdsch: fn.template operator()<PdschL1Limit>(); return;
        case L1Channel::Csirs: fn.template operator()<CsirsL1Limit>(); return;
        case L1Channel::Pusch: fn.template operator()<PuschL1Limit>(); return;
        case L1Channel::Pucch: fn.template operator()<PucchL1Limit>(); return;
        case L1Channel::Srs: fn.template operator()<SrsL1Limit>(); return;
        case L1Channel::Prach: fn.template operator()<PrachL1Limit>(); return;
    }
}

template<CountedL1Limit T>
constexpr std::size_t dl_count_index() noexcept
{
    if constexpr (std::same_as<T, SsbL1Limit>) { return DL_TTI_NPDUS_IDX_SSB; }
    else if constexpr (std::same_as<T, PdcchL1Limit>) { return DL_TTI_NPDUS_IDX_PDCCH; }
    else if constexpr (std::same_as<T, PdschL1Limit>) { return DL_TTI_NPDUS_IDX_PDSCH; }
    else if constexpr (std::same_as<T, CsirsL1Limit>) { return DL_TTI_NPDUS_IDX_CSI_RS; }
    else { static_assert(sizeof(T) == 0U, "not a DL_TTI channel"); }
}

template<CountedL1Limit T>
constexpr std::size_t ul_count_index() noexcept
{
    if constexpr (std::same_as<T, PuschL1Limit>) { return UL_TTI_NPDUS_IDX_PUSCH; }
    else if constexpr (std::same_as<T, SrsL1Limit>) { return UL_TTI_NPDUS_IDX_SRS; }
    else if constexpr (std::same_as<T, PrachL1Limit>) { return UL_TTI_NPDUS_IDX_PRACH; }
    else { static_assert(sizeof(T) == 0U, "not a planned UL_TTI channel"); }
}

/// One stored message carrying `count` PDUs of one channel and nothing else.
struct PlannedMessage final
{
    L1Channel     channel{};
    std::uint16_t msg_idx{};
    std::int32_t  cell{};
    std::uint16_t count{};
    std::uint16_t prach_capacity{PRACH_CONFIGURED};
};

/// Adds @p message to an L1AdmissionPlan or a SlotL1Admission. PUCCH is never planned.
template<typename Target>
void add_planned(Target& target, const PlannedMessage& message)
{
    const nv::PhyCellId cell{message.cell};
    with_traits(message.channel, [&]<typename T>() {
        if constexpr (T::REQUEST == FapiRequest::UlDci)
        {
            target.add_ul_dci(message.msg_idx, cell, message.count);
        }
        else if constexpr (T::REQUEST == FapiRequest::DlTti)
        {
            nv::NvDlTtiPduCounts counts{};
            counts.by_type[dl_count_index<T>()] = message.count;
            target.add_dl_tti(message.msg_idx, cell, counts);
        }
        else if constexpr (!std::same_as<T, PucchL1Limit>)
        {
            nv::NvUlTtiPduCounts counts{};
            counts.by_type[ul_count_index<T>()] = message.count;
            target.add_ul_tti(message.msg_idx, cell, counts, message.prach_capacity);
        }
    });
}

/// A report copied out of SlotL1Admission::for_each_report().
struct SeenReport final
{
    std::int32_t             cell{};
    FapiRequest              request{};
    scf_fapi_message_id_e    message_id{};
    std::uint8_t             error_code{};
    std::uint16_t             dropped{};
    std::vector<RejectedPdu>  pdus;
    std::vector<std::uint8_t> pdu_error_codes; //!< Parallel to pdus.
};

std::vector<SeenReport> collect_reports(const SlotL1Admission& slot)
{
    std::vector<SeenReport> reports;
    slot.for_each_report([&reports](const L1LimitReport& report) {
        SeenReport seen{.cell       = report.cell().get(),
                        .request    = report.request(),
                        .message_id = report.message_id(),
                        .error_code = report.error_code(),
                        .dropped    = report.dropped()};
        report.for_each_pdu([&seen](const RejectedPdu& pdu, const std::uint8_t error_code) {
            seen.pdus.push_back(pdu);
            seen.pdu_error_codes.push_back(error_code);
        });
        reports.push_back(std::move(seen));
    });
    return reports;
}

constexpr scf_fapi_message_id_e expected_message_id(const FapiRequest request) noexcept
{
    switch (request)
    {
        case FapiRequest::DlTti: return SCF_FAPI_DL_TTI_REQUEST;
        case FapiRequest::UlTti: return SCF_FAPI_UL_TTI_REQUEST;
        case FapiRequest::UlDci: return SCF_FAPI_UL_DCI_REQUEST;
    }
    return SCF_FAPI_DL_TTI_REQUEST;
}

/// The report a test expects. The identity vectors check the leading identities.
struct ExpectedReport final
{
    std::int32_t               cell{};
    FapiRequest                request{};
    std::uint8_t               error_code{};
    std::uint16_t              dropped{};
    std::size_t                identities{};
    std::vector<std::uint16_t> pdu_types;
    std::vector<std::uint16_t> rntis;
    std::vector<std::uint16_t> pdu_indices;
    std::vector<std::uint8_t>  pdu_error_codes;
};

void expect_reports(const std::vector<SeenReport>& seen, const std::vector<ExpectedReport>& expected)
{
    ASSERT_EQ(seen.size(), expected.size());
    for (std::size_t r = 0U; r < seen.size(); ++r)
    {
        const SeenReport&     got  = seen[r];
        const ExpectedReport& want = expected[r];
        EXPECT_EQ(got.cell, want.cell) << "report " << r;
        EXPECT_EQ(got.request, want.request) << "report " << r;
        EXPECT_EQ(got.message_id, expected_message_id(want.request)) << "report " << r;
        EXPECT_EQ(got.error_code, want.error_code) << "report " << r;
        EXPECT_EQ(got.dropped, want.dropped) << "report " << r;
        ASSERT_EQ(got.pdus.size(), want.identities) << "report " << r;
        ASSERT_LE(want.pdu_types.size(), got.pdus.size()) << "report " << r;
        ASSERT_LE(want.rntis.size(), got.pdus.size()) << "report " << r;
        ASSERT_LE(want.pdu_indices.size(), got.pdus.size()) << "report " << r;
        ASSERT_LE(want.pdu_error_codes.size(), got.pdu_error_codes.size()) << "report " << r;
        for (std::size_t k = 0U; k < want.pdu_types.size(); ++k)
        {
            EXPECT_EQ(got.pdus[k].pdu_type, want.pdu_types[k]) << "report " << r << " identity " << k;
        }
        for (std::size_t k = 0U; k < want.rntis.size(); ++k)
        {
            EXPECT_EQ(got.pdus[k].rnti, want.rntis[k]) << "report " << r << " identity " << k;
        }
        for (std::size_t k = 0U; k < want.pdu_indices.size(); ++k)
        {
            EXPECT_EQ(got.pdus[k].pdu_index, want.pdu_indices[k]) << "report " << r << " identity " << k;
        }
        for (std::size_t k = 0U; k < want.pdu_error_codes.size(); ++k)
        {
            EXPECT_EQ(got.pdu_error_codes[k], want.pdu_error_codes[k]) << "report " << r << " identity " << k;
        }
    }
}

/// A PDCCH PDU followed by complete DCIs, as the admission reads it: each DCI has its header,
/// beamforming, power info and payload header, with no PRGs and no payload bytes. DCI j carries
/// RNTI first_rnti + j. The buffer holds at least one DCI, so that identity() can read an RNTI
/// even when the PDU declares none.
class PdcchWithDci final
{
public:
    /// Bytes of one DCI with no PRGs and no payload.
    static constexpr std::size_t DCI_BYTES = sizeof(scf_fapi_dl_dci_t) + sizeof(scf_fapi_tx_precoding_beamforming_t) +
                                             sizeof(scf_fapi_pdcch_tx_power_info_t) + sizeof(scf_fapi_pdcch_dci_payload_t);

    /**
     * Readable size of a PDU that declares @p num_dl_dci DCIs.
     *
     * @param[in] num_dl_dci DCIs the PDU declares.
     * @return Bytes of the PDU and its DCIs, at least one DCI.
     */
    [[nodiscard]] static constexpr std::size_t bytes_for(const std::uint16_t num_dl_dci) noexcept
    {
        return sizeof(scf_fapi_pdcch_pdu_t) + std::max<std::size_t>(num_dl_dci, 1U) * DCI_BYTES;
    }

    /// A PDU that declares no DCI, with room for one DCI whose RNTI is 0.
    PdcchWithDci() : PdcchWithDci(0U, 0U) {}

    /**
     * A PDU that declares @p num_dl_dci DCIs, each backed by complete bytes.
     *
     * @param[in] num_dl_dci  DCIs the PDU declares; the buffer holds at least one DCI.
     * @param[in] first_rnti  RNTI of the first DCI; DCI j carries first_rnti + j.
     */
    PdcchWithDci(const std::uint16_t num_dl_dci, const std::uint16_t first_rnti) : bytes_(bytes_for(num_dl_dci))
    {
        auto* const pdu = aerial::casts::assume_cast<scf_fapi_pdcch_pdu_t>(bytes_.data());
        pdu->num_dl_dci = num_dl_dci;
        for (std::size_t j = 0U; j < std::max<std::size_t>(num_dl_dci, 1U); ++j)
        {
            auto* const dci = aerial::casts::assume_cast<scf_fapi_dl_dci_t>(
                bytes_.data() + sizeof(scf_fapi_pdcch_pdu_t) + j * DCI_BYTES);
            dci->rnti = static_cast<std::uint16_t>(first_rnti + j);
        }
    }

    [[nodiscard]] const scf_fapi_pdcch_pdu_t& pdu() const
    {
        return *aerial::casts::assume_cast<scf_fapi_pdcch_pdu_t>(static_cast<const void*>(bytes_.data()));
    }

    /**
     * Readable size of the PDU.
     *
     * @return Bytes of the PDU and its DCIs.
     */
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_.size(); }

private:
    std::vector<std::uint8_t> bytes_;
};

/// PDUs of one channel in one message, admitted one by one. Consecutive runs
/// with the same channel, message and cell share one admission.
struct PduRun final
{
    L1Channel     channel{};
    std::uint16_t msg_idx{};
    std::int32_t  cell{};
    std::uint32_t pdus{};
    std::uint32_t admitted{};     //!< Expected admissions in this run.
    std::uint16_t first_rnti{};   //!< PDU k carries RNTI first_rnti + k (PDSCH; the first DCI of PDCCH).
    std::uint16_t dcis{1U};       //!< PDCCH: DCIs per PDU.
    std::uint8_t  pucch_format{}; //!< PUCCH: format of every PDU.
    /// PDCCH: DCIs the readable bytes of every PDU cover; every declared DCI when ALL_DCIS.
    std::uint16_t readable_dcis{ALL_DCIS};

    static constexpr std::uint16_t ALL_DCIS = std::numeric_limits<std::uint16_t>::max();
};

/// One PDU of @p T for PDU @p k of @p run.
template<CountedL1Limit T>
class TestPdu final
{
public:
    TestPdu([[maybe_unused]] const PduRun& run, [[maybe_unused]] const std::uint32_t k)
    {
        if constexpr (IS_PDCCH)
        {
            storage_ = PdcchWithDci{run.dcis, static_cast<std::uint16_t>(run.first_rnti + k)};
            if (run.readable_dcis != PduRun::ALL_DCIS)
            {
                readable_bytes_ = PdcchWithDci::bytes_for(run.readable_dcis);
            }
            else
            {
                readable_bytes_ = storage_.bytes();
            }
        }
        else if constexpr (std::same_as<T, PdschL1Limit>)
        {
            storage_.rnti      = static_cast<std::uint16_t>(run.first_rnti + k);
            storage_.pdu_index = static_cast<std::uint16_t>(k);
        }
        else if constexpr (std::same_as<T, PucchL1Limit>)
        {
            storage_.format_type = run.pucch_format;
        }
    }

    [[nodiscard]] const typename T::Pdu& get() const
    {
        if constexpr (IS_PDCCH)
        {
            return storage_.pdu();
        }
        else
        {
            return storage_;
        }
    }

    /**
     * Readable size of the PDU.
     *
     * @return Readable bytes of the PDU.
     */
    [[nodiscard]] std::size_t bytes() const noexcept
    {
        if constexpr (IS_PDCCH)
        {
            return readable_bytes_;
        }
        else
        {
            return sizeof(typename T::Pdu);
        }
    }

private:
    static constexpr bool IS_PDCCH = std::same_as<typename T::Pdu, scf_fapi_pdcch_pdu_t>;

    std::conditional_t<IS_PDCCH, PdcchWithDci, typename T::Pdu> storage_{};
    std::size_t                                                 readable_bytes_{}; //!< PDCCH: see PduRun::readable_dcis.
};

/**
 * Calls admit() @p n times with @p pdu, whose readable size is @p pdu_bytes. A PDCCH PDU that
 * declares DCIs needs its DCIs' bytes counted in @p pdu_bytes; the default suits a PDU without any.
 *
 * @param[in,out] admission  The admission to draw on.
 * @param[in]     pdu        The PDU to admit.
 * @param[in]     n          Times to admit it.
 * @param[in]     pdu_bytes  Readable bytes of @p pdu.
 *
 * @return PDUs admitted. Fails the test if an admission follows a rejection.
 */
template<CountedL1Limit T, Enforcement E>
std::uint32_t admit_n(L1Admission<T, E>& admission, const typename T::Pdu& pdu, const std::uint32_t n,
                      const std::size_t pdu_bytes = sizeof(typename T::Pdu))
{
    std::uint32_t admitted = 0U;
    bool          rejected = false;
    for (std::uint32_t k = 0U; k < n; ++k)
    {
        if (admission.admit(pdu, pdu_bytes) == Admission::Admitted)
        {
            EXPECT_FALSE(rejected) << "PDU " << k << " admitted after a rejection";
            ++admitted;
        }
        else
        {
            rejected = true;
        }
    }
    return admitted;
}

// ===========================================================================
// AdmitCounted
// ===========================================================================

struct AdmitCountedCase final
{
    const char*   name{};
    std::uint16_t admitted{};
    std::uint32_t limit{};
    Admission     verdict{};
    std::uint16_t admitted_after{};
};

class AdmitCountedTest : public testing::TestWithParam<AdmitCountedCase> {};

TEST_P(AdmitCountedTest, AdmitsBelowLimitAndCountsOnlyAdmissions)
{
    const auto&   c        = GetParam();
    std::uint16_t admitted = c.admitted;
    EXPECT_EQ(admit_counted(admitted, c.limit), c.verdict);
    EXPECT_EQ(admitted, c.admitted_after);
}

INSTANTIATE_TEST_SUITE_P(
    Rule, AdmitCountedTest,
    testing::Values(AdmitCountedCase{"ZeroLimit", 0U, 0U, Admission::Rejected, 0U},
                    AdmitCountedCase{"BelowLimit", 2U, 3U, Admission::Admitted, 3U},
                    AdmitCountedCase{"AtLimit", 3U, 3U, Admission::Rejected, 3U},
                    AdmitCountedCase{"LimitAboveCounterRange", 65534U, 70000U, Admission::Admitted, 65535U},
                    AdmitCountedCase{"CounterAtItsMaximum", 65535U, 70000U, Admission::Rejected, 65535U}),
    case_name<AdmitCountedCase>);

// ===========================================================================
// L1MessageQuota
// ===========================================================================

struct MessageQuotaCase final
{
    const char*                  name{};
    std::optional<std::uint16_t> quota;  //!< std::nullopt: default-constructed.
    std::uint32_t                pdus{};
    std::uint32_t                admitted{};
};

class L1MessageQuotaTest : public testing::TestWithParam<MessageQuotaCase> {};

TEST_P(L1MessageQuotaTest, AdmitsTheFirstQuotaPdus)
{
    const auto&    c     = GetParam();
    L1MessageQuota quota = c.quota.has_value() ? L1MessageQuota{*c.quota} : L1MessageQuota{};
    for (std::uint32_t k = 0U; k < c.pdus; ++k)
    {
        EXPECT_EQ(quota.has_room(), k < c.admitted) << "PDU " << k;
        EXPECT_EQ(quota.admit(), (k < c.admitted) ? Admission::Admitted : Admission::Rejected) << "PDU " << k;
    }
}

INSTANTIATE_TEST_SUITE_P(
    Quotas, L1MessageQuotaTest,
    testing::Values(MessageQuotaCase{"DefaultConstructed", std::nullopt, 2U, 0U},
                    MessageQuotaCase{"ZeroQuota", std::uint16_t{0}, 3U, 0U},
                    MessageQuotaCase{"UnderQuota", std::uint16_t{5}, 3U, 3U},
                    MessageQuotaCase{"AtQuota", std::uint16_t{3}, 3U, 3U},
                    MessageQuotaCase{"OverQuota", std::uint16_t{2}, 5U, 2U}),
    case_name<MessageQuotaCase>);

// ===========================================================================
// L1AdmissionPlan grants
// ===========================================================================

struct GrantCase final
{
    const char*                 name{};
    std::vector<PlannedMessage> messages;
    std::vector<std::uint16_t>  quotas; //!< Expected quota of each message, in order.
};

/// Every cell asks for one more PDU than its cell capacity until the group runs out.
template<CountedL1Limit T>
GrantCase group_exhaustion_case(const char* const name)
{
    // At most the cells a slot holds; with a small cell capacity they may not run the group out.
    constexpr std::uint32_t CELLS = std::min<std::uint32_t>(T::GROUP_CAPACITY / T::CAPACITY + 1U, MAX_CELLS_PER_SLOT);

    GrantCase     c{.name = name};
    std::uint32_t granted = 0U;
    for (std::uint32_t cell = 0U; cell < CELLS; ++cell)
    {
        c.messages.push_back({T::CHANNEL, static_cast<std::uint16_t>(cell), static_cast<std::int32_t>(cell),
                              static_cast<std::uint16_t>(T::CAPACITY + 1U)});
        const std::uint32_t quota = std::min(T::CAPACITY, T::GROUP_CAPACITY - granted);
        c.quotas.push_back(static_cast<std::uint16_t>(quota));
        granted += quota;
    }
    return c;
}

std::vector<GrantCase> grant_cases()
{
    std::vector<GrantCase> cases{
        {"SsbWithinCapacity", {{L1Channel::Ssb, 0U, 0, 2U}}, {2U}},
        {"SsbClampedToCapacity", {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY + 2U}}, {SSB_CAPACITY}},
        {"SsbDuplicateSharesTheCell",
         {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY}, {L1Channel::Ssb, 1U, 0, SSB_CAPACITY}},
         {SSB_CAPACITY, 0U}},
        {"SsbCellsAreIndependent",
         {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY}, {L1Channel::Ssb, 1U, 1, SSB_CAPACITY}},
         {SSB_CAPACITY, SSB_CAPACITY}},
        {"SsbLaterMessageGetsTheRemainder",
         {{L1Channel::Ssb, 0U, 0, 1U}, {L1Channel::Ssb, 1U, 1, SSB_CAPACITY}, {L1Channel::Ssb, 2U, 0, SSB_CAPACITY}},
         {1U, SSB_CAPACITY, SSB_CAPACITY - 1U}},
        {"PdschGroupIsShared",
         {{L1Channel::Pdsch, 0U, 0, PDSCH_SHARED_FIRST}, {L1Channel::Pdsch, 1U, 1, 20U}, {L1Channel::Pdsch, 2U, 2, 5U}},
         {PDSCH_SHARED_FIRST, PDSCH_SHARED_LEFT, 0U}},
        {"CsirsClampedToCellCapacity", {{L1Channel::Csirs, 0U, 0, CSIRS_CELL_CAPACITY + 5U}}, {CSIRS_CELL_CAPACITY}},
        {"PuschGroupIsShared",
         {{L1Channel::Pusch, 0U, 0, PUSCH_CAPACITY - 1U}, {L1Channel::Pusch, 1U, 1, 5U}},
         {PUSCH_CAPACITY - 1U, 1U}},
        {"SrsClampedToCellCapacity",
         {{L1Channel::Srs, 0U, 0, SRS_CELL_CAPACITY + 1U}, {L1Channel::Srs, 1U, 1, 3U}},
         {SRS_CELL_CAPACITY, 3U}},
        {"PdcchUlDciDrawsOnTheDlTtiBudget",
         {{L1Channel::Pdcch, 0U, 0, PDCCH_DL_USED}, {L1Channel::PdcchUlDci, 0U, 0, 5U}},
         {PDCCH_DL_USED, PDCCH_UL_HEADROOM}},
        {"PdcchUlDciOtherCellIsIndependent",
         {{L1Channel::Pdcch, 0U, 0, PDCCH_CAPACITY}, {L1Channel::PdcchUlDci, 0U, 1, 5U}},
         {PDCCH_CAPACITY, 5U}},
        {"PrachConfiguredCapacity", {{L1Channel::Prach, 0U, 0, 4U, 2U}}, {2U}},
        {"PrachCapacityCeiling", {{L1Channel::Prach, 0U, 0, 6U, 9U}}, {PRACH_CAPACITY}},
        {"PucchIsNeverPlanned", {{L1Channel::Pucch, 0U, 0, 5U}}, {0U}},
        {"UnknownCellGetsNoQuota",
         {{L1Channel::Ssb, 0U, -1, 2U}, {L1Channel::Ssb, 1U, MAX_CELLS_PER_SLOT, 2U}},
         {0U, 0U}},
        {"MessageIndexOutOfRange", {{L1Channel::Ssb, L1_MAX_STORED_MSGS, 0, 2U}}, {0U}},
    };
    cases.push_back(group_exhaustion_case<CsirsL1Limit>("CsirsGroupRunsOut"));
    cases.push_back(group_exhaustion_case<SrsL1Limit>("SrsGroupRunsOut"));
    return cases;
}

class L1PlanGrantTest : public testing::TestWithParam<GrantCase> {};

TEST_P(L1PlanGrantTest, GrantsWithinWhatTheCellAndGroupHaveLeft)
{
    const auto& c    = GetParam();
    auto        plan = std::make_unique<L1AdmissionPlan>();
    for (const auto& message : c.messages)
    {
        add_planned(*plan, message);
    }
    ASSERT_EQ(c.messages.size(), c.quotas.size());
    for (std::size_t i = 0U; i < c.messages.size(); ++i)
    {
        const PlannedMessage& message = c.messages[i];
        with_traits(message.channel, [&]<typename T>() {
            EXPECT_EQ(plan->quota<T>(message.msg_idx), c.quotas[i]) << "message " << i;
        });
    }
}

INSTANTIATE_TEST_SUITE_P(Grants, L1PlanGrantTest, testing::ValuesIn(grant_cases()), case_name<GrantCase>);

// ===========================================================================
// L1AdmissionPlan capacity
// ===========================================================================

struct CapacityCase final
{
    const char*                 name{};
    std::vector<PlannedMessage> plan;
    L1Channel                   channel{};
    std::int32_t                cell{};
    std::uint32_t               capacity{};
};

class L1PlanCapacityTest : public testing::TestWithParam<CapacityCase> {};

TEST_P(L1PlanCapacityTest, PerScopeAndConfigured)
{
    const auto& c    = GetParam();
    auto        plan = std::make_unique<L1AdmissionPlan>();
    for (const auto& message : c.plan)
    {
        add_planned(*plan, message);
    }
    with_traits(c.channel, [&]<typename T>() { EXPECT_EQ(plan->capacity<T>(nv::PhyCellId{c.cell}), c.capacity); });
}

INSTANTIATE_TEST_SUITE_P(
    Capacities, L1PlanCapacityTest,
    testing::Values(CapacityCase{"SsbPerCell", {}, L1Channel::Ssb, 0, SsbL1Limit::CAPACITY},
                    CapacityCase{"PdschPerGroup", {}, L1Channel::Pdsch, 0, PdschL1Limit::CAPACITY},
                    CapacityCase{"CsirsPerCell", {}, L1Channel::Csirs, 0, CsirsL1Limit::CAPACITY},
                    CapacityCase{"SrsPerCell", {}, L1Channel::Srs, 0, SrsL1Limit::CAPACITY},
                    CapacityCase{"PrachConfigured", {{L1Channel::Prach, 0U, 0, 0U, 3U}}, L1Channel::Prach, 0, 3U},
                    CapacityCase{"PrachCeiling", {{L1Channel::Prach, 0U, 0, 0U, 9U}}, L1Channel::Prach, 0,
                                 PrachL1Limit::CAPACITY},
                    CapacityCase{"PrachNotConfigured", {{L1Channel::Prach, 0U, 0, 0U, 3U}}, L1Channel::Prach, 1, 0U},
                    CapacityCase{"PrachFirstMessageOfTheCellWins",
                                 {{L1Channel::Prach, 0U, 0, 0U, 3U}, {L1Channel::Prach, 1U, 0, 0U, 2U}},
                                 L1Channel::Prach, 0, 3U},
                    CapacityCase{"UnknownCell", {}, L1Channel::Ssb, -1, 0U}),
    case_name<CapacityCase>);

// ===========================================================================
// PDSCH quotas
// ===========================================================================

struct PdschQuotaCase final
{
    const char*                 name{};
    bool                        enabled{true};
    std::vector<PlannedMessage> plan;
    std::vector<std::uint16_t>  quotas;
};

class L1PdschQuotaTest : public testing::TestWithParam<PdschQuotaCase> {};

TEST_P(L1PdschQuotaTest, OneQuotaPerDlTtiMessage)
{
    const auto& c    = GetParam();
    auto        slot = std::make_unique<SlotL1Admission>();
    slot->begin_slot(c.enabled);
    for (const auto& message : c.plan)
    {
        add_planned(*slot, message);
    }
    const auto quotas = slot->pdsch_quotas();
    ASSERT_EQ(quotas.size(), c.quotas.size());
    for (std::size_t k = 0U; k < quotas.size(); ++k)
    {
        EXPECT_EQ(quotas[k], c.quotas[k]) << "message " << k;
    }
}

INSTANTIATE_TEST_SUITE_P(
    PdschQuotas, L1PdschQuotaTest,
    testing::Values(
        PdschQuotaCase{.name   = "MessagesNotAddedHaveNone",
                       .plan   = {{L1Channel::Pdsch, 0U, 0, 2U}, {L1Channel::Pdsch, 2U, 2, 5U}},
                       .quotas = {2U, 0U, 5U}},
        PdschQuotaCase{.name   = "MessageWithoutPdschHasNone",
                       .plan   = {{L1Channel::Ssb, 0U, 0, 1U}, {L1Channel::Pdsch, 1U, 0, 3U}},
                       .quotas = {0U, 3U}},
        PdschQuotaCase{.name   = "GroupCapacityApplies",
                       .plan   = {{L1Channel::Pdsch, 0U, 0, PDSCH_CAPACITY - 1U}, {L1Channel::Pdsch, 1U, 1, 5U}},
                       .quotas = {PDSCH_CAPACITY - 1U, 1U}},
        PdschQuotaCase{.name = "DisabledSlotHasNone", .enabled = false, .plan = {{L1Channel::Pdsch, 0U, 0, 2U}}}),
    case_name<PdschQuotaCase>);

// ===========================================================================
// Per-channel admission under each strategy (typed: one row per channel)
// ===========================================================================

/// Cells, PDUs per cell, and per-cell capacity that make the scope's limit bind.
struct Shape final
{
    std::size_t   cells{};
    std::uint32_t pdus{};
    std::uint32_t cell_capacity{};
};

template<CountedL1Limit T>
constexpr std::uint32_t group_capacity_of() noexcept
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

template<CountedL1Limit T>
constexpr Shape shape_for() noexcept
{
    constexpr std::uint32_t CELL_CAPACITY =
        std::same_as<T, PrachL1Limit> ? std::min<std::uint32_t>(PRACH_CONFIGURED, T::CAPACITY) : T::CAPACITY;
    if constexpr (T::SCOPE == LimitScope::Cell)
    {
        return {2U, CELL_CAPACITY + 2U, CELL_CAPACITY};
    }
    else if constexpr (T::SCOPE == LimitScope::CellGroup)
    {
        return {3U, T::CAPACITY / 2U + 1U, CELL_CAPACITY};
    }
    else
    {
        // At most the cells a slot holds; with a small cell capacity they may not run the group out.
        return {std::min<std::size_t>(group_capacity_of<T>() / T::CAPACITY + 1U, MAX_CELLS_PER_SLOT),
                T::CAPACITY + 1U, CELL_CAPACITY};
    }
}

/// Admissions per cell when cells 0, 1, ... each send shape.pdus PDUs, in cell order.
template<CountedL1Limit T>
std::vector<std::uint32_t> expected_admitted(const Shape& shape)
{
    std::vector<std::uint32_t> admitted(shape.cells);
    std::uint32_t              group_left = group_capacity_of<T>();
    for (std::size_t cell = 0U; cell < shape.cells; ++cell)
    {
        std::uint32_t allowed = shape.pdus;
        if constexpr (T::SCOPE != LimitScope::CellGroup)
        {
            allowed = std::min(allowed, shape.cell_capacity);
        }
        if constexpr (T::SCOPE != LimitScope::Cell)
        {
            allowed = std::min(allowed, group_left);
            group_left -= allowed;
        }
        admitted[cell] = allowed;
    }
    return admitted;
}

template<CountedL1Limit T, Enforcement E>
void expect_capacity_enforced()
{
    constexpr Shape SHAPE = shape_for<T>();
    static_assert(std::cmp_less_equal(SHAPE.cells, MAX_CELLS_PER_SLOT));

    auto slot = std::make_unique<SlotL1Admission>();
    slot->begin_slot(true);
    for (std::size_t cell = 0U; cell < SHAPE.cells; ++cell)
    {
        add_planned(*slot, {T::CHANNEL, static_cast<std::uint16_t>(cell), static_cast<std::int32_t>(cell),
                            static_cast<std::uint16_t>(SHAPE.pdus)});
    }

    const auto            expected = expected_admitted<T>(SHAPE);
    const typename T::Pdu pdu{};
    for (std::size_t cell = 0U; cell < SHAPE.cells; ++cell)
    {
        auto admission =
            slot->admission<T, E>(nv::PhyCellId{static_cast<std::int32_t>(cell)}, static_cast<std::uint16_t>(cell));
        ASSERT_TRUE(admission.enabled());
        if constexpr (!scf_5g_fapi::detail::HasPerPduBound<T>)
        {
            EXPECT_EQ(admission.has_room(), expected[cell] > 0U) << "cell " << cell;
        }
        EXPECT_EQ(admit_n(admission, pdu, SHAPE.pdus), expected[cell]) << "cell " << cell;
        if constexpr (!scf_5g_fapi::detail::HasPerPduBound<T>)
        {
            if (expected[cell] < SHAPE.pdus)
            {
                EXPECT_FALSE(admission.has_room()) << "cell " << cell;
            }
        }
    }

    std::vector<ExpectedReport> reports;
    for (std::size_t cell = 0U; cell < SHAPE.cells; ++cell)
    {
        const std::uint32_t dropped = SHAPE.pdus - expected[cell];
        if (dropped == 0U)
        {
            continue;
        }
        ExpectedReport report{.cell       = static_cast<std::int32_t>(cell),
                              .request    = T::REQUEST,
                              .error_code = static_cast<std::uint8_t>(T::ERROR_CODE),
                              .dropped    = static_cast<std::uint16_t>(dropped)};
        if constexpr (T::MAX_RECORDS > 0U)
        {
            report.identities = dropped;
            report.pdu_types.assign(dropped, detail::identity_of<T>(pdu, sizeof(pdu)).pdu_type);
            report.pdu_error_codes.assign(dropped, static_cast<std::uint8_t>(T::ERROR_CODE));
        }
        reports.push_back(std::move(report));
    }
    expect_reports(collect_reports(*slot), reports);
}

template<typename T>
class L1HeaderQuotaTest : public testing::Test {};

template<typename T>
class L1RunningCountTest : public testing::Test {};

using HeaderQuotaChannels = testing::Types<SsbL1Limit, PdcchL1Limit, PdcchUlDciL1Limit, PdschL1Limit, CsirsL1Limit,
                                           PuschL1Limit, SrsL1Limit, PrachL1Limit>;
using RunningCountChannels =
    testing::Types<SsbL1Limit, PdcchL1Limit, PdcchUlDciL1Limit, CsirsL1Limit, PuschL1Limit, SrsL1Limit, PrachL1Limit>;

TYPED_TEST_SUITE(L1HeaderQuotaTest, HeaderQuotaChannels);
TYPED_TEST_SUITE(L1RunningCountTest, RunningCountChannels);

TYPED_TEST(L1HeaderQuotaTest, AdmitsUpToCapacityAndReportsTheRest)
{
    if constexpr (TypeParam::ENFORCEMENT != Enforcement::HeaderQuota)
    {
        GTEST_SKIP() << "the plan grants this channel no quota on this FAPI version";
    }
    else
    {
        expect_capacity_enforced<TypeParam, Enforcement::HeaderQuota>();
    }
}

TYPED_TEST(L1RunningCountTest, AdmitsUpToCapacityAndReportsTheRest)
{
    expect_capacity_enforced<TypeParam, Enforcement::RunningCount>();
}

// An admission may keep its channel's strategy or fall back to a running
// count. A header quota for a running-count channel does not compile, since
// the plan grants it no quota.

/// PDCCH under a running count on every FAPI version.
struct RunningCountPdcch final : PdcchL1Limit
{
    static constexpr Enforcement ENFORCEMENT = Enforcement::RunningCount;
};

template<typename T, Enforcement E>
concept AdmissionCompiles = requires(SlotL1Admission& slot) { slot.admission<T, E>(nv::PhyCellId{0}, std::uint16_t{0}); };

static_assert(AdmissionCompiles<RunningCountPdcch, Enforcement::RunningCount>);
static_assert(!AdmissionCompiles<RunningCountPdcch, Enforcement::HeaderQuota>);
static_assert(AdmissionCompiles<PdschL1Limit, Enforcement::HeaderQuota>);
static_assert(AdmissionCompiles<PdschL1Limit, Enforcement::RunningCount>);

/// A report-budget trait without the identities admit() lists for a PDU past the budget.
struct BudgetWithoutIdentities final
{
    using Pdu                                   = scf_fapi_pdcch_pdu_t;
    static constexpr std::uint32_t REPORT_BUDGET = 1U;

    /**
     * Amount of a PDU counted against the budget.
     *
     * @param[in] pdu  The PDU; not read.
     *
     * @return Always 1U.
     */
    [[nodiscard]] static constexpr std::uint32_t report_amount(const Pdu& pdu) noexcept
    {
        static_cast<void>(pdu);
        return 1U;
    }
};

// A report budget needs for_each_flagged_identity, so a trait without it fails the concept
// rather than admit(). That PDCCH meets the concept is pinned in the header.
static_assert(!scf_5g_fapi::detail::ReportBudgetL1Limit<BudgetWithoutIdentities>);

// Admissions of one channel under both strategies share the slot's running
// count, whichever strategy admits first.
TEST(L1MixedEnforcementTest, BothStrategiesSpendOneRunningCount)
{
    for (const bool quota_first : {true, false})
    {
        SCOPED_TRACE(quota_first ? "quota first" : "running count first");
        auto slot = std::make_unique<SlotL1Admission>();
        slot->begin_slot(true);
        nv::NvDlTtiPduCounts counts{};
        counts.by_type[dl_count_index<PdschL1Limit>()] = PDSCH_CAPACITY;
        slot->add_dl_tti(/*msg_idx=*/0U, nv::PhyCellId{0}, counts);

        const PdschL1Limit::Pdu pdu{};
        auto by_quota = slot->admission<PdschL1Limit>(nv::PhyCellId{0}, 0U);
        auto by_count = slot->admission<PdschL1Limit, Enforcement::RunningCount>(nv::PhyCellId{1}, 1U);
        if (quota_first)
        {
            EXPECT_EQ(admit_n(by_quota, pdu, PDSCH_CAPACITY), PDSCH_CAPACITY);
            EXPECT_EQ(admit_n(by_count, pdu, 1U), 0U);
        }
        else
        {
            EXPECT_EQ(admit_n(by_count, pdu, PDSCH_CAPACITY), PDSCH_CAPACITY);
            EXPECT_EQ(admit_n(by_quota, pdu, 1U), 0U);
        }
        const std::int32_t dropped_cell = quota_first ? 1 : 0;
        expect_reports(collect_reports(*slot),
                       {{dropped_cell, FapiRequest::DlTti, PDSCH_CODE, 1U, 1U, {PDSCH_TYPE}}});
    }
}

// A rejected PDCCH reports its first DCI's RNTI only when the PDU's readable
// bytes cover it.
struct PdcchIdentityCase final
{
    const char*   name{};
    std::uint16_t num_dl_dci{};
    std::size_t   pdu_bytes{};
    std::uint16_t rnti{}; //!< RNTI expected in the identity.
};

class PdcchIdentityTest : public testing::TestWithParam<PdcchIdentityCase> {};

TEST_P(PdcchIdentityTest, ReadsTheFirstRntiOnlyWithinThePdu)
{
    const auto&        c = GetParam();
    const PdcchWithDci pdu{c.num_dl_dci, 0x1234U};
    const RejectedPdu  identity = detail::identity_of<PdcchL1Limit>(pdu.pdu(), c.pdu_bytes);
    EXPECT_EQ(identity.pdu_type, PDCCH_TYPE);
    EXPECT_EQ(identity.rnti, c.rnti);
}

INSTANTIATE_TEST_SUITE_P(
    Identity, PdcchIdentityTest,
    testing::Values(PdcchIdentityCase{"FirstDciCovered", 1U, PdcchWithDci::bytes_for(1U), 0x1234U},
                    PdcchIdentityCase{"FirstRntiExactlyCovered", 1U, PdcchL1Limit::FIRST_RNTI_END, 0x1234U},
                    PdcchIdentityCase{"FirstRntiCutShort", 1U, PdcchL1Limit::FIRST_RNTI_END - 1U, 0U},
                    PdcchIdentityCase{"FixedBodyOnly", 1U, sizeof(scf_fapi_pdcch_pdu_t), 0U},
                    PdcchIdentityCase{"NoDci", 0U, PdcchWithDci::bytes_for(0U), 0U}),
    case_name<PdcchIdentityCase>);

// ===========================================================================
// Scenarios: slots end to end
// ===========================================================================

struct ScenarioCase final
{
    const char*                      name{};
    Enforcement                      enforcement{Enforcement::HeaderQuota};
    bool                             enabled{true}; //!< A disabled slot's runs only check the admission is disabled.
    std::vector<PlannedMessage>      plan;
    std::vector<PduRun>              runs;
    std::vector<ExpectedReport>      reports;
    slot_command_api::pucch_capacity pucch_capacity{};
    std::vector<PlannedMessage>      previous_plan; //!< Planned in an earlier slot on the same state.
    std::vector<PduRun>              previous_runs; //!< Admitted in that earlier slot.
};

[[nodiscard]] bool same_admission(const PduRun& a, const PduRun& b) noexcept
{
    return a.channel == b.channel && a.msg_idx == b.msg_idx && a.cell == b.cell;
}

template<CountedL1Limit T, Enforcement E>
void admit_runs(SlotL1Admission& slot, const slot_command_api::pucch_capacity& pucch_capacity,
                const std::span<const PduRun> runs)
{
    const PduRun&       first = runs.front();
    const nv::PhyCellId cell{first.cell};
    auto                admission = [&] {
        if constexpr (std::same_as<T, PucchL1Limit>)
        {
            return slot.pucch_admission(cell, pucch_capacity);
        }
        else
        {
            return slot.admission<T, E>(cell, first.msg_idx);
        }
    }();
    if (!slot.enabled())
    {
        EXPECT_FALSE(admission.enabled()) << wise_enum::to_string(first.channel) << " cell " << first.cell;
        return;
    }
    ASSERT_TRUE(admission.enabled());
    for (const PduRun& run : runs)
    {
        std::uint32_t admitted = 0U;
        for (std::uint32_t k = 0U; k < run.pdus; ++k)
        {
            const TestPdu<T> pdu{run, k};
            if (admission.admit(pdu.get(), pdu.bytes()) == Admission::Admitted)
            {
                ++admitted;
            }
        }
        EXPECT_EQ(admitted, run.admitted) << wise_enum::to_string(run.channel) << " message " << run.msg_idx
                                          << " cell " << run.cell;
    }
}

template<Enforcement E>
void admit_all(SlotL1Admission& slot, const slot_command_api::pucch_capacity& pucch_capacity,
               const std::vector<PduRun>& runs)
{
    std::size_t begin = 0U;
    while (begin < runs.size())
    {
        std::size_t end = begin + 1U;
        while (end < runs.size() && same_admission(runs[end], runs[begin]))
        {
            ++end;
        }
        const std::span<const PduRun> group{runs.data() + begin, end - begin};
        with_traits(runs[begin].channel, [&]<typename T>() { admit_runs<T, E>(slot, pucch_capacity, group); });
        begin = end;
    }
}

void run_slot(SlotL1Admission& slot, const ScenarioCase& c, const bool enable,
              const std::vector<PlannedMessage>& plan, const std::vector<PduRun>& runs)
{
    slot.begin_slot(enable);
    for (const auto& message : plan)
    {
        add_planned(slot, message);
    }
    if (c.enforcement == Enforcement::HeaderQuota)
    {
        admit_all<Enforcement::HeaderQuota>(slot, c.pucch_capacity, runs);
    }
    else
    {
        admit_all<Enforcement::RunningCount>(slot, c.pucch_capacity, runs);
    }
}

/// Reports of one cell-0 PDCCH PDU, whose first DCI carries @p first_rnti, with one DCI past the
/// per-CORESET bound: none while its declared DCIs stay within the cell's report budget, else
/// its drops and the RNTI of the DCI past the bound, which the PDU's bytes cover.
std::vector<ExpectedReport> over_bound_reports(const std::uint16_t first_rnti)
{
    constexpr std::uint32_t DECLARED = CUPHY_PDCCH_MAX_DCIS_PER_CORESET + 1U;
    if (DECLARED > PdcchL1Limit::REPORT_BUDGET)
    {
        return {{0, FapiRequest::DlTti, PDCCH_CODE, static_cast<std::uint16_t>(DECLARED), 1U, {PDCCH_TYPE},
                 {static_cast<std::uint16_t>(first_rnti + CUPHY_PDCCH_MAX_DCIS_PER_CORESET)}}};
    }
    return {};
}

std::vector<ScenarioCase> scenario_cases()
{
    constexpr std::uint16_t DCIS_OVER_BOUND = CUPHY_PDCCH_MAX_DCIS_PER_CORESET + 1;
    constexpr std::uint16_t F0_CAPACITY     = CUPHY_PUCCH_F0_MAX_UCI_PER_GRP; // nMaxF0UciGrps = 1
    constexpr auto          MANY_SSB        = static_cast<std::uint16_t>(SSB_CAPACITY + L1_MAX_DROP_RECORDS + 10U);
    constexpr std::int32_t  CELL_PAST_TABLE = MAX_CELLS_PER_SLOT;

    std::vector<ScenarioCase> cases{
        // Wrong header counts: each message is held to its own quota; the report
        // counts the PDUs actually dropped.
        {.name    = "OverStatedHeaderCounts",
         .plan    = {{L1Channel::Ssb, 0U, 0, 5U}, {L1Channel::Ssb, 1U, 0, 1U}},
         .runs    = {{L1Channel::Ssb, 0U, 0, 1U, 1U}, {L1Channel::Ssb, 1U, 0, 3U, 0U}},
         .reports = {{0, FapiRequest::DlTti, SSB_CODE, 3U, 3U, {SSB_TYPE, SSB_TYPE, SSB_TYPE}}}},
        {.name    = "UnderStatedHeaderCounts",
         .plan    = {{L1Channel::Ssb, 0U, 0, 1U}, {L1Channel::Ssb, 1U, 0, 1U}},
         .runs    = {{L1Channel::Ssb, 0U, 0, 4U, 1U}, {L1Channel::Ssb, 1U, 0, 4U, 1U}},
         .reports = {{0, FapiRequest::DlTti, SSB_CODE, 6U, 6U}}},
        {.name    = "ZeroHeaderCountWithPdus",
         .plan    = {{L1Channel::Ssb, 0U, 0, 0U}},
         .runs    = {{L1Channel::Ssb, 0U, 0, 2U, 0U}},
         .reports = {{0, FapiRequest::DlTti, SSB_CODE, 2U, 2U}}},

        // PDCCH: a PDU over the DCI bound is admitted, as the legacy path keeps its CORESET and
        // truncates its DCIs. It is reported only when its cell's declared DCIs go past the budget.
        {.name    = "PdcchDciOverBoundIsTruncatedNotDropped",
         .plan    = {{L1Channel::Pdcch, 0U, 0, 1U}},
         .runs    = {{.channel = L1Channel::Pdcch, .pdus = 1U, .admitted = 1U, .first_rnti = 0x1234U, .dcis = DCIS_OVER_BOUND}},
         .reports = over_bound_reports(0x1234U)},
        {.name        = "PdcchDciOverBoundIsTruncatedUnderRunningCount",
         .enforcement = Enforcement::RunningCount,
         .runs        = {{.channel = L1Channel::Pdcch, .pdus = 1U, .admitted = 1U, .first_rnti = 0x1234U, .dcis = DCIS_OVER_BOUND}},
         .reports     = over_bound_reports(0x1234U)},
        {.name    = "PdcchWithoutDcisReportsRntiZero",
         .plan    = {{L1Channel::Pdcch, 0U, 0, 0U}},
         .runs    = {{.channel = L1Channel::Pdcch, .pdus = 1U, .admitted = 0U, .first_rnti = 0x55U, .dcis = 0U}},
         .reports = {{0, FapiRequest::DlTti, PDCCH_CODE, 1U, 1U, {PDCCH_TYPE}, {0U}}}},

        // PDCCH in UL_DCI draws on the cell's CORESET budget after DL_TTI.
        {.name    = "UlDciDrawsOnTheDlTtiCoresetBudget",
         .plan    = {{L1Channel::Pdcch, 0U, 0, PDCCH_DL_USED}, {L1Channel::PdcchUlDci, 0U, 0, 5U}},
         .runs    = {{L1Channel::Pdcch, 0U, 0, PDCCH_DL_USED, PDCCH_DL_USED},
                     {L1Channel::PdcchUlDci, 0U, 0, 5U, PDCCH_UL_HEADROOM}},
        .reports = {{0, FapiRequest::UlDci, PDCCH_CODE, PDCCH_UL_REJECTED_DROPS, PDCCH_UL_REJECTED,
                     std::vector<std::uint16_t>(PDCCH_UL_REJECTED, PDCCH_TYPE)}}},
        {.name        = "UlDciDrawsOnTheDlTtiCoresetCount",
         .enforcement = Enforcement::RunningCount,
         .runs        = {{L1Channel::Pdcch, 0U, 0, PDCCH_DL_USED, PDCCH_DL_USED},
                         {L1Channel::PdcchUlDci, 0U, 0, 5U, PDCCH_UL_HEADROOM}},
         .reports     = {{0, FapiRequest::UlDci, PDCCH_CODE, PDCCH_UL_REJECTED_DROPS, PDCCH_UL_REJECTED}}},

        // PUCCH: each format has its own configured capacity across the cell group.
        {.name           = "PucchEachFormatHasItsOwnCapacity",
         .runs           = {{.channel = L1Channel::Pucch, .pdus = F0_CAPACITY + 1U, .admitted = F0_CAPACITY,
                             .pucch_format = UL_TTI_PUCCH_FORMAT_0},
                            {.channel = L1Channel::Pucch, .pdus = 1U, .admitted = 0U, .pucch_format = UL_TTI_PUCCH_FORMAT_1},
                            {.channel = L1Channel::Pucch, .pdus = 3U, .admitted = 2U, .pucch_format = UL_TTI_PUCCH_FORMAT_2},
                            {.channel = L1Channel::Pucch, .pdus = 1U, .admitted = 1U, .pucch_format = UL_TTI_PUCCH_FORMAT_4},
                            {.channel = L1Channel::Pucch, .pdus = 2U, .admitted = 2U, .pucch_format = 7U}},
         .reports        = {{0, FapiRequest::UlTti, PUCCH_CODE, 3U, 0U}},
         .pucch_capacity = {.nMaxF0UciGrps = 1U, .nMaxF2Ucis = 2U, .nMaxF4Ucis = 1U}},
        {.name           = "PucchFormatCapacityIsSharedAcrossCells",
         .runs           = {{.channel = L1Channel::Pucch, .msg_idx = 0U, .cell = 0, .pdus = 2U, .admitted = 2U,
                             .pucch_format = UL_TTI_PUCCH_FORMAT_2},
                            {.channel = L1Channel::Pucch, .msg_idx = 1U, .cell = 1, .pdus = 1U, .admitted = 0U,
                             .pucch_format = UL_TTI_PUCCH_FORMAT_2}},
         .reports        = {{1, FapiRequest::UlTti, PUCCH_CODE, 1U, 0U}},
         .pucch_capacity = {.nMaxF2Ucis = 2U}},

        // Reports: one per (cell, request), codes OR-ed, identities for DL_TTI and UL_DCI only.
        {.name    = "OneReportPerCellAndRequestWithOredCodes",
         .plan    = {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY + 1U},
                     {L1Channel::Csirs, 1U, 0, CSIRS_CELL_CAPACITY + 1U},
                     {L1Channel::Pusch, 0U, 0, PUSCH_CAPACITY},
                     {L1Channel::Pusch, 1U, 1, 1U}},
         .runs    = {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY + 1U, SSB_CAPACITY},
                     {L1Channel::Csirs, 1U, 0, CSIRS_CELL_CAPACITY + 1U, CSIRS_CELL_CAPACITY},
                     {L1Channel::Pusch, 0U, 0, PUSCH_CAPACITY, PUSCH_CAPACITY},
                     {L1Channel::Pusch, 1U, 1, 1U, 0U}},
         .reports = {{0, FapiRequest::DlTti, static_cast<std::uint8_t>(SSB_CODE | CSIRS_CODE), 2U, 2U, {SSB_TYPE, CSIRS_TYPE},
                      {}, {}, {SSB_CODE, CSIRS_CODE}},
                     {1, FapiRequest::UlTti, PUSCH_CODE, 1U, 0U}}},
        {.name    = "IdentitiesAreFilteredByCell",
         .plan    = {{L1Channel::Pdsch, 0U, 0, PDSCH_CAPACITY + 1U}, {L1Channel::Pdsch, 1U, 1, 3U}},
         .runs    = {{.channel = L1Channel::Pdsch, .msg_idx = 0U, .cell = 0, .pdus = PDSCH_CAPACITY + 1U,
                      .admitted = PDSCH_CAPACITY, .first_rnti = 1000U},
                     {.channel = L1Channel::Pdsch, .msg_idx = 1U, .cell = 1, .pdus = 3U, .admitted = 0U, .first_rnti = 2000U}},
         .reports = {{0, FapiRequest::DlTti, PDSCH_CODE, 1U, 1U, {PDSCH_TYPE},
                      {static_cast<std::uint16_t>(1000U + PDSCH_CAPACITY)}, {PDSCH_CAPACITY}},
                     {1, FapiRequest::DlTti, PDSCH_CODE, 3U, 3U, {PDSCH_TYPE, PDSCH_TYPE, PDSCH_TYPE},
                      {2000U, 2001U, 2002U}, {0U, 1U, 2U}}}},
        {.name    = "IdentityListIsBoundedAndTheCountStaysExact",
         .plan    = {{L1Channel::Ssb, 0U, 0, MANY_SSB}},
         .runs    = {{L1Channel::Ssb, 0U, 0, MANY_SSB, SSB_CAPACITY}},
         .reports = {{0, FapiRequest::DlTti, SSB_CODE, static_cast<std::uint16_t>(MANY_SSB - SSB_CAPACITY),
                      L1_MAX_DROP_RECORDS}}},

        // Cell ids outside the table get no capacity and no report.
        {.name           = "UnknownCellIsRejectedAndNotReported",
         .plan           = {{L1Channel::Ssb, 0U, -1, 2U}},
         .runs           = {{L1Channel::Ssb, 0U, -1, 2U, 0U},
                            {.channel = L1Channel::Pucch, .cell = -1, .pdus = 2U, .admitted = 0U,
                             .pucch_format = UL_TTI_PUCCH_FORMAT_2}},
         .reports        = {},
         .pucch_capacity = {.nMaxF2Ucis = 4U}},
        {.name        = "CellPastTheTableIsRejectedAndNotReported",
         .enforcement = Enforcement::RunningCount,
         .runs        = {{L1Channel::Ssb, 0U, CELL_PAST_TABLE, 2U, 0U}, {L1Channel::Prach, 0U, CELL_PAST_TABLE, 1U, 0U}},
         .reports     = {}},

        // A disabled slot plans nothing and hands out disabled admissions.
        {.name    = "DisabledSlotHandsOutDisabledAdmissions",
         .enabled = false,
         .plan    = {{L1Channel::Ssb, 0U, 0, 5U}},
         .runs    = {{L1Channel::Ssb, 0U, 0, 5U, 0U}, {.channel = L1Channel::Pucch, .pdus = 1U}},
         .reports = {}},

        // begin_slot() clears what the previous slot on the same state left.
        {.name          = "BeginSlotClearsThePreviousSlot",
         .plan          = {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY}},
         .runs          = {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY, SSB_CAPACITY}},
         .reports       = {},
         .previous_plan = {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY + 1U}},
         .previous_runs = {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY + 1U, SSB_CAPACITY}}},
        {.name          = "BeginSlotRestartsRunningCounts",
         .enforcement   = Enforcement::RunningCount,
         .runs          = {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY, SSB_CAPACITY}},
         .reports       = {},
         .previous_runs = {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY + 1U, SSB_CAPACITY}}},
        {.name          = "NewSlotKeepsNoQuotaFromThePreviousSlot",
         .runs          = {{L1Channel::Ssb, 0U, 0, 1U, 0U}},
         .reports       = {{0, FapiRequest::DlTti, SSB_CODE, 1U, 1U}},
         .previous_plan = {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY}},
         .previous_runs = {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY, SSB_CAPACITY}}},
    };

    // PDCCH: DL_TTI and UL_DCI of all cells share the cell group's DCI list.
    // Cell 0 sends full CORESETs up to its CORESET capacity; cell 1 sends the
    // CORESETs the list has left room for, plus one, under its own capacity.
    constexpr std::uint16_t DCIS      = CUPHY_PDCCH_MAX_DCIS_PER_CORESET;
    constexpr std::uint32_t POOL_PDUS = PdcchL1Limit::WEIGHT_CAPACITY / DCIS;
    constexpr auto          DL_PDUS   = static_cast<std::uint16_t>(std::min<std::uint32_t>(PDCCH_CAPACITY, POOL_PDUS));
    constexpr auto          UL_ROOM   = static_cast<std::uint16_t>(POOL_PDUS - DL_PDUS);
    if constexpr (UL_ROOM + 1U <= PDCCH_CAPACITY && MAX_CELLS_PER_SLOT >= 2)
    {
        for (const Enforcement enforcement : {Enforcement::HeaderQuota, Enforcement::RunningCount})
        {
            const bool quota = enforcement == Enforcement::HeaderQuota;
            cases.push_back(
                {.name        = quota ? "PdcchGroupDciListIsSharedUnderHeaderQuota"
                                      : "PdcchGroupDciListIsSharedUnderRunningCount",
                 .enforcement = enforcement,
                 .plan        = quota ? std::vector<PlannedMessage>{{L1Channel::Pdcch, 0U, 0, DL_PDUS},
                                                                    {L1Channel::PdcchUlDci, 0U, 1,
                                                                     static_cast<std::uint16_t>(UL_ROOM + 1U)}}
                                      : std::vector<PlannedMessage>{},
                 .runs        = {{.channel = L1Channel::Pdcch, .msg_idx = 0U, .cell = 0, .pdus = DL_PDUS,
                                  .admitted = DL_PDUS, .first_rnti = 0x100U, .dcis = DCIS},
                                 {.channel = L1Channel::PdcchUlDci, .msg_idx = 0U, .cell = 1, .pdus = UL_ROOM + 1U,
                                  .admitted = UL_ROOM, .first_rnti = 0x200U, .dcis = DCIS}},
                 // The rejected UL_DCI PDU was refused by the group's DCI list: its DCIs are its drops.
                 .reports     = {{1, FapiRequest::UlDci, PDCCH_CODE, DCIS, 1U, {PDCCH_TYPE},
                                  {static_cast<std::uint16_t>(0x200U + UL_ROOM)}}}});
        }
    }

    // PDCCH report budget: the DCIs a cell's PDUs declare count against REPORT_BUDGET. A PDU that
    // goes past it is admitted all the same, and only the report tells. The budget counts DCIs, not
    // PDUs, and a flagged PDU is not counted, so each later PDU of the same size is flagged too.
    // The rows need the cell's CORESETs and the DCI list to hold the PDUs that reach the budget.
    constexpr auto          BUDGET_PDUS  = static_cast<std::uint16_t>(PdcchL1Limit::REPORT_BUDGET / DCIS);
    constexpr std::uint16_t BUDGET_RNTI  = 0x300U; //!< First RNTI of the PDUs that declare DCIS DCIs.
    constexpr std::uint16_t LAST_RNTI    = 0x400U; //!< First RNTI of the PDU that declares one DCI too many.
    constexpr std::uint16_t CROWDED_PDUS = BUDGET_PDUS;
    constexpr std::uint32_t FITTING =
        std::min<std::uint32_t>(CROWDED_PDUS, PdcchL1Limit::REPORT_BUDGET / DCIS_OVER_BOUND);
    constexpr auto REPORTED = static_cast<std::uint16_t>(CROWDED_PDUS - FITTING);
    if constexpr (BUDGET_PDUS >= 1U && BUDGET_PDUS * DCIS == PdcchL1Limit::REPORT_BUDGET && BUDGET_PDUS <= DL_PDUS &&
                  REPORTED >= 1U)
    {
        // Every PDU declares DCIS_OVER_BOUND DCIs, so the cell goes past the budget before its last
        // PDU. Each flagged PDU adds its declared DCIs to the drops, and lists the RNTI of the DCI
        // past the bound.
        ExpectedReport crowded{0, FapiRequest::DlTti, PDCCH_CODE,
                               static_cast<std::uint16_t>(REPORTED * DCIS_OVER_BOUND), REPORTED};
        crowded.pdu_types.assign(static_cast<std::size_t>(REPORTED), PDCCH_TYPE);
        for (std::uint32_t k = FITTING; k < CROWDED_PDUS; ++k)
        {
            crowded.rntis.push_back(static_cast<std::uint16_t>(BUDGET_RNTI + k + DCIS));
        }

        // The PDUs that reach the budget exactly, then one that declares a DCI too many.
        const std::vector<PduRun> crossing_runs{
            {.channel = L1Channel::Pdcch, .pdus = BUDGET_PDUS - 1U, .admitted = BUDGET_PDUS - 1U,
             .first_rnti = BUDGET_RNTI, .dcis = DCIS},
            {.channel = L1Channel::Pdcch, .pdus = 1U, .admitted = 1U, .first_rnti = LAST_RNTI, .dcis = DCIS_OVER_BOUND}};
        const std::vector<PduRun> one_past_run{{.channel = L1Channel::Pdcch, .pdus = 1U, .admitted = 1U,
                                                .first_rnti = LAST_RNTI, .dcis = DCIS_OVER_BOUND}};

        for (const Enforcement enforcement : {Enforcement::HeaderQuota, Enforcement::RunningCount})
        {
            const bool quota = enforcement == Enforcement::HeaderQuota;
            // Under a header quota the message declares its PDUs; under a running count there is no plan.
            const auto planned = [quota](const std::uint16_t pdus) {
                return quota ? std::vector<PlannedMessage>{{L1Channel::Pdcch, 0U, 0, pdus}}
                             : std::vector<PlannedMessage>{};
            };

            cases.push_back({.name        = quota ? "PdcchReachingTheBudgetExactlyIsNotReportedUnderHeaderQuota"
                                                  : "PdcchReachingTheBudgetExactlyIsNotReportedUnderRunningCount",
                             .enforcement = enforcement,
                             .plan        = planned(BUDGET_PDUS),
                             .runs        = {{.channel = L1Channel::Pdcch, .pdus = BUDGET_PDUS, .admitted = BUDGET_PDUS,
                                              .first_rnti = BUDGET_RNTI, .dcis = DCIS}},
                             .reports     = {}});
            cases.push_back({.name        = quota ? "PdcchOneDciPastTheBudgetIsReportedUnderHeaderQuota"
                                                  : "PdcchOneDciPastTheBudgetIsReportedUnderRunningCount",
                             .enforcement = enforcement,
                             .plan        = planned(BUDGET_PDUS),
                             .runs        = crossing_runs,
                             .reports     = {{0, FapiRequest::DlTti, PDCCH_CODE, DCIS_OVER_BOUND, 1U, {PDCCH_TYPE},
                                              {static_cast<std::uint16_t>(LAST_RNTI + DCIS)}}}});
            cases.push_back({.name          = quota ? "PdcchBudgetStartsOverInEachSlotUnderHeaderQuota"
                                                    : "PdcchBudgetStartsOverInEachSlotUnderRunningCount",
                             .enforcement   = enforcement,
                             .plan          = planned(1U),
                             .runs          = one_past_run,
                             .reports       = {},
                             .previous_plan = planned(BUDGET_PDUS),
                             .previous_runs = crossing_runs});
            cases.push_back({.name        = quota ? "PdcchEveryPduPastTheBudgetIsReportedUnderHeaderQuota"
                                                  : "PdcchEveryPduPastTheBudgetIsReportedUnderRunningCount",
                             .enforcement = enforcement,
                             .plan        = planned(CROWDED_PDUS),
                             .runs        = {{.channel = L1Channel::Pdcch, .pdus = CROWDED_PDUS, .admitted = CROWDED_PDUS,
                                              .first_rnti = BUDGET_RNTI, .dcis = DCIS_OVER_BOUND}},
                             .reports     = {crowded}});
        }
    }

    // A rejected PDU adds its declared DCIs to the drops, and one more for its CORESET when the
    // CORESET count or the quota refused it. A DCI that runs past the PDU's bytes is refused too,
    // and its PDU reports the first RNTI the bytes cover.
    constexpr std::uint16_t REFUSED_DCIS = 2U;
    constexpr std::uint16_t REFUSED_RNTI = 0x600U;
    for (const Enforcement enforcement : {Enforcement::HeaderQuota, Enforcement::RunningCount})
    {
        const bool quota = enforcement == Enforcement::HeaderQuota;
        const auto planned = [quota](const std::uint16_t pdus) {
            return quota ? std::vector<PlannedMessage>{{L1Channel::Pdcch, 0U, 0, pdus}}
                         : std::vector<PlannedMessage>{};
        };

        cases.push_back({.name        = quota ? "PdcchDciPastThePduBytesIsRejectedUnderHeaderQuota"
                                              : "PdcchDciPastThePduBytesIsRejectedUnderRunningCount",
                         .enforcement = enforcement,
                         .plan        = planned(1U),
                         .runs        = {{.channel = L1Channel::Pdcch, .pdus = 1U, .admitted = 0U,
                                          .first_rnti = REFUSED_RNTI, .dcis = REFUSED_DCIS, .readable_dcis = 1U}},
                         .reports     = {{0, FapiRequest::DlTti, PDCCH_CODE, 1U + REFUSED_DCIS, 1U, {PDCCH_TYPE},
                                          {REFUSED_RNTI}}}});
        if constexpr (std::cmp_less_equal(static_cast<std::uint32_t>(PDCCH_CAPACITY + 1U) * REFUSED_DCIS,
                                          PdcchL1Limit::REPORT_BUDGET) &&
                      std::cmp_less_equal(static_cast<std::uint32_t>(PDCCH_CAPACITY) * REFUSED_DCIS,
                                          PdcchL1Limit::WEIGHT_CAPACITY))
        {
            cases.push_back({.name        = quota ? "PdcchCoresetRefusalCountsTheCoresetAndItsDcisUnderHeaderQuota"
                                                  : "PdcchCoresetRefusalCountsTheCoresetAndItsDcisUnderRunningCount",
                             .enforcement = enforcement,
                             .plan        = planned(static_cast<std::uint16_t>(PDCCH_CAPACITY + 1U)),
                             .runs        = {{.channel = L1Channel::Pdcch, .pdus = PDCCH_CAPACITY + 1U,
                                              .admitted = PDCCH_CAPACITY, .first_rnti = REFUSED_RNTI,
                                              .dcis = REFUSED_DCIS}},
                             .reports     = {{0, FapiRequest::DlTti, PDCCH_CODE, 1U + REFUSED_DCIS, 1U, {PDCCH_TYPE},
                                              {static_cast<std::uint16_t>(REFUSED_RNTI + PDCCH_CAPACITY)}}}});
        }
    }
    return cases;
}

class L1ScenarioTest : public testing::TestWithParam<ScenarioCase> {};

TEST_P(L1ScenarioTest, AdmitsAndReports)
{
    const auto& c    = GetParam();
    auto        slot = std::make_unique<SlotL1Admission>();
    if (!c.previous_plan.empty() || !c.previous_runs.empty())
    {
        run_slot(*slot, c, true, c.previous_plan, c.previous_runs);
    }
    run_slot(*slot, c, c.enabled, c.plan, c.runs);
    expect_reports(collect_reports(*slot), c.reports);
}

INSTANTIATE_TEST_SUITE_P(Scenarios, L1ScenarioTest, testing::ValuesIn(scenario_cases()), case_name<ScenarioCase>);

#if defined(ENABLE_L2_SLT_RSP)
// ===========================================================================
// ERROR.indication extension
// ===========================================================================

constexpr std::size_t EXTENSION_HEADER = sizeof(scf_fapi_error_extension_t);
constexpr std::size_t EXTENSION_ENTRY  = sizeof(scf_fapi_error_pdu_info_t);

/// The report under test: one cell's DL_TTI drops, two SSB and then one CSI-RS.
constexpr std::uint16_t                EXTENSION_DROPPED = 3U;
constexpr std::array<std::uint16_t, 3> EXTENSION_PDU_TYPES{SSB_TYPE, SSB_TYPE, CSIRS_TYPE};
constexpr std::array<std::uint8_t, 3>  EXTENSION_PDU_CODES{SSB_CODE, SSB_CODE, CSIRS_CODE};

struct ExtensionCase final
{
    const char* name{};
    std::size_t room{};        //!< Bytes offered for the extension.
    std::size_t listed{};      //!< PDUs expected in pdu_info.
    bool        written{true}; //!< False when the extension header does not fit.
};

std::vector<ExtensionCase> extension_cases()
{
    return {
        {.name = "NoRoomForTheHeader", .room = EXTENSION_HEADER - 1U, .listed = 0U, .written = false},
        {.name = "HeaderOnly", .room = EXTENSION_HEADER, .listed = 0U},
        {.name = "PartialEntryIsLeftOut", .room = EXTENSION_HEADER + (3U * EXTENSION_ENTRY) - 1U, .listed = 2U},
        {.name = "EveryPduFits", .room = EXTENSION_HEADER + (3U * EXTENSION_ENTRY), .listed = 3U},
        {.name = "SpareRoomStaysUntouched", .room = EXTENSION_HEADER + (8U * EXTENSION_ENTRY), .listed = 3U},
    };
}

class L1ErrorExtensionTest : public testing::TestWithParam<ExtensionCase> {};

TEST_P(L1ErrorExtensionTest, ListsWhatFitsAndKeepsTheDroppedCount)
{
    constexpr std::uint8_t FILL  = 0xA5U;
    constexpr std::size_t  GUARD = 16U;
    const auto&            c     = GetParam();

    auto slot = std::make_unique<SlotL1Admission>();
    run_slot(*slot, ScenarioCase{}, true,
             {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY + 2U}, {L1Channel::Csirs, 1U, 0, CSIRS_CELL_CAPACITY + 1U}},
             {{L1Channel::Ssb, 0U, 0, SSB_CAPACITY + 2U, SSB_CAPACITY},
              {L1Channel::Csirs, 1U, 0, CSIRS_CELL_CAPACITY + 1U, CSIRS_CELL_CAPACITY}});

    std::vector<std::uint8_t> buffer(c.room + GUARD, FILL);
    std::size_t               bytes   = 0U;
    std::size_t               reports = 0U;
    slot->for_each_report([&](const L1LimitReport& report) {
        ++reports;
        bytes = report.write_error_extension(std::span{buffer}.first(c.room));
    });
    ASSERT_EQ(reports, 1U);

    EXPECT_EQ(bytes, c.written ? EXTENSION_HEADER + (c.listed * EXTENSION_ENTRY) : 0U);
    EXPECT_TRUE(std::all_of(buffer.begin() + static_cast<std::ptrdiff_t>(bytes), buffer.end(),
                            [](const std::uint8_t value) { return value == FILL; }));
    if (!c.written)
    {
        return;
    }

    // Copies first: the extension fields are packed.
    const auto* const   extension          = aerial::casts::assume_cast<const scf_fapi_error_extension_t>(buffer.data());
    const std::uint16_t npdus_all          = extension->npdus_all;
    const std::uint8_t  discard_factor_all = extension->discard_factor_all;
    EXPECT_EQ(npdus_all, EXTENSION_DROPPED);
    EXPECT_EQ(discard_factor_all, static_cast<std::uint8_t>(SSB_CODE | CSIRS_CODE));
    for (std::size_t k = 0U; k < c.listed; ++k)
    {
        const std::uint16_t pdu_type           = extension->pdu_info[k].pdu_type;
        const std::uint8_t  discard_factor_pdu = extension->pdu_info[k].discard_factor_pdu;
        EXPECT_EQ(pdu_type, EXTENSION_PDU_TYPES[k]) << "entry " << k;
        EXPECT_EQ(discard_factor_pdu, EXTENSION_PDU_CODES[k]) << "entry " << k;
    }
}

INSTANTIATE_TEST_SUITE_P(ErrorExtension, L1ErrorExtensionTest, testing::ValuesIn(extension_cases()),
                         case_name<ExtensionCase>);
#endif

// ===========================================================================
// Layout
// ===========================================================================

static_assert(sizeof(SlotL1Admission) % CPU_CACHE_LINE_SIZE == 0U);
static_assert(alignof(detail::L1ChannelState<PucchL1Limit>) == CPU_CACHE_LINE_SIZE);
static_assert(sizeof(detail::L1ChannelState<SsbL1Limit>) % CPU_CACHE_LINE_SIZE == 0U);

} // namespace
} // namespace scf_5g_fapi
