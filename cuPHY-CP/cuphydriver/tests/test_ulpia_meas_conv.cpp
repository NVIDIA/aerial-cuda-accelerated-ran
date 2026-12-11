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

// ULPI-A: Section Type 10 values -> PUSCH measurements (TA, CFO, RSRP, RSSI).
//
// Expected values are worked out by hand from O-RAN CUS 7.5.3.60-63 and the RU emulator's TV
// conversion (TV 8712: rsrpdB 3.005, ul_gain_calibration 48.68, 4 receive antennas, two layers at
// -31.9 dBm/PRB), not with the production formulas.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cmath>
#include <memory>

#include "ulpia_meas_conv.hpp"

namespace {

constexpr ulpia_meas_cell kCell{.cell_dyn_idx = 1, .mu = 1, .num_rx_ant = 4, .ul_gain_calibration_db = 48.68F};
// Raw value for "no power": -200 dBm plus ul_gain_calibration, which the L2 adapter subtracts.
constexpr float kNoPowerDb = -200.0F + 48.68F;

ulpia_st10_ue_meas make_meas(const int16_t tae, const int16_t fo, const std::initializer_list<int16_t> powers)
{
    ulpia_st10_ue_meas m{};
    m.reports        = static_cast<uint16_t>((1U << ORAN_CMSG_MEAS_TYPE_UE_TAE) |
                                             (1U << ORAN_CMSG_MEAS_TYPE_UE_LAYER_POWER) |
                                             (1U << ORAN_CMSG_MEAS_TYPE_UE_FREQ_OFFSET));
    m.ue_tae         = tae;
    m.ue_freq_offset = fo;
    for (const int16_t p : powers)
    {
        m.layer_power[m.num_layer_power++] = p;
    }
    return m;
}

TEST(UlpiaMeasConv, TaFromUeTae)
{
    // One step is 2^(1-mu) x Tc, Tc = 1 / (480 kHz x 4096) = 0.50863 ns: 1966 steps are 1 us at 30 kHz.
    EXPECT_NEAR(ulpia_ta_us(1966, 1), 1.0F, 1e-3F);
    EXPECT_NEAR(ulpia_ta_us(-1966, 1), -1.0F, 1e-3F);
    EXPECT_NEAR(ulpia_ta_us(1966, 0), 2.0F, 2e-3F);
    EXPECT_NEAR(ulpia_ta_us(1966, 2), 0.5F, 1e-3F);
    EXPECT_NEAR(ulpia_ta_us(1966, 3), 0.25F, 1e-3F);
    EXPECT_NEAR(ulpia_ta_us(32767, 1), 16.666F, 1e-2F);
    // At mu = 0, 32767 steps are 33.3 us: clamped to what the L2 adapter holds (int16 ns).
    EXPECT_FLOAT_EQ(ulpia_ta_us(32767, 0), 32.767F);
    EXPECT_FLOAT_EQ(ulpia_ta_us(-32767, 0), -32.767F);
    EXPECT_EQ(ulpia_ta_us(INT16_MIN, 1), ULPIA_MEAS_DEFAULT_TA_US);
}

TEST(UlpiaMeasConv, CfoFromUeFreqOffset)
{
    // One step is 2^(mu-2) Hz.
    EXPECT_FLOAT_EQ(ulpia_cfo_hz(200, 1), 100.0F);
    EXPECT_FLOAT_EQ(ulpia_cfo_hz(200, 0), 50.0F);
    EXPECT_FLOAT_EQ(ulpia_cfo_hz(-200, 2), -200.0F);
    EXPECT_FLOAT_EQ(ulpia_cfo_hz(30000, 1), 15000.0F);
    EXPECT_EQ(ulpia_cfo_hz(30001, 1), ULPIA_MEAS_DEFAULT_CFO_HZ);  // reserved
    EXPECT_EQ(ulpia_cfo_hz(-30001, 1), ULPIA_MEAS_DEFAULT_CFO_HZ);
    EXPECT_EQ(ulpia_cfo_hz(INT16_MIN, 1), ULPIA_MEAS_DEFAULT_CFO_HZ);
}

TEST(UlpiaMeasConv, LayerPowerSum)
{
    // -31.9 dBm = 10^(-3.19) mW.
    const auto two = ulpia_layer_power_sum_mw(make_meas(0, 0, {-319, -319}), 2);
    ASSERT_TRUE(two.has_value());
    EXPECT_NEAR(*two, 2 * 6.4565e-4, 1e-7);

    // Three layers padded to four values: the padding is not a layer.
    const auto three = ulpia_layer_power_sum_mw(make_meas(0, 0, {-100, -100, -100, 0}), 3);
    ASSERT_TRUE(three.has_value());
    EXPECT_NEAR(*three, 3 * 0.1, 1e-9);

    // An invalid layer is left out; no valid layer gives nothing.
    const auto one = ulpia_layer_power_sum_mw(make_meas(0, 0, {-100, INT16_MIN}), 2);
    ASSERT_TRUE(one.has_value());
    EXPECT_NEAR(*one, 0.1, 1e-9);
    EXPECT_FALSE(ulpia_layer_power_sum_mw(make_meas(0, 0, {INT16_MIN, INT16_MIN}), 2).has_value());

    // Values outside [-2048, 2047] are reserved and left out.
    const auto edge = ulpia_layer_power_sum_mw(make_meas(0, 0, {2047, 2048, -2049}), 3);
    ASSERT_TRUE(edge.has_value());
    EXPECT_NEAR(*edge, std::pow(10.0, 20.47), 1e10);

    ulpia_st10_ue_meas no_report = make_meas(0, 0, {-100});
    no_report.reports            = 1U << ORAN_CMSG_MEAS_TYPE_UE_TAE;
    EXPECT_FALSE(ulpia_layer_power_sum_mw(no_report, 1).has_value());
}

TEST(UlpiaMeasConv, RsrpAndRssiFromLayerPower)
{
    // RSRP = 10 log10(2 x 10^-3.19 / (12 x 4)) + 48.68 = -31.9 + 3.0103 - 16.8124 + 48.68 = 2.978 dB,
    // within the ST10 quantization of TV 8712's rsrpdB 3.005.
    EXPECT_NEAR(ulpia_rsrp_db(2 * 6.4565e-4, kCell), 2.978F, 0.01F);
    // RSSI over 273 PRBs = 10 log10(273 x 2 x 10^-3.19) + 48.68 = 24.362 + 3.0103 - 31.9 + 48.68 = 44.152 dB.
    EXPECT_NEAR(ulpia_rssi_db(2 * 6.4565e-4, 273, kCell), 44.152F, 0.01F);
}

// Slot with two cells: UE 0 on cell 0 (not this cell), UEs 1 and 2 on cell 1, one group each.
class UlpiaFillPuschMeas : public ::testing::Test
{
protected:
    void SetUp() override
    {
        params_ = std::make_unique<slot_command_api::pusch_params>();
        auto& p = *params_;
        p.cell_dyn_info[0].cellPrmDynIdx = 0;
        p.cell_dyn_info[1].cellPrmDynIdx = 1;
        p.cell_grp_info.nUes             = 3;
        p.cell_grp_info.nUeGrps          = 3;
        const std::array<uint16_t, 3> cell_of_ue{0, 1, 1};
        for (uint16_t ue = 0; ue < 3; ++ue)
        {
            auto& grp           = p.ue_grp_info[ue];
            grp.pCellPrm        = &p.cell_dyn_info[cell_of_ue[ue]];
            grp.nPrb            = 273;
            grp.nUes            = 1;
            grp.pUePrmIdxs[0]   = ue;
            p.ue_info[ue].pUeGrpPrm = &grp;
            p.ue_info[ue].ueGrpIdx  = ue;
            p.ue_info[ue].nUeLayers = 2;
        }
        ta_.fill(kSentinel);
        cfo_.fill(kSentinel);
        rsrp_.fill(kSentinel);
        rssi_.fill(kSentinel);
    }

    [[nodiscard]] ulpia_pusch_meas_out out()
    {
        return {ta_.data(), cfo_.data(), rsrp_.data(), rssi_.data(), 3, 3, 3, 3};
    }

    static constexpr float                           kSentinel = 123.0F;
    std::unique_ptr<slot_command_api::pusch_params> params_;
    std::array<float, 3>                            ta_{};
    std::array<float, 3>                            cfo_{};
    std::array<float, 3>                            rsrp_{};
    std::array<float, 3>                            rssi_{};
};

TEST_F(UlpiaFillPuschMeas, CellUesTakeTheirRecordsInOrder)
{
    std::array<ulpia_st10_ue_meas, ULPIA_ST10_MAX_UES> records{};
    records[0] = make_meas(1966, 200, {-319, -319});  // the cell's first UE: cell-group UE 1
    // records[1] stays empty: the cell's second UE sent no ST10.

    EXPECT_EQ(ulpia_fill_pusch_meas(*params_, kCell, records.data(), out()), 2U);

    EXPECT_EQ(ta_[0], kSentinel);  // other cell: untouched
    EXPECT_EQ(rssi_[0], kSentinel);
    EXPECT_NEAR(ta_[1], 1.0F, 1e-3F);
    EXPECT_FLOAT_EQ(cfo_[1], 100.0F);
    EXPECT_NEAR(rsrp_[1], 2.978F, 0.01F);
    EXPECT_NEAR(rssi_[1], 44.152F, 0.01F);
    EXPECT_EQ(ta_[2], ULPIA_MEAS_DEFAULT_TA_US);
    EXPECT_EQ(cfo_[2], ULPIA_MEAS_DEFAULT_CFO_HZ);
    EXPECT_EQ(rsrp_[2], kNoPowerDb);
    EXPECT_EQ(rssi_[2], kNoPowerDb);
}

TEST_F(UlpiaFillPuschMeas, NoRecordsGiveTheDefaults)
{
    EXPECT_EQ(ulpia_fill_pusch_meas(*params_, kCell, nullptr, out()), 2U);
    EXPECT_EQ(ta_[1], ULPIA_MEAS_DEFAULT_TA_US);
    EXPECT_EQ(rsrp_[2], kNoPowerDb);
    EXPECT_EQ(rssi_[1], kNoPowerDb);
    EXPECT_EQ(ta_[0], kSentinel);
}

TEST_F(UlpiaFillPuschMeas, RecordWithInvalidOrMissingReports)
{
    params_->ue_info[1].nUeLayers = 3;
    std::array<ulpia_st10_ue_meas, ULPIA_ST10_MAX_UES> records{};
    records[0] = make_meas(INT16_MIN, INT16_MIN, {-100, -100, -100, 0});  // padded 4th value
    records[1] = make_meas(1966, 200, {});
    records[1].reports = 1U << ORAN_CMSG_MEAS_TYPE_UE_TAE;

    EXPECT_EQ(ulpia_fill_pusch_meas(*params_, kCell, records.data(), out()), 2U);
    EXPECT_EQ(ta_[1], ULPIA_MEAS_DEFAULT_TA_US);
    EXPECT_EQ(cfo_[1], ULPIA_MEAS_DEFAULT_CFO_HZ);
    // 3 layers at -10 dBm: 10 log10(0.3 / 48) + 48.68 = 26.639 dB; the padding is not a layer.
    EXPECT_NEAR(rsrp_[1], 26.639F, 0.01F);
    EXPECT_NEAR(ta_[2], 1.0F, 1e-3F);
    EXPECT_EQ(cfo_[2], ULPIA_MEAS_DEFAULT_CFO_HZ);
    EXPECT_EQ(rsrp_[2], kNoPowerDb);
}

TEST_F(UlpiaFillPuschMeas, ShortOutputBuffersAreNotOverrun)
{
    std::array<ulpia_st10_ue_meas, ULPIA_ST10_MAX_UES> records{};
    records[1] = make_meas(1966, 200, {-319, -319});
    ulpia_pusch_meas_out short_out = out();
    short_out.num_ta = short_out.num_cfo = short_out.num_rsrp = short_out.num_rssi = 2;  // UE 2 and group 2 do not fit

    EXPECT_EQ(ulpia_fill_pusch_meas(*params_, kCell, records.data(), short_out), 2U);
    EXPECT_EQ(ta_[2], kSentinel);
    EXPECT_EQ(rsrp_[2], kSentinel);
    EXPECT_EQ(rssi_[2], kSentinel);
}

TEST(UlpiaFillPuschMeasMany, UesPastTheRecordsGetTheDefaults)
{
    // One cell with 66 UEs, one group each: UEs 64 and 65 have no record.
    auto  params = std::make_unique<slot_command_api::pusch_params>();
    auto& p      = *params;
    p.cell_dyn_info[1].cellPrmDynIdx = 1;
    constexpr uint16_t kUes          = 66;
    p.cell_grp_info.nUes             = kUes;
    p.cell_grp_info.nUeGrps          = kUes;
    std::array<ulpia_st10_ue_meas, ULPIA_ST10_MAX_UES> records{};
    for (uint16_t ue = 0; ue < kUes; ++ue)
    {
        auto& grp               = p.ue_grp_info[ue];
        grp.pCellPrm            = &p.cell_dyn_info[1];
        grp.nPrb                = 4;
        grp.nUes                = 1;
        grp.pUePrmIdxs[0]       = ue;
        p.ue_info[ue].pUeGrpPrm = &grp;
        p.ue_info[ue].nUeLayers = 1;
        if (ue < ULPIA_ST10_MAX_UES)
        {
            records[ue] = make_meas(1966, 0, {-100});
        }
    }
    std::array<float, kUes> ta{};
    std::array<float, kUes> cfo{};
    std::array<float, kUes> rsrp{};
    std::array<float, kUes> rssi{};
    const ulpia_pusch_meas_out out{ta.data(), cfo.data(), rsrp.data(), rssi.data(), kUes, kUes, kUes, kUes};
    EXPECT_EQ(ulpia_fill_pusch_meas(p, kCell, records.data(), out), kUes);
    EXPECT_NEAR(ta[ULPIA_ST10_MAX_UES - 1], 1.0F, 1e-3F);
    EXPECT_EQ(ta[ULPIA_ST10_MAX_UES], ULPIA_MEAS_DEFAULT_TA_US);
    EXPECT_EQ(rsrp[kUes - 1], kNoPowerDb);
    EXPECT_EQ(ulpia_cell_num_ues(p, 1), kUes);
    EXPECT_EQ(ulpia_cell_num_ues(p, 0), 0U);
}

TEST_F(UlpiaFillPuschMeas, GroupRssiSumsItsUes)
{
    // Put UEs 1 and 2 in one group (MU-MIMO): RSSI adds both UEs' power over the group's PRBs.
    auto& p                         = *params_;
    p.ue_grp_info[1].nUes           = 2;
    p.ue_grp_info[1].pUePrmIdxs[1]  = 2;
    p.ue_info[2].pUeGrpPrm          = &p.ue_grp_info[1];
    p.ue_info[2].ueGrpIdx           = 1;
    p.cell_grp_info.nUeGrps         = 2;
    std::array<ulpia_st10_ue_meas, ULPIA_ST10_MAX_UES> records{};
    records[0] = make_meas(0, 0, {-319, -319});
    records[1] = make_meas(0, 0, {-319, -319});

    EXPECT_EQ(ulpia_fill_pusch_meas(*params_, kCell, records.data(), out()), 2U);
    EXPECT_NEAR(rssi_[1], 44.152F + 3.0103F, 0.01F);  // twice the power
}

TEST(UlpiaMeasConv, PostEqNoiseDb)
{
    EXPECT_NEAR(ulpia_post_eq_noise_db(1.0e-4F), -40.0F, 1.0e-4F);
    EXPECT_EQ(ulpia_post_eq_noise_db(0.0F), ULPIA_MEAS_DEFAULT_NOISE_DB);
    EXPECT_EQ(ulpia_post_eq_noise_db(-1.0F), ULPIA_MEAS_DEFAULT_NOISE_DB);
}

TEST_F(UlpiaFillPuschMeas, CellUesTakeTheNoiseOfTheirGroup)
{
    constexpr uint16_t kNoiseCell = 1;  // cell-group UEs 1 and 2, in groups 1 and 2
    std::array<float, slot_command_api::MAX_PUSCH_UE_GROUPS> noise{};
    noise[1] = 1.0e-4F;
    noise[2] = 0.0F;  // the group's cell did not complete: no value
    std::array<float, 3> noise_db{kSentinel, kSentinel, kSentinel};
    EXPECT_EQ(ulpia_fill_pusch_noise(*params_, kNoiseCell, noise.data(), noise_db.data(), 3), 2U);
    EXPECT_EQ(noise_db[0], kSentinel);  // the other cell's UE is not written
    EXPECT_NEAR(noise_db[1], -40.0F, 1.0e-4F);
    EXPECT_EQ(noise_db[2], ULPIA_MEAS_DEFAULT_NOISE_DB);

    // No noise values this slot: the cell's UEs get the default, and a short buffer is not overrun.
    std::array<float, 2> short_db{kSentinel, kSentinel};
    EXPECT_EQ(ulpia_fill_pusch_noise(*params_, kNoiseCell, nullptr, short_db.data(), 2), 2U);
    EXPECT_EQ(short_db[0], kSentinel);
    EXPECT_EQ(short_db[1], ULPIA_MEAS_DEFAULT_NOISE_DB);
}

} // namespace
