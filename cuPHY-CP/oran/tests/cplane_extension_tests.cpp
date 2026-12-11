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

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iosfwd>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <rte_mbuf.h>
#include <rte_mbuf_core.h>
#include <rte_memory.h>
#include <rte_mempool.h>

#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>
#include <tl/expected.hpp>

#include "cplane_test_helpers.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_message.hpp"
#include "oran/cplane_types.hpp"
#include "oran/cplane_utils.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/dpdk_buf.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/oran_buf.hpp"
#include "oran/oran_errors.hpp"
#include "oran/vec_buf.hpp"

namespace {

using aerial::oran::BfwExt11Wire;
using aerial::oran::DynamicBfwSource;
using aerial::oran::DynamicBfwSourceMode;
using aerial::oran::LayerOrder;
using aerial::oran::SectionExtMask;
using aerial::oran::test::create_basic_cplane_msg;
using aerial::oran::test::TestContext;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

struct Ext11TestConfig final {
    bool disable_bfws{};
    bool static_bfw{};
    std::uint16_t num_prb_bundles{};
    std::uint8_t num_bund_prb{};
    std::uint16_t prg_size{};
    std::uint8_t bfw_iq_size{};
    std::uint8_t bfw_iq_bitwidth{14};
    std::uint16_t num_prbc{};
    std::uint16_t beam_id{100};
};

/// Holds data that must outlive the section.
struct Ext11TestData {
    std::vector<std::uint8_t> bfw_data;
    std::optional<DynamicBfwSource> source;

    /// Single-element span over `source`, or empty if absent. Serializer
    /// accepts an empty span for the static/disabled-BFW paths, so callers
    /// don't need to branch on `.has_value()`.
    [[nodiscard]] std::span<const DynamicBfwSource> sources() const noexcept {
        return source.has_value() ? std::span<const DynamicBfwSource>{&*source, 1}
                                  : std::span<const DynamicBfwSource>{};
    }
};

Ext11TestData
setup_ext11_section(aerial::oran::OranCPlaneSectionInfo &section, const Ext11TestConfig &cfg) {
    Ext11TestData data;

    section.sect_1.ef = 1;
    section.sect_1.startPrbc = 0;
    section.sect_1.numPrbc =
            (cfg.num_prbc == ORAN_MAX_PRB_X_SLOT) ? std::uint16_t{0} : cfg.num_prbc;
    section.sect_1.beamId = 0x7FFF;
    section.ext_mask |= SectionExtMask::Ext11;

    if (cfg.static_bfw) {
        data.bfw_data.assign(cfg.bfw_iq_size, 0x42);
        EXPECT_FALSE(section.ext11_wire.populate_static(
                cfg.num_prbc, cfg.prg_size, cfg.bfw_iq_bitwidth, cfg.bfw_iq_size));
        section.ext11_wire.static_bfw_prg_size = cfg.prg_size;
        section.bfw_port_info.at(0).bfw_iq = data.bfw_data.data();
        section.bfw_port_info.at(0).bfw_iq_size = cfg.bfw_iq_size;
        section.bfw_port_info.at(0).bundle_beam_id = cfg.beam_id;
        section.bfw_port_info.at(0).disable_bfws = false;
    } else if (cfg.disable_bfws) {
        // Per-port disableBFWs: wire header stays disableBFWs=0, port info drives the patch.
        section.ext11_wire.populate_dynamic(
                cfg.num_prbc, cfg.num_bund_prb, 9, /*iq_size=*/1, cfg.num_prb_bundles, 0);
        section.bfw_port_info.at(0).bundle_beam_id = cfg.beam_id;
        section.bfw_port_info.at(0).disable_bfws = true;
    } else {
        const auto stride = static_cast<std::size_t>(cfg.bfw_iq_size + 1);
        data.bfw_data.assign(cfg.num_prb_bundles * stride, 0);
        for (std::uint16_t i = 0; i < cfg.num_prb_bundles; ++i) {
            auto prg = std::span{data.bfw_data}.subspan(i * stride, stride);
            prg.front() = static_cast<std::uint8_t>(7 + i);
            std::fill_n(prg.subspan(1).begin(), cfg.bfw_iq_size, 0x42);
        }

        section.ext11_wire.populate_dynamic(
                cfg.num_prbc,
                cfg.num_bund_prb,
                cfg.bfw_iq_bitwidth,
                cfg.bfw_iq_size,
                cfg.num_prb_bundles,
                0);
        section.ext11_wire.bfw_source_index = 0;
        section.dynamic_bfw_source_mode = DynamicBfwSourceMode::Scalar;

        DynamicBfwSource src{};
        src.start_prb = 0;
        src.num_prbs = cfg.num_prbc;
        src.num_prgs = cfg.num_prb_bundles;
        src.prg_size = cfg.num_bund_prb;
        src.bfw_iq_size = cfg.bfw_iq_size;
        src.bfw_iq_bitwidth = cfg.bfw_iq_bitwidth;
        src.num_antenna_ports = 1;
        src.host_bfws = data.bfw_data.data();
        const std::array<std::uint8_t, 1> layers = {0};
        src.layer_order = LayerOrder(layers);
        data.source = src;

        section.bfw_port_info.at(0).layer_index = 0;
        section.bfw_port_info.at(0).disable_bfws = false;
        section.bfw_port_info.at(0).bundle_beam_id = 0;
    }

    return data;
}

/// Check if a byte pattern appears anywhere in the given buffer.
[[nodiscard]] bool
contains_bytes(std::span<const std::uint8_t> haystack, std::span<const std::uint8_t> needle) {
    if (needle.empty() || haystack.size() < needle.size()) {
        return false;
    }
    for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        if (std::memcmp(haystack.subspan(i, needle.size()).data(), needle.data(), needle.size()) ==
            0) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] std::span<const std::uint8_t> buf_span(const aerial::oran::VecBuf &buf) {
    return std::span{buf.data(), buf.size()};
}

/// Params for single-layer DynamicBfwSource construction shared across tests.
struct DynSourceParams final {
    const std::uint8_t *host_bfws{};
    const std::uint8_t *device_bfws{}; //!< nullptr unless chaining test
    std::uint16_t start_prb{};
    std::uint16_t num_prbs{};
    std::uint16_t num_prgs{};
    std::uint16_t prg_size{};
    std::uint8_t bfw_iq_size{};
    std::uint8_t bfw_iq_bitwidth{9};
    std::uint8_t num_antenna_ports{1};
};

[[nodiscard]] DynamicBfwSource make_dynamic_source(const DynSourceParams &p) {
    DynamicBfwSource src{};
    src.start_prb = p.start_prb;
    src.num_prbs = p.num_prbs;
    src.num_prgs = p.num_prgs;
    src.prg_size = p.prg_size;
    src.bfw_iq_size = p.bfw_iq_size;
    src.bfw_iq_bitwidth = p.bfw_iq_bitwidth;
    src.num_antenna_ports = p.num_antenna_ports;
    src.host_bfws = p.host_bfws;
    src.device_bfws = p.device_bfws;
    const std::array<std::uint8_t, 1> layers = {0};
    src.layer_order = LayerOrder(layers);
    return src;
}

/// Configure a section for single-layer dynamic BFW emit.
struct DynSectionParams final {
    std::uint16_t start_prbc{};
    std::uint16_t num_prbc{};
    std::uint16_t prg_size{};
    std::uint8_t bfw_iq_size{};
    std::uint16_t num_prgs{};
    std::uint8_t bfw_iq_bitwidth{9};
    std::uint16_t bundle_beam_id{};
};

void setup_dynamic_ext11_section(
        aerial::oran::OranCPlaneSectionInfo &section, const DynSectionParams &p) {
    section.sect_1.ef = 1;
    section.sect_1.startPrbc = p.start_prbc;
    section.sect_1.numPrbc = p.num_prbc;
    section.sect_1.beamId = 0x7FFF;
    section.ext_mask |= SectionExtMask::Ext11;
    section.ext11_wire.populate_dynamic(
            p.num_prbc, p.prg_size, p.bfw_iq_bitwidth, p.bfw_iq_size, p.num_prgs, 0);
    section.ext11_wire.bfw_source_index = 0;
    section.dynamic_bfw_source_mode = DynamicBfwSourceMode::Scalar;
    section.bfw_port_info.at(0) = {
            .bundle_beam_id = p.bundle_beam_id, .layer_index = 0, .disable_bfws = false};
}

/// Per-test fixture bundling the four pieces of setup every C-plane test
/// needs: a `TestContext` (flow / peer / VecBuf pool), a `CPlaneSlotData`
/// from `create_basic_cplane_msg(...)`, and references to the first message
/// and its section span. All members stay valid for the fixture's lifetime
/// as long as the test doesn't resize `slot_data.msg_infos`.
struct CPlaneFixture final {
    TestContext ctx;
    aerial::oran::CPlaneSlotData slot_data;
    aerial::oran::OranCPlaneMsgInfo &msg_info;
    std::span<aerial::oran::OranCPlaneSectionInfo> sections;

    explicit CPlaneFixture(
            std::uint8_t section_type = ORAN_CMSG_SECTION_TYPE_1,
            std::uint8_t num_sections = 1,
            bool has_extensions = true,
            oran_pkt_dir direction = DIRECTION_DOWNLINK)
            : slot_data(create_basic_cplane_msg(
                      section_type, num_sections, has_extensions, direction)),
              msg_info(slot_data.msg_infos.at(0)), sections(slot_data.get_sections_mut(msg_info)) {}

    CPlaneFixture(const CPlaneFixture &) = delete;
    CPlaneFixture &operator=(const CPlaneFixture &) = delete;
    CPlaneFixture(CPlaneFixture &&) = delete;
    CPlaneFixture &operator=(CPlaneFixture &&) = delete;
    ~CPlaneFixture() = default;
};

/// Packaged dynamic-BFW source + backing storage for chaining tests; keeps
/// the pair alive together and exposes the span the serializer needs.
struct ChainingSource final {
    std::vector<std::uint8_t> bfw_storage;
    DynamicBfwSource source{};

    [[nodiscard]] std::span<const DynamicBfwSource> sources() const noexcept {
        return {&source, 1};
    }
};

/// Thin wrapper around prepare_cplane_message with the test's common arguments.
[[nodiscard]] auto call_prepare(
        const aerial::oran::OranCPlaneMsgInfo &msg_info,
        std::span<const aerial::oran::OranCPlaneSectionInfo> sections,
        TestContext &ctx,
        std::uint16_t mtu,
        std::span<const DynamicBfwSource> sources,
        bool chaining_enabled) {
    const aerial::oran::BfwSerializeContext bfw{
            .sources = sources, .chaining_enabled = chaining_enabled};
    return aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            mtu,
            bfw);
}

/// Overload that takes a fixture, pulling msg_info / sections / ctx in one go.
[[nodiscard]] auto call_prepare(
        CPlaneFixture &f,
        std::uint16_t mtu,
        std::span<const DynamicBfwSource> sources,
        bool chaining_enabled) {
    return call_prepare(f.msg_info, f.sections, f.ctx, mtu, sources, chaining_enabled);
}

[[nodiscard]] std::size_t section_offset_in_packet() {
    return sizeof(aerial::oran::PacketHeaderTemplate) +
           aerial::oran::get_cmsg_common_hdr_size(ORAN_CMSG_SECTION_TYPE_1).value();
}

[[nodiscard]] std::size_t ext_offset_in_packet() {
    return section_offset_in_packet() +
           aerial::oran::get_cmsg_section_size(ORAN_CMSG_SECTION_TYPE_1).value();
}

/// Read the section-type-1 header from a packet buffer at the standard offset.
[[nodiscard]] const oran_cmsg_sect1 *read_section_hdr(const aerial::oran::VecBuf &buf) {
    return aerial::oran::data_at_offset<oran_cmsg_sect1>(buf, section_offset_in_packet());
}

/// Read the section-type-1 header from an rte_mbuf head segment.
[[nodiscard]] const oran_cmsg_sect1 *read_section_hdr_from_mbuf(const rte_mbuf *m) {
    // rte_pktmbuf_mtod is a DPDK macro that uses C-style casts for DPDK/C
    // portability; isolate it in a helper so the test bodies stay clean.
    // NOLINTBEGIN(cppcoreguidelines-pro-type-cstyle-cast,cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-type-reinterpret-cast)
    const auto *base = rte_pktmbuf_mtod(m, const std::uint8_t *);
    return reinterpret_cast<const oran_cmsg_sect1 *>(base + section_offset_in_packet());
    // NOLINTEND(cppcoreguidelines-pro-type-cstyle-cast,cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-type-reinterpret-cast)
}

/// Read the ext11 type-specific header from a packet buffer at the standard
/// offset (skips the 1-byte ext common header).
[[nodiscard]] const oran_cmsg_sect_ext_type_11 *read_ext11_hdr(const aerial::oran::VecBuf &buf) {
    return aerial::oran::data_at_offset<oran_cmsg_sect_ext_type_11>(
            buf, ext_offset_in_packet() + sizeof(oran_cmsg_ext_hdr));
}

[[nodiscard]] std::uint16_t read_static_bundle_beam_id(
        const aerial::oran::VecBuf &buf,
        const std::uint16_t bundle_idx,
        const std::uint8_t iq_size) {
    static constexpr auto BUNDLE_HDR =
            sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bundle_uncompressed);
    // BfwExt11Wire::HEADER_SIZE already includes the ext common-header byte
    // (header[0] = extType), so bundles begin at ext_offset + HEADER_SIZE.
    const auto offset = ext_offset_in_packet() + BfwExt11Wire::HEADER_SIZE +
                        static_cast<std::size_t>(bundle_idx) * (BUNDLE_HDR + iq_size);
    const auto *bundle = aerial::oran::data_at_offset<
            oran_cmsg_sect_ext_type_11_disableBFWs_0_bundle_uncompressed>(buf, offset);
    return bundle->beamId.get();
}

TEST(CPlaneMessage, Ext11BasicTableDriven) {
    struct Case final {
        std::string_view description;
        bool disable_bfws{};
        bool static_bfw{};
        std::uint16_t num_bundles{};
        std::uint8_t num_bund_prb{};
        std::uint16_t prg_size{};
        std::uint8_t bfw_iq_size{};
        std::uint8_t bfw_iq_bitwidth{14};
    };
    static constexpr std::array CASES = {
            Case{"DynamicBFP_14bit", false, false, 2, 2, 2, 16, 14},
            Case{"DynamicBFP_9bit", false, false, 4, 3, 3, 9, 9},
            Case{"DynamicBFP_SingleBundle", false, false, 1, 4, 4, 32, 14},
            Case{"DisabledBFWs", true, false, 2, 2, 2, 0, 0},
            Case{"StaticUncompressed", false, true, 1, 24, 24, 32, 16},
    };

    constexpr std::uint16_t TEST_MTU = 1500;

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        CPlaneFixture fixture;
        auto &ctx = fixture.ctx;
        auto sections = fixture.sections;

        const Ext11TestConfig cfg{
                .disable_bfws = tc.disable_bfws,
                .static_bfw = tc.static_bfw,
                .num_prb_bundles = tc.num_bundles,
                .num_bund_prb = tc.num_bund_prb,
                .prg_size = tc.prg_size,
                .bfw_iq_size = tc.bfw_iq_size,
                .bfw_iq_bitwidth = tc.bfw_iq_bitwidth,
                .num_prbc = static_cast<std::uint16_t>(tc.num_bundles * tc.num_bund_prb),
        };
        auto ext11_data = setup_ext11_section(sections[0], cfg);

        const auto result = call_prepare(fixture, TEST_MTU, ext11_data.sources(), false);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        EXPECT_EQ(*result, 1);

        const auto *sect_ptr = read_section_hdr(ctx.test_buffers[0]);
        EXPECT_EQ(sect_ptr->ef.get(), 1U);
        EXPECT_EQ(sect_ptr->beamId.get(), 0x7FFF);

        const auto *ext_hdr = aerial::oran::data_at_offset<oran_cmsg_ext_hdr>(
                ctx.test_buffers[0], ext_offset_in_packet());
        EXPECT_EQ(ext_hdr->extType.get(), ORAN_CMSG_SECTION_EXT_TYPE_11);

        const oran_cmsg_sect_ext_type_11 hdr_copy = *read_ext11_hdr(ctx.test_buffers[0]);
        EXPECT_EQ(static_cast<unsigned>(hdr_copy.numBundPrb), tc.num_bund_prb);
        EXPECT_EQ(static_cast<bool>(hdr_copy.disableBFWs.get()), tc.disable_bfws);
        EXPECT_GT(static_cast<unsigned>(hdr_copy.extLen), 0U);
    }
}

/// Table-driven: verify a known IQ byte pattern survives serialization for
/// inline and chaining paths across DL/UL. Each case differs only in buffer
/// layout, direction, and chaining flag — all produce the same "IQ bytes
/// appear in serialized output" assertion.
TEST(CPlaneMessage, Ext11IqRoundTripTableDriven) {
    struct Case final {
        std::string_view description;
        oran_pkt_dir direction;
        bool chaining_enabled; //!< Caller-side dynamic-BFW chaining flag
        bool chaining_layout;  //!< true: buffer stride = iq_size+3 (exp+beamId+IQ)
    };
    static constexpr std::array CASES = {
            Case{"DL_Inline_NoChaining", DIRECTION_DOWNLINK, false, false},
            Case{"DL_Chaining_AttachExternal", DIRECTION_DOWNLINK, true, true},
            Case{"UL_Inline_NoChaining", DIRECTION_UPLINK, false, false},
            Case{"UL_Chaining_AttachExternal", DIRECTION_UPLINK, true, true},
    };

    constexpr std::uint8_t IQ_SIZE = 8;
    static constexpr std::array<std::uint8_t, IQ_SIZE> PATTERN = {
            0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE};

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        // Build the source buffer for the appropriate stride.
        const auto stride =
                static_cast<std::size_t>(tc.chaining_layout ? IQ_SIZE + 3 : IQ_SIZE + 1);
        std::vector<std::uint8_t> host_bfws(stride, 0);
        host_bfws.at(0) = 7; // exponent
        const std::size_t iq_start = tc.chaining_layout ? 3 : 1;
        std::copy(
                PATTERN.begin(),
                PATTERN.end(),
                host_bfws.begin() + static_cast<std::ptrdiff_t>(iq_start));

        DynSourceParams src_params{
                .host_bfws = host_bfws.data(),
                .num_prbs = 1,
                .num_prgs = 1,
                .prg_size = 1,
                .bfw_iq_size = IQ_SIZE,
        };
        if (tc.chaining_layout) {
            src_params.device_bfws = host_bfws.data();
        }
        const auto source = make_dynamic_source(src_params);
        std::array<DynamicBfwSource, 1> sources = {source};

        CPlaneFixture fixture(ORAN_CMSG_SECTION_TYPE_1, 1, true, tc.direction);
        auto &[ctx, slot_data, msg_info, sections] = fixture;

        setup_dynamic_ext11_section(
                sections[0], {.num_prbc = 1, .prg_size = 1, .bfw_iq_size = IQ_SIZE, .num_prgs = 1});

        const auto result = call_prepare(fixture, 1500, sources, tc.chaining_enabled);
        ASSERT_TRUE(result.has_value()) << result.error().message();

        EXPECT_TRUE(contains_bytes(buf_span(ctx.test_buffers[0]), PATTERN));
    }
}

TEST(CPlaneMessage, Ext11StaticMultiBundleUsesBundleBeamWeights) {
    aerial::oran::BfwStore store;
    store.register_cells(
            1,
            aerial::oran::BfwConfig{
                    .static_beam_id_start = 1,
                    .static_beam_id_end = 10,
                    .send_once_per_beam = true});
    ASSERT_FALSE(store.store_dbt_config(0, aerial::oran::test::make_test_dbt_config(2, 4, 1)));

    CPlaneFixture fixture;
    auto &ctx = fixture.ctx;
    auto sections = fixture.sections;

    sections[0].sect_1.startPrbc = 0;
    sections[0].sect_1.numPrbc = 48;
    aerial::oran::BeamMapping bm{};
    bm[0] = 1;
    const auto bfw_result =
            aerial::oran::populate_static_bfw_ext11(store, 0, 0x01, bm, sections[0], 48, 24);
    ASSERT_TRUE(bfw_result.has_value());
    EXPECT_EQ(*bfw_result, aerial::oran::StaticBfwResult::Ext11Populated);

    const auto result = call_prepare(fixture, 1500, {}, false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(*result, 1);

    const auto beam1_weights = store.get_weights(0, 1);
    const auto beam2_weights = store.get_weights(0, 2);
    ASSERT_TRUE(beam1_weights.has_value());
    ASSERT_TRUE(beam2_weights.has_value());
    ASSERT_FALSE(std::ranges::equal(*beam1_weights, *beam2_weights))
            << "test DBT must give different payloads per bundle beam";
    EXPECT_TRUE(contains_bytes(buf_span(ctx.test_buffers[0]), *beam1_weights));
    EXPECT_TRUE(contains_bytes(buf_span(ctx.test_buffers[0]), *beam2_weights));
}

TEST(CPlaneMessage, Ext11StaticWidebandPrgTilingReusesBeamId) {
    constexpr std::uint8_t IQ_SIZE = 32;
    constexpr std::uint16_t WIDE_BAND_PRBS = 273;
    constexpr std::uint16_t BEAM_ID = 601;

    CPlaneFixture fixture;
    auto &ctx = fixture.ctx;
    auto sections = fixture.sections;

    const Ext11TestConfig cfg{
            .static_bfw = true,
            .num_prb_bundles = 2,
            .num_bund_prb = 255,
            .prg_size = WIDE_BAND_PRBS,
            .bfw_iq_size = IQ_SIZE,
            .bfw_iq_bitwidth = 16,
            .num_prbc = WIDE_BAND_PRBS,
            .beam_id = BEAM_ID,
    };
    auto ext11_data = setup_ext11_section(sections[0], cfg);

    const auto result = call_prepare(fixture, 9000, ext11_data.sources(), false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_EQ(*result, 1);

    const auto *sect_ptr = read_section_hdr(ctx.test_buffers[0]);
    EXPECT_EQ(sect_ptr->numPrbc.get(), 0U) << "Full-carrier span encodes numPrbc=0 on wire";

    const oran_cmsg_sect_ext_type_11 hdr_copy = *read_ext11_hdr(ctx.test_buffers[0]);
    EXPECT_EQ(static_cast<unsigned>(hdr_copy.numBundPrb), 255U);

    EXPECT_EQ(read_static_bundle_beam_id(ctx.test_buffers[0], 0, IQ_SIZE), BEAM_ID);
    EXPECT_EQ(read_static_bundle_beam_id(ctx.test_buffers[0], 1, IQ_SIZE), BEAM_ID)
            << "Wideband PRG tiles into two bundles that reuse the same beam ID";
}

[[nodiscard]] std::uint16_t read_dynamic_bundle_beam_id(
        const aerial::oran::VecBuf &buf,
        const std::uint16_t bundle_idx,
        const std::uint8_t iq_size) {
    static constexpr auto BUNDLE_HDR =
            sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bfp_compressed_bundle_hdr);
    const auto offset = ext_offset_in_packet() + BfwExt11Wire::HEADER_SIZE +
                        static_cast<std::size_t>(bundle_idx) * (BUNDLE_HDR + iq_size);
    const auto *bundle = aerial::oran::data_at_offset<
            oran_cmsg_sect_ext_type_11_disableBFWs_0_bfp_compressed_bundle_hdr>(buf, offset);
    return bundle->beamId.get();
}

[[nodiscard]] std::uint16_t
read_disabled_bundle_beam_id(const aerial::oran::VecBuf &buf, const std::uint16_t bundle_idx) {
    static constexpr auto HDR = BfwExt11Wire::HEADER_SIZE - 1;
    static constexpr auto BUNDLE = sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_1_bundle);
    const auto offset =
            ext_offset_in_packet() + HDR + static_cast<std::size_t>(bundle_idx) * BUNDLE;
    const auto *bundle =
            aerial::oran::data_at_offset<oran_cmsg_sect_ext_type_11_disableBFWs_1_bundle>(
                    buf, offset);
    return bundle->beamId.get();
}

TEST(CPlaneMessage, Ext11DynamicWidebandPrgTilingReusesBeamId) {
    constexpr std::uint8_t IQ_SIZE = 9;
    constexpr std::uint16_t WIDE_BAND_PRBS = 273;
    constexpr std::uint16_t BEAM_ID = 16802;

    CPlaneFixture fixture;
    auto &ctx = fixture.ctx;
    auto sections = fixture.sections;

    const std::size_t stride =
            IQ_SIZE + sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bfp_compressed_bundle_hdr);
    std::vector<std::uint8_t> host_bfws(stride, 0x5A);
    host_bfws.front() = 4;
    host_bfws.at(1) = static_cast<std::uint8_t>(BEAM_ID >> 8U);
    host_bfws.at(2) = static_cast<std::uint8_t>(BEAM_ID & 0xFFU);

    const auto source = make_dynamic_source({
            .host_bfws = host_bfws.data(),
            .num_prbs = WIDE_BAND_PRBS,
            .num_prgs = 1,
            .prg_size = WIDE_BAND_PRBS,
            .bfw_iq_size = IQ_SIZE,
    });
    std::array<DynamicBfwSource, 1> sources = {source};

    setup_dynamic_ext11_section(
            sections[0],
            {.num_prbc = WIDE_BAND_PRBS,
             .prg_size = WIDE_BAND_PRBS,
             .bfw_iq_size = IQ_SIZE,
             .num_prgs = 1,
             .bundle_beam_id = BEAM_ID});

    const auto result = call_prepare(fixture, 9000, sources, true);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(*result, 2);

    EXPECT_EQ(read_section_hdr(ctx.test_buffers[0])->startPrbc.get(), 0U);
    EXPECT_EQ(read_section_hdr(ctx.test_buffers[0])->numPrbc.get(), 255U);
    EXPECT_EQ(read_section_hdr(ctx.test_buffers[1])->startPrbc.get(), 255U);
    EXPECT_EQ(read_section_hdr(ctx.test_buffers[1])->numPrbc.get(), 18U);

    const oran_cmsg_sect_ext_type_11 first_hdr = *read_ext11_hdr(ctx.test_buffers[0]);
    const oran_cmsg_sect_ext_type_11 second_hdr = *read_ext11_hdr(ctx.test_buffers[1]);
    EXPECT_EQ(static_cast<unsigned>(first_hdr.numBundPrb), 255U);
    EXPECT_EQ(static_cast<unsigned>(second_hdr.numBundPrb), 18U);
    EXPECT_EQ(first_hdr.disableBFWs.get(), 0U);
    EXPECT_EQ(second_hdr.disableBFWs.get(), 0U);
    EXPECT_EQ(read_dynamic_bundle_beam_id(ctx.test_buffers[0], 0, IQ_SIZE), BEAM_ID);
    EXPECT_EQ(read_dynamic_bundle_beam_id(ctx.test_buffers[1], 0, IQ_SIZE), BEAM_ID)
            << "Legacy behavior repeats source PRG 0 in the 18-PRB section";
}

TEST(CPlaneMessage, Ext11DynamicTwoWidePrgsKeepOwnBundle) {
    // prg_size 256 with two PRGs used to take the same path as one 273-PRB
    // PRG: each tile chained PRG 0, so PRG 1 never went out. Bundle i is PRG i.
    constexpr std::uint8_t IQ_SIZE = 9;
    constexpr std::uint16_t PRG_SIZE = 256;
    constexpr std::uint16_t FIRST_BEAM = 1001;
    constexpr std::uint16_t SECOND_BEAM = 2002;

    CPlaneFixture fixture;
    auto &ctx = fixture.ctx;
    auto sections = fixture.sections;

    const std::size_t stride =
            IQ_SIZE + sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bfp_compressed_bundle_hdr);
    std::vector<std::uint8_t> host_bfws(stride * 2, 0x5A);
    host_bfws.at(0) = 4;
    host_bfws.at(1) = static_cast<std::uint8_t>(FIRST_BEAM >> 8U);
    host_bfws.at(2) = static_cast<std::uint8_t>(FIRST_BEAM & 0xFFU);
    host_bfws.at(stride) = 4;
    host_bfws.at(stride + 1) = static_cast<std::uint8_t>(SECOND_BEAM >> 8U);
    host_bfws.at(stride + 2) = static_cast<std::uint8_t>(SECOND_BEAM & 0xFFU);

    const auto source = make_dynamic_source({
            .host_bfws = host_bfws.data(),
            .num_prbs = PRG_SIZE * 2,
            .num_prgs = 2,
            .prg_size = PRG_SIZE,
            .bfw_iq_size = IQ_SIZE,
    });
    std::array<DynamicBfwSource, 1> sources = {source};

    setup_dynamic_ext11_section(
            sections[0],
            {.num_prbc = 255,
             .prg_size = PRG_SIZE,
             .bfw_iq_size = IQ_SIZE,
             .num_prgs = 2,
             .bundle_beam_id = FIRST_BEAM});

    const auto result = call_prepare(fixture, 9000, sources, true);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(*result, 1);

    EXPECT_EQ(read_dynamic_bundle_beam_id(ctx.test_buffers[0], 0, IQ_SIZE), FIRST_BEAM);
    EXPECT_EQ(read_dynamic_bundle_beam_id(ctx.test_buffers[0], 1, IQ_SIZE), SECOND_BEAM)
            << "PRG 1 must not be replaced by another copy of PRG 0";
}

TEST(CPlaneMessage, Ext11DynamicWidebandDisableBfwsReusesBeamId) {
    constexpr std::uint16_t WIDE_BAND_PRBS = 273;
    constexpr std::uint16_t BEAM_ID = 16802;

    CPlaneFixture fixture;
    auto &ctx = fixture.ctx;
    auto sections = fixture.sections;

    setup_dynamic_ext11_section(
            sections[0],
            {.num_prbc = WIDE_BAND_PRBS,
             .prg_size = WIDE_BAND_PRBS,
             .bfw_iq_size = 9,
             .num_prgs = 1,
             .bundle_beam_id = BEAM_ID});
    sections[0].bfw_port_info.at(0).disable_bfws = true;

    const auto result = call_prepare(fixture, 9000, {}, false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(*result, 2);

    EXPECT_EQ(read_section_hdr(ctx.test_buffers[0])->startPrbc.get(), 0U);
    EXPECT_EQ(read_section_hdr(ctx.test_buffers[0])->numPrbc.get(), 255U);
    EXPECT_EQ(read_section_hdr(ctx.test_buffers[1])->startPrbc.get(), 255U);
    EXPECT_EQ(read_section_hdr(ctx.test_buffers[1])->numPrbc.get(), 18U);

    const oran_cmsg_sect_ext_type_11 first_hdr = *read_ext11_hdr(ctx.test_buffers[0]);
    const oran_cmsg_sect_ext_type_11 second_hdr = *read_ext11_hdr(ctx.test_buffers[1]);
    EXPECT_EQ(static_cast<unsigned>(first_hdr.numBundPrb), 255U);
    EXPECT_EQ(static_cast<unsigned>(second_hdr.numBundPrb), 18U);
    EXPECT_NE(first_hdr.disableBFWs.get(), 0U);
    EXPECT_NE(second_hdr.disableBFWs.get(), 0U);
    EXPECT_EQ(read_disabled_bundle_beam_id(ctx.test_buffers[0], 0), BEAM_ID);
    EXPECT_EQ(read_disabled_bundle_beam_id(ctx.test_buffers[1], 0), BEAM_ID)
            << "disableBFWs=1 repeats source PRG 0 in the 18-PRB section";
}

TEST(CPlaneMessage, Ext11FragmentationTableDriven) {
    struct Case final {
        std::string_view description;
        bool disable_bfws{};
        bool static_bfw{};
        bool has_ext5{};
        std::uint16_t num_bundles{};
        std::uint8_t num_bund_prb{};
        std::uint16_t prg_size{};
        std::uint8_t bfw_iq_size{};
        std::uint16_t mtu{};
        std::size_t buffer_count{aerial::oran::test::NUM_TEST_BUFFERS};
        std::optional<aerial::oran::OranErrc> expected_error = std::nullopt;
        std::uint8_t expected_num_packets{};
        std::array<std::uint16_t, 6> expected_num_prbc{};
        std::uint16_t expected_total_prbs{};
    };
    // expected_num_prbc lists the section's numPrbc for each emitted packet
    // in order; unused entries are zero.
    static constexpr std::array CASES = {
            // Dynamic BFP bundle size is 19B. MTU=87 leaves room for both
            // bundles because the final ext11 length is 44B and needs no
            // padding. The old n-1 padding rule split this case unnecessarily.
            Case{.description = "DynamicBFP_TightFitTwoBundles",
                 .num_bundles = 2,
                 .num_bund_prb = 2,
                 .prg_size = 2,
                 .bfw_iq_size = 16,
                 .mtu = 87,
                 .expected_num_packets = 1,
                 .expected_num_prbc = {4, 0, 0, 0, 0, 0},
                 .expected_total_prbs = 4},
            // Dynamic BFP bundle size is 19B. MTU=105 leaves room for three
            // bundles only if padding is computed from n-1 bundles; the real
            // ext11 length after three bundles needs one byte of padding, so
            // the serializer must split 2+1 bundles instead of overfilling.
            Case{.description = "DynamicBFP_PostAddPaddingBoundary",
                 .num_bundles = 3,
                 .num_bund_prb = 2,
                 .prg_size = 2,
                 .bfw_iq_size = 16,
                 .mtu = 105,
                 .expected_num_packets = 2,
                 .expected_num_prbc = {4, 2, 0, 0, 0, 0},
                 .expected_total_prbs = 6},
            // disableBFWs: bundle_size=2 (beamId only), ext11_hdr=5.
            // MTU=55 leaves room for three bundles plus one byte of tail
            // padding in pkt0; pkt1 carries the trailing bundle.
            Case{.description = "DisabledBFWsFragmentation",
                 .disable_bfws = true,
                 .num_bundles = 4,
                 .num_bund_prb = 3,
                 .prg_size = 3,
                 .mtu = 55,
                 .expected_num_packets = 2,
                 .expected_num_prbc = {9, 3, 0, 0, 0, 0},
                 .expected_total_prbs = 12},
            Case{.description = "DisabledBFWs_NoFragment_AllBundlesOnePacket",
                 .disable_bfws = true,
                 .num_bundles = 4,
                 .num_bund_prb = 3,
                 .prg_size = 3,
                 .bfw_iq_size = 16,
                 .mtu = 1500,
                 .expected_num_packets = 1,
                 .expected_num_prbc = {12, 0, 0, 0, 0, 0},
                 .expected_total_prbs = 12},
            Case{.description = "StaticBFW_SingleBundle_NoFrag",
                 .static_bfw = true,
                 .num_bundles = 1,
                 .num_bund_prb = 24,
                 .prg_size = 24,
                 .bfw_iq_size = 32,
                 .mtu = 1500,
                 .expected_num_packets = 1,
                 .expected_num_prbc = {24, 0, 0, 0, 0, 0},
                 .expected_total_prbs = 24},
            // Same dimensions as BFPFragmentation but only one output buffer:
            // prepare should fail with InsufficientBuffers rather than
            // indexing past the buffer span.
            Case{.description = "DynamicBFP_Fragmentation_UndersizedBuffers",
                 .num_bundles = 3,
                 .num_bund_prb = 2,
                 .prg_size = 2,
                 .bfw_iq_size = 16,
                 .mtu = 105,
                 .buffer_count = 1,
                 .expected_error = aerial::oran::OranErrc::InsufficientBuffers,
                 .expected_total_prbs = 6},
            // MTU=78 → pkt_section_info_room=44. Without ext5,
            // section(8)+ext11_hdr(6)+bundle(19)=33 fits. With ext5 added,
            // section(8)+ext5(12)+ext11_hdr(6)+bundle(19)=45 does not fit in
            // room=44. The fresh-packet minimum must account for ext5
            // overhead or the validator will accept an MTU that leaks into
            // a next-packet orphan ext11 fragment.
            Case{.description = "Ext5Ext11_MinMtuRejects",
                 .has_ext5 = true,
                 .num_bundles = 2,
                 .num_bund_prb = 2,
                 .prg_size = 2,
                 .bfw_iq_size = 16,
                 .mtu = 78,
                 .expected_error = aerial::oran::OranErrc::MtuTooSmallForExt11,
                 .expected_total_prbs = 4},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        CPlaneFixture fixture;
        auto &[ctx, slot_data, msg_info, sections] = fixture;

        const Ext11TestConfig cfg{
                .disable_bfws = tc.disable_bfws,
                .static_bfw = tc.static_bfw,
                .num_prb_bundles = tc.num_bundles,
                .num_bund_prb = tc.num_bund_prb,
                .prg_size = tc.prg_size,
                .bfw_iq_size = tc.bfw_iq_size,
                .num_prbc = tc.expected_total_prbs,
        };
        auto ext11_data = setup_ext11_section(sections[0], cfg);

        if (tc.has_ext5) {
            sections[0].ext_mask |= SectionExtMask::Ext5;
            sections[0].ext5_hdr.extType = ORAN_CMSG_SECTION_EXT_TYPE_5;
            sections[0].ext5_hdr.ef = 1;
            sections[0].ext5_wire.populate(aerial::oran::ModCompSectionParams{
                    .re_mask = 0x0FFF, .scale_offset = 0, .csf = 0});
        }

        const aerial::oran::BfwSerializeContext bfw{
                .sources = ext11_data.sources(), .chaining_enabled = false};
        auto buffers = std::span<aerial::oran::VecBuf>{ctx.test_buffers}.first(tc.buffer_count);
        const auto result = aerial::oran::prepare_cplane_message(
                msg_info, sections, ctx.flow, ctx.peer, buffers, tc.mtu, bfw);

        if (tc.expected_error.has_value()) {
            ASSERT_FALSE(result.has_value());
            EXPECT_EQ(result.error(), aerial::oran::make_error_code(*tc.expected_error));
            continue;
        }

        ASSERT_TRUE(result.has_value()) << result.error().message();
        const auto packet_count = *result;

        ASSERT_EQ(packet_count, tc.expected_num_packets);

        std::uint16_t total_prbs = 0;
        for (std::uint16_t pkt = 0; pkt < packet_count; ++pkt) {
            EXPECT_GT(ctx.test_buffers.at(pkt).size(), 0);
            EXPECT_LE(ctx.test_buffers.at(pkt).size(), tc.mtu);

            const auto *section_ptr = read_section_hdr(ctx.test_buffers.at(pkt));
            EXPECT_EQ(section_ptr->ef.get(), 1U);
            if (tc.disable_bfws) {
                const oran_cmsg_sect_ext_type_11 hdr_copy =
                        *read_ext11_hdr(ctx.test_buffers.at(pkt));
                EXPECT_NE(hdr_copy.disableBFWs.get(), 0U);
            }

            const std::uint16_t prbs_in_packet =
                    (section_ptr->numPrbc.get() == 0)
                            ? 273
                            : static_cast<std::uint16_t>(section_ptr->numPrbc.get());
            EXPECT_EQ(prbs_in_packet, tc.expected_num_prbc.at(pkt));
            total_prbs = static_cast<std::uint16_t>(total_prbs + prbs_in_packet);
        }
        EXPECT_EQ(total_prbs, tc.expected_total_prbs);
    }
}

TEST(CPlaneMessage, ExtensionType11SingleBundleEdgeCase) {
    CPlaneFixture fixture;
    auto &[ctx, slot_data, msg_info, sections] = fixture;

    const Ext11TestConfig cfg{
            .num_prb_bundles = 2,
            .num_bund_prb = 2,
            .prg_size = 2,
            .bfw_iq_size = 16,
            .num_prbc = 4,
    };
    auto ext11_data = setup_ext11_section(sections[0], cfg);

    const std::size_t section_header_size =
            aerial::oran::get_cmsg_section_size(ORAN_CMSG_SECTION_TYPE_1).value();
    const std::size_t ext11_hdr_size = BfwExt11Wire::HEADER_SIZE;
    const std::size_t bundle_size =
            sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bfp_compressed_bundle_hdr) +
            cfg.bfw_iq_size;
    const auto full_ext11_size =
            static_cast<std::uint32_t>(ext11_hdr_size + (bundle_size * cfg.num_prb_bundles));
    const auto full_padding = oran_cmsg_se11_disableBFWs_0_padding_bytes(full_ext11_size);
    const auto two_bundle_fit_mtu = static_cast<std::uint16_t>(
            section_offset_in_packet() + section_header_size + full_ext11_size + full_padding);
    const auto tight_mtu = static_cast<std::uint16_t>(two_bundle_fit_mtu - 1);

    const auto result = call_prepare(fixture, tight_mtu, ext11_data.sources(), false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_EQ(*result, 2) << "Should fragment into exactly 2 packets";
    for (std::uint16_t pkt = 0; pkt < *result; ++pkt) {
        EXPECT_LE(ctx.test_buffers.at(pkt).size(), tight_mtu)
                << "Packet " << pkt << " should fit in MTU";
    }
}

TEST(CPlaneMessage, Ext11PerPortDisableBfwsPatching) {
    CPlaneFixture fixture;
    auto &[ctx, slot_data, msg_info, sections] = fixture;

    setup_dynamic_ext11_section(
            sections[0],
            {.num_prbc = 24,
             .prg_size = 12,
             .bfw_iq_size = 18,
             .num_prgs = 2,
             .bundle_beam_id = 42});
    // Override: port has disableBFWs=1 — serializer must patch wire on stack.
    sections[0].bfw_port_info.at(0).disable_bfws = true;

    const auto result = call_prepare(fixture, 1500, std::span<const DynamicBfwSource>{}, false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_EQ(*result, 1);

    const oran_cmsg_sect_ext_type_11 hdr_copy = *read_ext11_hdr(ctx.test_buffers[0]);
    EXPECT_NE(hdr_copy.disableBFWs.get(), 0U);

    EXPECT_LT(ctx.test_buffers[0].size(), 200);
}

TEST(CPlaneMessage, Ext5ToExt11Chaining) {
    CPlaneFixture fixture;
    auto &[ctx, slot_data, msg_info, sections] = fixture;

    auto &section = sections[0];
    section.ext_mask |= SectionExtMask::Ext5;
    section.ext5_hdr.extType = ORAN_CMSG_SECTION_EXT_TYPE_5;
    section.ext5_hdr.ef = 1;
    section.ext5_wire.populate(
            aerial::oran::ModCompSectionParams{.re_mask = 0xFFF, .scale_offset = 0, .csf = 0});

    constexpr std::uint8_t IQ_SIZE = 16;
    const auto stride = IQ_SIZE + 1;
    std::vector<std::uint8_t> host_bfws(2 * stride, 0x42);
    host_bfws.at(0) = 7;
    host_bfws.at(stride) = 8;

    const auto source = make_dynamic_source({
            .host_bfws = host_bfws.data(),
            .num_prbs = 4,
            .num_prgs = 2,
            .prg_size = 2,
            .bfw_iq_size = IQ_SIZE,
            .bfw_iq_bitwidth = 14,
    });
    std::array<DynamicBfwSource, 1> sources = {source};

    setup_dynamic_ext11_section(
            section,
            {.num_prbc = 4,
             .prg_size = 2,
             .bfw_iq_size = IQ_SIZE,
             .num_prgs = 2,
             .bfw_iq_bitwidth = 14});

    const auto result = call_prepare(fixture, 1500, sources, false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_EQ(*result, 1);

    EXPECT_EQ(read_section_hdr(ctx.test_buffers[0])->ef.get(), 1U);

    const auto *ext5_hdr = aerial::oran::data_at_offset<oran_cmsg_ext_hdr>(
            ctx.test_buffers[0], ext_offset_in_packet());
    EXPECT_EQ(ext5_hdr->extType.get(), ORAN_CMSG_SECTION_EXT_TYPE_5);
    EXPECT_EQ(ext5_hdr->ef.get(), 1U);

    const auto ext11_offset = ext_offset_in_packet() + sizeof(oran_cmsg_ext_hdr) +
                              aerial::oran::ModCompExt5Wire::SIZE;
    const auto *ext11_hdr =
            aerial::oran::data_at_offset<oran_cmsg_ext_hdr>(ctx.test_buffers[0], ext11_offset);
    EXPECT_EQ(ext11_hdr->extType.get(), ORAN_CMSG_SECTION_EXT_TYPE_11);
    EXPECT_EQ(ext11_hdr->ef.get(), 0U);
}

TEST(CPlaneMessage, Ext11FragmentationPrbContinuity) {
    CPlaneFixture fixture;
    auto &[ctx, slot_data, msg_info, sections] = fixture;

    const Ext11TestConfig cfg{
            .num_prb_bundles = 4,
            .num_bund_prb = 3,
            .prg_size = 3,
            .bfw_iq_size = 16,
            .num_prbc = 12,
    };
    auto ext11_data = setup_ext11_section(sections[0], cfg);

    constexpr std::uint16_t TIGHT_MTU = 124;
    const auto result = call_prepare(fixture, TIGHT_MTU, ext11_data.sources(), false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto packet_count = *result;
    ASSERT_GT(packet_count, 1) << "Expected fragmentation";

    std::uint16_t expected_start = 0;
    std::uint16_t total_prbs = 0;
    for (std::uint16_t pkt = 0; pkt < packet_count; ++pkt) {
        SCOPED_TRACE(pkt);
        const auto *sect_ptr = read_section_hdr(ctx.test_buffers.at(pkt));

        const auto start = static_cast<std::uint16_t>(sect_ptr->startPrbc.get());
        const auto num = static_cast<std::uint16_t>(sect_ptr->numPrbc.get());

        EXPECT_EQ(start, expected_start) << "Continuation startPrbc mismatch";
        EXPECT_GT(num, 0) << "numPrbc must be non-zero";
        EXPECT_EQ(num % cfg.num_bund_prb, 0);

        const auto *ext11 = read_ext11_hdr(ctx.test_buffers.at(pkt));
        const auto ext_len_words = static_cast<std::uint16_t>(
                ((ext11->extLen & 0xFF00U) >> 8U) | ((ext11->extLen & 0x00FFU) << 8U));
        const auto ext_len_bytes = static_cast<std::size_t>(ext_len_words) << 2U;
        EXPECT_LE(ext_offset_in_packet() + ext_len_bytes, ctx.test_buffers.at(pkt).size())
                << "SE11 extLen runs past the packet";

        expected_start = static_cast<std::uint16_t>(expected_start + num);
        total_prbs = static_cast<std::uint16_t>(total_prbs + num);
    }
    EXPECT_EQ(total_prbs, cfg.num_prbc);
}

/// Table-driven: verify the dynamic-BFW serializer reads from the correct
/// buffer offset for (a) multi-layer sources and (b) split-PDSCH continuation
/// fragments. Each case tags PRG bytes with a distinctive pattern (0xA0 | prg)
/// so the test can assert which PRGs made it into the wire.
TEST(CPlaneMessage, Ext11BufferOffsetTableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t section_start_prbc{}; //!< Wire startPrbc (0 = fresh; 24 = split continuation)
        std::uint16_t section_num_prbc{};
        std::uint16_t source_num_prgs{};  //!< PRGs in host_bfws
        std::uint16_t section_num_prgs{}; //!< PRGs emitted in this section
        std::uint16_t prg_size{};
        std::uint8_t num_layers{1};      //!< 1 = single-layer, 2 = multi-layer
        std::uint8_t layer_under_test{}; //!< bfw_port_info.at(0).layer_index
        // Expected: these PRG patterns must be present in the output...
        std::array<std::uint8_t, 2> present_prgs{};
        std::uint8_t num_present{};
        // ...and these must NOT be present.
        std::uint8_t absent_prg{};
        std::uint8_t num_absent{};
    };
    static constexpr std::array CASES = {
            Case{
                    .description = "MultiLayer_Layer0_ReadsBothPRGs",
                    .section_start_prbc = 0,
                    .section_num_prbc = 24,
                    .source_num_prgs = 2,
                    .section_num_prgs = 2,
                    .prg_size = 12,
                    .num_layers = 2,
                    .layer_under_test = 0,
                    .present_prgs = {0, 1},
                    .num_present = 2,
            },
            Case{
                    // start_prbc=24, prg_size=12 → offset 2, so bundles 0-1
                    // read source PRGs 2-3, not 0-1.
                    .description = "SplitPdsch_Continuation_Offset2",
                    .section_start_prbc = 24,
                    .section_num_prbc = 24,
                    .source_num_prgs = 4,
                    .section_num_prgs = 2,
                    .prg_size = 12,
                    .num_layers = 1,
                    .layer_under_test = 0,
                    .present_prgs = {2, 3},
                    .num_present = 2,
                    .absent_prg = 0,
                    .num_absent = 1,
            },
            Case{
                    // Continuation start_prbc inside a wide source PRG uses
                    // floor offset (PRG 0), not PRG alignment.
                    .description = "WidePrg_Continuation_FloorOffset0",
                    .section_start_prbc = 255,
                    .section_num_prbc = 7,
                    .source_num_prgs = 1,
                    .section_num_prgs = 1,
                    .prg_size = 262,
                    .num_layers = 1,
                    .layer_under_test = 0,
                    .present_prgs = {0, 0},
                    .num_present = 1,
            },
    };

    constexpr std::uint8_t IQ_SIZE = 4;
    constexpr std::size_t STRIDE = IQ_SIZE + 1;

    auto prg_pattern = [](std::uint8_t prg) {
        return static_cast<std::uint8_t>(0xA0U | static_cast<unsigned>(prg));
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        // Fill the host buffer with a unique pattern per (layer, prg).
        std::vector<std::uint8_t> host_bfws(
                static_cast<std::size_t>(tc.num_layers) * tc.source_num_prgs * STRIDE, 0);
        for (std::uint8_t layer = 0; layer < tc.num_layers; ++layer) {
            for (std::uint16_t prg = 0; prg < tc.source_num_prgs; ++prg) {
                const auto offset =
                        ((static_cast<std::size_t>(layer) * tc.source_num_prgs) + prg) * STRIDE;
                auto prg_span = std::span{host_bfws}.subspan(offset, STRIDE);
                prg_span.front() = static_cast<std::uint8_t>((layer * 10) + prg); // exponent
                std::fill_n(
                        prg_span.subspan(1).begin(),
                        IQ_SIZE,
                        prg_pattern(static_cast<std::uint8_t>(prg)));
            }
        }

        auto source = make_dynamic_source({
                .host_bfws = host_bfws.data(),
                .num_prbs = static_cast<std::uint16_t>(tc.source_num_prgs * tc.prg_size),
                .num_prgs = tc.source_num_prgs,
                .prg_size = tc.prg_size,
                .bfw_iq_size = IQ_SIZE,
                .num_antenna_ports = tc.num_layers,
        });
        if (tc.num_layers == 2) {
            const std::array<std::uint8_t, 2> layers = {0, 1};
            source.layer_order = LayerOrder(layers);
        }
        std::array<DynamicBfwSource, 1> sources = {source};

        CPlaneFixture fixture;
        auto &[ctx, slot_data, msg_info, sections] = fixture;
        setup_dynamic_ext11_section(
                sections[0],
                {.start_prbc = tc.section_start_prbc,
                 .num_prbc = tc.section_num_prbc,
                 .prg_size = tc.prg_size,
                 .bfw_iq_size = IQ_SIZE,
                 .num_prgs = tc.section_num_prgs});
        sections[0].bfw_port_info.at(0).layer_index = tc.layer_under_test;

        const auto result = call_prepare(fixture, 1500, sources, false);
        ASSERT_TRUE(result.has_value()) << result.error().message();

        const auto buffer = buf_span(ctx.test_buffers[0]);
        for (std::uint8_t i = 0; i < tc.num_present; ++i) {
            const std::array<std::uint8_t, IQ_SIZE> expected = {
                    prg_pattern(tc.present_prgs.at(i)),
                    prg_pattern(tc.present_prgs.at(i)),
                    prg_pattern(tc.present_prgs.at(i)),
                    prg_pattern(tc.present_prgs.at(i)),
            };
            EXPECT_TRUE(contains_bytes(buffer, expected))
                    << "PRG " << static_cast<int>(tc.present_prgs.at(i)) << " pattern missing";
        }
        if (tc.num_absent > 0) {
            const std::array<std::uint8_t, IQ_SIZE> unwanted = {
                    prg_pattern(tc.absent_prg),
                    prg_pattern(tc.absent_prg),
                    prg_pattern(tc.absent_prg),
                    prg_pattern(tc.absent_prg),
            };
            EXPECT_FALSE(contains_bytes(buffer, unwanted))
                    << "PRG " << static_cast<int>(tc.absent_prg)
                    << " pattern found where it shouldn't be";
        }
    }
}

TEST(CPlaneMessage, CountPacketsExt11TableDriven) {
    struct Case final {
        std::string_view description;
        bool disable_bfws{};
        bool static_bfw{};
        std::uint8_t num_sections{1};
        std::uint16_t num_bundles{};
        std::uint8_t num_bund_prb{};
        std::uint8_t bfw_iq_size{};
        std::uint16_t mtu{};
        oran_pkt_dir direction{DIRECTION_DOWNLINK};
        bool chaining_enabled{};
        std::size_t expect_packets{};
        std::size_t expect_chain_mbufs{};
    };
    // Each chained dynamic-BFW section consumes one chain mbuf for the
    // bundle extbuf attach, plus one more if padding is needed. The SDK
    // packet-boundary rule forces one extra packet per boundary crossed.
    // Non-chained sections report 0 chain mbufs.
    static constexpr std::array CASES = {
            Case{.description = "DynamicBFP_FullExt11Fits_NoFragShortcut",
                 .num_bundles = 4,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 16,
                 .mtu = 1500,
                 .expect_packets = 1},
            // MTU=150 → room=116. Section(8)+ext11_hdr(6)+1 bundle(35) fits.
            // 2 bundles/packet * 4 packets = 8 bundles (padding pushes the 3rd
            // bundle over each packet).
            Case{.description = "DynamicBFP_Frag_NoChaining",
                 .num_bundles = 8,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 32,
                 .mtu = 150,
                 .expect_packets = 4},
            Case{.description = "DynamicBFP_PostAddPaddingBoundary",
                 .num_bundles = 3,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 16,
                 .mtu = 105,
                 .expect_packets = 2},
            // 4 bundles × 19B = 76; ext11_hdr(6)+76=82; padding(82 mod 4)=2 → 1
            // extbuf mbuf + 1 padding mbuf = 2 chain mbufs.
            Case{.description = "DynamicBFP_NoFrag_WithChaining_SingleSection",
                 .num_bundles = 4,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 16,
                 .mtu = 1500,
                 .chaining_enabled = true,
                 .expect_packets = 1,
                 .expect_chain_mbufs = 2},
            // 2 bundles × 19B = 38; ext11_hdr(6)+38=44; padding=0 → 1 mbuf per
            // section × 2 sections = 2 chain mbufs. Packet-boundary rule adds
            // a second packet for section 1.
            Case{.description = "DynamicBFP_TwoSections_DlChaining",
                 .num_sections = 2,
                 .num_bundles = 2,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 16,
                 .mtu = 1500,
                 .chaining_enabled = true,
                 .expect_packets = 2,
                 .expect_chain_mbufs = 2},
            Case{.description = "DynamicBFP_TwoSections_UlChaining",
                 .num_sections = 2,
                 .num_bundles = 2,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 16,
                 .mtu = 1500,
                 .direction = DIRECTION_UPLINK,
                 .chaining_enabled = true,
                 .expect_packets = 2,
                 .expect_chain_mbufs = 2},
            // disableBFWs port takes the inline, non-chained emit path, so
            // count reports zero chain mbufs for this AP even though chaining
            // is enabled at the slot level.
            Case{.description = "DisabledBFWs_NoFrag",
                 .disable_bfws = true,
                 .num_bundles = 4,
                 .num_bund_prb = 2,
                 .mtu = 1500,
                 .chaining_enabled = true,
                 .expect_packets = 1,
                 .expect_chain_mbufs = 0},
            Case{.description = "StaticBFW_NoFrag",
                 .static_bfw = true,
                 .num_bundles = 1,
                 .num_bund_prb = 24,
                 .bfw_iq_size = 32,
                 .mtu = 1500,
                 .chaining_enabled = true, // ignored for static
                 .expect_packets = 1},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        CPlaneFixture fixture(ORAN_CMSG_SECTION_TYPE_1, tc.num_sections, true, tc.direction);
        auto &[ctx, slot_data, msg_info, sections] = fixture;

        const Ext11TestConfig cfg{
                .disable_bfws = tc.disable_bfws,
                .static_bfw = tc.static_bfw,
                .num_prb_bundles = tc.num_bundles,
                .num_bund_prb = tc.num_bund_prb,
                .prg_size = tc.static_bfw
                                    ? static_cast<std::uint16_t>(tc.num_bundles * tc.num_bund_prb)
                                    : static_cast<std::uint16_t>(tc.num_bund_prb),
                .bfw_iq_size = tc.bfw_iq_size,
                .num_prbc = static_cast<std::uint16_t>(tc.num_bundles * tc.num_bund_prb),
        };
        std::vector<Ext11TestData> per_section_data;
        per_section_data.reserve(sections.size());
        for (auto &section : sections) {
            per_section_data.push_back(setup_ext11_section(section, cfg));
        }
        slot_data.bfw.chaining_enabled = tc.chaining_enabled;

        const auto count_result = aerial::oran::count_cplane_packets(slot_data, tc.mtu);
        ASSERT_TRUE(count_result.has_value()) << count_result.error().message();

        EXPECT_EQ(count_result->num_packets, tc.expect_packets);
        EXPECT_EQ(count_result->num_chain_mbufs, tc.expect_chain_mbufs);
    }
}

TEST(CPlaneMessage, CountMatchesPrepareExt11) {
    struct Case final {
        std::string_view description;
        std::uint8_t num_sections{1};
        bool disable_bfws{};
        std::uint16_t num_bundles{};
        std::uint8_t num_bund_prb{};
        std::uint8_t bfw_iq_size{};
        std::uint16_t mtu{};
        bool chaining_enabled{};
        std::optional<std::uint16_t> expected_packets = std::nullopt;
    };
    // MTU rule (SDK reference): section + ext11_hdr + ONE bundle must fit in
    // a fresh packet. Remaining bundles fragment across packets.
    static constexpr std::array CASES = {
            Case{.description = "FitsInOne",
                 .num_bundles = 2,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 16,
                 .mtu = 1500},
            // SDK-style fragmentation: 8 bundles × (3+32)=35 bytes. MTU=150
            // gives room=116. Section(8) + ext11_hdr(6) + 1 bundle(35) = 49
            // fits; all 8 bundles (8 + 6 + 280 = 294) does not — the
            // serializer must fragment and count must agree.
            Case{.description = "SdkStyleFragmentation",
                 .num_bundles = 8,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 32,
                 .mtu = 150},
            Case{.description = "PostAddPaddingBoundary",
                 .num_bundles = 3,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 16,
                 .mtu = 105,
                 .expected_packets = 2},
            Case{.description = "ManySmallBundles",
                 .num_bundles = 16,
                 .num_bund_prb = 1,
                 .bfw_iq_size = 8,
                 .mtu = 300},
            Case{.description = "FullExt11FitsOnlyInFreshPacket",
                 .num_sections = 2,
                 .num_bundles = 2,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 16,
                 .mtu = 130,
                 .expected_packets = 2},
            // Two sections, all APs disabled-BFW, chaining_enabled=true. The
            // shared wire says dynamic BFW but each AP's effective layout is
            // inline — the chaining boundary rule must NOT fire between the two
            // sections, and count/prepare must both emit a single packet.
            Case{.description = "DisabledBfwsTwoSectionsChaining_NoBoundary",
                 .num_sections = 2,
                 .disable_bfws = true,
                 .num_bundles = 4,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 16,
                 .mtu = 1500,
                 .chaining_enabled = true,
                 .expected_packets = 1},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        CPlaneFixture fixture(ORAN_CMSG_SECTION_TYPE_1, tc.num_sections, true);
        auto &[ctx, slot_data, msg_info, sections] = fixture;

        const Ext11TestConfig cfg{
                .num_prb_bundles = tc.num_bundles,
                .num_bund_prb = tc.num_bund_prb,
                .prg_size = tc.num_bund_prb,
                .bfw_iq_size = tc.bfw_iq_size,
                .num_prbc = static_cast<std::uint16_t>(tc.num_bundles * tc.num_bund_prb),
        };
        std::vector<Ext11TestData> per_section_data;
        per_section_data.reserve(sections.size());
        for (auto &section : sections) {
            per_section_data.push_back(setup_ext11_section(section, cfg));
            section.bfw_port_info.at(0).disable_bfws = tc.disable_bfws;
        }
        slot_data.bfw.chaining_enabled = tc.chaining_enabled;

        const auto count_result = aerial::oran::count_cplane_packets(slot_data, tc.mtu);
        ASSERT_TRUE(count_result.has_value()) << count_result.error().message();

        const auto prepare_result = call_prepare(
                fixture, tc.mtu, per_section_data.front().sources(), tc.chaining_enabled);
        ASSERT_TRUE(prepare_result.has_value()) << prepare_result.error().message();

        EXPECT_EQ(count_result->num_packets, *prepare_result);
        EXPECT_EQ(count_result->num_chain_mbufs, 0U);
        if (tc.expected_packets.has_value()) {
            EXPECT_EQ(*prepare_result, *tc.expected_packets);
        }
    }
}

// A preceding section fills the packet so one wide tile still fits and both
// tiles together do not. Count and prepare must both keep tile 0 here and
// open one new packet for the 18-PRB remainder.
TEST(CPlaneMessage, CountMatchesPrepareWideDynamicAfterPrecedingSection) {
    constexpr std::uint8_t WIDE_IQ = 9;
    constexpr std::uint16_t WIDE_PRBS = 273;
    constexpr std::uint16_t MTU = 120;

    CPlaneFixture fixture(ORAN_CMSG_SECTION_TYPE_1, 2, true);
    auto &[ctx, slot_data, msg_info, sections] = fixture;

    const Ext11TestConfig lead{
            .num_prb_bundles = 2,
            .num_bund_prb = 2,
            .prg_size = 2,
            .bfw_iq_size = 16,
            .num_prbc = 4,
    };
    auto lead_data = setup_ext11_section(sections[0], lead);

    const std::size_t wide_stride =
            WIDE_IQ + sizeof(oran_cmsg_sect_ext_type_11_disableBFWs_0_bfp_compressed_bundle_hdr);
    std::vector<std::uint8_t> wide_bfws(wide_stride, 0x5A);
    wide_bfws.front() = 4;
    const auto wide_source = make_dynamic_source({
            .host_bfws = wide_bfws.data(),
            .num_prbs = WIDE_PRBS,
            .num_prgs = 1,
            .prg_size = WIDE_PRBS,
            .bfw_iq_size = WIDE_IQ,
    });
    setup_dynamic_ext11_section(
            sections[1],
            {.start_prbc = 100,
             .num_prbc = WIDE_PRBS,
             .prg_size = WIDE_PRBS,
             .bfw_iq_size = WIDE_IQ,
             .num_prgs = 1,
             .bundle_beam_id = 16802});
    sections[1].ext11_wire.bfw_source_index = 1;

    ASSERT_TRUE(lead_data.source.has_value());
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access) ASSERT_TRUE above guards this
    std::array<DynamicBfwSource, 2> sources = {*lead_data.source, wide_source};
    slot_data.bfw.chaining_enabled = false;

    const auto count_result = aerial::oran::count_cplane_packets(slot_data, MTU);
    ASSERT_TRUE(count_result.has_value()) << count_result.error().message();

    const auto prepare_result = call_prepare(
            msg_info, sections, ctx, MTU, std::span<const DynamicBfwSource>{sources}, false);
    ASSERT_TRUE(prepare_result.has_value()) << prepare_result.error().message();
    EXPECT_EQ(count_result->num_packets, *prepare_result);
    EXPECT_EQ(*prepare_result, 2U);
}

TEST(CPlaneMessage, PerPortDynamicSourceModeUsesApSpecificInlineSource) {
    std::vector<std::uint8_t> source0_storage;
    std::vector<std::uint8_t> source1_storage;
    const auto make_one_prg_source = [](std::vector<std::uint8_t> &storage,
                                        const std::uint8_t exponent,
                                        const std::uint8_t iq_byte) {
        storage.assign(17, iq_byte);
        storage.front() = exponent;
        return make_dynamic_source(DynSourceParams{
                .host_bfws = storage.data(),
                .start_prb = 0,
                .num_prbs = 2,
                .num_prgs = 1,
                .prg_size = 2,
                .bfw_iq_size = 16,
                .bfw_iq_bitwidth = 9,
                .num_antenna_ports = 1});
    };

    auto source0 = make_one_prg_source(source0_storage, 0x0A, 0xA5);
    auto source1 = make_one_prg_source(source1_storage, 0x0B, 0xB6);
    std::array<DynamicBfwSource, 2> sources = {source0, source1};

    struct Case final {
        std::string_view description;
        std::uint64_t port_mask{};
        std::uint8_t expected_iq_byte{};
        std::uint8_t unexpected_iq_byte{};
    };
    static constexpr std::array CASES = {
            Case{.description = "Port0UsesSource0",
                 .port_mask = 0x01,
                 .expected_iq_byte = 0xA5,
                 .unexpected_iq_byte = 0xB6},
            Case{.description = "Port1UsesSource1",
                 .port_mask = 0x02,
                 .expected_iq_byte = 0xB6,
                 .unexpected_iq_byte = 0xA5},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        CPlaneFixture fixture;
        auto &msg_info = fixture.msg_info;
        auto sections = fixture.sections;
        TestContext ctx(static_cast<std::uint8_t>(std::countr_zero(tc.port_mask)));

        setup_dynamic_ext11_section(
                sections[0],
                {.num_prbc = 2,
                 .prg_size = 2,
                 .bfw_iq_size = 16,
                 .num_prgs = 1,
                 .bundle_beam_id = 40});
        msg_info.port_mask = tc.port_mask;
        sections[0].dynamic_bfw_source_mode = DynamicBfwSourceMode::PerPort;
        sections[0].ext11_wire.bfw_source_index = 0;
        sections[0].beam_mapping.at(0) = 0;
        sections[0].beam_mapping.at(1) = 1;
        sections[0].bfw_port_info.at(1) = sections[0].bfw_port_info.at(0);
        sections[0].bfw_port_info.at(1).bundle_beam_id = 80;

        const auto result = call_prepare(
                msg_info,
                sections,
                ctx,
                1500,
                std::span<const DynamicBfwSource>{sources},
                /*chaining_enabled=*/false);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(*result, 1U);

        const std::vector<std::uint8_t> expected_iq(16, tc.expected_iq_byte);
        const std::vector<std::uint8_t> unexpected_iq(16, tc.unexpected_iq_byte);
        EXPECT_TRUE(contains_bytes(
                buf_span(ctx.test_buffers[0]), std::span<const std::uint8_t>{expected_iq}));
        EXPECT_FALSE(contains_bytes(
                buf_span(ctx.test_buffers[0]), std::span<const std::uint8_t>{unexpected_iq}));
    }
}

TEST(CPlaneMessage, PerPortDynamicSourceModeDoesNotPatchBeamIdFromBeamMapping) {
    {
        SCOPED_TRACE("per_port_dynamic_source_indexes_are_not_beam_ids");
        CPlaneFixture fixture(ORAN_CMSG_SECTION_TYPE_1, 1, false);
        auto &ctx = fixture.ctx;
        auto &msg_info = fixture.msg_info;
        auto sections = fixture.sections;

        msg_info.port_mask = 0x01;
        sections[0].dynamic_bfw_source_mode = DynamicBfwSourceMode::PerPort;
        sections[0].beam_mapping.at(0) = 5;
        sections[0].sect_1.beamId = 0x7FFF;

        const auto result = call_prepare(fixture, 1500, std::span<const DynamicBfwSource>{}, false);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(*result, 1U);

        const auto *sect_ptr = read_section_hdr(ctx.test_buffers[0]);
        EXPECT_EQ(sect_ptr->beamId.get(), 0x7FFF);
    }

    {
        SCOPED_TRACE("ordinary_beam_mapping_still_patches_beam_id");
        CPlaneFixture fixture(ORAN_CMSG_SECTION_TYPE_1, 1, false);
        auto &ctx = fixture.ctx;
        auto &msg_info = fixture.msg_info;
        auto sections = fixture.sections;

        msg_info.port_mask = 0x01;
        sections[0].dynamic_bfw_source_mode = DynamicBfwSourceMode::None;
        sections[0].beam_mapping.at(0) = 1234;
        sections[0].sect_1.beamId = 0x7FFF;

        const auto result = call_prepare(fixture, 1500, std::span<const DynamicBfwSource>{}, false);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(*result, 1U);

        const auto *sect_ptr = read_section_hdr(ctx.test_buffers[0]);
        EXPECT_EQ(sect_ptr->beamId.get(), 1234U);
    }
}

/// When the wire is static BFW but the per-port info says "disable BFWs",
/// the serializer suppresses ext11 emission for that port and writes the
/// predefined beam ID directly into the section header with ef=0.
TEST(CPlaneMessage, Ext11StaticFallbackToBeamId) {
    CPlaneFixture fixture;
    auto &[ctx, slot_data, msg_info, sections] = fixture;

    constexpr std::uint16_t EXPECTED_BEAM_ID = 321;
    auto ext11_data = setup_ext11_section(
            sections[0],
            Ext11TestConfig{
                    .static_bfw = true,
                    .num_prb_bundles = 1,
                    .num_bund_prb = 24,
                    .prg_size = 24,
                    .bfw_iq_size = 16,
                    .num_prbc = 24,
                    .beam_id = EXPECTED_BEAM_ID,
            });
    // Beam fallback: port says "disable BFWs" → serializer suppresses ext11
    // and plants the predefined beam ID (from beam_mapping[ap_idx]) directly
    // in the section header.
    sections[0].bfw_port_info.at(0).disable_bfws = true;
    sections[0].beam_mapping.at(0) = EXPECTED_BEAM_ID;

    const auto result =
            call_prepare(fixture, 1500, ext11_data.sources(), /*chaining_enabled=*/false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(*result, 1U);

    const auto *sect_ptr = read_section_hdr(ctx.test_buffers[0]);
    EXPECT_EQ(sect_ptr->ef.get(), 0U);
    EXPECT_EQ(sect_ptr->beamId.get(), EXPECTED_BEAM_ID);
}

/// ext5-only fragmentation goes through `process_ext5_direct`, a distinct
/// serializer helper from the ext11 paths. Two sections each carrying an ext5
/// header at a tight MTU force cross-section fragmentation so the second
/// section starts in a new packet.
TEST(CPlaneMessage, Ext5OnlyFragmentation) {
    CPlaneFixture fixture(ORAN_CMSG_SECTION_TYPE_1, 2, true);
    auto &[ctx, slot_data, msg_info, sections] = fixture;

    for (auto &section : sections) {
        section.ext_mask |= SectionExtMask::Ext5;
        section.sect_1.ef = 1;
        section.ext5_hdr.extType = ORAN_CMSG_SECTION_EXT_TYPE_5;
        section.ext5_hdr.ef = 0;
        section.ext5_wire.populate(
                aerial::oran::ModCompSectionParams{.re_mask = 0x0FFF, .scale_offset = 0, .csf = 0});
    }
    msg_info.section_ext_mask = SectionExtMask::Ext5;

    // MTU=64 → room=30. section(8)+ext5(12)=20 fits; but two sections+two ext5s
    // (40) do not → the second section must start a new packet.
    constexpr std::uint16_t SMALL_MTU = 64;
    const auto result = call_prepare(
            msg_info, sections, ctx, SMALL_MTU, std::span<const DynamicBfwSource>{}, false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(*result, 2);

    for (std::uint16_t pkt = 0; pkt < *result; ++pkt) {
        const auto &buf = ctx.test_buffers.at(pkt);
        EXPECT_LE(buf.size(), SMALL_MTU);
        const auto *sect_ptr = read_section_hdr(buf);
        EXPECT_EQ(sect_ptr->ef.get(), 1U);
        const auto *ext_hdr =
                aerial::oran::data_at_offset<oran_cmsg_ext_hdr>(buf, ext_offset_in_packet());
        EXPECT_EQ(ext_hdr->extType.get(), ORAN_CMSG_SECTION_EXT_TYPE_5);
    }
}

// ------------------------------------------------------------------------
// DPDK-backed serializer tests for ext11 chaining (real MBuf, not VecBuf).
// Uses a dedicated mempool so the mbuf chain topology produced by the
// serializer's attach_external / attach_padding calls is observable via
// rte_mbuf::nb_segs and the head's next-pointer chain.
// ------------------------------------------------------------------------

class CPlaneMessageMbufTest : public ::testing::Test {
protected:
    void SetUp() override {
        mempool_ = rte_pktmbuf_pool_create(
                "cplane_ext11_test_pool",
                /*n=*/64,
                /*cache_size=*/0,
                /*priv_size=*/sizeof(rte_mbuf_ext_shared_info),
                /*data_room_size=*/2048,
                SOCKET_ID_ANY);
        ASSERT_NE(mempool_, nullptr) << "Failed to create mempool";
    }

    void TearDown() override {
        if (mempool_ != nullptr) {
            rte_mempool_free(mempool_);
            mempool_ = nullptr;
        }
    }

    [[nodiscard]] rte_mbuf *alloc_mbuf() const {
        auto *mbuf = rte_pktmbuf_alloc(mempool_);
        EXPECT_NE(mbuf, nullptr);
        return mbuf;
    }

    /// Allocate `head_count` heads plus an over-provisioned chain pool and
    /// partition the pool via `assign_chain_pools`.
    void alloc_heads_and_pool(
            std::size_t head_count,
            std::vector<rte_mbuf *> &raw_heads,
            std::vector<rte_mbuf *> &chain_pool,
            std::vector<aerial::oran::MBuf> &head_bufs) {
        constexpr std::size_t MAX = aerial::oran::MAX_CHAIN_MBUFS_PER_PACKET;
        raw_heads.resize(head_count);
        chain_pool.resize(head_count * MAX);
        for (auto *&p : raw_heads) {
            p = alloc_mbuf();
        }
        for (auto *&p : chain_pool) {
            p = alloc_mbuf();
        }
        head_bufs.reserve(head_count);
        for (auto *p : raw_heads) {
            head_bufs.emplace_back(p);
        }
        aerial::oran::assign_chain_pools(std::span{head_bufs}, std::span{chain_pool});
    }

    /// Free unattached chain-pool slots first (using per-head ->next walks),
    /// then bulk-free the heads (which releases attached tails via DPDK).
    static void free_heads_and_pool(
            const std::vector<rte_mbuf *> &raw_heads, const std::vector<rte_mbuf *> &chain_pool) {
        constexpr std::size_t MAX = aerial::oran::MAX_CHAIN_MBUFS_PER_PACKET;
        for (std::size_t i = 0; i < raw_heads.size(); ++i) {
            std::size_t attached = 0;
            for (const auto *cur = (raw_heads[i] != nullptr) ? raw_heads[i]->next : nullptr;
                 cur != nullptr;
                 cur = cur->next) {
                ++attached;
            }
            for (std::size_t k = attached; k < MAX; ++k) {
                rte_pktmbuf_free(chain_pool.at((i * MAX) + k));
            }
        }
        for (auto *p : raw_heads) {
            rte_pktmbuf_free(p);
        }
    }

    rte_mempool *mempool_{};
};

namespace {

struct ChainingSectionParams final {
    std::uint16_t num_bundles{};
    std::uint8_t iq_size{};
    std::uint16_t num_bund_prb{};
    std::uint16_t section_start_prbc{};
    /// Defaults to `num_bundles * num_bund_prb`; override for clamp tests
    /// where the section covers fewer PRBs than the dynamic source buffer.
    std::optional<std::uint16_t> section_num_prbc = std::nullopt;
};

/// Build a single chained dynamic-BFW section with `num_bundles ×
/// chaining_stride` bytes. `params.section_num_prbc`, when set, overrides the
/// section's `sect_1.numPrbc` while the dynamic source buffer is still sized
/// for all `num_bundles` PRGs.
void make_chaining_section(
        aerial::oran::OranCPlaneSectionInfo &section,
        const ChainingSectionParams &params,
        std::vector<std::uint8_t> &bfw_storage,
        DynamicBfwSource &source_storage) {
    const auto chaining_stride = static_cast<std::size_t>(params.iq_size) + 3;
    bfw_storage.assign(params.num_bundles * chaining_stride, 0x5A);
    for (std::uint16_t i = 0; i < params.num_bundles; ++i) {
        bfw_storage.at(i * chaining_stride) = static_cast<std::uint8_t>(7 + i);
    }

    source_storage = make_dynamic_source({
            .host_bfws = bfw_storage.data(),
            .device_bfws = bfw_storage.data(),
            .num_prbs = static_cast<std::uint16_t>(params.num_bundles * params.num_bund_prb),
            .num_prgs = params.num_bundles,
            .prg_size = params.num_bund_prb,
            .bfw_iq_size = params.iq_size,
    });

    const auto section_num_prbc = params.section_num_prbc.value_or(
            static_cast<std::uint16_t>(params.num_bundles * params.num_bund_prb));
    setup_dynamic_ext11_section(
            section,
            {.start_prbc = params.section_start_prbc,
             .num_prbc = section_num_prbc,
             .prg_size = params.num_bund_prb,
             .bfw_iq_size = params.iq_size,
             .num_prgs = params.num_bundles});
}

/// Build the chained BFW storage and `DynamicBfwSource` in one step, returning
/// a `ChainingSource` that keeps the backing buffer and the source together.
[[nodiscard]] ChainingSource make_chaining_source(
        aerial::oran::OranCPlaneSectionInfo &section, const ChainingSectionParams &params) {
    ChainingSource out;
    make_chaining_section(section, params, out.bfw_storage, out.source);
    return out;
}

} // namespace

/// Table-driven: assert head `data_len` and total `pkt_len` split for DL
/// dynamic-BFW chaining. Covers no-padding, padding, and trailing-numPrbc
/// clamp cases; replaces the previous two standalone chaining fixture tests.
TEST_F(CPlaneMessageMbufTest, Ext11ChainingSegmentsTableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t num_bundles{};
        std::uint8_t iq_size{};
        std::uint16_t num_bund_prb{};
        std::uint16_t section_start_prbc{};
        std::uint16_t section_num_prbc{};
        std::uint16_t expected_head_inline_len{};
        std::uint16_t expected_chain_len{};
        std::uint16_t expected_padding{};
        std::uint16_t expected_pkt_len{};
        std::uint16_t expected_nb_segs{};
        std::uint16_t expected_section_num_prbc{};
    };
    // `expected_head_inline_len` = PacketHeaderTemplate + sect1_common_hdr +
    // sect1 + ext11 wire header (6). Chaining stride = iq_size + 3.
    static constexpr std::array CASES = {
            Case{.description = "NoPadding_OneChainSegment",
                 .num_bundles = 2,
                 .iq_size = 16,
                 .num_bund_prb = 2,
                 .section_num_prbc = 4,
                 .expected_head_inline_len = 48,
                 .expected_chain_len = 38,
                 .expected_padding = 0,
                 .expected_pkt_len = 86,
                 .expected_nb_segs = 2,
                 .expected_section_num_prbc = 4},
            Case{.description = "Padding_TwoChainSegments",
                 .num_bundles = 4,
                 .iq_size = 16,
                 .num_bund_prb = 2,
                 .section_num_prbc = 8,
                 .expected_head_inline_len = 48,
                 .expected_chain_len = 76,
                 .expected_padding = 2,
                 .expected_pkt_len = 126,
                 .expected_nb_segs = 3,
                 .expected_section_num_prbc = 8},
            Case{.description = "ClampsTrailingNumPrbc",
                 .num_bundles = 3,
                 .iq_size = 16,
                 .num_bund_prb = 4,
                 .section_num_prbc = 10,
                 .expected_head_inline_len = 48,
                 .expected_chain_len = 57,
                 .expected_padding = 1,
                 .expected_pkt_len = 106,
                 .expected_nb_segs = 3,
                 .expected_section_num_prbc = 10},
            Case{.description = "WidePrgContinuationUsesSameSourceBundle",
                 .num_bundles = 1,
                 .iq_size = 16,
                 .num_bund_prb = 262,
                 .section_start_prbc = 255,
                 .section_num_prbc = 7,
                 .expected_head_inline_len = 48,
                 .expected_chain_len = 19,
                 .expected_padding = 3,
                 .expected_pkt_len = 70,
                 .expected_nb_segs = 3,
                 .expected_section_num_prbc = 7},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        CPlaneFixture fixture;
        auto &[ctx, slot_data, msg_info, sections] = fixture;

        auto src = make_chaining_source(
                sections[0],
                {.num_bundles = tc.num_bundles,
                 .iq_size = tc.iq_size,
                 .num_bund_prb = tc.num_bund_prb,
                 .section_start_prbc = tc.section_start_prbc,
                 .section_num_prbc = tc.section_num_prbc});

        auto *raw_head = alloc_mbuf();
        std::array<rte_mbuf *, 2> chain_pool_storage = {alloc_mbuf(), alloc_mbuf()};
        const auto chain_slots = static_cast<std::size_t>(tc.expected_padding > 0 ? 2 : 1);
        aerial::oran::MBuf head_buf{raw_head};
        head_buf.init_chain_pool(chain_pool_storage.data(), chain_slots);

        // Must fire on every exit (including ASSERT failure returning from
        // the test function). Count attached tails so we only free the
        // unattached pool slots — rte_pktmbuf_free(raw_head) walks ->next
        // and releases the tails already chained in.
        auto mbuf_cleanup = gsl_lite::finally([raw_head, &chain_pool_storage] {
            std::size_t attached = 0;
            for (const auto *cur = raw_head->next; cur != nullptr; cur = cur->next) {
                ++attached;
            }
            for (std::size_t k = attached; k < chain_pool_storage.size(); ++k) {
                rte_pktmbuf_free(chain_pool_storage.at(k));
            }
            rte_pktmbuf_free(raw_head);
        });

        const aerial::oran::BfwSerializeContext bfw_ctx{
                .sources = src.sources(), .chaining_enabled = true};
        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::MBuf>{&head_buf, 1},
                1500,
                bfw_ctx);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        EXPECT_EQ(*result, 1U);

        EXPECT_EQ(raw_head->data_len, tc.expected_head_inline_len);
        EXPECT_EQ(raw_head->pkt_len, tc.expected_pkt_len);
        EXPECT_EQ(raw_head->nb_segs, tc.expected_nb_segs);

        ASSERT_NE(raw_head->next, nullptr);
        EXPECT_EQ(raw_head->next->data_len, tc.expected_chain_len);
        if (tc.expected_padding > 0) {
            ASSERT_NE(raw_head->next->next, nullptr);
            EXPECT_EQ(raw_head->next->next->data_len, tc.expected_padding);
            EXPECT_EQ(raw_head->next->next->next, nullptr);
        } else {
            EXPECT_EQ(raw_head->next->next, nullptr);
        }

        const auto *patched_sect = read_section_hdr_from_mbuf(raw_head);
        EXPECT_EQ(patched_sect->numPrbc.get(), tc.expected_section_num_prbc);
    }

    {
        SCOPED_TRACE("PerPortSourcesUseApSpecificChainedBuffer");

        CPlaneFixture fixture;
        auto &msg_info = fixture.msg_info;
        auto sections = fixture.sections;

        auto src0 = make_chaining_source(
                sections[0],
                {.num_bundles = 2, .iq_size = 16, .num_bund_prb = 2, .section_num_prbc = 4});
        auto src1 = src0;
        src1.bfw_storage.assign(src1.bfw_storage.size(), 0xB0);
        src1.bfw_storage.at(0) = 0xB1;
        src1.source.host_bfws = src1.bfw_storage.data();
        src1.source.device_bfws = src1.bfw_storage.data();

        std::ranges::fill(src0.bfw_storage, 0xA0);
        src0.bfw_storage.at(0) = 0xA1;
        src0.source.host_bfws = src0.bfw_storage.data();
        src0.source.device_bfws = src0.bfw_storage.data();

        std::array<DynamicBfwSource, 2> sources = {src0.source, src1.source};

        msg_info.port_mask = 0x01;
        sections[0].dynamic_bfw_source_mode = DynamicBfwSourceMode::PerPort;
        sections[0].beam_mapping.at(0) = 0;
        sections[0].beam_mapping.at(1) = 1;
        sections[0].bfw_port_info.at(1) = sections[0].bfw_port_info.at(0);

        std::vector<rte_mbuf *> raw_heads;
        std::vector<rte_mbuf *> chain_pool;
        std::vector<aerial::oran::MBuf> head_bufs;
        alloc_heads_and_pool(2, raw_heads, chain_pool, head_bufs);
        auto mbuf_cleanup = gsl_lite::finally(
                [&raw_heads, &chain_pool] { free_heads_and_pool(raw_heads, chain_pool); });
        const auto chain_data = [](const rte_mbuf *m) {
            // NOLINTBEGIN(cppcoreguidelines-pro-type-cstyle-cast,cppcoreguidelines-pro-bounds-pointer-arithmetic)
            return rte_pktmbuf_mtod(m, const std::uint8_t *);
            // NOLINTEND(cppcoreguidelines-pro-type-cstyle-cast,cppcoreguidelines-pro-bounds-pointer-arithmetic)
        };

        const aerial::oran::BfwSerializeContext bfw_ctx{
                .sources = std::span<const DynamicBfwSource>{sources}, .chaining_enabled = true};

        TestContext port0_ctx(0);
        auto port0_info = msg_info;
        port0_info.port_mask = 0x01;
        const auto result0 = aerial::oran::prepare_cplane_message(
                port0_info,
                sections,
                port0_ctx.flow,
                port0_ctx.peer,
                std::span<aerial::oran::MBuf>{head_bufs}.first(1),
                1500,
                bfw_ctx);
        ASSERT_TRUE(result0.has_value()) << result0.error().message();
        ASSERT_EQ(*result0, 1U);
        ASSERT_NE(raw_heads[0]->next, nullptr);
        const auto *chain0 = chain_data(raw_heads[0]->next);
        EXPECT_EQ(*chain0, 0xA1);

        TestContext port1_ctx(1);
        auto port1_info = msg_info;
        port1_info.port_mask = 0x02;
        const auto result1 = aerial::oran::prepare_cplane_message(
                port1_info,
                sections,
                port1_ctx.flow,
                port1_ctx.peer,
                std::span<aerial::oran::MBuf>{head_bufs}.subspan(1, 1),
                1500,
                bfw_ctx);
        ASSERT_TRUE(result1.has_value()) << result1.error().message();
        ASSERT_EQ(*result1, 1U);
        ASSERT_NE(raw_heads[1]->next, nullptr);
        const auto *chain1 = chain_data(raw_heads[1]->next);
        EXPECT_EQ(*chain1, 0xB1);
    }
}

/// Tight-MTU regression: prepare must size ext11 from the per-port effective
/// wire (disabled-BFWs patched, or static fallback that emits no ext11 for a
/// predefined-beam port), not from the shared BFW-enabled layout. With a
/// shared-layout validator both rows reject with `MtuTooSmallForExt11`.
TEST(CPlaneMessage, Ext11PerPortDisableBfwsTightMtuTableDriven) {
    struct Case final {
        std::string_view description;
        bool static_bfw{};
        std::uint16_t num_bundles{};
        std::uint8_t num_bund_prb{};
        std::uint8_t bfw_iq_size{};
        std::uint16_t mtu{};
        std::uint16_t beam_id{};
        bool expect_ext11_header{};
        bool expect_disable_bfws_patch{};
    };
    // Row 1: shared wire is BFW-enabled dynamic; port has disableBFWs=1.
    //   Enabled layout minimum (section 8 + ext11_hdr 6 + bundle 19 + pad 3) = 36
    //   Disabled layout minimum (section 8 + ext11_hdr 5 + bundle 2  + pad 1) = 16
    //   MTU=69 → room = 35 < 36 (shared rejects) but >= 16 (effective accepts).
    //
    // Row 2: shared wire is static; port has disableBFWs=1 → serializer falls
    //   back to direct beamId with `ef = 0` and emits no ext11 for that AP.
    //   Static ext11 minimum (section 8 + ext11_hdr 6 + bundle 18 + pad 0) = 32
    //   Fallback minimum: just the section header = 8
    //   MTU=50 → room = 16 >= 8 (accepts fallback), < 32 (would reject static).
    static constexpr std::array CASES = {
            Case{.description = "DynamicDisableBfws_TightMtuUsesEffectiveMin",
                 .num_bundles = 2,
                 .num_bund_prb = 2,
                 .bfw_iq_size = 16,
                 .mtu = 69,
                 .beam_id = 0,
                 .expect_ext11_header = true,
                 .expect_disable_bfws_patch = true},
            Case{.description = "StaticFallbackDisableBfws_TightMtuSkipsExt11",
                 .static_bfw = true,
                 .num_bundles = 1,
                 .num_bund_prb = 24,
                 .bfw_iq_size = 16,
                 .mtu = 50,
                 .beam_id = 321,
                 .expect_ext11_header = false,
                 .expect_disable_bfws_patch = false},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        CPlaneFixture fixture;
        auto &[ctx, slot_data, msg_info, sections] = fixture;

        const Ext11TestConfig cfg{
                .static_bfw = tc.static_bfw,
                .num_prb_bundles = tc.num_bundles,
                .num_bund_prb = tc.num_bund_prb,
                .prg_size = tc.static_bfw
                                    ? static_cast<std::uint16_t>(tc.num_bundles * tc.num_bund_prb)
                                    : static_cast<std::uint16_t>(tc.num_bund_prb),
                .bfw_iq_size = tc.bfw_iq_size,
                .num_prbc = static_cast<std::uint16_t>(tc.num_bundles * tc.num_bund_prb),
                .beam_id = tc.beam_id,
        };
        auto ext11_data = setup_ext11_section(sections[0], cfg);
        // Per-port disable: for dynamic, patches the wire header on stack; for
        // static, triggers the beam-id fallback that suppresses ext11.
        sections[0].bfw_port_info.at(0).disable_bfws = true;
        if (!tc.expect_ext11_header) {
            sections[0].beam_mapping.at(0) = tc.beam_id;
        }

        const auto result = call_prepare(fixture, tc.mtu, ext11_data.sources(), false);
        ASSERT_TRUE(result.has_value()) << "prepare failed: " << result.error().message();
        ASSERT_EQ(*result, 1U);

        EXPECT_LE(ctx.test_buffers[0].size(), tc.mtu);

        const auto *sect_ptr = read_section_hdr(ctx.test_buffers[0]);
        if (tc.expect_ext11_header) {
            EXPECT_EQ(sect_ptr->ef.get(), 1U);
            const oran_cmsg_sect_ext_type_11 hdr_copy = *read_ext11_hdr(ctx.test_buffers[0]);
            EXPECT_EQ(static_cast<bool>(hdr_copy.disableBFWs.get()), tc.expect_disable_bfws_patch);
        } else {
            EXPECT_EQ(sect_ptr->ef.get(), 0U);
            EXPECT_EQ(sect_ptr->beamId.get(), tc.beam_id);
        }

        // Count must be per-port aware: it must succeed and be an upper bound
        // on prepare for both rows. A shared-wire-only counter would reject
        // the static-fallback row and under-predict the dynamic-disabled row.
        slot_data.bfw.chaining_enabled = false;
        const auto count_result = aerial::oran::count_cplane_packets(slot_data, tc.mtu);
        ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
        EXPECT_GE(count_result->num_packets, *result);
    }
}

/// Mixed-port count propagation: when one AP in `port_mask` fits the tight
/// MTU (via per-port disableBFWs) but another AP needs the shared BFW-enabled
/// layout that doesn't fit, `count_cplane_packets` must surface the failure
/// instead of silently returning the succeeding AP's count — otherwise the
/// fronthaul would allocate, then `generate_dl_packets` would fail on the
/// unfittable port.
TEST(CPlaneMessage, CountMixedPortMaskPropagatesPerApError) {
    struct Case final {
        std::string_view description;
        bool port0_disable_bfws{};
        bool port1_disable_bfws{};
        std::optional<aerial::oran::OranErrc> expected_error;
    };
    // Shared wire uses the BFW-enabled dynamic layout (bundle_size=19,
    // ext11_hdr=6, needs room ≥ 36 after section header). Disabled layout
    // needs only room ≥ 8. MTU=69 → room=35 — disabled fits, enabled doesn't.
    static constexpr std::array CASES = {
            Case{.description = "BothDisabled_Succeeds",
                 .port0_disable_bfws = true,
                 .port1_disable_bfws = true,
                 .expected_error = std::nullopt},
            Case{.description = "MixedPorts_EnabledApRejects",
                 .port0_disable_bfws = true,
                 .port1_disable_bfws = false,
                 .expected_error = aerial::oran::OranErrc::MtuTooSmallForExt11},
            Case{.description = "BothEnabled_Rejects",
                 .port0_disable_bfws = false,
                 .port1_disable_bfws = false,
                 .expected_error = aerial::oran::OranErrc::MtuTooSmallForExt11},
    };

    constexpr std::uint16_t TIGHT_MTU = 69;

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        CPlaneFixture fixture;
        auto &[ctx, slot_data, msg_info, sections] = fixture;

        const Ext11TestConfig cfg{
                .num_prb_bundles = 2,
                .num_bund_prb = 2,
                .prg_size = 2,
                .bfw_iq_size = 16,
                .num_prbc = 4,
        };
        auto ext11_data = setup_ext11_section(sections[0], cfg);

        // Activate two antenna ports and configure per-port disableBFWs for
        // each; setup_ext11_section only touches port 0, so port 1 needs
        // explicit field population to match its per-port policy.
        msg_info.port_mask = 0b11U;
        sections[0].bfw_port_info.at(0).disable_bfws = tc.port0_disable_bfws;
        sections[0].bfw_port_info.at(1) = sections[0].bfw_port_info.at(0);
        sections[0].bfw_port_info.at(1).disable_bfws = tc.port1_disable_bfws;

        const auto count_result = aerial::oran::count_cplane_packets(slot_data, TIGHT_MTU);
        if (tc.expected_error.has_value()) {
            ASSERT_FALSE(count_result.has_value())
                    << "count must surface the unfittable AP's error";
            EXPECT_EQ(count_result.error(), aerial::oran::make_error_code(*tc.expected_error));
        } else {
            ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
            EXPECT_GE(count_result->num_packets, 1U);
        }
    }
}

/// Chained dynamic BFW must fragment by MTU: every emitted head must
/// satisfy `pkt_len <= mtu`, `data_len` excludes chain bytes, and `startPrbc`
/// advances across fragments with the final `numPrbc` clamped.
TEST_F(CPlaneMessageMbufTest, Ext11ChainingFragmentsAcrossMtuTableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t num_bundles{};
        std::uint8_t iq_size{};
        std::uint8_t num_bund_prb{};
        std::uint16_t section_start_prbc{};
        std::optional<std::uint16_t> section_num_prbc = std::nullopt;
        std::uint16_t mtu{};
        std::uint16_t expected_packets{};
        std::uint16_t expected_chain_mbufs{};
        std::uint16_t expected_head_inline_len{};
        std::uint16_t expected_total_prbs{};
        std::uint16_t expected_final_num_prbc{};
    };
    // FragmentsAcrossMtu row: iq_size=16 → chaining stride = 19; ext11_hdr = 6.
    //   MTU=80 → head_used = 34 (pkt hdr) + 8 (sect) + 6 (ext11) = 48.
    //            chain room = 80 - 48 = 32. Largest N with bundle_size=19:
    //            2*19 = 38 > 32, so N = 1 per packet. 4 bundles → 4 packets.
    //            Per fragment: 1 bundle + pad 3 ⇒ 2 chain mbufs × 4 = 8.
    //   Total PRBs = 4 * 2 = 8; last fragment numPrbc = 2 (no clamp).
    //
    // FragmentsAcrossMtu_ClampsTrailingNumPrbc row: same MTU + bundle sizing,
    //   but num_bund_prb=4 and section_num_prbc=10 so 3 bundles × 4 PRBs = 12
    //   overshoots the section's 10-PRB range. The serializer must clamp the
    //   last fragment's numPrbc down to the remaining 2 PRBs (10 - 8).
    static constexpr std::array CASES = {
            Case{.description = "FragmentsAcrossMtu",
                 .num_bundles = 4,
                 .iq_size = 16,
                 .num_bund_prb = 2,
                 .mtu = 80,
                 .expected_packets = 4,
                 .expected_chain_mbufs = 8,
                 .expected_head_inline_len = 48,
                 .expected_total_prbs = 8,
                 .expected_final_num_prbc = 2},
            Case{.description = "FragmentsAcrossMtu_ClampsTrailingNumPrbc",
                 .num_bundles = 3,
                 .iq_size = 16,
                 .num_bund_prb = 4,
                 .section_num_prbc = 10,
                 .mtu = 80,
                 .expected_packets = 3,
                 .expected_chain_mbufs = 6,
                 .expected_head_inline_len = 48,
                 .expected_total_prbs = 10,
                 .expected_final_num_prbc = 2},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        CPlaneFixture fixture;
        auto &[ctx, slot_data, msg_info, sections] = fixture;

        auto src = make_chaining_source(
                sections[0],
                {.num_bundles = tc.num_bundles,
                 .iq_size = tc.iq_size,
                 .num_bund_prb = tc.num_bund_prb,
                 .section_start_prbc = tc.section_start_prbc,
                 .section_num_prbc = tc.section_num_prbc});

        std::vector<rte_mbuf *> raw_heads;
        std::vector<rte_mbuf *> chain_pool;
        std::vector<aerial::oran::MBuf> head_bufs;
        alloc_heads_and_pool(tc.expected_packets, raw_heads, chain_pool, head_bufs);
        auto mbuf_cleanup = gsl_lite::finally(
                [&raw_heads, &chain_pool] { free_heads_and_pool(raw_heads, chain_pool); });

        const aerial::oran::BfwSerializeContext bfw_ctx{
                .sources = src.sources(), .chaining_enabled = true};
        const auto result = aerial::oran::prepare_cplane_message(
                msg_info, sections, ctx.flow, ctx.peer, std::span{head_bufs}, tc.mtu, bfw_ctx);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        EXPECT_EQ(*result, tc.expected_packets);

        std::uint16_t expected_start = 0;
        std::uint16_t seen_prbs = 0;
        std::uint16_t last_num_prbc = 0;
        for (std::uint16_t pkt = 0; pkt < tc.expected_packets; ++pkt) {
            SCOPED_TRACE(pkt);
            const auto *head = raw_heads[pkt];
            EXPECT_LE(head->pkt_len, tc.mtu);
            EXPECT_EQ(head->data_len, tc.expected_head_inline_len);
            EXPECT_GT(head->pkt_len, head->data_len);
            ASSERT_NE(head->next, nullptr);

            const auto *sect_hdr = read_section_hdr_from_mbuf(head);
            EXPECT_EQ(sect_hdr->startPrbc.get(), expected_start);
            const auto num = static_cast<std::uint16_t>(sect_hdr->numPrbc.get());
            EXPECT_GT(num, 0U);
            expected_start = static_cast<std::uint16_t>(expected_start + num);
            seen_prbs = static_cast<std::uint16_t>(seen_prbs + num);
            last_num_prbc = num;
        }
        EXPECT_EQ(seen_prbs, tc.expected_total_prbs)
                << "PRBs across fragments must sum to the section's total";
        EXPECT_EQ(last_num_prbc, tc.expected_final_num_prbc)
                << "Final fragment numPrbc must be the clamped remainder";

        // Count must agree with prepare on both packet count and chain mbufs
        // after prepare fragments chained BFW by MTU.
        slot_data.bfw.chaining_enabled = true;
        const auto count_result = aerial::oran::count_cplane_packets(slot_data, tc.mtu);
        ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
        EXPECT_EQ(count_result->num_packets, tc.expected_packets);
        EXPECT_EQ(count_result->num_chain_mbufs, tc.expected_chain_mbufs);
    }
}

/// Chained dynamic BFW source access must enforce PRG range bounds.
TEST_F(CPlaneMessageMbufTest, Ext11ChainingInvalidSourceTableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t section_start_prbc{};
        std::uint16_t section_num_prbc{};
        std::uint16_t source_num_prgs{};
        std::uint16_t source_start_prb{};
        std::uint16_t prg_size{};
        std::uint16_t num_bundles{};
        std::uint8_t num_bund_prb{};
        std::uint8_t iq_size{};
    };
    // Source has 1 PRG, section asks for 3 bundles → range overflow.
    static constexpr std::array CASES = {
            Case{.description = "ChainSourceRangeRejects",
                 .section_start_prbc = 0,
                 .section_num_prbc = 12,
                 .source_num_prgs = 1,
                 .source_start_prb = 0,
                 .prg_size = 4,
                 .num_bundles = 3,
                 .num_bund_prb = 4,
                 .iq_size = 16},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 1, true);
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        const auto chaining_stride = static_cast<std::size_t>(tc.iq_size) + 3;
        std::vector<std::uint8_t> bfw_storage(tc.source_num_prgs * chaining_stride, 0x5A);

        const auto source = make_dynamic_source({
                .host_bfws = bfw_storage.data(),
                .device_bfws = bfw_storage.data(),
                .start_prb = tc.source_start_prb,
                .num_prbs = static_cast<std::uint16_t>(tc.source_num_prgs * tc.prg_size),
                .num_prgs = tc.source_num_prgs,
                .prg_size = tc.prg_size,
                .bfw_iq_size = tc.iq_size,
        });
        std::array<DynamicBfwSource, 1> sources = {source};

        setup_dynamic_ext11_section(
                sections[0],
                {.start_prbc = tc.section_start_prbc,
                 .num_prbc = tc.section_num_prbc,
                 .prg_size = tc.prg_size,
                 .bfw_iq_size = tc.iq_size,
                 .num_prgs = tc.num_bundles});

        auto *raw_head = alloc_mbuf();
        constexpr std::size_t MAX = aerial::oran::MAX_CHAIN_MBUFS_PER_PACKET;
        std::array<rte_mbuf *, MAX> chain_pool_storage = {alloc_mbuf(), alloc_mbuf()};
        aerial::oran::MBuf head_buf{raw_head};
        head_buf.init_chain_pool(chain_pool_storage.data(), chain_pool_storage.size());

        auto mbuf_cleanup = gsl_lite::finally([raw_head, &chain_pool_storage] {
            std::size_t attached = 0;
            for (const auto *cur = raw_head->next; cur != nullptr; cur = cur->next) {
                ++attached;
            }
            for (std::size_t k = attached; k < chain_pool_storage.size(); ++k) {
                rte_pktmbuf_free(chain_pool_storage.at(k));
            }
            rte_pktmbuf_free(raw_head);
        });

        TestContext ctx;
        const aerial::oran::BfwSerializeContext bfw_ctx{
                .sources = sources, .chaining_enabled = true};
        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::MBuf>{&head_buf, 1},
                1500,
                bfw_ctx);
        ASSERT_FALSE(result.has_value()) << "expected InvalidParameter";
        EXPECT_EQ(
                result.error(),
                aerial::oran::make_error_code(aerial::oran::OranErrc::InvalidParameter));
    }
}

/// Count must agree with prepare after chained sections fragment by MTU, so
/// the fronthaul's allocation upper bound tracks actual per-packet demand.
TEST(CPlaneMessage, ChainedCountMatchesPrepareTableDriven) {
    struct Case final {
        std::string_view description;
        std::uint16_t num_bundles{};
        std::uint8_t num_bund_prb{};
        std::uint8_t iq_size{};
        std::uint16_t mtu{};
        oran_pkt_dir direction{DIRECTION_DOWNLINK};
        std::size_t expected_packets{};
        std::size_t expected_chain_mbufs{};
    };
    // FragmentsAcrossMtu counterpart for the count path.
    //   4 bundles × 19B = 76 chained bytes; MTU=80 leaves room=32 for chain,
    //   so N=1 per fragment → 4 fragments → 4 packets. Each fragment has
    //   padding = (4 - (6 + 19) % 4) % 4 = 3, so 2 chain mbufs per fragment
    //   → 8 chain mbufs total.
    static constexpr std::array CASES = {
            Case{.description = "ChainedCountMatchesPrepareAcrossMtu",
                 .num_bundles = 4,
                 .num_bund_prb = 2,
                 .iq_size = 16,
                 .mtu = 80,
                 .expected_packets = 4,
                 .expected_chain_mbufs = 8},
            Case{.description = "UlChainedCountMatchesPrepareAcrossMtu",
                 .num_bundles = 4,
                 .num_bund_prb = 2,
                 .iq_size = 16,
                 .mtu = 80,
                 .direction = DIRECTION_UPLINK,
                 .expected_packets = 4,
                 .expected_chain_mbufs = 8},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        CPlaneFixture fixture(
                ORAN_CMSG_SECTION_TYPE_1,
                /*num_sections=*/1,
                /*has_extensions=*/true,
                tc.direction);
        auto &[ctx, slot_data, msg_info, sections] = fixture;

        // Chaining needs the chaining-stride source buffer (iq_size + 3 per
        // bundle), not the inline-stride one that `setup_ext11_section` builds.
        auto src = make_chaining_source(
                sections[0],
                {.num_bundles = tc.num_bundles,
                 .iq_size = tc.iq_size,
                 .num_bund_prb = tc.num_bund_prb});
        slot_data.bfw.chaining_enabled = true;

        const auto count_result = aerial::oran::count_cplane_packets(slot_data, tc.mtu);
        ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
        EXPECT_EQ(count_result->num_packets, tc.expected_packets);
        EXPECT_EQ(count_result->num_chain_mbufs, tc.expected_chain_mbufs);

        const auto prepare_result = call_prepare(fixture, tc.mtu, src.sources(), true);
        ASSERT_TRUE(prepare_result.has_value()) << prepare_result.error().message();
        EXPECT_EQ(*prepare_result, tc.expected_packets);
        for (std::uint16_t pkt = 0; pkt < *prepare_result; ++pkt) {
            EXPECT_LE(ctx.test_buffers.at(pkt).size(), tc.mtu);
        }
    }
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace
