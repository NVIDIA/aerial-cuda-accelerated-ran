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
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <system_error>
#include <utility>

#include <aerial/containers/flat_map.hpp>
#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <parallel_hashmap/phmap.h>
#include <tl/expected.hpp>

#include "aerial/span_helpers/span_helpers.hpp"
#include "oran/cplane_types.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/oran_errors.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/tlv_helpers.hpp"
#include "oran_log.hpp"

namespace aerial::oran {

tl::expected<std::uint8_t, std::error_code>
PmiConfig::get_port_count(const std::uint16_t pmi_idx) const noexcept {
    const auto it = port_counts_.find(pmi_idx);
    if (it == port_counts_.end()) {
        return tl::unexpected(make_error_code(OranErrc::PmiIndexNotFound));
    }
    return it->second;
}

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

tl::expected<PmiConfig, std::string>
make_pmi_config(const scf_fapi_config_request_msg_t &config, const std::size_t body_len) {
    NVLOGD_FMT(
            log_tag::FAPI,
            "make_pmi_config: body_len={}, num_tlvs={}",
            body_len,
            config.msg_body.num_tlvs);

    PmiConfig result;

    // body_len covers the entire msg_body; subtract the num_tlvs field to get the TLV-only length
    const auto tlv_len = body_len - offsetof(scf_fapi_config_request_body_t, tlvs);

    // Parse TLVs using span to avoid pointer arithmetic
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    const auto tlv_buffer =
            aerial::span_helpers::make_const_buffer_span(&config.msg_body.tlvs[0], tlv_len);
    std::uint16_t num_tlvs = config.msg_body.num_tlvs;
    std::size_t tlv_offset = 0;

    // Verify scf_fapi_pm_pdu_t layout matches our field extraction offsets (SCF Table 3-33)
    static_assert(offsetof(scf_fapi_pm_pdu_t, num_ant_ports) == 4);
    static_assert(sizeof(scf_fapi_pm_pdu_t::pmi_idx) == 2);
    static_assert(sizeof(scf_fapi_pm_pdu_t::num_layers) == 2);
    static_assert(sizeof(scf_fapi_pm_pdu_t::num_ant_ports) == 2);

    /// Minimum payload size for scf_fapi_pm_pdu_t header (pmi_idx + num_layers + num_ant_ports)
    static constexpr std::uint16_t PM_HDR_SIZE = 6;

    while (num_tlvs > 0 && tlv_offset < tlv_len) {
        auto validation = validate_tlv_header(tlv_buffer, tlv_offset, tlv_len);
        if (!validation) {
            return tl::unexpected(std::move(validation).error());
        }
        const auto &tlv = *validation;

        if (tlv.tag == CONFIG_TLV_VENDOR_PRECODING_MATRIX) {
            if (tlv.length < PM_HDR_SIZE) {
                return tl::unexpected(fmt::format(
                        "PM TLV too short: length={}, need at least {}", tlv.length, PM_HDR_SIZE));
            }

            // Extract fields via memcpy (struct has flexible array member)
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
            const auto *val_data = reinterpret_cast<const std::uint8_t *>(tlv.val_ptr);
            const auto val_span = std::span<const std::uint8_t>{val_data, tlv.length};
            std::uint16_t pmi_idx{};
            std::uint16_t num_ant_ports{};
            std::memcpy(&pmi_idx, val_span.data(), sizeof(pmi_idx));
            constexpr auto NUM_ANT_PORTS_OFFSET = offsetof(scf_fapi_pm_pdu_t, num_ant_ports);
            std::memcpy(
                    &num_ant_ports,
                    val_span.subspan(NUM_ANT_PORTS_OFFSET).data(),
                    sizeof(num_ant_ports));

            if (num_ant_ports > std::numeric_limits<std::uint8_t>::max()) {
                return tl::unexpected(fmt::format(
                        "num_ant_ports {} exceeds uint8 range in PM TLV for pmi_idx={}",
                        num_ant_ports,
                        pmi_idx));
            }

            result.add_entry(pmi_idx, static_cast<std::uint8_t>(num_ant_ports));
            NVLOGD_FMT(
                    log_tag::FAPI,
                    "  TLV PM: pmi_idx={}, num_ant_ports={}",
                    pmi_idx,
                    num_ant_ports);
        }

        tlv_offset += tlv.tlv_size;
        --num_tlvs;
    }

    NVLOGD_FMT(log_tag::FAPI, "make_pmi_config: parsed {} PM entries", result.num_entries());

    return result;
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

BeamMapping resolve_beam_mapping(
        std::span<const std::uint16_t> beams,
        const std::uint64_t port_mask,
        const std::uint16_t num_antenna_ports,
        const ChannelType channel_type) {

    BeamMapping mapping{};
    if (beams.empty() || port_mask == 0) {
        return mapping;
    }

    // CSI-RS keeps the historical 16-port beam-id window. Ports 16..31 stay
    // beam id 0. PDSCH/PUSCH still map indices 16..31 for 24-layer and
    // 32-layer MU-MIMO.
    const auto csi_rs = channel_type == ChannelType::CsiRs;
    const auto beam_count =
            csi_rs ? std::min(beams.size(), static_cast<std::size_t>(MAX_CSI_RS_BEAM_MAPPING_PORTS))
                   : beams.size();
    const auto port_limit = static_cast<std::size_t>(
            csi_rs ? MAX_CSI_RS_BEAM_MAPPING_PORTS : MAX_BEAM_MAPPING_PORTS);
    const auto clamped = std::min(beam_count, static_cast<std::size_t>(num_antenna_ports));
    const auto port_count = std::min(static_cast<std::size_t>(num_antenna_ports), port_limit);

    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index)
    if (csi_rs) {
        for (std::size_t p = 0; p < port_count; ++p) {
            if (((port_mask >> p) & 1U) != 0U) {
                mapping[p] = beams[p % clamped];
            }
        }
    } else {
        auto beam_idx = static_cast<std::size_t>(std::countr_zero(port_mask));
        for (std::size_t p = 0; p < port_count; ++p) {
            if (((port_mask >> p) & 1U) != 0U) {
                mapping[p] = beams[beam_idx % clamped];
                ++beam_idx;
            }
        }
    }
    // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index)
    return mapping;
}

} // namespace aerial::oran
