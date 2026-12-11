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

#include "ulpi_a.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace {

constexpr uint8_t kMaxNumerology   = 6;       // NR numerologies 0 to 6
constexpr int16_t kUeTaeMin        = -32767;  // -0.5 symbol; -32768 is the invalid value
constexpr int16_t kUeTaeMax        = 32767;   // +0.5 symbol
constexpr int16_t kUeFreqOffsetMin = -30000;  // -0.5 subcarrier
constexpr int16_t kUeFreqOffsetMax = 30000;   // +0.5 subcarrier
constexpr int16_t kUeLayerPowerMin = -2048;   // -204.8 dBm/PRB
constexpr int16_t kUeLayerPowerMax = 2047;    // 204.7 dBm/PRB

/// Round an ST10 value to the nearest step and clamp it to [lo, hi]; NaN gives the invalid value.
[[nodiscard]] int16_t round_clamp_meas(double steps, int16_t lo, int16_t hi) noexcept
{
    if(std::isnan(steps))
    {
        return ORAN_CMSG_MEAS_VALUE_INVALID;
    }
    return static_cast<int16_t>(std::lround(std::clamp(steps, static_cast<double>(lo), static_cast<double>(hi))));
}

/// SE24 `scrambling` is a plain uint16_t rather than a Bitfield<>, so it carries no endianness
/// handling of its own: the O-DU encoder byte-swaps it on the way out
/// (aerial::oran::ulpi_ext_details::host_to_be16). Undo that here, or every decoded value is
/// byte-reversed on a little-endian host.
inline uint16_t se24_be16_to_host(uint16_t wire)
{
    const auto w = static_cast<uint32_t>(wire);
    return static_cast<uint16_t>((w >> 8U) | (w << 8U));
}

inline uint16_t se24_last_prb(uint16_t last_prb_high_bit, uint8_t last_prb_low)
{
    return static_cast<uint16_t>((static_cast<uint16_t>(last_prb_high_bit & 0x1U) << 8) | last_prb_low);
}

} // namespace

int ulpi_decode_se10(const uint8_t* ext_body, size_t ext_body_len,
                     uint16_t section_ue_id,
                     const ru_ulpi_eaxc_group& group,
                     uint8_t layer_bits,
                     ulpi_se10_decoded& out,
                     ulpi_a_diag_counters* diags)
{
    out = {};
    if(ext_body == nullptr || ext_body_len < sizeof(oran_cmsg_sect_ext_type_10))
    {
        if(diags != nullptr)
        {
            ++diags->malformed_se10;
        }
        return -1;
    }

    const auto* se10 = reinterpret_cast<const oran_cmsg_sect_ext_type_10*>(ext_body);
    out.beam_group_type = se10->beamGroupType.get();
    out.num_portc       = se10->numPortc.get();
    // Wire encoding: 0 means 64 ports.
    const uint8_t num_ports = (out.num_portc == 0) ? 64 : out.num_portc;

    if(out.beam_group_type != ORAN_CMSG_SECT_EXT_TYPE_10_BEAM_GROUP_TYPE_11)
    {
        if(diags != nullptr)
        {
            ++diags->malformed_se10;
        }
        return -1;
    }

    // beamGroupType 11b: firstPortListIndex + (numPortc - 1) members.
    const size_t need = sizeof(oran_cmsg_sect_ext_type_10) +
                        sizeof(oran_cmsg_sect_ext_type_10_bgt11) +
                        (num_ports > 0 ? (num_ports - 1U) * sizeof(oran_cmsg_sect_ext_type_10_bgt11_member) : 0);
    // extLen is in units of 4 bytes and covers oran_cmsg_ext_hdr + body; callers
    // pass only the body after the ext hdr, so tolerate padding.
    if(ext_body_len < sizeof(oran_cmsg_sect_ext_type_10) + sizeof(oran_cmsg_sect_ext_type_10_bgt11))
    {
        if(diags != nullptr)
        {
            ++diags->malformed_se10;
        }
        return -1;
    }

    const auto* bgt11 =
        reinterpret_cast<const oran_cmsg_sect_ext_type_10_bgt11*>(se10->body);
    out.first_port_list_index = bgt11->firstPortListIndex;

    if(out.first_port_list_index == 0 ||
       out.first_port_list_index > group.port_list_size())
    {
        if(diags != nullptr)
        {
            ++diags->invalid_port_list_index;
        }
        return -1;
    }

    // Representative (ST5 ueId + firstPortListIndex).
    ulpi_se10_member rep{};
    rep.ue_id            = section_ue_id & 0x7FFF;
    rep.port_list_index  = out.first_port_list_index;
    rep.eaxc_id          = group.port_at(rep.port_list_index);
    ulpi_decode_ue_id(rep.ue_id, layer_bits, rep.ue_index, rep.layer);
    if(rep.eaxc_id == 0xFFFF)
    {
        if(diags != nullptr)
        {
            ++diags->invalid_member_eaxc;
        }
        return -1;
    }
    out.members.push_back(rep);

    const uint8_t extra = (num_ports > 0) ? static_cast<uint8_t>(num_ports - 1U) : 0;
    const size_t members_bytes = static_cast<size_t>(extra) * sizeof(oran_cmsg_sect_ext_type_10_bgt11_member);
    if(ext_body_len < sizeof(oran_cmsg_sect_ext_type_10) + sizeof(oran_cmsg_sect_ext_type_10_bgt11) + members_bytes)
    {
        // Soft: some senders pad via extLen only; still require the member bytes.
        if(diags != nullptr)
        {
            ++diags->malformed_se10;
        }
        return -1;
    }
    (void)need;

    for(uint8_t i = 0; i < extra; ++i)
    {
        const auto& m = bgt11->members[i];
        ulpi_se10_member mem{};
        mem.ue_id           = m.beamIdOrUeId.get() & 0x7FFF;
        mem.port_list_index = m.portListIndex;
        if(mem.port_list_index == 0 || mem.port_list_index > group.port_list_size())
        {
            if(diags != nullptr)
            {
                ++diags->invalid_port_list_index;
            }
            return -1;
        }
        mem.eaxc_id = group.port_at(mem.port_list_index);
        if(mem.eaxc_id == 0xFFFF)
        {
            if(diags != nullptr)
            {
                ++diags->invalid_member_eaxc;
            }
            return -1;
        }
        ulpi_decode_ue_id(mem.ue_id, layer_bits, mem.ue_index, mem.layer);
        out.members.push_back(mem);
    }

    out.valid = true;
    return 0;
}

int ulpi_decode_se24(const uint8_t* ext_body, size_t ext_body_len,
                     ulpi_se24_decoded& out,
                     ulpi_a_diag_counters* diags,
                     size_t expected_entries)
{
    out = {};
    if(ext_body == nullptr || ext_body_len < sizeof(oran_cmsg_sect_ext_type_24))
    {
        if(diags != nullptr)
        {
            ++diags->malformed_se24;
        }
        return -1;
    }

    const auto* hdr = reinterpret_cast<const oran_cmsg_sect_ext_type_24*>(ext_body);
    out.a_ipn_per_sym   = hdr->aIpnPerSym.get();
    out.ant_dmrs_snr    = hdr->antDmrsSnr.get();
    out.user_group_size = hdr->userGroupSize.get();
    out.user_group_id   = hdr->userGroupId;

    // Phase 1: reject SE24 measurement fields.
    if(out.a_ipn_per_sym != 0 || out.ant_dmrs_snr != 0)
    {
        if(diags != nullptr)
        {
            ++diags->rejected_se24_meas_fields;
        }
        return -1;
    }

    const uint8_t* cursor = hdr->body;
    const uint8_t* end    = ext_body + ext_body_len;

    while(cursor < end)
    {
        // Skip trailing padding zeros that fill the extLen 4-byte alignment.
        if(static_cast<size_t>(end - cursor) < 1)
        {
            break;
        }
        // Peek entryType from the first octet (low 3 bits on BE layout / high on LE via bitfield).
        const auto* peek = reinterpret_cast<const oran_cmsg_sect_ext_type_24_entry_type_0_1*>(cursor);
        const uint8_t entry_type = peek->entryType.get();

        // Stop once the section's entries are accounted for: SE24 carries exactly one entry
        // per SE10 member and the remaining bytes are extLen 4-byte alignment padding.
        if(expected_entries != 0 && out.entries.size() >= expected_entries)
        {
            break;
        }

        // All-zero padding at the end of the extension. Only a guess, and only reachable
        // when the caller could not supply expected_entries: a continuation entry with
        // entryType 0 and dmrsPortNumber 0 encodes as this same zero octet, and DMRS port 0
        // is an ordinary port, so treating it as padding would drop a real layer.
        if(expected_entries == 0 && entry_type == 0 && *cursor == 0 && !out.entries.empty())
        {
            break;
        }

        ulpi_se24_entry e{};
        e.entry_type = entry_type;

        if(entry_type == ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_0 ||
           entry_type == ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_1)
        {
            if(static_cast<size_t>(end - cursor) < sizeof(oran_cmsg_sect_ext_type_24_entry_type_0_1))
            {
                if(diags != nullptr)
                {
                    ++diags->malformed_se24;
                }
                return -1;
            }
            e.dmrs_port_number = peek->dmrsPortNumber.get();
            cursor += sizeof(oran_cmsg_sect_ext_type_24_entry_type_0_1);
            out.entries.push_back(e);
            continue;
        }

        if(entry_type == ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_2)
        {
            if(static_cast<size_t>(end - cursor) < sizeof(oran_cmsg_sect_ext_type_24_entry_type_2))
            {
                if(diags != nullptr)
                {
                    ++diags->malformed_se24;
                }
                return -1;
            }
            const auto* e2 = reinterpret_cast<const oran_cmsg_sect_ext_type_24_entry_type_2*>(cursor);
            e.dmrs_port_number  = e2->dmrsPortNumber.get();
            e.ue_id_reset       = e2->ueIdReset.get();
            e.pos_meas          = e2->posMeas.get();
            e.dmrs_symbol_mask  = e2->dmrsSymbolMask.get();
            e.scrambling        = se24_be16_to_host(e2->scrambling);
            e.nscid             = e2->nscid.get();
            e.d_type            = e2->dType.get();
            e.cdm_without_data  = e2->cdmWithoutData.get();
            e.lambda            = e2->lambda.get();
            e.first_prb         = e2->firstPrb.get();
            e.last_prb          = se24_last_prb(e2->lastPrbHigh.get(), e2->lastPrbLow);
            e.num_ue_sym        = e2->numUeSym.get();
            if(e.pos_meas != 0)
            {
                if(diags != nullptr)
                {
                    ++diags->rejected_se24_meas_fields;
                }
                return -1;
            }
            cursor += sizeof(oran_cmsg_sect_ext_type_24_entry_type_2);
            out.entries.push_back(e);
            continue;
        }

        if(entry_type == ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_3)
        {
            if(static_cast<size_t>(end - cursor) < sizeof(oran_cmsg_sect_ext_type_24_entry_type_3))
            {
                if(diags != nullptr)
                {
                    ++diags->malformed_se24;
                }
                return -1;
            }
            const auto* e3 = reinterpret_cast<const oran_cmsg_sect_ext_type_24_entry_type_3*>(cursor);
            e.dmrs_port_number = e3->dmrsPortNumber.get();
            e.ue_id_reset      = e3->ueIdReset.get();
            e.pos_meas         = e3->posMeas.get();
            e.dmrs_symbol_mask = e3->dmrsSymbolMask.get();
            e.scrambling       = se24_be16_to_host(e3->scrambling);
            e.nscid            = e3->nscid.get();
            e.low_papr_type    = e3->lowPaprType.get();
            e.hopping_mode     = e3->hoppingMode.get();
            e.first_prb        = e3->firstPrb.get();
            e.last_prb         = se24_last_prb(e3->lastPrbHigh.get(), e3->lastPrbLow);
            e.num_ue_sym       = e3->numUeSym.get();
            if(e.pos_meas != 0)
            {
                if(diags != nullptr)
                {
                    ++diags->rejected_se24_meas_fields;
                }
                return -1;
            }
            cursor += sizeof(oran_cmsg_sect_ext_type_24_entry_type_3);
            out.entries.push_back(e);
            continue;
        }

        if(diags != nullptr)
        {

            ++diags->invalid_entry_type;

        }
        return -1;
    }

    if(out.entries.empty())
    {
        if(diags != nullptr)
        {
            ++diags->malformed_se24;
        }
        return -1;
    }

    out.valid = true;
    return 0;
}

int ulpi_validate_odu_contract(uint16_t section_ue_id,
                               uint8_t section_ef,
                               const ulpi_se10_decoded& se10,
                               const ulpi_se24_decoded& se24,
                               const ru_ulpi_eaxc_group& group,
                               uint8_t layer_bits,
                               ulpi_a_diag_counters* diags)
{
    // An ULPI-A ST5 section conveys its user group entirely through SE10/SE24, so the
    // O-DU must set ef to announce that extensions follow. A section claiming no
    // extensions cannot satisfy the contract whatever the decoded bodies happen to hold.
    if(section_ef == 0)
    {
        if(diags != nullptr)
        {
            ++diags->malformed_se10;
        }
        return -1;
    }
    if(!se10.valid)
    {
        if(diags != nullptr)
        {
            ++diags->missing_se10;
        }
        return -1;
    }
    if(!se24.valid)
    {
        if(diags != nullptr)
        {
            ++diags->missing_se24;
        }
        return -1;
    }

    // userGroupId = userGroupSize = 0 (not used — SE10 groups within the section).
    if(se24.user_group_id != 0 || se24.user_group_size != 0)
    {
        if(diags != nullptr)
        {
            ++diags->malformed_se24;
        }
        return -1;
    }

    // beamGroupType must be 11b; numPortc == group layers.
    if(se10.beam_group_type != ORAN_CMSG_SECT_EXT_TYPE_10_BEAM_GROUP_TYPE_11)
    {
        if(diags != nullptr)
        {
            ++diags->malformed_se10;
        }
        return -1;
    }
    const uint8_t num_ports = (se10.num_portc == 0) ? 64 : se10.num_portc;
    if(num_ports != se10.members.size() || num_ports == 0 || num_ports > RU_MAX_ULPI_LAYERS)
    {
        if(diags != nullptr)
        {
            ++diags->malformed_se10;
        }
        return -1;
    }

    // Member ueIds != 0x7FFF; every portListIndex resolves into the group.
    for(const auto& m : se10.members)
    {
        if(m.ue_id == RU_ULPI_UEID_NON_UE)
        {
            if(diags != nullptr)
            {
                ++diags->bad_ue_layer_mapping;
            }
            return -1;
        }
        if(m.port_list_index == 0 || m.port_list_index > group.port_list_size())
        {
            if(diags != nullptr)
            {
                ++diags->invalid_port_list_index;
            }
            return -1;
        }
        if(m.eaxc_id != group.port_at(m.port_list_index))
        {
            if(diags != nullptr)
            {
                ++diags->invalid_member_eaxc;
            }
            return -1;
        }
    }

    // Each layer on a unique eAxC (no cross-group reuse within the section).
    for(size_t i = 0; i < se10.members.size(); ++i)
    {
        for(size_t j = i + 1; j < se10.members.size(); ++j)
        {
            if(se10.members[i].eaxc_id == se10.members[j].eaxc_id)
            {
                if(diags != nullptr)
                {
                    ++diags->invalid_member_eaxc;
                }
                return -1;
            }
        }
    }

    // SE24: one entry per ueId, ordered (ST5 ueId, then SE10 ueIds).
    if(se24.entries.size() != se10.members.size())
    {
        if(diags != nullptr)
        {
            ++diags->malformed_se24;
        }
        return -1;
    }

    // Lead entry full entryType = 2/3; continuation 0/1 only for config-sharing members.
    const uint8_t lead = se24.entries[0].entry_type;
    if(lead != ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_2 &&
       lead != ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_3)
    {
        if(diags != nullptr)
        {
            ++diags->invalid_entry_type;
        }
        return -1;
    }
    // ueIdReset = 1 on the lead entry.
    if(se24.entries[0].ue_id_reset != 1)
    {
        if(diags != nullptr)
        {
            ++diags->malformed_se24;
        }
        return -1;
    }
    for(size_t i = 1; i < se24.entries.size(); ++i)
    {
        const uint8_t t = se24.entries[i].entry_type;
        if(t != ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_0 &&
           t != ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_1)
        {
            // Full entries are also legal when members do not share config; accept 2/3.
            if(t != ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_2 &&
               t != ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_3)
            {
                if(diags != nullptr)
                {
                    ++diags->invalid_entry_type;
                }
                return -1;
            }
        }
    }

    // Representative ST5 ueId must match SE10 members[0].
    if((section_ue_id & 0x7FFF) != se10.members[0].ue_id)
    {
        if(diags != nullptr)
        {
            ++diags->bad_ue_layer_mapping;
        }
        return -1;
    }
    (void)layer_bits;
    return 0;
}

int ulpi_build_layer_assoc(uint16_t section_id,
                           uint16_t start_prbc, uint16_t num_prbc,
                           uint8_t start_sym, uint8_t num_symbol,
                           uint8_t rb, uint8_t sym_inc,
                           const ulpi_se10_decoded& se10,
                           const ulpi_se24_decoded& se24,
                           uint8_t layer_bits,
                           std::vector<ulpi_layer_assoc>& layers,
                           ulpi_a_diag_counters* diags)
{
    layers.clear();
    if(!se10.valid || !se24.valid || se10.members.size() != se24.entries.size())
    {
        if(diags != nullptr)
        {
            ++diags->association_miss;
        }
        return -1;
    }

    // Continuation 0/1 entries inherit config from the most recent *full* 2/3 entry, which
    // is not always entries[0]: a section may carry [2,0,2,0], where the fourth entry
    // belongs to the second UE and must not pick up the first UE's DMRS config.
    ulpi_se24_entry active_full = se24.entries[0];

    for(size_t i = 0; i < se10.members.size(); ++i)
    {
        const auto& m = se10.members[i];
        const auto& e_in = se24.entries[i];
        ulpi_se24_entry e = e_in;
        // Entry type the config came from. For a continuation this is the inherited full
        // entry's type, not the continuation marker -- transform precoding is part of the
        // inherited configuration, so reading it off the marker would clear it on every
        // continuation of a type-3 lead.
        uint8_t config_entry_type = e_in.entry_type;
        if(e_in.entry_type == ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_0 ||
           e_in.entry_type == ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_1)
        {
            // Continuation: inherit config from the active full entry, keep dmrs port.
            const uint8_t port = e_in.dmrs_port_number;
            e                  = active_full;
            e.entry_type       = e_in.entry_type;
            e.dmrs_port_number = port;
            config_entry_type  = active_full.entry_type;
        }
        else
        {
            active_full = e_in;
        }

        ulpi_layer_assoc a{};
        a.section_id       = section_id;
        a.start_prbc       = start_prbc;
        a.num_prbc         = num_prbc;
        a.start_sym        = start_sym;
        a.num_symbol       = num_symbol;
        a.rb               = rb;
        a.sym_inc          = sym_inc;
        a.ue_id            = m.ue_id;
        a.ue_index         = m.ue_index;
        a.layer            = m.layer;
        a.eaxc_id          = m.eaxc_id;
        a.port_list_index  = m.port_list_index;
        a.dmrs_symbol_mask = e.dmrs_symbol_mask;
        a.scrambling       = e.scrambling;
        a.nscid            = e.nscid;
        a.dmrs_port_number = e.dmrs_port_number;
        a.cdm_without_data = e.cdm_without_data;
        a.entry_type       = e.entry_type;
        a.transform_precoding =
            (config_entry_type == ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_3) ? 1 : 0;
        layers.push_back(a);
        (void)layer_bits;
    }
    return 0;
}

void ulpi_append_pdu_layer_expects(const ulpi_pusch_tv_layer_expect& pdu,
                                   std::vector<ulpi_pusch_tv_layer_expect>& expects)
{
    constexpr uint8_t kMaxDmrsPorts = 8;
    uint8_t           ue_layer      = 0;
    for(uint8_t port = 0; port < kMaxDmrsPorts; ++port)
    {
        if(((pdu.dmrs_ports >> port) & 0x1U) == 0)
        {
            continue;
        }
        ulpi_pusch_tv_layer_expect exp = pdu;
        exp.layer                      = ue_layer++;
        expects.push_back(exp);
    }
}

int ulpi_match_layer_to_tv(ulpi_layer_assoc& layer,
                           const std::vector<ulpi_pusch_tv_layer_expect>& expects,
                           ulpi_a_diag_counters* diags)
{
    for(size_t i = 0; i < expects.size(); ++i)
    {
        const auto& exp = expects[i];
        if(exp.ue_index != layer.ue_index || exp.layer != layer.layer)
        {
            continue;
        }
        // The section's PRBs lie inside the grant: the O-DU sends a grant as one section, or as
        // several when it is wider than 255 PRBs. numPrbc 0 means all PRBs; the O-DU sends it only
        // for a full-band grant, with startPrbc at the grant start, so the section must not start
        // after the grant.
        const bool inside_grant = (layer.num_prbc == 0)
                                      ? (layer.start_prbc <= exp.start_prb)
                                      : (layer.start_prbc >= exp.start_prb &&
                                         layer.start_prbc + layer.num_prbc <= exp.start_prb + exp.num_prb);
        if(!inside_grant)
        {
            continue;
        }
        if(layer.start_sym > exp.start_sym ||
           layer.start_sym + layer.num_symbol < exp.start_sym + exp.num_sym)
        {
            continue;
        }
        if(exp.dmrs_symbol_mask != 0 && layer.dmrs_symbol_mask != exp.dmrs_symbol_mask)
        {
            continue;
        }
        if(exp.scrambling != 0 && layer.scrambling != exp.scrambling)
        {
            continue;
        }
        if(layer.nscid != exp.nscid)
        {
            continue;
        }
        if(exp.transform_precoding != layer.transform_precoding)
        {
            continue;
        }
        if(exp.section_id_present && exp.section_id != layer.section_id)
        {
            continue;
        }
        if(exp.cdm_without_data != layer.cdm_without_data)
        {
            continue;
        }
        // DMRS port bit must be set in the TV mask when provided.
        if(exp.dmrs_ports != 0 &&
           ((exp.dmrs_ports >> layer.dmrs_port_number) & 0x1U) == 0)
        {
            continue;
        }

        layer.pdu_index = exp.pdu_index;
        layer.matched   = true;
        return 0;
    }

    if(diags != nullptr)
    {
        ++diags->bad_ue_layer_mapping;
    }
    layer.matched = false;
    return -1;
}

const ru_ulpi_eaxc_group* ulpi_find_group_by_representative(const ru_ulpi_a_config& cfg,
                                                            uint16_t eaxc) noexcept
{
    for(const auto& g : cfg.rx_eaxc_id_groups)
    {
        if(g.representative() == eaxc)
        {
            return &g;
        }
    }
    return nullptr;
}

bool ulpi_eaxc_in_port_lists(const ru_ulpi_a_config& cfg, uint16_t eaxc) noexcept
{
    for(const auto& g : cfg.rx_eaxc_id_groups)
    {
        if(g.representative() == eaxc)
        {
            return true;
        }
        for(const uint16_t m : g.members())
        {
            if(m == eaxc)
            {
                return true;
            }
        }
    }
    return false;
}

std::vector<uint16_t> ulpi_collect_port_list_eaxcs(const ru_ulpi_a_config& cfg)
{
    std::vector<uint16_t> out;
    out.reserve(cfg.rx_eaxc_id_groups.size() * RU_MAX_ULPI_LAYERS);
    for(const auto& g : cfg.rx_eaxc_id_groups)
    {
        auto push_unique = [&out](uint16_t eaxc)
        {
            if(std::find(out.begin(), out.end(), eaxc) == out.end())
            {
                out.push_back(eaxc);
            }
        };
        push_unique(g.representative());
        for(const uint16_t m : g.members())
        {
            push_unique(m);
        }
    }
    return out;
}

std::vector<uint16_t> ulpi_collect_representative_eaxcs(const ru_ulpi_a_config& cfg)
{
    std::vector<uint16_t> out;
    out.reserve(cfg.rx_eaxc_id_groups.size());
    for(const auto& g : cfg.rx_eaxc_id_groups)
    {
        if(std::find(out.begin(), out.end(), g.representative()) == out.end())
        {
            out.push_back(g.representative());
        }
    }
    return out;
}

float ulpi_st9_sinr_scale(const float sinr_reference_level_db) noexcept
{
    constexpr float kDbPerDecade = 10.F;
    return std::pow(10.F, -sinr_reference_level_db / kDbPerDecade);
}

int16_t ulpi_st9_sinr_value(const float sinr_linear, const float scale) noexcept
{
    const float scaled = sinr_linear * scale;
    // SINR is never negative; the negated test also maps NaN to 0.
    if(!(scaled > 0.F))
    {
        return 0;
    }
    if(scaled >= static_cast<float>(INT16_MAX))
    {
        return INT16_MAX;
    }
    return static_cast<int16_t>(std::lround(scaled));
}

std::size_t ulpi_build_st9_message(const oran_cmsg_ul_radio_hdr_fields& hdr,
                                   const oran_cmsg_sect9_fields& section,
                                   std::span<const float> sinr_linear, const float sinr_scale,
                                   std::span<uint8_t> out) noexcept
{
    // 0: O-RU controlled time resolution for SINR reporting is not used (O-RAN CUS 7.5.2.20).
    constexpr uint8_t     kOruControlSinrSlotMaskIdNotUsed = 0;
    constexpr std::size_t kSectionOffset                   = sizeof(oran_cmsg_sect9_common_hdr);
    constexpr std::size_t kValuesOffset                    = kSectionOffset + sizeof(oran_cmsg_sect9);

    const std::size_t num_prb       = sinr_linear.size();
    const std::size_t message_bytes = kValuesOffset + (num_prb * ORAN_CMSG_SECT9_SINR_UNCOMPRESSED_SIZE);
    const bool        prbs_match    = (section.numPrbu == ORAN_CMESG_ALL_PRBC) || (std::size_t{section.numPrbu} == num_prb);
    if(hdr.numberOfSections != 1 || num_prb == 0 || num_prb > std::size_t{ORAN_MAX_PRB_X_SLOT} || !prbs_match ||
       out.size() < message_bytes)
    {
        return 0;
    }

    oran_cmsg_sect9_common_hdr_pack(hdr, RU_ULPI_ST9_NUM_SINR_PER_PRB_CODE, kOruControlSinrSlotMaskIdNotUsed, out.data());
    oran_cmsg_sect9_pack(section, out.data() + kSectionOffset);
    uint8_t* value = out.data() + kValuesOffset;
    for(const float sinr : sinr_linear)
    {
        oran_put_be16(value, static_cast<uint16_t>(ulpi_st9_sinr_value(sinr, sinr_scale)));
        value += ORAN_CMSG_SECT9_SINR_UNCOMPRESSED_SIZE;
    }
    return message_bytes;
}

ulpi_st9_sinr_table ulpi_st9_sinr_table::from_ree_inv(std::span<const float> ree_inv,
                                                      std::span<const std::size_t> dims)
{
    constexpr std::size_t kRankWithDmrsPos = 4;  // [dmrs_pos][prb][layer][re]
    constexpr std::size_t kRankOneDmrsPos  = 3;  // [prb][layer][re]
    if((dims.size() != kRankWithDmrsPos && dims.size() != kRankOneDmrsPos) || dims.back() != RE_PER_PRB)
    {
        return {};
    }
    const std::size_t num_dmrs_pos = (dims.size() == kRankWithDmrsPos) ? dims.front() : 1U;
    const std::size_t num_prb      = dims[dims.size() - 3];
    const std::size_t num_layers   = dims[dims.size() - 2];
    if(num_dmrs_pos == 0 || num_prb == 0 || num_layers == 0 ||
       ree_inv.size() != num_dmrs_pos * num_prb * num_layers * RE_PER_PRB)
    {
        return {};
    }

    std::vector<float> values(num_layers * num_prb);
    for(std::size_t layer = 0; layer < num_layers; ++layer)
    {
        for(std::size_t prb = 0; prb < num_prb; ++prb)
        {
            double      sum       = 0.0;
            std::size_t positions = 0;
            for(std::size_t pos = 0; pos < num_dmrs_pos; ++pos)
            {
                const auto res = ree_inv.subspan((((pos * num_prb) + prb) * num_layers + layer) * RE_PER_PRB, RE_PER_PRB);
                if(std::any_of(res.begin(), res.end(), [](float sinr) { return sinr > 0.F; }))
                {
                    sum = std::accumulate(res.begin(), res.end(), sum);
                    ++positions;
                }
            }
            values[(layer * num_prb) + prb] =
                (positions == 0) ? 0.F : static_cast<float>(sum / static_cast<double>(positions * RE_PER_PRB));
        }
    }
    return ulpi_st9_sinr_table{num_layers, num_prb, std::move(values)};
}

int16_t ulpi_st10_ue_tae(float timing_offset_us, uint8_t mu) noexcept
{
    // Tc = 1 / (480 kHz x 4096) s, so 1 us is 1966.08 Tc; one ueTae step is 2^(1 - mu) Tc.
    constexpr double kTcPerUs = 480.0e3 * 4096.0 * 1.0e-6;
    if(mu > kMaxNumerology)
    {
        return ORAN_CMSG_MEAS_VALUE_INVALID;
    }
    return round_clamp_meas(double{timing_offset_us} * kTcPerUs * std::ldexp(1.0, int{mu} - 1), kUeTaeMin,
                            kUeTaeMax);
}

int16_t ulpi_st10_ue_freq_offset(float freq_offset_hz, uint8_t mu) noexcept
{
    // One ueFreqOffset step is 2^(mu - 2) Hz.
    if(mu > kMaxNumerology)
    {
        return ORAN_CMSG_MEAS_VALUE_INVALID;
    }
    return round_clamp_meas(double{freq_offset_hz} * std::ldexp(1.0, 2 - int{mu}), kUeFreqOffsetMin,
                            kUeFreqOffsetMax);
}

int16_t ulpi_st10_ue_layer_power(float power_dbm_per_prb) noexcept
{
    // One ueLayerPower step is 0.1 dB.
    constexpr double kStepsPerDb = 10.0;
    return round_clamp_meas(double{power_dbm_per_prb} * kStepsPerDb, kUeLayerPowerMin, kUeLayerPowerMax);
}

float ulpi_st10_layer_power_dbm_per_prb(float rsrp_db, float ul_gain_calibration_db, uint32_t num_rx_ant,
                                        uint32_t num_layers) noexcept
{
    if(num_rx_ant == 0 || num_layers == 0)
    {
        return std::numeric_limits<float>::quiet_NaN();
    }
    constexpr double kDbPerDecade = 10.0;
    const double     all_res_and_antennas =
        kDbPerDecade * std::log10(static_cast<double>(RU_ULPI_RE_PER_PRB) * static_cast<double>(num_rx_ant));
    const double one_layer = -kDbPerDecade * std::log10(static_cast<double>(num_layers));
    return static_cast<float>(double{rsrp_db} - double{ul_gain_calibration_db} + all_res_and_antennas + one_layer);
}

ulpi_st10_ue_values ulpi_st10_values_from_tv(const ulpi_st10_tv_inputs& tv) noexcept
{
    ulpi_st10_ue_values values{};
    if(tv.timing_offset_us.has_value())
    {
        values.ue_tae = ulpi_st10_ue_tae(*tv.timing_offset_us, tv.mu);
    }
    if(tv.freq_offset_hz.has_value())
    {
        values.ue_freq_offset = ulpi_st10_ue_freq_offset(*tv.freq_offset_hz, tv.mu);
    }
    if(tv.rsrp_db.has_value() && tv.ul_gain_calibration_db.has_value())
    {
        values.ue_layer_power = ulpi_st10_ue_layer_power(ulpi_st10_layer_power_dbm_per_prb(
            *tv.rsrp_db, *tv.ul_gain_calibration_db, tv.num_rx_ant, tv.num_layers));
    }
    return values;
}

std::size_t ulpi_build_st10_message(const oran_cmsg_ul_radio_hdr_fields& hdr, const oran_cmsg_sect10_fields& section,
                                    const ulpi_st10_reports& reports, const ulpi_st10_ue_values& values,
                                    std::size_t num_layers, std::span<uint8_t> out) noexcept
{
    constexpr std::size_t kSectionOffset = sizeof(oran_cmsg_sect10_common_hdr);
    constexpr std::size_t kReportsOffset = kSectionOffset + sizeof(oran_cmsg_sect10);
    constexpr std::size_t kUnit          = ORAN_CMSG_MEAS_DATA_SIZE_UNIT;
    constexpr std::size_t kValueOffset   = sizeof(oran_cmsg_sect10_meas_hdr);

    const std::size_t layer_power_bytes = ulpi_st10_report_bytes(num_layers);
    const std::size_t message_bytes     = kReportsOffset +
                                      (reports.ue_tae ? RU_ULPI_ST10_UE_TAE_REPORT_BYTES : 0U) +
                                      (reports.ue_layer_power ? layer_power_bytes : 0U) +
                                      (reports.ue_freq_offset ? RU_ULPI_ST10_UE_FREQ_OFFSET_REPORT_BYTES : 0U);
    if(hdr.numberOfSections != 1 || !reports.any() || num_layers == 0 || num_layers > RU_MAX_ULPI_LAYERS ||
       out.size() < message_bytes)
    {
        return 0;
    }

    // Reserved fields and padding are zero.
    std::fill_n(out.begin(), message_bytes, uint8_t{0});
    oran_cmsg_sect10_common_hdr_pack(hdr, out.data());
    oran_cmsg_sect10_pack(section, out.data() + kSectionOffset);

    uint8_t* report = out.data() + kReportsOffset;
    if(reports.ue_tae)
    {
        oran_cmsg_sect10_meas_hdr_pack(ORAN_CMSG_MEAS_TYPE_UE_TAE, reports.ue_layer_power || reports.ue_freq_offset,
                                       static_cast<uint16_t>(RU_ULPI_ST10_UE_TAE_REPORT_BYTES / kUnit), report);
        oran_put_be16(report + kValueOffset, static_cast<uint16_t>(values.ue_tae));
        report += RU_ULPI_ST10_UE_TAE_REPORT_BYTES;
    }
    if(reports.ue_layer_power)
    {
        oran_cmsg_sect10_meas_hdr_pack(ORAN_CMSG_MEAS_TYPE_UE_LAYER_POWER, reports.ue_freq_offset,
                                       static_cast<uint16_t>(layer_power_bytes / kUnit), report);
        for(std::size_t layer = 0; layer < num_layers; ++layer)
        {
            oran_put_be16(report + kValueOffset + (layer * RU_ULPI_ST10_VALUE_BYTES),
                          static_cast<uint16_t>(values.ue_layer_power));
        }
        report += layer_power_bytes;
    }
    if(reports.ue_freq_offset)
    {
        // currUeFreqOffset stays 0: current-slot reporting is not enabled.
        oran_cmsg_sect10_meas_hdr_pack(ORAN_CMSG_MEAS_TYPE_UE_FREQ_OFFSET, false,
                                       static_cast<uint16_t>(RU_ULPI_ST10_UE_FREQ_OFFSET_REPORT_BYTES / kUnit), report);
        oran_put_be16(report + kValueOffset, static_cast<uint16_t>(values.ue_freq_offset));
    }
    return message_bytes;
}
