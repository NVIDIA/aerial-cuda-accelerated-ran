/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "doca_flow_ecpri_flex.hpp"

#ifdef AERIAL_FH_USE_DOCA_FLOW
#ifdef HAVE_DOCA_FLOW_CUSTOM_HEADER

#include "dpdk.hpp"  // rte_cpu_to_be_16 — include before DOCA (C headers)
#include "utils.hpp" // THROW_FH, StringBuilder

#include <doca_dev.h>
#include <doca_error.h>
#include <doca_flow.h>
#include <doca_flow_custom_header.h>
#include <doca_flow_custom_header_graph.h>
#include <doca_flow_definitions.h>
#if defined(HAVE_DOCA_FLOW_V1_API) || defined(HAVE_DOCA_FLOW_PIPE_V2_API)
#include <doca_ctsd_flow.h>
#endif

#include "doca_flow_ecpri_match.hpp"

#include <cstddef>
#include <mutex>
#include <unordered_set>

namespace aerial_fh {

namespace {

constexpr uint16_t kEcpriEtherType = 0xAEFE;

struct app_ecpri_opcodes {
    const char *message_type_match;
    const char *message_type_valid;
    const char *message_type_action;
    const char *pc_id_match;
    const char *pc_id_valid;
    const char *pc_id_action;
};

std::mutex                              g_mtx;
bool                                    g_configured{false};
struct doca_flow_custom_header         *g_ecpri_ch{nullptr};
struct doca_flow_custom_header_graph   *g_ecpri_graph{nullptr};
struct doca_flow_definitions           *g_definitions{nullptr};
app_ecpri_opcodes                       g_opcodes{};
std::unordered_set<struct doca_dev *>   g_bound_devs;

void check(doca_error_t rc, const char *what)
{
    if (rc != DOCA_SUCCESS)
    {
        THROW_FH(EINVAL, StringBuilder() << what << " failed: " << doca_error_get_descr(rc));
    }
}

#define DEFS_REG_FIELD(defs, opcode_str, struct_name, field)                                       \
    do                                                                                             \
    {                                                                                              \
        check(doca_flow_definitions_add_field(                                                     \
                  (defs),                                                                          \
                  (opcode_str),                                                                    \
                  static_cast<int>(offsetof(struct_name, field)),                                  \
                  static_cast<int>(sizeof(((struct_name *) nullptr)->field))),                     \
              "doca_flow_definitions_add_field(" #field ")");                                      \
    } while (0)

static void create_ecpri_custom_header(struct doca_flow_custom_header **ecpri_ch,
                                       struct app_ecpri_opcodes       *field_names)
{
    struct doca_flow_custom_header_sampler *message_type_sampler;
    struct doca_flow_custom_header_sampler *pc_id_sampler;

    check(doca_flow_custom_header_create(ecpri_ch), "doca_flow_custom_header_create");

    // ConnectX / DPDK mlx5 eCPRI flex parser uses an 8-byte window: 4-byte common
    // header + first 4 bytes of the message header (pc_id lives at bytes 4-5).
    // A 32-bit length leaves the pc_id sampler outside the header and HW ignores
    // flex match fields (msg_type appears in SW logs but not in the EM key).
    check(doca_flow_custom_header_length_field_set_fixed_length(*ecpri_ch, 64),
          "doca_flow_custom_header_length_field_set_fixed_length");

    // Do not configure next_hdr / outgoing FLEX arcs: ORAN eCPRI is L2-only
    // and ConnectX does not support FLEX -> IP parse-graph destinations. Match
    // fields (msg_type, pc_id) come from samplers below, not from post-eCPRI
    // parser continuation.

    // Sampler: eCPRI message_type, byte 1.
    check(doca_flow_custom_header_sampler_create(*ecpri_ch, &message_type_sampler),
          "doca_flow_custom_header_sampler_create(message_type)");
    check(doca_flow_custom_header_sampler_set_offset(message_type_sampler, 8),
          "doca_flow_custom_header_sampler_set_offset(message_type)");
    check(doca_flow_custom_header_sampler_set_length(message_type_sampler, 8),
          "doca_flow_custom_header_sampler_set_length(message_type)");
    check(doca_flow_custom_header_sampler_get_match_definition(message_type_sampler,
                                                               &field_names->message_type_match),
          "doca_flow_custom_header_sampler_get_match_definition(message_type)");
    check(doca_flow_custom_header_sampler_get_valid_bit_definition(message_type_sampler,
                                                                   &field_names->message_type_valid),
          "doca_flow_custom_header_sampler_get_valid_bit_definition(message_type)");
    check(doca_flow_custom_header_sampler_get_action_definition(message_type_sampler,
                                                                &field_names->message_type_action),
          "doca_flow_custom_header_sampler_get_action_definition(message_type)");

    // Sampler: eCPRI pc_id (eAxC), bytes 4-5 — immediately after common header.
    check(doca_flow_custom_header_sampler_create(*ecpri_ch, &pc_id_sampler),
          "doca_flow_custom_header_sampler_create(pc_id)");
    check(doca_flow_custom_header_sampler_set_offset(pc_id_sampler, 32),
          "doca_flow_custom_header_sampler_set_offset(pc_id)");
    check(doca_flow_custom_header_sampler_set_length(pc_id_sampler, 16),
          "doca_flow_custom_header_sampler_set_length(pc_id)");
    check(doca_flow_custom_header_sampler_get_match_definition(pc_id_sampler, &field_names->pc_id_match),
          "doca_flow_custom_header_sampler_get_match_definition(pc_id)");
    check(doca_flow_custom_header_sampler_get_valid_bit_definition(pc_id_sampler, &field_names->pc_id_valid),
          "doca_flow_custom_header_sampler_get_valid_bit_definition(pc_id)");
    check(doca_flow_custom_header_sampler_get_action_definition(pc_id_sampler, &field_names->pc_id_action),
          "doca_flow_custom_header_sampler_get_action_definition(pc_id)");
}

static void add_ecpri_input_arc(const char                                 *arc_name,
                               enum doca_flow_custom_header_graph_node_type src_node,
                               uint32_t                                    field_data)
{
    struct doca_flow_custom_header_graph_arc *arc = nullptr;
    auto rc = doca_flow_custom_header_graph_arc_create(g_ecpri_graph, &arc);
    if (rc != DOCA_SUCCESS)
    {
        THROW_FH(EINVAL, StringBuilder() << "doca_flow_custom_header_graph_arc_create(" << arc_name
                                         << ") failed: " << doca_error_get_descr(rc));
    }
    rc = doca_flow_custom_header_graph_arc_set_src(arc, src_node, field_data, nullptr);
    if (rc != DOCA_SUCCESS)
    {
        THROW_FH(EINVAL, StringBuilder() << "doca_flow_custom_header_graph_arc_set_src(" << arc_name
                                         << ") failed: " << doca_error_get_descr(rc));
    }
    rc = doca_flow_custom_header_graph_arc_set_dst(arc,
                                                   DOCA_FLOW_CUSTOM_HEADER_GRAPH_NODE_FLEX,
                                                   g_ecpri_ch);
    if (rc != DOCA_SUCCESS)
    {
        THROW_FH(EINVAL, StringBuilder() << "doca_flow_custom_header_graph_arc_set_dst(" << arc_name
                                         << ") failed: " << doca_error_get_descr(rc));
    }
    NVLOGI_FMT("FH.DOCA", "eCPRI flex parse arc \"{}\" added (node={}, field_data=0x{:08x})",
               arc_name, static_cast<int>(src_node), field_data);
}

static void ensure_parse_graph_locked()
{
    if (g_ecpri_graph != nullptr)
    {
        return;
    }

    check(doca_flow_custom_header_graph_create(&g_ecpri_graph),
          "doca_flow_custom_header_graph_create");

    // ORAN fronthaul is L2 eCPRI only — do not add FLEX -> IP outgoing arcs;
    // ConnectX rejects IP (node type 2) as a parse-graph destination.
    //
    // DOCA 3.4 custom-header graph nodes are MAC / L3 / L4 / FLEX only; there is
    // no VLAN graph node. Standard 802.1Q (0x8100) is parsed by the native fixed
    // parser ("MAC w VLAN"). The flex arc below keys on the post-VLAN inner
    // ethertype (0xAEFE) from DOCA_FLOW_CUSTOM_HEADER_GRAPH_NODE_MAC, which is
    // the NVIDIA sample pattern for L2 eCPRI.
    add_ecpri_input_arc("mac_to_ecpri",
                        DOCA_FLOW_CUSTOM_HEADER_GRAPH_NODE_MAC,
                        kEcpriEtherType);
}

static void register_ecpri_definitions(struct doca_flow_definitions *defs)
{
    DEFS_REG_FIELD(defs, g_opcodes.message_type_match,  AerialDocaFlowMatch,   l2_ecpri.common.message_type);
    DEFS_REG_FIELD(defs, g_opcodes.message_type_valid,  AerialDocaFlowMatch,   l2_ecpri.valid);
    DEFS_REG_FIELD(defs, g_opcodes.message_type_action, AerialDocaFlowActions, l2_ecpri.message_type);

    DEFS_REG_FIELD(defs, g_opcodes.pc_id_match,  AerialDocaFlowMatch,   l2_ecpri.pc_id);
    DEFS_REG_FIELD(defs, g_opcodes.pc_id_valid,  AerialDocaFlowMatch,   l2_ecpri.pc_id_valid);
    DEFS_REG_FIELD(defs, g_opcodes.pc_id_action, AerialDocaFlowActions, l2_ecpri.pc_id);
}

// Caller must hold g_mtx. Used by the public destroy() and by create_definitions()
// catch paths that already own the lock (std::mutex is not recursive).
static void destroy_locked()
{
    g_bound_devs.clear();

    if (g_ecpri_graph != nullptr)
    {
        doca_flow_custom_header_graph_destroy(g_ecpri_graph);
        g_ecpri_graph = nullptr;
    }
    if (g_ecpri_ch != nullptr)
    {
        doca_flow_custom_header_destroy(g_ecpri_ch);
        g_ecpri_ch = nullptr;
    }
    if (g_definitions != nullptr)
    {
        doca_flow_definitions_destroy(g_definitions);
        g_definitions = nullptr;
    }

    g_opcodes = {};
    g_configured = false;
}

} // namespace

bool doca_flow_ecpri_flex_is_configured()
{
    std::lock_guard<std::mutex> lock(g_mtx);
    return g_configured;
}

bool doca_flow_ecpri_flex_is_active_on_device(struct doca_dev *ddev)
{
    if (ddev == nullptr)
    {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_mtx);
    return g_configured && g_bound_devs.find(ddev) != g_bound_devs.end();
}

struct doca_flow_definitions *doca_flow_ecpri_flex_create_definitions()
{
    std::lock_guard<std::mutex> lock(g_mtx);
    if (g_configured)
    {
        return g_definitions;
    }

    try
    {
        create_ecpri_custom_header(&g_ecpri_ch, &g_opcodes);

        struct doca_flow_definitions_cfg *defs_cfg = nullptr;
        check(doca_flow_definitions_cfg_create(&defs_cfg), "doca_flow_definitions_cfg_create");
        check(doca_flow_definitions_create(defs_cfg, &g_definitions), "doca_flow_definitions_create");
        doca_flow_definitions_cfg_destroy(defs_cfg);

        register_ecpri_definitions(g_definitions);
        g_configured = true;
        NVLOGI_FMT("FH.DOCA",
                   "eCPRI custom header created (8-byte flex window, msg_type=\"{}\", "
                   "pc_id=\"{}\", valid=\"{}\")",
                   g_opcodes.message_type_match ? g_opcodes.message_type_match : "(null)",
                   g_opcodes.pc_id_match ? g_opcodes.pc_id_match : "(null)",
                   g_opcodes.message_type_valid ? g_opcodes.message_type_valid : "(null)");
        return g_definitions;
    }
    catch (...)
    {
        NVLOGW_FMT("FH.DOCA",
                   "eCPRI custom-header setup failed; DOCA Flow will use ethertype-only eCPRI "
                   "matching (per-eAxC HW steering unavailable)");
        destroy_locked();
        return nullptr;
    }
}

void doca_flow_ecpri_flex_bind_device(struct doca_dev *ddev)
{
    if (ddev == nullptr)
    {
        return;
    }

    std::lock_guard<std::mutex> lock(g_mtx);
    if (!g_configured)
    {
        return;
    }
    if (g_bound_devs.find(ddev) != g_bound_devs.end())
    {
        return;
    }

    ensure_parse_graph_locked();
    auto rc = doca_flow_custom_header_graph_bind(g_ecpri_graph, ddev);
    if (rc != DOCA_SUCCESS)
    {
        NVLOGW_FMT("FH.DOCA",
                   "eCPRI flex parse graph bind failed (per-eAxC HW match unavailable, "
                   "falling back to ethertype-only): {}",
                   doca_error_get_descr(rc));
        return;
    }

    g_bound_devs.insert(ddev);
    NVLOGI_FMT("FH.DOCA",
               "eCPRI flex parse graph bound (msg_type + pc_id matching enabled on device {:p})",
               static_cast<void *>(ddev));
}

void doca_flow_ecpri_flex_fill_match(AerialDocaFlowMatch &match,
                                    AerialDocaFlowMatch &mask,
                                    struct doca_dev     *ddev,
                                    bool                 match_ecpri,
                                    uint8_t              ecpri_msg_type,
                                    uint16_t             ecpri_pc_id)
{
    if (!match_ecpri || !doca_flow_ecpri_flex_is_active_on_device(ddev))
    {
        return;
    }

    match.l2_ecpri.common.message_type = ecpri_msg_type;
    mask.l2_ecpri.common.message_type  = 0xFF;

    match.l2_ecpri.pc_id = rte_cpu_to_be_16(ecpri_pc_id);
    mask.l2_ecpri.pc_id  = 0xFFFF;
}

void doca_flow_ecpri_flex_destroy()
{
    std::lock_guard<std::mutex> lock(g_mtx);
    destroy_locked();
}

} // namespace aerial_fh

#else // !HAVE_DOCA_FLOW_CUSTOM_HEADER

namespace aerial_fh {

bool doca_flow_ecpri_flex_is_configured()
{
    return false;
}

bool doca_flow_ecpri_flex_is_active_on_device(struct doca_dev *)
{
    return false;
}

struct doca_flow_definitions *doca_flow_ecpri_flex_create_definitions()
{
    return nullptr;
}

void doca_flow_ecpri_flex_bind_device(struct doca_dev *) {}

void doca_flow_ecpri_flex_destroy() {}

} // namespace aerial_fh

#endif // HAVE_DOCA_FLOW_CUSTOM_HEADER
#endif // AERIAL_FH_USE_DOCA_FLOW
