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

#include "doca_flow_obj.hpp"

#ifdef AERIAL_FH_USE_DOCA_FLOW

#include "dpdk.hpp"      // for rte_cpu_to_be_*, RTE_ETHER_TYPE_VLAN, etc.
#include "utils.hpp"     // for THROW_FH, StringBuilder

#include <doca_flow.h>
#include <doca_error.h>
#include <doca_log.h>
#if defined(HAVE_DOCA_FLOW_V1_API) || defined(HAVE_DOCA_FLOW_PIPE_V2_API)
#include <doca_ctsd_flow.h>
#endif
#if defined(HAVE_DOCA_FLOW_CUSTOM_HEADER)
#include "doca_flow_ecpri_match.hpp"
#endif

#include "doca_flow_ecpri_flex.hpp"
#include "doca_obj.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#define TAG "FH.DOCA"

namespace aerial_fh {

namespace {

// Process-wide initialization state. g_initialized is guarded by g_port_mtx
// (not std::once_flag) so doca_flow_obj_destroy() can reset it for hot-plug /
// unit-test reinit.
bool                                                          g_initialized{false};
#if defined(HAVE_DOCA_FLOW_PORT_RESOURCES)
// Counter capacity requested at init. DOCA 3.5 applies it per port
// (doca_flow_port_cfg_set_nr_resources) rather than on the global cfg.
uint32_t                                                      g_nr_counters{1024};
#endif
std::mutex                                                    g_port_mtx;
std::unordered_map<uint16_t, struct doca_flow_port *>         g_ports;
// One root pipe per port. DOCA Flow permits exactly one root pipe per
// (port, domain). When eCPRI flex definitions are active we use a BASIC root
// pipe (NVIDIA flow_psp_ext pattern: pipe-level implicit match + per-entry
// basic_add_entry). Otherwise we use a CONTROL root pipe with
// control_add_entry. Both avoid the "root pipe was already created" error from
// the old one-BASIC-pipe-per-rule design.
struct RootPipeState {
    struct doca_flow_pipe *pipe{nullptr};
    bool                   uses_basic_pipe{false};
};
std::unordered_map<uint16_t, RootPipeState>                   g_root_pipes;
// Per-port set of installed (match + fwd) digests. Used to dedupe identical
// rules - e.g. when ethertype-only eCPRI matching collapses a peer's N
// per-eAxC rules into a single effective HW entry. Bounded by the number of
// unique steering rules per port (small).
// The rule that installed the HW entry owns the digest and erases it in
// ~DocaFlowRule, so Peer::update can reinstall after rx_flow_rules_.clear().
std::unordered_map<uint16_t, std::unordered_set<size_t>>      g_installed_digests;

// Pipe queue used by the wrapper to submit entries. The wrapper is currently
// single-threaded with respect to flow setup, so a single queue is sufficient.
constexpr uint16_t kPipeQueue = 0;

// Default priority for root-pipe entries. Our rules are mutually exclusive
// on match patterns; if a use case ever needs ordering, lift this onto
// DocaFlowFwdSpec.
constexpr uint32_t kDefaultEntryPriority = 0;

// Sentinel for BASIC-pipe pipe-level fwd: per-entry RSS queue is supplied at
// basic_add_entry time (DOCA Flow programming guide, "Changeable RSS").
constexpr int kChangeableRssNrQueues = static_cast<int>(0xFFFFFFFFu);

// BASIC pipe nr_entries
constexpr uint32_t kMaxCellsPerPort   = 64;
constexpr uint32_t kMaxUlEaxcPerCell  = 16;
constexpr uint32_t kMaxDlEaxcPerCell  = 16;
constexpr uint32_t kMaxSrsEaxcPerCell = 64;
constexpr uint32_t kMaxEntriesPerCell =
    (kMaxUlEaxcPerCell + kMaxDlEaxcPerCell + kMaxSrsEaxcPerCell) * 2;  // C-plane RTC and U-plane IQ
constexpr uint32_t kRootBasicPipeMaxEntries = kMaxCellsPerPort * kMaxEntriesPerCell;

// eCPRI ethertype, per the eCPRI Specification v2.0 (IEEE 1914.3). DPDK
// exposes this as RTE_ETHER_TYPE_ECPRI but is not always included in this
// build's rte_ether.h, so define it locally.
constexpr uint16_t kEcpriEtherType = 0xAEFE;

// Default entry-process timeout (microseconds) when waiting for the hardware
// to ack a freshly-installed entry.
constexpr uint64_t kEntryProcessTimeoutUs = 10000;

// DOCA Flow versioned-API selection.
//
// DOCA 3.5 keeps the *_v1 symbols as compatibility shims over the native v2
// engine; those shims accept our rules (every API returns SUCCESS, entries
// reach DOCA_FLOW_ENTRY_STATUS_SUCCESS) but never steer a single packet to
// the target queues. When the v2 entry points are present (DOCA 3.5+),
// program pipes and entries natively with the v2 API end-to-end. In the 3.5
// headers the v2 sub-structs (header_format, tun, parser_meta, rss_cfg, eth,
// vlan, condition, action_descs) are #define aliases of their v1
// counterparts, so the field-level code below is version-agnostic; only
// doca_flow_meta_v2 (+access_index), doca_flow_match_v2, doca_flow_fwd_v2
// (+trim) and doca_flow_actions_v2/monitor_v2 differ structurally.
#if defined(HAVE_DOCA_FLOW_PIPE_V2_API)
using DocaFlowFwdT      = doca_flow_fwd_v2;
using DocaFlowApiMatchT = doca_flow_match_v2;
#elif defined(HAVE_DOCA_FLOW_V1_API)
using DocaFlowFwdT      = doca_flow_fwd_v1;
using DocaFlowApiMatchT = doca_flow_match_v1;
#else
using DocaFlowFwdT      = doca_flow_fwd;
using DocaFlowApiMatchT = doca_flow_match;
#endif

#if defined(HAVE_DOCA_FLOW_CUSTOM_HEADER)
using DocaFlowMatchT = AerialDocaFlowMatch;
#else
using DocaFlowMatchT = DocaFlowApiMatchT;
#endif

#if defined(HAVE_DOCA_FLOW_V1_API) || defined(HAVE_DOCA_FLOW_PIPE_V2_API)
constexpr enum doca_flow_entry_flags kEntryRemoveNoWait = DOCA_FLOW_ENTRY_FLAGS_NO_WAIT;
constexpr uint32_t                   kEntryAddNoWait    = DOCA_FLOW_ENTRY_FLAGS_NO_WAIT;
#else
constexpr uint8_t kEntryRemoveNoWait = DOCA_FLOW_NO_WAIT;
#endif

doca_error_t remove_control_pipe_entry(struct doca_flow_pipe_entry *entry)
{
    return doca_flow_pipe_remove_entry(kPipeQueue, kEntryRemoveNoWait, entry);
}

doca_error_t control_pipe_add_entry(uint16_t                      pipe_queue,
                                    struct doca_flow_pipe          *pipe,
                                    const DocaFlowMatchT           *match,
                                    const DocaFlowMatchT           *match_mask,
                                    uint32_t                        priority,
                                    const DocaFlowFwdT             *fwd,
                                    struct doca_flow_pipe_entry   **entry);

doca_error_t root_pipe_add_entry(bool                           uses_basic_pipe,
                                 uint16_t                       pipe_queue,
                                 struct doca_flow_pipe         *pipe,
                                 const DocaFlowMatchT          *match,
                                 const DocaFlowMatchT          *match_mask,
                                 uint32_t                       priority,
                                 const DocaFlowFwdT            *fwd,
                                 struct doca_flow_pipe_entry  **entry)
{
#if defined(HAVE_DOCA_FLOW_V1_API) || defined(HAVE_DOCA_FLOW_PIPE_V2_API)
#if defined(HAVE_DOCA_FLOW_CUSTOM_HEADER)
    const auto *match_base = reinterpret_cast<const DocaFlowApiMatchT *>(match);
#else
    const auto *match_base = match;
#endif
    if (uses_basic_pipe)
    {
        // BASIC root pipe: per-entry match values only (pipe template declares
        // which fields vary). Mirrors NVIDIA flow_psp_ext_sample.c.
#if defined(HAVE_DOCA_FLOW_PIPE_V2_API)
        return doca_flow_pipe_basic_add_entry_v2(pipe_queue,
                                                 pipe,
                                                 match_base,
                                                 /*action_idx*/ 0,
                                                 /*actions*/    nullptr,
                                                 /*monitor*/    nullptr,
                                                 fwd,
                                                 kEntryAddNoWait,
                                                 /*usr_ctx*/    nullptr,
                                                 entry);
#elif defined(HAVE_DOCA_FLOW_BASIC_ADD_ENTRY_V1)
        return doca_flow_pipe_basic_add_entry_v1(pipe_queue,
                                                 pipe,
                                                 match_base,
                                                 /*action_idx*/ 0,
                                                 /*actions*/    nullptr,
                                                 /*monitor*/    nullptr,
                                                 fwd,
                                                 kEntryAddNoWait,
                                                 /*usr_ctx*/    nullptr,
                                                 entry);
#else
        return DOCA_ERROR_NOT_SUPPORTED;
#endif
    }
#endif

    return control_pipe_add_entry(pipe_queue,
                                  pipe,
                                  match,
                                  match_mask,
                                  priority,
                                  fwd,
                                  entry);
}

doca_error_t control_pipe_add_entry(uint16_t                      pipe_queue,
                                    struct doca_flow_pipe          *pipe,
                                    const DocaFlowMatchT           *match,
                                    const DocaFlowMatchT           *match_mask,
                                    uint32_t                        priority,
                                    const DocaFlowFwdT             *fwd,
                                    struct doca_flow_pipe_entry   **entry)
{
#if defined(HAVE_DOCA_FLOW_V1_API) || defined(HAVE_DOCA_FLOW_PIPE_V2_API)
#if defined(HAVE_DOCA_FLOW_CUSTOM_HEADER)
    // Extended match layout: DocaFlowApiMatchT (doca_flow_match_vX) base +
    // l2_ecpri tail registered via doca_flow_definitions_add_field().
    const auto *match_base      = reinterpret_cast<const DocaFlowApiMatchT *>(match);
    const auto *match_mask_base = reinterpret_cast<const DocaFlowApiMatchT *>(match_mask);
#else
    const auto *match_base      = match;
    const auto *match_mask_base = match_mask;
#endif
#if defined(HAVE_DOCA_FLOW_PIPE_V2_API)
    return doca_flow_pipe_control_add_entry_v2(pipe_queue,
                                               pipe,
                                               match_base,
                                               match_mask_base,
                                               /*condition*/    nullptr,
                                               /*actions*/      nullptr,
                                               /*actions_mask*/ nullptr,
                                               /*action_descs*/ nullptr,
                                               /*monitor*/      nullptr,
                                               priority,
                                               fwd,
                                               /*usr_ctx*/      nullptr,
                                               entry);
#else
    return doca_flow_pipe_control_add_entry_v1(pipe_queue,
                                               pipe,
                                               match_base,
                                               match_mask_base,
                                               /*condition*/    nullptr,
                                               /*actions*/      nullptr,
                                               /*actions_mask*/ nullptr,
                                               /*action_descs*/ nullptr,
                                               /*monitor*/      nullptr,
                                               priority,
                                               fwd,
                                               /*usr_ctx*/      nullptr,
                                               entry);
#endif
#else
    return doca_flow_pipe_control_add_entry(pipe_queue,
                                           priority,
                                           pipe,
                                           match,
                                           match_mask,
                                           /*condition*/    nullptr,
                                           /*actions*/      nullptr,
                                           /*actions_mask*/ nullptr,
                                           /*action_descs*/ nullptr,
                                           /*monitor*/      nullptr,
                                           fwd,
                                           /*usr_ctx*/      nullptr,
                                           entry);
#endif
}

bool ecpri_match_supported(uint16_t /*port_id*/)
{
    // Ethertype-level eCPRI (0xAEFE) is always attempted when match_ecpri is set.
    // Per-eAxC fields (msg_type + pc_id) are added when DOCA 3.4 Custom Header
    // definitions are configured and the parse graph is bound on the port's
    // doca_dev — see doca_flow_ecpri_flex_*().
    return true;
}

void check(doca_error_t result, const char *what)
{
    if (result != DOCA_SUCCESS)
    {
        THROW_FH(EINVAL, StringBuilder() << what << " failed: " << doca_error_get_descr(result));
    }
}

/**
 * Remove a pipe entry only while the port is still registered.
 *
 * If doca_flow_obj_destroy() has already destroyed the root pipe and stopped
 * the port, entry is dangling and doca_flow_pipe_remove_entry must not run.
 * remove_control_pipe_entry submits the request; doca_flow_entries_process
 * waits until the HW entry is gone. The return value is the digest-erasure
 * gate: the caller erases the installed digest only when this returns true.
 * A failed remove or a failed process leaves the digest in place so a later
 * create does not program a second entry while removal is unresolved.
 * Caller must not hold g_port_mtx.
 *
 * @param[in] port_id DPDK port that owns the entry
 * @param[in] entry   Pipe entry to remove; ignored when the port is gone
 * @return true  when the remove request was accepted and
 *               doca_flow_entries_process completed. The caller may erase
 *               the digest.
 * @return false when the port is not registered, remove_control_pipe_entry
 *               failed, or doca_flow_entries_process failed. The digest must
 *               stay installed.
 */
bool remove_entry_if_port_live(uint16_t port_id, struct doca_flow_pipe_entry *entry)
{
    std::lock_guard<std::mutex> lock(g_port_mtx);
    auto it = g_ports.find(port_id);
    if (it == g_ports.end() || it->second == nullptr)
    {
        return false;
    }
    auto rc = remove_control_pipe_entry(entry);
    if (rc != DOCA_SUCCESS)
    {
        NVLOGE_FMT(TAG, AERIAL_INVALID_PARAM_EVENT,
                   "Failed to remove DOCA flow entry on port {}: {}",
                   port_id, doca_error_get_descr(rc));
        return false;
    }
    rc = doca_flow_entries_process(it->second, kPipeQueue, kEntryProcessTimeoutUs, 0);
    if (rc != DOCA_SUCCESS)
    {
        NVLOGE_FMT(TAG, AERIAL_INVALID_PARAM_EVENT,
                   "Failed to complete DOCA flow entry removal on port {}: {}",
                   port_id, doca_error_get_descr(rc));
        return false;
    }
    return true;
}

/**
 * Drop one installed-match digest for a port.
 *
 * Called only after remove_entry_if_port_live() returned true, so the HW
 * entry is gone and a later create of the same match can install again.
 * Caller must not hold g_port_mtx.
 *
 * @param[in] port_id DPDK port whose digest set is updated
 * @param[in] digest  Match digest installed by the rule being destroyed
 */
void erase_installed_digest(uint16_t port_id, size_t digest)
{
    std::lock_guard<std::mutex> lock(g_port_mtx);
    auto it = g_installed_digests.find(port_id);
    if (it == g_installed_digests.end())
    {
        return;
    }
    it->second.erase(digest);
    if (it->second.empty())
    {
        g_installed_digests.erase(it);
    }
}

} // namespace

// ----------------------------------------------------------------------------
// DocaFlowRule
// ----------------------------------------------------------------------------

DocaFlowRule::DocaFlowRule(uint16_t                  port_id,
                           struct doca_flow_pipe       *pipe,
                           struct doca_flow_pipe_entry *entry,
                           size_t                       digest,
                           bool                         owns_digest)
    : port_id_{port_id}, pipe_{pipe}, entry_{entry}, digest_{digest}, owns_digest_{owns_digest}
{
}

DocaFlowRule::~DocaFlowRule()
{
    // Entries on the shared root CONTROL pipe are removed individually; the
    // pipe itself is owned by the port (g_root_pipes) and is torn down by
    // doca_flow_obj_destroy(). pipe_ is therefore typically nullptr in the
    // control-pipe path; we still guard the destroy call for safety in case
    // any legacy callers pass a pipe handle.
    //
    // Gate HW teardown on the port still being registered: destroy() may
    // already have pipe_destroy'd the root and port_stop'd the port, in
    // which case entry_/pipe_ dangle.
    //
    // Erase the digest only after the HW entry is gone. Peer::update clears
    // rx_flow_rules_ and recreates the same matches; a digest left behind
    // makes that recreate a no-op sentinel and UL steering never returns.
    // A duplicate sentinel has entry_ == nullptr and owns_digest_ == false.
    bool removed = false;
    if (entry_ != nullptr)
    {
        removed = remove_entry_if_port_live(port_id_, entry_);
        entry_ = nullptr;
    }
    if (owns_digest_ && removed)
    {
        erase_installed_digest(port_id_, digest_);
        owns_digest_ = false;
    }
    if (pipe_ != nullptr)
    {
        std::lock_guard<std::mutex> lock(g_port_mtx);
        if (g_ports.find(port_id_) != g_ports.end())
        {
            doca_flow_pipe_destroy(pipe_);
        }
        pipe_ = nullptr;
    }
}

// ----------------------------------------------------------------------------
// init / port registration
// ----------------------------------------------------------------------------

void doca_flow_obj_init_once(uint16_t           nr_queues,
                             uint32_t           nr_counters,
                             const std::string &mode_args)
{
    std::lock_guard<std::mutex> lock(g_port_mtx);
    if (g_initialized)
    {
        return;
    }

    // Debug aid: setting AERIAL_FH_DOCA_FLOW_MODE_ARGS in the environment
    // overrides the default mode_args. Useful examples:
    //   - "vnf,sws"            : drop `isolated`, so unmatched packets
    //                            still reach the kernel/default RXQ. Lets
    //                            you confirm via NIC stats whether traffic
    //                            is being dropped by our flow rules vs not
    //                            arriving at all.
    //   - "vnf,hws,isolated"   : try Hardware Steering (faster, but needs
    //                            APIs your DOCA build may not have).
    const char *env = std::getenv("AERIAL_FH_DOCA_FLOW_MODE_ARGS");
    std::string effective_mode = (env != nullptr && env[0] != '\0') ? env : mode_args;

    struct doca_flow_cfg *cfg = nullptr;
    check(doca_flow_cfg_create(&cfg), "doca_flow_cfg_create");

    struct doca_flow_definitions *ecpri_defs = doca_flow_ecpri_flex_create_definitions();
    if (ecpri_defs != nullptr)
    {
        check(doca_flow_cfg_set_definitions(cfg, ecpri_defs),
              "doca_flow_cfg_set_definitions(ecpri)");
        NVLOGI_FMT(TAG, "DOCA Flow eCPRI custom-header definitions registered");
    }

    check(doca_flow_cfg_set_pipe_queues(cfg, nr_queues), "doca_flow_cfg_set_pipe_queues");
#if defined(HAVE_DOCA_FLOW_PORT_RESOURCES)
    // DOCA 3.5 deprecates the process-wide counter pool. Select port mode
    // here; the count is applied on each port cfg before port_start.
    g_nr_counters = nr_counters;
    check(doca_flow_cfg_set_resource_mode(cfg, DOCA_FLOW_RESOURCE_MODE_PORT),
          "doca_flow_cfg_set_resource_mode");
#else
    check(doca_flow_cfg_set_nr_counters(cfg, nr_counters), "doca_flow_cfg_set_nr_counters");
#endif
    check(doca_flow_cfg_set_mode_args(cfg, effective_mode.c_str()), "doca_flow_cfg_set_mode_args");

    auto rc = doca_flow_init(cfg);
    doca_flow_cfg_destroy(cfg);
    check(rc, "doca_flow_init");

    g_initialized = true;
    NVLOGI_FMT(TAG, "DOCA Flow initialized (queues={}, counters={}, mode=\"{}\"{})",
               nr_queues, nr_counters, effective_mode.c_str(),
               env ? " [overridden via AERIAL_FH_DOCA_FLOW_MODE_ARGS]" : "");
}

void doca_flow_obj_destroy()
{
    std::lock_guard<std::mutex> lock(g_port_mtx);

    // Destroy the per-port shared root pipes BEFORE stopping the ports they
    // belong to. doca_flow_port_stop() will free the port and any still-
    // attached pipes become dangling.
    for (auto &kv : g_root_pipes)
    {
        if (kv.second.pipe != nullptr)
        {
            doca_flow_pipe_destroy(kv.second.pipe);
        }
    }
    g_root_pipes.clear();
    g_installed_digests.clear();

    for (auto &kv : g_ports)
    {
        if (kv.second != nullptr)
        {
            doca_flow_port_stop(kv.second);
        }
    }
    g_ports.clear();

    doca_flow_ecpri_flex_destroy();

    if (g_initialized)
    {
        doca_flow_destroy();
        g_initialized = false;
    }

    // GPU RXQs are expected to be destroyed (or recreated) across DOCA Flow
    // reinit; recycle the logical queue-id space so hot-plug / unit tests do
    // not exhaust uint16_t.
    doca_flow_reset_logical_queue_id_allocator();
}

struct doca_flow_port *doca_flow_obj_lookup_port(uint16_t port_id)
{
    std::lock_guard<std::mutex> lock(g_port_mtx);
    auto it = g_ports.find(port_id);
    return it == g_ports.end() ? nullptr : it->second;
}

struct doca_flow_port *doca_flow_obj_register_port(uint16_t         port_id,
                                                   struct doca_dev *ddev)
{
    // Idempotent: re-runs doca_flow_init after destroy() because g_initialized
    // is resettable (unlike std::once_flag).
    doca_flow_obj_init_once();

    std::lock_guard<std::mutex> lock(g_port_mtx);
    auto it = g_ports.find(port_id);
    if (it != g_ports.end())
    {
        return it->second;
    }

    if (ddev == nullptr)
    {
        THROW_FH(EINVAL, StringBuilder() << "doca_flow_obj_register_port(" << port_id
                                         << "): doca_dev is required (engine_port refuses to "
                                            "create a port without a doca_dev or doca_dev_rep)");
    }

    struct doca_flow_port_cfg *port_cfg = nullptr;
    check(doca_flow_port_cfg_create(&port_cfg), "doca_flow_port_cfg_create");

    // Modern DOCA (2.7+) requires both:
    //   1. the numeric DPDK port ID  (set_port_id)  -- "port ID is mandatory"
    //   2. the underlying doca_dev   (set_dev)      -- "either doca_dev or
    //                                                   doca_dev_rep must be provided"
    check(doca_flow_port_cfg_set_port_id(port_cfg, port_id),
          "doca_flow_port_cfg_set_port_id");
    check(doca_flow_port_cfg_set_dev(port_cfg, ddev),
          "doca_flow_port_cfg_set_dev");
#if defined(HAVE_DOCA_FLOW_PORT_RESOURCES)
    try
    {
        check(doca_flow_port_cfg_set_nr_resources(port_cfg,
                                                  DOCA_FLOW_RESOURCE_COUNTER,
                                                  g_nr_counters),
              "doca_flow_port_cfg_set_nr_resources(counter)");
    }
    catch (...)
    {
        doca_flow_port_cfg_destroy(port_cfg);
        throw;
    }
#endif

    try
    {
        doca_flow_ecpri_flex_bind_device(ddev);
    }
    catch (...)
    {
        doca_flow_port_cfg_destroy(port_cfg);
        throw;
    }

    struct doca_flow_port *port = nullptr;
    auto rc = doca_flow_port_start(port_cfg, &port);
    doca_flow_port_cfg_destroy(port_cfg);
    check(rc, "doca_flow_port_start");

    g_ports.emplace(port_id, port);
    NVLOGI_FMT(TAG, "DOCA Flow port {} registered (ddev={:p})",
               port_id, static_cast<void*>(ddev));
    return port;
}

namespace {

// Pipe-level match template for the BASIC root pipe when eCPRI flex definitions
// are active. Implicit mode (NULL mask): fields set to 0xFF are changeable per
// entry; see NVIDIA flow_psp_ext_sample.c.
void fill_root_pipe_match_template(DocaFlowMatchT &pipe_match)
{
    std::memset(&pipe_match, 0, sizeof(pipe_match));
#if defined(HAVE_DOCA_FLOW_CUSTOM_HEADER)
    auto &bm = pipe_match.base;
    std::memset(bm.outer.eth.dst_mac, 0xFF, 6);
    std::memset(bm.outer.eth.src_mac, 0xFF, 6);
    bm.outer.l2_valid_headers               = DOCA_FLOW_L2_VALID_HEADER_VLAN_0;
    bm.outer.eth_vlan[0].tci                = 0xFFFF;
    bm.outer.eth.type                       = 0xFFFF;
    pipe_match.l2_ecpri.common.message_type = 0xFF;
    pipe_match.l2_ecpri.pc_id               = 0xFFFF;
#endif
}

// Pipe-level fwd template for the BASIC root pipe. BASIC pipes reject NULL fwd
// (ENGINE_FWD_NULL_FWD); per-entry queue steering uses changeable RSS.
void fill_root_pipe_fwd_template(DocaFlowFwdT &pipe_fwd)
{
    std::memset(&pipe_fwd, 0, sizeof(pipe_fwd));
    pipe_fwd.type             = DOCA_FLOW_FWD_RSS;
    pipe_fwd.rss_type         = DOCA_FLOW_RESOURCE_TYPE_NON_SHARED;
    pipe_fwd.rss.nr_queues    = kChangeableRssNrQueues;
    pipe_fwd.rss.outer_flags  = 0;
    pipe_fwd.rss.queues_array = nullptr;
}

// Lazily create the per-port root pipe. Must be called with g_port_mtx held.
// When eCPRI flex definitions are configured, creates a BASIC root pipe with an
// implicit l2_ecpri match template (CONTROL pipe rejects that configuration
// with Invalid input at pipe_create). Otherwise creates a CONTROL root pipe.
struct doca_flow_pipe *ensure_root_pipe_locked(uint16_t               port_id,
                                               struct doca_flow_port *port,
                                               bool                  &uses_basic_out)
{
    auto it = g_root_pipes.find(port_id);
    if (it != g_root_pipes.end())
    {
        uses_basic_out = it->second.uses_basic_pipe;
        return it->second.pipe;
    }

#if defined(HAVE_DOCA_FLOW_CUSTOM_HEADER)
    const bool use_basic_pipe = doca_flow_ecpri_flex_is_configured();
#else
    const bool use_basic_pipe = false;
#endif

    struct doca_flow_pipe_cfg *pipe_cfg = nullptr;
    check(doca_flow_pipe_cfg_create(&pipe_cfg, port), "doca_flow_pipe_cfg_create(root)");

    const std::string name = std::string(use_basic_pipe ? "fh_root_basic_p" : "fh_root_ctrl_p")
                             + std::to_string(port_id);
    auto rc = doca_flow_pipe_cfg_set_name(pipe_cfg, name.c_str());
    if (rc == DOCA_SUCCESS)
    {
        rc = doca_flow_pipe_cfg_set_type(pipe_cfg,
                                         use_basic_pipe ? DOCA_FLOW_PIPE_BASIC
                                                        : DOCA_FLOW_PIPE_CONTROL);
    }
    if (rc == DOCA_SUCCESS) rc = doca_flow_pipe_cfg_set_is_root(pipe_cfg, true);

#if defined(HAVE_DOCA_FLOW_V1_API) || defined(HAVE_DOCA_FLOW_PIPE_V2_API)
    if (rc == DOCA_SUCCESS && use_basic_pipe)
    {
        rc = doca_flow_pipe_cfg_set_nr_entries(pipe_cfg, kRootBasicPipeMaxEntries);
        if (rc == DOCA_SUCCESS)
        {
            DocaFlowMatchT pipe_match{};
            fill_root_pipe_match_template(pipe_match);
#if defined(HAVE_DOCA_FLOW_CUSTOM_HEADER)
            const auto *match_base = reinterpret_cast<const DocaFlowApiMatchT *>(&pipe_match);
#else
            const auto *match_base = &pipe_match;
#endif
#if defined(HAVE_DOCA_FLOW_PIPE_V2_API)
            // DOCA 3.5: set the match template natively via the v2 API. The
            // v1 compat shim accepts the template but the resulting pipe
            // never matches packets.
            rc = doca_flow_pipe_cfg_set_match_v2(pipe_cfg, match_base, /*match_mask*/ nullptr);
#else
            rc = doca_flow_pipe_cfg_set_match(pipe_cfg, match_base, /*match_mask*/ nullptr);
#endif
        }
    }
#endif

    if (rc != DOCA_SUCCESS)
    {
        doca_flow_pipe_cfg_destroy(pipe_cfg);
        THROW_FH(EINVAL, StringBuilder()
                             << "Root pipe cfg setter failed on port " << port_id
                             << ": " << doca_error_get_descr(rc));
    }

    struct doca_flow_pipe *pipe = nullptr;
    DocaFlowFwdT             pipe_fwd{};
    DocaFlowFwdT            *pipe_fwd_ptr = nullptr;
    if (use_basic_pipe)
    {
        fill_root_pipe_fwd_template(pipe_fwd);
        pipe_fwd_ptr = &pipe_fwd;
    }
#if defined(HAVE_DOCA_FLOW_PIPE_V2_API)
    // DOCA 3.5: create the pipe natively via the v2 API. fwd_v2 only appends
    // the trim union member; our RSS fields are layout-identical to v1.
    rc = doca_flow_pipe_create_v2(pipe_cfg, pipe_fwd_ptr, /*fwd_miss*/ nullptr, &pipe);
#else
    rc = doca_flow_pipe_create(pipe_cfg, pipe_fwd_ptr, /*fwd_miss*/ nullptr, &pipe);
#endif
    doca_flow_pipe_cfg_destroy(pipe_cfg);
    check(rc, use_basic_pipe ? "doca_flow_pipe_create(root_basic)"
                             : "doca_flow_pipe_create(root_control)");

    g_root_pipes.emplace(port_id, RootPipeState{pipe, use_basic_pipe});
    uses_basic_out = use_basic_pipe;
    NVLOGI_FMT(TAG,
               "DOCA Flow root {} pipe \"{}\" created on port {}{}",
               use_basic_pipe ? "BASIC" : "CONTROL",
               name,
               port_id,
#if defined(HAVE_DOCA_FLOW_CUSTOM_HEADER)
               use_basic_pipe ? " (l2_ecpri implicit match)" : ""
#else
               ""
#endif
    );
    return pipe;
}

} // namespace

// ----------------------------------------------------------------------------
// Pipe + entry construction
// ----------------------------------------------------------------------------

namespace {

// Populate match value + mask from a high-level spec. Returns true if eCPRI
// fields were applied (so the caller can retry without them on failure).
bool fill_match(DocaFlowMatchT          &m,
                DocaFlowMatchT          &mask,
                const DocaFlowMatchSpec &spec,
                struct doca_dev         *ddev,
                bool                     allow_ecpri)
{
    std::memset(&m,    0, sizeof(m));
    std::memset(&mask, 0, sizeof(mask));

#if defined(HAVE_DOCA_FLOW_CUSTOM_HEADER)
    auto &bm    = m.base;
    auto &bmask = mask.base;
#else
    auto &bm    = m;
    auto &bmask = mask;
#endif

    if (spec.match_dst_mac)
    {
        std::memcpy(bm.outer.eth.dst_mac,    spec.dst_mac, 6);
        std::memset(bmask.outer.eth.dst_mac, 0xFF, 6);
    }
    if (spec.match_src_mac)
    {
        std::memcpy(bm.outer.eth.src_mac,    spec.src_mac, 6);
        std::memset(bmask.outer.eth.src_mac, 0xFF, 6);
    }

    // DOCA Flow L2 model:
    //   - The VLAN_0 valid-header flag implies the wire-format outer ethertype
    //     is 0x8100; we do NOT set outer.eth.type = 0x8100 (that field is the
    //     post-VLAN / inner ethertype in DOCA's view).
    //   - The post-VLAN ethertype (or the unencapsulated outer ethertype when
    //     no VLAN is present) goes into outer.eth.type.
    //
    // When the caller asks for eCPRI matching, we set the post-VLAN ethertype
    // to the eCPRI value (0xAEFE). When DOCA 3.4 Custom Header support is
    // active on the port's doca_dev, l2_ecpri.message_type + l2_ecpri.pc_id
    // are also matched for per-eAxC HW steering.
    const bool want_ecpri_ethertype = spec.match_ecpri && allow_ecpri;

    if (spec.has_vlan)
    {
        bm.outer.l2_valid_headers    = DOCA_FLOW_L2_VALID_HEADER_VLAN_0;
        bmask.outer.l2_valid_headers = DOCA_FLOW_L2_VALID_HEADER_VLAN_0;
        bm.outer.eth_vlan[0].tci    = rte_cpu_to_be_16(spec.vlan_tci);
        bmask.outer.eth_vlan[0].tci = rte_cpu_to_be_16(0xFFFF);

        if (want_ecpri_ethertype)
        {
            bm.outer.eth.type    = rte_cpu_to_be_16(kEcpriEtherType);
            bmask.outer.eth.type = rte_cpu_to_be_16(0xFFFF);
        }
    }
    else
    {
        // No VLAN: outer.eth.type is the wire ethertype. Caller's
        // outer_ethertype takes precedence; if they ask for eCPRI without
        // specifying one, we substitute the eCPRI ethertype.
        uint16_t et = spec.outer_ethertype;
        if (want_ecpri_ethertype)
        {
            et = kEcpriEtherType;
        }
        if (et != 0)
        {
            bm.outer.eth.type    = rte_cpu_to_be_16(et);
            bmask.outer.eth.type = rte_cpu_to_be_16(0xFFFF);
        }
    }

#if defined(HAVE_DOCA_FLOW_CUSTOM_HEADER)
    doca_flow_ecpri_flex_fill_match(m,
                                    mask,
                                    ddev,
                                    spec.match_ecpri && allow_ecpri,
                                    spec.ecpri_msg_type,
                                    spec.ecpri_pc_id);
#else
    (void) spec.ecpri_msg_type;
    (void) spec.ecpri_pc_id;
    (void) ddev;
#endif
    return want_ecpri_ethertype;
}

// FNV-1a hash over arbitrary bytes - good enough as a dedup key (we only
// care about collision avoidance among the handful of steering rules we
// install per port).
size_t fnv1a_hash(const void *data, size_t len, size_t seed = 0xcbf29ce484222325ULL)
{
    constexpr size_t prime = 0x100000001b3ULL;
    auto *p = static_cast<const unsigned char *>(data);
    size_t h = seed;
    for (size_t i = 0; i < len; ++i)
    {
        h ^= p[i];
        h *= prime;
    }
    return h;
}

// Compute a stable digest for (match, mask, fwd-action, queue) so identical
// rules collapse to the same key.
size_t rule_digest(const DocaFlowMatchT    &m,
                   const DocaFlowMatchT    &mask,
                   const DocaFlowFwdSpec   &fwd_spec)
{
    size_t h = fnv1a_hash(&m,    sizeof(m));
    h        = fnv1a_hash(&mask, sizeof(mask), h);
    auto action_v = static_cast<int>(fwd_spec.action);
    h        = fnv1a_hash(&action_v,           sizeof(action_v),           h);
    h        = fnv1a_hash(&fwd_spec.queue_idx, sizeof(fwd_spec.queue_idx), h);
    return h;
}

void fill_fwd_queue(DocaFlowFwdT         &fwd,
                    uint16_t             *queue_storage,
                    uint16_t              queue_idx)
{
    std::memset(&fwd, 0, sizeof(fwd));
    fwd.type                = DOCA_FLOW_FWD_RSS;
    // MUST set rss_type explicitly. If left at the default (0 / SHARED),
    // DOCA Flow's HWS pipeline treats fwd.rss.queues_array entries as
    // shared-resource logical IDs and the pipe build fails with
    //   "logical queue id <N> not exist"
    // for whatever happens to be in the union memory at that offset.
    fwd.rss_type            = DOCA_FLOW_RESOURCE_TYPE_NON_SHARED;
    queue_storage[0]        = queue_idx;
    fwd.rss.queues_array    = queue_storage;
    fwd.rss.nr_queues       = 1;
    // outer_flags=0 + nr_queues=1 means "no RSS hashing, deliver all matched
    // packets to queues_array[0]" - exactly the per-queue steering behavior
    // we get from the legacy rte_flow_action_queue path.
    fwd.rss.outer_flags     = 0;
}

DocaFlowRuleUnique create_rule_attempt(uint16_t                 port_id,
                                       struct doca_flow_port   *port,
                                       struct doca_dev         *ddev,
                                       const DocaFlowMatchSpec &spec,
                                       const DocaFlowFwdSpec   &fwd_spec,
                                       const std::string       &entry_name,
                                       bool                     allow_ecpri)
{
    DocaFlowMatchT match{}, match_mask{};
    fill_match(match, match_mask, spec, ddev, allow_ecpri);

    uint16_t     queues[2] = {0, 0};
    DocaFlowFwdT fwd{};

    switch (fwd_spec.action)
    {
    case DocaFlowAction::FORWARD_TO_QUEUE:
        fill_fwd_queue(fwd, queues, fwd_spec.queue_idx);
        break;
    case DocaFlowAction::MIRROR_AND_FORWARD:
        // Best-effort: primary forward only. See TODO below for the shared
        // mirror resource that's required to actually copy to the mirror queue.
        fill_fwd_queue(fwd, queues, fwd_spec.queue_idx);
        NVLOGW_FMT(TAG, "MIRROR_AND_FORWARD: mirror queue {} ignored; "
                        "DOCA Flow mirror resource not yet implemented. "
                        "pdump capture will receive no traffic.",
                   fwd_spec.mirror_queue_idx);
        // TODO: bind a DOCA_FLOW_SHARED_RESOURCE_MIRROR to this port and
        // attach via doca_flow_monitor.shared_mirror_id so a copy is sent to
        // fwd_spec.mirror_queue_idx. Without this the mirror path degrades to
        // a no-op (primary forward still works).
        break;
    case DocaFlowAction::DROP:
        fwd.type = DOCA_FLOW_FWD_DROP;
        break;
    }

    // Resolve / lazily create the shared root pipe under the same lock that
    // guards g_ports / g_root_pipes. Also dedupe identical rules - this
    // matters when ethertype-only eCPRI matching collapses peer.cpp's per-eAxC
    // loop into N identical (match, queue) tuples. Returning a no-op rule for
    // duplicates avoids HW double-install errors and keeps peer.cpp untouched.
    struct doca_flow_pipe *root_pipe = nullptr;
    bool                   uses_basic_pipe = false;
    const size_t           digest          = rule_digest(match, match_mask, fwd_spec);
    {
        std::lock_guard<std::mutex> lock(g_port_mtx);
        root_pipe = ensure_root_pipe_locked(port_id, port, uses_basic_pipe);
        auto &set = g_installed_digests[port_id];
        if (set.find(digest) != set.end())
        {
            NVLOGD_FMT(TAG, "DOCA Flow entry \"{}\" on port {} -> queue {} "
                            "duplicates an existing rule (digest=0x{:016x}); skipping install",
                       entry_name, port_id, fwd_spec.queue_idx, digest);
            // Sentinel owns nothing. Destruction must not erase the digest;
            // the first installer still holds the HW entry.
            return std::make_unique<DocaFlowRule>(port_id, /*pipe=*/nullptr, /*entry=*/nullptr,
                                                  /*digest=*/0, /*owns_digest=*/false);
        }
    }

    struct doca_flow_pipe_entry *entry = nullptr;
    auto rc = root_pipe_add_entry(uses_basic_pipe,
                                  kPipeQueue,
                                  root_pipe,
                                  &match,
                                  &match_mask,
                                  kDefaultEntryPriority,
                                  &fwd,
                                  &entry);
    if (rc != DOCA_SUCCESS)
    {
        // Caller may want to retry without eCPRI; mirror the rte_flow fallback
        // contract so peer.cpp/flow.cpp logic stays structurally familiar.
        const char *descr = doca_error_get_descr(rc);
        if (allow_ecpri && descr != nullptr && std::strstr(descr, "parser") != nullptr)
        {
            return nullptr; // signal eCPRI-fallback retry
        }
        THROW_FH(EINVAL, StringBuilder()
                             << (uses_basic_pipe ? "doca_flow_pipe_basic_add_entry"
                                                 : "doca_flow_pipe_control_add_entry")
                             << " failed for \"" << entry_name
                             << "\" on port " << port_id << ": " << (descr ? descr : "unknown"));
    }

    rc = doca_flow_entries_process(port, kPipeQueue, kEntryProcessTimeoutUs, 0);
    if (rc != DOCA_SUCCESS)
    {
        (void) remove_control_pipe_entry(entry);
        THROW_FH(EINVAL, StringBuilder()
                             << "doca_flow_entries_process failed for \"" << entry_name
                             << "\" on port " << port_id << ": " << doca_error_get_descr(rc));
    }

    // Verify the entry actually committed to HW. A SUCCESS here is the only
    // proof DOCA Flow has the rule programmed; IN_PROCESS / ERROR means
    // packets are silently being dropped by HWS even though the API didn't
    // fail. Signature in this DOCA build returns the status directly.
    enum doca_flow_entry_status status = doca_flow_pipe_entry_get_status(entry);
    if (status != DOCA_FLOW_ENTRY_STATUS_SUCCESS)
    {
        (void) remove_control_pipe_entry(entry);
        THROW_FH(EINVAL, StringBuilder()
                             << "DOCA Flow entry \"" << entry_name
                             << "\" not in SUCCESS state after process: status="
                             << static_cast<int>(status));
    }

    NVLOGI_FMT(TAG,
               "Installed DOCA Flow entry \"{}\" on port {} -> queue {} "
               "(pipe={}, action={}, has_vlan={}, vlan_tci=0x{:04x}, match_ecpri={}, "
               "ecpri_msg_type=0x{:02x}, ecpri_pc_id={}, per_eaxc_hw={})",
               entry_name, port_id, fwd_spec.queue_idx,
               uses_basic_pipe ? "BASIC" : "CONTROL",
               static_cast<int>(fwd_spec.action),
               static_cast<int>(spec.has_vlan), spec.vlan_tci,
               static_cast<int>(spec.match_ecpri),
               spec.ecpri_msg_type, spec.ecpri_pc_id,
               static_cast<int>(doca_flow_ecpri_flex_is_active_on_device(ddev)));

    {
        std::lock_guard<std::mutex> lock(g_port_mtx);
        g_installed_digests[port_id].insert(digest);
    }

    // The entry's parent pipe is the shared root; DocaFlowRule does NOT own
    // it. Pass nullptr for the pipe to make ownership explicit. This rule
    // owns the digest inserted above.
    return std::make_unique<DocaFlowRule>(port_id, /*pipe=*/nullptr, entry, digest,
                                          /*owns_digest=*/true);
}

} // namespace

DocaFlowRuleUnique doca_flow_obj_create_rule(uint16_t                  port_id,
                                             struct doca_dev          *ddev,
                                             const DocaFlowMatchSpec  &spec,
                                             const DocaFlowFwdSpec    &fwd_spec,
                                             const std::string        &pipe_name)
{
    auto *port = doca_flow_obj_register_port(port_id, ddev);
    if (port == nullptr)
    {
        THROW_FH(EINVAL, StringBuilder() << "DOCA Flow port " << port_id << " not registered");
    }

    const bool want_ecpri = spec.match_ecpri && ecpri_match_supported(port_id);
    auto rule = create_rule_attempt(port_id, port, ddev, spec, fwd_spec, pipe_name, want_ecpri);
    if (rule)
    {
        return rule;
    }

    // Fallback: retry without eCPRI matching (parser not available).
    NVLOGW_FMT(TAG, "eCPRI parser not available for pipe \"{}\" on port {}, retrying without eCPRI",
               pipe_name.c_str(), port_id);
    rule = create_rule_attempt(port_id, port, ddev, spec, fwd_spec, pipe_name, false);
    if (!rule)
    {
        THROW_FH(EINVAL, StringBuilder()
                             << "Failed to create DOCA flow pipe \"" << pipe_name
                             << "\" on port " << port_id);
    }
    return rule;
}

} // namespace aerial_fh

#endif // AERIAL_FH_USE_DOCA_FLOW
