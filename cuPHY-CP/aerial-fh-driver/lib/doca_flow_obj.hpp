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

#ifndef AERIAL_FH_DOCA_FLOW_OBJ_HPP__
#define AERIAL_FH_DOCA_FLOW_OBJ_HPP__

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef AERIAL_FH_USE_DOCA_FLOW
#include <doca_flow.h>
#else
// Forward declare DOCA Flow opaque types so headers including this file still
// compile when the DOCA Flow SDK component is not installed. The actual
// wrapper functions return/expect these pointers but their bodies are
// compiled only when AERIAL_FH_USE_DOCA_FLOW is defined.
struct doca_flow_port;
struct doca_flow_pipe;
struct doca_flow_pipe_entry;
#endif

// doca_dev is forward-declared in doca_dev.h; forward-declare here to avoid
// pulling that header into peer.cpp/flow.cpp just for the wrapper signature.
struct doca_dev;

namespace aerial_fh {

// Action a DOCA Flow rule should take when its match is hit.
enum class DocaFlowAction {
    FORWARD_TO_QUEUE,   // forward matched packets to a single DPDK Rx queue (HWS RSS w/ 1 queue)
    MIRROR_AND_FORWARD, // forward to primary queue, mirror copy to mirror_queue (best-effort)
    DROP,
};

// L2/eCPRI match descriptor used by the wrapper to build a doca_flow_match.
// All fields are in host byte order; the wrapper converts to BE where needed.
struct DocaFlowMatchSpec {
    // Ethernet
    uint8_t  dst_mac[6]{};
    uint8_t  src_mac[6]{};
    bool     match_dst_mac{false};
    bool     match_src_mac{false};

    // VLAN
    bool     has_vlan{false};
    uint16_t vlan_tci{0};

    // Optional outer ethertype (host byte order); 0 = ignore
    uint16_t outer_ethertype{0};

    // eCPRI matching (optional). Requires DOCA 3.4 Custom Header + flex parse
    // graph bound on the port's doca_dev (PROG_PARSE_GRAPH=1 on the NIC).
    // When unavailable, the wrapper retries without eCPRI fields and falls
    // back to ethertype-only matching (0xAEFE), mirroring the rte_flow path.
    bool     match_ecpri{false};
    uint8_t  ecpri_msg_type{0};
    uint16_t ecpri_pc_id{0};
};

// Forward + action descriptor.
struct DocaFlowFwdSpec {
    DocaFlowAction action{DocaFlowAction::FORWARD_TO_QUEUE};
    uint16_t       queue_idx{0};        // primary DPDK Rx queue index
    uint16_t       mirror_queue_idx{0}; // only used for MIRROR_AND_FORWARD
};

// Opaque handle managing the lifetime of a single DOCA Flow rule
// (a pipe + the entry installed in it). When destroyed the entry is removed
// and the pipe destroyed, freeing all backing resources.
//
// owns_digest is set only on the rule that installed the HW entry. Its
// destructor erases that digest so a later Peer::update / OAM rebind can
// install the same match again. A duplicate sentinel (entry == nullptr)
// must not own the digest; the first installer does.
class DocaFlowRule {
public:
    DocaFlowRule(uint16_t port_id,
                 struct doca_flow_pipe *pipe,
                 struct doca_flow_pipe_entry *entry,
                 std::size_t digest = 0,
                 bool owns_digest = false);
    ~DocaFlowRule();

    DocaFlowRule(const DocaFlowRule &)            = delete;
    DocaFlowRule &operator=(const DocaFlowRule &) = delete;

    uint16_t get_port_id() const { return port_id_; }

private:
    uint16_t                     port_id_;
    struct doca_flow_pipe       *pipe_{nullptr};
    struct doca_flow_pipe_entry *entry_{nullptr};
    std::size_t                  digest_{0};          //!< Hash of the installed match. Erased only after HW removal completes.
    bool                         owns_digest_{false}; //!< True only on the rule that installed the HW entry. A duplicate sentinel must leave this false.
};

using DocaFlowRuleUnique = std::unique_ptr<DocaFlowRule>;

// Initialize DOCA Flow exactly once for the process. Safe to call multiple
// times; subsequent calls are no-ops.
//
// nr_queues is the number of pipe queues to allocate; one is reserved per
// thread that will submit rules. Use 1 unless flow rules are added from many
// threads.
//
// mode_args controls which DOCA Flow steering engine is used:
//   "vnf,hws,isolated"  - Hardware Steering. Lowest latency for flow
//                         install/teardown but DOCA Flow HWS programs the
//                         firmware directly and only knows about RX queues
//                         registered via rte_eth_dev_configure +
//                         rte_eth_rx_queue_setup. GPUNetIO-managed
//                         doca_eth_rxq queues are NOT visible to HWS in
//                         DOCA versions that lack doca_eth_rxq_get_flow_queue_id().
//   "vnf,sws,isolated"  - Software (DV-based) Steering. Goes through the
//                         mlx5 PMD which consults
//                         rte_pmd_mlx5_external_rx_queue_id_map(), so the
//                         GPUNetIO "external" queue ids (MLX5_EXTERNAL_RX_QUEUE_ID_MIN+N)
//                         are resolved correctly. Slower install/teardown
//                         but unchanged data-plane performance (steering
//                         decisions still happen in HW once the rule is
//                         programmed).
//
// We default to "sws" because this codebase exclusively uses GPUNetIO RX
// queues and HWS cannot steer to them on the installed DOCA SDK.
void doca_flow_obj_init_once(uint16_t nr_queues = 1,
                             uint32_t nr_counters = 1024,
                             const std::string &mode_args = "vnf,sws,isolated");

// Tear down DOCA Flow (process-global). Optional - called from fronthaul
// shutdown if needed.
void doca_flow_obj_destroy();

// Idempotent per-port start. Returns the doca_flow_port handle owned by the
// wrapper. The handle remains valid for the lifetime of the process (until
// doca_flow_obj_destroy()).
//
// ddev must be the doca_dev that was used to probe this DPDK port_id
// (Nic::get_doca_dev()). DOCA Flow validates the (port_id, ddev) pairing
// internally and refuses to start the port without one of them.
struct doca_flow_port *doca_flow_obj_register_port(uint16_t port_id,
                                                   struct doca_dev *ddev);

// Look up the doca_flow_port for an already-registered port_id. Returns
// nullptr if the port has not been registered.
struct doca_flow_port *doca_flow_obj_lookup_port(uint16_t port_id);

// Create a single-entry pipe for the given match/fwd spec.
//
// Wraps the doca_flow_pipe_cfg_create / doca_flow_pipe_create /
// doca_flow_pipe_add_entry / doca_flow_entries_process sequence and returns
// a managed handle that will remove the entry and destroy the pipe on
// destruction.
//
// pipe_name is used for DOCA log/telemetry only. ecpri_supported is queried
// first; if false, the spec.match_ecpri flag is silently dropped.
//
// On failure throws an aerial_fh exception (THROW_FH).
DocaFlowRuleUnique doca_flow_obj_create_rule(uint16_t                  port_id,
                                             struct doca_dev          *ddev,
                                             const DocaFlowMatchSpec  &spec,
                                             const DocaFlowFwdSpec    &fwd_spec,
                                             const std::string        &pipe_name);

} // namespace aerial_fh

#endif // AERIAL_FH_DOCA_FLOW_OBJ_HPP__
