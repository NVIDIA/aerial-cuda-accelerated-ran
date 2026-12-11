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

#define TAG (NVLOG_TAG_BASE_CUPHY_DRIVER + 20) // "DRV.ORDER_ENTITY"

#include "order_entity.hpp"
#include "aerial/casts/casts.hpp"
#include "aerial/containers/static_vector.hpp"
#include "ulpia_st9_rx.hpp"
#include "cuda_driver_utils/cuda_driver_utils.hpp"

// Defined in order_cuda_kernels.cu — orderKernelConfigParamsUlpia_t comes from order_entity.hpp → order_kernel_ulpia_params.hpp
extern int launch_order_kernel_doca_ulpia(CUfunction func, cudaStream_t stream,
                                          orderKernelConfigParamsUlpia_t* params, int num_cells);
#include "context.hpp"
#include "nvlog.hpp"
#include "exceptions.hpp"
#include "cuda_events.hpp"
#include "cuda_driver_utils/cuda_graph_utils.hpp"
#include "cuphyoam.hpp"
#include <algorithm>
#include <array>
#include <type_traits>
#include <typeinfo>
#include <slot_command/slot_command.hpp>

// Set to 1 to use the CUDA graph path in runOrder() instead of direct stream launches.
// The graph path is functionally equivalent; event-record and kernel_write nodes are also included
#define USE_ORDER_KERNEL_GRAPH 1

OrderEntity::OrderEntity(phydriver_handle _pdh, GpuDevice* _gDev) :
    pdh(_pdh),
    gDev(_gDev)
{
    active      = false;
    std::fill(std::begin(cell_id),std::end(cell_id),0);
    id          = Time::nowNs().count();

    mf.init(_pdh, std::string("OrderEntity"), sizeof(OrderEntity));

    PhyDriverCtx * pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    pdctx->setUlCtx();

    // Cells are configured before the order entities are constructed. Keep optional
    // ULPI-A mappings out of the BAR1 budget when no cell uses that pipeline.
    const auto cells = pdctx->getSortedCells();
    ulpia_buffers_enabled_ = std::any_of(cells.begin(), cells.end(), [](const Cell* cell) {
        return cell != nullptr && cell->isUlpiaEnabled();
    });

    //End of order kernel for CPU thread
    start_cuphy_cpu_h.reset(new host_buf(1 * sizeof(uint32_t), gDev));
    ACCESS_ONCE(*((uint32_t*)start_cuphy_cpu_h->addr())) = 0;
    mf.addCpuPinnedSize(sizeof(uint32_t));

    start_cuphy_srs_cpu_h.reset(new host_buf(1 * sizeof(uint32_t), gDev));
    ACCESS_ONCE(*((uint32_t*)start_cuphy_srs_cpu_h->addr())) = 0;
    mf.addCpuPinnedSize(sizeof(uint32_t));    

    //End of order kernel for GPU pusch
    for(auto& start_cuphy:start_cuphy_gdr){
        start_cuphy.reset(gDev->newGDRbuf(sizeof(uint32_t)));
        ((uint32_t*)(start_cuphy->addrh()))[0] = 0;
        mf.addGpuPinnedSize(start_cuphy->size_alloc);
    }

    // Exit conditions of the PUSCH/PUCCH/PRACH, SRS and ULPI-A order kernels, one word per cell
    // each, in one buffer so the host reads a range of cells in one copy. Initialised so the first
    // slot on a fresh entity does not read leftover memory.
    exit_cond_gdr.reset(gDev->newGDRbuf(sizeof(uint32_t) * UL_MAX_CELLS_PER_SLOT * 3));
    mf.addGpuPinnedSize(exit_cond_gdr->size_alloc);
    for(const ExitCondKind kind : {ExitCondKind::Pusch, ExitCondKind::Srs, ExitCondKind::Ulpia})
    {
        for(int i = 0; i < UL_MAX_CELLS_PER_SLOT; ++i)
        {
            ACCESS_ONCE(exitCondH(kind)[i]) = ORDER_KERNEL_RUNNING;
        }
    }

    for(auto& start_cuphy:start_cuphy_srs_gdr){
        start_cuphy.reset(gDev->newGDRbuf(sizeof(uint32_t)));
        ((uint32_t*)(start_cuphy->addrh()))[0] = 0;
        mf.addGpuPinnedSize(start_cuphy->size_alloc);
    }


    // Per-cell counters the host reads back at release: ordered PRBs, early/on-time/late and
    // dropped packets (PUSCH), plus the SRS counts. One buffer, so they are read in one copy.
    cell_counters_gdr.reset(gDev->newGDRbuf(kSrsCountersOffset + sizeof(nv::SrsCellCounters) * UL_MAX_CELLS_PER_SLOT));
    mf.addGpuPinnedSize(cell_counters_gdr->size_alloc);
    memset(cell_counters_gdr->addrh(), 0, cell_counters_gdr->size());

    //Ordered PRBs
    for(auto& oprbs_srs:ordered_prbs_srs){
        oprbs_srs.reset(gDev->newGDRbuf(sizeof(uint32_t)));
        mf.addGpuPinnedSize(oprbs_srs->size_alloc);
    }

    /*Sub-slot Processing specific*/
    pusch_prb_symbol_map_gdr.reset(gDev->newGDRbuf(sizeof(uint32_t)*UL_MAX_CELLS_PER_SLOT*ORAN_PUSCH_SYMBOLS_X_SLOT));
    mf.addGpuPinnedSize(pusch_prb_symbol_map_gdr->size_alloc);
    sym_ord_done_mask_arr.reset(gDev->newGDRbuf(ORAN_PUSCH_SYMBOLS_X_SLOT * sizeof(uint32_t)));
    mf.addGpuPinnedSize(sym_ord_done_mask_arr->size_alloc);
    num_order_cells_sym_mask_arr.reset(gDev->newGDRbuf(ORAN_PUSCH_SYMBOLS_X_SLOT * sizeof(uint32_t)));
    mf.addGpuPinnedSize(num_order_cells_sym_mask_arr->size_alloc);

    //Multi-Block barrier
    // order_barrier_flag.reset(new dev_buf(1 * sizeof(int), gDev));
    // order_barrier_flag->clear();
    order_barrier_flag.reset(gDev->newGDRbuf(sizeof(int)));
    mf.addGpuPinnedSize(order_barrier_flag->size_alloc);

    for(auto& done_sh:done_shared){
        done_sh.reset(new dev_buf(1 * sizeof(uint8_t), gDev));
        done_sh->clear();
        mf.addGpuRegularSize(done_sh->size_alloc);
    }
    for(auto& done_sh:done_shared_srs){
        done_sh.reset(new dev_buf(1 * sizeof(uint8_t), gDev));
        done_sh->clear();
        mf.addGpuRegularSize(done_sh->size_alloc);
    }    

    ready_shared.reset(new dev_buf(1 * sizeof(int), gDev));
    ready_shared->clear();
    mf.addGpuRegularSize(ready_shared->size_alloc);

    rx_queue_index.reset(new dev_buf(1 * sizeof(int), gDev));
    rx_queue_index->clear();
    mf.addGpuRegularSize(rx_queue_index->size_alloc);

    for(auto& rx_pkts_ts:rx_packets_ts){
        rx_pkts_ts.reset(gDev->newGDRbuf(ORDER_KERNEL_MAX_PKTS_PER_OFDM_SYM*ORAN_PUSCH_SYMBOLS_X_SLOT*sizeof(uint64_t)));
        mf.addGpuPinnedSize(rx_pkts_ts->size_alloc);
    }    
    for(auto& rx_pkts_count:rx_packets_count){
        rx_pkts_count.reset(gDev->newGDRbuf(ORAN_PUSCH_SYMBOLS_X_SLOT*sizeof(uint32_t)));
        mf.addGpuPinnedSize(rx_pkts_count->size_alloc);
    }
    for(auto& rx_bts_count:rx_bytes_count){
        rx_bts_count.reset(gDev->newGDRbuf(ORAN_PUSCH_SYMBOLS_X_SLOT*sizeof(uint32_t)));
        mf.addGpuPinnedSize(rx_bts_count->size_alloc);
    }

    for(auto& rx_pkts_ts_earliest:rx_packets_ts_earliest){
        rx_pkts_ts_earliest.reset(gDev->newGDRbuf(ORAN_PUSCH_SYMBOLS_X_SLOT*sizeof(uint64_t)));
        mf.addGpuPinnedSize(rx_pkts_ts_earliest->size_alloc);
    }
    for(auto& rx_pkts_ts_latest:rx_packets_ts_latest){
        rx_pkts_ts_latest.reset(gDev->newGDRbuf(ORAN_PUSCH_SYMBOLS_X_SLOT*sizeof(uint64_t)));
        mf.addGpuPinnedSize(rx_pkts_ts_latest->size_alloc);
    }

    for(auto& rx_pkts_ts:rx_packets_ts_srs){
        rx_pkts_ts.reset(gDev->newGDRbuf(ORDER_KERNEL_MAX_PKTS_PER_OFDM_SYM*ORAN_SRS_SYMBOLS_X_SLOT*sizeof(uint64_t)));
        mf.addGpuPinnedSize(rx_pkts_ts->size_alloc);
    }    
    for(auto& rx_pkts_count_srs:rx_packets_count_per_sym_srs){
        rx_pkts_count_srs.reset(gDev->newGDRbuf(ORAN_SRS_SYMBOLS_X_SLOT*sizeof(uint32_t)));
        mf.addGpuPinnedSize(rx_pkts_count_srs->size_alloc);
    }
    for(auto& rx_pkts_ts_earliest_srs:rx_packets_ts_earliest_srs){
        rx_pkts_ts_earliest_srs.reset(gDev->newGDRbuf(ORAN_SRS_SYMBOLS_X_SLOT*sizeof(uint64_t)));
        mf.addGpuPinnedSize(rx_pkts_ts_earliest_srs->size_alloc);
    }
    for(auto& rx_pkts_ts_latest_srs:rx_packets_ts_latest_srs){
        rx_pkts_ts_latest_srs.reset(gDev->newGDRbuf(ORAN_SRS_SYMBOLS_X_SLOT*sizeof(uint64_t)));
        mf.addGpuPinnedSize(rx_pkts_ts_latest_srs->size_alloc);
    }      

    /*
     * Associate eAxC id to index for the order kernel
     */
    // Buffer dimension for PUSCH/PRACH eAxC maps: from runtime YAML cap (was MAX_AP_PER_SLOT macro: 16 or 32).
    const size_t ul_eaxc_map_bytes = static_cast<size_t>(pdctx->getMaxUlAntennaPorts()) * sizeof(uint16_t);
    for(auto& eAxC_map:eAxC_map_gdr){
        eAxC_map.reset(gDev->newGDRbuf(ul_eaxc_map_bytes));
        mf.addGpuPinnedSize(eAxC_map->size_alloc);
    }
    std::fill(std::begin(eAxC_num),std::end(eAxC_num),0);

    for(auto& eAxC_prach_map:eAxC_prach_map_gdr){
        eAxC_prach_map.reset(gDev->newGDRbuf(ul_eaxc_map_bytes));
        mf.addGpuPinnedSize(eAxC_prach_map->size_alloc);
    }
    std::fill(std::begin(eAxC_prach_num),std::end(eAxC_prach_num),0);

    for(auto& eAxC_srs_map:eAxC_srs_map_gdr){
        eAxC_srs_map.reset(gDev->newGDRbuf(MAX_AP_PER_SLOT_SRS * sizeof(uint16_t)));
        mf.addGpuPinnedSize(eAxC_srs_map->size_alloc);
    }
    std::fill(std::begin(eAxC_srs_num),std::end(eAxC_srs_num),0);

    if(ulpia_buffers_enabled_)
    {
        for(auto& m : eAxC_ulpia_map_gdr){
            m.reset(gDev->newGDRbuf(MAX_AP_PER_SLOT_SRS * sizeof(uint16_t)));
            mf.addGpuPinnedSize(m->size_alloc);
        }
        std::fill(std::begin(eAxC_ulpia_num), std::end(eAxC_ulpia_num), 0);

        for(auto& b : early_rx_packets_ulpia)        { b.reset(gDev->newGDRbuf(sizeof(uint32_t))); ACCESS_ONCE(*static_cast<uint32_t*>(b->addrh())) = 0; }
        for(auto& b : on_time_rx_packets_ulpia)      { b.reset(gDev->newGDRbuf(sizeof(uint32_t))); ACCESS_ONCE(*static_cast<uint32_t*>(b->addrh())) = 0; }
        for(auto& b : late_rx_packets_ulpia)         { b.reset(gDev->newGDRbuf(sizeof(uint32_t))); ACCESS_ONCE(*static_cast<uint32_t*>(b->addrh())) = 0; }
        for(auto& b : rx_packets_count_ulpia)        { b.reset(gDev->newGDRbuf(sizeof(uint32_t))); ACCESS_ONCE(*static_cast<uint32_t*>(b->addrh())) = 0; }
        for(auto& b : rx_bytes_count_ulpia)          { b.reset(gDev->newGDRbuf(sizeof(uint32_t))); ACCESS_ONCE(*static_cast<uint32_t*>(b->addrh())) = 0; }
        for(auto& b : rx_packets_dropped_count_ulpia){ b.reset(gDev->newGDRbuf(sizeof(uint32_t))); ACCESS_ONCE(*static_cast<uint32_t*>(b->addrh())) = 0; }
        for(auto& b : rx_packets_ts_earliest_ulpia)  { b.reset(gDev->newGDRbuf(sizeof(uint64_t))); ACCESS_ONCE(*static_cast<uint64_t*>(b->addrh())) = 0; }
        for(auto& b : rx_packets_ts_latest_ulpia)    { b.reset(gDev->newGDRbuf(sizeof(uint64_t))); ACCESS_ONCE(*static_cast<uint64_t*>(b->addrh())) = 0; }
        for(auto& b : cplane_rx_counts_ulpia)        { b.reset(gDev->newGDRbuf(sizeof(ulpia_cplane_rx_counts))); *static_cast<ulpia_cplane_rx_counts*>(b->addrh()) = ulpia_cplane_rx_counts{}; }
        // Zeroed at allocation only: the kernel clears the records at its start in each slot that decodes ST10.
        for(auto& b : st10_meas_ulpia)               { b.reset(gDev->newGDRbuf(ULPIA_ST10_MAX_UES * sizeof(ulpia_st10_ue_meas))); memset(b->addrh(), 0, ULPIA_ST10_MAX_UES * sizeof(ulpia_st10_ue_meas)); }
        noise_var_grp_ulpia.reset(gDev->newGDRbuf(slot_command_api::MAX_PUSCH_UE_GROUPS * sizeof(float)));
        memset(noise_var_grp_ulpia->addrh(), 0, slot_command_api::MAX_PUSCH_UE_GROUPS * sizeof(float));
        for(auto& b : next_slot_early_rx_packets_ulpia)   { b.reset(gDev->newGDRbuf(sizeof(uint32_t))); ACCESS_ONCE(*static_cast<uint32_t*>(b->addrh())) = 0; }
        for(auto& b : next_slot_on_time_rx_packets_ulpia) { b.reset(gDev->newGDRbuf(sizeof(uint32_t))); ACCESS_ONCE(*static_cast<uint32_t*>(b->addrh())) = 0; }
        for(auto& b : next_slot_late_rx_packets_ulpia)    { b.reset(gDev->newGDRbuf(sizeof(uint32_t))); ACCESS_ONCE(*static_cast<uint32_t*>(b->addrh())) = 0; }
        for(auto& b : next_slot_rx_packets_count_ulpia)   { b.reset(gDev->newGDRbuf(sizeof(uint32_t))); ACCESS_ONCE(*static_cast<uint32_t*>(b->addrh())) = 0; }
        for(auto& b : next_slot_rx_bytes_count_ulpia)     { b.reset(gDev->newGDRbuf(sizeof(uint32_t))); ACCESS_ONCE(*static_cast<uint32_t*>(b->addrh())) = 0; }

        for(auto& s : start_cuphy_ulpia_gdr)
        {
            s.reset(gDev->newGDRbuf(sizeof(uint32_t)));
            static_cast<uint32_t*>(s->addrh())[0] = 0;
        }

        start_cuphy_ulpia_cpu_h.reset(new host_buf(1 * sizeof(uint32_t), gDev));
        ACCESS_ONCE(*aerial::casts::assume_cast<uint32_t>(start_cuphy_ulpia_cpu_h->addr())) = 0;
    }

    cell_order_list_size = 0;

    CUDA_DRIVER_CHECK(cuMemAllocHost((void**)&order_kernel_config_params, sizeof(orderKernelConfigParams_t)));
    CUDA_DRIVER_CHECK(cuMemAllocHost((void**)&order_kernel_config_params_srs, sizeof(orderKernelConfigParamsSrs_t)));
    CUDA_DRIVER_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&order_kernel_config_params_ulpia), sizeof(orderKernelConfigParamsUlpia_t)));
    CUDA_DRIVER_CHECK(cuMemAllocHost((void**)&orderKernelConfigParamsCpuInitComms, sizeof(orderKernelConfigParamsCpuInitComms_t)));

    CUDA_DRIVER_CHECK(cuEventCreate(&start_idle, CU_EVENT_DEFAULT));
    CUDA_DRIVER_CHECK(cuEventCreate(&start_order, CU_EVENT_DEFAULT));
    CUDA_DRIVER_CHECK(cuEventCreate(&end_order, CU_EVENT_DEFAULT));

    CUDA_DRIVER_CHECK(cuEventCreate(&start_idle_srs, CU_EVENT_DEFAULT));
    CUDA_DRIVER_CHECK(cuEventCreate(&start_order_srs, CU_EVENT_DEFAULT));
    CUDA_DRIVER_CHECK(cuEventCreate(&end_order_srs, CU_EVENT_DEFAULT));

    CUDA_DRIVER_CHECK(cuEventCreate(&start_order_ulpia, CU_EVENT_DEFAULT));
    CUDA_DRIVER_CHECK(cuEventCreate(&end_order_ulpia, CU_EVENT_DEFAULT));

    setOrderLaunchedStatus(false);
    setOrderLaunchedStatusSrs(false);
    setOrderLaunchedStatusUlpia(false);

#if USE_ORDER_KERNEL_GRAPH
    build_order_kernel_graphs();
#endif
}

OrderEntity::~OrderEntity()
{
    PhyDriverCtx * pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    pdctx->setUlCtx();

    CUDA_DRIVER_CHECK_NON_FATAL(cuMemFreeHost(order_kernel_config_params));
    CUDA_DRIVER_CHECK_NON_FATAL(cuMemFreeHost(order_kernel_config_params_srs));
    CUDA_DRIVER_CHECK_NON_FATAL(cuMemFreeHost(order_kernel_config_params_ulpia));
    CUDA_DRIVER_CHECK_NON_FATAL(cuMemFreeHost(orderKernelConfigParamsCpuInitComms));

    if (order_kernel_graph_exec_srs_) CUDA_DRIVER_CHECK_NON_FATAL(cuGraphExecDestroy(order_kernel_graph_exec_srs_));
    if (order_kernel_graph_srs_)      CUDA_DRIVER_CHECK_NON_FATAL(cuGraphDestroy(order_kernel_graph_srs_));
    if (order_kernel_graph_exec_ul_)  CUDA_DRIVER_CHECK_NON_FATAL(cuGraphExecDestroy(order_kernel_graph_exec_ul_));
    if (order_kernel_graph_ul_)       CUDA_DRIVER_CHECK_NON_FATAL(cuGraphDestroy(order_kernel_graph_ul_));

    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(start_idle));
    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(start_order));
    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(end_order));

    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(start_idle_srs));
    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(start_order_srs));
    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(end_order_srs));

    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(start_order_ulpia));
    CUDA_DRIVER_CHECK_NON_FATAL(cuEventDestroy(end_order_ulpia));
}


void OrderEntity::build_order_kernel_graphs()
{
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();

    CUDA_DRIVER_CHECK(cuCtxGetCurrent(&order_kernel_graph_ctx_));

#if CUDA_VERSION >= 13040
    // Early exit with an error if built with CTK >= 13.4 but running on an older driver (not recommended)
    int driverVersion = 0;
    CUDA_DRIVER_CHECK(cuDriverGetVersion(&driverVersion));
    if(driverVersion < 13040)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "CUDA driver too old: it supports CUDA {}.{}, but this build (CUDA toolkit {}.{}) needs a driver supporting CUDA >= 13.4 for graph event record nodes associated with a context. Upgrade the driver or build with a CUDA < 13.4 toolkit.", driverVersion / 1000, (driverVersion % 1000) / 10, CUDA_VERSION / 1000, (CUDA_VERSION % 1000) / 10);
        PHYDRIVER_THROW_EXCEPTIONS(EINVAL, "CUDA driver older than 13.4; order kernel graph event record nodes unsupported");
    }
#endif

    // Helper: build a CUgraphNodeParams for an event-record node.
    // Event handles are stable for the lifetime of OrderEntity so these nodes
    // are built once with real events and never need cuGraphExecNodeSetParams.
    auto make_event_node_params = [&](CUevent evt) {
        CUgraphNodeParams p{};
        p.type                 = CU_GRAPH_NODE_TYPE_EVENT_RECORD;
        p.eventRecord.event    = evt;
#if CUDA_VERSION >= 13040
        p.eventRecord.ctx      = order_kernel_graph_ctx_;
#endif
        return p;
    };

    // Warmup kernel: no-arg placeholder for the kernel node.
    // The real CUfunction, grid dims, and kernelParams are set each slot via
    // cuGraphExecNodeSetParams before cuGraphLaunch.
    // TODO: cuGraphExecNodeSetParams may trigger dynamic memory allocations on the
    // first call when replacing the placeholder with the real kernel.
    // Consider adjusting the kernel used during graph creation to avoid allocation
    // in the critical path, if possible.
    CUfunction warmup = pdctx->getGenericKernelFunctions().warmup_kernel;
    auto kernel_p = make_kernel_node_params(warmup, 1, 1, 1, 1, 1, 1, 0, nullptr);

    // kernel_write node: addr and value are stable across slots so this node is
    // built once with real args and never needs cuGraphExecNodeSetParams.
    // CUDA copies the parameter values from kernelParams at cuGraphAddNode time,
    // so local vars below are fine.
    CUfunction kw_func  = pdctx->getGenericKernelFunctions().kernel_write;
    uint32_t   kw_value = 1;

    // Build a 5-node linear graph for a given branch.
    // Chain: [start_idle] → [start_order] → [kernel] → [end_order] → [kernel_write]
    auto build_graph = [&](CUgraph& graph, CUgraphExec& exec,
                           CUevent evt_idle, CUevent evt_order, CUevent evt_end,
                           uint32_t* kw_addr,
                           CUgraphNode& node_idle, CUgraphNode& node_order,
                           CUgraphNode& node_kernel, CUgraphNode& node_end,
                           CUgraphNode& node_kw) {
        CUDA_DRIVER_CHECK(cuGraphCreate(&graph, 0));

        auto p_idle  = make_event_node_params(evt_idle);
        auto p_order = make_event_node_params(evt_order);
        auto p_end   = make_event_node_params(evt_end);

        void* kw_args[] = {&kw_addr, &kw_value};
        auto p_kw = make_kernel_node_params(kw_func, 1, 1, 1, 1, 1, 1, 0, kw_args);

#if CUDA_VERSION < 13040
        if(pdctx->getUseGreenContexts() == 0)
#endif
        {
            CUDA_DRIVER_CHECK(cuGraphAddNode(&node_idle,   graph, nullptr,     nullptr, 0, &p_idle));
            CUDA_DRIVER_CHECK(cuGraphAddNode(&node_order,  graph, &node_idle,  nullptr, 1, &p_order));
            CUDA_DRIVER_CHECK(cuGraphAddNode(&node_kernel, graph, &node_order, nullptr, 1, &kernel_p));
            CUDA_DRIVER_CHECK(cuGraphAddNode(&node_end,    graph, &node_kernel,nullptr, 1, &p_end));
            CUDA_DRIVER_CHECK(cuGraphAddNode(&node_kw,     graph, &node_end,   nullptr, 1, &p_kw));
        }
#if CUDA_VERSION < 13040
        else
        {
            // If in green context mode, the graph only contains the order kernel, in order to avoid
            // having event nodes in manually created graphs that may result in a perf. regression.
            // kernel_write is also kept outside the graph, as it's preceded by an event record call.
            CUDA_DRIVER_CHECK(cuGraphAddNode(&node_kernel, graph, nullptr, nullptr, 0, &kernel_p));
        }
#endif

        CUDA_DRIVER_CHECK(cuGraphInstantiate(&exec, graph, 0));
    };

    build_graph(order_kernel_graph_srs_, order_kernel_graph_exec_srs_,
                start_idle_srs, start_order_srs, end_order_srs,
                (uint32_t*)start_cuphy_srs_cpu_h->addr(),
                order_graph_event_node_start_idle_srs_,
                order_graph_event_node_start_order_srs_,
                order_kernel_graph_node_srs_,
                order_graph_event_node_end_order_srs_,
                order_graph_kernel_write_node_srs_);

    build_graph(order_kernel_graph_ul_, order_kernel_graph_exec_ul_,
                start_idle, start_order, end_order,
                (uint32_t*)start_cuphy_cpu_h->addr(),
                order_graph_event_node_start_idle_ul_,
                order_graph_event_node_start_order_ul_,
                order_kernel_graph_node_ul_,
                order_graph_event_node_end_order_ul_,
                order_graph_kernel_write_node_ul_);
}

phydriver_handle OrderEntity::getPhyDriverHandler(void) const
{
    return pdh;
}

uint64_t OrderEntity::getId() const
{
    return id;
}

int OrderEntity::reserve(int32_t* cell_idx_list, uint8_t cell_idx_list_size, bool new_order_entity)
{
    int ret = 0;
    Cell * cell_ptr=nullptr;
    PhyDriverCtx * pdctx = StaticConversion<PhyDriverCtx>(pdh).get();

    mlock.lock();
    if(new_order_entity)
    {
        if(active == true)
            ret = -1;
        else
        {
            active   = true;
            cell_num=0;
            memset(order_kernel_config_params, 0, sizeof(orderKernelConfigParams_t));
            if(pdctx->get_enable_srs()){
                memset(order_kernel_config_params_srs, 0, sizeof(orderKernelConfigParamsSrs_t));
            }            
        }
    }
    mlock.unlock();

    const int max_ul_ap_map_dim = static_cast<int>(pdctx->getMaxUlAntennaPorts());
    for(uint32_t j = 0; j < cell_idx_list_size; j ++)
    {
        auto cell_idx = cell_idx_list[j];
        bool cell_idx_found = false;
        for(uint32_t i =0; i < cell_order_list_size; i++)
        {
            if(cell_order_list[i] == (int) cell_idx)
            {
                cell_idx_found = true;
                break;
            }
        }
        if(cell_idx_found == true)
        {
            continue;
        }

        cell_ptr = pdctx->getCellByPhyId(cell_idx);
        if(cell_ptr == nullptr)
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "No valid cell associated to OrderEntity obj");
            return -1;
        }
        cell_id[cell_num] = cell_ptr->getId();
        rx_pkts[cell_num]             = 0;
        eAxC_num[cell_num]            = 0;
        eAxC_prach_num[cell_num]      = 0;
        eAxC_srs_num[cell_num]        = 0;
        eAxC_ulpia_num[cell_num]      = 0;

        // TODO FIXME HACK
        for(auto f : cell_ptr->geteAxCIdsPusch())
        {
            ((uint16_t*)(eAxC_map_gdr[cell_num]->addrh()))[eAxC_num[cell_num]] = f;
            eAxC_num[cell_num]++;
        }

        // Pad up to the same dimension used to allocate eAxC_map_gdr (runtime UL AP cap).
        for(int tmp = eAxC_num[cell_num]; tmp < max_ul_ap_map_dim; tmp++)
            ((uint16_t*)(eAxC_map_gdr[cell_num]->addrh()))[tmp] = 0xFFFF;

        for(auto f : cell_ptr->geteAxCIdsPrach())
        {
            ((uint16_t*)(eAxC_prach_map_gdr[cell_num]->addrh()))[eAxC_prach_num[cell_num]] = f;
            eAxC_prach_num[cell_num]++;
        }

        for(auto f : cell_ptr->geteAxCIdsSrs())
        {
            ((uint16_t*)(eAxC_srs_map_gdr[cell_num]->addrh()))[eAxC_srs_num[cell_num]] = f;
            eAxC_srs_num[cell_num]++;
        }

        for(int tmp = eAxC_srs_num[cell_num]; tmp < MAX_AP_PER_SLOT_SRS; tmp++)
            ((uint16_t*)(eAxC_srs_map_gdr[cell_num]->addrh()))[tmp] = 0xFFFF;

        if(ulpia_buffers_enabled_)
        {
            // Populate ULPI-A eAxC map from cell config
            for(auto f : cell_ptr->geteAxCIdsUlpia())
            {
                // Cap against the layer extent the equalized IQ buffer was allocated with, not the
                // SRS antenna-port cap. The kernel uses this map's index directly as the layer
                // index into that buffer, so an entry past ORDER_KERNEL_ULPIA_MAX_LAYERS would
                // address memory the allocation does not own. A profile can exceed it: the flat
                // list is every group's representative plus members, so ulpi_default is 32.
                if(eAxC_ulpia_num[cell_num] >= static_cast<int>(ORDER_KERNEL_ULPIA_MAX_LAYERS))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                        "cell {} ULPI-A eAxC count exceeds the buffer layer extent ({}); extra IDs dropped",
                        cell_id[cell_num], ORDER_KERNEL_ULPIA_MAX_LAYERS);
                    break;
                }
                static_cast<uint16_t*>(eAxC_ulpia_map_gdr[cell_num]->addrh())[eAxC_ulpia_num[cell_num]] = f;
                eAxC_ulpia_num[cell_num]++;
            }
            for(int tmp = eAxC_ulpia_num[cell_num]; tmp < MAX_AP_PER_SLOT_SRS; tmp++)
            {
                static_cast<uint16_t*>(eAxC_ulpia_map_gdr[cell_num]->addrh())[tmp] = 0xFFFF;
            }
        }

        NVLOGD_FMT(TAG,"cell_num({}),cell_id({})",cell_num,cell_id[cell_num]);
        cell_num++;
        cell_order_list[cell_order_list_size] = cell_idx;
        cell_order_list_size++;
    }
    reserve_t = Time::nowNs();
    return ret;
}

void OrderEntity::release()
{
    mlock.lock();

    active  = false;
    std::fill(std::begin(cell_id),std::end(cell_id),0);
    std::fill(std::begin(rx_pkts),std::end(rx_pkts),0);
    cell_order_list_size = 0;
    cell_num=0;

    // NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ORDER {} released after {} us", getId(), Time::NsToUs(Time::nowNs() - reserve_t).count());

    mlock.unlock();
}

OrderEntity::RxCounts OrderEntity::readRxCounts(const int num_slot_cells)
{
    const nv::SrsCounters srs = srs_buffers_written ? nv::SrsCounters::Written : nv::SrsCounters::Reset;
    return nv::snapshotRxCounts<UL_MAX_CELLS_PER_SLOT>(
        std::max(num_slot_cells, cell_num), srs,
        [this](nv::PuschCellCounters* dst, const std::size_t n) {
            cell_counters_gdr->copyFromMapping(dst, 0, n * sizeof(nv::PuschCellCounters));
        },
        [this](nv::SrsCellCounters* dst, const std::size_t n) {
            cell_counters_gdr->copyFromMapping(dst, kSrsCountersOffset, n * sizeof(nv::SrsCellCounters));
        });
}

void OrderEntity::cleanup(const RxCounts& rx_counts) {
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    int cell_idx;

    // Only the SRS path of runOrder() and runOrderUlpia() write these buffers. When that path did
    // not run, they still hold the values written below, so skip the GDR writes.
    const bool reset_srs   = srs_buffers_written;
    const bool reset_ulpia = ulpia_buffers_written;
    const bool reset_rx_pkt_counts = (pdctx->getUlRxPktTracingLevel() != 0);

    // Every counter read below comes from rx_counts, read by readRxCounts() before any GDR write
    // of this release: a GDR read cannot pass posted GDR writes issued before it, so a read
    // here would wait for the writes ahead of it to drain over PCIe.
    nv::PuschCellCounters* const pusch_h = puschCountersH();
    nv::SrsCellCounters* const   srs_h   = srsCountersH();

    // Every metric updated below is a Prometheus counter, where the value is the increment. Adding 0
    // leaves it unchanged, so skip those calls (lost PRBs are usually 0, and the SRS counts are 0 on
    // slots without SRS).
    const auto add_count = [](Cell* cell, const CellMetric metric, const uint64_t value) {
        if(value != 0)
        {
            cell->updateMetric(metric, value);
        }
    };

    for(cell_idx=0;cell_idx<cell_num;cell_idx++)
    {
        Cell * cell_ptr = pdctx->getCellById(cell_id[cell_idx]);
        if(cell_ptr == nullptr)
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "No cell for id {}",cell_id[cell_idx]);
            return;
        }

        const nv::PuschCellCounters& pusch_counts = rx_counts.pusch[static_cast<std::size_t>(cell_idx)];
        add_count(cell_ptr, CellMetric::kPrachLostPrbsTotal, prach_prbs_x_slot[cell_idx] - pusch_counts.ordered_prbs_prach);
        add_count(cell_ptr, CellMetric::kPuschLostPrbsTotal, pusch_prbs_x_slot[cell_idx] - pusch_counts.ordered_prbs_pusch);

        if(cell_idx == 0) {
            NVLOGD_FMT(TAG,"[Order Kernel config Params After-1] pusch_eAxC_map({}),eAxC_pusch_num({})pusch_buffer({}),pusch_prb_x_slot({}),pusch_prb_stride({}),pusch_ordered_prbs({})",
                (void*)order_kernel_config_params->pusch_eAxC_map[0],order_kernel_config_params->pusch_eAxC_num[0],(void*)order_kernel_config_params->pusch_buffer[0],
                order_kernel_config_params->pusch_prb_x_slot[0],order_kernel_config_params->pusch_prb_stride[0],rx_counts.pusch[0].ordered_prbs_pusch);
            NVLOGD_FMT(TAG,"[Order Kernel config Params After-2] srs_eAxC_map({}),eAxC_srs_num({}),srs_buffer({}),srs_prb_x_slot({}),srs_prb_stride({}),srs_ordered_prbs({})",
                (void*)order_kernel_config_params->srs_eAxC_map[0],order_kernel_config_params->srs_eAxC_num[0],(void*)order_kernel_config_params->srs_buffer[0],
                order_kernel_config_params->srs_prb_x_slot[0],order_kernel_config_params->srs_prb_stride[0],*((uint32_t*)ordered_prbs_srs[0]->addrh()));
        }

        add_count(cell_ptr, CellMetric::kEarlyUplanePackets, pusch_counts.early);
        add_count(cell_ptr, CellMetric::kOnTimeUplanePackets, pusch_counts.on_time);
        add_count(cell_ptr, CellMetric::kLateUplanePackets, pusch_counts.late);

        ACCESS_ONCE(pusch_h[cell_idx].early) = 0;
        ACCESS_ONCE(pusch_h[cell_idx].on_time) = 0;
        ACCESS_ONCE(pusch_h[cell_idx].late) = 0;
        ACCESS_ONCE(pusch_h[cell_idx].dropped) = 0;

        const nv::SrsCellCounters& srs_counts = rx_counts.srs[static_cast<std::size_t>(cell_idx)];
        add_count(cell_ptr, CellMetric::kEarlyUplanePacketsSrs, srs_counts.early);
        add_count(cell_ptr, CellMetric::kOnTimeUplanePacketsSrs, srs_counts.on_time);
        add_count(cell_ptr, CellMetric::kLateUplanePacketsSrs, srs_counts.late);

        if(reset_srs)
        {
            ACCESS_ONCE(srs_h[cell_idx].early) = 0;
            ACCESS_ONCE(srs_h[cell_idx].on_time) = 0;
            ACCESS_ONCE(srs_h[cell_idx].late) = 0;
            ACCESS_ONCE(srs_h[cell_idx].rx_packets[0]) = 0;
            ACCESS_ONCE(srs_h[cell_idx].rx_bytes[0]) = 0;
            ACCESS_ONCE(srs_h[cell_idx].dropped) = 0;
            ACCESS_ONCE(*((uint32_t*)start_cuphy_srs_gdr[cell_idx]->addrh()))  = 0;
            ACCESS_ONCE(exitCondH(ExitCondKind::Srs)[cell_idx]) = ORDER_KERNEL_RUNNING;
        }
        ACCESS_ONCE(*((uint32_t*)start_cuphy_gdr[cell_idx]->addrh()))  = 0;
        if(pdctx->cpuCommEnabled())
        {
            ACCESS_ONCE(exitCondH(ExitCondKind::Pusch)[cell_idx]) = ORDER_KERNEL_IDLE;        
        }
        else
        {
            ACCESS_ONCE(exitCondH(ExitCondKind::Pusch)[cell_idx]) = ORDER_KERNEL_RUNNING;    
        }
        ACCESS_ONCE(*((uint32_t*)start_cuphy_cpu_h->addr())) = 0;
        ACCESS_ONCE(*((uint32_t*)start_cuphy_srs_cpu_h->addr())) = 0;
        // The order kernels write the per-symbol packet/byte counts only when packet tracing is on
        // (ul_rx_pkt_tracing_level), and the host reads them only then; with tracing off these
        // 28 posted PCIe writes per cell would reset buffers nobody uses.
        if(reset_rx_pkt_counts)
        {
            for(int sym_idx=0;sym_idx<ORAN_PUSCH_SYMBOLS_X_SLOT;sym_idx++){
                ACCESS_ONCE(*((uint32_t*)rx_packets_count[cell_idx]->addrh()+sym_idx))=0;
                ACCESS_ONCE(*((uint32_t*)rx_bytes_count[cell_idx]->addrh()+sym_idx))=0;
            }
        }
        if(reset_ulpia)
        {
            ACCESS_ONCE(*static_cast<uint32_t*>(early_rx_packets_ulpia[cell_idx]->addrh()))              = 0;
            ACCESS_ONCE(*static_cast<uint32_t*>(on_time_rx_packets_ulpia[cell_idx]->addrh()))            = 0;
            ACCESS_ONCE(*static_cast<uint32_t*>(late_rx_packets_ulpia[cell_idx]->addrh()))               = 0;
            ACCESS_ONCE(*static_cast<uint32_t*>(rx_packets_count_ulpia[cell_idx]->addrh()))              = 0;
            ACCESS_ONCE(*static_cast<uint32_t*>(rx_bytes_count_ulpia[cell_idx]->addrh()))                = 0;
            ACCESS_ONCE(*static_cast<uint32_t*>(rx_packets_dropped_count_ulpia[cell_idx]->addrh()))      = 0;
            ACCESS_ONCE(*static_cast<uint32_t*>(next_slot_early_rx_packets_ulpia[cell_idx]->addrh()))    = 0;
            ACCESS_ONCE(*static_cast<uint32_t*>(next_slot_on_time_rx_packets_ulpia[cell_idx]->addrh()))  = 0;
            ACCESS_ONCE(*static_cast<uint32_t*>(next_slot_late_rx_packets_ulpia[cell_idx]->addrh()))     = 0;
            ACCESS_ONCE(*static_cast<uint32_t*>(next_slot_rx_packets_count_ulpia[cell_idx]->addrh()))    = 0;
            ACCESS_ONCE(*static_cast<uint32_t*>(next_slot_rx_bytes_count_ulpia[cell_idx]->addrh()))      = 0;
            ACCESS_ONCE(static_cast<ulpia_cplane_rx_counts*>(cplane_rx_counts_ulpia[cell_idx]->addrh())->st9)  = 0;
            ACCESS_ONCE(static_cast<ulpia_cplane_rx_counts*>(cplane_rx_counts_ulpia[cell_idx]->addrh())->st10) = 0;
            ACCESS_ONCE(static_cast<ulpia_cplane_rx_counts*>(cplane_rx_counts_ulpia[cell_idx]->addrh())->st9_prbs) = 0;
            ACCESS_ONCE(static_cast<ulpia_cplane_rx_counts*>(cplane_rx_counts_ulpia[cell_idx]->addrh())->st10_ues) = 0;
            ACCESS_ONCE(exitCondH(ExitCondKind::Ulpia)[cell_idx])    = ORDER_KERNEL_RUNNING;
            ACCESS_ONCE(*static_cast<uint32_t*>(start_cuphy_ulpia_gdr[cell_idx]->addrh()))               = 0;
        }
        st10_decoded_ulpia[cell_idx] = false;
    }
    for(int sym_idx=0;sym_idx<ORAN_PUSCH_SYMBOLS_X_SLOT;sym_idx++){
        ACCESS_ONCE(*((uint32_t*)sym_ord_done_mask_arr->addrh()+sym_idx))=0;
        ACCESS_ONCE(*((uint32_t*)num_order_cells_sym_mask_arr->addrh()+sym_idx))=0;
    }
    if(ulpia_buffers_enabled_)
    {
        ACCESS_ONCE(*aerial::casts::assume_cast<uint32_t>(start_cuphy_ulpia_cpu_h->addr())) = 0;
    }
    setOrderLaunchedStatus(false);
    setOrderLaunchedStatusSrs(false);
    setOrderLaunchedStatusUlpia(false);
    noise_var_grp_written_ulpia = false;
    // Cleared only here, after every cell's reset: the early return above leaves them set, so the
    // next cleanup() still resets what this one skipped.
    srs_buffers_written   = false;
    ulpia_buffers_written = false;
    srs_launch_unhealthy_.fill(0);
    srs_skip_snapshot_ready_.store(false, std::memory_order_relaxed);
}

int OrderEntity::runOrder(
    slot_command_api::oran_slot_ind oran_ind,
    uint16_t* puschNumPrb, uint8_t ** buf_st_1, uint8_t** buf_pcap_capture, uint8_t** buf_pcap_capture_ts,
    uint16_t* prachNumPrb,
    uint8_t ** buf_st_3_o0, uint8_t ** buf_st_3_o1, uint8_t ** buf_st_3_o2, uint8_t ** buf_st_3_o3,
    uint16_t prachSectionId_o0, uint16_t prachSectionId_o1, uint16_t prachSectionId_o2, uint16_t prachSectionId_o3,
    uint32_t* srsNumPrb, uint8_t **buf_srs,
    std::array<t_ns,UL_MAX_CELLS_PER_SLOT>& slot_start, 
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT>& ta4_min_ns, std::array<uint32_t,UL_MAX_CELLS_PER_SLOT>& ta4_max_ns,
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT>& ta4_min_ns_srs, std::array<uint32_t,UL_MAX_CELLS_PER_SLOT>& ta4_max_ns_srs,
    uint8_t num_order_cells,uint32_t srsCellMask,std::array<uint8_t,UL_MAX_CELLS_PER_SLOT>& srs_start_symbol,
    uint32_t nonSrsUlCellMask,uint32_t* sym_ord_arr_addr,
    std::array<uint32_t,UL_MAX_CELLS_PER_SLOT*ORAN_PUSCH_SYMBOLS_X_SLOT>& pusch_prb_symbol_map,
    std::array<uint32_t,ORAN_PUSCH_SYMBOLS_X_SLOT>& num_order_cells_sym_mask,uint8_t pusch_prb_non_zero,uint32_t slot_map_id
)
{
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    Cell * cell_ptr = nullptr;
    int cell_idx,sym_idx;
    FhProxy * fhproxy = pdctx->getFhProxy();
    struct rx_order_t * rx_order_item;
    cudaStream_t first_strm;
    pdctx->setUlCtx();
    uint8_t num_order_cells_srs =0;
    uint8_t num_order_cells_nonSrsUl =0;
    uint8_t cell_count =0;
    CuphyOAM *oam = CuphyOAM::getInstance();
    t_ns t1 = Time::nowNs();
    const auto pcap_capture_cell_bitmask = oam->ul_pcap_arm_cell_bitmask.load();
    uint64_t pcap_kernel_mask = 0;
    /////////////////////////////////////////////////////////////////
    ///////// Validate params before starting
    /////////////////////////////////////////////////////////////////

    if(num_order_cells!=cell_num)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, " Mis-match between cell_num : {}" "and num_order_cells : {}" "for this ORDER {}\n" ,cell_num , num_order_cells, getId());
        return EINVAL;
    }

    if(srsCellMask)
    {
        srs_buffers_written = true;
        // Initialize only on the SRS path so a non-SRS-only runOrder() cannot clear a
        // prior SRS launch snapshot before AGGR3 reads it.
        srs_skip_snapshot_ready_.store(false, std::memory_order_relaxed);
        srs_launch_unhealthy_.fill(0);
        memset(order_kernel_config_params_srs, 0, sizeof(orderKernelConfigParamsSrs_t));
        
        ACCESS_ONCE(*((int*)order_barrier_flag->addrh())) = 0;
        order_kernel_config_params_srs->barrier_flag=(int*)order_barrier_flag->addrd();
    
        first_strm=pdctx->getUlOrderStreamSrsPd();
        
        NVLOGD_FMT(TAG, "Cell mask for SRS channel: {}", srsCellMask);
        // Ping-pong mode 0 skips unhealthy cells via cell_health. OKTB and mode 1 still
        // process IQ, so do not force a timeout IND from the launch snapshot there.
        const bool srs_kernel_skips_unhealthy =
            (!pdctx->enableOKTb()) && (pdctx->getUlOrderKernelMode() == 0);
        uint32_t fh_buf_slot_idx=pdctx->getConfigOkTbSrsNumSlots();
        NVLOGI_FMT(TAG,"[SRS]fh_buf_slot_idx:{} frameId:{} subframeId:{} slotId:{}",fh_buf_slot_idx,oran_ind.oframe_id_,oran_ind.osfid_,oran_ind.oslotid_);        

        //Loop to populate Order kernel config params for all the needed cells
        for(cell_idx=0;cell_idx<num_order_cells;cell_idx++)
        {
            if(srsCellMask & (1 << cell_idx))
            {
                cell_ptr = pdctx->getCellById(cell_id[cell_idx]);
                if(cell_ptr == nullptr)
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "No cell for this ORDER {}", getId());
                    return EINVAL;
                }
                if(buf_srs[cell_idx] == nullptr || srsNumPrb[cell_idx] == 0)
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Nothing to reorder ORDER {}", getId());
                    return EINVAL;
                }

                srs_prbs_x_slot[cell_count] = srsNumPrb[cell_idx];

                order_kernel_config_params_srs->rxq_info_gpu[cell_count]=cell_ptr->docaGetRxqInfoSrs()->eth_rxq_gpu; //FIXME : Add seperate DOCA RxQ API for SRS
                order_kernel_config_params_srs->sem_gpu[cell_count]=cell_ptr->docaGetRxqInfoSrs()->sem_gpu;//FIXME : Add seperate DOCA  API for SRS
                order_kernel_config_params_srs->sem_gpu_aerial_fh[cell_count]=cell_ptr->docaGetRxqInfoSrs()->sem_gpu_aerial_fh;
                order_kernel_config_params_srs->sem_order_num[cell_count]=cell_ptr->docaGetSemNumSrs();//FIXME : Add seperate DOCA  API for SRS

                order_kernel_config_params_srs->cell_id[cell_count]=cell_ptr->getPhyId();
                order_kernel_config_params_srs->ru_type[cell_count]=(int)cell_ptr->getRUType();
                order_kernel_config_params_srs->cell_health[cell_count]=cell_ptr->isHealthySrs();
                // Use the same health value sent to the kernel. Only record a skip when the
                // selected SRS Order implementation actually exits early on unhealthy cells.
                srs_launch_unhealthy_[static_cast<std::size_t>(cell_idx)] =
                    static_cast<uint8_t>(srs_kernel_skips_unhealthy &&
                                        !order_kernel_config_params_srs->cell_health[cell_count]);

                order_kernel_config_params_srs->start_cuphy_d[cell_count]= (uint32_t*)start_cuphy_srs_gdr[cell_idx]->addrd();
                order_kernel_config_params_srs->order_kernel_exit_cond_d[cell_count]=&exitCondD(ExitCondKind::Srs)[cell_idx];

                order_kernel_config_params_srs->last_sem_idx_rx_h[cell_count]=cell_ptr->getLastRxSrsItem();
                order_kernel_config_params_srs->last_sem_idx_order_h[cell_count]=cell_ptr->getLastOrderedSrsItem();

                order_kernel_config_params_srs->comp_meth[cell_count]=(int)cell_ptr->getULCompMeth();
                order_kernel_config_params_srs->bit_width[cell_count]=(int)cell_ptr->getULBitWidth();
                if((order_kernel_config_params_srs->bit_width[cell_count] != BFP_NO_COMPRESSION &&
                    order_kernel_config_params_srs->bit_width[cell_count] != BFP_COMPRESSION_14_BITS &&
                    order_kernel_config_params_srs->bit_width[cell_count] != BFP_COMPRESSION_9_BITS &&
                    order_kernel_config_params_srs->comp_meth[cell_count] == (int)aerial_fh::UserDataCompressionMethod::BLOCK_FLOATING_POINT) ||
                (order_kernel_config_params_srs->bit_width[cell_count] != 16 &&
                    order_kernel_config_params_srs->comp_meth[cell_count] == (int)aerial_fh::UserDataCompressionMethod::NO_COMPRESSION))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Run ORDER {} error, cell id {}, unsupported comp_meth {}, bitwidth {}\n", getId(), cell_idx, order_kernel_config_params_srs->comp_meth[cell_count], order_kernel_config_params_srs->bit_width[cell_count]);
                    return EINVAL;
                }
                order_kernel_config_params_srs->beta[cell_count]=(float)cell_ptr->getBetaUlPowerScaling();

                order_kernel_config_params_srs->done_shared[cell_count]=(uint8_t*)done_shared_srs[cell_idx]->addr();

                order_kernel_config_params_srs->early_rx_packets[cell_count]=&srsCountersD()[cell_idx].early;
                order_kernel_config_params_srs->on_time_rx_packets[cell_count]=&srsCountersD()[cell_idx].on_time;
                order_kernel_config_params_srs->late_rx_packets[cell_count]=&srsCountersD()[cell_idx].late;
                order_kernel_config_params_srs->next_slot_early_rx_packets[cell_count]=cell_ptr->getNextSlotEarlyRxPacketsSRS();
                order_kernel_config_params_srs->next_slot_on_time_rx_packets[cell_count]=cell_ptr->getNextSlotOnTimeRxPacketsSRS();
                order_kernel_config_params_srs->next_slot_late_rx_packets[cell_count]=cell_ptr->getNextSlotLateRxPacketsSRS();

                order_kernel_config_params_srs->next_slot_rx_packets_count[cell_count] = cell_ptr->getNextSlotRxPacketCountSRS();
                order_kernel_config_params_srs->next_slot_rx_bytes_count[cell_count]   = cell_ptr->getNextSlotRxByteCountSRS();

                if(pdctx->enableOKTb())
                {
                    order_kernel_config_params_srs->fh_buf_ok_tb_slot[cell_count]=pdctx->getFhBufOkTbSrs(cell_idx)+ (fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB)*(MAX_PKTS_PER_SLOT_OK_TB*pdctx->getConfigOkTbMaxPacketSize());
                    order_kernel_config_params_srs->fh_buf_ok_tb_next_slot[cell_count]=pdctx->getFhBufOkTbSrs(cell_idx)+ ((fh_buf_slot_idx+1)%MAX_UL_SLOTS_OK_TB)*(MAX_PKTS_PER_SLOT_OK_TB*pdctx->getConfigOkTbMaxPacketSize());
                    pdctx->getOkTbConfigSrs(cell_idx)->num_rx_packets[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB]=0;
                    pdctx->getOkTbConfigSrs(cell_idx)->num_srs_prbs[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB]=srsNumPrb[cell_idx];
                    pdctx->getOkTbConfigSrs(cell_idx)->frameId[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB]=oran_ind.oframe_id_;
                    pdctx->getOkTbConfigSrs(cell_idx)->subframeId[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB]=oran_ind.osfid_;
                    pdctx->getOkTbConfigSrs(cell_idx)->slotId[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB]=oran_ind.oslotid_;
                    pdctx->getOkTbConfigSrs(cell_idx)->srs_eAxC_num=eAxC_srs_num[cell_idx];
                    order_kernel_config_params_srs->next_slot_num_prb_ch1[cell_count]=cell_ptr->getNextSlotNumPrbCh3();
                    for(int tmp = 0; tmp < eAxC_srs_num[cell_idx]; tmp++)
                    {
                        pdctx->getOkTbConfigSrs(cell_idx)->srs_eAxC_map[tmp]=((uint16_t*)(eAxC_srs_map_gdr[cell_idx]->addrh()))[tmp];
                    }
                    pdctx->getOkTbConfigSrs(cell_idx)->cell_id=cell_ptr->getPhyId();
                    order_kernel_config_params_srs->rx_packets_count[cell_count]=(uint32_t*)&pdctx->getOkTbConfigSrs(cell_idx)->num_rx_packets[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB];
                }
                else
                {
                    // With SRS packet tracing on, the kernel writes one word per symbol through these.
                    static_assert(std::tuple_size_v<decltype(nv::SrsCellCounters::rx_packets)> >= ORAN_MAX_SYMBOLS &&
                                  std::tuple_size_v<decltype(nv::SrsCellCounters::rx_bytes)> >= ORAN_MAX_SYMBOLS);
                    order_kernel_config_params_srs->rx_packets_count[cell_count]           = srsCountersD()[cell_idx].rx_packets.data();
                    order_kernel_config_params_srs->rx_bytes_count[cell_count]             = srsCountersD()[cell_idx].rx_bytes.data();
                    order_kernel_config_params_srs->rx_packets_dropped_count[cell_count]   = &srsCountersD()[cell_idx].dropped;
                }                

                order_kernel_config_params_srs->rx_packets_ts[cell_count]=(uint64_t*)rx_packets_ts_srs[cell_idx]->addrd();
                order_kernel_config_params_srs->rx_packets_ts_earliest[cell_count]=(uint64_t*)rx_packets_ts_earliest_srs[cell_idx]->addrd();
                order_kernel_config_params_srs->rx_packets_ts_latest[cell_count]=(uint64_t*)rx_packets_ts_latest_srs[cell_idx]->addrd();
                order_kernel_config_params_srs->rx_packets_per_sym_count[cell_count]=(uint32_t*)rx_packets_count_per_sym_srs[cell_idx]->addrd();
                order_kernel_config_params_srs->next_slot_rx_packets_ts[cell_count]=(uint64_t*)cell_ptr->getNextSlotRxPacketTsSRS();
                order_kernel_config_params_srs->next_slot_rx_packets_per_sym_count[cell_count]=(uint32_t*)cell_ptr->getNextSlotRxPacketCountPerSymSRS();                 

                order_kernel_config_params_srs->slot_start[cell_count]=slot_start[cell_idx].count();
                order_kernel_config_params_srs->ta4_min_ns[cell_count]=ta4_min_ns_srs[cell_idx];
                order_kernel_config_params_srs->ta4_max_ns[cell_count]=ta4_max_ns_srs[cell_idx];

                order_kernel_config_params_srs->slot_duration[cell_count]=cell_ptr->getTtiNsFromMu(cell_ptr->getMu());

                order_kernel_config_params_srs->srs_eAxC_map[cell_count]=(uint16_t*)eAxC_srs_map_gdr[cell_idx]->addrd();
                order_kernel_config_params_srs->srs_eAxC_num[cell_count]=eAxC_srs_num[cell_idx];
                order_kernel_config_params_srs->srs_buffer[cell_count]=buf_srs[cell_idx];
                order_kernel_config_params_srs->srs_prb_x_slot[cell_count]=srs_prbs_x_slot[cell_count];
                order_kernel_config_params_srs->srs_prb_stride[cell_count]=cell_ptr->getSrsPrbStride();
                order_kernel_config_params_srs->srs_ordered_prbs[cell_count]=(uint32_t*)ordered_prbs_srs[cell_idx]->addrd();
                order_kernel_config_params_srs->srs_start_sym[cell_count]=srs_start_symbol[cell_idx];
                order_kernel_config_params_srs->order_kernel_last_timeout_error_time[cell_count]=(uint64_t*)cell_ptr->getOrderkernelSrsLastTimeoutErrorTimeItem();
                // Arm the word the kernel polls: exit_cond_d[cell_count] above points at [cell_idx].
                DOCA_GPUNETIO_VOLATILE(exitCondH(ExitCondKind::Srs)[cell_idx]) = ORDER_KERNEL_RUNNING;
                
                num_order_cells_srs++;
                cell_count++;
    /*
                NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-0] DOCA GPU RxQ Info({}),DOCA Sem Num({}),Last Sem Item({}),Last Ordered Item({})",
                                (void*)order_kernel_config_params_srs->rxq_info_gpu[cell_count],
                                order_kernel_config_params_srs->sem_order_num[cell_count],
                                (void*)order_kernel_config_params_srs->last_sem_idx_rx_h[cell_count],
                                (void*)order_kernel_config_params_srs->last_sem_idx_order_h[cell_count]);
                NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-1] Cell ID({}),SFN({}),Sub-frame({}),Slot({}),BFP({}),Beta({})",
                                order_kernel_config_params_srs->cell_id[cell_count],
                                oran_ind.oframe_id_,oran_ind.osfid_,oran_ind.oslotid_,
                                order_kernel_config_params_srs->comp_meth[cell_count],
                                order_kernel_config_params_srs->beta[cell_count]);
                NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-2] Ordered Barrier flag addr({}),Done shared addr({}),SlotStart({}),ta4_min_ns({}),ta4_max_ns({}),slot_duration({})",
                                (void*)order_kernel_config_params_srs->barrier_flag,
                                (void*)order_kernel_config_params_srs->done_shared[cell_count],
                                order_kernel_config_params_srs->slot_start[cell_count],
                                order_kernel_config_params_srs->ta4_min_ns[cell_count],
                                order_kernel_config_params_srs->ta4_max_ns[cell_count],
                                order_kernel_config_params_srs->slot_duration[cell_count]);
                NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-3] srs_eAxC_map({}),eAxC_srs_num({}),srs_eAxC_val0({:x}),srs_eAxC_val1({:x}),srs_buffer({}),srsNumPrb({}),srs_prb_stride({}),srs_ordered_prb_addr({})",
                                (void*)order_kernel_config_params_srs->srs_eAxC_map[cell_count],
                                order_kernel_config_params_srs->srs_eAxC_num[cell_count],
                                ((uint16_t*)(eAxC_srs_map_gdr[cell_idx]->addrh()))[0],
                                ((uint16_t*)(eAxC_srs_map_gdr[cell_idx]->addrh()))[1],
                                (void*)order_kernel_config_params_srs->srs_buffer[cell_count],
                                order_kernel_config_params_srs->srs_prb_x_slot[cell_count],
                                order_kernel_config_params_srs->srs_prb_stride[cell_count],
                                ((void*)order_kernel_config_params_srs->srs_ordered_prbs[cell_count]));
                                
    */
            }
        }

        if(pdctx->enableOKTb())
        {
            pdctx->setConfigOkTbSrsNumSlots((fh_buf_slot_idx+1));
        }

        // Snapshot is ready for AGGR3. Keep order_launched_srs after the completion
        // event is queued so waitToStartGPUEvent() cannot race a future record.
        srs_skip_snapshot_ready_.store(true, std::memory_order_release);

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
        ///////// Start Order Kernel
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#if !USE_ORDER_KERNEL_GRAPH
        CUDA_DRIVER_CHECK(cuEventRecord(start_idle_srs, first_strm));
        CUDA_DRIVER_CHECK(cuEventRecord(start_order_srs, first_strm));
#else
#if CUDA_VERSION < 13040
        if(pdctx->getUseGreenContexts() != 0)
        {
            CUDA_DRIVER_CHECK(cuEventRecord(start_idle_srs, first_strm));
            CUDA_DRIVER_CHECK(cuEventRecord(start_order_srs, first_strm));
        }
#endif
#endif

        if(pdctx->enableOKTb())
        {
            if(launch_receive_kernel_for_test_bench(
                                    pdctx->getOrderKernelFunctions().receive_kernel_for_test_bench,
                                    first_strm,
                                    order_kernel_config_params_srs->rxq_info_gpu,
                                    order_kernel_config_params_srs->sem_gpu,
                                    order_kernel_config_params_srs->sem_order_num,

                                    order_kernel_config_params_srs->cell_id,
                                    order_kernel_config_params_srs->order_kernel_exit_cond_d, // Notify CPU order kernel completion
                                    order_kernel_config_params_srs->last_sem_idx_rx_h,
                                    order_kernel_config_params_srs->bit_width,

                                    pdctx->getUlOrderTimeoutGPUSrs(),
                                    pdctx->getUlOrderTimeoutFirstPktGPUSrs(),
                                    pdctx->getUlOrderMaxRxPkts(),
                                    pdctx->getConfigOkTbMaxPacketSize(),

                                    oran_ind.oframe_id_,
                                    oran_ind.osfid_,
                                    oran_ind.oslotid_,

                                    order_kernel_config_params_srs->rx_packets_count,
                                    order_kernel_config_params_srs->next_slot_rx_packets_count,
                                    order_kernel_config_params_srs->next_slot_num_prb_ch1,
                                    nullptr,

                                    /*FH buffer*/
                                    order_kernel_config_params_srs->fh_buf_ok_tb_slot,
                                    order_kernel_config_params_srs->fh_buf_ok_tb_next_slot,

                                    /* PUSCH/PRACH info */
                                    nullptr,
                                    nullptr,
                                    0, 0, 0, 0,

                                    /* SRS info */
                                    order_kernel_config_params_srs->srs_prb_x_slot,
                                    num_order_cells_srs,
                                    USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_exec_srs_ : nullptr,
                                    USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_node_srs_ : nullptr
                                ))
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, " Run ORDER {} error", getId());
                return EINVAL;
            }
        }
        else
        {
            if(pdctx->getUlOrderKernelMode()==0) //Ping-Pong mode
            {
                if(pdctx->get_ru_type_for_srs_proc() != SINGLE_SECT_MODE) { //Launch SRS order kernel only for non FX RU here -- srsCellMask is 0 for ru_type::SINGLE_SECT_MODE
                    const auto& okf = pdctx->getOrderKernelFunctions();
                    if(launch_order_kernel_doca_single_subSlot(okf.order_kernel_doca_single_subSlot,
                                            okf.pingpong_trace_srs,
                                            okf.pingpong_trace_srs_pusch,
                                            okf.pingpong_trace_no_srs,
                                            okf.pingpong_no_trace_srs,
                                            okf.pingpong_no_trace_srs_pusch,
                                            okf.pingpong_no_trace_no_srs,
                                            first_strm,
                                            order_kernel_config_params_srs->rxq_info_gpu,
                                            order_kernel_config_params_srs->sem_gpu,
                                            order_kernel_config_params_srs->sem_gpu_aerial_fh,
                                            order_kernel_config_params_srs->sem_order_num,

                                            order_kernel_config_params_srs->cell_id,
                                            order_kernel_config_params_srs->ru_type,
                                            order_kernel_config_params_srs->cell_health,

                                            order_kernel_config_params_srs->start_cuphy_d, // Unblock cuPHY
                                            order_kernel_config_params_srs->order_kernel_exit_cond_d, // Notify CPU order kernel completion

                                            order_kernel_config_params_srs->last_sem_idx_rx_h,
                                            order_kernel_config_params_srs->last_sem_idx_order_h,

                                            0, //Ping-Pong mode
                                            pdctx->getUlOrderTimeoutGPUSrs(),
                                            pdctx->getUlOrderTimeoutFirstPktGPUSrs(),
                                            pdctx->getUlOrderTimeoutLogInterval(),
                                            pdctx->getUlOrderTimeoutGPULogEnable(),
                                            pdctx->getUlOrderMaxRxPkts(),
                                            pdctx->getUlOrderRxPktsTimeout(),
                                            0,

                                            oran_ind.oframe_id_,
                                            oran_ind.osfid_,
                                            oran_ind.oslotid_,
                                            order_kernel_config_params_srs->comp_meth,
                                            order_kernel_config_params_srs->bit_width,
                                            DEFAULT_PRB_STRIDE,
                                            order_kernel_config_params_srs->beta,
                                            order_kernel_config_params_srs->barrier_flag, //((int*)order_barrier_flag->addr()),
                                            order_kernel_config_params_srs->done_shared,

                                            /* RX time stats */
                                            order_kernel_config_params_srs->early_rx_packets,
                                            order_kernel_config_params_srs->on_time_rx_packets,
                                            order_kernel_config_params_srs->late_rx_packets,
                                            order_kernel_config_params_srs->next_slot_early_rx_packets,
                                            order_kernel_config_params_srs->next_slot_on_time_rx_packets,
                                            order_kernel_config_params_srs->next_slot_late_rx_packets,                                         
                                            order_kernel_config_params_srs->slot_start,
                                            order_kernel_config_params_srs->ta4_min_ns,
                                            order_kernel_config_params_srs->ta4_max_ns,
                                            order_kernel_config_params_srs->slot_duration,
                                            order_kernel_config_params_srs->order_kernel_last_timeout_error_time,
                                            (uint8_t)pdctx->getUlRxPktTracingLevelSrs(),
                                            order_kernel_config_params_srs->rx_packets_ts,
                                            order_kernel_config_params_srs->rx_packets_count,     
                                            order_kernel_config_params_srs->rx_bytes_count,     
                                            order_kernel_config_params_srs->rx_packets_ts_earliest,
                                            order_kernel_config_params_srs->rx_packets_ts_latest,
                                            order_kernel_config_params_srs->next_slot_rx_packets_ts,
                                            order_kernel_config_params_srs->next_slot_rx_packets_count,
                                            order_kernel_config_params_srs->next_slot_rx_bytes_count,
                                            order_kernel_config_params_srs->rx_packets_dropped_count,
                                            nullptr,
                                            nullptr,

                                            /*Sub-slot Processing*/
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            pusch_prb_non_zero,

                                            /* PUSCH info */
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            nullptr,

                                            /* PRACH info */
                                            nullptr,
                                            nullptr,
                                            nullptr, nullptr, nullptr, nullptr,
                                            0, 0, 0, 0,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            nullptr,

                                            /* SRS info (not used for non-SRS UL launch)*/
                                            order_kernel_config_params_srs->srs_eAxC_map,
                                            order_kernel_config_params_srs->srs_eAxC_num,
                                            order_kernel_config_params_srs->srs_buffer,
                                            order_kernel_config_params_srs->srs_prb_x_slot,
                                            order_kernel_config_params_srs->srs_prb_stride,
                                            order_kernel_config_params_srs->srs_ordered_prbs,
                                            order_kernel_config_params_srs->srs_start_sym,

                                            num_order_cells_srs,
                                            /* PCAP capture info */
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            0,
                                            0,
                                            0,
                                            /* SRS enable */
                                            1,
                                            USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_exec_srs_ : nullptr,
                                            USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_node_srs_ : nullptr
                                        ))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, " Run ORDER {} error", getId());
                        return EINVAL;
                    }
            }
            }
            else
            {
                if(launch_order_kernel_doca_single_srs(pdctx->getOrderKernelFunctions().order_kernel_doca_single_srs,
                                        first_strm,
                                        order_kernel_config_params_srs->rxq_info_gpu,
                                        order_kernel_config_params_srs->sem_gpu,
                                        order_kernel_config_params_srs->sem_order_num,

                                        order_kernel_config_params_srs->cell_id,
                                        order_kernel_config_params_srs->ru_type,

                                        order_kernel_config_params_srs->start_cuphy_d, // Unblock cuPHY
                                        order_kernel_config_params_srs->order_kernel_exit_cond_d, // Notify CPU order kernel completion

                                        order_kernel_config_params_srs->last_sem_idx_rx_h,
                                        order_kernel_config_params_srs->last_sem_idx_order_h,

                                        pdctx->getUlOrderTimeoutGPUSrs(),
                                        pdctx->getUlOrderTimeoutFirstPktGPUSrs(),
                                        pdctx->getUlOrderMaxRxPkts(),//TODO:Tune this value for SRS

                                        oran_ind.oframe_id_,
                                        oran_ind.osfid_,
                                        oran_ind.oslotid_,
                                        order_kernel_config_params_srs->comp_meth,
                                        order_kernel_config_params_srs->bit_width,
                                        DEFAULT_PRB_STRIDE,
                                        order_kernel_config_params_srs->beta,
                                        order_kernel_config_params_srs->barrier_flag, //((int*)order_barrier_flag->addr()),
                                        order_kernel_config_params_srs->done_shared,

                                        /* SRS RX time stats */
                                        order_kernel_config_params_srs->early_rx_packets,
                                        order_kernel_config_params_srs->on_time_rx_packets,
                                        order_kernel_config_params_srs->late_rx_packets,
                                        order_kernel_config_params_srs->next_slot_early_rx_packets,
                                        order_kernel_config_params_srs->next_slot_on_time_rx_packets,
                                        order_kernel_config_params_srs->next_slot_late_rx_packets,
                                        order_kernel_config_params_srs->rx_packets_count,
                                        order_kernel_config_params_srs->rx_bytes_count,
                                        order_kernel_config_params_srs->next_slot_rx_packets_count,
                                        order_kernel_config_params_srs->next_slot_rx_bytes_count,
                                        (uint8_t)pdctx->getUlRxPktTracingLevelSrs(),
                                        order_kernel_config_params_srs->rx_packets_ts,
                                        order_kernel_config_params_srs->rx_packets_per_sym_count,     
                                        order_kernel_config_params_srs->rx_packets_ts_earliest,
                                        order_kernel_config_params_srs->rx_packets_ts_latest,
                                        order_kernel_config_params_srs->next_slot_rx_packets_ts,
                                        order_kernel_config_params_srs->next_slot_rx_packets_per_sym_count,                                 
                                        order_kernel_config_params_srs->slot_start,
                                        order_kernel_config_params_srs->ta4_min_ns,
                                        order_kernel_config_params_srs->ta4_max_ns,
                                        order_kernel_config_params_srs->slot_duration,
                                        /* SRS info */
                                        order_kernel_config_params_srs->srs_eAxC_map,
                                        order_kernel_config_params_srs->srs_eAxC_num,
                                        order_kernel_config_params_srs->srs_buffer,
                                        order_kernel_config_params_srs->srs_prb_x_slot,
                                        order_kernel_config_params_srs->srs_prb_stride,
                                        order_kernel_config_params_srs->srs_ordered_prbs,
                                        order_kernel_config_params_srs->srs_start_sym,
                                        num_order_cells_srs,
                                        USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_exec_srs_ : nullptr,
                                        USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_node_srs_ : nullptr
                                    ))
                {
                    NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, " Run ORDER {} error", getId());
                    return EINVAL;
                }
            }            
        }


#if !USE_ORDER_KERNEL_GRAPH
        CUDA_DRIVER_CHECK(cuEventRecord(end_order_srs, first_strm));
#else
#if CUDA_VERSION < 13040
        if(pdctx->getUseGreenContexts() != 0)
        {
            CUDA_DRIVER_CHECK(cuEventRecord(end_order_srs, first_strm));
        }
#endif
#endif
        // Notify CPU RX thread (can be replaced by cuEvent?)
        // gkf.kernel_write was resolved under ulMpsCtx
        // first_strm must be created under ulMpsCtx to ensure  context match is safe.
        const auto& gkf = pdctx->getGenericKernelFunctions();
#if !USE_ORDER_KERNEL_GRAPH
        launch_kernel_write(gkf.kernel_write, first_strm, (uint32_t*)start_cuphy_srs_cpu_h->addr(), 1);
#else
#if CUDA_VERSION < 13040
        if(pdctx->getUseGreenContexts() != 0)
        {
            launch_kernel_write(gkf.kernel_write, first_strm, (uint32_t*)start_cuphy_srs_cpu_h->addr(), 1);
        }
#endif
#endif
        setOrderLaunchedStatusSrs(true);
    }
    
    if(nonSrsUlCellMask) //PUSCH/PUCCH/PRACH
    {
        if(pdctx->cpuCommEnabled())
        {
            memset(orderKernelConfigParamsCpuInitComms, 0, sizeof(orderKernelConfigParamsCpuInitComms_t));

            ACCESS_ONCE(*((int*)order_barrier_flag->addrh())) = 0;
            orderKernelConfigParamsCpuInitComms->barrier_flag=(int*)order_barrier_flag->addrd();
        
            first_strm=pdctx->getUlOrderStreamPd();

            NVLOGD_FMT(TAG, "[CPU Init Comms]Cell mask for non SRS UL channels: {}", nonSrsUlCellMask);

            cell_count = 0;

            //Loop to populate Order kernel config params for all the needed cells
            for(cell_idx=0;cell_idx<num_order_cells;cell_idx++)
            {
                if(nonSrsUlCellMask & (1 << cell_idx))
                {
                    cell_ptr = pdctx->getCellById(cell_id[cell_idx]);
                    if(cell_ptr == nullptr)
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "No cell for this ORDER {}", getId());
                        return EINVAL;
                    }
                    if(
                        (buf_st_1[cell_idx] == nullptr || puschNumPrb[cell_idx] == 0) &&
                        ( (buf_st_3_o0[cell_idx] == nullptr && buf_st_3_o1[cell_idx] == nullptr && buf_st_3_o2[cell_idx] == nullptr && buf_st_3_o3[cell_idx] == nullptr) || prachNumPrb[cell_idx] == 0)
                    )
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Nothing to reorder ORDER {}", getId());
                        return EINVAL;
                    }

                    if(
                        (buf_st_1[cell_idx] != nullptr && puschNumPrb[cell_idx] == 0) ||
                        ((buf_st_3_o0[cell_idx] != nullptr && buf_st_3_o1[cell_idx] != nullptr && buf_st_3_o2[cell_idx] != nullptr && buf_st_3_o3[cell_idx] != nullptr) && prachNumPrb[cell_idx] == 0)
                    )
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Nothing to reorder ORDER {}", getId());
                        return EINVAL;
                    }

                    pusch_prbs_x_slot[cell_count] = puschNumPrb[cell_idx];
                    prach_prbs_x_slot[cell_count] = prachNumPrb[cell_idx];

                    orderKernelConfigParamsCpuInitComms->start_cuphy_d[cell_count]= (uint32_t*)start_cuphy_gdr[cell_idx]->addrd();
                    orderKernelConfigParamsCpuInitComms->order_kernel_exit_cond_d[cell_count]=&exitCondD(ExitCondKind::Pusch)[cell_idx];
                    orderKernelConfigParamsCpuInitComms->last_sem_idx_order_h[cell_count]=cell_ptr->getLastOrderedItem();
                    rx_order_item = fhproxy->getRxOrderItemsPeer(cell_ptr->getPeerId());
                    if(rx_order_item == nullptr)
                    {
                        NVLOGE(TAG, AERIAL_CUPHYDRV_API_EVENT, " Peer id not valid %lu\n", cell_ptr->getPeerId());
                        return EINVAL;
                    }
                    orderKernelConfigParamsCpuInitComms->ready_list[cell_count]=(uint32_t*)rx_order_item->sync_ready_list_gdr->addrd();
                    orderKernelConfigParamsCpuInitComms->rx_queue_sync_list[cell_count]=rx_order_item->sync_list;

                    orderKernelConfigParamsCpuInitComms->comp_meth[cell_count]=(int)cell_ptr->getULCompMeth();
                    orderKernelConfigParamsCpuInitComms->bit_width[cell_count]=(int)cell_ptr->getULBitWidth();
                    
                    if((orderKernelConfigParamsCpuInitComms->bit_width[cell_count] != BFP_NO_COMPRESSION &&
                        orderKernelConfigParamsCpuInitComms->bit_width[cell_count] != BFP_COMPRESSION_14_BITS &&
                        orderKernelConfigParamsCpuInitComms->bit_width[cell_count] != BFP_COMPRESSION_9_BITS &&
                        orderKernelConfigParamsCpuInitComms->comp_meth[cell_count] == (int)aerial_fh::UserDataCompressionMethod::BLOCK_FLOATING_POINT) ||
                    (orderKernelConfigParamsCpuInitComms->bit_width[cell_count] != 16 &&
                        orderKernelConfigParamsCpuInitComms->comp_meth[cell_count] == (int)aerial_fh::UserDataCompressionMethod::NO_COMPRESSION))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Run ORDER {} error, cell id {}, unsupported comp_meth {}, bitwidth {}\n", getId(), cell_idx, orderKernelConfigParamsCpuInitComms->comp_meth[cell_idx], orderKernelConfigParamsCpuInitComms->bit_width[cell_idx]);
                        return EINVAL;
                    }

                    orderKernelConfigParamsCpuInitComms->beta[cell_count]=(float)cell_ptr->getBetaUlPowerScaling();
                    orderKernelConfigParamsCpuInitComms->sem_order_num[cell_count]=RX_QUEUE_SYNC_LIST_ITEMS;

                    orderKernelConfigParamsCpuInitComms->done_shared[cell_count]=(uint8_t*)done_shared[cell_idx]->addr();

                    orderKernelConfigParamsCpuInitComms->early_rx_packets[cell_count]=&puschCountersD()[cell_idx].early;
                    orderKernelConfigParamsCpuInitComms->on_time_rx_packets[cell_count]=&puschCountersD()[cell_idx].on_time;
                    orderKernelConfigParamsCpuInitComms->late_rx_packets[cell_count]=&puschCountersD()[cell_idx].late;
                    orderKernelConfigParamsCpuInitComms->next_slot_early_rx_packets[cell_count]=cell_ptr->getNextSlotEarlyRxPackets();
                    orderKernelConfigParamsCpuInitComms->next_slot_on_time_rx_packets[cell_count]=cell_ptr->getNextSlotOnTimeRxPackets();
                    orderKernelConfigParamsCpuInitComms->next_slot_late_rx_packets[cell_count]=cell_ptr->getNextSlotLateRxPackets();
                    orderKernelConfigParamsCpuInitComms->rx_packets_ts[cell_count]=(uint64_t*)rx_packets_ts[cell_idx]->addrd();
                    orderKernelConfigParamsCpuInitComms->rx_packets_count[cell_count]=(uint32_t*)rx_packets_count[cell_idx]->addrd();
                    orderKernelConfigParamsCpuInitComms->rx_bytes_count[cell_count]=(uint32_t*)rx_bytes_count[cell_idx]->addrd();
                    orderKernelConfigParamsCpuInitComms->rx_packets_ts_earliest[cell_count]=(uint64_t*)rx_packets_ts_earliest[cell_idx]->addrd();
                    orderKernelConfigParamsCpuInitComms->rx_packets_ts_latest[cell_count]=(uint64_t*)rx_packets_ts_latest[cell_idx]->addrd();
                    orderKernelConfigParamsCpuInitComms->next_slot_rx_packets_ts[cell_count]=(uint64_t*)cell_ptr->getNextSlotRxPacketTs();
                    orderKernelConfigParamsCpuInitComms->next_slot_rx_packets_count[cell_count]=(uint32_t*)cell_ptr->getNextSlotRxPacketCount();
                    orderKernelConfigParamsCpuInitComms->next_slot_rx_bytes_count[cell_count]=(uint32_t*)cell_ptr->getNextSlotRxByteCount();  

                    orderKernelConfigParamsCpuInitComms->slot_start[cell_count]=slot_start[cell_idx].count();
                    orderKernelConfigParamsCpuInitComms->ta4_min_ns[cell_count]=ta4_min_ns[cell_idx];
                    orderKernelConfigParamsCpuInitComms->ta4_max_ns[cell_count]=ta4_max_ns[cell_idx];
                    orderKernelConfigParamsCpuInitComms->slot_duration[cell_count]=cell_ptr->getTtiNsFromMu(cell_ptr->getMu());                    
                    
                    orderKernelConfigParamsCpuInitComms->pusch_eAxC_map[cell_count]=(uint16_t*)eAxC_map_gdr[cell_idx]->addrd();
                    orderKernelConfigParamsCpuInitComms->pusch_eAxC_num[cell_count]=eAxC_num[cell_idx];
                    orderKernelConfigParamsCpuInitComms->pusch_buffer[cell_count]=buf_st_1[cell_idx];
                    orderKernelConfigParamsCpuInitComms->pusch_prb_x_slot[cell_count]=pusch_prbs_x_slot[cell_count];
                    orderKernelConfigParamsCpuInitComms->pusch_prb_x_symbol[cell_count]=pusch_prbs_x_slot[cell_count];
                    orderKernelConfigParamsCpuInitComms->pusch_prb_x_symbol_x_antenna[cell_count]=pusch_prbs_x_slot[cell_count];
                    orderKernelConfigParamsCpuInitComms->pusch_prb_stride[cell_count]=cell_ptr->getPuschPrbStride();
                    orderKernelConfigParamsCpuInitComms->pusch_ordered_prbs[cell_count]=&puschCountersD()[cell_idx].ordered_prbs_pusch;

                    orderKernelConfigParamsCpuInitComms->prach_eAxC_map[cell_count]=(uint16_t*)eAxC_prach_map_gdr[cell_idx]->addrd();
                    orderKernelConfigParamsCpuInitComms->prach_eAxC_num[cell_count]=eAxC_prach_num[cell_idx];
                    orderKernelConfigParamsCpuInitComms->prach_buffer_0[cell_count]=buf_st_3_o0[cell_idx];
                    orderKernelConfigParamsCpuInitComms->prach_buffer_1[cell_count]=buf_st_3_o1[cell_idx];
                    orderKernelConfigParamsCpuInitComms->prach_buffer_2[cell_count]=buf_st_3_o2[cell_idx];
                    orderKernelConfigParamsCpuInitComms->prach_buffer_3[cell_count]=buf_st_3_o3[cell_idx];
                    orderKernelConfigParamsCpuInitComms->prach_prb_x_slot[cell_count]=prach_prbs_x_slot[cell_count];
                    orderKernelConfigParamsCpuInitComms->prach_prb_x_symbol[cell_count]=prach_prbs_x_slot[cell_count];
                    orderKernelConfigParamsCpuInitComms->prach_prb_x_symbol_x_antenna[cell_count]=prach_prbs_x_slot[cell_count];
                    orderKernelConfigParamsCpuInitComms->prach_prb_stride[cell_count]=cell_ptr->getPrachPrbStride();
                    orderKernelConfigParamsCpuInitComms->prach_ordered_prbs[cell_count]=&puschCountersD()[cell_idx].ordered_prbs_prach;

                    for(sym_idx=0;sym_idx<ORAN_PUSCH_SYMBOLS_X_SLOT;sym_idx++){
                        ACCESS_ONCE(*((uint32_t*)pusch_prb_symbol_map_gdr->addrh()+(cell_count*ORAN_PUSCH_SYMBOLS_X_SLOT)+sym_idx))=(uint32_t)pusch_prb_symbol_map[(cell_idx*ORAN_PUSCH_SYMBOLS_X_SLOT)+sym_idx];
                    }    

                    // Arm the word the kernel polls: exit_cond_d[cell_count] above points at [cell_idx].
                    DOCA_GPUNETIO_VOLATILE(exitCondH(ExitCondKind::Pusch)[cell_idx]) = ORDER_KERNEL_IDLE;

                    num_order_cells_nonSrsUl++;
                    cell_count++;        
            /*
                    NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-0] DOCA GPU RxQ Info({}),DOCA Sem Num({}),Last Sem Item({}),Last Ordered Item({})",(void*)order_kernel_config_params->rxq_info_gpu[cell_count],order_kernel_config_params->sem_order_num[cell_count],(void*)order_kernel_config_params->last_sem_idx_rx_h[cell_count],(void*)order_kernel_config_params->last_sem_idx_order_h[cell_count]);
                    NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-1] Cell ID({}),SFN({}),Sub-frame({}),Slot({}),BFP({}),Beta({})",order_kernel_config_params->cell_id[cell_count],oran_ind.oframe_id_,oran_ind.osfid_,oran_ind.oslotid_,order_kernel_config_params->comp_meth[cell_count],order_kernel_config_params->beta[cell_count]);
                    NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-2] Ordered Barrier flag addr({}),Done shared addr({}),SlotStart({}),ta4_min_ns({}),ta4_max_ns({}),slot_duration({})",(void*)order_kernel_config_params->barrier_flag,(void*)order_kernel_config_params->done_shared[cell_count],order_kernel_config_params->slot_start[cell_count],order_kernel_config_params->ta4_min_ns[cell_count],order_kernel_config_params->ta4_max_ns[cell_count],order_kernel_config_params->slot_duration[cell_count]);
                    NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-3] pusch_eAxC_map({}),eAxC_pusch_num({}),pusch_buffer({}),puschNumPrb({}),pusch_prb_stride({}),pusch_ordered_prb_addr({})",(void*)order_kernel_config_params->pusch_eAxC_map[cell_count],order_kernel_config_params->pusch_eAxC_num[cell_count],(void*)order_kernel_config_params->pusch_buffer[cell_count],order_kernel_config_params->pusch_prb_x_slot[cell_count],order_kernel_config_params->pusch_prb_stride[cell_count],((void*)order_kernel_config_params->pusch_ordered_prbs[cell_count]));
                    NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-4] prach_eAxC_map({}),eAxC_prach_num({}),prach_buffer({}),prachSectionId_o0({}),prachNumPrb({}),prach_prb_stride({}),prach_ordered_prb_addr({})",(void*)order_kernel_config_params->prach_eAxC_map[cell_count],order_kernel_config_params->prach_eAxC_num[cell_count],(void*)order_kernel_config_params->prach_buffer_0[cell_count],prachSectionId_o0,order_kernel_config_params->prach_prb_x_slot[cell_count],order_kernel_config_params->prach_prb_stride[cell_count],((void*)order_kernel_config_params->prach_ordered_prbs[cell_count]));
            */
                }
            }
            for(sym_idx=0;sym_idx<ORAN_PUSCH_SYMBOLS_X_SLOT;sym_idx++){
                ACCESS_ONCE(*((uint32_t*)num_order_cells_sym_mask_arr->addrh()+sym_idx))=(uint32_t)num_order_cells_sym_mask[sym_idx];
            }            
            orderKernelConfigParamsCpuInitComms->pusch_prb_symbol_map_d=(uint32_t*)pusch_prb_symbol_map_gdr->addrd();
            orderKernelConfigParamsCpuInitComms->sym_ord_done_sig_arr=sym_ord_arr_addr;
            orderKernelConfigParamsCpuInitComms->sym_ord_done_mask_arr=(uint32_t*)sym_ord_done_mask_arr->addrd();
            orderKernelConfigParamsCpuInitComms->num_order_cells_sym_mask_arr=(uint32_t*)num_order_cells_sym_mask_arr->addrd();

            // CPU Order has no health-based SRS skip. Publish the initialized (all-zero)
            // snapshot so AGGR3 does not wait for srs_skip_snapshot_ready_ on SINGLE_SECT.
            if(pdctx->get_ru_type_for_srs_proc() == SINGLE_SECT_MODE)
            {
                srs_skip_snapshot_ready_.store(true, std::memory_order_release);
            }

            ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
            ///////// Start Order Kernel
            ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#if !USE_ORDER_KERNEL_GRAPH
            CUDA_DRIVER_CHECK(cuEventRecord(start_idle, first_strm));
            CUDA_DRIVER_CHECK(cuEventRecord(start_order, first_strm));
#else
#if CUDA_VERSION < 13040
            if(pdctx->getUseGreenContexts() != 0)
            {
                CUDA_DRIVER_CHECK(cuEventRecord(start_idle, first_strm));
                CUDA_DRIVER_CHECK(cuEventRecord(start_order, first_strm));
            }
#endif
#endif
            if(launch_order_kernel_cpu_init_comms_single_subSlot(pdctx->getOrderKernelFunctions().order_kernel_cpu_init_comms_single_subSlot,
                                    first_strm,
                                    orderKernelConfigParamsCpuInitComms->start_cuphy_d, // Unblock cuPHY
                                    orderKernelConfigParamsCpuInitComms->order_kernel_exit_cond_d, // Notify CPU order kernel completion
                                    orderKernelConfigParamsCpuInitComms->ready_list,
                                    orderKernelConfigParamsCpuInitComms->rx_queue_sync_list,
                                    orderKernelConfigParamsCpuInitComms->last_sem_idx_order_h,
                                    orderKernelConfigParamsCpuInitComms->sem_order_num,
                                    
                                    oran_ind.oframe_id_,
                                    oran_ind.osfid_,
                                    oran_ind.oslotid_,
                                    orderKernelConfigParamsCpuInitComms->comp_meth,
                                    orderKernelConfigParamsCpuInitComms->bit_width,
                                    DEFAULT_PRB_STRIDE,
                                    orderKernelConfigParamsCpuInitComms->beta,
                                    orderKernelConfigParamsCpuInitComms->barrier_flag, //((int*)order_barrier_flag->addr()),
                                    orderKernelConfigParamsCpuInitComms->done_shared,

                                    pdctx->getUlOrderTimeoutGPU(),
                                    pdctx->getUlOrderTimeoutFirstPktGPU(),

                                    /*Sub-slot Processing*/
                                    orderKernelConfigParamsCpuInitComms->sym_ord_done_sig_arr,
                                    orderKernelConfigParamsCpuInitComms->sym_ord_done_mask_arr,
                                    orderKernelConfigParamsCpuInitComms->pusch_prb_symbol_map_d,
                                    orderKernelConfigParamsCpuInitComms->num_order_cells_sym_mask_arr,

                                    /* RX time stats */
                                    orderKernelConfigParamsCpuInitComms->early_rx_packets,
                                    orderKernelConfigParamsCpuInitComms->on_time_rx_packets,
                                    orderKernelConfigParamsCpuInitComms->late_rx_packets,
                                    orderKernelConfigParamsCpuInitComms->next_slot_early_rx_packets,
                                    orderKernelConfigParamsCpuInitComms->next_slot_on_time_rx_packets,
                                    orderKernelConfigParamsCpuInitComms->next_slot_late_rx_packets,                                         
                                    orderKernelConfigParamsCpuInitComms->slot_start,
                                    orderKernelConfigParamsCpuInitComms->ta4_min_ns,
                                    orderKernelConfigParamsCpuInitComms->ta4_max_ns,
                                    orderKernelConfigParamsCpuInitComms->slot_duration,
                                    (uint8_t)pdctx->getUlRxPktTracingLevel(),
                                    orderKernelConfigParamsCpuInitComms->rx_packets_ts,
                                    orderKernelConfigParamsCpuInitComms->rx_packets_count,
                                    orderKernelConfigParamsCpuInitComms->rx_bytes_count,     
                                    orderKernelConfigParamsCpuInitComms->rx_packets_ts_earliest,
                                    orderKernelConfigParamsCpuInitComms->rx_packets_ts_latest,
                                    orderKernelConfigParamsCpuInitComms->next_slot_rx_packets_ts,
                                    orderKernelConfigParamsCpuInitComms->next_slot_rx_packets_count,
                                    orderKernelConfigParamsCpuInitComms->next_slot_rx_bytes_count,                                                
            
                                    /* PUSCH info */
                                    orderKernelConfigParamsCpuInitComms->pusch_eAxC_map,
                                    orderKernelConfigParamsCpuInitComms->pusch_eAxC_num,
                                    orderKernelConfigParamsCpuInitComms->pusch_buffer,
                                    orderKernelConfigParamsCpuInitComms->pusch_prb_x_slot,
                                    orderKernelConfigParamsCpuInitComms->pusch_prb_x_symbol,
                                    orderKernelConfigParamsCpuInitComms->pusch_prb_x_symbol_x_antenna, orderKernelConfigParamsCpuInitComms->pusch_prb_stride,
                                    orderKernelConfigParamsCpuInitComms->pusch_ordered_prbs,
            
                                    /* PRACH info */
                                    orderKernelConfigParamsCpuInitComms->prach_eAxC_map,
                                    orderKernelConfigParamsCpuInitComms->prach_eAxC_num,
                                    orderKernelConfigParamsCpuInitComms->prach_buffer_0, orderKernelConfigParamsCpuInitComms->prach_buffer_1, orderKernelConfigParamsCpuInitComms->prach_buffer_2, orderKernelConfigParamsCpuInitComms->prach_buffer_3,
                                    prachSectionId_o0, prachSectionId_o1, prachSectionId_o2, prachSectionId_o3,
                                    orderKernelConfigParamsCpuInitComms->prach_prb_x_slot,
                                    orderKernelConfigParamsCpuInitComms->prach_prb_x_symbol,
                                    orderKernelConfigParamsCpuInitComms->prach_prb_x_symbol_x_antenna, orderKernelConfigParamsCpuInitComms->prach_prb_stride,
                                    orderKernelConfigParamsCpuInitComms->prach_ordered_prbs,
                                    num_order_cells_nonSrsUl,
                                    USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_exec_ul_ : nullptr,
                                    USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_node_ul_ : nullptr
                                ))
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, " Run ORDER {} error", getId());
                return EINVAL;
            }                        
        }
        else
        {
            uint32_t fh_buf_slot_idx=pdctx->getConfigOkTbNumSlots();
            NVLOGI_FMT(TAG,"fh_buf_slot_idx:{} frameId:{} subframeId:{} slotId:{}",fh_buf_slot_idx,oran_ind.oframe_id_,oran_ind.osfid_,oran_ind.oslotid_);
            bool srsForRuTypeAllSym= false;

            memset(order_kernel_config_params, 0, sizeof(orderKernelConfigParams_t));
            
            ACCESS_ONCE(*((int*)order_barrier_flag->addrh())) = 0;
            order_kernel_config_params->barrier_flag=(int*)order_barrier_flag->addrd();
        
            first_strm=pdctx->getUlOrderStreamPd();
            
            NVLOGD_FMT(TAG, "Cell mask for non SRS UL channels: {}", nonSrsUlCellMask);

            cell_count = 0;

            //Loop to populate Order kernel config params for all the needed cells
            for(cell_idx=0;cell_idx<num_order_cells;cell_idx++)
            {
                if(nonSrsUlCellMask & (1 << cell_idx))
                {
                    cell_ptr = pdctx->getCellById(cell_id[cell_idx]);
                    if(cell_ptr == nullptr)
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, " No cell for this ORDER {}", getId());
                        return EINVAL;
                    }
                    if((pcap_capture_cell_bitmask & (1ULL << cell_ptr->getIdx())) != 0)
                    {
                        pcap_kernel_mask |= 1ULL << cell_count;
                    }
                    if(
                        (buf_st_1[cell_idx] == nullptr || puschNumPrb[cell_idx] == 0) &&
                        ( (buf_st_3_o0[cell_idx] == nullptr && buf_st_3_o1[cell_idx] == nullptr && buf_st_3_o2[cell_idx] == nullptr && buf_st_3_o3[cell_idx] == nullptr) || prachNumPrb[cell_idx] == 0)
                    )
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, " Nothing to reorder ORDER {}", getId());
                        return EINVAL;
                    }

                    if(
                        (buf_st_1[cell_idx] != nullptr && puschNumPrb[cell_idx] == 0) ||
                        ((buf_st_3_o0[cell_idx] != nullptr && buf_st_3_o1[cell_idx] != nullptr && buf_st_3_o2[cell_idx] != nullptr && buf_st_3_o3[cell_idx] != nullptr) && prachNumPrb[cell_idx] == 0)
                    )
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, " Nothing to reorder ORDER {}", getId());
                        return EINVAL;
                    }
                    
                    pusch_prbs_x_slot[cell_count] = puschNumPrb[cell_idx];
                    prach_prbs_x_slot[cell_count] = prachNumPrb[cell_idx];

                    order_kernel_config_params->rxq_info_gpu[cell_count]=cell_ptr->docaGetRxqInfo()->eth_rxq_gpu;
                    order_kernel_config_params->sem_gpu[cell_count]=cell_ptr->docaGetRxqInfo()->sem_gpu;
                    order_kernel_config_params->sem_gpu_aerial_fh[cell_count]=cell_ptr->docaGetRxqInfo()->sem_gpu_aerial_fh;
                    order_kernel_config_params->sem_order_num[cell_count]=cell_ptr->docaGetRxqInfo()->nitems;

                    order_kernel_config_params->cell_id[cell_count]=cell_ptr->getPhyId();
                    order_kernel_config_params->ru_type[cell_count]=(int)cell_ptr->getRUType();
                    order_kernel_config_params->cell_health[cell_count]=cell_ptr->isHealthy();

                    order_kernel_config_params->start_cuphy_d[cell_count]= (uint32_t*)start_cuphy_gdr[cell_idx]->addrd();
                    order_kernel_config_params->order_kernel_exit_cond_d[cell_count]=&exitCondD(ExitCondKind::Pusch)[cell_idx];

                    order_kernel_config_params->last_sem_idx_rx_h[cell_count]=cell_ptr->getLastRxItem();
                    order_kernel_config_params->last_sem_idx_order_h[cell_count]=cell_ptr->getLastOrderedItem();

                    order_kernel_config_params->comp_meth[cell_count]=(int)cell_ptr->getULCompMeth();
                    order_kernel_config_params->bit_width[cell_count]=(int)cell_ptr->getULBitWidth();
                    if((order_kernel_config_params->bit_width[cell_count] != BFP_NO_COMPRESSION &&
                        order_kernel_config_params->bit_width[cell_count] != BFP_COMPRESSION_14_BITS &&
                        order_kernel_config_params->bit_width[cell_count] != BFP_COMPRESSION_9_BITS &&
                        order_kernel_config_params->comp_meth[cell_count] == (int)aerial_fh::UserDataCompressionMethod::BLOCK_FLOATING_POINT) ||
                    (order_kernel_config_params->bit_width[cell_count] != 16 &&
                        order_kernel_config_params->comp_meth[cell_count] == (int)aerial_fh::UserDataCompressionMethod::NO_COMPRESSION))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Run ORDER {} error, cell id {}, unsupported comp_meth {}, bitwidth {}\n", getId(), cell_idx, order_kernel_config_params->comp_meth[cell_count], order_kernel_config_params->bit_width[cell_count]);
                        return EINVAL;
                    }

                    order_kernel_config_params->beta[cell_count]=(float)cell_ptr->getBetaUlPowerScaling();

                    order_kernel_config_params->done_shared[cell_count]=(uint8_t*)done_shared[cell_idx]->addr();

                    order_kernel_config_params->early_rx_packets[cell_count]=&puschCountersD()[cell_idx].early;
                    order_kernel_config_params->on_time_rx_packets[cell_count]=&puschCountersD()[cell_idx].on_time;
                    order_kernel_config_params->late_rx_packets[cell_count]=&puschCountersD()[cell_idx].late;
                    order_kernel_config_params->next_slot_early_rx_packets[cell_count]=cell_ptr->getNextSlotEarlyRxPackets();
                    order_kernel_config_params->next_slot_on_time_rx_packets[cell_count]=cell_ptr->getNextSlotOnTimeRxPackets();
                    order_kernel_config_params->next_slot_late_rx_packets[cell_count]=cell_ptr->getNextSlotLateRxPackets();
                    order_kernel_config_params->next_slot_num_prb_ch1[cell_count]=cell_ptr->getNextSlotNumPrbCh1();
                    order_kernel_config_params->next_slot_num_prb_ch2[cell_count]=cell_ptr->getNextSlotNumPrbCh2();
                    order_kernel_config_params->rx_packets_ts[cell_count]=(uint64_t*)rx_packets_ts[cell_idx]->addrd();
                    order_kernel_config_params->rx_packets_ts_earliest[cell_count]=(uint64_t*)rx_packets_ts_earliest[cell_idx]->addrd();
                    order_kernel_config_params->rx_packets_ts_latest[cell_count]=(uint64_t*)rx_packets_ts_latest[cell_idx]->addrd();
                    order_kernel_config_params->next_slot_rx_packets_ts[cell_count]=(uint64_t*)cell_ptr->getNextSlotRxPacketTs();
                    order_kernel_config_params->next_slot_rx_packets_count[cell_count]=(uint32_t*)cell_ptr->getNextSlotRxPacketCount();  
                    order_kernel_config_params->next_slot_rx_bytes_count[cell_count]=(uint32_t*)cell_ptr->getNextSlotRxByteCount();            

                    if(cell_ptr->getRUType() == SINGLE_SECT_MODE)
                    {
                        order_kernel_config_params->srs_eAxC_map[cell_count]=(uint16_t*)eAxC_srs_map_gdr[cell_idx]->addrd();
                        order_kernel_config_params->srs_eAxC_num[cell_count]=eAxC_srs_num[cell_idx];
                        order_kernel_config_params->srs_buffer[cell_count]=buf_srs[cell_idx];
                        order_kernel_config_params->srs_prb_x_slot[cell_count]= srsNumPrb[cell_idx];
                        if(srsNumPrb[cell_idx] > 0) srsForRuTypeAllSym=true;
                        order_kernel_config_params->srs_prb_stride[cell_count]=cell_ptr->getSrsPrbStride();
                        order_kernel_config_params->srs_ordered_prbs[cell_count]=(uint32_t*)ordered_prbs_srs[cell_idx]->addrd();
                        order_kernel_config_params->srs_start_sym[cell_count]=srs_start_symbol[cell_idx];
                        order_kernel_config_params->order_kernel_last_timeout_error_time[cell_count]=(uint64_t*)cell_ptr->getOrderkernelSrsLastTimeoutErrorTimeItem();
                        // Combined Order (mode 0 and mode 1) exits early for unhealthy cells.
                        // Publish that skip for the SRS callback (no dedicated SRS Order path).
                        if((srsNumPrb[cell_idx] > 0) && (!pdctx->enableOKTb()) &&
                           ((pdctx->getUlOrderKernelMode() == 0) || (pdctx->getUlOrderKernelMode() == 1)))
                        {
                            srs_launch_unhealthy_[static_cast<std::size_t>(cell_idx)] =
                                static_cast<uint8_t>(!order_kernel_config_params->cell_health[cell_count]);
                        }
                    }

                    if(pdctx->enableOKTb())
                    {
                        order_kernel_config_params->fh_buf_ok_tb_slot[cell_count]=pdctx->getFhBufOkTb(cell_idx)+ (fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB)*(MAX_PKTS_PER_SLOT_OK_TB*pdctx->getConfigOkTbMaxPacketSize());
                        order_kernel_config_params->fh_buf_ok_tb_next_slot[cell_count]=pdctx->getFhBufOkTb(cell_idx)+ ((fh_buf_slot_idx+1)%MAX_UL_SLOTS_OK_TB)*(MAX_PKTS_PER_SLOT_OK_TB*pdctx->getConfigOkTbMaxPacketSize());
                        pdctx->getOkTbConfig(cell_idx)->num_rx_packets[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB]=0;
                        pdctx->getOkTbConfig(cell_idx)->num_pusch_prbs[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB]=puschNumPrb[cell_idx];
                        pdctx->getOkTbConfig(cell_idx)->num_prach_prbs[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB]=prachNumPrb[cell_idx];
                        pdctx->getOkTbConfig(cell_idx)->frameId[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB]=oran_ind.oframe_id_;
                        pdctx->getOkTbConfig(cell_idx)->subframeId[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB]=oran_ind.osfid_;
                        pdctx->getOkTbConfig(cell_idx)->slotId[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB]=oran_ind.oslotid_;
                        pdctx->getOkTbConfig(cell_idx)->pusch_eAxC_num=eAxC_num[cell_idx];
                        pdctx->getOkTbConfig(cell_idx)->prach_eAxC_num=eAxC_prach_num[cell_idx];
                        for(int tmp = 0; tmp < eAxC_num[cell_idx]; tmp++)
                        {
                            pdctx->getOkTbConfig(cell_idx)->pusch_eAxC_map[tmp]=((uint16_t*)(eAxC_map_gdr[cell_idx]->addrh()))[tmp];
                        }
                        for(int tmp = 0; tmp < eAxC_prach_num[cell_idx]; tmp++)
                        {
                            pdctx->getOkTbConfig(cell_idx)->prach_eAxC_map[tmp]=((uint16_t*)(eAxC_prach_map_gdr[cell_idx]->addrh()))[tmp];
                        }                                                    
                        pdctx->getOkTbConfig(cell_idx)->cell_id=cell_ptr->getPhyId();
                        order_kernel_config_params->rx_packets_count[cell_count]=(uint32_t*)&pdctx->getOkTbConfig(cell_idx)->num_rx_packets[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB];
                        //TODO order_kernel_config_params->rx_bytes_count[cell_count]=(uint32_t*)rx_bytes_count[cell_idx]->addrd();
                    }
                    else
                    {
                        order_kernel_config_params->rx_packets_count[cell_count]=(uint32_t*)rx_packets_count[cell_idx]->addrd();
                        order_kernel_config_params->rx_bytes_count[cell_count]=(uint32_t*)rx_bytes_count[cell_idx]->addrd();
                        order_kernel_config_params->rx_packets_dropped_count[cell_count]=&puschCountersD()[cell_idx].dropped;
                    }          

                    order_kernel_config_params->slot_start[cell_count]=slot_start[cell_idx].count();
                    order_kernel_config_params->ta4_min_ns[cell_count]=ta4_min_ns[cell_idx];
                    order_kernel_config_params->ta4_max_ns[cell_count]=ta4_max_ns[cell_idx];
                    order_kernel_config_params->slot_duration[cell_count]=cell_ptr->getTtiNsFromMu(cell_ptr->getMu());

                    order_kernel_config_params->pusch_eAxC_map[cell_count]=(uint16_t*)eAxC_map_gdr[cell_idx]->addrd();

                    order_kernel_config_params->pusch_eAxC_num[cell_count]=eAxC_num[cell_idx];
                    order_kernel_config_params->pusch_buffer[cell_count]=buf_st_1[cell_idx];
                    order_kernel_config_params->pcap_buffer[cell_count]=buf_pcap_capture[cell_idx];
                    order_kernel_config_params->pcap_buffer_ts[cell_count]=buf_pcap_capture_ts[cell_idx];
                    order_kernel_config_params->pcap_buffer_index[cell_count]=cell_ptr->getULPcapCaptureBufferIndex();
                    order_kernel_config_params->pusch_prb_x_slot[cell_count]=pusch_prbs_x_slot[cell_count];
                    order_kernel_config_params->pusch_prb_x_symbol[cell_count]=pusch_prbs_x_slot[cell_count];
                    order_kernel_config_params->pusch_prb_x_symbol_x_antenna[cell_count]=pusch_prbs_x_slot[cell_count];
                    order_kernel_config_params->pusch_prb_stride[cell_count]=cell_ptr->getPuschPrbStride();

                    order_kernel_config_params->pusch_ordered_prbs[cell_count]=&puschCountersD()[cell_idx].ordered_prbs_pusch;

                    order_kernel_config_params->prach_eAxC_map[cell_count]=(uint16_t*)eAxC_prach_map_gdr[cell_idx]->addrd();

                    order_kernel_config_params->prach_eAxC_num[cell_count]=eAxC_prach_num[cell_idx];
                    order_kernel_config_params->prach_buffer_0[cell_count]=buf_st_3_o0[cell_idx];
                    order_kernel_config_params->prach_buffer_1[cell_count]=buf_st_3_o1[cell_idx];
                    order_kernel_config_params->prach_buffer_2[cell_count]=buf_st_3_o2[cell_idx];
                    order_kernel_config_params->prach_buffer_3[cell_count]=buf_st_3_o3[cell_idx];
                    order_kernel_config_params->prach_prb_x_slot[cell_count]=prach_prbs_x_slot[cell_count];
                    order_kernel_config_params->prach_prb_x_symbol[cell_count]=prach_prbs_x_slot[cell_count];
                    order_kernel_config_params->prach_prb_x_symbol_x_antenna[cell_count]=prachNumPrb[cell_count];
                    order_kernel_config_params->prach_prb_stride[cell_count]=cell_ptr->getPrachPrbStride();

                    order_kernel_config_params->prach_ordered_prbs[cell_count]=&puschCountersD()[cell_idx].ordered_prbs_prach;
                    order_kernel_config_params->order_kernel_last_timeout_error_time[cell_count]=(uint64_t*)cell_ptr->getOrderkernelLastTimeoutErrorTimeItem();

                    for(sym_idx=0;sym_idx<ORAN_PUSCH_SYMBOLS_X_SLOT;sym_idx++){
                        ACCESS_ONCE(*((uint32_t*)pusch_prb_symbol_map_gdr->addrh()+(cell_count*ORAN_PUSCH_SYMBOLS_X_SLOT)+sym_idx))=(uint32_t)pusch_prb_symbol_map[(cell_idx*ORAN_PUSCH_SYMBOLS_X_SLOT)+sym_idx];
                        if(pdctx->enableOKTb())
                            pdctx->getOkTbConfig(cell_idx)->pusch_prb_symbol_map[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB][sym_idx]=(uint32_t)pusch_prb_symbol_map[(cell_idx*ORAN_PUSCH_SYMBOLS_X_SLOT)+sym_idx];                            
                    }
                    // Arm the word the kernel polls: exit_cond_d[cell_count] above points at [cell_idx].
                    DOCA_GPUNETIO_VOLATILE(exitCondH(ExitCondKind::Pusch)[cell_idx]) = ORDER_KERNEL_RUNNING;

                    num_order_cells_nonSrsUl++;
                    cell_count++;
        
                    /* 
                    NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-0] DOCA GPU RxQ Info({}),DOCA Sem gpu({}), DOCA Sem Num({}),Last Sem Item({}),Last Ordered Item({})",(void*)order_kernel_config_params->rxq_info_gpu[cell_count],order_kernel_config_params->sem_gpu[cell_count],order_kernel_config_params->sem_order_num[cell_count],(void*)order_kernel_config_params->last_sem_idx_rx_h[cell_count],(void*)order_kernel_config_params->last_sem_idx_order_h[cell_count]);
                    NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-1] Cell ID({}),SFN({}),Sub-frame({}),Slot({}),BFP({}),Beta({})",order_kernel_config_params->cell_id[cell_count],oran_ind.oframe_id_,oran_ind.osfid_,oran_ind.oslotid_,order_kernel_config_params->comp_meth[cell_count],order_kernel_config_params->beta[cell_count]);
                    NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-2] Ordered Barrier flag addr({}),Done shared addr({}),SlotStart({}),ta4_min_ns({}),ta4_max_ns({}),slot_duration({})",(void*)order_kernel_config_params->barrier_flag,(void*)order_kernel_config_params->done_shared[cell_count],order_kernel_config_params->slot_start[cell_count],order_kernel_config_params->ta4_min_ns[cell_count],order_kernel_config_params->ta4_max_ns[cell_count],order_kernel_config_params->slot_duration[cell_count]);
                    NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-3] pusch_eAxC_map({}),eAxC_pusch_num({}),pusch_buffer({}),puschNumPrb({}),pusch_prb_stride({}),pusch_ordered_prb_addr({})",(void*)order_kernel_config_params->pusch_eAxC_map[cell_count],order_kernel_config_params->pusch_eAxC_num[cell_count],(void*)order_kernel_config_params->pusch_buffer[cell_count],order_kernel_config_params->pusch_prb_x_slot[cell_count],order_kernel_config_params->pusch_prb_stride[cell_count],((void*)order_kernel_config_params->pusch_ordered_prbs[cell_count]));
                    NVLOGI_FMT(TAG,"[Order Kernel config Params Before launch-4] prach_eAxC_map({}),eAxC_prach_num({}),prach_buffer({}),prachSectionId_o0({}),prachNumPrb({}),prach_prb_stride({}),prach_ordered_prb_addr({})",(void*)order_kernel_config_params->prach_eAxC_map[cell_count],order_kernel_config_params->prach_eAxC_num[cell_count],(void*)order_kernel_config_params->prach_buffer_0[cell_count],prachSectionId_o0,order_kernel_config_params->prach_prb_x_slot[cell_count],order_kernel_config_params->prach_prb_stride[cell_count],((void*)order_kernel_config_params->prach_ordered_prbs[cell_count]));
                    */
                }
            }

            for(sym_idx=0;sym_idx<ORAN_PUSCH_SYMBOLS_X_SLOT;sym_idx++){
                    ACCESS_ONCE(*((uint32_t*)num_order_cells_sym_mask_arr->addrh()+sym_idx))=(uint32_t)num_order_cells_sym_mask[sym_idx];
                    if(pdctx->enableOKTb())
                        pdctx->getOkTbConfig(0)->num_order_cells_sym_mask[fh_buf_slot_idx%MAX_UL_SLOTS_OK_TB][sym_idx]=(uint32_t)num_order_cells_sym_mask[sym_idx];
            }            
            order_kernel_config_params->pusch_prb_symbol_map_d=(uint32_t*)pusch_prb_symbol_map_gdr->addrd();
            order_kernel_config_params->sym_ord_done_sig_arr=sym_ord_arr_addr;
            order_kernel_config_params->sym_ord_done_mask_arr=(uint32_t*)sym_ord_done_mask_arr->addrd();
            order_kernel_config_params->num_order_cells_sym_mask_arr=(uint32_t*)num_order_cells_sym_mask_arr->addrd();
            if(pdctx->enableOKTb())
            {
                pdctx->setConfigOkTbNumSlots((fh_buf_slot_idx+1));
            }

            // SINGLE_SECT combined Order also carries SRS skip state for AGGR3.
            if(pdctx->get_ru_type_for_srs_proc() == SINGLE_SECT_MODE)
            {
                srs_skip_snapshot_ready_.store(true, std::memory_order_release);
            }

            ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
            ///////// Start Order Kernel
            ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#if !USE_ORDER_KERNEL_GRAPH
            CUDA_DRIVER_CHECK(cuEventRecord(start_idle, first_strm));
            CUDA_DRIVER_CHECK(cuEventRecord(start_order, first_strm));
#else
#if CUDA_VERSION < 13040
            if(pdctx->getUseGreenContexts() != 0)
            {
                CUDA_DRIVER_CHECK(cuEventRecord(start_idle, first_strm));
                CUDA_DRIVER_CHECK(cuEventRecord(start_order, first_strm));
            }
#endif
#endif

            if(pdctx->enableOKTb())
            {
                    if(launch_receive_kernel_for_test_bench(
                                            pdctx->getOrderKernelFunctions().receive_kernel_for_test_bench,
                                            first_strm,
                                            order_kernel_config_params->rxq_info_gpu,
                                            order_kernel_config_params->sem_gpu,
                                            order_kernel_config_params->sem_order_num,

                                            order_kernel_config_params->cell_id,
                                            order_kernel_config_params->order_kernel_exit_cond_d, // Notify CPU order kernel completion
                                            order_kernel_config_params->last_sem_idx_rx_h,
                                            order_kernel_config_params->bit_width,

                                            pdctx->getUlOrderTimeoutGPU(),
                                            pdctx->getUlOrderTimeoutFirstPktGPU(),
                                            pdctx->getUlOrderMaxRxPkts(),
                                            pdctx->getConfigOkTbMaxPacketSize(),

                                            oran_ind.oframe_id_,
                                            oran_ind.osfid_,
                                            oran_ind.oslotid_,

                                            order_kernel_config_params->rx_packets_count,
                                            order_kernel_config_params->next_slot_rx_packets_count,
                                            order_kernel_config_params->next_slot_num_prb_ch1,
                                            order_kernel_config_params->next_slot_num_prb_ch2,

                                            /*FH buffer*/
                                            order_kernel_config_params->fh_buf_ok_tb_slot,
                                            order_kernel_config_params->fh_buf_ok_tb_next_slot,

                                            /* PUSCH/PRACH info */
                                            order_kernel_config_params->pusch_prb_x_slot,
                                            order_kernel_config_params->prach_prb_x_slot,
                                            prachSectionId_o0, prachSectionId_o1, prachSectionId_o2, prachSectionId_o3,
                                            nullptr,
                                            num_order_cells_nonSrsUl,
                                            USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_exec_ul_ : nullptr,
                                            USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_node_ul_ : nullptr
                                        ))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, " Run ORDER {} error", getId());
                        return EINVAL;
                    }    
            }
            else
            {
                    int srs_mode = srsForRuTypeAllSym ? 3 : 0;
                    const auto& okf = pdctx->getOrderKernelFunctions();
                    if(launch_order_kernel_doca_single_subSlot(okf.order_kernel_doca_single_subSlot,
                                            okf.pingpong_trace_srs,
                                            okf.pingpong_trace_srs_pusch,
                                            okf.pingpong_trace_no_srs,
                                            okf.pingpong_no_trace_srs,
                                            okf.pingpong_no_trace_srs_pusch,
                                            okf.pingpong_no_trace_no_srs,
                                            first_strm,
                                            order_kernel_config_params->rxq_info_gpu,
                                            order_kernel_config_params->sem_gpu,
                                            order_kernel_config_params->sem_gpu_aerial_fh,
                                            order_kernel_config_params->sem_order_num,

                                            order_kernel_config_params->cell_id,
                                            order_kernel_config_params->ru_type,
                                            order_kernel_config_params->cell_health,

                                            order_kernel_config_params->start_cuphy_d, // Unblock cuPHY
                                            order_kernel_config_params->order_kernel_exit_cond_d, // Notify CPU order kernel completion

                                            order_kernel_config_params->last_sem_idx_rx_h,
                                            order_kernel_config_params->last_sem_idx_order_h,

                                            pdctx->getUlOrderKernelMode(),
                                            pdctx->getUlOrderTimeoutGPU(),
                                            pdctx->getUlOrderTimeoutFirstPktGPU(),
                                            pdctx->getUlOrderTimeoutLogInterval(),
                                            pdctx->getUlOrderTimeoutGPULogEnable(),
                                            pdctx->getUlOrderMaxRxPkts(),
                                            pdctx->getUlOrderRxPktsTimeout(),
                                            pdctx->gpuCommEnabledViaCpu(),

                                            oran_ind.oframe_id_,
                                            oran_ind.osfid_,
                                            oran_ind.oslotid_,
                                            order_kernel_config_params->comp_meth,
                                            order_kernel_config_params->bit_width,
                                            DEFAULT_PRB_STRIDE,
                                            order_kernel_config_params->beta,
                                            order_kernel_config_params->barrier_flag, //((int*)order_barrier_flag->addr()),
                                            order_kernel_config_params->done_shared,

                                            /* RX time stats */
                                            order_kernel_config_params->early_rx_packets,
                                            order_kernel_config_params->on_time_rx_packets,
                                            order_kernel_config_params->late_rx_packets,
                                            order_kernel_config_params->next_slot_early_rx_packets,
                                            order_kernel_config_params->next_slot_on_time_rx_packets,
                                            order_kernel_config_params->next_slot_late_rx_packets,                                         
                                            order_kernel_config_params->slot_start,
                                            order_kernel_config_params->ta4_min_ns,
                                            order_kernel_config_params->ta4_max_ns,
                                            order_kernel_config_params->slot_duration,
                                            order_kernel_config_params->order_kernel_last_timeout_error_time,
                                            (uint8_t)pdctx->getUlRxPktTracingLevel(),
                                            order_kernel_config_params->rx_packets_ts,
                                            order_kernel_config_params->rx_packets_count,     
                                            order_kernel_config_params->rx_bytes_count,     
                                            order_kernel_config_params->rx_packets_ts_earliest,
                                            order_kernel_config_params->rx_packets_ts_latest,
                                            order_kernel_config_params->next_slot_rx_packets_ts,
                                            order_kernel_config_params->next_slot_rx_packets_count,
                                            order_kernel_config_params->next_slot_rx_bytes_count,
                                            order_kernel_config_params->rx_packets_dropped_count,
                                            order_kernel_config_params->next_slot_num_prb_ch1,
                                            order_kernel_config_params->next_slot_num_prb_ch2,
                                            
                                            /*Sub-slot Processing*/
                                            order_kernel_config_params->sym_ord_done_sig_arr,
                                            order_kernel_config_params->sym_ord_done_mask_arr,
                                            order_kernel_config_params->pusch_prb_symbol_map_d,
                                            order_kernel_config_params->num_order_cells_sym_mask_arr,
                                            pusch_prb_non_zero,

                                            /* PUSCH info */
                                            order_kernel_config_params->pusch_eAxC_map,
                                            order_kernel_config_params->pusch_eAxC_num,
                                            order_kernel_config_params->pusch_buffer,
                                            order_kernel_config_params->pusch_prb_x_slot,
                                            order_kernel_config_params->pusch_prb_x_symbol,
                                            order_kernel_config_params->pusch_prb_x_symbol_x_antenna, order_kernel_config_params->pusch_prb_stride,
                                            order_kernel_config_params->pusch_ordered_prbs,

                                            /* PRACH info */
                                            order_kernel_config_params->prach_eAxC_map,
                                            order_kernel_config_params->prach_eAxC_num,
                                            order_kernel_config_params->prach_buffer_0, order_kernel_config_params->prach_buffer_1, order_kernel_config_params->prach_buffer_2, order_kernel_config_params->prach_buffer_3,
                                            prachSectionId_o0, prachSectionId_o1, prachSectionId_o2, prachSectionId_o3,
                                            order_kernel_config_params->prach_prb_x_slot,
                                            order_kernel_config_params->prach_prb_x_symbol,
                                            order_kernel_config_params->prach_prb_x_symbol_x_antenna, order_kernel_config_params->prach_prb_stride,
                                            order_kernel_config_params->prach_ordered_prbs,

                                            /* SRS info (not used for non-SRS UL launch, but used for combined OK)*/
                                            order_kernel_config_params->srs_eAxC_map,
                                            order_kernel_config_params->srs_eAxC_num,
                                            order_kernel_config_params->srs_buffer,
                                            order_kernel_config_params->srs_prb_x_slot,
                                            order_kernel_config_params->srs_prb_stride,
                                            order_kernel_config_params->srs_ordered_prbs,
                                            order_kernel_config_params->srs_start_sym,

                                            num_order_cells_nonSrsUl,
                                            /* PCAP capture info */
                                            order_kernel_config_params->pcap_buffer,
                                            order_kernel_config_params->pcap_buffer_ts,
                                            order_kernel_config_params->pcap_buffer_index,
                                            // Avoid any PCAP overhead unless at least one cell is armed.
                                            static_cast<uint8_t>(pdctx->get_ul_pcap_capture_enable() &&
                                                                pcap_kernel_mask != 0),
                                            pcap_kernel_mask,
                                            (uint16_t)pdctx->get_ul_pcap_capture_mtu(),
                                            srs_mode,
                                            USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_exec_ul_ : nullptr,
                                            USE_ORDER_KERNEL_GRAPH ? order_kernel_graph_node_ul_ : nullptr
                                        ))
                    {
                        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, " Run ORDER {} error", getId());
                        return EINVAL;
                    }
            }
        }
            
#if !USE_ORDER_KERNEL_GRAPH
        CUDA_DRIVER_CHECK(cuEventRecord(end_order, first_strm));
#else
#if CUDA_VERSION < 13040
        if(pdctx->getUseGreenContexts() != 0)
        {
            CUDA_DRIVER_CHECK(cuEventRecord(end_order, first_strm));
        }
#endif
#endif
        // Notify CPU RX thread (can be replaced by cuEvent?)
        // gkf.kernel_write was resolved under ulMpsCtx
        // first_strm must be created under ulMpsCtx to ensure  context match is safe.
        const auto& gkf = pdctx->getGenericKernelFunctions();
#if !USE_ORDER_KERNEL_GRAPH
        launch_kernel_write(gkf.kernel_write, first_strm, (uint32_t*)start_cuphy_cpu_h->addr(), 1);
#else
#if CUDA_VERSION < 13040
        if(pdctx->getUseGreenContexts() != 0)
        {
            launch_kernel_write(gkf.kernel_write, first_strm, (uint32_t*)start_cuphy_cpu_h->addr(), 1);
        }
#endif
#endif
        setOrderLaunchedStatus(true);
        if(pdctx->get_ru_type_for_srs_proc() == SINGLE_SECT_MODE)
        {
            setOrderLaunchedStatusSrs(true);
        }
    }

    return 0;
}

uint32_t* OrderEntity::getWaitSingleOrderGpuFlag(int cell_idx)
{
    return ((uint32_t*)(start_cuphy_gdr[cell_idx]->addrd()));
}


bool   OrderEntity::getOrderLaunchedStatus() 
{
    return order_launched;
}
void  OrderEntity::setOrderLaunchedStatus(bool val)
{
    // Record the time the launch flag transitions to true (0 when reset) so a
    // waitOrderLaunched timeout can report whether the producer launched late,
    // never, or before the consumer began waiting. Best-effort diagnostic only:
    // the relaxed store does not synchronize with the order_launched flag, so
    // another thread may observe the flag update before this timestamp. Relaxed
    // is intentional to keep the hot path cheap; the timeout reader (also
    // relaxed) tolerates a stale/0 value.
    order_launched_tsc_ns.store(val ? static_cast<uint64_t>(Time::nowNs().count()) : 0,
                                std::memory_order_relaxed);
    order_launched=val;
}

bool   OrderEntity::getOrderLaunchedStatusSrs() 
{
    return order_launched_srs.load(std::memory_order_acquire);
}
void  OrderEntity::setOrderLaunchedStatusSrs(bool val)
{
    // Timestamp is best-effort only (relaxed). The launch flag is a release store
    // published after the Order completion event is queued (for waitToStartGPUEvent).
    // SRS skip-state visibility uses srs_skip_snapshot_ready_ instead.
    order_launched_srs_tsc_ns.store(val ? static_cast<uint64_t>(Time::nowNs().count()) : 0,
                                    std::memory_order_relaxed);
    order_launched_srs.store(val, std::memory_order_release);
}

bool OrderEntity::getOrderLaunchedStatusUlpia()
{
    return order_launched_ulpia;
}

void OrderEntity::setOrderLaunchedStatusUlpia(bool val)
{
    order_launched_ulpia_tsc_ns.store(val ? static_cast<uint64_t>(Time::nowNs().count()) : 0,
                                     std::memory_order_relaxed);
    order_launched_ulpia = val;
}

int OrderEntity::waitOrderLaunchedUlpia(int wait_ns)
{
    t_ns start_t = Time::nowNs();
    t_ns threshold_t = t_ns(wait_ns);

    while(!order_launched_ulpia)
    {
        if(Time::nowNs() - start_t > threshold_t)
        {
            uint64_t launch_ns     = order_launched_ulpia_tsc_ns.load(std::memory_order_relaxed);
            const auto wait_start_ns = static_cast<uint64_t>(start_t.count());
            const auto now_ns        = static_cast<uint64_t>(Time::nowNs().count());
            // Warning, not error: the ULPI-A order kernel is an additional task
            // (TaskUL1AggrOrderkernel3) that can be dropped independently of its consumer, so
            // a cell stopping mid-slot leaves in-flight maps waiting on a launch that will
            // never come. The caller handles that by ending the slot cleanly. Measured: this
            // fires only within ~3 ms of a cell stop, never in steady state.
            NVLOGW_FMT(TAG,
                "Order kernel Object {} waiting for more than {} ns for ULPI-A Order kernel launch "
                "(ulpia_order_launch_ts_ns={} (0=never launched this slot), wait_start_ts_ns={}, now_ts_ns={}, waited_ns={})",
                getId(), wait_ns, launch_ns, wait_start_ns, now_ns, now_ns - wait_start_ns);
            return -1;
        }
    }
    return 0;
}

uint32_t OrderEntity::getOrderUlpiaExitCondition(int cell_idx)
{
    return DOCA_GPUNETIO_VOLATILE(exitCondH(ExitCondKind::Ulpia)[cell_idx]);
}


void OrderEntity::getOrderUlpiaSlotAlign(int cell_idx, uint32_t& next_slot, uint32_t& dropped)
{
    next_slot = DOCA_GPUNETIO_VOLATILE(static_cast<uint32_t*>(next_slot_rx_packets_count_ulpia[cell_idx]->addrh())[0]);
    dropped   = DOCA_GPUNETIO_VOLATILE(static_cast<uint32_t*>(rx_packets_dropped_count_ulpia[cell_idx]->addrh())[0]);
}

ulpia_cplane_rx_counts OrderEntity::getOrderUlpiaCplaneRx(int cell_idx)
{
    const auto* counts = static_cast<const ulpia_cplane_rx_counts*>(cplane_rx_counts_ulpia[cell_idx]->addrh());
    return ulpia_cplane_rx_counts{.st9      = DOCA_GPUNETIO_VOLATILE(counts->st9),
                                  .st10     = DOCA_GPUNETIO_VOLATILE(counts->st10),
                                  .st9_prbs = DOCA_GPUNETIO_VOLATILE(counts->st9_prbs),
                                  .st10_ues = DOCA_GPUNETIO_VOLATILE(counts->st10_ues)};
}

const ulpia_st10_ue_meas* OrderEntity::getOrderUlpiaSt10Meas(int cell_idx)
{
    if(!st10_decoded_ulpia[cell_idx])
    {
        return nullptr;
    }
    return aerial::casts::assume_cast<ulpia_st10_ue_meas>(static_cast<const void*>(st10_meas_ulpia[cell_idx]->addrh()));
}

float* OrderEntity::getUlpiaNoiseVarGrpD() const
{
    return noise_var_grp_written_ulpia ? static_cast<float*>(noise_var_grp_ulpia->addrd()) : nullptr;
}

const float* OrderEntity::getUlpiaNoiseVarGrpH() const
{
    return noise_var_grp_written_ulpia
               ? aerial::casts::assume_cast<float>(static_cast<const void*>(noise_var_grp_ulpia->addrh()))
               : nullptr;
}

void OrderEntity::getOrderUlpiaRxStats(int cell_idx, uint32_t& early, uint32_t& on_time,
                                       uint32_t& late, uint32_t& total)
{
    early   = DOCA_GPUNETIO_VOLATILE(static_cast<uint32_t*>(early_rx_packets_ulpia[cell_idx]->addrh())[0]);
    on_time = DOCA_GPUNETIO_VOLATILE(static_cast<uint32_t*>(on_time_rx_packets_ulpia[cell_idx]->addrh())[0]);
    late    = DOCA_GPUNETIO_VOLATILE(static_cast<uint32_t*>(late_rx_packets_ulpia[cell_idx]->addrh())[0]);
    total   = DOCA_GPUNETIO_VOLATILE(static_cast<uint32_t*>(rx_packets_count_ulpia[cell_idx]->addrh())[0]);
}

void OrderEntity::getOrderUlpiaRxTsSpan(int cell_idx, uint64_t& earliest, uint64_t& latest)
{
    earliest = DOCA_GPUNETIO_VOLATILE(static_cast<uint64_t*>(rx_packets_ts_earliest_ulpia[cell_idx]->addrh())[0]);
    latest   = DOCA_GPUNETIO_VOLATILE(static_cast<uint64_t*>(rx_packets_ts_latest_ulpia[cell_idx]->addrh())[0]);
}

int OrderEntity::runOrderUlpia(
    slot_command_api::oran_slot_ind oran_ind,
    const uint32_t* ulpiaNumPrb,
    uint8_t** buf_ulpia,
    std::array<t_ns, UL_MAX_CELLS_PER_SLOT>& slot_start,
    std::array<uint64_t, UL_MAX_CELLS_PER_SLOT>& ta4_min_ns_ulpia,
    std::array<uint64_t, UL_MAX_CELLS_PER_SLOT>& ta4_max_ns_ulpia,
    const std::array<ulpia_cplane_slot_inputs, UL_MAX_CELLS_PER_SLOT>& cplane_inputs,
    [[maybe_unused]] uint8_t num_order_cells,
    uint32_t ulpiaCellMask)
{
    if(ulpiaCellMask == 0)
    {
        return 0;
    }
    if(!ulpia_buffers_enabled_)
    {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ULPI-A work requested without initialized ULPI-A buffers");
        return EINVAL;
    }
    ulpia_buffers_written = true;

    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    const auto& okf = pdctx->getOrderKernelFunctions();
    const auto& gkf = pdctx->getGenericKernelFunctions();

    memset(order_kernel_config_params_ulpia, 0, sizeof(orderKernelConfigParamsUlpia_t));
    st10_decoded_ulpia.fill(false);
    noise_var_grp_written_ulpia = false;

    ACCESS_ONCE(*static_cast<int*>(order_barrier_flag->addrh())) = 0;
    order_kernel_config_params_ulpia->barrier_flag = static_cast<int*>(order_barrier_flag->addrd());

    // Launch every ULPI-A order kernel on ONE stream, exactly as the non-SRS ping-pong
    // kernel does (stream_order_pd).
    //
    // The kernel hands its semaphore cursors to its successor through host memory: it reads
    // last_sem_idx_{rx,order}_h at launch and writes them back at exit, and it leaves the next
    // slot's batches unreleased (the next_slot_* baton) so the successor finds them intact.
    // That handoff has no synchronisation of its own -- it is correct only if kernel N has
    // finished and written its cursor back before kernel N+1 reads it. Ping-pong gets that
    // for free from CUDA stream order on its single stream.
    //
    // ULPI-A previously round-robined across a pool of streams so that a kernel which found no
    // data would not hold up the next launch. That silently removed the only ordering the
    // handoff relies on. At two UL workers a 2.2 ms blocking CPU wait happened to restore it; at
    // three, kernel N+1 started while N was still running, read a stale cursor, and the two
    // drained each other's batches (measured: two ULPI-A slots in flight at once, and affected
    // kernels timing out short of their PRB gate with every received packet on time).
    //
    // The concern the round-robin addressed -- one empty slot holding the stream -- is instead
    // bounded by the ULPI-A order timeouts, which are set to the Ta4_up window plus a small
    // delta: a packet arriving after the window closes is late and unusable anyway, so a long
    // timeout buys nothing and a short one keeps the next kernel from waiting.
    cudaStream_t first_strm = pdctx->getUlOrderStreamUlpiaPd(0); // single stream

    int cell_count = 0;
    // slot_cell_list maps compacted kernel index → original cell_idx for OK-TB.
    // Kept local because unhealthy cells are skipped here but appear in the
    // reserve()-time cell_order_list, making the two lists differ in length.
    int slot_cell_list[UL_MAX_CELLS_PER_SLOT] = {};
    // Mask bits are OrderEntity ordinals, the index reserve() used for cell_id[] and the
    // per-cell GDR arrays. Walk the whole array: a bit can sit past the ULPI cell count
    // when earlier ordinals are non-ULPI cells.
    for(int cell_idx = 0; cell_idx < UL_MAX_CELLS_PER_SLOT; cell_idx++)
    {
        if(!(ulpiaCellMask & (1U << cell_idx)))
        {
            continue;
        }

        // Same index space as eAxC_ulpia_map_gdr[] and the other per-cell arrays, which reserve()
        // fills by cell_id[]; Cell::getIdx() differs once a slot holds a subset of the cells.
        auto* cell_ptr = pdctx->getCellById(cell_id[cell_idx]);
        if(cell_ptr == nullptr || !cell_ptr->isHealthyUlpia())
        {
            continue;
        }

        order_kernel_config_params_ulpia->rxq_info_gpu[cell_count]      = cell_ptr->docaGetRxqInfoUlpia()->eth_rxq_gpu;
        order_kernel_config_params_ulpia->sem_gpu[cell_count]           = cell_ptr->docaGetRxqInfoUlpia()->sem_gpu;
        order_kernel_config_params_ulpia->sem_gpu_aerial_fh[cell_count] = cell_ptr->docaGetRxqInfoUlpia()->sem_gpu_aerial_fh;
        order_kernel_config_params_ulpia->sem_order_num[cell_count]     = cell_ptr->docaGetSemNumUlpia();

        order_kernel_config_params_ulpia->cell_id[cell_count]     = cell_ptr->getPhyId();
        order_kernel_config_params_ulpia->ru_type[cell_count]     = static_cast<int>(cell_ptr->getRUType());
        order_kernel_config_params_ulpia->cell_health[cell_count] = cell_ptr->isHealthyUlpia();

        order_kernel_config_params_ulpia->comp_meth[cell_count] = static_cast<int>(cell_ptr->getULPIACompMeth());
        order_kernel_config_params_ulpia->bit_width[cell_count] = static_cast<int>(cell_ptr->getULPIABitWidth());
        order_kernel_config_params_ulpia->beta[cell_count]      = cell_ptr->getBetaUlPowerScaling();

        order_kernel_config_params_ulpia->start_cuphy_d[cell_count]           = static_cast<uint32_t*>(start_cuphy_ulpia_gdr[cell_idx]->addrd());
        order_kernel_config_params_ulpia->order_kernel_exit_cond_d[cell_count] = &exitCondD(ExitCondKind::Ulpia)[cell_idx];

        order_kernel_config_params_ulpia->last_sem_idx_rx_h[cell_count]    = cell_ptr->getLastRxUlpiaItem();
        order_kernel_config_params_ulpia->last_sem_idx_order_h[cell_count] = cell_ptr->getLastOrderedUlpiaItem();

        order_kernel_config_params_ulpia->slot_start[cell_count]           = slot_start[cell_idx].count();
        order_kernel_config_params_ulpia->ta4_min_ns_ulpia[cell_count]     = ta4_min_ns_ulpia[cell_idx];
        order_kernel_config_params_ulpia->ta4_max_ns_ulpia[cell_count]     = ta4_max_ns_ulpia[cell_idx];
        order_kernel_config_params_ulpia->slot_duration[cell_count]        = cell_ptr->getTtiNsFromMu(cell_ptr->getMu());
        order_kernel_config_params_ulpia->timeout_no_pkt_ns[cell_count]    = pdctx->getUlOrderTimeoutGPUUlpia();
        order_kernel_config_params_ulpia->timeout_first_pkt_ns[cell_count] = pdctx->getUlOrderTimeoutFirstPktGPUUlpia();

        order_kernel_config_params_ulpia->next_slot_num_prb_ch1[cell_count] = cell_ptr->getNextSlotNumPrbUlpia();
        order_kernel_config_params_ulpia->ulpia_eAxC_map[cell_count] = static_cast<uint16_t*>(eAxC_ulpia_map_gdr[cell_idx]->addrd());
        order_kernel_config_params_ulpia->ulpia_eAxC_num[cell_count] = eAxC_ulpia_num[cell_idx];
        order_kernel_config_params_ulpia->ulpia_buffer[cell_count]   = buf_ulpia[cell_idx];
        order_kernel_config_params_ulpia->ulpia_prb_x_slot[cell_count]  = static_cast<int>(ulpiaNumPrb[cell_idx]);
        order_kernel_config_params_ulpia->ulpia_prb_stride[cell_count]  = cell_ptr->getUlpiaPrbStride();
        // The caller already gives the whole-slot target: each UE group's PRBs x symbols x
        // layers (PhyPuschAggr::getPuschUlpiaExpectedUplanePrbs()), or countPuschPucchPrbs()
        // when the cell has no UE group. So it is used directly. Multiplying by the eAxC count
        // or by ORAN_PUSCH_SYMBOLS_X_SLOT here would double-count and make the gate unsatisfiable.
        order_kernel_config_params_ulpia->expected_uplane_prbs[cell_count] =
            ulpiaNumPrb[cell_idx];

        order_kernel_config_params_ulpia->early_rx_packets[cell_count]        = static_cast<uint32_t*>(early_rx_packets_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->on_time_rx_packets[cell_count]      = static_cast<uint32_t*>(on_time_rx_packets_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->late_rx_packets[cell_count]         = static_cast<uint32_t*>(late_rx_packets_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->rx_packets_count[cell_count]        = static_cast<uint32_t*>(rx_packets_count_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->rx_bytes_count[cell_count]          = static_cast<uint32_t*>(rx_bytes_count_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->rx_packets_dropped_count[cell_count] = static_cast<uint32_t*>(rx_packets_dropped_count_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->rx_packets_ts_earliest[cell_count]  = static_cast<uint64_t*>(rx_packets_ts_earliest_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->rx_packets_ts_latest[cell_count]    = static_cast<uint64_t*>(rx_packets_ts_latest_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->next_slot_early_rx_packets[cell_count]   = static_cast<uint32_t*>(next_slot_early_rx_packets_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->next_slot_on_time_rx_packets[cell_count] = static_cast<uint32_t*>(next_slot_on_time_rx_packets_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->next_slot_late_rx_packets[cell_count]    = static_cast<uint32_t*>(next_slot_late_rx_packets_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->next_slot_rx_packets_count[cell_count]   = static_cast<uint32_t*>(next_slot_rx_packets_count_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->next_slot_rx_bytes_count[cell_count]     = static_cast<uint32_t*>(next_slot_rx_bytes_count_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->cplane_rx_counts[cell_count]           = static_cast<ulpia_cplane_rx_counts*>(cplane_rx_counts_ulpia[cell_idx]->addrd());
        order_kernel_config_params_ulpia->next_slot_cplane_rx_counts[cell_count] = cell_ptr->getNextSlotCplaneRxUlpia();
        const ulpia_cplane_slot_inputs& in = cplane_inputs[cell_idx];
        order_kernel_config_params_ulpia->reeinv_ulpia[cell_count]         = in.reeinv;
        order_kernel_config_params_ulpia->reeinv_n_layers[cell_count]    = in.n_layers;
        order_kernel_config_params_ulpia->reeinv_n_dmrs_syms[cell_count] = in.n_dmrs_syms;
        order_kernel_config_params_ulpia->expected_st9_prbs[cell_count]  = (in.reeinv != nullptr) ? in.expected_prbs : 0U;
        order_kernel_config_params_ulpia->st9_sinr_scale[cell_count]     = in.sinr_scale;
        order_kernel_config_params_ulpia->st9_carrier_num_prb[cell_count] = in.carrier_num_prb;
        // The cell's UE groups for the post-EQ noise. Only a cell that decodes ST9 gets values.
        const uint32_t n_noise_ranges = (in.reeinv != nullptr) ? std::min(in.n_noise_ranges, ULPIA_NOISE_MAX_RANGES) : 0U;
        order_kernel_config_params_ulpia->noise_n_ranges[cell_count] = n_noise_ranges;
        std::copy_n(in.noise_ranges, n_noise_ranges, order_kernel_config_params_ulpia->noise_ranges[cell_count]);
        if(in.st10_decode)
        {
            // Only a healthy cell's kernel clears and writes the records; the health value is the
            // one the kernel gets.
            st10_decoded_ulpia[cell_idx] = order_kernel_config_params_ulpia->cell_health[cell_count];
            order_kernel_config_params_ulpia->st10_meas[cell_count]         = static_cast<ulpia_st10_ue_meas*>(st10_meas_ulpia[cell_idx]->addrd());
            order_kernel_config_params_ulpia->expected_st10_ues[cell_count] = in.expected_st10_ues;
            order_kernel_config_params_ulpia->ueid_layer_bits[cell_count]   = in.ueid_layer_bits;
        }
        order_kernel_config_params_ulpia->order_kernel_last_timeout_error_time[cell_count] =
            cell_ptr->getOrderkernelUlpiaLastTimeoutErrorTimeItem();

        DOCA_GPUNETIO_VOLATILE(exitCondH(ExitCondKind::Ulpia)[cell_idx]) = ORDER_KERNEL_RUNNING;

        slot_cell_list[cell_count] = cell_idx;
        cell_count++;
    }

    if(cell_count == 0) {
        return 0;
    }

    // Single-value fields shared across all cells
    order_kernel_config_params_ulpia->max_rx_pkts             = pdctx->getUlOrderMaxRxPkts();
    order_kernel_config_params_ulpia->timeout_log_interval_ns = pdctx->getUlOrderTimeoutLogInterval();
    order_kernel_config_params_ulpia->timeout_log_enable      = pdctx->getUlOrderTimeoutGPULogEnable();
    order_kernel_config_params_ulpia->frameId                 = oran_ind.oframe_id_;
    order_kernel_config_params_ulpia->subframeId              = oran_ind.osfid_;
    order_kernel_config_params_ulpia->slotId                  = oran_ind.oslotid_;
    order_kernel_config_params_ulpia->rx_pkt_buf_bytes        =
        pdctx->enableOKTb() ? pdctx->getConfigOkTbMaxPacketSize() : ULPIA_RX_PKT_BUF_BYTES;

    if(pdctx->enableOKTb())
    {
        uint32_t fh_buf_slot_idx = pdctx->getConfigOkTbNumSlots();
        order_kernel_config_params_ulpia->max_pkt_size = pdctx->getConfigOkTbMaxPacketSize();
        for(int i = 0; i < cell_count; i++)
        {
            int cell_idx = slot_cell_list[i];  // slot-local compacted list, not reserve()-time list
            const uint32_t slot_mod = fh_buf_slot_idx % MAX_UL_SLOTS_OK_TB;
            const uint32_t pkt_stride = MAX_PKTS_PER_SLOT_OK_TB * pdctx->getConfigOkTbMaxPacketSize();

            order_kernel_config_params_ulpia->fh_buf_ok_tb_slot[i] =
                pdctx->getFhBufOkTbUlpia(cell_idx) + slot_mod * pkt_stride;
            order_kernel_config_params_ulpia->fh_buf_ok_tb_next_slot[i] =
                pdctx->getFhBufOkTbUlpia(cell_idx) + ((fh_buf_slot_idx + 1) % MAX_UL_SLOTS_OK_TB) * pkt_stride;

            // Reset packet count for capture; replay reads from previous slot's count
            pdctx->getOkTbConfigUlpia(cell_idx)->num_rx_packets[slot_mod] = 0;
            pdctx->getOkTbConfigUlpia(cell_idx)->num_ulpia_prbs[slot_mod] = ulpiaNumPrb[cell_idx];
            pdctx->getOkTbConfigUlpia(cell_idx)->frameId[slot_mod]    = oran_ind.oframe_id_;
            pdctx->getOkTbConfigUlpia(cell_idx)->subframeId[slot_mod] = oran_ind.osfid_;
            pdctx->getOkTbConfigUlpia(cell_idx)->slotId[slot_mod]     = oran_ind.oslotid_;

            // rx_packets_count → CPU-visible (for capture count); rx_pkt_num_slot → previous slot's count (for replay)
            order_kernel_config_params_ulpia->rx_packets_count[i] =
                &pdctx->getOkTbConfigUlpia(cell_idx)->num_rx_packets[slot_mod];
            order_kernel_config_params_ulpia->rx_pkt_num_slot[i] =
                &pdctx->getOkTbConfigUlpia(cell_idx)->num_rx_packets[(fh_buf_slot_idx > 0 ? (fh_buf_slot_idx - 1) % MAX_UL_SLOTS_OK_TB : MAX_UL_SLOTS_OK_TB - 1)];
        }
    }

    // Both resets below run as one fill kernel on the kernel's stream, ahead of the order kernel.
    // A driver memset is not used here: libcuda can allocate host memory inside cuMemsetD32Async.
    static_assert(std::extent_v<decltype(orderKernelConfigParamsUlpia_t::reeinv_ulpia)> + 1 <= MAX_FILL_REGIONS,
                  "one fill region per ULPI-A cell, plus the noise");
    aerial::static_vector<FillRegion, MAX_FILL_REGIONS> fill_regions;

    // ST9 overwrites 1/Ree only where reports arrive, and the tensor comes from a reused pool. So
    // first restore the seed on the region that cuPHY reads this slot:
    // a layer or PRB without a report then keeps the seed, not an older slot's value.
    for(int i = 0; i < cell_count; i++)
    {
        float* const reeinv = order_kernel_config_params_ulpia->reeinv_ulpia[i];
        if(reeinv != nullptr)
        {
            fill_regions.push_back({
                .addr    = reeinv,
                .n_words = static_cast<std::size_t>(ULPIA_REEINV_SC_PER_PRB) * ULPIA_REEINV_NUM_PRB *
                           order_kernel_config_params_ulpia->reeinv_n_layers[i] *
                           order_kernel_config_params_ulpia->reeinv_n_dmrs_syms[i],
                .value   = ULPIA_REEINV_SEED_BITS});
        }
    }

    // Every UE group's noise starts at 0 (no value): only the groups of a cell that completes its slot
    // write one, so the groups of other cells must not keep an older slot's value.
    fill_regions.push_back({.addr    = noise_var_grp_ulpia->addrd(),
                            .n_words = slot_command_api::MAX_PUSCH_UE_GROUPS,
                            .value   = 0U});
    launch_kernel_fill_regions(gkf.kernel_fill_regions, first_strm, fill_regions);
    order_kernel_config_params_ulpia->noise_var_grp = static_cast<float*>(noise_var_grp_ulpia->addrd());
    // Set before any launch: the PUSCH task reads it after the launch flag, and AGGR3 after the
    // kernel completes, so it must be visible before either can happen.
    noise_var_grp_written_ulpia = true;

    CUDA_DRIVER_CHECK(cuEventRecord(start_order_ulpia, first_strm));

    if(pdctx->enableOKTb())
    {
        // Phase 1: capture ULPI packets from the ULPI RXQ into the TB buffer
        if(launch_receive_kernel_for_test_bench(
                pdctx->getOrderKernelFunctions().receive_kernel_for_test_bench,
                first_strm,
                order_kernel_config_params_ulpia->rxq_info_gpu,
                order_kernel_config_params_ulpia->sem_gpu,
                order_kernel_config_params_ulpia->sem_order_num,
                order_kernel_config_params_ulpia->cell_id,
                order_kernel_config_params_ulpia->order_kernel_exit_cond_d,
                order_kernel_config_params_ulpia->last_sem_idx_rx_h,
                order_kernel_config_params_ulpia->bit_width,
                pdctx->getUlOrderTimeoutGPUUlpia(),
                pdctx->getUlOrderTimeoutFirstPktGPUUlpia(),
                pdctx->getUlOrderMaxRxPkts(),
                pdctx->getConfigOkTbMaxPacketSize(),
                oran_ind.oframe_id_, oran_ind.osfid_, oran_ind.oslotid_,
                order_kernel_config_params_ulpia->rx_packets_count,
                order_kernel_config_params_ulpia->next_slot_rx_packets_count,
                order_kernel_config_params_ulpia->next_slot_num_prb_ch1,
                nullptr,                                          // no ch2 for ULPI
                order_kernel_config_params_ulpia->fh_buf_ok_tb_slot,
                order_kernel_config_params_ulpia->fh_buf_ok_tb_next_slot,
                order_kernel_config_params_ulpia->ulpia_prb_x_slot,
                nullptr,                                          // no PRACH
                0, 0, 0, 0,                                       // no PRACH section IDs
                nullptr,                                          // srs_prb_x_slot=nullptr → PUSCH mode
                cell_count))
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Run ULPI-A ORDER {} TB error", getId());
            return EINVAL;
        }

        // Phase 2: replay captured packets through the ULPI order kernel (TB variant reads from fh_buf_ok_tb_slot)
        CUfunction replay_func = okf.tb_ulpia;
        if(replay_func)
        {
            if(launch_order_kernel_doca_ulpia(replay_func, first_strm,
                                              order_kernel_config_params_ulpia, cell_count))
            {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Run ULPI-A ORDER {} TB replay error", getId());
                return EINVAL;
            }
        }
    }
    else
    {
        if(launch_order_kernel_doca_ulpia(
               okf.ulpia,
               first_strm,
               order_kernel_config_params_ulpia,
               cell_count))
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "Run ULPI-A ORDER {} launch error", getId());
            return EINVAL;
        }
    }

    CUDA_DRIVER_CHECK(cuEventRecord(end_order_ulpia, first_strm));
    launch_kernel_write(gkf.kernel_write, first_strm, aerial::casts::assume_cast<uint32_t>(start_cuphy_ulpia_cpu_h->addr()), 1);
    setOrderLaunchedStatusUlpia(true);
    return 0;
}

int OrderEntity::checkOrderCPU(bool isSrs)
{
    if(isSrs)
    {
        if(ACCESS_ONCE(*((uint32_t*)start_cuphy_srs_cpu_h->addr())) == 1)
            return 1;    
    }
    else
    {
        if(ACCESS_ONCE(*((uint32_t*)start_cuphy_cpu_h->addr())) == 1)
            return 1;    
    }
    return 0;
}


int OrderEntity::checkOrderUlpiaCPU()
{
    return (ACCESS_ONCE(*aerial::casts::assume_cast<uint32_t>(start_cuphy_ulpia_cpu_h->addr())) == 1) ? 1 : 0;
}

int OrderEntity::waitOrder(int wait_ns)
{
    t_ns          threshold_t, start_t = Time::nowNs();
    threshold_t = t_ns(wait_ns);

    while(ACCESS_ONCE(*((uint32_t*)start_cuphy_cpu_h->addr())) == 0)
    {
        if(Time::nowNs() - start_t > threshold_t)
        {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT, "ERROR: Order kernel Object {} waiting for more than {} ns",
                getId(), wait_ns);
            return -1;
        }
    }

    return 0;
}

int OrderEntity::waitOrderLaunched(int wait_ns)
{
    t_ns          threshold_t, start_t = Time::nowNs();
    threshold_t = t_ns(wait_ns);

    while(!order_launched)
    {
        if(Time::nowNs() - start_t > threshold_t)
        {
            uint64_t launch_ns     = order_launched_tsc_ns.load(std::memory_order_relaxed);
            uint64_t wait_start_ns = static_cast<uint64_t>(start_t.count());
            uint64_t now_ns        = static_cast<uint64_t>(Time::nowNs().count());
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                "ERROR: Order kernel Object {} waiting for more than {} ns for Order kernel launch "
                "(order_launch_ts_ns={} (0=never launched this slot), wait_start_ts_ns={}, now_ts_ns={}, waited_ns={})",
                getId(), wait_ns, launch_ns, wait_start_ns, now_ns, now_ns - wait_start_ns);
            return -1;
        }
    }

    return 0;
}

int OrderEntity::waitOrderLaunchedSrs(int wait_ns)
{
    t_ns          threshold_t, start_t = Time::nowNs();
    threshold_t = t_ns(wait_ns);

    while(!order_launched_srs.load(std::memory_order_acquire))
    {
        if(Time::nowNs() - start_t > threshold_t)
        {
            uint64_t launch_ns     = order_launched_srs_tsc_ns.load(std::memory_order_relaxed);
            uint64_t wait_start_ns = static_cast<uint64_t>(start_t.count());
            uint64_t now_ns        = static_cast<uint64_t>(Time::nowNs().count());
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                "ERROR: Order kernel Object {} waiting for more than {} ns for SRS Order kernel launch "
                "(srs_order_launch_ts_ns={} (0=never launched this slot), wait_start_ts_ns={}, now_ts_ns={}, waited_ns={})",
                getId(), wait_ns, launch_ns, wait_start_ns, now_ns, now_ns - wait_start_ns);
            return -1;
        }
    }
    return 0;
}


void OrderEntity::setOrderCPU()
{
    ACCESS_ONCE(*((uint32_t*)start_cuphy_cpu_h->addr())) = 1;
}

void OrderEntity::logPendingCudaRuntimeError()
{
    // Same check and line as GetCudaEventElapsedTime(). cudaGetLastError() clears the
    // runtime sticky error, so a later timing query does not log it a second time.
    const cudaError_t ret = cudaGetLastError();
    if(ret != cudaSuccess)
    {
        NVLOGE_FMT(TAG, AERIAL_CUDA_API_EVENT, "{}: Async CUDA error: return status {}", __func__, cudaGetErrorString(ret));
    }
}

float OrderEntity::getGPUIdleTime() {
    return 1000.0f * GetCudaEventElapsedTime(start_idle, start_order, __func__, getId());
}

float OrderEntity::getGPUOrderTime() {
    return 1000.0f * GetCudaEventElapsedTime(start_order, end_order, __func__, getId());
}

float OrderEntity::getGPUIdleTimeSrs() {
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    if(pdctx->get_ru_type_for_srs_proc() != SINGLE_SECT_MODE)
    {
        return 1000.0f * GetCudaEventElapsedTime(start_idle_srs, start_order_srs, __func__, getId());
    }
    return 0.0f;
}

float OrderEntity::getGPUOrderTimeSrs() {
    PhyDriverCtx* pdctx = StaticConversion<PhyDriverCtx>(pdh).get();
    if(pdctx->get_ru_type_for_srs_proc() != SINGLE_SECT_MODE)
    {
        return 1000.0f * GetCudaEventElapsedTime(start_order_srs, end_order_srs, __func__, getId());
    }
    return 0.0f;
}

float OrderEntity::getGPUOrderTimeUlpia() {
    return 1000.0F * GetCudaEventElapsedTime(start_order_ulpia, end_order_ulpia, __func__, getId());
}

uint32_t  OrderEntity::getRxPacketCount(int cell_idx,int sym_idx){
    return *((uint32_t*)rx_packets_count[cell_idx]->addrh()+sym_idx);
}
uint32_t  OrderEntity::getRxByteCount(int cell_idx,int sym_idx){
    return *((uint32_t*)rx_bytes_count[cell_idx]->addrh()+sym_idx);
}
uint64_t  OrderEntity::getRxPacketTs(int cell_idx,int sym_idx,int pkt_idx){
    return *((uint64_t*)rx_packets_ts[cell_idx]->addrh()+ORDER_KERNEL_MAX_PKTS_PER_OFDM_SYM*sym_idx+pkt_idx);
}
uint64_t  OrderEntity::getRxPacketTsEarliest(int cell_idx,int sym_idx){
    return *((uint64_t*)rx_packets_ts_earliest[cell_idx]->addrh()+sym_idx);
}
uint64_t  OrderEntity::getRxPacketTsLatest(int cell_idx,int sym_idx){
    return *((uint64_t*)rx_packets_ts_latest[cell_idx]->addrh()+sym_idx);
}

uint32_t OrderEntity::getOrderExitCondition(int cell_idx){
    return ACCESS_ONCE(exitCondH(ExitCondKind::Pusch)[cell_idx]);
}

uint32_t OrderEntity::getOrderSrsExitCondition(int cell_idx){
    return ACCESS_ONCE(exitCondH(ExitCondKind::Srs)[cell_idx]);
}

bool OrderEntity::srsLaunchedUnhealthy(const int order_ordinal) const
{
    if(order_ordinal < 0 || order_ordinal >= static_cast<int>(UL_MAX_CELLS_PER_SLOT))
    {
        return false;
    }
    // Snapshot is release-published before Order launch; AGGR3 reads it after Order
    // completion. A single acquire is enough — do not wait/yield on this hot path.
    if(!srs_skip_snapshot_ready_.load(std::memory_order_acquire))
    {
        return false;
    }
    return srs_launch_unhealthy_[static_cast<std::size_t>(order_ordinal)] != 0;
}

OrderEntity::ExitConds OrderEntity::readExitConditions(const ExitCondKind kind, const int first_cell_ordinal,
                                                       const int num_cells) const
{
    ExitConds out{};
    const int first = std::clamp(first_cell_ordinal, 0, static_cast<int>(UL_MAX_CELLS_PER_SLOT));
    const int last  = std::clamp(first_cell_ordinal + num_cells, first, static_cast<int>(UL_MAX_CELLS_PER_SLOT));
    if(last == first)
    {
        return out;
    }
    const std::size_t word   = sizeof(uint32_t);
    const std::size_t offset = (static_cast<std::size_t>(kind) * UL_MAX_CELLS_PER_SLOT + static_cast<std::size_t>(first)) * word;
    exit_cond_gdr->copyFromMapping(&out[static_cast<std::size_t>(first)], offset, static_cast<std::size_t>(last - first) * word);
    return out;
}

uint32_t  OrderEntity::getRxPacketCountPerSymSRS(int cell_idx,int sym_idx){
    return *((uint32_t*)rx_packets_count_per_sym_srs[cell_idx]->addrh()+sym_idx);
}
uint64_t  OrderEntity::getRxPacketTsSRS(int cell_idx,int sym_idx,int pkt_idx){
    return *((uint64_t*)rx_packets_ts_srs[cell_idx]->addrh()+ORDER_KERNEL_MAX_PKTS_PER_OFDM_SYM*sym_idx+pkt_idx);
}
uint64_t  OrderEntity::getRxPacketTsEarliestSRS(int cell_idx,int sym_idx){
    return *((uint64_t*)rx_packets_ts_earliest_srs[cell_idx]->addrh()+sym_idx);
}
uint64_t  OrderEntity::getRxPacketTsLatestSRS(int cell_idx,int sym_idx){
    return *((uint64_t*)rx_packets_ts_latest_srs[cell_idx]->addrh()+sym_idx);
}

void OrderEntity::enableOrder(int cell_idx,int start_type)
{
    ACCESS_ONCE(exitCondH(ExitCondKind::Pusch)[cell_idx])      = start_type;
}
