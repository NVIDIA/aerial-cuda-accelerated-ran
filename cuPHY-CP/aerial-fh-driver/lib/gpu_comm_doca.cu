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

#include <doca_gpunetio.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <doca_gpunetio_dev_eth_txq.cuh>

//The relevant memcpy_async code below should also be guarded with an else clause.
//However, not having it allowed us to catch a case where the old non-memcpy code path was exercised
//when moving to CUDA 13.0. So left it as is for now.
#if((__CUDACC_VER_MAJOR__ >= 12) || (__CUDACC_VER_MAJOR__ == 11 && (__CUDACC_VER_MINOR__ >= 1)))
#include <cooperative_groups/memcpy_async.h>
#endif

#include "gpu_comm.hpp"
#include "gpu.hpp"
#include "nic.hpp"
#include "utils.hpp"
#include "cuphy_pti.hpp"
#include "cuda_driver_utils/cuda_driver_utils.hpp"
#include "cuda_driver_utils/cuda_kernel_utils.cuh"
#include "cuda_driver_utils/cuda_graph_utils.hpp"

#define TAG (NVLOG_TAG_BASE_FH_DRIVER + 18) // "FH.DOCA"

#define FENCE_DEV() do { __threadfence(); } while(0)
#define FENCE_SYS() do { __threadfence_system(); } while(0)

#define MAX(v1, v2)    ((v1) > (v2) ? (v1) : (v2))
#define MIN(v1, v2)    ((v1) < (v2) ? (v1) : (v2))

#define BSWAP16(x) (x >> 8) | (x << 8)

#define BSWAP32(x) \
    ((((x) & 0xff000000) >> 24) | (((x) & 0x00ff0000) >>  8) |           \
    (((x) & 0x0000ff00) <<  8) | (((x) & 0x000000ff) << 24))

#define BSWAP64(x) \
    ((((x) & 0xff00000000000000ull) >> 56)    \
    | (((x) & 0x00ff000000000000ull) >> 40)    \
    | (((x) & 0x0000ff0000000000ull) >> 24)    \
    | (((x) & 0x000000ff00000000ull) >> 8)    \
    | (((x) & 0x00000000ff000000ull) << 8)    \
    | (((x) & 0x0000000000ff0000ull) << 24)    \
    | (((x) & 0x000000000000ff00ull) << 40)    \
    | (((x) & 0x00000000000000ffull) << 56))
namespace cg = cooperative_groups;

#define EMPW_DSEG_MAX_NUM 61
#define SEGMENTS_PER_WQE 4

//#define DBG_GPU_COMM

namespace aerial_fh
{

// NOTE: CUfunction handles are CUDA-context-specific. This TU-global assumes a
// single CUDA context for all GpuComm instances. If multiple CUDA contexts are
// used, move this struct into GpuComm as a per-instance member.
namespace {
struct GpuCommKernels {
    CUfunction warmup                            = nullptr;
    CUfunction memset_kernel                     = nullptr;
    CUfunction packet_memcpy_kernel              = nullptr;
    CUfunction pre_prepare_send_cpu              = nullptr;  // <true>
    CUfunction pre_prepare_send_gpu              = nullptr;  // <false>
    CUfunction prepare_send_gpu_noTrace          = nullptr;  // <false, false>
    CUfunction prepare_send_gpu_trace            = nullptr;  // <false, true>
    CUfunction prepare_send_cpu_noTrace          = nullptr;  // <true, false>
    CUfunction prepare_send_cpu_trace            = nullptr;  // <true, true>
    CUfunction prepare_send_nonEmpw              = nullptr;
    CUfunction trigger_send_cx6                  = nullptr;
    CUfunction trigger_send_cx7                  = nullptr;
    CUfunction trigger_send_nonEmpw_cx7          = nullptr;
};
GpuCommKernels s_gpu_comm_kernels;
} // anonymous namespace

__device__ __forceinline__ unsigned long long __globaltimer()
{
    unsigned long long globaltimer;
    // 64-bit global nanosecond timer
    asm volatile("mov.u64 %0, %globaltimer;"
                 : "=l"(globaltimer));
    return globaltimer;
}

// Shared by EMPW and non-EMPW prepare kernels: load this symbol's scalars and
// compute previous_* as a prefix over earlier symbols' tot_* (replacing the
// old cross-block atomics that used to run in Pre-Prepare).
__device__ __forceinline__
void load_symbol_scalars_and_prefix(UplaneSlotInfo_t* slot_info, int sym,
                                    UplaneSymbolInfoGpu_t& out)
{
    UplaneSymbolInfoGpu_t* g = &slot_info->gpu_symbol_info[sym];
    out.tot_pkts   = g->tot_pkts;
    out.tot_wqebbs = g->tot_wqebbs;
    out.symbol_id  = g->symbol_id;
    out.ts         = g->ts;
    out.ptp_ts     = g->ptp_ts;

    uint32_t prev_pkts = 0, prev_wqebbs = 0, prev_waits = 0;
    for (int s = 0; s < sym; ++s) {
        const uint32_t tp = slot_info->gpu_symbol_info[s].tot_pkts;
        prev_pkts   += tp;
        prev_wqebbs += slot_info->gpu_symbol_info[s].tot_wqebbs;
        if (tp > 0) prev_waits++;
    }
    out.previous_pkts   = prev_pkts;
    out.previous_wqebbs = prev_wqebbs;
    out.previous_waits  = prev_waits;
    // Trigger reads last symbol's previous_*; persist even when this symbol is empty.
    g->previous_pkts   = prev_pkts;
    g->previous_wqebbs = prev_wqebbs;
    g->previous_waits  = prev_waits;
}

__global__ void warmup()
{
    FENCE_DEV();
    FENCE_SYS();
}

int gpu_comm_warmup(cudaStream_t cstream)
{
    CUDA_DRIVER_CHECK_NON_FATAL(cuLaunchKernel(s_gpu_comm_kernels.warmup,
        2, 1, 1, 512, 1, 1, 0, cstream, nullptr, nullptr));
    return 0;
}
__global__ void memset_kernel(CleanupParams params) {

    const uint4 val = {0, 0, 0, 0};
    int cell = blockIdx.y;

    uint4* d_buffer_addr = params.cell_params[cell].d_buf_addr; // assumption that d_buffer_addr is uint4 aligned (OK since each is a new allocation)
    size_t d_buffer_size = params.cell_params[cell].buf_size;

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < (d_buffer_size >> 4)) { // 4 is to divide by sizeof(uint4) as buf_size is in bytes
        d_buffer_addr[tid] = val;
    }

    //Handle leftover bytes
    int leftover_bytes = d_buffer_size & 0xF; // modulo sizeof(uint4) = 16
    if (tid < leftover_bytes) {
        uint8_t* d_buffer_byte_addr = (uint8_t*)d_buffer_addr + (d_buffer_size - leftover_bytes);
        d_buffer_byte_addr[tid] = 0;
    }

    UplaneSlotInfo_t* this_slot_info    = params.cell_params[cell].d_slot_info;

    if (threadIdx.x == 0) {
        for (int i = blockIdx.x; i < 14; i+= gridDim.x) {
            this_slot_info->gpu_symbol_info[i].previous_pkts = 0;
            this_slot_info->gpu_symbol_info[i].previous_waits = 0;
            this_slot_info->gpu_symbol_info[i].previous_wqebbs = 0;
        }
    }
}

void launch_memset_kernel(int num_cells, size_t max_buffer_size, CleanupParams& cleanup, cudaStream_t strm) {

    int num_threads = 1024;
    int blocks = (max_buffer_size + sizeof(uint4)*num_threads - 1) / (sizeof(uint4)*num_threads);
    void* args[] = { &cleanup };
    CUDA_DRIVER_CHECK_NON_FATAL(cuLaunchKernel(s_gpu_comm_kernels.memset_kernel,
        blocks, num_cells, 1, num_threads, 1, 1, 0, strm, args, nullptr));
}


__global__ void packet_memcpy_kernel(PacketCopyParams params) {
    int cell = blockIdx.z;
    int flow_num = blockIdx.y;
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (flow_num >= static_cast<int>(params.num_dl_flows_cap)) {
        return;
    }

    if (tid < ((params.cell_params[cell].num_pkts_per_flow[flow_num]*params.pkt_size) >> 4)) {
            const int offset = (params.cell_params[cell].pkt_offset[flow_num]*params.pkt_size + sizeof(uint4)*tid) % (kMaxPktsFlow * params.pkt_size); // 16 bytes per load/store

            uint4* d_buffer_addr = reinterpret_cast<uint4*>((uint8_t*)params.cell_params[cell].d_src_addr + (flow_num*kMaxPktsFlow*params.pkt_size)+offset);
            uint4* h_buffer_addr = reinterpret_cast<uint4*>((uint8_t*)params.cell_params[cell].h_dst_addr + (flow_num*kMaxPktsFlow*params.pkt_size)+offset);

              *h_buffer_addr = *d_buffer_addr;
#if 0
            if (tid <10)
                        printf("F%dS%dS%d cell %d tid %d flow_num %d num_pkts_flow=%d pkt_offset=%d pkt_size=%d kMaxPktsFlow =%d d=%p h=%p offset=%d adj d=%p h=%p %08lx\n", params.frame_id, params.subframe_id,params.slot_id,cell, tid,flow_num,params.cell_params[cell].num_pkts_per_flow[flow_num], params.cell_params[cell].pkt_offset[flow_num], params.pkt_size,kMaxPktsFlow,
                                params.cell_params[cell].d_src_addr, params.cell_params[cell].h_dst_addr, offset, d_buffer_addr, h_buffer_addr, *((uint64_t*)d_buffer_addr));
#endif
    }
}


void launch_packet_memcpy_kernel(PacketCopyParams params, int num_cells, cudaStream_t strm)
{
    int num_threads = 512;
    int blocks = (params.max_pkts*params.pkt_size + sizeof(uint4)*num_threads - 1) / (sizeof(uint4)*num_threads);
    int flow_y = static_cast<int>(params.num_dl_flows_cap);
    if (flow_y < 1 || flow_y > kMaxFlows) {
        NVLOGE_FMT(TAG, AERIAL_CUDA_KERNEL_EVENT, "Invalid num_dl_flows_cap {} (must be 1..{})", flow_y, kMaxFlows);
        return;
    }
    void* args[] = { &params };
    CUDA_DRIVER_CHECK_NON_FATAL(cuLaunchKernel(s_gpu_comm_kernels.packet_memcpy_kernel,
        blocks, flow_y, num_cells, num_threads, 1, 1, 0, strm, args, nullptr));
}

/* DOCA Tx comm from here */

template <bool enable_gpu_comm_via_cpu=false>
__global__ void gpu_comm_pre_prepare_send_doca(PrepareParams params, struct cuphy_pti_activity_stats_t activity_stats)
{
    CuphyPtiRecordStartStopTimeScope scoped_record_start_stop_time(activity_stats);
    auto block  = cg::this_thread_block();
    int sym                             = blockIdx.y;
    int cell_id                         = blockIdx.x;

    UplaneSlotInfo_t* this_slot_info         = params.cell_params[cell_id].d_slot_info;
    if (!this_slot_info) return; // for warmup call to this kernel (added for when running SSB only)
    uint32_t* cell_flow_d_info               = params.cell_params[cell_id].flow_d_info;
    uint32_t* cell_flow_sym_d_info           = params.cell_params[cell_id].flow_sym_d_info;
    uint32_t* block_count                                         = params.cell_params[cell_id].block_count;
    // Prefer the device mirror populated during flow setup; legacy callers may
    // still supply mapped host memory through the same parameter.
    const FlowPtrInfo* flow_hdr_size_info   = params.cell_params[cell_id].flow_hdr_size_info;

    uint32_t*  cell_flow_d_ecpri_seq_id      = params.cell_params[cell_id].flow_d_ecpri_seq_id;
    uint16_t max_num_prb_per_symbol          = params.cell_params[cell_id].max_num_prb_per_symbol;
    size_t mtu = params.cell_params[cell_id].mtu;

    PartialUplaneSlotInfo_t* this_partial_slot_info    = params.cell_params[cell_id].partial_slot_info;
    UplaneSymbolInfoGpu_t* this_slot_gpu_symbol_info = this_slot_info->gpu_symbol_info + sym; //copy to shared

    __shared__ PartialSectionInfoPerMessagePerSymbol_t message_info_per_symbol;
    __shared__ FlowPtrInfo flow_info_across_all_eaxcids[MAX_DL_EAXCIDS];
    __shared__ uint32_t tot_pkts;
    __shared__ uint16_t symbol_num_messages;
    // Exclusive packet-count prefix sum per message; maps a global packet index back
    // to its message so the write loop can be one thread per packet.
    __shared__ uint32_t msg_pkt_base[TMP_MAX_MESSAGES_PER_SYMBOL];
    // Per-message reserved bases for flow hdr-ring index and ecpri seq (non-CPU path).
    // One thread per message does a single atomicAdd(npk) in parallel — not a serial
    // chain on thread 0 (that form previously doubled late-packet rate).
    // Declared unconditionally even for enable_gpu_comm_via_cpu=true: CUDA cannot
    // gate __shared__ with if constexpr. Accepted waste on the CPU path (~1920 B);
    // that path is not the Dur2 latency target.
    __shared__ uint32_t msg_hdr_base[TMP_MAX_MESSAGES_PER_SYMBOL];
    __shared__ uint32_t msg_seq_base[TMP_MAX_MESSAGES_PER_SYMBOL];
    // Staged copy of the host-pinned mod_comp arrays. The packet loop used to
    // dereference mod_comp_params (a separate cuMemAllocHost allocation) once
    // per packet; mapped host loads are not device-cached, so an 8-packet
    // message paid ~8x. message_info_per_symbol.mod_comp_params is retargeted
    // at this shared copy (or nullptr) after the truncated SoA memcpy below.
    __shared__ ModCompPartialSectionInfoPerMessagePerSymbol_t message_mod_comp;

    // Read num_messages before the host-pinned SoA copy. Busy symbols typically use
    // a handful of messages, not TMP_MAX_MESSAGES_PER_SYMBOL (240). The full-struct
    // memcpy_async was ~3.3 KiB from cuMemAllocHost on every CTA, including the
    // Dur2 tail. Empty-symbol skip of that copy did not move Dur2; truncating the
    // busy-symbol copy is the remaining lever.
    if (threadIdx.x == 0) {
        this_slot_gpu_symbol_info->ts = this_partial_slot_info->section_info[sym].ts;
        this_slot_gpu_symbol_info->ptp_ts = this_partial_slot_info->section_info[sym].ptp_ts;
        symbol_num_messages = this_partial_slot_info->section_info[sym].num_messages;
        tot_pkts = 0;
        this_slot_info->last_wqebb_ctrl_idx[sym] = -1;
    }
    __syncthreads();

    const int num_msgs = (int)min((unsigned)symbol_num_messages, (unsigned)TMP_MAX_MESSAGES_PER_SYMBOL);

    if (num_msgs > 0) {
        // Round prefix up to a 4-element multiple so both uint16 and uint8
        // memcpy_async sizes are 4-byte multiples. Extra elements stay inside
        // the [240] arrays.
        const unsigned n_copy = min((unsigned)((num_msgs + 3) & ~3), (unsigned)TMP_MAX_MESSAGES_PER_SYMBOL);
        const size_t n_bytes = n_copy * sizeof(uint16_t);
        const PartialSectionInfoPerMessagePerSymbol_t& src_msg =
            this_partial_slot_info->message_info[sym];
        // Skip num_bytes: this kernel never reads it.
        cg::memcpy_async(block, message_info_per_symbol.num_prbu,        src_msg.num_prbu,        n_bytes);
        cg::memcpy_async(block, message_info_per_symbol.start_prbu,      src_msg.start_prbu,      n_bytes);
        cg::memcpy_async(block, message_info_per_symbol.rb,              src_msg.rb,              n_bytes);
        cg::memcpy_async(block, message_info_per_symbol.section_id,      src_msg.section_id,      n_bytes);
        cg::memcpy_async(block, message_info_per_symbol.num_packets,     src_msg.num_packets,     n_bytes);
        cg::memcpy_async(block, message_info_per_symbol.flow_index_info, src_msg.flow_index_info, n_bytes);
        if (src_msg.mod_comp_params != nullptr) {
            cg::memcpy_async(block, message_mod_comp.mod_comp_enabled,
                             src_msg.mod_comp_params->mod_comp_enabled, n_copy);
            cg::memcpy_async(block, message_mod_comp.prb_size_upl,
                             src_msg.mod_comp_params->prb_size_upl, n_copy);
            if (threadIdx.x == 0) {
                message_info_per_symbol.mod_comp_params = &message_mod_comp;
            }
        } else if (threadIdx.x == 0) {
            message_info_per_symbol.mod_comp_params = nullptr;
        }
        cg::wait(block);

        // Sparse gather by eaxcid. Do not copy [0, total_num_flows): flow_index_info
        // is dlu_eaxcid_idx_mp[eaxcid], not dense. Duplicate eaxcids overwrite with
        // the same FlowPtrInfo.
        for (int m = threadIdx.x; m < num_msgs; m += blockDim.x) {
            const uint16_t e = message_info_per_symbol.flow_index_info[m];
            if (e < MAX_DL_EAXCIDS) {
                flow_info_across_all_eaxcids[e] = flow_hdr_size_info[e];
            }
        }
    }

    // CPU-comm packet loop uses per-symbol flow counters; GPU path does not.
    if constexpr (enable_gpu_comm_via_cpu) {
        for (int tid = threadIdx.x; tid < MAX_DL_EAXCIDS; tid += blockDim.x) {
            cell_flow_sym_d_info[sym * MAX_DL_EAXCIDS + tid] = 0;
        }
    }

    __syncthreads();

    // Exclusive prefix sum of per-message packet counts, so a packet's slot in
    // packet_info[] is a pure function of its global packet index. This replaces the
    // per-message atomicAdd on tot_pkts and lets the write loop below run one thread
    // per packet instead of one thread per message.
    if (threadIdx.x == 0) {
        int count = 0;
        bool invalid_flow_index = false;
        for (int msg_index = 0; msg_index < num_msgs; ++msg_index) {
            if (message_info_per_symbol.flow_index_info[msg_index] >= MAX_DL_EAXCIDS) {
                invalid_flow_index = true;
                break;
            }
            msg_pkt_base[msg_index] = count;
            count += (int)max(1, message_info_per_symbol.num_packets[msg_index]);
        }
        // Capacity overflow must fail the symbol before any packet_info[] writes:
        // truncating messages with min() or keeping an oversized tot_pkts would
        // either drop tail messages silently or OOB-write packet_info[MAX_PACKETS_PER_SYM].
        // Distinct codes so nic.cpp can log the actual failure instead of always
        // printing MAX_PACKETS_PER_SYM.
        if (invalid_flow_index) {
            *params.host_pinned_error_flag = static_cast<uint32_t>(GpuCommError::InvalidFlowIndex);
            tot_pkts = 0;
        } else if (symbol_num_messages > TMP_MAX_MESSAGES_PER_SYMBOL) {
            *params.host_pinned_error_flag = static_cast<uint32_t>(GpuCommError::TooManyMessages);
            tot_pkts = 0;
        } else if (count > MAX_PACKETS_PER_SYM) {
            *params.host_pinned_error_flag = static_cast<uint32_t>(GpuCommError::TooManyPackets);
            tot_pkts = 0;
        } else {
            tot_pkts = count;
        }
    }

    uint32_t frame_8b_subframe_4b_slot_6b = this_partial_slot_info->frame_8b_subframe_4b_slot_6b;
    uint8_t slot = frame_8b_subframe_4b_slot_6b & 0x3F;
    uint8_t subframe = (frame_8b_subframe_4b_slot_6b >> 6) & 0xF;
    uint8_t frame = (frame_8b_subframe_4b_slot_6b >> 10) & 0xFF;
    size_t prbs_per_pkt_upl = params.cell_params[cell_id].prbs_per_pkt_upl;
    size_t prb_size_upl = params.cell_params[cell_id].prb_size_upl;

    __syncthreads();

    // Empty or capacity-rejected symbols: export safe totals and exit before
    // flow-counter reservations / packet_info writes.
    if (tot_pkts == 0) {
        if (threadIdx.x == 0) {
            this_slot_info->gpu_symbol_info[sym].tot_pkts = 0;
            this_slot_info->gpu_symbol_info[sym].tot_wqebbs = 0;
            this_slot_info->last_wqebb_ctrl_idx[sym] = -1;
        }
        if (enable_gpu_comm_via_cpu) {
            __syncthreads();
            if (threadIdx.x == 0) {
                uint32_t oldBlock = atomicAdd(block_count, 1);
                if (oldBlock == gridDim.y - 1) {
                    for (int flow = 0; flow < this_partial_slot_info->total_num_flows; flow++) {
                        uint32_t* msg_flow_d_info = cell_flow_d_info + flow;
                        uint32_t new_val = (*msg_flow_d_info + this_partial_slot_info->flowInfo_slot.flow_packet_count[flow]) % (kMaxPktsFlow);
                        *msg_flow_d_info = new_val;
                    }
                    *block_count = 0;
                }
            }
        }
        return;
    }

    // Reserve each message's packet range on the flow counters in parallel.
    // Counters grow unbounded; ring/seq wraps (2048, 256) both divide 2^32, so
    // (base + local) % wrap matches the old per-packet atomicInc index sequence.
    if (!enable_gpu_comm_via_cpu) {
        for (int msg_index = threadIdx.x; msg_index < num_msgs; msg_index += blockDim.x) {
            const int npk = (int)max(1, message_info_per_symbol.num_packets[msg_index]);
            const uint8_t e = message_info_per_symbol.flow_index_info[msg_index];
            msg_hdr_base[msg_index] = atomicAdd(cell_flow_d_info + e, (uint32_t)npk);
            msg_seq_base[msg_index] = atomicAdd(cell_flow_d_ecpri_seq_id + e, (uint32_t)npk);
        }
        __syncthreads();
    }

    const int symbol_tot_pkts = (int)tot_pkts;

    // One thread per packet. Messages carry many packets each, so the old
    // thread-per-message mapping left most of the block idle while a few threads
    // walked their packets serially.
    for (int gpkt = threadIdx.x; gpkt < symbol_tot_pkts; gpkt += blockDim.x) {

        // Largest msg_index with msg_pkt_base[msg_index] <= gpkt. Bases strictly
        // increase (every message contributes at least one packet).
        int msg_index = 0;
        {
            int lo = 0, hi = num_msgs - 1;
            while (lo < hi) {
                int mid = (lo + hi + 1) >> 1;
                if ((int)msg_pkt_base[mid] <= gpkt) lo = mid; else hi = mid - 1;
            }
            msg_index = lo;
        }
        const int pkt_idx_in_msg = gpkt - (int)msg_pkt_base[msg_index];

        int msg_num_prbu = message_info_per_symbol.num_prbu[msg_index];
        int msg_start_prbu = message_info_per_symbol.start_prbu[msg_index];
        int msg_section_id = message_info_per_symbol.section_id[msg_index];
        uint8_t msg_rb = message_info_per_symbol.rb[msg_index];

        uint8_t eaxcid = message_info_per_symbol.flow_index_info[msg_index];
        if (eaxcid >= MAX_DL_EAXCIDS) {
            *params.host_pinned_error_flag = static_cast<uint32_t>(GpuCommError::InvalidFlowIndex);
#ifdef DEBUG
            printf("gpu_comm_pre_prepare_send_doca: cell_id %d eaxcid %d out of bounds, max %d\n", cell_id, eaxcid, MAX_DL_EAXCIDS - 1);
#endif
            continue;
        }
        //Get ptr to location where the atomicInc will take place to get pkt_header_index
        uint32_t* msg_flow_d_info = cell_flow_d_info + eaxcid;
        uint32_t* msg_flow_sym_d_info = cell_flow_sym_d_info + sym*MAX_DL_EAXCIDS + eaxcid;

        FlowPtrInfo* msg_flow_hdr_size_info = &flow_info_across_all_eaxcids[eaxcid];

        uint32_t* msg_d_ecpri_seq_id = cell_flow_d_ecpri_seq_id + eaxcid;

        // Per-message, not per-block: mod comp overrides must not leak into the
        // messages a thread happens to visit afterwards.
        size_t msg_prb_size_upl = prb_size_upl;
        size_t msg_prbs_per_pkt_upl = prbs_per_pkt_upl;
        bool mod_comp_enabled = false;

        if(message_info_per_symbol.mod_comp_params != nullptr)
        {
            mod_comp_enabled = (message_info_per_symbol.mod_comp_params->mod_comp_enabled[msg_index] == 1);
        }

        if(mod_comp_enabled)
        {
            msg_prb_size_upl = message_info_per_symbol.mod_comp_params->prb_size_upl[msg_index];
            msg_prbs_per_pkt_upl = (mtu - ORAN_IQ_HDR_SZ) / msg_prb_size_upl;
        }

        // Closed-form of the old serial prb_cnt advance. Dual-side invariant with
        // Peer::gpu_comm_prepare_uplane() in peer.cpp, which sets
        // message_info[].num_packets = ceil(num_prbu / prbs_per_pkt). The GPU step
        // uses the same two-level clamp as the old serial loop: step =
        // min(num_prbu, prbs_per_pkt), then ORAN_MAX_PRB_X_SECTION when
        // step ∈ (255, max_num_prb_per_symbol). If that CPU packet-count formula
        // changes, this step computation must change with it.
        int prb_step = (int)min((int)msg_num_prbu, (int)msg_prbs_per_pkt_upl);
        if(prb_step > ORAN_MAX_PRB_X_SECTION && prb_step < max_num_prb_per_symbol)
        {
            prb_step = ORAN_MAX_PRB_X_SECTION;
        }
        int prb_cnt = pkt_idx_in_msg * prb_step;

        {
            int i = gpkt;
            int pkt_num_prbs = (int)min(msg_num_prbu - prb_cnt, (int)msg_prbs_per_pkt_upl);
            if(pkt_num_prbs > ORAN_MAX_PRB_X_SECTION && pkt_num_prbs < max_num_prb_per_symbol)
            {
                pkt_num_prbs = ORAN_MAX_PRB_X_SECTION;
            }

            uint32_t old_hdr_idx;
            uint16_t old_sym_pkts;
            if(enable_gpu_comm_via_cpu)
            {
                old_sym_pkts = atomicAdd(msg_flow_sym_d_info, 1);
                old_hdr_idx = (*msg_flow_d_info + this_partial_slot_info->flowInfo_slot.cumulative_sym_flow_packet_count[eaxcid][sym] + old_sym_pkts) % kMaxPktsFlow;
            }
            else
            {
                // Index reserved per message (parallel pass above); % wrap is exact (2048 | 2^32).
                old_hdr_idx = (msg_hdr_base[msg_index] + (uint32_t)pkt_idx_in_msg) % kMaxPktsFlow;
            }

            // sizeof(UplaneSymbolPacketInfo_t) is 40 B after antenna_idx (was 32 B).
            uint32_t start_prbu_num_prbu = (msg_rb == 0)? (((int)pkt_num_prbs << 16) |(msg_start_prbu + prb_cnt)):(((int)pkt_num_prbs << 16) |(msg_start_prbu + 2 * prb_cnt)) ;
            this_slot_gpu_symbol_info->packet_info[i].pkt_buff_mkey = (enable_gpu_comm_via_cpu) ? msg_flow_hdr_size_info->cpu_comms_pkt_buff_mkey : msg_flow_hdr_size_info->pkt_buff_mkey;
            this_slot_gpu_symbol_info->packet_info[i].rb   = msg_rb;
            this_slot_gpu_symbol_info->packet_info[i].prb_size   = msg_prb_size_upl;
            // printf("sym %d pkt %d start_prbu %d hdr_stride %d old_hdr_idx %d\n",
            //     sym, i, start_prbu_num_prbu, msg_flow_hdr_size_info->hdr_stride, old_hdr_idx);
            this_slot_gpu_symbol_info->packet_info[i].hdr_stride = msg_flow_hdr_size_info->hdr_stride + old_hdr_idx;

            *((uint32_t*)&this_slot_gpu_symbol_info->packet_info[i].start_prbu) = start_prbu_num_prbu;

            if(enable_gpu_comm_via_cpu)
            {
                this_slot_gpu_symbol_info->packet_info[i].hdr_addr_tx = ((uint64_t)(msg_flow_hdr_size_info->cpu_pkt_addr) + (uint64_t)(this_slot_gpu_symbol_info->packet_info[i].hdr_stride*msg_flow_hdr_size_info->max_pkt_sz));
                //printf("gpu_comm_pre_prepare_send_doca: hdr_addr_tx %lu cpu_pkt_addr %lu\n",this_slot_gpu_symbol_info->packet_info[i].hdr_addr_tx,(uint64_t)(msg_flow_hdr_size_info->cpu_pkt_addr));
                this_slot_gpu_symbol_info->packet_info[i].hdr_addr = (uintptr_t)((uint64_t)(msg_flow_hdr_size_info->gpu_pkt_addr) + (uint64_t)(this_slot_gpu_symbol_info->packet_info[i].hdr_stride*msg_flow_hdr_size_info->max_pkt_sz));
            }
            else
            {
                this_slot_gpu_symbol_info->packet_info[i].hdr_addr_tx = ((uint64_t)(msg_flow_hdr_size_info->gpu_pkt_addr) + (uint64_t)(this_slot_gpu_symbol_info->packet_info[i].hdr_stride*msg_flow_hdr_size_info->max_pkt_sz));
                this_slot_gpu_symbol_info->packet_info[i].hdr_addr =   (uintptr_t)this_slot_gpu_symbol_info->packet_info[i].hdr_addr_tx;      
            }
            

            // if(threadIdx.x == 0)
            // {
            //     auto& pkt_hdr_gpu = this_slot_gpu_symbol_info->packet_info[i].hdr_addr;
            //     printf("F%dS%dS%d cell %d hdr_addr %p DST %02X:%02X:%02X:%02X:%02X:%02X SRC %02X:%02X:%02X:%02X:%02X:%02X comm_buf %p hdr_stride %d + old_hdr_idx %d = %d\n", frame, subframe, slot, cell_id, (uint8_t*)pkt_hdr_gpu,
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[0],
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[1],
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[2],
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[3],
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[4],
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[5],
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[0],
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[1],
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[2],
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[3],
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[4],
            //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[5], this_slot_gpu_symbol_info->packet_info[i].comm_buf, msg_flow_hdr_size_info->hdr_stride, old_hdr_idx, this_slot_gpu_symbol_info->packet_info[i].hdr_stride);
            // }
/*
            if(i==0)
            {
                printf("gpu_comm_pre_prepare_send_doca: cell_id %d eaxcid %d threadIdx.x %d sym id %d hdr addr %p",cell_id,eaxcid,threadIdx.x,sym,(void*)this_slot_gpu_symbol_info->packet_info[i].hdr_addr);
            }
*/

            oran_umsg_hdrs *oran = (oran_umsg_hdrs*)(this_slot_gpu_symbol_info->packet_info[i].hdr_addr);

            // Cache the antenna index now, while this header's ecpri cacheline is hot
            // (we write ecpriPayload/ecpriSeqid just below). The PRB-pointer pass reads
            // this from the compact packet_info struct instead of re-fetching the NIC
            // packet header from device memory. ecpriPcid is a static template field, so
            // this is byte-identical to the value the PRB pass used to recompute.
            {
                uint16_t pre_antenna_id = (oran->ecpri.ecpriPcid >> 8) & 0x1f;
                this_slot_gpu_symbol_info->packet_info[i].antenna_idx = params.payload_info.eAxCMap[cell_id][pre_antenna_id];
            }
//             printf("pkt %d sym=%d flow=%d starting at index %u with old sym %d cumulative %d stride %d ptr %p\n", i, sym, eaxcid, old_hdr_idx, old_sym_pkts, this_partial_slot_info->flowInfo_slot.cumulative_sym_flow_packet_count[eaxcid][sym], this_slot_gpu_symbol_info->packet_info[i].hdr_stride,
// oran);

            //apply rte_cpu_to_be_16 equivalent to tmp_ecpriPayload
            uint16_t tmp_ecpriPayload = (4 + sizeof(oran_umsg_iq_hdr) + ORAN_IQ_UNCOMPRESSED_SECTION_OVERHEAD + msg_prb_size_upl*pkt_num_prbs);
            if(mod_comp_enabled)
            {
                tmp_ecpriPayload += ORAN_IQ_SECTION_COMPRESSION_HDR_OVERHEAD;
                this_slot_gpu_symbol_info->packet_info[i].mod_comp_enabled = 1;
            }
            else
            {
                this_slot_gpu_symbol_info->packet_info[i].mod_comp_enabled = 0;
            }
            oran->ecpri.ecpriPayload = ((tmp_ecpriPayload & 0xFF) << 8) | ((tmp_ecpriPayload & 0xFF00) >> 8);

            //There is no constraint on the ecpriSeqId, i.e., it does not need to be incremented frequency first, time second or in any particular order within a symbol.
            //It simply needs to be unique for a flow
            // Non-CPU: seq range reserved per message in parallel; uint8_t cast = 256-wrap.
            // CPU path keeps the original per-packet atomicInc.
            uint32_t ecpri_seq = enable_gpu_comm_via_cpu
                ? atomicInc(msg_d_ecpri_seq_id, 255)
                : (msg_seq_base[msg_index] + (uint32_t)pkt_idx_in_msg);
            oran->ecpri.ecpriSeqid = (uint8_t)ecpri_seq; // Because in CPU code ecpri_seq_id is uint8_t

            oran->iq_hdr.frameId      = frame;
            oran->iq_hdr.subframeId   = subframe;
            oran->iq_hdr.slotId       = slot;
            oran->iq_hdr.symbolId     = sym;

            //Some preprocessing currently done on CPU, but the per-cell u-plane preparation time is significantly lower, e.g., 7-8us per cell from ~18-20us.
            oran->sec_hdr.numPrbu     = (pkt_num_prbs > ORAN_MAX_PRB_X_SECTION && pkt_num_prbs == max_num_prb_per_symbol) ? 0 : pkt_num_prbs;
            oran->sec_hdr.startPrbu   = (msg_rb == 0)? (msg_start_prbu + prb_cnt): (msg_start_prbu + 2*prb_cnt) ;
            oran->sec_hdr.rb          = msg_rb;
            oran->sec_hdr.sectionId   = msg_section_id;
            if(mod_comp_enabled)
            {
                oran->comp_hdr[0].udCompMeth = 0b0100;
                oran->comp_hdr[0].udIqWidth = this_slot_gpu_symbol_info->packet_info[i].prb_size / 3;
                oran->comp_hdr[0].reserved = 0;  // Initialize reserved field
            }
        }
    } // all packets processed for this symbol

    __syncthreads();

    if (threadIdx.x == 0) {
        this_slot_info->gpu_symbol_info[sym].tot_pkts   = tot_pkts;

        uint32_t wqebbs;
        if (tot_pkts > 0) {
            int whole_wqes = tot_pkts / EMPW_DSEG_MAX_NUM;
            int remainder  = tot_pkts % EMPW_DSEG_MAX_NUM;
            wqebbs = whole_wqes * (((EMPW_DSEG_MAX_NUM + 2) + SEGMENTS_PER_WQE-1) / SEGMENTS_PER_WQE) +
                ((remainder + 2 + SEGMENTS_PER_WQE-1) / SEGMENTS_PER_WQE);
            //printf("WQEBB sym=%d %d\n", sym, wqebbs);
        }
        else {
            wqebbs = 0;
        }

        this_slot_info->gpu_symbol_info[sym].tot_wqebbs = wqebbs;
        // previous_pkts / previous_wqebbs / previous_waits are computed in the
        // prepare kernel (prefix over earlier symbols' tot_*). Doing that via
        // cross-block atomicAdd here contended all 14 symbol CTAs on the Dur2
        // critical path — bad on few-SM GPUs.
    }

  __syncthreads();

  auto prb_pkt = cg::tiled_partition<THREAD_PER_PACKET_PRB_PHASE>(block); // THREAD_PER_PACKET_PRB_PHASE threads/packet
  uint8_t * hdr_ptr;

  // Walk all PRBs in a packet to update where the PRB pointer should point for the compression kernel
  int packet_id                        = prb_pkt.meta_group_rank();
  int prb_id                       = prb_pkt.thread_rank();
  for (int pkt = packet_id; pkt < this_slot_gpu_symbol_info->tot_pkts; pkt += prb_pkt.meta_group_size()) {
      UplaneSymbolPacketInfo_t *packet_ptr    = &(this_slot_gpu_symbol_info->packet_info[pkt]);
      hdr_ptr                                 = (uint8_t*)packet_ptr->hdr_addr;
      // antenna_idx was cached in the header pass; avoid re-reading the NIC packet header here.
      uint8_t antenna_idx                     = packet_ptr->antenna_idx;
#ifdef DBG_GPU_COMM
      {
          struct oran_umsg_hdrs * hdr_format = (struct oran_umsg_hdrs *) hdr_ptr;
          uint16_t chk_antenna_id  = (hdr_format->ecpri.ecpriPcid >> 8) & 0x1f;
          uint8_t chk_antenna_idx = params.payload_info.eAxCMap[cell_id][chk_antenna_id];
          if(chk_antenna_idx != antenna_idx)
          {
#ifdef DEBUG
              printf("gpu_comm_pre_prepare_send_doca: antenna_idx mismatch cell=%d pkt=%d cached=%u readback=%u\n",
                     cell_id, pkt, (unsigned)antenna_idx, (unsigned)chk_antenna_idx);
#endif
          }
      }
#endif
      int packet_hdr_size = ORAN_UMSG_IQ_HDR_SIZE;
      int packet_prb_size = prb_size_upl;
      if(packet_ptr->mod_comp_enabled)
      {
          packet_hdr_size += ORAN_IQ_SECTION_COMPRESSION_HDR_OVERHEAD;
          packet_prb_size = packet_ptr->prb_size;
      }
      if(packet_ptr->rb)
      {

          int prb = packet_ptr->start_prbu + prb_id;
          int  prb2 = packet_ptr->start_prbu + prb_id * 2;
          int offset = sym*params.payload_info.num_antennas[cell_id]*max_num_prb_per_symbol +  antenna_idx*max_num_prb_per_symbol;
          for (;(prb < packet_ptr->start_prbu + packet_ptr->num_prbu) && (prb2 < packet_ptr->start_prbu + packet_ptr->num_prbu * 2); prb += prb_pkt.num_threads(), prb2 += prb_pkt.num_threads() *2 ) {
               params.payload_info.prb_ptrs[cell_id][offset + prb2] = &hdr_ptr[packet_hdr_size + (prb - packet_ptr->start_prbu) * packet_prb_size];
           }
       }
       else
       {
            int offset = sym*params.payload_info.num_antennas[cell_id]*max_num_prb_per_symbol +  antenna_idx*max_num_prb_per_symbol;
           for (int prb = packet_ptr->start_prbu + prb_id; prb < packet_ptr->start_prbu + packet_ptr->num_prbu; prb += prb_pkt.num_threads()) {
               params.payload_info.prb_ptrs[cell_id][offset + prb] = &hdr_ptr[packet_hdr_size + (prb - packet_ptr->start_prbu) * packet_prb_size];
           }
       }
  }

    if(enable_gpu_comm_via_cpu)
    {
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t oldBlock = atomicAdd(block_count, 1);

            if (oldBlock == gridDim.y - 1) {
                for (int flow = 0; flow < this_partial_slot_info->total_num_flows; flow++) {
                    uint32_t* msg_flow_d_info = cell_flow_d_info + flow;
                    uint32_t new_val = (*msg_flow_d_info + this_partial_slot_info->flowInfo_slot.flow_packet_count[flow]) % (kMaxPktsFlow);
                    *msg_flow_d_info = new_val;
                }


                *block_count = 0;

            }
        }
    }
}

int gpucomm_pre_prepare_send(PrepareParams &params, cudaStream_t cstream)
{
    struct cuphy_pti_activity_stats_t activity_stats;
    cuphy_pti_get_record_activity(activity_stats,CUPHY_PTI_ACTIVITY_PREPREP);

    CUfunction func = (params.enable_gpu_comm_via_cpu == 1)
        ? s_gpu_comm_kernels.pre_prepare_send_cpu
        : s_gpu_comm_kernels.pre_prepare_send_gpu;

    void* args[] = { &params, &activity_stats };
    CUresult cu_res = cuLaunchKernel(func,
        params.num_cells, kPeerSymbolsInfo, 1, 128, 1, 1, 0, cstream, args, nullptr);
    CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
    if (cu_res != CUDA_SUCCESS)
        return 1;

    return 0;
}

template <bool enable_gpu_comm_via_cpu=false, bool enable_dl_cqe_tracing=false>
__global__ void gpu_comm_prepare_send_doca(PrepareParams params, struct cuphy_pti_activity_stats_t activity_stats)
{
    CuphyPtiRecordStartStopTimeScope scoped_record_start_stop_time(activity_stats);
    doca_error_t ret_doca;
    auto block  = cg::this_thread_block();
    uint32_t wqebb_idx_start = 0,wqebb_idx = 0;
    uint16_t prbu_buf_len = 0;
    __shared__ UplaneSymbolInfoGpu_t symbol_info;
    int sym                             = blockIdx.y;
    int cell_id                         = blockIdx.x;
    int packet_id;
    int packet_size;
    doca_gpu_eth_send_flags txq_send_flag = DOCA_GPUNETIO_ETH_SEND_FLAG_NONE;
    uint32_t slot_id_abs = params.subframe_id*2 + params.slot_id;
    bool cqe_gen_en = ((params.payload_info.cqe_trace_cell_mask & (0x1<<cell_id)) && (params.payload_info.cqe_trace_slot_mask & (0x1<<slot_id_abs)));
    struct doca_gpu_dev_eth_txq_wqe *wqe_ptr=NULL;

    if(enable_dl_cqe_tracing)
    {
        if(cqe_gen_en)
        {
            txq_send_flag=DOCA_GPUNETIO_ETH_SEND_FLAG_NOTIFY;
        }
    }

#ifdef DBG_GPU_COMM
    PartialUplaneSlotInfo_t* this_partial_slot_info    = params.cell_params[cell_id].partial_slot_info;
    uint32_t frame_8b_subframe_4b_slot_6b = this_partial_slot_info->frame_8b_subframe_4b_slot_6b;
    uint8_t slot = frame_8b_subframe_4b_slot_6b & 0x3F;
    uint8_t subframe = (frame_8b_subframe_4b_slot_6b >> 6) & 0xF;
    uint8_t frame = (frame_8b_subframe_4b_slot_6b >> 10) & 0xFF;
#endif

    UplaneSlotInfo_t* this_slot_info    = params.cell_params[cell_id].d_slot_info;
    UplaneSymbolInfoHost* h_slot_info    = params.cell_params[cell_id].h_slot_info;
    struct doca_gpu_eth_txq *eth_txq_gpu = (struct doca_gpu_eth_txq *)params.cell_params[cell_id].eth_txq_gpu;
    int prb_size_upl                    = params.cell_params[cell_id].prb_size_upl;
    uint32_t* block_count                                         = params.cell_params[cell_id].block_count;

    if (this_slot_info == NULL)
        return;

    // tot_pkts / previous_* / ts sit after packet_info[MAX_PACKETS_PER_SYM].
    // Load the scalar fields first so empty symbols can exit before that copy, and busy
    // symbols only pull the packet_info entries they actually use.
    // previous_* is a prefix over earlier symbols' tot_* (written by pre-prepare);
    // computing it here avoids cross-block atomics on the Dur2 critical path.
    UplaneSymbolInfoGpu_t* gsym = &this_slot_info->gpu_symbol_info[sym];
    if (threadIdx.x == 0) {
        load_symbol_scalars_and_prefix(this_slot_info, sym, symbol_info);
    }
    __syncthreads();

#ifdef DBG_GPU_COMM
    if ((threadIdx.x == 0) && (threadIdx.y == 0)) {
        //printf("slot %d, subframe %d, frame %d, cell %d, symbol %d, tot_pkts %d, previous_pkts %d, prev_waits %d vs %d\n",
        //slot, subframe, frame, cell_id, sym, symbol_info.tot_pkts, symbol_info.previous_pkts, symbol_info.previous_waits, this_slot_info->gpu_symbol_info[sym].previous_waits,
        //this_slot_info->gpu_symbol_info + sym);

        printf("slot %d, subframe %d, frame %d, cell %d, symbol %d\n", slot, subframe, frame, cell_id, sym);
    }
    #endif

    if(symbol_info.tot_pkts == 0)
        return;

    {
        const uint32_t n_pkts = min(symbol_info.tot_pkts, (uint32_t)MAX_PACKETS_PER_SYM);
        cg::memcpy_async(block, symbol_info.packet_info, gsym->packet_info,
                         n_pkts * sizeof(UplaneSymbolPacketInfo_t));
        cg::wait(block);
    }

    wqebb_idx_start=static_cast<uint32_t>(doca_gpu_dev_eth_atomic_read<uint64_t, DOCA_GPUNETIO_ETH_RESOURCE_SHARING_MODE_GPU>(&eth_txq_gpu->wqe_pi));
    wqebb_idx_start += symbol_info.previous_wqebbs + symbol_info.previous_waits;
    //printf("gpu_comm_prepare_send_doca: wqebb_idx_start %d sym %d\n", wqebb_idx_start, sym);

#ifdef DBG_GPU_COMM
    if ((threadIdx.x == 0) && (threadIdx.y == 0))
        printf("[gpu_comm_prepare_send_doca]slot %d, subframe %d, frame %d, cell %d, symbol %d, will continue after wqebb_idx_start %d\n", slot, subframe, frame, cell_id, sym, wqebb_idx_start);
#endif

    // One CTA per symbol/cell, so the first thread needs to set the sending timestamp
    if (threadIdx.x == 0) {
        wqe_ptr=doca_gpu_dev_eth_txq_get_wqe_ptr(eth_txq_gpu, wqebb_idx_start & 0xFFFF);
        ret_doca = doca_gpu_dev_eth_txq_wqe_prepare_wait_time(eth_txq_gpu,wqe_ptr,wqebb_idx_start & 0xFFFF,symbol_info.ts,txq_send_flag);
        if (ret_doca != DOCA_SUCCESS) {
            printf("Error %d doca gpunetio enqueue wait on time\n", ret_doca);
        }
        if(enable_dl_cqe_tracing){
            if(cqe_gen_en)
            {
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].time        = symbol_info.ts;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].ptp_time    = symbol_info.ptp_ts;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].frame_id    = params.frame_id;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].subframe_id = params.subframe_id;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].slot_id     = params.slot_id;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].packet_size = 0;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].sym         = sym;
#ifdef DBG_GPU_COMM
                printf("[1] slot %d, subframe %d, frame %d, cell %d, symbol %d, wqebb_idx_start %d, ts %lx ptp_ts %lu\n",
                        slot, subframe, frame, cell_id, sym, wqebb_idx_start, symbol_info.ts, symbol_info.ptp_ts);
#endif
            }
        }
#ifdef DBG_GPU_COMM
        if (ret_doca != DOCA_SUCCESS)
            printf("doca_gpu_device_wait_time_weak_thread returned %d\n", ret_doca);
#endif
    }

    // Step over the first WAIT
    wqebb_idx_start++;

#ifdef DBG_GPU_COMM
    if ((threadIdx.x == 0) && (threadIdx.y == 0))
        printf("slot %d, subframe %d, frame %d, cell %d, symbol %d, will start wqe creation for %d packets\n",
                slot, subframe, frame, cell_id, sym, symbol_info.tot_pkts);
#endif

    /* Create the WQEs for each packet */
    const uint32_t last_wqe_idx = symbol_info.tot_pkts / EMPW_DSEG_MAX_NUM;
    constexpr uint32_t full_bbs = ((EMPW_DSEG_MAX_NUM + 2) + SEGMENTS_PER_WQE-1) /SEGMENTS_PER_WQE;
    int32_t pkt_wqe_idx = -1;
    int32_t rel_pkt_id = -1;
    uint32_t pkts_in_wqe,rel_wqebb_idx;

    for (packet_id = block.thread_rank(); packet_id < symbol_info.tot_pkts; packet_id += block.size()) {
        UplaneSymbolPacketInfo_t *packet_ptr = &(symbol_info.packet_info[packet_id]);
        prb_size_upl = packet_ptr->prb_size;
        prbu_buf_len = packet_ptr->num_prbu * prb_size_upl;
        packet_size = ORAN_UMSG_IQ_HDR_SIZE + prbu_buf_len;
        if(packet_ptr->mod_comp_enabled == 1)
        {
            packet_size += ORAN_IQ_SECTION_COMPRESSION_HDR_OVERHEAD;
        }
        pkt_wqe_idx             = packet_id / EMPW_DSEG_MAX_NUM;
        rel_pkt_id              = packet_id % EMPW_DSEG_MAX_NUM;
        rel_wqebb_idx           = (pkt_wqe_idx * full_bbs) + ((rel_pkt_id + 2) / SEGMENTS_PER_WQE);
        //uint32_t ds_idx         = (rel_pkt_id + 2) % SEGMENTS_PER_WQE;
        pkts_in_wqe             = (pkt_wqe_idx == last_wqe_idx) ? symbol_info.tot_pkts % EMPW_DSEG_MAX_NUM : EMPW_DSEG_MAX_NUM;
        wqebb_idx               = (wqebb_idx_start + rel_wqebb_idx) & 0xFFFF;
        if(enable_dl_cqe_tracing){
            if(cqe_gen_en)
            {
                params.cell_params[cell_id].start_dbg_info[wqebb_idx].time        = symbol_info.ts;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx].ptp_time    = symbol_info.ptp_ts;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx].frame_id    = params.frame_id;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx].subframe_id = params.subframe_id;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx].slot_id     = params.slot_id;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx].packet_size = packet_size;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx].sym         = sym;
#ifdef DBG_GPU_COMM
                printf("[2] slot %d, subframe %d, frame %d, cell %d, symbol %d, wqebb_idx %d, rel_pkt_id %d, ts %lx ptp_ts %lu\n",
                        slot, subframe, frame, cell_id, sym, wqebb_idx, rel_pkt_id, symbol_info.ts, symbol_info.ptp_ts);
#endif
            }
        }
        // if(threadIdx.x == 0)
        // {
        //     auto& pkt_hdr_gpu = packet_ptr->hdr_addr;
        //     printf("prepare_send_doca cell %d DST %02X:%02X:%02X:%02X:%02X:%02X SRC %02X:%02X:%02X:%02X:%02X:%02X \n", cell_id,
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[0],
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[1],
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[2],
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[3],
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[4],
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->dst_addr.addr_bytes[5],
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[0],
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[1],
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[2],
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[3],
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[4],
        //     ((struct oran_ether_hdr*)(pkt_hdr_gpu))->src_addr.addr_bytes[5]);
        // }
        wqe_ptr=doca_gpu_dev_eth_txq_get_wqe_ptr(eth_txq_gpu, wqebb_idx);
        ret_doca = doca_gpu_dev_eth_txq_wqe_prepare_send_empw(eth_txq_gpu,wqe_ptr,wqebb_idx,pkts_in_wqe, rel_pkt_id,(uint64_t)packet_ptr->hdr_addr_tx,packet_ptr->pkt_buff_mkey,packet_size,txq_send_flag);

#ifdef DBG_GPU_COMM
        if (ret_doca != DOCA_SUCCESS) {
            printf("slot %d, subframe %d, frame %d, cell %d, symbol %d, packet_id %d, wqe_new_send returned %d\n",
                    slot, subframe, frame, cell_id, sym, packet_id, ret_doca);
        }
#endif
    }

    // If this is the last packet (and therefor the last WQE), we need to save off the WQEBB index
    // to use in the trigger kernel
    if(enable_gpu_comm_via_cpu)
    {
        if ((last_wqe_idx == pkt_wqe_idx)   &&
            (rel_pkt_id == 0)) {
                this_slot_info->last_wqebb_ctrl_idx[sym] = wqebb_idx;
                h_slot_info->wqebbs_per_cell[sym]        = this_slot_info->gpu_symbol_info[sym].tot_wqebbs + (this_slot_info->gpu_symbol_info[sym].tot_pkts > 0 ? 1 : 0);
                //h_slot_info->sq_db_rec                                = eth_txq_gpu->sq_db_rec; //TODO: Check for the replacement in DOCA 3.2
                h_slot_info->wqe_mask                                  = eth_txq_gpu->wqe_mask;
                uint32_t wqe_idx = wqebb_idx & eth_txq_gpu->wqe_mask;
                h_slot_info->test_wqe[sym] = wqe_idx;
                //h_slot_info->wqe[sym] = *((uint64_t *)(&(((struct mlx5_wqe_eth *)eth_txq_gpu->wqe_addr)[wqe_idx]))); //TODO: Check for the replacement in DOCA 3.2
                //h_slot_info->wqe_addr[sym] = &(((struct mlx5_wqe_eth *)eth_txq_gpu->wqe_addr)[wqe_idx]); //TODO: Check for the replacement in DOCA 3.2
                //h_slot_info->sq_db = eth_txq_gpu->sq_db; //TODO: Check for the replacement in DOCA 3.2
        }

        __syncthreads();
        __threadfence();
        if (threadIdx.x == 0) {
            uint32_t oldBlock = atomicAdd(block_count, 1);

            if (oldBlock == params.cell_params[cell_id].partial_slot_info->syms_with_packets - 1) {
                    const uint32_t wqe_pi = static_cast<uint32_t>(doca_gpu_dev_eth_atomic_read<uint64_t, DOCA_GPUNETIO_ETH_RESOURCE_SHARING_MODE_GPU>(&eth_txq_gpu->wqe_pi));

                    h_slot_info->old_wqe_pi = wqe_pi;
                    uint32_t wqebbs_per_cell = 0;
                    for (int isym = 0; isym < 14; isym++) {
                        wqebbs_per_cell += this_slot_info->gpu_symbol_info[isym].tot_wqebbs + (this_slot_info->gpu_symbol_info[isym].tot_pkts > 0 ? 1 : 0);
                    }
                    
                    // Submit all WQEs for this cell by calling submit_proxy with the final producer index
                    const uint32_t final_wqe_pi = wqe_pi + wqebbs_per_cell;
                    doca_gpu_dev_eth_txq_submit_proxy<DOCA_GPUNETIO_ETH_RESOURCE_SHARING_MODE_GPU, DOCA_GPUNETIO_ETH_SYNC_SCOPE_CTA>(eth_txq_gpu, final_wqe_pi);
                    //printf("gpu_comm_prepare_send_doca: wqe_pi %d wqebbs_per_cell %d final_wqe_pi %d cell %d sym %d\n", wqe_pi, wqebbs_per_cell, final_wqe_pi, cell_id, sym);
                *block_count = 0;
            }
        }
    }
    else
    {
        if ((last_wqe_idx == pkt_wqe_idx)   &&
            (rel_pkt_id == 0)               &&
            (sym == params.cell_params[cell_id].partial_slot_info->last_sym_with_packets)) {
                this_slot_info->last_wqebb_ctrl_idx[0] = wqebb_idx;
        }
    }
}

__global__ void gpu_comm_prepare_send_doca_nonEmpw(PrepareParams params, struct cuphy_pti_activity_stats_t activity_stats)
{
    CuphyPtiRecordStartStopTimeScope scoped_record_start_stop_time(activity_stats);
    doca_error_t ret_doca;
    auto block  = cg::this_thread_block();
    uint32_t wqebb_idx_start = 0;
    uint16_t prbu_buf_len = 0;
    __shared__ UplaneSymbolInfoGpu_t symbol_info;
    int sym                             = blockIdx.y;
    int cell_id                         = blockIdx.x;
    int packet_id;
    doca_gpu_eth_send_flags txq_send_flag = DOCA_GPUNETIO_ETH_SEND_FLAG_NONE;
    uint32_t slot_id_abs = params.subframe_id*2 + params.slot_id;
    bool cqe_gen_en = ((params.payload_info.cqe_trace_cell_mask & (0x1<<cell_id)) && (params.payload_info.cqe_trace_slot_mask & (0x1<<slot_id_abs)));
    struct doca_gpu_dev_eth_txq_wqe *wqe_ptr=NULL;

    if(params.payload_info.enable_dl_cqe_tracing)
    {
        if(cqe_gen_en)
        {
            txq_send_flag=DOCA_GPUNETIO_ETH_SEND_FLAG_NOTIFY;
        }
    }

#ifdef DBG_GPU_COMM
    PartialUplaneSlotInfo_t* this_partial_slot_info    = params.cell_params[cell_id].partial_slot_info;
    uint32_t frame_8b_subframe_4b_slot_6b = this_partial_slot_info->frame_8b_subframe_4b_slot_6b;
    uint8_t slot = frame_8b_subframe_4b_slot_6b & 0x3F;
    uint8_t subframe = (frame_8b_subframe_4b_slot_6b >> 6) & 0xF;
    uint8_t frame = (frame_8b_subframe_4b_slot_6b >> 10) & 0xFF;
#endif

    UplaneSlotInfo_t* this_slot_info    = params.cell_params[cell_id].d_slot_info;
    struct doca_gpu_eth_txq *eth_txq_gpu = (struct doca_gpu_eth_txq *)params.cell_params[cell_id].eth_txq_gpu;
    int prb_size_upl                    = params.cell_params[cell_id].prb_size_upl;

    if (this_slot_info == NULL)
        return;

    // tot_pkts / previous_* / ts sit after packet_info[MAX_PACKETS_PER_SYM].
    // Load the scalar fields first so empty symbols can exit before that copy, and busy
    // symbols only pull the packet_info entries they actually use.
    // previous_* is a prefix over earlier symbols' tot_* (written by pre-prepare);
    // computing it here avoids cross-block atomics on the Dur2 critical path.
    UplaneSymbolInfoGpu_t* gsym = &this_slot_info->gpu_symbol_info[sym];
    if (threadIdx.x == 0) {
        load_symbol_scalars_and_prefix(this_slot_info, sym, symbol_info);
    }
    __syncthreads();

#ifdef DBG_GPU_COMM
    if ((threadIdx.x == 0) && (threadIdx.y == 0)) {
        //printf("slot %d, subframe %d, frame %d, cell %d, symbol %d, tot_pkts %d, previous_pkts %d, prev_waits %d vs %d\n",
        //slot, subframe, frame, cell_id, sym, symbol_info.tot_pkts, symbol_info.previous_pkts, symbol_info.previous_waits, this_slot_info->gpu_symbol_info[sym].previous_waits,
        //this_slot_info->gpu_symbol_info + sym);

        printf("slot %d, subframe %d, frame %d, cell %d, symbol %d\n", slot, subframe, frame, cell_id, sym);
    }
    #endif

    if(symbol_info.tot_pkts == 0)
        return;

    {
        const uint32_t n_pkts = min(symbol_info.tot_pkts, (uint32_t)MAX_PACKETS_PER_SYM);
        cg::memcpy_async(block, symbol_info.packet_info, gsym->packet_info,
                         n_pkts * sizeof(UplaneSymbolPacketInfo_t));
        cg::wait(block);
    }

    wqebb_idx_start=static_cast<uint32_t>(doca_gpu_dev_eth_atomic_read<uint64_t, DOCA_GPUNETIO_ETH_RESOURCE_SHARING_MODE_GPU>(&eth_txq_gpu->wqe_pi));
    wqebb_idx_start += symbol_info.previous_pkts + symbol_info.previous_waits;

#ifdef DBG_GPU_COMM
    if ((threadIdx.x == 0) && (threadIdx.y == 0))
        printf("[gpu_comm_prepare_send_doca_nonEmpw]slot %d, subframe %d, frame %d, cell %d, symbol %d, will continue after wqebb_idx_start %d\n", slot, subframe, frame, cell_id, sym, wqebb_idx_start);
#endif

    // One CTA per symbol/cell, so the first thread needs to set the sending timestamp
    if (threadIdx.x == 0) {
        wqe_ptr=doca_gpu_dev_eth_txq_get_wqe_ptr(eth_txq_gpu, wqebb_idx_start & 0xFFFF);
        ret_doca = doca_gpu_dev_eth_txq_wqe_prepare_wait_time(eth_txq_gpu,wqe_ptr,wqebb_idx_start & 0xFFFF,symbol_info.ts,txq_send_flag);        
        if (ret_doca != DOCA_SUCCESS) {
            printf("Error %d doca gpunetio enqueue wait on time\n", ret_doca);
        }
        if(params.payload_info.enable_dl_cqe_tracing){
            if(cqe_gen_en)
            {
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].time        = symbol_info.ts;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].ptp_time    = symbol_info.ptp_ts;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].frame_id    = params.frame_id;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].subframe_id = params.subframe_id;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].slot_id     = params.slot_id;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].packet_size = 0;
                params.cell_params[cell_id].start_dbg_info[wqebb_idx_start].sym         = sym;
#ifdef DBG_GPU_COMM
                printf("[1] slot %d, subframe %d, frame %d, cell %d, symbol %d, wqebb_idx_start %d, ts %lx ptp_ts %lu\n",
                        slot, subframe, frame, cell_id, sym, wqebb_idx_start, symbol_info.ts, symbol_info.ptp_ts);
#endif
            }
        }
#ifdef DBG_GPU_COMM
        if (ret_doca != DOCA_SUCCESS)
            printf("doca_gpu_device_wait_time_weak_thread returned %d\n", ret_doca);
#endif
    }

    if((sym == params.cell_params[cell_id].partial_slot_info->last_sym_with_packets) && (threadIdx.x == 0))
    {
        if(params.enable_gpu_comm_via_cpu == 1)
            this_slot_info->last_wqebb_ctrl_idx[sym]=wqebb_idx_start+symbol_info.tot_pkts;
        else
            this_slot_info->last_wqebb_ctrl_idx[0]=wqebb_idx_start+symbol_info.tot_pkts;
    }


    // Step over the first WAIT
    wqebb_idx_start++;

#ifdef DBG_GPU_COMM
    if ((threadIdx.x == 0) && (threadIdx.y == 0))
        printf("slot %d, subframe %d, frame %d, cell %d, symbol %d, will start wqe creation for %d packets\n",
                slot, subframe, frame, cell_id, sym, symbol_info.tot_pkts);
#endif

    /* Create the WQEs for each packet */
    int wqe_idx;

    for (packet_id = block.thread_rank(); packet_id < symbol_info.tot_pkts; packet_id += block.size()) {
        UplaneSymbolPacketInfo_t *packet_ptr = &(symbol_info.packet_info[packet_id]);
        prbu_buf_len = packet_ptr->num_prbu * prb_size_upl;
        wqe_idx = (wqebb_idx_start + packet_id) & 0xFFFF;
        wqe_ptr=doca_gpu_dev_eth_txq_get_wqe_ptr(eth_txq_gpu, wqe_idx);
        ret_doca = doca_gpu_dev_eth_txq_wqe_prepare_send(eth_txq_gpu,wqe_ptr,wqe_idx,(uint64_t)packet_ptr->hdr_addr_tx,packet_ptr->pkt_buff_mkey,ORAN_UMSG_IQ_HDR_SIZE + prbu_buf_len,txq_send_flag);        

#ifdef DBG_GPU_COMM
        if (ret_doca != DOCA_SUCCESS) {
            printf("slot %d, subframe %d, frame %d, cell %d, symbol %d, packet_id %d, wqe_new_send returned %d\n",
                    slot, subframe, frame, cell_id, sym, packet_id, ret_doca);
        }
#endif
    }
}


int gpucomm_prepare_send(PrepareParams &params, cudaStream_t cstream)
{
    struct cuphy_pti_activity_stats_t activity_stats;
    cuphy_pti_get_record_activity(activity_stats,CUPHY_PTI_ACTIVITY_PREP);

    CUfunction func;
    if (!params.payload_info.disable_empw) {
        if (params.enable_gpu_comm_via_cpu == 1) {
            func = params.payload_info.enable_dl_cqe_tracing
                ? s_gpu_comm_kernels.prepare_send_cpu_trace
                : s_gpu_comm_kernels.prepare_send_cpu_noTrace;
        } else {
            func = params.payload_info.enable_dl_cqe_tracing
                ? s_gpu_comm_kernels.prepare_send_gpu_trace
                : s_gpu_comm_kernels.prepare_send_gpu_noTrace;
        }
    } else {
        func = s_gpu_comm_kernels.prepare_send_nonEmpw;
    }

    void* args[] = { &params, &activity_stats };
    CUresult cu_res = cuLaunchKernel(func,
        params.num_cells, kPeerSymbolsInfo, 1, 128, 1, 1, 0, cstream, args, nullptr);
    CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
    if (cu_res != CUDA_SUCCESS)
        return -1;
    return 0;
}
__global__ void gpu_comm_trigger_send_doca_cx6(TriggerParams params, const uint32_t ncells, uint32_t *wait_flag, const uint32_t wait_val,struct cuphy_pti_activity_stats_t activity_stats)
{
    CuphyPtiRecordStartStopTimeScope scoped_record_start_stop_time(activity_stats);

    doca_gpu_dev_eth_txq_update_dbr(params.cell_params[threadIdx.x].eth_txq_gpu,params.cell_params[threadIdx.x].d_slot_info->last_wqebb_ctrl_idx[0]);
    // Assuming less than 32 cells
    __syncwarp();

    if (threadIdx.x == 0) {
        while(DOCA_GPUNETIO_VOLATILE(*wait_flag) != wait_val);
        for (int i = 0; i < blockDim.x; i++)
            doca_gpu_dev_eth_txq_ring_db(params.cell_params[i].eth_txq_gpu,params.cell_params[i].d_slot_info->last_wqebb_ctrl_idx[0]); 
            // doca_gpu_device_send_trigger_thread_cx6(params.cell_params[i].txq_info_gpu);
    }
}

__global__ void gpu_comm_trigger_send_doca_cx7(TriggerParams params, const uint32_t ncells, uint32_t *wait_flag, const uint32_t wait_val, struct cuphy_pti_activity_stats_t activity_stats)
{
    CuphyPtiRecordStartStopTimeScope scoped_record_start_stop_time(activity_stats);

    //printf("gpu_comm_trigger_send_doca_cx7 threadIdx.x %d params.cell_params[i].d_slot_info->last_wqebb_ctrl_idx[0] %d\n", threadIdx.x, params.cell_params[threadIdx.x].d_slot_info->last_wqebb_ctrl_idx[0]);
    uint32_t wqebbs_per_cell;
    wqebbs_per_cell = params.cell_params[threadIdx.x].d_slot_info->gpu_symbol_info[SLOT_NUM_SYMS -1].previous_wqebbs +
                    params.cell_params[threadIdx.x].d_slot_info->gpu_symbol_info[SLOT_NUM_SYMS-1].tot_wqebbs +
                    params.cell_params[threadIdx.x].d_slot_info->gpu_symbol_info[SLOT_NUM_SYMS-1].previous_waits +
                    (params.cell_params[threadIdx.x].d_slot_info->gpu_symbol_info[SLOT_NUM_SYMS-1].tot_pkts > 0 ? 1 : 0);
    doca_gpu_dev_eth_txq_update_dbr(params.cell_params[threadIdx.x].eth_txq_gpu,wqebbs_per_cell);
    doca_gpu_dev_eth_atomic_add<uint64_t, DOCA_GPUNETIO_ETH_RESOURCE_SHARING_MODE_GPU>(&params.cell_params[threadIdx.x].eth_txq_gpu->wqe_pi, wqebbs_per_cell);

    // Assuming less than 32 cells
    if (wait_flag && threadIdx.x == 0)
        while(DOCA_GPUNETIO_VOLATILE(*wait_flag) != wait_val);
    __syncwarp();

#ifdef __aarch64__
    // Temporary workaround for https://redmine.mellanox.com/issues/3638896
    if (threadIdx.x == 0) {
        while(DOCA_GPUNETIO_VOLATILE(*wait_flag) != wait_val);
        for (int i = 0; i < blockDim.x; i++)
            doca_gpu_dev_eth_txq_ring_db(params.cell_params[i].eth_txq_gpu,params.cell_params[i].eth_txq_gpu->wqe_pi); 
            // doca_gpu_device_send_trigger_thread_cx6(params.cell_params[i].txq_info_gpu);
    }
#else
    doca_gpu_dev_eth_txq_ring_db(params.cell_params[threadIdx.x].eth_txq_gpu,params.cell_params[threadIdx.x].eth_txq_gpu->wqe_pi);
#endif
}

__global__ void gpu_comm_trigger_send_doca_nonEmpw_cx7(TriggerParams params, const uint32_t ncells, uint32_t *wait_flag, const uint32_t wait_val, struct cuphy_pti_activity_stats_t activity_stats)
{
    CuphyPtiRecordStartStopTimeScope scoped_record_start_stop_time(activity_stats);
    uint32_t wqebbs_per_cell;
    wqebbs_per_cell = params.cell_params[threadIdx.x].d_slot_info->gpu_symbol_info[SLOT_NUM_SYMS -1].previous_pkts +
                    params.cell_params[threadIdx.x].d_slot_info->gpu_symbol_info[SLOT_NUM_SYMS-1].tot_pkts +
                    params.cell_params[threadIdx.x].d_slot_info->gpu_symbol_info[SLOT_NUM_SYMS-1].previous_waits +
                    (params.cell_params[threadIdx.x].d_slot_info->gpu_symbol_info[SLOT_NUM_SYMS-1].tot_pkts > 0 ? 1 : 0);    
    doca_gpu_dev_eth_txq_update_dbr(params.cell_params[threadIdx.x].eth_txq_gpu,wqebbs_per_cell);
    doca_gpu_dev_eth_atomic_add<uint64_t, DOCA_GPUNETIO_ETH_RESOURCE_SHARING_MODE_GPU>(&params.cell_params[threadIdx.x].eth_txq_gpu->wqe_pi, wqebbs_per_cell);
    // Assuming less than 32 cells

    if (wait_flag && threadIdx.x == 0)
        while(DOCA_GPUNETIO_VOLATILE(*wait_flag) != wait_val);
    __syncwarp();

#ifdef __aarch64__
    // Temporary workaround for https://redmine.mellanox.com/issues/3638896
    if (threadIdx.x == 0) {
        while(DOCA_GPUNETIO_VOLATILE(*wait_flag) != wait_val);
        for (int i = 0; i < blockDim.x; i++)
            doca_gpu_dev_eth_txq_ring_db(params.cell_params[i].eth_txq_gpu,params.cell_params[i].d_slot_info->last_wqebb_ctrl_idx[0]);
            // doca_gpu_device_send_trigger_thread_cx6(params.cell_params[i].txq_info_gpu);
    }
#else
    doca_gpu_dev_eth_txq_ring_db(params.cell_params[threadIdx.x].eth_txq_gpu,params.cell_params[threadIdx.x].d_slot_info->last_wqebb_ctrl_idx[0]);
#endif
}


int gpucomm_trigger_send(TriggerParams &params, cudaStream_t cstream, bool cx6)
{
    struct cuphy_pti_activity_stats_t activity_stats;
    cuphy_pti_get_record_activity(activity_stats,CUPHY_PTI_ACTIVITY_TRIGGER);

    CUfunction func;
    if (cx6)
        func = s_gpu_comm_kernels.trigger_send_cx6;
    else if (!params.disable_empw)
        func = s_gpu_comm_kernels.trigger_send_cx7;
    else
        func = s_gpu_comm_kernels.trigger_send_nonEmpw_cx7;

    uint32_t num_cells_arg = params.num_cells;
    uint32_t* ready_flag_arg = params.ready_flag;
    uint32_t wait_val_arg = params.wait_val;
    void* args[] = { &params, &num_cells_arg, &ready_flag_arg, &wait_val_arg, &activity_stats };
    CUresult cu_res = cuLaunchKernel(func,
        1, 1, 1, params.num_cells, 1, 1, 0, cstream, args, nullptr);
    CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
    if (cu_res != CUDA_SUCCESS)
        return -1;
    return 0;
}

#if GPU_COMM_USE_GRAPH

namespace {
CUresult addGraphNodeHelper(CUgraphNode* phGraphNode, CUgraph hGraph,
                             const CUgraphNode* dependencies, size_t numDependencies,
                             CUgraphNodeParams* nodeParams)
{
#if CUDA_VERSION >= 13000
    return cuGraphAddNode(phGraphNode, hGraph, dependencies, nullptr /* edge data */,
                          numDependencies, nodeParams);
#else
    return cuGraphAddNode(phGraphNode, hGraph, dependencies, numDependencies, nodeParams);
#endif
}
} // namespace

void GpuComm::build_send_prepare_graph()
{
    // Placeholder event used for all event record/wait nodes at construction time.
    // Real event handles are injected per-call via cuGraphExecNodeSetParams.
    // Pre-record so it is already in a signaled state before the first graph launch;
    // this allows it to serve as an immediate-resolve fallback for event wait nodes.
    CUDA_DRIVER_CHECK_NON_FATAL(cuEventCreate(&graph_placeholder_evt_, CU_EVENT_DEFAULT));
    CUDA_DRIVER_CHECK_NON_FATAL(cuEventRecord(graph_placeholder_evt_, cstream_));

    // Select pre-prepare kernel variant once at init (flag is stable).
    send_prepare_.pre_prepare_func =
        (getNic()->get_fronthaul()->get_info().enable_gpu_comm_via_cpu == 1)
        ? s_gpu_comm_kernels.pre_prepare_send_cpu
        : s_gpu_comm_kernels.pre_prepare_send_gpu;

    // Select prepare kernel variant once at init (all flags are stable).
    const auto& fh_info = getNic()->get_fronthaul()->get_info();
    if (fh_info.disable_empw) {
        send_prepare_.prepare_func = s_gpu_comm_kernels.prepare_send_nonEmpw;
    } else if (fh_info.enable_gpu_comm_via_cpu) {
        send_prepare_.prepare_func = fh_info.enable_dl_cqe_tracing
            ? s_gpu_comm_kernels.prepare_send_cpu_trace
            : s_gpu_comm_kernels.prepare_send_cpu_noTrace;
    } else {
        send_prepare_.prepare_func = fh_info.enable_dl_cqe_tracing
            ? s_gpu_comm_kernels.prepare_send_gpu_trace
            : s_gpu_comm_kernels.prepare_send_gpu_noTrace;
    }

    CUDA_DRIVER_CHECK_NON_FATAL(cuGraphCreate(&send_prepare_.graph, 0));

    CUDA_DRIVER_CHECK_NON_FATAL(cuCtxGetCurrent(&gpucomm_ctx_));
    const CUcontext gpucomm_ctx = gpucomm_ctx_;

    // ---- Node 1: comm_start_evt record (no dependencies) ----
    {
        auto p = make_event_record_node_params(graph_placeholder_evt_, gpucomm_ctx);
        CUDA_DRIVER_CHECK_NON_FATAL(addGraphNodeHelper(&send_prepare_.comm_start_evt_node, send_prepare_.graph,
                                                       nullptr, 0, &p));
    }

    // ---- Node 2: memset_kernel (depends on comm_start_evt record) ----
    {
        CleanupParams placeholder_cleanup{};
        void* memset_args[] = { &placeholder_cleanup };
        auto p = make_kernel_node_params(s_gpu_comm_kernels.memset_kernel,
                                          1, 1, 1,  1024, 1, 1,  0,  memset_args);
        CUDA_DRIVER_CHECK_NON_FATAL(addGraphNodeHelper(&send_prepare_.memset_kernel_node, send_prepare_.graph,
                                                       &send_prepare_.comm_start_evt_node, 1, &p));
    }

    // ---- Node 3: comm_copy_evt record (depends on memset_kernel node) ----
    {
        auto p = make_event_record_node_params(graph_placeholder_evt_, gpucomm_ctx);
        CUDA_DRIVER_CHECK_NON_FATAL(addGraphNodeHelper(&send_prepare_.comm_copy_evt_node, send_prepare_.graph,
                                                       &send_prepare_.memset_kernel_node, 1, &p));
    }

    // ---- Node 4: pre_prepare_kernel (follows comm_copy_evt; stream order) ----
    {
        PrepareParams placeholder_prepare{};
        struct cuphy_pti_activity_stats_t placeholder_stats{};
        void* pre_prep_args[] = { &placeholder_prepare, &placeholder_stats };
        auto p = make_kernel_node_params(send_prepare_.pre_prepare_func,
                                          1, kPeerSymbolsInfo, 1,  128, 1, 1,  0,  pre_prep_args);
        CUDA_DRIVER_CHECK_NON_FATAL(addGraphNodeHelper(&send_prepare_.pre_prepare_kernel_node, send_prepare_.graph,
                                                       &send_prepare_.comm_copy_evt_node, 1, &p));
    }

    // ---- Node 5: comm_preprep_stop_evt record (depends on pre_prepare_kernel) ----
    {
        auto p = make_event_record_node_params(graph_placeholder_evt_, gpucomm_ctx);
        CUDA_DRIVER_CHECK_NON_FATAL(addGraphNodeHelper(&send_prepare_.preprep_stop_evt_node, send_prepare_.graph,
                                                       &send_prepare_.pre_prepare_kernel_node, 1, &p));
    }

    // ---- Node 6: prepare_kernel (depends on preprep_stop_event, matching stream order) ----
    {
        PrepareParams placeholder_prepare{};
        struct cuphy_pti_activity_stats_t placeholder_stats{};
        void* prep_args[] = { &placeholder_prepare, &placeholder_stats };
        auto p = make_kernel_node_params(send_prepare_.prepare_func,
                                          1, kPeerSymbolsInfo, 1,  128, 1, 1,  0,  prep_args);
        CUDA_DRIVER_CHECK_NON_FATAL(addGraphNodeHelper(&send_prepare_.prepare_kernel_node, send_prepare_.graph,
                                                       &send_prepare_.preprep_stop_evt_node, 1, &p));
    }

    // ---- Node 7: comm_stop_evt record (depends on prepare_kernel) ----
    {
        auto p = make_event_record_node_params(graph_placeholder_evt_, gpucomm_ctx);
        CUDA_DRIVER_CHECK_NON_FATAL(addGraphNodeHelper(&send_prepare_.comm_stop_evt_node, send_prepare_.graph,
                                                       &send_prepare_.prepare_kernel_node, 1, &p));
    }

    CUDA_DRIVER_CHECK_NON_FATAL(cuGraphInstantiate(&send_prepare_.graph_exec, send_prepare_.graph, 0));
}

void GpuComm::build_send_trigger_graph()
{
    const auto& fh_info = getNic()->get_fronthaul()->get_info();

    // Only create and instantiate the send_trigger graph if there's not gpu_comm via cpu.
    if(fh_info.enable_gpu_comm_via_cpu == 0) {

        // Select trigger kernel variant once at init (cx6 and disable_empw are stable).
        if (getNic()->is_cx6()) {
            send_trigger_.trigger_func = s_gpu_comm_kernels.trigger_send_cx6;
        } else if (!fh_info.disable_empw) {
            send_trigger_.trigger_func = s_gpu_comm_kernels.trigger_send_cx7;
        } else {
            send_trigger_.trigger_func = s_gpu_comm_kernels.trigger_send_nonEmpw_cx7;
        }

        CUDA_DRIVER_CHECK_NON_FATAL(cuGraphCreate(&send_trigger_.graph, 0));

        const CUcontext gpucomm_ctx = gpucomm_ctx_;

        // Create a pre-signaled placeholder in the DL CUDA context for the WAIT_EVENT node.
        // cuGraphExecNodeSetParams requires the replacement event to be in the same context
        // as the event used at node-creation time.  compression_stop_evt lives in the DL ctx,
        // so send_trigger_.compr_placeholder_evt must also be in the DL ctx.
        // The context switch is one-time init only; all other graph objects stay in gpu-comm ctx.
        {
            const CUcontext dl_ctx = fh_info.dl_cuda_ctx;
            CUcontext prev_ctx{};
            CUDA_DRIVER_CHECK_NON_FATAL(cuCtxGetCurrent(&prev_ctx));
            CUDA_DRIVER_CHECK_NON_FATAL(cuCtxSetCurrent(dl_ctx));
            CUDA_DRIVER_CHECK_NON_FATAL(cuEventCreate(&send_trigger_.compr_placeholder_evt, CU_EVENT_DEFAULT));
            // Pre-signal via a temporary stream so it resolves immediately on first graph launch.
            CUstream tmp_stream{};
            CUDA_DRIVER_CHECK_NON_FATAL(cuStreamCreate(&tmp_stream, CU_STREAM_NON_BLOCKING));
            CUDA_DRIVER_CHECK_NON_FATAL(cuEventRecord(send_trigger_.compr_placeholder_evt, tmp_stream));
            CUDA_DRIVER_CHECK_NON_FATAL(cuStreamSynchronize(tmp_stream));
            CUDA_DRIVER_CHECK_NON_FATAL(cuStreamDestroy(tmp_stream));
            CUDA_DRIVER_CHECK_NON_FATAL(cuCtxSetCurrent(prev_ctx));
        }

        // ---- Node 1: compression_stop_wait (event wait, no in-graph dependency; ordering
        //      vs. send_prepare_graph is provided by both graphs launching on cstream_) ----
        {
            auto p = make_event_wait_node_params(send_trigger_.compr_placeholder_evt);
            CUDA_DRIVER_CHECK_NON_FATAL(addGraphNodeHelper(&send_trigger_.compression_stop_wait_node, send_trigger_.graph,
                                                           nullptr, 0, &p));
        }

        // ---- Node 2: trigger_kernel (depends on compression_stop_wait) ----
        {
            TriggerParams placeholder_trigger{};
            struct cuphy_pti_activity_stats_t placeholder_stats{};
            uint32_t placeholder_num_cells   = 1;
            uint32_t* placeholder_ready_flag = nullptr;
            uint32_t placeholder_wait_val    = 0;
            void* trig_args[] = { &placeholder_trigger, &placeholder_num_cells,
                                  &placeholder_ready_flag, &placeholder_wait_val,
                                  &placeholder_stats };
            auto p = make_kernel_node_params(send_trigger_.trigger_func,
                                              1, 1, 1,  1, 1, 1,  0,  trig_args);
            CUDA_DRIVER_CHECK_NON_FATAL(addGraphNodeHelper(&send_trigger_.trigger_kernel_node, send_trigger_.graph,
                                                           &send_trigger_.compression_stop_wait_node, 1, &p));
        }

        // ---- Node 3: trigger_end_event record (depends on trigger_kernel) ----
#if CUDA_VERSION < 13040
        if(!m_use_green_ctx_)
#endif
        {
            auto p = make_event_record_node_params(graph_placeholder_evt_, gpucomm_ctx);
            CUDA_DRIVER_CHECK_NON_FATAL(addGraphNodeHelper(&send_trigger_.trigger_end_evt_node, send_trigger_.graph,
                                                           &send_trigger_.trigger_kernel_node, 1, &p));
        }

        CUDA_DRIVER_CHECK_NON_FATAL(cuGraphInstantiate(&send_trigger_.graph_exec, send_trigger_.graph, 0));
    }
}

// Node-update failures are tracked and abort the launch below; see all_nodes_updated.
int GpuComm::send_prepare_graph_update_and_launch(
    int            num_cells,
    size_t         max_buffer_size,
    CleanupParams& cleanup,
    PrepareParams& prepare,
    const PreparePRBInfo& prb_info)
{
    bool all_nodes_updated = true;

    // --- Memset kernel node ---
    {
        constexpr unsigned int kNumThreads = 1024;
        const unsigned int blocks = static_cast<unsigned int>(
            (max_buffer_size + sizeof(uint4) * kNumThreads - 1) / (sizeof(uint4) * kNumThreads));
        void* args[] = { &cleanup };
        auto p = make_kernel_node_params(s_gpu_comm_kernels.memset_kernel,
                                          blocks, static_cast<unsigned int>(num_cells), 1,
                                          kNumThreads, 1, 1,  0,  args);
        MemtraceDisableScope md;
        CUresult cu_res = cuGraphExecNodeSetParams(send_prepare_.graph_exec, send_prepare_.memset_kernel_node, &p);
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        all_nodes_updated &= (cu_res == CUDA_SUCCESS);
    }

    // --- comm_start_evt record node ---
    // cuGraphNodeSetEnabled does not support event record nodes; use placeholder fallback event if !enable_prepare_tracing.
    // Because enable_prepare_tracing is fixed during execution (YAML-configurable), and the graph node
    // is already bound to the graph_placeholder_evt_ fallback during graph creation, skip node update if !enable_prepare_tracing
    if (prb_info.enable_prepare_tracing)
    {
        auto p = make_event_record_node_params(prb_info.comm_start_evt, gpucomm_ctx_);
        MemtraceDisableScope md;
        CUresult cu_res = cuGraphExecNodeSetParams(send_prepare_.graph_exec, send_prepare_.comm_start_evt_node, &p);
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        all_nodes_updated &= (cu_res == CUDA_SUCCESS);
    }

    // --- comm_copy_evt record node ---
    // Similar to comm_start_evt record node: only update node if enable_prepare_tracing set; otherwise, use fallback event set
    // during graph creation
    if (prb_info.enable_prepare_tracing)
    {
        auto p = make_event_record_node_params(prb_info.comm_copy_evt, gpucomm_ctx_);
        MemtraceDisableScope md;
        CUresult cu_res = cuGraphExecNodeSetParams(send_prepare_.graph_exec, send_prepare_.comm_copy_evt_node, &p);
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        all_nodes_updated &= (cu_res == CUDA_SUCCESS);
    }

    // --- Pre-prepare kernel node ---
    {
        struct cuphy_pti_activity_stats_t activity_stats;
        cuphy_pti_get_record_activity(activity_stats, CUPHY_PTI_ACTIVITY_PREPREP);
        void* args[] = { &prepare, &activity_stats };
        auto p = make_kernel_node_params(send_prepare_.pre_prepare_func,
                                          static_cast<unsigned int>(prepare.num_cells), kPeerSymbolsInfo, 1,
                                          128, 1, 1,  0,  args);
        MemtraceDisableScope md;
        CUresult cu_res = cuGraphExecNodeSetParams(send_prepare_.graph_exec, send_prepare_.pre_prepare_kernel_node, &p);
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        all_nodes_updated &= (cu_res == CUDA_SUCCESS);
    }

    // --- comm_preprep_stop_evt record node ---
    {
        auto p = make_event_record_node_params(prb_info.comm_preprep_stop_evt ? prb_info.comm_preprep_stop_evt : graph_placeholder_evt_,
                                               gpucomm_ctx_);
        MemtraceDisableScope md;
        CUresult cu_res = cuGraphExecNodeSetParams(send_prepare_.graph_exec, send_prepare_.preprep_stop_evt_node, &p);
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        all_nodes_updated &= (cu_res == CUDA_SUCCESS);
    }

    // --- prepare kernel node ---
    {
        struct cuphy_pti_activity_stats_t activity_stats;
        cuphy_pti_get_record_activity(activity_stats, CUPHY_PTI_ACTIVITY_PREP);
        void* args[] = { &prepare, &activity_stats };
        auto p = make_kernel_node_params(send_prepare_.prepare_func,
                                          static_cast<unsigned int>(prepare.num_cells), kPeerSymbolsInfo, 1,
                                          128, 1, 1,  0,  args);
        MemtraceDisableScope md;
        CUresult cu_res = cuGraphExecNodeSetParams(send_prepare_.graph_exec, send_prepare_.prepare_kernel_node, &p);
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        all_nodes_updated &= (cu_res == CUDA_SUCCESS);
    }

    // --- comm_stop_evt record node ---
    {
        auto p = make_event_record_node_params(prb_info.comm_stop_evt ? prb_info.comm_stop_evt : graph_placeholder_evt_,
                                               gpucomm_ctx_);
        MemtraceDisableScope md;
        CUresult cu_res = cuGraphExecNodeSetParams(send_prepare_.graph_exec, send_prepare_.comm_stop_evt_node, &p);
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        all_nodes_updated &= (cu_res == CUDA_SUCCESS);
    }

    if(!all_nodes_updated)
    {
        NVLOGE_FMT(TAG, AERIAL_CUDA_KERNEL_EVENT, "GpuComm send_prepare graph node update failed; skipping launch");
        return -1;
    }

    {
    MemtraceDisableScope md;
    CUresult cu_res = cuGraphLaunch(send_prepare_.graph_exec, cstream_);
    if(cu_res != CUDA_SUCCESS)
    {
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        return -1;
    }
    }
    return 0;
}

int GpuComm::send_trigger_graph_update_and_launch(
    TriggerParams& trigger,
    const PreparePRBInfo& prb_info)
{
    if (!send_trigger_.graph_exec) {

        const auto& fh_info = getNic()->get_fronthaul()->get_info();
        if(fh_info.enable_gpu_comm_via_cpu != 0)
        {
            // No trigger graph; calling this function is a no-op
            return 0;
        } else
        {
            // Could be NVLOGF too
            NVLOGE_FMT(TAG, AERIAL_CUDA_KERNEL_EVENT, "GpuComm send_trigger graph executable nullptr in gpu-comm mode; skipping update and launch");
            return -1;
        }
    }

    bool all_nodes_updated = true;

    // --- compression_stop_wait node ---
    {
        auto p = make_event_wait_node_params(prb_info.compression_stop_evt ? prb_info.compression_stop_evt : send_trigger_.compr_placeholder_evt);
        MemtraceDisableScope md;
        CUresult cu_res = cuGraphExecNodeSetParams(send_trigger_.graph_exec, send_trigger_.compression_stop_wait_node, &p);
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        all_nodes_updated &= (cu_res == CUDA_SUCCESS);
    }
    // --- trigger kernel node ---
    {
        struct cuphy_pti_activity_stats_t activity_stats;
        cuphy_pti_get_record_activity(activity_stats, CUPHY_PTI_ACTIVITY_TRIGGER);
        uint32_t num_cells_arg   = trigger.num_cells;
        uint32_t* ready_flag_arg = trigger.ready_flag;
        uint32_t wait_val_arg    = trigger.wait_val;
        void* args[] = { &trigger, &num_cells_arg, &ready_flag_arg, &wait_val_arg, &activity_stats };
        auto p = make_kernel_node_params(send_trigger_.trigger_func,
                                          1, 1, 1,
                                          static_cast<unsigned int>(trigger.num_cells), 1, 1,  0,  args);
        MemtraceDisableScope md;
        CUresult cu_res = cuGraphExecNodeSetParams(send_trigger_.graph_exec, send_trigger_.trigger_kernel_node, &p);
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        all_nodes_updated &= (cu_res == CUDA_SUCCESS);
    }
    // --- trigger_end event record node ---
#if CUDA_VERSION < 13040
    if(!m_use_green_ctx_)
#endif
    {
        auto p = make_event_record_node_params(prb_info.trigger_end_evt ? prb_info.trigger_end_evt : graph_placeholder_evt_,
                                               gpucomm_ctx_);
        MemtraceDisableScope md;
        CUresult cu_res = cuGraphExecNodeSetParams(send_trigger_.graph_exec, send_trigger_.trigger_end_evt_node, &p);
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        all_nodes_updated &= (cu_res == CUDA_SUCCESS);
    }

    if(!all_nodes_updated)
    {
        NVLOGE_FMT(TAG, AERIAL_CUDA_KERNEL_EVENT, "GpuComm send_trigger graph node update failed; skipping launch");
        return -1;
    }

    {
    MemtraceDisableScope md;
    CUresult cu_res = cuGraphLaunch(send_trigger_.graph_exec, cstream_);
    if(cu_res != CUDA_SUCCESS)
    {
        CUDA_DRIVER_CHECK_NON_FATAL(cu_res);
        return -1;
    }
    }
    return 0;
}

#endif // GPU_COMM_USE_GRAPH


[[nodiscard]] bool resolve_gpu_comm_kernels()
{
    bool ok = true;
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.warmup,                 reinterpret_cast<const void*>(warmup),                                      "warmup");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.memset_kernel,           reinterpret_cast<const void*>(memset_kernel),                                "memset_kernel");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.packet_memcpy_kernel,    reinterpret_cast<const void*>(packet_memcpy_kernel),                         "packet_memcpy_kernel");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.pre_prepare_send_cpu,    reinterpret_cast<const void*>(gpu_comm_pre_prepare_send_doca<true>),          "gpu_comm_pre_prepare_send_doca<true>");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.pre_prepare_send_gpu,    reinterpret_cast<const void*>(gpu_comm_pre_prepare_send_doca<false>),         "gpu_comm_pre_prepare_send_doca<false>");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.prepare_send_gpu_noTrace,reinterpret_cast<const void*>(gpu_comm_prepare_send_doca<false, false>),      "gpu_comm_prepare_send_doca<false,false>");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.prepare_send_gpu_trace,  reinterpret_cast<const void*>(gpu_comm_prepare_send_doca<false, true>),       "gpu_comm_prepare_send_doca<false,true>");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.prepare_send_cpu_noTrace,reinterpret_cast<const void*>(gpu_comm_prepare_send_doca<true, false>),       "gpu_comm_prepare_send_doca<true,false>");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.prepare_send_cpu_trace,  reinterpret_cast<const void*>(gpu_comm_prepare_send_doca<true, true>),        "gpu_comm_prepare_send_doca<true,true>");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.prepare_send_nonEmpw,    reinterpret_cast<const void*>(gpu_comm_prepare_send_doca_nonEmpw),            "gpu_comm_prepare_send_doca_nonEmpw");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.trigger_send_cx6,        reinterpret_cast<const void*>(gpu_comm_trigger_send_doca_cx6),                "gpu_comm_trigger_send_doca_cx6");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.trigger_send_cx7,        reinterpret_cast<const void*>(gpu_comm_trigger_send_doca_cx7),                "gpu_comm_trigger_send_doca_cx7");
    ok &= resolve_kernel_func<TAG>(&s_gpu_comm_kernels.trigger_send_nonEmpw_cx7,reinterpret_cast<const void*>(gpu_comm_trigger_send_doca_nonEmpw_cx7),       "gpu_comm_trigger_send_doca_nonEmpw_cx7");
    return ok;
}


} // namespace aerial_fh

