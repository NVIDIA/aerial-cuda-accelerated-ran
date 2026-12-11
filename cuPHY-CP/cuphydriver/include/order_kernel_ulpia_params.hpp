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

#ifndef ORDER_KERNEL_ULPIA_PARAMS_H
#define ORDER_KERNEL_ULPIA_PARAMS_H

#include <cstdint>
#include <type_traits>
#include <doca_gpunetio.h>
#include "aerial-fh-driver/doca_structs.hpp"
// constant.hpp may pull in gpudevice.hpp which defines TAG — save and restore
#pragma push_macro("TAG")
#undef TAG
#include "constant.hpp"
#pragma pop_macro("TAG")
#include "ulpia_st9_rx.hpp"

/// Layer extent the ULPI-A equalized IQ buffer is allocated with, and therefore the exclusive
/// upper bound on the layer index the kernel may write at. Must equal MAX_ULPI_LAYERS in
/// ulpi_profile.hpp; static_assert'd in cell.cpp, which allocates the buffer and sees both.
/// Declared here rather than included from ulpi_profile.hpp so the device TU does not pull in
/// <optional> and the profile parsing types.
inline constexpr uint32_t ORDER_KERNEL_ULPIA_MAX_LAYERS = 8;

struct ulpia_st10_ue_meas;  // ulpia_st10_rx.hpp

/// Section Type 9 and 10 messages that the ULPI-A order kernel counted for one cell. Trivial,
/// because assume_cast maps it onto device memory; value-initialize it ({}) on the host.
struct ulpia_cplane_rx_counts final
{
    uint32_t st9;   ///< Section Type 9 (post-equalization SINR) messages
    uint32_t st10;  ///< Section Type 10 (RRM measurement) messages
    uint32_t st9_prbs;  ///< Unique (layer, PRB) pairs that the slot's ST9 wrote to 1/Ree; 0 in the carry
    uint32_t st10_ues;  ///< Unique UEs whose ST10 the slot decoded; 0 in the carry
};

/// ST9 and ST10 decode inputs of one cell for one slot. A null reeinv means the cell does not
/// decode ST9: its 1/Ree keeps the seed and the exit gate does not wait for ST9. Without
/// st10_decode the exit gate does not wait for ST10.
struct ulpia_cplane_slot_inputs final
{
    float*   reeinv{};             ///< The slot's 1/Ree tensor (pTReeInv_ULPIA)
    uint32_t n_layers{};           ///< Layer extent of the tensor this slot
    uint32_t n_dmrs_syms{};        ///< DMRS-position extent (NH) of the tensor this slot
    uint32_t expected_prbs{};      ///< Unique (layer, PRB) pairs that complete the slot's ST9
    float    sinr_scale{};         ///< 10^(ref/10): converts a sinrValue to linear SINR
    uint16_t carrier_num_prb{};    ///< The cell's uplink PRBs: what numPrbu = 0 stands for
    bool     st10_decode{};        ///< The cell decodes ST10 into the order entity's per-UE records
    uint32_t expected_st10_ues{};  ///< UEs (PUSCH PDUs) of the cell this slot: one ST10 each
    uint8_t  ueid_layer_bits{};    ///< L, resolved from the profile: ueId >> L is the UE's record index
    uint32_t        n_noise_ranges{};                        ///< UE groups in noise_ranges; 0: no post-EQ noise for the cell
    ulpia_st9_range noise_ranges[ULPIA_NOISE_MAX_RANGES]{};  ///< The cell's UE groups: the kernel sums their ST9 1/Ree into a noise value
};
static_assert(std::is_trivial_v<ulpia_cplane_rx_counts>, "ulpia_cplane_rx_counts lives in device and pinned memory");

/**
 * @brief Configuration parameters for GPU-based ULPI-A PUSCH packet ordering kernel (Phase 1)
 *
 * Handles equalized uplink layer IQ from a dedicated ULPI GPUDirect RXQ. The O-RU's Section Type
 * 9 and 10 messages in the same RXQ are counted and skipped.
 * One kernel instance per cell; exit fires when all expected U-Plane PRBs are ordered.
 */
struct orderKernelConfigParamsUlpia final {
    struct doca_gpu_eth_rxq *rxq_info_gpu[UL_MAX_CELLS_PER_SLOT];
    struct doca_gpu_semaphore_gpu *sem_gpu[UL_MAX_CELLS_PER_SLOT];
    struct aerial_fh_gpu_semaphore_gpu *sem_gpu_aerial_fh[UL_MAX_CELLS_PER_SLOT];
    uint16_t              sem_order_num[UL_MAX_CELLS_PER_SLOT];
    int                   cell_id[UL_MAX_CELLS_PER_SLOT];
    int                   comp_meth[UL_MAX_CELLS_PER_SLOT];
    int                   bit_width[UL_MAX_CELLS_PER_SLOT];
    int                   ru_type[UL_MAX_CELLS_PER_SLOT];
    bool                  cell_health[UL_MAX_CELLS_PER_SLOT];
    float                 beta[UL_MAX_CELLS_PER_SLOT];
    uint64_t              slot_start[UL_MAX_CELLS_PER_SLOT];
    uint64_t              ta4_min_ns_ulpia[UL_MAX_CELLS_PER_SLOT];
    uint64_t              ta4_max_ns_ulpia[UL_MAX_CELLS_PER_SLOT];
    uint64_t              slot_duration[UL_MAX_CELLS_PER_SLOT];
    uint32_t              timeout_no_pkt_ns[UL_MAX_CELLS_PER_SLOT];
    uint32_t              timeout_first_pkt_ns[UL_MAX_CELLS_PER_SLOT];
    uint32_t              max_rx_pkts;
    uint32_t              timeout_log_interval_ns;
    uint8_t               timeout_log_enable;
    uint8_t               frameId;
    uint8_t               subframeId;
    uint8_t               slotId;

    int                   ulpia_eAxC_num[UL_MAX_CELLS_PER_SLOT];
    uint16_t*             ulpia_eAxC_map[UL_MAX_CELLS_PER_SLOT];
    uint8_t*              ulpia_buffer[UL_MAX_CELLS_PER_SLOT];
    int                   ulpia_prb_x_slot[UL_MAX_CELLS_PER_SLOT];
    uint32_t              ulpia_prb_stride[UL_MAX_CELLS_PER_SLOT];
    uint32_t              expected_uplane_prbs[UL_MAX_CELLS_PER_SLOT];

    uint32_t*             start_cuphy_d[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             order_kernel_exit_cond_d[UL_MAX_CELLS_PER_SLOT];
    int*                  barrier_flag;

    uint32_t*             early_rx_packets[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             on_time_rx_packets[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             late_rx_packets[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             next_slot_early_rx_packets[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             next_slot_on_time_rx_packets[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             next_slot_late_rx_packets[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             rx_packets_count[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             rx_bytes_count[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             rx_packets_dropped_count[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             next_slot_rx_packets_count[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             next_slot_rx_bytes_count[UL_MAX_CELLS_PER_SLOT];
    uint64_t*             rx_packets_ts_earliest[UL_MAX_CELLS_PER_SLOT];
    uint64_t*             rx_packets_ts_latest[UL_MAX_CELLS_PER_SLOT];
    uint64_t*             next_slot_rx_packets_ts[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             last_sem_idx_rx_h[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             last_sem_idx_order_h[UL_MAX_CELLS_PER_SLOT];
    uint64_t*             order_kernel_last_timeout_error_time[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             next_slot_num_prb_ch1[UL_MAX_CELLS_PER_SLOT];
    ulpia_cplane_rx_counts* cplane_rx_counts[UL_MAX_CELLS_PER_SLOT]{};            ///< Out: ST9/ST10 messages of this slot (per order entity)
    ulpia_cplane_rx_counts* next_slot_cplane_rx_counts[UL_MAX_CELLS_PER_SLOT]{};  ///< In/out, cell-owned: ST9/ST10 of a later slot that a kernel received; the next kernel starts from them
    float*                reeinv_ulpia[UL_MAX_CELLS_PER_SLOT]{};          ///< 1/Ree tensor that ST9 writes; nullptr: the cell does not decode ST9
    uint32_t              reeinv_n_layers[UL_MAX_CELLS_PER_SLOT]{};     ///< Layer stride of reeinv_ulpia this slot
    uint32_t              reeinv_n_dmrs_syms[UL_MAX_CELLS_PER_SLOT]{};  ///< DMRS positions (NH) of reeinv_ulpia this slot
    uint32_t              expected_st9_prbs[UL_MAX_CELLS_PER_SLOT]{};   ///< ST9 coverage that the exit gate waits for; 0: no wait
    float                 st9_sinr_scale[UL_MAX_CELLS_PER_SLOT]{};      ///< 10^(ref/10) for the sinrValue conversion
    uint16_t              st9_carrier_num_prb[UL_MAX_CELLS_PER_SLOT]{}; ///< The cell's uplink PRBs: what numPrbu = 0 stands for
    ulpia_st10_ue_meas*   st10_meas[UL_MAX_CELLS_PER_SLOT]{};           ///< ULPIA_ST10_MAX_UES per-UE records; nullptr: the cell does not decode ST10
    uint32_t              expected_st10_ues[UL_MAX_CELLS_PER_SLOT]{};   ///< UEs that the exit gate waits for; 0: no wait
    uint8_t               ueid_layer_bits[UL_MAX_CELLS_PER_SLOT]{};     ///< L: ueId >> L is the UE's record index
    uint32_t              noise_n_ranges[UL_MAX_CELLS_PER_SLOT]{};      ///< UE groups in noise_ranges; 0: the cell writes no noise value
    ulpia_st9_range       noise_ranges[UL_MAX_CELLS_PER_SLOT][ULPIA_NOISE_MAX_RANGES]{};  ///< The cell's UE groups (PRBs, layers, UE group index)
    float*                noise_var_grp{};  ///< Out, one per UE group of the slot: post-EQ noise variance from ST9; 0: none (DTX gate closed)

    uint8_t*              fh_buf_ok_tb_slot[UL_MAX_CELLS_PER_SLOT];
    uint8_t*              fh_buf_ok_tb_next_slot[UL_MAX_CELLS_PER_SLOT];
    uint32_t*             rx_pkt_num_slot[UL_MAX_CELLS_PER_SLOT];
    uint32_t              max_pkt_size;
    uint32_t              rx_pkt_buf_bytes{};  ///< RX buffer bytes per packet: bounds the wire lengths of ST9/ST10
};
using orderKernelConfigParamsUlpia_t = orderKernelConfigParamsUlpia;

#endif // ORDER_KERNEL_ULPIA_PARAMS_H
