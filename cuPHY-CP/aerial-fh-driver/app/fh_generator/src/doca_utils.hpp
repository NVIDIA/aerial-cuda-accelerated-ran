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

#ifndef FH_GENERATOR_DOCA_UTILS_HPP__
#define FH_GENERATOR_DOCA_UTILS_HPP__

#include "utils.hpp"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#include <doca_log.h>
#include <doca_error.h>
#include <doca_gpunetio.h>
#include <doca_eth_rxq.h>
#include <doca_eth_txq.h>
#include <doca_argp.h>
#include <doca_dpdk.h>
#pragma GCC diagnostic pop
namespace fh_gen
{

struct order_sem_info
{
    uint32_t pkts;
};

// Use the driver's doca_rx_items_t (aerial-fh-driver/doca_structs.hpp, pulled
// in via api.hpp). A local copy of this struct previously drifted and
// mis-read sem_gpu as the flow_queue_id (0x100/0x101), hanging the UL
// receive kernel inside doca_gpu_dev_semaphore_set_packet_info.

struct RXKernelParams{
    struct doca_gpu_eth_rxq *rxq_info_gpu[fh_gen::kMaxCells];
};

#ifdef __cplusplus
extern "C" {
#endif
doca_error_t kernel_receive_persistent(cudaStream_t stream, int num_cells,
    /* DOCA objects */
    struct doca_gpu_eth_rxq **rxq_info_gpu,
    uint32_t *exit_flag);

struct kernel_receive_slot_params
{
    uint16_t* expected_rx_prbs_d;
    int slot_count;
    int frame_id;
    int subframe_id;
    int slot_id;
    int pattern_slot_id;
    uint64_t slot_t0;
    uint64_t* ta4_min_ns_d;
    uint64_t* ta4_max_ns_d;
};

#ifdef __cplusplus
}
#endif
}

#endif //ifndef FH_GENERATOR_DOCA_UTILS_HPP__
