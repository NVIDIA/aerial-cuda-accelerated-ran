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

#ifndef UL_PCAP_CAPTURE_THREAD_H
#define UL_PCAP_CAPTURE_THREAD_H

#include "cuphydriver_api.hpp"
#include "shm_logger.h"

class ULInputBuffer;

/**
 * @brief PCAP capture information for a single UL slot.
 */
struct capture_info{
    uint16_t cell_id;              ///< Cell ID for this capture
    uint16_t sfn;                  ///< System Frame Number
    uint16_t slot;                 ///< Slot number within frame
    uint8_t* buffer_pointer;       ///< Pointer to captured data buffer
    uint16_t mtu;                  ///< Maximum Transmission Unit (MTU)
    uint8_t* buffer_pointer_ts;    ///< Pointer to timestamp buffer
};
typedef struct capture_info capture_info_t;

/**
 * @brief Context for UL PCAP capture thread with circular buffer management.
 * 
 * Manages a ring buffer of capture info structures with atomic read/write indices
 * for thread-safe producer-consumer access.
 */
struct ul_pcap_capture_context_info
{
    std::array<capture_info_t,UL_MAX_CELLS_PER_SLOT> ul_pcap_capture_info; ///< Circular buffer of capture info
    std::atomic<uint8_t> ul_pcap_capture_write_idx{0};                      ///< Write index (producer)
    std::atomic<uint8_t> ul_pcap_capture_read_idx{0};                       ///< Read index (consumer)
};
typedef struct ul_pcap_capture_context_info ul_pcap_capture_context_info_t;

/**
 * Copy order-kernel device PCAP rings to host before writing a PCAP file.
 *
 * @param[in,out] pcap_buf Device/host UL PCAP payload buffer descriptor.
 * @param[in,out] pcap_buf_ts Device/host UL PCAP timestamp buffer descriptor.
 * @return true when both copies complete successfully. The caller must check the return value.
 * @return false when an input pointer is null or a copy fails.
 */
[[nodiscard]] bool ul_pcap_sync_device_to_host(ULInputBuffer* pcap_buf, ULInputBuffer* pcap_buf_ts);

/**
 * @brief UL PCAP capture thread entry point.
 * 
 * Thread function that processes captured UL data and writes it to PCAP files.
 * 
 * @param arg Thread argument (phydriver_handle cast to void*)
 * @return Thread exit value (nullptr)
 */
void* ul_pcap_capture_thread_func(void* arg);

#endif
