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

#ifndef SCF_5G_FAPI_UL_MSG_OWNERSHIP_HPP
#define SCF_5G_FAPI_UL_MSG_OWNERSHIP_HPP

// Ownership of the nvIPC messages that PUSCH setup allocates for the UL callback: the per-cell
// RX_DATA messages and the per-cell CRC, UCI and RX_PE_NOISE_VARIANCE indication messages.
//
// Every message in a ul_output_msg_buffer is sent, released or dropped exactly once:
// - sent: a sender takes it (take_prealloc_ind_msg()) or the RX_DATA zero-copy path sends it;
// - released: release_rx_data_msgs() / release_ind_msgs() return it to its transport;
// - dropped: its transport had an nvIPC reset since the allocation. The reset already freed it,
//   so a release could free a buffer that was allocated again.
//
// The functions are templates on the transport so that unit tests can use a fake one.
// transport_for(cell_index) returns the transport of a cell index. A transport has:
//   int      tx_alloc(nv::phy_mac_msg_desc&)    (< 0 on failure)
//   void     tx_release(nv::phy_mac_msg_desc&)
//   uint32_t get_reset_generation() const

#include <algorithm>
#include <array>
#include <cstdint>

#include "nv_phy_mac_transport.hpp"
#include "slot_command/slot_command.hpp"

namespace scf_5g_fapi::ul_msg
{

using IndMsgArray = std::array<nv_ipc_msg_t, UL_MAX_CELLS_PER_SLOT>;

/**
 * Check if the messages of cell position c were taken before an nvIPC reset of their transport.
 *
 * @param[in] buffer    UL output buffer that holds the messages
 * @param[in] c         Cell position in @p buffer
 * @param[in] transport Transport of the cell
 * @return true if the handles of cell position c are stale
 */
template <typename Transport>
[[nodiscard]] bool is_stale(const slot_command_api::ul_output_msg_buffer& buffer, const uint32_t c,
                            const Transport& transport)
{
    return transport.get_reset_generation() != buffer.transport_generation[c];
}

/**
 * Allocate one RX_DATA message for each cell of the slot.
 *
 * Records the cell index and the transport reset generation of each cell. On a failure it
 * releases what it took and leaves the buffer with no cells.
 *
 * @param[in,out] buffer          UL output buffer that receives the messages
 * @param[in]     nCells          Number of cells in the slot
 * @param[in]     cell_index_list Cell index of each cell position
 * @param[in]     transport_for   Returns the transport of a cell index
 * @return true if every cell has a message
 */
template <typename CellIndexList, typename TransportFor>
[[nodiscard]] bool alloc_rx_data_msgs(slot_command_api::ul_output_msg_buffer& buffer, const uint32_t nCells,
                                      const CellIndexList& cell_index_list, TransportFor&& transport_for)
{
    buffer.num_cells = 0;
    for(uint32_t c = 0; c < std::min<uint32_t>(nCells, UL_MAX_CELLS_PER_SLOT); c++)
    {
        auto& transport = transport_for(cell_index_list[c]);
        // Read the generation before the allocation: a reset between the two then makes the
        // handle look stale (dropped), never a stale handle look current.
        const uint32_t       generation = transport.get_reset_generation();
        nv::phy_mac_msg_desc desc;
        desc.data_pool = NV_IPC_MEMPOOL_CPU_DATA;
        if(transport.tx_alloc(desc) < 0)
        {
            return false;
        }
        buffer.cell_ipc_msgs[c].msg_buf   = desc.msg_buf;
        buffer.cell_ipc_msgs[c].msg_len   = desc.msg_len;
        buffer.cell_ipc_msgs[c].data_buf  = desc.data_buf;
        buffer.cell_ipc_msgs[c].data_len  = desc.data_len;
        buffer.cell_ipc_msgs[c].data_pool = desc.data_pool;
        buffer.cell_index_list[c]         = cell_index_list[c];
        buffer.transport_generation[c]    = generation;
        buffer.num_cells                  = c + 1;
    }
    return true;
}

/**
 * Return the RX_DATA messages that were not sent to their transports.
 *
 * The transport comes from the cell index recorded at allocation, so a buffer left over from an
 * earlier slot goes back to the transport it came from. Stale handles are dropped.
 *
 * @param[in,out] buffer        UL output buffer that holds the messages; its RX_DATA handles are cleared
 * @param[in]     transport_for Returns the transport of a cell index
 * @return Number of stale handles dropped
 */
template <typename TransportFor>
uint32_t release_rx_data_msgs(slot_command_api::ul_output_msg_buffer& buffer, TransportFor&& transport_for)
{
    uint32_t       dropped = 0;
    const uint32_t nCells  = std::min<uint32_t>(buffer.num_cells, UL_MAX_CELLS_PER_SLOT);
    for(uint32_t c = 0; c < nCells; c++)
    {
        nv_ipc_msg_t& msg = buffer.cell_ipc_msgs[c];
        if(msg.msg_buf == nullptr)
        {
            continue;
        }
        auto& transport = transport_for(buffer.cell_index_list[c]);
        if(is_stale(buffer, c, transport))
        {
            dropped++;
        }
        else
        {
            nv::phy_mac_msg_desc desc(msg);
            transport.tx_release(desc);
        }
        msg.msg_buf  = nullptr;
        msg.data_buf = nullptr;
    }
    return dropped;
}

/**
 * Return the pre-allocated indication messages that no sender took. Stale handles are dropped.
 *
 * @param[in,out] buffer        UL output buffer that holds the messages; left with none
 * @param[in]     transport_for Returns the transport of a cell index
 * @return Number of stale handles dropped
 */
template <typename TransportFor>
uint32_t release_ind_msgs(slot_command_api::ul_output_msg_buffer& buffer, TransportFor&& transport_for)
{
    uint32_t       dropped = 0;
    const uint32_t nCells  = std::min<uint32_t>(buffer.num_ind_cells, UL_MAX_CELLS_PER_SLOT);
    for(uint32_t c = 0; c < nCells; c++)
    {
        auto&      transport = transport_for(buffer.cell_index_list[c]);
        const bool stale     = is_stale(buffer, c, transport);
        for(nv_ipc_msg_t* msg : {&buffer.crc_ipc_msgs[c], &buffer.uci_ipc_msgs[c], &buffer.pn_ipc_msgs[c]})
        {
            if(msg->msg_buf == nullptr)
            {
                continue;
            }
            if(stale)
            {
                dropped++;
            }
            else
            {
                nv::phy_mac_msg_desc desc(*msg);
                transport.tx_release(desc);
            }
            msg->msg_buf  = nullptr;
            msg->data_buf = nullptr;
        }
    }
    buffer.num_ind_cells = 0;
    buffer.crc_ipc_msgs.fill({});
    buffer.uci_ipc_msgs.fill({});
    buffer.pn_ipc_msgs.fill({});
    return dropped;
}

/**
 * Allocate the per-cell CRC, UCI and noise-variance indication messages of the slot.
 *
 * Runs after alloc_rx_data_msgs(), which sets the cell positions. On any failure, or if a
 * transport had an nvIPC reset since alloc_rx_data_msgs(), it returns what it took and leaves
 * none; the UL callback then allocates.
 *
 * @param[in,out] buffer        UL output buffer that receives the messages
 * @param[in]     withUci       Allocate a UCI message for each cell
 * @param[in]     withPn        Allocate a noise-variance message for each cell
 * @param[in]     transport_for Returns the transport of a cell index
 * @return true if every cell has its messages
 */
template <typename TransportFor>
[[nodiscard]] bool prealloc_ind_msgs(slot_command_api::ul_output_msg_buffer& buffer, const bool withUci,
                                     const bool withPn, TransportFor&& transport_for)
{
    buffer.num_ind_cells   = 0;
    const uint32_t nCells = std::min<uint32_t>(buffer.num_cells, UL_MAX_CELLS_PER_SLOT);
    for(uint32_t c = 0; c < nCells; c++)
    {
        auto& transport = transport_for(buffer.cell_index_list[c]);
        if(is_stale(buffer, c, transport))
        {
            release_ind_msgs(buffer, transport_for);
            return false;
        }
        nv::phy_mac_msg_desc crcMsg;
        nv::phy_mac_msg_desc uciMsg;
        nv::phy_mac_msg_desc pnMsg;
        const bool           crcOk = (transport.tx_alloc(crcMsg) >= 0);
        const bool           uciOk = crcOk && (!withUci || (transport.tx_alloc(uciMsg) >= 0));
        const bool           pnOk  = uciOk && (!withPn || (transport.tx_alloc(pnMsg) >= 0));
        if(!pnOk)
        {
            // A reset during these allocations already freed the handles; drop them.
            if(!is_stale(buffer, c, transport))
            {
                if(uciOk && withUci)
                {
                    transport.tx_release(uciMsg);
                }
                if(crcOk)
                {
                    transport.tx_release(crcMsg);
                }
            }
            release_ind_msgs(buffer, transport_for);
            return false;
        }
        buffer.crc_ipc_msgs[c] = crcMsg;
        if(withUci)
        {
            buffer.uci_ipc_msgs[c] = uciMsg;
        }
        if(withPn)
        {
            buffer.pn_ipc_msgs[c] = pnMsg;
        }
        buffer.num_ind_cells = c + 1;
    }
    return true;
}

/**
 * Take the indication message of cell position idx that PUSCH setup pre-allocated, and mark it
 * taken.
 *
 * @param[in,out] prealloc  UL output buffer with the pre-allocated messages, or nullptr
 * @param[in]     arr       Which per-cell message array (crc_ipc_msgs, uci_ipc_msgs or pn_ipc_msgs)
 * @param[in]     idx       Cell position
 * @param[in]     transport Transport of the cell
 * @param[out]    desc      The message, if one is taken
 * @return true if a message is taken. false if there is none, or if the transport had an nvIPC
 *         reset since the allocation (the stale handle is dropped); the caller then allocates.
 */
template <typename Transport>
[[nodiscard]] bool take_prealloc_ind_msg(slot_command_api::ul_output_msg_buffer* prealloc,
                                         IndMsgArray slot_command_api::ul_output_msg_buffer::*arr,
                                         const uint32_t idx, const Transport& transport,
                                         nv::phy_mac_msg_desc& desc)
{
    if((prealloc == nullptr) || (idx >= prealloc->num_ind_cells))
    {
        return false;
    }
    nv_ipc_msg_t& msg = (prealloc->*arr)[idx];
    if(msg.msg_buf == nullptr)
    {
        return false;
    }
    const bool stale = is_stale(*prealloc, idx, transport);
    if(!stale)
    {
        desc = nv::phy_mac_msg_desc(msg);
    }
    msg.msg_buf  = nullptr;
    msg.data_buf = nullptr;
    return !stale;
}

} // namespace scf_5g_fapi::ul_msg

#endif // SCF_5G_FAPI_UL_MSG_OWNERSHIP_HPP
