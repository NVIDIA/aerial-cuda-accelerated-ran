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

#include "nv_phy_mac_transport.hpp"
#include <limits>
#include <utility>
#include <strings.h>
#include "nv_ipc_utils.h"
#include "ti_generic.hpp"

#define TAG (NVLOG_TAG_BASE_L2_ADAPTER + 5) // "L2A.TRANSPORT"
#define TAG_STARTUP_TIMES (NVLOG_TAG_BASE_CUPHY_CONTROLLER + 5) // "CTL.STARTUP_TIMES"

namespace
{
////////////////////////////////////////////////////////////////////////
// assign_char_array()
// Copy a string into a fixed length char array, throwing an exception
// if the length of the string is larger than the buffer.
template <std::size_t NUM_BUF_CHAR>
void assign_char_array(char (&buf)[NUM_BUF_CHAR], const std::string& str)
{
    if(str.size() >= NUM_BUF_CHAR)
    {
        throw std::runtime_error(std::string("nv_phy_mac_transport: YAML string length (") +
                                 std::to_string(str.size()) +
                                 std::string(") greater than buffer size (") +
                                 std::to_string(NUM_BUF_CHAR) +
                                 std::string(")"));
    }
    // str.size() is less than bufsz, so we are guaranteed a
    // terminating NULL in buf.
    strncpy(buf, str.c_str(), NUM_BUF_CHAR);
}

} // namespace

namespace nv
{

int transport_reset_callback(void* args)
{
    phy_mac_transport* transp = reinterpret_cast<phy_mac_transport*>(args);
    if(transp == nullptr || transp->reset_callback == nullptr)
    {
        NVLOGC_FMT(TAG, "{}: args == nullptr or reset_callback was not set", __func__);
        return -1;
    }
    // The pools are reset after this callback returns, so handles taken before it are now stale.
    transp->increment_reset_generation();
    transp->reset_started_cells_mask();
    transp->set_error_flag(false);
    return transp->reset_callback(transp, transp->_phy_module);
}

////////////////////////////////////////////////////////////////////////
// phy_mac_transport()
phy_mac_transport::phy_mac_transport(nv_ipc_config_t& config, uint32_t cell_num_in) :
    ipc_(create_nv_ipc_interface(&config), &cleanup_nv_ipc),
    config_(config),
    cell_num(cell_num_in)
{
    NVLOGC_FMT(TAG, "{} construct: cell_num={}", __func__, cell_num_in);

    transport_id = 0;
    mapped = false;
    started_cells_mask = 0;

    if(!ipc_)
    {
        throw std::runtime_error("Error returned from create_nv_ipc_interface()");
    }
}

////////////////////////////////////////////////////////////////////////
// phy_mac_transport()
phy_mac_transport::phy_mac_transport(yaml::node node_config, nv_ipc_module_t module_type, uint32_t cell_num_in, int32_t transport_id_in, bool map_enable)
    : ipc_(nullptr, &cleanup_nv_ipc)
{
    TI_GENERIC_INIT("nvipc transport init", 6);
    TI_GENERIC_ADD("Start");

    // Parse NVIPC configuration from YAML
    TI_GENERIC_ADD("Parse YAML");
    nv_ipc_parse_yaml_node(&config_, &node_config, module_type);

    // For SHM IPC, the yaml configured memory pool length is per-cell requirement. Scale the memory pool size by cell number.
    TI_GENERIC_ADD("Scale mempool");
    if (is_module_primary(module_type) && config_.ipc_transport == NV_IPC_TRANSPORT_SHM)
    {
        size_t total_size = 0;
        for (int pool_id = 0; pool_id < NV_IPC_MEMPOOL_NUM; pool_id++)
        {
            // Total memory pool size: pool_len = per_cell_length * cell_num_in
            nv_ipc_mempool_size_t& mp = config_.transport_config.shm.mempool_size[pool_id];
            if (mp.pool_len > 0)
            {
                const auto product = static_cast<int64_t>(mp.pool_len) * static_cast<int64_t>(cell_num_in);
                if (product > std::numeric_limits<int32_t>::max()) {
                    const auto msg = fmt::format(
                        "pool_len overflow: pool[{}] len={} * cells={} = {} > INT32_MAX",
                        pool_id, mp.pool_len, cell_num_in, product);
                    NVLOGF_FMT(TAG, AERIAL_CONFIG_EVENT, "{}", msg);
                    throw std::runtime_error(msg);
                }
                mp.pool_len = static_cast<int32_t>(product);
                size_t pool_size = static_cast<size_t>(mp.buf_size) * static_cast<size_t>(mp.pool_len);
                total_size += pool_size; // Total memory pool size for debug logging
                NVLOGC_FMT(TAG, "NVIPC [{}] cell_num={} mempool[{}] size: {}B*{}={}B={:.2f}MB",
                    config_.transport_config.shm.prefix, cell_num_in, pool_id, mp.buf_size, mp.pool_len, pool_size, static_cast<double>(pool_size) / 1024.0 / 1024.0);
            }
        }
        NVLOGC_FMT(TAG, "NVIPC [{}] cell_num={} mempool_total: {}B={:.2f}MB",
            config_.transport_config.shm.prefix, cell_num_in, total_size, static_cast<double>(total_size) / 1024.0 / 1024.0);
    }

    // Create NVIPC interface
    TI_GENERIC_ADD("create_nv_ipc");
    ipc_.reset(create_nv_ipc_interface(&config_));
    if(!ipc_)
    {
        throw std::runtime_error("Error returned from create_nv_ipc_interface()");
    }

    // Check if all necessary data memory pools (cpu_data and cpu_large) are host pinned memory
    nv_ipc_check_host_pinned_memory(ipc_.get());

    nv_ipc_set_reset_callback(ipc_.get(), transport_reset_callback, this);
    TI_GENERIC_ADD("IPC post-create");

    this->transport_id = transport_id_in;
    this->cell_num = cell_num_in;
    mapped = map_enable;
    started_cells_mask = 0;
    if (node_config.has_key("phy_cells"))
    {
        yaml::node phy_cells = node_config["phy_cells"];
        for (std::int32_t mac_idx = 0; std::cmp_less(mac_idx, cell_num_in); mac_idx++) {
            const auto mac_cell_id = MacCellId{mac_idx};
            const auto phy_cell_id = PhyCellId{phy_cells[static_cast<size_t>(mac_idx)].as<std::int32_t>()};
            if (std::find_if(phy_cell_map_.begin(), phy_cell_map_.end(),
                            [phy_cell_id](auto&& p) { return p.second == phy_cell_id; }) != std::end(phy_cell_map_)) {
                NVLOGF_FMT(TAG, AERIAL_CONFIG_EVENT,
                           "duplicated cell_id configred in phy_cells list: phy_cells[{}]={}", mac_idx, phy_cell_id.get());
            }
            phy_cell_map_.insert_or_assign(mac_cell_id, phy_cell_id);
            mac_cell_map_.insert_or_assign(phy_cell_id, mac_cell_id);
        }
    }

    NVLOGC_FMT(TAG, "{}[{}] created. phy_cell_map.size={} mac_cell_map.size={} mapped={} cell_num={}", __func__, transport_id_in, phy_cell_map_.size(), mac_cell_map_.size(), mapped, cell_num_in);
    for (int mac_idx = 0; std::cmp_less(mac_idx, phy_cell_map_.size()); mac_idx++) {
        const auto it = phy_cell_map_.find(MacCellId{mac_idx});
        if (it == phy_cell_map_.end()) {
            NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "{}[{}] cell_id map: mac {} not found in phy_cell_map", __func__, transport_id_in, mac_idx);
        } else {
            NVLOGI_FMT(TAG, "{}[{}] cell_id map: mac {} <-> phy {}", __func__, transport_id_in, mac_idx, it->second);
        }
    }

    TI_GENERIC_ADD("Map cells");
    TI_GENERIC_ALL_NVLOGI(TAG_STARTUP_TIMES);
}

////////////////////////////////////////////////////////////////////////
// phy_mac_transport::rx_alloc()
int phy_mac_transport::rx_alloc(phy_mac_msg_desc& msg_desc, uint32_t options)
{
    int ret = ipc_->rx_allocate(ipc_.get(), &msg_desc, options);
    if(ret < 0)
    {
        if(error_flag == false)
        {
            NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT, "{}: NVIPC memory pool is full: transport_id={}", __func__, transport_id);
        }
        error_flag = true;
    }
    return ret;
}

////////////////////////////////////////////////////////////////////////
// phy_mac_transport::tx_alloc()
int phy_mac_transport::tx_alloc(phy_mac_msg_desc& msg_desc, uint32_t options)
{
    int ret = ipc_->tx_allocate(ipc_.get(), &msg_desc, options);
    if(ret < 0)
    {
        if (error_flag == false)
        {
            NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT, "{}: NVIPC memory pool is full: transport_id={}", __func__, transport_id);
        }
        error_flag = true;
    }
    return ret;
}

////////////////////////////////////////////////////////////////////////
// phy_mac_transport::tx_copy()
void phy_mac_transport::tx_copy(void* dst, const void* src, size_t size, int32_t data_pool)
{
    if(data_pool == NV_IPC_MEMPOOL_GPU_DATA)
    {
        //NVLOGI_FMT(TAG,"[{}]: dst = 0x{:x} src = 0x{:x} size = {}",__func__,dst,(void *)src,size);
        if(0 != ipc_->gdr_memcpy_to_device(ipc_.get(), dst,src,size))
        {
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}: tx_copy() error: dst={} src={} size={}", __FUNCTION__, dst, const_cast<void*>(src), size);
            throw std::runtime_error("phy_mac_transport::tx_copy() failure");
        }
    }
    else
    {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}: wrong data_pool used {}", __FUNCTION__,data_pool);
        throw std::runtime_error("phy_mac_transport::tx_copy() failure wrong data_pool used");
    }
}

////////////////////////////////////////////////////////////////////////
// phy_mac_transport::tx_send()
void phy_mac_transport::tx_send(phy_mac_msg_desc& msg_desc)
{
    if (mapped) {
        // Convert L1 cell_id to L2 cell_id
        msg_desc.cell_id = get_mac_cell_id(PhyCellId{msg_desc.cell_id}).get();
        nv_ipc_set_handle_id(&msg_desc, static_cast<uint8_t>(msg_desc.cell_id));
    }

    if(0 != ipc_->tx_send_msg(ipc_.get(), &msg_desc))
    {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}: error: msg_id=0x{:02X}", __FUNCTION__, msg_desc.msg_id);
        throw std::runtime_error("phy_mac_transport::tx_send() failure");
    }
}

#ifdef ENABLE_L2_SLT_RSP
////////////////////////////////////////////////////////////////////////
// phy_mac_transport::tx_send_loopback()
void phy_mac_transport::tx_send_loopback(phy_mac_msg_desc& msg_desc)
{
    // if (ipc_->tx_send_loopback == nullptr)
    // {
    //     throw std::runtime_error("phy_mac_transport::tx_send_loopback() not supported");
    // }

    if(0 != nv_ipc_shm_send_loopback(ipc_.get(), &msg_desc))
    {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}: error: msg_id=0x{:02X}", __FUNCTION__, msg_desc.msg_id);
        throw std::runtime_error("phy_mac_transport::tx_send() failure");
    }
}
////////////////////////////////////////////////////////////////////////
// phy_mac_transport::poll()
int phy_mac_transport::poll()
{
    if (config_.ipc_transport == NV_IPC_TRANSPORT_SHM)
    {
        return nv_ipc_shm_rx_poll(ipc_.get());
    } else {
        throw std::runtime_error("phy_mac_transport::poll() only supported in SHM IPC");
    }
}
#endif
////////////////////////////////////////////////////////////////////////
// phy_mac_transport::rx_release()
void phy_mac_transport::rx_release(phy_mac_msg_desc& msg_desc)
{
    if(0 != ipc_->rx_release(ipc_.get(), &msg_desc))
    {
        sfn_slot_t ss_msg = nv_ipc_get_sfn_slot(&msg_desc);
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}: error: transport_id={} SFN {}.{} cell_id={} msg_id=0x{:02X} msg_buf={} data_buf={} ts_send={}",
                __FUNCTION__, transport_id, ss_msg.u16.sfn, ss_msg.u16.slot, msg_desc.cell_id, msg_desc.msg_id, msg_desc.msg_buf, msg_desc.data_buf, get_ts_send(msg_desc));
        throw std::runtime_error(fmt::format("{}: error: transport_id={} SFN {}.{} cell_id={} msg_id=0x{:02X} msg_buf={} data_buf={} ts_send={}",
                __FUNCTION__, transport_id, ss_msg.u16.sfn, ss_msg.u16.slot, msg_desc.cell_id, msg_desc.msg_id, msg_desc.msg_buf, msg_desc.data_buf, get_ts_send(msg_desc)));
    }
}

////////////////////////////////////////////////////////////////////////
// phy_mac_transport::tx_release()
void phy_mac_transport::tx_release(phy_mac_msg_desc& msg_desc)
{
    if(0 != ipc_->tx_release(ipc_.get(), &msg_desc))
    {
        sfn_slot_t ss_msg = nv_ipc_get_sfn_slot(&msg_desc);
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}: error: transport_id={} SFN {}.{} cell_id={} msg_id=0x{:02X} msg_buf={} data_buf={} ts_send={}",
            __FUNCTION__, transport_id, ss_msg.u16.sfn, ss_msg.u16.slot, msg_desc.cell_id, msg_desc.msg_id, msg_desc.msg_buf, msg_desc.data_buf, get_ts_send(msg_desc));
        throw std::runtime_error(fmt::format("{}: error: transport_id={} SFN {}.{} cell_id={} msg_id=0x{:02X} msg_buf={} data_buf={} ts_send={}",
                __FUNCTION__, transport_id, ss_msg.u16.sfn, ss_msg.u16.slot, msg_desc.cell_id, msg_desc.msg_id, msg_desc.msg_buf, msg_desc.data_buf, get_ts_send(msg_desc)));
    }
}

////////////////////////////////////////////////////////////////////////
// phy_mac_transport::rx_recv()
int phy_mac_transport::rx_recv(phy_mac_msg_desc& msg_desc)
{
    int ret = ipc_->rx_recv_msg(ipc_.get(), &msg_desc);
    if (ret < 0) {
        return ret;
    }

    if(msg_desc.cell_id < 0 || std::cmp_greater_equal(msg_desc.cell_id, cell_num))
    {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}: invalid cell_id={} cell_num={} transport_id={} msg_id=0x{:02X}",
                __func__, msg_desc.cell_id, cell_num, transport_id, msg_desc.msg_id);
        rx_release(msg_desc);
        return -1;
    }

    if (mapped) {
        msg_desc.cell_id = get_phy_cell_id(MacCellId{msg_desc.cell_id}).get();
        nv_ipc_set_handle_id(&msg_desc, static_cast<uint8_t>(msg_desc.cell_id));
    }

    return ret;
}

////////////////////////////////////////////////////////////////////////
// phy_mac_transport::cleanup_nv_ipc()
void phy_mac_transport::cleanup_nv_ipc(nv_ipc_t* ipc)
{
    NVLOGI_FMT(TAG, "phy_mac_transport::cleanup_nv_ipc");
    if(ipc)
    {
        ipc->ipc_destroy(ipc);
    }
}

////////////////////////////////////////////////////////////////////////
// phy_mac_transport::get_fd()
int phy_mac_transport::get_fd()
{
    return ipc_->get_fd(ipc_.get());
}

////////////////////////////////////////////////////////////////////////
// phy_mac_transport::notify()
int phy_mac_transport::notify(int value)
{
    return ipc_->notify(ipc_.get(), value);
}

////////////////////////////////////////////////////////////////////////
int phy_mac_transport::get_value()
{
    return ipc_->get_value(ipc_.get());
}

int64_t phy_mac_transport::get_ts_send(nv_ipc_msg_t& msg_desc)
{
    if (msg_desc.msg_buf == nullptr)
    {
        throw std::runtime_error("IPC message buffer was not allocated");
    }

    if (config_.ipc_transport == NV_IPC_TRANSPORT_SHM)
    {
        // Sending time stamp only supported by SHM IPC
        return nv_ipc_get_ts_send(ipc_.get(), &msg_desc);
    }
    else
    {
        struct timespec ts;
        nvlog_gettime_rt(&ts);
        return ts.tv_sec * 1000000000LL + ts.tv_nsec;
    }
}

// Copy memory from msg_desc.data_buf to CPU dst_buf. Return 0 on success; return < 0 on failure.
int phy_mac_transport::copy_from_data_buf(nv_ipc_msg_t& msg_desc, uint32_t src_offset, void* dst_buf, size_t size)
{
    if(size <= 0)
    {
        // No buffer to copy, skip
        return 0;
    }

    uint8_t* src_buf = reinterpret_cast<uint8_t*>(msg_desc.data_buf) + src_offset;
    if(msg_desc.data_pool == NV_IPC_MEMPOOL_CPU_DATA)
    {
        memcpy(dst_buf, src_buf, size);
    }
    else if(msg_desc.data_pool == NV_IPC_MEMPOOL_GPU_DATA)
    {
        if(0 != ipc_->gdr_memcpy_to_host(ipc_.get(), dst_buf, src_buf, size))
        {
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}: error: data_pool={} dst={} src={} size={}", __func__, msg_desc.data_pool, dst_buf, static_cast<void*>(src_buf), size);
            return -1;
        }
    }
    else
    {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}: unknown data_pool {}", __func__, msg_desc.data_pool);
    }

    return 0;
}

// Copy memory from CPU src_buf to msg_desc.data_buf. Return 0 on success; return < 0 on failure.
int phy_mac_transport::copy_to_data_buf(nv_ipc_msg_t& msg_desc, uint32_t dst_offset, void* src_buf, size_t size)
{
    if(size <= 0)
    {
        // No buffer to copy, skip
        return -1;
    }

    uint8_t* dst_buf = reinterpret_cast<uint8_t*>(msg_desc.data_buf) + dst_offset;
    if(msg_desc.data_pool == NV_IPC_MEMPOOL_CPU_DATA)
    {
        memcpy(dst_buf, src_buf, size);
    }
    else if(msg_desc.data_pool == NV_IPC_MEMPOOL_GPU_DATA)
    {
        if(0 != ipc_->gdr_memcpy_to_device(ipc_.get(), dst_buf, src_buf, size))
        {
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}: error: data_pool={} dst={} src={} size={}", __func__, msg_desc.data_pool, dst_buf, src_buf, size);
            return -1;
        }
    }
    else
    {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}: unknown data_pool {}", __func__, msg_desc.data_pool);
        return -1;
    }

    return 0;
}

phy_mac_transport_wrapper::phy_mac_transport_wrapper(yaml::node node_config, nv_ipc_module_t module_type, uint32_t total_cell_num_in) {
    total_cell_num = total_cell_num_in;

    if (node_config.has_key("test_type")) {
        test_type = node_config["test_type"].as<int32_t>();
    }

    if (node_config.has_key("nvipc_config_file")) {
        std::string file_name = node_config["nvipc_config_file"].as<std::string>();
        if (file_name.length() == 0 || file_name.compare("null") == 0) {
            init(node_config, module_type);
            return;
        }

        // cuphycontroller app relative path: build/cuPHY-CP/cuphycontroller/examples/cuphycontroller_scf
        std::string relative_path = std::string("../../../../cuPHY-CP/cuphycontroller/config/").append(file_name.c_str());
        if (node_config.has_key("nvipc_config_file_path")) {
            relative_path = node_config["nvipc_config_file_path"].as<std::string>();
            relative_path.append(file_name);
        }

        char        yaml_file[1024];
        nv_get_absolute_path(yaml_file, relative_path.c_str());
        NVLOGC_FMT(TAG, "loaded nvipc config from {}", yaml_file);
        yaml::file_parser nvipc_file(yaml_file);
        yaml::document nvipc_doc = nvipc_file.next_document();
        yaml::node nvipc_root = nvipc_doc.root();
        init(nvipc_root, module_type);
    } else {
        init(node_config, module_type);
    }
}

void phy_mac_transport_wrapper::init(yaml::node& node_config, nv_ipc_module_t module_type) {
    configured_cells_mask = 0;
    wait_all_cell_config = 1;
    round_poll_id = 0;

    if (node_config.has_key("wait_all_cell_config")) {
        wait_all_cell_config = node_config["wait_all_cell_config"].as<int32_t>();
    }

    yaml::node transport_node = node_config["transport"];
    if(transport_node.type() == YAML_SEQUENCE_NODE) {
        uint32_t transport_cell_sum = 0;
        cell_map_enabled = true;
        transport_num = static_cast<uint32_t>(transport_node.length());
        for(size_t i = 0; i < transport_num; i++) {
            if (std::cmp_not_equal(transport_node[i]["transport_id"].as<int32_t>(), i)) {
                NVLOGF_FMT(TAG, AERIAL_CONFIG_EVENT, "Please config transport_id in order and start from 0");
            }
            uint32_t cell_num = static_cast<uint32_t>(transport_node[i]["phy_cells"].length());
            phy_mac_transport* ptransport = new phy_mac_transport(transport_node[i], module_type, cell_num, static_cast<int32_t>(i), true);
            transport_vec.push_back(ptransport);
            transport_cell_sum += cell_num;
        }

        if (test_type != 0) {
            // There's no cell_group_num configuration in l2adapter standalone test, total_cell_num is the instances list size, should have transport_cell_sum <= total_cell_num
            if (transport_cell_sum > total_cell_num) {
                NVLOGF_FMT(TAG, AERIAL_CONFIG_EVENT, "Check YAML config for L2SA test: total_cell_num={} for all L2 instances != transport_cell_sum={}", total_cell_num, transport_cell_sum);
            }
            // Update total_cell_num to transport_cell_sum
            total_cell_num = transport_cell_sum;
        }

        if (transport_cell_sum != total_cell_num) {
            NVLOGF_FMT(TAG, AERIAL_CONFIG_EVENT, "Check YAML config: total_cell_num={} for all L2 instances != transport_cell_sum={}", total_cell_num, transport_cell_sum);
        }
        transport_id_vec.resize(total_cell_num);
        for (size_t transport_id = 0; transport_id < transport_vec.size(); transport_id++)
        {
            mac_to_phy_cell_map& cell_map = transport_vec[transport_id]->get_phy_cell_map();
            NVLOGC_FMT(TAG, "wrapper: transport_id {} size={}", transport_id, cell_map.size());
            for (int32_t mac_idx = 0; std::cmp_less(mac_idx, cell_map.size()); mac_idx++)
            {
                const auto mac_cell_id = MacCellId{mac_idx};
                const auto it = cell_map.find(mac_cell_id);
                if (it == cell_map.end()) {
                    NVLOGF_FMT(TAG, AERIAL_CONFIG_EVENT, "cell_id not found in map: transport_id={} mac_idx={}", transport_id, mac_idx);
                }
                const auto phy_cell_id = it->second;

                // Validate cell_id config: phy_cell_id < total_cell_num
                if (phy_cell_id.get() < 0 || std::cmp_greater_equal(phy_cell_id.get(), total_cell_num)) {
                    NVLOGF_FMT(TAG, AERIAL_CONFIG_EVENT, "cell_id exceeds range: transport_id={} phy_cells[{}]={} total_cell_num={}", transport_id, mac_idx, phy_cell_id, total_cell_num);
                }

                // Validate cell_id config: non duplicate cell_id in phy_cell_maps
                for (size_t prev_transp_id = 0; prev_transp_id < transport_id; prev_transp_id++) {
                    mac_to_phy_cell_map& prev_phy_cell_map = transport_vec[prev_transp_id]->get_phy_cell_map();
                    if (std::find_if(prev_phy_cell_map.begin(), prev_phy_cell_map.end(), [phy_cell_id](auto&& p) { return p.second == phy_cell_id; }) != std::end(prev_phy_cell_map)) {
                        NVLOGF_FMT(TAG, AERIAL_CONFIG_EVENT, "duplicated cell_id: transport[{}].phy_cells[{}]={} already exists in transport[{}]", transport_id, mac_idx, phy_cell_id, prev_transp_id);
                    }
                }

                transport_id_vec[static_cast<size_t>(phy_cell_id.get())] = static_cast<int32_t>(transport_id);
                NVLOGC_FMT(TAG, "wrapper map: phy {} <-> transport {} - mac {}", phy_cell_id, transport_id, mac_idx);
            }
        }
    } else {
        cell_map_enabled = false;
        transport_num = 1;
        phy_mac_transport* ptransport = new phy_mac_transport(transport_node, module_type, total_cell_num);
        transport_vec.push_back(ptransport);
    }

    NVLOGC_FMT(TAG, "{}: loaded {} nvipc instance, total_cell_num={}", __func__, transport_num, total_cell_num);
}

phy_mac_transport_wrapper::~phy_mac_transport_wrapper() {

}

int32_t phy_mac_transport_wrapper::get_transport_id(int32_t phy_cell_id) {
    if (transport_num == 1) {
        return 0;
    }

    if (phy_cell_id >= 0 && std::cmp_less(phy_cell_id, transport_id_vec.size())) {
        return transport_id_vec[static_cast<size_t>(phy_cell_id)];
    } else {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{} wrapper: invalid phy_cell_id {}. transport_id_vec.size={} transport_num={}",
                __FUNCTION__, phy_cell_id, transport_id_vec.size(), transport_num);
        return -1;
    }
}

phy_mac_transport& phy_mac_transport_wrapper::get_transport(int phy_cell_id)
{
    int32_t transport_id = get_transport_id(phy_cell_id);
    if (transport_id >= 0 && std::cmp_less(transport_id, transport_vec.size())) {
        return *transport_vec[static_cast<size_t>(transport_id)];
    } else {
        NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{} wrapper: invalid transport_id {}. phy_cell_id={} transport_num={} transport_vec.size={}",
                __FUNCTION__, transport_id, phy_cell_id, transport_num, transport_vec.size());
        throw std::runtime_error("phy_mac_transport_wrapper: invalid transport_id");
    }
}

bool phy_mac_transport_wrapper::get_all_cells_configured() {
    if (wait_all_cell_config == 0) {
        // Skip if not configured to requiring all cells configured
        return true;
    }

    uint64_t expected = (1ULL << total_cell_num) - 1;
    bool ret = (configured_cells_mask == expected);
    NVLOGC_FMT(TAG, "wrapper: configured_cells_mask=0x{:X} expected_mask=0x{:X} all_cells_configured={} - {}",
            configured_cells_mask, expected, ret, ret ? "all cells configured" : "not all cells configured yet");
    return ret;
}

int phy_mac_transport_wrapper::poll() {
    for (uint32_t id = 0; id < transport_num; id ++) {
        phy_mac_transport* ptransport = transport_vec[id];
        if(ptransport->poll()) return 1;
    }
    return 0;
}

int phy_mac_transport_wrapper::rx_recv(phy_mac_msg_desc& msg_desc) {
    int ret;
    for (uint32_t id = 0; id < transport_num; id ++) {
        phy_mac_transport* ptransport = transport_vec[(round_poll_id + id) % transport_num];
        if ((ret = ptransport->rx_recv(msg_desc)) >= 0) {
            // Next time poll the next transport instance
            round_poll_id = (round_poll_id + id + 1) % transport_num;
            return ret;
        }
    }

    // No incoming message in all transports
    return -1;
}

void phy_mac_transport_wrapper::rx_release(phy_mac_msg_desc& msg_desc) {
    if (msg_desc.msg_buf != nullptr) {
        int32_t transport_id = get_transport_id(msg_desc.cell_id);
        if (transport_id >= 0 && std::cmp_less(transport_id, transport_num)) {
            transport_vec[static_cast<size_t>(transport_id)]->rx_release(msg_desc);
        } else {
            NVLOGE_FMT(TAG, AERIAL_L2ADAPTER_EVENT, "{}[{}] wrapper: invalid transport_id. cell_id={} msg_id=0x{:02X} msg_buf={} data_buf={}",
                    __FUNCTION__, transport_id, msg_desc.cell_id, msg_desc.msg_id, msg_desc.msg_buf, msg_desc.data_buf);
        }
    }
}

} // namespace nv
