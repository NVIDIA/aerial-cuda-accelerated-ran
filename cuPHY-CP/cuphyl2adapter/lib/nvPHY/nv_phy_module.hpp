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

#if !defined(NV_PHY_MODULE_HPP_INCLUDED_)
#define NV_PHY_MODULE_HPP_INCLUDED_

#include "app_config.hpp"
#include "yaml.hpp"
#include "nv_phy_instance.hpp"
#include "nv_phy_mac_transport.hpp"
#include "nv_phy_epoll_context.hpp"
#include "slot_command/csirs_lookup.hpp"
#include "nv_phy_tick_updater.hpp"
#include "nv_tick_generator.hpp"
#include "nvlog.hpp"
#include "stat_log.h"
#include "nv_phy_driver_proxy.hpp"
#include "nv_phy_config_option.hpp"
#include "nv_utils.hpp"
#include "cuphyoam.hpp"
#include "nv_phy_limit_errors.hpp"
#include "nv_fapi_rx_dispatch.hpp" // StaleCplaneOutcome, FapiRxLane, eom_bitmap_complete, stale_direct_cplane_decision, ring_rebound_to_other_slot, release_ul_bfw_for_ulpi_a_cell
#include "nv_fapi_message_storage.hpp"
#include "active_cell_mask.hpp"
#ifdef ENABLE_FAPI_STORE_REPLAY
#include "nv_phy_non_slot_dispatch.hpp"
#include "nv_slot_telemetry.hpp"  // SlotTelemetrySnapshot, stamp_ring_telemetry
#include "nv_fapi_msg_rx_window.hpp"    // FapiMsgRxWindow
#include "scf_5g_fapi_l1_limits.hpp" // scf_5g_fapi::SlotL1Admission
#endif
#include "nv_slot_task_pool.hpp"      // SlotTaskPool, SLOT_STORAGE_DEPTH, slot_index_from_u32
#include "nv_ul_aggr_tasks.hpp"       // UlOrderScratchChannel
#include "nv_tx_data_ring_buffer.hpp" // TxDataRingBuffer, TxDataSlotState
#include "nv_tx_data_retire.hpp"      // TxDataRetireAction, tx_data_retire_action

#include <array>
#include <atomic>
#include <bit>
#include <concepts>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>
#include <functional>
#include <thread>
#include <mutex>
#include <chrono>
#include <queue>
#include <map>
#include <utility>

#ifdef ENABLE_FAPI_STORE_REPLAY
#include <optional>
#endif

class TaskInstrumentation;

namespace nv
{

namespace detail
{
/**
 * @brief L1 mMIMO enable flag from PHYDriverProxy.
 *
 * Queries PHYDriverProxy on every call; the flag is stable within a slot.
 * Call once at the slot boundary and cache the result (e.g. PhyModuleView::mmimo_enabled_)
 * rather than invoking this in a per-PDU loop.
 *
 * @return  true when @c PHYDriverProxy::getInstance().l1_mMIMO_enable_info() reports a
 *          non-zero value (L1 mMIMO is enabled); false when it reports zero.
 *          Return value must be checked — callers should cache it at the slot boundary
 *          instead of invoking this function in per-PDU loops.
 * @thread_safety Safe after @c PHYDriverProxy::make().
 */
[[nodiscard]] inline bool query_l1_mmimo_enabled()
{
    uint8_t m{};
    std::ignore = PHYDriverProxy::getInstance().l1_mMIMO_enable_info(&m);
    return !!m;
}

/**
 * @brief L1 SRS enable flag from PHYDriverProxy.
 *
 * Same caching contract as @ref query_l1_mmimo_enabled — call once at the slot
 * boundary and cache the result (e.g. @c PhyModuleView::srs_enabled_) rather
 * than invoking this in a per-PDU loop.
 *
 * @return  true when @c PHYDriverProxy::getInstance().l1_enable_srs_info() reports a
 *          non-zero value; false when it reports zero. Return value must be checked.
 * @thread_safety Safe after @c PHYDriverProxy::make().
 */
[[nodiscard]] inline bool query_l1_srs_enabled()
{
    uint8_t s{};
    std::ignore = PHYDriverProxy::getInstance().l1_enable_srs_info(&s);
    return !!s;
}
} // namespace detail

#if 1
#ifdef SCF_FAPI_10_04
typedef enum
{
    RX_DATA_IND_IDX = 0,
    CRC_DATA_IND_IDX,
    UCI_DATA_IND_IDX,
    RACH_DATA_IND_IDX,
    SRS_DATA_IND_IDX,
    DL_TTI_RSP_IDX,
    MAX_IND_INDEX
} indication_index;
typedef enum
{
    NO_CHANGE,
    ONE_MSG_INSTANCE_PER_SLOT,
    MULTI_MSG_INSTANCE_PER_SLOT,
    RESERVED
} indication_instance_val;
struct PHY_config
{
    //Value, for each entry: • 0: no (change in) configuration • 1: limit to one message instance per slot & numerology • 2: allow generation of more than one message instance per slot &numerology • other values are reserved
    //Scope of each entry: [0]: Rx_Data.indication [1]: CRC.indication [2]: UCI.indication [3]: RACH.indication [4]: SRS.indication [5]: DL_TTI.response
    uint8_t indication_instances_per_slot[6];
    PHY_config()
    {
        for(uint8_t& indication : indication_instances_per_slot)
            indication = 1;
    }
};
#endif
#endif

using namespace std::chrono;
typedef std::reference_wrapper<PHY_instance> PHY_instance_ref;
struct phy_mac_msg_desc;

enum dl_tb_loc
{
    TB_LOC_INLINE       = 0,
    TB_LOC_EXT_HOST_BUF = 1,
    TB_LOC_EXT_GPU_BUF  = 2
};

#define MAX_PER_CH_PROC_SEGMENTS 4

// Verify that CPLANE_BATCH_CELL_LIMIT (defined in nv_cplane_batch_tasks.hpp
// without MAX_CELLS_PER_SLOT access) is large enough to cover the actual cell array size.
static_assert(nv::CPLANE_BATCH_CELL_LIMIT >= MAX_CELLS_PER_SLOT,
              "CPLANE_BATCH_CELL_LIMIT must be >= MAX_CELLS_PER_SLOT");
// SlotTaskPool, SLOT_STORAGE_DEPTH, and slot_index_from_u32 are provided by nv_slot_task_pool.hpp.

using ch_segment       = pair<uint16_t, uint16_t>;
using ch_seg_timelines = array<ch_segment, MAX_PER_CH_PROC_SEGMENTS>;
using ch_indexes       = array<uint, 8>;

enum sync_mode_t : uint8_t
{
    SYNC_MODE_PER_CELL,
    SYNC_MODE_PER_SLOT
};

class PHY_module;

#ifdef ENABLE_FAPI_STORE_REPLAY
struct NonSlotDispatchState final {
    std::array<FapiNonSlotMessageStorage, MAX_CELLS_PER_SLOT> message_storage{};
    std::optional<NonSlotLpExecutor> executor{};
    nv::ActiveCellMask active_cell_mask_{};

    NonSlotDispatchState() = default;

    NonSlotDispatchState(std::array<FapiNonSlotMessageStorage, MAX_CELLS_PER_SLOT>&& moved_message_storage,
                         uint64_t moved_staged_active_cell_bitmap,
                         uint64_t moved_produced_active_cell_bitmap,
                         uint64_t moved_committed_active_cell_bitmap) :
        message_storage(std::move(moved_message_storage)),
        active_cell_mask_(moved_staged_active_cell_bitmap, moved_produced_active_cell_bitmap, moved_committed_active_cell_bitmap)
    {
    }

    NonSlotDispatchState(NonSlotDispatchState&& other) noexcept :
        NonSlotDispatchState(std::move(other.message_storage),
                             other.active_cell_mask_.staged(),
                             other.active_cell_mask_.produced(),
                             other.active_cell_mask_.committed())
    {
    }

    NonSlotDispatchState& operator=(NonSlotDispatchState&&) = delete;
    NonSlotDispatchState(const NonSlotDispatchState&) = delete;
    NonSlotDispatchState& operator=(const NonSlotDispatchState&) = delete;

    [[nodiscard]] uint64_t active_cell_bitmap() const noexcept;
    [[nodiscard]] uint32_t active_cell_count() const noexcept;
    [[nodiscard]] uint64_t activate_cell_immediate(uint16_t cell_id) noexcept;
    [[nodiscard]] uint64_t deactivate_cell_immediate(uint16_t cell_id) noexcept;
    void stage_cell_started(uint16_t cell_id) noexcept;
    void stage_cell_stopped(uint16_t cell_id) noexcept;
    [[nodiscard]] uint64_t commit_staged_active_cell_bitmap() noexcept;
    void mark_produced(uint16_t cell_id) noexcept;
    void install_worker(PHY_module& owner, NonSlotLpThreadConfig config);
    void start_worker();
    void stop_worker();
    void move_worker_from(PHY_module& owner, NonSlotDispatchState& other);
    [[nodiscard]] bool enqueue_work(phy_mac_msg_desc& smsg);
    [[nodiscard]] bool enqueue_cplane_publish();
};
#endif

/**
 * @brief Callback function for PHY module reset
 * @param transp Pointer to the PHY-MAC transport
 * @param phy_module Pointer to the PHY module instance
 * @return Status code (0 for success)
 */
int phy_module_reset_callback(phy_mac_transport* transp, PHY_module* phy_module);

/**
 * @brief Concept constraining the @p Policy template argument of
 *        PHY_module::fire_cplane_batch().
 *
 * A conforming Policy is a tag struct whose static members implement the
 * direction-specific (DL or UL) side effects of one C-plane batch dispatch
 * cycle. The concept is checked at namespace scope because C++20 concepts
 * are not permitted inside class bodies.
 *
 * @par Required static members
 *
 * @code{.cpp}
 * static nv::cplane_process_cell_fn_t process_cell_fn();
 * @endcode
 * Per-cell processing callback stored in @c CplaneBatchTaskArg::process_cell.
 *
 * @code{.cpp}
 * static nv::post_batch_fn_t post_batch_fn();
 * @endcode
 * Batch-end signaling callback stored in @c CplaneBatchTaskArg::post_batch.
 *
 * @code{.cpp}
 * static nv::cplane_on_batch_error_fn_t on_batch_error_fn();
 * @endcode
 * Batch-end error fan-out stored in @c CplaneBatchTaskArg::on_batch_error.
 *
 * @code{.cpp}
 * static void* get_slot_map(PHY_module* m, uint32_t ring_idx, uint8_t cell_id);
 * @endcode
 * Direction-specific slot map for the first cell in the batch.
 * @param[in] m        The owning PHY_module instance.
 * @param[in] ring_idx Ring-buffer index for the current slot.
 * @param[in] cell_id  First cell in the batch (@c barg.cell_ids[0]).
 *
 * @code{.cpp}
 * static void on_drop(PHY_module* m, nv::RingIdx ring_idx, nv::PackedSlot slot_u32);
 * @endcode
 * Called when @c push_task() fails (e.g. task-pool exhausted). Must undo the
 * @c tasks_in_flight increment that was performed before the push attempt,
 * without triggering slot release (that is the caller's responsibility).
 * @param[in] m        The owning PHY_module instance.
 * @param[in] ring_idx Ring-buffer index for the current slot.
 * @param[in] slot_u32 Packed SFN/slot word for the current slot.
 *
 * @code{.cpp}
 * static bool push_task(uint64_t ts, l1_task_work_fn_t fn, void* arg, worker_id wid);
 * @endcode
 * Enqueues the task onto the direction-specific worker pool.
 * @param[in] ts   Execution timestamp in nanoseconds (from system_clock).
 * @param[in] fn   Work function to execute on the worker thread.
 * @param[in] arg  Opaque argument forwarded to @p fn.
 * @param[in] wid  Desired worker id, or INVALID_WORKER_ID.
 *                 DlcBatchPolicy forwards @p wid to the DL TaskList.
 *                 UlcBatchPolicy discards @p wid and always pushes
 *                 INVALID_WORKER_ID onto the UL TaskList.
 * @return @c true on success, @c false if the push failed (pool full or
 *         driver null); the caller will invoke @c on_drop() on failure.
 *
 * @par Implementers
 * - `PHY_module::DlcBatchPolicy` — routes tasks to the DL worker pool via
 *   `PHYDriverProxy::l1_push_new_dl_task()`.
 * - `PHY_module::UlcBatchPolicy` — routes tasks to the UL worker pool via
 *   `PHYDriverProxy::l1_push_new_ul_task()`.
 *
 * @par Usage
 * @code{.cpp}
 * // Inside PHY_module::fire_cplane_batch (simplified):
 * template <CplaneBatchPolicy Policy>
 * void PHY_module::fire_cplane_batch(nv::RingIdx ring_idx, nv::PackedSlot slot_u32, uint64_t ts)
 * {
 *     arg.process_cell = Policy::process_cell_fn();
 *     if (!Policy::push_task(ts, task_work_fn_cplane_batch, &arg, wid))
 *         Policy::on_drop(this, ring_idx, slot_u32);
 * }
 * @endcode
 */
template <typename Policy>
concept CplaneBatchPolicy = requires(
    PHY_module* m,
    nv::RingIdx ring_idx,
    nv::PackedSlot packed_slot,
    uint64_t    ts,
    uint8_t     cell_id,
    l1_task_work_fn_t fn,
    void*       arg,
    worker_id   wid) {
    { Policy::process_cell_fn()   } -> std::same_as<nv::cplane_process_cell_fn_t>;
    { Policy::on_complete_fn()    } -> std::same_as<nv::task_complete_fn_t>;
    { Policy::post_batch_fn()     } -> std::same_as<nv::post_batch_fn_t>;
    { Policy::on_batch_error_fn() } -> std::same_as<nv::cplane_on_batch_error_fn_t>;
    { Policy::get_slot_map(m, ring_idx, cell_id) } -> std::same_as<void*>;
    { Policy::on_drop(m, ring_idx, packed_slot) } -> std::same_as<void>;
    { Policy::push_task(ts, fn, arg, wid) } -> std::same_as<bool>;
};

/**
 * @brief Main PHY module class managing PHY instances and message processing
 *
 * The PHY_module class is responsible for managing multiple PHY instances,
 * handling message routing, tick generation, and coordinating communication
 * between MAC and PHY layers.
 */
class PHY_module {
public:
    /**
     * @brief Destructor
     */
    ~PHY_module();

    /**
     * @brief Constructor
     * @param node_config YAML configuration node containing module settings
     */
    PHY_module(yaml::node node_config);

    PHY_module(const PHY_module&)            = delete;
    PHY_module& operator=(const PHY_module&) = delete;

    /**
     * @brief Move constructor
     * @param other PHY_module instance to move from
     *
     * NOTE: task_pool_ and l1_admission_ are intentionally omitted from the
     * initializer list. nv::SlotTaskPool contains std::atomic and std::mutex
     * members and l1_admission_ contains std::atomic members; neither is
     * moveable, so moving them would not compile. The default-constructed
     * state (all counters zero, bitmaps clear) is the correct initial state for
     * a freshly moved-to instance. PHY_module must only be move-constructed
     * before any tasks are in-flight; moving a live instance would leave the new
     * object with stale-zero counters while the source retains the real state.
     * The low-priority non-slot executor follows the same rule: the move path
     * preserves its configuration and recreates an empty executor bound to the
     * moved-to module, but moving while that worker owns queued descriptors is
     * not supported.
     */
    PHY_module(PHY_module&& other) :
        transport_wrapper_(std::move(other.transport_wrapper_)),
        thread_(std::move(other.thread_)),
        phy_instances_(std::move(other.phy_instances_)),
        phy_refs_(std::move(other.phy_refs_)),
        epoll_ctx_p(std::move(other.epoll_ctx_p)),
        thread_cfg_(std::move(other.thread_cfg_)),
        dl_tbs_queue_(std::move(other.dl_tbs_queue_)),
        tick_updater_(std::move(other.tick_updater_)),
        callbacks_(std::move(other.callbacks_)),
        tti_module_(std::move(other.tti_module_)),
        dl_tb_location_(std::move(other.dl_tb_location_)),
        lbrm_(std::move(other.lbrm_)),
        gps_alpha_(std::move(other.gps_alpha_)),
        gps_beta_(std::move(other.gps_beta_)),
        ul_cqi_(std::move(other.ul_cqi_)),
        test_type(std::move(other.test_type)),
        ss_curr(std::move(other.ss_curr)),
        tti_event_count(std::move(other.tti_event_count)),
        allowed_tick_error(std::move(other.allowed_tick_error)),
        prepone_h2d_copy_(std::move(other.prepone_h2d_copy_)),
        rssi_(std::move(other.rssi_)),
        cell_group_(std::move(other.cell_group_)),
        dtx_thresholds_(std::move(other.dtx_thresholds_)),
        dtx_thresholds_pusch_(std::move(other.dtx_thresholds_pusch_)),
        server_addr(std::move(other.server_addr)),
        target_node(std::move(other.target_node)),
        enable_se_sync_cmd(std::move(other.enable_se_sync_cmd)),
        current_tick_list_(std::move(other.current_tick_list_)),
        l1_slot_ind_tick_(std::move(other.l1_slot_ind_tick_)),
        l2a_start_tick_(std::move(other.l2a_start_tick_)),
        l2a_end_tick_(std::move(other.l2a_end_tick_)),
        last_fapi_msg_tick_(std::move(other.last_fapi_msg_tick_)),
        new_slot_(std::move(other.new_slot_)),
        startup_boot_complete_(std::move(other.startup_boot_complete_)),
        is_ul_slot_(std::move(other.is_ul_slot_)),
        is_dl_slot_(std::move(other.is_dl_slot_)),
        is_csirs_slot_(std::move(other.is_csirs_slot_)),
        slot_message_storage_(std::move(other.slot_message_storage_)),
#ifdef ENABLE_FAPI_STORE_REPLAY
        nonslot_dispatch_state_(std::move(other.nonslot_dispatch_state_)),
        ul_order_scratch_(std::move(other.ul_order_scratch_)),
        fapi_msg_rx_window_(other.fapi_msg_rx_window_),
#endif
        // group_command_(std::move(other.group_command_))
        current_slot_cmd_index(other.current_slot_cmd_index),
        slot_command_array(std::move(other.slot_command_array)),
        num_cells_active(other.num_cells_active),
        total_cell_num(other.total_cell_num),
        curr_slot_fapi_num(other.curr_slot_fapi_num),
        next_slot_fapi_num(other.next_slot_fapi_num),
        allowed_fapi_latency(other.allowed_fapi_latency),
#ifdef ENABLE_L2_SLT_RSP
        active_cell_bitmap(std::move(other.active_cell_bitmap)),
        fapi_eom_rcvd_bitmap(std::move(other.fapi_eom_rcvd_bitmap)),
        cached_cell_bitmap(other.cached_cell_bitmap),
#else
        slot_msgs_received(std::move(other.slot_msgs_received)),
        num_msgs(other.num_msgs),
        ss_last(std::move(other.ss_last)),
#endif
        cell_update_cb_fn(std::move(other.cell_update_cb_fn)),
        current_tick_(other.current_tick_),
        ipc_sync_mode(std::move(other.ipc_sync_mode)),
        first_dl_slot_(std::move(other.first_dl_slot_)),
        first_ul_slot_(std::move(other.first_ul_slot_)),
        config_options_(std::move(other.config_options_)),
        bfwCoeff_mem_info(std::move(other.bfwCoeff_mem_info)),
        timer_thread_wakeup_threshold_(std::move(other.timer_thread_wakeup_threshold_)),
        l2a_allowed_latency_(std::move(other.l2a_allowed_latency_)),
        fapi_config_check_mask_(std::move(other.fapi_config_check_mask_)),
        ch_proc_seg_indexes(std::move(other.ch_proc_seg_indexes)),
        ch_proc_seg_timelines(std::move(other.ch_proc_seg_timelines)),
#ifdef ENABLE_L2_SLT_RSP
        cell_limit_errors_(std::move(other.cell_limit_errors_)),
        group_limit_errors_(std::move(other.group_limit_errors_))
#endif
    {
        // Replace pointer to parent module in PHY instances, since that
        // module no longer exists...
        for(auto& phy : phy_instances_)
        {
            phy->set_module(*this);
        }

        // Old module does not exist, remap the transport fd event callback.
        std::unique_ptr<member_event_callback<PHY_module>> mcb_p(new member_event_callback<PHY_module>(this, &PHY_module::msg_processing));
        for(phy_mac_transport* ptransport : transport_wrapper_.get_transports())
        {
            ptransport->set_reset_callback(phy_module_reset_callback, this);
            epoll_ctx_p->add_fd(ptransport->get_fd(), mcb_p.get());
        }
        msg_mcb_p = std::move(mcb_p);
        tti_module_.set_module(*this);
#ifdef ENABLE_FAPI_STORE_REPLAY
        move_nonslot_lp_worker_from(other);
#endif

        tick_logger        = other.tick_logger;
        slot_latency       = other.slot_latency;
        other.slot_latency = nullptr;
        other.tick_logger  = nullptr;
    }

    /**
     * @brief Get references to all PHY instances
     * @return Vector of PHY instance references
     */
    std::vector<PHY_instance_ref>& PHY_instances() { return phy_refs_; }

    /**
     * @brief Start the PHY module thread
     *
     * Initiates the PHY_module processing thread that handles message
     * routing and coordination between MAC and PHY instances.
     */
    void start();

    /**
     * Stop the PHY module
     *
     * Signals the module thread and tick generator to stop.
     */
    void stop();

    /**
     * @brief Join the PHY module thread
     *
     * Blocks until all PHY instances have completed their execution.
     */
    void join();

    /**
     * @brief Get transport instance for a specific cell
     * @param cell_id Cell identifier
     * @return Reference to the PHY-MAC transport for the specified cell
     */
    phy_mac_transport& transport(int cell_id) { return transport_wrapper_.get_transport(cell_id); }

    // Called by the slot owner, before submission or after SRS can no longer write to nvIPC.
    void release_srs_indication_buffers(slot_command_api::srs_params& params,
                                        const slot_command_api::slot_indication& slot) noexcept;

    /**
     * @brief Get the transport wrapper instance
     * @return Reference to the transport wrapper managing all transports
     */
    phy_mac_transport_wrapper& transport_wrapper() { return transport_wrapper_; }

    /**
     * @brief Reset a transport connection
     * @param transp Pointer to the transport to reset
     * @return Status code (0 for success)
     */
    int reset_transport(phy_mac_transport* transp);

    /**
     * @brief Store one message into non-slot or slot storage.
     * @param msg Message descriptor to store.
     * @param slot_u32 Absolute slot for slot-scoped messages, or
     * `SFN_SLOT_INVALID` for non-slot messages.
     * @return true if the message is accepted by the target storage, false otherwise.
     * @note For non-slot messages, replaced buffers can be released via transport.
     */
    [[nodiscard]] bool store_message(const phy_mac_msg_desc& msg, uint32_t slot_u32);

private:
    /**
     * @brief Resolve the ring entry for an absolute SFN/slot.
     * @param slot_u32 Absolute slot encoded as SFN/slot u32.
     * @return Reference to the mapped slot-message storage entry.
     * @note Uses modulo mapping with `SLOT_STORAGE_DEPTH`; different absolute
     * slots can map to the same ring entry across time.
     * @thread_safety Called from the msg-processing thread only.
     */
    [[nodiscard]] FapiSlotMessageStorage& slot_message_storage(const uint32_t slot_u32);
    /**
     * @brief Convert a packed slot to its ring-buffer index.
     *
     * Combines `slot_index_from_u32()` and the modulo-SLOT_STORAGE_DEPTH step
     * that every call site repeats.  The current numerology is read from
     * `tick_updater_.mu_highest_` each call, matching the existing per-site pattern.
     *
     * @param packed_slot Packed SFN/slot value.
     * @return Ring index in [0, SLOT_STORAGE_DEPTH).
     */
    [[nodiscard]] RingIdx ring_idx_from_slot(PackedSlot packed_slot) const noexcept;
    /**
     * @brief Resolve the non-slot message storage for a given cell.
     * @param cell_id Zero-based cell index; must be less than the configured
     *                cell count (bounds-checked via `at()`).
     * @return Reference to the `FapiNonSlotMessageStorage` owned by that cell.
     * @thread_safety Called from the msg-processing thread only.
     */
#ifdef ENABLE_FAPI_STORE_REPLAY
    [[nodiscard]] FapiNonSlotMessageStorage& non_slot_message_storage(const uint16_t cell_id)
    {
        return nonslot_dispatch_state_.message_storage.at(cell_id);
    }
#endif

    /**
     * @brief Main thread function for PHY module processing
     */
    void thread_func();

    /**
     * @brief Process incoming messages from transport layer
     */
    void msg_processing();

    /**
     * @brief Thread function for cell configuration updates
     * @param arg Pointer to PHY_module instance
     * @return void pointer (unused)
     */
    static void* cell_update_thread_func(void* arg);

    /**
     * @brief Thread function for SFN/slot synchronization commands
     * @param arg Pointer to PHY_module instance
     * @return void pointer (unused)
     */
    static void* sfn_slot_sync_cmd_thread_func(void* arg);

    /**
     * @brief Receive a message from transport
     * @return true if message was received successfully, false otherwise
     */
    bool recv_msg();
    /**
     * @brief Drain the transport receive queue, classify each message, and
     *        place it in the appropriate storage (slot or non-slot).
     * @note  Replaces recv_msg() when ENABLE_FAPI_STORE_REPLAY=ON.
     *        Triggers EOM-complete and per-slot task dispatch internally.
     *        Returns once the receive ring is empty.
     * @thread_safety Called exclusively from the msg-processing thread.
     */
    void process_fapi_messages();
    /**
     * @brief Handle a CONFIG/START/STOP message offloaded to the nonslot_lp worker.
     * @param[in,out] smsg Non-slot message descriptor; ownership is transferred to
     *                     the worker on success (see enqueue_nonslot_lp_work()), or
     *                     released here (via ERROR.ind + rx_release) on rejection.
     * @note Decrements tti_event_count in non-per-slot sync mode -- non-slot
     *       CONFIG/START/STOP must not consume the per-cell slot-sync budget.
     * @thread_safety Called from the msg-processing thread only.
     */
    void dispatch_parallel_nonslot_rx(phy_mac_msg_desc& smsg);
    /**
     * @brief Store a non-slot message not handled by the parallel offload path,
     *        then drain any non-slot messages now pending for its cell.
     * @param[in,out] smsg Message descriptor received from the transport layer.
     * @param[in] ss_msg   Slot identifier; expected to equal SFN_SLOT_INVALID.
     * @thread_safety Called from the msg-processing thread only.
     */
    void dispatch_stored_nonslot_rx(phy_mac_msg_desc& smsg, sfn_slot_t ss_msg);
    /**
     * @brief Validate the sending cell, then dispatch a control-lane message
     *        (SLOT.ind / SLOT.resp / ERROR.ind) inline -- no on_msg() needed.
     * @param[in,out] smsg Message descriptor; released here (Path B never places
     *                     control-lane messages in slot storage).
     * @param[in] ss_msg   SFN/slot decoded from @p smsg.
     * @note run_slot_boundary_reset() is invoked here (after rx_release), not
     *       inside handle_slot_indication()/handle_slot_response_eom(), so its
     *       ordering relative to the release stays identical for both message
     *       types.
     * @thread_safety Called from the msg-processing thread only.
     */
    void dispatch_control_lane_msg(phy_mac_msg_desc& smsg, sfn_slot_t ss_msg);
    /**
     * @brief SLOT.indication body: deferred prior-slot finalize, advance
     *        ss_curr, commit the staged active-cell bitmap, and drain the
     *        offload PRACH reconfig handover.
     * @param[in] cell_id Validated sending cell (only used for logging here).
     * @param[in] ss_msg  SFN/slot decoded from the SLOT.ind message.
     * @thread_safety Called from the msg-processing thread only.
     */
    void handle_slot_indication(std::size_t cell_id, sfn_slot_t ss_msg);
    /**
     * @brief SLOT.response EOM-complete gate: ring-rebound/ring-reuse/straggler
     *        checks, sentinel arm, DLC accumulate, EOM-bitmap update, and dispatch
     *        to enqueue_channel_tasks() (store ready) or close_unbound_slot_at_eom()
     *        (store not ready) when all active cells have reported.
     * @param[in] cell_id Validated sending cell.
     * @param[in] ss_msg  SFN/slot decoded from the SLOT.resp message.
     * @thread_safety Called from the msg-processing thread only.
     */
    void handle_slot_response_eom(std::size_t cell_id, sfn_slot_t ss_msg);
    /**
     * @brief Close an EOM-complete ring slot whose message store isn't ready
     *        (empty slot, or degraded from a dropped/ring-collided payload).
     * @param[in] ring_idx_sr    Ring index for this slot (ring_idx_from_slot(ss_msg.u32)).
     * @param[in] ss_msg         SFN/slot being closed.
     * @param[in,out] msg_slot_store Slot's message storage entry (already fetched
     *                               by the caller for the store-ready check).
     * @note No-ops (leaves cleanup to the completion path) when the ring is
     *       still owned by draining tasks from an older occupant, or when it has
     *       already been rebound to a newer, still-live slot.
     * @thread_safety Called from the msg-processing thread only.
     */
    void close_unbound_slot_at_eom(RingIdx ring_idx_sr, sfn_slot_t ss_msg, FapiSlotMessageStorage& msg_slot_store);
    /**
     * @brief Payload-lane dispatch: direct-C-plane stale gate, store_slot_message(),
     *        ingest telemetry, and UL_TTI/TX_DATA post-store side effects.
     * @param[in,out] smsg Message descriptor received from the transport layer.
     * @param[in] ss_msg   SFN/slot decoded from @p smsg.
     * @thread_safety Called from the msg-processing thread only.
     */
    void dispatch_payload_msg(phy_mac_msg_desc& smsg, sfn_slot_t ss_msg);
    /**
     * @brief Direct-C-plane late-payload gate for one payload-lane message.
     *
     * Same handling as the legacy phy::check_sfn_slot(): a message later than
     * allowed_fapi_latency is dropped and reported to L2 with ERROR.indication
     * (DL_TTI/UL_TTI: SFN_OUT_OF_SYNC, UL_DCI/TX_DATA: MSG_INVALID_SFN). L1 keeps running.
     * @param[in,out] smsg Message descriptor; released here on Dropped.
     * @param[in] ss_msg   SFN/slot decoded from @p smsg.
     * @param[in] ring_idx_payload ring_idx_from_slot(ss_msg.u32), precomputed by the caller.
     * @return Keep to proceed to store_slot_message(); Dropped to skip to the
     *         next message. Return value must be checked.
     * @thread_safety Called from the msg-processing thread only.
     */
    [[nodiscard]] StaleCplaneOutcome try_drop_stale_direct_cplane_payload(
        phy_mac_msg_desc& smsg, sfn_slot_t ss_msg, RingIdx ring_idx_payload);
    /**
     * @brief Validate a stored UL_TTI.request's minimum length, and -- when it
     *        carries at least one PDU -- arm the ring sentinel if needed and
     *        accumulate its ULC C-plane task.
     * @param[in] smsg   Already-stored UL_TTI.request descriptor.
     * @param[in] ss_msg SFN/slot decoded from @p smsg.
     * @thread_safety Called from the msg-processing thread only.
     */
    void ingest_ul_tti_cplane(const phy_mac_msg_desc& smsg, sfn_slot_t ss_msg);
    /**
     * @brief Path B ring-buffer-aware ERROR.ind recovery.
     *
     * Resets ring slot state for @p ss_msg, releases all stored FAPI payload
     * messages for that slot, resets the slot boundary (targeting ring_idx(N)
     * before ss_curr advances), then advances ss_curr to N+2 so that any
     * stale payload messages arriving after the reset are dropped by the
     * lag/lead window check in store_slot_message().
     *
     * @note Must be called BEFORE set_curr_sfn_slot() — see ordering comment
     *       in implementation.
     * @param cell_id Cell that sent the ERROR.ind.
     * @param ss_msg  SFN/slot of the errored slot.
     * @thread_safety Called from the msg-processing thread only.
     */
    void handle_error_ind_path_b(std::size_t cell_id, sfn_slot_t ss_msg);
    /**
     * @brief Store a non-slot FAPI message (e.g. CONFIG.request, START.request)
     *        in per-cell non-slot storage for deferred processing.
     * @param smsg   Message descriptor received from the transport layer.
     * @param ss_msg Slot identifier associated with the message; expected to
     *               equal SFN_SLOT_INVALID for non-slot messages.
     * @return true  if the message was accepted and stored successfully;
     *         false if the cell index is out of range or the message type is
     *               not recognised as a non-slot message.
     * @thread_safety Called from the msg-processing thread only.
     */
    [[nodiscard]] bool store_non_slot_message(phy_mac_msg_desc& smsg, sfn_slot_t ss_msg);
    /**
     * Store a slot-associated FAPI message (e.g. DL_TTI.request, UL_TTI.request)
     * in the ring-buffer slot storage for task handling after EOM-complete.
     * @param[in,out] smsg   Message descriptor received from the transport layer;
     *                       released here unless the outcome is Stored.
     * @param[in]     ss_msg Packed SFN/slot value identifying the target slot entry.
     * @return Stored when the message is in its slot ring entry;
     *         DroppedUncommittedCell when its cell is not in the slot's fixed
     *         committed snapshot (the cell is still marked produced);
     *         Dropped for any other rejection (out of accept window, ring
     *         conflict, invalid cell, storage full). Return value must be checked.
     * @thread_safety Called from the msg-processing thread only.
     */
    [[nodiscard]] StoreSlotOutcome store_slot_message(phy_mac_msg_desc& smsg, sfn_slot_t ss_msg);
    /**
     * @brief Dispatch and clear stored non-slot messages for one cell.
     * @param cell_id Cell identifier whose non-slot storage is consumed.
     * @note Dispatches via `on_msg()` and clears storage after this pass to
     * avoid duplicate handling in subsequent iterations.
     * @thread_safety Called from the msg-processing thread.
     */
    void process_pending_non_slot_messages(uint16_t cell_id);

#ifdef ENABLE_FAPI_STORE_REPLAY
    /**
     * @brief Transfer a CONFIG/START/STOP descriptor to the low-priority non-slot worker.
     * @param smsg RX descriptor owned by the caller on entry.
     * @return true when ownership is transferred; false when caller still owns @p smsg.
     * @note Called from the message-processing thread's dispatch path for the parallel
     *       non-slot messages (CONFIG/START/STOP).
     */
    [[nodiscard]] bool enqueue_nonslot_lp_work(phy_mac_msg_desc& smsg);
    /**
     * @brief Start the low-priority non-slot worker.
     * @note Called from @c start() only when @c ENABLE_FAPI_STORE_REPLAY is enabled.
     */
    void start_nonslot_lp_worker();
    /**
     * @brief Stop the low-priority non-slot worker and release queued descriptors.
     * @note Called after msg-processing quiesces, and defensively from the destructor.
     */
    void stop_nonslot_lp_worker();
    /**
     * @brief Recreate the non-slot executor after @c PHY_module move construction.
     * @param other Source module that still owns the pre-move executor configuration.
     * @note The executor is intentionally non-movable, so the moved-to module
     *       constructs a fresh empty executor bound to itself.
     */
    void move_nonslot_lp_worker_from(PHY_module& other);
    /**
     * @brief Install the low-priority non-slot worker: SCHED_OTHER on AppConfig's low_priority_core.
     *        A stale nonslot_lp_thread_config key in the YAML is ignored.
     *        Turns the FAPI rx window on when msg_processing runs on low_priority_core.
     * @param node_config L2 adapter YAML node containing message/timer thread config.
     * @throws std::runtime_error (after a fatal log) if low_priority_core is the
     *         timer_thread core but not the msg_processing core.
     */
    void init_nonslot_lp_thread_config(yaml::node node_config);
    /**
     * @brief After a drain that emptied the ring, sleep until the receive window
     *        says to wake, or return at once to keep polling.
     * @thread_safety Msg-processing thread only.
     * @note Blocks for up to ~0.8 slot (relative sleep on CLOCK_MONOTONIC); EINTR returns early.
     */
    void sleep_in_rx_window();
    /**
     * Log a slot the FAPI rx window gave up on: no EOM from every active cell by the next
     * tick + FapiMsgRxWindow::EOM_GRACE. Warns with the first missing committed cell and the
     * missing mask; a slot with no committed cell missing (cell startup, stale message) is
     * logged at INFO only.
     * @param[in] slot_u32 Packed SFN/slot that was given up.
     */
    void report_given_up_slot(uint32_t slot_u32);
    /**
     * @brief Publish staged active-cell state for future slots.
     */
    void commit_staged_active_cell_bitmap() noexcept;
    /**
     * @brief Snapshot committed active-cell state into the ring slot being armed.
     * @param packed_slot Packed SFN/slot for the ring entry being prepared.
     */
    void snapshot_active_cell_state(PackedSlot packed_slot) noexcept;
#endif
    /**
     * @brief Process and clear all slot-message ring entries marked ready.
     * @note Iterates the slot-message ring and consumes only entries whose
     *       `ready()` flag is set.  Dispatches each stored descriptor to
     *       `on_msg()`, releases the NVIPC buffer when ownership is returned,
     *       and clears the ring entry metadata for reuse.
     * @thread_safety Called from the msg-processing thread only.
     */
    /**
     * @brief Execute slot-boundary side effects common to SLOT.ind and
     *        EOM-complete events.
     * @param slot_end_rcvd true when triggered by an EOM-complete event
     *                      (calls process_phy_commands() with true and resets
     *                      the EOM bitmap and slot-state flags);
     *                      false when triggered by a SLOT.indication.
     * @note Resets fapi_eom_rcvd_bitmap, tti_event_count, and the
     *       new_slot/is_ul_slot/is_dl_slot/is_csirs_slot flags.
     * @thread_safety Called from the msg-processing thread only.
     */
    void run_slot_boundary_reset(bool slot_end_rcvd);
    /**
     * @brief Dispatch a message that bypasses slot storage entirely.
     * @param msg Message descriptor received from the transport layer;
     *            identified by is_immediate_non_slot_msg() before this call.
     * @note Adjusts tti_event_count in non-per-slot sync mode, validates
     *       cell_id, invokes on_msg(), and releases the NVIPC buffer when
     *       the PHY does not retain ownership.
     * @thread_safety Called from the msg-processing thread only.
     */
    void process_immediate_non_slot_msg(phy_mac_msg_desc& msg);

    /**
     * @brief Check if time threshold has been exceeded
     * @param time_ns Time in nanoseconds
     * @param slot_num Slot number
     * @param is_ul true for uplink, false for downlink
     * @return true if threshold exceeded, false otherwise
     */
    bool check_time_threshold(std::chrono::nanoseconds, uint16_t, bool);

    // =========================================================================
    // nvphy FAPI tasks — shared
    // =========================================================================

    /**
     * @brief Guard the ring slot at the start of each slot.
     * Checks @c task_pool_.tasks_in_flight[ring_idx] and stores
     * @c SlotTaskPool::SLOT_TASK_SENTINEL to arm the counter when the ring slot is idle.
     * A short burst of live-task ring reuse is dropped with warnings; persistent reuse
     * remains fatal to avoid hiding a stuck task.
     * @param slot_u32 Packed SFN/slot for this slot.
     */
    void reset_for_slot(uint32_t slot_u32);

    /**
     * @brief Completion callback for C-plane batch tasks (all-tasks counter only).
     *
     * Decrements @c task_pool_.tasks_in_flight[ring_idx]. When it reaches 0 every task
     * (channel-aggr + C-plane) is done, so @c finalize_slot_cleanup(ring_idx) releases the
     * stored FAPI messages. Never touches @c channel_tasks_in_flight — publish is driven by
     * the channel path (@c on_slot_channel_aggr_complete).
     *
     * @param ring_idx Ring slot index.
     * @param packed_slot Packed SFN/slot for message release.
     */
    void on_slot_channel_task_complete(RingIdx ring_idx, PackedSlot packed_slot);

    /**
     * @brief Completion callback for channel-aggr tasks (two-counter path).
     *
     * Decrements BOTH @c channel_tasks_in_flight[ring_idx] and @c tasks_in_flight[ring_idx].
     * When the channel counter reaches 0 (all channel-aggr tasks done, independent of
     * C-plane) it calls @c publish_slot_command(ring_idx). When the all-tasks counter reaches
     * 0 it calls @c finalize_slot_cleanup(ring_idx). C-plane batches use
     * @c on_slot_channel_task_complete instead and never touch the channel counter.
     *
     * @param ring_idx Ring slot index.
     * @param packed_slot Packed SFN/slot for message release.
     */
    void on_slot_channel_aggr_complete(RingIdx ring_idx, PackedSlot packed_slot);

    /**
     * @brief Publish the U-plane slot command to cuphydriver (fires at channel-done).
     *
     * The l1_enqueue_phy_work + telemetry half of the slot publish.
     * Safe to run while a C-plane batch is still live: the redundant SlotRefTs write was
     * removed from the direct-mode enqueue, so this no longer races the C-plane send.
     * Handles the empty-slot (channel_array_size == 0) case itself.
     *
     * @param ring_idx Ring slot index used to look up slot_cmd_idx and slot_u32.
     */
    void publish_slot_command(RingIdx ring_idx);

    /**
     * @brief Publish the slot command, then send one ERROR.indication per
     *        (cell, request) with PDUs dropped for an L1 limit.
     *
     * Must run once per slot, after every channel of the slot has been parsed
     * and before the slot's stored FAPI messages are released.
     *
     * @param ring_idx Ring slot index.
     */
    void on_slot_channels_parsed(RingIdx ring_idx);

    /**
     * @brief Per-slot cleanup, deferred to all-tasks-done (channel + C-plane).
     *
     * Per-PHY reset_slot(false) + release_stored_slot_messages. Runs only after every
     * task (incl. C-plane, the last stored-FAPI reader) has finished.
     *
     * @param ring_idx Ring slot index.
     * @param packed_slot Packed SFN/slot for message release.
     */
    void finalize_slot_cleanup(RingIdx ring_idx, PackedSlot packed_slot);

#ifdef ENABLE_FAPI_STORE_REPLAY
    /**
     * @brief Capture EOM-derived fields into @c slot_telemetry_[ring_idx] and
     *        stamp @c slot_command_array[slot_cmd_idx].tick_original. Msg
     *        thread only.
     * @param[in] ring_idx     Per-ring snapshot index to populate.
     * @param[in] ss_curr      SFN/slot reaching EOM.
     * @param[in] slot_cmd_idx Slot-command-array index for this slot.
     */
    void stash_slot_telemetry_for_worker_publish(RingIdx    ring_idx,
                                                 sfn_slot_t ss_curr,
                                                 uint32_t   slot_cmd_idx);

    /**
     * @brief Per-ring telemetry stamp for one payload msg at ingestion.
     *
     * Sets slot-type flags per @p msg_id and @c is_csirs_slot from @p has_csirs
     * (caller reads the store-time sidecar — no payload walk here).
     *
     * @param[in] ss_msg    SFN/slot of the message.
     * @param[in] msg_id    FAPI msg_id.
     * @param[in] has_csirs True when this DL_TTI carries CSI-RS (sidecar).
     */
    void stamp_ring_telemetry_on_ingest(sfn_slot_t ss_msg,
                                        int32_t    msg_id,
                                        bool       has_csirs = false);

    /**
     * @brief Rebind a ring entry to @p slot_u32, resetting the storage binding and
     *        the coupled per-ring telemetry snapshot together in one owner so the
     *        two cannot desync.
     * @param[in] slot_u32  Absolute packed slot (upper 16 bits SFN, lower 16 slot).
     * @return The storage bind outcome; the telemetry snapshot is cleared on
     *         FreshBind / Rebound (i.e. any outcome other than AlreadyBound).
     */
    [[nodiscard]] FapiSlotMessageStorage::BindOutcome bind_ring_slot(uint32_t slot_u32);
#endif

    /**
     * Report a slot that l1_enqueue_phy_work() rejected with
     * @c L1_ENQUEUE_ERR_OBJ_UNAVAILABLE: one ERROR.indication per carrier.
     *
     * A send that throws is logged and the remaining PHY instances still report,
     * so no exception reaches the caller (a driver worker on the task-based path).
     *
     * @param[in] slot       Slot the driver rejected.
     * @param[in] is_ul_slot true reports against UL_TTI.request, false against DL_TTI.request.
     */
    void send_l1_enqueue_error_indications(const slot_command_api::slot_indication& slot,
                                           bool is_ul_slot) noexcept;

    /**
     * @brief Handle a slot with no channel tasks (n_dl_tasks + n_ul_tasks == 0 at EOM).
     * Drops the sentinel, resets PHY instances without submitting a driver command.
     * @param slot_u32 Packed SFN/slot.
     */
    void submit_slot_command_empty(uint32_t slot_u32);

    /**
     * @brief EOM path: fire C-plane batches, then enqueue DL/UL channel-aggr tasks.
     *
     * Called from the msg-processing thread once the EOM gate fires (all
     * active cells have delivered SLOT.response). Order:
     *
     *   1. Wire early C-plane DL/UL slot maps. @c plan_and_fire_eom_batches
     *      even-splits pending cells into @c min(N, W) batches;
     *      @c fire_cplane_batch pushes each batch (DL C-plane onto the DL
     *      TaskList, optionally pinned; UL C-plane onto the UL TaskList,
     *      never pinned).
     *   2. @c arm_tx_data_h2d (CPU count + arm; no CUDA).
     *   3. Push one worker task per active DL channel (PDSCH, CSI-RS, PDCCH,
     *      SSB, DL_BFW) onto the DL pool, then push UL L2A channel-aggr
     *      (PUSCH, PRACH, PUCCH, SRS, UL_BFW) onto the same DL pool with
     *      @c INVALID_WORKER_ID. UL C-plane batches stay on the UL pool.
     *   4. Drop both sentinels. Channel-aggr count is added to
     *      @c tasks_in_flight (already includes C-plane batches) and to
     *      @c channel_tasks_in_flight.
     *
     * When @c channel_tasks_in_flight drains, @c publish_slot_command
     * enqueues U-plane work independent of C-plane. When @c tasks_in_flight
     * drains, @c finalize_slot_cleanup releases stored FAPI. Either step
     * runs inline here if its set already drained, else from the last
     * completing task. No serial replay runs on the msg thread.
     *
     * @param[in] ss_curr Packed SFN/slot of the slot that just reached EOM.
     * @thread_safety Must be called from the PHY_module message-processing thread only.
     */
    void enqueue_channel_tasks(sfn_slot_t ss_curr);

    /**
     * @brief Channel masks and slot type after one EOM PDU-count scan.
     *
     * Masks are the values after the channel_idx re-read, not the raw FAPI counts.
     * PDCCH-DL and UL_DCI presence stay inside the scan; they only feed prime.
     */
    struct SlotChannelScan final
    {
        uint32_t     active_dl_ch_mask{}; ///< DL channel bits registered on the slot command.
        uint32_t     active_ul_ch_mask{}; ///< UL channel bits registered on the slot command.
        bool         has_dl_bfw{};        ///< DL BFW present after the both-BFW drop.
        bool         has_ul_bfw{};        ///< UL BFW present after the both-BFW drop.
        SlotTypeMask slot_type{SlotTypeMask::NONE}; ///< DL/UL/CSI-RS classification for slot_type_from_mask.
    };

    /**
     * @brief Scan stored FAPI counts, prime the current slot command, and classify the slot.
     *
     * Primes slot_command_array[current_slot_cmd_index]. Does not advance that index.
     *
     * @param[in] ss_curr Packed SFN/slot of the slot that just reached EOM.
     * @return Masks after the channel_idx re-read, the BFW flags, and slot_type.
     *         Discarding the result enqueues or parses the wrong channels.
     * @thread_safety Must be called from the PHY_module message-processing thread only.
     */
    [[nodiscard]] SlotChannelScan scan_and_prime_slot_channels(sfn_slot_t ss_curr);

    /**
     * @brief Start the slot's L1-limit admission, and plan its quotas from the
     *        stored DL_TTI, UL_DCI and UL_TTI messages when admission is enabled.
     *
     * Must run before any channel of the slot is parsed.
     *
     * @param[in] ring_idx   Ring slot index.
     * @param[in] slot_store The slot's stored FAPI messages.
     */
    void plan_l1_admission(RingIdx ring_idx, const FapiSlotMessageStorage& slot_store) noexcept;

    /**
     * @brief Finish an L2SA slot on the message thread.
     *
     * Called only when driver_ == nullptr and test_type == kTestTypeL2AdapterStandalone.
     * Parses every active channel into the captured slot command, publishes that command
     * into SimulatePhyDriver, releases stored FAPI, and stores tasks_in_flight as 0.
     *
     * @param[in] ss_curr Packed SFN/slot of the slot that just reached EOM.
     * @thread_safety Must be called from the PHY_module message-processing thread only.
     */
    void complete_standalone_slot(sfn_slot_t ss_curr);

    /**
     * @brief Drop a direct C-plane slot whose FAPI input arrived too late to launch.
     *
     * Startup warm-up slots and slots whose @p slot_interval exceeds
     * @c kMaxDirectCplaneStaleSlotInterval are dropped and the ring is fully reset.
     * After @c kMaxDirectCplaneConsecutiveStaleDrops consecutive non-startup drops the
     * ring is left untouched and a fatal logged. Must be called before any C-plane batch
     * is fired for the slot so zeroing the counters cannot race a task completion.
     * @param ss_curr Packed SFN/slot reaching EOM.
     * @param ring_idx Ring index for @p ss_curr.
     * @param slot_interval FAPI latency (in slots) snapshotted under tick_lock.
     * @param ss_tick_snapshot SFN/slot tick snapshot, diagnostics only.
     * @param curr_tick_snapshot current_tick_ snapshot, diagnostics only.
     * @return @c true if the slot was dropped and the caller must return; @c false to proceed.
     */
    [[nodiscard]] bool try_drop_stale_direct_cplane_slot(sfn_slot_t               ss_curr,
                                                         RingIdx                   ring_idx,
                                                         uint32_t                 slot_interval,
                                                         sfn_slot_t               ss_tick_snapshot,
                                                         std::chrono::nanoseconds curr_tick_snapshot);

    /**
     * @brief Slot-boundary backstop — force-complete a prior slot whose active-cell EOM
     * never fired (mirrors the SLOT.ind branch of the legacy recv_msg loop).
     *
     * Invoked on every SCF_FAPI_SLOT_INDICATION for the slot whose window just closed. If
     * that slot still holds a pure @c SLOT_TASK_SENTINEL (armed but no EOM), whatever was
     * accumulated is enqueued (or replayed/released when the store was dropped). A slot the
     * active-cell EOM already fired has had its sentinel replaced by the real task count and
     * is skipped, so this never double-fires. This guarantees every armed slot is released
     * within one slot boundary, independent of the active-cell snapshot being complete.
     * @param prior_slot_u32 Packed SFN/slot of the slot whose window just closed.
     */
    void finalize_slot_on_boundary(uint32_t prior_slot_u32);

    // =========================================================================
    // DL task framework
    // =========================================================================

    /**
     * @brief Accumulate a per-cell DL C-plane entry for EOM batch scheduling.
     *
     * Called from the msg-processing thread on each SLOT.response, before
     * the global EOM gate. Locates this cell's DL_TTI.req and UL_DCI.req,
     * sets @c dlc_accumulated_bitmap (including PDU-empty deliveries, as a
     * duplicate-SLOT.resp guard), stores per-cell data in
     * @c dlc_task_args[ring_idx * MAX_CELLS_PER_SLOT + cell_id], and appends
     * @p cell_id onto @c CplaneBatchAccum in arrival order.
     *
     * EOM planning in @c enqueue_channel_tasks even-splits pending cells
     * into @c min(N, W_dl) DL batches. @c tasks_in_flight is incremented
     * by 1 per batch in @c fire_cplane_batch, not here.
     *
     * @param[in] cell_id FAPI cell identifier (0 … MAX_CELLS_PER_SLOT-1).
     * @param[in] ss_curr Packed SFN/slot of the current slot.
     * @thread_safety Must be called from the PHY_module message-processing thread only.
     */
    void accumulate_dlc_for_cell(uint32_t cell_id, sfn_slot_t ss_curr);

    /**
     * @brief Framework iteration layer for PDSCH across all cells.
     *
     * Retrieves the slot's DL_TTI lane from slot_message_storage_[ctx.ring_idx],
     * iterates all stored DL_TTI.req messages, and filters for
     * DL_TTI_PDU_TYPE_PDSCH PDUs. Invoked from a worker thread via DL_DISPATCH_TABLE.
     *
     * @todo For each PDSCH PDU, call the per-cell PDSCH update function and
     *       write into slot_command_array[ctx.slot_cmd_idx] directly.
     * @param ctx  Read-only shared context captured at EOM.
     * @param ti   Worker TI for this L2A PDSCH aggr task; used to mark TB H2D launch.
     */
    void process_aggr_pdsch_channel(const DlAggrTaskArg& ctx, TaskInstrumentation& ti);

    /**
     * @brief Parallel DL aggregation handler for CSI-RS across all cells.
     *
     * Walks stored DL_TTI messages, precomputes PDSCH ordinals via
     * FapiSlotMessageStorage::dl_tti_has_pdsch_pdu for co-scheduling,
     * and calls scf_5g_fapi::apply_csirs_dl_aggr_slot_command_for_pdu
     * for every CSI-RS PDU.
     *
     * @note PDSCH co-scheduling uses dl_tti_has_pdsch_pdu() to determine
     *       whether the CSI-RS mirrors into PDSCH RrcDynPrms.
     * @param ctx  Read-only shared context captured at EOM.
     * @param ti   Worker TI for this L2A CSI-RS aggr task (unused; uniform dl_channel_fn_t).
     */
    void process_aggr_csirs_channel(const DlAggrTaskArg& ctx, TaskInstrumentation& ti);

    /**
     * @brief Framework iteration layer for PDCCH across all cells.
     * @todo For each DL_TTI PDCCH PDU and each UL_DCI message, call
     *       the per-cell PDCCH update function.
     * @param ctx  Read-only shared context captured at EOM.
     * @param ti   Worker TI for this L2A PDCCH aggr task (unused; uniform dl_channel_fn_t).
     */
    void process_aggr_pdcch_channel(const DlAggrTaskArg& ctx, TaskInstrumentation& ti);

    /**
     * @brief Runs the DL_TTI PDCCH aggregation pass for one slot.
     *
     * Extracted from process_aggr_pdcch_channel so the caller's null/empty
     * guards stay flat; uses an early return for the "no PDCCH registration"
     * case instead of an extra nesting level.
     *
     * @param ctx   Read-only shared context captured at EOM.
     * @param msgs  Non-null DL_TTI message array (caller guarantees msgs != nullptr).
     * @param n     Number of DL_TTI messages (caller guarantees n != 0).
     */
    void process_aggr_pdcch_dl_tti(const DlAggrTaskArg& ctx,
                                   const phy_mac_msg_desc* msgs, uint16_t n);

    /**
     * @brief Framework iteration layer for SSB across all cells.
     * @todo For each DL_TTI_PDU_TYPE_SSB PDU, populate pbch_group_params
     *       in cell_group_command.
     * @param ctx  Read-only shared context captured at EOM.
     * @param ti   Worker TI for this L2A SSB aggr task (unused; uniform dl_channel_fn_t).
     */
    void process_aggr_ssb_channel(const DlAggrTaskArg& ctx, TaskInstrumentation& ti);

    /**
     * @brief Framework iteration layer for DL beamforming weights across all cells.
     * @todo For each stored DL_BFW_CVI_REQUEST, call
     *       PHY_instances()[cell_id].get().on_dl_bfw_request().
     * @param ctx  Read-only shared context captured at EOM.
     * @param ti   Worker TI for this L2A DL-BFW aggr task (unused; uniform dl_channel_fn_t).
     */
    void process_aggr_dlbfw_channel(const DlAggrTaskArg& ctx, TaskInstrumentation& ti);

    /**
     * @brief Stage one cell's TX_DATA.req GPU/host/len into the ring (CPU-only).
     *
     * Called on the msg thread per TX_DATA.req arrival (before EOM).
     * DriverH2D: resolves the GPU TB pointer via @c l1_stage_tb_h2d and stores
     * {gpu, host, len, msg_buf}. L2StagedGpuData: stores the NVIPC GPU_DATA
     * pointer with host=null, len=0. Does not submit CUDA.
     *
     * @param cell_id   Physical cell ID of the arriving TX_DATA.req.
     * @param smsg      Message descriptor; msg_buf and data_buf fields are valid.
     * @param ring_idx  Ring slot index (slot % SLOT_STORAGE_DEPTH).
     * @param ss_msg    Packed SFN/slot of the message (already computed at call site).
     */
    void stage_tx_data_h2d(uint32_t cell_id, const phy_mac_msg_desc& smsg, RingIdx ring_idx, sfn_slot_t ss_msg);

    /**
     * Validate staged TX_DATA vs DL_TTI PDSCH and arm the ring.
     *
     * CPU-only count + arm. Called at EOM before L2A push so staged GPU TB
     * pointers are visible to PDSCH. Does not submit CUDA.
     *
     * When there is no PDSCH, or the TX_DATA vs PDSCH counts mismatch, the ring
     * is reset so PDSCH sees no staged TB pointers and skips.
     *
     * @param[in] ss_curr   Current slot SFN/slot.
     * @param[in] ring_idx  Ring slot index (slot % SLOT_STORAGE_DEPTH).
     */
    void arm_tx_data_h2d(sfn_slot_t ss_curr, RingIdx ring_idx);

    /**
     * @brief Clear per-ring TX_DATA staging (GPU/host TB pointers, counts).
     *
     * Staging only: the TX_DATA nvIPC buffers themselves stay in the slot store
     * until retire_tx_data_locked() releases them.
     *
     * @param[in] ring_idx  Ring slot index in [0, SLOT_STORAGE_DEPTH). No-op when
     *                      @p ring_idx is out of range.
     */
    void reset_txdata_h2d_state_for_ring(std::size_t ring_idx);

    /**
     * @brief Ring-entry lock for @p slot_u32's entry in @c slot_message_storage_.
     * @param[in] slot_u32  Absolute packed slot.
     * @return The mutex guarding that entry's binding and TX_DATA lane.
     */
    [[nodiscard]] std::mutex& ring_entry_mutex(uint32_t slot_u32) noexcept;

    /**
     * @brief Release the TX_DATA held by a ring entry before @p incoming_slot reuses it.
     *
     * The single release point for TX_DATA nvIPC buffers. The previous owner's
     * buffers are released only once its L2A tasks have drained (see
     * tx_data_retire_action()); otherwise they are kept and the caller must not
     * rebind the entry.
     *
     * @param[in] incoming_slot  Packed SFN/slot about to reuse the entry.
     * @return The action applied.
     * @thread_safety Caller holds ring_entry_mutex(incoming_slot).
     */
    [[nodiscard]] TxDataRetireAction retire_tx_data_locked(uint32_t incoming_slot);

    /**
     * @brief Retire the TX_DATA of the slot whose ring entry @p tick_slot reuses.
     *
     * Runs on every slot tick before SLOT.indication(@p tick_slot) goes to L2, so
     * L2 allocates the new slot's buffers only after the old ones are returned.
     *
     * @param[in] tick_slot  Slot about to be indicated.
     * @thread_safety Timer thread; takes ring_entry_mutex(tick_slot).
     */
    void retire_tx_data_at_tick(sfn_slot_t tick_slot);

    /**
     * @brief Clear the per-cell DLC in-flight guard for a given cell.
     *
     * Called from task_work_fn_dlc via the s_clear shim before
     * on_slot_channel_task_complete() — allows the next slot's SLOT.response to
     * re-enqueue task_dlc for this cell immediately.
     *
     * @param cell_id Cell whose guard flag to clear.
     */
    // -----------------------------------------------------------------------
    // DL static shims: bridge instance methods to raw function-pointer signatures
    // required by DlChannelDispatch / DlcTaskArg. Assigned into DL_DISPATCH_TABLE.
    // -----------------------------------------------------------------------
    static void s_pdsch(PHY_module* s, const DlAggrTaskArg& c, TaskInstrumentation& ti)
    {
        s->process_aggr_pdsch_channel(c, ti);
    }
    static void s_csirs(PHY_module* s, const DlAggrTaskArg& c, TaskInstrumentation& ti)
    {
        s->process_aggr_csirs_channel(c, ti);
    }
    static void s_pdcch(PHY_module* s, const DlAggrTaskArg& c, TaskInstrumentation& ti)
    {
        s->process_aggr_pdcch_channel(c, ti);
    }
    static void s_ssb(PHY_module* s, const DlAggrTaskArg& c, TaskInstrumentation& ti)
    {
        s->process_aggr_ssb_channel(c, ti);
    }
    static void s_dlbfw(PHY_module* s, const DlAggrTaskArg& c, TaskInstrumentation& ti)
    {
        s->process_aggr_dlbfw_channel(c, ti);
    }
    static void s_done(PHY_module* s, const nv::RingIdx r, const nv::PackedSlot sl)
    {
        s->on_slot_channel_task_complete(r, sl);
    }
    // Channel-aggr completion trampoline (dispatch-table 'done'): decrements BOTH the
    // channel-only and all-tasks counters. C-plane batches must NOT use this (they keep s_done).
    static void s_aggr_done(PHY_module* s, const nv::RingIdx r, const nv::PackedSlot sl)
    {
        s->on_slot_channel_aggr_complete(r, sl);
    }

    /// Batch DLC shim: build DL C-plane for one cell.
    /// Storage is ring-indexed (ring_idx * MAX_CELLS_PER_SLOT + cell_id) so no
    /// per-cell in-flight guard is needed — cross-slot aliasing is impossible.
    /// Returns the int from build_and_send_dl_cplane so the dispatcher can
    /// accumulate failing cells for batch-end L2 fan-out.
    [[nodiscard]] static int s_process_dlc_cell(PHY_module* s,
                                               const nv::RingIdx ring_idx,
                                               uint32_t cid,
                                               std::size_t transaction_id)
    {
        const auto raw_ring_idx = ring_idx.get();
        auto& cell = s->task_pool_.dlc_task_args[raw_ring_idx * MAX_CELLS_PER_SLOT + cid];
        return cell.phy_inst->build_and_send_dl_cplane(
            cell.dl_tti, cell.ul_dci, transaction_id, cell.slot_map_dl);
    }

    // -----------------------------------------------------------------------
    // Batched C-plane policy structs (private, used by fire_cplane_batch)
    // -----------------------------------------------------------------------
    struct DlcBatchPolicy
    {
        static nv::cplane_process_cell_fn_t process_cell_fn() { return s_process_dlc_cell; }
        static nv::post_batch_fn_t post_batch_fn() { return &l1_signal_dl_cplane_batch_done; }
        static nv::cplane_on_batch_error_fn_t on_batch_error_fn() { return &l1_handle_dl_cplane_batch_error; }
        static constexpr auto on_complete_fn() { return &PHY_module::s_done; }
        static void* get_slot_map(PHY_module* m, const nv::RingIdx ring_idx, uint8_t cell_id)
        {
            return m->task_pool_.dlc_task_args[ring_idx.get() * MAX_CELLS_PER_SLOT + cell_id].slot_map_dl;
        }
        static void on_drop(PHY_module* m, const nv::RingIdx ring_idx, const nv::PackedSlot)
        {
            m->task_pool_.tasks_in_flight[ring_idx.get()].fetch_sub(1, std::memory_order_acq_rel);
        }
        [[nodiscard]] static bool push_task(uint64_t ts, l1_task_work_fn_t fn, void* arg, worker_id wid);
    };

    struct UlcBatchPolicy
    {
        static nv::cplane_process_cell_fn_t process_cell_fn() { return su_process_ulc_cell; }
        static nv::post_batch_fn_t post_batch_fn() { return &l1_signal_ul_cplane_batch_done; }
        static nv::cplane_on_batch_error_fn_t on_batch_error_fn() { return &l1_handle_ul_cplane_batch_error; }
        static constexpr auto on_complete_fn() { return &PHY_module::s_done; }
        static void* get_slot_map(PHY_module* m, const nv::RingIdx ring_idx, uint8_t cell_id)
        {
            return m->task_pool_.ulc_task_args[ring_idx.get() * MAX_CELLS_PER_SLOT + cell_id].slot_map_ul;
        }
        static void on_drop(PHY_module* m, const nv::RingIdx ring_idx, const nv::PackedSlot /*slot_u32*/)
        {
            m->task_pool_.tasks_in_flight[ring_idx.get()].fetch_sub(1, std::memory_order_acq_rel);
        }
        [[nodiscard]] static bool push_task(uint64_t ts, l1_task_work_fn_t fn, void* arg, worker_id wid);
    };

    /**
     * @brief Fill one CplaneBatchTaskArg and push it onto the direction TaskList.
     *
     * Does not split cells. The caller (@c plan_and_fire_eom_batches) already
     * wrote @c n_cells / @c cell_ids for @p local_batch_idx. Increments
     * @c tasks_in_flight by 1 before the push.
     *
     * @param[in] ring_idx          Ring-buffer index for the current slot.
     * @param[in] ss_curr           Packed SFN/slot being fired.
     * @param[in,out] accums        Per-ring @c CplaneBatchAccum span.
     * @param[in,out] batch_pool    Per-ring @c CplaneBatchTaskArg pool.
     * @param[in] local_batch_idx   Index within this slot's batches (storage key).
     * @param[in] n_cells_in_batch  Cells in this batch.
     * @param[in] batch_id          0-based batch id written into the task arg.
     * @param[in] total_batches     Planned batch count for this direction+slot.
     * @param[in] task_ts_ns        Execution timestamp forwarded to @c push_task.
     * @thread_safety Must be called from the PHY_module message-processing thread only.
     */
    template <CplaneBatchPolicy Policy>
    void fire_cplane_batch(
        RingIdx                           ring_idx,
        sfn_slot_t                        ss_curr,
        std::span<nv::CplaneBatchAccum>   accums,
        std::span<nv::CplaneBatchTaskArg> batch_pool,
        uint8_t local_batch_idx,
        uint8_t n_cells_in_batch,
        uint8_t batch_id,
        uint8_t total_batches,
        uint64_t task_ts_ns);

    /**
     * @brief Singleton DL dispatch table passed to DlAggrTaskArg at EOM enqueue.
     *
     * Worker threads call through this table to invoke private PHY_module methods
     * without requiring public access. Zero runtime cost — static const data.
     */
    static constexpr DlChannelDispatch DL_DISPATCH_TABLE = {
        s_pdsch, s_csirs, s_pdcch, s_ssb, s_dlbfw, s_aggr_done};

    // =========================================================================
    // UL task framework
    // =========================================================================

    /**
     * @brief Accumulate a per-cell UL C-plane entry for EOM batch scheduling.
     *
     * Called from @c process_fapi_messages() on UL_TTI.req arrival, before
     * EOM. Guards duplicates via @c ulc_accumulated_bitmap, stores per-cell
     * data in @c ulc_task_args[ring_idx * MAX_CELLS_PER_SLOT + cell_id], and
     * appends @p cell_id onto @c CplaneBatchAccum in arrival order.
     *
     * EOM planning in @c enqueue_channel_tasks even-splits pending cells
     * into @c min(N, W_ul) UL batches. @c tasks_in_flight is incremented
     * by 1 per batch in @c fire_cplane_batch, not here.
     *
     * @param[in] cell_id Cell index from the UL_TTI.req message.
     * @param[in] ss_curr Packed SFN/slot of the current slot.
     * @thread_safety Must be called from the PHY_module message-processing thread only.
     */
    void accumulate_ulc_for_cell(uint32_t cell_id, sfn_slot_t ss_curr);

    /**
     * @brief Framework iteration layer for PUSCH across all cells.
     *
     * Retrieves the slot's UL_TTI lane from slot_message_storage_[ctx.ring_idx],
     * iterates all stored UL_TTI.req messages, and filters for
     * UL_TTI_PDU_TYPE_PUSCH PDUs. Invoked from a worker thread via UL_DISPATCH_TABLE.
     *
     * @todo For each PUSCH PDU, update slot_command_array[ctx.slot_cmd_idx] directly.
     * @param ctx  Read-only shared context captured at EOM.
     */
    void process_aggr_pusch_channel(const UlAggrTaskArg& ctx);

    /**
     * @brief Framework iteration layer for PRACH across all cells.
     *
     * @todo For each UL_TTI_PDU_TYPE_PRACH PDU, call the per-cell PRACH
     *       update function and write into slot_command_array[ctx.slot_cmd_idx].
     * @param ctx  Read-only shared context captured at EOM.
     */
    void process_aggr_prach_channel(const UlAggrTaskArg& ctx);

    /**
     * @brief Framework iteration layer for PUCCH across all cells.
     *
     * Handles all PUCCH PDU types: format 0/1 (UL_TTI_NPDUS_IDX_PUCCH_F01) and
     * format 2/3/4 (UL_TTI_NPDUS_IDX_PUCCH_F234). A cell is skipped only when
     * both counts are zero.
     *
     * @todo For each PUCCH PDU, call the per-cell PUCCH update function.
     * @param ctx  Read-only shared context captured at EOM.
     */
    void process_aggr_pucch_channel(const UlAggrTaskArg& ctx);

    /**
     * @brief Framework iteration layer for SRS across all cells.
     *
     * @todo For each UL_TTI_PDU_TYPE_SRS PDU, call the per-cell SRS update function.
     * @param ctx  Read-only shared context captured at EOM.
     */
    void process_aggr_srs_channel(const UlAggrTaskArg& ctx);

    /**
     * @brief Framework iteration layer for UL beamforming weights across all cells.
     *
     * Retrieves the slot's UL_BFW lane from slot_message_storage_[ctx.ring_idx]
     * and iterates all stored UL_BFW_CVI_REQUEST messages.
     * Invoked from a worker thread via UL_DISPATCH_TABLE.
     *
     * For each UL_BFW_CVI_REQUEST, applies the stored PDUs through
     * PHY_instance::apply_ul_bfw_pdu().
     * @param ctx  Read-only shared context captured at EOM.
     */
    void process_aggr_ulbfw_channel(const UlAggrTaskArg& ctx);

    /**
     * @brief Clear the per-cell ULC in-flight guard for a given cell.
     *
     * Called from task_work_fn_ulc via the su_clear shim before
     * on_slot_channel_task_complete() — allows the next slot's UL_TTI.req to
     * re-enqueue task_ulc for this cell immediately.
     *
     * @param cell_id Cell whose guard flag to clear.
     */
    // -----------------------------------------------------------------------
    // UL static shims: bridge instance methods to raw function-pointer signatures
    // required by UlChannelDispatch. Assigned into UL_DISPATCH_TABLE.
    // -----------------------------------------------------------------------
    static void su_pusch(PHY_module* s, const UlAggrTaskArg& c) { s->process_aggr_pusch_channel(c); }
    static void su_prach(PHY_module* s, const UlAggrTaskArg& c) { s->process_aggr_prach_channel(c); }
    static void su_pucch(PHY_module* s, const UlAggrTaskArg& c) { s->process_aggr_pucch_channel(c); }
    static void su_srs(PHY_module* s, const UlAggrTaskArg& c) { s->process_aggr_srs_channel(c); }
    static void su_ulbfw(PHY_module* s, const UlAggrTaskArg& c) { s->process_aggr_ulbfw_channel(c); }
    static void su_done(PHY_module* s, const nv::RingIdx r, const nv::PackedSlot sl)
    {
        s->on_slot_channel_task_complete(r, sl);
    }
    // UL channel-aggr completion trampoline: same two-counter semantics as s_aggr_done.
    static void su_aggr_done(PHY_module* s, const nv::RingIdx r, const nv::PackedSlot sl)
    {
        s->on_slot_channel_aggr_complete(r, sl);
    }

    /// Batch ULC shim: build UL C-plane for one cell.
    /// Storage is ring-indexed (ring_idx * MAX_CELLS_PER_SLOT + cell_id).
    /// Returns the int from build_and_send_ul_cplane so the dispatcher can
    /// accumulate failing cells for batch-end L2 fan-out.
    [[nodiscard]] static int su_process_ulc_cell(PHY_module* s,
                                                const nv::RingIdx ring_idx,
                                                uint32_t cid,
                                                std::size_t transaction_id)
    {
        const auto raw_ring_idx = ring_idx.get();
        auto& cell = s->task_pool_.ulc_task_args[raw_ring_idx * MAX_CELLS_PER_SLOT + cid];
        return cell.phy_inst->build_and_send_ul_cplane(
            cell.ul_tti, transaction_id, cell.slot_map_ul);
    }

    /**
     * @brief Singleton UL dispatch table passed to UlAggrTaskArg at EOM enqueue.
     *
     * Mirrors DL_DISPATCH_TABLE for the UL path. Zero runtime cost — static const data.
     */
    static constexpr UlChannelDispatch UL_DISPATCH_TABLE = {
        su_pusch, su_prach, su_pucch, su_srs, su_ulbfw, su_aggr_done};

public:
    /**
     * @brief True when the FAPI store-replay path is active (ENABLE_FAPI_STORE_REPLAY).
     *
     * TX_DATA nvipc buffer lifetime is managed by FapiSlotMessageStorage (released
     * by retire_tx_data_locked() when the ring entry is reused), not by dl_tbs_queue_.
     *
     * @return  true when ENABLE_FAPI_STORE_REPLAY is defined (split-phase path active);
     *          false otherwise (legacy single-phase path).
     *          Return value must be checked.
     */
    [[nodiscard]] bool use_split_phase_txdata_h2d() noexcept;

    /**
     * @brief Process PHY commands for current slot
     * @param force_process Force processing even if conditions not met
     */
    void process_phy_commands(bool);
    /**
     * @brief Release the buffered slot messages of @p slot_u32, except its TX_DATA.
     * @param slot_u32 Absolute slot encoded as SFN/slot u32.
     * @note No-op when the ring entry has already been rebound to another slot.
     *       TX_DATA stays until retire_tx_data_locked() runs for the entry.
     * @thread_safety Takes ring_entry_mutex(slot_u32).
     */
    void release_stored_slot_messages(uint32_t slot_u32);
    /**
     * @brief release_stored_slot_messages() for a caller that holds ring_entry_mutex(slot_u32).
     * @param slot_u32 Absolute slot encoded as SFN/slot u32.
     * @return false when the entry is bound to another slot (nothing released).
     */
    [[nodiscard]] bool release_stored_slot_messages_locked(uint32_t slot_u32);
    /**
     * @brief Release all buffered non-slot messages for one cell.
     * @param cell_id Cell identifier whose non-slot buffers are released.
     * @note Logs and returns when the cell id is out of range.
     */
    /**
     * @brief Callback type invoked when a slot becomes ready for processing.
     *
     * The callable receives the absolute slot index (SFN * slots-per-frame +
     * slot-within-frame) that is now ready.  The callback is fired on the
     * msg-processing thread; implementations must not block or perform
     * long-running work inside the callback.
     *
     * @param slot_index Absolute slot index of the slot that became ready.
     */
    using SlotReadyCallback = std::function<void(uint32_t)>;
    /**
     * @brief Register a callback to be invoked when a slot becomes ready.
     *
     * The provided @p callback is move-constructed into the internal
     * `slot_ready_callback_` member.  Any previously registered callback is
     * replaced.  Pass an empty `SlotReadyCallback{}` to clear the callback.
     *
     * @param callback Callable to register; ownership is transferred via move.
     *
     * @note Must be called before the msg-processing thread starts (i.e. before
     *       PHY_module::start()) to avoid a data race on `slot_ready_callback_`.
     */
    void set_slot_ready_callback(SlotReadyCallback callback) { slot_ready_callback_ = std::move(callback); }

    /**
     * @brief Callback when DL transport block has been processed
     */
    void on_dl_tb_processed();

    /**
     * @brief Callback when DL transport block has been processed
     * @param params Pointer to PDSCH parameters
     */
    void on_dl_tb_processed(const slot_command_api::pdsch_params* params);

    /**
     * @brief Callback when DL TTI has been processed (UNUSED)
     */
    void on_dl_tti_processed();

    /**
     * @brief Callback when DL TTI has been processed (UNUSED)
     * @param num_dl_tti Number of DL TTI messages processed
     */
    void on_dl_tti_processed(int num_dl_tti);

    /**
     * @brief Handle received timing tick
     * @param tick_time Tick timestamp in nanoseconds
     */
    void tick_received(std::chrono::nanoseconds&);

    /**
     * @brief Set the TTI flag
     * @param flag TTI flag value
     */
    void set_tti_flag(bool flag);

    /**
     * @brief Stop the tick generator
     */
    void stop_tick_generator();

    /**
     * @brief Set whether all cells are configured
     * @param value true if all cells configured, false otherwise
     */
    void set_all_cells_configured(bool value) { all_cells_configured = value; }

    /**
     * @brief Send callbacks to registered handlers
     */
    void send_call_backs();

    /**
     * @brief Get the highest numerology (mu) configured
     * @return Highest mu value
     */
    uint32_t get_mu_highest() { return tick_updater_.mu_highest_; }

    /**
     * @brief Get the slot advance value
     * @return Number of slots to advance
     */
    uint32_t get_slot_advance() { return tick_updater_.slot_advance_; }

    /**
     * @brief Get previous tick slot indication
     * @return Reference to previous slot indication
     */
    slot_command_api::slot_indication& get_prev_tick() { return tick_updater_.prev_slot_info_; }

    /**
     * @brief Get downlink transport block location type
     * @return DL TB location (inline, host buffer, or GPU buffer)
     */
    dl_tb_loc dl_tb_location() { return dl_tb_location_; }

    /**
     * @brief Check if dynamic SFN/slot tick is enabled
     * @return 1 if enabled, 0 otherwise
     */
    int tickDynamicSfnSlotIsEnabled() { return config_options_.enableTickDynamicSfnSlot; }

    /**
     * @brief Get static PUSCH slot number for testing
     * @return PUSCH slot number
     */
    int staticPuschSlotNum() { return config_options_.staticPuschSlotNum; }

    /**
     * @brief Get static PDSCH slot number for testing
     * @return PDSCH slot number
     */
    int staticPdschSlotNum() { return config_options_.staticPdschSlotNum; }

    /**
     * @brief Get static PDCCH slot number for testing
     * @return PDCCH slot number
     */
    int staticPdcchSlotNum() { return config_options_.staticPdcchSlotNum; }

    /**
     * @brief Get static CSI-RS slot number for testing
     * @return CSI-RS slot number
     */
    int staticCsiRsSlotNum() { return config_options_.staticCsiRsSlotNum; }

    /**
     * @brief Get static SSB physical cell ID for testing
     * @return SSB PCID
     */
    int staticSsbPcid() { return config_options_.staticSsbPcid; }

    /**
     * @brief Get static SSB SFN for testing
     * @return SSB SFN
     */
    int staticSsbSFN() { return config_options_.staticSsbSFN; }

    /**
     * @brief Get static SSB slot number for testing
     * @return SSB slot number
     */
    int staticSsbSlotNum() { return config_options_.staticSsbSlotNum; }

    /**
     * @brief Get static PUCCH slot number for testing
     * @return PUCCH slot number
     */
    int staticPucchSlotNum() { return config_options_.staticPucchSlotNum; }

    /**
     * @brief Check if beamforming is enabled
     * @return true if beamforming enabled, false otherwise
     */
    bool bf_enabled() { return config_options_.bf_enabled; }

    /**
     * @brief Check if precoding/precoding matrix is enabled
     * @return true if precoding enabled, false otherwise
     */
    bool pm_enabled() { return config_options_.precoding_enabled; }

    /**
     * @brief Get Limited Buffer Rate Matching (LBRM) value
     * @return LBRM configuration value
     */
    uint8_t lbrm() { return lbrm_; }

    /**
     * @brief Get GPS alpha value for timing synchronization
     * @return GPS alpha value
     */
    uint64_t gps_alpha() { return gps_alpha_; }

    /**
     * @brief Get GPS beta value for timing synchronization
     * @return GPS beta value
     */
    int64_t gps_beta() { return gps_beta_; }

    /**
     * @brief Get uplink CQI value
     * @return UL CQI value (0xff if not set)
     */
    uint8_t ul_cqi() { return ul_cqi_; }

    /**
     * @brief Get RSSI (Received Signal Strength Indicator) value
     * @return RSSI value (0xffff if not set)
     */
    uint16_t rssi() { return rssi_; }

    /**
     * @brief Get RSRP (Reference Signal Received Power) value
     * @return RSRP value (0xffff if not set)
     */
    uint16_t rsrp() { return rsrp_; }
    // static cell_group_command* group_command() {
    //     return &group_command_;
    // }
    static std::unordered_map<uint32_t, pm_weights_t>& pm_map()
    {
        return pm_weight_map_;
    }
    static std::unordered_map<uint16_t, digBeam_t>& static_digBeam_map()
    {
        return static_digBeam_weight_map_;
    }
    bool                    cell_group() { return cell_group_; }
    const pucch_dtx_t_list& dtx_thresholds() const { return dtx_thresholds_; }
    const float&            dtx_thresholds_pusch() const { return dtx_thresholds_pusch_; }

    std::chrono::nanoseconds l2a_start_tick() { return l2a_start_tick_; }
    std::chrono::nanoseconds l2a_end_tick() { return l2a_end_tick_; }
    void                     l2a_start_tick(std::chrono::nanoseconds time) { l2a_start_tick_ = time; }
    void                     l2a_end_tick(std::chrono::nanoseconds time) { l2a_end_tick_ = time; }
    void                     last_fapi_msg_tick(std::chrono::nanoseconds time) { last_fapi_msg_tick_ = time; }
    bool                     new_slot() { return new_slot_; }
    void                     new_slot(bool new_slot) { new_slot_ = new_slot; }
    bool                     is_ul_slot() { return is_ul_slot_; }
    bool                     is_dl_slot() { return is_dl_slot_; }
    void                     is_ul_slot(bool is_ul_slot) { is_ul_slot_ = is_ul_slot; }
    void                     is_dl_slot(bool is_dl_slot) { is_dl_slot_ = is_dl_slot; }
    bool                     is_csirs_slot() { return is_csirs_slot_; }
    void                     is_csirs_slot(bool is_csirs_slot) { is_csirs_slot_ = is_csirs_slot; }
    sfn_slot_t&              get_curr_sfn_slot() { return ss_curr; }
    sfn_slot_t               get_next_sfn_slot(sfn_slot_t& ss);
    uint32_t                 get_fapi_latency(sfn_slot_t ss_msg);
    uint32_t                 get_slot_interval(sfn_slot_t ss_old, sfn_slot_t ss_new);
#ifdef ENABLE_L2_SLT_RSP
    /**
     * @brief Set current SFN/slot state (ss_curr).
     * @param[in] ss SFN/slot to adopt as the slot in progress.
     */
    void set_curr_sfn_slot(const sfn_slot_t ss);
    [[nodiscard]] uint64_t get_active_cell_bitmap() const noexcept;
    [[nodiscard]] uint32_t get_active_cell_count() const noexcept;
    void set_active_cell_bitmap(uint16_t cell_id);
    void unset_active_cell_bitmap(uint16_t cell_id);
    // Defer-commit: record that a staged cell has produced its first slot message. The cell is
    // committed (enters the EOM expectation) at the NEXT SLOT.IND, not here -- so its first
    // produced slot is not awaited and a late join cannot reopen an already-finalized slot.
    void mark_cell_produced(uint16_t cell_id) noexcept;
    void update_eom_rcvd_bitmap(uint16_t cell_id) {  fapi_eom_rcvd_bitmap |= 1ULL << cell_id; }
    /**
     * @brief Record whether a cell runs ULPI-A. Set at cell start, read per message by the store path.
     * @param[in] cell_id Cell index; ignored when it is out of the 64-bit bitmap range.
     * @param[in] enabled true when the cell runs ULPI-A.
     */
    void set_ulpi_a_cell(uint16_t cell_id, bool enabled) noexcept
    {
        if (cell_id >= 64U) { return; }
        const uint64_t bit = 1ULL << cell_id;
        if (enabled) { ulpi_a_cell_bitmap_.fetch_or(bit, std::memory_order_release); }
        else { ulpi_a_cell_bitmap_.fetch_and(~bit, std::memory_order_release); }
    }
    /// @return Bitmap of cells that run ULPI-A (one bit per cell).
    [[nodiscard]] uint64_t ulpi_a_cell_bitmap() const noexcept { return ulpi_a_cell_bitmap_.load(std::memory_order_acquire); }
#else
    sfn_slot_t&                           get_last_sfn_slot() { return ss_last; }
#endif
    uint32_t get_allowed_fapi_latency()
    {
        return allowed_fapi_latency;
    }
    void set_first_tick(bool ft)
    {
        first_tick = ft;
    }
    slot_command_api::cell_sub_command& cell_sub_command(uint32_t cell_index) { return slot_command_array.at(current_slot_cmd_index).cells.at(cell_index); }
    slot_command_api::slot_command&     slot_command() { return slot_command_array.at(current_slot_cmd_index); }
    cell_group_command*                 group_command()
    {
        return &(slot_command_array.at(current_slot_cmd_index).cell_groups);
    }

    /**
     * Reset the current slot's cell-group command.
     *
     * Store-replay builds use occupancy-aware @c reset_active(); otherwise legacy @c reset().
     * @thread_safety Called from the msg-processing thread only.
     */
    void reset_group_command() noexcept;

    /**
     * Reset one cell sub-command in the current slot command.
     *
     * Store-replay builds use occupancy-aware @c reset_active(); otherwise legacy @c reset().
     *
     * @param[in] cell_index  Index into the current slot's @c cells array.
     * @thread_safety Called from the msg-processing thread only.
     */
    void reset_cell_sub_command(uint32_t cell_index) noexcept;

    /**
     * Unconditionally legacy-reset the current slot's cell-group command.
     *
     * Unlike @c reset_group_command(), never takes the occupancy-aware
     * @c reset_active() path, even in store-replay builds. Use this on error/abort
     * recovery paths (e.g. late-slot error), where the occupancy counters
     * reset_active() trusts may not accurately bound what a partially-completed
     * parse actually wrote -- some parsers commit a counter before every field
     * of that entry is written, with no rollback on an unhandled exception.
     * @thread_safety Called from the msg-processing thread only.
     */
    void reset_group_command_legacy() noexcept;

    /**
     * Unconditionally legacy-reset one cell sub-command in the current slot command.
     *
     * See @c reset_group_command_legacy() for why this bypasses @c reset_active().
     *
     * @param[in] cell_index  Index into the current slot's @c cells array.
     * @thread_safety Called from the msg-processing thread only.
     */
    void reset_cell_sub_command_legacy(uint32_t cell_index) noexcept;
    /**
     * Resolve the per-ring, per-channel, per-cell UL ordering sym_prb_info scratch slot.
     *
     * Parallel UL channel tasks (PRACH, PUSCH, PUCCH, SRS) write their order
     * metadata here instead of the shared slot-command sym_prb_info;
     * merge_ul_order_scratch() consolidates the scratch at channel-drain.
     * Entries for configured cells are pre-allocated at construction; no
     * allocation occurs on this path.
     * Called from worker-thread channel tasks via the order-scratch resolver.
     *
     * @param[in] ring_idx    Ring slot index in [0, SLOT_STORAGE_DEPTH).
     * @param[in] channel_idx UL ordering-scratch channel in [0, kUlOrderScratchChannels).
     * @param[in] cell_idx    Cell index in [0, MAX_CELLS_PER_SLOT).
     * @return Scratch slot_info for the (ring, channel, cell), or nullptr when an
     *         index is out of range, the cell is not configured, or store-replay
     *         support is disabled.
     */
    [[nodiscard]] slot_command_api::slot_info_t*
    ul_order_scratch_sym_prb_info(uint32_t ring_idx, uint32_t channel_idx, uint32_t cell_idx);

    /**
     * Allocate each configured cell's UL ordering-scratch entry at construction.
     *
     * Runs on the constructor thread so the per-slot reset_ul_order_scratch and
     * worker-side ul_order_scratch_sym_prb_info paths never allocate on live
     * traffic. An entry that fails to allocate is left null and treated as empty
     * downstream.
     */
    void prealloc_ul_order_scratch();

    /**
     * Reset each configured cell's UL ordering-scratch entry in @p ring_idx.
     *
     * Called from reset_for_slot() on the msg-processing thread. noexcept:
     * out-of-range @p ring_idx is a no-op. This path only clears pre-allocated
     * storage (see prealloc_ul_order_scratch()); it never allocates.
     *
     * @param[in] ring_idx  Ring slot index in [0, SLOT_STORAGE_DEPTH).
     */
    void reset_ul_order_scratch(RingIdx ring_idx) noexcept;

    /**
     * Clear per-cell direct C-plane task/batch args for @p ring_idx.
     *
     * The accumulate bitmaps are duplicate-delivery guards and can be set before
     * an empty-PDU early return. Leftover task args from a prior ring occupant
     * must be zeroed on every ring reclaim path so early SlotMap creation does
     * not invent phantom peer-ready cells.
     *
     * @param[in] ring_idx  Ring slot index in [0, SLOT_STORAGE_DEPTH).
     */
    void clear_direct_cplane_task_args_for_ring(RingIdx ring_idx) noexcept;

    /**
     * Merge all UL ordering-scratch entries of @p ring_idx into the slot
     * command's per-cell sym_prb_info.
     *
     * Runs exactly once per slot when the channel-task counter drains (from
     * on_slot_channel_aggr_complete on the last completing worker, or inline on
     * the msg thread), immediately before publish_slot_command(). Appends PRB
     * entries and per-symbol index lists with an overflow guard against
     * MAX_PRB_INFO. noexcept: out-of-range indexes degrade to a logged skip.
     *
     * @param[in] ring_idx  Ring slot index in [0, SLOT_STORAGE_DEPTH).
     */
    void merge_ul_order_scratch(RingIdx ring_idx) noexcept;
    void update_slot_cmds_indexes()
    {
        current_slot_cmd_index = (current_slot_cmd_index + 1) % slot_command_array.size();
    }

    /// Identifies one coefficient store so cell and slot indexes cannot be swapped.
    struct BfwCoeffBuffKey final {
        uint32_t cell_index{};      ///< Logical cell index
        uint8_t slot_store_index{}; ///< Slot rotation index (0 .. MAX_BFW_COFF_STORE_INDEX-1)
    };

    /// Direct C-plane keeps a live owner; legacy may force the store back to FREE.
    enum class BfwCoeffReclaimPolicy { Force, KeepOwner };

    bfw_coeff_mem_info_t* get_bfw_coeff_buff_info(uint32_t cell_index, uint8_t slot_index) { return &(bfwCoeff_mem_info[cell_index][slot_index]); }

    /**
     * Acquire a beamforming coefficient buffer guaranteed to be in FREE state.
     *
     * Tell-don't-ask wrapper around get_bfw_coeff_buff_info(). When reclaiming is
     * allowed, a buffer left non-FREE by a previous slot is reset to
     * BFW_COFF_MEM_FREE before returning. Otherwise the buffer stays with its
     * current owner until it is released.
     *
     * @param[in] key      Cell and slot-store indexes for the buffer.
     * @param[in] reclaim  Force resets a BUSY header; KeepOwner returns nullptr.
     * @return Buffer info with a FREE header, or nullptr if a BUSY buffer
     *         cannot be reclaimed. Return value must be checked.
     */
    [[nodiscard]] slot_command_api::bfw_coeff_mem_info_t* acquire_free_bfw_coeff_buff(
        const BfwCoeffBuffKey& key,
        BfwCoeffReclaimPolicy reclaim = BfwCoeffReclaimPolicy::Force)
    {
        auto* const info = get_bfw_coeff_buff_info(key.cell_index, key.slot_store_index);
        if (*info->header != slot_command_api::BFW_COFF_MEM_FREE &&
            reclaim == BfwCoeffReclaimPolicy::KeepOwner)
        {
            NVLOGE_FMT(NVLOG_TAG_BASE_L2_ADAPTER + 6,
                       AERIAL_L2ADAPTER_EVENT,
                       "BFW coeff buffer still BUSY; refusing reuse before direct C-plane consumes it "
                       "cell_index={} slot_store_index={} header={} prev_sfn={} prev_slot={}",
                       key.cell_index,
                       key.slot_store_index,
                       static_cast<uint32_t>(*info->header),
                       info->sfn,
                       info->slot);
            return nullptr;
        }
        if (*info->header != slot_command_api::BFW_COFF_MEM_FREE)
        {
            NVLOGW_FMT(NVLOG_TAG_BASE_L2_ADAPTER + 6,
                       "BFW coeff buffer header not marked as FREE; forcing FREE before reuse "
                       "cell_index={} slot_store_index={} header={} prev_sfn={} prev_slot={}",
                       key.cell_index,
                       key.slot_store_index,
                       static_cast<uint32_t>(*info->header),
                       info->sfn,
                       info->slot);
            *info->header = slot_command_api::BFW_COFF_MEM_FREE;
        }
        return info;
    }

    void set_bfw_coeff_buff_info(uint32_t cell_index, bfw_buffer_info* buff);

    void incr_active_cells();

    void decr_active_cells();

#ifdef ENABLE_FAPI_STORE_REPLAY
    /**
     * @brief Stage a cell activation for the next slot-boundary commit.
     * @param cell_id Carrier index to mark active in staged state.
     */
    void stage_cell_started(uint16_t cell_id) noexcept;

    /**
     * @brief Stage a cell deactivation for the next slot-boundary commit.
     * @param cell_id Carrier index to clear in staged state.
     */
    void stage_cell_stopped(uint16_t cell_id) noexcept;

    /**
     * @brief Mark one cell's C-plane state for replacement.
     * @param cell_id PHY cell id whose C-plane cell must be reinstalled.
     */
    void arm_cplane_replace(std::uint16_t cell_id) noexcept;

    /**
     * @brief Reinstall each cell whose service pending bit is set.
     * @note Runs on the nonslot_lp worker. A failed reinstall clears that cell's
     *       bit and is not retried until the next arm. Busy leaves the bit set.
     */
    void publish_pending_cplane_replaces();
#endif

    void oam_cell_eaxcids_update(uint16_t mplane_id, std::unordered_map<int, std::vector<uint16_t>>& eaxcids_ch_map);

    void oam_cell_multi_attri_update(uint16_t mplane_id, std::unordered_map<std::string, double>& attrs, std::unordered_map<std::string, int>& res);

    void create_cell_update_call_back();

    ::CellUpdateCallBackFn& cell_update_cb()
    {
        return cell_update_cb_fn;
    }
    uint8_t prepone_h2d_copy() { return prepone_h2d_copy_; };

    inline phy_config_option& config_options() { return config_options_; }
    uint16_t                  get_stat_prm_idx_to_cell_id_map_size() { return stat_prm_idx_to_cell_id_map.size(); };
    // The UL indication senders look up the cell of every UE in every slot. A flat-array copy of
    // the map serves that lookup; it holds the map's value (the map keeps the first insert of a key).
    void insert_cell_id_in_stat_prm_map(const uint16_t cell_id, const uint16_t stat_idx)
    {
        const auto res = stat_prm_idx_to_cell_id_map.insert({stat_idx, cell_id});
        if(stat_idx < stat_prm_idx_to_cell_id_arr.size())
        {
            stat_prm_idx_to_cell_id_arr[stat_idx] = res.first->second;
        }
    };
    uint16_t get_cell_id_from_stat_prm_idx(const uint16_t stat_idx)
    {
        if((stat_idx < stat_prm_idx_to_cell_id_arr.size()) && stat_prm_idx_to_cell_id_arr[stat_idx].has_value())
        {
            return *stat_prm_idx_to_cell_id_arr[stat_idx];
        }
        return stat_prm_idx_to_cell_id_map[stat_idx];
    };
    uint64_t                  fapi_config_check_mask() { return fapi_config_check_mask_; };

#ifdef SCF_FAPI_10_04
    PHY_config& get_phy_config()
    {
        return phy_config;
    };
#endif
    int               send_sfn_slot_sync_grpc_command();
    bool              get_sfn_slot_sync_cmd_sent() { return sfn_slot_sync_cmd_sent; };
    void              set_sfn_slot_sync_cmd_sent(bool val) { sfn_slot_sync_cmd_sent = val; };
    uint8_t           get_enable_se_sync_cmd() { return enable_se_sync_cmd; };
    uint8_t           get_target_node() { return target_node; };
    bool              check_sync_rcvd_from_ue() { return (sync_rcvd_from_ue == true); };
    bool              check_sync_rcvd_from_du() { return (sync_rcvd_from_du == true); };
    ch_indexes&       get_ch_proc_indexes(uint type) { return ch_proc_seg_indexes[type]; }
    ch_seg_timelines& get_ch_timeline(uint type) { return ch_proc_seg_timelines[type]; }

    // Accessor methods for slot limit errors
    slot_limit_cell_error_t& get_cell_limit_errors(uint16_t cell_id)
    {
        return cell_limit_errors_[cell_id];
    }

    slot_limit_group_error_t& get_group_limit_errors()
    {
        return group_limit_errors_;
    }

    void reset_l1_limit_errors()
    {
        // Reset all cell errors
        for(auto& cell_error : cell_limit_errors_)
        {
            std::fill_n(reinterpret_cast<std::uint8_t*>(&cell_error),
                        sizeof(cell_error),
                        0);
        }

        // Reset all group errors
        std::fill_n(reinterpret_cast<std::uint8_t*>(&group_limit_errors_),
                    sizeof(group_limit_errors_),
                    0);
    }

private:
    typedef std::unique_ptr<PHY_instance> PHY_instance_ptr;
    //------------------------------------------------------------------
    // Data
    phy_mac_transport_wrapper      transport_wrapper_;
    std::thread                    thread_; // module thread
    std::unique_ptr<thread_config> thread_cfg_;

    std::vector<PHY_instance_ptr> phy_instances_;
    std::vector<PHY_instance_ref> phy_refs_;

    std::unique_ptr<member_event_callback<PHY_module>> msg_mcb_p;
    std::unique_ptr<phy_epoll_context>                 epoll_ctx_p;
    ///// Queue holding the DL TB to released in DL callback
    nv_preallocated_queue<phy_mac_msg_desc> dl_tbs_queue_;
    std::mutex                              dl_tbs_lock;

    ///// Queue holding the DL TTI msg to be released in FH prepare callback
    std::queue<phy_mac_msg_desc> dl_tti_queue_;
    std::mutex                   dl_tti_lock;

    // Tick member variables
    // Atomic variables can be used in both tick_generator and msg_processing threads
    nv::TickUpdater         tick_updater_;
    bool                    first_tick = true;
    std::atomic<sfn_slot_t> ss_tick;
    std::mutex              tick_lock;
    nanoseconds             current_tick_;
    nv::tti_gen             tti_module_;

    // TODO: Remove the limitation that all cells need to be configured at initial
    bool all_cells_configured = false;

    bool sfn_slot_sync_cmd_sent = false;

    std::once_flag              cb_flag;
    slot_command_api::callbacks callbacks_;
    dl_tb_loc                   dl_tb_location_;
    uint64_t                    timer_thread_wakeup_threshold_ = 15000;  //15 us
    uint32_t                    l2a_allowed_latency_           = 100000; //100 us
    uint8_t                     lbrm_                          = 0;
    uint64_t                    gps_alpha_                     = 0;
    int64_t                     gps_beta_                      = 0;
    uint8_t                     ul_cqi_                        = 0xff;
    uint16_t                    rssi_                          = 0xffff;
    uint16_t                    rsrp_                          = 0xffff;

    // test_type: 0 - normal; 1 - l2adapter standalone; 2 - tick unit test
    static constexpr int32_t kTestTypeL2AdapterStandalone = 1;
    int32_t test_type = 0;

    bool cell_group_ = false;

    uint32_t total_cell_num = 0;

    // Tick interval deviation statistic logger
    int32_t  allowed_tick_error;
    uint8_t  prepone_h2d_copy_;
    uint64_t fapi_config_check_mask_ = 0x0UL;

    // -----------------------------------------------------------------------
    // TX_DATA split-phase H2D copy state (msg thread only — no concurrency concern)
    // -----------------------------------------------------------------------
    stat_log_t* tick_logger;
    stat_log_t* slot_latency;
#ifdef ENABLE_FAPI_STORE_REPLAY
    /// Per-ring telemetry snapshot — store-replay path only.
    /// Type comes from "nv_slot_telemetry.hpp" which is itself include-guarded
    /// by ENABLE_FAPI_STORE_REPLAY.
    std::array<SlotTelemetrySnapshot, SLOT_STORAGE_DEPTH> slot_telemetry_{};
    /// Serializes slot_latency->add() calls from cuphydriver worker threads
    /// in publish_slot_command(). stat_log_add() in
    /// cuPHY/nvlog/src/stat_log.c performs unlocked read-modify-write on
    /// min/max/sum/carry/counter, so without this mutex DlPhyDriverNN /
    /// UlPhyDriverNN workers landing here concurrently for different ring
    /// slots would race. The direct path (process_phy_commands(), msg
    /// thread only) does not take this lock — it cannot run concurrently
    /// with publish_slot_command() because the two paths are selected by
    /// the runtime fapi_to_cplane_direct flag and are mutually exclusive.
    std::mutex slot_latency_mu_;
    // ss_curr of the last slot that got an "L2A Msg Thread" record (one per slot). Msg-thread-only.
    uint32_t msg_ti_traced_slot_ = SFN_SLOT_INVALID;
#endif
    pucch_dtx_t_list dtx_thresholds_;
    float            dtx_thresholds_pusch_;
    /// Per-slot TX_DATA H2D staging (expected count, batch state, staged GPU TB
    /// pointers and msg_bufs). See TxDataRingBuffer.
    nv::TxDataRingBuffer tx_data_ring_;
    //SE sync params
    std::string       server_addr;
    uint8_t           target_node;
    uint8_t           enable_se_sync_cmd;
    std::atomic<bool> sync_rcvd_from_ue;
    std::atomic<bool> sync_rcvd_from_du;

    bool new_slot_ = true;
    // One-shot boot latch: set the first time a slot at or past the startup window
    // (SFN >= kStartupDirectCplaneWarmupSfns) is armed. Gates the stale-drop fatal
    // budget exemption so it fires only at boot, not on every ~10.24 s SFN rollover
    // (SFN 0-3 recur every cycle). On-time slots in the window are still launched.
    // Msg-thread-only.
    bool startup_boot_complete_ = false;
    std::array<std::chrono::nanoseconds,10> current_tick_list_;//Array for storing last 10 ticks (indexed based on slot%10)
    std::array<std::chrono::nanoseconds,10> l1_slot_ind_tick_;//Array for storing last 10 slot indicator times (indexed based on slot%10)
    std::chrono::nanoseconds l2a_start_tick_;
    std::chrono::nanoseconds l2a_end_tick_;
    std::chrono::nanoseconds last_fapi_msg_tick_;
    bool is_ul_slot_ = false;
    bool is_dl_slot_ = false;
    bool is_csirs_slot_ = false;
    std::array<FapiSlotMessageStorage, SLOT_STORAGE_DEPTH> slot_message_storage_{};
#ifdef ENABLE_FAPI_STORE_REPLAY
    NonSlotDispatchState nonslot_dispatch_state_{};
    static constexpr std::size_t kUlOrderScratchChannels =
        wise_enum::size<UlOrderScratchChannel>;
    std::array<
        std::array<
            std::array<std::unique_ptr<slot_command_api::slot_info_t>, MAX_CELLS_PER_SLOT>,
            kUlOrderScratchChannels>,
        SLOT_STORAGE_DEPTH> ul_order_scratch_{};
    /// Decides when msg_processing sleeps between receive bursts; enabled by the core layout
    /// in init_nonslot_lp_thread_config(). Msg-thread-only.
    FapiMsgRxWindow fapi_msg_rx_window_;
    /// clock_nanosleep failures (other than EINTR) in sleep_in_rx_window(); the first one and
    /// every RX_SLEEP_ERROR_LOG_INTERVAL-th after it are logged. Msg-thread-only.
    static constexpr uint64_t RX_SLEEP_ERROR_LOG_INTERVAL = 1'000'000;
    uint64_t                  rx_sleep_error_count_{0};
    /// Missing-EOM and late-EOM reports from the FAPI rx window: the first one and every
    /// RX_EOM_LOG_INTERVAL-th after it are logged, so a silent cell cannot flood the log.
    /// Msg-thread-only.
    static constexpr uint64_t RX_EOM_LOG_INTERVAL = 1000;
    uint64_t                  rx_missing_eom_count_{0};
    uint64_t                  rx_late_eom_count_{0};
    /// L1 PDU-limit admission per ring entry; reset when the entry is re-armed.
    std::array<scf_5g_fapi::SlotL1Admission, SLOT_STORAGE_DEPTH> l1_admission_{};
#endif
    SlotReadyCallback slot_ready_callback_{};

    // Below variables should only use in msg_processing thread
    sfn_slot_t                                                ss_curr;
    // Slot value from the previous SLOT.ind; finalize_slot_on_boundary is called with
    // this so slot N is finalized at SLOT.ind for N+2, matching the store_slot_message
    // lag > 2 acceptance window.
    uint32_t                                                  deferred_prior_slot_u32_{SFN_SLOT_INVALID};
    sfn_slot_t                                                last_slot_ind_{.u32 = SFN_SLOT_INVALID}; //!< Slot of the last SLOT.ind; its ring's active-cell snapshot is fixed (store_slot_message).
    uint32_t                                                  l1_recovery_slots_{0}; //!< SLOT.inds seen in the current L1_RECOVERY episode; 0 when running.
    int32_t                                                   tti_event_count;
    uint32_t                                                  current_slot_cmd_index;
    uint                                                      num_cells_active;
    uint16_t                                                  curr_slot_fapi_num{};
    uint16_t                                                  next_slot_fapi_num{};
    std::array<nv::phy_mac_msg_desc, MAX_CELLS_PER_SLOT * 12> next_slot_fapi_cache;
    /// FAPI messages later than this many slots are dropped and reported with ERROR.indication.
    uint32_t allowed_fapi_latency{0};
#ifdef ENABLE_L2_SLT_RSP
    // Store-replay builds keep canonical active-cell state in NonSlotDispatchState.
    // These legacy fields remain mirrored for existing PHY_module call sites.
    uint64_t active_cell_bitmap{};
    uint64_t fapi_eom_rcvd_bitmap{};
    uint64_t cached_cell_bitmap{};
    /// Cells that run ULPI-A; written at cell start, read by the store path.
    std::atomic<uint64_t> ulpi_a_cell_bitmap_{0};

    /// Slot task scheduling state — in-flight counters, task arg pools, DLC/ULC guards.
    nv::SlotTaskPool task_pool_;
#else
    std::array<nv::phy_mac_msg_desc, 128> slot_msgs_received;
    uint16_t                              num_msgs;
    sfn_slot_t                            ss_last;
#endif
    ::CellUpdateCallBackFn cell_update_cb_fn;
#ifdef SCF_FAPI_10_04
    PHY_config phy_config;
#endif
public:
    // static slot_command_api::cell_group_command group_command_;
    static std::unordered_map<uint32_t, pm_weights_t> pm_weight_map_;
    static std::unordered_map<uint16_t, digBeam_t>    static_digBeam_weight_map_;
    std::vector<slot_command_api::slot_command>       slot_command_array;
    std::once_flag                                    cell_update_flag;
    /// 0 - Sync per cell, 1 - sync per slot
    sync_mode_t ipc_sync_mode;
    bool        first_dl_slot_ = true;
    bool        first_ul_slot_ = true;

    phy_config_option            config_options_;
    std::map<uint16_t, uint16_t> stat_prm_idx_to_cell_id_map;
    /// Indexes at or above this size are looked up in stat_prm_idx_to_cell_id_map only.
    static constexpr std::size_t STAT_PRM_IDX_LOOKUP_SIZE = 256;
    std::array<std::optional<uint16_t>, STAT_PRM_IDX_LOOKUP_SIZE> stat_prm_idx_to_cell_id_arr{}; //!< Copy of stat_prm_idx_to_cell_id_map, see insert_cell_id_in_stat_prm_map

    bfw_coeff_mem_info_t                  bfwCoeff_mem_info[MAX_CELLS_PER_SLOT][MAX_BFW_COFF_STORE_INDEX];
    bfw_coeff_mem_info_t                  static_bfwCoeff_mem_info[MAX_CELLS_PER_SLOT][MAX_STATIC_BFW_COFF_STORE_INDEX];
    unordered_map<uint, ch_indexes>       ch_proc_seg_indexes;
    unordered_map<uint, ch_seg_timelines> ch_proc_seg_timelines;

#ifdef ENABLE_L2_SLT_RSP
    std::array<slot_limit_cell_error_t, MAX_CELLS_PER_SLOT> cell_limit_errors_;
    slot_limit_group_error_t                                group_limit_errors_;
#endif
};

} // namespace nv

#endif // !defined(NV_PHY_MODULE_HPP_INCLUDED_)
