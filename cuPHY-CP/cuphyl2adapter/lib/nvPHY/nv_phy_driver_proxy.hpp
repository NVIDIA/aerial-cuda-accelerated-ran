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

#if !defined(NV_PHY_DRIVER_PROXY_HPP_INCLUDED_)
#define NV_PHY_DRIVER_PROXY_HPP_INCLUDED_

#include <memory>
#include <mutex>
#include <span>
#include <tl/expected.hpp>

#include "slot_command/slot_command.hpp"
#include "slot_command/pucch_capacity_config.hpp"
#include "nv_phy_utils.hpp"
#include "nvlog.hpp"

#include "cuphydriver_api.hpp"
using mplane_config = std::vector<::cell_mplane_info>;

using namespace slot_command_api;

namespace nv
{
/**
 * @brief Singleton proxy class for PHY driver interface
 *
 * This class provides a thread-safe singleton interface to the PHY driver,
 * abstracting cell management, configuration updates, and work queue operations.
 */
class PHYDriverProxy {
public:
    /**
     * @brief Get the singleton instance
     * @return Reference to the PHYDriverProxy singleton
     */
    static PHYDriverProxy& getInstance();

    /**
     * @brief Get pointer to the singleton instance (safe, no UB)
     * @return Pointer to the PHYDriverProxy singleton, or nullptr if not initialized
     * @note Use this when you need to check if the proxy exists before using it
     */
    static PHYDriverProxy* getInstancePtr();

    /**
     * @brief Create and initialize the singleton with a PHY driver handle
     * @param phy_driver Handle to the PHY driver instance
     * @param conf M-plane configuration for cells
     */
    static void make(phydriver_handle phy_driver, mplane_config& conf);
    
    /**
     * Create and initialize the singleton for standalone operation (no cuphydriver).
     * @param[in] cfg              Thread configuration (optional).
     * @param[in] max_cell_num     Maximum number of cells to support.
     * @param[in] pdsch_tb_source  Cached @c PdschTbSource; default DriverH2D.
     * @param[in] pucch_overrides  Optional aggregate totals; absent fields use processing-cell defaults.
     */
    static void make(thread_config* cfg = nullptr,
                     int max_cell_num = MAX_CELLS_PER_SLOT,
                     PdschTbSource pdsch_tb_source = PdschTbSource::DriverH2D,
                     slot_command_api::pucch_capacity_overrides pucch_overrides = {});

    /**
     * @brief Create a PHY cell with full configuration
     * @param cell_info Cell PHY information structure
     * @return Status code (0 for success, negative for error)
     */
    int l1_cell_create(cell_phy_info& cell_info);
    
    /**
     * @brief Create a PHY cell with minimal configuration
     * @param cell_id Cell identifier
     * @return Status code (0 for success, negative for error)
     */
    int l1_cell_create(uint16_t cell_id);
    
    /**
     * @brief Destroy a PHY cell
     * @param cell_id Cell identifier
     * @return Status code (0 for success, negative for error)
     */
    int l1_cell_destroy(uint16_t cell_id);
    
    /**
     * @brief Start a PHY cell
     * @param cell_id Cell identifier
     * @return Status code (0 for success, negative for error)
     */
    int l1_cell_start(uint16_t cell_id);
    
    /**
     * @brief Stop a PHY cell
     * @param cell_id Cell identifier
     * @return Status code (0 for success, negative for error)
     */
    int l1_cell_stop(uint16_t cell_id);
    
    /**
     * @brief Enqueue PHY work command for processing.
     *
     * Thin proxy over ::l1_enqueue_phy_work(). The @p skip_mask parameter controls
     * which task categories cuphydriver excludes from the pipeline (see EnqueueSkipMask).
     * Defaults to EnqueueSkipMask::SKIP_NONE — full pipeline, identical to original behaviour.
     * Pass EnqueueSkipMask::SKIP_DL_CPLANE when C-plane work has already been performed
     * by the store-and-replay path (task_dlc before EOM).
     *
     * @param[in] command   Slot command containing PHY work to process.
     * @param[in] skip_mask Categories to exclude; defaults to SKIP_NONE.
     * @return 0 on success, non-zero on error.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] int l1_enqueue_phy_work(slot_command& command,
                                          EnqueueSkipMask skip_mask = EnqueueSkipMask::SKIP_NONE);

#ifdef ENABLE_FAPI_STORE_REPLAY
    /**
     * Hand back the early DL/UL slot maps of a slot that enqueues no channel work.
     *
     * Thin proxy over ::l1_release_unused_early_slot_maps(). Used when publish skips
     * l1_enqueue_phy_work() for a slot with no channel. A null driver (simulator) has no
     * maps to release, so this does nothing.
     *
     * @param[in] slot_map_dl Early DL slot map of the slot; null if none.
     * @param[in] slot_map_ul Early UL slot map of the slot; null if none.
     */
    void l1_release_unused_early_slot_maps(void* slot_map_dl, void* slot_map_ul);
    /**
     * @brief Enqueue PHY work using caller-bound early slot maps (direct C-plane path).
     *
     * Store-replay overload of l1_enqueue_phy_work(): forwards to ::l1_enqueue_phy_work() with
     * use_bound_early_maps set, so the driver uses the DL/UL early slot maps supplied here
     * (already set up for this slot by the direct C-plane path) instead of the driver-context
     * early maps. When the driver is null it falls back to the simulator, which ignores
     * @p skip_mask and both slot-map pointers.
     *
     * @param[in] command                 Slot command containing PHY work to process.
     * @param[in] skip_mask               Categories to exclude; see EnqueueSkipMask.
     * @param[in] bound_early_slot_map_dl Bound early DL slot map; null if not provided.
     *                                    Ownership is not transferred (non-owning pointer).
     * @param[in] bound_early_slot_map_ul Bound early UL slot map; null if not provided.
     *                                    Ownership is not transferred (non-owning pointer).
     * @return 0 on success, non-zero on error.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] int l1_enqueue_phy_work(slot_command& command,
                                          EnqueueSkipMask skip_mask,
                                          void* bound_early_slot_map_dl,
                                          void* bound_early_slot_map_ul);
#endif

    /**
     * @brief Allocate a Task from the driver pool, initialise, and push onto the DL queue.
     *
     * Wrapper over cuphydriver l1_push_new_dl_task(). The caller passes a work-function
     * pointer with task_work_function-compatible signature without including task.hpp.
     *
     * @param[in] ts_exec_ns  Execution timestamp in nanoseconds (from std::chrono::system_clock).
     * @param[in] name        Human-readable task name for diagnostics.
     * @param[in] fn          Work function — signature must match task_work_function.
     * @param[in] arg         Opaque arg passed through to the work function.
     * @param[in] first_cell  First-cell parameter forwarded to Task::init().
     * @param[in] num_cells   Num-cells parameter forwarded to Task::init().
     * @param[in] num_tasks   Num-tasks parameter forwarded to Task::init().
     * @param[in] desired_wid Worker affinity; use INVALID_WORKER_ID for any free DL worker.
     * @return true on success; false if task allocation failed.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] bool l1_push_new_dl_task(uint64_t ts_exec_ns, const char* name,
                                           l1_task_work_fn_t fn, void* arg,
                                           int first_cell, int num_cells, int num_tasks,
                                           worker_id desired_wid);

    /**
     * @brief Allocate a Task from the driver pool, initialise, and push onto the UL TaskList.
     *
     * Wrapper over cuphydriver l1_push_new_ul_task(). This entry point always
     * targets UL workers. It does not describe all L2A UL work: on the
     * STORE_REPLAY path, UL C-plane batches use this list, but UL channel-aggr
     * (PUSCH/PUCCH/PRACH/SRS/UL_BFW) is pushed with @c l1_push_new_dl_tasks_bulk.
     *
     * @param[in] ts_exec_ns  Execution timestamp in nanoseconds (from std::chrono::system_clock).
     * @param[in] name        Human-readable task name for diagnostics.
     * @param[in] fn          Work function — signature must match task_work_function.
     * @param[in] arg         Opaque arg passed through to the work function.
     * @param[in] first_cell  First-cell parameter forwarded to Task::init().
     * @param[in] num_cells   Num-cells parameter forwarded to Task::init().
     * @param[in] num_tasks   Num-tasks parameter forwarded to Task::init().
     * @param[in] desired_wid Worker affinity; use INVALID_WORKER_ID for any free UL worker.
     * @return @c true on success; @c false if task allocation failed.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] bool l1_push_new_ul_task(uint64_t ts_exec_ns, const char* name,
                                           l1_task_work_fn_t fn, void* arg,
                                           int first_cell, int num_cells, int num_tasks,
                                           worker_id desired_wid);

    /**
     * @brief Allocate, initialise, and push a batch of tasks onto the DL TaskList under a single lock.
     *
     * Wrapper over cuphydriver l1_push_new_dl_tasks_bulk(). Captures a single
     * timestamp before the call; all tasks in the batch share @p ts_exec_ns.
     * On the STORE_REPLAY path L2A also pushes UL channel-aggr TaskSpecs
     * here (PUSCH/PUCCH/PRACH/SRS/UL_BFW). UL C-plane batches stay on the
     * UL TaskList.
     *
     * @param[in] ts_exec_ns  Shared execution timestamp in nanoseconds.
     * @param[in] specs       Non-owning view of TaskSpec descriptors; specs.size()
     *                        must be <= TaskSpec::BULK_MAX.
     * @return Number of tasks successfully pushed.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] int l1_push_new_dl_tasks_bulk(uint64_t ts_exec_ns,
                                                std::span<const TaskSpec> specs);

    /**
     * @brief Allocate, initialise, and push a batch of tasks onto the UL TaskList under a single lock.
     *
     * STORE_REPLAY UL C-plane uses per-task @c l1_push_new_ul_task, not this
     * bulk helper. UL channel-aggr is pushed with @c l1_push_new_dl_tasks_bulk.
     *
     * @param[in] ts_exec_ns  Shared execution timestamp in nanoseconds.
     * @param[in] specs       Non-owning view of TaskSpec descriptors; specs.size()
     *                        must be <= TaskSpec::BULK_MAX.
     * @return Number of tasks successfully pushed.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] int l1_push_new_ul_tasks_bulk(uint64_t ts_exec_ns,
                                                std::span<const TaskSpec> specs);

    /**
     * @brief Set output callbacks for PHY processing
     * @param cb Callbacks structure with function pointers
     * @return Status code (0 for success, negative for error)
     */
    int l1_set_output_callback(callbacks& cb);

    /**
     * @brief Update cell configuration for grid size
     * @param mplane_id M-plane identifier
     * @param grid_sz Grid size in resource blocks
     * @param dl true for downlink, false for uplink
     * @return Status code (0 for success, negative for error)
     */
    int l1_cell_update_cell_config(uint16_t mplane_id, uint16_t grid_sz, bool dl);
    
    /**
     * @brief Update cell configuration for MAC address and VLAN
     * @param mplane_id M-plane identifier
     * @param dst_mac Destination MAC address
     * @param vlan_tci VLAN Tag Control Information
     * @return Status code (0 for success, negative for error)
     */
    int l1_cell_update_cell_config(uint16_t mplane_id, std::string dst_mac, uint16_t vlan_tci);
    
    /**
     * @brief Update cell configuration for eAxC IDs
     * @param mplane_id M-plane identifier
     * @param eaxcids_ch_map Map of channel to eAxC ID vectors
     * @return Status code (0 for success, negative for error)
     */
    int l1_cell_update_cell_config(uint16_t mplane_id, std::unordered_map<int, std::vector<uint16_t>>& eaxcids_ch_map);
    
    /**
     * @brief Update cell configuration with multiple attributes
     * @param mplane_id M-plane identifier
     * @param attrs Map of attribute names to values
     * @param res Result map for status of each attribute update
     * @return Status code (0 for success, negative for error)
     */
    int l1_cell_update_cell_config(uint16_t mplane_id, std::unordered_map<std::string, double>& attrs, std::unordered_map<std::string, int>& res);
    
    /**
     * @brief Update cell attenuation value
     * @param mplane_id M-plane identifier
     * @param attenuation_dB Attenuation value in dB
     * @return Status code (0 for success, negative for error)
     */
    int l1_cell_update_attenuation(uint16_t mplane_id, float attenuation_dB);

    /**
     * @brief Attach this thread to the PHY driver's CUDA primary context (no-op if no driver)
     */
    void l1_bind_thread_to_phy_cuda_context();
    
    /**
     * @brief Update GPS timing synchronization parameters
     * @param alpha GPS alpha value
     * @param beta GPS beta value
     * @return Status code (0 for success, negative for error)
     */
    int l1_update_gps_alpha_beta(uint64_t alpha,int64_t beta);
    
    /**
     * @brief Update full cell PHY configuration
     * @param cell_pinfo Cell PHY information structure
     * @param fn Callback function for cell update completion
     * @return Status code (0 for success, negative for error)
     */
    int l1_cell_update_cell_config(struct cell_phy_info& cell_pinfo, ::CellUpdateCallBackFn& fn);
    /**
     * @brief Update full cell PHY configuration (single caller-runs entry point).
     *
     * Routes internally: active cells -> offload PRACH handover (ENABLE_FAPI_STORE_REPLAY);
     * otherwise the synchronous in-place reconfig.
     * @param cell_pinfo Cell PHY information structure.
     * @return Status code (0 for success, negative for error).
     */
    [[nodiscard]] int l1_cell_update_cell_config_caller_runs(cell_phy_info& cell_pinfo);

#ifdef ENABLE_FAPI_STORE_REPLAY
    /**
     * @brief Slot-boundary drain for the offload PRACH reconfig handover.
     * Call once per SLOT.INDICATION; lock-free no-op unless a handover is armed.
     */
    void l1_try_commit_prach_offload_handover();
#endif // ENABLE_FAPI_STORE_REPLAY

    /**
     * @brief Dry-run: check if a new phyCellId can be updated successfully
     * @param cell_id cell_id
     * @param new_phy_cell_id New phyCellId
     * @return true if the phyCellId can't be updated successfully
     */
    bool l1_phy_cell_id_mismatch(int cell_id, uint16_t new_phy_cell_id);

    /**
     * @brief Lock the cell configuration update mutex
     * @return Status code (0 for success, negative for error)
     */
    int     l1_lock_update_cell_config_mutex();
    
    /**
     * @brief Unlock the cell configuration update mutex
     * @return Status code (0 for success, negative for error)
     */
    int     l1_unlock_update_cell_config_mutex();
    
    /**
     * @brief Get PRACH start RO (Resource Occasion) index
     * @param phy_cell_id PHY cell identifier
     * @return PRACH start RO index
     */
    uint8_t l1_get_prach_start_ro_index(uint16_t phy_cell_id);
    
    /**
     * @brief Allocate SRS channel estimation buffer pool
     * @param requestedBy Identifier of requester
     * @param phy_cell_id PHY cell identifier
     * @param poolSize Size of buffer pool to allocate
     * @return true if allocation successful, false otherwise
     */
    bool allocSrsChesBuffPool(uint32_t requestedBy, uint16_t phy_cell_id, uint32_t poolSize);
    
    /**
     * @brief Deallocate SRS channel estimation buffer pool
     * @param phy_cell_id PHY cell identifier
     * @return true if deallocation successful, false otherwise
     */
    bool deAllocSrsChesBuffPool(uint16_t phy_cell_id);
    
    /**
     * @brief Copy transport block to GPU buffer
     * @param cell_id Cell identifier
     * @param tb_buff Transport block buffer (host memory)
     * @param gpu_buff_ref Reference to GPU buffer pointer
     * @param tb_len Transport block length in bytes
     * @param slot_index Slot index for buffer management
     */
    void  l1_copy_TB_to_gpu_buf(uint16_t cell_id, uint8_t * tb_buff, uint8_t ** gpu_buff_ref, uint32_t tb_len, uint8_t slot_index, uint16_t sfn = 0);

    /**
     * Resolve the PDSCH TB GPU pointer — see @c l1_stage_tb_h2d in cuphydriver.
     *
     * Does not fill the driver memcpy helper. Must be called once per cell
     * that has TX_DATA before the L2A PDSCH aggr worker submits
     * @c l1_submit_tb_h2d.
     *
     * @param[in]  phy_cell_id  Physical cell id.
     * @param[in]  shm_src      TB source bytes in shared memory; must remain valid for the call.
     * @param[in]  slot_index   Ring slot index for buffer management.
     * @param[out] gpu_buf_out  Receives the staged GPU buffer pointer on success.
     * @return CUPHY_STATUS_SUCCESS on success; CUPHY_STATUS_INVALID_ARGUMENT if
     *         the driver is not initialised, @p shm_src's size would narrow past
     *         @c uint32_t, the cell is not found, or the GPU buffer is unavailable.
     *         Marked [[nodiscard]] — the caller must check this return value.
     * @pre  Called on the **message thread** only; not thread-safe.
     */
    [[nodiscard]] int l1_stage_tb_h2d(uint16_t                 phy_cell_id,
                                     std::span<const uint8_t> shm_src,
                                     uint8_t                  slot_index,
                                     uint8_t**                gpu_buf_out);

    /**
     * Submit packed TB H2D copies — see @c l1_submit_tb_h2d in cuphydriver.
     *
     * Called from the L2A PDSCH aggr worker. Does not wait. The slot-keyed
     * COMPLETE event is recorded even when the batched memcpy fails.
     *
     * @param[in] sfn     Slot SFN (logging).
     * @param[in] slot    Slot index within the radio frame (event index).
     * @param[in] copies  Dense copy list packed from the TX_DATA ring.
     * @return CUPHY_STATUS_* encoded as @c int.
     * @pre Called from an L2A PDSCH aggr worker that is already a CUDA client
     *      of the copy-manager context.
     */
    [[nodiscard]] int l1_submit_tb_h2d(uint16_t                        sfn,
                                       uint8_t                         slot,
                                       std::span<const l1_tb_h2d_copy> copies);

    /**
     * @brief True if the dedicated H2D copy thread is enabled (YAML @c enable_h2d_copy_thread).
     */
    [[nodiscard]] bool l1_get_h2d_copy_thread_enable() const noexcept;
    /**
     * Cached @c PdschTbSource from construction (driver YAML or standalone @c make).
     * Immutable for the process.
     * @return @c PdschTbSource::DriverH2D (CPU_DATA + H2D into @c pdsch_tb_buffer) or
     *         @c PdschTbSource::L2StagedGpuData (NVIPC GPU_DATA already on device; skip alloc/H2D).
     *         Callers must check the result ([[nodiscard]]).
     */
    [[nodiscard]] PdschTbSource l1_pdsch_tb_source() const noexcept
    {
        return pdsch_tb_source_;
    }
    int l1_cv_mem_bank_update(uint32_t cell_id,uint16_t rnti, uint16_t buffer_idx, uint16_t reportType, uint16_t startPrbGrp,uint32_t srsPrbGrpSize,uint16_t numPrgs,
        uint8_t nGnbAnt,uint8_t nUeAnt,uint32_t offset, uint8_t* srsChEsts, uint16_t startValidPrg, uint16_t nValidPrg);
    int l1_cv_mem_bank_retrieve_buffer(uint32_t cell_id,uint16_t rnti, uint16_t buffer_idx, uint16_t reportType, uint8_t *pSrsPrgSize, uint16_t* pSrsStartPrg, uint16_t* pSrsStartValidPrg, uint16_t* pSrsNValidPrg, cuphyTensorDescriptor_t* descr, uint8_t** ptr);
    int l1_cv_mem_bank_update_buffer_state(uint32_t cell_id, uint16_t buffer_idx, slot_command_api::srsChestBuffState srs_chest_buff_state);
    int l1_cv_mem_bank_get_buffer_state(uint32_t cell_id, uint16_t buffer_idx, slot_command_api::srsChestBuffState *srs_chest_buff_state);
    int l1_bfw_coeff_retrieve_buffer(uint32_t cell_id, bfw_buffer_info* ptr);
    int l1_mMIMO_enable_info(uint8_t *pMuMIMO_enable);
    int l1_enable_srs_info(uint8_t *pEnable_srs);
    uint32_t l1_get_cell_group_num();

    /**
     * Get the number of cell instances provisioned for standalone mode.
     *
     * This is the capacity supplied to the L2 adapter standalone constructor,
     * typically from the number of entries in the YAML @c instances list. It
     * is not the number of cells that the current build can safely process.
     *
     * @return Standalone cell capacity, or zero when backed by a real driver.
     * The caller must check the returned value because this method is @c [[nodiscard]].
     */
    [[nodiscard]] uint32_t get_standalone_cell_capacity() const noexcept;

    /**
     * Get the number of cells the L2 adapter may process.
     *
     * A real driver supplies its configured cell-group count. In standalone
     * mode, the provisioned capacity is limited by @c MAX_CELLS_PER_SLOT so
     * per-cell storage and slot-processing loops remain in bounds.
     *
     * @return Configured processing cell count for the current proxy mode. The
     * caller must check the returned value because this method is @c [[nodiscard]].
     */
    [[nodiscard]] uint32_t get_processing_cell_count();

    [[nodiscard]] tl::expected<slot_command_api::pucch_capacity, int> l1_get_pucch_capacity();
    int l1_get_ch_segment_proc_enable_info(uint8_t* ch_seg_proc_enable);
    bool l1_incr_recovery_slots();
    bool l1_incr_all_obj_free_slots();
    void l1_reset_all_obj_free_slots();
    void l1_reset_recovery_slots();
    bool l1_get_aggr_obj_free_status();
    /**
     * Validate and store a static-beamforming DBT PDU in the fronthaul of @p cell_id.
     *
     * @param[in] cell_id Carrier index of the cell
     * @param[in] dbt_pdu DBT PDU bytes, exactly as long as the buffer L2 sent
     * @return void when stored, or when no PHY driver is attached (standalone mode); otherwise
     *         why the PDU was not stored. Nothing is stored on failure.
     */
    [[nodiscard]] tl::expected<void, nv::DbtPduFault> l1_storeDBTPdu(uint16_t cell_id, std::span<const uint8_t> dbt_pdu);
    [[nodiscard]] int l1_resetDBTStorage(uint16_t cell_id);
    int l1_getBeamWeightsSentFlag(uint16_t cell_id, uint16_t beamIdx);
    int l1_setBeamWeightsSentFlag(uint16_t cell_id, uint16_t beamIdx);
    int l1_staticBFWConfigured(uint16_t cell_id);
    int16_t l1_getDynamicBeamIdOffset(uint16_t cell_id);
    /**
     * Check whether the driver is using the direct FAPI-to-C-plane path.
     *
     * @return true when direct FAPI-to-C-plane is enabled, false otherwise.
     */
    [[nodiscard]] bool l1_isFapiToCplaneDirect();
    /**
     * Record one prior-slot direct BFW CVI completion for C-plane consumption.
     *
     * @param[in] cell_id SDK cell index the record belongs to.
     * @param[in] record Producer-built BFW completion record.
     * @return 0 on success, non-zero on error.
     */
    [[nodiscard]] int l1_recordDirectBfwCviRecord(uint16_t cell_id, const direct_bfw_cvi_record& record);
    int l1_get_send_static_bfw_wt_all_cplane();
    void l1_resetBatchedMemcpyBatches();
    uint8_t l1_get_enable_weighted_average_cfo();
    [[nodiscard]] bool l1_get_split_ul_cuda_streams();

    /**
     * @brief Return the worker_id for the DL worker at the given index.
     *
     * Mirrors @c ::l1_get_dl_worker_id. Does not consult
     * @c enable_dl_core_affinity. For STORE_REPLAY C-plane pins use
     * @c l1_get_dl_cplane_worker_id.
     *
     * @param[in] worker_index Zero-based DL worker index.
     * @return Indexed DL @c worker_id, or @c INVALID_WORKER_ID if the driver
     *         handle is null or @p worker_index is out of range.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] worker_id l1_get_dl_worker_id(int worker_index);

    /**
     * @brief Return the worker_id for the UL worker at the given index.
     *
     * Mirrors @c ::l1_get_ul_worker_id. Does not apply a C-plane affinity gate.
     *
     * @param[in] worker_index Zero-based UL worker index.
     * @return Indexed UL @c worker_id, or @c INVALID_WORKER_ID if the driver
     *         handle is null or @p worker_index is out of range.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] worker_id l1_get_ul_worker_id(int worker_index);

    /**
     * @brief Number of DL cores available for C-plane affinity.
     *
     * Mirrors @c ::l1_get_dl_cplane_worker_count. Stable after driver
     * construction; callers may cache it.
     *
     * @return Pool size, or 0 if the driver handle is null.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] int l1_get_dl_cplane_worker_count() noexcept;

    /**
     * @brief worker_id for DL C-plane pool index @p worker_index.
     *
     * Mirrors @c ::l1_get_dl_cplane_worker_id (affinity + range gated).
     *
     * @param[in] worker_index Zero-based index in the DL C-plane pool.
     * @return Pinned DL @c worker_id on success; @c INVALID_WORKER_ID if the
     *         driver handle is null, affinity is off, or @p worker_index is
     *         out of range.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] worker_id l1_get_dl_cplane_worker_id(int worker_index);

    /**
     * @brief Whether YAML @c enable_dl_core_affinity is set.
     *
     * Mirrors @c ::l1_dl_core_affinity_enabled. Init-time logging; pin
     * decisions use @c l1_get_dl_cplane_worker_id.
     *
     * @return @c true if affinity is enabled; @c false if the driver handle
     *         is null or the YAML flag is 0.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] bool l1_dl_core_affinity_enabled();

    /**
     * @brief Number of UL cores C-plane batches may land on.
     *
     * Mirrors @c ::l1_get_ul_cplane_worker_count. UL C-plane is never pinned.
     *
     * @return UL worker count, or 0 if the driver handle is null.
     * @thread_safety Safe after @c PHYDriverProxy::make().
     */
    [[nodiscard]] int l1_get_ul_cplane_worker_count();

    /**
     * @brief Get the current state of DL TX notification
     * @return Current state of DL TX notification (true if enabled, false if disabled)
     */
    [[nodiscard]] bool l1_get_dl_tx_notification() const noexcept;

    [[nodiscard]] uint8_t l1_get_cpu_task_tracing_mode() const noexcept;

private:
    PHYDriverProxy(phydriver_handle driver, mplane_config const& config) :
        driver_(driver),
        config_(config),
        // Immutable after PhyDriverCtx construction — cache once.
        pdsch_tb_source_(driver != nullptr
                                     ? ::l1_pdsch_tb_source(driver)
                                     : PdschTbSource::DriverH2D)
    {
    }

    // Constructor for L2adapter standalone (no cuphydriver)
    explicit PHYDriverProxy(int max_cell_num, PdschTbSource pdsch_tb_source,
                            const slot_command_api::pucch_capacity_overrides& pucch_overrides)
        : config_(max_cell_num)
        , pdsch_tb_source_(pdsch_tb_source)
        , standalone_pucch_capacity_(pucch_overrides.resolve(get_processing_cell_count()))
    {
        if (!slot_command_api::is_valid_pucch_capacity(standalone_pucch_capacity_))
        {
            throw std::invalid_argument("Invalid standalone PUCCH capacity");
        }
        for (int i = 0; i < max_cell_num; i++)
        {
            // Set all default values to 0
            memset(&config_[i], 0, sizeof(cell_mplane_info));

            // Add L2SA test required configurations here
            config_[i].mplane_id = i + 1;
        }
    }

public:
    PHYDriverProxy(const PHYDriverProxy&) = delete;
    PHYDriverProxy&   operator=(const PHYDriverProxy&) = delete;

    // Get cell_mplane_info by cell_id
    cell_mplane_info& getMPlaneConfig(int32_t cell_id);

    // Get cell_mplane_info by mplane_id
    cell_mplane_info& getMPlaneConfigByMplaneId(uint32_t mplane_id);

    // Get cell_mplane_info list
    std::vector<cell_mplane_info>& getMPlaneConfigList();

    bool driver_exist()
    {
        return driver_ != nullptr;
    }

    phydriver_handle get_driver()
    {
        return driver_;
    }

private:
    phydriver_handle       driver_{nullptr};
    mplane_config          config_;
    const PdschTbSource    pdsch_tb_source_{PdschTbSource::DriverH2D};
    const slot_command_api::pucch_capacity standalone_pucch_capacity_{};
};
} // namespace nv
#endif // NV_PHY_DRIVER_PROXY_HPP_INCLUDED_
