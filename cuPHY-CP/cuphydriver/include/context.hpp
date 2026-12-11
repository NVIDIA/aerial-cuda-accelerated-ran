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

#ifndef PHYDRIVER_CTX_H
#define PHYDRIVER_CTX_H

#include <atomic>
#include <memory>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <condition_variable>
#ifdef ENABLE_FAPI_STORE_REPLAY
#include "prach_offload_reconfig.hpp"
#endif
#include "bfw_completion_gate.hpp"
#include "constant.hpp"
#include "cuphydriver_api.hpp"
#include "worker.hpp"
#include "task.hpp"
#include "cell.hpp"
#include "gpudevice.hpp"
#include "phychannel.hpp"
#include "phypusch_aggr.hpp"
#include "phypucch_aggr.hpp"
#include "phyprach_aggr.hpp"
#include "phypdsch_aggr.hpp"
#include "phypdcch_aggr.hpp"
#include "phypbch_aggr.hpp"
#include "phycsirs_aggr.hpp"
#include "physrs_aggr.hpp"
#include "dl_validation_params.hpp"

#include "fh.hpp"
#include "slot_map_ul.hpp"
#include "slot_map_dl.hpp"
#include "dlbuffer.hpp"
#include "ulbuffer.hpp"
#include "mps.hpp"
#include "order_entity.hpp"
#include "order_kernel_functions.hpp"
#include "generic_kernel_functions.hpp"
#include "memfoot.hpp"
#include "harq_pool.hpp"
#include "wavgcfo_pool.hpp"
#include <slot_command/slot_command.hpp>
#include "metrics.hpp"
#include "cv_memory_bank_srs_chest.hpp"
#include "ul_pcap_capture_thread.hpp"
#include "perf_metrics/percentile_tracker.hpp"
#include "pdsch_h2d_copy_manager.hpp"

class FrameworkCPlaneService;

namespace nv {
struct MlBfwConfig;
}

// Current max. limit of green contexts used in cuphydriver. 7 green contexts are currently used.
// Affects size of various vectors/arrays in PhyDriverCtx. Increase if you plan to add more green contexts.
#define CURRENT_MAX_GREEN_CTXS 10

#define CUPHYDRIVER_PDSCH_USE_BATCHED_COPY 1
#define BATCHED_COPY_THREAD_COPY_GRANULARITY 20 // Used only when CUPHYDRIVER_PDSCH_USE_BATCHED_COPY is set; can set to something lower than cells scheduled to explore perf. Could use DL_MAX_CELLS_PER_SLOT instead too.

#define USE_MEMSET_KERNEL_GRAPH 1  // 0 = legacy streams path, 1 = CUDA graph path (default)
#define USE_MULTIPLE_WRITES_READY_FLAG_KERNEL 1 // 0 = one kernel launch (kernel_write kernel) per NIC (legacy), 1 = single kernel launch (kernel_multiple_writes kernel) for all NICs (default); launched after compression kernel to set GpuComm ready flags per NIC port

#define USE_COMPRESSION_KERNEL_GRAPH 1  // 0 = legacy streams path, 1 = CUDA graph path (default). Applies to DL compression kernels
#if USE_COMPRESSION_KERNEL_GRAPH && !USE_MULTIPLE_WRITES_READY_FLAG_KERNEL
#error "USE_COMPRESSION_KERNEL_GRAPH requires USE_MULTIPLE_WRITES_READY_FLAG_KERNEL (the legacy per-NIC kernel_write path is not supported in the graph)"
#endif
#define SERIALIZE_COMPRESSION_KERNELS_IN_GRAPH 0 // 0 = compression kernel nodes run in parallel in the graph (default), 1 = serialized in the order of the streams path (BFP/no compression, then mod compression). Only applies if USE_COMPRESSION_KERNEL_GRAPH is 1

void default_err_hndl(const char*);
void default_inf_hndl(const char*);

struct fh_memreg_buf {
    MemRegHandle        memreg;
    MemRegInfo memreg_info;
    void* buffer_ptr;
    size_t buffer_size;
};

typedef struct aggr_obj_error_info{
    bool prevSlotNonAvail;
    uint32_t nonAvailCount;
    uint32_t availCount;
    uint32_t l1RecoverySlots;
}aggr_obj_error_info_t;

typedef enum aggr_stream_pusch_index
{
    PHASE1_SPLIT_STREAM1 = 0,
    PHASE1_SPLIT_STREAM2 = 1,
    PHASE2_SPLIT_STREAM1 = 2,
    PHASE2_SPLIT_STREAM2 = 3
} aggr_stream_pusch_index;

typedef struct ok_tb_config_info
{
    uint32_t num_rx_packets[MAX_UL_SLOTS_OK_TB];
    uint32_t num_pusch_prbs[MAX_UL_SLOTS_OK_TB];
    uint32_t num_prach_prbs[MAX_UL_SLOTS_OK_TB];
    uint8_t		frameId[MAX_UL_SLOTS_OK_TB];
    uint8_t		subframeId[MAX_UL_SLOTS_OK_TB];
    uint8_t		slotId[MAX_UL_SLOTS_OK_TB];
    uint16_t    pusch_eAxC_map[MAX_AP_PER_SLOT];
    uint32_t    pusch_eAxC_num;
    uint16_t    prach_eAxC_map[MAX_AP_PER_SLOT];
    uint32_t    prach_eAxC_num;
    uint32_t    pusch_prb_symbol_map[MAX_UL_SLOTS_OK_TB][ORAN_PUSCH_SYMBOLS_X_SLOT];
    uint32_t    num_order_cells_sym_mask[MAX_UL_SLOTS_OK_TB][ORAN_PUSCH_SYMBOLS_X_SLOT];        
    int cell_id;
}ok_tb_config_info_t;

typedef struct ok_tb_config_srs_info
{
    uint32_t num_rx_packets[MAX_UL_SLOTS_OK_TB];
    uint32_t num_srs_prbs[MAX_UL_SLOTS_OK_TB];
    uint8_t		frameId[MAX_UL_SLOTS_OK_TB];
    uint8_t		subframeId[MAX_UL_SLOTS_OK_TB];
    uint8_t		slotId[MAX_UL_SLOTS_OK_TB];
    uint16_t    srs_eAxC_map[MAX_AP_PER_SLOT_SRS];
    uint32_t    srs_eAxC_num;
    int cell_id;
}ok_tb_config_srs_info_t;

struct ok_tb_config_ulpia_info final
{
    uint32_t num_rx_packets[MAX_UL_SLOTS_OK_TB]{};   ///< Packets captured per slot (written by receive_kernel_for_test_bench)
    uint32_t num_ulpia_prbs[MAX_UL_SLOTS_OK_TB]{};   ///< ULPI-A PRBs captured per slot
    uint8_t  frameId[MAX_UL_SLOTS_OK_TB]{};          ///< O-RAN frameId of each captured slot
    uint8_t  subframeId[MAX_UL_SLOTS_OK_TB]{};       ///< O-RAN subframeId of each captured slot
    uint8_t  slotId[MAX_UL_SLOTS_OK_TB]{};           ///< O-RAN slotId of each captured slot
    uint16_t ulpia_eAxC_map[MAX_AP_PER_SLOT_SRS]{};  ///< ULPI-A eAxC map (up to 32 layers)
    uint32_t ulpia_eAxC_num{};                       ///< Number of valid entries in ulpia_eAxC_map
    int      cell_id{};                              ///< Cell this test-bench capture belongs to
};
using ok_tb_config_ulpia_info_t = ok_tb_config_ulpia_info;

typedef struct fapi_srs_stats_info
{
    uint32_t slot_on_time_fapi_packets_srs;
    uint32_t slot_early_fapi_packets_srs;
    uint32_t slot_late_fapi_packets_srs;
}fapi_srs_stats_info_t;

enum timing_type
{
    EARLY,
    ONTIME,
    LATE,
    MAX_TIMING_TYPES,
};

/*
 * General cuPHYDriver context class (one context per execution)
 */
class PhyDriverCtx {
public:
    PhyDriverCtx(const context_config& ctx_cfg);
    PhyDriverCtx(const context_config & ctx_cfg, bool minimal); 
    ~PhyDriverCtx();
    [[nodiscard]] bool isMinimalPhyDriver() const;
    bool     isValidation();
    bool     isCPlaneDisabled() const;
    bool     isFapiToCplaneDirect() const;
    /// Get max concurrent C-plane transaction slots.
    [[nodiscard]] std::size_t getCplaneMaxConcurrentTransactions() const;

    void         setEarlySlotMapDl(SlotMapDl* sm) { early_slot_map_dl_ = sm; }
    SlotMapDl*   getEarlySlotMapDl() const        { return early_slot_map_dl_; }
    void         setEarlySlotMapUl(SlotMapUl* sm) { early_slot_map_ul_ = sm; }
    SlotMapUl*   getEarlySlotMapUl() const        { return early_slot_map_ul_; }

    [[nodiscard]] FrameworkCPlaneService* getFrameworkCPlaneService();

    /**
     * Record a prior-slot direct BFW CVI completion into the framework C-plane service store.
     *
     * Thin delegator to FrameworkCPlaneService::record_bfw_cvi.
     *
     * @param[in] cell_id SDK cell index the record belongs to.
     * @param[in] record Producer-built BFW completion record.
     * @return 0 on success, -1 if the service is absent or validation fails.
     * @see FrameworkCPlaneService::record_bfw_cvi
     */
    [[nodiscard]] int recordDirectBfwCviRecord(uint16_t cell_id, const direct_bfw_cvi_record& record);
    std::vector<Cell*>     getSortedCells() const;

    /////////////////////////////////////////////////////////////////////
    //// Start
    /////////////////////////////////////////////////////////////////////
    int  start();
    int  isActive() { return active; }
    void setActive() { active = true; }
    void setInactive() { active = false; }

    /////////////////////////////////////////////////////////////////////
    //// L2 Callbacks
    /////////////////////////////////////////////////////////////////////
    int  setUlCb(slot_command_api::ul_slot_callbacks& _ul_cb);
    bool getUlCb(slot_command_api::ul_slot_callbacks& cb);
    int  setDlCb(slot_command_api::dl_slot_callbacks& _dl_cb);
    bool getDlCb(slot_command_api::dl_slot_callbacks& cb);
    int setCellUpdateCb(::CellUpdateCallBackFn& callback);
    bool cellUpdateCbExists();
    /////////////////////////////////////////////////////////////////////
    //// SlotMap management
    /////////////////////////////////////////////////////////////////////
    SlotMapUl* getNextSlotMapUl();
    SlotMapDl* getNextSlotMapDl();

    struct slot_params_aggr* getNextSlotCmd();

    /////////////////////////////////////////////////////////////////////
    //// TaskList management
    /////////////////////////////////////////////////////////////////////
    TaskList* getTaskListUl();
    TaskList* getTaskListDl();
    TaskList* getTaskListDlVal();
    TaskList* getTaskListDebug();
    Task*     getNextTask();

    /////////////////////////////////////////////////////////////////////
    //// Cell management
    /////////////////////////////////////////////////////////////////////
    int     addNewCell(const cell_mplane_info& m_plane_info,uint32_t idx);
    int     setCellPhyByMplane(struct cell_phy_info& cell_pinfo);
    Cell *  getCellById(cell_id_t c_id);
    Cell *  getCellByIdx(uint32_t idx);
    Cell *  getCellByPhyId(uint16_t c_phy_id);
    Cell *  getCellByMplaneId(uint16_t mplane_id);

    /**
     * @brief Check if the phyCellId can't be updated successfully
     * @param c_phy_id_old old phyCellId of the cell
     * @param c_phy_id_new new phyCellId to be updated
     * @param cell_id cell identifier
     * @return true if the phyCellId can't be updated successfully
     */
    bool    phyCellIdMismatch(uint16_t c_phy_id_old, uint16_t c_phy_id_new, cell_id_t cell_id) const;
    int     setCellPhyId(uint16_t c_phy_id_old, uint16_t c_phy_id_new, cell_id_t cell_id);
    int     removeCell(uint16_t cid);
    int     getCellNum();

    /**
     * @brief Append the registered cells to @p clist, never writing past @p capacity.
     *
     * Callers size their destination by MAX_CELLS_PER_SLOT while the cell count comes from
     * configuration, so the two can disagree; when they do this clamps instead of running
     * off the end of the buffer.
     *
     * @param clist      destination array
     * @param pcellCount in/out write cursor, advanced by the number of cells appended
     * @param capacity   number of entries @p clist can hold
     * @return 0 on success, -1 if more cells are registered than fit. On -1, @p clist is
     *         filled to @p capacity and @p pcellCount is clamped to it, so the caller's
     *         subsequent `for(i < *pcellCount)` loops stay in bounds.
     */
    int     getCellList(Cell **clist, uint32_t *pcellCount, size_t capacity);

    /// Deduces @p capacity from the array extent so a call site cannot overstate it.
    template <size_t N>
    int     getCellList(Cell* (&clist)[N], uint32_t *pcellCount)
    {
        return getCellList(clist, pcellCount, N);
    }

    /// @return number of cell indices written, bounded by @p cell_idx_list.size().
    [[nodiscard]]
    int     getCellIdxList(std::array<uint32_t,MAX_CELLS_PER_SLOT>& cell_idx_list);
    uint8_t getUeMode() const;

    /////////////////////////////////////////////////////////////////////
    //// Worker management
    /////////////////////////////////////////////////////////////////////
    int       addGenericWorker(std::unique_ptr<Worker> w);
    Worker*   getWorkerById(worker_id id);
    worker_id getULWorkerID(int worker_index);
    worker_id getDLWorkerID(int worker_index);
    int       getNumDLWorkers();
    int       getNumULWorkers();
    int       removeWorker(worker_id id);

    /////////////////////////////////////////////////////////////////////
    //// GPU management
    /////////////////////////////////////////////////////////////////////
    GpuDevice* getGpuById(int id);
    int        getGpuNum();
    GpuDevice* getFirstGpu();

    /////////////////////////////////////////////////////////////////////
    //// PhyChannel
    /////////////////////////////////////////////////////////////////////
    int                 createIOBuffers();
    OrderEntity*        getNextOrderEntity(int32_t* cell_idx_list, uint8_t cell_idx_list_size, OrderEntity* oe,bool new_order_entity);
    uint16_t            getStartSectionIdSrs() const;
    uint16_t            getStartSectionIdPrach() const;
    uint8_t             getEnableUlCuphyGraphs() const;
    uint8_t             getEnableDlCuphyGraphs() const;
    uint32_t            getUlOrderTimeoutCPU() const;
    uint32_t            getUlOrderTimeoutGPU() const;
    uint32_t            getUlOrderTimeoutGPUSrs() const;
    uint32_t            getUlSrsAggr3TaskLaunchOffsetNs() const;
    /**
     * @brief SRS task1 order/channel launch offset from T0 (nanoseconds).
     * Used when gpu_init_comms_via_cpu is enabled for SRS UL order and TaskUL1AggrSrs scheduling.
     * @return Offset in nanoseconds after the slot boundary (T0).
     */
    [[nodiscard]] uint32_t getUlSrsTask1OrderLaunchOffsetNs() const;
    uint8_t             getUlOrderTimeoutGPULogEnable() const;
    uint32_t            getUlOrderMaxRxPkts() const;
    uint32_t            getUlOrderRxPktsTimeout() const;
    uint32_t            getUlOrderTimeoutLogInterval() const;
    uint8_t             getUlOrderKernelMode() const;
    [[nodiscard]] const OrderKernelFunctions& getOrderKernelFunctions() const { return order_kerns_; }
    [[nodiscard]] const GenericCudaKernelFunctions& getGenericKernelFunctions() const { return generic_kerns_; }
    [[nodiscard]] CUfunction getMemsetKernelDl() const { return memset_kernel_dl_; }
    /**
     * Return the memset graph exec handle for the given slot-derived index.
     * @param[in] dl_buf_idx Slot derived index in [0, DL_HELPER_MEMSET_BUFFERS_PER_CTX).
     * @return CUgraphExec handle; caller must check (clamping to 0 on OOB is logged).
     */
    [[nodiscard]] CUgraphExec getMemsetKernelGraphExec(uint32_t dl_buf_idx) const {
        const uint32_t safe_idx = (dl_buf_idx < DL_HELPER_MEMSET_BUFFERS_PER_CTX) ? dl_buf_idx : 0U;
        if (safe_idx != dl_buf_idx) {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                       "getMemsetKernelGraphExec: dl_buf_idx {} out of range, clamping to 0", dl_buf_idx);
        }
        return memset_kernel_graph_execs_[safe_idx];
    }
    /**
     * Return the memset graph node handle for the given slot-derived index.
     * @param[in] dl_buf_idx Slot derived index in [0, DL_HELPER_MEMSET_BUFFERS_PER_CTX).
     * @return CUgraphNode handle; caller must check (clamping to 0 on OOB is logged).
     */
    [[nodiscard]] CUgraphNode getMemsetKernelGraphNode(uint32_t dl_buf_idx) const {
        const uint32_t safe_idx = (dl_buf_idx < DL_HELPER_MEMSET_BUFFERS_PER_CTX) ? dl_buf_idx : 0U;
        if (safe_idx != dl_buf_idx) {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                       "getMemsetKernelGraphNode: dl_buf_idx {} out of range, clamping to 0", dl_buf_idx);
        }
        return memset_kernel_graph_nodes_[safe_idx];
    }
    /**
     * Return the DL compression graph helper object to use for a slot.
     * @param[in] slot Slot number; the graph is chosen as slot & (DL_COMPRESSION_GRAPHS_PER_CTX - 1).
     * @return Compression graph helper for the slot.
     */
    [[nodiscard]] CompressionKernelGraphHelper* getCompressionKernelGraph(uint32_t slot) {
        return &compression_graph_helpers_[slot & (DL_COMPRESSION_GRAPHS_PER_CTX - 1)];
    }
    [[nodiscard]] CUfunction getKernelWaitEqDl() const { return kernel_wait_eq_dl_; }
    uint32_t            getUlOrderTimeoutFirstPktGPU() const;
    uint32_t            getUlOrderTimeoutFirstPktGPUSrs() const;
    [[nodiscard]] uint32_t getUlOrderTimeoutGPUUlpia() const;
    [[nodiscard]] uint32_t getUlOrderTimeoutFirstPktGPUUlpia() const;
    [[nodiscard]] uint64_t getUlUlpiaOrderKernelLaunchOffsetNs() const;
    HarqPoolManager *   getHarPoolManager() const;
    WAvgCfoPoolManager * getWAvgCfoPoolManager() const;
    CvSrsChestMemoryBank* getCvSrsChestMemoryBank() const;
    /** Max UL antenna ports from config (SRS RX / chest sizing). */
    [[nodiscard]] uint16_t            getMaxSrsAntennaPorts() const;
    /**
     * Max DL antenna ports from YAML (max DL eAxC count over all cells).
     * Used to size DL data buffers, FH allocations, BFW arrays, mod-comp params, etc.
     */
    [[nodiscard]] uint16_t            getMaxDlAntennaPorts() const;
    /**
     * Max UL antenna ports from YAML (max(PUSCH/PUCCH/PRACH/SRS) eAxC count over cells).
     * Used to size UL data buffers, eAxC maps, PUSCH/PUCCH RX tensors, etc.
     */
    [[nodiscard]] uint16_t            getMaxUlAntennaPorts() const;
    /**
     * @brief Return if green contexts (GC) mode is enabled.
     * @return Non-zero if GC enabled, zero otherwise
     */
    uint8_t             getUseGreenContexts() const;
    /**
     * @brief Return if GC workqueue feature is enabled.
     * Only relevant if green context mode is enabled
     * @return Non-zero if GC WQs enabled, zero otherwise
     */
    uint8_t             getUseGCWorkqueues() const;
    uint8_t             getUseBatchedMemcpy() const;
    int                 getMpsSmPusch() const;
    int                 getMpsSmPucch() const;
    int                 getMpsSmPrach() const;
    int                 getMpsSmUlOrder() const;
    int                 getMpsSmSrs() const;
    int                 getMpsSmPdsch() const;
    int                 getMpsSmPdcch() const;
    int                 getMpsSmPbch() const;
    int                 getMpsSmCsiRs() const;
    int                 getMpsSmDlCtrl() const;
    int                 getMpsSmGpuComms() const;

    uint8_t             getPdschFallback() const;
    /**
     * Cached YAML @c pdsch_tb_source policy for this driver context.
     *
     * @return @c PdschTbSource::DriverH2D — CPU_DATA + H2D into @c pdsch_tb_buffer;
     *         @c PdschTbSource::L2StagedGpuData — NVIPC @c GPU_DATA already on device
     *         (skip Cell alloc and H2D). Callers must check the result ([[nodiscard]]).
     */
    [[nodiscard]] PdschTbSource getPdschTbSource() const noexcept;
    MpsCtx*             getUlCtx();
    void                setUlCtx();
    MpsCtx*             getDlCtx();
    void                setDlCtx();
    MpsCtx*             getGpuCommsCtx();
    void                setGpuCommsCtx();
    cudaStream_t        getUlOrderStreamPd();
    cudaStream_t        getUlOrderStreamSrsPd();
    /// @param slot_idx Slot index within the frame; selects the stream, wrapped internally.
    [[nodiscard]] cudaStream_t getUlOrderStreamUlpiaPd(uint32_t slot_idx);
    cudaStream_t*       getUlOrderStreamsPusch();
    cudaStream_t*       getUlOrderStreamsPucch();
    cudaStream_t*       getUlOrderStreamsPrach();
    cudaStream_t&       get_stream_timing_dl() {return stream_timing_dl;};
    cudaStream_t&       get_stream_timing_ul() {return stream_timing_ul;};
    void                warmupStream(CUfunction kernel_order_func, CUfunction warmup_kernel_func, cudaStream_t stream);

    PhyUlBfwAggr*       getNextUlBfwAggr(slot_params_aggr* aggr_slot_params);
    PhyPuschAggr*       getNextPuschAggr(slot_params_aggr* aggr_slot_params);
    PhyPucchAggr*       getNextPucchAggr(slot_params_aggr* aggr_slot_params);
    PhyPrachAggr*       getNextPrachAggr(slot_params_aggr* aggr_slot_params);
    PhySrsAggr*         getNextSrsAggr(slot_params_aggr* aggr_slot_params);
    PhyDlBfwAggr*       getNextDlBfwAggr(slot_params_aggr* aggr_slot_params);
    /**
     * Record DL BFW completion for (sfn,slot) on the DL BFW stream.
     *
     * Records the event first and publishes @p sfn afterwards, so an observed sfn
     * implies the recording was already issued.
     *
     * @param[in] sfn  SFN the recording belongs to.
     * @param[in] slot 3GPP slot index in [0, SLOTS_PER_FRAME). µ=1 only.
     */
    void                recordDlBFWCompletion(uint16_t sfn, int slot);
    int                 queryDlBFWCompletion(int slot);
    [[nodiscard]] CUresult            queryDlBFWCompletion_v2(int slot);
    /**
     * Record UL BFW completion for (sfn,slot) on the UL BFW stream.
     *
     * Records the event first and publishes @p sfn afterwards, so an observed sfn
     * implies the recording was already issued.
     *
     * @param[in] sfn  SFN the recording belongs to.
     * @param[in] slot 3GPP slot index in [0, SLOTS_PER_FRAME). µ=1 only.
     */
    void                recordUlBFWCompletion(uint16_t sfn, int slot);
    int                 queryUlBFWCompletion(int slot);
    inline static constexpr uint16_t BFW_SFN_NONE = 0xFFFFU;
    /**
     * Drop any recorded SFN for @p slot, so no earlier recording can satisfy the gate.
     *
     * Called when a new coefficient reservation for that slot begins. The SFN is only
     * 10 bits, so without this a recording left from an earlier SFN cycle would alias
     * onto a fresh reservation carrying the same SFN.
     *
     * @param[in] slot 3GPP slot index; out-of-range slots are ignored.
     */
    void                invalidateDlBFWCompletion(int slot);
    /**
     * UL counterpart of invalidateDlBFWCompletion.
     *
     * @param[in] slot 3GPP slot index; out-of-range slots are ignored.
     */
    void                invalidateUlBFWCompletion(int slot);
    /**
     * Wait until the DL BFW output recorded for (sfn,slot) is readable.
     *
     * Makes the DL CUDA context current before querying. Returns without spinning when
     * the producer has not published that sfn.
     *
     * @param[in] sfn      SFN the recording must belong to.
     * @param[in] slot     3GPP slot index in [0, SLOTS_PER_FRAME). µ=1 only;
     *                     outside that range yields SlotOutOfRange.
     * @param[in] deadline Absolute give-up time on the Time::nowNs clock.
     * @return Ready when the weights are readable, otherwise SlotOutOfRange,
     *         NotRecorded, QueryFailed or TimedOut.
     */
    [[nodiscard]] nv::BfwGateVerdict waitDlBFWCompletion(uint16_t sfn, int slot, t_ns deadline);
    /**
     * Wait until the UL BFW output recorded for (sfn,slot) is readable.
     *
     * Makes the UL CUDA context current before querying. Returns without spinning when
     * the producer has not published that sfn.
     *
     * @param[in] sfn      SFN the recording must belong to.
     * @param[in] slot     3GPP slot index in [0, SLOTS_PER_FRAME). µ=1 only;
     *                     outside that range yields SlotOutOfRange.
     * @param[in] deadline Absolute give-up time on the Time::nowNs clock.
     * @return Ready when the weights are readable, otherwise SlotOutOfRange,
     *         NotRecorded, QueryFailed or TimedOut.
     */
    [[nodiscard]] nv::BfwGateVerdict waitUlBFWCompletion(uint16_t sfn, int slot, t_ns deadline);
    PhyPdschAggr*       getNextPdschAggr(slot_params_aggr* aggr_slot_params);
    PhyPdcchAggr*       getNextPdcchDlAggr(slot_params_aggr* aggr_slot_params);
    PhyPbchAggr*        getNextPbchAggr(slot_params_aggr* aggr_slot_params);
    PhyCsiRsAggr*       getNextCsiRsAggr(slot_params_aggr* aggr_slot_params);
    void*               getDlHBuffersAddr(int index);
    void*               getDlDBuffersAddr(int index);
    int                 createPrachObjects();
    int                 deletePrachObjects();
    int                 replacePrachObjects();
    /// Replace PRACH objects synchronously when no cells are active.
    [[nodiscard]] int   replacePrachObjectsCallerRuns();
    /// Return true when any cell is active.
    /// @thread_safety Lock-free cell_map scan; safe only under the non-slot LP
    ///   worker's serialization of reconfig and CONFIG/START/STOP. See definition.
    [[nodiscard]] bool  hasActiveCells() const;

#ifdef ENABLE_FAPI_STORE_REPLAY
    /**
     * Accessor for the offload active-cell PRACH reconfiguration driver.
     *
     * Encapsulates the handover state machine and the per-aggregator
     * stage/create/commit/discard orchestration; see PrachOffloadReconfig.
     *
     * Currently inert: it has no callers and is wired in once the
     * process_reconfig active-cell path drives it.
     *
     * @return reference to the owned PrachOffloadReconfig
     */
    [[nodiscard]] PrachOffloadReconfig& prachOffloadReconfig() { return prach_offload_; }
#endif

    int                 updateCellConfig(cell_id_t cell_id, cell_phy_info& cell_pinfo);
    Mutex               updateCellConfigMutex;
    int                 updateCellConfigCellId;
    ::CellUpdateCallBackFn cell_update_cb;

    uint8_t             getPuschWorkCancelMode(void) const;
    uint8_t             getPuschTdi(void) const;
    /**
     * YAML @c pusch_pack_tb_d2h_to_fapi, applied to every cell.
     * @return 1 to pack PUSCH TB payloads FAPI-tight on D2H; 0 for per-cell span D2H plus
     *         FAPI memmove. Callers must check the result ([[nodiscard]]).
     */
    [[nodiscard]] uint8_t getPuschPackTbD2hToFapi(void) const;
    uint8_t             getPuschCfo(void) const;
    uint8_t             getPuschEqCoeffAlgo(void) const;
    uint8_t             getPuschChEstAlgo(void) const;
    uint8_t             getPuschEnablePerPrgChEst(void) const;
    uint8_t             getPuschTo(void) const;
    uint8_t             getPuschRssi(void) const;
    uint8_t             getPuschSinr(void) const;
    uint8_t             getPuschDftSOfdm(void) const;
    uint8_t             getPuschTbSizeCheck(void) const;
    [[nodiscard]] uint32_t getPuschTbD2hPaceChunkBytes() const { return pusch_tb_d2h_pace_chunk_bytes; }
    [[nodiscard]] uint32_t getPuschTbD2hPaceGapNs() const { return pusch_tb_d2h_pace_gap_ns; }
    uint8_t             getPuschEarlyHarqEn(void) const;
    uint8_t             getPuschDeviceGraphLaunchEn(void) const;
    void                setPuschEarlyHarqEn(bool is_early_harq_detection_enabled);
    uint16_t            getPuschWaitTimeOutPreEarlyHarqUs(void) const;
    uint16_t            getPuschWaitTimeOutPostEarlyHarqUs(void) const;
    uint8_t             getPuxchPolarDcdrListSz(void) const;
    [[nodiscard]]
    const slot_command_api::pucch_capacity& getPucchCapacity() const noexcept { return m_pucch_cap; }
    [[nodiscard]]
    const std::string&  getPuschrxChestFactorySettingsFilename() const noexcept;
    /**
     * Store the immutable ML-BFW configuration resolved during driver startup.
     *
     * @param[in] config Configuration snapshot transferred into this context.
     */
    void                setMlBfwConfig(nv::MlBfwConfig config);
    /**
     * Return the ML-BFW configuration owned by this driver context.
     *
     * @return Context-owned configuration valid for the context lifetime.
     */
    [[nodiscard]]
    const nv::MlBfwConfig& getMlBfwConfig() const noexcept;
    uint8_t             getNotifyUlHarqBufferRelease(void) const;

    bool                gpuCommDlEnabled(void) const;
    bool                gpuCommEnabledViaCpu(void) const;
    bool                cpuCommEnabled(void) const;

    bool                fixBetaDl(void) const;

    bool                enableL1ParamSanityCheck(void) const;
    uint8_t             enableCPUTaskTracing(void) const;
    bool                enablePrepareTracing(void) const;
    bool                cuptiTracingEnabled(void) const;
    uint64_t            cuptiBufferSize(void) const;
    uint16_t            cuptiNumBuffers(void) const;
    bool                disableEmpw(void) const;
    bool                enableDlCqeTracing(void) const;
    uint64_t            get_cqe_trace_cell_mask(void) const;
    uint32_t            get_cqe_trace_slot_mask(void) const;
    bool                enableOKTb(void) const;
    uint32_t            get_num_ok_tb_slot(void) const;    
    uint8_t             getUlRxPktTracingLevel(void) const;
    uint8_t             getUlRxPktTracingLevelSrs(void) const;
    uint32_t            getUlWarmupFrameCount(void) const;
    uint8_t             getPMUMetrics(void) const;

    bool                debug_worker_enabled() const { return debug_worker != -1; };
    bool                datalake_enabled() const { return data_core != -1; };
    bool                splitUlCudaStreamsEnabled(void) const { return !(!(split_ul_cuda_streams)); };
    bool                serializePucchPusch(void) const { return !(!(serialize_pucch_pusch)); };
    uint16_t            getForcedNumCsi2Bits(void) const;
    uint32_t            getPuschMaxNumLdpcHetConfigs(void) const;
    uint8_t             getPuschMaxNumTbPerNode(void) const;
    uint8_t             getPuschAggrPerCtx(void) const;
    uint8_t             getPrachAggrPerCtx(void) const;
    uint8_t             getPucchAggrPerCtx(void) const;
    uint8_t             getSrsAggrPerCtx(void) const;
    uint8_t             getUlbfwAggrPerCtx(void) const;
    uint16_t            getMaxHarqPools() const;
    uint16_t            getMaxHarqTxCountBundled() const;
    uint16_t            getMaxHarqTxCountNonBundled() const;
    uint8_t             getUlInputBufferPerCell(void) const;
    uint8_t             getUlInputBufferPerCellSrs(void) const;

    /////////////////////////////////////////////////////////////////////
    //// FhProxy
    /////////////////////////////////////////////////////////////////////
    int                 startFhProxy(void);
    FhProxy *           getFhProxy();
    int                 registerBufferToFh(void* buffer_ptr, size_t buffer_size);

    /////////////////////////////////////////////////////////////////////
    //// Logger
    /////////////////////////////////////////////////////////////////////
    log_handler_fn_t get_error_logger() const;
    log_handler_fn_t get_info_logger() const;
    log_handler_fn_t get_debug_logger() const;
    bool             error_log_enabled() const;
    bool             info_log_enabled() const;
    bool             debug_log_enabled() const;
    void             set_error_logger(log_handler_fn_t fn);
    void             set_info_logger(log_handler_fn_t fn);
    void             set_debug_logger(log_handler_fn_t fn);
    void             set_level_logger(l1_log_level _log_lvl);

    cudaEvent_t         getGpuCommsPrepareDoneEvt(void) const { return gpu_comm_prepare_done; };
    MpsCtx *            getPdschMpsCtx(void)const{return pdschMpsCtx;};

    /// Always returns a valid manager — production and minimal/test ctors both
    /// allocate one (the minimal ctor uses the null-object form).
    [[nodiscard]] PdschH2DCopyManager* getH2DCopyManager() { return m_h2dCopyMgr.get(); }

    // Forwarding accessors — delegate to PdschH2DCopyManager.
    // @c m_h2dCopyMgr is guaranteed non-null on both ctor paths (the minimal
    // ctor allocates a null-object instance whose methods are safe no-ops),
    // so no null check is required here.
    [[nodiscard]] cudaStream_t getH2DCpyStream() const
    {
        return m_h2dCopyMgr->getStream();
    }
    [[nodiscard]] cudaEvent_t get_event_pdsch_tb_cpy_complete(uint8_t slot_idx)
    {
        return m_h2dCopyMgr->getCompleteEvent(slot_idx);
    }
    [[nodiscard]] cudaEvent_t get_event_pdsch_tb_cpy_start(uint8_t slot_idx)
    {
        return m_h2dCopyMgr->getStartEvent(slot_idx);
    }
    [[nodiscard]] h2d_copy_prepone_info_t* get_h2d_copy_prepone_info(uint16_t idx)
    {
        return m_h2dCopyMgr->getPreponeInfo(idx);
    }
    void reset_h2d_copy_prepone_info()
    {
        m_h2dCopyMgr->resetPreponeInfo();
    }

    uint32_t             getAggr_obj_non_avail_th(void) const;
    
    uint8_t                 getmMIMO_enable() const;
    uint16_t                getNicMtu(uint32_t nic_index) const;
    /**
     * Resolve a NIC PCIe bus address to its index in nic_configs_.
     *
     * @param[in] nic_bus_addr NIC PCIe address (e.g. "0000:51:00.0").
     * @return Index on success; std::nullopt when the NIC is not registered.
     */
    [[nodiscard]] std::optional<uint32_t> findNicIndexByName(const std::string& nic_bus_addr) const;
    uint8_t                 get_enable_srs() const;
    uint8_t                 get_enable_dl_core_affinity() const;
    uint8_t                 get_dlc_core_packing_scheme() const;
    uint8_t                 getCellGroupNum() const;
    uint8_t                 get_ch_segment_proc_enable() const;
    [[nodiscard]] uint32_t geth2d_copy_wait_th() const
    {
        return m_h2dCopyMgr->getCopyWaitThNs();
    }
    uint32_t                getcuphy_dl_channel_wait_th(void) const;
    uint32_t                getSendCPlane_timing_error_th_ns(void) const;
    uint32_t                getSendCPlane_ulbfw_backoff_th_ns(void) const;
    uint32_t                getSendCPlane_dlbfw_backoff_th_ns(void) const;
    uint64_t                get_gps_alpha() {return gps_alpha_;};
    int64_t                 get_gps_beta() {return gps_beta_;};
    void                    set_gps_alpha(uint64_t val){gps_alpha_=val;};
    void                    set_gps_beta(int64_t val){gps_beta_=val;};
    aggr_obj_error_info_t*  getAggrObjErrInfo(bool isDl);
    void                    set_slot_advance(uint8_t val){slot_advance=val;};
    uint8_t                 get_slot_advance(){return slot_advance;};
    bool                    get_exit_dl_validation(){return exit_dl_validation.load();};
    Packet_Statistics*   getULPacketStatistics() {return &ul_stats;};
    Packet_Statistics*   getSRSPacketStatistics() {return &srs_stats;};
    [[nodiscard]] Packet_Statistics*   getULPIAPacketStatistics() {return &ulpia_stats;};
    Packet_Statistics*   getDLPacketStatistics(int type) {return &dl_stats[type];};
    bool                    ru_health_check_enabled(void) const;
    uint32_t                get_max_ru_unhealthy_slots(void) const;
    cuphySrsChEstAlgoType_t get_srs_chest_algo_type() const;
    uint8_t                 get_srs_chest_tol2_normalization_algo_type() const;
    float                   get_srs_chest_tol2_constant_scaler() const;
    uint8_t                 get_bfw_power_normalization_alg_selector() const;
    float                   get_bfw_beta_prescaler() const;
    uint32_t                get_total_num_srs_chest_buffers() const;
    uint8_t                 get_send_static_bfw_wt_all_cplane() const;
    ru_type                 get_ru_type_for_srs_proc() const;
    void                    set_ru_type_for_srs_proc(ru_type ru_type);

    Mutex h2d_copy_prepone_mutex;
    Mutex dl_aggr_compression_task;
    Mutex dl_cpu_db_task;
    ///////////////////////////////////////////////////////////////
    //// Memory footprint
    //////////////////////////////////////////////////////////////
    size_t ctx_tot_cpu_regular_memory;
    size_t ctx_tot_cpu_pinned_memory;
    size_t ctx_tot_gpu_pinned_memory;
    size_t ctx_tot_gpu_regular_memory;
    MemFoot mf;
    MemFoot cuphyChannelsAccumMf; // cumulative GPU footprint for cuPHY channel objects
    MemFoot wip_accum_mf;  //FIXME TBD if GPU or general
    // H2D copy state lives in PdschH2DCopyManager (m_h2dCopyMgr).
    std::array<bfw_buffer_info*, MAX_CELLS_PER_SLOT> bfw_coeff_buffer;
    bfw_buffer_info* getBfwCoeffBuffer(uint8_t cell_idx) const;
    void setBfwCoeffBuffer(uint8_t cell_idx, bfw_buffer_info* buffer_info) noexcept;
    MpsCtx* getSrsMpsCtx(void)const{return srsMpsCtx;};
    std::vector<MpsCtx*> mpsCtxList;
    //MIB cycle is defined as the time during which MIB contents do not change - which is 16SFNs. For u=1 each SFN has 20 slots.
    const uint32_t default_mib_cycle = 16*SLOTS_PER_FRAME;

    // Batched memcpy wrappers — m_h2dCopyMgr is non-null on every ctor path
    // (the minimal ctor allocates a null-object instance). Helper index is
    // slot % PDSCH_MAX_GPU_BUFFS (TB ring), matching FAPI slot_index.
    void updateBatchedMemcpyInfo(uint8_t slot, void* dst_addr, const void* src_addr, std::size_t count)
    {
        m_h2dCopyMgr->updateBatchedMemcpyInfo(slot, dst_addr, src_addr, count);
    }
    [[nodiscard]] cuphyStatus_t performBatchedMemcpy(uint8_t slot)
    {
        return m_h2dCopyMgr->performBatchedMemcpy(slot);
    }
    void resetBatchedMemcpyBatches(uint8_t slot)
    {
        m_h2dCopyMgr->resetBatchedMemcpyBatches(slot);
    }
    void resetBatchedMemcpyBatches()
    {
        m_h2dCopyMgr->resetBatchedMemcpyBatches();
    }
    [[nodiscard]] bool getEnableTxNotification() const;

    DataLake* getDataLake(void);
    bool getAggrObjFreeStatus();
    bool incrL1RecoverySlots();
    bool incrAllObjFreeSlots();
    void resetAllObjFreeSlots();
    void resetL1RecoverySlots();
    uint8_t* getFhBufOkTb(uint8_t cell_idx) const;
    uint8_t* getFhBufOkTbSrs(uint8_t cell_idx) const;
    [[nodiscard]] uint8_t* getFhBufOkTbUlpia(uint8_t cell_idx) const;
    ok_tb_config_info_t* getOkTbConfig(uint8_t cell_idx) const;
    ok_tb_config_srs_info_t*   getOkTbConfigSrs(uint8_t cell_idx) const;
    [[nodiscard]] ok_tb_config_ulpia_info_t* getOkTbConfigUlpia(uint8_t cell_idx) const;
    uint32_t getConfigOkTbNumSlots() const;
    void setConfigOkTbNumSlots(uint32_t num_slots);
    uint32_t getConfigOkTbSrsNumSlots() const;
    void setConfigOkTbSrsNumSlots(uint32_t num_slots);
    uint32_t getConfigOkTbMaxPacketSize() const;
    void setConfigOkTbMaxPacketSize(uint32_t max_packet_size);
    uint8_t getEnableWeightedAverageCfo(void) const;
    /////////////////////////////////////////////////////////////////////
    //// UL PCAP capture
    /////////////////////////////////////////////////////////////////////
    std::thread ul_pcap_capture_thread;
    ul_pcap_capture_context_info_t ul_pcap_capture_context_info;
    uint8_t                 get_ul_pcap_capture_enable() const;
    uint16_t                 get_ul_pcap_capture_mtu() const;
    int launch_ul_capture_thread();
    std::atomic<bool> stop_ul_pcap_thread{false};
    uint8_t                 getPuschAggrFactor() const;
    void                    setPuschAggrFactor(uint8_t pusch_aggr_factor_);
    
    perf_metrics::PercentileTracker order_kernel_timing_tracker{0, 3000000, 1000, 80};  ///< Track Order Kernel completion times per slot (0-3ms range, 1μs buckets, 80 slots)

private:
    void init_gpu_resources(const context_config& ctx_cfg);

    /**
     * Shared body of waitDl/UlBFWCompletion.
     *
     * @p mps_ctx is made current only when a query will actually follow, so the
     * reject paths cost no CUDA call.
     *
     * @param[in] recorded_sfn Per-slot SFN stamps for this direction.
     * @param[in] events       Per-slot completion events for this direction.
     * @param[in] mps_ctx      Context the events were created in.
     * @param[in] sfn          SFN the recording must belong to.
     * @param[in] slot         3GPP slot in [0, SLOTS_PER_FRAME). µ=1 only.
     * @param[in] deadline     Absolute give-up time on the Time::nowNs clock.
     * @return Ready when the weights are readable, otherwise SlotOutOfRange,
     *         NotRecorded, QueryFailed or TimedOut.
     */
    nv::BfwGateVerdict waitBFWCompletion(std::array<std::atomic<uint16_t>,SLOTS_PER_FRAME> const& recorded_sfn,
                                         std::array<cudaEvent_t,SLOTS_PER_FRAME> const&           events,
                                         MpsCtx*                                                  mps_ctx,
                                         uint16_t sfn, int slot, t_ns deadline);

    std::unique_ptr<PdschH2DCopyManager> m_h2dCopyMgr;

    /// Per-3GPP-slot completion events. Sized for µ=1 (SLOTS_PER_FRAME = 20); other numerologies are not supported.
    std::array<cudaEvent_t,SLOTS_PER_FRAME> dlbfw_run_completion_event;
    std::array<cudaEvent_t,SLOTS_PER_FRAME> ulbfw_run_completion_event;
    /// SFN of the last recording on the event at the same index; BFW_SFN_NONE = never recorded.
    /// Published after cuEventRecord so a visible sfn implies the record was issued.
    std::array<std::atomic<uint16_t>,SLOTS_PER_FRAME> dlbfw_recorded_sfn;
    std::array<std::atomic<uint16_t>,SLOTS_PER_FRAME> ulbfw_recorded_sfn;
    //List of pre-allocated SlotMaps
    std::array<SlotMapUl*, SLOT_MAP_NUM> slot_map_ul_array;
    std::array<SlotMapDl*, SLOT_MAP_NUM> slot_map_dl_array;
    //List of pre-allocated Tasks
    std::array<Task*, TASK_ITEM_NUM> task_item_array;

    //List of tasks list (flexible desing: possibility to have differet task lists)
    std::unique_ptr<TaskList> task_list_ul;
    std::unique_ptr<TaskList> task_list_dl;
    std::unique_ptr<TaskList> task_list_dl_validation;
    std::unique_ptr<TaskList> task_list_debug;
    //List of cells registered in the context
    std::unordered_map<cell_id_t, std::unique_ptr<Cell>> cell_map;
    //List of cells id <> cell Phy Id
    std::unordered_map<uint16_t, cell_id_t> cell_index_map;
    // Cells whose creation reached CUDA/channel resource construction and then
    // failed. They remain registered so CONFIG.request retries cannot recreate
    // live resources before the whole context is torn down.
    std::unordered_set<uint16_t> failed_cell_creation_ids;
    //List of associated workers
    std::unordered_map<worker_id, std::unique_ptr<Worker>> worker_ul_map;
    std::vector<worker_id> worker_ul_ordering;
    std::unordered_map<worker_id, std::unique_ptr<Worker>> worker_dl_map;
    std::vector<worker_id> worker_dl_ordering;
    std::unordered_map<worker_id, std::unique_ptr<Worker>> worker_dl_validation_map;
    std::unordered_map<worker_id, std::unique_ptr<Worker>> worker_generic_map;
    //List of associated GPUs
    std::unordered_map<int, std::unique_ptr<GpuDevice>> gpu_map;

    uint8_t  use_batched_memcpy; // configuration requested via yaml file or default fall back. Batched async copy use relies on other factors too.

    // Callbacks
    slot_command_api::ul_slot_callbacks ul_cb;
    slot_command_api::dl_slot_callbacks dl_cb;

    //Logger
    l1_log_level     log_lvl;
    log_handler_fn_t log_err_fn_;
    log_handler_fn_t log_inf_fn_;
    log_handler_fn_t log_dbg_fn_;

    //FhProxy
    std::unique_ptr<FhProxy> fh_proxy; //FIXME: with multiple NICs, one proxy per NIC
    std::vector<struct fh_memreg_buf> fh_memregs_list;

    //Status
    bool active;

    //LockItems
    Mutex mlock_slot_map_ul;
    Mutex mlock_slot_map_dl;
    int   slot_map_ul_index;
    int   slot_map_dl_index;
    Mutex mlock_task;
    std::atomic<uint32_t> task_item_index;

    std::array<OrderEntity*, ORDER_ENTITY_NUM> order_entity_list;
    // std::vector<std::unique_ptr<OrderEntity>> order_entity_list;
    Mutex mlock_oentity;
    int   oentity_index;

    //Others
    bool cplane_disable;
    bool fapi_to_cplane_direct{};
    std::size_t cplane_max_concurrent_transactions{1};
    SlotMapDl* early_slot_map_dl_{nullptr};
    SlotMapUl* early_slot_map_ul_{nullptr};
    bool standalone;
    bool validation;

    //MPS
    MpsCtx *ulMpsCtx;
    MpsCtx *dlMpsCtx;
    MpsCtx *gpuCommsMpsCtx;
    MpsCtx *puschMpsCtx;
    MpsCtx *pucchMpsCtx;
    MpsCtx *prachMpsCtx;
    MpsCtx *srsMpsCtx;
    MpsCtx *pdschMpsCtx; // + CSI_RS
    MpsCtx *pdcchMpsCtx;
    MpsCtx *pbchMpsCtx;
    MpsCtx *csiRsMpsCtx;
    MpsCtx *dlCtrlMpsCtx;
    MpsCtx *dlBfwMpsCtx;
    MpsCtx *ulBfwMpsCtx;

    uint8_t  use_green_contexts;
    uint8_t  use_gc_workqueues;
    std::array<cuphy::cudaGreenContext, CURRENT_MAX_GREEN_CTXS> tmpGreenContextsForResplit;
#if CUDA_VERSION >= 12040
    CUdevResource initial_device_GPU_resources;
    CUdevResourceType default_resource_type = CU_DEV_RESOURCE_TYPE_SM;
    // All 3 vectors below will be resized to 2*CURRENT_MAX_GREEN_CTXS.
    std::vector<CUdevResource> devResources;
    std::vector<unsigned int> actual_split_groups;
    std::vector<unsigned int> min_sm_counts;
#endif

    //Worker per DL slot
    std::vector<uint8_t> workers_ul_cores;
    std::vector<uint8_t> workers_dl_cores;
    
    std::vector<DLValidationParams> workers_dl_validation_params;
    std::atomic<bool> exit_dl_validation;
    std::vector<uint8_t> workers_dl_validation_cores;
    int16_t debug_worker;

    ////////////////////////////////////////////
    //// Data Collection
    ////////////////////////////////////////////

    std::shared_ptr<DataLake> dataLake;
    int16_t data_core;
    std::thread datalake_pusch_thread;
    std::thread datalake_srs_thread;

    // Section Id per UL channel. ORAN SectionId 12bits
    uint16_t start_section_id_srs;
    uint16_t start_section_id_prach;

    // Order kernel timeout for CPU and GPU
    uint32_t ul_order_timeout_gpu_ns;
    uint32_t ul_order_timeout_gpu_srs_ns;
    uint32_t ul_order_timeout_gpu_ulpia_ns;
    uint32_t ul_srs_aggr3_task_launch_offset_ns;
    uint32_t ul_srs_task1_order_launch_offset_ns{};
    uint32_t ul_order_timeout_first_pkt_gpu_ns;
    uint32_t ul_order_timeout_first_pkt_gpu_srs_ns;
    uint32_t ul_order_timeout_first_pkt_gpu_ulpia_ns;
    uint32_t ul_order_timeout_log_interval_ns;
    uint32_t ul_order_timeout_cpu_ns;
    uint8_t ul_order_timeout_gpu_log_enable;
    uint8_t ul_order_kernel_mode;
    uint32_t ul_order_max_rx_pkts;
    uint32_t ul_order_rx_pkts_timeout_ns;

    OrderKernelFunctions order_kerns_;
    GenericCudaKernelFunctions generic_kerns_;
    CUfunction memset_kernel_dl_ = nullptr;
    CUfunction kernel_wait_eq_dl_ = nullptr;

    // DL_HELPER_MEMSET_BUFFERS_PER_CTX graphs for launch_memset_kernel_or_graph
    // d_buffers_addr is part of graph at build time; grid dims updated each slot via cuGraphExecNodeSetParams.
    std::array<CUgraph,     DL_HELPER_MEMSET_BUFFERS_PER_CTX> memset_kernel_graphs_{};
    std::array<CUgraphExec, DL_HELPER_MEMSET_BUFFERS_PER_CTX> memset_kernel_graph_execs_{};
    std::array<CUgraphNode, DL_HELPER_MEMSET_BUFFERS_PER_CTX> memset_kernel_graph_nodes_{};
    /** Build DL_HELPER_MEMSET_BUFFERS_PER_CTX CUDA graph execs for the memset kernel (called once at init). */
    void build_memset_kernel_graphs();

    // DL_COMPRESSION_GRAPHS_PER_CTX graphs for the DL compression kernels (only built if USE_COMPRESSION_KERNEL_GRAPH).
    // Kernels, event record nodes are updated each slot, as needed.
    std::array<CompressionKernelGraphHelper, DL_COMPRESSION_GRAPHS_PER_CTX> compression_graph_helpers_{};
    CUevent compression_graph_placeholder_evt_{}; ///< Event the compression graph event record nodes are built with; updated per slot
    /** Build DL_COMPRESSION_GRAPHS_PER_CTX CUDA graph execs for the DL compression kernels (called once at init, DL context current). */
    void build_compression_kernel_graphs();

    //Gather metrics
    int prometheus_cpu_core;
    std::unique_ptr<Metrics> metrics;
    uint8_t enable_ul_cuphy_graphs;
    uint8_t enable_dl_cuphy_graphs;

    //HARQ manager
    std::unique_ptr<HarqPoolManager> hq_manager;

    //Weighted Average CFO Pool Manager
    std::unique_ptr<WAvgCfoPoolManager> wavgcfo_manager;

    //CV Srs Channel estimates Memory Bank
    std::unique_ptr<CvSrsChestMemoryBank> cv_srs_chest_memory_bank;

    uint32_t mps_sm_pusch;
    uint32_t mps_sm_pucch;
    uint32_t mps_sm_prach;
    uint32_t mps_sm_ul_order;
    uint32_t mps_sm_srs;
    uint32_t mps_sm_pdsch;
    uint32_t mps_sm_pdcch;
    uint32_t mps_sm_pbch;
    uint32_t mps_sm_csirs;
    uint32_t mps_sm_dl_ctrl;
    uint32_t mps_sm_gpu_comms;

    uint8_t pdsch_fallback;
    PdschTbSource pdsch_tb_source{PdschTbSource::DriverH2D};

    cudaEvent_t                            gpu_comm_prepare_done;

    //////////////////////////////////////////////////////////////////////////////////
    //// cuPHY aggregate
    //////////////////////////////////////////////////////////////////////////////////
    uint8_t                                cell_group;
    uint8_t                                cell_group_num;

    struct slot_params_aggr*               sc_aggr_array;
    Mutex                                  sc_aggr_lock;
    int                                    sc_aggr_index;

    cudaStream_t                           stream_order_pd;
    cudaStream_t                           aggr_stream_ulbfw;
    cudaStream_t                           stream_order_srs_pd;
    cudaStream_t                           stream_order_ulpia_pd[ULPIA_ORDER_STREAM_NUM];
    cudaStream_t                           aggr_stream_pusch[4];
    cudaStream_t                           aggr_stream_pucch[2];
    cudaStream_t                           aggr_stream_prach[2];
    cudaStream_t                           aggr_stream_srs;

    Mutex                                  aggr_lock_cell_phy_ulbfw;
    Mutex                                  aggr_lock_cell_phy_pusch;
    Mutex                                  aggr_lock_cell_phy_pucch;
    Mutex                                  aggr_lock_cell_phy_prach;
    Mutex                                  aggr_lock_cell_phy_srs;
    std::vector<std::unique_ptr<PhyUlBfwAggr>> aggr_ulbfw_items;
    std::vector<std::unique_ptr<PhyPuschAggr>> aggr_pusch_items;
    std::vector<std::unique_ptr<PhyPucchAggr>> aggr_pucch_items;
    std::vector<std::unique_ptr<PhyPrachAggr>> aggr_prach_items;
    std::vector<std::unique_ptr<PhySrsAggr>> aggr_srs_items;
    int                                    aggr_last_ulbfw;
    int                                    aggr_last_pusch;
    int                                    aggr_last_pucch;
    int                                    aggr_last_prach;
    int                                    aggr_last_srs;

    cudaStream_t                           aggr_stream_dlbfw;
    cudaStream_t                           aggr_stream_pdsch;
    cudaStream_t                           aggr_stream_pdcch;
    cudaStream_t                           aggr_stream_pbch;
    cudaStream_t                           aggr_stream_csirs;

    Mutex                                  aggr_lock_cell_phy_dlbfw;
    Mutex                                  aggr_lock_cell_phy_pdsch;
    Mutex                                  aggr_lock_cell_phy_pdcch_dl;
    Mutex                                  aggr_lock_cell_phy_pbch;
    Mutex                                  aggr_lock_cell_phy_csirs;
    std::vector<std::unique_ptr<PhyDlBfwAggr>> aggr_dlbfw_items;
    std::vector<std::unique_ptr<PhyPdschAggr>> aggr_pdsch_items;
    std::vector<std::unique_ptr<PhyPdcchAggr>> aggr_pdcch_dl_items;
    std::vector<std::unique_ptr<PhyPbchAggr>> aggr_pbch_items;
    std::vector<std::unique_ptr<PhyCsiRsAggr>> aggr_csirs_items;

    int                                    aggr_last_dlbfw;
    int                                    aggr_last_pdsch;
    int                                    aggr_last_pdcch_dl;
    int                                    aggr_last_pbch;
    int                                    aggr_last_csirs;

    // Helper buffers used only in DL context to memset cells' DL output buffers
    cuphy::unique_pinned_ptr<CleanupDlBufInfo> h_dl_buffers_addr;
    cuphy::unique_device_ptr<CleanupDlBufInfo> d_dl_buffers_addr;

    uint32_t                               num_new_prach_handles;

#ifdef ENABLE_FAPI_STORE_REPLAY
    /// Offload active-cell PRACH reconfiguration driver. Declared after
    /// aggr_prach_items / aggr_lock_cell_phy_prach: it binds references to them.
    PrachOffloadReconfig                   prach_offload_{aggr_prach_items, aggr_lock_cell_phy_prach};
#endif

    uint8_t                                pusch_workCancelMode;
    uint8_t                                enable_pusch_tdi;
    uint8_t                                enable_pusch_pack_tb_d2h_to_fapi{};
    uint8_t                                enable_pusch_cfo;
    uint8_t                                select_pusch_eqcoeffalgo;
    uint8_t                                select_pusch_chestalgo;
    uint8_t                                enable_pusch_perprgchest;
    uint8_t                                enable_pusch_to;
    uint8_t                                enable_pusch_rssi;
    uint8_t                                enable_pusch_sinr;
    uint8_t                                enable_weighted_average_cfo;
    uint8_t                                enable_pusch_dftsofdm;
    uint8_t                                enable_pusch_tbsizecheck;
    uint32_t                               pusch_tb_d2h_pace_chunk_bytes{0};
    uint32_t                               pusch_tb_d2h_pace_gap_ns{0};
    uint8_t                                pusch_earlyHarqEn;
    uint8_t                                pusch_deviceGraphLaunchEn;
    uint16_t                               pusch_waitTimeOutPreEarlyHarqUs;
    uint16_t                               pusch_waitTimeOutPostEarlyHarqUs;
    uint8_t                                mPuxchPolarDcdrListSz;
    // Aggregate per-slot PUCCH UCI capacities (shared pool across all cells
    // of the group); 0 disables that format. NOT derived from cell count.
    slot_command_api::pucch_capacity                m_pucch_cap{};
    std::string                            mPuschrxChestFactorySettingsFilename;
    std::unique_ptr<const nv::MlBfwConfig> ml_bfw_config_{};
    uint8_t                                notify_ul_harq_buffer_release;
    uint8_t                                enable_gpu_comm_dl;
    uint8_t                                enable_gpu_comm_via_cpu;
    uint8_t                                enable_cpu_init_comms;
    uint8_t                                fix_beta_dl;
    uint8_t                                disable_empw; 
    uint8_t                                enable_cpu_task_tracing;
    uint8_t                                enable_l1_param_sanity_check;
    uint8_t                                enable_prepare_tracing;
    uint8_t                                cupti_enable_tracing;
    uint64_t                               cupti_buffer_size;
    uint16_t                               cupti_num_buffers;
    uint8_t                                enable_dl_cqe_tracing;
    uint64_t                               cqe_trace_cell_mask;
    uint32_t                               cqe_trace_slot_mask;
    uint8_t                                enable_ok_tb;
    uint32_t                               num_ok_tb_slot;        
    uint8_t                                ul_rx_pkt_tracing_level;
    uint8_t                                ul_rx_pkt_tracing_level_srs;
    uint32_t                               ul_warmup_frame_count;
    uint8_t                                pmu_metrics;
    uint8_t                                mMIMO_enable;
    std::vector<nic_cfg>                   nic_configs_;
    std::unique_ptr<FrameworkCPlaneService> fw_cplane_svc_;
    uint8_t                                enable_srs;
    uint8_t                                enable_dl_core_affinity;
    uint8_t                                dlc_core_packing_scheme;
    uint8_t                                ue_mode;
    uint8_t                                mCh_segment_proc_enable;
    uint32_t                               aggr_obj_non_avail_th;
    uint8_t                                split_ul_cuda_streams;
    int                                    pusch_stream1_priority{PUSCH_STREAM1_PRIORITY_DEFAULT};
    uint8_t                                serialize_pucch_pusch;
    uint32_t                               sendCPlane_timing_error_th_ns;
    uint32_t                               sendCPlane_ulbfw_backoff_th_ns;
    uint32_t                               sendCPlane_dlbfw_backoff_th_ns;
    uint64_t                               gps_alpha_ = 0;
    int64_t                                gps_beta_ = 0;
    uint8_t                                pusch_aggr_per_ctx;
    uint8_t                                pucch_aggr_per_ctx;
    uint8_t                                srs_aggr_per_ctx;
    uint8_t                                ulbfw_aggr_per_ctx;
    uint16_t                               max_harq_pools;
    uint16_t                               max_harq_tx_count_bundled;
    uint16_t                               max_harq_tx_count_non_bundled;
    uint8_t                                prach_aggr_per_ctx;
    uint8_t                                ul_input_buffer_per_cell;
    uint8_t                                ul_input_buffer_per_cell_srs;
    uint8_t                                send_static_bfw_wt_all_cplane;
    uint32_t                               max_ru_unhealthy_ul_slots;
    uint8_t                                ul_pcap_capture_enable;
    uint16_t                               ul_pcap_capture_mtu;
    uint8_t                                ul_pcap_capture_thread_cpu_affinity;
    uint8_t                                ul_pcap_capture_thread_sched_priority;
    uint8_t                                pcap_logger_ul_cplane_enable;
    uint8_t                                pcap_logger_dl_cplane_enable;  
    uint8_t                                pcap_logger_thread_cpu_affinity;
    uint8_t                                pcap_logger_thread_sched_prio;   
    std::string                            pcap_logger_file_save_dir;
    cuphySrsChEstAlgoType_t                srs_chest_algo_type;
    uint8_t                                srs_chest_tol2_normalization_algo_type;
    float                                  srs_chest_tol2_constant_scaler;
    uint8_t                                bfw_power_normalization_alg_selector;
    float                                  bfw_beta_prescaler;
    uint32_t                               total_num_srs_chest_buffers;
    uint16_t                               max_srs_antenna_ports{0};
    uint16_t                               max_dl_antenna_ports{0};   ///< Max DL eAxC count from YAML; sizes DL buffers, BFW, FH structs.
    uint16_t                               max_ul_antenna_ports{0};   ///< Max UL eAxC count from YAML; sizes UL buffers, eAxC maps.
    /*UL/DL Aggregated Objects error handling specific*/
    aggr_obj_error_info_t                  aggr_error_info_dl;
    aggr_obj_error_info_t                  aggr_error_info_ul;  
    //DL wait thresholds(ns)
    uint32_t                               cuphy_dl_channel_wait_th;
    uint16_t                               forcedNumCsi2Bits;
    uint32_t                               pusch_nMaxLdpcHetConfigs;
    uint8_t                                pusch_nMaxTbPerNode;
    cudaStream_t                           stream_timing_dl;
    cudaStream_t                           stream_timing_ul;
    uint8_t                                slot_advance;
    Packet_Statistics ul_stats;
    Packet_Statistics srs_stats;
    Packet_Statistics ulpia_stats;   ///< ULPI-A equalized-IQ arrivals; separate from ul_stats because
                                     ///< the ULPI-A order kernel scores against its own Ta4 window
    Packet_Statistics dl_stats[Packet_Statistics::MAX_DL_PACKET_TYPES];
    std::array<uint8_t*,UL_MAX_CELLS_PER_SLOT> fh_buf_ok_tb;
    std::array<uint8_t*,UL_MAX_CELLS_PER_SLOT> fh_buf_ok_tb_srs;
    std::array<uint8_t*,UL_MAX_CELLS_PER_SLOT> fh_buf_ok_tb_ulpia;
    std::array<ok_tb_config_info_t*,UL_MAX_CELLS_PER_SLOT> config_ok_tb;
    std::array<ok_tb_config_srs_info_t*,UL_MAX_CELLS_PER_SLOT>   config_ok_tb_srs;
    std::array<ok_tb_config_ulpia_info_t*,UL_MAX_CELLS_PER_SLOT> config_ok_tb_ulpia;
    uint32_t                               config_ok_tb_num_slots;
    uint32_t                               config_ok_tb_srs_num_slots;
    uint32_t                               config_ok_tb_max_packet_size;
    std::array<std::array<fapi_srs_stats_info_t,MAX_LAUNCH_PATTERN_SLOTS>, MAX_CELLS_PER_SLOT> srs_fapi_stats_info;
    std::array<std::array<std::array<std::atomic<uint64_t>, MAX_TIMING_TYPES>, MAX_LAUNCH_PATTERN_SLOTS>, MAX_CELLS_PER_SLOT> srs_fapi_stats;
    std::array<bool, MAX_LAUNCH_PATTERN_SLOTS> srs_fapi_active_slots;
    ru_type ru_type_for_srs_proc;
    uint8_t pusch_aggr_factor;
    bool minimal_phydriver = false; // Default is false, minimal constructor sets it to true
    uint8_t enable_tx_notification{};  ///< Enable TX notification flag
};

struct phydriverwh
{
    Worker*       w;
    PhyDriverCtx* pdctx;
};

#endif
