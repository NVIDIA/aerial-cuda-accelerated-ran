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

#ifndef CUPHY_MLBASED_CHEST_ADAPTER_HPP
#define CUPHY_MLBASED_CHEST_ADAPTER_HPP

#include <array>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <cuda.h>
#include <gsl-lite/gsl-lite.hpp>

#include "driver_types.h"

#include "ml_chest_batch_assembler.hpp"
#include "cuphy.h"
#include "ml_chest/ml_chest_runtime.h"
#include "ml_chest_wrapper.hpp"
#include "trt_engine/trt_engine_params.hpp"

namespace ch_est {

/// Chain batch sizes of the single-plan stream-mode slot executables; a slot whose only plan has more
/// samples runs the full-capacity executable of its plan mask. Only the smallest batches gain from a
/// smaller launch geometry; every bucket adds two executables per plan.
inline constexpr std::array<uint32_t, 2> kMlBasedBatchBuckets{1, 2};

/**
 * Adapt the ML-based ChEst model runtimes to Aerial channel estimation.
 *
 * The adapter opens one YAML-listed shared library, applies the static model
 * configuration, validates its four-plan runtime contract,
 * wires the integration-owned wrapper (ml_chest_wrapper.*) to the model's
 * window buffers, invokes the model's C ABI (ml_chest_runtime.h), and coordinates
 * CUDA graph capture. The model computes only on its native FP16 window;
 * all cuPHY-tensor adaptation and datatype
 * conversion happens in the
 * wrapper kernels, which occupy the channel-estimation graph's pre/post node
 * slots.
 * @note Single owning host thread. Slot setup requires the previous invocation
 * to be complete; stream phases may be queued in order on the same caller
 * stream. The caller owns the lifetime of parent graphs embedding the plan graphs.
 * The slot path calls only CUDA APIs allowed in the determinism-policy critical
 * phase: cuGraphLaunch and cuEventQuery here, cuGraphNodeSetEnabled in the
 * graph-mode node manager.
 */
class MlBasedChestAdapter final {
public:
    /** Construct an uninitialized channel-estimation adapter. */
    MlBasedChestAdapter() = default;

    /** Destroy runtime handles and release Aerial-owned resources. */
    ~MlBasedChestAdapter();

    MlBasedChestAdapter(const MlBasedChestAdapter&) = delete;
    MlBasedChestAdapter& operator=(const MlBasedChestAdapter&) = delete;

    /**
     * Load, configure, and validate the configured ML-based ChEst runtime,
     * then wire the wrapper to the model window and
     * warm up.
     * @param runtimeFilename shared-library artifact exporting the ML-based ChEst C ABI
     * @param maxSamples slot capacity in layer-samples from the configuration
     * (must equal MlBasedBatchAssembler::kMaxSamples)
     * @param inputs configured input tensor declarations (must be empty: the
     * contract carries no tensor declarations)
     * @param outputs configured output tensor declarations (must be empty)
     * @param stream non-default CUDA stream used for initialization, plan-graph
     * capture and warmup of the stream-mode slot executables.
     * Initialization drains this adapter's work, never the whole CUDA context.
     * @return CUPHY_STATUS_SUCCESS, CUPHY_STATUS_INVALID_ARGUMENT, or a runtime/CUDA failure
     */
    [[nodiscard]] cuphyStatus_t init(std::string_view runtimeFilename,
                                     std::size_t maxSamples,
                                     gsl_lite::span<const trt_engine::TrtParams> inputs,
                                     gsl_lite::span<const trt_engine::TrtParams> outputs,
                                     cudaStream_t stream);

    /**
     * Configure active PUSCH UE groups for ML-based ChEst inference in the current slot.
     *
     * One model sample is one UE-group DMRS port at one occasion; the BatchAssembler
     * validates every active UE group, assigns each group and all its layers
     * to the smallest covering plan, and uploads the descriptor window read by
     * the wrapper kernels.
     * @param pDrvdUeGrpPrmsCpu host UE-group descriptors
     * @param pDrvdUeGrpPrmsGpu matching device UE-group descriptors (unused;
     * kept for interface stability)
     * @param nActiveUeGrps number of active UE groups in the current slot
     * @param stream non-default CUDA stream used for this slot's staging upload,
     * in the initialization context. Its ML consumers (run() or the parent graph)
     * must be ordered after the upload on this stream. A pending stream-mode
     * invocation is rejected; finish previous graph work before changing the
     * slot descriptors.
     * @return CUPHY_STATUS_SUCCESS, or a descriptor/assembler setup failure
     */
    [[nodiscard]] cuphyStatus_t setup(gsl_lite::span<cuphyPuschRxUeGrpPrms_t> pDrvdUeGrpPrmsCpu,
                                      gsl_lite::span<cuphyPuschRxUeGrpPrms_t> pDrvdUeGrpPrmsGpu,
                                      std::size_t nActiveUeGrps,
                                      cudaStream_t stream);

    /**
     * @brief Check whether the current configured slot requires conventional MMSE.
     * @return True if the latest successful setup() routed any group to MMSE;
     * false before setup(), after invalidateSlot(), or after failed setup().
     * @note Read on the owning slot thread only, without concurrent setup() or
     * invalidation, initialization, or destruction. Does not submit work or require
     * initialization when unconfigured.
     */
    [[nodiscard]] bool needsMmseFallback() const noexcept
    {
        return m_slotConfigured && m_batchAssembler->routingMetrics().mmseGroups != 0;
    }
    /**
     * @brief Whether the latest successful setup admitted any layer samples to ML.
     * @return False before setup, after invalidation, or after failed setup.
     * @note Read on the owning slot thread without concurrent setup or execution.
     * Does not submit CUDA work or inspect device memory.
     */
    [[nodiscard]] bool hasMlSamples() const noexcept
    {
        return m_slotConfigured && m_activeBatchSize != 0;
    }
    /**
     * @brief Plans that hold at least one sample in the latest successful setup.
     * @return Bit p set when plan p is non-empty; 0 before setup, after invalidation, or after failed setup.
     * @note Read on the owning slot thread without concurrent setup or execution.
     */
    [[nodiscard]] uint32_t activePlanMask() const noexcept
    {
        return m_slotConfigured ? m_batchAssembler->activePlanMask() : 0U;
    }
    /**
     * @brief Inspect the runtime artifact name recorded for diagnostics.
     * @return Borrowed adapter-owned filename, empty before a nonempty load request.
     * Identifies the resolved artifact when path discovery succeeds; otherwise
     * retains the requested filename. Does not imply successful initialization.
     * @note The view is valid until the filename is replaced during initialization
     * or the adapter is destroyed. Read on the owning thread, without concurrent
     * initialization or destruction; copy the string to retain it beyond that lifetime.
     */
    [[nodiscard]] std::string_view runtimeFilename() const noexcept { return m_model.filename; }

    /**
     * @brief Invalidate stream-mode execution of the current slot and clear its batch size.
     * @note Safe before initialization; after this call validateRunStream() and run()
     * reject execution until setup() succeeds. Does not cancel in-flight CUDA work,
     * reset assembler metrics, or disable already-instantiated parent graph nodes.
     * Call on the owning slot thread only, without concurrent setup(), run(), or
     * destruction; the caller separately controls graph enablement and work completion.
     */
    void invalidateSlot() noexcept { m_slotConfigured = false; m_activeBatchSize = 0; }

    /**
     * @brief Validate the configured slot and stream before MMSE or ML work submission.
     * @param[in] stream Caller-owned explicit, non-default stream supplied to the
     * latest successful setup(); it must remain alive through all submitted work.
     * @return CUPHY_STATUS_INTERNAL_ERROR after a stream submission failure;
     * CUPHY_STATUS_SUCCESS if initialization and slot setup completed and
     * the stream matches; CUPHY_STATUS_INVALID_ARGUMENT otherwise, including an
     * invalidated slot or a legacy/per-thread default stream.
     * @note Submits no CUDA work and does not synchronize. Call on the owning slot
     * thread only, without concurrent initialization, setup(), invalidation, or destruction.
     */
    [[nodiscard]] cuphyStatus_t validateRunStream(cudaStream_t stream) const;

    /**
     * Confirm the reusable plan child graphs for graph-mode integration.
     *
     * init() captures one wrapper-in, model, wrapper-out branch per frequency
     * plan at full batch capacity. Per-slot composition varies only through the
     * fixed staging block the wrappers read, the window buffers/flags they
     * write, and kernel-node enablement in the instantiated parent.
     * @param stream non-default CUDA stream (no work is submitted)
     * @return CUPHY_STATUS_SUCCESS, or an initialization/stream/state failure
     */
    [[nodiscard]] cuphyStatus_t captureGraph(cudaStream_t stream);

    /**
     * Launch the pre-instantiated slot executable of the phase and the slot's
     * non-empty plan mask on the caller stream: one parallel branch per active
     * plan (wrapper-in, model chain, wrapper-out) joined inside the graph. A
     * single-plan slot uses the executable of the smallest batch bucket covering
     * its samples; other masks run the chains at full capacity with entry flags.
     * @param stream non-default CUDA stream supplied to the latest successful setup()
     * @param[in] phase full-slot samples or only occasion zero.
     * Early and full-slot work share model buffers; caller-stream order
     * serializes those phases without host synchronization. Submission failure
     * invalidates the adapter: drain and destroy it, without late MMSE recovery.
     * @return CUPHY_STATUS_SUCCESS, or the launch failure
     */
    [[nodiscard]] cuphyStatus_t run(
        cudaStream_t stream, MlBasedSamplePhase phase = MlBasedSamplePhase::fullSlot);

    /**
     * @brief Borrow the captured branches for the selected processing phase.
     * @param[in] phase Full-slot or first-occasion selection.
     * @return Adapter-owned graph handles, null before capture. The adapter must
     * outlive their users; early/full-slot executions must be serialized.
     */
    [[nodiscard]] const std::array<CUgraph, kMlBasedPlanCount>& planGraphs(
        MlBasedSamplePhase phase = MlBasedSamplePhase::fullSlot) const noexcept
    {
        return phase == MlBasedSamplePhase::firstOccasion ? m_earlyHarqPlans.graphs : m_fullSlotPlans.graphs;
    }

private:
    using MlBasedCreateFn = mlbasedStatus_t (*)(mlbasedHandle*);
    using MlBasedConfigureFn = mlbasedStatus_t (*)(mlbasedHandle, const mlbasedStaticConfig*);
    using MlBasedLoadFn = mlbasedStatus_t (*)(mlbasedHandle, cudaStream_t);
    using MlBasedGetModelInfoFn = mlbasedStatus_t (*)(mlbasedHandle, mlbasedModelInfo*);
    using MlBasedGetBuffersFn = mlbasedStatus_t (*)(mlbasedHandle, uint32_t, void**, void**, uint32_t**);
    using MlBasedGetWrapperHintsFn = mlbasedStatus_t (*)(mlbasedHandle, uint32_t, mlbasedWrapperHints*);
    using MlBasedRunFn = mlbasedStatus_t (*)(mlbasedHandle, cudaStream_t, uint32_t, uint32_t);
    using MlBasedGetLastErrorFn = const char* (*)(mlbasedHandle);
    using MlBasedDestroyFn = void (*)(mlbasedHandle);

    /** One loaded runtime, its resolved C ABI, handle, and plan table. */
    struct ModelSlot final {
        std::string filename;
        void* lib{};
        MlBasedCreateFn create{};
        MlBasedConfigureFn configure{};
        MlBasedLoadFn load{};
        MlBasedGetModelInfoFn getModelInfo{};
        MlBasedGetBuffersFn getBuffers{};
        MlBasedGetWrapperHintsFn getWrapperHints{}; ///< Optional; null = the plain window contract.
        MlBasedRunFn run{};
        MlBasedGetLastErrorFn getLastError{};
        MlBasedDestroyFn destroy{};
        mlbasedHandle handle{};
        mlbasedModelInfo info{};
    };

    /**
     * Open one runtime artifact and resolve its C ABI entry points
     * into the slot.
     * @param runtimeFilename path to a compiled ML-based ChEst shared library
     * @param slot receives the library handle and resolved symbols
     * @return CUPHY_STATUS_SUCCESS or an artifact/open/symbol resolution failure
     */
    [[nodiscard]] cuphyStatus_t loadRuntimeLibrary(std::string_view runtimeFilename, ModelSlot& slot);

    /**
     * Enqueue one fixed frequency plan.
     * @param stream CUDA stream on which the windows are enqueued
     * @return CUPHY_STATUS_SUCCESS or the first runtime failure
     */
    [[nodiscard]] cuphyStatus_t enqueuePlan(uint32_t planIndex,
                                            uint32_t batchSize,
                                            cudaStream_t stream);

    /** Capture the full-slot plan graphs and their first-occasion clones (initialization). */
    [[nodiscard]] cuphyStatus_t capturePlanGraphs(cudaStream_t stream);

    /** Capture one plan branch for `batch` entries and its first-occasion clone (initialization). */
    [[nodiscard]] cuphyStatus_t capturePlanBranch(uint32_t plan, uint32_t batch, cudaStream_t stream,
                                                  CUgraph& full, CUgraph& early);

    /** Capture enqueue() into graph (created when null) behind dependencies; return the leaf nodes. */
    [[nodiscard]] static cuphyStatus_t captureInto(CUstream stream, CUgraph& graph,
                                                    const std::vector<CUgraphNode>& dependencies,
                                                    const std::function<cuphyStatus_t()>& enqueue,
                                                    std::vector<CUgraphNode>& leaves);

    /** Build, instantiate and upload the stream-mode slot executables of both phases (initialization). */
    [[nodiscard]] cuphyStatus_t buildSlotExecs(cudaStream_t stream);

    /** Reject descriptor mutation while a slot executable is pending or after submission failure. */
    [[nodiscard]] cuphyStatus_t checkPreviousRunComplete();

    /**
     * Translate a ML-based ChEst runtime status into a cuPHY status and log diagnostics.
     * @param slot the model runtime the status came from
     * @param status status returned by the external ML-based ChEst runtime
     * @param operation operation name included in diagnostics
     * @return A cuPHY status preserving invalid, unsupported, and runtime failure classes
     */
    [[nodiscard]] cuphyStatus_t reportMlBasedError(const ModelSlot& slot,
                                                mlbasedStatus_t status,
                                                const char* operation) const;

    struct CapturedPlans final {
        std::array<CUgraph, kMlBasedPlanCount> graphs{};
    };

    /** Stream-mode slot executable and the graph it was instantiated from. */
    struct SlotExec final {
        CUgraph graph{};
        CUgraphExec exec{};
    };

    /** Build, instantiate, warm and upload one slot executable over the given branches (initialization). */
    [[nodiscard]] cuphyStatus_t buildSlotExec(SlotExec& slot, const std::vector<CUgraph>& branches,
                                              cudaStream_t stream);

    ModelSlot m_model;
    CapturedPlans m_fullSlotPlans;
    CapturedPlans m_earlyHarqPlans;
    static constexpr uint32_t kAllPlanMask = (1U << kMlBasedPlanCount) - 1U;
    template <typename T>
    using PerBucket = std::array<std::array<std::array<T, kMlBasedBatchBuckets.size()>, kMlBasedPlanCount>, 2>;
    PerBucket<CUgraph> m_bucketPlans{};   ///< [MlBasedSamplePhase][plan][bucket] branch graphs.
    PerBucket<SlotExec> m_bucketExecs{};  ///< Single-plan slot executables per batch bucket.
    /// [MlBasedSamplePhase][non-empty plan mask]; index 0 is unused.
    std::array<std::array<SlotExec, kAllPlanMask + 1U>, 2> m_slotExecs{};
    CUevent m_completionEvent{};             ///< Recorded by each slot executable's join node.
    bool m_runPending{};
    bool m_initialized{};
    bool m_submissionFailed{};
    std::size_t m_maxSamples{};
    std::size_t m_activeBatchSize{};
    float* m_normFactors{};          ///< Plan-major norm factors [plan][maxSamples].
    cudaStream_t setup_stream_{};    ///< Stream that orders the current slot's upload and consumption.
    bool m_slotConfigured{};         ///< setup() completed for the current slot.
    MlBasedWrapper m_wrapper;
    MlBasedWrapper m_earlyHarqWrapper;
    std::unique_ptr<MlBasedBatchAssembler> m_batchAssembler;
};

} // namespace ch_est

#endif // CUPHY_MLBASED_CHEST_ADAPTER_HPP
