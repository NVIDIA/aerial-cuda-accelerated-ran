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

// One-symbol ML ChEst model backed by the attention-only key-masked model (FP8 QAT weights, plan chain):
// G12 (G1 + K2) -> G2 -> K78 -> G4, PDL-chained, one launch path per plan grid.
//
// Contract mapping (ml_chest_model.h):
//   input  [B][F][8] fp16  == chain X0 [B][F][8]   (the wrapper uses a PRB-aligned near-center offset, replicate-pads, and normalizes
//                              over the whole padded window: mlbasedWrapperHints::norm_over_window)
//   output [B][F][8] fp16  == chain Y  [B][F][8]   (only the band rows of ACTIVE entries are written)
//   flags  [B]               == the chain's per-plan entry flags (0 = inactive: the entry is skipped by every launch)
//   key mask [B] int2        == mlbasedWrapperHints::key_mask: {vlo, vhi} valid key rows, written by the wrapper
//
// Plans: F = 192 / 384 / 768 / 1664 (the plan table must be configured with ACAR_ML_CHEST_PLAN_MAX_PRBS = 32;64;128;273).
// Capacity: any C up to g4::max_cap(F / 64) (the G4 item encoding, > 300k entries), on any SM count: the G4 work list of each plan
// is allocated for C (Chain::set_plan_ctx), its planner loops over the entries and the G4 CTAs loop over the items. Every batch is one
// chain of the 4 launches on the enqueue stream; a batch above one wave of CTAs (B > 41 on 82 SMs) runs in the multi-wave geometry.
//
// HARD CONTRACT: every launch of the chain reads the entry flags (and the key mask of active entries) at kernel entry,
// before griddepcontrol.wait, so the wrapper-in kernel that writes them must have completed before the first chain
// kernel starts. The first launch of enqueue() is a normal launch (first_pdl = false); only launches 2..4 are PDL.
//
// The per-plan context (key mask, entry flags, G4 work-list buffer and grid) is a kernel argument owned by the Chain of this
// instance, so any number of model instances (cells) can live in one process and one library file.
//
// Weights are embedded at build time (ml_chest_embedded_weights.*). ML_CHEST_PARAMS=<dir> overrides them (development).
// The launch geometry is planned for the SMs of the CUDA context the model is loaded in (device, MPS execution affinity, green
// context; plan_res.cuh).  ML_CHEST_SM_LIMIT=<n> (tests) lowers it to min(n, context SMs), e.g. 48 to exercise a DGX Spark (GB10)
// sized grid on a larger GPU.
// Built by the ml_chest_runtime target.

#include "ml_chest_model.h"
#include "ml_chest_plan_config.hpp"

#include "ml_chest_embedded_weights.h"
#include "ml_chest_staged_params.hpp"

// the kernel families' entry points are defined in ml_chest_model_{g12,g2,k78,g4}.cu, included here (one CUDA module: every chain
// kernel of the B <= short_max_b launches), or compiled as units of their own with ACAR_ML_CHEST_SPLIT_UNITS (development: one CUDA
// module each, this unit then the host chain only); the G4 launch of the wide batches is in ml_chest_model_wide.cu (its own module)
#if defined(MLC_SPLIT_UNITS)
#define MLC_FAMILY 0
#endif
#define G4_WIDE_EXTERN 1
#include "plan_chain.h"
#if !defined(MLC_SPLIT_UNITS)
#include "ml_chest_model_g12.cu"
#include "ml_chest_model_g2.cu"
#include "ml_chest_model_k78.cu"
#include "ml_chest_model_g4.cu"
#endif

#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <limits>

#include <stdlib.h>
#include <unistd.h>

namespace mlbased {
namespace {

constexpr uint32_t kN = MLBASED_MODEL_PLAN_COUNT;
constexpr auto kPlanF = kPlanFrequencyExtents;
static_assert(MLBASED_MODEL_N_SYMS == 1u && MLBASED_MODEL_INPUT_CHANNELS == 8u && MLBASED_MODEL_SIGNAL_CHANNELS == 8u);
static_assert(kPlanF[0] == 192 && kPlanF[1] == 384 && kPlanF[2] == 768 && kPlanF[3] == 1664,
              "the model is trained for F = 192 / 384 / 768 / 1664: configure ACAR_ML_CHEST_PLAN_MAX_PRBS=32;64;128;273");

class PlanModel final : public IModel {
public:
    ~PlanModel() override
    {
        release_resources();
    }

    ModelStatus configure(const mlbasedStaticConfig& c) noexcept override
    {
        if (m_ready || c.struct_size < sizeof(c) || c.max_samples_capacity == 0
            || c.max_samples_capacity > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
            return fail(ModelStatus::kInvalidArgument, "bad mlbasedStaticConfig");
        }
        m_capacity = c.max_samples_capacity;
        m_configured = true;
        return ModelStatus::kSuccess;
    }

    ModelStatus initialize(cudaStream_t stream) noexcept override
    {
        if (!m_configured || m_ready || !mlc::explicit_stream(stream)) {
            return fail(ModelStatus::kInvalidArgument, "initialize needs one prior configure() and a non-default stream");
        }
        try {
            const int capacity = static_cast<int>(m_capacity);
            for (const auto extent : kPlanF) {
                if (!mlchest_plan::ra_g4_available(static_cast<int>(extent), capacity)) {
                    return fail(ModelStatus::kUnsupported, "batch capacity exceeds the model limit");
                }
            }
            CUcontext context = nullptr;
            MLCHEST_CHECK(cuStreamGetCtx(stream, &context));
            mlc::ContextScope context_scope(context);
            MLCHEST_CHECK(context_scope.status());
            mlc::StreamSpinScope spin_scope(stream);
            m_context = context;
            m_init_stream = stream;
            const char* override_dir = std::getenv("ML_CHEST_PARAMS");
            detail::StagedParams staged;
            std::string dir;
            if (override_dir != nullptr && *override_dir != '\0') {
                dir = override_dir;
            } else {
                std::string error;
                if (!staged.stage(error)) {
                    throw std::runtime_error(error);
                }
                dir = staged.dir();
            }
            const auto canonical_index = embeddedParamsIdx();
            mlchest::Blob params(dir + "/params", std::string_view(
                reinterpret_cast<const char*>(canonical_index.data), canonical_index.size));
            m_chain = std::make_unique<mlchest_plan::Chain>();
            const char* sm_limit = std::getenv("ML_CHEST_SM_LIMIT");
            m_chain->init(params, dir + "/hc_numerics.json", /*verbose=*/false,
                          sm_limit != nullptr ? std::atoi(sm_limit) : 0, stream);
            for (uint32_t p = 0; p < kN; ++p) {
                const int F = static_cast<int>(kPlanF[p]);
                m_bufs[p] = mlchest_plan::alloc_bufs(capacity, F, stream);
                MLCHEST_CHECK(mlc::device_alloc(&m_flags[p], m_capacity * sizeof(uint32_t)));
                MLCHEST_CHECK(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(m_flags[p]), 0, m_capacity * sizeof(uint32_t), stream));
                // Per-plan context, once before any capture: this plan's key-mask and entry-flag tables, and the
                // G4 work list sized for the capacity.
                MLCHEST_CHECK(m_chain->set_plan_ctx(F, m_bufs[p].km, m_flags[p], capacity));
            }
            // Prepare every B-selected variant without GPU inference. Capacity-only warm-up misses
            // one-wave, partial-tail and G4 half-item kernels used by exact-B stream execution.
            for (uint32_t p = 0; p < kN; ++p) {
                MLCHEST_CHECK(m_chain->prepare(m_bufs[p], capacity, static_cast<int>(kPlanF[p]), stream));
            }
            m_chain->seal_prepared();
            // All init uploads/zeros precede readiness on the supplied stream. Never synchronize the device.
            MLCHEST_CHECK(cuStreamSynchronize(stream));
            m_chain->finish_init();
            m_init_stream.reset();
        } catch (const mlc::CudaInitError& e) {
            release_resources();
            return fail(ModelStatus::kCudaError, e.what());
        } catch (const std::bad_alloc&) {
            release_resources();
            return fail(ModelStatus::kRuntimeError, "chain init: host allocation failed");
        } catch (const std::exception& e) {
            release_resources();
            std::snprintf(m_err, sizeof(m_err), "chain init: %s", e.what());
            return ModelStatus::kModelDataError;
        } catch (...) {
            release_resources();
            return fail(ModelStatus::kModelDataError, "unknown chain initialization failure");
        }
        m_ready = true;
        return ModelStatus::kSuccess;
    }

    ModelStatus getModelInfo(mlbasedModelInfo& info) const noexcept override
    {
        if (!m_ready) {
            return ModelStatus::kInvalidArgument;
        }
        info = {};
        info.abi_version = MLBASED_MODEL_CONTRACT_VERSION;
        info.n_syms = MLBASED_MODEL_N_SYMS;
        info.max_prb = kPlanMaxPrbs[kN - 1];
        info.frequency_extent = kPlanF[kN - 1];
        info.batch_capacity = m_capacity;
        info.io_data_type = MLBASED_MODEL_IO_DATA_TYPE;
        info.plan_count = kN;
        for (uint32_t p = 0; p < kN; ++p) {
            info.plans[p] = {kPlanMaxPrbs[p], kPlanF[p]};
        }
        return ModelStatus::kSuccess;
    }

    ModelStatus getBuffers(uint32_t plan, __half** in, __half** out, uint32_t** flags) noexcept override
    {
        if (!m_ready || plan >= kN || !in || !out || !flags) {
            return fail(ModelStatus::kInvalidArgument, "getBuffers: bad plan or null argument");
        }
        *in = m_bufs[plan].h(mlchest_plan::T_X0);
        *out = m_bufs[plan].h(mlchest_plan::T_Y);
        *flags = m_flags[plan];
        return ModelStatus::kSuccess;
    }

    ModelStatus getWrapperHints(uint32_t plan, mlbasedWrapperHints& hints) noexcept override
    {
        if (!m_ready || plan >= kN) {
            return fail(ModelStatus::kInvalidArgument, "getWrapperHints: bad plan");
        }
        hints = {};
        hints.struct_size = sizeof(hints);
        hints.norm_over_window = 1;
        hints.band_only_output = 1; // Y contract of the plan grids: only the band rows of active entries are written
        hints.key_mask = m_bufs[plan].km;
        return ModelStatus::kSuccess;
    }

    ModelStatus enqueue(cudaStream_t stream, uint32_t plan, uint32_t batch) noexcept override
    {
        if (!m_ready || plan >= kN || batch == 0 || batch > m_capacity) {
            return fail(ModelStatus::kInvalidArgument, "enqueue: bad plan or batch size");
        }
        // pdl = true: launches 2..4 are PDL-chained; the first is a normal launch (first_pdl = false), so it starts
        // only after the wrapper-in kernel that wrote X0, the key mask and the flags has completed.
        mlc::ContextScope context_scope(m_context);
        if (context_scope.status() != CUDA_SUCCESS) {
            return fail(ModelStatus::kCudaError, mlc::driver_error_string(context_scope.status()));
        }
        const cudaError_t e = m_chain->run(m_bufs[plan], static_cast<int>(batch), static_cast<int>(kPlanF[plan]), stream, true);
        if (e == cudaSuccess) return ModelStatus::kSuccess;
        std::snprintf(m_err, sizeof(m_err), "chain enqueue: CUDA status %d", static_cast<int>(e));
        return ModelStatus::kCudaError;
    }

    const char* getLastError() const noexcept override { return m_err; }

private:
    void release_resources() noexcept
    {
        if (!m_context) return;
        mlc::ContextScope context_scope(m_context);
        // Drain pending init copies before releasing either their source staging buffers or destinations.
        if (m_init_stream.has_value()) (void)cuStreamSynchronize(*m_init_stream);
        m_chain.reset();
        for (auto& b : m_bufs) mlchest_plan::free_bufs(b);
        for (auto*& flags : m_flags) {
            (void)mlc::device_free(flags);
            flags = nullptr;
        }
        m_init_stream.reset();
        m_context = nullptr;
        m_ready = false;
    }

    ModelStatus fail(const ModelStatus s, const char* msg) noexcept
    {
        std::snprintf(m_err, sizeof(m_err), "%s", msg);
        return s;
    }

    uint32_t m_capacity{};
    bool m_configured{false};
    bool m_ready{false};
    CUcontext m_context = nullptr;
    std::optional<cudaStream_t> m_init_stream;
    std::unique_ptr<mlchest_plan::Chain> m_chain;
    std::array<mlchest_plan::Bufs, kN> m_bufs{};
    std::array<uint32_t*, kN> m_flags{};
    char m_err[160]{};
};

} // namespace

IModel* createModel() noexcept { return new (std::nothrow) PlanModel(); }
void destroyModel(IModel* model) noexcept { delete model; }

} // namespace mlbased
