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

#include "ml_chest_wrapper.hpp"
#include "ml_chest_interpolation.hpp"
#include "ml_chest_padding.hpp"

#include <cstdint>

#include <cuda_fp16.h>

#include "cuphy.hpp"

namespace {

using ch_est::MlBasedSampleDesc;
using ch_est::MlBasedWrapperArgs;

constexpr int kNSym = static_cast<int>(MLBASED_MODEL_N_SYMS); ///< DMRS symbol planes in native windows.
constexpr int kRxAnt = 4;                ///< Receive antennas.
constexpr int kSigCh = static_cast<int>(MLBASED_MODEL_SIGNAL_CHANNELS); ///< Planar Re/Im channels.
constexpr int kInputCh = static_cast<int>(MLBASED_MODEL_INPUT_CHANNELS); ///< Planar signal channels.
constexpr uint32_t kThreadsPerBlock = 256;
constexpr uint32_t kInputMinSparseWorkerBlocks = 128;
constexpr uint32_t kInputMinDenseWorkerBlocks = 56;
constexpr uint32_t kInputMaxTilesPerEntry = 16;
constexpr uint32_t kOutThreadsPerBlock = 64;
constexpr uint32_t kOutTilesPerEntry = 32;
constexpr uint32_t kOutWorkerBlocksPerCapacity = 4;
constexpr float kInvSqrt2 = 0.70710678f; ///< /sqrt(2), matching the training normalization.
static_assert(kSigCh == 2 * kRxAnt, "ML-based ChEst signal layout must contain planar real/imag antennas");
static_assert(kNSym == 1 && kInputCh == kSigCh, "ML-based ChEst requires one symbol and eight signal channels");

// WRAPPER-IN (graph pre node). Active entries are packed into the low block
// indices and may receive multiple workers when the batch is sparse. Block 0
// also clears every inactive entry's metadata (inactive input rows remain
// contractually unspecified). Active entries: /sqrt(2) power normalization over the real
// data (factor saved for wrapper-out), then the native FP16 input slab
// [F_k][8 ch]. The sample is centred at a whole-PRB pilot-row boundary in its
// selected plan with edge-pair replication for CDM and edge replication for FDM/SIMO;
// any alignment remainder goes on the right.
template<uint32_t PlanIndex>
__global__ void mlbasedWrapperInKernel(const MlBasedWrapperArgs args)
{
    // A small useful-worker floor
    // trades repeated normalization for shorter, disjoint input-emission
    // slices in sparse batches; the fixed-capacity grid always bounds it.
    static_assert(PlanIndex < ch_est::kMlBasedPlanCount);
    const uint32_t activeTotal = args.activeCount();

    uint32_t tilesPerEntry = 1;
    if (activeTotal != 0) {
        // Keep the established sparse-batch floor, where extra emission
        // parallelism is most valuable.  Denser batches already expose enough
        // independent entries to use a lower floor and avoid repeating every
        // sample's full normalization reduction in otherwise redundant tiles.
        const uint32_t minWorkerBlocks = activeTotal <= 2 ? kInputMinSparseWorkerBlocks
                                                          : kInputMinDenseWorkerBlocks;
        const uint32_t floorTiles = (minWorkerBlocks + activeTotal - 1) / activeTotal;
        const uint32_t gridTiles = args.window.capacity / activeTotal;
        tilesPerEntry = floorTiles < gridTiles ? floorTiles : gridTiles;
        tilesPerEntry = tilesPerEntry < kInputMaxTilesPerEntry ? tilesPerEntry : kInputMaxTilesPerEntry;
    }

    // One worker performs all mandatory inactive bookkeeping, concentrating
    // those stores instead of distributing them across the capacity grid.
    if (blockIdx.x == 0) {
        for (uint32_t inactiveG = threadIdx.x; inactiveG < args.window.capacity;
             inactiveG += blockDim.x) {
            if (inactiveG >= activeTotal) {
                args.window.entryFlags[inactiveG] = MLBASED_ENTRY_INACTIVE;
                args.window.normFactors[inactiveG] = 1.f;
            }
        }
    }

    const uint32_t worker = blockIdx.x;
    if (worker >= activeTotal * tilesPerEntry) {
        return;
    }

    const uint32_t i = worker / tilesPerEntry;
    const uint32_t tile = worker - i * tilesPerEntry;
    const uint32_t g = i;
    uint32_t* flags = args.window.entryFlags;

    const MlBasedSampleDesc d = args.staging->descs[args.descriptorIndex(i)];
    const float2* ls = reinterpret_cast<const float2*>(d.ls_addr);
    const long s0 = d.ls_strides[0], s1 = d.ls_strides[1], s2 = d.ls_strides[2], s3 = d.ls_strides[3];
    const int li = d.layer_idx;
    const int w6 = (int)(args.window.maxPrb * 6u);
    const int modelF = (int)args.window.frequencyExtent;
    const int nsc = d.n_pilot_sc < w6 ? d.n_pilot_sc : w6;
    // Round the centred offset down to a multiple of six pilot rows, matching whole-PRB training
    // placement and preserving the even/odd CDM pilot phase for odd PRB counts.
    const int sampleStart = ch_est::mlBasedPrbAlignedSampleStart(modelF, nsc);
    const ch_est::MlBasedPilotPadding padding{
        nsc, sampleStart, modelF - sampleStart - nsc,
        d.multiplexing_mode == MLBASED_MUX_CDM ? ch_est::MlBasedPaddingMode::edgePairReplicate
                                             : ch_est::MlBasedPaddingMode::edgeReplicate};
    const int nsy = d.n_dmrs_syms < kNSym ? d.n_dmrs_syms : kNSym;
    const int symFirst = d.dmrs_sym_first;

    auto lsVal = [&](int f, int r, int w) -> float2 {
        return ls[(size_t)f * s0 + (size_t)li * s1 + (size_t)r * s2 + (size_t)(w + symFirst) * s3];
    };

    // Pass 1: reduce |z/sqrt(2)|^2 over (rxAnt, pilotSc < nsc, dmrsSym < nsy) —
    // the per-complex RMS the model was trained with, real data only.
    // Padded-window normalization counts the selected edge rows with their actual
    // multiplicity: two boundary rows per edge for CDM, one for FDM/SIMO.
    const bool normWindow = args.window.normOverWindow;
    const long cnt = (long)kRxAnt * (normWindow ? modelF : nsc) * nsy;
    float local = 0.f;
    // Traverse frequency directly so the hot gather does not need dynamic
    // quotient/remainder operations for every complex value.  Each thread
    // keeps all antenna/symbol work for one pilot coordinate together.
    for (int f = (int)threadIdx.x; f < nsc; f += (int)blockDim.x) {
        const float padWeight = padding.multiplicity(f);
#pragma unroll
        for (int r = 0; r < kRxAnt; ++r) {
            float2 v = lsVal(f, r, 0);
            float re = v.x * kInvSqrt2, im = v.y * kInvSqrt2;
            float e = re * re + im * im;
            if (nsy > 1) {
                v = lsVal(f, r, 1);
                re = v.x * kInvSqrt2;
                im = v.y * kInvSqrt2;
                e += re * re + im * im;
            }
            local += normWindow ? e * padWeight : e;
        }
    }

    // Warp-first reduction replaces eight block-wide reduction barriers with
    // a warp handoff and a broadcast barrier.
    for (int o = 16; o > 0; o >>= 1) {
        local += __shfl_down_sync(0xffffffffu, local, o);
    }
    __shared__ float red[kThreadsPerBlock / 32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0) {
        red[warp] = local;
    }
    __syncthreads();
    if (warp == 0) {
        local = lane < kThreadsPerBlock / 32 ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) {
            local += __shfl_down_sync(0xffffffffu, local, o);
        }
        if (lane == 0) {
            red[0] = local;
        }
    }
    __syncthreads();
    __shared__ float inv;
    if (threadIdx.x == 0) {
        const float nf = sqrtf(red[0] / (float)cnt);
        inv = 1.f / (nf + 1e-9f);
        if (tile == 0) {
            args.window.normFactors[g] = nf;
            flags[i] = MLBASED_ENTRY_ACTIVE;
            if (args.window.keyMask != nullptr) {
                // Valid key rows of the PRB-aligned band without its two edge rows; a 6-pilot band has none.
                args.window.keyMask[i] = nsc <= 6 ? make_int2(modelF, -1) : make_int2(sampleStart + 1, sampleStart + nsc - 2);
            }
        }
    }
    __syncthreads();

    // Pass 2: native FP16 input [modelF][kNSym][kInputCh]. Subtract the PRB-aligned
    // sample start, then replicate the selected edge row/pair into the potentially
    // unequal left and right padding.
    __half* row = static_cast<__half*>(args.window.input)
        + (size_t)i * modelF * kNSym * kInputCh;
    // One thread owns a complete model-native token: four complex antennas
    // in eight planar halves. Gather each arbitrary-stride complex input once
    // and emit aligned 32-bit stores.
    const int tileStride = (int)(tilesPerEntry * blockDim.x);
    const float signalScale = kInvSqrt2 * inv;
    const int tokenTot = modelF * kNSym;
    for (int t = (int)(tile * blockDim.x + threadIdx.x); t < tokenTot; t += tileStride) {
        const int w = t % kNSym;
        const int modelSc = t / kNSym;
        __half2 re01 = __float2half2_rn(0.f);
        __half2 re23 = __float2half2_rn(0.f);
        __half2 im01 = __float2half2_rn(0.f);
        __half2 im23 = __float2half2_rn(0.f);
        if (w < nsy) {
            const int f = padding.sourceIndex(modelSc - sampleStart);
            const float2 v0 = lsVal(f, 0, w);
            const float2 v1 = lsVal(f, 1, w);
            const float2 v2 = lsVal(f, 2, w);
            const float2 v3 = lsVal(f, 3, w);
            re01 = __floats2half2_rn(v0.x * signalScale, v1.x * signalScale);
            re23 = __floats2half2_rn(v2.x * signalScale, v3.x * signalScale);
            im01 = __floats2half2_rn(v0.y * signalScale, v1.y * signalScale);
            im23 = __floats2half2_rn(v2.y * signalScale, v3.y * signalScale);
        }
        __half2* token = reinterpret_cast<__half2*>(row + t * kInputCh);
        token[0] = re01;
        token[1] = re23;
        token[2] = im01;
        token[3] = im23;
    }
}

// WRAPPER-OUT (graph post node). Capacity-capped tiles for active entries are
// packed into the fixed grid, with full-capacity batches falling back to one
// tile per entry. Active tiles read the PRB-aligned sample span from the model's
// native FP16 output slab, convert values to FP32 in registers, x2 Catmull-
// Rom midpoint upsample with the sample's port parity, de-normalize, and
// scatter cuComplex FP32 into tInfoHEst through the descriptor.
template<uint32_t PlanIndex>
__global__ void mlbasedWrapperOutKernel(const MlBasedWrapperArgs args)
{
    // Pack active-entry tiles into the fixed-capacity grid. At full capacity
    // each entry receives one tile; sparse batches fan out up to the target
    // tile count without another launch or cross-block coordination.
    static_assert(PlanIndex < ch_est::kMlBasedPlanCount);
    const uint32_t count = args.activeCount();
    const uint32_t activeTotal = count < args.window.capacity ? count : args.window.capacity;
    if (activeTotal == 0) {
        return;
    }

    uint32_t tiles = (kOutWorkerBlocksPerCapacity * args.window.capacity) / activeTotal;
    tiles = tiles < kOutTilesPerEntry ? tiles : kOutTilesPerEntry;
    const uint32_t worker = blockIdx.x;
    if (worker >= activeTotal * tiles) {
        return;
    }
    const uint32_t tile = worker % tiles;
    const uint32_t i = worker / tiles;
    const uint32_t g = i;

    const MlBasedSampleDesc d = args.staging->descs[args.descriptorIndex(i)];
    if (d.h_est_addr == nullptr || d.n_pilot_sc <= 0) {
        return;
    }

    const int li = d.layer_idx;
    const int w6 = (int)(args.window.maxPrb * 6u);
    const int modelF = (int)args.window.frequencyExtent;
    const int nsc = d.n_pilot_sc < w6 ? d.n_pilot_sc : w6;
    // Crop from the same PRB-aligned origin used for input, normalization and the key mask.
    const int sampleStart = ch_est::mlBasedPrbAlignedSampleStart(modelF, nsc);
    const int nsy = d.n_dmrs_syms < kNSym ? d.n_dmrs_syms : kNSym;
    const int symFirst = d.dmrs_sym_first;
    const float nf = args.window.normFactors[g];
    const int parity = d.port_parity;

    float2* h = reinterpret_cast<float2*>(d.h_est_addr);
    const long hs0 = d.h_strides[0], hs1 = d.h_strides[1], hs2 = d.h_strides[2], hs3 = d.h_strides[3];
    const __half* row = static_cast<const __half*>(args.window.output)
        + (size_t)i * modelF * kNSym * kSigCh;

    // One work item = one pilot k: its original (output position 2k + parity) and its midpoint (the other position of the pair) for all
    // four antennas. Consecutive lanes take consecutive pilots, so one store instruction of a warp writes consecutive output positions
    // (the earlier mapping gave each lane four neighbouring pilots and spread a warp's stores over up to 32 cache lines). Each stencil
    // token is one 16-byte load (re0..3, im0..3). Stencil rows are absolute rows of the plan window: the Catmull-Rom taps read the
    // model's output on the pad rows next to the sample (as PyTorch does over the whole padded grid) and clamp only at the window ends;
    // bandOnly models write only the band rows, so the window is the band (crop, then interpolate). With no pad row below the
    // window (the first pilot of an odd-parity sample) the leading midpoint repeats the first one, as in PyTorch.
    const auto interpolation = ch_est::MlBasedInterpolationWindow::forBand(
        {sampleStart, nsc, modelF, args.window.bandOnlyOutput});
    if (nsy < 1) {
        return;
    }
    const float midScale = nf * 0.0625f;
    const auto offsets = ch_est::mlBasedInterpolationOffsets(parity, hs2);
    const int tileSize = (nsc + (int)tiles - 1) / (int)tiles;
    const int tileBegin = (int)tile * tileSize;
    const int tileEnd = tileBegin + tileSize < nsc ? tileBegin + tileSize : nsc;
    const size_t base = (size_t)li * hs1 + (size_t)symFirst * hs3;
    auto token = [&](int r) {
        return *reinterpret_cast<const uint4*>(row + (size_t)r * kSigCh);
    };
    for (int k = tileBegin + (int)threadIdx.x; k < tileEnd; k += (int)blockDim.x) {
        const auto stencil = interpolation.stencil(sampleStart + k, parity);
        const uint4 q0 = token(stencil.p0), q1 = token(stencil.p1), q2 = token(stencil.p2),
                    q3 = token(stencil.p3), qo = token(stencil.original);
        const __half* h0 = reinterpret_cast<const __half*>(&q0);
        const __half* h1 = reinterpret_cast<const __half*>(&q1);
        const __half* h2 = reinterpret_cast<const __half*>(&q2);
        const __half* h3 = reinterpret_cast<const __half*>(&q3);
        const __half* ho = reinterpret_cast<const __half*>(&qo);
        const size_t dst = base + (size_t)(2 * k) * (size_t)hs2;
#pragma unroll
        for (int r = 0; r < kRxAnt; ++r) {
            const float2 midpoint = make_float2(
                ch_est::mlBasedInterpolationMidpoint(__half2float(h0[r]), __half2float(h1[r]),
                    __half2float(h2[r]), __half2float(h3[r]), midScale),
                ch_est::mlBasedInterpolationMidpoint(__half2float(h0[kRxAnt + r]), __half2float(h1[kRxAnt + r]),
                    __half2float(h2[kRxAnt + r]), __half2float(h3[kRxAnt + r]), midScale));
            const float2 original = make_float2(__half2float(ho[r]) * nf, __half2float(ho[kRxAnt + r]) * nf);
            const size_t at = dst + (size_t)r * hs0;
            h[at + offsets.original] = original;
            h[at + offsets.midpoint] = midpoint;
        }
    }
}

} // namespace

namespace ch_est {

template<uint32_t PlanIndex>
void resolveWrapperKernelFunctions(CUfunction& preFunction, CUfunction& postFunction)
{
    static_assert(PlanIndex < kMlBasedPlanCount);
    CUDA_CHECK_EXCEPTION(cudaGetFuncBySymbol(
        &preFunction, reinterpret_cast<void*>(mlbasedWrapperInKernel<PlanIndex>)));
    CUDA_CHECK_EXCEPTION(cudaGetFuncBySymbol(
        &postFunction, reinterpret_cast<void*>(mlbasedWrapperOutKernel<PlanIndex>)));
}

cuphyStatus_t MlBasedWrapper::init(
    const std::array<MlBasedWrapperPlan, kMlBasedPlanCount>& plans,
    const MlBasedSamplePhase phase)
{
    for (uint32_t plan = 0; plan < kMlBasedPlanCount; ++plan) {
        auto& args = m_args[plan];
        args.window = plans[plan];
        args.planIndex = plan;
        args.phase = phase;

        auto& preParams = m_preCfg[plan].kernelNodeParamsDriver;
        auto& postParams = m_postCfg[plan].kernelNodeParamsDriver;
        switch (plan) {
        case 0:
            resolveWrapperKernelFunctions<0>(preParams.func, postParams.func);
            break;
        case 1:
            resolveWrapperKernelFunctions<1>(preParams.func, postParams.func);
            break;
        case 2:
            resolveWrapperKernelFunctions<2>(preParams.func, postParams.func);
            break;
        case 3:
            resolveWrapperKernelFunctions<3>(preParams.func, postParams.func);
            break;
        default:
            return CUPHY_STATUS_INTERNAL_ERROR;
        }
        preParams.blockDimX = kThreadsPerBlock;
        preParams.blockDimY = 1;
        preParams.blockDimZ = 1;
        preParams.gridDimX = plans[plan].capacity;
        preParams.gridDimY = 1;
        preParams.gridDimZ = 1;
        preParams.extra = nullptr;
        preParams.sharedMemBytes = 0;
        m_preCfg[plan].kernelArgs[0] = &args;
        preParams.kernelParams = &m_preCfg[plan].kernelArgs[0];

        postParams.blockDimX = kOutThreadsPerBlock;
        postParams.blockDimY = 1;
        postParams.blockDimZ = 1;
        postParams.gridDimX = kOutWorkerBlocksPerCapacity * plans[plan].capacity;
        postParams.gridDimY = 1;
        postParams.gridDimZ = 1;
        postParams.extra = nullptr;
        postParams.sharedMemBytes = 0;
        m_postCfg[plan].kernelArgs[0] = &args;
        postParams.kernelParams = &m_postCfg[plan].kernelArgs[0];
    }
    return CUPHY_STATUS_SUCCESS;
}

void MlBasedWrapper::setStaging(const MlBasedSlotStaging* const stagingDevice) noexcept
{
    for (auto& args : m_args) args.staging = stagingDevice;
}

cuphyStatus_t MlBasedWrapper::enqueueIn(const uint32_t planIndex, const cudaStream_t stream) const
{
    CU_CHECK_EXCEPTION(launch_kernel(m_preCfg[planIndex].kernelNodeParamsDriver, stream));
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t MlBasedWrapper::enqueueOut(const uint32_t planIndex, const cudaStream_t stream) const
{
    CU_CHECK_EXCEPTION(launch_kernel(m_postCfg[planIndex].kernelNodeParamsDriver, stream));
    return CUPHY_STATUS_SUCCESS;
}

} // namespace ch_est
