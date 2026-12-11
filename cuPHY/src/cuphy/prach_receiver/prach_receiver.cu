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

#include "cuphy_internal.h"
#include "cuphy.hpp"
#include "prach_receiver.hpp"
#include <iostream>
#include "tensor_desc.hpp"
#include "type_convert.hpp"

#include <algorithm>
#include <cufftdx.hpp>

#define NUM_THREAD 256

using namespace cuphy_i;

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

/*VCAST_DONT_INSTRUMENT_START*/
template<typename Tcomplex>
__device__ Tcomplex complex_mult2(Tcomplex num1, Tcomplex num2);

template<>
__device__ cuFloatComplex complex_mult2(cuFloatComplex num1, cuFloatComplex num2) {
    return cuCmulf(num1, num2);
};

template<>
__device__ __half2 complex_mult2(__half2 num1, __half2 num2) {
    return __hmul2(num1, num2);
};
/*VCAST_DONT_INSTRUMENT_END*/


// Threads per CTA for RSSI stage 1 (prach_rssi_per_antenna), which gives one CTA to each
// (antenna, occasion) and reduces that antenna's whole span in-block. Stage 1 runs concurrently
// with the fused front-end and is several times shorter, so its latency is off the critical path.
// If RSSI ever does land on the critical path, split the span across several CTAs per
// (antenna, occasion) and reduce the partials in stage 2 (inside prach_search_pdp).
constexpr static unsigned int WARP_SIZE = 32u;

constexpr static uint32_t PRACH_RSSI_BLOCK = 256u;
static_assert(PRACH_RSSI_BLOCK % WARP_SIZE == 0u && PRACH_RSSI_BLOCK <= 1024u,
              "PRACH_RSSI_BLOCK must be a whole number of warps within the CUDA block-size limit");

// EPT/FPB for the FUSED kernel, per transform size. EPT sets lanes-per-FFT (FftSize/EPT) and
// therefore the width of the correlation and magnitude stages; FPB sets FFTs per block and
// therefore the block count (grid.x = ceil(max_ant_u / FPB)). Block count vs SM count dominates, so
// FPB is the more sensitive of the two. Overridable from the build, e.g. -DPRACH_FUSED_FPB_256=2u.
//
// Nfft=256: EPT=8/FPB=1 is not the optimum for all test vectors. It results in small CTAs, but
// many can fit per SM. Setting FPB=1 avoids the pathological case of very few CTAs and thus
// low occupancy even with very limited SM allocations.
#ifndef PRACH_FUSED_EPT_256
#define PRACH_FUSED_EPT_256 8u
#endif
#ifndef PRACH_FUSED_FPB_256
#define PRACH_FUSED_FPB_256 1u
#endif
// Nfft=1024: tuned on GB10 (8-SM green context, 16 cells, long-format TC5009). EPT dominates here
// -- it sets lanes/FFT, and the previous value of 16 left the transform with only 64 lanes.
// Measured medians: (2,1) 87.9us, (4,1) 90.4us, (8,1) 101.4us, (16,2) 143.2us, (32,2) 207.4us.
#ifndef PRACH_FUSED_EPT_1024
#define PRACH_FUSED_EPT_1024 2u
#endif
#ifndef PRACH_FUSED_FPB_1024
#define PRACH_FUSED_FPB_1024 1u
#endif

// The fused kernel body combines N_nc non-coherent siblings in-block, but the launch geometry does
// NOT yet account for N_nc: max_ant_u is max(N_ant*uCount) and grid.x is ceil(max_ant_u/FPB), while
// a block covers only FPB/N_nc (antenna, root) pairs. With N_nc > 1 that under-launches by a factor
// of N_nc and the pairs above the cut would silently keep stale d_pdp entries. Enabling N_nc > 1
// therefore requires scaling grid.x by N_nc as well as satisfying FPB % N_nc == 0. Assert both here
// so bumping the constant fails the build instead of quietly dropping antennas.
static_assert(PRACH_NUM_NON_COHERENT_COMBINING_GROUPS == 1,
              "fused front-end: N_nc > 1 needs grid.x scaled by N_nc (see launch_fused_frontend_size)");
static_assert(PRACH_FUSED_FPB_256  % PRACH_NUM_NON_COHERENT_COMBINING_GROUPS == 0 &&
              PRACH_FUSED_FPB_1024 % PRACH_NUM_NON_COHERENT_COMBINING_GROUPS == 0,
              "fused front-end: FFTs-per-block must be a multiple of the non-coherent group count");

/** @brief: EPT/FPB/block shape and the cuFFTDx type for one (transform size, arch).
 *
 *  Hoisted out of the kernel so __launch_bounds__ can name FFT::max_threads_per_block on the
 *  declaration: without it ptxas must assume the 1024-thread maximum and caps registers
 *  accordingly, which risks spilling inside the transform. It also leaves one definition of the
 *  geometry instead of one in the kernel and one in the node-config helper.
 */
template<unsigned int FftSize>
constexpr unsigned int prach_fused_ept()
{
    return (FftSize == 256u) ? PRACH_FUSED_EPT_256 : PRACH_FUSED_EPT_1024;
}
template<unsigned int FftSize>
constexpr unsigned int prach_fused_fpb()
{
    return (FftSize == 256u) ? PRACH_FUSED_FPB_256 : PRACH_FUSED_FPB_1024;
}

template<typename Tscalar, unsigned int FftSize, unsigned int Arch>
using PrachFusedFFT =
    decltype(cufftdx::Size<FftSize>() + cufftdx::Precision<Tscalar>()
             + cufftdx::Type<cufftdx::fft_type::c2c>()
             + cufftdx::Direction<cufftdx::fft_direction::inverse>()
             + cufftdx::FFTsPerBlock<prach_fused_fpb<FftSize>()>()
             + cufftdx::ElementsPerThread<prach_fused_ept<FftSize>()>()
             + cufftdx::SM<Arch>()
             + cufftdx::BlockDim<FftSize / prach_fused_ept<FftSize>(), prach_fused_fpb<FftSize>()>()
             + cufftdx::Block());

/** @brief: Fused PRACH front-end: correlation + inverse FFT + |.|^2 + zone reduction.
 *
 *  All stages are local to one (antenna, root), so the FFT region never reaches global memory:
 *  the block builds the correlation directly in registers, transforms in shared, squares
 *  into a shared magnitude buffer and reduces zones into d_pdp.
 *
 *  Supported configurations:
 *    - FftSize 256 or 1024 (launch_fused_frontend rejects anything else).
 *    - N_nc == 1. The body carries the non-coherent combining for N_nc > 1, but the grid sizing
 *      does not yet scale with N_nc; see the static_assert on the FPB knobs above.
 *    - enableUlRxBf, in which case N_ant is nUplinkStreams rather than prach_params->N_ant.
 *
 *  Carries the 1/L_RA normalisation as a single 1/L_RA^2 multiply on the squared magnitude, and
 *  applies the "- zoneSearchGap" offset to loc.
 */
template<typename Tcomplex, typename Tscalar, unsigned int FftSize, unsigned int Arch>
__global__ __launch_bounds__(PrachFusedFFT<Tscalar, FftSize, Arch>::max_threads_per_block)
void prach_fused_frontend(const PrachInternalDynParamPerOcca* d_dynParam,
                                     const PrachDeviceInternalStaticParamPerOcca* d_staticParam,
                                     uint     max_ant_u,
                                     uint16_t nOccaProc,
                                     int      zoneSizeExt)
{
    using namespace cufftdx;
    constexpr unsigned int EPT = prach_fused_ept<FftSize>();
    constexpr unsigned int FPB = prach_fused_fpb<FftSize>();
    // The block is the transform's natural shape: FftSize/EPT lanes per FFT in x, the batch index
    // in y. Widening x to give the zone reduction more threads was measured and hurt monotonically.
    // Stages tied to the cuFFTDx register fragments are guarded by working_group::is_thread_active().
    constexpr unsigned int BLK_X = FftSize / EPT;
    using FFT = PrachFusedFFT<Tscalar, FftSize, Arch>;
    using complex_type = typename FFT::value_type;

    const int batchIndex = blockIdx.y;
    if(batchIndex >= nOccaProc) { return; }

    const uint16_t occaPrmStaticIdx = d_dynParam[batchIndex].occaPrmStatIdx;
    const PrachDeviceInternalStaticParamPerOcca& staticOccaParam = d_staticParam[occaPrmStaticIdx];
    const PrachParams* prach_params = &(staticOccaParam.prach_params);

    // This is a safety guard that should not trigger. d_dynParam is sorted by FFT size and this
    // kernel is launched over the contiguous group where Nfft matches FftSize.
    if(prach_params->Nfft != FftSize) { return; }

    const int N_ant_unadj = prach_params->N_ant;
    int       N_ant       = N_ant_unadj;
    if(staticOccaParam.enableUlRxBf)
    {
        N_ant = d_dynParam[batchIndex].nUplinkStreams;
    }
    const int uCount = prach_params->uCount;
    const int Nfft   = prach_params->Nfft;
    const int L_RA   = prach_params->L_RA;
    const int N_rep  = prach_params->N_rep;
    const int N_CS   = prach_params->N_CS;
    const int kBar   = prach_params->kBar;
    const int N_nc   = prach_params->N_nc;
    const int L_ORAN = (L_RA == 139) ? 144 : 864;

    // one cuFFTDx batch == one (antenna, root, non-coherent group), matching the legacy layout
    // idx_fft = ((antIdx*uCount + uIdx)*N_nc + idxNc)*Nfft + bin
    const unsigned int local_fft  = threadIdx.y;
    const int          global_fft = blockIdx.x * FPB + local_fft;
    const int          ant_u_idx  = global_fft / N_nc;
    const int          idxNc      = global_fft - ant_u_idx * N_nc;
    const bool         fft_valid  = (ant_u_idx < N_ant * uCount);

    const int uIdx      = fft_valid ? (ant_u_idx % uCount) : 0;
    const int antIdx    = fft_valid ? (ant_u_idx / uCount) : 0;

    extern __shared__ __align__(16) char prach_fused_smem[];
    complex_type* fft_shared = reinterpret_cast<complex_type*>(prach_fused_smem);
    Tscalar*      mag        = reinterpret_cast<Tscalar*>(prach_fused_smem + FFT::shared_memory_size);

    complex_type thread_data[FFT::storage_size];

    // ---- stage 1: correlation directly into the cuFFTDx register fragments -------------------------
    if(FFT::working_group::is_thread_active())
    {
        const __half2* d_prach_rx = d_dynParam[batchIndex].dataRx;
        const __half2* d_y_u_ref  = staticOccaParam.d_y_u_ref;
        const unsigned int stride = FFT::stride;
        unsigned int k = threadIdx.x;
        for(unsigned int i = 0; i < FFT::elements_per_thread; ++i)
        {
            Tscalar zx = 0, zy = 0;
            if(fft_valid && (k < (unsigned int)L_RA))
            {
                // conj(reference)
                const int idx_y_ref = uIdx * L_RA + (int)k;
                Tcomplex y_ref_val = make_complex<Tcomplex>::create((Tscalar)d_y_u_ref[idx_y_ref].x,
                                                                   -(Tscalar)d_y_u_ref[idx_y_ref].y);
                // coherent average over this non-coherent group's repetitions.
                // Legacy split: groups 0..N_nc-2 take N_rep/N_nc reps, the last takes the remainder.
                const int repPerGroup = N_rep / N_nc;
                const int rep_start   = idxNc * repPerGroup;
                const int step        = (idxNc < N_nc - 1) ? repPerGroup
                                                               : (N_rep - (N_nc - 1) * repPerGroup);
                Tcomplex y_rx_val = make_complex<Tcomplex>::create(0.0, 0.0);
                for(int idxRep = rep_start; idxRep < rep_start + step; ++idxRep)
                {
                    const int idx_y_rx = (antIdx * N_rep + idxRep) * L_ORAN + (int)k + kBar;
                    y_rx_val.x = ((Tscalar)d_prach_rx[idx_y_rx].x) + y_rx_val.x;
                    y_rx_val.y = ((Tscalar)d_prach_rx[idx_y_rx].y) + y_rx_val.y;
                }
                y_rx_val.x = y_rx_val.x / ((Tscalar)step);
                y_rx_val.y = y_rx_val.y / ((Tscalar)step);
                Tcomplex z_u = complex_mult2<Tcomplex>(y_rx_val, y_ref_val);
                zx = z_u.x; zy = z_u.y;
            }
            thread_data[i].x = zx;
            thread_data[i].y = zy;      // zero pad for k >= L_RA
            k += stride;
        }
    }

    // ---- stage 2: inverse FFT (shared memory, never touches global) -----------------------------
    FFT().execute(thread_data, fft_shared);

    // ---- stage 3: |.|^2 with the 1/L_RA^2 normalisation, held in shared -------------------------
    const Tscalar invLra2 = ((Tscalar)1) / (((Tscalar)L_RA) * ((Tscalar)L_RA));
    if(FFT::working_group::is_thread_active())
    {
        const unsigned int stride = FFT::stride;
        unsigned int k = threadIdx.x;
        for(unsigned int i = 0; i < FFT::elements_per_thread; ++i)
        {
            mag[local_fft * FftSize + k] =
                (thread_data[i].x * thread_data[i].x + thread_data[i].y * thread_data[i].y) * invLra2;
            k += stride;
        }
    }
    __syncthreads();

    // ---- stage 4: zone reduction -> d_pdp -------------------------------------------------------
    // No FFT region is allocated (the transform stays in registers/shared), so d_pdp starts the
    // workspace. See prachWorkspaceBytes() in prach_receiver.hpp.
    prach_pdp_t<Tscalar> * d_pdp = (prach_pdp_t<Tscalar> *)staticOccaParam.prach_workspace_buffer;

    const int zoneSize      = (N_CS == 0) ? 1 : (N_CS * Nfft + L_RA - 1) / L_RA;
    const int zoneSearchGap = (int)Nfft / L_RA;
    const int NzonePerU     = (N_CS == 0) ? 1 : L_RA / N_CS;

    // one warp per zone; warps stride over the (transform, preamble) pairs owned by this block
    // BLK_X and FPB are the compile-time block extents, so this whole decomposition folds away.
    constexpr int warpsPerBlock = (int)((BLK_X * FPB) / WARP_SIZE);
    const int     flatThread    = threadIdx.y * BLK_X + threadIdx.x;
    const int     warpId        = flatThread / (int)WARP_SIZE;
    const int     lane          = flatThread % (int)WARP_SIZE;

    // Transforms are laid out as (ant_u_idx * N_nc + idxNc); iterate the groups of N_nc siblings
    // this block owns. localFft is the block-local transform index (0..FPB-1), i.e. threadIdx.y's
    // range -- NOT a 5G slot. The static_assert on the FPB knobs guarantees FPB % N_nc == 0, so a
    // group is never split across blocks.
    for(int localFft = 0; localFft < (int)FPB; localFft += N_nc)
    {
        const int au = (blockIdx.x * FPB + localFft) / N_nc;
        if(au >= N_ant * uCount) { break; }
        const int uIdx   = au % uCount;
        const int antIdx = au / uCount;

        // preambles whose root is uIdx
        for(int p = uIdx * NzonePerU + warpId; p < (uIdx + 1) * NzonePerU; p += warpsPerBlock)
        {
            if(p >= CUPHY_PRACH_RX_NUM_PREAMBLE) { break; }
            const int C_v   = (p % NzonePerU) * N_CS;
            int zone_start  = (C_v * Nfft + L_RA - 1) / L_RA;
            zone_start      = (Nfft - zone_start) & (Nfft - 1);

            Tscalar sum = 0, mx = 0;
            int     loc = 0;
            for(int idxInZone = lane; idxInZone < zoneSizeExt; idxInZone += (int)WARP_SIZE)
            {
                Tscalar v = 0;
                if(idxInZone < zoneSize)
                {
                    const int bin = (zone_start + idxInZone - zoneSearchGap + Nfft) & (Nfft - 1);
                    // non-coherent combining: sum |.|^2 over the N_nc groups, then average
                    for(int nc = 0; nc < N_nc; ++nc)
                    {
                        v += mag[(localFft + nc) * FftSize + bin];
                    }
                    v = v / ((Tscalar)N_nc);
                }
                sum += v;
                if(mx < v) { mx = v; loc = idxInZone; }
            }
            // Warp reduction: sum, and max with its location. Ties resolve to the lowest
            // idxInZone. Note that we cannot simply keep the lower lane on a tie since
            // lanes fold into lower lanes during the shuffle. Thus, we explicitly compare
            // lanes for ties to find the lowest lane.
            for(int off = (int)WARP_SIZE / 2; off > 0; off >>= 1)
            {
                sum += __shfl_down_sync(0xffffffffu, sum, off);
                Tscalar omx = __shfl_down_sync(0xffffffffu, mx,  off);
                int     olc = __shfl_down_sync(0xffffffffu, loc, off);
                if((omx > mx) || (omx == mx && olc < loc)) { mx = omx; loc = olc; }
            }
            if(lane == 0)
            {
                const int pdp_index = antIdx * CUPHY_PRACH_RX_NUM_PREAMBLE + p;
                d_pdp[pdp_index].power = sum / ((Tscalar)zoneSize);
                d_pdp[pdp_index].max   = mx;
                d_pdp[pdp_index].loc   = loc - zoneSearchGap;
            }
        }
    }
}


/** @brief: one pass over the batch describing, per supported transform size, whether any occasion
 *  uses it, the contiguous run it occupies, and how wide that size's grid must be. Also reports
 *  whether every occasion's Nfft is one we have an instantiation for.
 *
 *  expandParameters() fills h_dynParam grouped by Nfft, so each size occupies one run
 *  [offset, offset+count). Launching that run directly means no block starts for an occasion of
 *  another size. `contiguous` records whether that grouping actually held.
 *
 *  max_ant_u mirrors the host computation in prach_rx.cpp (the beamformed stream count when
 *  enableUlRxBf is set). There is deliberately no activeOccasions filter: h_dynParam[0, nOccaProc)
 *  is precisely this slot's work, and activeOccasions is indexed by occaPrmStatIdx, a different
 *  index space.
 */
struct FusedBatchScan
{
    bool     present[PRACH_NUM_SUPPORTED_FFT_SIZES]   = {};
    uint     max_ant_u[PRACH_NUM_SUPPORTED_FFT_SIZES] = {};
    uint16_t offset[PRACH_NUM_SUPPORTED_FFT_SIZES]    = {};
    uint16_t count[PRACH_NUM_SUPPORTED_FFT_SIZES]     = {};
    bool     allSizesSupported                        = true;
    bool     contiguous                               = true;
    bool     nNcSupported                             = true;
    bool     antCountValid                            = true;
    bool     pdpFullyCovered                          = true;
};

static FusedBatchScan fused_scan_batch(const PrachInternalStaticParamPerOcca* h_staticParam,
                                       const PrachInternalDynParamPerOcca*    h_dynParam,
                                       uint16_t nOccaProc)
{
    FusedBatchScan r;
    for(uint16_t b = 0; b < nOccaProc; ++b)
    {
        const PrachInternalStaticParamPerOcca& so =
            h_dynParam ? h_staticParam[h_dynParam[b].occaPrmStatIdx] : h_staticParam[b];

        // Unfilled slots are value-initialised, so Nfft == 0 marks "not configured". Skipping is
        // right only for the create-time scan over the whole static array, where holes are expected
        // (occasions sit at occa + occaStartIdx, which the API does not require to be dense). For a
        // per-slot scan every descriptor is real work, so a batch that references an unconfigured
        // occasion must be rejected -- otherwise no front-end block is launched for it while the
        // RSSI and search kernels still run over it and dereference a null workspace pointer.
        if(so.prach_params.Nfft == 0u)
        {
            if(h_dynParam == nullptr) { continue; }
            NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                       "occasion {} references unconfigured static occasion {}",
                       b, h_dynParam[b].occaPrmStatIdx);
            r.allSizesSupported = false;
            continue;
        }

        // The beamformed stream count replaces N_ant in every kernel, but the workspace and the
        // pinned antRssi row were sized from the configured N_ant, so a larger value writes out of
        // bounds. Zero is invalid too: it leaves max_ant_u at 0, so the front-end grid is empty
        // while the RSSI and search kernels still run over the occasion.
        // PrachRx::expandParameters rejects both, but cuphyPrachReceiver and the graph
        // entry points take caller-supplied params directly, so the check belongs here too.
        uint n_ant = so.prach_params.N_ant;
        if(so.enableUlRxBf && h_dynParam)
        {
            if(h_dynParam[b].nUplinkStreams == 0 ||
               h_dynParam[b].nUplinkStreams > so.prach_params.N_ant)
            {
                NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                           "occasion {}: nUplinkStreams {} outside [1, configured N_ant {}]",
                           b, h_dynParam[b].nUplinkStreams, so.prach_params.N_ant);
                r.antCountValid = false;
            }
            n_ant = h_dynParam[b].nUplinkStreams;
        }
        const uint au = n_ant * so.prach_params.uCount;

        bool matched = false;
        for(uint32_t i = 0; i < PRACH_NUM_SUPPORTED_FFT_SIZES; ++i)
        {
            if(so.prach_params.Nfft != PRACH_SUPPORTED_FFT_SIZES[i]) { continue; }
            if(!r.present[i]) { r.present[i] = true; r.offset[i] = b; }
            else if(b != (uint16_t)(r.offset[i] + r.count[i])) { r.contiguous = false; }
            ++r.count[i];
            if(au > r.max_ant_u[i]) { r.max_ant_u[i] = au; }

            // The kernel indexes the shared magnitude buffer with the runtime N_nc
            // (mag[(localFft + nc)*FftSize + ...]) and steps localFft by it, so this is the value
            // that matters -- the static_asserts elsewhere only constrain the compile-time
            // constant. Fitting a sibling group inside one block's FPB transforms is necessary but
            // NOT sufficient: grid.x is ceil(max_ant_u/FPB) with no N_nc factor, so N_nc > 1 also
            // under-launches by that factor, leaving most (antenna, root) pairs uncomputed while
            // validation reports success. Until grid.x is scaled, only 1 is supported.
            // Stage 2 stages per-antenna power in __shared__ float[MAX_N_ANTENNAS_SUPPORTED] and
            // publishes into a pinned row of that width; nothing in validateStaticParams bounds
            // N_ant, and the assert that used to carry this went with prach_compute_rssi.
            if(so.prach_params.N_ant > MAX_N_ANTENNAS_SUPPORTED)
            {
                NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                           "occasion {}: N_ant {} exceeds MAX_N_ANTENNAS_SUPPORTED {}",
                           b, so.prach_params.N_ant, (uint32_t)MAX_N_ANTENNAS_SUPPORTED);
                r.antCountValid = false;
            }

            // The front-end writes d_pdp only for the preambles the configured roots cover
            // (uCount * NzonePerU), but prach_search_pdp reads all CUPHY_PRACH_RX_NUM_PREAMBLE of
            // them, and memsetRssi no longer exists to leave the tail zeroed. A short uCount would
            // therefore threshold uninitialised device memory into phantom detections.
            {
                const uint32_t n_cs     = so.prach_params.N_CS;
                const uint32_t zonePerU = (n_cs == 0u) ? 1u : (so.prach_params.L_RA / n_cs);
                if(zonePerU == 0u ||
                   (uint64_t)so.prach_params.uCount * zonePerU < (uint64_t)CUPHY_PRACH_RX_NUM_PREAMBLE)
                {
                    NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                               "occasion {}: uCount {} x {} zones per root covers {} of {} preambles; "
                               "the remainder of d_pdp would be read uninitialised",
                               b, so.prach_params.uCount, zonePerU,
                               so.prach_params.uCount * zonePerU,
                               (uint32_t)CUPHY_PRACH_RX_NUM_PREAMBLE);
                    r.pdpFullyCovered = false;
                }
            }

            const uint32_t n_nc = so.prach_params.N_nc;
            if(n_nc != 1u)
            {
                NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                           "fused frontend: N_nc {} on occasion {} is unsupported; grid.x does not "
                           "scale with N_nc, so only 1 is handled", n_nc, b);
                r.nNcSupported = false;
            }
            matched = true;
            break;
        }
        if(!matched)
        {
            NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                       "fused frontend: unsupported Nfft {} on occasion {}", so.prach_params.Nfft, b);
            r.allSizesSupported = false;
        }
    }
    return r;
}

/** @brief: The single definition of the fused kernel's launch geometry for one (FftSize, Arch).
 *  Both the stream launch and the graph node are built from this, so they cannot drift apart.
 */
template<typename Tcomplex, typename Tscalar, unsigned int FftSize, unsigned int Arch>
static void fused_frontend_node_cfg(void** func, dim3& block, size_t& smem, unsigned int& fpb)
{
    constexpr unsigned int EPT = prach_fused_ept<FftSize>();
    constexpr unsigned int FPB = prach_fused_fpb<FftSize>();
    using FFT = PrachFusedFFT<Tscalar, FftSize, Arch>;
    // Dynamic shared = cuFFTDx workspace + the magnitude buffer. Staying inside the 48 KiB default
    // budget means no launch site needs cudaFuncSetAttribute(MaxDynamicSharedMemorySize).
    // Current use is 12 KiB for both sizes, so a retune has room -- but one that crosses 48 KiB must
    // add the opt-in call to launch_fused_frontend_size() and to the graph-node setup.
    static_assert(FFT::shared_memory_size + FPB * FftSize * sizeof(Tscalar) <= 48u * 1024u,
                  "fused front-end: EPT/FPB exceeds the 48 KiB default dynamic shared memory "
                  "budget; see the note above before raising this");
    // The zone reduction strides warps over preambles with warpsPerBlock = blockDim/32, and the
    // shuffles assume full warps. A block smaller than one warp makes that stride zero -- the
    // preamble loop then never advances and the kernel hangs. EPT=16/FPB=1 and EPT=32/FPB=1 at
    // Nfft=256 both land there, and both hung a tuning sweep before this assert existed.
    static_assert(((FftSize / EPT) * FPB) % WARP_SIZE == 0u,
                  "fused front-end: EPT/FPB must give a block that is a whole number of warps");

    *func = (void*)prach_fused_frontend<Tcomplex, Tscalar, FftSize, Arch>;
    block = FFT::block_dim;
    smem  = FFT::shared_memory_size + FPB * FftSize * sizeof(Tscalar);
    fpb   = FPB;
}

template<typename Tcomplex, typename Tscalar, unsigned int FftSize>
static bool fused_frontend_node_cfg_arch(uint arch, void** func, dim3& block, size_t& smem, unsigned int& fpb)
{
    switch(arch)
    {
        case  800: fused_frontend_node_cfg<Tcomplex, Tscalar, FftSize,  800>(func, block, smem, fpb); return true;
        case  860: fused_frontend_node_cfg<Tcomplex, Tscalar, FftSize,  860>(func, block, smem, fpb); return true;
        case  870: fused_frontend_node_cfg<Tcomplex, Tscalar, FftSize,  870>(func, block, smem, fpb); return true;
        case  890: fused_frontend_node_cfg<Tcomplex, Tscalar, FftSize,  890>(func, block, smem, fpb); return true;
        case  900: fused_frontend_node_cfg<Tcomplex, Tscalar, FftSize,  900>(func, block, smem, fpb); return true;
        case 1000: fused_frontend_node_cfg<Tcomplex, Tscalar, FftSize, 1000>(func, block, smem, fpb); return true;
        case 1200: fused_frontend_node_cfg<Tcomplex, Tscalar, FftSize, 1200>(func, block, smem, fpb); return true;
        case 1210: fused_frontend_node_cfg<Tcomplex, Tscalar, FftSize, 1210>(func, block, smem, fpb); return true;
        default:   return false;
    }
}

/** @brief: runtime transform size -> the matching instantiation. The one place that maps a value
 *  from PRACH_SUPPORTED_FFT_SIZES onto a template argument; adding a size means adding a line here.
 */
template<typename Tcomplex, typename Tscalar>
static bool fused_frontend_node_cfg_dispatch(uint fftSize, uint arch, void** func, dim3& block,
                                             size_t& smem, unsigned int& fpb)
{
    if(fftSize ==  256u) { return fused_frontend_node_cfg_arch<Tcomplex, Tscalar,  256>(arch, func, block, smem, fpb); }
    if(fftSize == 1024u) { return fused_frontend_node_cfg_arch<Tcomplex, Tscalar, 1024>(arch, func, block, smem, fpb); }
    return false;
}

/** @brief: stream-path launch for one transform size, using the geometry above. */
template<typename Tcomplex, typename Tscalar>
static cuphyStatus_t launch_fused_frontend_size(const PrachInternalDynParamPerOcca* d_dynParam,
                                                const PrachDeviceInternalStaticParamPerOcca* d_staticParam,
                                                uint fftSize, uint16_t nOccaProc, uint max_ant_u,
                                                int max_zoneSizeExt, uint cudaDeviceArch, cudaStream_t strm)
{
    void*        func  = nullptr;
    dim3         block;
    size_t       smem  = 0;
    unsigned int fpb   = 1;
    if(!fused_frontend_node_cfg_dispatch<Tcomplex, Tscalar>(fftSize, cudaDeviceArch, &func, block, smem, fpb))
    {
        NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                   "fused frontend: no configuration for Nfft {} on arch {}", fftSize, cudaDeviceArch);
        return CUPHY_STATUS_ARCH_MISMATCH;
    }
    dim3  grid((max_ant_u + fpb - 1) / fpb, nOccaProc);
    void* args[5] = {(void*)&d_dynParam, (void*)&d_staticParam, (void*)&max_ant_u,
                     (void*)&nOccaProc, (void*)&max_zoneSizeExt};
    CUfunction cuFunc = nullptr;
    CUDA_CHECK_EXCEPTION(cudaGetFuncBySymbol(&cuFunc, func));
    CU_CHECK_EXCEPTION(cuLaunchKernel(cuFunc,
                                      grid.x, grid.y, grid.z,
                                      block.x, block.y, block.z,
                                      static_cast<unsigned int>(smem), strm, args, nullptr));
    return CUPHY_STATUS_SUCCESS;
}

template<typename Tcomplex, typename Tscalar>
static cuphyStatus_t launch_fused_frontend(const PrachInternalDynParamPerOcca* d_dynParam,
                                           const PrachDeviceInternalStaticParamPerOcca* d_staticParam,
                                           const PrachInternalStaticParamPerOcca* h_staticParam,
                                           const PrachInternalDynParamPerOcca*    h_dynParam,
                                           uint16_t nOccaProc,
                                           int max_zoneSizeExt, uint cudaDeviceArch, cudaStream_t strm)
{
    const FusedBatchScan scan = fused_scan_batch(h_staticParam, h_dynParam, nOccaProc);
    if(!scan.allSizesSupported || !scan.nNcSupported) { return CUPHY_STATUS_UNSUPPORTED_CONFIG; }
    if(!scan.antCountValid || !scan.pdpFullyCovered) { return CUPHY_STATUS_INVALID_ARGUMENT; }
    if(!scan.contiguous)
    {
        NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                   "fused frontend: occasions are not grouped by Nfft (see expandParameters)");
        return CUPHY_STATUS_INTERNAL_ERROR;
    }

    // One launch per size present, over that size's own run of occasions. grid.y is the run length
    // and the base pointer is offset to its start, so no block is started for another size.
    for(uint32_t i = 0; i < PRACH_NUM_SUPPORTED_FFT_SIZES; ++i)
    {
        if(!scan.present[i]) { continue; }
        const cuphyStatus_t st = launch_fused_frontend_size<Tcomplex, Tscalar>(
            d_dynParam + scan.offset[i], d_staticParam, PRACH_SUPPORTED_FFT_SIZES[i],
            scan.count[i], scan.max_ant_u[i], max_zoneSizeExt, cudaDeviceArch, strm);
        if(st != CUPHY_STATUS_SUCCESS) { return st; }
    }
    return CUPHY_STATUS_SUCCESS;
}

 /** @brief: Estimate noise power and detect preambles based on threshold.
 */
 template<typename Tscalar>




 __global__ void prach_search_pdp(const PrachInternalDynParamPerOcca* d_dynParam,
                                const PrachDeviceInternalStaticParamPerOcca* d_staticParam,
                                uint32_t * __restrict__  num_detectedPrmb_addr_arr,
                                uint32_t * __restrict__  prmbIndex_estimates_addr_arr,
                                float * __restrict__ prmbDelay_estimates_addr_arr,
                                float * __restrict__ prmbPower_estimates_addr_arr,
                                float * __restrict__ interference_addr_arr,
                                float * __restrict__ ant_rssi_addr_arr,
                                float * __restrict__ rssi_addr_arr) {
    uint batchIndex = blockIdx.x;

    uint16_t occaPrmStaticIdx = d_dynParam[batchIndex].occaPrmStatIdx;
    uint16_t occaPrmDynIdx = d_dynParam[batchIndex].occaPrmDynIdx;

    const PrachDeviceInternalStaticParamPerOcca& staticOccaParam = d_staticParam[occaPrmStaticIdx];
    const PrachParams* prach_params = &(staticOccaParam.prach_params);

    int N_ant = prach_params->N_ant;
    const int N_ant_unadj = N_ant;   // fixes the workspace layout and the pinned publish range
    const int Nfft = prach_params->Nfft;
    const int pdp_elements = N_ant * CUPHY_PRACH_RX_NUM_PREAMBLE;
    
    if(staticOccaParam.enableUlRxBf)
    {
        N_ant = d_dynParam[batchIndex].nUplinkStreams;
    }
       
    prach_pdp_t<Tscalar> * d_pdp = (prach_pdp_t<Tscalar> *)staticOccaParam.prach_workspace_buffer;
    prach_det_t<Tscalar> * d_det = (prach_det_t<Tscalar> *)(d_pdp + pdp_elements);
    float* d_ant_rssi = (float*)(d_det + 1); 
    // Indexed by the configured antenna count, matching prachWorkspaceBytes(): using the
    // enableUlRxBf-adjusted count would alias d_ant_rssi[nUplinkStreams], a slot RSSI stage 2 also
    // writes, and leave the reserved d_rssiLin word unused.
    float* d_rssiLin = d_ant_rssi + N_ant_unadj;

    uint32_t* num_detectedPrmb_addr = num_detectedPrmb_addr_arr + occaPrmDynIdx;
    uint32_t* prmbIndex_estimates_addr = prmbIndex_estimates_addr_arr + occaPrmDynIdx * CUPHY_PRACH_RX_NUM_PREAMBLE;
    float* prmbDelay_estimates_addr = prmbDelay_estimates_addr_arr + occaPrmDynIdx * CUPHY_PRACH_RX_NUM_PREAMBLE;
    float* prmbPower_estimates_addr = prmbPower_estimates_addr_arr + occaPrmDynIdx * CUPHY_PRACH_RX_NUM_PREAMBLE;

    float* interference_addr = interference_addr_arr + occaPrmDynIdx;
      
    // ---- RSSI stage 2: sum the partials, publish per-antenna and aggregate --------------------
    // Fixed summation order throughout, so antRssi/rssi are bit-reproducible. One thread per
    // antenna; blockDim.x is CUPHY_PRACH_RX_NUM_PREAMBLE (64) == MAX_N_ANTENNAS_SUPPORTED, so this
    // covers the full antenna range rather than the single warp the old kernel was limited to.
    {
        const int    N_rep_r = prach_params->N_rep;
        const int    L_RA_r  = prach_params->L_RA;
        const int    L_ORAN  = ((L_RA_r == 139) ? 144 : 864) * N_rep_r;
        float*       pinned_ant_rssi = ant_rssi_addr_arr + occaPrmDynIdx * MAX_N_ANTENNAS_SUPPORTED;

        __shared__ float sh_lin[MAX_N_ANTENNAS_SUPPORTED];

        for(int a = threadIdx.x; a < N_ant_unadj; a += blockDim.x)
        {
            // stage 1 left the complete per-antenna linear sum here
            const float lin = (a < N_ant) ? d_ant_rssi[a] : 0.0f;
            sh_lin[a] = lin;
            // Antennas beyond the beamformed stream count published 0 before (memset, never
            // converted); keep that.
            const float db = (a >= N_ant)   ? 0.0f
                           : (lin == 0.0f)  ? -100.0f
                                            : 10.0f * log10(lin / (float)L_ORAN);
            d_ant_rssi[a]      = db;
            pinned_ant_rssi[a] = db;
        }
        __syncthreads();

        if(threadIdx.x == 0)
        {
            float tot = 0.0f;
            for(int a = 0; a < N_ant; ++a) { tot += sh_lin[a]; }
            if(tot == 0.0f)
            {
                rssi_addr_arr[occaPrmDynIdx] = -100.0f;
                *d_rssiLin                   = 0.0f;
            }
            else
            {
                const float m = tot / ((float)L_ORAN * (float)N_ant);
                rssi_addr_arr[occaPrmDynIdx] = 10.0f * log10(m);
                *d_rssiLin                   = m;
            }
        }
        __syncthreads();   // *d_rssiLin feeds thr2_min below
    }

    const int delta_f_RA = prach_params->delta_f_RA;
    int detIdx = 0, prmbIdx = threadIdx.x;

    Tscalar thr0 = d_dynParam[batchIndex].thr0;

    __shared__ Tscalar np1, thr1, np2, thr2;
    __shared__ int shared_detIdx;
    __shared__ struct  local_pdp_t
                        {
                            Tscalar power;
                            int cnt;
                        } local_pdp [CUPHY_PRACH_RX_NUM_PREAMBLE];

    if (prmbIdx == 0) {
        shared_detIdx = 0;
    }

    // average pdp over antennas
    if (threadIdx.x < CUPHY_PRACH_RX_NUM_PREAMBLE) {        
        int maxLoc = d_pdp[prmbIdx].loc;
        Tscalar maxVal = d_pdp[prmbIdx].max;
        for (int antIdx = 1; antIdx < N_ant; antIdx ++) {
            int global_index = antIdx * CUPHY_PRACH_RX_NUM_PREAMBLE + prmbIdx;
            d_pdp[prmbIdx].power = d_pdp[prmbIdx].power + d_pdp[global_index].power;
            d_pdp[prmbIdx].max = d_pdp[prmbIdx].max + d_pdp[global_index].max;
            if (((Tscalar) d_pdp[global_index].max) > maxVal) {
                maxVal = d_pdp[global_index].max;
                maxLoc = d_pdp[global_index].loc;
            }                                 
        }
        d_pdp[prmbIdx].power = d_pdp[prmbIdx].power/((Tscalar) N_ant);
        d_pdp[prmbIdx].max = d_pdp[prmbIdx].max/((Tscalar) N_ant);
        d_pdp[prmbIdx].loc = maxLoc;            
        local_pdp[prmbIdx].power = d_pdp[prmbIdx].power; 
        local_pdp[prmbIdx].cnt = 1;        
    }
    __syncthreads();

    // calculate the sum of power over all preamble indices
    for (unsigned int s=CUPHY_PRACH_RX_NUM_PREAMBLE/2; s>0; s>>=1) {
        // Overrunning array 
        if (prmbIdx < s && (prmbIdx + s) < CUPHY_PRACH_RX_NUM_PREAMBLE) {
            local_pdp[prmbIdx].power = local_pdp[prmbIdx].power + local_pdp[prmbIdx + s].power;
            local_pdp[prmbIdx].cnt = local_pdp[prmbIdx].cnt + local_pdp[prmbIdx + s].cnt;
        }
        __syncthreads();
    }

    // calculate the average power and update threshold "thr1"
    if (prmbIdx == 0) {
        np1 = ((Tscalar) local_pdp[0].power)/((Tscalar) local_pdp[0].cnt);
        thr1 = thr0*np1;
    }    
    __syncthreads();

    // find the preamble indices with peak < thr1 (as noise)and record their power
    if (((Tscalar) d_pdp[prmbIdx].max) < thr1) {
        local_pdp[prmbIdx].power = d_pdp[prmbIdx].power;
        local_pdp[prmbIdx].cnt = 1; 
    }
    else
    {
        local_pdp[prmbIdx].power = 0;
        local_pdp[prmbIdx].cnt = 0;
    }   
    __syncthreads();

    // calculate sum of noise power
    for (unsigned int s=CUPHY_PRACH_RX_NUM_PREAMBLE/2; s>0; s>>=1) {
        if (prmbIdx < s) {
            local_pdp[prmbIdx].power = local_pdp[prmbIdx].power + local_pdp[prmbIdx + s].power;
            local_pdp[prmbIdx].cnt = local_pdp[prmbIdx].cnt + local_pdp[prmbIdx + s].cnt;
        }
        __syncthreads();
    }

    // calculate the average noise power and update threshold thr2
    if (prmbIdx == 0) {
        np2 = ((Tscalar) local_pdp[0].power)/((Tscalar)local_pdp[0].cnt);
        if(np2 == (Tscalar)0 || np1 == (Tscalar)0)
        {
            *interference_addr = -100;
        }
        else
        {
            *interference_addr = 10*log10((float)np2);
        }

        Tscalar thr2_min = (*d_rssiLin >= 1 ?  1 : *d_rssiLin) * 1e-2;
        if (((Tscalar) np2*thr0) > thr2_min) 
            thr2 = np2*thr0;
        else
            thr2 = thr2_min;
    }
    __syncthreads();
  
    // find the preamble indices with peak > thr2  (as detected)
    if (((Tscalar) d_pdp[prmbIdx].max) > ((Tscalar) thr2)) {       
        detIdx = atomicAdd(&shared_detIdx, 1);        
        //TBD: may change d_det from struct of array to array of struct to make memory access faster
        d_det->power[detIdx] = d_pdp[prmbIdx].max;
        d_det->prmbIdx[detIdx] = prmbIdx;
        d_det->loc[detIdx] = (d_pdp[prmbIdx].loc > 0)?d_pdp[prmbIdx].loc:0;                                       
    }    
    __syncthreads();

    // pass the dection results 
    if (prmbIdx == 0) {                              
        d_det->Ndet = shared_detIdx;
        * num_detectedPrmb_addr = d_det->Ndet;        
        for (int i = 0; i < d_det->Ndet; i++) {
            prmbIndex_estimates_addr[i] = (uint32_t) d_det->prmbIdx[i];
            prmbDelay_estimates_addr[i] = ((Tscalar) d_det->loc[i])/(((Tscalar) Nfft)*((Tscalar) delta_f_RA));  
            prmbPower_estimates_addr[i] = (Tscalar) d_det->power[i];    
        }
    }   
    __syncthreads();
 }

/** @brief: Stage 1 of the RSSI reduction: one CTA per (antenna, occasion).
 *
 *  The CTA strides over that antenna's entire span and reduces it in-block, so the reduction is
 *  single stage and reproducible.
 *
 *  This runs concurrently with the fused front-end and is several times shorter, so as long as it
 *  finishes before the fused front-end, it does not increase the end-to-end latency and it has a
 *  smaller resource footprint.
 *
 *  grid = (maxAntenna, nOccaProc)
 */
 template<typename Tscalar>
 __global__ __launch_bounds__(PRACH_RSSI_BLOCK)
 void prach_rssi_per_antenna(const PrachInternalDynParamPerOcca* d_dynParam,
                             const PrachDeviceInternalStaticParamPerOcca* d_staticParam)
 {
    const uint batchIndex = blockIdx.y;

    const uint16_t occaPrmStaticIdx = d_dynParam[batchIndex].occaPrmStatIdx;
    const PrachDeviceInternalStaticParamPerOcca& staticOccaParam = d_staticParam[occaPrmStaticIdx];
    const PrachParams* prach_params = &(staticOccaParam.prach_params);

    // N_ant_unadj fixes the workspace layout (matching the host sizing); N_ant is the count that
    // actually carries data, which is the beamformed stream count when enableUlRxBf is set.
    const int N_ant_unadj = prach_params->N_ant;
    int       N_ant       = N_ant_unadj;
    if(staticOccaParam.enableUlRxBf)
    {
        N_ant = d_dynParam[batchIndex].nUplinkStreams;
    }

    const int antIdx = (int)blockIdx.x;
    if(antIdx >= N_ant) { return; }   // grid is sized for the widest occasion in the batch

    const int N_rep  = prach_params->N_rep;
    const int L_RA   = prach_params->L_RA;
    const int L_ORAN = ((L_RA == 139) ? 144 : 864) * N_rep;

    const int pdp_elements = N_ant_unadj * CUPHY_PRACH_RX_NUM_PREAMBLE;
    prach_pdp_t<Tscalar> * d_pdp = (prach_pdp_t<Tscalar> *)staticOccaParam.prach_workspace_buffer;
    prach_det_t<Tscalar> * d_det = (prach_det_t<Tscalar> *)(d_pdp + pdp_elements);
    float* d_ant_rssi = (float*)(d_det + 1);

    const __half2* d_prach_rx = d_dynParam[batchIndex].dataRx + (size_t)antIdx * L_ORAN;

    float v = 0.0f;
    for(int i = (int)threadIdx.x; i < L_ORAN; i += (int)PRACH_RSSI_BLOCK)
    {
        __half2 rx = d_prach_rx[i];
        v += (float)rx.x * (float)rx.x + (float)rx.y * (float)rx.y;
    }

    // Fixed-order reduction: shuffle tree within each warp, then a serial sum of the warp results.
    constexpr unsigned int WARPS_PER_BLOCK = PRACH_RSSI_BLOCK / WARP_SIZE;

    cg::thread_block cta = cg::this_thread_block();
    cg::thread_block_tile<WARP_SIZE> tile = cg::tiled_partition<WARP_SIZE>(cta);
    v = cg::reduce(tile, v, cg::plus<float>());

    __shared__ float sh_warp[WARPS_PER_BLOCK];
    if(tile.thread_rank() == 0) { sh_warp[threadIdx.x / WARP_SIZE] = v; }
    cta.sync();

    if(threadIdx.x == 0)
    {
        float s = 0.0f;
        for(int w = 0; w < (int)WARPS_PER_BLOCK; ++w) { s += sh_warp[w]; }
        d_ant_rssi[antIdx] = s;   // linear; stage 2 converts to dB and aggregates
    }
 }




template<typename Tcomplex, typename Tscalar>
cuphyStatus_t launch_templated_prach_receiver_kernels(const PrachInternalDynParamPerOcca* d_dynParam,
                                            const PrachDeviceInternalStaticParamPerOcca* d_staticParam,
                                            const PrachInternalDynParamPerOcca* h_dynParam,
                                            const PrachInternalStaticParamPerOcca* h_staticParam,
                                            uint32_t* num_detectedPrmb_addr,
                                            uint32_t* prmbIndex_estimates_addr,
                                            float* prmbDelay_estimates_addr,
                                            float* prmbPower_estimates_addr,
                                            float* ant_rssi_addr,
                                            float* rssi_addr,
                                            float* interference_addr,
                                            uint16_t nOccaProc,
                                            uint16_t maxAntenna,
                                            int max_zoneSizeExt,
                                            uint cudaDeviceArch,
                                            cudaStream_t strm) {

    if(nOccaProc == 0)
    {
        NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT, "PRACH receiver requires at least one occasion");
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    // Validate the batch before launching anything: the RSSI stage would otherwise be in flight by
    // the time launch_fused_frontend rejects it, and an out-of-range nUplinkStreams writes past the
    // workspace. Cheap -- one host-side pass over nOccaProc descriptors.
    {
        const FusedBatchScan pre = fused_scan_batch(h_staticParam, h_dynParam, nOccaProc);
        if(!pre.allSizesSupported || !pre.nNcSupported) { return CUPHY_STATUS_UNSUPPORTED_CONFIG; }
        if(!pre.antCountValid || !pre.pdpFullyCovered) { return CUPHY_STATUS_INVALID_ARGUMENT; }
        if(!pre.contiguous)
        {
            NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                       "fused frontend: occasions are not grouped by Nfft (see expandParameters)");
            return CUPHY_STATUS_INTERNAL_ERROR;
        }
    }

    // RSSI stage 1: one CTA per (antenna, occasion). Stage 2 runs inside prach_search_pdp.
    {
        CUfunction cuFunc = nullptr;
        CUDA_CHECK_EXCEPTION(cudaGetFuncBySymbol(&cuFunc,
                                                 (const void*)prach_rssi_per_antenna<Tscalar>));
        void* args[2] = {(void*)&d_dynParam, (void*)&d_staticParam};
        CU_CHECK_EXCEPTION(cuLaunchKernel(cuFunc,
                                          maxAntenna, nOccaProc, 1,
                                          PRACH_RSSI_BLOCK, 1, 1,
                                          0, strm, args, nullptr));
    }

    // Fused front-end: correlation + inverse FFT + |.|^2 + zone reduction in one kernel. The FFT
    // region never reaches global memory. This is the only PRACH front-end path.
    {
        cuphyStatus_t fstatus = launch_fused_frontend<Tcomplex, Tscalar>(
            d_dynParam, d_staticParam, h_staticParam, h_dynParam, nOccaProc,
            max_zoneSizeExt, cudaDeviceArch, strm);
        if(fstatus != CUPHY_STATUS_SUCCESS) { return fstatus; }
    }

    dim3 search_pdp_block_dim(CUPHY_PRACH_RX_NUM_PREAMBLE);
    dim3 search_pdp_grid_dim(nOccaProc);
    {
        CUfunction cuFunc = nullptr;
        CUDA_CHECK_EXCEPTION(cudaGetFuncBySymbol(&cuFunc, (const void*)prach_search_pdp<Tscalar>));
        void* args[9] = {(void*)&d_dynParam, (void*)&d_staticParam,
                         (void*)&num_detectedPrmb_addr,
                         (void*)&prmbIndex_estimates_addr,
                         (void*)&prmbDelay_estimates_addr,
                         (void*)&prmbPower_estimates_addr,
                         (void*)&interference_addr,
                         (void*)&ant_rssi_addr,
                         (void*)&rssi_addr};
        CU_CHECK_EXCEPTION(cuLaunchKernel(cuFunc,
                                          search_pdp_grid_dim.x, search_pdp_grid_dim.y, search_pdp_grid_dim.z,
                                          search_pdp_block_dim.x, search_pdp_block_dim.y, search_pdp_block_dim.z,
                                          0, strm, args, nullptr));
    }

    cudaError_t cuda_error = cudaGetLastError();
    if (cudaSuccess != cuda_error) {
        NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT, "CUDA Error: {}", cudaGetErrorString(cuda_error));
        return CUPHY_STATUS_INTERNAL_ERROR;
    }

    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t cuphyPrachCreateGraph(cudaGraph_t* graph, cudaGraphExec_t* graphInstance, std::vector<cudaGraphNode_t>& nodes,  cudaStream_t strm,
                                    const PrachInternalDynParamPerOcca* d_dynParam,
                                    const PrachDeviceInternalStaticParamPerOcca* d_staticParam,
                                    const PrachInternalStaticParamPerOcca* h_staticParam,
                                    uint32_t* num_detectedPrmb_addr,
                                    uint32_t* prmbIndex_estimates_addr,
                                    float* prmbDelay_estimates_addr,
                                    float* prmbPower_estimates_addr,
                                    float* ant_rssi_addr,
                                    float* rssi_addr,
                                    float* interference_addr,
                                    uint16_t nTotCellOcca,
                                    uint16_t nMaxOccasions,
                                    uint16_t maxAntenna,
                                    int max_zoneSizeExt,
                                    std::vector<char>& activeOccasions,
                                    uint cudaDeviceArch)
{
    using Tcomplex  = cuFloatComplex;      // fp32 compute type
    using Tscalar = float;
    void* fusedKernelArgs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};

    if (!max_zoneSizeExt) {
        NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT, "CUPHY_ERROR: {} ({}) max_zoneSizeExt is zero", __FILE__,
                   __LINE__);
        throw cuphy::cuphy_exception(CUPHY_STATUS_INVALID_ARGUMENT);
    }

    CUDA_CHECK_EXCEPTION(cudaGraphCreate(graph, 0));

    {
        cudaKernelNodeParams kernelNodeParams = {0};
        void *kernelArgs[2] = {(void *)&d_dynParam, (void *)&d_staticParam};

        kernelNodeParams.func = (void *)prach_rssi_per_antenna<Tscalar>;
        kernelNodeParams.gridDim = dim3(maxAntenna, nTotCellOcca, 1);
        kernelNodeParams.blockDim = dim3(PRACH_RSSI_BLOCK, 1, 1);
        kernelNodeParams.sharedMemBytes = 0;
        kernelNodeParams.kernelParams = (void **)kernelArgs;
        kernelNodeParams.extra = NULL;

        CUDA_CHECK_EXCEPTION(
        cudaGraphAddKernelNode(&nodes[GraphNodeType::RssiPerAntennaNode], *graph, nullptr,
                                0, &kernelNodeParams));
    }


    // One fused front-end node per supported transform size: FusedFrontendNode + i handles
    // PRACH_SUPPORTED_FFT_SIZES[i]. A cell's preamble format fixes its Nfft, and cells with
    // different formats can share a slot, so a single node cannot cover the batch. The kernel
    // filters on Nfft, so a node whose size is absent from the batch simply does nothing; the
    // update path shrinks it to a 1x1 grid.
    // Preamble format -- and therefore Nfft -- comes from each cell's static configuration, so the
    // set of sizes that can ever occur is fixed for the lifetime of this object. Create a node only
    // for a size that is actually configured: an unused node is not free even when disabled (its
    // dependency edge into SearchPDP measured ~24% of pipeline time on a single-format batch).
    // Scan the whole static array, not just [0, nTotCellOcca): occasions sit at
    // occa + occaStartIdx and need not be dense, and an occasion inactive now can become active
    // later, so the node set must cover every size that is configured anywhere.
    const FusedBatchScan cfgScan = fused_scan_batch(h_staticParam, nullptr, nMaxOccasions);
    if(!cfgScan.allSizesSupported || !cfgScan.nNcSupported) { return CUPHY_STATUS_UNSUPPORTED_CONFIG; }
    if(!cfgScan.antCountValid || !cfgScan.pdpFullyCovered) { return CUPHY_STATUS_INVALID_ARGUMENT; }
    uint fusedCfgAntU[PRACH_NUM_SUPPORTED_FFT_SIZES] = {};

    for(uint32_t i = 0; i < PRACH_NUM_SUPPORTED_FFT_SIZES; ++i)
    {
        // A size that is not configured can never appear later, so leave the node empty; the update
        // path skips null nodes.
        if(!cfgScan.present[i]) { nodes[GraphNodeType::FusedFrontendNode + i] = nullptr; continue; }

        const uint32_t fftSize = PRACH_SUPPORTED_FFT_SIZES[i];
        void*  ffunc = nullptr;
        dim3   fblock;
        size_t fsmem = 0;
        unsigned int ffpb = 1;
        if(!fused_frontend_node_cfg_dispatch<Tcomplex, Tscalar>(fftSize, cudaDeviceArch,
                                                                &ffunc, fblock, fsmem, ffpb))
        {
            NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                       "fused frontend: no configuration for Nfft {} on arch {}", fftSize, cudaDeviceArch);
            return CUPHY_STATUS_UNSUPPORTED_CONFIG;
        }
        // Initial geometry from the static configuration; the update path refreshes it per slot.
        fusedCfgAntU[i]    = cfgScan.max_ant_u[i];
        fusedKernelArgs[0] = (void*)&d_dynParam;
        fusedKernelArgs[1] = (void*)&d_staticParam;
        fusedKernelArgs[2] = (void*)&fusedCfgAntU[i];
        fusedKernelArgs[3] = (void*)&nMaxOccasions;
        fusedKernelArgs[4] = (void*)&max_zoneSizeExt;

        cudaKernelNodeParams kernelNodeParams = {0};
        kernelNodeParams.func           = ffunc;
        kernelNodeParams.gridDim        = dim3((fusedCfgAntU[i] + ffpb - 1) / ffpb, nMaxOccasions);
        kernelNodeParams.blockDim       = fblock;
        kernelNodeParams.sharedMemBytes = (unsigned int)fsmem;
        kernelNodeParams.kernelParams   = (void**)fusedKernelArgs;
        kernelNodeParams.extra          = NULL;

        CUDA_CHECK_EXCEPTION(
        cudaGraphAddKernelNode(&nodes[GraphNodeType::FusedFrontendNode + i], *graph, nullptr,
                                0, &kernelNodeParams));
    }


    {
        cudaKernelNodeParams kernelNodeParams = {0};
        void *kernelArgs[9] = {(void *)&d_dynParam, &d_staticParam,
                            &num_detectedPrmb_addr, &prmbIndex_estimates_addr, &prmbDelay_estimates_addr,
                            &prmbPower_estimates_addr, &interference_addr,
                            (void *)&ant_rssi_addr, (void *)&rssi_addr};

        kernelNodeParams.func = (void *)prach_search_pdp<Tscalar>;
        // Update: nMaxOccasions -> nOccaProc
        kernelNodeParams.gridDim = dim3(nMaxOccasions);
        kernelNodeParams.blockDim =dim3(CUPHY_PRACH_RX_NUM_PREAMBLE);
        kernelNodeParams.sharedMemBytes = 0;
        kernelNodeParams.kernelParams = (void **)kernelArgs;
        kernelNodeParams.extra = NULL;

        // The fused front-end nodes produce d_pdp, so SearchPDP waits on all of them plus the
        // RSSI stage-1 partials it reduces. There is no separate PDP node.
        cudaGraphNode_t searchDependencies[1 + PRACH_NUM_SUPPORTED_FFT_SIZES];
        size_t          nSearchDeps = 0;
        searchDependencies[nSearchDeps++] = nodes[GraphNodeType::RssiPerAntennaNode];
        for(uint32_t i = 0; i < PRACH_NUM_SUPPORTED_FFT_SIZES; ++i)
        {
            if(nodes[GraphNodeType::FusedFrontendNode + i] != nullptr)
            {
                searchDependencies[nSearchDeps++] = nodes[GraphNodeType::FusedFrontendNode + i];
            }
        }
        CUDA_CHECK_EXCEPTION(
        cudaGraphAddKernelNode(&nodes[GraphNodeType::SearchPDPNode], *graph, searchDependencies,
                                nSearchDeps, &kernelNodeParams));
    }

    CUDA_CHECK_EXCEPTION(cudaGraphInstantiate(graphInstance, *graph, NULL, NULL, 0));

    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t cuphyPrachUpdateGraph(cudaGraphExec_t graphInstance, std::vector<cudaGraphNode_t>& nodes,
                                    const PrachInternalDynParamPerOcca* d_dynParam,
                                    const PrachDeviceInternalStaticParamPerOcca* d_staticParam,
                                    const PrachInternalDynParamPerOcca* h_dynParam,
                                    const PrachInternalStaticParamPerOcca* h_staticParam,
                                    uint32_t* num_detectedPrmb_addr,
                                    uint32_t* prmbIndex_estimates_addr,
                                    float* prmbDelay_estimates_addr,
                                    float* prmbPower_estimates_addr,
                                    float* ant_rssi_addr,
                                    float* rssi_addr,
                                    float* interference_addr,
                                    uint32_t*& prev_num_detectedPrmb_addr,
                                    uint32_t*& prev_prmbIndex_estimates_addr,
                                    float*& prev_prmbDelay_estimates_addr,
                                    float*& prev_prmbPower_estimates_addr,
                                    float*& prev_ant_rssi_addr,
                                    float*& prev_rssi_addr,
                                    float*& prev_interference_addr,
                                    uint16_t nTotCellOcca,
                                    uint16_t& nPrevOccaProc,
                                    uint16_t nOccaProc,
                                    uint16_t maxAntenna,
                                    int max_zoneSizeExt,
                                    std::vector<char>& activeOccasions,
                                    std::vector<char>& prevActiveOccasions,
                                    uint cudaDeviceArch)
{
    using Tcomplex  = cuFloatComplex;      // fp32 compute type
    using Tscalar = float;
    void* fusedKernelArgs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};

    // During graph creation, we created one FFT node for each FFT size, even if there are no
    // corresponding occasions. If the active occasion set has changed, then we need to update the
    // kernel parameters for at least one FFT node. We only update kernel parameters rather than
    // disable nodes in the case that we have no FFTs of a given size. The FFT kernel in that
    // case will check its block index against the number of FFTs (0) and early-exit.
    for(int i = 0; i < nOccaProc; ++i)
    {
        uint16_t occaPrmStaticIdx = h_dynParam[i].occaPrmStatIdx;
        if(activeOccasions[occaPrmStaticIdx] == prevActiveOccasions[occaPrmStaticIdx]) {
            continue;
        }
        prevActiveOccasions[occaPrmStaticIdx] = activeOccasions[occaPrmStaticIdx];
    }

    // Refreshed every update, not gated on nOccaProc: grid is (maxAntenna, nOccaProc) and maxAntenna
    // is recomputed per slot, so a slot that widens the antenna range at constant occasion count
    // would otherwise keep a grid too narrow to cover every antenna -- leaving d_ant_rssi entries
    // unwritten for stage 2 to misread as linear power.
    {
        cudaKernelNodeParams kernelNodeParams = {0};
        void *kernelArgs[2] = {(void *)&d_dynParam, (void *)&d_staticParam};

        kernelNodeParams.func = (void *)prach_rssi_per_antenna<Tscalar>;
        kernelNodeParams.gridDim = dim3(maxAntenna, nOccaProc, 1);
        kernelNodeParams.blockDim = dim3(PRACH_RSSI_BLOCK, 1, 1);
        kernelNodeParams.sharedMemBytes = 0;
        kernelNodeParams.kernelParams = (void **)kernelArgs;
        kernelNodeParams.extra = NULL;

        CUDA_CHECK_EXCEPTION(
        cudaGraphExecKernelNodeSetParams(graphInstance, nodes[GraphNodeType::RssiPerAntennaNode],
                                        &kernelNodeParams));
    }

    // Refreshed every update. The geometry depends on batch *composition* (which sizes are present,
    // their runs and widths), which can change while nOccaProc stays the same -- e.g. one 256-point
    // occasion replaced by one 1024-point occasion. Gating this on the occasion count left the
    // wrong node enabled and the new size's PDP never computed.
    const FusedBatchScan scan = fused_scan_batch(h_staticParam, h_dynParam, nOccaProc);
    if(!scan.allSizesSupported || !scan.nNcSupported) { return CUPHY_STATUS_UNSUPPORTED_CONFIG; }
    if(!scan.antCountValid || !scan.pdpFullyCovered) { return CUPHY_STATUS_INVALID_ARGUMENT; }
    if(!scan.contiguous)
    {
        NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                   "fused frontend: occasions are not grouped by Nfft (see expandParameters)");
        return CUPHY_STATUS_INTERNAL_ERROR;
    }

    // Refresh one front-end node per supported transform size. Each is sized from the occasions
    // that actually use that size; a size absent from this slot is disabled below.
    uint     fusedMaxAntU[PRACH_NUM_SUPPORTED_FFT_SIZES] = {};
    uint16_t fusedCount[PRACH_NUM_SUPPORTED_FFT_SIZES]   = {};
    const PrachInternalDynParamPerOcca* fusedDynBase[PRACH_NUM_SUPPORTED_FFT_SIZES] = {};
    for(uint32_t i = 0; i < PRACH_NUM_SUPPORTED_FFT_SIZES; ++i)
    {
        if(nodes[GraphNodeType::FusedFrontendNode + i] == nullptr) { continue; }

        const uint32_t fftSize = PRACH_SUPPORTED_FFT_SIZES[i];

        void*  ffunc = nullptr; dim3 fblock; size_t fsmem = 0; unsigned int ffpb = 1;
        if(!fused_frontend_node_cfg_dispatch<Tcomplex, Tscalar>(fftSize, cudaDeviceArch,
                                                                &ffunc, fblock, fsmem, ffpb))
        {
            NVLOGE_FMT(NVLOG_PRACH, AERIAL_CUDA_API_EVENT,
                       "fused frontend: no configuration for Nfft {} on arch {}", fftSize, cudaDeviceArch);
            return CUPHY_STATUS_UNSUPPORTED_CONFIG;
        }
        fusedMaxAntU[i] = scan.present[i] ? scan.max_ant_u[i] : 1u;
        fusedCount[i]   = scan.present[i] ? scan.count[i] : (uint16_t)1u;
        fusedDynBase[i] = d_dynParam + (scan.present[i] ? scan.offset[i] : 0u);

        fusedKernelArgs[0] = (void*)&fusedDynBase[i];
        fusedKernelArgs[1] = (void*)&d_staticParam;
        fusedKernelArgs[2] = (void*)&fusedMaxAntU[i];
        fusedKernelArgs[3] = (void*)&fusedCount[i];
        fusedKernelArgs[4] = (void*)&max_zoneSizeExt;

        cudaKernelNodeParams kernelNodeParams = {0};
        kernelNodeParams.func           = ffunc;
        kernelNodeParams.gridDim        = scan.present[i]
                                          ? dim3((fusedMaxAntU[i] + ffpb - 1) / ffpb, fusedCount[i])
                                          : dim3(1, 1);
        kernelNodeParams.blockDim       = fblock;
        kernelNodeParams.sharedMemBytes = (unsigned int)fsmem;
        kernelNodeParams.kernelParams   = (void**)fusedKernelArgs;
        kernelNodeParams.extra          = NULL;

        CUDA_CHECK_EXCEPTION(
        cudaGraphExecKernelNodeSetParams(graphInstance,
                                         nodes[GraphNodeType::FusedFrontendNode + i],
                                         &kernelNodeParams));
        // Disable rather than launch a do-nothing grid: an absent size otherwise still costs a
        // node launch (~1us/slot measured). Same approach the legacy per-size FFT nodes used.
        CUDA_CHECK_EXCEPTION(
        cudaGraphNodeSetEnabled(graphInstance, nodes[GraphNodeType::FusedFrontendNode + i],
                                scan.present[i] ? 1u : 0u));
    }

    if(nPrevOccaProc != nOccaProc || prev_num_detectedPrmb_addr != num_detectedPrmb_addr ||
        prev_prmbIndex_estimates_addr != prmbIndex_estimates_addr || prev_prmbDelay_estimates_addr != prmbDelay_estimates_addr ||
        prev_prmbPower_estimates_addr != prmbPower_estimates_addr || prev_ant_rssi_addr != ant_rssi_addr ||
        prev_rssi_addr != rssi_addr || prev_interference_addr != interference_addr)
    {




        // search_pdp also publishes antRssi/rssi (RSSI stage 2), so changes to those pinned
        // pointers must refresh this node as well.
        if(nPrevOccaProc != nOccaProc || prev_num_detectedPrmb_addr != num_detectedPrmb_addr ||
        prev_prmbIndex_estimates_addr != prmbIndex_estimates_addr || prev_prmbDelay_estimates_addr != prmbDelay_estimates_addr ||
        prev_prmbPower_estimates_addr != prmbPower_estimates_addr || prev_interference_addr != interference_addr ||
        prev_ant_rssi_addr != ant_rssi_addr || prev_rssi_addr != rssi_addr)
        {
            cudaKernelNodeParams kernelNodeParams = {0};
            void *kernelArgs[9] = {(void *)&d_dynParam, &d_staticParam,
                                &num_detectedPrmb_addr, &prmbIndex_estimates_addr, &prmbDelay_estimates_addr,
                                &prmbPower_estimates_addr, &interference_addr,
                                (void *)&ant_rssi_addr, (void *)&rssi_addr};

            kernelNodeParams.func = (void *)prach_search_pdp<Tscalar>;
            // Update: nMaxOccasions -> nOccaProc
            kernelNodeParams.gridDim = dim3(nOccaProc);
            kernelNodeParams.blockDim =dim3(CUPHY_PRACH_RX_NUM_PREAMBLE);
            kernelNodeParams.sharedMemBytes = 0;
            kernelNodeParams.kernelParams = (void **)kernelArgs;
            kernelNodeParams.extra = NULL;

            CUDA_CHECK_EXCEPTION(
                cudaGraphExecKernelNodeSetParams(graphInstance, nodes[GraphNodeType::SearchPDPNode],
                                                &kernelNodeParams));
        }

        nPrevOccaProc = nOccaProc;
        prev_num_detectedPrmb_addr = num_detectedPrmb_addr;
        prev_prmbIndex_estimates_addr = prmbIndex_estimates_addr;
        prev_prmbDelay_estimates_addr = prmbDelay_estimates_addr;
        prev_prmbPower_estimates_addr = prmbPower_estimates_addr;
        prev_ant_rssi_addr = ant_rssi_addr;
        prev_rssi_addr = rssi_addr;
        prev_interference_addr = interference_addr;
    }

    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t cuphyPrachLaunchGraph(cudaGraphExec_t graphInstance, cudaStream_t strm)
{
    CUDA_CHECK_EXCEPTION(cudaGraphLaunch(graphInstance, strm));
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t cuphyPrachReceiver(const PrachInternalDynParamPerOcca* d_dynParam,
                        const PrachDeviceInternalStaticParamPerOcca* d_staticParam,
                        const PrachInternalDynParamPerOcca* h_dynParam,
                        const PrachInternalStaticParamPerOcca* h_staticParam,
                        uint32_t* num_detectedPrmb_addr,
                        uint32_t* prmbIndex_estimates_addr,
                        float* prmbDelay_estimates_addr,
                        float* prmbPower_estimates_addr,
                        float* ant_rssi_addr,
                        float* rssi_addr,
                        float* interference_addr,
                        uint16_t nOccaProc,
                        uint16_t maxAntenna,
                        int max_zoneSizeExt,
                        uint cudaDeviceArch,
                        cudaStream_t strm) {

    return launch_templated_prach_receiver_kernels<cuFloatComplex, float>(d_dynParam,
                                                                    d_staticParam,
                                                                    h_dynParam,
                                                                    h_staticParam,
                                                                    num_detectedPrmb_addr,
                                                                    prmbIndex_estimates_addr,
                                                                    prmbDelay_estimates_addr,
                                                                    prmbPower_estimates_addr,
                                                                    ant_rssi_addr,
                                                                    rssi_addr,
                                                                    interference_addr,
                                                                    nOccaProc,
                                                                    maxAntenna,
                                                                    max_zoneSizeExt,
                                                                    cudaDeviceArch,
                                                                    strm);

    // return CUPHY_STATUS_NOT_SUPPORTED;
}
