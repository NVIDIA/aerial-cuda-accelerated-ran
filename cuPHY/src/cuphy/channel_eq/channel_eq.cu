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

#include "cuphy_kernel_util.cuh"

//#define FAST_COMPILE
//#define DO_NOT_USE_HASH_TABLE
#define DO_NOT_USE_HASH_TABLE_FOR_IDFT

#include <algorithm>
#include "cuComplex.h"
#include "cuda_fp16.h"
#include <cooperative_groups.h>
#include "channel_eq.hpp"
#include "dft_s_ofdm_bluestein_workspace.hpp"
#include "type_convert.hpp"
#include <cstddef>
#include <vector>
#include <type_traits>
#include "cuphy_context.hpp"
#include "soft_demapper.cuh"
#include "nvlog.hpp"
#include "cuphy.hpp"
#include "math_utils.cuh"
#include "channel_eq_types.cuh"

#include <cufftdx.hpp>
using namespace cooperative_groups;

namespace channel_eq
{
// #define ENABLE_PROFILING
// #define ENABLE_DEBUG
// #define ENABLE_DEBUG_SOFT_DEMAP

#define SHARED_MEMORY_SIZE_LIMIT 49152 // 48 KiB by default

#define ENABLE_MULTI_SYMBS_PER_THRD_BLK  (2)  // (0) single symbol per slot
                                              // (1) NUM_SYMBOLS_PER_SLOT per slot
                                              // (2) automatically select the smallest number of symbols per slot such that cta size is multiple of 32
#if(ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1)
//NUM_SYMBOLS_PER_SLOT can be set to minimum 1 and maximum OFDM_SYMBOLS_PER_SLOT
#define NUM_SYMBOLS_PER_SLOT (OFDM_SYMBOLS_PER_SLOT)
#endif

#define LEGACY_LLR_SCALE
#define EQ_COEF_COMP_H_MIMO_VER (2)
// Set 0 to use the explicit demapper, 1 to use the texture based demapper, 2 to use the simplified soft demapper
// note: if EQ_SOFT_DEMAP_USE_TEX is set to 0, i.e. using legacy demapper, it works only for single symbol per slot (ENABLE_MULTI_SYMBS_PER_THRD_BLK = 0)
#define EQ_SOFT_DEMAP_USE_TEX 2
#define MAX_ERROR_PRECISION 10000
#define MAX_BIAS_LIMIT 10
#undef LOOP_DRMS_EQ

// Fused equalizer + soft-demap block geometry. The single sizing knob is the PRB group size
// (PRBs per thread block, eqSdPrbGroupSize); the tone span (eqSdBlockTones), block/grid dims and
// shared coefficient tile all derive from it. A group of 8 PRBs spans 96 tones =
// LCM(CUPHY_N_TONES_PER_PRB, warpSize), so every warp covers 32 contiguous tones of one data
// symbol -- fully coalesced received-sample / LLR accesses instead of warps straddling partial
// 12-tone rows. > 8R (16R) uses a smaller group to avoid using > 48 KB of shared memory.
// Each thread block has eqSdSymRows(nBsAnts) symbol rows in threadIdx.y, and each thread strides the data symbols by
// that count -- fewer rows means more per-thread coefficient reuse but a smaller block.
constexpr uint32_t EQ_SD_SYM_ROWS_LE8 = 4;
constexpr uint32_t EQ_SD_SYM_ROWS_16R = 2;
constexpr uint32_t eqSdSymRows(uint32_t nBsAnts) { return nBsAnts <= 8 ? EQ_SD_SYM_ROWS_LE8 : EQ_SD_SYM_ROWS_16R; }
constexpr uint32_t eqSdPrbGroupSize(uint32_t nBsAnts) { return nBsAnts <= 8 ? 8 : 1; }
constexpr uint32_t eqSdBlockTones(uint32_t nBsAnts)   { return eqSdPrbGroupSize(nBsAnts) * CUPHY_N_TONES_PER_PRB; }

// After-DFT demap uses the same 8-PRB / 96-tone tile as fused EQ+demap so a warp covers 32
// contiguous tones instead of a 12-tone PRB row (ASLO PUSCH GPU-run loop1 tiling idea).
constexpr uint32_t DFT_SD_PRBS_PER_BLK = 8;
constexpr uint32_t DFT_SD_TONES_PER_BLK = DFT_SD_PRBS_PER_BLK * CUPHY_N_TONES_PER_PRB;

template <typename TStorageIn,
          typename TCompute,
          uint32_t N_ROWS_MAT,
          uint32_t N_COLS_MAT>
__device__ __forceinline__ void cmplxMatLoad(thread_block const& thisThrdBlk,
                                             block_2D<const typename complex_from_scalar<TStorageIn>::type*, N_ROWS_MAT, N_COLS_MAT>& srcMat,
                                             block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_MAT + 1, N_COLS_MAT>&     dstMat)
{
    typedef typename complex_from_scalar<TCompute>::type   TComplexCompute;

    for (uint32_t e = thisThrdBlk.thread_rank(); e < N_ROWS_MAT * N_COLS_MAT; e += thisThrdBlk.size()) {
        const uint32_t iRow = e % N_ROWS_MAT;
        const uint32_t iCol = e / N_ROWS_MAT;
        dstMat(iRow, iCol) = type_convert<TComplexCompute>(srcMat(iRow, iCol));
    }
}

// Inplace LU factorization of Matrix A - Iterative version (submatrix updates done one row at a time)
// Iterative version maybe used if the thread block size is around the length of a row (i.e. N_COLS_MAT) of
// the augmented matrix
template <typename TCompute,
          uint32_t N_ROWS_MAT,
          uint32_t N_COLS_MAT>
__device__ __forceinline__ void luFactorizeIter(thread_block const&                                                                  thisThrdBlk,
                                                block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_MAT + 1, N_COLS_MAT>& matA)
{
    typedef typename complex_from_scalar<TCompute>::type TComplexCompute;

    const uint32_t THREAD_X_IDX = threadIdx.x;

    // Iterate row by row of A applying Gaussian elimination. In each iteration Gaussian elimination
    // annihilates all elements of a column below main diagonal of G. In iteration k annihilate elements
    // G(k+1:n, k ). At the end of all iterations G is transformed to U
    // While transforming G to U, applying Gaussian elimination to other columns of A i.e. matrices I and M
    // produces matrices Linv and F respetively which can then be used to compute Ree and C via back
    // substitution
#pragma unroll
    for(int32_t k = 0; k < N_ROWS_MAT - 1; ++k)
    {
        // Gaussian elimination on submatrix A(k,k), since we know that A(k+1:n,k) will be annihilated we directly
        // proceed to applying Gaussian elimination on submatrix A(k+1:n,k+1:n)

        // Complex multiplication by inverse of real number is cheaper instead of complex division
        // @todo: add a safety check on Akk to avoid divide by zero
        TCompute minus_one_over_Akk = cuGet<TCompute>(-1) / cuReal(matA(k, k));

#ifdef ENABLE_DEBUG
        printf("Iteration: %d, A[%d][%d] = %f+j%f, inv = %f---------------\n", k, k, k, matA(k, k).x, matA(k, k).y, minus_one_over_Akk);
#endif

#pragma unroll
        for(uint32_t i = k + 1; i < N_ROWS_MAT; ++i)
        {
            // Compute multipliers needed for Gaussian elimination. For storage compactness the multipliers
            // (non-zero elements of Gauss vector/column of L) are stored in the annihilated zero location of
            // columns of U
#ifdef ENABLE_DEBUG
            printf("Before storing multiplier: A[%d][%d] = %f+j%f\n", i, k, matA(i, k).x, matA(i, k).y);
#endif
            // All threads compute multiplier Aik into a register and use it but only one thread stores it back
            TComplexCompute Aik = matA(i, k) * minus_one_over_Akk;

#ifdef ENABLE_DEBUG
            printf("After storing multiplier: A[%d][%d] = %f+j%f\n", i, k, Aik.x, Aik.y);
#endif
            // Perform Gaussian elimination:
            // linear combination of row k and row i starting from column element k+1:N_COLS_A
            if((THREAD_X_IDX > k) && (THREAD_X_IDX < N_COLS_MAT))
            {
                matA(i, THREAD_X_IDX) = cuCma(Aik, matA(k, THREAD_X_IDX), matA(i, THREAD_X_IDX));

#ifdef ENABLE_DEBUG
                printf("A[%d][%d] = %f+j%f\n", i, THREAD_X_IDX, matA(i, THREAD_X_IDX).x, matA(i, THREAD_X_IDX).y);
#endif
            }

            // Ensure all threads (which may extend across multiple warps for nColsA > 32) have read and use shA(i,k) before writing into it
            thisThrdBlk.sync();
            if(0 == (THREAD_X_IDX))
            {
                matA(i, k) = Aik;
            }
        }

        // Wait for the entire submatrix update
        thisThrdBlk.sync();
    }
}

// Inplace LU factorization of Matrix A - Parallel version (entire sub-matrix update done one in parallel)
// - Parallel version maybe used (over iterative version) if the thread block size is much larger than the
// length of a row (i.e. N_COLS_MAT) of the augmented matrix resulting in fewer inactive threads during LU factorization.
// - This parallel version (luFactorizeParallel_v1) maximizes the number of active threads during the
// sub-matrix update by recomputing indices for each outerloop iteration and also reduces the number of inner
// loop iterations needed to update the submatrix. The index recomputation cost is paid once per outer loop
// iteration.
template <typename TCompute,
          uint32_t N_ROWS_MAT,
          uint32_t N_COLS_MAT>
__device__ __forceinline__ void luFactorizeParallel_v1(thread_block const&                                                                  thisThrdBlk,
                                                       block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_MAT + 1, N_COLS_MAT>& matA)
{
    typedef typename complex_from_scalar<TCompute>::type TComplexCompute;

    const uint32_t N_THREADS_X  = blockDim.x;
    const uint32_t THREAD_X_IDX = threadIdx.x;

    // Iterate row by row of A applying Gaussian elimination. In each iteration Gaussian elimination
    // annihilates all elements of a column below main diagonal of G. In iteration k annihilate elements
    // G(k+1:n, k ). At the end of all iterations G is transformed to U
    // While transforming G to U, applying Gaussian elimination to other columns of A i.e. matrices I and M
    // produces matrices Linv and F respetively which can then be used to compute Ree and C via back
    // substitution
#pragma unroll
    for(int32_t k = 0; k < N_ROWS_MAT - 1; ++k)
    {
        // Gaussian elimination on submatrix A(k,k), since we know that A(k+1:n,k) will be annihilated we directly
        // proceed to applying Gaussian elimination on submatrix A(k+1:n,k+1:n)

        // Complex multiplication by inverse of real number is cheaper instead of complex division
        // @todo: add a safety check on Akk to avoid divide by zero
        TCompute minus_one_over_Akk = cuGet<TCompute>(-1) / cuReal(matA(k, k));

#ifdef ENABLE_DEBUG
        printf("Iteration: %d, A[%d][%d] = %f+j%f, inv = %f---------------\n", k, k, k, matA(k, k).x, matA(k, k).y, minus_one_over_Akk);
#endif

        // The entire sub-matrix can be updated in parallel (i.e. in addition to columns, the rows are also updated in parallel)
        // to extent permitted by parallelism (i.e. thread count) available in the thread block
        uint32_t subMatStartRowOffset = (k + 1);
        uint32_t subMatStartColOffset = (k + 1);
        uint32_t nRowsSubMat          = N_ROWS_MAT - subMatStartRowOffset;
        uint32_t nColsSubMat          = N_COLS_MAT - subMatStartColOffset;
        uint32_t subMatColIdx         = THREAD_X_IDX % nColsSubMat;
        uint32_t matColIdx            = subMatStartColOffset + subMatColIdx; // process columns > k, note: matrix is in column major layout

        // Ensure whole rows are updated at a time
        // Assumes N_THREADS_X >= nColsSubMat
        uint32_t nRowsSubMatPerIter = N_THREADS_X / nColsSubMat;
        bool     thrdEnable         = (THREAD_X_IDX < (nRowsSubMatPerIter * nColsSubMat)); // Disable threads which don't update full rows
        uint32_t nIterToProcSubMat  = div_round_up(nRowsSubMat, nRowsSubMatPerIter);
        for(uint32_t i = 0; i < nIterToProcSubMat; ++i)
        {
            uint32_t subMatRowIdx = (i * nRowsSubMatPerIter) + (THREAD_X_IDX / nColsSubMat);
            uint32_t matRowIdx    = subMatStartRowOffset + subMatRowIdx; // process rows > k

            TComplexCompute Aik = cuGet<TComplexCompute>(0);
            if(thrdEnable && (matRowIdx < N_ROWS_MAT))
            {
                // Compute multipliers needed for Gaussian elimination. For storage compactness the multipliers
                // (non-zero elements of Gauss vector/column of L) are stored in the annihilated zero location of
                // columns of U

#ifdef ENABLE_DEBUG
                printf("Before storing multiplier: A[%d][%d] = %f+j%f\n", matRowIdx, k, matA(matRowIdx, k).x, matA(matRowIdx, k).y);
#endif
                // All threads compute multiplier Aik into a register and use it but only one thread stores it back
                Aik = matA(matRowIdx, k) * minus_one_over_Akk;

#ifdef ENABLE_DEBUG
                printf("After storing multiplier: A[%d][%d] = %f+j%f\n", matRowIdx, k, Aik.x, Aik.y);
#endif
                // Perform Gaussian elimination:
                // linear combination of row k and row i starting from column element k+1:N_COLS_A
                // if((THREAD_X_IDX > k) && (THREAD_X_IDX < N_COLS_MAT))
                if(matColIdx < N_COLS_MAT)
                {
                    matA(matRowIdx, matColIdx) = cuCma(Aik, matA(k, matColIdx), matA(matRowIdx, matColIdx));

#ifdef ENABLE_DEBUG
                    printf("A[%d][%d] = %f+j%f\n", matRowIdx, matColIdx, matA(matRowIdx, matColIdx).x, matA(matRowIdx, matColIdx).y);
#endif
                }
            }

            // Ensure all threads (which may extend across multiple warps for nColsA > 32) have read and use shA(i,k) before writing into it
            thisThrdBlk.sync();
            if(thrdEnable && (matRowIdx < N_ROWS_MAT) && (subMatStartColOffset == matColIdx))
            {
                matA(matRowIdx, k) = Aik;
            }
        }

        // Wait for the entire submatrix update
        thisThrdBlk.sync();
    }
}

// Inplace LU factorization of Matrix - Parallel version (entire sub-matrix update done one in parallel)
// - Parallel version maybe used (over iterative version) if the thread block size is much larger than the
// length of a row (i.e. N_COLS_MAT) of the augmented matrix resulting in fewer inactive threads during LU factorization.
// - This parallel version computes indices used in sub-matrix update once before the outerloop eliminating
// per outer loop index recomputation cost. Consequently (unlike luFactorizeParallel_v1) the smaller sub-matrix
// updates do not utilize all the availalbe threads (inactive thread count increases with smaller sub-matrices)
// while the number of inner loop iterations does not decrease with decrease in sub-matrix dimension.
template <typename TCompute,
          uint32_t N_ROWS_MAT,
          uint32_t N_COLS_MAT>
__device__ __forceinline__ void luFactorizeParallel_v2(thread_block const&                                                                  thisThrdBlk,
                                                       block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_MAT + 1, N_COLS_MAT>& matA)
{
    typedef typename complex_from_scalar<TCompute>::type TComplexCompute;

    const uint32_t N_THREADS_X  = blockDim.x;
    const uint32_t THREAD_X_IDX = threadIdx.x;

    // Ensure whole rows are updated at a time
    // Assumes N_THREADS_X >= nColsSubMat
    uint32_t nRowsMatPerIter = N_THREADS_X / N_COLS_MAT;
    bool     thrdEnableMain  = (THREAD_X_IDX < (nRowsMatPerIter * N_COLS_MAT)); // Disable threads which don't update full rows
    uint32_t nIterToProcMat  = div_round_up(N_ROWS_MAT, nRowsMatPerIter);
    uint32_t matColIdx       = THREAD_X_IDX % N_COLS_MAT;
    uint32_t matRowOffset    = THREAD_X_IDX / N_COLS_MAT;

    // Iterate row by row of A applying Gaussian elimination. In each iteration Gaussian elimination
    // annihilates all elements of a column below main diagonal of G. In iteration k annihilate elements
    // G(k+1:n, k ). At the end of all iterations G is transformed to U
    // While transforming G to U, applying Gaussian elimination to other columns of A i.e. matrices I and M
    // produces matrices Linv and F respetively which can then be used to compute Ree and C via back
    // substitution
#pragma unroll
    for(int32_t k = 0; k < N_ROWS_MAT - 1; ++k)
    {
        // Gaussian elimination on submatrix A(k,k), since we know that A(k+1:n,k) will be annihilated we directly
        // proceed to applying Gaussian elimination on submatrix A(k+1:n,k+1:n)

        // Complex multiplication by inverse of real number is cheaper instead of complex division
        // @todo: add a safety check on Akk to avoid divide by zero
        TCompute minus_one_over_Akk = cuGet<TCompute>(-1) / cuReal(matA(k, k));

#ifdef ENABLE_DEBUG
        printf("Iteration: %d, A[%d][%d] = %f+j%f, inv = %f---------------\n", k, k, k, matA(k, k).x, matA(k, k).y, minus_one_over_Akk);
#endif

        // The entire sub-matrix can be updated in parallel (i.e. in addition to columns, the rows are also updated in parallel)
        // to extent permitted by parallelism (i.e. thread count) available in the thread block
        for(uint32_t i = 0; i < nIterToProcMat; ++i)
        {
            uint32_t matRowIdx = (i * nRowsMatPerIter) + matRowOffset;
            // process rows > k and process columns > k
            bool thrdEnable = thrdEnableMain && ((matRowIdx > k) && (matRowIdx < N_ROWS_MAT) &&
                                                 (matColIdx > k));

            TComplexCompute Aik = cuGet<TComplexCompute>(0);
            if(thrdEnable)
            {
                // Compute multipliers needed for Gaussian elimination. For storage compactness the multipliers
                // (non-zero elements of Gauss vector/column of L) are stored in the annihilated zero location of
                // columns of U

#ifdef ENABLE_DEBUG
                printf("Before storing multiplier: A[%d][%d] = %f+j%f\n", matRowIdx, k, matA(matRowIdx, k).x, matA(matRowIdx, k).y);
#endif
                // All threads compute multiplier Aik into a register and use it but only one thread stores it back
                Aik = matA(matRowIdx, k) * minus_one_over_Akk;

#ifdef ENABLE_DEBUG
                printf("After storing multiplier: A[%d][%d] = %f+j%f\n", matRowIdx, k, Aik.x, Aik.y);
#endif
                // Perform Gaussian elimination:
                // linear combination of row k and row i starting from column element k+1:N_COLS_A
                matA(matRowIdx, matColIdx) = cuCma(Aik, matA(k, matColIdx), matA(matRowIdx, matColIdx));

#ifdef ENABLE_DEBUG
                printf("A[%d][%d] = %f+j%f\n", matRowIdx, matColIdx, matA(matRowIdx, matColIdx).x, matA(matRowIdx, matColIdx).y);
#endif
            }

            // Ensure all threads (which may extend across multiple warps for nColsA > 32) have read and use shA(i,k) before writing into it
            thisThrdBlk.sync();
            if(thrdEnable && ((k + 1) == matColIdx))
            {
                matA(matRowIdx, k) = Aik;
            }
        }

        // Wait for the entire submatrix update
        thisThrdBlk.sync();
    }
}

template <typename TCompute,
          int32_t N_ROWS_U,
          int32_t N_COLS_U,
          int32_t N_ROWS_A,
          int32_t N_COLS_A>
__device__ __forceinline__ void backSub(thread_block const&                                                              thisThrdBlk,
                                        uint32_t                                                                         startCol,
                                        block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_U + 1, N_COLS_U>& matU,
                                        block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_A + 1, N_COLS_A>& matA)
{
    typedef typename complex_from_scalar<TCompute>::type TComplexCompute;

    const uint32_t THREAD_X_IDX = threadIdx.x;

    // Perform back substitution on last row first
    TCompute one_over_Uii = cuGet<TCompute>(1) / cuReal(matU(N_ROWS_U - 1, N_ROWS_U - 1));
    if((THREAD_X_IDX >= startCol) && (THREAD_X_IDX < N_COLS_A))
    {
        matA(N_ROWS_U - 1, THREAD_X_IDX) *= one_over_Uii;
    }

    // Now perform back substitution beginning from the row above last row and working upwards upto the first
    // row. Each thread solves for one column of the result (which are the columns of Ree and C)
#pragma unroll
    for(int32_t i = N_ROWS_U - 2; i >= 0; --i)
    {
        one_over_Uii = cuGet<TCompute>(1) / cuReal(matU(i, i));

        if((THREAD_X_IDX >= startCol) && (THREAD_X_IDX < N_COLS_A))
        {
            TComplexCompute sum = cuGet<TComplexCompute>(0);

#pragma unroll
            for(int32_t j = i + 1; j < N_ROWS_A; ++j)
            {
                sum = cuCma(matA(j, THREAD_X_IDX), matU(i, j), sum);
            }
            matA(i, THREAD_X_IDX) = (matA(i, THREAD_X_IDX) - sum) * one_over_Uii;
        }
    }

    thisThrdBlk.sync();
}

static constexpr uint32_t MAX_BITS_QAM = CUPHY_QAM_256;
// static constexpr uint32_t N_MAX_QAM_LLR   = MAX_BITS_QAM;
static constexpr uint32_t MAX_BITS_PAM = (MAX_BITS_QAM / 2);
// static constexpr uint32_t N_MAX_PAM_LLR   = (MAX_BITS_PAM/2);

#if !EQ_SOFT_DEMAP_USE_TEX
static constexpr uint32_t N_PAM_PER_QAM = (MAX_BITS_QAM / MAX_BITS_PAM);

__constant__ uint8_t LUT_PAM_OFFSET[] = {0, 1, 3, 6};
__constant__ float   LUT_SYMB_DIST_KPAM[] =
    {
        // PAM  OFFSET
        0.707106781186548f, //  1     0

        0.632455532033676f, //  2     1
        0.316227766016838f,

        0.617213399848368f, //  3     3
        0.308606699924184f,
        0.154303349962092f,

        0.613571991077897f, //  4     6
        0.306785995538948f,
        0.153392997769474f,
        0.076696498884737f};

template <typename TCompute,
          typename TStorageOut,
          typename TLlr>
__device__ __forceinline__ void computePamLlr(int32_t                                      nPamBits,
                                              uint32_t                                     iqIdx,
                                              TCompute                                     noiseInv,
                                              typename complex_from_scalar<TCompute>::type softEst,
                                              TCompute* __restrict__ pShWrkBuf,
                                              TLlr* __restrict__ pShLlr)
{
    constexpr uint32_t N_IQ = 2; // 2 samples: 1 I + 1 Q

    int32_t  pamIdx        = nPamBits - 1;
    int32_t  lastPamBitIdx = pamIdx;
    uint8_t  lutOffset     = LUT_PAM_OFFSET[pamIdx];
    TCompute dist          = LUT_SYMB_DIST_KPAM[lutOffset + lastPamBitIdx];

    // Inphase vs Quadrature branch
    TCompute pamSymb = (0 == iqIdx) ? cuReal(softEst) : cuImag(softEst);

    // Compute soft bits by soft slicing the received symbol and squared minimum distances of 2nd kind
    TCompute* pSoftBits = &pShWrkBuf[0];
    TCompute* pMinDist2 = &pShWrkBuf[MAX_BITS_PAM];

    pSoftBits[0] = pamSymb;

    uint8_t softBitSignBmsk = 0;
    for(int32_t i = 0; i < nPamBits - 1; ++i)
    {
        pSoftBits[i + 1] = LUT_SYMB_DIST_KPAM[lutOffset + i] - cuAbs(pSoftBits[i]);
        pMinDist2[i]     = dist + cuAbs(pSoftBits[i]);
        pMinDist2[i] *= pMinDist2[i];

        if(pSoftBits[i] < cuGet<TCompute>(0)) softBitSignBmsk |= (0x01 << i);

#ifdef ENABLE_DEBUG
        printf("computePamLLr: pamSymb = %f, pSoftBits[%d] = %f, pMinDist2[%d] = %f, dist = %f\n", pamSymb, i, pSoftBits[i], i, pMinDist2[i], dist);
#endif
    }
    pMinDist2[lastPamBitIdx] = dist + cuAbs(pSoftBits[lastPamBitIdx]);
    pMinDist2[lastPamBitIdx] *= pMinDist2[lastPamBitIdx];

    if(pSoftBits[lastPamBitIdx] < cuGet<TCompute>(0)) softBitSignBmsk |= (0x01 << lastPamBitIdx);

    // Minimum distance between received symbol and its closest constellation point (min distance of 1st kind)
    TCompute minDist1 = cuAbs(pSoftBits[lastPamBitIdx]) - dist;
    minDist1 *= minDist1;

    // Compute LLRs
    TStorageOut* pLlr = reinterpret_cast<TStorageOut*>(pShLlr);
    for(int32_t i = 0; i < nPamBits; ++i)
    {
        // noiseInv (i.e. ReeInv) is the inverse of QAM noise variance: noiseInv = 1/qamNoiseVariance
        // Since qamNoiseVariance = 2*pamNoiseVariance
        // (minDist2 - minDist1)/(2*pamNoiseVariance) = (minDist2 - minDist1)/(qamNoiseVariance) = (minDist2 - minDist1)*noiseInv
        TCompute llr = ((pMinDist2[i] - minDist1) * noiseInv);
        // if(pSoftBits[i] < cuGet<TCompute>(0)) llr = -llr;
        if(softBitSignBmsk & (0x01 << i)) llr = -llr;

        uint32_t llrIdx = (i * N_IQ) + iqIdx;

        // Clamp LLR to max/min FP16 limits
        if(llr < LLR_LOW_LIM)  llr = __float2half_rz(LLR_LOW_LIM);
        if(llr > LLR_HIGH_LIM) llr = __float2half_rz(LLR_HIGH_LIM);
        pLlr[llrIdx] = llr;

#ifdef ENABLE_DEBUG
        printf("computePamLLr: llr = %f, pamSymb = %f, pSoftBits[%d] = %f, pMinDist2[%d] = %f, minDist1 = %f, N0Inv = %f\n", llr, pamSymb, i, pSoftBits[i], i, pMinDist2[i], minDist1, noiseInv);
#endif
    }
}
#endif

template <typename TComplexCompute,
          uint32_t THRD_GRP_SIZE>
__device__ __forceinline__
    TComplexCompute
    thrdGrpAllReduceSum(thread_block_tile<THRD_GRP_SIZE> const& thisThrdGrp, TComplexCompute const& val)
{
    uint32_t        thrdGrpSize = thisThrdGrp.size();
    TComplexCompute sum         = val;
    for(int32_t i = thrdGrpSize / 2; i > 0; i /= 2)
    {
        sum.x += thisThrdGrp.shfl_xor(cuReal(sum), i);
        sum.y += thisThrdGrp.shfl_xor(cuImag(sum), i);
    }
    thisThrdGrp.sync();
    return sum;
}

// Equalization kernel for high order MIMO and per PRB
// {N_LAYERS, N_BS_ANTS} = {8,16}, {16,16}
// Inputs and outputs assumed to be column major
// dimBlock: (N_BS_ANTS*N_LAYERS, N_TONES_PER_ITER)
// dimGrid : ((CUPHY_N_TONES_PER_PRB/N_THRD_BLK_TONES), Nprb)
template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,        // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS,         // # of layers (# of cols in H matrix)  // used for static shared memory allocation
          uint32_t N_THRD_BLK_TONES, // # of frequency bins processed by a thread block
          uint32_t N_TONES_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block
__device__ void
eqMmseCoefCompHighMimoKernel_v1(puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqCoefCompDynDescr_t &dynDescr)
{
    //--------------------------------------------------------------------------------------------------------
    // Setup local parameters based on descriptor
    puschRxChEqStatDescr_t&        statDescr = *(pStatDescr);

    // Early exit check
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be
    // processed by this thread block does not exist in the UE group
    const uint32_t PRB_IDX = blockIdx.y;
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];

    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];

    const uint16_t nPrb = drvdUeGrpPrms.nPrb;
    if(PRB_IDX >= nPrb) return;

    //--------------------------------------------------------------------------------------------------------
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    // clang-format off
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides       );// (N_BS_ANTS, N_LAYERS, NF, NH)
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides );// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH)
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides     );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH)
    tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides    );
    // clang-format on

    // set diagonal regularizer:
    bool   noiseRegFlag  = (drvdUeGrpPrms.eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE) ? true : false;
    float  invDiagReg    = noiseRegFlag ? drvdUeGrpPrms.invNoiseVarLin : INV_ZF_REGULARIZER;

    //--------------------------------------------------------------------------------------------------------
    // Dimensions

    // H is channel matrix
    // G is the enhanced Gram matrix
    // A is the augmented matrix, A = [ G | I | M ]

    // H  : Channel matrix
    constexpr uint32_t N_ROWS_H = N_BS_ANTS;
    constexpr uint32_t N_COLS_H = N_LAYERS;

    // M  : Intermediate matrix, M = H'*RwwInv
    constexpr uint32_t N_ROWS_M = N_COLS_H;   // N_LAYERS
    constexpr uint32_t N_COLS_M = N_BS_ANTS; // N_BS_ANTS

    // G  : Enhanced Gram matrix, G = H'*RwwInv*H + inv(Rxx)
    constexpr uint32_t N_ROWS_G = N_LAYERS;
    constexpr uint32_t N_COLS_G = N_LAYERS;

    // U  : Upper triangular matrix
    constexpr uint32_t N_ROWS_U = N_ROWS_G;
    constexpr uint32_t N_COLS_U = N_COLS_G;

    // I  : Identity matrix, I = G*Ginv
    constexpr uint32_t N_ROWS_I = N_ROWS_G;
    constexpr uint32_t N_COLS_I = N_COLS_G;

    // Ree: Residual error covariance matrix, Ree = Ginv
    constexpr uint32_t N_ROWS_REE = N_ROWS_G;
    // constexpr uint32_t N_COLS_REE = N_COLS_G;

    // C  : MMSE coefficient matrix, C = Ree*H'*RwwInv = Ree*M
    constexpr uint32_t N_ROWS_C = N_ROWS_REE;
    constexpr uint32_t N_COLS_C = N_COLS_M;

    // A  : Augmented result matrix, A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ginv | C ]
    constexpr uint32_t N_ROWS_A = N_ROWS_G;
    constexpr uint32_t N_COLS_A = N_COLS_G + N_COLS_I + N_COLS_M;

    // Column offsets to Ree (which is followed by C) matrix within the augmented matrix
    // which form the RHS of the back substition (and after back substitution the RHS is overwritten by the
    // unknowns being solved for)
    constexpr uint32_t START_COL_OFFSET_REE = N_COLS_U;

    constexpr int32_t N_ITER = N_THRD_BLK_TONES / N_TONES_PER_ITER;

    constexpr uint32_t N_INST = (1 == N_ITER) ? 1 : 2; // double buffering for pipelining

    // const uint32_t N_THREADS_X = blockDim.x; // Number of threads needed to process one frequency bin
    // const uint32_t N_THREADS = blockDim.x * blockDim.y; // N_TONES_PER_ITER == blockDim.y

    // Reciprocal of symbol energy
    const TCompute ES_INV = cuGet<TCompute>(1);

    //--------------------------------------------------------------------------------------------------------
    // Compute indices used for element access
    const uint32_t THREAD_X_IDX = threadIdx.x;
    // const uint32_t THREAD_IDX   = (threadIdx.y * blockDim.x) + threadIdx.x;

    // There are N_TONES_PER_ITER groups of threads with each group containing N_THREADS_X per group
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y;
    const uint32_t THRD_BLK_START_FREQ_OFFSET  = (blockIdx.x * N_THRD_BLK_TONES);
    const uint32_t THRD_GRP_START_FREQ_OFFSET  = THRD_BLK_START_FREQ_OFFSET + THRD_GRP_FREQ_OFFSET;
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB;

    // const uint32_t ROW_IDX_RWW = THREAD_IDX % N_ROWS_RWW;
    // const uint32_t COL_IDX_RWW = THREAD_IDX / N_ROWS_RWW; // COL_IDX_RWW needs a bounds check (since N_THREADS > # of Rww elements)

    const uint32_t ROW_IDX_H = THREAD_X_IDX % N_ROWS_H;
    const uint32_t COL_IDX_H = THREAD_X_IDX / N_ROWS_H;

    const uint32_t ROW_IDX_I = THREAD_X_IDX % N_ROWS_I;
    const uint32_t COL_IDX_I = THREAD_X_IDX / N_ROWS_I;

    const uint32_t ROW_IDX_M = THREAD_X_IDX % N_ROWS_M;
    const uint32_t COL_IDX_M = THREAD_X_IDX / N_ROWS_M;

    const uint32_t ROW_IDX_G = THREAD_X_IDX % N_ROWS_G;
    const uint32_t COL_IDX_G = THREAD_X_IDX / N_ROWS_G; // COL_IDX_G needs a bounds check (since N_THREADS_X > # of G elements)

    // const uint32_t ROW_IDX_REE = THREAD_X_IDX % N_ROWS_REE;
    // const uint32_t COL_IDX_REE = THREAD_X_IDX / N_ROWS_REE; // COL_IDX_REE needs a bounds check (since N_THREADS_X > # of Ree elements)

    const uint32_t ROW_IDX_C = THREAD_X_IDX % N_ROWS_C;
    const uint32_t COL_IDX_C = THREAD_X_IDX / N_ROWS_C;

    //--------------------------------------------------------------------------------------------------------
    // Shared memory allocation
    // H[N_TONES_PER_ITER*N_INST]

    // Shared memory contents as processing progresses:
    // A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ree | C ]

    constexpr uint32_t N_SMEM_ELEMS =
        (((N_ROWS_H + 1) * N_COLS_H * N_INST) + // (N_ROWS_H + 1) for SMEM padding to avoid bank conflicts
         (N_ROWS_A + 1) * N_COLS_A) *
            N_TONES_PER_ITER;

    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    __shared__ TComplexCompute smemBlk[N_SMEM_ELEMS];

    constexpr uint32_t                                         SMEM_START_OFFSET_H_BLK = 0;
    const uint32_t                                             SMEM_START_OFFSET_H     = SMEM_START_OFFSET_H_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_H + 1) * N_COLS_H * N_INST;
    block_3D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H, N_INST> shH(&smemBlk[SMEM_START_OFFSET_H]);

    constexpr uint32_t                                 SMEM_START_OFFSET_A_BLK = SMEM_START_OFFSET_H_BLK + N_TONES_PER_ITER * shH.num_elem();
    const uint32_t                                     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A;
    block_2D<TComplexCompute*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk[SMEM_START_OFFSET_A]);

    // SMEM overlay: A with [ G | I | M ]
    const uint32_t                                     SMEM_START_OFFSET_G = SMEM_START_OFFSET_A;
    block_2D<TComplexCompute*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk[SMEM_START_OFFSET_G]);

    const uint32_t                                     SMEM_START_OFFSET_I = SMEM_START_OFFSET_G + shG.num_elem();
    block_2D<TComplexCompute*, N_ROWS_I + 1, N_COLS_I> shI(&smemBlk[SMEM_START_OFFSET_I]);

    const uint32_t                                     SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem();
    block_2D<TComplexCompute*, N_ROWS_M + 1, N_COLS_M> shM(&smemBlk[SMEM_START_OFFSET_M]);

    // SMEM overlay: after LU - U replaces G, Linv replaces I and F replaces M
    auto& shU    = shG;
    auto& shLinv = shI;
    auto& shF    = shM;

    // SMEM overlay: after back substitution - Ree replaces Linv and C replaces F
    // (i.e. results are stored inplace)
    auto& shRee = shLinv;
    auto& shC   = shF;

    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx;

    //--------------------------------------------------------------------------------------------------------
    // Stage1: Load inputs
    thread_block const& thisThrdBlk = this_thread_block();

#ifdef ENABLE_DEBUG
    if(0 != blockIdx.x) return;
#endif

    // Prologue
    // Prefetch H for first iteration
    uint32_t f       = 0;
    uint32_t currIdx = 0;
    if(COL_IDX_H < N_COLS_H)
    {
        const uint32_t FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER);
        const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX;

        shH(ROW_IDX_H, COL_IDX_H, currIdx) =
            type_convert<TComplexCompute>(tH(ROW_IDX_H, COL_IDX_H, ABS_FREQ_IDX, chEqTimeInstIdx));

        // tDbg(ROW_IDX_H,COL_IDX_H,ABS_FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H);
#ifdef ENABLE_DEBUG
        printf("H[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_H, COL_IDX_H, shH(ROW_IDX_H, COL_IDX_H, FREQ_IDX).x, shH(ROW_IDX_H, COL_IDX_H, FREQ_IDX).y);
#endif
    }

    for(int32_t f = 0; f < N_ITER; ++f)
    {
        const uint32_t FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER);
        const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX;

        // A thread can process elements different from what it loaded, so wait for all threads in the thread block
        // to complete
        thisThrdBlk.sync();

        // Prefetch H for next iteration
        if((COL_IDX_H < N_COLS_H) && (f < (N_ITER - 1)))
        {
            const uint32_t NXT_FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + ((f + 1) * N_TONES_PER_ITER);
            const uint32_t NXT_ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + NXT_FREQ_IDX;
            shH(ROW_IDX_H, COL_IDX_H, currIdx ^ 1) =
                type_convert<TComplexCompute>(tH(ROW_IDX_H, COL_IDX_H, NXT_ABS_FREQ_IDX, chEqTimeInstIdx));

            // tDbg(ROW_IDX_H,COL_IDX_H,NXT_ABS_FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H);
#ifdef ENABLE_DEBUG
            printf("H[%d][%d][%d] = %f+j%f\n", NXT_ABS_FREQ_IDX, ROW_IDX_H, COL_IDX_H, shH(ROW_IDX_H, COL_IDX_H, NXT_FREQ_IDX).x, shH(ROW_IDX_H, COL_IDX_H, NXT_FREQ_IDX).y);
#endif
        }

        //---------------------------------------------------------------------------------------------------
        // Stage2: Compute the enhanced Gram matrix: M = H'*inv(Rww) and G = (H'*inv(Rww)*H + inv(Rxx))

        // Compute M = H'*inv(Rww): N_COLS_H x N_COLS_RWW = N_LAYERS x N_BS_ANTS
        shM(ROW_IDX_M, COL_IDX_M) = cuConj(shH(COL_IDX_M, ROW_IDX_M)) * invDiagReg;

        // Wait for matrix M computation to finish, before using it in computation of G
        thisThrdBlk.sync();

        // if((1 == f) && (COL_IDX_RWW < N_COLS_RWW)) tDbg(ROW_IDX_RWW,COL_IDX_RWW,PRB_IDX, chEqTimeInstIdx) = shRwwInv(ROW_IDX_RWW,COL_IDX_RWW);
        // tDbg(ROW_IDX_H,COL_IDX_H,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H,currIdx);
        // tDbg(ROW_IDX_M,COL_IDX_M,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shM(ROW_IDX_M,COL_IDX_M);

        // Compute G = (M*H + RxxInv)
        if(COL_IDX_G < N_COLS_G)
        {
            TComplexCompute G = cuGet<TComplexCompute>(0);

#pragma unroll
            for(uint32_t i = 0; i < N_ROWS_H; ++i)
            {
                G = cuCma(shM(ROW_IDX_G, i), shH(i, COL_IDX_G, currIdx), G);
            }

            if(ROW_IDX_G == COL_IDX_G)
            {
                G += ES_INV;
            }
            shG(ROW_IDX_G, COL_IDX_G) = G;

#ifdef ENABLE_DEBUG
            printf("After: M[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_M, COL_IDX_M, shM(ROW_IDX_M, COL_IDX_M).x, shM(ROW_IDX_M, COL_IDX_M).y);
            printf("G[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_G, COL_IDX_G, shG(ROW_IDX_G, COL_IDX_G).x, shG(ROW_IDX_G, COL_IDX_G).y);
#endif

            // tDbg(ROW_IDX_G,COL_IDX_G,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shG(ROW_IDX_G,COL_IDX_G));
        }

        // Initialize matrix I
        if(COL_IDX_I < N_COLS_I)
        {
            shI(ROW_IDX_I, COL_IDX_I) =
                (ROW_IDX_I != COL_IDX_I) ? cuGet<TComplexCompute>(0) : cuGet<TComplexCompute>(1);
        }

        // Wait for matrix G computation to finish, before using it in computation of Ginv
        thisThrdBlk.sync();

#ifdef ENABLE_DEBUG
        // A0
        for(uint32_t i = 0; i < N_ROWS_A; ++i)
        {
            if(THREAD_X_IDX < N_COLS_A)
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX));
        }
#endif

        //---------------------------------------------------------------------------------------------------
        // Stage3: Perform joint LU factorization
        // A = [ G | I | M ] -> [ U | Linv | F ]
        // where U = L\G, Linv = L\I, F = L\M

        // eq_mmse_coef_comp_high_mimo_kernel_v1: thread block size >> # of columns of augmented matrix
        // (i.e. (N_LAYERS * N_LAYERS) >> (2*N_LAYERS + N_BS_ANTS)). Thus use parallel version of the
        // factorization algorithm to cut down iteration count and increase active threads during sub-matrix
        // updates
        // luFactorizeIter<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);
        // luFactorizeParallel_v1<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);
        luFactorizeParallel_v2<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);

#ifdef ENABLE_DEBUG
        // A1
        for(uint32_t i = 0; i < N_ROWS_A; ++i)
        {
            if(THREAD_X_IDX < N_COLS_A)
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX));
        }
#endif
        //---------------------------------------------------------------------------------------------------
        // Stage4: Solve by back substitution, compute residual error covariance matrix Ree as the inverse
        // of Gram matrix: Ginv = Ree and the MMSE coefficient matrix C
        // Solve U*[ Ree | C ] = [ Linv | F ] for Ginv and C where Ginv = U\(Linv) and C = U\F

        backSub<TCompute, N_ROWS_U, N_COLS_U, N_ROWS_A, N_COLS_A>(thisThrdBlk, START_COL_OFFSET_REE, shU, shA);

#ifdef ENABLE_DEBUG
        // A2
        for(uint32_t i = 0; i < N_ROWS_A; ++i)
        {
            if(THREAD_X_IDX < N_COLS_A)
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX));
        }
#endif
        //--------------------------------------------------------------------------------------------------------
        // Stage5: Write the results (Ree and C) into device memory
        if(COL_IDX_C < N_COLS_C)
        {
            // Compute bias correction factor lambda and apply to coefficients
            // TCompute lambda = cuGet<TCompute>(1) / (cuGet<TCompute>(1) - cuReal(shRee(ROW_IDX_C, ROW_IDX_C)));
            TCompute one = cuGet<TCompute>(1);
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
            TCompute realRee = cuReal(shRee(ROW_IDX_C, ROW_IDX_C));
            if(realRee < one)
            {
                lambda = one / (one - realRee);
            }

            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT))
            {
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
            }

            tCoef(COL_IDX_C, FREQ_IDX, ROW_IDX_C, PRB_IDX) =
                type_convert<TComplexStorageOut>(shC(ROW_IDX_C, COL_IDX_C) * lambda);
        }

        if(THREAD_X_IDX < N_ROWS_REE)
        {
            // Compute ReeInv while applying bias correction
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX)) - cuGet<TCompute>(1);
            TCompute ree    = cuReal(shRee(THREAD_X_IDX, THREAD_X_IDX));
            TCompute one    = cuGet<TCompute>(1);
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);

            if( ree < one)
            {
                lambda = one / (one - ree);
            }

            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT))
            {
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
            }

            TCompute reeInv = one / (lambda * ree);

            // saturate error precision
            if(reeInv > static_cast<TCompute>(MAX_ERROR_PRECISION))
                reeInv = static_cast<TCompute>(MAX_ERROR_PRECISION);

            tReeDiagInv(FREQ_IDX, THREAD_X_IDX, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv);
        }

#ifdef ENABLE_DEBUG
        printf("C[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_C, COL_IDX_C, shC(ROW_IDX_C, COL_IDX_C).x, shC(ROW_IDX_C, COL_IDX_C).y);
#endif
        // thisThrdBlk.sync();
        currIdx ^= 1;
    }
}

// Equalization kernel for high order MIMO and per PRB
// This flavor uses fewer threads (as many needed as solve the joint LU/back substitution processing)
// {N_LAYERS, N_BS_ANTS} = {8,16}, {16,16}
// Inputs and outputs assumed to be column major
// dimBlock: (N_BS_ANTS*N_LAYERS, N_TONES_PER_ITER)
// dimGrid : ((CUPHY_N_TONES_PER_PRB/N_THRD_BLK_TONES), Nprb)
template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,        // # of BS antenna (# of rows in H matrix)  // used for static shared memory allocation
          uint32_t N_LAYERS,         // # of layers (# of cols in H matrix)
          uint32_t N_THRD_BLK_TONES, // # of frequency bins processed by a thread block
          uint32_t N_TONES_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block
__device__ void
eqMmseCoefCompHighMimoKernel_v2(puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqCoefCompDynDescr_t &dynDescr)
{
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u, N_LAYERS = %u, N_FREQ_BINS_PER_ITER = %u\n",
                           __PRETTY_FUNCTION__,
                           gridDim.x, gridDim.y, gridDim.z,
                           blockDim.x, blockDim.y, blockDim.z,
                           N_BS_ANTS,
                           N_LAYERS,
                           CUPHY_N_TONES_PER_PRB);

    // Early exit check
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be
    // processed by this thread block does not exist in the UE group
    const uint32_t PRB_IDX = blockIdx.y;
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];

    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];

    const uint16_t nPrb = drvdUeGrpPrms.nPrb;
    if(PRB_IDX >= nPrb) return;

    //--------------------------------------------------------------------------------------------------------
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    // clang-format off
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides       );// (N_BS_ANTS, N_LAYERS, NF, NH)
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides );// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH)
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides     );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH)
    tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides    );
    // clang-format on

    // set diagonal regularizer:
    bool   noiseRegFlag  = (drvdUeGrpPrms.eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE) ? true : false;
    float  invDiagReg    = noiseRegFlag ? drvdUeGrpPrms.invNoiseVarLin : INV_ZF_REGULARIZER;

    //--------------------------------------------------------------------------------------------------------
    // Dimensions

    // H is channel matrix
    // G is the enhanced Gram matrix
    // A is the augmented matrix, A = [ G | I | M ]

    // H  : Channel matrix
    constexpr uint32_t N_ROWS_H = N_BS_ANTS;
    constexpr uint32_t N_COLS_H = N_LAYERS;

    // M  : Intermediate matrix, M = H'*RwwInv
    constexpr uint32_t N_ROWS_M = N_COLS_H;   // N_LAYERS
    constexpr uint32_t N_COLS_M = N_BS_ANTS; // N_BS_ANTS

    // G  : Enhanced Gram matrix, G = H'*RwwInv*H + inv(Rxx)
    constexpr uint32_t N_ROWS_G = N_LAYERS;
    constexpr uint32_t N_COLS_G = N_LAYERS;

    // U  : Upper triangular matrix
    constexpr uint32_t N_ROWS_U = N_ROWS_G;
    constexpr uint32_t N_COLS_U = N_COLS_G;

    // I  : Identity matrix, I = G*Ginv
    constexpr uint32_t N_ROWS_I = N_ROWS_G;
    constexpr uint32_t N_COLS_I = N_COLS_G;

    // Ree: Residual error covariance matrix, Ree = Ginv
    constexpr uint32_t N_ROWS_REE = N_ROWS_G;
    // constexpr uint32_t N_COLS_REE = N_COLS_G;

    // C  : MMSE coefficient matrix, C = Ree*H'*RwwInv = Ree*M
    constexpr uint32_t N_ROWS_C = N_ROWS_REE;
    constexpr uint32_t N_COLS_C = N_COLS_M;

    // A  : Augmented result matrix, A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ginv | C ]
    constexpr uint32_t N_ROWS_A = N_ROWS_G;
    constexpr uint32_t N_COLS_A = N_COLS_G + N_COLS_I + N_COLS_M;

    // Column offsets to Ree (which is followed by C) matrix within the augmented matrix
    // which form the RHS of the back substition (and after back substitution the RHS is overwritten by the
    // unknowns being solved for)
    constexpr uint32_t START_COL_OFFSET_REE = N_COLS_U;

    constexpr int32_t N_ITER = N_THRD_BLK_TONES / N_TONES_PER_ITER;

    constexpr uint32_t N_INST = 2; // double buffering for pipelining

    const uint32_t N_THREADS_X = blockDim.x; // Number of threads needed to process one frequency bin
    // const uint32_t N_THREADS   = blockDim.x * blockDim.y; // N_TONES_PER_ITER == blockDim.y

    // Reciprocal of symbol energy
    const TCompute ES_INV = cuGet<TCompute>(1);

    //--------------------------------------------------------------------------------------------------------
    // Compute indices used for element access
    const uint32_t THREAD_X_IDX = threadIdx.x;
    // const uint32_t THREAD_IDX   = (threadIdx.y * blockDim.x) + threadIdx.x;

    // There are N_TONES_PER_ITER groups of threads with each group containing N_THREADS_X per group
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y;
    const uint32_t THRD_BLK_START_FREQ_OFFSET  = (blockIdx.x * N_THRD_BLK_TONES);
    const uint32_t THRD_GRP_START_FREQ_OFFSET  = THRD_BLK_START_FREQ_OFFSET + THRD_GRP_FREQ_OFFSET;
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB;

    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx;

    // const uint32_t ROW_IDX_RWW = THREAD_IDX % N_ROWS_RWW;
    // const uint32_t COL_IDX_RWW = THREAD_IDX / N_ROWS_RWW; // COL_IDX_RWW needs a bounds check (since N_THREADS > # of Rww elements)

    const uint32_t ROW_IDX_H = THREAD_X_IDX % N_ROWS_H;
    const uint32_t COL_IDX_H = THREAD_X_IDX / N_ROWS_H;

    const uint32_t ROW_IDX_I = THREAD_X_IDX % N_ROWS_I;
    // const uint32_t COL_IDX_I = THREAD_X_IDX / N_ROWS_I;

    // const uint32_t ROW_IDX_M = THREAD_X_IDX % N_ROWS_M;
    // const uint32_t COL_IDX_M = THREAD_X_IDX / N_ROWS_M;

    const uint32_t ROW_IDX_G = THREAD_X_IDX % N_ROWS_G;
    const uint32_t COL_IDX_G = THREAD_X_IDX / N_ROWS_G; // COL_IDX_G needs a bounds check (since N_THREADS_X > # of G elements)

    // const uint32_t ROW_IDX_REE = THREAD_X_IDX % N_ROWS_REE;
    // const uint32_t COL_IDX_REE = THREAD_X_IDX / N_ROWS_REE; // COL_IDX_REE needs a bounds check (since N_THREADS_X > # of Ree elements)

    const uint32_t ROW_IDX_C = THREAD_X_IDX % N_ROWS_C;
    const uint32_t COL_IDX_C = THREAD_X_IDX / N_ROWS_C;

    const uint32_t N_COLS_H_RD_PER_ITER = N_THREADS_X / N_ROWS_H;
    const uint32_t N_ITER_TO_RD_H       = div_round_up(N_COLS_H, N_COLS_H_RD_PER_ITER);

    const uint32_t N_COLS_G_COMPUTE_PER_ITER = N_THREADS_X / N_ROWS_G;
    const uint32_t N_ITER_TO_COMPUTE_G       = div_round_up(N_COLS_G, N_COLS_G_COMPUTE_PER_ITER);

    const uint32_t N_COLS_C_WR_PER_ITER = N_THREADS_X / N_ROWS_C;
    const uint32_t N_ITER_TO_WR_C       = div_round_up(N_COLS_C, N_COLS_C_WR_PER_ITER);

#ifdef ENABLE_DEBUG

    if((0 == blockIdx.x) && (0 == blockIdx.y) && (0 == blockIdx.z) && (0 == threadIdx.x) && (0 == threadIdx.y) && (0 == threadIdx.z))
    {
        printf("Addr: tH %lp  tReeDiagInv %lp tCoef %lp\n", tH.addr, tReeDiagInv.addr, tCoef.addr);

        printf("nPrb     : %d \n", nPrb);
        printf("tH          : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<const TComplexStorageIn*>(tH.addr)     , tH.strides[0]         , tH.strides[1]         , tH.strides[2]         , tH.strides[3]         );
        printf("tReeDiagInv : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<TStorageOut*>(tReeDiagInv.addr)        , tReeDiagInv.strides[0], tReeDiagInv.strides[1], tReeDiagInv.strides[2], tReeDiagInv.strides[3]);
        printf("tCoef       : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<TComplexStorageOut*>(tCoef.addr)       , tCoef.strides[0]      , tCoef.strides[1]      , tCoef.strides[2]      , tCoef.strides[3]      );
        // printf("tDbg    strides[0] %d strides[1] %d strides[2] %d\n", tDbg.strides[0], tDbg.strides[1], tDbg.strides[2]);
    }
#endif

    //--------------------------------------------------------------------------------------------------------
    // Shared memory allocation
    // H[N_TONES_PER_ITER*N_INST]

    // Shared memory contents as processing progresses:
    // A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ree | C ]

    constexpr uint32_t N_SMEM_ELEMS =
        (((N_ROWS_H + 1) * N_COLS_H * N_INST) + // (N_ROWS_H + 1) for SMEM padding to avoid bank conflicts
         (N_ROWS_A + 1) * N_COLS_A) *
            N_TONES_PER_ITER;

    __shared__ TComplexCompute smemBlk[N_SMEM_ELEMS];

    constexpr uint32_t                                         SMEM_START_OFFSET_H_BLK = 0;
    const uint32_t                                             SMEM_START_OFFSET_H     = SMEM_START_OFFSET_H_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_H + 1) * N_COLS_H * N_INST;
    block_3D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H, N_INST> shH(&smemBlk[SMEM_START_OFFSET_H]);

    constexpr uint32_t                                 SMEM_START_OFFSET_A_BLK = SMEM_START_OFFSET_H_BLK + N_TONES_PER_ITER * shH.num_elem();
    const uint32_t                                     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A;
    block_2D<TComplexCompute*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk[SMEM_START_OFFSET_A]);

    // SMEM overlay: A with [ G | I | M ]
    const uint32_t                                     SMEM_START_OFFSET_G = SMEM_START_OFFSET_A;
    block_2D<TComplexCompute*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk[SMEM_START_OFFSET_G]);

    const uint32_t                                     SMEM_START_OFFSET_I = SMEM_START_OFFSET_G + shG.num_elem();
    block_2D<TComplexCompute*, N_ROWS_I + 1, N_COLS_I> shI(&smemBlk[SMEM_START_OFFSET_I]);

    const uint32_t                                     SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem();
    block_2D<TComplexCompute*, N_ROWS_M + 1, N_COLS_M> shM(&smemBlk[SMEM_START_OFFSET_M]);

    // SMEM overlay: after LU - U replaces G, Linv replaces I and F replaces M
    auto& shU    = shG;
    auto& shLinv = shI;
    auto& shF    = shM;

    // SMEM overlay: after back substitution - Ree replaces Linv and C replaces F
    // (i.e. results are stored inplace)
    auto& shRee = shLinv;
    auto& shC   = shF;

    bool enableTdi = (0 != drvdUeGrpPrms.enablePuschTdi) ? true : false;

    //--------------------------------------------------------------------------------------------------------
    // Stage1: Load inputs
    thread_block const& thisThrdBlk = this_thread_block();

    // Prologue
    // Prefetch H into shared memory
    uint32_t       f            = 0;
    uint32_t       currIdx      = 0;
    const uint32_t FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER);
    const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX;

#pragma unroll
    for(uint32_t i = 0; i < N_ITER_TO_RD_H; ++i)
    {
        uint32_t iCol = i * N_COLS_H_RD_PER_ITER + COL_IDX_H;
        // All threads may not participate in the last iteration
        if(iCol < N_COLS_H)
        {
            shH(ROW_IDX_H, iCol, currIdx) = type_convert<TComplexCompute>(tH(ROW_IDX_H, iCol, ABS_FREQ_IDX, chEqTimeInstIdx));

#ifdef ENABLE_DEBUG
            printf("H[%d][%d] = %f+j%f\n", ROW_IDX_H, iCol, shH(ROW_IDX_H, iCol, currIdx).x, shH(ROW_IDX_H, iCol, currIdx).y);
#endif
        }
    }

    for(int32_t f = 0; f < N_ITER; ++f)
    {
        const uint32_t FREQ_IDX = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER);
        //const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX;

        // A thread can process elements different from what it loaded, so wait for all threads in the thread block
        // to complete
        thisThrdBlk.sync();

        // Prefetch H for next iteration
        if(f < (N_ITER - 1))
        {
            const uint32_t NXT_FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + ((f + 1) * N_TONES_PER_ITER);
            const uint32_t NXT_ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + NXT_FREQ_IDX;
#pragma unroll
            for(uint32_t i = 0; i < N_ITER_TO_RD_H; ++i)
            {
                uint32_t iCol = i * N_COLS_H_RD_PER_ITER + COL_IDX_H;
                // All threads may not participate in the last iteration
                if(iCol < N_COLS_H)
                {
                    shH(ROW_IDX_H, iCol, currIdx ^ 1) = type_convert<TComplexCompute>(tH(ROW_IDX_H, iCol, NXT_ABS_FREQ_IDX, chEqTimeInstIdx));

#ifdef ENABLE_DEBUG
                    printf("H[%d][%d] = %f+j%f\n", ROW_IDX_H, iCol, shH(ROW_IDX_H, iCol, currIdx ^ 1).x, shH(ROW_IDX_H, iCol, currIdx ^ 1).y);
#endif
                }
            }
        }

        //---------------------------------------------------------------------------------------------------
        // Stage2: Compute the enhanced Gram matrix: M = H'*inv(Rww) and G = (H'*inv(Rww)*H + inv(Rxx))

        // Compute M = H'*inv(Rww): N_COLS_H x N_BS_ANTS = N_LAYERS x N_BS_ANTS
        // Select a subset of the threads in the warp to access the columns of RwwInv and each thread computes one
        // column of M
        if(THREAD_X_IDX < N_BS_ANTS)
        {
            // Each thread computes one column of M
#pragma unroll
            for(uint32_t j = 0; j < N_COLS_H; ++j)
            {
               shM(j, THREAD_X_IDX) = cuConj(shH(THREAD_X_IDX, j, currIdx)) * invDiagReg;

#ifdef ENABLE_DEBUG
                printf("M[%d][%d] = %f+j%f\n", j, THREAD_X_IDX, shM(j, THREAD_X_IDX).x, shM(j, THREAD_X_IDX).y);
#endif
                // tDbg(j,THREAD_X_IDX,ABS_FREQ_IDX,chEqTimeInstIdx) =
                //    type_convert<TComplexStorageOut>(shM(j,THREAD_X_IDX));
            }
        }

        // Wait for matrix M computation to finish, before using it in computation of G
        thisThrdBlk.sync();

        // Compute G = (M*H + RxxInv): N_LAYERS x N_LAYERS
#pragma unroll
        for(uint32_t i = 0; i < N_ITER_TO_COMPUTE_G; ++i)
        {
            uint32_t iCol = i * N_COLS_G_COMPUTE_PER_ITER + COL_IDX_G;

            // All threads may not participate in the last iteration
            if((ROW_IDX_G < N_ROWS_G) && (iCol < N_COLS_G))
            {
                TComplexCompute G{};

#pragma unroll
                for(uint32_t elem = 0; elem < N_BS_ANTS; ++elem)
                {
                    G = cuCma(shM(ROW_IDX_G, elem), shH(elem, iCol, currIdx), G);
                }

                // Add Noise_pwr*inv(Rxx) to the diagonal of H'*H, inv(Rxx) is assumed to be unity
                if(ROW_IDX_G == iCol)
                {
                    G += ES_INV;
                }
                shG(ROW_IDX_G, iCol) = G;

#ifdef ENABLE_DEBUG
                printf("G[%d][%d] = %f+j%f\n", ROW_IDX_G, iCol, shG(ROW_IDX_G, iCol).x, shG(ROW_IDX_G, iCol).y);
#endif

                // tDbg(ROW_IDX_G,iCol,ABS_FREQ_IDX,chEqTimeInstIdx) =
                //   type_convert<TComplexStorageOut>(shG(ROW_IDX_G,iCol));
            }

            // Initialize matrix I (which has the same dimenison as G)
            if(iCol < N_COLS_I)
            {
                shI(ROW_IDX_I, iCol) =
                    (ROW_IDX_I != iCol) ? cuGet<TComplexCompute>(0) : cuGet<TComplexCompute>(1);
            }
        }

        // if((1 == f) && (COL_IDX_RWW < N_COLS_RWW)) tDbg(ROW_IDX_RWW,COL_IDX_RWW,PRB_IDX, chEqTimeInstIdx) = shRwwInv(ROW_IDX_RWW,COL_IDX_RWW);
        // tDbg(ROW_IDX_H,COL_IDX_H,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H,currIdx);
        // tDbg(ROW_IDX_M,COL_IDX_M,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shM(ROW_IDX_M,COL_IDX_M);

        // Wait for matrix G computation to finish, before using it in computation of Ginv
        thisThrdBlk.sync();

        //---------------------------------------------------------------------------------------------------
        // Stage3: Perform joint LU factorization
        // A = [ G | I | M ] -> [ U | Linv | F ]
        // where U = L\G, Linv = L\I, F = L\M

        // eq_mmse_coef_comp_high_mimo_kernel_v2: thread block has size == # of columns of augmented matrix
        // (thread block size = row length of augmented matrix = (2*N_LAYERS + N_BS_ANTS)).
        // Thus no benefit in using the parallel version of factorization algorithm (for sub-matrix updates)
        luFactorizeIter<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);
        // luFactorizeParallel_v1<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);
        // luFactorizeParallel_v2<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);

        //---------------------------------------------------------------------------------------------------
        // Stage4: Solve by back substitution, compute residual error covariance matrix Ree as the inverse
        // of Gram matrix: Ginv = Ree and the MMSE coefficient matrix C
        // Solve U*[ Ree | C ] = [ Linv | F ] for Ginv and C where Ginv = U\(Linv) and C = U\F

        backSub<TCompute, N_ROWS_U, N_COLS_U, N_ROWS_A, N_COLS_A>(thisThrdBlk, START_COL_OFFSET_REE, shU, shA);

        //--------------------------------------------------------------------------------------------------------
        // Stage5: Write the results (Ree and C) into device memory

#pragma unroll
        for(uint32_t i = 0; i < N_ITER_TO_WR_C; ++i)
        {
            uint32_t iCol = i * N_COLS_C_WR_PER_ITER + COL_IDX_C;

            // All threads may not participate in the last iteration
            if(iCol < N_COLS_C)
            {
                // Compute bias correction factor lambda and apply to coefficients
                // TCompute lambda = cuGet<TCompute>(1) / (cuGet<TCompute>(1) - cuReal(shRee(ROW_IDX_C, ROW_IDX_C)));
                TCompute one = cuGet<TCompute>(1);
                TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
                TCompute realRee = cuReal(shRee(ROW_IDX_C, ROW_IDX_C));
                if( realRee < one)
                {
                    lambda = one / (one - realRee);
                }

                if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT))
                {
                    lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
                }

                if (enableTdi) {
                    tCoef(iCol, PRB_IDX * 12 + FREQ_IDX, ROW_IDX_C, chEqTimeInstIdx) =
                        type_convert<TComplexStorageOut>(shC(ROW_IDX_C, iCol) * lambda);
                }
                else {
                    tCoef(iCol, FREQ_IDX, ROW_IDX_C, PRB_IDX) =
                        type_convert<TComplexStorageOut>(shC(ROW_IDX_C, iCol) * lambda);
                }
            }
        }

        if(THREAD_X_IDX < N_ROWS_REE)
        {
            // Compute ReeInv while applying bias correction
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX)) - cuGet<TCompute>(1);
            TCompute ree    = cuReal(shRee(THREAD_X_IDX, THREAD_X_IDX));
            TCompute one    = cuGet<TCompute>(1);
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);

            if( ree < one)
            {
                lambda = one / (one - ree);
            }

            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT))
            {
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
            }

            TCompute reeInv = one / (lambda * ree);

            // saturate error precision
            if(reeInv > static_cast<TCompute>(MAX_ERROR_PRECISION))
                reeInv = static_cast<TCompute>(MAX_ERROR_PRECISION);

            tReeDiagInv(FREQ_IDX, THREAD_X_IDX, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv);
        }

#ifdef ENABLE_DEBUG
        printf("C[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_C, COL_IDX_C, shC(ROW_IDX_C, COL_IDX_C).x, shC(ROW_IDX_C, COL_IDX_C).y);
#endif
        // thisThrdBlk.sync();
        currIdx ^= 1;
    }
}

// Equalization kernel for high order MIMO and per PRB
// This flavor uses fewer threads (as many needed as solve the joint LU/back substitution processing)
// {N_LAYERS, N_BS_ANTS} = {8,16}, {16,16}
// Inputs and outputs assumed to be column major
// dimBlock: (N_BS_ANTS*N_LAYERS, N_TONES_PER_ITER)
// dimGrid : ((CUPHY_N_TONES_PER_PRB/N_THRD_BLK_TONES), Nprb)
template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,        // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS,         // # of layers (# of cols in H matrix)
          uint32_t N_THRD_BLK_TONES, // # of frequency bins processed by a thread block
          uint32_t N_TONES_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block
__device__ void
eqMmseCoefCompHighMimoKernel_v3(puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqCoefCompDynDescr_t &dynDescr)
{

    // Early exit check
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be
    // processed by this thread block does not exist in the UE group
    const uint32_t PRB_IDX = blockIdx.y;
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];

    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];

    const uint16_t nPrb = drvdUeGrpPrms.nPrb;
    if(PRB_IDX >= nPrb) return;

    //--------------------------------------------------------------------------------------------------------
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;
    typedef float                                           TCompute32;
    typedef cuComplex                                       TComplexCompute32;

    // clang-format off
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides      );// (N_BS_ANTS, N_LAYERS, NF, NH)
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides);// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH)
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides      );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH)
    tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides       );
    // clang-format on

    // set diagonal regularizer:
    bool   noiseRegFlag  = (drvdUeGrpPrms.eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE) ? true : false;
    float  invDiagReg    = noiseRegFlag ? drvdUeGrpPrms.invNoiseVarLin : INV_ZF_REGULARIZER;
    //--------------------------------------------------------------------------------------------------------
    // Dimensions

    // H is channel matrix
    // G is the enhanced Gram matrix
    // A is the augmented matrix, A = [ G | I | M ]

    // H  : Channel matrix
    constexpr uint32_t N_ROWS_H = N_BS_ANTS;
    constexpr uint32_t N_COLS_H = N_LAYERS;

    // M  : Intermediate matrix, M = H'*RwwInv
    constexpr uint32_t N_ROWS_M = N_COLS_H;   // N_LAYERS
    constexpr uint32_t N_COLS_M = N_BS_ANTS; // N_BS_ANTS

    // G  : Enhanced Gram matrix, G = H'*RwwInv*H + inv(Rxx)
    constexpr uint32_t N_ROWS_G = N_LAYERS;
    constexpr uint32_t N_COLS_G = N_LAYERS;

    // U  : Upper triangular matrix
    constexpr uint32_t N_ROWS_U = N_ROWS_G;
    constexpr uint32_t N_COLS_U = N_COLS_G;

    // I  : Identity matrix, I = G*Ginv
    constexpr uint32_t N_ROWS_I = N_ROWS_G;
    constexpr uint32_t N_COLS_I = N_COLS_G;

    // Ree: Residual error covariance matrix, Ree = Ginv
    constexpr uint32_t N_ROWS_REE = N_ROWS_G;
    // constexpr uint32_t N_COLS_REE = N_COLS_G;

    // C  : MMSE coefficient matrix, C = Ree*H'*RwwInv = Ree*M
    constexpr uint32_t N_ROWS_C = N_ROWS_REE;
    constexpr uint32_t N_COLS_C = N_COLS_M;

    // A  : Augmented result matrix, A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ginv | C ]
    constexpr uint32_t N_ROWS_A = N_ROWS_G;
    constexpr uint32_t N_COLS_A = N_COLS_G + N_COLS_I + N_COLS_M;

    // Column offsets to Ree (which is followed by C) matrix within the augmented matrix
    // which form the RHS of the back substition (and after back substitution the RHS is overwritten by the
    // unknowns being solved for)
    constexpr uint32_t START_COL_OFFSET_REE = N_COLS_U;

    constexpr int32_t N_ITER = N_THRD_BLK_TONES / N_TONES_PER_ITER;

    constexpr uint32_t N_INST = 1; // double buffering for pipelining

    const uint32_t N_THREADS_X = blockDim.x; // Number of threads needed to process one frequency bin
    // const uint32_t N_THREADS   = blockDim.x * blockDim.y; // N_TONES_PER_ITER == blockDim.y

    // Reciprocal of symbol energy
    const TCompute ES_INV = cuGet<TCompute>(1);

    //--------------------------------------------------------------------------------------------------------
    // Compute indices used for element access
    const uint32_t THREAD_X_IDX = threadIdx.x;
    // const uint32_t THREAD_IDX   = (threadIdx.y * blockDim.x) + threadIdx.x;

    // There are N_TONES_PER_ITER groups of threads with each group containing N_THREADS_X per group
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y;
    const uint32_t THRD_BLK_START_FREQ_OFFSET  = (blockIdx.x * N_THRD_BLK_TONES);
    const uint32_t THRD_GRP_START_FREQ_OFFSET  = THRD_BLK_START_FREQ_OFFSET + THRD_GRP_FREQ_OFFSET;
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB;

    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx;

    // const uint32_t ROW_IDX_RWW = THREAD_IDX % N_ROWS_RWW;
    // const uint32_t COL_IDX_RWW = THREAD_IDX / N_ROWS_RWW; // COL_IDX_RWW needs a bounds check (since N_THREADS > # of Rww elements)

    const uint32_t ROW_IDX_H = THREAD_X_IDX % N_ROWS_H;
    const uint32_t COL_IDX_H = THREAD_X_IDX / N_ROWS_H;

    const uint32_t ROW_IDX_I = THREAD_X_IDX % N_ROWS_I;
    // const uint32_t COL_IDX_I = THREAD_X_IDX / N_ROWS_I;

    // const uint32_t ROW_IDX_M = THREAD_X_IDX % N_ROWS_M;
    // const uint32_t COL_IDX_M = THREAD_X_IDX / N_ROWS_M;

    const uint32_t ROW_IDX_G = THREAD_X_IDX % N_ROWS_G;
    const uint32_t COL_IDX_G = THREAD_X_IDX / N_ROWS_G; // COL_IDX_G needs a bounds check (since N_THREADS_X > # of G elements)

    // const uint32_t ROW_IDX_REE = THREAD_X_IDX % N_ROWS_REE;
    // const uint32_t COL_IDX_REE = THREAD_X_IDX / N_ROWS_REE; // COL_IDX_REE needs a bounds check (since N_THREADS_X > # of Ree elements)

    const uint32_t ROW_IDX_C = THREAD_X_IDX % N_ROWS_C;
    const uint32_t COL_IDX_C = THREAD_X_IDX / N_ROWS_C;

    const uint32_t N_COLS_H_RD_PER_ITER = N_THREADS_X / N_ROWS_H;
    const uint32_t N_ITER_TO_RD_H       = div_round_up(N_COLS_H, N_COLS_H_RD_PER_ITER);

    const uint32_t N_COLS_G_COMPUTE_PER_ITER = N_THREADS_X / N_ROWS_G;
    const uint32_t N_ITER_TO_COMPUTE_G       = div_round_up(N_COLS_G, N_COLS_G_COMPUTE_PER_ITER);

    const uint32_t N_COLS_C_WR_PER_ITER = N_THREADS_X / N_ROWS_C;
    const uint32_t N_ITER_TO_WR_C       = div_round_up(N_COLS_C, N_COLS_C_WR_PER_ITER);

    //--------------------------------------------------------------------------------------------------------
    // Shared memory allocation
    // H[N_TONES_PER_ITER*N_INST]

    // Shared memory contents as processing progresses:
    // A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ree | C ]

    constexpr uint32_t N_SMEM_BLK1_ELEMS =
        ((N_ROWS_H + 1) * N_COLS_H * N_INST) * N_TONES_PER_ITER; // (N_ROWS_H + 1) for SMEM padding to avoid bank conflicts

    constexpr uint32_t N_SMEM_BLK2_ELEMS =
        (N_ROWS_A + 1) * N_COLS_A * N_TONES_PER_ITER;

    // Two smem block, one for fp16 another for fp32
    __shared__ TComplexCompute smemBlk1[N_SMEM_BLK1_ELEMS];
    __shared__ TComplexCompute32 smemBlk2[N_SMEM_BLK2_ELEMS];

    constexpr uint32_t                                         SMEM_START_OFFSET_H_BLK = 0;
    const uint32_t                                             SMEM_START_OFFSET_H     = SMEM_START_OFFSET_H_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_H + 1) * N_COLS_H * N_INST;
    block_3D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H, N_INST> shH(&smemBlk1[SMEM_START_OFFSET_H]);

    constexpr uint32_t                                 SMEM_START_OFFSET_A_BLK = 0;
    const uint32_t                                     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A;
    // const uint32_t                                     SMEM_START_OFFSET_A     = 0;
    block_2D<TComplexCompute32*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk2[SMEM_START_OFFSET_A]);

    // SMEM overlay: A with [ G | I | M ]
    const uint32_t                                     SMEM_START_OFFSET_G = SMEM_START_OFFSET_A;
    block_2D<TComplexCompute32*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk2[SMEM_START_OFFSET_G]);

    const uint32_t                                     SMEM_START_OFFSET_I = SMEM_START_OFFSET_G + shG.num_elem();
    block_2D<TComplexCompute32*, N_ROWS_I + 1, N_COLS_I> shI(&smemBlk2[SMEM_START_OFFSET_I]);

    const uint32_t                                     SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem();
    block_2D<TComplexCompute32*, N_ROWS_M + 1, N_COLS_M> shM(&smemBlk2[SMEM_START_OFFSET_M]);

    // SMEM overlay: after LU - U replaces G, Linv replaces I and F replaces M
    auto& shU    = shG;
    auto& shLinv = shI;
    auto& shF    = shM;

    // SMEM overlay: after back substitution - Ree replaces Linv and C replaces F
    // (i.e. results are stored inplace)
    auto& shRee = shLinv;
    auto& shC   = shF;

    // cudaTextureObject_t rwwTexObj = statDescr.coefComp_tex;

    //--------------------------------------------------------------------------------------------------------
    // Stage1: Load inputs
    thread_block const& thisThrdBlk = this_thread_block();


    // Prologue
    // Prefetch H into shared memory
    uint32_t       currIdx      = 0;

    for(int32_t f = 0; f < N_ITER; ++f)
    {
        const uint32_t FREQ_IDX = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER);

        // Prefetch H for next iteration
        const uint32_t NXT_FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + ((f + 0) * N_TONES_PER_ITER);
        const uint32_t NXT_ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + NXT_FREQ_IDX;
// #pragma unroll
        for(uint32_t i = 0; i < N_ITER_TO_RD_H; ++i)
        {
            uint32_t iCol = i * N_COLS_H_RD_PER_ITER + COL_IDX_H;
            // All threads may not participate in the last iteration
            if(iCol < N_COLS_H)
            {
                shH(ROW_IDX_H, iCol, currIdx) = type_convert<TComplexCompute>(tH(ROW_IDX_H, iCol, NXT_ABS_FREQ_IDX, chEqTimeInstIdx));

#ifdef ENABLE_DEBUG
                printf("H[%d][%d] = %f+j%f\n", ROW_IDX_H, iCol, shH(ROW_IDX_H, iCol, currIdx ^ 1).x, shH(ROW_IDX_H, iCol, currIdx ^ 1).y);
#endif
            }
        }

        // A thread can process elements different from what it loaded, so wait for all threads in the thread block
        // to complete
        thisThrdBlk.sync();

        //---------------------------------------------------------------------------------------------------
        // Stage2: Compute the enhanced Gram matrix: M = H'*inv(Rww) and G = (H'*inv(Rww)*H + inv(Rxx))

        // Compute M = H'*inv(Rww): N_COLS_H x N_BS_ANTS = N_LAYERS x N_BS_ANTS
        // Select a subset of the threads in the warp to access the columns of RwwInv and each thread computes one
        // column of M
        if(THREAD_X_IDX < N_BS_ANTS)
        {
            // Each thread computes one column of M
#pragma unroll
            for(uint32_t j = 0; j < N_COLS_H; ++j)
            {
                shM(j, THREAD_X_IDX) = type_convert<TComplexCompute32>(cuConj(shH(THREAD_X_IDX, j, currIdx)) * invDiagReg);

#ifdef ENABLE_DEBUG
                printf("M[%d][%d] = %f+j%f\n", j, THREAD_X_IDX, shM(j, THREAD_X_IDX).x, shM(j, THREAD_X_IDX).y);
#endif
                // tDbg(j,THREAD_X_IDX,ABS_FREQ_IDX,chEqTimeInstIdx) =
                  //    type_convert<TComplexStorageOut>(shM(j,THREAD_X_IDX));
            }
        }

        // Wait for matrix M computation to finish, before using it in computation of G
        // thisThrdBlk.sync();
        __syncthreads();

        // Compute G = (M*H + RxxInv): N_LAYERS x N_LAYERS
#pragma unroll
        for(uint32_t i = 0; i < N_ITER_TO_COMPUTE_G; ++i)
        {
            uint32_t iCol = i * N_COLS_G_COMPUTE_PER_ITER + COL_IDX_G;

            // All threads may not participate in the last iteration
            if((ROW_IDX_G < N_ROWS_G) && (iCol < N_COLS_G))
            {
                TComplexCompute G{};
                // if (threadIdx.x == 0 && threadIdx.y==0 && blockIdx.x==0 && blockIdx.y==0) printf("G={%f, %f}, i=%d\n", (float)G.x, (float)G.y, i);

#pragma unroll
                for(uint32_t elem = 0; elem < N_BS_ANTS; ++elem)
                {
                    // TComplexCompute32 H32 = type_convert<TComplexCompute32>(shH(elem, iCol, currIdx));
                    // TComplexCompute32 M32 = shM(ROW_IDX_G, elem);
                    TComplexCompute M16 = type_convert<TComplexCompute>(__float22half2_rn(shM(ROW_IDX_G, elem)));
                    TComplexCompute H16 = shH(elem, iCol, currIdx);
                    G = cuCma(M16, H16, G);
                    // if (THREAD_X_IDX==55 && threadIdx.y==0 && blockIdx.x==0 && blockIdx.y==0 && f==0) {
                    //     printf("tid=%d, M={%f, %f}, H={%f, %f}    G[%d,%d]={%f, %f}, elem=%d, f=%d\n", THREAD_X_IDX, shM(ROW_IDX_G, elem).x, shM(ROW_IDX_G, elem).y, H32.x, H32.y, ROW_IDX_G, iCol, G.x, G.y, elem, f);
                    //     // printf("G={%f, %f}, elem=%d, f=%d\n", (float)G.x, (float)G.y, elem, f);
                    // }
                }

                // Add Noise_pwr*inv(Rxx) to the diagonal of H'*H, inv(Rxx) is assumed to be unity
                if(ROW_IDX_G == iCol)
                {
                    G += ES_INV;
                }
                shG(ROW_IDX_G, iCol) = type_convert<TComplexCompute32>(G);

#ifdef ENABLE_DEBUG
                printf("G[%d][%d] = %f+j%f\n", ROW_IDX_G, iCol, shG(ROW_IDX_G, iCol).x, shG(ROW_IDX_G, iCol).y);
#endif

                // tDbg(ROW_IDX_G,iCol,ABS_FREQ_IDX,chEqTimeInstIdx) =
                //   type_convert<TComplexStorageOut>(shG(ROW_IDX_G,iCol));
            }

            // Initialize matrix I (which has the same dimenison as G)
            if(iCol < N_COLS_I)
            {
                    if(N_COLS_I > 1)
                    {
                        shI(ROW_IDX_I, iCol) =
                        (ROW_IDX_I != iCol) ? cuGet<TComplexCompute32>(0) : cuGet<TComplexCompute32>(1);
                    }
                    else
                    {
                        shI(ROW_IDX_I, iCol) = cuGet<TComplexCompute32>(1);
                    }

            }
        }

        // if((1 == f) && (COL_IDX_RWW < N_COLS_RWW)) tDbg(ROW_IDX_RWW,COL_IDX_RWW,PRB_IDX, chEqTimeInstIdx) = shRwwInv(ROW_IDX_RWW,COL_IDX_RWW);
        // tDbg(ROW_IDX_H,COL_IDX_H,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H,currIdx);
        // tDbg(ROW_IDX_M,COL_IDX_M,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shM(ROW_IDX_M,COL_IDX_M);

        // Wait for matrix G computation to finish, before using it in computation of Ginv
        thisThrdBlk.sync();

        //---------------------------------------------------------------------------------------------------
        // Stage3: Perform joint LU factorization
        // A = [ G | I | M ] -> [ U | Linv | F ]
        // where U = L\G, Linv = L\I, F = L\M

        // eq_mmse_coef_comp_high_mimo_kernel_v2: thread block size == # of columns of augmented matrix
        // (thread block size = row length of augmented matrix = (2*N_LAYERS + N_BS_ANTS)).
        // Thus no benefit in using the parallel version of factorization algorithm (for sub-matrix updates)
        // if (threadIdx.y==0 && blockIdx.x==0 && blockIdx.y==0 && f==0) {
        //     printf("shA[0, %d]={%f, %f}\n", threadIdx.x, (float)shA(0, threadIdx.x).x, (float)shA(0, threadIdx.x).y);
        // }
        // if (threadIdx.x<64 && threadIdx.y==0 && blockIdx.x==0 && blockIdx.y==0 && f==0) {
        //     printf("shM[0, %d]={%f, %f}\n", threadIdx.x, (float)shM(0, threadIdx.x).x, (float)shM(0, threadIdx.x).y);
        // }
        luFactorizeIter<TCompute32, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);
        // if (threadIdx.y==0 && blockIdx.x==0 && blockIdx.y==0 && f==0) {
        //     printf("shA[0, %d]={%f, %f}\n", threadIdx.x, (float)shA(0, threadIdx.x).x, (float)shA(0, threadIdx.x).y);
        // }
        // luFactorizeParallel_v1<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);
        // luFactorizeParallel_v2<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);

        //---------------------------------------------------------------------------------------------------
        // Stage4: Solve by back substitution, compute residual error covariance matrix Ree as the inverse
        // of Gram matrix: Ginv = Ree and the MMSE coefficient matrix C
        // Solve U*[ Ree | C ] = [ Linv | F ] for Ginv and C where Ginv = U\(Linv) and C = U\F

        backSub<TCompute32, N_ROWS_U, N_COLS_U, N_ROWS_A, N_COLS_A>(thisThrdBlk, START_COL_OFFSET_REE, shU, shA);

        //--------------------------------------------------------------------------------------------------------
        // Stage5: Write the results (Ree and C) into device memory

#pragma unroll
        for(uint32_t i = 0; i < N_ITER_TO_WR_C; ++i)
        {
            uint32_t iCol = i * N_COLS_C_WR_PER_ITER + COL_IDX_C;

            // All threads may not participate in the last iteration
            if(iCol < N_COLS_C)
            {
                // Compute bias correction factor lambda and apply to coefficients
                // TCompute32 lambda = cuGet<TCompute32>(1) / (cuGet<TCompute32>(1) - type_convert<TCompute32>(cuReal(shRee(ROW_IDX_C, ROW_IDX_C))));
                TCompute32 one = cuGet<TCompute32>(1);
                TCompute32 lambda = static_cast<TCompute32>(MAX_BIAS_LIMIT);
                TCompute32 realRee = type_convert<TCompute32>(cuReal(shRee(ROW_IDX_C, ROW_IDX_C)));
                if(realRee < one)
                {
                    lambda = one / (one - realRee);
                }

                if(lambda > static_cast<TCompute32>(MAX_BIAS_LIMIT))
                {
                    lambda = static_cast<TCompute32>(MAX_BIAS_LIMIT);
                }

                tCoef(iCol, PRB_IDX * 12 + FREQ_IDX, ROW_IDX_C, chEqTimeInstIdx) =
                    type_convert<TComplexStorageOut>(shC(ROW_IDX_C, iCol) * lambda);
            }
        }

        if(THREAD_X_IDX < N_ROWS_REE)
        {
            // Compute ReeInv while applying bias correction
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX)) - cuGet<TCompute>(1);
            TCompute32 ree    = cuReal(shRee(THREAD_X_IDX, THREAD_X_IDX));
            TCompute32 one    = cuGet<TCompute>(1);
            TCompute32 lambda = static_cast<TCompute32>(MAX_BIAS_LIMIT);

            if( ree < one)
            {
                lambda = one / (one - ree);
            }

            if(lambda > static_cast<TCompute32>(MAX_BIAS_LIMIT))
            {
                lambda = static_cast<TCompute32>(MAX_BIAS_LIMIT);
            }

            TCompute32 reeInv = one / (lambda * ree);

            // saturate error precision
            if(reeInv > static_cast<TCompute32>(MAX_ERROR_PRECISION))
                reeInv = static_cast<TCompute32>(MAX_ERROR_PRECISION);

            tReeDiagInv(FREQ_IDX, THREAD_X_IDX, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv);
        }

#ifdef ENABLE_DEBUG
        printf("C[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_C, COL_IDX_C, shC(ROW_IDX_C, COL_IDX_C).x, shC(ROW_IDX_C, COL_IDX_C).y);
#endif
        // thisThrdBlk.sync();
        // currIdx ^= 1;
    }
}

#ifndef FAST_COMPILE
template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,        // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS,         // # of layers (# of cols in H matrix)
          uint32_t N_THRD_BLK_TONES, // # of frequency bins processed by a thread block
          uint32_t N_TONES_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block
__global__ void
eqMmseCoefCompHighMimoKernel(puschRxChEqStatDescr_t* pStatDescr, const __grid_constant__ puschRxChEqCoefCompDynDescr_t dynDescr)
{
  // Only for 64 ants
    if (N_BS_ANTS == 64)
    {
        eqMmseCoefCompHighMimoKernel_v3<TStorageIn,
                                        TStorageOut,
                                        TCompute,
                                        N_BS_ANTS,
                                        N_LAYERS,
                                        N_THRD_BLK_TONES,
                                        N_TONES_PER_ITER>(pStatDescr, dynDescr);
    }
    else
    // v1 has a better memory BW utilization (85% v1 vs 71% v2) but 4us (58us vs 62us) slower for 100MHz (273PRB) usecase
#if(EQ_COEF_COMP_H_MIMO_VER == 1)
  {
    eqMmseCoefCompHighMimoKernel_v1<TStorageIn,
                                    TStorageOut,
                                    TCompute,
                                    N_BS_ANTS,
                                    N_LAYERS,
                                    N_THRD_BLK_TONES,
                                    N_TONES_PER_ITER>(pStatDescr, dynDescr);
  }
#elif(EQ_COEF_COMP_H_MIMO_VER == 2)
  {
    eqMmseCoefCompHighMimoKernel_v2<TStorageIn,
                                    TStorageOut,
                                    TCompute,
                                    N_BS_ANTS,
                                    N_LAYERS,
                                    N_THRD_BLK_TONES,
                                    N_TONES_PER_ITER>(pStatDescr, dynDescr);
  }
#endif
}

// Equalization kernel for massive MIMO
// {N_LAYERS, N_BS_ANTS} = {16,64}
// Inputs and outputs assumed to be column major
// dimBlock: (N_BS_ANTS*N_LAYERS, N_TONES_PER_ITER)
// dimGrid : ((CUPHY_N_TONES_PER_PRB/N_THRD_BLK_TONES), Nprb)
template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,        // # of BS antenna (# of rows in H matrix)  // used in block_3D(). // used for too many instances requireing constant expressions.
          uint32_t N_LAYERS,         // # of layers (# of cols in H matrix)
          uint32_t N_THRD_BLK_TONES, // # of frequency bins processed by a thread block
          uint32_t N_TONES_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block

__global__ void
eqMmseCoefCompMassiveMimoKernel_v1(puschRxChEqStatDescr_t* pStatDescr, const __grid_constant__ puschRxChEqCoefCompDynDescr_t dynDescr)
{
    // Early exit check
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be
    // processed by this thread block does not exist in the UE group
    const uint32_t PRB_IDX = blockIdx.y;
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];

    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];

    const uint16_t nPrb = drvdUeGrpPrms.nPrb;
    if(PRB_IDX >= nPrb) return;

    //--------------------------------------------------------------------------------------------------------
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    // clang-format off
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides      );// (N_BS_ANTS, N_LAYERS, NF, NH)
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides);// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH)
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides      );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH)
    tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides       );
    // clang-format on

    // set diagonal regularizer:
    bool   noiseRegFlag  = (drvdUeGrpPrms.eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE) ? true : false;
    float  invDiagReg    = noiseRegFlag ? drvdUeGrpPrms.invNoiseVarLin : INV_ZF_REGULARIZER;

    // H is channel matrix
    // G is the enhanced Gram matrix
    // A is the augmented matrix, A = [ G | I | M ]

    //--------------------------------------------------------------------------------------------------------
    // Dimensions

    // H  : Channel matrix
    constexpr uint32_t N_ROWS_H = N_BS_ANTS;
    constexpr uint32_t N_COLS_H = N_LAYERS;

    // M  : Intermediate matrix, M = H'*RwwInv
    constexpr uint32_t N_ROWS_M = N_COLS_H;   // N_LAYERS
    constexpr uint32_t N_COLS_M = N_BS_ANTS; // N_BS_ANTS

    // G  : Enhanced Gram matrix, G = H'*RwwInv*H + inv(Rxx)
    constexpr uint32_t N_ROWS_G = N_LAYERS;
    constexpr uint32_t N_COLS_G = N_LAYERS;

    // U  : Upper triangular matrix
    constexpr uint32_t N_ROWS_U = N_ROWS_G;
    constexpr uint32_t N_COLS_U = N_COLS_G;

    // I  : Identity matrix, I = G*Ginv
    constexpr uint32_t N_ROWS_I = N_ROWS_G;
    constexpr uint32_t N_COLS_I = N_COLS_G;

    // Ree: Residual error covariance matrix, Ree = Ginv
    constexpr uint32_t N_ROWS_REE = N_ROWS_G;
    // constexpr uint32_t N_COLS_REE = N_COLS_G;

    // C  : MMSE coefficient matrix, C = Ree*H'*RwwInv = Ree*M
    constexpr uint32_t N_ROWS_C = N_ROWS_REE;
    constexpr uint32_t N_COLS_C = N_COLS_M;

    // A  : Augmented result matrix, A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ginv | C ]
    constexpr uint32_t N_ROWS_A = N_ROWS_G;
    constexpr uint32_t N_COLS_A = N_COLS_G + N_COLS_I + N_COLS_M;

    // Column offsets to Ree (which is followed by C) matrix within the augmented matrix
    // which form the RHS of the back substition (and after back substitution the RHS is overwritten by the
    // unknowns being solved for)
    constexpr uint32_t START_COL_OFFSET_REE = N_COLS_U;

    constexpr int32_t N_ITER = N_THRD_BLK_TONES / N_TONES_PER_ITER;

    constexpr uint32_t N_INST = 1; // buffering for pipelining

    const uint32_t N_THREADS_X = blockDim.x; // Number of threads needed to process one frequency bin
    // const uint32_t N_THREADS   = blockDim.x * blockDim.y; // N_TONES_PER_ITER == blockDim.y

    const uint32_t N_COLS_M_COMPUTE_PER_ITER = N_THREADS_X / N_ROWS_M;
    const uint32_t N_ITER_TO_COMPUTE_M       = div_round_up(N_COLS_M, N_COLS_M_COMPUTE_PER_ITER);

    const uint32_t N_COLS_G_COMPUTE_PER_ITER = N_THREADS_X / N_ROWS_G;
    const uint32_t N_ITER_TO_COMPUTE_G       = div_round_up(N_COLS_G, N_COLS_G_COMPUTE_PER_ITER);

    const uint32_t N_COLS_C_WR_PER_ITER = N_THREADS_X / N_ROWS_C;
    const uint32_t N_ITER_TO_WR_C       = div_round_up(N_COLS_C, N_COLS_C_WR_PER_ITER);

    // Reciprocal of symbol energy
    const TCompute ES_INV = cuGet<TCompute>(1);

    //--------------------------------------------------------------------------------------------------------
    // Compute indices used for element access
    const uint32_t THREAD_X_IDX = threadIdx.x;
    // const uint32_t THREAD_IDX   = (threadIdx.y * blockDim.x) + threadIdx.x;

    // There are N_TONES_PER_ITER groups of threads with each group containing N_THREADS_X per group
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y;
    const uint32_t THRD_BLK_START_FREQ_OFFSET  = (blockIdx.x * N_THRD_BLK_TONES);
    const uint32_t THRD_GRP_START_FREQ_OFFSET  = THRD_BLK_START_FREQ_OFFSET + THRD_GRP_FREQ_OFFSET;
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB;

    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx;

    // const uint32_t ROW_IDX_RWW = THREAD_IDX % N_ROWS_RWW;
    // const uint32_t COL_IDX_RWW = THREAD_IDX / N_ROWS_RWW; // COL_IDX_RWW needs a bounds check (since N_THREADS > # of Rww elements)

    // const uint32_t ROW_IDX_H = THREAD_X_IDX % N_ROWS_H;
    // const uint32_t COL_IDX_H = THREAD_X_IDX / N_ROWS_H;

    const uint32_t ROW_IDX_I = THREAD_X_IDX % N_ROWS_I;
    // const uint32_t COL_IDX_I = THREAD_X_IDX / N_ROWS_I;

    const uint32_t ROW_IDX_M = THREAD_X_IDX % N_ROWS_M;
    const uint32_t COL_IDX_M = THREAD_X_IDX / N_ROWS_M;

    const uint32_t ROW_IDX_G = THREAD_X_IDX % N_ROWS_G;
    const uint32_t COL_IDX_G = THREAD_X_IDX / N_ROWS_G; // COL_IDX_G needs a bounds check (since N_THREADS_X > # of G elements)

    // const uint32_t ROW_IDX_REE = THREAD_X_IDX % N_ROWS_REE;
    // const uint32_t COL_IDX_REE = THREAD_X_IDX / N_ROWS_REE; // COL_IDX_REE needs a bounds check (since N_THREADS_X > # of Ree elements)

    const uint32_t ROW_IDX_C = THREAD_X_IDX % N_ROWS_C;
    const uint32_t COL_IDX_C = THREAD_X_IDX / N_ROWS_C;

    //--------------------------------------------------------------------------------------------------------
    // Shared memory allocation
    // H[N_TONES_PER_ITER*N_INST]

    // Shared memory contents as processing progresses:
    // A = [ G | I | M ] -> [ U | Linv | F ] -> [ U | Ree | C ]

    constexpr uint32_t N_SMEM_ELEMS =
        (((N_ROWS_H + 1) * N_COLS_H * N_INST) + // (N_ROWS_H + 1) for SMEM padding to avoid bank conflicts
         (N_ROWS_A + 1) * N_COLS_A) *
        N_TONES_PER_ITER;

    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    __shared__ TComplexCompute smemBlk[N_SMEM_ELEMS];

#if 0
    constexpr uint32_t SMEM_START_OFFSET_RWW = 0;

    block_2D<TComplexCompute*, N_ROWS_RWW + 1, N_COLS_RWW> shRwwInv(&smemBlk[SMEM_START_OFFSET_RWW]);

    constexpr uint32_t SMEM_START_OFFSET_H_BLK = SMEM_START_OFFSET_RWW + shRwwInv.num_elem();
    const uint32_t     SMEM_START_OFFSET_H     = SMEM_START_OFFSET_H_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_H + 1) * N_COLS_H * N_INST;
#endif
    constexpr uint32_t SMEM_START_OFFSET_H_BLK = 0;
    const uint32_t     SMEM_START_OFFSET_H     = SMEM_START_OFFSET_H_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_H + 1) * N_COLS_H * N_INST;

    block_3D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H, N_INST> shH(&smemBlk[SMEM_START_OFFSET_H]);

    constexpr uint32_t SMEM_START_OFFSET_A_BLK = SMEM_START_OFFSET_H_BLK + N_TONES_PER_ITER * shH.num_elem();
    const uint32_t     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A;

    block_2D<TComplexCompute*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk[SMEM_START_OFFSET_A]);

    // SMEM overlay: A with [ G | I | M ]
    const uint32_t SMEM_START_OFFSET_G = SMEM_START_OFFSET_A;

    block_2D<TComplexCompute*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk[SMEM_START_OFFSET_G]);

    const uint32_t SMEM_START_OFFSET_I = SMEM_START_OFFSET_G + shG.num_elem();

    block_2D<TComplexCompute*, N_ROWS_I + 1, N_COLS_I>
        shI(&smemBlk[SMEM_START_OFFSET_I]);

    const uint32_t SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem();

    block_2D<TComplexCompute*, N_ROWS_M + 1, N_COLS_M>
        shM(&smemBlk[SMEM_START_OFFSET_M]);

    // SMEM overlay: after LU - U replaces G, Linv replaces I and F replaces M
    auto& shU    = shG;
    auto& shLinv = shI;
    auto& shF    = shM;

    // SMEM overlay: after back substitution - Ree replaces Linv and C replaces F
    // (i.e. results are stored inplace)
    auto& shRee = shLinv;
    auto& shC   = shF;

    //--------------------------------------------------------------------------------------------------------
    // Stage1: Load inputs
    thread_block const& thisThrdBlk = this_thread_block();

#ifdef ENABLE_DEBUG
    if(0 != blockIdx.x) return;
#endif

    // Prologue
    // Prefetch H for first iteration
    uint32_t f       = 0;
    uint32_t currIdx = 0;

    const uint32_t FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER);
    const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX;

    block_2D<const typename complex_from_scalar<TStorageIn>::type*, N_ROWS_H, N_COLS_H> srcH(tH.addr + tH.offset(0, 0, ABS_FREQ_IDX, chEqTimeInstIdx));
    block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H>                                  dstH(&shH(0, 0, currIdx));
    cmplxMatLoad<TStorageIn, TCompute, N_ROWS_H, N_COLS_H>(thisThrdBlk, srcH, dstH);

    for(int32_t f = 0; f < N_ITER; ++f)
    {
        const uint32_t FREQ_IDX = THRD_GRP_START_FREQ_OFFSET + (f * N_TONES_PER_ITER);
        //const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX;

        // A thread can process elements different from what it loaded, so wait for all threads in the thread block
        // to complete
        thisThrdBlk.sync();

        // Prefetch H for next iteration
        if(f < (N_ITER - 1))
        {
            const uint32_t NXT_FREQ_IDX     = THRD_GRP_START_FREQ_OFFSET + ((f + 1) * N_TONES_PER_ITER);
            const uint32_t NXT_ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + NXT_FREQ_IDX;

            block_2D<const typename complex_from_scalar<TStorageIn>::type*, N_ROWS_H, N_COLS_H> srcH(tH.addr + tH.offset(0, 0, NXT_ABS_FREQ_IDX, chEqTimeInstIdx));
            block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H>                                  dstH(&shH(0, 0, currIdx ^ 1));
            cmplxMatLoad<TStorageIn, TCompute, N_ROWS_H, N_COLS_H>(thisThrdBlk, srcH, dstH);
        }

        //---------------------------------------------------------------------------------------------------
        // Stage2: Compute the enhanced Gram matrix: M = H'*inv(Rww) and G = (H'*inv(Rww)*H + inv(Rxx))

        // Compute M = H'*inv(Rww): N_COLS_H x N_BS_ANTS = N_LAYERS x N_BS_ANTS
#pragma unroll
        for(uint32_t i = 0; i < N_ITER_TO_COMPUTE_M; ++i)
        {
            uint32_t iCol = i * N_COLS_M_COMPUTE_PER_ITER + COL_IDX_M;
            // All threads may not participate in the last iteration
            if((ROW_IDX_M < N_ROWS_M) && (iCol < N_COLS_M))
            {
                TComplexCompute prod{};

                // Compute H'*inv(Rww)
#pragma unroll
                for(uint32_t elem = 0; elem < N_BS_ANTS; ++elem)
                {
                    prod += cuConj(shH(elem, ROW_IDX_M, currIdx)) * invDiagReg;
                }
                shM(ROW_IDX_M, iCol) = prod;

#ifdef ENABLE_DEBUG
                printf("M[%d][%d] = %f+j%f\n", ROW_IDX_M, iCol, shM(ROW_IDX_M, iCol).x, shM(ROW_IDX_M, iCol).y);
#endif
            }
        }

        // Wait for matrix M computation to finish, before using it in computation of G
        thisThrdBlk.sync();

        // if((1 == f) && (COL_IDX_RWW < N_COLS_RWW)) tDbg(ROW_IDX_RWW,COL_IDX_RWW,PRB_IDX, chEqTimeInstIdx) = shRwwInv(ROW_IDX_RWW,COL_IDX_RWW);
        // tDbg(ROW_IDX_H,COL_IDX_H,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H,currIdx);
        // tDbg(ROW_IDX_M,COL_IDX_M,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shM(ROW_IDX_M,COL_IDX_M);

        // Compute G = (M*H + RxxInv): N_LAYERS x N_LAYERS
#pragma unroll
        for(uint32_t i = 0; i < N_ITER_TO_COMPUTE_G; ++i)
        {
            uint32_t iCol = i * N_COLS_G_COMPUTE_PER_ITER + COL_IDX_G;

            // All threads may not participate in the last iteration
            if((ROW_IDX_G < N_ROWS_G) && (iCol < N_COLS_G))
            {
                TComplexCompute G{};

#pragma unroll
                for(uint32_t elem = 0; elem < N_BS_ANTS; ++elem)
                {
                    G = cuCma(shM(ROW_IDX_G, elem), shH(elem, iCol, currIdx), G);
                }

                // Add Noise_pwr*inv(Rxx) to the diagonal of H'*H, inv(Rxx) is assumed to be unity
                if(ROW_IDX_G == iCol)
                {
                    G += ES_INV;
                }
                shG(ROW_IDX_G, iCol) = G;

#ifdef ENABLE_DEBUG
                printf("G[%d][%d] = %f+j%f\n", ROW_IDX_G, iCol, shG(ROW_IDX_G, iCol).x, shG(ROW_IDX_G, iCol).y);
#endif

                // tDbg(ROW_IDX_G,iCol,ABS_FREQ_IDX,chEqTimeInstIdx) =
                //   type_convert<TComplexStorageOut>(shG(ROW_IDX_G,iCol));
            }

            // Initialize matrix I (which has the same dimenison as G)
            if(iCol < N_COLS_I)
            {
                shI(ROW_IDX_I, iCol) =
                    (ROW_IDX_I != iCol) ? cuGet<TComplexCompute>(0) : cuGet<TComplexCompute>(1);
            }
        }

        // Wait for matrix G computation to finish, before using it in computation of Ginv
        thisThrdBlk.sync();

#ifdef ENABLE_DEBUG
        // A0
        for(uint32_t i = 0; i < N_ROWS_A; ++i)
        {
            if(THREAD_X_IDX < N_COLS_A)
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX));
        }
#endif

        //---------------------------------------------------------------------------------------------------
        // Stage3: Perform joint LU factorization
        // A = [ G | I | M ] -> [ U | Linv | F ]
        // where U = L\G, Linv = L\I, F = L\M

        // eq_mmse_coef_comp_massive_mimo_kernel_v1: thread block size >> # of columns of augmented matrix
        // (i.e. (N_LAYERS * N_LAYERS) >> (2*N_LAYERS + N_BS_ANTS)). Thus use parallel version of the
        // factorization algorithm to cut down iteration count and increase active threads during sub-matrix
        // updates
        // luFactorizeIter<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);
        luFactorizeParallel_v2<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);
#ifdef ENABLE_DEBUG
        // A1
        for(uint32_t i = 0; i < N_ROWS_A; ++i)
        {
            if(THREAD_X_IDX < N_COLS_A)
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX));
        }
#endif

        //---------------------------------------------------------------------------------------------------
        // Stage4: Solve by back substitution, compute residual error covariance matrix Ree as the inverse
        // of Gram matrix: Ginv = Ree and the MMSE coefficient matrix C
        // Solve U*[ Ree | C ] = [ Linv | F ] for Ginv and C where Ginv = U\(Linv) and C = U\F

        backSub<TCompute, N_ROWS_U, N_COLS_U, N_ROWS_A, N_COLS_A>(thisThrdBlk, START_COL_OFFSET_REE, shU, shA);
#ifdef ENABLE_DEBUG
        // A2
        for(uint32_t i = 0; i < N_ROWS_A; ++i)
        {
            if(THREAD_X_IDX < N_COLS_A)
                tDbg(i, THREAD_X_IDX, THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(shA(i, THREAD_X_IDX));
        }
#endif

        //--------------------------------------------------------------------------------------------------------
        // Stage5: Write the results (Ree and C) into device memory
#pragma unroll
        for(uint32_t i = 0; i < N_ITER_TO_WR_C; ++i)
        {
            uint32_t iCol = i * N_COLS_C_WR_PER_ITER + COL_IDX_C;

            // All threads may not participate in the last iteration
            if(iCol < N_COLS_C)
            {
                // Compute bias correction factor lambda and apply to coefficients
                // TCompute lambda = cuGet<TCompute>(1) / (cuGet<TCompute>(1) - cuReal(shRee(ROW_IDX_C, ROW_IDX_C)));
                TCompute one = cuGet<TCompute>(1);
                TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
                TCompute realRee = cuReal(shRee(ROW_IDX_C, ROW_IDX_C));
                if(realRee < one)
                {
                    lambda = one / (one - realRee);
                }

                if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT))
                {
                    lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
                }

                tCoef(iCol, PRB_IDX * 12 + FREQ_IDX, ROW_IDX_C, chEqTimeInstIdx) =
                    type_convert<TComplexStorageOut>(shC(ROW_IDX_C, iCol) * lambda);
            }
        }

        if(THREAD_X_IDX < N_ROWS_REE)
        {
            // Compute ReeInv while applying bias correction
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX)) - cuGet<TCompute>(1);
            TCompute ree    = cuReal(shRee(THREAD_X_IDX, THREAD_X_IDX));
            TCompute one    = cuGet<TCompute>(1);
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);

            if( ree < one)
            {
                lambda = one / (one - ree);
            }

            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT))
            {
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
            }

            TCompute reeInv = one / (lambda * ree);

            // saturate error precision
            if(reeInv > static_cast<TCompute>(MAX_ERROR_PRECISION))
                reeInv = static_cast<TCompute>(MAX_ERROR_PRECISION);

            tReeDiagInv(FREQ_IDX, THREAD_X_IDX, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv);
        }

#ifdef ENABLE_DEBUG
        printf("C[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_C, COL_IDX_C, shC(ROW_IDX_C, COL_IDX_C).x, shC(ROW_IDX_C, COL_IDX_C).y);
#endif
        currIdx ^= 1;
    }
}
#endif

// Equalizer coefficient compute kernel for low order MIMO per PRB
// {N_LAYERS, N_BS_ANTS} = {1,2}, {2,2}, {1,4}, {2,4}, {4,4}, {1,8}, {2,8} and {4,8}
// Inputs and outputs assumed to be column major
// dimBlock: (8,N_FREQ_BINS_PER_ITER) for N_LAYERS = 2, N_BS_ANTS = 4; (32,N_FREQ_BINS_PER_ITER) for N_LAYERS = 4, N_BS_ANTS = 8
//           N_FREQ_BINS_PER_ITER = 4
//           Essentially, there are N_FREQ_BINS_PER_ITER group of threads, each thread group contains:
//           8 threads for N_LAYERS = 2 and 32 threads for N_LAYERS = 4
// dimGrid : Nprb
template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,            // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS,             // # of layers (# of cols in H matrix)  // used for static shared allocation
          uint32_t N_FREQ_BINS_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block
__device__ void
eqLegacyMmseCoefCompLowMimoKernel(const puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqCoefCompDynDescr_t &dynDescr, typename complex_from_scalar<TCompute>::type *smemBlk)
{
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u, N_LAYERS = %u, N_FREQ_BINS_PER_ITER = %u\n",
                           __PRETTY_FUNCTION__,
                           gridDim.x, gridDim.y, gridDim.z,
                           blockDim.x, blockDim.y, blockDim.z,
                           N_BS_ANTS,
                           N_LAYERS,
                           N_FREQ_BINS_PER_ITER);

    // Early exit check
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be
    // processed by this thread block does not exist in the UE group
    const uint32_t PRB_IDX = blockIdx.x;
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.y];

    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];

    const uint16_t nPrb = drvdUeGrpPrms.nPrb;
    if(PRB_IDX >= nPrb) return;

    //--------------------------------------------------------------------------------------------------------
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    // clang-format off
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides       );// (N_BS_ANTS, N_LAYERS, NF, NH)
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides );// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH)
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides     );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH)
    tensor_ref<const TComplexStorageIn> tCfoEst    (drvdUeGrpPrms.tInfoCfoEst.pAddr     , drvdUeGrpPrms.tInfoCfoEst.strides    ); // (MAX_ND_SUPPORTED, N_LAYERS)
    tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides    );
    // clang-format on

    // set diagonal regularizer:
    bool   noiseRegFlag  = (drvdUeGrpPrms.eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE) ? true : false;
    float  invDiagReg    = noiseRegFlag ? drvdUeGrpPrms.invNoiseVarLin : INV_ZF_REGULARIZER;

    uint8_t* dmrsSymLoc = drvdUeGrpPrms.dmrsSymLoc;

    //--------------------------------------------------------------------------------------------------------
    // Dimensions

    // H  : Channel matrix
    constexpr uint32_t N_ROWS_H = N_BS_ANTS;
    constexpr uint32_t N_COLS_H = N_LAYERS;

    // M  : Intermediate matrix, M = H'*RwwInv
    constexpr uint32_t N_ROWS_M = N_COLS_H;   // N_LAYERS
    constexpr uint32_t N_COLS_M = N_BS_ANTS; // N_BS_ANTS

    // G  : Enhanced Gram matrix, G = H'*RwwInv*H + inv(Rxx)
    constexpr uint32_t N_ROWS_G = N_LAYERS;
    constexpr uint32_t N_COLS_G = N_LAYERS;

    // DU : Upper Triangular + Diagonal matrix in G = U'*(D*U)
    // constexpr uint32_t N_ROWS_DU = N_ROWS_G;
    // constexpr uint32_t N_COLS_DU = N_COLS_G;

    // Ree: Residual error covariance matrix, Ree = GInv
    constexpr uint32_t N_ROWS_REE = N_ROWS_G;
    constexpr uint32_t N_COLS_REE = N_COLS_G;

    // C  : MMSE coefficient matrix, C = Ree*H'*RwwInv = Ree*M
    constexpr uint32_t N_ROWS_C = N_ROWS_REE;
    constexpr uint32_t N_COLS_C = N_COLS_M;

    // I  : Identity matrix, I = G*GInv
    constexpr uint32_t N_ROWS_I = N_ROWS_G;
    constexpr uint32_t N_COLS_I = N_COLS_G;

    // J  : Intermediate matrix used in Ree = GInv computation, J = D*U*GInv
    // constexpr uint32_t N_ROWS_J = N_ROWS_DU;
    // constexpr uint32_t N_COLS_J = N_COLS_G;

    // K  : Intermediate matrix used in C (MMSE coefficients) computation, K = D*U*C
    // constexpr uint32_t N_ROWS_K = N_ROWS_DU;
    // constexpr uint32_t N_COLS_K = N_COLS_C;

    // A  : Augmented result matrix, A = [I | M] -> [J | K] -> [Ree | C]
    constexpr uint32_t N_ROWS_A = N_ROWS_I;
    constexpr uint32_t N_COLS_A = N_COLS_I + N_COLS_M;

    // Need to compute:
    // Residual error covariance matrix Ree = GInv and
    // MMSE coefficients C = Ree*H'*RwwInv = Ree*M

    // a. Factorize G = U'*D*U (transforms G to DU)

    // G*GInv = I => U'*D*U*GInv = I
    // C = Ree*M = GInv*M => G*C = M => U'*D*U*C = M

    // concatenating the two problems:
    // U'*D*U*[GInv | C] = [I | M]

    // Set D*U*GInv = J, D*U*C = K
    // b. Forward substitution : U'*[J    | K] = [I | M], solve for J and K
    // c. Backward substitution: DU*[GInv | C] = [J | K], solve for GInv and C

    // const uint32_t N_THREADS_X = blockDim.x;
    // const uint32_t N_THREADS = blockDim.x * blockDim.y; // N_FREQ_BINS_PER_ITER == blockDim.y

    static_assert(N_LAYERS <= N_BS_ANTS, "Recevied layer count should atmost equal base station antenna count");
    static_assert(0 == (CUPHY_N_TONES_PER_PRB % N_FREQ_BINS_PER_ITER), "Number of freq bins processed per iter must be a multiple of PRB size");
    constexpr uint32_t N_ITER_PER_PRB = CUPHY_N_TONES_PER_PRB / N_FREQ_BINS_PER_ITER;

    // Reciprocal of symbol energy
    const TCompute ES_INV = cuGet<TCompute>(1);

    //--------------------------------------------------------------------------------------------------------
    // Compute indices used for element access
    const uint32_t THREAD_X_IDX = threadIdx.x;
    // const uint32_t THREAD_IDX   = (threadIdx.y * blockDim.x) + threadIdx.x;

    // There are N_FREQ_BINS_PER_ITER groups of threads with each group containing N_THREADS_X per group
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y;
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB;

    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx;

    // const uint32_t ROW_IDX_RWW = THREAD_IDX % N_ROWS_RWW;
    // const uint32_t COL_IDX_RWW = THREAD_IDX / N_ROWS_RWW; // COL_IDX_RWW needs a bounds check (since N_THREADS > # of Rww elements)

    const uint32_t ROW_IDX_H = THREAD_X_IDX % N_ROWS_H;
    const uint32_t COL_IDX_H = THREAD_X_IDX / N_ROWS_H;

    const uint32_t ROW_IDX_I = THREAD_X_IDX % N_ROWS_I;
    const uint32_t COL_IDX_I = THREAD_X_IDX / N_ROWS_I;

    const uint32_t ROW_IDX_M = THREAD_X_IDX % N_ROWS_M;
    const uint32_t COL_IDX_M = THREAD_X_IDX / N_ROWS_M;

    const uint32_t ROW_IDX_G = THREAD_X_IDX % N_ROWS_G;
    const uint32_t COL_IDX_G = THREAD_X_IDX / N_ROWS_G; // COL_IDX_G needs a bounds check (since N_THREADS_X > # of G elements)

    // const uint32_t ROW_IDX_REE = THREAD_X_IDX % N_ROWS_REE;
    // const uint32_t COL_IDX_REE = THREAD_X_IDX / N_ROWS_REE; // COL_IDX_REE needs a bounds check (since N_THREADS_X > # of Ree elements)

    const uint32_t ROW_IDX_C = THREAD_X_IDX % N_ROWS_C;
    const uint32_t COL_IDX_C = THREAD_X_IDX / N_ROWS_C;

    //--------------------------------------------------------------------------------------------------------
    // Shared memory allocation

    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    // H overlays C (note: while H and C both have the same size they have different dimensions. Since
    // N_COLS_C > N_COLS_H, padding the rows of C by 1 makes C bigger overall, thus H start is aligned to C
    // start boundary and not vice-versa)
    constexpr uint32_t                                                        SMEM_START_OFFSET_C_BLK = 0;
    block_3D<TComplexCompute*, N_ROWS_C + 1, N_COLS_C, CUPHY_N_TONES_PER_PRB> shMemBlkC(&smemBlk[SMEM_START_OFFSET_C_BLK]);

    constexpr uint32_t                                     SMEM_START_OFFSET_REE_DIAG_BLK = SMEM_START_OFFSET_C_BLK + shMemBlkC.num_elem();
    block_2D<TCompute*, N_ROWS_REE, CUPHY_N_TONES_PER_PRB> shMemBlkReeDiag(reinterpret_cast<TCompute*>(&smemBlk[SMEM_START_OFFSET_REE_DIAG_BLK]));

    const uint32_t                SMEM_START_OFFSET_DINV_BLK = SMEM_START_OFFSET_REE_DIAG_BLK + shMemBlkReeDiag.num_elem();
    const uint32_t                SMEM_START_OFFSET_DINV     = SMEM_START_OFFSET_DINV_BLK + THRD_GRP_FREQ_OFFSET * N_LAYERS;
    block_1D<TCompute*, N_LAYERS> shDInv(reinterpret_cast<TCompute*>(&smemBlk[SMEM_START_OFFSET_DINV]));

    const uint32_t                                     SMEM_START_OFFSET_G_BLK = SMEM_START_OFFSET_DINV_BLK + N_FREQ_BINS_PER_ITER * shDInv.num_elem();
    const uint32_t                                     SMEM_START_OFFSET_G     = SMEM_START_OFFSET_G_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_G + 1) * N_COLS_G;
    block_2D<TComplexCompute*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk[SMEM_START_OFFSET_G]);

    const uint32_t                                     SMEM_START_OFFSET_A_BLK = SMEM_START_OFFSET_G_BLK + N_FREQ_BINS_PER_ITER * shG.num_elem();
    const uint32_t                                     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A;
    block_2D<TComplexCompute*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk[SMEM_START_OFFSET_A]);

    // I and M overlay on A
    const uint32_t                                     SMEM_START_OFFSET_I = SMEM_START_OFFSET_A;
    block_2D<TComplexCompute*, N_ROWS_I + 1, N_COLS_I> shI(&smemBlk[SMEM_START_OFFSET_I]);

    const uint32_t                                     SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem();
    block_2D<TComplexCompute*, N_ROWS_M + 1, N_COLS_M> shM(&smemBlk[SMEM_START_OFFSET_M]);

    // SMEM overlays
    auto& shDU = shG; // G and DU have the same dimension

    bool     enableCfoCorrection = (0 != drvdUeGrpPrms.enableCfoCorrection) ? true : false;
    uint8_t* pUeGrpLayerToUeIdx  = drvdUeGrpPrms.ueGrpLayerToUeIdx;
    const uint16_t dmrsMaxLen = drvdUeGrpPrms.dmrsMaxLen;

    // Overlays on A: A = [I | M] -> [J | K] -> [Ree | C]
    // I, J and Ree have the same dimension and are overlaid
    // M, K and C have the same dimension and are overlaid
    // auto& shJ   = shI;
    // auto& shRee = shJ;

    // auto& shK   = shM;
    // auto& shC   = shK;

    thread_block const& thisThrdBlk = this_thread_block();

#ifdef ENABLE_DEBUG
    if(0 != blockIdx.x) return;
#endif


#ifdef ENABLE_DEBUG
     if((0 == blockIdx.x) && (0 == blockIdx.z) && (0 == threadIdx.x) && (0 == threadIdx.y) && (0 == threadIdx.z))
     printf("%s\n grid = (%u %u %u) block = (%u %u %u) blockIdx.y %d UE_GRP_IDX %d hetCfgUeGrpMap[0] %d hetCfgUeGrpMap[1] %d hetCfgUeGrpMap[2] %d\n", __PRETTY_FUNCTION__, gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z, blockIdx.y, UE_GRP_IDX, dynDescr.hetCfgUeGrpMap[0], dynDescr.hetCfgUeGrpMap[1], dynDescr.hetCfgUeGrpMap[2]);

     if((0 == blockIdx.x) && (0 == blockIdx.y) && (0 == blockIdx.z) && (0 == threadIdx.x) && (0 == threadIdx.y) && (0 == threadIdx.z))
     {
         printf("Addr: tH %lp tReeDiagInv %lp tCoef %lp\n", tH.addr, tReeDiagInv.addr, tCoef.addr);

         printf("nPrb     : %d \n", nPrb);
         printf("tH          : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<const TComplexStorageIn*>(tH.addr)     , tH.strides[0]         , tH.strides[1]         , tH.strides[2]         , tH.strides[3]         );
         printf("tReeDiagInv : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<TStorageOut*>(tReeDiagInv.addr)        , tReeDiagInv.strides[0], tReeDiagInv.strides[1], tReeDiagInv.strides[2], tReeDiagInv.strides[3]);
         printf("tCoef       : addr %lp strides[0] %d strides[1] %d strides[2] %d strides[3] %d\n", static_cast<TComplexStorageOut*>(tCoef.addr)       , tCoef.strides[0]      , tCoef.strides[1]      , tCoef.strides[2]      , tCoef.strides[3]      );
         // printf("tDbg    strides[0] %d strides[1] %d strides[2] %d\n", tDbg.strides[0], tDbg.strides[1], tDbg.strides[2]);
     }
#endif

    //--------------------------------------------------------------------------------------------------------
    // 1. Prefetch H into shared memory

    // Read H for whole PRB in one burst. Each N_THREADS_X group of threads can read one H matrix
#pragma unroll
    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f)
    {
        const uint32_t FREQ_IDX     = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET);
        const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX;

        // SMEM overlay, align H start to C start boundary
        const uint32_t                                     SMEM_START_OFFSET_C = SMEM_START_OFFSET_C_BLK + FREQ_IDX * (N_ROWS_C + 1) * N_COLS_C;
        const uint32_t                                     SMEM_START_OFFSET_H = SMEM_START_OFFSET_C;
        block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H> shH(&smemBlk[SMEM_START_OFFSET_H]);

        if(COL_IDX_H < N_COLS_H)
        {
            // If needed, scale channel estimates by CFO correction
            if(enableCfoCorrection && (chEqTimeInstIdx > 0))
            {
                shH(ROW_IDX_H, COL_IDX_H) =
                        cuCmul(type_convert<TComplexCompute>(tH(ROW_IDX_H, COL_IDX_H, ABS_FREQ_IDX, chEqTimeInstIdx)),
                        type_convert<TComplexCompute>(tCfoEst(dmrsSymLoc[chEqTimeInstIdx *dmrsMaxLen], pUeGrpLayerToUeIdx[COL_IDX_H])));
            }
            else
            {
                shH(ROW_IDX_H, COL_IDX_H) =
                    type_convert<TComplexCompute>(tH(ROW_IDX_H, COL_IDX_H, ABS_FREQ_IDX, chEqTimeInstIdx));
            }

            // tDbg(ROW_IDX_H,COL_IDX_H,ABS_FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H);
#ifdef ENABLE_DEBUG
            printf("H[%d][%d][%d] = %f+j%f\n", ABS_FREQ_IDX, ROW_IDX_H, COL_IDX_H, shH(ROW_IDX_H, COL_IDX_H).x, shH(ROW_IDX_H, COL_IDX_H).y);
#endif
        }
    }

    // Wait for loads to complete. Thread(s) processing an entry of H may not be the same ones loading
    // it
    __syncthreads();

    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f)
    {
        const uint32_t FREQ_IDX = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET);

        const uint32_t                                     SMEM_START_OFFSET_C = SMEM_START_OFFSET_C_BLK + FREQ_IDX * (N_ROWS_C + 1) * N_COLS_C;
        block_2D<TComplexCompute*, N_ROWS_C + 1, N_COLS_C> shCRes(&smemBlk[SMEM_START_OFFSET_C]);

        // SMEM overlay, align H start to C start boundary
        const uint32_t                                     SMEM_START_OFFSET_H = SMEM_START_OFFSET_C;
        block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H> shH(&smemBlk[SMEM_START_OFFSET_H]);

        //---------------------------------------------------------------------------------------------------
        // 2. Compute enhanced Gram matrix: G = (H'*RwwInv*H + RxxInv)



        // Compute intermediate matrix M = H'*RwwInv
        if(COL_IDX_M < N_COLS_M)
        {
            shM(ROW_IDX_M, COL_IDX_M) = cuConj(shH(COL_IDX_M, ROW_IDX_M)) * invDiagReg;
        }

        // Wait for matrix M computation to finish, before using it in computation of G
        __syncthreads();

        // if((1 == f) && (COL_IDX_RWW < N_COLS_RWW)) tDbg(ROW_IDX_RWW,COL_IDX_RWW,PRB_IDX, chEqTimeInstIdx) = shRwwInv(ROW_IDX_RWW,COL_IDX_RWW);
        // tDbg(ROW_IDX_H,COL_IDX_H,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shH(ROW_IDX_H,COL_IDX_H);
        // tDbg(ROW_IDX_M,COL_IDX_M,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shM(ROW_IDX_M,COL_IDX_M);

        // Compute G = (M*H + RxxInv)
        if(COL_IDX_G < N_COLS_G)
        {
            TComplexCompute G = cuGet<TComplexCompute>(0);

#pragma unroll
            for(uint32_t i = 0; i < N_ROWS_H; ++i)
            {
                G = cuCma(shM(ROW_IDX_G, i), shH(i, COL_IDX_G), G);
            }

            if(ROW_IDX_G == COL_IDX_G)
            {
                G += ES_INV;
            }
            shG(ROW_IDX_G, COL_IDX_G) = G;

#ifdef ENABLE_DEBUG
            printf("After: M[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_M, COL_IDX_M, shM(ROW_IDX_M, COL_IDX_M).x, shM(ROW_IDX_M, COL_IDX_M).y);
            printf("G[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_G, COL_IDX_G, shG(ROW_IDX_G, COL_IDX_G).x, shG(ROW_IDX_G, COL_IDX_G).y);
#endif

            // tDbg(ROW_IDX_G,COL_IDX_G,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shG(ROW_IDX_G,COL_IDX_G);
        }

        // Wait for matrix G computation to finish, before using it in computation of GInv
        __syncthreads();

        //-----------------------------------------------------------------------------------------------
        // 3. Compute residual error covariance matrix Ree as the inverse of Gram matrix: GInv = Ree

        // 3a. LDL factorization: G = U'*D*U
        // Single threaded section (only N_FREQ_BINS_PER_ITER threads are active inside the if condition)

        if(0 == THREAD_X_IDX)
        {
#pragma unroll
            for(int32_t i = 0; i < N_LAYERS; ++i)
            {
                // compute ith diagonal entry of diagonal matrix D
                TCompute sum1 = cuGet<TCompute>(0);
                for(int32_t j = 0; j < i; ++j)
                {
                    sum1 += cuReal(shDU(j, j)) * cuReal(cuCmul(cuConj(shDU(j, i)), shDU(j, i)));

#ifdef ENABLE_DEBUG
                    printf("FREQ_IDX %d Row %d Iter %d DU[%d][%d][%d] = %f+j%f, DU[%d][%d][%d] = %f+j%f, sum1 = %f\n", FREQ_IDX, i, j, FREQ_IDX, j, j, shDU(j, j).x, shDU(j, j).y, FREQ_IDX, j, i, shDU(j, i).x, shDU(j, i).y, sum1);
#endif
                }
                shDU(i, i) = cuGet<TComplexCompute>(cuReal(shG(i, i)) - sum1);
                shDInv(i)  = cuGet<TCompute>(1) / cuReal(shDU(i, i));

                // tDbg(i,i,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shDU(i,i);

#ifdef ENABLE_DEBUG
                printf("DU[%d][%d][%d] = %f+j%f, DInv[%d] = %f\n", FREQ_IDX, i, i, shDU(i, i).x, shDU(i, i).y, i, shDInv(i));
#endif
                // compute upper diagonal elements of ith row of matrix U (U is an upper triangular matrix)
                for(int32_t j = i + 1; j < N_LAYERS; ++j)
                {
                    TComplexCompute sum2 = cuGet<TComplexCompute>(0);
                    for(int32_t k = 0; k < i; ++k)
                    {
                        sum2 += cuCmul(cuConj(shDU(k, i)), shDU(k, j)) * cuReal(shDU(k, k));
                    }
                    shDU(i, j) = (shG(i, j) - sum2) * shDInv(i);

                    // tDbg(i,j,THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shDU(i,j);
#ifdef ENABLE_DEBUG
                    printf("FREQ_IDX %d Row %d Col %d DU[%d][%d][%d] = %f+j%f, sum2 = %f+j%f\n", FREQ_IDX, i, j, FREQ_IDX, i, j, shDU(i, j).x, shDU(i, j).y, sum2.x, sum2.y);
#endif
                }
            }
        }

        if(COL_IDX_I < N_COLS_I)
        {
            shI(ROW_IDX_I, COL_IDX_I) =
                (ROW_IDX_I != COL_IDX_I) ? cuGet<TComplexCompute>(0) : cuGet<TComplexCompute>(1);
        }

        // Wait for LDL factorization to complete
        __syncthreads();

#ifdef ENABLE_DEBUG
        for(int32_t i = 0; i < N_ROWS_A; ++i)
        {
            const uint32_t COL_IDX_A = THREAD_X_IDX;
            if((COL_IDX_A < N_COLS_A) && (0 == FREQ_IDX)) printf("A[%d][%d][%d] = %f+j%f\n", FREQ_IDX, i, COL_IDX_A, shA(i, COL_IDX_A).x, shA(i, COL_IDX_A).y);
        }

        if((COL_IDX_I < N_COLS_I) && (0 == FREQ_IDX)) printf("I[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_I, COL_IDX_I, shI(ROW_IDX_I, COL_IDX_I).x, shI(ROW_IDX_I, COL_IDX_I).y);
        if((COL_IDX_M < N_COLS_M) && (0 == FREQ_IDX)) printf("M[%d][%d][%d] = %f+j%f\n", FREQ_IDX, ROW_IDX_M, COL_IDX_M, shM(ROW_IDX_M, COL_IDX_M).x, shM(ROW_IDX_M, COL_IDX_M).y);
#endif

        // 3b. Forward substitution: U'*[J | K] = [I | M], solve for J, K
        const uint32_t COL_IDX_A = THREAD_X_IDX;
        if(COL_IDX_A < N_COLS_A)
        {
#pragma unroll
            for(int32_t i = 0; i < N_LAYERS; ++i)
            {
                // Compute row i of intermediate matrices J, K
                TComplexCompute sum = cuGet<TComplexCompute>(0);
                for(int32_t j = 0; j < i; ++j)
                {
                    sum = cuCma(cuConj(shDU(j, i)) , shA(j, COL_IDX_A), sum);
                }

                shA(i, COL_IDX_A) = shA(i, COL_IDX_A) - sum;
                // tDbg(i, COL_IDX_A, THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shA(i, COL_IDX_A);
            }
        }

        // Wait for Forward substitution to complete
        __syncthreads();

        // 3c. Backward substitution: D*U*[GInv | C] = [J | K], solve for GInv, C
        if(COL_IDX_A < N_COLS_A)
        {
#pragma unroll
            for(int32_t i = N_LAYERS - 1; i >= 0; --i)
            {
                // Compute a row of intermediate matrices J, K
                TComplexCompute sum = cuGet<TComplexCompute>(0);
                for(int32_t j = i + 1; j < N_LAYERS; ++j)
                {
                    sum = cuCma(shA(j, COL_IDX_A), shDU(i, j), sum);
                }

                shA(i, COL_IDX_A) = (shA(i, COL_IDX_A) * shDInv(i)) - sum;
                // tDbg(i, COL_IDX_A, THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shA(i, COL_IDX_A);

#ifdef ENABLE_DEBUG
                printf("A[%d][%d][%d] = %f+j%f\n", FREQ_IDX, i, COL_IDX_A, shA(i, COL_IDX_A).x, shA(i, COL_IDX_A).y);
#endif

                // Store results to be available for writes later
                if((COL_IDX_A >= N_COLS_REE) && (COL_IDX_A < N_COLS_A))
                {
                    const uint32_t COL_IDX_C_DERIVED = COL_IDX_A - N_COLS_REE;
                    shCRes(i, COL_IDX_C_DERIVED)     = shA(i, COL_IDX_A);
                    // tDbg(i, COL_IDX_C_DERIVED, THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx) = shA(i, COL_IDX_A);//  shCRes(i, COL_IDX_C_DERIVED);

#ifdef ENABLE_DEBUG
                    if((0 == blockIdx.x) && (4 == FREQ_IDX)) printf("C[%d][%d][%d] = %f+j%f\n", FREQ_IDX, i, COL_IDX_C_DERIVED, shCRes(i, COL_IDX_C_DERIVED).x, shCRes(i, COL_IDX_C_DERIVED).y);
#endif
                }
                if(COL_IDX_A == i)
                {
                    shMemBlkReeDiag(i, FREQ_IDX) = cuReal(shA(i, i));
                    // shMemBlkReeDiag(i, FREQ_IDX) = cuGet<TCompute>(1)/(cuReal(shA(i, i)));
                    // tDbg(i, THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx).x = shMemBlkReeDiag(i, FREQ_IDX);
                    // tDbg(i, THRD_BLK_ABS_START_FREQ_IDX+FREQ_IDX, chEqTimeInstIdx).y = 0;
#ifdef ENABLE_DEBUG
                    if((0 == blockIdx.x) && (4 == FREQ_IDX)) printf("ReeDiag[%d][%d] = %f\n", FREQ_IDX, i, shMemBlkReeDiag(i));
#endif
                }
            }
        }

        // Wait for Ree = GInv to be computed
        __syncthreads();
    }

    //--------------------------------------------------------------------------------------------------------
    // 5. Apply bias correction and write MMSE coefficients out to global memory

    // Write C for whole PRB in one burst. Each N_THREADS_X group of threads can write one C matrix
#pragma unroll
    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f)
    {
        const uint32_t FREQ_IDX = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET);

        if(COL_IDX_C < N_COLS_C)
        {
            // Compute bias correction factor lambda and apply to coefficients
            // TCompute lambda = cuGet<TCompute>(1) / (cuGet<TCompute>(1) - shMemBlkReeDiag(ROW_IDX_C, FREQ_IDX));
            TCompute one = cuGet<TCompute>(1);
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);;
            if(shMemBlkReeDiag(ROW_IDX_C, FREQ_IDX) < one)
            {
                lambda = one / (one - shMemBlkReeDiag(ROW_IDX_C, FREQ_IDX));
            }

            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT))
            {
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
            }

            tCoef(COL_IDX_C, FREQ_IDX, ROW_IDX_C, PRB_IDX, chEqTimeInstIdx) =
                type_convert<TComplexStorageOut>(shMemBlkC(ROW_IDX_C, COL_IDX_C, FREQ_IDX) * lambda);

#ifdef ENABLE_DEBUG
            printf("C[%d][%d][%d][%d] = %f+j%f\n", PRB_IDX, FREQ_IDX, ROW_IDX_C, COL_IDX_C, shMemBlkC(ROW_IDX_C, COL_IDX_C, FREQ_IDX).x, shMemBlkC(ROW_IDX_C, COL_IDX_C, FREQ_IDX).y);
#endif
        }
        if(THREAD_X_IDX < N_ROWS_REE)
        {
            // Compute ReeInv while applying bias correction
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX)) - cuGet<TCompute>(1);
            TCompute ree    = shMemBlkReeDiag(THREAD_X_IDX, FREQ_IDX);
            TCompute one    = cuGet<TCompute>(1);
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);

            if( ree < one)
            {
                lambda = one / (one - ree);
            }

            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT))
            {
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
            }

            TCompute reeInv = one / (lambda * ree);

            // saturate error precision
            if(reeInv > static_cast<TCompute>(MAX_ERROR_PRECISION))
                reeInv = static_cast<TCompute>(MAX_ERROR_PRECISION);

            tReeDiagInv(FREQ_IDX, THREAD_X_IDX, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv);
            //drvdUeGrpPrms.noiseVarForDtx = CUPHY_NOISE_RATIO_LEGACYMMSE*CUPHY_NOISE_REGULARIZER; //used for DTX detection when MMSEIRC and noise-interference estimation are not applied
        }
    }

    // thisThrdBlk.sync();
}

template <typename TComplexCompute,
          typename TCompute,
          int N_LAYERS> __device__ __forceinline__ void
computeLDL(block_2D<TComplexCompute*, N_LAYERS + 1, N_LAYERS>& shG,     // shG: Holds the input Hermitian matrix to be factorized
           block_1D<TCompute*, N_LAYERS>&                      shDInv,  // shDInv: Stores the inverse of the diagonal elements of D for efficient scaling during factorization
           const uint32_t                                     lane)
{
    // shDU is in-place storage for the current Hermitian factorization;
    // it holds both the unit upper triangular matrix (U) and diagonal D in an LDL^H factorization.
    auto& shDU = shG;

//    // fully sequential version ==========================================
//     if(0 == lane)
//     {
// #pragma unroll
//         for(int32_t i = 0; i < N_LAYERS; ++i)
//         {
//             // compute ith diagonal entry of diagonal matrix D
//             TCompute sum1 = cuGet<TCompute>(0);
//             for(int32_t j = 0; j < i; ++j)
//             {
//                 sum1 += cuReal(shDU(j, j) * cuReal(cuCmul(cuConj(shDU(j, i)), shDU(j, i))));
//             }
//             shDU(i, i) = cuGet<TComplexCompute>(cuReal(shG(i, i)) - sum1);
//             shDInv(i)  = cuGet<TCompute>(1) / cuReal(shDU(i, i));
//
//             // compute upper diagonal elements of ith row of matrix U (U is an upper triangular matrix)
//             for(int32_t j = i + 1; j < N_LAYERS; ++j)
//             {
//                 TComplexCompute sum2 = cuGet<TComplexCompute>(0);
//                 for(int32_t k = 0; k < i; ++k)
//                 {
//                     sum2 += type_convert<TComplexCompute>(cuCmul(cuConj(shDU(k, i)), shDU(k, j)) * cuReal(shDU(k, k)));
//                 }
//                 shDU(i, j) = (shG(i, j) - sum2) * shDInv(i);
//             }
//         }
//     }
//    //====================================================================

#pragma unroll
    for (int i = 0; i < N_LAYERS; ++i)
    {
        // diagonal
        if (lane == 0)
        {
            TCompute sum1 = cuGet<TCompute>(0);
#pragma unroll
            for (int j = 0; j < i; ++j)
            {
                sum1 += cuReal(shDU(j, j) * cuReal(cuCmul(cuConj(shDU(j, i)), shDU(j, i))));
            }
            shDU(i, i) = cuGet<TComplexCompute>(cuReal(shG(i, i)) - sum1);
            shDInv(i)  = cuGet<TCompute>(1) / cuReal(shDU(i, i));
        }

        __syncwarp();

        // upper row updates (multi-threaded)
        const int numActiveLanes = N_LAYERS - (i + 1);

        if (lane < numActiveLanes)
        {
#pragma unroll 1
            for (int j = i + 1 + lane; j < int(N_LAYERS); j += numActiveLanes)
            {
                TComplexCompute sum2 = cuGet<TComplexCompute>(0);
                for(int32_t k = 0; k < i; ++k)
                {
                    sum2 += type_convert<TComplexCompute>(cuCmul(cuConj(shDU(k, i)), shDU(k, j)) * cuReal(shDU(k, k)));
                }
                shDU(i, j) = (shG(i, j) - sum2) * shDInv(i);
            }
        }

        __syncwarp(); // finish row i before moving to i+1
    }

}

// Equalizer coefficient compute kernel for low order MIMO per PRB
// {N_LAYERS, N_BS_ANTS} = {1,2}, {2,2}, {1,4}, {2,4}, {4,4}, {1,8}, {2,8} and {4,8}
// Inputs and outputs assumed to be column major
// dimBlock: (8,N_FREQ_BINS_PER_ITER) for N_LAYERS = 2, N_BS_ANTS = 4; (32,N_FREQ_BINS_PER_ITER) for N_LAYERS = 4, N_BS_ANTS = 8
//           N_FREQ_BINS_PER_ITER = 4
//           Essentially, there are N_FREQ_BINS_PER_ITER group of threads, each thread group contains:
//           8 threads for N_LAYERS = 2 and 32 threads for N_LAYERS = 4
// dimGrid : Nprb
template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,            // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS,             // # of layers (# of cols in H matrix)
          uint32_t N_FREQ_BINS_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block
__device__ void
eqMmseIrcCoefCompLowMimoKernel(const puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqCoefCompDynDescr_t &dynDescr, typename complex_from_scalar<TCompute>::type *smemBlk)
{
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u, N_LAYERS = %u, N_FREQ_BINS_PER_ITER = %u\n",
                           __PRETTY_FUNCTION__,
                           gridDim.x, gridDim.y, gridDim.z,
                           blockDim.x, blockDim.y, blockDim.z,
                           N_BS_ANTS,
                           N_LAYERS,
                           N_FREQ_BINS_PER_ITER);

    // Early exit check
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be
    // processed by this thread block does not exist in the UE group
    const uint32_t PRB_IDX = blockIdx.x;
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.y];

    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];

    const uint16_t nPrb = drvdUeGrpPrms.nPrb;
    if(PRB_IDX >= nPrb) return;

    //--------------------------------------------------------------------------------------------------------
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    // clang-format off
    tensor_ref<const TComplexStorageIn> tH         (drvdUeGrpPrms.tInfoHEst.pAddr       , drvdUeGrpPrms.tInfoHEst.strides       );// (N_BS_ANTS, N_LAYERS, NF, NH)
    tensor_ref<const TComplexStorageIn> tLwwInv    (drvdUeGrpPrms.tInfoLwInv.pAddr      , drvdUeGrpPrms.tInfoLwInv.strides      );// (N_BS_ANTS, N_BS_ANTS, N_PRB)
    tensor_ref<TStorageOut>             tReeDiagInv(drvdUeGrpPrms.tInfoReeDiagInv.pAddr , drvdUeGrpPrms.tInfoReeDiagInv.strides );// (N_SC, N_LAYERS, N_PRB, NH)   // (N_LAYERS, NF, NH)
    tensor_ref<TComplexStorageOut>      tCoef      (drvdUeGrpPrms.tInfoEqCoef.pAddr     , drvdUeGrpPrms.tInfoEqCoef.strides     );// (N_SC, N_LAYERS, N_BS_ANTS, N_PRB, NH) // (N_LAYERS, N_BS_ANTS, NF, NH)
    tensor_ref<const TComplexStorageIn> tCfoEst    (drvdUeGrpPrms.tInfoCfoEst.pAddr     , drvdUeGrpPrms.tInfoCfoEst.strides    ); // (MAX_ND_SUPPORTED, N_LAYERS)
    //tensor_ref<TComplexStorageOut>      tDbg       (drvdUeGrpPrms.tInfoChEqDbg.pAddr    , drvdUeGrpPrms.tInfoChEqDbg.strides    );

    // clang-format on

    uint8_t* dmrsSymLoc = drvdUeGrpPrms.dmrsSymLoc;

    //--------------------------------------------------------------------------------------------------------
    // Dimensions

    // H  : Channel matrix
    constexpr uint32_t N_ROWS_H = N_BS_ANTS;
    constexpr uint32_t N_COLS_H = N_LAYERS;

    // LwwInv: Inverse cholesky factor of Noise-interference covariance matrix
    constexpr uint32_t N_ROWS_LWW_INV = N_BS_ANTS;
    constexpr uint32_t N_COLS_LWW_INV = N_BS_ANTS;

    // N  : Intermediate matrix, N = LwwInv*H
    constexpr uint32_t N_ROWS_N = N_BS_ANTS; // = N_ROWS_LWW_INV;
    constexpr uint32_t N_COLS_N = N_LAYERS;  // = N_COLS_H;

    // M  : Intermediate matrix, M = N'*LwwInv
    constexpr uint32_t N_ROWS_M = N_LAYERS;         // = N_COLS_N;
    constexpr uint32_t N_COLS_M = N_BS_ANTS;        // = N_COLS_LWW_INV;

    // G  : Enhanced Gram matrix, G = N'*N + inv(Rxx)
    constexpr uint32_t N_ROWS_G = N_LAYERS;
    constexpr uint32_t N_COLS_G = N_LAYERS;

    // DU : Upper Triangular + Diagonal matrix in G = U'*(D*U)
    // constexpr uint32_t N_ROWS_DU = N_ROWS_G;
    // constexpr uint32_t N_COLS_DU = N_COLS_G;

    // Ree: Residual error covariance matrix, Ree = GInv
    constexpr uint32_t N_ROWS_REE = N_LAYERS; // = N_ROWS_G;
    constexpr uint32_t N_COLS_REE = N_LAYERS; // = N_COLS_G;

    // C  : MMSE coefficient matrix, C = Ree*N'*LwwInv = Ree*M
    constexpr uint32_t N_ROWS_C = N_LAYERS;     // = N_ROWS_REE;
    constexpr uint32_t N_COLS_C = N_BS_ANTS;    // = N_COLS_M;

    // I  : Identity matrix, I = G*GInv
    constexpr uint32_t N_ROWS_I = N_LAYERS; // = N_ROWS_G;
    constexpr uint32_t N_COLS_I = N_LAYERS; // = N_COLS_G;

    // J  : Intermediate matrix used in Ree = GInv computation, J = D*U*GInv
    // constexpr uint32_t N_ROWS_J = N_ROWS_DU;
    // constexpr uint32_t N_COLS_J = N_COLS_G;

    // K  : Intermediate matrix used in C (MMSE coefficients) computation, K = D*U*C
    // constexpr uint32_t N_ROWS_K = N_ROWS_DU;
    // constexpr uint32_t N_COLS_K = N_COLS_C;

    // A  : Augmented result matrix, A = [I | M] -> [J | K] -> [Ree | C]
    constexpr uint32_t N_ROWS_A = N_LAYERS;             // = N_ROWS_I;
    constexpr uint32_t N_COLS_A = N_LAYERS + N_BS_ANTS; // = N_COLS_I + N_COLS_M;

    // Need to compute:
    // Residual error covariance matrix Ree = GInv and
    // MMSE coefficients C = Ree*N'*LwwInv = Ree*M

    // a. Factorize G = U'*D*U (transforms G to DU)

    // G*GInv = I => U'*D*U*GInv = I
    // C = Ree*M = GInv*M => G*C = M => U'*D*U*C = M

    // concatenating the two problems:
    // U'*D*U*[GInv | C] = [I | M]

    // Set D*U*GInv = J, D*U*C = K
    // b. Forward substitution : U'*[J    | K] = [I | M], solve for J and K
    // c. Backward substitution: DU*[GInv | C] = [J | K], solve for GInv and C

    // const uint32_t N_THREADS_X = blockDim.x;
    // const uint32_t N_THREADS = blockDim.x * blockDim.y; // N_FREQ_BINS_PER_ITER == blockDim.y

    static_assert(N_LAYERS <= N_BS_ANTS, "Received layer count should at most equal base station antenna count");
    static_assert(0 == (CUPHY_N_TONES_PER_PRB % N_FREQ_BINS_PER_ITER), "Number of freq bins processed per iter must be a multiple of PRB size");
    constexpr uint32_t N_ITER_PER_PRB = CUPHY_N_TONES_PER_PRB / N_FREQ_BINS_PER_ITER;

    // Reciprocal of symbol energy
    const TCompute ES_INV = cuGet<TCompute>(1);

    //--------------------------------------------------------------------------------------------------------
    // Compute indices used for element access
    constexpr uint32_t N_THREADS_PER_FREQ_BIN = getThreadsPerFreqBin<N_BS_ANTS, N_LAYERS>();
    const uint32_t lane = threadIdx.x & 31;   // 0..31

    // There are N_FREQ_BINS_PER_ITER groups of threads with each group containing N_THREADS_X per group
    const uint32_t THRD_GRP_FREQ_OFFSET        = threadIdx.y;
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB;

    const uint32_t chEqTimeInstIdx = dynDescr.chEqTimeInstIdx;

    // H overlays C (note: while H and C both have the same size they have different dimensions. Since
    // N_COLS_C > N_COLS_H, padding the rows of C by 1 makes C bigger overall, thus H start is aligned to C
    // start boundary and not vice-versa)
    constexpr uint32_t                                                        SMEM_START_OFFSET_C_BLK = 0;
    block_3D<TComplexCompute*, N_ROWS_C + 1, N_COLS_C, CUPHY_N_TONES_PER_PRB> shMemBlkC(&smemBlk[SMEM_START_OFFSET_C_BLK]);

    constexpr uint32_t                                     SMEM_START_OFFSET_REE_DIAG_BLK = SMEM_START_OFFSET_C_BLK + shMemBlkC.num_elem();
    block_2D<TCompute*, N_ROWS_REE, CUPHY_N_TONES_PER_PRB> shMemBlkReeDiag(reinterpret_cast<TCompute*>(&smemBlk[SMEM_START_OFFSET_REE_DIAG_BLK]));

    // LwwInv shared across all frequency bins in PRB
    constexpr uint32_t                                     SMEM_START_OFFSET_LWW_INV = SMEM_START_OFFSET_REE_DIAG_BLK + shMemBlkReeDiag.num_elem();
    block_2D<TComplexCompute*, N_ROWS_LWW_INV + 1, N_COLS_LWW_INV> shLwwInv(&smemBlk[SMEM_START_OFFSET_LWW_INV]);

    const uint32_t                SMEM_START_OFFSET_DINV_BLK = SMEM_START_OFFSET_LWW_INV + shLwwInv.num_elem();
    const uint32_t                SMEM_START_OFFSET_DINV     = SMEM_START_OFFSET_DINV_BLK + THRD_GRP_FREQ_OFFSET * N_LAYERS;
    block_1D<TCompute*, N_LAYERS> shDInv(reinterpret_cast<TCompute*>(&smemBlk[SMEM_START_OFFSET_DINV]));

    const uint32_t                                     SMEM_START_OFFSET_G_BLK = SMEM_START_OFFSET_DINV_BLK + N_FREQ_BINS_PER_ITER * shDInv.num_elem();
    const uint32_t                                     SMEM_START_OFFSET_G     = SMEM_START_OFFSET_G_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_G + 1) * N_COLS_G;
    block_2D<TComplexCompute*, N_ROWS_G + 1, N_COLS_G> shG(&smemBlk[SMEM_START_OFFSET_G]);

    const uint32_t                                     SMEM_START_OFFSET_A_BLK = SMEM_START_OFFSET_G_BLK + N_FREQ_BINS_PER_ITER * shG.num_elem();
    const uint32_t                                     SMEM_START_OFFSET_A     = SMEM_START_OFFSET_A_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_A + 1) * N_COLS_A;
    block_2D<TComplexCompute*, N_ROWS_A + 1, N_COLS_A> shA(&smemBlk[SMEM_START_OFFSET_A]);

    // I and M overlay on A
    const uint32_t                                     SMEM_START_OFFSET_I = SMEM_START_OFFSET_A;
    block_2D<TComplexCompute*, N_ROWS_I + 1, N_COLS_I> shI(&smemBlk[SMEM_START_OFFSET_I]);

    const uint32_t                                     SMEM_START_OFFSET_M = SMEM_START_OFFSET_I + shI.num_elem();
    block_2D<TComplexCompute*, N_ROWS_M + 1, N_COLS_M> shM(&smemBlk[SMEM_START_OFFSET_M]);

    const uint32_t                                     SMEM_START_OFFSET_N_BLK = SMEM_START_OFFSET_A_BLK + N_FREQ_BINS_PER_ITER * shA.num_elem();
    const uint32_t                                     SMEM_START_OFFSET_N     = SMEM_START_OFFSET_N_BLK + THRD_GRP_FREQ_OFFSET * (N_ROWS_N + 1) * N_COLS_N;
    block_2D<TComplexCompute*, N_ROWS_N + 1, N_COLS_N> shN(&smemBlk[SMEM_START_OFFSET_N]);

    // SMEM overlays
    auto& shDU = shG; // G and DU have the same dimension

    bool     enableCfoCorrection = (0 != drvdUeGrpPrms.enableCfoCorrection) ? true : false;
    uint8_t* pUeGrpLayerToUeIdx  = drvdUeGrpPrms.ueGrpLayerToUeIdx;
    const uint16_t dmrsMaxLen = drvdUeGrpPrms.dmrsMaxLen;

    // Overlays on A: A = [I | M] -> [J | K] -> [Ree | C]
    // I, J and Ree have the same dimension and are overlaid
    // M, K and C have the same dimension and are overlaid
    // auto& shJ   = shI;
    // auto& shRee = shJ;

    // auto& shK   = shM;
    // auto& shC   = shK;

    thread_block const& thisThrdBlk = this_thread_block();

    // In this kernel each frequency bin is handled by one warp (blockDim.x=32).
    // Shared-memory tiles (H, N, G, M, A, etc.) are per-bin and warp-private.
    // Therefore warp-scope barriers (__syncwarp) are sufficient except for shLwwInv,
    // which is shared across warps and still needs a full __syncthreads().

    //--------------------------------------------------------------------------------------------------------
    // 1. Prefetch H and LwwInv into shared memory

    // Read LwwInv (LwwInv is used by all subcarriers within the PRB)
    // @todo: suficient to load only the lower triangular elements
    block_2D<const typename complex_from_scalar<TStorageIn>::type*, N_ROWS_LWW_INV, N_COLS_LWW_INV> srcLwwInv(tLwwInv.addr + tLwwInv.offset(0, 0, PRB_IDX));
    cmplxMatLoad<TStorageIn, TCompute, N_ROWS_LWW_INV, N_COLS_LWW_INV>(thisThrdBlk, srcLwwInv, shLwwInv);
    // no immediate __syncthreads() needed here, since there is another __syncthreads() before shLwwInv is used

    const bool doCfo   = enableCfoCorrection && (chEqTimeInstIdx > 0);
    const int  dmrsIdx = dmrsSymLoc[chEqTimeInstIdx * dmrsMaxLen];

    // Read H for whole PRB in one burst. Each N_THREADS_X group of threads can read one H matrix
#pragma unroll
    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f)
    {
        const uint32_t FREQ_IDX     = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET);
        const uint32_t ABS_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + FREQ_IDX;

        // SMEM overlay, align H start to C start boundary
        const uint32_t                                     SMEM_START_OFFSET_H = SMEM_START_OFFSET_C_BLK + FREQ_IDX * (N_ROWS_C + 1) * N_COLS_C; // per frequency-bin offset
        block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H> shH(&smemBlk[SMEM_START_OFFSET_H]);

        // Offset for (r=0,c=0,ABS_FREQ_IDX,chEqTimeInstIdx)
        const int baseIdx = tH.offset(0, 0, ABS_FREQ_IDX, chEqTimeInstIdx);
        const auto * Hptr = tH.addr + baseIdx;
        const int s_row   = tH.strides[0];
        const int s_col   = tH.strides[1];

        for (uint32_t e = lane; e < N_ROWS_H * N_COLS_H; e += N_THREADS_PER_FREQ_BIN) {
            const uint32_t r = e % N_ROWS_H;
            const uint32_t c = e / N_ROWS_H;

            const int idx = int(r) * s_row + int(c) * s_col;
            TComplexCompute Hval = type_convert<TComplexCompute>(Hptr[idx]);
            if (doCfo) {
                Hval = cuCmul(Hval,  type_convert<TComplexCompute>(tCfoEst(dmrsIdx, pUeGrpLayerToUeIdx[c])));
            }
            shH(r, c) = Hval;
        }
    }

    // Wait for loads in H and LwwInv to be complete
    __syncthreads();

    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f)
    {
        const uint32_t FREQ_IDX = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET);

        const uint32_t                                     SMEM_START_OFFSET_C = SMEM_START_OFFSET_C_BLK + FREQ_IDX * (N_ROWS_C + 1) * N_COLS_C;
        block_2D<TComplexCompute*, N_ROWS_C + 1, N_COLS_C> shCRes(&smemBlk[SMEM_START_OFFSET_C]);

        // SMEM overlay, align H start to C start boundary
        const uint32_t                                     SMEM_START_OFFSET_H = SMEM_START_OFFSET_C;
        block_2D<TComplexCompute*, N_ROWS_H + 1, N_COLS_H> shH(&smemBlk[SMEM_START_OFFSET_H]);

        //---------------------------------------------------------------------------------------------------
        // 2. Compute enhanced Gram matrix: G = (N'*N + RxxInv), where N = LwwInv*H

        // 2a. Compute intermediate matrix N = LwwInv*H
        // Each lane computes one or more element of N
        for (uint32_t e = lane; e < N_ROWS_N * N_COLS_N; e += N_THREADS_PER_FREQ_BIN) {
            const uint32_t r = e % N_ROWS_N;   // 0..N_BS_ANTS-1
            const uint32_t c = e / N_ROWS_N;   // 0..N_LAYERS-1

            TComplexCompute Nv = cuGet<TComplexCompute>(0);
#pragma unroll
            for (uint32_t i = 0; i <= r; ++i) {            // lower-triangular left multiply
                Nv = cuCma(shLwwInv(r, i), shH(i, c), Nv);
            }
            shN(r, c) = Nv;
        }

        // Wait for matrix N computation to finish, before using it in computation of G matrix (and subsequently matrix M)
        // shN is written and later read only by this warp (per frequency-bin).
        // Replacing __syncthreads() with __syncwarp() is safe
        __syncwarp(); //__syncthreads();

        // 2b. Compute G = (N'*N + RxxInv)
        // Since G is Hermitian symmetric, it is sufficient to compute the lower triangular matrix elements and compute the
        // entries above the main diagonal via conjugation
        for (uint32_t e = lane; e < N_ROWS_G * N_COLS_G; e += N_THREADS_PER_FREQ_BIN) {
            const uint32_t r = e % N_ROWS_G;   // 0..N_LAYERS-1
            const uint32_t c = e / N_ROWS_G;   // 0..N_LAYERS-1
            if (r <= c) {
                TComplexCompute Gv = cuGet<TComplexCompute>(0);
#pragma unroll
                for (uint32_t i = 0; i < N_ROWS_N; ++i)
                {
                    Gv = cuCma(cuConj(shN(i, r)), shN(i, c), Gv);
                }

                if (r == c)
                {
                    Gv += ES_INV;               // diagonal Es^{-1}
                }
                // No need to write shG(c,r) (the symmetric mate). LDL only reads the upper.
                // else
                // {
                //     shG(c, r) = cuConj(Gv);     // symmetric mate
                // }
                shG(r, c) = Gv;
            }
        }

        // Compute intermediate matrix M = N'*LwwInv
        for(uint32_t e = lane; e < N_ROWS_M * N_COLS_M; e += N_THREADS_PER_FREQ_BIN)
        {
            const uint32_t  r  = e % N_ROWS_M; // 0..N_LAYERS-1
            const uint32_t  c  = e / N_ROWS_M; // 0..N_BS_ANTS-1
            TComplexCompute Mv = cuGet<TComplexCompute>(0);
#pragma unroll
            for(uint32_t i = c; i < N_ROWS_LWW_INV; ++i)
            {
                // right multiply by lower-triangular
                Mv = cuCma(cuConj(shN(i, r)), shLwwInv(i, c), Mv);
            }
            shM(r, c) = Mv;
        }

        // Wait for matrix G computation to finish, before using it in computation of GInv
        // shG slice belongs to one warp only; LDL runs in the same warp.
        // Warp-level sync enforces ordering, CTA sync not required.
        __syncwarp(); //assuming blockDim.x=32

        //-----------------------------------------------------------------------------------------------
        // 3. LDL factorization: G = U'*D*U
        // Single threaded section
        computeLDL(shG, shDInv, lane);

        for (uint32_t e = lane; e < N_ROWS_I * N_COLS_I; e += N_THREADS_PER_FREQ_BIN) {
            const uint32_t r = e % N_ROWS_I;
            const uint32_t c = e / N_ROWS_I;
            shI(r, c) = (r == c) ? cuGet<TComplexCompute>(1) : cuGet<TComplexCompute>(0);
        }

        // Wait for LDL factorization and computation of M to complete
        // LDL for a given bin is done by lane 0 of that bin's warp, and M is computed by other lanes of the same warp.
        // Next step reads, the same warp consumes the corresponding bin, hence safe to replace __syncthreads() with __syncwarp()
        __syncwarp();

        //-----------------------------------------------------------------------------------------------
        // 4. Forward substitution: U'*[J | K] = [I | M], solve for J, K
        for (uint32_t col = lane; col < N_COLS_A; col += N_THREADS_PER_FREQ_BIN)
        {
            // Cache column A(:, col) into registers (max L=8) to help reducing MIO throttle
            TComplexCompute regA[N_LAYERS];
#pragma unroll
            for (int j = 0; j < N_LAYERS; ++j)
            {
                regA[j] = shA(j, col);
            }

#pragma unroll
            for(int32_t i = 0; i < N_LAYERS; ++i)
            {
                // Compute row i of intermediate matrices J, K
                TComplexCompute sum = cuGet<TComplexCompute>(0);
                for(int32_t j = 0; j < i; ++j)
                {
                    sum = cuCma(cuConj(shDU(j, i)), regA[j], sum);
                }

                regA[i] = regA[i] - sum;
            }

            //-----------------------------------------------------------------------------------------------
            // 5. Backward substitution: D*U*[GInv | C] = [J | K], solve for GInv, C
            // Residual error covariance matrix Ree is the inverse of Gram matrix: Ree = GInv
#pragma unroll
            for(int32_t i = N_LAYERS - 1; i >= 0; --i)
            {
                // accumulate over j>i
                TComplexCompute sum = cuGet<TComplexCompute>(0);
#pragma unroll
                for(int32_t j = i + 1; j < N_LAYERS; ++j)
                {
                    sum = cuCma(regA[j], shDU(i, j), sum);
                }

                regA[i] = (regA[i] * shDInv(i)) - sum;

                // side outputs unchanged, but taken from the register value
                if ((col >= N_COLS_REE) && (col < N_COLS_A))
                {
                    const uint32_t COL_IDX_C_DERIVED = col - N_COLS_REE;
                    shCRes(i, COL_IDX_C_DERIVED) = regA[i];
                }
                if (col == i)
                {
                    shMemBlkReeDiag(i, FREQ_IDX) = cuReal(regA[i]);
                }
            }

        }

        // Wait for Ree = GInv to be computed
        __syncwarp();
    }

    //--------------------------------------------------------------------------------------------------------
    // 6. Apply bias correction and write MMSE coefficients out to global memory

    // Write C for whole PRB in one burst. Each N_THREADS_X group of threads can write one C matrix
#pragma unroll
    for(uint32_t f = 0; f < N_ITER_PER_PRB; ++f)
    {
        const uint32_t FREQ_IDX = (f * N_FREQ_BINS_PER_ITER + THRD_GRP_FREQ_OFFSET);

        for(uint32_t e = lane; e < N_ROWS_C * N_COLS_C; e += N_THREADS_PER_FREQ_BIN)
        {
            const uint32_t r = e % N_ROWS_C; // layer
            const uint32_t c = e / N_ROWS_C; // antenna

            // Compute bias correction factor lambda and apply to coefficients
            // TCompute lambda = cuGet<TCompute>(1) / (cuGet<TCompute>(1) - shMemBlkReeDiag(ROW_IDX_C, FREQ_IDX));
            TCompute one    = cuGet<TCompute>(1);
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);;
            if(shMemBlkReeDiag(r, FREQ_IDX) < one)
            {
                TCompute ree = shMemBlkReeDiag(r, FREQ_IDX);
                lambda       = one / (one - ree); //FixMe check for near 0 denominator
                lambda       = min(lambda, cuGet<TCompute>(MAX_BIAS_LIMIT));
            }

            auto Cres                                       = shMemBlkC(r, c, FREQ_IDX) * lambda;
            tCoef(c, FREQ_IDX, r, PRB_IDX, chEqTimeInstIdx) = type_convert<TComplexStorageOut>(Cres);
        }

        if(lane < N_ROWS_REE)
        {
            // Compute ReeInv while applying bias correction
            // TCompute reeInv = (cuGet<TCompute>(1)/shMemBlkReeDiag(lane, FREQ_IDX)) - cuGet<TCompute>(1);
            TCompute ree    = shMemBlkReeDiag(lane, FREQ_IDX);
            TCompute one    = cuGet<TCompute>(1);
            TCompute lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);

            if( ree < one)
            {
                lambda = one / (one - ree);
            }

            if(lambda > static_cast<TCompute>(MAX_BIAS_LIMIT))
            {
                lambda = static_cast<TCompute>(MAX_BIAS_LIMIT);
            }

            TCompute reeInv = one / (lambda * ree);

            // saturate error precision
            if(reeInv > static_cast<TCompute>(MAX_ERROR_PRECISION))
                reeInv = static_cast<TCompute>(MAX_ERROR_PRECISION);

            tReeDiagInv(FREQ_IDX, lane, PRB_IDX, chEqTimeInstIdx) = type_convert<TStorageOut>(reeInv);
        }
    }

    // thisThrdBlk.sync();
}

// Compile-time computation of the maximum number of shared memory elements needed by the
// eqMmseCoefCompLowMimoKernel kernel. This kernel uses more memory when MMSE-IRC is enabled,
// so this smem computation corresponds to that case (i.e., it includes space for the Lww matrix).
template <uint32_t N_BS_ANTS,            // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS,             // # of layers (# of cols in H matrix)
          uint32_t N_FREQ_BINS_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block
__device__ constexpr uint32_t eqMmseCoefCompLowMimoKernelSmemNumElems()
{
    // H  : Channel matrix
    constexpr uint32_t N_COLS_H = N_LAYERS;

    // LwwInv: Inverse cholesky factor of Noise-interference covariance matrix
    constexpr uint32_t N_ROWS_LWW_INV = N_BS_ANTS;
    constexpr uint32_t N_COLS_LWW_INV = N_BS_ANTS;

    // N  : Intermediate matrix, N = LwwInv*H
    constexpr uint32_t N_ROWS_N = N_ROWS_LWW_INV;   // N_BS_ANTS
    constexpr uint32_t N_COLS_N = N_COLS_H;         // N_LAYERS

    // M  : Intermediate matrix, M = N'*LwwInv
    constexpr uint32_t N_COLS_M = N_COLS_LWW_INV; // N_BS_ANTS

    // G  : Enhanced Gram matrix, G = N'*N + inv(Rxx)
    constexpr uint32_t N_ROWS_G = N_LAYERS;
    constexpr uint32_t N_COLS_G = N_LAYERS;

    // Ree: Residual error covariance matrix, Ree = GInv
    constexpr uint32_t N_ROWS_REE = N_ROWS_G;

    // C  : MMSE coefficient matrix, C = Ree*N'*LwwInv = Ree*M
    constexpr uint32_t N_ROWS_C = N_ROWS_REE;
    constexpr uint32_t N_COLS_C = N_COLS_M;

    // A  : Augmented result matrix, A = [I | M] -> [J | K] -> [Ree | C]
    constexpr uint32_t N_ROWS_A = N_ROWS_G;
    constexpr uint32_t N_COLS_A = N_COLS_G + N_COLS_M;

    constexpr uint32_t N_SMEM_ELEMS =
        (((N_ROWS_C + 1) * N_COLS_C) + N_ROWS_REE) * CUPHY_N_TONES_PER_PRB +
        ((N_ROWS_LWW_INV + 1) * N_COLS_LWW_INV) +
        (N_LAYERS + ((N_ROWS_G + 1) * N_COLS_G) + ((N_ROWS_A + 1) * N_COLS_A) + ((N_ROWS_N + 1) * N_COLS_N)) * N_FREQ_BINS_PER_ITER;

    return N_SMEM_ELEMS;
}

// equalizer coefficient compute kernel forwarding function to eqMmseIrcCoefCompLowMimoKernel or eqMmseCoefCompLowMimoKernel
// Used for low order MIMO and works per PRB
// {N_LAYERS, N_BS_ANTS} = {1,2}, {2,2}, {1,4}, {2,4}, {4,4}, {1,8}, {2,8} and {4,8}
// Inputs and outputs assumed to be column major
// dimBlock: (8,N_FREQ_BINS_PER_ITER) for N_LAYERS = 2, N_BS_ANTS = 4; (32,N_FREQ_BINS_PER_ITER) for N_LAYERS = 4, N_BS_ANTS = 8
//           N_FREQ_BINS_PER_ITER = 4
//           Essentially, there are N_FREQ_BINS_PER_ITER group of threads, each thread group contains:
//           8 threads for N_LAYERS = 2 and 32 threads for N_LAYERS = 4
// dimGrid : Nprb
template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,            // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS,             // # of layers (# of cols in H matrix)
          uint32_t N_FREQ_BINS_PER_ITER> // # of frequency bins processed in 1 iteration by the thread block
__global__ void
__launch_bounds__(getThreadsPerFreqBin<N_BS_ANTS, N_LAYERS>() * N_FREQ_BINS_PER_ITER, 4)
eqMmseCoefCompLowMimoKernel(const puschRxChEqStatDescr_t *pStatDescr, const __grid_constant__ puschRxChEqCoefCompDynDescr_t dynDescr)
{
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;

    constexpr uint32_t N_SMEM_ELEMS = eqMmseCoefCompLowMimoKernelSmemNumElems<N_BS_ANTS, N_LAYERS, N_FREQ_BINS_PER_ITER>();

    __shared__ TComplexCompute smemBlk[N_SMEM_ELEMS];

    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.y];
    if(dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX].eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC ||
       dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX].eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW ||
       dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX].eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_OAS)
    {
        eqMmseIrcCoefCompLowMimoKernel<TStorageIn,
                                       TStorageOut,
                                       TCompute,
                                       N_BS_ANTS,
                                       N_LAYERS,
                                       N_FREQ_BINS_PER_ITER>(pStatDescr, dynDescr, smemBlk);
    }
    else
    {
        eqLegacyMmseCoefCompLowMimoKernel<TStorageIn,
                                         TStorageOut,
                                         TCompute,
                                         N_BS_ANTS,
                                         N_LAYERS,
                                         N_FREQ_BINS_PER_ITER>(pStatDescr, dynDescr, smemBlk);
    }
}

#if (EQ_SOFT_DEMAP_USE_TEX == 0)

////////////////////////////////////////////////////////////////////////
// ch_eq_soft_demapper()
// Original soft demapper implementation
template <typename TStorageOut,
          typename TCompute,
          typename TLLR>
__device__ void ch_eq_soft_demapper(const int                                           PER_LAYER_THRD_IDX,
                                    int32_t                                             nPamBits,
                                    TCompute                                            noiseInv,
                                    const typename complex_from_scalar<TCompute>::type& softEst,
                                    int                                                 layerIdx,
                                    TCompute*                                           shWrkBuf,
                                    TLLR*                                               shLlr,
                                    const int                                           GMEM_ABS_WR_FREQ_IDX,
                                    const int                                           DATA_SYMB_ABS_IDX,
                                    const int                                           LLR_START_IDX,
                                    const int                                           WRK_BUF_START_IDX,
                                    TLLR*                                               LLRout)
{

    if(PER_LAYER_THRD_IDX < 2)
    {
        // PER_LAYER_THRD_IDX = 0 processes inphase sample and PER_LAYER_THRD_IDX = 1 processes
        // quadrature sample
        uint32_t iqIdx    = PER_LAYER_THRD_IDX;

#ifdef ENABLE_DEBUG
        if((0 == layerIdx) && (1 == GMEM_ABS_WR_FREQ_IDX) && (0 == dataSymLoc[DATA_SYMB_ABS_IDX]))
#endif
        computePamLlr<TCompute, TStorageOut>(nPamBits,
                                             iqIdx,
                                             noiseInv,
                                             softEst,
                                             &shWrkBuf[WRK_BUF_START_IDX],
                                             &shLlr[LLR_START_IDX]);

        // Only 2 (out of N_BS_ANTS) threads used to compute LLRs
        coalesced_group activeThrds = coalesced_threads();
        activeThrds.sync();

        KERNEL_PRINT_GRID_ONCE("layerIdx = %u, nPamBits = %i, noiseInv = %f, softEst = (%f, %f), LLR = (%f %f %f %f  %f %f %f %f)\n",
                               layerIdx,
                               nPamBits,
                               noiseInv,
                               softEst.x,
                               softEst.y,
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 0], 0),
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 0], 1),
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 0], 2),
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 0], 3),
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 1], 0),
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 1], 1),
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 1], 2),
                               debug_LLR_get_elem(shLlr[LLR_START_IDX + 1], 3));
#ifdef ENABLE_DEBUG
        // if((2 == layerIdx) && (3122 == GMEM_ABS_WR_FREQ_IDX) && (8 == dataSymLoc[DATA_SYMB_ABS_IDX]))
        if((0 == layerIdx) && (1 == GMEM_ABS_WR_FREQ_IDX) && (0 == dataSymLoc[DATA_SYMB_ABS_IDX]))
            printf("computePamLlr: [%d][%d][%d][%d] nPamBits = %d softEst = %f+j%f noiseInv = %f \n\t llr[0] = %f llr[1] = %f llr[2] = %f llr[3] = %f llr[4] = %f llr[5] = %f llr[6] = %f llr[7] = %f\n",
                   layerIdx,
                   FREQ_IDX,
                   PRB_IDX,
                   dataSymLoc[DATA_SYMB_ABS_IDX],
                   nPamBits,
                   cuReal(softEst),
                   cuImag(softEst),
                   noiseInv,
                   shLlr[LLR_START_IDX + 0].x,
                   shLlr[LLR_START_IDX + 0].y,
                   shLlr[LLR_START_IDX + 0].z,
                   shLlr[LLR_START_IDX + 0].w,
                   shLlr[LLR_START_IDX + 1].x,
                   shLlr[LLR_START_IDX + 1].y,
                   shLlr[LLR_START_IDX + 1].z,
                   shLlr[LLR_START_IDX + 1].w);
#endif

        // LLRs are packed in 2 vector float objects (float4 if FP32 and float2 if FP16). Enble writes
        // of the 2nd vector only when there are enough LLRs
        bool enableWrite = (PER_LAYER_THRD_IDX <= ((nPamBits - 1) / 2)) ? true : false;
        if(enableWrite)
        {
             // *reinterpret_cast<float4*>(tLlr.addr + llrStartOffsetGmem) = static_cast<float4>(shLlr[LLR_START_IDX + PER_LAYER_THRD_IDX]);
            *LLRout = static_cast<TLLR>(shLlr[LLR_START_IDX + PER_LAYER_THRD_IDX]);
        }
    }
}
#endif // #if (EQ_SOFT_DEMAP_USE_TEX == 0)

////////////////////////////////////////////////////////////////////////
// ch_eq_simplified_soft_demapper()
// Optional llrCdm1: when non-null (CDM1 path), write the same LLRs a second
// time without recomputing symbol_to_LLR_group.
template <typename TStorageOut,
          typename TCompute>
__device__ void ch_eq_simplified_soft_demapper(const int                                    PER_LAYER_THRD_IDX,
                                        int32_t                                             nPamBits,
                                        TCompute                                            noiseInv,
                                        const typename complex_from_scalar<TCompute>::type& softEst,
                                        TStorageOut*                                        llr,
                                        TStorageOut*                                        llrCdm1 = nullptr)
{
    // Only 1 thread performs soft demapping
    // TODO: Refactor calling kernel to have per-thread dot product + soft demapping

    if(0 == PER_LAYER_THRD_IDX)
    {
        typedef soft_demapper::soft_demapper_simplified<TCompute, TStorageOut> soft_demapper_t;
        typedef soft_demapper::LLR_group<TStorageOut, 8>                       llr_group_t;

        // LLR output structure. Up to 8 LLRs may be required (for QAM256).
        llr_group_t grp;
        grp.ui32_4 = {0,0,0,0};

        if(nPamBits==0)
        {
            soft_demapper_t::symbol_to_LLR_group(grp,             // LLR output
                                                 softEst,         // symbol input
                                                 noiseInv * 2.0f, // PAM noise var inverse
                                                 1);              // pi/2 BPSK
        }
        else
        {
            // noiseInv input is the inverse of the (complex, QAM) noise variance
            // PAM_variance = QAM_variance / 2
            // 1 / PAM_variance = inv_PAM_variance = 2 / QAM_variance = 2 * inv_QAM_variance
            soft_demapper_t::symbol_to_LLR_group(grp,         // LLR output
                                             softEst,         // symbol input
                                             noiseInv * 2.0f, // PAM noise var inverse
                                             nPamBits * 2);   // QAM bits
        }
        KERNEL_PRINT_GRID_ONCE("LLR_tex = (%f %f %f %f  %f %f %f %f)\n",
                               grp[0],
                               grp[1],
                               grp[2],
                               grp[3],
                               grp[4],
                               grp[5],
                               grp[6],
                               grp[7]);

        // Write to output (global) memory. Note that as written below, this writes
        // all 8 values, whether valid for the given QAM or not.
        grp.write(llr);
        if(llrCdm1)
        {
            grp.write(llrCdm1);
        }
    }
} // ch_eq_simplified_soft_demapper


////////////////////////////////////////////////////////////////////////
// ch_eq_soft_demapper_tex()
// Soft demapper implementation using the GPU texture unit (for some
// QAMs)
// Optional llrCdm1: when non-null (CDM1 path), write the same LLRs a second
// time without recomputing symbol_to_LLR_group.
template <typename TStorageOut,
          typename TCompute>
__device__ void ch_eq_soft_demapper_tex(const int                                           PER_LAYER_THRD_IDX,
                                        int32_t                                             nPamBits,
                                        TCompute                                            noiseInv,
                                        const typename complex_from_scalar<TCompute>::type& softEst,
                                        TStorageOut*                                        llr,
                                        cudaTextureObject_t                                 texObj,
                                        TStorageOut*                                        llrCdm1 = nullptr)
{
    // Only 1 thread performs soft demapping
    // TODO: Refactor calling kernel to have per-thread dot product + soft demapping

    if(0 == PER_LAYER_THRD_IDX)
    {
        typedef soft_demapper::soft_demapper_any<TCompute, TStorageOut> soft_demapper_t;
        typedef soft_demapper::LLR_group<TStorageOut, 8>                llr_group_t;

        // LLR output structure. Up to 8 LLRs may be required (for QAM256).
        llr_group_t grp;
        grp.ui32_4 = {0,0,0,0};

        if(nPamBits==0)
        {
            soft_demapper_t::symbol_to_LLR_group(grp,         // LLR output
                                             softEst,         // symbol input
                                             noiseInv * 2.0f, // PAM noise var inverse
                                             1,               // pi/2 BPSK
                                             texObj);         // CUDA texture object
        }
        else
        {
            // noiseInv input is the inverse of the (complex, QAM) noise variance
            // PAM_variance = QAM_variance / 2
            // 1 / PAM_variance = inv_PAM_variance = 2 / QAM_variance = 2 * inv_QAM_variance
            soft_demapper_t::symbol_to_LLR_group(grp,             // LLR output
                                                 softEst,         // symbol input
                                                 noiseInv * 2.0f, // PAM noise var inverse
                                                 nPamBits * 2,    // QAM bits
                                                 texObj);         // CUDA texture object
        }
        KERNEL_PRINT_GRID_ONCE("LLR_tex = (%f %f %f %f  %f %f %f %f)\n",
                               grp[0],
                               grp[1],
                               grp[2],
                               grp[3],
                               grp[4],
                               grp[5],
                               grp[6],
                               grp[7]);

        // Write to output (global) memory. Note that as written below, this writes
        // all 8 values, whether valid for the given QAM or not.
        grp.write(llr);
        if(llrCdm1)
        {
            grp.write(llrCdm1);
        }
    }
}

// Fused equalizer-coefficient application + soft demap for N_BS_ANTS <= 16. One block geometry,
// parameterized at compile time by the PRB group size eqSdPrbGroupSize(N_BS_ANTS): each block
// spans eqSdBlockTones(N_BS_ANTS) = group * N_PRB_TONES contiguous tones in threadIdx.x and
// eqSdSymRows(N_BS_ANTS) symbol rows in threadIdx.y, striding the data symbols by that count so
// per-thread coefficients are reused across symbols. <= 8R uses a group of 8 (96 warp-aligned
// tones); 16R uses 1 (per-PRB) so the shared coefficient tile fits. Inputs/outputs column major.
template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,            // # of BS antenna (# of cols of C matrix) [difficult to remove as this is used by cooperative groups.]
          uint16_t SYMBOL_BITMASK,
          bool enableDebugEqOutput,
          bool enableTfPrcd,
          bool enableTdi,
          bool enableCfoCorrection>
__device__ void
eqMmseSoftDemapKernel_v4(const puschRxChEqStatDescr_t *pStatDescr,
                         const cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms,
                         bool (&smem_is_dmrs_symbol)[OFDM_SYMBOLS_PER_SLOT],
                         int  (&smem_llr_addr_offset)[OFDM_SYMBOLS_PER_SLOT],
                         typename complex_from_scalar<TCompute>::type* eqSdScRaw)
{
    // The smem scratch arrays and eqSdScRaw (the geometry-sized coefficient tile) are owned by the
    // entry point (eqMmseSoftDemapKernel) and passed in, so each is allocated once per launch
    // rather than once per TF/TDI/CFO instantiation. Alias eqSdScRaw to the geometry shape here.
    constexpr uint32_t PRBS     = eqSdPrbGroupSize(N_BS_ANTS);
    constexpr uint32_t TONES    = eqSdBlockTones(N_BS_ANTS);
    constexpr uint32_t SYM_ROWS = eqSdSymRows(N_BS_ANTS);
    auto& sC = *reinterpret_cast<typename complex_from_scalar<TCompute>::type (*)[N_MAX_DMRS_SYMS][N_BS_ANTS][TONES]>(eqSdScRaw);

    // Early exit check
    // The grid is sized to the max dimensions in a heterogeneous config. Exit if the
    // full CTA is out-of-range for this UE group.
    const uint16_t nPrb        = drvdUeGrpPrms.nPrb;
    const uint32_t nAllocTones = static_cast<uint32_t>(nPrb) * CUPHY_N_TONES_PER_PRB;
    const uint32_t blkTone0    = blockIdx.x * TONES;
    if(blkTone0 >= nAllocTones) return;
    const uint32_t N_LAYERS = drvdUeGrpPrms.nLayers;
    const uint32_t layerIdx = blockIdx.y;
    if (layerIdx >= N_LAYERS) return;

    uint16_t nDataSym = drvdUeGrpPrms.nDataSym;
    const uint8_t nDmrsCdmGrpsNoData = drvdUeGrpPrms.nDmrsCdmGrpsNoData;
    if(nDmrsCdmGrpsNoData==1)
    {
        nDataSym += drvdUeGrpPrms.nDmrsSyms;
    }

    const uint16_t dmrsMaxLen  = drvdUeGrpPrms.dmrsMaxLen;
    const uint16_t nDmrsSym    = drvdUeGrpPrms.nDmrsSyms / dmrsMaxLen;

    //--------------------------------------------------------------------------------------------------------
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TDataRx>::type     TComplexDataRx;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    // clang-format off
    uint16_t startPrb           = drvdUeGrpPrms.startPrb;
    const uint8_t* __restrict__ dataSymLoc         = drvdUeGrpPrms.dataSymLoc;
    const uint8_t* __restrict__ dmrsSymLoc         = drvdUeGrpPrms.dmrsSymLoc;
    const uint8_t* __restrict__ qam                = drvdUeGrpPrms.qam;
    const uint8_t* __restrict__ pUeGrpLayerToUeIdx = drvdUeGrpPrms.ueGrpLayerToUeIdx;

    const int3 tDataRxStrides = make_int3(
        drvdUeGrpPrms.tInfoDataRx.strides[0],
        drvdUeGrpPrms.tInfoDataRx.strides[1],
        drvdUeGrpPrms.tInfoDataRx.strides[2]);

    tensor_ref<const TComplexStorageIn> tCoef       (drvdUeGrpPrms.tInfoEqCoef.pAddr         , drvdUeGrpPrms.tInfoEqCoef.strides         ); // (N_BS_ANTS, N_PRB_TONES, N_LAYERS, N_PRB, NH)
    tensor_ref<const TStorageIn>        tReeDiagInv (drvdUeGrpPrms.tInfoReeDiagInv.pAddr     , drvdUeGrpPrms.tInfoReeDiagInv.strides     ); // (N_PRB_TONES, N_LAYERS, N_PRB, NH)
    tensor_ref<const TComplexDataRx>    tDataRx     (drvdUeGrpPrms.tInfoDataRx.pAddr         , drvdUeGrpPrms.tInfoDataRx.strides         ); // (NF, ND, N_BS_ANTS)
    tensor_ref<TStorageOut>             tLlr        (drvdUeGrpPrms.tInfoLLR.pAddr            , drvdUeGrpPrms.tInfoLLR.strides            ); // (N_LLR, N_LAYERS, NF, ND)
    tensor_ref<TStorageOut>             tLlrCdm1    (drvdUeGrpPrms.tInfoLLRCdm1.pAddr        , drvdUeGrpPrms.tInfoLLRCdm1.strides        ); // (N_LLR, N_LAYERS, NF, ND)
#ifdef ENABLE_DEBUG
    tensor_ref<TComplexStorageOut>      tDbg        (drvdUeGrpPrms.tInfoChEqSoftDempDbg.pAddr, drvdUeGrpPrms.tInfoChEqSoftDempDbg.strides);
#endif
    // clang-format on

    const uint32_t tid = threadIdx.y * TONES + threadIdx.x;

    if constexpr (!enableTfPrcd)
    {
        if ((nDataSym > 0) && (nDmrsCdmGrpsNoData==1)) {
            constexpr uint32_t WARP_SIZE = 32;
            const uint32_t warp_id = tid / WARP_SIZE;

            if (warp_id == 0) {
                for (uint32_t t = tid; t < OFDM_SYMBOLS_PER_SLOT; t += WARP_SIZE) {
                    smem_is_dmrs_symbol[t] = false;
                    smem_llr_addr_offset[t] = 0;
                }

                __syncwarp();

                for (uint8_t dmrs_idx=tid; dmrs_idx<drvdUeGrpPrms.nDmrsSyms; dmrs_idx += WARP_SIZE) {
                    smem_is_dmrs_symbol[dmrsSymLoc[dmrs_idx]] = true;
                }

                __syncwarp();

                const int addr_accum_per_data_sym = tLlr.strides[3];
                const int addr_accum_per_dmrs_sym = (tLlr.strides[3]>>1);
                for (uint32_t t = dataSymLoc[0]+1+tid; t < OFDM_SYMBOLS_PER_SLOT; t += WARP_SIZE) {
                    smem_llr_addr_offset[t] = (smem_is_dmrs_symbol[t-1] ? addr_accum_per_dmrs_sym : addr_accum_per_data_sym);
                }

                __syncwarp();

                if (tid == 0) {
                    // This prefix sum could be done more efficiently in parallel. The maximum length is
                    // OFDM_SYMBOLS_PER_SLOT (=14) and the current implementation is ~1.5% of the
                    // executed instrutions of the kernel for one profile.
                    for (int i = dataSymLoc[0]+1; i < OFDM_SYMBOLS_PER_SLOT; i++) {
                        smem_llr_addr_offset[i] += smem_llr_addr_offset[i-1];
                    }
                }
            }

            __syncthreads();
        }
    }

    if constexpr (enableTdi)
    {
        // TDI path: cooperatively stage the equalizer coefficients for this block's tone span
        // (all DMRS time instances) into shared memory with fully coalesced global reads.
        // Coefficient memory is antenna-fastest, so consecutive threads map to consecutive
        // elements within each (PRB, layer, instance) chunk.
        const uint32_t     prb0          = blockIdx.x * PRBS;
        constexpr uint32_t elemsPerPrb   = N_BS_ANTS * CUPHY_N_TONES_PER_PRB;
        constexpr uint32_t elemsPerPlane = elemsPerPrb * PRBS;
        constexpr uint32_t nThrds        = TONES * SYM_ROWS;
        const uint32_t     totalElems    = elemsPerPlane * nDmrsSym;
        const int32_t      strideH       = tCoef.strides[4];
        for (uint32_t t = tid; t < totalElems; t += nThrds)
        {
            const uint32_t h      = t / elemsPerPlane;
            const uint32_t r      = t - h * elemsPerPlane;
            const uint32_t prb    = r / elemsPerPrb;
            const uint32_t e      = r - prb * elemsPerPrb;
            const uint32_t prbAbs = prb0 + prb;
            if (prbAbs < nPrb)
            {
                const uint32_t ant  = e % N_BS_ANTS;
                const uint32_t tone = e / N_BS_ANTS;
                const int32_t  off  = tCoef.offset(ant, tone, layerIdx, prbAbs) + h * strideH;
                // Same coefficients not consumed by other threads, so use evict-first load.
                sC[h][ant][prb * CUPHY_N_TONES_PER_PRB + tone] = type_convert<TComplexCompute>(__ldcs(tCoef.addr + off));
            }
        }
        __syncthreads();
    }

    //--------------------------------------------------------------------------------------------------------

    // No further block-wide barriers are issued, so out-of-range tones may exit.
    const uint32_t TONE_IDX = blkTone0 + threadIdx.x;
    if (TONE_IDX >= nAllocTones) return;

    const uint32_t PRB_IDX  = TONE_IDX / CUPHY_N_TONES_PER_PRB;
    const uint32_t FREQ_IDX = TONE_IDX - PRB_IDX * CUPHY_N_TONES_PER_PRB;

    // Subcarrier sample location in global memory
    const uint32_t GMEM_ABS_WR_FREQ_IDX = TONE_IDX;
    const uint32_t GMEM_ABS_RD_FREQ_IDX = GMEM_ABS_WR_FREQ_IDX + CUPHY_N_TONES_PER_PRB * startPrb;

    static_assert(EQ_SOFT_DEMAP_USE_TEX == 1 || EQ_SOFT_DEMAP_USE_TEX == 2, "v4 soft demapper kernel assumes EQ_SOFT_DEMAP_USE_TEX == 1 or 2");

    // Load QAM info for each layer
    const uint8_t pamBitLen = qam[layerIdx] / 2;

    TComplexCompute C_reg[N_BS_ANTS];
    if constexpr (!enableTdi)
    {
        // non-TDI path: coefficients are symbol-invariant; load them once per thread and
        // reuse across the symbol loop.
        const int coefBase   = tCoef.offset(0, FREQ_IDX, layerIdx, PRB_IDX);
        const int coefStride = tCoef.strides[0];
        #pragma unroll
        for (int ant = 0; ant < (int)N_BS_ANTS; ant++) {
            // Same coefficients not consumed by other threads, so use evict-first load.
            C_reg[ant] = type_convert<TComplexCompute>(__ldcs(tCoef.addr + coefBase + ant * coefStride));
        }
    }

    // Scalarize per-thread loop-invariant tensor bases and strides into registers

    // Received samples: address = rxBase + symIdx * rxSymStride + ant * rxAntStride
    const TComplexDataRx* __restrict__ const rxBase      = tDataRx.addr + GMEM_ABS_RD_FREQ_IDX * tDataRxStrides.x;
    const int32_t                            rxSymStride = tDataRxStrides.y;
    const int32_t                            rxAntStride = tDataRxStrides.z;

    // Noise inverse: address = reeBase + h * reeHStride
    const TStorageIn* __restrict__ const reeBase    = tReeDiagInv.addr + tReeDiagInv.offset(FREQ_IDX, layerIdx, PRB_IDX, 0);
    const int32_t                        reeHStride = tReeDiagInv.strides[3];

    // LLR output: address = llrBase + s * llrSymStride
    TStorageOut* const llrBase      = tLlr.addr + tLlr.offset(0, layerIdx, GMEM_ABS_WR_FREQ_IDX, 0);
    const int32_t      llrSymStride = tLlr.strides[3];

    // LLR CDM1 output (nDmrsCdmGrpsNoData==1): address = cdm1Base + smem_llr_addr_offset[symIdx]
    // with a data-symbol/dmrs-symbol specific per-tone offset folded into the base.
    TStorageOut* cdm1BaseData = nullptr;
    TStorageOut* cdm1BaseDmrs = nullptr;
    if constexpr (!enableTfPrcd)
    {
        if (nDmrsCdmGrpsNoData == 1)
        {
            const int32_t llrS1 = tLlr.strides[1];
            const int32_t llrS2 = tLlr.strides[2];
            cdm1BaseData = tLlrCdm1.addr + llrS1 * layerIdx + llrS2 * GMEM_ABS_WR_FREQ_IDX;
            cdm1BaseDmrs = tLlrCdm1.addr + llrS1 * layerIdx + llrS2 * (GMEM_ABS_WR_FREQ_IDX >> 1);
        }
    }
    const bool oddTone = (GMEM_ABS_WR_FREQ_IDX & 1);

    // CFO estimate: address = cfoBase + symIdx * cfoSymStride
    const TComplexStorageIn* __restrict__ cfoBase      = nullptr;
    int32_t                               cfoSymStride = 0;
    if constexpr (enableCfoCorrection)
    {
        tensor_ref<const TComplexStorageIn> tCfoEst(drvdUeGrpPrms.tInfoCfoEst.pAddr, drvdUeGrpPrms.tInfoCfoEst.strides); // (MAX_ND_SUPPORTED, N_LAYERS)
        cfoBase      = tCfoEst.addr + tCfoEst.offset(0, pUeGrpLayerToUeIdx[layerIdx]);
        cfoSymStride = tCfoEst.strides[0];
    }

    // TF-precoded equalized-sample output: address = dftBase + s * dftSymStride
    TComplexCompute* dftBase      = nullptr;
    int32_t          dftSymStride = 0;
    if constexpr (enableTfPrcd)
    {
        tensor_ref<TComplexCompute> tDataEqDft(drvdUeGrpPrms.tInfoDataEqDft.pAddr, drvdUeGrpPrms.tInfoDataEqDft.strides); // (NF*ND)
        dftBase      = tDataEqDft.addr + tDataEqDft.offset(GMEM_ABS_WR_FREQ_IDX);
        dftSymStride = tDataEqDft.strides[0] * nAllocTones;
    }

    // Debug equalized-sample output: address = dbgBase + s * dbgSymStride
    TComplexStorageOut* dbgBase      = nullptr;
    int32_t             dbgSymStride = 0;
    if constexpr (enableDebugEqOutput)
    {
        tensor_ref<TComplexStorageOut> tDataEq(drvdUeGrpPrms.tInfoDataEq.pAddr, drvdUeGrpPrms.tInfoDataEq.strides); // (N_LAYERS, NF, ND)
        dbgBase      = tDataEq.addr + tDataEq.offset(layerIdx, GMEM_ABS_WR_FREQ_IDX, 0);
        dbgSymStride = tDataEq.strides[2];
    }

    // TDI interpolation inputs: the last DMRS symbol of the first time instance
    uint8_t lastDmrsFirstInst = 0;
    if constexpr (enableTdi)
    {
        lastDmrsFirstInst = dmrsSymLoc[dmrsMaxLen - 1];
    }

    // Noise inverse: the h==0 plane is loop-invariant. With exactly two DMRS time
    // instances the interpolation index is always 1, so the late-symbol plane is
    // loop-invariant too and no per-symbol load remains; other instance counts use
    // the general per-symbol load below.
    // ree values are consumed only on the non-transform-precoded LLR path (the
    // `if constexpr (!enableTfPrcd)` block below). Gate the loads on that same condition to
    // make the dependence explicit rather than relying on dead-code elimination.
    TCompute ree0;
    TCompute reeLate;
    if constexpr (!enableTfPrcd)
    {
        // Evict-first load for ree values; unique values used by a single thread.
        ree0    = type_convert<TCompute>(__ldcs(reeBase));
        reeLate = ree0;
        if constexpr (enableTdi)
        {
            if (nDmrsSym == 2)
            {
                reeLate = type_convert<TCompute>(__ldcs(reeBase + reeHStride));
            }
        }
    }

    //--------------------------------------------------------------------------------------------------------
    // Process all data symbols assigned to this thread's symbol row

    for (uint32_t s = threadIdx.y; s < nDataSym; s += SYM_ROWS)
    {
        // Cache commonly used index once
        const uint8_t symIdx = dataSymLoc[s];

        if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
        {
            if(!((SYMBOL_BITMASK>>symIdx)&1))
            {
                continue;
            }
        }

        // Load received samples; warps read 32 contiguous tones of one symbol per antenna.
        TComplexDataRx Y_cur[N_BS_ANTS];
        const TComplexDataRx* __restrict__ const rxSym = rxBase + symIdx * rxSymStride;
        #pragma unroll
        for (int ant = 0; ant < (int)N_BS_ANTS; ant++) {
            Y_cur[ant] = rxSym[ant * rxAntStride];
        }

        //----------------------------------------------------------------------------------------------------
        // Apply the (interpolated) equalizer coefficients to the received samples
        uint32_t dmrsIdx = 1;
        TComplexCompute softEst = cuGet<TComplexCompute>(0.f);

        if constexpr (enableTdi)
        {
            while ((dmrsIdx<(nDmrsSym-1))&&(dmrsSymLoc[(dmrsIdx+1) * dmrsMaxLen-1] < symIdx))
            {
                dmrsIdx++;
            }

            const TCompute alpha1 = (dmrsSymLoc[dmrsIdx*dmrsMaxLen] - static_cast<uint8_t>(symIdx)) / static_cast<TCompute>(dmrsSymLoc[dmrsIdx*dmrsMaxLen] - dmrsSymLoc[(dmrsIdx-1)*dmrsMaxLen]);
            const TCompute alpha2 = (static_cast<uint8_t>(symIdx) - dmrsSymLoc[(dmrsIdx-1)*dmrsMaxLen]) / static_cast<TCompute>(dmrsSymLoc[dmrsIdx*dmrsMaxLen] - dmrsSymLoc[(dmrsIdx-1)*dmrsMaxLen]);

            #pragma unroll
            for (int ant = 0; ant < (int)N_BS_ANTS; ant++) {
                const TComplexCompute C_use = (sC[dmrsIdx - 1][ant][threadIdx.x] * alpha1 + sC[dmrsIdx][ant][threadIdx.x] * alpha2);
                softEst = cuCma(C_use, type_convert<TComplexCompute>(Y_cur[ant]), softEst);
            }
        }
        else
        {
            #pragma unroll
            for (int ant = 0; ant < (int)N_BS_ANTS; ant++) {
                softEst = cuCma(C_reg[ant], type_convert<TComplexCompute>(Y_cur[ant]), softEst);
            }
        }

        if constexpr (enableCfoCorrection)
        {
            softEst = cuCmul(softEst, type_convert<TComplexCompute>(cfoBase[symIdx * cfoSymStride]));
        }

        if constexpr (!enableTfPrcd)
        {
            // Determine the output LLR address
            TStorageOut* LLRdst = llrBase + s * llrSymStride;

            // Perform the soft demapping operation
            TStorageOut* LLRCdm1dst = nullptr;
            uint8_t write_flag = 0;
            if(nDmrsCdmGrpsNoData==1)
            {
                const uint8_t dmrs_flag = smem_is_dmrs_symbol[symIdx];
                const int addr_offset = smem_llr_addr_offset[symIdx];

                if(dmrs_flag)
                {
                    write_flag = oddTone;
                    LLRCdm1dst = cdm1BaseDmrs + addr_offset;
                }
                else
                {
                    write_flag = 1;
                    LLRCdm1dst = cdm1BaseData + addr_offset;
                }
            }

            // Load noiseInv for each layer
            TCompute reeDiagInv;
            if (enableTdi && symIdx > lastDmrsFirstInst) {
                reeDiagInv = (nDmrsSym == 2) ? reeLate : type_convert<TCompute>(__ldcs(reeBase + dmrsIdx * reeHStride));
            } else {
                reeDiagInv = ree0;
            }

#if(EQ_SOFT_DEMAP_USE_TEX == 2)
            // CDM1: compute LLRs once; optionally also write to LLRCdm1dst
            ch_eq_simplified_soft_demapper<TStorageOut, TCompute>(0,        // PER_LAYER_THRD_IDX
                                                                  pamBitLen,                 // nPamBits
                                                                  reeDiagInv,                // noiseInv
                                                                  softEst,                   // softEst
                                                                  LLRdst,                    // LLR_output address
                                                                  write_flag ? LLRCdm1dst : nullptr);
#elif(EQ_SOFT_DEMAP_USE_TEX == 1)

            ch_eq_soft_demapper_tex<TStorageOut, TCompute>(0,        // PER_LAYER_THRD_IDX
                                                           pamBitLen,              // nPamBits
                                                           reeDiagInv,             // noiseInv
                                                           softEst,                   // softEst
                                                           LLRdst,                    // LLR_output address
                                                           pStatDescr->demapper_tex, // texture object
                                                           write_flag ? LLRCdm1dst : nullptr);
#else
    #error "Unsupported EQ_SOFT_DEMAP_USE_TEX value"
#endif


        }
        else
        {
            dftBase[s * dftSymStride] = softEst;
        }

        // FixMe update comments related to enableDebugEqOutput
        if constexpr (enableDebugEqOutput) {
            // Pick one of the N_BS_ANTS threads to store the resulting soft estimate
            dbgBase[s * dbgSymStride] = type_convert<TComplexStorageOut>(softEst);
        }
    }

} //eqMmseSoftDemapKernel_v4

// Per PRB equalizer coefficient application fused with soft demap
// Inputs and outputs assumed to be column major
// dimBlock: (N_PRB_TONES, BLK_DATA_SYMBS)
// dimGrid : (N_PRB, N_LAYERS, N_UE_GRPS)
// Note: NF = N_PRB_TONES * N_PRB
template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,            // # of BS antenna (# of cols of C matrix) [difficult to remove as this is used by cooperative groups.]
          uint16_t SYMBOL_BITMASK>
__device__ void
eqMmseEqualizationKernel_v4(const puschRxChEqStatDescr_t *pStatDescr, const puschRxChEqSoftDemapDynDescr_t &dynDescr)
{
    // Early exit check
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be
    // processed by this thread block does not exist in the UE group
    const uint32_t PRB_IDX  = blockIdx.x;

    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];

    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];
    const uint16_t nPrb = drvdUeGrpPrms.nPrb;
    if(PRB_IDX >= nPrb) return;
    const uint32_t N_LAYERS = drvdUeGrpPrms.nLayers;
    const uint32_t layerIdx = blockIdx.y;
    if (layerIdx >= N_LAYERS) return;

    uint16_t nDataSym = drvdUeGrpPrms.nDataSym;
    const uint8_t nDmrsCdmGrpsNoData = drvdUeGrpPrms.nDmrsCdmGrpsNoData;
    if(nDmrsCdmGrpsNoData==1)
    {
        nDataSym += drvdUeGrpPrms.nDmrsSyms;
    }

    const uint16_t dmrsMaxLen  = drvdUeGrpPrms.dmrsMaxLen;
    const uint16_t nDmrsSym    = drvdUeGrpPrms.nDmrsSyms / dmrsMaxLen;

    //--------------------------------------------------------------------------------------------------------
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TDataRx>::type     TComplexDataRx;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    bool enableCfoCorrection = (0 != drvdUeGrpPrms.enableCfoCorrection);
    bool enableTdi = (0 != drvdUeGrpPrms.enablePuschTdi) && nDmrsSym > 1;
    if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
    {
        enableCfoCorrection = false;
        enableTdi = false;
    }

    // clang-format off
    uint16_t startPrb           = drvdUeGrpPrms.startPrb;
    uint8_t *dataSymLoc         = drvdUeGrpPrms.dataSymLoc;
    uint8_t *dmrsSymLoc         = drvdUeGrpPrms.dmrsSymLoc;
    uint8_t *pUeGrpLayerToUeIdx = drvdUeGrpPrms.ueGrpLayerToUeIdx;
    //uint8_t enableTfPrcd        = drvdUeGrpPrms.enableTfPrcd;

    tensor_ref<const TComplexStorageIn> tCoef       (drvdUeGrpPrms.tInfoEqCoef.pAddr         , drvdUeGrpPrms.tInfoEqCoef.strides         ); // (N_LAYERS, N_BS_ANTS, NF, NH)
    tensor_ref<const TComplexStorageIn> tCfoEst     (drvdUeGrpPrms.tInfoCfoEst.pAddr         , drvdUeGrpPrms.tInfoCfoEst.strides         ); // (MAX_ND_SUPPORTED, N_LAYERS)
    tensor_ref<const TStorageIn>        tReeDiagInv (drvdUeGrpPrms.tInfoReeDiagInv.pAddr     , drvdUeGrpPrms.tInfoReeDiagInv.strides     ); // (N_LAYERS, NF, NH)
    tensor_ref<const TComplexDataRx>    tDataRx     (drvdUeGrpPrms.tInfoDataRx.pAddr         , drvdUeGrpPrms.tInfoDataRx.strides         ); // (NF, ND, N_BS_ANTS)
    tensor_ref<TComplexStorageOut>      tDataEq     (drvdUeGrpPrms.tInfoDataEq.pAddr         , drvdUeGrpPrms.tInfoDataEq.strides         ); // (N_LAYERS, NF, ND)
#ifdef ENABLE_DEBUG
    tensor_ref<TComplexStorageOut>      tDbg        (drvdUeGrpPrms.tInfoChEqSoftDempDbg.pAddr, drvdUeGrpPrms.tInfoChEqSoftDempDbg.strides);
#endif

    //--------------------------------------------------------------------------------------------------------

    const uint32_t FREQ_IDX = threadIdx.x;
    const uint32_t DATA_SYMB_ABS_IDX = threadIdx.y;

    if (DATA_SYMB_ABS_IDX >= nDataSym) return;

    const uint32_t GMEM_WR_FREQ_IDX = FREQ_IDX;

    // PRB index processed by this thread
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB;

    // Subcarrier sample location in global memory
    const uint32_t GMEM_ABS_WR_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + GMEM_WR_FREQ_IDX;
    const uint32_t GMEM_ABS_RD_FREQ_IDX = GMEM_ABS_WR_FREQ_IDX + 12 * startPrb;

    // Cache commonly used index once
    const uint8_t symIdx = dataSymLoc[DATA_SYMB_ABS_IDX];

    if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
    {
        if(!((SYMBOL_BITMASK>>symIdx)&1))
        {
            return;
        }
    }

    static_assert(EQ_SOFT_DEMAP_USE_TEX == 1 || EQ_SOFT_DEMAP_USE_TEX == 2, "v4 soft demapper kernel assumes EQ_SOFT_DEMAP_USE_TEX == 1 or 2");

    //--------------------------------------------------------------------------------------------------------
    // Compute interpolated equalizer coefficients
    TCompute alpha1;
    TCompute alpha2;
    uint32_t dmrsIdx = 1;

    if (enableTdi)
    {
         while ((dmrsIdx<(nDmrsSym-1))&&(dmrsSymLoc[(dmrsIdx+1) * dmrsMaxLen-1] < symIdx))
         {
             dmrsIdx++;
         }

        alpha1 = (dmrsSymLoc[dmrsIdx*dmrsMaxLen] - static_cast<uint8_t>(symIdx)) / static_cast<TCompute>(dmrsSymLoc[dmrsIdx*dmrsMaxLen] - dmrsSymLoc[(dmrsIdx-1)*dmrsMaxLen]);
        alpha2 = (static_cast<uint8_t>(symIdx) - dmrsSymLoc[(dmrsIdx-1)*dmrsMaxLen]) / static_cast<TCompute>(dmrsSymLoc[dmrsIdx*dmrsMaxLen] - dmrsSymLoc[(dmrsIdx-1)*dmrsMaxLen]);
    }

    //--------------------------------------------------------------------------------------------------------
    // Process

    TComplexCompute softEst = cuGet<TComplexCompute>(0.f);

    // cache tCoef into shared mem to avoid repeated access to gmem; +1 if you want, I can copy the full  padding to avoid bank conflicts
    // Store all dIdx planes so each thread can use its own dmrsIdx
    __shared__ __align__(16)
    TComplexCompute sC[N_BS_ANTS][N_MAX_DMRS_SYMS][CUPHY_N_TONES_PER_PRB + 1];

    if (enableTdi)
    {
        // TDI path -------------------------------------------------------------------
        // Cooperatively load into shared mem
        if (threadIdx.y < nDmrsSym)
        {
            const int32_t strideAnt = tCoef.strides[0];
            const int32_t strideH   = tCoef.strides[4];
            const int dIdx  = threadIdx.y;
            int32_t coefOff = tCoef.offset(0, FREQ_IDX, layerIdx, PRB_IDX, 0) + dIdx * strideH;

#pragma unroll
            for (int ant = 0; ant < (int)N_BS_ANTS; ++ant)
            {
                sC[ant][dIdx][FREQ_IDX] = type_convert<TComplexCompute>(tCoef.addr[coefOff]);
                coefOff += strideAnt;
            }
        }
        __syncthreads();

        TComplexCompute Cnext;
        TComplexCompute Ynext;

        // prefetch; Each thread uses its own dmrsIdx
        Cnext = (sC[0][dmrsIdx - 1][FREQ_IDX] * alpha1 + sC[0][dmrsIdx][FREQ_IDX] * alpha2);
        Ynext = type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, symIdx, 0));

#pragma unroll
        for (int ant = 0; ant + 1 < (int)N_BS_ANTS; ant++) {
            softEst = cuCma(Cnext, Ynext, softEst);
            // prefetch next
            Cnext = (sC[ant + 1][dmrsIdx - 1][FREQ_IDX] * alpha1 + sC[ant + 1][dmrsIdx][FREQ_IDX] * alpha2);
            Ynext = type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, symIdx, ant + 1));
        }
        // tail
        softEst = cuCma(Cnext, Ynext, softEst);
    }
    else
    {
        // non-TDI path ---------------------------------------------------------------
        // Load once for DATA_SYMB_ABS_IDX = 0 (threadIdx.y==0) into shared and reuse
        if (threadIdx.y == 0)
        {
            const int32_t strideAnt = tCoef.strides[0];
            int32_t coefOff = tCoef.offset(0, FREQ_IDX, layerIdx, PRB_IDX, 0);
#pragma unroll
            for (int ant = 0; ant < (int)N_BS_ANTS; ++ant)
            {
                sC[ant][0][FREQ_IDX] = type_convert<TComplexCompute>(tCoef.addr[coefOff]);
                coefOff += strideAnt;
            }
        }
        __syncthreads();

        // prefetch
        TComplexCompute Cnext = sC[0][0][FREQ_IDX];
        TComplexCompute Ynext = type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, symIdx, 0));

#pragma unroll
        for (int ant = 0; ant + 1 < (int)N_BS_ANTS; ant++) {
            softEst = cuCma(Cnext, Ynext, softEst);
            // prefetch next
            Cnext = sC[ant + 1][0][FREQ_IDX];
            Ynext = type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, symIdx, ant + 1));
        }
        // tail
        softEst = cuCma(Cnext, Ynext, softEst);
    }

    if(enableCfoCorrection)
    {
        softEst = cuCmul(softEst, type_convert<TComplexCompute>(tCfoEst(symIdx, pUeGrpLayerToUeIdx[layerIdx])));
    }

    tDataEq(layerIdx, GMEM_ABS_WR_FREQ_IDX, DATA_SYMB_ABS_IDX) = type_convert<TComplexStorageOut>(softEst);

} //eqMmseEqualizationKernel_v4


// ULPIA soft demap only (equalization is external). Same wide-block geometry as
// eqMmseSoftDemapKernel_v4 / after-DFT demap: each block spans DFT_SD_TONES_PER_BLK
// contiguous tones so warps cover 32-tone rows, and EQ_SD_SYM_ROWS_LE8 symbol rows
// stride the data-symbol loop. Layers live in grid.y (no per-CTA layer packing).
// Inputs/outputs column major. Note: NF = N_PRB_TONES * N_PRB.
template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,            // kept to match the 7.2a kernel template family
          uint16_t SYMBOL_BITMASK,
          bool enableTfPrcd,
          bool enableTdi>
__device__ void
eqMmseSoftDemapULPIAKernel(const puschRxChEqStatDescr_t *pStatDescr,
                            const cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms,
                            bool (&smem_is_dmrs_symbol)[OFDM_SYMBOLS_PER_SLOT],
                            int  (&smem_llr_addr_offset)[OFDM_SYMBOLS_PER_SLOT])
{
    static_assert(N_BS_ANTS >= 1, "N_BS_ANTS is part of the kernel template family");
    // Externally provided tensors (pTX_ULPIA / pTReeInv_ULPIA):
    //   tDataEq:      (NF_cell, ND, N_LAYERS) cell-global frequency axis.
    //   tReeDiagInv:  (N_SC, N_LAYERS, N_PRB_cell, NH) cell-global PRB axis
    //                 (index as PRB_IDX + startPrb).
    constexpr uint32_t TONES    = DFT_SD_TONES_PER_BLK;
    constexpr uint32_t SYM_ROWS = EQ_SD_SYM_ROWS_LE8;

    const uint16_t nPrb        = drvdUeGrpPrms.nPrb;
    const uint32_t nAllocTones = static_cast<uint32_t>(nPrb) * CUPHY_N_TONES_PER_PRB;
    const uint32_t blkTone0    = blockIdx.x * TONES;
    if(blkTone0 >= nAllocTones) return;
    const uint32_t N_LAYERS = drvdUeGrpPrms.nLayers;
    const uint32_t layerIdx = blockIdx.y;
    if (layerIdx >= N_LAYERS) return;

    uint16_t nDataSym = drvdUeGrpPrms.nDataSym;
    const uint8_t nDmrsCdmGrpsNoData = drvdUeGrpPrms.nDmrsCdmGrpsNoData;
    if(nDmrsCdmGrpsNoData==1)
    {
        nDataSym += drvdUeGrpPrms.nDmrsSyms;
    }

    const uint16_t dmrsMaxLen  = drvdUeGrpPrms.dmrsMaxLen;
    const uint16_t nDmrsSym    = drvdUeGrpPrms.nDmrsSyms / dmrsMaxLen;

    typedef typename complex_from_scalar<TCompute>::type TComplexCompute;
    typedef typename complex_from_scalar<TDataRx>::type  TComplexDataRx;

    const uint16_t startPrb                          = drvdUeGrpPrms.startPrb;
    const uint8_t* __restrict__ dataSymLoc           = drvdUeGrpPrms.dataSymLoc;
    const uint8_t* __restrict__ dmrsSymLoc           = drvdUeGrpPrms.dmrsSymLoc;
    const uint8_t* __restrict__ qam                  = drvdUeGrpPrms.qam;

    tensor_ref<const TStorageIn>        tReeDiagInv (drvdUeGrpPrms.tInfoReeDiagInv.pAddr     , drvdUeGrpPrms.tInfoReeDiagInv.strides     );
    tensor_ref<const TComplexDataRx>    tDataEq     (drvdUeGrpPrms.tInfoDataEq.pAddr         , drvdUeGrpPrms.tInfoDataEq.strides         );
    tensor_ref<TStorageOut>             tLlr        (drvdUeGrpPrms.tInfoLLR.pAddr            , drvdUeGrpPrms.tInfoLLR.strides            );
    tensor_ref<TStorageOut>             tLlrCdm1    (drvdUeGrpPrms.tInfoLLRCdm1.pAddr        , drvdUeGrpPrms.tInfoLLRCdm1.strides        );

    const uint32_t tid = threadIdx.y * TONES + threadIdx.x;

    if constexpr (!enableTfPrcd)
    {
        if ((nDataSym > 0) && (nDmrsCdmGrpsNoData==1)) {
            constexpr uint32_t WARP_SIZE = 32;
            const uint32_t warp_id = tid / WARP_SIZE;

            if (warp_id == 0) {
                for (uint32_t t = tid; t < OFDM_SYMBOLS_PER_SLOT; t += WARP_SIZE) {
                    smem_is_dmrs_symbol[t] = false;
                    smem_llr_addr_offset[t] = 0;
                }

                __syncwarp();

                for (uint8_t dmrs_idx=tid; dmrs_idx<drvdUeGrpPrms.nDmrsSyms; dmrs_idx += WARP_SIZE) {
                    smem_is_dmrs_symbol[dmrsSymLoc[dmrs_idx]] = true;
                }

                __syncwarp();

                const int addr_accum_per_data_sym = tLlr.strides[3];
                const int addr_accum_per_dmrs_sym = (tLlr.strides[3]>>1);
                for (uint32_t t = dataSymLoc[0]+1+tid; t < OFDM_SYMBOLS_PER_SLOT; t += WARP_SIZE) {
                    smem_llr_addr_offset[t] = (smem_is_dmrs_symbol[t-1] ? addr_accum_per_dmrs_sym : addr_accum_per_data_sym);
                }

                __syncwarp();

                if (tid == 0) {
                    for (int i = dataSymLoc[0]+1; i < OFDM_SYMBOLS_PER_SLOT; i++) {
                        smem_llr_addr_offset[i] += smem_llr_addr_offset[i-1];
                    }
                }
            }

            __syncthreads();
        }
    }

    const uint32_t TONE_IDX = blkTone0 + threadIdx.x;
    if (TONE_IDX >= nAllocTones) return;

    const uint32_t PRB_IDX  = TONE_IDX / CUPHY_N_TONES_PER_PRB;
    const uint32_t FREQ_IDX = TONE_IDX - PRB_IDX * CUPHY_N_TONES_PER_PRB;

    const uint32_t GMEM_ABS_WR_FREQ_IDX = TONE_IDX;
    const uint32_t GMEM_ABS_RD_FREQ_IDX = GMEM_ABS_WR_FREQ_IDX + CUPHY_N_TONES_PER_PRB * startPrb;

    static_assert(EQ_SOFT_DEMAP_USE_TEX == 1 || EQ_SOFT_DEMAP_USE_TEX == 2, "v4 soft demapper kernel assumes EQ_SOFT_DEMAP_USE_TEX == 1 or 2");

    const uint8_t pamBitLen = qam[layerIdx] / 2;

    const TComplexDataRx* __restrict__ const eqBase      = tDataEq.addr + GMEM_ABS_RD_FREQ_IDX * tDataEq.strides[0]
                                                                         + layerIdx * tDataEq.strides[2];
    const int32_t                            eqSymStride = tDataEq.strides[1];

    const TStorageIn* __restrict__ const reeBase    = tReeDiagInv.addr + tReeDiagInv.offset(FREQ_IDX, layerIdx, PRB_IDX + startPrb, 0);
    const int32_t                        reeHStride = tReeDiagInv.strides[3];

    TStorageOut* const llrBase      = tLlr.addr + tLlr.offset(0, layerIdx, GMEM_ABS_WR_FREQ_IDX, 0);
    const int32_t      llrSymStride = tLlr.strides[3];

    TStorageOut* cdm1BaseData = nullptr;
    TStorageOut* cdm1BaseDmrs = nullptr;
    if constexpr (!enableTfPrcd)
    {
        if (nDmrsCdmGrpsNoData == 1)
        {
            const int32_t llrS1 = tLlr.strides[1];
            const int32_t llrS2 = tLlr.strides[2];
            cdm1BaseData = tLlrCdm1.addr + llrS1 * layerIdx + llrS2 * GMEM_ABS_WR_FREQ_IDX;
            cdm1BaseDmrs = tLlrCdm1.addr + llrS1 * layerIdx + llrS2 * (GMEM_ABS_WR_FREQ_IDX >> 1);
        }
    }
    const bool oddTone = (GMEM_ABS_WR_FREQ_IDX & 1);

    TComplexCompute* dftBase      = nullptr;
    int32_t          dftSymStride = 0;
    if constexpr (enableTfPrcd)
    {
        tensor_ref<TComplexCompute> tDataEqDft(drvdUeGrpPrms.tInfoDataEqDft.pAddr, drvdUeGrpPrms.tInfoDataEqDft.strides);
        dftBase      = tDataEqDft.addr + tDataEqDft.offset(GMEM_ABS_WR_FREQ_IDX);
        dftSymStride = tDataEqDft.strides[0] * nAllocTones;
    }

    uint8_t lastDmrsFirstInst = 0;
    if constexpr (enableTdi)
    {
        lastDmrsFirstInst = dmrsSymLoc[dmrsMaxLen - 1];
    }

    TCompute ree0{};
    TCompute reeLate{};
    if constexpr (!enableTfPrcd)
    {
        ree0    = type_convert<TCompute>(__ldcs(reeBase));
        reeLate = ree0;
        if constexpr (enableTdi)
        {
            if (nDmrsSym == 2)
            {
                reeLate = type_convert<TCompute>(__ldcs(reeBase + reeHStride));
            }
        }
    }

    for (uint32_t s = threadIdx.y; s < nDataSym; s += SYM_ROWS)
    {
        const uint8_t symIdx = dataSymLoc[s];

        if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
        {
            if(!((SYMBOL_BITMASK>>symIdx)&1))
            {
                continue;
            }
        }

        const TComplexCompute softEst = type_convert<TComplexCompute>(__ldcs(eqBase + s * eqSymStride));

        if constexpr (!enableTfPrcd)
        {
            TStorageOut* LLRdst = llrBase + s * llrSymStride;

            TStorageOut* LLRCdm1dst = nullptr;
            uint8_t write_flag = 0;
            if(nDmrsCdmGrpsNoData==1)
            {
                const uint8_t dmrs_flag = smem_is_dmrs_symbol[symIdx];
                const int addr_offset = smem_llr_addr_offset[symIdx];

                if(dmrs_flag)
                {
                    write_flag = oddTone;
                    LLRCdm1dst = cdm1BaseDmrs + addr_offset;
                }
                else
                {
                    write_flag = 1;
                    LLRCdm1dst = cdm1BaseData + addr_offset;
                }
            }

            uint32_t dmrsIdx = 1;
            if constexpr (enableTdi)
            {
                while ((dmrsIdx<(nDmrsSym-1))&&(dmrsSymLoc[(dmrsIdx+1) * dmrsMaxLen-1] < symIdx))
                {
                    dmrsIdx++;
                }
            }

            TCompute reeDiagInv;
            if (enableTdi && symIdx > lastDmrsFirstInst) {
                reeDiagInv = (nDmrsSym == 2) ? reeLate : type_convert<TCompute>(__ldcs(reeBase + dmrsIdx * reeHStride));
            } else {
                reeDiagInv = ree0;
            }

#if(EQ_SOFT_DEMAP_USE_TEX == 2)
            ch_eq_simplified_soft_demapper<TStorageOut, TCompute>(0,
                                                                  pamBitLen,
                                                                  reeDiagInv,
                                                                  softEst,
                                                                  LLRdst,
                                                                  write_flag ? LLRCdm1dst : nullptr);
#elif(EQ_SOFT_DEMAP_USE_TEX == 1)
            ch_eq_soft_demapper_tex<TStorageOut, TCompute>(0,
                                                           pamBitLen,
                                                           reeDiagInv,
                                                           softEst,
                                                           LLRdst,
                                                           pStatDescr->demapper_tex,
                                                           write_flag ? LLRCdm1dst : nullptr);
#else
    #error "Unsupported EQ_SOFT_DEMAP_USE_TEX value"
#endif
        }
        else
        {
            if (layerIdx != 0) return;
            dftBase[s * dftSymStride] = softEst;
        }
    }

} //eqMmseSoftDemapULPIAKernel

// Device copies of host DFT-s-OFDM tables. Host constexpr storage is not safe to index from
// kernels; populate via Driver API (cuMemcpyHtoD) before IDFT / workspace init (per CUDA device).
__constant__ uint8_t  c_cuphyPuschDftSOfdmNprbToRow[cuphy::CUPHY_PUSCH_DFT_S_OFDM_NPRB_TO_ROW_SIZE];
__constant__ uint16_t c_cuphyPuschDftSOfdmDftSizes[cuphy::CUPHY_PUSCH_DFT_S_OFDM_NUM_BLUESTEIN_ROWS];

// Resolve a host-compiled __constant__ symbol and copy host bytes with cuMemcpyHtoD (CE.1).
// cudaGetSymbolAddress is the runtime bridge for symbols in this translation unit, analogous to
// cudaGetFuncBySymbol for kernel handles.
static cuphyStatus_t copyHostToDeviceConstantSymbol(const void* hostSrc,
                                                    const void* symbol,
                                                    size_t      copyBytes,
                                                    const char* symbolName)
{
    void*       devSymbolPtr = nullptr;
    size_t      symbolSize   = 0;
    cudaError_t cudaErr      = cudaGetSymbolAddress(&devSymbolPtr, symbol);
    if(cudaErr != cudaSuccess)
    {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "{}: cudaGetSymbolAddress({}) failed: {}",
                   __FUNCTION__,
                   symbolName,
                   cudaGetErrorString(cudaErr));
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    cudaErr = cudaGetSymbolSize(&symbolSize, symbol);
    if(cudaErr != cudaSuccess)
    {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "{}: cudaGetSymbolSize({}) failed: {}",
                   __FUNCTION__,
                   symbolName,
                   cudaGetErrorString(cudaErr));
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    if(copyBytes > symbolSize)
    {
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "{}: {} copy size {} exceeds symbol size {}",
                   __FUNCTION__,
                   symbolName,
                   copyBytes,
                   symbolSize);
        return CUPHY_STATUS_INTERNAL_ERROR;
    }

    const CUresult cuErr = cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(devSymbolPtr), hostSrc, copyBytes);
    if(cuErr != CUDA_SUCCESS)
    {
        const char* errStr = nullptr;
        cuGetErrorString(cuErr, &errStr);
        NVLOGE_FMT(NVLOG_PUSCH,
                   AERIAL_CUPHY_EVENT,
                   "{}: cuMemcpyHtoD({}) failed: {}",
                   __FUNCTION__,
                   symbolName,
                   errStr ? errStr : "unknown");
        return CUPHY_STATUS_INTERNAL_ERROR;
    }
    return CUPHY_STATUS_SUCCESS;
}

// __constant__ memory is per device and the copy targets the calling thread's current device,
// so the tables are seeded on every init instead of being cached: a cache shared across the
// PuschRx instances that cuBB creates concurrently would need locking, and skipping the copy for
// a device that was never seeded leaves the tables zero-filled (every nPrb would map to row 0).
// init() is not on the slot critical path and the two tables are a few hundred bytes.
static cuphyStatus_t syncDftSOfdmConstantTables()
{
    const auto& hostNprbToRow = cuphy::getDftSOfdmNprbToRowTable();
    {
        // Full table copy includes INVALID (0xFF) for unsupported nPrb - fail closed after sync.
        const cuphyStatus_t status =
            copyHostToDeviceConstantSymbol(hostNprbToRow.data(),
                                           c_cuphyPuschDftSOfdmNprbToRow,
                                           hostNprbToRow.size() * sizeof(uint8_t),
                                           "c_cuphyPuschDftSOfdmNprbToRow");
        if(status != CUPHY_STATUS_SUCCESS)
        {
            return status;
        }
    }
    const auto& hostDftSizes = cuphy::CUPHY_PUSCH_DFT_S_OFDM_DFT_SIZES;
    {
        const cuphyStatus_t status =
            copyHostToDeviceConstantSymbol(hostDftSizes.data(),
                                           c_cuphyPuschDftSOfdmDftSizes,
                                           hostDftSizes.size() * sizeof(uint16_t),
                                           "c_cuphyPuschDftSOfdmDftSizes");
        if(status != CUPHY_STATUS_SUCCESS)
        {
            return status;
        }
    }

    return CUPHY_STATUS_SUCCESS;
}

// Map (nPrb, Bluestein FFT size) -> workspace row. Returns INVALID if unsupported or FFT mismatch
// (preserves the early-return semantics of the previous DFTSize if/else ladder).
__device__ __forceinline__ uint8_t cuphyPuschDftSOfdmBluesteinRow(uint16_t nPrb, uint16_t blueFftSize)
{
    if(nPrb >= cuphy::CUPHY_PUSCH_DFT_S_OFDM_NPRB_TO_ROW_SIZE)
    {
        return cuphy::CUPHY_PUSCH_DFT_S_OFDM_INVALID_ROW;
    }
    const uint8_t row = c_cuphyPuschDftSOfdmNprbToRow[nPrb];
    if(row == cuphy::CUPHY_PUSCH_DFT_S_OFDM_INVALID_ROW)
    {
        return cuphy::CUPHY_PUSCH_DFT_S_OFDM_INVALID_ROW;
    }
    return (cuphy::getDftSOfdmBluesteinFftWidthForRow(row) == blueFftSize)
               ? row
               : cuphy::CUPHY_PUSCH_DFT_S_OFDM_INVALID_ROW;
}

template <class FFT,
          typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint16_t SYMBOL_BITMASK>
__global__ void bluestein_Idft_kernel(puschRxChEqIdftStatDescr_t* pIdftStatDescr, puschRxChEqSoftDemapDynDescr_t* pDynDescr)
{
    puschRxChEqSoftDemapDynDescr_t& dynDescr = *(pDynDescr);
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];
    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];
    uint8_t  enableTfPrcd       = drvdUeGrpPrms.enableTfPrcd;

    if(enableTfPrcd!=1) return;
    if(blockIdx.x>=drvdUeGrpPrms.nDataSym) return;

    uint8_t *dataSymLoc = drvdUeGrpPrms.dataSymLoc;
    if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
    {
        if(!((SYMBOL_BITMASK>>dataSymLoc[blockIdx.x])&1))
        {
            return;
        }
    }

    using namespace cufftdx;
    const uint16_t blue_fft_size = size_of<FFT>::value;
    const uint16_t DFTSize = CUPHY_N_TONES_PER_PRB * drvdUeGrpPrms.nPrb;
    const uint8_t locBluesteinWorkspace = cuphyPuschDftSOfdmBluesteinRow(drvdUeGrpPrms.nPrb, blue_fft_size);
    if(locBluesteinWorkspace == cuphy::CUPHY_PUSCH_DFT_S_OFDM_INVALID_ROW)
    {
        return;
    }

    if(locBluesteinWorkspace >= pIdftStatDescr->nBluesteinWorkspaceRows)
    {
        return;
    }

    puschRxChEqIdftStatDescr_t& idftStatDescr = *(pIdftStatDescr);

    extern __shared__ unsigned char shared_mem[];
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    // Workspace rows hold contiguous FFT bins (pitch = bluesteinWorkspaceFftWidth), so consecutive
    // threads walking the Bluestein index read consecutive addresses. Indexing the tensor as
    // (row, bin) instead would stride bins by nRows and serialize these loads.
    const size_t wsRowBase = static_cast<size_t>(locBluesteinWorkspace) *
                             static_cast<size_t>(idftStatDescr.bluesteinWorkspaceFftWidth);
    TComplexCompute* const timeRow =
        static_cast<TComplexCompute*>(idftStatDescr.tInfoDftBluesteinWorkspaceTime.pAddr) + wsRowBase;
    TComplexCompute* const freqRow =
        static_cast<TComplexCompute*>(idftStatDescr.tInfoDftBluesteinWorkspaceFreq.pAddr) + wsRowBase;
    tensor_ref<TComplexCompute>         tDataEqDft                  (drvdUeGrpPrms.tInfoDataEqDft.pAddr, drvdUeGrpPrms.tInfoDataEqDft.strides);                                 //(NF*ND)

    using complex_type = typename FFT::value_type;
    const unsigned int stride = size_of<FFT>::value / FFT::elements_per_thread;
    complex_type input[FFT::storage_size];

    assert(stride == FFT::max_threads_per_block);

    // SR - was Idft_1
    // Cache time-domain Bluestein chirps: reused after the second FFT (saves a second GMEM pass).
    complex_type chirpTime[FFT::elements_per_thread];

    int indexIn = threadIdx.x + DFTSize * blockIdx.x;
    int indexWorkspaceTime = threadIdx.x;

#pragma unroll
    for (int i = 0; i < FFT::elements_per_thread; ++i){

      if((threadIdx.x + i * stride) < DFTSize) {
        const auto chirp = __ldg(timeRow + indexWorkspaceTime);
        chirpTime[i].x = chirp.x;
        chirpTime[i].y = chirp.y;
        // swap real<->imag for inverse FFT
        input[i].y = tDataEqDft(indexIn + i * stride).x;
        input[i].x = tDataEqDft(indexIn + i * stride).y;
        input[i] *= chirpTime[i];
        indexWorkspaceTime += stride;
      }
      else {
        chirpTime[i].x = 0.0f;
        chirpTime[i].y = 0.0f;
        input[i].x = 0.0f;
        input[i].y = 0.0f;
      }
    }

    FFT().execute(input, shared_mem);

    int indexWorkspaceFreq = threadIdx.x;
#pragma unroll
    for (unsigned int i = 0; i < FFT::elements_per_thread; ++i) {
        input[i] *= __ldg(freqRow + indexWorkspaceFreq);
        input[i].y = -input[i].y; // conjugate
        indexWorkspaceFreq += stride;
    }

    FFT().execute(input, shared_mem);

    // Keep FP32 scale in the hot path (avoid FP64 muls on each element).
    const TCompute dftscale = static_cast<TCompute>(
        1.0 / (static_cast<double>(size_of<FFT>::value) * sqrt(static_cast<double>(DFTSize))));

    ////////////////////////////////////////////////////////////////////////////////
    // We can limit the last loop to just max_meaningful_ept, other values are not needed.
    const unsigned int max_meaningful_ept = (DFTSize + (stride - 1)) / stride;
    const int indexOut = threadIdx.x + DFTSize * blockIdx.x;
#pragma unroll
    for (unsigned int i = 0; i < FFT::elements_per_thread; ++i) {

      if(i < max_meaningful_ept && (threadIdx.x + i * stride) < DFTSize) {

        input[i].y = -input[i].y * dftscale; // conjugate and scale
        input[i].x = input[i].x * dftscale;

        input[i] *= chirpTime[i];

        // Make swap real<->imag for inverse FFT
        const auto tmp = input[i].x;
        input[i].x     = input[i].y;
        input[i].y     = tmp;
        tDataEqDft(indexOut + i * stride).x = input[i].x;
        tDataEqDft(indexOut + i * stride).y = input[i].y;

      }

    }

}

// Per-PRB after-DFT soft demap. Equalizer coefficients were already applied before the IDFT.
// dimBlock: (DFT_SD_TONES_PER_BLK, N_THRD_BLK_DATA_SYMBS)
// dimGrid : (ceil(N_PRB/DFT_SD_PRBS_PER_BLK), N_DATA_SYMBS/N_THRD_BLK_DATA_SYMBS, N_UE_GRPS)
// Note: NF = N_PRB_TONES * N_PRB
template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,            // # of BS antenna (# of cols of C matrix)
          uint32_t N_SYMBS_PER_THRD_BLK, // # of data symbols processed by a thread block
          uint16_t SYMBOL_BITMASK>
__device__ void
eqMmseSoftDemapAfterDftKernel_v2(puschRxChEqStatDescr_t* pStatDescr, puschRxChEqSoftDemapDynDescr_t* pDynDescr)
{
    //--------------------------------------------------------------------------------------------------------
    // Setup local parameters based on descriptor
    // puschRxChEqStatDescr_t&         statDescr = *(pStatDescr);
    puschRxChEqSoftDemapDynDescr_t& dynDescr = *(pDynDescr);

    // Early exit check
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be
    // processed by this thread block does not exist in the UE group
    const uint32_t LOCAL_PRB = threadIdx.x / CUPHY_N_TONES_PER_PRB;
    const uint32_t PRB_IDX  = blockIdx.x * DFT_SD_PRBS_PER_BLK + LOCAL_PRB;
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];

    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];
    const uint32_t N_LAYERS = drvdUeGrpPrms.nLayers;

    uint8_t  enableTfPrcd       = drvdUeGrpPrms.enableTfPrcd;

    if(enableTfPrcd!=1) return;

    const uint16_t nPrb = drvdUeGrpPrms.nPrb;
    if(PRB_IDX >= nPrb) return;

    const uint16_t nDataSym = drvdUeGrpPrms.nDataSym;
    const uint16_t dmrsMaxLen = drvdUeGrpPrms.dmrsMaxLen;
    const uint16_t nDmrsSym   = drvdUeGrpPrms.nDmrsSyms / dmrsMaxLen;
    uint8_t *qam                = drvdUeGrpPrms.qam;
    uint8_t *dataSymLoc         = drvdUeGrpPrms.dataSymLoc;
    uint8_t *dmrsSymLoc         = drvdUeGrpPrms.dmrsSymLoc;

    //--------------------------------------------------------------------------------------------------------
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TDataRx>::type     TComplexDataRx;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    typedef typename std::conditional<std::is_same<TStorageOut, __half>::value, float2, float4>::type TLlr;
    // static_assert(sizeof(TLlr) == sizeof(float4));
    bool enableTdi = (0 != drvdUeGrpPrms.enablePuschTdi) ? true : false;
    if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
    {
        enableTdi = false;
    }

    tensor_ref<const TStorageIn>        tReeDiagInv (drvdUeGrpPrms.tInfoReeDiagInv.pAddr     , drvdUeGrpPrms.tInfoReeDiagInv.strides     ); // (N_LAYERS, NF, NH)
    tensor_ref<TComplexCompute>         tDataEqDft  (drvdUeGrpPrms.tInfoDataEqDft.pAddr      , drvdUeGrpPrms.tInfoDataEqDft.strides      ); // (NF*ND)
    tensor_ref<TStorageOut>             tLlr        (drvdUeGrpPrms.tInfoLLR.pAddr            , drvdUeGrpPrms.tInfoLLR.strides            ); // (N_LLR, N_LAYERS, NF, ND)
    tensor_ref<TComplexStorageOut>      tDbg        (drvdUeGrpPrms.tInfoChEqSoftDempDbg.pAddr, drvdUeGrpPrms.tInfoChEqSoftDempDbg.strides);
    // clang-format on


    thread_block const& thisThrdBlk = this_thread_block();

    // @todos:
    // rename N_TONES_PER_PRB, N_SC to N_PRB_TONES
    // rename N_BS_ANTS to N_BB_PORTS
    // abbreviate _THREAD_ to _THRD_ to be consisten
    // replace FREQ with TONES

    //--------------------------------------------------------------------------------------------------------
    // Compute indices used for element access
    const uint32_t N_THREADS = thisThrdBlk.size();
    const uint32_t THRD_IDX  = thisThrdBlk.thread_rank();

    // Indices used for read access from GMEM: frequency first, BB port next
    // Y is laidout frequency first, so use threadIdx.x to read along frequency to perform a coalesced read
    const uint32_t GMEM_RD_FREQ_IDX    = threadIdx.x % CUPHY_N_TONES_PER_PRB;

    // Indices used for kernel shared memory access and writing to global memory: BB port first, frequency next
    const uint32_t FREQ_IDX    = GMEM_RD_FREQ_IDX;

    const uint32_t GMEM_WR_FREQ_IDX = FREQ_IDX;

    // PRB index processed by this thread
    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB;

    // Subcarrier sample location in global memory
    const uint32_t GMEM_ABS_WR_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + GMEM_WR_FREQ_IDX;

    // const uint32_t chEqTimeInstIdx = 0; // @todo: add high mobility support i.e. handle multiple estimates of C in time

    const uint32_t DATA_SYMB_IDX           = threadIdx.y;
    const uint32_t DATA_SYMB_ABS_START_IDX = blockIdx.y * N_SYMBS_PER_THRD_BLK;
    const uint32_t DATA_SYMB_ABS_IDX       = DATA_SYMB_ABS_START_IDX + DATA_SYMB_IDX;

    if (DATA_SYMB_ABS_IDX >= nDataSym) return;

    if((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
    {
        if(!((SYMBOL_BITMASK>>dataSymLoc[DATA_SYMB_ABS_IDX])&1))
        {
            return;
        }
    }

    uint16_t dmrsIdx = 0;
    if (enableTdi && nDmrsSym > 1)
    {
        while((dmrsIdx<(nDmrsSym-1))&&(dmrsSymLoc[(dmrsIdx+1) * dmrsMaxLen-1]<dataSymLoc[DATA_SYMB_ABS_IDX]))
        {
            dmrsIdx++;
        }
    }

    // Process
    for(int layerIdx = 0; layerIdx < N_LAYERS; ++layerIdx)
    {
        // Load QAM info for each layer
        uint8_t pamBitLen = qam[layerIdx] / 2;
        TCompute reeDiagInv = type_convert<TCompute>(tReeDiagInv(GMEM_RD_FREQ_IDX, layerIdx, PRB_IDX, dmrsIdx));
        TComplexCompute softEst = tDataEqDft(GMEM_ABS_WR_FREQ_IDX + DATA_SYMB_ABS_IDX*nPrb*CUPHY_N_TONES_PER_PRB);
//        /////DFT for DFT-s-OFDM/////
//        TComplexCompute softEst = cuGet<TComplexCompute>(0);
//        uint32_t sizeDft = nPrb*CUPHY_N_TONES_PER_PRB;
//
//        for(uint32_t idxDft = 0; idxDft < sizeDft; idxDft++)
//        {
//            TComplexCompute coeffDft;
//            coeffDft.x = (TCompute)cos(2 * M_PI / sizeDft * idxDft * GMEM_ABS_WR_FREQ_IDX);
//            coeffDft.y = (TCompute)sin(2 * M_PI / sizeDft * idxDft * GMEM_ABS_WR_FREQ_IDX);
//            softEst += (tDataEqDft(idxDft + DATA_SYMB_ABS_IDX*nPrb*CUPHY_N_TONES_PER_PRB) * coeffDft);
//        }
//        softEst.x *= (TCompute)(1/sqrt(sizeDft));
//        softEst.y *= (TCompute)(1/sqrt(sizeDft));
        ////////////////////////////////////////////////

        if(pamBitLen == 0)
        {
            // for pi/2 BPSK (cuphy_api.h: qamModOrder Value: 2,4,6,8 if transform precoding is disabled; 1,2,4,6,8 if transform precoding is enabled)
            if(GMEM_ABS_WR_FREQ_IDX%2==1)
            {
                TComplexCompute coeff;
                coeff.x = (TCompute)cos((-0.75f) * M_PI);
                coeff.y = (TCompute)sin((-0.75f) * M_PI);
                softEst = cuCmul(softEst, coeff);
            }
            else
            {
                TComplexCompute coeff;
                coeff.x = (TCompute)cos((-0.25f) * M_PI);
                coeff.y = (TCompute)sin((-0.25f) * M_PI);
                softEst = cuCmul(softEst, coeff);
            }
        }
        // Determine the output LLR address
        TStorageOut* LLRdst = tLlr.addr + tLlr.offset(0 * MAX_BITS_PAM,
                                                      layerIdx,
                                                      GMEM_ABS_WR_FREQ_IDX,
                                                      DATA_SYMB_ABS_IDX);
        // Perform the soft demapping operation
#if(EQ_SOFT_DEMAP_USE_TEX == 2)

        ch_eq_simplified_soft_demapper<TStorageOut, TCompute>(0,                         // PER_LAYER_THRD_IDX
                                                              pamBitLen,                 // nPamBits
                                                              reeDiagInv,                // noiseInv
                                                              softEst,                   // softEst
                                                              LLRdst);                   // LLR_output address


#elif(EQ_SOFT_DEMAP_USE_TEX == 1)
        // making sure layerIdx not
        // Overrunning array pamBitLen of 2 bytes at byte offset 2 using index layerIdx (which evaluates to 2).
        // coverity[overrun]
        ch_eq_soft_demapper_tex<TStorageOut, TCompute>(0,                         // PER_LAYER_THRD_IDX
                                                       pamBitLen,                 // nPamBits
                                                       reeDiagInv,                // noiseInv
                                                       softEst,                   // softEst
                                                       LLRdst,                    // LLR_output address
                                                       pStatDescr->demapper_tex); // texture object

#endif
    }
} //eqMmseSoftDemapAfterDftKernel_v2

// Soft demapper for 64 antenna, one warp processes 64 ant's data
// Per PRB equalizer coefficient application fused with soft demap
// Inputs and outputs assumed to be column major
// dimBlock: (N_BS_ANTS*N_PRB_TONES, N_THRD_BLK_DATA_SYMBS)
// dimGrid : (N_PRB, N_DATA_SYMBS/N_THRD_BLK_DATA_SYMBS)
// Note: NF = N_PRB_TONES * N_PRB
template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_LAYERS,             // # of layers (# of rows of C matrix)
          uint32_t N_SYMBS_PER_THRD_BLK> // # of data symbols processed by a thread block
__device__ void
eqMmseSoftDemapKernel_v3(puschRxChEqStatDescr_t* pStatDescr, const puschRxChEqSoftDemapDynDescr_t &dynDescr)
{
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u, N_LAYERS = %u, N_SYMBS_PER_THRD_BLK = %u\n",
                            __PRETTY_FUNCTION__,
                            gridDim.x, gridDim.y, gridDim.z,
                            blockDim.x, blockDim.y, blockDim.z,
                            64,
                            N_LAYERS,
                            N_SYMBS_PER_THRD_BLK);
    // Early exit check
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be
    // processed by this thread block does not exist in the UE group
    // PRB index processed by this thread
    const uint32_t PRB_IDX  = blockIdx.x;
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];

    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];

    const uint16_t nPrb = drvdUeGrpPrms.nPrb;
    if(PRB_IDX >= nPrb) return;

    //--------------------------------------------------------------------------------------------------------
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TDataRx>::type     TComplexDataRx;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    typedef typename std::conditional<std::is_same<TStorageOut, __half>::value, float2, float4>::type TLlr;
    // static_assert(sizeof(TLlr) == sizeof(float4));

    // clang-format off
    uint16_t startPrb   = drvdUeGrpPrms.startPrb;
    uint8_t *dataSymLoc = drvdUeGrpPrms.dataSymLoc;
    uint8_t *qam        = drvdUeGrpPrms.qam;
    tensor_ref<const TComplexStorageIn> tCoef       (drvdUeGrpPrms.tInfoEqCoef.pAddr         , drvdUeGrpPrms.tInfoEqCoef.strides         ); // (N_LAYERS, N_BS_ANTS, NF, NH)
    tensor_ref<const TStorageIn>        tReeDiagInv (drvdUeGrpPrms.tInfoReeDiagInv.pAddr     , drvdUeGrpPrms.tInfoReeDiagInv.strides     ); // (N_LAYERS, NF, NH)
    tensor_ref<const TComplexDataRx>    tDataRx     (drvdUeGrpPrms.tInfoDataRx.pAddr         , drvdUeGrpPrms.tInfoDataRx.strides         ); // (NF, ND, N_BS_ANTS)
    tensor_ref<TComplexStorageOut>      tDataEq     (drvdUeGrpPrms.tInfoDataEq.pAddr         , drvdUeGrpPrms.tInfoDataEq.strides         ); // (N_LAYERS, NF, ND)
    tensor_ref<TStorageOut>             tLlr        (drvdUeGrpPrms.tInfoLLR.pAddr            , drvdUeGrpPrms.tInfoLLR.strides            ); // (N_LLR, N_LAYERS, NF, ND)
    tensor_ref<TComplexStorageOut>      tDbg        (drvdUeGrpPrms.tInfoChEqSoftDempDbg.pAddr, drvdUeGrpPrms.tInfoChEqSoftDempDbg.strides);
    // clang-format on

    thread_block const& thisThrdBlk = this_thread_block();

    // @todos:
    // rename N_TONES_PER_PRB, N_SC to N_PRB_TONES
    // rename N_BS_ANTS to N_BB_PORTS
    // abbreviate _THREAD_ to _THRD_ to be consisten
    // replace FREQ with TONES

    //--------------------------------------------------------------------------------------------------------
    // Dimensions
    constexpr uint32_t N_BS_ANTS = 64; // Customized for 64 ANT
    constexpr uint32_t N_IQ = 2; // 2 samples: 1 I + 1 Q
    static_assert(N_BS_ANTS >= N_IQ, "Need N_IQ threads per PRB tone for soft demap compute");

    // Y         : Input data vector to be equalized
    constexpr uint32_t N_ROWS_Y = N_BS_ANTS;
    constexpr uint32_t N_COLS_Y = CUPHY_N_TONES_PER_PRB;

    // if bs_ants > 32, use one warp with a loop. For 64 ants, use one warps iterating twice to do the dot product
    constexpr uint32_t PRB_TONE_THRD_GRP_SIZE = (N_BS_ANTS > N_THREADS_PER_WARP) ? N_THREADS_PER_WARP : N_BS_ANTS;
    static_assert(PRB_TONE_THRD_GRP_SIZE <= N_THREADS_PER_WARP, "using co-operative groups to compute an inner product across N_BS_ANTS");

    // C         : coefficient matrix
    constexpr uint32_t N_ROWS_C = N_BS_ANTS;
    constexpr uint32_t N_COLS_C = CUPHY_N_TONES_PER_PRB;

    // ReeDiagInv: Inverse of the diagonal of residual error covariance matrix
    // constexpr uint32_t N_ELEMS_REE_DIAG_INV = CUPHY_N_TONES_PER_PRB;

    constexpr uint32_t N_INST = 2; // double buffer for pipelining

    //--------------------------------------------------------------------------------------------------------
    // Compute indices used for element access
    const uint32_t N_THREADS = thisThrdBlk.size();
    const uint32_t THRD_IDX  = thisThrdBlk.thread_rank();

    // Indices used for read access from GMEM: frequency first, BB port next
    // Y is laidout frequency first, so use threadIdx.x to read along frequency to perform a coalesced read
    const uint32_t GMEM_RD_FREQ_IDX    = threadIdx.x % CUPHY_N_TONES_PER_PRB;
    const uint32_t GMEM_RD_BB_PORT_IDX = threadIdx.x / CUPHY_N_TONES_PER_PRB;

    const uint32_t SMEM_WR_FREQ_IDX    = GMEM_RD_FREQ_IDX;
    const uint32_t SMEM_WR_BB_PORT_IDX = GMEM_RD_BB_PORT_IDX;
    // const uint32_t SMEM_WR_LAYER_IDX   = SMEM_WR_BB_PORT_IDX; // Needs boundary check with N_LAYERS

    // Indices used for kernel shared memory access and writing to global memory: BB port first, frequency next
    // uint32_t BB_PORT_IDX = threadIdx.x % N_BS_ANTS;
    // uint32_t FREQ_IDX    = threadIdx.x / N_BS_ANTS;
    const uint32_t BB_PORT_IDX = threadIdx.x & ((N_BS_ANTS >> 1) - 1);
    const uint32_t FREQ_IDX    = threadIdx.x >> 5;

    const uint32_t GMEM_WR_FREQ_IDX = FREQ_IDX;

    const uint32_t THRD_BLK_ABS_START_FREQ_IDX = PRB_IDX * CUPHY_N_TONES_PER_PRB;

    // Subcarrier sample location in global memory
    const uint32_t GMEM_ABS_RD_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + GMEM_RD_FREQ_IDX + 12*startPrb;
    const uint32_t GMEM_ABS_WR_FREQ_IDX = THRD_BLK_ABS_START_FREQ_IDX + GMEM_WR_FREQ_IDX;

    // const uint32_t chEqTimeInstIdx = 0; // @todo: add high mobility support i.e. handle multiple estimates of C in time

    const uint32_t DATA_SYMB_IDX           = threadIdx.y;
    const uint32_t DATA_SYMB_ABS_START_IDX = blockIdx.y * N_SYMBS_PER_THRD_BLK;
    const uint32_t DATA_SYMB_ABS_IDX       = DATA_SYMB_ABS_START_IDX + DATA_SYMB_IDX;

    const uint32_t SMEM_WR_DATA_SYMB_IDX = DATA_SYMB_IDX;

    // 1 tile per PRB tone, each tile of size N_BS_ANTS
    // The PRB tone thread group is used to compute the inner product across BB ports
    thread_block_tile<PRB_TONE_THRD_GRP_SIZE> const& prbToneThrdGrp =
        tiled_partition<PRB_TONE_THRD_GRP_SIZE>(thisThrdBlk);

    const uint32_t PER_LAYER_THRD_IDX = prbToneThrdGrp.thread_rank();

    //--------------------------------------------------------------------------------------------------------
    // SMEM1 allocation: C[N_INST], Y[N_SYMBS_PER_THRD_BLK] are overlaid (C, Y objects are both of the same size)
    constexpr uint32_t N_INST_SMEM       = (N_SYMBS_PER_THRD_BLK > N_INST) ? N_SYMBS_PER_THRD_BLK : N_INST;
    constexpr uint32_t N_SMEM_BLK1_ELEMS = (((N_ROWS_C + 1) * N_COLS_C) * N_INST_SMEM);
    __shared__ TComplexCompute smemBlk1[N_SMEM_BLK1_ELEMS];

    // SMEM2 allocation: ReeDiagInv
    // constexpr uint32_t N_SMEM_BLK2_ELEMS = (N_ELEMS_REE_DIAG_INV + 1) * N_INST;
    // __shared__ TCompute smemBlk2[N_SMEM_BLK2_ELEMS];

    constexpr uint32_t                                         SMEM_START_OFFSET_C = 0;
    block_3D<TComplexCompute*, N_ROWS_C + 1, N_COLS_C, N_INST> shC(&smemBlk1[SMEM_START_OFFSET_C]);

    // Y ooverlaid with  C
    constexpr uint32_t                                                       SMEM_START_OFFSET_Y = SMEM_START_OFFSET_C;
    block_3D<TComplexCompute*, N_ROWS_Y + 1, N_COLS_Y, N_SYMBS_PER_THRD_BLK> shY(&smemBlk1[SMEM_START_OFFSET_Y]);

    // constexpr uint32_t                                    SMEM_START_OFFSET_REE_DIAG_INV = 0;
    // block_2D<TCompute*, N_ELEMS_REE_DIAG_INV + 1, N_INST> shReeDiagInv(&smemBlk2[SMEM_START_OFFSET_REE_DIAG_INV]);
#if !EQ_SOFT_DEMAP_USE_TEX
    // Storage for LLRs
    __shared__ TLlr shLlr[CUPHY_N_TONES_PER_PRB * N_PAM_PER_QAM]; // [CUPHY_N_TONES_PER_PRB][N_PAM_PER_QAM];
    const uint32_t    LLR_START_IDX = FREQ_IDX * N_PAM_PER_QAM;

    // 2 scratchpad buffers, each of size MAX_BITS_PAM: one to store softBits and other to store minDist
    constexpr uint32_t PAM_LLR_COMP_WRK_BUF_LEN = 2 * MAX_BITS_PAM + 1;

    __shared__ TCompute shWrkBuf[CUPHY_N_TONES_PER_PRB * N_IQ * PAM_LLR_COMP_WRK_BUF_LEN];
    const uint32_t      WRK_BUF_START_IDX =
        ((FREQ_IDX * N_IQ) + PER_LAYER_THRD_IDX) * PAM_LLR_COMP_WRK_BUF_LEN;
#endif

    //--------------------------------------------------------------------------------------------------------
    // Load one time information: data to be equalized into shared memory

    // Each per PRB tone thread group co-operates to compute an inner product across N_BS_ANTS. However,
    // since data is laid out frequency first, use shared memory to transform from frequency first to BB port
    // first order.
    // Threads load gmemY[N_PRB_TONES][N_BS_ANTS][N_DATA_SYMBS_PER_THRD_BLK] to shmemY[N_BS_ANTS][N_PRB_TONES][N_DATA_SYMBS_PER_THRD_BLK]
    shY(SMEM_WR_BB_PORT_IDX, SMEM_WR_FREQ_IDX, SMEM_WR_DATA_SYMB_IDX) =
        type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, dataSymLoc[DATA_SYMB_ABS_IDX], GMEM_RD_BB_PORT_IDX));
    shY(SMEM_WR_BB_PORT_IDX + PRB_TONE_THRD_GRP_SIZE, SMEM_WR_FREQ_IDX, SMEM_WR_DATA_SYMB_IDX) =
        type_convert<TComplexCompute>(tDataRx(GMEM_ABS_RD_FREQ_IDX, dataSymLoc[DATA_SYMB_ABS_IDX], GMEM_RD_BB_PORT_IDX + PRB_TONE_THRD_GRP_SIZE));

    thisThrdBlk.sync();
    // TComplexCompute Y = shY(BB_PORT_IDX, FREQ_IDX, DATA_SYMB_IDX);

    //--------------------------------------------------------------------------------------------------------
    // Process
#ifdef ENABLE_DEBUG
    if((0 != blockIdx.x) || (0 != blockIdx.y)) return;
#endif

    //--------------------------------------------------------------------------------------------------------
    // Prefetch Coef for all N_SC subcarriers, all N_LAYERS and all N_BS_ANTS BB ports into registers

    // Prologue
    // Read coefficients, ReeDiagInv for the first iteration
    uint32_t currIdx     = 0;
    uint32_t nxtIdx      = currIdx ^ 0x1;
    uint32_t layerIdx    = 0;
    uint32_t nxtLayerIdx = layerIdx + 1;

    TComplexCompute C;

    // #pragma unroll
    for(nxtLayerIdx = layerIdx + 1; nxtLayerIdx <= N_LAYERS; ++nxtLayerIdx)
    {
        // Load QAM info for each layer
        uint8_t pamBitLen = qam[layerIdx] / 2;
        TComplexCompute prod = {0};
        // #pragma unroll
        for (uint32_t bbPortOffset = 0; bbPortOffset + PRB_TONE_THRD_GRP_SIZE <= N_BS_ANTS; bbPortOffset += PRB_TONE_THRD_GRP_SIZE)
        {
            TComplexCompute Y = shY(BB_PORT_IDX + bbPortOffset, FREQ_IDX, DATA_SYMB_IDX);

            // Read coefficients, ReeDiagInv for the next iteration
            if((0 == DATA_SYMB_IDX))
            {
                // shC(BB_PORT_IDX, FREQ_IDX, nxtIdx) =
                //     type_convert<TComplexCompute>(tCoef(BB_PORT_IDX, FREQ_IDX, nxtLayerIdx, PRB_IDX));
                C = type_convert<TComplexCompute>(tCoef(BB_PORT_IDX + bbPortOffset, PRB_IDX * 12 + FREQ_IDX, layerIdx, 0));
            }

            // Apply coefficients of a given layer to Y

            // Compute the product of coefficient vector C(0:N_BS_ANTS-1,freqIdx,layerIdx) with data vector
            // Y(0:N_BS_ANTS-1,freqIdx,symbIdx) using a co-operative group of N_BS_ANTS.
            // There is one such vector product per frequency bin
            // TComplexCompute prod = shC(BB_PORT_IDX, FREQ_IDX, currIdx) * Y;
            prod = cuCma(C, Y, prod);

#ifdef ENABLE_DEBUG
            printf("softDemap: C[%d][%d][%d][%d] = %f + j%f, y[%d][%d][%d] = %f + j%f, prod = %f + j%f\n", BB_PORT_IDX, FREQ_IDX, layerIdx, PRB_IDX, cuReal(shC(BB_PORT_IDX, FREQ_IDX, currIdx)), cuImag(shC(BB_PORT_IDX, FREQ_IDX, currIdx)), BB_PORT_IDX, FREQ_IDX, dataSymLoc(DATA_SYMB_ABS_IDX), cuReal(Y), cuImag(Y), cuReal(prod), cuImag(prod));
#endif
        }

        // Accumulate within the co-operative group of N_BS_ANTS threads to produce one element
        // of the result: C*y
        // Note that the result should be visible to all threads
        TComplexCompute softEst = thrdGrpAllReduceSum<TComplexCompute, PRB_TONE_THRD_GRP_SIZE>(prbToneThrdGrp, prod);
        TStorageOut* LLRdst = tLlr.addr + tLlr.offset(PER_LAYER_THRD_IDX * MAX_BITS_PAM,
                                layerIdx,
                                GMEM_ABS_WR_FREQ_IDX,
                                DATA_SYMB_ABS_IDX);

            TCompute noiseInv = tReeDiagInv(GMEM_RD_FREQ_IDX, layerIdx, PRB_IDX);

#if EQ_SOFT_DEMAP_USE_TEX
        ch_eq_soft_demapper_tex<TStorageOut, TCompute>(PER_LAYER_THRD_IDX,              // PER_LAYER_THRD_IDX
                                                       pamBitLen,                       // nPamBits
                                                       noiseInv,                        // noiseInv
                                                       softEst,                         // softEst
                                                       LLRdst,                          // LLR_output address
                                                       pStatDescr->demapper_tex);       // texture object
#else
        ch_eq_soft_demapper<TStorageOut, TCompute>(PER_LAYER_THRD_IDX,               // PER_LAYER_THRD_IDX
                                                   pamBitLen,                        // nPamBits
                                                   noiseInv,                         // noiseInv
                                                   softEst,                          // softEst
                                                   layerIdx,                         // layerIdx
                                                   shWrkBuf,                         // shWrkBuf
                                                   shLlr,                            // shLlr
                                                   GMEM_ABS_WR_FREQ_IDX,             // GMEM_ABS_WR_FREQ_IDX
                                                   DATA_SYMB_ABS_IDX,                // DATA_SYMB_ABS_IDX
                                                   LLR_START_IDX,                    // LLR_START_IDX
                                                   WRK_BUF_START_IDX,                // WRK_BUF_START_IDX
                                                   reinterpret_cast<TLlr*>(LLRdst)); // LLR output address
#endif

        if (pStatDescr->enableDebugEqOutput) {
            // Pick one of the N_BS_ANTS threads to store the resulting soft estimate
            if(2 == PER_LAYER_THRD_IDX) tDataEq(layerIdx, GMEM_ABS_WR_FREQ_IDX, DATA_SYMB_ABS_IDX) = type_convert<TComplexStorageOut>(softEst);
        }

        currIdx = nxtIdx;
        nxtIdx ^= 0x1;
        layerIdx = nxtLayerIdx;
    }
}

template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,            // # of BS antenna (# of cols of C matrix)
          uint16_t SYMBOL_BITMASK,
          bool enableDebugEqOutput>
__launch_bounds__(eqSdBlockTones(N_BS_ANTS) * eqSdSymRows(N_BS_ANTS), 3)
__global__ void
eqMmseSoftDemapKernel(puschRxChEqStatDescr_t *pStatDescr, const __grid_constant__ puschRxChEqSoftDemapDynDescr_t dynDescr)
{
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u\n",
                           __PRETTY_FUNCTION__,
                           gridDim.x, gridDim.y, gridDim.z,
                           blockDim.x, blockDim.y, blockDim.z,
                           N_BS_ANTS);
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];
    const cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];
    const bool enableTfPrcd = (0 != drvdUeGrpPrms.enableTfPrcd);

    // Single shared coefficient tile, sized for the active geometry and handed to the merged
    // soft-demap kernel. Declaring it in the entry (not in each if-constexpr branch of the device
    // function) lets ptxas reserve exactly the taken geometry's footprint -- at 16R the wide tile
    // is 48 KB, so reserving both would overflow.
    __shared__ bool smem_is_dmrs_symbol[OFDM_SYMBOLS_PER_SLOT];
    __shared__ int  smem_llr_addr_offset[OFDM_SYMBOLS_PER_SLOT];
    constexpr uint32_t EQ_SD_SC_ELEMS = N_MAX_DMRS_SYMS * N_BS_ANTS * eqSdBlockTones(N_BS_ANTS);
    __shared__ __align__(16) typename complex_from_scalar<TCompute>::type eqSdScRaw[EQ_SD_SC_ELEMS];

    #define CALL_SOFT_DEMAP_V4(ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION) \
        do { \
            eqMmseSoftDemapKernel_v4<TStorageIn, \
                TDataRx, \
                TStorageOut, \
                TCompute, \
                N_BS_ANTS, \
                SYMBOL_BITMASK, \
                enableDebugEqOutput, \
                ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION>(pStatDescr, drvdUeGrpPrms, smem_is_dmrs_symbol, smem_llr_addr_offset, eqSdScRaw); \
        } while (0);

    if constexpr ((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
    {
        constexpr bool ENABLE_TDI = false;
        constexpr bool ENABLE_CFO_CORRECTION = false;
        if (enableTfPrcd) {
            constexpr bool ENABLE_TF_PRCD = true;
            CALL_SOFT_DEMAP_V4(ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION);
        } else {
            constexpr bool ENABLE_TF_PRCD = false;
            CALL_SOFT_DEMAP_V4(ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION);
        }
    } else {
        const bool enableCfoCorrection = (0 != drvdUeGrpPrms.enableCfoCorrection);
        // drvdUeGrpPrms.dmrsMaxLen is 1 or 2, so the below is equivalent to:
        //   (drvdUeGrpPrms.nDmrsSyms / drvdUeGrpPrms.dmrsMaxLen) > 1
        // without the integer division.
        const bool nDmrsSymGt1 = drvdUeGrpPrms.nDmrsSyms >= 2 * drvdUeGrpPrms.dmrsMaxLen;
        const bool enableTdi = (0 != drvdUeGrpPrms.enablePuschTdi) && nDmrsSymGt1;
        if (enableTfPrcd) {
            constexpr bool ENABLE_TF_PRCD = true;
            if (enableTdi) {
                constexpr bool ENABLE_TDI = true;
                if (enableCfoCorrection) {
                    constexpr bool ENABLE_CFO_CORRECTION = true;
                    CALL_SOFT_DEMAP_V4(ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION);
                } else {
                    constexpr bool ENABLE_CFO_CORRECTION = false;
                    CALL_SOFT_DEMAP_V4(ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION);
                }
            } else {
                constexpr bool ENABLE_TDI = false;
                if (enableCfoCorrection) {
                    constexpr bool ENABLE_CFO_CORRECTION = true;
                    CALL_SOFT_DEMAP_V4(ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION);
                } else {
                    constexpr bool ENABLE_CFO_CORRECTION = false;
                    CALL_SOFT_DEMAP_V4(ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION);
                }
            }
        } else {
            constexpr bool ENABLE_TF_PRCD = false;
            if (enableTdi) {
                constexpr bool ENABLE_TDI = true;
                if (enableCfoCorrection) {
                    constexpr bool ENABLE_CFO_CORRECTION = true;
                    CALL_SOFT_DEMAP_V4(ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION);
                } else {
                    constexpr bool ENABLE_CFO_CORRECTION = false;
                    CALL_SOFT_DEMAP_V4(ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION);
                }
            } else {
                constexpr bool ENABLE_TDI = false;
                if (enableCfoCorrection) {
                    constexpr bool ENABLE_CFO_CORRECTION = true;
                    CALL_SOFT_DEMAP_V4(ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION);
                } else {
                    constexpr bool ENABLE_CFO_CORRECTION = false;
                    CALL_SOFT_DEMAP_V4(ENABLE_TF_PRCD, ENABLE_TDI, ENABLE_CFO_CORRECTION);
                }
            }
        }
    }
    #undef CALL_SOFT_DEMAP_V4
}

template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,            // # of BS antenna (# of cols of C matrix)
          uint16_t SYMBOL_BITMASK>
__launch_bounds__(CUPHY_N_TONES_PER_PRB * OFDM_SYMBOLS_PER_SLOT)
__global__ void
eqMmseEqualizationKernel(puschRxChEqStatDescr_t *pStatDescr, const __grid_constant__ puschRxChEqSoftDemapDynDescr_t dynDescr)
{
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u\n",
                           __PRETTY_FUNCTION__,
                           gridDim.x, gridDim.y, gridDim.z,
                           blockDim.x, blockDim.y, blockDim.z,
                           N_BS_ANTS);
    eqMmseEqualizationKernel_v4<TStorageIn,
                             TDataRx,
                             TStorageOut,
                             TCompute,
                             N_BS_ANTS,
                             SYMBOL_BITMASK>(pStatDescr, dynDescr);
}


template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS,            // # of BS antenna (# of cols of C matrix)
          uint16_t SYMBOL_BITMASK>
__launch_bounds__(DFT_SD_TONES_PER_BLK * EQ_SD_SYM_ROWS_LE8, 3)
__global__ void
eqMmseSoftDemapULPIAKernel(puschRxChEqStatDescr_t *pStatDescr, const __grid_constant__ puschRxChEqSoftDemapDynDescr_t dynDescr)
{
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u\n",
                           __PRETTY_FUNCTION__,
                           gridDim.x, gridDim.y, gridDim.z,
                           blockDim.x, blockDim.y, blockDim.z,
                           N_BS_ANTS);
    const uint32_t UE_GRP_IDX = dynDescr.hetCfgUeGrpMap[blockIdx.z];
    const cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[UE_GRP_IDX];
    const bool enableTfPrcd = (0 != drvdUeGrpPrms.enableTfPrcd);

    __shared__ bool smem_is_dmrs_symbol[OFDM_SYMBOLS_PER_SLOT];
    __shared__ int  smem_llr_addr_offset[OFDM_SYMBOLS_PER_SLOT];

    #define CALL_SOFT_DEMAP_ULPIA(ENABLE_TF_PRCD, ENABLE_TDI) \
        do { \
            eqMmseSoftDemapULPIAKernel<TStorageIn, \
                TDataRx, \
                TStorageOut, \
                TCompute, \
                N_BS_ANTS, \
                SYMBOL_BITMASK, \
                ENABLE_TF_PRCD, ENABLE_TDI>(pStatDescr, drvdUeGrpPrms, smem_is_dmrs_symbol, smem_llr_addr_offset); \
        } while (0);

    if constexpr ((SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK) || (SYMBOL_BITMASK==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
    {
        constexpr bool ENABLE_TDI = false;
        if (enableTfPrcd) {
            constexpr bool ENABLE_TF_PRCD = true;
            CALL_SOFT_DEMAP_ULPIA(ENABLE_TF_PRCD, ENABLE_TDI);
        } else {
            constexpr bool ENABLE_TF_PRCD = false;
            CALL_SOFT_DEMAP_ULPIA(ENABLE_TF_PRCD, ENABLE_TDI);
        }
    } else {
        const bool nDmrsSymGt1 = drvdUeGrpPrms.nDmrsSyms >= 2 * drvdUeGrpPrms.dmrsMaxLen;
        const bool enableTdi = (0 != drvdUeGrpPrms.enablePuschTdi) && nDmrsSymGt1;
        if (enableTfPrcd) {
            constexpr bool ENABLE_TF_PRCD = true;
            if (enableTdi) {
                constexpr bool ENABLE_TDI = true;
                CALL_SOFT_DEMAP_ULPIA(ENABLE_TF_PRCD, ENABLE_TDI);
            } else {
                constexpr bool ENABLE_TDI = false;
                CALL_SOFT_DEMAP_ULPIA(ENABLE_TF_PRCD, ENABLE_TDI);
            }
        } else {
            constexpr bool ENABLE_TF_PRCD = false;
            if (enableTdi) {
                constexpr bool ENABLE_TDI = true;
                CALL_SOFT_DEMAP_ULPIA(ENABLE_TF_PRCD, ENABLE_TDI);
            } else {
                constexpr bool ENABLE_TDI = false;
                CALL_SOFT_DEMAP_ULPIA(ENABLE_TF_PRCD, ENABLE_TDI);
            }
        }
    }
    #undef CALL_SOFT_DEMAP_ULPIA
}


template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS, // # of BS antenna (# of cols of C matrix)
          uint32_t N_SYMBS_PER_THRD_BLK, // # of data symbols processed by a thread block
          uint16_t SYMBOL_BITMASK>
__global__ void
eqMmseSoftDemapAfterDftKernel(puschRxChEqStatDescr_t* pStatDescr, puschRxChEqSoftDemapDynDescr_t* pDynDescr)
{
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u), N_BS_ANTS = %u, N_SYMBS_PER_THRD_BLK = %u\n",
                           __PRETTY_FUNCTION__,
                           gridDim.x, gridDim.y, gridDim.z,
                           blockDim.x, blockDim.y, blockDim.z,
                           N_BS_ANTS,
                           N_SYMBS_PER_THRD_BLK);

    eqMmseSoftDemapAfterDftKernel_v2<TStorageIn,
                                     TDataRx,
                                     TStorageOut,
                                     TCompute,
                                     N_BS_ANTS,
                                     N_SYMBS_PER_THRD_BLK,
                                     SYMBOL_BITMASK>(pStatDescr, pDynDescr);
} //eqMmseSoftDemapAfterDftKernel

template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_LAYERS,  // # of layers (# of rows of C matrix)
          uint32_t N_SYMBS_PER_THRD_BLK> // # of data symbols processed by a thread block
__global__ void
eqMmseSoftDemapKernel_64R(puschRxChEqStatDescr_t* pStatDescr, const __grid_constant__ puschRxChEqSoftDemapDynDescr_t dynDescr)
{
    eqMmseSoftDemapKernel_v3<TStorageIn,
                            TDataRx,
                            TStorageOut,
                            TCompute,
                            N_LAYERS,
                            N_SYMBS_PER_THRD_BLK>(pStatDescr, dynDescr);
}

template <uint32_t N_LAYERS,
          uint32_t N_THRD_BLK_TONES,
          uint32_t N_TONES_PER_ITER> // # of layers (# of cols in H matrix)
void
puschRxChEq::coefCompMassiveMimoKernelLaunchGeo(uint16_t nPrb,
                                                uint16_t nUeGrps,
                                                dim3&    gridDim,
                                                dim3&    blockDim)
{
    constexpr uint32_t N_THRD_BLK_PER_PRB = (CUPHY_N_TONES_PER_PRB / N_THRD_BLK_TONES);
    // (N_BS_ANTS+N_LAYERS) > (N_BS_ANTS*N_LAYERS) if N_LAYERS = 1
    // const uint32_t N_THRDS_PER_TONE = std::max(N_BS_ANTS * N_LAYERS, N_BS_ANTS + N_LAYERS);
    // const uint32_t N_THRDS_PER_TONE = round_up_to_next<uint32_t>(N_BS_ANTS + (2 * N_LAYERS), N_THREADS_PER_WARP);
    // const uint32_t     N_THRDS_PER_TONE   = N_BS_ANTS + (2 * N_LAYERS);

    const uint32_t N_THRDS_PER_TONE = N_LAYERS * N_LAYERS;

    static_assert(0 == (CUPHY_N_TONES_PER_PRB % N_THRD_BLK_TONES), "Number of tones processed per thread block must be a multiple of PRB size");
    static_assert(0 == (N_THRD_BLK_TONES % N_TONES_PER_ITER), "Number of tones processed per iteration must be a multiple of number of tones processed by the thread block");

    gridDim  = dim3(N_THRD_BLK_PER_PRB, nPrb, nUeGrps);
    blockDim = dim3(N_THRDS_PER_TONE, N_TONES_PER_ITER);

#ifdef ENABLE_DEBUG
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z);
#endif
}


#ifndef FAST_COMPILE
template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS, // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS>  // # of layers (# of cols in H matrix)
void
puschRxChEq::eqMmseCoefCompMassiveMimo(uint16_t                     nPrb,
                                       uint16_t                     nUeGrps,
                                       cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    constexpr uint32_t N_THRD_BLK_TONES = 1; // CUPHY_N_TONES_PER_PRB;
    constexpr uint32_t N_TONES_PER_ITER = 1; // 12;

    static_assert(0 == (CUPHY_N_TONES_PER_PRB % N_THRD_BLK_TONES), "Number of tones processed per thread block must be a multiple of PRB size");
    static_assert(0 == (N_THRD_BLK_TONES % N_TONES_PER_ITER), "Number of tones processed per iteration must be a multiple of number of tones processed by the thread block");

    void* kernelFunc = reinterpret_cast<void*>(eqMmseCoefCompMassiveMimoKernel_v1<TStorageIn,
                                                                                  TStorageOut,
                                                                                  TCompute,
                                                                                  N_BS_ANTS,
                                                                                  N_LAYERS,
                                                                                  N_THRD_BLK_TONES,
                                                                                  N_TONES_PER_ITER>);

    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver;
    {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}

    dim3 blockDim, gridDim;
    coefCompMassiveMimoKernelLaunchGeo<N_LAYERS,
                                       N_THRD_BLK_TONES,
                                       N_TONES_PER_ITER>(nPrb, nUeGrps, gridDim, blockDim);

    kernelNodeParamsDriver.blockDimX = blockDim.x;
    kernelNodeParamsDriver.blockDimY = blockDim.y;
    kernelNodeParamsDriver.blockDimZ = blockDim.z;

    kernelNodeParamsDriver.gridDimX = gridDim.x;
    kernelNodeParamsDriver.gridDimY = gridDim.y;
    kernelNodeParamsDriver.gridDimZ = gridDim.z;

    kernelNodeParamsDriver.extra          = nullptr;

    kernelNodeParamsDriver.sharedMemBytes = 0;
}

template <uint32_t N_THRD_BLK_PER_PRB, // # of thread blocks needed to process 1 PRB (12 subcarriers)
          uint32_t N_TONES_PER_ITER,   // # of frequency bins processed in 1 iteration by the thread block
          uint32_t N_THRDS_PER_TONE>   // # of threads needed to process 1 tone (1 subcarrier)
void
puschRxChEq::coefCompHighMimoKernelLaunchGeo(uint16_t nPrb,
                                             uint16_t nUeGrps,
                                             dim3&    gridDim,
                                             dim3&    blockDim)
{
    gridDim  = dim3(N_THRD_BLK_PER_PRB, nPrb, nUeGrps);
    blockDim = dim3(N_THRDS_PER_TONE, N_TONES_PER_ITER);

#ifdef ENABLE_DEBUG
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z);
#endif
}

template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS, // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS>  // # of layers (# of cols in H matrix)
void
puschRxChEq::eqMmseCoefCompHighMimo(uint16_t                     nPrb,
                                    uint16_t                     nUeGrps,
                                    cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
#if(EQ_COEF_COMP_H_MIMO_VER == 1)
    constexpr uint32_t N_THRD_BLK_TONES   = 6; // CUPHY_N_TONES_PER_PRB;
    constexpr uint32_t N_TONES_PER_ITER   = 2; // 12;
    constexpr uint32_t N_THRD_BLK_PER_PRB = (CUPHY_N_TONES_PER_PRB / N_THRD_BLK_TONES);
    // (N_BS_ANTS+N_LAYERS) > (N_BS_ANTS*N_LAYERS) if N_LAYERS = 1
    const uint32_t N_THRDS_PER_TONE = std::max(N_BS_ANTS * N_LAYERS, N_BS_ANTS + N_LAYERS);
#elif(EQ_COEF_COMP_H_MIMO_VER == 2)
    constexpr uint32_t N_THRD_BLK_TONES   = 6; // 3;// 6;
    constexpr uint32_t N_TONES_PER_ITER   = 2; // 1;// 2;
    constexpr uint32_t N_THRD_BLK_PER_PRB = (CUPHY_N_TONES_PER_PRB / N_THRD_BLK_TONES);
    // const uint32_t N_THRDS_PER_TONE = round_up_to_next<uint32_t>(N_BS_ANTS + (2 * N_LAYERS), N_THREADS_PER_WARP);
    const uint32_t N_THRDS_PER_TONE = N_BS_ANTS + (2 * N_LAYERS); // width of the augmented matrix to be factorized
#endif
    static_assert(0 == (CUPHY_N_TONES_PER_PRB % N_THRD_BLK_TONES), "Number of tones processed per thread block must be a multiple of PRB size");
    static_assert(0 == (N_THRD_BLK_TONES % N_TONES_PER_ITER), "Number of tones processed per iteration must be a multiple of number of tones processed by the thread block");

    void* kernelFunc = reinterpret_cast<void*>(eqMmseCoefCompHighMimoKernel<TStorageIn,
                                                                            TStorageOut,
                                                                            TCompute,
                                                                            N_BS_ANTS,
                                                                            N_LAYERS,
                                                                            N_THRD_BLK_TONES,
                                                                            N_TONES_PER_ITER>);

    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver;
    {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}

    dim3 blockDim, gridDim;
    coefCompHighMimoKernelLaunchGeo<N_THRD_BLK_PER_PRB,
                                    N_TONES_PER_ITER,
                                    N_THRDS_PER_TONE>(nPrb, nUeGrps, gridDim, blockDim);

    kernelNodeParamsDriver.blockDimX = blockDim.x;
    kernelNodeParamsDriver.blockDimY = blockDim.y;
    kernelNodeParamsDriver.blockDimZ = blockDim.z;

    kernelNodeParamsDriver.gridDimX = gridDim.x;
    kernelNodeParamsDriver.gridDimY = gridDim.y;
    kernelNodeParamsDriver.gridDimZ = gridDim.z;

    kernelNodeParamsDriver.extra          = nullptr;
    kernelNodeParamsDriver.sharedMemBytes = 0;
}
#endif

template <uint32_t N_BS_ANTS, // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS,  // # of layers (# of cols in H matrix)
          uint32_t N_FREQ_BINS_PER_ITER>
void puschRxChEq::coefCompLowMimoKernelLaunchGeo(uint16_t nPrb,
                                                 uint16_t nUeGrps,
                                                 dim3&    gridDim,
                                                 dim3&    blockDim)
{
    constexpr uint32_t N_THREADS_PER_FREQ_BIN = getThreadsPerFreqBin<N_BS_ANTS, N_LAYERS>();

    gridDim  = dim3(nPrb, nUeGrps);
    blockDim = dim3(N_THREADS_PER_FREQ_BIN, N_FREQ_BINS_PER_ITER);

#ifdef ENABLE_DEBUG
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z);
#endif
}

template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS, // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS>  // # of layers (# of cols in H matrix)
void
puschRxChEq::eqMmseCoefCompLowMimo(uint16_t                     nPrb,
                                   uint16_t                     nUeGrps,
                                   cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    constexpr uint32_t N_FREQ_BINS_PER_ITER = (N_BS_ANTS <= 4) ? 12 : 4;

    void* kernelFunc = reinterpret_cast<void*>(eqMmseCoefCompLowMimoKernel<TStorageIn,
                                                                           TStorageOut,
                                                                           TCompute,
                                                                           N_BS_ANTS,
                                                                           N_LAYERS,
                                                                           N_FREQ_BINS_PER_ITER>);

    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver;
    {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}

    dim3 blockDim, gridDim;
    coefCompLowMimoKernelLaunchGeo<N_BS_ANTS,
                                   N_LAYERS,
                                   N_FREQ_BINS_PER_ITER>(nPrb, nUeGrps, gridDim, blockDim);

    kernelNodeParamsDriver.blockDimX = blockDim.x;
    kernelNodeParamsDriver.blockDimY = blockDim.y;
    kernelNodeParamsDriver.blockDimZ = blockDim.z;

    kernelNodeParamsDriver.gridDimX = gridDim.x;
    kernelNodeParamsDriver.gridDimY = gridDim.y;
    kernelNodeParamsDriver.gridDimZ = gridDim.z;

    kernelNodeParamsDriver.extra          = nullptr;
    kernelNodeParamsDriver.sharedMemBytes = 0;
}

void puschRxChEq::softDemapKernelLaunchGeo(uint8_t  Nd,
                                           uint16_t nPrb,
                                           uint16_t nLayers,
                                           uint16_t nUeGrps,
                                           uint8_t  openRanFunctionalSplitOption,
                                           uint16_t nBSAnts,
                                           uint8_t  kernelSelOption,
                                           dim3&    gridDim,
                                           dim3&    blockDim)
{
    if(openRanFunctionalSplitOption!=PUSCH_ULPIA)
    {
        if(kernelSelOption != PUSCH_NO_SD_DERATE_MATCHING_FEC)
        {
            // Wide-block geometry (see eqMmseSoftDemapKernel_v4): each block spans
            // eqSdPrbGroupSize(nBSAnts) PRBs so warps issue coalesced frequency-contiguous
            // accesses; symbol rows iterate over the data symbols with stride eqSdSymRows(nBSAnts).
            const uint32_t groupTones = eqSdBlockTones(nBSAnts);
            const uint32_t nTones     = static_cast<uint32_t>(nPrb) * CUPHY_N_TONES_PER_PRB;
            gridDim  = dim3((nTones + groupTones - 1) / groupTones, nLayers, nUeGrps);
            blockDim = dim3(groupTones, eqSdSymRows(nBSAnts));
        }
        else
        {
            // eqMmseEqualizationKernel maps threads to (tone, symbol) and iterates antennas in
            // registers, so this geometry intentionally ignores nBSAnts.
            gridDim = dim3(nPrb, nLayers, nUeGrps);
            blockDim = dim3(CUPHY_N_TONES_PER_PRB, Nd);
        }
    }
    else
    {
        (void)Nd;
        (void)kernelSelOption;
        // Match eqMmseSoftDemapKernel_v4 / after-DFT 96-tone tiles. ULPIA has no
        // coefficient shared tile, so the group is independent of nBSAnts.
        const uint32_t groupTones = DFT_SD_TONES_PER_BLK;
        const uint32_t nTones     = static_cast<uint32_t>(nPrb) * CUPHY_N_TONES_PER_PRB;
        gridDim  = dim3((nTones + groupTones - 1) / groupTones, nLayers, nUeGrps);
        blockDim = dim3(groupTones, EQ_SD_SYM_ROWS_LE8);
    }

#ifdef ENABLE_DEBUG
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z);
#endif
}


template <uint32_t N_SYMBS_PER_THRD_BLK>
void puschRxChEq::softDemapAfterDftKernelLaunchGeo(uint8_t  Nd,
                                           uint16_t nPrb,
                                           uint16_t nUeGrps,
                                           dim3&    gridDim,
                                           dim3&    blockDim)
{
    // Number of frequency bins processed by a thread block (8 PRBs → 96 tones, warp-aligned)
    constexpr uint32_t N_FREQ_BINS_PER_THRD_BLK = DFT_SD_TONES_PER_BLK;
    // Ensure max(N_BS_ANTS, N_LAYERS) threads exist per PRB tone
    constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_FREQ_BINS_PER_THRD_BLK;
    // Ensure total number of threads remains less than/equal to 1024
    static_assert((N_SYMBS_PER_THRD_BLK * N_XTHRDS_PER_THRD_BLK) <= 1024,"invalid launch configuration for soft demapper kernel");

    gridDim  = dim3((nPrb + DFT_SD_PRBS_PER_BLK - 1) / DFT_SD_PRBS_PER_BLK,
                    (Nd + N_SYMBS_PER_THRD_BLK - 1) / N_SYMBS_PER_THRD_BLK,
                    nUeGrps);
    blockDim = dim3(N_XTHRDS_PER_THRD_BLK, N_SYMBS_PER_THRD_BLK);

#ifdef ENABLE_DEBUG
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z);
#endif
} // puschRxChEq::softDemapAfterDftKernelLaunchGeo

template <uint32_t N_SYMBS_PER_THRD_BLK>
void puschRxChEq::softDemapKernelLaunchGeo_64R(uint8_t  Nd,
                                           uint16_t nPrb,
                                           uint16_t nUeGrps,
                                           dim3&    gridDim,
                                           dim3&    blockDim)
{
    constexpr uint32_t N_BS_ANTS = 64;
    // Number of frequency bins processed by a thread block
    constexpr uint32_t N_FREQ_BINS_PER_THRD_BLK = CUPHY_N_TONES_PER_PRB;
    // Ensure max(N_BS_ANTS, N_LAYERS) threads exist per PRB tone
    constexpr uint32_t N_XTHRDS_PER_THRD_BLK = (N_BS_ANTS / 2) * N_FREQ_BINS_PER_THRD_BLK;
    // Ensure total number of threads remains less than/equal to 1024
    static_assert((N_SYMBS_PER_THRD_BLK * N_XTHRDS_PER_THRD_BLK) <= 1024,"invalid launch configuration for soft demapper kernel");

    gridDim  = dim3(nPrb, (Nd + N_SYMBS_PER_THRD_BLK - 1) / N_SYMBS_PER_THRD_BLK, nUeGrps);
    blockDim = dim3(N_XTHRDS_PER_THRD_BLK, N_SYMBS_PER_THRD_BLK);

#ifdef ENABLE_DEBUG
    NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{})", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z);
#endif
}

template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS>
void
puschRxChEq::eqMmseSoftDemap(uint8_t                      Nd,
                             uint16_t                     nPrb,
                             uint16_t                     nLayers,
                             uint16_t                     nUeGrps,
                             uint8_t                      openRanFunctionalSplitOption,
                             uint8_t                      kernelSelOption,
                             uint16_t                     symbolBitmask,
                             cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver;

    #define SOFT_DEMAP_KERNEL_SELECTION_INNER(SYMBOL_BITMASK, ENABLE_DEBUG_EQ_OUTPUT) \
        do { \
            void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapKernel<TStorageIn, \
                                                                         TDataRx, \
                                                                         TStorageOut, \
                                                                         TCompute, \
                                                                         N_BS_ANTS, \
                                                                         SYMBOL_BITMASK, \
                                                                         ENABLE_DEBUG_EQ_OUTPUT>); \
            {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} \
        } while (0);

    #define SOFT_DEMAP_KERNEL_SELECTION(SYMBOL_BITMASK) \
        do { \
            if (this->m_enableDebugEqOutput) { \
                constexpr bool ENABLE_DEBUG_EQ_OUTPUT = true; \
                SOFT_DEMAP_KERNEL_SELECTION_INNER(SYMBOL_BITMASK, ENABLE_DEBUG_EQ_OUTPUT); \
            } else { \
                constexpr bool ENABLE_DEBUG_EQ_OUTPUT = false; \
                SOFT_DEMAP_KERNEL_SELECTION_INNER(SYMBOL_BITMASK, ENABLE_DEBUG_EQ_OUTPUT); \
            } \
        } while (0);

    if(openRanFunctionalSplitOption!=PUSCH_ULPIA)
    {
        if(kernelSelOption!=PUSCH_NO_SD_DERATE_MATCHING_FEC)
        {
            if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)
            {
                static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK;
                SOFT_DEMAP_KERNEL_SELECTION(SYMBOL_BITMASK); //full-slot processing
            }
            else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK)
            {
                static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK;
                SOFT_DEMAP_KERNEL_SELECTION(SYMBOL_BITMASK); //early-HARQ processing
            }
            else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)
            {
                static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS;
                SOFT_DEMAP_KERNEL_SELECTION(SYMBOL_BITMASK); //early-HARQ processing
            }
        }
        else
        {
            if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)
            {
                static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK;
                void* kernelFunc = reinterpret_cast<void*>(eqMmseEqualizationKernel<TStorageIn,
                                                                                    TDataRx,
                                                                                    TStorageOut,
                                                                                    TCompute,
                                                                                    N_BS_ANTS,
                                                                                    SYMBOL_BITMASK>); //full-slot processing

                {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
            }
            else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK)
            {
                static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK;
                void* kernelFunc = reinterpret_cast<void*>(eqMmseEqualizationKernel<TStorageIn,
                                                                                    TDataRx,
                                                                                    TStorageOut,
                                                                                    TCompute,
                                                                                    N_BS_ANTS,
                                                                                    SYMBOL_BITMASK>); //early-HARQ processing

                {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
            }
            else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)
            {
                static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS;
                void* kernelFunc = reinterpret_cast<void*>(eqMmseEqualizationKernel<TStorageIn,
                                                                                    TDataRx,
                                                                                    TStorageOut,
                                                                                    TCompute,
                                                                                    N_BS_ANTS,
                                                                                    SYMBOL_BITMASK>); //early-HARQ processing

                {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
            }
        }
    }
    else
    {
        if(this->m_enableDebugEqOutput)
        {
            NVLOGW_FMT(NVLOG_PUSCH, "WARNING: enableDebugEqOutput is set but ULPIA soft-demap kernel does not support debug EQ output; debug output will be skipped.");
        }

        if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)
        {
            static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK;
            void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapULPIAKernel<TStorageIn,
                                                                             TDataRx,
                                                                             TStorageOut,
                                                                             TCompute,
                                                                             N_BS_ANTS,
                                                                             SYMBOL_BITMASK>); //full-slot processing

            {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
        }
        else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK)
        {
            static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK;
            void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapULPIAKernel<TStorageIn,
                                                                             TDataRx,
                                                                             TStorageOut,
                                                                             TCompute,
                                                                             N_BS_ANTS,
                                                                             SYMBOL_BITMASK>); //early-HARQ processing

            {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
        }
        else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)
        {
            static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS;
            void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapULPIAKernel<TStorageIn,
                                                                             TDataRx,
                                                                             TStorageOut,
                                                                             TCompute,
                                                                             N_BS_ANTS,
                                                                             SYMBOL_BITMASK>); //early-HARQ processing

            {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
        }
    }

    #undef SOFT_DEMAP_KERNEL_SELECTION
    #undef SOFT_DEMAP_KERNEL_SELECTION_INNER

    dim3 blockDim, gridDim;
    softDemapKernelLaunchGeo(Nd, nPrb, nLayers, nUeGrps, openRanFunctionalSplitOption, static_cast<uint16_t>(N_BS_ANTS), kernelSelOption, gridDim, blockDim);

    kernelNodeParamsDriver.blockDimX = blockDim.x;
    kernelNodeParamsDriver.blockDimY = blockDim.y;
    kernelNodeParamsDriver.blockDimZ = blockDim.z;

    kernelNodeParamsDriver.gridDimX = gridDim.x;
    kernelNodeParamsDriver.gridDimY = gridDim.y;
    kernelNodeParamsDriver.gridDimZ = gridDim.z;

    kernelNodeParamsDriver.extra          = nullptr;
    kernelNodeParamsDriver.sharedMemBytes = 0;
} //eqMmseSoftDemap

template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          unsigned int FftSize,
          uint Arch>
void* getIdftFFT(uint16_t symbolBitmask, dim3& block_dim, uint& shared_memory_size)
{
    using namespace cufftdx;

    using FFT = decltype(Size<FftSize>() + Precision<float>() + Type<fft_type::c2c>()
                        + Direction<fft_direction::inverse>() + FFTsPerBlock<1>()
                        + ElementsPerThread<16>() + SM<Arch>() + Block());

    block_dim = FFT::block_dim;

    shared_memory_size = FFT::shared_memory_size;

#ifdef ENABLE_DEBUG
    NVLOGI_FMT(NVLOG_PUSCH, "{}: workspace[{}]FFT::max_threads_per_block[{}][{} {} {}]FFT::storage_size[{}]FFT::elements_per_thread[{}]grid_dim[{} {} {}]", __FUNCTION__, (int)FFT::requires_workspace, FFT::max_threads_per_block, block_dim.x, block_dim.y, block_dim.z, FFT::storage_size, FFT::elements_per_thread, grid_dim.x, grid_dim.y, grid_dim.z);
#endif
    if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK)
    {
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK;
        return reinterpret_cast<void*>(bluestein_Idft_kernel<FFT, TStorageIn, TDataRx, TStorageOut, TCompute, SYMBOL_BITMASK>);
    }
    else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)
    {
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS;
        return reinterpret_cast<void*>(bluestein_Idft_kernel<FFT, TStorageIn, TDataRx, TStorageOut, TCompute, SYMBOL_BITMASK>);
    }
    else //if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)
    {
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK;
        return reinterpret_cast<void*>(bluestein_Idft_kernel<FFT, TStorageIn, TDataRx, TStorageOut, TCompute, SYMBOL_BITMASK>);
    }

}

template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute>
void puschRxChEq::eqMmseSoftDemapIdft(uint8_t                      Nd,
                                      uint16_t                     nPrb,
                                      uint16_t                     nUeGrps,
                                      uint16_t                     symbolBitmask,
                                      uint                         cudaDeviceArch,
                                      cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    dim3  grid_dim = dim3(Nd, 1, nUeGrps); //Idft
    dim3  block_dim;
    uint  shared_memory_size;
    void* kernelPtr = nullptr;

    // Lambda to select FFT size and assign kernelPtr
    auto selectFftAndKernel = [&](auto archConst) {
        using ArchT = decltype(archConst);
        constexpr uint arch = ArchT::value;
        if(nPrb <= 5) {
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT128, arch>(symbolBitmask, block_dim, shared_memory_size);
        } else if(nPrb <= 10) {
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT256, arch>(symbolBitmask, block_dim, shared_memory_size);
        } else if(nPrb <= 21) {
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT512, arch>(symbolBitmask, block_dim, shared_memory_size);
        } else if(nPrb <= 42) {
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT1024, arch>(symbolBitmask, block_dim, shared_memory_size);
        } else if(nPrb <= 85) {
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT2048, arch>(symbolBitmask, block_dim, shared_memory_size);
        } else if(nPrb <= 170) {
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT4096, arch>(symbolBitmask, block_dim, shared_memory_size);
        } else {
            kernelPtr = getIdftFFT<TStorageIn, TDataRx, TStorageOut, TCompute, FFT8192, arch>(symbolBitmask, block_dim, shared_memory_size);
        }
    };

    switch(cudaDeviceArch)
    {
        case 800:
            selectFftAndKernel(std::integral_constant<uint, 800>{});
            break;
        case 890:
            selectFftAndKernel(std::integral_constant<uint, 890>{});
            break;
        case 900:
            selectFftAndKernel(std::integral_constant<uint, 900>{});
            break;
        case 1000:
            selectFftAndKernel(std::integral_constant<uint, 1000>{});
            break;
        case 1200:
            selectFftAndKernel(std::integral_constant<uint, 1200>{});
            break;
        case 1210:
            selectFftAndKernel(std::integral_constant<uint, 1210>{});
            break;
        default:
        {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: cudaDeviceArch {} is not supported", __FUNCTION__, cudaDeviceArch);
        }
    }
    if(kernelPtr)
    {
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&launchCfg.kernelNodeParamsDriver.func, kernelPtr));}
        
        if(shared_memory_size > SHARED_MEMORY_SIZE_LIMIT)
        {
            CU_CHECK(cuFuncSetAttribute(launchCfg.kernelNodeParamsDriver.func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_memory_size));
        }
        
        launchCfg.kernelNodeParamsDriver.blockDimX = block_dim.x;
        launchCfg.kernelNodeParamsDriver.blockDimY = block_dim.y;
        launchCfg.kernelNodeParamsDriver.blockDimZ = block_dim.z;
        launchCfg.kernelNodeParamsDriver.gridDimX  = grid_dim.x;
        launchCfg.kernelNodeParamsDriver.gridDimY  = grid_dim.y;
        launchCfg.kernelNodeParamsDriver.gridDimZ  = grid_dim.z;
        launchCfg.kernelNodeParamsDriver.sharedMemBytes = shared_memory_size;
        launchCfg.kernelNodeParamsDriver.extra     = NULL;
    }
} //puschRxChEq::eqMmseSoftDemapIdft

template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS, // # of BS antenna (# of cols of C matrix)
          uint32_t N_SYMBS_PER_THRD_BLK> // # of data symbols processed by a thread block
void puschRxChEq::eqMmseSoftDemapAfterDft(uint8_t                      Nd,
                                          uint16_t                     nPrb,
                                          uint16_t                     nUeGrps,
                                          uint16_t                     symbolBitmask,
                                          cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver;
    if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)
    {
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK;
        void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapAfterDftKernel<TStorageIn,
                                                                                 TDataRx,
                                                                                 TStorageOut,
                                                                                 TCompute,
                                                                                 N_BS_ANTS,
                                                                                 N_SYMBS_PER_THRD_BLK,
                                                                                 SYMBOL_BITMASK>);
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
    }
    else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK)
    {
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK;
        void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapAfterDftKernel<TStorageIn,
                                                                                 TDataRx,
                                                                                 TStorageOut,
                                                                                 TCompute,
                                                                                 N_BS_ANTS,
                                                                                 N_SYMBS_PER_THRD_BLK,
                                                                                 SYMBOL_BITMASK>);
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
    }
    else if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS)
    {
        static constexpr uint16_t SYMBOL_BITMASK    = CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS;
        void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapAfterDftKernel<TStorageIn,
                                                                                 TDataRx,
                                                                                 TStorageOut,
                                                                                 TCompute,
                                                                                 N_BS_ANTS,
                                                                                 N_SYMBS_PER_THRD_BLK,
                                                                                 SYMBOL_BITMASK>);
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
    }

    dim3 blockDim, gridDim;
    softDemapAfterDftKernelLaunchGeo<N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, gridDim, blockDim);

    kernelNodeParamsDriver.blockDimX = blockDim.x;
    kernelNodeParamsDriver.blockDimY = blockDim.y;
    kernelNodeParamsDriver.blockDimZ = blockDim.z;

    kernelNodeParamsDriver.gridDimX = gridDim.x;
    kernelNodeParamsDriver.gridDimY = gridDim.y;
    kernelNodeParamsDriver.gridDimZ = gridDim.z;

    kernelNodeParamsDriver.extra          = nullptr;
    kernelNodeParamsDriver.sharedMemBytes = 0;
} //puschRxChEq::eqMmseSoftDemapAfterDft

template <typename TStorageIn,
          typename TDataRx,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_LAYERS,  // # of layers (# of rows of C matrix)
          uint32_t N_SYMBS_PER_THRD_BLK> // # of data symbols processed by a thread block
void
puschRxChEq::eqMmseSoftDemap_64R(uint8_t                      Nd,
                                uint16_t                     nPrb,
                                uint16_t                     nUeGrps,
                                cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    // constexpr N_BS_ANTS = 64;
    void* kernelFunc = reinterpret_cast<void*>(eqMmseSoftDemapKernel_64R<TStorageIn,
                                                                        TDataRx,
                                                                        TStorageOut,
                                                                        TCompute,
                                                                        N_LAYERS,
                                                                        N_SYMBS_PER_THRD_BLK>);

    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver;
    {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}

    dim3 blockDim, gridDim;
    softDemapKernelLaunchGeo_64R<N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, gridDim, blockDim);

    kernelNodeParamsDriver.blockDimX = blockDim.x;
    kernelNodeParamsDriver.blockDimY = blockDim.y;
    kernelNodeParamsDriver.blockDimZ = blockDim.z;

    kernelNodeParamsDriver.gridDimX = gridDim.x;
    kernelNodeParamsDriver.gridDimY = gridDim.y;
    kernelNodeParamsDriver.gridDimZ = gridDim.z;

    kernelNodeParamsDriver.extra          = nullptr;
    kernelNodeParamsDriver.sharedMemBytes = 0;
}

template <typename TStorageIn, typename TStorageOut, typename TCompute>
void puschRxChEq::coefCompKernelSelectL0(uint16_t                     nBSAnts,
                                         uint8_t                      nLayers,
                                         uint16_t                     nPrb,
                                         uint16_t                     nUeGrps,
                                         cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    // Low MIMO regime
  if(((8 == nBSAnts) || (7 == nBSAnts) || (6 == nBSAnts) || (5 == nBSAnts) || (4 == nBSAnts) || (3 == nBSAnts) || (2 == nBSAnts) || (1 == nBSAnts) ))
    {
        switch(nBSAnts)
        {
        // nBSAnts == 8
        case 8: {
            constexpr uint32_t N_BS_ANTS = 8; // # of BS antenna (# of rows in H matrix)

            switch(nLayers)
            {
            // nLayers == 8
            case 8: {
                constexpr uint32_t N_LAYERS = 8; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 7
            case 7: {
                constexpr uint32_t N_LAYERS = 7; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 6
            case 6: {
                constexpr uint32_t N_LAYERS = 6; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 5
            case 5: {
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 4
            case 4: {
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 3
            case 3: {
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 2
            case 2: {
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
	   // nLayers == 1
            case 1: {
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            default: {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
                break;
            }
            }

            break;
        }
        // nBSAnts == 7
        case 7: {
            constexpr uint32_t N_BS_ANTS = 7; // # of BS antenna (# of rows in H matrix)

            switch(nLayers)
            {
            // nLayers == 7
            case 7: {
                constexpr uint32_t N_LAYERS = 7; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 6
            case 6: {
                constexpr uint32_t N_LAYERS = 6; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 5
            case 5: {
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 4
            case 4: {
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 3
            case 3: {
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 2
            case 2: {
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
	   // nLayers == 1
            case 1: {
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            default: {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
                break;
            }
            }

            break;
        }

        // nBSAnts == 6
        case 6: {
            constexpr uint32_t N_BS_ANTS = 6; // # of BS antenna (# of rows in H matrix)

            switch(nLayers)
            {
            // nLayers == 6
            case 6: {
                constexpr uint32_t N_LAYERS = 6; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 5
            case 5: {
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 4
            case 4: {
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 3
            case 3: {
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 2
            case 2: {
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
	   // nLayers == 1
            case 1: {
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            default: {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
                break;
            }
            }

            break;
        }

        // nBSAnts == 5
        case 5: {
            constexpr uint32_t N_BS_ANTS = 5; // # of BS antenna (# of rows in H matrix)

            switch(nLayers)
            {
            // nLayers == 5
            case 5: {
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 4
            case 4: {
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 3
            case 3: {
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 2
            case 2: {
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
	   // nLayers == 1
            case 1: {
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            default: {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
                break;
            }
            }

            break;
        }


        // nBSAnts == 4
        case 4: {
            constexpr uint32_t N_BS_ANTS = 4; // # of BS antenna (# of rows in H matrix)

            switch(nLayers)
            {
            // nLayers == 4
            case 4: {
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }

            // nLayers == 3
            case 3: {
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }

            // nLayers == 2
            case 2: {
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }

            // nLayers == 1
            case 1: {
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            default: {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
                break;
            }
            }

            break;
        }

        // nBSAnts == 3
        case 3: {
            constexpr uint32_t N_BS_ANTS = 3; // # of BS antenna (# of rows in H matrix)

            switch(nLayers)
            {
            // nLayers == 3
            case 3: {
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }

            // nLayers == 2
            case 2: {
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }

            // nLayers == 1
            case 1: {
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            default: {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
                break;
            }
            }

            break;
        }

        // nBSAnts == 2
        case 2: {
            constexpr uint32_t N_BS_ANTS = 2; // # of BS antenna (# of rows in H matrix)
            switch(nLayers)
            {
            // nLayers == 2
            case 2: {
	      constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix)
	      eqMmseCoefCompLowMimo<TStorageIn,
				    TStorageOut,
				    TCompute,
				    N_BS_ANTS,
				    N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }

            // nLayers == 1
            case 1: {
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }

            default: {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
                break;
            }
            }
            break;
        }

	// nBSAnts == 1
	case 1: {
	  constexpr uint32_t N_BS_ANTS = 1; // # of BS antenna (# of rows in H matrix)
	  switch(nLayers)
            {

	      // nLayers == 1
              case 1: {
		constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix)
		eqMmseCoefCompLowMimo<TStorageIn,
				      TStorageOut,
				      TCompute,
				      N_BS_ANTS,
				      N_LAYERS>(nPrb, nUeGrps, launchCfg);
		break;
	      }

              default: {
		NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
		break;
	      }
            }
	  break;
	}

        default: {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
            break;
        }
        }
    }
#ifndef FAST_COMPILE
    // High MIMO regime
    else if((16 == nBSAnts))
    {
        switch(nBSAnts)
        {
        // nBSAnts == 16
        case 16: {
            constexpr uint32_t N_BS_ANTS = 16; // # of BS antenna (# of rows in H matrix)
            switch(nLayers)
            {
            // nLayers == 1
            case 1: {
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix)
		eqMmseCoefCompHighMimo<TStorageIn,
				       TStorageOut,
				       TCompute,
				       N_BS_ANTS,
				       N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 2
            case 2: {
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix)
		eqMmseCoefCompHighMimo<TStorageIn,
				       TStorageOut,
				       TCompute,
				       N_BS_ANTS,
				       N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 3
            case 3: {
	      constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix)
	      eqMmseCoefCompHighMimo<TStorageIn,
				     TStorageOut,
				     TCompute,
				     N_BS_ANTS,
				     N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 4
            case 4: {
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix)
		eqMmseCoefCompHighMimo<TStorageIn,
				       TStorageOut,
				       TCompute,
				       N_BS_ANTS,
				       N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 5
            case 5: {
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix)
		eqMmseCoefCompHighMimo<TStorageIn,
				       TStorageOut,
				       TCompute,
				       N_BS_ANTS,
				       N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 6
            case 6: {
                constexpr uint32_t N_LAYERS = 6; // # of layers (# of cols in H matrix)
		eqMmseCoefCompHighMimo<TStorageIn,
				       TStorageOut,
				       TCompute,
				       N_BS_ANTS,
				       N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 7
            case 7: {
                constexpr uint32_t N_LAYERS = 7; // # of layers (# of cols in H matrix)
		eqMmseCoefCompHighMimo<TStorageIn,
				       TStorageOut,
				       TCompute,
				       N_BS_ANTS,
				       N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 8
            case 8: {
                constexpr uint32_t N_LAYERS = 8; // # of layers (# of cols in H matrix)
		eqMmseCoefCompHighMimo<TStorageIn,
				       TStorageOut,
				       TCompute,
				       N_BS_ANTS,
				       N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 16
            case 16: {
                constexpr uint32_t N_LAYERS = 16; // # of layers (# of cols in H matrix)
		eqMmseCoefCompHighMimo<TStorageIn,
				       TStorageOut,
				       TCompute,
				       N_BS_ANTS,
				       N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            default: {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
                break;
            }
            }

            break;
        }

        default: {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
            break;
        }
        }
    }
    // Massive MIMO regime
    else if((64 == nBSAnts))
    {
        switch(nBSAnts)
        {
        // nBSAnts == 64
        case 64: {
            constexpr uint32_t N_BS_ANTS = 64; // # of BS antenna (# of rows in H matrix)
            switch(nLayers)
            {
            // nLayers == 16
            case 16: {
                constexpr uint32_t N_LAYERS = 16; // # of layers (# of cols in H matrix)
		eqMmseCoefCompMassiveMimo<TStorageIn,
					  TStorageOut,
					  TCompute,
					  N_BS_ANTS,
					  N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            // 64R: add nLayers==8 and use highmimo, which out-performs massive mimo
            case 8: {
                using TComputeHalf          = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
                constexpr uint32_t N_LAYERS = 8; // # of layers (# of cols in H matrix)
		eqMmseCoefCompMassiveMimo<TStorageIn,
					  TStorageOut,
					  TComputeHalf,
					  N_BS_ANTS,
					  N_LAYERS>(nPrb, nUeGrps, launchCfg);
                break;
            }
            default: {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
                break;
            }
            }

            break;
        }
        default: {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
            break;
        }
        }
    }
#endif
    else
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ", __FUNCTION__, nBSAnts, nLayers);
    }
}

template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute>
void puschRxChEq::softDemapKernelSelectL0(uint16_t                     nBSAnts,
                                          uint8_t                      nLayers,
                                          uint8_t                      Nd,
                                          uint16_t                     nPrb,
                                          uint16_t                     nUeGrps,
                                          uint8_t                      openRanFunctionalSplitOption,
                                          uint8_t                      kernelSelOption,
                                          uint16_t                     symbolBitmask,
                                          cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    switch(nBSAnts)
    {
    case 64: {
        constexpr uint32_t N_LAYERS             = 8; // # of layers (# of cols in H matrix)
#ifndef ENABLE_MULTI_SYMBS_PER_THRD_BLK
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1; // # of data symbols processed by a thread block
#else
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (32 * CUPHY_N_TONES_PER_PRB);
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y;
#endif
        eqMmseSoftDemap_64R<TStorageIn,
                            TDataRx,
                            TStorageOut,
                            TCompute,
                            N_LAYERS,
                            N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, launchCfg);
        break;
    }

    // nBSAnts == 16
    case 16: {
        constexpr uint32_t N_BS_ANTS = 16; // # of BS antenna (# of rows in H matrix)

        eqMmseSoftDemap<TStorageIn,
                        TDataRx,
                        TStorageOut,
                        TCompute,
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, openRanFunctionalSplitOption, kernelSelOption, symbolBitmask, launchCfg);
        break;
    }

    // nBSAnts == 8
    case 8: {
        constexpr uint32_t N_BS_ANTS = 8;           // # of BS antenna (# of rows in H matrix)

        eqMmseSoftDemap<TStorageIn,
                        TDataRx,
                        TStorageOut,
                        TCompute,
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, openRanFunctionalSplitOption, kernelSelOption, symbolBitmask, launchCfg);
        break;
    }

    // nBsAnts == 7
    case 7: {
        constexpr uint32_t N_BS_ANTS = 7; // # of BS antenna (# of rows in H matrix)

        eqMmseSoftDemap<TStorageIn,
                        TDataRx,
                        TStorageOut,
                        TCompute,
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, openRanFunctionalSplitOption, kernelSelOption, symbolBitmask, launchCfg);
        break;
    }

    // nBsAnts == 6
    case 6: {
        constexpr uint32_t N_BS_ANTS = 6; // # of BS antenna (# of rows in H matrix)

        eqMmseSoftDemap<TStorageIn,
                        TDataRx,
                        TStorageOut,
                        TCompute,
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, openRanFunctionalSplitOption, kernelSelOption, symbolBitmask, launchCfg);
        break;
    }

    // nBsAnts == 5
    case 5: {
        constexpr uint32_t N_BS_ANTS = 5; // # of BS antenna (# of rows in H matrix)

        eqMmseSoftDemap<TStorageIn,
                        TDataRx,
                        TStorageOut,
                        TCompute,
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, openRanFunctionalSplitOption, kernelSelOption, symbolBitmask, launchCfg);
        break;
    }

    // nBsAnts == 4
    case 4: {
        constexpr uint32_t N_BS_ANTS = 4; // # of BS antenna (# of rows in H matrix)

        eqMmseSoftDemap<TStorageIn,
                        TDataRx,
                        TStorageOut,
                        TCompute,
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, openRanFunctionalSplitOption, kernelSelOption, symbolBitmask, launchCfg);
        break;
    }

    // nBsAnts == 3
    case 3: {
        constexpr uint32_t N_BS_ANTS = 3; // # of BS antenna (# of rows in H matrix)

        eqMmseSoftDemap<TStorageIn,
                        TDataRx,
                        TStorageOut,
                        TCompute,
                        N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, openRanFunctionalSplitOption, kernelSelOption, symbolBitmask, launchCfg);
        break;
    }

    // nBsAnts == 2
    case 2: {
        constexpr uint32_t N_BS_ANTS = 2; // # of BS antenna (# of rows in H matrix)

        eqMmseSoftDemap<TStorageIn,
                    TDataRx,
                    TStorageOut,
                    TCompute,
                    N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, openRanFunctionalSplitOption, kernelSelOption, symbolBitmask, launchCfg);
        break;
    }

    // nBsAnts == 1
    case 1: {
      constexpr uint32_t N_BS_ANTS = 1; // # of BS antenna (# of rows in H matrix)

      eqMmseSoftDemap<TStorageIn,
		      TDataRx,
		      TStorageOut,
		      TCompute,
		      N_BS_ANTS>(Nd, nPrb, nLayers, nUeGrps, openRanFunctionalSplitOption, kernelSelOption, symbolBitmask, launchCfg);
      break;
    }

    default: {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ND {}", __FUNCTION__, nBSAnts, nLayers, Nd);
        break;
    }
    }

}  //puschRxChEq::softDemapKernelSelectL0

//#ifndef FAST_COMPILE
template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute>
void puschRxChEq::softDemapIdftKernelSelectL0( uint8_t                      Nd,
                                               uint16_t                     nPrb,
                                               uint16_t                     nUeGrps,
                                               uint16_t                     symbolBitmask,
                                               uint                         cudaDeviceArch,
                                               cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    eqMmseSoftDemapIdft<TStorageIn,
			 TDataRx,
			 TStorageOut,
			 TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg);
} //puschRxChEq::softDemapIdftKernelSelectL0

template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute>
void puschRxChEq::softDemapAfterDftKernelSelectL0(uint16_t                     nBSAnts,
                                                  uint8_t                      nLayers,
                                                  uint8_t                      Nd,
                                                  uint16_t                     nPrb,
                                                  uint16_t                     nUeGrps,
                                                  uint16_t                     symbolBitmask,
                                                  cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    switch(nBSAnts)
    {
    // nBSAnts == 64
    //TODO

    // nBSAnts == 16
    case 16: {
        constexpr uint32_t N_BS_ANTS = 16; // # of BS antenna (# of rows in H matrix)
#if ENABLE_MULTI_SYMBS_PER_THRD_BLK == 0   // single symbol per slot
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1;
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1 // NUM_SYMBOLS_PER_SLOT per slot
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (N_BS_ANTS * CUPHY_N_TONES_PER_PRB);
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = NUM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? NUM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y;
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 2 // auto-select num symbols per slot
        constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_BS_ANTS * CUPHY_N_TONES_PER_PRB;
        // let's pick N_SYMBS_PER_THRD_BLK such that block size is multiple of warp size (but no more than OFDM_SYMBOLS_PER_SLOT)
        constexpr uint32_t MAX_THRD_BLK_DIM_Y    = std::min(CUDA_MAX_N_THRDS_PER_BLK, compute_lcm(N_XTHRDS_PER_THRD_BLK, N_THREADS_PER_WARP)) / N_XTHRDS_PER_THRD_BLK;
        constexpr uint32_t N_SYMBS_PER_THRD_BLK  = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y;
#endif
        eqMmseSoftDemapAfterDft<TStorageIn,
                                TDataRx,
                                TStorageOut,
                                TCompute,
                                N_BS_ANTS,
                                N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, symbolBitmask, launchCfg);
    }

    // nBSAnts == 8
    case 8: {
        constexpr uint32_t N_BS_ANTS = 8;  // # of BS antenna (# of rows in H matrix)
#if ENABLE_MULTI_SYMBS_PER_THRD_BLK == 0   // single symbol per slot
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1;
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1 // NUM_SYMBOLS_PER_SLOT per slot
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (N_BS_ANTS * CUPHY_N_TONES_PER_PRB);
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = NUM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? NUM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y;
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 2 // auto-select num symbols per slot
        constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_BS_ANTS * CUPHY_N_TONES_PER_PRB;
        // let's pick N_SYMBS_PER_THRD_BLK such that block size is multiple of warp size (but no more than OFDM_SYMBOLS_PER_SLOT)
        constexpr uint32_t MAX_THRD_BLK_DIM_Y    = std::min(CUDA_MAX_N_THRDS_PER_BLK, compute_lcm(N_XTHRDS_PER_THRD_BLK, N_THREADS_PER_WARP)) / N_XTHRDS_PER_THRD_BLK;
        constexpr uint32_t N_SYMBS_PER_THRD_BLK  = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y;
#endif
        eqMmseSoftDemapAfterDft<TStorageIn,
                                TDataRx,
                                TStorageOut,
                                TCompute,
                                N_BS_ANTS,
                                N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, symbolBitmask, launchCfg);
        break;
    }

    // nBsAnts == 4
    case 4: {
        constexpr uint32_t N_BS_ANTS = 4;  // # of BS antenna (# of rows in H matrix)
#if ENABLE_MULTI_SYMBS_PER_THRD_BLK == 0   // single symbol per slot
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1;
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1 // NUM_SYMBOLS_PER_SLOT per slot
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (N_BS_ANTS * CUPHY_N_TONES_PER_PRB);
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = NUM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? NUM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y;
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 2 // auto-select num symbols per slot
        constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_BS_ANTS * CUPHY_N_TONES_PER_PRB;
        // let's pick N_SYMBS_PER_THRD_BLK such that block size is multiple of warp size (but no more than OFDM_SYMBOLS_PER_SLOT)
        constexpr uint32_t MAX_THRD_BLK_DIM_Y    = std::min(CUDA_MAX_N_THRDS_PER_BLK, compute_lcm(N_XTHRDS_PER_THRD_BLK, N_THREADS_PER_WARP)) / N_XTHRDS_PER_THRD_BLK;
        constexpr uint32_t N_SYMBS_PER_THRD_BLK  = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y;
#endif
        eqMmseSoftDemapAfterDft<TStorageIn,
                                TDataRx,
                                TStorageOut,
                                TCompute,
                                N_BS_ANTS,
                                N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, symbolBitmask, launchCfg);
        break;
    }

    // nBsAnts == 2
    case 2: {
        constexpr uint32_t N_BS_ANTS = 2;  // # of BS antenna (# of rows in H matrix)
#if ENABLE_MULTI_SYMBS_PER_THRD_BLK == 0   // single symbol per slot
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1;
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1 // NUM_SYMBOLS_PER_SLOT per slot
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (N_BS_ANTS * CUPHY_N_TONES_PER_PRB);
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = NUM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? NUM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y;
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 2 // auto-select num symbols per slot
        constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_BS_ANTS * CUPHY_N_TONES_PER_PRB;
        // let's pick N_SYMBS_PER_THRD_BLK such that block size is multiple of warp size (but no more than OFDM_SYMBOLS_PER_SLOT)
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = std::min(CUDA_MAX_N_THRDS_PER_BLK, compute_lcm(N_XTHRDS_PER_THRD_BLK, N_THREADS_PER_WARP)) / N_XTHRDS_PER_THRD_BLK;
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y;
#endif
        eqMmseSoftDemapAfterDft<TStorageIn,
                                TDataRx,
                                TStorageOut,
                                TCompute,
                                N_BS_ANTS,
                                N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, symbolBitmask, launchCfg);
        break;
    }

    // nBsAnts == 1
    case 1: {
        constexpr uint32_t N_BS_ANTS = 1;  // # of BS antenna (# of rows in H matrix)
#if ENABLE_MULTI_SYMBS_PER_THRD_BLK == 0   // single symbol per slot
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = 1;
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 1 // NUM_SYMBOLS_PER_SLOT per slot
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = CUDA_MAX_N_THRDS_PER_BLK / (N_BS_ANTS * CUPHY_N_TONES_PER_PRB);
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = NUM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? NUM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y;
#elif ENABLE_MULTI_SYMBS_PER_THRD_BLK == 2 // auto-select num symbols per slot
        constexpr uint32_t N_XTHRDS_PER_THRD_BLK = N_BS_ANTS * CUPHY_N_TONES_PER_PRB;
        // let's pick N_SYMBS_PER_THRD_BLK such that block size is multiple of warp size (but no more than OFDM_SYMBOLS_PER_SLOT)
        constexpr uint32_t MAX_THRD_BLK_DIM_Y   = std::min(CUDA_MAX_N_THRDS_PER_BLK, compute_lcm(N_XTHRDS_PER_THRD_BLK, N_THREADS_PER_WARP)) / N_XTHRDS_PER_THRD_BLK;
        constexpr uint32_t N_SYMBS_PER_THRD_BLK = OFDM_SYMBOLS_PER_SLOT < MAX_THRD_BLK_DIM_Y ? OFDM_SYMBOLS_PER_SLOT : MAX_THRD_BLK_DIM_Y;
#endif
        eqMmseSoftDemapAfterDft<TStorageIn,
                                TDataRx,
                                TStorageOut,
                                TCompute,
                                N_BS_ANTS,
                                N_SYMBS_PER_THRD_BLK>(Nd, nPrb, nUeGrps, symbolBitmask, launchCfg);
        break;
    }

    default: {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nBSAnts {} nLayers {} ND {}", __FUNCTION__, nBSAnts, nLayers, Nd);
        break;
    }
    }

}//puschRxChEq::softDemapAfterDftKernelSelectL0
//#endif

void puschRxChEq::coefCompKernelSelectL1(uint16_t                     nBSAnts,
                                         uint8_t                      nLayers,
                                         uint16_t                     nPrb,
                                         uint16_t                     nUeGrps,
                                         cuphyDataType_t              hEstType,
                                         cuphyDataType_t              coefType,
                                         cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    //printf("channel_eq::eqCoefCompute() begin()\n");
    using TCompute = float;
    if(CUPHY_C_32F == hEstType)
    {
        using TStorageIn = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
        if(CUPHY_C_32F == coefType)
        {
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
            coefCompKernelSelectL0<TStorageIn, TStorageOut, TCompute>(nBSAnts,
                                                                      nLayers,
                                                                      nPrb,
                                                                      nUeGrps,
                                                                      launchCfg);
        }
#if 0  // Disabling unused types to reduce compile time
        else if(CUPHY_C_16F == coefType)
        {
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
            coefCompKernelSelectL0<TStorageIn, TStorageOut, TCompute>(nBSAnts,
                                                                        nLayers,
                                                                        nPrb,
                                                                        nUeGrps,
                                                                        launchCfg);
        }
#endif
        else
        {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (1)", __FUNCTION__);
        }
    }
#if 0  // Disabling unused types to reduce compile time
    else if((CUPHY_C_16F == hEstType) && (CUPHY_C_16F == coefType))
    {
        using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
        using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
        coefCompKernelSelectL0<TStorageIn, TStorageOut, TCompute>(nBSAnts,
                                                                  nLayers,
                                                                  nPrb,
                                                                  nUeGrps,
                                                                  launchCfg);
    }
    else if((CUPHY_C_16F == hEstType) && (CUPHY_C_32F == coefType))
    {
        using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
        using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
        coefCompKernelSelectL0<TStorageIn, TStorageOut, TCompute>(nBSAnts,
                                                                  nLayers,
                                                                  nPrb,
                                                                  nUeGrps,
                                                                  launchCfg);
    }
#endif
    else
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (2)", __FUNCTION__);
    }
    //printf("channel_eq::eqCoefCompute end()\n");
}

void puschRxChEq::softDemapKernelSelectL1(uint16_t                     nBSAnts,
                                          uint8_t                      nLayers,
                                          uint8_t                      Nd,
                                          uint16_t                     nPrb,
                                          uint16_t                     nUeGrps,
                                          uint8_t                      openRanFunctionalSplitOption,
                                          uint8_t                      kernelSelOption,
                                          uint16_t                     symbolBitmask,
                                          cuphyDataType_t              coefType,
                                          cuphyDataType_t              dataRxType,
                                          cuphyDataType_t              llrType,
                                          cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    using TCompute = float;
    if(CUPHY_C_32F == coefType)
    {
        using TStorageIn = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
        // FP16 LLRs
        if((CUPHY_C_16F == dataRxType) && (CUPHY_R_16F == llrType))
        {
            using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
            softDemapKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts,
                                                                                nLayers,
                                                                                Nd,
                                                                                nPrb,
                                                                                nUeGrps,
                                                                                openRanFunctionalSplitOption,
                                                                                kernelSelOption,
                                                                                symbolBitmask,
                                                                                launchCfg);
        }
#ifdef ASIM_CUPHY_FP32
        else if(CUPHY_C_32F == dataRxType)
        {
            using TDataRx = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
            // FP16 LLRs
            if(CUPHY_R_16F == llrType)
            {
                using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
                softDemapKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts,
                                                                                    nLayers,
                                                                                    Nd,
                                                                                    nPrb,
                                                                                    nUeGrps,
                                                                                    openRanFunctionalSplitOption,
                                                                                    kernelSelOption,
                                                                                    symbolBitmask,
                                                                                    launchCfg);
            }
            else
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (1)", __FUNCTION__);
            }
        }
#endif
        else
        {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (2)", __FUNCTION__);
        }
    }
#if 0  // Disabling unused types to reduce compile time
    else if((CUPHY_C_16F == coefType) && (CUPHY_C_16F == dataRxType) &&
            (CUPHY_R_16F == llrType))
    {
        using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
        using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
        using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;

        softDemapKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts,
                                                                            nLayers,
                                                                            Nd,
                                                                            nPrb,
                                                                            nUeGrps,
                                                                            openRanFunctionalSplitOption,
                                                                            kernelSelOption,
                                                                            symbolBitmask,
                                                                            launchCfg);
    }
#endif
    else
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (3)", __FUNCTION__);
    }
    //printf("channel_eq::eqSoftDemap end()\n");
} //softDemapKernelSelectL1

//#ifndef FAST_COMPILE
void puschRxChEq::softDemapIdftKernelSelectL1(uint8_t                      Nd,
                                              uint16_t                     nPrb,
                                              uint16_t                     nUeGrps,
                                              uint16_t                     symbolBitmask,
                                              uint                         cudaDeviceArch,
                                              cuphyDataType_t              coefType,
                                              cuphyDataType_t              dataRxType,
                                              cuphyDataType_t              llrType,
                                              cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{

    using TCompute = float;
    if(CUPHY_C_32F == coefType)
    {
        using TStorageIn = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
        // FP16 LLRs
        if((CUPHY_C_16F == dataRxType) && (CUPHY_R_16F == llrType))
        {
            using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
            softDemapIdftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg);
        }
#if 0  // Disabling unused types to reduce compile time
        else if(CUPHY_C_32F == dataRxType)
        {
            using TDataRx = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
            if(CUPHY_R_32F == llrType)
            {
                using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
                softDemapIdftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg);
            }
            // FP16 LLRs
            else if(CUPHY_R_16F == llrType)
            {
                using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
                softDemapIdftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg);
            }
            else
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (1)", __FUNCTION__);
            }
        }
        // supporting this mode until de-rate matching needs FP32 LLRs
        else if((CUPHY_C_16F == dataRxType) && (CUPHY_R_32F == llrType))
        {
            using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
            softDemapIdftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg);
        }
#endif
        else
        {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (2)", __FUNCTION__);
        }
    }
#if 0  // Disabling unused types to reduce compile time
    else if((CUPHY_C_16F == coefType) && (CUPHY_C_16F == dataRxType) &&
            (CUPHY_R_16F == llrType))
    {
        using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
        using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
        using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;

        softDemapIdftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(Nd, nPrb, nUeGrps, symbolBitmask, cudaDeviceArch, launchCfg);
    }
#endif
    else
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (3)", __FUNCTION__);
    }

} //puschRxChEq::softDemapIdftKernelSelectL1

void puschRxChEq::softDemapAfterDftKernelSelectL1(uint16_t                     nBSAnts,
                                                  uint8_t                      nLayers,
                                                  uint8_t                      Nd,
                                                  uint16_t                     nPrb,
                                                  uint16_t                     nUeGrps,
                                                  uint16_t                     symbolBitmask,
                                                  cuphyDataType_t              coefType,
                                                  cuphyDataType_t              dataRxType,
                                                  cuphyDataType_t              llrType,
                                                  cuphyPuschRxChEqLaunchCfg_t& launchCfg)
{
    using TCompute = float;
    if(CUPHY_C_32F == coefType)
    {
        using TStorageIn = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
        // FP16 LLRs
        if((CUPHY_C_16F == dataRxType) && (CUPHY_R_16F == llrType))
        {
            using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
            softDemapAfterDftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts,
                                                                                nLayers,
                                                                                Nd,
                                                                                nPrb,
                                                                                nUeGrps,
                                                                                symbolBitmask,
                                                                                launchCfg);
        }
#if 0  // Disabling unused types to reduce compile time
        else if(CUPHY_C_32F == dataRxType)
        {
            using TDataRx = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
            if(CUPHY_R_32F == llrType)
            {
                using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
                softDemapAfterDftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts,
                                                                                    nLayers,
                                                                                    Nd,
                                                                                    nPrb,
                                                                                    nUeGrps,
                                                                                    symbolBitmask,
                                                                                    launchCfg);
            }
            // FP16 LLRs
            else if(CUPHY_R_16F == llrType)
            {
                using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
                softDemapAfterDftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts,
                                                                                    nLayers,
                                                                                    Nd,
                                                                                    nPrb,
                                                                                    nUeGrps,
                                                                                    symbolBitmask,
                                                                                    launchCfg);
            }
            else
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (1)", __FUNCTION__);
            }
        }
        // supporting this mode until de-rate matching needs FP32 LLRs
        else if((CUPHY_C_16F == dataRxType) && (CUPHY_R_32F == llrType))
        {
            using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
            softDemapAfterDftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts,
                                                                                nLayers,
                                                                                Nd,
                                                                                nPrb,
                                                                                nUeGrps,
                                                                                symbolBitmask,
                                                                                launchCfg);
        }
#endif
        else
        {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (2)", __FUNCTION__);
        }
    }
#if 0  // Disabling unused types to reduce compile time
    else if((CUPHY_C_16F == coefType) && (CUPHY_C_16F == dataRxType) &&
            (CUPHY_R_16F == llrType))
    {
        using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
        using TDataRx     = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
        using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;

        softDemapAfterDftKernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nBSAnts,
                                                                            nLayers,
                                                                            Nd,
                                                                            nPrb,
                                                                            nUeGrps,
                                                                            symbolBitmask,
                                                                            launchCfg);
    }
#endif
    else
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type (3)", __FUNCTION__);
    }
} // puschRxChEq::softDemapAfterDftKernelSelectL1
//#endif

template <class FFT, typename TCompute>
__global__ void bluestein_workspace_kernel(puschRxChEqIdftStatDescr_t* pIdftStatDescr)
{
    using namespace cufftdx;
    puschRxChEqIdftStatDescr_t& idftStatDescr = *(pIdftStatDescr);

    // Row range for this FFT width comes from the shared DFT_SIZES / FftWidthForRow mapping -
    // the same source of truth bluestein_Idft_kernel uses via cuphyPuschDftSOfdmBluesteinRow.
    const uint16_t blue_fft_size = size_of<FFT>::value;
    const auto     rowRange      = cuphy::getDftSOfdmBluesteinRowRangeForFftWidth(blue_fft_size);
    if((rowRange.count == 0U) || (blockIdx.x >= rowRange.count))
    {
        return;
    }
    const uint8_t locBluesteinWorkspace = static_cast<uint8_t>(rowRange.offset + blockIdx.x);
    if(locBluesteinWorkspace >= idftStatDescr.nBluesteinWorkspaceRows)
    {
        return;
    }
    const uint16_t DFTSize = c_cuphyPuschDftSOfdmDftSizes[locBluesteinWorkspace];

    extern __shared__ unsigned char shared_mem[];

    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
      // Row pitch is bluesteinWorkspaceFftWidth so each row is a contiguous run of FFT bins; the
      // consumer (bluestein_Idft_kernel) relies on that packing for coalesced chirp loads.
      const size_t wsRowBase = static_cast<size_t>(locBluesteinWorkspace) *
                               static_cast<size_t>(idftStatDescr.bluesteinWorkspaceFftWidth);
      TComplexCompute* const timeRow =
          static_cast<TComplexCompute*>(idftStatDescr.tInfoDftBluesteinWorkspaceTime.pAddr) + wsRowBase;
      TComplexCompute* const freqRow =
          static_cast<TComplexCompute*>(idftStatDescr.tInfoDftBluesteinWorkspaceFreq.pAddr) + wsRowBase;

      /////////////////////////////blue workspace/////////////////////////////////////////////////////////////////////////////
      using blue_complex_type = typename FFT::value_type;

      blue_complex_type input[FFT::storage_size];

      // Generate w_time signal and store
      const unsigned int stride        = blue_fft_size / FFT::elements_per_thread;
      unsigned int       index         = threadIdx.x;
      unsigned int       compute_index = index;

      for (unsigned int i = 0; i < FFT::elements_per_thread; i++) {

	if (index >= DFTSize) {
	  compute_index = blue_fft_size - index;
        }

        blue_complex_type b_n = {0, 0};

        if (compute_index < DFTSize) {
	  // SR - the only reason to perform modulus here is to prevent a very large theta from reducing the accuracy of the subsequent sin and cos.
	  //      it doesn't seem to get THAT large - so removing since costly.  takes the kernel time (TVnr_7541) from 10us to 12us.

	  const float theta = M_PI/DFTSize * ((compute_index * compute_index));  // % (2 * DFTSize));
	  b_n.x              = __cosf(theta); // SR - ensure that hardware intrinsics are being used.
	  b_n.y              = __sinf(theta); //      switching from (double precision) to (single precision plus intrinsics) dropped time from 18 us to 10 us.
        }
        // Store conjugated value in w_time
	input[i]      = b_n;
        b_n.y         = -b_n.y;
        timeRow[index] = (TComplexCompute){TCompute(b_n.x), TCompute(b_n.y)};
        index += stride;
        compute_index = index;
      }

      // Calculate w_freq
      FFT().execute(input, shared_mem);

      // Store w_freq
      index = threadIdx.x;
      for (unsigned int i = 0; i < FFT::elements_per_thread; i++) {
	freqRow[index] = (TComplexCompute){TCompute(input[i].x), TCompute(input[i].y)};
	index += stride;
      }
}

template <typename TCompute,
          unsigned int FftSize,
          uint Arch>
void* getBluesteinWorkspaceFFT(dim3& block_dim, uint& shared_memory_size)
{
    using namespace cufftdx;

    using FFT = decltype(Size<FftSize>() + Precision<float>() + Type<fft_type::c2c>()
                        + Direction<fft_direction::inverse>() + FFTsPerBlock<1>()
                        + ElementsPerThread<16>() + SM<Arch>() + Block());

    block_dim = FFT::block_dim;

    shared_memory_size = FFT::shared_memory_size;

#ifdef ENABLE_DEBUG
    NVLOGC_FMT(NVLOG_PUSCH, "{}: FFT size {} workspace[{}]FFT::max_threads_per_block[{}][{} {} {}]FFT::storage_size[{}]FFT::shared_memory_size {} FFT::elements_per_thread[{}]", __FUNCTION__, FftSize, (int)FFT::requires_workspace, FFT::max_threads_per_block, block_dim.x, block_dim.y, block_dim.z, FFT::storage_size, FFT::shared_memory_size, FFT::elements_per_thread);
#endif

    return reinterpret_cast<void*>(bluestein_workspace_kernel<FFT, TCompute>);
}

cuphyStatus_t puschRxChEq::init(cuphyContext_t          hctx,
                                cuphyTensorInfo2_t&     tInfoDftBluesteinWorkspaceTime,
                                cuphyTensorInfo2_t&     tInfoDftBluesteinWorkspaceFreq,
                                uint                    cudaDeviceArch,
                                uint8_t                 enableDftSOfdm,
                                uint8_t                 enableDebugEqOutput,
                                bool                    enableCpuToGpuDescrAsyncCpy,
                                void**                  ppStatDescrsCpu,
                                void**                  ppStatDescrsGpu,
                                void**                  ppIdftStatDescrsCpu,
                                void**                  ppIdftStatDescrsGpu,
                                cudaStream_t            strm)
{
    this->m_enableDebugEqOutput = enableDebugEqOutput != 0;
    for(int32_t chEqTimeInstIdx = 0; chEqTimeInstIdx < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EQ; ++chEqTimeInstIdx)
    {
        puschRxChEqStatDescr_t& statDescrCpu = *(static_cast<puschRxChEqStatDescr_t*>(ppStatDescrsCpu[chEqTimeInstIdx]));

        //------------------------------------------------------------------
        // Soft demapper texture object initialization (static descriptor)
        cuphy_i::context& ctx     = static_cast<cuphy_i::context&>(*hctx);
        statDescrCpu.demapper_tex = ctx.soft_demapper_ctx().QAM_tex().tex_obj().handle();
        statDescrCpu.enableDebugEqOutput = enableDebugEqOutput;

        for(auto& kernelArgs : m_coefCompKernelArgsArr[chEqTimeInstIdx])
        {
            kernelArgs.pStatDescr = static_cast<puschRxChEqStatDescr_t*>(ppStatDescrsGpu[chEqTimeInstIdx]);
        }

        if(enableCpuToGpuDescrAsyncCpy)
        {
            CUDA_CHECK(cudaMemcpyAsync(ppStatDescrsGpu[chEqTimeInstIdx], ppStatDescrsCpu[chEqTimeInstIdx], sizeof(puschRxChEqStatDescr_t), cudaMemcpyHostToDevice, strm));
        }
        // m_coefCompHetCfgsVecArr[chEqTimeInstIdx].resize(CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS, puschRxChEqCoefCompHetCfg_t{nullptr, 0, 0});
    }
    m_coefCompHetCfgsVecArr.fill({CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS, puschRxChEqCoefCompHetCfg_t{nullptr, 0, 0}});

    for(int32_t idx = 0; idx < 2; ++idx)
    {
        for(auto& kernelArgs : m_softDemapKernelArgsArr[idx])
        {
            kernelArgs.pStatDescr = static_cast<puschRxChEqStatDescr_t*>(ppStatDescrsGpu[0]);
        }
    }
    m_softDemapHetCfgVec.fill({CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS, puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0}});

    if(enableDftSOfdm==1)
    {
        if(syncDftSOfdmConstantTables() != CUPHY_STATUS_SUCCESS)
        {
            return CUPHY_STATUS_INTERNAL_ERROR;
        }

        puschRxChEqIdftStatDescr_t& idftStatDescrCpu = *(static_cast<puschRxChEqIdftStatDescr_t*>(ppIdftStatDescrsCpu[0]));
        idftStatDescrCpu.tInfoDftBluesteinWorkspaceTime = tInfoDftBluesteinWorkspaceTime;
        idftStatDescrCpu.tInfoDftBluesteinWorkspaceFreq = tInfoDftBluesteinWorkspaceFreq;
        // A caller that leaves both fields at zero gets the full table (the pre-shrink behavior).
        if((idftStatDescrCpu.nBluesteinWorkspaceRows == 0U) && (idftStatDescrCpu.bluesteinWorkspaceFftWidth == 0U))
        {
            idftStatDescrCpu.nBluesteinWorkspaceRows    = static_cast<uint16_t>(cuphy::CUPHY_PUSCH_DFT_S_OFDM_NUM_BLUESTEIN_ROWS);
            idftStatDescrCpu.bluesteinWorkspaceFftWidth = FFT8192;
        }

        // Workspace kernels pack each row as contiguous FFT bins with pitch bluesteinWorkspaceFftWidth
        // (coalesced loads in bluestein_Idft_kernel). An inconsistent (rows, fftWidth) pair would
        // write outside the allocation. Reject it here rather than corrupting device memory: both
        // fields must describe the same tensor the caller allocated with getDftSOfdmBluesteinWorkspaceDims().
        const uint16_t nWorkspaceRows    = idftStatDescrCpu.nBluesteinWorkspaceRows;
        const uint16_t workspaceFftWidth = idftStatDescrCpu.bluesteinWorkspaceFftWidth;
        if((nWorkspaceRows == 0U) || (nWorkspaceRows > cuphy::CUPHY_PUSCH_DFT_S_OFDM_NUM_BLUESTEIN_ROWS) ||
           (workspaceFftWidth != cuphy::getDftSOfdmBluesteinFftWidthForNumRows(nWorkspaceRows)))
        {
            NVLOGE_FMT(NVLOG_PUSCH,
                       AERIAL_CUPHY_EVENT,
                       "{}: inconsistent Bluestein workspace dimensions: nRows {} fftWidth {}",
                       __FUNCTION__,
                       nWorkspaceRows,
                       workspaceFftWidth);
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }

        const int maxFftKernelIdx = cuphy::getDftSOfdmBluesteinMaxFftKernelIndex(workspaceFftWidth);
        if(maxFftKernelIdx < 0)
        {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: invalid bluesteinWorkspaceFftWidth {}", __FUNCTION__, workspaceFftWidth);
            return CUPHY_STATUS_INVALID_ARGUMENT;
        }

        for(int32_t idx = 0; idx < 2; ++idx)
        {
            for(auto& kernelArgs : m_softDemapIdftKernelArgsArr[idx])
            {
                kernelArgs.pStatDescr     = static_cast<puschRxChEqStatDescr_t*>(ppStatDescrsGpu[0]);
                kernelArgs.pIdftStatDescr = static_cast<puschRxChEqIdftStatDescr_t*>(ppIdftStatDescrsGpu[0]);
            }

            for(auto& kernelArgs : m_softDemapAfterDftKernelArgsArr[idx])
            {
                kernelArgs.pStatDescr = static_cast<puschRxChEqStatDescr_t*>(ppStatDescrsGpu[0]);
            }
        }

        CUDA_CHECK(cudaMemcpyAsync(ppIdftStatDescrsGpu[0], ppIdftStatDescrsCpu[0], sizeof(puschRxChEqIdftStatDescr_t), cudaMemcpyHostToDevice, strm));
        cudaStreamSynchronize(strm);

        using TCompute = float;
        void *kernelArgs[1] = {(void *)&(m_softDemapIdftKernelArgsArr[0][0].pIdftStatDescr)};
        dim3  block_dim;
        uint  shared_memory_size;

        // Templated lambda for kernel selection and launch
        auto launchFftKernel = [&](auto fftSizeC) -> cuphyStatus_t {
            constexpr int fftSize = fftSizeC;
            // grid.x == number of DFT_SIZES rows that use this Bluestein FFT width
            // (same range bluestein_workspace_kernel derives via getDftSOfdmBluesteinRowRangeForFftWidth).
            constexpr auto rowRange = cuphy::getDftSOfdmBluesteinRowRangeForFftWidth(static_cast<uint32_t>(fftSize));
            static_assert(rowRange.count > 0U, "DFT-s-OFDM Bluestein FFT width must map to at least one row");
            const dim3 grid_dim(rowRange.count, 1, 1);

            void* kernelPtr = nullptr;
            switch(cudaDeviceArch) {
                case 800:
                    kernelPtr = getBluesteinWorkspaceFFT<TCompute, fftSize, 800>(block_dim, shared_memory_size);
                    break;
                case 890:
                    kernelPtr = getBluesteinWorkspaceFFT<TCompute, fftSize, 890>(block_dim, shared_memory_size);
                    break;
                case 900:
                    kernelPtr = getBluesteinWorkspaceFFT<TCompute, fftSize, 900>(block_dim, shared_memory_size);
                    break;
                case 1000:
                    kernelPtr = getBluesteinWorkspaceFFT<TCompute, fftSize, 1000>(block_dim, shared_memory_size);
                    break;
                case 1200:
                    kernelPtr = getBluesteinWorkspaceFFT<TCompute, fftSize, 1200>(block_dim, shared_memory_size);
                    break;
                case 1210:
                    kernelPtr = getBluesteinWorkspaceFFT<TCompute, fftSize, 1210>(block_dim, shared_memory_size);
                    break;
                default:
                    NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: cudaDeviceArch {} is not supported", __FUNCTION__, cudaDeviceArch);
                    return CUPHY_STATUS_INTERNAL_ERROR;
            }
            
            
            if(shared_memory_size > SHARED_MEMORY_SIZE_LIMIT)
            {
                CUfunction driverFunc;
                {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&driverFunc, kernelPtr));}
                CU_CHECK(cuFuncSetAttribute(driverFunc, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_memory_size));
            }
            
            cudaError_t err = cudaLaunchKernel(reinterpret_cast<void*>(kernelPtr),
                                            grid_dim, block_dim,
                                            (void**)(kernelArgs), shared_memory_size, strm);
            if(cudaSuccess != err) {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: The failure of cudaLaunchKernel for bluestein_workspace_kernel() FFT{}", __FUNCTION__, fftSize);
                return CUPHY_STATUS_INTERNAL_ERROR;
            }
            return CUPHY_STATUS_SUCCESS;
        };

        // Call the lambda for each FFT size required by the shrunk workspace tensor
        if(maxFftKernelIdx >= 0 && launchFftKernel(std::integral_constant<int, FFT128>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR;
        if(maxFftKernelIdx >= 1 && launchFftKernel(std::integral_constant<int, FFT256>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR;
        if(maxFftKernelIdx >= 2 && launchFftKernel(std::integral_constant<int, FFT512>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR;
        if(maxFftKernelIdx >= 3 && launchFftKernel(std::integral_constant<int, FFT1024>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR;
        if(maxFftKernelIdx >= 4 && launchFftKernel(std::integral_constant<int, FFT2048>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR;
        if(maxFftKernelIdx >= 5 && launchFftKernel(std::integral_constant<int, FFT4096>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR;
        if(maxFftKernelIdx >= 6 && launchFftKernel(std::integral_constant<int, FFT8192>{}) != CUPHY_STATUS_SUCCESS) return CUPHY_STATUS_INTERNAL_ERROR;

        m_softDemapIdftHetCfgVec.fill({CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS, puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0}});
        m_softDemapAfterDftHetCfgVec.fill({CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS, puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0}});
    }

    return CUPHY_STATUS_SUCCESS;
}


void puschRxChEq::getDescrInfo(size_t& statDescrSizeBytes,
                               size_t& statDescrAlignBytes,
                               size_t& idftStatDescrSizeBytes,
                               size_t& idftStatDescrAlignBytes,
                               size_t& coefCompDynDescrSizeBytes,
                               size_t& coefCompDynDescrAlignBytes,
                               size_t& softDemapDynDescrSizeBytes,
                               size_t& softDemapDynDescrAlignBytes)
{
    statDescrSizeBytes  = sizeof(puschRxChEqStatDescr_t);
    statDescrAlignBytes = alignof(puschRxChEqStatDescr_t);

    idftStatDescrSizeBytes  = sizeof(puschRxChEqIdftStatDescr_t);
    idftStatDescrAlignBytes = alignof(puschRxChEqIdftStatDescr_t);

    coefCompDynDescrSizeBytes  = sizeof(puschRxChEqCoefCompDynDescrVec_t);
    coefCompDynDescrAlignBytes = alignof(puschRxChEqCoefCompDynDescrVec_t);

    softDemapDynDescrSizeBytes  = sizeof(puschRxChEqSoftDemapDynDescrVec_t);
    softDemapDynDescrAlignBytes = alignof(puschRxChEqSoftDemapDynDescrVec_t);
}

cuphyStatus_t puschRxChEq::batchEqCoefComp(uint32_t                          chEqTimeInstIdx,
                                           cuphyPuschRxUeGrpPrms_t*          pDrvdUeGrpPrms,
                                           uint16_t                          nUeGrps,
                                           uint32_t&                         nHetCfgs,
                                           puschRxChEqCoefCompDynDescrVec_t& dynDescrVecCpu)
{

#ifdef DO_NOT_USE_HASH_TABLE
    // Helper to find kernel function
    auto findKernelFunc = [](puschRxChEqCoefCompHetCfgVec_t const& hetCfgs, CUfunction func, int32_t& hetCfgIdx) {
        for(hetCfgIdx = 0; hetCfgIdx < hetCfgs.size(); ++hetCfgIdx)
        {
            // Check if kernel function is found
            if(func == hetCfgs[hetCfgIdx].func) break;

            // Check if no more kernel functions exist
            if(nullptr == hetCfgs[hetCfgIdx].func)
            {
                hetCfgIdx = -1;
                break;
            }
        }

        // Exhausted all heterogenous configs possible
        if(hetCfgs.size() == hetCfgIdx) hetCfgIdx = -1;
    };
#else
    m_chEqCoefCompHashTable.clear();
#endif

    // Initialize the batch config data structure
    puschRxChEqCoefCompHetCfgVec_t& hetCfgs = m_coefCompHetCfgsVecArr[chEqTimeInstIdx];
    std::fill(hetCfgs.begin(), hetCfgs.end(), puschRxChEqCoefCompHetCfg_t{nullptr, 0, 0});

#ifdef ENABLE_DEBUG
    NVLOGI_FMT(NVLOG_PUSCH, "{}: # of UE groups {}", __FUNCTION__, nUeGrps);
#endif

    nHetCfgs = 0;
    for(int32_t ueGrpIdx = 0; ueGrpIdx < nUeGrps; ++ueGrpIdx)
    {
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrms[ueGrpIdx];

        // Skip UE group if there aren't enough DMRS additional positions
        // # of time domain channel estimates and equalizer coefficients is equal to the number of DMRS additional positions + 1
        if(chEqTimeInstIdx > drvdUeGrpPrms.dmrsAddlnPos)  continue;

        uint16_t nPrb = drvdUeGrpPrms.nPrb;

        if(drvdUeGrpPrms.nLayers > drvdUeGrpPrms.nRxAnt)
        {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Number of layers are greater than number of receive antennas.", __FUNCTION__);
            return CUPHY_STATUS_INTERNAL_ERROR;
        }

#ifdef DO_NOT_USE_HASH_TABLE
        // @todo: extend kernelSelectL2 to support a mode which only determines the kernel function
        cuphyPuschRxChEqLaunchCfg_t launchCfg;
        coefCompKernelSelectL1(drvdUeGrpPrms.nRxAnt,
                               drvdUeGrpPrms.nLayers,
                               nPrb,
                               nUeGrps,
                               drvdUeGrpPrms.tInfoHEst.elemType,
                               drvdUeGrpPrms.tInfoEqCoef.elemType,
                               launchCfg);

        // Check if the heterognous configuration already exists
        int32_t hetCfgIdx = 0;
        findKernelFunc(hetCfgs, launchCfg.kernelNodeParamsDriver.func, hetCfgIdx);

        // If a heterogenous configuration already exists then increment the # of UE groups for that config
        if(-1 != hetCfgIdx)
        {
            puschRxChEqCoefCompHetCfg_t& hetCfg = hetCfgs[hetCfgIdx];
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__);
                return CUPHY_STATUS_INTERNAL_ERROR;
            }

            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;
#ifdef ENABLE_DEBUG
            NVLOGI_FMT(NVLOG_PUSCH, "{}: chEqTimeInstIdx {} UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nRxAnt {} nLayers {})", __FUNCTION__, chEqTimeInstIdx, ueGrpIdx, hetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers);
#endif
        }
        // New heterogenous configuration found
        else
        {
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__);
                return CUPHY_STATUS_INTERNAL_ERROR;
            }

            int32_t      newHetCfgIdx           = nHetCfgs++;
            puschRxChEqCoefCompHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx];
            hetCfg.func                         = launchCfg.kernelNodeParamsDriver.func;
            hetCfg.nMaxPrb                      = nPrb;

            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

#ifdef ENABLE_DEBUG
            NVLOGI_FMT(NVLOG_PUSCH, "{}: chEqTimeInstIdx {} UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nRxAnt {} nLayers {})", __FUNCTION__, chEqTimeInstIdx, ueGrpIdx, newHetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers);
#endif
        }
#else //USE_HASH
        // FixMe: it is assumed all UE groups use the same element type for tInfoHEst and tInfoEqCoef,
        // hence hash table is built only based on nRxAnt, nLayers
        bool newHetCfgFound = false;
        cuphyPuschRxChEqLaunchCfg_t launchCfg;
        auto hashKey = std::make_tuple(drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers);
        auto hashItr = m_chEqCoefCompHashTable.find(hashKey);
        if (hashItr == m_chEqCoefCompHashTable.end() )
        {
            // key not found in the existing table
            // @todo: extend kernelSelectL1 to support a mode which only determines the kernel function
            coefCompKernelSelectL1(drvdUeGrpPrms.nRxAnt,
                                   drvdUeGrpPrms.nLayers,
                                   nPrb,
                                   nUeGrps,
                                   drvdUeGrpPrms.tInfoHEst.elemType,
                                   drvdUeGrpPrms.tInfoEqCoef.elemType,
                                   launchCfg);
            newHetCfgFound = true;
            {
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc
                MemtraceDisableScope md;
                // check to ensure the function pointer is indeed not available in the hash table
                for (auto it = m_chEqCoefCompHashTable.begin(); it != m_chEqCoefCompHashTable.end(); it++)
                {
                    if (launchCfg.kernelNodeParamsDriver.func == it->second.func)
                    {
                        newHetCfgFound = false;  //despite a new key combination, this het config has been already registered
                        hashItr = it;            //update hashItr to refer to the existing
                        m_chEqCoefCompHashTable[hashKey] = it->second; //add the new key combination to the table
                        break;
                    }
                }
            }
        }

        if (newHetCfgFound)
        {
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__);
                return CUPHY_STATUS_INTERNAL_ERROR;
            }

            int32_t      newHetCfgIdx           = nHetCfgs++;
            puschRxChEqCoefCompHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx];
            hetCfg.func                         = launchCfg.kernelNodeParamsDriver.func;
            hetCfg.nMaxPrb                      = nPrb;
            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

            // update the hash table
            {
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc
                MemtraceDisableScope md;
                m_chEqCoefCompHashTable[hashKey] = chEqHashVal(hetCfg.func, newHetCfgIdx);
            }
        }
        else
        {
            // If a heterogenous configuration already exists then increment the # of UE groups for that config
            int32_t hetCfgIdx = hashItr->second.hetCfgIdx;
            puschRxChEqCoefCompHetCfg_t& hetCfg = hetCfgs[hetCfgIdx];
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__);
                return CUPHY_STATUS_INTERNAL_ERROR;
            }
            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb = nPrb;
            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;
        }
#endif //DO_NOT_USE_HASH_TABLE

    }
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t puschRxChEq::setupCoefCompute(cuphyPuschRxUeGrpPrms_t*      pDrvdUeGrpPrmsCpu,
                                            cuphyPuschRxUeGrpPrms_t*      pDrvdUeGrpPrmsGpu,
                                            uint16_t                      nUeGrps,
                                            uint16_t                      nMaxPrb,
                                            uint8_t                       enableCfoCorrection,
                                            uint8_t                       enablePuschTdi,
                                            bool                          enableCpuToGpuDescrAsyncCpy,
                                            void**                        ppDynDescrsCpu,
                                            void**                        ppDynDescrsGpu,
                                            cuphyPuschRxChEqLaunchCfgs_t* pLaunchCfgs,
                                            cudaStream_t                  strm)
{

    if(!pDrvdUeGrpPrmsCpu || !pDrvdUeGrpPrmsGpu || !ppDynDescrsCpu || !ppDynDescrsGpu || !pLaunchCfgs) return CUPHY_STATUS_INVALID_ARGUMENT;

    int32_t estimates = 1;
    if (enablePuschTdi) {
        estimates = CUPHY_PUSCH_RX_MAX_N_TIME_CH_EQ;
    }

    for(int32_t chEqTimeInstIdx = 0; chEqTimeInstIdx < estimates; ++chEqTimeInstIdx)
    {
        if(!ppDynDescrsCpu[chEqTimeInstIdx] || !ppDynDescrsGpu[chEqTimeInstIdx]) return CUPHY_STATUS_INVALID_ARGUMENT;

        cuphyPuschRxChEqLaunchCfgs_t&     launchCfgs     = pLaunchCfgs[chEqTimeInstIdx];
        puschRxChEqCoefCompDynDescrVec_t& dynDescrVecCpu = *(static_cast<puschRxChEqCoefCompDynDescrVec_t*>(ppDynDescrsCpu[chEqTimeInstIdx]));
        cuphyStatus_t status = batchEqCoefComp(chEqTimeInstIdx,
                                               pDrvdUeGrpPrmsCpu,
                                               nUeGrps,
                                               launchCfgs.nCfgs,
                                               dynDescrVecCpu);

        if(CUPHY_STATUS_SUCCESS != status)
        {
            return status;
        }


        puschRxChEqCoefCompDynDescrVec_t& dynDescrVecGpu = *(static_cast<puschRxChEqCoefCompDynDescrVec_t*>(ppDynDescrsGpu[chEqTimeInstIdx]));
        for(uint32_t hetCfgIdx = 0; hetCfgIdx < launchCfgs.nCfgs; ++hetCfgIdx)
        {
            // Skip rest of the setup if there are no UE groups corresponding to the channel equalizer instance and hetCfg
            if(0 == m_coefCompHetCfgsVecArr[chEqTimeInstIdx][hetCfgIdx].nUeGrps) continue;

            // Setup descriptor in CPU memory
            puschRxChEqCoefCompDynDescr_t&  dynDescr    = dynDescrVecCpu[hetCfgIdx];
            puschRxChEqCoefCompHetCfg_t const& hetCfg   = m_coefCompHetCfgsVecArr[chEqTimeInstIdx][hetCfgIdx];
            puschRxChEqCoefCompKernelArgs_t& kernelArgs = m_coefCompKernelArgsArr[chEqTimeInstIdx][hetCfgIdx];

            dynDescr.chEqTimeInstIdx = chEqTimeInstIdx;
            dynDescr.pDrvdUeGrpPrms = pDrvdUeGrpPrmsGpu;

            // Optional descriptor copy to GPU memory
            if(enableCpuToGpuDescrAsyncCpy)
            {
                CUDA_CHECK(cudaMemcpyAsync(&dynDescrVecGpu[hetCfgIdx], &dynDescr, sizeof(puschRxChEqCoefCompDynDescr_t), cudaMemcpyHostToDevice, strm));
            }

            // Select kernel
            cuphyPuschRxChEqLaunchCfg_t& launchCfg = launchCfgs.cfgs[hetCfgIdx];

            // TODO: Optimize function to determine kernel selection and launch geometry separately
            int32_t ueGrpIdx = dynDescr.hetCfgUeGrpMap[0];
            cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrmsCpu[ueGrpIdx];
            coefCompKernelSelectL1(drvdUeGrpPrms.nRxAnt,
                                   drvdUeGrpPrms.nLayers,
                                   hetCfg.nMaxPrb,
                                   hetCfg.nUeGrps,
                                   drvdUeGrpPrms.tInfoHEst.elemType,
                                   drvdUeGrpPrms.tInfoEqCoef.elemType,
                                   launchCfg);

            if(hetCfg.func != launchCfg.kernelNodeParamsDriver.func)
            {
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Kernel function mismatch", __FUNCTION__);
               return CUPHY_STATUS_INTERNAL_ERROR;
            }

            kernelArgs.pDynDescr    = &dynDescrVecGpu[hetCfgIdx];
            launchCfg.kernelArgs[0] = &kernelArgs.pStatDescr;
            launchCfg.kernelArgs[1] = &dynDescr;

            launchCfg.kernelNodeParamsDriver.kernelParams = &(launchCfg.kernelArgs[0]);
        }
    }
    return CUPHY_STATUS_SUCCESS;
}

cuphyStatus_t puschRxChEq::batchEqSoftDemap(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrms,
                                            uint16_t                           nUeGrps,
                                            uint8_t                            openRanFunctionalSplitOption,
                                            uint8_t                            kernelSelOption,
                                            uint16_t                           symbolBitmask,
                                            uint32_t&                          nHetCfgs,
                                            puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu)
{
#ifdef DO_NOT_USE_HASH_TABLE
    // Helper to find kernel function
    auto findKernelFunc = [](puschRxChEqSoftDemapHetCfgVec_t const& hetCfgs, CUfunction func, int32_t& hetCfgIdx) {
        for(hetCfgIdx = 0; hetCfgIdx < hetCfgs.size(); ++hetCfgIdx)
        {
            // Check if kernel function is found
            if(func == hetCfgs[hetCfgIdx].func) break;

            // Check if no more kernel functions exist
            if(nullptr == hetCfgs[hetCfgIdx].func)
            {
                hetCfgIdx = -1;
                break;
            }
        }

         // Exhausted all heterogenous configs possible
         if(hetCfgs.size() == hetCfgIdx) hetCfgIdx = -1;
    };
#else
    m_chEqSoftDmpHashTable.clear();
#endif

    // Initialize the batch config data structure
    puschRxChEqSoftDemapHetCfgVec_t& hetCfgs = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapHetCfgVec[0]:m_softDemapHetCfgVec[1];
    std::fill(hetCfgs.begin(), hetCfgs.end(), puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0});

#if 0
    // Debug code to initialize hetCfgUeGrpMap with -1s
    for(puschRxChEqSoftDemapDynDescr_t& dynDescrCpu : dynDescrVecCpu)
    {
        std::fill(std::begin(dynDescrCpu.hetCfgUeGrpMap), std::end(dynDescrCpu.hetCfgUeGrpMap), -1);
    }
#endif


#ifdef ENABLE_DEBUG
    NVLOGI_FMT(NVLOG_PUSCH, "{}: # of UE groups {}", __FUNCTION__, nUeGrps);
#endif

    nHetCfgs = 0;
    for(int32_t ueGrpIdx = 0; ueGrpIdx < nUeGrps; ++ueGrpIdx)
    {
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrms[ueGrpIdx];

        uint16_t nPrb    = drvdUeGrpPrms.nPrb;
        uint8_t nDataSym = drvdUeGrpPrms.nDataSym;
        if(drvdUeGrpPrms.nDmrsCdmGrpsNoData==1)
        {
            nDataSym += drvdUeGrpPrms.nDmrsSyms;
        }

#ifdef DO_NOT_USE_HASH_TABLE
        // @todo: extend kernelSelectL1 to support a mode which only determines the kernel function
        cuphyPuschRxChEqLaunchCfg_t launchCfg;
        softDemapKernelSelectL1(drvdUeGrpPrms.nRxAnt,
                                drvdUeGrpPrms.nLayers,
                                nDataSym,
                                nPrb,
                                nUeGrps,
                                openRanFunctionalSplitOption,
                                kernelSelOption,
                                symbolBitmask,
                                drvdUeGrpPrms.tInfoEqCoef.elemType,
                                drvdUeGrpPrms.tInfoDataRx.elemType,
                                drvdUeGrpPrms.tInfoLLR.elemType,
                                launchCfg);

        // Check if the heterognous configuration already exists
        int32_t hetCfgIdx = 0;
        findKernelFunc(hetCfgs, launchCfg.kernelNodeParamsDriver.func, hetCfgIdx);

        // If a heterogenous configuration already exists then increment the # of UE groups for that config
        if(-1 != hetCfgIdx)
        {
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx];
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__);
                return CUPHY_STATUS_INTERNAL_ERROR;
            }

            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb             = nPrb;
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym;
            if (drvdUeGrpPrms.nLayers > hetCfg.nMaxLayers) hetCfg.nMaxLayers = drvdUeGrpPrms.nLayers;

            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

#ifdef ENABLE_DEBUG
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})", __FUNCTION__, ueGrpIdx, hetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers);
#endif
        }
        // New heterogenous configuration found
        else
        {
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__);
                return CUPHY_STATUS_INTERNAL_ERROR;
            }

            int32_t      newHetCfgIdx            = nHetCfgs++;
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx];
            hetCfg.func                          = launchCfg.kernelNodeParamsDriver.func;
            hetCfg.nMaxPrb                       = nPrb;
            hetCfg.nMaxDataSym                   = nDataSym;
            hetCfg.nMaxLayers                    = drvdUeGrpPrms.nLayers;

            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

#ifdef ENABLE_DEBUG
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})", __FUNCTION__, ueGrpIdx, newHetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers);
#endif
        }
#else // using hash table
        // FixMe: it is assumed all UE groups use the same element type for tInfoHEst and tInfoEqCoef,
        // hence hash table is built only based on nRxAnt
        bool newHetCfgFound = false;
        cuphyPuschRxChEqLaunchCfg_t launchCfg;
        auto hashKey = drvdUeGrpPrms.nRxAnt;
        auto hashItr = m_chEqSoftDmpHashTable.find(hashKey);
        if ( hashItr == m_chEqSoftDmpHashTable.end() )
        {
            // key not found in the existing table
            softDemapKernelSelectL1(drvdUeGrpPrms.nRxAnt,
                                    drvdUeGrpPrms.nLayers,
                                    nDataSym,
                                    nPrb,
                                    nUeGrps,
                                    openRanFunctionalSplitOption,
                                    kernelSelOption,
                                    symbolBitmask,
                                    drvdUeGrpPrms.tInfoEqCoef.elemType,
                                    drvdUeGrpPrms.tInfoDataRx.elemType,
                                    drvdUeGrpPrms.tInfoLLR.elemType,
                                    launchCfg);
            newHetCfgFound = true;
            {
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc
                MemtraceDisableScope md;
                // check to ensure the function pointer is indeed not available in the hash table
                for(auto it = m_chEqSoftDmpHashTable.begin(); it != m_chEqSoftDmpHashTable.end(); it++)
                {
                    if(launchCfg.kernelNodeParamsDriver.func == it->second.func)
                    {
                        newHetCfgFound                  = false;      //despite a new key combination, this het config has been already registered
                        hashItr                         = it;         //update hashItr to refer to the existing
                        m_chEqSoftDmpHashTable[hashKey] = it->second; //add the new key combination to the table
                        break;
                    }
                }
            }
        }

        if (newHetCfgFound)
        {
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS)
            {
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__);
               return CUPHY_STATUS_INTERNAL_ERROR;
            }

            int32_t      newHetCfgIdx            = nHetCfgs++;
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx];
            hetCfg.func                          = launchCfg.kernelNodeParamsDriver.func;
            hetCfg.nMaxPrb                       = nPrb;
            hetCfg.nMaxDataSym                   = nDataSym;
            hetCfg.nMaxLayers                    = drvdUeGrpPrms.nLayers;

            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

            // update the hash table
            {
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc
                MemtraceDisableScope md;
                m_chEqSoftDmpHashTable[hashKey] = chEqHashVal(hetCfg.func, newHetCfgIdx);
            }
        }
        else
        {
            // If a heterogenous configuration already exists then increment the # of UE groups for that config
            int32_t hetCfgIdx = hashItr->second.hetCfgIdx;
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx];
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED)
            {
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__);
               return CUPHY_STATUS_INTERNAL_ERROR;
            }

            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb             = nPrb;
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym;
            if (drvdUeGrpPrms.nLayers > hetCfg.nMaxLayers) hetCfg.nMaxLayers = drvdUeGrpPrms.nLayers;

            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;
        }
#endif
    }
    return CUPHY_STATUS_SUCCESS;
} //batchEqSoftDemap

//#ifndef FAST_COMPILE
cuphyStatus_t puschRxChEq::batchEqSoftDemapIdft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrms,
                                                uint16_t                           nUeGrps,
                                                uint16_t                           symbolBitmask,
                                                uint                               cudaDeviceArch,
                                                uint32_t&                          nHetCfgs,
                                                puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu)
{
#ifdef DO_NOT_USE_HASH_TABLE_FOR_IDFT
    // Helper to find kernel function
    auto findKernelFunc = [](puschRxChEqSoftDemapHetCfgVec_t const& hetCfgs, CUfunction func, int32_t& hetCfgIdx) {
        for(hetCfgIdx = 0; hetCfgIdx < hetCfgs.size(); ++hetCfgIdx)
        {
            // Check if kernel function is found
            if(func == hetCfgs[hetCfgIdx].func) break;

            // Check if no more kernel functions exist
            if(nullptr == hetCfgs[hetCfgIdx].func)
            {
                hetCfgIdx = -1;
                break;
            }
        }

         // Exhausted all heterogenous configs possible
         if(hetCfgs.size() == hetCfgIdx) hetCfgIdx = -1;
    };
#else
    m_chEqSoftDmpHashTable.clear();
#endif

    // Initialize the batch config data structure
    puschRxChEqSoftDemapHetCfgVec_t& hetCfgs = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapIdftHetCfgVec[0]:m_softDemapIdftHetCfgVec[1];
    std::fill(hetCfgs.begin(), hetCfgs.end(), puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0});

#if 0
    // Debug code to initialize hetCfgUeGrpMap with -1s
    for(puschRxChEqSoftDemapDynDescr_t& dynDescrCpu : dynDescrVecCpu)
    {
        std::fill(std::begin(dynDescrCpu.hetCfgUeGrpMap), std::end(dynDescrCpu.hetCfgUeGrpMap), -1);
    }
#endif


#ifdef ENABLE_DEBUG
    NVLOGI_FMT(NVLOG_PUSCH, "{}: # of UE groups {}", __FUNCTION__, nUeGrps);
#endif
    nHetCfgs = 0;
    for(int32_t ueGrpIdx = 0; ueGrpIdx < nUeGrps; ++ueGrpIdx)
    {
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrms[ueGrpIdx];

        uint16_t nPrb    = drvdUeGrpPrms.nPrb;
        uint8_t nDataSym = drvdUeGrpPrms.nDataSym;

#ifdef DO_NOT_USE_HASH_TABLE_FOR_IDFT
        // @todo: extend kernelSelectL1 to support a mode which only determines the kernel function
        cuphyPuschRxChEqLaunchCfg_t launchCfg;
        softDemapIdftKernelSelectL1(nDataSym,
                                    nPrb,
                                    nUeGrps,
                                    symbolBitmask,
                                    cudaDeviceArch,
                                    drvdUeGrpPrms.tInfoEqCoef.elemType,
                                    drvdUeGrpPrms.tInfoDataRx.elemType,
                                    drvdUeGrpPrms.tInfoLLR.elemType,
                                    launchCfg);

        // Check if the heterognous configuration already exists
        int32_t hetCfgIdx = 0;
        findKernelFunc(hetCfgs, launchCfg.kernelNodeParamsDriver.func, hetCfgIdx);

        // If a heterogenous configuration already exists then increment the # of UE groups for that config
        if(-1 != hetCfgIdx)
        {
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx];
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__);
                return CUPHY_STATUS_INTERNAL_ERROR;
            }

            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb = nPrb;
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym;

            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

#ifdef ENABLE_DEBUG
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})\n", __FUNCTION__, ueGrpIdx, hetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers);
#endif
        }
        // New heterogenous configuration found
        else
        {
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__);
                return CUPHY_STATUS_INTERNAL_ERROR;
            }

            int32_t                       newHetCfgIdx = nHetCfgs++;
            puschRxChEqSoftDemapHetCfg_t& hetCfg       = hetCfgs[newHetCfgIdx];
            hetCfg.func                                = launchCfg.kernelNodeParamsDriver.func;
            hetCfg.nMaxPrb                             = nPrb;
            hetCfg.nMaxDataSym                         = nDataSym;

            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

#ifdef ENABLE_DEBUG
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})\n", __FUNCTION__, ueGrpIdx, newHetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers);
#endif
        }
#else   // using hash table TODO: there is a bug to support heterogenous configurations
        // FixMe: it is assumed all UE groups use the same element type for tInfoEqCoef, tInfoDataRx, and tInfoLLR
        // therefor use of hash table here is trivial and a fixed hash key is used here
        int hashKey = 0;
        auto hashItr = m_chEqSoftDmpHashTable.find(hashKey);
        if ( hashItr == m_chEqSoftDmpHashTable.end() )
        {
            // New heterogenous configuration found
            cuphyPuschRxChEqLaunchCfg_t launchCfg;
            softDemapIdftKernelSelectL1(nDataSym,
                                        nPrb,
                                        nUeGrps,
                                        symbolBitmask,
                                        cudaDeviceArch,
                                        drvdUeGrpPrms.tInfoEqCoef.elemType,
                                        drvdUeGrpPrms.tInfoDataRx.elemType,
                                        drvdUeGrpPrms.tInfoLLR.elemType,
                                        launchCfg);
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS)
            {
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__);
               return CUPHY_STATUS_INTERNAL_ERROR;
            }

            int32_t newHetCfgIdx                 = nHetCfgs++;
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx];
            hetCfg.func                          = launchCfg.kernelNodeParamsDriver.func;
            hetCfg.nMaxPrb                       = nPrb;
            hetCfg.nMaxDataSym                   = nDataSym;

            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

            // update the hash table
            {
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc
                MemtraceDisableScope md;
                m_chEqSoftDmpHashTable[hashKey] = chEqHashVal(hetCfg.func, newHetCfgIdx); // key is constant
            }
        }
        else
        {
            // If a heterogenous configuration already exists then increment the # of UE groups for that config
            int32_t hetCfgIdx = hashItr->second.hetCfgIdx;
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx];
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED)
            {
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__);
               return CUPHY_STATUS_INTERNAL_ERROR;
            }

            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb = nPrb;
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym;

            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;
        }
#endif //DO_NOT_USE_HASH_TABLE_FOR_IDFT
    }
    return CUPHY_STATUS_SUCCESS;
} //puschRxChEq::batchEqSoftDemapIdft

cuphyStatus_t puschRxChEq::batchEqSoftDemapAfterDft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrms,
                                                    uint16_t                           nUeGrps,
                                                    uint16_t                           symbolBitmask,
                                                    uint32_t&                          nHetCfgs,
                                                    puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu)
{
#ifdef DO_NOT_USE_HASH_TABLE
    // Helper to find kernel function
    auto findKernelFunc = [](puschRxChEqSoftDemapHetCfgVec_t const& hetCfgs, CUfunction func, int32_t& hetCfgIdx) {
        for(hetCfgIdx = 0; hetCfgIdx < hetCfgs.size(); ++hetCfgIdx)
        {
            // Check if kernel function is found
            if(func == hetCfgs[hetCfgIdx].func) break;

            // Check if no more kernel functions exist
            if(nullptr == hetCfgs[hetCfgIdx].func)
            {
                hetCfgIdx = -1;
                break;
            }
        }

         // Exhausted all heterogenous configs possible
         if(hetCfgs.size() == hetCfgIdx) hetCfgIdx = -1;
    };
#else
    m_chEqSoftDmpHashTable.clear();
#endif

    // Initialize the batch config data structure
    puschRxChEqSoftDemapHetCfgVec_t& hetCfgs = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapAfterDftHetCfgVec[0]:m_softDemapAfterDftHetCfgVec[1];
    std::fill(hetCfgs.begin(), hetCfgs.end(), puschRxChEqSoftDemapHetCfg_t{nullptr, 0, 0, 0});

#if 0
    // Debug code to initialize hetCfgUeGrpMap with -1s
    for(puschRxChEqSoftDemapDynDescr_t& dynDescrCpu : dynDescrVecCpu)
    {
        std::fill(std::begin(dynDescrCpu.hetCfgUeGrpMap), std::end(dynDescrCpu.hetCfgUeGrpMap), -1);
    }
#endif


#ifdef ENABLE_DEBUG
    NVLOGI_FMT(NVLOG_PUSCH, "{}: # of UE groups {}", __FUNCTION__, nUeGrps);
#endif

    nHetCfgs = 0;
    for(int32_t ueGrpIdx = 0; ueGrpIdx < nUeGrps; ++ueGrpIdx)
    {
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrms[ueGrpIdx];

        uint16_t nPrb    = drvdUeGrpPrms.nPrb;
        uint8_t nDataSym = drvdUeGrpPrms.nDataSym;

#ifdef DO_NOT_USE_HASH_TABLE
        // @todo: extend kernelSelectL1 to support a mode which only determines the kernel function
        cuphyPuschRxChEqLaunchCfg_t launchCfg;
        softDemapAfterDftKernelSelectL1(drvdUeGrpPrms.nRxAnt,
                                        drvdUeGrpPrms.nLayers,
                                        nDataSym,
                                        nPrb,
                                        nUeGrps,
                                        symbolBitmask,
                                        drvdUeGrpPrms.tInfoEqCoef.elemType,
                                        drvdUeGrpPrms.tInfoDataRx.elemType,
                                        drvdUeGrpPrms.tInfoLLR.elemType,
                                        launchCfg);

        // Check if the heterognous configuration already exists
        int32_t hetCfgIdx = 0;
        findKernelFunc(hetCfgs, launchCfg.kernelNodeParamsDriver.func, hetCfgIdx);

        // If a heterogenous configuration already exists then increment the # of UE groups for that config
        if(-1 != hetCfgIdx)
        {
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx];
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__);
                return CUPHY_STATUS_INTERNAL_ERROR;
            }

            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb             = nPrb;
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym;

            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

#ifdef ENABLE_DEBUG
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})\n", __FUNCTION__, ueGrpIdx, hetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers);
#endif
        }
        // New heterogenous configuration found
        else
        {
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS)
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__);
                return CUPHY_STATUS_INTERNAL_ERROR;
            }

            int32_t      newHetCfgIdx            = nHetCfgs++;
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx];
            hetCfg.func                          = launchCfg.kernelNodeParamsDriver.func;
            hetCfg.nMaxPrb                       = nPrb;
            hetCfg.nMaxDataSym                   = nDataSym;

            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

#ifdef ENABLE_DEBUG
            NVLOGI_FMT(NVLOG_PUSCH, "{}: UE group {} -> HetCfg {} (nUeGrps {} nPrb {} nMaxPrb {} nDataSym {} nMaxDataSym {} nRxAnt {} nLayers {})\n", __FUNCTION__, ueGrpIdx, newHetCfgIdx, hetCfg.nUeGrps, nPrb, hetCfg.nMaxPrb, nDataSym, hetCfg.nMaxDataSym, drvdUeGrpPrms.nRxAnt, drvdUeGrpPrms.nLayers);
#endif
        }
#else // using hash table
        // FixMe: it is assumed all UE groups use the same element type for tInfoEqCoef, tInfoDataRx, and tInfoLLR
        // therefor use of hash table here is trivial and a fixed hash key is used here
        int hashKey = 0;
        auto hashItr = m_chEqSoftDmpHashTable.find(hashKey);
        if ( hashItr == m_chEqSoftDmpHashTable.end() )
        {
            // New heterogenous configuration found
            cuphyPuschRxChEqLaunchCfg_t launchCfg;
            softDemapAfterDftKernelSelectL1(drvdUeGrpPrms.nRxAnt,
                                            drvdUeGrpPrms.nLayers,
                                            nDataSym,
                                            nPrb,
                                            nUeGrps,
                                            symbolBitmask,
                                            drvdUeGrpPrms.tInfoEqCoef.elemType,
                                            drvdUeGrpPrms.tInfoDataRx.elemType,
                                            drvdUeGrpPrms.tInfoLLR.elemType,
                                            launchCfg);
            if(nHetCfgs >= CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS)
            {
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported heterogneous configurations", __FUNCTION__);
               return CUPHY_STATUS_INTERNAL_ERROR;
            }

            int32_t      newHetCfgIdx            = nHetCfgs++;
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx];
            hetCfg.func                          = launchCfg.kernelNodeParamsDriver.func;
            hetCfg.nMaxPrb                       = nPrb;
            hetCfg.nMaxDataSym                   = nDataSym;

            dynDescrVecCpu[newHetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

            // update the hash table
            {
                //FixMe a custom allocator could be used to allow preallocation to avoid dyn mem alloc
                MemtraceDisableScope md;
                m_chEqSoftDmpHashTable[hashKey] = chEqHashVal(hetCfg.func, newHetCfgIdx); // key is constant
            }
        }
        else
        {
            // If a heterogenous configuration already exists then increment the # of UE groups for that config
            int32_t hetCfgIdx = hashItr->second.hetCfgIdx;
            puschRxChEqSoftDemapHetCfg_t& hetCfg = hetCfgs[hetCfgIdx];
            if(hetCfg.nUeGrps >= MAX_N_USER_GROUPS_SUPPORTED)
            {
               NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Exceeded limit on supported UE groups", __FUNCTION__);
               return CUPHY_STATUS_INTERNAL_ERROR;
            }

            if(nPrb > hetCfg.nMaxPrb) hetCfg.nMaxPrb             = nPrb;
            if(nDataSym > hetCfg.nMaxDataSym) hetCfg.nMaxDataSym = nDataSym;

            dynDescrVecCpu[hetCfgIdx].hetCfgUeGrpMap[hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;
        }
#endif //DO_NOT_USE_HASH_TABLE
    }
    return CUPHY_STATUS_SUCCESS;
} //puschRxChEq::batchEqSoftDemapAfterDft
//#endif

cuphyStatus_t puschRxChEq::setupSoftDemap(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsCpu,
                                          cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsGpu,
                                          uint16_t                           nUeGrps,
                                          uint16_t                           nMaxPrb,
                                          uint8_t                            enableCfoCorrection,
                                          uint8_t                            enablePuschTdi,
                                          uint8_t                            openRanFunctionalSplitOption,
                                          uint8_t                            kernelSelOption,
                                          uint16_t                           symbolBitmask,
                                          bool                               enableCpuToGpuDescrAsyncCpy,
                                          puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu,
                                          void*                              pDynDescrsGpu,
                                          cuphyPuschRxChEqLaunchCfgs_t*      pLaunchCfgs,
                                          cudaStream_t                       strm)
{
    if(!pDrvdUeGrpPrmsCpu || !pDrvdUeGrpPrmsGpu || !pDynDescrsGpu || !pLaunchCfgs) return CUPHY_STATUS_INVALID_ARGUMENT;

    if((symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Invalid symbolBitmask {}", __FUNCTION__, symbolBitmask);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    cuphyPuschRxChEqLaunchCfgs_t& launchCfgs = *pLaunchCfgs;
    cuphyStatus_t status = batchEqSoftDemap(pDrvdUeGrpPrmsCpu,
                                            nUeGrps,
                                            openRanFunctionalSplitOption,
                                            kernelSelOption,
                                            symbolBitmask,
                                            launchCfgs.nCfgs,
                                            dynDescrVecCpu);

    if(CUPHY_STATUS_SUCCESS != status)
    {
        return status;
    }

    puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecGpu = *(static_cast<puschRxChEqSoftDemapDynDescrVec_t*>(pDynDescrsGpu));
    for(uint32_t hetCfgIdx = 0; hetCfgIdx < launchCfgs.nCfgs; ++hetCfgIdx)
    {
        // Skip rest of the setup if there are no UE groups corresponding to hetCfg
        if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)
        {
          if(0 == m_softDemapHetCfgVec[0][hetCfgIdx].nUeGrps) continue;
        }
        else
        {
          if(0 == m_softDemapHetCfgVec[1][hetCfgIdx].nUeGrps) continue;
        }
        // Setup descriptor in CPU memory
        puschRxChEqSoftDemapDynDescr_t& dynDescr     = dynDescrVecCpu[hetCfgIdx];
        puschRxChEqSoftDemapHetCfg_t const& hetCfg   =  (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapHetCfgVec[0][hetCfgIdx]:m_softDemapHetCfgVec[1][hetCfgIdx];
        puschRxChEqSoftDemapKernelArgs_t& kernelArgs =  (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapKernelArgsArr[0][hetCfgIdx]:m_softDemapKernelArgsArr[1][hetCfgIdx];

        dynDescr.pDrvdUeGrpPrms = pDrvdUeGrpPrmsGpu;

        // Because the kernel is now grid constant, we do not need to copy the descriptor to GPU memory

        // Select kernel
        cuphyPuschRxChEqLaunchCfg_t& launchCfg = launchCfgs.cfgs[hetCfgIdx];

        int32_t ueGrpIdx = dynDescr.hetCfgUeGrpMap[0];
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrmsCpu[ueGrpIdx];
        softDemapKernelSelectL1(drvdUeGrpPrms.nRxAnt,
                                hetCfg.nMaxLayers,
                                hetCfg.nMaxDataSym,
                                hetCfg.nMaxPrb,
                                hetCfg.nUeGrps,
                                openRanFunctionalSplitOption,
                                kernelSelOption,
                                symbolBitmask,
                                drvdUeGrpPrms.tInfoEqCoef.elemType,
                                drvdUeGrpPrms.tInfoDataRx.elemType,
                                drvdUeGrpPrms.tInfoLLR.elemType,
                                launchCfg);

        if(hetCfg.func != launchCfg.kernelNodeParamsDriver.func)
        {
           NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Kernel function mismatch", __FUNCTION__);
           return CUPHY_STATUS_INTERNAL_ERROR;
        }

        kernelArgs.pDynDescr    = &dynDescrVecGpu[hetCfgIdx];
        launchCfg.kernelArgs[0] = &kernelArgs.pStatDescr;
        launchCfg.kernelArgs[1] = &dynDescr;

        launchCfg.kernelNodeParamsDriver.kernelParams = &(launchCfg.kernelArgs[0]);
    }
    return CUPHY_STATUS_SUCCESS;
} //setupSoftDemap

cuphyStatus_t puschRxChEq::setupSoftDemapIdft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsCpu,
                                              cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsGpu,
                                              uint16_t                           nUeGrps,
                                              uint16_t                           nMaxPrb,
                                              uint                               cudaDeviceArch,
                                              uint8_t                            enableCfoCorrection,
                                              uint8_t                            enablePuschTdi,
                                              uint16_t                           symbolBitmask,
                                              bool                               enableCpuToGpuDescrAsyncCpy,
                                              puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu,
                                              void*                              pDynDescrsGpu,
                                              cuphyPuschRxChEqLaunchCfgs_t*      pLaunchCfgs,
                                              cudaStream_t                       strm)
{
//#ifndef FAST_COMPILE
    if(!pDrvdUeGrpPrmsCpu || !pDrvdUeGrpPrmsGpu || !pDynDescrsGpu || !pLaunchCfgs) return CUPHY_STATUS_INVALID_ARGUMENT;

    if((symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Invalid symbolBitmask {}", __FUNCTION__, symbolBitmask);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    cuphyPuschRxChEqLaunchCfgs_t& launchCfgs = *pLaunchCfgs;
    cuphyStatus_t status = batchEqSoftDemapIdft(pDrvdUeGrpPrmsCpu,
                                                 nUeGrps,
                                                 symbolBitmask,
                                                 cudaDeviceArch,
                                                 launchCfgs.nCfgs,
                                                 dynDescrVecCpu);
    if(CUPHY_STATUS_SUCCESS != status)
    {
        return status;
    }

    puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecGpu = *(static_cast<puschRxChEqSoftDemapDynDescrVec_t*>(pDynDescrsGpu));
    for(uint32_t hetCfgIdx = 0; hetCfgIdx < launchCfgs.nCfgs; ++hetCfgIdx)
    {
        // Skip rest of the setup if there are no UE groups corresponding to hetCfg
        if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)
        {
            if(0 == m_softDemapIdftHetCfgVec[0][hetCfgIdx].nUeGrps) continue;
        }
        else
        {
            if(0 == m_softDemapIdftHetCfgVec[1][hetCfgIdx].nUeGrps) continue;
        }

        // Setup descriptor in CPU memory
        puschRxChEqSoftDemapDynDescr_t& dynDescr     = dynDescrVecCpu[hetCfgIdx];
        puschRxChEqSoftDemapHetCfg_t const& hetCfg   = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapIdftHetCfgVec[0][hetCfgIdx]:m_softDemapIdftHetCfgVec[1][hetCfgIdx];
        puschRxChEqSoftDemapIdftKernelArgs_t& kernelArgs = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapIdftKernelArgsArr[0][hetCfgIdx]:m_softDemapIdftKernelArgsArr[1][hetCfgIdx];

        dynDescr.pDrvdUeGrpPrms = pDrvdUeGrpPrmsGpu;

        // Optional descriptor copy to GPU memory
        if(enableCpuToGpuDescrAsyncCpy)
        {
            // Unchecked return value
            CUDA_CHECK(cudaMemcpyAsync(&dynDescrVecGpu[hetCfgIdx], &dynDescr, sizeof(puschRxChEqSoftDemapDynDescr_t), cudaMemcpyHostToDevice, strm));
        }

        // Select kernel
        cuphyPuschRxChEqLaunchCfg_t& launchCfg = launchCfgs.cfgs[hetCfgIdx];

        int32_t ueGrpIdx = dynDescr.hetCfgUeGrpMap[0];
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrmsCpu[ueGrpIdx];
        softDemapIdftKernelSelectL1(hetCfg.nMaxDataSym,
                                     hetCfg.nMaxPrb,
				                             hetCfg.nUeGrps,
                                     symbolBitmask,
                                     cudaDeviceArch,
			                               drvdUeGrpPrms.tInfoEqCoef.elemType,
				                             drvdUeGrpPrms.tInfoDataRx.elemType,
				                             drvdUeGrpPrms.tInfoLLR.elemType,
				                             launchCfg);

        if(hetCfg.func != launchCfg.kernelNodeParamsDriver.func)
        {
           NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Kernel function mismatch", __FUNCTION__);
           return CUPHY_STATUS_INTERNAL_ERROR;
        }

        kernelArgs.pDynDescr    = &dynDescrVecGpu[hetCfgIdx];
        launchCfg.kernelArgs[0] = &kernelArgs.pIdftStatDescr;;
        launchCfg.kernelArgs[1] = &kernelArgs.pDynDescr;

        launchCfg.kernelNodeParamsDriver.kernelParams = &(launchCfg.kernelArgs[0]);
    }
//#endif
    return CUPHY_STATUS_SUCCESS;
} //puschRxChEq::setupSoftDemapIdft

cuphyStatus_t puschRxChEq::setupSoftDemapAfterDft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsCpu,
                                          cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsGpu,
                                          uint16_t                           nUeGrps,
                                          uint16_t                           nMaxPrb,
                                          uint8_t                            enableCfoCorrection,
                                          uint8_t                            enablePuschTdi,
                                          uint16_t                           symbolBitmask,
                                          bool                               enableCpuToGpuDescrAsyncCpy,
                                          puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu,
                                          void*                              pDynDescrsGpu,
                                          cuphyPuschRxChEqLaunchCfgs_t*      pLaunchCfgs,
                                          cudaStream_t                       strm)
{
//#ifndef FAST_COMPILE
    if(!pDrvdUeGrpPrmsCpu || !pDrvdUeGrpPrmsGpu || !pDynDescrsGpu || !pLaunchCfgs) return CUPHY_STATUS_INVALID_ARGUMENT;

    if((symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK)&&(symbolBitmask!=CUPHY_PUSCH_RX_SOFT_DEMAPPER_EARLY_HARQ_SYMBOL_BITMASK_MMIMO_EXTRA_DMRS))
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Invalid symbolBitmask {}", __FUNCTION__, symbolBitmask);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    cuphyPuschRxChEqLaunchCfgs_t& launchCfgs = *pLaunchCfgs;
    cuphyStatus_t status = batchEqSoftDemapAfterDft(pDrvdUeGrpPrmsCpu,
                                                    nUeGrps,
                                                    symbolBitmask,
                                                    launchCfgs.nCfgs,
                                                    dynDescrVecCpu);

    if(CUPHY_STATUS_SUCCESS != status)
    {
        return status;
    }

    puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecGpu = *(static_cast<puschRxChEqSoftDemapDynDescrVec_t*>(pDynDescrsGpu));
    for(uint32_t hetCfgIdx = 0; hetCfgIdx < launchCfgs.nCfgs; ++hetCfgIdx)
    {
        // Skip rest of the setup if there are no UE groups corresponding to hetCfg
        if(symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK)
        {
            if(0 == m_softDemapAfterDftHetCfgVec[0][hetCfgIdx].nUeGrps) continue;
        }
        else
        {
            if(0 == m_softDemapAfterDftHetCfgVec[1][hetCfgIdx].nUeGrps) continue;
        }

        // Setup descriptor in CPU memory
        puschRxChEqSoftDemapDynDescr_t& dynDescr     = dynDescrVecCpu[hetCfgIdx];
        puschRxChEqSoftDemapHetCfg_t const& hetCfg   = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapAfterDftHetCfgVec[0][hetCfgIdx]:m_softDemapAfterDftHetCfgVec[1][hetCfgIdx];
        puschRxChEqSoftDemapKernelArgs_t& kernelArgs = (symbolBitmask==CUPHY_PUSCH_RX_SOFT_DEMAPPER_FULL_SLOT_SYMBOL_BITMASK) ? m_softDemapAfterDftKernelArgsArr[0][hetCfgIdx]:m_softDemapAfterDftKernelArgsArr[1][hetCfgIdx];

        dynDescr.pDrvdUeGrpPrms = pDrvdUeGrpPrmsGpu;

        // Optional descriptor copy to GPU memory
        if(enableCpuToGpuDescrAsyncCpy)
        {
            // Unchecked return value
            CUDA_CHECK(cudaMemcpyAsync(&dynDescrVecGpu[hetCfgIdx], &dynDescr, sizeof(puschRxChEqSoftDemapDynDescr_t), cudaMemcpyHostToDevice, strm));
        }

        // Select kernel
        cuphyPuschRxChEqLaunchCfg_t& launchCfg = launchCfgs.cfgs[hetCfgIdx];

        int32_t ueGrpIdx = dynDescr.hetCfgUeGrpMap[0];
        cuphyPuschRxUeGrpPrms_t const& drvdUeGrpPrms = pDrvdUeGrpPrmsCpu[ueGrpIdx];
        softDemapAfterDftKernelSelectL1(drvdUeGrpPrms.nRxAnt,
                                        drvdUeGrpPrms.nLayers,
                                        hetCfg.nMaxDataSym,
                                        hetCfg.nMaxPrb,
                                        hetCfg.nUeGrps,
                                        symbolBitmask,
                                        drvdUeGrpPrms.tInfoEqCoef.elemType,
                                        drvdUeGrpPrms.tInfoDataRx.elemType,
                                        drvdUeGrpPrms.tInfoLLR.elemType,
                                        launchCfg);

        if(hetCfg.func != launchCfg.kernelNodeParamsDriver.func)
        {
           NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Kernel function mismatch", __FUNCTION__);
           return CUPHY_STATUS_INTERNAL_ERROR;
        }

        kernelArgs.pDynDescr    = &dynDescrVecGpu[hetCfgIdx];
        launchCfg.kernelArgs[0] = &kernelArgs.pStatDescr;
        launchCfg.kernelArgs[1] = &kernelArgs.pDynDescr;

        launchCfg.kernelNodeParamsDriver.kernelParams = &(launchCfg.kernelArgs[0]);
    }
//#endif
    return CUPHY_STATUS_SUCCESS;
} //puschRxChEq::setupSoftDemapAfterDft




} // namespace channel_eq
