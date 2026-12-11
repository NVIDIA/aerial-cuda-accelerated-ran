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

#include <algorithm>
#include <cooperative_groups.h>
#include "bfc.hpp"
#include "cuphy_complex_ops.cuh"
#include "cuphy.hpp"
#include "type_convert.hpp"
#include "bfw_blockFP.cuh"
#include <cassert>
#include <vector>

using namespace cooperative_groups;

namespace bfw_coefComp
{
// #define ENABLE_DEBUG

/*VCAST_DONT_INSTRUMENT_START*/

// Import types from cuphy_cmplx (explicit declarations to avoid ambiguity)
using cuphy_cmplx::tensor_ref;
using cuphy_cmplx::block_1D;
using cuphy_cmplx::block_2D;
using cuphy_cmplx::block_3D;

// Import functions and operators from cuphy_cmplx
using namespace cuphy_cmplx;

/*VCAST_DONT_INSTRUMENT_START*/
template <uint32_t THRD_GRP_SIZE>
__device__ __forceinline__
    __half2
    thrdGrpAllReduceSum(thread_block_tile<THRD_GRP_SIZE> const& thisThrdGrp, __half2 const& val)
{
    uint32_t thrdGrpSize = thisThrdGrp.size();
    __half2  sum         = val;
    for(int32_t i = thrdGrpSize / 2; i > 0; i /= 2)
    {
        sum.x += __float2half(thisThrdGrp.shfl_xor(sum.x, i));
        sum.y += __float2half(thisThrdGrp.shfl_xor(sum.y, i));
    }
    thisThrdGrp.sync();
    return sum;
}
/*VCAST_DONT_INSTRUMENT_END*/

template <uint32_t THRD_GRP_SIZE>
__device__ __forceinline__
    cuComplex
    thrdGrpAllReduceSum(thread_block_tile<THRD_GRP_SIZE> const& thisThrdGrp, cuComplex const& val)
{
    uint32_t  thrdGrpSize = thisThrdGrp.size();
    cuComplex sum         = val;
    for(int32_t i = thrdGrpSize / 2; i > 0; i /= 2)
    {
        sum.x += thisThrdGrp.shfl_xor(cuReal(sum), i);
        sum.y += thisThrdGrp.shfl_xor(cuImag(sum), i);
    }
    thisThrdGrp.sync();
    return sum;
}

/*VCAST_DONT_INSTRUMENT_START*/
template <uint32_t THRD_GRP_SIZE>
__device__ __forceinline__ __half
thrdGrpAllReduceSum(thread_block_tile<THRD_GRP_SIZE> const& thisThrdGrp, __half const& val)
{
    uint32_t thrdGrpSize = thisThrdGrp.size();
    __half   sum         = val;
    for(int32_t i = thrdGrpSize / 2; i > 0; i /= 2)
    {
        sum += __float2half(thisThrdGrp.shfl_xor(sum, i));
    }
    thisThrdGrp.sync();
    return sum;
}
/*VCAST_DONT_INSTRUMENT_END*/

template <uint32_t THRD_GRP_SIZE>
__device__ __forceinline__ float
thrdGrpAllReduceSum(thread_block_tile<THRD_GRP_SIZE> const& thisThrdGrp, float const& val)
{
    uint32_t thrdGrpSize = thisThrdGrp.size();
    float    sum         = val;
    for(int32_t i = thrdGrpSize / 2; i > 0; i /= 2)
    {
        sum += thisThrdGrp.shfl_xor(sum, i);
    }
    thisThrdGrp.sync();
    return sum;
}

// Inplace LU factorization of Matrix A - Iterative version (submatrix updates done one row at a time)
// Iterative version maybe used if the thread block size is around the length of a row (i.e. N_COLS_MAT) of
// the augmented matrix
template <typename TCompute,
          uint32_t N_ROWS_MAT,
          uint32_t N_COLS_MAT,
	  uint32_t NLE >
__device__ __forceinline__ void luFactorizeIter(thread_block const&                                                                  thisThrdBlk,
                                                block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_MAT + NLE, N_COLS_MAT>& matA)
{
    typedef typename complex_from_scalar<TCompute>::type TComplexCompute;

    constexpr uint32_t N_OUTER_ITER = (N_ROWS_MAT > 1) ? (N_ROWS_MAT - 1) : 1;    
    const uint32_t THRD_ABS_IDX = thisThrdBlk.thread_rank();

    // Iterate row by row of A applying Gaussian elimination. In each iteration Gaussian elimination
    // annihilates all elements of a column below main diagonal of G. In iteration k annihilate elements
    // G(k+1:n, k ). At the end of all iterations G is transformed to U
    // While transforming G to U, applying Gaussian elimination to other columns of A i.e. matrices I and M
    // produces matrices Linv and F respetively which can then be used to compute Ree and C via back
    // substitution
#pragma unroll
    for(uint32_t k = 0; k < N_OUTER_ITER; ++k)
    {
        // Gaussian elimination on submatrix A(k,k), since we know that A(k+1:n,k) will be annihilated we directly
        // proceed to applying Gaussian elimination on submatrix A(k+1:n,k+1:n)

        // Complex multiplication by inverse of real number is cheaper instead of complex division
        // @todo: add a safety check on Akk to avoid divide by zero
        TCompute minus_one_over_Akk = cuGet<TCompute>(0);
        // Threads beyond the augmented-matrix columns only participate in block barriers.
        if(THRD_ABS_IDX < N_COLS_MAT)
        {
            minus_one_over_Akk = cuGet<TCompute>(-1) / cuReal(matA(k, k));
        }

#ifdef ENABLE_DEBUG
        printf("Iteration: %d, A[%d][%d] = %f+j%f, inv = %f---------------\n", k, k, k, matA(k, k).x, matA(k, k).y, minus_one_over_Akk);
#endif

#pragma unroll
        for(uint32_t i = k + 1; i < N_ROWS_MAT; ++i)
        {
            // Perform Gaussian elimination:
            // linear combination of row k and row i starting from column element k+1:N_COLS_A
            if((THRD_ABS_IDX > k) && (THRD_ABS_IDX < N_COLS_MAT))
            {
	        // Compute multipliers needed for Gaussian elimination.
#ifdef ENABLE_DEBUG
                printf("Before storing multiplier: A[%d][%d] = %f+j%f\n", i, k, matA(i, k).x, matA(i, k).y);
#endif
                // All participating threads compute multiplier Aik
                TComplexCompute Aik = matA(i, k) * minus_one_over_Akk;

#ifdef ENABLE_DEBUG
                printf("After storing multiplier: A[%d][%d] = %f+j%f\n", i, k, Aik.x, Aik.y);
#endif
                matA(i, THRD_ABS_IDX) = cuCma(Aik, matA(k, THRD_ABS_IDX), matA(i, THRD_ABS_IDX));

#ifdef ENABLE_DEBUG
                printf("A[%d][%d] = %f+j%f\n", i, THRD_ABS_IDX, matA(i, THRD_ABS_IDX).x, matA(i, THRD_ABS_IDX).y);
#endif
            }

        }

        // Wait for the entire submatrix update
        __syncthreads();
    }
}


/* New Beamforming API -------------------------------------------------------------------------------------------------------------- */

template <typename TStorageIn,
          typename TCompute,
          uint32_t N_ROWS_H_MAT,
          uint32_t N_COLS_H_MAT,
	  uint32_t NLE >
__device__ __forceinline__ void srsChEstLoadRowMjr(thread_block const&                  thisThrdBlk,
                                                   uint32_t                             iPrbGrp,
                                                   bfwCoefCompKernelBfLayerPrm_t const* pBfLayerPrm,
                                                   block_2D<typename complex_from_scalar<TCompute>::type*, N_ROWS_H_MAT+NLE, N_COLS_H_MAT>& shSrsChEst)
{
    typedef typename complex_from_scalar<TStorageIn>::type TComplexStorageIn;
    typedef typename complex_from_scalar<TCompute>::type   TComplexCompute;

    const uint32_t     N_THRDS                 = thisThrdBlk.size();
    const uint32_t     THRD_IDX                = thisThrdBlk.thread_rank();
    constexpr uint32_t N_MAT_ELEMS_TO_RD       = N_ROWS_H_MAT * N_COLS_H_MAT;
    constexpr uint16_t MAX_PRB_GRP_IDX         = CUPHY_BFW_N_MAX_PRB_GRPS - 1; // Largest PRB Group Index
    const uint32_t     N_MAT_ELEMS_RD_PER_ITER = (N_MAT_ELEMS_TO_RD > N_THRDS) ? N_THRDS : N_MAT_ELEMS_TO_RD;
    const uint32_t     N_ITER_TO_RD_MAT        = div_round_up(N_MAT_ELEMS_TO_RD, N_MAT_ELEMS_RD_PER_ITER);

    for(uint32_t i = 0; i < N_ITER_TO_RD_MAT; ++i)
    {
        uint32_t matElemIdx = ((i * N_MAT_ELEMS_RD_PER_ITER) + THRD_IDX);
        uint32_t iCol       = matElemIdx % N_COLS_H_MAT;
        uint32_t iRow       = matElemIdx / N_COLS_H_MAT;
        // Not all threads may participate in the last iteration
        if(matElemIdx < N_MAT_ELEMS_TO_RD)
        {
            bfwCoefCompKernelBfLayerPrm_t const& bfLayerPrm = pBfLayerPrm[iRow];
            uint32_t iSrcPrbGrp = bfLayerPrm.startPrbGrpOffset + bfLayerPrm.prbGrpStride * iPrbGrp;
            uint8_t iSrcRow     = bfLayerPrm.ueLayerIdx;

            // Gather SRS channel estimates from different layers of potentially different UEs
            tensor_ref<const TComplexStorageIn> tSrsChEst(bfLayerPrm.tInfoSrsChEst.pAddr, bfLayerPrm.tInfoSrsChEst.strides); // (N_PRB_GRP, N_GNB_ANTS, N_LAYERS)
            
            // Clamp srsPrgIdx to valid range and compute iSrcPrbGrp
            const uint16_t srsPrgIdx     = iSrcPrbGrp + bfLayerPrm.chEstInfoStartPrbGrp;
            const uint16_t startValidPrg = bfLayerPrm.startValidPrg;
            const uint16_t endValidPrg   = startValidPrg + bfLayerPrm.nValidPrg - 1;
            iSrcPrbGrp = max(startValidPrg, min(srsPrgIdx, endValidPrg)) - bfLayerPrm.chEstInfoStartPrbGrp;

            // The last PRB group will not be populated with group size of 2 since SRS will not occupy 
            // the final odd PRB so we copy the previous channel estimate
            // Use __ldg() for read-only cached access (texture cache path) - better for scattered reads
            const TComplexStorageIn* srcPtr = &tSrsChEst(iSrcPrbGrp-(iSrcPrbGrp==MAX_PRB_GRP_IDX), iCol, iSrcRow);
            shSrsChEst(iRow, iCol) = type_convert<TComplexCompute>(__ldg(srcPtr));

#ifdef ENABLE_DEBUG
            printf("Mat[%d][%d][%d] = %f+j%f\n", iPrbGrp, iRow, iCol, shSrsChEst(iRow, iCol).x, shSrsChEst(iRow, iCol).y);
#endif
        }
    }
}

// BeamFormingWeight (BFW) coefficient computation kernel
// {N_LAYERS, N_BS_ANTS} = {16,64}
// Inputs and outputs assumed to be column major
// dimBlock: (N_THREADS_PER_WARP, N_LAYERS)
// dimGrid : (Nprb)
template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS, // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS,  // # of layers (# of cols in H matrix)
          uint32_t N_THRD_GRPS_PER_THRD_BLK,
          uint32_t N_THRDS_PER_GRP>
__global__ void //__launch_bounds__(N_THRDS_PER_GRP * N_THRD_GRPS_PER_THRD_BLK, 2048 / (N_THRDS_PER_GRP * N_THRD_GRPS_PER_THRD_BLK))
bfwMmseCoefCompKernel_v1(bfwCoefCompStatDescr_t* pStatDescr, bfwCoefCompDynDescr_t* pDynDescr)
{
    //--------------------------------------------------------------------------------------------------------
    // Setup local parameters based on descriptor
    bfwCoefCompStatDescr_t& statDescr = *(pStatDescr);

    // Early exit check
    // The grid is sized to process the max # of PRBs in a given heterogenous config. Exit if the PRB to be
    // processed by this thread block does not exist in the UE group
    // PRB index processed by this thread
    const uint32_t PRB_GRP_IDX = blockIdx.x;
    const uint32_t UE_GRP_IDX  = statDescr.pHetCfgUeGrpMap[pDynDescr->hetCfgIdx][blockIdx.y];

    bfwCoefCompKernelUeGrpPrm_t& ueGrpPrms = statDescr.pKernelUeGrpPrms[UE_GRP_IDX];
    bfwCoefCompKernelBfLayerPrm_t* pBfLayerPrms = ueGrpPrms.pBfLayerPrmGpu;
    
    uint8_t bfwPowerNormAlg_selector = statDescr.bfwPowerNormAlg_selector;
    //printf("bfwPowerNormAlg_selector=%d\n", bfwPowerNormAlg_selector);

    const uint16_t nPrbGrp = ueGrpPrms.nPrbGrp;
    if(PRB_GRP_IDX >= nPrbGrp) return;

    // The shared memory data is stored column-major where the number of rows is N_LAYERS.  The column stride
    // had been N_LAYERS+1, likely to minimize shared memory bank conflicts.  However, for the case of
    // N_LAYERS == 15, the shared memory bank conflict was not avoided at all.
    // To remedy this a constant NLE is created, which is 1 when N_LAYERS is even.  This is then
    // used to pad the columns of shared memory matrix data, such that all strides are odd, and shared memory
    // bank conflicts are always avoided.
    // NLE = short for N_Layers is Even.
    constexpr uint32_t NLE = (N_LAYERS%2) ? 0 : 1;

    //--------------------------------------------------------------------------------------------------------
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    TCompute lambda = statDescr.lambda;

    // H is channel matrix
    // G is the enhanced Gram matrix
    // A is the augmented matrix, A = [ G | I | H ]

    //--------------------------------------------------------------------------------------------------------
    // Dimensions

    // H  : Channel matrix
    constexpr uint32_t N_ROWS_H = N_LAYERS;
    constexpr uint32_t N_COLS_H = N_BS_ANTS;

    // R  : Diagonal matrix (lambda) with per layer regularization coefficients
    constexpr uint32_t N_ROWS_R = N_LAYERS;
    // constexpr uint32_t N_COLS_R = N_LAYERS;

    // G  : Enhanced Gram matrix, G = H*H' + R
    constexpr uint32_t N_ROWS_G = N_LAYERS;
    constexpr uint32_t N_COLS_G = N_LAYERS;

    // I  : Identity matrix
    constexpr uint32_t N_ROWS_I = N_LAYERS;
    constexpr uint32_t N_COLS_I = N_LAYERS;

    // Linv: inverse lower trianuglar matrix in LU factorization
    constexpr uint32_t N_ROWS_LINV = N_LAYERS;

    // U  : Upper triangular matrix
    constexpr uint32_t N_COLS_U = N_COLS_G;

    // C  : MMSE coefficient matrix, C = H'*Ginv = H'*inv(H*H' + D)
    constexpr uint32_t N_ROWS_C = N_COLS_H;
    constexpr uint32_t N_COLS_C = N_COLS_G;

    // A  : Augmented result matrix, A = [ G | I | H ] -> [ U | Linv | F ]
    constexpr uint32_t N_ROWS_A = N_ROWS_G;
    constexpr uint32_t N_COLS_A = N_COLS_G + N_COLS_I + N_COLS_H;

    static_assert((N_THRDS_PER_GRP <= N_THREADS_PER_WARP), "Using co-operative groups");
    static_assert((0 == N_BS_ANTS % N_THRDS_PER_GRP) && (N_BS_ANTS >= N_THRDS_PER_GRP), "Expect BS antenna to be a multiple of thread group size");
    static_assert(N_THRDS_PER_GRP >= N_LAYERS, "number of threads per group must be more than number of layers");

    thread_block const& thisThrdBlk = this_thread_block();

    // Co-operative thread groups used in computation of inner products
    thread_block_tile<N_THRDS_PER_GRP> const& thrdGrp = tiled_partition<N_THRDS_PER_GRP>(thisThrdBlk);

    // G is Hermitian symmetric i.e. only the upper or lower diagonal elements need to be computed
    constexpr uint32_t N_TRI_ELEMS_G = N_ROWS_G * (N_ROWS_G + 1) / 2;

    // Iterations to compute one element of G. Each thread group computes the inner product needed to produce
    // one element of G
    constexpr uint32_t N_INNER_ITER_TO_COMP_G_ELEM = div_round_up_cexp(N_COLS_H, N_THRDS_PER_GRP);

    // Each thread group computes one element of G per outer loop iteration
    constexpr uint32_t N_OUTER_ITER_TO_COMP_G = div_round_up_cexp(N_TRI_ELEMS_G, N_THRD_GRPS_PER_THRD_BLK);

    //--------------------------------------------------------------------------------------------------------
    // Compute indices used for element access
    const uint32_t THRD_IDX     = threadIdx.x; // thrdGrp.thread_rank()
    const uint32_t THRD_GRP_IDX = threadIdx.y;
    const uint32_t THRD_ABS_IDX = (threadIdx.y * blockDim.x) + threadIdx.x;

    const uint32_t PRB_IDX = blockIdx.x;

    const uint32_t ROW_IDX_R = THRD_ABS_IDX % N_ROWS_R;

    const uint32_t ROW_IDX_I = THRD_ABS_IDX % N_ROWS_I;
    const uint32_t COL_IDX_I = THRD_ABS_IDX / N_ROWS_I;

    //--------------------------------------------------------------------------------------------------------
    // Shared memory allocation (all dynamic to avoid per-instantiation static memory bloat)
    // H[N_TONES_PER_ITER*N_INST]

    // Shared memory contents as processing progresses:
    // A = [ G | I | H ] -> [ U | Linv | F ]

    constexpr uint32_t N_SMEM_R_ELEMS = N_ROWS_R;
    constexpr uint32_t N_SMEM_A_ELEMS = (N_ROWS_A + 1) * N_COLS_A; // (N_ROWS_A + 1) for SMEM padding to avoid bank conflicts
    constexpr uint32_t N_SMEM_C_ELEMS = (N_ROWS_C + 1) * N_COLS_C; // (N_ROWS_C + 1) for SMEM padding to avoid bank conflicts

    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    // Dynamic shared memory layout:
    // [smemBlkA: N_SMEM_A_ELEMS * TComplexCompute]
    // [smemBlkC: N_SMEM_C_ELEMS * TComplexCompute]
    // [smemBlkR: N_SMEM_R_ELEMS * TCompute]
    // [layerScalingFactors: N_SMEM_R_ELEMS * TCompute]
    // [antEnergies: N_ROWS_C * TCompute]
    // [shCFrobeniusNorm: 1 * TCompute]
    extern __shared__ char sharedMemory[];

    // Compute offsets with proper alignment (TComplexCompute is 8 bytes for float2)
    constexpr size_t OFFSET_A = 0;
    constexpr size_t OFFSET_C = OFFSET_A + N_SMEM_A_ELEMS * sizeof(TComplexCompute);
    constexpr size_t OFFSET_R = OFFSET_C + N_SMEM_C_ELEMS * sizeof(TComplexCompute);
    constexpr size_t OFFSET_LAYER_SCALING = OFFSET_R + N_SMEM_R_ELEMS * sizeof(TCompute);
    constexpr size_t OFFSET_ANT_ENERGIES = OFFSET_LAYER_SCALING + N_SMEM_R_ELEMS * sizeof(TCompute);
    constexpr size_t OFFSET_FROBENIUS = OFFSET_ANT_ENERGIES + N_ROWS_C * sizeof(TCompute);

    TComplexCompute* smemBlkA = reinterpret_cast<TComplexCompute*>(sharedMemory + OFFSET_A);
    TComplexCompute* smemBlkC = reinterpret_cast<TComplexCompute*>(sharedMemory + OFFSET_C);
    TCompute* smemBlkR = reinterpret_cast<TCompute*>(sharedMemory + OFFSET_R);
    TCompute* layerScalingFactors = reinterpret_cast<TCompute*>(sharedMemory + OFFSET_LAYER_SCALING);
    TCompute* antEnergies = reinterpret_cast<TCompute*>(sharedMemory + OFFSET_ANT_ENERGIES);
    TCompute& shCFrobeniusNorm = *reinterpret_cast<TCompute*>(sharedMemory + OFFSET_FROBENIUS);

    constexpr uint32_t            SMEM_START_OFFSET_R = 0;
    block_1D<TCompute*, N_ROWS_R> shR(&smemBlkR[SMEM_START_OFFSET_R]);

    constexpr uint32_t                                 SMEM_START_OFFSET_A = 0;
    block_2D<TComplexCompute*, N_ROWS_A + NLE, N_COLS_A> shA(&smemBlkA[SMEM_START_OFFSET_A]);

    // SMEM overlay: A with [ G | I | H ]
    const uint32_t                                     SMEM_START_OFFSET_G = SMEM_START_OFFSET_A;
    block_2D<TComplexCompute*, N_ROWS_G + NLE, N_COLS_G> shG(&smemBlkA[SMEM_START_OFFSET_G]);

    const uint32_t                                     SMEM_START_OFFSET_I = SMEM_START_OFFSET_G + shG.num_elem();
    block_2D<TComplexCompute*, N_ROWS_I + NLE, N_COLS_I> shI(&smemBlkA[SMEM_START_OFFSET_I]);

    const uint32_t                                     SMEM_START_OFFSET_H = SMEM_START_OFFSET_I + shI.num_elem();
    block_2D<TComplexCompute*, N_ROWS_H + NLE, N_COLS_H> shH(&smemBlkA[SMEM_START_OFFSET_H]);

    const uint32_t                                     SMEM_START_OFFSET_C = 0;
    block_2D<TComplexCompute*, N_ROWS_C + 1, N_COLS_C> shC(&smemBlkC[SMEM_START_OFFSET_C]);

    // SMEM overlay:
    // After LU - U replaces G, Linv replaces I and F replaces H
    auto& shU    = shG;
    auto& shLinv = shI;
    auto& shF    = shH;

    // Dinv overlays with R
    auto& shDinv = shR;

    //--------------------------------------------------------------------------------------------------------
    // Stage1: Load inputs

#ifdef ENABLE_DEBUG
    if(0 != blockIdx.x) return;
#endif

    srsChEstLoadRowMjr<TStorageIn, TCompute, N_ROWS_H, N_COLS_H, NLE>(thisThrdBlk, PRB_IDX, pBfLayerPrms, shH);

    if(THRD_ABS_IDX < N_ROWS_R)
    {
        shR(ROW_IDX_R) = lambda;
        layerScalingFactors[ROW_IDX_R] = cuGet<TCompute>(0);
    }
    
    if(THRD_ABS_IDX < N_ROWS_C)
    {
        antEnergies[THRD_ABS_IDX] = cuGet<TCompute>(0);
    }

    // Wait for loads to complete. Thread(s) processing an entry of H may not be the same ones loading it
    thisThrdBlk.sync();

#ifdef ENABLE_DEBUG
    // H
    for(uint32_t i = 0; i < N_ROWS_H; ++i)
    {
        if(THRD_ABS_IDX < N_COLS_H)
            tDbg(i, THRD_ABS_IDX, PRB_IDX) = type_convert<TComplexStorageOut>(shH(i, THRD_ABS_IDX));
    }
#endif

    //---------------------------------------------------------------------------------------------------
    // Stage1: Compute the enhanced Gram matrix: G = (H*H' + R),  G - N_LAYERS x N_LAYERS

    if ( N_LAYERS < 4 ) {

        // For the case of N_LAYERS < 4, where the max number of independent elements of G is 6, it makes sense to use
        // warp-reductions to compute the elements of G.  These involve synchronizations at every step of the
        // reduction, but there are not enough elements of G to parallelize over otherwise.
        
        // Note that the parallel reduction naturally preserves the accuracy of the sum relatively well.
        
        uint32_t matGRowEndMrkr = N_COLS_G;
        uint32_t iGRow          = 0;
        uint32_t iGCol          = 0;
        uint32_t iGIdx          = 0;
        
        for(uint32_t i = 0; i < N_OUTER_ITER_TO_COMP_G; ++i)
        {
            // linear index, each thread group computes one element of G per outer loop iteration
            iGIdx = (i * N_THRD_GRPS_PER_THRD_BLK) + THRD_GRP_IDX;
            
            if(iGIdx >= N_TRI_ELEMS_G) break;
            
            // Since G is Hermitian, its sufficient if only the upper (or lower) triangular elements of G are computed.
            // Convert linear index to row and column indices of the upper triangular elements of matrix G
            while((iGIdx + iGRow) >= matGRowEndMrkr)
            {
             	matGRowEndMrkr += (N_COLS_G - iGRow);
                ++iGRow;
            }
            iGCol = N_COLS_G - (matGRowEndMrkr - iGIdx) + iGRow;

            // Compute G(iGRow,iGCol) via N_BS_ANTS x N_BS_ANTS inner product
            TComplexCompute G = cuGet<TComplexCompute>(0);
            for(uint32_t j = 0; j < N_INNER_ITER_TO_COMP_G_ELEM; ++j)
            {
             	uint32_t        iElem = (j * N_THRDS_PER_GRP) + THRD_IDX;
                TComplexCompute prod  = cuCmul(shH(iGRow, iElem), cuConj(shH(iGCol, iElem)));
                G += thrdGrpAllReduceSum<N_THRDS_PER_GRP>(thrdGrp, prod);
            }

            if(0 == THRD_IDX)
            {
                if(iGRow != iGCol)
                {
                    shG(iGCol, iGRow) = cuConj(G);
                }
                else
                {
                    G.x += shR(iGRow);
                }
                shG(iGRow, iGCol) = G;
#ifdef ENABLE_DEBUG                
                printf("G[%d][%d] = %f+j%f, linIdx %d, threadIdx (%d,%d), blockIdx.x %d, matGRowEndMrkr %d\n", iGRow, iGCol, cuReal(G), cuImag(G), iGIdx, threadIdx.x, threadIdx.y, blockIdx.x, matGRowEndMrkr);
#endif                
            }
        }
        
    }
    else {

        // Single-pass Gram matrix computation: each thread computes one full element of G.
        // For small N_BS_ANTS (e.g., <= 64), the inner product over K=N_BS_ANTS provides
        // sufficient work per thread for latency hiding, eliminating the need for batching,
        // atomicAdds, and extra barriers.

        TComplexCompute g;
        
        // Lower triangular element count (including diagonal)
        constexpr uint32_t HALF_G_ELEMS = (N_LAYERS*N_LAYERS + N_LAYERS)/2;

        // Each thread maps to one element of G; only first HALF_G_ELEMS threads participate
        const uint32_t i = THRD_ABS_IDX;
        const bool participates = (i < HALF_G_ELEMS);

        // Compute (irow, icol) from linear index i
        // For lower triangular: i = irow*(irow+1)/2 + icol, solve for irow, icol
        uint32_t irow = 0, icol = 0;
        if (participates) {
            irow = (uint32_t)((sqrtf(1.0f + 8.0f*i) - 1.0f) * 0.5f);
            icol = i - (irow*irow + irow)/2;
        }

        // Single-pass: each thread computes full k=0..N_BS_ANTS inner product
        g = cuGet<TComplexCompute>(0);
        if (participates) {
            for (int k = 0; k < N_BS_ANTS; ++k) {
                g = cuCma(shH(irow,k), cuConj(shH(icol,k)), g);
            }
            
            // Direct store - no atomics needed since each element has exactly one writer
            // For diagonal, imaginary part is mathematically zero (Hermitian property)
            shG(irow, icol) = g;
        }

        // Sync before upper triangular mirror and diagonal update
        thisThrdBlk.sync();

        // Mirror to upper triangular and add regularization to diagonal
        if (participates) {
            if (irow != icol) {
                shG(icol, irow) = cuConj(g);
            } else {
                g.x += shR(irow);
                shG(irow, icol) = g;
            }
        }

    }

    if(COL_IDX_I < N_COLS_I)
    {
        shI(ROW_IDX_I, COL_IDX_I) =
            (ROW_IDX_I != COL_IDX_I) ? cuGet<TComplexCompute>(0) : cuGet<TComplexCompute>(1);
    }

    // Wait for G matrix compute and I matrix init to complete
    thisThrdBlk.sync();

#ifdef ENABLE_DEBUG
    // A0
    for(uint32_t i = 0; i < N_ROWS_A; ++i)
    {
        if(THRD_ABS_IDX < N_COLS_A)
            tDbg(i, THRD_ABS_IDX, PRB_IDX) = type_convert<TComplexStorageOut>(shA(i, THRD_ABS_IDX));
    }
#endif

    //---------------------------------------------------------------------------------------------------
    // Stage2: Perform joint LU factorization
    // A = [ G | I | H ] -> [ U | Linv | F ]
    // where U = L\G, Linv = L\I, F = L\H

    // bfwMmseCoefCompKernel_v1: 
    // For Large layer count (e.g. 8, 16) thread block size >> # of columns of augmented matrix
    // (i.e. (N_THRDS_PER_GRP * N_LAYERS) >> (2*N_LAYERS + N_BS_ANTS)). Thus use parallel version of the
    // factorization algorithm to cut down iteration count and increase active threads during sub-matrix
    // updates
    // For small layer counts (e.g. 2, 4) thread block size >= # of columns of augmented matrix. Use iterative
    // version since the iteration count = N_ROWS_A = N_LAYERS is expected to be small and thread block size is 
    // not large relative to N_COLS_A


    /*

      Experimentation showed the luFactorizeParallel to never outperform luFactorizeIter.
      This had a big impact on performance.

    ((2 != N_LAYERS) && (4 != N_LAYERS)) ? luFactorizeParallel_v1<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA) : 
                                           luFactorizeIter<TCompute, N_ROWS_A, N_COLS_A>(thisThrdBlk, shA);
    */
    
    luFactorizeIter<TCompute, N_ROWS_A, N_COLS_A, NLE>(thisThrdBlk, shA);

#ifdef ENABLE_DEBUG
    // A1
    for(uint32_t i = 0; i < N_ROWS_A; ++i)
    {
        if(THRD_ABS_IDX < N_COLS_A)
            tDbg(i, THRD_ABS_IDX, PRB_IDX) = type_convert<TComplexStorageOut>(shA(i, THRD_ABS_IDX));
    }
#endif

    //---------------------------------------------------------------------------------------------------
    // Stage3: Multiply C = F'*(inv(D)*inv(L)), where D = I*(diag(U)), G - N_BS_ANTS x N_LAYERS


    // Compute inv(D)
    // Investigated applying shDiv to shLinv here vs. in the inv(D)*inv(L) loop.  Not exactly clear why, but his is faster.
    if(THRD_ABS_IDX < N_COLS_U)
    {
        shDinv(THRD_ABS_IDX) = cuGet<TCompute>(1) / cuReal(shU(THRD_ABS_IDX, THRD_ABS_IDX));
    }

    // Initialize matrix C Frobenius norm. Use a thread which was not used in above
    if(N_COLS_U == THRD_ABS_IDX)
    {
        shCFrobeniusNorm = cuGet<TCompute>(0);
    }
    
    thisThrdBlk.sync();

    TCompute absCSqr = cuGet<TCompute>(0);
    constexpr bool IS_64X8_4WARP = (N_ROWS_C == 64) && (N_COLS_C == 8) &&
                                    (N_THRDS_PER_GRP * N_THRD_GRPS_PER_THRD_BLK == 128);
      
    // the previous implementation of inv(D)*inv(L) unnecessarily repeated computations when gridDim.x was odd.
    // so this removes all of the inner and outer loops and replaces them with a block-stride loop.
    // This might be faster due to better resource usage and lower loop overhead.
    
    for ( uint32_t idx=THRD_ABS_IDX; idx<N_ROWS_C*N_COLS_C; idx+=blockDim.x*blockDim.y ) {

      // Compute the (row,col) for this index.
      uint32_t icol = idx/N_ROWS_C;
      uint32_t irow = idx - icol*N_ROWS_C;                              // avoid the use of %modulus
      
      TComplexCompute C = cuGet <TComplexCompute>(0);
      
      for ( uint32_t iElem=icol; iElem< N_ROWS_LINV; ++iElem ) 
      {
	        // Multiply inv(D)*inv(L)
	        TComplexCompute DinvLinv = shDinv(iElem) * shLinv(iElem,icol);
	        // Multiply F'*(inv(D)*inv(L))
          C = cuCma( cuConj(shF(iElem,irow)), DinvLinv, C );
      }
      
      // Store the computed element of C
      shC( irow, icol ) = C;
      
      TCompute absCSqVal = cuReal(C) * cuReal(C) + cuImag(C) * cuImag(C);
      
      if(bfwPowerNormAlg_selector==0)
      {
          // Collect inputs for the FrobeniusNorm in place - while we have C.
          // Sum here so we only need to do the thrdGrpAllReduceSum once.
          absCSqr += absCSqVal;
      }
      else if(bfwPowerNormAlg_selector==1)
      {
          // All threads in a warp work on the same column (icol) per iteration.
          TCompute warpSum = reduce(thrdGrp, absCSqVal, plus<TCompute>());
          if (thrdGrp.thread_rank() == 0)
          {
              if constexpr (IS_64X8_4WARP)
              {
                  // Two warps cover each layer. Preserve their partials in scratch shared
                  // memory and combine them after the synchronization already required here.
                  antEnergies[2 * icol + irow / N_THRDS_PER_GRP] = warpSum;
              }
              else
              {
                  atomicAdd(&layerScalingFactors[icol], warpSum);
              }
          }
      }
    }
    
    if(bfwPowerNormAlg_selector==0)
    {
        // Group (warp) - reduceSum absCSqr in place
        absCSqr = thrdGrpAllReduceSum<N_THRDS_PER_GRP>(thrdGrp,absCSqr);
        
        if ( 0 == THRD_IDX ) {
          // collect the inputs to the FrobeniusNorm from each group
          atomicAdd( &shCFrobeniusNorm, absCSqr );
        }
        
        // Wait for all the Frobenius terms to be collected
        thisThrdBlk.sync();
        
        // Compute the reciprocal of the Frobenius norm
        if(0 == THRD_ABS_IDX  ) {
          shCFrobeniusNorm = cuRSqrt<TCompute>( shCFrobeniusNorm );
        }
        
        // Wait for the reciprocal of the Frobenius norm to be computed
        thisThrdBlk.sync();
    
#ifdef ENABLE_DEBUG
        // Coefs pre-norm
        for(uint32_t i = 0; i < N_ROWS_C; ++i)
        {
            if(THRD_ABS_IDX < N_COLS_C)
                tDbg(i, THRD_ABS_IDX, PRB_IDX) = type_convert<TComplexStorageOut>(shC(i, THRD_ABS_IDX));
        }
#endif
    }
    else if(bfwPowerNormAlg_selector==1)
    {
        thisThrdBlk.sync();
        
        if(THRD_ABS_IDX < N_ROWS_R)
        {
            if constexpr (IS_64X8_4WARP)
            {
                layerScalingFactors[ROW_IDX_R] =
                    rsqrtf(antEnergies[2 * ROW_IDX_R] + antEnergies[2 * ROW_IDX_R + 1]);
            }
            else
            {
                layerScalingFactors[ROW_IDX_R] = rsqrtf(layerScalingFactors[ROW_IDX_R]);
            }
        }
        
        thisThrdBlk.sync();


        // Compute per-antenna energy ==================================================================================
        if constexpr (IS_64X8_4WARP)
        {
            // One thread owns all eight coefficients for an antenna. This replaces the two
            // partial-energy atomicAdds per antenna used by the generic 128-thread mapping.
            TCompute antennaEnergy = cuGet<TCompute>(0);
            if (THRD_ABS_IDX < N_ROWS_C)
            {
                for (uint32_t icol = 0; icol < N_COLS_C; ++icol)
                {
                    TComplexCompute C = shC(THRD_ABS_IDX, icol) * layerScalingFactors[icol];
                    shC(THRD_ABS_IDX, icol) = C;
                    antennaEnergy = fmaf(cuReal(C), cuReal(C), antennaEnergy);
                    antennaEnergy = fmaf(cuImag(C), cuImag(C), antennaEnergy);
                }
            }

            // The first two warps cover the 64 antennas. Reduce each half independently,
            // then combine the two warp maxima after a single block synchronization.
            #pragma unroll
            for (uint32_t offset = N_THRDS_PER_GRP / 2; offset > 0; offset /= 2)
            {
                antennaEnergy = fmaxf(antennaEnergy, thrdGrp.shfl_down(antennaEnergy, offset));
            }

            if ((THRD_IDX == 0) && (THRD_GRP_IDX < 2))
            {
                antEnergies[THRD_GRP_IDX] = antennaEnergy;
            }

            thisThrdBlk.sync();

            if (THRD_ABS_IDX == 0)
            {
                shCFrobeniusNorm = rsqrtf(fmaxf(antEnergies[0], antEnergies[1]));
            }

            thisThrdBlk.sync();
        }
        else
        {
        //
        // Goal: reduce atomicAdd traffic when accumulating antEnergies[irow].
        //
        // Original behavior:
        //   For each visited (irow, icol), compute |shC(irow,icol)|^2 and atomicAdd into antEnergies[irow].
        //
        // Optimization idea:
        //   Each thread processes multiple (irow,icol) elements across the loop. Instead of doing an atomicAdd
        //   every iteration, accumulate per-row energy in registers and perform only 1-2 atomicAdds per thread
        //   at the end.
        //
        // Why 1-2 rows per thread is safe here:
        //   The loop advances idx by STRIDE = blockDim.x * blockDim.y. With the cuPHY BFW configuration
        //   (warp-sized groups), STRIDE is a multiple of 32. For N_ROWS_C (N_BS_ANTS) in {32, 64} this implies:
        //     ROW_SHIFT = STRIDE % N_ROWS_C is either:
        //       - 0  (thread always maps to the same row), or
        //       - N_ROWS_C/2 (thread alternates between two rows separated by N_ROWS_C/2).
        //
        // IMPORTANT: If we change the launch geometry or allow other N_ROWS_C values, this assumption may break
        //            and the two-accumulator scheme would be incorrect. The static_asserts below protect this.
        //
        // Examples:
        //   N_BS_ANTS=64, N_LAYERS=8  -> N_THRD_GRPS=4 (even) -> ROW_SHIFT=0  (single-row path)
        //   N_BS_ANTS=64, N_LAYERS=3  -> N_THRD_GRPS=3 (odd)  -> ROW_SHIFT=32 (two-row path)
        //   N_BS_ANTS=32, N_LAYERS=*  -> ROW_SHIFT=0 always    (single-row path)
        // ----------------------------------------------------------------------

        constexpr uint32_t STRIDE = N_THRDS_PER_GRP * N_THRD_GRPS_PER_THRD_BLK;
        static_assert(N_THRDS_PER_GRP == 32, "Energy reduction assumes warp-sized thread groups (32).");
        static_assert(N_ROWS_C == 32 || N_ROWS_C == 64, "Energy reduction assumes N_ROWS_C (N_BS_ANTS) is 32 or 64.");

        constexpr uint32_t ROW_SHIFT = STRIDE % N_ROWS_C;
        // Valid cases: 0 (single-row) or N_ROWS_C/2 (two-row alternation)
        static_assert(ROW_SHIFT == 0 || (2 * ROW_SHIFT == N_ROWS_C),
                      "Energy reduction assumes each thread touches <=2 rows; update logic if this changes.");

        const uint32_t row0 = THRD_ABS_IDX % N_ROWS_C;

        TCompute energy0 = cuGet<TCompute>(0);
        TCompute energy1 = cuGet<TCompute>(0);

        for (uint32_t idx = THRD_ABS_IDX; idx < N_ROWS_C * N_COLS_C; idx += STRIDE)
        {
            const uint32_t icol = idx / N_ROWS_C;
            const uint32_t irow = idx - icol * N_ROWS_C;

            // Apply scaling (same as original)
            shC(irow, icol) = shC(irow, icol) * type_convert<TCompute>(layerScalingFactors[icol]);

            // |C|^2 = Re^2 + Im^2  (same as original)
            const auto cre = cuReal(shC(irow, icol));
            const auto cim = cuImag(shC(irow, icol));
            const TCompute absCSqVal = cre * cre + cim * cim;

            if constexpr (ROW_SHIFT == 0)
            {
                // Thread always contributes to the same antenna row.
                energy0 += absCSqVal;
            }
            else
            {
                // Thread alternates between row0 and row1 = row0 + N_ROWS_C/2 (mod N_ROWS_C).
                if (irow == row0) energy0 += absCSqVal;
                else energy1 += absCSqVal;
            }
        }

        // Commit once per touched row (1-2 atomics per thread)
        atomicAdd(&antEnergies[row0], energy0);

        if constexpr (ROW_SHIFT != 0)
        {
            const uint32_t row1 = (row0 + ROW_SHIFT) % N_ROWS_C; // i.e., row0 + N_ROWS_C/2 for N_ROWS_C=64
            atomicAdd(&antEnergies[row1], energy1);
        }
        
        thisThrdBlk.sync();
        //==============================================================================================================

        for (uint32_t s = N_ROWS_C/2; s > 0; s/=2) 
        {
            if (THRD_ABS_IDX < s) 
            {
                antEnergies[THRD_ABS_IDX] = fmaxf(antEnergies[THRD_ABS_IDX], antEnergies[THRD_ABS_IDX + s]);
            }
            thisThrdBlk.sync();
        }
          
        if (THRD_ABS_IDX == 0) 
        {
            shCFrobeniusNorm = type_convert<TCompute>(rsqrtf(antEnergies[0]));
        }
        
        thisThrdBlk.sync();
        }
    }
    
    //--------------------------------------------------------------------------------------------------------
    // Stage4: Write the result BFC coefficients C into device memory

    float beta           = statDescr.beta; // Scale factor for converting FP16 to integer
    uint8_t compressBits = statDescr.compressBitwidth;

    int32_t compbytes = (compressBits == 16) ? N_BS_ANTS * 4 : 2 * N_BS_ANTS / 8 * compressBits + 1 + 2*(ueGrpPrms.beamIdOffset>=0);
    if(compressBits == 32)
    {
        compbytes = N_BS_ANTS * sizeof(TCompute);
        beta = 1.0f;
    }
    uint32_t output_index = PRB_GRP_IDX * compbytes; // (ANTENNAS, PRB_GRP, LAYERS)
    uint8_t* output = ueGrpPrms.pBfwCompCoef;
    const int16_t beamIdOffset = ueGrpPrms.beamIdOffset < 0 ? ueGrpPrms.beamIdOffset : ueGrpPrms.beamIdOffset + ueGrpPrms.startPrb/CUPHY_BFW_MIN_PRB_GRP_SIZE;
    constexpr uint32_t THRD_DIVS = N_BS_ANTS > 32 ? N_BS_ANTS : 32;
    constexpr uint32_t COMP_THRDS = THRD_DIVS*(N_THRDS_PER_GRP*N_THRD_GRPS_PER_THRD_BLK/THRD_DIVS);
    constexpr uint32_t MAX_PRBG_PER_LAYER = CUPHY_BFW_N_MAX_PRB_GRPS;
    bfw_scale_compress_blockFP<TCompute, N_BS_ANTS + 1, N_BS_ANTS, N_LAYERS, MAX_PRBG_PER_LAYER, COMP_THRDS>( 
        &smemBlkC[0],               // Shared memory input pointer for the antennas
        output + output_index,      // Output pointer for the first antenna
        beta*shCFrobeniusNorm,      // Scaling factor
        compressBits,               // Number of compressed bits, if 16=uncompressed, 32=FP pass-through
        beamIdOffset,               // Starting offset for dynamic beam IDs
        THRD_ABS_IDX,               // 1D thread rank
        nPrbGrp);                   // Stride between 2 layers (number of PRB groups)
        

#ifdef ENABLE_DEBUG
    // C
    for(uint32_t i = 0; i < N_ROWS_C; ++i)
    {
        if(THRD_ABS_IDX < N_COLS_C)
            printf("C[%d][%d][%d] = %f+j%f\n", PRB_IDX, i, COL_IDX_C, shC(i, COL_IDX_C).x, shC(i, COL_IDX_C).y);
    }
#endif
}




template <uint32_t N_BS_ANTS, // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS,  // # of layers (# of cols in H matrix)
          uint32_t N_THRD_GRPS_PER_THRD_BLK,
          uint32_t N_THRDS_PER_GRP>
void bfwCoefComp::bfwMmseCoefCompKernelLaunchGeo(uint16_t nMaxPrbGrp,
                                                 uint16_t nUeGrps,
                                                 dim3&    gridDim,
                                                 dim3&    blockDim)
{
    gridDim  = dim3(nMaxPrbGrp, nUeGrps);
    blockDim = dim3(N_THRDS_PER_GRP, N_THRD_GRPS_PER_THRD_BLK);

#ifdef ENABLE_DEBUG
    printf("blockDim (%d,%d,%d), gridDim (%d,%d,%d)\n", blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z);
#endif
}

template <typename TStorageIn,
          typename TStorageOut,
          typename TCompute,
          uint32_t N_BS_ANTS, // # of BS antenna (# of rows in H matrix)
          uint32_t N_LAYERS>  // # of layers (# of cols in H matrix)
void bfwCoefComp::bfwMmseCoefComp(bool                         getKernelFuncOnly,
                                  uint16_t                     nMaxPrbGrp,
                                  uint16_t                     nUeGrps,
                                  cuphyBfwCoefCompLaunchCfg_t& launchCfg)
{
    // ========================================================================
    // CTA Size Selection
    // ========================================================================
    // Block dimensions: (N_THRDS_PER_GRP, N_THRD_GRPS_PER_THRD_BLK)
    //                   (    warp_size  ,       num_warps        )
    //
    // The number of warps affects different kernel stages:
    //   - LU factor:    Needs enough threads for matrix operations
    //   - MMSE coeffs:  Block-stride loop over N_BS_ANTS × N_LAYERS elements
    //   - Normalization: Per-layer and per-antenna operations
    // ========================================================================

    constexpr uint32_t N_THRDS_PER_GRP = N_THREADS_PER_WARP;  // 32 (warp size)

    // Strategy 1: Scale with layer count (good for large N_LAYERS: 8, 16, 32)
    // Rationale: More layers need more parallel work for MMSE coefficient computation
    constexpr uint32_t WARPS_FOR_LARGE_LAYERS = N_LAYERS / 2;

    // Strategy 2: Scale with matrix size (good for small N_LAYERS: 1, 2, 4)
    // Rationale: Need enough threads to cover H matrix load and C matrix computation
    constexpr uint32_t MIN_THREADS_NEEDED = N_BS_ANTS + 2 * N_LAYERS;
    constexpr uint32_t WARPS_FOR_SMALL_LAYERS = div_round_up_cexp(MIN_THREADS_NEEDED, N_THRDS_PER_GRP);
    
    // Take the larger of the two strategies
    constexpr uint32_t WARPS_CALCULATED = (WARPS_FOR_LARGE_LAYERS > WARPS_FOR_SMALL_LAYERS)
                                        ? WARPS_FOR_LARGE_LAYERS
                                        : WARPS_FOR_SMALL_LAYERS;

    // Special case: When warp size (32) is not divisible by N_LAYERS,
    // force N_LAYERS warps to ensure correct thread-to-layer mapping in stage 3
    // (e.g., layerScalingFactors initialization and per-layer normalization)
    constexpr bool WARP_ALIGNS_WITH_LAYERS = (N_THRDS_PER_GRP % N_LAYERS == 0);

    // Final selection (with special case for N_LAYERS=32)
    constexpr uint32_t N_THRD_GRPS_PER_THRD_BLK = (N_LAYERS == 32) ? 32
                                                : (WARP_ALIGNS_WITH_LAYERS ? WARPS_CALCULATED : N_LAYERS);

    void* kernelFunc = reinterpret_cast<void*>(bfwMmseCoefCompKernel_v1<TStorageIn,
                                                                        TStorageOut,
                                                                        TCompute,
                                                                        N_BS_ANTS,
                                                                        N_LAYERS,
                                                                        N_THRD_GRPS_PER_THRD_BLK,
                                                                        N_THRDS_PER_GRP>);

    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver;
    {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}

    if(! getKernelFuncOnly)
    {
        dim3 blockDim, gridDim;
        bfwMmseCoefCompKernelLaunchGeo<N_BS_ANTS, N_LAYERS, N_THRD_GRPS_PER_THRD_BLK, N_THRDS_PER_GRP>(nMaxPrbGrp, nUeGrps, gridDim, blockDim);
    
        // Dynamic shared memory size calculation:
        // smemBlkA: (N_LAYERS+1) * (2*N_LAYERS + N_BS_ANTS) complex floats
        // smemBlkC: (N_BS_ANTS+1) * N_LAYERS complex floats
        // smemBlkR: N_LAYERS floats
        // layerScalingFactors: N_LAYERS floats
        // antEnergies: N_BS_ANTS floats
        // shCFrobeniusNorm: 1 float
        constexpr int nSmemA = (N_LAYERS + 1) * (2 * N_LAYERS + N_BS_ANTS) * sizeof(TCompute) * 2;  // complex = 2 floats
        constexpr int nSmemC = (N_BS_ANTS + 1) * N_LAYERS * sizeof(TCompute) * 2;
        constexpr int nSmemR = N_LAYERS * sizeof(TCompute);
        constexpr int nSmemLayerScaling = N_LAYERS * sizeof(TCompute);
        constexpr int nSmemAntEnergies = N_BS_ANTS * sizeof(TCompute);
        constexpr int nSmemFrobenius = sizeof(TCompute);

        int nShmemBytes = nSmemA + nSmemC + nSmemR + nSmemLayerScaling + nSmemAntEnergies + nSmemFrobenius;

#if CUDA_VERSION < 13020
        /*cudaFuncSetAttribute(bfwMmseCoefCompKernel_v1<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS, N_THRD_GRPS_PER_THRD_BLK, N_THRDS_PER_GRP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             nShmemBytes);*/
        CU_CHECK(cuFuncSetAttribute(kernelNodeParamsDriver.func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, nShmemBytes));
#else
        // The explicit dynamic shared memory opt-in is no longer needed, as all kernel nodes in cuphy_channels/bfw_tx.cpp have been created
        // with the non-portable shared memory mode attribute.
        // In stream mode, the caller should launch this via launch_kernel_ex() API with the last arg set to true to set the non-portable shared memory mode attribute

        // Please note, this now becomes the responsibility of the caller (maybe not ideal).
#endif
    
        kernelNodeParamsDriver.blockDimX = blockDim.x;
        kernelNodeParamsDriver.blockDimY = blockDim.y;
        kernelNodeParamsDriver.blockDimZ = blockDim.z;
        
        kernelNodeParamsDriver.gridDimX = gridDim.x;
        kernelNodeParamsDriver.gridDimY = gridDim.y;
        kernelNodeParamsDriver.gridDimZ = gridDim.z;
    
        kernelNodeParamsDriver.extra          = nullptr;
        kernelNodeParamsDriver.sharedMemBytes = nShmemBytes;    
    }
}

template <typename TStorageIn, typename TStorageOut, typename TCompute>
void bfwCoefComp::bfwCoefCompKernelSelL0(bool                         getKernelFuncOnly,
                                         uint16_t                     nMaxPrbGrp,
                                         uint16_t                     nUeGrps,
                                         uint16_t                     nRxAnts,
                                         uint8_t                      nLayers,
                                         cuphyBfwCoefCompLaunchCfg_t& launchCfg)
{
    if(64 == nRxAnts)
    {
        constexpr uint32_t N_BS_ANTS = 64; // # of BS antenna (# of rows in H matrix)
        switch(nLayers)
        {
            // nLayers == 32
            case 32:
            {
                constexpr uint32_t N_LAYERS = 32; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 31
            case 31:
            {
                constexpr uint32_t N_LAYERS = 31; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 30
            case 30:
            {
                constexpr uint32_t N_LAYERS = 30; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 29
            case 29:
            {
                constexpr uint32_t N_LAYERS = 29; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 28
            case 28:
            {
                constexpr uint32_t N_LAYERS = 28; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 27
            case 27:
            {
                constexpr uint32_t N_LAYERS = 27; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 26
            case 26:
            {
                constexpr uint32_t N_LAYERS = 26; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 25
            case 25:
            {
                constexpr uint32_t N_LAYERS = 25; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 24
            case 24:
            {
                constexpr uint32_t N_LAYERS = 24; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 23
            case 23:
            {
                constexpr uint32_t N_LAYERS = 23; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 22
            case 22:
            {
                constexpr uint32_t N_LAYERS = 22; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 21
            case 21:
            {
                constexpr uint32_t N_LAYERS = 21; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 20
            case 20:
            {
                constexpr uint32_t N_LAYERS = 20; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 19
            case 19:
            {
                constexpr uint32_t N_LAYERS = 19; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 18
            case 18:
            {
                constexpr uint32_t N_LAYERS = 18; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 17
            case 17:
            {
                constexpr uint32_t N_LAYERS = 17; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 16
            case 16:
            {
                constexpr uint32_t N_LAYERS = 16; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 15
            case 15:
            {
                constexpr uint32_t N_LAYERS = 15; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 14
            case 14:
            {
                constexpr uint32_t N_LAYERS = 14; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 13
            case 13:
            {
                constexpr uint32_t N_LAYERS = 13; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 12
            case 12:
            {
                constexpr uint32_t N_LAYERS = 12; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 11
            case 11:
            {
                constexpr uint32_t N_LAYERS = 11; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 10
            case 10:
            {
                constexpr uint32_t N_LAYERS = 10; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 9
            case 9:
            {
                constexpr uint32_t N_LAYERS = 9; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 8
            case 8:
            {
                constexpr uint32_t N_LAYERS = 8; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }        
            // nLayers == 7
            case 7:
            {
                constexpr uint32_t N_LAYERS = 7; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }        
            // nLayers == 6
            case 6:
            {
                constexpr uint32_t N_LAYERS = 6; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }        
            // nLayers == 5
            case 5:
            {
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }        
            // nLayers == 4
            case 4:
            {
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 3
            case 3:
            {
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 2
            case 2:
            {
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }        
            // nLayers == 1
            case 1:
            {
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }        
            default:
            {
                NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nRxAnts {} nLayers {}", 
                           __FUNCTION__, nRxAnts, nLayers);
                break;
            }
        }
    }
    // nBSAnts = 32
    else if(32 == nRxAnts)
    {
        constexpr uint32_t N_BS_ANTS = 32; // # of BS antenna (# of rows in H matrix)
        switch(nLayers)
        {
            // nLayers == 8
            case 8:
            {
                constexpr uint32_t N_LAYERS = 8; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 7
            case 7:
            {
                constexpr uint32_t N_LAYERS = 7; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 6
            case 6:
            {
                constexpr uint32_t N_LAYERS = 6; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 5
            case 5:
            {
                constexpr uint32_t N_LAYERS = 5; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 4
            case 4:
            {
                constexpr uint32_t N_LAYERS = 4; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 3
            case 3:
            {
                constexpr uint32_t N_LAYERS = 3; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 2
            case 2:
            {
                constexpr uint32_t N_LAYERS = 2; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }
            // nLayers == 1
            case 1:
            {
                constexpr uint32_t N_LAYERS = 1; // # of layers (# of cols in H matrix)
                bfwMmseCoefComp<TStorageIn, TStorageOut, TCompute, N_BS_ANTS, N_LAYERS>(getKernelFuncOnly, nMaxPrbGrp, nUeGrps, launchCfg);
                break;
            }        
            default:
            {
                NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nRxAnts {} nLayers {}", 
                           __FUNCTION__, nRxAnts, nLayers);
                break;
            }
        }
    }
    else
    {
        NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested configuration: nRxAnts {} nLayers {}", 
                   __FUNCTION__, nRxAnts, nLayers);
    }
}

void bfwCoefComp::bfwCoefCompKernelSelL1(bool                         getKernelFuncOnly,
                                         uint16_t                     nMaxPrbGrp,
                                         uint16_t                     nUeGrps,
                                         uint16_t                     nRxAnts,
                                         uint8_t                      nLayers,
                                         cuphyDataType_t              srsChEstType,
                                         cuphyDataType_t              lambdaType,
                                         cuphyBfwCoefCompLaunchCfg_t& launchCfg)
{
#ifdef ENABLE_DEBUG    
    NVLOGD_FMT(NVLOG_BFW, "{}:{} Begin",__FUNCTION__, __LINE__);
#endif
    using TCompute = float;
    if((CUPHY_C_16F == srsChEstType) && (CUPHY_R_32F == lambdaType))
    {
        using TStorageIn = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
            using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
            bfwCoefCompKernelSelL0<TStorageIn, TStorageOut, TCompute>(getKernelFuncOnly,
                                                                      nMaxPrbGrp,
                                                                      nUeGrps,
                                                                      nRxAnts,
                                                                      nLayers,
                                                                      launchCfg);
    }
    // lambdaType is always CUPHY_R_32F at compile time, so the following condition is not possible
    /*VCAST_DONT_INSTRUMENT_START*/
    else if((CUPHY_C_16F == srsChEstType) && (CUPHY_R_16F == lambdaType))
    {
        using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
        using TStorageOut = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
        bfwCoefCompKernelSelL0<TStorageIn, TStorageOut, TCompute>(getKernelFuncOnly,
                                                                  nMaxPrbGrp,
                                                                  nUeGrps,
                                                                  nRxAnts,
                                                                  nLayers,
                                                                  launchCfg);    
    }
    /*VCAST_DONT_INSTRUMENT_END*/
    else
    {
        NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT, "{}:{} No kernel available to launch with requested data type srsChEstType ({}) lambdaType ({})", 
                   __FUNCTION__, __LINE__, +srsChEstType, +lambdaType);
    }
#ifdef ENABLE_DEBUG
    NVLOGD_FMT(NVLOG_BFW, "{}:{} done",__FUNCTION__, __LINE__);
#endif
}

void bfwCoefComp::getDescrInfo(uint16_t nMaxUeGrps,
                               uint16_t nMaxTotalLayers,
                               size_t&  statDescrSizeBytes,
                               size_t&  statDescrAlignBytes,
                               size_t&  dynDescrSizeBytes,
                               size_t&  dynDescrAlignBytes,
                               size_t&  hetCfgUeGrpMapSizeBytes,
                               size_t&  hetCfgUeGrpMapAlignBytes,
                               size_t&  ueGrpPrmsSizeBytes,
                               size_t&  ueGrpPrmsAlignBytes,
                               size_t&  bfLayerPrmsSizeBytes,
                               size_t&  bfLayerPrmsAlignBytes)
{
    // Calculate sizes for various descriptor types
    statDescrSizeBytes  = sizeof(bfwCoefCompStatDescr_t);
    statDescrAlignBytes = alignof(bfwCoefCompStatDescr_t);

    dynDescrSizeBytes  = sizeof(bfwCoefCompDynDescrArr_t);
    dynDescrAlignBytes = alignof(bfwCoefCompDynDescrArr_t);

    hetCfgUeGrpMapSizeBytes = sizeof(decltype(m_pHetCfgUeGrpMapCpu)) * CUPHY_BFW_COEF_COMP_N_MAX_HET_CFGS * nMaxUeGrps;
    hetCfgUeGrpMapAlignBytes = alignof(decltype(m_pHetCfgUeGrpMapCpu));

    // Per UE group parameter descriptors
    ueGrpPrmsSizeBytes  = sizeof(bfwCoefCompKernelUeGrpPrm_t) * nMaxUeGrps;
    ueGrpPrmsAlignBytes = alignof(bfwCoefCompKernelUeGrpPrm_t);

    // Per layer parameter descriptors
    bfLayerPrmsSizeBytes  = sizeof(bfwCoefCompKernelBfLayerPrm_t) * nMaxTotalLayers;
    bfLayerPrmsAlignBytes = alignof(bfwCoefCompKernelBfLayerPrm_t);

    // dynDescrSizeBytes  = hetCfgUeGrpMapSizeBytes + perLayerDynDescrSizeBytes + perUeGrpDynDescrSizeBytes + dynDescrSizeBytes;    
    // dynDescrAlignBytes = std::max({hetCfgUeGrpMapAlignBytes, perLayerDynDescrAlignBytes, perUeGrpDynDescrAlignBytes, dynDescrAlignBytes});
}

cuphyStatus_t bfwCoefComp::init(bool         enableCpuToGpuDescrAsyncCpy,
                                uint8_t      compressBitwidth,
                                float        beta,
                                float        lambda,
                                uint8_t      bfwPowerNormAlg_selector,
                                void*        pStatDescrCpu,
                                void*        pStatDescrGpu,
                                void*        pDynDescrsCpu,
                                void*        pDynDescrsGpu,
                                void*        pHetCfgUeGrpMapCpu,
                                void*        pHetCfgUeGrpMapGpu,
                                void*        pUeGrpPrmsCpu,
                                void*        pUeGrpPrmsGpu,
                                void*        pBfLayerPrmsCpu,
                                void*        pBfLayerPrmsGpu,
                                cudaStream_t strm)
{
    if(!pStatDescrCpu || !pStatDescrGpu || !pDynDescrsCpu || !pDynDescrsGpu || !pHetCfgUeGrpMapCpu || !pHetCfgUeGrpMapGpu ||
       !pUeGrpPrmsCpu || !pUeGrpPrmsGpu || !pBfLayerPrmsCpu || !pBfLayerPrmsGpu) 
       return CUPHY_STATUS_INVALID_ARGUMENT;
              
    m_pHetCfgUeGrpMapCpu = (static_cast<decltype(m_pHetCfgUeGrpMapCpu)>(pHetCfgUeGrpMapCpu)); 
    m_pHetCfgUeGrpMapGpu = (static_cast<decltype(m_pHetCfgUeGrpMapGpu)>(pHetCfgUeGrpMapGpu)); 

    // Note: could use std::span as std::span kernelUeGrpPrmSpanCpu{pUeGrpDynDescrsCpu, m_nMaxTotalLayers}; for bounds-safe access
    m_pKernelUeGrpPrmCpu = (static_cast<bfwCoefCompKernelUeGrpPrm_t*>(pUeGrpPrmsCpu));
    m_pKernelUeGrpPrmGpu = (static_cast<bfwCoefCompKernelUeGrpPrm_t*>(pUeGrpPrmsGpu));

    m_pKernelBfLayerPrmCpu = (static_cast<bfwCoefCompKernelBfLayerPrm_t*>(pBfLayerPrmsCpu));
    m_pKernelBfLayerPrmGpu = (static_cast<bfwCoefCompKernelBfLayerPrm_t*>(pBfLayerPrmsGpu));

    // Setup static descriptor
    m_pStatDescrCpu = static_cast<bfwCoefCompStatDescr_t*>(pStatDescrCpu);
    m_pStatDescrGpu = static_cast<bfwCoefCompStatDescr_t*>(pStatDescrGpu);
    bfwCoefCompStatDescr_t& statDescrCpu = *m_pStatDescrCpu;
    statDescrCpu.compressBitwidth      = (0==compressBitwidth) ? 32 : compressBitwidth;
    statDescrCpu.beta                  = beta;
    statDescrCpu.lambda                = lambda;
    statDescrCpu.pKernelUeGrpPrms      = m_pKernelUeGrpPrmGpu;
    statDescrCpu.bfwPowerNormAlg_selector = bfwPowerNormAlg_selector;
    // statDescrCpu.pKernelBfLayerPrms = m_pKernelBfLayerPrmGpu;

    for(uint32_t hetCfgIdx = 0; hetCfgIdx < CUPHY_BFW_COEF_COMP_N_MAX_HET_CFGS; ++hetCfgIdx)
    {
        m_pHetCfgUeGrpMapArr[hetCfgIdx] = &m_pHetCfgUeGrpMapCpu[hetCfgIdx*m_nMaxUeGrps];

        // Setup pointers to heterogenous config to UE group map statically (the map values however change dynamically)
        statDescrCpu.pHetCfgUeGrpMap[hetCfgIdx] = &m_pHetCfgUeGrpMapGpu[hetCfgIdx*m_nMaxUeGrps];

        m_coefCompKernelArgsArr[hetCfgIdx].pStatDescr = m_pStatDescrGpu;
    }

    if(enableCpuToGpuDescrAsyncCpy)
    {
        CUDA_CHECK(cudaMemcpyAsync(m_pStatDescrGpu, m_pStatDescrCpu, sizeof(bfwCoefCompStatDescr_t), cudaMemcpyHostToDevice, strm));
    }

    // Save pointers to dynamic descriptors
    m_pDynDescrCpu = (static_cast<bfwCoefCompDynDescr_t*>(pDynDescrsCpu));
    m_pDynDescrGpu = (static_cast<bfwCoefCompDynDescr_t*>(pDynDescrsGpu));

    return CUPHY_STATUS_SUCCESS;
}

void bfwCoefComp::setupUeGrpDynDescr(cuphyBfwUeGrpPrm_t const&      ueGrpPrm,
                                     bfwCoefCompKernelUeGrpPrm_t&   kernelUeGrpPrm,
                                     bfwCoefCompKernelBfLayerPrm_t* pKernelLayerPrmCpu,
                                     bfwCoefCompKernelBfLayerPrm_t* pKernelLayerPrmGpu,
                                     cuphySrsChEstBuffInfo_t*       pChEstInfo,
                                     uint8_t**                      pBfwCompCoef)
{   
    // Read UE group level parameters from API into descriptor
    kernelUeGrpPrm.nPrbGrp   = ueGrpPrm.nPrbGrp;
    kernelUeGrpPrm.startPrb  = ueGrpPrm.startPrb;
    kernelUeGrpPrm.nRxAnt    = ueGrpPrm.nRxAnt;
    kernelUeGrpPrm.nBfLayers = ueGrpPrm.nBfLayers;
    kernelUeGrpPrm.pBfwCompCoef = pBfwCompCoef[ueGrpPrm.coefBufIdx];
    kernelUeGrpPrm.beamIdOffset = ueGrpPrm.beamIdOffset;

    // Setup per layer parameter in per UE group descriptor (bfwCoefCompKernelUeGrpPrm_t) to point to per layer CPU/GPU descriptors (bfwCoefCompKernelBfLayerPrm_t)
    kernelUeGrpPrm.pBfLayerPrmCpu = pKernelLayerPrmCpu;
    kernelUeGrpPrm.pBfLayerPrmGpu = pKernelLayerPrmGpu;

    // Beamforming layer level parameters from API into descriptor
    for(uint32_t layerIdx = 0; layerIdx < ueGrpPrm.nBfLayers; ++layerIdx)
    {
        // Copy per layer parameters into per layer CPU descriptor (bfwCoefCompKernelBfLayerPrm_t) which will then be copied to the GPU 
        // counterpart as part of bulk copy
        cuphyBfwLayerPrm_t const& bfLayerPrm            = ueGrpPrm.pBfLayerPrm[layerIdx];
        bfwCoefCompKernelBfLayerPrm_t& kernelBfLayerPrm = kernelUeGrpPrm.pBfLayerPrmCpu[layerIdx];
        kernelBfLayerPrm.ueLayerIdx                     = bfLayerPrm.ueLayerIndex;

        // Determine frequency (start PRB group) offset
        cuphySrsChEstBuffInfo_t const& chEstInfo = pChEstInfo[bfLayerPrm.chEstInfoBufIdx];

        #ifdef CUPHY_ENABLE_FLEXIBLE_BFW_PRB_GRPS
            uint16_t srsStartPrb = chEstInfo.startPrbGrp * chEstInfo.srsPrbGrpSize;
            uint16_t bfwStartPrb = ueGrpPrm.startPrb;  
            if(srsStartPrb > bfwStartPrb)
            {
                throw std::runtime_error(std::string("bfwCoefComp::setupUeGrpDynDescr: SRS ChEst startPrb (" + std::to_string(srsStartPrb) + ") beyond BFW startPrb (" + std::to_string(bfwStartPrb) + ")"));
            }
        #else
            if(chEstInfo.startPrbGrp > ueGrpPrm.startPrbGrp)
            {
                throw std::runtime_error(std::string("bfwCoefComp::setupUeGrpDynDescr: SRS ChEst startPrb (" + std::to_string(chEstInfo.startPrbGrp) + ") beyond BFW startPrb (" + std::to_string(ueGrpPrm.startPrbGrp) + ")"));
            }
        #endif



        #ifdef CUPHY_ENABLE_FLEXIBLE_BFW_PRB_GRPS
            uint16_t bfwToSrs_ueGrpSizeRatio   = ueGrpPrm.bfwPrbGrpSize / chEstInfo.srsPrbGrpSize;
            uint16_t srsUeGrpOffset            = bfwToSrs_ueGrpSizeRatio / 2;
            uint16_t ueGrpAllocStartSrsPrbGrp  = ueGrpPrm.startPrb / chEstInfo.srsPrbGrpSize;
            kernelBfLayerPrm.startPrbGrpOffset = ueGrpAllocStartSrsPrbGrp + srsUeGrpOffset - chEstInfo.startPrbGrp;
            kernelBfLayerPrm.prbGrpStride      = bfwToSrs_ueGrpSizeRatio;
            kernelBfLayerPrm.chEstInfoStartPrbGrp = chEstInfo.startPrbGrp;
            kernelBfLayerPrm.startValidPrg     = chEstInfo.startValidPrg;
            kernelBfLayerPrm.nValidPrg         = chEstInfo.nValidPrg;
        #else
            kernelBfLayerPrm.prbGrpStride      = 1;
            kernelBfLayerPrm.startPrbGrpOffset = ueGrpPrm.startPrbGrp - chEstInfo.startPrbGrp;
            kernelBfLayerPrm.chEstInfoStartPrbGrp = chEstInfo.startPrbGrp;
            kernelBfLayerPrm.startValidPrg     = chEstInfo.startValidPrg;
            kernelBfLayerPrm.nValidPrg         = chEstInfo.nValidPrg;
        #endif  



        copyTensorPrm2Info(chEstInfo.tChEstBuffer, kernelBfLayerPrm.tInfoSrsChEst);
        // printf("layerIdx %d chEstInfoBufIdx %d ueLayerIdx %d elemType %d\n", layerIdx, bfLayerPrm.chEstInfoBufIdx, kernelBfLayerPrm.ueLayerIdx, kernelBfLayerPrm.tInfoSrsChEst.elemType);
    }
}

// Sweep through the UE groups, batch them into heterogenous configurations and setup kernel descriptors
void bfwCoefComp::setupAndBatchCoefComp(uint16_t                  nUeGrps,
                                        cuphyBfwUeGrpPrm_t const* pUeGrpPrms,
                                        uint32_t&                 nHetCfgs,
                                        cuphySrsChEstBuffInfo_t*  pChEstInfo,
                                        uint8_t**                 pBfwCompCoef)
{
    //--------------------------------------------------------------------------------------------------------
    // Helper to find kernel function
    auto findKernelFunc = [](bfwCoefCompHetCfgArr_t const& hetCfgs, CUfunction func, int32_t& hetCfgIdx) {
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

    //--------------------------------------------------------------------------------------------------------
    // Initialize the batch config data structure
    bfwCoefCompHetCfgArr_t& hetCfgs = m_coefCompHetCfgsArr;
    std::fill(hetCfgs.begin(), hetCfgs.end(), bfwCoefCompHetCfg_t{nullptr, 0, 0});

#ifdef ENABLE_DEBUG
    NVLOGD_FMT(NVLOG_BFW, "{}: # of UE groups {}",__FUNCTION__,nUeGrps);
#endif

    //--------------------------------------------------------------------------------------------------------
    // UE group sweep
    // Index into global descriptor pool of beamforming layers (across all UE groups)
    uint16_t globalBfLayerOffset = 0;
    nHetCfgs = 0;
    for(int32_t ueGrpIdx = 0; ueGrpIdx < nUeGrps; ++ueGrpIdx)
    {
        //----------------------------------------------------------------------------------------------------
        // Absorb input API and setup kernel descriptor per UE group
        cuphyBfwUeGrpPrm_t const& ueGrpPrm = pUeGrpPrms[ueGrpIdx];
        bfwCoefCompKernelUeGrpPrm_t& kernelUeGrpPrm = m_pKernelUeGrpPrmCpu[ueGrpIdx];

        if((globalBfLayerOffset + ueGrpPrm.nBfLayers) >= m_nMaxTotalLayers) throw std::runtime_error(std::string("bfwCoefComp::setupAndBatchCoefComp: Exceeded limit (" + std::to_string(m_nMaxTotalLayers) + ") on total number of layers"));

        setupUeGrpDynDescr(ueGrpPrm, 
                           kernelUeGrpPrm,
                           &m_pKernelBfLayerPrmCpu[globalBfLayerOffset], 
                           &m_pKernelBfLayerPrmGpu[globalBfLayerOffset],
                           pChEstInfo,
                           pBfwCompCoef);
        globalBfLayerOffset += ueGrpPrm.nBfLayers;

        //----------------------------------------------------------------------------------------------------
        // Batch UE group into heterogenous configurations
        cuphyBfwCoefCompLaunchCfg_t launchCfg;
        bool getKernelFuncOnly = true;
        bfwCoefCompKernelSelL1(getKernelFuncOnly,
                               0,
                               0,
                               kernelUeGrpPrm.nRxAnt,
                               kernelUeGrpPrm.nBfLayers,
                               kernelUeGrpPrm.pBfLayerPrmCpu[0].tInfoSrsChEst.elemType,
                               type_to_cuphy_type<decltype(m_pStatDescrCpu->lambda)>::value,
                               launchCfg);

        // Check if the heterogenous configuration already exists
        int32_t hetCfgIdx = 0;
        findKernelFunc(hetCfgs, launchCfg.kernelNodeParamsDriver.func, hetCfgIdx);

        uint16_t nPrbGrp = ueGrpPrm.nPrbGrp;
        // If a heterogenous configuration already exists then increment the # of UE groups for that config
        if(-1 != hetCfgIdx)
        {
            bfwCoefCompHetCfg_t& hetCfg = hetCfgs[hetCfgIdx];
            if(hetCfg.nUeGrps >= m_nMaxUeGrps)
            {
                throw std::runtime_error(std::string("bfwCoefComp::batchCoefComp: Exceeded limit (" + std::to_string(m_nMaxUeGrps) + ") on supported UE groups"));
            }

            if(nPrbGrp > hetCfg.nMaxPrbGrp) hetCfg.nMaxPrbGrp = nPrbGrp;

            m_pHetCfgUeGrpMapArr[hetCfgIdx][hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

#ifdef ENABLE_DEBUG
            printf("bfwCoefComp::batchCoefComp: UE group %02d -> HetCfg %d (nUeGrps %02d nPrbGrp %03d nMaxPrbGrp %03d nRxAnt %02d nLayers %02d)\n", ueGrpIdx, hetCfgIdx, hetCfg.nUeGrps, nPrbGrp, hetCfg.nMaxPrbGrp, ueGrpPrm.nRxAnt, ueGrpPrm.nBfLayers);
#endif
        }
        // New heterogenous configuration found
        else
        {
            if(nHetCfgs >= CUPHY_BFW_COEF_COMP_N_MAX_HET_CFGS)
            {
                throw std::runtime_error("bfwCoefComp::batchCoefComp: Exceeded limit (" + std::to_string(CUPHY_BFW_COEF_COMP_N_MAX_HET_CFGS) + ") on supported heterogneous configurations");
            }

            int32_t newHetCfgIdx        = nHetCfgs++;
            bfwCoefCompHetCfg_t& hetCfg = hetCfgs[newHetCfgIdx];
            hetCfg.func                 = launchCfg.kernelNodeParamsDriver.func;
            hetCfg.nMaxPrbGrp           = nPrbGrp;

            m_pHetCfgUeGrpMapArr[newHetCfgIdx][hetCfg.nUeGrps] = ueGrpIdx;
            hetCfg.nUeGrps++;

#ifdef ENABLE_DEBUG
            printf("bfwCoefComp::setupCoefComp: UE group %02d -> HetCfg %d (nUeGrps %02d nPrbGrp %03d nMaxPrbGrp %03d nRxAnt %02d nLayers %02d)\n", ueGrpIdx, newHetCfgIdx, hetCfg.nUeGrps, nPrbGrp, hetCfg.nMaxPrbGrp, ueGrpPrm.nRxAnt, ueGrpPrm.nBfLayers);
#endif
        }
    }
}

cuphyStatus_t bfwCoefComp::setupCoefComp(uint16_t                      nUeGrps,
                                         cuphyBfwUeGrpPrm_t const*     pUeGrpPrms,
                                         bool                          enableCpuToGpuDescrAsyncCpy,
                                         cuphySrsChEstBuffInfo_t*      pChEstInfo,
                                         uint8_t**                     pBfwCompCoef,
                                         cuphyBfwCoefCompLaunchCfgs_t* pLaunchCfgs,
                                         cudaStream_t                  strm)
{
    if(!pUeGrpPrms || !pChEstInfo || !pBfwCompCoef || !pLaunchCfgs) return CUPHY_STATUS_INVALID_ARGUMENT;

    cuphyBfwCoefCompLaunchCfgs_t& launchCfgs = *pLaunchCfgs;
    setupAndBatchCoefComp(nUeGrps,
                          pUeGrpPrms,
                          launchCfgs.nCfgs,
                          pChEstInfo,
                          pBfwCompCoef);

    for(uint32_t hetCfgIdx = 0; hetCfgIdx < launchCfgs.nCfgs; ++hetCfgIdx)
    {
        assert(0 != m_coefCompHetCfgsArr[hetCfgIdx].nUeGrps && "Het cfg in launch range must have at least one UE group");

        bfwCoefCompDynDescr_t& dynDescr = m_pDynDescrCpu[hetCfgIdx];
        dynDescr.hetCfgIdx = hetCfgIdx;

        bfwCoefCompHetCfg_t const& hetCfg   = m_coefCompHetCfgsArr[hetCfgIdx];
        bfwCoefCompKernelArgs_t& kernelArgs = m_coefCompKernelArgsArr[hetCfgIdx];

        // All UE groups within a heterogenous config have the same gNB antenna and layer config.
        cuphyBfwCoefCompLaunchCfg_t& launchCfg = launchCfgs.cfgs[hetCfgIdx];
        int32_t ueGrpIdx = m_pHetCfgUeGrpMapArr[hetCfgIdx][0];
        bfwCoefCompKernelUeGrpPrm_t& kernelUeGrpPrm = m_pKernelUeGrpPrmCpu[ueGrpIdx];
        bool getKernelFuncOnly = false;
        bfwCoefCompKernelSelL1(getKernelFuncOnly,
                               hetCfg.nMaxPrbGrp,
                               hetCfg.nUeGrps,
                               kernelUeGrpPrm.nRxAnt,
                               kernelUeGrpPrm.nBfLayers,
                               kernelUeGrpPrm.pBfLayerPrmCpu[0].tInfoSrsChEst.elemType,
                               type_to_cuphy_type<decltype(m_pStatDescrCpu->lambda)>::value,
                               launchCfg);

        assert(hetCfg.func == launchCfg.kernelNodeParamsDriver.func &&
               "Kernel selection must remain stable between batching and launch config finalization");

        kernelArgs.pDynDescr    = &m_pDynDescrGpu[hetCfgIdx];
        launchCfg.kernelArgs[0] = &kernelArgs.pStatDescr;
        launchCfg.kernelArgs[1] = &kernelArgs.pDynDescr;
        launchCfg.kernelNodeParamsDriver.kernelParams = &(launchCfg.kernelArgs[0]);
    }

    // Optional descriptor copy to GPU memory
    if(enableCpuToGpuDescrAsyncCpy)
    {
        m_batchedMemcpyHelperH2D.reset(); // resets indices so updateMemcpy starts populating the buffers from the beginning
        m_batchedMemcpyHelperH2D.updateMemcpy(m_pDynDescrGpu        , m_pDynDescrCpu        , sizeof(bfwCoefCompDynDescrArr_t)                                                      , cudaMemcpyHostToDevice, strm);
        m_batchedMemcpyHelperH2D.updateMemcpy(m_pHetCfgUeGrpMapGpu  , m_pHetCfgUeGrpMapCpu  , sizeof(decltype(m_pHetCfgUeGrpMapCpu))*CUPHY_BFW_COEF_COMP_N_MAX_HET_CFGS*m_nMaxUeGrps, cudaMemcpyHostToDevice, strm);
        m_batchedMemcpyHelperH2D.updateMemcpy(m_pKernelUeGrpPrmGpu  , m_pKernelUeGrpPrmCpu  , sizeof(bfwCoefCompKernelUeGrpPrm_t)*m_nMaxUeGrps                                      , cudaMemcpyHostToDevice, strm);
        m_batchedMemcpyHelperH2D.updateMemcpy(m_pKernelBfLayerPrmGpu, m_pKernelBfLayerPrmCpu, sizeof(bfwCoefCompKernelBfLayerPrm_t)*m_nMaxTotalLayers                               , cudaMemcpyHostToDevice, strm);
        cuphyStatus_t status = m_batchedMemcpyHelperH2D.launchBatchedMemcpy(strm);
        if (status != CUPHY_STATUS_SUCCESS)
        {
            NVLOGE_FMT(NVLOG_BFW, AERIAL_CUPHY_EVENT, "Launching batched memcpy for BFW returned an error");
            return status;
        }
    }
    return CUPHY_STATUS_SUCCESS;    
}

} // namespace bfw_coefComp
