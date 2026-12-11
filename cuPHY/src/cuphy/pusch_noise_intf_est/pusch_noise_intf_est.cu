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
 #include "cuComplex.h"
 #include <cooperative_groups.h>
 #include <cooperative_groups/reduce.h>
 #include <cooperative_groups/memcpy_async.h>
 #include <cuda/pipeline>
 #include "cuphy_kernel_util.cuh"
 #include "descrambling.cuh"
 #include "pusch_noise_intf_est.hpp"
 #include "type_convert.hpp"
 #include "utils.cuh"
 #include "nvlog.hpp"
 #include "cuphy.hpp"
 #include "constants.hpp"
 namespace cg = cooperative_groups;

 namespace pusch_noise_intf_est
 {
 // #define ENABLE_PROFILING
 // #define ENABLE_DEBUG
 // #define ENABLE_PRIME_WHILE_LOOP
 #define ENABLE_COMMON_DFTSOFDM_DESCRCODE_SUBROUTINE // if ENABLE_COMMON_DFTSOFDM_DESCRCODE_SUBROUTINE is defined, ENABLE_PRIME_WHILE_LOOP should not be defined. 

 // static constexpr uint32_t N_THREADS_PER_WARP = 32;
 // static constexpr float NOISE_REGULARIZER = 0.00001; //small noise regularizer corresponding to -50dB SNR
 
 /*VCAST_DONT_INSTRUMENT_START*/
 template <typename TElem>
 struct tensor_ref
 {
     TElem*         pAddr;
     const int32_t* strides;
 
     CUDA_BOTH
     tensor_ref(void* pAddr, const int32_t* pStrides) :
         pAddr(static_cast<TElem*>(pAddr)),
         strides(pStrides)
     {
     }
     CUDA_BOTH int offset(int i0) const
     {
         return (strides[0] * i0);
     }
     CUDA_BOTH int offset(int i0, int i1) const
     {
         return (strides[0] * i0) + (strides[1] * i1);
     }
     CUDA_BOTH int offset(int i0, int i1, int i2) const
     {
         return (strides[0] * i0) + (strides[1] * i1) + (strides[2] * i2);
     };
     CUDA_BOTH int offset(int i0, int i1, int i2, int i3) const
     {
         return (strides[0] * i0) + (strides[1] * i1) + (strides[2] * i2) + (strides[3] * i3);
     };
     CUDA_BOTH int offset(int i0, int i1, int i2, int i3, int i4) const
     {
         return (strides[0] * i0) + (strides[1] * i1) + (strides[2] * i2) + (strides[3] * i3) + (strides[4] * i4);
     };    
     // clang-format off
     CUDA_BOTH TElem&       operator()(int i0)                                 { return *(pAddr + offset(i0));                 }
     CUDA_BOTH TElem&       operator()(int i0, int i1)                         { return *(pAddr + offset(i0, i1));             }
     CUDA_BOTH TElem&       operator()(int i0, int i1, int i2)                 { return *(pAddr + offset(i0, i1, i2));         }
     CUDA_BOTH TElem&       operator()(int i0, int i1, int i2, int i3)         { return *(pAddr + offset(i0, i1, i2, i3));     }
     CUDA_BOTH TElem&       operator()(int i0, int i1, int i2, int i3, int i4) { return *(pAddr + offset(i0, i1, i2, i3, i4)); }
 
     CUDA_BOTH const TElem& operator()(int i0) const                                 { return *(pAddr + offset(i0));                 }
     CUDA_BOTH const TElem& operator()(int i0, int i1) const                         { return *(pAddr + offset(i0, i1));             }
     CUDA_BOTH const TElem& operator()(int i0, int i1, int i2) const                 { return *(pAddr + offset(i0, i1, i2));         }
     CUDA_BOTH const TElem& operator()(int i0, int i1, int i2, int i3) const         { return *(pAddr + offset(i0, i1, i2, i3));     }
     CUDA_BOTH const TElem& operator()(int i0, int i1, int i2, int i3, int i4) const { return *(pAddr + offset(i0, i1, i2, i3, i4)); }
 
     // clang-format on
 #if 0    
     if(std::is_const<TElem>::value) {
       CUDA_BOTH const TElem& operator()(int i0) const                         { return __ldg(addr + offset(i0));         }
       CUDA_BOTH const TElem& operator()(int i0, int i1) const                 { return __ldg(addr + offset(i0, i1));     }
       CUDA_BOTH const TElem& operator()(int i0, int i1, int i2) const         { return __ldg(addr + offset(i0, i1, i2)); }
       CUDA_BOTH const TElem& operator()(int i0, int i1, int i2, int i3) const { return __ldg(addr + offset(i0, i1, i2, i3)); }
     }
     else {
       CUDA_BOTH const TElem& operator()(int i0) const                         { return *(addr + offset(i0));         }
       CUDA_BOTH const TElem& operator()(int i0, int i1) const                 { return *(addr + offset(i0, i1));     }
       CUDA_BOTH const TElem& operator()(int i0, int i1, int i2) const         { return *(addr + offset(i0, i1, i2)); }
       CUDA_BOTH const TElem& operator()(int i0, int i1, int i2, int i3) const { return *(addr + offset(i0, i1, i2, i3)); }
     }
 #endif
 };
 
 template <typename T, int M>
 struct block_1D
 {
     T         data[M];
     CUDA_BOTH T& operator[](int idx) { return data[idx]; }
 };
 
 template <typename T, int M, int N>
 struct block_2D
 {
     T         data[M * N];
     CUDA_BOTH T& operator()(int m, int n) { return data[(n * M) + m]; }
 };
 
 template <typename T, int L, int M, int N>
 struct block_3D
 {
     T         data[L * M * N];
     CUDA_BOTH T& operator()(int l, int m, int n) { return data[((n * M) + m) * L + l]; }
 };
 
 // Partial specialization of block_1D to use shared memory pointers
 template <typename T, int M>
 struct block_1D<T*, M>
 {
     CUDA_BOTH block_1D(T* pData) :
         m_pData(pData){}; // static_assert(std::is_pointer<T>::value, "Must be a pointer type")
     block_1D()                    = delete;
     block_1D(block_1D const& blk) = delete;
     CUDA_BOTH block_1D& operator  =(block_1D const& block) { m_pData = block.m_pData; };
     ~block_1D()                   = default;
 
     CUDA_BOTH T&               operator[](int idx) { return m_pData[idx]; }
     static constexpr CUDA_BOTH size_t num_elem() { return M; }
 
 private:
     T* m_pData = nullptr;
 };
 
 // Partial specialization of block_2D to use shared memory pointers
 template <typename T, int M, int N>
 struct block_2D<T*, M, N>
 {
     CUDA_BOTH block_2D(T* pData) :
         m_pData(pData){};
     block_2D()                    = delete;
     block_2D(block_2D const& blk) = delete;
     CUDA_BOTH block_2D& operator  =(block_2D const& block) { m_pData = block.m_pData; };
     ~block_2D()                   = default;
 
     CUDA_BOTH T&               operator()(int m, int n) { return m_pData[(n * M) + m]; }
     static constexpr CUDA_BOTH size_t num_elem() { return M * N; }
 
 private:
     T* m_pData = nullptr;
 };
 
 // Partial specialization of block_3D to use shared memory pointers
 template <typename T, int L, int M, int N>
 struct block_3D<T*, L, M, N>
 {
     CUDA_BOTH block_3D(T* pData) :
         m_pData(pData){};
     block_3D()                    = delete;
     block_3D(block_3D const& blk) = delete;
     CUDA_BOTH block_3D& operator  =(block_3D const& block) { m_pData = block.m_pData; };
     ~block_3D()                   = default;
 
     CUDA_BOTH T&               operator()(int l, int m, int n) { return m_pData[((n * M) + m) * L + l]; }
     static constexpr CUDA_BOTH size_t num_elem() { return L * M * N; }
 
 private:
     T* m_pData = nullptr;
 };
 
 // clang-format off
 template <typename T> CUDA_BOTH_INLINE constexpr T     cuGet(uint32_t);
 template<>            CUDA_BOTH_INLINE constexpr float cuGet(uint32_t x) { return(float(x)); }
 
 template <typename T> CUDA_BOTH_INLINE T         cuGet(int);
 template<>            CUDA_BOTH_INLINE float     cuGet(int x) { return(float(x)); }
 template<>            CUDA_BOTH_INLINE cuComplex cuGet(int x) { return(make_cuComplex(float(x), 0.0f)); }
 
 template <typename T> CUDA_BOTH_INLINE T         cuGet(float);
 template<>            CUDA_BOTH_INLINE cuComplex cuGet(float x) { return(make_cuComplex(x, 0.0f)); }
 
 template <typename T> CUDA_BOTH_INLINE T         cuGet(float,float);
 template <>           CUDA_BOTH_INLINE cuComplex cuGet<cuComplex>(float x, float y) { return make_cuComplex(x,y); }
 
 static CUDA_BOTH_INLINE float     cuReal(cuComplex x) { return(cuCrealf(x)); }
 // static CUDA_BOTH_INLINE float     cuImag(cuComplex x) { return(cuCimagf(x)); }
 static CUDA_BOTH_INLINE cuComplex cuConj(cuComplex x) { return(cuConjf(x)); }
 
 static CUDA_BOTH_INLINE cuComplex operator-(cuComplex x, cuComplex y) { return(cuCsubf(x, y)); }
 
 static CUDA_BOTH_INLINE cuComplex operator+=(cuComplex &x, cuComplex y) { x = cuCaddf(x, y); return x; };

 static CUDA_BOTH_INLINE cuComplex operator*(cuComplex x, float y)       { return(make_cuComplex(cuCrealf(x)*y, cuCimagf(x)*y)); }
 // static CUDA_BOTH_INLINE cuComplex operator*(cuComplex x, double y)      { return(make_cuComplex(static_cast<float>(cuCrealf(x)*y), static_cast<float>(cuCimagf(x)*y))); }
 static CUDA_BOTH_INLINE cuComplex operator*(cuComplex x, cuComplex y)   { return(cuCmulf(x, y)); }

 // static CUDA_BOTH_INLINE cuComplex operator/(cuComplex x, float y)       { return(make_cuComplex(cuCrealf(x)/y, cuCimagf(x)/y)); }
 // clang-format on
 /*VCAST_DONT_INSTRUMENT_END*/
 
 template <typename T>
 CUDA_BOTH_INLINE constexpr T div_round_up(T val, T divide_by)
 {
     return ((val + (divide_by - 1)) / divide_by);
 } 

 template <typename T, T divide_by>
 CUDA_BOTH_INLINE constexpr T div_round_up_constexpr_denom(T val)
 {
     return ((val + (divide_by - 1)) / divide_by);
 }
 
static __device__ __constant__ int8_t d_phi_6[30][6];

static __device__ __constant__ int8_t d_phi_12[30][12];

static __device__ __constant__ int8_t d_phi_18[30][18];

static __device__ __constant__ int8_t d_phi_24[30][24];

#ifdef ENABLE_PRIME_WHILE_LOOP
    static __device__ __constant__ uint16_t d_primeNums[303];
    static uint16_t                         primeNums[303] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199,211,223,227,229,233,239,241,251,257,263,269,271,277,281,283,293,307,311,313,317,331,337,347,349,353,359,367,373,379,383,389,397,401,409,419,421,431,433,439,443,449,457,461,463,467,479,487,491,499,503,509,521,523,541,547,557,563,569,571,577,587,593,599,601,607,613,617,619,631,641,643,647,653,659,661,673,677,683,691,701,709,719,727,733,739,743,751,757,761,769,773,787,797,809,811,821,823,827,829,839,853,857,859,863,877,881,883,887,907,911,919,929,937,941,947,953,967,971,977,983,991,997,1009,1013,1019,1021,1031,1033,1039,1049,1051,1061,1063,1069,1087,1091,1093,1097,1103,1109,1117,1123,1129,1151,1153,1163,1171,1181,1187,1193,1201,1213,1217,1223,1229,1231,1237,1249,1259,1277,1279,1283,1289,1291,1297,1301,1303,1307,1319,1321,1327,1361,1367,1373,1381,1399,1409,1423,1427,1429,1433,1439,1447,1451,1453,1459,1471,1481,1483,1487,1489,1493,1499,1511,1523,1531,1543,1549,1553,1559,1567,1571,1579,1583,1597,1601,1607,1609,1613,1619,1621,1627,1637,1657,1663,1667,1669,1693,1697,1699,1709,1721,1723,1733,1741,1747,1753,1759,1777,1783,1787,1789,1801,1811,1823,1831,1847,1861,1867,1871,1873,1877,1879,1889,1901,1907,1913,1931,1933,1949,1951,1973,1979,1987,1993,1997,1999};
#else
// d_primeNums[273] is a precalculated table of prime numbers per nPrb to avoid runtime search based on M_ZC implemented as a while loop when ENABLE_PRIME_WHILE_LOOP is not defined.
// M_ZC = N_DMRS_GRID_TONES_PER_PRB * nPrb;
    static __device__ __constant__ uint16_t d_primeNums[273]; 
    static uint16_t                         primeNums[273] = {5 ,11 ,17 ,23 ,29 ,31 ,41 ,47 ,53 ,59 ,61 ,71 ,73 ,83 ,89 ,89 ,101 ,107 ,113 ,113 ,113 ,131 ,137 ,139 ,149 ,151 ,157 ,167 ,173 ,179 ,181 ,191 ,197 ,199 ,199 ,211 ,211 ,227 ,233 ,239 ,241 ,251 ,257 ,263 ,269 ,271 ,281 ,283 ,293 ,293 ,293 ,311 ,317 ,317 ,317 ,331 ,337 ,347 ,353 ,359 ,359 ,367 ,373 ,383 ,389 ,389 ,401 ,401 ,409 ,419 ,421 ,431 ,433 ,443 ,449 ,449 ,461 ,467 ,467 ,479 ,479 ,491 ,491 ,503 ,509 ,509 ,521 ,523 ,523 ,523 ,541 ,547 ,557 ,563 ,569 ,571 ,577 ,587 ,593 ,599 ,601 ,607 ,617 ,619 ,619 ,631 ,641 ,647 ,653 ,659 ,661 ,661 ,677 ,683 ,683 ,691 ,701 ,701 ,709 ,719 ,719 ,727 ,733 ,743 ,743 ,751 ,761 ,761 ,773 ,773 ,773 ,787 ,797 ,797 ,809 ,811 ,821 ,827 ,829 ,839 ,839 ,839 ,857 ,863 ,863 ,863 ,881 ,887 ,887 ,887 ,887 ,911 ,911 ,919 ,929 ,929 ,941 ,947 ,953 ,953 ,953 ,971 ,977 ,983 ,983 ,991 ,997 ,997 ,1013 ,1019 ,1021 ,1031 ,1033 ,1039 ,1049 ,1051 ,1061 ,1063 ,1069 ,1069 ,1069 ,1091 ,1097 ,1103 ,1109 ,1109 ,1117 ,1123 ,1129 ,1129 ,1129 ,1151 ,1153 ,1163 ,1163 ,1171 ,1181 ,1187 ,1193 ,1193 ,1201 ,1201 ,1217 ,1223 ,1229 ,1231 ,1237 ,1237 ,1249 ,1259 ,1259 ,1259 ,1277 ,1283 ,1289 ,1291 ,1301 ,1307 ,1307 ,1319 ,1321 ,1327 ,1327 ,1327 ,1327 ,1327 ,1361 ,1367 ,1373 ,1373 ,1381 ,1381 ,1381 ,1399 ,1409 ,1409 ,1409 ,1427 ,1433 ,1439 ,1439 ,1451 ,1453 ,1459 ,1459 ,1471 ,1481 ,1487 ,1493 ,1499 ,1499 ,1511 ,1511 ,1523 ,1523 ,1531 ,1531 ,1543 ,1553 ,1559 ,1559 ,1571 ,1571 ,1583 ,1583 ,1583 ,1601 ,1607 ,1613 ,1619 ,1621 ,1627 ,1637};
#endif

#ifndef ENABLE_COMMON_DFTSOFDM_DESCRCODE_SUBROUTINE
static inline __device__ float2 gen_pusch_dftsofdm_descrcode(uint16_t M_ZC, uint16_t rIdx, int u, int v, uint16_t nPrb)
{
    float2 descrCode;
    if(M_ZC < 36)
    {
        if(rIdx < M_ZC)
        {
            switch(M_ZC)
            {
            case 6: {
                descrCode.x =(float)cos(M_PI * (d_phi_6[u][rIdx]) / 4.0f);
                descrCode.y= (float)sin(M_PI * (d_phi_6[u][rIdx]) / 4.0f);
                break;
            }
            case 12: {
                descrCode.x =(float)cos(M_PI * (d_phi_12[u][rIdx]) / 4.0f);
                descrCode.y= (float)sin(M_PI * (d_phi_12[u][rIdx]) / 4.0f);
                break;
            }
            case 18: {
                descrCode.x =(float)cos(M_PI * (d_phi_18[u][rIdx]) / 4.0f);
                descrCode.y= (float)sin(M_PI * (d_phi_18[u][rIdx]) / 4.0f);
                break;
            }
            case 24: {
                descrCode.x =(float)cos(M_PI * (d_phi_24[u][rIdx]) / 4.0f);
                descrCode.y= (float)sin(M_PI * (d_phi_24[u][rIdx]) / 4.0f);
                break;
            }
            case 30: {
                descrCode.x =(float)cos(M_PI * (u + 1) * (rIdx + 1) * (rIdx + 2) / 31.0f);
                descrCode.y= (float)(-sin(M_PI * (u + 1) * (rIdx + 1) * (rIdx + 2) / 31.0f));
                break;
            }  
            } 
        }
    }
    else 
    {
    #ifdef ENABLE_PRIME_WHILE_LOOP
        int idx = 0;
        while(M_ZC > d_primeNums[idx])
        {
            idx++;
        }
        idx--;
        uint16_t d_primeNum = d_primeNums[idx];
    #else
        uint16_t d_primeNum = d_primeNums[nPrb-1];
    #endif
        float qbar = d_primeNum * (u + 1) / 31.0f;
        float q    = (int)(qbar + 0.5f) + (v * (((int)(2 * qbar) & 1) * -2 + 1));
        uint32_t m = rIdx % d_primeNum;
        descrCode.x =(float)cos(M_PI * q * m * (m + 1) / d_primeNum);
        descrCode.y= (float)(-sin(M_PI * q * m * (m + 1) / d_primeNum));
    }
    return descrCode;
}
#endif


// #define ENABLE_DEBUG

// Inplace lower triangular Cholesky factorization (output matrix overwrites input matrix)
// 1. Parallelism: Assumes atleast (matInOrder - 1) threads per PRB since the rows of triL below diagonal are  
// computed in-parallel (iterations over columns).
// 2. The function does not produce the lower triangular Cholesky factor in the conventional sense. 2a and 2b below 
// describe how the output differs from lower triangular Cholesky matrix.
// 2a. The inverse of the diagonal elements are stored in the output Cholesky factor to avoid its
// recomputation (i.e. repeating the divide operation) in triLInv
// 2b. To enable in-place and in-parallel (along columns) compute of the inverse of the Cholesky factor
// in triLInv, the lower triangular Cholesky factor elements are also stored in the upper triangular section 
// so that triL(i,j) = triL(j,i) (i.e. at their reflected locations along the diagonal)
template <typename TCompute>
__device__ void cholFactor(cg::thread_block const&                                   thisThrdBlk,
                           bool                                                      thrdActive,
                           uint32_t                                                  perPrbThrdIdx,
                           uint32_t                                                  matInOrder, // matrix order = # of rows = # of rows
                           tensor_ref<typename complex_from_scalar<TCompute>::type>& tMatInOut)  // input must be hermitian symmetric
{
    typedef typename complex_from_scalar<TCompute>::type TComplexCompute;
    tensor_ref<TComplexCompute>& tHermSymMat = tMatInOut;
    tensor_ref<TComplexCompute>& tTriLMat    = tMatInOut;

    // Iterate through the columns of input matrix
    for(int32_t j = 0; j < matInOrder; ++j)
    {
        // Step 1: Compute diagonal element of j-th column
        // One thread active per PRB
        if(thrdActive && (0 == perPrbThrdIdx))
        {
            // Sum of the squared absolute values upto the diagonal element in the j-th row in matrix Lw
            TCompute sumAbsSqr = cuGet<TCompute>(0);
            for(int32_t k = 0; k <= j - 1; ++k)
            {
                TComplexCompute triLMat_jk = tTriLMat(j, k);
                sumAbsSqr += cuReal(triLMat_jk*cuConj(triLMat_jk));
            }
            TCompute matIn_jj = cuReal(tHermSymMat(j, j));
            TCompute triLMat_jj = sqrtf(matIn_jj - sumAbsSqr);

            // Note: Save inverse of diagonal and not the diagonal directly.
            // Inverse used in computation of rest of lower diagonal column elements and used in 
            tTriLMat(j, j) = cuGet<TComplexCompute>(cuGet<TCompute>(1) / triLMat_jj);

#ifdef ENABLE_DEBUG
            printf("cuPHY::Pusch::noiseIntfEstKernel::cholFactor: TriL[%02d][%02d][%03d] = %015.12f + %015.12f HermSymMat = %015.12f sumAbsSqr = %010.7f triLMat_jj = %010.7f threadIdx (%d %d %d) blockIdx (%d %d %d)\n", j, j, prbIdx, cuReal(tTriLMat(j, j, prbIdx)), cuImag(tTriLMat(j, j, prbIdx)), matIn_jj, sumAbsSqr, triLMat_jj, threadIdx.x, threadIdx.y, threadIdx.z, blockIdx.x, blockIdx.y, blockIdx.z);
#endif // ENABLE_DEBUG
        }
        __syncthreads();
    
        // Step 2: Compute rest of the elements below diagonal of j-th column (i.e. i = j+1 row onwards) in parallel
        // (matInOrder - j - 1) threads active per PRB
        if(thrdActive && (perPrbThrdIdx > j))
        {
            int32_t i = perPrbThrdIdx;
            TComplexCompute matIn_ij = tHermSymMat(i, j);
            TComplexCompute sum = cuGet<TComplexCompute>(0);
            for(int32_t k = 0; k <= j-1; ++k)
            {
                TComplexCompute triLMat_ik = tTriLMat(i, k);
                TComplexCompute triLMat_jk = tTriLMat(j, k);
                sum += triLMat_ik * cuConj(triLMat_jk);
            }
            tTriLMat(i, j) = (matIn_ij - sum) * tTriLMat(j, j);

            // Save the element in upper triangular portion for use later in parallel inverse computation
            tTriLMat(j, i) = tTriLMat(i, j);

#ifdef ENABLE_DEBUG
            printf("cuPHY::Pusch::noiseIntfEstKernel::cholFactor: TriL[%02d][%02d][%03d] = %015.12f + %015.12f sum = %015.12f + %015.12f tHermSymMat = %015.12f + %015.12f triLMat_jj_inv = %015.12f\n", i, j, prbIdx, cuReal(tTriLMat(i, j, prbIdx)), cuImag(tTriLMat(i, j, prbIdx)), cuReal(sum), cuImag(sum), cuReal(matIn_ij), cuImag(matIn_ij),  cuReal(tTriLMat(j, j, prbIdx)));
#endif // ENABLE_DEBUG
        }
        __syncthreads();
    }
}

// Inplace computation of the inverse of lower triangular matrix (Output matrix overwrites input matrix)
// 1. Parallelism: Assumes atleast matInOrder threads per PRB since the columns of triLInv are computed in-parallel (iterations over rows).
// 2. Input matrix assumption: Diagonal elements are expected to contain the inverse of the diagonal elements of the Cholesky factor
// 3. Input matrix assumption: The upper triangular portion of the matrix (normally 0) is assumed to contain a reflection of the lower 
// triangular portion to aid in-place and in-parallel computation
template <typename TCompute>
__device__ void triLInv(cg::thread_block const&                                   thisThrdBlk,
                        bool                                                      thrdActive,
                        uint32_t                                                  perPrbThrdIdx,
                        uint32_t                                                  matInOrder,    // matrix order = # of rows = # of rows
                        tensor_ref<typename complex_from_scalar<TCompute>::type>& tTriLMatInOut) // input/output matrix
{
    typedef typename complex_from_scalar<TCompute>::type TComplexCompute;
    tensor_ref<TComplexCompute>& tTriLMat    = tTriLMatInOut;
    tensor_ref<TComplexCompute>& tTriLInvMat = tTriLMatInOut;

    uint32_t j = perPrbThrdIdx;

    // Skip Step 1 since the inverse of diagonal elements are assumed to be pre-compued in the input
#if 0    
    // Step 1: Compute all the diagonal elements of the inverse matrix (which is simply inverse of input diagonal elements)
    if(thrdActive)
    {
        TCompute triLMat_jj = cuReal(tTriLMat(j, j));
        TCompute triLMat_jj_inv = cuGet<TCompute>(1)/triLMat_jj;
        tTriLInvMat(j, j) = cuGet<TComplexCompute>(triLMat_jj_inv);
    }
    thisThrdBlk.sync();
#endif

    // Step 2: Compute the columns of triLInvMat in parallel with each column calculated by iterating row-by-row
    if(thrdActive)
    {
        // Note: iteration count starts at j + 1 (versus j) since diagonal element is already available in the input or computed by step 1
        for(int32_t i = j + 1; i < matInOrder; ++i)
        {
            TComplexCompute sum = cuGet<TComplexCompute>(0);
            for(int32_t k = j; k <= i - 1; ++k)
            {
                // Note: reads from upper triangular portion
                TComplexCompute triLMat_ik = tTriLMat(k, i);

                // Note: Assumes that the diagonal locations tTriLMat(j, j) contain the inverse of the diagonal
                TComplexCompute triLInvMat_kj = tTriLInvMat(k, j);
                sum += triLMat_ik * triLInvMat_kj;
            }
            TComplexCompute triLInvMat_ij = sum * (cuGet<TCompute>(-1) * cuReal(tTriLInvMat(i, i)));
            tTriLInvMat(i, j) = triLInvMat_ij;
#ifdef ENABLE_DEBUG
            printf("cuPHY::Pusch::noiseIntfEstKernel::triLInv: TriLInv[%02d][%02d] = %015.12f + %015.12f sum = %015.12f + %015.12f triLMat_jj_inv = %015.12f\n", i, j, cuReal(tTriLInvMat(i, j)), cuImag(tTriLInvMat(i, j)), cuReal(sum), cuImag(sum), cuReal(tTriLInvMat(i, i)));
#endif // ENABLE_DEBUG
        }
    }
    __syncthreads();
}

// Assumes atleast matInOrder threads per PRB
// All computations occur inplace in tMatIn (which could be in shared memory).
// Final result is copied to tTriLInvMat
template <typename TCompute,
          typename TStorageOut>
__device__ void cholFactorInv(uint32_t                                                     startPrb,
                              uint32_t                                                     matInOrder, // matrix order = # of rows = # of rows
                              tensor_ref<typename complex_from_scalar<TCompute>::type>&    tMatIn,     // must be hermitian symmetric
                              tensor_ref<typename complex_from_scalar<TStorageOut>::type>& tTriLInvMat)
{
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    cg::thread_block const& thisThrdBlk = cg::this_thread_block();
    const uint32_t thrdIdx = thisThrdBlk.thread_rank();

    uint32_t perPrbThrdIdx = thrdIdx % matInOrder;
    uint32_t relPrbIdx = thrdIdx / matInOrder;

    // thrdActive ensures that PRB index is within limits and perPrbThrdIdx is within dimensions of input matrix
    // This function assumes that tMatIn contains only a single 2D covariance matrix and thus relPrbIdx
    // must be 0 for the thread to be active.
    bool thrdActive = (relPrbIdx < 1) && (perPrbThrdIdx < matInOrder) ?
                      true : false;

#ifdef ENABLE_DEBUG
    if(0 == thrdIdx)
    {
        printf("cuPHY::Pusch::noiseIntfEstKernel::cholFactorInv: ueGrpIdx %d prbGrpIdx %d thrdActive %u relPrbIdx %u prbIdx %u nPrbThisThrdBlk %u perPrbThrdIdx %u matInOrder %u\n", blockIdx.y, blockIdx.x, thrdActive, relPrbIdx, prbIdx, nPrbThisThrdBlk, perPrbThrdIdx, matInOrder);
    }
#endif // ENABLE_DEBUG

    cholFactor<TCompute>(thisThrdBlk, thrdActive, perPrbThrdIdx, matInOrder, tMatIn);
    triLInv<TCompute>(thisThrdBlk, thrdActive, perPrbThrdIdx, matInOrder, tMatIn);

    // Write out resulting lower triangular matrix from input matrix (potentially in shared memory) to output matrix
    // (potentially in global memory)
    for (uint32_t tid = thrdIdx; tid < matInOrder*matInOrder; tid += thisThrdBlk.size())
    {
        const uint32_t colIdx = tid / matInOrder;
        const uint32_t rowIdx = tid - colIdx  * matInOrder;
        if (rowIdx >= colIdx) {
            tTriLInvMat(rowIdx, colIdx, startPrb) = type_convert<TComplexStorageOut>(tMatIn(rowIdx, colIdx));
        } else {
            tTriLInvMat(rowIdx, colIdx, startPrb) = cuGet<TComplexStorageOut>(0);
        }
    }

    __syncthreads();
}

// Warp synchronization avoids CTA-wide column barriers and idle threads at small orders.
// This is a tuning limit, not the generic solver's limit (32); fixed 8Rx uses its own helper.
static constexpr uint32_t CHOL_WARP_CONCURRENT_MAX_ORDER = 8;

// Orders 1-3 retain the CTA solver: enabling them showed no measurable gain on TV 7887.
static constexpr uint32_t CHOL_WARP_CONCURRENT_MIN_ORDER = 4;
static constexpr bool noiseIntfEstUseWarpConcurrentChol(uint32_t matOrder)
{
    return (matOrder >= CHOL_WARP_CONCURRENT_MIN_ORDER) && (matOrder <= CHOL_WARP_CONCURRENT_MAX_ORDER);
}

// Warp-synchronous, concurrent inversion of the independent per-PRB Hermitian
// positive-definite covariance matrices held contiguously in shared memory
// (matrix relPrbIdx at smemMatBase + relPrbIdx*matInOrder*matInOrder). Each matrix
// is solved by its own group of matInOrder consecutive lanes, so several PRBs are
// factored/inverted at once with the same warp-level parallelism the earlier
// covariance stage used, instead of one-after-another on a single active-thread set.
// Column-step ordering uses __syncwarp() rather than block-wide __syncthreads().
//
// Thread mapping: matrices are laid out WARP-LOCALLY, never straddling a warp
// boundary, so each warp orders only its own matrices with __syncwarp():
//
//   matsPerWarp   = WARP_SIZE / matInOrder            (lanes beyond matsPerWarp*matInOrder idle)
//   localMatIdx   = lane / matInOrder                 (lane = thrdIdx % WARP_SIZE)
//   perPrbThrdIdx = lane % matInOrder
//   relPrbIdx     = round*matsPerRound + warpIdx*matsPerWarp + localMatIdx
//
// The block sweeps matsPerRound = nWarps*matsPerWarp matrices per round; every lane
// of the block executes the same number of rounds (inactive lanes simply predicate
// their work off), so __syncwarp() stays convergent.
//
// REQUIREMENT: matInOrder <= WARP_SIZE (a single matrix must fit in one warp).
// Callers use the block-cooperative cholFactorInv() above that limit.
//
// MAT_ORDER_CT: matrix order when known at build time (0 => use the runtime argument).
// Supplying it lets the per-lane index math (WARP_SIZE/order, lane/order, lane%order)
// constant-fold instead of emitting runtime integer divisions.
template <typename TCompute,
          typename TStorageOut,
          uint32_t MAT_ORDER_CT = 0>
__device__ __forceinline__ void cholFactorInvWarpConcurrent(
    uint32_t                                                     startPrbBase,
    uint32_t                                                     nPrbThisThrdBlk,
    uint32_t                                                     matInOrderRt,
    typename complex_from_scalar<TCompute>::type*                smemMatBase,
    const int32_t*                                               matStrides,
    tensor_ref<typename complex_from_scalar<TStorageOut>::type>& tTriLInvMat)
{
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    constexpr uint32_t WARP_SZ = 32;

    const uint32_t matInOrder = (MAT_ORDER_CT != 0) ? MAT_ORDER_CT : matInOrderRt;

    const uint32_t thrdIdx   = cg::this_thread_block().thread_rank();
    const uint32_t blockSize = cg::this_thread_block().size();

    // Warp-local matrix placement: a matrix never straddles a warp boundary.
    const uint32_t matsPerWarp   = WARP_SZ / matInOrder;   // >= 1 (matInOrder <= WARP_SZ)
    const uint32_t warpIdx       = thrdIdx / WARP_SZ;
    const uint32_t lane          = thrdIdx % WARP_SZ;
    const uint32_t localMatIdx   = lane / matInOrder;
    const uint32_t perPrbThrdIdx = lane % matInOrder;
    const bool     isSolverLane  = (localMatIdx < matsPerWarp);

    const uint32_t nWarps       = (blockSize + WARP_SZ - 1) / WARP_SZ;
    const uint32_t matsPerRound = nWarps * matsPerWarp;

    // A warp whose first-round matrix range begins past the batch cannot acquire work in a
    // later round. The helper has no CTA-wide barriers, so it may leave independently.
    if (warpIdx * matsPerWarp >= nPrbThisThrdBlk) { return; }

    // One round solves matsPerRound matrices. roundBase is lane-independent, so every
    // lane of the block runs the same number of rounds and __syncwarp() stays convergent.
    auto solveRound = [&](const uint32_t roundBase)
    {
        const uint32_t relPrbIdx  = roundBase + warpIdx * matsPerWarp + localMatIdx;
        const bool     thrdActive = isSolverLane && (relPrbIdx < nPrbThisThrdBlk);
        const uint32_t matSlot    = thrdActive ? relPrbIdx : 0; // keep the view in range when idle

        // Per-lane-group view of this PRB's matrix (only dereferenced when thrdActive).
        tensor_ref<TComplexCompute> L(smemMatBase + matSlot * matInOrder * matInOrder, matStrides);

        // Cholesky factorization (mirrors cholFactor()); __syncwarp() outside every
        // predicated region so all lanes of the warp reach each barrier.
        for(int32_t j = 0; j < static_cast<int32_t>(matInOrder); ++j)
        {
            if(thrdActive && (0 == perPrbThrdIdx))
            {
                TCompute sumAbsSqr = cuGet<TCompute>(0);
                for(int32_t k = 0; k <= j - 1; ++k)
                {
                    TComplexCompute triLMat_jk = L(j, k);
                    sumAbsSqr += cuReal(triLMat_jk * cuConj(triLMat_jk));
                }
                TCompute triLMat_jj = sqrtf(cuReal(L(j, j)) - sumAbsSqr);
                L(j, j) = cuGet<TComplexCompute>(cuGet<TCompute>(1) / triLMat_jj);
            }
            __syncwarp();

            if(thrdActive && (perPrbThrdIdx > static_cast<uint32_t>(j)))
            {
                int32_t         i        = static_cast<int32_t>(perPrbThrdIdx);
                TComplexCompute matIn_ij = L(i, j);
                TComplexCompute sum      = cuGet<TComplexCompute>(0);
                for(int32_t k = 0; k <= j - 1; ++k)
                {
                    sum += L(i, k) * cuConj(L(j, k));
                }
                TComplexCompute triLMat_ij = (matIn_ij - sum) * L(j, j);
                L(i, j) = triLMat_ij;
                L(j, i) = triLMat_ij; // reflect into upper triangle
            }
            __syncwarp();
        }

        // Inverse of the lower-triangular factor (mirrors triLInv()); each active lane
        // computes one column of the inverse in place.
        if(thrdActive)
        {
            const uint32_t j = perPrbThrdIdx;
            for(int32_t i = static_cast<int32_t>(j) + 1; i < static_cast<int32_t>(matInOrder); ++i)
            {
                TComplexCompute sum = cuGet<TComplexCompute>(0);
                for(int32_t k = static_cast<int32_t>(j); k <= i - 1; ++k)
                {
                    sum += L(k, i) * L(k, j); // upper triangle holds reflected factor
                }
                L(i, j) = sum * (cuGet<TCompute>(-1) * cuReal(L(i, i)));
            }
        }
        __syncwarp();

        // Write out each PRB's whitening factor: lower triangle (incl. diagonal) =
        // L^{-1}, upper triangle = 0. Distribute the matInOrder^2 elements across the
        // group's lanes.
        if(thrdActive)
        {
            const uint32_t startPrb = startPrbBase + relPrbIdx;
            for(uint32_t e = perPrbThrdIdx; e < matInOrder * matInOrder; e += matInOrder)
            {
                const uint32_t colIdx = e / matInOrder;
                const uint32_t rowIdx = e - colIdx * matInOrder;
                if(rowIdx >= colIdx)
                {
                    tTriLInvMat(rowIdx, colIdx, startPrb) = type_convert<TComplexStorageOut>(L(rowIdx, colIdx));
                }
                else
                {
                    tTriLInvMat(rowIdx, colIdx, startPrb) = cuGet<TComplexStorageOut>(0);
                }
            }
        }
        __syncwarp();
    };

    // One round covers every configuration launched today (warp-aligned:
    // matsPerRound = nWarps*(WARP_SIZE/order) >= nPrbThisThrdBlk), but that bound is not visible to
    // the compiler. #pragma unroll 1 keeps solveRound() emitted once rather than peeling a second
    // copy for the single-round case; the loop costs one extra compare on that hot path.
    #pragma unroll 1
    for(uint32_t roundBase = 0; roundBase < nPrbThisThrdBlk; roundBase += matsPerRound)
    {
        solveRound(roundBase);
    }
}

// Shared noise/interference covariance-shrinkage math.
//
// Both layouts apply the same numerically-sensitive arithmetic and differ only in thread mapping.
// These helpers take post-reduction scalars only, so there is one source of truth.
template <typename TCompute>
__device__ __forceinline__ TCompute noiseIntfShrinkageRho(uint8_t  eqCoeffAlgo,
                                                          TCompute trace_RwwRww,
                                                          TCompute sumNoisePwr,
                                                          uint8_t  nDmrsCdmGrpsNoData,
                                                          uint8_t  nDmrsSyms,
                                                          uint32_t nRxAnt)
{
    const TCompute T = (nDmrsCdmGrpsNoData == 1) ?
        (CUPHY_N_TONES_PER_PRB * nDmrsSyms / 2.0f) : (CUPHY_N_TONES_PER_PRB * nDmrsSyms);
    const TCompute trace_RwwSqr = sumNoisePwr * sumNoisePwr;   // (trace Rww)^2
    if (eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW)
    {
        // rho = ( (T-2)/T*trace(Rww*Rww) + trace(Rww)^2 ) / ( (T+2)*(trace(Rww*Rww) - trace(Rww)^2/nAnt) )
        return max(0.0f, min(1.0f, ((T-2.0f)/T*trace_RwwRww + trace_RwwSqr) / ((T+2.0f)*(trace_RwwRww - trace_RwwSqr/nRxAnt))));
    }
    else if (eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_OAS)
    {
        // rho = ( (1-2/nAnt)*trace(Rww*Rww) + trace(Rww)^2 ) / ( (T+1-2/nAnt)*(trace(Rww*Rww) - trace(Rww)^2/nAnt) )
        return max(0.0f, min(1.0f, ((1.0f-2.0f/nRxAnt)*trace_RwwRww + trace_RwwSqr) / ((T+1.0f-2.0f/nRxAnt)*(trace_RwwRww - trace_RwwSqr/nRxAnt))));
    }
    return static_cast<TCompute>(0.0f);
}

// Apply shrinkage to one covariance entry:  Rww' = (1-rho)*Rww + rho*(trace(Rww)/nAnt)*I
// (the regularizer is added only on the diagonal). rwwTrace is trace(Rww) for this PRB.
template <typename TComplexCompute, typename TCompute>
__device__ __forceinline__ TComplexCompute noiseIntfApplyShrinkage(TComplexCompute val,
                                                                   TCompute        rho,
                                                                   TCompute        rwwTrace,
                                                                   uint32_t        nRxAnt,
                                                                   bool            isDiag)
{
    const TCompute regularizer = isDiag ? rho*rwwTrace/nRxAnt : 0.0f;
    TComplexCompute out;
    out.x = (1.0f-rho)*val.x + regularizer;
    out.y = (1.0f-rho)*val.y;
    return out;
}

// Fixed-order factor consumer for the valid eight-receive-antenna geometry. Each covariance
// matrix is assigned to one warp. Shrinkage is deliberately fused at the first read of each raw
// lower-triangle entry: Cholesky never consumes the upper triangle, and every consumed entry is
// overwritten by its factor immediately afterwards. This retains noiseIntfApplyShrinkage's exact
// operation sequence without materializing a separately transformed covariance matrix.
template <typename TCompute,
          typename TStorageOut,
          uint32_t N_PRB_PER_THRD_BLK>
__device__ __forceinline__ void cholFactorInvOrder8(
    uint32_t                                                     startPrbBase,
    uint32_t                                                     nPrbThisThrdBlk,
    typename complex_from_scalar<TCompute>::type*                smemMatBase,
    tensor_ref<typename complex_from_scalar<TStorageOut>::type>& tTriLInvMat,
    bool                                                         applyShrinkage,
    const TCompute*                                              rhoAdaptive,
    const TCompute*                                              rwwTrace)
{
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    constexpr uint32_t MAT_ORDER = 8;
    constexpr uint32_t MAT_ELEMS = MAT_ORDER * MAT_ORDER;

    const uint32_t thrdIdx = cg::this_thread_block().thread_rank();
    const uint32_t warpIdx = thrdIdx >> 5;
    const uint32_t lane    = thrdIdx & 31;

    const uint32_t nWarps = cg::this_thread_block().size() / 32;
    // Only complete warps participate; each may process multiple PRBs.
    if (warpIdx >= nWarps) { return; }
    #pragma unroll 1
    for (uint32_t prbIdx = warpIdx; prbIdx < nPrbThisThrdBlk; prbIdx += nWarps)
    {
        TComplexCompute* const L = smemMatBase + prbIdx * MAT_ELEMS;
        const TCompute rho   = applyShrinkage ? rhoAdaptive[prbIdx] : static_cast<TCompute>(0.0f);
        const TCompute trace = applyShrinkage ? rwwTrace[prbIdx]    : static_cast<TCompute>(0.0f);

        #pragma unroll
        for (int32_t j = 0; j < static_cast<int32_t>(MAT_ORDER); ++j)
        {
            if (lane == 0)
            {
                TCompute sumAbsSqr = cuGet<TCompute>(0);
                #pragma unroll
                for (int32_t k = 0; k < j; ++k)
                {
                    const TComplexCompute triLMat_jk = L[j + MAT_ORDER*k];
                    sumAbsSqr += cuReal(triLMat_jk * cuConj(triLMat_jk));
                }
                TComplexCompute matIn_jj = L[j + MAT_ORDER*j];
                if (applyShrinkage)
                {
                    matIn_jj = noiseIntfApplyShrinkage<TComplexCompute, TCompute>(
                        matIn_jj, rho, trace, MAT_ORDER, true);
                }
                const TCompute triLMat_jj = sqrtf(cuReal(matIn_jj) - sumAbsSqr);
                L[j + MAT_ORDER*j] = cuGet<TComplexCompute>(cuGet<TCompute>(1) / triLMat_jj);
            }
            __syncwarp();

            if ((lane < MAT_ORDER) && (lane > static_cast<uint32_t>(j)))
            {
                const int32_t i = static_cast<int32_t>(lane);
                TComplexCompute matIn_ij = L[i + MAT_ORDER*j];
                if (applyShrinkage)
                {
                    matIn_ij = noiseIntfApplyShrinkage<TComplexCompute, TCompute>(
                        matIn_ij, rho, trace, MAT_ORDER, false);
                }
                TComplexCompute sum = cuGet<TComplexCompute>(0);
                #pragma unroll
                for (int32_t k = 0; k < j; ++k)
                {
                    sum += L[i + MAT_ORDER*k] * cuConj(L[j + MAT_ORDER*k]);
                }
                const TComplexCompute triLMat_ij = (matIn_ij - sum) * L[j + MAT_ORDER*j];
                L[i + MAT_ORDER*j] = triLMat_ij;
                L[j + MAT_ORDER*i] = triLMat_ij;
            }
            __syncwarp();
        }

        if (lane < MAT_ORDER)
        {
            const uint32_t j = lane;
            #pragma unroll
            for (int32_t i = static_cast<int32_t>(j) + 1; i < static_cast<int32_t>(MAT_ORDER); ++i)
            {
                TComplexCompute sum = cuGet<TComplexCompute>(0);
                #pragma unroll
                for (int32_t k = static_cast<int32_t>(j); k < i; ++k)
                {
                    sum += L[k + MAT_ORDER*i] * L[k + MAT_ORDER*j];
                }
                L[i + MAT_ORDER*j] = sum * (cuGet<TCompute>(-1) * cuReal(L[i + MAT_ORDER*i]));
            }
        }
        __syncwarp();

        const uint32_t startPrb = startPrbBase + prbIdx;
        #pragma unroll
        for (uint32_t e = lane; e < MAT_ELEMS; e += 32)
        {
            const uint32_t rowIdx = e % MAT_ORDER;
            const uint32_t colIdx = e / MAT_ORDER;
            tTriLInvMat(rowIdx, colIdx, startPrb) = (rowIdx >= colIdx) ?
                type_convert<TComplexStorageOut>(L[e]) : cuGet<TComplexStorageOut>(0);
        }
        // A one-PRB batch needs no round loop, regardless of the number of warps.
        if constexpr (N_PRB_PER_THRD_BLK == 1) { break; }
    }
}


// ---------------------------------------------------------------------------------------------
// Packed reads of the UE-group parameter block's small byte tables.
//
// The kernel reaches its parameters through the launch descriptor, so every field spelled inside
// the kernel body is a global load out of cuphyPuschRxUeGrpPrms_t. Two of those fields are byte
// tables that the hot loops index per iteration -- the layer->DMRS-port map and the DMRS symbol
// positions -- and each such index compiles to its own dependent global load. Both tables are
// fixed-size arrays whose entire extent fits in one 64-bit word, so they are fetched once, as a
// single load, and every later lookup is a register shift.
//
// The word-sized read is only taken when the array is provably word-aligned inside the parameter
// block; otherwise the byte-wise assembly below builds the identical word, so the packing is
// correct for any layout of cuphyPuschRxUeGrpPrms_t.
static constexpr uint32_t NOISE_INTF_PORT_TBL_BYTES = sizeof(cuphyPuschRxUeGrpPrms_t::dmrsPortIdxs);
static constexpr uint32_t NOISE_INTF_SYM_TBL_BYTES  = sizeof(cuphyPuschRxUeGrpPrms_t::dmrsSymLoc);
static_assert(NOISE_INTF_PORT_TBL_BYTES <= sizeof(uint64_t), "layer->port map must fit in one word");
static_assert(NOISE_INTF_SYM_TBL_BYTES  <= sizeof(uint32_t), "DMRS symbol position table must fit in one word");
// Both tables are packed one byte per entry (the lookups below shift by 8*index, and the byte-wise
// fallback assembles the word the same way), so the element type must stay single-byte. The
// PACKABLE predicates only constrain total size and alignment, not the element width.
static_assert(sizeof(cuphyPuschRxUeGrpPrms_t::dmrsPortIdxs[0]) == 1,
              "layer->port table is packed one byte per entry");
static_assert(sizeof(cuphyPuschRxUeGrpPrms_t::dmrsSymLoc[0]) == 1,
              "DMRS symbol position table is packed one byte per entry");

template <typename TWord, uint32_t NBYTES, bool PACKABLE>
__device__ __forceinline__ TWord noiseIntfPackByteTable(const uint8_t* __restrict__ p)
{
    if constexpr (PACKABLE)
    {
        return *reinterpret_cast<const TWord*>(p);
    }
    else
    {
        TWord w = 0;
        #pragma unroll
        for (uint32_t i = 0; i < NBYTES; ++i) { w |= static_cast<TWord>(p[i]) << (8 * i); }
        return w;
    }
}

// Both predicates hold for every build configuration today (ENABLE_20C and ENABLE_64C alike), so the
// single-load path is the one taken. Inserting a field earlier in that struct can flip a predicate to
// false. That would not impact correctness due to the fallback, but would reduce performance
// slightly (by ~1-2%).
static constexpr bool NOISE_INTF_PORT_TBL_PACKABLE =
    (NOISE_INTF_PORT_TBL_BYTES == sizeof(uint64_t)) &&
    (0 == (offsetof(cuphyPuschRxUeGrpPrms_t, dmrsPortIdxs) % alignof(uint64_t))) &&
    (0 == (alignof(cuphyPuschRxUeGrpPrms_t) % alignof(uint64_t)));
static constexpr bool NOISE_INTF_SYM_TBL_PACKABLE =
    (NOISE_INTF_SYM_TBL_BYTES == sizeof(uint32_t)) &&
    (0 == (offsetof(cuphyPuschRxUeGrpPrms_t, dmrsSymLoc) % alignof(uint32_t))) &&
    (0 == (alignof(cuphyPuschRxUeGrpPrms_t) % alignof(uint32_t)));

// Layer -> DMRS port attribute byte (grid/FOCC/TOCC bits), from the packed table.
__device__ __forceinline__ uint32_t noiseIntfPortIdx(uint64_t tbl, uint32_t layer)
{
    return static_cast<uint32_t>((tbl >> (8 * layer)) & 0xFFull);
}
// DMRS symbol index -> absolute OFDM symbol position, from the packed table.
__device__ __forceinline__ uint32_t noiseIntfSymPos(uint32_t tbl, uint32_t dmrsSymIdx)
{
    return (tbl >> (8 * dmrsSymIdx)) & 0xFFu;
}

// Compile-time gate for the warp-aligned layout: the antenna count must be known at build time and
// let one PRB's lanes fit in a warp with the covariance solve staying warp-scoped. nRxAnt==4 (4T4R)
// is the case that most benefits; every other antenna count uses the generic layout.
static constexpr bool noiseIntfEstUseWarpAligned(uint32_t nRxAnt) { return (nRxAnt == 4); }

// Per-instantiation launch bounds. NRXANT == 0 keeps the original (768,2) bounds (sized for 64
// antennas). The specialized instantiations have far smaller blocks, where (768,2) would cap them
// at ~42 registers and spill the gold-sequence generator, so the budget is sized to the actual
// block instead.
//
// Unknown/future architectures fall back to 64, which reproduces the register budget these kernels
// had before this tuning existed.
#if defined(__CUDA_ARCH__)
#if (__CUDA_ARCH__ == 750)
static constexpr uint32_t NOISE_INTF_MAX_WARPS_PER_SM = 32u;
#elif (__CUDA_ARCH__ == 860) || (__CUDA_ARCH__ == 870) || (__CUDA_ARCH__ == 890) || \
      (__CUDA_ARCH__ == 1200) || (__CUDA_ARCH__ == 1210)
static constexpr uint32_t NOISE_INTF_MAX_WARPS_PER_SM = 48u;
#else
static constexpr uint32_t NOISE_INTF_MAX_WARPS_PER_SM = 64u;
#endif

// The constant above and the two helpers below are compiled only in the device pass, hence the
// enclosing #if defined(__CUDA_ARCH__). nvcc does not evaluate __launch_bounds__ arguments during
// the host pass.
static constexpr uint32_t noiseIntfEstKernelMaxLaunchBoundsThreads(uint32_t nPrbPerBlk, uint32_t nRxAnt)
{
    if (noiseIntfEstUseWarpAligned(nRxAnt)) { return 32u * nPrbPerBlk; }
    // With a compile-time antenna count the CTA size is known exactly: noiseIntfEstLaunchGeo sizes
    // it at N_SC_PER_THRD_BLK*nRxAnt lanes per PRB. Only the runtime-antenna-count instantiation
    // needs the worst-case bound below.
    if (nRxAnt > 0) { return CUPHY_N_TONES_PER_PRB * nRxAnt * nPrbPerBlk; }
    // Runtime antenna count: bound by the widest legal configuration. No nPrbPerBlk factor --
    // the launch geometry keeps this instantiation at one PRB per CTA.
    return CUPHY_N_TONES_PER_PRB * MAX_N_ANTENNAS_SUPPORTED;
}
static constexpr uint32_t noiseIntfEstKernelMinLaunchBoundsBlocks(uint32_t nPrbPerBlk, uint32_t nRxAnt)
{
    // The original launch bounds was (768,2), so keep the same min block count when the
    // antenna count is not known at build time.
    if (0 == nRxAnt) { return 2u; }
    // Resident-threads/SM targets; regs/thread cap = 65536/target. This latency-bound kernel is
    // fastest with ~64 registers/thread at ~32 warps/SM for the warp-aligned layout: measured to
    // beat both maximal occupancy (more spills / fewer registers) and a larger register budget (too
    // little occupancy). The wider generic-layout CTAs spill at 42 registers, so they are given a
    // slightly lower occupancy target in exchange for a spill-free reconstruction stage.
    // Warp-aligned keeps its measured 1024-thread (64-register) target on every architecture.
    // The wider generic-layout CTAs take 3/4 of the architecture's warp ceiling: 1152 threads
    // (56 regs) on a 48-warp part, 1536 (42 regs) on a 64-warp part -- the latter being exactly
    // the budget those kernels had before, so 64-warp parts keep their original occupancy.
    const uint32_t THREADS_PER_SM_TARGET = noiseIntfEstUseWarpAligned(nRxAnt)
        ? 1024u
        : (3u * NOISE_INTF_MAX_WARPS_PER_SM * 32u / 4u);
    const uint32_t threads = noiseIntfEstKernelMaxLaunchBoundsThreads(nPrbPerBlk, nRxAnt);
    const uint32_t target  = THREADS_PER_SM_TARGET / threads;
    // Some architectures support 32 CTAs/SM, but all support 16 and that is already
    // a reasonable upper bound for this kernel.
    const uint32_t MAX_BLOCKS_PER_SM = 16;
    return std::max(1u, std::min(MAX_BLOCKS_PER_SM, target));
}
#endif // defined(__CUDA_ARCH__)

// Shared body for both layouts of the no-DFT-s-OFDM estimator -- the WARP_ALIGNED template
// parameter selects between them. lanesPerPrb and syncPrb below are the only two places the
// layouts actually diverge.
//
// WARP_ALIGNED: blockDim = (WARP_SIZE, N_PRB_PER_THRD_BLK, 1) and each PRB slice maps to exactly
// one warp (threadIdx.y selects the warp/PRB, threadIdx.x is the lane). The per-PRB (sc,ant) work
// beyond 32 lanes uses a lane-strided loop. If WARP_ALIGNED is false, a PRB occupies blockDim.x ==
// N_SC_PER_THRD_BLK*nRxAnt lanes.
//
// With NRXANT > 0 the antenna count is a compile-time constant, so shared-memory indexing uses
// constant strides. NRXANT == 0 keeps the runtime value.
//
// The two layouts scale and sum the reference in different orders, so they do not produce
// bit-for-bit identical results.
 template <typename TStorageIn,
           typename TDataRx,
           typename TStorageOut,
           typename TCompute,
          uint32_t N_DMRS_GRIDS_PER_PRB,
          uint32_t N_PRB_PER_THRD_BLK,
          uint8_t  DMRS_SYMBOL_IDX,
          uint8_t  NRXANT,                     // antenna count if known at build time, 0 => runtime value
          bool     WARP_ALIGNED>               // true => one PRB per warp (blockDim.x == WARP_SIZE)
__device__ __forceinline__ void noiseIntfEstNoDftSOfdmKernelInner(const puschRxNoiseIntfEstDynDescr_t& dynDescr)
  {
    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TDataRx>::type     TComplexDataRx;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;

    static_assert(2 == N_DMRS_GRIDS_PER_PRB, "DMRS grids per PRB other than 2 not supported");
    static_assert(!WARP_ALIGNED || (NRXANT > 0), "warp-aligned layout requires a compile-time antenna count");
    static_assert(((CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0 == DMRS_SYMBOL_IDX) || (CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT == DMRS_SYMBOL_IDX)), "Each kernel processes the first DMRS symbol for early-HARQ or all DMRS symbols for full-slot");

    static constexpr uint32_t PORT_IDX_FOCC_MSK = 0x1;
    static constexpr uint32_t PORT_IDX_GRID_MSK = 0x2;
    static constexpr uint32_t PORT_IDX_TOCC_MSK = 0x4;

    static constexpr uint32_t WARP_SIZE = 32;
    static constexpr uint32_t N_SC_PER_THRD_BLK = CUPHY_N_TONES_PER_PRB;                       // 12
    static constexpr uint32_t N_DMRS_GRID_TONES_PER_PRB = N_SC_PER_THRD_BLK / N_DMRS_GRIDS_PER_PRB;

    // Lanes cooperating on one PRB. WARP_ALIGNED packs a PRB into exactly one warp, so the
    // per-DMRS-symbol producer/consumer hand-offs use __syncwarp(); otherwise a PRB spans
    // blockDim.x (== N_SC_PER_THRD_BLK*nRxAnt) lanes across several warps and the hand-offs
    // need a block-wide barrier. Everything else about the two layouts is identical.
    const uint32_t lanesPerPrb = WARP_ALIGNED ? WARP_SIZE : blockDim.x;

    // Barrier across the lanes cooperating on one PRB.
    auto syncPrb = []() { if constexpr (WARP_ALIGNED) { __syncwarp(); } else { __syncthreads(); } };

    const uint32_t prbGrpIdx = blockIdx.x;
    const uint32_t ueGrpIdx  = blockIdx.y;
    const uint32_t lane      = threadIdx.x;               // lane within this PRB's lane group
    const uint32_t warpPrb   = threadIdx.y;               // this group's PRB slot within the block (== prbIdx)
    const uint32_t thrdIdx   = warpPrb * lanesPerPrb + lane;
    const uint32_t nThrds    = lanesPerPrb * N_PRB_PER_THRD_BLK;

    cg::thread_block const& thisThrdBlk = cg::this_thread_block();
    cg::thread_block_tile<WARP_SIZE> const& tile = cg::tiled_partition<WARP_SIZE>(thisThrdBlk);

    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[ueGrpIdx];

    // Antenna count: folded to a compile-time constant for the specialized instantiations
    // (so the shared-memory index math below constant-folds), runtime otherwise.
    const uint32_t nRxAnt = (NRXANT > 0) ? static_cast<uint32_t>(NRXANT)
                                         : static_cast<uint32_t>(drvdUeGrpPrms.nRxAnt);

    // Early exit for CTAs beyond this UE group's own block count. The grid is sized from the
    // largest PRB allocation in the launch, so such CTAs exist only when the allocations differ.
    if(blockIdx.x >= div_round_up_constexpr_denom<uint32_t, N_PRB_PER_THRD_BLK>(
                         static_cast<uint32_t>(drvdUeGrpPrms.nPrb))) { return; }

    // ------------------------------------------------------------------------------------------
    // Parameter prologue. Every value below is a global load out of the UE-group parameter block,
    // and the CTA cannot form the address of a single useful data load until they have landed. The
    // whole set is therefore issued as ONE batch of mutually independent loads: nothing here reads
    // a value produced by another load, so the CTA pays a single memory round trip rather than one
    // per dependent level.
    const uint32_t nPrb = drvdUeGrpPrms.nPrb;
    const uint16_t slotNum  = drvdUeGrpPrms.slotNum;
    const uint16_t startPrb = drvdUeGrpPrms.startPrb;
    const uint8_t nLayers = drvdUeGrpPrms.nLayers;
    const uint8_t dmrsMaxLen  = drvdUeGrpPrms.dmrsMaxLen;
    uint8_t nDmrsSyms;
    if constexpr (DMRS_SYMBOL_IDX==CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0) { nDmrsSyms = dmrsMaxLen; }
    else                                                                        { nDmrsSyms = drvdUeGrpPrms.nDmrsSyms; }
    const uint8_t  dmrsSymStart = 0;
    const uint8_t  dmrsSymStop  = nDmrsSyms;
    const uint16_t dmrsScrmId = drvdUeGrpPrms.dmrsScrmId;
    const uint8_t  nDmrsCdmGrpsNoData = drvdUeGrpPrms.nDmrsCdmGrpsNoData;
    const uint8_t   scid         = drvdUeGrpPrms.scid;
    const uint8_t eqCoeffAlgo = drvdUeGrpPrms.eqCoeffAlgo;

    // The two per-element configuration tables, fetched whole (one load each) instead of one
    // dependent byte load per loop iteration in the sweeps that consume them.
    const uint64_t portIdxTbl = noiseIntfPackByteTable<uint64_t, NOISE_INTF_PORT_TBL_BYTES,
                                                       NOISE_INTF_PORT_TBL_PACKABLE>(drvdUeGrpPrms.dmrsPortIdxs);
    const uint32_t dmrsSymTbl = noiseIntfPackByteTable<uint32_t, NOISE_INTF_SYM_TBL_BYTES,
                                                       NOISE_INTF_SYM_TBL_PACKABLE>(drvdUeGrpPrms.dmrsSymLoc);

    const bool noiseShrinkageFlag = (eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW ||
                                     eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_OAS);
    const bool noiseCovFlag = (eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC || noiseShrinkageFlag);

    const uint16_t startSc = startPrb * CUPHY_N_TONES_PER_PRB;

    const uint32_t nPrbProcessed       = prbGrpIdx * N_PRB_PER_THRD_BLK;
    const uint32_t startPrbThisThrdBlk = nPrbProcessed;
    const uint32_t absStartPrbThisThrdBlk = startPrb + startPrbThisThrdBlk;

    const int32_t nPrbRemaining = nPrb - nPrbProcessed;
    const int32_t nPrbThisThrdBlk = (nPrbRemaining <= static_cast<int32_t>(N_PRB_PER_THRD_BLK)) ? nPrbRemaining : static_cast<int32_t>(N_PRB_PER_THRD_BLK);

    // DMRS scrambling constants (identical to noiseIntfEstKernel).
    static constexpr uint32_t N_DMRS_GRID_TONES = N_DMRS_GRID_TONES_PER_PRB * N_PRB_PER_THRD_BLK;
    static constexpr uint32_t N_DMRS_SCR_BITS_PER_TONE = 2;
    static constexpr uint32_t N_DMRS_SCR_BITS = N_DMRS_SCR_BITS_PER_TONE * N_DMRS_GRID_TONES;
    static constexpr uint32_t N_DMRS_SCR_BITS_GEN_PER_THRD = 32;
    static constexpr uint32_t N_DMRS_SCR_WORDS = div_round_up_constexpr_denom<uint32_t, N_DMRS_SCR_BITS_GEN_PER_THRD>(N_DMRS_SCR_BITS) + 1;
    static constexpr uint32_t DMRS_SCR_FF = 0;
    static_assert(DMRS_SCR_FF % N_DMRS_SCR_BITS_PER_TONE == 0 &&
                  N_DMRS_SCR_BITS_GEN_PER_THRD % N_DMRS_SCR_BITS_PER_TONE == 0,
                  "DMRS start offsets must preserve bit-pair alignment");
    static_assert(N_DMRS_SCR_BITS + N_DMRS_SCR_BITS_GEN_PER_THRD - N_DMRS_SCR_BITS_PER_TONE <=
                  N_DMRS_SCR_WORDS * N_DMRS_SCR_BITS_GEN_PER_THRD,
                  "generated DMRS words must cover every valid bit pair at any start offset");
    const uint32_t dmrsScrSeqStartIdx = absStartPrbThisThrdBlk * N_DMRS_GRID_TONES_PER_PRB;
    const uint32_t dmrsScrStartBit = DMRS_SCR_FF + (dmrsScrSeqStartIdx * N_DMRS_SCR_BITS_PER_TONE);
    const uint32_t dmrsScrGenAlignedStartBit = (dmrsScrStartBit / N_DMRS_SCR_BITS_GEN_PER_THRD) * N_DMRS_SCR_BITS_GEN_PER_THRD;
    const uint32_t dmrsScrStartBitOffset = dmrsScrStartBit - dmrsScrGenAlignedStartBit;

    static constexpr TCompute RECIPROCAL_SQRT2 = 0.7071068f;
    static constexpr TCompute NOISE_EST_CORRECTION_DB = 0.5f;
    const TCompute dmrsScale = (2 == nDmrsCdmGrpsNoData) ? 1.4142135f : 1.0f;

    // Only the two input tensors are resolved here. The output tensors are resolved near
    // their point of use where the descriptor loads can be overlapped with the covariance solve.
    tensor_ref<const TComplexDataRx>    tDataRx      (drvdUeGrpPrms.tInfoDataRx.pAddr       , drvdUeGrpPrms.tInfoDataRx.strides);
    tensor_ref<const TComplexStorageIn> tHEst        (drvdUeGrpPrms.tInfoHEst.pAddr         , drvdUeGrpPrms.tInfoHEst.strides);

    // Load the strides into registers. Vectorized loads would in theory help here when
    // alignment allows, but previous testing has not shown a performance benefit.
    const int hStrAnt   = tHEst.strides[0];   // channel estimates: (nRxAnt, nLayers, nSc, nChEst)
    const int hStrLayer = tHEst.strides[1];
    const int hStrSc    = tHEst.strides[2];
    const int hStrChEst = tHEst.strides[3];
    const int dStrSc    = tDataRx.strides[0]; // received data: (nSc, nSym, nRxAnt)
    const int dStrSym   = tDataRx.strides[1];
    const int dStrAnt   = tDataRx.strides[2];

    // Resolve two addresses (power accumulator and completion counter) touched by every CTA near
    // exit. These are resolved early because otherwise there is no other kernel work with which
    // to hide the descriptor load latency.
#if USE_PUSCH_PER_UE_PREQ_NOISE_VAR
    const uint32_t noiseVarAccIdx = drvdUeGrpPrms.ueIdxs[0];
#else
    const uint32_t noiseVarAccIdx = ueGrpIdx;
#endif
    volatile TStorageOut* const pNoiseVarAcc =
        static_cast<volatile TStorageOut*>(drvdUeGrpPrms.tInfoNoiseVarPreEq.pAddr)
        + drvdUeGrpPrms.tInfoNoiseVarPreEq.strides[0] * noiseVarAccIdx;
    uint32_t* const pInterCtaSyncCnt =
        static_cast<uint32_t*>(drvdUeGrpPrms.tInfoNoiseIntfEstInterCtaSyncCnt.pAddr)
        + drvdUeGrpPrms.tInfoNoiseIntfEstInterCtaSyncCnt.strides[0] * ueGrpIdx;

    const uint32_t nUeGrpThrdBlksNeeded = div_round_up_constexpr_denom<uint32_t, N_PRB_PER_THRD_BLK>(nPrb);

    // Compile-time shared-memory layout: per-PRB slices with constant strides (matches the
    // nRxAnt-based allocation in noiseIntfEstLaunchGeo). Storing conventions:
    //   shRww[col*nRxAnt+row], shTxDmrs[layer*N_SC+sc], shNoiseIntfEst[sc*nRxAnt+ant].
    const uint32_t RWW_PER_PRB  = nRxAnt * nRxAnt;
    const uint32_t TXD_PER_PRB  = nRxAnt * N_SC_PER_THRD_BLK;   // nLayers <= nRxAnt
    const uint32_t NIE_PER_PRB  = nRxAnt * N_SC_PER_THRD_BLK;   // NIE = noise interference estimate
    const uint32_t DIAG_PER_PRB = nRxAnt;
    const uint32_t RWW_BASE  = 0;
    const uint32_t TXD_BASE  = RWW_BASE + RWW_PER_PRB  * N_PRB_PER_THRD_BLK;
    const uint32_t NIE_BASE  = TXD_BASE + TXD_PER_PRB  * N_PRB_PER_THRD_BLK;
    const uint32_t DIAG_BASE = NIE_BASE + NIE_PER_PRB  * N_PRB_PER_THRD_BLK;

    extern __shared__ TComplexCompute smemBlk[];
    TComplexCompute* const shRww  = smemBlk + RWW_BASE  + warpPrb * RWW_PER_PRB;
    TComplexCompute* const shTxD  = smemBlk + TXD_BASE  + warpPrb * TXD_PER_PRB;
    TComplexCompute* const shNIE  = smemBlk + NIE_BASE  + warpPrb * NIE_PER_PRB;
    TComplexCompute* const shDiag = smemBlk + DIAG_BASE + warpPrb * DIAG_PER_PRB;

    __shared__ TCompute shRhoAdaptive[N_PRB_PER_THRD_BLK];
    __shared__ TCompute shRwwTrace[N_PRB_PER_THRD_BLK];
    __shared__ uint32_t shScrWords[N_MAX_DMRS_SYMS][N_DMRS_SCR_WORDS];

    // Zero-init this PRB's Rww accumulator. Deliberately issued ahead of the gold-sequence
    // generation below so that the writes can retire during gold sequence generation and
    // we can share the gold sequence's block-wide barrier.
    #pragma unroll 1
    for (uint32_t e = lane; e < RWW_PER_PRB; e += lanesPerPrb) { shRww[e] = cuGet<TComplexCompute>(0); }

    // 1. Gold sequence generation (block-wide; the sequence spans all PRB slices of the block).
    //    Decompose by the compile-time N_DMRS_SCR_WORDS, never by the loaded nDmrsSyms: a runtime
    //    divisor costs an integer-division call serialized behind the descriptor load. Either
    //    ordering covers the same (symbol, word) pairs, one thread each, so the sequence is unchanged.
    for (uint32_t tid = thrdIdx; tid < N_DMRS_SCR_WORDS*nDmrsSyms; tid += nThrds)
    {
        const uint32_t dmrsSymIdx = dmrsSymStart + (tid / N_DMRS_SCR_WORDS);
        const uint32_t dmrsScrSeqWrWordIdx = tid % N_DMRS_SCR_WORDS;
        const uint32_t TWO_POW_17 = bit(17);
        uint32_t dmrsAbsSymIdx = noiseIntfSymPos(dmrsSymTbl, dmrsSymIdx);
        uint32_t cInit = TWO_POW_17 * (slotNum * OFDM_SYMBOLS_PER_SLOT + dmrsAbsSymIdx + 1) * (2 * dmrsScrmId + 1) + (2 * dmrsScrmId) + scid;
        cInit &= ~bit(31);
        shScrWords[dmrsSymIdx][dmrsScrSeqWrWordIdx] =
            descrambling::gold32(cInit, (dmrsScrGenAlignedStartBit + dmrsScrSeqWrWordIdx * N_DMRS_SCR_BITS_GEN_PER_THRD));
    }

    // Compacted per-CDM-grid layer lists: gridLayerLst{0,1} hold the indices of the layers
    // transmitted on grid 0 / grid 1, in increasing order, packed four bits per entry.
    //
    // A subcarrier only ever receives the layers of its own grid; the others contribute an
    // identically-zero DMRS symbol. Walking the compacted list instead of testing every layer
    // (a) halves the trip count whenever the layers are spread over both grids, and, more
    // importantly, (b) removes the data-dependent branch from the body of the gather.
    //
    // Alongside each list, occBits{0,1} record that list's per-entry cover-code flags: bit k is the
    // fOCC flag of list entry k and bit 8+k its tOCC flag. The reconstruction turns these into a
    // per-(lane, symbol) sign mask, which is the whole of the reference signal's layer dependence.
    static_assert(MAX_N_LAYERS_PUSCH <= 8, "4-bit-packed layer list holds at most 8 layers");
    uint32_t gridLayerLst0 = 0, gridLayerLst1 = 0;
    uint32_t gridLayerCnt0 = 0, gridLayerCnt1 = 0;
    // Each of occBits0 and occBits1 only use 16 bits, but no benefit observed by packing them into a 32-bit value
    uint32_t occBits0 = 0, occBits1 = 0;
    for (uint32_t l = 0; l < static_cast<uint32_t>(nLayers); ++l)
    {
        const uint32_t portIdx = noiseIntfPortIdx(portIdxTbl, l);
        const uint32_t occ = ((portIdx & PORT_IDX_FOCC_MSK) ? 0x001u : 0u)
                           | ((portIdx & PORT_IDX_TOCC_MSK) ? 0x100u : 0u);
        if (0 == (portIdx & PORT_IDX_GRID_MSK)) { gridLayerLst0 |= (l << (4*gridLayerCnt0)); occBits0 |= (occ << gridLayerCnt0); ++gridLayerCnt0; }
        else                                    { gridLayerLst1 |= (l << (4*gridLayerCnt1)); occBits1 |= (occ << gridLayerCnt1); ++gridLayerCnt1; }
    }

    __syncthreads();

    TCompute sumNoisePwrAllPrbs = 0.0f;

    // This warp processes PRB slot warpPrb.
    const uint32_t startPrbThisIter = startPrbThisThrdBlk + warpPrb;
    const uint32_t startScThisIter  = startPrbThisIter * CUPHY_N_TONES_PER_PRB;
    const bool     prbValid         = (startPrbThisIter < nPrb);

    // Subcarrier step of the antenna-major sweep used by the noise-free-pilot reconstruction
    // (stage 3 below). lanesPerPrb is a multiple of nRxAnt in both layouts and SC_PER_STEP is a
    // compile-time constant in each.
    static_assert(!WARP_ALIGNED || ((WARP_SIZE % (NRXANT ? NRXANT : 1)) == 0),
                  "warp-aligned layout requires nRxAnt to divide the warp size");
    static constexpr uint32_t SC_PER_STEP = WARP_ALIGNED ? (WARP_SIZE / (NRXANT ? NRXANT : 1))
                                                         : N_SC_PER_THRD_BLK;

    // Layers gathered per batch by the reconstruction below. A batch's channel-estimate loads
    // are mutually independent, so this is (together with the warp-aligned layout's slots per
    // lane) the number of loads a lane keeps in flight: it trades registers for memory-level
    // parallelism on the kernel's dominant load stream.
    static constexpr uint32_t GATHER_BATCH = 2;
    static_assert((4u * GATHER_BATCH) < 32u, "batched shift of the packed layer list must not overflow");
    // gridLayerLst0/1 are built above, in the shadow of the gold-sequence barrier.

    // 2. DMRS reference signal, in FACTORED form.
    //
    // 38.211 6.4.1.1.3 builds the reference of layer l at subcarrier sc of symbol sym as
    //
    //     txd(l, sc, sym) = scrSeq(sc, sym) * dmrsScale * fOCC(port_l, sc) * tOCC(port_l, sym)
    //
    // for the layers carried on sc's CDM grid, and 0 for the others. Only the two cover codes
    // depend on the layer, and each is exactly +-1: scrSeq*dmrsScale is COMMON to every layer that
    // contributes at that subcarrier. So the reference splits into a per-(sc, sym) complex scalar
    // and a per-(layer, sc, sym) SIGN, and the layer-weighted sum of channel estimates becomes
    //
    //     sum_l h_l * txd(l, sc, sym) = [scrSeq(sc,sym)*dmrsScale] * sum_l (+-1) * h_l
    //
    // That is what the reconstruction below evaluates. Three things follow, and together they are
    // the reason this form is used:
    //   * the per-layer complex multiply in the gather's inner loop becomes a signed ADD (an exact
    //     fmaf(+-1, h, acc)), leaving ONE complex multiply per (sc, sym) instead of one per layer;
    //   * the gather stops reading a staged per-layer DMRS symbol out of shared memory; and
    //   * the DMRS staging tile and the whole producer/consumer stage that filled it disappear,
    //     taking a per-DMRS-symbol barrier with them. Every lane derives the scalar it needs
    //     directly from the gold-sequence words, which the CTA-entry barrier already published.
    //
    // scrSeq's components are +-RECIPROCAL_SQRT2 and the reference is scaled by dmrsScale, so the
    // scalar is (+-dmrsAmp, +-dmrsAmp) with dmrsAmp = dmrsScale*RECIPROCAL_SQRT2. Both factors of
    // that product carried their sign exactly, so rounding it once here yields bit-for-bit the
    // magnitude the per-layer form produced.
    const TCompute dmrsAmp = dmrsScale * RECIPROCAL_SQRT2;
    auto decodeDmrsScalar = [&](uint32_t bits, uint32_t bitIdx) -> TComplexCompute
    {
        const int scrIBit = static_cast<int>((bits >> bitIdx)       & 0x1u);
        const int scrQBit = static_cast<int>((bits >> (bitIdx + 1)) & 0x1u);
        return cuGet<TComplexCompute>((1 - 2*scrIBit) * dmrsAmp, (1 - 2*scrQBit) * dmrsAmp);
    };
    auto dmrsScalar = [&](int32_t symIdx, uint32_t dmrsGridToneIdx) -> TComplexCompute
    {
        const uint32_t dmrsRelGridToneIdx   = warpPrb*N_DMRS_GRID_TONES_PER_PRB + dmrsGridToneIdx;
        const uint32_t dmrsToneScrSeqBitIdx = dmrsScrStartBitOffset + (dmrsRelGridToneIdx * N_DMRS_SCR_BITS_PER_TONE);
        const uint32_t dmrsScrSeqRdBitIdx   = dmrsToneScrSeqBitIdx % N_DMRS_SCR_BITS_GEN_PER_THRD;
        const uint32_t dmrsScrSeqRdWordIdx  = dmrsToneScrSeqBitIdx / N_DMRS_SCR_BITS_GEN_PER_THRD;
        const uint32_t w = shScrWords[symIdx][dmrsScrSeqRdWordIdx];
        return decodeDmrsScalar(w, dmrsScrSeqRdBitIdx);
    };

    // Cover-code sign pattern for one symbol, over the compacted layer list: bit k is set when
    // list entry k must be negated. fOCC negates the odd grid tones of the ports that carry it
    // (a per-lane property, sc is fixed for a slot) and tOCC negates the second symbol of a
    // double-symbol occasion for the ports that carry it (a CTA-uniform property of the symbol).
    // occBits holds the two per-entry flag bytes; XOR composes the two independent negations.
    auto coverSigns = [](uint32_t occBits, bool foccOn, bool toccOn) -> uint32_t
    {
        return ((foccOn ? occBits : 0u) ^ (toccOn ? (occBits >> 8) : 0u)) & 0xFFu;
    };
    // +-1.0f selected by bit k of a sign mask; fmaf(+-1, h, acc) is exactly acc +- h.
    auto signOf = [](uint32_t mask, uint32_t k) -> TCompute
    {
        return __int_as_float(static_cast<int>(0x3F800000u | (((mask >> k) & 0x1u) << 31)));
    };

    // lane = sc*nRxAnt + ant in both layouts; hoisted like scOfLane/majOfLane below so the
    // division is not restated at each use inside the DMRS symbol loop.
    const uint32_t laneAnt    = lane % nRxAnt;
    const uint32_t laneSc     = lane / nRxAnt;
    const uint32_t scOfLane   = lane % N_SC_PER_THRD_BLK;
    const uint32_t majOfLane  = lane / N_SC_PER_THRD_BLK;
    const uint32_t majPerStep = lanesPerPrb / N_SC_PER_THRD_BLK;

    auto genDmrs = [&](int32_t symIdx, TComplexCompute* dst)
    {
        uint32_t sc = scOfLane, layer = majOfLane;
        #pragma unroll 1
        for (uint32_t t = lane; t < static_cast<uint32_t>(nLayers)*N_SC_PER_THRD_BLK; t += lanesPerPrb)
        {
            const uint8_t  dmrsGridIdx     = sc % N_DMRS_GRIDS_PER_PRB;
            const uint32_t dmrsGridToneIdx = sc / N_DMRS_GRIDS_PER_PRB;
            const uint32_t portIdx    = noiseIntfPortIdx(portIdxTbl, layer);
            const bool     enableGrid = (((portIdx & PORT_IDX_GRID_MSK) >> 1) == dmrsGridIdx);

            TComplexCompute txd = cuGet<TComplexCompute>(0);
            if (enableGrid)
            {
                const bool  enableFOCC = (portIdx & PORT_IDX_FOCC_MSK) ? true : false;
                const bool  enableTOCC = (portIdx & PORT_IDX_TOCC_MSK) ? true : false;
                const int   fOCC = (enableFOCC && (dmrsGridToneIdx & 0x1)) ? -1 : 1;
                const int   tOCC = (enableTOCC && ((dmrsMaxLen == 2 && symIdx % 2 == 1))) ? -1 : 1;
                // dmrsScalar() already folds dmrsScale into the +-RECIPROCAL_SQRT2 components, so
                // only the cover-code sign is left to apply here.
                const TComplexCompute s = dmrsScalar(symIdx, dmrsGridToneIdx);
                txd = (fOCC * tOCC > 0) ? s : cuGet<TComplexCompute>(-s.x, -s.y);
            }
            dst[layer*N_SC_PER_THRD_BLK + sc] = txd;
            layer += majPerStep;
        }
    };

    // 4. Covariance accumulation for one DMRS symbol's residual tile (accumulation order and
    //    scaling identical to noiseIntfEstKernel). Ends with the producer/consumer barrier.
    const TCompute scale = (nDmrsCdmGrpsNoData == 1) ?
        2.0f / (CUPHY_N_TONES_PER_PRB * nDmrsSyms) : 1.0f / (CUPHY_N_TONES_PER_PRB * nDmrsSyms);
    auto accumCov = [&](const TComplexCompute* nie)
    {
        if (prbValid)
        {
            if (!noiseCovFlag)
            {
                #pragma unroll 1
                for (uint32_t antIdx = lane; antIdx < nRxAnt; antIdx += lanesPerPrb)
                {
                    TCompute rww {};
                    if (nDmrsCdmGrpsNoData != 1)
                    {
                        for (uint32_t sc = 0; sc < N_SC_PER_THRD_BLK; sc++)      { const TComplexCompute est = nie[sc*nRxAnt+antIdx]; rww += est.x*est.x + est.y*est.y; }
                    }
                    else
                    {
                        for (uint32_t sc = 0; sc < N_SC_PER_THRD_BLK; sc += 2)   { const TComplexCompute est = nie[sc*nRxAnt+antIdx]; rww += est.x*est.x + est.y*est.y; }
                    }
                    shRww[antIdx*nRxAnt+antIdx].x += scale * rww;
                }
            }
            else
            {
                #pragma unroll 1
                for (uint32_t rwwLinIdx = lane; rwwLinIdx < nRxAnt*nRxAnt; rwwLinIdx += lanesPerPrb)
                {
                    const uint32_t i = rwwLinIdx % nRxAnt;
                    const uint32_t j = rwwLinIdx / nRxAnt;
                    TComplexCompute rww {};
                    // Accumulate products directly into the real and imaginary sums.
                    auto accumulateTone = [&](uint32_t sc)
                    {
                        const TComplexCompute ai = nie[sc*nRxAnt+i];
                        const TComplexCompute aj = nie[sc*nRxAnt+j];
                        rww.x = fmaf( ai.x, aj.x, rww.x);
                        rww.y = fmaf(-ai.x, aj.y, rww.y);
                        rww.x = fmaf( ai.y, aj.y, rww.x);
                        rww.y = fmaf( ai.y, aj.x, rww.y);
                    };
                    // Keep fixed-step loops so the compiler can unroll both CDM cases.
                    if (nDmrsCdmGrpsNoData != 1)
                    {
                        for (uint32_t sc = 0; sc < N_SC_PER_THRD_BLK; ++sc) { accumulateTone(sc); }
                    }
                    else
                    {
                        for (uint32_t sc = 0; sc < N_SC_PER_THRD_BLK; sc += 2) { accumulateTone(sc); }
                    }
                    shRww[j*nRxAnt+i].x += scale * rww.x;
                    shRww[j*nRxAnt+i].y += scale * rww.y;
                }

            }
        }
        // Publish this update before the residual tile is reused by the next DMRS symbol.
        syncPrb();
    };

    // 3. Noise-interference free received DMRS for one (ant, sc) slot: gathers this slot's channel
    //    estimates once and folds them against one or (for double-symbol DMRS) both of the DMRS
    //    symbols that share that channel estimate. The gather is the kernel's dominant global-load
    //    stall, so serving two symbols from one pass halves it outright.
    auto reconstruct = [&](uint32_t ant, uint32_t sc, uint32_t chEstIdx,
                           const TComplexCompute* txdA, const TComplexCompute* txdB,
                           int dRxSymOffA, int dRxSymOffB,
                           TComplexCompute& nieA, TComplexCompute& nieB)
    {
        const uint32_t interThrdBlkRelScIdx = startScThisIter + sc;
        const TComplexStorageIn* Hest = tHEst.pAddr + ant*hStrAnt + interThrdBlkRelScIdx*hStrSc + chEstIdx*hStrChEst;
        // This subcarrier's CDM grid selects which compacted layer list to walk.
        const bool     gridOdd  = (0 != (sc % N_DMRS_GRIDS_PER_PRB));
        uint32_t       layerLst = gridOdd ? gridLayerLst1 : gridLayerLst0;
        const uint32_t nActive  = gridOdd ? gridLayerCnt1 : gridLayerCnt0;
        const uint32_t absScIdx = startSc + interThrdBlkRelScIdx;
        const TComplexDataRx* data_rx = tDataRx.pAddr + dStrSc*absScIdx + dStrAnt*ant;
        // Issue the received-pilot loads before the gather so their latency overlaps it instead
        // of being exposed on its own at the end.
        const TComplexDataRx rxRawA = data_rx[dRxSymOffA];
        // GATHER_BATCH layers per step: within a batch the channel-estimate loads are mutually
        // independent, so ptxas issues them back to back and the lane exposes one memory latency
        // per batch instead of one per layer. Entries past the end of the compacted list decode
        // to layer 0 -- an address the lane is already reading, so it is in bounds and adds no
        // sectors. Any extra loads are not accumulated.
        static_assert(2 == GATHER_BATCH, "the hand-unrolled folds below gather two layers per step");
        if (txdB)
        {
            const TComplexDataRx rxRawB = data_rx[dRxSymOffB];
            TComplexCompute accA = cuGet<TComplexCompute>(0);
            TComplexCompute accB = cuGet<TComplexCompute>(0);
            uint32_t k = 0;
            for (; (k + GATHER_BATCH) <= nActive; k += GATHER_BATCH, layerLst >>= (4*GATHER_BATCH))
            {
                const uint32_t l0 = layerLst & 0xFu;
                const uint32_t l1 = (layerLst >> 4) & 0xFu;
                const TComplexStorageIn r0 = Hest[l0*hStrLayer];
                const TComplexStorageIn r1 = Hest[l1*hStrLayer];
                const TComplexCompute   h0 = type_convert<TComplexCompute>(r0);
                const TComplexCompute   h1 = type_convert<TComplexCompute>(r1);
                accA += h0 * txdA[l0*N_SC_PER_THRD_BLK + sc];
                accB += h0 * txdB[l0*N_SC_PER_THRD_BLK + sc];
                accA += h1 * txdA[l1*N_SC_PER_THRD_BLK + sc];
                accB += h1 * txdB[l1*N_SC_PER_THRD_BLK + sc];
            }
            for (; k < nActive; ++k, layerLst >>= 4)
            {
                const uint32_t l0 = layerLst & 0xFu;
                const TComplexCompute h0 = type_convert<TComplexCompute>(Hest[l0*hStrLayer]);
                accA += h0 * txdA[l0*N_SC_PER_THRD_BLK + sc];
                accB += h0 * txdB[l0*N_SC_PER_THRD_BLK + sc];
            }
            nieA = type_convert<TComplexCompute>(rxRawA) - accA;
            nieB = type_convert<TComplexCompute>(rxRawB) - accB;
        }
        else
        {
            TComplexCompute accA = cuGet<TComplexCompute>(0);
            uint32_t k = 0;
            for (; (k + GATHER_BATCH) <= nActive; k += GATHER_BATCH, layerLst >>= (4*GATHER_BATCH))
            {
                const uint32_t l0 = layerLst & 0xFu;
                const uint32_t l1 = (layerLst >> 4) & 0xFu;
                const TComplexStorageIn r0 = Hest[l0*hStrLayer];
                const TComplexStorageIn r1 = Hest[l1*hStrLayer];
                accA += type_convert<TComplexCompute>(r0) * txdA[l0*N_SC_PER_THRD_BLK + sc];
                accA += type_convert<TComplexCompute>(r1) * txdA[l1*N_SC_PER_THRD_BLK + sc];
            }
            for (; k < nActive; ++k, layerLst >>= 4)
            {
                const uint32_t l0 = layerLst & 0xFu;
                accA += type_convert<TComplexCompute>(Hest[l0*hStrLayer]) * txdA[l0*N_SC_PER_THRD_BLK + sc];
            }
            nieA = type_convert<TComplexCompute>(rxRawA) - accA;
        }
    };

    // Both symbols of a double-symbol DMRS pair index the same channel-estimate slice, so their
    // reconstructions can share one gather -- they differ only in their tOCC signs. Doing so means
    // carrying a second complex accumulator through that gather, which is only affordable when each
    // lane owns exactly one (ant, sc) slot. That is exactly the generic layout (a PRB gets
    // N_SC_PER_THRD_BLK*nRxAnt lanes); the warp-aligned layout packs a PRB into one warp, sweeps
    // SLOTS_PER_LANE slots at once, and is compiled with a tight per-thread register budget, so it
    // keeps the one-symbol-at-a-time path.
    static constexpr bool PAIR_CH_EST = !WARP_ALIGNED;
    const uint32_t symsPerChEst = (PAIR_CH_EST && (dmrsMaxLen == 2)) ? 2u : 1u;

    for(int32_t dmrsSymIdx = dmrsSymStart; dmrsSymIdx < dmrsSymStop; dmrsSymIdx += static_cast<int32_t>(symsPerChEst))
    {
        const uint32_t chEstIdx = (dmrsMaxLen == 1) ? static_cast<uint32_t>(dmrsSymIdx)
                                                    : static_cast<uint32_t>(dmrsSymIdx)/2u;
        // CTA-uniform: dmrsMaxLen and the symbol range come from the UE-group parameters.
        const bool pairThisIter = (symsPerChEst == 2u) && ((dmrsSymIdx + 1) < dmrsSymStop);
        // pDmrsSymPos points into the UE-group parameter block, so keep these symbol offsets out
        // of the per-slot sweep below (they are the same for every slot this lane visits).
        const int dRxSymOffA = dStrSym*static_cast<int>(noiseIntfSymPos(dmrsSymTbl, dmrsSymIdx));
        const int dRxSymOffB = pairThisIter ? dStrSym*static_cast<int>(noiseIntfSymPos(dmrsSymTbl, dmrsSymIdx + 1)) : 0;

        if constexpr (PAIR_CH_EST)
        {
            // Generic layout: stage the reference once per (sc, layer) and broadcast it, rather
            // than have each of the nRxAnt lanes that share a subcarrier rederive it.
            if (prbValid)
            {
                genDmrs(dmrsSymIdx, shTxD);
                // The paired symbol's DMRS goes in shNIE, which holds the same element count as
                // shTxD (nRxAnt*N_SC_PER_THRD_BLK, and nLayers <= nRxAnt) and is not needed for
                // residuals until after the gather below. No extra shared memory is required.
                if (pairThisIter) { genDmrs(dmrsSymIdx + 1, shNIE); }
            }
            syncPrb();

            TComplexCompute nieA = cuGet<TComplexCompute>(0);
            TComplexCompute nieB = cuGet<TComplexCompute>(0);
            // One (ant, sc) slot per lane, so the residuals fit in registers across the barrier.
            // This mapping is 1:1 and unlike the lane-strided loops above carries no bound of its
            // own, so the excess lanes of a mixed-antenna launch must be predicated off here:
            // blockDim.x is sized from the LARGEST nRxAnt in the launch, so a UE group with fewer
            // antennas would otherwise run sc = lane/nRxAnt past the PRB -- reading outside tHEst
            // and writing into the next PRB's shNIE slice. Only NRXANT == 0 sees that case
            // (kernelSelectL0 gates the specializations on allAntennaCountsMatch, which pins
            // blockDim.x to NRXANT*N_SC_PER_THRD_BLK), so the term folds away for those.
            const bool laneActive = prbValid && ((NRXANT != 0) || (lane < nRxAnt * N_SC_PER_THRD_BLK));
            if (laneActive)
            {
                reconstruct(laneAnt, laneSc, chEstIdx,
                            shTxD, pairThisIter ? shNIE : nullptr,
                            dRxSymOffA, dRxSymOffB, nieA, nieB);
            }
            // Only the paired case aliases a DMRS buffer with a residual buffer, so only it needs
            // every DMRS read retired before the buffers are reused. CTA-uniform predicate.
            if (pairThisIter) { syncPrb(); }
            if (laneActive)
            {
                const uint32_t ant = laneAnt, sc = laneSc;
                shNIE[sc*nRxAnt + ant] = nieA;
                if (pairThisIter) { shTxD[sc*nRxAnt + ant] = nieB; }
            }
            syncPrb();
        }
        else
        {
            // Warp-aligned layout: sweep this PRB's (ant, sc) slots, antenna-major so consecutive
            // lanes walk tHEst's fastest-varying dimension and shNIE's fastest-varying index.
            //
            // A lane's SLOTS_PER_LANE slots all carry the same antenna and sit SC_PER_STEP
            // subcarriers apart, and SC_PER_STEP is even, so they share one CDM grid and hence
            // one compacted layer list. Gathering them from a single layer sweep, rather than one
            // serialized pass per slot, makes their channel-estimate loads independent: the warp
            // then exposes one memory latency per layer instead of one per (layer, slot).
            static_assert(0 == (SC_PER_STEP % N_DMRS_GRIDS_PER_PRB),
                          "a lane's slots must all land on the same CDM grid");
            static constexpr uint32_t SLOTS_PER_LANE =
                (NRXANT*N_SC_PER_THRD_BLK + WARP_SIZE - 1) / WARP_SIZE;
            if (prbValid)
            {
                const uint32_t ant = laneAnt;
                const uint32_t sc0 = laneSc;
                const bool     gridOdd  = (0 != (sc0 % N_DMRS_GRIDS_PER_PRB));
                uint32_t       layerLst = gridOdd ? gridLayerLst1 : gridLayerLst0;
                const uint32_t nActive  = gridOdd ? gridLayerCnt1 : gridLayerCnt0;
                // SC_PER_STEP is a multiple of 2*N_DMRS_GRIDS_PER_PRB, so a lane's slots share not
                // only one CDM grid but also one fOCC parity (which keys off sc/N_DMRS_GRIDS_PER_PRB).
                // One cover-code sign mask therefore serves every slot this lane owns.
                static_assert(0 == (SC_PER_STEP % (2*N_DMRS_GRIDS_PER_PRB)),
                              "a lane's slots must share one CDM grid AND one fOCC parity");
                const uint32_t occBits = gridOdd ? occBits1 : occBits0;
                const uint32_t negA    = coverSigns(occBits,
                                                    (0 != ((sc0 / N_DMRS_GRIDS_PER_PRB) & 0x1u)),
                                                    (dmrsMaxLen == 2) && (1 == (dmrsSymIdx & 0x1)));

                const TComplexStorageIn* Hbase = tHEst.pAddr + ant*hStrAnt
                                               + (startScThisIter + sc0)*hStrSc + chEstIdx*hStrChEst;
                const TComplexDataRx*    Dbase = tDataRx.pAddr
                                               + dStrSc*(startSc + startScThisIter + sc0)
                                               + dStrAnt*ant + dRxSymOffA;

                // Slot s covers subcarrier sc0 + s*SC_PER_STEP; slots past the end of the PRB are
                // the sweep's ragged tail (t >= nRxAnt*N_SC_PER_THRD_BLK in the old formulation).
                // They reuse slot 0's addresses so every load stays in bounds, and their results
                // are simply never stored.
                bool slotOk[SLOTS_PER_LANE];
                int  hSlotOff[SLOTS_PER_LANE];
                int  dSlotOff[SLOTS_PER_LANE];
                #pragma unroll
                for (uint32_t s = 0; s < SLOTS_PER_LANE; ++s)
                {
                    slotOk[s]   = ((sc0 + s*SC_PER_STEP) < N_SC_PER_THRD_BLK);
                    hSlotOff[s] = slotOk[s] ? static_cast<int>(s*SC_PER_STEP)*hStrSc : 0;
                    dSlotOff[s] = slotOk[s] ? static_cast<int>(s*SC_PER_STEP)*dStrSc : 0;
                }

                // Issue the received-pilot loads up front so their latency overlaps the gather.
                TComplexDataRx rxRaw[SLOTS_PER_LANE];
                TComplexCompute sum[SLOTS_PER_LANE];
                #pragma unroll
                for (uint32_t s = 0; s < SLOTS_PER_LANE; ++s)
                {
                    rxRaw[s] = Dbase[dSlotOff[s]];
                    sum[s]   = cuGet<TComplexCompute>(0);
                }

                // GATHER_BATCH layers x SLOTS_PER_LANE slots of mutually independent loads per
                // step. Entries past the end of the compacted list decode to layer 0, an address
                // the lane already reads, so the batch stays branch-free and adds no sectors;
                // their products are simply not accumulated.
                for (uint32_t k = 0; k < nActive; k += GATHER_BATCH, layerLst >>= (4*GATHER_BATCH))
                {
                    uint32_t          ls[GATHER_BATCH];
                    TComplexStorageIn hRaw[GATHER_BATCH][SLOTS_PER_LANE];
                    #pragma unroll
                    for (uint32_t j = 0; j < GATHER_BATCH; ++j) { ls[j] = (layerLst >> (4*j)) & 0xFu; }
                    #pragma unroll
                    for (uint32_t j = 0; j < GATHER_BATCH; ++j)
                    {
                        const int hLayerOff = static_cast<int>(ls[j])*hStrLayer;
                        #pragma unroll
                        for (uint32_t s = 0; s < SLOTS_PER_LANE; ++s) { hRaw[j][s] = Hbase[hLayerOff + hSlotOff[s]]; }
                    }
                    // The cover-code sign of list entry k+j is shared by every slot this lane owns,
                    // so the fold is a signed ADD per slot -- no shared-memory read of a staged
                    // DMRS symbol and no complex multiply inside the gather at all.
                    #pragma unroll
                    for (uint32_t j = 0; j < GATHER_BATCH; ++j)
                    {
                        if ((k + j) < nActive)
                        {
                            const TCompute f = signOf(negA, k + j);
                            #pragma unroll
                            for (uint32_t s = 0; s < SLOTS_PER_LANE; ++s)
                            {
                                const TComplexCompute h = type_convert<TComplexCompute>(hRaw[j][s]);
                                sum[s].x = fmaf(f, h.x, sum[s].x);
                                sum[s].y = fmaf(f, h.y, sum[s].y);
                            }
                        }
                    }
                }

                // The two slots owned by a 4R lane are eight scrambling bits apart (SC_PER_STEP
                // is eight subcarriers, or four DMRS-grid tones). Load one Gold-word window and
                // extract both reference symbols, avoiding a second tone/word decomposition.
                static_assert(SC_PER_STEP / N_DMRS_GRIDS_PER_PRB * N_DMRS_SCR_BITS_PER_TONE == 8u,
                              "packed DMRS extraction requires an eight-bit slot stride");
                const uint32_t firstTone  = sc0 / N_DMRS_GRIDS_PER_PRB;
                const uint32_t firstBit   = dmrsScrStartBitOffset
                                          + 2u*(warpPrb*N_DMRS_GRID_TONES_PER_PRB + firstTone);
                const uint32_t firstWord  = firstBit / N_DMRS_SCR_BITS_GEN_PER_THRD;
                const uint32_t firstShift = firstBit % N_DMRS_SCR_BITS_GEN_PER_THRD;

                // Funnel-shift adjacent words to collect the two bit pairs eight bits apart.
                // Tail lanes can start in the final word; the row bound above guarantees that
                // wrapped bits from reusing that word are never consumed by a valid slot.
                const uint32_t secondWord = (firstWord + 1u < N_DMRS_SCR_WORDS)
                    ? firstWord + 1u : firstWord;
                const uint32_t refBits = __funnelshift_r(
                    shScrWords[dmrsSymIdx][firstWord],
                    shScrWords[dmrsSymIdx][secondWord], firstShift);

                // One complex multiply by each slot's reference scalar closes its residual.
                #pragma unroll
                for (uint32_t s = 0; s < SLOTS_PER_LANE; ++s)
                {
                    if (slotOk[s])
                    {
                        const uint32_t scS = sc0 + s*SC_PER_STEP;
                        const TComplexCompute ref = decodeDmrsScalar(refBits, s*8u);
                        shNIE[scS*nRxAnt + ant] = type_convert<TComplexCompute>(rxRaw[s])
                                                - ref * sum[s];
                    }
                }
            }
            syncPrb();
        }

        accumCov(shNIE);
        if (pairThisIter) { accumCov(shTxD); }
    }

    // Form the staged row sums once, after the final DMRS contribution.
    if (noiseShrinkageFlag)
    {
        if (prbValid)
        {
            #pragma unroll 1
            for (uint32_t i = lane; i < nRxAnt; i += lanesPerPrb)
            {
                TComplexCompute diag{};
                for (uint32_t j = 0; j < nRxAnt; j++)
                {
                    const TComplexCompute val = shRww[j*nRxAnt+i];
                    diag.x += val.x*val.x + val.y*val.y;
                }
                shDiag[i] = diag;
            }
        }
        syncPrb();
    }

    // Average / regularize each PRB's covariance diagonal and reduce its trace. This stage is
    // warp-per-PRB in both layouts. With WARP_ALIGNED the warp's PRB slot is warpPrb and the
    // step is the compile-time N_PRB_PER_THRD_BLK, so this sweep collapses to the single slot
    // the warp already owns (and reuses the shRww/shDiag pointers computed for it).
    const int32_t pStart = WARP_ALIGNED ? static_cast<int32_t>(warpPrb) : static_cast<int32_t>(tile.meta_group_rank());
    const int32_t pStep  = WARP_ALIGNED ? static_cast<int32_t>(N_PRB_PER_THRD_BLK) : static_cast<int32_t>(tile.meta_group_size());
    for (int32_t p = pStart; p < nPrbThisThrdBlk; p += pStep)
    {
        TComplexCompute* const pRww  = WARP_ALIGNED ? shRww  : (smemBlk + RWW_BASE  + p * RWW_PER_PRB);
        TComplexCompute* const pDiag = WARP_ALIGNED ? shDiag : (smemBlk + DIAG_BASE + p * DIAG_PER_PRB);

        TCompute noisePwr = static_cast<TCompute>(0.0);
        for (uint32_t antIdx = tile.thread_rank(); antIdx < nRxAnt; antIdx += WARP_SIZE)
        {
            TComplexCompute rww = pRww[antIdx*nRxAnt+antIdx];
            rww.x += CUPHY_NOISE_REGULARIZER;
            noisePwr += fabsf(cuReal(rww));
            pRww[antIdx*nRxAnt+antIdx] = rww;
        }
        const TCompute sumNoisePwr = cg::reduce(tile, noisePwr, cg::plus<TCompute>());
        if (tile.thread_rank() == 0)
        {
            shRwwTrace[p] = sumNoisePwr;
            sumNoisePwrAllPrbs += sumNoisePwr;
        }
        if (noiseShrinkageFlag)
        {
            TCompute tracePartial = static_cast<TCompute>(0.0);
            for (uint32_t antIdx = tile.thread_rank(); antIdx < nRxAnt; antIdx += WARP_SIZE) { tracePartial += pDiag[antIdx].x; }
            const TCompute trace_RwwRww = cg::reduce(tile, tracePartial, cg::plus<TCompute>());
            shRhoAdaptive[p] = noiseIntfShrinkageRho<TCompute>(eqCoeffAlgo, trace_RwwRww, sumNoisePwr,
                                                              nDmrsCdmGrpsNoData, nDmrsSyms, nRxAnt);
        }
    }
    // The fixed 8R factor consumer applies shrinkage at each lower-triangle entry's first read.
    // Every other geometry retains the established materialized handoff. Keeping this compile-time
    // split prevents the compact 4R kernel from acquiring extra predicates or longer live ranges.
    if constexpr (NRXANT != 8)
    {
        // The shrinkage below is applied by PRB slot warpPrb's lane group, which for the
        // non-warp-aligned layout can differ from the producer warps.
        syncPrb();
        if (noiseShrinkageFlag && (static_cast<int32_t>(warpPrb) < nPrbThisThrdBlk))
        {
            const uint32_t p = warpPrb;
            #pragma unroll 1
            for (uint32_t rwwLinIdx = lane; rwwLinIdx < nRxAnt*nRxAnt; rwwLinIdx += lanesPerPrb)
            {
                const uint32_t i = rwwLinIdx % nRxAnt;
                const uint32_t j = rwwLinIdx / nRxAnt;
                if (WARP_ALIGNED || i >= j)
                {
                    const TComplexCompute val = shRww[j*nRxAnt+i];
                    shRww[j*nRxAnt+i] = noiseIntfApplyShrinkage<TComplexCompute, TCompute>(
                        val, shRhoAdaptive[p], shRwwTrace[p], nRxAnt, i == j);
                }
            }
        }
    }

    // The covariance-matrix inverter packs several PRBs' matrices per warp
    // (relPrbIdx = thrdIdx/nRxAnt), so it may read a matrix produced by a different warp than the
    // one that wrote it above. A single block-wide barrier here (once per kernel, not per DMRS
    // symbol) makes those cross-warp writes visible.
    __syncthreads();

    if(noiseCovFlag)
    {
        // Resolved here rather than in the entry batch: the solve is the only consumer, so its
        // descriptor latency hides behind the covariance work that precedes it.
        tensor_ref<TComplexStorageOut> tLwInv(drvdUeGrpPrms.tInfoLwInv.pAddr, drvdUeGrpPrms.tInfoLwInv.strides);
        const int32_t rwwStrides[2] = { 1, static_cast<int32_t>(nRxAnt) };
        if constexpr (NRXANT == 8)
        {
            cholFactorInvOrder8<TCompute, TStorageOut, N_PRB_PER_THRD_BLK>(startPrbThisThrdBlk,
                                                       static_cast<uint32_t>(nPrbThisThrdBlk),
                                                       smemBlk, tLwInv, noiseShrinkageFlag,
                                                       shRhoAdaptive, shRwwTrace);
        }
        else if constexpr (NRXANT > 0 && noiseIntfEstUseWarpConcurrentChol(NRXANT))
        {
            // NRXANT (0 when the antenna count is only known at runtime) lets the solver's
            // per-lane index math constant-fold for the specialized instantiations.
            cholFactorInvWarpConcurrent<TCompute, TStorageOut, NRXANT>(startPrbThisThrdBlk,
                                                               static_cast<uint32_t>(nPrbThisThrdBlk),
                                                               nRxAnt, smemBlk, rwwStrides, tLwInv);
        }
        else if constexpr (NRXANT > CHOL_WARP_CONCURRENT_MAX_ORDER)
        {
            // Matrices too large for one warp keep the CTA-wide parallel solve.
            for (int p = 0; p < nPrbThisThrdBlk; p++)
            {
                tensor_ref<TComplexCompute> localShRww(smemBlk + p*nRxAnt*nRxAnt, rwwStrides);
                cholFactorInv<TCompute, TStorageOut>(startPrbThisThrdBlk+p, nRxAnt, localShRww, tLwInv);
            }
        }
        else
        {
            // Runtime antenna count (NRXANT == 0): pick the solver per launch. cholFactorInv()
            // contains block-wide barriers, so the predicate must be uniform across the CTA --
            // nRxAnt is read from the UE-group parameters, so it is.
            if(noiseIntfEstUseWarpConcurrentChol(nRxAnt))
            {
                cholFactorInvWarpConcurrent<TCompute, TStorageOut, 0>(startPrbThisThrdBlk,
                                                                   static_cast<uint32_t>(nPrbThisThrdBlk),
                                                                   nRxAnt, smemBlk, rwwStrides, tLwInv);
            }
            else
            {
                for (int p = 0; p < nPrbThisThrdBlk; p++)
                {
                    tensor_ref<TComplexCompute> localShRww(smemBlk + p*nRxAnt*nRxAnt, rwwStrides);
                    cholFactorInv<TCompute, TStorageOut>(startPrbThisThrdBlk+p, nRxAnt, localShRww, tLwInv);
                }
            }
        }
    }

    // Inter-CTA completion + noise-variance finalization (identical to noiseIntfEstKernel).
    if(0 == thrdIdx)
    {
        // pNoiseVarAcc / pInterCtaSyncCnt were resolved in the entry batch; only the atomics remain
        // on this chain. The descriptors below are touched by one CTA per UE group only.
        for (int p = 1; p < nPrbThisThrdBlk; p++) { sumNoisePwrAllPrbs += shRwwTrace[p]; }
        atomicAdd(const_cast<TCompute*>(pNoiseVarAcc), sumNoisePwrAllPrbs);
        __threadfence();

        uint32_t syncCnt = atomicInc(pInterCtaSyncCnt, nUeGrpThrdBlksNeeded);
        const bool isLastCtaDone = (syncCnt == (nUeGrpThrdBlksNeeded - 1)) ? true : false;

        if (isLastCtaDone)
        {
            // pNoiseVarAcc already points at the accumulator slot this UE group wrote.
            TCompute avgNoiseIntfVar     = type_convert<TCompute>(*pNoiseVarAcc) / (nRxAnt * nPrb);
            drvdUeGrpPrms.invNoiseVarLin = float(1.0f / avgNoiseIntfVar);
            drvdUeGrpPrms.noiseVarForDtx = float(avgNoiseIntfVar);
            {
                TCompute noiseIntfVarDb      = 10*log10f(avgNoiseIntfVar) + NOISE_EST_CORRECTION_DB;
#if USE_PUSCH_PER_UE_PREQ_NOISE_VAR
                tensor_ref<volatile TStorageOut> tNoiseIntfVar(drvdUeGrpPrms.tInfoNoiseVarPreEq.pAddr, drvdUeGrpPrms.tInfoNoiseVarPreEq.strides);
                uint16_t* pAbsUeIdxs = &drvdUeGrpPrms.ueIdxs[0];
                uint32_t  nUes       = drvdUeGrpPrms.nUes;
                for(uint32_t i = 0; i < nUes; ++i) { tNoiseIntfVar(pAbsUeIdxs[i]) = type_convert<TStorageOut>(noiseIntfVarDb); }
#else
                *pNoiseVarAcc = type_convert<TStorageOut>(noiseIntfVarDb);
#endif
            }
            if constexpr (DMRS_SYMBOL_IDX==CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0)
            {
                *pInterCtaSyncCnt = 0; //reset for full-slot processing
            }
        }
    }
  } //noiseIntfEstNoDftSOfdmKernelInner

 // CTA size is N_CUPHY_TONES (12) x nRxAnt
 // launch bounds must be at least 768 (12 x 64) threads to support up to 64 antennas, but we
 // specify a minimum of two blocks per CTA to increase occupancy.
 template <typename TStorageIn,
           typename TDataRx,
           typename TStorageOut,
           typename TCompute,
           uint32_t N_DMRS_GRIDS_PER_PRB,          // number of DMRS grids per PRB (2 or 3)
           uint32_t N_PRB_PER_THRD_BLK,            // # of PRBs processed in a thread block
           uint8_t  DMRS_SYMBOL_IDX,               // the index of DMRS symbol to be processed
           uint8_t  nRxAnt>                        // # of rx antennas if known at build time and same for all blocks,
                                                   // or <= 0 to support generic or varying antennas counts
 __global__ __launch_bounds__(noiseIntfEstKernelMaxLaunchBoundsThreads(N_PRB_PER_THRD_BLK, nRxAnt), noiseIntfEstKernelMinLaunchBoundsBlocks(N_PRB_PER_THRD_BLK, nRxAnt)) void noiseIntfEstNoDftSOfdmKernel(const __grid_constant__ puschRxNoiseIntfEstDynDescr_t dynDescr)
 {
    // A single kernel body serves both layouts. WARP_ALIGNED (nRxAnt == 4) packs a PRB into
    // one warp so the per-DMRS-symbol hand-offs are warp-scoped; otherwise a PRB spans
    // N_SC_PER_THRD_BLK*nRxAnt lanes and those hand-offs are block-scoped. nRxAnt == 0 selects
    // the runtime-antenna-count instantiation.
    constexpr bool WARP_ALIGNED = (nRxAnt > 0) && noiseIntfEstUseWarpAligned(nRxAnt);
    noiseIntfEstNoDftSOfdmKernelInner<TStorageIn, TDataRx, TStorageOut, TCompute,
                                      N_DMRS_GRIDS_PER_PRB, N_PRB_PER_THRD_BLK, DMRS_SYMBOL_IDX,
                                      nRxAnt, WARP_ALIGNED>(dynDescr);
 }

// blockDim: (N_SC_PER_THRD_BLK*nRxAnt)
// gridDim:  (nThrdBlksPerUeGrp, nUeGrps)
// Note: tInfoPreEqNoiseVar and tInfoNoiseIntfEstInterCtaSyncCnt need to be reset to 0
 template <typename TStorageIn,
           typename TDataRx,
           typename TStorageOut,
           typename TCompute,
           uint32_t N_DMRS_GRIDS_PER_PRB,          // number of DMRS grids (combs) per PRB (2 or 3)
           uint32_t N_PRB_PER_THRD_BLK,            // # of PRBs processed in a thread block
           uint8_t  DMRS_SYMBOL_IDX>               // the index of DMRS symbol to be processed
 __global__ void noiseIntfEstKernel(const __grid_constant__ puschRxNoiseIntfEstDynDescr_t dynDescr)
 {
    KERNEL_PRINT_GRID_ONCE("%s\n grid = (%u %u %u), block = (%u %u %u)\n",
                           __PRETTY_FUNCTION__,
                           gridDim.x, gridDim.y, gridDim.z,
                           blockDim.x, blockDim.y, blockDim.z);

    typedef typename complex_from_scalar<TCompute>::type    TComplexCompute;
    typedef typename complex_from_scalar<TDataRx>::type     TComplexDataRx;
    typedef typename complex_from_scalar<TStorageIn>::type  TComplexStorageIn;
    typedef typename complex_from_scalar<TStorageOut>::type TComplexStorageOut;    

    static_assert((2 == N_DMRS_GRIDS_PER_PRB), "DMRS grids per PRB other than 2 not supported");
    
    static_assert(((CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0 == DMRS_SYMBOL_IDX) || (CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT == DMRS_SYMBOL_IDX)), "Each kernel processes the first DMRS symbol for early-HARQ or all DMRS symbols for full-slot");

    // For DMRS config type 1, the LSB 3 bits of portId can be used to determine fOCC, grid, tOCC as follows:
    // bit 0 fOCC, bit 1 grid, bit 2 tOCC
    static constexpr uint32_t PORT_IDX_FOCC_MSK = 0x1;
    static constexpr uint32_t PORT_IDX_GRID_MSK = 0x2;
    static constexpr uint32_t PORT_IDX_TOCC_MSK = 0x4;

    //--------------------------------------------------------------------------------------------------------
    const uint32_t prbGrpIdx = blockIdx.x;
    const uint32_t ueGrpIdx  = blockIdx.y;

    const int WARP_SIZE = 32;
    cg::thread_block const& thisThrdBlk = cg::this_thread_block();
    const uint32_t thrdIdx = thisThrdBlk.thread_rank();
    const uint32_t nThrds = thisThrdBlk.size();
    cg::thread_block_tile<WARP_SIZE> const& tile = cg::tiled_partition<WARP_SIZE>(thisThrdBlk);

    cuphyPuschRxUeGrpPrms_t& drvdUeGrpPrms = dynDescr.pDrvdUeGrpPrms[ueGrpIdx];

    // Number of thread blocks needed to process this user group
    const uint32_t nPrb = drvdUeGrpPrms.nPrb;    
    uint32_t nUeGrpThrdBlksNeeded = div_round_up(nPrb, N_PRB_PER_THRD_BLK);

    // The number of thread blocks are sized to process UE group with largest PRB allocation
    // Early exit thread blocks which exceed those needed to process PRBs for current UE group
    if(blockIdx.x >= nUeGrpThrdBlksNeeded) return;

    // Pointer to DMRS symbol used for channel estimation (single-symbol if maxLen == 1, double-symbol if maxLen == 2)
    uint8_t const* pDmrsSymPos = drvdUeGrpPrms.dmrsSymLoc;
    const uint16_t slotNum  = drvdUeGrpPrms.slotNum;
    const uint16_t startPrb = drvdUeGrpPrms.startPrb;
    const uint16_t startSc = startPrb * CUPHY_N_TONES_PER_PRB;
    // const uint16_t nSc = nPrb * CUPHY_N_TONES_PER_PRB;

    // Number of PRBs already processed before this thread block
    const uint32_t nPrbProcessed       = prbGrpIdx * N_PRB_PER_THRD_BLK;
    const uint32_t startPrbThisThrdBlk = nPrbProcessed;
    const uint32_t absStartPrbThisThrdBlk = startPrb + startPrbThisThrdBlk;

    // Number of PRBs remaining to be processed from this thread block onwards
    const int32_t nPrbRemaining = nPrb - nPrbProcessed;
    // Calculate loop count - PRBs to be processed by this thread block
    const int32_t nPrbThisThrdBlk = (nPrbRemaining <= N_PRB_PER_THRD_BLK) ? nPrbRemaining : N_PRB_PER_THRD_BLK;  // std::min(nPrbRemaining, N_PRB_PER_THRD_BLK)
    const int32_t nScThisThrdBlk  = nPrbThisThrdBlk * CUPHY_N_TONES_PER_PRB;

    const uint8_t nRxAnt  = drvdUeGrpPrms.nRxAnt;
    const uint8_t nLayers = drvdUeGrpPrms.nLayers;

    const uint8_t dmrsMaxLen  = drvdUeGrpPrms.dmrsMaxLen;
    uint8_t nDmrsSyms   = drvdUeGrpPrms.nDmrsSyms; // nDmrsAddlnPos * dmrsMaxLen;
    if(DMRS_SYMBOL_IDX==CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0)
    {
        nDmrsSyms    = dmrsMaxLen;
    }
    uint8_t dmrsSymStart = 0;
    uint8_t dmrsSymStop  = nDmrsSyms;

    const uint16_t dmrsScrmId = drvdUeGrpPrms.dmrsScrmId;
    const uint8_t  nDmrsCdmGrpsNoData = drvdUeGrpPrms.nDmrsCdmGrpsNoData;
    
    uint8_t const* pDmrsPortIdxs = drvdUeGrpPrms.dmrsPortIdxs;  // Layer to port map
    const uint8_t   scid         = drvdUeGrpPrms.scid;
#if USE_PUSCH_PER_UE_PREQ_NOISE_VAR
    uint16_t* pAbsUeIdxs         = &drvdUeGrpPrms.ueIdxs[0];
    uint32_t  nUes               = drvdUeGrpPrms.nUes; // Number of UEs in this UE group
#endif

    const uint8_t   enableTfPrcd = drvdUeGrpPrms.enableTfPrcd;

    const uint8_t eqCoeffAlgo = drvdUeGrpPrms.eqCoeffAlgo;

    // Flag if noise covariance computed
    const bool noiseShrinkageFlag = (
        eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW ||
        eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_OAS) ? true : false;
    const bool noiseCovFlag = (eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC || noiseShrinkageFlag) ?
        true : false;

#ifdef ENABLE_DEBUG
    if(0 == thrdIdx)
    {
        printf("cuPHY::Pusch::noiseIntfEstKernel: ueGrpIdx %d nUeGrpThrdBlksNeeded %d prbGrpIdx %d nPrbRemaining %d nPrbThisThrdBlk %d nDmrsSyms %d dmrsMaxLen %d dmrsAddlnPos %d\n", ueGrpIdx, nUeGrpThrdBlksNeeded, prbGrpIdx, nPrbRemaining, nPrbThisThrdBlk, nDmrsSyms, dmrsMaxLen, drvdUeGrpPrms.dmrsAddlnPos);
    }
#endif // ENABLE_DEBUG  

    //--------------------------------------------------------------------------------------------------------
    // Number of DMRS tones to be processed by this thread block:

    // Number of tones per DMRS grid in a PRB
    static constexpr uint32_t N_DMRS_GRID_TONES_PER_PRB = CUPHY_N_TONES_PER_PRB / N_DMRS_GRIDS_PER_PRB;

    // Number of tones per DMRS grid processed by this thread block
    static constexpr uint32_t N_DMRS_GRID_TONES = N_DMRS_GRID_TONES_PER_PRB * N_PRB_PER_THRD_BLK;

    // Total number of DMRS tones processed by this thread block
    static constexpr uint32_t N_DMRS_TONES = N_DMRS_GRID_TONES * N_DMRS_GRIDS_PER_PRB; // equal to CUPHY_N_TONES_PER_PRB * N_PRB_PER_THRD_BLK

    // Number of tones processed by the thread block per iteration
    static constexpr uint32_t N_SC_PER_THRD_BLK = CUPHY_N_TONES_PER_PRB;

    //--------------------------------------------------------------------------------------------------------
    // DMRS scrambling

    static constexpr uint32_t N_DMRS_SCR_BITS_PER_TONE = 2; // 1bit for I and 1 bit for Q
    static constexpr uint32_t N_DMRS_SCR_BITS = N_DMRS_SCR_BITS_PER_TONE * N_DMRS_GRID_TONES;
    
    // Number of DMRS scrambler bits generated by one call to gold32 by one thread
    static constexpr uint32_t N_DMRS_SCR_BITS_GEN_PER_THRD = 32;

    // Round up to the next multiple of N_DMRS_SCR_BITS_GEN_PER_THRD plus 1 (+1 because DMRS_SCR_PRB_CLUSTER_START_BIT_OFFSET
    // may be large enough to spill the scrambler bits to the next word)    
    static constexpr uint32_t N_DMRS_SCR_WORDS = div_round_up<uint32_t>(N_DMRS_SCR_BITS, N_DMRS_SCR_BITS_GEN_PER_THRD) + 1;

    // Section 5.2.1 in 3GPP TS 38.211
    // The fast-forward of 1600 prescribed by spec is already baked into the gold sequence generator
    static constexpr uint32_t DMRS_SCR_FF = 0; // 1600;
 
    // Absolute index of scrambling sequence start
    // Note:The DMRS scrambling sequence is the same for all the DMRS grids. There are 2 sequences one for
    // scid 0 and other for scid 1 but the same sequences is reused for all DMRS grids    
    const uint32_t dmrsScrSeqStartIdx = absStartPrbThisThrdBlk * N_DMRS_GRID_TONES_PER_PRB;

    // First scrambler bit index needed by this thread block
    const uint32_t dmrsScrStartBit = DMRS_SCR_FF + (dmrsScrSeqStartIdx * N_DMRS_SCR_BITS_PER_TONE);
 
    // The scrambling sequence generator outputs 32 scrambler bits at a time. Thus, compute the earliest
    // multiple of 32 bits which contains the scrambler bit of the first tone in the PRB cluster as the
    // start index
    const uint32_t dmrsScrGenAlignedStartBit = (dmrsScrStartBit / N_DMRS_SCR_BITS_GEN_PER_THRD) * N_DMRS_SCR_BITS_GEN_PER_THRD;
    
    // Offset to scrambler bit of the first tone in the PRB cluster
    const uint32_t dmrsScrStartBitOffset = dmrsScrStartBit - dmrsScrGenAlignedStartBit;

    // Since each thread generates N_DMRS_SCR_BITS_GEN_PER_THRD bits and each DMRS tone needs N_DMRS_SCR_BITS_PER_TONE bits to be scrambled,
    // compute the number of iterations needed to generated all the scrambler bits
    static constexpr uint32_t N_DMRS_SCR_BITS_NEEDED = N_DMRS_TONES*N_DMRS_SCR_BITS_PER_TONE;
    const uint32_t nDmrsScrBitsGenPerThrdBlkIter = nThrds*N_DMRS_SCR_BITS_GEN_PER_THRD;
    const uint32_t nDmrsScrBitGenIter = div_round_up(N_DMRS_SCR_BITS_NEEDED, nDmrsScrBitsGenPerThrdBlkIter);

    static constexpr TCompute RECIPROCAL_SQRT2 = 0.7071068f;

    // add 0.5dB to noise estimate to account for noise filtered out by the channel interpolation filter
    static constexpr TCompute NOISE_EST_CORRECTION_DB = 0.5f;

    // Note: if nDmrsCdmGrpsNoData = 2 then DMRS power = 2 (DMRS amplitude = sqrt(2)) 
    //       if nDmrsCdmGrpsNoData = 1 then DMRS power = 1
    const TCompute dmrsScale = (2 == nDmrsCdmGrpsNoData) ? 1.4142135f : 1.0f;
    
    //--------------------------------------------------------------------------------------------------------    
    tensor_ref<const TComplexDataRx>    tDataRx        (drvdUeGrpPrms.tInfoDataRx.pAddr       , drvdUeGrpPrms.tInfoDataRx.strides);// (NF, ND, N_BS_ANTS)
    tensor_ref<const TComplexStorageIn> tHEst          (drvdUeGrpPrms.tInfoHEst.pAddr         , drvdUeGrpPrms.tInfoHEst.strides);  // (N_BS_ANTS, N_LAYERS, NF, NH)
    tensor_ref<volatile TStorageOut>    tNoiseIntfVar  (drvdUeGrpPrms.tInfoNoiseVarPreEq.pAddr, drvdUeGrpPrms.tInfoNoiseVarPreEq.strides); // (N_UE_GRP)
    tensor_ref<TComplexStorageOut>      tLwInv         (drvdUeGrpPrms.tInfoLwInv.pAddr        , drvdUeGrpPrms.tInfoLwInv.strides); // (N_BS_ANTS, N_BS_ANTS, N_PRB)
    tensor_ref<uint32_t>                tInterCtaSyncCnt(drvdUeGrpPrms.tInfoNoiseIntfEstInterCtaSyncCnt.pAddr, drvdUeGrpPrms.tInfoNoiseIntfEstInterCtaSyncCnt.strides);// (N_UE_GRPS)
    float&                              invNoiseVarLinear = drvdUeGrpPrms.invNoiseVarLin;
#ifdef ENABLE_DEBUG
    if((0 == threadIdx.x) && (0 == threadIdx.y) && (0 == threadIdx.z) && (0 == blockIdx.x) && (0 == blockIdx.y) && (0 == blockIdx.z))
    {
        printf("noiseIntfEstKernel - nPrb            : %d\n", nPrb);
        printf("noiseIntfEstKernel - nRxAnt          : %d\n", nRxAnt);
        printf("noiseIntfEstKernel - nLayers         : %d\n", nLayers);
        printf("noiseIntfEstKernel - tDataRx         : addr 0x%llx strides[0] %d, strides[1] %d, strides[2] %d, strides[3] %d\n", static_cast<uint16_t*>(drvdUeGrpPrms.tInfoDataRx.pAddr), drvdUeGrpPrms.tInfoDataRx.strides[0], drvdUeGrpPrms.tInfoDataRx.strides[1], drvdUeGrpPrms.tInfoDataRx.strides[2], drvdUeGrpPrms.tInfoDataRx.strides[3]);
        printf("noiseIntfEstKernel - tHEst           : addr 0x%llx strides[0] %d, strides[1] %d, strides[2] %d, strides[3] %d\n", static_cast<uint16_t*>(drvdUeGrpPrms.tInfoHEst.pAddr), drvdUeGrpPrms.tInfoHEst.strides[0], drvdUeGrpPrms.tInfoHEst.strides[1], drvdUeGrpPrms.tInfoHEst.strides[2], drvdUeGrpPrms.tInfoHEst.strides[3]);
        printf("noiseIntfEstKernel - tNoiseIntfVar   : addr 0x%llx strides[0] %d\n", static_cast<uint16_t*>(drvdUeGrpPrms.tInfoNoiseVarPreEq.pAddr), drvdUeGrpPrms.tInfoNoiseVarPreEq.strides[0]);
        printf("noiseIntfEstKernel - tLwInv          : addr 0x%llx strides[0] %d, strides[1] %d, strides[2] %d, strides[3] %d\n", static_cast<uint16_t*>(drvdUeGrpPrms.tInfoLwInv.pAddr), drvdUeGrpPrms.tInfoLwInv.strides[0], drvdUeGrpPrms.tInfoLwInv.strides[1], drvdUeGrpPrms.tInfoLwInv.strides[2], drvdUeGrpPrms.tInfoLwInv.strides[3]);
        printf("noiseIntfEstKernel - tInterCtaSyncCnt: addr 0x%llx strides[0] %d\n", static_cast<uint32_t*>(drvdUeGrpPrms.tInfoRsrpInterCtaSyncCnt.pAddr), drvdUeGrpPrms.tInfoRsrpInterCtaSyncCnt.strides[0]);
    }
    if((0 == thrdIdx) && (0 == blockIdx.x))
    {
        printf("%s\n: ueGrpIdx %d nRxAnt %d nLayers %d\n", __PRETTY_FUNCTION__, ueGrpIdx, nRxAnt, nLayers);
    }
#endif

    const uint32_t nShRwwElems = nRxAnt*nRxAnt;
    const uint32_t nShTxDmrsElems = nLayers*N_SC_PER_THRD_BLK;
    const uint32_t nShNoiseIntfEstElems = nRxAnt*N_SC_PER_THRD_BLK;

    const uint32_t nIterRwwProc = div_round_up(nShRwwElems, nThrds); // Number of iterations needed to process nShRwwElems with nThrds

    // Flexible shared memory tensors
    __shared__ int32_t shRwwStrides[3];
    __shared__ int32_t shTxDmrsStrides[2];
    __shared__ int32_t shNoiseIntfEstStrides[2];
    __shared__ int32_t shDiagRwwRwwStrides[1];
    __shared__ TCompute shRhoAdaptive;
    __shared__ TCompute shRwwTrace;

    extern __shared__ TComplexCompute smemBlk[];
    uint32_t smemOffset = 0;

    tensor_ref<TComplexCompute> shRww(smemBlk + smemOffset, shRwwStrides);
    smemOffset += nShRwwElems;

    tensor_ref<TComplexCompute> shTxDmrs(smemBlk + smemOffset, shTxDmrsStrides);    
    smemOffset += nShTxDmrsElems;

    tensor_ref<TComplexCompute> shNoiseIntfEst(smemBlk + smemOffset, shNoiseIntfEstStrides);
    smemOffset += nShNoiseIntfEstElems;

    tensor_ref<TComplexCompute> shDiagRwwRww(smemBlk + smemOffset, shDiagRwwRwwStrides);

    // Scrambling sequence
    __shared__ uint32_t shScrWords[N_MAX_DMRS_SYMS][N_DMRS_SCR_WORDS];
    __shared__ bool isLastCtaDone;
    
    uint32_t& interCtaSyncCnt = tInterCtaSyncCnt(ueGrpIdx);

    auto isGridEnabled = [](const uint8_t portIdx, const uint8_t dmrsGridIdx) -> bool
    {
        // Is the port enabled on the grid of interest? (used to gate DMRS signal generation on the grid, gate layer specific processing for the grid etc)
        bool enableGrid = (((portIdx & PORT_IDX_GRID_MSK) >> 1) == dmrsGridIdx) ? true : false;
        return enableGrid;
    };

    // Pre-compute isGridEnabled for each layer. Bit N of gridEnabled holds the value of isGridEnabled for layer N.
    // The maximum number of layers is 8. We pack these values into a single register to minimize register usage.
    uint32_t gridEnabled {0};
    {
        const uint32_t scIdx = threadIdx.x % N_SC_PER_THRD_BLK; // subcarrier index used for per iteration indexing
        const uint8_t dmrsGridIdx = scIdx % N_DMRS_GRIDS_PER_PRB;
        for (uint32_t i = 0; i < nLayers; i++) {
            if (isGridEnabled(pDmrsPortIdxs[i], dmrsGridIdx)) {
                gridEnabled |= (1 << i);
            }
        }
    }

    //--------------------------------------------------------------------------------------------------------
    // Initialization
    if(0 == thrdIdx)
    {
        isLastCtaDone = false;

        // Initialize strides for Rww matrix in shared memory
        // Size shRww: nRxAnt*nRxAnt
        shRwwStrides[0] = 1;
        shRwwStrides[1] = shRwwStrides[0]*nRxAnt;
        shRwwStrides[2] = shRwwStrides[1]*nRxAnt;

        // Initialize strides for TxDmrs in shared memory
        // Size shTxDmrs: N_SC_PER_THRD_BLK*nLayers
        shTxDmrsStrides[0] = 1;
        shTxDmrsStrides[1] = shTxDmrsStrides[0]*N_SC_PER_THRD_BLK;
        
        // Initialize strides for noise-interferece estimate in shared memory
        // Size shNoiseIntfEst: nRxAnt*N_SC_PER_THRD_BLK*nDmrsSyms
        shNoiseIntfEstStrides[0] = 1;
        shNoiseIntfEstStrides[1] = shNoiseIntfEstStrides[0]*nRxAnt;

        // shDiagRwwRww is the diagonal of Rww * Rww
        // Size shDiagRwwRww: nRxAnt
        shDiagRwwRwwStrides[0] = 1;
    }
    // thisThrdBlk.sync();

    //--------------------------------------------------------------------------------------------------------
    // 1. Generate Gold sequence. This sequence is generated once for all PRBs and all DMRS symbols processed by this thread block
    if(enableTfPrcd==0)
    {
    for(int32_t dmrsSymIdx = dmrsSymStart; dmrsSymIdx < dmrsSymStop; ++dmrsSymIdx)
    {
        for(int32_t dmrsScrGenItr = 0; dmrsScrGenItr < nDmrsScrBitGenIter; ++dmrsScrGenItr)
        {
            const uint32_t dmrsScrSeqWrWordIdx = dmrsScrGenItr*nDmrsScrBitsGenPerThrdBlkIter + thrdIdx;
            if(dmrsScrSeqWrWordIdx < N_DMRS_SCR_WORDS)
            {
                // Compute the scrambler sequence
                const uint32_t TWO_POW_17 = bit(17);
        
                uint32_t dmrsAbsSymIdx = pDmrsSymPos[dmrsSymIdx];
        
                // see 38.211 section 6.4.1.1.1.1
                uint32_t cInit = TWO_POW_17 * (slotNum * OFDM_SYMBOLS_PER_SLOT + dmrsAbsSymIdx + 1) * (2 * dmrsScrmId + 1) + (2 * dmrsScrmId) + scid;
                cInit &= ~bit(31);
        
                shScrWords[dmrsSymIdx][dmrsScrSeqWrWordIdx] = 
                descrambling::gold32(cInit, (dmrsScrGenAlignedStartBit + dmrsScrSeqWrWordIdx * N_DMRS_SCR_BITS_GEN_PER_THRD));
#ifdef ENABLE_DEBUG
                printf("cuPHY::Pusch::noiseIntfEstKernel - dmrsAbsSymIdx %d, slotNum %d, dmrsScrmId %d, scid %d, dmrsScrSeqWrWordIdx %d, cInit 0x%08x, dmrsScrGenAlignedStartBit %d, shScrWords[%d][%d] 0x%08x\n", 
                dmrsAbsSymIdx, slotNum, dmrsScrmId, scid, dmrsScrSeqWrWordIdx, cInit, (dmrsScrGenAlignedStartBit + dmrsScrSeqWrWordIdx*N_DMRS_SCR_BITS_GEN_PER_THRD), 
                dmrsSymIdx, dmrsScrSeqWrWordIdx, shScrWords[dmrsSymIdx][dmrsScrSeqWrWordIdx]);
#endif // ENABLE_DEBUG
            }
        }
    }

    // Ensure scrambling sequence generation is complete
    __syncthreads();
    } //if(enableTfPrcd==0)
        
    //--------------------------------------------------------------------------------------------------------
    for(int32_t prbIdx = 0; prbIdx < nPrbThisThrdBlk; prbIdx++)
    {
        // Assumes N_SC_PER_THRD_BLK*nRxAnt threads

        const uint32_t scIdx   = thrdIdx % N_SC_PER_THRD_BLK; // subcarrier index used for per iteration indexing
        const uint8_t rxAntIdx = thrdIdx / N_SC_PER_THRD_BLK;
        const uint8_t layerIdx = rxAntIdx;

        const uint32_t startPrbThisIter = startPrbThisThrdBlk + prbIdx;
        const uint32_t startScThisIter = startPrbThisIter*CUPHY_N_TONES_PER_PRB;
        const uint32_t intraThrdBlkRelScIdx = prbIdx*CUPHY_N_TONES_PER_PRB + scIdx; // 0 based relative subcarrier index (across all thread blocks) for HEst indexing       
        const uint32_t interThrdBlkRelScIdx = startScThisIter + scIdx; // 0 based relative subcarrier index (across all thread blocks) for HEst indexing       
        const uint32_t absScIdx = startSc + interThrdBlkRelScIdx; // startPrb based absoluate subcarrier index for DataRx indexing      

        const TComplexDataRx *data_rx = tDataRx.pAddr +
            tDataRx.strides[0] * absScIdx + tDataRx.strides[2] * rxAntIdx;

        // Frequency (subcarrier) based thread activation mask
        // Handle the case where intraThrdBlkRelScIdx >= nScThisThrdBlk or equivalently prbIdx >= nPrbThisThrdBlk
        bool thrdActive = intraThrdBlkRelScIdx < nScThisThrdBlk ? true : false;


        // Zero initialize shRww
        for(uint32_t rwwInitIterIdx = 0; rwwInitIterIdx < nIterRwwProc; ++rwwInitIterIdx)
        {
            uint32_t rwwLinIdx = rwwInitIterIdx * nThrds + thrdIdx;
            if(rwwLinIdx < nShRwwElems)
            {
                shRww.pAddr[rwwLinIdx] = cuGet<TComplexCompute>(0);
            }    
        }
        

        //--------------------------------------------------------------------------------------------------------
        // 2. DMRS signal generation
        // Note: All layers use the same scrambling sequence
        
        // DMRS scrambling bits generated correspond to subcarriers across frequency
        // e.g. 2 bits for tone 0(grid 0 or 1) | 2 bits for tone 1(grid 0 or 1) | 2 bits for tone 2(grid 0 or 1) | 2 bits for tone 3(grid 0 or 1) | ...
        const uint32_t dmrsGridToneIdx = (scIdx / N_DMRS_GRIDS_PER_PRB);
        const uint32_t dmrsRelGridToneIdx = prbIdx*N_DMRS_GRID_TONES_PER_PRB + dmrsGridToneIdx;
        const uint32_t dmrsToneScrSeqBitIdx = dmrsScrStartBitOffset + (dmrsRelGridToneIdx * N_DMRS_SCR_BITS_PER_TONE);
        const uint32_t dmrsScrSeqRdBitIdx = dmrsToneScrSeqBitIdx % N_DMRS_SCR_BITS_GEN_PER_THRD;
        const uint32_t dmrsScrSeqRdWordIdx = dmrsToneScrSeqBitIdx / N_DMRS_SCR_BITS_GEN_PER_THRD;

        for(int32_t dmrsSymIdx = dmrsSymStart; dmrsSymIdx < dmrsSymStop; ++dmrsSymIdx)
        {
            const uint8_t chEstIdx = (dmrsMaxLen == 1) ? dmrsSymIdx : dmrsSymIdx/2;
            if(thrdActive && (layerIdx < nLayers))
            {
                const uint32_t enableGrid = gridEnabled & (1 << layerIdx);

                shTxDmrs(scIdx, layerIdx) = cuGet<TComplexCompute>(0);
                
                if(enableGrid)
                {
                    if(enableTfPrcd==0)
                    {
                        const uint8_t portIdx = pDmrsPortIdxs[layerIdx];

                        //--------------------------------------------------------------------------------------------------------
                        // 2a. Generate scrambling sequence (QAM4 symbols)
                        int8_t scrIBit = (shScrWords[dmrsSymIdx][dmrsScrSeqRdWordIdx] >> dmrsScrSeqRdBitIdx) & 0x1;
                        int8_t scrQBit = (shScrWords[dmrsSymIdx][dmrsScrSeqRdWordIdx] >> (dmrsScrSeqRdBitIdx + 1)) & 0x1;
                
                        TComplexCompute scrSeq =
                            cuGet<TComplexCompute>((1 - 2 * scrIBit) * RECIPROCAL_SQRT2, (1 - 2 * scrQBit) * RECIPROCAL_SQRT2);
                                    
                        //--------------------------------------------------------------------------------------------------------
                        // 2b. Apply cover codes (gridShift, fOCC, tOCC) to generate a copy of the transmitted DMRS signal
                        bool enableFOCC = (portIdx & PORT_IDX_FOCC_MSK) ? true : false; // fOCC enabled for odd ports only
                        bool enableTOCC = (portIdx & PORT_IDX_TOCC_MSK) ? true : false; // tOCC enabled for ports 4-7
                        
                        int8_t fOCC = (enableFOCC && (dmrsGridToneIdx & 0x1)) ? -1 : 1; // -1 for odd grid tones and +1 for even grid tones
                        int8_t tOCC = (enableTOCC && ((dmrsMaxLen == 2 && dmrsSymIdx % 2 == 1))) ? -1 : 1; // -1 for 2nd DMRS symbol in the double DMRS (maxLen = 1) and +1 for 1st DMRS symbol in the double DMRS (maxLen = 0 or 1)
        
                        shTxDmrs(scIdx, layerIdx) = scrSeq * (dmrsScale * (fOCC * tOCC));
    
#ifdef ENABLE_DEBUG
                        printf("cuPHY::Pusch::noiseIntfEstKernel - shDmrs[%04d][%1d][%1d] %010.7f+j%010.7f addr %p scrSeq %010.7f+j%010.7f scrIQ (%d,%d) dmrsScrSeqRdWordIdx %d dmrsScrSeqRdBitIdx %02d dmrsGridToneIdx %04d dmrsToneScrSeqBitIdx %02d portIdx %1d fOCC %2d tOCC %2d dmrsGridIdx %1d thrdIdx %04d blockIdx (%d %d %d) threadIdx (%d %d %d)\n",
                               interThrdBlkRelScIdx,
                               layerIdx,
                               dmrsSymIdx,
                               shTxDmrs(scIdx, layerIdx).x,
                               shTxDmrs(scIdx, layerIdx).y,
                               shTxDmrs.pAddr + shTxDmrs.offset(scIdx, layerIdx),
                               scrSeq.x,
                               scrSeq.y,
                               scrIBit,
                               scrQBit,
                               dmrsScrSeqRdWordIdx,
                               dmrsScrSeqRdBitIdx,
                               dmrsGridToneIdx,
                               dmrsToneScrSeqBitIdx,                           
                               portIdx,
                               fOCC,
                               tOCC,
                               dmrsGridIdx,
                               thrdIdx,
                               blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z);
#endif // ENABLE_DEBUG
                    }
                    else if(enableTfPrcd==1)
                    {
                        uint16_t M_ZC  = N_DMRS_GRID_TONES_PER_PRB * nPrb; //different from DMRS_ABS_TONE_IDX
                        int u = 0;
                        int v = 0;
                        if(drvdUeGrpPrms.optionalDftSOfdm)
                        {
                            u = (int)drvdUeGrpPrms.lowPaprGroupNumber;
                            v = (int)drvdUeGrpPrms.lowPaprSequenceNumber;
                        }
                        else
                        {
                            const uint32_t puschIdentity          = drvdUeGrpPrms.puschIdentity;
                            const uint8_t  groupOrSequenceHopping = drvdUeGrpPrms.groupOrSequenceHopping;
                            const uint8_t  N_symb_slot            = drvdUeGrpPrms.N_symb_slot;
                      
                            int f_gh       = 0;
                            
                            if(groupOrSequenceHopping==1)
                            {
                                uint32_t cInit = floor(puschIdentity/30);
                                for(int m = 0; m < 8; m++)
                                {
                                    uint32_t idxSeq = 8 * (slotNum * N_symb_slot + pDmrsSymPos[dmrsSymIdx]) + m;
                                    f_gh = f_gh + ((descrambling::gold32(cInit, idxSeq) >> (idxSeq % 32)) & 0x1) * (1 << m);
                                }
                                f_gh = f_gh % 30;
    //                            if((blockIdx.x==0)&&(blockIdx.y==0)&&(threadIdx.x==0)&&(threadIdx.y==0))
    //                            {
    //                                printf("f_gh[%d]\n", f_gh);
    //                            }
                            }
                            else if(groupOrSequenceHopping==2)
                            {
                                if(M_ZC > 6 * CUPHY_N_TONES_PER_PRB)
                                {
                                    uint32_t idxSeq = slotNum * N_symb_slot + pDmrsSymPos[dmrsSymIdx];
                                    v = (descrambling::gold32(puschIdentity, idxSeq) >> (idxSeq % 32)) & 0x1;
                                    
    //                                if((blockIdx.x==0)&&(blockIdx.y==0)&&(threadIdx.x==0)&&(threadIdx.y==0))
    //                                {
    //                                    printf("idxSeq[%d]v[%d]\n", idxSeq, v);
    //                                }
                                }
                            }
                            
                            u = (f_gh + puschIdentity)%30;
                        }
                        uint16_t rIdx = startPrbThisIter * N_DMRS_GRID_TONES_PER_PRB + dmrsGridToneIdx;
#ifdef ENABLE_COMMON_DFTSOFDM_DESCRCODE_SUBROUTINE
                        float2 descrCode = gen_pusch_dftsofdm_descrcode(M_ZC, rIdx, u, v, nPrb, d_phi_6, d_phi_12, d_phi_18, d_phi_24, d_primeNums);
#else
                        float2 descrCode = gen_pusch_dftsofdm_descrcode(M_ZC, rIdx, u, v, nPrb);
#endif
                        shTxDmrs(scIdx, layerIdx) = cuGet<TComplexCompute>(descrCode.x, descrCode.y) * dmrsScale;
                    }
                }

#ifdef ENABLE_DEBUG
                printf("cuPHY::Pusch::noiseIntfEstKernel - shDmrs[%04d][%1d][%1d] %010.7f+j%010.7f  addr %p enableGrid %1d portIdx %02d dmrsGridIdx %1d thrdIdx %04d blockIdx (%d %d %d) threadIdx (%d %d %d)\n", interThrdBlkRelScIdx, layerIdx, dmrsSymIdx, shTxDmrs(scIdx, layerIdx).x, shTxDmrs(scIdx, layerIdx).y, shTxDmrs.pAddr + shTxDmrs.offset(scIdx, layerIdx), enableGrid, portIdx, dmrsGridIdx, thrdIdx, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z);
#endif   
            }
            __syncthreads();

            //--------------------------------------------------------------------------------------------------------
            // 3. Generate noise-interference free DMRS signal (to within channel estimation error) at the receiver by applying estimated 
            // channel to the generated DMRS signal
            if(thrdActive && (rxAntIdx < nRxAnt))
            {
                TComplexCompute rxPilotEstNoNoiseIntf = cuGet<TComplexCompute>(0);

                // Matrix-vector multiply
                // Inner product of row "rxAntIdx" of H with column vector shTxDmrs of length "nLayers"
                const int *Hest_strides = tHEst.strides;
                const TComplexStorageIn *Hest = tHEst.pAddr +
                    rxAntIdx*Hest_strides[0] + interThrdBlkRelScIdx*Hest_strides[2] + chEstIdx*Hest_strides[3];
                for(uint8_t layerIdx = 0; layerIdx < nLayers; ++layerIdx)
                {
                    const uint32_t enableGrid = gridEnabled & (1 << layerIdx);
                    if(enableGrid)
                    {
                        rxPilotEstNoNoiseIntf += (type_convert<TComplexCompute>(Hest[layerIdx*Hest_strides[1]]) * shTxDmrs(scIdx, layerIdx));
                    }
    
#ifdef ENABLE_DEBUG
                    TComplexCompute chEst = type_convert<TComplexCompute>(tHEst(rxAntIdx, layerIdx, interThrdBlkRelScIdx, chEstIdx));
                    printf("cuPHY::Pusch::noiseIntfEstKernel - rxPilotEstNoNoiseIntf[%03d][%04d][%02d][%1d] = %010.7f+j%010.7f chEst[%03d][%02d][%1d][%1d] = %010.7f+j%010.7f txDmrs[%03d][%1d] = %010.7f+j%010.7f thrdIdx %04d\n", ueGrpIdx, interThrdBlkRelScIdx, rxAntIdx, dmrsSymIdx, cuReal(rxPilotEstNoNoiseIntf), cuImag(rxPilotEstNoNoiseIntf), interThrdBlkRelScIdx, rxAntIdx, layerIdx, chEstIdx, cuReal(chEst), cuImag(chEst), scIdx, layerIdx, cuReal(shTxDmrs(scIdx, layerIdx)), cuImag(shTxDmrs(scIdx, layerIdx)), thrdIdx);
#endif
                }

                const int32_t data_rx_offset = tDataRx.strides[1]*pDmrsSymPos[dmrsSymIdx];
                TComplexCompute rxPilot = type_convert<TComplexCompute>(data_rx[data_rx_offset]);
                shNoiseIntfEst(rxAntIdx, scIdx) = rxPilot - rxPilotEstNoNoiseIntf;

#ifdef ENABLE_DEBUG
                printf("cuPHY::Pusch::noiseIntfEstKernel - noiseIntfEst[%03d][%04d][%02d][%1d] = %010.7f+j%010.7f rxPilot = %010.7f+j%010.7f rxPilotEstNoNoiseIntf = %010.7f+j%010.7f thrdIdx %04d\n", ueGrpIdx, interThrdBlkRelScIdx, rxAntIdx, dmrsSymIdx, cuReal(shNoiseIntfEst(rxAntIdx, scIdx, dmrsSymIdx)), cuImag(shNoiseIntfEst(rxAntIdx, scIdx, dmrsSymIdx)), cuReal(rxPilot), cuImag(rxPilot), cuReal(rxPilotEstNoNoiseIntf), cuImag(rxPilotEstNoNoiseIntf), thrdIdx);
#endif // ENABLE_DEBUG
            }
            __syncthreads();

            //--------------------------------------------------------------------------------------------------------
            // 4. Compute and accumulate noise-interference co-variance matrix (accumulation across subcarriers and time i.e. nDmrsSyms)
            const TCompute scale = (nDmrsCdmGrpsNoData == 1) ?
                2.0f / (CUPHY_N_TONES_PER_PRB * nDmrsSyms) : 1.0f / (CUPHY_N_TONES_PER_PRB * nDmrsSyms);
            if (! noiseCovFlag)
            {
                // We do not need the full covariance matrix, so only compute the diagonal.
                // The diagonal terms are the variances, which are real-valued.
                for (uint32_t antIdx = thrdIdx; antIdx < nRxAnt; antIdx += nThrds)
                {
                    TCompute rww {};
                    if (nDmrsCdmGrpsNoData != 1)
                    {
                        for (uint32_t scIdx = 0; scIdx < N_SC_PER_THRD_BLK; scIdx++)
                        {
                            const TComplexCompute est = shNoiseIntfEst(antIdx, scIdx);
                            rww += est.x*est.x + est.y*est.y;
                        }
                    }
                    else
                    {
                        for (uint32_t scIdx = 0; scIdx < N_SC_PER_THRD_BLK; scIdx += 2)
                        {
                            const TComplexCompute est = shNoiseIntfEst(antIdx, scIdx);
                            rww += est.x*est.x + est.y*est.y;
                        }
                    }
                    // The diagonal terms are real-valued, so only update the real component of shRww.
                    // The imaginary component was zero-initialized above and will remain zero.
                    shRww(antIdx, antIdx).x += scale * rww;
                }
            }
            else
            {
                const uint32_t nRwwElems = nRxAnt * nRxAnt;
                for (uint32_t rwwLinIdx = thrdIdx; rwwLinIdx < nRwwElems; rwwLinIdx += nThrds)
                {
                    const uint8_t rxAntIdx1 = rwwLinIdx % nRxAnt;
                    const uint8_t rxAntIdx2 = rwwLinIdx / nRxAnt;
                    // The covariance matrix is Hermitian, so we could exploit divergence here.
                    // Also, the diagonal is real-valued and accumulates values multiplied by their
                    // own conjugate. However, exploiting these features can cause warp divergence
                    // and generated longer run-times, at least for smaller antenna counts. This
                    // may be worth re-visiting if we need the covariance matrices for larger antenna
                    // counts.
                    TComplexCompute rww {};
                    if (nDmrsCdmGrpsNoData != 1)
                    {
                        for (uint32_t scIdx = 0; scIdx < N_SC_PER_THRD_BLK; scIdx++)
                        {
                            rww += shNoiseIntfEst(rxAntIdx1, scIdx) * cuConj(shNoiseIntfEst(rxAntIdx2, scIdx));
                        }
                    }
                    else
                    {
                        for (uint32_t scIdx = 0; scIdx < N_SC_PER_THRD_BLK; scIdx += 2)
                        {
                            rww += shNoiseIntfEst(rxAntIdx1, scIdx) * cuConj(shNoiseIntfEst(rxAntIdx2, scIdx));
                        }
                    }
                    shRww(rxAntIdx1, rxAntIdx2).x += scale * rww.x;
                    shRww(rxAntIdx1, rxAntIdx2).y += scale * rww.y;
                }

                // For the nCov shrinkage methods, we additionally need the trace of Rww*Rww
                if (eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW ||
                    eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_OAS)
                {
                    __syncthreads();

                    for (uint32_t i = thrdIdx; i < nRxAnt; i += thisThrdBlk.size())
                    {
                        TComplexCompute diag{};
                        for (uint32_t j = 0; j < nRxAnt; j++)
                        {
                            const TComplexCompute val = shRww(i,j);
                            diag.x += val.x*val.x + val.y*val.y;
                        }
                        shDiagRwwRww(i) = diag;
                    }
                }
            }
            __syncthreads();
        }

        //--------------------------------------------------------------------------------------------------------
        // Average noise-interference co-variance matrix and feed into inverse cholesky factor compute. 
        // Also calculate sum across its diagonal in prepration for noise variance compute
        // (sum of diagonal => accumulation across nRxAnt and additionally accumulate across all PRBs in the UE group)
        if (tile.meta_group_rank() == 0)
        {
            TCompute noisePwr = static_cast<TCompute>(0.0);
            for (uint32_t antIdx = tile.thread_rank(); antIdx < nRxAnt; antIdx += WARP_SIZE)
            {
                TComplexCompute rww = shRww(antIdx, antIdx);
                rww.x += CUPHY_NOISE_REGULARIZER;
                noisePwr += fabsf(cuReal(rww));
                shRww(antIdx, antIdx) = rww;
            }
            const TCompute sumNoisePwr = cg::reduce(tile, noisePwr, cg::plus<TCompute>());
            if (tile.thread_rank() == 0)
            {
#if USE_PUSCH_PER_UE_PREQ_NOISE_VAR
                atomicAdd(const_cast<TCompute*>(tNoiseIntfVar.pAddr + tNoiseIntfVar.offset(pAbsUeIdxs[0])), sumNoisePwr);
#else
                atomicAdd(const_cast<TCompute*>(tNoiseIntfVar.pAddr + tNoiseIntfVar.offset(ueGrpIdx)), sumNoisePwr);
#endif
                shRwwTrace = sumNoisePwr;
            }

            __syncwarp();

            if (noiseShrinkageFlag)
            {
                TCompute tracePartial = static_cast<TCompute>(0.0);
                for (uint32_t antIdx = tile.thread_rank(); antIdx < nRxAnt; antIdx += WARP_SIZE)
                {
                    tracePartial += shDiagRwwRww(antIdx).x;
                }
                // The trace of Rww * Rww
                const TCompute trace_RwwRww = cg::reduce(tile, tracePartial, cg::plus<TCompute>());
                shRhoAdaptive = noiseIntfShrinkageRho<TCompute>(eqCoeffAlgo, trace_RwwRww, sumNoisePwr,
                                                               nDmrsCdmGrpsNoData, nDmrsSyms, nRxAnt);
            }
        }

        __syncthreads();

        // Apply shrinkage to the covariance method, if required
        if (eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW ||
            eqCoeffAlgo == PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_OAS)
        {
            // nCov_shrinked = (1-rho_adaptive)*Rtmp + rho_adaptive*real(trace(Rtmp))/nAnt*eye(nAnt);
            const uint32_t nRwwElems = nRxAnt * nRxAnt;
            for (uint32_t rwwLinIdx = thrdIdx; rwwLinIdx < nRwwElems; rwwLinIdx += nThrds)
            {
                const uint8_t rxAntIdx1 = rwwLinIdx % nRxAnt;
                const uint8_t rxAntIdx2 = rwwLinIdx / nRxAnt;
                const TComplexCompute val = shRww(rxAntIdx1, rxAntIdx2);
                shRww(rxAntIdx1, rxAntIdx2) = noiseIntfApplyShrinkage<TComplexCompute, TCompute>(
                    val, shRhoAdaptive, shRwwTrace, nRxAnt, rxAntIdx1 == rxAntIdx2);
            }
            __syncthreads();
        }

#ifdef ENABLE_DEBUG        
        if(0 == thrdIdx)
        {
            printf("cuPHY::Pusch::noiseIntfEstKernel: prbGrpIdx %d ueGrpIdx %d prbIdx %d startPrbThisIter %d nPrbThisThrdBlk %d\n", prbGrpIdx, ueGrpIdx, prbIdx, startPrbThisIter, nPrbThisThrdBlk);
        }
#endif // ENABLE_DEBUG

        if(noiseCovFlag)
        {
            cholFactorInv<TCompute, 
                          TStorageOut>(startPrbThisIter, nRxAnt, shRww, tLwInv);

        }
    }

    // Logic to ensure all thread blocks in the grid complete (ending in writes to tNoiseIntfVar above)
    if(0 == thrdIdx)
    {
        // Ensure interCtaSyncCnt is incremented only after the tNoiseIntfVar global memory writes have been completed.
        // Note that while the global memory access above is atomic, it does not imply ordering constraints for memory operations,
        // hence a threadfence is still needed.
        __threadfence(); //<--

        uint32_t syncCnt = atomicInc(const_cast<uint32_t*>(&interCtaSyncCnt), nUeGrpThrdBlksNeeded);
        
        // Is this the last CTA to be processed for this user group?        
        isLastCtaDone = (syncCnt == (nUeGrpThrdBlksNeeded - 1)) ? true : false;

#ifdef ENABLE_DEBUG
        printf("cuPHY::Pusch::noiseIntfEstKernel: prbGrpIdx %d ueGrpIdx %d isLastCtaDone %u nUeGrpThrdBlksNeeded %d syncCnt %d interCtaSyncCnt %d\n", prbGrpIdx, ueGrpIdx, isLastCtaDone, nUeGrpThrdBlksNeeded, syncCnt, interCtaSyncCnt);
#endif
    }

    __syncthreads();
 
    // Use one thread block per UE group to average noise-interference variance across nRxAnt, nPrb and convert from linear to dB
    if(isLastCtaDone)
    {
        if(0 == thrdIdx)
        {
            // Average across across Rx antenna and PRBs allocated to this UE group
#if USE_PUSCH_PER_UE_PREQ_NOISE_VAR
            TCompute avgNoiseIntfVar     = type_convert<TCompute>(tNoiseIntfVar(pAbsUeIdxs[0])) / (nRxAnt * nPrb);
#else
            TCompute avgNoiseIntfVar     = type_convert<TCompute>(tNoiseIntfVar(ueGrpIdx)) / (nRxAnt * nPrb);
#endif
            invNoiseVarLinear            = float(1.0f / avgNoiseIntfVar);
            drvdUeGrpPrms.noiseVarForDtx = float(avgNoiseIntfVar);
            //if(DMRS_SYMBOL_IDX==CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT)
            {
                TCompute noiseIntfVarDb      = 10*log10f(avgNoiseIntfVar) + NOISE_EST_CORRECTION_DB;
#if USE_PUSCH_PER_UE_PREQ_NOISE_VAR
                // noiseVarPreEq per UE
                for(uint32_t i = 0; i < nUes; ++i)
                {      
                    tNoiseIntfVar(pAbsUeIdxs[i]) = type_convert<TStorageOut>(noiseIntfVarDb);  
                } 
#else
                // noiseVarPreEq per UEGRP
                tNoiseIntfVar(ueGrpIdx) = type_convert<TStorageOut>(noiseIntfVarDb);   
#endif
            }
            if(DMRS_SYMBOL_IDX==CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0)
            {
                interCtaSyncCnt = 0; //reset for full-slot processing  
            }
#ifdef ENABLE_DEBUG
            // printf("cuPHY::Pusch::noiseIntfEstKernel - nSymb %d nRxAnt %d nUeGrps %d nThrds %d nIter %d ueGrpIdx %d\n", nSymb, nRxAnt, nUeGrps, nThrds, nIter, ueGrpIdx2);
            printf("cuPHY::Pusch::noiseIntfEstKernel - noiseIntfVar: ueGrp[%d] %010.7f db (Lin: %010.7f)\n", ueGrpIdx, noiseIntfVarDb, avgNoiseIntfVar);
#endif
        }
    }
  } //noiseIntfEstKernel

 template<uint32_t N_PRB_PER_THRD_BLK, typename TCompute>           // N_PRB_PER_THRD_BLK # of PRBs processed in a thread block
 void puschRxNoiseIntfEst::noiseIntfEstLaunchGeo(uint16_t nMaxPrb,
                                                 uint16_t nRxAnt,
                                                 uint16_t nUeGrps,
                                                 dim3&    gridDim,
                                                 dim3&    blockDim,
                                                 size_t&  sharedMemBytes)
 { 
     // Number of thread blocks needed to process a UE group with nMaxPrb allocation
     uint32_t nThrdBlksPerUeGrp = div_round_up<uint32_t>(nMaxPrb, N_PRB_PER_THRD_BLK);

     static constexpr uint32_t N_SC_PER_THRD_BLK = CUPHY_N_TONES_PER_PRB;
     blockDim.x = N_SC_PER_THRD_BLK*nRxAnt;
     blockDim.y = N_PRB_PER_THRD_BLK;
     blockDim.z = 1;
 
     gridDim.x = nThrdBlksPerUeGrp;
     gridDim.y = nUeGrps;
     gridDim.z = 1;

    const uint32_t nShRwwElems = nRxAnt*nRxAnt*N_PRB_PER_THRD_BLK;
    const uint32_t nShTxDmrsElems = nRxAnt*N_SC_PER_THRD_BLK*N_PRB_PER_THRD_BLK; // actual size: nLayers*N_SC_PER_THRD_BLK*N_PRB_PER_THRD_BLK
    const uint32_t nShNoiseIntfEstElems = nRxAnt*N_SC_PER_THRD_BLK*N_PRB_PER_THRD_BLK; // nRxAnt*N_SC_PER_THRD_BLK*nDmrsSymbols
    const uint32_t nShNoiseIntfVar = CUPHY_ENABLE_SUB_SLOT_PROCESSING == 1 ? nMaxPrb : 0; // only for sub-slot processing kernel
    const uint32_t nShDiagRwwRwwElems = nRxAnt*N_PRB_PER_THRD_BLK;

    sharedMemBytes = (nShRwwElems + nShTxDmrsElems + nShNoiseIntfEstElems + nShDiagRwwRwwElems) * sizeof(typename complex_from_scalar<TCompute>::type);
    sharedMemBytes+= nShNoiseIntfVar * sizeof(TCompute);

 #ifdef ENABLE_DEBUG
     NVLOGI_FMT(NVLOG_PUSCH, "{}: blockDim ({},{},{}), gridDim ({},{},{}), sharedMemBytes {} N_SC_PER_THRD_BLK {} nRxAnt {} nThrdBlksPerUeGrp {} nMaxPrb {}", __FUNCTION__, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z, sharedMemBytes, N_SC_PER_THRD_BLK, nRxAnt, nThrdBlksPerUeGrp, nMaxPrb);
 #endif
 }
 
 template <typename TStorageIn,
           typename TDataRx,
           typename TStorageOut,
           typename TCompute,
           uint32_t N_PRB_PER_THRD_BLK>
 void puschRxNoiseIntfEst::noiseIntfEst(uint16_t                             nMaxPrb,
                                        uint16_t                             nRxAnt,
                                        uint16_t                             nUeGrps,
                                        uint8_t                              enableDftSOfdm,
                                        uint8_t                              dmrsSymbolIdx,
                                        cuphyPuschRxNoiseIntfEstLaunchCfg_t& launchCfg,
                                        bool                                 allAntennaCountsMatch)
 {
     static constexpr uint32_t N_DMRS_GRIDS_PER_PRB    = 2;
     CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = launchCfg.kernelNodeParamsDriver;


     if(enableDftSOfdm==1)
     {
         if(dmrsSymbolIdx==CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT)
         {
             static constexpr uint8_t DMRS_SYMBOL_IDX    = CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT;
             void* kernelFunc = reinterpret_cast<void*>(noiseIntfEstKernel<TStorageIn,
                                                                           TDataRx,
                                                                           TStorageOut,
                                                                           TCompute,
                                                                           N_DMRS_GRIDS_PER_PRB,
                                                                           N_PRB_PER_THRD_BLK,
                                                                           DMRS_SYMBOL_IDX>);
             {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
         }
         else if(dmrsSymbolIdx==CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0)
         {
             static constexpr uint8_t DMRS_SYMBOL_IDX    = CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0;
             void* kernelFunc = reinterpret_cast<void*>(noiseIntfEstKernel<TStorageIn,
                                                                           TDataRx,
                                                                           TStorageOut,
                                                                           TCompute,
                                                                           N_DMRS_GRIDS_PER_PRB,
                                                                           N_PRB_PER_THRD_BLK,
                                                                           DMRS_SYMBOL_IDX>);
             {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
         }
     }
     else if(enableDftSOfdm==0)
     {
        #define CUPHY_PUSCH_NOISE_INTF_KERNEL_RX_TEMPLATE(N_RX_ANT) \
            do { \
                kernelFunc = reinterpret_cast<void*>(noiseIntfEstNoDftSOfdmKernel<TStorageIn, \
                                                                                  TDataRx, \
                                                                                  TStorageOut, \
                                                                                  TCompute, \
                                                                                  N_DMRS_GRIDS_PER_PRB, \
                                                                                  N_PRB_PER_THRD_BLK, \
                                                                                  DMRS_SYMBOL_IDX, \
                                                                                  N_RX_ANT>); \
            } while (0);

        // Antenna-count dispatch for one DMRS mode. Both DMRS modes select identically, so the body
        // lives here once: a change to the antenna dispatch cannot be applied to one mode only.
        // Template specialize some uniform antenna configurations; the default case uses a generic
        // kernel that handles arbitrary nRxAnt values. Batch sizes above 2 PRBs/CTA are only ever
        // requested for the warp-aligned antenna count: GetKernelNumPrbsPerCta() returns 4 or 8 only
        // when noiseIntfEstUseWarpAligned(nRxAnt) holds. Instantiating the other antenna counts for
        // those batches emits kernels that can never be launched (it doubled the compiled nRxAnt=8
        // footprint), so restrict them here.
        #define CUPHY_PUSCH_NOISE_INTF_SELECT_RX(DMRS_IDX) \
            do { \
                static constexpr uint8_t DMRS_SYMBOL_IDX = DMRS_IDX; \
                void *kernelFunc { nullptr }; \
                if constexpr (N_PRB_PER_THRD_BLK > 2) \
                { \
                    /* Two terms on purpose: the predicate keeps this coupled to the invariant in  */ \
                    /* GetKernelNumPrbsPerCta(), the literal pins dispatch to the antenna count    */ \
                    /* this TEMPLATE(4) instantiation is built for. If either broke, kernelFunc    */ \
                    /* stays null and cudaGetFuncBySymbol() fails loudly instead of mismatching.   */ \
                    if (noiseIntfEstUseWarpAligned(nRxAnt) && (4 == nRxAnt)) { CUPHY_PUSCH_NOISE_INTF_KERNEL_RX_TEMPLATE(4); } \
                } \
                else \
                { \
                    switch (nRxAnt) \
                    { \
                        case 4:  CUPHY_PUSCH_NOISE_INTF_KERNEL_RX_TEMPLATE(4);  break; \
                        case 8:  CUPHY_PUSCH_NOISE_INTF_KERNEL_RX_TEMPLATE(8);  break; \
                        case 16: CUPHY_PUSCH_NOISE_INTF_KERNEL_RX_TEMPLATE(16); break; \
                        default: CUPHY_PUSCH_NOISE_INTF_KERNEL_RX_TEMPLATE(0);  break; \
                    } \
                } \
                {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));} \
            } while (0)


         if (allAntennaCountsMatch)
         {
            if(dmrsSymbolIdx==CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT)        { CUPHY_PUSCH_NOISE_INTF_SELECT_RX(CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT); }
            if(dmrsSymbolIdx==CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0) { CUPHY_PUSCH_NOISE_INTF_SELECT_RX(CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0); }
         }
         else
         {
            if(dmrsSymbolIdx==CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT)
            {
                void *kernelFunc { nullptr };
                static constexpr uint8_t DMRS_SYMBOL_IDX    = CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT;
                CUPHY_PUSCH_NOISE_INTF_KERNEL_RX_TEMPLATE(0);
                {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
            }
            if(dmrsSymbolIdx==CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0)
            {
                void *kernelFunc { nullptr };
                static constexpr uint8_t DMRS_SYMBOL_IDX    = CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0;
                CUPHY_PUSCH_NOISE_INTF_KERNEL_RX_TEMPLATE(0);
                {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, kernelFunc));}
            }
         }
         #undef CUPHY_PUSCH_NOISE_INTF_SELECT_RX
         #undef CUPHY_PUSCH_NOISE_INTF_KERNEL_RX_TEMPLATE
     }
     
     size_t sharedMemBytes = 0;
     dim3 blockDim, gridDim;
     noiseIntfEstLaunchGeo<N_PRB_PER_THRD_BLK, TCompute>(nMaxPrb, nRxAnt, nUeGrps, gridDim, blockDim, sharedMemBytes);
 
     // The no-DFT-S-OFDM kernel uses a warp-aligned layout (one PRB per warp) for the compile-time
     // small-antenna specialization: blockDim.x is the warp size instead of N_SC_PER_THRD_BLK*nRxAnt.
     // The per-PRB shared-memory allocation is unchanged, so sharedMemBytes stays valid.
     // Gate on allAntennaCountsMatch too: a mixed-antenna launch runs the generic (NRXANT==0)
     // kernel even when the maximum antenna count is 4, and that kernel's lane mapping assumes
     // blockDim.x == N_SC_PER_THRD_BLK*nRxAnt. Forcing 32 there would break its (sc,ant)
     // decomposition, which requires blockDim.x to be a multiple of N_SC_PER_THRD_BLK.
     if (enableDftSOfdm == 0 && allAntennaCountsMatch && noiseIntfEstUseWarpAligned(nRxAnt))
     {
         blockDim.x = 32; // WARP_SIZE
     }

     kernelNodeParamsDriver.blockDimX = blockDim.x;
     kernelNodeParamsDriver.blockDimY = blockDim.y;
     kernelNodeParamsDriver.blockDimZ = blockDim.z;
     
     kernelNodeParamsDriver.gridDimX = gridDim.x;
     kernelNodeParamsDriver.gridDimY = gridDim.y;
     kernelNodeParamsDriver.gridDimZ = gridDim.z;
 
     kernelNodeParamsDriver.extra          = nullptr;
     kernelNodeParamsDriver.sharedMemBytes = sharedMemBytes;
 }

 // warpAlignedEligible: the caller's launch actually uses the warp-aligned layout (compile-time
 // 4R specialization AND every UE group in the launch has that antenna count). The 4/8-PRB
 // batches below are only valid for that layout, so they must not be chosen from nRxAnt alone --
 // a mixed-antenna launch runs the generic kernel even when the max antenna count is 4.
 static uint16_t GetKernelNumPrbsPerCta(uint16_t nRxAnt, uint16_t nMaxPrb, uint16_t nUeGrps, bool warpAlignedEligible)
 {
    // The CTA size is at minimum nRxAnt * N_SC_PER_THRD_BLK. Thus, for large nRxAnt, we already
    // have large CTAs and processing multiple PRBs per CTA would yield very large CTAs with
    // high shared memory usage. With two PRBs per CTA, the maximum nRxAnt that still fits
    // within the 1024 thread limit is 42. Thus, for nRxAnt > 32, we always process 1 PRB per CTA.
    if (nRxAnt > 32) {
        return 1;
    }
    // The maximum grid size is nMaxPrb * nUeGrps. We want high occupancy, but after achieving high occupancy,
    // would like to batch PRBs together into a single CTA.
    // We consider a "small" grid to have fewer than 8 CTAs/SM. If processing 2 PRBs per CTA would bring
    // us below that threshold, then we only process 1 PRB per CTA.
    const uint32_t PUSCH_APPROX_SMS = 100;
    const uint32_t TARGET_CTAS_PER_SM = 8*2; // Doubled because setting PRBs per CTA to 2 would cut the grid in half
    const uint32_t SMALL_GRID_THRESHOLD = PUSCH_APPROX_SMS * TARGET_CTAS_PER_SM;
    const uint32_t max_grid_size = static_cast<uint32_t>(nMaxPrb) * static_cast<uint32_t>(nUeGrps);
    if (max_grid_size < SMALL_GRID_THRESHOLD) {
        return 1;
    }
    // The warp-aligned small-antenna kernel maps each PRB to a single warp, so its CTAs are only
    // 32*nPrb threads. Batch more PRBs per CTA to amortize the fixed per-CTA overhead (gold-sequence
    // generation and the inter-CTA reduction handshake) over more work. The grid shrinks by the same
    // factor the CTA grows, so warp-occupancy is preserved; only batch when the grid is large enough
    // to still fill the machine afterwards.
    if (warpAlignedEligible && (max_grid_size >= 4u * SMALL_GRID_THRESHOLD)) {
        return 8;
    }
    if (warpAlignedEligible && (max_grid_size >= 2u * SMALL_GRID_THRESHOLD)) {
        return 4;
    }
    return 2;
 }

 template <typename TStorageIn,
           typename TDataRx,
           typename TStorageOut,
           typename TCompute>
 void puschRxNoiseIntfEst::kernelSelectL0(uint16_t                   nMaxPrb,
                                          uint16_t                   nRxAnt,
                                          uint16_t                   nUeGrps,
                                          uint8_t                    enableDftSOfdm,
                                          uint8_t                    dmrsSymbolIdx,
                                          cuphyPuschRxNoiseIntfEstLaunchCfg_t& launchCfg,
                                          bool                       allAntennaCountsMatch)
 {
    // The warp-aligned layout is only used when the compile-time 4R kernel is actually selected,
    // which requires every UE group in the launch to have that antenna count (see kernelSelectL0).
    const bool warpAlignedEligible = (0 == enableDftSOfdm) && allAntennaCountsMatch &&
                                     noiseIntfEstUseWarpAligned(nRxAnt);
    const uint32_t num_prbs_per_cta = GetKernelNumPrbsPerCta(nRxAnt, nMaxPrb, nUeGrps, warpAlignedEligible);
    // The DFT-S-OFDM kernel still iterates over N_PRB_PER_THRD_BLK prbs per CTA, but the
    // no DFT-S-OFDM kernel launches a larger CTA when N_PRB_PER_THRD_BLK > 1 and
    // then processes the PRBs concurrently. We do not want to change the behavior of the
    // DFT-S-OFDM kernel, so we keep N_PRB_PER_THRD_BLK == 2 in that case.
    // The DFT-S-OFDM kernel always processes 2 PRBs per CTA (its behavior must not change). The
    // no-DFT-S-OFDM kernel processes N_PRB_PER_THRD_BLK PRBs concurrently, and for the warp-aligned
    // small-antenna path GetKernelNumPrbsPerCta may request a larger batch (4) to amortize per-CTA
    // overhead. num_prbs_per_cta == 4 is only ever returned for that warp-aligned path.
    if (enableDftSOfdm == 1) {
        constexpr uint32_t N_PRB_PER_THRD_BLK = 2;
        noiseIntfEst<TStorageIn, TDataRx, TStorageOut, TCompute, N_PRB_PER_THRD_BLK>(
            nMaxPrb,
            nRxAnt,
            nUeGrps,
            enableDftSOfdm,
            dmrsSymbolIdx,
            launchCfg,
            allAntennaCountsMatch);
    } else if (num_prbs_per_cta == 8) {
        constexpr uint32_t N_PRB_PER_THRD_BLK = 8;
        noiseIntfEst<TStorageIn, TDataRx, TStorageOut, TCompute, N_PRB_PER_THRD_BLK>(
            nMaxPrb,
            nRxAnt,
            nUeGrps,
            enableDftSOfdm,
            dmrsSymbolIdx,
            launchCfg,
            allAntennaCountsMatch);
    } else if (num_prbs_per_cta == 4) {
        constexpr uint32_t N_PRB_PER_THRD_BLK = 4;
        noiseIntfEst<TStorageIn, TDataRx, TStorageOut, TCompute, N_PRB_PER_THRD_BLK>(
            nMaxPrb,
            nRxAnt,
            nUeGrps,
            enableDftSOfdm,
            dmrsSymbolIdx,
            launchCfg,
            allAntennaCountsMatch);
    } else if (num_prbs_per_cta == 2) {
        constexpr uint32_t N_PRB_PER_THRD_BLK = 2;
        noiseIntfEst<TStorageIn, TDataRx, TStorageOut, TCompute, N_PRB_PER_THRD_BLK>(
            nMaxPrb,
            nRxAnt,
            nUeGrps,
            enableDftSOfdm,
            dmrsSymbolIdx,
            launchCfg,
            allAntennaCountsMatch);
    } else if (num_prbs_per_cta == 1) {
        constexpr uint32_t N_PRB_PER_THRD_BLK = 1;
        noiseIntfEst<TStorageIn, TDataRx, TStorageOut, TCompute, N_PRB_PER_THRD_BLK>(
            nMaxPrb,
            nRxAnt,
            nUeGrps,
            enableDftSOfdm,
            dmrsSymbolIdx,
            launchCfg,
            allAntennaCountsMatch);
    } else {
        // We can add support for 3, etc., but we have not observed cases for which there
        // is a performance benefit to do so.
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested num_prbs_per_cta {}", __FUNCTION__, num_prbs_per_cta);
    }
 }

 void puschRxNoiseIntfEst::kernelSelectL1(uint16_t                     nMaxPrb,
                                          uint16_t                     nRxAnt,
                                          uint16_t                     nUeGrps,
                                          uint8_t                      enableDftSOfdm,
                                          uint8_t                      dmrsSymbolIdx,
                                          cuphyDataType_t              chEstType,
                                          cuphyDataType_t              dataRxType,
                                          cuphyDataType_t              noiseIntfVarType,
                                          cuphyDataType_t              lwInvType,
                                          cuphyPuschRxNoiseIntfEstLaunchCfg_t& launchCfg,
                                          bool                         allAntennaCountsMatch)
 {
     // Note: Output tensor tNoiseIntfVar used in global memory accumulation. Hence using single precision
     using TCompute = float;

     if((CUPHY_C_16F == dataRxType) && (CUPHY_C_32F == chEstType) && (CUPHY_R_32F == noiseIntfVarType) && (CUPHY_C_32F == lwInvType))
     {
         using TDataRx = scalar_from_complex<data_type_traits<CUPHY_C_16F>::type>::type;
         using TStorageIn  = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
         using TStorageOut = data_type_traits<CUPHY_R_32F>::type; 
         kernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nMaxPrb,
                                                                  nRxAnt,
                                                                  nUeGrps,
                                                                  enableDftSOfdm,
                                                                  dmrsSymbolIdx,
                                                                  launchCfg,
                                                                  allAntennaCountsMatch);
     }     
#ifdef ASIM_CUPHY_FP32
     else if(CUPHY_C_32F == dataRxType)
     {
         using TDataRx = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;
         if((CUPHY_C_32F == chEstType) && (CUPHY_R_32F == noiseIntfVarType) && (CUPHY_C_32F == lwInvType))
         {
             using TStorageIn = scalar_from_complex<data_type_traits<CUPHY_C_32F>::type>::type;        
             using TStorageOut = data_type_traits<CUPHY_R_32F>::type;
             kernelSelectL0<TStorageIn, TDataRx, TStorageOut, TCompute>(nMaxPrb,
                                                                      nRxAnt,
                                                                      nUeGrps,
                                                                      enableDftSOfdm,
                                                                      dmrsSymbolIdx,
                                                                      launchCfg,
                                                                      allAntennaCountsMatch);
         }
         else
         {
             NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type - DataRx {} ChEst {} NoiseIntfVar {} LwInv {}", __FUNCTION__, cuphyGetDataTypeString(dataRxType), cuphyGetDataTypeString(chEstType), cuphyGetDataTypeString(noiseIntfVarType), cuphyGetDataTypeString(lwInvType));
         }
     }
#endif     
     else
     {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: No kernel available to launch with requested data type - DataRx {} ChEst {} NoiseIntfVar {} LwInv {}", __FUNCTION__, cuphyGetDataTypeString(dataRxType), cuphyGetDataTypeString(chEstType), cuphyGetDataTypeString(noiseIntfVarType), cuphyGetDataTypeString(lwInvType));
     }
 }
 
 void puschRxNoiseIntfEst::getDescrInfo(size_t& dynDescrSizeBytes, size_t& dynDescrAlignBytes)
 {
    dynDescrSizeBytes  = sizeof(puschRxNoiseIntfEstDynDescrVec_t);
    dynDescrAlignBytes = alignof(puschRxNoiseIntfEstDynDescrVec_t);
 }

 cuphyStatus_t puschRxNoiseIntfEst::setup(cuphyPuschRxUeGrpPrms_t*              pDrvdUeGrpPrmsCpu,
                                          cuphyPuschRxUeGrpPrms_t*              pDrvdUeGrpPrmsGpu,
                                          uint16_t                              nUeGrps,
                                          uint32_t		                          nMaxPrb,
                                          uint8_t                               enableDftSOfdm,
                                          uint8_t                               dmrsSymbolIdx,
                                          uint8_t                               enableCpuToGpuDescrAsyncCpy,
                                          void*                                 pDynDescrsCpu,
                                          void*                                 pDynDescrsGpu,
                                          cuphyPuschRxNoiseIntfEstLaunchCfgs_t* pLaunchCfgs,
                                          cudaStream_t                          strm,
                                          uint8_t                               subSlotStageIdx)
 {
     if(enableDftSOfdm > 1)
     {
         NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Invalid enableDftSOfdm {}", __FUNCTION__, enableDftSOfdm);
         return CUPHY_STATUS_INVALID_ARGUMENT;
     }
     // only support dmrsSymbolIdx = CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0 or dmrsSymbolIdx = CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT
     if((dmrsSymbolIdx!=CUPHY_PUSCH_NOISE_EST_DMRS_ADDITIONAL_POS_0)&&(dmrsSymbolIdx!=CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT))
     {
         NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: Invalid dmrsSymbolIdx {}", __FUNCTION__, dmrsSymbolIdx);
         return CUPHY_STATUS_INVALID_ARGUMENT;
     }

     puschRxNoiseIntfEstDynDescr_t* pDynDescrVecGpu = static_cast<puschRxNoiseIntfEstDynDescr_t*>(pDynDescrsGpu);
     puschRxNoiseIntfEstDynDescr_t* pDynDescrVecCpu = static_cast<puschRxNoiseIntfEstDynDescr_t*>(pDynDescrsCpu);
     // index offset for sub-slot processing (this offset is 0 for full-slot processing mode)
     int sspOffset = subSlotStageIdx * CUPHY_PUSCH_RX_NOISE_INTF_EST_N_MAX_HET_CFGS;

     if(!pDrvdUeGrpPrmsCpu || !pDrvdUeGrpPrmsGpu || !pDynDescrVecGpu || !pLaunchCfgs) return CUPHY_STATUS_INVALID_ARGUMENT;
     
     uint32_t nMaxRxAnt = (nUeGrps > 0) ? pDrvdUeGrpPrmsCpu[0].nRxAnt : 1;
     bool allAntennaCountsMatch = true;
     for(uint32_t idxUeGrps = 1; idxUeGrps < nUeGrps; idxUeGrps++)
     {
         if (nMaxRxAnt != pDrvdUeGrpPrmsCpu[idxUeGrps].nRxAnt)
         {
            allAntennaCountsMatch = false;
         }
         if(nMaxRxAnt < pDrvdUeGrpPrmsCpu[idxUeGrps].nRxAnt)
         {
             nMaxRxAnt = pDrvdUeGrpPrmsCpu[idxUeGrps].nRxAnt;
         }
     }

     // We should never have more layers than antennas. The kernel indexes its per-PRB DMRS
     // buffers by layer and nLayers > nRxAnt would be out-of-bounds. Enforce the condition here,
     // even though this check should never trip.
     for(uint32_t idxUeGrps = 0; idxUeGrps < nUeGrps; idxUeGrps++)
     {
         if(pDrvdUeGrpPrmsCpu[idxUeGrps].nLayers > pDrvdUeGrpPrmsCpu[idxUeGrps].nRxAnt)
         {
             NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "{}: UE group {} has nLayers {} > nRxAnt {}; the per-PRB DMRS buffer is sized by nRxAnt", __FUNCTION__, idxUeGrps, pDrvdUeGrpPrmsCpu[idxUeGrps].nLayers, pDrvdUeGrpPrmsCpu[idxUeGrps].nRxAnt);
             return CUPHY_STATUS_INVALID_ARGUMENT;
         }
     }

     for(uint32_t hetCfgIdx = 0; hetCfgIdx < pLaunchCfgs->nCfgs; ++hetCfgIdx)
     {
         // Setup descriptor in CPU memory
         puschRxNoiseIntfEstDynDescr_t& dynDescr = pDynDescrVecCpu[hetCfgIdx + sspOffset];
         dynDescr.pDrvdUeGrpPrms = pDrvdUeGrpPrmsGpu;
         dynDescr.subSlotStageIndex = subSlotStageIdx;
 
         puschRxNoiseIntfEstKernelArgs_t& kernelArgs = (dmrsSymbolIdx==CUPHY_PUSCH_NOISE_EST_DMRS_FULL_SLOT) ? m_noiseIntfKernelArgsArr[0][hetCfgIdx + sspOffset] : m_noiseIntfKernelArgsArr[1][hetCfgIdx + sspOffset];
         kernelArgs.pDynDescr = &pDynDescrVecGpu[hetCfgIdx + sspOffset];
 
         // Because the kernel is now grid constant, we do not need to copy the descriptor to GPU memory
 
         // Select kernel
         //TODO: supporting variable antenna counts
         cuphyPuschRxNoiseIntfEstLaunchCfg_t& launchCfg = pLaunchCfgs->cfgs[hetCfgIdx + sspOffset];
         kernelSelectL1(nMaxPrb,
                      nMaxRxAnt, //pDrvdUeGrpPrmsCpu[0].nRxAnt,
                      nUeGrps,
                      enableDftSOfdm,
                      dmrsSymbolIdx,
                      pDrvdUeGrpPrmsCpu[0].tInfoHEst.elemType,
                      pDrvdUeGrpPrmsCpu[0].tInfoDataRx.elemType,
                      pDrvdUeGrpPrmsCpu[0].tInfoNoiseVarPreEq.elemType,
                      pDrvdUeGrpPrmsCpu[0].tInfoLwInv.elemType,
                      launchCfg,
                      allAntennaCountsMatch);
         
         launchCfg.kernelArgs[0] = &dynDescr;
         launchCfg.kernelNodeParamsDriver.kernelParams = &(launchCfg.kernelArgs[0]);

         // printf("cuPHY::puschRxNoiseIntfEst::setup - kernelAddr %p grid(x y z) %d %d %d block(x y z) %d %d %d sharedMemBytes %d kernelParams %p kernelArgs[0] %p gpuDescAddr %p hetCfgIdx %d\n", launchCfg.kernelNodeParamsDriver.func, launchCfg.kernelNodeParamsDriver.gridDimX, launchCfg.kernelNodeParamsDriver.gridDimY,  launchCfg.kernelNodeParamsDriver.gridDimZ,  launchCfg.kernelNodeParamsDriver.blockDimX,  launchCfg.kernelNodeParamsDriver.blockDimY,  launchCfg.kernelNodeParamsDriver.blockDimZ, launchCfg.kernelNodeParamsDriver.sharedMemBytes, &(launchCfg.kernelArgs[0]), &(kernelArgs.pDynDescr), &pDynDescrVecGpu[hetCfgIdx], hetCfgIdx);
     }
     if(enableDftSOfdm==1)
     {
         for(uint32_t idx = 0; idx < nUeGrps; idx++)
         {
             if(pDrvdUeGrpPrmsCpu[idx].enableTfPrcd==1)
             {
                 CUDA_CHECK(cudaMemcpyToSymbolAsync(d_phi_6, nr_constants::phi_6, sizeof(d_phi_6), 0, cudaMemcpyHostToDevice, strm));
                 CUDA_CHECK(cudaMemcpyToSymbolAsync(d_phi_12, nr_constants::phi_12, sizeof(d_phi_12), 0, cudaMemcpyHostToDevice, strm));
                 CUDA_CHECK(cudaMemcpyToSymbolAsync(d_phi_18, nr_constants::phi_18, sizeof(d_phi_18), 0, cudaMemcpyHostToDevice, strm));
                 CUDA_CHECK(cudaMemcpyToSymbolAsync(d_phi_24, nr_constants::phi_24, sizeof(d_phi_24), 0, cudaMemcpyHostToDevice, strm));
                 CUDA_CHECK(cudaMemcpyToSymbolAsync(d_primeNums, primeNums, sizeof(primeNums), 0, cudaMemcpyHostToDevice, strm));
                 
                 break;
             }
        }
     }
     return CUPHY_STATUS_SUCCESS;
 }

 } // namespace pusch_noise_intf_est
 