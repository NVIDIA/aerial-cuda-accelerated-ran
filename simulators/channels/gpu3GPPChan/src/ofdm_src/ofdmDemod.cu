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

#include "ofdmDemod.cuh"

#include <cstdint>
#include <cufftdx.hpp>

using namespace ofdm_demodulate;

/**
 * @brief main kernel for ofdm demodulation
 * 
 * @tparam FFT FFT configurations, see cuFFTdx documents for detals
 * @tparam Tscalar scalar template, must match with Tcomplex
 * @tparam Tcomplex comlex template, must match with Tscalar
 * @param ofdmDeModdynDescpr ofdm demodulation dynamic descriptor
 * 
 * @param GridDim m_ofdmDeModdynDescprCpu -> N_ueLayer or N_bsLayer, cuphyCarrierPrms -> N_symbol_slot / OFDM_FFTs_PER_BLOCK_CONST_, 1
 * @param BlockDim defuallt set by cuFFTdx
 */
template<typename FFT, typename Tscalar, typename Tcomplex>
__launch_bounds__(FFT::max_threads_per_block)
static __global__ void ofdmDeMod_fft_kernel(ofdmDeModDynDescr_t<Tscalar, Tcomplex> * ofdmDeModdynDescpr)
{
    using namespace cufftdx;
    
    // Registers
    cuComplex thread_data[FFT::storage_size];
    Tcomplex * timeDataIn = ofdmDeModdynDescpr -> timeDataIn;
    Tcomplex * freqDataOut = ofdmDeModdynDescpr -> freqDataOut;
    uint32_t N_sc_over_2 = ofdmDeModdynDescpr -> N_sc >> 1; // divide by 2
    uint32_t N_FFT = ofdmDeModdynDescpr -> N_FFT;
    // Local batch id of this FFT in CUDA block, in range [0; FFT::ffts_per_block)
    const uint32_t local_fft_id = threadIdx.y;
    // Global batch id of this FFT in CUDA grid is equal to number of batches per CUDA block (ffts_per_block)
    // times CUDA block id, plus local batch id.
    // const uint32_t global_fft_id = (blockIdx.x * FFT::ffts_per_block) + local_fft_id;
    const uint32_t global_fft_id = (blockIdx.x * gridDim.y + blockIdx.y) * FFT::ffts_per_block + local_fft_id;

    /*-------------------   remove CPs from tx dand load data into shared memoery for FFT-------------------*/
    // Load freq data from global memory to registers
    
    // calculate read data positions
    const uint32_t freq_offset = ofdmDeModdynDescpr -> N_sc * global_fft_id;
    const uint32_t CP_current = ofdmDeModdynDescpr -> cpInfo[blockIdx.y * FFT::ffts_per_block + threadIdx.y]; // CP length for current OFDM symbol
    const uint32_t CP_offset  = ofdmDeModdynDescpr -> cpInfo[blockIdx.y * FFT::ffts_per_block + threadIdx.y + (ofdmDeModdynDescpr -> N_symbol_slot)]; // CP_offset in this layer
    const uint32_t time_offset = cufftdx::size_of<FFT>::value * global_fft_id + CP_offset + (ofdmDeModdynDescpr -> cpInfo[(ofdmDeModdynDescpr -> N_symbol_slot) * 2 - 1]) * blockIdx.x; // FFT size + CP offset in this layer + CP offset in previous layers
    const uint32_t stride = FFT::stride;
    uint32_t       index  = threadIdx.x + time_offset;

#pragma unroll
    for (uint32_t i = 0; i < FFT::elements_per_thread; i++)
    {
        // Make sure not to go out-of-bounds
        if ((i * stride + threadIdx.x) < cufftdx::size_of<FFT>::value) 
        {
            #ifdef USE_MEMOERY_FFT_SHIFT_  // use fftshift later
            thread_data[i].x = timeDataIn[index].x;
            thread_data[i].y = timeDataIn[index].y;
            #else // times 1 or -1 to real part if no fftshift
            if(index & 1) // last bit is 1
            {
                thread_data[i].x =  - timeDataIn[index].x;
                thread_data[i].y =  - timeDataIn[index].y;
            }
            else
            {
                thread_data[i].x = timeDataIn[index].x;
                thread_data[i].y = timeDataIn[index].y;
            }
            #endif
            index += stride;
        }
    }

    // FFT::shared_memory_size bytes of shared memory
    using complex_type = typename FFT::value_type;
    extern __shared__ complex_type shared_mem[];

    // Execute FFT
    FFT().execute(thread_data, shared_mem);

    /*-------------------   Extract freq signals and save to global memory  -------------------*/
    index = threadIdx.x;
#pragma unroll
    for (uint32_t i = 0; i < FFT::elements_per_thread; i++)
    {
        if ((i * stride + threadIdx.x) < cufftdx::size_of<FFT>::value) 
        {
            thread_data[i].x = thread_data[i].x * (ofdmDeModdynDescpr -> sqrt_N_FFT_inverse);  // normalize by sqrt(N_FFT)
            thread_data[i].y = thread_data[i].y * (ofdmDeModdynDescpr -> sqrt_N_FFT_inverse);  // normalize by sqrt(N_FFT)
            #ifdef USE_MEMOERY_FFT_SHIFT_ 
            if(index < N_sc_over_2)
            {
                freqDataOut[index + freq_offset + N_sc_over_2].x = thread_data[i].x;;
                freqDataOut[index + freq_offset + N_sc_over_2].y = thread_data[i].y;;
            }
            else if(index >= (N_FFT - N_sc_over_2))
            {
                freqDataOut[index + freq_offset - N_FFT + N_sc_over_2].x = thread_data[i].x;
                freqDataOut[index + freq_offset - N_FFT + N_sc_over_2].y = thread_data[i].y;
            }
            #else
            if(index >= ((N_FFT >> 1) - N_sc_over_2) && index < ((N_FFT >> 1) + N_sc_over_2) )  // Middle part
            {
                freqDataOut[index + freq_offset - (N_FFT >> 1) + N_sc_over_2].x = thread_data[i].x;
                freqDataOut[index + freq_offset - (N_FFT >> 1) + N_sc_over_2].y = thread_data[i].y;
            }
            #endif
            index += stride;
        }
        // printf("FFT out: threadIdx.x=%d, i=%d, (i * stride + threadIdx.x) = %d: thread_data[i].x = %f, thread_data[i].y = %f \n", threadIdx.x, i, (i * stride + threadIdx.x), thread_data[i].x, thread_data[i].y);
    }
}

/**
 * @brief  kernel for ofdm demodulation for PRACH
 * 
 * @tparam FFT FFT configurations, see cuFFTdx documents for detals
 * @tparam Tscalar scalar template, must match with Tcomplex
 * @tparam Tcomplex comlex template, must match with Tscalar
 * @param ofdmDeModdynDescpr ofdm demodulation dynamic descriptor
 * 
 * @param GridDim m_ofdmDeModdynDescprCpu -> N_ueLayer or N_bsLayer, cuphyCarrierPrms -> N_rep / OFDM_FFTs_PER_BLOCK_CONST_, 1
 * @param BlockDim defuallt set by cuFFTdx
 */
template<typename FFT, typename Tscalar, typename Tcomplex>
__launch_bounds__(FFT::max_threads_per_block)
static __global__ void ofdmDeMod_fft_prach_kernel(ofdmDeModDynDescr_t<Tscalar, Tcomplex> * ofdmDeModdynDescpr)
{
    using namespace cufftdx;
    
    // Registers
    cuComplex thread_data[FFT::storage_size];
    Tcomplex * timeDataIn               = ofdmDeModdynDescpr->timeDataIn;
    Tcomplex * freqDataOut              = ofdmDeModdynDescpr->freqDataOut;

    uint32_t N_FFT                      = ofdmDeModdynDescpr->Nfft_RA;
    uint32_t L_RA                       = ofdmDeModdynDescpr->L_RA;
    uint32_t startSC                    = ofdmDeModdynDescpr->startSC;
    uint32_t cpLenPrach                 = ofdmDeModdynDescpr->cpLenPrach;
    uint32_t preambleSampStart          = ofdmDeModdynDescpr->preambleSampStart;
    uint32_t N_samp_slot                = ofdmDeModdynDescpr->N_samp_slot;
    uint32_t Nrep                       = ofdmDeModdynDescpr->Nrep;
    uint32_t Nsamp_oran                 = ofdmDeModdynDescpr->Nsamp_oran;
    float    sqrt_N_FFT_inverse         = ofdmDeModdynDescpr->sqrt_N_FFT_inverse;
    uint32_t kBar                       = ofdmDeModdynDescpr->kBar;
    const uint32_t stride               = FFT::stride;

    // Local batch id of this FFT in CUDA block, in range [0; FFT::ffts_per_block)
    const uint32_t local_fft_id         = threadIdx.y;
    /*-------------------   remove CP from tx dand load data into shared memoery for FFT-------------------*/
    // Load freq data from global memory to registers
    
    // calculate read data positions
    const uint32_t CP_offset            = cpLenPrach;

    // repitition index in this layer
    const uint32_t repIdxThisLayer      = blockIdx.y * FFT::ffts_per_block + local_fft_id;

    // Rx antenna index
    const uint32_t rxAntIdx             = blockIdx.x;

    // The final block can contain a padded FFT when Nrep is not divisible by
    // FFT::ffts_per_block. Its lanes must still participate in the batched FFT,
    // but must not read or write signal buffers. Use the unpadded repetition
    // count for the output stride between RX antennas.
    const bool activeRepetition         = repIdxThisLayer < Nrep;
    const uint32_t global_fft_id        = rxAntIdx * Nrep + repIdxThisLayer;
    
    // time offset: starting sample index for this rx antenna + starting sample index for preamble + CP offset in this layer + FFT size*repitition index
    const uint32_t time_offset          = N_samp_slot * rxAntIdx + preambleSampStart + CP_offset + repIdxThisLayer * cufftdx::size_of<FFT>::value;

    uint32_t           index            = threadIdx.x + time_offset;

#pragma unroll
    for (uint32_t i = 0; i < FFT::elements_per_thread; i++)
    {
        // Make sure not to go out-of-bounds
        if ((i * stride + threadIdx.x) < cufftdx::size_of<FFT>::value) 
        {
            if (activeRepetition) {
                thread_data[i].x = timeDataIn[index].x;
                thread_data[i].y = timeDataIn[index].y;
            } else {
                thread_data[i].x = 0.0f;
                thread_data[i].y = 0.0f;
            }

            index += stride;
        }
    }

    // FFT::shared_memory_size bytes of shared memory
    using complex_type = typename FFT::value_type;
    extern __shared__ complex_type shared_mem[];

    // Execute FFT
    FFT().execute(thread_data, shared_mem);

    /*-------------------   Extract freq signals and save to global memory  -------------------*/
    index = threadIdx.x;
    
    const uint32_t freq_offset          = Nsamp_oran * global_fft_id;

    const uint32_t loadFftOutStart      = startSC % N_FFT;
    const uint32_t loadFftOutend        = (startSC+L_RA-1) % N_FFT;
    const uint32_t Nsamp_right          = Nsamp_oran - L_RA - kBar;

    if (activeRepetition && index == 0) {
        for (int outIdx = 0; outIdx < kBar; outIdx++) {
            freqDataOut[freq_offset + outIdx].x = 0;
            freqDataOut[freq_offset + outIdx].y = 0;
        }

        for (int outIdx = 0; outIdx< Nsamp_right; outIdx++) {
            freqDataOut[freq_offset + kBar + L_RA + outIdx].x = 0;
            freqDataOut[freq_offset + kBar + L_RA + outIdx].y = 0;
        }
    }

#pragma unroll
    for (uint32_t i = 0; i < FFT::elements_per_thread; i++)
    {
        if (activeRepetition &&
            (i * stride + threadIdx.x) < cufftdx::size_of<FFT>::value)
        {
            thread_data[i].x = thread_data[i].x * sqrt_N_FFT_inverse;  // normalize by sqrt(N_FFT)
            thread_data[i].y = thread_data[i].y * sqrt_N_FFT_inverse;  // normalize by sqrt(N_FFT)

            if (loadFftOutStart < loadFftOutend) {
                if (index >= loadFftOutStart && index <= loadFftOutend) {
                    freqDataOut[freq_offset + index - loadFftOutStart + kBar].x = thread_data[i].x;
                    freqDataOut[freq_offset + index - loadFftOutStart + kBar].y = thread_data[i].y;
                }
            } else { // loadFftOutend < loadFftOutStart
                if (index >= loadFftOutStart) {
                    freqDataOut[freq_offset + index - loadFftOutStart + kBar].x = thread_data[i].x;
                    freqDataOut[freq_offset + index - loadFftOutStart + kBar].y = thread_data[i].y;
                } else if (index <= loadFftOutend) {
                    freqDataOut[freq_offset + index + N_FFT - loadFftOutStart + kBar].x = thread_data[i].x;
                    freqDataOut[freq_offset + index + N_FFT - loadFftOutStart + kBar].y = thread_data[i].y;
                }
            }

            index += stride;
        }
    }
}

/**
 * @brief config FFT class for later get fft kernel handle
 */
template<typename Tscalar, typename Tcomplex>
using fftKernelHandle = void (*)(ofdmDeModDynDescr_t<Tscalar, Tcomplex> * ofdmDeModdynDescpr);
// Choose FFT kernel
template<typename Tscalar, typename Tcomplex, uint32_t FftSize, uint32_t Arch>
fftKernelHandle<Tscalar, Tcomplex> ofdmDeMod_get_fft_param(dim3& block_dim, uint32_t& shared_memory_size, const bool prach)
{ 
    using namespace cufftdx;

    // use predefined numbers
    using FFT = decltype(Size<FftSize>() + Precision<float>() + Type<fft_type::c2c>()
                                + Direction<fft_direction::forward>()
                                + FFTsPerBlock<OFDM_FFTs_PER_BLOCK_CONST_>()// + ElementsPerThread<8>()
                                + SM<Arch>() + Block());

    block_dim = FFT::block_dim;
    shared_memory_size = FFT::shared_memory_size;

    if (prach) { // for PRACH
        return ofdmDeMod_fft_prach_kernel<FFT, Tscalar, Tcomplex>;
    } else { // for non-PRACH
        return ofdmDeMod_fft_kernel<FFT, Tscalar, Tcomplex>;
    }
 }

 /**
  * @brief get fft kernel handles
  * 
  * @param Nfft FFT size
  * @param cudaDeviceArch GPU device arch
  * @param block_dim auto config by cuFFTdx
  * @param shared_memory_size auto config by cuFFTdx
  * @param prach indicator for PRACH
  * @return fftKernelHandle<Tscalar, Tcomplex> 
  *
  * @note To conserve memeory, only selected FFT size and cudaDeviceArch are added. If your Nfft and cudaDeviceArch are not in the below list, please add them and retry the build
  */
template<typename Tscalar, typename Tcomplex>
fftKernelHandle<Tscalar, Tcomplex> ofdmDeMod_get_fft_param(const int Nfft, uint32_t cudaDeviceArch, dim3& block_dim, uint32_t& shared_memory_size, const bool prach)
{ 
    // Match the default wheel architectures: SM80, SM86, SM89, SM90, SM100, SM120, SM121.
    if(cudaDeviceArch == 800)
    {
        switch(Nfft) 
        {
            case 256:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 256, 800>(block_dim, shared_memory_size, prach);
                break;
            case 512:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 512, 800>(block_dim, shared_memory_size, prach);
                break;
            case 1024:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 1024, 800>(block_dim, shared_memory_size, prach);
                break;
            case 2048:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 2048, 800>(block_dim, shared_memory_size, prach);
                break;
            case 4096:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 4096, 800>(block_dim, shared_memory_size, prach);
                break;
            default:
                throw std::invalid_argument("Unsupported FFT length " + std::to_string(Nfft) +
                    " or CUDA device architecture " + std::to_string(cudaDeviceArch));
        }
    }
    else if(cudaDeviceArch == 860)
    {
        switch(Nfft)
        {
            case 256:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 256, 860>(block_dim, shared_memory_size, prach);
                break;
            case 512:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 512, 860>(block_dim, shared_memory_size, prach);
                break;
            case 1024:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 1024, 860>(block_dim, shared_memory_size, prach);
                break;
            case 2048:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 2048, 860>(block_dim, shared_memory_size, prach);
                break;
            case 4096:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 4096, 860>(block_dim, shared_memory_size, prach);
                break;
            default:
                throw std::invalid_argument("Unsupported FFT length " + std::to_string(Nfft) +
                    " or CUDA device architecture " + std::to_string(cudaDeviceArch));
        }
    }
    else if(cudaDeviceArch == 890)
    {
        switch(Nfft) 
        {
            case 256:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 256, 890>(block_dim, shared_memory_size, prach);
                break;
            case 512:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 512, 890>(block_dim, shared_memory_size, prach);
                break;
            case 1024:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 1024, 890>(block_dim, shared_memory_size, prach);
                break;
            case 2048:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 2048, 890>(block_dim, shared_memory_size, prach);
                break;
            case 4096:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 4096, 890>(block_dim, shared_memory_size, prach);
                break;
            default:
                throw std::invalid_argument("Unsupported FFT length " + std::to_string(Nfft) +
                    " or CUDA device architecture " + std::to_string(cudaDeviceArch));
        }
    }
    else if(cudaDeviceArch == 900)
    {
        switch(Nfft) 
        {
            case 256:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 256, 900>(block_dim, shared_memory_size, prach);
                break;
            case 512:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 512, 900>(block_dim, shared_memory_size, prach);
                break;
            case 1024:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 1024, 900>(block_dim, shared_memory_size, prach);
                break;
            case 2048:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 2048, 900>(block_dim, shared_memory_size, prach);
                break;
            case 4096:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 4096, 900>(block_dim, shared_memory_size, prach);
                break;
            default:
                throw std::invalid_argument("Unsupported FFT length " + std::to_string(Nfft) +
                    " or CUDA device architecture " + std::to_string(cudaDeviceArch));
        }
    }
    else if(cudaDeviceArch == 1000)
    {
        switch(Nfft)
        {
            case 256:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 256, 1000>(block_dim, shared_memory_size, prach);
                break;
            case 512:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 512, 1000>(block_dim, shared_memory_size, prach);
                break;
            case 1024:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 1024, 1000>(block_dim, shared_memory_size, prach);
                break;
            case 2048:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 2048, 1000>(block_dim, shared_memory_size, prach);
                break;
            case 4096:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 4096, 1000>(block_dim, shared_memory_size, prach);
                break;
            default:
                throw std::invalid_argument("Unsupported FFT length " + std::to_string(Nfft) +
                    " or CUDA device architecture " + std::to_string(cudaDeviceArch));
        }
    }
    else if(cudaDeviceArch == 1200)
    {
        switch(Nfft)
        {
            case 256:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 256, 1200>(block_dim, shared_memory_size, prach);
                break;
            case 512:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 512, 1200>(block_dim, shared_memory_size, prach);
                break;
            case 1024:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 1024, 1200>(block_dim, shared_memory_size, prach);
                break;
            case 2048:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 2048, 1200>(block_dim, shared_memory_size, prach);
                break;
            case 4096:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 4096, 1200>(block_dim, shared_memory_size, prach);
                break;
            default:
                throw std::invalid_argument("Unsupported FFT length " + std::to_string(Nfft) +
                    " or CUDA device architecture " + std::to_string(cudaDeviceArch));
        }
    }
    else if(cudaDeviceArch == 1210)
    {
        switch(Nfft)
        {
            case 256:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 256, 1210>(block_dim, shared_memory_size, prach);
                break;
            case 512:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 512, 1210>(block_dim, shared_memory_size, prach);
                break;
            case 1024:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 1024, 1210>(block_dim, shared_memory_size, prach);
                break;
            case 2048:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 2048, 1210>(block_dim, shared_memory_size, prach);
                break;
            case 4096:
                return ofdmDeMod_get_fft_param<Tscalar, Tcomplex, 4096, 1210>(block_dim, shared_memory_size, prach);
                break;
            default:
                throw std::invalid_argument("Unsupported FFT length " + std::to_string(Nfft) +
                    " or CUDA device architecture " + std::to_string(cudaDeviceArch));
        }
    }
    else
    {
        throw std::invalid_argument("Unsupported FFT length " + std::to_string(Nfft) +
            " or CUDA device architecture " + std::to_string(cudaDeviceArch));
    }
}

template <typename Tscalar, typename Tcomplex> 
ofdmDeModulate<Tscalar, Tcomplex>::ofdmDeModulate(cuphyCarrierPrms_t * cuphyCarrierPrms, Tcomplex * timeDataIn, Tcomplex * freqDataOut, bool prach, bool perAntSamp, cudaStream_t strm) :
    m_cuphyCarrierPrms(cuphyCarrierPrms),
    m_enableSwapTxRx(0),
    m_prach(prach)
{
    try
    {
        initialize(timeDataIn, freqDataOut, perAntSamp, strm);
    }
    catch (...)
    {
        releaseOwnedResources();
        throw;
    }
}

template <typename Tscalar, typename Tcomplex>
void ofdmDeModulate<Tscalar, Tcomplex>::initialize(Tcomplex * timeDataIn, Tcomplex * freqDataOut, bool perAntSamp, cudaStream_t strm)
{
    cuphyCarrierPrms_t * cuphyCarrierPrms = m_cuphyCarrierPrms;
    const bool prach = m_prach;
    if (cuphyCarrierPrms == nullptr || cuphyCarrierPrms->mu > 6)
    {
        throw std::invalid_argument("OFDM carrier parameters must be valid and numerology must be 0..6");
    }
    const auto cpInfo = prach ? std::vector<uint16_t>{} : makeOfdmCpInfo(cuphyCarrierPrms);
    uint32_t shared_memory_size = 0;
    dim3 block_dim;
    const uint32_t cudaDeviceArch = getCudaDeviceArch();
    auto kernelPtr = ofdmDeMod_get_fft_param<Tscalar, Tcomplex>(cuphyCarrierPrms->N_FFT, cudaDeviceArch, block_dim, shared_memory_size, prach);

    uint32_t mu = cuphyCarrierPrms -> mu;
    uint32_t N_symbol_slot = cuphyCarrierPrms -> N_symbol_slot;
    //m_N_FFT = cuphyCarrierPrms -> N_FFT;
    m_ofdmDeModdynDescprCpu = new ofdmDeModDynDescr_t<Tscalar, Tcomplex>();
    m_ofdmDeModdynDescprCpu -> N_FFT = cuphyCarrierPrms -> N_FFT;
    m_ofdmDeModdynDescprCpu -> sqrt_N_FFT_inverse = 1.0f/sqrt(cuphyCarrierPrms -> N_FFT);
    m_ofdmDeModdynDescprCpu -> N_sc = cuphyCarrierPrms -> N_sc;
    m_ofdmDeModdynDescprCpu -> N_bsLayer = (perAntSamp ? (cuphyCarrierPrms -> N_ueLayer * cuphyCarrierPrms -> N_bsLayer) : cuphyCarrierPrms -> N_bsLayer);
    m_ofdmDeModdynDescprCpu -> N_ueLayer = (perAntSamp ? (cuphyCarrierPrms -> N_ueLayer * cuphyCarrierPrms -> N_bsLayer) : cuphyCarrierPrms -> N_ueLayer);
    m_ofdmDeModdynDescprCpu -> mu = mu;
    m_ofdmDeModdynDescprCpu -> N_symbol_slot = N_symbol_slot;

    m_cpInfoCpu = nullptr;
    m_cpInfoGpu = nullptr;

    if (m_prach) {// for PRACH
        m_enableSwapTxRx = 1;  // PRACH is always swapping tx and rx
        determinePrachParam(cuphyCarrierPrms);
    } else {// for non-PRACH 
        // calculate CP length
        uint16_t cpInfoLen = (N_symbol_slot << 1);
        m_cpInfoCpu = new uint16_t[cpInfoLen]; // [CP info, accumCP] 

        std::copy(cpInfo.begin(), cpInfo.end(), m_cpInfoCpu);
        // copy CP info
        CUdeviceptr cpInfoGpu{};
        CHECK_CURESULT(cuMemAlloc(&cpInfoGpu, sizeof(uint16_t) * cpInfoLen));
        m_cpInfoGpu = reinterpret_cast<uint16_t*>(cpInfoGpu);
        m_ofdmDeModdynDescprCpu -> cpInfo = m_cpInfoGpu;
        CHECK_CURESULT(cuMemcpyHtoD(
            reinterpret_cast<CUdeviceptr>(m_cpInfoGpu),
            m_cpInfoCpu,
            sizeof(uint16_t) * cpInfoLen));
    
        m_timeDataLenDl = ((m_ofdmDeModdynDescprCpu -> N_FFT) * N_symbol_slot + m_cpInfoCpu[cpInfoLen - 1]) * (m_ofdmDeModdynDescprCpu -> N_ueLayer);
        m_timeDataLenUl = ((m_ofdmDeModdynDescprCpu -> N_FFT) * N_symbol_slot + m_cpInfoCpu[cpInfoLen - 1]) * (m_ofdmDeModdynDescprCpu -> N_bsLayer);
        m_freqDataLenDl = (m_ofdmDeModdynDescprCpu -> N_ueLayer) * N_symbol_slot * (cuphyCarrierPrms -> N_sc); 
        m_freqDataLenUl = (m_ofdmDeModdynDescprCpu -> N_bsLayer) * N_symbol_slot * (cuphyCarrierPrms -> N_sc);      
    }
    m_ofdmDeModdynDescprCpu -> timeDataIn = timeDataIn;
    m_ofdmDeModdynDescprCpu -> freqDataOut = freqDataOut;

    // copy dynamic descriptor to GPU
    CUdeviceptr ofdmDeModdynDescprGpu{};
    CHECK_CURESULT(cuMemAlloc(
        &ofdmDeModdynDescprGpu, sizeof(ofdmDeModDynDescr_t<Tscalar, Tcomplex>)));
    m_ofdmDeModdynDescprGpu =
        reinterpret_cast<ofdmDeModDynDescr_t<Tscalar, Tcomplex>*>(ofdmDeModdynDescprGpu);
    CHECK_CURESULT(cuMemcpyHtoD(
        reinterpret_cast<CUdeviceptr>(m_ofdmDeModdynDescprGpu),
        m_ofdmDeModdynDescprCpu,
        sizeof(ofdmDeModDynDescr_t<Tscalar, Tcomplex>)));

    // Kernel launch config
    m_pLaunchCfg = new ofdmLaunchCfg_t;

    // set up kernel
    using namespace cufftdx;
    dim3 grid_dim;

    if (m_prach) {// for PRACH
        grid_dim = dim3(m_ofdmDeModdynDescprCpu -> N_ueLayer,
                        (cuphyCarrierPrms->N_rep + OFDM_FFTs_PER_BLOCK_CONST_ - 1) /
                            OFDM_FFTs_PER_BLOCK_CONST_,
                        1);
    } else {// for non-PRACH
        grid_dim = dim3(m_ofdmDeModdynDescprCpu -> N_ueLayer, cuphyCarrierPrms -> N_symbol_slot / OFDM_FFTs_PER_BLOCK_CONST_, 1); // OFDM_SYMBOLS_PER_SLOT = 14)
    }
     
    m_pLaunchCfg->kernelArgs[0] = &m_ofdmDeModdynDescprGpu;
    m_pLaunchCfg->kernelArgs[1] = &m_enableSwapTxRx;

    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = m_pLaunchCfg->kernelNodeParamsDriver;
    
    CHECK_CUDAERROR(cudaGetFuncBySymbol(&kernelNodeParamsDriver.func, reinterpret_cast<void*>(kernelPtr)));
    // cuFFTDx can require more than the default dynamic shared-memory limit.
    CHECK_CURESULT(cuFuncSetAttribute(kernelNodeParamsDriver.func,
                                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                    static_cast<int>(shared_memory_size)));
    kernelNodeParamsDriver.blockDimX = block_dim.x;
    kernelNodeParamsDriver.blockDimY = block_dim.y;
    kernelNodeParamsDriver.blockDimZ = block_dim.z;

    kernelNodeParamsDriver.gridDimX = grid_dim.x;
    kernelNodeParamsDriver.gridDimY = grid_dim.y;
    kernelNodeParamsDriver.gridDimZ = grid_dim.z;
    kernelNodeParamsDriver.sharedMemBytes = shared_memory_size;
    kernelNodeParamsDriver.kernelParams = &(m_pLaunchCfg->kernelArgs[0]);
    kernelNodeParamsDriver.extra = nullptr;

    // pre load FFT kernel to avoid first run timing issue
    run(m_enableSwapTxRx, strm);
}

template <typename Tscalar, typename Tcomplex> 
ofdmDeModulate<Tscalar, Tcomplex>::~ofdmDeModulate() noexcept
{
    releaseOwnedResources();
}

template <typename Tscalar, typename Tcomplex>
void ofdmDeModulate<Tscalar, Tcomplex>::releaseOwnedResources() noexcept
{
    using gpu3gppchan::detail::releaseDriverDevice;
    delete[] m_cpInfoCpu;
    m_cpInfoCpu = nullptr;
    releaseDriverDevice(m_cpInfoGpu);
    releaseDriverDevice(m_ofdmDeModdynDescprGpu);
    delete m_ofdmDeModdynDescprCpu;
    m_ofdmDeModdynDescprCpu = nullptr;
    delete m_pLaunchCfg;
    m_pLaunchCfg = nullptr;
}

template <typename Tscalar, typename Tcomplex> 
void ofdmDeModulate<Tscalar, Tcomplex>::determinePrachParam(cuphyCarrierPrms_t* cuphyCarrierPrms)
{
    uint32_t startRaSym     = cuphyCarrierPrms->startRaSym + cuphyCarrierPrms->n_slot_RA_sel*14;
    uint32_t k_const        = cuphyCarrierPrms->k_const;
    uint32_t N_CP_l_mu      = 0;
    double t_start_RA       = 0.0;
    double t_start_l_mu     = 0.0;
    uint32_t mu             = cuphyCarrierPrms->mu;
    uint32_t N_u            = cuphyCarrierPrms->N_u;
    uint32_t N_CP_RA        = cuphyCarrierPrms->N_CP_RA;
    uint32_t temp           = static_cast<uint32_t>(pow(2, mu));
    float T_c               = cuphyCarrierPrms->T_c;
    uint32_t f_samp       = cuphyCarrierPrms->f_samp;
    uint32_t delta_f_RA     = cuphyCarrierPrms->delta_f_RA;

    uint32_t N_CP_l_RA;

    // find starting time for preamble
    for (int ll = 0; ll<=startRaSym; ll++) {
        // find t_start_RA
        if (ll == 0) {
            t_start_l_mu    = 0.0;
            N_CP_l_mu       = 144*k_const*temp + 16*k_const;
        } else {
            if (ll-1 == 0 || ll-1 == 7*temp) {
                // increase CP length for symbol 0 and 7
                N_CP_l_mu   = 144*k_const*temp + 16*k_const;
            } else {
                N_CP_l_mu   = 144*k_const*temp;
            }
            t_start_l_mu   += static_cast<double>(cuphyCarrierPrms->N_u_mu + N_CP_l_mu) * T_c;
        }
    }
    t_start_RA              = t_start_l_mu;

    // find CP length for preamble
    uint32_t n;
    if (delta_f_RA == 1250 || delta_f_RA == 5000) {
        n = 0;
    } else if (delta_f_RA == 15000 || delta_f_RA == 30000 || delta_f_RA == 60000 || delta_f_RA == 120000) {
        n = 0;
        double tempf = t_start_RA + static_cast<double>(N_u + N_CP_RA) * T_c;
        if (t_start_RA <= 0 && tempf > 0) {
            n++;
        }

        if (t_start_RA <= 0.5e-3 && tempf > 0.5e-3) {
            n++;
        }
    }

    //increase cp length based on n
    N_CP_l_RA                                   = N_CP_RA + n*16*k_const;  
    
    uint32_t preambleSampStart                  = static_cast<uint32_t>(llround(t_start_RA * static_cast<double>(f_samp))); // starting point right before CP
    // To fit for per slot process
    preambleSampStart = preambleSampStart % cuphyCarrierPrms->N_samp_slot;
    uint32_t preambleSampEnd                    = floor(preambleSampStart + (N_CP_l_RA + N_u)*T_c*f_samp - 1);
    
    m_ofdmDeModdynDescprCpu->preambleSampStart  = preambleSampStart;
    m_ofdmDeModdynDescprCpu->preambleSampEnd    = preambleSampEnd;

    // currently only support K == 1 so that Nfft_RA = cuphyCarrierPrms->N_FFT
    uint32_t Nfft_RA                            = cuphyCarrierPrms->N_FFT;
    m_ofdmDeModdynDescprCpu->Nfft_RA            = Nfft_RA;

    uint32_t N_samp_RA                          = static_cast<uint32_t>(N_u*T_c*f_samp);
    uint32_t Nrep                               = N_samp_RA/Nfft_RA;
    m_ofdmDeModdynDescprCpu->Nrep               = Nrep;

    uint32_t cpLenPrach                         = N_CP_l_RA*T_c*f_samp;
    m_ofdmDeModdynDescprCpu->cpLenPrach         = cpLenPrach;

    m_ofdmDeModdynDescprCpu->L_RA               = cuphyCarrierPrms->L_RA;

    int startSC                                 = (cuphyCarrierPrms->K * cuphyCarrierPrms->k1 + cuphyCarrierPrms->kBar) % Nfft_RA;
    startSC = startSC >= 0? startSC:(startSC+Nfft_RA);
    startSC++; // skip DC
    m_ofdmDeModdynDescprCpu->startSC            = startSC;

    m_ofdmDeModdynDescprCpu->N_samp_slot        = cuphyCarrierPrms->N_samp_slot;

    m_ofdmDeModdynDescprCpu->Nsamp_oran         = cuphyCarrierPrms->L_RA == 139? 144 : 864;

    m_ofdmDeModdynDescprCpu->kBar               = cuphyCarrierPrms->kBar;
}

template <typename Tscalar, typename Tcomplex> 
void ofdmDeModulate<Tscalar, Tcomplex>::run(uint8_t enableSwapTxRx, cudaStream_t strm)
{
    m_enableSwapTxRx = enableSwapTxRx || m_prach;
    // launch ofdm modulation kernel
    CUDA_KERNEL_NODE_PARAMS& kernelNodeParamsDriver = m_pLaunchCfg->kernelNodeParamsDriver;
    kernelNodeParamsDriver.gridDimX = m_enableSwapTxRx ? m_ofdmDeModdynDescprCpu -> N_bsLayer : m_ofdmDeModdynDescprCpu -> N_ueLayer;
    CUresult runStatus = cuLaunchKernel(kernelNodeParamsDriver.func,
                                        kernelNodeParamsDriver.gridDimX,
                                        kernelNodeParamsDriver.gridDimY, 
                                        kernelNodeParamsDriver.gridDimZ,
                                        kernelNodeParamsDriver.blockDimX, 
                                        kernelNodeParamsDriver.blockDimY, 
                                        kernelNodeParamsDriver.blockDimZ,
                                        kernelNodeParamsDriver.sharedMemBytes,
                                        strm,
                                        kernelNodeParamsDriver.kernelParams,
                                        kernelNodeParamsDriver.extra);
    CHECK_CURESULT(runStatus);
}

template <typename Tscalar, typename Tcomplex> 
void ofdmDeModulate<Tscalar, Tcomplex>::printFreqSample(int printLen)
{
    Tcomplex * temp_CPU_buffer = new Tcomplex[printLen];

    CHECK_CURESULT(cuMemcpyDtoH(
        temp_CPU_buffer,
        reinterpret_cast<CUdeviceptr>(m_ofdmDeModdynDescprCpu -> freqDataOut),
        printLen * sizeof(Tcomplex)));

    for (int index=0; index< printLen; index++)
    {
        printf("index: %d: %1.4e + %1.4e  i\n", index, float(temp_CPU_buffer[index].x), float(temp_CPU_buffer[index].y));
    }
    printf("Done printing output freq domain signal from GPU \n");

    delete[] temp_CPU_buffer;
}

template <typename Tscalar, typename Tcomplex> 
void ofdmDeModulate<Tscalar, Tcomplex>::saveOfdmDemodToH5File(cudaStream_t strm)
{
    if(m_prach)
    {
        throw std::invalid_argument("HDF5 output is not supported for PRACH");
    }
    std::string outFilename = m_enableSwapTxRx ? "ofdm_demod_swap1.h5" : "ofdm_demod_swap0.h5";
    // Initialize HDF5
    hid_t ofdmDemodH5File = H5Fcreate(outFilename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT); // non empty existing file will be overwritten
    if (ofdmDemodH5File < 0)
    {
        throw std::runtime_error("Failed to create HDF5 output file");
    }
    const gpu3gppchan::detail::ScopedHdf5Handle fileGuard{ofdmDemodH5File, H5Fclose};
    
    // Create a compound datatype based on Tcomplex datatype
    hid_t complexDataType = H5Tcreate(H5T_COMPOUND, sizeof(Tcomplex));
    const gpu3gppchan::detail::ScopedHdf5Handle complexDataTypeGuard{complexDataType, H5Tclose};
    hid_t fp16Type        = generate_native_HDF5_fp16_type();
    const gpu3gppchan::detail::ScopedHdf5Handle fp16TypeGuard{fp16Type, H5Tclose};
    if(typeid(Tcomplex) == typeid(__half2))
    {
        CHECK_HDF5(H5Tinsert(complexDataType, "re", HOFFSET(__half2, x), fp16Type));
        CHECK_HDF5(H5Tinsert(complexDataType, "im", HOFFSET(__half2, y), fp16Type));
    }
    else if(typeid(Tcomplex) == typeid(cuComplex))
    {
        CHECK_HDF5(H5Tinsert(complexDataType, "re", HOFFSET(cuComplex, x), H5T_IEEE_F32LE));
        CHECK_HDF5(H5Tinsert(complexDataType, "im", HOFFSET(cuComplex, y), H5T_IEEE_F32LE));
    }
    else
    {
        throw std::invalid_argument("Unsupported channel sample data type");
    }
       
    // Create a dataset in the HDF5 file to store the data. TOOD: currently all 1D array
    uint8_t rank = 1;
    hsize_t dims[1] = {0};

    CHECK_CURESULT(cuStreamSynchronize(strm)); // sync stream to ensure processing done
    
    dims[0] = m_enableSwapTxRx ? m_timeDataLenUl : m_timeDataLenDl;
    writeHdf5DatasetFromGpu<Tcomplex>(ofdmDemodH5File, "timeDataIn", complexDataType, m_ofdmDeModdynDescprCpu -> timeDataIn, dims, rank);

    dims[0] = m_enableSwapTxRx ? m_freqDataLenUl : m_freqDataLenDl;
    writeHdf5DatasetFromGpu<Tcomplex>(ofdmDemodH5File, "freqDataOut", complexDataType, m_ofdmDeModdynDescprCpu -> freqDataOut, dims, rank);

    // Define the compound datatype for the struct
    hid_t compType = H5Tcreate(H5T_COMPOUND, sizeof(cuphyCarrierPrms_t));
    const gpu3gppchan::detail::ScopedHdf5Handle compTypeGuard{compType, H5Tclose};
    CHECK_HDF5(H5Tinsert(compType, "N_sc", HOFFSET(cuphyCarrierPrms, N_sc), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "N_FFT", HOFFSET(cuphyCarrierPrms, N_FFT), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "N_bsLayer", HOFFSET(cuphyCarrierPrms, N_bsLayer), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "N_ueLayer", HOFFSET(cuphyCarrierPrms, N_ueLayer), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "id_slot", HOFFSET(cuphyCarrierPrms, id_slot), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "id_subFrame", HOFFSET(cuphyCarrierPrms, id_subFrame), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "mu", HOFFSET(cuphyCarrierPrms, mu), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "cpType", HOFFSET(cuphyCarrierPrms, cpType), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "f_c", HOFFSET(cuphyCarrierPrms, f_c), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "T_c", HOFFSET(cuphyCarrierPrms, T_c), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "f_samp", HOFFSET(cuphyCarrierPrms, f_samp), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "N_symbol_slot", HOFFSET(cuphyCarrierPrms, N_symbol_slot), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "k_const", HOFFSET(cuphyCarrierPrms, k_const), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "kappa_bits", HOFFSET(cuphyCarrierPrms, kappa_bits), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "ofdmWindowLen", HOFFSET(cuphyCarrierPrms, ofdmWindowLen), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "rolloffFactor", HOFFSET(cuphyCarrierPrms, rolloffFactor), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "N_samp_slot", HOFFSET(cuphyCarrierPrms, N_samp_slot), H5T_STD_U32LE));

    // PRACH parameters
    CHECK_HDF5(H5Tinsert(compType, "N_u_mu", HOFFSET(cuphyCarrierPrms, N_u_mu), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "startRaSym", HOFFSET(cuphyCarrierPrms, startRaSym), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "delta_f_RA", HOFFSET(cuphyCarrierPrms, delta_f_RA), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "N_CP_RA", HOFFSET(cuphyCarrierPrms, N_CP_RA), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "K", HOFFSET(cuphyCarrierPrms, K), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "k1", HOFFSET(cuphyCarrierPrms, k1), H5T_STD_I32LE));
    CHECK_HDF5(H5Tinsert(compType, "kBar", HOFFSET(cuphyCarrierPrms, kBar), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "N_u", HOFFSET(cuphyCarrierPrms, N_u), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "L_RA", HOFFSET(cuphyCarrierPrms, L_RA), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "n_slot_RA_sel", HOFFSET(cuphyCarrierPrms, n_slot_RA_sel), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "N_rep", HOFFSET(cuphyCarrierPrms, N_rep), H5T_STD_U32LE));

    dims[0] = 1;
    gpu3gppchan::detail::writeHdf5DatasetFromHost(
        ofdmDemodH5File, "cuphyCarrierPrms", compType, m_cuphyCarrierPrms, dims, rank);

}
