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

#include "tdl_chan.cuh"
#include "../los_profile.hpp"
#include "tdl_pdp_table.h"
#include <cmath>
#include <limits>
#include <stdexcept>


namespace {
/**
 * Look up the initial LOS phase from TS 38.101-4 V18.13.0 Annex B.1,
 *        referenced by TS 38.141-2 Annex J.2.
 * @pre Antenna counts are 1, 2, 4 or 8, and antenna indices are in range.
 * @param[in] nTx Number of transmit antennas.
 * @param[in] nRx Number of receive antennas.
 * @param[in] tx Zero-based transmit antenna index.
 * @param[in] rx Zero-based receive antenna index.
 * @return Initial LOS phase in turns (one turn is 2*pi radians).
 */
[[nodiscard]] float simplifiedTdlLosPhase(uint16_t nTx, uint16_t nRx, uint16_t tx, uint16_t rx)
{
    if (nTx == 1 || (nRx == 1 && nTx == 2)) {
        return 0.0f;
    }
    if (nTx == 2) {
        return tx == 0 ? (rx >= 4 ? 0.5f : 0.0f) : (rx % 2 == 0 ? 0.25f : 0.75f);
    }
    if (nTx == 4) {
        if (nRx == 4 && tx < 2) {
            return rx >= 2 && tx == 1 ? 0.5f : 0.0f;
        }
        return simplifiedTdlLosPhases4[rx][tx];
    }
    return simplifiedTdlLosPhases8[rx][tx];
}
}

template <typename Tscalar, typename Tcomplex> 
tdlChan<Tscalar, Tcomplex>::tdlChan(tdlConfig_t * tdlCfg, uint16_t randSeed, cudaStream_t strm)
{
    try
    {
        initialize(tdlCfg, randSeed, strm);
    }
    catch (...)
    {
        releaseOwnedResources();
        throw;
    }
}

template <typename Tscalar, typename Tcomplex>
void tdlChan<Tscalar, Tcomplex>::initialize(tdlConfig_t* tdlCfg, uint16_t randSeed, cudaStream_t strm)
{
    if (tdlCfg == nullptr || tdlCfg->numPath == 0 || tdlCfg->nCell == 0 || tdlCfg->nUe == 0 ||
        !std::isfinite(tdlCfg->delaySpread) || tdlCfg->delaySpread < 0.0f)
    {
        throw std::invalid_argument("TDL requires a configuration, nonzero links/sinusoids and non-negative delay spread");
    }
    // Keep an owned snapshot so later H5 exports use the initialization settings,
    // even if the caller modifies or destroys its configuration.
    m_config = *tdlCfg;
    tdlCfg = &m_config;
    if (tdlCfg->nBsAnt == 0 || tdlCfg->nUeAnt == 0) {
        throw std::invalid_argument("BS and UE antenna counts must be greater than zero");
    }
    if (tdlCfg->nCell == 0 || tdlCfg->nUe == 0) {
        throw std::invalid_argument("nCell and nUe must be greater than zero");
    }

    if (tdlCfg->kFactorDb &&
        (!std::isfinite(*tdlCfg->kFactorDb) ||
         (tdlCfg->delayProfile != 'D' && tdlCfg->delayProfile != 'E') || tdlCfg->useSimplifiedPdp)) {
        throw std::invalid_argument("Custom K-factor requires a finite value and a full D/E profile");
    }
    if (tdlCfg->delayProfile < 'A' || tdlCfg->delayProfile > 'E') {
        throw std::invalid_argument("TDL delay profile must be A, B, C, D, or E");
    }
    if (tdlCfg->useSimplifiedPdp && tdlCfg->delayProfile == 'E') {
        throw std::invalid_argument("TS 38.141 has no simplified TDL-E table; use the full TR 38.901 PDP");
    }
    if (tdlCfg->useSimplifiedPdp && tdlCfg->delayProfile == 'D' &&
        tdlCfg->delaySpread != 10.0f && tdlCfg->delaySpread != 30.0f) {
        throw std::invalid_argument("Simplified TDL-D requires delaySpread 10 or 30 ns (TDLD10/TDLD30)");
    }
    if (tdlCfg->useSimplifiedPdp && tdlCfg->delayProfile == 'D') {
        const auto supported = [](uint16_t n) { return n == 1 || n == 2 || n == 4 || n == 8; };
        if (!supported(tdlCfg->nBsAnt) || !supported(tdlCfg->nUeAnt)) {
            throw std::invalid_argument("Simplified TDL-D LOS matrices support 1, 2, 4 or 8 antennas per end");
        }
    }
    if (tdlCfg->numPath == 0) {
        throw std::invalid_argument("numPath must be greater than zero");
    }
    if (!tdlCfg->useSimplifiedPdp &&
        (!std::isfinite(tdlCfg->delaySpread) || tdlCfg->delaySpread < 0.0f)) {
        throw std::invalid_argument("delaySpread must be finite and non-negative");
    }

    // Assignments without "this->" (directly accessible or local variables)
    m_tdlCfg                 = tdlCfg;
    m_nPath                  = tdlCfg->numPath;
    m_useSimplifiedPdp       = tdlCfg->useSimplifiedPdp;  // true for simplified PDP in 38.141, false for 38.901
    m_delayProfile           = tdlCfg->delayProfile;
    float tSample =  1.0f / (tdlCfg -> f_samp);
    ASSERT(tdlCfg -> scSampling > 0, "scSampling must be a positive integer");
    ASSERT(tdlCfg -> f_samp == 4096 * tdlCfg -> scSpacingHz, "mismated sampling frequency and SC spacing, f_samp must be equal to 4096 * scSpacingHz");
    ASSERT(tdlCfg -> procSigFreq == 0 || tdlCfg -> runMode == 2, "processing tx samples in frequency domain requires runMode 2");

    // Assignments with "this->" (explicitly referencing base class members)
    this->m_batchTimes = tdlCfg->batchTimes;
    this->m_fractionalDelays = tdlCfg->fractionalDelays;
    this->m_strm              = strm;
    this->m_nCell             = tdlCfg->nCell;
    this->m_nUe               = tdlCfg->nUe;
    this->m_nLink             = uint32_t{this->m_nCell} * this->m_nUe;
    this->m_nBsAnt            = tdlCfg->nBsAnt;
    this->m_nUeAnt            = tdlCfg->nUeAnt;
    this->m_runMode           = tdlCfg->runMode;
    this->m_maxDopplerShift   = tdlCfg->maxDopplerShift;
    this->m_sigLenPerAnt      = tdlCfg->sigLenPerAnt;
    this->m_delay             = tdlCfg->delay;
    this->m_cfoHz             = tdlCfg->cfoHz;
    this->m_f_samp            = tdlCfg->f_samp;
    this->m_fBatch            = tdlCfg->fBatch;
    this->m_batchLen          = tdlCfg->batchLen;
    this->m_txSigIn           = tdlCfg->txSigIn;
    this->m_mimoCorrMat       = nullptr;                  // TODO: 'Low' correlation for now
    this->m_N_sc              = tdlCfg->N_sc;
    this->m_N_sc_Prbg         = tdlCfg->N_sc_Prbg;
    this->m_scSpacingHz       = tdlCfg->scSpacingHz;
    this->m_freqConvertType   = tdlCfg->freqConvertType;
    this->m_scSampling        = tdlCfg->scSampling;    
    this->m_procSigFreq       = tdlCfg -> procSigFreq;
    this->m_sigLenPerAnt      = tdlCfg -> sigLenPerAnt;
    this->m_saveAntPairSample = tdlCfg -> saveAntPairSample;
    this->m_txSigIn           = reinterpret_cast<Tcomplex*>(tdlCfg -> txSigIn);

    /*-------------------   read pdp from tables in tdl_pdp_table.h   -------------------*/
    if(m_useSimplifiedPdp) // set delay profile based on TS 38.141
    {
        switch(m_delayProfile)
        {
            case 'A': // TLDA30
                // Preserve legacy A30 selection unless A10 is explicitly requested.
                m_delaySpread = tdlCfg->delaySpread == 10.0f ? 10.0f : 30.0f;
                m_pdp = m_delaySpread == 10.0f ? pdp_tdla10 : &pdp_38141_const[0];
                m_numTaps = m_delaySpread == 10.0f ? 16 : 12;
                m_LosTap = false;
            break;
            case 'B': // TLDB100
                m_delaySpread = 100.0f;
                m_pdp = &pdp_38141_const[0] + 12*2;
                m_numTaps = 12;
                m_LosTap = false;
            break;
            case 'C': // TDLC300
                m_delaySpread = 300.0f;
                m_pdp = &pdp_38141_const[0] + 24*2;
                m_numTaps = 12;
                m_LosTap = false;
            break;
            case 'D':
                m_delaySpread = tdlCfg->delaySpread;
                m_pdp = m_delaySpread == 10.0f ? pdp_tdld10 : pdp_tdld30;
                m_numTaps = 11;
                m_LosTap = true;
            break;
        }
    }
    else // set delay profile based on TS 38.901
    {
        m_delaySpread = tdlCfg -> delaySpread; // customize delay spread
        switch(m_delayProfile)
        {
            case 'A':
                m_pdp = &pdp_38901_const[0];
                m_numTaps = 23;
                m_LosTap = false;
            break;

            case 'B':
                m_pdp = &pdp_38901_const[0] + 23*2;
                m_numTaps = 23;
                m_LosTap = false;
            break;

            case 'C':
                m_pdp = &pdp_38901_const[0] + 46*2;
                m_numTaps = 24;
                m_LosTap = false;
            break;

            case 'D':
                m_pdp = &pdp_38901_const[0] + 70*2;
                m_numTaps = 14;
                m_LosTap = true;
            break;

            case 'E':
                m_pdp = &pdp_38901_const[0] + 84*2;
                m_numTaps = 15;
                m_LosTap = true;
            break;

            default:
                m_pdp = &pdp_38901_const[0];
                m_numTaps = 23;
                m_LosTap = false;
            break;
        }
    }
    if (tdlCfg->kFactorDb) {
        m_scaledLosProfile = gpu3gppchan::detail::scaleLosProfile(
            std::vector<float>(m_pdp, m_pdp + m_numTaps * 2), 2, *tdlCfg->kFactorDb);
        m_pdp = m_scaledLosProfile.data();
    }
    /*-------------------   calculate FIR based on tdl config   -------------------*/
    // buffer for FIR filter 
    // Example:
    // Assume:
    //   m_numTaps = 4
    //   m_dpa = {
    //       0.1, -10, 0, 0, 0, 0,  // Delay (us), Power (dB), and unused values for tap 1
    //       0.3, -20, 0, 0, 0, 0,  // Delay (us), Power (dB), and unused values for tap 2
    //       0.31, -15, 0, 0, 0, 0, // Delay (us), Power (dB), and unused values for tap 3
    //       1.0, -25, 0, 0, 0, 0   // Delay (us), Power (dB), and unused values for tap 4
    //   };
    //
    //   m_f_samp = 1e6             // Sampling frequency in Hz
    //   m_delaySpread = 1.0        // Scaling factor for delay spread
    //
    // Output:
    //   m_firNzIdx = {1, 3, 10}    // Unique FIR indices corresponding to delays
    //   m_firNzPw = {10^-1, 10^-2, 10^-1.5, 10^-2.5} // individual power for each tap
    //   m_firNzTapMap = {0, 1, 1, 2}
    //     - Maps each original tap to its corresponding FIR index
    //     - Tap indices `1` and `2` will be combined into the same FIR index
    //   m_firNzLen = 3             // Total number of unique non-zero taps in the final CIR
    //
    // Notes:
    //   - The second and third taps are combined into one tap because their delays map to the same FIR index (`3`).
    //   - The final FIR will have **3 unique taps**.

    std::vector<double> pathDelays;
    pathDelays.reserve(m_numTaps);
    for (uint8_t tapIdx = 0; tapIdx < m_numTaps; ++tapIdx) {
        this->m_firNzPw.push_back(std::pow(10.0, m_pdp[tapIdx * 2 + 1] * 0.1f));
        pathDelays.push_back(m_pdp[tapIdx * 2] * 1.0e-9 * this->m_f_samp * m_delaySpread);
    }
    this->configurePathDelays(pathDelays, m_firNzTapMap);

    if (tdlCfg->kFactorDb) {
        // Take the square root before per-ray scaling so small powers do not
        // underflow during division. Keep the original arithmetic when K is absent.
        const float diffuseAmplitudeScale{1.0f / std::sqrt(static_cast<float>(m_nPath))};
        for (std::size_t row{}; row < this->m_firNzPw.size(); ++row) {
            this->m_firNzPw[row] = std::pow(10.0f, m_pdp[row * 2 + 1] * 0.05f) *
                (row == 0 ? 1.0f : diffuseAmplitudeScale);
        }
        gpu3gppchan::detail::validateLosAmplitudes(this->m_firNzPw, m_nPath, *tdlCfg->kFactorDb);
    } else {
        // normalize firPW
        float sum_firNzPw = 0.0f;
        for(auto x : this -> m_firNzPw)
        {
            sum_firNzPw += x;
        }
        // normalization targe: 1/sqrt(nPath)
        sum_firNzPw = 1.0f/(sum_firNzPw * m_nPath);
        for(int firNzIdx = 0; firNzIdx < m_numTaps; firNzIdx ++)
        {
            // take sqrt to be multiplied for chan coe
            this -> m_firNzPw[firNzIdx] = sqrt((this -> m_firNzPw[firNzIdx]) * sum_firNzPw);
        }
        if (m_LosTap) {
            // The first table row is one unit-power specular path, not nPath sinusoids.
            this->m_firNzPw[0] *= std::sqrt(static_cast<float>(m_nPath));
        }
    }

    const uint32_t randomElements = gpu3gppchan::detail::checkedElementCount(
        {2u, this->m_nBsAnt, this->m_nUeAnt, m_numTaps, m_nPath}, sizeof(Tscalar));
    m_randSizePerLink = randomElements / 2u;

    // setup TDL dynamic descrptor
    m_tdlDynDescrCpu = std::make_unique<tdlDynDescr_t<Tscalar, Tcomplex>>();
    m_tdlDynDescrCpu -> LosTap = m_LosTap;
    m_tdlDynDescrCpu -> nPath = m_nPath;
    m_tdlDynDescrCpu -> nTaps = m_numTaps;
    m_tdlDynDescrCpu -> PI_4_nPath = M_PI/4.0f/(m_tdlDynDescrCpu -> nPath); // calculate a constant pi/4/nPath on CPU
    m_tdlDynDescrCpu -> PI_2_nPath = M_PI/2.0f/(m_tdlDynDescrCpu -> nPath); // calculate a constant pi/2/nPath on CPU
    // allocate and copy index map
    CHECK_CUDAERROR(cudaMalloc((void**) &(m_tdlDynDescrCpu -> firNzTapMap), m_numTaps * sizeof(uint16_t)));
    CHECK_CUDAERROR(cudaMemcpyAsync(m_tdlDynDescrCpu -> firNzTapMap, m_firNzTapMap.data(), m_numTaps * sizeof(uint16_t), cudaMemcpyHostToDevice, this -> m_strm));

    // for curand states
    CHECK_CURANDERROR(curandCreateGeneratorHost(&m_Rng, CURAND_RNG_PSEUDO_DEFAULT));
    CHECK_CURANDERROR(curandSetPseudoRandomGeneratorSeed(m_Rng, randSeed)); //random seed applied here
    CHECK_CUDAERROR(cudaMalloc((void**) &(m_tdlDynDescrCpu -> thetaRand), this -> m_nLink * sizeof(Tscalar*)));
    this -> m_gpuDataUsageByte += this -> m_nLink * sizeof(Tscalar*);
    m_h_deviceThetaRandPerLinkPtr = std::make_unique<Tscalar*[]>(this->m_nLink);
    for(uint32_t linkIdx = 0; linkIdx < this -> m_nLink; linkIdx ++)
    {
        CHECK_CUDAERROR(cudaMalloc((void**) &(m_h_deviceThetaRandPerLinkPtr[linkIdx]), 2 * m_randSizePerLink * sizeof(Tscalar)));
        this -> m_gpuDataUsageByte += 2 * m_randSizePerLink * sizeof(Tscalar);
    }
    CHECK_CUDAERROR(cudaMemcpy(m_tdlDynDescrCpu -> thetaRand, m_h_deviceThetaRandPerLinkPtr.get(), this -> m_nLink * sizeof(Tscalar*), cudaMemcpyHostToDevice));

    this -> setup();  // call setup in base class

    //copy dyndescriptor to GPU
    CHECK_CUDAERROR(cudaMalloc((void**)&(m_tdlDynDescrGpu), sizeof(tdlDynDescr_t<Tscalar, Tcomplex>)));
    this -> m_gpuDataUsageByte += sizeof(tdlDynDescr_t<Tscalar, Tcomplex>);
    CHECK_CUDAERROR(cudaMemcpyAsync(m_tdlDynDescrGpu, m_tdlDynDescrCpu.get(),
        sizeof(tdlDynDescr_t<Tscalar, Tcomplex>), cudaMemcpyHostToDevice, this->m_strm));

    // initialization
    reset();

    CHECK_CURESULT(cuStreamSynchronize(this->m_strm)); // finish constructor
    // check if any errors in creating TDL channel class
    cudaError_t cuda_error = cudaGetLastError();
    if(cuda_error != cudaSuccess) 
    {
        CHECK_CUDAERROR(cuda_error);
    }
}

template <typename Tscalar, typename Tcomplex> 
tdlChan<Tscalar, Tcomplex>::~tdlChan() noexcept
{
    releaseOwnedResources();
}

template <typename Tscalar, typename Tcomplex>
void tdlChan<Tscalar, Tcomplex>::releaseOwnedResources() noexcept
{
    if (m_tdlDynDescrCpu != nullptr)
    {
        CHECK_CURESULT_NOEXCEPT(cuStreamSynchronize(this->m_strm));
    }
    if (m_h_deviceThetaRandPerLinkPtr != nullptr)
    {
        for (uint32_t linkIdx = 0; linkIdx < this->m_nLink; ++linkIdx)
        {
            gpu3gppchan::detail::releaseDevice(m_h_deviceThetaRandPerLinkPtr[linkIdx]);
        }
        m_h_deviceThetaRandPerLinkPtr.reset();
    }
    if (m_tdlDynDescrCpu != nullptr)
    {
        gpu3gppchan::detail::releaseDevice(m_tdlDynDescrCpu->thetaRand);
        gpu3gppchan::detail::releaseDevice(m_tdlDynDescrCpu->firNzTapMap);
        m_tdlDynDescrCpu.reset();
    }
    if (m_Rng != nullptr)
    {
        const auto status = curandDestroyGenerator(m_Rng);
        if (status != CURAND_STATUS_SUCCESS)
        {
            fprintf(stderr, "cuRAND cleanup error: %d\n", static_cast<int>(status));
        }
        m_Rng = nullptr;
    }
    gpu3gppchan::detail::releaseDevice(m_tdlDynDescrGpu);
}

template <typename Tscalar, typename Tcomplex> 
void tdlChan<Tscalar, Tcomplex>::updateTapPathRand() // curand does not support half precision yet
{
    const uint32_t elementsPerLink = 2u * m_randSizePerLink;
    const uint32_t stagingLinks = std::min(
        this->m_nLink, gpu3gppchan::detail::randomStagingLinkCapacity);
    const auto totalElements = gpu3gppchan::detail::checkedElementCount(
        {stagingLinks, elementsPerLink}, std::max(sizeof(float), sizeof(Tscalar)));
    std::vector<float> hostRandomNumbersFloat(totalElements);
    std::vector<Tscalar> hostRandomNumbersHalf;
    const bool halfPrecision = typeid(Tcomplex) == typeid(__half2);
    if (halfPrecision)
    {
        hostRandomNumbersHalf.resize(totalElements);
    }
    else if (typeid(Tcomplex) != typeid(cuComplex))
    {
        throw std::invalid_argument("Unsupported channel sample data type");
    }
    // Reuse bounded staging only after its previous uploads have completed.
    for (uint32_t first = 0; first < this->m_nLink; first += stagingLinks)
    {
        const uint32_t last = first + std::min(stagingLinks, this->m_nLink - first);
        gpu3gppchan::detail::ScopedStreamCompletion uploads{this->m_strm};
        for (uint32_t linkIdx = first; linkIdx < last; ++linkIdx)
        {
            const size_t offset = size_t{linkIdx - first} * elementsPerLink;
            float* random = hostRandomNumbersFloat.data() + offset;
            // Preserve the original per-link generator calls and draw order.
            CHECK_CURANDERROR(curandGenerateUniform(m_Rng, random, elementsPerLink));
            if (m_useSimplifiedPdp && m_LosTap) {
                for (uint16_t rx = 0; rx < this->m_nUeAnt; ++rx) {
                    for (uint16_t tx = 0; tx < this->m_nBsAnt; ++tx) {
                        const size_t phaseIndex = 2u * size_t{m_nPath} * m_numTaps *
                            (size_t{rx} * this->m_nBsAnt + tx);
                        random[phaseIndex] = simplifiedTdlLosPhase(this->m_nBsAnt, this->m_nUeAnt, tx, rx);
                    }
                }
            }
            const void* source = random;
            if (halfPrecision)
            {
                for (uint32_t i = 0; i < elementsPerLink; ++i)
                {
                    hostRandomNumbersHalf[offset + i] = __float2half(random[i]);
                }
                source = hostRandomNumbersHalf.data() + offset;
            }
            CHECK_CURESULT(cuMemcpyHtoDAsync(
                reinterpret_cast<CUdeviceptr>(m_h_deviceThetaRandPerLinkPtr[linkIdx]), source,
                size_t{elementsPerLink} * sizeof(Tscalar), this->m_strm));
        }
        uploads.complete();
    }
}

template <typename Tscalar, typename Tcomplex> 
void tdlChan<Tscalar, Tcomplex>::genTimeChan()
{
    // generate time domain channel
    this -> m_args[2] = &m_tdlDynDescrGpu;
    this -> m_gridDim = {this -> m_nLink, this -> m_fastFadingDynDescrCpu->nBatch, 1};
    this -> m_blockDim = {this -> m_firNzLen, static_cast<uint32_t>(this -> m_nBsAnt / this -> m_scaleBsAntTimeChan), static_cast<uint32_t>(this -> m_nUeAnt / this -> m_scaleUeAntTimeChan)};
    CHECK_CUDAERROR(cudaGetFuncBySymbol(&(this -> m_functionPtr), reinterpret_cast<void*>(genTdlTimeChanCoeKernel<Tscalar, Tcomplex>)));

    CUresult status = cuLaunchKernel(
        this->m_functionPtr,          // Kernel function pointer
        this->m_gridDim.x,            // Grid dimension (x)
        this->m_gridDim.y,            // Grid dimension (y)
        this->m_gridDim.z,            // Grid dimension (z)
        this->m_blockDim.x,           // Block dimension (x)
        this->m_blockDim.y,           // Block dimension (y)
        this->m_blockDim.z,           // Block dimension (z)
        0,                            // Shared memory size
        this->m_strm,                 // CUDA stream
        this->m_args,                 // Kernel arguments
        nullptr                       // Extra arguments
    );
    CHECK_CURESULT(status);
    this -> m_args[2] = &(this -> m_enableSwapTxRx);

    // normalize the tdl time channel per TTI if macro ENABLE_NORMALIZATION_ is defined, not used by default
    #ifdef ENABLE_NORMALIZATION_
    this -> m_gridDim = {1,1,1};
    this -> m_blockDim = {THREADS_PER_BLOCK_NORMALIZATION_, 1, 1};
    CHECK_CUDAERROR(cudaGetFuncBySymbol(&(this -> m_functionPtr), reinterpret_cast<void*>(normalizeTimeChan<Tscalar, Tcomplex>)));
    
    status = cuLaunchKernel(
        this->m_functionPtr,          // Kernel function pointer
        this->m_gridDim.x,            // Grid dimension (x)
        this->m_gridDim.y,            // Grid dimension (y)
        this->m_gridDim.z,            // Grid dimension (z)
        this->m_blockDim.x,           // Block dimension (x)
        this->m_blockDim.y,           // Block dimension (y)
        this->m_blockDim.z,           // Block dimension (z)
        0,                            // Shared memory size
        this->m_strm,                 // CUDA stream
        this->m_args,                 // Kernel arguments
        nullptr                       // Extra arguments
    );
    CHECK_CURESULT(status);
    #endif
}

template <typename Tscalar, typename Tcomplex> 
void tdlChan<Tscalar, Tcomplex>::run(double refTime0, uint8_t enableSwapTxRx, uint8_t txColumnMajorInd)
{
    this -> genChanProcSig(refTime0, enableSwapTxRx, txColumnMajorInd);  // cuda stream synchornize within
}

template <typename Tscalar, typename Tcomplex> 
void tdlChan<Tscalar, Tcomplex>::reset()
{
    this -> m_chanValid = false; // new random realization, cached channel no longer valid
    updateTapPathRand(); // cuda stream synchornize within
}

template <typename Tscalar, typename Tcomplex> 
void tdlChan<Tscalar, Tcomplex>::saveTdlChanToH5File(const std::string & padFileNameEnding)
{
    if (!this->m_chanValid) {
        throw std::logic_error("Channel coefficients are invalid; call run() successfully before saving");
    }
    CHECK_CURESULT(cuStreamSynchronize(this -> m_strm));
    std::string profileSuffix;
    if (m_LosTap && !m_useSimplifiedPdp) {
        profileSuffix = "_full";
    }
    if (m_tdlCfg->kFactorDb) {
        profileSuffix += gpu3gppchan::detail::kFactorDumpSuffix(*m_tdlCfg->kFactorDb);
    }
    std::string outFilename = "tdlChan_" + std::to_string(this -> m_nCell) + "cell" + std::to_string(this -> m_nUe)+ "Ue_" + std::to_string(this -> m_nBsAnt) + "x" + std::to_string(this -> m_nUeAnt) + "_" + m_delayProfile + gpu3gppchan::detail::delaySpreadDumpString(m_delaySpread) + "_dopp" + std::to_string(int(this -> m_maxDopplerShift)) + "_cfo" + std::to_string(int(this -> m_cfoHz)) + "_runMode" + std::to_string(this -> m_runMode) + "_freqConvert" + std::to_string(this -> m_freqConvertType) + "_scSampling" + std::to_string(this -> m_scSampling) + (typeid(Tcomplex) == typeid(__half2) ? "_FP16" : "_FP32") + "_swap" + std::to_string(this -> m_enableSwapTxRx) + profileSuffix + padFileNameEnding + ".h5";
    // Initialize HDF5
    hid_t tdlH5File = H5Fcreate(outFilename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT); // non empty existing file will be overwritten
    if (tdlH5File < 0)
    {
        throw std::runtime_error("Failed to create HDF5 output file");
    }
    const gpu3gppchan::detail::ScopedHdf5Handle fileGuard{tdlH5File, H5Fclose};
    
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
        CHECK_HDF5(H5Tinsert(complexDataType, "re", HOFFSET(cuComplex, x), H5T_NATIVE_FLOAT));
        CHECK_HDF5(H5Tinsert(complexDataType, "im", HOFFSET(cuComplex, y), H5T_NATIVE_FLOAT));
    }
    else
    {
        throw std::invalid_argument("Unsupported channel sample data type");
    }
       
    // Create a dataset in the HDF5 file to store the data. TOOD: currently all 1D array
    uint8_t rank = 1;
    hsize_t dims[1] = {0};

    CHECK_CURESULT(cuStreamSynchronize(this -> m_strm)); // sync stream to ensure processing done
    
    // save common dataset for fast fading
    this -> saveChanToH5File(tdlH5File, complexDataType);
    // save random numbers used to generate tdl channel, each link saved as a dataset
    dims[0] = m_randSizePerLink * 2;
    for(uint32_t linkIdx = 0; linkIdx < this -> m_nLink; linkIdx ++)
    {
        std::string thetaRandLinkIdxStr = "thetaRandLink" + std::to_string(linkIdx);
        writeHdf5DatasetFromGpu<Tscalar>(tdlH5File, thetaRandLinkIdxStr.c_str(), typeid(Tcomplex) == typeid(__half2) ? fp16Type : H5T_IEEE_F32LE, m_h_deviceThetaRandPerLinkPtr[linkIdx], dims, rank);
    }

    dims[0] = m_firNzTapMap.size();
    writeHdf5DatasetFromGpu<uint16_t>(tdlH5File, "firNzTapMap", H5T_STD_U16LE, m_tdlDynDescrCpu -> firNzTapMap, dims, rank);

    // save tdlCfg, data saved on CPU; create a compound data type for tdlConfig_t
    if (m_tdlCfg->kFactorDb) {
        const float requestedK{*m_tdlCfg->kFactorDb};
        const hsize_t scalarDims[] = {1};
        gpu3gppchan::detail::writeHdf5DatasetFromHost(
            tdlH5File, "kFactorDb", H5T_IEEE_F32LE, &requestedK, scalarDims, 1);
    }
    hid_t compType = H5Tcreate(H5T_COMPOUND, sizeof(tdlConfig_t));
    const gpu3gppchan::detail::ScopedHdf5Handle compTypeGuard{compType, H5Tclose};
    CHECK_HDF5(H5Tinsert(compType, "useSimplifiedPdp", HOFFSET(tdlConfig_t, useSimplifiedPdp), H5T_NATIVE_CHAR));
    CHECK_HDF5(H5Tinsert(compType, "delayProfile", HOFFSET(tdlConfig_t, delayProfile), H5T_NATIVE_CHAR));
    CHECK_HDF5(H5Tinsert(compType, "delaySpread", HOFFSET(tdlConfig_t, delaySpread), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "maxDopplerShift", HOFFSET(tdlConfig_t, maxDopplerShift), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "f_samp", HOFFSET(tdlConfig_t, f_samp), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "nCell", HOFFSET(tdlConfig_t, nCell), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "nUe", HOFFSET(tdlConfig_t, nUe), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "nBsAnt", HOFFSET(tdlConfig_t, nBsAnt), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "nUeAnt", HOFFSET(tdlConfig_t, nUeAnt), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "fBatch", HOFFSET(tdlConfig_t, fBatch), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "numPath", HOFFSET(tdlConfig_t, numPath), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "cfoHz", HOFFSET(tdlConfig_t, cfoHz), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "delay", HOFFSET(tdlConfig_t, delay), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "sigLenPerAnt", HOFFSET(tdlConfig_t, sigLenPerAnt), H5T_STD_U32LE));
    CHECK_HDF5(H5Tinsert(compType, "N_sc", HOFFSET(tdlConfig_t, N_sc), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "N_sc_Prbg", HOFFSET(tdlConfig_t, N_sc_Prbg), H5T_STD_U16LE));
    CHECK_HDF5(H5Tinsert(compType, "scSpacingHz", HOFFSET(tdlConfig_t, scSpacingHz), H5T_IEEE_F32LE));
    CHECK_HDF5(H5Tinsert(compType, "freqConvertType", HOFFSET(tdlConfig_t, freqConvertType), H5T_NATIVE_CHAR));
    CHECK_HDF5(H5Tinsert(compType, "scSampling", HOFFSET(tdlConfig_t, scSampling), H5T_NATIVE_CHAR));
    CHECK_HDF5(H5Tinsert(compType, "runMode", HOFFSET(tdlConfig_t, runMode), H5T_NATIVE_CHAR));
    CHECK_HDF5(H5Tinsert(compType, "procSigFreq", HOFFSET(tdlConfig_t, procSigFreq), H5T_NATIVE_CHAR));
    // H5Tinsert(compType, "batchLen", HOFFSET(tdlConfig_t, batchLen), H5T_STD_U32LE); skip the vector
    // H5Tinsert(compType, "txSigIn", HOFFSET(tdlConfig_t, txSigIn), H5T_STD_U32LE); skip the pointer

    // save tdl config 
    dims[0] = 1;
    gpu3gppchan::detail::writeHdf5DatasetFromHost(
        tdlH5File, "tdlCfg", compType, m_tdlCfg, dims, rank);

}

template <typename Tscalar, typename Tcomplex> 
void tdlChan<Tscalar, Tcomplex>::printGpuMemUseMB()
{
    float gpuMemUseMB = this -> m_gpuDataUsageByte / 1024.0f / 1024.0f;
    printf("TDL channel class uses %.2f MB GPU memory. \n", gpuMemUseMB);
}

/*----------------------      begin CUDA kernels        -----------------------------*/
template <typename Tscalar, typename Tcomplex> 
static __global__ void genTdlTimeChanCoeKernel(fastFadingDynDescr_t<Tscalar, Tcomplex> * fastFadingDynDescr, double refTime0, tdlDynDescr_t<Tscalar, Tcomplex> * tdlDynDescr)
{
    // GRID(nLink, nBatch, 1);
    // BLOCK(firNzLen, nBsAnt/scaleBsAntTimeChan, nUeAnt/scaleUeAntTimeChan);

    const uint32_t cidUidOffset = blockIdx.x; // linkIdx
    uint16_t batchIdx = blockIdx.y;
    uint16_t firNzIdx = threadIdx.x;

    uint16_t nBsAnt   = fastFadingDynDescr -> nBsAnt;
    uint16_t nUeAnt   = fastFadingDynDescr -> nUeAnt;
    uint16_t firNzLen = fastFadingDynDescr -> firNzLen;
    uint16_t nPath = tdlDynDescr -> nPath;
    uint16_t nTaps = tdlDynDescr -> nTaps;
    uint16_t * firNzTapMap = tdlDynDescr -> firNzTapMap;
    Tcomplex * timeChan = fastFadingDynDescr -> timeChan;
    Tscalar * thetaRand = tdlDynDescr -> thetaRand[cidUidOffset]; // thetaRand in (0.0f, 1.0f]
    float PI_4_nPath = tdlDynDescr -> PI_4_nPath; // a constant pi/4/nPath
    float PI_2_nPath = tdlDynDescr -> PI_2_nPath; // a constant pi/2/nPath
    const double timeStamp = fastFadingDynDescr->tBatch[batchIdx] + refTime0;
    float maxDopplerShift = fastFadingDynDescr -> maxDopplerShift;

    // Each thread exclusively owns one output FIR coefficient. Source taps
    // that quantize to the same coefficient are accumulated in ascending tap
    // order, avoiding nondeterministic floating-point atomic reductions.
    for(uint32_t ueAntIdx = threadIdx.z; ueAntIdx < nUeAnt; ueAntIdx += blockDim.z)
    {
        for(uint32_t bsAntIdx = threadIdx.y; bsAntIdx < nBsAnt; bsAntIdx += blockDim.y)
        {
            cuComplex outputChanCoe = {0.0f, 0.0f};
            for(uint16_t tapIdx = 0; tapIdx < nTaps; tapIdx++)
            {
                if(firNzTapMap[tapIdx] != firNzIdx)
                {
                    continue;
                }
                const float alpha_0 = PI_4_nPath * (tapIdx + 1) / (nTaps + 2);
                const uint32_t pathOffset = nPath * ((ueAntIdx * nBsAnt + bsAntIdx) * nTaps + tapIdx);
                cuComplex tapChanCoe = {0.0f, 0.0f};
                if (tdlDynDescr->LosTap && tapIdx == 0) {
                    // TR 38.901 V19.3.0, Section 7.7.2: the Ricean tap in TDL-D/E
                    // has an additional LOS Doppler peak at fS = 0.7 * fD.
                    const double phase = 2 * M_PI * (timeStamp * (0.7 * maxDopplerShift) +
                        static_cast<float>(thetaRand[pathOffset * 2]));
                    tapChanCoe.x = static_cast<float>(cos(phase));
                    tapChanCoe.y = static_cast<float>(sin(phase));
                } else {
                    for(uint16_t pathIdx = 0; pathIdx < nPath; pathIdx++)
                    {
                        const float tmpDoppler = PI_2_nPath * (pathIdx + 0.5f);
                        const float freqReal = maxDopplerShift * cos(tmpDoppler + alpha_0);
                        const float freqImag = maxDopplerShift * cos(tmpDoppler - alpha_0);
                        tapChanCoe.x += cos(2 * M_PI * (timeStamp * freqReal + static_cast<float>(thetaRand[(pathOffset + pathIdx) * 2])));
                        tapChanCoe.y += cos(2 * M_PI * (timeStamp * freqImag + static_cast<float>(thetaRand[(pathOffset + pathIdx) * 2 + 1])));
                    }
                }
                outputChanCoe.x += fastFadingDynDescr -> firNzPw[tapIdx] * tapChanCoe.x;
                outputChanCoe.y += fastFadingDynDescr -> firNzPw[tapIdx] * tapChanCoe.y;
            }
            const uint32_t globalChanIdx = (((cidUidOffset * gridDim.y + batchIdx) * nUeAnt + ueAntIdx) * nBsAnt + bsAntIdx) * firNzLen + firNzIdx;
            timeChan[globalChanIdx].x = outputChanCoe.x;
            timeChan[globalChanIdx].y = outputChanCoe.y;
        }
    }
}
