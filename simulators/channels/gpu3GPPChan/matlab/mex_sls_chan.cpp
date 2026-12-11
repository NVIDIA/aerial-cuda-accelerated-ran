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

/**
 * @file mex_sls_chan.cpp
 * @brief Persistent MATLAB MEX wrapper for GPU-accelerated SLS channel model
 *
 * Commands:
 *   h = mex_sls_chan('create', configFile, randSeed)
 *   [cir_coe, cir_delay, cir_ntaps, info] = mex_sls_chan('run', h, refTime)
 *   [pl_sf]          = mex_sls_chan('dump_pl_sf', h)
 *   [pl_sf_ant_gain] = mex_sls_chan('dump_pl_sf_ant_gain', h)
 *   mex_sls_chan('save_h5', h)                  % default filename
 *   mex_sls_chan('save_h5', h, 'suffix')        % custom suffix
 *   mex_sls_chan('destroy', h)
 *   mex_sls_chan('destroy_all')
 */

#include "mex.h"
#ifndef OCTAVE_MEX_FILE
#include "matrix.h"
#endif
#include "mex_cuda_context.hpp"
#include "gpu3gppchanApi.hpp"
#include "config_reader.hpp"
#include <yaml-cpp/yaml.h>
#include <unordered_map>
#include <vector>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <cstring>

struct SlsHandle {
    StatisChanModelFloat *chan = nullptr;
    CUstream strm = nullptr;
    gpu3gppchan::matlab::CudaContext cudaContext;
    bool isCpuOnly = false;

    SimConfig         sim_config;
    SystemLevelConfig system_config;
    LinkLevelConfig   link_config;
    ExternalConfig    external_config;

    uint32_t nCell = 0;
    uint32_t nUt   = 0;
    double   ttiLen = 0.0;
    std::string scenario;
};

struct SlsHandleDeleter {
    void operator()(SlsHandle* handle) const noexcept
    {
        if (handle == nullptr) {
            return;
        }
        if (handle->chan != nullptr) {
            destroyStatisChanModelFloat(handle->chan);
        }
        if (handle->strm != nullptr) {
            (void)cuStreamDestroy(handle->strm);
        }
        gpu3gppchan::matlab::releaseCudaContext(handle->cudaContext);
        delete handle;
    }
};

static uint64_t g_nextId = 1;
static std::unordered_map<uint64_t, SlsHandle*> g_handles;

static void cleanupAll()
{
    for (auto &kv : g_handles) {
        SlsHandle *h = kv.second;
        if (!h->isCpuOnly) {
            gpu3gppchan::matlab::makeCudaContextCurrent(h->cudaContext);
        }
        destroyStatisChanModelFloat(h->chan);
        if (h->strm) (void)cuStreamDestroy(h->strm);
        gpu3gppchan::matlab::releaseCudaContext(h->cudaContext);
        delete h;
    }
    g_handles.clear();
}

static void atExitCallback() { cleanupAll(); }

static const char *scenarioToString(Scenario s)
{
    switch (s) {
        case Scenario::UMa:    return "UMa";
        case Scenario::UMi:    return "UMi";
        case Scenario::RMa:    return "RMa";
        case Scenario::Indoor: return "Indoor";
        case Scenario::InF:    return "InF";
        case Scenario::SMa:    return "SMa";
        default:               return "Unknown";
    }
}

static uint64_t getHandleId(const mxArray *arg)
{
    constexpr double kMaxExactDoubleInteger = 9007199254740991.0;
    if (!mxIsNumeric(arg) || mxIsComplex(arg) || mxGetNumberOfElements(arg) != 1) {
        mexErrMsgIdAndTxt("gpu3gppchan:sls:handle",
                          "'handle' must be a positive uint64 scalar.");
    }
    const double value = mxGetScalar(arg);
    if (!std::isfinite(value) || std::trunc(value) != value || value < 1.0 ||
        value > kMaxExactDoubleInteger) {
        mexErrMsgIdAndTxt("gpu3gppchan:sls:handle",
                          "'handle' must be a positive uint64 scalar.");
    }
    return static_cast<uint64_t>(value);
}

static SlsHandle* lookupHandle(const mxArray *arg, const char *cmdName)
{
    uint64_t id = getHandleId(arg);
    auto it = g_handles.find(id);
    if (it == g_handles.end())
        mexErrMsgIdAndTxt("gpu3gppchan:sls:handle",
            "%s: invalid handle %llu.", cmdName, (unsigned long long)id);
    SlsHandle* handle = it->second;
    if (!handle->isCpuOnly) {
        gpu3gppchan::matlab::makeCudaContextCurrent(handle->cudaContext);
    }
    return handle;
}

static mxArray* copyComplexToMatlab(const cuComplex *src, size_t nElem,
                                    const mwSize *dims, mwSize nDims,
                                    bool isCpuOnly)
{
    mxArray *arr = mxCreateNumericArray(nDims, dims, mxDOUBLE_CLASS, mxCOMPLEX);
    if (nElem == 0) return arr;

    std::vector<cuComplex> hostBuf(nElem);
    if (isCpuOnly)
        memcpy(hostBuf.data(), src, sizeof(cuComplex) * nElem);
    else
        GPU3GPPCHAN_MEX_CUDA_CHECK(cuMemcpyDtoH(
            hostBuf.data(), reinterpret_cast<CUdeviceptr>(src),
            sizeof(cuComplex) * nElem));

#if MX_HAS_INTERLEAVED_COMPLEX
    mxComplexDouble *out = mxGetComplexDoubles(arr);
    for (size_t i = 0; i < nElem; i++) { out[i].real = hostBuf[i].x; out[i].imag = hostBuf[i].y; }
#else
    double *outRe = mxGetPr(arr), *outIm = mxGetPi(arr);
    for (size_t i = 0; i < nElem; i++) { outRe[i] = hostBuf[i].x; outIm[i] = hostBuf[i].y; }
#endif
    return arr;
}

static mxArray* copyUint16ToMatlab(const uint16_t *src, size_t nElem,
                                   const mwSize *dims, mwSize nDims,
                                   bool isCpuOnly)
{
    mxArray *arr = mxCreateNumericArray(nDims, dims, mxUINT16_CLASS, mxREAL);
    if (nElem == 0) return arr;
    if (isCpuOnly)
        memcpy(mxGetData(arr), src, sizeof(uint16_t) * nElem);
    else
        GPU3GPPCHAN_MEX_CUDA_CHECK(cuMemcpyDtoH(
            mxGetData(arr), reinterpret_cast<CUdeviceptr>(src),
            sizeof(uint16_t) * nElem));
    return arr;
}

/* ========================================================================== */
/*  CREATE                                                                    */
/* ========================================================================== */
static void cmd_create(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 3)
        mexErrMsgIdAndTxt("gpu3gppchan:sls:create",
            "Usage: h = mex_sls_chan('create', configFile, randSeed)");
    if (nlhs < 1) {
        mexErrMsgIdAndTxt("gpu3gppchan:sls:create",
            "The create command requires one output handle.");
    }

    if (!mxIsChar(prhs[1]))
        mexErrMsgIdAndTxt("gpu3gppchan:sls:create", "configFile must be a string.");
    char *cfgPathRaw = mxArrayToString(prhs[1]);
    std::string configFile(cfgPathRaw);
    mxFree(cfgPathRaw);

    if (!mxIsNumeric(prhs[2]) || mxIsComplex(prhs[2]) ||
        mxGetNumberOfElements(prhs[2]) != 1) {
        mexErrMsgIdAndTxt("gpu3gppchan:sls:input",
                          "'randSeed' must be an integer in the uint32 range.");
    }
    const double randSeedValue = mxGetScalar(prhs[2]);
    if (!std::isfinite(randSeedValue) ||
        std::trunc(randSeedValue) != randSeedValue || randSeedValue < 0.0 ||
        randSeedValue > static_cast<double>(std::numeric_limits<uint32_t>::max())) {
        mexErrMsgIdAndTxt("gpu3gppchan:sls:input",
                          "'randSeed' must be an integer in the uint32 range.");
    }
    uint32_t randSeed = static_cast<uint32_t>(randSeedValue);

    std::unique_ptr<SlsHandle, SlsHandleDeleter> h{new SlsHandle};

    try {
        ConfigReader::readConfig(configFile, h->system_config, h->link_config,
                                 h->sim_config, h->external_config);
    } catch (const std::exception& e) {
        h.reset();
        mexErrMsgIdAndTxt("gpu3gppchan:sls:config",
            "Failed to read config '%s': %s", configFile.c_str(), e.what());
    }

    h->sim_config.internal_memory_mode = 2;

    h->isCpuOnly = (h->sim_config.cpu_only_mode == 1);
    if (!h->isCpuOnly) {
        gpu3gppchan::matlab::acquireCudaContext(h->cudaContext);
        const CUresult streamCreateResult = cuStreamCreate(&h->strm, CU_STREAM_NON_BLOCKING);
        if (streamCreateResult != CUDA_SUCCESS) {
            const char* error = "unknown CUDA driver error";
            (void)cuGetErrorString(streamCreateResult, &error);
            h.reset();
            mexErrMsgIdAndTxt("gpu3gppchan:sls:init",
                "CUDA stream creation failed: %s", error);
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    try {
        h->chan = createStatisChanModelFloat(
            &h->sim_config, &h->system_config, &h->link_config,
            &h->external_config, randSeed, h->strm);
    } catch (const std::exception& e) {
        h.reset();
        mexErrMsgIdAndTxt("gpu3gppchan:sls:init",
            "Channel model init failed: %s", e.what());
    }

    h->nCell    = h->system_config.n_site * h->system_config.n_sector_per_site;
    h->nUt      = h->system_config.n_ut;
    h->ttiLen   = 0.001 / (h->sim_config.sc_spacing_hz / 15e3);
    h->scenario = scenarioToString(h->system_config.scenario);

    try {
        h->chan->run(0.0f, uint8_t{1}, std::vector<uint16_t>{});
    } catch (const std::exception& e) {
        h.reset();
        mexErrMsgIdAndTxt("gpu3gppchan:sls:warmup", "Warm-up failed: %s", e.what());
    }
    if (!h->isCpuOnly && h->strm) {
        const CUresult syncResult = cuStreamSynchronize(h->strm);
        if (syncResult != CUDA_SUCCESS) {
            const char* error = "unknown CUDA driver error";
            (void)cuGetErrorString(syncResult, &error);
            h.reset();
            mexErrMsgIdAndTxt("gpu3gppchan:sls:warmup",
                "CUDA stream synchronization failed: %s", error);
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double setupMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    static bool registeredExit = false;
    if (!registeredExit) { mexAtExit(atExitCallback); registeredExit = true; }

    uint64_t id = g_nextId++;
    SlsHandle* registeredHandle = h.get();
    const bool inserted = g_handles.emplace(id, registeredHandle).second;
    if (!inserted) {
        h.reset();
        mexErrMsgIdAndTxt("gpu3gppchan:sls:init",
                          "Handle ID collision during registration.");
    }
    h.release();
    plhs[0] = mxCreateDoubleScalar((double)id);

    mexPrintf("SLS channel created (handle=%llu): %s, %u cells, %u UTs, "
              "run_mode=%d (%.1fms)\n",
              (unsigned long long)id, registeredHandle->scenario.c_str(),
              registeredHandle->nCell, registeredHandle->nUt,
              registeredHandle->sim_config.run_mode, setupMs);
}

/* ========================================================================== */
/*  RUN  — returns [cir_coe, cir_delay, cir_ntaps, info]                     */
/* ========================================================================== */
static void cmd_run(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 3)
        mexErrMsgIdAndTxt("gpu3gppchan:sls:run",
            "Usage: [cir_coe, cir_delay, cir_ntaps, info] = "
            "mex_sls_chan('run', handle, refTime)");

    uint64_t id = getHandleId(prhs[1]);
    auto it = g_handles.find(id);
    if (it == g_handles.end()) {
        mexErrMsgIdAndTxt("gpu3gppchan:sls:run",
            "Invalid handle %llu.", (unsigned long long)id);
    }

    SlsHandle *h = it->second;
    if (!h->isCpuOnly) {
        gpu3gppchan::matlab::makeCudaContextCurrent(h->cudaContext);
    }
    const double refTime = mxGetScalar(prhs[2]);

    auto t0 = std::chrono::high_resolution_clock::now();
    try {
        h->chan->run(refTime, uint8_t{1}, std::vector<uint16_t>{});
    } catch (const std::exception& e) {
        destroyStatisChanModelFloat(h->chan);
        if (h->strm) {
            (void)cuStreamDestroy(h->strm);
        }
        gpu3gppchan::matlab::releaseCudaContext(h->cudaContext);
        delete h;
        g_handles.erase(it);
        mexErrMsgIdAndTxt("gpu3gppchan:sls:run",
            "run(refTime=%.6f) failed: %s", refTime, e.what());
    }
    if (!h->isCpuOnly && h->strm) {
        const CUresult syncResult = cuStreamSynchronize(h->strm);
        if (syncResult != CUDA_SUCCESS) {
            const char* error = "unknown CUDA driver error";
            (void)cuGetErrorString(syncResult, &error);
            destroyStatisChanModelFloat(h->chan);
            (void)cuStreamDestroy(h->strm);
            gpu3gppchan::matlab::releaseCudaContext(h->cudaContext);
            delete h;
            g_handles.erase(it);
            mexErrMsgIdAndTxt("gpu3gppchan:sls:run",
                "CUDA stream synchronization failed: %s", error);
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double runMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    uint32_t nActiveLinks = h->chan->getNumActiveLinks();
    uint32_t maxTaps      = h->chan->getEffectiveMaxTaps();
    uint32_t nBsAnt       = h->chan->getEffectiveNBsAnt();
    uint32_t nUeAnt       = h->chan->getEffectiveNUeAnt();
    uint32_t nSnapshot    = (uint32_t)h->sim_config.n_snapshot_per_slot;
    int      runMode      = h->sim_config.run_mode;

    /* Output 1: cir_coe [maxTaps, nBsAnt, nUeAnt, nSnapshot, nActiveLinks] complex */
    if (nlhs >= 1) {
        cuComplex *p = h->chan->getCirCoe(0);
        size_t n = (size_t)nActiveLinks * nSnapshot * nUeAnt * nBsAnt * maxTaps;
        mwSize d[5] = {(mwSize)maxTaps, (mwSize)nBsAnt, (mwSize)nUeAnt,
                       (mwSize)nSnapshot, (mwSize)nActiveLinks};
        plhs[0] = (p && n > 0) ? copyComplexToMatlab(p, n, d, 5, h->isCpuOnly)
                                : mxCreateNumericArray(5, d, mxDOUBLE_CLASS, mxCOMPLEX);
    }

    /* Output 2: cir_delay [maxTaps, nActiveLinks] uint16 */
    if (nlhs >= 2) {
        uint16_t *p = h->chan->getCirIndex(0);
        size_t n = (size_t)nActiveLinks * maxTaps;
        mwSize d[2] = {(mwSize)maxTaps, (mwSize)nActiveLinks};
        plhs[1] = (p && n > 0) ? copyUint16ToMatlab(p, n, d, 2, h->isCpuOnly)
                                : mxCreateNumericArray(2, d, mxUINT16_CLASS, mxREAL);
    }

    /* Output 3: cir_ntaps [nActiveLinks, 1] uint16 */
    if (nlhs >= 3) {
        uint16_t *p = h->chan->getCirNtaps(0);
        mwSize d[2] = {(mwSize)nActiveLinks, 1};
        plhs[2] = (p && nActiveLinks > 0) ? copyUint16ToMatlab(p, nActiveLinks, d, 2, h->isCpuOnly)
                                           : mxCreateNumericArray(2, d, mxUINT16_CLASS, mxREAL);
    }

    /* Output 4: info struct (includes CFR if run_mode requires it) */
    if (nlhs >= 4) {
        const char *fields[] = {
            "scenario", "nCell", "nUt", "nActiveLinks", "nSnapshot",
            "nBsAnt", "nUeAnt", "maxTaps", "runMode",
            "refTime", "runMs", "ttiLenSec",
            "cfr_prbg", "cfr_sc"
        };
        plhs[3] = mxCreateStructMatrix(1, 1, 14, fields);
        mxSetField(plhs[3], 0, "scenario",     mxCreateString(h->scenario.c_str()));
        mxSetField(plhs[3], 0, "nCell",         mxCreateDoubleScalar((double)h->nCell));
        mxSetField(plhs[3], 0, "nUt",           mxCreateDoubleScalar((double)h->nUt));
        mxSetField(plhs[3], 0, "nActiveLinks",  mxCreateDoubleScalar((double)nActiveLinks));
        mxSetField(plhs[3], 0, "nSnapshot",     mxCreateDoubleScalar((double)nSnapshot));
        mxSetField(plhs[3], 0, "nBsAnt",        mxCreateDoubleScalar((double)nBsAnt));
        mxSetField(plhs[3], 0, "nUeAnt",        mxCreateDoubleScalar((double)nUeAnt));
        mxSetField(plhs[3], 0, "maxTaps",        mxCreateDoubleScalar((double)maxTaps));
        mxSetField(plhs[3], 0, "runMode",        mxCreateDoubleScalar((double)runMode));
        mxSetField(plhs[3], 0, "refTime",        mxCreateDoubleScalar((double)refTime));
        mxSetField(plhs[3], 0, "runMs",          mxCreateDoubleScalar(runMs));
        mxSetField(plhs[3], 0, "ttiLenSec",      mxCreateDoubleScalar((double)h->ttiLen));

        cuComplex *cfrPrbgPtr = h->chan->getFreqChanPrbg(0);
        if (cfrPrbgPtr && (runMode == 1 || runMode == 3)) {
            uint32_t nPrbg = (uint32_t)h->sim_config.n_prbg;
            size_t n = (size_t)nActiveLinks * nSnapshot * nUeAnt * nBsAnt * nPrbg;
            mwSize d[5] = {(mwSize)nPrbg, (mwSize)nBsAnt, (mwSize)nUeAnt,
                           (mwSize)nSnapshot, (mwSize)nActiveLinks};
            mxSetField(plhs[3], 0, "cfr_prbg", copyComplexToMatlab(cfrPrbgPtr, n, d, 5, h->isCpuOnly));
        } else {
            mxSetField(plhs[3], 0, "cfr_prbg", mxCreateDoubleMatrix(0, 0, mxCOMPLEX));
        }

        cuComplex *cfrScPtr = h->chan->getFreqChanSc(0);
        if (cfrScPtr && (runMode == 2 || runMode == 3 || runMode == 4)) {
            uint32_t nSc = (runMode == 4) ? (uint32_t)h->sim_config.fft_size
                                          : (uint32_t)(h->sim_config.n_prb * 12);
            size_t n = (size_t)nActiveLinks * nSnapshot * nUeAnt * nBsAnt * nSc;
            mwSize d[5] = {(mwSize)nSc, (mwSize)nBsAnt, (mwSize)nUeAnt,
                           (mwSize)nSnapshot, (mwSize)nActiveLinks};
            mxSetField(plhs[3], 0, "cfr_sc", copyComplexToMatlab(cfrScPtr, n, d, 5, h->isCpuOnly));
        } else {
            mxSetField(plhs[3], 0, "cfr_sc", mxCreateDoubleMatrix(0, 0, mxCOMPLEX));
        }
    }
}

/* ========================================================================== */
/*  DUMP_PL_SF  — returns [pl_sf]                                             */
/* ========================================================================== */
static void cmd_dump_pl_sf(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 2)
        mexErrMsgIdAndTxt("gpu3gppchan:sls:dump_pl_sf",
            "Usage: pl_sf = mex_sls_chan('dump_pl_sf', handle)");
    if (nlhs < 1) {
        mexErrMsgIdAndTxt("gpu3gppchan:sls:dump_pl_sf",
            "The dump_pl_sf command requires one output.");
    }

    SlsHandle *h = lookupHandle(prhs[1], "dump_pl_sf");
    uint32_t nCell = h->nCell, nUt = h->nUt;

    std::vector<float> buf(nCell * nUt);
    try {
        h->chan->dump_pl_sf_stats(buf.data());
    } catch (const std::exception& e) {
        mexErrMsgIdAndTxt("gpu3gppchan:sls:dump_pl_sf",
            "dump_pl_sf_stats failed: %s", e.what());
    }

    plhs[0] = mxCreateDoubleMatrix((mwSize)nCell, (mwSize)nUt, mxREAL);
    double *out = mxGetPr(plhs[0]);
    for (uint32_t c = 0; c < nCell; c++)
        for (uint32_t u = 0; u < nUt; u++)
            out[c + u * nCell] = (double)buf[c * nUt + u];
}

/* ========================================================================== */
/*  DUMP_PL_SF_ANT_GAIN  — returns [pl_sf_ant_gain]                           */
/* ========================================================================== */
static void cmd_dump_pl_sf_ant_gain(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 2)
        mexErrMsgIdAndTxt("gpu3gppchan:sls:dump_pl_sf_ant_gain",
            "Usage: pl_sf_ant_gain = mex_sls_chan('dump_pl_sf_ant_gain', handle)");
    if (nlhs < 1) {
        mexErrMsgIdAndTxt("gpu3gppchan:sls:dump_pl_sf_ant_gain",
            "The dump_pl_sf_ant_gain command requires one output.");
    }

    SlsHandle *h = lookupHandle(prhs[1], "dump_pl_sf_ant_gain");
    uint32_t nCell = h->nCell, nUt = h->nUt;

    std::vector<float> buf(nCell * nUt);
    try {
        h->chan->dump_pl_sf_ant_gain_stats(buf.data());
    } catch (const std::exception& e) {
        mexErrMsgIdAndTxt("gpu3gppchan:sls:dump_pl_sf_ant_gain",
            "dump_pl_sf_ant_gain_stats failed: %s", e.what());
    }

    plhs[0] = mxCreateDoubleMatrix((mwSize)nCell, (mwSize)nUt, mxREAL);
    double *out = mxGetPr(plhs[0]);
    for (uint32_t c = 0; c < nCell; c++)
        for (uint32_t u = 0; u < nUt; u++)
            out[c + u * nCell] = (double)buf[c * nUt + u];
}

/* ========================================================================== */
/*  SAVE_H5  — save channel data to HDF5 file                                */
/* ========================================================================== */
static void cmd_save_h5(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 3)
        mexErrMsgIdAndTxt("gpu3gppchan:sls:save_h5",
            "Usage: mex_sls_chan('save_h5', handle [, suffix])");

    SlsHandle *h = lookupHandle(prhs[1], "save_h5");

    std::string suffix;
    if (nrhs == 3 && mxIsChar(prhs[2])) {
        char *s = mxArrayToString(prhs[2]);
        suffix = s;
        mxFree(s);
    }

    try {
        h->chan->saveSlsChanToH5File(suffix);
        mexPrintf("SLS channel saved to H5 file (suffix='%s')\n", suffix.c_str());
    } catch (const std::exception& e) {
        mexErrMsgIdAndTxt("gpu3gppchan:sls:save_h5",
            "saveSlsChanToH5File failed: %s", e.what());
    }
}

/* ========================================================================== */
/*  DESTROY                                                                   */
/* ========================================================================== */
static void cmd_destroy(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 2)
        mexErrMsgIdAndTxt("gpu3gppchan:sls:destroy",
            "Usage: mex_sls_chan('destroy', handle)");

    uint64_t id = getHandleId(prhs[1]);
    auto it = g_handles.find(id);
    if (it == g_handles.end())
        mexErrMsgIdAndTxt("gpu3gppchan:sls:destroy",
            "Invalid handle %llu.", (unsigned long long)id);

    SlsHandle *h = it->second;
    if (!h->isCpuOnly) {
        gpu3gppchan::matlab::makeCudaContextCurrent(h->cudaContext);
    }
    destroyStatisChanModelFloat(h->chan);
    if (h->strm) (void)cuStreamDestroy(h->strm);
    gpu3gppchan::matlab::releaseCudaContext(h->cudaContext);
    delete h;
    g_handles.erase(it);
    mexPrintf("SLS channel destroyed (handle=%llu)\n", (unsigned long long)id);
}

/* ========================================================================== */
/*  ENTRY POINT                                                               */
/* ========================================================================== */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    try {
    if (nrhs < 1 || !mxIsChar(prhs[0]))
        mexErrMsgIdAndTxt("gpu3gppchan:sls:cmd",
            "First argument must be a command string.");

    char *cmdStr = mxArrayToString(prhs[0]);
    std::string cmd(cmdStr);
    mxFree(cmdStr);

    if      (cmd == "create")              cmd_create(nlhs, plhs, nrhs, prhs);
    else if (cmd == "run")                 cmd_run(nlhs, plhs, nrhs, prhs);
    else if (cmd == "dump_pl_sf")          cmd_dump_pl_sf(nlhs, plhs, nrhs, prhs);
    else if (cmd == "dump_pl_sf_ant_gain") cmd_dump_pl_sf_ant_gain(nlhs, plhs, nrhs, prhs);
    else if (cmd == "save_h5")             cmd_save_h5(nlhs, plhs, nrhs, prhs);
    else if (cmd == "destroy")             cmd_destroy(nlhs, plhs, nrhs, prhs);
    else if (cmd == "destroy_all")       { cleanupAll(); mexPrintf("All SLS channels destroyed.\n"); }
    else mexErrMsgIdAndTxt("gpu3gppchan:sls:cmd",
            "Unknown command '%s'. Use 'create', 'run', 'dump_pl_sf', "
            "'dump_pl_sf_ant_gain', 'save_h5', 'destroy', or 'destroy_all'.",
            cmd.c_str());
    } catch (const std::exception& e) {
        cleanupAll();
        mexErrMsgIdAndTxt("gpu3gppchan:sls:runtime", "%s", e.what());
    }
}
