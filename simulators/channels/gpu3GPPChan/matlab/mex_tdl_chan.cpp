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
 * @file mex_tdl_chan.cpp
 * @brief Persistent MATLAB MEX wrapper for GPU-accelerated TDL channel model
 *
 * Commands:
 *   h = mex_tdl_chan('create', nCell, nUe, nBsAnt, nUeAnt,
 *                    delayProfile, delaySpread, maxDopplerShift,
 *                    scSpacingHz, randSeed)
 *   [cir, info] = mex_tdl_chan('run', h, refTime)
 *   mex_tdl_chan('destroy', h)
 *   mex_tdl_chan('destroy_all')
 */

#include "mex.h"
#ifndef OCTAVE_MEX_FILE
#include "matrix.h"
#endif
#include "mex_cuda_context.hpp"
#include "tdl_chan.cuh"
#include <unordered_map>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>

struct TdlHandle {
    tdlChan<float, cuComplex> *chan = nullptr;
    tdlConfig_t cfg;
    CUstream strm = nullptr;
    gpu3gppchan::matlab::CudaContext cudaContext;

    uint32_t cirSize  = 0;
    uint32_t firNzLen = 0;
    uint32_t nBatch   = 0;
    uint32_t nLink    = 0;
    uint16_t nBsAnt   = 0;
    uint16_t nUeAnt   = 0;
    double   ttiLen   = 0.0;
};

struct TdlHandleDeleter {
    void operator()(TdlHandle* handle) const noexcept
    {
        if (handle == nullptr) {
            return;
        }
        delete handle->chan;
        if (handle->strm != nullptr) {
            (void)cuStreamDestroy(handle->strm);
        }
        gpu3gppchan::matlab::releaseCudaContext(handle->cudaContext);
        delete handle;
    }
};

static uint64_t g_nextId = 1;
static std::unordered_map<uint64_t, TdlHandle*> g_handles;

static void cleanupAll()
{
    for (auto &kv : g_handles) {
        TdlHandle *h = kv.second;
        gpu3gppchan::matlab::makeCudaContextCurrent(h->cudaContext);
        delete h->chan;
        if (h->strm) (void)cuStreamDestroy(h->strm);
        gpu3gppchan::matlab::releaseCudaContext(h->cudaContext);
        delete h;
    }
    g_handles.clear();
}

static void atExitCallback() { cleanupAll(); }

static inline double getScalar(const mxArray *a, const char *name)
{
    if (!mxIsNumeric(a) || mxIsComplex(a) || mxGetNumberOfElements(a) != 1)
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:input", "'%s' must be a real numeric scalar.", name);
    return mxGetScalar(a);
}

static uint16_t getUint16Scalar(const mxArray *a, const char *name)
{
    const double value = getScalar(a, name);
    if (!std::isfinite(value) || std::trunc(value) != value || value < 0.0 ||
        value > static_cast<double>(std::numeric_limits<uint16_t>::max())) {
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:input",
                          "'%s' must be an integer in the uint16 range [0, 65535].",
                          name);
    }
    return static_cast<uint16_t>(value);
}

static uint16_t getPositiveUint16Scalar(const mxArray *a, const char *name)
{
    const uint16_t value = getUint16Scalar(a, name);
    if (value == 0) {
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:input", "'%s' must be at least one.", name);
    }
    return value;
}

static float getPhysicalScalar(const mxArray* a, const char* name, bool allowZero)
{
    const double value = getScalar(a, name);
    if (!std::isfinite(value) || value < 0.0 || (!allowZero && value == 0.0) ||
        value > static_cast<double>(std::numeric_limits<float>::max())) {
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:input", "'%s' has an invalid value.", name);
    }
    return static_cast<float>(value);
}

static uint64_t getHandleId(const mxArray *a)
{
    constexpr double kMaxExactDoubleInteger = 9007199254740991.0;
    const double value = getScalar(a, "handle");
    if (!std::isfinite(value) || std::trunc(value) != value || value < 1.0 ||
        value > kMaxExactDoubleInteger) {
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:handle",
                          "'handle' must be a positive uint64 scalar.");
    }
    return static_cast<uint64_t>(value);
}

/* ========================================================================== */
/*  CREATE                                                                    */
/* ========================================================================== */
static void cmd_create(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 10 && nrhs != 11)
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:create",
            "Usage: h = mex_tdl_chan('create', nCell, nUe, nBsAnt, nUeAnt, "
            "delayProfile, delaySpread, maxDopplerShift, scSpacingHz, randSeed [, kFactorDb])");
    if (nlhs < 1)
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:create",
            "The create command requires one output handle.");

    uint16_t nCell  = getPositiveUint16Scalar(prhs[1], "nCell");
    uint16_t nUe    = getPositiveUint16Scalar(prhs[2], "nUe");
    uint16_t nBsAnt = getPositiveUint16Scalar(prhs[3], "nBsAnt");
    uint16_t nUeAnt = getPositiveUint16Scalar(prhs[4], "nUeAnt");

    if (!mxIsChar(prhs[5]))
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:profile",
            "delayProfile must be a character ('A'-'E').");
    char *profStr = mxArrayToString(prhs[5]);
    if (!profStr || std::strlen(profStr) != 1 || profStr[0] < 'A' || profStr[0] > 'E')
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:profile", "delayProfile must be one character from 'A' to 'E'.");
    char delayProfile = profStr[0];
    mxFree(profStr);

    float delaySpread     = getPhysicalScalar(prhs[6], "delaySpread", false);
    float maxDopplerShift = getPhysicalScalar(prhs[7], "maxDopplerShift", true);
    const double scSpacingHzInput = getScalar(prhs[8], "scSpacingHz");
    if (!std::isfinite(scSpacingHzInput) || scSpacingHzInput <= 0.0 ||
        scSpacingHzInput > static_cast<double>(std::numeric_limits<float>::max()) / 4096.0) {
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:input",
                          "'scSpacingHz' must be finite, positive, and avoid sample-rate overflow.");
    }
    float scSpacingHz = static_cast<float>(scSpacingHzInput);
    uint16_t randSeed     = getUint16Scalar(prhs[9], "randSeed");
    std::optional<float> kFactorDb{};
    if (nrhs == 11) {
        const double requestedK = getScalar(prhs[10], "kFactorDb");
        const double maxFloat = static_cast<double>(std::numeric_limits<float>::max());
        if (!std::isfinite(requestedK) || requestedK < -maxFloat || requestedK > maxFloat) {
            mexErrMsgIdAndTxt("gpu3gppchan:tdl:input",
                              "'kFactorDb' must be finite and within the signed float range.");
        }
        kFactorDb = static_cast<float>(requestedK);
    }

    std::unique_ptr<TdlHandle, TdlHandleDeleter> h{new TdlHandle};
    h->nBsAnt = nBsAnt;
    h->nUeAnt = nUeAnt;

    h->cfg.nCell           = nCell;
    h->cfg.nUe             = nUe;
    h->cfg.nBsAnt          = nBsAnt;
    h->cfg.nUeAnt          = nUeAnt;
    h->cfg.useSimplifiedPdp = false;
    h->cfg.sigLenPerAnt    = 0;
    h->cfg.delayProfile    = delayProfile;
    h->cfg.delaySpread     = delaySpread;
    h->cfg.kFactorDb       = kFactorDb;
    h->cfg.maxDopplerShift = maxDopplerShift;
    h->cfg.scSpacingHz     = scSpacingHz;
    h->cfg.f_samp          = 4096.0f * scSpacingHz;
    h->cfg.runMode         = 0;
    h->cfg.txSigIn         = nullptr;

    gpu3gppchan::matlab::acquireCudaContext(h->cudaContext);
    const CUresult streamCreateResult = cuStreamCreate(&h->strm, CU_STREAM_NON_BLOCKING);
    if (streamCreateResult != CUDA_SUCCESS) {
        const char* error = "unknown CUDA driver error";
        (void)cuGetErrorString(streamCreateResult, &error);
        h.reset();
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:init",
            "CUDA stream creation failed: %s", error);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    try {
        h->chan = new tdlChan<float, cuComplex>(&h->cfg, randSeed, h->strm);
    } catch (const std::exception& e) {
        h.reset();
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:init",
            "TDL channel init failed: %s", e.what());
    }

    h->cirSize = h->chan->getTimeChanSize();
    h->nLink   = (uint32_t)nCell * nUe;
    h->nBatch  = 1;
    uint32_t antBatchLink = h->nLink * h->nBatch * (uint32_t)nUeAnt * (uint32_t)nBsAnt;
    h->firNzLen = (antBatchLink > 0) ? h->cirSize / antBatchLink : 0;
    h->ttiLen   = 0.001 / (scSpacingHz / 15e3);

    try {
        h->chan->run(0.0f);
    } catch (const std::exception& e) {
        h.reset();
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:init",
            "TDL channel warm-up failed: %s", e.what());
    }
    const CUresult syncResult = cuStreamSynchronize(h->strm);
    if (syncResult != CUDA_SUCCESS) {
        const char* error = "unknown CUDA driver error";
        (void)cuGetErrorString(syncResult, &error);
        h.reset();
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:init",
            "CUDA stream synchronization failed during warm-up: %s", error);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double setupMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    static bool registeredExit = false;
    if (!registeredExit) {
        mexAtExit(atExitCallback);
        registeredExit = true;
    }

    uint64_t id = g_nextId++;
    TdlHandle* registeredHandle = h.get();
    const bool inserted = g_handles.emplace(id, registeredHandle).second;
    if (!inserted) {
        h.reset();
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:init",
                          "Handle ID collision during registration.");
    }
    h.release();

    plhs[0] = mxCreateDoubleScalar((double)id);

    mexPrintf("TDL channel created (handle=%llu): %dx%d %dT%dR profile=%c "
              "DS=%.0fns Doppler=%.1fHz | CIR: %u taps, %u samples/TTI (%.1fms)\n",
              (unsigned long long)id, nCell, nUe, nBsAnt, nUeAnt, delayProfile,
              delaySpread, maxDopplerShift, registeredHandle->firNzLen,
              registeredHandle->cirSize, setupMs);
}

/* ========================================================================== */
/*  RUN                                                                       */
/* ========================================================================== */
static void cmd_run(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 3)
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:run",
            "Usage: [cir, info] = mex_tdl_chan('run', handle, refTime)");

    uint64_t id = getHandleId(prhs[1]);
    auto it = g_handles.find(id);
    if (it == g_handles.end())
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:run",
            "Invalid handle %llu.", (unsigned long long)id);

    TdlHandle *h = it->second;
    gpu3gppchan::matlab::makeCudaContextCurrent(h->cudaContext);
    const double refTime = mxGetScalar(prhs[2]);

    auto t0 = std::chrono::high_resolution_clock::now();
    try {
        h->chan->run(refTime);
    } catch (const std::exception& e) {
        delete h->chan;
        if (h->strm) {
            (void)cuStreamDestroy(h->strm);
        }
        gpu3gppchan::matlab::releaseCudaContext(h->cudaContext);
        delete h;
        g_handles.erase(it);
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:run",
            "TDL channel run failed: %s", e.what());
    }
    const CUresult syncResult = cuStreamSynchronize(h->strm);
    if (syncResult != CUDA_SUCCESS) {
        const char* error = "unknown CUDA driver error";
        (void)cuGetErrorString(syncResult, &error);
        delete h->chan;
        (void)cuStreamDestroy(h->strm);
        gpu3gppchan::matlab::releaseCudaContext(h->cudaContext);
        delete h;
        g_handles.erase(it);
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:run",
            "CUDA stream synchronization failed: %s", error);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double runMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    /* CIR output: 5-D complex double cir(tap, bsAnt, ueAnt, batch, link) */
    if (nlhs >= 1) {
        const size_t outputSize = static_cast<size_t>(h->firNzLen) * h->nBsAnt *
                                  h->nUeAnt * h->nBatch * h->nLink;
        if (outputSize != h->cirSize) {
            mexErrMsgIdAndTxt("gpu3gppchan:tdl:run",
                              "Channel CIR size is incompatible with its output dimensions.");
        }
        mwSize dims[5] = {(mwSize)h->firNzLen, (mwSize)h->nBsAnt, (mwSize)h->nUeAnt,
                          (mwSize)h->nBatch,   (mwSize)h->nLink};
        plhs[0] = mxCreateNumericArray(5, dims, mxDOUBLE_CLASS, mxCOMPLEX);

        std::vector<cuComplex> hostBuf(h->cirSize);
        GPU3GPPCHAN_MEX_CUDA_CHECK(cuMemcpyDtoH(
            hostBuf.data(),
            reinterpret_cast<CUdeviceptr>(h->chan->getTimeChan()),
            sizeof(cuComplex) * h->cirSize));

#if MX_HAS_INTERLEAVED_COMPLEX
        mxComplexDouble *out = mxGetComplexDoubles(plhs[0]);
        for (size_t i = 0; i < outputSize; i++) {
            out[i].real = (double)hostBuf[i].x;
            out[i].imag = (double)hostBuf[i].y;
        }
#else
        double *outRe = mxGetPr(plhs[0]);
        double *outIm = mxGetPi(plhs[0]);
        for (size_t i = 0; i < outputSize; i++) {
            outRe[i] = (double)hostBuf[i].x;
            outIm[i] = (double)hostBuf[i].y;
        }
#endif
    }

    if (nlhs >= 2) {
        const char *fields[] = {
            "nLink", "nBatch", "nBsAnt", "nUeAnt",
            "firNzLen", "cirSize", "runMs", "ttiLenSec"
        };
        plhs[1] = mxCreateStructMatrix(1, 1, 8, fields);
        mxSetField(plhs[1], 0, "nLink",     mxCreateDoubleScalar((double)h->nLink));
        mxSetField(plhs[1], 0, "nBatch",    mxCreateDoubleScalar((double)h->nBatch));
        mxSetField(plhs[1], 0, "nBsAnt",    mxCreateDoubleScalar((double)h->nBsAnt));
        mxSetField(plhs[1], 0, "nUeAnt",    mxCreateDoubleScalar((double)h->nUeAnt));
        mxSetField(plhs[1], 0, "firNzLen",  mxCreateDoubleScalar((double)h->firNzLen));
        mxSetField(plhs[1], 0, "cirSize",   mxCreateDoubleScalar((double)h->cirSize));
        mxSetField(plhs[1], 0, "runMs",     mxCreateDoubleScalar(runMs));
        mxSetField(plhs[1], 0, "ttiLenSec", mxCreateDoubleScalar((double)h->ttiLen));
    }
}

/* ========================================================================== */
/*  SAVE_H5                                                                   */
/* ========================================================================== */
static void cmd_save_h5(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 3)
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:save_h5",
            "Usage: mex_tdl_chan('save_h5', handle [, suffix])");

    uint64_t id = getHandleId(prhs[1]);
    auto it = g_handles.find(id);
    if (it == g_handles.end())
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:save_h5",
            "Invalid handle %llu.", (unsigned long long)id);

    TdlHandle *h = it->second;
    gpu3gppchan::matlab::makeCudaContextCurrent(h->cudaContext);
    std::string suffix;
    if (nrhs == 3 && mxIsChar(prhs[2])) {
        char *s = mxArrayToString(prhs[2]);
        suffix = s;
        mxFree(s);
    }

    try {
        h->chan->saveTdlChanToH5File(suffix);
        mexPrintf("TDL channel saved to H5 file (suffix='%s')\n", suffix.c_str());
    } catch (const std::exception& e) {
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:save_h5",
            "saveTdlChanToH5File failed: %s", e.what());
    }
}

/* ========================================================================== */
/*  DESTROY                                                                   */
/* ========================================================================== */
static void cmd_destroy(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 2)
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:destroy",
            "Usage: mex_tdl_chan('destroy', handle)");

    uint64_t id = getHandleId(prhs[1]);
    auto it = g_handles.find(id);
    if (it == g_handles.end())
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:destroy",
            "Invalid handle %llu.", (unsigned long long)id);

    TdlHandle *h = it->second;
    gpu3gppchan::matlab::makeCudaContextCurrent(h->cudaContext);
    delete h->chan;
    if (h->strm) (void)cuStreamDestroy(h->strm);
    gpu3gppchan::matlab::releaseCudaContext(h->cudaContext);
    delete h;
    g_handles.erase(it);

    mexPrintf("TDL channel destroyed (handle=%llu)\n", (unsigned long long)id);
}

/* ========================================================================== */
/*  ENTRY POINT                                                               */
/* ========================================================================== */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    try {
    if (nrhs < 1 || !mxIsChar(prhs[0]))
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:cmd",
            "First argument must be a command: 'create', 'run', 'destroy', or 'destroy_all'.");

    char *cmdStr = mxArrayToString(prhs[0]);
    std::string cmd(cmdStr);
    mxFree(cmdStr);

    if      (cmd == "create")      cmd_create(nlhs, plhs, nrhs, prhs);
    else if (cmd == "run")         cmd_run(nlhs, plhs, nrhs, prhs);
    else if (cmd == "save_h5")     cmd_save_h5(nlhs, plhs, nrhs, prhs);
    else if (cmd == "destroy")     cmd_destroy(nlhs, plhs, nrhs, prhs);
    else if (cmd == "destroy_all") { cleanupAll(); mexPrintf("All TDL channels destroyed.\n"); }
    else mexErrMsgIdAndTxt("gpu3gppchan:tdl:cmd",
            "Unknown command '%s'. Use 'create', 'run', 'save_h5', 'destroy', or 'destroy_all'.",
            cmd.c_str());
    } catch (const std::exception& e) {
        cleanupAll();
        mexErrMsgIdAndTxt("gpu3gppchan:tdl:runtime", "%s", e.what());
    }
}
