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

// Regression test for the fast-fading channel cache (fastFadingBaseChan::genChanProcSig).
// run() may reuse the cached channel only if it was generated successfully for the same
// timestamp and random realization. reset() and a failed generation must invalidate it.

#include "cdl_chan.cuh"
#include "tdl_chan.cuh"
#include "gpu3gppchanCommon.h"

#include <cuda.h>

#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

// Test-only access to the launch geometry. A zero-width grid makes the real
// driver's cuLaunchKernel reject the production launch on Linux and Windows.
// Restore the link count even when run() throws, so recovery uses valid inputs.
template <typename Chan>
class LaunchFailureChan final : public Chan
{
public:
    using Chan::Chan;

    void runWithInvalidGrid(float refTime0)
    {
        const uint32_t numLinks = this->m_nLink;
        this->m_nLink = 0;
        try
        {
            this->run(refTime0);
        }
        catch (...)
        {
            this->m_nLink = numLinks;
            throw;
        }
        this->m_nLink = numLinks;
    }
};

constexpr uint16_t kRandSeed = 0;
int g_numFail = 0;

void check(bool cond, const char * caseName, const char * msg)
{
    printf("[%s] %s: %s\n", cond ? "PASS" : "FAIL", caseName, msg);
    if (!cond)
    {
        ++g_numFail;
    }
}

template <typename Chan>
std::vector<cuComplex> copyTimeChan(Chan & chan, cudaStream_t strm)
{
    std::vector<cuComplex> h(chan.getTimeChanSize());
    CHECK_CUDAERROR(cudaStreamSynchronize(strm));
    CHECK_CUDAERROR(cudaMemcpy(h.data(), chan.getTimeChan(), sizeof(cuComplex) * h.size(), cudaMemcpyDeviceToHost));
    return h;
}

template <typename Chan>
std::vector<cuComplex> copyFreqChanPrbg(Chan & chan, cudaStream_t strm)
{
    std::vector<cuComplex> h(chan.getFreqChanPrbgSize());
    CHECK_CUDAERROR(cudaStreamSynchronize(strm));
    CHECK_CUDAERROR(cudaMemcpy(h.data(), chan.getFreqChanPrbg(), sizeof(cuComplex) * h.size(), cudaMemcpyDeviceToHost));
    return h;
}

template <typename Chan>
std::vector<cuComplex> copyFreqChanSc(Chan & chan, uint32_t numLinks, cudaStream_t strm)
{
    const size_t sizePerLink = chan.getFreqChanScPerLinkSize();
    std::vector<cuComplex> h(numLinks * sizePerLink);
    CHECK_CUDAERROR(cudaStreamSynchronize(strm));
    cuComplex ** buffers = chan.getFreqChanScHostArray();
    for (uint32_t link = 0; link < numLinks; ++link)
    {
        CHECK_CUDAERROR(cudaMemcpy(h.data() + link * sizePerLink, buffers[link],
                                  sizeof(cuComplex) * sizePerLink, cudaMemcpyDeviceToHost));
    }
    return h;
}

bool equal(const std::vector<cuComplex> & a, const std::vector<cuComplex> & b)
{
    if (a.size() != b.size())
    {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i)
    {
        if (a[i].x != b[i].x || a[i].y != b[i].y)
        {
            return false;
        }
    }
    return true;
}

bool anyNonZero(const std::vector<cuComplex> & a)
{
    for (const auto & v : a)
    {
        if (v.x != 0.0f || v.y != 0.0f)
        {
            return true;
        }
    }
    return false;
}

// Fill the output buffers with a sentinel so stale contents cannot match a fresh result by chance.
template <typename Chan>
void poisonChan(Chan & chan, uint8_t runMode, uint32_t numLinks)
{
    CHECK_CUDAERROR(cudaMemset(chan.getTimeChan(), 0x7f, sizeof(cuComplex) * chan.getTimeChanSize()));
    if (runMode > 0)
    {
        CHECK_CUDAERROR(cudaMemset(chan.getFreqChanPrbg(), 0x7f, sizeof(cuComplex) * chan.getFreqChanPrbgSize()));
    }
    if (runMode == 2)
    {
        cuComplex ** buffers = chan.getFreqChanScHostArray();
        for (uint32_t link = 0; link < numLinks; ++link)
        {
            CHECK_CUDAERROR(cudaMemset(buffers[link], 0x7f, sizeof(cuComplex) * chan.getFreqChanScPerLinkSize()));
        }
    }
    CHECK_CUDAERROR(cudaDeviceSynchronize());
}

template <typename Chan, typename Cfg>
void runCases(const char * model, Cfg & cfg, cudaStream_t strm)
{
    const uint8_t runMode = cfg.runMode;
    const uint32_t numLinks = static_cast<uint32_t>(cfg.nCell) * cfg.nUe;
    char name[64];
    snprintf(name, sizeof(name), "%s runMode%u", model, runMode);

    auto snapshot = [&](Chan & chan) {
        std::vector<cuComplex> h = copyTimeChan(chan, strm);
        if (runMode > 0)
        {
            std::vector<cuComplex> f = copyFreqChanPrbg(chan, strm);
            h.insert(h.end(), f.begin(), f.end());
        }
        if (runMode == 2)
        {
            std::vector<cuComplex> f = copyFreqChanSc(chan, numLinks, strm);
            h.insert(h.end(), f.begin(), f.end());
        }
        return h;
    };

    // Reference: construct, reset(), run(0). Same seed gives the same second realization.
    std::vector<cuComplex> hRef;
    {
        Chan ref(&cfg, kRandSeed, strm);
        ref.reset();
        ref.run(0.0f);
        hRef = snapshot(ref);
        if (runMode == 2)
        {
            check(anyNonZero(copyFreqChanSc(ref, numLinks, strm)), name, "reference subcarrier channel is non-zero");
        }
    }
    check(anyNonZero(hRef), name, "reference channel is non-zero");

    // 1. Repeated run(t) without reset() reuses the cached channel.
    {
        Chan chan(&cfg, kRandSeed, strm);
        chan.run(0.0f);
        std::vector<cuComplex> h0 = snapshot(chan);
        chan.run(0.0f);
        check(equal(h0, snapshot(chan)), name, "run(t), run(t) returns the same channel");
        check(!equal(h0, hRef), name, "first realization differs from post-reset realization");

        // 2. Successful run(t), reset(), run(t) regenerates for the new realization.
        poisonChan(chan, runMode, numLinks);
        chan.reset();
        chan.run(0.0f);
        check(equal(snapshot(chan), hRef), name, "run(t), reset(), run(t) regenerates the channel");
    }

    // 3. Failed run(t), reset(), run(t) regenerates instead of returning the failed buffer.
    {
        LaunchFailureChan<Chan> chan(&cfg, kRandSeed, strm);
        poisonChan(chan, runMode, numLinks);
        bool threw = false;
        try
        {
            chan.runWithInvalidGrid(0.0f);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check(threw, name, "invalid launch grid throws");
        chan.reset();
        chan.run(0.0f);
        check(equal(snapshot(chan), hRef), name, "failed run(t), reset(), run(t) regenerates the channel");
    }

    // 4. Failed run(t), then direct retry run(t) without reset() regenerates.
    {
        Chan good(&cfg, kRandSeed, strm);
        good.run(0.0f);
        std::vector<cuComplex> hGood = snapshot(good);

        LaunchFailureChan<Chan> chan(&cfg, kRandSeed, strm);
        poisonChan(chan, runMode, numLinks);
        bool threw = false;
        try
        {
            chan.runWithInvalidGrid(0.0f);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check(threw, name, "invalid launch grid throws before direct retry");
        chan.run(0.0f);
        check(equal(snapshot(chan), hGood), name, "failed run(t), run(t) regenerates the channel");
    }
}

} // namespace

int main()
{
    cudaStream_t strm;
    CHECK_CUDAERROR(cudaStreamCreate(&strm));

    for (uint8_t runMode : {0, 1, 2})
    {
        cdlConfig_t cdlCfg;
        cdlCfg.bsAntSize = {1, 1, 1, 1, 1};
        cdlCfg.ueAntSize = {1, 1, 1, 1, 1};
        cdlCfg.sigLenPerAnt = 0;
        cdlCfg.txSigIn = nullptr;
        cdlCfg.runMode = runMode;
        runCases<cdlChan<float, cuComplex>>("CDL", cdlCfg, strm);

        tdlConfig_t tdlCfg;
        tdlCfg.nBsAnt = 1;
        tdlCfg.nUeAnt = 1;
        tdlCfg.sigLenPerAnt = 0;
        tdlCfg.txSigIn = nullptr;
        tdlCfg.runMode = runMode;
        runCases<tdlChan<float, cuComplex>>("TDL", tdlCfg, strm);
    }

    CHECK_CUDAERROR(cudaStreamDestroy(strm));
    printf("%s: %d failure(s)\n", g_numFail == 0 ? "ALL PASSED" : "FAILED", g_numFail);
    return g_numFail == 0 ? 0 : 1;
}
