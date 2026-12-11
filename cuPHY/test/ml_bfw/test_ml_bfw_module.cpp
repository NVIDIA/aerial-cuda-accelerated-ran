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

#include "bfw_module.hpp"
#include "tensor_desc.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

namespace
{

template<class Interface>
class FakeBfwModule : public Interface
{
public:
    explicit FakeBfwModule(const char* moduleName) : moduleName_(moduleName) {}

    cuphyStatus_t setup(const BfwModuleSetup& parameters) noexcept override
    {
        ++setupCalls;
        lastProcMode = parameters.proc_mode_bmsk;
        lastSetup = parameters;
        if(callClock != nullptr)
        {
            setupOrder = ++*callClock;
        }
        return setupStatus;
    }

    cuphyStatus_t enqueue(CUstream stream) noexcept override
    {
        ++enqueueCalls;
        lastStream = stream;
        if(callClock != nullptr)
        {
            enqueueOrder = ++*callClock;
        }
        return enqueueStatus;
    }

    uint32_t activeEntries() const noexcept override { return entries; }
    const char* name() const noexcept override { return moduleName_; }
    const char* lastError() const noexcept override { return "fake error"; }

    cuphyStatus_t setupStatus{CUPHY_STATUS_SUCCESS};
    cuphyStatus_t enqueueStatus{CUPHY_STATUS_SUCCESS};
    uint64_t lastProcMode{};
    uint32_t entries{};
    int setupCalls{};
    int enqueueCalls{};
    BfwModuleSetup lastSetup{};
    CUstream lastStream{};
    int* callClock{};
    int setupOrder{};
    int enqueueOrder{};

private:
    const char* moduleName_;
};

class FakeMlBfwModule final : public FakeBfwModule<IMlBfwModule>
{
public:
    FakeMlBfwModule() : FakeBfwModule("ML-based") {}

    [[nodiscard]] cuphy::bfw::RzfFallbackReason
    canServe(const BfwModuleSetup& parameters) const noexcept override
    {
        ++capabilityCalls;
        capabilitySetup = parameters;
        uint32_t requestedEntries{};
        for(uint16_t index = 0; index < parameters.group_count; ++index)
        {
            if(parameters.groups[index].nBfUes == 0)
            {
                return cuphy::bfw::RzfFallbackReason::topologyNotSupported;
            }
            if(parameters.groups[index].coefBufIdx >= parameters.group_count)
            {
                return cuphy::bfw::RzfFallbackReason::invalidInput;
            }
            requestedEntries += parameters.groups[index].nPrbGrp;
        }
        if(requestedEntries > capacity)
        {
            return cuphy::bfw::RzfFallbackReason::batchCapacityExceeded;
        }
        return capabilityReason;
    }

    cuphy::bfw::RzfFallbackReason capabilityReason{cuphy::bfw::RzfFallbackReason::none};
    uint32_t capacity{std::numeric_limits<uint32_t>::max()};
    mutable int capabilityCalls{};
    mutable BfwModuleSetup capabilitySetup{};
};

class FakeRzfBfwModule final : public FakeBfwModule<IBfwModule>
{
public:
    FakeRzfBfwModule() : FakeBfwModule("rZF") {}
};

template<class Module>
concept HasCapabilityQuery = requires(const Module& module, const BfwModuleSetup& setup)
{
    module.canServe(setup);
};

static_assert(HasCapabilityQuery<IMlBfwModule>);
static_assert(!HasCapabilityQuery<IBfwModule>);
static_assert(!HasCapabilityQuery<FakeRzfBfwModule>);

struct Fixture final
{
    explicit Fixture(const BfwInputLimits limits = {.max_groups = 2, .max_total_layers = 64})
    {
        auto ml = std::make_unique<FakeMlBfwModule>();
        auto rzfModule = std::make_unique<FakeRzfBfwModule>();
        mlBased = ml.get();
        rzf = rzfModule.get();
        module = createMlBasedBfwWithRzfFallback(
            std::move(ml), std::move(rzfModule),
            limits);

        group.nBfUes = 2;
        group.nBfLayers = 2;
        group.nRxAnt = 64;
        group.nPrbGrp = 137;
        group.pBfLayerPrm = layers.data();
        group.bfwPrbGrpSize = 2;
        group.pUeSnrDb = snr.data();
        setup.group_count = 1;
        setup.groups = &group;
        setup.channel_estimates = &channel;
        setup.channel_estimate_count = 1;
        setup.output_buffers = outputs.data();
        // Opaque stream identity for fake children; no CUDA API uses this token.
        setup.stream = reinterpret_cast<CUstream>(&outputStorage);
        constexpr std::array<int, 3> dimensions{137, 64, 2};
        if(!descriptorStorage.set(CUPHY_C_16F, static_cast<int>(dimensions.size()),
                                  dimensions.data(), nullptr))
        {
            throw std::runtime_error("failed to create host SRS tensor descriptor");
        }
        channel.tChEstBuffer.desc = &descriptorStorage;
        channel.tChEstBuffer.pAddr = &outputStorage;
        channel.srsPrbGrpSize = 2;
        outputs.fill(&outputStorage);
    }

    FakeMlBfwModule* mlBased{};
    FakeRzfBfwModule* rzf{};
    std::unique_ptr<IBfwModule> module;
    std::array<float, 2> snr{20.0F, 20.0F};
    std::array<cuphyBfwLayerPrm_t, 64> layers{};
    cuphySrsChEstBuffInfo_t channel{};
    std::array<uint8_t*, 2> outputs{};
    tensor_desc descriptorStorage;
    uint8_t outputStorage{};
    cuphyBfwUeGrpPrm_t group{};
    BfwModuleSetup setup{};
};

void expect(bool condition, const char* message, int& failures)
{
    if(!condition)
    {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

} // namespace

int main()
{
    int failures = 0;

    {
        using Reason = cuphy::bfw::RzfFallbackReason;
        Fixture fixture;
        for(const auto size : {uint16_t{1}, uint16_t{2}, uint16_t{4}})
        {
            fixture.channel.srsPrbGrpSize = size;
#ifdef CUPHY_ENABLE_FLEXIBLE_BFW_PRB_GRPS
            const auto expected = size == 4 ? Reason::srsPrgMappingNotQualified : Reason::none;
#else
            const auto expected = Reason::none;
#endif
            expect(cuphy::bfw::classifySrsPrgMapping(fixture.group, fixture.channel) == expected,
                   "SRS PRG mapping qualification disagrees with the ML setup contract", failures);
        }
        fixture.channel.srsPrbGrpSize = 2;
        fixture.channel.startPrbGrp = 1;
        expect(cuphy::bfw::classifySrsPrgMapping(fixture.group, fixture.channel) == Reason::invalidInput,
               "an SRS origin beyond the BFW origin must not fall back", failures);
        fixture.group.startPrb = 2;
        fixture.group.startPrbGrp = 1;
        expect(cuphy::bfw::classifySrsPrgMapping(fixture.group, fixture.channel) == Reason::none,
               "equal SRS and BFW origins must remain supported", failures);
        fixture.group.startPrb = 0;
        fixture.group.startPrbGrp = 0;
#ifdef CUPHY_ENABLE_FLEXIBLE_BFW_PRB_GRPS
        // An invalid origin takes precedence over the ML-only ratio limit.
        fixture.channel.srsPrbGrpSize = 4;
        expect(cuphy::bfw::classifySrsPrgMapping(fixture.group, fixture.channel) == Reason::invalidInput,
               "an unsupported ratio must not hide an invalid SRS origin", failures);
        fixture.channel.srsPrbGrpSize = 0;
        expect(cuphy::bfw::classifySrsPrgMapping(fixture.group, fixture.channel) == Reason::invalidInput,
               "zero SRS PRG size must not fall back", failures);
#endif
    }

    {
        Fixture fixture;
        expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_INVALID_ARGUMENT,
               "enqueue before setup must fail", failures);
        expect(fixture.mlBased->enqueueCalls == 0 && fixture.rzf->enqueueCalls == 0,
               "enqueue before setup must not call either child", failures);
    }

    {
        Fixture fixture;
        fixture.setup.group_count = 0;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS
                   && fixture.rzf->lastSetup.group_count == 0
                   && fixture.mlBased->capabilityCalls == 0,
               "an empty descriptor list must retain the legacy empty rZF setup", failures);
    }

    {
        Fixture fixture;
        expect(fixture.mlBased->canServe(fixture.setup) == cuphy::bfw::RzfFallbackReason::none,
               "capability query must report a supported invocation", failures);
        expect(fixture.mlBased->setupCalls == 0 && fixture.rzf->setupCalls == 0,
               "capability query must not bind either child", failures);
        fixture.setup.proc_mode_bmsk = BFW_PROC_MODE_WITH_GRAPH;
        fixture.mlBased->entries = 17;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "finite SNR must select ML setup", failures);
        expect(fixture.mlBased->setupCalls == 1 && fixture.rzf->setupCalls == 0,
               "finite SNR selected the wrong child", failures);
        expect(fixture.mlBased->lastProcMode == BFW_PROC_MODE_WITH_GRAPH,
               "graph processing mode was not forwarded", failures);
        expect(fixture.module->activeEntries() == 17,
               "active entry count was not forwarded", failures);
        expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_SUCCESS,
               "ML enqueue failed", failures);
        expect(fixture.mlBased->enqueueCalls == 1 && fixture.rzf->enqueueCalls == 0,
               "ML enqueue used the wrong child", failures);
    }

    {
        Fixture fixture;
        fixture.group.pUeSnrDb = nullptr;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "missing SNR must select rZF setup", failures);
        expect(fixture.mlBased->setupCalls == 0 && fixture.rzf->setupCalls == 1,
               "missing SNR did not route the complete invocation to rZF", failures);
        expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_SUCCESS,
               "rZF enqueue failed", failures);
        expect(fixture.mlBased->enqueueCalls == 0 && fixture.rzf->enqueueCalls == 1,
               "rZF enqueue used the wrong child", failures);
    }

    // FAPI can publish a non-null SNR buffer with an absent/non-finite target.
    // Exercise it with both narrow and wide PRGs.
    for(const float snrDb : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()})
    {
        for(const uint16_t prgSize : {uint16_t{2}, uint16_t{270}})
        {
            Fixture fixture;
            fixture.snr[0] = snrDb;
            fixture.group.bfwPrbGrpSize = prgSize;
            expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
                   "non-finite SNR in an allocated buffer must retain rZF fallback", failures);
            expect(fixture.mlBased->setupCalls == 0 && fixture.rzf->setupCalls == 1,
                   "non-finite SNR must not reach ML setup", failures);
        }
    }

    // A single wide PRG is still one model sample. PRG width must not force
    // fallback in either execution mode when the SRS mapping is qualified.
    for(const auto procMode : {uint64_t{0}, uint64_t{BFW_PROC_MODE_WITH_GRAPH}})
    {
        for(const uint16_t prgSize : {uint16_t{1}, uint16_t{2}, uint16_t{4},
                                     uint16_t{253}, uint16_t{265}, uint16_t{270}, uint16_t{273}})
        {
            Fixture fixture;
            fixture.group.nPrbGrp = 1;
            fixture.group.bfwPrbGrpSize = prgSize;
            fixture.channel.srsPrbGrpSize = prgSize == 1 ? 1 : 2;
            fixture.setup.proc_mode_bmsk = procMode;
            expect(cuphy::bfw::classifySrsPrgMapping(fixture.group, fixture.channel)
                       == cuphy::bfw::RzfFallbackReason::none,
                   "single-PRG SRS mapping must remain qualified", failures);
            expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
                   "a single PRG with qualified SRS mapping must select ML", failures);
            expect(fixture.mlBased->setupCalls == 1 && fixture.rzf->setupCalls == 0,
                   "positive PRG width must not force rZF fallback", failures);
            expect(fixture.mlBased->lastProcMode == procMode,
                   "single-PRG processing mode was not forwarded", failures);
            expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_SUCCESS,
                   "single-PRG ML enqueue failed", failures);
            expect(fixture.mlBased->enqueueCalls == 1 && fixture.rzf->enqueueCalls == 0,
                   "single-PRG work must enqueue only ML", failures);
        }
    }

#ifdef CUPHY_ENABLE_FLEXIBLE_BFW_PRB_GRPS
    {
        Fixture fixture;
        fixture.group.nPrbGrp = 1;
        for(const uint16_t prgSize : {uint16_t{0}, uint16_t{1}})
        {
            fixture.group.bfwPrbGrpSize = prgSize;
            expect(cuphy::bfw::classifySrsPrgMapping(fixture.group, fixture.channel)
                       == cuphy::bfw::RzfFallbackReason::srsPrgMappingNotQualified,
                   "a BFW PRG narrower than the SRS PRG must remain unqualified", failures);
        }
    }
#endif

    {
        Fixture fixture;
        fixture.group.nBfUes = 0;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "missing ML-only UE metadata must fall back to legacy rZF", failures);
        expect(fixture.mlBased->setupCalls == 0 && fixture.rzf->setupCalls == 1,
               "rZF fallback must not require UE-count metadata", failures);
        expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_SUCCESS,
               "missing UE metadata fallback enqueue failed", failures);
        expect(fixture.rzf->enqueueCalls == 1 && fixture.mlBased->enqueueCalls == 0,
               "missing UE metadata must enqueue only rZF", failures);
    }

    // Shared inputs remain mandatory even when the policy selects rZF without
    // querying ML capability (missing SNR), or ML reports a qualification limit.
    for(const bool missingSnr : {false, true})
    {
        for(int invalidCase = 0; invalidCase < 13; ++invalidCase)
        {
            Fixture fixture;
            fixture.mlBased->capabilityReason = cuphy::bfw::RzfFallbackReason::batchCapacityExceeded;
            if(missingSnr)
            {
                fixture.group.pUeSnrDb = nullptr;
            }
            switch(invalidCase)
            {
            case 0: fixture.setup.groups = nullptr; break;
            case 1: fixture.setup.channel_estimates = nullptr; break;
            case 2: fixture.setup.channel_estimate_count = 0; break;
            case 3: fixture.setup.output_buffers = nullptr; break;
            case 4: fixture.group.pBfLayerPrm = nullptr; break;
            case 5: fixture.outputs[0] = nullptr; break;
            case 6: fixture.group.coefBufIdx = 1; break;
            case 7: fixture.layers[0].chEstInfoBufIdx = 1; break;
            case 8: fixture.channel.tChEstBuffer.desc = nullptr; break;
            case 9: fixture.channel.tChEstBuffer.pAddr = nullptr; break;
            case 10: fixture.group.nPrbGrp = 0; break;
            case 11: fixture.descriptorStorage = tensor_desc{}; break;
            case 12: fixture.channel.startPrbGrp = 1; break;
            }
            expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INVALID_ARGUMENT,
                   "missing shared descriptors must not fall back to rZF", failures);
            expect(fixture.mlBased->setupCalls == 0 && fixture.rzf->setupCalls == 0,
                   "invalid shared input must not reach either child setup", failures);
        }
    }

#ifdef CUPHY_ENABLE_FLEXIBLE_BFW_PRB_GRPS
    // Reject zero SRS PRG size before ML qualification or rZF fallback, including
    // a malformed channel referenced only by a later layer.
    for(const auto bfwPrgSize : {2U, 4U})
    {
        for(const bool missingSnr : {false, true})
        {
            for(const bool laterChannel : {false, true})
            {
                Fixture fixture;
                std::array<cuphySrsChEstBuffInfo_t, 2> channels{fixture.channel, fixture.channel};
                fixture.group.bfwPrbGrpSize = static_cast<uint16_t>(bfwPrgSize);
                if(missingSnr)
                {
                    fixture.group.pUeSnrDb = nullptr;
                }
                fixture.layers[1].chEstInfoBufIdx = 1;
                channels[laterChannel ? 1 : 0].srsPrbGrpSize = 0;
                fixture.setup.channel_estimates = channels.data();
                fixture.setup.channel_estimate_count = static_cast<uint32_t>(channels.size());
                expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INVALID_ARGUMENT,
                       "zero SRS PRG size must reject the complete invocation", failures);
                expect(fixture.mlBased->setupCalls == 0 && fixture.rzf->setupCalls == 0,
                       "zero SRS PRG size must not reach either child setup", failures);
                expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_INVALID_ARGUMENT,
                       "zero SRS PRG size must leave no runnable child", failures);
                expect(fixture.mlBased->enqueueCalls == 0 && fixture.rzf->enqueueCalls == 0,
                       "zero SRS PRG size must not launch either child", failures);
            }
        }
    }

    for(const auto srsPrgSize : {1U, 2U})
    {
        for(const auto bfwPrgSize : {2U, 4U})
        {
            Fixture fixture;
            fixture.channel.srsPrbGrpSize = static_cast<uint16_t>(srsPrgSize);
            fixture.group.bfwPrbGrpSize = static_cast<uint16_t>(bfwPrgSize);
            expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
                   "nonzero SRS PRG sizes must retain successful routing", failures);
            expect(fixture.mlBased->setupCalls == 1 && fixture.rzf->setupCalls == 0,
                   "qualified SRS PRG sizes must select ML regardless of BFW PRG width", failures);
        }
    }

    {
        Fixture fixture;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "initial ML setup failed unexpectedly", failures);
        fixture.group.bfwPrbGrpSize = 4;
        fixture.channel.srsPrbGrpSize = 0;
        fixture.group.pUeSnrDb = nullptr;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INVALID_ARGUMENT,
               "zero SRS PRG size must invalidate an earlier successful setup", failures);
        expect(fixture.mlBased->setupCalls == 1 && fixture.rzf->setupCalls == 0,
               "malformed fallback must not reach a child setup", failures);
        expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_INVALID_ARGUMENT,
               "malformed fallback must not replay an earlier successful slot", failures);
        expect(fixture.mlBased->enqueueCalls == 0 && fixture.rzf->enqueueCalls == 0,
               "malformed fallback must not enqueue either child", failures);
        fixture.channel.srsPrbGrpSize = 2;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "a later valid slot must recover normal rZF fallback", failures);
        expect(fixture.mlBased->setupCalls == 1 && fixture.rzf->setupCalls == 1,
               "a later valid fallback must select only rZF", failures);
    }
#endif

    // Advertised counts must be rejected before visiting backing arrays. These
    // arrays deliberately contain fewer entries than the malformed counts; ASan
    // catches a regression in the metadata-before-descriptor ordering.
    for(const bool missingSnr : {false, true})
    {
        for(int overflowCase = 0; overflowCase < 3; ++overflowCase)
        {
            Fixture fixture{BfwInputLimits{.max_groups = 2, .max_total_layers = 32}};
            std::array<cuphyBfwLayerPrm_t, 32> boundedLayers{};
            std::array<cuphyBfwUeGrpPrm_t, 2> groups{fixture.group, fixture.group};
            fixture.group.nBfUes = 0; // Unsupported ML topology must not bypass bounds.
            fixture.mlBased->capabilityReason = cuphy::bfw::RzfFallbackReason::topologyNotSupported;
            if(missingSnr)
            {
                fixture.group.pUeSnrDb = nullptr;
            }
            if(overflowCase == 0)
            {
                fixture.setup.group_count = 3; // Backed by only fixture.group.
            }
            else if(overflowCase == 1)
            {
                fixture.group.pBfLayerPrm = boundedLayers.data();
                fixture.group.nBfLayers = 33; // One past the configured 32 layers.
            }
            else
            {
                groups.fill(fixture.group);
                groups[0].nBfLayers = 16;
                groups[1].nBfLayers = 17; // Individually in range, aggregate exceeds 32.
                groups[0].pBfLayerPrm = boundedLayers.data();
                groups[1].pBfLayerPrm = boundedLayers.data() + 16;
                fixture.setup.groups = groups.data();
                fixture.setup.group_count = 2;
            }
            expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INVALID_ARGUMENT,
                   "shared static overflow must fail before descriptor traversal", failures);
            expect(fixture.mlBased->setupCalls == 0 && fixture.rzf->setupCalls == 0,
                   "shared static overflow must not reach a child setup", failures);
            expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_INVALID_ARGUMENT,
                   "shared static overflow must leave no runnable child", failures);
        }
    }

    {
        Fixture fixture;
        fixture.mlBased->setupStatus = CUPHY_STATUS_INTERNAL_ERROR;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INTERNAL_ERROR,
               "ML setup error was not propagated", failures);
        expect(fixture.mlBased->setupCalls == 1 && fixture.rzf->setupCalls == 0,
               "ML setup error retried through rZF", failures);
        expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_INVALID_ARGUMENT,
               "failed setup must not leave runnable work", failures);
        expect(std::strcmp(fixture.module->lastError(), "fake error") != 0,
               "enqueue without runnable work must provide its own diagnostic", failures);
    }

    {
        Fixture fixture;
        fixture.mlBased->enqueueStatus = CUPHY_STATUS_INTERNAL_ERROR;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "ML setup failed unexpectedly", failures);
        expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_INTERNAL_ERROR,
               "ML enqueue error was not propagated", failures);
        expect(fixture.mlBased->enqueueCalls == 1 && fixture.rzf->enqueueCalls == 0,
               "ML enqueue error retried through rZF", failures);
    }

    for(const auto reason : {cuphy::bfw::RzfFallbackReason::tooManyUes,
                             cuphy::bfw::RzfFallbackReason::srsPrgMappingNotQualified,
                             cuphy::bfw::RzfFallbackReason::topologyNotSupported,
                             cuphy::bfw::RzfFallbackReason::batchCapacityExceeded})
    {
        Fixture fixture;
        fixture.mlBased->capabilityReason = reason;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "an ML qualification limit must route to rZF before setup", failures);
        expect(fixture.mlBased->setupCalls == 0 && fixture.rzf->setupCalls == 1,
               "capability failure must not partially bind ML work", failures);
        expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_SUCCESS,
               "fallback enqueue failed", failures);
        expect(fixture.mlBased->enqueueCalls == 0 && fixture.rzf->enqueueCalls == 1,
               "fallback must enqueue only rZF", failures);

        fixture.mlBased->capabilityReason = cuphy::bfw::RzfFallbackReason::none;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "a later supported slot must return to ML", failures);
        expect(fixture.mlBased->setupCalls == 1 && fixture.rzf->setupCalls == 1,
               "fallback must not permanently change module selection", failures);
    }

    {
        Fixture fixture;
        std::array<cuphyBfwUeGrpPrm_t, 2> groups{fixture.group, fixture.group};
        groups[0].nBfUes = 1;
        groups[1].bfwPrbGrpSize = 0;
        fixture.setup.group_count = static_cast<uint16_t>(groups.size());
        fixture.setup.groups = groups.data();
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "a non-qualified PRG size in a later group must use rZF", failures);
        expect(fixture.mlBased->setupCalls == 0 && fixture.rzf->setupCalls == 1,
               "an unqualified MU group must route all groups to rZF", failures);
    }

    {
        Fixture fixture;
        // A rejected slot must also invalidate an earlier successful setup.
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "initial ML setup failed unexpectedly", failures);
        fixture.mlBased->capabilityReason = cuphy::bfw::RzfFallbackReason::batchCapacityExceeded;
        fixture.group.nBfLayers = 33;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INVALID_ARGUMENT,
               "an invocation unsupported by both modules must fail", failures);
        expect(fixture.mlBased->setupCalls == 1 && fixture.rzf->setupCalls == 0,
               "neither module may bind an unsupported invocation", failures);
        expect(std::strstr(fixture.module->lastError(), "neither") != nullptr,
               "rejection diagnostic must identify both modules", failures);
        expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_INVALID_ARGUMENT,
               "rejected invocation must not leave runnable work", failures);
    }

    for(const auto antennas : {32U, 64U})
    {
        Fixture fixture;
        fixture.group.pUeSnrDb = nullptr;
        fixture.group.nRxAnt = static_cast<uint8_t>(antennas);
        fixture.group.nBfLayers = antennas == 64U ? 32U : 8U;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "legacy rZF layer boundary must remain available for fallback", failures);
        ++fixture.group.nBfLayers;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INVALID_ARGUMENT,
               "geometry beyond the legacy rZF layer boundary must fail", failures);
        expect(fixture.rzf->setupCalls == 1 && fixture.mlBased->setupCalls == 0,
               "unsupported geometry must not reach either child setup", failures);
    }

    {
        Fixture fixture;
        std::array<cuphyBfwUeGrpPrm_t, 2> groups{fixture.group, fixture.group};
        groups[0].pUeSnrDb = nullptr;
        groups[1].nBfLayers = 33;
        fixture.setup.group_count = static_cast<uint16_t>(groups.size());
        fixture.setup.groups = groups.data();
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INVALID_ARGUMENT,
               "unsupported later group must reject the complete fallback invocation", failures);
        expect(fixture.rzf->setupCalls == 0 && fixture.mlBased->setupCalls == 0,
               "fallback must validate every group's geometry before setup", failures);
    }

    for(const auto antennas : {0U, 16U, 128U})
    {
        Fixture fixture;
        fixture.group.pUeSnrDb = nullptr;
        fixture.group.nRxAnt = static_cast<uint8_t>(antennas);
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INVALID_ARGUMENT,
               "unsupported rZF antenna geometry must fail", failures);
        expect(fixture.rzf->setupCalls == 0,
               "unsupported antenna geometry must not reach rZF setup", failures);
    }

    {
        Fixture fixture;
        fixture.group.pUeSnrDb = nullptr;
        fixture.group.nBfLayers = 0;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INVALID_ARGUMENT,
               "zero-layer fallback geometry must fail", failures);
        expect(fixture.rzf->setupCalls == 0,
               "zero-layer geometry must not reach rZF setup", failures);
    }

    {
        Fixture fixture;
        fixture.mlBased->capabilityReason = cuphy::bfw::RzfFallbackReason::invalidInput;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INVALID_ARGUMENT,
               "malformed descriptors must remain an input error", failures);
        expect(fixture.mlBased->setupCalls == 0 && fixture.rzf->setupCalls == 0,
               "malformed descriptors must not cause a retry or fallback", failures);
    }

    {
        Fixture fixture;
        fixture.group.pUeSnrDb = nullptr;
        fixture.rzf->setupStatus = CUPHY_STATUS_INTERNAL_ERROR;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INTERNAL_ERROR,
               "rZF setup failure must propagate", failures);
        expect(std::strcmp(fixture.module->lastError(), "fake error") == 0,
               "child setup diagnostic must be retained", failures);
        expect(fixture.module->enqueue(nullptr) == CUPHY_STATUS_INVALID_ARGUMENT,
               "failed fallback setup must not leave runnable work", failures);
    }

    {
        Fixture fixture;
        fixture.group.pUeSnrDb = nullptr;
        for(int slot = 0; slot < 8; ++slot)
        {
            expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
                   "repeated fallback setup failed", failures);
        }
        fixture.group.pUeSnrDb = fixture.snr.data();
        fixture.mlBased->capabilityReason = cuphy::bfw::RzfFallbackReason::tooManyUes;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "a different fallback reason must have its own counter", failures);
    }

    // Partitioning must preserve original group/output identity for every MU position.
    for(const uint16_t mu : {uint16_t{0}, uint16_t{1}, uint16_t{2}})
    {
        for(const auto mode : {BFW_PROC_MODE_NO_GRAPH, BFW_PROC_MODE_WITH_GRAPH})
        {
            Fixture fixture{{.max_groups = 3, .max_total_layers = 64}};
            std::array<cuphyBfwUeGrpPrm_t, 3> groups{fixture.group, fixture.group, fixture.group};
            std::array<uint8_t, 3> storage{};
            std::array<uint8_t*, 3> outputs{&storage[0], &storage[1], &storage[2]};
            for(uint16_t index = 0; index < groups.size(); ++index)
            {
                groups[index].nBfUes = index == mu ? 2 : 1;
                groups[index].pUeSnrDb = index == mu ? fixture.snr.data() : nullptr;
                groups[index].coefBufIdx = static_cast<uint16_t>((index + 2) % groups.size());
                groups[index].startPrb = static_cast<uint16_t>(index * 20);
                groups[index].startPrbGrp = static_cast<uint16_t>(index * 10);
                groups[index].beamIdOffset = static_cast<int16_t>(index * 100);
            }
            fixture.setup.group_count = static_cast<uint16_t>(groups.size());
            fixture.setup.groups = groups.data();
            fixture.setup.output_buffers = outputs.data();
            fixture.setup.proc_mode_bmsk = mode;
            fixture.mlBased->capacity = 137;
            fixture.mlBased->entries = groups[mu].nPrbGrp;
            int clock{};
            fixture.mlBased->callClock = &clock;
            fixture.rzf->callClock = &clock;

            expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
                   "one qualified MU plus SU groups must partition successfully", failures);
            const auto& ml = fixture.mlBased->lastSetup;
            const auto& su = fixture.rzf->lastSetup;
            expect(ml.group_count == 1 && su.group_count == 2
                       && fixture.mlBased->capabilitySetup.group_count == 1,
                   "only the MU subset may consume ML qualification/batch capacity", failures);
            expect(ml.groups[0].coefBufIdx == 0
                       && ml.output_buffers[0] == outputs[groups[mu].coefBufIdx],
                   "MU output mapping must survive local descriptor compaction", failures);
            expect(ml.channel_estimates == fixture.setup.channel_estimates
                       && su.channel_estimates == fixture.setup.channel_estimates
                       && ml.groups[0].pBfLayerPrm == groups[mu].pBfLayerPrm
                       && ml.groups[0].pUeSnrDb == groups[mu].pUeSnrDb,
                   "partitioning must preserve channel, layer and SNR references", failures);
            uint16_t cursor{};
            for(uint16_t index = 0; index < groups.size(); ++index)
            {
                expect(groups[index].coefBufIdx == (index + 2) % groups.size(),
                       "partitioning must not modify caller descriptors", failures);
                if(index == mu)
                {
                    continue;
                }
                expect(su.groups[cursor].coefBufIdx == cursor
                           && su.output_buffers[cursor] == outputs[groups[index].coefBufIdx]
                           && su.groups[cursor].startPrb == groups[index].startPrb
                           && su.groups[cursor].startPrbGrp == groups[index].startPrbGrp
                           && su.groups[cursor].beamIdOffset == groups[index].beamIdOffset,
                       "SU ordering, PRG origin, beam ID or output destination changed", failures);
                ++cursor;
            }
            expect(ml.proc_mode_bmsk == mode && su.proc_mode_bmsk == mode
                       && fixture.mlBased->enqueueCalls == 0 && fixture.rzf->enqueueCalls == 0,
                   "setup must prepare both backends without executing either", failures);
            expect(fixture.module->activeEntries() == 137
                       && std::strcmp(fixture.module->name(), "ML-based+rZF") == 0,
                   "mixed-route diagnostics must describe only ML active entries", failures);
            expect(fixture.module->enqueue(fixture.setup.stream) == CUPHY_STATUS_SUCCESS
                       && fixture.mlBased->enqueueCalls == 1 && fixture.rzf->enqueueCalls == 1
                       && fixture.mlBased->enqueueOrder < fixture.rzf->enqueueOrder
                       && fixture.rzf->setupOrder < fixture.mlBased->enqueueOrder
                       && fixture.mlBased->lastStream == fixture.rzf->lastStream,
                   "both setups must finish before ordered execution on the same stream", failures);

            // The same instance must switch back to all-rZF without stale ML work.
            groups[mu].nBfUes = 1;
            expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS
                       && fixture.module->activeEntries() == 0,
                   "an SU-only invocation must switch completely to rZF", failures);
            expect(fixture.rzf->lastSetup.groups == groups.data()
                       && fixture.rzf->lastSetup.output_buffers == outputs.data()
                       && fixture.mlBased->capabilityCalls == 1,
                   "whole fallback must retain original inputs and skip ML qualification", failures);
            expect(fixture.module->enqueue(fixture.setup.stream) == CUPHY_STATUS_SUCCESS
                       && fixture.mlBased->enqueueCalls == 1 && fixture.rzf->enqueueCalls == 2,
                   "a later all-rZF slot must not replay stale ML work", failures);
        }
    }

    for(const uint16_t prgs : {uint16_t{1}, uint16_t{2}})
    {
        Fixture fixture;
        std::array<cuphyBfwUeGrpPrm_t, 2> groups{fixture.group, fixture.group};
        groups[0].nPrbGrp = prgs;
        groups[1].nBfUes = 1;
        groups[1].pUeSnrDb = nullptr;
        groups[1].coefBufIdx = 1;
        fixture.setup.group_count = 2;
        fixture.setup.groups = groups.data();
        fixture.mlBased->capacity = 1;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "capacity test setup failed", failures);
        expect(fixture.mlBased->setupCalls == (prgs == 1 ? 1 : 0)
                   && fixture.rzf->lastSetup.group_count == (prgs == 1 ? 1 : 2),
               "only MU PRGs may count against ML batch capacity", failures);
    }

    for(int invalidSu = 0; invalidSu < 5; ++invalidSu)
    {
        Fixture fixture;
        tensor_desc invalidDescriptor;
        std::array<cuphySrsChEstBuffInfo_t, 2> channels{fixture.channel, fixture.channel};
        std::array<cuphyBfwLayerPrm_t, 2> suLayers{};
        for(auto& layer : suLayers)
        {
            layer.chEstInfoBufIdx = 1;
        }
        std::array<cuphyBfwUeGrpPrm_t, 2> groups{fixture.group, fixture.group};
        groups[1].nBfUes = 1;
        groups[1].pUeSnrDb = nullptr;
        groups[1].pBfLayerPrm = suLayers.data();
        groups[1].coefBufIdx = 1;
        switch(invalidSu)
        {
        case 0: channels[1].tChEstBuffer.desc = nullptr; break;
        case 1: channels[1].tChEstBuffer.desc = &invalidDescriptor; break;
        case 2: channels[1].tChEstBuffer.pAddr = nullptr; break;
        case 3: channels[1].startPrbGrp = 1; break;
        case 4: groups[1].nRxAnt = 16; break;
        }
        fixture.setup.group_count = 2;
        fixture.setup.groups = groups.data();
        fixture.setup.channel_estimates = channels.data();
        fixture.setup.channel_estimate_count = static_cast<uint32_t>(channels.size());
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_INVALID_ARGUMENT
                   && fixture.mlBased->setupCalls == 0 && fixture.rzf->setupCalls == 0,
               "a valid MU group must not hide malformed or unsupported SU input", failures);
    }

    for(const auto reason : {cuphy::bfw::RzfFallbackReason::topologyNotSupported,
                             cuphy::bfw::RzfFallbackReason::batchCapacityExceeded,
                             cuphy::bfw::RzfFallbackReason::srsPrgMappingNotQualified})
    {
        Fixture fixture;
        std::array<cuphyBfwUeGrpPrm_t, 2> groups{fixture.group, fixture.group};
        groups[1].nBfUes = 1;
        groups[1].pUeSnrDb = nullptr;
        fixture.setup.group_count = 2;
        fixture.setup.groups = groups.data();
        fixture.mlBased->capabilityReason = reason;
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS
                   && fixture.mlBased->setupCalls == 0 && fixture.rzf->lastSetup.group_count == 2
                   && fixture.rzf->lastSetup.groups == groups.data(),
               "an unsupported MU group must select unmodified whole-invocation rZF", failures);
    }

    // Errors from either backend propagate and must not leave a previous route runnable.
    for(int failure = 0; failure < 4; ++failure)
    {
        Fixture fixture;
        std::array<cuphyBfwUeGrpPrm_t, 2> groups{fixture.group, fixture.group};
        groups[1].nBfUes = 1;
        groups[1].pUeSnrDb = nullptr;
        groups[1].coefBufIdx = 1;
        fixture.setup.group_count = 2;
        fixture.setup.groups = groups.data();
        expect(fixture.module->setup(fixture.setup) == CUPHY_STATUS_SUCCESS,
               "initial mixed setup failed", failures);
        switch(failure)
        {
        case 0: fixture.mlBased->setupStatus = CUPHY_STATUS_INTERNAL_ERROR; break;
        case 1: fixture.rzf->setupStatus = CUPHY_STATUS_INTERNAL_ERROR; break;
        case 2: fixture.mlBased->enqueueStatus = CUPHY_STATUS_INTERNAL_ERROR; break;
        case 3: fixture.rzf->enqueueStatus = CUPHY_STATUS_INTERNAL_ERROR; break;
        }
        const auto setupStatus{fixture.module->setup(fixture.setup)};
        expect(setupStatus == (failure < 2 ? CUPHY_STATUS_INTERNAL_ERROR : CUPHY_STATUS_SUCCESS),
               "mixed child setup error was not propagated", failures);
        if(failure >= 2)
        {
            expect(fixture.module->enqueue(fixture.setup.stream) == CUPHY_STATUS_INTERNAL_ERROR,
                   "mixed child execution error was not propagated", failures);
        }
        expect(std::strcmp(fixture.module->lastError(), "fake error") == 0
                   && std::strcmp(fixture.module->name(), failure % 2 == 0 ? "ML-based" : "rZF") == 0,
               "failure diagnostic must identify the backend that failed", failures);
        expect(fixture.module->enqueue(fixture.setup.stream) == CUPHY_STATUS_INVALID_ARGUMENT,
               "a failed mixed invocation must not remain runnable", failures);
        expect(fixture.mlBased->enqueueCalls == (failure >= 2 ? 1 : 0)
                   && fixture.rzf->enqueueCalls == (failure == 3 ? 1 : 0),
               "a mixed backend failure must not retry or submit later work", failures);
    }

    return failures == 0 ? 0 : 1;
}
