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

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wconversion"
#endif
// sdk::warnings enables -Wshadow/-Wconversion; warnings are errors by default.
// Suppress these two diagnostics only while parsing legacy headers; restore
// them before compiling the regression implementation below.
#include "gpu3gppchanDataset.hpp"
#include "gpu3gppchanApi.hpp"
#include "sls_chan.cuh"
#include "gpu3gppchanCommon.h"
#include "sls_chan_isac.hpp"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#include "sls_chan_crn.cuh"
#include "sls_chan_model_math.cuh"
#include "fastFadingBatchTiming.hpp"
#include "sls_table.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <new>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#endif
#include <cufft.h>

#if defined(__linux__)
namespace {
struct RecoveryAllocationFault final {
    bool enabled{};
    std::size_t size{};
    unsigned matches{};
    bool fired{};
};
thread_local RecoveryAllocationFault recoveryAllocationFault;
thread_local std::size_t* targetAllocationCounter{};
bool failCalibrationWrite{};
bool calibrationWriteFailed{};
} // namespace

// NVCC implicitly treats allocation operators as host/device. The replacement
// injects host allocation failures only; omit it entirely from the device pass.
#if !defined(__CUDA_ARCH__)
/** Fail an unexpected row-vector allocation in the warmed single-link rollback case.
 * This intentionally depends on allocation size: the snapshot and row vectors
 * already have capacity, so neither the forward path nor recovery should allocate
 * sizeof(activeLink<cuComplex>). Update the fixture if its allocation pattern changes.
 */
__attribute__((noinline)) void* operator new(std::size_t bytes)
{
    if (targetAllocationCounter != nullptr) { ++*targetAllocationCounter; }
    if (recoveryAllocationFault.enabled && bytes == recoveryAllocationFault.size &&
        ++recoveryAllocationFault.matches == 1) {
        recoveryAllocationFault.fired = true;
        throw std::bad_alloc{};
    }
    if (void* memory = std::malloc(bytes == 0 ? 1 : bytes)) { return memory; }
    throw std::bad_alloc{};
}
__attribute__((noinline)) void operator delete(void* memory) noexcept { std::free(memory); }
__attribute__((noinline)) void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
#endif

/** Inject one native calibration write error; forward every other HDF5 write. */
extern "C" herr_t __real_H5Dwrite(hid_t, hid_t, hid_t, hid_t, hid_t, const void*);
extern "C" herr_t __wrap_H5Dwrite(hid_t dataset, hid_t type, hid_t memorySpace,
    hid_t fileSpace, hid_t transfer, const void* data)
{
    if (failCalibrationWrite) {
        char name[256]{};
        if (H5Iget_name(dataset, name, sizeof(name)) >= 0 &&
            std::strstr(name, "/calibrationPaths/delay_ns") != nullptr) {
            failCalibrationWrite = false;
            calibrationWriteFailed = true;
            return -1;
        }
    }
    return __real_H5Dwrite(dataset, type, memorySpace, fileSpace, transfer, data);
}
#endif

float calPenetrLos(Scenario, bool, float, float, float, std::uint8_t, std::uint8_t,
    std::mt19937&, std::uniform_real_distribution<float>&, std::normal_distribution<float>&);
void genClusterDelayAndPower(float, float, std::uint8_t, std::uint16_t&, float, float,
    std::uint8_t, float*, float*, std::uint16_t*, std::mt19937&,
    std::uniform_real_distribution<float>&, std::normal_distribution<float>&);

namespace gpu3gppchan {
/** Inspect the facade's actual TDL/CDL configuration without adding a runtime API. */
struct StatisBatchTimingTestAccess final {
    /** Return packed lengths and physical times from the constructed facade.
     * @param[in] channel Configured TDL/CDL facade.
     * @return Batch lengths, batch times and total signal length.
     */
    [[nodiscard]] static auto batches(const statisChanModel<float, cuComplex>& channel)
    {
        const auto snapshot = [](const auto& config) {
            return std::make_tuple(config.batchLen, config.batchTimes, config.sigLenPerAnt);
        };
        if (channel.m_tdl_chan_cfg) { return snapshot(*channel.m_tdl_chan_cfg); }
        return snapshot(*channel.m_cdl_chan_cfg);
    }
};

/** Test-only access to clocks, motion, selection, and RNG; no runtime fault-injection API. */
struct SlsRollbackTestAccess final {
    using Channel = slsChan<float, cuComplex>;
    using PhaseState = std::vector<std::array<double, 3>>;
    using State = std::tuple<double, double, bool, std::mt19937,
        std::uniform_real_distribution<float>, std::normal_distribution<float>,
        std::vector<std::uint16_t>, std::vector<std::vector<std::uint16_t>>,
        std::vector<std::array<std::uint32_t, 4>>,
        std::vector<unsigned char>, PhaseState, PhaseState>;

    /** Capture state before/after a real rejection, independently of the saved extent.
     * @param[in] channel Channel under test.
     * @return Clocks, host RNG/distributions, selection, used device RNG bytes,
     *         and host displacement/LOS phase origins.
     */
    [[nodiscard]] static State capture(const Channel& channel)
    {
        std::vector<std::array<std::uint32_t, 4>> activeRows;
        for (const auto& link : channel.m_activeLinkParams) {
            activeRows.push_back({link.cid, link.uid, link.linkIdx, link.lspReadIdx});
        }
        std::vector<unsigned char> deviceRng;
        if (channel.m_simConfig->cpu_only_mode == 0) {
            // Two sites and 300 UEs: cluster blocks use a 512-UE site stride,
            // so the last used state is 512 + 299 = 811 (not link count - 1).
            deviceRng.resize(812 * sizeof(SlsCurandState));
            CHECK_CURESULT(cuMemcpyDtoHAsync(deviceRng.data(),
                reinterpret_cast<CUdeviceptr>(channel.m_d_curandStates),
                deviceRng.size(), channel.m_strm));
            CHECK_CURESULT(cuStreamSynchronize(channel.m_strm));
        }
        PhaseState displacement;
        for (const auto& value : channel.m_dopplerDisplacement) {
            displacement.push_back({value.x, value.y, value.z});
        }
        // GPU LOS origins are device caches refreshed on retry. This snapshot
        // checks only the host mirror; the LOS phase regression checks GPU output.
        PhaseState losOrigin;
        for (const auto& value : channel.m_losDopplerOrigin) {
            losOrigin.push_back({value.x, value.y, value.z});
        }
        return {channel.m_refTime, channel.m_prevRefTime, channel.m_hasPrevRefTime,
            channel.m_gen, channel.m_uniformDist, channel.m_normalDist,
            channel.m_activeCell, channel.m_activeUt, std::move(activeRows), std::move(deviceRng),
            std::move(displacement), std::move(losOrigin)};
    }

    /** Access canonical cluster storage for deterministic invalid-data checks.
     * @param[in,out] channel Channel under test.
     * @param[in] index Site/UT cluster index.
     * @return Cluster storage restored by the test after its injected input.
     */
    static ClusterParams& cluster(Channel& channel, std::size_t index)
    {
        return channel.m_clusterParams.at(index);
    }

    /** Invoke the shared post-generation validator on the injected host data.
     * @param[in,out] channel Channel whose cluster data is validated.
     * @param[in] sectors Optional validator-only sector-count override.
     */
    static void validateClusters(Channel& channel, std::uint32_t sectors = 0)
    {
        const auto original = channel.m_topology.n_sector_per_site;
        if (sectors != 0) { channel.m_topology.n_sector_per_site = sectors; }
        try { channel.validateClusterParams(); }
        catch (...) { channel.m_topology.n_sector_per_site = original; throw; }
        channel.m_topology.n_sector_per_site = original;
    }

    /** Capture owned buffers and their capacity cache for allocation rejection.
     * @param[in] channel Channel whose published allocations must remain intact.
     * @return Capacity fields and owning buffer pointers.
     */
    [[nodiscard]] static auto allocations(const Channel& channel)
    {
        return std::tuple{channel.m_lastAllocatedLinks, channel.m_lastAllocatedMaxTaps,
            channel.m_effectiveBsAnt, channel.m_effectiveUeAnt,
            std::array<const void*, 6>{channel.m_d_activeLinkParams, channel.m_cirCoe,
                channel.m_cirNormDelay, channel.m_cirNtaps,
                channel.m_freqChanPrbg, channel.m_freqChanSc}};
    }

    /** Capture calibration metadata belonging to the last rendered background CIR.
     * @param[in] channel Monostatic channel under test.
     * @return Availability flag and the three RP power diagnostics.
     */
    [[nodiscard]] static auto backgroundPowers(const Channel& channel)
    {
        return std::tuple{channel.m_hasMonostaticBackgroundCirPower,
            channel.m_monostaticBackgroundCirPower, channel.m_monostaticBackgroundRayPower,
            channel.m_monostaticBackgroundScalarRayPower};
    }

    /** Capture both per-link Option-2 permutations for a same-drop retry. */
    [[nodiscard]] static auto targetCoupling(const Channel& channel)
    {
        std::vector<std::vector<uint32_t>> result;
        for (const auto& link : channel.m_targetChannelParams.targetLinks) {
            result.push_back(link.incident.clusters.nlos_ray_coupling);
            result.push_back(link.scattered.clusters.nlos_ray_coupling);
        }
        return result;
    }

    /** Inspect the published target geometry and its owning drop after rejection. */
    [[nodiscard]] static auto targetState(const Channel& channel)
    {
        std::vector<float> delays;
        for (const auto& link : channel.m_targetChannelParams.targetLinks) { delays.push_back(link.total_delay_ns); }
        return std::tuple{delays, channel.m_targetChannelParams.nTargetLinks, channel.m_targetLinkParamsDropIndex};
    }
    static void targetVelocity(Channel& channel, float velocity)
    {
        channel.m_topology.stParams.front().velocity[0] = velocity;
    }

    static const TargetLinkParams& targetLink(const Channel& channel)
    {
        return channel.m_targetChannelParams.targetLinks.front();
    }
    static std::size_t targetRayCapacity(const Channel& channel)
    {
        std::size_t capacity{};
        for (const auto* links : {&channel.m_targetChannelParams.targetLinks, &channel.m_previousTargetLinks}) {
            for (const auto& link : *links) {
                for (const auto* leg : {&link.incident.clusters, &link.scattered.clusters}) {
                    for (const auto& row : leg->ray_phi_AOA) { capacity += row.capacity(); }
                }
            }
        }
        return capacity;
    }
#if defined(__linux__)
    /** Count only target proposal rebuilding; CIR rendering has separate scratch storage. */
    static std::size_t targetUpdateAllocations(Channel& channel)
    {
        std::size_t count{};
        targetAllocationCounter = &count;
        try { channel.calculateAllTargetLinkParams(true); }
        catch (...) { targetAllocationCounter = nullptr; throw; }
        targetAllocationCounter = nullptr;
        return count;
    }
#endif

    static bool internalViewsBound(const Channel& channel)
    {
        return channel.m_cirCoePerCell.size() == channel.m_activeCell.size() &&
            channel.m_cirNormDelayPerCell.size() == channel.m_activeCell.size() &&
            channel.m_cirNtapsPerCell.size() == channel.m_activeCell.size() &&
            channel.m_freqChanPrbgPerCell.size() == channel.m_activeCell.size() &&
            channel.m_freqChanScPerCell.size() == channel.m_activeCell.size() &&
            channel.m_cirCoePerCell.front() == channel.m_cirCoe;
    }

    /** Remove packed CIR bins without changing the generated RP model paths. */
    static void clearBackgroundBins(Channel& channel)
    {
        channel.m_monostaticBackgroundCIR.cirNtaps[0] = 0;
    }

    /** Temporarily enlarge a real allocation request without consuming GPU memory.
     * @param[in,out] channel Channel whose allocator consumes these dimensions.
     * @param[in] counts BS/UE antenna counts, restored before retry.
     * @return Previous BS/UE antenna counts.
     */
    static auto exchangeAntennaCounts(Channel& channel,
                                      std::pair<std::uint16_t, std::uint16_t> counts)
    {
        const auto previous = std::pair{channel.m_cmnLinkParams.nBsAnt, channel.m_cmnLinkParams.nUeAnt};
        channel.m_cmnLinkParams.nBsAnt = counts.first;
        channel.m_cmnLinkParams.nUeAnt = counts.second;
        return previous;
    }

    /** Replace the NLOS XPR mean consumed by the real CPU/GPU generator.
     * @param[in,out] channel Channel under test.
     * @param[in] value Replacement XPR mean.
     * @return Previous mean for restoring the input before retry.
     */
    static float exchangeXprMean(Channel& channel, float value)
    {
        return std::exchange(channel.m_cmnLinkParams.mu_XPR[0], value);
    }

    /** Replace only the LOS cluster-shadowing input; return its original value.
     * @param[in,out] channel Channel whose real cluster generator consumes the input.
     * @param[in] value Replacement shadowing deviation.
     * @return Previous deviation, for restoring the input before retry.
     */
    static float exchangeLosShadowing(Channel& channel, float value)
    {
        return std::exchange(channel.m_cmnLinkParams.xi[1], value);
    }
};
} // namespace gpu3gppchan

namespace {
using gpu3gppchan::detail::CrnCategory;
using gpu3gppchan::detail::CrnConfig;
using gpu3gppchan::detail::CrnSpatialConsistency;
using gpu3gppchan::detail::SpatialCrnFields;
constexpr std::size_t SITE_COUNT = 4;
constexpr std::size_t SAMPLES_PER_SITE = 9;
using Samples = std::array<float, SITE_COUNT * SAMPLES_PER_SITE>;

void require(bool condition, std::string_view message)
{
    if (!condition) { throw std::runtime_error(std::string{message}); }
}

void spatialConsistencyConfiguration()
{
    float losProbabilities[2]{-1.0f, -1.0f};
    float speeds[2]{-1.0f, -1.0f};
    const SystemLevelConfig defaultConfig{Scenario::UMa, 1, 3, 1, -1.0f,
        0, 1, 0, 0, 0, losProbabilities, speeds, -1.0f, 0, 0, 1, 1};
    require(defaultConfig.spatial_consistency_level == 2,
        "Full configuration constructor changed the default spatial consistency");
    require(defaultConfig.crn_fft_memory_budget_gib == 32,
        "Full configuration constructor changed the default GPU FFT budget");
    const auto configuration = [&](int level, int budget = 32) {
        return SystemLevelConfig{Scenario::UMa, 1, 3, 1, -1.0f,
            0, 1, 0, 0, 0, losProbabilities, speeds, -1.0f, 0, 0, 1, 1, level, budget};
    };
    for (const int level : {0, 1, 2}) {
        require(configuration(level).spatial_consistency_level == level,
            "Full configuration constructor changed a valid spatial consistency level");
    }
    // Include values that would wrap into 0/1/2 if narrowed to uint8_t first.
    for (const int level : {-256, -255, -254, -1, 3, 255, 256, 257, 258,
                           std::numeric_limits<int>::min(), std::numeric_limits<int>::max()}) {
        bool rejected = false;
        try { (void)configuration(level); }
        catch (const std::invalid_argument& error) {
            rejected = std::string_view{error.what()}.find("spatial_consistency_level") !=
                std::string_view::npos;
        }
        require(rejected, "Full configuration constructor accepted an invalid spatial consistency level");
    }
    for (const int budget : {1, 16, 32, 65535}) {
        require(configuration(2, budget).crn_fft_memory_budget_gib == budget,
            "Full configuration constructor changed a valid GPU FFT budget");
    }
    for (const int budget : {-1, 0, 65536, 65552, std::numeric_limits<int>::max()}) {
        bool rejected = false;
        try { (void)configuration(2, budget); }
        catch (const std::invalid_argument& error) {
            rejected = std::string_view{error.what()}.find("crn_fft_memory_budget_gib") !=
                std::string_view::npos;
        }
        require(rejected, "Full configuration constructor accepted an invalid GPU FFT budget");
    }
}

[[nodiscard]] CrnConfig smallFieldConfig()
{
    CrnConfig config{};
    config.minX = -8.0f;
    config.maxX = 8.0f;
    config.minY = -8.0f;
    config.maxY = 8.0f;
    config.sites = SITE_COUNT;
    config.distances = {{{4.0f, 4.0f}, {4.0f}, {4.0f}}};
    config.cpuOnly = true;
    return config;
}

void fftAllocationLimits()
{
    for (const bool largeMap : {false, true}) {
        const float bound = largeMap ? 5000.0f : 1.0f;
        const float distance = largeMap ? 120.0f : 600.0f;
        auto config = smallFieldConfig();
        config.minX = config.minY = -bound;
        config.maxX = config.maxY = bound;
        config.sites = 1;
        config.distances = {{{distance}, {distance}, {distance}}};
        config.cpuOnly = false;
        config.gpuFftMemoryBudgetBytes = 16ULL * 1024 * 1024 * 1024;
        bool rejected = false;
        try {
            // Construction validates dimensions without allocating fields or
            // requiring a CUDA context. Either case needs a 32K-square FFT,
            // whose fixed buffers exceed an explicitly configured 16 GiB budget.
            SpatialCrnFields oversized{config};
        } catch (const std::length_error& error) {
            rejected = std::string_view{error.what()}.find("CRN GPU FFT") != std::string_view::npos;
        }
        require(rejected, "Oversized GPU FFT was not rejected before allocation");
    }

    auto config = smallFieldConfig();
    config.minX = -2887.0f;
    config.maxX = 2887.0f;
    config.minY = -2500.0f;
    config.maxY = 2500.0f;
    config.sites = 1;
    config.distances = {{{120.0f}, {120.0f}, {120.0f}}};
    config.cpuOnly = false;
    SpatialCrnFields rma{config};
    require(rma.memoryUsage().generationWorkspaceBytes == 6ULL * 1024 * 1024 * 1024 + sizeof(unsigned int),
        "Single-site 5 km RMa FFT dimensions changed");
    config.minX = config.minY = -5000.0f;
    config.maxX = config.maxY = 5000.0f;
    config.consistency = CrnSpatialConsistency::independentLinks;
    config.linkPointCount = 1;
    SpatialCrnFields cached{config};
    require(cached.memoryUsage().workspaceBytes == 0, "Independent links acquired FFT storage");

    // The default 32 GiB budget permits these dimensions without allocating fields.
    config.consistency = CrnSpatialConsistency::independentFloors;
    config.linkPointCount = 0;
    SpatialCrnFields larger{config};
    require(larger.memoryUsage().generationWorkspaceBytes == 24ULL * 1024 * 1024 * 1024 + sizeof(unsigned int),
        "Default GPU FFT budget did not allow larger dimensions");
    bool smallBudgetRejected = false;
    try {
        config.minX = config.minY = -1.0f;
        config.maxX = config.maxY = 1.0f;
        config.gpuFftMemoryBudgetBytes = 1;
        SpatialCrnFields small{config};
    } catch (const std::length_error&) { smallBudgetRejected = true; }
    require(smallBudgetRejected, "Configured GPU FFT budget was ignored");
    bool zeroBudgetRejected = false;
    try {
        config.gpuFftMemoryBudgetBytes = 0;
        SpatialCrnFields zero{config};
    } catch (const std::invalid_argument&) { zeroBudgetRejected = true; }
    require(zeroBudgetRejected, "Zero disabled the GPU FFT budget guard");

    const float excessiveDistance = std::numeric_limits<float>::max();
    config.distances = {{{excessiveDistance}, {1.0f}, {1.0f}}};
    config.gpuFftMemoryBudgetBytes = gpu3gppchan::detail::DEFAULT_GPU_FFT_MEMORY_BUDGET_BYTES;
    for (const bool cpu : {false, true}) {
        bool rejected = false;
        config.cpuOnly = cpu;
        try { SpatialCrnFields fields{config}; }
        catch (const std::overflow_error&) { rejected = true; }
        require(rejected, "Excessive correlation distance reached integer conversion");
    }
}

void gpuStreamValidation()
{
    // CUDA reserves identities 0, 1, and 2 for implicit streams. Exercise the
    // production predicate as integers, without constructing CUDA stream handles.
    const std::array<std::uintptr_t, 3> defaultStreamHandles{0, 1, 2};
    for (const auto handle : defaultStreamHandles) {
        require(gpu3gppchan::detail::isImplicitCrnStreamHandle(handle),
            "GPU generation predicate accepted an implicit default stream");
    }
}

void uncheckedFloorSampling()
{
    const std::array<float, 2> values{11.0f, 29.0f};
    const std::array<const float*, 2> grids{&values[0], &values[1]};
    const std::array<int, 2> floors{1, 4};
    const std::array<float, 2> distances{0.0f, 0.0f};
    gpu3gppchan::detail::CrnView view{};
    view.grids = grids.data();
    view.floors = floors.data();
    view.distances = distances.data();
    view.floorCount = 2;
    view.indoorCount = 1;
    view.nx = 1;
    view.ny = 1;
    require(view.sample(0, CrnCategory::indoor, 4.5f, 0, 0.0f, 0.0f) == 11.0f &&
        view.sample(0, CrnCategory::indoor, 13.5f, 0, 0.0f, 0.0f) == 29.0f,
        "Unchecked sampling changed a prepared floor");
    for (const float height : {1.5f, 7.5f, -1.0f, 6144.0f,
                              std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity()}) {
        require(std::isnan(view.sample(0, CrnCategory::indoor, height, 0, 0.0f, 0.0f)),
            "Unchecked sampling silently selected a floor for an invalid request");
    }
    view.grids = nullptr;
    view.floors = nullptr;
    view.floorCount = 0;
    require(std::isnan(view.sample(0, CrnCategory::indoor, 1.5f, 0, 0.0f, 0.0f)),
        "Unchecked sampling dereferenced an empty floor bank");
}

void near(double actual, double expected, double tolerance, std::string_view message)
{
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string{message} + ": " + std::to_string(actual) +
            ", expected " + std::to_string(expected));
    }
}

void equations()
{
    using namespace gpu3gppchan::detail;
    // Independent TR 38.901 Table 7.4.1-1 reference: 700 MHz, 2 km,
    // h_BS=35 m, h_UT=1.5 m, mean building height 5 m.
    near(rmaLosPathloss(2000.0f, std::hypot(2000.0f, 33.5f), 35.0f, 1.5f, 0.7f),
        105.4155, 0.001, "RMa breakpoint path loss");
    // Table 7.5-8: mu_lgZSD=0.175 at 50 m, 10 m BS and 1.5 m UT.
    near(umiLosMeanLgZsd(50.0f, 1.5f, 10.0f), 0.175, 1e-6, "UMi LOS height sign");
    near(rmaZodOffsetDegrees(100.0f), -1.036422, 1e-5, "RMa ZOD degree conversion");
    const auto indoor = rmaZenithParameters(100.0f, 1.5f, true, true);
    near(indoor.meanLgZsd, 0.261, 1e-6, "RMa O2I ZSD mean");
    near(indoor.sigmaLgZsd, 0.30, 1e-6, "RMa O2I ZSD deviation");
    near(indoor.offsetZodDegrees, -1.036422, 1e-5, "RMa O2I ZOD offset");
    near(RMA_CLUSTER_DELAY_SPREAD_NS * 1.28, 5.0048, 1e-5, "RMa first subcluster delay offset");
    near(RMA_CLUSTER_DELAY_SPREAD_NS * 2.56, 10.0096, 1e-5, "RMa second subcluster delay offset");

    // In the perfectly correlated limit interpolation must preserve a constant
    // field, including at a cell centre where both diagonal pairs contribute.
    const std::array<float, 4> constantGrid{2.0f, 2.0f, 2.0f, 2.0f};
    const float* grid = constantGrid.data();
    const float longDistance = 1e9f;
    CrnView view{};
    view.grids = &grid;
    view.distances = &longDistance;
    view.nx = 2;
    view.ny = 2;
    view.nlosCount = 1;
    near(view.sample(0, CrnCategory::nlos, 1.5f, 0, 0.5f, 0.5f),
        2.0, 1e-6, "Interpolation changed a perfectly correlated field");

    AntPanelConfig panel{};
    panel.antSize[0] = 2;
    panel.antSize[1] = 2;
    panel.antSize[2] = 2;
    panel.antSize[3] = 3;
    panel.antSize[4] = 2;
    panel.antSpacing[0] = 8.0f;
    panel.antSpacing[1] = 9.0f;
    panel.antSpacing[2] = 0.5f;
    panel.antSpacing[3] = 0.75f;
    const auto horizontal = antennaElementPosition(panel, 12);
    const auto vertical = antennaElementPosition(panel, 24);
    near(horizontal.y, 8.0, 0.0, "Horizontal panel offset");
    near(horizontal.z, 0.0, 0.0, "Horizontal panel row origin");
    near(vertical.y, 0.0, 0.0, "Vertical panel column origin");
    near(vertical.z, 9.0, 0.0, "Vertical panel offset");
    const auto last = antennaElementPosition(panel, 47);
    near(last.y, 9.0, 0.0, "Last element horizontal position");
    near(last.z, 9.75, 0.0, "Last element vertical position");

    const auto field = crnFieldId(0, 0, CrnCategory::los, 0);
    require(crnNoiseSequence(field, 1) != linkNoiseSequence(1), "Field/link RNG namespaces overlap");
    require(crnFieldId(1, 0, CrnCategory::indoor, 0) !=
        crnFieldId(0, 1, CrnCategory::indoor, 0), "Site/floor identities overlap");
    const auto loss = legacyO2iLinkLoss(42, 0, 0, 7);
    require(loss >= 20.0f && loss <= 32.5f, "Legacy loss is outside Table 7.4.3-3 range");
    require(loss != legacyO2iLinkLoss(42, 0, 1, 7), "Legacy distance reused across sites");
    require(loss == legacyO2iLinkLoss(42, 0, 0, 7), "Legacy loss is not repeatable");
}

void isacSiteMapping()
{
    using gpu3gppchan::detail::isacCrnSiteIndex;
    // Six sector endpoints occupy two sites. Cell indices 2..5 exceed or
    // differ from their site indices; arbitrary public cell IDs are unrelated.
    std::vector<CellParam> cells(6);
    for (std::uint32_t i = 0; i < cells.size(); ++i) {
        cells[i].cid = 100 + i;
        cells[i].siteId = i / 3;
        require(isacCrnSiteIndex(cells, i, true) == i / 3,
            "ISAC endpoint did not select its physical site's CRN bank");
    }
    bool invalidCellRejected = false;
    try { (void)isacCrnSiteIndex(cells, 6, true); }
    catch (const std::out_of_range&) { invalidCellRejected = true; }
    require(invalidCellRejected, "ISAC accepted an out-of-range cell endpoint");
    bool ueRejected = false;
    try { (void)isacCrnSiteIndex(cells, 0, false); }
    catch (const std::invalid_argument&) { ueRejected = true; }
    require(ueRejected, "ISAC treated a UE endpoint as a cell site");
}

/** Check delay units, ray offsets and LOS/excess-delay handling against explicit sums. */
void isacDelays()
{
    near(isacSecondsToNanoseconds(1.0e-6f), 1000.0, 1.0e-3, "ISAC seconds-to-nanoseconds conversion");
    near(isacDelaySamples(100.0f, 30.72e6f), 3.072, 1.0e-6, "ISAC nanosecond-to-sample conversion");

    TargetLinkParams link{};
    link.total_delay_ns = 1000.0f;
    link.delta_tau_tx_ns = 100.0f;
    link.delta_tau_rx_ns = 200.0f;
    link.incident.clusters.ray_subcluster_delay_ns = {{0.0f, 5.0f}};
    link.scattered.clusters.ray_subcluster_delay_ns = {{7.0f}};
    TargetLinkParams::CoupledPath path{};
    path.r_inc = 1;
    path.delay_tx_ns = 30.0f;
    path.delay_rx_ns = 40.0f;
    for (const bool incidentLos : {false, true}) {
        for (const bool scatteredLos : {false, true}) {
            path.incident_specular = incidentLos;
            path.scattered_specular = scatteredLos;
            // Geometry 1000 + cluster delays 30+40 + subclusters 5+7;
            // only diffuse legs add their 100/200 ns excess delay.
            const double expected = 1082.0 + (incidentLos ? 0.0 : 100.0) +
                (scatteredLos ? 0.0 : 200.0);
            near(calculateTargetPathDelayNanoseconds(link, path), expected, 1.0e-3,
                "Target delay did not suppress excess delay on its specular leg");
            near(calculateTargetPathDelayNanoseconds(link, path, false), 82.0, 1.0e-3,
                "Disabled target propagation must retain cluster and per-ray subcluster delays");
        }
    }

    MonostaticReferencePoint referencePoint{};
    referencePoint.d_3d = 330.0f;
    referencePoint.absolute_delay_distance_offset = 30.0f;
    referencePoint.delta_tau_ns = 50.0f;
    referencePoint.clusters.cluster_delays_ns = {0.0f, 20.0f};
    referencePoint.clusters.ray_subcluster_delay_ns = {{0.0f}, {0.0f, 7.0f}};
    near(calculateBackgroundPathDelayNanoseconds(referencePoint, 1, 1), 1077.0, 1.0e-3,
        "Background delay must include offset geometry, excess, cluster and selected ray");
    near(calculateBackgroundPathDelayNanoseconds(referencePoint, 1, 0), 1070.0, 1.0e-3,
        "Background helper ignored the ray index");
    near(calculateBackgroundPathDelayNanoseconds(referencePoint, 1, 1, false), 27.0, 1.0e-3,
        "Disabled background propagation must retain cluster and subcluster delays");
    referencePoint.absolute_delay_distance_offset = 400.0f;
    near(calculateBackgroundPathDelayNanoseconds(referencePoint, 1, 1), 77.0, 1.0e-3,
        "Background geometry below its distance offset must clamp at zero");

    // Worst-case UMa NLOS: 20 clusters, with two extra bins for each of the
    // strongest two clusters. Use separated delays so no rounding collision
    // can make the required capacity appear smaller than its actual bound.
    std::set<uint16_t> backgroundBins;
    for (uint16_t rp = 0; rp < ISAC_NUM_REFERENCE_POINTS; ++rp) {
        MonostaticReferencePoint maximumProfile{};
        auto& clusters = maximumProfile.clusters;
        clusters.cluster_delays_ns.resize(SLS_UMA_NLOS_CLUSTER_COUNT);
        clusters.ray_subcluster_delay_ns.resize(SLS_UMA_NLOS_CLUSTER_COUNT);
        for (uint16_t cluster = 0; cluster < SLS_UMA_NLOS_CLUSTER_COUNT; ++cluster) {
            clusters.cluster_delays_ns[cluster] =
                static_cast<float>(rp * 3000 + cluster * 100);
            clusters.ray_subcluster_delay_ns[cluster] =
                cluster < 2 ? std::vector<float>{0.0f, 10.0f, 20.0f}
                            : std::vector<float>{0.0f};
            for (uint16_t ray = 0; ray < clusters.ray_subcluster_delay_ns[cluster].size(); ++ray) {
                const float delayNs = calculateBackgroundPathDelayNanoseconds(
                    maximumProfile, cluster, ray, false);
                backgroundBins.insert(static_cast<uint16_t>(std::round(
                    isacDelaySamples(delayNs, 1.0e9f))));
            }
        }
    }
    require(backgroundBins.size() == 72,
        "Worst-case UMa NLOS background must expose all 72 distinct delay bins");
    require(backgroundBins.size() <= ISAC_NUM_REFERENCE_POINTS * ISAC_BG_MAX_TAPS,
        "ISAC background capacity is smaller than the maximum UMa NLOS profile");
}

/** Reuse the native ISAC fixture for moving-target continuity and transition storage. */
std::vector<float> isacContinuousFading(SimConfig sim, SystemLevelConfig system, ExternalConfig external)
{
    using Access = gpu3gppchan::SlsRollbackTestAccess;
    system.scenario = Scenario::UMa;
    system.disable_small_scale_fading = 0;
    system.enable_per_tti_lsp = 0;
    system.force_los_prob[0] = system.force_los_prob[1] = 1.0f;
    system.st_override_k_db = 0.0f;
    external.cell_config[0].loc.z = 25.0f;
    external.st_config[0].velocity[0] = 10.0f;
    Access::Channel channel{&sim, &system, &external, 42, nullptr};
    require(Access::targetLink(channel).incident.clusters.ray_phi_AOA.back().empty() ==
        (system.isac_allocation_mode == 0), "ISAC allocation mode did not select initial ray storage");
    std::vector<float> output;
    const auto captureCir = [&] {
        output.push_back(channel.getCirNtaps()[0]);
        for (size_t tap = 0; tap < channel.getCirNtaps()[0]; ++tap) {
            output.push_back(channel.getCirCoe()[tap].x);
            output.push_back(channel.getCirCoe()[tap].y);
        }
    };
    channel.run(0.0, 1, {0}, {{0}});
    captureCir();
    const auto initial = Access::targetLink(channel);
    auto previous = initial.coupled_paths;
    require(previous.size() > 1, "Continuity case needs diffuse target paths");
    bool dopplerChanged = false;
    for (int step = 1; step <= 2; ++step) {
        // K = 1 -> 10 -> 1 in linear units also detects cumulative power scaling.
        system.st_override_k_db = step == 1 ? 10.0f : 0.0f;
        Access::targetVelocity(channel, 10.0f * static_cast<float>(step + 1));
        const double time = 0.05 * step;
        channel.run(time, 1, {0}, {{0}});
        captureCir();
        const auto& current = Access::targetLink(channel);
        near(current.incident.ricean_k, system.st_override_k_db, 0.0, "Target K did not change");
        require(current.incident.clusters.cluster_powers == initial.incident.clusters.cluster_powers &&
            current.scattered.clusters.cluster_powers == initial.scattered.clusters.cluster_powers &&
            current.incident.clusters.nlos_ray_coupling == initial.incident.clusters.nlos_ray_coupling &&
            current.scattered.clusters.nlos_ray_coupling == initial.scattered.clusters.nlos_ray_coupling &&
            current.coupled_paths.size() == previous.size(), "Compatible update redrew target clusters");
        require(current.incident.clusters.cluster_delays_ns == initial.incident.clusters.cluster_delays_ns &&
            current.scattered.clusters.cluster_delays_ns == initial.scattered.clusters.cluster_delays_ns,
            "Compatible update changed target cluster delays");
        require(current.incident.clusters.ray_phi_AOA == initial.incident.clusters.ray_phi_AOA &&
            current.incident.clusters.ray_phi_AOD == initial.incident.clusters.ray_phi_AOD &&
            current.incident.clusters.ray_theta_ZOA == initial.incident.clusters.ray_theta_ZOA &&
            current.incident.clusters.ray_theta_ZOD == initial.incident.clusters.ray_theta_ZOD &&
            current.scattered.clusters.ray_phi_AOA == initial.scattered.clusters.ray_phi_AOA &&
            current.scattered.clusters.ray_phi_AOD == initial.scattered.clusters.ray_phi_AOD &&
            current.scattered.clusters.ray_theta_ZOA == initial.scattered.clusters.ray_theta_ZOA &&
            current.scattered.clusters.ray_theta_ZOD == initial.scattered.clusters.ray_theta_ZOD,
            "Compatible update changed target diffuse-ray angles");
        for (std::size_t i = 0; i < previous.size(); ++i) {
            const auto& before = previous[i];
            const auto& after = current.coupled_paths[i];
            require(std::tie(after.c_inc, after.r_inc, after.c_sca, after.r_sca, after.rcs_sigma_s,
                        after.spst_xpr, after.spst_phase_theta_theta, after.spst_phase_theta_phi,
                        after.spst_phase_phi_theta, after.spst_phase_phi_phi) ==
                    std::tie(before.c_inc, before.r_inc, before.c_sca, before.r_sca, before.rcs_sigma_s,
                        before.spst_xpr, before.spst_phase_theta_theta, before.spst_phase_theta_phi,
                        before.spst_phase_phi_theta, before.spst_phase_phi_phi),
                "Compatible update redrew target path randomness");
            near(std::remainder(after.doppler_cycles - before.doppler_cycles -
                    before.previous_doppler_hz * (time - before.phase_ref_time), 1.0),
                0.0, 1.0e-12, "Target phase jumped at a Doppler update");
            dopplerChanged |= after.previous_doppler_hz != before.previous_doppler_hz;
            const auto scale = [step](bool specular) {
                return step == 2 ? 1.0 : specular ? 20.0 / 11.0 : 2.0 / 11.0;
            };
            const double expected = initial.coupled_paths[i].path_power *
                (static_cast<double>(after.rcs) / initial.coupled_paths[i].rcs) *
                scale(after.incident_specular) * scale(after.scattered_specular);
            require(expected > 0.0, "Continuity case has no target path power");
            near(after.path_power / expected, 1.0, 3.0e-6, "Target power did not follow both K factors");
        }
        previous = current.coupled_paths;
    }
    require(dopplerChanged, "Continuity case did not change Doppler");
    double time = 0.15;
    for (const float los : {0.0f, 1.0f, 0.0f}) {
        const auto capacity = Access::targetRayCapacity(channel);
        const auto coupling = Access::targetCoupling(channel);
        const auto clusters = Access::targetLink(channel).incident.clusters.n_clusters;
        system.force_los_prob[0] = system.force_los_prob[1] = los;
        channel.reset();
        channel.run(time, 1, {0}, {{0}});
        captureCir();
        require(Access::targetLink(channel).incident.los_ind == static_cast<uint8_t>(los) &&
            Access::targetCoupling(channel) != coupling, "Reset did not renew the target realization");
        require(los != 0.0f || Access::targetLink(channel).incident.clusters.n_clusters > clusters,
            "Transition case did not grow cluster storage");
#if defined(__linux__)
        const auto allocations = Access::targetUpdateAllocations(channel);
        require(system.isac_allocation_mode == 0 || allocations == 0,
            "Preallocated target update after a transition allocated");
        require(Access::targetUpdateAllocations(channel) == 0,
            "Compatible target update did not reuse grown storage");
#endif
        require(Access::targetRayCapacity(channel) >= capacity, "Target transition released ray capacity");
        time += 0.05;
    }
    return output;
}

/** Exercise native capability errors and actual CIR/CFR writes in all memory modes. */
void isacOutputMemory()
{
    SimConfig sim{};
    sim.cpu_only_mode = 1;
    sim.center_freq_hz = 6.0e9f;
    sim.n_prb = sim.n_prbg = 1;
    sim.fft_size = 128;
    sim.n_snapshot_per_slot = 1;
    sim.run_mode = 2;
    SystemLevelConfig system{};
    system.scenario = Scenario::UMa;
    system.n_site = system.n_sector_per_site = 1;
    system.n_ut = 2;
    system.isac_type = 1;
    system.n_st = 0;
    system.force_indoor_ratio = 0.0f;
    system.force_ut_speed[0] = system.force_ut_speed[1] = 0.0f;
    system.o2i_building_penetr_loss_ind = 0;
    system.disable_small_scale_fading = system.disable_pl_shadowing = 1;
    system.enable_propagation_delay = 0;
    system.spatial_consistency_level = 0;
    system.allow_model_extrapolation = 0;
    ExternalConfig external{};
    AntPanelConfig panel{};
    panel.nAnt = panel.nAntPort = 1;
    panel.antModel = 0;
    panel.antPolarAngles[0] = 0.0f;
    for (auto& dimension : panel.antSize) { dimension = 1; }
    external.ant_panel_config = {panel};
    CellParam cell{};
    cell.loc = Coordinate{0.0f, 0.0f, 25.0f};
    cell.monostatic_ind = 1;
    external.cell_config = {cell};
    for (uint32_t uid = 0; uid < system.n_ut; ++uid) {
        UtParamCfg ut{};
        ut.uid = uid;
        ut.loc = Coordinate{100.0f + static_cast<float>(uid), 0.0f, 1.5f};
        ut.outdoor_ind = 1;
        external.ut_config.push_back(ut);
    }
    using Channel = gpu3gppchan::slsChan<float, cuComplex>;
    for (const auto& capability : {std::pair{2, 1}, std::pair{2, 0}, std::pair{1, 0}}) {
        system.isac_type = static_cast<uint8_t>(capability.first);
        sim.cpu_only_mode = capability.second;
        bool rejected = false;
        try { Channel channel{&sim, &system, &external, 42, nullptr}; }
        catch (const std::invalid_argument& error) {
            const std::string_view expected = capability.first == 2
                ? "TRP monostatic sensing only" : "cpu_only_mode=1";
            rejected = std::string_view{error.what()}.find(expected) != std::string_view::npos;
        }
        require(rejected, "Zero-target sensing bypassed its native capability restrictions");
    }
    system.isac_type = 1;
    sim.cpu_only_mode = 1;
    system.n_sector_per_site = 3;
    external.cell_config.assign(3, cell);
    for (size_t cid = 0; cid < external.cell_config.size(); ++cid) {
        external.cell_config[cid].cid = static_cast<uint16_t>(cid);
    }
    bool multipleCellsRejected = false;
    try { Channel channel{&sim, &system, &external, 42, nullptr}; }
    catch (const std::invalid_argument& error) {
        multipleCellsRejected = std::string_view{error.what()}.find("one sensing cell only") !=
            std::string_view::npos;
    }
    require(multipleCellsRejected, "Zero-target sensing bypassed its single-cell restriction");
    system.n_sector_per_site = 1;
    external.cell_config.resize(1);
    constexpr size_t maxTaps = ISAC_NUM_REFERENCE_POINTS * ISAC_BG_MAX_TAPS;
    for (const int mode : {0, 1, 2}) {
        sim.internal_memory_mode = mode;
        Channel channel{&sim, &system, &external, 42, nullptr};
        std::vector<cuComplex> coefficients(2 * maxTaps);
        std::vector<uint16_t> delays(2 * maxTaps), counts(2);
        std::vector<cuComplex> cfr(2 * 12);
        std::vector<cuComplex*> coefficientOutputs{coefficients.data()};
        std::vector<uint16_t*> delayOutputs{delays.data()}, countOutputs{counts.data()};
        if (mode == 0) {
            for (const int missing : {0, 1, 2, 3}) {
                bool rejected = false;
                try {
                    channel.run(1.0f, 1, {0}, {{0, 1}}, {}, {},
                        missing == 3 ? std::vector<cuComplex*>{} :
                            missing == 0 ? std::vector<cuComplex*>{nullptr} : coefficientOutputs,
                        missing == 3 ? std::vector<uint16_t*>{} :
                            missing == 1 ? std::vector<uint16_t*>{nullptr} : delayOutputs,
                        missing == 3 ? std::vector<uint16_t*>{} :
                            missing == 2 ? std::vector<uint16_t*>{nullptr} : countOutputs);
                } catch (const std::invalid_argument& error) {
                    rejected = std::string_view{error.what()}.find("requires CIR coefficients") !=
                        std::string_view::npos;
                }
                require(rejected, "External monostatic sensing accepted incomplete CIR outputs");
            }
        } else {
            coefficientOutputs.clear();
            delayOutputs.clear();
            countOutputs.clear();
        }
        channel.run(0.0f, 1, {0}, {{0, 1}}, {}, {}, coefficientOutputs,
            delayOutputs, countOutputs, mode == 2 ? std::vector<cuComplex*>{}
                                                : std::vector<cuComplex*>{cfr.data()});
        const auto powers = gpu3gppchan::SlsRollbackTestAccess::backgroundPowers(channel);
        require(std::get<0>(powers), "Successful monostatic run did not publish RP powers");
        bool geometryRejected = false;
        try {
            channel.run(1.0f, 1, {0}, {{0, 1}},
                {Coordinate{6000.0f, 0.0f, 1.5f}, Coordinate{6001.0f, 0.0f, 1.5f}}, {},
                coefficientOutputs, delayOutputs, countOutputs,
                mode == 2 ? std::vector<cuComplex*>{} : std::vector<cuComplex*>{cfr.data()});
        } catch (const std::invalid_argument& error) {
            geometryRejected = std::string_view{error.what()}.find(
                "Link distance is outside scenario model applicability") != std::string_view::npos;
        }
        require(geometryRejected, "Monostatic update accepted out-of-range geometry");
        require(gpu3gppchan::SlsRollbackTestAccess::backgroundPowers(channel) == powers,
            "Rejected geometry discarded calibration powers for the unchanged sensing CIR");
        const auto* cir = channel.getCirCoe();
        const auto* tapCounts = channel.getCirNtaps();
        const auto* frequency = channel.getFreqChanSc();
        require(cir != nullptr && tapCounts != nullptr && frequency != nullptr,
            "A supported memory mode did not expose populated CIR/CFR outputs");
        for (size_t ue = 0; ue < 2; ++ue) {
            require(tapCounts[ue] == 1, "Coincident zero-delay RP paths did not share a CIR bin");
            // Three unit-amplitude RPs, one theta-polarized isotropic element,
            // no pathloss or propagation phase: CIR = 3 at delay 0,
            // and its frequency response is 3 at every subcarrier for both rows.
            near(cir[ue * maxTaps].x, 3.0, 1.0e-5, "Monostatic CIR row is missing RP power");
            near(cir[ue * maxTaps].y, 0.0, 1.0e-5, "Monostatic CIR has an unexpected phase");
        }
        for (size_t sc = 0; sc < cfr.size(); ++sc) {
            near(frequency[sc].x, 3.0, 1.0e-5, "Monostatic CFR did not use the selected output row");
            near(frequency[sc].y, 0.0, 1.0e-5, "Monostatic CFR has an unexpected phase");
        }
        if (mode == 2) {
            gpu3gppchan::SlsRollbackTestAccess::clearBackgroundBins(channel);
            channel.saveSlsChanToH5File("_background_capacity");
            const char* fileName = "slsChanData_1sites_2uts_background_capacity_seed42.h5";
            const hid_t file = H5Fopen(fileName, H5F_ACC_RDONLY, H5P_DEFAULT);
            const hid_t dataset = H5Dopen2(file,
                "topology/isacBackgroundLinks/calibrationPaths/delay_ns", H5P_DEFAULT);
            const hid_t space = dataset >= 0 ? H5Dget_space(dataset) : -1;
            const hssize_t paths = space >= 0 ? H5Sget_simple_extent_npoints(space) : -1;
            if (space >= 0) { H5Sclose(space); }
            if (dataset >= 0) { H5Dclose(dataset); }
            if (file >= 0) { H5Fclose(file); }
            std::remove(fileName);
            require(paths == 3, "Background calibration discarded model paths absent from packed CIR");
#if defined(__linux__)
            failCalibrationWrite = true;
            calibrationWriteFailed = false;
            bool exportRejected = false;
            try { channel.saveSlsChanToH5File("_background_capacity"); }
            catch (const std::runtime_error& error) {
                exportRejected = std::string_view{error.what()}.find("Failed to save HDF5 file:") == 0;
            }
            failCalibrationWrite = false;
            require(calibrationWriteFailed && exportRejected,
                "Failed calibration path write was reported as a successful export");
            channel.saveSlsChanToH5File("_background_capacity");
            std::remove(fileName);
#endif
            auto larger = external;
            larger.ant_panel_config[0].nAnt = larger.ant_panel_config[0].nAntPort = 2;
            larger.ant_panel_config[0].antSize[2] = 2;
#if defined(__linux__)
            recoveryAllocationFault = {true, 2 * sizeof(activeLink<cuComplex>), 0, false};
#endif
            try { channel.setup(&larger); }
            catch (...) {
#if defined(__linux__)
                recoveryAllocationFault.enabled = false;
#endif
                throw;
            }
#if defined(__linux__)
            recoveryAllocationFault.enabled = false;
            require(!recoveryAllocationFault.fired, "setup allocated a row snapshot after replacing buffers");
#endif
            require(gpu3gppchan::SlsRollbackTestAccess::internalViewsBound(channel),
                "setup did not rebind per-cell views to the replacement buffers");
            require(channel.getCirCoe() != nullptr && channel.getCirNtaps()[0] == 0,
                "setup growth left stale published CIR views");
            channel.run(1.0, 1, {0}, {{0, 1}});
        }
    }

    // RMa's generated NLOS applicability check occurs after proposal publication;
    // a rejected communication update must not redraw the target's same-drop coupling.
    system.scenario = Scenario::RMa;
    system.isac_disable_background = 1;
    system.force_los_prob[0] = system.force_los_prob[1] = 0.0f;
    system.n_st = 1;
    external.cell_config[0].loc.z = 35.0f;
    StParam target{};
    target.loc = Coordinate{200.0f, 0.0f, 50.0f};
    target.spst_configs.resize(1);
    external.st_config = {target};
    Channel channel{&sim, &system, &external, 42, nullptr};
    channel.run(0.0, 1, {0}, {{0}});
    const auto coupling = gpu3gppchan::SlsRollbackTestAccess::targetCoupling(channel);
    require(!coupling.empty() && !coupling.front().empty(), "ISAC retry case has no target coupling");
    bool rejected = false;
    try {
        channel.run(1.0, 1, {0}, {{0}},
            {Coordinate{6000.0f, 0.0f, 1.5f}, Coordinate{6001.0f, 0.0f, 1.5f}});
    } catch (const std::invalid_argument& error) {
        rejected = std::string_view{error.what()} ==
            "RMa NLOS distance exceeds 5 km; set allow_model_extrapolation=1 for distant cross-links";
    }
    require(rejected, "ISAC retry case did not reach the generated NLOS rejection");
    sim.center_freq_hz = 0.0f;
    bool targetRejected = false;
    try { channel.run(1.0, 1, {0}, {{0}}); }
    catch (const std::invalid_argument& error) {
        targetRejected = std::string_view{error.what()} ==
            "center_freq_hz must be positive for ISAC channel model";
    }
    sim.center_freq_hz = 6.0e9f;
    require(targetRejected && gpu3gppchan::SlsRollbackTestAccess::targetCoupling(channel) == coupling,
        "Rejected target geometry rebuild discarded the published coupling");
    channel.run(1.0, 1, {0}, {{0}});
    require(gpu3gppchan::SlsRollbackTestAccess::targetCoupling(channel) == coupling,
        "Rejected same-drop retry changed Option-2 target coupling");
    // Generate moved target links successfully, then reject their delay during rendering.
    const auto targetState = gpu3gppchan::SlsRollbackTestAccess::targetState(channel);
    gpu3gppchan::SlsRollbackTestAccess::targetVelocity(channel, 100000.0f);
    system.allow_model_extrapolation = 1;
    system.enable_propagation_delay = 1;
    sim.sc_spacing_hz = 1.0e6f;
    bool delayRejected = false;
    try { channel.run(2.0, 1, {0}, {{0}}); }
    catch (const std::overflow_error& error) {
        delayRejected = std::string_view{error.what()}.find("delay") != std::string_view::npos;
    }
    require(delayRejected && gpu3gppchan::SlsRollbackTestAccess::targetState(channel) == targetState,
        "Post-generation rejection published target geometry from a failed slot");
    gpu3gppchan::SlsRollbackTestAccess::targetVelocity(channel, 0.0f);
    system.enable_propagation_delay = 0;
    sim.sc_spacing_hz = 30000.0f;
    channel.run(1.5, 1, {0}, {{0}});
    channel.reset();
    channel.run(2.0, 1, {0}, {{0}});
    require(gpu3gppchan::SlsRollbackTestAccess::targetCoupling(channel) != coupling,
        "A new drop reused the previous drop's Option-2 coupling");
    const auto adaptive = isacContinuousFading(sim, system, external);
    system.isac_allocation_mode = 1;
    require(isacContinuousFading(sim, system, external) == adaptive,
        "ISAC allocation modes produced different CIR coefficients");
    system.isac_allocation_mode = 2;
    bool modeRejected = false;
    try { Channel invalid{&sim, &system, &external, 42, nullptr}; }
    catch (const std::invalid_argument& error) {
        modeRejected = std::string_view{error.what()}.find("isac_allocation_mode") != std::string_view::npos;
    }
    require(modeRejected, "Native constructor accepted an invalid ISAC allocation mode");
}

void penetration()
{
    auto oneDraw = [](std::uint8_t building, std::uint8_t car, bool outdoor) {
        std::mt19937 random{42};
        std::uniform_real_distribution<float> uniform;
        std::normal_distribution<float> normal;
        return calPenetrLos(Scenario::RMa, outdoor, 3.5e9f, 5.0f, -1.0f,
            building, car, random, uniform, normal);
    };
    require(oneDraw(1, 0, false) != 0.0f, "RMa indoor building loss was disabled by the car setting");
    near(oneDraw(1, 0, false), oneDraw(1, 3, false), 0.0, "RMa building loss depends on car setting");
    near(oneDraw(0, 1, false), 0.0, 0.0, "RMa building disable setting ignored");
    for (const std::uint8_t building : {std::uint8_t{2}, std::uint8_t{3}}) {
        for (const bool outdoor : {false, true}) {
            bool rejected = false;
            try { (void)oneDraw(building, 0, outdoor); }
            catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "RMa accepted mixed/high-loss building settings");
        }
        for (const Scenario scenario : {Scenario::UMa, Scenario::UMi}) {
            std::mt19937 random{42};
            std::uniform_real_distribution<float> uniform;
            std::normal_distribution<float> normal;
            require(std::isfinite(calPenetrLos(scenario, false, 3.5e9f, 5.0f, -1.0f,
                building, 0, random, uniform, normal)), "UMa/UMi rejected a supported building-loss model");
        }
    }

    for (std::uint8_t car : {std::uint8_t{1}, std::uint8_t{2}, std::uint8_t{3}}) {
        std::mt19937 random{1234};
        std::uniform_real_distribution<float> uniform;
        std::normal_distribution<float> normal;
        double sum = 0.0;
        double squares = 0.0;
        constexpr int samples = 20000;
        for (int i = 0; i < samples; ++i) {
            const auto loss = calPenetrLos(Scenario::RMa, true, 3.5e9f, 0.0f, -1.0f,
                1, car, random, uniform, normal);
            sum += loss;
            squares += loss * loss;
        }
        const double mean = sum / samples;
        const double deviation = std::sqrt(squares / samples - mean * mean);
        // Clause 7.4.3.2: basic N(9,5^2), metallized N(20,5^2).
        near(mean, car == 1 ? 9.0 : car == 2 ? 14.5 : 20.0, 0.25, "Car-loss mean");
        near(deviation, car == 2 ? std::sqrt(55.25) : 5.0, 0.25, "Car-loss standard deviation");
    }
}

// Invalid RMa settings must fail before topology, antenna setup, or CRN work,
// including an all-outdoor drop, disabled shadowing, and an empty UE list.
void rmaBuildingConfiguration()
{
    for (const int cpuOnly : {0, 1}) {
        SimConfig sim{};
        sim.cpu_only_mode = cpuOnly;
        for (const std::uint8_t building : {std::uint8_t{2}, std::uint8_t{3}}) {
            for (const std::uint32_t uts : {0U, 1U}) {
                SystemLevelConfig system{};
                system.scenario = Scenario::RMa;
                system.n_site = 1;
                system.n_sector_per_site = 1;
                system.n_ut = uts;
                system.force_indoor_ratio = 0.0f;
                system.disable_pl_shadowing = 1;
                system.o2i_building_penetr_loss_ind = building;
                bool rejected = false;
                try {
                    gpu3gppchan::slsChan<float, cuComplex> channel{&sim, &system, nullptr, 42, nullptr};
                } catch (const std::invalid_argument& error) {
                    const std::string message{error.what()};
                    rejected = message.find("o2i_building_penetr_loss_ind=" + std::to_string(building)) !=
                            std::string::npos &&
                        message.find("TR 38.901 clause 7.4.3.1") != std::string::npos;
                }
                require(rejected, "Invalid RMa building-loss setting reached channel setup");
            }
        }
    }
}

// Weak-cluster pruning uses a 25 dB diffuse-power cutoff before LOS K-factor
// reweighting. Reuse each seed to compare retained counts and strongest pairs.
void clusterPruningBeforeKFactor()
{
    for (std::uint32_t seed = 0; seed < 64; ++seed) {
        std::array<std::uint16_t, 2> counts{};
        std::array<std::array<std::uint16_t, 2>, 2> strongest{};
        for (int k = 0; k < 2; ++k) {
            std::mt19937 random{seed};
            std::uniform_real_distribution<float> uniform;
            std::normal_distribution<float> normal;
            std::array<float, 12> delays{};
            std::array<float, 12> powers{};
            counts[k] = 12;
            genClusterDelayAndPower(100.0f, 2.5f, 1, counts[k], k == 0 ? 0.0f : 30.0f,
                3.0f, 1, delays.data(), powers.data(), strongest[k].data(), random, uniform, normal);
        }
        // V19 Step 6 thresholds eq. 7.5-6 powers; K cannot change the retained
        // cluster set or the strongest diffuse-cluster selection.
        require(counts[0] == counts[1], "LOS pruning depends on K-factor");
        require(strongest[0] == strongest[1], "Strongest diffuse clusters depend on K-factor");
    }
}

// Compare the CPU FFT filter with a direct DFT on a rectangular embedding.
// Generate the reference noise with the field's existing seed/identity contract.
void cpuFftReference()
{
    using namespace gpu3gppchan::detail;
    constexpr std::uint32_t NX = 8;
    constexpr std::uint32_t NY = 16;
    constexpr std::uint32_t COUNT = NX * NY;
    constexpr double TWO_PI = 6.28318530717958647692;
    constexpr float DISTANCE = 0.125f;
    auto config = smallFieldConfig();
    config.minX = config.minY = 0.0f;
    config.maxX = 2.0f;
    config.maxY = 4.0f;
    config.sites = 1;
    config.distances = {{{DISTANCE}, {DISTANCE}, {DISTANCE}}};
    config.seed = 42;
    SpatialCrnFields fields{std::move(config)};
    fields.regenerate(3, {0});
    std::seed_seq sequence{42U, 3U, crnFieldId(0, 0, CrnCategory::nlos, 0)};
    std::mt19937 random{sequence};
    std::normal_distribution<double> normal;
    std::array<double, COUNT> noise{};
    for (auto& value : noise) { value = normal(random); }
    std::array<std::complex<double>, COUNT> filtered{};
    for (std::uint32_t ky = 0; ky < NY; ++ky) {
        for (std::uint32_t kx = 0; kx < NX; ++kx) {
            std::complex<double> spectrum{};
            std::complex<double> noiseSpectrum{};
            for (std::uint32_t y = 0; y < NY; ++y) {
                for (std::uint32_t x = 0; x < NX; ++x) {
                    const double dx = std::min(x, NX - x);
                    const double dy = std::min(y, NY - y);
                    const auto phase = std::polar(1.0, -TWO_PI *
                        (static_cast<double>(kx * x) / NX + static_cast<double>(ky * y) / NY));
                    spectrum += std::exp(-std::hypot(dx, dy) / DISTANCE) * phase;
                    noiseSpectrum += noise[y * NX + x] * phase;
                }
            }
            near(spectrum.imag(), 0.0, 1e-12, "Direct covariance spectrum is not real");
            require(spectrum.real() > 0.0, "Direct covariance spectrum is not positive");
            filtered[ky * NX + kx] = noiseSpectrum * std::sqrt(spectrum.real());
        }
    }
    for (std::uint32_t y = 0; y < 5; ++y) {
        for (std::uint32_t x = 0; x < 3; ++x) {
            std::complex<double> expected{};
            for (std::uint32_t ky = 0; ky < NY; ++ky) {
                for (std::uint32_t kx = 0; kx < NX; ++kx) {
                    expected += filtered[ky * NX + kx] * std::polar(1.0, TWO_PI *
                        (static_cast<double>(kx * x) / NX + static_cast<double>(ky * y) / NY));
                }
            }
            near(fields.sample(0, CrnCategory::nlos, 1.5f, static_cast<float>(x), static_cast<float>(y))[0],
                expected.real() / COUNT, 2e-6, "CPU FFT differs from direct rectangular DFT");
        }
    }
}

struct Moments final {
    double x{}, y{}, xx{}, yy{}, xy{};
    int count{};
    void add(double a, double b) { x += a; y += b; xx += a*a; yy += b*b; xy += a*b; ++count; }
    [[nodiscard]] double correlation() const
    {
        return (xy - x*y/count) / std::sqrt((xx - x*x/count)*(yy - y*y/count));
    }
};

__global__ void sampleFields(gpu3gppchan::detail::CrnView view, float* output)
{
    const auto site = threadIdx.x;
    if (site >= SITE_COUNT) { return; }
    auto* values = output + site * SAMPLES_PER_SITE;
    values[0] = view.sample(site, CrnCategory::nlos, 1.5f, 0, 0.0f, 0.0f);
    values[1] = view.sample(site, CrnCategory::nlos, 1.5f, 0, 4.0f, 0.0f, 1);
    values[2] = view.sample(site, CrnCategory::nlos, 1.5f, 0, 0.0f, 4.0f, 2);
    values[3] = view.sample(site, CrnCategory::nlos, 1.5f, 0, 3.0f, 3.0f, 3);
    values[4] = view.sample(site, CrnCategory::indoor, 1.5f, 0, 0.0f, 0.0f);
    values[5] = view.sample(site, CrnCategory::indoor, 13.5f, 0, 0.0f, 0.0f);
    values[6] = view.sample(site, CrnCategory::nlos, 1.5f, 1, 0.0f, 0.0f);
    values[7] = view.sample(site, CrnCategory::nlos, 1.5f, 0, 0.5f, 0.5f);
    // Deliberately bypass host floor validation. Encode the sentinel checks as
    // a finite flag so repeatability comparisons still include every sample.
    values[8] = isnan(view.sample(site, CrnCategory::indoor, 6142.5f, 0, 0.0f, 0.0f)) &&
        isnan(view.sample(site, CrnCategory::indoor, -1.0f, 0, 0.0f, 0.0f)) &&
        isnan(view.sample(site, CrnCategory::indoor, 6144.0f, 0, 0.0f, 0.0f)) &&
        isnan(view.sample(site, CrnCategory::indoor, nanf(""), 0, 0.0f, 0.0f)) ? 1.0f : 0.0f;
}

class GpuSamples final {
public:
    explicit GpuSamples(bool enabled) : enabled_(enabled)
    {
        if (!enabled_) { return; }
        try {
            CHECK_CURESULT(cuDevicePrimaryCtxSetFlags(0, CU_CTX_SCHED_SPIN));
            CHECK_CURESULT(cuDevicePrimaryCtxRetain(&context_, 0));
            CHECK_CURESULT(cuCtxSetCurrent(context_));
            CHECK_CURESULT(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
            require(!gpu3gppchan::detail::isImplicitCrnStreamHandle(
                reinterpret_cast<std::uintptr_t>(stream_)),
                "GPU generation predicate rejected an explicit non-blocking stream");
            CHECK_CURESULT(cuMemAlloc(&buffer_, sizeof(Samples)));
            CHECK_CURESULT(cuMemAllocHost(&hostBuffer_, sizeof(Samples)));
            CHECK_CUDAERROR(cudaGetFuncBySymbol(&sample_, reinterpret_cast<const void*>(sampleFields)));
        } catch (...) {
            release();
            throw;
        }
    }
    ~GpuSamples() noexcept { release(); }
    GpuSamples(const GpuSamples&) = delete;
    GpuSamples& operator=(const GpuSamples&) = delete;
    GpuSamples(GpuSamples&&) = delete;
    GpuSamples& operator=(GpuSamples&&) = delete;
    [[nodiscard]] CUstream stream() const noexcept { return stream_; }
    [[nodiscard]] Samples read(SpatialCrnFields& fields) const
    {
        Samples values{};
        if (enabled_) {
            auto view = fields.deviceView();
            auto* output = reinterpret_cast<float*>(buffer_);
            void* arguments[] = {&view, &output};
            CHECK_CURESULT(cuLaunchKernel(sample_, 1, 1, 1, 32, 1, 1, 0, stream_, arguments, nullptr));
            CHECK_CURESULT(cuMemcpyDtoHAsync(hostBuffer_, buffer_, sizeof(values), stream_));
            CHECK_CURESULT(cuStreamSynchronize(stream_));
            std::memcpy(values.data(), hostBuffer_, sizeof(values));
        } else {
            for (std::uint32_t site = 0; site < SITE_COUNT; ++site) {
                auto* v = values.data() + site * SAMPLES_PER_SITE;
                v[0] = fields.sample(site, CrnCategory::nlos, 1.5f, 0.0f, 0.0f)[0];
                v[1] = fields.sample(site, CrnCategory::nlos, 1.5f, 4.0f, 0.0f, 1)[0];
                v[2] = fields.sample(site, CrnCategory::nlos, 1.5f, 0.0f, 4.0f, 2)[0];
                v[3] = fields.sample(site, CrnCategory::nlos, 1.5f, 3.0f, 3.0f, 3)[0];
                v[4] = fields.sample(site, CrnCategory::indoor, 1.5f, 0.0f, 0.0f)[0];
                v[5] = fields.sample(site, CrnCategory::indoor, 13.5f, 0.0f, 0.0f)[0];
                v[6] = fields.sample(site, CrnCategory::nlos, 1.5f, 0.0f, 0.0f)[1];
                v[7] = fields.sample(site, CrnCategory::nlos, 1.5f, 0.5f, 0.5f)[0];
                try { fields.validateFloor(6142.5f); }
                catch (const std::invalid_argument&) { v[8] = 1.0f; }
            }
        }
        return values;
    }
private:
    void release() noexcept
    {
        if (stream_) { CHECK_CURESULT_NOEXCEPT(cuStreamSynchronize(stream_)); }
        if (buffer_) { CHECK_CURESULT_NOEXCEPT(cuMemFree(buffer_)); }
        if (hostBuffer_) { CHECK_CURESULT_NOEXCEPT(cuMemFreeHost(hostBuffer_)); }
        if (stream_) { CHECK_CURESULT_NOEXCEPT(cuStreamDestroy(stream_)); }
        if (context_) { CHECK_CURESULT_NOEXCEPT(cuDevicePrimaryCtxRelease(0)); }
    }
    bool enabled_{};
    CUcontext context_{};
    CUstream stream_{};
    CUdeviceptr buffer_{};
    void* hostBuffer_{};
    CUfunction sample_{};
};

/** Copy valid public output values from either backend.
 * @param[in] data Public output pointer.
 * @param[in] count Number of initialized values to copy.
 * @param[in] gpu Whether the pointer addresses device memory.
 * @param[in] stream Channel stream to synchronize before reading the result.
 * @return Copied host values.
 */
template <typename T>
[[nodiscard]] std::vector<T> rollbackOutput(const T* data, std::size_t count,
                                           bool gpu, CUstream stream)
{
    std::vector<T> result(count);
    if (gpu) {
        CHECK_CURESULT(cuMemcpyDtoHAsync(result.data(), reinterpret_cast<CUdeviceptr>(data),
            count * sizeof(T), stream));
        CHECK_CURESULT(cuStreamSynchronize(stream));
    } else { std::copy_n(data, count, result.data()); }
    return result;
}

/** Compare modeled fields and valid CIR/CFR samples without reading struct padding.
 * @param[in,out] actual Channel that rejected an update and retried.
 * @param[in,out] control Matched channel that never attempted the rejected update.
 * @param[in] gpu Whether the channels use device memory.
 * @param[in] stream Stream shared by both channels.
 */
void sameRollbackOutput(gpu3gppchan::slsChan<float, cuComplex>& actual,
                        gpu3gppchan::slsChan<float, cuComplex>& control,
                        bool gpu, CUstream stream)
{
    const auto equalFloat = [](float x, float y) {
        return std::isfinite(x) && std::isfinite(y) &&
            std::abs(x - y) <= 1.0e-12f + 1.0e-5f * std::max(std::abs(x), std::abs(y));
    };
    const auto linkValues = [](const LinkParams& link) {
        return std::array<float, 25>{link.d2d, link.d2d_in, link.d2d_out,
            link.d3d, link.d3d_in, link.d3d_out, link.phi_LOS_AOD, link.theta_LOS_ZOD,
            link.phi_LOS_AOA, link.theta_LOS_ZOA, static_cast<float>(link.losInd),
            link.pathloss, link.SF, link.K, link.DS, link.ASD, link.ASA,
            link.mu_lgZSD, link.sigma_lgZSD, link.mu_offset_ZOD, link.ZSD,
            link.ZSA, link.delta_tau, link.h_e, link.d3d_los_phase};
    };
    for (std::uint32_t i = 0; i < actual.getNumLinks(); ++i) {
        const auto aValues = linkValues(actual.getLinkParamsHost()[i]);
        const auto bValues = linkValues(control.getLinkParamsHost()[i]);
        require(std::equal(aValues.begin(), aValues.end(), bValues.begin(), equalFloat),
            "Retry changed finite large-scale parameters");
        const auto& a = actual.getClusterParamsHost()[i];
        const auto& b = control.getClusterParamsHost()[i];
        require(a.nCluster == b.nCluster && a.nRayPerCluster == b.nRayPerCluster &&
            std::equal(a.strongest2clustersIdx, a.strongest2clustersIdx + 2,
                       b.strongest2clustersIdx), "Retry changed cluster dimensions/selection");
        for (const auto field : {&ClusterParams::delays, &ClusterParams::powers,
                 &ClusterParams::phi_n_AoA, &ClusterParams::phi_n_AoD,
                 &ClusterParams::theta_n_ZOD, &ClusterParams::theta_n_ZOA}) {
            require(std::equal(a.*field, (a.*field) + a.nCluster, b.*field, equalFloat),
                "Retry changed cluster delays, powers, or angles");
        }
        const auto rays = static_cast<std::size_t>(a.nCluster) * a.nRayPerCluster;
        for (const auto field : {&ClusterParams::xpr, &ClusterParams::phi_n_m_AoA,
                 &ClusterParams::phi_n_m_AoD, &ClusterParams::theta_n_m_ZOD,
                 &ClusterParams::theta_n_m_ZOA}) {
            require(std::equal(a.*field, (a.*field) + rays, b.*field, equalFloat),
                "Retry changed ray parameters");
        }
        require(std::equal(a.randomPhases, a.randomPhases + rays * 4, b.randomPhases, equalFloat),
            "Retry changed single-sector ray phases");
    }
    const auto nLinks = actual.getNumActiveLinks();
    require(nLinks == control.getNumActiveLinks() && nLinks == 2,
        "Retry did not publish both selected links");
    const auto counts = rollbackOutput(actual.getCirNtaps(), nLinks, gpu, stream);
    require(counts == rollbackOutput(control.getCirNtaps(), nLinks, gpu, stream),
        "Retry changed CIR tap counts");
    const auto aDelays = rollbackOutput(actual.getCirIndex(), nLinks * N_MAX_TAPS, gpu, stream);
    const auto bDelays = rollbackOutput(control.getCirIndex(), nLinks * N_MAX_TAPS, gpu, stream);
    const auto aCir = rollbackOutput(actual.getCirCoe(), nLinks * N_MAX_TAPS, gpu, stream);
    const auto bCir = rollbackOutput(control.getCirCoe(), nLinks * N_MAX_TAPS, gpu, stream);
    const auto aCfr = rollbackOutput(actual.getFreqChanPrbg(), nLinks, gpu, stream);
    const auto bCfr = rollbackOutput(control.getFreqChanPrbg(), nLinks, gpu, stream);
    const auto equalComplex = [](cuComplex x, cuComplex y) {
        return std::isfinite(x.x) && std::isfinite(x.y) &&
            std::isfinite(y.x) && std::isfinite(y.y) &&
            std::hypot(x.x - y.x, x.y - y.y) <=
                1.0e-12f + 1.0e-5f * std::max(std::hypot(x.x, x.y), std::hypot(y.x, y.y));
    };
    for (std::size_t link = 0; link < nLinks; ++link) {
        require(counts[link] > 0 && counts[link] <= N_MAX_TAPS, "Retry produced invalid CIR tap counts");
        for (std::size_t tap = 0; tap < counts[link]; ++tap) {
            const auto offset = link * N_MAX_TAPS + tap;
            require(aDelays[offset] == bDelays[offset], "Retry changed valid CIR delays");
            require(equalComplex(aCir[offset], bCir[offset]), "Retry changed finite CIR coefficients");
        }
        require(equalComplex(aCfr[link], bCfr[link]), "Retry changed finite CFR coefficients");
    }
}

/** Reject generated large-scale/cluster data and verify recovery against a control.
 * @param[in] gpu Select GPU generation instead of CPU generation.
 */
void rejectedUpdateRetry(bool gpu)
{
    using Channel = gpu3gppchan::slsChan<float, cuComplex>;
    using Access = gpu3gppchan::SlsRollbackTestAccess;
    GpuSamples sampler{gpu};
    SimConfig sim{};
    sim.cpu_only_mode = gpu ? 0 : 1;
    sim.internal_memory_mode = 2;
    sim.run_mode = 1;
    sim.n_prb = sim.n_prbg = sim.n_snapshot_per_slot = 1;
    SystemLevelConfig system{};
    system.scenario = Scenario::RMa;
    system.n_site = 2;
    system.n_sector_per_site = 1;
    system.n_ut = 300;
    system.force_indoor_ratio = 0.0f;
    system.force_los_prob[0] = system.force_los_prob[1] = 0.0f;
    system.force_ut_speed[0] = system.force_ut_speed[1] = 0.0f;
    system.o2i_building_penetr_loss_ind = system.o2i_car_penetr_loss_ind = 0;
    system.enable_propagation_delay = 0;
    system.enable_per_tti_lsp = 2;
    system.spatial_consistency_level = 0;
    system.allow_model_extrapolation = 0;
    ExternalConfig external{};
    external.ant_panel_config = {AntPanelConfig{1, 0}};
    for (std::uint32_t site = 0; site < system.n_site; ++site) {
        CellParam cell{};
        cell.cid = cell.siteId = site;
        cell.loc = Coordinate{1732.0f * static_cast<float>(site), 0.0f, 35.0f};
        external.cell_config.push_back(cell);
    }
    std::vector<Coordinate> validLocations;
    for (std::uint32_t uid = 0; uid < system.n_ut; ++uid) {
        UtParamCfg ut{uid, Coordinate{100.0f + static_cast<float>(uid), 0.0f, 1.5f}, 1, 0};
        ut.velocity[0] = 1.0f;
        ut.antPanelOrientation[0] = 90.0f;
        external.ut_config.push_back(ut);
        validLocations.push_back(ut.loc);
    }
    {
        // Public configurations accept one or three sectors. Exercise a future
        // larger validator bound without changing that supported API contract.
        auto sectorSystem = system;
        sectorSystem.n_site = sectorSystem.n_ut = 1;
        sectorSystem.n_sector_per_site = 3;
        auto sectorExternal = external;
        sectorExternal.ut_config.resize(1);
        sectorExternal.cell_config.resize(3, external.cell_config.front());
        for (std::uint32_t sector = 0; sector < 3; ++sector) {
            sectorExternal.cell_config[sector].cid = sector;
            sectorExternal.cell_config[sector].siteId = 0;
            sectorExternal.cell_config[sector].loc = external.cell_config.front().loc;
        }
        Channel channel{&sim, &sectorSystem, &sectorExternal, 42, sampler.stream()};
        channel.run(0.0f, 1);
        Access::validateClusters(channel, 4);
        require(channel.getNumActiveLinks() == 3, "Three-sector run did not publish every link");
        auto& phase = Access::cluster(channel, 0).randomPhases[
            (ClusterParams::MAX_SECTORS - 1) * ClusterParams::PHASE_SECTOR_STRIDE];
        const auto original = std::exchange(phase, std::numeric_limits<float>::quiet_NaN());
        bool rejected = false;
        try { Access::validateClusters(channel, 4); }
        catch (const std::runtime_error& error) {
            rejected = std::string_view{error.what()} == (gpu
                ? "GPU cluster generation produced invalid ray phases"
                : "CPU cluster generation produced invalid ray phases");
        }
        phase = original;
        require(rejected, "Four-sector validator skipped the final stored phase block");
    }
    for (const bool lateHostFailure : {false, true}) {
        if (gpu && lateHostFailure) { continue; }
#if !defined(__linux__)
        if (!gpu) { continue; } // Only the CPU allocation-failure injection needs Linux.
#endif
        Channel actual{&sim, &system, &external, 42, sampler.stream()};
        Channel control{&sim, &system, &external, 42, sampler.stream()};
        actual.run(1.0f, 1, {1}, {{299}});
        control.run(1.0f, 1, {1}, {{299}});
        const auto state = Access::capture(actual);
        const auto allocations = Access::allocations(actual);
        const auto counts = rollbackOutput(actual.getCirNtaps(), 1, gpu, sampler.stream());
        const auto delays = rollbackOutput(actual.getCirIndex(), counts[0], gpu, sampler.stream());
        const auto coefficients = rollbackOutput(actual.getCirCoe(), counts[0], gpu, sampler.stream());
        const auto cfr = rollbackOutput(actual.getFreqChanPrbg(), 1, gpu, sampler.stream());
        constexpr auto oversized = std::numeric_limits<std::uint16_t>::max();
        bool rejected = false;
        {
            struct RestoreInputs final {
                Channel& channel;
                SimConfig& config;
                std::pair<std::uint16_t, std::uint16_t> antennas;
                int prbg;
                ~RestoreInputs() noexcept
                {
                    (void)Access::exchangeAntennaCounts(channel, antennas);
                    config.n_prbg = prbg;
                }
            } restoreInputs{actual, sim, {actual.getNBsAnt(), actual.getNUeAnt()}, sim.n_prbg};
            if (lateHostFailure) { sim.n_prbg = std::numeric_limits<int>::max(); }
            else { (void)Access::exchangeAntennaCounts(actual, {oversized, oversized}); }
#if defined(__linux__)
            struct RestoreLimit final {
                rlimit previous{};
                bool enabled{};
                ~RestoreLimit() noexcept
                {
                    if (enabled && setrlimit(RLIMIT_AS, &previous) != 0) {
                        std::fputs("Cannot restore test-process address-space limit\n", stderr);
                        std::terminate();
                    }
                }
            } restoreLimit;
            if (!gpu) {
                // Bound just this process during the call so Linux overcommit
                // cannot turn the allocation-failure cases into real RAM usage.
                auto* memory = std::fopen("/proc/self/statm", "r");
                require(memory != nullptr, "Cannot read test-process address-space size");
                unsigned long long pages{};
                const int fields = std::fscanf(memory, "%llu", &pages);
                const int closed = std::fclose(memory);
                const long pageSize = sysconf(_SC_PAGESIZE);
                require(fields == 1 && closed == 0 && pageSize > 0,
                    "Cannot determine test-process address-space size");
                require(getrlimit(RLIMIT_AS, &restoreLimit.previous) == 0, "Cannot read address-space limit");
                auto limited = restoreLimit.previous;
                limited.rlim_cur = std::min(limited.rlim_cur,
                    static_cast<rlim_t>(pages) * static_cast<rlim_t>(pageSize) + rlim_t{64 * 1024 * 1024});
                require(setrlimit(RLIMIT_AS, &limited) == 0, "Cannot limit test-process allocations");
                restoreLimit.enabled = true;
            }
#endif
            if (gpu) {
                std::size_t deviceBytes{};
                CHECK_CURESULT(cuDeviceTotalMem(&deviceBytes, 0));
                require(std::size_t{2} * oversized * oversized * N_MAX_TAPS * sizeof(cuComplex) > deviceBytes,
                    "Allocation-rejection request must exceed the device's total capacity");
            }
            try { actual.run(2.0f, 1, {0, 1}, {{0}, {299}}); }
            catch (const std::bad_alloc&) { rejected = !gpu; }
            catch (const std::runtime_error& error) {
                rejected = gpu && std::string_view{error.what()}.find("out of memory") != std::string_view::npos;
            }
        }
        require(rejected, "Growth did not propagate the original allocation failure");
        require(Access::allocations(actual) == allocations,
            "Rejected growth replaced published buffers or the allocation cache");
        require(Access::capture(actual) == state, "Rejected growth changed published channel state");
        require(rollbackOutput(actual.getCirNtaps(), 1, gpu, sampler.stream()) == counts &&
            rollbackOutput(actual.getCirIndex(), counts[0], gpu, sampler.stream()) == delays,
            "Rejected growth changed CIR counts or delays");
        const auto equalComplex = [](cuComplex a, cuComplex b) { return a.x == b.x && a.y == b.y; };
        const auto restored = rollbackOutput(actual.getCirCoe(), counts[0], gpu, sampler.stream());
        const auto restoredCfr = rollbackOutput(actual.getFreqChanPrbg(), 1, gpu, sampler.stream());
        require(std::equal(coefficients.begin(), coefficients.end(), restored.begin(), equalComplex) &&
            std::equal(cfr.begin(), cfr.end(), restoredCfr.begin(), equalComplex),
            "Rejected growth changed published CIR/CFR samples");
        const std::vector<std::uint8_t> los(600, 0);
        require(actual.setLosOverride(los.data(), los.size()) &&
            control.setLosOverride(los.data(), los.size()), "Cannot configure allocation-retry LOS state");
        actual.run(1.5f, 1, {0, 1}, {{0}, {299}});
        control.run(1.5f, 1, {0, 1}, {{0}, {299}});
        sameRollbackOutput(actual, control, gpu, sampler.stream());
        std::printf("Rollback %s %s allocation rejection and retry passed\n",
            gpu ? "GPU" : "CPU", gpu ? "partial" : lateHostFailure ? "late" : "first");
    }
    for (const int selection : {0, 1, 2}) {
        const bool published = selection != 0;
        const bool allLinks = selection == 2;
        for (const int failure : {0, 1, 2}) {
            const bool clusterFailure = failure == 1;
            const bool rayFailure = failure == 2;
            Channel actual{&sim, &system, &external, 42, sampler.stream()};
            Channel control{&sim, &system, &external, 42, sampler.stream()};
            if (published) {
                if (allLinks) {
                    actual.run(1.0f, 1);
                    control.run(1.0f, 1);
                } else {
                    actual.run(1.0f, 1, {1}, {{299}});
                    control.run(1.0f, 1, {1}, {{299}});
                    // Request only tap counts externally before the rejected run.
                    uint16_t hostCount{};
                    CUdeviceptr deviceCount{};
                    if (gpu) { CHECK_CURESULT(cuMemAlloc(&deviceCount, sizeof(hostCount))); }
                    const auto releaseCount = [](uint16_t* pointer) noexcept {
                        CHECK_CURESULT_NOEXCEPT(cuMemFree(reinterpret_cast<CUdeviceptr>(pointer)));
                    };
                    std::unique_ptr<uint16_t, decltype(releaseCount)> countOwner{
                        reinterpret_cast<uint16_t*>(deviceCount), releaseCount};
                    actual.run(1.0f, 1, {1}, {{299}}, {}, {}, {}, {},
                        {gpu ? countOwner.get() : &hostCount});
                    control.run(1.0f, 1, {1}, {{299}});
                    require(Access::internalViewsBound(actual), "Partial output copy replaced internal views");
#if defined(__linux__)
                    if (!gpu && failure == 0) {
                        actual.run(1.0f, 1, {1}, {{299}});
                        control.run(1.0f, 1, {1}, {{299}});
                    }
#endif
                }
            }
            std::vector<std::uint8_t> los(600, 0);
            if (clusterFailure) { los[0] = 1; }
            require(actual.setLosOverride(los.data(), los.size()) &&
                control.setLosOverride(los.data(), los.size()), "Cannot configure rejection LOS state");
            if (!published && failure == 0) {
                auto& cluster = Access::cluster(actual, 0);
                const auto original = cluster;
                for (const auto& invalid : {
                         std::pair{&cluster.delays[0], -1.0f},
                         std::pair{&cluster.delays[0], std::numeric_limits<float>::quiet_NaN()},
                         std::pair{&cluster.powers[0], -1.0f},
                         std::pair{&cluster.powers[0], std::numeric_limits<float>::infinity()},
                         std::pair{&cluster.xpr[0], 0.0f},
                         std::pair{&cluster.phi_n_m_AoA[0], std::numeric_limits<float>::infinity()},
                         std::pair{&cluster.randomPhases[0], std::numeric_limits<float>::quiet_NaN()}}) {
                    *invalid.first = invalid.second;
                    bool rejected = false;
                    try { Access::validateClusters(actual); }
                    catch (const std::runtime_error&) { rejected = true; }
                    cluster = original;
                    require(rejected, "Shared cluster validator accepted invalid generated data");
                }
                Access::validateClusters(actual);
            }
            const auto state = Access::capture(actual);
            const auto mobility = actual.getUtMobilitySnapshotsHost();
            const float oldShadowing = clusterFailure ? Access::exchangeLosShadowing(
                actual, std::numeric_limits<float>::quiet_NaN()) : 0.0f;
            const float oldXpr = rayFailure ? Access::exchangeXprMean(
                actual, std::numeric_limits<float>::infinity()) : 0.0f;
            auto proposedLocations = validLocations;
            // RMa preflight accepts up to 10 km; generated NLOS rejects above 5 km.
            proposedLocations[0].x = (clusterFailure || rayFailure) ? proposedLocations[0].x + 10.0f : 6000.0f;
            bool rejected = false;
            try {
#if defined(__linux__)
                struct RestoreHeapFault final {
                    ~RestoreHeapFault() noexcept { recoveryAllocationFault.enabled = false; }
                } restoreHeapFault;
                recoveryAllocationFault = {!gpu && published && !allLinks && failure == 0,
                    sizeof(activeLink<cuComplex>), 0, false};
#endif
                actual.run(2.0f, 1, {0}, {{0}}, proposedLocations, {make_float3(3.0f, 1.0f, 0.0f)});
            } catch (const std::invalid_argument& error) {
                rejected = failure == 0 && std::string_view{error.what()} ==
                    "RMa NLOS distance exceeds 5 km; set allow_model_extrapolation=1 for distant cross-links";
            } catch (const std::runtime_error& error) {
                rejected = clusterFailure && std::string_view{error.what()} == (gpu
                    ? "GPU cluster generation failed for link 0"
                    : "genClusterAngle received an invalid maximum cluster power");
                rejected = rejected || (rayFailure && std::string_view{error.what()} == (gpu
                    ? "GPU cluster generation produced invalid ray parameters"
                    : "CPU cluster generation produced invalid ray parameters"));
            }
            require(rejected, "run() did not propagate the original generated-data rejection");
#if defined(__linux__)
            if (!gpu && published && !allLinks && failure == 0) {
                require(recoveryAllocationFault.matches == 0 && !recoveryAllocationFault.fired,
                    "Warmed update or recovery attempted a new active-link vector allocation");
            }
#endif
            require(Access::capture(actual) == state,
                "Rejected update changed clocks, selection, host/device RNG, or host phase state");
            const auto restored = actual.getUtMobilitySnapshotsHost();
            for (std::size_t i = 0; i < mobility.size(); ++i) {
                require(restored[i].loc.x == mobility[i].loc.x && restored[i].loc.y == mobility[i].loc.y &&
                    restored[i].loc.z == mobility[i].loc.z &&
                    std::equal(restored[i].velocity, restored[i].velocity + 3, mobility[i].velocity) &&
                    restored[i].wrapped_this_run == mobility[i].wrapped_this_run,
                    "Rejected update changed published UE state");
            }
            require(actual.getNumActiveLinks() == (allLinks ? 600U : published ? 1U : 0U),
                "Rejected update did not restore empty/existing active views");
            if (clusterFailure) { (void)Access::exchangeLosShadowing(actual, oldShadowing); }
            if (rayFailure) { (void)Access::exchangeXprMean(actual, oldXpr); }
            // Restore only the injected input. Both runs request the same full redraw;
            // no test code repairs clocks, output views, trajectory, or RNG state.
            std::fill(los.begin(), los.end(), std::uint8_t{});
            require(actual.setLosOverride(los.data(), los.size()) &&
                control.setLosOverride(los.data(), los.size()), "Cannot configure retry LOS state");
            for (const float time : {1.5f, 1.75f}) {
                actual.run(time, 1, {0, 1}, {{0}, {299}});
                control.run(time, 1, {0, 1}, {{0}, {299}});
                sameRollbackOutput(actual, control, gpu, sampler.stream());
                near(actual.getUtMobilitySnapshotsHost()[0].loc.x,
                    100.0 + (time - (published ? 1.0f : 1.5f)), 0.0, "Retry mobility clock");
            }
            std::printf("Rollback %s %s %s passed (2 sites, 300 UEs; RNG max index 811)\n",
                gpu ? "GPU" : "CPU", allLinks ? "all-link selection" :
                    published ? "published selection" : "first run",
                rayFailure ? "ray rejection" : clusterFailure ? "cluster rejection" : "large-scale rejection");
        }
    }
    system.enable_per_tti_lsp = 0;
    sim.internal_memory_mode = 0;
    for (const bool published : {false, true}) {
        // Two contiguous per-cell rows per channel keep the existing retry
        // comparison usable while exposing writes before a rejected run returns.
        constexpr std::size_t rows = 4;
        const auto coefficientSentinel = make_cuComplex(13.0f, -7.0f);
        constexpr std::uint16_t delaySentinel = 0xffff;
        constexpr std::uint16_t countSentinel = 0xaa55;
        std::vector<cuComplex> coefficients(rows * N_MAX_TAPS, coefficientSentinel);
        std::vector<cuComplex> cfr(rows, coefficientSentinel);
        std::vector<std::uint16_t> delays(rows * N_MAX_TAPS, delaySentinel);
        std::vector<std::uint16_t> counts(rows, countSentinel);
        const auto freeDevice = [](void* pointer) noexcept {
            CHECK_CURESULT_NOEXCEPT(cuMemFree(reinterpret_cast<CUdeviceptr>(pointer)));
        };
        std::unique_ptr<void, decltype(freeDevice)> deviceStorage{nullptr, freeDevice};
        auto* outputCoefficients = coefficients.data();
        auto* outputCfr = cfr.data();
        auto* outputDelays = delays.data();
        auto* outputCounts = counts.data();
        if (gpu) {
            CUdeviceptr allocation{};
            const auto bytes = rows * (N_MAX_TAPS + 1) *
                (sizeof(cuComplex) + sizeof(std::uint16_t));
            CHECK_CURESULT(cuMemAlloc(&allocation, bytes));
            deviceStorage.reset(reinterpret_cast<void*>(allocation));
            outputCoefficients = static_cast<cuComplex*>(deviceStorage.get());
            outputCfr = outputCoefficients + rows * N_MAX_TAPS;
            outputDelays = reinterpret_cast<std::uint16_t*>(outputCfr + rows);
            outputCounts = outputDelays + rows * N_MAX_TAPS;
        }
        Channel actual{&sim, &system, &external, 42, sampler.stream()};
        Channel control{&sim, &system, &external, 42, sampler.stream()};
        const auto runExternal = [&](Channel& channel, std::size_t offset, float time,
                                     const std::vector<std::uint16_t>& cells,
                                     const std::vector<std::vector<std::uint16_t>>& uts,
                                     const std::vector<float3>& velocities = {}) {
            channel.run(time, 1, cells, uts, {}, velocities,
                {outputCoefficients + offset * N_MAX_TAPS,
                 outputCoefficients + (offset + 1) * N_MAX_TAPS},
                {outputDelays + offset * N_MAX_TAPS,
                 outputDelays + (offset + 1) * N_MAX_TAPS},
                {outputCounts + offset, outputCounts + offset + 1},
                {}, {outputCfr + offset, outputCfr + offset + 1});
        };
        if (published) {
            runExternal(actual, 0, 1.0f, {1}, {{299}});
            runExternal(control, 2, 1.0f, {1}, {{299}});
        }
        std::fill(coefficients.begin(), coefficients.end(), coefficientSentinel);
        std::fill(delays.begin(), delays.end(), delaySentinel);
        std::fill(counts.begin(), counts.end(), countSentinel);
        if (gpu) {
            CHECK_CURESULT(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(outputCoefficients),
                coefficients.data(), coefficients.size() * sizeof(cuComplex), sampler.stream()));
            CHECK_CURESULT(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(outputDelays),
                delays.data(), delays.size() * sizeof(std::uint16_t), sampler.stream()));
            CHECK_CURESULT(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(outputCounts),
                counts.data(), counts.size() * sizeof(std::uint16_t), sampler.stream()));
            CHECK_CURESULT(cuStreamSynchronize(sampler.stream()));
        }
        const auto state = Access::capture(actual);
        auto& cluster = Access::cluster(actual, 599);
        const auto originalCount = std::exchange(cluster.nCluster, uint16_t{});
        bool rejected = false;
        try { runExternal(actual, 0, 2.0f, {0, 1}, {{0}, {299}}, {make_float3(3.0f, 0.0f, 0.0f)}); }
        catch (const std::runtime_error& error) {
            rejected = std::string_view{error.what()} == "Cluster/ray count exceeds CIR capacity";
        }
        require(rejected, "CIR preflight did not reject invalid second-link metadata");
        const auto rejectedCoefficients = rollbackOutput(outputCoefficients,
            rows * N_MAX_TAPS, gpu, sampler.stream());
        const auto rejectedDelays = rollbackOutput(outputDelays,
            rows * N_MAX_TAPS, gpu, sampler.stream());
        const auto rejectedCounts = rollbackOutput(outputCounts, rows, gpu, sampler.stream());
        require(std::all_of(rejectedCoefficients.begin(), rejectedCoefficients.end(),
            [&](cuComplex value) {
                return value.x == coefficientSentinel.x && value.y == coefficientSentinel.y;
            }) &&
            std::all_of(rejectedDelays.begin(), rejectedDelays.end(),
                [](std::uint16_t value) { return value == delaySentinel; }) &&
            std::all_of(rejectedCounts.begin(), rejectedCounts.end(),
                [](std::uint16_t value) { return value == countSentinel; }),
            "CIR preflight rejection modified caller-owned CIR buffers before retry");
        require(Access::capture(actual) == state,
            "CIR preflight rejection did not restore clocks, selection, RNG, and host phase state");
        cluster.nCluster = originalCount;
        std::vector<std::uint8_t> los(600, 0);
        require(actual.setLosOverride(los.data(), los.size()) &&
            control.setLosOverride(los.data(), los.size()), "Cannot configure capacity retry LOS state");
        runExternal(actual, 0, 1.5f, {0, 1}, {{0}, {299}});
        runExternal(control, 2, 1.5f, {0, 1}, {{0}, {299}});
        sameRollbackOutput(actual, control, gpu, sampler.stream());
        std::printf("Rollback %s %s CIR preflight rejection passed\n",
            gpu ? "GPU" : "CPU", published ? "published selection" : "first run");
    }

}

void productionLspCorrelation(bool gpu)
{
    GpuSamples sampler{gpu};
    constexpr std::uint32_t LINK_COUNT = 2048;
    SimConfig sim{};
    sim.cpu_only_mode = gpu ? 0 : 1;
    sim.internal_memory_mode = 1;
    sim.run_mode = 0;
    sim.center_freq_hz = 6.0e9f;
    sim.n_prb = sim.n_prbg = 1;
    sim.n_snapshot_per_slot = 1;

    SystemLevelConfig system{};
    system.scenario = Scenario::UMa;
    system.n_site = 1;
    system.n_sector_per_site = 1;
    system.n_ut = LINK_COUNT;
    system.force_indoor_ratio = 0.0f;
    system.force_los_prob[0] = system.force_los_prob[1] = 0.0f;
    system.force_ut_speed[0] = system.force_ut_speed[1] = 0.0f;
    system.o2i_building_penetr_loss_ind = 0;
    system.enable_propagation_delay = 0;
    // Co-located independent links give independent observations with fixed
    // geometry, using the same production LSP transform as spatial modes.
    system.spatial_consistency_level = 0;

    ExternalConfig external{};
    AntPanelConfig panel{};
    panel.nAnt = panel.nAntPort = 1;
    panel.antModel = 0;
    for (auto& dimension : panel.antSize) { dimension = 1; }
    external.ant_panel_config = {panel};
    CellParam cell{};
    cell.loc = Coordinate{0.0f, 0.0f, 25.0f};
    cell.antPanelIdx = 0;
    external.cell_config = {cell};
    external.ut_config.reserve(LINK_COUNT);
    for (std::uint32_t uid = 0; uid < LINK_COUNT; ++uid) {
        UtParamCfg ut{};
        ut.uid = uid;
        ut.loc = Coordinate{100.0f, 0.0f, 1.5f};
        ut.outdoor_ind = 1;
        ut.antPanelIdx = 0;
        external.ut_config.push_back(ut);
    }
    gpu3gppchan::slsChan<float, cuComplex> channel{&sim, &system, &external, 42, sampler.stream()};
    const auto* links = channel.getLinkParamsHost(); // Constructor generates the initial LSPs.
    require(links != nullptr, "Production LSP initialization returned no links");
    Moments sfDs;
    for (std::uint32_t i = 0; i < LINK_COUNT; ++i) {
        require(links[i].losInd == 0 && std::isfinite(links[i].SF) &&
            std::isfinite(links[i].DS) && links[i].DS > 0.0f,
            "Production LSP fixture did not produce valid NLOS SF/DS samples");
        sfDs.add(links[i].SF, std::log10(links[i].DS));
    }
    // TR 38.901 Table 7.5-6: UMa NLOS corr(SF, lgDS) = -0.4.
    // With 2048 independent links, 0.08 is over four standard errors.
    // Read actual channel outputs; do not reproduce the Cholesky transform here.
    std::printf("Production UMa NLOS %s SF/lgDS correlation: %.6f (%u links)\n",
        gpu ? "GPU" : "CPU", sfDs.correlation(), LINK_COUNT);
    near(sfDs.correlation(), -0.4, 0.08, "Production UMa NLOS SF/lgDS correlation");
}

void gpuBudgetBeforeAllocations(bool gpu)
{
    if (!gpu) { return; }
    GpuSamples sampler{true};
    // Query the actual scratch requirement without allocating FFT buffers.
    cufftHandle plan{};
    require(cufftCreate(&plan) == CUFFT_SUCCESS, "Cannot create budget-check FFT plan");
    std::size_t scratchBytes{};
    auto planning = cufftSetAutoAllocation(plan, 0);
    if (planning == CUFFT_SUCCESS) {
        planning = cufftMakePlan2d(plan, 4096, 4096, CUFFT_Z2Z, &scratchBytes);
    }
    const auto destruction = cufftDestroy(plan);
    require(planning == CUFFT_SUCCESS && destruction == CUFFT_SUCCESS,
        "Cannot query budget-check FFT scratch");
    const std::uint64_t budget = 4096ULL * 4096 *
        (sizeof(cufftDoubleComplex) + sizeof(double)) + sizeof(unsigned int) + scratchBytes - 1;
    auto config = smallFieldConfig();
    config.minX = config.minY = 0.0f;
    config.maxX = config.maxY = 1024.0f;
    config.sites = 1;
    config.distances = {{{4.0f}, {4.0f}, {4.0f}}};
    config.cpuOnly = false;
    config.stream = sampler.stream();
    config.gpuFftMemoryBudgetBytes = budget;
    for (const auto consistency : {CrnSpatialConsistency::sharedFloors,
                                  CrnSpatialConsistency::independentFloors}) {
        std::unique_ptr<SpatialCrnFields> fields;
        bool rejected = false;
        try {
            config.consistency = consistency;
            fields = std::make_unique<SpatialCrnFields>(config);
            fields->regenerate(0, {0, 4});
        } catch (const std::length_error& error) {
            const std::string_view message{error.what()};
            rejected = message.find("CRN GPU FFT requires") != std::string_view::npos &&
                message.find("crn_fft_memory_budget_gib") != std::string_view::npos;
        }
        require(rejected, "Actual FFT scratch requirement escaped the configured budget");
        if (fields) {
            const auto memory = fields->memoryUsage();
            require(memory.fieldBytes == 0 && memory.pinnedHostBytes == 0 && memory.workspaceBytes == 0,
                "Rejected FFT budget allocated field banks or staging before validation");
        }
    }
}

void consistencyLevels(bool gpu)
{
    GpuSamples sampler{gpu};
    auto config = smallFieldConfig();
    config.cpuOnly = !gpu;
    config.stream = sampler.stream();
    config.consistency = CrnSpatialConsistency::sharedFloors;
    SpatialCrnFields shared{config};
    shared.regenerate(0, {0, 4});
    const auto firstShared = sampler.read(shared);
    const auto sharedMemory = shared.memoryUsage();
    require(sharedMemory.workspaceBytes == 0 && sharedMemory.generationWorkspaceBytes > 0,
        "Shared-floor generation retained FFT storage or lost its generation accounting");
    require(sharedMemory.fieldBytes == 4ULL * 4 * 17 * 17 * sizeof(float),
        "Shared-floor mode allocated multiple indoor layers");
    shared.validateFloor(7.5f);
    require(sharedMemory.fieldBytes == shared.memoryUsage().fieldBytes,
        "New floor grew shared-floor storage");
    require(firstShared == sampler.read(shared), "New floor changed shared-floor samples");
    shared.regenerate(0, {2, 5});
    require(firstShared == sampler.read(shared), "Shared-floor cache depends on occupied floors");
    for (std::size_t site = 0; site < SITE_COUNT; ++site) {
        const auto* v = firstShared.data() + site * SAMPLES_PER_SITE;
        near(v[4], v[5], 0.0, "Shared-floor mode did not share indoor fields");
        near(v[8], 0.0, 0.0, "Shared-floor mode rejected a floor-independent request");
    }

    config.consistency = CrnSpatialConsistency::independentLinks;
    config.linkPointCount = 4;
    SpatialCrnFields cached{config};
    config.minX = config.minY = -1000.0f;
    config.maxX = config.maxY = 1000.0f;
    SpatialCrnFields largeArea{config};
    cached.regenerate(0, {0, 4});
    const auto firstCached = sampler.read(cached);
    const auto cachedMemory = cached.memoryUsage();
    require(cachedMemory.generationWorkspaceBytes == 0, "Independent links acquired a generation workspace");
    require(cachedMemory.fieldBytes == 4ULL * 4 * 4 * sizeof(float),
        "Independent-link mode allocated a spatial grid");
    require(cachedMemory.workspaceBytes == 0, "Independent-link mode allocated FFT workspace");
    cached.validateFloor(100.5f);
    require(cachedMemory.fieldBytes == cached.memoryUsage().fieldBytes,
        "Floor changes grew the independent-link cache");
    cached.regenerate(0, {2, 5});
    require(firstCached == sampler.read(cached), "Independent-link cache is not repeatable");
    largeArea.regenerate(0, {0});
    require(firstCached == sampler.read(largeArea), "Independent-link cache depends on map bounds");
    require(cachedMemory.fieldBytes == largeArea.memoryUsage().fieldBytes,
        "Independent-link storage scales with map area");
    cached.regenerate(1, {0});
    require(firstCached != sampler.read(cached), "New drop replayed the independent-link cache");
    if (!gpu) {
        bool rejected = false;
        try { (void)cached.sample(0, CrnCategory::nlos, 1.5f, 0.0f, 0.0f, 4); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Cache accepted an invalid link identity");
    }
    Moments links, sites, parameters, variance;
    for (std::uint32_t drop = 0; drop < 128; ++drop) {
        cached.regenerate(drop, {0});
        const auto samples = sampler.read(cached);
        for (std::size_t site = 0; site < SITE_COUNT; ++site) {
            const auto* v = samples.data() + site * SAMPLES_PER_SITE;
            near(v[0], v[7], 0.0, "Mobility changed the cached link draw");
            near(v[4], v[5], 0.0, "Floor changes changed the cached link draw");
            near(v[8], 0.0, 0.0, "Independent-link mode rejected a floor-independent request");
            links.add(v[0], v[1]);
            sites.add(v[0], samples[((site + 1) % SITE_COUNT) * SAMPLES_PER_SITE]);
            parameters.add(v[0], v[6]);
            variance.add(v[0], v[0]);
        }
    }
    near(links.correlation(), 0.0, 0.15, "Cached link identities are correlated");
    near(sites.correlation(), 0.0, 0.15, "Cached sites are correlated");
    near(parameters.correlation(), 0.0, 0.15, "Cached raw LSP parameters are correlated");
    const auto mean = variance.x / variance.count;
    near(mean, 0.0, 0.15, "Cached-link mean");
    near(variance.xx / variance.count - mean * mean, 1.0, 0.22, "Cached-link variance");
}

void spatial(bool gpu)
{
    GpuSamples sampler{gpu};
    auto config = smallFieldConfig();
    config.cpuOnly = !gpu;
    config.stream = sampler.stream();
    SpatialCrnFields fields{config};
    fields.regenerate(0, {0, 4});
    const auto first = sampler.read(fields);
    for (std::size_t site = 0; site < SITE_COUNT; ++site) {
        near(first[site * SAMPLES_PER_SITE + 8], 1.0, 0.0,
            "Unchecked level-2 sampling did not flag missing or invalid floors");
    }
    fields.regenerate(0, {4, 0});
    require(first == sampler.read(fields), "Field regeneration is not repeatable");
    const auto before = fields.memoryUsage();
    require(before.workspaceBytes == 0 && before.generationWorkspaceBytes > 0,
        "Independent-floor generation retained FFT storage or lost its generation accounting");
    for (float height : {1.5f, 13.5f}) { fields.validateFloor(height); }
    for (float height : {7.5f, -1.0f, 6144.0f, std::numeric_limits<float>::quiet_NaN()}) {
        bool rejected = false;
        try { fields.validateFloor(height); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Floor validation accepted an unprepared or invalid floor");
    }
    if (!gpu) {
        bool rejected = false;
        try { (void)fields.sample(0, CrnCategory::indoor, 7.5f, 0.0f, 0.0f); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "CPU sampling accepted an unprepared indoor floor");
    }
    const auto afterValidation = fields.memoryUsage();
    require(afterValidation.fieldBytes == before.fieldBytes &&
        afterValidation.workspaceBytes == before.workspaceBytes &&
        afterValidation.metadataBytes == before.metadataBytes &&
        afterValidation.pinnedHostBytes == before.pinnedHostBytes,
        "Floor validation changed CRN storage");
    require(first == sampler.read(fields), "Floor validation changed existing random fields");
    // Explicit preparation at the same drop preserves existing identities.
    fields.regenerate(0, {0, 2, 4});
    fields.validateFloor(7.5f);
    require(first == sampler.read(fields), "Preparing a floor changed existing random fields");
    require(fields.memoryUsage().fieldBytes == before.fieldBytes + 4ULL*17*17*sizeof(float),
        "Floor allocation grew more than the occupied indoor layer");

    config.seed = 1000;
    SpatialCrnFields other{config};
    other.regenerate(0, {0, 4});
    require(first != sampler.read(other), "Seeds 1000 apart replay the same field");

    Moments alongX, alongY, diagonal, floors, parameters, seeds, interpolated;
    for (std::uint32_t drop = 0; drop < 128; ++drop) {
        fields.regenerate(drop, {0, 4});
        const auto samples = sampler.read(fields);
        other.regenerate(drop, {0, 4});
        require(fields.memoryUsage().workspaceBytes == 0 && other.memoryUsage().workspaceBytes == 0,
            "Repeated regeneration retained FFT storage");
        const auto independent = sampler.read(other);
        for (std::size_t site = 0; site < SITE_COUNT; ++site) {
            const float* v = samples.data() + site * SAMPLES_PER_SITE;
            alongX.add(v[0], v[1]);
            alongY.add(v[0], v[2]);
            diagonal.add(v[0], v[3]);
            floors.add(v[4], v[5]);
            // Raw field parameters must be independent before the production transform.
            parameters.add(v[0], v[6]);
            seeds.add(v[0], independent[site*SAMPLES_PER_SITE]);
            interpolated.add(v[7], v[7]);
        }
    }
    // 512 independent site/drop observations; broad statistical tolerances
    // distinguish the old ~0.73 correlation at d_cor from exp(-1).
    near(alongX.correlation(), std::exp(-1.0), 0.13, "Spatial covariance along x");
    near(alongY.correlation(), std::exp(-1.0), 0.13, "Spatial covariance along y");
    near(diagonal.correlation(), std::exp(-std::sqrt(18.0)/4.0), 0.13, "Isotropic diagonal covariance");
    near(floors.correlation(), 0.0, 0.15, "Different floors are correlated");
    near(parameters.correlation(), 0.0, 0.15, "Raw spatial LSP parameters are correlated");
    near(seeds.correlation(), 0.0, 0.15, "Seeds 1000 apart are correlated");
    for (const auto& moments : {alongX, interpolated}) {
        const double mean = moments.x / moments.count;
        near(mean, 0.0, 0.15, "Field mean at nodes and between nodes");
        near(moments.xx / moments.count - mean * mean, 1.0, 0.22,
            "Field variance at nodes and between nodes");
    }
}
/** Check the facade's physical sample offsets independently of packed lengths. */
void packedFrequencyFacadeTiming()
{
    // TS 38.211 normal CP, 30 kHz, FFT 4096: symbol 0 has 352 CP samples,
    // the remaining symbols have 288. These are CP-start offsets at 122.88 MHz.
    constexpr std::array<uint32_t, 14> sampleOffsets{
        0, 4448, 8832, 13216, 17600, 21984, 26368,
        30752, 35136, 39520, 43904, 48288, 52672, 57056};
    for (const auto& [model, frequencyDomain] :
         {std::pair{1, 0}, std::pair{1, 1}, std::pair{2, 0}, std::pair{2, 1}}) {
        for (const int snapshots : {1, 14}) {
            SimConfig simulation;
            simulation.link_sim_ind = 1;
            simulation.run_mode = 2;
            simulation.n_prb = simulation.n_prbg = 1;
            simulation.proc_sig_freq = frequencyDomain;
            simulation.n_snapshot_per_slot = snapshots;
            LinkLevelConfig link;
            link.fast_fading_type = model;
            SystemLevelConfig system;
            ExternalConfig external;
            external.ant_panel_config = {AntPanelConfig{4, 0}, AntPanelConfig{1, 0}};
            statisChanModel<float, cuComplex> channel{
                &simulation, &system, &link, &external, 0};
            const auto [lengths, times, signalLength] =
                gpu3gppchan::StatisBatchTimingTestAccess::batches(channel);
            const auto count = static_cast<std::size_t>(snapshots);
            const auto expectedLengths = frequencyDomain ? std::vector<uint32_t>(count, 12) :
                snapshots == 1 ? std::vector<uint32_t>{4096} :
                std::vector<uint32_t>{4448, 4384, 4384, 4384, 4384, 4384, 4384,
                                     4384, 4384, 4384, 4384, 4384, 4384, 4384};
            require(lengths == expectedLengths, "Facade batch lengths do not match the signal layout");
            require((frequencyDomain ? times.size() == count : times.empty()) && signalLength == 0,
                "Facade batch count or signal length is inconsistent");
            channel.run(0.001, uint8_t{1}, uint8_t{0}, uint8_t{0});
            for (const uint8_t direction : {uint8_t{0}, uint8_t{1}}) {
                CUdeviceptr input{};
                const std::size_t txAntennas = direction == 0 ? 4 : 1;
                const std::size_t inputSamples = txAntennas *
                    std::accumulate(lengths.begin(), lengths.end(), std::size_t{0});
                CHECK_CURESULT(cuMemAlloc(&input, inputSamples * sizeof(cuComplex)));
                struct ReleaseInput final {
                    CUdeviceptr pointer;
                    ~ReleaseInput() noexcept { CHECK_CURESULT_NOEXCEPT(cuMemFree(pointer)); }
                } releaseInput{input};
                CHECK_CURESULT(cuMemsetD8(input, 0, inputSamples * sizeof(cuComplex)));
                simulation.tx_sig_in = reinterpret_cast<float*>(input);
                simulation.tx_sig_in_samples = inputSamples - 1;
                statisChanModel<float, cuComplex> shortInput{&simulation, &system, &link, &external, 0};
                bool shortInputRejected = false;
                try { shortInput.run(0.001, uint8_t{1}, direction, uint8_t{0}); }
                catch (const std::invalid_argument&) { shortInputRejected = true; }
                require(shortInputRejected, "Facade accepted an undersized signal for the selected direction");
                bool vectorInputRejected = false;
                try {
                    shortInput.run(0.001, uint8_t{1}, std::vector<uint16_t>{},
                        std::vector<std::vector<uint16_t>>{});
                } catch (const std::invalid_argument&) { vectorInputRejected = true; }
                require(vectorInputRejected, "Vector facade overload accepted an undersized downlink signal");
                simulation.tx_sig_in_samples = inputSamples;
                statisChanModel<float, cuComplex> withInput{&simulation, &system, &link, &external, 0};
                withInput.run(0.001, uint8_t{1}, direction, uint8_t{0});
                if (direction == 0) {
                    withInput.run(0.001, uint8_t{1}, std::vector<uint16_t>{},
                        std::vector<std::vector<uint16_t>>{});
                }
                if (direction != 0) {
                    bool downlinkRejected = false;
                    try { withInput.run(0.001, uint8_t{1}, uint8_t{0}, uint8_t{0}); }
                    catch (const std::invalid_argument&) { downlinkRejected = true; }
                    require(downlinkRejected, "Facade accepted an uplink-sized buffer for downlink");
                    withInput.run(0.001, uint8_t{1}, direction, uint8_t{0});
                }
            }
            for (std::size_t symbol = 0; symbol < times.size(); ++symbol) {
                near(times[symbol], sampleOffsets[symbol] / 122880000.0, 1.0e-15,
                    "Facade batch time lost CP-inclusive sample offsets");
            }
        }
    }
    cdlConfig_t coefficientsOnly;
    coefficientsOnly.sigLenPerAnt = 0;
    coefficientsOnly.batchLen = {4448, 4384};
    gpu3gppchan::detail::packFrequencyBatches(coefficientsOnly);
    require(coefficientsOnly.sigLenPerAnt == 0,
        "Packing frequency batches enabled signal processing for a coefficient-only run");
}
} // namespace

#if defined(__linux__)
/** Verify forced staging, capacity rejection and failed-transfer retries.
 * @param[in] stream Explicit CUDA stream in the current GPU context.
 * @throws std::exception If generation, copying or a regression assertion fails.
 */
void crnStagingRegression(CUstream stream);
#endif

int main(int argc, char** argv)
{
    if (argc > 2 || (argc == 2 && std::string_view{argv[1]} != "--gpu" &&
                    std::string_view{argv[1]} != "--isac-delays")) {
        std::fputs("Usage: gpu3gppchan_clause75_test [--gpu | --isac-delays]\n", stderr);
        return 2;
    }
    const bool gpu = argc == 2 && std::string_view{argv[1]} == "--gpu";
    if (gpu) {
        int devices = 0;
        if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&devices) != CUDA_SUCCESS || devices == 0) { return 77; }
    }
    try {
        isacDelays();
        if (argc == 2 && std::string_view{argv[1]} == "--isac-delays") {
            std::puts("ISAC delay regressions passed");
            return 0;
        }
        spatialConsistencyConfiguration();
        fftAllocationLimits();
        gpuStreamValidation();
        if (gpu) { packedFrequencyFacadeTiming(); }
        uncheckedFloorSampling();
        equations();
        isacSiteMapping();
        isacOutputMemory();
        penetration();
        rmaBuildingConfiguration();
        clusterPruningBeforeKFactor();
        rejectedUpdateRetry(gpu);
        cpuFftReference();
        productionLspCorrelation(gpu);
        gpuBudgetBeforeAllocations(gpu);
        consistencyLevels(gpu);
        spatial(gpu);
#if defined(__linux__)
        if (gpu) {
            GpuSamples sampler{true};
            crnStagingRegression(sampler.stream());
        }
#endif
        std::puts("Clause 7.5 regressions passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
