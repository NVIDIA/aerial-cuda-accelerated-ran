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

#include "tdl_chan.cuh"
#include "cdl_chan.cuh"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <exception>
#include <filesystem>
#include <thread>
#include <type_traits>

namespace {

// Even an intentionally regressed overflow check must not reserve a huge
// buffer on shared hardware. Every valid regression allocation is below this.
constexpr size_t maximumTestAllocationBytes = 1u << 20;
enum class Operation { none, runtimeAllocation, driverAllocation, upload, runtimeUpload };
struct Injection {
    bool active{};
    Operation operation{};
    unsigned remaining{};
    bool fired{};
    bool failCleanup{};
    bool cleanupFailed{};
    bool failWrite{};
    bool uniformEndpoint{}; //!< Force the inclusive cuRAND upper endpoint in real channel draws.
    unsigned driverCompletions{}; //!< Counts calls through the real cuStreamSynchronize path.
    unsigned driverContextErrors{}; //!< Counts real Driver completion context failures.
    unsigned closeFailures{};
    std::set<CUdeviceptr> allocations;
    std::set<curandGenerator_t> generators;
} injection;

/** Locate the real dynamically linked CUDA function behind this test shim. */
template <typename Function>
Function realFunction(const char* name)
{
    const auto result = reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
    if (result == nullptr) {
        std::cerr << "Missing fault-injection symbol: " << name << '\n';
        std::abort();
    }
    return result;
}

/** Inject one chosen checked failure, leaving real CUDA execution usable. */
bool fail(Operation operation)
{
    if (injection.active && injection.operation == operation &&
        injection.remaining != 0 && --injection.remaining == 0) {
        injection.fired = true;
        return true;
    }
    return false;
}

/** Fail a regression with a useful diagnostic. */
void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

/** Check the original error text, including its concrete exception type. */
template <typename Exception, typename Function>
void rejects(Function&& operation, const char* message)
{
    try {
        std::forward<Function>(operation)();
    } catch (const Exception& error) {
        require(std::strstr(error.what(), message) != nullptr, "Original exception was replaced");
        return;
    }
    throw std::runtime_error("Expected failure was not propagated");
}

/** Verify both device and host-generator ownership returned to the caller. */
void requireReleased()
{
    require(injection.allocations.empty(), "Device allocation leaked after failure/retry");
    require(injection.generators.empty(), "Host cuRAND generator leaked after failure/retry");
}

/** Construct and execute a small native channel, then inspect real output. */
template <typename Channel, typename Configuration>
void validRetry(Configuration& config, cudaStream_t stream)
{
    Channel channel(&config, 7, stream);
    channel.run(0.0f);
    CHECK_CURESULT(cuStreamSynchronize(stream));
    std::vector<cuComplex> output(channel.getTimeChanSize());
    require(!output.empty(), "Retry did not generate CIR output");
    CHECK_CURESULT(cuMemcpyDtoHAsync(output.data(), reinterpret_cast<CUdeviceptr>(channel.getTimeChan()),
                                   output.size() * sizeof(cuComplex), stream));
    CHECK_CURESULT(cuStreamSynchronize(stream));
    require(std::all_of(output.begin(), output.end(), [](const auto& value) {
        return std::isfinite(value.x) && std::isfinite(value.y);
    }), "Retry generated nonfinite output");
    require(std::any_of(output.begin(), output.end(), [](const auto& value) {
        return value.x != 0.0f || value.y != 0.0f;
    }), "Retry generated no channel");
    const auto beforeReset = injection.driverCompletions;
    channel.reset();
    const unsigned chunks = (static_cast<unsigned>(config.nCell) * config.nUe + 7u) / 8u;
    const unsigned expectedCompletions = chunks *
        (std::is_same_v<Channel, tdlChan<float, cuComplex>> ? 1u : 2u);
    require(injection.driverCompletions - beforeReset == expectedCompletions,
        "Random uploads must synchronize once per bounded staging chunk");
    channel.run(0.0f);
}

/** Exercise actual partial-constructor unwinding and a successful reconstruction. */
template <typename Channel, typename Configuration>
void checkConstruction(Configuration& config, cudaStream_t stream, bool cdl)
{
    const std::vector<std::pair<Operation, unsigned>> cases = cdl
        ? std::vector<std::pair<Operation, unsigned>>{{Operation::runtimeAllocation, 3},
            {Operation::runtimeAllocation, 8}, {Operation::driverAllocation, 2}, {Operation::upload, 3}}
        : std::vector<std::pair<Operation, unsigned>>{{Operation::runtimeAllocation, 3},
            {Operation::runtimeAllocation, 8}, {Operation::runtimeUpload, 2},
            {Operation::runtimeUpload, 3}, {Operation::runtimeUpload, 4}, {Operation::runtimeUpload, 5},
            {Operation::runtimeUpload, 6}};
    for (const auto& [operation, ordinal] : cases) {
        std::cout << (cdl ? "CDL" : "TDL") << " constructor operation "
                  << static_cast<unsigned>(operation) << " ordinal " << ordinal << '\n' << std::flush;
        injection = {};
        injection.active = true;
        injection.operation = operation;
        injection.remaining = ordinal;
        injection.failCleanup = true;
        rejects<std::runtime_error>([&] { Channel channel(&config, 7, stream); },
            operation == Operation::runtimeAllocation ? "out of memory" :
                operation == Operation::driverAllocation ? "out of memory" : "invalid argument");
        require(injection.fired, "Requested constructor failure was not reached");
        require(injection.cleanupFailed, "Nonthrowing cleanup failure was not exercised");
        requireReleased();
        injection.operation = Operation::none;
        injection.failCleanup = false;
        validRetry<Channel>(config, stream);
        requireReleased();
        injection.active = false;
    }
}

/** Reject a partial timing upload, then compare a retry against a clean channel. */
template <typename Channel, typename Configuration>
void checkTimingUpload(Configuration config, cudaStream_t stream)
{
    config.nUe = 1;
    config.runMode = 2;
    config.N_sc = config.N_sc_Prbg = 12;
    config.batchLen = {12, 12};
    config.batchTimes = {0.0, 0.001};
    config.cfoHz = 100.0f;
    Channel actual(&config, 7, stream);
    Channel control(&config, 7, stream);
    actual.run(0.0);
    injection = {};
    injection.active = true;
    injection.operation = Operation::upload;
    injection.remaining = 2;
    rejects<std::runtime_error>([&] { actual.setBatchTimes({0.0, 0.002}); }, "invalid argument");
    require(injection.fired, "Second timing upload failure was not reached");
    injection.active = false;
    rejects<std::runtime_error>([&] { actual.run(0.0); }, "retry setBatchTimes");
    actual.setBatchTimes({0.0, 0.002});
    control.setBatchTimes({0.0, 0.002});
    actual.run(0.0);
    control.run(0.0);
    std::vector<cuComplex> result(actual.getFreqChanScPerLinkSize()), expected(result.size());
    CHECK_CURESULT(cuMemcpyDtoHAsync(result.data(),
        reinterpret_cast<CUdeviceptr>(actual.getFreqChanScHostArray()[0]), result.size() * sizeof(cuComplex), stream));
    CHECK_CURESULT(cuMemcpyDtoHAsync(expected.data(),
        reinterpret_cast<CUdeviceptr>(control.getFreqChanScHostArray()[0]), expected.size() * sizeof(cuComplex), stream));
    CHECK_CURESULT(cuStreamSynchronize(stream));
    require(std::memcmp(result.data(), expected.data(), result.size() * sizeof(cuComplex)) == 0,
        "Timing retry differs from clean timing/CFO update");
}

// Expose existing protected state only in this derived test type. setup() still
// executes the production arithmetic and allocation/error paths unchanged.
class BatchProbe final : public fastFadingBaseChan<float, cuComplex> {
public:
    /** Prepare minimal state before calling the real base setup(). */
    explicit BatchProbe(cudaStream_t stream)
    {
        m_strm = stream;
        m_nCell = m_nUe = m_nBsAnt = m_nUeAnt = 1;
        m_nLink = 1;
        m_f_samp = 1073741824.0f;
        m_scSpacingHz = m_f_samp / 4096.0f;
        m_fBatch = 1.0f;
        m_firNzPw = {1.0f};
        m_firNzIdx = {0};
        m_firNzLen = 1;
        m_sigLenPerAnt = std::numeric_limits<uint32_t>::max();
    }
    /** Select explicit batches for the production setup validation. */
    void setBatches(std::vector<uint32_t> batches) { m_batchLen = std::move(batches); }
    /** Select a rate whose automatic batch count is too large. */
    void tooManyAutomaticBatches() { m_f_samp = 65536.0f; m_scSpacingHz = 16.0f; }
    /** Read the actual host cumulative offsets produced before an injected allocation failure. */
    const auto& offsets() const { return m_batchCumLen; }
private:
    void genTimeChan() override {}
};

/** Verify overflow rejection and the formerly overflowing automatic last addition. */
void checkBatchBounds(cudaStream_t stream)
{
    for (unsigned scenario = 0; scenario < 3; ++scenario) {
        std::cout << "Batch bounds scenario " << scenario << '\n' << std::flush;
        injection = {};
        injection.active = true;
        {
            BatchProbe probe(stream);
            if (scenario == 0) {
                probe.setBatches({std::numeric_limits<uint32_t>::max(), 1});
                rejects<std::invalid_argument>([&] { probe.setup(); }, "Batch lengths must be positive and fit the sample-index capacity");
            } else if (scenario == 1) {
                probe.tooManyAutomaticBatches();
                rejects<std::invalid_argument>([&] { probe.setup(); }, "number of batches");
            } else {
                // Stop at batchCumLen allocation, before any multi-gigabyte signal
                // buffer can be allocated. The two FIR allocations precede it.
                injection.operation = Operation::runtimeAllocation;
                injection.remaining = 3;
                rejects<std::runtime_error>([&] { probe.setup(); }, "out of memory");
                require(injection.fired, "Batch allocation sentinel was not reached");
                const std::vector<uint32_t> expected{0, 1073741824u, 2147483648u,
                    3221225472u, 4294967295u};
                require(probe.offsets() == expected, "Automatic last batch wrapped before clamping");
            }
        }
        requireReleased();
        injection.active = false;
    }
}

/** Check real constructor rejection of overflowing random counts and tap indices. */
void checkConfigurationBounds(cudaStream_t stream)
{
    injection = {};
    injection.active = true;
    tdlConfig_t tdl;
    tdl.nBsAnt = tdl.nUeAnt = std::numeric_limits<uint16_t>::max();
    tdl.numPath = std::numeric_limits<uint16_t>::max();
    tdl.sigLenPerAnt = 0;
    rejects<std::invalid_argument>([&] { tdlChan<float, cuComplex> channel(&tdl, 7, stream); },
        "element count");
    requireReleased();
    tdl.nBsAnt = tdl.nUeAnt = 1;
    tdl.numPath = 8;
    tdl.useSimplifiedPdp = false;
    tdl.delaySpread = 1.0e12f;
    rejects<std::invalid_argument>([&] { tdlChan<float, cuComplex> channel(&tdl, 7, stream); },
        "Path delay must fit the supported 16-bit sample range");
    requireReleased();
    cdlConfig_t cdl;
    cdl.sigLenPerAnt = 0;
    cdl.delaySpread = 1.0e12f;
    rejects<std::invalid_argument>([&] { cdlChan<float, cuComplex> channel(&cdl, 7, stream); },
        "Path delay must fit the supported 16-bit sample range");
    requireReleased();
    tdl.delaySpread = cdl.delaySpread = 30.0f;
    cdl.bsAntSize = cdl.ueAntSize = {1, 1, 1, 1, 1};
    for (const uint8_t mode : {uint8_t{1}, uint8_t{2}}) {
        tdl.runMode = cdl.runMode = mode;
        for (const bool zeroSubcarriers : {false, true}) {
            tdl.N_sc = cdl.N_sc = zeroSubcarriers ? 0 : 12;
            tdl.N_sc_Prbg = cdl.N_sc_Prbg = zeroSubcarriers ? 12 : 0;
            rejects<std::invalid_argument>([&] { tdlChan<float, cuComplex> channel(&tdl, 7, stream); },
                "N_sc and N_sc_Prbg must be positive in frequency modes");
            requireReleased();
            rejects<std::invalid_argument>([&] { cdlChan<float, cuComplex> channel(&cdl, 7, stream); },
                "N_sc and N_sc_Prbg must be positive in frequency modes");
            requireReleased();
        }
    }
    injection.active = false;
}

/**
 * Supply a failed close callback without acquiring a real HDF5 resource.
 * @param[in] handle Synthetic handle whose cleanup is being exercised.
 * @return A negative value indicating the injected close failure.
 */
herr_t failHdf5Close(hid_t handle)
{
    (void)handle;
    ++injection.closeFailures;
    return -1;
}

/** Verify export errors close only helper-owned handles and permit a valid retry. */
void checkHdf5Failures(cudaStream_t stream)
{
    std::cout << "HDF5 caller-owned file failure/retry\n" << std::flush;
    const hid_t accessId = H5Pcreate(H5P_FILE_ACCESS);
    gpu3gppchan::detail::ScopedHdf5Handle access(accessId, H5Pclose);
    require(H5Pset_fapl_core(accessId, 1024, false) >= 0, "HDF5 in-memory setup failed");
    hid_t file = H5Fcreate("native-error-regression", H5F_ACC_TRUNC, H5P_DEFAULT, accessId);
    gpu3gppchan::detail::ScopedHdf5Handle fileOwner(file, H5Fclose);
    CUdeviceptr allocation{};
    CHECK_CURESULT(cuMemAlloc(&allocation, sizeof(float)));
    auto* device = reinterpret_cast<float*>(allocation);
    struct ReleaseBuffer final {
        float*& pointer;
        ~ReleaseBuffer() noexcept { gpu3gppchan::detail::releaseDriverDevice(pointer); }
    } releaseBuffer{device};
    const float value = 1.25f;
    CHECK_CURESULT(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(device), &value, sizeof(value), stream));
    CHECK_CURESULT(cuStreamSynchronize(stream));
    hsize_t dimensions[] = {1};
    uint8_t rank = 1;
    hid_t type = H5T_NATIVE_FLOAT;
    const auto write = [&](const char* name) {
        writeHdf5DatasetFromGpu<float>(file, name, type, device, dimensions, rank);
    };
    write("exists");
    const auto objectCount = H5Fget_obj_count(file, H5F_OBJ_ALL);
    require(objectCount == 1, "Successful export leaked HDF5 handles");
    rejects<std::runtime_error>([&] { write("exists"); }, "Failed to create HDF5 dataset: exists");
    require(H5Iis_valid(file) > 0 && H5Fget_obj_count(file, H5F_OBJ_ALL) == objectCount,
        "Creation failure closed caller file or leaked handles");
    injection.failWrite = true;
    rejects<std::runtime_error>([&] { write("write_failure"); }, "Failed to write HDF5 dataset: write_failure");
    require(!injection.failWrite, "HDF5 write injection was not reached");
    require(H5Iis_valid(file) > 0 && H5Fget_obj_count(file, H5F_OBJ_ALL) == objectCount,
        "Write failure closed caller file or leaked handles");
    require(H5Lexists(file, "write_failure", H5P_DEFAULT) == 0,
        "Failed write left a dataset that prevents retry");
    write("write_failure");
    // The common host path also exports channel/carrier metadata.
    gpu3gppchan::detail::writeHdf5DatasetFromHost(
        file, "metadata", type, &value, dimensions, rank);
    hid_t failedType = -1;
    rejects<std::runtime_error>([&] {
        failedType = H5Tcreate(H5T_COMPOUND, sizeof(value));
        const gpu3gppchan::detail::ScopedHdf5Handle owner{failedType, H5Tclose};
        CHECK_HDF5(H5Tinsert(failedType, "invalid", 0, hid_t{-1}));
    }, "H5Tinsert");
    require(H5Iis_valid(failedType) == 0, "Failed datatype insertion leaked its type");
    const auto failedCloses = injection.closeFailures;
    rejects<std::runtime_error>([] {
        const gpu3gppchan::detail::ScopedHdf5Handle owner{0, failHdf5Close};
        throw std::runtime_error("original export error");
    }, "original export error");
    require(injection.closeFailures == failedCloses + 1, "Failed close callback was not invoked");
    // A primary-context device pointer remains exportable on a
    // fresh host thread, matching the preexisting Runtime copy contract.
    std::exception_ptr threadError;
    std::thread exporter([&] {
        try {
            CHECK_CURESULT(cuCtxSetCurrent(nullptr));
            write("fresh_thread");
        } catch (...) {
            threadError = std::current_exception();
        }
    });
    exporter.join();
    if (threadError != nullptr) {
        std::rethrow_exception(threadError);
    }
    write("retry");
    const hid_t datasetId = H5Dopen2(file, "retry", H5P_DEFAULT);
    gpu3gppchan::detail::ScopedHdf5Handle dataset(datasetId, H5Dclose);
    float actual{};
    require(H5Dread(datasetId, type, hid_t{0}, hid_t{0}, H5P_DEFAULT, &actual) >= 0 && actual == value,
        "Caller-owned HDF5 file was unusable after failure");
}

/** Exercise complete native save and cleanup entry points without a current context. */
template <typename Channel, typename Configuration>
void checkFreshThreadSave(Configuration& config, cudaStream_t stream, bool cdl)
{
    injection = {};
    injection.active = true;
    injection.uniformEndpoint = cdl;
    auto channel = std::make_unique<Channel>(&config, 7, stream);
    channel->run(0.0f);
    std::exception_ptr threadError;
    const std::string suffix = cdl ? "_native_fresh_thread_cdl" : "_native_fresh_thread_tdl";
    std::thread exporter([&] {
        try {
            CHECK_CURESULT(cuCtxSetCurrent(nullptr));
            channel->reset();
            channel->run(0.0f);
            CHECK_CURESULT(cuCtxSetCurrent(nullptr));
            if constexpr (std::is_same_v<Channel, tdlChan<float, cuComplex>>) {
                channel->saveTdlChanToH5File(suffix);
            } else {
                channel->saveCdlChanToH5File(suffix);
            }
            // Teardown must also finish pending work from a thread with no context.
            CHECK_CURESULT(cuCtxSetCurrent(nullptr));
            channel.reset();
        } catch (...) {
            threadError = std::current_exception();
        }
    });
    exporter.join();
    if (threadError != nullptr) {
        std::rethrow_exception(threadError);
    }
    require(injection.driverContextErrors == 0, "Save/cleanup failed without a current CUDA context");
    requireReleased();
    bool found = false;
    for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::current_path())) {
        if (!entry.path().filename().string().ends_with(suffix + ".h5")) {
            continue;
        }
        found = true;
        {
            const hid_t file = H5Fopen(entry.path().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
            const gpu3gppchan::detail::ScopedHdf5Handle fileOwner{file, H5Fclose};
            for (uint16_t link = 0; link < config.nUe; ++link) {
                const std::string name = (cdl ? "rayCouplingRandLink" : "thetaRandLink") + std::to_string(link);
                const hid_t dataset = H5Dopen2(file, name.c_str(), H5P_DEFAULT);
                const gpu3gppchan::detail::ScopedHdf5Handle datasetOwner{dataset, H5Dclose};
                const hid_t space = H5Dget_space(dataset);
                const gpu3gppchan::detail::ScopedHdf5Handle spaceOwner{space, H5Sclose};
                const auto count = H5Sget_simple_extent_npoints(space);
                require(count > 0, "Native save omitted random data");
                if (cdl) {
                    std::vector<uint16_t> values(static_cast<size_t>(count));
                    CHECK_HDF5(H5Dread(dataset, H5T_NATIVE_UINT16, hid_t{0}, hid_t{0}, H5P_DEFAULT, values.data()));
                    // Uniform 1.0 draws must leave each 20-ray permutation unchanged.
                    for (size_t i = 0; i < values.size(); ++i) {
                        require(values[i] == i % 20u, "Inclusive cuRAND endpoint corrupted ray permutation");
                    }
                }
            }
        }
        std::filesystem::remove(entry.path());
    }
    require(found, "Native save did not produce an HDF5 output");
    injection.active = false;
}

} // namespace

// These test-only shims call the real libraries except at the selected failure.
// The Runtime shim intentionally exercises the native constructors' Runtime calls.

/**
 * Declare the real Runtime allocation function reached through the linker.
 * @param[out] pointer Receives the allocated device address on success.
 * @param[in] size Number of bytes to allocate.
 * @return The Runtime allocation status.
 */
extern "C" cudaError_t CUDARTAPI __real_cudaMalloc(void** pointer, size_t size);

/**
 * Declare the test wrapper for Runtime allocation and failure injection.
 * @param[out] pointer Receives the allocated device address on success.
 * @param[in] size Number of bytes to allocate.
 * @return The Runtime status, or cudaErrorMemoryAllocation for a test rejection.
 */
extern "C" cudaError_t CUDARTAPI __wrap_cudaMalloc(void** pointer, size_t size);

/**
 * Allocate and track device memory, or inject a bounded Runtime failure.
 * @param[out] pointer Receives the allocated device address on success.
 * @param[in] size Number of bytes to allocate.
 * @return The Runtime status, or cudaErrorMemoryAllocation for a test rejection.
 */
extern "C" cudaError_t CUDARTAPI __wrap_cudaMalloc(void** pointer, size_t size)
{
    if (fail(Operation::runtimeAllocation) ||
        (injection.active && size > maximumTestAllocationBytes)) {
        return cudaErrorMemoryAllocation;
    }
    const auto status = __real_cudaMalloc(pointer, size);
    if (injection.active && status == cudaSuccess) {
        injection.allocations.insert(reinterpret_cast<CUdeviceptr>(*pointer));
    }
    return status;
}

/**
 * Release a Runtime allocation through the real implementation.
 * @param[in] pointer Device address to free.
 * @return The Runtime release status.
 */
extern "C" cudaError_t CUDARTAPI __real_cudaFree(void* pointer);
/**
 * Free and track Runtime-owned allocations during constructor cleanup.
 * @param[in] pointer Device address to free.
 * @return The Runtime release status.
 */
extern "C" cudaError_t CUDARTAPI __wrap_cudaFree(void* pointer)
{
    const auto status = __real_cudaFree(pointer);
    if (injection.active && status == cudaSuccess) {
        injection.allocations.erase(reinterpret_cast<CUdeviceptr>(pointer));
    }
    return status;
}

/**
 * Enqueue a copy through the real Runtime implementation.
 * @param[out] target Destination memory.
 * @param[in] source Source memory.
 * @param[in] size Number of bytes to copy.
 * @param[in] kind Runtime transfer direction.
 * @param[in] stream Explicit transfer stream.
 * @return The Runtime copy status.
 */
extern "C" cudaError_t CUDARTAPI __real_cudaMemcpyAsync(
    void* target, const void* source, size_t size, cudaMemcpyKind kind, cudaStream_t stream);
/**
 * Inject one checked Runtime upload failure without enqueuing invalid work.
 * @param[out] target Destination memory.
 * @param[in] source Source memory.
 * @param[in] size Number of bytes to copy.
 * @param[in] kind Runtime transfer direction.
 * @param[in] stream Explicit transfer stream.
 * @return The Runtime status, or cudaErrorInvalidValue for the selected failure.
 */
extern "C" cudaError_t CUDARTAPI __wrap_cudaMemcpyAsync(
    void* target, const void* source, size_t size, cudaMemcpyKind kind, cudaStream_t stream)
{
    if (fail(Operation::runtimeUpload)) {
        return cudaErrorInvalidValue;
    }
    return __real_cudaMemcpyAsync(target, source, size, kind, stream);
}

/**
 * Complete work through the real Runtime implementation.
 * @param[in] stream Stream to synchronize.
 * @return The Runtime completion status.
 */
extern "C" cudaError_t CUDARTAPI __real_cudaStreamSynchronize(cudaStream_t stream);
/**
 * Complete Runtime work and optionally report an error after real completion.
 * @param[in] stream Stream to synchronize.
 * @return The Runtime status, or cudaErrorInvalidValue for the selected cleanup failure.
 */
extern "C" cudaError_t CUDARTAPI __wrap_cudaStreamSynchronize(cudaStream_t stream)
{
    const auto status = __real_cudaStreamSynchronize(stream);
    if (injection.active && injection.fired && injection.failCleanup && !injection.cleanupFailed) {
        injection.cleanupFailed = true;
        return cudaErrorInvalidValue;
    }
    return status;
}

/**
 * Allocate and track device memory, or inject a bounded Driver failure.
 * @param[out] pointer Receives the allocated device address on success.
 * @param[in] size Number of bytes to allocate.
 * @return The Driver status, or CUDA_ERROR_OUT_OF_MEMORY for a test rejection.
 */
extern "C" CUresult CUDAAPI cuMemAlloc(CUdeviceptr* pointer, size_t size)
{
    if (fail(Operation::driverAllocation) ||
        (injection.active && size > maximumTestAllocationBytes)) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    static const auto real = realFunction<decltype(&cuMemAlloc)>("cuMemAlloc_v2");
    const auto status = real(pointer, size);
    if (injection.active && status == CUDA_SUCCESS) {
        injection.allocations.insert(*pointer);
    }
    return status;
}

/**
 * Free a real device allocation and remove successful releases from tracking.
 * @param[in] pointer Device address to release.
 * @return The Driver release status.
 */
extern "C" CUresult CUDAAPI cuMemFree(CUdeviceptr pointer)
{
    static const auto real = realFunction<decltype(&cuMemFree)>("cuMemFree_v2");
    const auto status = real(pointer);
    if (injection.active && status == CUDA_SUCCESS) {
        injection.allocations.erase(pointer);
    }
    return status;
}

/**
 * Enqueue a real upload on its stream, or inject an upload failure.
 * @param[out] target Device allocation receiving the uploaded bytes.
 * @param[in] source Host data to upload.
 * @param[in] size Number of bytes to upload.
 * @param[in] stream Stream on which to enqueue the upload.
 * @return The Driver status, or CUDA_ERROR_INVALID_VALUE for an injected failure.
 */
extern "C" CUresult CUDAAPI cuMemcpyHtoDAsync(CUdeviceptr target, const void* source, size_t size, CUstream stream)
{
    if (fail(Operation::upload)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    static const auto real = realFunction<decltype(&cuMemcpyHtoDAsync)>("cuMemcpyHtoDAsync_v2");
    return real(target, source, size, stream);
}

/**
 * Count Driver completions before optionally reporting a cleanup failure.
 * @param[in] stream Stream whose queued work must complete.
 * @return The Driver status, or CUDA_ERROR_INVALID_VALUE for the selected cleanup failure.
 */
extern "C" CUresult CUDAAPI cuStreamSynchronize(CUstream stream)
{
    static const auto real = realFunction<decltype(&cuStreamSynchronize)>("cuStreamSynchronize");
    const auto status = real(stream);
    if (injection.active) {
        ++injection.driverCompletions;
        if (status == CUDA_ERROR_INVALID_CONTEXT) {
            ++injection.driverContextErrors;
        }
    }
    if (injection.active && injection.fired && injection.failCleanup && !injection.cleanupFailed) {
        injection.cleanupFailed = true;
        // Complete real work first, then exercise the nonthrowing cleanup check.
        return CUDA_ERROR_INVALID_VALUE;
    }
    return status;
}

/**
 * Create and track a real host cuRAND generator.
 * @param[out] generator Receives the generator handle on success.
 * @param[in] type Random-generator algorithm to create.
 * @return The cuRAND creation status.
 */
extern "C" curandStatus_t CURANDAPI curandCreateGeneratorHost(curandGenerator_t* generator, curandRngType_t type)
{
    static const auto real = realFunction<decltype(&curandCreateGeneratorHost)>("curandCreateGeneratorHost");
    const auto status = real(generator, type);
    if (injection.active && status == CURAND_STATUS_SUCCESS) {
        injection.generators.insert(*generator);
    }
    return status;
}

/**
 * Generate real host random draws, optionally forcing the inclusive upper endpoint.
 * @param[in] generator Existing host cuRAND generator.
 * @param[out] values Buffer receiving the generated values.
 * @param[in] count Number of values in the production draw.
 * @return The real generation status.
 */
extern "C" curandStatus_t CURANDAPI curandGenerateUniform(
    curandGenerator_t generator, float* values, size_t count)
{
    static const auto real = realFunction<decltype(&curandGenerateUniform)>("curandGenerateUniform");
    const auto status = real(generator, values, count);
    if (injection.uniformEndpoint && status == CURAND_STATUS_SUCCESS) {
        std::fill_n(values, count, 1.0f);
    }
    return status;
}

/**
 * Destroy a real cuRAND generator and remove successful releases from tracking.
 * @param[in] generator Generator handle to destroy.
 * @return The cuRAND destruction status.
 */
extern "C" curandStatus_t CURANDAPI curandDestroyGenerator(curandGenerator_t generator)
{
    static const auto real = realFunction<decltype(&curandDestroyGenerator)>("curandDestroyGenerator");
    const auto status = real(generator);
    if (injection.active && status == CURAND_STATUS_SUCCESS) {
        injection.generators.erase(generator);
    }
    return status;
}

/**
 * Declare the real dataset writer reached through the linker.
 * @param[in] dataset Handle of the dataset to write.
 * @param[in] type Datatype of the memory buffer.
 * @param[in] memorySpace Dataspace selecting elements in the memory buffer.
 * @param[in] fileSpace Dataspace selecting elements in the dataset.
 * @param[in] transfer Dataset-transfer property list.
 * @param[in] buffer Source data to write.
 * @return A nonnegative value on success, or a negative value on failure.
 */
extern "C" herr_t __real_H5Dwrite(hid_t dataset, hid_t type, hid_t memorySpace,
    hid_t fileSpace, hid_t transfer, const void* buffer);

/**
 * Declare the test wrapper for dataset writing and failure injection.
 * @param[in] dataset Handle of the dataset to write.
 * @param[in] type Datatype of the memory buffer.
 * @param[in] memorySpace Dataspace selecting elements in the memory buffer.
 * @param[in] fileSpace Dataspace selecting elements in the dataset.
 * @param[in] transfer Dataset-transfer property list.
 * @param[in] buffer Source data to write.
 * @return A nonnegative value on success, or a negative value on failure.
 */
extern "C" herr_t __wrap_H5Dwrite(hid_t dataset, hid_t type, hid_t memorySpace,
    hid_t fileSpace, hid_t transfer, const void* buffer);

/**
 * Write a real dataset, or inject the selected write failure.
 * @param[in] dataset Handle of the dataset to write.
 * @param[in] type Datatype of the memory buffer.
 * @param[in] memorySpace Dataspace selecting elements in the memory buffer.
 * @param[in] fileSpace Dataspace selecting elements in the dataset.
 * @param[in] transfer Dataset-transfer property list.
 * @param[in] buffer Source data to write.
 * @return A nonnegative value on success, or a negative value on failure.
 */
extern "C" herr_t __wrap_H5Dwrite(hid_t dataset, hid_t type, hid_t memorySpace,
    hid_t fileSpace, hid_t transfer, const void* buffer)
{
    if (injection.failWrite) {
        injection.failWrite = false;
        return -1;
    }
    return __real_H5Dwrite(dataset, type, memorySpace, fileSpace, transfer, buffer);
}

/** Run native error/retry checks on the caller-selected GPU; return zero on success. */
int main()
{
    CUstream stream{};
    CUdevice device{};
    CUcontext context{};
    try {
        CHECK_CURESULT(cuInit(0));
        CHECK_CURESULT(cuDeviceGet(&device, 0));
        CHECK_CURESULT(cuDevicePrimaryCtxSetFlags(device, CU_CTX_SCHED_SPIN));
        CHECK_CURESULT(cuDevicePrimaryCtxRetain(&context, device));
        CHECK_CURESULT(cuCtxSetCurrent(context));
        CHECK_CURESULT(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        tdlConfig_t tdl;
        tdl.nUe = 9;
        tdl.nBsAnt = tdl.nUeAnt = 1;
        tdl.sigLenPerAnt = 0;
        tdl.numPath = 8;
        cdlConfig_t cdl;
        cdl.nUe = 9;
        cdl.bsAntSize = cdl.ueAntSize = {1, 1, 1, 1, 1};
        cdl.sigLenPerAnt = 0;
        checkConstruction<tdlChan<float, cuComplex>>(tdl, stream, false);
        checkConstruction<cdlChan<float, cuComplex>>(cdl, stream, true);
        checkFreshThreadSave<tdlChan<float, cuComplex>>(tdl, stream, false);
        checkFreshThreadSave<cdlChan<float, cuComplex>>(cdl, stream, true);
        checkTimingUpload<tdlChan<float, cuComplex>>(tdl, stream);
        checkTimingUpload<cdlChan<float, cuComplex>>(cdl, stream);
        injection = {};
        injection.active = true;
        // Time-only native callers need no subcarriers or PRBG width.
        tdl.N_sc = cdl.N_sc = 0;
        tdl.N_sc_Prbg = cdl.N_sc_Prbg = 0;
        validRetry<tdlChan<float, cuComplex>>(tdl, stream);
        validRetry<cdlChan<float, cuComplex>>(cdl, stream);
        requireReleased();
        injection.active = false;
        checkBatchBounds(stream);
        checkConfigurationBounds(stream);
        checkHdf5Failures(stream);
        CHECK_CURESULT(cuStreamDestroy(stream));
        stream = nullptr;
        CHECK_CURESULT(cuDevicePrimaryCtxRelease(device));
        context = nullptr;
        std::cout << "Native constructor cleanup/retry, batch bounds and HDF5 failures passed\n";
        return 0;
    } catch (const std::exception& error) {
        injection.active = false;
        std::cerr << error.what() << '\n';
        if (stream != nullptr) {
            CHECK_CURESULT_NOEXCEPT(cuStreamDestroy(stream));
        }
        if (context != nullptr) {
            CHECK_CURESULT_NOEXCEPT(cuDevicePrimaryCtxRelease(device));
        }
        return 1;
    }
}
