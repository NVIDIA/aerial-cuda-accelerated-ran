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

#include "sls_chan_crn.cuh"
#include "gpu3gppchanCommon.h"

#include <algorithm>
#include <complex>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <cuda/atomic>
#include <curand_kernel.h>
#include <cufft.h>

namespace gpu3gppchan::detail {
namespace {

// Retained random fields and other channel buffers are accounted separately.
void validateGpuFftAllocation(std::uint32_t count, std::size_t workspaceBytes,
    std::uint64_t budgetBytes)
{
    const auto fixedBytes = static_cast<std::uint64_t>(count) *
        (sizeof(cufftDoubleComplex) + sizeof(double)) + sizeof(unsigned int);
    if (fixedBytes > budgetBytes || workspaceBytes > budgetBytes - fixedBytes) {
        throw std::length_error("CRN GPU FFT requires " + std::to_string(fixedBytes) +
            " buffer bytes plus " + std::to_string(workspaceBytes) +
            " cuFFT workspace bytes; configured budget is " + std::to_string(budgetBytes) +
            " bytes. Increase crn_fft_memory_budget_gib, reduce map bounds, or use spatial_consistency_level=0.");
    }
}

void checkFft(cufftResult result)
{
    if (result != CUFFT_SUCCESS) {
        throw std::runtime_error("CRN cuFFT error " + std::to_string(static_cast<int>(result)));
    }
}

class DeviceAllocation final {
public:
    DeviceAllocation() = default;
    ~DeviceAllocation() noexcept { if (address_) { CHECK_CURESULT_NOEXCEPT(cuMemFree(address_)); } }
    DeviceAllocation(const DeviceAllocation&) = delete;
    DeviceAllocation& operator=(const DeviceAllocation&) = delete;
    DeviceAllocation(DeviceAllocation&& other) noexcept :
        address_(std::exchange(other.address_, 0)), bytes_(std::exchange(other.bytes_, 0)) {}
    DeviceAllocation& operator=(DeviceAllocation&&) = delete;
    void allocate(std::size_t bytes)
    {
        if (bytes == bytes_) { return; }
        if (address_) { CHECK_CURESULT(cuMemFree(address_)); address_ = 0; bytes_ = 0; }
        if (bytes != 0) { CHECK_CURESULT(cuMemAlloc(&address_, bytes)); bytes_ = bytes; }
    }
    [[nodiscard]] CUdeviceptr address() const noexcept { return address_; }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
    template <class T> [[nodiscard]] T* data() const noexcept { return reinterpret_cast<T*>(address_); }
private:
    CUdeviceptr address_{};
    std::size_t bytes_{};
};

class PinnedAllocation final {
public:
    PinnedAllocation() = default;
    ~PinnedAllocation() noexcept { if (address_) { CHECK_CURESULT_NOEXCEPT(cuMemFreeHost(address_)); } }
    PinnedAllocation(const PinnedAllocation&) = delete;
    PinnedAllocation& operator=(const PinnedAllocation&) = delete;
    PinnedAllocation(PinnedAllocation&&) = delete;
    PinnedAllocation& operator=(PinnedAllocation&&) = delete;
    void allocate(std::size_t bytes)
    {
        if (bytes == bytes_) { return; }
        if (address_) { CHECK_CURESULT(cuMemFreeHost(address_)); address_ = nullptr; bytes_ = 0; }
        if (bytes != 0) { CHECK_CURESULT(cuMemAllocHost(&address_, bytes)); bytes_ = bytes; }
    }
    template <class T> [[nodiscard]] T* data() const noexcept { return static_cast<T*>(address_); }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
private:
    void* address_{};
    std::size_t bytes_{};
};

class FftPlan final {
public:
    FftPlan() = default;
    ~FftPlan() noexcept { if (handle_) { (void)cufftDestroy(handle_); } }
    FftPlan(const FftPlan&) = delete;
    FftPlan& operator=(const FftPlan&) = delete;
    FftPlan(FftPlan&&) = delete;
    FftPlan& operator=(FftPlan&&) = delete;
    [[nodiscard]] std::size_t configure(int nx, int ny, CUstream stream)
    {
        if (handle_) { checkFft(cufftDestroy(handle_)); handle_ = 0; }
        checkFft(cufftCreate(&handle_));
        checkFft(cufftSetAutoAllocation(handle_, 0));
        std::size_t workspace = 0;
        checkFft(cufftMakePlan2d(handle_, ny, nx, CUFFT_Z2Z, &workspace));
        checkFft(cufftSetStream(handle_, stream));
        return workspace;
    }
    void setWorkspace(void* workspace) { checkFft(cufftSetWorkArea(handle_, workspace)); }
    void transform(cufftDoubleComplex* values, int direction)
    {
        checkFft(cufftExecZ2Z(handle_, values, values, direction));
    }
private:
    cufftHandle handle_{};
};

// Generation-only resources. Wait before destroying the plan and its buffers,
// including when a CUDA submission or covariance check throws.
struct GpuFftWorkspace final {
    explicit GpuFftWorkspace(CUstream requestedStream) : stream(requestedStream) {}
    ~GpuFftWorkspace() noexcept { CHECK_CURESULT_NOEXCEPT(cuStreamSynchronize(stream)); }
    GpuFftWorkspace(const GpuFftWorkspace&) = delete;
    GpuFftWorkspace& operator=(const GpuFftWorkspace&) = delete;
    GpuFftWorkspace(GpuFftWorkspace&&) = delete;
    GpuFftWorkspace& operator=(GpuFftWorkspace&&) = delete;

    DeviceAllocation noise;
    DeviceAllocation spectrum;
    DeviceAllocation invalidSpectrum;
    DeviceAllocation scratch;
    DeviceAllocation stagedGrid;
    FftPlan plan;
    CUstream stream{};
};

[[nodiscard]] std::uint32_t nextPowerOfTwo(std::uint64_t value)
{
    std::uint32_t result = 1;
    while (result < value) {
        if (result >= (std::uint32_t{1} << 30U)) { throw std::overflow_error("CRN FFT extent is too large"); }
        result *= 2;
    }
    return result;
}

// CPU-only radix-two FFT. Reuse the weights across fields and gather columns
// in small tiles so butterflies operate on contiguous memory.
class CpuFftPlan final {
public:
    CpuFftPlan(std::uint32_t nx, std::uint32_t ny) :
        rows_(nx), columns_(ny), nx_(nx), ny_(ny),
        columnTile_(static_cast<std::size_t>(std::min(nx, TILE_COLUMNS)) * ny) {}

    void forward(std::vector<std::complex<double>>& values) { transform<false>(values); }
    void inverse(std::vector<std::complex<double>>& values) { transform<true>(values); }
    [[nodiscard]] std::size_t workspaceBytes() const noexcept
    {
        return rows_.workspaceBytes() + columns_.workspaceBytes() +
            columnTile_.size() * sizeof(std::complex<double>);
    }
private:
    class LinePlan final {
    public:
        explicit LinePlan(std::uint32_t count) : reversal_(count), weights_(count - 1)
        {
            for (std::uint32_t i = 1, j = 0; i < count; ++i) {
                auto bit = count >> 1U;
                for (; j & bit; bit >>= 1U) { j ^= bit; }
                j ^= bit;
                reversal_[i] = j;
            }
            for (std::uint32_t length = 2; length <= count; length *= 2) {
                const double angle = -2.0 * 3.14159265358979323846 / length;
                const std::complex<double> step{std::cos(angle), std::sin(angle)};
                std::complex<double> weight{1.0, 0.0};
                for (std::uint32_t j = 0; j < length / 2; ++j) {
                    weights_[length / 2 - 1 + j] = weight;
                    weight *= step;
                }
            }
        }

        template <bool INVERSE>
        void transform(std::complex<double>* values) const
        {
            const auto count = static_cast<std::uint32_t>(reversal_.size());
            for (std::uint32_t i = 1; i < count; ++i) {
                if (i < reversal_[i]) { std::swap(values[i], values[reversal_[i]]); }
            }
            for (std::uint32_t length = 2; length <= count; length *= 2) {
                const auto* weights = weights_.data() + length / 2 - 1;
                for (std::uint32_t start = 0; start < count; start += length) {
                    for (std::uint32_t j = 0; j < length / 2; ++j) {
                        const auto weight = INVERSE ? std::conj(weights[j]) : weights[j];
                        const auto even = values[start + j];
                        const auto odd = values[start + j + length / 2] * weight;
                        values[start + j] = even + odd;
                        values[start + j + length / 2] = even - odd;
                    }
                }
            }
            if constexpr (INVERSE) {
                for (std::uint32_t i = 0; i < count; ++i) { values[i] /= count; }
            }
        }
        [[nodiscard]] std::size_t workspaceBytes() const noexcept
        {
            return reversal_.size() * sizeof(std::uint32_t) + weights_.size() * sizeof(std::complex<double>);
        }
    private:
        std::vector<std::uint32_t> reversal_;
        std::vector<std::complex<double>> weights_;
    };

    template <bool INVERSE>
    void transform(std::vector<std::complex<double>>& values)
    {
        for (std::uint32_t y = 0; y < ny_; ++y) {
            rows_.transform<INVERSE>(values.data() + static_cast<std::size_t>(y) * nx_);
        }
        for (std::uint32_t x = 0; x < nx_; x += TILE_COLUMNS) {
            const auto width = std::min(TILE_COLUMNS, nx_ - x);
            for (std::uint32_t y = 0; y < ny_; ++y) {
                for (std::uint32_t col = 0; col < width; ++col) {
                    columnTile_[static_cast<std::size_t>(col) * ny_ + y] =
                        values[static_cast<std::size_t>(y) * nx_ + x + col];
                }
            }
            for (std::uint32_t col = 0; col < width; ++col) {
                columns_.transform<INVERSE>(columnTile_.data() + static_cast<std::size_t>(col) * ny_);
            }
            for (std::uint32_t y = 0; y < ny_; ++y) {
                for (std::uint32_t col = 0; col < width; ++col) {
                    values[static_cast<std::size_t>(y) * nx_ + x + col] =
                        columnTile_[static_cast<std::size_t>(col) * ny_ + y];
                }
            }
        }
    }

    static constexpr std::uint32_t TILE_COLUMNS = 16;
    LinePlan rows_;
    LinePlan columns_;
    std::uint32_t nx_{};
    std::uint32_t ny_{};
    std::vector<std::complex<double>> columnTile_;
};

[[nodiscard]] __host__ __device__ double covariance(std::uint32_t index,
    std::uint32_t nx, std::uint32_t ny, double distance)
{
    const auto x = index % nx;
    const auto y = index / nx;
    const double dx = x < nx - x ? x : nx - x;
    const double dy = y < ny - y ? y : ny - y;
    return distance > 0.0 ? exp(-sqrt(dx * dx + dy * dy) / distance) :
        static_cast<double>(index == 0);
}

__global__ void fillCovariance(cufftDoubleComplex* values, std::uint32_t nx, std::uint32_t ny, double distance)
{
    const std::uint64_t count = static_cast<std::uint64_t>(nx) * ny;
    for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        values[i] = {covariance(static_cast<std::uint32_t>(i), nx, ny, distance), 0.0};
    }
}

__global__ void extractSpectrum(const cufftDoubleComplex* values, double* spectrum,
    std::uint32_t count, unsigned int* invalid)
{
    const double tolerance = 1e-10 * fmax(1.0, values[0].x);
    for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        if (values[i].x < -tolerance || fabs(values[i].y) > tolerance) {
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> error{*invalid};
            error.store(1U, cuda::memory_order_relaxed);
        }
        spectrum[i] = sqrt(fmax(0.0, values[i].x));
    }
}

__global__ void fillFieldNoise(cufftDoubleComplex* values, std::uint32_t count,
    std::uint64_t seed, std::uint32_t field)
{
    for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        curandStatePhilox4_32_10_t random;
        curand_init(seed, crnNoiseSequence(field, static_cast<std::uint32_t>(i)), 0, &random);
        values[i] = {static_cast<double>(curand_normal(&random)), 0.0};
    }
}

__global__ void fillLinkSamples(float* values, std::uint32_t count,
    std::uint64_t seed, std::uint32_t field)
{
    for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        curandStatePhilox4_32_10_t random;
        curand_init(seed, crnNoiseSequence(field, static_cast<std::uint32_t>(i)), 0, &random);
        values[i] = curand_normal(&random);
    }
}

__global__ void applySpectrum(cufftDoubleComplex* values, const double* spectrum, std::uint32_t count)
{
    for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        values[i].x *= spectrum[i];
        values[i].y *= spectrum[i];
    }
}

__global__ void cropField(const cufftDoubleComplex* values, float* output,
    std::uint32_t nx, std::uint32_t ny, std::uint32_t fftX, std::uint32_t fftCount)
{
    const std::uint64_t count = static_cast<std::uint64_t>(nx) * ny;
    for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        output[i] = static_cast<float>(values[(i / nx) * fftX + i % nx].x / fftCount);
    }
}

template <class Kernel, class... Args>
void launch(Kernel kernel, CUstream stream, Args&... args)
{
    CUfunction function{};
    CHECK_CUDAERROR(cudaGetFuncBySymbol(&function, reinterpret_cast<const void*>(kernel)));
    void* arguments[] = {static_cast<void*>(&args)...};
    CHECK_CURESULT(cuLaunchKernel(function, 128, 1, 1, 256, 1, 1, 0, stream, arguments, nullptr));
}

struct Field final {
    std::uint32_t identity{};
    float distance{};
};

} // namespace

struct SpatialCrnFields::State final {
    CrnView shape{};
    std::uint32_t sites{};
    std::array<std::vector<float>, 3> distances;
    std::uint32_t seed{};
    std::uint32_t drop{};
    bool cpuOnly{};
    CUstream stream{};
    std::uint32_t fftX{};
    std::uint32_t fftY{};
    std::uint32_t fftCount{};
    std::uint64_t gpuFftMemoryBudgetBytes{DEFAULT_GPU_FFT_MEMORY_BUDGET_BYTES};
    std::vector<int> floors;
    std::vector<Field> fields;
    std::vector<float> fieldDistances;
    std::vector<std::vector<float>> hostGrids;
    std::vector<const float*> pointers;
    DeviceAllocation deviceFields;
    DeviceAllocation devicePointers;
    DeviceAllocation deviceFloors;
    DeviceAllocation deviceDistances;
    PinnedAllocation hostStaging;
    std::size_t fftWorkBytes{};
    std::size_t cpuFftWorkBytes{};
    bool gridsAllocated{};
    bool ready{};

    ~State() noexcept { if (!cpuOnly && stream && gridsAllocated) { CHECK_CURESULT_NOEXCEPT(cuStreamSynchronize(stream)); } }

    void generateCpu(const std::vector<std::size_t>& order)
    {
        if (shape.consistency == CrnSpatialConsistency::independentLinks) {
            for (const auto index : order) {
                std::seed_seq sequence{seed, drop, fields[index].identity};
                std::mt19937 random{sequence};
                std::normal_distribution<float> normal;
                for (auto& value : hostGrids[index]) { value = normal(random); }
            }
            return;
        }
        CpuFftPlan fft{fftX, fftY};
        cpuFftWorkBytes = fft.workspaceBytes();
        std::vector<std::complex<double>> values(fftCount);
        std::vector<double> rootSpectrum(fftCount);
        float previousDistance = -1.0f;
        for (const auto index : order) {
            const auto field = fields[index];
            if (field.distance != previousDistance) {
                for (std::uint32_t i = 0; i < fftCount; ++i) { values[i] = {covariance(i, fftX, fftY, field.distance), 0.0}; }
                fft.forward(values);
                const double tolerance = 1e-10 * std::max(1.0, values[0].real());
                for (std::uint32_t i = 0; i < fftCount; ++i) {
                    if (values[i].real() < -tolerance || std::abs(values[i].imag()) > tolerance) {
                        throw std::runtime_error("CRN covariance embedding is not positive semidefinite");
                    }
                    rootSpectrum[i] = std::sqrt(std::max(0.0, values[i].real()));
                }
                previousDistance = field.distance;
            }
            std::seed_seq sequence{seed, drop, field.identity};
            std::mt19937 random{sequence};
            std::normal_distribution<double> normal;
            for (auto& value : values) { value = {normal(random), 0.0}; }
            fft.forward(values);
            for (std::uint32_t i = 0; i < fftCount; ++i) { values[i] *= rootSpectrum[i]; }
            fft.inverse(values);
            auto& output = hostGrids[index];
            for (std::uint32_t y = 0; y < shape.ny; ++y) {
                for (std::uint32_t x = 0; x < shape.nx; ++x) {
                    output[static_cast<std::size_t>(y) * shape.nx + x] =
                        static_cast<float>(values[static_cast<std::size_t>(y) * fftX + x].real());
                }
            }
        }
    }

    void allocateDeviceGrids(std::size_t gridSize, std::size_t storageBytes)
    {
        const auto count = fields.size();
        gridsAllocated = false;
        deviceFields.allocate(storageBytes);
        for (std::size_t i = 0; i < count; ++i) {
            pointers[i] = deviceFields.data<float>() + i * gridSize;
        }
        devicePointers.allocate(count * sizeof(float*));
        deviceDistances.allocate(count * sizeof(float));
        gridsAllocated = true;
    }

    void generateGpu(const std::vector<std::size_t>& order,
        std::optional<GpuFftWorkspace>& workspace, bool stageThroughHost, std::size_t residentCount,
        std::vector<std::vector<float>>& stagedHostGrids)
    {
        if (shape.consistency == CrnSpatialConsistency::independentLinks) {
            auto experiment = (static_cast<std::uint64_t>(drop) << 32U) | seed;
            for (const auto index : order) {
                auto* output = const_cast<float*>(pointers[index]);
                auto identity = fields[index].identity;
                auto count = shape.linkPointCount;
                launch(fillLinkSamples, stream, output, count, experiment, identity);
            }
            uploadMetadata();
            return;
        }
        auto& fft = workspace.value();
        cufftDoubleComplex* values{};
        double* rootSpectrum{};
        unsigned int* invalid{};
        if (stageThroughHost) {
            // Borrow the not-yet-populated tail of the packed field bank.
            // Four aligned regions need at most 4 * 255 padding bytes.
            auto cursor = deviceFields.address() + residentCount *
                static_cast<std::size_t>(shape.nx) * shape.ny * sizeof(float);
            const auto region = [&cursor](std::size_t bytes) {
                cursor = (cursor + 255) & ~CUdeviceptr{255};
                const auto address = cursor;
                cursor += bytes;
                return address;
            };
            values = reinterpret_cast<cufftDoubleComplex*>(region(static_cast<std::size_t>(fftCount) * sizeof(cufftDoubleComplex)));
            rootSpectrum = reinterpret_cast<double*>(region(static_cast<std::size_t>(fftCount) * sizeof(double)));
            invalid = reinterpret_cast<unsigned int*>(region(sizeof(unsigned int)));
            fft.plan.setWorkspace(reinterpret_cast<void*>(region(fftWorkBytes)));
        } else {
            fft.noise.allocate(static_cast<std::size_t>(fftCount) * sizeof(cufftDoubleComplex));
            fft.spectrum.allocate(static_cast<std::size_t>(fftCount) * sizeof(double));
            fft.invalidSpectrum.allocate(sizeof(unsigned int));
            fft.scratch.allocate(fftWorkBytes);
            fft.plan.setWorkspace(fft.scratch.data<void>());
            values = fft.noise.data<cufftDoubleComplex>();
            rootSpectrum = fft.spectrum.data<double>();
            invalid = fft.invalidSpectrum.data<unsigned int>();
        }
        const auto gridBytes = static_cast<std::size_t>(shape.nx) * shape.ny * sizeof(float);
        if (stageThroughHost) { fft.stagedGrid.allocate(gridBytes); }
        float previousDistance = -1.0f;
        const std::uint64_t experiment = (static_cast<std::uint64_t>(drop) << 32U) | seed;
        for (const auto index : order) {
            auto field = fields[index];
            if (field.distance != previousDistance) {
                double distance = field.distance;
                launch(fillCovariance, stream, values, fftX, fftY, distance);
                fft.plan.transform(values, CUFFT_FORWARD);
                CHECK_CURESULT(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(invalid), 0, 1, stream));
                launch(extractSpectrum, stream, values, rootSpectrum, fftCount, invalid);
                auto* bad = hostStaging.data<unsigned int>();
                CHECK_CURESULT(cuMemcpyDtoHAsync(bad, reinterpret_cast<CUdeviceptr>(invalid), sizeof(*bad), stream));
                CHECK_CURESULT(cuStreamSynchronize(stream));
                if (*bad != 0) { throw std::runtime_error("CRN covariance embedding is not positive semidefinite"); }
                previousDistance = field.distance;
            }
            auto experimentSeed = experiment;
            launch(fillFieldNoise, stream, values, fftCount, experimentSeed, field.identity);
            fft.plan.transform(values, CUFFT_FORWARD);
            launch(applySpectrum, stream, values, rootSpectrum, fftCount);
            fft.plan.transform(values, CUFFT_INVERSE);
            const bool staged = index >= residentCount;
            float* output = staged ? fft.stagedGrid.data<float>() : const_cast<float*>(pointers[index]);
            launch(cropField, stream, values, output, shape.nx, shape.ny, fftX, fftCount);
            if (staged) {
                CHECK_CURESULT(cuMemcpyDtoHAsync(hostStaging.data<void>(),
                    fft.stagedGrid.address(), gridBytes, stream));
                CHECK_CURESULT(cuStreamSynchronize(stream));
                std::memcpy(stagedHostGrids[index - residentCount].data(), hostStaging.data<void>(), gridBytes);
            }
        }
        if (stageThroughHost) { CHECK_CURESULT(cuStreamSynchronize(stream)); }
        else { uploadMetadata(); }
    }

    void uploadMetadata()
    {
        const auto pointerBytes = pointers.size() * sizeof(float*);
        const auto floorBytes = floors.size() * sizeof(int);
        const auto distanceBytes = fieldDistances.size() * sizeof(float);
        auto* pinnedPointers = hostStaging.data<char>();
        auto* pinnedFloors = pinnedPointers + pointerBytes;
        auto* pinnedDistances = pinnedFloors + floorBytes;
        std::memcpy(pinnedPointers, pointers.data(), pointerBytes);
        std::memcpy(pinnedFloors, floors.data(), floorBytes);
        std::memcpy(pinnedDistances, fieldDistances.data(), distanceBytes);
        CHECK_CURESULT(cuMemcpyHtoDAsync(devicePointers.address(), pinnedPointers, pointerBytes, stream));
        CHECK_CURESULT(cuMemcpyHtoDAsync(deviceFloors.address(), pinnedFloors, floorBytes, stream));
        CHECK_CURESULT(cuMemcpyHtoDAsync(deviceDistances.address(), pinnedDistances, distanceBytes, stream));
        CHECK_CURESULT(cuStreamSynchronize(stream));
    }
};

SpatialCrnFields::SpatialCrnFields(CrnConfig config) :
    state_(std::make_unique<State>())
{
    auto& s = *state_;
    if (config.gpuFftMemoryBudgetBytes == 0) {
        throw std::invalid_argument("CRN GPU FFT memory budget must be positive");
    }
    s.gpuFftMemoryBudgetBytes = config.gpuFftMemoryBudgetBytes;
    if (static_cast<std::uint8_t>(config.consistency) > 2) {
        throw std::invalid_argument("spatial_consistency_level must be 0, 1, or 2");
    }
    s.shape.consistency = config.consistency;
    s.shape.linkPointCount = config.linkPointCount;
    if (config.consistency == CrnSpatialConsistency::independentLinks && config.linkPointCount == 0) {
        throw std::invalid_argument("Independent CRN cache requires at least one link point");
    }
    if (!std::isfinite(config.minX) || !std::isfinite(config.maxX) || !std::isfinite(config.minY) || !std::isfinite(config.maxY) ||
        config.maxX < config.minX || config.maxY < config.minY || config.sites == 0 || config.sites > 65535 ||
        config.maxX - config.minX > 1000000.0f || config.maxY - config.minY > 1000000.0f) {
        throw std::invalid_argument("Invalid CRN grid bounds or site count");
    }
    s.shape.nx = static_cast<std::uint32_t>(std::lround(config.maxX - config.minX)) + 1;
    s.shape.ny = static_cast<std::uint32_t>(std::lround(config.maxY - config.minY)) + 1;
    s.shape.minX = config.minX;
    s.shape.minY = config.minY;
    if (config.consistency != CrnSpatialConsistency::independentLinks &&
        static_cast<std::uint64_t>(s.shape.nx) * s.shape.ny > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("CRN grid exceeds the point ID range");
    }
    s.sites = config.sites;
    s.distances = std::move(config.distances);
    s.seed = config.seed;
    s.cpuOnly = config.cpuOnly;
    s.stream = config.stream;
    s.shape.nlosCount = static_cast<std::uint32_t>(s.distances[0].size());
    s.shape.losCount = static_cast<std::uint32_t>(s.distances[1].size());
    s.shape.indoorCount = static_cast<std::uint32_t>(s.distances[2].size());
    float maxDistance = 0.0f;
    for (const auto& group : s.distances) {
        if (group.empty() || group.size() > 8) { throw std::invalid_argument("Invalid CRN parameter count"); }
        for (float distance : group) {
            if (!std::isfinite(distance) || distance < 0) { throw std::invalid_argument("Invalid CRN correlation distance"); }
            maxDistance = std::max(maxDistance, distance);
        }
    }
    if (config.consistency == CrnSpatialConsistency::independentLinks) {
        for (auto& group : s.distances) { std::fill(group.begin(), group.end(), 0.0f); }
        return;
    }
    // The crop contains no periodic seam. Keep the covariance below exp(-16)
    // at the embedding boundary, and reject meaningful negative eigenvalues.
    const auto paddingExtent = std::ceil(32.0 * maxDistance);
    if (paddingExtent > static_cast<double>(std::uint32_t{1} << 30U)) {
        throw std::overflow_error("CRN FFT extent is too large");
    }
    const auto padding = static_cast<std::uint64_t>(paddingExtent);
    s.fftX = nextPowerOfTwo(std::max<std::uint64_t>(2ULL * s.shape.nx, padding));
    s.fftY = nextPowerOfTwo(std::max<std::uint64_t>(2ULL * s.shape.ny, padding));
    const auto count = static_cast<std::uint64_t>(s.fftX) * s.fftY;
    if (count > std::numeric_limits<std::uint32_t>::max()) { throw std::overflow_error("CRN embedding exceeds the point ID range"); }
    s.fftCount = static_cast<std::uint32_t>(count);
    if (!config.cpuOnly) { validateGpuFftAllocation(s.fftCount, 0, s.gpuFftMemoryBudgetBytes); }
}

SpatialCrnFields::~SpatialCrnFields() noexcept = default;

void SpatialCrnFields::regenerate(std::uint32_t drop, const std::vector<int>& floors)
{
    auto& s = *state_;
    if (!s.cpuOnly) {
        if (isImplicitCrnStreamHandle(reinterpret_cast<std::uintptr_t>(s.stream))) {
            throw std::invalid_argument("GPU CRN generation requires an explicit stream; default streams are unsupported");
        }
        CHECK_CURESULT(cuStreamSynchronize(s.stream));
    }
    s.ready = false;
    s.drop = drop;
    s.floors = s.shape.consistency == CrnSpatialConsistency::independentFloors
        ? floors : std::vector<int>{0};
    if (s.floors.empty()) { s.floors.push_back(0); }
    std::sort(s.floors.begin(), s.floors.end());
    s.floors.erase(std::unique(s.floors.begin(), s.floors.end()), s.floors.end());
    if (s.floors.front() < 0 || s.floors.back() > 2047) { throw std::invalid_argument("Indoor floor is outside [0, 2047]"); }
    s.shape.floorCount = static_cast<std::uint32_t>(s.floors.size());
    std::optional<GpuFftWorkspace> fft;
    if (!s.cpuOnly && s.shape.consistency != CrnSpatialConsistency::independentLinks) {
        // Plan with auto-allocation disabled and reject an insufficient FFT
        // budget before allocating field banks, device metadata, or FFT buffers.
        fft.emplace(s.stream);
        s.fftWorkBytes = fft->plan.configure(static_cast<int>(s.fftX), static_cast<int>(s.fftY), s.stream);
        validateGpuFftAllocation(s.fftCount, s.fftWorkBytes, s.gpuFftMemoryBudgetBytes);
    }
    s.fields.clear();
    for (std::uint32_t site = 0; site < s.sites; ++site) {
        for (auto category : {CrnCategory::los, CrnCategory::nlos, CrnCategory::indoor}) {
            const auto& distances = s.distances[static_cast<std::size_t>(category)];
            const auto layers = category == CrnCategory::indoor ? s.floors.size() : std::size_t{1};
            for (std::size_t layer = 0; layer < layers; ++layer) {
                const auto floor = category == CrnCategory::indoor ? static_cast<std::uint32_t>(s.floors[layer]) : 0U;
                for (std::uint32_t parameter = 0; parameter < distances.size(); ++parameter) {
                    s.fields.push_back({crnFieldId(site, floor, category, parameter), distances[parameter]});
                }
            }
        }
    }
    const auto count = s.fields.size();
    const auto gridSize = s.shape.consistency == CrnSpatialConsistency::independentLinks
        ? static_cast<std::size_t>(s.shape.linkPointCount)
        : static_cast<std::size_t>(s.shape.nx) * s.shape.ny;
    bool stageThroughHost = false;
    auto residentCount = count;
    std::uint64_t storageBytes{};
    if (!s.cpuOnly) {
        const auto gridBytes = static_cast<std::uint64_t>(gridSize) * sizeof(float);
        if (count > std::numeric_limits<std::uint64_t>::max() / gridBytes) {
            throw std::length_error("CRN field storage exceeds the supported byte range");
        }
        const auto fieldBytes = count * gridBytes;
        storageBytes = fieldBytes;
        const auto metadataBytes = static_cast<std::uint64_t>(count) *
            (sizeof(float*) + sizeof(float)) + s.floors.size() * sizeof(int);
        const auto generationBytes = memoryUsage().generationWorkspaceBytes;
        std::size_t freeBytes{}, totalBytes{};
        CHECK_CURESULT(cuMemGetInfo(&freeBytes, &totalBytes));
        // Existing banks can be reused or released when the floor count changes.
        auto availableBytes = static_cast<std::uint64_t>(freeBytes) +
            s.devicePointers.size() + s.deviceDistances.size() + s.deviceFloors.size();
        availableBytes += s.deviceFields.size();
        const bool retainedFits = fieldBytes <= availableBytes && metadataBytes <= availableBytes - fieldBytes;
        const auto stagedStorageBytes = std::max(fieldBytes, generationBytes + 1024);
        const bool generationFits = stagedStorageBytes <= availableBytes &&
            metadataBytes <= availableBytes - stagedStorageBytes &&
            gridBytes <= availableBytes - stagedStorageBytes - metadataBytes;
        if (!retainedFits || (generationBytes > availableBytes - fieldBytes - metadataBytes && !generationFits)) {
            throw std::length_error("Insufficient GPU memory for CRN: " +
                std::to_string(fieldBytes) + " field bytes (" + std::to_string(count) +
                " fields, " + std::to_string(s.floors.size()) + " indoor floors), " +
                std::to_string(metadataBytes) + " metadata bytes, and " +
                std::to_string(generationBytes) + " FFT generation bytes; " +
                std::to_string(availableBytes) + " bytes available including reusable CRN storage. "
                "crn_fft_memory_budget_gib limits FFT storage only. Use a GPU with more free memory "
                "or explicitly select spatial_consistency_level=0 (independent links) or 1 (shared floors).");
        }
        stageThroughHost = generationBytes > availableBytes - fieldBytes - metadataBytes;
        if (stageThroughHost) {
            // Keep the original GPU FFT, field identities and sampling order.
            // Temporary host copies separate generation scratch from retained banks.
            s.gridsAllocated = false;
            storageBytes = stagedStorageBytes;
            // Release mismatched allocations before requesting replacements,
            // but preserve matching banks across resets with the same layout.
            if (s.deviceFields.size() != storageBytes) { s.deviceFields.allocate(0); }
            if (s.devicePointers.size() != count * sizeof(float*)) { s.devicePointers.allocate(0); }
            if (s.deviceDistances.size() != count * sizeof(float)) { s.deviceDistances.allocate(0); }
            if (s.deviceFloors.size() != s.floors.size() * sizeof(int)) { s.deviceFloors.allocate(0); }
            residentCount = (storageBytes - generationBytes - 1024) / gridBytes;
            std::printf("CRN: staging %llu field bytes through host memory during GPU FFT generation\n",
                static_cast<unsigned long long>((count - residentCount) * gridBytes));
        }
    }
    s.pointers.resize(count);
    s.fieldDistances.resize(count);
    // GPU staging belongs to this attempt, so failed generation cannot leave
    // host copies that overwrite freshly generated fields on a later retry.
    std::vector<std::vector<float>> stagedHostGrids;
    if (s.cpuOnly) {
        s.hostGrids.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            s.hostGrids[i].resize(gridSize);
            s.pointers[i] = s.hostGrids[i].data();
        }
    } else if (stageThroughHost) {
        stagedHostGrids.resize(count - residentCount);
        for (auto& grid : stagedHostGrids) { grid.resize(gridSize); }
    }
    if (!s.cpuOnly) {
        s.allocateDeviceGrids(gridSize, storageBytes);
        s.deviceFloors.allocate(s.floors.size() * sizeof(int));
        // Shared by spectrum validation and metadata upload. Both finish before
        // reuse; allocation is confined to explicit configuration/reset work.
        const auto metadataBytes = count * (sizeof(float*) + sizeof(float)) + s.floors.size() * sizeof(int);
        s.hostStaging.allocate(std::max({metadataBytes, sizeof(unsigned int),
            stageThroughHost ? gridSize * sizeof(float) : std::size_t{0}}));
    }
    for (std::size_t i = 0; i < count; ++i) { s.fieldDistances[i] = s.fields[i].distance; }
    std::vector<std::size_t> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return s.fields[a].distance < s.fields[b].distance; });
    if (s.cpuOnly) { s.generateCpu(order); } else { s.generateGpu(order, fft, stageThroughHost, residentCount, stagedHostGrids); }
    fft.reset(); // Release generation resources before reporting retained storage.
    if (stageThroughHost) {
        const auto gridBytes = gridSize * sizeof(float);
        if (storageBytes != count * gridBytes) { s.allocateDeviceGrids(gridSize, count * gridBytes); }
        for (std::size_t i = residentCount; i < count; ++i) {
            std::memcpy(s.hostStaging.data<void>(), stagedHostGrids[i - residentCount].data(), gridBytes);
            CHECK_CURESULT(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(s.pointers[i]),
                s.hostStaging.data<void>(), gridBytes, s.stream));
            CHECK_CURESULT(cuStreamSynchronize(s.stream));
        }
        std::vector<std::vector<float>>{}.swap(stagedHostGrids);
        s.hostStaging.allocate(std::max(count * (sizeof(float*) + sizeof(float)) +
            s.floors.size() * sizeof(int), sizeof(unsigned int)));
        s.uploadMetadata();
    }
    s.ready = true;
    const auto memory = memoryUsage();
    if (s.shape.consistency == CrnSpatialConsistency::independentLinks) {
        std::printf("CRN: cached %u link points per site (no spatial grids)\n", s.shape.linkPointCount);
    }
    std::printf("CRN: spatial consistency level %u, %zu fields, %zu indoor floor layers; field payload %llu bytes, FFT workspace %llu bytes retained, FFT generation workspace %llu bytes (released), metadata %llu bytes, pinned host staging %llu bytes\n",
        static_cast<unsigned int>(s.shape.consistency), count, s.floors.size(), static_cast<unsigned long long>(memory.fieldBytes),
        static_cast<unsigned long long>(memory.workspaceBytes), static_cast<unsigned long long>(memory.generationWorkspaceBytes),
        static_cast<unsigned long long>(memory.metadataBytes),
        static_cast<unsigned long long>(memory.pinnedHostBytes));
}

void SpatialCrnFields::validateFloor(float height) const
{
    if (state_->shape.consistency != CrnSpatialConsistency::independentFloors) { return; }
    if (!std::isfinite(height) || height < 0.0f || height >= 6144.0f) {
        throw std::invalid_argument("Indoor height is outside the supported floor range");
    }
    const auto floor = indoorFloor(height);
    if (!std::binary_search(state_->floors.begin(), state_->floors.end(), floor)) {
        throw std::invalid_argument(
            "Indoor floor was not prepared; reconfigure and reset the channel before changing floors");
    }
}

std::array<float, 8> SpatialCrnFields::sample(std::uint32_t site, CrnCategory category,
    float height, float x, float y, std::uint32_t linkPoint) const
{
    const auto& s = *state_;
    if (!s.ready || !s.cpuOnly || site >= s.sites ||
        (s.shape.consistency == CrnSpatialConsistency::independentLinks && linkPoint >= s.shape.linkPointCount)) {
        throw std::invalid_argument("Invalid CPU CRN sampling request");
    }
    if (category == CrnCategory::indoor) { validateFloor(height); }
    CrnView view = s.shape;
    view.grids = s.pointers.data();
    view.floors = s.floors.data();
    view.distances = s.fieldDistances.data();
    std::array<float, 8> values{};
    const auto count = s.distances[static_cast<std::size_t>(category)].size();
    for (std::uint32_t i = 0; i < count; ++i) { values[i] = view.sample(site, category, height, i, x, y, linkPoint); }
    return values;
}

CrnView SpatialCrnFields::deviceView() const
{
    if (!state_->ready || state_->cpuOnly) { throw std::logic_error("GPU CRN fields are not ready"); }
    CrnView view = state_->shape;
    view.grids = state_->devicePointers.data<const float*>();
    view.floors = state_->deviceFloors.data<int>();
    view.distances = state_->deviceDistances.data<float>();
    return view;
}

CrnMemoryUsage SpatialCrnFields::memoryUsage() const noexcept
{
    const auto& s = *state_;
    std::uint64_t fieldBytes{};
    if (s.cpuOnly) {
        for (const auto& grid : s.hostGrids) { fieldBytes += grid.size() * sizeof(float); }
    } else {
        fieldBytes = s.deviceFields.size();
    }
    // Both CPU and GPU FFT resources are scoped to generation; none remain
    // allocated when this synchronous owner is available to its callers.
    return {fieldBytes, 0,
        static_cast<std::uint64_t>(s.fields.size()) * (sizeof(float*) + sizeof(float)) + s.floors.size() * sizeof(int),
        s.hostStaging.size(),
        static_cast<std::uint64_t>(s.fftCount) * (sizeof(std::complex<double>) + sizeof(double)) +
            s.fftWorkBytes + s.cpuFftWorkBytes + (!s.cpuOnly && s.fftCount != 0 ? sizeof(unsigned int) : 0)};
}

} // namespace gpu3gppchan::detail
