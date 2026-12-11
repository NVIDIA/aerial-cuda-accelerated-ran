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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include "ml_chest_dgl_test_kernel.hpp"
#include <aerial/casts/casts.hpp>
#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>
#include <hdf5.h>

#include "ch_est/chest_factory.hpp"
#include "ch_est/ml_chest/ml_chest_adapter.hpp"
#include "ch_est/ml_chest/ml_chest_routing.hpp"
#include "cuphy.hpp"
#include "datasets.hpp"
#include "ml_chest/ml_chest_plan_config.hpp"
#include "pusch_rx.hpp"
#include "pusch_utils.hpp"

namespace {

constexpr uint16_t kRxAntennas = 4;
constexpr uint16_t kDmrsSymbols = 2;
constexpr double kDefaultMaxNmseDb = -20.0;

constexpr auto kPlanRoutingCeilings = [] {
    std::array<uint32_t, ch_est::kMlBasedPlanCount> ceilings{};
    for (std::size_t plan = 0; plan < ceilings.size(); ++plan) {
        ceilings[plan] = ch_est::mlBasedPlanRoutingMaxPrb(
            mlbased::kPlanMaxPrbs[plan], mlbased::kPlanRoutingMaxPrbs[plan]);
    }
    return ceilings;
}();

/**
 * Find the smallest configured plan covering an allocation.
 * @param[in] prbs Allocation width in PRBs.
 * @return Plan index, or ch_est::kMlBasedPlanCount when no routing ceiling covers the allocation.
 */
[[nodiscard]] constexpr uint32_t configuredPlanForPrbs(const uint32_t prbs) noexcept
{
    for (uint32_t plan = 0; plan < kPlanRoutingCeilings.size(); ++plan) {
        if (prbs <= kPlanRoutingCeilings[plan]) {
            return plan;
        }
    }
    return ch_est::kMlBasedPlanCount;
}

struct Complex32 final {
    float re;
    float im;
};

static_assert(sizeof(Complex32) == 2 * sizeof(float));
static_assert(offsetof(Complex32, re) == 0);
static_assert(offsetof(Complex32, im) == sizeof(float));

struct Options final {
    std::filesystem::path runtime;
    std::filesystem::path tvDir;
    std::filesystem::path outputDir;
    double maxNmseDb{kDefaultMaxNmseDb};
    int gpu{};
};

Options g_options;

class TemporaryMlBasedConfig final {
public:
    explicit TemporaryMlBasedConfig(const std::filesystem::path& runtime)
        : m_path{std::filesystem::temp_directory_path()
                 / ("ml_chest_graph_"
                    + std::to_string(reinterpret_cast<std::uintptr_t>(this)) + ".yaml")}
    {
        std::ofstream config{m_path};
        config << "chest_factory: ml_chest\n"
               << "file: " << std::quoted(runtime.string()) << '\n'
               << "max_batch_size: " << ch_est::MlBasedBatchAssembler::kMaxSamples << '\n'
               << "inputs: []\n"
               << "outputs: []\n";
        config.close();
        if (!config) {
            throw std::runtime_error("Failed to write temporary ML-based ChEst configuration");
        }
    }

    ~TemporaryMlBasedConfig()
    {
        std::error_code error;
        static_cast<void>(std::filesystem::remove(m_path, error));
    }

    TemporaryMlBasedConfig(const TemporaryMlBasedConfig&) = delete;
    TemporaryMlBasedConfig& operator=(const TemporaryMlBasedConfig&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return m_path; }

private:
    std::filesystem::path m_path;
};

struct MlBasedCase final {
    const char* name;
    const char* filename;
    uint16_t nPrb;
    uint16_t nLayers;
    uint8_t expectedDmrsGridMask;
    std::array<uint8_t, 2> dmrsPorts;
};

constexpr std::array<MlBasedCase, 8> kCases{{
    {"16prb_1L", "TVnr_PUSCH_16prb_1L.h5", 16, 1, 0x1, {0, 0}},
    {"64prb_1L", "TVnr_PUSCH_64prb_1L.h5", 64, 1, 0x1, {0, 0}},
    {"136prb_1L", "TVnr_PUSCH_136prb_1L.h5", 136, 1, 0x1, {0, 0}},
    {"273prb_1L", "TVnr_PUSCH_273prb_1L.h5", 273, 1, 0x1, {0, 0}},
    {"64prb_2L_CDM", "TVnr_PUSCH_64prb_2L_CDM.h5", 64, 2, 0x1, {0, 1}},
    {"273prb_2L_CDM", "TVnr_PUSCH_273prb_2L_CDM.h5", 273, 2, 0x1, {0, 1}},
    {"64prb_2L_FDM", "TVnr_PUSCH_64prb_2L_FDM.h5", 64, 2, 0x3, {0, 2}},
    {"273prb_2L_FDM", "TVnr_PUSCH_273prb_2L_FDM.h5", 273, 2, 0x3, {0, 2}},
}};

class H5Handle final {
public:
    using Closer = herr_t (*)(hid_t);

    H5Handle() = default;
    H5Handle(const hid_t id, Closer closer) : m_id{id}, m_closer{closer} {}
    ~H5Handle()
    {
        if (m_id >= 0 && m_closer != nullptr) {
            static_cast<void>(m_closer(m_id));
        }
    }

    H5Handle(const H5Handle&) = delete;
    H5Handle& operator=(const H5Handle&) = delete;

    H5Handle(H5Handle&& other) noexcept
        : m_id{std::exchange(other.m_id, H5I_INVALID_HID)},
          m_closer{std::exchange(other.m_closer, nullptr)}
    {
    }

    H5Handle& operator=(H5Handle&& other) noexcept
    {
        if (this != &other) {
            if (m_id >= 0 && m_closer != nullptr) {
                static_cast<void>(m_closer(m_id));
            }
            m_id = std::exchange(other.m_id, H5I_INVALID_HID);
            m_closer = std::exchange(other.m_closer, nullptr);
        }
        return *this;
    }

    [[nodiscard]] hid_t get() const noexcept { return m_id; }
    [[nodiscard]] explicit operator bool() const noexcept { return m_id >= 0; }

private:
    hid_t m_id{H5I_INVALID_HID};
    Closer m_closer{};
};

struct ComplexTensor final {
    std::vector<hsize_t> dims;
    std::vector<Complex32> values;
};

struct LayerMetrics final {
    double mse{};
    double referencePower{};
    double nmse{};
    double nmseDb{};
    double maxAbsoluteError{};
};

using TensorStrides = std::array<int32_t, 4>;

struct SharedStageResults final {
    std::vector<Complex32> lsEstimate;
    std::vector<Complex32> mmseOutput;
    TensorStrides lsStrides{};
    TensorStrides mmseStrides{};
    uint8_t activeDmrsGridMask{};
};

enum class EstimatorTestExecution { stream, graph, deviceGraph };

struct EstimatorSetupRequest final {
    ch_est::IKernelBuilder* builder{};
    gsl_lite::span<cuphyPuschRxUeGrpPrms_t> hostGroups;
    gsl_lite::span<cuphyPuschRxUeGrpPrms_t> deviceGroups;
    uint16_t count{};
    uint8_t maxDmrsMaxLen{};
    cudaStream_t stream{};
};

// These callbacks borrow one runner's storage and never escape its invocation.
struct EstimatorTestSession final {
    ch_est::IModule& estimator;
    EstimatorSetupRequest validRequest;
    std::function<cuphyStatus_t(const EstimatorSetupRequest&)> setup;
    std::function<void()> upload;
    std::function<void()> reset;
    std::function<void()> poison;
    std::function<void()> poisonOutput;
    std::function<void(bool)> launch;
    std::function<SharedStageResults()> snapshot;
    CUgraphExec parentExec{};
    std::vector<CUgraphNode> mmseNodes;
    std::vector<CUgraphNode> primaryNodes;
};

struct EstimatorTestOptions final {
    const char* factoryConfig{};
    uint32_t groups{1};
    uint32_t perPrgGroups{};
    bool perPrgEnabled{};
    EstimatorTestExecution execution{EstimatorTestExecution::stream};
    bool earlyHarq{};
    bool fp16DataRx{true};
    bool fp16Output{};
    bool dftPipelineEnabled{};
    bool poisonUnreadyLs{};
    // Called synchronously before poisoning; the snapshot reference must not escape.
    std::function<void(const SharedStageResults&)> inspectSubslot;
    std::function<void(EstimatorTestSession&)> exercise;
};

struct EstimatorTestGraphs final {
    CUgraph parent{};
    CUgraph launcher{};
    CUgraphExec parentExec{};
    CUgraphExec launcherExec{};

    EstimatorTestGraphs() = default;
    EstimatorTestGraphs(const EstimatorTestGraphs&) = delete;
    EstimatorTestGraphs& operator=(const EstimatorTestGraphs&) = delete;
    EstimatorTestGraphs(EstimatorTestGraphs&&) = delete;
    EstimatorTestGraphs& operator=(EstimatorTestGraphs&&) = delete;
    ~EstimatorTestGraphs()
    {
        if (launcherExec != nullptr) {
            static_cast<void>(cuGraphExecDestroy(launcherExec));
        }
        if (parentExec != nullptr) {
            static_cast<void>(cuGraphExecDestroy(parentExec));
        }
        if (launcher != nullptr) {
            static_cast<void>(cuGraphDestroy(launcher));
        }
        if (parent != nullptr) {
            static_cast<void>(cuGraphDestroy(parent));
        }
    }
};

[[nodiscard]] std::size_t stridedIndex(const uint32_t index0,
                                       const uint32_t index1,
                                       const uint32_t index2,
                                       const uint32_t index3,
                                       const TensorStrides& strides)
{
    return static_cast<std::size_t>(index0) * static_cast<std::size_t>(strides[0])
        + static_cast<std::size_t>(index1) * static_cast<std::size_t>(strides[1])
        + static_cast<std::size_t>(index2) * static_cast<std::size_t>(strides[2])
        + static_cast<std::size_t>(index3) * static_cast<std::size_t>(strides[3]);
}

[[nodiscard]] bool tensorStorageFits(const std::size_t storageElements,
                                     const std::array<std::size_t, 4>& dimensions,
                                     const TensorStrides& strides)
{
    if (storageElements == 0) {
        return false;
    }
    std::size_t maximumIndex = 0;
    for (std::size_t dimension = 0; dimension < dimensions.size(); ++dimension) {
        if (dimensions[dimension] == 0 || strides[dimension] <= 0) {
            return false;
        }
        maximumIndex += (dimensions[dimension] - 1)
            * static_cast<std::size_t>(strides[dimension]);
    }
    return maximumIndex < storageElements;
}

[[noreturn]] void throwHdf5Error(const std::filesystem::path& path,
                                 const std::string_view dataset,
                                 const std::string_view operation)
{
    std::ostringstream message;
    message << "HDF5 " << operation << " failed for dataset '" << dataset << "' in " << path;
    throw std::runtime_error(message.str());
}

H5Handle createComplexDatatype(const std::filesystem::path& path,
                               const std::string_view datasetName)
{
    H5Handle datatype{H5Tcreate(H5T_COMPOUND, sizeof(Complex32)), H5Tclose};
    if (!datatype
        || H5Tinsert(datatype.get(), "re", offsetof(Complex32, re), H5T_NATIVE_FLOAT) < 0
        || H5Tinsert(datatype.get(), "im", offsetof(Complex32, im), H5T_NATIVE_FLOAT) < 0) {
        throwHdf5Error(path, datasetName, "complex datatype creation");
    }
    return datatype;
}

ComplexTensor readComplexTensor(const std::filesystem::path& path, const std::string_view datasetName)
{
    H5Handle file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose};
    if (!file) {
        throwHdf5Error(path, datasetName, "file open");
    }

    const std::string datasetString{datasetName};
    H5Handle dataset{H5Dopen2(file.get(), datasetString.c_str(), H5P_DEFAULT), H5Dclose};
    if (!dataset) {
        throwHdf5Error(path, datasetName, "open");
    }

    H5Handle dataspace{H5Dget_space(dataset.get()), H5Sclose};
    if (!dataspace) {
        throwHdf5Error(path, datasetName, "dataspace lookup");
    }
    const int rank = H5Sget_simple_extent_ndims(dataspace.get());
    if (rank <= 0) {
        throwHdf5Error(path, datasetName, "rank lookup");
    }

    ComplexTensor tensor;
    tensor.dims.resize(static_cast<std::size_t>(rank));
    if (H5Sget_simple_extent_dims(dataspace.get(), tensor.dims.data(), nullptr) < 0) {
        throwHdf5Error(path, datasetName, "dimension lookup");
    }

    std::size_t elementCount = 1;
    for (const hsize_t dim : tensor.dims) {
        if (dim == 0 || dim > std::numeric_limits<std::size_t>::max() / elementCount) {
            throwHdf5Error(path, datasetName, "dimension validation");
        }
        elementCount *= static_cast<std::size_t>(dim);
    }
    tensor.values.resize(elementCount);

    H5Handle memoryType = createComplexDatatype(path, datasetName);
    if (H5Dread(dataset.get(), memoryType.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT, tensor.values.data()) < 0) {
        throwHdf5Error(path, datasetName, "read");
    }
    return tensor;
}

void writeComplexDataset(const hid_t file,
                         const std::filesystem::path& path,
                         const std::string_view datasetName,
                         const std::vector<hsize_t>& dims,
                         const std::vector<Complex32>& values)
{
    H5Handle dataspace{
        H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr), H5Sclose};
    if (!dataspace) {
        throwHdf5Error(path, datasetName, "output dataspace creation");
    }
    H5Handle datatype = createComplexDatatype(path, datasetName);
    const std::string name{datasetName};
    H5Handle dataset{H5Dcreate2(file,
                                name.c_str(),
                                datatype.get(),
                                dataspace.get(),
                                H5P_DEFAULT,
                                H5P_DEFAULT,
                                H5P_DEFAULT),
                     H5Dclose};
    if (!dataset) {
        throwHdf5Error(path, datasetName, "output creation");
    }
    if (H5Dwrite(dataset.get(),
                 datatype.get(),
                 H5S_ALL,
                 H5S_ALL,
                 H5P_DEFAULT,
                 values.data()) < 0) {
        throwHdf5Error(path, datasetName, "write");
    }
}

void writeMetricDataset(const hid_t file,
                        const std::filesystem::path& path,
                        const std::string_view datasetName,
                        const std::vector<double>& values)
{
    const hsize_t elementCount = values.size();
    H5Handle dataspace{H5Screate_simple(1, &elementCount, nullptr), H5Sclose};
    if (!dataspace) {
        throwHdf5Error(path, datasetName, "metric dataspace creation");
    }
    const std::string name{datasetName};
    H5Handle dataset{H5Dcreate2(file,
                                name.c_str(),
                                H5T_NATIVE_DOUBLE,
                                dataspace.get(),
                                H5P_DEFAULT,
                                H5P_DEFAULT,
                                H5P_DEFAULT),
                     H5Dclose};
    if (!dataset) {
        throwHdf5Error(path, datasetName, "metric creation");
    }
    if (H5Dwrite(dataset.get(),
                 H5T_NATIVE_DOUBLE,
                 H5S_ALL,
                 H5S_ALL,
                 H5P_DEFAULT,
                 values.data()) < 0) {
        throwHdf5Error(path, datasetName, "metric write");
    }
}

void writeOutputArtifact(const MlBasedCase& testCase,
                         const uint32_t nPilotSubcarriers,
                         const uint32_t nOutputSubcarriers,
                         const std::vector<Complex32>& lsReference,
                         const std::vector<Complex32>& sharedLsEstimate,
                         const TensorStrides& sharedLsStrides,
                         const std::vector<Complex32>& mmseOutput,
                         const TensorStrides& mmseStrides,
                         const std::vector<Complex32>& fullOutput,
                         const std::vector<Complex32>& pilotOutput,
                         const std::vector<LayerMetrics>& metrics)
{
    if (g_options.outputDir.empty()) {
        return;
    }

    const std::filesystem::path outputPath =
        g_options.outputDir / (std::string{testCase.name} + "_ml_chest_output.h5");
    H5Handle file{H5Fcreate(outputPath.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose};
    if (!file) {
        throwHdf5Error(outputPath, "<file>", "output file creation");
    }

    writeComplexDataset(file.get(),
                        outputPath,
                        "reference_H_est_LS_org",
                        {kRxAntennas, testCase.nLayers, nPilotSubcarriers, kDmrsSymbols},
                        lsReference);

    // HDF5 stores the last dimension contiguously. Convert the native cuPHY
    // tensor, whose actual strides are carried separately, before writing it.
    std::vector<Complex32> sharedLsRowMajor(
        static_cast<std::size_t>(nPilotSubcarriers)
        * testCase.nLayers * kRxAntennas * kDmrsSymbols);
    for (uint32_t pilot = 0; pilot < nPilotSubcarriers; ++pilot) {
        for (uint16_t layer = 0; layer < testCase.nLayers; ++layer) {
            for (uint16_t rx = 0; rx < kRxAntennas; ++rx) {
                for (uint16_t dmrs = 0; dmrs < kDmrsSymbols; ++dmrs) {
                    const std::size_t sourceIndex =
                        stridedIndex(pilot, layer, rx, dmrs, sharedLsStrides);
                    const std::size_t destinationIndex =
                        (((static_cast<std::size_t>(pilot) * testCase.nLayers + layer)
                          * kRxAntennas + rx) * kDmrsSymbols) + dmrs;
                    sharedLsRowMajor[destinationIndex] = sharedLsEstimate[sourceIndex];
                }
            }
        }
    }
    writeComplexDataset(file.get(),
                        outputPath,
                        "stage1_H_est_LS",
                        {nPilotSubcarriers, testCase.nLayers, kRxAntennas, kDmrsSymbols},
                        sharedLsRowMajor);

    // Preserve the conventional cuPHY reference layout for tooling that
    // expects reference_H_est0: [dmrs, subcarrier, layer, rx].
    const std::size_t mmseElementCount = static_cast<std::size_t>(kRxAntennas)
        * testCase.nLayers * nOutputSubcarriers * kDmrsSymbols;
    std::vector<Complex32> mmseReference(mmseElementCount);
    std::vector<Complex32> mmseRowMajor(mmseElementCount);
    for (uint16_t rx = 0; rx < kRxAntennas; ++rx) {
        for (uint16_t layer = 0; layer < testCase.nLayers; ++layer) {
            for (uint32_t subcarrier = 0; subcarrier < nOutputSubcarriers; ++subcarrier) {
                for (uint16_t dmrs = 0; dmrs < kDmrsSymbols; ++dmrs) {
                    const std::size_t sourceIndex =
                        stridedIndex(rx, layer, subcarrier, dmrs, mmseStrides);
                    const std::size_t fullIndex =
                        (((static_cast<std::size_t>(rx) * testCase.nLayers + layer)
                          * nOutputSubcarriers + subcarrier) * kDmrsSymbols) + dmrs;
                    const std::size_t referenceIndex =
                        (((static_cast<std::size_t>(dmrs) * nOutputSubcarriers + subcarrier)
                          * testCase.nLayers + layer) * kRxAntennas) + rx;
                    mmseRowMajor[fullIndex] = mmseOutput[sourceIndex];
                    mmseReference[referenceIndex] = mmseOutput[sourceIndex];
                }
            }
        }
    }
    writeComplexDataset(file.get(),
                        outputPath,
                        "reference_H_est0",
                        {kDmrsSymbols, nOutputSubcarriers, testCase.nLayers, kRxAntennas},
                        mmseReference);
    writeComplexDataset(file.get(),
                        outputPath,
                        "mmse_H_est_full",
                        {kRxAntennas, testCase.nLayers, nOutputSubcarriers, kDmrsSymbols},
                        mmseRowMajor);
    writeComplexDataset(file.get(),
                        outputPath,
                        "mlbased_H_est_full",
                        {kRxAntennas, testCase.nLayers, nOutputSubcarriers, kDmrsSymbols},
                        fullOutput);
    writeComplexDataset(file.get(),
                        outputPath,
                        "mlbased_H_est_pilots",
                        {kRxAntennas, testCase.nLayers, nPilotSubcarriers, kDmrsSymbols},
                        pilotOutput);

    std::vector<double> mse;
    std::vector<double> referencePower;
    std::vector<double> nmse;
    std::vector<double> nmseDb;
    std::vector<double> maxAbsoluteError;
    mse.reserve(metrics.size());
    referencePower.reserve(metrics.size());
    nmse.reserve(metrics.size());
    nmseDb.reserve(metrics.size());
    maxAbsoluteError.reserve(metrics.size());
    for (const LayerMetrics& layer : metrics) {
        mse.push_back(layer.mse);
        referencePower.push_back(layer.referencePower);
        nmse.push_back(layer.nmse);
        nmseDb.push_back(layer.nmseDb);
        maxAbsoluteError.push_back(layer.maxAbsoluteError);
    }
    writeMetricDataset(file.get(), outputPath, "mlbased_mse", mse);
    writeMetricDataset(file.get(), outputPath, "mlbased_reference_power", referencePower);
    writeMetricDataset(file.get(), outputPath, "mlbased_nmse", nmse);
    writeMetricDataset(file.get(), outputPath, "mlbased_nmse_db", nmseDb);
    writeMetricDataset(file.get(), outputPath, "mlbased_max_abs_error", maxAbsoluteError);

    std::cout << "MLBASED_OUTPUT case=" << testCase.name << " file=" << outputPath << '\n';
}

void checkCu(const CUresult status, const std::string_view operation)
{
    if (status != CUDA_SUCCESS) {
        const char* errorName = nullptr;
        const char* errorString = nullptr;
        static_cast<void>(cuGetErrorName(status, &errorName));
        static_cast<void>(cuGetErrorString(status, &errorString));
        std::ostringstream message;
        message << operation << " failed ("
                << (errorName != nullptr ? errorName : "unknown") << "): "
                << (errorString != nullptr ? errorString : "unknown error");
        throw std::runtime_error(message.str());
    }
}

[[nodiscard]] CUdeviceptr devicePointer(const void* const pointer) noexcept
{
    return reinterpret_cast<CUdeviceptr>(pointer);
}

[[nodiscard]] CUstream driverStream(const cudaStream_t stream) noexcept
{
    return reinterpret_cast<CUstream>(stream);
}

class DeviceBuffer final {
public:
    explicit DeviceBuffer(const std::size_t bytes) : m_bytes{bytes}
    {
        checkCu(cuMemAlloc(&m_data, m_bytes), "cuMemAlloc");
    }

    ~DeviceBuffer()
    {
        if (m_data != 0) {
            static_cast<void>(cuMemFree(m_data));
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    [[nodiscard]] void* get() const noexcept { return reinterpret_cast<void*>(m_data); }
    [[nodiscard]] CUdeviceptr device() const noexcept { return m_data; }
    [[nodiscard]] std::size_t bytes() const noexcept { return m_bytes; }

private:
    CUdeviceptr m_data{};
    std::size_t m_bytes{};
};

class CudaStream final {
public:
    CudaStream()
    {
        checkCu(cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    }

    ~CudaStream()
    {
        if (m_stream != nullptr) {
            static_cast<void>(cuStreamDestroy(m_stream));
        }
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept
    {
        return reinterpret_cast<cudaStream_t>(m_stream);
    }

private:
    CUstream m_stream{};
};

class CallerStreamGate final {
public:
    explicit CallerStreamGate(const cudaStream_t caller) : m_caller{driverStream(caller)}
    {
        checkCu(cuMemsetD32(m_word.device(), 0, 1), "stream gate initialization");
        checkCu(cuStreamWaitValue32(m_caller, m_word.device(), 1, CU_STREAM_WAIT_VALUE_EQ),
                "stream gate wait");
    }

    ~CallerStreamGate() noexcept
    {
        static_cast<void>(cuStreamWriteValue32(driverStream(m_release.get()), m_word.device(), 1, 0));
        static_cast<void>(cuStreamSynchronize(m_caller));
    }

    CallerStreamGate(const CallerStreamGate&) = delete;
    CallerStreamGate& operator=(const CallerStreamGate&) = delete;

private:
    CUstream m_caller{};
    DeviceBuffer m_word{sizeof(uint32_t)};
    CudaStream m_release;
};

class PrimaryContext final {
public:
    explicit PrimaryContext(const int ordinal)
    {
        checkCu(cuDeviceGet(&m_device, ordinal), "cuDeviceGet");
        checkCu(cuDevicePrimaryCtxSetFlags(m_device, CU_CTX_SCHED_SPIN),
                "cuDevicePrimaryCtxSetFlags");
        CUcontext context{};
        checkCu(cuDevicePrimaryCtxRetain(&context, m_device), "cuDevicePrimaryCtxRetain");
        try {
            checkCu(cuCtxSetCurrent(context), "cuCtxSetCurrent");
        } catch (...) {
            static_cast<void>(cuDevicePrimaryCtxRelease(m_device));
            throw;
        }
    }

    ~PrimaryContext()
    {
        static_cast<void>(cuCtxSetCurrent(nullptr));
        static_cast<void>(cuDevicePrimaryCtxRelease(m_device));
    }

    PrimaryContext(const PrimaryContext&) = delete;
    PrimaryContext& operator=(const PrimaryContext&) = delete;

private:
    CUdevice m_device{};
};

[[nodiscard]] std::size_t referenceIndex(const uint16_t rx,
                                         const uint16_t layer,
                                         const uint32_t pilot,
                                         const uint16_t dmrs,
                                         const uint16_t nLayers,
                                         const uint32_t nPilotSubcarriers)
{
    return (((static_cast<std::size_t>(rx) * nLayers + layer) * nPilotSubcarriers + pilot)
            * kDmrsSymbols) + dmrs;
}

[[nodiscard]] std::size_t outputIndex(const uint16_t rx,
                                      const uint16_t layer,
                                      const uint32_t subcarrier,
                                      const uint16_t dmrs,
                                      const uint16_t nLayers,
                                      const uint32_t nOutputSubcarriers)
{
    return (((static_cast<std::size_t>(rx) * nLayers + layer) * nOutputSubcarriers + subcarrier)
            * kDmrsSymbols) + dmrs;
}

void checkCuphy(const cuphyStatus_t status, const std::string_view operation)
{
    if (status != CUPHY_STATUS_SUCCESS) {
        std::ostringstream message;
        message << operation << " failed: " << cuphyGetErrorString(status);
        throw std::runtime_error(message.str());
    }
}

void requireMmseCase(const bool condition,
                     const MlBasedCase& testCase,
                     const std::string_view detail)
{
    if (!condition) {
        throw std::runtime_error(
            "MMSE setup for " + std::string{testCase.filename} + " failed: " + std::string{detail});
    }
}

[[nodiscard]] std::vector<CUgraphNode> graphNodeDependencies(CUgraphNode node);

SharedStageResults runSharedStage1AndMmse(const std::filesystem::path& tvPath,
                                         const MlBasedCase& testCase,
                                         const cudaStream_t stream,
                                         const EstimatorTestOptions options = {})
{
    constexpr bool kCpuCopyOn = false;
    constexpr bool kEnableCpuToGpuDescriptorCopy = false;
    constexpr uint8_t kDisableFrontLoadedDmrsProcessing = 0;

    const std::vector<std::string> inputFilenames{tvPath.string()};
    StaticApiDataset staticDataset{inputFilenames, stream};
    DynApiDataset dynamicDataset{
        inputFilenames, stream, 0, kCpuCopyOn, options.fp16DataRx ? 1U : 0U};
    checkCu(cuStreamSynchronize(driverStream(stream)), "MMSE TV upload");

    // Ignore the TV's factory setting. Ordinary calls run conventional MMSE;
    // fallback regression calls explicitly select the ML integration.
    staticDataset.puschStatPrms.puschrxChestFactorySettingsFilename = options.factoryConfig;
    staticDataset.puschStatPrms.enablePerPrgChEst = options.perPrgEnabled ? 1 : 0;
    staticDataset.puschStatPrms.enableDftSOfdm = options.dftPipelineEnabled ? 1 : 0;
    staticDataset.puschStatPrms.chEstAlgo =
        PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST;
    cuphyChEstSettings chEstSettings{&staticDataset.puschStatPrms, stream};

    requireMmseCase(dynamicDataset.cellGrpDynPrm.nUeGrps == 1, testCase, "exactly one TV group is required");
    const uint32_t nUeGroups = options.groups;
    requireMmseCase(nUeGroups > 0 && nUeGroups <= MAX_N_USER_GROUPS_SUPPORTED
                        && std::in_range<uint16_t>(nUeGroups) && options.perPrgGroups <= nUeGroups,
                    testCase, "fallback fixture group count exceeds PUSCH capacity");
    cuphy::buffer<cuphyPuschRxUeGrpPrms_t, cuphy::pinned_alloc> ueGroupsCpu{nUeGroups};
    cuphy::buffer<cuphyPuschRxUeGrpPrms_t, cuphy::device_alloc> ueGroupsGpu{nUeGroups};

    bool subSlotProcessingFrontLoadedDmrsEnabled = true;
    uint8_t maxDmrsMaxLen = 1;
    const uint32_t maxNPrbAlloc = getMaxNPrbAlloc(&staticDataset.puschStatPrms);
    uint32_t derivedMaxNPrb = 0;
    const cuphyStatus_t frontEndStatus = PuschRx::expandFrontEndParameters(
        &dynamicDataset.puschDynPrm,
        &staticDataset.puschStatPrms,
        ueGroupsCpu.addr(),
        subSlotProcessingFrontLoadedDmrsEnabled,
        maxDmrsMaxLen,
        staticDataset.puschStatPrms.enableRssiMeasurement,
        maxNPrbAlloc,
        derivedMaxNPrb);
    requireMmseCase(frontEndStatus == CUPHY_STATUS_SUCCESS,
                    testCase,
                    "front-end parameter expansion failed");

    cuphyPuschRxUeGrpPrms_t& ueGroup = ueGroupsCpu[0];
    requireMmseCase(ueGroup.nPrb == testCase.nPrb, testCase, "TV PRB count does not match the case");
    requireMmseCase(ueGroup.nLayers == testCase.nLayers,
                    testCase,
                    "TV layer count does not match the case");
    requireMmseCase(ueGroup.nRxAnt == kRxAntennas,
                    testCase,
                    "TV RX-antenna count does not match the test contract");
    requireMmseCase(ueGroup.nDmrsSyms == kDmrsSymbols,
                    testCase,
                    "TV DMRS-symbol count does not match the test contract");
    requireMmseCase(ueGroup.dmrsMaxLen == 1 && ueGroup.dmrsAddlnPos == kDmrsSymbols - 1
                        && ueGroup.enableTfPrcd == 0,
                    testCase, "fixture requires CP-OFDM with two single-symbol DMRS occasions");
    requireMmseCase(ueGroup.activeDMRSGridBmsk == testCase.expectedDmrsGridMask,
                    testCase,
                    "derived active DMRS-grid mask does not match the test contract");
    for (uint16_t layer = 0; layer < testCase.nLayers; ++layer) {
        requireMmseCase(ueGroup.dmrsPortIdxs[layer] == testCase.dmrsPorts[layer],
                        testCase, "TV DMRS ports do not match the case");
    }

    const uint32_t nPilotSubcarriers = static_cast<uint32_t>(testCase.nPrb) * 6;
    const uint32_t nOutputSubcarriers = 2 * nPilotSubcarriers;
    cuphy::tensor_device lsEstimate{
        CUPHY_C_32F,
        static_cast<int>(nPilotSubcarriers * nUeGroups),
        static_cast<int>(testCase.nLayers),
        static_cast<int>(kRxAntennas),
        static_cast<int>(kDmrsSymbols),
        cuphy::tensor_flags::align_tight};
    cuphy::tensor_device mmseOutput{
        options.fp16Output ? CUPHY_C_16F : CUPHY_C_32F,
        static_cast<int>(kRxAntennas * nUeGroups),
        static_cast<int>(testCase.nLayers),
        static_cast<int>(nOutputSubcarriers),
        static_cast<int>(kDmrsSymbols),
        cuphy::tensor_flags::align_tight};
    cuphy::tensor_device dmrsDelayMean{
        CUPHY_R_32F,
        static_cast<int>(CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST * nUeGroups),
        cuphy::tensor_flags::align_tight};
    cuphy::tensor_device dmrsAccum{
        CUPHY_C_32F,
        static_cast<int>(2U * nUeGroups),
        cuphy::tensor_flags::align_tight};
    checkCu(cuMemsetD8Async(devicePointer(lsEstimate.addr()),
                            0,
                            lsEstimate.desc().get_size_in_bytes(),
                            driverStream(stream)),
            "MMSE LS tensor initialization");
    checkCu(cuMemsetD8Async(devicePointer(mmseOutput.addr()),
                            0,
                            mmseOutput.desc().get_size_in_bytes(),
                            driverStream(stream)),
            "MMSE output tensor initialization");
    checkCu(cuMemsetD8Async(devicePointer(dmrsDelayMean.addr()),
                            0,
                            dmrsDelayMean.desc().get_size_in_bytes(),
                            driverStream(stream)),
            "MMSE delay tensor initialization");
    checkCu(cuMemsetD8Async(devicePointer(dmrsAccum.addr()),
                            0,
                            dmrsAccum.desc().get_size_in_bytes(),
                            driverStream(stream)),
            "MMSE accumulation tensor initialization");

    cuphyTensorPrm_t tensorParameters{};
    tensorParameters.desc = lsEstimate.desc().handle();
    tensorParameters.pAddr = lsEstimate.addr();
    copyTensorPrm2Info(tensorParameters, ueGroup.tInfoDmrsLSEst);
    tensorParameters.desc = mmseOutput.desc().handle();
    tensorParameters.pAddr = mmseOutput.addr();
    copyTensorPrm2Info(tensorParameters, ueGroup.tInfoHEst);
    tensorParameters.desc = dmrsDelayMean.desc().handle();
    tensorParameters.pAddr = dmrsDelayMean.addr();
    copyTensorPrm2Info(tensorParameters, ueGroup.tInfoDmrsDelayMean);
    tensorParameters.desc = dmrsAccum.desc().handle();
    tensorParameters.pAddr = dmrsAccum.addr();
    copyTensorPrm2Info(tensorParameters, ueGroup.tInfoDmrsAccum);
    const uint16_t cellParameterIndex =
        dynamicDataset.cellGrpDynPrm.pUeGrpPrms[0].pCellPrm->cellPrmDynIdx;
    copyTensorPrm2Info(dynamicDataset.DataIn.pTDataRx[cellParameterIndex], ueGroup.tInfoDataRx);
    requireMmseCase(ueGroup.tInfoDmrsLSEst.strides[0] == 1 && ueGroup.tInfoHEst.strides[0] == 1,
                    testCase, "group offsets require tightly packed first tensor axes");
    const auto prototypeGroup = ueGroup;
    for (uint32_t index = 0; index < nUeGroups; ++index) {
        auto& group = ueGroupsCpu[index];
        group = prototypeGroup;
        // Clone genuine TV metadata and read-only DataRx. Partition the first
        // tensor axis so LS, HEst, delay and accumulation never alias groups.
        group.tInfoDmrsLSEst.pAddr = aerial::casts::assume_cast<Complex32>(lsEstimate.addr()) + index * nPilotSubcarriers;
        const std::size_t outputElementBytes = options.fp16Output ? sizeof(__half2) : sizeof(Complex32);
        group.tInfoHEst.pAddr = aerial::casts::assume_cast<uint8_t>(mmseOutput.addr())
            + index * kRxAntennas * outputElementBytes;
        group.tInfoDmrsDelayMean.pAddr = aerial::casts::assume_cast<float>(dmrsDelayMean.addr())
            + index * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST;
        group.tInfoDmrsAccum.pAddr = aerial::casts::assume_cast<Complex32>(dmrsAccum.addr()) + index * 2U;
        group.enablePerPrgChEst = index < options.perPrgGroups ? 1 : 0;
        group.prgSize = 1;
    }

    std::size_t staticDescriptorBytes = 0;
    std::size_t staticDescriptorAlignment = 0;
    std::size_t dynamicDescriptorBytes = 0;
    std::size_t dynamicDescriptorAlignment = 0;
    checkCuphy(cuphyPuschRxChEstGetDescrInfo(&staticDescriptorBytes,
                                             &staticDescriptorAlignment,
                                             &dynamicDescriptorBytes,
                                             &dynamicDescriptorAlignment),
               "MMSE descriptor-size lookup");
    static_cast<void>(staticDescriptorAlignment);
    static_cast<void>(dynamicDescriptorAlignment);

    cuphy::buffer<uint8_t, cuphy::pinned_alloc> staticDescriptorsCpu{
        staticDescriptorBytes * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST};
    cuphy::buffer<uint8_t, cuphy::device_alloc> staticDescriptorsGpu{
        staticDescriptorBytes * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST};
    cuphy::buffer<uint8_t, cuphy::pinned_alloc> dynamicDescriptorsCpu{
        dynamicDescriptorBytes * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST};
    cuphy::buffer<uint8_t, cuphy::device_alloc> dynamicDescriptorsGpu{
        dynamicDescriptorBytes * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST};
    std::array<uint8_t*, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST> staticCpuAddresses{};
    std::array<uint8_t*, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST> staticGpuAddresses{};
    std::array<uint8_t*, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST> dynamicCpuAddresses{};
    std::array<uint8_t*, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST> dynamicGpuAddresses{};
    for (std::size_t index = 0; index < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST; ++index) {
        staticCpuAddresses[index] = staticDescriptorsCpu.addr() + index * staticDescriptorBytes;
        staticGpuAddresses[index] = staticDescriptorsGpu.addr() + index * staticDescriptorBytes;
        dynamicCpuAddresses[index] = dynamicDescriptorsCpu.addr() + index * dynamicDescriptorBytes;
        dynamicGpuAddresses[index] = dynamicDescriptorsGpu.addr() + index * dynamicDescriptorBytes;
    }

    auto kernelBuilder = ch_est::factory::createPuschRxChEstKernelBuilder(chEstSettings.chEstAlgo);
    auto [mmseEstimator, createStatus] = ch_est::factory::createPuschRxChEst(
        kernelBuilder.get(),
        chEstSettings,
        options.earlyHarq,
        kEnableCpuToGpuDescriptorCopy,
        staticCpuAddresses,
        staticGpuAddresses,
        stream);
    checkCuphy(createStatus, "MMSE estimator creation");
    requireMmseCase(mmseEstimator != nullptr, testCase, "estimator creation returned null");
    mmseEstimator->setEarlyHarqModeEnabled(options.earlyHarq);
    EstimatorTestGraphs testGraphs;
    EstimatorTestGraphs subSlotGraphs;
    std::vector<CUgraphNode> mmseNodes;
    std::vector<CUgraphNode> primaryNodes;
    if (options.execution != EstimatorTestExecution::stream) {
        auto& nodes = mmseEstimator->chestGraph();
        nodes.init();
        CU_CHECK_EXCEPTION(cuGraphCreate(&testGraphs.parent, 0));
        CUDA_KERNEL_NODE_PARAMS emptyParams{};
        checkCuphy(cuphySetEmptyKernelNodeParams(&emptyParams), "fallback graph root parameters");
        CUgraphNode root{};
        CU_CHECK_EXCEPTION(cuGraphAddKernelNode(&root, testGraphs.parent, nullptr, 0, &emptyParams));
        std::vector<CUgraphNode> current{root}, next;
        nodes.addKernelNodeToGraph(testGraphs.parent, current, next, emptyParams);
        if (options.factoryConfig != nullptr) {
            mmseNodes = current;
            requireMmseCase(!mmseNodes.empty(), testCase, "graph has no conventional CE2 nodes");
            primaryNodes = graphNodeDependencies(mmseNodes.front());
        }
        const unsigned long long flags = options.execution == EstimatorTestExecution::deviceGraph
            ? CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH : 0;
        CU_CHECK_EXCEPTION(cuGraphInstantiate(&testGraphs.parentExec, testGraphs.parent, flags));
        if (options.earlyHarq) {
            CU_CHECK_EXCEPTION(cuGraphCreate(&subSlotGraphs.parent, 0));
            CUgraphNode subSlotRoot{};
            CU_CHECK_EXCEPTION(cuGraphAddKernelNode(
                &subSlotRoot, subSlotGraphs.parent, nullptr, 0, &emptyParams));
            std::vector<CUgraphNode> subCurrent{subSlotRoot}, subNext;
            mmseEstimator->earlyHarqGraph().addKernelNodeToGraph(
                subSlotGraphs.parent, subCurrent, subNext, emptyParams);
            CU_CHECK_EXCEPTION(cuGraphInstantiate(
                &subSlotGraphs.parentExec, subSlotGraphs.parent, flags));
        }
    }

    for (std::size_t index = 0; index < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST; ++index) {
        checkCu(cuMemcpyHtoD(devicePointer(staticGpuAddresses[index]),
                             staticCpuAddresses[index],
                             staticDescriptorBytes),
                "MMSE static descriptor upload");
    }

    cuphyPuschRxWaitLaunchCfg_t preWait{}, postWait{};
    cuphyPuschRxDglLaunchCfg_t preDgl{}, postDgl{};
    const EstimatorSetupRequest validRequest{
        .builder = kernelBuilder.get(),
        .hostGroups = gsl_lite::span{ueGroupsCpu.addr(), ueGroupsCpu.size()},
        .deviceGroups = gsl_lite::span{ueGroupsGpu.addr(), ueGroupsGpu.size()},
        .count = static_cast<uint16_t>(nUeGroups),
        .maxDmrsMaxLen = maxDmrsMaxLen,
        .stream = stream};
    const auto setup = [&](const EstimatorSetupRequest& request) {
        return mmseEstimator->setup(request.builder, request.hostGroups, request.deviceGroups,
            request.count, request.maxDmrsMaxLen, nullptr, nullptr, 0, 0,
            kEnableCpuToGpuDescriptorCopy, dynamicCpuAddresses, dynamicGpuAddresses,
            options.earlyHarq ? 1 : 0, kDisableFrontLoadedDmrsProcessing, 0,
            &subSlotGraphs.parentExec, &testGraphs.parentExec,
            &preWait, &postWait, &preDgl, &postDgl, request.stream);
    };
    const auto upload = [&] {
        checkCu(cuMemcpyHtoD(devicePointer(ueGroupsGpu.addr()), ueGroupsCpu.addr(),
                             nUeGroups * sizeof(cuphyPuschRxUeGrpPrms_t)), "MMSE UE-group upload");
        for (std::size_t index = 0; index < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST; ++index) {
            checkCu(cuMemcpyHtoD(devicePointer(dynamicGpuAddresses[index]),
                                 dynamicCpuAddresses[index], dynamicDescriptorBytes),
                    "MMSE dynamic descriptor upload");
        }
    };
    const auto reset = [&] {
        checkCu(cuMemsetD8Async(devicePointer(lsEstimate.addr()), 0,
            lsEstimate.desc().get_size_in_bytes(), driverStream(stream)), "reset LS state");
        checkCu(cuMemsetD8Async(devicePointer(dmrsDelayMean.addr()), 0,
            dmrsDelayMean.desc().get_size_in_bytes(), driverStream(stream)), "reset delay state");
        checkCu(cuMemsetD8Async(devicePointer(dmrsAccum.addr()), 0,
            dmrsAccum.desc().get_size_in_bytes(), driverStream(stream)), "reset accumulation state");
    };
    const auto poisonOutput = [&] {
        requireMmseCase(!options.fp16Output, testCase, "sentinel runner requires FP32 output");
        // 0x42f60000 is exactly 123.0f, a finite value far outside these TVs.
        checkCu(cuMemsetD32Async(devicePointer(mmseOutput.addr()), 0x42f60000U,
            mmseOutput.desc().get_size_in_bytes() / sizeof(float), driverStream(stream)),
            "poison estimator destinations");
    };
    const auto poison = [&] {
        poisonOutput();
        checkCu(cuMemsetD32Async(devicePointer(lsEstimate.addr()), 0x42f60000U,
            lsEstimate.desc().get_size_in_bytes() / sizeof(float), driverStream(stream)),
            "poison LS destinations");
    };
    const auto launchGraph = [&](EstimatorTestGraphs& graphs) {
        CU_CHECK_EXCEPTION(cuGraphUpload(graphs.parentExec, driverStream(stream)));
        if (options.execution == EstimatorTestExecution::deviceGraph) {
            if (graphs.launcherExec == nullptr) {
                CUfunction launcherFunction{};
                if (mlbasedGetDglTestKernel(&launcherFunction) != cudaSuccess) {
                    throw std::runtime_error("cannot resolve fallback DGL launcher");
                }
                void* arguments[] = {&graphs.parentExec};
                CUDA_KERNEL_NODE_PARAMS launcherParams{};
                launcherParams.func = launcherFunction;
                launcherParams.gridDimX = launcherParams.gridDimY = launcherParams.gridDimZ = 1;
                launcherParams.blockDimX = 32;
                launcherParams.blockDimY = launcherParams.blockDimZ = 1;
                launcherParams.kernelParams = arguments;
                CUgraphNode launcherNode{};
                CU_CHECK_EXCEPTION(cuGraphCreate(&graphs.launcher, 0));
                CU_CHECK_EXCEPTION(cuGraphAddKernelNode(
                    &launcherNode, graphs.launcher, nullptr, 0, &launcherParams));
                CU_CHECK_EXCEPTION(cuGraphInstantiate(&graphs.launcherExec, graphs.launcher, 0));
                CU_CHECK_EXCEPTION(cuGraphUpload(graphs.launcherExec, driverStream(stream)));
            }
            CU_CHECK_EXCEPTION(cuGraphLaunch(graphs.launcherExec, driverStream(stream)));
            CU_CHECK_EXCEPTION(cuCtxSynchronize()); // Test-only: include all device-launched work.
        } else {
            CU_CHECK_EXCEPTION(cuGraphLaunch(graphs.parentExec, driverStream(stream)));
        }
    };
    const auto snapshot = [&] {
        const std::size_t lsStorageBytes = lsEstimate.desc().get_size_in_bytes();
        const std::size_t outputElementBytes = options.fp16Output ? sizeof(__half2) : sizeof(Complex32);
        const std::size_t mmseStorageBytes = mmseOutput.desc().get_size_in_bytes();
        SharedStageResults results;
        results.lsEstimate.resize(lsStorageBytes / sizeof(Complex32));
        results.mmseOutput.resize(mmseStorageBytes / outputElementBytes);
        std::copy_n(ueGroup.tInfoDmrsLSEst.strides, results.lsStrides.size(), results.lsStrides.begin());
        std::copy_n(ueGroup.tInfoHEst.strides, results.mmseStrides.size(), results.mmseStrides.begin());
        results.activeDmrsGridMask = ueGroup.activeDMRSGridBmsk;
        requireMmseCase(tensorStorageFits(results.lsEstimate.size(),
            {nPilotSubcarriers * nUeGroups, testCase.nLayers, kRxAntennas, kDmrsSymbols}, results.lsStrides),
            testCase, "Stage-1 LS strides exceed its storage");
        requireMmseCase(tensorStorageFits(results.mmseOutput.size(),
            {kRxAntennas * nUeGroups, testCase.nLayers, nOutputSubcarriers, kDmrsSymbols}, results.mmseStrides),
            testCase, "MMSE strides exceed its storage");
        checkCu(cuStreamSynchronize(driverStream(stream)), "MMSE output synchronization");
        checkCu(cuMemcpyDtoH(results.lsEstimate.data(), devicePointer(lsEstimate.addr()), lsStorageBytes),
                "shared Stage-1 LS download");
        if (options.fp16Output) {
            std::vector<__half2> halfOutput(results.mmseOutput.size());
            checkCu(cuMemcpyDtoH(halfOutput.data(), devicePointer(mmseOutput.addr()), mmseStorageBytes),
                    "FP16 MMSE output download");
            for (std::size_t index = 0; index < halfOutput.size(); ++index) {
                results.mmseOutput[index] = {
                    __low2float(halfOutput[index]), __high2float(halfOutput[index])};
            }
        } else {
            checkCu(cuMemcpyDtoH(results.mmseOutput.data(), devicePointer(mmseOutput.addr()), mmseStorageBytes),
                    "MMSE output download");
        }
        return results;
    };
    const auto inspectAndPoisonSubslot = [&] {
        if (options.inspectSubslot) {
            options.inspectSubslot(snapshot());
        }
        // Preserve LS and delay accumulation: full-slot CE2 must rewrite occasion zero.
        poisonOutput();
    };
    const auto launch = [&](const bool disabled) {
        if (options.earlyHarq && options.poisonUnreadyLs && !disabled) {
            poisonOutput();
            // Only occasion zero is ready. A full-slot descriptor accidentally
            // selected by Early HARQ must observe NaNs, not plausible zeros.
            const std::size_t offset = static_cast<std::size_t>(ueGroup.tInfoDmrsLSEst.strides[3])
                * sizeof(Complex32);
            checkCu(cuMemsetD32Async(devicePointer(lsEstimate.addr()) + offset, 0x7fc00000U,
                (lsEstimate.desc().get_size_in_bytes() - offset) / sizeof(float), driverStream(stream)),
                "poison unready LS occasions");
        }
        const auto status = disabled ? ch_est::ChestCudaUtils::DisableAllNodes::TRUE
                                     : ch_est::ChestCudaUtils::DisableAllNodes::FALSE;
        if (options.execution == EstimatorTestExecution::stream) {
            if (!disabled) {
                if (options.earlyHarq) {
                    mmseEstimator->chestStream().launchKernels0Slot(stream);
                    inspectAndPoisonSubslot();
                }
                mmseEstimator->chestStream().launchKernels(stream);
            }
        } else {
            if (options.earlyHarq && !disabled) {
                mmseEstimator->earlyHarqGraph().setNodeStatus(status, subSlotGraphs.parentExec);
                launchGraph(subSlotGraphs);
                inspectAndPoisonSubslot();
            }
            mmseEstimator->chestGraph().setNodeStatus(status, testGraphs.parentExec);
            // Setup selects the fused remainder after EH, excluding occasion zero.
            launchGraph(testGraphs);
        }
    };
    checkCuphy(setup(validRequest), "MMSE estimator setup");
    upload();
    if (options.exercise) {
        EstimatorTestSession session{
            .estimator = *mmseEstimator,
            .validRequest = validRequest,
            .setup = setup,
            .upload = upload,
            .reset = reset,
            .poison = poison,
            .poisonOutput = poisonOutput,
            .launch = launch,
            .snapshot = snapshot,
            .parentExec = testGraphs.parentExec,
            .mmseNodes = mmseNodes,
            .primaryNodes = primaryNodes};
        options.exercise(session);
    } else {
        launch(false);
    }
    SharedStageResults results = snapshot();
    for (const Complex32 value : results.lsEstimate) {
        requireMmseCase(std::isfinite(value.re) && std::isfinite(value.im),
                        testCase,
                        "Stage-1 LS output contains a non-finite value");
    }
    bool hasNonzeroOutput = false;
    for (const Complex32 value : results.mmseOutput) {
        requireMmseCase(std::isfinite(value.re) && std::isfinite(value.im),
                        testCase,
                        "output contains a non-finite value");
        hasNonzeroOutput = hasNonzeroOutput || value.re != 0.0F || value.im != 0.0F;
    }
    requireMmseCase(hasNonzeroOutput, testCase, "output was not populated");
    return results;
}

void requireReferenceShape(const ComplexTensor& tensor,
                           const MlBasedCase& testCase,
                           const std::string_view dataset)
{
    const std::vector<hsize_t> expected{
        kRxAntennas,
        testCase.nLayers,
        static_cast<hsize_t>(testCase.nPrb) * 6,
        kDmrsSymbols,
    };
    if (tensor.dims != expected) {
        std::ostringstream message;
        message << dataset << " in " << testCase.filename << " has shape [";
        for (std::size_t index = 0; index < tensor.dims.size(); ++index) {
            message << (index == 0 ? "" : ", ") << tensor.dims[index];
        }
        message << "]; expected [4, " << testCase.nLayers << ", " << testCase.nPrb * 6 << ", 2]";
        throw std::runtime_error(message.str());
    }
}

void configureMlBasedUeGroup(cuphyPuschRxUeGrpPrms_t& ueGroup,
                          const MlBasedCase& testCase,
                          const SharedStageResults& sharedStages,
                          void* const lsAddress,
                          void* const outputAddress)
{
    ueGroup = {};
    const uint32_t nOutputSubcarriers = static_cast<uint32_t>(testCase.nPrb) * 12;
    ueGroup.nRxAnt = kRxAntennas;
    ueGroup.nLayers = testCase.nLayers;
    ueGroup.nPrb = testCase.nPrb;
    ueGroup.nDmrsSyms = kDmrsSymbols;
    ueGroup.dmrsAddlnPos = static_cast<uint8_t>(kDmrsSymbols - 1);
    ueGroup.dmrsCnt = static_cast<uint8_t>(kDmrsSymbols);
    ueGroup.dmrsMaxLen = 1;
    ueGroup.nDmrsGridsPerPrb = 2;
    // Synthetic full-slot locations; the adapter consumes the existing LS planes.
    ueGroup.dmrsSymLoc[0] = 2;
    ueGroup.dmrsSymLoc[1] = 11;
    ueGroup.dmrsSymLocBmsk = (1U << 2) | (1U << 11);
    ueGroup.activeDMRSGridBmsk = sharedStages.activeDmrsGridMask;
    for (uint16_t layer = 0; layer < testCase.nLayers; ++layer) {
        ueGroup.dmrsPortIdxs[layer] = testCase.dmrsPorts[layer];
    }

    ueGroup.tInfoDmrsLSEst.pAddr = lsAddress;
    ueGroup.tInfoDmrsLSEst.elemType = CUPHY_C_32F;
    std::copy(sharedStages.lsStrides.begin(),
              sharedStages.lsStrides.end(),
              ueGroup.tInfoDmrsLSEst.strides);

    ueGroup.tInfoHEst.pAddr = outputAddress;
    ueGroup.tInfoHEst.elemType = CUPHY_C_32F;
    ueGroup.tInfoHEst.strides[0] =
        static_cast<int32_t>(testCase.nLayers * nOutputSubcarriers * kDmrsSymbols);
    ueGroup.tInfoHEst.strides[1] =
        static_cast<int32_t>(nOutputSubcarriers * kDmrsSymbols);
    ueGroup.tInfoHEst.strides[2] = static_cast<int32_t>(kDmrsSymbols);
    ueGroup.tInfoHEst.strides[3] = 1;
}

struct PreparedMlBasedCase final {
    SharedStageResults sharedStages;
    std::unique_ptr<DeviceBuffer> lsDevice;
    std::unique_ptr<DeviceBuffer> outputDevice;
    cuphyPuschRxUeGrpPrms_t ueGroup{};
    std::size_t outputElementCount{};
};

[[nodiscard]] PreparedMlBasedCase prepareMlBasedCase(const MlBasedCase& testCase,
                                               const cudaStream_t stream)
{
    PreparedMlBasedCase prepared;
    prepared.sharedStages = runSharedStage1AndMmse(
        g_options.tvDir / testCase.filename, testCase, stream);
    prepared.outputElementCount = static_cast<std::size_t>(kRxAntennas)
        * testCase.nLayers * testCase.nPrb * 12 * kDmrsSymbols;
    prepared.lsDevice = std::make_unique<DeviceBuffer>(
        prepared.sharedStages.lsEstimate.size() * sizeof(Complex32));
    prepared.outputDevice = std::make_unique<DeviceBuffer>(
        prepared.outputElementCount * sizeof(Complex32));
    checkCu(cuMemcpyHtoD(prepared.lsDevice->device(),
                         prepared.sharedStages.lsEstimate.data(),
                         prepared.lsDevice->bytes()),
            "mixed-batch LS tensor upload");
    configureMlBasedUeGroup(prepared.ueGroup,
                         testCase,
                         prepared.sharedStages,
                         prepared.lsDevice->get(),
                         prepared.outputDevice->get());
    return prepared;
}

// Synthetic topology fixtures keep their original backing tensors and strides.
// Only the processed band is shortened; reference-NMSE cases remain unmodified.
[[nodiscard]] PreparedMlBasedCase prepareMlBasedPlanCase(const MlBasedCase& testCase,
                                                        const uint32_t plan,
                                                        const cudaStream_t stream)
{
    if (plan >= kPlanRoutingCeilings.size()) {
        throw std::invalid_argument("ML-based ChEst fixture plan is out of range");
    }
    const uint32_t prbs = std::min<uint32_t>(testCase.nPrb, kPlanRoutingCeilings[plan]);
    if (prbs == 0 || configuredPlanForPrbs(prbs) != plan) {
        throw std::invalid_argument("ML-based ChEst fixture cannot reach plan "
            + std::to_string(plan) + " with its backing tensor and routing ceilings");
    }
    auto prepared = prepareMlBasedCase(testCase, stream);
    prepared.ueGroup.nPrb = static_cast<uint16_t>(prbs);
    return prepared;
}

[[nodiscard]] std::vector<std::vector<Complex32>> runMlBasedBatch(
    ch_est::MlBasedChestAdapter& adapter,
    const cudaStream_t stream,
    const std::vector<PreparedMlBasedCase*>& batch,
    const bool useCapturedGraph = false,
    const uint32_t graphReplayCount = 1,
    const uint8_t outputPoison = 0)
{
    std::vector<cuphyPuschRxUeGrpPrms_t> ueGroups;
    ueGroups.reserve(batch.size());
    for (PreparedMlBasedCase* const prepared : batch) {
        checkCu(cuMemsetD8Async(prepared->outputDevice->device(),
                                outputPoison,
                                prepared->outputDevice->bytes(),
                                driverStream(stream)),
                "mixed-batch output initialization");
        ueGroups.push_back(prepared->ueGroup);
    }

    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> hostGroups{ueGroups.data(), ueGroups.size()};
    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> noDeviceGroups{};
    checkCuphy(adapter.setup(hostGroups, noDeviceGroups, ueGroups.size(), stream),
               "mixed-mode ML-based ChEst setup");

    CUgraphExec graphExec{};
    CUgraph parentGraph{};
    if (useCapturedGraph) {
        const auto& planGraphs = adapter.planGraphs();
        CU_CHECK_EXCEPTION(cuGraphCreate(&parentGraph, 0));
        std::array<CUgraphNode, ch_est::kMlBasedPlanCount> planNodes{};
        CUgraphNode joinNode{};
        for (uint32_t plan = 0; plan < ch_est::kMlBasedPlanCount; ++plan) {
            if (planGraphs[plan] == nullptr) {
                throw std::runtime_error("captured ML-based ChEst plan graph is unavailable");
            }
            CU_CHECK_EXCEPTION(cuGraphAddChildGraphNode(&planNodes[plan],
                                                        parentGraph,
                                                        nullptr,
                                                        0,
                                                        planGraphs[plan]));
        }
        CU_CHECK_EXCEPTION(cuGraphAddEmptyNode(&joinNode,
                                               parentGraph,
                                               planNodes.data(),
                                               planNodes.size()));
        CU_CHECK_EXCEPTION(cuGraphInstantiate(&graphExec, parentGraph, 0));
        for (uint32_t replay = 0; replay < graphReplayCount; ++replay) {
            CU_CHECK_EXCEPTION(cuGraphLaunch(graphExec, reinterpret_cast<CUstream>(stream)));
        }
    } else {
        checkCuphy(adapter.run(stream), "mixed-mode ML-based ChEst run");
    }

    std::vector<std::vector<Complex32>> outputs(batch.size());
    for (std::size_t index = 0; index < batch.size(); ++index) {
        outputs[index].resize(batch[index]->outputElementCount);
    }
    checkCu(cuStreamSynchronize(driverStream(stream)), "mixed-batch output synchronization");
    for (std::size_t index = 0; index < batch.size(); ++index) {
        checkCu(cuMemcpyDtoH(outputs[index].data(),
                             batch[index]->outputDevice->device(),
                             batch[index]->outputDevice->bytes()),
                "mixed-batch output download");
    }
    if (graphExec != nullptr) {
        CU_CHECK_EXCEPTION(cuGraphExecDestroy(graphExec));
    }
    if (parentGraph != nullptr) {
        CU_CHECK_EXCEPTION(cuGraphDestroy(parentGraph));
    }
    return outputs;
}

[[nodiscard]] std::vector<CUgraphNode> graphNodeDependencies(const CUgraphNode node)
{
    std::size_t count = 0;
#if CUDA_VERSION >= 13000
    CU_CHECK_EXCEPTION(cuGraphNodeGetDependencies(node, nullptr, nullptr, &count));
#else
    CU_CHECK_EXCEPTION(cuGraphNodeGetDependencies(node, nullptr, &count));
#endif
    std::vector<CUgraphNode> dependencies(count);
    if (count != 0) {
#if CUDA_VERSION >= 13000
        CU_CHECK_EXCEPTION(
            cuGraphNodeGetDependencies(node, dependencies.data(), nullptr, &count));
#else
        CU_CHECK_EXCEPTION(cuGraphNodeGetDependencies(node, dependencies.data(), &count));
#endif
        dependencies.resize(count);
    }
    return dependencies;
}

void validateMlBasedGraphManagerTopology(const cudaStream_t initializationStream)
{
    constexpr bool kEnableCpuToGpuDescriptorCopy = false;
    constexpr bool kEnableEarlyHarq = false;

    const TemporaryMlBasedConfig config{g_options.runtime};
    const std::vector<std::string> inputFilenames{
        (g_options.tvDir / kCases.front().filename).string()};
    StaticApiDataset staticDataset{inputFilenames, initializationStream};
    staticDataset.puschStatPrms.chEstAlgo =
        PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST;
    staticDataset.puschStatPrms.puschrxChestFactorySettingsFilename = config.path().c_str();
    cuphyChEstSettings chEstSettings{&staticDataset.puschStatPrms, initializationStream};

    std::size_t staticDescriptorBytes = 0;
    std::size_t staticDescriptorAlignment = 0;
    std::size_t dynamicDescriptorBytes = 0;
    std::size_t dynamicDescriptorAlignment = 0;
    checkCuphy(cuphyPuschRxChEstGetDescrInfo(&staticDescriptorBytes,
                                             &staticDescriptorAlignment,
                                             &dynamicDescriptorBytes,
                                             &dynamicDescriptorAlignment),
               "ML-based graph-topology descriptor-size lookup");
    static_cast<void>(staticDescriptorAlignment);
    static_cast<void>(dynamicDescriptorBytes);
    static_cast<void>(dynamicDescriptorAlignment);

    cuphy::buffer<uint8_t, cuphy::pinned_alloc> staticDescriptorsCpu{
        staticDescriptorBytes * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST};
    cuphy::buffer<uint8_t, cuphy::device_alloc> staticDescriptorsGpu{
        staticDescriptorBytes * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST};
    std::array<uint8_t*, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST> staticCpuAddresses{};
    std::array<uint8_t*, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST> staticGpuAddresses{};
    for (std::size_t index = 0; index < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST; ++index) {
        staticCpuAddresses[index] = staticDescriptorsCpu.addr() + index * staticDescriptorBytes;
        staticGpuAddresses[index] = staticDescriptorsGpu.addr() + index * staticDescriptorBytes;
    }

    auto kernelBuilder = ch_est::factory::createPuschRxChEstKernelBuilder(chEstSettings.chEstAlgo);
    auto [estimator, createStatus] = ch_est::factory::createPuschRxChEst(
        kernelBuilder.get(),
        chEstSettings,
        kEnableEarlyHarq,
        kEnableCpuToGpuDescriptorCopy,
        staticCpuAddresses,
        staticGpuAddresses,
        initializationStream);
    checkCuphy(createStatus, "ML-based graph-manager creation");
    ASSERT_NE(estimator, nullptr);

    ch_est::IChestGraphNodes& graphNodes = estimator->chestGraph();
    graphNodes.init();
    CUgraph graph{};
    CUgraphNode root{};
    CUgraphNode downstreamJoin{};
    CUDA_KERNEL_NODE_PARAMS emptyKernelParams{};
    checkCuphy(cuphySetEmptyKernelNodeParams(&emptyKernelParams),
               "ML-based ChEst graph-topology empty-kernel setup");
    CU_CHECK_EXCEPTION(cuGraphCreate(&graph, 0));
    CU_CHECK_EXCEPTION(cuGraphAddKernelNode(&root, graph, nullptr, 0, &emptyKernelParams));

    std::vector<CUgraphNode> currentDependencies{root};
    std::vector<CUgraphNode> planNodes;
    graphNodes.addKernelNodeToGraph(
        graph, currentDependencies, planNodes, emptyKernelParams);

    ASSERT_EQ(currentDependencies.size(),
              chEstSettings.nMaxChEstHetCfgs * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST);
    std::vector<CUgraphNode> lsNodes;
    for (const CUgraphNode mmseNode : currentDependencies) {
        CUgraphNodeType type{};
        CU_CHECK_EXCEPTION(cuGraphNodeGetType(mmseNode, &type));
        EXPECT_EQ(type, CU_GRAPH_NODE_TYPE_KERNEL);
        const auto dependencies = graphNodeDependencies(mmseNode);
        ASSERT_EQ(dependencies.size(), chEstSettings.nMaxChEstHetCfgs);
        if (lsNodes.empty()) {
            lsNodes = dependencies;
        } else {
            EXPECT_TRUE(std::is_permutation(dependencies.begin(), dependencies.end(),
                                            lsNodes.begin(), lsNodes.end()));
        }
    }
    for (const CUgraphNode lsNode : lsNodes) {
        const auto dependencies = graphNodeDependencies(lsNode);
        ASSERT_EQ(dependencies.size(), 1U);
        EXPECT_EQ(dependencies.front(), root);
    }

    ASSERT_EQ(planNodes.size(), ch_est::kMlBasedPlanCount);
    for (const CUgraphNode planNode : planNodes) {
        CUgraphNodeType type{};
        CU_CHECK_EXCEPTION(cuGraphNodeGetType(planNode, &type));
        EXPECT_EQ(type, CU_GRAPH_NODE_TYPE_GRAPH);

        const std::vector<CUgraphNode> dependencies = graphNodeDependencies(planNode);
        EXPECT_TRUE(std::is_permutation(dependencies.begin(),
                                        dependencies.end(),
                                        currentDependencies.begin(),
                                        currentDependencies.end()));
    }

    CU_CHECK_EXCEPTION(cuGraphAddKernelNode(&downstreamJoin,
                                            graph,
                                            planNodes.data(),
                                            planNodes.size(),
                                            &emptyKernelParams));
    const std::vector<CUgraphNode> joinDependencies = graphNodeDependencies(downstreamJoin);
    EXPECT_TRUE(std::is_permutation(joinDependencies.begin(),
                                    joinDependencies.end(),
                                    planNodes.begin(),
                                    planNodes.end()));
    CUgraphExec deviceGraphExec{};
    CU_CHECK_EXCEPTION(cuGraphInstantiate(
        &deviceGraphExec, graph, CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH));
    CU_CHECK_EXCEPTION(cuGraphExecDestroy(deviceGraphExec));
    CU_CHECK_EXCEPTION(cuGraphDestroy(graph));
    checkCu(cuStreamSynchronize(driverStream(initializationStream)),
            "ML-based graph-topology initialization");
}

void expectIdenticalOutput(const std::vector<Complex32>& expected,
                           const std::vector<Complex32>& actual,
                           const std::string_view label)
{
    ASSERT_EQ(expected.size(), actual.size()) << label;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        if (expected[index].re != actual[index].re || expected[index].im != actual[index].im) {
            ADD_FAILURE() << label << " differs at element " << index
                          << ": expected (" << expected[index].re << ", " << expected[index].im
                          << "), got (" << actual[index].re << ", " << actual[index].im << ')';
            return;
        }
    }
}

[[nodiscard]] std::vector<Complex32> estimatorGroupOutput(const SharedStageResults& result,
                                                         const MlBasedCase& testCase,
                                                         const uint32_t group,
                                                         const uint32_t dmrsSymbols = kDmrsSymbols)
{
    std::vector<Complex32> output;
    const uint32_t subcarriers = static_cast<uint32_t>(testCase.nPrb) * 12U;
    output.reserve(kRxAntennas * testCase.nLayers * subcarriers * dmrsSymbols);
    for (uint32_t rx = 0; rx < kRxAntennas; ++rx) {
        for (uint32_t layer = 0; layer < testCase.nLayers; ++layer) {
            for (uint32_t sc = 0; sc < subcarriers; ++sc) {
                for (uint32_t symbol = 0; symbol < dmrsSymbols; ++symbol) {
                    output.push_back(result.mmseOutput.at(stridedIndex(
                        rx + group * kRxAntennas, layer, sc, symbol, result.mmseStrides)));
                }
            }
        }
    }
    return output;
}

[[nodiscard]] std::vector<Complex32> estimatorGroupLs(const SharedStageResults& result,
                                                     const MlBasedCase& testCase,
                                                     const uint32_t group)
{
    const uint32_t pilots = static_cast<uint32_t>(testCase.nPrb) * 6U;
    std::vector<Complex32> output;
    output.reserve(pilots * testCase.nLayers * kRxAntennas * kDmrsSymbols);
    for (uint32_t pilot = 0; pilot < pilots; ++pilot) {
        for (uint32_t layer = 0; layer < testCase.nLayers; ++layer) {
            for (uint32_t rx = 0; rx < kRxAntennas; ++rx) {
                for (uint32_t symbol = 0; symbol < kDmrsSymbols; ++symbol) {
                    output.push_back(result.lsEstimate.at(stridedIndex(
                        pilot + group * pilots, layer, rx, symbol, result.lsStrides)));
                }
            }
        }
    }
    return output;
}

void expectPoisonedEstimates(const SharedStageResults& result)
{
    for (const auto* tensor : {&result.lsEstimate, &result.mmseOutput}) {
        ASSERT_FALSE(tensor->empty());
        for (const auto value : *tensor) {
            ASSERT_EQ(value.re, 123.0F);
            ASSERT_EQ(value.im, 123.0F);
        }
    }
}

void expectEquivalentMmseOutput(const std::vector<Complex32>& expected,
                                const std::vector<Complex32>& actual,
                                const bool fp16Storage = false)
{
    ASSERT_EQ(expected.size(), actual.size());
    // MMSE delay accumulation uses atomics; scheduling can change the last few bits.
    // FP16 rounding can move by one ULP when the atomic sum changes low bits.
    const float relativeTolerance = fp16Storage ? 1.0e-3F : 1.0e-4F;
    const float absoluteTolerance = fp16Storage ? 1.0e-4F : 1.0e-5F;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        EXPECT_TRUE(std::isfinite(actual[index].re) && std::isfinite(actual[index].im))
            << "non-finite MMSE output at " << index;
        EXPECT_NEAR(expected[index].re, actual[index].re,
                    absoluteTolerance + relativeTolerance * std::abs(expected[index].re));
        EXPECT_NEAR(expected[index].im, actual[index].im,
                    absoluteTolerance + relativeTolerance * std::abs(expected[index].im));
    }
}

void expectMmseNodeRoute(const EstimatorTestSession& session, const bool fallback,
                         const bool disabled)
{
    ASSERT_NE(session.parentExec, nullptr);
    ASSERT_FALSE(session.mmseNodes.empty());
    uint32_t enabledCount = 0;
    for (const auto node : session.mmseNodes) {
        unsigned int enabled = 0;
        CU_CHECK_EXCEPTION(cuGraphNodeGetEnabled(session.parentExec, node, &enabled));
        enabledCount += enabled;
        if (!fallback || disabled) {
            EXPECT_EQ(enabled, 0U);
        }
    }
    if (fallback && !disabled) {
        EXPECT_GT(enabledCount, 0U);
    }
    ASSERT_FALSE(session.primaryNodes.empty());
    uint32_t primaryEnabledCount = 0;
    for (const auto node : session.primaryNodes) {
        unsigned int enabled = 0;
        CU_CHECK_EXCEPTION(cuGraphNodeGetEnabled(session.parentExec, node, &enabled));
        primaryEnabledCount += enabled;
        if (disabled) {
            EXPECT_EQ(enabled, 0U);
        }
    }
    if (!disabled) {
        EXPECT_GT(primaryEnabledCount, 0U);
    }
}

using EstimatorLaunch = void (ch_est::IChestStream::*)(cudaStream_t);

void expectInvalidEstimatorLaunch(ch_est::IModule& estimator, const cudaStream_t stream,
                                 const EstimatorLaunch launch, const std::string_view name)
{
    SCOPED_TRACE(std::string{name});
    try {
        (estimator.chestStream().*launch)(stream);
        ADD_FAILURE() << "invalid estimator run submitted a previous slot";
    } catch (const cuphy::cuphy_exception& error) {
        EXPECT_STREQ(error.what(), cuphyGetErrorString(CUPHY_STATUS_INVALID_ARGUMENT));
    }
}

void expectInvalidEstimatorRun(ch_est::IModule& estimator, const cudaStream_t stream)
{
    static constexpr std::array<std::pair<const char*, EstimatorLaunch>, 4> kLaunches{{
        {"launchKernels", &ch_est::IChestStream::launchKernels},
        {"launchKernels0Slot", &ch_est::IChestStream::launchKernels0Slot},
        {"launchSecondaryKernels", &ch_est::IChestStream::launchSecondaryKernels},
        {"launchSecondaryKernels0Slot", &ch_est::IChestStream::launchSecondaryKernels0Slot},
    }};
    for (const auto& [name, launch] : kLaunches) {
        expectInvalidEstimatorLaunch(estimator, stream, launch, name);
    }
}

void validateReusedEstimator(const MlBasedCase& testCase, const cudaStream_t stream,
                             const EstimatorTestExecution execution)
{
    const auto tv = g_options.tvDir / testCase.filename;
    const TemporaryMlBasedConfig config{g_options.runtime};
    const auto vanilla = runSharedStage1AndMmse(tv, testCase, stream,
        {.groups = 2, .perPrgGroups = 2, .perPrgEnabled = true});
    const auto goldenMl = runSharedStage1AndMmse(tv, testCase, stream,
        {.factoryConfig = config.path().c_str(), .groups = 2, .perPrgEnabled = true});
    const auto exercise = [&](EstimatorTestSession& session) {
        const auto originalExec = session.parentExec;
        const auto checkActive = [&](const SharedStageResults& actual, const uint32_t fallbackGroups) {
            EXPECT_EQ(session.parentExec, originalExec);
            for (uint32_t group = 0; group < 2; ++group) {
                SCOPED_TRACE("group=" + std::to_string(group));
                expectIdenticalOutput(estimatorGroupLs(vanilla, testCase, group),
                    estimatorGroupLs(actual, testCase, group), "reused-parent CE1 output");
                const auto output = estimatorGroupOutput(actual, testCase, group);
                if (group < fallbackGroups) {
                    expectEquivalentMmseOutput(estimatorGroupOutput(vanilla, testCase, group), output);
                } else {
                    expectIdenticalOutput(estimatorGroupOutput(goldenMl, testCase, group), output,
                                           "ML destination after reused-parent transition");
                }
            }
            if (execution != EstimatorTestExecution::stream) {
                expectMmseNodeRoute(session, fallbackGroups != 0, false);
            }
        };
        // One estimator and the same parent, with no empty-slot staging workaround.
        for (const uint32_t fallbackGroups : {0U, 1U, 2U, 0U}) {
            SCOPED_TRACE("fallback groups=" + std::to_string(fallbackGroups));
            for (std::size_t group = 0; group < session.validRequest.hostGroups.size(); ++group) {
                session.validRequest.hostGroups[group].enablePerPrgChEst = group < fallbackGroups ? 1 : 0;
            }
            ASSERT_EQ(session.setup(session.validRequest), CUPHY_STATUS_SUCCESS);
            session.upload();
            session.reset();
            session.poison();
            session.launch(false);
            checkActive(session.snapshot(), fallbackGroups);
            if (execution != EstimatorTestExecution::stream) {
                // Disable each all-ML/mixed/all-MMSE state without another
                // setup: active staging and the executable must stay intact.
                session.poison();
                const auto sentinel = session.snapshot();
                expectPoisonedEstimates(sentinel);
                session.launch(true);
                expectMmseNodeRoute(session, fallbackGroups != 0, true);
                const auto disabled = session.snapshot();
                expectIdenticalOutput(sentinel.mmseOutput, disabled.mmseOutput,
                                       "disabled parent HEst output");
                expectIdenticalOutput(sentinel.lsEstimate, disabled.lsEstimate,
                                       "disabled parent CE1 output");
                session.reset();
                session.poison();
                session.launch(false);
                checkActive(session.snapshot(), fallbackGroups);
            }
        }
    };
    static_cast<void>(runSharedStage1AndMmse(tv, testCase, stream,
        {.factoryConfig = config.path().c_str(), .groups = 2, .perPrgEnabled = true,
         .execution = execution, .exercise = exercise}));
}

void validateEstimatorFallback(const cudaStream_t stream)
{
    const auto& testCase = kCases.front();
    const auto tv = g_options.tvDir / testCase.filename;
    const TemporaryMlBasedConfig config{g_options.runtime};
    const auto mmse = runSharedStage1AndMmse(tv, testCase, stream,
        {.perPrgGroups = 1, .perPrgEnabled = true});
    const auto ml = runSharedStage1AndMmse(tv, testCase, stream,
        {.factoryConfig = config.path().c_str(), .perPrgEnabled = true});
    const auto mmseReference = estimatorGroupOutput(mmse, testCase, 0);
    const auto mlReference = estimatorGroupOutput(ml, testCase, 0);
    for (const auto execution : {EstimatorTestExecution::stream, EstimatorTestExecution::graph,
                                EstimatorTestExecution::deviceGraph}) {
        const auto allMmse = runSharedStage1AndMmse(tv, testCase, stream,
            {.factoryConfig = config.path().c_str(), .perPrgGroups = 1,
             .perPrgEnabled = true, .execution = execution});
        expectEquivalentMmseOutput(mmseReference, estimatorGroupOutput(allMmse, testCase, 0));
        const auto mixed = runSharedStage1AndMmse(tv, testCase, stream,
            {.factoryConfig = config.path().c_str(), .groups = 2, .perPrgGroups = 1,
             .perPrgEnabled = true, .execution = execution});
        expectEquivalentMmseOutput(mmseReference, estimatorGroupOutput(mixed, testCase, 0));
        expectIdenticalOutput(mlReference, estimatorGroupOutput(mixed, testCase, 1),
                               "mixed-slot ML group output");
    }
}

void expectIdenticalCdmPilotValues(const std::vector<Complex32>& combZero,
                                   const std::vector<Complex32>& combOne,
                                   const MlBasedCase& testCase)
{
    ASSERT_EQ(combZero.size(), combOne.size());
    const uint32_t nPilotSubcarriers = static_cast<uint32_t>(testCase.nPrb) * 6;
    const uint32_t nOutputSubcarriers = 2 * nPilotSubcarriers;
    for (uint16_t rx = 0; rx < kRxAntennas; ++rx) {
        for (uint16_t layer = 0; layer < testCase.nLayers; ++layer) {
            for (uint32_t pilot = 0; pilot < nPilotSubcarriers; ++pilot) {
                for (uint16_t dmrs = 0; dmrs < kDmrsSymbols; ++dmrs) {
                    const std::size_t combZeroIndex = outputIndex(
                        rx, layer, 2 * pilot, dmrs, testCase.nLayers, nOutputSubcarriers);
                    const std::size_t combOneIndex = outputIndex(
                        rx, layer, 2 * pilot + 1, dmrs, testCase.nLayers, nOutputSubcarriers);
                    const Complex32 expected = combZero[combZeroIndex];
                    const Complex32 actual = combOne[combOneIndex];
                    if (expected.re != actual.re || expected.im != actual.im) {
                        ADD_FAILURE() << "CDM comb-1 pilot differs at rx " << rx
                                      << ", layer " << layer << ", pilot " << pilot
                                      << ", DMRS " << dmrs << ": expected (" << expected.re
                                      << ", " << expected.im << "), got (" << actual.re
                                      << ", " << actual.im << ')';
                        return;
                    }
                }
            }
        }
    }
}

void validateMixedModeBatch(ch_est::MlBasedChestAdapter& adapter,
                            const cudaStream_t stream)
{
    // Exercise independent bucket selection and descriptor compaction in both
    // input orders. Shortened descriptors select distinct plans using their
    // configured routing ceilings while retaining the original tensor storage.
    PreparedMlBasedCase p0 = prepareMlBasedPlanCase(kCases[0], 0, stream);
    PreparedMlBasedCase p1 = prepareMlBasedPlanCase(kCases[1], 1, stream);
    PreparedMlBasedCase p3 = prepareMlBasedPlanCase(kCases[3], 3, stream);
    const auto p0Standalone = runMlBasedBatch(adapter, stream, {&p0});
    const auto p1Standalone = runMlBasedBatch(adapter, stream, {&p1});
    const auto p3Standalone = runMlBasedBatch(adapter, stream, {&p3});
    const auto ascendingPlans = runMlBasedBatch(adapter, stream, {&p0, &p1, &p3});
    const auto descendingPlans = runMlBasedBatch(adapter, stream, {&p3, &p1, &p0});
    ASSERT_EQ(ascendingPlans.size(), 3U);
    ASSERT_EQ(descendingPlans.size(), 3U);
    expectIdenticalOutput(p0Standalone[0], ascendingPlans[0], "P0 output in ascending mixed-plan batch");
    expectIdenticalOutput(p1Standalone[0], ascendingPlans[1], "P1 output in ascending mixed-plan batch");
    expectIdenticalOutput(p3Standalone[0], ascendingPlans[2], "P3 output in ascending mixed-plan batch");
    expectIdenticalOutput(p3Standalone[0], descendingPlans[0], "P3 output in descending mixed-plan batch");
    expectIdenticalOutput(p1Standalone[0], descendingPlans[1], "P1 output in descending mixed-plan batch");
    expectIdenticalOutput(p0Standalone[0], descendingPlans[2], "P0 output in descending mixed-plan batch");

    // Exercise the captured sibling branches. In particular, a batch with no
    // P3 entry catches wrapper-node aliasing that stream-mode validation
    // cannot detect.
    const auto ascendingGraph = runMlBasedBatch(adapter, stream, {&p0, &p1, &p3}, true);
    const auto noP3Graph = runMlBasedBatch(adapter, stream, {&p0, &p1}, true);
    ASSERT_EQ(ascendingGraph.size(), 3U);
    ASSERT_EQ(noP3Graph.size(), 2U);
    expectIdenticalOutput(p0Standalone[0], ascendingGraph[0], "P0 output in captured mixed-plan graph");
    expectIdenticalOutput(p1Standalone[0], ascendingGraph[1], "P1 output in captured mixed-plan graph");
    expectIdenticalOutput(p3Standalone[0], ascendingGraph[2], "P3 output in captured mixed-plan graph");
    expectIdenticalOutput(p0Standalone[0], noP3Graph[0], "P0 output in captured graph without P3");
    expectIdenticalOutput(p1Standalone[0], noP3Graph[1], "P1 output in captured graph without P3");

    // The supplied 136-PRB tensor has enough storage to exercise a P2
    // descriptor. Compare stream and graph execution directly; reference-NMSE
    // validation for the original 136-PRB case remains unchanged below.
    PreparedMlBasedCase p2 = prepareMlBasedPlanCase(kCases[2], 2, stream);
    const auto p2Stream = runMlBasedBatch(adapter, stream, {&p2});
    const auto p2Graph = runMlBasedBatch(adapter, stream, {&p2}, true);
    ASSERT_EQ(p2Stream.size(), 1U);
    ASSERT_EQ(p2Graph.size(), 1U);
    expectIdenticalOutput(p2Stream[0], p2Graph[0], "P2 output in captured graph without P3");

    const auto allPlansStream = runMlBasedBatch(adapter, stream, {&p0, &p1, &p2, &p3});
    const auto allPlansGraph = runMlBasedBatch(adapter, stream, {&p0, &p1, &p2, &p3}, true, 16);
    ASSERT_EQ(allPlansStream.size(), allPlansGraph.size());
    for (std::size_t plan = 0; plan < allPlansStream.size(); ++plan) {
        expectIdenticalOutput(allPlansStream[plan],
                              allPlansGraph[plan],
                              "output in four-plan parallel graph");
    }

    const std::array<PreparedMlBasedCase*, ch_est::kMlBasedPlanCount> plans{&p0, &p1, &p2, &p3};
    for (uint32_t mask = 0; mask < (1U << plans.size()); ++mask) {
        for (const uint32_t active : {mask, mask ^ ((1U << plans.size()) - 1U)}) {
            SCOPED_TRACE("parallel stream plan mask " + std::to_string(active));
            std::vector<PreparedMlBasedCase*> batch;
            for (uint32_t plan = 0; plan < plans.size(); ++plan) {
                if ((active & (1U << plan)) != 0) batch.push_back(plans[plan]);
            }
            const auto parallel = runMlBasedBatch(adapter, stream, batch);
            EXPECT_EQ(adapter.activePlanMask(), active);
            const auto graph = runMlBasedBatch(adapter, stream, batch, true);
            EXPECT_EQ(adapter.activePlanMask(), active);
            ASSERT_EQ(parallel.size(), graph.size());
            for (std::size_t index = 0; index < parallel.size(); ++index) {
                expectIdenticalOutput(graph[index], parallel[index], "stream/graph active-plan transition");
            }
        }
    }

    constexpr std::size_t kFdmCaseIndex = 1; // 64 PRBs, one layer
    constexpr std::size_t kCdmCaseIndex = 4; // 64 PRBs, two layers on ports 0+1
    SCOPED_TRACE("mixed 1L FDM + 2L CDM batch");
    PreparedMlBasedCase fdm = prepareMlBasedCase(kCases[kFdmCaseIndex], stream);
    PreparedMlBasedCase cdm = prepareMlBasedCase(kCases[kCdmCaseIndex], stream);
    // Both groups now route to P0 with padding, exercising per-sample edge versus
    // edge-pair selection; the original 64-PRB exact-fill case would hide it.
    fdm.ueGroup.nPrb = 16;
    cdm.ueGroup.nPrb = 16;

    const auto fdmStandalone = runMlBasedBatch(adapter, stream, {&fdm});
    const auto cdmStandalone = runMlBasedBatch(adapter, stream, {&cdm});
    const auto fdmThenCdm = runMlBasedBatch(adapter, stream, {&fdm, &cdm});
    const auto cdmThenFdm = runMlBasedBatch(adapter, stream, {&cdm, &fdm});

    ASSERT_EQ(fdmStandalone.size(), 1U);
    ASSERT_EQ(cdmStandalone.size(), 1U);
    ASSERT_EQ(fdmThenCdm.size(), 2U);
    ASSERT_EQ(cdmThenFdm.size(), 2U);
    expectIdenticalOutput(fdmStandalone[0], fdmThenCdm[0], "FDM output in FDM/CDM batch");
    expectIdenticalOutput(cdmStandalone[0], fdmThenCdm[1], "CDM output in FDM/CDM batch");
    expectIdenticalOutput(cdmStandalone[0], cdmThenFdm[0], "CDM output in CDM/FDM batch");
    expectIdenticalOutput(fdmStandalone[0], cdmThenFdm[1], "FDM output in CDM/FDM batch");

    // A two-layer group occupying only comb 1 is also CDM. Reuse the same
    // model input and move both ports from comb 0 to comb 1; native pilot
    // values must move from even to odd output subcarriers without changing.
    cdm.ueGroup.activeDMRSGridBmsk = 0x2;
    cdm.ueGroup.dmrsPortIdxs[0] = 2;
    cdm.ueGroup.dmrsPortIdxs[1] = 3;
    const auto cdmCombOne = runMlBasedBatch(adapter, stream, {&cdm});
    ASSERT_EQ(cdmCombOne.size(), 1U);
    expectIdenticalCdmPilotValues(cdmStandalone[0], cdmCombOne[0], kCases[kCdmCaseIndex]);

    // Exercise the full one-cell layer-sample capacity with overlapping UE
    // allocations. Capacity is defined by layer samples, not by the sum of
    // allocated PRBs across UE groups.
    std::vector<PreparedMlBasedCase> fullCapacityCases;
    fullCapacityCases.reserve(ch_est::MlBasedBatchAssembler::kMaxSamples / 4U);
    for (std::size_t ue = 0;
         ue < ch_est::MlBasedBatchAssembler::kMaxSamples / 4U;
         ++ue) {
        fullCapacityCases.push_back(prepareMlBasedCase(kCases[kCdmCaseIndex], stream));
    }
    std::vector<PreparedMlBasedCase*> fullCapacityBatch;
    fullCapacityBatch.reserve(fullCapacityCases.size());
    for (auto& prepared : fullCapacityCases) {
        fullCapacityBatch.push_back(&prepared);
    }
    const auto fullCapacityOutputs = runMlBasedBatch(adapter, stream, fullCapacityBatch);
    ASSERT_EQ(fullCapacityOutputs.size(), fullCapacityCases.size());

    std::vector<cuphyPuschRxUeGrpPrms_t> overflowGroups(
        ch_est::MlBasedBatchAssembler::kMaxSamples / 4U + 1U,
        fullCapacityCases.front().ueGroup);
    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> overflowSpan{
        overflowGroups.data(), overflowGroups.size()};
    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> noDeviceGroups{};
    EXPECT_EQ(CUPHY_STATUS_SUCCESS,
              adapter.setup(overflowSpan,
                            noDeviceGroups,
                            overflowGroups.size(),
                            stream));
    EXPECT_TRUE(adapter.needsMmseFallback());
    CudaStream wrongStream;
    EXPECT_EQ(adapter.validateRunStream(wrongStream.get()), CUPHY_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(adapter.validateRunStream(nullptr), CUPHY_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(adapter.validateRunStream(stream), CUPHY_STATUS_SUCCESS);

    // Pipeline support for DFT-s-OFDM does not change a CP-OFDM group's waveform.
    auto waveformGroup = fullCapacityCases.front().ueGroup;
    waveformGroup.nLayers = 1;
    waveformGroup.dmrsPortIdxs[0] = 0;
    waveformGroup.activeDMRSGridBmsk = 1;
    waveformGroup.enableDftSOfdm = 1;
    waveformGroup.enableTfPrcd = 0;
    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> waveformSpan{&waveformGroup, 1U};
    ASSERT_EQ(adapter.setup(waveformSpan, noDeviceGroups, 1U, stream), CUPHY_STATUS_SUCCESS);
    EXPECT_FALSE(adapter.needsMmseFallback());
    EXPECT_TRUE(adapter.hasMlSamples());
    waveformGroup.enableTfPrcd = 1;
    ASSERT_EQ(adapter.setup(waveformSpan, noDeviceGroups, 1U, stream), CUPHY_STATUS_SUCCESS);
    EXPECT_TRUE(adapter.needsMmseFallback());
    EXPECT_FALSE(adapter.hasMlSamples());

    // Descriptor compaction must preserve original tensor addresses when a
    // conventional-only group precedes an ML-admitted group.
    const auto originalCdmGroup = cdm.ueGroup;
    cdm.ueGroup.enablePerPrgChEst = 1;
    cdm.ueGroup.prgSize = 1;
    const auto mixedStream = runMlBasedBatch(adapter, stream, {&cdm, &fdm});
    EXPECT_TRUE(adapter.needsMmseFallback());
    EXPECT_TRUE(adapter.hasMlSamples());
    ASSERT_EQ(mixedStream.size(), 2U);
    expectIdenticalOutput(fdmStandalone[0], mixedStream[1], "admitted group after fallback group");
    const auto originalFdmGroup = fdm.ueGroup;
    fdm.ueGroup.enablePerPrgChEst = 1;
    fdm.ueGroup.prgSize = 1;
    // Poison BOTH destinations, especially fdm: it was ML-admitted in the
    // preceding slot, so stale wrappers would still write to that address.
    constexpr uint8_t poisonByte = 0x5a;
    const auto allMmseGraph = runMlBasedBatch(adapter, stream, {&cdm, &fdm}, true, 4, poisonByte);
    EXPECT_TRUE(adapter.needsMmseFallback());
    EXPECT_FALSE(adapter.hasMlSamples());
    ASSERT_EQ(allMmseGraph.size(), 2U);
    for (const auto& output : allMmseGraph) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(output.data());
        const bool untouched = std::all_of(bytes, bytes + output.size() * sizeof(Complex32),
            [](const unsigned char byte) { return byte == poisonByte; });
        EXPECT_TRUE(untouched) << "adapter-only all-MMSE replay modified a previous destination";
    }
    fdm.ueGroup = originalFdmGroup;
    cdm.ueGroup = originalCdmGroup;
    const auto activeAgain = runMlBasedBatch(adapter, stream, {&cdm}, true);
    EXPECT_FALSE(adapter.needsMmseFallback());
    EXPECT_TRUE(adapter.hasMlSamples());
    expectIdenticalOutput(cdmCombOne[0], activeAgain[0], "all-MMSE to ML transition");

    cuphyPuschRxUeGrpPrms_t unsupportedPrb = fullCapacityCases.front().ueGroup;
    unsupportedPrb.nPrb = ch_est::MlBasedBatchAssembler::kMaxPrb + 1U;
    gsl_lite::span<cuphyPuschRxUeGrpPrms_t> unsupportedPrbSpan{&unsupportedPrb, 1U};
    EXPECT_EQ(CUPHY_STATUS_INVALID_ARGUMENT,
              adapter.setup(unsupportedPrbSpan, noDeviceGroups, 1U, stream));
    EXPECT_FALSE(adapter.hasMlSamples());
    auto invalidMask = fullCapacityCases.front().ueGroup;
    invalidMask.activeDMRSGridBmsk = 0;
    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> invalidMaskSpan{&invalidMask, 1U};
    EXPECT_EQ(adapter.setup(invalidMaskSpan, noDeviceGroups, 1U, stream), CUPHY_STATUS_INVALID_ARGUMENT);
    auto invalidDmrs = fullCapacityCases.front().ueGroup;
    invalidDmrs.dmrsSymLocBmsk = 0;
    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> invalidDmrsSpan{&invalidDmrs, 1U};
    EXPECT_EQ(adapter.setup(invalidDmrsSpan, noDeviceGroups, 1U, stream), CUPHY_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(adapter.run(stream), CUPHY_STATUS_INVALID_ARGUMENT);
}

void validateCase(ch_est::MlBasedChestAdapter& adapter,
                  const cudaStream_t stream,
                  const MlBasedCase& testCase)
{
    SCOPED_TRACE(testCase.name);
    const std::filesystem::path tvPath = g_options.tvDir / testCase.filename;
    const ComplexTensor lsReference = readComplexTensor(tvPath, "reference_H_est_LS_org");
    const ComplexTensor expectedOutput = readComplexTensor(tvPath, "reference_H_est_PyTorch_org");
    requireReferenceShape(lsReference, testCase, "reference_H_est_LS_org");
    requireReferenceShape(expectedOutput, testCase, "reference_H_est_PyTorch_org");

    const uint32_t nPilotSubcarriers = static_cast<uint32_t>(testCase.nPrb) * 6;
    const uint32_t nOutputSubcarriers = 2 * nPilotSubcarriers;
    const SharedStageResults sharedStages = runSharedStage1AndMmse(tvPath, testCase, stream);
    const std::vector<Complex32>& lsInput = sharedStages.lsEstimate;
    const std::vector<Complex32>& mmseOutput = sharedStages.mmseOutput;
    const std::size_t outputElementCount = static_cast<std::size_t>(kRxAntennas)
        * testCase.nLayers * nOutputSubcarriers * kDmrsSymbols;

    ASSERT_TRUE(tensorStorageFits(
        lsInput.size(),
        {nPilotSubcarriers, testCase.nLayers, kRxAntennas, kDmrsSymbols},
        sharedStages.lsStrides));
    ASSERT_TRUE(tensorStorageFits(
        mmseOutput.size(),
        {kRxAntennas, testCase.nLayers, nOutputSubcarriers, kDmrsSymbols},
        sharedStages.mmseStrides));

    // Reuse the generated Stage-1 tensor byte-for-byte as the ML-based ChEst Stage-2 input.
    DeviceBuffer lsDevice{lsInput.size() * sizeof(Complex32)};
    DeviceBuffer outputDevice{outputElementCount * sizeof(Complex32)};
    checkCu(cuMemcpyHtoD(lsDevice.device(), lsInput.data(), lsDevice.bytes()),
            "shared Stage-1 LS tensor upload");
    checkCu(cuMemsetD8Async(outputDevice.device(),
                            0,
                            outputDevice.bytes(),
                            driverStream(stream)),
            "output tensor initialization");

    std::array<cuphyPuschRxUeGrpPrms_t, 1> ueGroups{};
    auto& ueGroup = ueGroups.front();
    configureMlBasedUeGroup(
        ueGroup, testCase, sharedStages, lsDevice.get(), outputDevice.get());

    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> hostGroups{ueGroups.data(), ueGroups.size()};
    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> noDeviceGroups{};
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, adapter.setup(hostGroups, noDeviceGroups, 1, stream));
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, adapter.run(stream));

    std::vector<Complex32> actualOutput(outputElementCount);
    checkCu(cuStreamSynchronize(driverStream(stream)),
            "ML-based ChEst output synchronization");
    checkCu(cuMemcpyDtoH(actualOutput.data(), outputDevice.device(), outputDevice.bytes()),
            "ML-based ChEst output download");

    std::vector<Complex32> pilotOutput(expectedOutput.values.size());
    std::vector<LayerMetrics> metrics;
    metrics.reserve(testCase.nLayers);
    for (uint16_t layer = 0; layer < testCase.nLayers; ++layer) {
        double squaredError = 0.0;
        double referenceEnergy = 0.0;
        double maxAbsoluteError = 0.0;
        std::size_t valueCount = 0;
        Complex32 maxErrorActual{};
        Complex32 maxErrorExpected{};
        uint16_t maxErrorRx = 0;
        uint32_t maxErrorPilot = 0;
        uint16_t maxErrorDmrs = 0;
        bool hasMaxError = false;
        const uint32_t parity = (testCase.dmrsPorts[layer] >> 1) & 0x1;

        for (uint16_t rx = 0; rx < kRxAntennas; ++rx) {
            for (uint32_t pilot = 0; pilot < nPilotSubcarriers; ++pilot) {
                for (uint16_t dmrs = 0; dmrs < kDmrsSymbols; ++dmrs) {
                    const Complex32 expected = expectedOutput.values[referenceIndex(
                        rx, layer, pilot, dmrs, testCase.nLayers, nPilotSubcarriers)];
                    const Complex32 actual = actualOutput[outputIndex(
                        rx,
                        layer,
                        2 * pilot + parity,
                        dmrs,
                        testCase.nLayers,
                        nOutputSubcarriers)];
                    pilotOutput[referenceIndex(
                        rx, layer, pilot, dmrs, testCase.nLayers, nPilotSubcarriers)] = actual;
                    const double realError = static_cast<double>(actual.re) - expected.re;
                    const double imagError = static_cast<double>(actual.im) - expected.im;
                    const double absoluteError = std::hypot(realError, imagError);
                    squaredError += realError * realError + imagError * imagError;
                    referenceEnergy += static_cast<double>(expected.re) * expected.re
                        + static_cast<double>(expected.im) * expected.im;
                    if (!hasMaxError || absoluteError > maxAbsoluteError) {
                        maxAbsoluteError = absoluteError;
                        maxErrorActual = actual;
                        maxErrorExpected = expected;
                        maxErrorRx = rx;
                        maxErrorPilot = pilot;
                        maxErrorDmrs = dmrs;
                        hasMaxError = true;
                    }
                    ++valueCount;
                }
            }
        }

        ASSERT_GT(valueCount, 0U);
        const double mse = squaredError / static_cast<double>(valueCount);
        const double referencePower = referenceEnergy / static_cast<double>(valueCount);
        ASSERT_TRUE(std::isfinite(mse));
        ASSERT_TRUE(std::isfinite(referencePower));
        ASSERT_GT(referencePower, 0.0);
        ASSERT_TRUE(hasMaxError);
        const double nmse = mse / referencePower;
        const double nmseDb = nmse == 0.0
            ? -std::numeric_limits<double>::infinity()
            : 10.0 * std::log10(nmse);
        metrics.push_back({mse, referencePower, nmse, nmseDb, maxAbsoluteError});

        std::cout << std::setprecision(8)
                  << "MLBASED_MSE tv_file=" << testCase.filename
                  << " case=" << testCase.name
                  << " layer=" << layer
                  << " mse=" << mse
                  << " reference_power=" << referencePower
                  << " nmse=" << nmse
                  << " nmse_db=" << nmseDb
                  << " max_abs_error=" << maxAbsoluteError
                  << " max_error_rx=" << maxErrorRx
                  << " max_error_pilot=" << maxErrorPilot
                  << " max_error_output_sc=" << 2 * maxErrorPilot + parity
                  << " max_error_dmrs=" << maxErrorDmrs
                  << " actual=(" << maxErrorActual.re << ',' << maxErrorActual.im << ')'
                  << " expected=(" << maxErrorExpected.re << ',' << maxErrorExpected.im << ')';
        const Complex32 referenceMmse = mmseOutput[stridedIndex(
            maxErrorRx,
            layer,
            2 * maxErrorPilot + parity,
            maxErrorDmrs,
            sharedStages.mmseStrides)];
        std::cout << " reference_mmse=(" << referenceMmse.re << ',' << referenceMmse.im << ')';
        std::cout << '\n';

        EXPECT_LE(nmseDb, g_options.maxNmseDb)
            << "ML-based ChEst output does not match reference_H_est_PyTorch_org; "
            << "raw MSE=" << mse << ", reference power=" << referencePower;
    }

    writeOutputArtifact(testCase,
                        nPilotSubcarriers,
                        nOutputSubcarriers,
                        lsReference.values,
                        lsInput,
                        sharedStages.lsStrides,
                        mmseOutput,
                        sharedStages.mmseStrides,
                        actualOutput,
                        pilotOutput,
                        metrics);
}

void validateCases(const cudaStream_t initializationStream, const cudaStream_t executionStream)
{
    validateMlBasedGraphManagerTopology(initializationStream);
    if (::testing::Test::HasFatalFailure()) {
        return;
    }
    validateEstimatorFallback(executionStream);
    if (::testing::Test::HasFatalFailure()) {
        return;
    }

    ch_est::MlBasedChestAdapter adapter;
    const std::string runtime = g_options.runtime.string();
    const gsl_lite::span<const trt_engine::TrtParams> noTensorDeclarations{};
    ASSERT_EQ(CUPHY_STATUS_SUCCESS,
              adapter.init(runtime,
                           ch_est::MlBasedBatchAssembler::kMaxSamples,
                           noTensorDeclarations,
                           noTensorDeclarations,
                           initializationStream));
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, adapter.captureGraph(initializationStream));
    for (const MlBasedCase& testCase : kCases) {
        validateCase(adapter, executionStream, testCase);
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
    }
    validateMixedModeBatch(adapter, executionStream);
}

TEST(MlBasedIntegration, MatchesPyTorchReferenceUsingMse)
{
    const CUresult initStatus = cuInit(0);
    if (initStatus == CUDA_ERROR_NO_DEVICE) {
        GTEST_SKIP() << "ML-based ChEst integration validation requires a CUDA device";
    }
    ASSERT_EQ(CUDA_SUCCESS, initStatus);

    int deviceCount = 0;
    ASSERT_EQ(CUDA_SUCCESS, cuDeviceGetCount(&deviceCount));
    if (deviceCount == 0) {
        GTEST_SKIP() << "ML-based ChEst integration validation requires a CUDA device";
    }
    ASSERT_GE(g_options.gpu, 0);
    ASSERT_LT(g_options.gpu, deviceCount);
    PrimaryContext primaryContext{g_options.gpu};

    CudaStream initializationStream;
    CudaStream executionStream;
    validateCases(initializationStream.get(), executionStream.get());
}

class EstimatorGpuTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        const auto initStatus = cuInit(0);
        if (initStatus == CUDA_ERROR_NO_DEVICE) {
            GTEST_SKIP() << "estimator integration requires a CUDA device";
        }
        ASSERT_EQ(initStatus, CUDA_SUCCESS);
        int deviceCount = 0;
        ASSERT_EQ(cuDeviceGetCount(&deviceCount), CUDA_SUCCESS);
        if (deviceCount == 0) {
            GTEST_SKIP() << "estimator integration requires a CUDA device";
        }
        ASSERT_GE(g_options.gpu, 0);
        ASSERT_LT(g_options.gpu, deviceCount);
        context = std::make_unique<PrimaryContext>(g_options.gpu);
        stream = std::make_unique<CudaStream>();
    }

    std::unique_ptr<PrimaryContext> context;
    std::unique_ptr<CudaStream> stream;
};

class WrapperPaddingGpuTest : public EstimatorGpuTest,
    public ::testing::WithParamInterface<std::tuple<EstimatorTestExecution, ch_est::MlBasedSamplePhase>> {};

TEST_P(WrapperPaddingGpuTest, NativeInputAndNormalizationMatchIndependentReference)
{
    constexpr uint16_t kBackingPrbs{273};
    constexpr int kPilotRowsPerPrb{6};
    constexpr uint32_t kBackingPilotRows{kBackingPrbs * kPilotRowsPerPrb};
    constexpr std::size_t kChannels{2U * kRxAntennas};
    const auto [execution, phase] = GetParam();
    std::array<PreparedMlBasedCase, 3> cases{
        prepareMlBasedCase(kCases[3], stream->get()), // One-layer FDM/SIMO.
        prepareMlBasedCase(kCases[5], stream->get()), // Two-layer CDM.
        prepareMlBasedCase(kCases[7], stream->get())}; // Two-layer FDM.
    const auto occasions = phase == ch_est::MlBasedSamplePhase::firstOccasion ? uint16_t{1} : kDmrsSymbols;
    const auto active = std::accumulate(cases.begin(), cases.end(), std::size_t{},
        [occasions](const std::size_t count, const PreparedMlBasedCase& prepared) {
            return count + static_cast<std::size_t>(prepared.ueGroup.nLayers) * occasions;
        });
    std::array<std::vector<Complex32>, 3> lsValues;
    for (std::size_t group = 0; group < cases.size(); ++group) {
        auto& prepared = cases[group];
        lsValues[group].resize(prepared.lsDevice->bytes() / sizeof(Complex32));
        const auto& tensor = prepared.ueGroup.tInfoDmrsLSEst;
        const TensorStrides strides{tensor.strides[0], tensor.strides[1], tensor.strides[2], tensor.strides[3]};
        for (uint32_t pilot = 0; pilot < kBackingPilotRows; ++pilot) {
            for (uint16_t layer = 0; layer < prepared.ueGroup.nLayers; ++layer) {
                for (uint16_t rx = 0; rx < kRxAntennas; ++rx) {
                    for (uint16_t occasion = 0; occasion < kDmrsSymbols; ++occasion) {
                        // Distinct edges, layers, antennas and occasions expose wrong padding or indexing.
                        lsValues[group][stridedIndex(pilot, layer, rx, occasion, strides)] = {
                            0.25f * static_cast<float>(1U + pilot % 11U)
                                + 0.125f * rx + 0.5f * layer + 1.5f * occasion + 0.25f * static_cast<float>(group),
                            (pilot % 2U == 0 ? 1.f : -1.f)
                                * (0.125f * static_cast<float>(1U + pilot % 7U) + 0.0625f * rx
                                   + 0.25f * layer + 0.75f * occasion)};
                    }
                }
            }
        }
        checkCu(cuMemcpyHtoD(prepared.lsDevice->device(), lsValues[group].data(), prepared.lsDevice->bytes()),
                "synthetic wrapper LS upload");
    }

    ch_est::MlBasedChestAdapter adapter;
    const gsl_lite::span<const trt_engine::TrtParams> noTensorDeclarations{};
    ASSERT_EQ(adapter.init(g_options.runtime.string(), ch_est::MlBasedBatchAssembler::kMaxSamples,
                           noTensorDeclarations, noTensorDeclarations, stream->get()), CUPHY_STATUS_SUCCESS);

    struct WindowCase final { uint16_t prbs; int rows; int left; };
    // Include exact-fill widths, but let configured routing decide whether they fill their selected plan.
    static constexpr std::array<uint16_t, 8> allocationPrbs{4, 16, 32, 33, 64, 65, 128, kBackingPrbs};
    std::size_t checkedWindows{};
    for (const auto prbs : allocationPrbs) {
        const uint32_t plan = configuredPlanForPrbs(prbs);
        if (plan == ch_est::kMlBasedPlanCount) {
            // Allocations outside configured routing coverage use MMSE, not this wrapper.
            continue;
        }
        const auto rows = static_cast<int>(mlbased::kPlanFrequencyExtents[plan]);
        const int pilots = prbs * kPilotRowsPerPrb;
        int left{};
        int right = rows - pilots;
        // Independent placement reference: balance padding one whole PRB at a time.
        while (right - left >= 2 * kPilotRowsPerPrb) {
            left += kPilotRowsPerPrb;
            right -= kPilotRowsPerPrb;
        }
        const WindowCase window{.prbs = prbs, .rows = rows, .left = left};
        ++checkedWindows;
        for (const bool normOverWindow : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "prbs=" << window.prbs << " padded RMS=" << normOverWindow);
            std::array<cuphyPuschRxUeGrpPrms_t, 3> groups;
            for (std::size_t group = 0; group < groups.size(); ++group) {
                groups[group] = cases[group].ueGroup;
                groups[group].nPrb = window.prbs;
            }
            ASSERT_EQ(adapter.setup({groups.data(), groups.size()}, {}, groups.size(), stream->get()),
                      CUPHY_STATUS_SUCCESS);
            CUgraphNode root{};
            std::size_t rootCount = 1;
            checkCu(cuGraphGetRootNodes(adapter.planGraphs(phase)[plan], &root, &rootCount), "wrapper root lookup");
            ASSERT_EQ(rootCount, 1U);
            CUDA_KERNEL_NODE_PARAMS params{};
            checkCu(cuGraphKernelNodeGetParams(root, &params), "wrapper kernel parameters");
            ASSERT_NE(params.kernelParams, nullptr);
            ASSERT_NE(params.kernelParams[0], nullptr);
            ch_est::MlBasedWrapperArgs args{};
            std::memcpy(&args, params.kernelParams[0], sizeof(args));
            ASSERT_EQ(args.window.frequencyExtent, static_cast<uint32_t>(window.rows));
            args.window.normOverWindow = normOverWindow;
            void* kernelArgs[]{&args};
            params.kernelParams = kernelArgs;

            struct WrapperRun final {
                CUstream stream;
                EstimatorTestGraphs graphs;
                ~WrapperRun() { static_cast<void>(cuStreamSynchronize(stream)); }
            } run{driverStream(stream->get()), {}};
            if (execution == EstimatorTestExecution::graph) {
                checkCu(cuGraphCreate(&run.graphs.parent, 0), "wrapper graph creation");
                CUgraphNode node{};
                checkCu(cuGraphAddKernelNode(&node, run.graphs.parent, nullptr, 0, &params), "wrapper graph node");
                checkCu(cuGraphInstantiate(&run.graphs.parentExec, run.graphs.parent, 0), "wrapper graph instantiation");
                checkCu(cuGraphLaunch(run.graphs.parentExec, run.stream), "wrapper graph replay");
            } else {
                checkCu(cuLaunchKernel(params.func, params.gridDimX, params.gridDimY, params.gridDimZ,
                                      params.blockDimX, params.blockDimY, params.blockDimZ,
                                      params.sharedMemBytes, run.stream, params.kernelParams, nullptr),
                        "wrapper stream launch");
            }
            checkCu(cuStreamSynchronize(run.stream), "wrapper boundary drain");
            std::vector<__half> input(active * static_cast<std::size_t>(window.rows) * kChannels);
            std::vector<float> norms(args.window.capacity);
            checkCu(cuMemcpyDtoH(input.data(), devicePointer(args.window.input), input.size() * sizeof(__half)),
                    "native wrapper input download");
            checkCu(cuMemcpyDtoH(norms.data(), devicePointer(args.window.normFactors), norms.size() * sizeof(float)),
                    "wrapper normalization download");

            std::size_t entry = 0;
            for (std::size_t group = 0; group < groups.size(); ++group) {
                const auto& tensor = groups[group].tInfoDmrsLSEst;
                const TensorStrides strides{tensor.strides[0], tensor.strides[1], tensor.strides[2], tensor.strides[3]};
                for (uint16_t layer = 0; layer < groups[group].nLayers; ++layer) {
                    for (uint16_t occasion = 0; occasion < occasions; ++occasion, ++entry) {
                        SCOPED_TRACE(::testing::Message() << "group=" << group << " layer=" << layer
                                                         << " occasion=" << occasion);
                        std::vector<Complex32> padded;
                        padded.reserve(static_cast<std::size_t>(window.rows) * kRxAntennas);
                        const auto appendRows = [&](const int first, const int count) {
                            for (int pilot = first; pilot < first + count; ++pilot) {
                                for (uint16_t rx = 0; rx < kRxAntennas; ++rx) {
                                    padded.push_back(lsValues[group][stridedIndex(
                                        static_cast<uint32_t>(pilot), layer, rx, occasion, strides)]);
                                }
                            }
                        };
                        // Construct the reference independently, without the production padding helpers.
                        const bool cdm = group == 1;
                        const int edgeWidth = cdm ? 2 : 1;
                        for (int pad = 0; pad < window.left; pad += edgeWidth) {
                            appendRows(0, edgeWidth);
                        }
                        appendRows(0, pilots);
                        for (int pad = 0; pad < right; pad += edgeWidth) {
                            appendRows(pilots - edgeWidth, edgeWidth);
                        }
                        ASSERT_EQ(padded.size(), static_cast<std::size_t>(window.rows) * kRxAntennas);
                        double energy = 0.0;
                        const int firstRow = normOverWindow ? 0 : window.left;
                        const int rowCount = normOverWindow ? window.rows : pilots;
                        for (int row = firstRow; row < firstRow + rowCount; ++row) {
                            for (uint16_t rx = 0; rx < kRxAntennas; ++rx) {
                                const auto value = padded[static_cast<std::size_t>(row) * kRxAntennas + rx];
                                energy += 0.5 * (static_cast<double>(value.re) * value.re
                                                 + static_cast<double>(value.im) * value.im);
                            }
                        }
                        const double norm = std::sqrt(energy / (rowCount * kRxAntennas));
                        EXPECT_NEAR(norms[entry], norm, norm * 2e-6);
                        for (int row = 0; row < window.rows; ++row) {
                            for (std::size_t channel = 0; channel < kChannels; ++channel) {
                                const auto value = padded[static_cast<std::size_t>(row) * kRxAntennas + channel % kRxAntennas];
                                const double component = channel < kRxAntennas ? value.re : value.im;
                                const double expected = component / std::sqrt(2.0) / (norm + 1e-9);
                                const auto offset = (entry * static_cast<std::size_t>(window.rows)
                                                     + static_cast<std::size_t>(row)) * kChannels + channel;
                                EXPECT_NEAR(__half2float(input[offset]), expected, 1e-3 * std::max(1.0, std::abs(expected)))
                                    << "row=" << row << " channel=" << channel;
                            }
                        }
                    }
                }
            }
            EXPECT_EQ(entry, active);
        }
    }
    EXPECT_GT(checkedWindows, 0U);
}

INSTANTIATE_TEST_SUITE_P(StreamAndGraphFullslotAndEarlyHarq, WrapperPaddingGpuTest,
    ::testing::Combine(::testing::Values(EstimatorTestExecution::stream, EstimatorTestExecution::graph),
                       ::testing::Values(ch_est::MlBasedSamplePhase::fullSlot, ch_est::MlBasedSamplePhase::firstOccasion)));

TEST_F(EstimatorGpuTest, CapacityHoleRejectsWholeGroupThenAdmitsLaterLayer)
{
    constexpr uint32_t kCapacity = ch_est::MlBasedBatchAssembler::kMaxSamples;
    constexpr uint32_t kTwoLayerSamples = 2U * kDmrsSymbols;
    static_assert(kCapacity >= kTwoLayerSamples && kCapacity % kTwoLayerSamples == 0);
    constexpr std::size_t kTwoLayerPrefixGroups = kCapacity / kTwoLayerSamples - 1U;
    constexpr uint32_t kPartialSamples = kCapacity - kDmrsSymbols;
    constexpr uint32_t kFullPilots = kCapacity * 64U * ch_est::MlBasedBatchAssembler::kPilotsPerPrb;
    constexpr std::size_t kRejectedGroup = kTwoLayerPrefixGroups + 1;
    constexpr std::size_t kGroups = kRejectedGroup + 2;
    constexpr uint32_t kPlan = configuredPlanForPrbs(64);
    constexpr uint8_t kPoisonByte = 0x5a;
    static_assert(kGroups <= MAX_N_USER_GROUPS_SUPPORTED);
    ASSERT_LT(kPlan, ch_est::kMlBasedPlanCount);

    auto oneLayer = prepareMlBasedCase(kCases[1], stream->get());
    auto twoLayers = prepareMlBasedCase(kCases[4], stream->get());
    std::array<PreparedMlBasedCase, kGroups> cases;
    std::vector<PreparedMlBasedCase*> batch;
    batch.reserve(cases.size());
    std::array<cuphyPuschRxUeGrpPrms_t, kGroups> groups{};
    for (std::size_t group = 0; group < cases.size(); ++group) {
        // Leave a 1L gap: reject a 2L group, then admit a later 1L group.
        const auto& prototype = group == kTwoLayerPrefixGroups || group == kGroups - 1
            ? oneLayer : twoLayers;
        auto& prepared = cases[group];
        prepared.outputElementCount = prototype.outputElementCount;
        prepared.outputDevice = std::make_unique<DeviceBuffer>(prototype.outputDevice->bytes());
        // Only read-only LS storage is shared; every output owns a disjoint allocation.
        prepared.ueGroup = prototype.ueGroup;
        prepared.ueGroup.tInfoHEst.pAddr = prepared.outputDevice->get();
        groups[group] = prepared.ueGroup;
        batch.push_back(&prepared);
        for (std::size_t previous = 0; previous < group; ++previous) {
            EXPECT_NE(prepared.outputDevice->get(), cases[previous].outputDevice->get());
        }
    }

    ch_est::MlBasedBatchAssembler assembler{ch_est::MlBasedBatchAssembler::kMaxSamples};
    std::array<ch_est::MlBasedBatchAssembler::PlanSpec, ch_est::kMlBasedPlanCount> plans{};
    for (std::size_t plan = 0; plan < plans.size(); ++plan) {
        plans[plan] = {mlbased::kPlanMaxPrbs[plan], mlbased::kPlanFrequencyExtents[plan]};
    }
    ASSERT_EQ(assembler.configurePlanTable(plans), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(assembler.initializeUploadGraphs(stream->get()), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(assembler.setup(groups, kRejectedGroup, stream->get()), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(assembler.activeSampleCount(), kPartialSamples);
    EXPECT_EQ(assembler.routingMetrics().mlGroups, kTwoLayerPrefixGroups + 1U);
    EXPECT_EQ(assembler.routingMetrics().mmseGroups, 0U);
    ASSERT_EQ(assembler.setup(groups, kRejectedGroup + 1, stream->get()), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(assembler.activeSampleCount(), kPartialSamples);
    EXPECT_EQ(assembler.routingMetrics().mmseGroups, 1U);
    EXPECT_EQ(assembler.routingMetrics().mmseSamples, 4U);
    ASSERT_EQ(assembler.setup(groups, groups.size(), stream->get()), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(assembler.activeSampleCount(), kCapacity);
    EXPECT_EQ(assembler.activeTotalSc(), kFullPilots);
    EXPECT_EQ(assembler.activePlanMask(), 1U << kPlan);
    for (uint32_t plan = 0; plan < ch_est::kMlBasedPlanCount; ++plan) {
        EXPECT_EQ(assembler.planSampleCount(plan), plan == kPlan ? kCapacity : 0U);
    }
    const auto& metrics = assembler.routingMetrics();
    EXPECT_EQ(metrics.activeSampleCount, kCapacity);
    EXPECT_EQ(metrics.activeTotalSc, kFullPilots);
    EXPECT_EQ(metrics.mlGroups, kTwoLayerPrefixGroups + 2U);
    EXPECT_EQ(metrics.mmseGroups, 1U);
    EXPECT_EQ(metrics.mmseSamples, 4U);
    for (std::size_t reason = 0; reason < metrics.reasonCounts.size(); ++reason) {
        const auto mask = static_cast<uint32_t>(ch_est::MlBasedFallbackReason::batchCapacity);
        EXPECT_EQ(metrics.reasonCounts[reason], (1U << reason) == mask ? 1U : 0U);
    }

    // Inspect uploaded assembler descriptors and their original tensor destinations.
    ch_est::MlBasedSlotStaging staging{};
    checkCu(cuStreamSynchronize(driverStream(stream->get())), "capacity-hole staging upload");
    checkCu(cuMemcpyDtoH(&staging, devicePointer(assembler.stagingDevice()), sizeof(staging)),
            "capacity-hole staging download");
    ASSERT_EQ(staging.activeLen, kCapacity);
    EXPECT_EQ(staging.activePlanMask, 1U << kPlan);
    EXPECT_EQ(staging.planCount[kPlan], kCapacity);
    EXPECT_EQ(staging.planOffset[kPlan], 0U);
    std::size_t sample = 0;
    for (std::size_t group = 0; group < groups.size(); ++group) {
        if (group == kRejectedGroup) {
            continue;
        }
        const auto& expected = groups[group];
        for (uint16_t layer = 0; layer < expected.nLayers; ++layer) {
            for (uint16_t occasion = 0; occasion < kDmrsSymbols; ++occasion) {
                SCOPED_TRACE("capacity-hole group=" + std::to_string(group)
                             + " layer=" + std::to_string(layer));
                ASSERT_LT(sample, staging.descs.size());
                const auto& descriptor = staging.descs[sample++];
                EXPECT_EQ(descriptor.ls_addr, expected.tInfoDmrsLSEst.pAddr);
                EXPECT_EQ(descriptor.h_est_addr, expected.tInfoHEst.pAddr);
                EXPECT_NE(descriptor.h_est_addr, groups[kRejectedGroup].tInfoHEst.pAddr);
                EXPECT_EQ(descriptor.layer_idx, layer);
                EXPECT_EQ(descriptor.n_pilot_sc, 384); // 64 PRBs x 6 pilots.
                EXPECT_EQ(descriptor.n_dmrs_syms, 1);
                EXPECT_EQ(descriptor.dmrs_sym_first, occasion);
                EXPECT_EQ(descriptor.multiplexing_mode,
                          expected.nLayers == 2 ? MLBASED_MUX_CDM : MLBASED_MUX_FDM);
                EXPECT_EQ(descriptor.port_parity, 0); // Ports 0/1 both occupy comb zero.
                for (std::size_t axis = 0; axis < descriptor.h_strides.size(); ++axis) {
                    EXPECT_EQ(descriptor.ls_strides[axis], expected.tInfoDmrsLSEst.strides[axis]);
                    EXPECT_EQ(descriptor.h_strides[axis], expected.tInfoHEst.strides[axis]);
                }
            }
        }
    }
    EXPECT_EQ(sample, kCapacity);

    ch_est::MlBasedChestAdapter adapter;
    const gsl_lite::span<const trt_engine::TrtParams> noTensorDeclarations{};
    ASSERT_EQ(adapter.init(g_options.runtime.string(), ch_est::MlBasedBatchAssembler::kMaxSamples,
                           noTensorDeclarations, noTensorDeclarations, stream->get()),
              CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(adapter.captureGraph(stream->get()), CUPHY_STATUS_SUCCESS);
    const auto oneLayerReference = runMlBasedBatch(adapter, stream->get(), {&oneLayer});
    const auto twoLayerReference = runMlBasedBatch(adapter, stream->get(), {&twoLayers});
    ASSERT_EQ(oneLayerReference.size(), 1U);
    ASSERT_EQ(twoLayerReference.size(), 1U);
    for (const bool capturedGraph : {false, true}) {
        SCOPED_TRACE(capturedGraph ? "captured capacity-hole batch" : "stream capacity-hole batch");
        const auto outputs = runMlBasedBatch(adapter, stream->get(), batch, capturedGraph, 1, kPoisonByte);
        EXPECT_TRUE(adapter.needsMmseFallback());
        EXPECT_TRUE(adapter.hasMlSamples());
        ASSERT_EQ(outputs.size(), groups.size());
        for (std::size_t group = 0; group < outputs.size(); ++group) {
            SCOPED_TRACE("capacity-hole output group=" + std::to_string(group));
            if (group == kRejectedGroup) {
                const auto* bytes = reinterpret_cast<const unsigned char*>(outputs[group].data());
                EXPECT_TRUE(std::all_of(bytes, bytes + outputs[group].size() * sizeof(Complex32),
                    [](const unsigned char byte) { return byte == kPoisonByte; }))
                    << "Both rejected layers must retain their output sentinel";
            } else {
                const auto& reference = group == kTwoLayerPrefixGroups || group == kGroups - 1
                    ? oneLayerReference[0] : twoLayerReference[0];
                expectIdenticalOutput(reference, outputs[group], "capacity-hole admitted ML destination");
            }
        }
    }
    // Adapter/assembler coverage only: the rejected group's conventional CE2 is not run here.
}

TEST_F(EstimatorGpuTest, RetainedAdapterParentTracksChangingPlanOccupancy)
{
    constexpr std::size_t kCasesPerPlan = 2;
    constexpr std::size_t kGroups = ch_est::kMlBasedPlanCount * kCasesPerPlan;
    constexpr uint8_t kPoisonByte = 0x5a;
    static_assert(kGroups <= ch_est::MlBasedBatchAssembler::kMaxSamples);
    std::array<PreparedMlBasedCase, ch_est::kMlBasedPlanCount> prototypes{
        prepareMlBasedPlanCase(kCases[0], 0, stream->get()),
        prepareMlBasedPlanCase(kCases[1], 1, stream->get()),
        prepareMlBasedPlanCase(kCases[2], 2, stream->get()),
        prepareMlBasedPlanCase(kCases[3], 3, stream->get())};
    std::array<PreparedMlBasedCase, kGroups> cases;
    std::array<cuphyPuschRxUeGrpPrms_t, kGroups> originalGroups{};
    for (std::size_t group = 0; group < cases.size(); ++group) {
        const auto& prototype = prototypes[group / kCasesPerPlan];
        auto& prepared = cases[group];
        prepared.outputElementCount = prototype.outputElementCount;
        prepared.outputDevice = std::make_unique<DeviceBuffer>(prototype.outputDevice->bytes());
        prepared.ueGroup = prototype.ueGroup;
        prepared.ueGroup.tInfoHEst.pAddr = prepared.outputDevice->get();
        originalGroups[group] = prepared.ueGroup;
        // Prototype LS is read-only; all cloned destinations have independent storage.
        for (std::size_t previous = 0; previous < group; ++previous) {
            EXPECT_NE(prepared.outputDevice->get(), cases[previous].outputDevice->get());
        }
    }

    ch_est::MlBasedChestAdapter adapter;
    const gsl_lite::span<const trt_engine::TrtParams> noTensorDeclarations{};
    ASSERT_EQ(adapter.init(g_options.runtime.string(), ch_est::MlBasedBatchAssembler::kMaxSamples,
                           noTensorDeclarations, noTensorDeclarations, stream->get()),
              CUPHY_STATUS_SUCCESS);
    std::array<std::vector<Complex32>, ch_est::kMlBasedPlanCount> references;
    for (std::size_t plan = 0; plan < prototypes.size(); ++plan) {
        const auto standalone = runMlBasedBatch(adapter, stream->get(), {&prototypes[plan]},
                                                 false, 1, kPoisonByte);
        ASSERT_EQ(standalone.size(), 1U);
        references[plan] = standalone[0];
    }
    ASSERT_EQ(adapter.captureGraph(stream->get()), CUPHY_STATUS_SUCCESS);

    struct RetainedParent final {
        CUstream stream{};
        EstimatorTestGraphs graphs;
        ~RetainedParent()
        {
            // Drain before graphs, adapter windows, or fixture buffers are destroyed, including failures.
            static_cast<void>(cuStreamSynchronize(stream));
        }
    } parent{driverStream(stream->get()), {}};
    CU_CHECK_EXCEPTION(cuGraphCreate(&parent.graphs.parent, 0));
    std::array<CUgraphNode, ch_est::kMlBasedPlanCount> children{};
    for (std::size_t plan = 0; plan < children.size(); ++plan) {
        ASSERT_NE(adapter.planGraphs()[plan], nullptr);
        CU_CHECK_EXCEPTION(cuGraphAddChildGraphNode(&children[plan], parent.graphs.parent,
            nullptr, 0, adapter.planGraphs()[plan]));
    }
    CUgraphNode join{};
    CU_CHECK_EXCEPTION(cuGraphAddEmptyNode(&join, parent.graphs.parent, children.data(), children.size()));
    CU_CHECK_EXCEPTION(cuGraphInstantiate(&parent.graphs.parentExec, parent.graphs.parent, 0));
    const auto originalExec = parent.graphs.parentExec;
    const auto originalPlanGraphs = adapter.planGraphs();

    struct Occupancy final {
        std::array<uint32_t, ch_est::kMlBasedPlanCount> counts;
        uint32_t mask;
        bool allMmse;
    };
    static constexpr std::array<Occupancy, 4> kSlots{{
        {{2, 1, 2, 1}, 0xf, false},
        {{1, 0, 0, 2}, 0x9, false},
        {{0, 0, 0, 0}, 0x0, true},
        {{2, 1, 2, 1}, 0xf, false},
    }};
    for (std::size_t slot = 0; slot < kSlots.size(); ++slot) {
        SCOPED_TRACE("retained adapter slot=" + std::to_string(slot));
        const auto& occupancy = kSlots[slot];
        std::vector<cuphyPuschRxUeGrpPrms_t> groups;
        groups.reserve(originalGroups.size());
        for (std::size_t group = 0; group < cases.size(); ++group) {
            checkCu(cuMemsetD8Async(cases[group].outputDevice->device(), kPoisonByte,
                cases[group].outputDevice->bytes(), parent.stream), "retained-parent output poison");
            if (occupancy.allMmse) {
                auto rejected = originalGroups[group];
                rejected.enablePerPrgChEst = 1;
                rejected.prgSize = 1;
                groups.push_back(rejected);
            } else if (group % kCasesPerPlan < occupancy.counts[group / kCasesPerPlan]) {
                groups.push_back(originalGroups[group]);
            }
        }
        const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> hostGroups{groups.data(), groups.size()};
        const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> noDeviceGroups{};
        ASSERT_EQ(adapter.setup(hostGroups, noDeviceGroups, groups.size(), stream->get()), CUPHY_STATUS_SUCCESS);
        EXPECT_EQ(adapter.hasMlSamples(), !occupancy.allMmse);
        EXPECT_EQ(adapter.needsMmseFallback(), occupancy.allMmse);
        EXPECT_EQ(parent.graphs.parentExec, originalExec);
        EXPECT_EQ(adapter.planGraphs(), originalPlanGraphs);
        // Wrapper parameters are slot-invariant: the retained executable needs no per-slot update.
        CU_CHECK_EXCEPTION(cuGraphLaunch(parent.graphs.parentExec, parent.stream));
        checkCu(cuStreamSynchronize(parent.stream), "retained-parent replay drain");

        // Each captured branch starts with the integration-owned wrapper-in kernel.
        // Inspect its current staging and flags to verify the actual per-plan occupancy.
        for (uint32_t plan = 0; plan < ch_est::kMlBasedPlanCount; ++plan) {
            SCOPED_TRACE("retained adapter plan=" + std::to_string(plan));
            CUgraphNode root{};
            std::size_t rootCount = 1;
            CU_CHECK_EXCEPTION(cuGraphGetRootNodes(adapter.planGraphs()[plan], &root, &rootCount));
            ASSERT_EQ(rootCount, 1U);
            CUgraphNodeType type{};
            CU_CHECK_EXCEPTION(cuGraphNodeGetType(root, &type));
            ASSERT_EQ(type, CU_GRAPH_NODE_TYPE_KERNEL);
            CUDA_KERNEL_NODE_PARAMS params{};
            CU_CHECK_EXCEPTION(cuGraphKernelNodeGetParams(root, &params));
            ASSERT_NE(params.kernelParams, nullptr);
            ASSERT_NE(params.kernelParams[0], nullptr);
            ch_est::MlBasedWrapperArgs args{};
            static_assert(std::is_trivially_copyable_v<ch_est::MlBasedWrapperArgs>);
            std::memcpy(&args, params.kernelParams[0], sizeof(args));
            ASSERT_EQ(args.planIndex, plan);
            ASSERT_NE(args.staging, nullptr);
            ASSERT_NE(args.window.entryFlags, nullptr);
            ch_est::MlBasedSlotStaging staging{};
            checkCu(cuMemcpyDtoH(&staging, devicePointer(args.staging), sizeof(staging)),
                    "retained-parent staging download");
            EXPECT_EQ(staging.planCount[plan], 2 * occupancy.counts[plan]);
            EXPECT_EQ(staging.activePlanMask, occupancy.mask);
            std::array<uint32_t, ch_est::MlBasedBatchAssembler::kMaxSamples> flags{};
            checkCu(cuMemcpyDtoH(flags.data(), devicePointer(args.window.entryFlags), sizeof(flags)),
                    "retained-parent entry-flag download");
            for (std::size_t entry = 0; entry < flags.size(); ++entry) {
                EXPECT_EQ(flags[entry], entry < 2 * occupancy.counts[plan]
                    ? MLBASED_ENTRY_ACTIVE : MLBASED_ENTRY_INACTIVE);
            }
        }
        for (std::size_t group = 0; group < cases.size(); ++group) {
            SCOPED_TRACE("retained adapter destination=" + std::to_string(group));
            std::vector<Complex32> output(cases[group].outputElementCount);
            checkCu(cuMemcpyDtoH(output.data(), cases[group].outputDevice->device(),
                cases[group].outputDevice->bytes()), "retained-parent output download");
            if (group % kCasesPerPlan < occupancy.counts[group / kCasesPerPlan]) {
                // Includes poisoned tails outside shortened bands; comparisons remain exact.
                expectIdenticalOutput(references[group / kCasesPerPlan], output,
                                       "retained-parent admitted destination");
            } else {
                const auto* bytes = reinterpret_cast<const unsigned char*>(output.data());
                EXPECT_TRUE(std::all_of(bytes, bytes + output.size() * sizeof(Complex32),
                    [](const unsigned char byte) { return byte == kPoisonByte; }))
                    << "inactive or MMSE-routed destination was modified";
            }
        }
    }
    // Host-launched adapter children only: no conventional CE2 or PUSCH device-launch manager.
}

enum class SetupRejection {
    nullBuilder, noGroups, shortHost, shortDevice, nullStream, legacyStream, perThreadStream,
    dftMismatch, perPrgMismatch, nullDataRx, zeroRxStride, overlappingRxStride,
    maxDmrsTooSmall, maxDmrsTooLarge, mixedRxTypes, mixedOutputTypes,
    unsupportedRxType, fp32RxFp16Output
};

struct SetupRejectionCase final {
    const char* name;
    SetupRejection rejection;
    cuphyStatus_t status;
};

constexpr std::array<SetupRejectionCase, 18> kSetupRejections{{
    {"NullBuilder", SetupRejection::nullBuilder, CUPHY_STATUS_INVALID_ARGUMENT},
    {"NoGroups", SetupRejection::noGroups, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ShortHost", SetupRejection::shortHost, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ShortDevice", SetupRejection::shortDevice, CUPHY_STATUS_INVALID_ARGUMENT},
    {"NullStream", SetupRejection::nullStream, CUPHY_STATUS_INVALID_ARGUMENT},
    {"LegacyStream", SetupRejection::legacyStream, CUPHY_STATUS_INVALID_ARGUMENT},
    {"PerThreadStream", SetupRejection::perThreadStream, CUPHY_STATUS_INVALID_ARGUMENT},
    {"DftPipelineMismatch", SetupRejection::dftMismatch, CUPHY_STATUS_INVALID_ARGUMENT},
    {"PerPrgPipelineMismatch", SetupRejection::perPrgMismatch, CUPHY_STATUS_INVALID_ARGUMENT},
    {"NullDataRx", SetupRejection::nullDataRx, CUPHY_STATUS_INVALID_ARGUMENT},
    {"ZeroRxStride", SetupRejection::zeroRxStride, CUPHY_STATUS_INVALID_ARGUMENT},
    {"OverlappingRxStride", SetupRejection::overlappingRxStride, CUPHY_STATUS_INVALID_ARGUMENT},
    {"MaxDmrsTooSmall", SetupRejection::maxDmrsTooSmall, CUPHY_STATUS_INVALID_ARGUMENT},
    {"MaxDmrsTooLarge", SetupRejection::maxDmrsTooLarge, CUPHY_STATUS_INVALID_ARGUMENT},
    {"MixedRxTypes", SetupRejection::mixedRxTypes, CUPHY_STATUS_NOT_SUPPORTED},
    {"MixedOutputTypes", SetupRejection::mixedOutputTypes, CUPHY_STATUS_NOT_SUPPORTED},
    {"UnsupportedRxType", SetupRejection::unsupportedRxType, CUPHY_STATUS_NOT_SUPPORTED},
    {"Fp32RxFp16Output", SetupRejection::fp32RxFp16Output, CUPHY_STATUS_NOT_SUPPORTED},
}};

class EstimatorSetupRejectionTest : public EstimatorGpuTest,
    public ::testing::WithParamInterface<SetupRejectionCase> {};

TEST_P(EstimatorSetupRejectionTest, ExactStatusInvalidatesPreviousSuccessfulSlot)
{
    const auto test = GetParam();
    const TemporaryMlBasedConfig config{g_options.runtime};
    const auto& testCase = kCases.front();
    const auto exercise = [&](EstimatorTestSession& session) {
        session.launch(false);
        const auto successful = session.snapshot();
        session.reset();
        session.poison();
        const auto sentinel = session.snapshot();
        expectPoisonedEstimates(sentinel);
        auto request = session.validRequest;
        auto& groups = request.hostGroups;
        const std::vector<cuphyPuschRxUeGrpPrms_t> original{groups.begin(), groups.end()};
        // CUDA-DET-1.3: default handles are intentional rejection inputs;
        // no CUDA work may be submitted on them.
        switch (test.rejection) {
        case SetupRejection::nullBuilder: request.builder = nullptr; break;
        case SetupRejection::noGroups: request.count = 0; break;
        case SetupRejection::shortHost: request.hostGroups = {groups.data(), 1U}; break;
        case SetupRejection::shortDevice: request.deviceGroups = {request.deviceGroups.data(), 1U}; break;
        case SetupRejection::nullStream: request.stream = nullptr; break;
        case SetupRejection::legacyStream: request.stream = cudaStreamLegacy; break;
        case SetupRejection::perThreadStream: request.stream = cudaStreamPerThread; break;
        case SetupRejection::dftMismatch: groups[0].enableTfPrcd = 1; break;
        case SetupRejection::perPrgMismatch: groups[0].enablePerPrgChEst = 1; break;
        case SetupRejection::nullDataRx: groups[0].tInfoDataRx.pAddr = nullptr; break;
        case SetupRejection::zeroRxStride: groups[0].tInfoDataRx.strides[0] = 0; break;
        case SetupRejection::overlappingRxStride: groups[0].tInfoDataRx.strides[1] = 1; break;
        case SetupRejection::maxDmrsTooSmall: request.maxDmrsMaxLen = 0; break;
        case SetupRejection::maxDmrsTooLarge: request.maxDmrsMaxLen = 3; break;
        case SetupRejection::mixedRxTypes: groups[1].tInfoDataRx.elemType = CUPHY_C_32F; break;
        case SetupRejection::mixedOutputTypes: groups[1].tInfoHEst.elemType = CUPHY_C_16F; break;
        case SetupRejection::unsupportedRxType: groups[0].tInfoDataRx.elemType = CUPHY_R_32F; break;
        case SetupRejection::fp32RxFp16Output:
            for (auto& group : groups) {
                group.tInfoHEst.elemType = CUPHY_C_16F;
            }
            break;
        }
        EXPECT_EQ(session.setup(request), test.status);
        expectInvalidEstimatorRun(session.estimator, stream->get());
        std::copy(original.begin(), original.end(), session.validRequest.hostGroups.begin());
        const auto invalidated = session.snapshot();
        expectIdenticalOutput(sentinel.mmseOutput, invalidated.mmseOutput, "failed-setup H sentinel");
        expectIdenticalOutput(sentinel.lsEstimate, invalidated.lsEstimate, "failed-setup LS sentinel");
        ASSERT_EQ(session.setup(session.validRequest), CUPHY_STATUS_SUCCESS);
        session.upload();
        session.reset();
        session.launch(false);
        const auto recovered = session.snapshot();
        expectIdenticalOutput(successful.mmseOutput, recovered.mmseOutput,
                               "recovery after rejected setup");
        expectIdenticalOutput(successful.lsEstimate, recovered.lsEstimate,
                               "CE1 recovery after rejected setup");
    };
    static_cast<void>(runSharedStage1AndMmse(g_options.tvDir / testCase.filename, testCase,
        stream->get(), {.factoryConfig = config.path().c_str(), .groups = 2,
         .fp16DataRx = test.rejection != SetupRejection::fp32RxFp16Output, .exercise = exercise}));
}

INSTANTIATE_TEST_SUITE_P(SetupGates, EstimatorSetupRejectionTest,
    ::testing::ValuesIn(kSetupRejections),
    [](const ::testing::TestParamInfo<SetupRejectionCase>& paramInfo) { return paramInfo.param.name; });

enum class RunStreamRejection { nullStream, legacyStream, perThreadStream, wrongStream };
using RunStreamParam = std::tuple<RunStreamRejection, uint32_t>;

class EstimatorRunStreamTest : public EstimatorGpuTest,
    public ::testing::WithParamInterface<RunStreamParam> {};

TEST_P(EstimatorRunStreamTest, RejectsBeforeAnyStageOneOrStageTwoSubmission)
{
    const TemporaryMlBasedConfig config{g_options.runtime};
    const auto& testCase = kCases.front();
    const auto [rejection, fallbackGroups] = GetParam();
    CudaStream otherStream;
    const auto exercise = [&](EstimatorTestSession& session) {
        session.launch(false);
        const auto active = session.snapshot();
        session.reset();
        session.poison();
        const auto sentinel = session.snapshot();
        expectPoisonedEstimates(sentinel);
        // CUDA-DET-1.3: intentional negative inputs, never submitted to CUDA.
        cudaStream_t rejectedStream = nullptr;
        switch (rejection) {
        case RunStreamRejection::nullStream: break;
        case RunStreamRejection::legacyStream: rejectedStream = cudaStreamLegacy; break;
        case RunStreamRejection::perThreadStream: rejectedStream = cudaStreamPerThread; break;
        case RunStreamRejection::wrongStream: rejectedStream = otherStream.get(); break;
        }
        expectInvalidEstimatorRun(session.estimator, rejectedStream);
        // Test-only: drain even accidental submissions to rejected default streams.
        checkCu(cuCtxSynchronize(), "rejected run submission drain");
        const auto after = session.snapshot();
        expectIdenticalOutput(sentinel.lsEstimate, after.lsEstimate, "rejected run CE1 sentinel");
        expectIdenticalOutput(sentinel.mmseOutput, after.mmseOutput, "rejected run CE2 sentinel");

        // Keep genuine LS for this check: averaging poisoned LS could reproduce
        // the HEst poison and hide an unintended per-PRG MMSE write.
        session.reset();
        session.launch(false);
        session.poisonOutput();
        const auto secondarySentinel = session.snapshot();
        expectInvalidEstimatorLaunch(session.estimator, rejectedStream,
            &ch_est::IChestStream::launchSecondaryKernels, "launchSecondaryKernels with valid LS");
        checkCu(cuCtxSynchronize(), "rejected secondary submission drain");
        const auto secondaryAfter = session.snapshot();
        expectIdenticalOutput(secondarySentinel.lsEstimate, secondaryAfter.lsEstimate,
                               "rejected secondary LS destination");
        expectIdenticalOutput(secondarySentinel.mmseOutput, secondaryAfter.mmseOutput,
                               "rejected secondary HEst destination");
        // Positive control: valid secondary work must replace the HEst poison,
        // including fallback groups, so a dormant MMSE branch cannot pass.
        session.estimator.chestStream().launchSecondaryKernels(session.validRequest.stream);
        const auto secondaryControl = session.snapshot();
        for (uint32_t group = 0; group < session.validRequest.count; ++group) {
            SCOPED_TRACE("positive secondary control group=" + std::to_string(group));
            const auto output = estimatorGroupOutput(secondaryControl, testCase, group);
            expectEquivalentMmseOutput(estimatorGroupOutput(active, testCase, group), output);
            EXPECT_TRUE(std::all_of(output.begin(), output.end(),
                [](const Complex32 value) { return value.re != 123.0F && value.im != 123.0F; }));
        }
        session.reset();
        session.launch(false);
    };
    static_cast<void>(runSharedStage1AndMmse(g_options.tvDir / testCase.filename, testCase,
        stream->get(), {.factoryConfig = config.path().c_str(), .groups = 2,
         .perPrgGroups = fallbackGroups, .perPrgEnabled = true, .exercise = exercise}));
}

INSTANTIATE_TEST_SUITE_P(NonDefaultStreamContract, EstimatorRunStreamTest,
    ::testing::Combine(
        ::testing::Values(RunStreamRejection::nullStream, RunStreamRejection::legacyStream,
                          RunStreamRejection::perThreadStream, RunStreamRejection::wrongStream),
        ::testing::Values(0U, 1U, 2U))); // All-ML, mixed, all-MMSE; per-PRG groups trigger fallback.

class EstimatorRouteTransitionTest : public EstimatorGpuTest,
    public ::testing::WithParamInterface<EstimatorTestExecution> {};

TEST_P(EstimatorRouteTransitionTest, ReusesEstimatorAndParentAcrossRoutesAndDisableEnable)
{
    validateReusedEstimator(kCases.front(), stream->get(), GetParam());
}

TEST_P(EstimatorRouteTransitionTest, CapacityOverflowPartitionsMlAndVanillaNumericalOracles)
{
    const auto& testCase = kCases[4]; // Genuine 64-PRB 2L CDM TV; no metadata layer slicing.
    constexpr uint32_t kLayers = 2;
    constexpr uint32_t kAdmittedGroups = ch_est::MlBasedBatchAssembler::kMaxSamples / (kLayers * kDmrsSymbols);
    constexpr uint32_t kGroups = kAdmittedGroups + 1U;
    static_assert(kGroups <= MAX_N_USER_GROUPS_SUPPORTED);
    ASSERT_EQ(testCase.nLayers, kLayers);
    const auto tv = g_options.tvDir / testCase.filename;
    const TemporaryMlBasedConfig config{g_options.runtime};

    // Independent estimators, each with one genuine TV group. Vanilla uses
    // identical CP-OFDM/DMRS metadata (not a per-PRG routing override).
    const auto vanilla = runSharedStage1AndMmse(tv, testCase, stream->get());
    const auto ml = runSharedStage1AndMmse(tv, testCase, stream->get(),
        {.factoryConfig = config.path().c_str()});
    const auto vanillaOutput = estimatorGroupOutput(vanilla, testCase, 0);
    const auto mlOutput = estimatorGroupOutput(ml, testCase, 0);
    const auto lsReference = estimatorGroupLs(vanilla, testCase, 0);
    const auto exercise = [&](EstimatorTestSession& session) {
        ASSERT_EQ(session.validRequest.count, kGroups);
        session.reset();
        session.poison();
        expectPoisonedEstimates(session.snapshot());
        session.launch(false);
        const auto actual = session.snapshot();
        // Whole 2L groups consume capacity; both layers of the next group fall
        // back. Compare every RX/subcarrier/DMRS, not just pilots or counters.
        for (uint32_t group = 0; group < kGroups; ++group) {
            SCOPED_TRACE("capacity group=" + std::to_string(group));
            expectIdenticalOutput(lsReference, estimatorGroupLs(actual, testCase, group),
                                   "capacity CE1 destination");
            const auto output = estimatorGroupOutput(actual, testCase, group);
            if (group < kAdmittedGroups) {
                expectIdenticalOutput(mlOutput, output, "capacity-admitted ML destination");
            } else {
                // MMSE delay atomics permit 1e-5 absolute + 1e-4 relative
                // component error in FP32; ML and CE1 comparisons remain exact.
                expectEquivalentMmseOutput(vanillaOutput, output);
            }
        }
        if (GetParam() != EstimatorTestExecution::stream) {
            expectMmseNodeRoute(session, true, false);
        }
    };
    static_cast<void>(runSharedStage1AndMmse(tv, testCase, stream->get(),
        {.factoryConfig = config.path().c_str(), .groups = kGroups,
         .execution = GetParam(), .exercise = exercise}));
    // The 14-sample hole is exercised through the assembler and adapter by
    // EstimatorGpuTest.CapacityHoleRejectsWholeGroupThenAdmitsLaterLayer.
}

TEST_P(EstimatorRouteTransitionTest, EarlyHarqSubslotThenFullslotRewritesEveryFallbackOccasion)
{
    const auto& testCase = kCases.front();
    const auto tv = g_options.tvDir / testCase.filename;
    const TemporaryMlBasedConfig config{g_options.runtime};
    // Independent vanilla fullslot run, with no EH and no ML factory.
    const auto reference = runSharedStage1AndMmse(tv, testCase, stream->get(),
        {.perPrgGroups = 1, .perPrgEnabled = true});
    // Independently run vanilla EH and retain only the first DMRS occasion,
    // which is the sole HEst plane written before the full-slot rewrite.
    std::vector<Complex32> subslotReference;
    const auto retainSubslot = [&](const SharedStageResults& result) {
        subslotReference = estimatorGroupOutput(result, testCase, 0, 1);
    };
    static_cast<void>(runSharedStage1AndMmse(tv, testCase, stream->get(),
        {.perPrgGroups = 1, .perPrgEnabled = true, .earlyHarq = true,
         .inspectSubslot = retainSubslot}));
    ASSERT_FALSE(subslotReference.empty());
    EXPECT_TRUE(std::any_of(subslotReference.begin(), subslotReference.end(), [](const Complex32 value) {
        return value.re != 0.0F || value.im != 0.0F;
    })) << "Vanilla sub-slot CE2 must write a nonzero estimate";
    uint32_t subslotChecks{};
    const auto checkSubslot = [&](const SharedStageResults& result) {
        ++subslotChecks;
        expectEquivalentMmseOutput(subslotReference, estimatorGroupOutput(result, testCase, 0, 1));
    };
    const auto actual = runSharedStage1AndMmse(tv, testCase, stream->get(),
        {.factoryConfig = config.path().c_str(), .perPrgGroups = 1,
         .perPrgEnabled = true, .execution = GetParam(), .earlyHarq = true,
         .inspectSubslot = checkSubslot});
    EXPECT_EQ(subslotChecks, 1U);
    expectEquivalentMmseOutput(estimatorGroupOutput(reference, testCase, 0),
                               estimatorGroupOutput(actual, testCase, 0));
}

TEST_F(EstimatorGpuTest, EarlyHarqAssemblerSelectsFirstOccasionAcrossAllPlansAndResetsEmptySlots)
{
    std::array<PreparedMlBasedCase, ch_est::kMlBasedPlanCount> cases{
        prepareMlBasedPlanCase(kCases[3], 0, stream->get()),
        prepareMlBasedPlanCase(kCases[5], 1, stream->get()),
        prepareMlBasedPlanCase(kCases[3], 2, stream->get()),
        prepareMlBasedPlanCase(kCases[5], 3, stream->get())};
    std::array<cuphyPuschRxUeGrpPrms_t, ch_est::kMlBasedPlanCount> groups{};
    for (std::size_t plan = 0; plan < cases.size(); ++plan) {
        groups[plan] = cases[plan].ueGroup;
    }
    ch_est::MlBasedBatchAssembler assembler{ch_est::MlBasedBatchAssembler::kMaxSamples};
    std::array<ch_est::MlBasedBatchAssembler::PlanSpec, ch_est::kMlBasedPlanCount> plans{};
    for (std::size_t plan = 0; plan < plans.size(); ++plan) {
        plans[plan] = {mlbased::kPlanMaxPrbs[plan], mlbased::kPlanFrequencyExtents[plan]};
    }
    ASSERT_EQ(assembler.configurePlanTable(plans), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(assembler.initializeUploadGraphs(stream->get()), CUPHY_STATUS_SUCCESS);
    for (const bool empty : {false, true, false}) {
        ASSERT_EQ(assembler.setup(groups, empty ? 0U : groups.size(), stream->get()), CUPHY_STATUS_SUCCESS);
        ch_est::MlBasedSlotStaging staging{};
        checkCu(cuStreamSynchronize(driverStream(stream->get())), "early staging upload");
        checkCu(cuMemcpyDtoH(&staging, devicePointer(assembler.stagingDevice()), sizeof(staging)),
            "early staging download");
        EXPECT_EQ(staging.activePlanMask, empty ? 0U : (1U << ch_est::kMlBasedPlanCount) - 1U);
        EXPECT_EQ(assembler.routingMetrics().mmseGroups, 0U);
        for (uint32_t plan = 0; plan < ch_est::kMlBasedPlanCount; ++plan) {
            const uint32_t layers = empty ? 0U : groups[plan].nLayers;
            ASSERT_EQ(staging.firstOccasionCount[plan], layers);
            EXPECT_EQ(staging.planCount[plan], 2 * layers);
            for (uint32_t layer = 0; layer < layers; ++layer) {
                const auto index = staging.firstOccasionIndices[staging.planOffset[plan] + layer];
                ASSERT_LT(index, staging.activeLen);
                EXPECT_EQ(staging.descs[index].dmrs_sym_first, 0);
                EXPECT_EQ(staging.descs[index].layer_idx, layer);
                EXPECT_EQ(staging.descs[index].n_dmrs_syms, 1);
            }
        }
    }
}

#ifdef ML_CHEST_FAILURE_RUNTIME_PATH
TEST_F(EstimatorGpuTest, SlotPathSubmitsNoModelWorkAndCaptureFailureRejectsInit)
{
    auto p0 = prepareMlBasedPlanCase(kCases[0], 0, stream->get());
    auto p1 = prepareMlBasedPlanCase(kCases[1], 1, stream->get());
    auto p2 = prepareMlBasedPlanCase(kCases[2], 2, stream->get());
    auto p3 = prepareMlBasedPlanCase(kCases[3], 3, stream->get());
    const std::vector<PreparedMlBasedCase*> batch{&p0, &p1, &p2, &p3};
    const auto closeLibrary = [](void* library) { static_cast<void>(dlclose(library)); };
    std::unique_ptr<void, decltype(closeLibrary)> library{
        dlopen(ML_CHEST_FAILURE_RUNTIME_PATH, RTLD_NOW | RTLD_LOCAL), closeLibrary};
    ASSERT_NE(library.get(), nullptr) << dlerror();
    using FailFunction = void (*)(uint32_t);
    void* symbol = dlsym(library.get(), "mlbasedTestFailSubmission");
    ASSERT_NE(symbol, nullptr) << dlerror();
    FailFunction failSubmission{};
    static_assert(sizeof(failSubmission) == sizeof(symbol));
    std::memcpy(&failSubmission, &symbol, sizeof(failSubmission));
    using CountFunction = uint64_t (*)();
    symbol = dlsym(library.get(), "mlbasedTestSubmissionCount");
    ASSERT_NE(symbol, nullptr) << dlerror();
    CountFunction submissionCount{};
    static_assert(sizeof(submissionCount) == sizeof(symbol));
    std::memcpy(&submissionCount, &symbol, sizeof(submissionCount));
    using PathFunction = const char* (*)();
    symbol = dlsym(library.get(), "mlbasedTestRealRuntimePath");
    ASSERT_NE(symbol, nullptr) << dlerror();
    PathFunction runtimePath{};
    static_assert(sizeof(runtimePath) == sizeof(symbol));
    std::memcpy(&runtimePath, &symbol, sizeof(runtimePath));
    const auto resetFailure = gsl_lite::finally([failSubmission] {
        failSubmission(std::numeric_limits<uint32_t>::max());
    });
    ch_est::MlBasedChestAdapter referenceAdapter;
    ASSERT_EQ(referenceAdapter.init(runtimePath(), ch_est::MlBasedBatchAssembler::kMaxSamples,
                                    {}, {}, stream->get()), CUPHY_STATUS_SUCCESS);
    const auto expected = runMlBasedBatch(referenceAdapter, stream->get(), batch);
    ASSERT_EQ(expected.size(), batch.size());

    // Model submission happens only while init() captures the plan graphs; a
    // later runtime failure cannot reach the slot path, which launches the
    // pre-instantiated slot executable.
    ch_est::MlBasedChestAdapter adapter;
    const auto beforeInit = submissionCount();
    ASSERT_EQ(adapter.init(ML_CHEST_FAILURE_RUNTIME_PATH, ch_est::MlBasedBatchAssembler::kMaxSamples,
                           {}, {}, stream->get()), CUPHY_STATUS_SUCCESS);
    const auto capturedSubmissions = submissionCount();
    ASSERT_GT(capturedSubmissions, beforeInit) << "initialization must exercise the proxy";
    for (uint32_t plan = 0; plan < ch_est::kMlBasedPlanCount; ++plan) {
        SCOPED_TRACE("runtime failure injection for plan " + std::to_string(plan));
        failSubmission(plan);
        ASSERT_EQ(adapter.captureGraph(stream->get()), CUPHY_STATUS_SUCCESS);
        EXPECT_EQ(submissionCount(), capturedSubmissions);
        for (const bool capturedGraph : {false, true}) {
            SCOPED_TRACE(capturedGraph ? "parent graph replay" : "slot executable replay");
            const auto outputs = runMlBasedBatch(adapter, stream->get(), batch, capturedGraph);
            EXPECT_EQ(submissionCount(), capturedSubmissions)
                << "slot setup and replay must not call mlbasedRun";
            ASSERT_EQ(outputs.size(), expected.size());
            for (std::size_t index = 0; index < outputs.size(); ++index) {
                expectIdenticalOutput(expected[index], outputs[index], "slot path after runtime failure injection");
            }
            EXPECT_EQ(adapter.validateRunStream(stream->get()), CUPHY_STATUS_SUCCESS);
        }
    }

    // A capture failure leaves an uninitialized adapter that rejects slot work.
    std::array<cuphyPuschRxUeGrpPrms_t, ch_est::kMlBasedPlanCount> groups{
        p0.ueGroup, p1.ueGroup, p2.ueGroup, p3.ueGroup};
    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> hostGroups{groups.data(), groups.size()};
    for (uint32_t plan = 0; plan < ch_est::kMlBasedPlanCount; ++plan) {
        SCOPED_TRACE("initialization failure for plan " + std::to_string(plan));
        failSubmission(plan);
        ch_est::MlBasedChestAdapter failed;
        const auto beforeFailedInit = submissionCount();
        EXPECT_EQ(failed.init(ML_CHEST_FAILURE_RUNTIME_PATH, ch_est::MlBasedBatchAssembler::kMaxSamples,
                              {}, {}, stream->get()), CUPHY_STATUS_INTERNAL_ERROR);
        EXPECT_GT(submissionCount(), beforeFailedInit) << "failed initialization must exercise the proxy";
        EXPECT_EQ(failed.setup(hostGroups, {}, groups.size(), stream->get()), CUPHY_STATUS_INVALID_ARGUMENT);
        EXPECT_EQ(failed.run(stream->get()), CUPHY_STATUS_INVALID_ARGUMENT);
        // Teardown must destroy each partially captured graph exactly once;
        // run this test under memcheck to catch invalid graph API calls.
    }
}
#endif

TEST_F(EstimatorGpuTest, ParallelStreamsOrderLsAndJoinQueuedEarlyHarqAndFullslot)
{
    ch_est::MlBasedChestAdapter adapter;
    ASSERT_EQ(adapter.init(g_options.runtime.string(), ch_est::MlBasedBatchAssembler::kMaxSamples,
                           {}, {}, stream->get()), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(adapter.captureGraph(stream->get()), CUPHY_STATUS_SUCCESS);
    std::array<PreparedMlBasedCase, ch_est::kMlBasedPlanCount> prepared{
        prepareMlBasedPlanCase(kCases[0], 0, stream->get()),
        prepareMlBasedPlanCase(kCases[4], 1, stream->get()),
        prepareMlBasedPlanCase(kCases[7], 2, stream->get()),
        prepareMlBasedPlanCase(kCases[5], 3, stream->get())};
    std::vector<PreparedMlBasedCase*> batch;
    std::vector<cuphyPuschRxUeGrpPrms_t> groups;
    std::array<std::unique_ptr<DeviceBuffer>, ch_est::kMlBasedPlanCount> lsSources;
    std::array<std::unique_ptr<DeviceBuffer>, ch_est::kMlBasedPlanCount> earlySnapshots;
    std::array<std::unique_ptr<DeviceBuffer>, ch_est::kMlBasedPlanCount> fullSnapshots;
    for (std::size_t plan = 0; plan < prepared.size(); ++plan) {
        auto& sample = prepared[plan];
        batch.push_back(&sample);
        groups.push_back(sample.ueGroup);
        lsSources[plan] = std::make_unique<DeviceBuffer>(sample.lsDevice->bytes());
        earlySnapshots[plan] = std::make_unique<DeviceBuffer>(sample.outputDevice->bytes());
        fullSnapshots[plan] = std::make_unique<DeviceBuffer>(sample.outputDevice->bytes());
        checkCu(cuMemcpyDtoD(lsSources[plan]->device(), sample.lsDevice->device(), sample.lsDevice->bytes()),
                "stream producer source");
    }
    const auto reference = runMlBasedBatch(adapter, stream->get(), batch, true);
    ASSERT_EQ(reference.size(), prepared.size());
    const auto poisonLs = [&] {
        // Finite stale-slot data keeps the negative oracle independent of NaN handling.
        for (auto& sample : prepared) {
            checkCu(cuMemsetD32Async(sample.lsDevice->device(), 0x42f60000U,
                sample.lsDevice->bytes() / sizeof(float), driverStream(stream->get())),
                "poison previous-slot LS with 123.0f");
        }
        checkCu(cuStreamSynchronize(driverStream(stream->get())), "finish stale LS poisoning before gate");
    };
    poisonLs();
    ch_est::MlBasedChestAdapter staleAdapter;
    ASSERT_EQ(staleAdapter.init(g_options.runtime.string(), ch_est::MlBasedBatchAssembler::kMaxSamples,
                               {}, {}, stream->get()), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(staleAdapter.captureGraph(stream->get()), CUPHY_STATUS_SUCCESS);
    const auto staleReference = runMlBasedBatch(staleAdapter, stream->get(), batch, true);
    ASSERT_EQ(staleReference.size(), reference.size());
    for (std::size_t plan = 0; plan < prepared.size(); ++plan) {
        ASSERT_EQ(staleReference[plan].size(), reference[plan].size());
        bool firstOccasionDiffers = false;
        for (std::size_t index = 0; index < reference[plan].size(); index += kDmrsSymbols) {
            const auto stale = staleReference[plan][index];
            ASSERT_TRUE(std::isfinite(stale.re) && std::isfinite(stale.im));
            firstOccasionDiffers |= stale.re != reference[plan][index].re
                || stale.im != reference[plan][index].im;
        }
        ASSERT_TRUE(firstOccasionDiffers) << "stale LS must change the first-occasion oracle, plan=" << plan;
    }
    const gsl_lite::span<cuphyPuschRxUeGrpPrms_t> hostGroups{groups.data(), groups.size()};
    ASSERT_EQ(adapter.setup(hostGroups, {}, groups.size(), stream->get()), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(adapter.activePlanMask(), (1U << ch_est::kMlBasedPlanCount) - 1U);
    poisonLs();
    {
        // Hold the producer so missing readiness waits or downstream joins cannot
        // be masked by the GPU finishing before host-side submission completes.
        CallerStreamGate gate{stream->get()};
        for (std::size_t plan = 0; plan < prepared.size(); ++plan) {
            auto& sample = prepared[plan];
            checkCu(cuMemsetD8Async(sample.outputDevice->device(), 0, sample.outputDevice->bytes(),
                                   driverStream(stream->get())), "stream output reset");
            checkCu(cuMemcpyDtoDAsync(sample.lsDevice->device(), lsSources[plan]->device(),
                                     sample.lsDevice->bytes(), driverStream(stream->get())),
                    "queued LS producer");
        }
        ASSERT_EQ(adapter.run(stream->get(), ch_est::MlBasedSamplePhase::firstOccasion), CUPHY_STATUS_SUCCESS);
        for (std::size_t plan = 0; plan < prepared.size(); ++plan) {
            checkCu(cuMemcpyDtoDAsync(earlySnapshots[plan]->device(), prepared[plan].outputDevice->device(),
                                     earlySnapshots[plan]->bytes(), driverStream(stream->get())),
                    "queued Early-HARQ consumer");
        }
        // No CPU synchronization between phases; buffers must be serialized by
        // caller-stream joins, not by rejecting this second invocation.
        ASSERT_EQ(adapter.run(stream->get()), CUPHY_STATUS_SUCCESS);
        for (std::size_t plan = 0; plan < prepared.size(); ++plan) {
            checkCu(cuMemcpyDtoDAsync(fullSnapshots[plan]->device(), prepared[plan].outputDevice->device(),
                                     fullSnapshots[plan]->bytes(), driverStream(stream->get())),
                    "queued full-slot consumer");
        }
        EXPECT_EQ(adapter.setup(hostGroups, {}, groups.size(), stream->get()), CUPHY_STATUS_INVALID_ARGUMENT);
    }
    for (std::size_t plan = 0; plan < prepared.size(); ++plan) {
        std::vector<Complex32> early(prepared[plan].outputElementCount);
        std::vector<Complex32> full(early.size());
        checkCu(cuMemcpyDtoH(early.data(), earlySnapshots[plan]->device(), earlySnapshots[plan]->bytes()),
                "Early-HARQ consumer download");
        checkCu(cuMemcpyDtoH(full.data(), fullSnapshots[plan]->device(), fullSnapshots[plan]->bytes()),
                "full-slot consumer download");
        expectIdenticalOutput(reference[plan], full, "joined full-slot stream output");
        for (std::size_t index = 0; index < early.size(); ++index) {
            const Complex32 expected = index % kDmrsSymbols == 0 ? reference[plan][index] : Complex32{};
            EXPECT_EQ(early[index].re, expected.re) << "plan=" << plan << " index=" << index;
            EXPECT_EQ(early[index].im, expected.im) << "plan=" << plan << " index=" << index;
        }
    }
    EXPECT_EQ(adapter.setup(hostGroups, {}, groups.size(), stream->get()), CUPHY_STATUS_SUCCESS);
}

TEST_P(EstimatorRouteTransitionTest, EarlyHarqMlUsesOnlyReadyOccasionThenRewritesFullslot)
{
    const TemporaryMlBasedConfig config{g_options.runtime};
    // Narrow/full-band 1L and CDM/FDM 2L use independent full-slot ML references.
    for (const auto& testCase : kCases) {
        SCOPED_TRACE(testCase.filename);
        const auto tv = g_options.tvDir / testCase.filename;
        for (const bool mixed : {false, true}) {
            SCOPED_TRACE(mixed ? "mixed MMSE/ML" : "ML only");
            const uint32_t fallbackGroups = mixed ? 1U : 0U;
            const uint32_t mlGroup = fallbackGroups;
            const auto reference = runSharedStage1AndMmse(tv, testCase, stream->get(),
                {.factoryConfig = config.path().c_str(), .groups = 2,
                 .perPrgGroups = fallbackGroups, .perPrgEnabled = mixed});
            std::vector<Complex32> vanillaEarlyGroup0;
            std::vector<Complex32> vanillaFullGroup0;
            if (mixed) {
                // No ML factory in either oracle: group zero uses genuine per-PRG MMSE.
                const auto vanillaFull = runSharedStage1AndMmse(tv, testCase, stream->get(),
                    {.perPrgGroups = 1, .perPrgEnabled = true});
                vanillaFullGroup0 = estimatorGroupOutput(vanillaFull, testCase, 0);
                const auto retainEarly = [&](const SharedStageResults& result) {
                    vanillaEarlyGroup0 = estimatorGroupOutput(result, testCase, 0, 1);
                };
                static_cast<void>(runSharedStage1AndMmse(tv, testCase, stream->get(),
                    {.perPrgGroups = 1, .perPrgEnabled = true, .earlyHarq = true,
                     .inspectSubslot = retainEarly}));
                ASSERT_FALSE(vanillaEarlyGroup0.empty());
                ASSERT_FALSE(vanillaFullGroup0.empty());
            }
            uint32_t checks{};
            const auto inspect = [&](const SharedStageResults& early) {
                ++checks;
                if (mixed) {
                    expectEquivalentMmseOutput(vanillaEarlyGroup0,
                        estimatorGroupOutput(early, testCase, 0, 1));
                }
                expectIdenticalOutput(estimatorGroupOutput(reference, testCase, mlGroup, 1),
                    estimatorGroupOutput(early, testCase, mlGroup, 1), "Early-HARQ ML first occasion");
                for (uint32_t rx = 0; rx < kRxAntennas; ++rx) {
                    for (uint32_t layer = 0; layer < testCase.nLayers; ++layer) {
                        for (uint32_t sc = 0; sc < static_cast<uint32_t>(testCase.nPrb) * 12U; ++sc) {
                            const auto value = early.mmseOutput.at(stridedIndex(
                                rx + mlGroup * kRxAntennas, layer, sc, 1, early.mmseStrides));
                            EXPECT_EQ(value.re, 123.0F);
                            EXPECT_EQ(value.im, 123.0F);
                        }
                    }
                }
            };
            const auto actual = runSharedStage1AndMmse(tv, testCase, stream->get(),
                {.factoryConfig = config.path().c_str(), .groups = 2,
                 .perPrgGroups = fallbackGroups, .perPrgEnabled = mixed,
                 .execution = GetParam(), .earlyHarq = true, .poisonUnreadyLs = true,
                 .inspectSubslot = inspect});
            EXPECT_EQ(checks, 1U);
            if (mixed) {
                expectEquivalentMmseOutput(vanillaFullGroup0,
                    estimatorGroupOutput(actual, testCase, 0));
            }
            expectIdenticalOutput(estimatorGroupOutput(reference, testCase, mlGroup),
                estimatorGroupOutput(actual, testCase, mlGroup), "Full-slot ML after Early HARQ");
        }
    }
}

INSTANTIATE_TEST_SUITE_P(ExecutionModes, EstimatorRouteTransitionTest,
    ::testing::Values(EstimatorTestExecution::stream, EstimatorTestExecution::graph,
                      EstimatorTestExecution::deviceGraph));

struct FallbackFamilyCase final {
    const char* name;
    std::size_t caseIndex;
    bool fp16Rx;
    bool fp16Output;
    bool dftPipeline;
    bool perPrg;
};

constexpr std::array<FallbackFamilyCase, 6> kFallbackFamilies{{
    {"Narrow1LayerPerPrg", 0, true, false, false, true},
    {"Wide1LayerPerPrg", 3, true, false, false, true},
    {"TwoLayerCdmPerPrg", 4, true, false, false, true},
    {"TwoLayerFdmPerPrg", 7, true, false, false, true},
    {"Fp16Output", 4, true, true, false, false},
    {"Fp32RxCpOfdmInDftPipeline", 6, false, false, true, true},
}};

class EstimatorFallbackFamilyTest : public EstimatorGpuTest,
    public ::testing::WithParamInterface<FallbackFamilyCase> {};

TEST_P(EstimatorFallbackFamilyTest, MatchesIndependentVanillaAcrossExecutionModes)
{
    const auto family = GetParam();
    const auto& testCase = kCases[family.caseIndex];
    const auto tv = g_options.tvDir / testCase.filename;
    const TemporaryMlBasedConfig config{g_options.runtime};
    EstimatorTestOptions options;
    options.perPrgGroups = family.perPrg ? 1U : 0U;
    options.perPrgEnabled = family.perPrg;
    options.fp16DataRx = family.fp16Rx;
    options.fp16Output = family.fp16Output;
    options.dftPipelineEnabled = family.dftPipeline;
    const auto reference = runSharedStage1AndMmse(tv, testCase, stream->get(), options);
    options.factoryConfig = config.path().c_str();
    for (const auto mode : {EstimatorTestExecution::stream, EstimatorTestExecution::graph,
                            EstimatorTestExecution::deviceGraph}) {
        SCOPED_TRACE(static_cast<int>(mode));
        options.execution = mode;
        const auto actual = runSharedStage1AndMmse(tv, testCase, stream->get(), options);
        expectEquivalentMmseOutput(estimatorGroupOutput(reference, testCase, 0),
                                   estimatorGroupOutput(actual, testCase, 0), family.fp16Output);
    }
}

INSTANTIATE_TEST_SUITE_P(ConventionalFamilies, EstimatorFallbackFamilyTest,
    ::testing::ValuesIn(kFallbackFamilies),
    [](const ::testing::TestParamInfo<FallbackFamilyCase>& paramInfo) { return paramInfo.param.name; });

[[nodiscard]] bool startsWith(const std::string_view value, const std::string_view prefix)
{
    return value.size() >= prefix.size() && value.substr(0, prefix.size()) == prefix;
}

[[nodiscard]] double parseDouble(const std::string& text, const std::string_view option)
{
    std::size_t consumed = 0;
    const double result = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(result)) {
        throw std::runtime_error(std::string{option} + " requires a finite number");
    }
    return result;
}

[[nodiscard]] int parseInt(const std::string& text, const std::string_view option)
{
    std::size_t consumed = 0;
    const int result = std::stoi(text, &consumed);
    if (consumed != text.size()) {
        throw std::runtime_error(std::string{option} + " requires an integer");
    }
    return result;
}

[[nodiscard]] std::string optionValue(const int argc,
                                      char** argv,
                                      int& index,
                                      const std::string_view option)
{
    if (index + 1 >= argc) {
        throw std::runtime_error(std::string{option} + " requires a value");
    }
    return argv[++index];
}

void printUsage(const char* executable)
{
    std::cout
        << "Usage: " << executable << " --mlbased-runtime PATH --mlbased-tv-dir DIR [options]\n"
        << "\n"
        << "Options:\n"
        << "  --mlbased-runtime PATH       libml_chest_runtime shared library\n"
        << "  --mlbased-tv-dir DIR         directory containing the eight ML-based ChEst HDF5 TVs\n"
        << "  --mlbased-output-dir DIR     write per-case ML-based ChEst tensors and metrics as HDF5\n"
        << "  --mlbased-max-nmse-db VALUE  maximum normalized MSE in dB (default -20)\n"
        << "  --mlbased-gpu INDEX          CUDA device index (default 0)\n"
        << "  --mlbased-help               show this help\n"
        << "\n"
        << "Paths may also be supplied with MLBASED_RUNTIME, MLBASED_TV_DIR, and MLBASED_OUTPUT_DIR.\n";
}

[[nodiscard]] bool parseOptions(int& argc, char** argv)
{
    if (const char* runtime = std::getenv("MLBASED_RUNTIME")) {
        g_options.runtime = runtime;
    }
    if (const char* tvDir = std::getenv("MLBASED_TV_DIR")) {
        g_options.tvDir = tvDir;
    }
    if (const char* outputDir = std::getenv("MLBASED_OUTPUT_DIR")) {
        g_options.outputDir = outputDir;
    }
    if (const char* maxNmse = std::getenv("MLBASED_MAX_NMSE_DB")) {
        g_options.maxNmseDb = parseDouble(maxNmse, "MLBASED_MAX_NMSE_DB");
    }
    if (const char* gpu = std::getenv("MLBASED_GPU")) {
        g_options.gpu = parseInt(gpu, "MLBASED_GPU");
    }

    int writeIndex = 1;
    for (int readIndex = 1; readIndex < argc; ++readIndex) {
        const std::string argument = argv[readIndex];
        if (argument == "--mlbased-help") {
            printUsage(argv[0]);
            return false;
        }
        if (argument == "--mlbased-runtime") {
            g_options.runtime = optionValue(argc, argv, readIndex, argument);
        } else if (startsWith(argument, "--mlbased-runtime=")) {
            g_options.runtime = argument.substr(std::string{"--mlbased-runtime="}.size());
        } else if (argument == "--mlbased-tv-dir") {
            g_options.tvDir = optionValue(argc, argv, readIndex, argument);
        } else if (startsWith(argument, "--mlbased-tv-dir=")) {
            g_options.tvDir = argument.substr(std::string{"--mlbased-tv-dir="}.size());
        } else if (argument == "--mlbased-output-dir") {
            g_options.outputDir = optionValue(argc, argv, readIndex, argument);
        } else if (startsWith(argument, "--mlbased-output-dir=")) {
            g_options.outputDir = argument.substr(std::string{"--mlbased-output-dir="}.size());
        } else if (argument == "--mlbased-max-nmse-db") {
            g_options.maxNmseDb = parseDouble(
                optionValue(argc, argv, readIndex, argument), argument);
        } else if (startsWith(argument, "--mlbased-max-nmse-db=")) {
            g_options.maxNmseDb = parseDouble(
                argument.substr(std::string{"--mlbased-max-nmse-db="}.size()),
                "--mlbased-max-nmse-db");
        } else if (argument == "--mlbased-gpu") {
            g_options.gpu = parseInt(optionValue(argc, argv, readIndex, argument), argument);
        } else if (startsWith(argument, "--mlbased-gpu=")) {
            g_options.gpu = parseInt(
                argument.substr(std::string{"--mlbased-gpu="}.size()), "--mlbased-gpu");
        } else if (startsWith(argument, "--mlbased-")) {
            throw std::runtime_error("unknown ML-based ChEst option: " + argument);
        } else {
            argv[writeIndex++] = argv[readIndex];
        }
    }
    argc = writeIndex;
    return true;
}

void preflight()
{
    if (g_options.runtime.empty()) {
        throw std::runtime_error("--mlbased-runtime or MLBASED_RUNTIME is required");
    }
    if (!std::filesystem::is_regular_file(g_options.runtime)) {
        throw std::runtime_error("ML-based ChEst runtime does not exist: " + g_options.runtime.string());
    }
    if (g_options.tvDir.empty()) {
        throw std::runtime_error("--mlbased-tv-dir or MLBASED_TV_DIR is required");
    }
    if (!std::filesystem::is_directory(g_options.tvDir)) {
        throw std::runtime_error("ML-based ChEst TV directory does not exist: " + g_options.tvDir.string());
    }
    if (g_options.gpu < 0) {
        throw std::runtime_error("--mlbased-gpu must be non-negative");
    }
    if (!g_options.outputDir.empty()) {
        std::error_code error;
        const bool outputExists = std::filesystem::exists(g_options.outputDir, error);
        if (error) {
            throw std::runtime_error(
                "cannot inspect ML-based ChEst output directory: " + g_options.outputDir.string());
        }
        if (outputExists && !std::filesystem::is_directory(g_options.outputDir, error)) {
            throw std::runtime_error(
                "ML-based ChEst output path is not a directory: " + g_options.outputDir.string());
        }
        if (!outputExists && !std::filesystem::create_directories(g_options.outputDir, error)) {
            throw std::runtime_error(
                "cannot create ML-based ChEst output directory: " + g_options.outputDir.string());
        }
        if (error) {
            throw std::runtime_error(
                "cannot prepare ML-based ChEst output directory: " + g_options.outputDir.string());
        }
    }
    for (const MlBasedCase& testCase : kCases) {
        const std::filesystem::path path = g_options.tvDir / testCase.filename;
        if (!std::filesystem::is_regular_file(path)) {
            throw std::runtime_error("missing ML-based ChEst TV: " + path.string());
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (!parseOptions(argc, argv)) {
            return 0;
        }
        preflight();
    } catch (const std::exception& error) {
        std::cerr << "ML-based ChEst validation preflight failed: " << error.what() << '\n';
        printUsage(argv[0]);
        return 2;
    }

    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
