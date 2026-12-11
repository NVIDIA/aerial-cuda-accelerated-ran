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
 #include <cctype>
 #include <cmath>
 #include <complex>
 #include <cstddef>
 #include <cstdint>
 #include <cstdlib>
 #include <filesystem>
 #include <iomanip>
 #include <iostream>
 #include <limits>
 #include <sstream>
 #include <span>
 #include <stdexcept>
 #include <string>
 #include <string_view>
 #include <system_error>
 #include <utility>
 #include <vector>

 #include <cuda_fp16.h>
 #include <cuda.h>
 #include <gtest/gtest.h>
 #include <hdf5.h>

 #include "cuphy.hpp"
 #include "ml_bfw/ml_bfw_model.h"
 #include "bfc/bfw_module.hpp"

 namespace {

 constexpr uint32_t kAntennas = ML_BFW_MODEL_GNB_ANT;
 constexpr uint32_t kPrgGroupSpan = 137;
 constexpr uint8_t kCompressionBits = 9;
 constexpr float kBeta = 16384.0F;
 constexpr uint8_t kNormalizationSelector = 0;
 constexpr hid_t kEntireDataspace{};
 constexpr uint32_t kBfpPayloadBytes = 2 * kAntennas * kCompressionBits / 8;
 constexpr uint32_t kBfpBundleBytes = 1 + kBfpPayloadBytes;

 struct Complex32 final {
     float re;
     float im;
 };

 static_assert(sizeof(Complex32) == 2 * sizeof(float));
 static_assert(kAntennas % 4 == 0);

 struct Options final {
     std::filesystem::path runtime;
     std::filesystem::path tvDir;
     std::filesystem::path outputDir;
     double snrDb{0.0};
     double noiseVariance{1.0};
     double rzfLambda{0.01};
     int gpu{};
     bool skipMissingAssets{};
 };

 Options g_options;
 std::vector<std::filesystem::path> g_tvFiles;

 class MissingAssetError final : public std::runtime_error {
 public:
     using std::runtime_error::runtime_error;
 };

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

 class CudaStream final {
 public:
     CudaStream()
     {
         const CUresult status = cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING);
         if (status != CUDA_SUCCESS) {
             const char* message = nullptr;
             cuGetErrorString(status, &message);
             throw std::runtime_error(std::string{"cuStreamCreate failed: "}
                                      + (message != nullptr ? message : "unknown CUDA error"));
         }
     }

     ~CudaStream()
     {
         if (m_stream != nullptr) {
             static_cast<void>(cuStreamDestroy(m_stream));
         }
     }

     CudaStream(const CudaStream&) = delete;
     CudaStream& operator=(const CudaStream&) = delete;
     [[nodiscard]] CUstream get() const noexcept { return m_stream; }

 private:
     CUstream m_stream{};
 };

 class CudaPrimaryContext final {
 public:
     explicit CudaPrimaryContext(const int ordinal)
     {
         CUresult status = cuDeviceGet(&m_device, ordinal);
         if (status == CUDA_SUCCESS) {
             status = cuDevicePrimaryCtxRetain(&m_context, m_device);
         }
         if (status == CUDA_SUCCESS) {
             status = cuCtxSetCurrent(m_context);
         }
         if (status != CUDA_SUCCESS) {
             const char* message = nullptr;
             cuGetErrorString(status, &message);
             if (m_context != nullptr) {
                 static_cast<void>(cuDevicePrimaryCtxRelease(m_device));
                 m_context = nullptr;
             }
             throw std::runtime_error(std::string{"CUDA context setup failed: "}
                                      + (message != nullptr ? message : "unknown CUDA error"));
         }
     }

     ~CudaPrimaryContext()
     {
         if (m_context != nullptr) {
             static_cast<void>(cuDevicePrimaryCtxRelease(m_device));
         }
     }

     CudaPrimaryContext(const CudaPrimaryContext&) = delete;
     CudaPrimaryContext& operator=(const CudaPrimaryContext&) = delete;

 private:
     CUdevice m_device{};
     CUcontext m_context{};
 };

 class CudaBuffer final {
 public:
     explicit CudaBuffer(const std::size_t bytes) : m_bytes{bytes}
     {
         const CUresult status = cuMemAlloc(&m_address, bytes);
         if (status != CUDA_SUCCESS) {
             const char* message = nullptr;
             cuGetErrorString(status, &message);
             throw std::runtime_error(std::string{"cuMemAlloc failed: "}
                                      + (message != nullptr ? message : "unknown CUDA error"));
         }
     }

     ~CudaBuffer()
     {
         if (m_address != 0) {
             static_cast<void>(cuMemFree(m_address));
         }
     }

     CudaBuffer(const CudaBuffer&) = delete;
     CudaBuffer& operator=(const CudaBuffer&) = delete;
     CudaBuffer(CudaBuffer&& other) noexcept
         : m_address{std::exchange(other.m_address, 0)},
           m_bytes{std::exchange(other.m_bytes, 0)}
     {
     }
     CudaBuffer& operator=(CudaBuffer&& other) noexcept
     {
         if (this != &other) {
             if (m_address != 0) {
                 static_cast<void>(cuMemFree(m_address));
             }
             m_address = std::exchange(other.m_address, 0);
             m_bytes = std::exchange(other.m_bytes, 0);
         }
         return *this;
     }

     [[nodiscard]] void* address() const noexcept
     {
         return reinterpret_cast<void*>(m_address);
     }
     [[nodiscard]] std::size_t size() const noexcept { return m_bytes; }

 private:
     CUdeviceptr m_address{};
     std::size_t m_bytes{};
 };

 [[noreturn]] void throwHdf5Error(const std::filesystem::path& path,
                                  const std::string_view object,
                                  const std::string_view operation)
 {
     std::ostringstream message;
     message << "HDF5 " << operation << " failed for '" << object << "' in " << path;
     throw std::runtime_error(message.str());
 }

 [[nodiscard]] uint32_t readUintAttribute(const hid_t object,
                                          const std::filesystem::path& path,
                                          const char* name)
 {
     H5Handle attribute{H5Aopen(object, name, H5P_DEFAULT), H5Aclose};
     uint32_t value{};
     if (!attribute || H5Aread(attribute.get(), H5T_NATIVE_UINT32, &value) < 0) {
         throwHdf5Error(path, name, "attribute read");
     }
     return value;
 }

 [[nodiscard]] H5Handle createComplexMemoryType(const hid_t fileType,
                                                const std::filesystem::path& path,
                                                const std::string_view datasetName)
 {
     if (H5Tget_class(fileType) != H5T_COMPOUND || H5Tget_nmembers(fileType) != 2) {
         throwHdf5Error(path, datasetName, "complex datatype validation");
     }

     std::array<std::string, 2> names;
     std::array<bool, 2> imaginary{};
     for (std::size_t index = 0; index < names.size(); ++index) {
         const auto memberIndex = static_cast<unsigned>(index);
         char* rawName = H5Tget_member_name(fileType, memberIndex);
         if (rawName == nullptr) {
             throwHdf5Error(path, datasetName, "complex member-name lookup");
         }
         names[index] = rawName;
         static_cast<void>(H5free_memory(rawName));

         H5Handle memberType{H5Tget_member_type(fileType, memberIndex), H5Tclose};
         if (!memberType || H5Tget_class(memberType.get()) != H5T_FLOAT
             || H5Tget_size(memberType.get()) != sizeof(float)) {
             throwHdf5Error(path, datasetName, "complex member validation");
         }

         std::string lower = names[index];
         std::transform(lower.begin(), lower.end(), lower.begin(), [](const unsigned char value) {
             return static_cast<char>(std::tolower(value));
         });
         imaginary[index] = lower == "i" || lower == "im" || lower == "imag"
             || lower == "imaginary";
     }
     if (imaginary[0] == imaginary[1]) {
         imaginary = {false, true};
     }

     H5Handle memoryType{H5Tcreate(H5T_COMPOUND, sizeof(Complex32)), H5Tclose};
     if (!memoryType) {
         throwHdf5Error(path, datasetName, "complex memory-type creation");
     }
     for (std::size_t index = 0; index < names.size(); ++index) {
         const std::size_t offset = imaginary[index]
             ? offsetof(Complex32, im) : offsetof(Complex32, re);
         if (H5Tinsert(memoryType.get(), names[index].c_str(), offset, H5T_NATIVE_FLOAT) < 0) {
             throwHdf5Error(path, datasetName, "complex memory-type member insertion");
         }
     }
     return memoryType;
 }

 struct TvData final {
     std::filesystem::path path;
     uint32_t streams{}; //!< Number of spatial streams.
     uint32_t layersPerUe{}; //!< Number of layers assigned to each UE.
     uint32_t nUes{}; //!< Number of UEs.
     std::vector<int64_t> seeds;
     // [sample, antenna, stream], antenna-major within each sample.
     std::vector<Complex32> channels;

     [[nodiscard]] std::size_t sampleCount() const noexcept { return seeds.size(); }
 };

 [[nodiscard]] TvData readTv(const std::filesystem::path& path)
 {
     H5Handle file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose};
     if (!file) {
         throwHdf5Error(path, "/", "file open");
     }

     const uint32_t nTx = readUintAttribute(file.get(), path, "N_tx");
     const uint32_t streams = readUintAttribute(file.get(), path, "K");
     const uint32_t layersPerUe = readUintAttribute(file.get(), path, "N_layers");
     const uint32_t nUes = readUintAttribute(file.get(), path, "N_ue");
     const uint64_t describedStreams =
         static_cast<uint64_t>(layersPerUe) * static_cast<uint64_t>(nUes);

     uint32_t runtimeBlockWidth = 0;
     if (layersPerUe == 1) {
         runtimeBlockWidth = 1;
     } else if (layersPerUe == 2) {
         runtimeBlockWidth = 2;
     } else if (layersPerUe == 3 || layersPerUe == 4) {
         runtimeBlockWidth = 4;
     }
     const bool runtimeRoutable = nTx == kAntennas && nUes != 0
         && layersPerUe <= ML_BFW_MODEL_MAX_RANK && runtimeBlockWidth != 0
         && describedStreams == streams && streams <= ML_BFW_MODEL_MAX_STREAMS
         && nUes <= ML_BFW_MODEL_MAX_UES
         && static_cast<uint64_t>(nUes) * runtimeBlockWidth
                <= ML_BFW_MODEL_MAX_STREAMS;

     std::cout << "MLBF_TV_GEOMETRY tv_file=" << path.filename().string()
               << " n_tx=" << nTx << " streams=" << streams
               << " n_ues=" << nUes << " rank=" << layersPerUe
               << " runtime_routable=" << (runtimeRoutable ? "true" : "false")
               << " compiled_max_streams=" << ML_BFW_MODEL_MAX_STREAMS
               << " compiled_max_ues=" << ML_BFW_MODEL_MAX_UES
               << " compiled_max_rank=" << ML_BFW_MODEL_MAX_RANK
               << '\n' << std::flush;

     if (!runtimeRoutable) {
         std::ostringstream failures;
         bool firstFailure = true;
         const auto addFailure = [&failures, &firstFailure](const std::string& failure) {
             if (!firstFailure) {
                 failures << "; ";
             }
             failures << failure;
             firstFailure = false;
         };
         if (nTx != kAntennas) {
             addFailure("N_tx=" + std::to_string(nTx) + " must be "
                        + std::to_string(kAntennas));
         }
         if (nUes == 0) {
             addFailure("N_ue must be nonzero");
         } else if (nUes > ML_BFW_MODEL_MAX_UES) {
             addFailure("N_ue=" + std::to_string(nUes) + " exceeds compiled maximum "
                        + std::to_string(ML_BFW_MODEL_MAX_UES));
         }
         if (layersPerUe == 0 || layersPerUe > ML_BFW_MODEL_MAX_RANK
             || runtimeBlockWidth == 0) {
             addFailure("rank=" + std::to_string(layersPerUe)
                        + " (N_layers) is outside this build's supported range 1.."
                        + std::to_string(ML_BFW_MODEL_MAX_RANK));
         }
         if (describedStreams != streams) {
             addFailure("K=" + std::to_string(streams) + " must equal N_ue*N_layers="
                        + std::to_string(describedStreams));
         }
         if (streams > ML_BFW_MODEL_MAX_STREAMS) {
             addFailure("K=" + std::to_string(streams) + " exceeds compiled maximum "
                        + std::to_string(ML_BFW_MODEL_MAX_STREAMS));
         }
         if (runtimeBlockWidth != 0
             && static_cast<uint64_t>(nUes) * runtimeBlockWidth
                    > ML_BFW_MODEL_MAX_STREAMS) {
             addFailure("padded layout requires "
                        + std::to_string(static_cast<uint64_t>(nUes) * runtimeBlockWidth)
                        + " slots but the model has "
                        + std::to_string(ML_BFW_MODEL_MAX_STREAMS));
         }

         std::ostringstream message;
         message << path << " is not routable by the compiled MLBF runtime: detected "
                 << nUes << " UE x rank " << layersPerUe << " (N_tx=" << nTx
                 << ", K=" << streams << "); " << failures.str();
         throw std::runtime_error(message.str());
     }

     TvData result;
     result.path = path;
     result.streams = streams;
     result.layersPerUe = layersPerUe;
     result.nUes = nUes;

     H5Handle seedsDataset{H5Dopen2(file.get(), "seeds", H5P_DEFAULT), H5Dclose};
     H5Handle seedsSpace{seedsDataset ? H5Dget_space(seedsDataset.get()) : H5I_INVALID_HID,
                         H5Sclose};
     hsize_t seedCount{};
     if (!seedsDataset || !seedsSpace || H5Sget_simple_extent_ndims(seedsSpace.get()) != 1
         || H5Sget_simple_extent_dims(seedsSpace.get(), &seedCount, nullptr) < 0
         || seedCount == 0) {
         throwHdf5Error(path, "seeds", "shape validation");
     }
     result.seeds.resize(static_cast<std::size_t>(seedCount));
     if (H5Dread(seedsDataset.get(), H5T_NATIVE_INT64,
                 kEntireDataspace, kEntireDataspace,
                 H5P_DEFAULT, result.seeds.data()) < 0) {
         throwHdf5Error(path, "seeds", "read");
     }

     H5Handle channelGroup{H5Gopen2(file.get(), "H", H5P_DEFAULT), H5Gclose};
     if (!channelGroup) {
         throwHdf5Error(path, "H", "group open");
     }
     H5G_info_t groupInfo{};
     if (H5Gget_info(channelGroup.get(), &groupInfo) < 0) {
         throwHdf5Error(path, "H", "group inspection");
     }
     if (groupInfo.nlinks != result.seeds.size()) {
         std::ostringstream message;
         message << path << " contains " << groupInfo.nlinks << " H samples but "
                 << result.seeds.size() << " seeds";
         throw std::runtime_error(message.str());
     }

     const std::size_t valuesPerSample =
         static_cast<std::size_t>(kAntennas) * result.streams;
     if (result.sampleCount() > std::numeric_limits<std::size_t>::max() / valuesPerSample) {
         throw std::runtime_error("TV sample count overflows host storage: " + path.string());
     }
     result.channels.resize(result.sampleCount() * valuesPerSample);

     for (std::size_t sample = 0; sample < result.sampleCount(); ++sample) {
         std::ostringstream datasetName;
         datasetName << "sample_" << std::setfill('0') << std::setw(4) << sample;
         const std::string name = datasetName.str();
         H5Handle dataset{H5Dopen2(channelGroup.get(), name.c_str(), H5P_DEFAULT), H5Dclose};
         H5Handle dataspace{dataset ? H5Dget_space(dataset.get()) : H5I_INVALID_HID, H5Sclose};
         std::array<hsize_t, 2> dimensions{};
         if (!dataset || !dataspace || H5Sget_simple_extent_ndims(dataspace.get()) != 2
             || H5Sget_simple_extent_dims(dataspace.get(), dimensions.data(), nullptr) < 0
             || dimensions[0] != kAntennas || dimensions[1] != result.streams) {
             throwHdf5Error(path, "H/" + name, "shape validation");
         }
         H5Handle fileType{H5Dget_type(dataset.get()), H5Tclose};
         if (!fileType) {
             throwHdf5Error(path, "H/" + name, "datatype lookup");
         }
         H5Handle memoryType = createComplexMemoryType(fileType.get(), path, "H/" + name);
         Complex32* destination = result.channels.data() + sample * valuesPerSample;
         if (H5Dread(dataset.get(), memoryType.get(),
                     kEntireDataspace, kEntireDataspace,
                     H5P_DEFAULT, destination) < 0) {
             throwHdf5Error(path, "H/" + name, "read");
         }
     }
     return result;
 }

 void requireCudaSuccess(const CUresult status, const std::string_view operation)
 {
     if (status != CUDA_SUCCESS) {
         const char* message = nullptr;
         cuGetErrorString(status, &message);
         throw std::runtime_error(std::string{operation} + " failed: "
                                  + (message != nullptr ? message : "unknown CUDA error"));
     }
 }

 void requireCuphySuccess(const cuphyStatus_t status, const std::string_view operation)
 {
     if (status != CUPHY_STATUS_SUCCESS) {
         std::ostringstream message;
         message << operation << " failed: " << cuphyGetErrorName(status)
                 << " (" << cuphyGetErrorString(status) << ')';
         throw std::runtime_error(message.str());
     }
 }

 class BfwHandle final {
 public:
     BfwHandle(const cuphyBfwStatPrms_t& staticParameters,
               const cuphyDlBfwModule_t module,
               const cuphyMlBfwConfig_t* mlConfig,
               const CUstream stream)
     {
         cuphyBfwStatPrms_t configuredParameters = staticParameters;
         configuredParameters.dlBfwModule = module;
         configuredParameters.mlBfw = mlConfig != nullptr ? *mlConfig : cuphyMlBfwConfig_t{};
         requireCuphySuccess(
             cuphyCreateBfwTx(&m_handle, &configuredParameters, stream),
             module == CUPHY_DL_BFW_MODULE_MLBF
                 ? "cuphyCreateBfwTx(MLBF)" : "cuphyCreateBfwTx(rZF)");
     }

     ~BfwHandle()
     {
         if (m_handle != nullptr) {
             static_cast<void>(cuphyDestroyBfwTx(m_handle));
         }
     }

     BfwHandle(const BfwHandle&) = delete;
     BfwHandle& operator=(const BfwHandle&) = delete;

     void setupAndRun(cuphyBfwDynPrms_t& dynamicParameters,
                      const std::string_view algorithm) const
     {
         requireCuphySuccess(cuphySetupBfwTx(m_handle, &dynamicParameters),
                             std::string{"cuphySetupBfwTx("} + std::string{algorithm} + ')');
         requireCuphySuccess(cuphyRunBfwTx(m_handle, dynamicParameters.procModeBmsk),
                             std::string{"cuphyRunBfwTx("} + std::string{algorithm} + ')');
     }

 private:
     cuphyBfwTxHndl_t m_handle{};
 };

 struct StaticBfwParameters final {
     StaticBfwParameters(const std::size_t maxSamples,
                         const std::size_t maxGroups,
                         const std::size_t maxStreams)
     {
         constexpr std::size_t layerCapacityHeadroom = 1;
         const std::size_t requiredLayers = maxGroups * maxStreams;
         if (maxGroups > std::numeric_limits<uint16_t>::max()
             || requiredLayers
                 > std::numeric_limits<uint16_t>::max() - layerCapacityHeadroom) {
             throw std::runtime_error("BFW validation dimensions exceed public API limits");
         }
         debug.enableApiLogging = 0;
         parameters.lambda = static_cast<float>(g_options.rzfLambda);
         parameters.nMaxGnbAnt = static_cast<uint8_t>(kAntennas);
         parameters.nMaxPrbGrps = static_cast<uint16_t>(
             std::min<std::size_t>(maxSamples, kPrgGroupSpan));
         parameters.nMaxUeGrps = static_cast<uint16_t>(maxGroups);
         // Temporary compatibility headroom: rZF coefficient compression currently
         // rejects a dynamic layer total equal to nMaxTotalLayers.
         parameters.nMaxTotalLayers = static_cast<uint16_t>(
             requiredLayers + layerCapacityHeadroom);
         parameters.compressBitwidth = kCompressionBits;
         parameters.beta = kBeta;
         parameters.bfwPowerNormAlg_selector = kNormalizationSelector;
         parameters.useKernelCopy = 0;
         parameters.pStatDbg = &debug;
         parameters.pOutInfo = &tracker;
         parameters.enableBatchedMemcpy = 0;
     }

     StaticBfwParameters(const StaticBfwParameters&) = delete;
     StaticBfwParameters& operator=(const StaticBfwParameters&) = delete;
     StaticBfwParameters(StaticBfwParameters&&) = delete;
     StaticBfwParameters& operator=(StaticBfwParameters&&) = delete;

     cuphyTracker_t tracker{};
     cuphyBfwStatDbgPrms_t debug{};
     cuphyBfwStatPrms_t parameters{};
 };

 struct BfwInputs final {
     explicit BfwInputs(const TvData& tv, const CUstream stream)
         : streamCount{tv.streams},
           roundedChannels(tv.sampleCount() * kAntennas * tv.streams)
     {
         const std::size_t groupCount = (tv.sampleCount() + kPrgGroupSpan - 1)
             / kPrgGroupSpan;
         const std::size_t tensorCount = groupCount * tv.nUes;
         tensors.reserve(tensorCount);
         channelInfo.resize(tensorCount);
         layerParameters.resize(groupCount * tv.streams);
         groups.resize(groupCount);
         snrByGroup.resize(groupCount);
         outputBuffers.reserve(groupCount);
         outputPointers.resize(groupCount);
         groupOrigins.resize(groupCount);

         for (std::size_t groupIndex = 0; groupIndex < groupCount; ++groupIndex) {
             const std::size_t origin = groupIndex * kPrgGroupSpan;
             const std::size_t span = std::min<std::size_t>(
                 kPrgGroupSpan, tv.sampleCount() - origin);
             groupOrigins[groupIndex] = origin;

             for (std::size_t ue = 0; ue < tv.nUes; ++ue) {
                 tensors.emplace_back(CUPHY_C_16F,
                                      static_cast<int>(span),
                                      static_cast<int>(kAntennas),
                                      static_cast<int>(tv.layersPerUe),
                                      cuphy::tensor_flags::align_tight);
                 auto& tensor = tensors.back();
                 std::vector<__half2> hostTensor(span * kAntennas * tv.layersPerUe);
                 for (std::size_t layer = 0; layer < tv.layersPerUe; ++layer) {
                     const std::size_t streamIndex = ue * tv.layersPerUe + layer;
                     for (std::size_t antenna = 0; antenna < kAntennas; ++antenna) {
                         for (std::size_t localSample = 0; localSample < span; ++localSample) {
                             const std::size_t sample = origin + localSample;
                             const Complex32 source = tv.channels[
                                 (sample * kAntennas + antenna) * tv.streams + streamIndex];
                             if (!std::isfinite(source.re) || !std::isfinite(source.im)) {
                                 throw std::runtime_error(
                                     "non-finite channel value in " + tv.path.string());
                             }
                             const __half2 rounded = __floats2half2_rn(source.re, source.im);
                             const std::size_t tensorIndex = localSample + antenna * span
                                 + layer * span * kAntennas;
                             hostTensor[tensorIndex] = rounded;
                             const float2 restored = __half22float2(rounded);
                             if (!std::isfinite(restored.x) || !std::isfinite(restored.y)) {
                                 throw std::runtime_error(
                                     "channel value is not representable as complex FP16 in "
                                     + tv.path.string());
                             }
                             roundedChannels[(sample * kAntennas + antenna) * tv.streams
                                             + streamIndex] = {restored.x, restored.y};
                         }
                     }
                 }
                 requireCudaSuccess(
                     cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(tensor.addr()),
                                  hostTensor.data(), hostTensor.size() * sizeof(__half2)),
                     "SRS channel upload");

                 const std::size_t channelIndex = groupIndex * tv.nUes + ue;
                 channelInfo[channelIndex].tChEstBuffer.desc = tensor.desc().handle();
                 channelInfo[channelIndex].tChEstBuffer.pAddr = tensor.addr();
                 channelInfo[channelIndex].startPrbGrp = 0;
                 channelInfo[channelIndex].srsPrbGrpSize =
                     static_cast<uint16_t>(CUPHY_BFW_MIN_PRB_GRP_SIZE);
                 channelInfo[channelIndex].startValidPrg = 0;
                 channelInfo[channelIndex].nValidPrg = static_cast<uint16_t>(span);
             }

             for (std::size_t streamIndex = 0; streamIndex < tv.streams; ++streamIndex) {
                 auto& layer = layerParameters[groupIndex * tv.streams + streamIndex];
                 layer.chEstInfoBufIdx = static_cast<uint16_t>(
                     groupIndex * tv.nUes + streamIndex / tv.layersPerUe);
                 layer.ueLayerIndex = static_cast<uint8_t>(streamIndex % tv.layersPerUe);
             }

             snrByGroup[groupIndex].assign(
                 tv.nUes, static_cast<float>(g_options.snrDb));
             auto& group = groups[groupIndex];
             group.startPrbGrp = 0;
             group.nRxAnt = static_cast<uint16_t>(kAntennas);
             group.nRxAntSrs = static_cast<uint16_t>(kAntennas);
             group.nBfLayers = static_cast<uint8_t>(tv.streams);
             group.nBfUes = static_cast<uint8_t>(tv.nUes);
             group.pBfLayerPrm = layerParameters.data() + groupIndex * tv.streams;
             group.coefBufIdx = static_cast<uint16_t>(groupIndex);
             group.startPrb = 0;
             group.bfwPrbGrpSize = static_cast<uint16_t>(CUPHY_BFW_MIN_PRB_GRP_SIZE);
             group.nPrbGrp = static_cast<uint16_t>(span);
             group.beamIdOffset = -1;
             group.pUeSnrDb = snrByGroup[groupIndex].data();

             outputBuffers.emplace_back(span * tv.streams * kBfpBundleBytes);
             outputPointers[groupIndex] = static_cast<uint8_t*>(outputBuffers.back().address());
         }

         dynamicGroup.nUeGrps = static_cast<uint16_t>(groups.size());
         dynamicGroup.pUeGrpPrms = groups.data();
         dataIn.pChEstInfo = channelInfo.data();
         dataIn.nChEstInfo = static_cast<uint32_t>(channelInfo.size());
         dataOut.pBfwCoef = outputPointers.data();
         debug.enableApiLogging = 0;
         status = {cuphyBfwStatusType_t::CUPHY_BFW_STATUS_SUCCESS_OR_UNTRACKED_ISSUE,
                   std::numeric_limits<uint16_t>::max(),
                   std::numeric_limits<uint16_t>::max()};
         dynamic.cuStream = stream;
         dynamic.procModeBmsk = static_cast<uint64_t>(BFW_PROC_MODE_NO_GRAPH);
         dynamic.pDynPrm = &dynamicGroup;
         dynamic.pDataIn = &dataIn;
         dynamic.pDataOut = &dataOut;
         dynamic.pDynDbg = &debug;
         dynamic.pStatusOut = &status;
     }

     uint32_t streamCount{};
     std::vector<cuphy::tensor_device> tensors;
     std::vector<cuphySrsChEstBuffInfo_t> channelInfo;
     std::vector<cuphyBfwLayerPrm_t> layerParameters;
     std::vector<cuphyBfwUeGrpPrm_t> groups;
     std::vector<std::vector<float>> snrByGroup;
     std::vector<CudaBuffer> outputBuffers;
     std::vector<uint8_t*> outputPointers;
     std::vector<std::size_t> groupOrigins;
     std::vector<Complex32> roundedChannels;
     cuphyBfwDynPrm_t dynamicGroup{};
     cuphyBfwDataIn_t dataIn{};
     cuphyBfwDataOut_t dataOut{};
     cuphyBfwDynDbgPrms_t debug{};
     cuphyBfwStatusOut_t status{};
     cuphyBfwDynPrms_t dynamic{};
 };

 [[nodiscard]] std::array<int32_t, 4> unpackBfp9Quartet(const uint8_t* input)
 {
     std::array<int32_t, 4> values{};
     values[0] = (static_cast<int32_t>(input[0]) << 1) | (input[1] >> 7);
     values[1] = ((static_cast<int32_t>(input[2]) & 0x3f) << 3) | (input[3] >> 5);
     values[2] = ((static_cast<int32_t>(input[4]) & 0x0f) << 5) | (input[5] >> 3);
     values[3] = ((static_cast<int32_t>(input[6]) & 0x03) << 7) | (input[7] >> 1);
     return values;
 }

 [[nodiscard]] std::array<int32_t, 4> unpackBfp9ImaginaryQuartet(const uint8_t* input)
 {
     std::array<int32_t, 4> values{};
     values[0] = ((static_cast<int32_t>(input[1]) & 0x7f) << 2) | (input[2] >> 6);
     values[1] = ((static_cast<int32_t>(input[3]) & 0x1f) << 4) | (input[4] >> 4);
     values[2] = ((static_cast<int32_t>(input[5]) & 0x07) << 6) | (input[6] >> 2);
     values[3] = ((static_cast<int32_t>(input[7]) & 0x01) << 8) | input[8];
     return values;
 }

 [[nodiscard]] int32_t signExtend9(const int32_t value)
 {
     return (value & 0x100) != 0 ? value - 0x200 : value;
 }

 [[nodiscard]] std::vector<Complex32> collectWeights(const BfwInputs& inputs,
                                                     const std::size_t sampleCount)
 {
     std::vector<std::vector<uint8_t>> compressed(inputs.groups.size());
     for (std::size_t groupIndex = 0; groupIndex < inputs.groups.size(); ++groupIndex) {
         compressed[groupIndex].resize(inputs.outputBuffers[groupIndex].size());
         requireCudaSuccess(
             cuMemcpyDtoH(compressed[groupIndex].data(),
                          reinterpret_cast<CUdeviceptr>(
                              inputs.outputBuffers[groupIndex].address()),
                          compressed[groupIndex].size()),
             "BFW output download");
     }

     const std::size_t streams = inputs.streamCount;
     std::vector<Complex32> weights(sampleCount * kAntennas * streams);
     for (std::size_t groupIndex = 0; groupIndex < inputs.groups.size(); ++groupIndex) {
         const std::size_t span = inputs.groups[groupIndex].nPrbGrp;
         const std::size_t origin = inputs.groupOrigins[groupIndex];
         for (std::size_t streamIndex = 0; streamIndex < streams; ++streamIndex) {
             for (std::size_t localSample = 0; localSample < span; ++localSample) {
                 const std::size_t bundleOffset =
                     (streamIndex * span + localSample) * kBfpBundleBytes;
                 const uint8_t exponent = compressed[groupIndex][bundleOffset];
                 const float scale = std::ldexp(1.0F, exponent) / kBeta;
                 for (std::size_t quartet = 0; quartet < kAntennas / 4; ++quartet) {
                     const uint8_t* packed = compressed[groupIndex].data()
                         + bundleOffset + 1 + quartet * 9;
                     const auto real = unpackBfp9Quartet(packed);
                     const auto imaginary = unpackBfp9ImaginaryQuartet(packed);
                     for (std::size_t lane = 0; lane < 4; ++lane) {
                         const std::size_t antenna = quartet * 4 + lane;
                         weights[((origin + localSample) * kAntennas + antenna) * streams
                                 + streamIndex] = {
                             static_cast<float>(signExtend9(real[lane])) * scale,
                             static_cast<float>(signExtend9(imaginary[lane])) * scale};
                     }
                 }
             }
         }
     }
     return weights;
 }

 [[nodiscard]] std::vector<Complex32> runBfw(const BfwHandle& handle,
                                             BfwInputs& inputs,
                                             const std::size_t sampleCount,
                                             const CUstream stream,
                                             const std::string_view algorithm)
 {
     handle.setupAndRun(inputs.dynamic, algorithm);
     requireCudaSuccess(cuStreamSynchronize(stream),
                        std::string{algorithm} + " BFW execution sync");
     return collectWeights(inputs, sampleCount);
 }

 // Each TV sample window is a separate invocation under the single-MU policy.
 [[nodiscard]] std::vector<Complex32> runBfwGroups(const BfwHandle& handle,
                                                BfwInputs& inputs,
                                                const CUstream stream)
 {
     for (const auto& source : inputs.groups) {
         auto group{source};
         auto* output{inputs.outputPointers[group.coefBufIdx]};
         group.coefBufIdx = 0;
         auto dynamicGroup{inputs.dynamicGroup};
         dynamicGroup.nUeGrps = 1;
         dynamicGroup.pUeGrpPrms = &group;
         auto dataOut{inputs.dataOut};
         dataOut.pBfwCoef = &output;
         auto dynamic{inputs.dynamic};
         dynamic.pDynPrm = &dynamicGroup;
         dynamic.pDataOut = &dataOut;
         handle.setupAndRun(dynamic, "MLBF");
         requireCudaSuccess(cuStreamSynchronize(stream), "single-group BFW execution sync");
     }
     return collectWeights(inputs, inputs.roundedChannels.size() / (kAntennas * inputs.streamCount));
 }

 [[nodiscard]] std::vector<uint8_t> packedOutput(const CudaBuffer& buffer)
 {
     std::vector<uint8_t> bytes(buffer.size());
     requireCudaSuccess(cuMemcpyDtoH(bytes.data(), reinterpret_cast<CUdeviceptr>(buffer.address()),
                                   bytes.size()), "packed BFW output download");
     return bytes;
 }

 [[nodiscard]] ::testing::AssertionResult packedOutputMatches(
     const CudaBuffer& buffer, const std::vector<uint8_t>& expected)
 {
     const auto actual = packedOutput(buffer);
     if (actual.size() != expected.size())
     {
         return ::testing::AssertionFailure()
             << "output bytes=" << actual.size() << " expected=" << expected.size();
     }
     const auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
     if (mismatch.first != actual.end())
     {
         return ::testing::AssertionFailure()
             << "first differing byte=" << mismatch.first - actual.begin()
             << " actual=" << static_cast<unsigned>(*mismatch.first)
             << " expected=" << static_cast<unsigned>(*mismatch.second);
     }
     return ::testing::AssertionSuccess();
 }

 [[nodiscard]] std::complex<double> toComplex(const Complex32 value)
 {
     return {static_cast<double>(value.re), static_cast<double>(value.im)};
 }

 [[nodiscard]] double log2DeterminantHermitianPositiveDefinite(
     const std::array<std::complex<double>, 16>& matrix,
     const std::size_t dimension)
 {
     if (dimension == 0 || dimension > 4) {
         throw std::runtime_error("MI covariance dimension must be in [1, 4]");
     }

     std::array<std::complex<double>, 16> lower{};
     double log2Determinant = 0.0;
     for (std::size_t row = 0; row < dimension; ++row) {
         for (std::size_t column = 0; column <= row; ++column) {
             auto value = matrix[row * dimension + column];
             for (std::size_t inner = 0; inner < column; ++inner) {
                 value -= lower[row * dimension + inner]
                     * std::conj(lower[column * dimension + inner]);
             }

             if (row == column) {
                 const double diagonal = value.real();
                 if (!std::isfinite(diagonal) || diagonal <= 0.0) {
                     throw std::runtime_error(
                         "MI covariance matrix is not positive definite");
                 }
                 const double root = std::sqrt(diagonal);
                 lower[row * dimension + column] = {root, 0.0};
                 log2Determinant += 2.0 * std::log2(root);
             } else {
                 lower[row * dimension + column] =
                     value / lower[column * dimension + column];
             }
         }
     }
     return log2Determinant;
 }

 [[nodiscard]] double computeMimoMi(const std::vector<Complex32>& channels,
                                    const std::vector<Complex32>& weights,
                                    const TvData& tv,
                                    const double noiseVariance)
 {
     if (channels.size() != tv.sampleCount() * kAntennas * tv.streams
         || weights.size() != channels.size()) {
         throw std::runtime_error("MI input tensor size mismatch");
     }

     double batchRate = 0.0;
     std::vector<std::complex<double>> hv(
         static_cast<std::size_t>(tv.streams) * tv.streams);
     for (std::size_t sample = 0; sample < tv.sampleCount(); ++sample) {
         // This deliberately matches torch.transpose(), not a Hermitian transpose.
         for (std::size_t row = 0; row < tv.streams; ++row) {
             for (std::size_t column = 0; column < tv.streams; ++column) {
                 std::complex<double> value{};
                 for (std::size_t antenna = 0; antenna < kAntennas; ++antenna) {
                     const auto h = toComplex(
                         channels[(sample * kAntennas + antenna) * tv.streams + row]);
                     const auto v = toComplex(
                         weights[(sample * kAntennas + antenna) * tv.streams + column]);
                     value += h * v;
                 }
                 hv[row * tv.streams + column] = value;
             }
         }

         double sampleRate = 0.0;
         for (std::size_t ue = 0; ue < tv.nUes; ++ue) {
             const std::size_t offset = ue * tv.layersPerUe;
             std::array<std::complex<double>, 16> total{};
             std::array<std::complex<double>, 16> desired{};
             for (std::size_t row = 0; row < tv.layersPerUe; ++row) {
                 for (std::size_t column = 0; column < tv.layersPerUe; ++column) {
                     std::complex<double> totalValue{};
                     std::complex<double> desiredValue{};
                     for (std::size_t streamIndex = 0;
                          streamIndex < tv.streams; ++streamIndex) {
                         totalValue += hv[(offset + row) * tv.streams + streamIndex]
                             * std::conj(hv[(offset + column) * tv.streams + streamIndex]);
                     }
                     for (std::size_t streamIndex = offset;
                          streamIndex < offset + tv.layersPerUe; ++streamIndex) {
                         desiredValue += hv[(offset + row) * tv.streams + streamIndex]
                             * std::conj(hv[(offset + column) * tv.streams + streamIndex]);
                     }
                     const std::size_t index = row * tv.layersPerUe + column;
                     total[index] = totalValue;
                     desired[index] = desiredValue;
                 }
             }

             std::array<std::complex<double>, 16> sigmaPlus = total;
             std::array<std::complex<double>, 16> sigma = total;
             for (std::size_t index = 0; index < sigma.size(); ++index) {
                 sigma[index] -= desired[index];
             }
             for (std::size_t layer = 0; layer < tv.layersPerUe; ++layer) {
                 const std::size_t diagonal = layer * tv.layersPerUe + layer;
                 sigmaPlus[diagonal] += noiseVariance;
                 sigma[diagonal] += noiseVariance;
             }

             const double rate = log2DeterminantHermitianPositiveDefinite(
                                     sigmaPlus, tv.layersPerUe)
                 - log2DeterminantHermitianPositiveDefinite(sigma, tv.layersPerUe);
             if (!std::isfinite(rate)) {
                 throw std::runtime_error("MI calculation produced a non-finite UE rate");
             }
             sampleRate += rate;
         }
         batchRate += sampleRate;
     }
     const double result = batchRate / static_cast<double>(tv.sampleCount());
     if (!std::isfinite(result)) {
         throw std::runtime_error("MI calculation produced a non-finite batch mean");
     }
     return result;
 }

 void writeDoubleDataset(const hid_t file,
                         const std::filesystem::path& path,
                         const char* name,
                         const double value)
 {
     H5Handle space{H5Screate(H5S_SCALAR), H5Sclose};
     H5Handle dataset{space ? H5Dcreate2(file, name, H5T_IEEE_F64LE, space.get(),
                                        H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)
                            : H5I_INVALID_HID,
                      H5Dclose};
     if (!space || !dataset
         || H5Dwrite(dataset.get(), H5T_NATIVE_DOUBLE,
                     kEntireDataspace, kEntireDataspace,
                     H5P_DEFAULT, &value) < 0) {
         throwHdf5Error(path, name, "dataset write");
     }
 }

 template <typename T>
 void writeScalarAttribute(const hid_t object,
                           const std::filesystem::path& path,
                           const char* name,
                           const hid_t fileType,
                           const hid_t memoryType,
                           const T value)
 {
     H5Handle space{H5Screate(H5S_SCALAR), H5Sclose};
     H5Handle attribute{space ? H5Acreate2(object, name, fileType, space.get(),
                                          H5P_DEFAULT, H5P_DEFAULT)
                              : H5I_INVALID_HID,
                        H5Aclose};
     if (!space || !attribute || H5Awrite(attribute.get(), memoryType, &value) < 0) {
         throwHdf5Error(path, name, "attribute write");
     }
 }

 void writeStringAttribute(const hid_t object,
                           const std::filesystem::path& path,
                           const char* name,
                           const std::string& value)
 {
     H5Handle type{H5Tcopy(H5T_C_S1), H5Tclose};
     H5Handle space{H5Screate(H5S_SCALAR), H5Sclose};
     if (!type || H5Tset_size(type.get(), value.size() + 1) < 0
         || H5Tset_strpad(type.get(), H5T_STR_NULLTERM) < 0) {
         throwHdf5Error(path, name, "string datatype creation");
     }
     H5Handle attribute{space ? H5Acreate2(object, name, type.get(), space.get(),
                                          H5P_DEFAULT, H5P_DEFAULT)
                              : H5I_INVALID_HID,
                        H5Aclose};
     if (!space || !attribute || H5Awrite(attribute.get(), type.get(), value.c_str()) < 0) {
         throwHdf5Error(path, name, "string attribute write");
     }
 }

 void writeResult(const TvData& tv,
                  const double rzfMi,
                  const double mlbfMi,
                  const bool passed)
 {
     const std::filesystem::path outputPath =
         g_options.outputDir / (tv.path.stem().string() + "_mi_output.h5");
     H5Handle file{H5Fcreate(outputPath.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT),
                   H5Fclose};
     if (!file) {
         throwHdf5Error(outputPath, "/", "file create");
     }
     writeDoubleDataset(file.get(), outputPath, "rzf_mi", rzfMi);
     writeDoubleDataset(file.get(), outputPath, "mlbf_mi", mlbfMi);
     writeStringAttribute(file.get(), outputPath, "source_tv", tv.path.filename().string());
     writeScalarAttribute(file.get(), outputPath, "sample_count", H5T_STD_U64LE,
                          H5T_NATIVE_UINT64, tv.sampleCount());
     writeScalarAttribute(file.get(), outputPath, "streams", H5T_STD_U32LE,
                          H5T_NATIVE_UINT32, tv.streams);
     writeScalarAttribute(file.get(), outputPath, "n_ues", H5T_STD_U32LE,
                          H5T_NATIVE_UINT32, tv.nUes);
     writeScalarAttribute(file.get(), outputPath, "layers_per_ue", H5T_STD_U32LE,
                          H5T_NATIVE_UINT32, tv.layersPerUe);
     writeScalarAttribute(file.get(), outputPath, "snr_db", H5T_IEEE_F64LE,
                          H5T_NATIVE_DOUBLE, g_options.snrDb);
     writeScalarAttribute(file.get(), outputPath, "noise_var", H5T_IEEE_F64LE,
                          H5T_NATIVE_DOUBLE, g_options.noiseVariance);
     writeScalarAttribute(file.get(), outputPath, "rzf_lambda", H5T_IEEE_F64LE,
                          H5T_NATIVE_DOUBLE, g_options.rzfLambda);
     writeScalarAttribute(file.get(), outputPath, "bfw_beta", H5T_IEEE_F32LE,
                          H5T_NATIVE_FLOAT, kBeta);
     writeScalarAttribute(file.get(), outputPath, "normalization_selector", H5T_STD_U8LE,
                          H5T_NATIVE_UINT8, kNormalizationSelector);
     writeScalarAttribute(file.get(), outputPath, "passed", H5T_STD_U8LE,
                          H5T_NATIVE_UINT8, static_cast<uint8_t>(passed));
 }

 TEST(MlBfwIntegration, MlbfImprovesMuAndPreservesSu)
 {
     const CUresult initStatus = cuInit(0);
     if (initStatus != CUDA_SUCCESS) {
         GTEST_SKIP() << "ML-based BFW integration validation requires the CUDA driver";
     }
     int deviceCount = 0;
     const CUresult countStatus = cuDeviceGetCount(&deviceCount);
     if (countStatus != CUDA_SUCCESS || deviceCount == 0) {
         GTEST_SKIP() << "ML-based BFW integration validation requires a CUDA device";
     }
     ASSERT_GE(g_options.gpu, 0);
     ASSERT_LT(g_options.gpu, deviceCount);
     CudaPrimaryContext context{g_options.gpu};

     std::vector<TvData> televisions;
     televisions.reserve(g_tvFiles.size());
     std::size_t maxSamples = 0;
     std::size_t maxGroups = 0;
     uint32_t maxStreams = 0;
     for (const auto& path : g_tvFiles) {
         televisions.push_back(readTv(path));
         maxSamples = std::max(maxSamples, televisions.back().sampleCount());
         maxGroups = std::max(maxGroups,
             (televisions.back().sampleCount() + kPrgGroupSpan - 1) / kPrgGroupSpan);
         maxStreams = std::max(maxStreams, televisions.back().streams);
     }
     ASSERT_GT(maxSamples, 0U);
     ASSERT_GT(maxStreams, 0U);

     CudaStream stream;
     StaticBfwParameters rzfStatic{maxSamples, maxGroups, maxStreams};
     StaticBfwParameters mlbfStatic{maxSamples, maxGroups, maxStreams};
     std::string runtime = g_options.runtime.string();
     cuphyMlBfwConfig_t mlConfig{};
     mlConfig.executionMode = CUPHY_ML_BFW_EXECUTION_STREAM;
     mlConfig.modelLibrary = runtime.c_str();
     mlConfig.batchCapacity = static_cast<uint32_t>(maxSamples);
     mlConfig.nBfUes = ML_BFW_MODEL_DEFAULT_UES;
     mlConfig.rank = ML_BFW_MODEL_DEFAULT_RANK;

     BfwHandle rzf{rzfStatic.parameters, CUPHY_DL_BFW_MODULE_RZF, nullptr, stream.get()};
     BfwHandle mlbf{mlbfStatic.parameters, CUPHY_DL_BFW_MODULE_MLBF,
                    &mlConfig, stream.get()};

     double weightedRzfMi = 0.0;
     double weightedMlbfMi = 0.0;
     std::size_t totalSamples = 0;
     for (const TvData& tv : televisions) {
         SCOPED_TRACE(tv.path.filename().string());
         BfwInputs inputs{tv, stream.get()};
         const std::vector<Complex32> rzfWeights =
             runBfw(rzf, inputs, tv.sampleCount(), stream.get(), "rZF");
         const std::vector<Complex32> mlbfWeights =
             runBfwGroups(mlbf, inputs, stream.get());
         const double rzfMi = computeMimoMi(
             inputs.roundedChannels, rzfWeights, tv, g_options.noiseVariance);
         const double mlbfMi = computeMimoMi(
             inputs.roundedChannels, mlbfWeights, tv, g_options.noiseVariance);
         const bool usesMlbf{tv.nUes > 1};
         // Independent rZF runs can differ slightly because normalization uses
         // floating-point atomic reductions on real TV channels.
         const double suMiTolerance = 1.0e-5 + 1.0e-5 * std::abs(rzfMi);
         const bool passed{usesMlbf ? mlbfMi > rzfMi
                                    : std::abs(mlbfMi - rzfMi) <= suMiTolerance};

         std::cout << std::setprecision(10)
                   << "MLBF_MI tv_file=" << tv.path.filename().string()
                   << " samples=" << tv.sampleCount()
                   << " streams=" << tv.streams
                   << " n_ues=" << tv.nUes
                   << " route=" << (usesMlbf ? "MLBF" : "rZF")
                   << " layers_per_ue=" << tv.layersPerUe
                   << " snr_db=" << g_options.snrDb
                   << " noise_var=" << g_options.noiseVariance
                   << " rzf_lambda=" << g_options.rzfLambda
                   << " rzf_mi=" << rzfMi
                   << " mlbf_mi=" << mlbfMi
                   << " mlbf_minus_rzf=" << mlbfMi - rzfMi
                   << " result=" << (passed ? "PASS" : "FAIL") << '\n';
         writeResult(tv, rzfMi, mlbfMi, passed);

         weightedRzfMi += rzfMi * static_cast<double>(tv.sampleCount());
         weightedMlbfMi += mlbfMi * static_cast<double>(tv.sampleCount());
         totalSamples += tv.sampleCount();
         if (usesMlbf) {
             EXPECT_GT(mlbfMi, rzfMi) << "MU MLBF MI must be strictly greater than rZF MI";
         } else {
             EXPECT_NEAR(mlbfMi, rzfMi, suMiTolerance)
                 << "SU-only invocations must preserve legacy rZF MI within numerical tolerance";
         }
     }

     ASSERT_GT(totalSamples, 0U);
     weightedRzfMi /= static_cast<double>(totalSamples);
     weightedMlbfMi /= static_cast<double>(totalSamples);
     std::cout << std::setprecision(10)
               << "MLBF_MI_SUMMARY tv_files=" << televisions.size()
               << " samples=" << totalSamples
               << " rzf_mi=" << weightedRzfMi
               << " mlbf_mi=" << weightedMlbfMi
               << " mlbf_minus_rzf=" << weightedMlbfMi - weightedRzfMi << '\n';
 }

 // Equal-magnitude orthogonal columns keep legacy rZF's floating-point atomic
 // normalization repeatable for exact routing comparisons. Vary PRG location,
 // sign, and phase without changing the per-warp energy contributions.
 void fillOrthogonalRoutingChannels(TvData& tv, const uint32_t prgs)
 {
     tv.seeds.resize(prgs);
     tv.channels.assign(static_cast<std::size_t>(prgs) * kAntennas * tv.streams, Complex32{});
     for (std::size_t sample = 0; sample < prgs; ++sample)
     {
         for (std::size_t stream = 0; stream < tv.streams; ++stream)
         {
             const std::size_t antenna = stream + (sample % 2) * (kAntennas / 2);
             const float sign = (sample / 2 + stream) % 2 == 0 ? 1.0F : -1.0F;
             const Complex32 value = (sample / 4) % 2 == 0
                 ? Complex32{sign, 0.0F} : Complex32{0.0F, sign};
             tv.channels[(sample * kAntennas + antenna) * tv.streams + stream] = value;
         }
     }
 }

 // These shapes are not captured as exact fused points. Each transition must
 // choose a canvas, rebind its fixed staging buffers and keep output ownership.
 TEST(MlBfwIntegration, CanvasGraphSmallWideSmallPreservesOutputMapping)
 {
     if(ML_BFW_MODEL_MAX_RANK < 2U || ML_BFW_MODEL_MAX_STREAMS < 32U
        || ML_BFW_MODEL_MAX_UES < 9U)
     {
         GTEST_SKIP() << "Canvas promotion requires the 32-stream, rank-2-or-higher build";
     }
     requireCudaSuccess(cuInit(0), "CUDA initialization");
     CudaPrimaryContext context{g_options.gpu};
     CudaStream stream;
     const std::string runtime = g_options.runtime.string();
     constexpr uint32_t capacity = 137;
     constexpr uint8_t sentinel = 0xA5;
     constexpr std::size_t guardBytes = 128;
     StaticBfwParameters statics{capacity, 3, ML_BFW_MODEL_MAX_STREAMS};
     cuphyMlBfwConfig_t config{};
     config.executionMode = CUPHY_ML_BFW_EXECUTION_GRAPH;
     config.modelLibrary = runtime.c_str();
     config.batchCapacity = capacity;
     config.nBfUes = ML_BFW_MODEL_DEFAULT_UES;
     config.rank = ML_BFW_MODEL_DEFAULT_RANK;
     statics.parameters.dlBfwModule = CUPHY_DL_BFW_MODULE_MLBF;
     statics.parameters.mlBfw = config;

     // Partial windows exercise stale entries, while 137 exercises the odd tail.
     for(const uint32_t prgs : {1U, 7U, capacity})
     {
         for(const uint32_t rank : {1U, 3U})
         {
             if(rank > ML_BFW_MODEL_MAX_RANK)
             {
                 continue;
             }
             const uint32_t wideUes = rank == 1 ? 9U : 5U;
             if(wideUes > ML_BFW_MODEL_MAX_UES
                || wideUes * (rank == 3 ? 4U : 2U) > ML_BFW_MODEL_MAX_STREAMS)
             {
                 continue;
             }
             SCOPED_TRACE(::testing::Message() << "prgs=" << prgs << " rank=" << rank);
             TvData smallTv{.path = "synthetic-small-canvas", .streams = 2 * rank,
                            .layersPerUe = rank, .nUes = 2, .seeds = {}, .channels = {}};
             TvData wideTv{.path = "synthetic-wide-canvas", .streams = wideUes * rank,
                           .layersPerUe = rank, .nUes = wideUes, .seeds = {}, .channels = {}};
             fillOrthogonalRoutingChannels(smallTv, prgs);
             fillOrthogonalRoutingChannels(wideTv, prgs);
             BfwInputs small{smallTv, stream.get()};
             BfwInputs wide{wideTv, stream.get()};
             CudaBuffer guard(2 * guardBytes + static_cast<std::size_t>(prgs)
                              * ML_BFW_MODEL_MAX_STREAMS * kBfpBundleBytes);
             cuphyMemoryFootprint reusedFootprint;
             auto reused = createBfwModule(statics.parameters, &reusedFootprint,
                                            stream.get(), false);
             const std::array<BfwInputs*, 3> sequence{&small, &wide, &small};
             std::vector<uint8_t> firstSmall;
             for(std::size_t step = 0; step < sequence.size(); ++step)
             {
                 SCOPED_TRACE(::testing::Message() << "step=" << step);
                 auto& input = *sequence[step];
                 input.groups[0].coefBufIdx = 0;
                 const auto* const callerLayers = input.groups[0].pBfLayerPrm;
                 // A one-group invocation has exactly one valid output index.
                 // Canaries surround that output in the same allocation.
                 std::array<uint8_t*, 1> outputs{
                     static_cast<uint8_t*>(guard.address()) + guardBytes};
                 const BfwModuleSetup setup{
                     .group_count = 1,
                     .groups = input.groups.data(),
                     .channel_estimates = input.channelInfo.data(),
                     .channel_estimate_count = static_cast<uint32_t>(input.channelInfo.size()),
                     .output_buffers = outputs.data(),
                     .proc_mode_bmsk = BFW_PROC_MODE_WITH_GRAPH,
                     .stream = stream.get()};
                 // A fresh adapter gives a same-canvas reference without prior
                 // bindings. This isolates rebinding from arithmetic-path differences.
                 cuphyMemoryFootprint freshFootprint;
                 auto fresh = createBfwModule(statics.parameters, &freshFootprint,
                                              stream.get(), false);
                 requireCudaSuccess(cuMemsetD8Async(
                     reinterpret_cast<CUdeviceptr>(guard.address()),
                     sentinel, guard.size(), stream.get()), "clear reference output");
                 requireCuphySuccess(fresh->setup(setup), "fresh canvas setup");
                 ASSERT_EQ(fresh->activeEntries(), prgs) << fresh->lastError();
                 requireCuphySuccess(fresh->enqueue(stream.get()), "fresh canvas enqueue");
                 requireCudaSuccess(cuStreamSynchronize(stream.get()), "fresh canvas sync");
                 const auto expected = packedOutput(guard);
                 const std::span<const uint8_t> bytes{expected};
                 const auto payload = bytes.subspan(guardBytes, input.outputBuffers[0].size());
                 ASSERT_TRUE(std::ranges::all_of(bytes.first(guardBytes),
                     [](const uint8_t value) { return value == sentinel; }));
                 ASSERT_TRUE(std::ranges::all_of(bytes.subspan(guardBytes + payload.size()),
                     [](const uint8_t value) { return value == sentinel; }));
                 ASSERT_TRUE(std::ranges::any_of(payload,
                     [](const uint8_t value) { return value != sentinel; }))
                     << "The reference must write the selected output buffer";
                 requireCudaSuccess(cuMemsetD8Async(
                     reinterpret_cast<CUdeviceptr>(guard.address()),
                     sentinel, guard.size(), stream.get()), "clear canvas output");
                 requireCuphySuccess(reused->setup(setup), "rebound canvas setup");
                 ASSERT_EQ(reused->activeEntries(), prgs) << reused->lastError();
                 requireCuphySuccess(reused->enqueue(stream.get()), "rebound canvas enqueue");
                 requireCudaSuccess(cuStreamSynchronize(stream.get()), "rebound canvas sync");
                 EXPECT_TRUE(packedOutputMatches(guard, expected));
                 EXPECT_EQ(input.groups[0].coefBufIdx, 0U);
                 EXPECT_EQ(input.groups[0].pBfLayerPrm, callerLayers);
                 if(step == 0)
                 {
                     firstSmall = expected;
                 }
                 else if(step == 2)
                 {
                     EXPECT_TRUE(packedOutputMatches(guard, firstSmall));
                 }
             }
         }
     }
 }

 TEST(MlBfwIntegration, CapacityRejectionMatchesLegacyRzf)
 {
     if(ML_BFW_MODEL_MAX_UES < 2U)
     {
         GTEST_SKIP() << "Capacity fallback qualification requires a supported MU group";
     }
     requireCudaSuccess(cuInit(0), "CUDA initialization");
     CudaPrimaryContext context{g_options.gpu};
     CudaStream stream;
     const std::string runtime{g_options.runtime.string()};
     constexpr uint32_t prgs{2};
     constexpr uint32_t capacity{1};
     TvData tv{.path = "synthetic-capacity-fallback", .streams = 2,
               .layersPerUe = 1, .nUes = 2, .seeds = {}, .channels = {}};
     fillOrthogonalRoutingChannels(tv, prgs);
     BfwInputs input{tv, stream.get()};

     for(const auto mode : {BFW_PROC_MODE_NO_GRAPH, BFW_PROC_MODE_WITH_GRAPH})
     {
         SCOPED_TRACE(::testing::Message() << "mode=" << mode);
         StaticBfwParameters statics{prgs, 1, tv.streams};
         statics.parameters.dlBfwModule = CUPHY_DL_BFW_MODULE_MLBF;
         statics.parameters.mlBfw.executionMode = mode == BFW_PROC_MODE_WITH_GRAPH
             ? CUPHY_ML_BFW_EXECUTION_GRAPH : CUPHY_ML_BFW_EXECUTION_STREAM;
         statics.parameters.mlBfw.modelLibrary = runtime.c_str();
         statics.parameters.mlBfw.batchCapacity = capacity;
         statics.parameters.mlBfw.nBfUes = ML_BFW_MODEL_DEFAULT_UES;
         statics.parameters.mlBfw.rank = ML_BFW_MODEL_DEFAULT_RANK;
         cuphyMemoryFootprint footprint;
         auto selected{createBfwModule(statics.parameters, &footprint, stream.get(), false)};
         BfwHandle reference{statics.parameters, CUPHY_DL_BFW_MODULE_RZF, nullptr, stream.get()};
         input.dynamic.procModeBmsk = mode;
         reference.setupAndRun(input.dynamic, "capacity fallback rZF reference");
         requireCudaSuccess(cuStreamSynchronize(stream.get()), "capacity reference sync");
         const auto expected{packedOutput(input.outputBuffers[0])};
         ASSERT_TRUE(std::ranges::any_of(expected, [](const uint8_t value) { return value != 0; }));

         const BfwModuleSetup setup{
             .group_count = 1,
             .groups = input.groups.data(),
             .channel_estimates = input.channelInfo.data(),
             .channel_estimate_count = static_cast<uint32_t>(input.channelInfo.size()),
             .output_buffers = input.outputPointers.data(),
             .proc_mode_bmsk = static_cast<uint64_t>(mode),
             .stream = stream.get()};
         // One otherwise-qualified MU group reaches the real ML adapter's
         // canServe(); only its two PRGs exceed the one-entry model capacity.
         requireCuphySuccess(selected->setup(setup), "capacity rejection setup");
         EXPECT_EQ(selected->activeEntries(), 0U);
         EXPECT_STREQ(selected->name(), "rZF");
         requireCudaSuccess(cuMemsetD8Async(
             reinterpret_cast<CUdeviceptr>(input.outputBuffers[0].address()),
             0, input.outputBuffers[0].size(), stream.get()), "clear capacity fallback output");
         requireCuphySuccess(selected->enqueue(stream.get()), "capacity rejection enqueue");
         requireCudaSuccess(cuStreamSynchronize(stream.get()), "capacity fallback sync");
         EXPECT_TRUE(packedOutputMatches(input.outputBuffers[0], expected));
     }
 }

 TEST(MlBfwIntegration, SingleMuWithSuMatchesIsolatedBackends)
 {
     if (cuInit(0) != CUDA_SUCCESS)
     {
         GTEST_SKIP() << "CUDA driver unavailable";
     }
     int deviceCount{};
     requireCudaSuccess(cuDeviceGetCount(&deviceCount), "CUDA device count");
     if (deviceCount == 0)
     {
         GTEST_SKIP() << "CUDA device unavailable";
     }
     ASSERT_GE(g_options.gpu, 0);
     ASSERT_LT(g_options.gpu, deviceCount);
     CudaPrimaryContext context{g_options.gpu};
     CudaStream stream;
     const std::string runtime = g_options.runtime.string();

     for (const uint32_t prgs : {1U, kPrgGroupSpan}) {
         for (const auto mode : {BFW_PROC_MODE_NO_GRAPH, BFW_PROC_MODE_WITH_GRAPH}) {
             SCOPED_TRACE(::testing::Message() << "prgs=" << prgs << " mode=" << mode);
             TvData muTv{.path = "synthetic-mu", .streams = 16, .layersPerUe = 2, .nUes = 8,
                         .seeds = {}, .channels = {}};
             fillOrthogonalRoutingChannels(muTv, prgs);
             TvData suTv{.path = "synthetic-su", .streams = 2, .layersPerUe = 2, .nUes = 1,
                         .seeds = {}, .channels = {}};
             fillOrthogonalRoutingChannels(suTv, prgs);

             BfwInputs mu{muTv, stream.get()};
             BfwInputs su0{suTv, stream.get()};
             BfwInputs su1{suTv, stream.get()};
             std::array<BfwInputs*, 3> inputs{&mu, &su0, &su1};
             for (auto* input : inputs) {
                 ASSERT_EQ(input->groups.size(), 1U);
                 input->dynamic.procModeBmsk = mode;
             }
             su0.groups[0].pUeSnrDb = nullptr;
             su1.groups[0].pUeSnrDb = nullptr;

             StaticBfwParameters mlStatic{prgs, inputs.size(), muTv.streams};
             StaticBfwParameters rzfStatic{prgs, inputs.size(), muTv.streams};
             cuphyMlBfwConfig_t config{};
             config.executionMode = mode == BFW_PROC_MODE_WITH_GRAPH
                 ? CUPHY_ML_BFW_EXECUTION_GRAPH : CUPHY_ML_BFW_EXECUTION_STREAM;
             config.modelLibrary = runtime.c_str();
             config.batchCapacity = prgs;
             config.nBfUes = ML_BFW_MODEL_DEFAULT_UES;
             config.rank = ML_BFW_MODEL_DEFAULT_RANK;
             BfwHandle ml{mlStatic.parameters, CUPHY_DL_BFW_MODULE_MLBF, &config, stream.get()};
             BfwHandle rzf{rzfStatic.parameters, CUPHY_DL_BFW_MODULE_RZF, nullptr, stream.get()};
             ml.setupAndRun(mu.dynamic, "isolated MLBF");
             requireCudaSuccess(cuStreamSynchronize(stream.get()), "isolated MLBF sync");
             rzf.setupAndRun(su0.dynamic, "isolated SU rZF");
             requireCudaSuccess(cuStreamSynchronize(stream.get()), "isolated SU rZF sync");
             rzf.setupAndRun(su1.dynamic, "isolated SU rZF");
             requireCudaSuccess(cuStreamSynchronize(stream.get()), "isolated SU rZF sync");
             const std::array<std::vector<uint8_t>, 3> expected{
                 packedOutput(mu.outputBuffers[0]), packedOutput(su0.outputBuffers[0]),
                 packedOutput(su1.outputBuffers[0])};

             std::vector<cuphySrsChEstBuffInfo_t> channels;
             std::vector<cuphyBfwLayerPrm_t> layers;
             std::array<cuphyBfwUeGrpPrm_t, 3> sourceGroups{};
             channels.reserve(mu.channelInfo.size() + su0.channelInfo.size() + su1.channelInfo.size());
             layers.reserve(mu.layerParameters.size() + su0.layerParameters.size() + su1.layerParameters.size());
             for (std::size_t index = 0; index < inputs.size(); ++index) {
                 const auto& input = *inputs[index];
                 const auto channelOrigin{static_cast<uint16_t>(channels.size())};
                 const auto layerOrigin{layers.size()};
                 channels.insert(channels.end(), input.channelInfo.begin(), input.channelInfo.end());
                 for (auto layer : input.layerParameters) {
                     layer.chEstInfoBufIdx = static_cast<uint16_t>(layer.chEstInfoBufIdx + channelOrigin);
                     layers.push_back(layer);
                 }
                 sourceGroups[index] = input.groups[0];
                 sourceGroups[index].pBfLayerPrm = layers.data() + layerOrigin;
                 sourceGroups[index].coefBufIdx = static_cast<uint16_t>((index + 2) % inputs.size());
             }
             std::array<uint8_t*, 3> outputs{};
             for (std::size_t index = 0; index < inputs.size(); ++index)
             {
                 outputs[sourceGroups[index].coefBufIdx] = inputs[index]->outputPointers[0];
             }
             auto dataIn{mu.dataIn};
             dataIn.pChEstInfo = channels.data();
             dataIn.nChEstInfo = static_cast<uint32_t>(channels.size());
             auto dataOut{mu.dataOut};
             dataOut.pBfwCoef = outputs.data();
             auto groupParameters{mu.dynamicGroup};
             groupParameters.nUeGrps = static_cast<uint16_t>(sourceGroups.size());
             auto dynamic{mu.dynamic};
             dynamic.pDynPrm = &groupParameters;
             dynamic.pDataIn = &dataIn;
             dynamic.pDataOut = &dataOut;

             for (std::size_t muPosition = 0; muPosition < inputs.size(); ++muPosition) {
                 SCOPED_TRACE(::testing::Message() << "group_rotation=" << muPosition);
                 auto groups{sourceGroups};
                 std::rotate(groups.begin(), groups.begin() + static_cast<std::ptrdiff_t>(muPosition), groups.end());
                 groupParameters.pUeGrpPrms = groups.data();
                 for (auto* input : inputs)
                 {
                     requireCudaSuccess(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(input->outputBuffers[0].address()),
                                                       0, input->outputBuffers[0].size(), stream.get()), "clear BFW output");
                 }
                 ml.setupAndRun(dynamic, "mixed MLBF/rZF");
                 requireCudaSuccess(cuStreamSynchronize(stream.get()), "mixed BFW sync");
                 for (std::size_t index = 0; index < inputs.size(); ++index)
                 {
                     EXPECT_TRUE(packedOutputMatches(inputs[index]->outputBuffers[0], expected[index]))
                         << "mixed output_index=" << index;
                 }

                 // A second MU group must restore whole-invocation legacy execution.
                 for (auto& group : groups) {
                     if (group.nBfUes == 1)
                     {
                         group.nBfUes = 2;
                         break;
                     }
                 }
                 rzf.setupAndRun(dynamic, "multiple MU rZF reference");
                 requireCudaSuccess(cuStreamSynchronize(stream.get()), "multiple MU reference sync");
                 const std::array<std::vector<uint8_t>, 3> fallbackExpected{
                     packedOutput(mu.outputBuffers[0]), packedOutput(su0.outputBuffers[0]),
                     packedOutput(su1.outputBuffers[0])};
                 rzf.setupAndRun(dynamic, "multiple MU rZF repeatability");
                 requireCudaSuccess(cuStreamSynchronize(stream.get()), "multiple MU repeatability sync");
                 for (std::size_t index = 0; index < inputs.size(); ++index)
                 {
                     ASSERT_TRUE(packedOutputMatches(inputs[index]->outputBuffers[0], fallbackExpected[index]))
                         << "rZF reference is not byte-repeatable: output_index=" << index;
                 }
                 for (auto* input : inputs)
                 {
                     requireCudaSuccess(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(input->outputBuffers[0].address()),
                                                       0, input->outputBuffers[0].size(), stream.get()), "clear fallback output");
                 }
                 ml.setupAndRun(dynamic, "multiple MU fallback");
                 requireCudaSuccess(cuStreamSynchronize(stream.get()), "multiple MU fallback sync");
                 for (std::size_t index = 0; index < inputs.size(); ++index)
                 {
                     EXPECT_TRUE(packedOutputMatches(inputs[index]->outputBuffers[0], fallbackExpected[index]))
                         << "fallback output_index=" << index;
                 }
             }
         }
     }
 }

 [[nodiscard]] bool startsWith(const std::string_view value, const std::string_view prefix)
 {
     return value.starts_with(prefix);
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
         << "Usage: " << executable
         << " --ml-bfw-runtime PATH --ml-bfw-tv-dir DIR --ml-bfw-output-dir DIR [options]\n\n"
         << "Options:\n"
         << "  --ml-bfw-runtime PATH          lib_ml_bfw_runtime shared library\n"
         << "  --ml-bfw-tv-dir DIR            directory containing channel HDF5 TVs\n"
         << "  --ml-bfw-output-dir DIR        required directory for per-TV MI HDF5 files\n"
         << "  --ml-bfw-snr-db VALUE          finite per-UE MLBF SNR in dB; clipped to "
            "[-10, 40] (default 0)\n"
        << "  --ml-bfw-mi-noise-var VALUE    MI noise variance (default 1)\n"
         << "  --ml-bfw-rzf-lambda VALUE      public rZF regularizer (default 0.01)\n"
         << "  --ml-bfw-gpu INDEX             CUDA device index (default 0)\n"
         << "  --ml-bfw-skip-missing-assets   return CTest skip when validation assets are absent\n"
         << "  --ml-bfw-help                  show this help\n";
 }

 [[nodiscard]] bool parseOptions(int& argc, char** argv)
 {
     if (const char* value = std::getenv("ML_BFW_RUNTIME")) g_options.runtime = value;
     if (const char* value = std::getenv("ML_BFW_TV_DIR")) g_options.tvDir = value;
     if (const char* value = std::getenv("ML_BFW_OUTPUT_DIR")) g_options.outputDir = value;
     if (const char* value = std::getenv("ML_BFW_SNR_DB")) {
         g_options.snrDb = parseDouble(value, "ML_BFW_SNR_DB");
     }
     if (const char* value = std::getenv("ML_BFW_MI_NOISE_VAR")) {
         g_options.noiseVariance = parseDouble(value, "ML_BFW_MI_NOISE_VAR");
     }
     if (const char* value = std::getenv("ML_BFW_RZF_LAMBDA")) {
         g_options.rzfLambda = parseDouble(value, "ML_BFW_RZF_LAMBDA");
     }
     if (const char* value = std::getenv("ML_BFW_GPU")) {
         g_options.gpu = parseInt(value, "ML_BFW_GPU");
     }

     int writeIndex = 1;
     for (int readIndex = 1; readIndex < argc; ++readIndex) {
         const std::string argument = argv[readIndex];
         if (argument == "--ml-bfw-help") {
             printUsage(argv[0]);
             return false;
         }
         auto parsePath = [&](const std::string_view option, std::filesystem::path& destination) {
             destination = optionValue(argc, argv, readIndex, option);
         };
         if (argument == "--ml-bfw-runtime") {
             parsePath(argument, g_options.runtime);
         } else if (startsWith(argument, "--ml-bfw-runtime=")) {
             g_options.runtime = argument.substr(std::string{"--ml-bfw-runtime="}.size());
         } else if (argument == "--ml-bfw-tv-dir") {
             parsePath(argument, g_options.tvDir);
         } else if (startsWith(argument, "--ml-bfw-tv-dir=")) {
             g_options.tvDir = argument.substr(std::string{"--ml-bfw-tv-dir="}.size());
         } else if (argument == "--ml-bfw-output-dir") {
             parsePath(argument, g_options.outputDir);
         } else if (startsWith(argument, "--ml-bfw-output-dir=")) {
             g_options.outputDir = argument.substr(std::string{"--ml-bfw-output-dir="}.size());
         } else if (argument == "--ml-bfw-snr-db") {
             g_options.snrDb = parseDouble(
                 optionValue(argc, argv, readIndex, argument), argument);
         } else if (startsWith(argument, "--ml-bfw-snr-db=")) {
             g_options.snrDb = parseDouble(
                 argument.substr(std::string{"--ml-bfw-snr-db="}.size()), argument);
         } else if (argument == "--ml-bfw-mi-noise-var") {
             g_options.noiseVariance = parseDouble(
                 optionValue(argc, argv, readIndex, argument), argument);
         } else if (startsWith(argument, "--ml-bfw-mi-noise-var=")) {
             g_options.noiseVariance = parseDouble(
                 argument.substr(std::string{"--ml-bfw-mi-noise-var="}.size()), argument);
         } else if (argument == "--ml-bfw-rzf-lambda") {
             g_options.rzfLambda = parseDouble(
                 optionValue(argc, argv, readIndex, argument), argument);
         } else if (startsWith(argument, "--ml-bfw-rzf-lambda=")) {
             g_options.rzfLambda = parseDouble(
                 argument.substr(std::string{"--ml-bfw-rzf-lambda="}.size()), argument);
         } else if (argument == "--ml-bfw-gpu") {
             g_options.gpu = parseInt(optionValue(argc, argv, readIndex, argument), argument);
         } else if (startsWith(argument, "--ml-bfw-gpu=")) {
             g_options.gpu = parseInt(
                 argument.substr(std::string{"--ml-bfw-gpu="}.size()), argument);
         } else if (argument == "--ml-bfw-skip-missing-assets") {
             g_options.skipMissingAssets = true;
         } else if (startsWith(argument, "--ml-bfw-")) {
             throw std::runtime_error("unknown ML-based BFW option: " + argument);
         } else {
             argv[writeIndex++] = argv[readIndex];
         }
     }
     argc = writeIndex;
     return true;
 }

 void preflight()
 {
     if (g_options.runtime.empty() || !std::filesystem::is_regular_file(g_options.runtime)) {
         throw MissingAssetError(
             "--ml-bfw-runtime must name an existing runtime shared library");
     }
     if (g_options.tvDir.empty() || !std::filesystem::is_directory(g_options.tvDir)) {
         throw MissingAssetError("--ml-bfw-tv-dir must name an existing directory");
     }
     if (g_options.outputDir.empty()) {
         throw std::runtime_error("--ml-bfw-output-dir is required");
     }
     if (g_options.gpu < 0) {
         throw std::runtime_error("--ml-bfw-gpu must be non-negative");
     }
     if (!std::isfinite(g_options.snrDb)) {
         throw std::runtime_error("--ml-bfw-snr-db must be finite");
     }
     g_options.snrDb = std::clamp(g_options.snrDb, -10.0, 40.0);
     if (g_options.noiseVariance <= 0.0) {
         throw std::runtime_error("--ml-bfw-mi-noise-var must be positive");
     }
     if (g_options.rzfLambda <= 0.0) {
         throw std::runtime_error("--ml-bfw-rzf-lambda must be positive");
     }

     std::error_code error;
     const bool outputExists = std::filesystem::exists(g_options.outputDir, error);
     if (error) {
         throw std::runtime_error(
             "cannot inspect ML-based BFW output directory: " + g_options.outputDir.string());
     }
     if (outputExists && !std::filesystem::is_directory(g_options.outputDir, error)) {
         throw std::runtime_error(
             "ML-based BFW output path is not a directory: " + g_options.outputDir.string());
     }
     if (!outputExists && !std::filesystem::create_directories(g_options.outputDir, error)) {
         throw std::runtime_error(
             "cannot create ML-based BFW output directory: " + g_options.outputDir.string());
     }
     if (error) {
         throw std::runtime_error(
             "cannot prepare ML-based BFW output directory: " + g_options.outputDir.string());
     }

     for (const auto& entry : std::filesystem::directory_iterator(g_options.tvDir)) {
         if (!entry.is_regular_file()) {
             continue;
         }
         if (entry.path().filename().string().ends_with("_mi_output.h5")) {
             continue;
         }
         if (H5Fis_hdf5(entry.path().c_str()) > 0) {
             g_tvFiles.push_back(entry.path());
         }
     }
     std::sort(g_tvFiles.begin(), g_tvFiles.end());
     if (g_tvFiles.empty()) {
         throw std::runtime_error("no HDF5 files found in " + g_options.tvDir.string());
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
     } catch (const MissingAssetError& error) {
         std::cerr << "ML-based BFW validation assets unavailable: " << error.what() << '\n';
         printUsage(argv[0]);
         return g_options.skipMissingAssets ? 77 : 2;
     } catch (const std::exception& error) {
         std::cerr << "ML-based BFW validation preflight failed: " << error.what() << '\n';
         printUsage(argv[0]);
         return 2;
     }

     ::testing::InitGoogleTest(&argc, argv);
     return RUN_ALL_TESTS();
 }
