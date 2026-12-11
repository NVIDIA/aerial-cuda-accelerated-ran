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

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <cuda.h>
#include <hdf5.h>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wnon-virtual-dtor"
#pragma GCC diagnostic ignored "-Wold-style-cast"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wshadow"
#endif
#include "config_reader.hpp"
#include "gpu3gppchanApi.hpp"
#include "sls_chan.cuh"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace {

constexpr float kTolerance = 1e-3f;

/**
 * Require a condition or terminate the example with a descriptive error.
 *
 * @param[in] condition Condition expected to be true.
 * @param[in] message Failure text used when @p condition is false.
 * @throws std::runtime_error If @p condition is false.
 */
void require(const bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

/**
 * Require two values to agree within an absolute tolerance.
 *
 * @param[in] actual Value produced by the code under test.
 * @param[in] expected Reference value.
 * @param[in] message Failure text used when the values differ too much.
 * @param[in] tolerance Maximum permitted absolute difference.
 * @throws std::runtime_error If either value or the tolerance is non-finite,
 *         the tolerance is negative, or the absolute difference exceeds it.
 */
void requireNear(const float actual, const float expected, const std::string& message,
                 const float tolerance = kTolerance) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        !std::isfinite(tolerance) || tolerance < 0.0f ||
        std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(
            message + ": expected " + std::to_string(expected) + ", got " +
            std::to_string(actual));
    }
}

/**
 * Return a human-readable CUDA Driver API status description.
 *
 * @param[in] status CUDA Driver API result to describe.
 * @return CUDA's description for @p status, or a fallback description when unavailable.
 */
std::string getCuErrorDescription(const CUresult status) {
    const char* error_description{};
    if (cuGetErrorString(status, &error_description) != CUDA_SUCCESS ||
        error_description == nullptr) {
        return "unknown CUDA Driver API error";
    }
    return error_description;
}

/**
 * Determine whether a CUDA status means this host cannot run the GPU example.
 *
 * @param[in] status CUDA Driver API result to classify.
 * @return `true` for an unavailable CUDA environment; otherwise `false`.
 */
[[nodiscard]] bool isCudaEnvironmentUnavailable(const CUresult status) {
    switch (status) {
    case CUDA_ERROR_NO_DEVICE:
    case CUDA_ERROR_DEINITIALIZED:
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_STUB_LIBRARY:
    case CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER:
    case CUDA_ERROR_SYSTEM_DRIVER_MISMATCH:
    case CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE:
        return true;
    default:
        return false;
    }
}

/**
 * Represent a CUDA environment that is unavailable for the GPU example.
 */
class CudaEnvironmentUnavailable final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/**
 * Throws an error appropriate to a CUDA test-stream setup failure.
 *
 * @param[in] status CUDA Driver API result to classify.
 * @param[in] operation Description of the failed CUDA operation.
 * @throws CudaEnvironmentUnavailable When no usable CUDA environment is available.
 * @throws std::runtime_error When the setup error is unexpected.
 */
[[noreturn]] void throwCudaSetupError(const CUresult status, const char* operation) {
    const std::string message = std::string(operation) + ": " +
                                getCuErrorDescription(status);
    if (isCudaEnvironmentUnavailable(status)) {
        throw CudaEnvironmentUnavailable(message);
    }
    throw std::runtime_error(message);
}

class CudaTestStream final {
public:
    /**
     * Create a non-blocking CUDA stream, retaining a primary context when needed.
     *
     * @throws CudaEnvironmentUnavailable If no usable CUDA environment is available.
     * @throws std::runtime_error If CUDA setup fails unexpectedly.
     */
    CudaTestStream() {
        CUcontext current_context{};
        const CUresult current_context_status = cuCtxGetCurrent(&current_context);
        if (current_context_status != CUDA_SUCCESS) {
            throwCudaSetupError(
                current_context_status, "failed to query the current CUDA context");
        }

        if (current_context == nullptr) {
            const CUresult device_status = cuDeviceGet(&m_primary_device, 0);
            if (device_status != CUDA_SUCCESS) {
                throwCudaSetupError(device_status, "failed to get CUDA device 0");
            }

            const CUresult retain_status =
                cuDevicePrimaryCtxRetain(&m_primary_context, m_primary_device);
            if (retain_status != CUDA_SUCCESS) {
                throwCudaSetupError(
                    retain_status, "failed to retain the CUDA primary context");
            }
            m_owns_primary_context = true;

            const CUresult set_current_status = cuCtxSetCurrent(m_primary_context);
            if (set_current_status != CUDA_SUCCESS) {
                releasePrimaryContext();
                throwCudaSetupError(
                    set_current_status, "failed to make the CUDA primary context current");
            }
        }

        const CUresult stream_status = cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING);
        if (stream_status != CUDA_SUCCESS) {
            releasePrimaryContext();
            throwCudaSetupError(
                stream_status, "failed to create the non-blocking CUDA test stream");
        }
    }

    /**
     * Disable copying of CUDA stream ownership.
     */
    CudaTestStream(const CudaTestStream&) = delete;

    /**
     * Disable copy assignment of CUDA stream ownership.
     */
    CudaTestStream& operator=(const CudaTestStream&) = delete;

    /**
     * Destroy the CUDA stream and release any retained primary context.
     */
    ~CudaTestStream() {
        if (m_stream != nullptr) {
            (void)cuStreamDestroy(m_stream);
        }
        releasePrimaryContext();
    }

    /**
     * Return the managed CUDA stream.
     *
     * @return Non-blocking CUDA stream created by the constructor.
     */
    [[nodiscard]] CUstream get() const { return m_stream; }

private:
    /**
     * Release the retained primary CUDA context when this instance owns it.
     */
    void releasePrimaryContext() noexcept {
        if (!m_owns_primary_context) {
            return;
        }

        CUcontext current_context{};
        if (cuCtxGetCurrent(&current_context) == CUDA_SUCCESS &&
            current_context == m_primary_context) {
            (void)cuCtxSetCurrent(nullptr);
        }
        (void)cuDevicePrimaryCtxRelease(m_primary_device);
        m_owns_primary_context = false;
        m_primary_context = nullptr;
    }

    CUstream m_stream{};
    CUdevice m_primary_device{};
    CUcontext m_primary_context{};
    bool m_owns_primary_context{};
};

/**
 * Require a callable to throw a standard exception.
 *
 * @tparam Function Callable type under test.
 * @param[in] function Callable expected to throw.
 * @param[in] message Failure text used when @p function does not throw.
 * @throws std::runtime_error If @p function does not throw a standard exception.
 */
template <typename Function>
void requireThrows(Function&& function, const std::string& message) {
    try {
        function();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

/**
 * Compare two fixed-size arrays byte for byte.
 *
 * @tparam T Array element type.
 * @tparam N Number of elements in each array.
 * @param[in] lhs First array.
 * @param[in] rhs Second array.
 * @return `true` when the arrays have identical byte representations; otherwise `false`.
 */
template <typename T, std::size_t N>
bool equalArray(const T (&lhs)[N], const T (&rhs)[N]) {
    return std::memcmp(lhs, rhs, sizeof(lhs)) == 0;
}

/**
 * Compare all cluster and ray fields used to detect state regeneration.
 *
 * @param[in] lhs First cluster-parameter snapshot.
 * @param[in] rhs Second cluster-parameter snapshot.
 * @return `true` when every compared field is identical; otherwise `false`.
 */
bool equalClusterParams(const ClusterParams& lhs, const ClusterParams& rhs) {
    return lhs.nCluster == rhs.nCluster &&
           lhs.nRayPerCluster == rhs.nRayPerCluster &&
           equalArray(lhs.delays, rhs.delays) &&
           equalArray(lhs.powers, rhs.powers) &&
           equalArray(lhs.strongest2clustersIdx, rhs.strongest2clustersIdx) &&
           equalArray(lhs.phi_n_AoA, rhs.phi_n_AoA) &&
           equalArray(lhs.phi_n_AoD, rhs.phi_n_AoD) &&
           equalArray(lhs.theta_n_ZOD, rhs.theta_n_ZOD) &&
           equalArray(lhs.theta_n_ZOA, rhs.theta_n_ZOA) &&
           equalArray(lhs.xpr, rhs.xpr) &&
           equalArray(lhs.randomPhases, rhs.randomPhases) &&
           equalArray(lhs.phi_n_m_AoA, rhs.phi_n_m_AoA) &&
           equalArray(lhs.phi_n_m_AoD, rhs.phi_n_m_AoD) &&
           equalArray(lhs.theta_n_m_ZOD, rhs.theta_n_m_ZOD) &&
           equalArray(lhs.theta_n_m_ZOA, rhs.theta_n_m_ZOA);
}

/**
 * Create the single-element antenna panel used by the example topology.
 *
 * @return Configured single-element antenna panel.
 */
AntPanelConfig makeSingleAntennaPanel() {
    AntPanelConfig panel{};
    panel.nAnt = 1;
    panel.antModel = 0;
    for (auto& dimension : panel.antSize) {
        dimension = 1;
    }
    panel.antSpacing[0] = 0.0f;
    panel.antSpacing[1] = 0.0f;
    panel.antSpacing[2] = 0.5f;
    panel.antSpacing[3] = 0.5f;
    panel.antPolarAngles[0] = 0.0f;
    panel.antPolarAngles[1] = 90.0f;
    return panel;
}

/**
 * Create the common simulation configuration for a CPU or GPU example run.
 *
 * @param[in] cpu_only_mode Whether to configure CPU-only execution.
 * @return Simulation configuration for the requested execution mode.
 */
SimConfig makeSystemLevelSimConfig(const bool cpu_only_mode) {
    SimConfig config{};
    config.cpu_only_mode = cpu_only_mode ? 1 : 0;
    config.internal_memory_mode = 1;
    config.run_mode = 0;
    config.center_freq_hz = 3.0e9f;
    config.n_prb = 1;
    config.n_prbg = 1;
    config.n_snapshot_per_slot = 1;
    return config;
}

/**
 * Create a forced-LOS urban configuration used by the trajectory checks.
 *
 * @param[in] scenario UMa or UMi channel scenario.
 * @param[in] n_site Number of sites in the supported topology.
 * @param[in] n_ut Number of UEs in the topology.
 * @param[in] enable_wraparound Whether UE mobility wrap-around is enabled.
 * @return System-level configuration for the requested urban topology.
 */
SystemLevelConfig makeUrbanSystemConfig(const Scenario scenario, const uint32_t n_site,
                                        const uint32_t n_ut,
                                        const bool enable_wraparound) {
    SystemLevelConfig config{};
    config.scenario = scenario;
    config.n_site = n_site;
    config.n_sector_per_site = 3;
    config.n_ut = n_ut;
    config.o2i_building_penetr_loss_ind = 0;
    config.force_indoor_ratio = 0.0f;
    config.force_los_prob[0] = 1.0f;
    config.force_los_prob[1] = 1.0f;
    config.enable_per_tti_lsp = 2;
    config.enable_propagation_delay = 0;
    config.enable_ue_mobility_wraparound = enable_wraparound ? 1 : 0;
    return config;
}

/**
 * Create the forced-LOS 19-site UMi configuration used by the trajectory checks.
 *
 * @param[in] enable_wraparound Whether UE mobility wrap-around is enabled.
 * @param[in] n_ut Number of UEs in the topology.
 * @return System-level configuration for the requested 19-site UMi topology.
 */
SystemLevelConfig make19SiteUmiSystemConfig(const bool enable_wraparound,
                                            const uint32_t n_ut = 1) {
    return makeUrbanSystemConfig(Scenario::UMi, 19, n_ut, enable_wraparound);
}

/**
 * Create one outdoor terrestrial UE configuration for a deterministic test.
 *
 * @param[in] uid UE identifier.
 * @param[in] location Initial UE location in meters.
 * @param[in] velocity UE velocity in meters per second.
 * @return Configured external UE entry.
 */
UtParamCfg makeMobileUe(const uint32_t uid, const Coordinate& location,
                        const Coordinate& velocity) {
    UtParamCfg ue{};
    ue.uid = uid;
    ue.loc = location;
    ue.outdoor_ind = 1;
    ue.antPanelIdx = 1;
    ue.antPanelOrientation[0] = 90.0f;
    ue.velocity[0] = velocity.x;
    ue.velocity[1] = velocity.y;
    ue.velocity[2] = velocity.z;
    return ue;
}

/**
 * Create one externally positioned mobile UE with the example antenna panels.
 *
 * @param[in] initial_location Initial UE location in meters.
 * @param[in] velocity UE velocity in meters per second.
 * @return External configuration containing the configured UE and antenna panels.
 */
ExternalConfig makeMobileUeConfig(const Coordinate& initial_location,
                                  const Coordinate& velocity) {
    ExternalConfig config{};
    const AntPanelConfig panel = makeSingleAntennaPanel();
    config.ant_panel_config = {panel, panel};

    config.ut_config.push_back(makeMobileUe(0, initial_location, velocity));
    return config;
}

/**
 * Create externally positioned mobile UEs with the example antenna panels.
 *
 * @param[in] ues UE configurations to preserve in the external configuration.
 * @return External configuration containing the supplied UEs and example antenna panels.
 */
ExternalConfig makeMobileUeConfig(const std::vector<UtParamCfg>& ues) {
    ExternalConfig config{};
    const AntPanelConfig panel = makeSingleAntennaPanel();
    config.ant_panel_config = {panel, panel};
    config.ut_config = ues;
    return config;
}

using ChannelModel = StatisChanModelFloat;
using ChannelModelPtr = std::unique_ptr<ChannelModel, decltype(&destroyStatisChanModelFloat)>;

/**
 * Create a channel model owned by the matching API deleter.
 *
 * @param[in] sim_config Simulation configuration.
 * @param[in] system_config System-level topology and mobility configuration.
 * @param[in] link_config Link-level channel configuration.
 * @param[in] external_config External topology configuration.
 * @param[in] stream CUDA stream used by GPU mode, or `nullptr` for CPU mode.
 * @return Channel-model pointer returned by the API factory with its required deleter.
 */
ChannelModelPtr makeChannel(const SimConfig& sim_config,
                            const SystemLevelConfig& system_config,
                            const LinkLevelConfig& link_config,
                            const ExternalConfig& external_config,
                            CUstream stream = nullptr) {
    return ChannelModelPtr{
        createStatisChanModelFloat(
            &sim_config, &system_config, &link_config, &external_config, 17, stream),
        &destroyStatisChanModelFloat};
}

/**
 * Run one selected sector-to-UE link for a single TTI.
 *
 * @param[in,out] channel Channel model to update and execute.
 * @param[in] ref_time Reference time in seconds.
 * @param[in] active_cell Selected cell ID; defaults to cell zero.
 * @param[in] continuous_fading Whether this run continues the prior fading realization.
 */
void runSingleActiveLink(ChannelModel& channel, const float ref_time,
                         const uint16_t active_cell = 0,
                         const uint8_t continuous_fading = 1) {
    const std::vector<uint16_t> active_cells{active_cell};
    static const std::vector<std::vector<uint16_t>> active_uts{{0}};
    channel.run(ref_time, continuous_fading, active_cells, active_uts);
}

constexpr std::size_t kSubcarriersPerPrb{12};
using ScCfrSamples = std::array<cuComplex, kSubcarriersPerPrb>;

/**
 * Copy and validate the active-link subcarrier CFR from device memory.
 *
 * @param[in] channel GPU channel model that owns the active CFR buffer.
 * @return Finite, non-zero CFR samples copied to host memory.
 * @throws std::runtime_error If the CFR buffer is unavailable, invalid, or cannot be copied.
 */
ScCfrSamples copyScCfrToHost(ChannelModel& channel) {
    const cuComplex* const device_cfr = channel.getFreqChanSc(0);
    require(device_cfr != nullptr, "GPU run_mode 2 did not expose SC CFR");

    ScCfrSamples cfr{};
    const CUresult copy_status = cuMemcpyDtoH(
        cfr.data(), reinterpret_cast<CUdeviceptr>(device_cfr), sizeof(cfr));
    require(copy_status == CUDA_SUCCESS,
            std::string("failed to copy GPU SC CFR: ") +
                getCuErrorDescription(copy_status));

    bool has_nonzero{};
    for (const cuComplex& coefficient : cfr) {
        require(std::isfinite(coefficient.x) && std::isfinite(coefficient.y),
                "GPU SC CFR contains a non-finite coefficient");
        has_nonzero = has_nonzero || coefficient.x != 0.0f || coefficient.y != 0.0f;
    }
    require(has_nonzero, "GPU SC CFR contains only zero coefficients");
    return cfr;
}

/**
 * Enter and later remove a private temporary directory used for HDF5 diagnostics.
 *
 * Runtime sensing-target and target-link state has no public host snapshot API. The
 * end-to-end sensing regression therefore reads the existing HDF5 diagnostic output
 * instead of adding a production getter solely for this test. The dump API writes to
 * the current directory, so this guard isolates and removes those generated files.
 *
 * @param[in] scratch_directory Empty directory reserved for this example invocation.
 * @throws std::runtime_error If the directory cannot be prepared or made current.
 */
class ScopedScratchDirectory final {
public:
    /**
     * Create the scratch directory and make it the process working directory.
     *
     * @param[in] scratch_directory Empty directory reserved for this example invocation.
     * @throws std::runtime_error If the directory cannot be prepared or made current.
     */
    explicit ScopedScratchDirectory(const std::filesystem::path& scratch_directory)
        : previous_directory_(std::filesystem::current_path()),
          scratch_directory_(scratch_directory) {
        std::error_code error;
        std::filesystem::remove_all(scratch_directory_, error);
        require(!error, "failed to clear HDF5 scratch directory: " + error.message());
        std::filesystem::create_directories(scratch_directory_, error);
        require(!error, "failed to create HDF5 scratch directory: " + error.message());
        std::filesystem::current_path(scratch_directory_, error);
        require(!error, "failed to enter HDF5 scratch directory: " + error.message());
    }

    /**
     * Disable copying of process working-directory ownership.
     */
    ScopedScratchDirectory(const ScopedScratchDirectory&) = delete;

    /**
     * Disable copy assignment of process working-directory ownership.
     */
    ScopedScratchDirectory& operator=(const ScopedScratchDirectory&) = delete;

    /**
     * Restore the original working directory and remove the private scratch data.
     */
    ~ScopedScratchDirectory() {
        std::error_code error;
        std::filesystem::current_path(previous_directory_, error);
        error.clear();
        std::filesystem::remove_all(scratch_directory_, error);
    }

private:
    std::filesystem::path previous_directory_;
    std::filesystem::path scratch_directory_;
};

/**
 * Read all single-precision values from one HDF5 dataset.
 *
 * @param[in] filename HDF5 file that contains the requested dataset.
 * @param[in] dataset_path Absolute dataset path within @p filename.
 * @return Values in the dataset's native storage order.
 * @throws std::runtime_error If the file, dataset, dataspace, or read operation fails.
 */
std::vector<float> readH5FloatDataset(const std::filesystem::path& filename,
                                      const std::string& dataset_path) {
    const std::string filename_text = filename.string();
    const hid_t file = H5Fopen(filename_text.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    require(file >= 0, "failed to open HDF5 diagnostic file " + filename.string());

    const hid_t dataset = H5Dopen2(file, dataset_path.c_str(), H5P_DEFAULT);
    if (dataset < 0) {
        (void)H5Fclose(file);
        require(false, "failed to open HDF5 dataset " + dataset_path);
    }
    const hid_t dataspace = H5Dget_space(dataset);
    if (dataspace < 0) {
        (void)H5Dclose(dataset);
        (void)H5Fclose(file);
        require(false, "failed to open HDF5 dataspace " + dataset_path);
    }
    const hssize_t element_count = H5Sget_simple_extent_npoints(dataspace);
    if (element_count <= 0) {
        (void)H5Sclose(dataspace);
        (void)H5Dclose(dataset);
        (void)H5Fclose(file);
        throw std::runtime_error("HDF5 dataset is empty: " + dataset_path);
    }
    std::vector<float> values(static_cast<std::size_t>(element_count));
    constexpr hid_t all_dataspace = static_cast<hid_t>(0);
    const herr_t read_status = H5Dread(
        dataset, H5T_NATIVE_FLOAT, all_dataspace, all_dataspace, H5P_DEFAULT, values.data());
    const herr_t dataspace_close_status = H5Sclose(dataspace);
    const herr_t dataset_close_status = H5Dclose(dataset);
    const herr_t file_close_status = H5Fclose(file);
    require(read_status >= 0 && dataspace_close_status >= 0 && dataset_close_status >= 0 &&
                file_close_status >= 0,
            "failed to read HDF5 dataset " + dataset_path);
    return values;
}

/**
 * Return the first scalar in a nonempty single-precision HDF5 dataset.
 *
 * @param[in] filename HDF5 file that contains the requested dataset.
 * @param[in] dataset_path Absolute dataset path within @p filename.
 * @return First stored value in the requested dataset.
 * @throws std::runtime_error If the dataset cannot be read or is empty.
 */
float readFirstH5Float(const std::filesystem::path& filename,
                       const std::string& dataset_path) {
    const std::vector<float> values = readH5FloatDataset(filename, dataset_path);
    require(!values.empty(), "HDF5 dataset is empty: " + dataset_path);
    return values.front();
}

/**
 * Record the target state and the first monostatic target-link location from an HDF5 dump.
 */
struct StH5Snapshot {
    Coordinate location{};
    Coordinate velocity{};
    Coordinate target_link_location{};
};

/**
 * Read one generated sensing target and its first target-link coordinate from HDF5.
 *
 * @param[in] filename HDF5 diagnostic file generated by the channel model.
 * @return Snapshot of target state and monostatic target-link geometry.
 * @throws std::runtime_error If required ISAC datasets are unavailable.
 */
StH5Snapshot readStH5Snapshot(const std::filesystem::path& filename) {
    StH5Snapshot snapshot{};
    snapshot.location.x = readFirstH5Float(filename, "/topology/stParams/loc_x");
    snapshot.location.y = readFirstH5Float(filename, "/topology/stParams/loc_y");
    snapshot.location.z = readFirstH5Float(filename, "/topology/stParams/loc_z");
    snapshot.velocity.x = readFirstH5Float(filename, "/topology/stParams/velocity_x");
    snapshot.velocity.y = readFirstH5Float(filename, "/topology/stParams/velocity_y");
    snapshot.velocity.z = readFirstH5Float(filename, "/topology/stParams/velocity_z");
    snapshot.target_link_location.x =
        readFirstH5Float(filename, "/topology/isacTargetLinks/target_loc_x");
    snapshot.target_link_location.y =
        readFirstH5Float(filename, "/topology/isacTargetLinks/target_loc_y");
    snapshot.target_link_location.z =
        readFirstH5Float(filename, "/topology/isacTargetLinks/target_loc_z");
    return snapshot;
}

/**
 * Determine whether two subcarrier CFR snapshots differ.
 *
 * @param[in] lhs First CFR snapshot.
 * @param[in] rhs Second CFR snapshot.
 * @return `true` when any subcarrier coefficient differs; otherwise `false`.
 */
bool differsScCfr(const ScCfrSamples& lhs, const ScCfrSamples& rhs) {
    for (std::size_t index{}; index < lhs.size(); ++index) {
        if (lhs[index].x != rhs[index].x || lhs[index].y != rhs[index].y) {
            return true;
        }
    }
    return false;
}

/**
 * Return the built-in 3GPP location for one physical site.
 *
 * @param[in] site_index Zero-based site index in a 1-, 7-, or 19-site topology.
 * @param[in] isd Inter-site distance in meters.
 * @return Site coordinate in meters, with the central site at the origin.
 */
Coordinate builtInSiteLocation(const uint32_t site_index, const float isd) {
    Coordinate location{};
    if (site_index == 0) {
        return location;
    }
    if (site_index < 7) {
        const float angle = static_cast<float>(site_index - 1) * static_cast<float>(M_PI) / 3.0f +
                            static_cast<float>(M_PI) / 6.0f;
        location.x = std::cos(angle) * isd;
        location.y = std::sin(angle) * isd;
        return location;
    }

    const float angle = static_cast<float>(site_index - 7) * static_cast<float>(M_PI) / 6.0f;
    const float cell_radius = isd / std::sqrt(3.0f);
    const float radius = (site_index % 2 == 1) ? 3.0f * cell_radius : 2.0f * isd;
    location.x = std::cos(angle) * radius;
    location.y = std::sin(angle) * radius;
    return location;
}

/**
 * Build three co-sited sectors for every site in a built-in topology.
 *
 * @param[in] n_site Number of physical sites to create.
 * @param[in] isd Inter-site distance in meters.
 * @return Cell parameters for three sectors at each built-in site location.
 */
std::vector<CellParam> makeBuiltInCells(const uint32_t n_site, const float isd) {
    std::vector<CellParam> cells;
    cells.reserve(n_site * 3);
    for (uint32_t site_index = 0; site_index < n_site; ++site_index) {
        for (uint32_t sector_index = 0; sector_index < 3; ++sector_index) {
            CellParam cell{};
            cell.cid = site_index * 3 + sector_index;
            cell.siteId = site_index;
            cell.loc = builtInSiteLocation(site_index, isd);
            cell.loc.z = 25.0f;
            cells.push_back(cell);
        }
    }
    return cells;
}

/**
 * Build the physical site locations that define the original service map.
 *
 * @param[in] n_site Number of physical sites to create.
 * @param[in] isd Inter-site distance in meters.
 * @return Built-in physical site coordinates in site-ID order.
 */
std::vector<Coordinate> makeBuiltInServiceSiteLocations(const uint32_t n_site,
                                                         const float isd) {
    std::vector<Coordinate> locations;
    locations.reserve(n_site);
    for (uint32_t site_index{}; site_index < n_site; ++site_index) {
        locations.push_back(builtInSiteLocation(site_index, isd));
    }
    return locations;
}

/**
 * Determine whether a coordinate is inside one site's nominal service hexagon.
 *
 * @param[in] location Coordinate to test.
 * @param[in] site_location Center of the site-service hexagon.
 * @param[in] isd Inter-site distance in meters.
 * @return `true` when @p location is inside or on the tolerance-expanded hexagon;
 *         otherwise `false`.
 */
[[nodiscard]] bool isInSiteServiceHex(const Coordinate& location,
                                      const Coordinate& site_location,
                                      const float isd) {
    const float dx = std::abs(location.x - site_location.x);
    const float dy = std::abs(location.y - site_location.y);
    return dy <= 0.5f * isd + kTolerance &&
           std::sqrt(3.0f) * dx + dy <= isd + kTolerance;
}

/**
 * Determine whether a coordinate is inside any original-cluster service hexagon.
 *
 * @param[in] location Coordinate to test.
 * @param[in] service_site_locations Physical site centers in the original cluster.
 * @param[in] isd Inter-site distance in meters.
 * @return `true` when @p location is inside at least one service hexagon; otherwise `false`.
 */
[[nodiscard]] bool isInOriginalClusterServiceMap(
    const Coordinate& location, const std::vector<Coordinate>& service_site_locations,
    const float isd) {
    for (const Coordinate& site_location : service_site_locations) {
        if (isInSiteServiceHex(location, site_location, isd)) {
            return true;
        }
    }
    return false;
}

/**
 * Require a coordinate to remain in the original-cluster service map.
 *
 * @param[in] location Coordinate to test.
 * @param[in] service_site_locations Physical site centers in the original cluster.
 * @param[in] isd Inter-site distance in meters.
 * @param[in] message Failure text used when @p location is outside the service map.
 * @throws std::runtime_error If @p location is outside the service map.
 */
void requireInOriginalClusterServiceMap(
    const Coordinate& location, const std::vector<Coordinate>& service_site_locations,
    const float isd, const std::string& message) {
    require(isInOriginalClusterServiceMap(location, service_site_locations, isd), message);
}

/**
 * Verify virtual-site image offsets and external topology validation.
 *
 * @throws std::runtime_error If an image offset, closest-image selection, or topology check fails.
 */
void testImageGeometry(const float isd = 500.0f) {
    const float sqrt3 = std::sqrt(3.0f);
    const float expected_offsets[SLS_WRAP_AROUND_IMAGE_COUNT][2] = {
        {0.0f, 0.0f},
        {sqrt3 * isd, 4.0f * isd},
        {-sqrt3 * isd, -4.0f * isd},
        {1.5f * sqrt3 * isd, -3.5f * isd},
        {-1.5f * sqrt3 * isd, 3.5f * isd},
        {2.5f * sqrt3 * isd, 0.5f * isd},
        {-2.5f * sqrt3 * isd, -0.5f * isd},
    };
    for (uint8_t image = 0; image < SLS_WRAP_AROUND_IMAGE_COUNT; ++image) {
        float offset_x{};
        float offset_y{};
        getWrapAroundImageOffset(2, isd, image, offset_x, offset_y);
        requireNear(offset_x, expected_offsets[image][0], "19-site image x offset");
        requireNear(offset_y, expected_offsets[image][1], "19-site image y offset");
    }

    const Coordinate site{0.0f, 0.0f, 25.0f};
    const Coordinate ue{sqrt3 * isd + 10.0f, 4.0f * isd, 1.5f};
    uint8_t selected_image{};
    const Coordinate virtual_site = getWrapAroundVirtualSiteLocation(
        site, ue, 2, isd, true, &selected_image);
    require(selected_image == 1, "nearest 19-site virtual image was not selected");
    requireNear(calculateDistance2D(virtual_site, ue), 10.0f,
                "virtual-site distance should use the selected image");

    // Exercise every supported topology size. Each cluster has a different
    // lattice basis and site-index range.
    validateWrapAroundTopology(makeBuiltInCells(1, isd), 0, isd);
    validateWrapAroundTopology(makeBuiltInCells(7, isd), 1, isd);
    validateWrapAroundTopology(makeBuiltInCells(19, isd), 2, isd);

    auto translated_topology = makeBuiltInCells(19, isd);
    for (CellParam& cell : translated_topology) {
        cell.loc.x += 123.0f;
        cell.loc.y -= 456.0f;
    }
    validateWrapAroundTopology(translated_topology, 2, isd);

    requireThrows(
        [&isd] { validateWrapAroundTopology(makeBuiltInCells(1, isd), 0, 0.0f); },
        "wrap-around topology validation accepted zero ISD");
    requireThrows(
        [&isd] {
            validateWrapAroundTopology(
                makeBuiltInCells(1, isd), 0, std::numeric_limits<float>::infinity());
        },
        "wrap-around topology validation accepted non-finite ISD");
    requireThrows(
        [&isd] { validateWrapAroundTopology(makeBuiltInCells(7, isd), 2, isd); },
        "wrap-around topology validation accepted a mismatched tier/site count");

    auto out_of_range_site_id = makeBuiltInCells(7, isd);
    for (uint32_t sector{}; sector < 3; ++sector) {
        out_of_range_site_id[sector].siteId = 7;
    }
    requireThrows(
        [&out_of_range_site_id, isd] {
            validateWrapAroundTopology(out_of_range_site_id, 1, isd);
        },
        "wrap-around topology validation accepted an out-of-range site ID");

    auto missing_site = makeBuiltInCells(7, isd);
    for (uint32_t sector{}; sector < 3; ++sector) {
        CellParam& replacement = missing_site[6 * 3 + sector];
        replacement.siteId = 5;
        replacement.loc = missing_site[5 * 3].loc;
    }
    requireThrows(
        [&missing_site, isd] { validateWrapAroundTopology(missing_site, 1, isd); },
        "wrap-around topology validation accepted a missing site ID");

    auto rotated_topology = makeBuiltInCells(7, isd);
    constexpr float rotation_rad = static_cast<float>(M_PI) / 6.0f;
    for (CellParam& cell : rotated_topology) {
        const float x = cell.loc.x;
        const float y = cell.loc.y;
        cell.loc.x = std::cos(rotation_rad) * x - std::sin(rotation_rad) * y;
        cell.loc.y = std::sin(rotation_rad) * x + std::cos(rotation_rad) * y;
    }
    requireThrows(
        [&rotated_topology, isd] {
            validateWrapAroundTopology(rotated_topology, 1, isd);
        },
        "wrap-around topology validation accepted a rotated layout");

    auto misspaced_topology = makeBuiltInCells(7, isd);
    for (uint32_t sector{}; sector < 3; ++sector) {
        misspaced_topology[3 + sector].loc.x += 20.0f;
    }
    requireThrows(
        [&misspaced_topology, isd] {
            validateWrapAroundTopology(misspaced_topology, 1, isd);
        },
        "wrap-around topology validation accepted a misspaced layout");

    auto non_colocated_sectors = makeBuiltInCells(19, isd);
    non_colocated_sectors[0].loc.x += 1.0f;
    requireThrows(
        [&non_colocated_sectors, isd] {
            validateWrapAroundTopology(non_colocated_sectors, 2, isd);
        },
        "wrap-around topology validation accepted non-co-sited sectors");
}

/**
 * Verify helper-level 7- and 19-site seam crossings and disabled behavior.
 *
 * @throws std::runtime_error If a coordinate is not retained or re-entered as expected.
 */
void testTrajectoryHelpers(const float isd = 500.0f) {
    const std::vector<Coordinate> one_site_locations =
        makeBuiltInServiceSiteLocations(1, isd);
    const std::vector<Coordinate> seven_site_locations =
        makeBuiltInServiceSiteLocations(7, isd);
    const std::vector<Coordinate> nineteen_site_locations =
        makeBuiltInServiceSiteLocations(19, isd);

    Coordinate one_site_retained{0.0f, 0.49f * isd, 1.5f};
    require(!applyWrapAroundToUe(
                one_site_retained, one_site_locations, Coordinate{}, 0, isd, true, nullptr),
            "1-site UE inside the service hexagon was wrapped");
    Coordinate one_site_unwrapped{0.0f, 0.51f * isd, 1.5f};
    WrapAroundTransition one_site_transition{};
    require(applyWrapAroundToUe(
                one_site_unwrapped, one_site_locations, Coordinate{}, 0, isd, true,
                &one_site_transition),
            "1-site trajectory leaving the service hexagon did not re-enter");
    require(one_site_transition.lattice_a == 1 && one_site_transition.lattice_b == 0,
            "1-site outer-edge crossing selected the wrong lattice translation");
    requireNear(one_site_unwrapped.x, 0.0f, "1-site outer-edge re-entry x");
    requireNear(one_site_unwrapped.y, -0.49f * isd, "1-site outer-edge re-entry y");
    requireInOriginalClusterServiceMap(
        one_site_unwrapped, one_site_locations, isd,
        "1-site re-entry did not land in the original service map");

    // Link and exercise the established origin-centered helper signatures so
    // their compatibility symbols cannot disappear unnoticed.
    Coordinate legacy_coordinate{0.0f, 0.51f * isd, 1.5f};
    applyWrapAroundToUe(legacy_coordinate, 0, isd, true);
    requireNear(legacy_coordinate.y, -0.49f * isd,
                "legacy coordinate helper re-entry y");

    UtParam legacy_all_ue{};
    legacy_all_ue.loc = Coordinate{0.0f, 0.51f * isd, 1.5f};
    std::vector<UtParam> legacy_all_ues{legacy_all_ue};
    applyWrapAroundToAllUes(legacy_all_ues, 0, isd, true);
    requireNear(legacy_all_ues[0].loc.y, -0.49f * isd,
                "legacy all-UE helper re-entry y");

    UtParam legacy_single_update{};
    legacy_single_update.loc = Coordinate{0.0f, 0.49f * isd, 1.5f};
    legacy_single_update.velocity[1] = 0.02f * isd;
    std::mt19937 legacy_rng{17};
    updateUtLocationWithWrapAround(
        legacy_single_update, 1.0f, 0.0f, one_site_locations, 0.0f, 0, isd,
        true, legacy_rng);
    requireNear(legacy_single_update.loc.y, -0.49f * isd,
                "legacy single-UE mobility helper re-entry y");

    UtParam legacy_batch_update{};
    legacy_batch_update.loc = Coordinate{0.0f, 0.49f * isd, 1.5f};
    legacy_batch_update.velocity[1] = 0.02f * isd;
    std::vector<UtParam> legacy_batch_ues{legacy_batch_update};
    updateAllUtLocationsWithWrapAround(
        legacy_batch_ues, 1.0f, 0.0f, makeBuiltInCells(1, isd), 0.0f, 0,
        isd, true, 17);
    requireNear(legacy_batch_ues[0].loc.y, -0.49f * isd,
                "legacy batch mobility helper re-entry y");

    // These coordinates lie in the outer physical site hexagons even though
    // they fall outside the old Wigner--Seitz representative.  The UE must
    // remain where it is while it is still in the original cell cluster.
    Coordinate seven_site_retained{0.25f * isd, 1.35f * isd, 1.5f};
    requireInOriginalClusterServiceMap(
        seven_site_retained, seven_site_locations, isd,
        "7-site retention coordinate is not inside the original service map");
    WrapAroundTransition seven_site_retained_transition{};
    require(!applyWrapAroundToUe(
                seven_site_retained, seven_site_locations, Coordinate{}, 1, isd, true,
                &seven_site_retained_transition),
            "7-site UE inside an outer service hexagon was wrapped");
    requireNear(seven_site_retained.x, 0.25f * isd,
                "7-site in-service coordinate changed on x");
    requireNear(seven_site_retained.y, 1.35f * isd,
                "7-site in-service coordinate changed on y");
    require(seven_site_retained_transition.lattice_a == 0 &&
                seven_site_retained_transition.lattice_b == 0,
            "7-site in-service coordinate reported a lattice translation");

    float seven_site_ax{};
    float seven_site_ay{};
    getWrapAroundImageOffset(1, isd, 1, seven_site_ax, seven_site_ay);
    Coordinate seven_site_unwrapped{0.0f, 1.51f * isd, 1.5f};
    require(!isInOriginalClusterServiceMap(seven_site_unwrapped, seven_site_locations, isd),
            "7-site outer-edge test coordinate did not leave the service map");
    WrapAroundTransition seven_site_transition{};
    require(applyWrapAroundToUe(
                seven_site_unwrapped, seven_site_locations, Coordinate{}, 1, isd, true,
                &seven_site_transition),
            "7-site trajectory leaving an outer service hexagon did not re-enter");
    require(seven_site_transition.lattice_a == 1 && seven_site_transition.lattice_b == 0,
            "7-site outer-edge crossing selected the wrong lattice translation");
    requireNear(seven_site_unwrapped.x, -seven_site_ax,
                "7-site outer-edge re-entry x");
    requireNear(seven_site_unwrapped.y, 1.51f * isd - seven_site_ay,
                "7-site outer-edge re-entry y");
    requireInOriginalClusterServiceMap(
        seven_site_unwrapped, seven_site_locations, isd,
        "7-site re-entry did not land in the original service map");

    float lattice_ax{};
    float lattice_ay{};
    getWrapAroundImageOffset(2, isd, 1, lattice_ax, lattice_ay);

    Coordinate nineteen_site_retained{0.25f * isd, 2.35f * isd, 1.5f};
    requireInOriginalClusterServiceMap(
        nineteen_site_retained, nineteen_site_locations, isd,
        "19-site retention coordinate is not inside the original service map");
    WrapAroundTransition nineteen_site_retained_transition{};
    require(!applyWrapAroundToUe(
                nineteen_site_retained, nineteen_site_locations, Coordinate{}, 2, isd, true,
                &nineteen_site_retained_transition),
            "19-site UE inside an outer service hexagon was wrapped");
    requireNear(nineteen_site_retained.x, 0.25f * isd,
                "19-site in-service coordinate changed on x");
    requireNear(nineteen_site_retained.y, 2.35f * isd,
                "19-site in-service coordinate changed on y");
    require(nineteen_site_retained_transition.lattice_a == 0 &&
                nineteen_site_retained_transition.lattice_b == 0,
            "19-site in-service coordinate reported a lattice translation");

    const Coordinate unwrapped_next{
        0.0f,
        2.51f * isd,
        1.5f,
    };
    const Coordinate initial{
        unwrapped_next.x - 0.04f * lattice_ax,
        unwrapped_next.y - 0.04f * lattice_ay,
        unwrapped_next.z,
    };
    requireInOriginalClusterServiceMap(
        initial, nineteen_site_locations, isd,
        "19-site trajectory did not start in the original service map");
    require(!isInOriginalClusterServiceMap(unwrapped_next, nineteen_site_locations, isd),
            "19-site outer-edge test coordinate did not leave the service map");
    const Coordinate expected_reentry{
        unwrapped_next.x - lattice_ax,
        unwrapped_next.y - lattice_ay,
        unwrapped_next.z,
    };

    Coordinate wrapped_next = unwrapped_next;
    WrapAroundTransition transition{};
    const bool did_wrap = applyWrapAroundToUe(
        wrapped_next, nineteen_site_locations, Coordinate{}, 2, isd, true, &transition);
    require(did_wrap, "enabled trajectory did not re-enter through an outer service edge");
    require(transition.lattice_a == 1 && transition.lattice_b == 0,
            "enabled trajectory selected the wrong lattice translation");
    requireNear(wrapped_next.x, expected_reentry.x, "enabled trajectory x re-entry");
    requireNear(wrapped_next.y, expected_reentry.y, "enabled trajectory y re-entry");
    requireInOriginalClusterServiceMap(
        wrapped_next, nineteen_site_locations, isd,
        "19-site re-entry did not land in the original service map");
    std::printf(
        "wraparound trace enabled: unwrapped=(%.3f, %.3f) -> wrapped=(%.3f, %.3f), "
        "lattice=(%d, %d)\n",
        static_cast<double>(transition.unwrapped_location.x),
        static_cast<double>(transition.unwrapped_location.y),
        static_cast<double>(transition.wrapped_location.x),
        static_cast<double>(transition.wrapped_location.y),
        transition.lattice_a, transition.lattice_b);

    // Exercise the same integration path used by slsChan::run() against the
    // complete built-in 19-site topology, rather than only applying the
    // coordinate helper in isolation.
    UtParam enabled_ut{};
    enabled_ut.loc = initial;
    enabled_ut.velocity[0] = 0.04f * lattice_ax;
    enabled_ut.velocity[1] = 0.04f * lattice_ay;
    std::vector<UtParam> enabled_uts{enabled_ut};
    bool enabled_update_did_wrap{};
    updateAllUtLocationsWithWrapAround(
        enabled_uts, 1.0f, 0.0f, makeBuiltInCells(19, isd), 0.0f, 2, isd,
        true, 1, &enabled_update_did_wrap);
    require(enabled_update_did_wrap,
            "19-site mobility update did not report an outer service-edge re-entry");
    requireNear(enabled_uts[0].loc.x, expected_reentry.x,
                "19-site mobility update x re-entry");
    requireNear(enabled_uts[0].loc.y, expected_reentry.y,
                "19-site mobility update y re-entry");
    requireInOriginalClusterServiceMap(
        enabled_uts[0].loc, nineteen_site_locations, isd,
        "19-site mobility update left the UE outside the original service map");
    std::printf(
        "wraparound trace 19-site topology: unwrapped=(%.3f, %.3f) -> "
        "wrapped=(%.3f, %.3f)\n",
        static_cast<double>(unwrapped_next.x), static_cast<double>(unwrapped_next.y),
        static_cast<double>(enabled_uts[0].loc.x),
        static_cast<double>(enabled_uts[0].loc.y));

    Coordinate disabled_next = unwrapped_next;
    const bool disabled_did_wrap = applyWrapAroundToUe(
        disabled_next, nineteen_site_locations, Coordinate{}, 2, isd, false, nullptr);
    require(!disabled_did_wrap, "disabled trajectory unexpectedly wrapped");
    requireNear(disabled_next.x, unwrapped_next.x, "disabled trajectory x must remain unwrapped");
    requireNear(disabled_next.y, unwrapped_next.y, "disabled trajectory y must remain unwrapped");
    std::printf(
        "wraparound trace disabled: unwrapped=(%.3f, %.3f) -> retained=(%.3f, %.3f)\n",
        static_cast<double>(unwrapped_next.x), static_cast<double>(unwrapped_next.y),
        static_cast<double>(disabled_next.x), static_cast<double>(disabled_next.y));

    UtParam ut{};
    ut.loc = initial;
    ut.velocity[0] = 0.04f * lattice_ax;
    ut.velocity[1] = 0.04f * lattice_ay;
    std::vector<UtParam> uts{ut};
    bool update_did_wrap = true;
    updateAllUtLocationsWithWrapAround(
        uts, 1.0f, 0.0f, makeBuiltInCells(19, isd), 0.0f, 2, isd, false, 1,
        &update_did_wrap);
    require(!update_did_wrap, "disabled update unexpectedly reported a wrap");
    requireNear(uts[0].loc.x, unwrapped_next.x,
                "disabled mobility update must continue beyond layout x limit");
    requireNear(uts[0].loc.y, unwrapped_next.y,
                "disabled mobility update must continue beyond layout y limit");
}

/** Verify configured ISDs in built-in/external geometry and mobility on either backend. */
void testConfiguredUrbanIsd(const bool cpu_only_mode, const CUstream stream) {
    const SimConfig sim_config = makeSystemLevelSimConfig(cpu_only_mode);
    const LinkLevelConfig link_config{};
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const ScopedScratchDirectory scratch(
        std::filesystem::temp_directory_path() / ("gpu3gppchan_isd_" + std::to_string(nonce)));
    for (const Scenario scenario : {Scenario::UMa, Scenario::UMi}) {
        for (const float isd : {200.0f, 350.0f, 500.0f}) {
            testImageGeometry(isd);
            testTrajectoryHelpers(isd);
            // Full channel construction generates costly per-site correlation fields.
            // Cover each ISD at one site, plus the consumer's multi-site UMa 200 m case.
            for (const uint32_t n_site : {1U, 7U}) {
                if (n_site > 1 && isd != 200.0f) {
                    continue;
                }
                const uint32_t tiers = n_site == 1 ? 0U : (n_site == 7 ? 1U : 2U);
                const float tier = static_cast<float>(tiers);
                // Independent upper-edge crossing and tier-specific lattice translation.
                const float ax = tier * std::sqrt(3.0f) * 0.5f * isd;
                const float ay = (1.0f + 1.5f * tier) * isd;
                const Coordinate unwrapped{0.0f, (tier + 0.51f) * isd, 1.5f};
                const Coordinate initial{unwrapped.x - 0.04f * ax,
                                         unwrapped.y - 0.04f * ay, 1.5f};
                const Coordinate velocity{0.04f * ax, 0.04f * ay, 0.0f};
                const Coordinate canonical{unwrapped.x - ax, unwrapped.y - ay, 1.5f};
                const uint16_t active_cell = n_site == 1 ? 0 : (n_site == 7 ? 12 : 42);
                SystemLevelConfig system_config =
                    makeUrbanSystemConfig(scenario, n_site, 1, true);
                system_config.isd = isd;
                for (const bool external_cells : {false, true}) {
                    if (n_site > 1 && !external_cells) {
                        continue;
                    }
                    ExternalConfig external_config = makeMobileUeConfig(initial, velocity);
                    if (external_cells) {
                        external_config.cell_config = makeBuiltInCells(n_site, isd);
                        for (CellParam& cell : external_config.cell_config) {
                            cell.loc.z = scenario == Scenario::UMa ? 25.0f : 10.0f;
                        }
                    }
                    auto channel = makeChannel(
                        sim_config, system_config, link_config, external_config, stream);
                    require(channel != nullptr, "configured ISD channel construction failed");
                    channel->dump_topology_to_yaml("topology.yaml");
                    const YAML::Node topology = YAML::LoadFile("topology.yaml");
                    requireNear(topology["topology"]["ISD"].as<float>(), isd,
                                "topology ignored configured ISD");
                    const auto reference_cells = makeBuiltInCells(n_site, isd);
                    const auto cells = topology["base_stations"];
                    require(cells.size() == reference_cells.size(), "incorrect site count");
                    for (std::size_t index{}; index < reference_cells.size(); ++index) {
                        requireNear(cells[index]["location"]["x"].as<float>(),
                                    reference_cells[index].loc.x, "site placement x", 1e-2f);
                        requireNear(cells[index]["location"]["y"].as<float>(),
                                    reference_cells[index].loc.y, "site placement y", 1e-2f);
                    }
                    runSingleActiveLink(*channel, 0.0f, active_cell);
                    runSingleActiveLink(*channel, 1.0f, active_cell);
                    const auto mobility = channel->getUtMobilitySnapshotsHost();
                    require(mobility.size() == 1 && mobility[0].wrapped_this_run == 1,
                            "configured ISD did not produce a seam crossing");
                    requireNear(mobility[0].loc.x, canonical.x, "configured ISD seam x");
                    requireNear(mobility[0].loc.y, canonical.y, "configured ISD seam y");
                    // The canonical UE is 0.49*ISD south of the selected cell image.
                    const LinkParams* links = channel->getLinkParamsHost();
                    require(links != nullptr, "configured ISD link snapshot missing");
                    const LinkParams& link = links[active_cell / 3];
                    const float d2d = 0.49f * isd;
                    const float height_difference = scenario == Scenario::UMa ? 23.5f : 8.5f;
                    const float d3d = std::hypot(d2d, height_difference);
                    requireNear(link.d2d, d2d, "configured ISD nearest-image d2d");
                    requireNear(link.d3d, d3d, "configured ISD nearest-image d3d");
                    requireNear(std::remainder(link.phi_LOS_AOD, 360.0f), -90.0f,
                                "configured ISD AOD");
                    requireNear(std::remainder(link.phi_LOS_AOA, 360.0f), 90.0f,
                                "configured ISD AOA");
                    const float zod = std::acos(-height_difference / d3d) * 180.0f /
                                      static_cast<float>(M_PI);
                    requireNear(link.theta_LOS_ZOD, zod, "configured ISD ZOD");
                    requireNear(link.theta_LOS_ZOA, 180.0f - zod, "configured ISD ZOA");
                }
            }
        }
    }
    std::puts(cpu_only_mode ? "configured ISD CPU matrix passed" :
                            "configured ISD GPU matrix passed");
}

/** Verify scenario defaults and reject unsupported explicit ISDs before execution. */
void testIsdValidationAndDefaults() {
    const SimConfig sim_config = makeSystemLevelSimConfig(true);
    const LinkLevelConfig link_config{};
    const ExternalConfig external_config =
        makeMobileUeConfig(Coordinate{50.0f, 0.0f, 1.5f}, Coordinate{});
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const ScopedScratchDirectory scratch(
        std::filesystem::temp_directory_path() / ("gpu3gppchan_isd_defaults_" + std::to_string(nonce)));
    for (const Scenario scenario : {Scenario::UMa, Scenario::UMi, Scenario::RMa}) {
        SystemLevelConfig system_config = makeUrbanSystemConfig(scenario, 1, 1, false);
        const float expected = scenario == Scenario::UMa ? 500.0f :
                               (scenario == Scenario::UMi ? 200.0f : 1732.0f);
        for (const bool explicit_isd : {false, true}) {
            if (scenario == Scenario::RMa && explicit_isd) {
                continue;
            }
            system_config.isd = explicit_isd ? expected : -1.0f;
            auto channel = makeChannel(sim_config, system_config, link_config, external_config);
            channel->dump_topology_to_yaml("topology.yaml");
            requireNear(YAML::LoadFile("topology.yaml")["topology"]["ISD"].as<float>(),
                        expected, "scenario default ISD changed");
        }
        const float below_range = scenario == Scenario::RMa ? 999.0f : 199.0f;
        const float above_range = scenario == Scenario::RMa ? 5001.0f : 501.0f;
        for (const float invalid : {0.0f, -2.0f, below_range, above_range,
                                   std::numeric_limits<float>::infinity(),
                                   -std::numeric_limits<float>::infinity(),
                                   std::numeric_limits<float>::quiet_NaN()}) {
            system_config.isd = invalid;
            requireThrows([&] {
                (void)makeChannel(sim_config, system_config, link_config, external_config);
            }, "unsupported ISD was accepted");
        }
    }
}

/**
 * Verify UMa velocity samples take effect after, rather than during, their call.
 *
 * @throws std::runtime_error If a velocity-only or partial velocity update moves a UE
 *         over the preceding interval or changes the wrong UE's velocity.
 */
void testVelocitySampleTemporalSemantics() {
    constexpr float uma_isd = 500.0f;
    const SimConfig sim_config = makeSystemLevelSimConfig(true);
    const SystemLevelConfig system_config =
        makeUrbanSystemConfig(Scenario::UMa, 1, 2, true);
    const LinkLevelConfig link_config{};
    const std::vector<UtParamCfg> ues{
        makeMobileUe(0, Coordinate{0.0f, 0.49f * uma_isd, 1.5f}, Coordinate{}),
        makeMobileUe(1, Coordinate{40.0f, 0.0f, 1.5f}, Coordinate{2.0f, 0.0f, 0.0f}),
    };
    const ExternalConfig external_config = makeMobileUeConfig(ues);
    auto channel = makeChannel(
        sim_config, system_config, link_config, external_config);
    require(channel != nullptr, "failed to create velocity-only regression channel");

    const std::vector<uint16_t> active_cells{0};
    const std::vector<std::vector<uint16_t>> active_uts{{0}};
    channel->run(0.0f, 1, active_cells, active_uts);
    const std::vector<UtMobilitySnapshot> initial =
        channel->getUtMobilitySnapshotsHost();
    require(initial.size() == 2, "velocity-only regression did not expose two UEs");

    float3 sampled_velocity{};
    sampled_velocity.x = 0.0f;
    sampled_velocity.y = 0.02f * uma_isd;
    sampled_velocity.z = 0.0f;
    channel->run(1.0f, 1, active_cells, active_uts, {}, {sampled_velocity});
    const std::vector<UtMobilitySnapshot> after_sample =
        channel->getUtMobilitySnapshotsHost();
    requireNear(after_sample[0].loc.x, initial[0].loc.x,
                "velocity-only sample retroactively moved UE 0 on x");
    requireNear(after_sample[0].loc.y, initial[0].loc.y,
                "velocity-only sample retroactively moved UE 0 on y");
    requireNear(after_sample[1].loc.x, initial[1].loc.x,
                "partial velocity sample moved omitted UE 1 on x");
    requireNear(after_sample[1].loc.y, initial[1].loc.y,
                "partial velocity sample moved omitted UE 1 on y");

    channel->run(2.0f, 1, active_cells, active_uts);
    const std::vector<UtMobilitySnapshot> after_builtin_motion =
        channel->getUtMobilitySnapshotsHost();
    requireNear(after_builtin_motion[0].loc.x, 0.0f,
                "updated velocity moved UE 0 unexpectedly on x");
    requireNear(after_builtin_motion[0].loc.y, -0.49f * uma_isd,
                "updated velocity did not wrap UE 0 on the next built-in update");
    require(after_builtin_motion[0].wrapped_this_run == 1,
            "next built-in update did not record UE 0's seam crossing");
    requireNear(after_builtin_motion[1].loc.x, 42.0f,
                "omitted UE 1 did not retain its prior velocity after a partial sample");
    requireNear(after_builtin_motion[1].loc.y, 0.0f,
                "omitted UE 1 moved unexpectedly on y after a partial sample");
    require(after_builtin_motion[1].wrapped_this_run == 0,
            "omitted UE 1 unexpectedly reported a wrap");
    requireInOriginalClusterServiceMap(
        after_builtin_motion[0].loc, makeBuiltInServiceSiteLocations(1, uma_isd), uma_isd,
        "velocity-only seam re-entry left UE 0 outside the one-site service map");
}

/**
 * Verify a complete UMa CPU channel run re-enters through a seven-site service-map edge.
 *
 * @throws std::runtime_error If the seven-site channel path does not retain the canonical
 *         coordinate and matching site-to-UE geometry after a seam crossing.
 */
void testSevenSiteSlsChanRunTrajectory() {
    constexpr float uma_isd = 500.0f;
    constexpr uint32_t active_site_index = 4;
    constexpr uint16_t active_cell = static_cast<uint16_t>(active_site_index * 3);
    // Independent tier-1 lattice vector A for ISD=500 m.
    constexpr float lattice_ax = 433.01270f;
    constexpr float lattice_ay = 1250.0f;

    const Coordinate unwrapped_location{0.0f, 1.51f * uma_isd, 1.5f};
    const Coordinate initial_location{
        unwrapped_location.x - 0.04f * lattice_ax,
        unwrapped_location.y - 0.04f * lattice_ay,
        unwrapped_location.z,
    };
    const Coordinate velocity{0.04f * lattice_ax, 0.04f * lattice_ay, 0.0f};
    const Coordinate canonical_location{
        unwrapped_location.x - lattice_ax,
        unwrapped_location.y - lattice_ay,
        unwrapped_location.z,
    };
    const std::vector<Coordinate> service_site_locations =
        makeBuiltInServiceSiteLocations(7, uma_isd);
    requireInOriginalClusterServiceMap(
        initial_location, service_site_locations, uma_isd,
        "seven-site trajectory did not start inside the original service map");
    require(!isInOriginalClusterServiceMap(
                unwrapped_location, service_site_locations, uma_isd),
            "seven-site trajectory did not leave the original service map");
    requireInOriginalClusterServiceMap(
        canonical_location, service_site_locations, uma_isd,
        "seven-site expected re-entry is not inside the original service map");

    const SimConfig sim_config = makeSystemLevelSimConfig(true);
    const SystemLevelConfig system_config =
        makeUrbanSystemConfig(Scenario::UMa, 7, 1, true);
    const LinkLevelConfig link_config{};
    const ExternalConfig external_config = makeMobileUeConfig(initial_location, velocity);
    auto channel = makeChannel(sim_config, system_config, link_config, external_config);
    require(channel != nullptr, "failed to create seven-site CPU channel model");

    runSingleActiveLink(*channel, 0.0f, active_cell);
    runSingleActiveLink(*channel, 1.0f, active_cell);
    const std::vector<UtMobilitySnapshot> mobility = channel->getUtMobilitySnapshotsHost();
    const LinkParams* links = channel->getLinkParamsHost();
    require(mobility.size() == 1 && links != nullptr,
            "seven-site channel did not expose mobility and link snapshots");
    require(mobility[0].wrapped_this_run == 1,
            "seven-site channel did not record its outer service-edge crossing");
    requireNear(mobility[0].loc.x, canonical_location.x,
                "seven-site channel re-entry x coordinate");
    requireNear(mobility[0].loc.y, canonical_location.y,
                "seven-site channel re-entry y coordinate");
    requireNear(links[active_site_index].d2d, 245.0f,
                "seven-site channel did not use canonical site-to-UE geometry");
    requireNear(links[active_site_index].d3d, 246.12446f,
                "seven-site channel did not use canonical three-dimensional geometry");
    requireNear(links[active_site_index].pathloss, 90.14783f,
                "seven-site channel did not match the UMa LOS pathloss reference", 1e-2f);
}

/**
 * Create a supported CPU-only TRP-monostatic sensing configuration.
 *
 * @param[in] enable_wraparound Whether sensing-target wrap-around is enabled.
 * @return One-site UMa, one-cell, one-target system-level sensing configuration.
 */
SystemLevelConfig makeMonostaticSensingSystemConfig(const bool enable_wraparound) {
    SystemLevelConfig config = makeUrbanSystemConfig(Scenario::UMa, 1, 1, false);
    config.n_sector_per_site = 1;
    config.isac_type = 1;
    config.n_st = 1;
    config.st_target_type = SensingTargetType::UAV;
    config.enable_st_mobility_wraparound = enable_wraparound ? 1 : 0;
    config.st_distribution_option[0] = 1;
    config.st_distribution_option[1] = 1;
    config.st_height[0] = 100.0f;
    config.st_height[1] = 100.0f;
    config.st_horizontal_speed[0] = 100.0f;
    config.st_horizontal_speed[1] = 100.0f;
    return config;
}

/**
 * Verify enabled and disabled UMa sensing-target mobility through the monostatic path.
 *
 * @throws std::runtime_error If a generated sensing target or its monostatic link geometry does
 *         not use the expected one-site re-entry coordinate, or if disabled motion is remapped.
 */
void testSensingTargetWrapAround(const float uma_isd = 500.0f) {
    const float scale = uma_isd / 500.0f;
    const float crossing_time = 7.5f * scale;
    // Fixed seed-17 target/drop references, scaled with the configured ISD. The point
    // differs from the expected canonical point by the independently derived
    // one-site lattice translation (sqrt(3)/2*ISD, -1.5*ISD).
    const Coordinate expected_initial_location{
        -120.27250f * scale, -61.85689f * scale, 100.0f};
    const Coordinate expected_velocity{
        63.70564f, -77.08172f, 0.0f};
    const Coordinate expected_unwrapped_location{
        357.51978f * scale, -639.96979f * scale, 100.0f};
    const Coordinate expected_wrapped_location{
        -75.49292f * scale, 110.03021f * scale, 100.0f};
    const SimConfig sim_config = makeSystemLevelSimConfig(true);
    const LinkLevelConfig link_config{};
    const ExternalConfig external_config = makeMobileUeConfig(
        Coordinate{40.0f, 0.0f, 1.5f}, Coordinate{});
    const std::vector<uint16_t> active_cells{0};
    const std::vector<std::vector<uint16_t>> active_uts{{0}};
    SystemLevelConfig enabled_system_config = makeMonostaticSensingSystemConfig(true);
    enabled_system_config.isd = uma_isd;
    const auto scratch_directory = std::filesystem::temp_directory_path() /
        ("gpu3gppchan_wraparound_st_" + std::to_string(
            reinterpret_cast<std::uintptr_t>(&enabled_system_config)) + "_" +
         std::to_string(static_cast<unsigned long long>(
             std::chrono::steady_clock::now().time_since_epoch().count())));
    const ScopedScratchDirectory scratch_guard(scratch_directory);

    auto enabled_channel = makeChannel(
        sim_config, enabled_system_config, link_config, external_config);
    require(enabled_channel != nullptr, "failed to create enabled monostatic sensing channel");
    enabled_channel->run(0.0f, 1, active_cells, active_uts);
    enabled_channel->saveSlsChanToH5File("_st_enabled_before");
    const std::filesystem::path enabled_before_file{
        "slsChanData_1sites_1uts_st_enabled_before_seed17.h5"};
    const StH5Snapshot enabled_before = readStH5Snapshot(enabled_before_file);
    const std::vector<Coordinate> one_site_locations{Coordinate{}};
    requireNear(enabled_before.location.x, expected_initial_location.x,
                "enabled sensing-target deterministic initial x");
    requireNear(enabled_before.location.y, expected_initial_location.y,
                "enabled sensing-target deterministic initial y");
    requireNear(enabled_before.location.z, expected_initial_location.z,
                "enabled sensing-target deterministic initial z");
    requireNear(enabled_before.velocity.x, expected_velocity.x,
                "enabled sensing-target deterministic velocity x");
    requireNear(enabled_before.velocity.y, expected_velocity.y,
                "enabled sensing-target deterministic velocity y");
    requireNear(enabled_before.velocity.z, expected_velocity.z,
                "enabled sensing-target deterministic velocity z");
    require(!isInOriginalClusterServiceMap(
                expected_unwrapped_location, one_site_locations, uma_isd),
            "sensing-target reference path did not leave the one-site service map");

    enabled_channel->run(crossing_time, 1, active_cells, active_uts);
    enabled_channel->saveSlsChanToH5File("_st_enabled_after");
    const StH5Snapshot enabled_after = readStH5Snapshot(
        "slsChanData_1sites_1uts_st_enabled_after_seed17.h5");
    requireNear(enabled_after.location.x, expected_wrapped_location.x,
                "enabled sensing-target wrap re-entry x");
    requireNear(enabled_after.location.y, expected_wrapped_location.y,
                "enabled sensing-target wrap re-entry y");
    requireNear(enabled_after.location.z, expected_wrapped_location.z,
                "enabled sensing-target wrap re-entry z");
    requireInOriginalClusterServiceMap(
        enabled_after.location, one_site_locations, uma_isd,
        "enabled sensing-target wrap left the target outside the one-site service map");
    requireNear(enabled_after.target_link_location.x, expected_wrapped_location.x,
                "monostatic target-link geometry did not use wrapped target x");
    requireNear(enabled_after.target_link_location.y, expected_wrapped_location.y,
                "monostatic target-link geometry did not use wrapped target y");
    requireNear(enabled_after.target_link_location.z, expected_wrapped_location.z,
                "monostatic target-link geometry did not use wrapped target z");

    enabled_channel.reset();
    SystemLevelConfig disabled_system_config = makeMonostaticSensingSystemConfig(false);
    disabled_system_config.isd = uma_isd;
    auto disabled_channel = makeChannel(
        sim_config, disabled_system_config, link_config, external_config);
    require(disabled_channel != nullptr, "failed to create disabled monostatic sensing channel");
    disabled_channel->run(0.0f, 1, active_cells, active_uts);
    disabled_channel->saveSlsChanToH5File("_st_disabled_before");
    const StH5Snapshot disabled_before = readStH5Snapshot(
        "slsChanData_1sites_1uts_st_disabled_before_seed17.h5");
    requireNear(disabled_before.location.x, expected_initial_location.x,
                "disabled sensing-target deterministic initial x");
    requireNear(disabled_before.location.y, expected_initial_location.y,
                "disabled sensing-target deterministic initial y");
    requireNear(disabled_before.location.z, expected_initial_location.z,
                "disabled sensing-target deterministic initial z");
    requireNear(disabled_before.velocity.x, expected_velocity.x,
                "disabled sensing-target deterministic velocity x");
    requireNear(disabled_before.velocity.y, expected_velocity.y,
                "disabled sensing-target deterministic velocity y");
    requireNear(disabled_before.velocity.z, expected_velocity.z,
                "disabled sensing-target deterministic velocity z");

    disabled_channel->run(crossing_time, 1, active_cells, active_uts);
    disabled_channel->saveSlsChanToH5File("_st_disabled_after");
    const StH5Snapshot disabled_after = readStH5Snapshot(
        "slsChanData_1sites_1uts_st_disabled_after_seed17.h5");
    requireNear(disabled_after.location.x, expected_unwrapped_location.x,
                "disabled sensing-target motion unexpectedly remapped x");
    requireNear(disabled_after.location.y, expected_unwrapped_location.y,
                "disabled sensing-target motion unexpectedly remapped y");
    requireNear(disabled_after.location.z, expected_unwrapped_location.z,
                "disabled sensing-target motion unexpectedly remapped z");
    requireNear(disabled_after.target_link_location.x, expected_unwrapped_location.x,
                "disabled monostatic target-link x unexpectedly remapped");
    requireNear(disabled_after.target_link_location.y, expected_unwrapped_location.y,
                "disabled monostatic target-link y unexpectedly remapped");
    requireNear(disabled_after.target_link_location.z, expected_unwrapped_location.z,
                "disabled monostatic target-link z unexpectedly remapped");
    require(!isInOriginalClusterServiceMap(
                disabled_after.location, one_site_locations, uma_isd),
            "disabled sensing-target location unexpectedly re-entered the service map");
}

/**
 * Verify CUDA environment statuses are classified for GPU-test skipping.
 *
 * @throws std::runtime_error If an unavailable or unexpected CUDA status is misclassified.
 */
void testCudaEnvironmentAvailabilityClassifier() {
    require(isCudaEnvironmentUnavailable(CUDA_ERROR_NO_DEVICE),
            "CUDA_ERROR_NO_DEVICE must skip the GPU regression");
    require(isCudaEnvironmentUnavailable(CUDA_ERROR_DEINITIALIZED),
            "CUDA_ERROR_DEINITIALIZED must skip the GPU regression");
    require(isCudaEnvironmentUnavailable(CUDA_ERROR_NOT_INITIALIZED),
            "CUDA_ERROR_NOT_INITIALIZED must skip the GPU regression");
    require(isCudaEnvironmentUnavailable(CUDA_ERROR_STUB_LIBRARY),
            "CUDA_ERROR_STUB_LIBRARY must skip the GPU regression");
    require(isCudaEnvironmentUnavailable(CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER),
            "CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER must skip the GPU regression");
    require(isCudaEnvironmentUnavailable(CUDA_ERROR_SYSTEM_DRIVER_MISMATCH),
            "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH must skip the GPU regression");
    require(isCudaEnvironmentUnavailable(CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE),
            "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE must skip the GPU regression");
    require(!isCudaEnvironmentUnavailable(CUDA_ERROR_INVALID_VALUE),
            "unexpected CUDA errors must fail the GPU regression");
}

/**
 * Verifies CUDA setup failures select the intended skip or failure path.
 *
 * @throws std::runtime_error If a CUDA setup failure is routed to the wrong path.
 */
void testCudaSetupErrorRouting() {
    constexpr std::array<CUresult, 7> unavailable_statuses{
        CUDA_ERROR_NO_DEVICE,
        CUDA_ERROR_DEINITIALIZED,
        CUDA_ERROR_NOT_INITIALIZED,
        CUDA_ERROR_STUB_LIBRARY,
        CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER,
        CUDA_ERROR_SYSTEM_DRIVER_MISMATCH,
        CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE,
    };
    for (const CUresult status : unavailable_statuses) {
        try {
            throwCudaSetupError(status, "test CUDA setup failure");
        } catch (const CudaEnvironmentUnavailable&) {
            continue;
        } catch (const std::exception&) {
            throw std::runtime_error(
                "unavailable CUDA setup error was not routed to the GPU-test skip path");
        }
        throw std::runtime_error(
            "unavailable CUDA setup error did not throw from the GPU-test skip path");
    }

    try {
        throwCudaSetupError(CUDA_ERROR_INVALID_VALUE, "test CUDA setup failure");
    } catch (const CudaEnvironmentUnavailable&) {
        throw std::runtime_error(
            "unexpected CUDA setup error was incorrectly routed to the GPU-test skip path");
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("unexpected CUDA setup error did not throw");
}

/**
 * Verify a CPU channel run preserves seam state while refreshing large-scale geometry.
 *
 * @throws std::runtime_error If the 19-site CPU trajectory or channel state is incorrect.
 */
void testSlsChanRunTrajectory() {
    constexpr float umi_isd = 200.0f;
    constexpr uint32_t active_site_index = 14;
    constexpr uint16_t active_cell = static_cast<uint16_t>(active_site_index * 3);
    constexpr std::size_t active_link_index = active_site_index;
    // Tier-2 lattice vector A for ISD=200 m. Keep this reference independent
    // of getWrapAroundImageOffset(), which is exercised separately above.
    constexpr float lattice_ax = 346.41016f;
    constexpr float lattice_ay = 800.0f;

    // Exit above the top outer site hexagon, then re-enter through the
    // matching lower-left outer site hexagon.  Using 0.04 A per run also
    // makes the later 25-run reset interval add exactly one lattice vector.
    const Coordinate unwrapped_location{
        0.0f,
        2.51f * umi_isd,
        1.5f,
    };
    const Coordinate initial_location{
        unwrapped_location.x - 0.04f * lattice_ax,
        unwrapped_location.y - 0.04f * lattice_ay,
        unwrapped_location.z,
    };
    const Coordinate velocity{
        0.04f * lattice_ax,
        0.04f * lattice_ay,
        0.0f,
    };
    const Coordinate canonical_location{
        unwrapped_location.x - lattice_ax,
        unwrapped_location.y - lattice_ay,
        unwrapped_location.z,
    };
    const std::vector<Coordinate> service_site_locations =
        makeBuiltInServiceSiteLocations(19, umi_isd);
    requireInOriginalClusterServiceMap(
        initial_location, service_site_locations, umi_isd,
        "CPU trajectory did not start inside the original service map");
    require(!isInOriginalClusterServiceMap(
                unwrapped_location, service_site_locations, umi_isd),
            "CPU trajectory did not leave an outer physical service hexagon");
    requireInOriginalClusterServiceMap(
        canonical_location, service_site_locations, umi_isd,
        "CPU expected re-entry is not inside the original service map");
    // Independently calculated reference values for physical site 14 at
    // (-346.41016, -200, 10) m. At the initial position its nearest image is
    // (0, 600, 10) m; after re-entry the physical copy is nearest. Both LOS
    // distances are below the corrected 180 m UMi breakpoint.
    constexpr float initial_d2d = 130.73638f;
    constexpr float initial_d3d = 131.01240f;
    constexpr float expected_initial_pathloss = 86.40599f;
    constexpr float canonical_d2d = 98.0f;
    constexpr float canonical_d3d = 98.36793f;
    constexpr float expected_wrapped_pathloss = 83.79235f;
    constexpr float unwrapped_d2d = 782.81799f;

    const SimConfig sim_config = makeSystemLevelSimConfig(true);
    const SystemLevelConfig enabled_system_config = make19SiteUmiSystemConfig(true);
    const ExternalConfig enabled_external_config =
        makeMobileUeConfig(initial_location, velocity);
    const LinkLevelConfig link_config{};
    auto enabled_channel = makeChannel(
        sim_config, enabled_system_config, link_config, enabled_external_config);
    require(enabled_channel != nullptr, "failed to create CPU-only 19-site channel model");

    runSingleActiveLink(*enabled_channel, 0.0f, active_cell);
    require(enabled_channel->getNumSiteUtLinks() == 19,
            "19-site channel model did not expose one link per site");
    require(enabled_channel->getNumActiveLinks() == 1,
            "single-cell run did not retain one active link");
    const std::vector<UtMobilitySnapshot> initial_mobility =
        enabled_channel->getUtMobilitySnapshotsHost();
    require(initial_mobility.size() == 1,
            "CPU channel did not expose the externally supplied UE location");
    requireNear(initial_mobility[0].loc.x, initial_location.x,
                "CPU channel changed an initial coordinate inside an outer service hexagon on x");
    requireNear(initial_mobility[0].loc.y, initial_location.y,
                "CPU channel changed an initial coordinate inside an outer service hexagon on y");
    require(initial_mobility[0].wrapped_this_run == 0,
            "CPU channel marked an initial in-service coordinate as wrapped");
    const LinkParams* initial_links = enabled_channel->getLinkParamsHost();
    const ClusterParams* initial_clusters = enabled_channel->getClusterParamsHost();
    require(initial_links != nullptr && initial_clusters != nullptr,
            "CPU-only channel model did not expose host link snapshots");
    const LinkParams initial_link = initial_links[active_link_index];
    const ClusterParams initial_cluster = initial_clusters[active_link_index];
    require(initial_link.losInd == 1, "forced LOS setup did not produce a LOS initial link");
    requireNear(initial_link.d2d, initial_d2d,
                "CPU initial d2d did not match the independent geometry oracle");
    requireNear(initial_link.d3d, initial_d3d,
                "CPU initial d3d did not match the independent geometry oracle");
    requireNear(initial_link.pathloss, expected_initial_pathloss,
                "CPU initial pathloss did not match the UMi LOS oracle", 1e-2f);

    runSingleActiveLink(*enabled_channel, 1.0f, active_cell);
    const std::vector<UtMobilitySnapshot> reentered_mobility =
        enabled_channel->getUtMobilitySnapshotsHost();
    require(reentered_mobility.size() == 1,
            "CPU channel lost the UE mobility snapshot after outer-edge crossing");
    requireNear(reentered_mobility[0].loc.x, canonical_location.x,
                "CPU channel did not re-enter the original service map on x");
    requireNear(reentered_mobility[0].loc.y, canonical_location.y,
                "CPU channel did not re-enter the original service map on y");
    require(reentered_mobility[0].wrapped_this_run == 1,
            "CPU channel did not record the outer service-edge re-entry");
    requireInOriginalClusterServiceMap(
        reentered_mobility[0].loc, service_site_locations, umi_isd,
        "CPU channel left the UE outside the original service map after re-entry");
    const LinkParams* wrapped_links = enabled_channel->getLinkParamsHost();
    const ClusterParams* wrapped_clusters = enabled_channel->getClusterParamsHost();
    require(wrapped_links != nullptr && wrapped_clusters != nullptr,
            "CPU-only channel model lost snapshots after the seam crossing");
    const LinkParams wrapped_link = wrapped_links[active_link_index];
    const ClusterParams wrapped_cluster = wrapped_clusters[active_link_index];
    requireNear(wrapped_link.d2d, canonical_d2d,
                "slsChan::run() did not use the canonical 19-site UE location");
    requireNear(wrapped_link.d3d, canonical_d3d,
                "CPU seam d3d did not match the independent geometry oracle");
    requireNear(wrapped_link.pathloss, expected_wrapped_pathloss,
                "CPU seam pathloss did not match the UMi LOS oracle", 1e-2f);
    require(std::abs(wrapped_link.d2d - unwrapped_d2d) > 1.0f,
            "slsChan::run() used the unwrapped distance after a seam crossing");
    require(std::abs(wrapped_link.pathloss - initial_link.pathloss) > 0.05f,
            "seam crossing did not recalculate geometry-dependent pathloss");
    require(equalClusterParams(initial_cluster, wrapped_cluster),
            "ordinary seam crossing did not preserve the prior cluster/ray state");
    std::printf(
        "wraparound slsChan trace enabled: d2d %.3f -> %.3f (unwrapped %.3f), "
        "pathloss %.3f -> %.3f\n",
        static_cast<double>(initial_link.d2d), static_cast<double>(wrapped_link.d2d),
        static_cast<double>(unwrapped_d2d), static_cast<double>(initial_link.pathloss),
        static_cast<double>(wrapped_link.pathloss));

    // A new drop / LOS override is not an ordinary continuous seam crossing.
    // It must regenerate dependent LSPs and clusters rather than retaining the
    // state above.  Use a deterministic NLOS override so the regression is
    // observable through both K and the cluster count.
    enabled_channel->reset();
    std::array<uint8_t, 19> force_nlos{};
    force_nlos.fill(SLS_LOS_OVERRIDE_NONE);
    force_nlos[active_site_index] = 0;
    require(enabled_channel->setLosOverride(force_nlos.data(), force_nlos.size()),
            "failed to apply deterministic LOS override after reset");
    runSingleActiveLink(*enabled_channel, 26.0f, active_cell);
    const LinkParams* reset_links = enabled_channel->getLinkParamsHost();
    const ClusterParams* reset_clusters = enabled_channel->getClusterParamsHost();
    require(reset_links != nullptr && reset_clusters != nullptr,
            "CPU-only channel model lost snapshots after reset seam crossing");
    requireNear(reset_links[active_link_index].d2d, canonical_d2d,
                "reset seam crossing did not retain canonical 19-site geometry");
    require(reset_links[active_link_index].losInd == 0,
            "LOS override was not regenerated at reset seam crossing");
    requireNear(reset_links[active_link_index].K, 0.0f,
                "NLOS reset seam crossing retained the stale LOS K-factor");
    require(reset_clusters[active_link_index].nCluster != wrapped_cluster.nCluster,
            "reset seam crossing retained the stale LOS cluster count");
    require(!equalClusterParams(wrapped_cluster, reset_clusters[active_link_index]),
            "reset seam crossing retained the stale cluster/ray realization");
    std::printf(
        "wraparound slsChan trace reset: d2d %.3f, LOS=%u, K=%.3f, clusters %u -> %u\n",
        static_cast<double>(reset_links[active_link_index].d2d),
        static_cast<unsigned int>(reset_links[active_link_index].losInd),
        static_cast<double>(reset_links[active_link_index].K),
        static_cast<unsigned int>(wrapped_cluster.nCluster),
        static_cast<unsigned int>(reset_clusters[active_link_index].nCluster));

    const SystemLevelConfig disabled_system_config = make19SiteUmiSystemConfig(false);
    const ExternalConfig disabled_external_config =
        makeMobileUeConfig(initial_location, velocity);
    auto disabled_channel = makeChannel(
        sim_config, disabled_system_config, link_config, disabled_external_config);
    require(disabled_channel != nullptr, "failed to create disabled CPU-only 19-site channel model");
    runSingleActiveLink(*disabled_channel, 0.0f, active_cell);
    runSingleActiveLink(*disabled_channel, 1.0f, active_cell);
    const std::vector<UtMobilitySnapshot> disabled_mobility =
        disabled_channel->getUtMobilitySnapshotsHost();
    require(disabled_mobility.size() == 1,
            "disabled CPU channel did not expose the UE mobility snapshot");
    requireNear(disabled_mobility[0].loc.x, unwrapped_location.x,
                "disabled CPU channel did not retain the unwrapped UE x coordinate");
    requireNear(disabled_mobility[0].loc.y, unwrapped_location.y,
                "disabled CPU channel did not retain the unwrapped UE y coordinate");
    require(disabled_mobility[0].wrapped_this_run == 0,
            "disabled CPU channel incorrectly reported a wrap");
    const LinkParams* disabled_links = disabled_channel->getLinkParamsHost();
    require(disabled_links != nullptr, "disabled channel model did not expose host link snapshots");
    requireNear(disabled_links[active_link_index].d2d, unwrapped_d2d,
                "disabled slsChan::run() unexpectedly canonicalized the UE position");
    require(std::abs(disabled_links[active_link_index].d2d - canonical_d2d) > 1.0f,
            "disabled slsChan::run() did not retain the unwrapped trajectory");
    std::printf(
        "wraparound slsChan trace disabled: d2d %.3f (canonical would be %.3f)\n",
        static_cast<double>(disabled_links[active_link_index].d2d),
        static_cast<double>(canonical_d2d));
}

/**
 * Verify rejected partial/unprepared-floor updates preserve UE and channel state.
 *
 * @param[in] cpu_only_mode Whether to exercise CPU or GPU processing.
 * @param[in] stream Stream for GPU processing, or nullptr for CPU processing.
 * @throws std::runtime_error If rejection changes location, LOS, LSP, or clusters.
 */
void testLocationUpdateRejection(const bool cpu_only_mode, const CUstream stream) {
    const SimConfig sim_config = makeSystemLevelSimConfig(cpu_only_mode);
    SystemLevelConfig system_config = makeUrbanSystemConfig(Scenario::UMa, 1, 2, true);
    system_config.enable_per_tti_lsp = 1;
    const LinkLevelConfig link_config{};
    ExternalConfig external_config = makeMobileUeConfig(std::vector<UtParamCfg>{
        makeMobileUe(0, Coordinate{100.0f, 0.0f, 1.5f}, Coordinate{}),
        makeMobileUe(1, Coordinate{50.0f, -50.0f, 1.5f}, Coordinate{2.0f, 0.0f, 0.0f}),
    });
    external_config.ut_config[1].outdoor_ind = 0;
    auto channel = makeChannel(sim_config, system_config, link_config, external_config, stream);
    require(channel != nullptr, "failed to create partial-location regression channel");
    const std::vector<uint16_t> cells{0};
    const std::vector<std::vector<uint16_t>> uts{{0, 1}};
    channel->run(0.0f, 1, cells, uts);
    const auto initial_mobility = channel->getUtMobilitySnapshotsHost();
    const auto* links = channel->getLinkParamsHost();
    const auto* clusters = channel->getClusterParamsHost();
    require(links != nullptr && clusters != nullptr, "partial-location test has no state");
    const std::vector<LinkParams> initial_links{links[0], links[1]};
    const std::vector<ClusterParams> initial_clusters{clusters[0], clusters[1]};
    bool rejected{};
    try {
        channel->run(1.0f, 1, cells, uts, {Coordinate{200.0f, 0.0f, 1.5f}});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "partial location array was not rejected");
    // Floor 1 (4.5 m) was not prepared for the indoor UE's initial floor 0.
    // Reject the whole update before even the outdoor UE's x can change.
    rejected = false;
    try {
        channel->run(1.0f, 1, cells, uts,
                     {Coordinate{200.0f, 0.0f, 1.5f}, Coordinate{80.0f, -50.0f, 4.5f}});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "unprepared indoor floor was not rejected");
    const auto after = channel->getUtMobilitySnapshotsHost();
    links = channel->getLinkParamsHost();
    clusters = channel->getClusterParamsHost();
    for (std::size_t uid = 0; uid < 2; ++uid) {
        requireNear(after[uid].loc.x, initial_mobility[uid].loc.x, "rejection changed UE x");
        requireNear(after[uid].loc.y, initial_mobility[uid].loc.y, "rejection changed UE y");
        requireNear(after[uid].loc.z, initial_mobility[uid].loc.z, "rejection changed UE z");
        // No processing may occur on rejection, so exact snapshots must survive.
        require(std::memcmp(&links[uid], &initial_links[uid], sizeof(LinkParams)) == 0,
                "rejection changed geometry, LOS, or LSP state");
        require(equalClusterParams(clusters[uid], initial_clusters[uid]),
                "rejection regenerated cluster state");
    }
    channel->run(2.0f, 1, cells, uts);
    const auto resumed = channel->getUtMobilitySnapshotsHost();
    requireNear(resumed[1].loc.x, 54.0f, "rejection advanced the mobility reference time");
    // A complete location array remains valid and updates both UEs.
    channel->run(3.0f, 1, cells, uts,
                 {Coordinate{120.0f, 0.0f, 1.5f}, Coordinate{80.0f, -50.0f, 1.5f}});
    requireNear(channel->getUtMobilitySnapshotsHost()[1].loc.x, 80.0f,
                "complete location array did not update UE 1");
}

/**
 * Verify a forced LOS-to-NLOS transition regenerates all dependent state in mode 1.
 *
 * @param[in] cpu_only_mode Whether to exercise the CPU or GPU channel path.
 * @param[in] stream CUDA stream for GPU mode, or `nullptr` for CPU mode.
 * @throws std::runtime_error If mode 1 retains LOS-only LSP or cluster state.
 */
void testModeOneLosTransition(const bool cpu_only_mode, const CUstream stream) {
    SimConfig sim_config = makeSystemLevelSimConfig(cpu_only_mode);
    SystemLevelConfig system_config =
        makeUrbanSystemConfig(Scenario::UMa, 1, 1, true);
    system_config.enable_per_tti_lsp = 1;
    const LinkLevelConfig link_config{};
    const ExternalConfig external_config = makeMobileUeConfig(
        Coordinate{100.0f, 0.0f, 1.5f}, Coordinate{});

    auto channel = makeChannel(
        sim_config, system_config, link_config, external_config, stream);
    require(channel != nullptr, "failed to create mode-1 LOS-transition channel");
    runSingleActiveLink(*channel, 0.0f);

    const LinkParams* initial_links = channel->getLinkParamsHost();
    const ClusterParams* initial_clusters = channel->getClusterParamsHost();
    require(initial_links != nullptr && initial_clusters != nullptr,
            "mode-1 LOS-transition channel did not expose initial state");
    const LinkParams initial_link = initial_links[0];
    const ClusterParams initial_cluster = initial_clusters[0];
    require(initial_link.losInd == 1,
            "mode-1 LOS-transition channel did not start in forced LOS");

    const std::array<uint8_t, 1> force_nlos{0};
    require(channel->setLosOverride(force_nlos.data(), force_nlos.size()),
            "failed to apply mode-1 NLOS override");
    runSingleActiveLink(*channel, 1.0f);

    const LinkParams* nlos_links = channel->getLinkParamsHost();
    const ClusterParams* nlos_clusters = channel->getClusterParamsHost();
    require(nlos_links != nullptr && nlos_clusters != nullptr,
            "mode-1 LOS-transition channel did not expose NLOS state");
    const LinkParams nlos_link = nlos_links[0];
    const ClusterParams nlos_cluster = nlos_clusters[0];
    require(nlos_link.losInd == 0,
            "mode-1 LOS transition did not apply the NLOS override");
    requireNear(nlos_link.K, 0.0f,
                "mode-1 LOS transition retained the LOS K-factor");
    require(nlos_cluster.nCluster != initial_cluster.nCluster,
            "mode-1 LOS transition retained the LOS cluster count");
    require(!equalClusterParams(initial_cluster, nlos_cluster),
            "mode-1 LOS transition retained the LOS cluster/ray realization");

    // Exercise the other forced-redraw route: utNewLoc sets only
    // m_updateLosState. In mode 1 that request must still regenerate every
    // LOS-dependent LSP and the cluster/ray realization.
    const std::vector<uint16_t> active_cells{0};
    const std::vector<std::vector<uint16_t>> active_uts{{0}};
    const std::vector<Coordinate> teleported_locations{
        Coordinate{150.0f, 0.0f, 1.5f}};
    channel->run(2.0f, 1, active_cells, active_uts, teleported_locations);
    const LinkParams* teleported_links = channel->getLinkParamsHost();
    const ClusterParams* teleported_clusters = channel->getClusterParamsHost();
    require(teleported_links != nullptr && teleported_clusters != nullptr,
            "mode-1 explicit-location run did not expose regenerated state");
    requireNear(teleported_links[0].d2d, 150.0f,
                "mode-1 explicit location did not update geometry");
    require(teleported_links[0].losInd == 0,
            "mode-1 explicit location did not redraw the overridden NLOS state");
    requireNear(teleported_links[0].K, 0.0f,
                "mode-1 explicit location retained a stale LOS K-factor");
    require(!equalClusterParams(nlos_cluster, teleported_clusters[0]),
            "mode-1 explicit location retained the previous cluster/ray realization");

    std::printf(
        "wraparound %s mode-1 LOS transition: LOS=%u -> %u, K=%.3f -> %.3f, "
        "clusters=%u -> %u\n",
        cpu_only_mode ? "CPU" : "GPU",
        static_cast<unsigned int>(initial_link.losInd),
        static_cast<unsigned int>(nlos_link.losInd),
        static_cast<double>(initial_link.K), static_cast<double>(nlos_link.K),
        static_cast<unsigned int>(initial_cluster.nCluster),
        static_cast<unsigned int>(nlos_cluster.nCluster));
}

/**
 * Verify the UMi LOS PL2 branch uses the standard 1 m environment height.
 *
 * @param[in] cpu_only_mode Whether to exercise the CPU or GPU channel path.
 * @param[in] stream CUDA stream for GPU mode, or `nullptr` for CPU mode.
 * @throws std::runtime_error If geometry or path loss differs from the fixed
 *         TR 38.901 reference above the 180 m UMi breakpoint.
 */
void testUmiLosPl2Reference(const bool cpu_only_mode, const CUstream stream) {
    SimConfig sim_config = makeSystemLevelSimConfig(cpu_only_mode);
    const SystemLevelConfig system_config =
        makeUrbanSystemConfig(Scenario::UMi, 1, 1, false);
    const LinkLevelConfig link_config{};
    const ExternalConfig external_config = makeMobileUeConfig(
        Coordinate{292.0f, 0.0f, 1.5f}, Coordinate{});
    auto channel = makeChannel(
        sim_config, system_config, link_config, external_config, stream);
    require(channel != nullptr, "failed to create UMi PL2 reference channel");
    runSingleActiveLink(*channel, 0.0f);

    const LinkParams* links = channel->getLinkParamsHost();
    require(links != nullptr, "UMi PL2 reference channel did not expose link state");
    require(links[0].losInd == 1, "UMi PL2 reference channel was not forced LOS");
    requireNear(links[0].d2d, 292.0f, "UMi PL2 reference d2d");
    requireNear(links[0].d3d, 292.12369f, "UMi PL2 reference d3d");
    requireNear(links[0].pathloss, 97.70573f,
                "UMi PL2 reference pathloss", 1e-2f);
}

/**
 * Verify a one-site UMa seam preserves only the wrapping UE in continuous mode.
 *
 * @throws std::runtime_error If CPU mode-2 updates fail to preserve only the
 *         wrapping UE, or if a discontinuous seam retains stale state.
 */
void testPerUeSeamStateCpu() {
    constexpr float uma_isd = 500.0f;
    constexpr uint32_t active_site_index = 0;
    constexpr uint16_t active_cell = static_cast<uint16_t>(active_site_index * 3);
    constexpr std::size_t wrapping_link_index = active_site_index * 2;
    constexpr std::size_t non_wrapping_link_index = wrapping_link_index + 1;
    float lattice_ax{};
    float lattice_ay{};
    getWrapAroundImageOffset(0, uma_isd, 1, lattice_ax, lattice_ay);

    const Coordinate wrapping_unwrapped{0.0f, 0.51f * uma_isd, 1.5f};
    const Coordinate wrapping_initial{
        wrapping_unwrapped.x - 0.02f * lattice_ax,
        wrapping_unwrapped.y - 0.02f * lattice_ay,
        wrapping_unwrapped.z,
    };
    const Coordinate wrapping_velocity{0.02f * lattice_ax, 0.02f * lattice_ay, 0.0f};
    const std::vector<UtParamCfg> ues{
        makeMobileUe(0, wrapping_initial, wrapping_velocity),
        makeMobileUe(1, Coordinate{50.0f, -50.0f, 1.5f}, Coordinate{1.0f, 0.0f, 0.0f}),
    };
    const SimConfig sim_config = makeSystemLevelSimConfig(true);
    const SystemLevelConfig system_config =
        makeUrbanSystemConfig(Scenario::UMa, 1, 2, true);
    const LinkLevelConfig link_config{};
    const ExternalConfig external_config = makeMobileUeConfig(ues);

    auto continuous_channel = makeChannel(
        sim_config, system_config, link_config, external_config);
    require(continuous_channel != nullptr,
            "failed to create two-UE continuous seam regression channel");
    runSingleActiveLink(*continuous_channel, 0.0f, active_cell, 1);
    const ClusterParams* continuous_initial_clusters =
        continuous_channel->getClusterParamsHost();
    require(continuous_initial_clusters != nullptr,
            "continuous two-UE channel did not expose initial cluster snapshots");
    const ClusterParams wrapping_initial_cluster =
        continuous_initial_clusters[wrapping_link_index];
    const ClusterParams non_wrapping_initial_cluster =
        continuous_initial_clusters[non_wrapping_link_index];

    runSingleActiveLink(*continuous_channel, 1.0f, active_cell, 1);
    const std::vector<UtMobilitySnapshot> continuous_mobility =
        continuous_channel->getUtMobilitySnapshotsHost();
    const ClusterParams* continuous_final_clusters =
        continuous_channel->getClusterParamsHost();
    require(continuous_mobility.size() == 2 && continuous_final_clusters != nullptr,
            "continuous two-UE channel lost mobility or cluster snapshots");
    require(continuous_mobility[0].wrapped_this_run == 1,
            "continuous two-UE channel did not flag the wrapping UE");
    require(continuous_mobility[1].wrapped_this_run == 0,
            "continuous two-UE channel incorrectly flagged the non-wrapping UE");
    require(equalClusterParams(
                wrapping_initial_cluster, continuous_final_clusters[wrapping_link_index]),
            "continuous seam did not preserve the wrapping UE's cluster state");
    require(!equalClusterParams(
                non_wrapping_initial_cluster,
                continuous_final_clusters[non_wrapping_link_index]),
            "continuous seam incorrectly preserved the non-wrapping UE's cluster state");

    continuous_channel.reset();
    auto discontinuous_channel = makeChannel(
        sim_config, system_config, link_config, external_config);
    require(discontinuous_channel != nullptr,
            "failed to create two-UE discontinuous seam regression channel");
    runSingleActiveLink(*discontinuous_channel, 0.0f, active_cell, 1);
    const LinkParams* discontinuous_initial_links =
        discontinuous_channel->getLinkParamsHost();
    const ClusterParams* discontinuous_initial_clusters =
        discontinuous_channel->getClusterParamsHost();
    require(discontinuous_initial_links != nullptr && discontinuous_initial_clusters != nullptr,
            "discontinuous two-UE channel did not expose initial snapshots");
    const LinkParams discontinuous_initial_link =
        discontinuous_initial_links[wrapping_link_index];
    const ClusterParams discontinuous_initial_cluster =
        discontinuous_initial_clusters[wrapping_link_index];

    runSingleActiveLink(*discontinuous_channel, 1.0f, active_cell, 0);
    const std::vector<UtMobilitySnapshot> discontinuous_mobility =
        discontinuous_channel->getUtMobilitySnapshotsHost();
    const LinkParams* discontinuous_final_links = discontinuous_channel->getLinkParamsHost();
    const ClusterParams* discontinuous_final_clusters =
        discontinuous_channel->getClusterParamsHost();
    require(discontinuous_mobility.size() == 2 && discontinuous_final_links != nullptr &&
                discontinuous_final_clusters != nullptr,
            "discontinuous two-UE channel lost mobility or state snapshots");
    require(discontinuous_mobility[0].wrapped_this_run == 1,
            "discontinuous two-UE channel did not flag the wrapping UE");
    require(!equalClusterParams(
                discontinuous_initial_cluster,
                discontinuous_final_clusters[wrapping_link_index]),
            "discontinuous seam retained the wrapping UE's cluster state");
    require(std::abs(discontinuous_final_links[wrapping_link_index].DS -
                     discontinuous_initial_link.DS) > 1.0e-12f,
            "discontinuous seam retained the wrapping UE's LSP state");
}

/**
 * Verify one-site UMa GPU mode preserves only a wrapping UE's cluster state.
 *
 * @param[in] stream CUDA stream used by the GPU channel models.
 * @throws std::runtime_error If GPU mode-2 updates fail to preserve only the
 *         wrapping UE, or if a discontinuous seam retains stale state.
 */
void testPerUeSeamStateGpu(const CUstream stream) {
    constexpr float uma_isd = 500.0f;
    constexpr uint32_t active_site_index = 0;
    constexpr uint16_t active_cell = static_cast<uint16_t>(active_site_index * 3);
    constexpr std::size_t wrapping_link_index = active_site_index * 2;
    constexpr std::size_t non_wrapping_link_index = wrapping_link_index + 1;
    float lattice_ax{};
    float lattice_ay{};
    getWrapAroundImageOffset(0, uma_isd, 1, lattice_ax, lattice_ay);

    const Coordinate wrapping_unwrapped{0.0f, 0.51f * uma_isd, 1.5f};
    const Coordinate wrapping_initial{
        wrapping_unwrapped.x - 0.02f * lattice_ax,
        wrapping_unwrapped.y - 0.02f * lattice_ay,
        wrapping_unwrapped.z,
    };
    const Coordinate wrapping_velocity{0.02f * lattice_ax, 0.02f * lattice_ay, 0.0f};
    const std::vector<UtParamCfg> ues{
        makeMobileUe(0, wrapping_initial, wrapping_velocity),
        makeMobileUe(1, Coordinate{50.0f, -50.0f, 1.5f}, Coordinate{1.0f, 0.0f, 0.0f}),
    };
    const SimConfig sim_config = makeSystemLevelSimConfig(false);
    const SystemLevelConfig system_config =
        makeUrbanSystemConfig(Scenario::UMa, 1, 2, true);
    const LinkLevelConfig link_config{};
    const ExternalConfig external_config = makeMobileUeConfig(ues);

    auto continuous_channel = makeChannel(
        sim_config, system_config, link_config, external_config, stream);
    require(continuous_channel != nullptr,
            "failed to create GPU two-UE continuous seam regression channel");
    runSingleActiveLink(*continuous_channel, 0.0f, active_cell, 1);
    const ClusterParams* continuous_initial_clusters =
        continuous_channel->getClusterParamsHost();
    require(continuous_initial_clusters != nullptr,
            "GPU continuous two-UE channel did not expose initial cluster snapshots");
    const ClusterParams wrapping_initial_cluster =
        continuous_initial_clusters[wrapping_link_index];
    const ClusterParams non_wrapping_initial_cluster =
        continuous_initial_clusters[non_wrapping_link_index];

    runSingleActiveLink(*continuous_channel, 1.0f, active_cell, 1);
    const std::vector<UtMobilitySnapshot> continuous_mobility =
        continuous_channel->getUtMobilitySnapshotsHost();
    const ClusterParams* continuous_final_clusters =
        continuous_channel->getClusterParamsHost();
    require(continuous_mobility.size() == 2 && continuous_final_clusters != nullptr,
            "GPU continuous two-UE channel lost mobility or cluster snapshots");
    require(continuous_mobility[0].wrapped_this_run == 1,
            "GPU continuous two-UE channel did not flag the wrapping UE");
    require(continuous_mobility[1].wrapped_this_run == 0,
            "GPU continuous two-UE channel incorrectly flagged the non-wrapping UE");
    require(equalClusterParams(
                wrapping_initial_cluster, continuous_final_clusters[wrapping_link_index]),
            "GPU continuous seam did not preserve the wrapping UE's cluster state");
    require(!equalClusterParams(
                non_wrapping_initial_cluster,
                continuous_final_clusters[non_wrapping_link_index]),
            "GPU continuous seam incorrectly preserved the non-wrapping UE's cluster state");

    continuous_channel.reset();
    auto discontinuous_channel = makeChannel(
        sim_config, system_config, link_config, external_config, stream);
    require(discontinuous_channel != nullptr,
            "failed to create GPU two-UE discontinuous seam regression channel");
    runSingleActiveLink(*discontinuous_channel, 0.0f, active_cell, 1);
    const LinkParams* discontinuous_initial_links =
        discontinuous_channel->getLinkParamsHost();
    const ClusterParams* discontinuous_initial_clusters =
        discontinuous_channel->getClusterParamsHost();
    require(discontinuous_initial_links != nullptr && discontinuous_initial_clusters != nullptr,
            "GPU discontinuous two-UE channel did not expose initial snapshots");
    const LinkParams discontinuous_initial_link =
        discontinuous_initial_links[wrapping_link_index];
    const ClusterParams discontinuous_initial_cluster =
        discontinuous_initial_clusters[wrapping_link_index];

    runSingleActiveLink(*discontinuous_channel, 1.0f, active_cell, 0);
    const std::vector<UtMobilitySnapshot> discontinuous_mobility =
        discontinuous_channel->getUtMobilitySnapshotsHost();
    const LinkParams* discontinuous_final_links = discontinuous_channel->getLinkParamsHost();
    const ClusterParams* discontinuous_final_clusters =
        discontinuous_channel->getClusterParamsHost();
    require(discontinuous_mobility.size() == 2 && discontinuous_final_links != nullptr &&
                discontinuous_final_clusters != nullptr,
            "GPU discontinuous two-UE channel lost mobility or state snapshots");
    require(discontinuous_mobility[0].wrapped_this_run == 1,
            "GPU discontinuous two-UE channel did not flag the wrapping UE");
    require(!equalClusterParams(
                discontinuous_initial_cluster,
                discontinuous_final_clusters[wrapping_link_index]),
            "GPU discontinuous seam retained the wrapping UE's cluster state");
    require(std::abs(discontinuous_final_links[wrapping_link_index].DS -
                     discontinuous_initial_link.DS) > 1.0e-12f,
            "GPU discontinuous seam retained the wrapping UE's LSP state");
}

/**
 * Verify CPU and GPU UMa large-scale calculations agree for the same seam crossing.
 *
 * @param[in] stream CUDA stream used by the GPU channel model.
 * @throws std::runtime_error If the CPU and GPU results differ for geometry,
 *         path loss, or LOS angles after an identical one-site seam transition.
 */
void testCpuGpuSeamParity(const CUstream stream) {
    constexpr float uma_isd = 500.0f;
    const Coordinate initial_location{0.0f, 0.49f * uma_isd, 1.5f};
    const Coordinate velocity{0.0f, 0.02f * uma_isd, 0.0f};
    const ExternalConfig external_config = makeMobileUeConfig(initial_location, velocity);
    const SystemLevelConfig system_config =
        makeUrbanSystemConfig(Scenario::UMa, 1, 1, true);
    const LinkLevelConfig link_config{};
    const SimConfig cpu_sim_config = makeSystemLevelSimConfig(true);
    const SimConfig gpu_sim_config = makeSystemLevelSimConfig(false);

    auto cpu_channel = makeChannel(
        cpu_sim_config, system_config, link_config, external_config);
    auto gpu_channel = makeChannel(
        gpu_sim_config, system_config, link_config, external_config, stream);
    require(cpu_channel != nullptr && gpu_channel != nullptr,
            "failed to create CPU/GPU seam parity channel models");

    runSingleActiveLink(*cpu_channel, 0.0f);
    runSingleActiveLink(*gpu_channel, 0.0f);
    runSingleActiveLink(*cpu_channel, 1.0f);
    runSingleActiveLink(*gpu_channel, 1.0f);
    const std::vector<UtMobilitySnapshot> cpu_mobility =
        cpu_channel->getUtMobilitySnapshotsHost();
    const std::vector<UtMobilitySnapshot> gpu_mobility =
        gpu_channel->getUtMobilitySnapshotsHost();
    const LinkParams* cpu_links = cpu_channel->getLinkParamsHost();
    const LinkParams* gpu_links = gpu_channel->getLinkParamsHost();
    require(cpu_mobility.size() == 1 && gpu_mobility.size() == 1 &&
                cpu_links != nullptr && gpu_links != nullptr,
            "CPU/GPU seam parity models did not expose mobility and link snapshots");

    // The unwrapped candidate is (0, 255, 1.5) m. A one-site UMa torus has
    // lattice vector (0, 500) m, so its independent canonical reference is
    // (0, -245, 1.5) m.
    const Coordinate expected_canonical_location{0.0f, -245.0f, 1.5f};
    requireNear(cpu_mobility[0].loc.x, expected_canonical_location.x,
                "CPU seam parity canonical x");
    requireNear(cpu_mobility[0].loc.y, expected_canonical_location.y,
                "CPU seam parity canonical y");
    requireNear(cpu_mobility[0].loc.z, expected_canonical_location.z,
                "CPU seam parity canonical z");
    requireNear(gpu_mobility[0].loc.x, expected_canonical_location.x,
                "GPU seam parity canonical x");
    requireNear(gpu_mobility[0].loc.y, expected_canonical_location.y,
                "GPU seam parity canonical y");
    requireNear(gpu_mobility[0].loc.z, expected_canonical_location.z,
                "GPU seam parity canonical z");
    require(cpu_mobility[0].wrapped_this_run == 1 &&
                gpu_mobility[0].wrapped_this_run == 1,
            "CPU/GPU seam parity did not report the expected re-entry");

    const LinkParams& cpu_link = cpu_links[0];
    const LinkParams& gpu_link = gpu_links[0];
    requireNear(gpu_link.d2d, cpu_link.d2d, "CPU/GPU seam parity d2d");
    requireNear(gpu_link.d3d, cpu_link.d3d, "CPU/GPU seam parity d3d");
    requireNear(gpu_link.pathloss, cpu_link.pathloss,
                "CPU/GPU seam parity pathloss", 1e-2f);
    requireNear(gpu_link.phi_LOS_AOD, cpu_link.phi_LOS_AOD,
                "CPU/GPU seam parity AOD angle");
    requireNear(gpu_link.phi_LOS_AOA, cpu_link.phi_LOS_AOA,
                "CPU/GPU seam parity AOA angle");
    requireNear(gpu_link.theta_LOS_ZOD, cpu_link.theta_LOS_ZOD,
                "CPU/GPU seam parity ZOD angle");
    requireNear(gpu_link.theta_LOS_ZOA, cpu_link.theta_LOS_ZOA,
                "CPU/GPU seam parity ZOA angle");
    constexpr float expected_d2d = 245.0f;
    requireNear(cpu_link.d2d, expected_d2d,
                "CPU/GPU parity seam did not use the canonical one-site coordinate");
    constexpr float expected_d3d = 246.12446f;
    requireNear(cpu_link.d3d, expected_d3d,
                "CPU/GPU parity seam did not use the expected three-dimensional distance");
    // Independently evaluated from TR 38.901 UMa LOS PL1 at 3 GHz. For
    // hUT=1.5 m, hE=1 m and the 480 m breakpoint are deterministic.
    constexpr float expected_pathloss = 90.14783f;
    requireNear(cpu_link.pathloss, expected_pathloss,
                "CPU/GPU parity seam did not match the UMa LOS pathloss oracle", 1e-2f);
}

/**
 * Verify the GPU channel path handles a 19-site seam crossing.
 *
 * @return `true` after a successful GPU regression, or `false` when CUDA is unavailable.
 * @throws std::runtime_error If CUDA setup succeeds but the GPU trajectory or channel state
 *         is incorrect.
 */
[[nodiscard]] bool testGpuSlsChanRunTrajectory() {
    int device_count{};
    const CUresult init_status = cuInit(0);
    if (isCudaEnvironmentUnavailable(init_status)) {
        std::printf("wraparound GPU regression skipped: CUDA environment unavailable (%s)\n",
                    getCuErrorDescription(init_status).c_str());
        return false;
    }
    require(
        init_status == CUDA_SUCCESS,
        std::string("cuInit failed: ") + getCuErrorDescription(init_status));

    const CUresult device_count_status = cuDeviceGetCount(&device_count);
    if (isCudaEnvironmentUnavailable(device_count_status)) {
        std::printf("wraparound GPU regression skipped: CUDA environment unavailable (%s)\n",
                    getCuErrorDescription(device_count_status).c_str());
        return false;
    }
    require(
        device_count_status == CUDA_SUCCESS,
        std::string("cuDeviceGetCount failed: ") + getCuErrorDescription(device_count_status));
    if (device_count == 0) {
        std::printf("wraparound GPU regression skipped: no CUDA device is visible\n");
        return false;
    }

    // This uses the tier-2 lattice, per-TTI LSP mode 2, and SC-CFR run mode 2.
    // The seam therefore exercises GPU LSP/cluster updates and GPU CFR generation.
    constexpr float umi_isd = 200.0f;
    constexpr uint32_t active_site_index = 14;
    constexpr uint16_t active_cell = static_cast<uint16_t>(active_site_index * 3);
    constexpr std::size_t active_link_index = active_site_index;
    // Tier-2 lattice vector A for ISD=200 m. Keep this reference independent
    // of getWrapAroundImageOffset(), which is exercised separately above.
    constexpr float lattice_ax = 346.41016f;
    constexpr float lattice_ay = 800.0f;

    const Coordinate unwrapped_location{
        0.0f,
        2.51f * umi_isd,
        1.5f,
    };
    const Coordinate initial_location{
        unwrapped_location.x - 0.04f * lattice_ax,
        unwrapped_location.y - 0.04f * lattice_ay,
        unwrapped_location.z,
    };
    const Coordinate velocity{
        0.04f * lattice_ax,
        0.04f * lattice_ay,
        0.0f,
    };
    const Coordinate canonical_location{
        unwrapped_location.x - lattice_ax,
        unwrapped_location.y - lattice_ay,
        unwrapped_location.z,
    };
    const std::vector<Coordinate> service_site_locations =
        makeBuiltInServiceSiteLocations(19, umi_isd);
    requireInOriginalClusterServiceMap(
        initial_location, service_site_locations, umi_isd,
        "GPU trajectory did not start inside the original service map");
    require(!isInOriginalClusterServiceMap(
                unwrapped_location, service_site_locations, umi_isd),
            "GPU trajectory did not leave an outer physical service hexagon");
    requireInOriginalClusterServiceMap(
        canonical_location, service_site_locations, umi_isd,
        "GPU expected re-entry is not inside the original service map");
    // Independently calculated reference values for physical site 14 at
    // (-346.41016, -200, 10) m. At the initial position its nearest image is
    // (0, 600, 10) m; after re-entry the physical copy is nearest. Both LOS
    // distances are below the corrected 180 m UMi breakpoint.
    constexpr float initial_d2d = 130.73638f;
    constexpr float initial_d3d = 131.01240f;
    constexpr float expected_initial_pathloss = 86.40599f;
    constexpr float canonical_d2d = 98.0f;
    constexpr float canonical_d3d = 98.36793f;
    constexpr float expected_wrapped_pathloss = 83.79235f;
    constexpr float unwrapped_d2d = 782.81799f;

    SimConfig sim_config = makeSystemLevelSimConfig(false);
    sim_config.run_mode = 2;
    sim_config.internal_memory_mode = 2;
    const SystemLevelConfig system_config = make19SiteUmiSystemConfig(true);
    const ExternalConfig external_config = makeMobileUeConfig(initial_location, velocity);
    const LinkLevelConfig link_config{};
    std::unique_ptr<CudaTestStream> test_stream;
    try {
        test_stream = std::make_unique<CudaTestStream>();
    } catch (const CudaEnvironmentUnavailable& exception) {
        std::printf("wraparound GPU regression skipped: CUDA environment unavailable (%s)\n",
                    exception.what());
        return false;
    }

    auto channel = makeChannel(
        sim_config, system_config, link_config, external_config, test_stream->get());
    require(channel != nullptr, "failed to create GPU 19-site channel model");

    runSingleActiveLink(*channel, 0.0f, active_cell);
    const LinkParams* initial_links = channel->getLinkParamsHost();
    const ClusterParams* initial_clusters = channel->getClusterParamsHost();
    require(initial_links != nullptr && initial_clusters != nullptr,
            "GPU channel model did not expose host snapshots at the initial position");
    const LinkParams initial_link = initial_links[active_link_index];
    const ClusterParams initial_cluster = initial_clusters[active_link_index];
    const ScCfrSamples initial_cfr = copyScCfrToHost(*channel);
    requireNear(initial_link.d2d, initial_d2d,
                "GPU initial d2d did not match the independent geometry oracle");
    requireNear(initial_link.d3d, initial_d3d,
                "GPU initial d3d did not match the independent geometry oracle");
    requireNear(initial_link.pathloss, expected_initial_pathloss,
                "GPU initial pathloss did not match the UMi LOS oracle", 1e-2f);

    runSingleActiveLink(*channel, 1.0f, active_cell);
    const std::vector<UtMobilitySnapshot> reentered_mobility =
        channel->getUtMobilitySnapshotsHost();
    require(reentered_mobility.size() == 1,
            "GPU channel lost the UE mobility snapshot after outer-edge crossing");
    requireNear(reentered_mobility[0].loc.x, canonical_location.x,
                "GPU channel did not re-enter the original service map on x");
    requireNear(reentered_mobility[0].loc.y, canonical_location.y,
                "GPU channel did not re-enter the original service map on y");
    require(reentered_mobility[0].wrapped_this_run == 1,
            "GPU channel did not record the outer service-edge re-entry");
    requireInOriginalClusterServiceMap(
        reentered_mobility[0].loc, service_site_locations, umi_isd,
        "GPU channel left the UE outside the original service map after re-entry");
    const LinkParams* wrapped_links = channel->getLinkParamsHost();
    const ClusterParams* wrapped_clusters = channel->getClusterParamsHost();
    require(wrapped_links != nullptr && wrapped_clusters != nullptr,
            "GPU channel model lost host snapshots after the seam crossing");
    const LinkParams wrapped_link = wrapped_links[active_link_index];
    const ClusterParams wrapped_cluster = wrapped_clusters[active_link_index];
    const ScCfrSamples wrapped_cfr = copyScCfrToHost(*channel);
    requireNear(wrapped_link.d2d, canonical_d2d,
                "GPU wrap-around did not use the canonical 19-site UE location");
    requireNear(wrapped_link.d3d, canonical_d3d,
                "GPU seam d3d did not match the independent geometry oracle");
    requireNear(wrapped_link.pathloss, expected_wrapped_pathloss,
                "GPU seam pathloss did not match the UMi LOS oracle", 1e-2f);
    require(std::abs(wrapped_link.d2d - unwrapped_d2d) > 1.0f,
            "GPU wrap-around used the unwrapped distance after a seam crossing");
    require(std::abs(wrapped_link.pathloss - initial_link.pathloss) > 0.05f,
            "GPU seam crossing did not recalculate geometry-dependent pathloss");
    require(equalClusterParams(initial_cluster, wrapped_cluster),
            "GPU seam crossing did not preserve the prior cluster/ray state");
    require(differsScCfr(initial_cfr, wrapped_cfr),
            "GPU SC CFR did not change across the seam crossing");
    std::printf(
        "wraparound GPU slsChan trace: d2d %.3f -> %.3f (unwrapped %.3f), "
        "pathloss %.3f -> %.3f\n",
        static_cast<double>(initial_link.d2d), static_cast<double>(wrapped_link.d2d),
        static_cast<double>(unwrapped_d2d), static_cast<double>(initial_link.pathloss),
        static_cast<double>(wrapped_link.pathloss));
    channel.reset();
    testLocationUpdateRejection(false, test_stream->get());
    testModeOneLosTransition(false, test_stream->get());
    testUmiLosPl2Reference(false, test_stream->get());
    testPerUeSeamStateGpu(test_stream->get());
    testConfiguredUrbanIsd(false, test_stream->get());
    testCpuGpuSeamParity(test_stream->get());
    return true;
}

/**
 * Verify YAML parsing and validation of the two wrap-around configuration flags.
 *
 * @throws std::runtime_error If valid flags are not parsed or an invalid flag is accepted.
 */
void testYamlConfiguration() {
    constexpr const char yaml_config[] = R"(
system_level:
  scenario: UMa
  isd: 500.0
  n_site: 7
  n_sector_per_site: 3
  n_ut: 1
  isac_type: 0
  n_st: 0
  enable_st_mobility_wraparound: 1
  ut_drop_cells: []
  ut_drop_option: 0
  ut_cell_2d_dist: [-1.0, -1.0]
  optional_pl_ind: 0
  o2i_building_penetr_loss_ind: 1
  o2i_car_penetr_loss_ind: 0
  enable_near_field_effect: 0
  enable_non_stationarity: 0
  force_los_prob: [-1.0, -1.0]
  force_ut_speed: [-1.0, -1.0]
  force_indoor_ratio: -1.0
  disable_pl_shadowing: 0
  disable_small_scale_fading: 0
  enable_per_tti_lsp: 1
  enable_propagation_delay: 1
  enable_ue_mobility_wraparound: 1
 )";
    const YAML::Node config = YAML::Load(yaml_config);
    SystemLevelConfig system_config{};
    LinkLevelConfig link_config{};
    SimConfig simulation_config{};
    ExternalConfig external_config{};
    ConfigReader::readConfigFromYamlNode(
        config, system_config, link_config, simulation_config, external_config);
    requireNear(system_config.isd, 500.0f, "YAML ignored explicit ISD");
    require(system_config.isac_allocation_mode == 0, "Missing YAML ISAC allocation mode did not default to adaptive");
    for (const int mode : {0, 1, -1, 2, 256}) {
        YAML::Node allocation_config = YAML::Clone(config);
        allocation_config["system_level"]["isac_allocation_mode"] = mode;
        bool rejected = false;
        try {
            ConfigReader::readConfigFromYamlNode(
                allocation_config, system_config, link_config, simulation_config, external_config);
        } catch (const std::runtime_error&) { rejected = true; }
        require(rejected == (mode < 0 || mode > 1), "YAML ISAC allocation mode validation failed");
        if (!rejected) { require(system_config.isac_allocation_mode == mode, "YAML ignored ISAC allocation mode"); }
    }
    system_config.isac_allocation_mode = 1;
    ConfigReader::readConfigFromYamlNode(
        config, system_config, link_config, simulation_config, external_config);
    require(system_config.isac_allocation_mode == 0, "Missing YAML ISAC allocation mode retained a previous setting");
    require(system_config.spatial_consistency_level == 2,
            "Missing YAML spatial consistency did not default to full correlation");
    for (const int level : {0, 1, 2}) {
        YAML::Node mode_config = YAML::Clone(config);
        mode_config["system_level"]["spatial_consistency_level"] = level;
        ConfigReader::readConfigFromYamlNode(
            mode_config, system_config, link_config, simulation_config, external_config);
        require(system_config.spatial_consistency_level == level,
                "YAML ignored spatial consistency level");
    }
    system_config.spatial_consistency_level = 0;
    ConfigReader::readConfigFromYamlNode(
        config, system_config, link_config, simulation_config, external_config);
    require(system_config.spatial_consistency_level == 2,
            "Missing YAML spatial consistency retained a previous setting");
    for (const int level : {-1, 3, 256}) {
        YAML::Node mode_config = YAML::Clone(config);
        mode_config["system_level"]["spatial_consistency_level"] = level;
        requireThrows(
            [&] {
                ConfigReader::readConfigFromYamlNode(
                    mode_config, system_config, link_config, simulation_config, external_config);
            },
            "YAML accepted an invalid spatial consistency level");
    }

    YAML::Node omitted_isd = YAML::Clone(config);
    omitted_isd["system_level"].remove("isd");
    ConfigReader::readConfigFromYamlNode(
        omitted_isd, system_config, link_config, simulation_config, external_config);
    requireNear(system_config.isd, -1.0f, "omitted YAML ISD did not select defaults");
    require(system_config.enable_ue_mobility_wraparound == 1,
            "YAML did not enable UE wrap-around");
    require(system_config.enable_st_mobility_wraparound == 1,
            "YAML did not enable ST wrap-around");

    YAML::Node invalid_config = YAML::Load(yaml_config);
    invalid_config["system_level"]["enable_ue_mobility_wraparound"] = 2;
    requireThrows(
        [&invalid_config] {
            SystemLevelConfig invalid_system_config{};
            LinkLevelConfig invalid_link_config{};
            SimConfig invalid_simulation_config{};
            ExternalConfig invalid_external_config{};
            ConfigReader::readConfigFromYamlNode(
                invalid_config, invalid_system_config, invalid_link_config,
                invalid_simulation_config, invalid_external_config);
        },
        "YAML accepted an out-of-range UE mobility wrap-around flag");

    YAML::Node invalid_st_config = YAML::Load(yaml_config);
    invalid_st_config["system_level"]["enable_st_mobility_wraparound"] = 2;
    requireThrows(
        [&invalid_st_config] {
            SystemLevelConfig invalid_system_config{};
            LinkLevelConfig invalid_link_config{};
            SimConfig invalid_simulation_config{};
            ExternalConfig invalid_external_config{};
            ConfigReader::readConfigFromYamlNode(
                invalid_st_config, invalid_system_config, invalid_link_config,
                invalid_simulation_config, invalid_external_config);
        },
        "YAML accepted an out-of-range ST mobility wrap-around flag");
}

}  // namespace

/**
 * Run the wrap-around example checks.
 *
 * Runs CPU checks without arguments. With `--gpu`, runs only the GPU regression.
 *
 * @param[in] argc Number of command-line arguments.
 * @param[in] argv Command-line argument values.
 * @return `0` when the requested checks pass, `1` when they fail, or `77` when the GPU
 *         regression is skipped because CUDA is unavailable.
 */
int main(const int argc, char* argv[]) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "--gpu") == 0) {
            return testGpuSlsChanRunTrajectory() ? 0 : 77;
        }
        if (argc == 2 && std::strcmp(argv[1], "--isd") == 0) {
            testIsdValidationAndDefaults();
            testConfiguredUrbanIsd(true, nullptr);
            testYamlConfiguration();
            std::puts("configured ISD CPU regression passed");
            return 0;
        }
        require(argc == 1, "unsupported wraparound mobility test argument");
        testIsdValidationAndDefaults();
        testConfiguredUrbanIsd(true, nullptr);
        testImageGeometry();
        testTrajectoryHelpers();
        testCudaEnvironmentAvailabilityClassifier();
        testCudaSetupErrorRouting();
        testVelocitySampleTemporalSemantics();
        testSevenSiteSlsChanRunTrajectory();
        testSlsChanRunTrajectory();
        testLocationUpdateRejection(true, nullptr);
        testModeOneLosTransition(true, nullptr);
        testUmiLosPl2Reference(true, nullptr);
        testPerUeSeamStateCpu();
        testSensingTargetWrapAround();
        testSensingTargetWrapAround(200.0f);
        testYamlConfiguration();
    } catch (const std::exception& exception) {
        std::fprintf(stderr, "wraparound mobility test failed: %s\n", exception.what());
        return 1;
    }
    std::puts("wraparound mobility test passed");
    return 0;
}
