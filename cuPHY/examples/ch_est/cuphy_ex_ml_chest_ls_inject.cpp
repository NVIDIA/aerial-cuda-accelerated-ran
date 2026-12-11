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

// ML-based ChEst testbench that separates the LS stage from the model stage.
//
// Runs PUSCH ChEst with the factory YAML as cuphy_ex_ch_est does, then:
//   1. compares cuPHY's LS estimates with the TV's reference_ml_chest_H_LS_est<g>
//      (the LS input the TV generator fed to its ML estimator);
//   2. overwrites the LS buffers with that reference and re-runs only the
//      secondary (model) stage, so the model sees exactly the generator's input;
//   3. compares both channel estimates with reference_H_est<g>.
// Pass criterion: every injected-LS channel estimate meets the SNR threshold of
// the TV's ml_chest_backend (mxkn: 100 dB, qat_spec: 40 dB). A TV with one of those
// backends fails if it lacks reference_ml_chest_H_LS_est<g>. TVs whose backend is
// mmse, or that carry no ml_chest_backend, are skipped with a warning.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "CLI/CLI.hpp"

#include <gsl-lite/gsl-lite.hpp>

#include "hdf5hpp.hpp"
#include "cuphy_hdf5.hpp"
#include "pusch_rx.hpp"
#include "pusch_utils.hpp"
#include "datasets.hpp"
#include "nvlog.hpp"

#include "ch_est/chest_factory.hpp"

namespace {

using HostC32 = cuphy::typed_tensor<CUPHY_C_32F, cuphy::pinned_alloc>;

/**
 * Copy a device tensor into a tightly packed pinned host tensor and wait for the copy.
 *
 * @param[in] t Device tensor to copy.
 * @param[in] strm CUDA stream for the copy.
 * @return Host copy of t.
 */
HostC32 toHost(const cuphy::tensor_device& t, cudaStream_t strm)
{
    HostC32 host(t.layout(), cuphy::tensor_flags::align_tight);
    host.convert(t, strm);
    CUDA_CHECK(cudaStreamSynchronize(strm));
    return host;
}

/**
 * SNR of test against ref over the same number of tightly packed elements.
 *
 * @param[in] ref Reference samples.
 * @param[in] test Samples compared with ref.
 * @param[in] n Number of complex samples in each buffer.
 * @return SNR in dB; infinity when test equals ref.
 */
double snrDb(const cuComplex* ref, const cuComplex* test, size_t n)
{
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dr = double(test[i].x) - double(ref[i].x);
        const double di = double(test[i].y) - double(ref[i].y);
        sig += double(ref[i].x) * ref[i].x + double(ref[i].y) * ref[i].y;
        err += dr * dr + di * di;
    }
    if (err == 0.0) return std::numeric_limits<double>::infinity();
    return 10.0 * std::log10(sig / err);
}

/**
 * Number of elements described by a tensor layout.
 *
 * @param[in] layout Tensor layout.
 * @return Product of the layout dimensions.
 */
size_t numElements(const cuphy::tensor_layout& layout)
{
    size_t n = 1;
    for (int d = 0; d < layout.rank(); ++d) n *= static_cast<size_t>(layout.dimensions()[d]);
    return n;
}

/**
 * Load a complex TV dataset into a tightly packed pinned host tensor.
 *
 * @param[in] f HDF5 test vector file.
 * @param[in] name Dataset name.
 * @param[in] strm CUDA stream for the conversion.
 * @return Dataset contents as complex fp32.
 */
HostC32 loadReference(hdf5hpp::hdf5_file& f, const std::string& name, cudaStream_t strm)
{
    cuphy::tensor_pinned raw = cuphy::tensor_from_dataset(f.open_dataset(name.c_str()), cuphy::tensor_flags::align_tight, strm);
    HostC32 ref(raw.layout(), cuphy::tensor_flags::align_tight);
    ref.convert(raw, strm);
    CUDA_CHECK(cudaStreamSynchronize(strm));
    return ref;
}

/**
 * Read the backend LLS used for reference_H_est<g>.
 *
 * ml_chest_backend is an optional fixed-length string scalar in ML ChEst TVs.
 *
 * @param[in] f HDF5 test vector file.
 * @return The ml_chest_backend value (mxkn, qat_spec, mmse, ...) when the dataset exists.
 * @return std::nullopt when the TV has no ml_chest_backend.
 * @throws std::runtime_error when ml_chest_backend is not a fixed-length string scalar.
 */
std::optional<std::string> readMlChestBackend(hdf5hpp::hdf5_file& f)
{
    constexpr const char* kName = "ml_chest_backend";
    if (!f.is_valid_dataset(kName)) {
        return std::nullopt;
    }
    hdf5hpp::hdf5_dataset dataset = f.open_dataset(kName);
    const hdf5hpp::hdf5_datatype type = dataset.get_datatype();
    if (H5Tget_class(type.id()) != H5T_STRING || H5Tis_variable_str(type.id()) > 0 || dataset.get_num_elements() != 1) {
        throw std::runtime_error("ml_chest_backend must be a fixed-length string scalar");
    }
    std::string backend(type.get_size_bytes(), '\0');
    dataset.read(backend.data());
    backend.resize(std::strlen(backend.c_str()));
    return backend;
}

/**
 * ChEst SNR threshold for the LS-injected model output of a backend's TV.
 *
 * @param[in] backend ml_chest_backend value.
 * @return 100 dB for mxkn (replays the deployed CUDA chain's arithmetic).
 * @return 40 dB for qat_spec (PyTorch QAT reference).
 * @return std::nullopt for any other backend.
 */
std::optional<double> backendSnrThresholdDb(const std::string_view backend)
{
    if (backend == "mxkn") {
        return 100.0;
    }
    if (backend == "qat_spec") {
        return 40.0;
    }
    return std::nullopt;
}

} // namespace

int main(int argc, char* argv[])
{
    cuphyNvlogFmtHelper nvlog_fmt("ml_chest_ls_inject.log");
    nvlog_set_log_level(NVLOG_DEBUG);
    try
    {
        CLI::App app{"ml_chest_ls_inject"};
        std::string inputFilename, outputFilename, trtYamlInput;
        std::ignore = app.add_option("-i", inputFilename, "Input PUSCH TV with reference_ml_chest_H_LS_est<g> datasets")->required();
        std::ignore = app.add_option("-o", outputFilename, "Output HDF5 debug file (HEst<g>, HEstInjected<g>, LSEst<g>)");
        std::ignore = app.add_option("--trt-yaml", trtYamlInput, "ML-based ChEst factory YAML")->required();
        CLI11_PARSE(app, argc, argv)
        if (!std::filesystem::exists(trtYamlInput)) {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "Chest factory YAML config file:{} - no such file", trtYamlInput);
            return 1;
        }

        hdf5hpp::hdf5_file fInput = hdf5hpp::hdf5_file::open(inputFilename.c_str());
        const std::optional<std::string> backend = readMlChestBackend(fInput);
        if (!backend || *backend == "mmse") {
            NVLOGW_FMT(NVLOG_PUSCH, "ML ChEst LS-injection test vector {} SKIPPED: {}", inputFilename,
                       backend ? "ml_chest_backend is mmse" : "the TV has no ml_chest_backend");
            return 0;
        }
        const std::optional<double> backendThreshold = backendSnrThresholdDb(*backend);
        if (!backendThreshold) {
            NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "Unsupported ml_chest_backend '{}' in {}; expected mxkn, qat_spec or mmse",
                       *backend, inputFilename);
            return 1;
        }
        const double snrThreshold = *backendThreshold;
        NVLOGC_FMT(NVLOG_PUSCH, "ML ChEst LS-injection: ml_chest_backend {}, ChEst SNR threshold {:.1f} dB", *backend,
                   snrThreshold);
        std::vector<std::string> inputFilenameVec{inputFilename};

        cuphy::stream cuStrmMain;
        const cudaStream_t strm = cuStrmMain.handle();
        constexpr uint32_t fp16Mode = 1; // FP16 received samples, FP32 front-end tensors

        StaticApiDataset staticApiDataset(inputFilenameVec, strm, outputFilename);
        DynApiDataset    dynApiDataset(inputFilenameVec, strm, 0, false, fp16Mode);
        EvalDataset      evalDataset(inputFilenameVec, strm);
        CUDA_CHECK(cudaStreamSynchronize(strm));
        staticApiDataset.puschStatPrms.puschrxChestFactorySettingsFilename = trtYamlInput.c_str();

        const uint32_t nUeGrps = dynApiDataset.cellGrpDynPrm.nUeGrps;
        const uint16_t nRxAnt  = staticApiDataset.cellStatPrmVec[0].nRxAnt;
        constexpr uint32_t DMRS_TONES_PER_PRB = 6;

        cuphy::buffer<cuphyPuschRxUeGrpPrms_t, cuphy::pinned_alloc> drvdUeGrpPrmsCpuBuffer(nUeGrps);
        cuphy::buffer<cuphyPuschRxUeGrpPrms_t, cuphy::device_alloc> drvdUeGrpPrmsGpuBuffer(nUeGrps);
        cuphyChEstSettings chEstSettings(&staticApiDataset.puschStatPrms, strm);

        uint8_t  enableRssiMeasurement                   = 0;
        bool     subSlotProcessingFrontLoadedDmrsEnabled = true;
        uint8_t  maxDmrsMaxLen                           = 1;
        uint32_t maxNPrbAlloc                            = getMaxNPrbAlloc(&staticApiDataset.puschStatPrms);
        uint32_t nMaxPrb                                 = 0;
        const cuphyStatus_t frontEndStatus = PuschRx::expandFrontEndParameters(&dynApiDataset.puschDynPrm, &staticApiDataset.puschStatPrms,
                                                                               drvdUeGrpPrmsCpuBuffer.addr(), subSlotProcessingFrontLoadedDmrsEnabled, maxDmrsMaxLen,
                                                                               enableRssiMeasurement, maxNPrbAlloc, nMaxPrb);
        if (CUPHY_STATUS_SUCCESS != frontEndStatus) throw cuphy::cuphy_exception(frontEndStatus);

        std::vector<cuphy::tensor_device> tHEstArray, tLSEstArray, tDmrsDelayMean;
        cuphy::tensor_device tDmrsAccum(CUPHY_C_32F, nUeGrps, cuphy::tensor_flags::align_tight);
        tDmrsAccum.fill<cuComplex>({0.0f, 0.0f}, strm);

        cuphyTensorPrm_t tPrms;
        for (uint32_t i = 0; i < nUeGrps; ++i) {
            cuphyPuschRxUeGrpPrms_t& grp = drvdUeGrpPrmsCpuBuffer[i];
            const uint16_t cellPrmDynIdx = (dynApiDataset.cellGrpDynPrm.pUeGrpPrms[i]).pCellPrm->cellPrmDynIdx;

            tLSEstArray.emplace_back(CUPHY_C_32F, DMRS_TONES_PER_PRB * grp.nPrb, grp.nLayers, nRxAnt,
                                     grp.dmrsAddlnPos + 1, cuphy::tensor_flags::align_tight);
            tLSEstArray[i].fill<cuComplex>({0.0f, 0.0f}, strm);
            tPrms.desc  = tLSEstArray[i].desc().handle();
            tPrms.pAddr = tLSEstArray[i].addr();
            copyTensorPrm2Info(tPrms, grp.tInfoDmrsLSEst);

            tHEstArray.emplace_back(CUPHY_C_32F, nRxAnt, grp.nLayers, 12 * grp.nPrb, grp.dmrsAddlnPos + 1,
                                    cuphy::tensor_flags::align_tight);
            tHEstArray[i].fill<cuComplex>({0.0f, 0.0f}, strm);
            tPrms.desc  = tHEstArray[i].desc().handle();
            tPrms.pAddr = tHEstArray[i].addr();
            copyTensorPrm2Info(tPrms, grp.tInfoHEst);

            tDmrsDelayMean.emplace_back(CUPHY_R_32F, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST, cuphy::tensor_flags::align_tight);
            tDmrsDelayMean[i].fill<float>(0.0f, strm);
            tPrms.desc  = tDmrsDelayMean[i].desc().handle();
            tPrms.pAddr = tDmrsDelayMean[i].addr();
            copyTensorPrm2Info(tPrms, grp.tInfoDmrsDelayMean);

            tPrms.desc  = tDmrsAccum.desc().handle();
            tPrms.pAddr = static_cast<cuComplex*>(tDmrsAccum.addr()) + i;
            copyTensorPrm2Info(tPrms, grp.tInfoDmrsAccum);

            copyTensorPrm2Info(dynApiDataset.DataIn.pTDataRx[cellPrmDynIdx], grp.tInfoDataRx);
        }
        CUDA_CHECK(cudaStreamSynchronize(strm));

        size_t statDescrSizeBytes, statDescrAlignBytes, dynDescrSizeBytes, dynDescrAlignBytes;
        cuphyStatus_t status = cuphyPuschRxChEstGetDescrInfo(&statDescrSizeBytes, &statDescrAlignBytes,
                                                             &dynDescrSizeBytes, &dynDescrAlignBytes);
        if (CUPHY_STATUS_SUCCESS != status) throw cuphy::cuphy_exception(status);

        cuphy::buffer<uint8_t, cuphy::pinned_alloc> statDescrBufCpu{statDescrSizeBytes * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST};
        cuphy::buffer<uint8_t, cuphy::pinned_alloc> dynDescrBufCpu{dynDescrSizeBytes * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST};
        cuphy::buffer<uint8_t, cuphy::device_alloc> statDescrBufGpu{statDescrSizeBytes * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST};
        cuphy::buffer<uint8_t, cuphy::device_alloc> dynDescrBufGpu{dynDescrSizeBytes * CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST};
        std::array<std::uint8_t*, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST> statDescrCpuAddrs{}, dynDescrCpuAddrs{},
            statDescrGpuAddrs{}, dynDescrGpuAddrs{};
        for (int32_t t = 0; t < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST; ++t) {
            statDescrCpuAddrs[t] = statDescrBufCpu.addr() + t * statDescrSizeBytes;
            dynDescrCpuAddrs[t]  = dynDescrBufCpu.addr() + t * dynDescrSizeBytes;
            statDescrGpuAddrs[t] = statDescrBufGpu.addr() + t * statDescrSizeBytes;
            dynDescrGpuAddrs[t]  = dynDescrBufGpu.addr() + t * dynDescrSizeBytes;
        }

        constexpr bool enableCpuToGpuDescrAsyncCpy = false;
        constexpr bool enableEarlyHarqProc         = false;
        auto kernelBuilder = ch_est::factory::createPuschRxChEstKernelBuilder(chEstSettings.chEstAlgo);
        auto [puschRxChEst, statusCreate] = ch_est::factory::createPuschRxChEst(
            kernelBuilder.get(), chEstSettings, enableEarlyHarqProc, enableCpuToGpuDescrAsyncCpy,
            statDescrCpuAddrs, statDescrGpuAddrs, strm);
        if (CUPHY_STATUS_SUCCESS != statusCreate) throw cuphy::cuphy_exception(statusCreate);
        for (int32_t t = 0; t < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST; ++t) {
            CUDA_CHECK(cudaMemcpyAsync(statDescrGpuAddrs[t], statDescrCpuAddrs[t], statDescrSizeBytes,
                                       cudaMemcpyHostToDevice, strm));
        }
        CUDA_CHECK(cudaStreamSynchronize(strm));

        uint8_t  preEarlyHarqWaitKernelStatus_d = 0, postEarlyHarqWaitKernelStatus_d = 0;
        uint16_t waitTimeOutPreEarlyHarqUs = 0, waitTimeOutPostEarlyHarqUs = 0;
        status = puschRxChEst->setup(kernelBuilder.get(),
                                     gsl_lite::span(drvdUeGrpPrmsCpuBuffer.addr(), drvdUeGrpPrmsCpuBuffer.size()),
                                     gsl_lite::span(drvdUeGrpPrmsGpuBuffer.addr(), drvdUeGrpPrmsGpuBuffer.size()),
                                     nUeGrps, maxDmrsMaxLen, &preEarlyHarqWaitKernelStatus_d,
                                     &postEarlyHarqWaitKernelStatus_d, waitTimeOutPreEarlyHarqUs,
                                     waitTimeOutPostEarlyHarqUs, enableCpuToGpuDescrAsyncCpy,
                                     gsl_lite::span(dynDescrCpuAddrs.data(), dynDescrCpuAddrs.size()),
                                     gsl_lite::span(dynDescrGpuAddrs.data(), dynDescrGpuAddrs.size()),
                                     enableEarlyHarqProc, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     nullptr, strm);
        if (CUPHY_STATUS_SUCCESS != status) throw cuphy::cuphy_exception(status);
        CUDA_CHECK(cudaMemcpyAsync(drvdUeGrpPrmsGpuBuffer.addr(), drvdUeGrpPrmsCpuBuffer.addr(),
                                   nUeGrps * sizeof(cuphyPuschRxUeGrpPrms_t), cudaMemcpyHostToDevice, strm));
        for (int32_t t = 0; t < CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST; ++t) {
            CUDA_CHECK(cudaMemcpyAsync(dynDescrGpuAddrs[t], dynDescrCpuAddrs[t], dynDescrSizeBytes,
                                       cudaMemcpyHostToDevice, strm));
        }
        CUDA_CHECK(cudaStreamSynchronize(strm));

        // Pass 1: cuPHY's own LS stage followed by the model stage.
        puschRxChEst->chestStream().launchKernels(strm);
        puschRxChEst->chestStream().launchSecondaryKernels(strm);
        CUDA_CHECK(cudaStreamSynchronize(strm));

        std::vector<HostC32> lsCuphy, hestCuphy, lsRef, hestRef;
        for (uint32_t i = 0; i < nUeGrps; ++i) {
            lsCuphy.push_back(toHost(tLSEstArray[i], strm));
            hestCuphy.push_back(toHost(tHEstArray[i], strm));
            const std::string lsName = "reference_ml_chest_H_LS_est" + std::to_string(i);
            if (!fInput.is_valid_dataset(lsName.c_str())) {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "UE group {}: {} has ml_chest_backend {} but no {}; regenerate it with LLS",
                           i, inputFilename, *backend, lsName);
                return 1;
            }
            lsRef.push_back(loadReference(fInput, lsName, strm));
            hestRef.push_back(loadReference(fInput, "reference_H_est" + std::to_string(i), strm));
            const size_t nLs = numElements(tLSEstArray[i].layout());
            if (numElements(lsRef[i].layout()) != nLs || numElements(hestRef[i].layout()) != numElements(tHEstArray[i].layout())) {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "UE group {}: reference size does not match the ChEst tensors", i);
                return 1;
            }
        }

        // Pass 2: the TV's LS replaces cuPHY's LS; only the model stage re-runs.
        for (uint32_t i = 0; i < nUeGrps; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(tLSEstArray[i].addr(), lsRef[i].addr(),
                                       numElements(tLSEstArray[i].layout()) * sizeof(cuComplex),
                                       cudaMemcpyHostToDevice, strm));
            tHEstArray[i].fill<cuComplex>({0.0f, 0.0f}, strm);
        }
        puschRxChEst->chestStream().launchSecondaryKernels(strm);
        CUDA_CHECK(cudaStreamSynchronize(strm));

        std::unique_ptr<hdf5hpp::hdf5_file> dbg;
        if (!outputFilename.empty()) {
            dbg = std::make_unique<hdf5hpp::hdf5_file>(hdf5hpp::hdf5_file::create(outputFilename.c_str()));
        }
        bool passed = true;
        for (uint32_t i = 0; i < nUeGrps; ++i) {
            const HostC32 hestInjected = toHost(tHEstArray[i], strm);
            const size_t nLs = numElements(tLSEstArray[i].layout());
            const size_t nH  = numElements(tHEstArray[i].layout());
            const auto* rLs = static_cast<const cuComplex*>(lsRef[i].addr());
            const auto* rH  = static_cast<const cuComplex*>(hestRef[i].addr());
            const double lsSnr   = snrDb(rLs, static_cast<const cuComplex*>(lsCuphy[i].addr()), nLs);
            const double hSnr    = snrDb(rH, static_cast<const cuComplex*>(hestCuphy[i].addr()), nH);
            const double hInjSnr = snrDb(rH, static_cast<const cuComplex*>(hestInjected.addr()), nH);
            NVLOGC_FMT(NVLOG_PUSCH, "UE group {}: LS SNR {:.3f} dB | ChEst SNR cuPHY LS {:.3f} dB | ChEst SNR TV LS {:.3f} dB",
                       i, lsSnr, hSnr, hInjSnr);
            passed = passed && !std::isnan(hInjSnr) && hInjSnr >= snrThreshold;
            if (dbg) {
                cuphy::write_HDF5_dataset(*dbg, tLSEstArray[i], ("LSEstTv" + std::to_string(i)).c_str());
                cuphy::write_HDF5_dataset(*dbg, lsCuphy[i], ("LSEst" + std::to_string(i)).c_str());
                cuphy::write_HDF5_dataset(*dbg, hestCuphy[i], ("HEst" + std::to_string(i)).c_str());
                cuphy::write_HDF5_dataset(*dbg, hestInjected, ("HEstInjected" + std::to_string(i)).c_str());
            }
        }
        puschRxChEst.reset();
        CUDA_CHECK(cudaDeviceSynchronize());

        if (passed) {
            NVLOGC_FMT(NVLOG_PUSCH, "ML ChEst LS-injection test vector {} PASSED", inputFilename);
            return 0;
        }
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "ML ChEst LS-injection test vector {} FAILED", inputFilename);
        return 1;
    }
    catch (const std::exception& e)
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "EXCEPTION: {}\n", e.what());
        return 1;
    }
    catch (...)
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT, "UNKNOWN EXCEPTION\n");
        return 1;
    }
}
