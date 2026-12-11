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

#include <atomic>
#include <cstdio>

#include "bfw_mi.hpp"
#include "bfw_tx.hpp"
#include "cuphy_err.hpp"
#include "cuphy_testWrkr.hpp"

namespace {

std::atomic<bool> requested{false};
std::atomic<bool> failed{false};
std::atomic<bool> executed{false};
std::atomic<bool> scored{false};
struct HostTensor {
    std::vector<bfw_mi::Complex> values;
    std::array<size_t, 3> dimensions;

    [[nodiscard]] bfw_mi::TensorView view() const {
        return {values, dimensions};
    }
};

/**
 * Copy a host-readable native complex tensor into owned dense storage.
 *
 * @tparam Tensor Native host tensor type with complex FP16 or FP32 elements.
 * @param[in] tensor Tensor with at most three dimensions. Channel axes are PRG,
 *                   antenna, UE layer; reference axes are antenna, layer, PRG.
 * @return Complex-double snapshot preserving the three native extents, with
 *         axis zero contiguous regardless of the input strides.
 * @pre All writes and transfers to the host-readable tensor have completed.
 * @note This helper performs no CUDA operations or stream synchronization.
 * @throws std::runtime_error If the tensor rank exceeds three.
 */
template <class Tensor> HostTensor host_tensor(const Tensor &tensor) {
    bfw_mi::require(tensor.rank() <= 3, "MI tensors must have at most three dimensions");
    const auto dimensions = tensor.layout().dimensions();
    const auto strides = tensor.strides();
    HostTensor result{
            {},
            {static_cast<size_t>(dimensions[0]),
             static_cast<size_t>(dimensions[1]),
             static_cast<size_t>(dimensions[2])}};
    result.values.reserve(result.dimensions[0] * result.dimensions[1] * result.dimensions[2]);
    for (int third = 0; third < dimensions[2]; ++third) {
        for (int second = 0; second < dimensions[1]; ++second) {
            for (int first = 0; first < dimensions[0]; ++first) {
                const auto value = tensor
                                           .addr()[first * strides[0] + second * strides[1] +
                                                   third * strides[2]];
                result.values.emplace_back(
                        static_cast<float>(value.x), static_cast<float>(value.y));
            }
        }
    }
    return result;
}

/**
 * Snapshot native channel estimates through pinned FP16 host storage.
 *
 * @param[in] data Dataset containing the native channel-estimate buffers.
 * @param[in] stream Stream used for the conversions and transfers; synchronized
 *                   before the helper reads the host tensors.
 * @return Owned complex-double snapshots in channel-buffer order, each with
 *         axes PRG, antenna, UE layer and contiguous axis zero.
 * @throws cuphy::cuda_driver_exception If stream synchronization fails.
 * @throws std::runtime_error If a channel tensor has more than three dimensions.
 */
std::vector<HostTensor> copy_channels(const bfwDynApiDataset &data, cudaStream_t stream) {
    std::vector<cuphy::typed_tensor<CUPHY_C_16F, cuphy::pinned_alloc>> native;
    for (const auto &channel : data.tSrsChEstVec) {
        native.emplace_back(channel.layout());
        native.back().convert(channel, stream);
    }
    CU_CHECK_EXCEPTION(cuStreamSynchronize(stream));
    std::vector<HostTensor> result;
    for (const auto &channel : native) {
        result.push_back(host_tensor(channel));
    }
    return result;
}

/**
 * Copy a group's packed native BFP9 coefficients into owned host storage.
 *
 * @param[in] data Dataset selecting host or device output-buffer storage.
 * @param[in] group Output-buffer index, antenna/layer/PRG counts and beam-ID mode.
 * @param[in] stream Producer stream, synchronized before copying device output.
 * @return Layer-major, then PRG-major bytes. Each antenna block contains an
 *         exponent, optional two-byte beam ID and signed nine-bit IQ components.
 * @pre For host output, the producer has completed writing the buffer; this
 *      branch copies directly without synchronizing the stream.
 * @throws std::runtime_error If the selected output-buffer pointer is null.
 * @throws cuphy::cuda_driver_exception If device synchronization or copying fails.
 */
std::vector<uint8_t>
copy_output(const bfwDynApiDataset &data, const cuphyBfwUeGrpPrm_t &group, cudaStream_t stream) {
    const size_t block = 1 + group.nRxAnt * 18 / 8 + (group.beamIdOffset >= 0 ? 2 : 0);
    const size_t bytes = block * group.nBfLayers * group.nPrbGrp;
    std::vector<uint8_t> packed(bytes);
    const auto *source = data.bfwComppBufVec.at(group.coefBufIdx);
    bfw_mi::require(source != nullptr, "Missing CUDA BFW output");
    if (data.m_outputBufferMode == OutputBufferMode::Device) {
        CU_CHECK_EXCEPTION(cuStreamSynchronize(stream));
        CU_CHECK_EXCEPTION(
                cuMemcpyDtoH(packed.data(), reinterpret_cast<CUdeviceptr>(source), bytes));
    } else {
        std::copy_n(source, bytes, packed.data());
    }
    return packed;
}

size_t check_cell(
        const bfwDynApiDataset &data,
        std::span<const bfw_mi::ChannelView> channels,
        double beta,
        bool ml_selected,
        const std::string &source,
        size_t global_group,
        uint32_t worker,
        size_t slot,
        size_t cell,
        cudaStream_t stream) {
    auto file = hdf5hpp::hdf5_file::open(source.c_str());
    const auto sizes = cuphy::get_HDF5_struct(file, "sizes");
    const auto count = sizes.get_value_as<uint16_t>("nUeGrps");
    for (uint16_t local_group = 0; local_group < count; ++local_group, ++global_group) {
        const auto &group = data.bfwUeGrpPrmVec.at(global_group);
        std::vector<bfw_mi::LayerMapping> layers;
        for (size_t layer = 0; layer < group.nBfLayers; ++layer) {
            layers.push_back(
                    {group.pBfLayerPrm[layer].chEstInfoBufIdx,
                     group.pBfLayerPrm[layer].ueLayerIndex});
        }
        const bfw_mi::GroupView layout{
                group.nRxAnt,
                group.nPrbGrp,
                group.startPrb,
                group.bfwPrbGrpSize,
                layers,
                group.beamIdOffset >= 0};
        const auto [name, ml_group] = bfw_mi::select_reference(layout, local_group, ml_selected);
        const auto reference = cuphy::typed_tensor_from_dataset<CUPHY_C_32F, cuphy::pinned_alloc>(
                file.open_dataset(name.c_str()), cuphy::tensor_flags::align_tight, stream);
        CU_CHECK_EXCEPTION(cuStreamSynchronize(stream));
        const auto host_reference = host_tensor(reference);
        const auto packed = copy_output(data, group, stream);
        const auto [expected, candidate] =
                bfw_mi::group_means(channels, layout, host_reference.view(), packed, beta);
        const double loss = bfw_mi::loss_percent(expected, candidate);
        const bool passed = loss <= bfw_mi::max_loss_percent;
        if (!passed) {
            failed.store(true);
        }
        executed.store(true);
        scored.store(true);
        printf("MLBF_MI worker=%u slot=%zu cell=%zu group=%u module=%s reference_dataset=%s "
               "prgs=%u reference=%.9f cuda=%.9f loss_percent=%.6f result=%s tv=%s\n",
               worker,
               slot,
               cell,
               unsigned(local_group),
               ml_group ? "MLBF" : "rZF",
               name.c_str(),
               unsigned(group.nPrbGrp),
               expected,
               candidate,
               loss,
               passed ? "PASS" : "FAIL",
               source.c_str());
    }
    return global_group;
}

} // namespace

void bfw_mi::request_checks() noexcept {
    requested.store(true);
}

bool bfw_mi::checks_requested() noexcept {
    return requested.load();
}

bool bfw_mi::checks_failed() noexcept {
    return failed.load();
}

bool bfw_mi::checks_executed() noexcept {
    return executed.load();
}

bool bfw_mi::checks_scored() noexcept {
    return scored.load();
}

/** Evaluate actual outputs after timing; use native routing to choose each reference. */
void cuPHYTestWorker::checkDlbfwMi() {
    if (!m_ref_check_mlbf || !m_runDlbfw) {
        return;
    }
    for (size_t slot = 0; slot < m_dlbfwMiExecuted.size(); ++slot) {
        if (!m_dlbfwMiExecuted[slot]) {
            continue;
        }
        const auto &data = m_dlbfwDynamicApiDatasetVec.at(slot).at(0);
        const auto stream = m_cuStrmsDlbfw.at(0).handle();
        const bool ml_selected = static_cast<BfwTx *>(m_dlbfwPipelineVec.at(slot).at(0).handle())
                                         ->activeMlEntries() > 0;
        if (!ml_selected) {
            // MU bfwBuf can also contain the selected ML model's output. No rZF
            // reference can be inferred from that dataset in a model-generated TV.
            executed.store(true);
            printf("MLBF_MI worker=%u slot=%zu module=rZF result=NOT_APPLICABLE "
                   "reason=whole_invocation_fallback\n",
                   m_wrkrId,
                   slot);
            continue;
        }
        const auto snapshots = copy_channels(data, stream);
        std::vector<bfw_mi::ChannelView> channels;
        for (size_t index = 0; index < snapshots.size(); ++index) {
            const auto &info = data.srsChEstBufInfoVec.at(index);
            channels.push_back(
                    {snapshots[index].view(),
                     info.startPrbGrp,
                     info.srsPrbGrpSize,
                     info.startValidPrg,
                     info.nValidPrg});
        }
        const double beta = m_dlbfwStaticApiDatasetVec.at(slot).at(0).bfwStatPrms.beta;
        size_t global_group = 0;
        for (size_t cell = 0; cell < m_nDlbfwCells; ++cell) {
            const auto &source = m_dlbfwMiSources.at(slot * m_nDlbfwCells + cell);
            global_group = check_cell(
                    data,
                    channels,
                    beta,
                    ml_selected,
                    source,
                    global_group,
                    m_wrkrId,
                    slot,
                    cell,
                    stream);
        }
        bfw_mi::require(
                global_group == data.bfwUeGrpPrmVec.size(), "Incomplete MI cell/group coverage");
    }
    fflush(stdout);
}
