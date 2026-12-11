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
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "mlbf_mi_hdf5.hpp"
#include "mlbf_mi_tv.hpp"

namespace ru::mlbf {
namespace {

struct Pair final {
    double re;
    double im;
};

std::vector<Pair> read_complex(hdf5hpp::hdf5_dataset &dataset) {
    const auto type = dataset.get_datatype();
    if (H5Tget_class(type.id()) != H5T_COMPOUND || H5Tget_nmembers(type.id()) != 2 ||
        H5Tget_member_index(type.id(), "re") < 0 || H5Tget_member_index(type.id(), "im") < 0) {
        throw std::runtime_error("MLBF MI tensor requires complex {re, im} storage");
    }
    for (unsigned i = 0; i < 2; ++i) {
        hdf5hpp::hdf5_datatype member(H5Tget_member_type(type.id(), i));
        if (H5Tget_class(member.id()) != H5T_FLOAT || H5Tget_size(member.id()) > sizeof(double)) {
            throw std::runtime_error("MLBF MI tensor components must be floating point");
        }
    }
    hdf5hpp::hdf5_datatype memory_type(H5Tcreate(H5T_COMPOUND, sizeof(Pair)));
    if (H5Tinsert(memory_type.id(), "re", offsetof(Pair, re), H5T_NATIVE_DOUBLE) < 0 ||
        H5Tinsert(memory_type.id(), "im", offsetof(Pair, im), H5T_NATIVE_DOUBLE) < 0) {
        throw std::runtime_error("MLBF MI cannot create complex memory type");
    }
    std::vector<Pair> values(dataset.get_num_elements());
    constexpr hid_t all_space = 0; // H5S_ALL without the legacy C-style-cast macro.
    if (H5Dread(dataset.id(), memory_type.id(), all_space, all_space, H5P_DEFAULT, values.data()) <
        0) {
        throw std::runtime_error("MLBF MI cannot read complex tensor");
    }
    for (const auto &value : values) {
        if (!std::isfinite(value.re) || !std::isfinite(value.im)) {
            throw std::runtime_error("MLBF MI tensor contains nonfinite values");
        }
    }
    return values;
}

} // namespace

Reference load_reference(
        hdf5hpp::hdf5_file &file,
        const std::string_view pdu_name,
        const GroupIndex group,
        const PrgMapping mapping) {
    const bool flexible_prgs = mapping == PrgMapping::flexible;
    auto dataset = file.open_dataset(std::string(pdu_name).c_str());
    auto pdu = dataset[0];
    ReferenceData ref;
    const auto nues = pdu["nUes"].as<uint32_t>();
    const auto ranks = pdu["numOfUeAnt"].as<std::vector<uint32_t>>();
    const auto buffers = pdu["srsChestBufferIndex"].as<std::vector<uint32_t>>();
    const auto ant_start = pdu["gnbAntIdxStart"].as<std::vector<uint32_t>>();
    const auto ant_end = pdu["gnbAntIdxEnd"].as<std::vector<uint32_t>>();
    const auto rb_start = pdu["rbStart"].as<uint32_t>();
    const auto rb_size = pdu["rbSize"].as<uint32_t>();
    const auto prg_size = pdu["bfwPrbGrpSize"].as<uint32_t>();
    ref.prgs = pdu["numPRGs"].as<uint32_t>();
    ref.beta = pdu["beta"].as<double>();
    if (nues == 0 || nues > MAX_LAYERS || ranks.size() < nues || buffers.size() < nues ||
        ant_start.size() < nues || ant_end.size() < nues || prg_size == 0 || rb_size == 0 ||
        ref.prgs == 0 || ref.prgs > MAX_PRGS || ref.prgs != (rb_size + prg_size - 1) / prg_size ||
        pdu["bfwUL"].as<uint32_t>() != 0 || pdu["compressBitWidth"].as<uint32_t>() != 9) {
        throw std::runtime_error("MLBF MI requires a valid DL BFP9 PDU and PRG allocation");
    }
    ref.ranks.assign(ranks.begin(), ranks.begin() + nues);
    const auto layers = std::accumulate(ref.ranks.begin(), ref.ranks.end(), std::size_t{});
    if (layers == 0 || layers > MAX_LAYERS) {
        throw std::runtime_error("MLBF MI reference layer count is invalid");
    }
    for (const auto rank : ref.ranks) {
        if (rank == 0 || rank > MAX_RANK) {
            throw std::runtime_error("MLBF MI reference UE rank is invalid");
        }
    }

    std::size_t layer = 0;
    for (std::size_t ue = 0; ue < nues; ++ue) {
        const auto suffix = std::to_string(buffers[ue]);
        auto info_dataset = file.open_dataset(("srsChEstInfo" + suffix).c_str());
        auto info = info_dataset[0];
        const auto antennas = info["nGnbAnt"].as<uint32_t>();
        const auto srs_prgs = info["nPrbGrps"].as<uint32_t>();
        const auto srs_layers = info["nUeAnt"].as<uint32_t>();
        const auto srs_size = info["srsPrbGrpSize"].as<uint32_t>();
        const auto srs_start = info["startPrbGrp"].as<uint32_t>();
        if (antennas == 0 || antennas > MAX_ANTENNAS || antennas % 4 != 0 ||
            (ref.antennas != 0 && ref.antennas != antennas) || ant_start[ue] != 0 ||
            ant_end[ue] + 1 != antennas || srs_prgs == 0 || srs_prgs > MAX_PRGS ||
            srs_layers == 0 || srs_layers > MAX_RANK || srs_size == 0 ||
            (flexible_prgs &&
             (prg_size < srs_size || static_cast<uint64_t>(srs_start) * srs_size > rb_start))) {
            throw std::runtime_error("MLBF MI SRS antenna or PRG mapping is incompatible");
        }
        ref.antennas = antennas;
        if (ref.channel.empty()) {
            ref.channel.resize(ref.prgs * layers * ref.antennas);
        }
        const auto stride = flexible_prgs ? prg_size / srs_size : 1U;
        const int64_t start =
                flexible_prgs ? static_cast<int64_t>(rb_start / srs_size) + stride / 2 - srs_start
                              : static_cast<int64_t>(rb_start / prg_size) - srs_start;
        if (start < 0) {
            throw std::runtime_error("MLBF MI SRS PRG range is out of bounds");
        }
        auto channel_dataset = file.open_dataset(("srsChEstHalf" + suffix).c_str());
        if (channel_dataset.get_dataspace().get_dimensions() !=
            std::vector<hsize_t>{srs_layers, antennas, srs_prgs}) {
            throw std::runtime_error(
                    "MLBF MI SRS tensor must have shape [UE antenna, gNB antenna, PRG]");
        }
        const auto channel = read_complex(channel_dataset);
        for (std::size_t rank = 0; rank < ref.ranks[ue]; ++rank, ++layer) {
            const auto name = "ueAntIdx" + std::to_string(rank);
            const auto indices = pdu[name.c_str()].as<std::vector<uint32_t>>();
            if (indices.size() < nues || indices[ue] >= srs_layers) {
                throw std::runtime_error("MLBF MI UE antenna index is out of bounds");
            }
            for (std::size_t prg = 0; prg < ref.prgs; ++prg) {
                for (std::size_t ant = 0; ant < ref.antennas; ++ant) {
                    auto source_prg = std::min(
                            static_cast<std::size_t>(start) + prg * stride,
                            static_cast<std::size_t>(srs_prgs - 1));
                    // Match the ML runtime gather's 273-PRB carrier edge convention:
                    // local SRS PRG 136 reuses 135. MEM_BANK_CONFIG marks its entire
                    // stored range valid, so the other clamp is [0, nPrbGrps-1].
                    if (source_prg == 136) {
                        --source_prg;
                    }
                    const auto value =
                            channel[(indices[ue] * ref.antennas + ant) * srs_prgs + source_prg];
                    ref.channel[(prg * layers + layer) * ref.antennas + ant] = {value.re, value.im};
                }
            }
        }
    }
    const auto name = "bfwMlUeGrp" + std::to_string(group.get());
    if (!file.is_valid_dataset(name.c_str())) {
        throw std::runtime_error(
                "MLBF MI required uncompressed reference dataset is missing: " + name);
    }
    auto weights_dataset = file.open_dataset(name.c_str());
    if (weights_dataset.get_dataspace().get_dimensions() !=
        std::vector<hsize_t>{ref.prgs, layers, ref.antennas}) {
        throw std::runtime_error(
                "MLBF MI reference tensor must have shape [PRG, layer, gNB antenna]");
    }
    const auto input = read_complex(weights_dataset);
    std::vector<Complex> weights;
    weights.reserve(input.size());
    std::ranges::transform(input, std::back_inserter(weights), [](const Pair value) {
        return Complex(value.re, value.im);
    });
    return Reference(std::move(ref), weights);
}

} // namespace ru::mlbf
