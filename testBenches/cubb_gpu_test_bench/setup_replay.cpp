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

#include <cstdio>
#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>

#include <hdf5.h>

#include "setup_replay.hpp"

namespace setup_replay {
namespace {
class H5Handle final {
public:
    H5Handle(hid_t id, herr_t (*close)(hid_t)) : id_(id), close_(close) {
        if (id < 0)
            throw std::runtime_error("Cannot read TV content for setup replay");
    }
    ~H5Handle() { close_(id_); }
    H5Handle(const H5Handle &) = delete;
    H5Handle &operator=(const H5Handle &) = delete;
    operator hid_t() const { return id_; }

private:
    hid_t id_;
    herr_t (*close_)(hid_t);
};
void check(herr_t status) {
    if (status < 0)
        throw std::runtime_error("Cannot decode TV content for setup replay");
}
void append(std::vector<uint8_t> &bytes, const void *data, size_t count) {
    if (count == 0)
        return;
    const auto *first = static_cast<const uint8_t *>(data);
    bytes.insert(bytes.end(), first, first + count);
}
void text(std::vector<uint8_t> &bytes, std::string_view value) {
    const uint64_t size = value.size();
    append(bytes, &size, sizeof(size));
    append(bytes, value.data(), value.size());
}
bool is_sample(std::string_view name) {
    // All other datasets (including reference data) conservatively participate
    // in configuration identity. Unknown fields can never cause false reuse.
    const auto basename = name.substr(name.find_last_of('/') + 1);
    return basename == "DataRx" || basename == "X_ULPIA_input_fp16" ||
           basename == "Ree_inv_ULPIA_input" || basename.starts_with("tb_payload") ||
           basename.ends_with("_payload") || basename == "dci_payload" || basename == "InputData" ||
           (basename.starts_with("tb") &&
            (basename.ends_with("_inputdata") || basename.ends_with("_codedcbs") ||
             basename.ends_with("_scramcbs")));
}
bool supported_type(hid_t type) {
    const auto kind = H5Tget_class(type);
    if (kind == H5T_VLEN || kind == H5T_REFERENCE || H5Tis_variable_str(type) > 0)
        return false;
    if (kind == H5T_COMPOUND) {
        const int members = H5Tget_nmembers(type);
        if (members < 0)
            throw std::runtime_error("Invalid compound TV type");
        for (int i = 0; i < members; ++i) {
            H5Handle member(H5Tget_member_type(type, static_cast<unsigned int>(i)), H5Tclose);
            if (!supported_type(member))
                return false;
        }
    } else if (kind == H5T_ARRAY) {
        H5Handle element(H5Tget_super(type), H5Tclose);
        return supported_type(element);
    }
    return true;
}
size_t encode_value(hid_t type, hid_t space, std::vector<uint8_t> &bytes, const auto &read) {
    const bool variable_string = H5Tis_variable_str(type) > 0;
    if (!variable_string &&
        (H5Tdetect_class(type, H5T_VLEN) > 0 || H5Tdetect_class(type, H5T_REFERENCE) > 0))
        throw std::runtime_error("Setup replay does not support variable-length/reference TV data");
    H5Handle memory_type(variable_string ? H5Tcopy(type) : H5Tget_native_type(type, H5T_DIR_DEFAULT), H5Tclose);
    if (H5Tget_class(memory_type) == H5T_COMPOUND)
        check(H5Tpack(memory_type));
    size_t type_size{};
    check(H5Tencode(memory_type, nullptr, &type_size));
    std::vector<uint8_t> encoded_type(type_size);
    check(H5Tencode(memory_type, encoded_type.data(), &type_size));
    const uint64_t encoded_size = type_size;
    append(bytes, &encoded_size, sizeof(encoded_size));
    append(bytes, encoded_type.data(), type_size);
    const int rank = H5Sget_simple_extent_ndims(space);
    if (rank < 0)
        throw std::runtime_error("Invalid TV dataspace");
    std::vector<hsize_t> dimensions(static_cast<size_t>(rank));
    check(H5Sget_simple_extent_dims(space, dimensions.data(), nullptr));
    append(bytes, &rank, sizeof(rank));
    append(bytes, dimensions.data(), dimensions.size() * sizeof(hsize_t));
    const auto count = H5Sget_simple_extent_npoints(space);
    const auto element_size = H5Tget_size(memory_type);
    if (count < 0 || element_size == 0 ||
        static_cast<uint64_t>(count) > std::numeric_limits<size_t>::max() / element_size)
        throw std::runtime_error("Invalid TV dataset size");
    std::vector<uint8_t> values;
    if (variable_string) {
        std::vector<char *> strings(static_cast<size_t>(count), nullptr);
        // HDF5 allocates the string payloads; reclaim them even if reading or
        // serializing throws. Identity must contain text, never pointer bytes.
        const auto reclaim = [&](char **data) {
            (void)H5Dvlen_reclaim(memory_type, space, H5P_DEFAULT, data);
        };
        const std::unique_ptr<char *, decltype(reclaim)> cleanup(strings.data(), reclaim);
        if (!strings.empty())
            check(read(memory_type, strings.data()));
        for (const auto *value : strings)
            text(values, value != nullptr ? std::string_view(value) : std::string_view{});
    } else {
        values.resize(static_cast<size_t>(count) * element_size, 0);
        if (!values.empty())
            check(read(memory_type, values.data()));
    }
    const uint64_t value_size = values.size();
    append(bytes, &value_size, sizeof(value_size));
    const auto prefix_size = bytes.size();
    append(bytes, values.data(), values.size());
    return prefix_size;
}
void encode_dataset(hid_t dataset, hid_t type, hid_t space,
                    std::string_view name, std::vector<uint8_t> &bytes) {
    text(bytes, name);
    encode_value(type, space, bytes, [&](hid_t memory_type, void *data) {
        return H5Dread(dataset, memory_type, static_cast<hid_t>(0),
                       static_cast<hid_t>(0), H5P_DEFAULT, data);
    });
}
void encode_fields(hid_t dataset, hid_t type, hid_t space, std::string_view name,
                   std::initializer_list<const char *> fields, std::vector<uint8_t> &bytes) {
    if (H5Tget_class(type) != H5T_COMPOUND)
        throw std::runtime_error("Pipeline creation parameters must be compound TV data");
    text(bytes, name);
    for (const auto *field : fields) {
        const int index = H5Tget_member_index(type, field);
        if (index < 0)
            continue;
        H5Handle member_type(H5Tget_member_type(type, static_cast<unsigned int>(index)), H5Tclose);
        H5Handle subset(H5Tcreate(H5T_COMPOUND, H5Tget_size(member_type)), H5Tclose);
        check(H5Tinsert(subset, field, 0, member_type));
        encode_dataset(dataset, subset, space, field, bytes);
    }
}
bool numbered_dataset(std::string_view name, std::string_view prefix) {
    if (!name.starts_with(prefix) || name.size() == prefix.size())
        return false;
    const auto suffix = name.substr(prefix.size());
    return std::all_of(suffix.begin(), suffix.end(), [](char character) {
        return character >= '0' && character <= '9';
    });
}
void encode_initialization(hid_t dataset, hid_t type, hid_t space,
                           std::string_view name, Content &content) {
    const auto bytes = [&](Channel channel) -> auto & {
        return content.initialization[static_cast<size_t>(channel)];
    };
    // Match the creation inputs read by StaticApiDataset and puschInitCellStatPrm
    // in examples/common/datasets.cpp. gnb_pars also contains dynamic scheduling
    // (slotNumber, numTb, nUserGroups); comparing the whole record would reject
    // supported pattern changes. Update this list with new constructor inputs;
    // dataset-name substrings cannot establish creation compatibility.
    if (name == "gnb_pars") {
        encode_fields(dataset, type, space, name, {
            "cellId", "nRx", "nPrb", "mu", "nCsi2Maps", "csi2Maps_buffer",
            "csi2Maps_sumOfPrmSizes", "csi2Maps_bufferStartIdxs", "listLength",
            "enableCfoCorrection", "enableWeightedAverageCfo", "enableToEstimation",
            "TdiMode", "enableDftSOfdm", "enable_static_dynamic_beamforming",
            "enableEarlyHarq", "ldpcEarlyTermination", "ldpcAlgoIndex", "ldpcFlags",
            "ldpcMaxNumItrAlgIdx", "ldpcMaxNumItr", "ldpcUseHalf",
            "enableRssiMeasurement", "enableSinrMeasurement", "eqCoeffAlgoIdx",
            "dmrsChEstAlgIdx", "enablePerPrgChEst", "enableCsiP2Fapiv3"}, bytes(Channel::Pusch));
    } else if (name == "debug_pars") {
        encode_fields(dataset, type, space, name, {"forcedNumCsi2Bits"}, bytes(Channel::Pusch));
    } else if (name == "cellStat_pars") {
        // PDSCH read_cell_static_pars_from_file; also the PUSCH API-TV loader.
        for (auto channel : {Channel::Pusch, Channel::Pdsch})
            encode_fields(dataset, type, space, name,
                    {"phyCellId", "nRxAnt", "nTxAnt", "nPrbUlBwp", "nPrbDlBwp", "mu"}, bytes(channel));
    } else if (name == "puschStat_pars" || name == "WFreq" || name == "WFreq4" ||
            name == "WFreqSmall" || name == "ShiftSeq" || name == "UnShiftSeq" ||
            name == "ShiftSeq4" || name == "UnShiftSeq4" || name == "rkhsPrms" ||
            name == "prbRksPrms" || name == "zpRksPrms" ||
            numbered_dataset(name, "corr_half_nZpDmrsSc") || numbered_dataset(name, "eigVecCob") ||
            numbered_dataset(name, "corr") || numbered_dataset(name, "eigVal") ||
            numbered_dataset(name, "interpCob") || numbered_dataset(name, "zpInterpVec") ||
            numbered_dataset(name, "zpDmrsScEigenVec") ||
            numbered_dataset(name, "zpSecondStageTwiddleFactors") ||
            numbered_dataset(name, "zpSecondStageFourierPerm")) {
        encode_dataset(dataset, type, space, name, bytes(Channel::Pusch));
    } else if (name == "cellStatPrm") {
        // pucchStaticApiDataset reads cell parameters in order, but obtains
        // the polar list length only from the first cell in each instance.
        encode_fields(dataset, type, space, name,
                {"phyCellId", "nRxAnt", "nTxAnt", "nPrbUlBwp", "nPrbDlBwp", "mu"},
                bytes(Channel::Pucch));
        encode_fields(dataset, type, space, name, {"listLength"}, content.pucch_first_cell_initialization);
    } else if (name == "srsCellParams") {
        encode_fields(dataset, type, space, name,
                {"mu", "nRxAnt", "nRxAntSrs", "nPrbs", "chEstAlgoIdx",
                 "chEstToL2NormalizationAlgo", "chEstToL2ConstantScaler"}, bytes(Channel::Srs));
    } else if (name == "focc_table" || name == "focc_table_comb2" || name == "focc_table_comb4" ||
            name == "W_comb2_nPorts1_wide" || name == "W_comb2_nPorts2_wide" ||
            name == "W_comb2_nPorts4_wide" || name == "W_comb2_nPorts8_wide" ||
            name == "W_comb4_nPorts1_wide" ||
            name == "W_comb4_nPorts2_wide" || name == "W_comb4_nPorts4_wide" ||
            name == "W_comb4_nPorts6_wide" || name == "W_comb4_nPorts12_wide" ||
            name == "W_comb2_nPorts1_narrow" || name == "W_comb2_nPorts2_narrow" ||
            name == "W_comb2_nPorts4_narrow" || name == "W_comb2_nPorts8_narrow" ||
            name == "W_comb4_nPorts1_narrow" ||
            name == "W_comb4_nPorts2_narrow" || name == "W_comb4_nPorts4_narrow" ||
            name == "W_comb4_nPorts6_narrow" || name == "W_comb4_nPorts12_narrow" ||
            name == "debiasPrms" || name == "srsRkhsPrms" ||
            numbered_dataset(name, "srsRkhs_eigenVecs_grid") ||
            numbered_dataset(name, "srsRkhs_eigValues_grid") ||
            numbered_dataset(name, "srsRkhs_eigenCorr_grid") ||
            name == "srsRkhs_secondStageFourierPerm_grid2" ||
            name == "srsRkhs_secondStageTwiddleFactors_grid2") {
        encode_dataset(dataset, type, space, name, bytes(Channel::Srs));
    } else if (name == "bfwStatParms") {
        encode_fields(dataset, type, space, name, {"lambda", "beta", "bfwPowerNormAlg_selector"},
                content.bfw_first_cell_initialization);
    }
    // PDCCH and SSB creation consume only worker capacities/options, not TV data.
    // CSI-RS dimensions, PUCCH aggregate capacities and BFW bounds are derived below.
    // PRACH owns its initial inputs and requires complete content equality.
}
std::vector<uint16_t> read_u16_member(
        hid_t dataset, const char *field, std::optional<uint16_t> fallback = {}) {
    H5Handle type(H5Dget_type(dataset), H5Tclose);
    if (H5Tget_class(type) != H5T_COMPOUND)
        throw std::runtime_error("Pipeline creation parameters must be compound TV data");
    H5Handle space(H5Dget_space(dataset), H5Sclose);
    const auto count = H5Sget_simple_extent_npoints(space);
    if (count < 0 || static_cast<uint64_t>(count) > std::numeric_limits<size_t>::max() / sizeof(uint64_t))
        throw std::runtime_error("Invalid pipeline creation-parameter size");
    const int member_index = H5Tget_member_index(type, field);
    if (member_index < 0) {
        if (fallback)
            return std::vector<uint16_t>(static_cast<size_t>(count), *fallback);
        throw std::runtime_error(std::string("Missing pipeline creation field: ") + field);
    }
    H5Handle member_type(H5Tget_member_type(type, static_cast<unsigned int>(member_index)), H5Tclose);
    if (H5Tget_class(member_type) != H5T_INTEGER || H5Tget_size(member_type) > sizeof(uint64_t))
        throw std::runtime_error(std::string("Invalid integer pipeline creation field: ") + field);
    // Read widely before narrowing: HDF5's integer conversion may silently
    // saturate an oversized or negative count instead of reporting an error.
    const auto read = [&](hid_t native_type, auto zero) {
        using Value = decltype(zero);
        H5Handle subset(H5Tcreate(H5T_COMPOUND, sizeof(Value)), H5Tclose);
        check(H5Tinsert(subset, field, 0, native_type));
        std::vector<Value> wide(static_cast<size_t>(count));
        if (!wide.empty())
            check(H5Dread(dataset, subset, static_cast<hid_t>(0), static_cast<hid_t>(0), H5P_DEFAULT, wide.data()));
        std::vector<uint16_t> values;
        values.reserve(wide.size());
        for (const auto value : wide) {
            if (value < zero || static_cast<uint64_t>(value) > std::numeric_limits<uint16_t>::max())
                throw std::runtime_error(std::string("Pipeline creation field exceeds uint16 range: ") + field);
            values.push_back(static_cast<uint16_t>(value));
        }
        return values;
    };
    const auto sign = H5Tget_sign(member_type);
    if (sign == H5T_SGN_2)
        return read(H5T_NATIVE_INT64, int64_t{});
    if (sign == H5T_SGN_NONE)
        return read(H5T_NATIVE_UINT64, uint64_t{});
    throw std::runtime_error(std::string("Invalid sign for pipeline creation field: ") + field);
}
std::optional<std::array<uint16_t, 2>> read_bfw_creation_bounds(hid_t file) {
    const auto has_options = H5Lexists(file, "bfwStatParms", H5P_DEFAULT);
    const auto has_groups = H5Lexists(file, "cuphyBfwUeGrpPrm", H5P_DEFAULT);
    check(has_options);
    check(has_groups);
    if (has_options == 0 && has_groups == 0)
        return std::nullopt;
    // bfwStaticApiDataset takes maxima over all cells of one instance, using
    // the first nUeGrps records of each cell. Retain each cell's contribution
    // until comparison has the actual pipeline-instance grouping.
    H5Handle sizes(H5Dopen2(file, "sizes", H5P_DEFAULT), H5Dclose);
    H5Handle groups(H5Dopen2(file, "cuphyBfwUeGrpPrm", H5P_DEFAULT), H5Dclose);
    const auto counts = read_u16_member(sizes, "nUeGrps");
    const auto antennas = read_u16_member(groups, "nRxAnt");
    const auto prb_groups = read_u16_member(groups, "nPrbGrp");
    if (counts.size() != 1 || counts.front() > antennas.size() || counts.front() > prb_groups.size())
        throw std::runtime_error("BFW UE-group count exceeds creation-bound storage");
    uint16_t max_antennas{};
    uint16_t max_prb_groups{};
    for (size_t group = 0; group < counts.front(); ++group) {
        if (antennas[group] > std::numeric_limits<uint8_t>::max())
            throw std::runtime_error("BFW antenna count exceeds pipeline creation range");
        max_antennas = std::max(max_antennas, antennas[group]);
        max_prb_groups = std::max(max_prb_groups, prb_groups[group]);
    }
    return std::array<uint16_t, 2>{max_antennas, max_prb_groups};
}
std::optional<std::array<uint16_t, 4>> read_pucch_creation_capacity(hid_t file) {
    const auto is_pucch = H5Lexists(file, "cellStatPrm", H5P_DEFAULT);
    check(is_pucch);
    if (is_pucch == 0)
        return std::nullopt;
    // Match compute_pucch_aggregate_capacity: F0/F1 reserve distinct
    // (startPrb + BWPStart, startSym) groups within each cell; F2/F3 reserve
    // UCI counts. Locations/payloads may change while those capacities match.
    H5Handle group(H5Dopen2(file, "cellGrpDynPrm", H5P_DEFAULT), H5Dclose);
    const auto count = [&](const char *field) {
        const auto values = read_u16_member(group, field);
        if (values.size() != 1)
            throw std::runtime_error("PUCCH cell-group counts must have one record");
        return values.front();
    };
    const auto groups = [&](const char *name, uint16_t size) -> uint16_t {
        if (size == 0)
            return 0;
        H5Handle dataset(H5Dopen2(file, name, H5P_DEFAULT), H5Dclose);
        const auto start_prb = read_u16_member(dataset, "startPrb");
        const auto bwp_start = read_u16_member(dataset, "BWPStart", 0);
        const auto start_symbol = read_u16_member(dataset, "startSym");
        if (size > start_prb.size() || size > bwp_start.size() || size > start_symbol.size())
            throw std::runtime_error("PUCCH UCI count exceeds creation-bound storage");
        std::set<std::pair<uint16_t, uint16_t>> distinct;
        for (size_t index = 0; index < size; ++index) {
            if (start_symbol[index] > std::numeric_limits<uint8_t>::max())
                throw std::runtime_error("PUCCH start symbol exceeds pipeline creation range");
            distinct.emplace(static_cast<uint16_t>(start_prb[index] + bwp_start[index]), start_symbol[index]);
        }
        return static_cast<uint16_t>(distinct.size());
    };
    const std::array<uint16_t, 4> capacity{
        groups("F0UciPrms", count("nF0Ucis")), groups("F1UciPrms", count("nF1Ucis")),
        count("nF2Ucis"), count("nF3Ucis")};
    return capacity;
}
void encode_csirs_creation_shape(hid_t file, std::vector<uint8_t> &bytes) {
    const char *name = nullptr;
    for (const auto *candidate : {"X_tf_fp16", "X_tf"}) {
        const auto exists = H5Lexists(file, candidate, H5P_DEFAULT);
        check(exists);
        if (exists > 0) {
            name = candidate;
            break;
        }
    }
    if (!name)
        return;
    // csirsStaticApiDataset derives nPrbDlBwp and nTxAnt from this tensor.
    // cuPHY reverses HDF5 dimensions; tensor values/type are not creation inputs.
    H5Handle dataset(H5Dopen2(file, name, H5P_DEFAULT), H5Dclose);
    H5Handle space(H5Dget_space(dataset), H5Sclose);
    const int rank = H5Sget_simple_extent_ndims(space);
    if (rank < 0)
        throw std::runtime_error("Invalid CSI-RS creation tensor shape");
    std::vector<hsize_t> dimensions(static_cast<size_t>(rank));
    check(H5Sget_simple_extent_dims(space, dimensions.data(), nullptr));
    const uint64_t prbs = rank > 0 ? dimensions.back() / 12 : 0;
    const uint64_t antennas = rank >= 3 ? dimensions[dimensions.size() - 3] : 0;
    text(bytes, "CSI-RS cell bandwidth and transmit antennas");
    append(bytes, &prbs, sizeof(prbs));
    append(bytes, &antennas, sizeof(antennas));
}
struct Reader {
    Content content;
    std::exception_ptr error;
};
herr_t attribute(hid_t object, const char *name, const H5A_info_t *, void *context) {
    auto &reader = *static_cast<Reader *>(context);
    try {
        H5Handle attr(H5Aopen(object, name, H5P_DEFAULT), H5Aclose);
        H5Handle type(H5Aget_type(attr), H5Tclose);
        H5Handle space(H5Aget_space(attr), H5Sclose);
        text(reader.content.configuration, name);
        if (H5Tis_variable_str(type) <= 0 && !supported_type(type)) {
            reader.content.reusable = false;
            return 0;
        }
        encode_value(type, space, reader.content.configuration, [&](hid_t memory_type, void *data) {
            return H5Aread(attr, memory_type, data);
        });
        return 0;
    } catch (...) {
        reader.error = std::current_exception();
        return -1;
    }
}
herr_t object(hid_t file, const char *name, const H5O_info_t *info, void *context) {
    auto &reader = *static_cast<Reader *>(context);
    try {
        H5Handle obj(H5Oopen(file, name, H5P_DEFAULT), H5Oclose);
        // Traversing objects visits a multiply linked object only once. Such
        // aliases cannot safely determine which named dataset the loader reads.
        if (info->rc > 1)
            reader.content.reusable = false;
        text(reader.content.configuration, name);
        const int kind = static_cast<int>(info->type);
        append(reader.content.configuration, &kind, sizeof(kind));
        append(reader.content.configuration, &info->num_attrs, sizeof(info->num_attrs));
        check(H5Aiterate2(obj, H5_INDEX_NAME, H5_ITER_INC, nullptr, attribute, context));
        if (info->type == H5O_TYPE_DATASET) {
            H5Handle dataset(H5Dopen2(file, name, H5P_DEFAULT), H5Dclose);
            H5Handle type(H5Dget_type(dataset), H5Tclose);
            H5Handle space(H5Dget_space(dataset), H5Sclose);
            if (!supported_type(type)) {
                reader.content.reusable = false;
                return 0;
            }
            auto &bytes = is_sample(name) ? reader.content.samples : reader.content.configuration;
            encode_initialization(dataset, type, space, name, reader.content);
            const auto prefix_begin = bytes.size();
            text(bytes, name);
            const auto prefix_end =
                    encode_value(type, space, bytes, [&](hid_t memory_type, void *data) {
                        return H5Dread(
                                dataset,
                                memory_type,
                                static_cast<hid_t>(0),
                                static_cast<hid_t>(0),
                                H5P_DEFAULT,
                                data);
                    });
            // Tensor layout also constrains metadata reuse, independently of values.
            if (is_sample(name))
                append(reader.content.configuration,
                       bytes.data() + prefix_begin,
                       prefix_end - prefix_begin);
        }
        return 0;
    } catch (...) {
        reader.error = std::current_exception();
        return -1;
    }
}
uint64_t hash(const std::vector<uint8_t> &bytes) {
    uint64_t value = UINT64_C(14695981039346656037);
    for (auto byte : bytes) {
        value ^= byte;
        value *= UINT64_C(1099511628211);
    }
    return value;
}
bool equal(const Identity &lhs, const Identity &rhs, bool samples) {
    if (lhs.size() != rhs.size())
        return false;
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (!lhs[i]->reusable || !rhs[i]->reusable)
            return false;
        if (lhs[i] == rhs[i])
            continue;
        if (samples) {
            if (lhs[i]->sample_hash != rhs[i]->sample_hash || lhs[i]->samples != rhs[i]->samples)
                return false;
        } else if (
                lhs[i]->configuration_hash != rhs[i]->configuration_hash ||
                lhs[i]->configuration != rhs[i]->configuration)
            return false;
    }
    return true;
}
} // namespace
Identity ContentCache::identify(const std::vector<std::string> &files) {
    Identity identity;
    identity.reserve(files.size());
    for (const auto &file : files) {
        auto it = files_.find(file);
        auto record = it == files_.end() ? nullptr : it->second.lock();
        if (!record) {
            H5Handle input(H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
            Reader reader;
            check(H5Lvisit(
                    input,
                    H5_INDEX_NAME,
                    H5_ITER_INC,
                    [](hid_t, const char *, const H5L_info_t *info, void *context) -> herr_t {
                        // External/soft links can change independently of this file.
                        if (info->type != H5L_TYPE_HARD)
                            static_cast<Reader *>(context)->content.reusable = false;
                        return 0;
                    },
                    &reader));
            const auto status = H5Ovisit(input, H5_INDEX_NAME, H5_ITER_INC, object, &reader);
            if (reader.error)
                std::rethrow_exception(reader.error);
            check(status);
            reader.content.bfw_creation_bounds = read_bfw_creation_bounds(input);
            reader.content.pucch_creation_capacity = read_pucch_creation_capacity(input);
            encode_csirs_creation_shape(input, reader.content.initialization[static_cast<size_t>(Channel::Csirs)]);
            reader.content.sample_hash = hash(reader.content.samples);
            reader.content.configuration_hash = hash(reader.content.configuration);
            record = std::make_shared<const Content>(std::move(reader.content));
            if (retained_.size() == max_retained_files) {
                retained_.pop_front();
            }
            std::erase_if(files_, [](const auto &entry) { return entry.second.expired(); });
            files_.insert_or_assign(file, record);
            retained_.push_back(record);
        }
        if (!record->reusable)
            std::fprintf(
                    stderr,
                    "[SETUP-REPLAY] %s contains unsupported HDF5 data; using full setup\n",
                    file.c_str());
        identity.push_back(std::move(record));
    }
    return identity;
}
void ContentCache::validate_initialized_inputs(
        const std::vector<std::vector<std::string>> &patterns, const char *channel) {
    if (patterns.empty()) {
        return;
    }
    const auto initial = identify(patterns.front());
    for (size_t pattern = 1; pattern < patterns.size(); ++pattern) {
        if (!same_initialized_input(initial, identify(patterns[pattern]))) {
            throw std::runtime_error(
                    std::string(channel) + " input content changes across patterns; "
                                           "use separate benchmark runs");
        }
    }
}
bool same_samples(const Identity &lhs, const Identity &rhs) { return equal(lhs, rhs, true); }
bool same_configuration(const Identity &lhs, const Identity &rhs) { return equal(lhs, rhs, false); }
bool same_initialization(
        const Identity &lhs, const Identity &rhs, Channel channel, size_t cells_per_instance) {
    if (static_cast<size_t>(channel) >= static_cast<size_t>(Channel::Count) ||
            cells_per_instance == 0 || lhs.size() != rhs.size() ||
            lhs.size() % cells_per_instance != 0)
        return false;
    if (channel == Channel::Prach)
        return same_initialized_input(lhs, rhs);
    for (size_t index = 0; index < lhs.size(); ++index) {
        if (!lhs[index] || !rhs[index])
            return false;
        if (lhs[index] == rhs[index])
            continue;
        if (!lhs[index]->reusable || !rhs[index]->reusable ||
                lhs[index]->initialization[static_cast<size_t>(channel)] !=
                rhs[index]->initialization[static_cast<size_t>(channel)])
            return false;
    }
    const bool bfw = channel == Channel::Dlbfw || channel == Channel::Ulbfw;
    if (!bfw && channel != Channel::Pucch)
        return true;
    for (size_t first = 0; first < lhs.size(); first += cells_per_instance) {
        const auto &left_options = bfw ? lhs[first]->bfw_first_cell_initialization
                                       : lhs[first]->pucch_first_cell_initialization;
        const auto &right_options = bfw ? rhs[first]->bfw_first_cell_initialization
                                        : rhs[first]->pucch_first_cell_initialization;
        if (left_options != right_options)
            return false;
        bool unchanged = true;
        bool known = true;
        std::array<uint16_t, 2> left_bounds{}, right_bounds{};
        std::array<uint32_t, 4> left_capacity{}, right_capacity{};
        const auto add_capacity = [](auto &total, const auto &capacity) {
            for (size_t format = 0; format < total.size(); ++format) {
                if (capacity[format] > std::numeric_limits<uint16_t>::max() - total[format])
                    return false;
                total[format] += capacity[format];
            }
            return true;
        };
        for (size_t cell = first; cell < first + cells_per_instance; ++cell) {
            unchanged = unchanged && lhs[cell] == rhs[cell];
            if (bfw) {
                if (!lhs[cell]->bfw_creation_bounds || !rhs[cell]->bfw_creation_bounds) {
                    known = false;
                    continue;
                }
                for (size_t bound = 0; bound < left_bounds.size(); ++bound) {
                    left_bounds[bound] = std::max(left_bounds[bound], (*lhs[cell]->bfw_creation_bounds)[bound]);
                    right_bounds[bound] = std::max(right_bounds[bound], (*rhs[cell]->bfw_creation_bounds)[bound]);
                }
            } else {
                if (!lhs[cell]->pucch_creation_capacity || !rhs[cell]->pucch_creation_capacity) {
                    known = false;
                    continue;
                }
                if (!add_capacity(left_capacity, *lhs[cell]->pucch_creation_capacity) ||
                        !add_capacity(right_capacity, *rhs[cell]->pucch_creation_capacity))
                    return false;
            }
        }
        // Only the identical immutable records can retain creation state when
        // a group's effective capacities cannot be established completely.
        if (!known) {
            if (!unchanged)
                return false;
        } else if (bfw ? left_bounds != right_bounds : left_capacity != right_capacity) {
            return false;
        }
    }
    return true;
}
bool same_content(const Identity &lhs, const Identity &rhs) {
    return same_samples(lhs, rhs) && same_configuration(lhs, rhs);
}
bool same_initialized_input(const Identity &lhs, const Identity &rhs) {
    return lhs == rhs || same_content(lhs, rhs);
}
bool is_reusable(const Identity &identity) {
    return std::all_of(identity.begin(), identity.end(), [](const auto &record) { return record->reusable; });
}
bool BindingState::matches(
        const Identity &identity,
        const EffectiveConfiguration &configuration,
        uint64_t storage_id,
        bool sample_updates_retain_bindings) const {
    return bound_ && storage_id_ == storage_id && configuration_ == configuration &&
           (sample_updates_retain_bindings ? same_configuration(identity_, identity)
                                          : same_content(identity_, identity));
}
void BindingState::commit(
        const Identity &identity, const EffectiveConfiguration &configuration, uint64_t storage_id) {
    identity_ = identity;
    configuration_ = configuration;
    storage_id_ = storage_id;
    bound_ = true;
    ready_ = true;
    failure_ = {};
}
} // namespace setup_replay
