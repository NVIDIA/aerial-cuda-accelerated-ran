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

// Verify setup replay policies, input identity, cache ownership, and binding
// invalidation, including trial restoration and recovery after failures.
// Uses synthetic HDF5 fixtures and runs on the CPU without a GPU.

#include "setup_replay.hpp"

#include <hdf5.h>

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
void check(herr_t status) { require(status >= 0, "HDF5 fixture operation failed"); }
class Handle final {
public:
    Handle(hid_t id, herr_t (*close)(hid_t)) : id_(id), close_(close) {
        require(id >= 0, "HDF5 fixture handle failed");
    }
    ~Handle() { close_(id_); }
    Handle(const Handle &) = delete;
    Handle &operator=(const Handle &) = delete;
    operator hid_t() const { return id_; }
private:
    hid_t id_;
    herr_t (*close_)(hid_t);
};
template <class T>
void dataset(hid_t file, const char *name, hid_t type, const std::vector<T> &values) {
    const hsize_t count = values.size();
    Handle space(H5Screate_simple(1, &count, nullptr), H5Sclose);
    Handle data(H5Dcreate2(file, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
    if (!values.empty())
        check(H5Dwrite(data, type, static_cast<hid_t>(0), static_cast<hid_t>(0), H5P_DEFAULT, values.data()));
}
template <class Function> void must_throw(Function &&function, const char *message) {
    bool threw = false;
    try {
        function();
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw, message);
}
class SyntheticFailure final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
template <class Function> void must_preserve_failure(Function &&function, std::string_view message) {
    bool threw = false;
    try {
        function();
    } catch (const SyntheticFailure &error) {
        require(error.what() == message, "Failure must retain its originating diagnostic");
        threw = true;
    }
    require(threw, "Failure must retain its originating exception type");
}
class Fixtures final {
public:
    Fixtures() : root_(std::filesystem::temp_directory_path() /
            ("cubb_setup_replay_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
        require(std::filesystem::create_directory(root_), "Cannot create fixture directory");
    }
    ~Fixtures() { std::filesystem::remove_all(root_); }
    Fixtures(const Fixtures &) = delete;
    Fixtures &operator=(const Fixtures &) = delete;
    std::string tv(const std::string &name, std::vector<int> samples, int configuration = 1, bool unsupported = false) {
        const auto path = (root_ / name).string();
        Handle file(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose);
        dataset(file, "InputData", H5T_NATIVE_INT, samples);
        dataset(file, "configuration", H5T_NATIVE_INT, std::vector{configuration});
        if (unsupported) {
            Handle type(H5Tcopy(H5T_C_S1), H5Tclose);
            check(H5Tset_size(type, std::numeric_limits<size_t>::max()));
            const char *value = "synthetic unsupported content";
            dataset(file, "variable", type, std::vector{value});
        }
        return path;
    }
    /**
     * @brief Add a variable-length UTF-8 string attribute to an HDF5 fixture object.
     * @param[in] path Path to the HDF5 fixture file to modify.
     * @param[in] values String values to store in the attribute.
     * @param[in] scalar Whether to create a scalar rather than a one-dimensional attribute.
     * @param[in] name Name of the attribute to create.
     * @param[in] object_name Path to the object receiving the attribute within the file.
     */
    void string_attribute(const std::string &path, const std::vector<const char *> &values,
                          bool scalar = true, const char *name = "lls_scope", const char *object_name = "/") {
        Handle file(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
        Handle object(H5Oopen(file, object_name, H5P_DEFAULT), H5Oclose);
        Handle type(H5Tcopy(H5T_C_S1), H5Tclose);
        check(H5Tset_size(type, std::numeric_limits<size_t>::max()));
        check(H5Tset_cset(type, H5T_CSET_UTF8));
        const hsize_t count = values.size();
        Handle space(scalar ? H5Screate(H5S_SCALAR) : H5Screate_simple(1, &count, nullptr), H5Sclose);
        Handle attribute(H5Acreate2(object, name, type, space, H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
        if (!values.empty())
            check(H5Awrite(attribute, type, values.data()));
    }
    void fields(const std::string &path, const char *name,
                const std::vector<std::pair<std::string, uint16_t>> &fields, bool replace = false) {
        Handle file(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
        if (replace)
            check(H5Ldelete(file, name, H5P_DEFAULT));
        Handle type(H5Tcreate(H5T_COMPOUND, fields.size() * sizeof(uint16_t)), H5Tclose);
        std::vector<uint16_t> values;
        for (const auto &[field, value] : fields) {
            check(H5Tinsert(type, field.c_str(), values.size() * sizeof(uint16_t), H5T_NATIVE_UINT16));
            values.push_back(value);
        }
        const hsize_t count = 1;
        Handle space(H5Screate_simple(1, &count, nullptr), H5Sclose);
        Handle data(H5Dcreate2(file, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
        check(H5Dwrite(data, type, static_cast<hid_t>(0), static_cast<hid_t>(0), H5P_DEFAULT, values.data()));
    }
    void tensor(const std::string &path, const char *name, const std::vector<hsize_t> &dimensions, int value) {
        Handle file(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
        Handle space(H5Screate_simple(static_cast<int>(dimensions.size()), dimensions.data(), nullptr), H5Sclose);
        Handle data(H5Dcreate2(file, name, H5T_NATIVE_INT, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
        std::vector<int> values(static_cast<size_t>(H5Sget_simple_extent_npoints(space)), value);
        check(H5Dwrite(data, H5T_NATIVE_INT, static_cast<hid_t>(0), static_cast<hid_t>(0), H5P_DEFAULT, values.data()));
    }
    template <class T>
    void replace_pucch_count(const std::string &path, const char *field,
                            hid_t member_type, T value) {
        // Preserve the other required count fields so type/range regressions
        // cannot pass merely because an unrelated field is missing.
        struct Counts final { T replacement; uint16_t other[3]; };
        Handle file(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
        Handle type(H5Tcreate(H5T_COMPOUND, sizeof(Counts)), H5Tclose);
        check(H5Tinsert(type, field, offsetof(Counts, replacement), member_type));
        size_t index = 0;
        for (const auto *name : {"nF0Ucis", "nF1Ucis", "nF2Ucis", "nF3Ucis"}) {
            if (std::string_view(name) != field) {
                check(H5Tinsert(type, name, offsetof(Counts, other) + index * sizeof(uint16_t), H5T_NATIVE_UINT16));
                ++index;
            }
        }
        Counts counts{};
        {
            Handle original(H5Dopen2(file, "cellGrpDynPrm", H5P_DEFAULT), H5Dclose);
            check(H5Dread(original, type, static_cast<hid_t>(0), static_cast<hid_t>(0), H5P_DEFAULT, &counts));
        }
        counts.replacement = value;
        check(H5Ldelete(file, "cellGrpDynPrm", H5P_DEFAULT));
        dataset(file, "cellGrpDynPrm", type, std::vector{counts});
    }
    struct Uci final { uint16_t startPrb; uint16_t BWPStart; uint16_t startSym; };
    std::string pucch(const std::string &name, uint16_t second_prb, uint16_t bwp_start, uint16_t n2, uint16_t n3) {
        const auto path = tv(name, {1});
        fields(path, "cellStatPrm", {{"phyCellId", 1}, {"nRxAnt", 4}, {"listLength", 8}});
        fields(path, "cellGrpDynPrm", {{"nF0Ucis", 2}, {"nF1Ucis", 0}, {"nF2Ucis", n2}, {"nF3Ucis", n3}});
        Handle file(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
        Handle type(H5Tcreate(H5T_COMPOUND, sizeof(Uci)), H5Tclose);
        check(H5Tinsert(type, "startPrb", offsetof(Uci, startPrb), H5T_NATIVE_UINT16));
        check(H5Tinsert(type, "BWPStart", offsetof(Uci, BWPStart), H5T_NATIVE_UINT16));
        check(H5Tinsert(type, "startSym", offsetof(Uci, startSym), H5T_NATIVE_UINT16));
        dataset(file, "F0UciPrms", type, std::vector{Uci{0, 0, 1}, Uci{second_prb, bwp_start, 1}});
        return path;
    }
    struct PucchCell final {
        uint16_t phy_cell_id = 1;
        uint16_t list_length = 8;
        std::vector<Uci> f0;
        std::vector<Uci> f1;
        uint16_t n2{};
        uint16_t n3{};
    };
    std::string grouped_pucch(const std::string &name, const PucchCell &cell, bool unsupported = false) {
        const auto path = tv(name, {1}, 1, unsupported);
        fields(path, "cellStatPrm", {{"phyCellId", cell.phy_cell_id}, {"nRxAnt", 4}, {"nTxAnt", 4},
                {"nPrbUlBwp", 24}, {"nPrbDlBwp", 24}, {"mu", 1}, {"listLength", cell.list_length}});
        require(cell.f0.size() <= std::numeric_limits<uint16_t>::max() &&
                cell.f1.size() <= std::numeric_limits<uint16_t>::max(), "Invalid synthetic PUCCH UCI count");
        fields(path, "cellGrpDynPrm", {{"nF0Ucis", static_cast<uint16_t>(cell.f0.size())},
                {"nF1Ucis", static_cast<uint16_t>(cell.f1.size())}, {"nF2Ucis", cell.n2}, {"nF3Ucis", cell.n3}});
        Handle file(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
        Handle type(H5Tcreate(H5T_COMPOUND, sizeof(Uci)), H5Tclose);
        check(H5Tinsert(type, "startPrb", offsetof(Uci, startPrb), H5T_NATIVE_UINT16));
        check(H5Tinsert(type, "BWPStart", offsetof(Uci, BWPStart), H5T_NATIVE_UINT16));
        check(H5Tinsert(type, "startSym", offsetof(Uci, startSym), H5T_NATIVE_UINT16));
        dataset(file, "F0UciPrms", type, cell.f0);
        dataset(file, "F1UciPrms", type, cell.f1);
        return path;
    }
    void unsupported(const std::string &path) {
        Handle file(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
        Handle type(H5Tcopy(H5T_C_S1), H5Tclose);
        check(H5Tset_size(type, std::numeric_limits<size_t>::max()));
        const char *value = "synthetic unsupported content";
        dataset(file, "variable", type, std::vector{value});
    }
    struct Group final { uint16_t nRxAnt; uint16_t nPrbGrp; };
    std::string bfw(const std::string &name, float lambda, float beta, uint8_t normalization,
                    uint16_t count, const std::vector<Group> &groups) {
        const auto path = (root_ / name).string();
        Handle file(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose);
        struct Parameters final { float lambda; float beta; uint8_t normalization; };
        Handle parameters(H5Tcreate(H5T_COMPOUND, sizeof(Parameters)), H5Tclose);
        check(H5Tinsert(parameters, "lambda", offsetof(Parameters, lambda), H5T_NATIVE_FLOAT));
        check(H5Tinsert(parameters, "beta", offsetof(Parameters, beta), H5T_NATIVE_FLOAT));
        check(H5Tinsert(parameters, "bfwPowerNormAlg_selector", offsetof(Parameters, normalization), H5T_NATIVE_UINT8));
        dataset(file, "bfwStatParms", parameters, std::vector{Parameters{lambda, beta, normalization}});
        Handle sizes(H5Tcreate(H5T_COMPOUND, sizeof(uint16_t)), H5Tclose);
        check(H5Tinsert(sizes, "nUeGrps", 0, H5T_NATIVE_UINT16));
        dataset(file, "sizes", sizes, std::vector{count});
        Handle group_type(H5Tcreate(H5T_COMPOUND, sizeof(Group)), H5Tclose);
        check(H5Tinsert(group_type, "nRxAnt", offsetof(Group, nRxAnt), H5T_NATIVE_UINT16));
        check(H5Tinsert(group_type, "nPrbGrp", offsetof(Group, nPrbGrp), H5T_NATIVE_UINT16));
        dataset(file, "cuphyBfwUeGrpPrm", group_type, groups);
        return path;
    }
private:
    std::filesystem::path root_;
};

/**
 * @brief Verify setup-replay identity and reuse for variable-length string attributes.
 * @param[in] fixtures Fixture factory used to create the test-vector files.
 */
void test_string_attributes(Fixtures &fixtures) {
    using namespace setup_replay;
    ContentCache cache;
    int index = 0;
    const auto identify = [&](const std::vector<const char *> &values, bool scalar = true,
                              const char *name = "lls_scope", const char *object_name = "/") {
        const auto path = fixtures.tv("string_attribute_" + std::to_string(index++) + ".h5", {1, 2});
        fixtures.string_attribute(path, values, scalar, name, object_name);
        return cache.identify({path});
    };
    const auto initial = identify({"tc8793_complete"});
    require(is_reusable(initial), "Variable-length string metadata must permit setup reuse");
    require(same_content(initial, identify({"tc8793_complete"})),
            "Equal strings must compare by contents independently of allocated addresses");
    const auto changed = identify({"tc8793_changed"});
    require(same_samples(initial, changed) && !same_configuration(initial, changed),
            "Changed string metadata must invalidate configuration reuse");
    require(!same_configuration(initial, identify({"tc8793_complete"}, false)),
            "Attribute rank must participate in string metadata identity");
    require(!same_configuration(identify({"ab", "c"}, false), identify({"a", "bc"}, false)),
            "String array identity must preserve element boundaries");
    const auto empty = identify({""});
    require(is_reusable(empty) && same_content(empty, identify({""})),
            "Empty string metadata must be reusable");
    const auto empty_array = identify({}, false);
    require(is_reusable(empty_array) && same_content(empty_array, identify({}, false)),
            "Empty string arrays must be reusable");
    require(!same_configuration(empty, empty_array),
            "An empty string must differ from an empty array");
    for (const auto *object_name : {"/", "InputData"}) {
        const auto metadata = identify({"metadata \xCE\xBC"}, true, "producer_note", object_name);
        require(is_reusable(metadata) &&
                    same_content(metadata, identify({"metadata \xCE\xBC"}, true, "producer_note", object_name)),
                "UTF-8 string attributes must be reusable on groups and datasets regardless of attribute name");
        require(!same_configuration(metadata, identify({"changed"}, true, "producer_note", object_name)),
                "Changes to arbitrary TV metadata must invalidate configuration reuse");
    }
}

void test_content(Fixtures &fixtures) {
    using namespace setup_replay;
    ContentCache cache;
    const auto a_file = fixtures.tv("content_a.h5", {1, 2});
    const auto a = cache.identify({a_file});
    const auto copy = cache.identify({fixtures.tv("content_copy.h5", {1, 2})});
    const auto sample = cache.identify({fixtures.tv("content_samples.h5", {3, 4})});
    const auto configuration = cache.identify({fixtures.tv("content_configuration.h5", {1, 2}, 2)});
    const auto shape = cache.identify({fixtures.tv("content_shape.h5", {1, 2, 3})});
    require(same_content(a, copy), "Equal decoded files should match independently of names");
    require(same_configuration(a, sample) && !same_samples(a, sample), "Sample-only change should preserve configuration");
    require(same_samples(a, configuration) && !same_configuration(a, configuration), "Configuration change should preserve samples");
    require(!same_configuration(a, shape), "Sample layout must participate in configuration");
    require(!same_content({a.front(), sample.front()}, {sample.front(), a.front()}), "Cell order must participate in identity");
    const auto unknown_file = fixtures.tv("unknown_a.h5", {1}, 1, true);
    const auto unknown = cache.identify({unknown_file});
    const auto unknown_copy = cache.identify({fixtures.tv("unknown_b.h5", {1}, 1, true)});
    require(!is_reusable(unknown) && !same_content(unknown, unknown), "Unsupported content must always take dynamic setup");
    require(same_initialization(unknown, cache.identify({unknown_file}), Channel::Pusch), "Same immutable unsupported record may retain creation state");
    require(!same_initialization(unknown, unknown_copy, Channel::Pusch), "Different unsupported files cannot establish creation compatibility");
    cache.validate_initialized_inputs({{unknown_file}, {unknown_file}}, "synthetic");
    must_throw([&] { cache.validate_initialized_inputs({{unknown_file}, {fixtures.tv("unknown_c.h5", {1}, 1, true)}}, "synthetic"); },
               "Unknown creation compatibility must reject distinct files");
    // Equal hashes alone never establish equality.
    auto collision_a = std::make_shared<Content>();
    auto collision_b = std::make_shared<Content>();
    collision_a->samples = {1};
    collision_b->samples = {2};
    require(!same_samples({collision_a}, {collision_b}), "Sample equality must confirm exact bytes");
    // Weak content lookup must find a record retained by a live identity after FIFO eviction.
    for (int index = 0; index < 65; ++index)
        (void)cache.identify({fixtures.tv("eviction_" + std::to_string(index) + ".h5", {index})});
    require(cache.identify({a_file}).front() == a.front(), "Live identities must survive content-cache eviction");
}

void test_bfw(Fixtures &fixtures) {
    using namespace setup_replay;
    ContentCache cache;
    const auto identify = [&](const std::string &file) { return cache.identify({file}); };
    const auto a = identify(fixtures.bfw("bfw_a.h5", 1.0F, 2.0F, 0, 2, {{16, 4}, {32, 8}}));
    require(!same_initialization(a, identify(fixtures.bfw("bfw_lambda.h5", 3.0F, 2.0F, 0, 2, {{16, 4}, {32, 8}})), Channel::Dlbfw), "BFW lambda changes require rejection");
    require(!same_initialization(a, identify(fixtures.bfw("bfw_beta.h5", 1.0F, 3.0F, 0, 2, {{16, 4}, {32, 8}})), Channel::Dlbfw), "BFW beta changes require rejection");
    require(!same_initialization(a, identify(fixtures.bfw("bfw_norm.h5", 1.0F, 2.0F, 1, 2, {{16, 4}, {32, 8}})), Channel::Dlbfw), "BFW normalization changes require rejection");
    require(!same_initialization(a, identify(fixtures.bfw("bfw_antennas.h5", 1.0F, 2.0F, 0, 2, {{16, 4}, {64, 8}})), Channel::Dlbfw), "BFW creation antenna bounds must match");
    require(!same_initialization(a, identify(fixtures.bfw("bfw_prbs.h5", 1.0F, 2.0F, 0, 2, {{16, 4}, {32, 16}})), Channel::Dlbfw), "BFW creation PRB bounds must match");
    require(!same_initialization(a, identify(fixtures.bfw("bfw_count.h5", 1.0F, 2.0F, 0, 1, {{16, 4}, {32, 8}})), Channel::Dlbfw), "BFW creation bounds must honor sizes.nUeGrps");
    require(same_initialization(a, identify(fixtures.bfw("bfw_within_bounds.h5", 1.0F, 2.0F, 0, 2, {{8, 2}, {32, 8}})), Channel::Dlbfw), "Within-capacity BFW scheduling may change");
    require(!same_initialization(a, identify(fixtures.bfw("ulbfw_lambda.h5", 3.0F, 2.0F, 0, 2, {{16, 4}, {32, 8}})), Channel::Ulbfw),
            "ULBFW must enforce the same creation parameters as DLBFW");
    must_throw([&] { (void)identify(fixtures.bfw("bfw_invalid_count.h5", 1.0F, 2.0F, 0, 3, {{16, 4}})); }, "BFW creation cannot read outside UE-group storage");
}

void test_grouped_bfw_creation(Fixtures &fixtures) {
    using namespace setup_replay;
    ContentCache cache;
    const auto a0 = fixtures.bfw("bfw_group_a0.h5", 1.0F, 2.0F, 0, 1, {{32, 8}});
    const auto a1 = fixtures.bfw("bfw_group_a1.h5", 1.0F, 2.0F, 0, 1, {{64, 4}});
    const auto b0 = fixtures.bfw("bfw_group_b0.h5", 1.0F, 2.0F, 0, 1, {{64, 4}});
    const auto b1 = fixtures.bfw("bfw_group_b1.h5", 1.0F, 2.0F, 0, 1, {{32, 8}});
    const auto initial = cache.identify({a0, a1});
    const auto redistributed = cache.identify({b0, b1});
    const auto larger_antennas = cache.identify({a0,
            fixtures.bfw("bfw_group_larger_antennas.h5", 1.0F, 2.0F, 0, 1, {{128, 4}})});
    const auto larger_prbs = cache.identify({a0,
            fixtures.bfw("bfw_group_larger_prbs.h5", 1.0F, 2.0F, 0, 1, {{64, 16}})});
    const auto changed_first = cache.identify({
            fixtures.bfw("bfw_group_first_options.h5", 3.0F, 2.0F, 0, 1, {{32, 8}}), a1});
    const auto ignored_later = cache.identify({a0,
            fixtures.bfw("bfw_group_later_options.h5", 9.0F, 11.0F, 1, 1, {{64, 4}})});
    const auto low = fixtures.bfw("bfw_group_low.h5", 1.0F, 2.0F, 0, 1, {{32, 4}});
    const auto high = fixtures.bfw("bfw_group_high.h5", 1.0F, 2.0F, 0, 1, {{64, 8}});
    const auto separate_instances = cache.identify({low, high, low, low});
    const auto moved_between_instances = cache.identify({low, low, high, low});
    const auto first_options_per_instance = cache.identify({a0, a1, a0, a1});
    const auto changed_second_instance = Identity{initial[0], initial[1], changed_first[0], initial[1]};
    const auto unsupported_a = fixtures.bfw("bfw_group_unknown_a.h5", 1.0F, 2.0F, 0, 1, {{64, 4}});
    const auto unsupported_b = fixtures.bfw("bfw_group_unknown_b.h5", 1.0F, 2.0F, 0, 1, {{64, 4}});
    fixtures.unsupported(unsupported_a);
    fixtures.unsupported(unsupported_b);
    const auto unknown = cache.identify({a0, unsupported_a});
    const auto different_unknown = cache.identify({a0, unsupported_b});
    for (const auto channel : {Channel::Dlbfw, Channel::Ulbfw}) {
        require(same_initialization(initial, redistributed, channel, 2),
                "BFW antenna/PRB maxima may move between cells in the same pipeline group");
        require(!same_initialization(initial, redistributed, channel),
                "The same BFW redistribution is incompatible with separate single-cell pipelines");
        require(!same_initialization(initial, larger_antennas, channel, 2),
                "Changed BFW group antenna capacity must reject replay");
        require(!same_initialization(initial, larger_prbs, channel, 2),
                "Changed BFW group PRB capacity must reject replay");
        require(!same_initialization(initial, changed_first, channel, 2),
                "BFW fixed options must match the first cell of the pipeline group");
        require(same_initialization(initial, ignored_later, channel, 2),
                "BFW creation does not consume later cells' fixed options");
        require(same_initialization(separate_instances, moved_between_instances, channel, 4),
                "The BFW boundary fixture preserves whole-pattern maxima");
        require(!same_initialization(separate_instances, moved_between_instances, channel, 2),
                "Whole-pattern BFW maxima cannot hide a capacity change in an independent instance");
        require(!same_initialization(first_options_per_instance, changed_second_instance, channel, 2),
                "Each BFW instance must validate its own first-cell options");
        require(!same_initialization(initial, initial, channel, 0),
                "Zero cells per BFW pipeline group is invalid");
        require(!same_initialization(Identity{initial[0], initial[1], initial[0]},
                    Identity{initial[0], initial[1], initial[0]}, channel, 2),
                "A partial BFW pipeline group cannot establish creation compatibility");
        require(same_initialization(unknown, unknown, channel, 2),
                "The same immutable unsupported BFW records may retain creation state");
        require(!same_initialization(unknown, different_unknown, channel, 2),
                "Different unsupported BFW records cannot establish grouped creation compatibility");
    }
    must_throw([&] {
        (void)cache.identify({fixtures.bfw("bfw_group_invalid_antennas.h5", 1.0F, 2.0F, 0, 1, {{256, 4}})});
    }, "Grouped BFW admission must reject out-of-range antenna counts");
}

void test_grouped_pucch_creation(Fixtures &fixtures) {
    using namespace setup_replay;
    ContentCache cache;
    // Cell 0 has one F0 group despite two UCI records. Equal locations in
    // different cells remain distinct groups in the receiver's capacity contract.
    const Fixtures::PucchCell first{11, 8, {{0, 0, 1}, {0, 0, 1}},
            {{0, 0, 3}, {1, 0, 3}}, 1, 3};
    const Fixtures::PucchCell second{22, 8, {{0, 0, 1}, {1, 0, 1}},
            {{0, 0, 3}}, 3, 1};
    const auto identify_pair = [&](const std::string &name,
                                   const Fixtures::PucchCell &a, const Fixtures::PucchCell &b) {
        return cache.identify({fixtures.grouped_pucch(name + "_0.h5", a),
                               fixtures.grouped_pucch(name + "_1.h5", b)});
    };
    const auto initial = identify_pair("pucch_group_initial", first, second);
    for (int format = 0; format < 4; ++format) {
        auto a = first;
        auto b = second;
        switch (format) {
        case 0: std::swap(a.f0, b.f0); break;
        case 1: std::swap(a.f1, b.f1); break;
        case 2: std::swap(a.n2, b.n2); break;
        case 3: std::swap(a.n3, b.n3); break;
        default: throw std::logic_error("Invalid synthetic PUCCH format");
        }
        const auto redistributed = identify_pair("pucch_group_redistributed_" + std::to_string(format), a, b);
        require(same_initialization(initial, redistributed, Channel::Pucch, 2),
                "PUCCH F0/F1/F2/F3 capacity may move between cells in one pipeline group");
        require(!same_initialization(initial, redistributed, Channel::Pucch),
                "PUCCH redistribution cannot change capacities of separate single-cell pipelines");
        switch (format) {
        case 0: a.f0.push_back({2, 0, 1}); break;
        case 1: a.f1.push_back({2, 0, 3}); break;
        case 2: ++a.n2; break;
        case 3: ++a.n3; break;
        default: throw std::logic_error("Invalid synthetic PUCCH format");
        }
        require(!same_initialization(initial,
                    identify_pair("pucch_group_grown_" + std::to_string(format), a, b), Channel::Pucch, 2),
                "Changed PUCCH group capacity must reject replay for every supported UCI format");
    }
    auto changed = first;
    changed.list_length = 16;
    const auto changed_first = identify_pair("pucch_group_first_options", changed, second);
    require(!same_initialization(initial, changed_first, Channel::Pucch, 2),
            "PUCCH decoder list length must match the first cell of each pipeline group");
    changed = second;
    changed.list_length = 16;
    require(same_initialization(initial, identify_pair("pucch_group_later_options", first, changed), Channel::Pucch, 2),
            "PUCCH creation does not consume a later cell's decoder list length");
    auto swapped_first = first;
    auto swapped_second = second;
    std::swap(swapped_first.phy_cell_id, swapped_second.phy_cell_id);
    require(!same_initialization(initial, identify_pair("pucch_group_static_order", swapped_first, swapped_second), Channel::Pucch, 2),
            "PUCCH static cell parameters must remain in their initialized order");
    const auto two_instances = Identity{initial[0], initial[1], initial[0], initial[1]};
    const auto second_options_changed = Identity{initial[0], initial[1], changed_first[0], initial[1]};
    require(!same_initialization(two_instances, second_options_changed, Channel::Pucch, 2),
            "Each PUCCH instance must validate its own first-cell decoder options");
    auto low_first = first;
    auto low_second = second;
    low_first.n2 = 1;
    low_second.n2 = 1;
    const auto low_group = identify_pair("pucch_group_low", low_first, low_second);
    const auto separate_instances = Identity{initial[0], initial[1], low_group[0], low_group[1]};
    const auto moved_between_instances = Identity{low_group[0], low_group[1], initial[0], initial[1]};
    require(same_initialization(separate_instances, moved_between_instances, Channel::Pucch, 4),
            "The PUCCH boundary fixture preserves whole-pattern totals and ordered cell parameters");
    require(!same_initialization(separate_instances, moved_between_instances, Channel::Pucch, 2),
            "Whole-pattern PUCCH totals cannot hide capacity changes in different slot/lane instances");
    require(!same_initialization(initial, initial, Channel::Pucch, 0),
            "Zero cells per PUCCH pipeline group is invalid");
    require(!same_initialization(Identity{initial[0], initial[1], initial[0]},
                Identity{initial[0], initial[1], initial[0]}, Channel::Pucch, 2),
            "A partial PUCCH pipeline group cannot establish creation compatibility");
    const auto unknown_a = fixtures.grouped_pucch("pucch_group_unknown_a.h5", second, true);
    const auto unknown_b = fixtures.grouped_pucch("pucch_group_unknown_b.h5", second, true);
    const auto unknown = Identity{initial[0], cache.identify({unknown_a})[0]};
    const auto different_unknown = Identity{initial[0], cache.identify({unknown_b})[0]};
    require(same_initialization(unknown, unknown, Channel::Pucch, 2),
            "The same immutable unsupported PUCCH record may retain grouped creation state");
    require(!same_initialization(unknown, different_unknown, Channel::Pucch, 2),
            "Different unsupported PUCCH records cannot establish grouped creation compatibility");
    const auto malformed = fixtures.grouped_pucch("pucch_group_invalid_uci_count.h5", first);
    fixtures.fields(malformed, "cellGrpDynPrm", {{"nF0Ucis", 3}, {"nF1Ucis", 0}, {"nF2Ucis", 0}, {"nF3Ucis", 0}}, true);
    must_throw([&] { (void)cache.identify({malformed}); },
            "PUCCH creation capacity cannot read beyond UCI storage");
    for (size_t missing = 0; missing < 4; ++missing) {
        const auto path = fixtures.grouped_pucch("pucch_group_missing_count_" + std::to_string(missing) + ".h5", first);
        auto counts = std::vector<std::pair<std::string, uint16_t>>{
                {"nF0Ucis", 2}, {"nF1Ucis", 2}, {"nF2Ucis", 1}, {"nF3Ucis", 3}};
        counts.erase(counts.begin() + static_cast<std::ptrdiff_t>(missing));
        fixtures.fields(path, "cellGrpDynPrm", counts, true);
        must_throw([&] { (void)cache.identify({path}); },
                "Missing PUCCH count fields must reject incomplete creation data");
    }
    const auto empty = cache.identify({fixtures.grouped_pucch("pucch_group_zero_counts.h5", {})});
    require(same_initialization(empty, empty, Channel::Pucch),
            "Explicit zero PUCCH counts must remain valid creation data");
    for (const int invalid : {-1, 65536}) {
        const auto path = fixtures.grouped_pucch("pucch_group_invalid_count_" + std::to_string(invalid) + ".h5", first);
        fixtures.replace_pucch_count(path, "nF2Ucis", H5T_NATIVE_INT, invalid);
        must_throw([&] { (void)cache.identify({path}); },
                "Negative or oversized PUCCH counts must reject before narrowing to uint16_t");
    }
    const auto noninteger = fixtures.grouped_pucch("pucch_group_noninteger_count.h5", first);
    fixtures.replace_pucch_count(noninteger, "nF2Ucis", H5T_NATIVE_FLOAT, 1.5F);
    must_throw([&] { (void)cache.identify({noninteger}); },
            "Noninteger PUCCH counts cannot establish creation compatibility");
    for (int format = 0; format < 4; ++format) {
        Fixtures::PucchCell maximum;
        Fixtures::PucchCell additional;
        if (format < 2) {
            auto &groups = format == 0 ? maximum.f0 : maximum.f1;
            for (uint32_t prb = 0; prb < std::numeric_limits<uint16_t>::max(); ++prb)
                groups.push_back({static_cast<uint16_t>(prb), 0, 1});
            (format == 0 ? additional.f0 : additional.f1).push_back({0, 0, 1});
        } else if (format == 2) {
            maximum.n2 = std::numeric_limits<uint16_t>::max();
            additional.n2 = 1;
        } else {
            maximum.n3 = std::numeric_limits<uint16_t>::max();
            additional.n3 = 1;
        }
        const auto overflow = identify_pair("pucch_group_overflow_" + std::to_string(format), maximum, additional);
        require(!same_initialization(overflow, overflow, Channel::Pucch, 2),
                "PUCCH group capacity overflow must reject admission even for identical immutable records");
    }
}

void test_channel_creation(Fixtures &fixtures) {
    using namespace setup_replay;
    ContentCache cache;
    const auto with_fields = [&](const char *file, const char *name,
                                 const std::vector<std::pair<std::string, uint16_t>> &fields) {
        const auto path = fixtures.tv(file, {1});
        fixtures.fields(path, name, fields);
        return cache.identify({path});
    };
    const auto gnb = with_fields("gnb_a.h5", "gnb_pars", {{"nRx", 4}, {"numTb", 1}, {"slotNumber", 0}});
    const auto scheduled = with_fields("gnb_scheduled.h5", "gnb_pars", {{"nRx", 4}, {"numTb", 2}, {"slotNumber", 1}});
    const auto antennas = with_fields("gnb_antennas.h5", "gnb_pars", {{"nRx", 8}, {"numTb", 1}, {"slotNumber", 0}});
    require(same_initialization(gnb, scheduled, Channel::Pusch), "PUSCH scheduling changes must remain supported");
    require(!same_initialization(gnb, antennas, Channel::Pusch), "PUSCH creation antennas must match");
    const auto pdsch = with_fields("pdsch_a.h5", "cellStat_pars", {{"nTxAnt", 4}, {"nPrbDlBwp", 24}});
    const auto pdsch_antennas = with_fields("pdsch_antennas.h5", "cellStat_pars", {{"nTxAnt", 8}, {"nPrbDlBwp", 24}});
    require(!same_initialization(pdsch, pdsch_antennas, Channel::Pdsch), "PDSCH static cell parameters must match");
    const auto srs = with_fields("srs_a.h5", "srsCellParams", {{"nRxAnt", 4}, {"chEstAlgoIdx", 0}, {"nSrsUes", 1}});
    const auto srs_scheduled = with_fields("srs_scheduled.h5", "srsCellParams", {{"nRxAnt", 4}, {"chEstAlgoIdx", 0}, {"nSrsUes", 2}});
    const auto srs_antennas = with_fields("srs_antennas.h5", "srsCellParams", {{"nRxAnt", 8}, {"chEstAlgoIdx", 0}, {"nSrsUes", 1}});
    const auto srs_algorithm = with_fields("srs_algorithm.h5", "srsCellParams", {{"nRxAnt", 4}, {"chEstAlgoIdx", 1}, {"nSrsUes", 1}});
    require(same_initialization(srs, srs_scheduled, Channel::Srs), "SRS UE scheduling must remain dynamic");
    require(!same_initialization(srs, srs_antennas, Channel::Srs), "SRS creation antennas must match");
    require(!same_initialization(srs, srs_algorithm, Channel::Srs), "SRS creation algorithm must match");
    // These families were omitted by the old StatPrm/ShiftSeq/rkhs name predicates.
    for (const auto &[name, channel] : std::vector<std::pair<const char *, Channel>>{
            {"zpSecondStageFourierPerm0", Channel::Pusch}, {"zpSecondStageTwiddleFactors0", Channel::Pusch},
            {"focc_table", Channel::Srs}, {"W_comb2_nPorts8_wide", Channel::Srs},
            {"W_comb4_nPorts12_narrow", Channel::Srs}, {"debiasPrms", Channel::Srs},
            {"srsRkhsPrms", Channel::Srs}, {"srsRkhs_eigenVecs_grid0", Channel::Srs},
            {"srsRkhs_secondStageTwiddleFactors_grid2", Channel::Srs}}) {
        const auto a = fixtures.tv(std::string(name) + "_a.h5", {1});
        const auto b = fixtures.tv(std::string(name) + "_b.h5", {1});
        fixtures.tensor(a, name, {1}, 1);
        fixtures.tensor(b, name, {1}, 2);
        require(!same_initialization(cache.identify({a}), cache.identify({b}), channel),
                "Changed creation filter/table values must reject replay");
    }
    const auto tensor = [&](const char *file, const char *name, std::vector<hsize_t> shape, int value) {
        const auto path = fixtures.tv(file, {1});
        fixtures.tensor(path, name, shape, value);
        return cache.identify({path});
    };
    const auto csirs = tensor("csirs_a.h5", "X_tf_fp16", {2, 14, 24}, 1);
    const auto csirs_samples = tensor("csirs_samples.h5", "X_tf", {2, 14, 24}, 2);
    require(same_initialization(csirs, csirs_samples, Channel::Csirs), "CSI-RS creation uses effective shape, not values or tensor storage name");
    require(!same_initialization(csirs, tensor("csirs_antennas.h5", "X_tf_fp16", {4, 14, 24}, 1), Channel::Csirs),
            "CSI-RS transmit antennas must match cuPHY-reversed dimensions");
    require(!same_initialization(csirs, tensor("csirs_bandwidth.h5", "X_tf_fp16", {2, 14, 48}, 1), Channel::Csirs),
            "CSI-RS creation bandwidth must match");
    const auto pucch = cache.identify({fixtures.pucch("pucch_a.h5", 1, 0, 2, 3)});
    require(same_initialization(pucch, cache.identify({fixtures.pucch("pucch_moved.h5", 2, 1, 2, 3)}), Channel::Pucch),
            "PUCCH scheduling positions may change within the same group capacities");
    require(!same_initialization(pucch, cache.identify({fixtures.pucch("pucch_group.h5", 0, 0, 2, 3)}), Channel::Pucch),
            "PUCCH F0 distinct-group creation capacity must match");
    require(!same_initialization(pucch, cache.identify({fixtures.pucch("pucch_f2.h5", 1, 0, 4, 3)}), Channel::Pucch),
            "PUCCH F2 creation capacity must match");
    require(!same_initialization(pucch, cache.identify({fixtures.pucch("pucch_f3.h5", 1, 0, 2, 4)}), Channel::Pucch),
            "PUCCH F3 creation capacity must match");
    require(same_initialization(gnb, antennas, Channel::Pdcch) && same_initialization(srs, srs_algorithm, Channel::Ssb),
            "PDCCH/SSB creation must not freeze unrelated TV metadata");
    require(!same_initialization(gnb, scheduled, Channel::Prach), "PRACH must retain its complete creation-time input");
}

void test_binding_and_failures(Fixtures &fixtures) {
    using namespace setup_replay;
    ContentCache content;
    const auto a = content.identify({fixtures.tv("binding_a.h5", {1, 2})});
    const auto b = content.identify({fixtures.tv("binding_b.h5", {1, 2}, 2)});
    const auto sample = content.identify({fixtures.tv("binding_samples.h5", {3, 4})});
    DatasetCache<std::vector<int>> cache;
    std::vector<int> storage;
    EffectiveConfiguration contract;
    contract.ordered_cells = {0, 1};
    BindingState bindings;
    require(!cache.activate(a, storage), "First materialization must miss");
    storage = {10, 20};
    cache.mark_materialized();
    const auto a_storage = cache.storage_id();
    const auto a_address = storage.data();
    bindings.commit(a, contract, a_storage);
    require(bindings.ready() && bindings.matches(a, contract, a_storage), "Successful preparation must publish binding");
    require(!cache.activate(b, storage), "Different configuration must own separate mutable storage");
    storage = {30, 40};
    cache.mark_materialized();
    bindings.commit(b, contract, cache.storage_id());
    require(cache.activate(a, storage) && cache.storage_id() == a_storage && storage.data() == a_address,
            "A/B/A must retain A's original self-contained storage");
    require(!bindings.matches(a, contract, cache.storage_id()), "Cached A after B must rebind pipeline");
    bindings.commit(a, contract, a_storage);
    require(cache.activate_configuration(sample, storage) && cache.storage_id() == a_storage,
            "Sample-only activation may retain address and layout");
    require(!bindings.matches(sample, contract, a_storage) && bindings.matches(sample, contract, a_storage, true),
            "Sample-only binding reuse requires explicit channel support");
    auto changed = contract;
    changed.processing_overrides = {1};
    require(!bindings.matches(a, changed, a_storage), "Changed effective overrides must force setup");
    changed = contract;
    changed.instances = 2;
    require(!bindings.matches(a, changed, a_storage), "Changed instance shape must force setup");
    changed = contract;
    changed.streams = 2;
    require(!bindings.matches(a, changed, a_storage), "Changed stream shape must force setup");
    changed = contract;
    changed.reference = true;
    require(!bindings.matches(a, changed, a_storage), "Changed reference mode must force setup");
    changed = contract;
    changed.ordered_cells = {1, 0};
    require(!bindings.matches(a, changed, a_storage), "Changed ordered cells must force setup");
    changed = contract;
    changed.layout = {1};
    require(!bindings.matches(a, changed, a_storage), "Changed effective layout must force setup");
    // Failure after activation never publishes executable readiness or retained storage.
    bindings.begin_preparation();
    require(!bindings.ready(), "In-progress and failed preparation must prohibit execution");
    bindings.invalidate();
    cache.clear();
    storage.clear();
    require(!cache.activate(a, storage), "First failed materialization must miss");
    storage = {99};
    const auto failed_storage = cache.storage_id();
    require(!cache.is_active(a), "An incomplete load cannot be active materialized content");
    require(!cache.activate(a, storage) && storage.empty() && cache.storage_id() != failed_storage,
            "Retry must discard partial materialization and load again");
    require(!bindings.ready() && !bindings.matches(a, contract, failed_storage), "Failed preparation cannot retain a successful binding");
    cache.mark_materialized();
    bindings.commit(a, contract, cache.storage_id());
    require(bindings.ready(), "Successful retry must restore executable readiness");
}

void test_lifetime_and_policy(Fixtures &fixtures) {
    using namespace setup_replay;
    ContentCache content;
    SampleCache<int> samples;
    DatasetCache<std::vector<std::shared_ptr<int>>> datasets;
    std::vector<std::shared_ptr<int>> storage;
    const auto identity = content.identify({fixtures.tv("lifetime_first.h5", {1})});
    int sample_loads = 0;
    must_preserve_failure([&] {
        (void)samples.get(identity, [&]() -> std::shared_ptr<const int> {
            ++sample_loads;
            throw SyntheticFailure("Synthetic sample load failure");
        });
    }, "Synthetic sample load failure");
    auto owner = samples.get(identity, [] { return std::make_shared<const int>(7); });
    require(sample_loads == 1 && *owner == 7, "Sample load retry must not use a failed cache entry");
    std::weak_ptr<const int> sample_lifetime = owner;
    require(samples.get(identity, [] { throw std::runtime_error("Unexpected reload"); return std::shared_ptr<const int>{}; }) == owner,
            "A cache hit must avoid the sample loader");
    require(!datasets.activate(identity, storage), "First owner must materialize");
    storage.push_back(std::make_shared<int>(9));
    datasets.mark_materialized();
    std::weak_ptr<int> dataset_lifetime = storage.front();
    for (int index = 0; index < 8; ++index) {
        const auto next = content.identify({fixtures.tv("lifetime_" + std::to_string(index) + ".h5", {index + 10})});
        (void)samples.get(next, [index] { return std::make_shared<const int>(index); });
        require(!datasets.activate(next, storage), "Different inputs must materialize independently");
        storage.push_back(std::make_shared<int>(index));
        datasets.mark_materialized();
    }
    require(dataset_lifetime.expired(), "Dataset eviction must release inactive owners");
    require(!sample_lifetime.expired(), "External input owner must survive sample eviction");
    samples.clear();
    owner.reset();
    require(sample_lifetime.expired(), "Sample storage must release after the final input owner");
    auto active_owner = std::weak_ptr<int>(storage.front());
    datasets.clear();
    require(!active_owner.expired(), "Clearing cache must preserve externally exposed active containers");
    storage.clear();
    require(active_owner.expired(), "Active storage must release with its owner");
    require(normalize_setup_policy(std::nullopt, false) == SetupPolicy::Restore, "Public default must restore buffers");
    require(normalize_setup_policy(std::nullopt, true) == SetupPolicy::Reuse, "Legacy setup-once must select reuse");
    require(normalize_setup_policy(1, true) == SetupPolicy::Restore, "Explicit level must override legacy setup-once");
    require(normalize_setup_policy(2, true) == SetupPolicy::Full && normalize_setup_policy(0) == SetupPolicy::Reuse,
            "All public setup levels must remain supported");
    must_throw([] { (void)normalize_setup_policy(-1); }, "Hidden negative level must not be accepted");
    must_throw([] { (void)normalize_setup_policy(3); }, "Unknown setup level must not be accepted");
    PreparationResult result;
    require(result.warmup_required(), "Unknown prepared resources require warmup");
    result.reusable = true;
    require(!result.warmup_required(), "Successful unchanged resources may retain warmup");
    result.bindings_changed = true;
    require(result.warmup_required(), "Changed bindings must invalidate previous warmup");
}

void test_trial_restoration() {
    using namespace setup_replay;
    const Identity selected{std::make_shared<const Content>()};
    EffectiveConfiguration configuration;
    BindingState bindings;
    int restorations = 0;
    must_throw([&] { bindings.restore_current_trial([&] { ++restorations; }); },
            "An unprepared trial must reject restoration before invoking owner operations");
    require(restorations == 0, "Unprepared restoration must not touch resources");
    bindings.commit(selected, configuration, 7);
    const auto owner_restore = [&] {
        require(!bindings.ready(), "Restoration must prohibit execution until owner operations complete");
        ++restorations;
    };
    bindings.restore_current_trial(owner_restore); // post-warmup
    require(bindings.ready() && bindings.matches(selected, configuration, 7),
            "Post-warmup restoration must preserve the selected workload and exact bindings");
    bindings.restore_current_trial(owner_restore); // next independent functional trial
    require(restorations == 2 && bindings.ready() && bindings.matches(selected, configuration, 7),
            "Repeated restoration must use the same selected resources");
    must_preserve_failure([&] { bindings.restore_current_trial([] { throw SyntheticFailure("Synthetic reset failure"); }); },
            "Synthetic reset failure");
    require(!bindings.ready() && !bindings.matches(selected, configuration, 7),
            "Failed restoration must invalidate execution and binding reuse");
    must_preserve_failure([&] { bindings.require_ready(); }, "Synthetic reset failure");
    must_preserve_failure([&] { bindings.restore_current_trial(owner_restore); }, "Synthetic reset failure");
    require(restorations == 2, "Rejected restoration must not invoke owner operations");
    bindings.begin_preparation();
    must_throw([&] { bindings.require_ready(); }, "An in-progress retry must prohibit execution");
    bindings.commit(selected, configuration, 7);
    bindings.require_ready();
    try {
        throw SyntheticFailure("Synthetic preparation failure");
    } catch (...) {
        bindings.invalidate(std::current_exception());
    }
    must_preserve_failure([&] { bindings.require_ready(); }, "Synthetic preparation failure");
    bindings.commit(selected, configuration, 8);
    bindings.require_ready();
}
} // namespace

int main() {
    try {
        Fixtures fixtures;
        test_string_attributes(fixtures);
        test_content(fixtures);
        test_bfw(fixtures);
        test_grouped_bfw_creation(fixtures);
        test_grouped_pucch_creation(fixtures);
        test_channel_creation(fixtures);
        test_binding_and_failures(fixtures);
        test_lifetime_and_policy(fixtures);
        test_trial_restoration();
        std::cout << "setup replay CPU contracts passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
