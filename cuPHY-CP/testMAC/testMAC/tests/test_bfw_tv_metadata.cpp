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

#include "bfw_tv_metadata.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include <gtest/gtest.h>

namespace {

using testmac::bfw_tv::Direction;

constexpr std::uint32_t MAX_DL_BUFFER_INDEX{0xFFFFU};
constexpr std::uint32_t FIRST_INVALID_DL_BUFFER_INDEX{MAX_DL_BUFFER_INDEX + 1U};
constexpr std::uint32_t SRS_BUFFER_INDEX_SHIFT{8U};
constexpr std::uint32_t TARGET_SNR_BYTE_MASK{0xFF000000U};

enum class SnrCase { Absent, Valid, TooFew, TooMany, NanValue, PositiveInf, NegativeInf, Scalar };

struct MetadataRecord final
{
    std::uint8_t ue_count{2};
    std::array<std::uint32_t, 2> indexes{7U, 3U};
    std::array<float, 3> snr{12.5F, -3.0F, 8.0F};
};

void check_hdf5(const herr_t status)
{
    if (status < 0)
    {
        throw std::runtime_error("Failed to construct synthetic BFW TV");
    }
}

[[nodiscard]] hdf5hpp::hdf5_file make_tv(
    const SnrCase snr_case, const std::uint32_t first_index = 7U)
{
    static std::atomic<std::uint32_t> sequence{};
    const auto name{"synthetic_bfw_tv_" + std::to_string(sequence.fetch_add(1)) + ".h5"};
    const hid_t property{H5Pcreate(H5P_FILE_ACCESS)};
    if (property < 0)
    {
        throw std::runtime_error("Failed to create synthetic HDF5 access properties");
    }
    const herr_t core_status{H5Pset_fapl_core(property, 4096U, false)};
    const hid_t file_id{core_status < 0 ? -1 : H5Fcreate(name.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, property)};
    H5Pclose(property);
    if (file_id < 0)
    {
        throw std::runtime_error("Failed to create in-memory synthetic BFW TV");
    }
    hdf5hpp::hdf5_file file{file_id};
    MetadataRecord record{};
    record.indexes[0] = first_index;
    hdf5hpp::hdf5_datatype type{H5Tcreate(H5T_COMPOUND, sizeof(record))};
    check_hdf5(H5Tinsert(type.id(), "nUes", HOFFSET(MetadataRecord, ue_count), H5T_NATIVE_UINT8));
    const hsize_t index_count{record.indexes.size()};
    hdf5hpp::hdf5_datatype indexes_type{H5Tarray_create2(H5T_NATIVE_UINT32, 1, &index_count)};
    check_hdf5(H5Tinsert(type.id(), "srsChestBufferIndex", HOFFSET(MetadataRecord, indexes), indexes_type.id()));
    if (snr_case != SnrCase::Absent)
    {
        hsize_t snr_count{2};
        switch (snr_case)
        {
        case SnrCase::TooFew: snr_count = 1; break;
        case SnrCase::TooMany: snr_count = 3; break;
        case SnrCase::NanValue: record.snr[1] = std::numeric_limits<float>::quiet_NaN(); break;
        case SnrCase::PositiveInf: record.snr[1] = std::numeric_limits<float>::infinity(); break;
        case SnrCase::NegativeInf: record.snr[1] = -std::numeric_limits<float>::infinity(); break;
        case SnrCase::Scalar:
        case SnrCase::Absent:
        case SnrCase::Valid: break;
        }
        hdf5hpp::hdf5_datatype snr_type{H5Tarray_create2(H5T_NATIVE_FLOAT, 1, &snr_count)};
        check_hdf5(H5Tinsert(type.id(), "snrDb", HOFFSET(MetadataRecord, snr),
                            snr_case == SnrCase::Scalar ? H5T_NATIVE_FLOAT : snr_type.id()));
    }
    const hsize_t record_count{1};
    hdf5hpp::hdf5_dataspace space{H5Screate_simple(1, &record_count, nullptr)};
    hdf5hpp::hdf5_dataset dataset{H5Dcreate2(file.id(), "bfw", type.id(), space.id(),
                                          H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)};
    check_hdf5(H5Dwrite(dataset.id(), type.id(), H5S_ALL, H5S_ALL, H5P_DEFAULT, &record));
    return file;
}

struct SnrTestCase final
{
    std::string_view name{};
    SnrCase snr_case{};
    Direction direction{};
    bool accepted{};
};

class BfwTvSnr : public testing::TestWithParam<SnrTestCase> {};

TEST_P(BfwTvSnr, AppliesDirectionAndOptionalMemberContract)
{
    const auto& test_case{GetParam()};
    auto file{make_tv(test_case.snr_case)};
    auto dataset{file.open_dataset("bfw")};
    const auto ue_count{dataset[0]["nUes"].as<std::uint8_t>()};
    if (!test_case.accepted)
    {
        EXPECT_THROW(
            [[maybe_unused]] const auto result{testmac::bfw_tv::load_target_snr(
                dataset, "bfw", ue_count, test_case.direction)}, std::runtime_error);
        return;
    }
    const auto result{testmac::bfw_tv::load_target_snr(dataset, "bfw", ue_count, test_case.direction)};
    if (test_case.direction == Direction::uplink || test_case.snr_case == SnrCase::Absent)
    {
        EXPECT_TRUE(result.empty());
    }
    else
    {
        // The distinct SNR values stay in TV/RNTI order, independent of indexes [7,3].
        EXPECT_EQ(result, (std::vector<float>{12.5F, -3.0F}));
    }
}

INSTANTIATE_TEST_SUITE_P(CompoundHdf5, BfwTvSnr, testing::Values(
    SnrTestCase{.name = "DlLegacyMissing", .snr_case = SnrCase::Absent, .direction = Direction::downlink, .accepted = true},
    SnrTestCase{.name = "DlValid", .snr_case = SnrCase::Valid, .direction = Direction::downlink, .accepted = true},
    SnrTestCase{.name = "DlTooFew", .snr_case = SnrCase::TooFew, .direction = Direction::downlink, .accepted = false},
    SnrTestCase{.name = "DlTooMany", .snr_case = SnrCase::TooMany, .direction = Direction::downlink, .accepted = false},
    SnrTestCase{.name = "DlNaN", .snr_case = SnrCase::NanValue, .direction = Direction::downlink, .accepted = false},
    SnrTestCase{.name = "DlPositiveInf", .snr_case = SnrCase::PositiveInf, .direction = Direction::downlink, .accepted = false},
    SnrTestCase{.name = "DlNegativeInf", .snr_case = SnrCase::NegativeInf, .direction = Direction::downlink, .accepted = false},
    SnrTestCase{.name = "DlScalarSnr", .snr_case = SnrCase::Scalar, .direction = Direction::downlink, .accepted = false},
    SnrTestCase{.name = "UlLegacyMissing", .snr_case = SnrCase::Absent, .direction = Direction::uplink, .accepted = true},
    SnrTestCase{.name = "UlIgnoresValid", .snr_case = SnrCase::Valid, .direction = Direction::uplink, .accepted = true},
    SnrTestCase{.name = "UlIgnoresTooFew", .snr_case = SnrCase::TooFew, .direction = Direction::uplink, .accepted = true},
    SnrTestCase{.name = "UlIgnoresTooMany", .snr_case = SnrCase::TooMany, .direction = Direction::uplink, .accepted = true},
    SnrTestCase{.name = "UlIgnoresNaN", .snr_case = SnrCase::NanValue, .direction = Direction::uplink, .accepted = true},
    SnrTestCase{.name = "UlIgnoresPositiveInf", .snr_case = SnrCase::PositiveInf, .direction = Direction::uplink, .accepted = true},
    SnrTestCase{.name = "UlIgnoresNegativeInf", .snr_case = SnrCase::NegativeInf, .direction = Direction::uplink, .accepted = true},
    SnrTestCase{.name = "UlIgnoresScalarSnr", .snr_case = SnrCase::Scalar, .direction = Direction::uplink, .accepted = true}),
    [](const testing::TestParamInfo<SnrTestCase>& param_info) { return std::string{param_info.param.name}; });

class BfwTvBufferIndex : public testing::TestWithParam<std::uint32_t> {};

TEST_P(BfwTvBufferIndex, RejectsOverflowBeforeItCanOverwriteSnr)
{
    const auto index{GetParam()};
    auto file{make_tv(SnrCase::Valid, index)};
    auto dataset{file.open_dataset("bfw")};
    const auto indexes{dataset[0]["srsChestBufferIndex"].as<std::vector<std::uint32_t>>()};
    const auto ue_count{dataset[0]["nUes"].as<std::uint8_t>()};
    if (index > MAX_DL_BUFFER_INDEX)
    {
        EXPECT_FALSE(testmac::bfw_tv::is_valid_dl_buffer_index(index));
        EXPECT_THROW(testmac::bfw_tv::validate_dl_buffer_indexes(indexes, ue_count), std::runtime_error);
        EXPECT_THROW([[maybe_unused]] const auto checked{testmac::bfw_tv::checked_dl_buffer_index(index)},
                     std::runtime_error);
    }
    else
    {
        EXPECT_TRUE(testmac::bfw_tv::is_valid_dl_buffer_index(index));
        EXPECT_NO_THROW(testmac::bfw_tv::validate_dl_buffer_indexes(indexes, ue_count));
        EXPECT_EQ(testmac::bfw_tv::checked_dl_buffer_index(index), index);
        // A valid 16-bit index cannot reach the target-SNR byte at bits 24..31.
        EXPECT_EQ((testmac::bfw_tv::checked_dl_buffer_index(index) << SRS_BUFFER_INDEX_SHIFT) & TARGET_SNR_BYTE_MASK, 0U);
    }
}

INSTANTIATE_TEST_SUITE_P(WireFieldBoundaries, BfwTvBufferIndex,
    testing::Values(0U, 7U, MAX_DL_BUFFER_INDEX, FIRST_INVALID_DL_BUFFER_INDEX, std::numeric_limits<std::uint32_t>::max()));

TEST(BfwTvMetadata, RejectsIndexCountMismatch)
{
    auto file{make_tv(SnrCase::Absent)};
    auto dataset{file.open_dataset("bfw")};
    const auto indexes{dataset[0]["srsChestBufferIndex"].as<std::vector<std::uint32_t>>()};
    EXPECT_THROW(testmac::bfw_tv::validate_dl_buffer_indexes(indexes, 1), std::runtime_error);
    EXPECT_THROW(testmac::bfw_tv::validate_dl_buffer_indexes(indexes, 3), std::runtime_error);
}

TEST(BfwTvMetadata, RejectsNonCompoundDlMetadata)
{
    auto file{make_tv(SnrCase::Absent)};
    const hsize_t count{1};
    hdf5hpp::hdf5_dataspace space{H5Screate_simple(1, &count, nullptr)};
    hdf5hpp::hdf5_dataset dataset{H5Dcreate2(file.id(), "noncompound", H5T_NATIVE_FLOAT,
                                          space.id(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)};
    EXPECT_THROW([[maybe_unused]] const auto result{testmac::bfw_tv::load_target_snr(
        dataset, "noncompound", 1, Direction::downlink)}, std::runtime_error);
    // UL does not inspect or attempt to read the DL-only SNR field.
    EXPECT_TRUE(testmac::bfw_tv::load_target_snr(dataset, "noncompound", 1, Direction::uplink).empty());
}

} // namespace
