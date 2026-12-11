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

/**
 * @file test_ulpi_profile_parse.cpp
 * Unit tests for the ULPI-A profiles reader.
 *
 * The positive cases read config/ulpi_profiles.yaml itself, located through the
 * ULPI_TEST_CONFIG_DIR compile definition, so the file that ships is the file that is tested. There
 * is no M-plane in this phase, which makes that file the only statement of what the O-RU must be
 * provisioned with; a silent edit to it is a live configuration change and should fail here.
 *
 * The negative case works on a minimal document embedded below rather than on the shipped file. It
 * exercises the validation rules, not the shipped configuration, and anchoring it to shipped text
 * would break it on any harmless reformat of that file.
 */

#include "ulpi_profile_parse.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <string>
#include <unistd.h>
#include <vector>

#ifndef ULPI_TEST_CONFIG_DIR
#error "ULPI_TEST_CONFIG_DIR must be defined by the build; it locates config/ulpi_profiles.yaml"
#endif

namespace
{
////////////////////////////////////////////////////////////////////////////////////////////////////////
//// Expected contents of config/ulpi_profiles.yaml
////////////////////////////////////////////////////////////////////////////////////////////////////////
constexpr std::size_t kExpectedProfileCount = 3;
constexpr const char* kDefaultProfileName   = "ulpi_default";
constexpr const char* k4T4RProfileName      = "ulpi_4t4r_phase4";
constexpr const char* k64TRProfileName      = "ulpi_64tr_phase4";

// Port lists are [representative, members...], so entry 0 of each row is the representative and
// portListIndex is the 1-based position within the row.
constexpr std::size_t kDefaultGroupCount   = 4;
constexpr std::size_t kDefaultPortListSize = 8;
constexpr uint16_t    kDefaultPortLists[kDefaultGroupCount][kDefaultPortListSize] = {
    { 96,  97,  98,  99, 100, 101, 102, 103},
    {104, 105, 106, 107, 108, 109, 110, 111},
    {112, 113, 114, 115, 116, 117, 118, 119},
    {120, 121, 122, 123, 124, 125, 126, 127},
};

constexpr std::size_t k4T4RGroupCount   = 1;
constexpr std::size_t k4T4RPortListSize = 4;
constexpr uint16_t    k4T4RPortLists[k4T4RGroupCount][k4T4RPortListSize] = {
    {96, 97, 98, 99},
};

constexpr std::size_t k64TRGroupCount   = 1;
constexpr std::size_t k64TRPortListSize = 8;
constexpr uint16_t    k64TRPortLists[k64TRGroupCount][k64TRPortListSize] = {
    {96, 97, 98, 99, 100, 101, 102, 103},
};

constexpr uint16_t kDefaultMaxNumUes = 32;
constexpr uint16_t k4T4RMaxNumUes    = 16;
constexpr uint16_t k64TRMaxNumUes    = 32;

// Identical in all shipped profiles.
constexpr uint8_t     kUeidLayerBits      = 2;
constexpr uint8_t     kIqBitwidth         = 9;
constexpr uint8_t     kCompressionMethod  = ULPI_COMP_METH_BLOCK_FLOATING_POINT;
constexpr const char* kEqDataScaling      = "SCALING-F-1";
constexpr float       kEqScaleOffset      = 0.0F;
constexpr float       kSinrReferenceLevel = 0.0F;
constexpr uint8_t     kSinrCompressionMethod = 0;  // no compression
constexpr uint8_t     kSinrBitwidth       = 16;
constexpr uint8_t     kSinrPerPrb         = 1;
constexpr uint16_t    kSinrSlotMask       = 0x1;

std::string shipped_profiles_path()
{
    return std::string(ULPI_TEST_CONFIG_DIR) + "/ulpi_profiles.yaml";
}

std::vector<ulpi_profile_config> load_shipped_profiles()
{
    std::vector<ulpi_profile_config> profiles;
    EXPECT_EQ(parse_ulpi_profiles_file(shipped_profiles_path().c_str(), profiles), 0);
    return profiles;
}

// Profiles are looked up by name, never by position: their order in the file carries no meaning.
const ulpi_profile_config* find_profile(const std::vector<ulpi_profile_config>& profiles, const std::string& name)
{
    const auto match = std::find_if(profiles.begin(), profiles.end(),
                                    [&name](const ulpi_profile_config& profile) { return profile.name == name; });
    return (match == profiles.end()) ? nullptr : &(*match);
}

void expect_port_list(const ulpi_eaxc_group& group, const uint16_t* expected, std::size_t expected_size)
{
    EXPECT_EQ(group.port_list_size(), expected_size);
    EXPECT_EQ(group.representative_rx_eaxc_id, expected[0]);

    ASSERT_EQ(group.member_rx_eaxc_id.size(), expected_size - 1U);
    for(std::size_t i = 1; i < expected_size; ++i)
    {
        EXPECT_EQ(group.member_rx_eaxc_id[i - 1U], expected[i]);
    }
}

void expect_fields_shared_by_all_profiles(const ulpi_profile_config& profile)
{
    EXPECT_EQ(profile.ueid_layer_bits_configured, kUeidLayerBits);
    EXPECT_EQ(profile.equalization_data_scaling, kEqDataScaling);
    EXPECT_FLOAT_EQ(profile.eq_scale_offset_config, kEqScaleOffset);
    EXPECT_FLOAT_EQ(profile.sinr_reference_level_config, kSinrReferenceLevel);
    EXPECT_EQ(profile.compression_method, kCompressionMethod);
    EXPECT_EQ(profile.iq_bitwidth, kIqBitwidth);

    // The Ta4 windows are annotated as provisional in the YAML and will be retuned during bring-up,
    // so assert the property that has to hold rather than the numbers that will change.
    EXPECT_GT(profile.ta4_min_ns_ulpia, 0U);
    EXPECT_LT(profile.ta4_min_ns_ulpia, profile.ta4_max_ns_ulpia);
    EXPECT_GT(profile.ta4_min_ns_ulpia_2g, 0U);
    EXPECT_LT(profile.ta4_min_ns_ulpia_2g, profile.ta4_max_ns_ulpia_2g);
    EXPECT_GT(profile.ul_order_kernel_launch_ulpia_ns, 0U);

    // This release collects Section Type 10 in the Ta4_up window; the keys stay separate so the
    // wider DS-D1 Ta4_2g window can be set later.
    EXPECT_EQ(profile.ta4_min_ns_ulpia_2g, profile.ta4_min_ns_ulpia);
    EXPECT_EQ(profile.ta4_max_ns_ulpia_2g, profile.ta4_max_ns_ulpia);

    // ULPI-A always runs with Section Type 9 and 10.
    EXPECT_TRUE(profile.sinr_reporting_enabled);
    EXPECT_EQ(profile.sinr_compression_method, kSinrCompressionMethod);
    EXPECT_EQ(profile.sinr_bitwidth, kSinrBitwidth);
    EXPECT_EQ(profile.sinr_per_prb, kSinrPerPrb);
    EXPECT_EQ(profile.sinr_slot_mask, kSinrSlotMask);
    const std::vector<ulpi_rrm_meas> all_meas{ULPI_RRM_MEAS_ALL.begin(), ULPI_RRM_MEAS_ALL.end()};
    EXPECT_EQ(profile.rrm_meas_enabled, all_meas);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////
//// Minimal valid document, mutated one rule at a time by the negative case
////////////////////////////////////////////////////////////////////////////////////////////////////////
constexpr const char* kMinimalProfileBody = R"(  - name: p0
    rx-eaxc-id-group:
      - representative-rx-eaxc-id: 96
        member-rx-eaxc-id: [97, 98, 99]
    ueid-layer-bits-configured: 2
    max-num-ues-supported: 16
    equalization-data-scaling: SCALING-F-1
    eq-scale-offset-config: 0.0
    sinr-reference-level-config: 0.0
    iq-bitwidth: 9
    compression-method: 1
    Ta4_min_ns_ulpia: 823000
    Ta4_max_ns_ulpia: 1240000
    Ta4_min_ns_ulpia_2g: 571000
    Ta4_max_ns_ulpia_2g: 1440000
    ul_order_kernel_launch_ulpia_ns: 1000000
    sinr-compression-method: 0
    sinr-bitwidth: 16
    sinr-per-prb: 1
    sinr-slot-mask: 1
)";

std::string minimal_valid_document()
{
    return std::string("ulpi_profiles:\n") + kMinimalProfileBody;
}

std::string temp_case_path()
{
    // gtest_discover_tests + ctest --parallel runs each TEST() in its own process.
    // TempDir() is shared (/tmp on Linux); a fixed filename lets writers clobber
    // each other (tsan-arm-debug CI, -j72). Name the file after this case + pid.
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string stem = (info != nullptr)
                                 ? (std::string(info->test_suite_name()) + "." + info->name())
                                 : "unknown";
    return ::testing::TempDir() + "ulpi_" + stem + "_" + std::to_string(::getpid()) + ".yaml";
}

// Writes text to a scratch file and returns what the reader made of it.
int parse_document(const std::string& text, std::vector<ulpi_profile_config>& profiles)
{
    const std::string path = temp_case_path();
    {
        std::ofstream out(path);
        EXPECT_TRUE(out.is_open()) << "cannot write " << path;
        out << text;
    }

    return parse_ulpi_profiles_file(path.c_str(), profiles);
}

// A document the reader must reject, leaving the caller's vector untouched.
void expect_document_rejected(const std::string& text)
{
    std::vector<ulpi_profile_config> profiles;
    EXPECT_NE(parse_document(text, profiles), 0);
    EXPECT_TRUE(profiles.empty()) << "profiles must be left empty when the reader fails";
}
} // namespace

TEST(UlpiProfileParse, DefaultProfileMatchesShippedFile)
{
    const std::vector<ulpi_profile_config> profiles = load_shipped_profiles();

    const ulpi_profile_config* profile = find_profile(profiles, kDefaultProfileName);
    ASSERT_NE(profile, nullptr) << kDefaultProfileName << " is missing from " << shipped_profiles_path();

    EXPECT_EQ(profile->max_num_ues_supported, kDefaultMaxNumUes);
    expect_fields_shared_by_all_profiles(*profile);

    ASSERT_EQ(profile->rx_eaxc_id_groups.size(), kDefaultGroupCount);
    for(std::size_t group = 0; group < kDefaultGroupCount; ++group)
    {
        SCOPED_TRACE("rx-eaxc-id-group entry " + std::to_string(group));
        expect_port_list(profile->rx_eaxc_id_groups[group], kDefaultPortLists[group], kDefaultPortListSize);
    }
}

TEST(UlpiProfileParse, Phase4T4RProfileMatchesShippedFile)
{
    const std::vector<ulpi_profile_config> profiles = load_shipped_profiles();

    const ulpi_profile_config* profile = find_profile(profiles, k4T4RProfileName);
    ASSERT_NE(profile, nullptr) << k4T4RProfileName << " is missing from " << shipped_profiles_path();

    EXPECT_EQ(profile->max_num_ues_supported, k4T4RMaxNumUes);
    expect_fields_shared_by_all_profiles(*profile);

    ASSERT_EQ(profile->rx_eaxc_id_groups.size(), k4T4RGroupCount);
    for(std::size_t group = 0; group < k4T4RGroupCount; ++group)
    {
        SCOPED_TRACE("rx-eaxc-id-group entry " + std::to_string(group));
        expect_port_list(profile->rx_eaxc_id_groups[group], k4T4RPortLists[group], k4T4RPortListSize);
    }
}

TEST(UlpiProfileParse, Phase4Mimo64TRProfileMatchesShippedFile)
{
    const std::vector<ulpi_profile_config> profiles = load_shipped_profiles();

    const ulpi_profile_config* profile = find_profile(profiles, k64TRProfileName);
    ASSERT_NE(profile, nullptr) << k64TRProfileName << " is missing from " << shipped_profiles_path();

    EXPECT_EQ(profile->max_num_ues_supported, k64TRMaxNumUes);
    expect_fields_shared_by_all_profiles(*profile);

    ASSERT_EQ(profile->rx_eaxc_id_groups.size(), k64TRGroupCount);
    for(std::size_t group = 0; group < k64TRGroupCount; ++group)
    {
        SCOPED_TRACE("rx-eaxc-id-group entry " + std::to_string(group));
        expect_port_list(profile->rx_eaxc_id_groups[group], k64TRPortLists[group], k64TRPortListSize);
    }
}

// Adding another shipped profile should be a deliberate act that updates this test, since every
// profile here is something an O-RU may have to be provisioned to match.
TEST(UlpiProfileParse, ShippedFileDefinesExactlyTheKnownProfiles)
{
    const std::vector<ulpi_profile_config> profiles = load_shipped_profiles();

    ASSERT_EQ(profiles.size(), kExpectedProfileCount);
    EXPECT_NE(find_profile(profiles, kDefaultProfileName), nullptr);
    EXPECT_NE(find_profile(profiles, k4T4RProfileName), nullptr);
    EXPECT_NE(find_profile(profiles, k64TRProfileName), nullptr);
}

TEST(UlpiProfileParse, AcceptsSupportedEqualizationDataScalingModes)
{
    for(const char* scaling : {"SCALING-F-1", "SCALING-F-2"})
    {
        SCOPED_TRACE(scaling);

        std::string text = minimal_valid_document();
        const std::size_t pos = text.find(kEqDataScaling);
        ASSERT_NE(pos, std::string::npos);
        text.replace(pos, std::strlen(kEqDataScaling), scaling);

        std::vector<ulpi_profile_config> profiles;
        EXPECT_EQ(parse_document(text, profiles), 0);
        ASSERT_EQ(profiles.size(), 1U);
        EXPECT_EQ(profiles.front().equalization_data_scaling, scaling);
    }

    std::remove(temp_case_path().c_str());
}

TEST(UlpiProfileParse, SectionType9And10AreAlwaysOn)
{
    std::vector<ulpi_profile_config> profiles;
    ASSERT_EQ(parse_document(minimal_valid_document(), profiles), 0);
    ASSERT_EQ(profiles.size(), 1U);

    const ulpi_profile_config& profile = profiles.front();
    EXPECT_TRUE(profile.sinr_reporting_enabled);
    EXPECT_EQ(profile.sinr_compression_method, 0U);
    EXPECT_EQ(profile.sinr_bitwidth, 16U);
    EXPECT_EQ(profile.sinr_per_prb, 1U);
    EXPECT_EQ(profile.sinr_slot_mask, 0x1U);
    const std::vector<ulpi_rrm_meas> expected{ulpi_rrm_meas::ue_tae, ulpi_rrm_meas::ue_layer_power,
                                              ulpi_rrm_meas::ue_freq_offset};
    EXPECT_EQ(profile.rrm_meas_enabled, expected);

    std::remove(temp_case_path().c_str());
}

TEST(UlpiProfileParse, RejectsTheRemovedSectionType9And10Switches)
{
    // A profile that still sets a switch must not seem to turn Section Type 9 or 10 off.
    for(const std::string switch_line : {"    sinr-reporting-enabled: 0\n", "    rrm-meas-enabled: []\n"})
    {
        SCOPED_TRACE(switch_line);
        std::string       text   = minimal_valid_document();
        const std::string anchor = "    sinr-slot-mask: 1\n";
        const std::size_t pos    = text.find(anchor);
        ASSERT_NE(pos, std::string::npos);
        text.insert(pos + anchor.size(), switch_line);
        expect_document_rejected(text);
    }
    std::remove(temp_case_path().c_str());
}

// One test rather than one per rule: a per-rule split would put a dozen entries in the ctest list
// for what is a single behaviour. SCOPED_TRACE names the offending rule when a row fails.
TEST(UlpiProfileParse, RejectsInvalidProfiles)
{
    const std::string valid = minimal_valid_document();
    {
        std::vector<ulpi_profile_config> baseline;
        ASSERT_EQ(parse_document(valid, baseline), 0) << "the document the defects are injected into must itself be valid";
        ASSERT_EQ(baseline.size(), 1U);
    }

    const struct
    {
        const char* rule;
        const char* from;
        const char* to;
    } defects[] = {
        {"more groups than MAX_ULPI_EAXC_GROUPS",
         "      - representative-rx-eaxc-id: 96\n        member-rx-eaxc-id: [97, 98, 99]\n",
         "      - representative-rx-eaxc-id: 96\n        member-rx-eaxc-id: [97, 98, 99]\n"
         "      - representative-rx-eaxc-id: 100\n        member-rx-eaxc-id: [101]\n"
         "      - representative-rx-eaxc-id: 110\n        member-rx-eaxc-id: [111]\n"
         "      - representative-rx-eaxc-id: 120\n        member-rx-eaxc-id: [121]\n"
         "      - representative-rx-eaxc-id: 130\n        member-rx-eaxc-id: [131]\n"},
        {"reserved disable sentinel as a profile name",
         "  - name: p0\n",
         "  - name: ulpi_disabled\n"},
        {"no groups at all",
         "    rx-eaxc-id-group:\n      - representative-rx-eaxc-id: 96\n        member-rx-eaxc-id: [97, 98, 99]\n",
         "    rx-eaxc-id-group: []\n"},
        {"port list longer than MAX_ULPI_LAYERS",
         "member-rx-eaxc-id: [97, 98, 99]",
         "member-rx-eaxc-id: [97, 98, 99, 100, 101, 102, 103, 104]"},
        {"representative repeated in its own member list",
         "member-rx-eaxc-id: [97, 98, 99]",
         "member-rx-eaxc-id: [96, 98, 99]"},
        {"eAxC ID used by two groups",
         "      - representative-rx-eaxc-id: 96\n        member-rx-eaxc-id: [97, 98, 99]\n",
         "      - representative-rx-eaxc-id: 96\n        member-rx-eaxc-id: [97, 98, 99]\n"
         "      - representative-rx-eaxc-id: 100\n        member-rx-eaxc-id: [96, 101]\n"},
        {"representative eAxC ID exceeds uint16_t",
         "representative-rx-eaxc-id: 96",
         "representative-rx-eaxc-id: 65632"},
        {"member eAxC ID exceeds uint16_t",
         "member-rx-eaxc-id: [97, 98, 99]",
         "member-rx-eaxc-id: [65633, 98, 99]"},
        {"layer bits as wide as the ueId field",
         "ueid-layer-bits-configured: 2",
         "ueid-layer-bits-configured: 15"},
        {"layer bits exceed uint8_t without wrapping",
         "ueid-layer-bits-configured: 2",
         "ueid-layer-bits-configured: 258"},
        {"ueId space reaching the reserved non-UE identifier",
         "max-num-ues-supported: 16",
         "max-num-ues-supported: 16384"},
        {"maximum UE count exceeds uint16_t",
         "max-num-ues-supported: 16",
         "max-num-ues-supported: 65552"},
        {"unsupported equalization-data-scaling",
         "equalization-data-scaling: SCALING-F-1",
         "equalization-data-scaling: SCALING-F-3"},
        {"unsupported compression method",
         "compression-method: 1",
         "compression-method: 7"},
        {"compression method exceeds uint8_t without wrapping",
         "compression-method: 1",
         "compression-method: 257"},
        {"iq-bitwidth of zero",
         "iq-bitwidth: 9",
         "iq-bitwidth: 0"},
        {"iq-bitwidth above MAX_ULPI_IQ_BITWIDTH",
         "iq-bitwidth: 9",
         "iq-bitwidth: 17"},
        {"iq-bitwidth exceeds uint8_t without wrapping",
         "iq-bitwidth: 9",
         "iq-bitwidth: 272"},
        {"valid but not announceable compression method (none)",
         "compression-method: 1",
         "compression-method: 0"},
        {"valid but not announceable compression method (modcomp)",
         "compression-method: 1",
         "compression-method: 4"},
        {"valid but not announceable BFP width",
         "iq-bitwidth: 9",
         "iq-bitwidth: 16"},
        {"empty Ta4_up window",
         "Ta4_max_ns_ulpia: 1240000",
         "Ta4_max_ns_ulpia: 823000"},
        {"empty Ta4_2g window",
         "Ta4_max_ns_ulpia_2g: 1440000",
         "Ta4_max_ns_ulpia_2g: 571000"},
        {"mandatory key absent",
         "    iq-bitwidth: 9\n",
         ""},
        {"block floating point SINR data",
         "sinr-compression-method: 0",
         "sinr-compression-method: 1"},
        {"sinr-compression-method exceeds uint8_t without wrapping",
         "sinr-compression-method: 0",
         "sinr-compression-method: 256"},
        {"unsupported sinr-per-prb",
         "sinr-per-prb: 1",
         "sinr-per-prb: 2"},
        {"sinr-per-prb exceeds uint8_t without wrapping",
         "sinr-per-prb: 1",
         "sinr-per-prb: 257"},
        {"unsupported sinr-bitwidth",
         "sinr-bitwidth: 16",
         "sinr-bitwidth: 8"},
        {"sinr-bitwidth exceeds uint8_t without wrapping",
         "sinr-bitwidth: 16",
         "sinr-bitwidth: 272"},
        {"unsupported sinr-slot-mask",
         "sinr-slot-mask: 1",
         "sinr-slot-mask: 129"},
        {"sinr-slot-mask exceeds uint16_t without wrapping",
         "sinr-slot-mask: 1",
         "sinr-slot-mask: 65537"},
    };

    for(const auto& defect : defects)
    {
        SCOPED_TRACE(defect.rule);

        std::string text = valid;
        const std::size_t pos = text.find(defect.from);
        // A stale anchor must fail loudly rather than quietly testing an unmodified document.
        ASSERT_NE(pos, std::string::npos) << "anchor no longer present: " << defect.from;
        text.replace(pos, std::strlen(defect.from), defect.to);

        expect_document_rejected(text);
    }

    // Not a substitution: two well-formed profiles that happen to share a name.
    SCOPED_TRACE("duplicate profile name");
    expect_document_rejected(std::string("ulpi_profiles:\n") + kMinimalProfileBody + kMinimalProfileBody);

    std::remove(temp_case_path().c_str());
}

TEST(UlpiProfileParse, RejectsMissingFile)
{
    std::vector<ulpi_profile_config> profiles;
    EXPECT_NE(parse_ulpi_profiles_file("/nonexistent/ulpi_profiles.yaml", profiles), 0);
    EXPECT_TRUE(profiles.empty());
}

TEST(UlpiCellProfileResolve, OmittedKeyDisablesUlpi)
{
    ulpi_cell_state out;
    out.ulpi_flags = ULPI_FLAGS_ENABLED;
    out.ulpi_profile = ulpi_profile_config{};
    out.ulpi_profile->name = "stale";

    EXPECT_EQ(resolve_ulpi_cell_profile(nullptr, {}, out), 0);
    EXPECT_EQ(out.ulpi_flags, ULPI_FLAGS_DISABLED);
    EXPECT_FALSE(out.ulpi_profile.has_value());
}

TEST(UlpiCellProfileResolve, DisabledSentinelDisablesUlpiWithoutLookingUpProfiles)
{
    const std::vector<ulpi_profile_config> profiles = load_shipped_profiles();
    ulpi_cell_state out;

    EXPECT_EQ(resolve_ulpi_cell_profile(ULPI_PROFILE_DISABLED, profiles, out), 0);
    EXPECT_EQ(out.ulpi_flags, ULPI_FLAGS_DISABLED);
    EXPECT_FALSE(out.ulpi_profile.has_value());
}

TEST(UlpiCellProfileResolve, NamedProfileEnablesAndCopiesResolvedSet)
{
    const std::vector<ulpi_profile_config> profiles = load_shipped_profiles();
    ulpi_cell_state out;

    EXPECT_EQ(resolve_ulpi_cell_profile(k4T4RProfileName, profiles, out), 0);
    EXPECT_EQ(out.ulpi_flags, ULPI_FLAGS_ENABLED);
    ASSERT_TRUE(out.ulpi_profile.has_value());
    EXPECT_EQ(out.ulpi_profile->name, k4T4RProfileName);
    EXPECT_EQ(out.ulpi_profile->max_num_ues_supported, k4T4RMaxNumUes);
}

TEST(UlpiCellProfileResolve, UnknownNameFailsAndLeavesCellDisabled)
{
    const std::vector<ulpi_profile_config> profiles = load_shipped_profiles();
    ulpi_cell_state out;
    out.ulpi_flags = ULPI_FLAGS_ENABLED;

    EXPECT_NE(resolve_ulpi_cell_profile("ulpi_not_a_profile", profiles, out), 0);
    EXPECT_EQ(out.ulpi_flags, ULPI_FLAGS_DISABLED);
    EXPECT_FALSE(out.ulpi_profile.has_value());
}

TEST(UlpiCellProfileResolve, EmptyNameFails)
{
    ulpi_cell_state out;
    EXPECT_NE(resolve_ulpi_cell_profile("", load_shipped_profiles(), out), 0);
    EXPECT_EQ(out.ulpi_flags, ULPI_FLAGS_DISABLED);
    EXPECT_FALSE(out.ulpi_profile.has_value());
}

// YamlParser::parse_ulpi_profiles treats a missing sidecar as empty profiles (F08 CUBB_HOME
// staging). A cell that then names a real profile must still fail, not run legacy PUSCH.
TEST(UlpiCellProfileResolve, NamedProfileWithNoProfilesLoadedFails)
{
    ulpi_cell_state out;
    EXPECT_NE(resolve_ulpi_cell_profile(k4T4RProfileName, {}, out), 0);
    EXPECT_EQ(out.ulpi_flags, ULPI_FLAGS_DISABLED);
    EXPECT_FALSE(out.ulpi_profile.has_value());
}
