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
 * @file ulpi_profile_parse.cpp
 * Reader for the ULPI-A profiles file named by cuphycontroller's ulpi_profiles_filename key.
 *
 * Integer scalars stored in narrower wire fields are read as int and range-checked before
 * narrowing. Semantic constraints are then checked after the complete profile has been read.
 *
 * Every path out of parse_ulpi_profiles_file() either returns 0 with the profiles filled or logs
 * the profile name and the offending YAML key and returns -1.
 */

#include "ulpi_profile_parse.hpp"

#include "nvlog.hpp"
#include "yaml.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#define TAG (NVLOG_TAG_BASE_CUPHY_CONTROLLER + 4) // "CTL.YAML"

// Keys of the profiles file. File-local because nothing outside this translation unit reads that
// file; the controller-side keys that point at it live with the other YAML_PARAM_* macros in
// yamlparser.hpp. Hyphenated names are the O-RAN M-plane parameter names, carried over verbatim.
#define YAML_PARAM_ULPI_PROFILES              "ulpi_profiles"
#define YAML_PARAM_ULPI_NAME                  "name"
#define YAML_PARAM_ULPI_RX_EAXC_ID_GROUP      "rx-eaxc-id-group"
#define YAML_PARAM_ULPI_REPRESENTATIVE_RX_EAXC_ID "representative-rx-eaxc-id"
#define YAML_PARAM_ULPI_MEMBER_RX_EAXC_ID     "member-rx-eaxc-id"
#define YAML_PARAM_ULPI_UEID_LAYER_BITS       "ueid-layer-bits-configured"
#define YAML_PARAM_ULPI_MAX_NUM_UES           "max-num-ues-supported"
#define YAML_PARAM_ULPI_EQ_DATA_SCALING       "equalization-data-scaling"
#define YAML_PARAM_ULPI_EQ_SCALE_OFFSET       "eq-scale-offset-config"
#define YAML_PARAM_ULPI_SINR_REF_LEVEL        "sinr-reference-level-config"
#define YAML_PARAM_ULPI_IQ_BITWIDTH           "iq-bitwidth"
#define YAML_PARAM_ULPI_COMPRESSION_METHOD    "compression-method"
#define YAML_PARAM_ULPI_TA4_MIN_NS            "Ta4_min_ns_ulpia"
#define YAML_PARAM_ULPI_TA4_MAX_NS            "Ta4_max_ns_ulpia"
#define YAML_PARAM_ULPI_TA4_MIN_NS_2G         "Ta4_min_ns_ulpia_2g"
#define YAML_PARAM_ULPI_TA4_MAX_NS_2G         "Ta4_max_ns_ulpia_2g"
#define YAML_PARAM_ULPI_ORDER_KERNEL_LAUNCH   "ul_order_kernel_launch_ulpia_ns"
#define YAML_PARAM_ULPI_SINR_COMPRESSION_METHOD "sinr-compression-method"
#define YAML_PARAM_ULPI_SINR_PER_PRB          "sinr-per-prb"
#define YAML_PARAM_ULPI_SINR_BITWIDTH         "sinr-bitwidth"
#define YAML_PARAM_ULPI_SINR_SLOT_MASK        "sinr-slot-mask"

static constexpr std::string_view ULPI_EQ_DATA_SCALING_F1{"SCALING-F-1"};
static constexpr std::string_view ULPI_EQ_DATA_SCALING_F2{"SCALING-F-2"};

namespace
{
// Keys that turned Section Type 9 and 10 on or off. ULPI-A always runs with both now, so a profile
// that still sets one fails to load instead of seeming to switch them off.
constexpr std::array<const char*, 2> ULPI_REMOVED_ST9_ST10_SWITCHES{{"sinr-reporting-enabled", "rrm-meas-enabled"}};
} // namespace

[[nodiscard]] static uint8_t read_ulpi_uint8(yaml::node value_node, const char* key)
{
    const int value = static_cast<int>(value_node);
    if(!std::in_range<uint8_t>(value))
    {
        throw std::out_of_range(std::string(key) + " value " + std::to_string(value) + " is outside the uint8_t range");
    }
    return static_cast<uint8_t>(value);
}

[[nodiscard]] static uint16_t read_ulpi_uint16(yaml::node value_node, const char* key)
{
    const int value = static_cast<int>(value_node);
    if(!std::in_range<uint16_t>(value))
    {
        throw std::out_of_range(std::string(key) + " value " + std::to_string(value) + " is outside the uint16_t range");
    }
    return static_cast<uint16_t>(value);
}

/**
 * @brief Reads one rx-eaxc-id-group entry.
 *
 * eAxC IDs are read as int, matching YamlParser::parse_eAxC_to_beam_map, and rejected unless they
 * fit in the uint16_t wire field.
 *
 * A missing key or an unreadable scalar throws; parse_ulpi_profiles_file() is the only catch site.
 *
 * @param[in]  group_node One element of the rx-eaxc-id-group sequence.
 * @param[out] group      Filled with the representative and its members, in file order.
 */
static void read_ulpi_eaxc_group(const yaml::node& group_node, ulpi_eaxc_group& group)
{
    group.representative_rx_eaxc_id = read_ulpi_uint16(
        group_node[YAML_PARAM_ULPI_REPRESENTATIVE_RX_EAXC_ID],
        YAML_PARAM_ULPI_REPRESENTATIVE_RX_EAXC_ID);

    yaml::node members = group_node[YAML_PARAM_ULPI_MEMBER_RX_EAXC_ID];
    for(std::size_t i = 0; i < members.length(); ++i)
    {
        group.member_rx_eaxc_id.push_back(
            read_ulpi_uint16(members[i], YAML_PARAM_ULPI_MEMBER_RX_EAXC_ID));
    }
}

/**
 * @brief Reads one profile from the ulpi_profiles sequence.
 *
 * Every key is mandatory: a profile is a complete parameter set by design, so a cell that needs a
 * different value names a different profile rather than overriding one. A missing key therefore
 * throws instead of falling back to a default that no configuration asked for.
 *
 * @param[in]  profile_node One element of the ulpi_profiles sequence.
 * @param[out] profile      Filled with the profile's parameters.
 */
static void read_ulpi_profile(const yaml::node& profile_node, ulpi_profile_config& profile)
{
    profile.name = static_cast<std::string>(profile_node[YAML_PARAM_ULPI_NAME]);

    yaml::node groups = profile_node[YAML_PARAM_ULPI_RX_EAXC_ID_GROUP];
    for(std::size_t i = 0; i < groups.length(); ++i)
    {
        ulpi_eaxc_group group;
        read_ulpi_eaxc_group(groups[i], group);
        profile.rx_eaxc_id_groups.push_back(std::move(group));
    }

    profile.ueid_layer_bits_configured  = read_ulpi_uint8(profile_node[YAML_PARAM_ULPI_UEID_LAYER_BITS], YAML_PARAM_ULPI_UEID_LAYER_BITS);
    profile.max_num_ues_supported       = read_ulpi_uint16(profile_node[YAML_PARAM_ULPI_MAX_NUM_UES], YAML_PARAM_ULPI_MAX_NUM_UES);
    profile.equalization_data_scaling   = static_cast<std::string>(profile_node[YAML_PARAM_ULPI_EQ_DATA_SCALING]);
    profile.eq_scale_offset_config      = static_cast<float>(profile_node[YAML_PARAM_ULPI_EQ_SCALE_OFFSET]);
    profile.sinr_reference_level_config = static_cast<float>(profile_node[YAML_PARAM_ULPI_SINR_REF_LEVEL]);
    profile.compression_method          = read_ulpi_uint8(profile_node[YAML_PARAM_ULPI_COMPRESSION_METHOD], YAML_PARAM_ULPI_COMPRESSION_METHOD);
    profile.iq_bitwidth                 = read_ulpi_uint8(profile_node[YAML_PARAM_ULPI_IQ_BITWIDTH], YAML_PARAM_ULPI_IQ_BITWIDTH);
    profile.ta4_min_ns_ulpia            = static_cast<uint64_t>(profile_node[YAML_PARAM_ULPI_TA4_MIN_NS]);
    profile.ta4_max_ns_ulpia            = static_cast<uint64_t>(profile_node[YAML_PARAM_ULPI_TA4_MAX_NS]);
    profile.ta4_min_ns_ulpia_2g         = static_cast<uint64_t>(profile_node[YAML_PARAM_ULPI_TA4_MIN_NS_2G]);
    profile.ta4_max_ns_ulpia_2g         = static_cast<uint64_t>(profile_node[YAML_PARAM_ULPI_TA4_MAX_NS_2G]);
    profile.ul_order_kernel_launch_ulpia_ns = static_cast<uint64_t>(profile_node[YAML_PARAM_ULPI_ORDER_KERNEL_LAUNCH]);
    profile.sinr_compression_method     = read_ulpi_uint8(profile_node[YAML_PARAM_ULPI_SINR_COMPRESSION_METHOD], YAML_PARAM_ULPI_SINR_COMPRESSION_METHOD);
    profile.sinr_bitwidth               = read_ulpi_uint8(profile_node[YAML_PARAM_ULPI_SINR_BITWIDTH], YAML_PARAM_ULPI_SINR_BITWIDTH);
    profile.sinr_per_prb                = read_ulpi_uint8(profile_node[YAML_PARAM_ULPI_SINR_PER_PRB], YAML_PARAM_ULPI_SINR_PER_PRB);
    profile.sinr_slot_mask              = read_ulpi_uint16(profile_node[YAML_PARAM_ULPI_SINR_SLOT_MASK], YAML_PARAM_ULPI_SINR_SLOT_MASK);

    // ULPI-A always runs with Section Type 9 (post-EQ SINR) and Section Type 10 (the PUSCH DMRS
    // measurements): the ULPI-A profile is the only switch.
    for(const char* removed_key : ULPI_REMOVED_ST9_ST10_SWITCHES)
    {
        if(profile_node.has_key(removed_key))
        {
            throw std::invalid_argument(std::string(removed_key) +
                                        " is no longer a profile key: ULPI-A always sends Section Type 9 and 10");
        }
    }
    profile.sinr_reporting_enabled = true;
    profile.rrm_meas_enabled.assign(ULPI_RRM_MEAS_ALL.begin(), ULPI_RRM_MEAS_ALL.end());
}

/**
 * @brief Rejects a profile that cannot be carried on the wire or would misassign a layer.
 *
 * These are startup checks because none of them is observable later: a bad grouping still produces
 * a well-formed Section Type 5, and only the O-RU's port resolution comes out wrong.
 *
 * @param[in] profile A profile as read from the file.
 * @return Must be checked. 0 when the profile is usable, -1 with the failure logged otherwise.
 */
[[nodiscard]] static int validate_ulpi_profile(const ulpi_profile_config& profile)
{
    if(profile.rx_eaxc_id_groups.empty() || (profile.rx_eaxc_id_groups.size() > MAX_ULPI_EAXC_GROUPS))
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI profile '{}' declares {} {} entries; expected 1 to {}",
                   profile.name, profile.rx_eaxc_id_groups.size(), YAML_PARAM_ULPI_RX_EAXC_ID_GROUP, MAX_ULPI_EAXC_GROUPS);
        return -1;
    }

    std::vector<uint16_t> all_eaxc_ids;
    for(std::size_t i = 0; i < profile.rx_eaxc_id_groups.size(); ++i)
    {
        const ulpi_eaxc_group& group = profile.rx_eaxc_id_groups[i];

        if(group.port_list_size() > MAX_ULPI_LAYERS)
        {
            NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT,
                       "ULPI profile '{}' {} entry {} has a port list of {} entries (representative plus {} members); the maximum is {}",
                       profile.name, YAML_PARAM_ULPI_RX_EAXC_ID_GROUP, i, group.port_list_size(),
                       group.member_rx_eaxc_id.size(), MAX_ULPI_LAYERS);
            return -1;
        }

        // The representative is port-list entry 1 already, so repeating it would consume a second
        // portListIndex and shift every member's index by one.
        if(std::find(group.member_rx_eaxc_id.begin(), group.member_rx_eaxc_id.end(),
                     group.representative_rx_eaxc_id) != group.member_rx_eaxc_id.end())
        {
            NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT,
                       "ULPI profile '{}' {} entry {} repeats its representative eAxC ID {} in {}; the representative is port-list entry 1 and must not be listed again",
                       profile.name, YAML_PARAM_ULPI_RX_EAXC_ID_GROUP, i, group.representative_rx_eaxc_id,
                       YAML_PARAM_ULPI_MEMBER_RX_EAXC_ID);
            return -1;
        }

        all_eaxc_ids.push_back(group.representative_rx_eaxc_id);
        all_eaxc_ids.insert(all_eaxc_ids.end(), group.member_rx_eaxc_id.begin(), group.member_rx_eaxc_id.end());
    }

    // An eAxC ID in two groups makes the eCPRI header ambiguous: the O-RU cannot tell which port
    // list a Section Type 5 message addresses.
    std::sort(all_eaxc_ids.begin(), all_eaxc_ids.end());
    const auto repeated_id = std::adjacent_find(all_eaxc_ids.begin(), all_eaxc_ids.end());
    if(repeated_id != all_eaxc_ids.end())
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI profile '{}' uses eAxC ID {} in more than one {} entry; IDs must be unique across groups",
                   profile.name, *repeated_id, YAML_PARAM_ULPI_RX_EAXC_ID_GROUP);
        return -1;
    }

    // Bounded before the shift below, and a layer field as wide as ueId itself would leave no bits
    // for the UE index.
    if(static_cast<uint32_t>(profile.ueid_layer_bits_configured) >= MAX_ULPI_UEID_BITS)
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI profile '{}' sets {} to {}; the ueId field is {} bits wide",
                   profile.name, YAML_PARAM_ULPI_UEID_LAYER_BITS, static_cast<int>(profile.ueid_layer_bits_configured),
                   MAX_ULPI_UEID_BITS);
        return -1;
    }

    // ueId is (UE index << L) | layer, so the UE table needs max_num_ues << L distinct values and
    // the largest of them must stay below the reserved non-UE identifier.
    const uint32_t ueid_values_needed = static_cast<uint32_t>(profile.max_num_ues_supported) << profile.ueid_layer_bits_configured;
    if(ueid_values_needed > static_cast<uint32_t>(ULPI_UEID_NON_UE_SENTINEL))
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT,
                   "ULPI profile '{}' needs {} ueId values ({} of {} shifted by {} of {}), which reaches the reserved non-UE identifier {}",
                   profile.name, ueid_values_needed, profile.max_num_ues_supported, YAML_PARAM_ULPI_MAX_NUM_UES,
                   static_cast<int>(profile.ueid_layer_bits_configured), YAML_PARAM_ULPI_UEID_LAYER_BITS,
                   ULPI_UEID_NON_UE_SENTINEL);
        return -1;
    }

    const std::string_view equalization_data_scaling{profile.equalization_data_scaling};
    if((equalization_data_scaling != ULPI_EQ_DATA_SCALING_F1) &&
       (equalization_data_scaling != ULPI_EQ_DATA_SCALING_F2))
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI profile '{}' requests {} '{}', which is not supported; expected '{}' or '{}'",
                   profile.name, YAML_PARAM_ULPI_EQ_DATA_SCALING, equalization_data_scaling,
                   ULPI_EQ_DATA_SCALING_F1, ULPI_EQ_DATA_SCALING_F2);
        return -1;
    }

    if((profile.compression_method != ULPI_COMP_METH_NO_COMPRESSION) &&
       (profile.compression_method != ULPI_COMP_METH_BLOCK_FLOATING_POINT) &&
       (profile.compression_method != ULPI_COMP_METH_MODULATION_COMPRESSION))
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI profile '{}' requests {} {}, which is not supported; expected {}, {} or {}",
                   profile.name, YAML_PARAM_ULPI_COMPRESSION_METHOD, static_cast<int>(profile.compression_method),
                   static_cast<int>(ULPI_COMP_METH_NO_COMPRESSION), static_cast<int>(ULPI_COMP_METH_BLOCK_FLOATING_POINT),
                   static_cast<int>(ULPI_COMP_METH_MODULATION_COMPRESSION));
        return -1;
    }

    if((profile.iq_bitwidth == 0) || (profile.iq_bitwidth > MAX_ULPI_IQ_BITWIDTH))
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI profile '{}' sets {} to {}; expected 1 to {}",
                   profile.name, YAML_PARAM_ULPI_IQ_BITWIDTH, static_cast<int>(profile.iq_bitwidth),
                   static_cast<int>(MAX_ULPI_IQ_BITWIDTH));
        return -1;
    }

    // The ST5 C-plane always announces 9-bit BFP (see ULPI_CPLANE_IQ_BITWIDTH), and the order
    // kernel decodes with this profile's values. Any other format would announce one format
    // and decode another, so reject it here until the C-plane header is built from the profile.
    if((profile.compression_method != ULPI_CPLANE_COMP_METH) || (profile.iq_bitwidth != ULPI_CPLANE_IQ_BITWIDTH))
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI profile '{}' requests {} {} at {} {}; the ULPI-A C-plane supports only {} {} at {} {}",
                   profile.name, YAML_PARAM_ULPI_COMPRESSION_METHOD, static_cast<int>(profile.compression_method),
                   YAML_PARAM_ULPI_IQ_BITWIDTH, static_cast<int>(profile.iq_bitwidth),
                   YAML_PARAM_ULPI_COMPRESSION_METHOD, static_cast<int>(ULPI_CPLANE_COMP_METH),
                   YAML_PARAM_ULPI_IQ_BITWIDTH, static_cast<int>(ULPI_CPLANE_IQ_BITWIDTH));
        return -1;
    }

    // An empty reception window discards every arriving message rather than mistiming it.
    if(profile.ta4_min_ns_ulpia >= profile.ta4_max_ns_ulpia)
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI profile '{}' has an empty Ta4_up window: {} {} is not below {} {}",
                   profile.name, YAML_PARAM_ULPI_TA4_MIN_NS, profile.ta4_min_ns_ulpia,
                   YAML_PARAM_ULPI_TA4_MAX_NS, profile.ta4_max_ns_ulpia);
        return -1;
    }

    if(profile.ta4_min_ns_ulpia_2g >= profile.ta4_max_ns_ulpia_2g)
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI profile '{}' has an empty Ta4_2g window: {} {} is not below {} {}",
                   profile.name, YAML_PARAM_ULPI_TA4_MIN_NS_2G, profile.ta4_min_ns_ulpia_2g,
                   YAML_PARAM_ULPI_TA4_MAX_NS_2G, profile.ta4_max_ns_ulpia_2g);
        return -1;
    }

    if(profile.ul_order_kernel_launch_ulpia_ns == 0)
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI profile '{}': {} must be non-zero",
                   profile.name, YAML_PARAM_ULPI_ORDER_KERNEL_LAUNCH);
        return -1;
    }

    // The O-DU decodes one Section Type 9 format: uncompressed 16-bit values, one per PRB, one report
    // per allocation. Any other value would provision a format the O-DU then misreads.
    if((profile.sinr_compression_method != ULPI_SINR_COMPRESSION_METHOD) ||
       (profile.sinr_bitwidth != ULPI_SINR_BITWIDTH) || (profile.sinr_per_prb != ULPI_SINR_PER_PRB) ||
       (profile.sinr_slot_mask != ULPI_SINR_SLOT_MASK))
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT,
                   "ULPI profile '{}' requests {} {}, {} {}, {} {}, {} {:#x}; the O-DU supports only {} {}, {} {}, {} {}, {} {:#x}",
                   profile.name,
                   YAML_PARAM_ULPI_SINR_COMPRESSION_METHOD, static_cast<int>(profile.sinr_compression_method),
                   YAML_PARAM_ULPI_SINR_BITWIDTH, static_cast<int>(profile.sinr_bitwidth),
                   YAML_PARAM_ULPI_SINR_PER_PRB, static_cast<int>(profile.sinr_per_prb),
                   YAML_PARAM_ULPI_SINR_SLOT_MASK, profile.sinr_slot_mask,
                   YAML_PARAM_ULPI_SINR_COMPRESSION_METHOD, static_cast<int>(ULPI_SINR_COMPRESSION_METHOD),
                   YAML_PARAM_ULPI_SINR_BITWIDTH, static_cast<int>(ULPI_SINR_BITWIDTH),
                   YAML_PARAM_ULPI_SINR_PER_PRB, static_cast<int>(ULPI_SINR_PER_PRB),
                   YAML_PARAM_ULPI_SINR_SLOT_MASK, ULPI_SINR_SLOT_MASK);
        return -1;
    }

    return 0;
}

int parse_ulpi_profiles_file(const char* filename, std::vector<ulpi_profile_config>& profiles)
{
    profiles.clear();

    std::vector<ulpi_profile_config> parsed;
    try
    {
        yaml::file_parser fp(filename);
        yaml::document doc = fp.next_document();
        yaml::node root = doc.root();

        yaml::node profiles_node = root[YAML_PARAM_ULPI_PROFILES];
        for(std::size_t i = 0; i < profiles_node.length(); ++i)
        {
            ulpi_profile_config profile;
            read_ulpi_profile(profiles_node[i], profile);

            if(profile.name == ULPI_PROFILE_DISABLED)
            {
                NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "'{}' is reserved as the per-cell disable sentinel and cannot be a profile name in {}", ULPI_PROFILE_DISABLED, filename);
                return -1;
            }

            if(validate_ulpi_profile(profile) != 0)
            {
                return -1;
            }

            // A repeated name would make a cell's ulpi_profile ambiguous and let name resolution
            // pick one of the two silently.
            const auto repeated_name = std::find_if(parsed.begin(), parsed.end(),
                                                    [&profile](const ulpi_profile_config& seen) { return seen.name == profile.name; });
            if(repeated_name != parsed.end())
            {
                NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI profile name '{}' appears more than once in {}; names must be unique", profile.name, filename);
                return -1;
            }

            parsed.push_back(std::move(profile));
        }
    }
    catch(const std::exception& e)
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "Failed to read ULPI profiles file {}: {}", filename, e.what());
        return -1;
    }

    // No log on success: YamlParser reports the profiles it loaded, with their names, in one line.
    profiles = std::move(parsed);
    return 0;
}

int resolve_ulpi_cell_profile(const char* profile_name,
                              const std::vector<ulpi_profile_config>& profiles,
                              ulpi_cell_state& out)
{
    out = ulpi_cell_state{};

    if((profile_name == nullptr) || (std::string_view(profile_name) == ULPI_PROFILE_DISABLED))
    {
        return 0;
    }

    if(profile_name[0] == '\0')
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "YAML key ulpi_profile must not be empty; use '{}' to disable ULPI-A", ULPI_PROFILE_DISABLED);
        return -1;
    }

    if(profiles.empty())
    {
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "Cell names ULPI-A profile '{}' but no profiles are loaded. Set the top-level YAML key ulpi_profiles_filename", profile_name);
        return -1;
    }

    const std::string_view name{profile_name};
    const auto match = std::find_if(profiles.begin(), profiles.end(),
                                    [name](const ulpi_profile_config& profile) { return profile.name == name; });
    if(match == profiles.end())
    {
        std::string available;
        for(const ulpi_profile_config& profile : profiles)
        {
            available += (available.empty() ? "" : ", ") + profile.name;
        }
        NVLOGE_FMT(TAG, AERIAL_CONFIG_EVENT, "ULPI-A profile '{}' is not defined, available: {}", profile_name, available);
        return -1;
    }

    out.ulpi_flags = ULPI_FLAGS_ENABLED;
    out.ulpi_profile = *match;
    return 0;
}
