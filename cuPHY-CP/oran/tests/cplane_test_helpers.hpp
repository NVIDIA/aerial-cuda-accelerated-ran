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

#ifndef AERIAL_ORAN_TESTS_CPLANE_TEST_HELPERS_HPP
#define AERIAL_ORAN_TESTS_CPLANE_TEST_HELPERS_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include <aerial-fh-driver/oran.hpp>

#include "oran/cplane_types.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/vec_buf.hpp"

namespace aerial::oran::test {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

inline constexpr std::size_t NUM_TEST_BUFFERS = 10;
inline constexpr std::uint16_t DEFAULT_TEST_BUFFER_SIZE = 1500;

/**
 * Helper function to create a basic C-plane message info and sections
 */
aerial::oran::CPlaneSlotData create_basic_cplane_msg(
        std::uint8_t section_type = ORAN_CMSG_SECTION_TYPE_1,
        std::uint8_t num_sections = 1,
        bool has_extensions = false,
        oran_pkt_dir direction = DIRECTION_DOWNLINK);

/**
 * Helper function to create C-plane message with section extensions
 */
aerial::oran::CPlaneSlotData create_cplane_msg_with_extensions();

/**
 * Test context to hold test environment
 */
struct TestContext {
    aerial::oran::OranFlow flow; //!< ORAN flow under test
    aerial::oran::OranPeer peer; //!< ORAN peer under test
    std::array<aerial::oran::VecBuf, NUM_TEST_BUFFERS> test_buffers{
            //!< Pre-allocated test buffers
            aerial::oran::VecBuf(DEFAULT_TEST_BUFFER_SIZE),
            aerial::oran::VecBuf(DEFAULT_TEST_BUFFER_SIZE),
            aerial::oran::VecBuf(DEFAULT_TEST_BUFFER_SIZE),
            aerial::oran::VecBuf(DEFAULT_TEST_BUFFER_SIZE),
            aerial::oran::VecBuf(DEFAULT_TEST_BUFFER_SIZE),
            aerial::oran::VecBuf(DEFAULT_TEST_BUFFER_SIZE),
            aerial::oran::VecBuf(DEFAULT_TEST_BUFFER_SIZE),
            aerial::oran::VecBuf(DEFAULT_TEST_BUFFER_SIZE),
            aerial::oran::VecBuf(DEFAULT_TEST_BUFFER_SIZE),
            aerial::oran::VecBuf(DEFAULT_TEST_BUFFER_SIZE)};

    /// @param[in] antenna_port_index Antenna port index for the test flow
    explicit TestContext(std::uint8_t antenna_port_index = 0);
};

/// Verify all fields of an OranCPlaneSectionInfo against expected values.
/// Uses EXPECT_* so all mismatches are reported (not just the first).
void expect_section_eq(
        const aerial::oran::OranCPlaneSectionInfo &actual,
        const aerial::oran::OranCPlaneSectionInfo &expected,
        std::size_t section_index = 0);

/// Build an expected OranCPlaneSectionInfo from explicit output values.
/// Does NOT call build_modcomp_ext5 or compute_modcomp_section —
/// those are what we're testing.
struct ExpectedSectionBuilder final {
    std::uint16_t section_id{};             //!< Section ID
    std::uint16_t start_prbc{};             //!< Start PRB
    std::uint8_t num_prbc{};                //!< Number of PRBs
    std::uint16_t re_mask{RE_MASK_ALL_RES}; //!< RE mask
    std::uint8_t num_symbol{14};            //!< Number of symbols
    std::uint8_t ef{};                      //!< Extension flag
    BeamMapping beam_mapping{};             //!< Beam mapping
    bool csirs_of_mux{};                    //!< CSI-RS mux flag
    std::uint16_t lookback_index{};         //!< Section lookback index

    /// Expected ext5 wire-format values (nullopt = no ext5)
    struct Ext5Expected final {
        std::uint8_t ext5_ef{};          //!< ext5 extension flag
        std::uint16_t s1_re_mask{};      //!< Section 1 RE mask
        std::uint16_t s1_scale_offset{}; //!< Section 1 scale offset
        std::uint8_t s1_csf{1};          //!< Section 1 CSF (default 1)
        std::uint16_t s2_re_mask{};      //!< Section 2 RE mask (0 if single)
        std::uint16_t s2_scale_offset{}; //!< Section 2 scale offset
        std::uint8_t s2_csf{};           //!< Section 2 CSF
    };
    std::optional<Ext5Expected> ext5; //!< Expected ext5 (nullopt = none)

    /// Expected modcomp scaling values (nullopt = no scaling)
    struct ScalingExpected final {
        float scaling_value_0{};                //!< Scaling value section 0
        std::optional<float> scaling_value_1;   //!< Scaling value section 1 (if present)
        std::optional<std::uint8_t> csf_1;      //!< GPU-side CSF section 1 (if present)
        std::optional<std::uint16_t> re_mask_1; //!< GPU-side RE mask section 1 (if present)
        std::uint8_t iq_width{};                //!< U-plane modcomp IQ width
        std::uint8_t num_sections{};            //!< Number of U-plane modcomp groups
        aerial::oran::QamOrder qam_order{};     //!< QAM order
    };
    std::optional<ScalingExpected> scaling; //!< Expected scaling (nullopt = none)

    /// Build the expected OranCPlaneSectionInfo from these values
    /// @return Constructed section with all fields set
    [[nodiscard]] aerial::oran::OranCPlaneSectionInfo build() const;
};

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace aerial::oran::test

#endif // AERIAL_ORAN_TESTS_CPLANE_TEST_HELPERS_HPP
