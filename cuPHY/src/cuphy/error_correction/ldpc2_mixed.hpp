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

#ifndef LDPC2_MIXED_HPP_INCLUDED_
#define LDPC2_MIXED_HPP_INCLUDED_

#include "cuphy.h"
#include "ldpc2_bg_desc.hpp"

namespace ldpc2
{

/** Prepare BG1 ALGO 201 with one common Z and p=4..11 per TB.
 * @param decoder Live LDPC decoder handle.
 * @param config Populated decode_desc (including tb_config, input and output descriptors),
 * kept at a stable address through submission; input/output buffers must outlive GPU execution.
 * Requires 1..32 TBs, punctured FP16 input, hard output, common Kb/policy and no ET.
 * @return Must be checked: SUCCESS, INVALID_ARGUMENT for malformed descriptors,
 * UNSUPPORTED_CONFIG for unsupported decoding modes/shapes, INTERNAL_ERROR for symbol lookup,
 * or an error propagated from cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor().
 */
[[nodiscard]] cuphyStatus_t prepare_bg1_mixed_p_launch(cuphyLDPCDecoder_t decoder,
                                                    cuphyLDPCDecodeLaunchConfig_t& config);

inline constexpr int mixed_lifting_capacity = 8;
inline constexpr int mixed_codewords_per_pair = 2;

template <int BG>
struct mixed_band_parameters final
{
    int16_t bg_index[CUPHY_LDPC_DECODE_DESC_MAX_TB]{};
    BG_adj_desc<BG> bg[mixed_lifting_capacity]{};
};

using mixed_pz_parameters = mixed_band_parameters<1>;
using mixed_bg2_parameters = mixed_band_parameters<2>;

struct mixed_pz_launch_config final
{
    cuphyLDPCDecodeLaunchConfig_t launch{};
    mixed_pz_parameters parameters{};
};

struct mixed_bg2_launch_config final
{
    cuphyLDPCDecodeLaunchConfig_t launch{};
    mixed_bg2_parameters parameters{};
};

/** Prepare BG2 ALGO 205; mixed_z permits up to eight Z values (false requires one).
 * @see prepare_bg1_mixed_p_launch for descriptor, lifetime and return-status contracts.
 */
[[nodiscard]] cuphyStatus_t prepare_bg2_algo205_mixed_launch(cuphyLDPCDecoder_t decoder,
                                                          mixed_bg2_launch_config& config,
                                                          bool mixed_z);

/** Prepare BG1 ALGO 202; mixed_z permits up to eight Z values (false requires one).
 * @see prepare_bg1_mixed_p_launch for descriptor, lifetime and return-status contracts.
 */
[[nodiscard]] cuphyStatus_t prepare_bg1_algo202_mixed_launch(cuphyLDPCDecoder_t decoder,
                                                          mixed_pz_launch_config& config,
                                                          bool mixed_z);

/** Prepare BG1 ALGO 203; mixed_z permits up to eight Z values (false requires one).
 * @see prepare_bg1_mixed_p_launch for descriptor, lifetime and return-status contracts.
 */
[[nodiscard]] cuphyStatus_t prepare_bg1_algo203_mixed_launch(cuphyLDPCDecoder_t decoder,
                                                          mixed_pz_launch_config& config,
                                                          bool mixed_z);

/** Prepare BG1 ALGO 204; mixed_z permits up to eight Z values (false requires one).
 * @see prepare_bg1_mixed_p_launch for descriptor, lifetime and return-status contracts.
 */
[[nodiscard]] cuphyStatus_t prepare_bg1_algo204_mixed_launch(cuphyLDPCDecoder_t decoder,
                                                          mixed_pz_launch_config& config,
                                                          bool mixed_z);

/** Prepare BG1 ALGO 211; mixed_z permits up to eight Z values (false requires one).
 * @see prepare_bg1_mixed_p_launch for descriptor, lifetime and return-status contracts.
 */
[[nodiscard]] cuphyStatus_t prepare_bg1_algo211_mixed_launch(cuphyLDPCDecoder_t decoder,
                                                          mixed_pz_launch_config& config,
                                                          bool mixed_z);

/** Prepare BG2 ALGO 212; mixed_z permits up to eight Z values (false requires one).
 * @see prepare_bg1_mixed_p_launch for descriptor, lifetime and return-status contracts.
 */
[[nodiscard]] cuphyStatus_t prepare_bg2_algo212_mixed_launch(cuphyLDPCDecoder_t decoder,
                                                          mixed_bg2_launch_config& config,
                                                          bool mixed_z);

/** Prepare BG1 ALGO 201 with up to eight distinct Z values; config.parameters is derived here.
 * Populate config.launch.decode_desc, including tb_config.
 * @see prepare_bg1_mixed_p_launch for descriptor, lifetime and return-status contracts.
 */
[[nodiscard]] cuphyStatus_t prepare_bg1_mixed_pz_launch(cuphyLDPCDecoder_t decoder,
                                                     mixed_pz_launch_config& config);

} // namespace ldpc2

#endif // LDPC2_MIXED_HPP_INCLUDED_
