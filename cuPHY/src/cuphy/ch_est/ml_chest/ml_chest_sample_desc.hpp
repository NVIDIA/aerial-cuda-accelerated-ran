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

#ifndef CH_EST_MLBASED_SAMPLE_DESC_HPP
#define CH_EST_MLBASED_SAMPLE_DESC_HPP

#include <array>
#include <cstdint>

#include "ml_chest/ml_chest_model.h" // mlbasedMultiplexingMode_t

namespace ch_est {

/**
 * One layer-sample of channel estimation, described in place —
 * INTEGRATION-INTERNAL (not part of the model contract).
 *
 * Under the native model interface, descriptors flow only between the
 * BatchAssembler (which builds one per sample on the CPU) and the wrapper
 * kernels (which consume them on the GPU): the wrapper-in gathers the LS
 * input through ls_addr/strides into the model's native FP16 input buffer,
 * and the wrapper-out scatters the model's native FP16 output through
 * h_est_addr/strides into tInfoHEst. The model never sees this structure.
 *
 * One sample is one DMRS port at one occasion of one UE group (never spanning cells).
 * Each UE group's Tx layers map 1:1 onto its DMRS ports, so layer_idx is
 * simultaneously the sample's per-group port slot and the index into the
 * tensors' layer dimension. Element type of both tensors: cuComplex (FP32
 * real/imag), element strides as given:
 *   LS input (tInfoDmrsLSEst): [pilotSc][layer][rxAnt][dmrsSym],
 *     read at layer == layer_idx for pilotSc in [0, n_pilot_sc) and
 *     dmrsSym in [dmrs_sym_first, dmrs_sym_first + n_dmrs_syms);
 *   output (tInfoHEst): [rxAnt][layer][outputSc][dmrsSym],
 *     written at layer == layer_idx for outputSc in [0, 2 * n_pilot_sc) and
 *     dmrsSym in [dmrs_sym_first, dmrs_sym_first + n_dmrs_syms). Other planes are not written.
 * With the one-symbol contract a sample is one (layer, DMRS occasion): n_dmrs_syms == 1 and
 * dmrs_sym_first is the occasion index.
 *
 * The 64-byte layout is kept from the former contract version for staging
 * capacity calculations; it is free to evolve now that it is not ABI.
 */
struct MlBasedSampleDesc final {
    void* ls_addr{};                      //!< Device cuComplex base of the group's LS estimates.
    std::array<int32_t, 4> ls_strides{};    //!< LS element strides: [pilotSc][layer][rxAnt][dmrsSym].
    void* h_est_addr{};                   //!< Device cuComplex base of the group's tInfoHEst.
    std::array<int32_t, 4> h_strides{};     //!< Output element strides: [rxAnt][layer][outputSc][dmrsSym].
    int32_t n_pilot_sc{};                 //!< Sample length in pilot subcarriers.
    int32_t layer_idx{};                  //!< Layer/port slot this sample reads and writes.
    int16_t n_dmrs_syms{};                //!< Valid DMRS symbol planes (<= MLBASED_MODEL_N_SYMS).
    int16_t dmrs_sym_first{};             //!< DMRS occasion index in the LS/HEst dmrsSym dimension.
    int16_t multiplexing_mode{};          //!< mlbasedMultiplexingMode_t of the sample's UE group.
    int16_t port_parity{};                //!< DMRS frequency-comb bit (port >> 1) & 1.
};

static_assert(sizeof(MlBasedSampleDesc) == 64, "MlBasedSampleDesc layout is relied upon by staging math");

} // namespace ch_est

#endif // CH_EST_MLBASED_SAMPLE_DESC_HPP
