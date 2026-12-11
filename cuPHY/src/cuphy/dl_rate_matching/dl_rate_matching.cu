/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "cuphy.h"
#include "cuphy.hpp"
#include "cuphy_internal.h"
#include <vector>
#include <bitset>
#include <iostream>

#include "dl_rate_matching.hpp"
#include "dl_rate_matching.cuh"
#include "utils.cuh"
#include "descrambling.cuh"
#include "tensor_desc.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <utility>

#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

using namespace cuphy_i;
using namespace descrambling; // for gold32

#define FLOAT_COMP 1
#define DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG 0xFFFF //used in place of the 16-bit dmrs symbol location mask to indicate dmrsGrpsNoData != 1

// pdsch tx RM: keep the 4TR SU-MIMO fast path occupancy separate from the generic path.
constexpr uint32_t NUM_FUSED_DL_RM_FAST_THREADS = 96;
constexpr uint32_t NUM_FUSED_DL_RM_FAST_THREAD_BLOCKS_PER_SM = 10;
constexpr uint32_t NUM_FUSED_DL_RM_GENERIC_THREADS = 288;
constexpr uint32_t NUM_FUSED_DL_RM_GENERIC_THREAD_BLOCKS_PER_SM = 4;

__device__ __constant__ float rev_qam_16_long[8] = {
    0.316227766,
    -0.316227766,
    0.316227766,
    -0.316227766,
    0.948683298,
    -0.948683298,
    0.948683298,
    -0.94868329
};

/* Indexed as {bit 4, bit 2, bit 0}, thus the reverse in the name. */
__device__ __constant__ float rev_qam_64[8] = {
    0.462910049886276,
    -0.462910049886276,
    0.77151674981046,
    -0.77151674981046,
    0.154303349962092,
    -0.154303349962092,
    1.08012344973464,
    -1.08012344973464
};

__device__ __constant__ float rev_qam_256[16] = {
    0.383482494,
    -0.383482494,
    0.843661488,
    -0.843661488,
    0.230089497,
    -0.230089497,
    0.997054486,
    -0.997054486,
    0.536875492,
    -0.536875492,
    0.69026849,
    -0.69026849,
    0.076696499,
    -0.076696499,
    1.150447483,
    -1.150447483
};

/* Indexed as {bit 8, bit 6, bit 4, bit 2, bit 0}. */
__device__ __constant__ float rev_qam_1024[32] = {
    0.421211769587,
    -0.421211769587,
    0.804131560121,
    -0.804131560121,
    0.191459895267,
    -0.191459895267,
    1.033883434441,
    -1.033883434441,
    0.497795727694,
    -0.497795727694,
    0.727547602014,
    -0.727547602014,
    0.114875937160,
    -0.114875937160,
    1.110467392548,
    -1.110467392548,
    0.344627811480,
    -0.344627811480,
    0.880715518228,
    -0.880715518228,
    0.268043853374,
    -0.268043853374,
    0.957299476334,
    -0.957299476334,
    0.574379685801,
    -0.574379685801,
    0.650963643907,
    -0.650963643907,
    0.038291979053,
    -0.038291979053,
    1.187051350655,
    -1.187051350655
};

__device__ __inline__ uint32_t map_index_8bits(uint32_t index) {
#if 0
    uint32_t masked_index = (index & 0x1) | ((index & 0x4) >> 1) |
                   ((index & 0x10) >> 2)  | ((index & 0x40) >> 3);
    return masked_index;
#else
    uint32_t masked_index = (index & 0x55U);
    uint32_t tmp = (masked_index | (masked_index >> 1));
    return (tmp & 0x3) | ((tmp & 0x30) >> 2);
#endif
}

[[nodiscard]] __device__ __inline__ uint32_t map_index_10bits(uint32_t index) {
    return (index & 0x1U) | ((index & 0x4U) >> 1) | ((index & 0x10U) >> 2) |
           ((index & 0x40U) >> 3) | ((index & 0x100U) >> 4);
}

__device__ __forceinline__ uint32_t extract_packed_10bits(const uint32_t* __restrict__ packed, uint32_t bit_offset)
{
    const uint32_t word_idx = bit_offset >> 5;
    const uint32_t shift    = bit_offset & 31U;
    uint32_t       qam      = packed[word_idx] >> shift;
    if(shift > 22U)
    {
        qam |= packed[word_idx + 1] << (32U - shift);
    }
    return qam & 0x3FFU;
}


__device__ __inline__ uint32_t map_index_6bits(uint32_t index) {
    uint32_t masked_index = (index & 0x1) | ((index & 0x4) >> 1) |
                   ((index & 0x10) >> 2);
    return masked_index;
}

__device__ __inline__ __half2 mult_float2(float2 a, float2 b) {
    return make_complex<__half2>::create((__half)(a.x*b.x - a.y*b.y),(__half)( a.x*b.y + a.y*b.x));
}

__device__ __inline__ __half2 mult_half2(__half2 a, __half2 b) {
#if 1
    return make_complex<__half2>::create(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
#else
    return make_complex<__half2>::create(__hadd(__hmul(a.x, b.x), __hneg(__hmul(a.y, b.y))),
                                         __hadd(__hmul(a.x, b.y), __hmul(a.y, b.x)));
#endif
}


//========== For fast path rate matching ==========/
constexpr bool device_debug_print_output_index = false;

// When true (and every TB has Kd and F nibble-aligned, checked host-side), the launch selects
// fused_dl_rm_and_modulation_fast_direct, which drops compact_filler_bits() and gathers straight
// from the staged encoder output. Otherwise fused_dl_rm_and_modulation_fast compacts first.
constexpr bool dl_rm_fast_allow_direct = true;

//========== For fast path rate matching (Ends)==========/

/**
 * @brief Update PdschPerTbParams struct that tracks configuration information at per TB
 *        granularity. Check that configuration values are valid.
 * @param[in] cfg_rv: redundancy version
 * @param[in] cfg_Qm: modulation order
 * @param[in] cfg_bg: base graph
 * @param[in] cfg_Nl: number of layers per Tb (at most MAX_DL_LAYERS_PER_TB for downlink)
 * @param[in] cfg_num_CBs: number of code blocks
 * @param[in] cfg_Zc: lifting factor
 * @param[in] cfg_G: number of rated matched bits available for TB transmission
 * @param[in] cfg_F: number of filler bits
 * @param[in] cfg_cinit: seed used for scrambling sequence
 * @param[in] cfg_Nref: used to determine Ncb if smaller than N.
 * @return CUPHY_STATUS_SUCCESS or CUPHY_STATUS_INVALID_ARGUMENT.
 */
cuphyStatus_t cuphySetTBParams(PdschPerTbParams * tb_params_struct, uint32_t cfg_rv, uint32_t cfg_Qm,
		               uint32_t cfg_bg, uint32_t cfg_Nl, uint32_t cfg_num_CBs,
		               uint32_t cfg_Zc, uint32_t cfg_G, uint32_t cfg_F, uint32_t cfg_cinit, uint32_t cfg_Nref) {


    if (cfg_rv > 3) {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: cfg_rv {} has to be <= 3", __FUNCTION__, cfg_rv);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    if ((cfg_Qm != CUPHY_QAM_4) && (cfg_Qm != CUPHY_QAM_16) && (cfg_Qm != CUPHY_QAM_64) &&
        (cfg_Qm != CUPHY_QAM_256) && (cfg_Qm != CUPHY_QAM_1024)) {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: cfg_Qm {} is invalid", __FUNCTION__, cfg_Qm);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    if ((cfg_bg != 1) && (cfg_bg != 2)) {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: cfg_bg {} can either be 1 or 2", __FUNCTION__, cfg_bg);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    if ((cfg_Nl < 1) || (cfg_Nl > MAX_DL_LAYERS_PER_TB)) {
        NVLOGE_FMT(NVLOG_PDSCH, AERIAL_CUPHY_EVENT, "{}: cfg_Nl {} has to be in [1, {}]", __FUNCTION__, cfg_Nl, MAX_DL_LAYERS_PER_TB);
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    tb_params_struct->rv = cfg_rv;
    tb_params_struct->Qm = cfg_Qm;
    tb_params_struct->bg = cfg_bg;
    tb_params_struct->Nl = cfg_Nl;
    tb_params_struct->num_CBs = cfg_num_CBs;
    tb_params_struct->Zc = cfg_Zc;

    const uint32_t NUM_UNPUNCTURED_VAR_NODES = (cfg_bg == 1)                            ?
                                               CUPHY_LDPC_MAX_BG1_UNPUNCTURED_VAR_NODES :
                                               CUPHY_LDPC_MAX_BG2_UNPUNCTURED_VAR_NODES;

    tb_params_struct->N = NUM_UNPUNCTURED_VAR_NODES * cfg_Zc;
    tb_params_struct->Ncb = std::min(tb_params_struct->N, cfg_Nref);
    tb_params_struct->K = (cfg_bg == 1) ? CUPHY_LDPC_BG1_INFO_NODES * cfg_Zc : CUPHY_LDPC_MAX_BG2_INFO_NODES * cfg_Zc;

    tb_params_struct->G = cfg_G;
    tb_params_struct->F = cfg_F;
    tb_params_struct->cinit = cfg_cinit;

    return CUPHY_STATUS_SUCCESS;
}


/**
 * @brief Compute starting position, ko, for redundancy version rv as per
 *        Table 5.4.2.1-2 from the 3GPP reference.
 * @param[in] rv: redundancy version; [0, 3] valid range
 * @param[in] bg_num: base graph number; 1 or 2.
 * @param[in] Ncb: circular buffer length for LDPC encoder's output
 * @param[in] Zc: lifting size
 * @return starting position k0
 */
int compute_k0(int rv, int bg_num, int Ncb, int Zc) {
    if (rv == 0) return 0;
    int denom = (bg_num == 1) ? CUPHY_LDPC_MAX_BG1_UNPUNCTURED_VAR_NODES : CUPHY_LDPC_MAX_BG2_UNPUNCTURED_VAR_NODES;
    int enumerator[2][4] = {{0, 17, 33, 56}, {0, 13, 25, 43}};
    return floorf(enumerator[bg_num - 1][rv] * Ncb * 1.0f / (denom * Zc)) * Zc;
}


/**
 * @brief Compute rate matching sequence length, in bits, for all C code blocks in a TB.
 @param[in, out] Er[]: will hold 2 uint32_t elements per-TB. First is the id of the CB_split for Er (num_CBs if no split), and second is
                       the smallest supported Er. The Er for CBs from CB_split and beyond is Er + Nl * Qm.
 * @param[in] C: number of code blocks
 * @param[in] Qm: modulation order
 * @param[in] Nl: number of transmission layers
 * @param[in] G: number of coded bits available for TB's transmission.
 * @param[in, out] Emax: maximum Er across all TBs processed in a kernel; divisible by word_size
 * @param[in, out] updated_Emax: true if EMax was updated this call
 * @param[in] no_rate_matching: should be set if TB belongs to cell in TM; Er values differ then
 * @param[in] word_size: element size, in bits, for rate matching's input and output;
 *                       default = sizeof(uint32_t)*8 = 32
 */
void compute_rate_matching_length(uint32_t Er[], int C, int Qm, int Nl, int G, uint32_t & Emax, bool& updated_Emax, bool no_rate_matching, int word_size) {
    // Assumption: C, Qm, Nl, G are the same same across all CBs in a TB.
#if 0
    int j = 0;
    Er[0] = C;
    for (int code_block_id = 0; code_block_id < C; code_block_id++) {
        /*if (false) {
            //FIXME: Clarify the "r-th coded block not scheduled for transmission" case from the guide
            //Either set appropriate condition or remove if statement.
            Er[code_block_id] = 0;
        } else {*/
            uint32_t Er_val = 0;
            if (j <= C - ((G / (Nl * Qm)) % C) - 1) {
                Er_val =  Nl * Qm * floorf(G * 1.0f / (Nl * Qm * C));
            } else {
                Er_val = Nl * Qm * ceilf(G * 1.0f / (Nl * Qm * C));
            }
            if (code_block_id == 0) {
                Er[1] = Er_val;
            } else if ((Er[0] == C) && (Er_val != Er[1])) {
                Er[0] = code_block_id; //Update id for CB split
            }
	    //printf("Er[%d] = %d\n", code_block_id, Er[code_block_id]);
            j += 1;
            Emax = std::max(Emax, Er_val);
       //}
    }

    if (Emax % word_size != 0) {
        Emax = (Emax / word_size + 1) * word_size;
    }
#else
    // See Section 5.4.2.1 in 3GPP TS 38.212 v16.2.0 for details on Er computation. Please note that G, and thus Er,
    // does not account for any REs punctured due to CSI-RS. The Er, Emax computed here are upper bounds in that case.
    int modulo_C = no_rate_matching ? 0 : (G / (Nl * Qm)) % C; //split, if any, at C - modulo_C CB
    Er[0] = C - modulo_C;
    Er[1] = no_rate_matching ? G : Nl * Qm * floorf(G * 1.0f / (Nl * Qm * C)); // When !no_rate_matching G is a misnomer, it is actually N
    uint32_t max_TB_Er = Er[1] + ((modulo_C == 0) ? 0 : Nl * Qm);
    if (max_TB_Er > Emax) {
        Emax =  max_TB_Er;
        updated_Emax = true;
    } else {
        updated_Emax = false;
    }
    if (Emax % word_size != 0) {
        Emax = (Emax / word_size + 1) * word_size;
    }
#endif
    //printf("Er[0] %d, Er[1] %d, Emax %d\n", Er[0], Er[1], Emax);
}


size_t cuphyDlRateMatchingWorkspaceSize(int num_TBs) {
    //return num_TBs * sizeof(PdschPerTbParams) + num_TBs * sizeof(uint32_t) * (2 + 2);
    return num_TBs * sizeof(uint32_t) * (2 + 2);
}

// FIXME initial impl. exercised when cmdGrpNoData==1;
// Return value's bits [31:16] specify re_within_PRB_alloc, while the 4 least significant bits from [15:0] specify the symbol from [0, 13]
/* Alternatively, instead of sequentially looping over symbols, we could divide by  (REs_per_OFDM_symbol/2), if no CSI-RS is present, and check a pre-filled
   look up table e.g., in shared memory, that specifies which OFDM symbol this corresponds to.
   So for example, if the allocation was /-/data/dmrs/data/.../ (made up example)  and assuming the table has 2*OFDM_SYMBOLS_PER_SLOT entries,
   indexing with 0 or 1 would give symbol 1
   indexing with 2 should give symbol 2
   indexing with 3 or 4 should give symbol 2
*/
template<bool csi_rs=false>
__device__ __forceinline__ uint32_t find_symbol_pos_x(int qam_in_num_qams_per_layer_per_TB, int REs_per_OFDM_symbol,
                                                      uint64_t data_sym_loc, uint16_t dmrs_sym_loc, uint8_t first_symbol,
                                                      const PdschUeGrpParams* ue_grp_params) {
    uint32_t symbol_pos = 0;
    bool found = false;
    int dmrs_index = 0, data_index = 0;
    uint32_t x = 0;
    int skipped_REs = 0;
    int last_data_index = -1;
    bool is_dmrs = 0;
    int32_t re_within_PRB_alloc = 0;

    for (int32_t i = first_symbol; i < OFDM_SYMBOLS_PER_SLOT && !found; i++) {
        bool check = false;
        if (((data_sym_loc >> (4*data_index)) & 0x0fu) == i) {
            last_data_index = (data_index - 1); // yes, it'll be -1 for data_index 0
            skipped_REs = (csi_rs) ? ue_grp_params->cumulative_skipped_REs[data_index] : 0; // skipped REs is only for data symbols.
            x += 2;
            data_index += 1;
            is_dmrs = false;
            check = true;
        } else if ((dmrs_sym_loc >> (4*dmrs_index) & 0xfu) == i) {
            x += 1;
            dmrs_index += 1;
            is_dmrs = true;
            check = true;
        }
        if (csi_rs) {
            if (check && (qam_in_num_qams_per_layer_per_TB < ((x  * (REs_per_OFDM_symbol >> 1)) - skipped_REs))) {
                found = true;
                symbol_pos = i;
                // is_dmrs code path is in case there is a CSIRS symbol immediately before a DMRS symbol when cdmGrpNoData=1
                // Note that if the first symbol of this UE group is a CSIRS one and then there's DMRS, the last_data_index will still be -1
                // for the DMRS one, so the is_dmrs check should happen first.
                re_within_PRB_alloc = is_dmrs ? skipped_REs : ((last_data_index == -1) ? 0 : ue_grp_params->cumulative_skipped_REs[last_data_index]);

            }
        } else {
            if (check && (qam_in_num_qams_per_layer_per_TB < (x  * (REs_per_OFDM_symbol >> 1)))) {
                found = true;
                symbol_pos = i;
            }
        }
    }
    if (found) {
        if (is_dmrs) {
            // Only exercised if cdmGrpWithNoData=1 and for that the 3GPP spec says that only ports 0 or 1 can be used in that case, which implies delta for DMRS will always be 1
            // (i.g., even REs in PRB) and thus the data will always be at odd REs in PRB for the data written, thus the + 1 below
            // Please note that the (qam_in_num_qams_per_layer_per_TB - (x-1) * REs_per_OFDM_symbol/2)) operand may be negative, but the end result of re_within_PRB_alloc
            // should always be positive.
            re_within_PRB_alloc = (re_within_PRB_alloc + (qam_in_num_qams_per_layer_per_TB - (x-1) * REs_per_OFDM_symbol/2))*2 + 1;
        } else {
           re_within_PRB_alloc += (qam_in_num_qams_per_layer_per_TB - (x-2) * REs_per_OFDM_symbol/2);
        }
    }
    return ((re_within_PRB_alloc << 16) | symbol_pos);
}


__device__ __forceinline__ uint16_t find_freq_idx(int re_within_PRB_alloc, const uint32_t* rbBitmap)
{
            int desired_rb_num = re_within_PRB_alloc / CUPHY_N_TONES_PER_PRB; // Nth RB to be assigned
            // Find the index of the desired rb
            uint16_t rb_assign_cnt = 0;
            uint16_t rb_bitmap_idx = 0;
            uint32_t rbBitmap_element;
            // Find the element with desired RB set
            do {
                rbBitmap_element = rbBitmap[rb_bitmap_idx];
                rb_assign_cnt += __popc(rbBitmap_element);
                ++rb_bitmap_idx;
            } while((rb_assign_cnt <= desired_rb_num) && (rb_bitmap_idx < MAX_RBMASK_UINT32_ELEMENTS));

            // Back out last word bit totals and perform binary search to find bit index matching desired
            rb_bitmap_idx = (rb_bitmap_idx-1) << 5;
            rb_assign_cnt -= __popc(rbBitmap_element);
            uint16_t bits_in_element = desired_rb_num - rb_assign_cnt;
            uint32_t mask = 0xFFFF;
            uint16_t size = 16;
            while(size > 0) {
                const uint32_t count = __popc(rbBitmap_element & mask);
                if(bits_in_element >= count) {
                    rb_bitmap_idx += size;
                    size >>= 1;
                    mask |= mask << size;
                } else {
                    size >>= 1;
                    mask >>= size;
                }
            }
            int freq_idx = rb_bitmap_idx * CUPHY_N_TONES_PER_PRB + (re_within_PRB_alloc-desired_rb_num*CUPHY_N_TONES_PER_PRB);
            return freq_idx;
}

// No precoding for this specific UE. It is possible that other UEs in the cell have precoding enabled.
template<bool csi_rs=false>
__device__ __forceinline__ uint32_t output_index_no_precoding(int start_Rb, int qam_in_num_qams_per_layer_per_TB,
                                                         int REs_per_OFDM_symbol, const PdschDmrsParams* dmrs_params, const PdschUeGrpParams* ue_grp_params,
                                                         uint64_t data_symbol_loc, int all_Rbs_symbols, uint16_t* d_xtf_re_map,
                                                         int layer_id, uint16_t modified_dmrs_symbol_loc) {

    if (modified_dmrs_symbol_loc == DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG) {
        /* Compute potential symbol, per layer, i.e., which of the data_symbols data symbols (not incl. DMRS symbols)
           these bits correspond to.
           The symbol position in the [0, OFDM_SYMBOLS_PER_SLOT) will be computed in symbol_pos later.
           With csi_rs, potential_symbol will be the min symbol to map to; it could be a later one too.
       */

        int potential_symbol = qam_in_num_qams_per_layer_per_TB / REs_per_OFDM_symbol;
        uint32_t output_index = (start_Rb * CUPHY_N_TONES_PER_PRB);
        if (csi_rs) {
            /* potential_symbol is the min. symbol when we have skipped REs. Worst case, forward search from potential_symbol and on.
               Reminder this is only for data symbols and not DMRS ones. I could have used the # data symbols as boundary condition instead of
               OFDM_SYMBOLS_PER_SLOT, but the second condition will fail first.
                      */
            while ((potential_symbol + 1 < OFDM_SYMBOLS_PER_SLOT) && \
                   (qam_in_num_qams_per_layer_per_TB >= ((potential_symbol + 1) *  REs_per_OFDM_symbol  - ue_grp_params->cumulative_skipped_REs[potential_symbol]))) {
                potential_symbol += 1;
            }
            int symbol_pos = (data_symbol_loc >> (4*potential_symbol)) & 0xF;
            int re_within_PRB_alloc = qam_in_num_qams_per_layer_per_TB - ((potential_symbol == 0) ? 0 : (potential_symbol * REs_per_OFDM_symbol - ue_grp_params->cumulative_skipped_REs[potential_symbol-1]));
            if(dmrs_params->resourceAlloc) {
                output_index += all_Rbs_symbols * (layer_id * OFDM_SYMBOLS_PER_SLOT + symbol_pos) \
                             + re_within_PRB_alloc + d_xtf_re_map[symbol_pos * all_Rbs_symbols + re_within_PRB_alloc + start_Rb * CUPHY_N_TONES_PER_PRB];
            } else {
                int freq_idx = find_freq_idx(re_within_PRB_alloc, dmrs_params->rbBitmap) + CUPHY_N_TONES_PER_PRB * dmrs_params->BWP_start_PRB;
                output_index = all_Rbs_symbols * (layer_id * OFDM_SYMBOLS_PER_SLOT + symbol_pos) + freq_idx
                             + d_xtf_re_map[symbol_pos * all_Rbs_symbols + freq_idx];
            }
        } else {
            int symbol_pos = (data_symbol_loc >> (4*potential_symbol)) & 0xF;
            int re_within_PRB_alloc = qam_in_num_qams_per_layer_per_TB - potential_symbol * REs_per_OFDM_symbol;
            if(dmrs_params->resourceAlloc) {
                output_index += all_Rbs_symbols * (layer_id * OFDM_SYMBOLS_PER_SLOT + symbol_pos) + re_within_PRB_alloc;
            } else { // Resource Allocation Type 0
                output_index = all_Rbs_symbols * (layer_id * OFDM_SYMBOLS_PER_SLOT + symbol_pos) \
                             + find_freq_idx(re_within_PRB_alloc,dmrs_params->rbBitmap) + CUPHY_N_TONES_PER_PRB * dmrs_params->BWP_start_PRB;
            }
        }
        return output_index;
    }


    // only exercised if this UE has no dmrsCdmGrpNoData==1
    uint32_t output_index = (start_Rb * CUPHY_N_TONES_PER_PRB);
    uint32_t re_within_PRB_alloc_and_symbol_pos = find_symbol_pos_x<csi_rs>(qam_in_num_qams_per_layer_per_TB, REs_per_OFDM_symbol,  data_symbol_loc,  modified_dmrs_symbol_loc, dmrs_params->symbol_number, ue_grp_params);
    int re_within_PRB_alloc = (re_within_PRB_alloc_and_symbol_pos >> 16);
    if(dmrs_params->resourceAlloc == 0) {
        re_within_PRB_alloc = find_freq_idx(re_within_PRB_alloc, dmrs_params->rbBitmap) + (dmrs_params->BWP_start_PRB - start_Rb) * CUPHY_N_TONES_PER_PRB;
    }
    int symbol_pos = (re_within_PRB_alloc_and_symbol_pos & 0xf);
    output_index += (all_Rbs_symbols * symbol_pos + re_within_PRB_alloc);

    if (csi_rs) {
        output_index +=  d_xtf_re_map[output_index]; // output_index for d_xtf_re_map should not contain layer_id info
    }
    output_index +=  all_Rbs_symbols * (layer_id * OFDM_SYMBOLS_PER_SLOT);
    return output_index;
}

template<bool csi_rs=false>
__device__ __forceinline__ uint32_t partial_output_index(int start_Rb, int qam_in_num_qams_per_layer_per_TB,
                                                    int REs_per_OFDM_symbol, const PdschDmrsParams* __restrict__ dmrs_params, const PdschUeGrpParams* __restrict__ ue_grp_params,
                                                    uint64_t data_symbol_loc, int all_Rbs_symbols, uint16_t* __restrict__ d_xtf_re_map, uint16_t modified_dmrs_symbol_loc) {

    if (modified_dmrs_symbol_loc == DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG) {
        /* Compute potential symbol, per layer, i.e., which of the data_symbols data symbols (not incl. DMRS symbols)
           these bits correspond to.
           The symbol position in the [0, OFDM_SYMBOLS_PER_SLOT) will be computed in symbol_pos later.
           With csi_rs, potential_symbol will be the min symbol to map to; it could be a later one too.
       */

        int potential_symbol = qam_in_num_qams_per_layer_per_TB / REs_per_OFDM_symbol;
        uint32_t output_index = (start_Rb * CUPHY_N_TONES_PER_PRB);
        if (csi_rs) {
            /* potential_symbol is the min. symbol when we have skipped REs. Worst case, forward search from potential_symbol and on.
               Reminder this is only for data symbols and not DMRS ones. I could have used the # data symbols are boundary condition instead of
               OFDM_SYMBOLS_PER_SLOT, but the second condition will fail first.
                      */
            while ((potential_symbol + 1 < OFDM_SYMBOLS_PER_SLOT) && \
                   (qam_in_num_qams_per_layer_per_TB >= ((potential_symbol + 1) *  REs_per_OFDM_symbol  - ue_grp_params->cumulative_skipped_REs[potential_symbol]))) {
                potential_symbol += 1;
            }
            int symbol_pos = (data_symbol_loc >> (4*potential_symbol)) & 0xF;
            int re_within_PRB_alloc = qam_in_num_qams_per_layer_per_TB - ((potential_symbol == 0) ? 0 : (potential_symbol * REs_per_OFDM_symbol - ue_grp_params->cumulative_skipped_REs[potential_symbol-1]));
            if(dmrs_params->resourceAlloc) {
            output_index += all_Rbs_symbols * symbol_pos \
                            + re_within_PRB_alloc + d_xtf_re_map[symbol_pos * all_Rbs_symbols + re_within_PRB_alloc + start_Rb * CUPHY_N_TONES_PER_PRB];
            } else { // Resource Allocation Type 0
                // re_map is referenced to CRB0 whereas rbBitmap is BWP start so add it before re_map look-up
                int freq_idx = find_freq_idx(re_within_PRB_alloc,dmrs_params->rbBitmap) + CUPHY_N_TONES_PER_PRB * dmrs_params->BWP_start_PRB;
                output_index = all_Rbs_symbols * symbol_pos + freq_idx + d_xtf_re_map[symbol_pos * all_Rbs_symbols + freq_idx];
            }
        } else {
            int symbol_pos = (data_symbol_loc >> (4*potential_symbol)) & 0xF;
            int re_within_PRB_alloc = qam_in_num_qams_per_layer_per_TB - potential_symbol * REs_per_OFDM_symbol;
            if(dmrs_params->resourceAlloc) {
                output_index += all_Rbs_symbols * symbol_pos + re_within_PRB_alloc;
            } else { // Resource Allocation Type 0
                output_index = all_Rbs_symbols * symbol_pos + find_freq_idx(re_within_PRB_alloc,dmrs_params->rbBitmap) \
                             + CUPHY_N_TONES_PER_PRB * dmrs_params->BWP_start_PRB;
            }
        }
    return output_index;
    }

    // only exercised if the UE has dmrs_cdm_grps == 1
    uint32_t output_index = (start_Rb * CUPHY_N_TONES_PER_PRB);
    uint32_t re_within_PRB_alloc_and_symbol_pos = find_symbol_pos_x<csi_rs>(qam_in_num_qams_per_layer_per_TB, REs_per_OFDM_symbol,  data_symbol_loc,  modified_dmrs_symbol_loc, dmrs_params->symbol_number, ue_grp_params);
    int re_within_PRB_alloc = (re_within_PRB_alloc_and_symbol_pos >> 16);
    if(dmrs_params->resourceAlloc == 0) {
        re_within_PRB_alloc = find_freq_idx(re_within_PRB_alloc, dmrs_params->rbBitmap) - (start_Rb * CUPHY_N_TONES_PER_PRB);
    }
    int symbol_pos = (re_within_PRB_alloc_and_symbol_pos & 0xf);
    output_index += (all_Rbs_symbols * symbol_pos + re_within_PRB_alloc);
    if (csi_rs) {
        output_index += d_xtf_re_map[output_index];
    }
    return output_index;
}


template<uint8_t Tnl, bool csi_rs=false, bool precoding=false, uint8_t shift_bits=Tnl/2>
__device__ void QAM4_work_all_Nl_but_3(uint32_t CB_start_qam_per_layer, int EdivQm_bits,
                                       const PdschDmrsParams* __restrict__ dmrs_params, const PdschUeGrpParams* __restrict__ ue_grp_params, int rounded_Er_elements,
                                       __half2* __restrict__ modulation_output,
                                       uint16_t* __restrict__ d_xtf_re_map) {

     extern __shared__ uint32_t dl_rm_shmem[];
     int REs_per_OFDM_symbol =  dmrs_params->num_Rbs * CUPHY_N_TONES_PER_PRB;

     int all_Rbs_symbols = dmrs_params->num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
     int start_Rb = dmrs_params->start_Rb;
     uint32_t num_antenna_ports = dmrs_params->Np;

#if FLOAT_COMP
    float reciprocal_sqrt2 = 0.707106781186547f * dmrs_params->beta_qam;
#else
    __half reciprocal_sqrt2 = __hmul(hrsqrt(2), __float2half(dmrs_params->beta_qam)); //0.707106781186547;
#endif
    uint64_t data_symbol_loc = dmrs_params->data_sym_loc;
    uint16_t modified_dmrs_sym_loc = dmrs_params->dmrsCdmGrpsNoData1 ? dmrs_params->dmrs_sym_loc : DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG;

    if (dmrs_params->enablePrcdBf == 0) {

         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];
             for (int intra_index = 0; intra_index < 16; intra_index++) {
                uint32_t qam_value = (read_val >> (intra_index * 2)) & 0x03U;
                int tmp_layer_id = intra_index & (Tnl - 1);
                int qam_offset = 16 * i + intra_index;
                int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + (qam_offset >> shift_bits);
                if (qam_offset < EdivQm_bits) {
                   int layer_id = calculate_layer_id(dmrs_params->port_ids[tmp_layer_id], dmrs_params->n_scid, dmrs_params->nlAbove16);
                   uint32_t output_index = output_index_no_precoding<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                             REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                             data_symbol_loc, all_Rbs_symbols, d_xtf_re_map, layer_id,
                                                                             modified_dmrs_sym_loc);
                    __half2 tmp_val;
                    tmp_val.x = ((qam_value & 0x1) == 0) ? reciprocal_sqrt2 : -reciprocal_sqrt2;
                    tmp_val.y = ((qam_value & 0x2) == 0) ? reciprocal_sqrt2 : -reciprocal_sqrt2;
                    if (precoding) {
                        atomicAdd(&modulation_output[output_index], tmp_val);
                    } else { // No TB in this cell has precoding enabled, so no need for atomic updates
                        modulation_output[output_index] = tmp_val;
                    }

                }
             }
         }

    } else { // Precoding for this UE
         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];

             __half2 local_qam_output[MAX_DL_PORTS];

             for (int index = 0; index < 16/Tnl; index++) {

                 for (int tmp_layer_id = 0; tmp_layer_id < Tnl; tmp_layer_id++) {
                     int intra_index = index * Tnl + tmp_layer_id;
                     uint32_t qam_value = (read_val >> (intra_index * 2)) & 0x03U;

                     int qam_offset = 16 * i + intra_index;
    #if FLOAT_COMP
                     float2 tmp_val;
    #else
                     __half2 tmp_val;
    #endif

                     if (qam_offset < EdivQm_bits) {
                         tmp_val.x = ((qam_value & 0x1) == 0) ? reciprocal_sqrt2 : -reciprocal_sqrt2;
                         tmp_val.y = ((qam_value & 0x2) == 0) ? reciprocal_sqrt2 : -reciprocal_sqrt2;
                     } else { // Needed because I do the update in the end no matter what. So value should be 0.
                         tmp_val.x = 0;
                         tmp_val.y = 0;
                     }

                     #pragma unroll 1
                     for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                         __half2 matCoeff = dmrs_params->pmW[tmp_layer_id * num_antenna_ports + antenna_port];
#if FLOAT_COMP
                         float2 matCoeff2;
                         matCoeff2.x = matCoeff.x;
                         matCoeff2.y = matCoeff.y;
                         __half2 new_tmp_val = mult_float2(tmp_val, matCoeff2);
#else
                         __half2 new_tmp_val = mult_half2(tmp_val, matCoeff);
#endif
                         if (tmp_layer_id == 0) {
                             local_qam_output[antenna_port] = new_tmp_val;
                         } else {
                             local_qam_output[antenna_port] += new_tmp_val;
                         }
                      }
                  }

                  int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + ((16*i + index *Tnl) >> shift_bits);

                  uint32_t output_index = partial_output_index<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                       REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                       data_symbol_loc, all_Rbs_symbols, d_xtf_re_map,
                                                                       modified_dmrs_sym_loc);

                  #pragma unroll 1
                  for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                        uint32_t output_index_port_offset = all_Rbs_symbols * antenna_port * OFDM_SYMBOLS_PER_SLOT;
                        atomicAdd(&modulation_output[output_index + output_index_port_offset], local_qam_output[antenna_port]);
                  }
             }
         }
    }
}

template<bool csi_rs=false, bool precoding=false>
__device__ void QAM4_work_Nl_3(uint32_t CB_start_qam_per_layer, int EdivQm_bits,
                               const PdschDmrsParams* __restrict__ dmrs_params, const PdschUeGrpParams* __restrict__ ue_grp_params, int rounded_Er_elements,
                               __half2* __restrict__ modulation_output,
                               uint16_t* __restrict__ d_xtf_re_map) {

     extern __shared__ uint32_t dl_rm_shmem[];
     int Tnl = 3;
     int REs_per_OFDM_symbol =  dmrs_params->num_Rbs * CUPHY_N_TONES_PER_PRB;

     int all_Rbs_symbols = dmrs_params->num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
     int start_Rb = dmrs_params->start_Rb;
     uint32_t num_antenna_ports = dmrs_params->Np;

    //__half reciprocal_sqrt2 = __hmul(hrsqrt(2), __float2half(dmrs_params->beta_qam)); //0.707106781186547;
    float reciprocal_sqrt2 = 0.707106781186547f * dmrs_params->beta_qam;
    uint64_t data_symbol_loc = dmrs_params->data_sym_loc;
    uint16_t modified_dmrs_sym_loc = dmrs_params->dmrsCdmGrpsNoData1 ? dmrs_params->dmrs_sym_loc : DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG;

    if (dmrs_params->enablePrcdBf == 0) {

         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];
             int i_mod_3 = i % 3;

             for (int intra_index = 0; intra_index < 16; intra_index++) {
                uint32_t qam_value = (read_val >> (intra_index * 2)) & 0x03U;
                int tmp_layer_id = (16 * i_mod_3 + intra_index) % Tnl;
                int qams_offset = (i / 3) * 16  + (16 * i_mod_3 + intra_index) / Tnl;
                int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + qams_offset;
                if (qams_offset * Tnl  < EdivQm_bits) {
                   int layer_id = calculate_layer_id(dmrs_params->port_ids[tmp_layer_id], dmrs_params->n_scid, dmrs_params->nlAbove16);
                   uint32_t output_index = output_index_no_precoding<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                             REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                             data_symbol_loc, all_Rbs_symbols, d_xtf_re_map, layer_id,
                                                                             modified_dmrs_sym_loc);

                    __half2 tmp_val;
                    tmp_val.x = ((qam_value & 0x1) == 0) ? reciprocal_sqrt2 : -reciprocal_sqrt2;
                    tmp_val.y = ((qam_value & 0x2) == 0) ? reciprocal_sqrt2 : -reciprocal_sqrt2;
                    if (precoding) {
                        atomicAdd(&modulation_output[output_index], tmp_val);
                    } else { // No TB in this cell has precoding enabled, so no need for atomic updates
                        modulation_output[output_index] = tmp_val;
                    }

                }
             }
         }
    } else { // Separate just for initial proof of concept example
         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];
             int i_mod_3 = i % 3;

             __half2 local_qam_output[MAX_DL_PORTS];

             for (int index = 0; index < 6; index++) {

                 int start_layer_id = (index == 0) ? i_mod_3 : 0;
                 int end_layer_id = (index == 5) ? i_mod_3 + 1: Tnl;
                 for (int tmp_layer_id = start_layer_id; tmp_layer_id < end_layer_id; tmp_layer_id++) {

                     int intra_index = index * Tnl + tmp_layer_id - i_mod_3;
                     uint32_t qam_value = (read_val >> (intra_index * 2)) & 0x03U;
                     int qam_offset = (i / 3) * 16  + index + i_mod_3*5;

                     __half2 tmp_val;
                     if (qam_offset * Tnl  < EdivQm_bits) {
                         tmp_val.x = ((qam_value & 0x1) == 0) ? reciprocal_sqrt2 : -reciprocal_sqrt2;
                         tmp_val.y = ((qam_value & 0x2) == 0) ? reciprocal_sqrt2 : -reciprocal_sqrt2;
                     } else { // Needed because I do the update in the end no matter what. So value should be 0.
                         tmp_val.x = 0;
                         tmp_val.y = 0;
                     }

                     #pragma unroll 1
                     for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                         __half2 matCoeff = dmrs_params->pmW[tmp_layer_id * num_antenna_ports + antenna_port];
                         __half2 new_tmp_val = mult_half2(tmp_val, matCoeff);
                         if (tmp_layer_id == start_layer_id) {
                             local_qam_output[antenna_port] = new_tmp_val;
                         } else {
                             local_qam_output[antenna_port] += new_tmp_val;
                         }
                      }
                 }

                 int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + (i / 3) * 16  + index + i_mod_3*5;
                 uint32_t output_index = partial_output_index<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                      REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                      data_symbol_loc, all_Rbs_symbols, d_xtf_re_map,
                                                                      modified_dmrs_sym_loc);

                 #pragma unroll 1
                 for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                       uint32_t output_index_port_offset = all_Rbs_symbols * antenna_port * OFDM_SYMBOLS_PER_SLOT;
                       atomicAdd(&modulation_output[output_index + output_index_port_offset], local_qam_output[antenna_port]);
                 }

             }
         }
    }
}


template<uint8_t Tnl, bool csi_rs=false, bool precoding=false, uint8_t shift_bits=Tnl/2>
__device__ void QAM16_work_all_Nl_but_3(uint32_t CB_start_qam_per_layer, int EdivQm_bits,
                                        const PdschDmrsParams* __restrict__ dmrs_params, const PdschUeGrpParams* __restrict__ ue_grp_params, int rounded_Er_elements,
                                        __half2* __restrict__ modulation_output,
                                        uint16_t* __restrict__ d_xtf_re_map) {

     uint32_t num_antenna_ports = dmrs_params->Np;

     extern __shared__ uint32_t dl_rm_shmem[];
     int REs_per_OFDM_symbol =  dmrs_params->num_Rbs * CUPHY_N_TONES_PER_PRB;

     int all_Rbs_symbols = dmrs_params->num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
     int start_Rb = dmrs_params->start_Rb;

     __shared__ __half shmem_qam_16[8];
     if (threadIdx.x < 8) {
         shmem_qam_16[threadIdx.x] = (__half) (rev_qam_16_long[threadIdx.x] * dmrs_params->beta_qam);
     }
     __syncthreads();

    uint64_t data_symbol_loc = dmrs_params->data_sym_loc;
    uint16_t modified_dmrs_sym_loc = dmrs_params->dmrsCdmGrpsNoData1 ? dmrs_params->dmrs_sym_loc : DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG;

    if (dmrs_params->enablePrcdBf == 0) {

         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];

             for (int intra_index = 0; intra_index < 8; intra_index++) {
                uint32_t qam_value = (read_val >> (intra_index * 4)) & 0x0FU;
                int tmp_layer_id = intra_index & (Tnl - 1); // modulo Tnl which is 1, 2 or 4
                int qam_offset = 8 * i + intra_index;
                int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + (qam_offset >> shift_bits);
                if (qam_offset < EdivQm_bits) {
                    int layer_id = calculate_layer_id(dmrs_params->port_ids[tmp_layer_id], dmrs_params->n_scid, dmrs_params->nlAbove16);
                    uint32_t output_index = output_index_no_precoding<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                              REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                              data_symbol_loc, all_Rbs_symbols, d_xtf_re_map, layer_id,
                                                                              modified_dmrs_sym_loc);

                    if (precoding) {
                        atomicAdd(&modulation_output[output_index], make_complex<__half2>::create(shmem_qam_16[qam_value & 0x05],
                                                                                          shmem_qam_16[(qam_value >> 1) & 0x05]));
                    } else { // No TB in this cell has precoding enabled, so no need for atomic updates
                        modulation_output[output_index] = make_complex<__half2>::create(shmem_qam_16[qam_value & 0x05],
                                                                                        shmem_qam_16[(qam_value >> 1) & 0x05]);
                    }
                }
             }
        }
    } else {
         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];

             __half2 local_qam_output[MAX_DL_PORTS];
             for (int index = 0; index < 8/Tnl; index++) {

                 for (int tmp_layer_id = 0; tmp_layer_id < Tnl; tmp_layer_id++) {
                     int intra_index = index * Tnl + tmp_layer_id;
                     uint32_t qam_value = (read_val >> (intra_index * 4)) & 0x0FU;

                     int qam_offset = 8 * i + intra_index;
                     __half2 tmp_val  = (qam_offset < EdivQm_bits) ? \
                                         make_complex<__half2>::create(shmem_qam_16[qam_value & 0x05],
                                                                       shmem_qam_16[(qam_value >> 1) & 0x05]) :
                                         make_complex<__half2>::create(0, 0);

                     #pragma unroll 1
                     for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                         __half2 matCoeff = dmrs_params->pmW[tmp_layer_id * num_antenna_ports + antenna_port];
                         __half2 new_tmp_val = mult_half2(tmp_val, matCoeff);
                         if (tmp_layer_id == 0) {
                             local_qam_output[antenna_port] = new_tmp_val;
                         } else {
                             local_qam_output[antenna_port] += new_tmp_val;
                         }
                      }
                  }

                  int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + ((8*i + index *Tnl) >> shift_bits);

                  uint32_t output_index = partial_output_index<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                       REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                       data_symbol_loc, all_Rbs_symbols, d_xtf_re_map,
                                                                       modified_dmrs_sym_loc);

                  #pragma unroll 1
                  for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                        uint32_t output_index_port_offset = all_Rbs_symbols * antenna_port * OFDM_SYMBOLS_PER_SLOT;
                        atomicAdd(&modulation_output[output_index + output_index_port_offset], local_qam_output[antenna_port]);
                  }

              }
         }
    }
}

template<bool csi_rs=false, bool precoding=false>
__device__ void QAM16_work_Nl_3(uint32_t CB_start_qam_per_layer, int EdivQm_bits,
                                const PdschDmrsParams* __restrict__ dmrs_params, const PdschUeGrpParams* __restrict__ ue_grp_params, int rounded_Er_elements,
                                __half2* __restrict__ modulation_output,
                                uint16_t* __restrict__ d_xtf_re_map) {

     extern __shared__ uint32_t dl_rm_shmem[];
     int Tnl = 3;
     int REs_per_OFDM_symbol =  dmrs_params->num_Rbs * CUPHY_N_TONES_PER_PRB;

     int all_Rbs_symbols = dmrs_params->num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
     int start_Rb = dmrs_params->start_Rb;

     uint32_t num_antenna_ports = dmrs_params->Np;

     __shared__ __half shmem_qam_16[8];
     if (threadIdx.x < 8) {
         shmem_qam_16[threadIdx.x] = (__half) (rev_qam_16_long[threadIdx.x] * dmrs_params->beta_qam);
     }
     __syncthreads();
    uint64_t data_symbol_loc = dmrs_params->data_sym_loc;
    uint16_t modified_dmrs_sym_loc = dmrs_params->dmrsCdmGrpsNoData1 ? dmrs_params->dmrs_sym_loc : DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG;

    if (dmrs_params->enablePrcdBf == 0) {

         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];
             int i_mod_3 = i % 3;

             for (int intra_index = 0; intra_index < 8; intra_index++) {
                uint32_t qam_value = (read_val >> (intra_index * 4)) & 0x0FU;
                int tmp_layer_id = (8 * i_mod_3 + intra_index) % Tnl;
                int qams_offset = (i / 3) * 8 + (8 * i_mod_3 + intra_index) / Tnl;
                int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + qams_offset;
                if (qams_offset * Tnl <  EdivQm_bits) {
                    int layer_id = calculate_layer_id(dmrs_params->port_ids[tmp_layer_id], dmrs_params->n_scid, dmrs_params->nlAbove16);
                    uint32_t output_index = output_index_no_precoding<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                              REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                              data_symbol_loc, all_Rbs_symbols, d_xtf_re_map, layer_id,
                                                                              modified_dmrs_sym_loc);

                    if (precoding) {
                        atomicAdd(&modulation_output[output_index],  make_complex<__half2>::create(shmem_qam_16[qam_value & 0x05],
                                                                        shmem_qam_16[(qam_value >> 1) & 0x05]));
                    } else { // No TB in this cell has precoding enabled, so no need for atomic updates
                        modulation_output[output_index] = make_complex<__half2>::create(shmem_qam_16[qam_value & 0x05],
                                                                           shmem_qam_16[(qam_value >> 1) & 0x05]);
                    }
                }
             }
         }
    } else {
         uint8_t start_layer[3] = {0, 2, 1};
         uint8_t end_layer[3] = {2, 1, 3};

         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];
             int i_mod_3 = i % 3;
             int end_index = (i_mod_3 == 1) ? 4 : 3;

             __half2 local_qam_output[MAX_DL_PORTS];

             for (int index = 0; index < end_index; index++) {

                 int start_layer_id = (index == 0) ? start_layer[i_mod_3] : 0;
                 int end_layer_id = (index == end_index-1) ? end_layer[i_mod_3] : Tnl;
                 for (int tmp_layer_id = start_layer_id; tmp_layer_id < end_layer_id; tmp_layer_id++) {

                     int intra_index = index * Tnl + tmp_layer_id - start_layer[i_mod_3];
                     uint32_t qam_value = (read_val >> (intra_index * 4)) & 0x0FU;
                     int qam_offset = (i / 3) * 8  + index + i_mod_3*2;
                     if (i_mod_3 == 2) qam_offset += 1;

                     __half2 tmp_val;
                     if (qam_offset * Tnl  < EdivQm_bits) {
                         tmp_val = make_complex<__half2>::create(shmem_qam_16[qam_value & 0x05],
                                                                 shmem_qam_16[(qam_value >> 1) & 0x05]);
                     } else { // Needed because I do the update in the end no matter what. So value should be 0.
                         tmp_val.x = 0;
                         tmp_val.y = 0;
                     }

                     #pragma unroll 1
                     for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                         __half2 matCoeff = dmrs_params->pmW[tmp_layer_id * num_antenna_ports + antenna_port];
                         __half2 new_tmp_val = mult_half2(tmp_val, matCoeff);
                         if (tmp_layer_id == start_layer_id) {
                             local_qam_output[antenna_port] = new_tmp_val;
                         } else {
                             local_qam_output[antenna_port] += new_tmp_val;
                         }
                      }
                 }

                  int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + (i / 3) * 8  + index + i_mod_3*2;
                  if (i_mod_3 == 2) qam_in_num_qams_per_layer_per_TB += 1;

                  uint32_t output_index = partial_output_index<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                       REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                       data_symbol_loc, all_Rbs_symbols, d_xtf_re_map,
                                                                       modified_dmrs_sym_loc);

                  #pragma unroll 1
                  for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                        uint32_t output_index_port_offset = all_Rbs_symbols * antenna_port * OFDM_SYMBOLS_PER_SLOT;
                        atomicAdd(&modulation_output[output_index + output_index_port_offset], local_qam_output[antenna_port]);
                  }

             }
         }
    }
}


template<uint8_t Tnl, bool csi_rs=false, bool precoding=false>
__device__ void QAM64_work_all_Nl_but_3(uint32_t CB_start_qam_per_layer, int EdivQm_bits,
                                        const PdschDmrsParams* __restrict__ dmrs_params, const PdschUeGrpParams* __restrict__ ue_grp_params, int rounded_Er_elements,
                                        __half2* __restrict__ modulation_output,
                                        uint16_t* __restrict__ d_xtf_re_map) {

     extern __shared__ uint32_t dl_rm_shmem[];
     int REs_per_OFDM_symbol =  dmrs_params->num_Rbs * CUPHY_N_TONES_PER_PRB;

     int all_Rbs_symbols = dmrs_params->num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
     int start_Rb = dmrs_params->start_Rb;
     uint32_t num_antenna_ports = dmrs_params->Np;

     __shared__ __half shmem_qam_64[8];
     if (threadIdx.x < 8) {
        shmem_qam_64[threadIdx.x] = (__half) (rev_qam_64[threadIdx.x] * dmrs_params->beta_qam);
     }
     __syncthreads();

     uint8_t offset[3] = {0, 6, 11};
    uint64_t data_symbol_loc = dmrs_params->data_sym_loc;
    uint16_t modified_dmrs_sym_loc = dmrs_params->dmrsCdmGrpsNoData1 ? dmrs_params->dmrs_sym_loc : DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG;

    if (dmrs_params->enablePrcdBf == 0) {

         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];
             int i_mod_3 = i % 3;
             int max_qams = (i_mod_3 == 0) ? 6 : 5;

             if (i_mod_3 == 1) {
                 read_val >>= 4;
                 // Read 2 bits from the next element
                 read_val |= ((dl_rm_shmem[i+1] & 0x03U) << 28);
             }
             if (i_mod_3 == 2) {
                 read_val >>= 2;
             }

             for (int intra_index = 0; intra_index < max_qams; intra_index++) { // Can read at most 6 QAMs
                uint32_t qam_value = (read_val >> (intra_index * 6)) & 0x3FU;
                if ((i_mod_3 == 0) && (intra_index == 5)) {
                    // Read 4 bits from the next element
                    qam_value &= 0x03U;
                    qam_value |= ((dl_rm_shmem[i + 1] & 0x0FU) << 2);
                }
                int tmp_layer_id = ((offset[i_mod_3] + intra_index) % Tnl);
                int qams_offset = (i / 3) * (16 / Tnl) + (offset[i_mod_3] + intra_index)/ Tnl;

                int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + qams_offset;
                if (qams_offset * Tnl <  EdivQm_bits) {
                    int layer_id = calculate_layer_id(dmrs_params->port_ids[tmp_layer_id], dmrs_params->n_scid, dmrs_params->nlAbove16);
                    uint32_t output_index = output_index_no_precoding<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                              REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                              data_symbol_loc, all_Rbs_symbols, d_xtf_re_map, layer_id,
                                                                              modified_dmrs_sym_loc);
                    int x_index = map_index_6bits(qam_value);
                    int y_index = map_index_6bits(qam_value >> 1);

                    if (precoding) {
                        atomicAdd(&modulation_output[output_index], make_complex<__half2>::create(shmem_qam_64[x_index],
                                                                       shmem_qam_64[y_index]));
                    } else { // No TB in this cell has precoding enabled, so no need for atomic updates
                        modulation_output[output_index] = make_complex<__half2>::create(shmem_qam_64[x_index],
                                                                                        shmem_qam_64[y_index]);
                    }

                }
             }
         }
    } else {
         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];
             int i_mod_3 = i % 3;
             int max_qams = (i_mod_3 == 0) ? 6 : 5;

             if (i_mod_3 == 1) {
                 read_val >>= 4;
                 // Read 2 bits from the next element
                 read_val |= ((dl_rm_shmem[i+1] & 0x03U) << 28);
             }
             if (i_mod_3 == 2) {
                 read_val >>= 2;
             }

             for (int intra_index = 0; intra_index < max_qams; intra_index++) { // Can read at most 6 QAMs
                uint32_t qam_value = (read_val >> (intra_index * 6)) & 0x3FU;
                if ((i_mod_3 == 0) && (intra_index == 5)) {
                    // Read 4 bits from the next element
                    qam_value &= 0x03U;
                    qam_value |= ((dl_rm_shmem[i + 1] & 0x0FU) << 2);
                }
                int tmp_layer_id = ((offset[i_mod_3] + intra_index) % Tnl);
                int qams_offset = (i / 3) * (16 / Tnl) + (offset[i_mod_3] + intra_index)/ Tnl;

                int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + qams_offset;
                if (qams_offset * Tnl <  EdivQm_bits) {

                  uint32_t output_index = partial_output_index<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                       REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                       data_symbol_loc, all_Rbs_symbols, d_xtf_re_map,
                                                                       modified_dmrs_sym_loc);
                    int x_index = map_index_6bits(qam_value);
                    int y_index = map_index_6bits(qam_value >> 1);

                    __half2 tmp_val = make_complex<__half2>::create(shmem_qam_64[x_index],
                                                                    shmem_qam_64[y_index]);

                    #pragma unroll 1
                    for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                        __half2 matCoeff = dmrs_params->pmW[tmp_layer_id * num_antenna_ports + antenna_port];
                        uint32_t output_index_port_offset = all_Rbs_symbols * antenna_port * OFDM_SYMBOLS_PER_SLOT;
                        __half2 new_tmp_val = mult_half2(tmp_val, matCoeff);
                        atomicAdd(&modulation_output[output_index + output_index_port_offset], new_tmp_val); // FIXME inefficient. Initial proof of concept.
                    }

                }
             }
         }
    }
}


template<bool csi_rs=false, bool precoding=false>
__device__ void QAM64_work_Nl_3(uint32_t CB_start_qam_per_layer, int EdivQm_bits,
                                const PdschDmrsParams* __restrict__ dmrs_params, const PdschUeGrpParams* __restrict__ ue_grp_params, int rounded_Er_elements,
                                __half2* __restrict__ modulation_output,
                                uint16_t* __restrict__ d_xtf_re_map) {

     extern __shared__ uint32_t dl_rm_shmem[];
     int Tnl = 3;
     int REs_per_OFDM_symbol =  dmrs_params->num_Rbs * CUPHY_N_TONES_PER_PRB;

     int all_Rbs_symbols = dmrs_params->num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
     int start_Rb = dmrs_params->start_Rb;
     uint32_t num_antenna_ports = dmrs_params->Np;

     __shared__ __half shmem_qam_64[8];
     if (threadIdx.x < 8) {
        shmem_qam_64[threadIdx.x] = (__half) (rev_qam_64[threadIdx.x] * dmrs_params->beta_qam);
     }
     __syncthreads();

    if (dmrs_params->enablePrcdBf == 0) {

         uint8_t offset[9] = {0, 6, 11,
                              16, 22, 27,
                              32, 38, 43};
        uint64_t data_symbol_loc = dmrs_params->data_sym_loc;
        uint16_t modified_dmrs_sym_loc = dmrs_params->dmrsCdmGrpsNoData1 ? dmrs_params->dmrs_sym_loc : DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG;

         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];
             int i_mod_3 = i % 3;
             int i_mod_9 = i % 9;
             int max_qams = (i_mod_3 == 0) ? 6 : 5;

             if (i_mod_3 == 1) {
                 read_val >>= 4;
                 // Read 2 bits from the next element
                 read_val |= ((dl_rm_shmem[i+1] & 0x03U) << 28);
             }
             if (i_mod_3 == 2) {
                 read_val >>= 2;
             }

             for (int intra_index = 0; intra_index < max_qams; intra_index++) { // Can read at most 6 QAMs
                uint32_t qam_value = (read_val >> (intra_index * 6)) & 0x3FU;
                if ((i_mod_3 == 0) && (intra_index == 5)) {
                    // Read 4 bits from the next element
                    qam_value &= 0x03U;
                    qam_value |= ((dl_rm_shmem[i + 1] & 0x0FU) << 2);
                }
                int tmp_layer_id = ((offset[i_mod_9] + intra_index) % Tnl);
                int qams_offset = (i / 9) * 16 + (offset[i_mod_9] + intra_index)/ Tnl;

                int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + qams_offset;
                if (qams_offset * Tnl <  EdivQm_bits) {
                    int layer_id = calculate_layer_id(dmrs_params->port_ids[tmp_layer_id], dmrs_params->n_scid, dmrs_params->nlAbove16);
                    uint32_t output_index = output_index_no_precoding<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                              REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                              data_symbol_loc, all_Rbs_symbols, d_xtf_re_map, layer_id,
                                                                              modified_dmrs_sym_loc);

                    int x_index = map_index_6bits(qam_value);
                    int y_index = map_index_6bits(qam_value >> 1);

                    if (precoding) {
                        atomicAdd(&modulation_output[output_index], make_complex<__half2>::create(shmem_qam_64[x_index],
                                                                        shmem_qam_64[y_index]));
                    } else { // No TB in this cell has precoding enabled, so no need for atomic updates
                        modulation_output[output_index] = make_complex<__half2>::create(shmem_qam_64[x_index],
                                                                           shmem_qam_64[y_index]);
                    }
                }
             }
         }
    } else {
         uint8_t offset[9] = {0, 6, 11,
                              16, 22, 27,
                              32, 38, 43};
        uint64_t data_symbol_loc = dmrs_params->data_sym_loc;
        uint16_t modified_dmrs_sym_loc = dmrs_params->dmrsCdmGrpsNoData1 ? dmrs_params->dmrs_sym_loc : DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG;

         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];
             int i_mod_3 = i % 3;
             int i_mod_9 = i % 9;
             int max_qams = (i_mod_3 == 0) ? 6 : 5;

             if (i_mod_3 == 1) {
                 read_val >>= 4;
                 // Read 2 bits from the next element
                 read_val |= ((dl_rm_shmem[i+1] & 0x03U) << 28);
             }
             if (i_mod_3 == 2) {
                 read_val >>= 2;
             }

             for (int intra_index = 0; intra_index < max_qams; intra_index++) { // Can read at most 6 QAMs
                uint32_t qam_value = (read_val >> (intra_index * 6)) & 0x3FU;
                if ((i_mod_3 == 0) && (intra_index == 5)) {
                    // Read 4 bits from the next element
                    qam_value &= 0x03U;
                    qam_value |= ((dl_rm_shmem[i + 1] & 0x0FU) << 2);
                }
                int tmp_layer_id = ((offset[i_mod_9] + intra_index) % Tnl);
                int qams_offset = (i / 9) * 16 + (offset[i_mod_9] + intra_index)/ Tnl;

                int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + qams_offset;
                if (qams_offset * Tnl <  EdivQm_bits) {
                    uint32_t output_index = partial_output_index<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                         REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                         data_symbol_loc, all_Rbs_symbols, d_xtf_re_map,
                                                                         modified_dmrs_sym_loc);
                    int x_index = map_index_6bits(qam_value);
                    int y_index = map_index_6bits(qam_value >> 1);

                    __half2 tmp_val = make_complex<__half2>::create(shmem_qam_64[x_index],
                                                                    shmem_qam_64[y_index]);
                    #pragma unroll 1
                    for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                        __half2 matCoeff = dmrs_params->pmW[tmp_layer_id * num_antenna_ports + antenna_port];
                        uint32_t output_index_port_offset = all_Rbs_symbols * antenna_port * OFDM_SYMBOLS_PER_SLOT;
                        __half2 new_tmp_val = mult_half2(tmp_val, matCoeff);
                        atomicAdd(&modulation_output[output_index + output_index_port_offset], new_tmp_val); // FIXME inefficient. Initial proof of concept.
                    }

                }
             }
         }
    }
}

// "Output index" is the index of TF-grid by viewing it as an 1-D array, freq first, symbol second.
// start/numRB: only for a CB whose REs are contiguous in XTF grid
__device__ int calc_output_index_no_CSIRS_no_DmrsDataMux(const int RE_idx, const int start_Rb, const int all_Rbs_symbols, const int REs_per_OFDM_symbol, const uint64_t data_symbol_loc)
{
    int start_data_sym_idx        = RE_idx / REs_per_OFDM_symbol;
    int outout_idx_in_pdsch_alloc = RE_idx - start_data_sym_idx * REs_per_OFDM_symbol;
    int sym_idx                   = (data_symbol_loc >> (4 * start_data_sym_idx)) & 0xF;
    int start_output_idx          = (start_Rb * CUPHY_N_TONES_PER_PRB) + all_Rbs_symbols * sym_idx;
    return start_output_idx + outout_idx_in_pdsch_alloc;
}

// start/numRB: csirs possible, no dmrs data mux
__device__ int calc_output_index_no_DmrsDataMux(
    const uint16_t* __restrict__ d_xtf_re_map,
    const uint32_t* __restrict__ cumulative_skipped_REs, // needed by CSIRS/PTRS
    const uint64_t data_symbol_loc,
    const int      RE_idx,
    const int      start_Rb,
    const int      all_Rbs_symbols,
    const int      REs_per_OFDM_symbol)
{
    int potential_symbol = RE_idx / REs_per_OFDM_symbol; // data_sym_idx: 0...num_data_syms - 1
    while((potential_symbol + 1 < OFDM_SYMBOLS_PER_SLOT) &&
          (RE_idx >= ((potential_symbol + 1) * REs_per_OFDM_symbol - cumulative_skipped_REs[potential_symbol])))
    {
        potential_symbol += 1;
    }
    int      sym_idx             = (data_symbol_loc >> (4 * potential_symbol)) & 0xF;
    uint32_t start_output_idx    = (start_Rb * CUPHY_N_TONES_PER_PRB) + (all_Rbs_symbols * sym_idx);
    int      re_within_PRB_alloc = RE_idx - ((potential_symbol == 0) ? 0 : (potential_symbol * REs_per_OFDM_symbol - cumulative_skipped_REs[potential_symbol - 1]));
    uint32_t output_idx          = start_output_idx + re_within_PRB_alloc;
    uint16_t num_skipped_REs     = d_xtf_re_map[output_idx];
    if constexpr(device_debug_print_output_index)
    {
        if(threadIdx.x >= 110 && threadIdx.x <= 120 && blockIdx.y == 0 && blockIdx.x == 23)
        {
            printf("out_idx_generic: blk%d.%d th%d: RE_idx=%d, potential_data_sym_idx=%d, sym_idx=%d, "
                   "start_output_idx=%d, re_within_PRB_alloc=%d, output_idx=%d, num_skipped_REs=%d, "
                   "final_output_idx=%d\n",
                   blockIdx.x,
                   blockIdx.y,
                   threadIdx.x,
                   RE_idx,
                   potential_symbol,
                   sym_idx,
                   start_output_idx,
                   re_within_PRB_alloc,
                   output_idx,
                   num_skipped_REs,
                   output_idx + num_skipped_REs);
        }
    }
    return output_idx + num_skipped_REs;
}

template<bool SU_MIMO>
__device__ void pdsch_mod_precode_256qam_4layer_4port(
    const uint32_t* __restrict__ intlv_out,
    const __half2* __restrict__ W, // (port, layer), where port is 1st storage dim
    const uint16_t* __restrict__ d_xtf_re_map,
    const uint32_t* __restrict__ cumulative_skipped_REs,
    const PdschDmrsParams* __restrict__ dmrs_params,
    const uint32_t CB_start_qam_per_layer,
    const int      EdivQm_bits,
    __half2* __restrict__ modulation_output)
{
    constexpr int NUM_LAYERS = 4;
    constexpr int NUM_PORTS  = 4;

    int               REs_per_OFDM_symbol = dmrs_params->num_Rbs * CUPHY_N_TONES_PER_PRB;
    int               all_Rbs_symbols     = dmrs_params->num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
    int               start_Rb            = dmrs_params->start_Rb;
    uint64_t          data_symbol_loc     = dmrs_params->data_sym_loc;
    const uint32_t    port_stride         = all_Rbs_symbols * OFDM_SYMBOLS_PER_SLOT;
    const int         num_RE              = EdivQm_bits / NUM_LAYERS;
    const bool        has_csirs           = (cumulative_skipped_REs[dmrs_params->num_data_symbols - 1] > 0);
    __shared__ __half shmem_qam_256[16];
    if(threadIdx.x < 16)
    {
        shmem_qam_256[threadIdx.x] = (__half)(rev_qam_256[threadIdx.x] * dmrs_params->beta_qam);
    }
    __syncthreads();

    for(int i = threadIdx.x; i < num_RE; i += blockDim.x)
    {
        uint32_t     read_val = intlv_out[i];
        u128_half2x4 local_qam_output;
        local_qam_output.u128 = 0;
        for(int layer = 0; layer < NUM_LAYERS; layer++)
        {
            int      intra_index = layer;
            uint32_t qam_value   = (read_val >> (intra_index * 8)) & 0x0FFU;
            int      x_index     = map_index_8bits(qam_value);
            int      y_index     = map_index_8bits(qam_value >> 1);
            __half2  tmp_val     = make_complex<__half2>::create(shmem_qam_256[x_index], shmem_qam_256[y_index]);
            for(int port = 0; port < NUM_PORTS; port++)
            {
                __half2 matCoeff          = W[layer * NUM_PORTS + port];
                local_qam_output.h2[port] = __hcmadd(tmp_val, matCoeff, local_qam_output.h2[port]);
            }
        }

        uint32_t output_index{};
        if(has_csirs == false)
        {
            output_index = calc_output_index_no_CSIRS_no_DmrsDataMux(CB_start_qam_per_layer + i, start_Rb, all_Rbs_symbols, REs_per_OFDM_symbol, data_symbol_loc);
        }
        else
        {
            output_index = calc_output_index_no_DmrsDataMux(
                d_xtf_re_map,
                cumulative_skipped_REs,
                data_symbol_loc,
                CB_start_qam_per_layer + i,
                start_Rb,
                all_Rbs_symbols,
                REs_per_OFDM_symbol);
        }

        if constexpr(device_debug_print_output_index)
        {
            // to debug when a CB rides on a DMRS or CSI-RS symbol
            if(i >= 110 && i <= 120 && blockIdx.y == 0 && blockIdx.x == 23)
            {
                printf("after out_idx call: thblk x%d y%d i=%d: out_idx=%d, start_Rb: %d, CB+i=%d, REs_per_OFDMsym=%d, "
                       "data_sym_loc: 0x%lx, all_Rbs_sym=%d\n",
                       blockIdx.x,
                       blockIdx.y,
                       i,
                       output_index,
                       start_Rb,
                       CB_start_qam_per_layer + i,
                       REs_per_OFDM_symbol,
                       data_symbol_loc,
                       all_Rbs_symbols);
            }
        }
        
        if constexpr(SU_MIMO) {
            for(int port = 0; port < NUM_PORTS; port++) {
                modulation_output[output_index + port_stride * port] = local_qam_output.h2[port];
            }
        }
        else {
            for(int port = 0; port < NUM_PORTS; port++) {
                atomicAdd(&modulation_output[output_index + port_stride * port], local_qam_output.h2[port]);
            }
        }
    }
    __syncthreads();
}

template<bool SU_MIMO>
__device__ void pdsch_mod_precode_1024qam_4layer_4port(
    const uint32_t* __restrict__ intlv_out,
    const __half2* __restrict__ W,
    const uint16_t* __restrict__ d_xtf_re_map,
    const uint32_t* __restrict__ cumulative_skipped_REs,
    const PdschDmrsParams* __restrict__ dmrs_params,
    const uint32_t CB_start_qam_per_layer,
    const int      EdivQm_bits,
    __half2* __restrict__ modulation_output)
{
    constexpr int NUM_LAYERS = 4;
    constexpr int NUM_PORTS  = 4;
    constexpr int Qm         = CUPHY_QAM_1024;

    int               REs_per_OFDM_symbol = dmrs_params->num_Rbs * CUPHY_N_TONES_PER_PRB;
    int               all_Rbs_symbols     = dmrs_params->num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
    int               start_Rb            = dmrs_params->start_Rb;
    uint64_t          data_symbol_loc     = dmrs_params->data_sym_loc;
    const uint32_t    port_stride         = all_Rbs_symbols * OFDM_SYMBOLS_PER_SLOT;
    const int         num_RE              = EdivQm_bits / NUM_LAYERS;
    const bool        has_csirs           = (cumulative_skipped_REs[dmrs_params->num_data_symbols - 1] > 0);
    __shared__ __half shmem_qam_1024[32];
    if(threadIdx.x < 32)
    {
        shmem_qam_1024[threadIdx.x] = static_cast<__half>(rev_qam_1024[threadIdx.x] * dmrs_params->beta_qam);
    }
    __syncthreads();

    for(int i = threadIdx.x; i < num_RE; i += blockDim.x)
    {
        u128_half2x4 local_qam_output;
        local_qam_output.u128 = 0;
        const uint32_t bit_base = static_cast<uint32_t>(i) * static_cast<uint32_t>(NUM_LAYERS * Qm);
        for(int layer = 0; layer < NUM_LAYERS; layer++)
        {
            const uint32_t qam_value = extract_packed_10bits(intlv_out, bit_base + static_cast<uint32_t>(layer * Qm));
            const int      x_index   = map_index_10bits(qam_value);
            const int      y_index   = map_index_10bits(qam_value >> 1);
            __half2        tmp_val   = make_complex<__half2>::create(shmem_qam_1024[x_index], shmem_qam_1024[y_index]);
            for(int port = 0; port < NUM_PORTS; port++)
            {
                __half2 matCoeff          = W[layer * NUM_PORTS + port];
                local_qam_output.h2[port] = __hcmadd(tmp_val, matCoeff, local_qam_output.h2[port]);
            }
        }

        uint32_t output_index{};
        if(has_csirs == false)
        {
            output_index = calc_output_index_no_CSIRS_no_DmrsDataMux(CB_start_qam_per_layer + i, start_Rb, all_Rbs_symbols, REs_per_OFDM_symbol, data_symbol_loc);
        }
        else
        {
            output_index = calc_output_index_no_DmrsDataMux(
                d_xtf_re_map,
                cumulative_skipped_REs,
                data_symbol_loc,
                CB_start_qam_per_layer + i,
                start_Rb,
                all_Rbs_symbols,
                REs_per_OFDM_symbol);
        }

        if constexpr(SU_MIMO) {
            for(int port = 0; port < NUM_PORTS; port++) {
                modulation_output[output_index + port_stride * port] = local_qam_output.h2[port];
            }
        }
        else {
            for(int port = 0; port < NUM_PORTS; port++) {
                atomicAdd(&modulation_output[output_index + port_stride * port], local_qam_output.h2[port]);
            }
        }
    }
    __syncthreads();
}

// Scatter-read, contiguous-write. Inputs are placed in shared memory to avoid cache impact to other channels. 
__device__ void bit_interleave_256qam_rv0(
    const uint32_t* __restrict__ CB_ldpc_encoder_output,
    const int      Kd,
    const uint32_t F_val,
    const int      CB_Er,
    const int      num_QAM,
    uint32_t*      dl_rm_shmem)
{
    // Each batch packs 32 QAM symbols (executed by 1 warp), where "32" is from #threads in a warp.
    constexpr uint32_t Qm               = 8;
    uint8_t*           dst              = reinterpret_cast<uint8_t*>(dl_rm_shmem);
    const uint32_t     num_batches      = num_QAM / 32;
    const uint32_t     num_QAM_leftover = num_QAM % 32; // To avoid access out of bound (or ask encoder to pad, align up to multiple of 32Qm bits)
    const uint32_t     warp_id          = threadIdx.x / 32;
    const uint32_t     lane_id          = threadIdx.x % 32;
    const uint32_t     num_warps        = blockDim.x / 32;
    const uint32_t     src_bit_stride   = CB_Er / Qm;
    for(uint32_t batch = warp_id; batch < num_batches; batch += num_warps)
    {
        uint32_t src_bit_idx = batch * 32 + lane_id;
        uint8_t  b{};
#pragma unroll 8
        for(uint32_t q = 0; q < Qm; ++q)
        {
            // read_bit_idx skips filler bits if needed
            uint32_t read_bit_idx  = src_bit_idx + ((src_bit_idx >= Kd) ? F_val : 0);
            uint32_t word_idx      = read_bit_idx / 32;
            uint32_t bit_idx       = read_bit_idx % 32;
            uint8_t  extracted_bit = static_cast<uint8_t>((CB_ldpc_encoder_output[word_idx] >> bit_idx) & 1u);
            b |= (extracted_bit << q);
            src_bit_idx += src_bit_stride;
        }
        uint32_t sym_idx = batch * 32 + lane_id;
        dst[sym_idx]     = b;
    }
    if(threadIdx.x < num_QAM_leftover)
    {
        uint32_t batch       = num_batches;
        uint32_t src_bit_idx = batch * 32 + lane_id;
        uint8_t  b{};
#pragma unroll 8
        for(uint32_t q = 0; q < Qm; ++q)
        {
            uint32_t read_bit_idx  = src_bit_idx + ((src_bit_idx >= Kd) ? F_val : 0);
            uint32_t word_idx      = read_bit_idx / 32;
            uint32_t bit_idx       = read_bit_idx % 32;
            uint8_t  extracted_bit = static_cast<uint8_t>((CB_ldpc_encoder_output[word_idx] >> bit_idx) & 1u);
            b |= (extracted_bit << q);
            src_bit_idx += src_bit_stride;
        }
        uint32_t sym_idx = batch * 32 + lane_id;
        dst[sym_idx]     = b;
    }
    __syncthreads();
}

// Pack up to 32 consecutive 10-bit symbols with warp shuffles instead of atomicOr.
// A full batch is 320 bits = 10 uint32 words and is word-aligned (batch * 320 % 32 == 0).
// num_symbols < 32 (leftover) writes only ceil(num_symbols * 10 / 32) words; inactive
// lanes contribute zero so the last word is correctly padded.
__device__ void pack_warp_qam1024_symbols(uint32_t* dl_rm_shmem,
                                          uint32_t  batch_sym_base,
                                          uint16_t  ten_bits,
                                          uint32_t  num_symbols)
{
    constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;
    const uint32_t     lane_id   = threadIdx.x & 31U;
    const uint32_t     my_bits   = (lane_id < num_symbols) ? (static_cast<uint32_t>(ten_bits) & 0x3FFu) : 0u;
    const uint32_t     num_out_words = (num_symbols * CUPHY_QAM_1024 + 31u) >> 5;
    const uint32_t     dst_base      = (batch_sym_base * CUPHY_QAM_1024) >> 5;

    const int start      = static_cast<int>(lane_id * 32u);
    const int first_lane = start / static_cast<int>(CUPHY_QAM_1024);
    uint32_t  word       = 0u;
#pragma unroll
    for(int L = 0; L < 4; ++L)
    {
        int src_lane = first_lane + L;
        src_lane     = (src_lane < 0) ? 0 : ((src_lane > 31) ? 31 : src_lane);
        const uint32_t bits    = __shfl_sync(FULL_MASK, my_bits, src_lane);
        const int      src_use = first_lane + L;
        if(src_use >= 0 && src_use < 32)
        {
            const int bit_off = src_use * static_cast<int>(CUPHY_QAM_1024) - start;
            word |= (bit_off >= 0) ? (bits << bit_off) : (bits >> (-bit_off));
        }
    }
    if(lane_id < num_out_words)
    {
        dl_rm_shmem[dst_base + lane_id] = word;
    }
}

__device__ uint16_t interleave_one_1024qam_symbol(const uint32_t* __restrict__ CB_ldpc_encoder_output,
                                                  int                          src_bit_idx,
                                                  const int                    Kd,
                                                  const uint32_t               F_val,
                                                  const uint32_t               src_bit_stride)
{
    uint16_t b{};
#pragma unroll 10
    for(uint32_t q = 0; q < CUPHY_QAM_1024; ++q)
    {
        const uint32_t read_bit_idx  = static_cast<uint32_t>(src_bit_idx) + ((src_bit_idx >= Kd) ? F_val : 0u);
        const uint32_t word_idx      = read_bit_idx / 32u;
        const uint32_t bit_idx       = read_bit_idx % 32u;
        const uint16_t extracted_bit = static_cast<uint16_t>((CB_ldpc_encoder_output[word_idx] >> bit_idx) & 1u);
        b |= static_cast<uint16_t>(extracted_bit << q);
        src_bit_idx += static_cast<int>(src_bit_stride);
    }
    return b;
}

__device__ void bit_interleave_1024qam_rv0(
    const uint32_t* __restrict__ CB_ldpc_encoder_output,
    const int      Kd,
    const uint32_t F_val,
    const int      CB_Er,
    const int      num_QAM,
    uint32_t*      dl_rm_shmem)
{
    constexpr uint32_t Qm               = CUPHY_QAM_1024;
    const uint32_t     num_batches      = static_cast<uint32_t>(num_QAM) / 32u;
    const uint32_t     num_QAM_leftover = static_cast<uint32_t>(num_QAM) % 32u;
    const uint32_t     warp_id          = threadIdx.x / 32u;
    const uint32_t     lane_id          = threadIdx.x % 32u;
    const uint32_t     num_warps        = blockDim.x / 32u;
    const uint32_t     src_bit_stride   = static_cast<uint32_t>(CB_Er) / Qm;
    for(uint32_t batch = warp_id; batch < num_batches; batch += num_warps)
    {
        const int      src_bit_idx = static_cast<int>(batch * 32u + lane_id);
        const uint16_t b           = interleave_one_1024qam_symbol(
            CB_ldpc_encoder_output, src_bit_idx, Kd, F_val, src_bit_stride);
        pack_warp_qam1024_symbols(dl_rm_shmem, batch * 32u, b, 32u);
    }
    if(num_QAM_leftover != 0u && warp_id == 0u)
    {
        uint16_t b{};
        if(lane_id < num_QAM_leftover)
        {
            const int src_bit_idx = static_cast<int>(num_batches * 32u + lane_id);
            b                     = interleave_one_1024qam_symbol(
                CB_ldpc_encoder_output, src_bit_idx, Kd, F_val, src_bit_stride);
        }
        pack_warp_qam1024_symbols(dl_rm_shmem, num_batches * 32u, b, num_QAM_leftover);
    }
    __syncthreads();
}

// Reads the 32 bits starting at absolute bit position bit_pos out of a packed uint32_t bitstream
// (LSB-first within each word). May touch word (bit_pos >> 5) + 1, so the caller must stage one
// guard word beyond the last bit it asks for.
[[nodiscard]] __device__ __inline__ uint32_t read32_bits(const uint32_t* __restrict__ src, const uint32_t bit_pos)
{
    const uint32_t word_idx = bit_pos >> 5;
    const uint32_t r        = bit_pos & 31U;
    return (r == 0) ? src[word_idx] : __funnelshift_r(src[word_idx], src[word_idx + 1], r);
}

// Deletes the F_val LDPC filler bits living at [Kd, Kd + F_val) from the staged encoder output,
// producing a contiguous rate-matching input in dst. Doing this once per CB (~1 word per thread)
// replaces the per-bit "src_bit_idx >= Kd ? F_val : 0" test that bit_interleave_256qam_rv0 pays
// on every one of the 8 bits of every QAM symbol.
// rv0 fast path only: the interleaver reads exactly bits [0, CB_Er) of the compacted stream.
__device__ void compact_filler_bits(const uint32_t* __restrict__ src, // staged encoder output, fillers present
                                    uint32_t* __restrict__       dst, // compacted, needs (CB_Er + 31)/32 words
                                    const int                    Kd,
                                    const int                    F_val,
                                    const int                    CB_Er)
{
    const int num_words = (CB_Er + 31) / 32;
    // Word-aligned fast path. F % 32 == 0 implies Kd % 32 == 0 for BG1 Zc=384 (Kd = K - 2*Zc - F
    // and K - 2*Zc = 7680 is a multiple of 32). This is the most common case in practice, covering
    // ~42% of the (TB, CB) configurations across the PDSCH TVs in this tree. With both aligned no
    // word can straddle the boundary and no funnel shift is needed, so the pass collapses to a
    // copy with a constant word offset above Kd. The test is block-uniform, hoisted out of the
    // loop instead of being re-evaluated per word inside read32_bits.
    if((((F_val | Kd) & 31) == 0))
    {
        const int kd_word = Kd >> 5;
        const int f_words = F_val >> 5;
        for(int j = threadIdx.x; j < num_words; j += blockDim.x)
        {
            dst[j] = (j < kd_word) ? src[j] : src[j + f_words];
        }
    }
    else
    {
        for(int j = threadIdx.x; j < num_words; j += blockDim.x)
        {
            const int p = j * 32; // first output bit carried by this word
            uint32_t  w;
            if(p + 32 <= Kd) // wholly below the filler region: copy through
            {
                w = src[j];
            }
            else if(p >= Kd) // wholly above: the source is shifted up by F_val bits
            {
                w = read32_bits(src, static_cast<uint32_t>(p + F_val));
            }
            else // straddles Kd: low n bits come from below the fillers, the rest from above
            {
                const int n = Kd - p; // 0 < n < 32 here
                w           = (src[j] & ((1U << n) - 1U)) | (read32_bits(src, static_cast<uint32_t>(Kd + F_val)) << n);
            }
            dst[j] = w;
        }
    }
    __syncthreads();
}

// Nibble-granularity interleaver: same gather direction as the original (each output symbol
// collects one bit from each of the 8 taps), but coarsened from 1 bit to 4 bits per extraction.
//
// Each thread builds one 32-bit OUTPUT WORD = 4 consecutive QAM symbols 4W..4W+3. For tap q the
// 4 bits feeding those symbols are input bits [q*S + 4W, +4), and since S = CB_Er/8 is a multiple
// of 4 (CB_Er is a multiple of Nl*Qm = 32) this field is nibble-aligned and never straddles a
// word: one shift+mask extracts all 4 bits. The multiply-spread
//
//     (nib * 0x00204081) & 0x01010101        [0x00204081 = 1 + 2^7 + 2^14 + 2^21]
//
// moves nibble bit i to bit 8*i, i.e. tap q's bits land at bit q of the 4 output bytes after
// << q. The per-bit extract/insert of the original interleaver (2+2 ALU per bit) is thereby
// amortized over 4 symbols, and the spread multiply issues on the FMA pipe, which has headroom
// (the kernel is ALU-issue-bound). No cross-lane traffic, no carried state, and no leftover
// block: num_QAM is always a multiple of 4 here, so output words cover the CB exactly. The last
// read touches input bit CB_Er - 4 at most, so no guard word is needed.
//
// The per-word gold-sequence XOR is applied before the store rather than in a separate pass: the
// word is already in a register, so the fused XOR replaces a full read/xor/write pass over the
// interleaved stream.
__device__ void bit_interleave_256qam_rv0_nibble(
    const uint32_t* __restrict__ CB_rm_input, // filler-compacted
    const int      CB_Er,
    const int      num_QAM,
    uint32_t*      dl_rm_shmem,
    const uint32_t* __restrict__ CB_scrambling_vals,
    const uint32_t CB_remainder)
{
    const uint32_t S             = static_cast<uint32_t>(CB_Er) / 8; // == num_QAM
    const int      num_out_words = num_QAM / 4;
    for(int W = threadIdx.x; W < num_out_words; W += blockDim.x)
    {
        uint32_t out    = 0;
        uint32_t bitpos = 4U * static_cast<uint32_t>(W);
#pragma unroll
        for(int q = 0; q < 8; ++q)
        {
            const uint32_t nib = (CB_rm_input[bitpos >> 5] >> (bitpos & 31U)) & 0xFU;
            out |= ((nib * 0x00204081U) & 0x01010101U) << q;
            bitpos += S;
        }
        out ^= (CB_remainder == 0) ? CB_scrambling_vals[W]
                                   : ((CB_scrambling_vals[W] >> CB_remainder) |
                                      (CB_scrambling_vals[W + 1] << (32 - CB_remainder)));
        dl_rm_shmem[W] = out;
    }
    __syncthreads();
}

// Direct-gather twin of bit_interleave_256qam_rv0_nibble: reads the RAW staged encoder output
// (fillers still present) and applies the filler skip inline, so compact_filler_bits() and its
// destination buffer disappear entirely.
//
// Valid only when Kd and F_val are both multiples of 4 ("aligned"), which the host verifies for
// every TB before selecting this path. If valid, a 4-bit field starting at a multiple of 4 can
// never straddle the filler boundary, so one warp-uniform-free compare per tap suffices: 8 tests
// per output word (4 QAM symbols) instead of the 32 the original per-bit loop paid.
//
// The alignment follows from Zc being EVEN, and only from that. K' (payload + CB-CRC bits per CB)
// is always a multiple of 8, since TBS quantisation makes B = TBS + 24 divisible by 8*C. With
// K = 22*Zc (BG1) or 10*Zc (BG2), K, 2*Zc, F = K - K' and Kd = K - 2*Zc - F are all multiples of 4
// when Zc is even.
//
// So it is NOT universal: the odd lifting sizes Zc in {3, 5, 7, 9, 11, 13, 15} give K % 4 == 2
// (e.g. Zc = 3 -> K = 66), leaving Kd and F odd multiples of 2, and the host gate then selects the
// compaction fallback instead. They are rare, since these are the smallest lifting sizes, but
// they are legal and reachable, so do not delete the fallback. Measured: a PUSCH sweep of 124488 cases ({1,2} layers
// x 14 sym x 1..273 PRB x 1..2 DMRS x 1..2 cdmNoData) found 17 with F % 4 != 0, exactly the 17
// with odd Zc (0.014%).
__device__ void bit_interleave_256qam_rv0_nibble_direct_aligned(
    const uint32_t* __restrict__ CB_ldpc_encoder_output, // fillers present
    const int      Kd,
    const int      F_val,
    const int      CB_Er,
    const int      num_QAM,
    uint32_t*      dl_rm_shmem,
    const uint32_t* __restrict__ CB_scrambling_vals,
    const uint32_t CB_remainder)
{
    const uint32_t S             = static_cast<uint32_t>(CB_Er) / 8; // == num_QAM
    const int      num_out_words = num_QAM / 4;
    const uint32_t Kd_u          = static_cast<uint32_t>(Kd);
    const uint32_t F_u           = static_cast<uint32_t>(F_val);

    for(int W = threadIdx.x; W < num_out_words; W += blockDim.x)
    {
        uint32_t out    = 0;
        uint32_t bitpos = 4U * static_cast<uint32_t>(W);
#pragma unroll
        for(int q = 0; q < 8; ++q)
        {
            const uint32_t src_bitpos = bitpos + ((bitpos >= Kd_u) ? F_u : 0U);
            const uint32_t nib        = (CB_ldpc_encoder_output[src_bitpos >> 5] >> (src_bitpos & 31U)) & 0xFU;
            out |= ((nib * 0x00204081U) & 0x01010101U) << q;
            bitpos += S;
        }
        out ^= (CB_remainder == 0) ? CB_scrambling_vals[W]
                                   : ((CB_scrambling_vals[W] >> CB_remainder) |
                                      (CB_scrambling_vals[W + 1] << (32 - CB_remainder)));
        dl_rm_shmem[W] = out;
    }
    __syncthreads();
}

/* ---------------------------------------------------------------------------------------------
   Pre-optimisation reference implementation, retained deliberately.

   dl_rm_and_mod_precode_256qam_4layer_4port() below is the fast path as it stood before the
   nibble-interleaver work, kept as a correctness reference to diff behaviour against. It is NOT
   wired into any kernel and never executes.

   IMPORTANT if you ever re-wire it: it assumes the OLD shared-memory carve-up
       [interleaver out: rounded_Er_elements * MAX_DL_LAYERS_PER_TB][scrambling: +1]
   i.e. 5*rounded_emax + 1 words, whereas cuphySetupDlRateMatching now sizes the fast path as
       [staged encoder out][output][scrambling]  ~= 3*rounded_emax + max_filler + 2 words.
   Calling it under the current sizing would read and write out of bounds. Restore the old
   host-side sizing branch along with it.
   --------------------------------------------------------------------------------------------- */
__device__ void compute_pdsch_scrambling_seq(uint32_t  cinit_val,
                                             uint32_t  gold32_CB_start_output,
                                             int       rounded_Er_elements,
                                             uint32_t* CB_scrambling_vals) {
    constexpr int ELEMENT_BITS = 5;
    for(int i = threadIdx.x; i <= rounded_Er_elements; i += blockDim.x) {
        CB_scrambling_vals[i] = gold32(cinit_val, gold32_CB_start_output + (i << ELEMENT_BITS));
    }
}

__device__ void compute_pdsch_scrambling_seq_incremental(uint32_t  cinit_val,
                                                         uint32_t  gold32_CB_start_output,
                                                         int       rounded_Er_elements,
                                                         uint32_t* CB_scrambling_vals);

// RM fast path: 256qam, 4layer, 4port, rv0, no dmrs/data mux, no PTRS (phase-tracking reference symbols).
__device__ void dl_rm_and_mod_precode_256qam_4layer_4port(dlRateMatchingDescr_t* p_desc)
{
    [[maybe_unused]] constexpr bool enable_scrambling    = true;
    [[maybe_unused]] constexpr bool enable_layer_mapping = true;
    constexpr uint32_t              QM_VAL               = CUPHY_QAM_256;
    constexpr uint32_t              NUM_LAYERS           = 4;
    constexpr uint32_t              NUM_DL_PORTS         = 4;

    dlRateMatchingDescr_t& desc                        = *p_desc;
    const PdschPerTbParams* __restrict__ cfg_workspace = desc.cfg_workspace;
    const uint32_t          TB_id                      = blockIdx.y;
    const uint32_t          CB_id                      = blockIdx.x;
    const PdschPerTbParams* TB_params                  = &cfg_workspace[TB_id];
    if(CB_id >= TB_params->num_CBs)
    {
        return;
    }
    
    const uint32_t emax                                 = desc.emax;
    const int      ELEMENT_SIZE                         = 32;                                                // element = uint32_t
    const int      ELEMENT_BITS                         = 5;                                                 // log2(ELEMENT_SIZE)
    const uint32_t TB_start                             = desc.d_TB_start_offset_array[TB_id];               //w.r.t ldpc_encoder_output
    uint32_t       rounded_N                            = round_up_to_next((int)TB_params->N, ELEMENT_SIZE); // N should be divisible by 32 for LDPC encoder's output.
    uint32_t       CB_start_input                       = (TB_start + CB_id * rounded_N) >> ELEMENT_BITS;
    const uint32_t* __restrict__ CB_ldpc_encoder_output = desc.d_rate_matching_input + CB_start_input;
    const int rounded_Er_elements                       = emax >> ELEMENT_BITS;

    constexpr int   NlQm          = (int)NUM_LAYERS * 8; // 256QAM 4-layer
    const int       ue_grp_idx_e  = desc.d_params[TB_id].ueGrp_idx;
    const int       num_data_syms = (int)desc.d_params[TB_id].num_data_symbols;
    const int       num_CSIRS_REs = (int)desc.d_ue_grp_params[ue_grp_idx_e].cumulative_skipped_REs[num_data_syms - 1];
    const int       C             = (int)TB_params->num_CBs;
    const int       num_REs       = (int)TB_params->max_REs - num_CSIRS_REs;
    const int       q             = num_REs / C;
    const int       m             = num_REs - q * C;
    const int       num_small_CBs = C - m;
    const int       E_small       = q * NlQm;
    const int       E_big         = (C == 1) ? E_small : (q + 1) * NlQm;
    const bool small_CB               = (CB_id < num_small_CBs);
    const int  CB_Er                  = small_CB ? E_small : E_big;
    const int  EdivQm                 = CB_Er / 8;
    const int  F_val                  = TB_params->F;
    const int  Kd                     = TB_params->K - 2 * TB_params->Zc - F_val;
    const int  CB_start_qam           = CB_id * EdivQm - (small_CB ? 0 : num_small_CBs * NUM_LAYERS);
    const int  gold32_CB_start_output = CB_start_qam * QM_VAL;

    /* - The first rounded_Er_elements: NUM_LAYERS * rounded_Er_element (layer mapping)
       - Then the scrambling sequence*/
    extern __shared__ uint32_t intlv_out[];
    uint32_t*                  CB_scrambling_vals = (uint32_t*)&intlv_out[rounded_Er_elements * NUM_LAYERS];
    __shared__ __half2         W[NUM_LAYERS * NUM_DL_PORTS]; //W(port, layer), where port is 1st storage dim

    // asyncopy: devMem => sharedMem (1) encoder out (2) precoding matrix W(port, layer), where port is 1st storage dim
    uint32_t* const enc_out_shmem = intlv_out + rounded_Er_elements;
    for(int i = threadIdx.x; i < (CB_Er + F_val + 31) / 32; i += blockDim.x)
    {
        __pipeline_memcpy_async(enc_out_shmem + i, CB_ldpc_encoder_output + i, sizeof(uint32_t)); // 8 and 16 bytes also possible (access out of bound risk for rv > 0?)
    }
    const int num_ports   = desc.d_params[TB_id].Np;
    const int num_W_elems = (int)NUM_LAYERS * num_ports;
    for(int i = threadIdx.x; i < num_W_elems; i += blockDim.x)
    {
        __half2* src_ptr = (desc.d_params[TB_id].pmW);
        __pipeline_memcpy_async(W + i, src_ptr + i, sizeof(__half2));
    }
    __pipeline_commit();

    // do something while waiting for data from device memory
    compute_pdsch_scrambling_seq(TB_params->cinit, gold32_CB_start_output, rounded_Er_elements, CB_scrambling_vals);
    __syncthreads();

    __pipeline_wait_prior(0);
    __syncthreads();
    bit_interleave_256qam_rv0(enc_out_shmem, Kd, F_val, CB_Er, EdivQm, intlv_out);

    // scrambling: shared mem in & out, in-place. Each thread scrambles 32 bits.
    __syncthreads();
    uint32_t CB_remainder = gold32_CB_start_output & 31;
    if(CB_remainder == 0)
    {
        for(int i = threadIdx.x; i < rounded_Er_elements; i += blockDim.x)
        {
            intlv_out[i] = intlv_out[i] ^ CB_scrambling_vals[i];
        }
    }
    else
    {
        for(int i = threadIdx.x; i < rounded_Er_elements; i += blockDim.x)
        {
            intlv_out[i] = intlv_out[i] ^ ((CB_scrambling_vals[i] >> CB_remainder) | (CB_scrambling_vals[i + 1] << (32 - CB_remainder)));
        }
    }

    const int       ue_grp_idx             = desc.d_params[TB_id].ueGrp_idx;
    __half2*        modulation_output      = (__half2*)desc.d_params[TB_id].cell_output_tensor_addr;
    const uint32_t  CB_start_qam_per_layer = CB_start_qam / NUM_LAYERS;
    const uint16_t* cell_xtf_re_map        = (uint16_t*)desc.temp_xtf_re_map + desc.d_params[TB_id].cell_index_in_cell_group * (desc.max_PRB_BWP * OFDM_SYMBOLS_PER_SLOT * CUPHY_N_TONES_PER_PRB + OFDM_SYMBOLS_PER_SLOT);

    const bool su_mimo = desc.d_params[TB_id].su_mimo;
    if(su_mimo) {
        pdsch_mod_precode_256qam_4layer_4port<true>(intlv_out, W,
                                                    cell_xtf_re_map,                                         // for csirs RM (prepared by 3 csirsPrep kernels)
                                                    desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs, // for csirs RM (prepared by 3 csirsPrep kernels)
                                                    &desc.d_params[TB_id],
                                                    CB_start_qam_per_layer,
                                                    EdivQm,
                                                    modulation_output);
    } else {
        pdsch_mod_precode_256qam_4layer_4port<false>(intlv_out, W,
                                                     cell_xtf_re_map,
                                                     desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs,
                                                     &desc.d_params[TB_id],
                                                     CB_start_qam_per_layer,
                                                     EdivQm,
                                                     modulation_output);
    }
}

// RM fast path: 1024qam, 4layer, 4port, rv0, no dmrs/data mux, no PTRS.
__device__ void dl_rm_and_mod_precode_1024qam_4layer_4port(dlRateMatchingDescr_t* p_desc)
{
    constexpr uint32_t QM_VAL      = CUPHY_QAM_1024;
    constexpr uint32_t NUM_LAYERS  = 4;
    constexpr uint32_t NUM_DL_PORTS = 4;

    dlRateMatchingDescr_t& desc                        = *p_desc;
    const PdschPerTbParams* __restrict__ cfg_workspace = desc.cfg_workspace;
    const uint32_t          TB_id                      = blockIdx.y;
    const uint32_t          CB_id                      = blockIdx.x;
    const PdschPerTbParams* TB_params                  = &cfg_workspace[TB_id];
    if(CB_id >= TB_params->num_CBs)
    {
        return;
    }

    const uint32_t emax                                 = desc.emax;
    const int      ELEMENT_SIZE                         = 32;
    const int      ELEMENT_BITS                         = 5;
    const uint32_t TB_start                             = desc.d_TB_start_offset_array[TB_id];
    uint32_t       rounded_N                            = round_up_to_next((int)TB_params->N, ELEMENT_SIZE);
    uint32_t       CB_start_input                       = (TB_start + CB_id * rounded_N) >> ELEMENT_BITS;
    const uint32_t* __restrict__ CB_ldpc_encoder_output = desc.d_rate_matching_input + CB_start_input;
    const int packed_Er_words                           = (static_cast<int>(emax) + ELEMENT_SIZE - 1) >> ELEMENT_BITS;

    constexpr int   NlQm          = (int)NUM_LAYERS * CUPHY_QAM_1024;
    const int       ue_grp_idx_e  = desc.d_params[TB_id].ueGrp_idx;
    const int       num_data_syms = (int)desc.d_params[TB_id].num_data_symbols;
    const int       num_CSIRS_REs = (int)desc.d_ue_grp_params[ue_grp_idx_e].cumulative_skipped_REs[num_data_syms - 1];
    const int       C             = (int)TB_params->num_CBs;
    const int       num_REs       = (int)TB_params->max_REs - num_CSIRS_REs;
    const int       q             = num_REs / C;
    const int       m             = num_REs - q * C;
    const int       num_small_CBs = C - m;
    const int       E_small       = q * NlQm;
    const int       E_big         = (C == 1) ? E_small : (q + 1) * NlQm;
    const bool small_CB               = (CB_id < num_small_CBs);
    const int  CB_Er                  = small_CB ? E_small : E_big;
    const int  EdivQm                 = CB_Er / CUPHY_QAM_1024;
    const int  F_val                  = TB_params->F;
    const int  Kd                     = TB_params->K - 2 * TB_params->Zc - F_val;
    const int  CB_start_qam           = CB_id * EdivQm - (small_CB ? 0 : num_small_CBs * NUM_LAYERS);
    const int  gold32_CB_start_output = CB_start_qam * QM_VAL;

    extern __shared__ uint32_t intlv_out[];
    uint32_t*                  CB_scrambling_vals = &intlv_out[packed_Er_words * NUM_LAYERS];
    __shared__ __half2         W[NUM_LAYERS * NUM_DL_PORTS];

    uint32_t* const enc_out_shmem = intlv_out + packed_Er_words;
    for(int i = threadIdx.x; i < (CB_Er + F_val + 31) / 32; i += blockDim.x)
    {
        __pipeline_memcpy_async(enc_out_shmem + i, CB_ldpc_encoder_output + i, sizeof(uint32_t));
    }
    const int num_ports   = desc.d_params[TB_id].Np;
    const int num_W_elems = (int)NUM_LAYERS * num_ports;
    for(int i = threadIdx.x; i < num_W_elems; i += blockDim.x)
    {
        __half2* src_ptr = (desc.d_params[TB_id].pmW);
        __pipeline_memcpy_async(W + i, src_ptr + i, sizeof(__half2));
    }
    __pipeline_commit();

    compute_pdsch_scrambling_seq_incremental(TB_params->cinit, gold32_CB_start_output, packed_Er_words, CB_scrambling_vals);
    for(int i = threadIdx.x; i < packed_Er_words; i += blockDim.x)
    {
        intlv_out[i] = 0;
    }
    __syncthreads();

    __pipeline_wait_prior(0);
    __syncthreads();
    bit_interleave_1024qam_rv0(enc_out_shmem, Kd, F_val, CB_Er, EdivQm, intlv_out);

    __syncthreads();
    uint32_t CB_remainder = gold32_CB_start_output & 31;
    if(CB_remainder == 0)
    {
        for(int i = threadIdx.x; i < packed_Er_words; i += blockDim.x)
        {
            intlv_out[i] = intlv_out[i] ^ CB_scrambling_vals[i];
        }
    }
    else
    {
        for(int i = threadIdx.x; i < packed_Er_words; i += blockDim.x)
        {
            intlv_out[i] = intlv_out[i] ^ ((CB_scrambling_vals[i] >> CB_remainder) | (CB_scrambling_vals[i + 1] << (32 - CB_remainder)));
        }
    }

    const int       ue_grp_idx             = desc.d_params[TB_id].ueGrp_idx;
    __half2*        modulation_output      = (__half2*)desc.d_params[TB_id].cell_output_tensor_addr;
    const uint32_t  CB_start_qam_per_layer = CB_start_qam / NUM_LAYERS;
    const uint16_t* cell_xtf_re_map        = (uint16_t*)desc.temp_xtf_re_map + desc.d_params[TB_id].cell_index_in_cell_group * (desc.max_PRB_BWP * OFDM_SYMBOLS_PER_SLOT * CUPHY_N_TONES_PER_PRB + OFDM_SYMBOLS_PER_SLOT);

    const bool su_mimo = desc.d_params[TB_id].su_mimo;
    if(su_mimo) {
        pdsch_mod_precode_1024qam_4layer_4port<true>(intlv_out, W,
                                                     cell_xtf_re_map,
                                                     desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs,
                                                     &desc.d_params[TB_id],
                                                     CB_start_qam_per_layer,
                                                     EdivQm,
                                                     modulation_output);
    } else {
        pdsch_mod_precode_1024qam_4layer_4port<false>(intlv_out, W,
                                                      cell_xtf_re_map,
                                                      desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs,
                                                      &desc.d_params[TB_id],
                                                      CB_start_qam_per_layer,
                                                      EdivQm,
                                                      modulation_output);
    }
}

// Generates the per-CB PDSCH scrambling sequence.
//
// A strided one-word-per-thread loop would pay a full gold32() polynomial jump for EVERY word.
// Here a small, fixed set of threads each own a CONTIGUOUS chunk, so each pays one jump at its
// chunk head and then advances both Gold LFSRs 32 bits per word. For the 4T4R fast geometry that
// turns ~272 jumps per CB into 32 jumps plus ~240 cheap advances.
//
// Fewer threads participate, but this runs in the shadow of the encoder-output async copy
// (between __pipeline_commit() and __pipeline_wait_prior()), so the idle threads are waiting on
// memory anyway.
__device__ void compute_pdsch_scrambling_seq_incremental(uint32_t  cinit_val,
                                                         uint32_t  gold32_CB_start_output,
                                                         int       rounded_Er_elements,
                                                         uint32_t* CB_scrambling_vals) {
    constexpr int ELEMENT_BITS           = 5;
    constexpr int SCRAMBLING_SEQ_THREADS = 32;
    static_assert(NUM_FUSED_DL_RM_FAST_THREADS >= SCRAMBLING_SEQ_THREADS,
                  "compute_pdsch_scrambling_seq_incremental only has threadIdx.x < "
                  "SCRAMBLING_SEQ_THREADS participate; if the launching block ever has fewer "
                  "threads, CB_scrambling_vals' tail is left uninitialized");
    const int     num_words              = rounded_Er_elements + 1;
    const int     chunk_words            = (num_words + SCRAMBLING_SEQ_THREADS - 1) / SCRAMBLING_SEQ_THREADS;
    const int     begin                  = static_cast<int>(threadIdx.x) * chunk_words;

    if(threadIdx.x < SCRAMBLING_SEQ_THREADS && begin < num_words)
    {
        const int      end        = ((begin + chunk_words) < num_words) ? (begin + chunk_words) : num_words;
        const uint32_t base_word  = gold32_CB_start_output >> ELEMENT_BITS;
        const uint32_t seed_state = gold32_seed2_state(cinit_val);
        uint32_t       state1;
        uint32_t       state2;
        gold32_init_word_states(seed_state, base_word + static_cast<uint32_t>(begin), state1, state2);
        for(int i = begin; i < end; ++i)
        {
            CB_scrambling_vals[i] = gold32_advance_word(state1, state2);
        }
    }
}

template<uint8_t Tnl, bool csi_rs=false, bool precoding=false, uint8_t shift_bits=Tnl/2>
__device__ void QAM256_work_all_Nl_but_3(uint32_t CB_start_qam_per_layer, int EdivQm_bits,
                                         const PdschDmrsParams* __restrict__ dmrs_params, const PdschUeGrpParams* __restrict__ ue_grp_params, int rounded_Er_elements,
                                         __half2* __restrict__ modulation_output,
                                         uint16_t* __restrict__ d_xtf_re_map, __half2* shmem_matrix) {

     int32_t num_antenna_ports = dmrs_params->Np;
     __builtin_assume(num_antenna_ports <= MAX_DL_PORTS);

     extern __shared__ uint32_t dl_rm_shmem[];
     int REs_per_OFDM_symbol =  dmrs_params->num_Rbs * CUPHY_N_TONES_PER_PRB;

     int all_Rbs_symbols = dmrs_params->num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
     int start_Rb = dmrs_params->start_Rb;

    __shared__ __half  shmem_qam_256[16];
    if (threadIdx.x < 16) {
        shmem_qam_256[threadIdx.x] = (__half) (rev_qam_256[threadIdx.x] * dmrs_params->beta_qam);
    }
    uint64_t data_symbol_loc = dmrs_params->data_sym_loc;
    uint16_t modified_dmrs_sym_loc = dmrs_params->dmrsCdmGrpsNoData1 ? dmrs_params->dmrs_sym_loc : DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG;

    __pipeline_wait_prior(0);
    __syncthreads();

    if (dmrs_params->enablePrcdBf == 0) {

         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];
             for (int intra_index = 0; intra_index < 4; intra_index++) {
                uint32_t qam_value = (read_val >> (intra_index * 8)) & 0x0FFU;
                int tmp_layer_id = intra_index & (Tnl - 1);
                int qams_offset = i * 4 + intra_index;
                int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + (qams_offset >> shift_bits);
                if (qams_offset < EdivQm_bits) {
                    int layer_id = calculate_layer_id(dmrs_params->port_ids[tmp_layer_id], dmrs_params->n_scid, dmrs_params->nlAbove16);
                    uint32_t output_index = output_index_no_precoding<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                              REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                              data_symbol_loc, all_Rbs_symbols, d_xtf_re_map, layer_id,
                                                                              modified_dmrs_sym_loc);

                    int x_index = map_index_8bits(qam_value);
                    int y_index = map_index_8bits(qam_value >> 1);

                    if (precoding) {
                        atomicAdd(&modulation_output[output_index],  make_complex<__half2>::create(shmem_qam_256[x_index],
                                                                        shmem_qam_256[y_index]));
                    } else { // No TB in this cell has precoding enabled, so no need for atomic updates
                        modulation_output[output_index] = make_complex<__half2>::create(shmem_qam_256[x_index],
                                                                        shmem_qam_256[y_index]);
                    }

                }
             }
         }
    } else {
        if (num_antenna_ports == 4) { // Code avoids use of local memory for local_qam_output as in else clause

                 for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
                     uint32_t read_val = dl_rm_shmem[i];

                     for (int index = 0; index < 4/Tnl; index++) {
                         u128_half2x4 local_qam_output;
                         local_qam_output.u128 = 0;

                         for (int tmp_layer_id = 0; tmp_layer_id < Tnl; tmp_layer_id++) {
                             int intra_index = index * Tnl + tmp_layer_id;
                             uint32_t qam_value = (read_val >> (intra_index * 8)) & 0x0FFU;
                             int qams_offset = i * 4 + intra_index;

                             int x_index = map_index_8bits(qam_value);
                             int y_index = map_index_8bits(qam_value >> 1);

                             __half2 tmp_val = (qams_offset < EdivQm_bits) ? \
                                                make_complex<__half2>::create(shmem_qam_256[x_index],
                                                                              shmem_qam_256[y_index]) :
                                                make_complex<__half2>::create(0, 0);

                             // Since num_antenna_ports is 4, manually unroll the loop over num_antenna_ports
        #if 1
                             __half2 matCoeff = shmem_matrix[tmp_layer_id * 4 + 0];
                             local_qam_output.h2[0] = __hcmadd(tmp_val, matCoeff,  local_qam_output.h2[0]);

                             matCoeff = shmem_matrix[tmp_layer_id * 4 + 1];
                             local_qam_output.h2[1] = __hcmadd(tmp_val, matCoeff, local_qam_output.h2[1]);

                             matCoeff = shmem_matrix[tmp_layer_id * 4 + 2];
                             local_qam_output.h2[2] = __hcmadd(tmp_val, matCoeff, local_qam_output.h2[2]);

                             matCoeff = shmem_matrix[tmp_layer_id * 4 + 3];
                             local_qam_output.h2[3] = __hcmadd(tmp_val, matCoeff, local_qam_output.h2[3]);
        #else
                             // compiler does the single 128-bit load from shared memory, so this else is not strictly needed
                             uint4_half2x4 matCoeffs;
                             matCoeffs.u4 = shmem_matrix[tmp_layer_id * 4];
                             __half2 new_tmp_val = mult_half2(tmp_val, matCoeffs.h2[0]);
                             local_qam_output.h2[0] += new_tmp_val;

                             new_tmp_val = mult_half2(tmp_val, matCoeff.h2[1]);
                             local_qam_output.h2[1] += new_tmp_val;

                             new_tmp_val = mult_half2(tmp_val, matCoeff.h2[2]);
                             local_qam_output.h2[2] += new_tmp_val;

                             new_tmp_val = mult_half2(tmp_val, matCoeff.h2[3]);
                             local_qam_output.h2[3] += new_tmp_val;
        #endif
                         }

                         int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + ((4*i + index *Tnl) >> shift_bits);
                         uint32_t output_index = partial_output_index<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                              REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                              data_symbol_loc, all_Rbs_symbols, d_xtf_re_map,
                                                                              modified_dmrs_sym_loc);

                         // Manually unrolled loop over the four num_antenna_ports
                         atomicAdd(&modulation_output[output_index + all_Rbs_symbols * OFDM_SYMBOLS_PER_SLOT * 0], local_qam_output.h2[0]);
                         atomicAdd(&modulation_output[output_index + all_Rbs_symbols * OFDM_SYMBOLS_PER_SLOT * 1], local_qam_output.h2[1]);
                         atomicAdd(&modulation_output[output_index + all_Rbs_symbols * OFDM_SYMBOLS_PER_SLOT * 2], local_qam_output.h2[2]);
                         atomicAdd(&modulation_output[output_index + all_Rbs_symbols * OFDM_SYMBOLS_PER_SLOT * 3], local_qam_output.h2[3]);

                     }
                 } // end of loop over rounded_Er_elements
        } else { // number of antenna ports != 4; using local memory
                 for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
                     uint32_t read_val = dl_rm_shmem[i];
                     __half2 local_qam_output[MAX_DL_PORTS];

                     for (int index = 0; index < 4/Tnl; index++) {

                         for (int tmp_layer_id = 0; tmp_layer_id < Tnl; tmp_layer_id++) {
                             int intra_index = index * Tnl + tmp_layer_id;
                             uint32_t qam_value = (read_val >> (intra_index * 8)) & 0x0FFU;
                             int qams_offset = i * 4 + intra_index;

                             int x_index = map_index_8bits(qam_value);
                             int y_index = map_index_8bits(qam_value >> 1);

                             __half2 tmp_val = (qams_offset < EdivQm_bits) ? \
                                                make_complex<__half2>::create(shmem_qam_256[x_index],
                                                                              shmem_qam_256[y_index]) :
                                                make_complex<__half2>::create(0, 0);

                             #pragma unroll 1
                             for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                                 //Currently loading the precoding matrix from shared memory instead global
                                 //__half2 matCoeff = dmrs_params->pmW[tmp_layer_id * num_antenna_ports + antenna_port];
                                 __half2 matCoeff = shmem_matrix[tmp_layer_id * num_antenna_ports + antenna_port];
                                 __half2 new_tmp_val = mult_half2(tmp_val, matCoeff);
                                 if (tmp_layer_id == 0) {
                                     local_qam_output[antenna_port] = new_tmp_val;
                                 } else {
                                     local_qam_output[antenna_port] += new_tmp_val;
                                 }
                             }
                         }

                         int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + ((4*i + index *Tnl) >> shift_bits);
                         uint32_t output_index = partial_output_index<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                              REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                              data_symbol_loc, all_Rbs_symbols, d_xtf_re_map,
                                                                              modified_dmrs_sym_loc);

                         #pragma unroll 1
                         for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                             uint32_t output_index_port_offset = all_Rbs_symbols * antenna_port * OFDM_SYMBOLS_PER_SLOT;
                             atomicAdd(&modulation_output[output_index + output_index_port_offset], local_qam_output[antenna_port]);
                         }
                     }
                 }
        } // end of else clause for num_antenna_ports
    }
}



template<bool csi_rs=false, bool precoding=false>
__device__ void QAM256_work_Nl_3(uint32_t CB_start_qam_per_layer, int EdivQm_bits,
                                 const PdschDmrsParams* __restrict__ dmrs_params, const PdschUeGrpParams* __restrict__ ue_grp_params, int rounded_Er_elements,
                                 __half2* __restrict__ modulation_output,
                                uint16_t* __restrict__ d_xtf_re_map) {

    extern __shared__ uint32_t dl_rm_shmem[];
    const int Tnl = 3;
    int REs_per_OFDM_symbol =  dmrs_params->num_Rbs * CUPHY_N_TONES_PER_PRB;

    int all_Rbs_symbols = dmrs_params->num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
    int start_Rb = dmrs_params->start_Rb;

    uint32_t num_antenna_ports = dmrs_params->Np;

    __shared__ __half  shmem_qam_256[16];
    if (threadIdx.x < 16) {
        shmem_qam_256[threadIdx.x] = (__half) (rev_qam_256[threadIdx.x] * dmrs_params->beta_qam);
    }
    __syncthreads();
    uint64_t data_symbol_loc = dmrs_params->data_sym_loc;
    uint16_t modified_dmrs_sym_loc = dmrs_params->dmrsCdmGrpsNoData1 ? dmrs_params->dmrs_sym_loc : DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG;

    if (dmrs_params->enablePrcdBf == 0) {

        for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
            uint32_t read_val = dl_rm_shmem[i];
            int i_mod_3 = i % 3;

            for (int intra_index = 0; intra_index < 4; intra_index++) {
                uint32_t qam_value = (read_val >> (intra_index * 8)) & 0x0FFU;
                int tmp_layer_id = (4 * i_mod_3 + intra_index) % Tnl;
                int qams_offset = (i / 3)* 4  + (4 * i_mod_3 + intra_index)/ Tnl;
                int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + qams_offset;
                if (qams_offset * Tnl <  EdivQm_bits) {
                    int layer_id = calculate_layer_id(dmrs_params->port_ids[tmp_layer_id], dmrs_params->n_scid, dmrs_params->nlAbove16);
                    uint32_t output_index = output_index_no_precoding<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                              REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                              data_symbol_loc, all_Rbs_symbols, d_xtf_re_map, layer_id,
                                                                              modified_dmrs_sym_loc);
                    int x_index = map_index_8bits(qam_value);
                    int y_index = map_index_8bits(qam_value >> 1);

                    if (precoding) {
                       atomicAdd(&modulation_output[output_index], make_complex<__half2>::create(shmem_qam_256[x_index],
                                                                        shmem_qam_256[y_index]));
                    } else { // No TB in this cell has precoding enabled, so no need for atomic updates
                       modulation_output[output_index] = make_complex<__half2>::create(shmem_qam_256[x_index],
                                                                        shmem_qam_256[y_index]);
                    }
                }
            }
        }
    } else {

         for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
             uint32_t read_val = dl_rm_shmem[i];
             int i_mod_3 = i % 3;

             __half2 local_qam_output[MAX_DL_PORTS];

             for (int index = 0; index < 2; index++) {

                 int start_layer_id = (index == 0) ? i_mod_3 : 0;
                 int end_layer_id = (index == 1) ? i_mod_3 + 1: Tnl;
                 for (int tmp_layer_id = start_layer_id; tmp_layer_id < end_layer_id; tmp_layer_id++) {

                     int intra_index = index * Tnl + tmp_layer_id - i_mod_3;
                     uint32_t qam_value = (read_val >> (intra_index * 8)) & 0x0FFU;
                     int qam_offset = (i / 3) * 4 + index + i_mod_3;

                     __half2 tmp_val;
                     if (qam_offset * Tnl  < EdivQm_bits) {
                         int x_index = map_index_8bits(qam_value);
                         int y_index = map_index_8bits(qam_value >> 1);
                         tmp_val = make_complex<__half2>::create(shmem_qam_256[x_index],
                                                                 shmem_qam_256[y_index]);

                     } else { // Needed because I do the update in the end no matter what. So value should be 0.
                         tmp_val.x = 0;
                         tmp_val.y = 0;
                     }

                     #pragma unroll 1
                     for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                         __half2 matCoeff = dmrs_params->pmW[tmp_layer_id * num_antenna_ports + antenna_port];
                         __half2 new_tmp_val = mult_half2(tmp_val, matCoeff);
                         if (tmp_layer_id == start_layer_id) {
                             local_qam_output[antenna_port] = new_tmp_val;
                         } else {
                             local_qam_output[antenna_port] += new_tmp_val;
                         }
                      }
                 }

                 int qam_in_num_qams_per_layer_per_TB = CB_start_qam_per_layer + (i / 3) * 4  + index + i_mod_3;

                 uint32_t output_index = partial_output_index<csi_rs>(start_Rb, qam_in_num_qams_per_layer_per_TB,
                                                                      REs_per_OFDM_symbol, dmrs_params, ue_grp_params,
                                                                      data_symbol_loc, all_Rbs_symbols, d_xtf_re_map,
                                                                       modified_dmrs_sym_loc);

                 #pragma unroll 1
                 for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                     uint32_t output_index_port_offset = all_Rbs_symbols * antenna_port * OFDM_SYMBOLS_PER_SLOT;
                     atomicAdd(&modulation_output[output_index + output_index_port_offset], local_qam_output[antenna_port]);
                 }

             }
         }
    }
}

template<uint8_t Tnl, bool csi_rs, bool precoding>
__device__ void QAM1024_work(uint32_t CB_start_qam_per_layer, int EdivQm_bits,
                             const PdschDmrsParams* __restrict__ dmrs_params,
                             const PdschUeGrpParams* __restrict__ ue_grp_params,
                             __half2* __restrict__ modulation_output,
                             uint16_t* __restrict__ d_xtf_re_map,
                             const __half2* __restrict__ precoding_matrix) {
    extern __shared__ uint32_t dl_rm_shmem[];

    __shared__ __half shmem_qam_1024[32];
    if (threadIdx.x < 32) {
        shmem_qam_1024[threadIdx.x] =
            static_cast<__half>(rev_qam_1024[threadIdx.x] * dmrs_params->beta_qam);
    }

    __pipeline_wait_prior(0);
    __syncthreads();

    const int REs_per_OFDM_symbol = dmrs_params->num_Rbs * CUPHY_N_TONES_PER_PRB;
    const int all_Rbs_symbols = dmrs_params->num_BWP_PRBs * CUPHY_N_TONES_PER_PRB;
    const int start_Rb = dmrs_params->start_Rb;
    const int num_antenna_ports = dmrs_params->Np;
    const uint64_t data_symbol_loc = dmrs_params->data_sym_loc;
    const uint16_t modified_dmrs_sym_loc =
        dmrs_params->dmrsCdmGrpsNoData1 ? dmrs_params->dmrs_sym_loc : DMRS_CDM_GRPS_NO_DATA_NOT_1_FLAG;

    if (dmrs_params->enablePrcdBf == 0 || num_antenna_ports != 4) {
    for (int symbol_idx = threadIdx.x; symbol_idx < EdivQm_bits; symbol_idx += blockDim.x) {
        const uint32_t bit_offset = static_cast<uint32_t>(symbol_idx) * CUPHY_QAM_1024;
        const uint32_t qam_value  = extract_packed_10bits(dl_rm_shmem, bit_offset);

        const int tmp_layer_id = symbol_idx % Tnl;
        const int qams_offset = symbol_idx / Tnl;
        const int qam_in_num_qams_per_layer_per_TB =
            static_cast<int>(CB_start_qam_per_layer) + qams_offset;
        const int x_index = map_index_10bits(qam_value);
        const int y_index = map_index_10bits(qam_value >> 1);
        const __half2 tmp_val = make_complex<__half2>::create(shmem_qam_1024[x_index],
                                                              shmem_qam_1024[y_index]);

        if (dmrs_params->enablePrcdBf == 0) {
            const int layer_id = calculate_layer_id(dmrs_params->port_ids[tmp_layer_id],
                                                    dmrs_params->n_scid,
                                                    dmrs_params->nlAbove16);
            const uint32_t output_index =
                output_index_no_precoding<csi_rs>(start_Rb,
                                                  qam_in_num_qams_per_layer_per_TB,
                                                  REs_per_OFDM_symbol,
                                                  dmrs_params,
                                                  ue_grp_params,
                                                  data_symbol_loc,
                                                  all_Rbs_symbols,
                                                  d_xtf_re_map,
                                                  layer_id,
                                                  modified_dmrs_sym_loc);
            if constexpr(precoding) {
                atomicAdd(&modulation_output[output_index], tmp_val);
            } else {
                modulation_output[output_index] = tmp_val;
            }
        } else {
            const uint32_t output_index =
                partial_output_index<csi_rs>(start_Rb,
                                             qam_in_num_qams_per_layer_per_TB,
                                             REs_per_OFDM_symbol,
                                             dmrs_params,
                                             ue_grp_params,
                                             data_symbol_loc,
                                             all_Rbs_symbols,
                                             d_xtf_re_map,
                                             modified_dmrs_sym_loc);
            #pragma unroll 1
            for (int antenna_port = 0; antenna_port < num_antenna_ports; antenna_port++) {
                const __half2 matCoeff =
                    precoding_matrix[tmp_layer_id * num_antenna_ports + antenna_port];
                const __half2 precoded_val = mult_half2(tmp_val, matCoeff);
                const uint32_t output_index_port_offset =
                    all_Rbs_symbols * antenna_port * OFDM_SYMBOLS_PER_SLOT;
                atomicAdd(&modulation_output[output_index + output_index_port_offset], precoded_val);
            }
        }
    }
    }

    if (dmrs_params->enablePrcdBf != 0 && num_antenna_ports == 4) {
        const int num_RE = EdivQm_bits / static_cast<int>(Tnl);
        for (int re = static_cast<int>(threadIdx.x); re < num_RE; re += static_cast<int>(blockDim.x)) {
            u128_half2x4 local_qam_output;
            local_qam_output.u128 = 0;
            for (int tmp_layer_id = 0; tmp_layer_id < static_cast<int>(Tnl); tmp_layer_id++) {
                const int      symbol_idx = re * static_cast<int>(Tnl) + tmp_layer_id;
                const uint32_t bit_offset = static_cast<uint32_t>(symbol_idx) * CUPHY_QAM_1024;
                const uint32_t qam_value  = extract_packed_10bits(dl_rm_shmem, bit_offset);
                const int      x_index    = map_index_10bits(qam_value);
                const int      y_index    = map_index_10bits(qam_value >> 1);
                const __half2  tmp_val    = make_complex<__half2>::create(shmem_qam_1024[x_index],
                                                                         shmem_qam_1024[y_index]);
#pragma unroll
                for (int port = 0; port < 4; port++) {
                    const __half2 matCoeff = precoding_matrix[tmp_layer_id * 4 + port];
                    local_qam_output.h2[port] = __hcmadd(tmp_val, matCoeff, local_qam_output.h2[port]);
                }
            }
            const int qam_in_num_qams_per_layer_per_TB =
                static_cast<int>(CB_start_qam_per_layer) + re;
            const uint32_t output_index =
                partial_output_index<csi_rs>(start_Rb,
                                             qam_in_num_qams_per_layer_per_TB,
                                             REs_per_OFDM_symbol,
                                             dmrs_params,
                                             ue_grp_params,
                                             data_symbol_loc,
                                             all_Rbs_symbols,
                                             d_xtf_re_map,
                                             modified_dmrs_sym_loc);
#pragma unroll
            for (int port = 0; port < 4; port++) {
                atomicAdd(&modulation_output[output_index + all_Rbs_symbols * OFDM_SYMBOLS_PER_SLOT * port],
                          local_qam_output.h2[port]);
            }
        }
    }
}

template<uint8_t Tnl, bool csi_rs=false, bool precoding=false>
__device__ void QAM1024_work_all_Nl_but_3(uint32_t CB_start_qam_per_layer, int EdivQm_bits,
                                          const PdschDmrsParams* __restrict__ dmrs_params,
                                          const PdschUeGrpParams* __restrict__ ue_grp_params,
                                          int,
                                          __half2* __restrict__ modulation_output,
                                          uint16_t* __restrict__ d_xtf_re_map,
                                          __half2* shmem_matrix) {
    QAM1024_work<Tnl, csi_rs, precoding>(CB_start_qam_per_layer,
                                        EdivQm_bits,
                                        dmrs_params,
                                        ue_grp_params,
                                        modulation_output,
                                        d_xtf_re_map,
                                        shmem_matrix);
}

template<bool csi_rs=false, bool precoding=false>
__device__ void QAM1024_work_Nl_3(uint32_t CB_start_qam_per_layer, int EdivQm_bits,
                                  const PdschDmrsParams* __restrict__ dmrs_params,
                                  const PdschUeGrpParams* __restrict__ ue_grp_params,
                                  int,
                                  __half2* __restrict__ modulation_output,
                                  uint16_t* __restrict__ d_xtf_re_map) {
    QAM1024_work<3, csi_rs, precoding>(CB_start_qam_per_layer,
                                      EdivQm_bits,
                                      dmrs_params,
                                      ue_grp_params,
                                      modulation_output,
                                      d_xtf_re_map,
                                      dmrs_params->pmW);
}

// RM fast path: 256qam, 4layer, 4port, rv0, no dmrs/data mux, no PTRS.
//
// The interleaver gathers at nibble granularity and folds the scrambling XOR into the same pass,
// and the Gold sequence is generated incrementally (one polynomial jump per contiguous chunk
// instead of one per word).
//
// DIRECT_GATHER selects how the LDPC filler bits are skipped:
//   true:  gather straight from the staged encoder output, applying the skip inline. Requires
//          Kd and F nibble-aligned, which the host verifies per TB before selecting this kernel.
//   false: strip the fillers once into a separate shared buffer (compact_filler_bits) and
//          gather from that buffer. The fallback when the alignment precondition does not hold.
template<bool DIRECT_GATHER>
__device__ void dl_rm_and_mod_precode_256qam_4layer_4port_v2(dlRateMatchingDescr_t* p_desc)
{
    [[maybe_unused]] constexpr bool enable_scrambling    = true;
    [[maybe_unused]] constexpr bool enable_layer_mapping = true;
    constexpr uint32_t              QM_VAL               = CUPHY_QAM_256;
    constexpr uint32_t              NUM_LAYERS           = 4;
    constexpr uint32_t              NUM_DL_PORTS         = 4;

    dlRateMatchingDescr_t& desc                        = *p_desc;
    const PdschPerTbParams* __restrict__ cfg_workspace = desc.cfg_workspace;
    const uint32_t          TB_id                      = blockIdx.y;
    const uint32_t          CB_id                      = blockIdx.x;
    const PdschPerTbParams* TB_params                  = &cfg_workspace[TB_id];
    if(CB_id >= TB_params->num_CBs)
    {
        return;
    }

    const uint32_t emax                                 = desc.emax;
    const int      ELEMENT_SIZE                         = 32;                                                // element = uint32_t
    const int      ELEMENT_BITS                         = 5;                                                 // log2(ELEMENT_SIZE)
    const uint32_t TB_start                             = desc.d_TB_start_offset_array[TB_id];               //w.r.t ldpc_encoder_output
    uint32_t       rounded_N                            = round_up_to_next((int)TB_params->N, ELEMENT_SIZE); // N should be divisible by 32 for LDPC encoder's output.
    uint32_t       CB_start_input                       = (TB_start + CB_id * rounded_N) >> ELEMENT_BITS;
    const uint32_t* __restrict__ CB_ldpc_encoder_output = desc.d_rate_matching_input + CB_start_input;
    const int rounded_Er_elements                       = emax >> ELEMENT_BITS;

    constexpr int   NlQm          = (int)NUM_LAYERS * 8; // 256QAM 4-layer
    const int       ue_grp_idx_e  = desc.d_params[TB_id].ueGrp_idx;
    const int       num_data_syms = (int)desc.d_params[TB_id].num_data_symbols;
    const int       num_CSIRS_REs = (int)desc.d_ue_grp_params[ue_grp_idx_e].cumulative_skipped_REs[num_data_syms - 1];
    const int       C             = (int)TB_params->num_CBs;
    const int       num_REs       = (int)TB_params->max_REs - num_CSIRS_REs;
    const int       q             = num_REs / C;
    const int       m             = num_REs - q * C;
    const int       num_small_CBs = C - m;
    const int       E_small       = q * NlQm;
    const int       E_big         = (C == 1) ? E_small : (q + 1) * NlQm;
    const bool small_CB               = (CB_id < num_small_CBs);
    const int  CB_Er                  = small_CB ? E_small : E_big;
    const int  EdivQm                 = CB_Er / 8;
    const int  F_val                  = TB_params->F;
    const int  Kd                     = TB_params->K - 2 * TB_params->Zc - F_val;
    const int  CB_start_qam           = CB_id * EdivQm - (small_CB ? 0 : num_small_CBs * NUM_LAYERS);
    const int  gold32_CB_start_output = CB_start_qam * QM_VAL;

    /* Shared-memory map, sized exactly by the host (see cuphySetupDlRateMatching).
       E is a multiple of NlQm = 32, so (CB_Er + 31)/32 <= rounded_Er_elements.

         [0, num_enc_words)                     staged encoder output (fillers present). Under
                                                compaction it is dead after compact_filler_bits and
                                                the interleaver output reuses it; under DIRECT the
                                                staged bits stay live and are gathered in place.
         [num_enc_words, +rounded_Er_elements)  filler-compacted RM input, or (under DIRECT) the
                                                interleaver output
         [.., ..)                               scrambling sequence (+guard word)

       Replaces the earlier fixed 4*rounded_Er_elements carve-up, whose implicit
       "ceil(F/32) + 4 <= rounded_Er_elements" invariant was undocumented. */
    extern __shared__ uint32_t intlv_out[];
    // The compaction path needs one word beyond the last bit it reads, because compact_filler_bits'
    // read32_bits() splices src[w] with src[w+1]. The direct gather never does: its highest read is
    // input bit CB_Er - 4 + F, i.e. word (CB_Er + F - 4) >> 5, which is already inside
    // ceil((CB_Er + F)/32). Staging that extra word under DIRECT would read one word further than
    // the pre-optimisation kernel ever did, for a word that is then never used.
    const int                  num_enc_words      = (CB_Er + F_val + 31) / 32 + (DIRECT_GATHER ? 0 : 1);
    uint32_t* const            enc_out_shmem      = intlv_out;
    uint32_t* const            compacted_rm_input = intlv_out + num_enc_words;
    uint32_t*                  CB_scrambling_vals = compacted_rm_input + rounded_Er_elements;
    __shared__ __half2         W[NUM_LAYERS * NUM_DL_PORTS]; //W(port, layer), where port is 1st storage dim

    // asyncopy: devMem => sharedMem (1) encoder out (2) precoding matrix W(port, layer), where port is 1st storage dim
    for(int i = threadIdx.x; i < num_enc_words; i += blockDim.x)
    {
        __pipeline_memcpy_async(enc_out_shmem + i, CB_ldpc_encoder_output + i, sizeof(uint32_t));
    }
    const int num_ports   = desc.d_params[TB_id].Np;
    const int num_W_elems = (int)NUM_LAYERS * num_ports;
    for(int i = threadIdx.x; i < num_W_elems; i += blockDim.x)
    {
        __half2* src_ptr = (desc.d_params[TB_id].pmW);
        __pipeline_memcpy_async(W + i, src_ptr + i, sizeof(__half2));
    }
    __pipeline_commit();

    // do something while waiting for data from device memory
    compute_pdsch_scrambling_seq_incremental(TB_params->cinit, gold32_CB_start_output, rounded_Er_elements, CB_scrambling_vals);
    __syncthreads();

    __pipeline_wait_prior(0);
    __syncthreads();
    const uint32_t CB_remainder = gold32_CB_start_output & 31;
    if constexpr(DIRECT_GATHER)
    {
        // No compaction pass: the gather reads the staged encoder output in place. Its output
        // therefore cannot land on top of that buffer, so it goes to compacted_rm_input (which
        // holds no compacted stream in this mode) and the modulator reads from there.
        bit_interleave_256qam_rv0_nibble_direct_aligned(
            enc_out_shmem, Kd, F_val, CB_Er, EdivQm, compacted_rm_input, CB_scrambling_vals, CB_remainder);
    }
    else
    {
        compact_filler_bits(enc_out_shmem, compacted_rm_input, Kd, F_val, CB_Er);
        bit_interleave_256qam_rv0_nibble(compacted_rm_input, CB_Er, EdivQm, intlv_out, CB_scrambling_vals, CB_remainder);
    }

    const int       ue_grp_idx             = desc.d_params[TB_id].ueGrp_idx;
    __half2*        modulation_output      = (__half2*)desc.d_params[TB_id].cell_output_tensor_addr;
    const uint32_t  CB_start_qam_per_layer = CB_start_qam / NUM_LAYERS;
    const uint16_t* cell_xtf_re_map        = (uint16_t*)desc.temp_xtf_re_map + desc.d_params[TB_id].cell_index_in_cell_group * (desc.max_PRB_BWP * OFDM_SYMBOLS_PER_SLOT * CUPHY_N_TONES_PER_PRB + OFDM_SYMBOLS_PER_SLOT);

    const uint32_t* const mod_src = DIRECT_GATHER ? compacted_rm_input : intlv_out;
    const bool su_mimo = desc.d_params[TB_id].su_mimo;
    if(su_mimo) {
        pdsch_mod_precode_256qam_4layer_4port<true>(mod_src, W,
                                                    cell_xtf_re_map,                                         // for csirs RM (prepared by 3 csirsPrep kernels)
                                                    desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs, // for csirs RM (prepared by 3 csirsPrep kernels)
                                                    &desc.d_params[TB_id],
                                                    CB_start_qam_per_layer,
                                                    EdivQm,
                                                    modulation_output);
    } else {
        pdsch_mod_precode_256qam_4layer_4port<false>(mod_src, W,
                                                     cell_xtf_re_map,
                                                     desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs,
                                                     &desc.d_params[TB_id],
                                                     CB_start_qam_per_layer,
                                                     EdivQm,
                                                     modulation_output);
    }
}

// Compaction fallback, selected when any TB has Kd/F not nibble-aligned, i.e. an odd Zc.
//
// BEFORE DELETING THIS AS DEAD CODE: it is probably never taken, and that is deliberate. Odd Zc
// needs a very small K' (Zc = 15 with Kb = 8 caps it near 120 bits), while 256QAM only appears
// at high MCS where R >= ~0.65, so even a 1-PRB single-data-symbol 4-layer 256QAM allocation lands
// near 250 bits and picks an even Zc. A 124488-case PUSCH sweep found 17 configurations with
// F % 4 != 0, all of them QPSK at 1-2 layers and 1-2 PRB, the opposite corner of the parameter
// space from this kernel's geometry. No test vector in the tree reaches this path.
//
// It is kept because that reasoning is a bound, not a proof, and the costs are asymmetric: the host
// gate is a few instructions per slot, being wrong here costs one slower slot, whereas assuming the
// precondition and being wrong corrupts the output silently. See
// bit_interleave_256qam_rv0_nibble_direct_aligned for why alignment follows from Zc being even.
__global__ void
__launch_bounds__(NUM_FUSED_DL_RM_FAST_THREADS, NUM_FUSED_DL_RM_FAST_THREAD_BLOCKS_PER_SM)
fused_dl_rm_and_modulation_fast(dlRateMatchingDescr_t* p_desc) {
    // Fast path for 4-layer / 4-port SU-MIMO RV0: 256-QAM or 1024-QAM.
    const uint32_t Qm_val = p_desc->cfg_workspace[blockIdx.y].Qm;
    if(Qm_val == CUPHY_QAM_1024)
    {
        dl_rm_and_mod_precode_1024qam_4layer_4port(p_desc);
    }
    else
    {
        dl_rm_and_mod_precode_256qam_4layer_4port_v2<false>(p_desc);
    }
}

// RM fast path for PDSCH_POST_FEC_RM_SCRAMBLING_PROCESSING code: 256qam, 4layer, 4port, rv0, no dmrs/data mux, no PTRS (phase-tracking reference symbols).
__device__ void post_rm_scrambling_dl_rm_and_mod_precode_256qam_4layer_4port(dlRateMatchingDescr_t* p_desc)
{
    constexpr uint32_t              NUM_LAYERS           = 4;
    constexpr uint32_t              NUM_DL_PORTS         = 4;

    dlRateMatchingDescr_t& desc                        = *p_desc;
    const PdschPerTbParams* __restrict__ cfg_workspace = desc.cfg_workspace;
    const uint32_t          TB_id                      = blockIdx.y;
    const uint32_t          CB_id                      = blockIdx.x;
    const PdschPerTbParams* TB_params                  = &cfg_workspace[TB_id];
    if(CB_id >= TB_params->num_CBs)
    {
        return;
    }
    const uint32_t cmax                                 = desc.cmax;
    const uint32_t emax                                 = desc.emax;
    const int      ELEMENT_BITS                         = 5;                                                 // log2(ELEMENT_SIZE)
    //const uint32_t TB_start                             = desc.d_TB_start_offset_array[TB_id];               //w.r.t ldpc_encoder_output
    const uint32_t G_start                              = TB_id * cmax * emax; // start of TB in output buffer in bits
    uint32_t       CB_start_input                       = (G_start + CB_id * emax) >> ELEMENT_BITS;
    const uint32_t* __restrict__ CB_input               = desc.d_rate_matching_input + CB_start_input;
    const int rounded_Er_elements                       = emax >> ELEMENT_BITS;

    constexpr int   NlQm          = (int)NUM_LAYERS * 8; // 256QAM 4-layer
    const int       ue_grp_idx_e  = desc.d_params[TB_id].ueGrp_idx;
    const int       num_data_syms = (int)desc.d_params[TB_id].num_data_symbols;
    const int       num_CSIRS_REs = (int)desc.d_ue_grp_params[ue_grp_idx_e].cumulative_skipped_REs[num_data_syms - 1];
    const int       C             = (int)TB_params->num_CBs;
    const int       num_REs       = (int)TB_params->max_REs - num_CSIRS_REs;
    const int       q             = num_REs / C;
    const int       m             = num_REs - q * C;
    const int       num_small_CBs = C - m;
    const int       E_small       = q * NlQm;
    const int       E_big         = (C == 1) ? E_small : (q + 1) * NlQm;
    const bool small_CB               = (CB_id < num_small_CBs);
    const int  CB_Er                  = small_CB ? E_small : E_big;
    const int  EdivQm                 = CB_Er / 8;
    const int  CB_start_qam           = CB_id * EdivQm - (small_CB ? 0 : num_small_CBs * NUM_LAYERS);

    /* - The first rounded_Er_elements: NUM_LAYERS * rounded_Er_element (layer mapping) */
    extern __shared__ uint32_t intlv_out[];
    __shared__ __half2         W[NUM_LAYERS * NUM_DL_PORTS]; //W(port, layer), where port is 1st storage dim

    const int num_ports   = desc.d_params[TB_id].Np;
    const int num_W_elems = (int)NUM_LAYERS * num_ports;
    for(int i = threadIdx.x; i < num_W_elems; i += blockDim.x)
    {
        __half2* src_ptr = (desc.d_params[TB_id].pmW);
        __pipeline_memcpy_async(W + i, src_ptr + i, sizeof(__half2));
    }
    __pipeline_commit();
    __pipeline_wait_prior(0);
    for(int i = threadIdx.x; i < rounded_Er_elements; i += blockDim.x)
    {
        intlv_out[i] = CB_input[i];
    }
    __syncthreads();

    const int       ue_grp_idx             = desc.d_params[TB_id].ueGrp_idx;
    __half2*        modulation_output      = (__half2*)desc.d_params[TB_id].cell_output_tensor_addr;
    const uint32_t  CB_start_qam_per_layer = CB_start_qam / NUM_LAYERS;
    const uint16_t* cell_xtf_re_map        = (uint16_t*)desc.temp_xtf_re_map + desc.d_params[TB_id].cell_index_in_cell_group * (desc.max_PRB_BWP * OFDM_SYMBOLS_PER_SLOT * CUPHY_N_TONES_PER_PRB + OFDM_SYMBOLS_PER_SLOT);

    const bool su_mimo = desc.d_params[TB_id].su_mimo;
    if(su_mimo) {
        pdsch_mod_precode_256qam_4layer_4port<true>(intlv_out, W,
                                                    cell_xtf_re_map,                                         // for csirs RM (prepared by 3 csirsPrep kernels)
                                                    desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs, // for csirs RM (prepared by 3 csirsPrep kernels)
                                                    &desc.d_params[TB_id],
                                                    CB_start_qam_per_layer,
                                                    EdivQm,
                                                    modulation_output);
    } else {
        pdsch_mod_precode_256qam_4layer_4port<false>(intlv_out, W,
                                                     cell_xtf_re_map,
                                                     desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs,
                                                     &desc.d_params[TB_id],
                                                     CB_start_qam_per_layer,
                                                     EdivQm,
                                                     modulation_output);
    }
}

__global__ void
__launch_bounds__(NUM_FUSED_DL_RM_FAST_THREADS, NUM_FUSED_DL_RM_FAST_THREAD_BLOCKS_PER_SM)
fused_post_rm_scrambling_fast(dlRateMatchingDescr_t* p_desc) {
    post_rm_scrambling_dl_rm_and_mod_precode_256qam_4layer_4port(p_desc);
}


// Direct-gather specialization: selected by the host when every TB has Kd and F nibble-aligned.
__global__ void
__launch_bounds__(NUM_FUSED_DL_RM_FAST_THREADS, NUM_FUSED_DL_RM_FAST_THREAD_BLOCKS_PER_SM)
fused_dl_rm_and_modulation_fast_direct(dlRateMatchingDescr_t* p_desc) {
    dl_rm_and_mod_precode_256qam_4layer_4port_v2<true>(p_desc);
}

template<bool precoding>
__global__ void
__launch_bounds__(NUM_FUSED_DL_RM_GENERIC_THREADS, NUM_FUSED_DL_RM_GENERIC_THREAD_BLOCKS_PER_SM)
fused_dl_rm_and_modulation(dlRateMatchingDescr_t* p_desc) {

    dlRateMatchingDescr_t& desc = *p_desc;
    const PdschPerTbParams* __restrict__ cfg_workspace =  desc.cfg_workspace;

    const uint32_t TB_id = blockIdx.y;
    const uint32_t CB_id = blockIdx.x;

    const PdschPerTbParams * TB_params = &cfg_workspace[TB_id];
    const uint8_t test_model = TB_params->testModel;
    const uint32_t num_CBs = TB_params->num_CBs;
    if (CB_id >= num_CBs) { // Exit early if code block does not exist for TB_id TB
        return;
    }

    //const uint32_t* __restrict__ ldpc_encoder_output = desc.d_rate_matching_input;
    //const uint32_t* __restrict__ Er_array = desc.d_Er_array;
    const uint32_t* __restrict__ k0_array = desc.d_k0_array;
    const bool enable_scrambling = desc.enable_scrambling;
    const bool enable_layer_mapping = desc.enable_layer_mapping;
    const uint32_t cmax = desc.cmax;
    const uint32_t emax = desc.emax;

    const int ELEMENT_SIZE = 32; // sizeof(uint32_t) * 8; // in bits
    const int ELEMENT_BITS = 5; // log2(ELEMENT_SIZE)
    const int ELEMENT_MASK = ELEMENT_SIZE - 1;

    const uint32_t TB_start = desc.d_TB_start_offset_array[TB_id]; //w.r.t ldpc_encoder_output
    //if ((threadIdx.x == 0) && (CB_id == 0)) printf("TB id %d has TB_start %d\n", TB_id, TB_start);
    //const uint32_t rv = TB_params->rv;
    const uint32_t Qm_val = TB_params->Qm;
    //const uint32_t tmp_Qm_val = (test_model != 0) ? 1 : TB_params->Qm;
    const uint32_t num_layers = TB_params->Nl; // Reminder can be [1, MAX_DL_LAYERS_PER_TB=4]

    const uint32_t F_val = TB_params->F;
    const int k0 = k0_array[TB_id]; // Maybe set it to 0 if rv == 0?
    //const int Kd =  TB_params->K - (TB_params->Zc << 1) - F_val;
    uint32_t rounded_N = round_up_to_next((int)TB_params->N, ELEMENT_SIZE); // N should be divisible by 32 for LDPC encoder's output.
    uint32_t CB_start_input = (TB_start + CB_id * rounded_N) >> ELEMENT_BITS;
    const uint32_t* __restrict__ CB_ldpc_encoder_output = desc.d_rate_matching_input + CB_start_input;

    /* Er_array has 2 elements per TB.
       - Er_array[TB_id * 2 + 0] holds the CB id of the Er split point (this TB's num_CBs is none)
       - Er_array[TB_id * 2 + 1] holds the min Er in bits for that TB. The max Er, for all CBs >= split point
         is min Er + num_layers * modulation order bits.
    */
#if 0
    int CB_split_id = Er_array[TB_id * 2];
    bool before_CB_split_point = (CB_id < CB_split_id);
    const int CB_Er = Er_array[TB_id * 2 + 1] + ((before_CB_split_point) ? 0 : num_layers * Qm_val);
#else
    int ue_grp_idx = desc.d_params[TB_id].ueGrp_idx;
    int num_data_symbols = desc.d_params[TB_id].num_data_symbols;

    int csirs_rs_RE_cnt = desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs[num_data_symbols - 1]; // cumulative_skipped_REs computed as part of postProcessCsirsReMap kernel from cuphyRunPdschCsirsPreprocessing during PDSCH setup
    int per_UE_REs = TB_params->max_REs - csirs_rs_RE_cnt;
    int G = per_UE_REs * num_layers * Qm_val; // for TBs in TM this is almost equivalent to tbSize*8 (G/8 rounded up is tbSize); reminder no CSI-RS present for these cells.
    int quotient_C = floorf(per_UE_REs * (1.0f/num_CBs));
    int modulo_C = (test_model == 0) ? (per_UE_REs - quotient_C * num_CBs) : 0; //split, if any, at C - modulo_C CB
    int CB_split_id = num_CBs - modulo_C;
    int after_CB_split_point = (CB_id >= CB_split_id) ? 1 : 0;
    const int tm_full_cb_bits = CUPHY_TM_ENCODED_CB_BIT_SIZE(static_cast<int>(Qm_val));
    //const int CB_Er = (test_model == 0) ? ((quotient_C + after_CB_split_point) * num_layers * Qm_val): ((CB_id == num_CBs-1) ? (tbSize*8 - CB_id *rounded_N) : TB_params->N);
    const int CB_Er = (test_model == 0) ? ((quotient_C + after_CB_split_point) * num_layers * Qm_val): ((CB_id == num_CBs-1) ? (G - CB_id * tm_full_cb_bits) : tm_full_cb_bits);
    const int rounded_CB_Er_elements = (CB_Er + 31) >> ELEMENT_BITS;  // ceil(CB_Er/32)
#endif
    // don't care for Kd if I bypass selection/interleaving
    //const int Kd =  (test_model != 0) ? CB_Er : TB_params->K - (TB_params->Zc << 1) - F_val;
    const int Kd =  TB_params->K - (TB_params->Zc << 1) - F_val;

    //if (threadIdx.x == 0) printf("TB %d, CB %d, CB_split_id %d, after_CB_split_point %d, per_UE_REs %d, G %d, num_CBs %d, CB_Er %d\n", TB_id, CB_id, CB_split_id, after_CB_split_point, per_UE_REs, G, num_CBs, CB_Er);

    const int rounded_Er_elements = emax >> ELEMENT_BITS;
    int EdivQm_bits = 0;
    int maxNdivQm_bits = 0;
    // For TBs in cells in testing mode, CB_Er will be CUPHY_TM_ENCODED_CB_BIT_SIZE(Qm) for TB_id in [0, num_CBs-2]
    // and G - (num_CBs-1)*that size for TB_id=num_CBs-1. That size is Qm-aligned (25340 for 1024QAM).
    // For those TBs, no bit selection/ interleaving shall take place. This is currently achieved by enforcing EdivQm_bits == CB_Er, i.e., as if Qm_val was 1.
    if (Qm_val == CUPHY_QAM_4) {
        EdivQm_bits = CB_Er >> 1;
        maxNdivQm_bits = MAX_ENCODED_CODE_BLOCK_BIT_SIZE >> 1;
    } else if (Qm_val ==  CUPHY_QAM_16) {
        EdivQm_bits = CB_Er >> 2;
        maxNdivQm_bits = MAX_ENCODED_CODE_BLOCK_BIT_SIZE >> 2;
    } else if (Qm_val ==  CUPHY_QAM_64) {
        EdivQm_bits = CB_Er / 6;
        maxNdivQm_bits = MAX_ENCODED_CODE_BLOCK_BIT_SIZE / 6;
    } else if (Qm_val ==  CUPHY_QAM_256) {
        EdivQm_bits = CB_Er >> 3;
        maxNdivQm_bits = MAX_ENCODED_CODE_BLOCK_BIT_SIZE >> 3;
    } else if (Qm_val == CUPHY_QAM_1024) {
        EdivQm_bits = CB_Er / CUPHY_QAM_1024;
        maxNdivQm_bits = tm_full_cb_bits / CUPHY_QAM_1024;
    }
    int orig_EdivQm_bits = EdivQm_bits;

    if (test_model != 0) EdivQm_bits = CB_Er;

    /* dynamic shared memory organized as follows:
       - The first rounded_Er_elements (if no layer mapping) or MAX_DL_LAYERS_PER_TB * rounded_Er_element (layer mapping)
         are used to minimize the overhead of atomicOr operations
       - The following rounded_Er_elements + 1 (if scrambling) are used to keep track of the scrambling sequence values.*/
    extern __shared__ __align__(16) char smem[];
    uint32_t* dl_rm_shmem = reinterpret_cast<uint32_t*>(smem);
    __shared__ __half2 shmem_matrix[MAX_DL_LAYERS_PER_TB*MAX_DL_PORTS]; //shared memory for the precoding matrix; using max possible dimensions

    uint32_t * CB_scrambling_vals = (uint32_t*)&dl_rm_shmem[rounded_Er_elements];

    uint32_t gold32_CB_start_output = 0; // CB start (rate-matched within a TB)

    const int int4_limit = rounded_Er_elements >> 2;
    int4* dl_rm_shmem_int4 = reinterpret_cast<int4*>(smem);
    for (int i = threadIdx.x; i < int4_limit; i += blockDim.x) {
        dl_rm_shmem_int4[i] = {0, 0, 0, 0};
    }
    for (int i = (int4_limit << 2) + threadIdx.x; i < rounded_Er_elements; i += blockDim.x) {
        dl_rm_shmem[i] = 0;
    }

    // Copying precoding matrix from global to shared memory.
    // For this TB, the precoding matrix, if one exists has size num_layers * desc.d_params[TB_id].Np.
    // If this TB has no precoding enabled (i.e., desc.d_params[TB_id].enablePrcdBf == 0), the shared memory contents will be invalid
    // (but still no illegal memory access).
    for (int i = threadIdx.x; i < MAX_DL_PORTS * MAX_DL_LAYERS_PER_TB; i += blockDim.x) {
        __half2* src_ptr = (desc.d_params[TB_id].pmW);
        __pipeline_memcpy_async(shmem_matrix+i, src_ptr+i, sizeof(__half2));
    }
    __pipeline_commit();


    //Only if scrambling/layer mapping
    uint32_t CB_start_qam = 0;
    if (after_CB_split_point == 0) {
        // For TBs in cells in testing mode, all CBs will be before the split point.
        // Cannot use CB_Er, as it will have a different value than tm_full_cb_bits for last CB.
        if (test_model == 0) {
            gold32_CB_start_output = CB_id * CB_Er;
            CB_start_qam = CB_id * orig_EdivQm_bits; //using EdivQm_bits is ok too
        } else {
            gold32_CB_start_output = CB_id * tm_full_cb_bits;
            CB_start_qam = CB_id * maxNdivQm_bits;
        }
    } else { // after the split
        //gold32_CB_start_output = TB_params->G - ((num_CBs - CB_id) * CB_Er);
        gold32_CB_start_output = G - ((num_CBs - CB_id) * CB_Er);
        CB_start_qam = CB_id * EdivQm_bits - CB_split_id * num_layers;
    }

    if (enable_scrambling) {
        const uint32_t cinit_val = TB_params->cinit;
        for (int i = threadIdx.x; i <= rounded_Er_elements; i += blockDim.x) {
	       // Heads up: if 2nd gold32 argument isn't divisible by 32, the gold32 returns the sequence 2nd_arg // 32. Offset it in tmp_final_index below.
	       // For the same reason, CB_scrambling_vals needs to have (rounded_Er_elements + 1) elements
	       CB_scrambling_vals[i] = gold32(cinit_val, gold32_CB_start_output + (i << ELEMENT_BITS));
        }
    }
    __syncthreads();

    if (test_model == 0) {

#if 1
        const bool buffer_case = (Kd < k0);
        const int first_pass_bits =  TB_params ->Ncb - k0 - ((Kd < k0) ? 0 : F_val);
        bool only_first_pass = (CB_Er <= first_pass_bits);
        bool CB_Er_alignment = (((CB_Er >> 3) & 0x3) == 0); // only relevant for 256-QAM for now
        bool special_case = (only_first_pass && (k0 == 0) && CB_Er_alignment);
#else
        //const uint32_t N_minus_F = TB_params->N - F_val;
        int buffer_case = 0;
        int first_pass_bits = 0;
        // It is not clear if buffer_case = 2 is possible. For N != Ncb, it could only be possible
        // for rv = 1 and BG=1 if F > 3*Zc. TBD if this is permitted by the spec.

        if (Kd >= k0) {
            buffer_case = 0;
            //if (test_model == 0) {
                first_pass_bits = TB_params->Ncb - (F_val + k0);
            //} else {
            //    first_pass_bits = EdivQm_bits; // FIXME k0 is 0, could force F_val to 0 and ensure Ncb = EdivQm_bits?
            //}
        } /*else if ((k0 >= Kd + F_val)) {
            buffer_case = 1;
            first_pass_bits = TB_params->N - k0;
        } else {
            buffer_case = 2;
            first_pass_bits = TB_params->N - (F_val + Kd);
        }*/
        else {
            buffer_case = 1;
            first_pass_bits = TB_params->Ncb - k0;
        }
#endif

        const bool use_256qam_rv0_interleaver =
            (Qm_val == CUPHY_QAM_256) && (TB_params->rv == 0) && only_first_pass && (k0 == 0);
        const bool use_1024qam_rv0_interleaver =
            (Qm_val == CUPHY_QAM_1024) && (TB_params->rv == 0) && only_first_pass && (k0 == 0);
        if (use_256qam_rv0_interleaver) {
            bit_interleave_256qam_rv0(CB_ldpc_encoder_output, Kd, F_val, CB_Er, EdivQm_bits, dl_rm_shmem);
        } else if (use_1024qam_rv0_interleaver) {
            bit_interleave_1024qam_rv0(CB_ldpc_encoder_output, Kd, F_val, CB_Er, EdivQm_bits, dl_rm_shmem);
        } else {
            // Each thread block is working on a CB. Each thread on Er/(32 * blkDimX) distinct elements
            for (int i = threadIdx.x; i < rounded_CB_Er_elements; i += blockDim.x) {

                int index = i << ELEMENT_BITS;
                int read_index = index + k0;

                uint32_t element_read = (index >= first_pass_bits) ? 0 :  CB_ldpc_encoder_output[(read_index >> ELEMENT_BITS)]; // FIXME

                int EdivQm_block_id = index / EdivQm_bits;
                int EdivQm_bit_id = index - (EdivQm_bits * EdivQm_block_id);

                if ((Qm_val == CUPHY_QAM_256) && special_case) {
                    // Special handling for a subset of 256-QAM cases for perf. reasons. When alignment and other conditions are favorable, avoid doing bit-level atomicOr to shared memory
                    // The special_case conditions are: redundancy version 0 (k0==0), no wrap around during bit selection, and CB_Er in bytes is divisible by 4
                    // TODO this same principle can be extended to all modulation orders (Qm). Handling of cases without the 32-bit alignment would require additional work.

                    for (int bit_id = 0; bit_id < ELEMENT_SIZE; bit_id+= 4) {
                        int new_bit_index = bit_id;
                        if (index < CB_Er) {
                            if ((index < first_pass_bits) && (buffer_case == 0) && (index + k0 < Kd)) {
                                uint32_t four_bits_read = (element_read >> new_bit_index);
                                // Bit interleaving
                                int final_index = (EdivQm_bit_id * Qm_val) + EdivQm_block_id; // bit_index within CB_Er block.
                                uint32_t val = 0;
                                val |= (four_bits_read & 0x1ULL) <<  (final_index & ELEMENT_MASK);
                                val |= ((four_bits_read >> 1)& 0x1ULL) <<  ((final_index + 1*Qm_val) & ELEMENT_MASK);
                                val |= ((four_bits_read >> 2)& 0x1ULL) <<  ((final_index + 2*Qm_val) & ELEMENT_MASK);
                                val |= ((four_bits_read >> 3)& 0x1ULL) <<  ((final_index + 3*Qm_val) & ELEMENT_MASK);
                                atomicOr(&dl_rm_shmem[(final_index >> ELEMENT_BITS)], val);
                            }
                            else if ((index < first_pass_bits) && (buffer_case == 0) && (index + k0 >= Kd)) {

                                read_index = index + k0 + F_val;
                                element_read = CB_ldpc_encoder_output[(read_index >> ELEMENT_BITS)]; // not optimal
                                new_bit_index = read_index & ELEMENT_MASK;
                                uint32_t four_bits_read = (element_read >> new_bit_index);
                                int final_index = (EdivQm_bit_id * Qm_val) + EdivQm_block_id; // bit_index within CB_Er block.

                                uint32_t val = 0;
                                val |= (four_bits_read & 0x1ULL) <<  (final_index & ELEMENT_MASK);
                                val |= ((four_bits_read >> 1)& 0x1ULL) <<  ((final_index + Qm_val) & ELEMENT_MASK);
                                val |= ((four_bits_read >> 2)& 0x1ULL) <<  ((final_index + 2*Qm_val) & ELEMENT_MASK);
                                val |= ((four_bits_read >> 3)& 0x1ULL) <<  ((final_index + 3*Qm_val) & ELEMENT_MASK);
                                atomicOr(&dl_rm_shmem[(final_index >> ELEMENT_BITS)], val);
                            }
                        }
                        read_index += 4;
                        index += 4;
                        if (EdivQm_bit_id == EdivQm_bits - 4) {
                            EdivQm_bit_id = 0;
                            EdivQm_block_id += 1;
                        } else {
                            EdivQm_bit_id += 4;
                        }
                    }
                } else {
                    // Fallback for all Qm order other than 256-QAM and for 256-QAM !special_case cases
                    #pragma unroll 8
                    for (int bit_id = 0; bit_id < ELEMENT_SIZE; bit_id++) {

                        if (index < CB_Er) {

                            // Bit selection
                            int new_bit_index = bit_id;
                            if (index < first_pass_bits) {
                                if ((buffer_case == 0) && (index + k0 >= Kd)) { // Needed to skip filler bits. Only possible for rv=0 or rv=1
                                    read_index = index + k0 + F_val;
                                    element_read = CB_ldpc_encoder_output[(read_index >> ELEMENT_BITS)]; // not optimal
                                    new_bit_index = read_index & ELEMENT_MASK;
                                }
                                else if ((k0 & ELEMENT_MASK) != 0) { // N/A for rv=0
                                    read_index = index + k0;
                                    element_read = CB_ldpc_encoder_output[(read_index >> ELEMENT_BITS)]; // not optimal
                                    new_bit_index = read_index & ELEMENT_MASK;
                                }
                            } else { // This is applicable in all cases
                                read_index = (index - first_pass_bits) % (TB_params->Ncb - F_val);
                                if (read_index >= Kd) read_index += F_val;
                                element_read = CB_ldpc_encoder_output[(read_index >> ELEMENT_BITS)]; // not optimal
                                new_bit_index = read_index & ELEMENT_MASK;
                            }
                            uint32_t bit_read = (element_read >> new_bit_index);

                            // Bit interleaving
                            //int final_index = (EdivQm_bit_id * tmp_Qm_val) + EdivQm_block_id; // bit_index within CB_Er block.
                            int final_index = (EdivQm_bit_id * Qm_val) + EdivQm_block_id; // bit_index within CB_Er block.
                            bit_read = (bit_read & 0x1ULL) <<  (final_index & ELEMENT_MASK);
                            atomicOr(&dl_rm_shmem[(final_index >> ELEMENT_BITS)], bit_read); // not optimal - todo
                        }
                        read_index += 1;
                        index += 1;
                        if (EdivQm_bit_id == EdivQm_bits - 1) {
                            EdivQm_bit_id = 0;
                            EdivQm_block_id += 1;
                        } else {
                            EdivQm_bit_id += 1;
                        }
                    }
                } // end of generic else clause
            }  // end of for loop over rounded_Er_elements
        }
    } else {
        // For TBs in TM, we can avoid bit selection and interleaving instead of doing it at 1-bit granularity
        for (int i = threadIdx.x; i < ((CB_Er+31) >> 5); i += blockDim.x) {
            dl_rm_shmem[i] = CB_ldpc_encoder_output[i];
        }
    }
    __syncthreads();
#if 0
if (threadIdx.x == 0) {
    for (int k = 0; k < ((CB_Er + 31) >> 5); k++)
    printf("TB %d, CB %d, dl_rm[%d] = %x\n", TB_id, CB_id, k, dl_rm_shmem[k]);
}
#endif
    uint32_t* __restrict__ rm_output = desc.d_rate_matching_output;
    const uint32_t G_start = TB_id * cmax * emax; // start of TB in output buffer in bits
    uint32_t CB_start_output = (G_start + CB_id * emax) >> ELEMENT_BITS;

    uint32_t CB_remainder = gold32_CB_start_output & ELEMENT_MASK;
    uint32_t scrambling_val = 0;
    for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
        if (enable_scrambling) {
            if (CB_remainder == 0) {
                 scrambling_val  = CB_scrambling_vals[i];
            } else {
                 scrambling_val  = ((CB_scrambling_vals[i] >> CB_remainder) | ((CB_scrambling_vals[i+1]) << (32 - CB_remainder)));
            }
        }
        if (!enable_layer_mapping) {
            rm_output[CB_start_output + i] = (dl_rm_shmem[i] ^ scrambling_val);
        } else {
            dl_rm_shmem[i] = dl_rm_shmem[i] ^ scrambling_val;
        }
    }
    if (!enable_layer_mapping) return;
    // There's a syncthreads in the QAM*_work* device functions below


    // At this point we have scrambled but not layer mapped values in shmem
    // We know each CB_Er is evenly divisible by Qam and also Nl
    // Go from symbol within a CB to (layer, symbol, RE)
    // Every CB contributes either a  or (a+1) symbols per layer, where a = CB_Er_0/ (Qm_val * Nl_val)
    // Can find start symbol each CB contributes to.

    uint32_t CB_start_qam_per_layer = 0;
/*
    if ((threadIdx.x == 0) && (blockIdx.x == 0) && (blockIdx.y == 0)) {
        for (int k = 42835; k < 42864; k++) printf("xtf_re_map[%d] = %d\n", k, desc.temp_xtf_re_map[k]);
    }
*/
    //int num_data_symbols = desc.d_params[TB_id].num_data_symbols;
    //bool csi_rs = (desc.d_params[TB_id].cumulative_skipped_REs[num_data_symbols - 1] != 0);
    //int ue_grp_idx = desc.d_params[TB_id].ueGrp_idx;
    bool csi_rs = (desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs[num_data_symbols - 1] != 0);
    __half2* modulation_output = (__half2*)desc.d_params[TB_id].cell_output_tensor_addr;

    // RE map recently extended by OFDM_SYMBOLS_PER_SLOT
    uint16_t* cell_xtf_re_map = (uint16_t*)desc.temp_xtf_re_map + desc.d_params[TB_id].cell_index_in_cell_group * (desc.max_PRB_BWP * OFDM_SYMBOLS_PER_SLOT * CUPHY_N_TONES_PER_PRB + OFDM_SYMBOLS_PER_SLOT);

    if (num_layers == 1) {
        CB_start_qam_per_layer = CB_start_qam;
        //if (threadIdx.x == 0) printf("TB %d CB %d, EdivQm_bits %d, rounded_Er_elements %d, CB_start_qam_per_layer %d, rounded_Er_elements %d\n", TB_id, CB_id, EdivQm_bits, rounded_Er_elements, CB_start_qam_per_layer, rounded_Er_elements);
        if (Qm_val == CUPHY_QAM_4) {
            if (csi_rs) {
                QAM4_work_all_Nl_but_3<1, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM4_work_all_Nl_but_3<1, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_16) {
            if (csi_rs) {
                QAM16_work_all_Nl_but_3<1, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM16_work_all_Nl_but_3<1, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_64) {
            if (csi_rs) {
                QAM64_work_all_Nl_but_3<1, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM64_work_all_Nl_but_3<1, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_256) {
            if (csi_rs) {
                QAM256_work_all_Nl_but_3<1, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM256_work_all_Nl_but_3<1, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                   &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        } else if (Qm_val == CUPHY_QAM_1024) {
            if (csi_rs) {
                QAM1024_work_all_Nl_but_3<1, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                   &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM1024_work_all_Nl_but_3<1, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                    &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        }
    } else if (num_layers == 2) {
        CB_start_qam_per_layer = CB_start_qam >> 1;
        if (Qm_val == CUPHY_QAM_4) {
            if (csi_rs) {
                QAM4_work_all_Nl_but_3<2, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM4_work_all_Nl_but_3<2, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_16) {
            if (csi_rs) {
                QAM16_work_all_Nl_but_3<2, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM16_work_all_Nl_but_3<2, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_64) {
            if (csi_rs) {
                QAM64_work_all_Nl_but_3<2, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM64_work_all_Nl_but_3<2, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_256) {
            if (csi_rs) {
                QAM256_work_all_Nl_but_3<2, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM256_work_all_Nl_but_3<2, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                   &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx],  rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        } else if (Qm_val == CUPHY_QAM_1024) {
            if (csi_rs) {
                QAM1024_work_all_Nl_but_3<2, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                   &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM1024_work_all_Nl_but_3<2, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                    &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        }
    } else if (num_layers == 3) {
        CB_start_qam_per_layer = CB_start_qam / 3;
        if (Qm_val == CUPHY_QAM_4) {
            if (csi_rs) {
                QAM4_work_Nl_3<true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM4_work_Nl_3<false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                      &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_16) {
            if (csi_rs) {
                QAM16_work_Nl_3<true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM16_work_Nl_3<false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_64) {
            if (csi_rs) {
                QAM64_work_Nl_3<true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM64_work_Nl_3<false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_256) {
            if (csi_rs) {
                QAM256_work_Nl_3<true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM256_work_Nl_3<false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_1024) {
            if (csi_rs) {
                QAM1024_work_Nl_3<true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                      &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM1024_work_Nl_3<false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                       &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        }
    } else if (num_layers == 4) {
        CB_start_qam_per_layer = CB_start_qam >> 2;
        if (Qm_val == CUPHY_QAM_4) {
            if (csi_rs) {
                QAM4_work_all_Nl_but_3<4, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM4_work_all_Nl_but_3<4, false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_16) {
            if (csi_rs) {
                QAM16_work_all_Nl_but_3<4, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM16_work_all_Nl_but_3<4, false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_64) {
            if (csi_rs) {
                 QAM64_work_all_Nl_but_3<4, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                 QAM64_work_all_Nl_but_3<4, false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_256) {
            if (csi_rs) {
                QAM256_work_all_Nl_but_3<4, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM256_work_all_Nl_but_3<4, false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        } else if (Qm_val == CUPHY_QAM_1024) {
            if (csi_rs) {
                QAM1024_work_all_Nl_but_3<4, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                      &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM1024_work_all_Nl_but_3<4, false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                       &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        }
    }
}

template<bool precoding>
__global__ void
__launch_bounds__(288, 4)
fused_post_rm_scrambling(dlRateMatchingDescr_t* p_desc) {

    dlRateMatchingDescr_t& desc = *p_desc;
    const PdschPerTbParams* __restrict__ cfg_workspace =  desc.cfg_workspace;

    const uint32_t TB_id = blockIdx.y;
    const uint32_t CB_id = blockIdx.x;

    const PdschPerTbParams * TB_params = &cfg_workspace[TB_id];
    const uint8_t test_model = TB_params->testModel;
    const uint32_t num_CBs = TB_params->num_CBs;
    if (CB_id >= num_CBs) { // Exit early if code block does not exist for TB_id TB
        return;
    }
    const uint32_t cmax = desc.cmax;
    const uint32_t emax = desc.emax;

    const int ELEMENT_BITS = 5; // log2(ELEMENT_SIZE)
    const uint32_t Qm_val = TB_params->Qm;
    const uint32_t num_layers = TB_params->Nl; // Reminder can be [1, MAX_DL_LAYERS_PER_TB=4]

    /* Er_array has 2 elements per TB.
       - Er_array[TB_id * 2 + 0] holds the CB id of the Er split point (this TB's num_CBs is none)
       - Er_array[TB_id * 2 + 1] holds the min Er in bits for that TB. The max Er, for all CBs >= split point
         is min Er + num_layers * modulation order bits.
    */
    int ue_grp_idx = desc.d_params[TB_id].ueGrp_idx;
    int num_data_symbols = desc.d_params[TB_id].num_data_symbols;

    int csirs_rs_RE_cnt = desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs[num_data_symbols - 1]; // cumulative_skipped_REs computed as part of postProcessCsirsReMap kernel from cuphyRunPdschCsirsPreprocessing during PDSCH setup
    int per_UE_REs = TB_params->max_REs - csirs_rs_RE_cnt;
    int G = per_UE_REs * num_layers * Qm_val; // for TBs in TM this is almost equivalent to tbSize*8 (G/8 rounded up is tbSize); reminder no CSI-RS present for these cells.
    int quotient_C = per_UE_REs / num_CBs;
    int modulo_C = (test_model == 0) ? (per_UE_REs - quotient_C * num_CBs) : 0; //split, if any, at C - modulo_C CB
    int CB_split_id = num_CBs - modulo_C;
    int after_CB_split_point = (CB_id >= CB_split_id) ? 1 : 0;
    const int tm_full_cb_bits = CUPHY_TM_ENCODED_CB_BIT_SIZE(static_cast<int>(Qm_val));
    const int CB_Er = (test_model == 0) ? ((quotient_C + after_CB_split_point) * num_layers * Qm_val): ((CB_id == num_CBs-1) ? (G - CB_id * tm_full_cb_bits) : tm_full_cb_bits);

    int EdivQm_bits = 0;
    int maxNdivQm_bits = 0;
    // For TBs in cells in testing mode, CB_Er will be CUPHY_TM_ENCODED_CB_BIT_SIZE(Qm) for TB_id in [0, num_CBs-2]
    // and G - (num_CBs-1)*that size for TB_id=num_CBs-1. That size is Qm-aligned (25340 for 1024QAM).
    // For those TBs, no bit selection/ interleaving shall take place. This is currently achieved by enforcing EdivQm_bits == CB_Er, i.e., as if Qm_val was 1.
    if (Qm_val == CUPHY_QAM_4) {
        EdivQm_bits = CB_Er >> 1;
        maxNdivQm_bits = MAX_ENCODED_CODE_BLOCK_BIT_SIZE >> 1;
    } else if (Qm_val ==  CUPHY_QAM_16) {
        EdivQm_bits = CB_Er >> 2;
        maxNdivQm_bits = MAX_ENCODED_CODE_BLOCK_BIT_SIZE >> 2;
    } else if (Qm_val ==  CUPHY_QAM_64) {
        EdivQm_bits = CB_Er / 6;
        maxNdivQm_bits = MAX_ENCODED_CODE_BLOCK_BIT_SIZE / 6;
    } else if (Qm_val ==  CUPHY_QAM_256) {
        EdivQm_bits = CB_Er >> 3;
        maxNdivQm_bits = MAX_ENCODED_CODE_BLOCK_BIT_SIZE >> 3;
    } else if (Qm_val == CUPHY_QAM_1024) {
        EdivQm_bits = CB_Er / CUPHY_QAM_1024;
        maxNdivQm_bits = tm_full_cb_bits / CUPHY_QAM_1024;
    }
    int orig_EdivQm_bits = EdivQm_bits;

    if (test_model != 0) EdivQm_bits = CB_Er;

    /* dynamic shared memory organized as follows:
       - The first rounded_Er_elements (if no layer mapping) or MAX_DL_LAYERS_PER_TB * rounded_Er_element (layer mapping)
         are used to minimize the overhead of atomicOr operations */
    extern __shared__ uint32_t dl_rm_shmem[];
    __shared__ __half2 shmem_matrix[MAX_DL_LAYERS_PER_TB*MAX_DL_PORTS]; //shared memory for the precoding matrix; using max possible dimensions

    const uint32_t G_start = TB_id * cmax * emax; // start of TB in output buffer in bits
    uint32_t CB_start_input = (G_start + CB_id * emax) >> ELEMENT_BITS;
    const uint32_t* __restrict__ CB_input = desc.d_rate_matching_input + CB_start_input;

    // Copying precoding matrix from global to shared memory.
    // For this TB, the precoding matrix, if one exists has size num_layers * desc.d_params[TB_id].Np.
    // If this TB has no precoding enabled (i.e., desc.d_params[TB_id].enablePrcdBf == 0), the shared memory contents will be invalid
    // (but still no illegal memory access).
    for (int i = threadIdx.x; i < MAX_DL_PORTS * MAX_DL_LAYERS_PER_TB; i += blockDim.x) {
        __half2* src_ptr = (desc.d_params[TB_id].pmW);
        __pipeline_memcpy_async(shmem_matrix+i, src_ptr+i, sizeof(__half2));
    }
    __pipeline_commit();

   //if (threadIdx.x == 0) printf("TB_id %d, CB_id %d / %d num_CBs, CB_Er %d. Emax %d Cmax %d\n", TB_id, CB_id, num_CBs, CB_Er, emax, cmax);

    const int rounded_CB_Er_elements = (CB_Er + 31) >> ELEMENT_BITS;  // ceil(CB_Er/32)
    for (int i = threadIdx.x; i < rounded_CB_Er_elements; i+= blockDim.x) {
        dl_rm_shmem[i] = CB_input[i];
    }

   __syncthreads();

    //-----------------------------------------------------------------------------------------------------

    // At this point we have the scrambled but not layer mapped values in shmem
    // We know each CB_Er is evenly divisible by Qam and also Nl
    // Go from symbol within a CB to (layer, symbol, RE)
    // Every CB contributes either a  or (a+1) symbols per layer, where a = CB_Er_0/ (Qm_val * Nl_val)

    //Only if scrambling/layer mapping
    uint32_t CB_start_qam = 0;
    if (after_CB_split_point == 0) {
        // For TBs in cells in testing mode, all CBs will be before the split point.
        if (test_model == 0) {
            CB_start_qam = CB_id * orig_EdivQm_bits; //using EdivQm_bits is ok too
        } else {
            CB_start_qam = CB_id * maxNdivQm_bits;
        }
    } else { // after the split
        CB_start_qam = CB_id * EdivQm_bits - CB_split_id * num_layers;
    }
    // Can find start symbol each CB contributes to.

    uint32_t CB_start_qam_per_layer = 0;
    bool csi_rs = (desc.d_ue_grp_params[ue_grp_idx].cumulative_skipped_REs[num_data_symbols - 1] != 0);
    __half2* modulation_output = (__half2*)desc.d_params[TB_id].cell_output_tensor_addr;

    // RE map recently extended by OFDM_SYMBOLS_PER_SLOT
    uint16_t* cell_xtf_re_map = (uint16_t*)desc.temp_xtf_re_map + desc.d_params[TB_id].cell_index_in_cell_group * (desc.max_PRB_BWP * OFDM_SYMBOLS_PER_SLOT * CUPHY_N_TONES_PER_PRB + OFDM_SYMBOLS_PER_SLOT);

    if (num_layers == 1) {
        CB_start_qam_per_layer = CB_start_qam;
        if (Qm_val == CUPHY_QAM_4) {
            if (csi_rs) {
                QAM4_work_all_Nl_but_3<1, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM4_work_all_Nl_but_3<1, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_16) {
            if (csi_rs) {
                QAM16_work_all_Nl_but_3<1, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM16_work_all_Nl_but_3<1, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_64) {
            if (csi_rs) {
                QAM64_work_all_Nl_but_3<1, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM64_work_all_Nl_but_3<1, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_256) {
            if (csi_rs) {
                QAM256_work_all_Nl_but_3<1, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM256_work_all_Nl_but_3<1, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                   &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        } else if (Qm_val == CUPHY_QAM_1024) {
            if (csi_rs) {
                QAM1024_work_all_Nl_but_3<1, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                   &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM1024_work_all_Nl_but_3<1, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                    &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        }
    } else if (num_layers == 2) {
        CB_start_qam_per_layer = CB_start_qam >> 1;
        if (Qm_val == CUPHY_QAM_4) {
            if (csi_rs) {
                QAM4_work_all_Nl_but_3<2, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM4_work_all_Nl_but_3<2, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_16) {
            if (csi_rs) {
                QAM16_work_all_Nl_but_3<2, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM16_work_all_Nl_but_3<2, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_64) {
            if (csi_rs) {
                QAM64_work_all_Nl_but_3<2, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                 &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM64_work_all_Nl_but_3<2, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_256) {
            if (csi_rs) {
                QAM256_work_all_Nl_but_3<2, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                  &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM256_work_all_Nl_but_3<2, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                   &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx],  rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        } else if (Qm_val == CUPHY_QAM_1024) {
            if (csi_rs) {
                QAM1024_work_all_Nl_but_3<2, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                                   &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM1024_work_all_Nl_but_3<2, false, precoding>(CB_start_qam_per_layer, orig_EdivQm_bits,
                                                    &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        }
    } else if (num_layers == 3) {
        CB_start_qam_per_layer = CB_start_qam / 3;
        if (Qm_val == CUPHY_QAM_4) {
            if (csi_rs) {
                QAM4_work_Nl_3<true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM4_work_Nl_3<false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                      &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_16) {
            if (csi_rs) {
                QAM16_work_Nl_3<true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM16_work_Nl_3<false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_64) {
            if (csi_rs) {
                QAM64_work_Nl_3<true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM64_work_Nl_3<false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_256) {
            if (csi_rs) {
                QAM256_work_Nl_3<true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM256_work_Nl_3<false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_1024) {
            if (csi_rs) {
                QAM1024_work_Nl_3<true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                      &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM1024_work_Nl_3<false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                       &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        }
    } else if (num_layers == 4) {
        CB_start_qam_per_layer = CB_start_qam >> 2;
        if (Qm_val == CUPHY_QAM_4) {
            if (csi_rs) {
                QAM4_work_all_Nl_but_3<4, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM4_work_all_Nl_but_3<4, false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_16) {
            if (csi_rs) {
                QAM16_work_all_Nl_but_3<4, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                QAM16_work_all_Nl_but_3<4, false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_64) {
            if (csi_rs) {
                 QAM64_work_all_Nl_but_3<4, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            } else {
                 QAM64_work_all_Nl_but_3<4, false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map);
            }
        } else if (Qm_val == CUPHY_QAM_256) {
            if (csi_rs) {
                QAM256_work_all_Nl_but_3<4, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM256_work_all_Nl_but_3<4, false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                     &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        } else if (Qm_val == CUPHY_QAM_1024) {
            if (csi_rs) {
                QAM1024_work_all_Nl_but_3<4, true, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                      &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            } else {
                QAM1024_work_all_Nl_but_3<4, false, precoding>(CB_start_qam_per_layer, EdivQm_bits,
                                       &desc.d_params[TB_id], &desc.d_ue_grp_params[ue_grp_idx], rounded_CB_Er_elements, modulation_output, cell_xtf_re_map, shmem_matrix);
            }
        }
    }
}


/* Kernel that processes num_TBs transport blocks: rate_matching, scrambling and layer_mapping */
__global__ void dl_rate_matching(dlRateMatchingDescr_t* p_desc) {

    dlRateMatchingDescr_t& desc = *p_desc;
    const PdschPerTbParams* __restrict__ cfg_workspace =  desc.cfg_workspace;

    const uint32_t TB_id = blockIdx.y;
    const uint32_t CB_id = blockIdx.x;

    const PdschPerTbParams * TB_params = &cfg_workspace[TB_id];
    const uint8_t test_model = TB_params->testModel;
    const uint32_t num_CBs = TB_params->num_CBs;
    if (CB_id >= num_CBs) { // Exit early if code block does not exist for TB_id TB
        return;
    }

    const uint32_t* __restrict__ ldpc_encoder_output = desc.d_rate_matching_input;
    uint32_t* rate_matching_output = desc.d_rate_matching_output;
    const uint32_t num_TBs = desc.num_TBs;
    const uint32_t* __restrict__ Er_array = desc.d_Er_array;
    const uint32_t* __restrict__ k0_array = desc.d_k0_array;
    const uint32_t* __restrict__ TB_start_offset_array = desc.d_TB_start_offset_array;
    bool enable_scrambling = desc.enable_scrambling;
    bool enable_layer_mapping = desc.enable_layer_mapping;
    const uint32_t emax = desc.emax;
    const uint32_t cmax = desc.cmax;

    const int ELEMENT_SIZE = 32; // sizeof(uint32_t) * 8; // in bits
    const int ELEMENT_BITS = 5; // log2(ELEMENT_SIZE)
    const int ELEMENT_MASK = ELEMENT_SIZE - 1;

    const uint32_t emax_uints = emax >> ELEMENT_BITS;

    uint32_t TB_start = TB_start_offset_array[TB_id]; //w.r.t ldpc_encoder_output
    uint32_t rounded_N = round_up_to_next((int)TB_params->N, ELEMENT_SIZE); // N should be divisible by 32 for LDPC encoder's output.
    uint32_t CB_start_input = TB_start + CB_id * rounded_N; // in bits
    uint32_t Qm_val = TB_params->Qm;
    uint32_t Nl_val = TB_params->Nl;
    bool before_CB_split_point = (CB_id < Er_array[TB_id * 2]);
    const int Er = Er_array[TB_id * 2 + 1] + ((before_CB_split_point) ? 0 : Nl_val * Qm_val);

    uint32_t F_val = TB_params->F;
    const int k0 = k0_array[TB_id]; // Maybe set it to 0 if rv == 0?
    int Kd =  (test_model != 0) ? Er : TB_params->K - (TB_params->Zc << 1) - F_val;
    CB_start_input = CB_start_input >> ELEMENT_BITS;
    uint32_t G_start = TB_id * cmax * emax; // start of TB in output buffer in bits
    //uint32_t rv = TB_params->rv;
    uint32_t cinit_val = TB_params->cinit;
    float rev_Nl_val = (1.0f / (Nl_val & 0x1f));

    int rounded_Er_elements = emax_uints;
    int EdivQm_bits = 0;
    if (Qm_val == CUPHY_QAM_4) {
        EdivQm_bits = Er >> 1;
    } else if (Qm_val ==  CUPHY_QAM_16) {
        EdivQm_bits = Er >> 2;
    } else if (Qm_val ==  CUPHY_QAM_64) {
        EdivQm_bits = Er / 6;
    } else if (Qm_val ==  CUPHY_QAM_256) {
        EdivQm_bits = Er >> 3;
    } else if (Qm_val == CUPHY_QAM_1024) {
        EdivQm_bits = Er / CUPHY_QAM_1024;
    }

    if (test_model != 0) EdivQm_bits = (CB_id == num_CBs-1) ? TB_params->G - CB_id * static_cast<int>(TB_params->N): Er;
    int tmp_Er = (test_model != 0) ? EdivQm_bits : Er;
    //if ((blockIdx.x == 0) && (threadIdx.x == 0)) printf("TB %d, emax %d, cmax %d, TB_start %d, rounded_N %d, Er %d, emax_uints %d, EdivQm_bits %d \n", TB_id, emax,  cmax, TB_start, rounded_N, Er, emax_uints, EdivQm_bits);

    //if (threadIdx.x == 0) printf("TB %d, CB %d: rv %d, k0 %d, kd %d, N %d, Er %d\n", TB_id, CB_id, rv, k0, Kd, (int)TB_params->N, Er);

    const uint8_t * this_TB_port_ids_array =  desc.d_params[TB_id].port_ids;
    const uint8_t  n_scid = desc.d_params[TB_id].n_scid;
    const uint8_t  nlAbove16 = desc.d_params[TB_id].nlAbove16;

    /* dynamic shared memory organized as follows:
       - The first rounded_Er_elements (if no layer mapping) or MAX_DL_LAYERS_PER_TB * rounded_Er_element (layer mapping)
         are used to minimize the overhead of atomicOr operations
       - The following rounded_Er_elements + 1 (if scrambling) are used to keep track of the scrambling sequence values.*/
    extern __shared__ uint32_t dl_rm_shmem[];

    const int scale = (enable_layer_mapping) ? MAX_DL_LAYERS_PER_TB : 1;
    uint32_t * CB_scrambling_vals = (uint32_t*)&dl_rm_shmem[rounded_Er_elements * scale];

        uint32_t CB_start_output = (G_start + CB_id * emax) >> ELEMENT_BITS;
        uint32_t gold32_CB_start_output = 0; // CB start (rate-matched within a TB)
#if 0
        if (enable_layer_mapping) {
            for (int i = threadIdx.x; i < rounded_Er_elements * MAX_DL_LAYERS_PER_TB; i += blockDim.x) {
	           dl_rm_shmem[i] = 0;
            }
        } else {
            for (int i = threadIdx.x; i < rounded_Er_elements; i += blockDim.x) {
	           dl_rm_shmem[i] = 0;
            }
        }
#else
        for (int i = threadIdx.x; i < scale * rounded_Er_elements; i += blockDim.x) {
	           dl_rm_shmem[i] = 0;
        }
#endif

        if (enable_scrambling) {
            if (before_CB_split_point) {
                gold32_CB_start_output = CB_id * Er;
            } else { // after the split
                gold32_CB_start_output = TB_params->G - ((TB_params->num_CBs - CB_id) * Er);
            }

            for (int i = threadIdx.x; i <= rounded_Er_elements; i += blockDim.x) {
	       // Heads up: if 2nd gold32 argument isn't divisible by 32, the gold32 returns the sequence 2nd_arg // 32. Offset it in tmp_final_index below.
	       // For the same reason, CB_scrambling_vals needs to have (rounded_Er_elements + 1) elements
	       CB_scrambling_vals[i] = gold32(cinit_val, gold32_CB_start_output + (i << ELEMENT_BITS));
            }
        }
        __syncthreads();

        //const uint32_t N_minus_F = TB_params->N - F_val;

#if 0
There are three categories when it comes to buffer accesses w.r.t k0 (affected by rv) and  Kd.
(a) kd >= k0

<---------------------- N bits ----------------------------------->
 -------------------------|---------------|-----------------------
|                         |               |                       |
|                         |               |                       |
 -----------|-------------|---------------|-----------------------
            k0           kd <----- F ----->

Wrap around condition for this CB: N - (F + k0) < Er
First pass: Access [k0, kd) bits i.e., (kd - k0) bits and
            [kd + F, N) bits, i.e., N - (kd + F) bits

(b) k0 >= (kd + F)

<---------------------- N bits ----------------------------------->
 -------------------------|---------------|-----------------------
|                         |               |                       |
|                         |               |                       |
 -------------------------|---------------|-------------|---------
                         kd <----- F ----->             k0

Wrap around condition for this CB: N - k0 < Er
First pass: Access [k0, N) bits i.e., (N - k0) bits. Nothing to skip in this pass.

(c) k0 < (kd + F) && (k0 > kd)

<---------------------- N bits ----------------------------------->
                                     k0
 -------------------------|----------|----|-----------------------
|                         |               |                       |
|                         |               |                       |
 -------------------------|---------------|-----------------------
                         kd <----- F ----->

Wrap around condition for this CB: N - (kd + F) < Er
First pass: Access [kd+F, N) bits i.e., N - (kd + F) bits. Skip only a few bits

TODO: It is still TBD if (c) is possible given the spec. Current code supports (a) and (b).

NB: In all three cases, if a wrap around is possible, the following bits are accessed for each
subsequent wrap around pass:
  Access [0, kd) bits, i.e., Kd bits and
  [kd + F, N) bits, i.e., N - (kd + F) bits

#endif

        int buffer_case = 0;
        int first_pass_bits = 0;

        if (Kd >= k0) {
            buffer_case = 0;
            if (test_model == 0) {
                first_pass_bits = TB_params->Ncb - (F_val + k0);
            } else {
                first_pass_bits = EdivQm_bits;
            }
        } /*else if ((k0 >= Kd + F_val)) {
            buffer_case = 1;
            first_pass_bits = TB_params->N - k0;
        } else {
            buffer_case = 2;
            first_pass_bits = TB_params->N - (F_val + Kd);
        }*/
        else {
            buffer_case = 1;
            first_pass_bits = TB_params->Ncb - k0;
        }

        // Each thread block is working on a CB. Each thread on Er/(32 * blkDimX) distinct elements
        for (int i = threadIdx.x; i < rounded_Er_elements; i += blockDim.x) {

            int index = i << ELEMENT_BITS;
            int read_index = index + k0;
            uint32_t element_read = (index >= first_pass_bits) ? 0 :  ldpc_encoder_output[CB_start_input + (read_index >> ELEMENT_BITS)]; // FIXME

            int EdivQm_block_id = index / EdivQm_bits;
            int EdivQm_bit_id = index - (EdivQm_bits * EdivQm_block_id);

            #pragma unroll 8
            for (int bit_id = 0; bit_id < ELEMENT_SIZE; bit_id++) {

                if (index < tmp_Er) {

                    // Bit selection
                    int new_bit_index = bit_id;
#if 0
                    if (index < first_pass_bits) {
                        if (buffer_case == 1) {
                            read_index = index + k0;
                        } else if (buffer_case == 2) {
                            //read_index = index + k0 + Kd + F_val - k0;
                            read_index = index + Kd + F_val;
                        } else if (buffer_case == 0) {
                            read_index = index + k0;
                            if (read_index >= Kd) read_index += F_val;
                        }
                        element_read = ldpc_encoder_output[CB_start_input + (read_index >> ELEMENT_BITS)]; // not optimal
                        new_bit_index = read_index & ELEMENT_MASK;
                    } else { // This is applicable in all cases
                        read_index = (index - first_pass_bits) % (TB_params->N - F_val);
                        if (read_index >= Kd) read_index += F_val;
                        element_read = ldpc_encoder_output[CB_start_input + (read_index >> ELEMENT_BITS)]; // not optimal
                        new_bit_index = read_index & ELEMENT_MASK;
                    }
#else
                    if (index < first_pass_bits) {
                        if ((buffer_case == 0) && (index + k0 >= Kd)) { // Needed to skip filler bits. Only possible for rv=0 or rv=1
                            read_index = index + k0 + F_val;
                            element_read = ldpc_encoder_output[CB_start_input + (read_index >> ELEMENT_BITS)]; // not optimal
                            new_bit_index = read_index & ELEMENT_MASK;
                        }
                        else if ((k0 & ELEMENT_MASK) != 0) { // N/A for rv=0
                            read_index = index + k0;
                            element_read = ldpc_encoder_output[CB_start_input + (read_index >> ELEMENT_BITS)]; // not optimal
                            new_bit_index = read_index & ELEMENT_MASK;
                        }
                    } else { // This is applicable in all cases
                        read_index = (index - first_pass_bits) % (TB_params->Ncb - F_val);
                        if (read_index >= Kd) read_index += F_val;
                        element_read = ldpc_encoder_output[CB_start_input + (read_index >> ELEMENT_BITS)]; // not optimal
                        new_bit_index = read_index & ELEMENT_MASK;
                    }
#endif
                    uint32_t bit_read = (element_read >> new_bit_index);

                    // Bit interleaving
                    int final_index = (test_model == 0)? (EdivQm_bit_id * Qm_val) + EdivQm_block_id : EdivQm_bit_id; // bit_index within CB_Er block.

                    if (enable_scrambling) {
                        int tmp_final_index = final_index + (gold32_CB_start_output & ELEMENT_MASK); // offset it by # bits off
                        int CB_scrambling_index =  tmp_final_index >> ELEMENT_BITS; // index within shmem CB_scrambling_vals block
                        int CB_scrambling_bit = tmp_final_index & ELEMENT_MASK;

                        uint32_t scrambling_val = CB_scrambling_vals[CB_scrambling_index];
                        uint32_t scrambling_bit = (scrambling_val >> CB_scrambling_bit);
                        bit_read = bit_read ^ scrambling_bit; // bit not masked - will do so later
                    }
                    uint32_t layered_bit_read = bit_read;

                    bit_read = (bit_read & 0x1ULL) <<  (final_index & ELEMENT_MASK);
                    if (!enable_layer_mapping) {
                        atomicOr(&dl_rm_shmem[(final_index >> ELEMENT_BITS)], bit_read);
		    } else { // if layer mapping enabled
                       int tmp_div = EdivQm_bit_id * rev_Nl_val;
                       uint32_t tmp_layer = EdivQm_bit_id - tmp_div * Nl_val; // Don't care about actual layer value at this point.
                       int index_in_layer = (test_model == 0) ? tmp_div * Qm_val + EdivQm_block_id : tmp_div; // in bits
                       if (test_model != 0) { //FIXME ugly
                           tmp_div = tmp_div / Qm_val;
                           int modulo_tmp_div = EdivQm_bit_id - tmp_div * Qm_val * Nl_val;
                           tmp_layer = (modulo_tmp_div < Qm_val) ? 0 : 1; // at most 2 layers supported in TM (testing mode);
                           index_in_layer = tmp_div * Qm_val + ((modulo_tmp_div  < Qm_val) ? modulo_tmp_div : modulo_tmp_div - Qm_val);
                       }

                       int final_layer_index = tmp_layer * emax + index_in_layer;
                       layered_bit_read = (layered_bit_read & 0x1ULL) << (final_layer_index & ELEMENT_MASK);

                       atomicOr(&dl_rm_shmem[(final_layer_index >> ELEMENT_BITS)], layered_bit_read);
                       //if ((threadIdx.x < 32) && (blockIdx.x == 0) && (blockIdx.y == 0)) printf("bit_id %d, shmem index %d\n", bit_id, final_layer_index >> ELEMENT_BITS);
                    }
                }
                read_index += 1;
                index += 1;
                if (EdivQm_bit_id == EdivQm_bits - 1) {
                    EdivQm_bit_id = 0;
                    EdivQm_block_id += 1;
                } else {
                    EdivQm_bit_id += 1;
                }
            }
        }

        __syncthreads();
        if (!enable_layer_mapping) {
            for (int i = threadIdx.x; i < rounded_Er_elements; i+= blockDim.x) {
                rate_matching_output[CB_start_output + i] = dl_rm_shmem[i];
            }
        } else {
            int elements_per_layer = (rounded_Er_elements + Nl_val - 1)/ Nl_val;  //element here is uint32_t
            for (int i = threadIdx.x; i < elements_per_layer * Nl_val; i+= blockDim.x) {
                int layer = i / elements_per_layer;
                uint8_t current_layer = calculate_layer_id(this_TB_port_ids_array[layer], n_scid, nlAbove16);
                int layer_mapped_index = (cmax * num_TBs * current_layer + TB_id * cmax + CB_id) * rounded_Er_elements + (i % elements_per_layer);
                rate_matching_output[layer_mapped_index] = dl_rm_shmem[layer * emax_uints +  (i % elements_per_layer)];
            }
        }
}


#if 0

    // d_rate_matching_input will point to an array organized as follows.
    //  _________ ____________ ______________ ___________ ________________
    // |  TB 0   |  TB 1      |      TB 2    |  ...      | TB (num_TBs-1) |
    // | ________|____________|______________|___________|________________|
    //
    //  where each TBi contains different number of code blocks C of size N.
    //  Code block size is the same across all CBs in a TB but can vary across TBs.
    //  Start of ith TB needs to be computed sequentially (i.e., w.r.t (i-1) TB)

#endif


//Restructuring needed for modulation.
__global__ void restructure_rate_matching_output(dlRateMatchingDescr_t* p_desc) {

    dlRateMatchingDescr_t& desc = *p_desc;
    const uint32_t* __restrict__ orig_rm_output = desc.d_rate_matching_output;
    uint32_t* new_rm_output = desc.d_restructure_rate_matching_output;
    const uint32_t num_TBs = desc.num_TBs;
    const uint32_t* __restrict__ Er_array = desc.d_Er_array;
    const uint32_t cmax = desc.cmax;
    const uint32_t emax = desc.emax;
    const uint32_t max_bits_per_layer = desc.max_bits_per_layer;
    const uint32_t total_layers = desc.num_layers;
    const PdschPerTbParams* __restrict__ workspace =  desc.cfg_workspace;

    uint32_t TB_id = blockIdx.y;
    uint32_t CB_id = blockIdx.x;

    int emax_elements = emax >> 5; //emax is divisible by 32
    int num_layers = workspace[TB_id].Nl;
    int num_CBs = workspace[TB_id].num_CBs;
    uint32_t current_bits_per_layer = workspace[TB_id].G / num_layers;
    uint32_t padded_bits_per_layer = div_round_up<uint32_t>(max_bits_per_layer, 32) * 32; //Have each layer in the restructured output start at uint32_t aligned boundary

    if (CB_id >= num_CBs) return;

    // Update starting offset in bits for current CB; this is a global offset, not layer specific.
    uint32_t layer_restructure_rm_shmem = TB_id * padded_bits_per_layer; //Use max padded bits per layer
    bool before_CB_split_point = (CB_id < Er_array[TB_id * 2]);
    const int CB_Er = Er_array[TB_id * 2 + 1] + ((before_CB_split_point) ? 0 : num_layers * workspace[TB_id].Qm);
    int per_layer_Er = (CB_Er / num_layers); // in bits
    if (before_CB_split_point) {
        layer_restructure_rm_shmem += (CB_id * per_layer_Er);
    } else { // CB after the split point
        layer_restructure_rm_shmem += (current_bits_per_layer - ((num_CBs - CB_id) * per_layer_Er));
    }
    const uint8_t* port_ids_array = desc.d_params[TB_id].port_ids;
    const uint8_t n_scid = desc.d_params[TB_id].n_scid;
    const uint8_t nlAbove16 = desc.d_params[TB_id].nlAbove16;

    for (int potential_layer_id = 0; potential_layer_id < num_layers; potential_layer_id++) {
        int layer_id = calculate_layer_id(port_ids_array[potential_layer_id], n_scid, nlAbove16); // layer_id is the actual layer


        // Update starting offset in bits for current CB; this is a global offset, not layer specific.
        uint32_t restructure_rm_shmem = (layer_id * num_TBs) * padded_bits_per_layer + layer_restructure_rm_shmem;
        uint32_t * output_addr = (&new_rm_output[0]);
        const uint32_t * input_addr = (uint32_t*)&orig_rm_output[(layer_id * cmax * num_TBs + cmax * TB_id + CB_id) * emax_elements];

        //Each CB will need to populate the bit range: [output_start_offset_in_bits, output_end_offset_in_bits)
        uint32_t output_start_offset_in_bits = restructure_rm_shmem;
        uint32_t output_start_offset_in_elements = (output_start_offset_in_bits >> 5);
        uint32_t tmp_rem = (output_start_offset_in_bits & 0x1F);
        uint32_t start_rem = (tmp_rem == 0) ? 0 : 32 - tmp_rem;

        uint32_t output_end_offset_in_bits = restructure_rm_shmem + per_layer_Er;
        uint32_t output_end_offset_in_elements = output_end_offset_in_bits >> 5;
        uint32_t end_rem = (output_end_offset_in_bits & 0x1F);

        //Each thread will process an uint32_t element
        if (end_rem != 0) output_end_offset_in_elements += 1;
        int elements = output_end_offset_in_elements - output_start_offset_in_elements;

        for (int element = threadIdx.x; element < elements; element += blockDim.x) { //uint32_t elements for a CB
            uint32_t read_val = 0;

            if ((element == (elements - 1)) && (end_rem != 0)) {
                if (start_rem != 0) {
                    // Partially update last element of this CB and first of next one
                    read_val = (input_addr[element - 1] >> start_rem);
                    read_val |= ((input_addr[element] & ((1 << start_rem)-1)) << tmp_rem);
                    read_val = (read_val & ((1 << end_rem) -1));
                } else {
                    read_val = input_addr[element];
                }

                // Include partial update of next element, to avoid atomicOr
                uint32_t output_index = (layer_id * num_TBs + TB_id) * cmax + (CB_id + 1);
                if (CB_id == (cmax - 1)) {
                    output_index = (layer_id == (total_layers - 1)) ? 0 : ((layer_id + 1) * num_TBs + TB_id) *  cmax;
                }
                if (output_index != 0) {
                    const uint32_t * next_CB_input_addr = (uint32_t*)&orig_rm_output[output_index * emax_elements];
                    read_val |= ((next_CB_input_addr[0] & ((1 << (32 - end_rem))-1)) << end_rem);
                }
                output_addr[output_start_offset_in_elements + element] = read_val;

            } else if ((element != 0) || (start_rem == 0)) {
                if (start_rem != 0) {
                    read_val = (input_addr[element - 1] >> start_rem);
                    read_val |= ((input_addr[element] & ((1 << start_rem)-1)) << tmp_rem);
                } else {
                    read_val = input_addr[element];
                }
                output_addr[output_start_offset_in_elements + element] = read_val;
            }
        }
    }
}


cuphyStatus_t CUPHYWINAPI cuphySetupDlRateMatching(cuphyDlRateMatchingLaunchConfig_t dlRateMatchingLaunchConfig,
                                                   cuphyPdschStatusOut_t* status,
                                                   const uint32_t* d_rate_matching_input,
                                                   uint32_t* d_rate_matching_output,
                                                   uint32_t* d_restructure_rate_matching_output,
                                                   void* d_modulation_output,
                                                   void* d_xtf_re_map,
                                                   uint16_t max_PRB_BWP,
                                                   int num_TBs,
                                                   int num_layers,
                                                   uint8_t enable_scrambling,
                                                   uint8_t enable_layer_mapping,
                                                   uint8_t enable_modulation,
                                                   uint8_t precoding,
                                                   uint8_t restructure_kernel,
                                                   uint8_t batching,
                                                   uint8_t post_fec_rm_scrambling,
                                                   uint32_t* h_workspace,
                                                   uint32_t* d_workspace, //H2D copy from h_workspace to d_workspace happens within setup if enable_desc_async_copy
                                                   PdschPerTbParams* h_params,
                                                   PdschPerTbParams* d_params, //H2D copy from h_params to d_params should happen outside setup
                                                   PdschDmrsParams* d_dmrs_params,
                                                   PdschUeGrpParams* d_ue_grp_params,
                                                   void* cpu_desc,
                                                   void* gpu_desc,
                                                   uint8_t enable_desc_async_copy,
                                                   cudaStream_t strm)
{

    if (d_rate_matching_input == nullptr) {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if ((!enable_layer_mapping) && (d_rate_matching_output == nullptr)) {
        // The d_rate_matching_output is only used in AAS mode which implies no layer mapping
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if (restructure_kernel && ((d_restructure_rate_matching_output == nullptr) || (num_layers == 0))) {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if (enable_modulation && ((d_dmrs_params == nullptr) || (d_modulation_output == nullptr))) {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if (!h_workspace || !d_workspace || !h_params || !d_params || !cpu_desc || !gpu_desc) {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }
    if ((max_PRB_BWP > MAX_N_PRBS_SUPPORTED) || (max_PRB_BWP == 0)) {
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    dlRateMatchingLaunchConfig->m_kernelArgs[0] = &(dlRateMatchingLaunchConfig->m_desc);
    dlRateMatchingLaunchConfig->m_kernelNodeParams[0].extra = nullptr;
    dlRateMatchingLaunchConfig->m_kernelNodeParams[0].kernelParams = &(dlRateMatchingLaunchConfig->m_kernelArgs[0]);

    dlRateMatchingLaunchConfig->m_kernelNodeParams[1].extra = nullptr;
    dlRateMatchingLaunchConfig->m_kernelNodeParams[1].kernelParams = &(dlRateMatchingLaunchConfig->m_kernelArgs[0]);

    //Set up CPU descriptor.
    dlRateMatchingDescr_t& desc = *(static_cast<dlRateMatchingDescr_t*>(cpu_desc));
    desc.d_rate_matching_input = d_rate_matching_input;
    desc.d_rate_matching_output = d_rate_matching_output;
    desc.d_restructure_rate_matching_output = d_restructure_rate_matching_output;
    desc.max_PRB_BWP = max_PRB_BWP;
    desc.num_TBs = num_TBs;
    desc.d_params = d_dmrs_params;
    desc.d_ue_grp_params = d_ue_grp_params;
    desc.temp_xtf_re_map = (uint16_t*)d_xtf_re_map;

    // Let workspace be as follows k0 first, TB_start_offset and then Er.
    // Populate h_workspace first
    uint32_t* h_k0_array = (uint32_t*) h_workspace;
    uint32_t* h_TB_start_offset_array = (uint32_t*)h_workspace + num_TBs;
    uint32_t* h_Er_array = h_TB_start_offset_array + num_TBs;

    // Compute max number of code blocks across all num_TBs transport blocks.
    // Needed for allocation of Er array.
    uint32_t c_max = 0;
    uint32_t n_max = 0;
    uint32_t max_bits_per_layer = 0;
    for (int i = 0; i < num_TBs; i++) {
        //printf("TB %d TM %d tbSize %d\n", i, h_params[i].testModel, h_params[i].tbSize);
        c_max = max(c_max, h_params[i].num_CBs);
        n_max = max(n_max, round_up_to_next((int)h_params[i].N, 32));
        // Even when testModel == 1, h_params[i].G == h_params[i].tbsize*8;
        max_bits_per_layer = std::max(max_bits_per_layer, h_params[i].G / h_params[i].Nl);
        //printf("TB %d, CBs %d, N %d\n", i, h_params[i].num_CBs, h_params[i].N);
    }
    //printf("cmax %d n_max %d\n", c_max, n_max);

    // Populate internal arrays
    uint32_t er_max = 0; // updated in compute_rate_matching_length function call
    bool     updated_er_max = false;
    int      TB_idx_with_er_max = -1;
    for (int i = 0; i < num_TBs; i++) {
        if (h_params[i].testModel == 0) {
            compute_rate_matching_length(&(h_Er_array[i * 2]), h_params[i].num_CBs,
                                         h_params[i].Qm, h_params[i].Nl, h_params[i].G, er_max, updated_er_max);
            h_k0_array[i] = compute_k0(h_params[i].rv, h_params[i].bg, h_params[i].Ncb, h_params[i].Zc);
        } else {
            compute_rate_matching_length(&(h_Er_array[i * 2]), h_params[i].num_CBs,
                                         h_params[i].Qm, h_params[i].Nl, h_params[i].N, er_max, updated_er_max, true);
            h_k0_array[i] = 0;
        }
        if (updated_er_max) TB_idx_with_er_max = i;
        if (batching) {
            h_TB_start_offset_array[i] = (i == 0) ? 0 : h_TB_start_offset_array[i-1] + ((h_params[i-1].testModel == 0) ? (round_up_to_next((int) h_params[i-1].N, 32) * h_params[i-1].num_CBs) : round_up_to_next((int)h_params[i-1].tbSize*8,32)); //to support different TB configs
        } else {
            h_TB_start_offset_array[i] = i * c_max * n_max; //to support different TB configs
        }
       //printf("i %d, prev offset %d, N %d, CBs %d\n", i,  (i == 0) ? 0 : h_TB_start_offset_array[i-1], (i == 0) ? 0 : h_params[i-1].N, (i == 0) ? 0 : h_params[i-1].num_CBs);
    }
    er_max = div_round_up<uint32_t>(er_max, 32)*32;
    uint32_t rounded_emax = div_round_up<uint32_t>(er_max, 32);
    if (er_max > PDSCH_MAX_ER_PER_CB_BITS) {
        status->status = cuphyPdschStatusType_t::CUPHY_PDSCH_STATUS_UNSUPPORTED_MAX_ER_PER_CB;
        status->ueIdx = TB_idx_with_er_max;
        // status->cellPrmStatIdx will be updated in PDSCH setup to get the mapping of this UE to cell
        return CUPHY_STATUS_INVALID_ARGUMENT;
    }

    desc.d_k0_array = (uint32_t*)d_workspace;
    desc.d_TB_start_offset_array = (uint32_t*)d_workspace + num_TBs;
    desc.d_Er_array = desc.d_TB_start_offset_array + num_TBs;

    size_t workspace_size = num_TBs * sizeof(uint32_t) * (2 + 2);

    desc.enable_scrambling = enable_scrambling;
    desc.enable_layer_mapping = enable_layer_mapping;
    desc.cmax = c_max;
    desc.emax = er_max;
    desc.cfg_workspace = d_params;
    desc.max_bits_per_layer = max_bits_per_layer;
    desc.num_layers = num_layers;
    //printf("emax %d, c_max %d, max_bits_per_layer %d\n", er_max, c_max, max_bits_per_layer);

    // Optional descriptor copy to GPU memory
    // When running as part of a pipeline, it's better to do a single copy of all descriptors in the pipeline.
    if (enable_desc_async_copy) {
        CUDA_CHECK(cudaMemcpyAsync(d_workspace, h_workspace, workspace_size, cudaMemcpyHostToDevice, strm));
        CUDA_CHECK(cudaMemcpyAsync(gpu_desc, cpu_desc, sizeof(dlRateMatchingDescr_t), cudaMemcpyHostToDevice, strm));
    }
    dlRateMatchingLaunchConfig->m_desc = static_cast<dlRateMatchingDescr_t*>(gpu_desc);

    size_t scrambling_shmem_elements = enable_scrambling ? rounded_emax + 1 : 0;
    bool post_fec_rm_scrambling_processing = (post_fec_rm_scrambling == 1);

    if (enable_modulation) {
        // Always update the kernel function, as the presence of precoding for the cells in a cell group
        // can change throughout the cuPHY PDSCH object's lifetime.
        // This is also the case for standalone components.
        cudaFunction_t device_function;
        // The fast path kernel is chosen if and only if all TBs in the cell group meet the fast_path requirement,
        // thus guaranteeing that only a single fused rate matching and modulation kernel is launched per slot.
        const bool use_fast_fused_launch =
            (precoding != 0) && enable_scrambling && enable_layer_mapping && (num_TBs > 0) &&
            std::all_of(h_params, h_params + num_TBs, [](const PdschPerTbParams& params) {
                return params.fast_path;
            });
        //printf("precoding %d, fast fused launch %d, post_fec_rm_scrambling_processing %d\n", precoding, use_fast_fused_launch, post_fec_rm_scrambling_processing);

        // Direct gather (Its nibble interleaver is tied to Qm=8).
        // - 1024QAM TBs still take the fast path via fused_dl_rm_and_modulation_fast.
        //
        // Direct gather needs every TB's Kd and F nibble-aligned so a 4-bit field can never straddle the filler boundary.
        // - This holds when Zc is even (derivation at bit_interleave_256qam_rv0_nibble_direct_aligned).
        // - The odd lifting sizes Zc in {3, 5, 7, 9, 11, 13, 15} fall back to the compaction kernel below (rare).
        const bool use_fast_direct_fused_launch =
            dl_rm_fast_allow_direct && use_fast_fused_launch &&
            std::all_of(h_params, h_params + num_TBs, [](const PdschPerTbParams& params) {
                if(params.Qm != CUPHY_QAM_256) {
                    return false;
                }
                const int Kd = static_cast<int>(params.K) - 2 * static_cast<int>(params.Zc) - static_cast<int>(params.F);
                return ((Kd | static_cast<int>(params.F)) & 3) == 0;
            });

        // fused_post_rm_scrambling_fast is 256QAM-only with no Qm dispatch, unlike fused_dl_rm_and_modulation_fast.
        // So require all-256QAM before taking the fast post-FEC launch; otherwise fall back to the generic fused_post_rm_scrambling<true> below.
        const bool all_TBs_256qam =
            std::all_of(h_params, h_params + num_TBs, [](const PdschPerTbParams& params) {
                return params.Qm == CUPHY_QAM_256;
            });
        const bool post_fec_scrambling_permits_fast_launch = !post_fec_rm_scrambling_processing || all_TBs_256qam;
        const bool use_fast_post_fec_scrambling_launch = use_fast_fused_launch && post_fec_scrambling_permits_fast_launch;

        // Kernel selected below when precoding != 0 and use_fast_fused_launch holds (all TBs
        // fast_path-eligible), as a function of the two Qm-sensitive dispatch decisions:
        // (4x4 means 4 layers and 4 ports)
        //
        // POST_FEC_RM_SCRAMBLING | QAM (4x4) | Kernel selected
        // -----------------------|-----------|--------------------------------------------
        //         off            |  256QAM   | fused_dl_rm_and_modulation_fast_direct/_fast
        //         off            | 1024QAM   | fused_dl_rm_and_modulation_fast (per-TB Qm dispatch)
        //         on             |  256QAM   | fused_post_rm_scrambling_fast
        //         on             | 1024QAM   | fused_post_rm_scrambling<true> (generic, per-TB Qm-correct)
        if (precoding == 0) {
            {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&device_function, (post_fec_rm_scrambling_processing) ? reinterpret_cast<void*>(fused_post_rm_scrambling<false>) : reinterpret_cast<void*>(fused_dl_rm_and_modulation<false>)));}
            // In some cases, shmem_size may exceed 48KB, which requires an explicit opt-in.
            // For example, a single UE with an allocation of 273 PRBs, 13 data symbols, 4 layers, 4 layers,
            // and mcsTable=2 and mcsIndex=0 (i.e., lowest code-rate) would require 70984 of shared memory.
            // Note if shmem_size is greater than the max. supported option on that GPU, the call below would fail. FIXME TBD if this is possible in case of retransmission
            // See cuFuncSetAttribute call below
            //CUDA_CHECK(cudaFuncSetAttribute(fused_dl_rm_and_modulation<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size));
#if 0
            /*cudaFuncAttributes attr;
            CUDA_CHECK(cudaFuncGetAttributes(&attr, fused_dl_rm_and_modulation<false>));
            if (attr.maxDynamicSharedSizeBytes < shmem_size) {
                printf("attr.maxDynamicSharedSizeBytes %d but shmem_size %d \n", attr.maxDynamicSharedSizeBytes, shmem_size);
			CUDA_CHECK(cudaFuncSetAttribute(fused_dl_rm_and_modulation<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size));
            }*/
#endif
        } else if (use_fast_post_fec_scrambling_launch) {
            // The direct-gather specialization only covers the non-post-FEC-scrambling path.
            void* fast_fn = use_fast_direct_fused_launch
                                ? reinterpret_cast<void*>(fused_dl_rm_and_modulation_fast_direct)
                                : reinterpret_cast<void*>(fused_dl_rm_and_modulation_fast);
            {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&device_function, (post_fec_rm_scrambling_processing) ? reinterpret_cast<void*>(fused_post_rm_scrambling_fast) : fast_fn));}
        } else {
            {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&device_function, (post_fec_rm_scrambling_processing) ? reinterpret_cast<void*>(fused_post_rm_scrambling<true>) : reinterpret_cast<void*>(fused_dl_rm_and_modulation<true>)));}
            // In some cases, shmem_size may exceed 48KB, which requires an explicit opt-in. See earlier comment too. See cuFuncSetAttribute call below
            //CUDA_CHECK(cudaFuncSetAttribute(fused_dl_rm_and_modulation<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size));
        }

        // calculate the size of shared memory
        size_t shmem_size = 0;
        if (!use_fast_post_fec_scrambling_launch)
        {
            size_t rm_shmem_elements = rounded_emax;  // scale = 1, no layer mapping in shmem
            shmem_size = (scrambling_shmem_elements + rm_shmem_elements) * sizeof(uint32_t);
        } else {
            // Of the 3 fast kernels:
            // - fused_post_rm_scrambling_fast (POST_FEC_RM_SCRAMBLING variant):256QAM-only
            // - fused_dl_rm_and_modulation_fast_direct: 256QAM-only. Direct-gather optimization in interleaver.
            // - fused_dl_rm_and_modulation_fast can dispatch to 1024qam_4layer_4port
            const bool may_dispatch_1024qam_fast_path =
                !post_fec_rm_scrambling_processing && !use_fast_direct_fused_launch &&
                std::any_of(h_params, h_params + num_TBs, [](const PdschPerTbParams& params) {
                    return params.Qm == CUPHY_QAM_1024;
                });

            if (may_dispatch_1024qam_fast_path) {
                // dl_rm_and_mod_precode_1024qam_4layer_4port keeps its own layout
                // (rounded_emax * MAX_DL_LAYERS_PER_TB + scrambling), unlike the compact layout below.
                const size_t layer_mapping_shmem_elements = rounded_emax * MAX_DL_LAYERS_PER_TB;
                shmem_size = (scrambling_shmem_elements + layer_mapping_shmem_elements) * sizeof(uint32_t);
            } else {
                /* Fast path layout: [staged encoder out][compacted or direct output][scrambling].
                   Sized exactly, replacing the fixed 4*rounded_emax carve-up whose implicit
                   "ceil(F/32) + 4 <= rounded_emax" invariant was undocumented.
                   This also covers fused_post_rm_scrambling_fast, which needs only rounded_emax. */
                size_t max_filler_words = 0;
                for(int t = 0; t < num_TBs; ++t) {
                    max_filler_words = std::max(max_filler_words, static_cast<size_t>((h_params[t].F + 31U) / 32U));
                }
                const size_t enc_words   = rounded_emax + max_filler_words + 1;
                const size_t out_words   = rounded_emax;
                const size_t scram_words = rounded_emax + 1;
                shmem_size = (enc_words + out_words + scram_words) * sizeof(uint32_t);
            }
        }

#if CUDA_VERSION < 13020
        CU_CHECK(cuFuncSetAttribute(device_function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shmem_size));
#else
        // The explicit dynamic shared memory opt-in is no longer needed, as the corresponding graph kernel node in pdsch_tx.cpp has been
        // created with the non-portable shared memory mode attribute.
        // In stream mode, the caller should launch this via launch_kernel_ex() API with the last arg set to true to set the non-portable shared memory mode attribute

        // Please note, this now becomes the responsibility of the caller (maybe not ideal).
        // Alternatively, we could update dlRateMatchingLaunchConfig to point to a CUlaunchCOnfig instead of  CUDA_KERNEL_NODE_PARAMS or
        // extend it to include a bool that expresses if shared mem opt-in is needed.
#endif
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].func = device_function;

        // Fused rate-matching + modulation kernel.
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].blockDimX =
            use_fast_post_fec_scrambling_launch ? NUM_FUSED_DL_RM_FAST_THREADS : NUM_FUSED_DL_RM_GENERIC_THREADS;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].blockDimY = 1;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].blockDimZ = 1;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].gridDimX  = desc.cmax;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].gridDimY  = num_TBs;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].gridDimZ  = 1;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].sharedMemBytes = shmem_size;
    } else {
        // Separate rate-matching + restructuring kernels
        cudaFunction_t rm_device_function, restructuring_device_function;

        // Always update the kernel functions, as the presence of precoding for the cells in a cell group
        // can change throughout the cuPHY PDSCH object's lifetime.
        // This is also the case for standalone components.
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&rm_device_function, reinterpret_cast<void*>(dl_rate_matching)));}
        {MemtraceDisableScope md; CUDA_CHECK(cudaGetFuncBySymbol(&restructuring_device_function, reinterpret_cast<void*>(restructure_rate_matching_output)));}
        // calculate the size of shared memory
        size_t layer_mapping_shmem_elements = (enable_layer_mapping) ? rounded_emax * MAX_DL_LAYERS_PER_TB : rounded_emax;
        size_t shmem_size = (scrambling_shmem_elements + layer_mapping_shmem_elements) * sizeof(uint32_t);
        CUDA_CHECK(cudaFuncSetAttribute(dl_rate_matching, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size));

        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].func = rm_device_function;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[1].func = restructuring_device_function;

        // For rate matching kernel
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].blockDimX = NUM_FUSED_DL_RM_GENERIC_THREADS;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].blockDimY = 1;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].blockDimZ = 1;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].gridDimX  = desc.cmax;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].gridDimY  = num_TBs;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].gridDimZ  = 1;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[0].sharedMemBytes = shmem_size;

        // For restructuring kernel
        dlRateMatchingLaunchConfig->m_kernelNodeParams[1].blockDimX = 256;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[1].blockDimY = 1;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[1].blockDimZ = 1;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[1].gridDimX  = desc.cmax;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[1].gridDimY  = num_TBs;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[1].gridDimZ  = 1;
        dlRateMatchingLaunchConfig->m_kernelNodeParams[1].sharedMemBytes = 0;
    }

    return CUPHY_STATUS_SUCCESS;
}
