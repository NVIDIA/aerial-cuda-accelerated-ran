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

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <vector>
#include <cuda_runtime.h>

#include "cumac.h"

template <typename T>
using pfmTuple = std::tuple<T, uint32_t, uint32_t>;

// =====================================================================
// Coverage test helpers
// =====================================================================

static void cov_cpu_dl_sort(const cumac_pfm_cell_info_t& cell_in,
                             cumac::PFM_CELL_INFO_MANAGE& cell_main,
                             int qosType, int maxOut,
                             cumac_pfm_dl_output_info_t* out)
{
    std::vector<pfmTuple<float>> pfmList;
    for (int ueLcIdx = 0; ueLcIdx < (int)cell_in.num_ue * CUMAC_PFM_MAX_NUM_LC_PER_UE; ueLcIdx++) {
        int ue_idx = ueLcIdx / CUMAC_PFM_MAX_NUM_LC_PER_UE;
        int lc_idx = ueLcIdx % CUMAC_PFM_MAX_NUM_LC_PER_UE;
        const auto& ue = cell_in.ue_info[ue_idx];
        const auto& lc = ue.dl_lc_info[lc_idx];
        if ((ue.flags & 0x01) && (lc.flags & 0x01) && (lc.qos_type == (uint8_t)qosType)) {
            uint32_t id = ue.id;
            float ravg;
            if (lc.flags & 0x02) {
                ravg = 1.0f;
            } else {
                ravg = (float)cell_main.ue_info_manage[id].ravg_dl_lc[lc_idx] * (1.0f - CUMAC_PFM_IIR_ALPHA)
                     + CUMAC_PFM_IIR_ALPHA * (float)lc.tbs_scheduled / (float)ue.num_layers_dl / CUMAC_PFM_SLOT_DURATION;
            }
            cell_main.ue_info_manage[id].ravg_dl_lc[lc_idx] = (uint32_t)ravg;
            pfmTuple<float> t;
            std::get<0>(t) = (float)ue.rcurrent_dl / ravg;
            std::get<1>(t) = ue.rnti;
            std::get<2>(t) = (uint32_t)lc_idx;
            pfmList.push_back(t);
        }
    }
    std::sort(pfmList.begin(), pfmList.end(), [](pfmTuple<float> a, pfmTuple<float> b) {
        return (std::get<0>(a) > std::get<0>(b)) ||
               (std::get<0>(a) == std::get<0>(b) && std::get<1>(a) < std::get<1>(b)) ||
               (std::get<0>(a) == std::get<0>(b) && std::get<1>(a) == std::get<1>(b) && std::get<2>(a) < std::get<2>(b));
    });
    for (int i = 0; i < maxOut; i++) {
        if (i < (int)pfmList.size()) {
            out[i].rnti   = (uint16_t)std::get<1>(pfmList[i]);
            out[i].lc_id  = (uint8_t)std::get<2>(pfmList[i]);
        } else {
            out[i].rnti  = CUMAC_INVALID_RNTI;
            out[i].lc_id = 0;
        }
    }
}

static void cov_cpu_ul_sort(const cumac_pfm_cell_info_t& cell_in,
                             cumac::PFM_CELL_INFO_MANAGE& cell_main,
                             int qosType, int maxOut,
                             cumac_pfm_ul_output_info_t* out)
{
    std::vector<pfmTuple<float>> pfmList;
    for (int ueLcIdx = 0; ueLcIdx < (int)cell_in.num_ue * CUMAC_PFM_MAX_NUM_LCG_PER_UE; ueLcIdx++) {
        int ue_idx  = ueLcIdx / CUMAC_PFM_MAX_NUM_LCG_PER_UE;
        int lcg_idx = ueLcIdx % CUMAC_PFM_MAX_NUM_LCG_PER_UE;
        const auto& ue  = cell_in.ue_info[ue_idx];
        const auto& lcg = ue.ul_lcg_info[lcg_idx];
        if ((ue.flags & 0x02) && (lcg.flags & 0x01) && (lcg.qos_type == (uint8_t)qosType)) {
            uint32_t id = ue.id;
            float ravg;
            if (lcg.flags & 0x02) {
                ravg = 1.0f;
            } else {
                ravg = (float)cell_main.ue_info_manage[id].ravg_ul_lcg[lcg_idx] * (1.0f - CUMAC_PFM_IIR_ALPHA)
                     + CUMAC_PFM_IIR_ALPHA * (float)lcg.tbs_scheduled / (float)ue.num_layers_ul / CUMAC_PFM_SLOT_DURATION;
            }
            cell_main.ue_info_manage[id].ravg_ul_lcg[lcg_idx] = (uint32_t)ravg;
            pfmTuple<float> t;
            std::get<0>(t) = (float)ue.rcurrent_ul / ravg;
            std::get<1>(t) = ue.rnti;
            std::get<2>(t) = (uint32_t)lcg_idx;
            pfmList.push_back(t);
        }
    }
    std::sort(pfmList.begin(), pfmList.end(), [](pfmTuple<float> a, pfmTuple<float> b) {
        return (std::get<0>(a) > std::get<0>(b)) ||
               (std::get<0>(a) == std::get<0>(b) && std::get<1>(a) < std::get<1>(b)) ||
               (std::get<0>(a) == std::get<0>(b) && std::get<1>(a) == std::get<1>(b) && std::get<2>(a) < std::get<2>(b));
    });
    for (int i = 0; i < maxOut; i++) {
        if (i < (int)pfmList.size()) {
            out[i].rnti   = (uint16_t)std::get<1>(pfmList[i]);
            out[i].lcg_id = (uint8_t)std::get<2>(pfmList[i]);
        } else {
            out[i].rnti   = CUMAC_INVALID_RNTI;
            out[i].lcg_id = 0;
        }
    }
}

static void cov_cpu_pfm_sort(const cumac_pfm_cell_info_t& cell_in,
                              cumac::PFM_CELL_INFO_MANAGE& cell_main,
                              cumac_pfm_output_cell_info_t& cell_out)
{
    const int maxOut = cell_in.num_ue * CUMAC_PFM_MAX_NUM_LC_PER_UE;
    cov_cpu_dl_sort(cell_in, cell_main, 0, maxOut, cell_out.dl_gbr_critical);
    cov_cpu_dl_sort(cell_in, cell_main, 1, maxOut, cell_out.dl_gbr_non_critical);
    cov_cpu_dl_sort(cell_in, cell_main, 2, maxOut, cell_out.dl_ngbr_critical);
    cov_cpu_dl_sort(cell_in, cell_main, 3, maxOut, cell_out.dl_ngbr_non_critical);
    cov_cpu_dl_sort(cell_in, cell_main, 4, maxOut, cell_out.dl_mbr_non_critical);
    cov_cpu_ul_sort(cell_in, cell_main, 0, maxOut, cell_out.ul_gbr_critical);
    cov_cpu_ul_sort(cell_in, cell_main, 1, maxOut, cell_out.ul_gbr_non_critical);
    cov_cpu_ul_sort(cell_in, cell_main, 2, maxOut, cell_out.ul_ngbr_critical);
    cov_cpu_ul_sort(cell_in, cell_main, 3, maxOut, cell_out.ul_ngbr_non_critical);
    cov_cpu_ul_sort(cell_in, cell_main, 4, maxOut, cell_out.ul_mbr_non_critical);
}

static bool cov_validate(const char* name,
                          const cumac_pfm_cell_info_t& cell_in,
                          const cumac_pfm_output_cell_info_t& gpu,
                          const cumac_pfm_output_cell_info_t& cpu)
{
    // Compare the FULL output capacity the CPU reference populates, not just
    // the first num_ue slots, and never stop at the first sentinel: the CPU
    // writes CUMAC_INVALID_RNTI into every unused slot, so walking the whole
    // range also proves the GPU did not emit extra or stale entries in the
    // tail. Stopping early (or bounding by num_ue) would let those through.
    const std::size_t dlOut =
        static_cast<std::size_t>(cell_in.num_ue) * CUMAC_PFM_MAX_NUM_LC_PER_UE;
    const std::size_t ulOut =
        static_cast<std::size_t>(cell_in.num_ue) * CUMAC_PFM_MAX_NUM_LCG_PER_UE;

    struct { const cumac_pfm_dl_output_info_t* g; const cumac_pfm_dl_output_info_t* c; const char* label; } dl_checks[] = {
        { gpu.dl_gbr_critical,     cpu.dl_gbr_critical,     "DL_GBR_CRIT"     },
        { gpu.dl_gbr_non_critical, cpu.dl_gbr_non_critical, "DL_GBR_NONCRIT"  },
        { gpu.dl_ngbr_critical,    cpu.dl_ngbr_critical,    "DL_NGBR_CRIT"    },
        { gpu.dl_ngbr_non_critical,cpu.dl_ngbr_non_critical,"DL_NGBR_NONCRIT" },
        { gpu.dl_mbr_non_critical, cpu.dl_mbr_non_critical, "DL_MBR_NONCRIT"  },
    };
    for (auto& ch : dl_checks) {
        for (std::size_t i = 0; i < dlOut; i++) {
            // `lc_id` is only meaningful while `rnti != CUMAC_INVALID_RNTI`.
            // Past the end of the sorted list the kernel leaves its 0xFF init
            // value in the id field while the host reference writes 0, so
            // comparing it there would flag a field the contract does not
            // define. Requiring both sides to agree on *validity* still
            // catches a GPU entry the CPU does not have (and vice versa),
            // which is the tail case this full-range walk exists for.
            const bool bothInvalid = ch.g[i].rnti == CUMAC_INVALID_RNTI &&
                                     ch.c[i].rnti == CUMAC_INVALID_RNTI;
            if (bothInvalid) {
                continue;
            }
            if (ch.g[i].rnti != ch.c[i].rnti || ch.g[i].lc_id != ch.c[i].lc_id) {
                ADD_FAILURE() << "[" << name << "] " << ch.label << "[" << i << "]: GPU(rnti="
                              << ch.g[i].rnti << ",lc=" << static_cast<unsigned>(ch.g[i].lc_id)
                              << ") != CPU(rnti=" << ch.c[i].rnti << ",lc="
                              << static_cast<unsigned>(ch.c[i].lc_id) << ")";
                return false;
            }
        }
    }
    struct { const cumac_pfm_ul_output_info_t* g; const cumac_pfm_ul_output_info_t* c; const char* label; } ul_checks[] = {
        { gpu.ul_gbr_critical,     cpu.ul_gbr_critical,     "UL_GBR_CRIT"     },
        { gpu.ul_gbr_non_critical, cpu.ul_gbr_non_critical, "UL_GBR_NONCRIT"  },
        { gpu.ul_ngbr_critical,    cpu.ul_ngbr_critical,    "UL_NGBR_CRIT"    },
        { gpu.ul_ngbr_non_critical,cpu.ul_ngbr_non_critical,"UL_NGBR_NONCRIT" },
        { gpu.ul_mbr_non_critical, cpu.ul_mbr_non_critical, "UL_MBR_NONCRIT"  },
    };
    for (auto& ch : ul_checks) {
        for (std::size_t i = 0; i < ulOut; i++) {
            // Same don't-care rule as the DL loop above.
            const bool bothInvalid = ch.g[i].rnti == CUMAC_INVALID_RNTI &&
                                     ch.c[i].rnti == CUMAC_INVALID_RNTI;
            if (bothInvalid) {
                continue;
            }
            if (ch.g[i].rnti != ch.c[i].rnti || ch.g[i].lcg_id != ch.c[i].lcg_id) {
                ADD_FAILURE() << "[" << name << "] " << ch.label << "[" << i << "]: GPU(rnti="
                              << ch.g[i].rnti << ",lcg=" << static_cast<unsigned>(ch.g[i].lcg_id)
                              << ") != CPU(rnti=" << ch.c[i].rnti << ",lcg="
                              << static_cast<unsigned>(ch.c[i].lcg_id) << ")";
                return false;
            }
        }
    }
    return true;
}

// Build a minimal cell_info: 3 UEs, 1 LC/LCG each, all qos_type=0
static void cov_build_cell(cumac_pfm_cell_info_t& cell, uint8_t ue_flags,
                            uint8_t dl_lc_flags, uint8_t ul_lcg_flags)
{
    memset(&cell, 0, sizeof(cell));
    cell.num_ue = 3;
    cell.num_lc_per_ue  = 1;
    cell.num_lcg_per_ue = 1;
    for (int q = 0; q < CUMAC_PFM_NUM_QOS_TYPES_DL + CUMAC_PFM_NUM_QOS_TYPES_UL; q++) {
        cell.num_output_sorted_lc[q] = 3;
    }
    // UE0: rnti=1, id=0, rcurrent_dl=3M, rcurrent_ul=1M
    // UE1: rnti=2, id=1, rcurrent_dl=2M, rcurrent_ul=2M
    // UE2: rnti=3, id=2, rcurrent_dl=1M, rcurrent_ul=3M
    static const uint32_t rdl[3] = {3000000, 2000000, 1000000};
    static const uint32_t rul[3] = {1000000, 2000000, 3000000};
    for (int u = 0; u < 3; u++) {
        auto& ue = cell.ue_info[u];
        ue.rnti = (uint16_t)(u + 1);
        ue.id   = (uint16_t)u;
        ue.rcurrent_dl   = rdl[u];
        ue.rcurrent_ul   = rul[u];
        ue.num_layers_dl = 1;
        ue.num_layers_ul = 1;
        ue.flags         = ue_flags;
        ue.dl_lc_info[0].tbs_scheduled = 500; // small, well below 2^24
        ue.dl_lc_info[0].flags    = dl_lc_flags;
        ue.dl_lc_info[0].qos_type = 0;
        ue.ul_lcg_info[0].tbs_scheduled = 500;
        ue.ul_lcg_info[0].flags    = ul_lcg_flags;
        ue.ul_lcg_info[0].qos_type = 0;
    }
}

// Build a 5-UE cell with one UE per qos_type — exercises all 5 DL and 5 UL kernel paths
static void cov_build_cell_all_qos(cumac_pfm_cell_info_t& cell, uint8_t ue_flags,
                                    uint8_t lc_flags, uint8_t lcg_flags)
{
    memset(&cell, 0, sizeof(cell));
    cell.num_ue = 5;
    cell.num_lc_per_ue  = 1;
    cell.num_lcg_per_ue = 1;
    for (int q = 0; q < CUMAC_PFM_NUM_QOS_TYPES_DL + CUMAC_PFM_NUM_QOS_TYPES_UL; q++)
        cell.num_output_sorted_lc[q] = cell.num_ue;
    static const uint32_t rdl[5] = {5000000, 4000000, 3000000, 2000000, 1000000};
    static const uint32_t rul[5] = {1000000, 2000000, 3000000, 4000000, 5000000};
    for (int u = 0; u < 5; u++) {
        auto& ue = cell.ue_info[u];
        ue.rnti = (uint16_t)(u + 1);
        ue.id   = (uint16_t)u;
        ue.rcurrent_dl   = rdl[u];
        ue.rcurrent_ul   = rul[u];
        ue.num_layers_dl = 1;
        ue.num_layers_ul = 1;
        ue.flags         = ue_flags;
        ue.dl_lc_info[0].tbs_scheduled = 500;
        ue.dl_lc_info[0].flags    = lc_flags;
        ue.dl_lc_info[0].qos_type = (uint8_t)u;  // UE u → DL qos_type u (0-4)
        ue.ul_lcg_info[0].tbs_scheduled = 500;
        ue.ul_lcg_info[0].flags    = lcg_flags;
        ue.ul_lcg_info[0].qos_type = (uint8_t)u;  // UE u → UL qos_type u (0-4)
    }
}

// Build a max-config cell: 512 UE, 4 DL LC / 4 UL LCG each, qos_types cycling 0-3
static void cov_build_cell_max_config(cumac_pfm_cell_info_t& cell, uint8_t ue_flags,
                                       uint8_t lc_flags, uint8_t lcg_flags)
{
    constexpr uint16_t num_ue  = CUMAC_PFM_MAX_NUM_UE_PER_CELL;  // 512
    constexpr uint8_t  num_lc  = CUMAC_PFM_MAX_NUM_LC_PER_UE;    // 4
    constexpr uint8_t  num_lcg = CUMAC_PFM_MAX_NUM_LCG_PER_UE;   // 4

    memset(&cell, 0, sizeof(cell));
    cell.num_ue         = num_ue;
    cell.num_lc_per_ue  = num_lc;
    cell.num_lcg_per_ue = num_lcg;
    for (int q = 0; q < CUMAC_PFM_NUM_QOS_TYPES_DL + CUMAC_PFM_NUM_QOS_TYPES_UL; q++)
        cell.num_output_sorted_lc[q] = num_ue;  // up to num_ue entries per qos bucket

    for (int u = 0; u < num_ue; u++) {
        auto& ue = cell.ue_info[u];
        ue.rnti          = (uint16_t)(u + 1);
        ue.id            = (uint16_t)u;
        ue.rcurrent_dl   = (uint32_t)(1000000u + (uint32_t)u * 1000u);
        ue.rcurrent_ul   = (uint32_t)(5000000u - (uint32_t)u * 1000u);
        ue.num_layers_dl = 1;
        ue.num_layers_ul = 1;
        ue.flags         = ue_flags;
        for (int lc = 0; lc < num_lc; lc++) {
            ue.dl_lc_info[lc].tbs_scheduled = (uint32_t)(500u + (uint32_t)lc * 100u);
            ue.dl_lc_info[lc].flags    = lc_flags;
            ue.dl_lc_info[lc].qos_type = (uint8_t)(lc % CUMAC_PFM_NUM_QOS_TYPES_DL);
        }
        for (int lcg = 0; lcg < num_lcg; lcg++) {
            ue.ul_lcg_info[lcg].tbs_scheduled = (uint32_t)(500u + (uint32_t)lcg * 100u);
            ue.ul_lcg_info[lcg].flags    = lcg_flags;
            ue.ul_lcg_info[lcg].qos_type = (uint8_t)(lcg % CUMAC_PFM_NUM_QOS_TYPES_UL);
        }
    }
}

int run_coverage_tests(cudaStream_t strm)
{
    constexpr uint16_t MAX_CELLS = CUMAC_PFM_MAX_NUM_CELL;  // 40

    uint8_t* gpu_in  = nullptr;
    uint8_t* host_out = nullptr;
    CUDA_CHECK_ERR(cudaMalloc(&gpu_in, sizeof(cumac_pfm_cell_info_t) * MAX_CELLS));
    CUDA_CHECK_ERR(cudaMallocHost(&host_out, sizeof(cumac_pfm_output_cell_info_t) * MAX_CELLS));

    cumac::pfmSortTask task;
    task.num_cell = 1;  // updated per-block for multi-cell blocks below
    task.strm     = strm;
    task.gpu_buf  = gpu_in;

    int result = 0;

    // Two-slot run: slot 0 resets the IIR state, slot 1 uses the IIR update.
    {
        cumac::pfmSort pfmSortObj; // destructor called at end of this block

        cumac::PFM_CELL_INFO_MANAGE cell_main_ref;
        memset(&cell_main_ref, 0, sizeof(cell_main_ref));

        cumac_pfm_cell_info_t   cell_in;
        cumac_pfm_output_cell_info_t cpu_out, gpu_out_s;

        // Slot 0: reset path
        cov_build_cell(cell_in, 0x03, 0x03, 0x03);
        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, &cell_in, sizeof(cumac_pfm_cell_info_t),
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        memset(&cpu_out, 0, sizeof(cpu_out));
        cov_cpu_pfm_sort(cell_in, cell_main_ref, cpu_out);
        memcpy(&gpu_out_s, host_out, sizeof(cumac_pfm_output_cell_info_t));
        if (!cov_validate("slot0_reset", cell_in, gpu_out_s, cpu_out)) {
            result = -1;
        }

        // Slot 1: IIR computation path (flags=0x01, no reset)
        cov_build_cell(cell_in, 0x03, 0x01, 0x01);
        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, &cell_in, sizeof(cumac_pfm_cell_info_t),
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        memset(&cpu_out, 0, sizeof(cpu_out));
        cov_cpu_pfm_sort(cell_in, cell_main_ref, cpu_out);
        memcpy(&gpu_out_s, host_out, sizeof(cumac_pfm_output_cell_info_t));
        if (!cov_validate("slot1_IIR", cell_in, gpu_out_s, cpu_out)) {
            result = -1;
        }
    }

    // UE0 marked DL-inactive (ue_info.flags=0x02).
    {
        cumac::pfmSort pfmSortObj;
        cumac::PFM_CELL_INFO_MANAGE cell_main_ref;
        memset(&cell_main_ref, 0, sizeof(cell_main_ref));

        cumac_pfm_cell_info_t cell_in;
        cov_build_cell(cell_in, 0x03, 0x03, 0x03);
        cell_in.ue_info[0].flags = 0x02; // DL inactive for UE0

        cumac_pfm_output_cell_info_t cpu_out, gpu_out_s;
        memset(&cpu_out, 0, sizeof(cpu_out));
        cov_cpu_pfm_sort(cell_in, cell_main_ref, cpu_out);

        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, &cell_in, sizeof(cumac_pfm_cell_info_t),
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        memcpy(&gpu_out_s, host_out, sizeof(cumac_pfm_output_cell_info_t));
        if (!cov_validate("UE_DL_inactive", cell_in, gpu_out_s, cpu_out)) {
            result = -1;
        }
    }

    // UE2 marked UL-inactive (ue_info.flags=0x01).
    {
        cumac::pfmSort pfmSortObj;
        cumac::PFM_CELL_INFO_MANAGE cell_main_ref;
        memset(&cell_main_ref, 0, sizeof(cell_main_ref));

        cumac_pfm_cell_info_t cell_in;
        cov_build_cell(cell_in, 0x03, 0x03, 0x03);
        cell_in.ue_info[2].flags = 0x01; // UL inactive for UE2

        cumac_pfm_output_cell_info_t cpu_out, gpu_out_s;
        memset(&cpu_out, 0, sizeof(cpu_out));
        cov_cpu_pfm_sort(cell_in, cell_main_ref, cpu_out);

        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, &cell_in, sizeof(cumac_pfm_cell_info_t),
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        memcpy(&gpu_out_s, host_out, sizeof(cumac_pfm_output_cell_info_t));
        if (!cov_validate("UE_UL_inactive", cell_in, gpu_out_s, cpu_out)) {
            result = -1;
        }
    }

    // UE0\'s DL LC0 marked invalid.
    {
        cumac::pfmSort pfmSortObj;
        cumac::PFM_CELL_INFO_MANAGE cell_main_ref;
        memset(&cell_main_ref, 0, sizeof(cell_main_ref));

        cumac_pfm_cell_info_t cell_in;
        cov_build_cell(cell_in, 0x03, 0x03, 0x03);
        cell_in.ue_info[0].dl_lc_info[0].flags = 0x00; // LC invalid for UE0 DL

        cumac_pfm_output_cell_info_t cpu_out, gpu_out_s;
        memset(&cpu_out, 0, sizeof(cpu_out));
        cov_cpu_pfm_sort(cell_in, cell_main_ref, cpu_out);

        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, &cell_in, sizeof(cumac_pfm_cell_info_t),
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        memcpy(&gpu_out_s, host_out, sizeof(cumac_pfm_output_cell_info_t));
        if (!cov_validate("LC_inactive", cell_in, gpu_out_s, cpu_out)) {
            result = -1;
        }
    }

    // UE0\'s UL LCG0 marked invalid.
    {
        cumac::pfmSort pfmSortObj;
        cumac::PFM_CELL_INFO_MANAGE cell_main_ref;
        memset(&cell_main_ref, 0, sizeof(cell_main_ref));

        cumac_pfm_cell_info_t cell_in;
        cov_build_cell(cell_in, 0x03, 0x03, 0x03);
        cell_in.ue_info[0].ul_lcg_info[0].flags = 0x00; // LCG invalid for UE0 UL

        cumac_pfm_output_cell_info_t cpu_out, gpu_out_s;
        memset(&cpu_out, 0, sizeof(cpu_out));
        cov_cpu_pfm_sort(cell_in, cell_main_ref, cpu_out);

        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, &cell_in, sizeof(cumac_pfm_cell_info_t),
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));

        memcpy(&gpu_out_s, host_out, sizeof(cumac_pfm_output_cell_info_t));
        if (!cov_validate("LCG_inactive", cell_in, gpu_out_s, cpu_out)) {
            result = -1;
        }
    }

    // 40 cells, all qos_types active, two-slot run.
    {
        const uint16_t nc = MAX_CELLS;  // 40
        cumac::pfmSort pfmSortObj;

        std::vector<cumac_pfm_cell_info_t>      cell_arr(nc);
        std::vector<cumac_pfm_output_cell_info_t> cpu_out_arr(nc);
        std::vector<cumac::PFM_CELL_INFO_MANAGE> cell_main_arr(nc);
        for (auto& cm : cell_main_arr) {
            memset(&cm, 0, sizeof(cm));
        }

        // Slot 0: all cells, all qos_types, reset
        for (int c = 0; c < nc; c++) {
            cov_build_cell_all_qos(cell_arr[c], 0x03, 0x03, 0x03);
            memset(&cpu_out_arr[c], 0, sizeof(cpu_out_arr[c]));
            cov_cpu_pfm_sort(cell_arr[c], cell_main_arr[c], cpu_out_arr[c]);
        }
        task.num_cell = nc;
        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, cell_arr.data(),
                                       sizeof(cumac_pfm_cell_info_t) * nc,
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        {
            const auto* gout = reinterpret_cast<const cumac_pfm_output_cell_info_t*>(host_out);
            for (int c : {0, nc / 2, nc - 1}) {
                char nb[64]; snprintf(nb, sizeof(nb), "c%d_slot0_reset", c);
                if (!cov_validate(nb, cell_arr[c], gout[c], cpu_out_arr[c])) {
                    result = -1;
                }
            }
        }

        // Slot 1: same 40 cells, IIR (no reset) — exercises IIR accumulation for multi-cell
        for (int c = 0; c < nc; c++) {
            cov_build_cell_all_qos(cell_arr[c], 0x03, 0x01, 0x01);
            memset(&cpu_out_arr[c], 0, sizeof(cpu_out_arr[c]));
            cov_cpu_pfm_sort(cell_arr[c], cell_main_arr[c], cpu_out_arr[c]);
        }
        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, cell_arr.data(),
                                       sizeof(cumac_pfm_cell_info_t) * nc,
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        {
            const auto* gout = reinterpret_cast<const cumac_pfm_output_cell_info_t*>(host_out);
            for (int c : {0, nc / 2, nc - 1}) {
                char nb[64]; snprintf(nb, sizeof(nb), "c%d_slot1_IIR", c);
                if (!cov_validate(nb, cell_arr[c], gout[c], cpu_out_arr[c])) {
                    result = -1;
                }
            }
        }
    }

    // 8 cells with a mix of UE / LC / LCG active and inactive states.
    {
        const uint16_t nc = 8;
        cumac::pfmSort pfmSortObj;

        std::vector<cumac_pfm_cell_info_t>      cell_arr(nc);
        std::vector<cumac_pfm_output_cell_info_t> cpu_out_arr(nc);
        std::vector<cumac::PFM_CELL_INFO_MANAGE> cell_main_arr(nc);
        for (auto& cm : cell_main_arr) {
            memset(&cm, 0, sizeof(cm));
        }

        for (int c = 0; c < nc; c++) {
            cov_build_cell_all_qos(cell_arr[c], 0x03, 0x03, 0x03);
        }
        // Mix: cells 2,3 have UE0 DL inactive; cell 5 has UE2 UL inactive
        cell_arr[2].ue_info[0].flags = 0x02;  // DL inactive for UE0
        cell_arr[3].ue_info[0].flags = 0x02;
        cell_arr[5].ue_info[2].flags = 0x01;  // UL inactive for UE2
        // cell 6: UE0 LC0 invalid
        cell_arr[6].ue_info[0].dl_lc_info[0].flags = 0x00;

        for (int c = 0; c < nc; c++) {
            memset(&cpu_out_arr[c], 0, sizeof(cpu_out_arr[c]));
            cov_cpu_pfm_sort(cell_arr[c], cell_main_arr[c], cpu_out_arr[c]);
        }
        task.num_cell = nc;
        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, cell_arr.data(),
                                       sizeof(cumac_pfm_cell_info_t) * nc,
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        {
            const auto* gout = reinterpret_cast<const cumac_pfm_output_cell_info_t*>(host_out);
            for (int c = 0; c < nc; c++) {
                char nb[64]; snprintf(nb, sizeof(nb), "c%d_mixed", c);
                if (!cov_validate(nb, cell_arr[c], gout[c], cpu_out_arr[c])) {
                    result = -1;
                }
            }
        }
    }

    // 4 cells where cell 0 has every UE inactive.
    {
        const uint16_t nc = 4;
        cumac::pfmSort pfmSortObj;

        std::vector<cumac_pfm_cell_info_t>      cell_arr(nc);
        std::vector<cumac_pfm_output_cell_info_t> cpu_out_arr(nc);
        std::vector<cumac::PFM_CELL_INFO_MANAGE> cell_main_arr(nc);
        for (auto& cm : cell_main_arr) {
            memset(&cm, 0, sizeof(cm));
        }

        for (int c = 0; c < nc; c++)
            cov_build_cell_all_qos(cell_arr[c], 0x03, 0x03, 0x03);

        // Cell 0: all UEs inactive → nUeLcFound=0 for every qos_type block
        for (int u = 0; u < (int)cell_arr[0].num_ue; u++)
            cell_arr[0].ue_info[u].flags = 0x00;

        for (int c = 0; c < nc; c++) {
            memset(&cpu_out_arr[c], 0, sizeof(cpu_out_arr[c]));
            cov_cpu_pfm_sort(cell_arr[c], cell_main_arr[c], cpu_out_arr[c]);
        }
        task.num_cell = nc;
        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, cell_arr.data(),
                                       sizeof(cumac_pfm_cell_info_t) * nc,
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        {
            const auto* gout = reinterpret_cast<const cumac_pfm_output_cell_info_t*>(host_out);
            for (int c = 0; c < nc; c++) {
                char nb[64]; snprintf(nb, sizeof(nb), "c%d_zero_active", c);
                if (!cov_validate(nb, cell_arr[c], gout[c], cpu_out_arr[c])) {
                    result = -1;
                }
            }
        }
    }

    // Max config: 40 cells, 512 UE/cell, 4 LC/UE, 4 LCG/UE, two-slot run.
    {
        const uint16_t nc = MAX_CELLS;  // 40
        cumac::pfmSort pfmSortObj;

        std::vector<cumac_pfm_cell_info_t>        cell_arr(nc);
        std::vector<cumac_pfm_output_cell_info_t> cpu_out_arr(nc);
        std::vector<cumac::PFM_CELL_INFO_MANAGE>  cell_main_arr(nc);
        for (auto& cm : cell_main_arr) {
            memset(&cm, 0, sizeof(cm));
        }

        // Slot 0: reset (lc_flags=0x03, lcg_flags=0x03)
        for (int c = 0; c < nc; c++) {
            cov_build_cell_max_config(cell_arr[c], 0x03, 0x03, 0x03);
            memset(&cpu_out_arr[c], 0, sizeof(cpu_out_arr[c]));
            cov_cpu_pfm_sort(cell_arr[c], cell_main_arr[c], cpu_out_arr[c]);
        }
        task.num_cell = nc;
        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, cell_arr.data(),
                                       sizeof(cumac_pfm_cell_info_t) * nc,
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        {
            const auto* gout = reinterpret_cast<const cumac_pfm_output_cell_info_t*>(host_out);
            for (int c : {0, nc / 2, nc - 1}) {
                char nb[64]; snprintf(nb, sizeof(nb), "max_c%d_slot0_reset", c);
                if (!cov_validate(nb, cell_arr[c], gout[c], cpu_out_arr[c])) {
                    result = -1;
                }
            }
        }

        // Slot 1: IIR path (lc_flags=0x01 = valid, no-reset)
        for (int c = 0; c < nc; c++) {
            cov_build_cell_max_config(cell_arr[c], 0x03, 0x01, 0x01);
            memset(&cpu_out_arr[c], 0, sizeof(cpu_out_arr[c]));
            cov_cpu_pfm_sort(cell_arr[c], cell_main_arr[c], cpu_out_arr[c]);
        }
        CUDA_CHECK_ERR(cudaMemcpyAsync(gpu_in, cell_arr.data(),
                                       sizeof(cumac_pfm_cell_info_t) * nc,
                                       cudaMemcpyHostToDevice, strm));
        pfmSortObj.setup(&task);
        pfmSortObj.run(host_out);
        CUDA_CHECK_ERR(cudaStreamSynchronize(strm));
        {
            const auto* gout = reinterpret_cast<const cumac_pfm_output_cell_info_t*>(host_out);
            for (int c : {0, nc / 2, nc - 1}) {
                char nb[64]; snprintf(nb, sizeof(nb), "max_c%d_slot1_IIR", c);
                if (!cov_validate(nb, cell_arr[c], gout[c], cpu_out_arr[c])) {
                    result = -1;
                }
            }
        }
    }

    CUDA_CHECK_ERR(cudaFreeHost(host_out));
    CUDA_CHECK_ERR(cudaFree(gpu_in));

    // Per-scenario failures are reported by cov_validate via ADD_FAILURE(),
    // which already marks the enclosing test failed and names the scenario.
    return result;
}

TEST(PfmSort, CoverageScenarios)
{
    cudaStream_t strm;
    ASSERT_EQ(cudaStreamCreate(&strm), cudaSuccess);
    int ret = run_coverage_tests(strm);
    ASSERT_EQ(cudaStreamDestroy(strm), cudaSuccess);
    ASSERT_EQ(ret, 0) << "run_coverage_tests reported a failure";
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();

    return rc;
}
