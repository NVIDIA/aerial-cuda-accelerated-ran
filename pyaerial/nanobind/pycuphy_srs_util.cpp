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

#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/complex.h>
#include <nanobind/ndarray.h>
#include "cuphy.h"
#include "cuphy_api.h"
#include "pycuphy_srs_util.hpp"
#include "pycuphy_util.hpp"


namespace nb = nanobind;

namespace pycuphy {

void readSrsCellParams(std::vector<cuphySrsCellPrms_t>& srsCellPrms,
                       const std::vector<nb::object>& pySrsCellPrms) {
    srsCellPrms.resize(pySrsCellPrms.size());
    for(int cellIdx = 0; cellIdx < srsCellPrms.size(); cellIdx++)
    {
        srsCellPrms[cellIdx].slotNum        = nb::cast<uint16_t>(pySrsCellPrms[cellIdx].attr("slot_num"));
        srsCellPrms[cellIdx].frameNum       = nb::cast<uint16_t>(pySrsCellPrms[cellIdx].attr("frame_num"));
        srsCellPrms[cellIdx].srsStartSym    = nb::cast<uint8_t>(pySrsCellPrms[cellIdx].attr("srs_start_sym"));
        srsCellPrms[cellIdx].nSrsSym        = nb::cast<uint8_t>(pySrsCellPrms[cellIdx].attr("num_srs_sym"));
        srsCellPrms[cellIdx].nRxAntSrs      = nb::cast<uint16_t>(pySrsCellPrms[cellIdx].attr("num_rx_ant_srs"));
        srsCellPrms[cellIdx].mu             = nb::cast<uint8_t>(pySrsCellPrms[cellIdx].attr("mu"));
    }
}


void readSrsCellDynParams(std::vector<cuphySrsCellDynPrm_t>& srsCellPrms,
                          const std::vector<nb::object>& pySrsRxCellConfigs) {
    srsCellPrms.resize(pySrsRxCellConfigs.size());
    for(int cellIdx = 0; const auto& pySrsRxCellConfig : pySrsRxCellConfigs) {
        srsCellPrms[cellIdx].slotNum        = nb::cast<uint16_t>(pySrsRxCellConfig.attr("slot"));
        srsCellPrms[cellIdx].frameNum       = nb::cast<uint16_t>(pySrsRxCellConfig.attr("frame"));
        srsCellPrms[cellIdx].srsStartSym    = nb::cast<uint8_t>(pySrsRxCellConfig.attr("srs_start_sym"));
        srsCellPrms[cellIdx].nSrsSym        = nb::cast<uint8_t>(pySrsRxCellConfig.attr("num_srs_sym"));
        srsCellPrms[cellIdx].cellPrmStatIdx = cellIdx;
        srsCellPrms[cellIdx].cellPrmDynIdx  = cellIdx;
        cellIdx++;
    }
}


void readUeSrsParams(std::vector<cuphyUeSrsPrm_t>& ueSrsPrms,
                     const std::vector<nb::object>& pyUeSrsPrms) {
    ueSrsPrms.resize(pyUeSrsPrms.size());
    for(int ueIdx = 0; ueIdx < pyUeSrsPrms.size(); ueIdx++) {
        ueSrsPrms[ueIdx].cellIdx = nb::cast<uint16_t>(pyUeSrsPrms[ueIdx].attr("cell_idx"));
        ueSrsPrms[ueIdx].nAntPorts = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("num_ant_ports"));
        ueSrsPrms[ueIdx].nSyms = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("num_syms"));
        ueSrsPrms[ueIdx].nRepetitions = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("num_repetitions"));
        ueSrsPrms[ueIdx].combSize = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("comb_size"));
        ueSrsPrms[ueIdx].startSym = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("start_sym"));
        ueSrsPrms[ueIdx].sequenceId = nb::cast<uint16_t>(pyUeSrsPrms[ueIdx].attr("sequence_id"));
        ueSrsPrms[ueIdx].configIdx = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("config_idx"));
        ueSrsPrms[ueIdx].bandwidthIdx = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("bandwidth_idx"));
        ueSrsPrms[ueIdx].combOffset = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("comb_offset"));
        ueSrsPrms[ueIdx].cyclicShift = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("cyclic_shift"));
        ueSrsPrms[ueIdx].frequencyPosition = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("frequency_position"));
        ueSrsPrms[ueIdx].frequencyShift = nb::cast<uint16_t>(pyUeSrsPrms[ueIdx].attr("frequency_shift"));
        ueSrsPrms[ueIdx].frequencyHopping = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("frequency_hopping"));
        ueSrsPrms[ueIdx].resourceType = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("resource_type"));
        ueSrsPrms[ueIdx].Tsrs = nb::cast<uint16_t>(pyUeSrsPrms[ueIdx].attr("periodicity"));
        ueSrsPrms[ueIdx].Toffset = nb::cast<uint16_t>(pyUeSrsPrms[ueIdx].attr("offset"));
        ueSrsPrms[ueIdx].groupOrSequenceHopping = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("group_or_sequence_hopping"));
        ueSrsPrms[ueIdx].chEstBuffIdx = nb::cast<uint16_t>(pyUeSrsPrms[ueIdx].attr("ch_est_buff_idx"));
        auto srs_ant_port_to_ue_ant_map = asHostArray<uint8_t>(
            pyUeSrsPrms[ueIdx].attr("srs_ant_port_to_ue_ant_map"));
        memcpy(&ueSrsPrms[ueIdx].srsAntPortToUeAntMap,
               srs_ant_port_to_ue_ant_map.data(), 4);
        ueSrsPrms[ueIdx].rnti = 0;
        ueSrsPrms[ueIdx].handle = 0;
        ueSrsPrms[ueIdx].prgSize = nb::cast<uint8_t>(pyUeSrsPrms[ueIdx].attr("prg_size"));
        ueSrsPrms[ueIdx].usage = 0;
    }
}



void readUeSrsRxParams(std::vector<cuphyUeSrsPrm_t>& ueSrsPrms,
                       std::vector<int>& numPrgs,
                       const std::vector<nb::object>& pySrsRxUeConfigs) {
    ueSrsPrms.resize(pySrsRxUeConfigs.size());
    numPrgs.resize(pySrsRxUeConfigs.size());

    for(int ueIdx = 0; auto& pySrsRxUeConfig : pySrsRxUeConfigs) {
        ueSrsPrms[ueIdx].cellIdx = nb::cast<uint16_t>(pySrsRxUeConfig.attr("cell_idx"));

        const nb::object& pySrsConfig = pySrsRxUeConfig.attr("srs_config");
        ueSrsPrms[ueIdx].nAntPorts = nb::cast<uint8_t>(pySrsConfig.attr("num_ant_ports"));
        ueSrsPrms[ueIdx].nSyms = nb::cast<uint8_t>(pySrsConfig.attr("num_syms"));
        ueSrsPrms[ueIdx].nRepetitions = nb::cast<uint8_t>(pySrsConfig.attr("num_repetitions"));
        ueSrsPrms[ueIdx].combSize = nb::cast<uint8_t>(pySrsConfig.attr("comb_size"));
        ueSrsPrms[ueIdx].startSym = nb::cast<uint8_t>(pySrsConfig.attr("start_sym"));
        ueSrsPrms[ueIdx].sequenceId = nb::cast<uint16_t>(pySrsConfig.attr("sequence_id"));
        ueSrsPrms[ueIdx].configIdx = nb::cast<uint8_t>(pySrsConfig.attr("config_idx"));
        ueSrsPrms[ueIdx].bandwidthIdx = nb::cast<uint8_t>(pySrsConfig.attr("bandwidth_idx"));
        ueSrsPrms[ueIdx].combOffset = nb::cast<uint8_t>(pySrsConfig.attr("comb_offset"));
        ueSrsPrms[ueIdx].cyclicShift = nb::cast<uint8_t>(pySrsConfig.attr("cyclic_shift"));
        ueSrsPrms[ueIdx].frequencyPosition = nb::cast<uint8_t>(pySrsConfig.attr("frequency_position"));
        ueSrsPrms[ueIdx].frequencyShift = nb::cast<uint16_t>(pySrsConfig.attr("frequency_shift"));
        ueSrsPrms[ueIdx].frequencyHopping = nb::cast<uint8_t>(pySrsConfig.attr("frequency_hopping"));
        ueSrsPrms[ueIdx].resourceType = nb::cast<uint8_t>(pySrsConfig.attr("resource_type"));
        ueSrsPrms[ueIdx].Tsrs = nb::cast<uint16_t>(pySrsConfig.attr("periodicity"));
        ueSrsPrms[ueIdx].Toffset = nb::cast<uint16_t>(pySrsConfig.attr("offset"));
        ueSrsPrms[ueIdx].groupOrSequenceHopping = nb::cast<uint8_t>(pySrsConfig.attr("group_or_sequence_hopping"));

        ueSrsPrms[ueIdx].chEstBuffIdx = ueIdx;
        auto srs_ant_port_to_ue_ant_map = asHostArray<uint8_t>(
            pySrsRxUeConfig.attr("srs_ant_port_to_ue_ant_map"));
        memcpy(&ueSrsPrms[ueIdx].srsAntPortToUeAntMap,
               srs_ant_port_to_ue_ant_map.data(), 4);
        ueSrsPrms[ueIdx].rnti = 0;
        ueSrsPrms[ueIdx].handle = 0;
        ueSrsPrms[ueIdx].prgSize = nb::cast<uint8_t>(pySrsRxUeConfig.attr("prg_size"));
        ueSrsPrms[ueIdx].usage = 0;
        ueSrsPrms[ueIdx].srsStartPrg = nb::cast<uint8_t>(pySrsRxUeConfig.attr("start_prg"));
        ueSrsPrms[ueIdx].srsChestBufferIndexL2 = ueIdx;
        numPrgs[ueIdx] = nb::cast<uint16_t>(pySrsRxUeConfig.attr("num_prgs"));
        ueIdx++;
    }
}


void readUeSrsTxParams(std::vector<cuphyUeSrsTxPrm_t>& ueSrsPrms,
                       const uint16_t slotIdx,
                       const uint16_t frameIdx,
                       const std::vector<nb::object>& pySrsConfigs) {
    ueSrsPrms.resize(pySrsConfigs.size());
    for(int ueIdx = 0; auto& prms : ueSrsPrms) {
        prms.nAntPorts = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("num_ant_ports"));
        prms.nSyms = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("num_syms"));
        prms.nRepetitions = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("num_repetitions"));
        prms.combSize = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("comb_size"));
        prms.startSym = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("start_sym"));
        prms.sequenceId = nb::cast<uint16_t>(pySrsConfigs[ueIdx].attr("sequence_id"));
        prms.configIdx = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("config_idx"));
        prms.bandwidthIdx = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("bandwidth_idx"));
        prms.combOffset = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("comb_offset"));
        prms.cyclicShift = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("cyclic_shift"));
        prms.frequencyPosition = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("frequency_position"));
        prms.frequencyShift = nb::cast<uint16_t>(pySrsConfigs[ueIdx].attr("frequency_shift"));
        prms.frequencyHopping = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("frequency_hopping"));
        prms.resourceType = nb::cast<uint8_t>(pySrsConfigs[ueIdx].attr("resource_type"));
        prms.Tsrs = nb::cast<uint16_t>(pySrsConfigs[ueIdx].attr("periodicity"));
        prms.Toffset = nb::cast<uint16_t>(pySrsConfigs[ueIdx].attr("offset"));
        prms.idxSlotInFrame = slotIdx;
        prms.idxFrame = frameIdx;
        ueIdx++;
    }
}


SrsTensorPrms::SrsTensorPrms(const nb::dict& chEstParams, const cudaStream_t cuStream) {

    const auto convert_complex_float{[](const auto& chEstParams, const cudaStream_t cuStream) {
        return deviceFromNumpy<std::complex<float>, true>(
            asHostArray<std::complex<float>, true>(chEstParams),
            CUPHY_C_32F,
            CUPHY_C_16F,
            cuphy::tensor_flags::align_tight,
            cuStream);
    }};

    const auto convert_float{[](const auto& chEstParams, const cudaStream_t cuStream) {
        return deviceFromNumpy<float, true>(
            asHostArray<float, true>(chEstParams),
            CUPHY_R_32F,
            CUPHY_R_16F,
            cuphy::tensor_flags::align_tight,
            cuStream);
    }};

    m_tPrmFocc_table = convert_complex_float(chEstParams["focc_table"], cuStream);
    m_srsFilterPrms.tPrmFocc_table.desc = m_tPrmFocc_table.desc().handle();
    m_srsFilterPrms.tPrmFocc_table.pAddr = m_tPrmFocc_table.addr();

    m_tPrmFocc_comb2_table = convert_complex_float(chEstParams["focc_table_comb2"], cuStream);
    m_srsFilterPrms.tPrmFocc_comb2_table.desc  = m_tPrmFocc_comb2_table.desc().handle();
    m_srsFilterPrms.tPrmFocc_comb2_table.pAddr = m_tPrmFocc_comb2_table.addr();

    m_tPrmFocc_comb4_table = convert_complex_float(chEstParams["focc_table_comb4"], cuStream);
    m_srsFilterPrms.tPrmFocc_comb4_table.desc  = m_tPrmFocc_comb4_table.desc().handle();
    m_srsFilterPrms.tPrmFocc_comb4_table.pAddr = m_tPrmFocc_comb4_table.addr();

    m_tPrmW_comb2_nPorts1_wide = convert_complex_float(chEstParams["W_comb2_nPorts1_wide"], cuStream);
    m_srsFilterPrms.tPrmW_comb2_nPorts1_wide.desc = m_tPrmW_comb2_nPorts1_wide.desc().handle();
    m_srsFilterPrms.tPrmW_comb2_nPorts1_wide.pAddr = m_tPrmW_comb2_nPorts1_wide.addr();

    m_tPrmW_comb2_nPorts2_wide = convert_complex_float(chEstParams["W_comb2_nPorts2_wide"], cuStream);
    m_srsFilterPrms.tPrmW_comb2_nPorts2_wide.desc = m_tPrmW_comb2_nPorts2_wide.desc().handle();
    m_srsFilterPrms.tPrmW_comb2_nPorts2_wide.pAddr = m_tPrmW_comb2_nPorts2_wide.addr();

    m_tPrmW_comb2_nPorts4_wide = convert_complex_float(chEstParams["W_comb2_nPorts4_wide"], cuStream);
    m_srsFilterPrms.tPrmW_comb2_nPorts4_wide.desc = m_tPrmW_comb2_nPorts4_wide.desc().handle();
    m_srsFilterPrms.tPrmW_comb2_nPorts4_wide.pAddr = m_tPrmW_comb2_nPorts4_wide.addr();

    m_tPrmW_comb2_nPorts8_wide = convert_complex_float(chEstParams["W_comb2_nPorts8_wide"], cuStream);
    m_srsFilterPrms.tPrmW_comb2_nPorts8_wide.desc = m_tPrmW_comb2_nPorts8_wide.desc().handle();
    m_srsFilterPrms.tPrmW_comb2_nPorts8_wide.pAddr = m_tPrmW_comb2_nPorts8_wide.addr();

    m_tPrmW_comb4_nPorts1_wide = convert_complex_float(chEstParams["W_comb4_nPorts1_wide"], cuStream);
    m_srsFilterPrms.tPrmW_comb4_nPorts1_wide.desc = m_tPrmW_comb4_nPorts1_wide.desc().handle();
    m_srsFilterPrms.tPrmW_comb4_nPorts1_wide.pAddr = m_tPrmW_comb4_nPorts1_wide.addr();

    m_tPrmW_comb4_nPorts2_wide = convert_complex_float(chEstParams["W_comb4_nPorts2_wide"], cuStream);
    m_srsFilterPrms.tPrmW_comb4_nPorts2_wide.desc = m_tPrmW_comb4_nPorts2_wide.desc().handle();
    m_srsFilterPrms.tPrmW_comb4_nPorts2_wide.pAddr = m_tPrmW_comb4_nPorts2_wide.addr();

    m_tPrmW_comb4_nPorts4_wide = convert_complex_float(chEstParams["W_comb4_nPorts4_wide"], cuStream);
    m_srsFilterPrms.tPrmW_comb4_nPorts4_wide.desc = m_tPrmW_comb4_nPorts4_wide.desc().handle();
    m_srsFilterPrms.tPrmW_comb4_nPorts4_wide.pAddr = m_tPrmW_comb4_nPorts4_wide.addr();

    m_tPrmW_comb4_nPorts6_wide = convert_complex_float(chEstParams["W_comb4_nPorts6_wide"], cuStream);
    m_srsFilterPrms.tPrmW_comb4_nPorts6_wide.desc = m_tPrmW_comb4_nPorts6_wide.desc().handle();
    m_srsFilterPrms.tPrmW_comb4_nPorts6_wide.pAddr = m_tPrmW_comb4_nPorts6_wide.addr();

    m_tPrmW_comb4_nPorts12_wide = convert_complex_float(chEstParams["W_comb4_nPorts12_wide"], cuStream);
    m_srsFilterPrms.tPrmW_comb4_nPorts12_wide.desc = m_tPrmW_comb4_nPorts12_wide.desc().handle();
    m_srsFilterPrms.tPrmW_comb4_nPorts12_wide.pAddr = m_tPrmW_comb4_nPorts12_wide.addr();

    m_tPrmW_comb2_nPorts1_narrow = convert_complex_float(chEstParams["W_comb2_nPorts1_narrow"], cuStream);
    m_srsFilterPrms.tPrmW_comb2_nPorts1_narrow.desc = m_tPrmW_comb2_nPorts1_narrow.desc().handle();
    m_srsFilterPrms.tPrmW_comb2_nPorts1_narrow.pAddr = m_tPrmW_comb2_nPorts1_narrow.addr();

    m_tPrmW_comb2_nPorts2_narrow = convert_complex_float(chEstParams["W_comb2_nPorts2_narrow"], cuStream);
    m_srsFilterPrms.tPrmW_comb2_nPorts2_narrow.desc = m_tPrmW_comb2_nPorts2_narrow.desc().handle();
    m_srsFilterPrms.tPrmW_comb2_nPorts2_narrow.pAddr = m_tPrmW_comb2_nPorts2_narrow.addr();

    m_tPrmW_comb2_nPorts4_narrow = convert_complex_float(chEstParams["W_comb2_nPorts4_narrow"], cuStream);
    m_srsFilterPrms.tPrmW_comb2_nPorts4_narrow.desc = m_tPrmW_comb2_nPorts4_narrow.desc().handle();
    m_srsFilterPrms.tPrmW_comb2_nPorts4_narrow.pAddr = m_tPrmW_comb2_nPorts4_narrow.addr();

    m_tPrmW_comb2_nPorts8_narrow = convert_complex_float(chEstParams["W_comb2_nPorts8_narrow"], cuStream);
    m_srsFilterPrms.tPrmW_comb2_nPorts8_narrow.desc = m_tPrmW_comb2_nPorts8_narrow.desc().handle();
    m_srsFilterPrms.tPrmW_comb2_nPorts8_narrow.pAddr = m_tPrmW_comb2_nPorts8_narrow.addr();

    m_tPrmW_comb4_nPorts1_narrow = convert_complex_float(chEstParams["W_comb4_nPorts1_narrow"], cuStream);
    m_srsFilterPrms.tPrmW_comb4_nPorts1_narrow.desc = m_tPrmW_comb4_nPorts1_narrow.desc().handle();
    m_srsFilterPrms.tPrmW_comb4_nPorts1_narrow.pAddr = m_tPrmW_comb4_nPorts1_narrow.addr();

    m_tPrmW_comb4_nPorts2_narrow = convert_complex_float(chEstParams["W_comb4_nPorts2_narrow"], cuStream);
    m_srsFilterPrms.tPrmW_comb4_nPorts2_narrow.desc = m_tPrmW_comb4_nPorts2_narrow.desc().handle();
    m_srsFilterPrms.tPrmW_comb4_nPorts2_narrow.pAddr = m_tPrmW_comb4_nPorts2_narrow.addr();

    m_tPrmW_comb4_nPorts4_narrow = convert_complex_float(chEstParams["W_comb4_nPorts4_narrow"], cuStream);
    m_srsFilterPrms.tPrmW_comb4_nPorts4_narrow.desc = m_tPrmW_comb4_nPorts4_narrow.desc().handle();
    m_srsFilterPrms.tPrmW_comb4_nPorts4_narrow.pAddr = m_tPrmW_comb4_nPorts4_narrow.addr();

    m_tPrmW_comb4_nPorts6_narrow = convert_complex_float(chEstParams["W_comb4_nPorts6_narrow"], cuStream);
    m_srsFilterPrms.tPrmW_comb4_nPorts6_narrow.desc = m_tPrmW_comb4_nPorts6_narrow.desc().handle();
    m_srsFilterPrms.tPrmW_comb4_nPorts6_narrow.pAddr = m_tPrmW_comb4_nPorts6_narrow.addr();

    m_tPrmW_comb4_nPorts12_narrow = convert_complex_float(chEstParams["W_comb4_nPorts12_narrow"], cuStream);
    m_srsFilterPrms.tPrmW_comb4_nPorts12_narrow.desc = m_tPrmW_comb4_nPorts12_narrow.desc().handle();
    m_srsFilterPrms.tPrmW_comb4_nPorts12_narrow.pAddr = m_tPrmW_comb4_nPorts12_narrow.addr();

    m_srsFilterPrms.noisEstDebias_comb2_nPorts1 = nb::cast<float>(chEstParams["noisEstDebias_comb2_nPorts1"]);
    m_srsFilterPrms.noisEstDebias_comb2_nPorts2 = nb::cast<float>(chEstParams["noisEstDebias_comb2_nPorts2"]);
    m_srsFilterPrms.noisEstDebias_comb2_nPorts4 = nb::cast<float>(chEstParams["noisEstDebias_comb2_nPorts4"]);
    m_srsFilterPrms.noisEstDebias_comb2_nPorts8 = nb::cast<float>(chEstParams["noisEstDebias_comb2_nPorts8"]);

    m_srsFilterPrms.noisEstDebias_comb4_nPorts1  = nb::cast<float>(chEstParams["noisEstDebias_comb4_nPorts1"]);
    m_srsFilterPrms.noisEstDebias_comb4_nPorts2  = nb::cast<float>(chEstParams["noisEstDebias_comb4_nPorts2"]);
    m_srsFilterPrms.noisEstDebias_comb4_nPorts4  = nb::cast<float>(chEstParams["noisEstDebias_comb4_nPorts4"]);
    m_srsFilterPrms.noisEstDebias_comb4_nPorts6  = nb::cast<float>(chEstParams["noisEstDebias_comb4_nPorts6"]);
    m_srsFilterPrms.noisEstDebias_comb4_nPorts12 = nb::cast<float>(chEstParams["noisEstDebias_comb4_nPorts12"]);

    m_cpuBufferRkhsGridPrms = std::move(cuphy::buffer<cuphyRkhsGridPrms_t, cuphy::pinned_alloc>(NUM_RKHS_GRIDS));
    m_srsRkhsPrms.pRkhsGridPrms = m_cpuBufferRkhsGridPrms.addr();
    m_srsRkhsPrms.nGridSizes = NUM_RKHS_GRIDS;

    for(int gridIdx = 0; gridIdx < NUM_RKHS_GRIDS; ++gridIdx) {
        std::string str = "srsRkhs_eigenVecs_grid" + std::to_string(gridIdx);
        m_eigenVecTable[gridIdx] = convert_float(chEstParams[str.c_str()], cuStream);
        m_cpuBufferRkhsGridPrms[gridIdx].eigenVecs.desc  = m_eigenVecTable[gridIdx].desc().handle();
        m_cpuBufferRkhsGridPrms[gridIdx].eigenVecs.pAddr = m_eigenVecTable[gridIdx].addr();

        str = "srsRkhs_eigValues_grid" + std::to_string(gridIdx);
        m_eigenValueTable[gridIdx] = convert_float(chEstParams[str.c_str()], cuStream);
        m_cpuBufferRkhsGridPrms[gridIdx].eigenValues.desc  = m_eigenValueTable[gridIdx].desc().handle();
        m_cpuBufferRkhsGridPrms[gridIdx].eigenValues.pAddr = m_eigenValueTable[gridIdx].addr();

        str = "srsRkhs_eigenCorr_grid" + std::to_string(gridIdx);
        m_eigenCorrTable[gridIdx] = convert_complex_float(chEstParams[str.c_str()], cuStream);
        m_cpuBufferRkhsGridPrms[gridIdx].eigenCorr.desc  = m_eigenCorrTable[gridIdx].desc().handle();
        m_cpuBufferRkhsGridPrms[gridIdx].eigenCorr.pAddr = m_eigenCorrTable[gridIdx].addr();
    }

    m_secondStageTwiddleFactorsTable = convert_complex_float(chEstParams["srsRkhs_secondStageTwiddleFactors_grid2"], cuStream);
    m_cpuBufferRkhsGridPrms[2].secondStageTwiddleFactors.desc  = m_secondStageTwiddleFactorsTable.desc().handle();
    m_cpuBufferRkhsGridPrms[2].secondStageTwiddleFactors.pAddr = m_secondStageTwiddleFactorsTable.addr();

    m_secondStageFourierPermTable = deviceFromNumpy<uint8_t>(
                                                             asHostArray<uint8_t>(chEstParams["srsRkhs_secondStageFourierPerm_grid2"]),
                                                             CUPHY_R_8U,
                                                             CUPHY_R_8U,
                                                             cuphy::tensor_flags::align_tight,
                                                             cuStream);
    m_cpuBufferRkhsGridPrms[2].secondStageFourierPerm.desc  = m_secondStageFourierPermTable.desc().handle();
    m_cpuBufferRkhsGridPrms[2].secondStageFourierPerm.pAddr = m_secondStageFourierPermTable.addr();
}


}
