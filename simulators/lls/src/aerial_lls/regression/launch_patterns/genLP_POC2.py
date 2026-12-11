# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MATLAB-compatible POC2 launch-pattern construction.

Originally translated with SMOP, this maintained Python engine retains the
authored frame and slot rules in private helpers with MATLAB source mappings.
Captured R2024a pattern files are independent test oracles, never runtime data.
"""

# Generated with SMOP  0.41
# Preserve compatibility initialization and rebinding order.
# isort: off
from pathlib import Path
from dataclasses import dataclass as _dataclass
from typing import Any as _Any

from aerial_lls.regression.launch_patterns._matlab_runtime import (
    WriteYaml,
    arange,
    cell,
    cell2mat,
    cellarray,
    cellfun,
    cellstr,
    concat,
    containers,
    contains,
    copy,
    deal,
    dot,
    end,
    error,
    false,
    filesep,
    find,
    fix,
    flatten_cell,
    floor,
    fprintf,
    function,
    intersect,
    iscell,
    isempty,
    isfinite,
    ismember,
    isnumeric,
    isscalar,
    isvector,
    length,
    logical_not,
    matlabarray,
    mkdir,
    mod,
    np,
    numel,
    perfPatternTvYaml,
    reshape,
    set_launch_output_dir,
    size,
    sprintf,
    strcat,
    struct,
    sum,
    true,
    unique,
    warning,
)
from aerial_lls.catalogs.patterns import perf_pattern_tv_table, resolve_perf_pattern
from aerial_lls.regression.parallel_cases import (
    adaptive_chunksize,
    replay_output,
    run_case_calls,
    validate_workers,
)
# isort: on
#

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


def _reconcile_generated_pattern_families(tv_dir) -> None:
    """Remove the prior POC2 inventory before a full/compact generation."""

    root = Path(tv_dir)
    for stale in root.glob("launch_pattern_F08_*.yaml"):
        stale.unlink()


def _poc2_fdd_tv_group_offsets(nTvCell, slot, prachSlots, b):
    """Select FDD DL/UL TV groups for the slot and PRACH schedule."""
    # Python compatibility extension: FDD pattern 107 TV group offsets.
    if slot <= 10:
        dlGroupOffset = 0
        ulGroupOffset = nTvCell(b) if ismember(slot, prachSlots) else 0
    else:
        dlGroupOffset = nTvCell(b)
        ulGroupOffset = (
            dot(3, nTvCell(b)) if ismember(slot, prachSlots) else dot(2, nTvCell(b))
        )
    return (dlGroupOffset, ulGroupOffset)


def _append_poc2_64tr_slot_beamforming_tvs(
    bfwTvDlIdx, DL_TV, UL_TV, bfwTvUlIdx, slot, idxCell
) -> None:
    """Append the 64TR beamforming TV selected for one cell and slot."""
    # nr_matlab/test/genLP_POC2.m:2096-2137
    frame = floor((slot - 1) / 20)
    slotInFrame = mod(slot - 1, 20)
    if ismember(slotInFrame, [0, 1]):
        if ismember(frame, concat([0, 2])):
            tmp_tv_str = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", bfwTvDlIdx)
            DL_TV[slot, idxCell] = concat([DL_TV[slot, idxCell], cellarray([tmp_tv_str])])
        else:
            tmp_tv_str = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", bfwTvDlIdx + 1)
            DL_TV[slot, idxCell] = concat([DL_TV[slot, idxCell], cellarray([tmp_tv_str])])
    elif ismember(slotInFrame, [19]):
        if ismember(frame, concat([1, 3])):
            tmp_tv_str = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", bfwTvDlIdx)
            DL_TV[slot, idxCell] = concat([DL_TV[slot, idxCell], cellarray([tmp_tv_str])])
        else:
            tmp_tv_str = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", bfwTvDlIdx + 1)
            DL_TV[slot, idxCell] = concat([DL_TV[slot, idxCell], cellarray([tmp_tv_str])])
    elif ismember(slotInFrame, [6, 7, 8, 9, 10, 11, 16, 17, 18]):
        tmp_tv_str = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", bfwTvDlIdx + 1)
        DL_TV[slot, idxCell] = concat([DL_TV[slot, idxCell], cellarray([tmp_tv_str])])
    elif ismember(slotInFrame, [5, 15]):
        tmp_tv_str = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", bfwTvDlIdx + 1)
        UL_TV[slot, idxCell] = concat([UL_TV[slot, idxCell], cellarray([tmp_tv_str])])
    elif ismember(slotInFrame, [3, 13]):
        tmp_tv_str = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", bfwTvUlIdx)
        DL_TV[slot, idxCell] = concat([DL_TV[slot, idxCell], cellarray([tmp_tv_str])])
    elif ismember(slotInFrame, [4]):
        tmp_tv_str = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", bfwTvUlIdx + 1)
        UL_TV[slot, idxCell] = concat([UL_TV[slot, idxCell], cellarray([tmp_tv_str])])
    elif ismember(slotInFrame, [14]):
        tmp_tv_str = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", bfwTvUlIdx + 2)
        UL_TV[slot, idxCell] = concat([UL_TV[slot, idxCell], cellarray([tmp_tv_str])])


def _bind_poc2_cell_srs_tvs(DL_TV, UL_TV, currentRow, idxCell) -> None:
    """Replace or append the configured SRS TVs for one cell."""
    # nr_matlab/test/genLP_POC2.m:2164-2191
    srsTvIdx = currentRow[2]
    srsSlotIdx = currentRow[3]
    srsTvNameSlotIdx = currentRow[4]
    if srsTvIdx < 20000:
        ulmix_srs_tv_str = sprintf(
            "TVnr_%04d_gNB_FAPI_s%d.h5", srsTvIdx, srsTvNameSlotIdx
        )
    else:
        ulmix_srs_tv_str = sprintf(
            "TVnr_ULMIX_%04d_gNB_FAPI_s%d.h5", srsTvIdx, srsTvNameSlotIdx
        )
    for eachSrsSlotIdx in srsSlotIdx.reshape(-1):
        if mod(eachSrsSlotIdx, 10) == 3:
            DL_TV[eachSrsSlotIdx + 1, idxCell] = unique(
                concat(
                    [DL_TV[eachSrsSlotIdx + 1, idxCell], cellarray([ulmix_srs_tv_str])]
                ),
                "stable",
            )
        else:
            existingTvs = UL_TV[eachSrsSlotIdx + 1, idxCell]
            if logical_not(iscell(existingTvs)):
                existingTvs = cellarray([existingTvs])
            nonUlmixTvs = cellarray([])
            for j in arange(1, length(existingTvs)).reshape(-1):
                if logical_not(contains(existingTvs[j], "ULMIX")):
                    nonUlmixTvs[end() + 1] = existingTvs[j]
            UL_TV[eachSrsSlotIdx + 1, idxCell] = concat(
                [nonUlmixTvs, cellarray([ulmix_srs_tv_str])]
            )


def _bind_poc2_cell_downlink_beamforming_tvs(
    UL_TV, DL_TV, channels, currentRow, idxCell
) -> None:
    """Append configured downlink BFW TVs and channel tags for one cell."""
    # nr_matlab/test/genLP_POC2.m:2196-2205
    bfwTvDlTvIdx = currentRow[5]
    if not isempty(bfwTvDlTvIdx) and np.any(np.asarray(bfwTvDlTvIdx) != 0):
        dlbfw_tv_str = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", bfwTvDlTvIdx)
        for bfwDlSlotIdx in currentRow[6].reshape(-1):
            if mod(bfwDlSlotIdx, 10) == 5:
                UL_TV[bfwDlSlotIdx + 1, idxCell] = concat(
                    [UL_TV[bfwDlSlotIdx + 1, idxCell], cellarray([dlbfw_tv_str])]
                )
            else:
                DL_TV[bfwDlSlotIdx + 1, idxCell] = concat(
                    [DL_TV[bfwDlSlotIdx + 1, idxCell], cellarray([dlbfw_tv_str])]
                )
            channels[bfwDlSlotIdx + 1] = unique(
                concat([channels[bfwDlSlotIdx + 1], cellarray(["BFW_DL"])]), "stable"
            )


def _bind_poc2_cell_uplink_beamforming_tvs(
    DL_TV, UL_TV, channels, currentRow, idxCell
) -> None:
    """Append configured uplink BFW TVs and channel tags for one cell."""
    # nr_matlab/test/genLP_POC2.m:2208-2217
    bfwTvUlTvIdx = currentRow[7]
    if not isempty(bfwTvUlTvIdx) and np.any(np.asarray(bfwTvUlTvIdx) != 0):
        ulbfw_tv_str = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", bfwTvUlTvIdx)
        for bfwUlSlotIdx in currentRow[8].reshape(-1):
            if mod(bfwUlSlotIdx, 10) == 3:
                DL_TV[bfwUlSlotIdx + 1, idxCell] = concat(
                    [DL_TV[bfwUlSlotIdx + 1, idxCell], cellarray([ulbfw_tv_str])]
                )
            else:
                UL_TV[bfwUlSlotIdx + 1, idxCell] = concat(
                    [UL_TV[bfwUlSlotIdx + 1, idxCell], cellarray([ulbfw_tv_str])]
                )
            channels[bfwUlSlotIdx + 1] = unique(
                concat([channels[bfwUlSlotIdx + 1], cellarray(["BFW_UL"])]), "stable"
            )


def _select_poc2_case_set(caseSet, nargin, compact_TC):
    """Resolve full, compact or numeric POC2 selection using the existing call arity."""
    # nr_matlab/test/genLP_POC2.m:33-45
    useCompactCells = copy(false)
    if nargin == 0:
        TcToTest = "full"
    elif nargin >= 1:
        if isnumeric(caseSet):
            TcToTest = copy(caseSet)
        elif "compact" == caseSet:
            TcToTest = copy(compact_TC)
            useCompactCells = copy(true)
        elif "full" == caseSet:
            TcToTest = "full"
        else:
            error("caseSet is not supported...\n")
    return (TcToTest, useCompactCells)


def _validate_poc2_requested_cells(pattern_number, requested_cells):
    """Match perfPatternTvYaml's config and included TV-range capacity limits."""
    number = float(np.asarray(pattern_number).item())
    entry = resolve_perf_pattern(number).document
    configured = np.asarray(entry["config_cells"]).reshape(-1)
    if configured.size != 1:
        raise ValueError(
            "Cell count overrides are supported only for single-band patterns."
        )
    limits = [("config_cells", int(configured.item()))]
    for side in ("dlmix", "ulmix"):
        perf_rows, _, _, _ = perf_pattern_tv_table(side)
        limits.extend(
            (f"ranges.{side.upper()} config_cells", int(row[3]))
            for row in perf_rows
            if float(row[0]) == number and int(row[2]) > int(row[1])
        )
    count = int(np.asarray(requested_cells).item())
    for label, limit in limits:
        if count > limit:
            raise ValueError(
                f"Requested {count} cells for pattern {number:g} exceeds {label}={limit}."
            )


def _poc2_effective_cell_count(cellCountToGenerate, nGenCell, patternNum):
    """Use full/compact defaults or an explicit count within configured capacity."""
    # nr_matlab/test/genLP_POC2.m:519-555
    if isempty(cellCountToGenerate):
        return copy(nGenCell)
    if cellCountToGenerate > 0:
        _validate_poc2_requested_cells(patternNum, cellCountToGenerate)
    return copy(cellCountToGenerate)


def _poc2_special_slot_tv_indices(sSlotCfg, nTvCell):
    """Resolve special-slot TV indices and retain the catalog cell-count validation."""
    # nr_matlab/test/genLP_POC2.m:528-533
    if isempty(sSlotCfg):
        sTvIdx = concat([0, 0, 0, 0])
    else:
        if nTvCell > sSlotCfg[2]:
            error("S slot cell count error!")
        sTvIdx = sSlotCfg[3]
    return sTvIdx


def _poc2_case_beamforming_configuration(BFW_CFG, patternNum, BFW_SRS_BIND_CFG):
    """Resolve the authored BFW TV indices and BFW/SRS binding rows."""
    # nr_matlab/test/genLP_POC2.m:536-550
    bfwCfg = cell2mat(BFW_CFG)
    if isempty(bfwCfg):
        bfw_index = []
    else:
        bfw_index = find(bfwCfg(arange(), 1) == patternNum)
    bfw_srs_bind_cfg = BFW_SRS_BIND_CFG(
        cell2mat(BFW_SRS_BIND_CFG(arange(), 1)) == patternNum, arange()
    )
    if isempty(bfw_index):
        bfwTvDlIdx = -1
        bfwTvUlIdx = -1
    else:
        bfwTvDlIdx = bfwCfg(bfw_index, 2)
        bfwTvUlIdx = bfwCfg(bfw_index, 3)
    return (bfwTvDlIdx, bfwTvUlIdx, bfw_srs_bind_cfg)


def _poc2_carrier_aggregation_cell_counts(nTvCell):
    """Select the authored two- or three-band cell-count combinations."""
    # nr_matlab/test/genLP_POC2.m:559-578
    if length(nTvCell) == 2:
        cell_bandwidth_combinations = concat(
            [
                1,
                1,
                2,
                1,
                3,
                1,
                4,
                1,
                1,
                2,
                2,
                2,
                3,
                2,
                4,
                2,
                1,
                3,
                2,
                3,
                3,
                3,
                4,
                3,
                1,
                4,
                2,
                4,
                3,
                4,
                4,
                4,
            ]
        ).reshape((16, 2), order="C")
    elif length(nTvCell) == 3:
        cell_bandwidth_combinations = concat(
            [1, 1, 1, 2, 1, 1, 1, 2, 1, 2, 2, 1, 1, 1, 2, 2, 1, 2, 1, 2, 2, 2, 2, 2]
        ).reshape((8, 3), order="C")
    else:
        error("Not implemented! \n")
    return cell_bandwidth_combinations


def _execute_poc2_launch_calls(workers, launch_calls, tv_dir) -> None:
    """Generate POC2 launch files serially or replay ordered worker output."""
    # Python compatibility extension: serial or parallel launch-file execution.
    if workers == 1:
        for launch_args in launch_calls:
            gen_launch_pattern_POC2(*launch_args)
    else:
        calls = [
            (
                "aerial_lls.regression.launch_patterns.genLP_POC2",
                "gen_launch_pattern_POC2",
                launch_args,
                {"tv_dir": str(tv_dir)},
            )
            for launch_args in launch_calls
        ]
        chunksize = adaptive_chunksize(len(calls), workers, target_chunks_per_worker=16)
        for _, output in run_case_calls(calls, workers, chunksize=chunksize):
            replay_output(output)


def _populate_poc2_pattern_tv_grid(
    patternType,
    nCell,
    dlTvIdx1,
    dlTvIdx2Delta,
    nTvCell,
    ulTvIdx,
    sTvIdx,
    DL_TV,
    UL_TV,
    UL_TV_1,
) -> None:
    """Populate the DL/UL TV grids for the authored pattern family."""
    # nr_matlab/test/genLP_POC2.m:619-2086
    if patternType == "Legacy":
        _populate_poc2_legacy_tv_grid(nCell=nCell, dlTvIdx1=dlTvIdx1, DL_TV=DL_TV, dlTvIdx2Delta=dlTvIdx2Delta, nTvCell=nTvCell, ulTvIdx=ulTvIdx, UL_TV=UL_TV)
    elif patternType == "SFN_0":
        _populate_poc2_even_sfn_tv_grid(nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, ulTvIdx=ulTvIdx, UL_TV=UL_TV)
    elif patternType == "SFN_1":
        _populate_poc2_odd_sfn_tv_grid(nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, ulTvIdx=ulTvIdx, UL_TV=UL_TV)
    elif (
        patternType == "80slots"
        or patternType == "80slots_sf24"
        or patternType == "80slots_3676_1UEG"
        or (patternType == "80slots_35367576_1UEG")
    ):
        _populate_poc2_eighty_slot_tv_grid(nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, patternType=patternType, ulTvIdx=ulTvIdx, UL_TV=UL_TV, UL_TV_1=UL_TV_1)
    elif (
        patternType == "7beams"
        or patternType == "CA"
        or patternType == "7beams_sslot"
        or (patternType == "64TR")
        or (patternType == "7beams_puschOnlyU")
    ):
        _populate_poc2_seven_beam_tv_grid(nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, patternType=patternType, sTvIdx=sTvIdx, ulTvIdx=ulTvIdx, UL_TV=UL_TV, UL_TV_1=UL_TV_1)
    elif patternType == "64TR_nrSim" or patternType == "64TR_nrSim_puschOnlyU":
        _populate_poc2_nrsim_tv_grid(nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, sTvIdx=sTvIdx, ulTvIdx=ulTvIdx, patternType=patternType, UL_TV=UL_TV, UL_TV_1=UL_TV_1)
    elif patternType == "64TR_nrSim_624" or patternType == "64TR_nrSim_624_puschOnlyU":
        _populate_poc2_nrsim_624_tv_grid(nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, sTvIdx=sTvIdx, ulTvIdx=ulTvIdx, patternType=patternType, UL_TV=UL_TV, UL_TV_1=UL_TV_1)
    elif patternType == "64TR_nrSim_638":
        _populate_poc2_nrsim_638_tv_grid(nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, sTvIdx=sTvIdx, ulTvIdx=ulTvIdx, UL_TV=UL_TV, UL_TV_1=UL_TV_1)
    elif patternType == "64TR_nrSim_640":
        _populate_poc2_nrsim_640_tv_grid(nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, sTvIdx=sTvIdx, ulTvIdx=ulTvIdx, UL_TV=UL_TV, UL_TV_1=UL_TV_1)
    elif patternType == "4TR_pusch_prach":
        _populate_poc2_pusch_prach_tv_grid(nCell=nCell, dlTvIdx1=dlTvIdx1, DL_TV=DL_TV, ulTvIdx=ulTvIdx, nTvCell=nTvCell, UL_TV=UL_TV, UL_TV_1=UL_TV_1)
    elif patternType == "4TR_allChan_103":
        _populate_poc2_all_channel_103_tv_grid(nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, ulTvIdx=ulTvIdx, UL_TV=UL_TV, UL_TV_1=UL_TV_1)


def _set_poc2_slot_channels(
    patternNum, LP, DL_TV, UL_TV, channels, slot, idxCell
) -> None:
    """Set one cell-slot channel payload and channel type using the existing TV grids."""
    # nr_matlab/test/genLP_POC2.m:2424-2444
    slotInFrame = mod(slot, 20)
    if patternNum == 107:
        LP.SCHED[slot].config[idxCell].channels = concat(
            [cellstr(DL_TV[slot, idxCell]), cellstr(UL_TV[slot, idxCell])]
        )
        LP.SCHED[slot].config[idxCell].type = copy(channels[slot])
    elif ismember(slotInFrame, concat([5, 6, 15, 16])):
        if isempty(UL_TV[slot, idxCell]) or isnumeric(UL_TV[slot, idxCell]):
            LP.SCHED[slot].config[idxCell].channels = copy(cellarray([]))
        elif iscell(UL_TV[slot, idxCell]):
            LP.SCHED[slot].config[idxCell].channels = copy(UL_TV[slot, idxCell])
        else:
            LP.SCHED[slot].config[idxCell].channels = copy(
                cellstr(UL_TV[slot, idxCell])
            )
        LP.SCHED[slot].config[idxCell].type = copy(channels[slot])
    else:
        if isempty(DL_TV[slot, idxCell]) or isnumeric(DL_TV[slot, idxCell]):
            LP.SCHED[slot].config[idxCell].channels = copy(cellarray([]))
        elif iscell(DL_TV[slot, idxCell]):
            LP.SCHED[slot].config[idxCell].channels = copy(DL_TV[slot, idxCell])
        else:
            LP.SCHED[slot].config[idxCell].channels = copy(
                cellstr(DL_TV[slot, idxCell])
            )
        LP.SCHED[slot].config[idxCell].type = copy(channels[slot])


def _poc2_override_tv_filename(
    override_mix_tv_ind, override_tv_idx, override_tv_name_slot_idx
):
    """Format the requested regular, ULMIX or DLMIX override TV filename."""
    # nr_matlab/test/genLP_POC2.m:2268-2272
    if override_mix_tv_ind == 1:
        tmp_tv_str = sprintf(
            "TVnr_ULMIX_%04d_gNB_FAPI_s%d.h5",
            override_tv_idx,
            override_tv_name_slot_idx,
        )
    elif override_mix_tv_ind == 2:
        tmp_tv_str = sprintf(
            "TVnr_DLMIX_%04d_gNB_FAPI_s%d.h5",
            override_tv_idx,
            override_tv_name_slot_idx,
        )
    else:
        tmp_tv_str = sprintf(
            "TVnr_%04d_gNB_FAPI_s%d.h5", override_tv_idx, override_tv_name_slot_idx
        )
    return tmp_tv_str


def _apply_poc2_ulmix_uplink_slot_override(
    UL_TV,
    patternNum,
    override_cell_idx,
    override_slot_idx,
    tmp_tv_str,
    override_verbose,
) -> None:
    """Replace or append the ULMIX TV in one existing uplink cell-slot."""
    # nr_matlab/test/genLP_POC2.m:2284-2300
    if override_cell_idx > size(UL_TV, 2):
        return
    ul_tv_cell = UL_TV[override_slot_idx + 1, override_cell_idx]
    ul_tv_cell = flatten_cell(ul_tv_cell)
    if logical_not(iscell(ul_tv_cell)):
        ul_tv_cell = cellarray([ul_tv_cell])
    UL_TV_idx = find(cellfun(lambda x=None: contains(x, "ULMIX"), ul_tv_cell))
    if logical_not(isempty(UL_TV_idx)):
        original_tv = ul_tv_cell[UL_TV_idx(1)]
        if iscell(UL_TV[override_slot_idx + 1, override_cell_idx]):
            updated_tv_cell = cellarray(
                np.asarray(ul_tv_cell, dtype=object).copy(order="F")
            )
            updated_tv_cell[UL_TV_idx(1)] = tmp_tv_str
            UL_TV[override_slot_idx + 1, override_cell_idx] = updated_tv_cell
        else:
            UL_TV[override_slot_idx + 1, override_cell_idx] = tmp_tv_str
        if override_verbose == 1:
            fprintf(
                "Pattern %.1f: Replaced UL TV %s with %s at slot %d, cell %d\n",
                patternNum,
                original_tv,
                tmp_tv_str,
                override_slot_idx,
                override_cell_idx - 1,
            )
    else:
        UL_TV[override_slot_idx + 1, override_cell_idx] = concat(
            [UL_TV[override_slot_idx + 1, override_cell_idx], cellarray([tmp_tv_str])]
        )
        fprintf(
            "Pattern %.1f: Added UL TV %s at slot %d, cell %d\n",
            patternNum,
            tmp_tv_str,
            override_slot_idx,
            override_cell_idx - 1,
        )


def _apply_poc2_ulmix_downlink_slot_override(
    DL_TV,
    patternNum,
    override_cell_idx,
    override_slot_idx,
    tmp_tv_str,
    override_verbose,
) -> None:
    """Replace or append the ULMIX TV in one existing downlink or special cell-slot."""
    # nr_matlab/test/genLP_POC2.m:2309-2325
    if override_cell_idx > size(DL_TV, 2):
        return
    dl_tv_cell = DL_TV[override_slot_idx + 1, override_cell_idx]
    dl_tv_cell = flatten_cell(dl_tv_cell)
    if logical_not(iscell(dl_tv_cell)):
        dl_tv_cell = cellarray([dl_tv_cell])
    ULMIX_TV_idx = find(cellfun(lambda x=None: contains(x, "ULMIX"), dl_tv_cell))
    if logical_not(isempty(ULMIX_TV_idx)):
        original_tv = dl_tv_cell[ULMIX_TV_idx(1)]
        if iscell(DL_TV[override_slot_idx + 1, override_cell_idx]):
            updated_tv_cell = cellarray(
                np.asarray(dl_tv_cell, dtype=object).copy(order="F")
            )
            updated_tv_cell[ULMIX_TV_idx(1)] = tmp_tv_str
            DL_TV[override_slot_idx + 1, override_cell_idx] = updated_tv_cell
        else:
            DL_TV[override_slot_idx + 1, override_cell_idx] = tmp_tv_str
        if override_verbose == 1:
            fprintf(
                "Pattern %.1f: Replaced ULMIX TV %s with %s at slot %d, cell %d\n",
                patternNum,
                original_tv,
                tmp_tv_str,
                override_slot_idx,
                override_cell_idx - 1,
            )
    else:
        DL_TV[override_slot_idx + 1, override_cell_idx] = concat(
            [DL_TV[override_slot_idx + 1, override_cell_idx], cellarray([tmp_tv_str])]
        )
        if override_verbose == 1:
            fprintf(
                "Pattern %.1f: Added ULMIX TV %s at slot %d, cell %d\n",
                patternNum,
                tmp_tv_str,
                override_slot_idx,
                override_cell_idx - 1,
            )


def _apply_poc2_dlmix_downlink_slot_override(
    DL_TV,
    patternNum,
    override_cell_idx,
    override_slot_idx,
    tmp_tv_str,
    override_verbose,
) -> None:
    """Replace or append the DLMIX TV in one existing downlink cell-slot."""
    # nr_matlab/test/genLP_POC2.m:2337-2353
    if override_cell_idx > size(DL_TV, 2):
        return
    dl_tv_cell = DL_TV[override_slot_idx + 1, override_cell_idx]
    dl_tv_cell = flatten_cell(dl_tv_cell)
    if logical_not(iscell(dl_tv_cell)):
        dl_tv_cell = cellarray([dl_tv_cell])
    DL_TV_idx = find(cellfun(lambda x=None: contains(x, "DLMIX"), dl_tv_cell))
    if logical_not(isempty(DL_TV_idx)):
        original_tv = dl_tv_cell[DL_TV_idx(1)]
        if iscell(DL_TV[override_slot_idx + 1, override_cell_idx]):
            updated_tv_cell = cellarray(
                np.asarray(dl_tv_cell, dtype=object).copy(order="F")
            )
            updated_tv_cell[DL_TV_idx(1)] = tmp_tv_str
            DL_TV[override_slot_idx + 1, override_cell_idx] = updated_tv_cell
        else:
            DL_TV[override_slot_idx + 1, override_cell_idx] = tmp_tv_str
        if override_verbose == 1:
            fprintf(
                "Pattern %.1f: Replaced DL TV %s with %s at slot %d, cell %d\n",
                patternNum,
                original_tv,
                tmp_tv_str,
                override_slot_idx,
                override_cell_idx - 1,
            )
    else:
        DL_TV[override_slot_idx + 1, override_cell_idx] = concat(
            [DL_TV[override_slot_idx + 1, override_cell_idx], cellarray([tmp_tv_str])]
        )
        if override_verbose == 1:
            fprintf(
                "Pattern %.1f: Added DL TV %s at slot %d, cell %d\n",
                patternNum,
                tmp_tv_str,
                override_slot_idx,
                override_cell_idx - 1,
            )


def _apply_poc2_tv_override_row(
    nCell, UL_TV, patternNum, DL_TV, override_cfg_row
) -> None:
    """Apply one authored TV override row to the eligible cells in order."""
    # nr_matlab/test/genLP_POC2.m:2230-2353
    override_cell_idx_array = override_cfg_row[3]
    override_tv_idx_base = override_cfg_row[4]
    override_tv_idx_incre_ind = override_cfg_row[5]
    override_slot_idx = override_cfg_row[6]
    override_tv_name_slot_idx = override_cfg_row[7]
    override_mix_tv_ind = override_cfg_row[8]
    override_target_tv_dl_ind = override_cfg_row[9]
    override_verbose = override_cfg_row[10]
    if logical_not(isvector(override_cell_idx_array)):
        override_cell_idx_array = concat([override_cell_idx_array])
    total_cells = sum(nCell)
    for cell_offset in arange(1, length(override_cell_idx_array)).reshape(-1):
        override_cell_idx_0based = override_cell_idx_array(cell_offset)
        if override_cell_idx_0based >= total_cells:
            continue
        override_cell_idx = override_cell_idx_0based + 1
        if override_tv_idx_incre_ind == 1:
            override_tv_idx = override_tv_idx_base + (cell_offset - 1)
        else:
            override_tv_idx = copy(override_tv_idx_base)
        tmp_tv_str = _poc2_override_tv_filename(
            override_mix_tv_ind, override_tv_idx, override_tv_name_slot_idx
        )
        if override_target_tv_dl_ind == 0:
            if ismember(override_slot_idx, concat([4, 5, 14, 15])):
                _apply_poc2_ulmix_uplink_slot_override(UL_TV=UL_TV, patternNum=patternNum, override_cell_idx=override_cell_idx, override_slot_idx=override_slot_idx, tmp_tv_str=tmp_tv_str, override_verbose=override_verbose)
            else:
                _apply_poc2_ulmix_downlink_slot_override(DL_TV=DL_TV, patternNum=patternNum, override_cell_idx=override_cell_idx, override_slot_idx=override_slot_idx, tmp_tv_str=tmp_tv_str, override_verbose=override_verbose)
        else:
            _apply_poc2_dlmix_downlink_slot_override(DL_TV=DL_TV, patternNum=patternNum, override_cell_idx=override_cell_idx, override_slot_idx=override_slot_idx, tmp_tv_str=tmp_tv_str, override_verbose=override_verbose)


def _validate_poc2_cell_count_argument(cellCountToGenerate, nargin):
    """Validate the optional nonnegative integer cell count using the original call arity."""
    # nr_matlab/test/genLP_POC2.m:21
    if nargin < 2:
        cellCountToGenerate = []
    elif logical_not(isempty(cellCountToGenerate)):
        if (
            logical_not(isnumeric(cellCountToGenerate))
            or logical_not(isscalar(cellCountToGenerate))
            or logical_not(isfinite(cellCountToGenerate))
            or (cellCountToGenerate < 0)
            or (fix(cellCountToGenerate) != cellCountToGenerate)
        ):
            error("cellCountToGenerate must be a non-negative integer scalar.")
    return cellCountToGenerate


@_dataclass(frozen=True, slots=True, eq=False)
class _Poc2LaunchCase:
    """One resolved catalog case, including cell limits, bindings and overrides."""

    number: object
    cell_count: object
    tv_cells: object
    pattern_type: object
    downlink_tvs: object
    downlink_group_delta: object
    uplink_tvs: object
    special_tvs: object
    downlink_beamforming_tv: object
    uplink_beamforming_tv: object
    beamforming_srs_bindings: object
    channels: object
    overrides: object

    def launch_arguments(self, cells):
        """Retain the original thirteen-argument launch-pattern ABI."""
        return (
            self.number, cells, self.tv_cells, self.pattern_type,
            self.downlink_tvs, self.downlink_group_delta, self.uplink_tvs,
            self.special_tvs, self.downlink_beamforming_tv,
            self.uplink_beamforming_tv, self.beamforming_srs_bindings,
            self.channels, self.overrides,
        )


def _poc2_launch_case(
    row,
    default_cells,
    requested_cells,
    special_slots,
    beamforming,
    beamforming_srs,
    overrides,
):
    """Resolve one selected catalog row before constructing its launch requests."""
    # nr_matlab/test/genLP_POC2.m:500-550
    number = row[1]
    tv_cells = row[2]
    pattern_type = row[3]
    downlink_tvs = row[4]
    downlink_group_delta = row[5]
    uplink_tvs = row[6]
    channels = row[7]
    cell_count = _poc2_effective_cell_count(requested_cells, default_cells, number)
    special_slot_rows = special_slots(
        cell2mat(special_slots(arange(), 1)) == number, arange()
    )
    special_tvs = _poc2_special_slot_tv_indices(special_slot_rows, tv_cells)
    downlink_bfw, uplink_bfw, bindings = _poc2_case_beamforming_configuration(
        beamforming, number, beamforming_srs
    )
    override_rows = overrides(cell2mat(overrides(arange(), 1)) == number, arange())
    return _Poc2LaunchCase(
        number, cell_count, tv_cells, pattern_type, downlink_tvs,
        downlink_group_delta, uplink_tvs, special_tvs,
        downlink_bfw, uplink_bfw, bindings, channels, override_rows,
    )


def _poc2_case_launch_calls(case):
    """Return this case's ordered requests without mutating the outer collector."""
    # nr_matlab/test/genLP_POC2.m:559-578
    calls = []
    if case.pattern_type == "CA":
        combinations = _poc2_carrier_aggregation_cell_counts(case.tv_cells)
        for index in arange(1, length(combinations)).reshape(-1):
            calls.append(case.launch_arguments(combinations(index, arange())))
    else:
        for cells in arange(1, case.cell_count).reshape(-1):
            calls.append(case.launch_arguments(cells))
    return calls


def _populate_poc2_fdd_tv_grid(
    nCell, nTvCell, dlTvIdx1, ulTvIdx, DL_TV, UL_TV, UL_TV_1
) -> None:
    """Populate the 20-slot FDD downlink and uplink TV grids."""
    # Python compatibility extension: FDD pattern 107 TV grids.
    prachSlots = concat([2, 7, 12, 17])
    for slot in arange(1, 20).reshape(-1):
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                dlGroupOffset, ulGroupOffset = _poc2_fdd_tv_group_offsets(nTvCell=nTvCell, slot=slot, prachSlots=prachSlots, b=b)
                dlTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dlGroupOffset
                ulTvIndex = cell_idx_in_b + ulTvIdx(b) - 1 + ulGroupOffset
                DL_TV[slot, cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", dlTvIdx
                )
                UL_TV[slot, cell_idx] = sprintf(
                    "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", ulTvIndex
                )
                cell_idx = cell_idx + 1
    UL_TV_1[arange(1, sum(nCell))] = deal(UL_TV[1, arange(1, sum(nCell))])


def _append_poc2_64tr_beamforming_tvs(
    nCell, nSlot, bfwTvDlIdx, DL_TV, UL_TV, bfwTvUlIdx
) -> None:
    """Append the authored 64TR beamforming TVs after channel TVs."""
    # nr_matlab/test/genLP_POC2.m:2096-2137
    for idxCell in arange(1, nCell).reshape(-1):
        for slot in arange(1, nSlot).reshape(-1):
            _append_poc2_64tr_slot_beamforming_tvs(bfwTvDlIdx=bfwTvDlIdx, DL_TV=DL_TV, UL_TV=UL_TV, bfwTvUlIdx=bfwTvUlIdx, slot=slot, idxCell=idxCell)


def _bind_poc2_srs_beamforming_tvs(
    bfw_srs_bind_cfg, nCell, DL_TV, UL_TV, channels
) -> None:
    """Bind SRS and beamforming TVs to the configured cells and slots."""
    # nr_matlab/test/genLP_POC2.m:2148-2217
    for i in arange(1, size(bfw_srs_bind_cfg, 1)).reshape(-1):
        currentRow = bfw_srs_bind_cfg(i, arange())
        cellIdxOverride = currentRow[9]
        if isempty(cellIdxOverride):
            cellsToApply = arange(1, nCell)
        else:
            availableCells = arange(0, nCell - 1)
            cellsToApply = intersect(cellIdxOverride, availableCells) + 1
        for idxCell in cellsToApply.reshape(-1):
            _bind_poc2_cell_srs_tvs(DL_TV=DL_TV, UL_TV=UL_TV, currentRow=currentRow, idxCell=idxCell)
            _bind_poc2_cell_downlink_beamforming_tvs(UL_TV=UL_TV, DL_TV=DL_TV, channels=channels, currentRow=currentRow, idxCell=idxCell)
            _bind_poc2_cell_uplink_beamforming_tvs(DL_TV=DL_TV, UL_TV=UL_TV, channels=channels, currentRow=currentRow, idxCell=idxCell)


def _apply_poc2_tv_overrides(override_cfg, nCell, UL_TV, patternNum, DL_TV) -> None:
    """Apply authored TV overrides in row and cell order."""
    # nr_matlab/test/genLP_POC2.m:2228-2353
    for i in arange(1, size(override_cfg, 1)).reshape(-1):
        override_cfg_row = override_cfg(i, arange())
        _apply_poc2_tv_override_row(nCell=nCell, UL_TV=UL_TV, patternNum=patternNum, DL_TV=DL_TV, override_cfg_row=override_cfg_row)


def _populate_poc2_eighty_slot_special_downlink(
    nCell, frame, dlTvIdx1, nTvCell, DL_TV
) -> None:
    """Populate the special downlink slot for the single-UEG eighty-slot families."""
    # nr_matlab/test/genLP_POC2.m:784-794
    slot = 17
    for cell_idx in arange(1, nCell).reshape(-1):
        tmpTvIdx = _poc2_eighty_slot_special_dl_tv_index(frame=frame, slot=slot, cell_idx=cell_idx, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell)
        if tmpTvIdx < 1000:
            DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                "TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx
            )
        else:
            DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
            )


def _build_poc2_channel_map():
    """Build the authored channel schedules indexed by their catalog keys."""
    # nr_matlab/test/genLP_POC2.m:53-466
    PDSCH = cellarray(["PDSCH"])
    PDSCH_PDCCH = cellarray(["PDSCH", "PDCCH_DL"])
    PDSCH_PDCCHDLUL = cellarray(["PDSCH", "PDCCH_DL", "PDCCH_UL"])
    PDSCH_PDCCH_CSI = cellarray(["PDSCH", "PDCCH_DL", "CSI_RS"])
    PDSCH_PDCCHDLUL_CSI = cellarray(["PDSCH", "CSI_RS", "PDCCH_DL", "PDCCH_UL"])
    PDSCH_SSB_PDCCH = cellarray(["PDSCH", "PBCH", "PDCCH_DL"])
    PDSCH_SSB_PDCCHDLUL = cellarray(["PDSCH", "PBCH", "PDCCH_DL", "PDCCH_UL"])
    PDSCH_SSB_PDCCH_CSI = cellarray(["PBCH", "PDSCH", "PDCCH_DL", "CSI_RS"])
    PUSCH = cellarray(["PUSCH"])
    PUSCH_PUCCH = cellarray(["PUSCH", "PUCCH"])
    PUSCH_PUCCH_SRS = cellarray(["PUSCH", "PUCCH", "SRS"])
    PUSCH_PRACH = cellarray(["PUSCH", "PRACH"])
    PUSCH_PUCCH_PRACH = cellarray(["PUSCH", "PUCCH", "PRACH"])
    PUSCH_PUCCH_PRACH_SRS = cellarray(["PUSCH", "PUCCH", "PRACH", "SRS"])
    PUCCH_PRACH = cellarray(["PUCCH", "PRACH"])
    Special_PUSCH_PUCCH_PRACH = cellarray(["Special!", "PUSCH", "PUCCH", "PRACH"])
    FDD_DLUL = cellarray(["PDSCH", "PDCCH_DL", "PDCCH_UL", "CSI_RS", "PUSCH", "PUCCH"])
    FDD_DLUL_PRACH = cellarray(
        ["PDSCH", "PDCCH_DL", "PDCCH_UL", "CSI_RS", "PUSCH", "PUCCH", "PRACH"]
    )
    FDD_DLUL_NO_CSI = cellarray(["PDSCH", "PDCCH_DL", "PDCCH_UL", "PUSCH", "PUCCH"])
    FDD_DLUL_NO_CSI_PRACH = cellarray(
        ["PDSCH", "PDCCH_DL", "PDCCH_UL", "PUSCH", "PUCCH", "PRACH"]
    )
    SSB_PDCCHDLUL = cellarray(["PBCH", "PDCCH_DL", "PDCCH_UL"])
    PDCCHDLUL = cellarray(["PDCCH_DL", "PDCCH_UL"])
    SSB_PDCCHDLUL_PUSCH = cellarray(["PBCH", "PDCCH_DL", "PDCCH_UL", "PUSCH"])
    PDCCHDLUL_PUSCH = cellarray(["PDCCH_DL", "PDCCH_UL", "PUSCH"])
    SSB_PDCCHDLUL_SRS = cellarray(["PBCH", "PDCCH_DL", "PDCCH_UL", "SRS"])
    PDCCHDLUL_SRS = cellarray(["PDCCH_DL", "PDCCH_UL", "SRS"])
    SSB_PDCCHDLUL_PDSCH = cellarray(["PBCH", "PDCCH_DL", "PDCCH_UL", "PDSCH"])
    PDCCHDLUL_PDSCH = cellarray(["PDCCH_DL", "PDCCH_UL", "PDSCH"])
    PDSCH_PDCCHDLUL_SRS = cellarray(["PDSCH", "PDCCH_DL", "PDCCH_UL", "SRS"])
    CSI_SRS = cellarray(["CSI_RS", "SRS"])
    # legacy channels
    channels_A = cellarray([1, 20])
    channels_A[arange(1, 5)] = cellarray(
        [
            PDSCH_SSB_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
            PUSCH_PUCCH,
        ]
    )
    channels_A[arange(6, 10)] = cellarray(
        [
            Special_PUSCH_PUCCH_PRACH,
            PDSCH_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
        ]
    )
    channels_A[arange(11, 15)] = cellarray(
        [
            PDSCH_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
            PUSCH_PUCCH,
        ]
    )
    channels_A[arange(16, 20)] = cellarray(
        [
            Special_PUSCH_PUCCH_PRACH,
            PDSCH_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
            PDSCH_PDCCH_CSI,
        ]
    )
    channels_A2 = copy(channels_A)
    for slot in arange(1, 4).reshape(-1):
        channels_A2[slot] = cellarray([PDSCH_SSB_PDCCH_CSI])
    # shared channel only
    channels_B = cellarray([1, 20])
    for slot in concat([arange(1, 4), arange(7, 14), arange(17, 20)]).reshape(-1):
        channels_B[slot] = cellarray([PDSCH])
    for slot in concat([5, 6, 15, 16]).reshape(-1):
        channels_B[slot] = cellarray([PUSCH])
    # 4 beams setting, SFN # 2 == 0
    channels_C = cellarray([1, 20])
    channels_C[arange(1, 5)] = cellarray(
        [PDSCH_SSB_PDCCH, PDSCH_SSB_PDCCH, PDSCH_SSB_PDCCH, PDSCH_PDCCH, PUSCH_PUCCH]
    )
    channels_C[arange(6, 10)] = cellarray(
        [PUSCH_PUCCH_PRACH, PDSCH_PDCCH, PDSCH_PDCCH, PDSCH_PDCCH, PDSCH_PDCCH]
    )
    channels_C[arange(11, 15)] = cellarray(
        [PDSCH_PDCCH, PDSCH_PDCCH, PDSCH_PDCCH, PDSCH_PDCCH, PUSCH_PUCCH]
    )
    channels_C[arange(16, 20)] = cellarray(
        [PUSCH_PUCCH, PDSCH_PDCCH, PDSCH_PDCCH, PDSCH_PDCCH, PDSCH_PDCCH]
    )
    channels_D = cellarray([1, 20])
    channels_D[arange(1, 5)] = cellarray(
        [
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PUSCH_PUCCH,
        ]
    )
    channels_D[arange(6, 10)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_D[arange(11, 15)] = cellarray(
        [
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PUSCH_PUCCH,
        ]
    )
    channels_D[arange(16, 20)] = cellarray(
        [
            PUSCH_PUCCH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_E = cellarray([1, 20])
    for slot in concat([1, 2, 11, 12, arange(17, 20)]).reshape(-1):
        channels_E[slot] = cellarray([PDSCH_PDCCH_CSI])
    for slot in concat([3, 4, arange(7, 10), 13, 14]).reshape(-1):
        channels_E[slot] = cellarray([PDSCH_PDCCH])
    channels_E[5] = cellarray([PUSCH_PUCCH])
    channels_E[6] = cellarray([PUSCH_PUCCH_PRACH])
    channels_E[15] = cellarray([PUSCH_PUCCH])
    channels_E[16] = cellarray([PUSCH_PUCCH])
    channels_F = cellarray([1, 20])
    for slot in concat([1, 2, 11, 12, arange(17, 20)]).reshape(-1):
        channels_F[slot] = cellarray([PDSCH_PDCCHDLUL_CSI])
    for slot in concat([3, 4, arange(7, 10), 13, 14]).reshape(-1):
        channels_F[slot] = cellarray([PDSCH_PDCCHDLUL])
    channels_F[5] = cellarray([PUSCH_PUCCH])
    channels_F[6] = cellarray([PUSCH_PUCCH_PRACH])
    channels_F[15] = cellarray([PUSCH_PUCCH])
    channels_F[16] = cellarray([PUSCH_PUCCH])
    channels_G = cellarray([1, 80])
    channels_G[arange(1, 20)] = channels_D(arange(1, 20))
    channels_G[arange(21, 40)] = channels_F(arange(1, 20))
    channels_G[arange(41, 60)] = channels_D(arange(1, 20))
    channels_G[arange(61, 80)] = channels_F(arange(1, 20))
    ## 7 beams setting, 80 slots
    channels_H = cellarray([1, 80])
    # 0                          1                    2                    3                    4
    channels_H[arange(1, 5)] = cellarray(
        [
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_SSB_PDCCHDLUL,
            SSB_PDCCHDLUL,
            PUSCH_PUCCH,
        ]
    )
    channels_H[arange(6, 10)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
        ]
    )
    channels_H[arange(11, 15)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDCCHDLUL,
            PUSCH_PUCCH,
        ]
    )
    channels_H[arange(16, 20)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    # 0                          1                    2                    3                    4
    channels_H[arange(21, 25)] = cellarray(
        [PDSCH_PDCCHDLUL, PDSCH_PDCCHDLUL, PDSCH_PDCCHDLUL, PDCCHDLUL, PUSCH_PUCCH]
    )
    channels_H[arange(26, 30)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
        ]
    )
    channels_H[arange(31, 35)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDCCHDLUL,
            PUSCH_PUCCH,
        ]
    )
    channels_H[arange(36, 40)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_H[arange(41, 60)] = channels_H(arange(1, 20))
    # frame 3:
    channels_H[arange(61, 80)] = channels_H(arange(21, 40))
    # 40 MHz ave, slots 5 and 15 has no PUSCH
    channels_I = copy(channels_H)
    channels_I[5 + 1] = PUCCH_PRACH
    channels_I[15 + 1] = PUCCH_PRACH
    channels_I[25 + 1] = PUCCH_PRACH
    channels_I[35 + 1] = PUCCH_PRACH
    channels_I[45 + 1] = PUCCH_PRACH
    channels_I[65 + 1] = PUCCH_PRACH
    channels_I[75 + 1] = PUCCH_PRACH
    channels_J = copy(channels_H)
    channels_J[3 + 1] = SSB_PDCCHDLUL_PUSCH
    channels_J[13 + 1] = PDCCHDLUL_PUSCH
    channels_J[23 + 1] = PDCCHDLUL_PUSCH
    channels_J[33 + 1] = PDCCHDLUL_PUSCH
    channels_J[43 + 1] = SSB_PDCCHDLUL_PUSCH
    channels_J[53 + 1] = PDCCHDLUL_PUSCH
    channels_J[63 + 1] = PDCCHDLUL_PUSCH
    channels_J[73 + 1] = PDCCHDLUL_PUSCH
    channels_K = copy(channels_H)
    channels_K[3 + 1] = SSB_PDCCHDLUL_SRS
    channels_K[13 + 1] = PDCCHDLUL_SRS
    channels_K[23 + 1] = PDCCHDLUL_SRS
    channels_K[33 + 1] = PDCCHDLUL_SRS
    channels_K[43 + 1] = SSB_PDCCHDLUL_SRS
    channels_K[53 + 1] = PDCCHDLUL_SRS
    channels_K[63 + 1] = PDCCHDLUL_SRS
    channels_K[73 + 1] = PDCCHDLUL_SRS
    channels_L = copy(channels_H)
    channels_L[3 + 1] = SSB_PDCCHDLUL_PDSCH
    channels_L[13 + 1] = PDCCHDLUL_PDSCH
    channels_L[23 + 1] = PDCCHDLUL_PDSCH
    channels_L[33 + 1] = PDCCHDLUL_PDSCH
    channels_L[43 + 1] = SSB_PDCCHDLUL_PDSCH
    channels_L[53 + 1] = PDCCHDLUL_PDSCH
    channels_L[63 + 1] = PDCCHDLUL_PDSCH
    channels_L[73 + 1] = PDCCHDLUL_PDSCH
    channels_M = cellarray([1, 40])
    # 0                          1                    2                    3                    4
    channels_M[arange(1, 5)] = cellarray(
        [
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_M[arange(6, 10)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_M[arange(11, 15)] = cellarray(
        [
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_M[arange(16, 20)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    # 0                          1                    2                    3                    4
    channels_M[arange(21, 25)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_M[arange(26, 30)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_M[arange(31, 35)] = cellarray(
        [
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_M[arange(36, 40)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_N = copy(channels_L)
    for i in arange(0, 7).reshape(-1):
        channels_N[4 + dot(10, i) + 1] = PUSCH
        channels_N[5 + dot(10, i) + 1] = PUSCH
    # 64TR setting, 40 slots, pdsch in special slot, PUSCH only in U slot
    channels_O = copy(channels_M)
    for i in arange(0, 3).reshape(-1):
        channels_O[4 + dot(10, i) + 1] = PUSCH
        channels_O[5 + dot(10, i) + 1] = PUSCH
    channels_O[23 + 1] = PDSCH_PDCCHDLUL
    channels_O[33 + 1] = PDSCH_PDCCHDLUL
    channels_P = cellarray([1, 40])
    # 0                          1                    2                    3                    4
    channels_P[arange(1, 5)] = cellarray(
        [
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_P[arange(6, 10)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_P[arange(11, 15)] = cellarray(
        [
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PUSCH_PUCCH,
        ]
    )
    channels_P[arange(16, 20)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    # 0                          1                    2                    3                    4
    channels_P[arange(21, 25)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_P[arange(26, 30)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_P[arange(31, 35)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PUSCH_PUCCH,
        ]
    )
    channels_P[arange(36, 40)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
        ]
    )
    channels_Q = cellarray([1, 40])
    # 0                          1                    2                    3                    4
    channels_Q[arange(1, 5)] = cellarray(
        [
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH_SRS,
        ]
    )
    channels_Q[arange(6, 10)] = cellarray(
        [
            PUSCH_PUCCH_PRACH_SRS,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_Q[arange(11, 15)] = cellarray(
        [
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PUSCH_PUCCH_SRS,
        ]
    )
    channels_Q[arange(16, 20)] = cellarray(
        [
            PUSCH_PUCCH_PRACH_SRS,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    # 0                          1                    2                    3                    4
    channels_Q[arange(21, 25)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH_SRS,
        ]
    )
    channels_Q[arange(26, 30)] = cellarray(
        [
            PUSCH_PUCCH_PRACH_SRS,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_Q[arange(31, 35)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PUSCH_PUCCH_SRS,
        ]
    )
    channels_Q[arange(36, 40)] = cellarray(
        [
            PUSCH_PUCCH_PRACH_SRS,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
        ]
    )
    channels_R = cellarray([1, 80])
    # 0                          1                    2                    3                    4
    channels_R[arange(1, 5)] = cellarray(
        [
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_R[arange(6, 10)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_R[arange(11, 15)] = cellarray(
        [
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_R[arange(16, 20)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    # 0                          1                    2                    3                    4
    channels_R[arange(21, 25)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_R[arange(26, 30)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_R[arange(31, 35)] = cellarray(
        [
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_R[arange(36, 40)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    # 0                          1                    2                    3                    4
    channels_R[arange(41, 45)] = cellarray(
        [
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_R[arange(46, 50)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_R[arange(51, 55)] = cellarray(
        [
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_R[arange(56, 60)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    # 0                          1                    2                    3                    4
    channels_R[arange(61, 65)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_R[arange(66, 70)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_R[arange(71, 75)] = cellarray(
        [
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH,
        ]
    )
    channels_R[arange(76, 80)] = cellarray(
        [
            PUSCH_PUCCH_PRACH,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_S = copy(channels_R)
    channels_S[16] = cellarray([PUSCH_PUCCH])
    channels_S[36] = cellarray([PUSCH_PUCCH])
    channels_S[56] = cellarray([PUSCH_PUCCH])
    channels_S[76] = cellarray([PUSCH_PUCCH])
    channels_S[24] = cellarray([CSI_SRS])
    # 40 slots, worst-case column G, based on 90624, SRS on all slots
    channels_T = cellarray([1, 40])
    # 0                          1                    2                    3                    4
    channels_T[arange(1, 5)] = cellarray(
        [
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_SSB_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH_SRS,
        ]
    )
    channels_T[arange(6, 10)] = cellarray(
        [
            PUSCH_PUCCH_PRACH_SRS,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_T[arange(11, 15)] = cellarray(
        [
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH_SRS,
        ]
    )
    channels_T[arange(16, 20)] = cellarray(
        [
            PUSCH_PUCCH_PRACH_SRS,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    # 0                          1                    2                    3                    4
    channels_T[arange(21, 25)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH_SRS,
        ]
    )
    channels_T[arange(26, 30)] = cellarray(
        [
            PUSCH_PUCCH_PRACH_SRS,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL,
        ]
    )
    channels_T[arange(31, 35)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL,
            PDSCH_PDCCHDLUL_SRS,
            PUSCH_PUCCH_SRS,
        ]
    )
    channels_T[arange(36, 40)] = cellarray(
        [
            PUSCH_PUCCH_PRACH_SRS,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
        ]
    )
    channels_U = copy(channels_S)
    for subframeIdx in arange(0, 3).reshape(-1):
        channels_U[dot(subframeIdx, 20) + 5] = cellarray([PUSCH_PUCCH_SRS])
        channels_U[dot(subframeIdx, 20) + 6] = cellarray([PUSCH_PUCCH_PRACH_SRS])
        channels_U[dot(subframeIdx, 20) + 15] = cellarray([PUSCH_PUCCH_SRS])
        channels_U[dot(subframeIdx, 20) + 16] = cellarray([PUSCH_PUCCH_SRS])
    # Simple pattern: only PDSCH/PUSCH/PRACH (no PUCCH, no control channels)
    channels_V = cellarray([1, 40])
    for slot in concat(
        [
            arange(1, 3),
            arange(7, 13),
            arange(17, 20),
            arange(21, 23),
            arange(27, 33),
            arange(37, 40),
        ]
    ).reshape(-1):
        channels_V[slot] = cellarray([PDSCH])
    # S slots: empty (no channels)
    channels_V[4] = cellarray([cellarray([])])
    channels_V[14] = cellarray([cellarray([])])
    channels_V[24] = cellarray([cellarray([])])
    channels_V[34] = cellarray([cellarray([])])
    # U slots: PUSCH only
    channels_V[5] = cellarray([PUSCH])
    channels_V[6] = cellarray([PUSCH_PRACH])
    channels_V[15] = cellarray([PUSCH])
    channels_V[16] = cellarray([PUSCH])
    channels_V[25] = cellarray([PUSCH])
    channels_V[26] = cellarray([PUSCH_PRACH])
    channels_V[35] = cellarray([PUSCH])
    channels_V[36] = cellarray([PUSCH])
    # Pattern 103: multichannel, 40-slot frame (SFN#2=0 + SFN#2=1)
    channels_103 = cellarray([1, 40])
    channels_103[arange(1, 3)] = cellarray(
        [PDSCH_PDCCHDLUL_CSI, PDSCH_PDCCHDLUL_CSI, PDSCH_PDCCHDLUL_CSI]
    )
    channels_103[4] = cellarray([PDCCHDLUL_PDSCH])
    channels_103[5] = cellarray([PUSCH_PUCCH])
    channels_103[6] = cellarray([PUSCH_PUCCH_PRACH])
    channels_103[arange(7, 13)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
        ]
    )
    channels_103[14] = cellarray([PDCCHDLUL_PDSCH])
    channels_103[15] = cellarray([PUSCH_PUCCH])
    channels_103[16] = cellarray([PUSCH_PUCCH_PRACH])
    channels_103[arange(17, 20)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
        ]
    )
    channels_103[arange(21, 23)] = cellarray(
        [PDSCH_PDCCHDLUL_CSI, PDSCH_PDCCHDLUL_CSI, PDSCH_PDCCHDLUL_CSI]
    )
    channels_103[24] = cellarray([PDCCHDLUL_PDSCH])
    channels_103[25] = cellarray([PUSCH_PUCCH])
    channels_103[26] = cellarray([PUSCH_PUCCH_PRACH])
    channels_103[arange(27, 33)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
        ]
    )
    channels_103[34] = cellarray([PDCCHDLUL_PDSCH])
    channels_103[35] = cellarray([PUSCH_PUCCH])
    channels_103[36] = cellarray([PUSCH_PUCCH_PRACH])
    channels_103[arange(37, 40)] = cellarray(
        [
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
            PDSCH_PDCCHDLUL_CSI,
        ]
    )
    channels_107 = cellarray([1, 20])
    channels_107[arange(1, 10)] = cellarray(
        [
            FDD_DLUL,
            FDD_DLUL_PRACH,
            FDD_DLUL,
            FDD_DLUL,
            FDD_DLUL,
            FDD_DLUL,
            FDD_DLUL_PRACH,
            FDD_DLUL,
            FDD_DLUL,
            FDD_DLUL,
        ]
    )
    channels_107[arange(11, 20)] = cellarray(
        [
            FDD_DLUL_NO_CSI,
            FDD_DLUL_NO_CSI_PRACH,
            FDD_DLUL_NO_CSI,
            FDD_DLUL_NO_CSI,
            FDD_DLUL_NO_CSI,
            FDD_DLUL_NO_CSI,
            FDD_DLUL_NO_CSI_PRACH,
            FDD_DLUL_NO_CSI,
            FDD_DLUL_NO_CSI,
            FDD_DLUL_NO_CSI,
        ]
    )
    channelMap = containers.Map("KeyType", "char", "ValueType", "any")
    channelMap["channels_A"] = channels_A
    channelMap["channels_A2"] = channels_A2
    channelMap["channels_B"] = channels_B
    channelMap["channels_C"] = channels_C
    channelMap["channels_D"] = channels_D
    channelMap["channels_E"] = channels_E
    channelMap["channels_F"] = channels_F
    channelMap["channels_G"] = channels_G
    channelMap["channels_H"] = channels_H
    channelMap["channels_I"] = channels_I
    channelMap["channels_J"] = channels_J
    channelMap["channels_K"] = channels_K
    channelMap["channels_L"] = channels_L
    channelMap["channels_M"] = channels_M
    channelMap["channels_N"] = channels_N
    channelMap["channels_O"] = channels_O
    channelMap["channels_P"] = channels_P
    channelMap["channels_Q"] = channels_Q
    channelMap["channels_R"] = channels_R
    channelMap["channels_S"] = channels_S
    channelMap["channels_T"] = channels_T
    channelMap["channels_U"] = channels_U
    channelMap["channels_V"] = channels_V
    channelMap["channels_103"] = channels_103
    channelMap["channels_107"] = channels_107
    return channelMap


def _warn_poc2_deprecated_patterns(TcToTest, CFG) -> None:
    """Warn for requested patterns omitted from the live POC2 catalog."""
    # nr_matlab/test/genLP_POC2.m:473-483
    if isnumeric(TcToTest):
        poc2Patterns = cell2mat(CFG(arange(), 1))
        requestedPatterns = reshape(TcToTest, 1, [])
        for idxPattern in arange(1, numel(requestedPatterns)).reshape(-1):
            requestedPattern = requestedPatterns(idxPattern)
            if ismember(requestedPattern, poc2Patterns):
                continue
            patternText = sprintf("%.10g", requestedPattern)
            try:
                if logical_not(perfPatternTvYaml("poc2_pattern", patternText)):
                    patternId = perfPatternTvYaml("pattern_id", patternText)
                    warning(
                        "genLP_POC2:DeprecatedPattern",
                        "Pattern %.10g (%s) is deprecated and has no pattern_type; skipping LP generation.",
                        requestedPattern,
                        patternId,
                    )
            finally:
                pass


@function
def genLP_POC2(caseSet: _Any = None, cellCountToGenerate: _Any = None, *args: _Any, **kwargs: _Any) -> int:
    """Generate POC2 launch-pattern YAML files for the requested cases.

    Args:
        caseSet: Numeric case selection, ``"full"``, or ``"compact"``. Omission
            selects the full catalog using the existing MATLAB call-arity rule.
        cellCountToGenerate: Optional per-pattern cell-count override.
        *args: Additional positional arguments retained by the MATLAB adapter.
        **kwargs: ``tv_dir`` selects the output directory; ``workers`` selects
            the number of case-generation workers.

    Returns:
        Zero after the selected launch-pattern generation completes.

    Raises:
        ValueError: If the worker count is invalid.
        RuntimeError: If the selector or cell-count override is unsupported.
        OSError: If output files cannot be removed or written.
    """

    nargin = genLP_POC2.nargin
    tv_dir = kwargs.pop("tv_dir", "GPU_test_input")
    workers = kwargs.pop("workers", 1)
    validate_workers(workers)
    set_launch_output_dir(tv_dir)
    if cellCountToGenerate is None:
        cellCountToGenerate = []

    compact_TC = perfPatternTvYaml("compact_case_set")
    # nr_matlab/test/genLP_POC2.m:18
    cellCountToGenerate = _validate_poc2_cell_count_argument(cellCountToGenerate, nargin)

    # Full/compact counts select defaults; explicit requests use config_cells
    # as capacity while preserving that configured stride between TV groups.
    TcToTest, useCompactCells = _select_poc2_case_set(caseSet, nargin, compact_TC)

    ## channels in a slot
    channelMap = _build_poc2_channel_map()
    CFG,fullCellCount,compactCellCount,S_SLOT_CFG,BFW_CFG,BFW_SRS_BIND_CFG,OVERRIDE_CFG=perfPatternTvYaml("poc2_cfg",channelMap,nargout=7)
    # nr_matlab/test/genLP_POC2.m:466

    nCases, __ = size(CFG, nargout=2)
    # nr_matlab/test/genLP_POC2.m:470
    _warn_poc2_deprecated_patterns(TcToTest, CFG)

    launch_calls = []
    for n in arange(1, nCases).reshape(-1):
        patternNum = CFG[n, 1]
        # nr_matlab/test/genLP_POC2.m:497
        if (isnumeric(TcToTest) and ismember(patternNum, TcToTest)) or (
            logical_not(isnumeric(TcToTest)) and TcToTest == "full"
        ):
            default_cells = compactCellCount[n] if useCompactCells else fullCellCount[n]
            case = _poc2_launch_case(
                CFG(n, arange()),
                default_cells,
                cellCountToGenerate,
                S_SLOT_CFG,
                BFW_CFG,
                BFW_SRS_BIND_CFG,
                OVERRIDE_CFG,
            )
            launch_calls.extend(_poc2_case_launch_calls(case))

    # Validate every selected case above before changing any output files.
    if caseSet is None or (
        isinstance(caseSet, str) and caseSet.lower() in {"full", "compact"}
    ):
        _reconcile_generated_pattern_families(tv_dir)
    _execute_poc2_launch_calls(workers, launch_calls, tv_dir)

    errFlag = 0
    # nr_matlab/test/genLP_POC2.m:603
    return errFlag


def _poc2_eighty_slot_special_dl_tv_index(frame, slot, cell_idx, dlTvIdx1, nTvCell):
    """Select the authored eighty slot special dl TV index."""
    # nr_matlab/test/genLP_POC2.m:787-789
    if frame == 2 and slot == 17:
        tmpTvIdx = cell_idx + dlTvIdx1[1](5) - 1
    elif frame == 4 and slot == 17:
        tmpTvIdx = cell_idx + dlTvIdx1[1](5) - 1 + nTvCell
    return tmpTvIdx


def _poc2_eighty_slot_ul_tv_index(
    patternType, cell_idx, ulTvIdx, i, nTvCell, frame, slot
):
    """Select the authored eighty slot ul TV index."""
    # nr_matlab/test/genLP_POC2.m:804-810
    if patternType != "80slots_35367576_1UEG":
        tmpTvIdx = cell_idx + ulTvIdx - 1 + dot(i - 1, nTvCell)
    elif (frame == 2 or frame == 4) and slot == 16:
        tmpTvIdx = cell_idx + ulTvIdx[1](2) - 1
    else:
        tmpTvIdx = cell_idx + ulTvIdx[1](1) - 1 + dot(i - 1, nTvCell)
    return tmpTvIdx


def _poc2_eighty_slot_even_sfn_dl_tv_index(slot, cell_idx, dlTvIdx1, nTvCell):
    """Select the authored eighty slot even sfn dl TV index."""
    # nr_matlab/test/genLP_POC2.m:728-734
    if ismember(slot, concat([1])):
        tmpTvIdx = cell_idx + dlTvIdx1[1](1) - 1
    elif ismember(slot, concat([2])):
        tmpTvIdx = cell_idx + dlTvIdx1[1](1) - 1 + nTvCell
    elif ismember(slot, concat([3])):
        tmpTvIdx = cell_idx + dlTvIdx1[1](1) - 1 + dot(nTvCell, 2)
    else:
        tmpTvIdx = cell_idx + dlTvIdx1[1](1) - 1 + dot(nTvCell, 3)
    return tmpTvIdx


def _poc2_eighty_slot_odd_sfn_dl_tv_index(slot, cell_idx, dlTvIdx1, frame, nTvCell):
    """Select the authored eighty slot odd sfn dl TV index."""
    # nr_matlab/test/genLP_POC2.m:749-753
    if ismember(slot, concat([1, 11, 17, 19])):
        tmpTvIdx = cell_idx + dlTvIdx1[1](frame) - 1
    elif ismember(slot, concat([2, 12, 18, 20])):
        tmpTvIdx = cell_idx + dlTvIdx1[1](frame) - 1 + nTvCell
    else:
        tmpTvIdx = cell_idx + dlTvIdx1[1](frame) - 1 + dot(nTvCell, 2)
    return tmpTvIdx


def _poc2_eighty_slot_repeated_dl_tv_index(slot, cell_idx, dlTvIdx1, frame, nTvCell):
    """Select the authored eighty slot repeated dl TV index."""
    # nr_matlab/test/genLP_POC2.m:767-769
    if ismember(slot, concat([1, 2, 11, 12, 17, 18, 19, 20])):
        tmpTvIdx = cell_idx + dlTvIdx1[1](frame) - 1
    else:
        tmpTvIdx = cell_idx + dlTvIdx1[1](frame) - 1 + nTvCell
    return tmpTvIdx


def _poc2_seven_beam_ul_tv_index(patternType, cell_idx_in_b, ulTvIdx, b, i, nTvCell):
    """Select the authored seven beam ul TV index."""
    # nr_matlab/test/genLP_POC2.m:1014-1016
    if patternType == "7beams_puschOnlyU":
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1
    else:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1 + dot(i - 1, nTvCell(b))
    return tmpTvIdx


def _poc2_seven_beam_frame_one_dl_tv_index(slot, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored seven beam frame one dl TV index."""
    # nr_matlab/test/genLP_POC2.m:838-862
    if 0 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1
    elif 1 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 2 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif 3 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif ismember(slot - 1, [6, 7]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 4)
    elif 9 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 5)
    elif 11 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 6)
    elif 17 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 7)
    elif 8 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 8)
    elif 10 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 9)
    elif 16 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 10)
    elif 13 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 19)
    else:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 11)
    return tmpTvIdx


def _poc2_seven_beam_frame_two_dl_tv_index(slot, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored seven beam frame two dl TV index."""
    # nr_matlab/test/genLP_POC2.m:889-903
    if ismember(slot - 1, [3, 13]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 19)
    elif 6 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 12)
    elif 8 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 13)
    elif 10 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 14)
    elif 7 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 15)
    elif 9 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 16)
    elif 11 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 17)
    else:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 11)
    return tmpTvIdx


def _poc2_seven_beam_frame_three_dl_tv_index(
    slot, cell_idx_in_b, dlTvIdx1, b, nTvCell, cell_idx
):
    """Select the authored seven beam frame three dl TV index."""
    # nr_matlab/test/genLP_POC2.m:931-951
    if 0 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1
    elif 1 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 2 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif 3 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif 6 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 18)
    elif 7 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 4)
    elif ismember(slot - 1, [8, 9]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 5)
    elif ismember(slot - 1, [10, 11]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 6)
    elif 13 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 19)
    elif ismember(slot - 1, [16, 17]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 7)
    else:
        tmpTvIdx = cell_idx + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 11)
    return tmpTvIdx


def _poc2_seven_beam_frame_four_dl_tv_index(slot, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored seven beam frame four dl TV index."""
    # nr_matlab/test/genLP_POC2.m:978-986
    if ismember(slot - 1, [3, 13]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 19)
    elif ismember(slot - 1, [6, 7]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 15)
    elif ismember(slot - 1, [8, 9]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 16)
    elif ismember(slot - 1, [10, 11]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 17)
    else:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 11)
    return tmpTvIdx


def _poc2_nrsim_frame_one_dl_tv_index(slot, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored nrsim frame one dl TV index."""
    # nr_matlab/test/genLP_POC2.m:1044-1061
    if 0 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1
    elif ismember(slot - 1, [1, 2]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 3 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [6, 7, 8, 9, 10]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif ismember(slot - 1, [11, 12]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 13 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [16, 17, 18, 19]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_nrsim_ul_tv_index(slot, cell_idx_in_b, ulTvIdx, b, nTvCell):
    """Select the authored nrsim ul TV index."""
    # nr_matlab/test/genLP_POC2.m:1138-1144; 1168-1174
    if 4 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1 + dot(nTvCell(b), 1)
    elif 5 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1 + dot(nTvCell(b), 2)
    elif 14 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1 + dot(nTvCell(b), 4)
    elif 15 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1 + dot(nTvCell(b), 5)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_nrsim_frame_two_dl_tv_index(slot, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored nrsim frame two dl TV index."""
    # nr_matlab/test/genLP_POC2.m:1087-1106
    if 0 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 4)
    elif 1 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 5)
    elif 2 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 3 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [6, 7, 8, 9, 10]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif ismember(slot - 1, [11, 12]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 13 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [16, 17, 18, 19]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_nrsim_624_frame_one_dl_tv_index(slot, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored nrsim 624 frame one dl TV index."""
    # nr_matlab/test/genLP_POC2.m:1207-1226
    if 0 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1
    elif 1 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 2 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif 3 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif ismember(slot - 1, [6, 7, 8, 9, 10]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 4)
    elif ismember(slot - 1, [11, 12]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 5)
    elif 13 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif ismember(slot - 1, [16, 17, 18, 19]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 4)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_four_slot_ul_tv_index(slot, cell_idx_in_b, ulTvIdx, b, nTvCell):
    """Select the authored four slot ul TV index."""
    # nr_matlab/test/genLP_POC2.m:1313-1319; 1343-1349; 2000-2011; 2070-2080
    if 4 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1
    elif 5 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1 + dot(nTvCell(b), 1)
    elif 14 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1 + dot(nTvCell(b), 2)
    elif 15 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1 + dot(nTvCell(b), 3)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_nrsim_624_frame_two_dl_tv_index(slot, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored nrsim 624 frame two dl TV index."""
    # nr_matlab/test/genLP_POC2.m:1252-1281
    if 0 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 6)
    elif 1 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 7)
    elif 2 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 5)
    elif 3 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif ismember(slot - 1, [6, 7, 8, 9]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 4)
    elif 10 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 8)
    elif 11 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 9)
    elif 12 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 5)
    elif 13 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif 16 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 10)
    elif 17 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 11)
    elif 18 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 12)
    elif 19 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 13)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_nrsim_four_frame_even_sfn_dl_tv_index(
    slot, cell_idx_in_b, dlTvIdx1, b, nTvCell
):
    """Select the authored nrsim four frame even sfn dl TV index."""
    # nr_matlab/test/genLP_POC2.m:1382-1401; 1472-1491; 1681-1700; 1771-1790
    if 0 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1
    elif ismember(slot - 1, [1, 2]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 3 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [6, 7, 8, 9]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif 10 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 4)
    elif ismember(slot - 1, [11, 12]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 13 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [16, 17, 18, 19]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_nrsim_four_frame_ul_tv_index(slot, cell_idx_in_b, ulTvIdx, b, nTvCell):
    """Select the authored nrsim four frame ul TV index."""
    # nr_matlab/test/genLP_POC2.m:1568-1579; 1594-1605; 1620-1631; 1646-1657; 1867-1878; 1893-1904; 1919-1930; 1945-1956
    if 4 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1
    elif 5 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1 + dot(nTvCell(b), 1)
    elif 14 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1 + dot(nTvCell(b), 3)
    elif 15 == slot - 1:
        tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1 + dot(nTvCell(b), 4)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_nrsim_638_frame_two_dl_tv_index(slot, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored nrsim 638 frame two dl TV index."""
    # nr_matlab/test/genLP_POC2.m:1427-1446
    if 0 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 5)
    elif 1 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 6)
    elif 2 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 3 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [6, 7, 8, 9, 10]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif ismember(slot - 1, [11, 12]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 13 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [16, 17, 18, 19]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_nrsim_638_frame_four_dl_tv_index(slot, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored nrsim 638 frame four dl TV index."""
    # nr_matlab/test/genLP_POC2.m:1517-1536
    if 0 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 7)
    elif 1 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 8)
    elif 2 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 3 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [6, 7, 8, 9, 10]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif ismember(slot - 1, [11, 12]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 13 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [16, 17, 18, 19]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_nrsim_640_frame_two_dl_tv_index(slot, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored nrsim 640 frame two dl TV index."""
    # nr_matlab/test/genLP_POC2.m:1726-1745
    if 0 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 5)
    elif 1 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 6)
    elif 2 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 3 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 7)
    elif ismember(slot - 1, [6, 7, 8, 9, 10]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif ismember(slot - 1, [11, 12]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 13 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [16, 17, 18, 19]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_nrsim_640_frame_four_dl_tv_index(slot, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored nrsim 640 frame four dl TV index."""
    # nr_matlab/test/genLP_POC2.m:1816-1835
    if 0 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 8)
    elif 1 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 9)
    elif 2 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 3 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [6, 7, 8, 9, 10]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    elif ismember(slot - 1, [11, 12]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 1)
    elif 13 == slot - 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 2)
    elif ismember(slot - 1, [16, 17, 18, 19]):
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(nTvCell(b), 3)
    else:
        error("Invalid slot index.")
    return tmpTvIdx


def _poc2_all_channel_103_dl_tv_index(frame, cell_idx_in_b, dlTvIdx1, b, nTvCell):
    """Select the authored all channel 103 dl TV index."""
    # nr_matlab/test/genLP_POC2.m:2038-2040
    if frame == 1:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1
    else:
        tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + nTvCell(b)
    return tmpTvIdx


def _populate_poc2_legacy_uplink(UL_slots, nTvCell, ulTvIdx, UL_TV) -> None:
    """Populate legacy uplink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:641-647
    for slot_idx in arange(1, length(UL_slots)).reshape(-1):
        slot = UL_slots(slot_idx)
        for cell_idx in arange(1, nTvCell).reshape(-1):
            tmpTvIdx = cell_idx - 1 + ulTvIdx + dot(slot_idx - 1, nTvCell)
            if tmpTvIdx < 1000:
                UL_TV[slot, cell_idx] = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx)
            else:
                UL_TV[slot, cell_idx] = sprintf(
                    "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )


def _populate_poc2_eighty_slot_even_sfn_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame
) -> None:
    """Populate eighty slot even sfn downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:725-740
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        for cell_idx in arange(1, nCell).reshape(-1):
            tmpTvIdx = _poc2_eighty_slot_even_sfn_dl_tv_index(slot=slot, cell_idx=cell_idx, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell)
            if tmpTvIdx < 1000:
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
            else:
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )


def _populate_poc2_eighty_slot_odd_sfn_downlink(
    DL_slots, nCell, dlTvIdx1, frame, nTvCell, DL_TV
) -> None:
    """Populate eighty slot odd sfn downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:746-758
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        for cell_idx in arange(1, nCell).reshape(-1):
            tmpTvIdx = _poc2_eighty_slot_odd_sfn_dl_tv_index(slot=slot, cell_idx=cell_idx, dlTvIdx1=dlTvIdx1, frame=frame, nTvCell=nTvCell)
            if tmpTvIdx < 1000:
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
            else:
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )


def _populate_poc2_eighty_slot_repeated_downlink(
    DL_slots, nCell, dlTvIdx1, frame, nTvCell, DL_TV
) -> None:
    """Populate eighty slot repeated downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:764-774
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        for cell_idx in arange(1, nCell).reshape(-1):
            tmpTvIdx = _poc2_eighty_slot_repeated_dl_tv_index(slot=slot, cell_idx=cell_idx, dlTvIdx1=dlTvIdx1, frame=frame, nTvCell=nTvCell)
            if tmpTvIdx < 1000:
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
            else:
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )


def _populate_poc2_eighty_slot_uplink(
    UL_slots, nCell, patternType, ulTvIdx, nTvCell, frame, UL_TV
) -> None:
    """Populate eighty slot uplink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:801-817
    for i in arange(1, length(UL_slots)).reshape(-1):
        slot = UL_slots(i)
        for cell_idx in arange(1, nCell).reshape(-1):
            tmpTvIdx = _poc2_eighty_slot_ul_tv_index(patternType=patternType, cell_idx=cell_idx, ulTvIdx=ulTvIdx, i=i, nTvCell=nTvCell, frame=frame, slot=slot)
            if tmpTvIdx < 1000:
                UL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
            else:
                UL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )


def _populate_poc2_seven_beam_frame_one_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, patternType, sTvIdx
) -> None:
    """Populate seven beam frame one downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:831-876
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_seven_beam_frame_one_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if patternType == "7beams_sslot" or patternType == "64TR":
                    if ismember(slot - 1, concat([3, 13])):
                        tmpSpeTvIdx = cell_idx_in_b + sTvIdx - 1
                        tmp_ulTv_str = sprintf(
                            "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                        )
                        DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                            [
                                DL_TV[slot + dot(frame - 1, 20), cell_idx],
                                cellarray([tmp_ulTv_str]),
                            ]
                        )
                cell_idx = cell_idx + 1


def _populate_poc2_seven_beam_frame_two_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, patternType, sTvIdx
) -> None:
    """Populate seven beam frame two downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:882-916
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_seven_beam_frame_two_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if patternType == "7beams_sslot" or patternType == "64TR":
                    if ismember(slot - 1, concat([3, 13])):
                        tmpSpeTvIdx = cell_idx_in_b + sTvIdx - 1
                        tmp_ulTv_str = sprintf(
                            "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                        )
                        DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                            [
                                DL_TV[slot + dot(frame - 1, 20), cell_idx],
                                cellarray([tmp_ulTv_str]),
                            ]
                        )
                cell_idx = cell_idx + 1


def _populate_poc2_seven_beam_frame_three_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, patternType, sTvIdx
) -> None:
    """Populate seven beam frame three downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:924-964
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_seven_beam_frame_three_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell, cell_idx=cell_idx)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if patternType == "7beams_sslot":
                    if ismember(slot - 1, concat([3, 13])):
                        tmpSpeTvIdx = cell_idx_in_b + sTvIdx - 1
                        tmp_ulTv_str = sprintf(
                            "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                        )
                        DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                            [
                                DL_TV[slot + dot(frame - 1, 20), cell_idx],
                                cellarray([tmp_ulTv_str]),
                            ]
                        )
                cell_idx = cell_idx + 1


def _populate_poc2_seven_beam_frame_four_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, patternType, sTvIdx
) -> None:
    """Populate seven beam frame four downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:971-999
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_seven_beam_frame_four_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if patternType == "7beams_sslot":
                    if ismember(slot - 1, concat([3, 13])):
                        tmpSpeTvIdx = cell_idx_in_b + sTvIdx - 1
                        tmp_ulTv_str = sprintf(
                            "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                        )
                        DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                            [
                                DL_TV[slot + dot(frame - 1, 20), cell_idx],
                                cellarray([tmp_ulTv_str]),
                            ]
                        )
                cell_idx = cell_idx + 1


def _populate_poc2_seven_beam_uplink(
    UL_slots, nCell, patternType, ulTvIdx, nTvCell, UL_TV, frame
) -> None:
    """Populate seven beam uplink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:1007-1024
    for i in arange(1, length(UL_slots)).reshape(-1):
        slot = UL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_seven_beam_ul_tv_index(patternType=patternType, cell_idx_in_b=cell_idx_in_b, ulTvIdx=ulTvIdx, b=b, i=i, nTvCell=nTvCell)
                if tmpTvIdx < 1000:
                    UL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                        "TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                    )
                else:
                    UL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                    )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_frame_one_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, sTvIdx
) -> None:
    """Populate nrsim frame one downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:1037-1074
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_nrsim_frame_one_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if ismember(slot - 1, 3) and sTvIdx(1) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(1) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                elif ismember(slot - 1, 13) and sTvIdx(2) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(2) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_frame_two_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, sTvIdx
) -> None:
    """Populate nrsim frame two downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:1080-1119
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_nrsim_frame_two_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if ismember(slot - 1, 3) and sTvIdx(3) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(3) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                elif ismember(slot - 1, 13) and sTvIdx(4) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(4) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_uplink_frame(
    UL_slots, nCell, ulTvIdx, nTvCell, patternType, UL_TV, frame
) -> None:
    """Populate the shared nrSim uplink mapping for either frame."""
    # nr_matlab/test/genLP_POC2.m:1131-1155; 1161-1185
    for i in arange(1, length(UL_slots)).reshape(-1):
        slot = UL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_nrsim_ul_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, ulTvIdx=ulTvIdx, b=b, nTvCell=nTvCell)
                if patternType == "64TR_nrSim_puschOnlyU":
                    tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1
                UL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_624_frame_one_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, sTvIdx
) -> None:
    """Populate nrsim 624 frame one downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:1200-1239
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_nrsim_624_frame_one_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if ismember(slot - 1, 3) and sTvIdx(1) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(1) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                elif ismember(slot - 1, 13) and sTvIdx(2) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(2) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_624_frame_two_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, sTvIdx
) -> None:
    """Populate nrsim 624 frame two downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:1245-1294
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_nrsim_624_frame_two_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if ismember(slot - 1, 3) and sTvIdx(3) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(3) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                elif ismember(slot - 1, 13) and sTvIdx(4) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(4) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_624_uplink_frame(
    UL_slots, nCell, ulTvIdx, nTvCell, patternType, UL_TV, frame
) -> None:
    """Populate the shared nrSim 624 uplink mapping for either frame."""
    # nr_matlab/test/genLP_POC2.m:1306-1330; 1336-1360
    for i in arange(1, length(UL_slots)).reshape(-1):
        slot = UL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_four_slot_ul_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, ulTvIdx=ulTvIdx, b=b, nTvCell=nTvCell)
                if patternType == "64TR_nrSim_624_puschOnlyU":
                    tmpTvIdx = cell_idx_in_b + ulTvIdx(b) - 1
                UL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_638_frame_one_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, sTvIdx
) -> None:
    """Populate nrsim 638 frame one downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:1375-1414; 1465-1504; 1674-1713; 1764-1803
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_nrsim_four_frame_even_sfn_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if ismember(slot - 1, 3) and sTvIdx(1) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(1) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                elif ismember(slot - 1, 13) and sTvIdx(2) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(2) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_638_frame_two_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, sTvIdx
) -> None:
    """Populate nrsim 638 frame two downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:1420-1459
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_nrsim_638_frame_two_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if ismember(slot - 1, 3) and sTvIdx(3) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(3) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                elif ismember(slot - 1, 13) and sTvIdx(4) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(4) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_638_frame_four_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, sTvIdx
) -> None:
    """Populate nrsim 638 frame four downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:1510-1549
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_nrsim_638_frame_four_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if ismember(slot - 1, 3) and sTvIdx(3) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(3) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                elif ismember(slot - 1, 13) and sTvIdx(4) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(4) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_four_frame_uplink(
    UL_slots, nCell, ulTvIdx, nTvCell, UL_TV, frame
) -> None:
    """Populate the shared nrSim 638/640 uplink mapping for any of their four frames."""
    # nr_matlab/test/genLP_POC2.m:1561-1581; 1587-1607; 1613-1633; 1639-1659; 1860-1880; 1886-1906; 1912-1932; 1938-1958
    for i in arange(1, length(UL_slots)).reshape(-1):
        slot = UL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_nrsim_four_frame_ul_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, ulTvIdx=ulTvIdx, b=b, nTvCell=nTvCell)
                UL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_640_frame_two_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, sTvIdx
) -> None:
    """Populate nrsim 640 frame two downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:1719-1758
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_nrsim_640_frame_two_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if ismember(slot - 1, 3) and sTvIdx(3) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(3) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                elif ismember(slot - 1, 13) and sTvIdx(4) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(4) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                cell_idx = cell_idx + 1


def _populate_poc2_nrsim_640_frame_four_downlink(
    DL_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame, sTvIdx
) -> None:
    """Populate nrsim 640 frame four downlink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:1809-1848
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_nrsim_640_frame_four_dl_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                if ismember(slot - 1, 3) and sTvIdx(3) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(3) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                elif ismember(slot - 1, 13) and sTvIdx(4) > 0:
                    tmpSpeTvIdx = cell_idx_in_b + sTvIdx(4) - 1
                    tmp_ulTv_str = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpSpeTvIdx
                    )
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = concat(
                        [
                            DL_TV[slot + dot(frame - 1, 20), cell_idx],
                            cellarray([tmp_ulTv_str]),
                        ]
                    )
                cell_idx = cell_idx + 1


def _populate_poc2_all_channel_103_downlink_data(
    D_slots, nCell, frame, dlTvIdx1, nTvCell, DL_TV
) -> None:
    """Populate all channel 103 downlink data slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:2032-2043
    for i in arange(1, length(D_slots)).reshape(-1):
        slot = D_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_all_channel_103_dl_tv_index(frame=frame, cell_idx_in_b=cell_idx_in_b, dlTvIdx1=dlTvIdx1, b=b, nTvCell=nTvCell)
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                cell_idx = cell_idx + 1


def _populate_poc2_all_channel_103_downlink_special(
    S_slots, nCell, dlTvIdx1, nTvCell, DL_TV, frame
) -> None:
    """Populate all channel 103 downlink special slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:2048-2055
    for i in arange(1, length(S_slots)).reshape(-1):
        slot = S_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1 + dot(2, nTvCell(b))
                DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                cell_idx = cell_idx + 1


def _populate_poc2_all_channel_103_uplink(
    UL_slots, nCell, ulTvIdx, nTvCell, UL_TV, frame
) -> None:
    """Populate all channel 103 uplink slots in the authored order."""
    # nr_matlab/test/genLP_POC2.m:1993-2013; 2063-2081
    for i in arange(1, length(UL_slots)).reshape(-1):
        slot = UL_slots(i)
        cell_idx = 1
        bandwidth_num = length(nCell)
        for b in arange(1, bandwidth_num).reshape(-1):
            for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                tmpTvIdx = _poc2_four_slot_ul_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, ulTvIdx=ulTvIdx, b=b, nTvCell=nTvCell)
                UL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                    "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
                cell_idx = cell_idx + 1


def _populate_poc2_legacy_tv_grid(
    nCell, dlTvIdx1, DL_TV, dlTvIdx2Delta, nTvCell, ulTvIdx, UL_TV
) -> None:
    """Populate the legacy tv grid using the authored slot order."""
    # nr_matlab/test/genLP_POC2.m:619-647
    for slot in arange(1, 10).reshape(-1):
        for cell_idx in arange(1, nCell).reshape(-1):
            tmpTvIdx = cell_idx - 1 + dlTvIdx1
            if tmpTvIdx < 1000:
                DL_TV[slot, cell_idx] = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx)
            else:
                DL_TV[slot, cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
    for slot in arange(11, 20).reshape(-1):
        for cell_idx in arange(1, nCell).reshape(-1):
            tmpTvIdx = cell_idx - 1 + dlTvIdx1 + dlTvIdx2Delta
            if tmpTvIdx < 1000:
                DL_TV[slot, cell_idx] = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx)
            else:
                DL_TV[slot, cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
    UL_slots = concat([5, 6, 15, 16])
    _populate_poc2_legacy_uplink(UL_slots=UL_slots, nTvCell=nTvCell, ulTvIdx=ulTvIdx, UL_TV=UL_TV)


def _populate_poc2_even_sfn_tv_grid(
    nCell, dlTvIdx1, nTvCell, DL_TV, ulTvIdx, UL_TV
) -> None:
    """Populate the even sfn tv grid using the authored slot order."""
    # nr_matlab/test/genLP_POC2.m:652-680
    DL_slots = concat([arange(1, 4), arange(7, 14), arange(17, 20)])
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        for cell_idx in arange(1, nCell).reshape(-1):
            if ismember(slot, concat([1])):
                tmpTvIdx = cell_idx + dlTvIdx1 - 1
            elif ismember(slot, concat([2])):
                tmpTvIdx = cell_idx + dlTvIdx1 - 1 + nTvCell
            elif ismember(slot, concat([3])):
                tmpTvIdx = cell_idx + dlTvIdx1 - 1 + dot(nTvCell, 2)
            else:
                tmpTvIdx = cell_idx + dlTvIdx1 - 1 + dot(nTvCell, 3)
            if tmpTvIdx < 1000:
                DL_TV[slot, cell_idx] = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx)
            else:
                DL_TV[slot, cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
    UL_slots = concat([5, 6, 15, 16])
    for i in arange(1, length(UL_slots)).reshape(-1):
        slot = UL_slots(i)
        for cell_idx in arange(1, nCell).reshape(-1):
            tmpTvIdx = cell_idx + ulTvIdx - 1 + dot(i - 1, nTvCell)
            if tmpTvIdx < 1000:
                UL_TV[slot, cell_idx] = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx)
            else:
                UL_TV[slot, cell_idx] = sprintf(
                    "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )


def _populate_poc2_odd_sfn_tv_grid(
    nCell, dlTvIdx1, nTvCell, DL_TV, ulTvIdx, UL_TV
) -> None:
    """Populate the odd sfn tv grid using the authored slot order."""
    # nr_matlab/test/genLP_POC2.m:685-711
    DL_slots = concat([arange(1, 4), arange(7, 14), arange(17, 20)])
    for i in arange(1, length(DL_slots)).reshape(-1):
        slot = DL_slots(i)
        for cell_idx in arange(1, nCell).reshape(-1):
            if ismember(slot, concat([1, 11, 17, 19])):
                tmpTvIdx = cell_idx + dlTvIdx1 - 1
            elif ismember(slot, concat([2, 12, 18, 20])):
                tmpTvIdx = cell_idx + dlTvIdx1 - 1 + nTvCell
            else:
                tmpTvIdx = cell_idx + dlTvIdx1 - 1 + dot(nTvCell, 2)
            if tmpTvIdx < 1000:
                DL_TV[slot, cell_idx] = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx)
            else:
                DL_TV[slot, cell_idx] = sprintf(
                    "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )
    UL_slots = concat([5, 6, 15, 16])
    for i in arange(1, length(UL_slots)).reshape(-1):
        slot = UL_slots(i)
        for cell_idx in arange(1, nCell).reshape(-1):
            tmpTvIdx = cell_idx + ulTvIdx - 1 + dot(i - 1, nTvCell)
            if tmpTvIdx < 1000:
                UL_TV[slot, cell_idx] = sprintf("TVnr_%04d_gNB_FAPI_s0.h5", tmpTvIdx)
            else:
                UL_TV[slot, cell_idx] = sprintf(
                    "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                )


def _populate_poc2_eighty_slot_tv_grid(
    nCell, dlTvIdx1, nTvCell, DL_TV, patternType, ulTvIdx, UL_TV, UL_TV_1
) -> None:
    """Populate the eighty slot tv grid using the authored slot order."""
    # nr_matlab/test/genLP_POC2.m:720-822
    DL_slots = concat([arange(1, 4), arange(7, 14), arange(17, 20)])
    UL_slots = concat([5, 6, 15, 16])
    for frame in arange(1, 4).reshape(-1):
        if frame == 1 or frame == 3:
            _populate_poc2_eighty_slot_even_sfn_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame)
        elif (
            frame == 2
            and patternType != "80slots_sf24"
            or (frame == 4 and patternType == "80slots_sf24")
        ):
            _populate_poc2_eighty_slot_odd_sfn_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, frame=frame, nTvCell=nTvCell, DL_TV=DL_TV)
        else:
            _populate_poc2_eighty_slot_repeated_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, frame=frame, nTvCell=nTvCell, DL_TV=DL_TV)
        if (
            patternType == "80slots_3676_1UEG" or patternType == "80slots_35367576_1UEG"
        ) and (frame == 2 or frame == 4):
            _populate_poc2_eighty_slot_special_downlink(nCell=nCell, frame=frame, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV)
        _populate_poc2_eighty_slot_uplink(UL_slots=UL_slots, nCell=nCell, patternType=patternType, ulTvIdx=ulTvIdx, nTvCell=nTvCell, frame=frame, UL_TV=UL_TV)
    UL_TV_1[arange(1, sum(nCell))] = deal(UL_TV[6, arange(1, sum(nCell))])


def _populate_poc2_seven_beam_tv_grid(
    nCell, dlTvIdx1, nTvCell, DL_TV, patternType, sTvIdx, ulTvIdx, UL_TV, UL_TV_1
) -> None:
    """Populate the seven beam tv grid using the authored slot order."""
    # nr_matlab/test/genLP_POC2.m:825-1029
    DL_slots = concat([arange(1, 4), arange(7, 14), arange(17, 20)])
    UL_slots = concat([5, 6, 15, 16])
    for frame in arange(1, 4).reshape(-1):
        if 1 == frame:
            _populate_poc2_seven_beam_frame_one_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, patternType=patternType, sTvIdx=sTvIdx)
        elif 2 == frame:
            _populate_poc2_seven_beam_frame_two_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, patternType=patternType, sTvIdx=sTvIdx)
        elif 3 == frame:
            _populate_poc2_seven_beam_frame_three_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, patternType=patternType, sTvIdx=sTvIdx)
        elif 4 == frame:
            _populate_poc2_seven_beam_frame_four_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, patternType=patternType, sTvIdx=sTvIdx)
        _populate_poc2_seven_beam_uplink(UL_slots=UL_slots, nCell=nCell, patternType=patternType, ulTvIdx=ulTvIdx, nTvCell=nTvCell, UL_TV=UL_TV, frame=frame)
    UL_TV_1[arange(1, sum(nCell))] = deal(UL_TV[6, arange(1, sum(nCell))])


def _populate_poc2_nrsim_tv_grid(
    nCell, dlTvIdx1, nTvCell, DL_TV, sTvIdx, ulTvIdx, patternType, UL_TV, UL_TV_1
) -> None:
    """Populate the nrsim tv grid using the authored slot order."""
    # nr_matlab/test/genLP_POC2.m:1031-1192
    DL_slots = concat([arange(1, 4), arange(7, 14), arange(17, 20)])
    UL_slots = concat([5, 6, 15, 16])
    for frame in arange(1, 2).reshape(-1):
        if 1 == frame:
            _populate_poc2_nrsim_frame_one_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
        elif 2 == frame:
            _populate_poc2_nrsim_frame_two_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
    for frame in arange(1, 2).reshape(-1):
        _populate_poc2_nrsim_uplink_frame(UL_slots, nCell, ulTvIdx, nTvCell, patternType, UL_TV, frame)
    UL_TV_1[arange(1, sum(nCell))] = deal(UL_TV[6, arange(1, sum(nCell))])


def _populate_poc2_nrsim_624_tv_grid(
    nCell, dlTvIdx1, nTvCell, DL_TV, sTvIdx, ulTvIdx, patternType, UL_TV, UL_TV_1
) -> None:
    """Populate the nrsim 624 tv grid using the authored slot order."""
    # nr_matlab/test/genLP_POC2.m:1194-1367
    DL_slots = concat([arange(1, 4), arange(7, 14), arange(17, 20)])
    UL_slots = concat([5, 6, 15, 16])
    for frame in arange(1, 2).reshape(-1):
        if 1 == frame:
            _populate_poc2_nrsim_624_frame_one_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
        elif 2 == frame:
            _populate_poc2_nrsim_624_frame_two_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
    for frame in arange(1, 2).reshape(-1):
        _populate_poc2_nrsim_624_uplink_frame(UL_slots, nCell, ulTvIdx, nTvCell, patternType, UL_TV, frame)
    UL_TV_1[arange(1, sum(nCell))] = deal(UL_TV[6, arange(1, sum(nCell))])


def _populate_poc2_nrsim_638_tv_grid(
    nCell, dlTvIdx1, nTvCell, DL_TV, sTvIdx, ulTvIdx, UL_TV, UL_TV_1
) -> None:
    """Populate the nrsim 638 tv grid using the authored slot order."""
    # nr_matlab/test/genLP_POC2.m:1369-1666
    DL_slots = concat([arange(1, 4), arange(7, 14), arange(17, 20)])
    UL_slots = concat([5, 6, 15, 16])
    for frame in arange(1, 4).reshape(-1):
        if 1 == frame:
            _populate_poc2_nrsim_638_frame_one_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
        elif 2 == frame:
            _populate_poc2_nrsim_638_frame_two_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
        elif 3 == frame:
            _populate_poc2_nrsim_638_frame_one_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
        elif 4 == frame:
            _populate_poc2_nrsim_638_frame_four_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
    for frame in arange(1, 4).reshape(-1):
        _populate_poc2_nrsim_four_frame_uplink(UL_slots, nCell, ulTvIdx, nTvCell, UL_TV, frame)
    UL_TV_1[arange(1, sum(nCell))] = deal(UL_TV[6, arange(1, sum(nCell))])


def _populate_poc2_nrsim_640_tv_grid(
    nCell, dlTvIdx1, nTvCell, DL_TV, sTvIdx, ulTvIdx, UL_TV, UL_TV_1
) -> None:
    """Populate the nrsim 640 tv grid using the authored slot order."""
    # nr_matlab/test/genLP_POC2.m:1668-1965
    DL_slots = concat([arange(1, 4), arange(7, 14), arange(17, 20)])
    UL_slots = concat([5, 6, 15, 16])
    for frame in arange(1, 4).reshape(-1):
        if 1 == frame:
            _populate_poc2_nrsim_638_frame_one_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
        elif 2 == frame:
            _populate_poc2_nrsim_640_frame_two_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
        elif 3 == frame:
            _populate_poc2_nrsim_638_frame_one_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
        elif 4 == frame:
            _populate_poc2_nrsim_640_frame_four_downlink(DL_slots=DL_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame, sTvIdx=sTvIdx)
    for frame in arange(1, 4).reshape(-1):
        _populate_poc2_nrsim_four_frame_uplink(UL_slots, nCell, ulTvIdx, nTvCell, UL_TV, frame)
    UL_TV_1[arange(1, sum(nCell))] = deal(UL_TV[6, arange(1, sum(nCell))])


def _populate_poc2_pusch_prach_tv_grid(
    nCell, dlTvIdx1, DL_TV, ulTvIdx, nTvCell, UL_TV, UL_TV_1
) -> None:
    """Populate the pusch prach tv grid using the authored slot order."""
    # nr_matlab/test/genLP_POC2.m:1970-2018
    DL_slots = concat([arange(1, 3), arange(7, 13), arange(17, 20)])
    UL_slots = concat([5, 6, 15, 16])
    for frame in arange(1, 2).reshape(-1):
        for i in arange(1, length(DL_slots)).reshape(-1):
            slot = DL_slots(i)
            cell_idx = 1
            bandwidth_num = length(nCell)
            for b in arange(1, bandwidth_num).reshape(-1):
                for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                    tmpTvIdx = cell_idx_in_b + dlTvIdx1[b](1) - 1
                    DL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                        "TVnr_DLMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                    )
                    cell_idx = cell_idx + 1
    for frame in arange(1, 2).reshape(-1):
        for i in arange(1, length(UL_slots)).reshape(-1):
            slot = UL_slots(i)
            cell_idx = 1
            bandwidth_num = length(nCell)
            for b in arange(1, bandwidth_num).reshape(-1):
                for cell_idx_in_b in arange(1, nCell(b)).reshape(-1):
                    tmpTvIdx = _poc2_four_slot_ul_tv_index(slot=slot, cell_idx_in_b=cell_idx_in_b, ulTvIdx=ulTvIdx, b=b, nTvCell=nTvCell)
                    UL_TV[slot + dot(frame - 1, 20), cell_idx] = sprintf(
                        "TVnr_ULMIX_%04d_gNB_FAPI_s0.h5", tmpTvIdx
                    )
                    cell_idx = cell_idx + 1
    UL_TV_1[arange(1, sum(nCell))] = deal(UL_TV[6, arange(1, sum(nCell))])


def _populate_poc2_all_channel_103_tv_grid(
    nCell, dlTvIdx1, nTvCell, DL_TV, ulTvIdx, UL_TV, UL_TV_1
) -> None:
    """Populate the all channel 103 tv grid using the authored slot order."""
    # nr_matlab/test/genLP_POC2.m:2026-2086
    D_slots = concat([arange(1, 3), arange(7, 13), arange(17, 20)])
    S_slots = concat([4, 14])
    UL_slots = concat([5, 6, 15, 16])
    for frame in arange(1, 2).reshape(-1):
        _populate_poc2_all_channel_103_downlink_data(D_slots=D_slots, nCell=nCell, frame=frame, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV)
        _populate_poc2_all_channel_103_downlink_special(S_slots=S_slots, nCell=nCell, dlTvIdx1=dlTvIdx1, nTvCell=nTvCell, DL_TV=DL_TV, frame=frame)
    for frame in arange(1, 2).reshape(-1):
        _populate_poc2_all_channel_103_uplink(UL_slots=UL_slots, nCell=nCell, ulTvIdx=ulTvIdx, nTvCell=nTvCell, UL_TV=UL_TV, frame=frame)
    UL_TV_1[arange(1, sum(nCell))] = deal(UL_TV[6, arange(1, sum(nCell))])


@function
def gen_launch_pattern_POC2(
    patternNum: _Any = None,
    nCell: _Any = None,
    nTvCell: _Any = None,
    patternType: _Any = None,
    dlTvIdx1: _Any = None,
    dlTvIdx2Delta: _Any = None,
    ulTvIdx: _Any = None,
    sTvIdx: _Any = None,
    bfwTvDlIdx: _Any = None,
    bfwTvUlIdx: _Any = None,
    bfw_srs_bind_cfg: _Any = None,
    channels: _Any = None,
    override_cfg: _Any = None,
    *args: _Any,
    **kwargs: _Any,
) -> None:
    """Write the launch-pattern YAML for one configured POC2 case.

    Args:
        patternNum: Numeric pattern identifier used in the output name.
        nCell: Cell counts for the configured groups.
        nTvCell: Number of test-vector cells in each group.
        patternType: Authored frame and channel-layout selector.
        dlTvIdx1: Downlink test-vector indices for the first slot family.
        dlTvIdx2Delta: Index offset for the second downlink slot family.
        ulTvIdx: Uplink test-vector indices.
        sTvIdx: Special-slot test-vector indices.
        bfwTvDlIdx: Downlink beamforming test-vector indices.
        bfwTvUlIdx: Uplink beamforming test-vector indices.
        bfw_srs_bind_cfg: Per-cell SRS and beamforming bindings.
        channels: Channel labels for each slot.
        override_cfg: Case-specific launch-pattern overrides.
        *args: Additional positional arguments retained by the MATLAB adapter.
        **kwargs: ``tv_dir`` optionally selects the output directory.

    Returns:
        None. The generated launch pattern is written to its YAML file.

    Raises:
        RuntimeError: If the authored slot or pattern configuration is invalid.
        OSError: If the output directory or YAML file cannot be written.
    """

    if "tv_dir" in kwargs:
        set_launch_output_dir(kwargs.pop("tv_dir"))
    if not isinstance(nCell, matlabarray):
        nCell = matlabarray([nCell])

    nSlot = length(channels)
    # nr_matlab/test/genLP_POC2.m:609
    DL_TV = cell(nSlot, sum(nCell))
    # nr_matlab/test/genLP_POC2.m:611
    UL_TV = cell(nSlot, sum(nCell))
    # nr_matlab/test/genLP_POC2.m:612
    # MATLAB creates this cell array on the first comma-list assignment.
    UL_TV_1 = cell(1, sum(nCell))
    _populate_poc2_pattern_tv_grid(patternType=patternType, nCell=nCell, dlTvIdx1=dlTvIdx1, dlTvIdx2Delta=dlTvIdx2Delta, nTvCell=nTvCell, ulTvIdx=ulTvIdx, sTvIdx=sTvIdx, DL_TV=DL_TV, UL_TV=UL_TV, UL_TV_1=UL_TV_1)
    # nr_matlab/test/genLP_POC2.m:2086

    if patternType == "4TR_allChan_fdd20_107":
        _populate_poc2_fdd_tv_grid(nCell=nCell, nTvCell=nTvCell, dlTvIdx1=dlTvIdx1, ulTvIdx=ulTvIdx, DL_TV=DL_TV, UL_TV=UL_TV, UL_TV_1=UL_TV_1)

    # append BFW TV

    if patternType == "64TR":
        _append_poc2_64tr_beamforming_tvs(nCell=nCell, nSlot=nSlot, bfwTvDlIdx=bfwTvDlIdx, DL_TV=DL_TV, UL_TV=UL_TV, bfwTvUlIdx=bfwTvUlIdx)
    # nr_matlab/test/genLP_POC2.m:2137

    # bind BFW and SRS based on bfw_srs_bind_cfg
    if (
        patternType == "64TR_nrSim"
        or patternType == "64TR_nrSim_puschOnlyU"
        or patternType == "64TR_nrSim_624"
        or patternType == "64TR_nrSim_624_puschOnlyU"
        or patternType == "64TR_nrSim_638"
        or patternType == "64TR_nrSim_640"
    ) and logical_not(isempty(bfw_srs_bind_cfg)):
        _bind_poc2_srs_beamforming_tvs(bfw_srs_bind_cfg=bfw_srs_bind_cfg, nCell=nCell, DL_TV=DL_TV, UL_TV=UL_TV, channels=channels)
    # nr_matlab/test/genLP_POC2.m:2217

    # Override TV config for negative test cases or reuse TVs
    # This section replaces specific TVs in designated slots/cells with custom override TVs
    if logical_not(isempty(override_cfg)):
        _apply_poc2_tv_overrides(override_cfg=override_cfg, nCell=nCell, UL_TV=UL_TV, patternNum=patternNum, DL_TV=DL_TV)

    LP = struct()
    # nr_matlab/test/genLP_POC2.m:2363
    bandwidth_num = length(nCell)
    # nr_matlab/test/genLP_POC2.m:2364
    cell_idx = 1
    # nr_matlab/test/genLP_POC2.m:2365
    for b in arange(1, bandwidth_num).reshape(-1):
        for idxCell in arange(1, nCell(b)).reshape(-1):
            DL_TV_1 = cellstr(DL_TV[1, cell_idx])
            # nr_matlab/test/genLP_POC2.m:2368
            LP.Cell_Configs[cell_idx] = DL_TV_1[1]
            # nr_matlab/test/genLP_POC2.m:2369
            cell_idx = cell_idx + 1
    # nr_matlab/test/genLP_POC2.m:2370

    if not isempty(UL_TV_1):
        LP.UL_Cell_Configs[arange(1, sum(nCell))] = deal(UL_TV_1[arange(1, sum(nCell))])
    # nr_matlab/test/genLP_POC2.m:2374

    # add static harq proc id config
    if ismember(
        patternNum,
        concat(
            [
                69,
                69.1,
                69.2,
                69.3,
                69.4,
                71,
                73,
                75,
                77,
                79,
                79.1,
                79.2,
                81.1,
                81.2,
                81.3,
                81.4,
                83.1,
                83.2,
                83.3,
                83.4,
                85,
                87,
                89,
                91,
                101,
                101.1,
                102,
                102.1,
                107,
                201,
            ]
        ),
    ):
        LP.config_static_harq_proc_id = copy(1.0)
    # nr_matlab/test/genLP_POC2.m:2379

    LP = init_launchPattern(LP, nSlot, sum(nCell))
    # nr_matlab/test/genLP_POC2.m:2382
    LP = gen_launchPattern(LP, sum(nCell), nSlot, DL_TV, UL_TV, channels, patternNum)
    # nr_matlab/test/genLP_POC2.m:2384
    LPfilename = sprintf("F08")
    # nr_matlab/test/genLP_POC2.m:2387
    for b in arange(1, length(nCell)).reshape(-1):
        LPfilename = sprintf(strcat(LPfilename, "_%dC"), nCell(b))
    # nr_matlab/test/genLP_POC2.m:2389

    LPfilename = sprintf(strcat(LPfilename, "_%02d"), floor(patternNum))
    # nr_matlab/test/genLP_POC2.m:2391
    if mod(dot(patternNum, 10), 10) != 0:
        sub_type = mod(dot(patternNum, 10), 10)
        # nr_matlab/test/genLP_POC2.m:2394
        LPfilename=sprintf(strcat(LPfilename,"%s"),chr(int(sub_type)+ord("a")-1))
    # nr_matlab/test/genLP_POC2.m:2395

    tvDirName = "GPU_test_input"
    # nr_matlab/test/genLP_POC2.m:2398
    status, msg = mkdir(tvDirName, nargout=2)
    # nr_matlab/test/genLP_POC2.m:2399
    TVname = sprintf("launch_pattern_%s", LPfilename)
    # nr_matlab/test/genLP_POC2.m:2401
    yamlFileName = concat([tvDirName, filesep, TVname, ".yaml"])
    # nr_matlab/test/genLP_POC2.m:2402
    WriteYaml(yamlFileName, LP)
    return


@function
def init_launchPattern(LP: _Any = None, nSlot: _Any = None, nCell: _Any = None, *args: _Any, **kwargs: _Any) -> _Any:
    """Initialize the supplied launch pattern's slot and cell schedule.

    Args:
        LP: Mutable MATLAB-compatible launch-pattern structure.
        nSlot: Number of schedule slots to initialize.
        nCell: Number of cells in each slot.
        *args: Additional positional arguments retained by the MATLAB adapter.
        **kwargs: Additional keyword arguments retained by the MATLAB adapter.

    Returns:
        The same structure with cell indices, slot indices, and empty channels.
    """

    for idxSlot in arange(1, nSlot).reshape(-1):
        for idxCell in arange(1, nCell).reshape(-1):
            LP.SCHED[idxSlot].config[idxCell].cell_index = copy(idxCell - 1)
            # nr_matlab/test/genLP_POC2.m:2412
            LP.SCHED[idxSlot].config[idxCell].channels = copy(cellarray([]))
            # nr_matlab/test/genLP_POC2.m:2413
            LP.SCHED[idxSlot].slot = copy(idxSlot - 1)
    # nr_matlab/test/genLP_POC2.m:2414

    return LP


@function
def gen_launchPattern(
    LP: _Any = None,
    nCell: _Any = None,
    nSlot: _Any = None,
    DL_TV: _Any = None,
    UL_TV: _Any = None,
    channels: _Any = None,
    patternNum: _Any = None,
    *args: _Any,
    **kwargs: _Any,
) -> _Any:
    """Populate the supplied launch pattern from downlink and uplink grids.

    Args:
        LP: Mutable MATLAB-compatible launch-pattern structure.
        nCell: Number of cells to populate.
        nSlot: Number of schedule slots to populate.
        DL_TV: Per-slot, per-cell downlink test-vector grid.
        UL_TV: Per-slot, per-cell uplink test-vector grid.
        channels: Channel labels associated with each slot.
        patternNum: Numeric selector for the authored slot-channel rules.
        *args: Additional positional arguments retained by the MATLAB adapter.
        **kwargs: Additional keyword arguments retained by the MATLAB adapter.

    Returns:
        The same structure with its slot channel and test-vector assignments.
    """

    for idxCell in arange(1, nCell).reshape(-1):
        for slot in arange(1, nSlot).reshape(-1):
            _set_poc2_slot_channels(patternNum=patternNum, LP=LP, DL_TV=DL_TV, UL_TV=UL_TV, channels=channels, slot=slot, idxCell=idxCell)
    # nr_matlab/test/genLP_POC2.m:2444

    return LP


__all__=[
    "genLP_POC2","gen_launch_pattern_POC2","init_launchPattern",
    "gen_launchPattern",
]
