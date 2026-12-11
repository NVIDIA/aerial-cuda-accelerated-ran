# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Runtime MATLAB-style configuration projection for BFW GenTV cases."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from aerial_lls.interop.matlab.structure import struct, to_plain
from aerial_lls.sim.configuration.initSysPar import initSysPar
from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view

from ..config_catalog import (
    DISABLED_RELEASE_10000,
    STATIC_TABLES,
    BfwCaseConfig,
    BfwGroupConfig,
)


def _project_bfw_yaml_group(
    config: BfwCaseConfig,
    base: Any,
    group: BfwGroupConfig,
    authored_groups: dict[int, Any],
    group_index: int,
) -> Any:
    """Project one authored UE group while retaining unused YAML layer cells."""
    value = deepcopy(base)
    value.startPrb = group.start_prb
    value.nPrb = group.prb_count
    value.nRxAnt = group.receive_antennas
    value.nRxAntSrs = group.receive_antennas
    value.nBfLayers = group.layer_count
    authored = (
        authored_groups[config.source_row.group_indices[group_index]]
        if config.source_row
        else None
    )
    # MATLAB Cfg retains unused authored layer cells; numerical layers are trimmed.
    value.ueIdxs = deepcopy(authored[5]) if authored else list(group.ue_indices)
    value.ueLayersIdxs = (
        deepcopy(authored[6]) if authored else list(group.ue_layer_indices)
    )
    value["lambda"] = (
        config.source_row.regularization if config.source_row else group.regularization
    )
    value.coefBufIdx = group.coefficient_buffer_index
    value.bfwUL = int(group.placement == "ul")
    value.prbGrpSize = (
        config.source_row.bfw_prg_size if config.source_row else group.prg_size
    )
    value.startPrbGrp = group.start_prb_group
    value.nPrbGrp = group.prb_group_count
    if group.rnti_by_ue_index is not None:
        value.rntiByUeIdx = list(group.rnti_by_ue_index)
    if group.source_srs_tv is not None:
        value.srsTv = (
            list(group.source_srs_tv)
            if isinstance(group.source_srs_tv, tuple)
            else group.source_srs_tv
        )
    if group.bfw_tv is not None:
        value.bfwTv = (
            list(group.bfw_tv) if isinstance(group.bfw_tv, tuple) else group.bfw_tv
        )
    if group.load_only:
        value.loadOnly = 1
    if group.target_snr_db is not None:
        value.snrDb = list(group.target_snr_db)
    value.prgSize = group.pdu_prg_size
    return value


def bfw_yaml_configuration(config: BfwCaseConfig) -> dict[str, Any]:
    """Project the authored BFW row to MATLAB's pre-simulator ``Cfg`` file."""

    case_id = config.case_id
    system = initSysPar(
        struct(dl=1, ul=0, bfw=len(config.groups)),
        rng_seed=config.rng_seed,
        rng_generator="threefry",
    )
    carrier = system.carrier
    control = system.SimCtrl
    carrier.N_grid_size_mu = config.carrier_resource_blocks
    carrier.N_ID_CELL = config.physical_cell_id
    carrier.Nant_gNB = config.gnb_antennas
    carrier.Nant_gNB_srs = config.gnb_srs_antennas
    carrier.N_FhPort_DL = config.downlink_fronthaul_ports
    carrier.N_FhPort_UL = config.uplink_fronthaul_ports
    carrier.numTxPort = config.downlink_fronthaul_ports
    control.relNum = 10000
    control.N_slot_run = 1
    control.N_UE = len(config.estimate_buffers)
    control.enable_dynamic_BF = 1
    control.BFPforCuphy = config.bfp_for_cuphy
    control.genTV.slotIdx = 0
    control.genTV.enable = 1
    control.genTV.genYamlCfg = 0
    prefix = "disabled_TVnr" if case_id in DISABLED_RELEASE_10000 else "TVnr"
    control.genTV.TVname = f"{prefix}_{case_id:04d}"
    control.bf.N_SRS_CHEST_BUFF = len(config.estimate_buffers)
    control.bf.N_UE_GRP = len(config.groups)
    system.Chan[0].SNR = -config.noise_energy_db

    system.srsChEstBuff = [
        struct(
            ueIdx=value.ue_index,
            startPrbGrp=value.start_prb_group,
            nPrbGrp=value.prb_group_count,
            nUeAnt=value.ue_antennas,
            nGnbAnt=value.gnb_antennas,
            gainDB=value.gain_db,
            prbGrpSize=value.prg_size,
            startValidPrg=value.start_valid_prg,
            nValidPrg=value.valid_prg_count,
        )
        for value in config.estimate_buffers
    ]
    base = system.bfw[0]
    system.bfw = []
    authored_groups = {int(row[0]): row for row in STATIC_TABLES["UE_GRPS_CFG"]}
    for group_index, group in enumerate(config.groups):
        value = _project_bfw_yaml_group(
            config=config,
            base=base,
            group=group,
            authored_groups=authored_groups,
            group_index=group_index,
        )
        system.bfw.append(value)

    view = syspar_yaml_view(system)
    # These fields are added dynamically to MATLAB's first BFW struct only.
    view.carrier.numTxPort = carrier.numTxPort
    default_fields = {
        "nUes",
        "RNTI",
        "pduIndex",
        "numOfUeAnt",
        "gnbAntIdxStart",
        "gnbAntIdxEnd",
        "ueAntIdx0",
        "ueAntIdx1",
        "ueAntIdx3",
        "ueAntIdx4",
        "rbStart",
        "rbSize",
        "numPRGs",
        "prgSize",
    }
    for index, value in enumerate(view.bfw):
        value.pop("lambda_", None)
        if index:
            for name in default_fields:
                value.pop(name, None)
        for name in ("ueIdxs", "ueLayersIdxs"):
            if isinstance(value.get(name), list) and len(value[name]) == 1:
                value[name] = value[name][0]
    return to_plain(view)


__all__ = ["bfw_yaml_configuration"]
