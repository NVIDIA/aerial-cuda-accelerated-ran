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

"""Complete translation of ``genCfgTV_cuphycp.m``."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from aerial_lls.interop.matlab.payload import matlab_parfor_client_isolated
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.interop.matlab.yaml_io import WriteYaml
from aerial_lls.regression.launch_patterns.genCfgTV_perf_ss import (
    _normalize_pusch_yaml_shape,
)
from aerial_lls.regression.parallel_cases import (
    replay_output,
    run_case_calls,
    validate_workers,
)
from aerial_lls.regression.runsim_application import runSim
from aerial_lls.sim.configuration.initSysPar import initSysPar
from aerial_lls.sim.configuration.updateAlgFlag import updateAlgFlag

# fmt: off
_CASES = [
    ("F08_DS_01.1_126","dl",1,273,1,4,4,126,2,12,[0,0,1,0,0,0,0,0,0,0,0,0,0,0],4,1,27),
    ("F08_DS_01.1","dl",1,273,1,4,4,273,2,12,[0,0,1,0,0,0,0,0,0,0,0,0,0,0],4,1,27),
    ("F08_DS_01.2","dl",1,273,1,4,4,273,2,10,[0,0,1,0,0,0,0,0,0,0,0,0,0,0],4,1,27),
    ("F14_DS_01","dl",4,273,1,16,4,273,2,12,[0,0,1,1,0,0,0,0,0,0,0,0,0,0],4,1,27),
    ("F14_DS_33","dl",4,273,1,16,4,64,2,12,[0,0,1,1,0,0,0,0,0,0,0,0,0,0],4,1,24),
    ("F14_DS_34","dl",2,273,1,16,2,72,2,12,[0,0,1,1,0,0,0,0,0,0,0,0,0,0],2,1,13),
    ("F14_DS_35","dl",2,273,1,16,1,40,2,12,[0,0,1,1,0,0,0,0,0,0,0,0,0,0],1,1,7),
    ("F01_US_09.1","ul",1,106,0,4,2,104,0,14,[0,0,1,0,0,0,0,0,0,0,0,0,0,0],2,1,27),
    ("F08_US_01.1","ul",1,273,1,4,2,272,0,14,[0,0,1,0,0,0,0,0,0,0,0,0,0,0],2,1,27),
    ("F14_US_01","ul",2,273,1,16,4,273,0,12,[0,0,1,1,0,0,0,0,0,0,0,0,0,0],4,1,27),
    ("F14_US_33","ul",2,273,1,16,4,64,0,12,[0,0,1,1,0,0,0,0,0,0,0,0,0,0],4,1,24),
    ("F14_US_34","ul",2,273,1,16,2,72,0,12,[0,0,1,1,0,0,0,0,0,0,0,0,0,0],1,0,20),
    # Preserve MATLAB's rbSize=72 despite the F14-US-35 comment saying PRB40.
    ("F14_US_35","ul",1,273,1,16,1,72,0,12,[0,0,1,1,0,0,0,0,0,0,0,0,0,0],1,0,13),
]
# fmt: on


def _system(row):
    (
        name,
        direction,
        nue,
        grid,
        mu,
        gnb_ant,
        ue_ant,
        prb,
        start,
        n_sym,
        dmrs,
        layers,
        mcs_table,
        mcs_index,
    ) = row
    down = direction == "dl"
    alloc = struct(
        dl=int(down),
        ul=int(not down),
        ssb=0,
        pdcch=0,
        pdsch=nue if down else 0,
        csirs=0,
        prach=0,
        pucch=0,
        pusch=0 if down else nue,
        srs=0,
    )
    defaults = initSysPar()
    prototype = defaults.pdsch[0] if down else defaults.pusch[0]
    pdus = []
    for ue in range(nue):
        p = deepcopy(prototype)
        p.rbStart = 0
        p.rbSize = prb
        p.StartSymbolIndex = start
        p.NrOfSymbols = n_sym
        p.DmrsSymbPos = dmrs.copy()
        p.nrOfLayers = layers
        p.mcsTable = mcs_table
        p.mcsIndex = mcs_index
        p.idxUE = ue
        p.seed = ue
        if down:
            ports = [(ue * layers + x) % 8 for x in range(layers)]
            p.portIdx = ports[0] if len(ports) == 1 else ports
            p.SCID = (ue * 4) // 8
        else:
            if name != "F08_US_01.1":
                p.portIdx = [ue * layers + x for x in range(layers)]
            _normalize_pusch_yaml_shape(p)
        pdus.append(p)
    system = struct(
        testAlloc=alloc,
        carrier=struct(N_grid_size_mu=grid, mu=mu, Nant_gNB=gnb_ant, Nant_UE=ue_ant),
        SimCtrl=struct(N_UE=nue, genTV=struct(forceSlotIdxFlag=1, slotIdx=5)),
    )
    system["pdsch" if down else "pusch"] = pdus
    if not down:
        system.SimCtrl.alg = struct()
    if not down:
        system = updateAlgFlag(system)
    return system


def genCpTV(TcList=None):
    enabled = [True] * len(_CASES) if TcList is None else [bool(x) for x in TcList]
    errors = 0
    Path("GPU_test_input").mkdir(exist_ok=True)
    for use, row in zip(enabled, _CASES):
        if not use:
            continue
        name = row[0]
        system = _system(row)
        target = Path("GPU_test_input") / f"TVnr_CP_{name}.yaml"
        WriteYaml(target, system)
        errors += runSim(str(target), f"TVnr_CP_{name}")[0]
    return errors


@matlab_parfor_client_isolated
def genCfgTV_cuphycp(caseSet="full", *, workers=1):
    if caseSet not in ("full", "compact", "selected"):
        raise ValueError("caseSet is not supported...")
    validate_workers(workers)
    # MATLAB enables all thirteen flags in every caseSet branch; selected's
    # declared nTV=2 is retained even though the generator executes all 13.
    nTV = 2 if caseSet == "selected" else 13
    if workers == 1:
        return genCpTV([1] * len(_CASES)), nTV
    calls = [
        (
            "aerial_lls.regression.launch_patterns.genCfgTV_cuphycp",
            "genCpTV",
            ([int(row_index == case_index) for row_index in range(len(_CASES))],),
            {},
        )
        for case_index in range(len(_CASES))
    ]
    errors = 0
    for result, output in run_case_calls(calls, workers):
        replay_output(output)
        errors += int(result)
    return errors, nTV


__all__ = ["genCfgTV_cuphycp", "genCpTV"]
