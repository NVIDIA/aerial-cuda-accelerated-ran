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

"""Line-by-line translation seed for ``nr_matlab/config/initSysPar.m``."""

from __future__ import annotations

from aerial_lls.common.table_loader import loadTable
from aerial_lls.interop.matlab.payload import MatlabRngStream
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.sim.configuration.cfgBfw import cfgBfw
from aerial_lls.sim.configuration.cfgCarrier import cfgCarrier
from aerial_lls.sim.configuration.cfgChan import cfgChan
from aerial_lls.sim.configuration.cfgCsirs import cfgCsirs
from aerial_lls.sim.configuration.cfgInterferenceChan import cfgInterferenceChan
from aerial_lls.sim.configuration.cfgPdcch import cfgPdcch
from aerial_lls.sim.configuration.cfgPdsch import cfgPdsch
from aerial_lls.sim.configuration.cfgPrach import cfgPrach
from aerial_lls.sim.configuration.cfgPucch import cfgPucch
from aerial_lls.sim.configuration.cfgPusch import cfgPusch
from aerial_lls.sim.configuration.cfgRF import cfgRF
from aerial_lls.sim.configuration.cfgSimCov import cfgSimCov
from aerial_lls.sim.configuration.cfgSimCtrl import cfgSimCtrl
from aerial_lls.sim.configuration.cfgSrs import cfgSrs
from aerial_lls.sim.configuration.cfgSsb import cfgSsb


def initSysPar(
    testAlloc=None,
    rng_seed: int = 0,
    rng_generator: str = "threefry",
    rng_stream: MatlabRngStream | None = None,
):
    """Initialize ``SysPar`` with MATLAB's default or caller-provided allocation."""

    if testAlloc is None:
        testAlloc = struct(
            dl=1,
            ul=0,
            ssb=1,
            pdcch=1,
            pdsch=1,
            csirs=1,
            prach=0,
            pucch=0,
            pusch=0,
            srs=0,
            bfw=0,
        )

    SysPar = struct()
    alloc = struct()
    for key in [
        "dl",
        "ul",
        "ssb",
        "pdcch",
        "pdsch",
        "csirs",
        "prach",
        "pucch",
        "pusch",
        "srs",
        "bfw",
    ]:
        alloc[key] = getattr(testAlloc, key, 0)
    SysPar.testAlloc = alloc
    if rng_stream is None:
        rng_stream = MatlabRngStream(rng_seed, generator=rng_generator)

    SysPar.carrier = cfgCarrier()
    SysPar.ssb = cfgSsb(rng_stream)
    SysPar.pdcch = [cfgPdcch(rng_stream)]
    SysPar.pdsch = [cfgPdsch()]
    SysPar.csirs = [cfgCsirs()]
    SysPar.prach = [cfgPrach()]
    SysPar.pucch = [cfgPucch()]
    SysPar.srs = [cfgSrs()]
    SysPar.bfw = [cfgBfw()]
    SysPar.Chan = [cfgChan()]
    SysPar.Interf_Chan = [cfgInterferenceChan()]
    cfgSimCov()
    SysPar.SimCtrl = cfgSimCtrl()
    SysPar.SimCtrl.matlabRngStream = rng_stream
    SysPar.RF = cfgRF()
    SysPar.pusch = [cfgPusch(SysPar.SimCtrl)]
    SysPar.table = loadTable()
    return SysPar
