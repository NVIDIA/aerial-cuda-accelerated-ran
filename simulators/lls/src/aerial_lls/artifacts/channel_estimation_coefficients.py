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

"""Generate cuPHY channel-estimation coefficient artifacts."""

from pathlib import Path

import numpy as np

from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    create_h5_file,
    hdf5_write_nv,
)
from aerial_lls.artifacts.serialization.save_carrier_chan_pars import _structured
from aerial_lls.fronthaul.fp16 import fp16nv
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.srs.receiver_tables import project_srs_corr_for_artifact


def genCuPhyChEstCoeffs():
    from aerial_lls.interop.matlab.payload import matlab_global_rng
    from aerial_lls.sim.configuration.initgNB import initgNB
    from aerial_lls.sim.configuration.initSysPar import initSysPar
    from aerial_lls.sim.configuration.setSimCtrl import setSimCtrl
    from aerial_lls.sim.configuration.updateAlloc import updateAlloc
    from aerial_lls.sim.configuration.updateCarrier import updateCarrier

    system = updateAlloc(initSysPar([], rng_stream=matlab_global_rng()))
    setSimCtrl(system.SimCtrl)
    system.carrier = updateCarrier(system.carrier, system.SimCtrl)
    system.chan_BF = []
    system.Chan_DL = []
    system.Chan_UL = []
    table = initgNB(system).Phy.Config.table
    rkhs = table.push_rkhs_tables
    with create_h5_file(Path("GPU_test_input") / "cuPhyChEstCoeffs.h5") as h5:
        middle = np.asarray(table.W_middle)
        hdf5_write_nv(
            h5,
            "WFreq",
            np.stack((middle, table.W_lower, table.W_upper), axis=2).astype(np.float32),
        )
        middle4 = np.asarray(table.W4_middle)
        hdf5_write_nv(
            h5,
            "WFreq4",
            np.stack((middle4, table.W4_lower, table.W4_upper), axis=2).astype(
                np.float32
            ),
        )
        padded = []
        for value, shape in (
            (table.W1, (13, 6)),
            (table.W2, (25, 12)),
            (table.W3, (37, 18)),
        ):
            item = np.zeros((37, 18))
            item[: shape[0], : shape[1]] = value
            padded.append(item)
        hdf5_write_nv(h5, "WFreqSmall", np.stack(padded, axis=2).astype(np.float32))
        hdf5_write_nv(
            h5,
            "ShiftSeq",
            np.asarray(table.shiftSeq).reshape(-1, 1)[:48, :].astype(np.complex64),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            "UnShiftSeq",
            np.asarray(table.unShiftSeq).reshape(-1, 1)[:97, :].astype(np.complex64),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            "ShiftSeq4",
            np.asarray(table.shiftSeq4, dtype=np.complex64).reshape(-1, 1),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            "UnShiftSeq4",
            np.asarray(table.unShiftSeq4, dtype=np.complex64).reshape(-1, 1),
            "fp16",
        )
        for name in _SRS_COMPLEX_TABLES:
            save_C_FP16_table_to_H5(
                table=getattr(table, name),
                table_name=name
                if name.startswith("W_")
                else {
                    "srsFocc": "focc_table",
                    "srsFocc_comb2": "focc_table_comb2",
                    "srsFocc_comb4": "focc_table_comb4",
                }[name],
                h5File=h5,
                fp16AlgoSel=system.SimCtrl.fp16AlgoSel,
            )
        debias = struct(
            **{
                name.replace("noisEstDebias", "noisEstDebias"): np.float32(
                    getattr(table, name)
                )
                for name in _DEBIAS
            }
        )
        hdf5_write_nv(h5, "srsNoiseEstDebiasPrms", _structured(debias))
        _write_pusch_rkhs(h5, rkhs, system.SimCtrl.fp16AlgoSel)
        _write_srs_rkhs(h5, table.srs_rkhs_tables, system.SimCtrl.fp16AlgoSel)
    print("Finished genCuPhyChEstCoeffs")
    return 0


_SRS_COMPLEX_TABLES = (
    "srsFocc",
    "srsFocc_comb2",
    "srsFocc_comb4",
    "W_comb2_nPorts1_wide",
    "W_comb2_nPorts2_wide",
    "W_comb2_nPorts4_wide",
    "W_comb2_nPorts8_wide",
    "W_comb4_nPorts1_wide",
    "W_comb4_nPorts2_wide",
    "W_comb4_nPorts4_wide",
    "W_comb4_nPorts6_wide",
    "W_comb4_nPorts12_wide",
    "W_comb2_nPorts1_narrow",
    "W_comb2_nPorts2_narrow",
    "W_comb2_nPorts4_narrow",
    "W_comb2_nPorts8_narrow",
    "W_comb4_nPorts1_narrow",
    "W_comb4_nPorts2_narrow",
    "W_comb4_nPorts4_narrow",
    "W_comb4_nPorts6_narrow",
    "W_comb4_nPorts12_narrow",
)
_DEBIAS = (
    "noisEstDebias_comb2_nPorts1",
    "noisEstDebias_comb2_nPorts2",
    "noisEstDebias_comb2_nPorts4",
    "noisEstDebias_comb2_nPorts8",
    "noisEstDebias_comb4_nPorts1",
    "noisEstDebias_comb4_nPorts2",
    "noisEstDebias_comb4_nPorts4",
    "noisEstDebias_comb4_nPorts6",
    "noisEstDebias_comb4_nPorts12",
)


def _write_pusch_rkhs(h5, tables, algorithm) -> None:
    prb = []
    for i, item in enumerate(tables.prbPrms, 1):
        prb.append(
            struct(
                nZpDmrsSc=np.uint16(item.nZpDmrsSc),
                zpIdx=np.asarray(item.zpIdx, dtype=np.uint8),
                nCpInt=np.uint8(item.nCpInt),
                sumEigValues=np.float32(item.sumEigValues),
            )
        )
        hdf5_write_nv(
            h5,
            f"corr_half_nZpDmrsSc{i}",
            np.asarray(item.corr_half_nZpDmrsSc, dtype=np.complex64),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            f"eigVecCob{i}",
            fp16nv(np.asarray(tables.eigVecCobTable[i - 1]).real, algorithm),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            f"corr{i}",
            np.asarray(tables.corrTable[i - 1], dtype=np.complex64),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            f"eigVal{i}",
            np.asarray(tables.eigValTable[i - 1])
            .real.astype(np.float32)
            .reshape(-1, 1),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            f"interpCob{i}",
            np.asarray(tables.interpCobTable[i - 1]).T.real.astype(np.float32),
            "fp16",
        )
    zp = []
    for i, item in enumerate(tables.zpFftPrms):
        zp.append(
            struct(
                secondStageFourierSize=np.uint8(item.secondStageFourierSize),
                nZpDmrsSc=np.uint16(item.nZpDmrsSc),
            )
        )
        hdf5_write_nv(
            h5,
            f"zpInterpVec{i}",
            fp16nv(np.asarray(tables.zpInterpVecTable[i]).T.real, algorithm),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            f"zpDmrsScEigenVec{i}",
            fp16nv(np.asarray(tables.zpDmrsScEigenVecTable[i]).real, algorithm),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            f"zpSecondStageTwiddleFactors{i}",
            np.conj(np.asarray(item.secondStageTwiddleFactors, dtype=np.complex64)),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            f"zpSecondStageFourierPerm{i}",
            np.asarray(item.secondStageFourierPerm, dtype=np.uint8).reshape(1, -1),
        )
    p = tables.rkhsPrms
    summary = struct(
        nEigs=np.uint8(p.nEigs),
        nZpDmrsScEigs=np.uint8(p.nZpDmrsScEigs),
        nIterpEigs=np.uint8(p.nIterpEigs),
        nPrbSizes=np.uint16(p.nPrbSizes),
        nZpSizes=np.uint8(p.nZpSizes),
    )
    hdf5_write_nv(h5, "zpRksPrms", _records(zp))
    hdf5_write_nv(h5, "rkhsPrms", _structured(summary))
    hdf5_write_nv(h5, "prbRksPrms", _records(prb))


def _write_srs_rkhs(h5, tables, algorithm) -> None:
    grids = []
    for i, item in enumerate(tables.gridPrms):
        grids.append(
            struct(
                nEigs=np.uint8(item.nEig),
                gridSize=np.uint16(item.gridSize),
                zpGridSize=np.uint16(item.zpGridSize),
            )
        )
        hdf5_write_nv(
            h5,
            f"srsRkhs_eigenVecs_grid{i}",
            fp16nv(np.asarray(tables.eigenVecTable[i]).real, algorithm),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            f"srsRkhs_eigValues_grid{i}",
            fp16nv(np.asarray(tables.eigValTable[i]).real, algorithm).reshape(-1, 1),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            f"srsRkhs_eigenCorr_grid{i}",
            project_srs_corr_for_artifact(tables, i, algorithm),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            f"srsRkhs_secondStageTwiddleFactors_grid{i}",
            np.asarray(
                tables.secondStageTwiddleFactorsTableFp16[i], dtype=np.complex64
            ),
            "fp16",
        )
        hdf5_write_nv(
            h5,
            f"srsRkhs_secondStageFourierPerm_grid{i}",
            np.asarray(tables.secondStageFourierPermTable[i], dtype=np.uint8),
        )
    hdf5_write_nv(
        h5,
        "srsRkhsPrms",
        _structured(struct(nGrids=np.uint8(tables.rkhsPrms.nGridSizes))),
    )
    hdf5_write_nv(h5, "rkhsGridPrms", _records(grids))


def save_C_FP16_table_to_H5(table, table_name, h5File, fp16AlgoSel) -> None:
    value = fp16nv(np.asarray(table).real, fp16AlgoSel) + 1j * fp16nv(
        np.asarray(table).imag, fp16AlgoSel
    )
    hdf5_write_nv(h5File, table_name, np.asarray(value, dtype=np.complex64))


def _records(values):
    return (
        np.concatenate([_structured(x) for x in values])
        if values
        else np.empty((0,), dtype=np.uint8)
    )
