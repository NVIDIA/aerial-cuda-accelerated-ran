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

"""Write the standalone SRS channel-estimation TV."""

from pathlib import Path

import numpy as np

from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    compound_scalar,
    create_h5_file,
    hdf5_write_nv,
)


def genSrsChEstTv(srsPrms, freqInterpCoef, dataRx, HEst, dbg, fp16):
    n_antennas = int(srsPrms.Lgnb)
    n_cyclic_shifts = 4
    n_combs = 4
    n_prb = int(srsPrms.nPrb)
    n_symbols = int(srsPrms.nSym)
    symbol_bitmap = 0
    for symbol in srsPrms.symIdx:
        symbol_bitmap |= 1 << (int(symbol) - 1)
    n_layers = n_combs * n_cyclic_shifts * n_symbols
    cfg = compound_scalar(
        [
            ("nRxAnts", "<u2", n_antennas),
            ("nLayers", "u1", n_layers),
            ("nPrb", "<u2", n_prb),
            ("scsKHz", "<u2", int(float(srsPrms.scs) / 1e3)),
            ("nCyclicShifts", "u1", n_cyclic_shifts),
            ("nCombs", "u1", n_combs),
            ("nZc", "<u2", int(srsPrms.N_zc)),
            ("zcSeqNum", "u1", int(srsPrms.q)),
            ("srsSymPosBmsk", "<u2", symbol_bitmap),
            ("delaySpreadSecs", "<f4", float(srsPrms.delaySpread)),
        ]
    )
    suffix = "_FP16" if fp16 else ""
    name = f"GPU_TV_SRS_CH_EST_MIMO{n_layers}x{n_antennas}_PRB{n_prb}_SRS_SYM{n_symbols}{suffix}.h5"
    path = Path("GPU_test_input") / name
    with create_h5_file(path) as handle:
        handle.create_dataset("srsChEstCfg", data=cfg, dtype=cfg.dtype)
        hdf5_write_nv(
            handle,
            "DataRx",
            np.asarray(dataRx, dtype=np.complex64),
            *(("fp16",) if fp16 else ()),
        )
        hdf5_write_nv(
            handle, "FreqInterpCoefs", np.real(freqInterpCoef).astype(np.float32)
        )
        hdf5_write_nv(handle, "H", np.asarray(HEst, dtype=np.complex64))
        hdf5_write_nv(handle, "s_in", np.asarray(dbg.s_in, dtype=np.complex64))
        hdf5_write_nv(
            handle, "s_in_phase", np.asarray(dbg.s_in_phase, dtype=np.complex64)
        )
        hdf5_write_nv(handle, "yk_perm", np.asarray(dbg.yk_perm, dtype=np.complex64))
        hdf5_write_nv(
            handle,
            "Hest_preUnshift",
            np.asarray(dbg.Hest_preUnshift, dtype=np.complex64),
        )
        hdf5_write_nv(handle, "s_out", np.asarray(dbg.s_out, dtype=np.complex64))
        hdf5_write_nv(
            handle,
            "Hest_postUnshift",
            np.asarray(dbg.Hest_postUnshift, dtype=np.complex64),
        )
    print(f"Generated TV: {name}")
    return path


__all__ = ["genSrsChEstTv"]
