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

"""Line-by-line translation seed for ``nr_matlab/fhComp/oranCompress.m``."""

from __future__ import annotations

from typing import Any

from aerial_lls.fronthaul.fh_bfp_compress import fh_bfp_compress
from aerial_lls.fronthaul.fp16 import fp16nv
from aerial_lls.fronthaul.oranCalcBeta import oranCalcBeta
from aerial_lls.runtime import configuration_context as set_sim_ctrl_module
from aerial_lls.runtime.host_snapshot import tensor_to_numpy_snapshot
from aerial_lls.sim.configuration.cfgSimCtrl import cfgSimCtrl


def oranCompress(X_tf: Any, sim_is_uplink: int, sim_ctrl: Any = None):
    np = _import_numpy()
    X_tf = tensor_to_numpy_snapshot(X_tf, dtype=np.complex128)
    original_shape = X_tf.shape
    if X_tf.ndim == 1:
        X_tf = X_tf[:, None, None]
    elif X_tf.ndim == 2:
        X_tf = X_tf[:, :, None]
    elif X_tf.ndim != 3:
        raise ValueError("X_tf must have one, two, or three dimensions")
    SimCtrl = sim_ctrl if sim_ctrl is not None else set_sim_ctrl_module.SimCtrl
    if SimCtrl is None:
        SimCtrl = cfgSimCtrl()

    # fp16nv is element-wise, so quantize every antenna in one array operation.
    # This preserves MATLAB ordering while avoiding one Python call pair per port.
    X_tf_fp16 = np.asarray(
        fp16nv(np.real(X_tf), int(SimCtrl.fp16AlgoSel))
        + 1j * fp16nv(np.imag(X_tf), int(SimCtrl.fp16AlgoSel)),
        dtype=np.complex64,
    )

    # MATLAB stores fp16nv values in a double-complex array before applying
    # beta. Promote before multiplication so mantissas on integer boundaries
    # do not inherit NumPy complex64 product rounding.
    ucSamples = X_tf_fp16.reshape(-1, 1, order="F").astype(np.complex128)

    iq_widths = np.atleast_1d(SimCtrl.oranComp.iqWidth)
    reference_levels = np.atleast_1d(SimCtrl.oranComp.Ref_c)
    full_scale_offsets = np.atleast_1d(SimCtrl.oranComp.FSOffset)
    cSamples_uint8 = []
    for k in range(len(iq_widths)):
        iqWidth = int(iq_widths[k])
        Ref_c = int(reference_levels[k])
        FSOffset = int(full_scale_offsets[k])
        Nre_max = int(SimCtrl.oranComp.Nre_max)
        max_amp_ul = float(SimCtrl.oranComp.max_amp_ul)
        beta = oranCalcBeta(
            sim_is_uplink=sim_is_uplink,
            iqWidth=iqWidth,
            FSOffset=FSOffset,
            Ref_c=Ref_c,
            Nre_max=Nre_max,
            max_amp_ul=max_amp_ul,
        )
        if int(SimCtrl.oranCompressBetaForce) == 1:
            if iqWidth == 9:
                beta = 65536
            elif iqWidth == 14:
                beta = 2097152
        if sim_is_uplink:
            beta = 1 / beta
        bypass = 0
        cSamples_uint8.append(fh_bfp_compress(ucSamples * beta, iqWidth, bypass))

    return cSamples_uint8, X_tf_fp16.reshape(original_shape, order="F")


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native ORAN compression") from exc
    return np
