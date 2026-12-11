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

"""Post-commit PDCCH cuPHY artifact renderers."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path as Path

import numpy as np
import torch

from aerial_lls.artifacts.serialization.format_u32_struct import formatU32Struct
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    create_h5_file,
    hdf5_write_nv,
)
from aerial_lls.artifacts.serialization.save_carrier_chan_pars import _structured
from aerial_lls.artifacts.serialization.uint8_convert import uint8_convert
from aerial_lls.fronthaul.oranCompress import oranCompress

from .policy import artifact_h5_path, compression_enabled
from .simulation import register_artifact_renderer


def _to_numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value


def _sim_ctrl():
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl


def _common(h5, params_list, grid, payloads, *, complex_weights: bool) -> None:
    summaries = []
    for pdu_index, original in enumerate(params_list):
        params = deepcopy(original)
        params.n_f = grid.shape[0]
        params.n_t = grid.shape[1]
        for dci_index, original_dci in enumerate(params.DciParams):
            dci = deepcopy(original_dci)
            weights = dci.pop("PM_W")
            payload = payloads(pdu_index, dci_index, dci)
            formatU32Struct(dci, ["beta_dmrs", "beta_qam"])
            hdf5_write_nv(
                h5,
                f"DciParams_coreset_{pdu_index}_dci_{dci_index}",
                _structured(dci),
            )
            hdf5_write_nv(
                h5,
                f"DciPayload_coreset_{pdu_index}_dci_{dci_index}",
                uint8_convert(_to_numpy(payload), 0).reshape(-1, 1),
            )
            if complex_weights:
                weight_array = np.asarray(weights, dtype=np.complex64)
                if weight_array.size == 0:
                    weight_array = np.zeros((0, 0), dtype=np.complex64)
            else:
                weight_array = np.asarray(weights)
                if weight_array.size == 0:
                    weight_array = np.zeros((0, 0), dtype=np.float32)
                elif np.iscomplexobj(weight_array):
                    weight_array = weight_array.astype(np.complex64)
                else:
                    weight_array = weight_array.astype(np.float32)
            hdf5_write_nv(
                h5,
                f"DciPmW_coreset_{pdu_index}_dci_{dci_index}",
                weight_array,
            )
        params.pop("DciParams")
        formatU32Struct(params)
        summaries.append(params)
    if summaries:
        hdf5_write_nv(
            h5, "PdcchParams", np.concatenate([_structured(x) for x in summaries])
        )


def _compression(h5, grid, *, include_bfp=False) -> None:
    control = _sim_ctrl()
    if not compression_enabled(control):
        return
    samples, fp16 = oranCompress(grid, 0)
    hdf5_write_nv(h5, "X_tf_fp16", fp16, "fp16")
    if include_bfp:
        for width, data in zip(np.atleast_1d(control.oranComp.iqWidth), samples):
            hdf5_write_nv(
                h5,
                f"X_tf_cSamples_bfp{int(width)}",
                np.asarray(data, dtype=np.uint8),
            )


def render_pdcch_gnb(
    tv_dir_name, tv_name, params_list, grid, rate_matched, scrambled
) -> None:
    grid = _to_numpy(grid)
    rate_matched = _to_numpy(rate_matched)
    scrambled = _to_numpy(scrambled)
    with create_h5_file(artifact_h5_path(tv_dir_name, tv_name)) as h5:
        # CORESET parameters, per-DCI parameters/payloads/PM_W, and X_tf
        # follow saveTV_pdcch_multiDci in genPdcch.m.
        _common(
            h5=h5,
            params_list=params_list,
            grid=grid,
            payloads=lambda _pi, _di, dci: dci.pop("Payload"),
            complex_weights=True,
        )
        hdf5_write_nv(
            h5, "x_rm_bytes", np.asarray(rate_matched, dtype=np.uint8).reshape(-1, 1)
        )
        hdf5_write_nv(
            h5, "c_scram_ints", np.asarray(scrambled, dtype=np.uint32).reshape(-1, 1)
        )
        # Optional ORAN FP16 and BFP representations.
        _compression(h5, grid)


def render_pdcch_ue(tv_dir_name, tv_name, params_list, grid, payloads) -> None:
    grid = _to_numpy(grid)
    with create_h5_file(artifact_h5_path(tv_dir_name, tv_name)) as h5:
        # Detector-side CORESET/DCI parameters, decoded payloads, and X_tf
        # follow saveTV_pdcch_multiDci in detPdcch.m.
        _common(
            h5=h5,
            params_list=params_list,
            grid=grid,
            payloads=lambda pdu_index, dci_index, _dci: payloads[pdu_index].DCI[
                dci_index
            ],
            complex_weights=False,
        )
        # Optional ORAN FP16 and BFP representations.
        _compression(h5, grid, include_bfp=True)


register_artifact_renderer("pdcch.gnb", render_pdcch_gnb)
register_artifact_renderer("pdcch.ue", render_pdcch_ue)


__all__ = ["render_pdcch_gnb", "render_pdcch_ue"]
