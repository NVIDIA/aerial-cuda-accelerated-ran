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

"""Post-commit SSB cuPHY artifact renderers."""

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


def render_ssb_gnb(tv_dir_name, tv_name, pbch_payload_list, params_list, grid) -> None:
    grid = _to_numpy(grid)
    with create_h5_file(artifact_h5_path(tv_dir_name, tv_name)) as h5:
        # SSB PDU parameters and PBCH payload (saveTV_ssb in genSsb.m).
        hdf5_write_nv(h5, "nSsb", np.asarray([[len(params_list)]], dtype=np.uint32))
        summaries = []
        weights = []
        for original in params_list:
            current = deepcopy(original)
            weights.append(current.pop("PM_W"))
            formatU32Struct(current, ["beta_pss", "beta_sss"])
            summaries.append(_structured(current))
        if summaries:
            hdf5_write_nv(h5, "SSTxParams", np.concatenate(summaries))
        hdf5_write_nv(
            h5, "x_mib", np.asarray(pbch_payload_list, dtype=np.uint32).reshape(1, -1)
        )
        # Per-PDU precoding matrices are stored outside SSTxParams.
        for index, weight in enumerate(weights):
            weight_array = np.asarray(weight, dtype=np.complex64)
            if weight_array.size == 0:
                weight_array = np.zeros((0, 0), dtype=np.complex64)
            hdf5_write_nv(h5, f"Ssb_PM_W{index}", weight_array)
        control = _sim_ctrl()
        # The compact MATLAB schema always retains the FP16 transmit grid.
        if compression_enabled(control):
            _, fp16 = oranCompress(grid, 0)
        else:
            fp16 = np.asarray(grid, dtype=np.complex64)
        hdf5_write_nv(h5, "X_tf_fp16", fp16, "fp16")


def render_ssb_ue(tv_dir_name, tv_name, pbch_payload, params, grid) -> None:
    grid = _to_numpy(grid)
    pbch_payload = _to_numpy(pbch_payload)
    with create_h5_file(artifact_h5_path(tv_dir_name, tv_name)) as h5:
        # Detected parameters, PBCH payload, and receive grid follow
        # saveTV_ssb in detSsb.m.
        current = deepcopy(params)
        weights = current.pop("PM_W")
        formatU32Struct(current, ["beta_pss", "beta_sss"])
        hdf5_write_nv(h5, "SSTxParams", _structured(current))
        hdf5_write_nv(
            h5, "x_mib", np.asarray(pbch_payload, dtype=np.uint32).reshape(-1, 1)
        )
        weight_array = np.asarray(weights)
        if weight_array.size == 0:
            weight_array = np.zeros((0, 0), dtype=np.float32)
        elif np.iscomplexobj(weight_array):
            weight_array = weight_array.astype(np.complex64)
        else:
            weight_array = weight_array.astype(np.float32)
        hdf5_write_nv(h5, "PM_W", weight_array)
        control = _sim_ctrl()
        # The compact MATLAB schema always retains the FP16 receive grid.
        if compression_enabled(control):
            samples, fp16 = oranCompress(grid, 0)
            for width, data in zip(np.atleast_1d(control.oranComp.iqWidth), samples):
                hdf5_write_nv(
                    h5,
                    f"X_tf_cSamples_bfp{int(width)}",
                    np.asarray(data, dtype=np.uint8),
                )
        else:
            fp16 = np.asarray(grid, dtype=np.complex64)
        hdf5_write_nv(h5, "X_tf_fp16", fp16, "fp16")


register_artifact_renderer("ssb.gnb", render_ssb_gnb)
register_artifact_renderer("ssb.ue", render_ssb_ue)


__all__ = ["render_ssb_gnb", "render_ssb_ue"]
