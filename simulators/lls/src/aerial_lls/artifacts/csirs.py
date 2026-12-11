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

"""Post-commit CSI-RS cuPHY artifact renderers."""

from __future__ import annotations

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
from aerial_lls.interop.matlab.structure import struct

from .policy import artifact_h5_path, compression_enabled
from .simulation import register_artifact_renderer


def _to_numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value


def _sim_ctrl():
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl


def _fp16_projection(h5, grid) -> None:
    control = _sim_ctrl()
    if compression_enabled(control):
        _, fp16 = oranCompress(grid, 0)
    else:
        fp16 = np.asarray(grid, dtype=np.complex64)
    hdf5_write_nv(h5, "X_tf_fp16", fp16, "fp16")


def render_csirs_gnb(tv_dir_name, tv_name, params_list, grid, remap) -> None:
    if not any(value.CSIType < 2 for value in params_list):
        return
    with create_h5_file(artifact_h5_path(tv_dir_name, tv_name)) as h5:
        # CSI-RS parameters and per-PDU precoding matrices follow
        # saveTV_csirs in genCsirs.m.
        hdf5_write_nv(h5, "nCsirs", np.array([[len(params_list)]], dtype=np.uint32))
        summaries = []
        for index, original in enumerate(params_list):
            params = struct(**original)
            weights = np.asarray(params.pop("PM_W"), dtype=np.complex64)
            params.pop("enable_csirs_compression", None)
            if weights.size == 0:
                weights = np.zeros((0, 0), dtype=np.complex64)
            formatU32Struct(params, ["beta"])
            summaries.append(_structured(params))
            hdf5_write_nv(h5, f"Csirs_PM_W{index}", weights)
        grid = _to_numpy(grid)
        hdf5_write_nv(h5, "CsirsParamsList", np.concatenate(summaries))
        _fp16_projection(h5, grid)


def render_csirs_ue(tv_dir_name, tv_name, params_list, grid, remap, outputs) -> None:
    if not any(value.CSIType < 2 for value in params_list):
        return
    with create_h5_file(artifact_h5_path(tv_dir_name, tv_name)) as h5:
        # CSI-RS parameters, PM_W, and channel-estimate references follow
        # saveTV_csirs in detCsirs.m.
        hdf5_write_nv(h5, "nCsirs", np.array([[len(params_list)]], dtype=np.uint32))
        summaries = []
        for index, original in enumerate(params_list):
            params = struct(**original)
            raw_weights = np.asarray(params.pop("PM_W"))
            weights = raw_weights.astype(
                np.complex64 if np.iscomplexobj(raw_weights) else np.float32
            )
            if weights.size == 0:
                weights = np.zeros((0, 0), dtype=weights.dtype)
            estimate = np.asarray(_to_numpy(outputs[index].Hest), dtype=np.complex64)
            if estimate.size == 0:
                estimate = np.zeros((0, 0), dtype=np.float32)
            formatU32Struct(params, ["beta"])
            summaries.append(_structured(params))
            hdf5_write_nv(h5, f"Csirs_PM_W{index}", weights)
            hdf5_write_nv(h5, f"Csirs_Hest{index}", estimate)
        grid = _to_numpy(grid)
        hdf5_write_nv(h5, "CsirsParamsList", np.concatenate(summaries))
        hdf5_write_nv(h5, "X_tf", np.asarray(grid, dtype=np.complex64))


register_artifact_renderer("csirs.gnb", render_csirs_gnb)
register_artifact_renderer("csirs.ue", render_csirs_ue)


__all__ = ["render_csirs_gnb", "render_csirs_ue"]
