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

"""PUSCH UE cuPHY artifact serialization."""

from __future__ import annotations

from pathlib import Path

import h5py as h5py
import numpy as np
import torch

from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    create_h5_file,
    prepare_artifact_path,
)
from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.transmitter import PuschTxResult, precoding_matrix
from aerial_lls.pusch.workflow import PuschMultiUeResult

from .pusch_schema import _parameters, _structured_complex


def write_pusch_ue_cuphy(
    destination: Path | str,
    config: PuschCaseConfig,
    payload: torch.Tensor,
    result: PuschTxResult,
) -> Path:
    """Write the four datasets owned by LLS's PUSCH UE cuPHY writer."""

    path = prepare_artifact_path(destination)
    payload_array = payload.detach().cpu().numpy().astype("<u4")
    payload_array = (
        np.zeros((0, 0), dtype="<u4")
        if payload_array.size == 0
        else payload_array.reshape(1, -1)
    )
    grid = result.resource_grid.detach().cpu().numpy().transpose(2, 1, 0)
    if grid.shape[0] == 1:
        grid = grid.squeeze(0)
    matrix = precoding_matrix(config, torch.device("cpu"))
    matrix_h5 = (
        np.zeros((0, 0), dtype="<f4")
        if matrix is None
        else _structured_complex(matrix.detach().cpu().numpy().T)
    )
    with create_h5_file(path) as artifact:
        artifact.create_dataset("PuschParams_tb0", data=_parameters(config))
        artifact.create_dataset("x_payload_tb0", data=payload_array)
        artifact.create_dataset("PM_W_tb0", data=matrix_h5)
        artifact.create_dataset("X_tf", data=_structured_complex(grid))
    return path


def write_pusch_ue_cuphy_multi(
    destination: Path | str,
    configs: tuple[PuschCaseConfig, ...],
    result: PuschMultiUeResult,
) -> Path:
    """Write LLS's aggregate multi-UE TX artifact.

    LLS invokes the UE writer once per UE using the same slot/PDU filename.
    Consequently the final UE replaces earlier files for the FDM families.
    Preserve that observable ABI while all UE transmitters still execute.
    """

    if len(configs) != len(result.users) or not configs:
        raise ValueError("multi-UE PUSCH artifact inputs do not align")
    # TC7713 is the exceptional aggregate-PDU layout: updateAlloc assigns
    # both PDUs to the same physical UE, so genPusch serializes both TBs and
    # their summed grid in one file named from the final PDU.  The ordinary
    # FDM cases have distinct physical UEs and retain LLS's overwrite ABI.
    if len({config.ue_index for config in configs}) == 1:
        path = prepare_artifact_path(destination)
        grid = (
            torch.stack([user.transmit.resource_grid for user in result.users])
            .sum(dim=0)
            .detach()
            .cpu()
            .numpy()
            .transpose(2, 1, 0)
        )
        with create_h5_file(path) as artifact:
            for index, (config, user) in enumerate(
                zip(configs, result.users, strict=True)
            ):
                payload = user.payload.detach().cpu().numpy().astype("<u4")
                payload = (
                    np.zeros((0, 0), dtype="<u4")
                    if payload.size == 0
                    else payload.reshape(1, -1)
                )
                matrix = precoding_matrix(config, torch.device("cpu"))
                matrix_h5 = (
                    np.zeros((0, 0), dtype="<f4")
                    if matrix is None
                    else _structured_complex(matrix.detach().cpu().numpy().T)
                )
                artifact.create_dataset(
                    f"PuschParams_tb{index}", data=_parameters(config)
                )
                artifact.create_dataset(f"x_payload_tb{index}", data=payload)
                artifact.create_dataset(f"PM_W_tb{index}", data=matrix_h5)
            artifact.create_dataset("X_tf", data=_structured_complex(grid))
        return path
    final = result.users[-1]
    return write_pusch_ue_cuphy(
        destination=destination,
        config=configs[-1],
        payload=final.payload,
        result=final.transmit,
    )
