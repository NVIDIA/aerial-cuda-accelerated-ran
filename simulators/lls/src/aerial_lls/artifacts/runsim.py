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

"""Terminal artifact dispatch for typed RUNSIM numerical events."""

from __future__ import annotations

from pathlib import Path as Path

from aerial_lls.artifacts.fapi import saveTV_FAPI, write_fapi_artifact
from aerial_lls.artifacts.prach import (
    write_prach_gnb_cuphy,
    write_prach_ue_transmit,
)
from aerial_lls.artifacts.pucch import (
    write_pucch_gnb_cuphy,
    write_pucch_ue_transmit,
)
from aerial_lls.artifacts.pusch import (
    write_pusch_gnb_core,
    write_pusch_gnb_core_multi,
)
from aerial_lls.artifacts.pusch_cuphy import write_pusch_ue_cuphy
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    create_h5_file,
    hdf5_write_nv,
)
from aerial_lls.artifacts.simulation import register_artifact_renderer
from aerial_lls.artifacts.srs import write_srs_gnb_cuphy, write_srs_ue_transmit
from aerial_lls.runtime.host_snapshot import tensor_to_numpy_snapshot
from aerial_lls.sim.control.fapi_artifact import FapiArtifactSnapshot

_WRITERS = {
    "fapi": saveTV_FAPI,
    "prach_gnb": write_prach_gnb_cuphy,
    "prach_ue": write_prach_ue_transmit,
    "pucch_gnb": write_pucch_gnb_cuphy,
    "pucch_ue": write_pucch_ue_transmit,
    "pusch_gnb": write_pusch_gnb_core,
    "pusch_gnb_multi": write_pusch_gnb_core_multi,
    "pusch_ue": write_pusch_ue_cuphy,
    "srs_gnb": write_srs_gnb_cuphy,
    "srs_ue": write_srs_ue_transmit,
}


def emit_runsim_artifact(kind: str, *arguments, **keywords):
    """Dispatch one numerical artifact event at the outer observer boundary."""

    try:
        writer = _WRITERS[kind]
    except KeyError as error:
        raise ValueError(f"unsupported RUNSIM artifact kind: {kind}") from error
    return writer(*arguments, **keywords)


def _render_runsim_kind(kind: str, *arguments, **keywords):
    return emit_runsim_artifact(kind, *arguments, **keywords)


def write_debug_tx_channel_sidecar(path, users, channels) -> None:
    with create_h5_file(path) as h5_file:
        for index, (ue, channel) in enumerate(zip(users, channels, strict=True)):
            hdf5_write_nv(h5_file, f"X_tf_transmitted_from_UE_{index}", ue.Phy.tx.Xtf)
            hdf5_write_nv(h5_file, f"Chan_UL_chanMatrix_{index}", channel.chanMatrix)


def write_debug_rx_sidecar(path, noiseless, received) -> None:
    with create_h5_file(path) as h5_file:
        hdf5_write_nv(h5_file, "rxSamp_noNoise", noiseless)
        hdf5_write_nv(h5_file, "rxSamp", received)


def write_fapi(*arguments, **keywords):
    if len(arguments) == 1 and isinstance(arguments[0], FapiArtifactSnapshot):
        if keywords:
            raise TypeError("a FAPI artifact snapshot does not accept overrides")
        return write_fapi_artifact(arguments[0])
    converted = tuple(
        tensor_to_numpy_snapshot(value) if hasattr(value, "detach") else value
        for value in arguments
    )
    return saveTV_FAPI(*converted, **keywords)


for _kind in (value for value in _WRITERS if value != "fapi"):
    register_artifact_renderer(
        f"runsim.{_kind}",
        lambda *args, _kind=_kind, **kwargs: _render_runsim_kind(
            _kind, *args, **kwargs
        ),
    )
register_artifact_renderer("runsim.debug_tx", write_debug_tx_channel_sidecar)
register_artifact_renderer("runsim.debug_rx", write_debug_rx_sidecar)
register_artifact_renderer("runsim.fapi", write_fapi)


__all__ = ["emit_runsim_artifact"]
