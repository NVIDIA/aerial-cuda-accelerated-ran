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

"""Immutable metadata captured for deferred FAPI artifact rendering."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch

from aerial_lls.interop.matlab.structure import MatlabStruct, struct

_SCALAR_TYPES = (type(None), bool, int, float, complex, str, bytes)


def _tensor_preserving_deepcopy(value: Any) -> Any:
    """Copy host metadata without cloning device-resident numerical tensors."""

    memo: dict[int, Any] = {}
    visited: set[int] = set()

    def collect(current: Any) -> None:
        if type(current) in _SCALAR_TYPES:
            return
        identity = id(current)
        if identity in visited:
            return
        visited.add(identity)
        if isinstance(current, torch.Tensor):
            memo[identity] = current
            return
        # Own scalar-list copies and preserve aliasing; subclasses retain their hooks.
        if type(current) is list and all(
            type(item) in _SCALAR_TYPES for item in current
        ):
            memo[identity] = current.copy()
            return
        if isinstance(current, dict):
            for key, item in current.items():
                collect(key)
                collect(item)
            return
        if isinstance(current, (list, tuple, set, frozenset)):
            for item in current:
                collect(item)
            return
        collect(getattr(current, "__dict__", None))

    collect(value)
    return deepcopy(value, memo)


def _gen_tv_snapshot(gen_tv: Any) -> MatlabStruct:
    """Retain only the GenTV fields consumed by the FAPI writer."""

    return struct(
        tvDirName=_tensor_preserving_deepcopy(gen_tv.tvDirName),
        TVname=str(gen_tv.TVname),
        FAPIyaml=int(getattr(gen_tv, "FAPIyaml", 0)),
        fhMsgMode=int(getattr(gen_tv, "fhMsgMode", 0)),
    )


def _config_snapshot(config: Any) -> MatlabStruct:
    """Freeze the artifact-visible configuration while omitting result history."""

    sim_ctrl = MatlabStruct(
        {
            key: value
            for key, value in config.SimCtrl.items()
            if key not in {"results", "gNBUE_snapshot"}
        }
    )
    return struct(
        carrier=_tensor_preserving_deepcopy(config.carrier),
        SimCtrl=_tensor_preserving_deepcopy(sim_ctrl),
        prach=_tensor_preserving_deepcopy(getattr(config, "prach", [])),
        bfw=_bfw_snapshot(getattr(config, "bfw", None)),
    )


def _bfw_snapshot(value: Any) -> Any:
    """Freeze BFW buffer ownership without copying numerical buffers."""

    if not isinstance(value, dict):
        return None
    return struct(
        bfwBuf=tuple(getattr(value, "bfwBuf", ())),
        bfwCompBuf=tuple(getattr(value, "bfwCompBuf", ())),
    )


def _srs_database_snapshot(value: Any) -> Any:
    """Freeze the SRS database index metadata and retain estimate buffers."""

    if value is None:
        return None
    return struct(
        srsChEstBuff=tuple(getattr(value, "srsChEstBuff", ())),
        startPrbGrps=tuple(
            _tensor_preserving_deepcopy(getattr(value, "startPrbGrps", ()))
        ),
        prbGrpSize=int(getattr(value, "prbGrpSize", 0)),
    )


@dataclass(frozen=True, slots=True)
class FapiArtifactSnapshot:
    """Value-semantic FAPI request plus retained immutable numerical buffers."""

    gen_tv: Any
    fapi_pdus: tuple[Any, ...]
    config: Any
    x_tf_uncomp: Any
    x_tf: Any
    xtf_remap: Any
    xtf_remap_transpose: Any
    fh_messages: tuple[Any, ...]
    fh_messages_new: tuple[Any, ...]
    slot_index: int
    node: str
    table: Any
    sim_is_uplink: int
    x_tf_prach_uncomp: Any = None
    x_tf_prach: Any = None
    x_tf_srs_uncomp: Any = None
    x_tf_srs: Any = None
    srs_chest_database: Any = None
    schema: str = "lls.fapi-artifact-snapshot.v1"

    @classmethod
    def capture(
        cls,
        gen_tv: Any,
        fapi_pdus: list[Any] | tuple[Any, ...],
        config: Any,
        x_tf_uncomp: Any,
        x_tf: Any,
        xtf_remap: Any,
        xtf_remap_transpose: Any,
        fh_messages: list[Any] | tuple[Any, ...],
        fh_messages_new: list[Any] | tuple[Any, ...],
        slot_index: int,
        node: str,
        table: Any,
        sim_is_uplink: int,
        x_tf_prach_uncomp: Any = None,
        x_tf_prach: Any = None,
        x_tf_srs_uncomp: Any = None,
        x_tf_srs: Any = None,
        srs_chest_database: Any = None,
    ) -> "FapiArtifactSnapshot":
        """Capture mutable metadata now and retain large numerical buffers."""

        return cls(
            gen_tv=_gen_tv_snapshot(gen_tv),
            fapi_pdus=tuple(_tensor_preserving_deepcopy(fapi_pdus)),
            config=_config_snapshot(config),
            x_tf_uncomp=x_tf_uncomp,
            x_tf=x_tf,
            xtf_remap=xtf_remap,
            xtf_remap_transpose=xtf_remap_transpose,
            fh_messages=tuple(fh_messages),
            fh_messages_new=tuple(fh_messages_new),
            slot_index=int(slot_index),
            node=str(node),
            table=table,
            sim_is_uplink=int(sim_is_uplink),
            x_tf_prach_uncomp=x_tf_prach_uncomp,
            x_tf_prach=x_tf_prach,
            x_tf_srs_uncomp=x_tf_srs_uncomp,
            x_tf_srs=x_tf_srs,
            srs_chest_database=_srs_database_snapshot(srs_chest_database),
        )

    def writer_arguments(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Return the established ``saveTV_FAPI`` positional contract."""

        return (
            (
                self.gen_tv,
                list(self.fapi_pdus),
                self.config,
                self.x_tf_uncomp,
                self.x_tf,
                self.xtf_remap,
                self.xtf_remap_transpose,
                list(self.fh_messages),
                list(self.fh_messages_new),
                self.slot_index,
                self.node,
                self.table,
                self.sim_is_uplink,
                self.x_tf_prach_uncomp,
                self.x_tf_prach,
                self.x_tf_srs_uncomp,
                self.x_tf_srs,
            ),
            {"srs_chest_database": self.srs_chest_database},
        )


__all__ = ["FapiArtifactSnapshot"]
