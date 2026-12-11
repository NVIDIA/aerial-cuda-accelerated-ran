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

"""Shared naming and optional-output decisions for aerial_lls TV artifacts.

Channel writers own their HDF5 schema.  This module owns only the cross-channel
questions that should not be reimplemented in every ``saveTV_*`` function:
where the file is written, how a FAPI stem is derived, and which optional
artifact families were requested by ``SimCtrl.genTV``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


def artifact_h5_path(output_root: Path | str, stem: str) -> Path:
    """Return the canonical HDF5 path for an already-authored TV stem."""

    name = str(stem)
    if not name or Path(name).name != name:
        raise ValueError("artifact stem must be one non-empty path component")
    if name.endswith(".h5"):
        raise ValueError("artifact stem must not include the .h5 suffix")
    return Path(output_root) / f"{name}.h5"


def fapi_artifact_stem(tv_name: str, node: str, slot_index: int) -> str:
    """Match ``saveTV_FAPI.m`` naming for channel and RUNSIM artifacts."""

    base = str(tv_name)
    endpoint = str(node)
    slot = int(slot_index)
    if not base or not endpoint or slot < 0:
        raise ValueError("FAPI artifact identity is invalid")
    if "TV_cuphy_" in base:
        return base.replace("_cuphy_", "_fapi_")
    return f"{base}_{endpoint}_FAPI_s{slot}"


@dataclass(frozen=True, slots=True)
class ArtifactOutputPolicy:
    """Resolved optional outputs shared by channel artifact writers."""

    compression: bool
    ue: bool
    fapi: bool
    yaml: bool

    @classmethod
    def from_sim_control(cls, sim_control: Any) -> "ArtifactOutputPolicy":
        gen_tv = sim_control.genTV
        return cls(
            compression=not bool(getattr(gen_tv, "bypassComp", 0)),
            ue=bool(getattr(gen_tv, "enableUE", 0)),
            fapi=bool(getattr(gen_tv, "FAPI", 0)),
            yaml=bool(
                getattr(gen_tv, "genYamlCfg", 0) or getattr(gen_tv, "FAPIyaml", 0)
            ),
        )


def compression_enabled(sim_control: Any) -> bool:
    return ArtifactOutputPolicy.from_sim_control(sim_control).compression


__all__ = [
    "ArtifactOutputPolicy",
    "artifact_h5_path",
    "compression_enabled",
    "fapi_artifact_stem",
]
