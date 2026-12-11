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

"""YAML read/write helpers mirroring MATLAB ``ReadYaml``/``WriteYaml`` use."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from aerial_lls.runtime.artifact_value import write_artifact_text
from aerial_lls.runtime.profiling import profile_start, record_profile_event


class _FlowMap(dict):
    """Mapping marker for yamlmatlab-style inline scalar structs."""


class _FlowSeq(list):
    """Sequence marker for yamlmatlab-style inline row vectors."""


class _MatlabStyleDumper(yaml.SafeDumper):
    pass


def _represent_flow_map(dumper: yaml.Dumper, value: _FlowMap) -> yaml.nodes.MappingNode:
    return dumper.represent_mapping("tag:yaml.org,2002:map", value, flow_style=True)


def _represent_flow_seq(
    dumper: yaml.Dumper, value: _FlowSeq
) -> yaml.nodes.SequenceNode:
    return dumper.represent_sequence("tag:yaml.org,2002:seq", value, flow_style=True)


def _represent_float(dumper: yaml.Dumper, value: float) -> yaml.nodes.ScalarNode:
    if math.isnan(value):
        text = ".nan"
    elif math.isinf(value):
        text = ".inf" if value > 0 else "-.inf"
    else:
        text = repr(value)
        if "e" in text or "E" in text:
            mantissa, exponent = text.lower().split("e", maxsplit=1)
            if "." not in mantissa:
                mantissa = f"{mantissa}.0"
            text = f"{mantissa}E{int(exponent)}"
    return dumper.represent_scalar("tag:yaml.org,2002:float", text)


_MatlabStyleDumper.add_representer(_FlowMap, _represent_flow_map)
_MatlabStyleDumper.add_representer(_FlowSeq, _represent_flow_seq)
_MatlabStyleDumper.add_representer(float, _represent_float)


def format_matlab_yaml(data: Any, *, numpy_arrays: bool = True) -> str:
    """Format YAML, optionally retaining artifact writers' ndarray strings."""

    return yaml.dump(
        _to_yaml_plain(data, numpy_arrays=numpy_arrays),
        Dumper=_MatlabStyleDumper,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=False,
        width=80,
    )


def WriteYaml(file_name: str | Path, data: Any) -> None:
    """Write MATLAB-style structs and NumPy values to a YAML file."""

    started = profile_start()
    path = Path(file_name)
    payload = format_matlab_yaml(data)
    write_artifact_text(
        path,
        payload,
        media_type="application/yaml; charset=utf-8",
    )
    record_profile_event(
        "artifact_write",
        started,
        artifact_kind="yaml",
        path=str(path),
        bytes=len(payload.encode("utf-8")),
    )


def ReadYaml(file_name: str | Path) -> Any:
    """Read a YAML file into built-in Python containers."""

    with Path(file_name).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _to_yaml_plain(value: Any, *, numpy_arrays: bool = True) -> Any:
    if isinstance(value, Mapping):
        items = {
            str(key): _to_yaml_plain(item, numpy_arrays=numpy_arrays)
            for key, item in value.items()
        }
        if items and all(_is_yaml_scalar(item) for item in items.values()):
            return _FlowMap(items)
        return items
    if isinstance(value, np.ndarray):
        return _array_to_yaml_plain(value) if numpy_arrays else str(value)
    if isinstance(value, np.generic):
        return _to_yaml_plain(value.item(), numpy_arrays=numpy_arrays)
    if isinstance(value, complex):
        return _FlowMap({"real": float(value.real), "imag": float(value.imag)})
    if isinstance(value, list):
        return _sequence_to_yaml_plain(value, numpy_arrays=numpy_arrays)
    if isinstance(value, tuple):
        return _sequence_to_yaml_plain(value, numpy_arrays=numpy_arrays)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return float(value)
    if isinstance(value, (str, float)) or value is None:
        return value
    return str(value)


def _array_to_yaml_plain(value: np.ndarray) -> Any:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return _to_yaml_plain(arr.item())
    if arr.size == 0:
        return _FlowSeq()
    # yamlmatlab's WriteYaml treats a one-element ordinary numeric array as
    # a scalar (java.lang.Double), regardless of its row/column shape.
    if arr.size == 1:
        return _to_yaml_plain(arr.reshape(-1)[0])
    return _sequence_to_yaml_plain(arr.tolist())


def _sequence_to_yaml_plain(value: Iterable[Any], *, numpy_arrays: bool = True) -> Any:
    items = [_to_yaml_plain(item, numpy_arrays=numpy_arrays) for item in value]
    if not items or all(_is_yaml_scalar(item) for item in items):
        return _FlowSeq(items)
    return items


def _is_yaml_scalar(value: Any) -> bool:
    return isinstance(value, (str, bool, int, float)) or value is None
