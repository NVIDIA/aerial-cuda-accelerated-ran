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

"""Code-free JSON value codec for immutable runtime blueprints."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from aerial_lls.interop.matlab.payload import MatlabRngStream as LegacyRngStream
from aerial_lls.interop.matlab.structure import MatlabStruct

_TYPE = "__lls_type__"


def encode_declarative_snapshot(value: Any) -> Any:
    """Encode accepted values without pickle or executable type metadata."""

    if isinstance(value, LegacyRngStream):
        return {
            _TYPE: "rng",
            "seed": int(value.seed),
            "generator": str(value.generator),
            "offset": int(value.offset),
        }
    if type(value).__name__ == "MatlabRngStream":
        return {
            _TYPE: "rng",
            "seed": int(value.seed),
            "generator": "threefry",
            "offset": int(value.offset),
        }
    if isinstance(value, Mapping):
        return {
            _TYPE: "struct",
            "fields": {
                str(name): encode_declarative_snapshot(item)
                for name, item in value.items()
            },
        }
    if isinstance(value, (list, tuple)):
        return [encode_declarative_snapshot(item) for item in value]
    if isinstance(value, np.ndarray):
        return {
            _TYPE: "ndarray",
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "values": encode_declarative_snapshot(value.reshape(-1).tolist()),
        }
    if isinstance(value, np.generic):
        return encode_declarative_snapshot(value.item())
    if isinstance(value, complex):
        return {_TYPE: "complex", "real": value.real, "imag": value.imag}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"unsupported declarative snapshot value {type(value)!r}")


def decode_declarative_snapshot(value: Any) -> Any:
    if isinstance(value, list):
        return [decode_declarative_snapshot(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get(_TYPE)
    if kind == "complex":
        return complex(float(value["real"]), float(value["imag"]))
    if kind == "rng":
        stream = LegacyRngStream(int(value["seed"]), generator=str(value["generator"]))
        stream.offset = int(value["offset"])
        return stream
    if kind == "ndarray":
        decoded = decode_declarative_snapshot(value["values"])
        return np.asarray(decoded, dtype=np.dtype(value["dtype"])).reshape(
            tuple(int(item) for item in value["shape"])
        )
    if kind == "struct":
        fields = value.get("fields")
        if not isinstance(fields, dict):
            raise ValueError("declarative snapshot struct has invalid fields")
        return MatlabStruct(
            {
                str(name): decode_declarative_snapshot(item)
                for name, item in fields.items()
            }
        )
    raise ValueError(f"unknown declarative snapshot value tag {kind!r}")


__all__ = ["decode_declarative_snapshot", "encode_declarative_snapshot"]
