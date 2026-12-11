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

"""Canonical, fail-closed prepared-plan signatures."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import torch

from .policy import ExecutionPolicy


def _canonical_signature_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate string mapping keys and recursively normalize values in sorted-key order."""
    if not all((isinstance(key, str) for key in value)):
        raise TypeError("plan-signature mapping keys must be strings")
    return {key: _canonical(value[key]) for key in sorted(value)}


def _canonical(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("plan signatures reject non-finite floating values")
        return {"float": value.hex()}
    if isinstance(value, complex):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError("plan signatures reject non-finite complex values")
        return {"complex": [value.real.hex(), value.imag.hex()]}
    if isinstance(value, Enum):
        return _canonical(value.value)
    if isinstance(value, (torch.dtype, torch.device, Path)):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _canonical(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return _canonical_signature_mapping(value)
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    raise TypeError(
        f"unsupported plan-signature value: {type(value).__module__}."
        f"{type(value).__qualname__}"
    )


@dataclass(frozen=True, slots=True)
class PlanSignature:
    """Complete immutable identity for a prepared numerical plan."""

    schema: str
    workflow: str
    policy_fingerprint: tuple[str, ...]
    configuration_sha256: str

    @classmethod
    def create(
        cls,
        workflow: str,
        configuration: object,
        policy: ExecutionPolicy,
        *,
        schema: str = "lls.plan-signature.v1",
    ) -> PlanSignature:
        if not workflow:
            raise ValueError("plan-signature workflow must not be empty")
        payload = json.dumps(
            _canonical(configuration),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        fingerprint = tuple(str(value) for value in policy.fingerprint)
        return cls(
            schema=schema,
            workflow=workflow,
            policy_fingerprint=fingerprint,
            configuration_sha256=hashlib.sha256(payload).hexdigest(),
        )

    @property
    def cache_key(self) -> str:
        payload = json.dumps(
            {
                "schema": self.schema,
                "workflow": self.workflow,
                "policy": self.policy_fingerprint,
                "configuration": self.configuration_sha256,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
