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

"""Compatibility dispatcher for channel-owned downlink PDU builders."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aerial_lls.pdcch.dci import DciMessage, DciPayload


_BUILDERS = {
    "ssb": ("aerial_lls.ssb.pdu", "build_ssb_pdu"),
    "pdcch": ("aerial_lls.pdcch.pdu", "build_pdcch_pdu"),
    "pdsch": ("aerial_lls.pdsch.pdu", "build_pdsch_pdu"),
    "csirs": ("aerial_lls.csirs.pdu", "build_csirs_pdu"),
    "bfw": ("aerial_lls.bfw.pdu", "build_bfw_pdu"),
}


def build_downlink_pdu(
    mac: Any,
    pdu_type: str,
    alloc_index: int,
    *,
    generate_payload: bool = True,
    rb_count_policy: str = "gnb",
    semantic_dci: Sequence[DciMessage | DciPayload] | None = None,
) -> Any:
    try:
        module, name = _BUILDERS[pdu_type]
    except KeyError:
        return []
    builder = getattr(importlib.import_module(module), name)
    options: dict[str, Any] = {"generate_payload": generate_payload}
    if pdu_type == "pdsch":
        options["rb_count_policy"] = rb_count_policy
    if semantic_dci is not None:
        if pdu_type != "pdcch":
            raise ValueError("semantic_dci is only supported for pdcch")
        options["semantic_dci"] = semantic_dci
    return builder(mac, alloc_index, **options)


__all__ = ["build_downlink_pdu"]
