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

"""PUSCH GenTV registration and case provenance."""

from __future__ import annotations

from dataclasses import dataclass

from .config_catalog import (
    DFT_GENTV_CASE_IDS,
    DFT_GENTV_SOURCE_SHA256,
    dft_gentv_cfg_row,
    dft_gentv_manifest,
    gentv_case_ids,
)


@dataclass(frozen=True, slots=True)
class PuschGentvRegistration:
    case_id: int
    authored_source: str


def gentv_registrations() -> tuple[PuschGentvRegistration, ...]:
    """Build the live inventory from the PUSCH CFG table."""
    entries = [
        PuschGentvRegistration(
            case_id, "lls.dft" if case_id in DFT_GENTV_CASE_IDS else "LLS"
        )
        for case_id in gentv_case_ids()
    ]
    ids = [entry.case_id for entry in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("PUSCH GenTV providers register duplicate case IDs")
    return tuple(sorted(entries, key=lambda entry: entry.case_id))


def registered_gentv_case_ids() -> tuple[int, ...]:
    """Select every authored PUSCH case for GenTV and TX compliance."""
    return tuple(entry.case_id for entry in gentv_registrations())


__all__ = [
    "DFT_GENTV_CASE_IDS",
    "DFT_GENTV_SOURCE_SHA256",
    "PuschGentvRegistration",
    "dft_gentv_cfg_row",
    "dft_gentv_manifest",
    "gentv_registrations",
    "registered_gentv_case_ids",
]
