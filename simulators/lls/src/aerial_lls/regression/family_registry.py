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

"""Authoritative registry of direct semantic testcase families."""

from __future__ import annotations

from aerial_lls.bfw.catalogs.cases import BFW_TEST_FAMILY
from aerial_lls.catalogs.mixed_downlink.cases import DLMIX_TEST_FAMILY
from aerial_lls.catalogs.mixed_uplink.cases import ULMIX_TEST_FAMILY
from aerial_lls.csirs.catalogs.cases import CSIRS_TEST_FAMILY
from aerial_lls.pdcch.catalogs.cases import PDCCH_TEST_FAMILY
from aerial_lls.pdsch.catalogs.cases import PDSCH_TEST_FAMILY
from aerial_lls.prach.catalogs.cases import PRACH_TEST_FAMILY
from aerial_lls.pucch.catalogs.cases import PUCCH_TEST_FAMILY
from aerial_lls.pusch.catalogs.cases import PUSCH_TEST_FAMILY
from aerial_lls.srs.catalogs.cases import SRS_TEST_FAMILY
from aerial_lls.ssb.catalogs.cases import SSB_TEST_FAMILY

DIRECT_TEST_FAMILIES = {
    family.family: family
    for family in (
        SSB_TEST_FAMILY,
        PDCCH_TEST_FAMILY,
        PDSCH_TEST_FAMILY,
        CSIRS_TEST_FAMILY,
        PRACH_TEST_FAMILY,
        PUCCH_TEST_FAMILY,
        PUSCH_TEST_FAMILY,
        SRS_TEST_FAMILY,
        DLMIX_TEST_FAMILY,
        ULMIX_TEST_FAMILY,
        BFW_TEST_FAMILY,
    )
}

if len(DIRECT_TEST_FAMILIES) != 11:
    raise RuntimeError("direct testcase family names must be unique")


def semantic_family(name: str):
    """Return one registered workload-neutral semantic family."""

    try:
        return DIRECT_TEST_FAMILIES[str(name)]
    except KeyError as error:
        raise ValueError(f"unknown semantic testcase family {name!r}") from error


__all__ = ["DIRECT_TEST_FAMILIES", "semantic_family"]
