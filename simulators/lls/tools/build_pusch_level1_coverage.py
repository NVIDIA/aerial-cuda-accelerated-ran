#!/usr/bin/env python3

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

"""Build the deterministic PUSCH Level-1 closure ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from aerial_lls.pusch.gentv_catalog import DAILY_GENTV_CASES

GATES = (
    "donor_manifest",
    "typed_resolution",
    "gpu_tx",
    "gpu_channel",
    "received_iq",
    "gpu_rx",
    "ue_cuphy_artifact",
    "gnb_cuphy_artifact",
    "fapi_artifact",
    "matlab_compliance",
    "cli_contract",
)
COMPLIANCE_NOT_APPLICABLE = frozenset(
    {
        *range(7251, 7258),
        *range(7324, 7327),
        *range(7354, 7358),
        7710,
        7711,
        7713,
        7895,
        7897,
        7898,
        7899,
        7910,
    }
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.catalog.read_bytes()
    catalog = json.loads(raw)
    daily = set(DAILY_GENTV_CASES)
    cases = {}
    for case_id, manifest in catalog.items():
        migrated = int(case_id) in daily
        gates = {
            gate: "pass"
            if migrated
            or gate
            in {
                "donor_manifest",
                "typed_resolution",
            }
            else "open"
            for gate in GATES
        }
        if int(case_id) in COMPLIANCE_NOT_APPLICABLE:
            gates["matlab_compliance"] = "not_applicable"
        cases[case_id] = {
            "disabled": bool(manifest["disabled"]),
            "gates": gates,
        }
    if args.evidence is not None:
        evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
        for family in evidence["families"]:
            selected: set[int] = set()
            for selection in family["case_ranges"]:
                start, separator, end = selection.partition("-")
                if separator:
                    selected.update(range(int(start), int(end) + 1))
                else:
                    selected.add(int(start))
            unknown = sorted(selected - {int(case) for case in cases})
            if unknown:
                raise ValueError(
                    f"evidence family {family['name']} has unknown cases: {unknown}"
                )
            unknown_gates = sorted(set(family["gates"]) - set(GATES))
            if unknown_gates:
                raise ValueError(
                    f"evidence family {family['name']} has unknown gates: "
                    f"{unknown_gates}"
                )
            for case_id in selected:
                for gate in family["gates"]:
                    if cases[str(case_id)]["gates"][gate] != "not_applicable":
                        cases[str(case_id)]["gates"][gate] = "pass"
    output = {
        "schema": "lls.pusch_level1_coverage.v1",
        "catalog_sha256": hashlib.sha256(raw).hexdigest(),
        "case_count": len(catalog),
        "pdu_count": sum(
            len(manifest["configuration"]["pusch_all"]) for manifest in catalog.values()
        ),
        "cases": cases,
    }
    args.output.write_text(
        json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
