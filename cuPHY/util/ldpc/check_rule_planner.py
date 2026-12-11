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

"""Compare the C++ rule planner (test_mixed_rule_planner --dump) with the Python sequential-fill planner.

Rule: per_z for ALGO 201/204, zbin32 for ALGO 202/203/205, max_merge for ALGO 211/212.
Above 16 CBs per TB, every group uses per_z.
Inputs: each full group, and each <case>/<group>/configs.json under --subsets ([[p, Z], ...]
or [[Z, p], ...]), at 1, 4 and 16 CBs; also each case with all its groups in one call.
The bin IDs must be equal. Order z: groups in GROUPS order, nodes in sequential-fill order.
Order blocks: the same bins renumbered heaviest first by sum ceil(CBs / 2), ties in z order.
"""

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_mixed_group import GROUPS, group_tbs  # noqa: E402
from mixed_plan_strategies import fill, strategy_key  # noqa: E402

LOADS = (1, 4, 16)
ORDERS = ("z", "blocks")
HEAVY_LOAD = 16  # ldpc2::rule_heavy_load_codewords


def strategy(group: str, cbs: int) -> str:
    if GROUPS[group][0] in (201, 204) or cbs > HEAVY_LOAD:
        return "per_z"
    return "zbin32" if GROUPS[group][0] in (202, 203, 205) else "max_merge"


def oriented(group: str, pairs: list[list[int]], pair_order: str = "auto") -> list[tuple[int, int]]:
    """Return (Z, p) TBs; automatic detection rejects ambiguous pair orders."""
    legal = set(group_tbs(group, None, None))
    candidates = {"pz": sorted((b, a) for a, b in pairs), "zp": sorted((a, b) for a, b in pairs)}
    valid = [tbs for order, tbs in candidates.items() if (pair_order == "auto" or pair_order == order)
             and all(tb in legal for tb in tbs)]
    if not valid:
        raise SystemExit(f"{group}: configs outside the group")
    if any(tbs != valid[0] for tbs in valid):
        raise SystemExit(f"{group}: ambiguous configs; specify --pair-order pz or zp")
    return valid[0]


def by_blocks(ids: list[int], cbs: int) -> list[int]:
    """Renumber z-order bin IDs heaviest first, keeping fill-order ties."""
    blocks = [0] * (max(ids) + 1)
    for b in ids:
        blocks[b] += (cbs + 1) // 2
    rank = {b: k for k, b in enumerate(sorted(range(len(blocks)), key=lambda b: (-blocks[b], b)))}
    return [rank[b] for b in ids]


def compare(binary: str, case: dict[str, list[tuple[int, int]]], cbs: int, order: str) -> int:
    """Differences between the C++ bin IDs and the Python plan for one call."""
    lines, expected = [], []
    for group, tbs in case.items():
        bg = GROUPS[group][1]
        key = strategy_key(group, strategy(group, cbs))
        parts: dict = {}
        for tb in sorted(tbs):
            parts.setdefault(key(tb), []).append(tb)
        nodes = [node for k in sorted(parts) for node in fill(parts[k])]
        positions: defaultdict[tuple[int, int], deque[int]] = defaultdict(deque)
        for i, tb in enumerate(tbs):
            positions[tb].append(i)
        ids = [0] * len(tbs)
        for b, node in enumerate(nodes):
            for tb in node:
                ids[positions[tb].popleft()] = b
        offset = max(expected, default=-1) + 1
        expected += [offset + i for i in ids]
        lines += [f"{z} {p} {bg} {22 if bg == 1 else 10} {cbs}" for z, p in tbs]
    if order == "blocks":
        expected = by_blocks(expected, cbs)
    out = subprocess.run([binary, "--dump", order], input="\n".join(lines) + "\n", capture_output=True, text=True,
                         check=True)
    got = [int(v) for v in out.stdout.split()]
    return sum(a != b for a, b in zip(got, expected)) + abs(len(got) - len(expected))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", required=True, help="test_mixed_rule_planner path")
    parser.add_argument("--subsets", type=Path, help="directory of <case>/<group>/configs.json")
    parser.add_argument("--pair-order", choices=("auto", "pz", "zp"), default="auto",
                        help="configs.json pair order (default: detect, reject ambiguous inputs)")
    args = parser.parse_args()
    cases = {f"full {g}": {g: group_tbs(g, None, None)} for g in GROUPS}
    cases["sparse fill"] = {
        "205-a": [(z, 4) for z in (32, 36, 40, 44, 48, 52, 56, 60)] +
                 [(z, p) for z in (64, 72) for p in range(4, 22)]}
    cases["repeated configs"] = {"201": [(64, 4)] * 40}
    cases["interleaved repeated configs"] = {"201": [(128, 8), (64, 4)] * 40}
    cases["full sweep"] = {g: group_tbs(g, None, None) for g in GROUPS}
    for path in sorted(d for d in args.subsets.iterdir() if d.is_dir()) if args.subsets else []:
        groups = {g: oriented(g, json.loads((path / g / "configs.json").read_text()), args.pair_order)
                  for g in GROUPS if (path / g / "configs.json").exists()}
        cases |= {f"{path.name} {g}": {g: tbs} for g, tbs in groups.items()}
        cases[f"{path.name} all groups"] = groups
    calls = differences = 0
    for name, case in cases.items():
        for cbs in LOADS:
            for order in ORDERS:
                diff = compare(args.bin, case, cbs, order)
                calls += 1
                differences += diff
                if diff:
                    print(f"{name} {cbs} CB {order}: {diff} differences")
    print(f"{len(cases)} cases x {len(LOADS)} loads x {len(ORDERS)} orders = {calls} calls, {differences} differences")
    sys.exit(1 if differences else 0)


if __name__ == "__main__":
    main()
