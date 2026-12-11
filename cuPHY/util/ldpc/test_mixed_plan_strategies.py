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

"""Checks for mixed_plan_strategies.py. Run: python3 test_mixed_plan_strategies.py"""

import contextlib
from functools import lru_cache
import io
import itertools
from pathlib import Path
import random
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_mixed_group as driver  # noqa: E402
import mixed_plan_strategies as mps  # noqa: E402
import check_rule_planner as checker  # noqa: E402

# Minimum launches per full group (q1-counts per_group_counts.csv, true_min).
Q1_MIN = {"201": 8, "202": 10, "203": 12, "204-lowZ": 9, "204-highZ": 2, "205-a": 17, "205-b": 8,
          "205-c": 12, "211": 7, "212-a": 7, "212-b": 7, "212-c": 7, "212-d": 7}
STRATEGIES = (*mps.BASE_STRATEGIES, "dedicated_z")


def driver_plan(name: str, tbs: list[mps.TB]) -> list[list[mps.TB]]:
    with contextlib.redirect_stderr(io.StringIO()):
        return driver.plan_nodes(name, tbs)


def test_driver_self_check() -> None:
    for group in driver.GROUPS:
        tbs = driver.group_tbs(group, None, None)
        for name in ("max_merge", "per_z"):
            assert mps.plan(group, name, tbs) == driver_plan(name, tbs), (group, name)
        assert len(mps.plan(group, "max_merge", tbs)) == Q1_MIN[group], group


def test_all_strategies_valid() -> None:
    for group in driver.GROUPS:
        tbs = driver.group_tbs(group, None, None)
        for name in STRATEGIES:
            ded = [max(z for z, _ in tbs)] if name == "dedicated_z" else None
            nodes = mps.plan(group, name, tbs, ded)
            mps.validate(group, name, tbs, nodes, ded)
            driver.to_ids(tbs, nodes)  # the driver's own limit check


def brute_feasible(sizes: tuple[int, ...], k: int, cap: int, slots: int) -> bool:
    """Independent check: split every class over k bins in all ways."""
    @lru_cache(maxsize=None)
    def rec(i: int, bins: tuple[tuple[int, int], ...]) -> bool:
        if i == len(sizes):
            return True
        for split in itertools.product(range(sizes[i] + 1), repeat=k):
            if sum(split) != sizes[i]:
                continue
            new = []
            for (t, z), s in zip(bins, split):
                if s and (t + s > cap or z + 1 > slots):
                    break
                new.append((t + s, z + (s > 0)))
            else:
                if rec(i + 1, tuple(sorted(new))):
                    return True
        return False
    return rec(0, tuple((0, 0) for _ in range(k)))


def test_min_nodes_vs_brute_force() -> None:
    rng = random.Random(1)
    for _ in range(300):
        cap, slots = rng.choice([(5, 3), (6, 2), (4, 3), (7, 4)])
        sizes = [rng.randint(1, cap) for _ in range(rng.randint(1, 6))]
        k = mps.min_nodes(sizes, cap, slots)
        assert brute_feasible(tuple(sizes), k, cap, slots), (sizes, cap, slots, k)
        assert k == 1 or not brute_feasible(tuple(sizes), k - 1, cap, slots), (sizes, cap, slots, k)


def test_hard_cases_vs_brute_force() -> None:
    # Cases where the minimum is above the lower bound; the packer must use the exact path.
    rng, hard = random.Random(4), 0
    while hard < 30:
        cap, slots = rng.choice([(5, 3), (6, 2), (4, 3), (6, 3)])
        sizes = [rng.choice([1, 1, cap - 1, cap]) for _ in range(rng.randint(3, 7))]
        k = mps.min_nodes(sizes, cap, slots)
        if k == mps.lower_bound(sizes, cap, slots):
            continue
        hard += 1
        assert brute_feasible(tuple(sizes), k, cap, slots) and not brute_feasible(tuple(sizes), k - 1, cap, slots)
        tbs = [(z, p) for z, s in enumerate(sizes) for p in range(s)]
        nodes = mps.pack(tbs, cap, slots)
        assert len(nodes) == k and sorted(tb for n in nodes for tb in n) == sorted(tbs)
        assert all(1 <= len(n) <= cap and len({z for z, _ in n}) <= slots for n in nodes)


def test_pack_small_limits() -> None:
    rng = random.Random(2)
    for _ in range(300):
        cap, slots = rng.choice([(5, 3), (6, 2), (4, 3), (7, 4)])
        tbs = [(z, p) for z in range(rng.randint(1, 6)) for p in range(rng.randint(1, cap))]
        nodes = mps.pack(tbs, cap, slots)
        assert sorted(tb for n in nodes for tb in n) == sorted(tbs)
        assert all(1 <= len(n) <= cap and len({z for z, _ in n}) <= slots for n in nodes)
        sizes = [sum(1 for t in tbs if t[0] == z) for z in {z for z, _ in tbs}]
        assert len(nodes) == mps.min_nodes(sizes, cap, slots)


def test_fill_not_minimal_case() -> None:
    # 205-a: 8 Z with 1 TB, then 2 Z with 18 TBs. The Z-order fill needs 3 nodes; 2 are enough.
    zs = [32, 36, 40, 44, 48, 52, 56, 60]
    tbs = [(z, 4) for z in zs] + [(z, p) for z in (64, 72) for p in range(4, 22)]
    assert len(driver_plan("max_merge", sorted(tbs))) == 3
    nodes = mps.plan("205-a", "max_merge", tbs)
    mps.validate("205-a", "max_merge", tbs, nodes)
    assert len(nodes) == 2


def test_204_lowz_gap() -> None:
    # q1-counts: one Z with 12 configs and 23 Z with 3 configs needs 4 launches (bound 3).
    zs = [z for z in driver.LEGAL_Z if 32 <= z < 256]
    tbs = [(zs[0], p) for p in range(35, 47)] + [(z, p) for z in zs[1:] for p in (35, 36, 37)]
    nodes = mps.plan("204-lowZ", "max_merge", tbs)
    mps.validate("204-lowZ", "max_merge", tbs, nodes)
    assert len(nodes) == 4


def test_random_subsets() -> None:
    rng = random.Random(3)
    for _ in range(200):
        group = rng.choice(list(driver.GROUPS))
        full = driver.group_tbs(group, None, None)
        tbs = sorted(rng.sample(full, rng.randint(1, len(full))))
        text = ",".join(f"{p}:{z}" for z, p in tbs)
        assert mps.group_input(group, mps.parse_subset(text)) == tbs
        for name in STRATEGIES:
            ded = sorted(rng.sample(sorted({z for z, _ in tbs}), 1)) if name == "dedicated_z" else None
            nodes = mps.plan(group, name, tbs, ded)
            mps.validate(group, name, tbs, nodes, ded)
        assert len(mps.plan(group, "max_merge", tbs)) <= len(driver_plan("max_merge", tbs))


def test_zbin32_keys() -> None:
    assert [mps.zbin32(z)[1] for z in (32, 36, 64, 72, 384)] == [1, 2, 2, 3, 12]
    # Z < 32: codeword pairs per 32-lane CTA, 32 // Z.
    assert len({mps.zbin32(z) for z in driver.LEGAL_Z if z < 32}) == 9
    assert mps.zbin32(7) == mps.zbin32(8) and mps.zbin32(18) == mps.zbin32(30) != mps.zbin32(16)


def test_subset_pair_order() -> None:
    assert checker.oriented("211", [[8, 4]], "zp") == [(8, 4)]
    assert checker.oriented("211", [[8, 4]], "pz") == [(4, 8)]
    assert checker.oriented("201", [[4, 32]]) == [(32, 4)]
    assert checker.oriented("211", [[8, 8]]) == [(8, 8)]
    for pairs in ([[8, 4]], [[999, 999]]):
        try:
            checker.oriented("211", pairs)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"accepted ambiguous or invalid subset: {pairs}")


def test_write_plans_preserves_order() -> None:
    tbs = [(z, p) for z in (32, 72) for p in range(4, 22)]
    plans = mps.all_plans("205-a", tbs, ["per_z", "dedicated_z"], [72])
    # The same order can still be deduplicated.
    plans["max_merge"] = plans["per_z"]
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory)
        rows = mps.write_plans("205-a", tbs, plans, out)
        assert [row["same_as"] for row in rows] == ["", "", "per_z"]
        assert (out / "per_z.json").read_text() != (out / "dedicated_z72.json").read_text()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"pass {name}")
