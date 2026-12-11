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

"""Merge plans for one LDPC config group, as bench_mixed_group.py --plan-json files.

A strategy splits the TBs of a group into parts. TBs of different parts never
share a node. Each part is packed into the minimum number of nodes under the
per-launch limits: at most 32 TBs and 8 distinct Z per node. The group already
fixes the ALGO, Kb, p band and, for ALGO 204, the side of Z = 256.

Strategies (TBs with the same key share a part):
  max_merge      one part
  per_z          Z
  zbin32         CTA shape of Z. Z >= 32: ceil(Z/32), the warps of a blockDim = Z
                 CTA, so the bins are Z in (0,32], (32,64], ... Z < 32 (ALGO 211/212,
                 one 32-lane CTA for all Z): 32 // Z, the codeword pairs in one CTA.
  psubK          (p - p_lo) // K: K consecutive p values, from the low end of the
                 group band (K = 2, 4, 8)
  zbin32_psubK   both keys
  dedicated_z    Z for each listed Z, one shared part for the other Z

Packing: the driver's max_merge fill (Z order) when it reaches the minimum
node count of the part; otherwise the exact component packer of the Q1 count
(classes = Z, a class can span nodes).

Output (--out-dir): <strategy>.json per strategy, a list of nodes in launch
order, each a list of [Z, p]. The driver uses the file stem as the plan name.
A plan equal to an earlier plan is not written; manifest.csv names it.
"""

import argparse
from collections.abc import Callable, Iterator
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_mixed_group import GROUPS, TB_CAP, Z_CAP, group_tbs  # noqa: E402

TB = tuple[int, int]  # (Z, p), the driver's order
PSUB_K = (2, 4, 8)
BASE_STRATEGIES = ("max_merge", "per_z", "zbin32", *(f"psub{k}" for k in PSUB_K),
                   *(f"zbin32_psub{k}" for k in PSUB_K))


# ------------------------------------------------------------------ exact packing (port of q1_counts.py)
# A component = a set of Z classes packed together into b nodes. It fits if and
# only if it has at most (slots-1)*b + 1 classes and at most cap*b TBs
# (q1-counts RESULT.md, section 5).
def _fits(classes: int, tbs: int, b: int, cap: int, slots: int) -> bool:
    return classes <= (slots - 1) * b + 1 and tbs <= cap * b


def _partitions(k: int, largest: int | None = None) -> Iterator[tuple[int, ...]]:
    """Partitions of k, parts nonincreasing."""
    largest = k if largest is None else largest
    if k == 0:
        yield ()
        return
    for first in range(min(k, largest), 0, -1):
        for rest in _partitions(k - first, first):
            yield (first,) + rest


def _assign(sizes: list[int], parts: tuple[int, ...], cap: int, slots: int) -> list[int] | None:
    """Component index per class (sizes nonincreasing), or None. DFS with a failure memo."""
    m, n = len(parts), len(sizes)
    acap = [(slots - 1) * b + 1 for b in parts]
    tcap = [cap * b for b in parts]
    suffix = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix[i] = suffix[i + 1] + sizes[i]
    owner = [0] * n
    failed = set()

    def rec(i: int, state: list[tuple[int, int, int]]) -> bool:  # state: (b, classes, tbs)
        if i == n:
            return True
        key = (i, tuple(sorted(state)))
        if key in failed:
            return False
        left = n - i
        free = [acap[j] - state[j][1] for j in range(m)]
        total_free = sum(free)
        ok = total_free >= left and \
            sum(tcap[j] - state[j][2] for j in range(m) if free[j] > 0) >= suffix[i]
        for j in range(m):
            # Component j must take at least `forced` more classes, at least the smallest ones.
            forced = left - (total_free - free[j])
            if ok and forced > 0 and state[j][2] + suffix[n - forced] > tcap[j]:
                ok = False
        if ok:
            tried = set()
            for j in range(m):
                if state[j] in tried:
                    continue
                tried.add(state[j])
                b, a, t = state[j]
                if free[j] > 0 and t + sizes[i] <= tcap[j]:
                    owner[i] = j
                    nxt = list(state)
                    nxt[j] = (b, a + 1, t + sizes[i])
                    if rec(i + 1, nxt):
                        return True
        failed.add(key)
        return False

    return owner if rec(0, [(b, 0, 0) for b in parts]) else None


def components(sizes: list[int], k: int, cap: int = TB_CAP, slots: int = Z_CAP) -> list[tuple[int, list[int]]] | None:
    """Split classes (sizes nonincreasing) into components (b, class indices) with sum b <= k; None if impossible."""
    n, total = len(sizes), sum(sizes)
    if n == 0:
        return []
    if k <= 0 or total > cap * k or n > slots * k:
        return None
    if _fits(n, total, k, cap, slots):
        return [(k, list(range(n)))]
    for used in range(1, k + 1):
        for parts in _partitions(used):
            if len(parts) < 2 or sum((slots - 1) * b + 1 for b in parts) < n or cap * used < total:
                continue
            owner = _assign(sizes, parts, cap, slots)
            if owner is not None:
                return [(b, [i for i in range(n) if owner[i] == j]) for j, b in enumerate(parts)]
    return None


def lower_bound(sizes: list[int], cap: int = TB_CAP, slots: int = Z_CAP) -> int:
    return max(math.ceil(sum(sizes) / cap), math.ceil(len(sizes) / slots)) if sizes else 0


def min_nodes(sizes: list[int], cap: int = TB_CAP, slots: int = Z_CAP) -> int:
    """Minimum node count for Z classes of these sizes."""
    sizes = sorted((s for s in sizes if s > 0), reverse=True)
    k = lower_bound(sizes, cap, slots)
    while components(sizes, k, cap, slots) is None:
        k += 1
    return k


def _path_pack(classes: list[tuple[int, list[TB]]], b: int, cap: int, slots: int) -> list[list[TB]]:
    """b nodes for one component (q1_counts.path_pack). Needs _fits(classes, TBs, b)."""
    rem = [(z, list(tbs)) for z, tbs in classes if tbs]
    assert _fits(len(rem), sum(len(t) for _, t in rem), b, cap, slots)
    nodes = []
    while b > 1 and rem:
        a, total = len(rem), sum(len(t) for _, t in rem)
        need = total - cap * (b - 1)  # TBs this node must take
        size = lambda i: len(rem[i][1])  # noqa: E731
        big = max(range(a), key=size)
        others = sorted((i for i in range(a) if i != big), key=size)
        wmin = max(0, a - (slots - 1) * b + (slots - 2))
        wmax = min(slots - 1, len(others))
        # Walk the whole-class sets: wmin smallest, grow to wmax, then swap toward the largest.
        chosen_set = list(others[:wmin])
        states = [list(chosen_set)]
        for i in others[wmin:wmax]:
            chosen_set.append(i)
            states.append(list(chosen_set))
        outside = [i for i in others if i not in chosen_set]
        while outside:
            out = outside.pop()
            small = min(chosen_set, key=size) if chosen_set else None
            if small is None or size(out) <= size(small):
                break
            chosen_set.remove(small)
            chosen_set.append(out)
            states.append(list(chosen_set))
        chosen = next((st for st in states if need - size(big) <= sum(map(size, st)) <= cap), None)
        assert chosen is not None, "path_pack walk failed"
        take = max(0, need - sum(map(size, chosen)))
        node = [tb for i in chosen for tb in rem[i][1]] + rem[big][1][:take]
        rem[big] = (rem[big][0], rem[big][1][take:])
        rem = [rem[i] for i in range(a) if i not in chosen and rem[i][1]]
        nodes.append(node)
        b -= 1
    last = [tb for _, tbs in rem for tb in tbs]
    if last:
        nodes.append(last)
    return nodes


# ------------------------------------------------------------------ packing of one part
def _zs(node: list[TB]) -> set[int]:
    return {z for z, _ in node}


def fill(tbs: list[TB], cap: int = TB_CAP, slots: int = Z_CAP) -> list[list[TB]]:
    """The driver's max_merge fill: TBs in (Z, p) order, new node at the TB or Z limit."""
    nodes: list[list[TB]] = []
    for tb in sorted(tbs):
        if not nodes or len(nodes[-1]) == cap or (tb[0] not in _zs(nodes[-1]) and len(_zs(nodes[-1])) == slots):
            nodes.append([])
        nodes[-1].append(tb)
    return nodes


def pack(tbs: list[TB], cap: int = TB_CAP, slots: int = Z_CAP) -> list[list[TB]]:
    """Minimum-node packing of one part."""
    nodes = fill(tbs, cap, slots)
    by_z: dict[int, list[TB]] = {}
    for tb in sorted(tbs):
        by_z.setdefault(tb[0], []).append(tb)
    classes = sorted(by_z.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    sizes = [len(t) for _, t in classes]
    if len(nodes) == lower_bound(sizes, cap, slots):
        return nodes
    k = min_nodes(sizes, cap, slots)
    if len(nodes) == k:
        return nodes
    exact = []
    for b, idx in components(sizes, k, cap, slots):
        exact += _path_pack([classes[i] for i in idx], b, cap, slots)
    exact = sorted(sorted(node) for node in exact)
    assert len(exact) == k, (len(exact), k)
    return exact


# ------------------------------------------------------------------ strategies
def zbin32(z: int) -> tuple[int, int]:
    """CTA shape class; sorts in ascending Z."""
    return (1, -(-z // 32)) if z >= 32 else (0, -(32 // z))


def strategy_key(group: str, strategy: str, dedicated: list[int] | None = None) -> Callable[
        [TB], int | tuple[int, int] | tuple[tuple[int, int], int]]:
    """Part key of a TB (Z, p) for a strategy name."""
    p_lo = GROUPS[group][2]
    if strategy == "max_merge":
        return lambda tb: 0
    if strategy == "per_z":
        return lambda tb: tb[0]
    if strategy == "zbin32":
        return lambda tb: zbin32(tb[0])
    if strategy.startswith("psub"):
        k = int(strategy[4:])
        return lambda tb: (tb[1] - p_lo) // k
    if strategy.startswith("zbin32_psub"):
        k = int(strategy[11:])
        return lambda tb: (zbin32(tb[0]), (tb[1] - p_lo) // k)
    if strategy.startswith("dedicated_z"):
        chosen = set(dedicated or [])
        return lambda tb: (0, tb[0]) if tb[0] in chosen else (1, 0)
    raise ValueError(strategy)


def dedicated_name(zs: list[int]) -> str:
    return "dedicated_z" + "_".join(map(str, sorted(zs)))


def plan(group: str, strategy: str, tbs: list[TB], dedicated: list[int] | None = None) -> list[list[TB]]:
    """Nodes in launch order: parts in key order, nodes of a part in pack order."""
    key = strategy_key(group, strategy, dedicated)
    parts: dict = {}
    for tb in sorted(tbs):
        parts.setdefault(key(tb), []).append(tb)
    return [node for k in sorted(parts) for node in pack(parts[k])]


def validate(group: str, strategy: str, tbs: list[TB], nodes: list[list[TB]],
             dedicated: list[int] | None = None) -> None:
    """Raise ValueError unless the plan covers each TB once, keeps every limit and is minimal per part."""
    algo = GROUPS[group][0]
    legal = set(group_tbs(group, None, None))
    flat = [tb for node in nodes for tb in node]
    if len(flat) != len(set(flat)) or sorted(flat) != sorted(tbs):
        raise ValueError(f"{group} {strategy}: TBs missing or duplicated")
    key = strategy_key(group, strategy, dedicated)
    count: dict = {}
    for i, node in enumerate(nodes):
        if not 1 <= len(node) <= TB_CAP or len(_zs(node)) > Z_CAP:
            raise ValueError(f"{group} {strategy} node {i}: {len(node)} TBs, {len(_zs(node))} Z")
        if any(tb not in legal for tb in node):
            raise ValueError(f"{group} {strategy} node {i}: TB outside the group")
        if algo == 204 and len({z >= 256 for z in _zs(node)}) > 1:
            raise ValueError(f"{group} {strategy} node {i}: mixes Z < 256 and Z >= 256")
        keys = {key(tb) for tb in node}
        if len(keys) != 1:
            raise ValueError(f"{group} {strategy} node {i}: spans parts {keys}")
        k = keys.pop()
        count[k] = count.get(k, 0) + 1
    parts: dict = {}
    for tb in tbs:
        parts.setdefault(key(tb), {}).setdefault(tb[0], 0)
        parts[key(tb)][tb[0]] += 1
    for k, classes in parts.items():
        need = min_nodes(list(classes.values()))
        if count.get(k, 0) != need:
            raise ValueError(f"{group} {strategy} part {k}: {count.get(k, 0)} nodes, minimum {need}")


# ------------------------------------------------------------------ CLI helpers
def parse_subset(text: str) -> list[TB]:
    """'p:Z,p:Z,...' or '@file.json' with [[p, Z], ...]. Returns (Z, p) TBs."""
    if text.startswith("@"):
        pairs = json.loads(Path(text[1:]).read_text())
    else:
        pairs = [item.split(":") for item in text.split(",") if item]
    return sorted({(int(z), int(p)) for p, z in pairs})


def group_input(group: str, subset: list[TB] | None) -> list[TB]:
    tbs = group_tbs(group, None, None)
    if subset is None:
        return tbs
    outside = sorted(set(subset) - set(tbs))
    if outside:
        raise SystemExit(f"Subset has (Z, p) outside group {group}: {outside[:5]}")
    return sorted(subset)


def all_plans(group: str, tbs: list[TB], strategies: list[str], dedicated: list[int]) -> dict[str, list[list[TB]]]:
    plans = {}
    for name in strategies:
        if name == "dedicated_z":
            plans[dedicated_name(dedicated)] = plan(group, name, tbs, dedicated)
        else:
            plans[name] = plan(group, name, tbs)
    return plans


def resolve_dedicated(text: str, tbs: list[TB]) -> list[int]:
    zs = sorted({z for z, _ in tbs})
    if text == "max":
        return [zs[-1]]
    chosen = sorted({int(v) for v in text.split(",")})
    if any(z not in zs for z in chosen):
        raise SystemExit(f"--dedicated-z {chosen}: not all in the TB list Z {zs}")
    return chosen


def write_plans(group: str, tbs: list[TB], plans: dict[str, list[list[TB]]], out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: dict = {}
    rows = []
    for name, nodes in plans.items():
        dedicated = [int(z) for z in name[len("dedicated_z"):].split("_")] if name.startswith("dedicated_z") else None
        validate(group, "dedicated_z" if dedicated else name, tbs, nodes, dedicated)
        canon = tuple(tuple(sorted(n)) for n in nodes)
        same = seen.get(canon, "")
        if not same:
            seen[canon] = name
            (out_dir / f"{name}.json").write_text(json.dumps([[list(tb) for tb in node] for node in nodes]) + "\n")
        sizes = {}
        for z, _ in tbs:
            sizes[z] = sizes.get(z, 0) + 1
        rows.append({"group": group, "strategy": name, "tbs": len(tbs), "nodes": len(nodes),
                     "lower_bound": lower_bound(list(sizes.values())), "same_as": same})
    with (out_dir / "manifest.csv").open("w", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", choices=sorted(GROUPS), help="one group (default with --table: all 13)")
    parser.add_argument("--strategies", default=",".join((*BASE_STRATEGIES, "dedicated_z")),
                        help="comma list (default: all)")
    parser.add_argument("--dedicated-z", default="max",
                        help="Z list for dedicated_z, comma separated, or 'max' = largest Z (default)")
    parser.add_argument("--subset", help="plan only these configs: 'p:Z,p:Z,...' or '@file.json' ([[p, Z], ...])")
    parser.add_argument("--out-dir", type=Path, help="write <out-dir>/<group>/<strategy>.json and manifest.csv")
    parser.add_argument("--table", action="store_true", help="print the group x strategy node-count table")
    args = parser.parse_args()
    strategies = args.strategies.split(",")
    known = (*BASE_STRATEGIES, "dedicated_z")
    if any(s not in known for s in strategies):
        parser.error(f"Strategies must be in {known}")
    if args.subset and not args.group:
        parser.error("--subset needs --group")
    if not args.group and not args.table and not args.out_dir:
        parser.error("Give --group, --table or --out-dir")
    groups = [args.group] if args.group else list(GROUPS)
    subset = parse_subset(args.subset) if args.subset else None

    table = []
    for group in groups:
        tbs = group_input(group, subset)
        plans = all_plans(group, tbs, strategies, resolve_dedicated(args.dedicated_z, tbs))
        if args.out_dir:
            rows = write_plans(group, tbs, plans, args.out_dir / group)
        else:
            rows = []
            for name, nodes in plans.items():
                validate(group, "dedicated_z" if name.startswith("dedicated_z") else name, tbs, nodes,
                         resolve_dedicated(args.dedicated_z, tbs) if name.startswith("dedicated_z") else None)
                rows.append({"strategy": name, "nodes": len(nodes)})
        table.append((group, len(tbs), rows))
        if not args.table:
            for row in rows:
                same = f" (= {row['same_as']})" if row.get("same_as") else ""
                print(f"{group} {row['strategy']:>16}: {row['nodes']:3d} nodes{same}")
    if args.table:
        names = ["max_merge", "per_z", "zbin32", *(f"psub{k}" for k in PSUB_K),
                 *(f"zbin32_psub{k}" for k in PSUB_K), "dedicated_z"]
        names = [n for n in names if n in strategies]
        print("| Group | TBs | " + " | ".join(names) + " |")
        print("|" + "---|" * (len(names) + 2))
        for group, ntb, rows in table:
            by = {("dedicated_z" if r["strategy"].startswith("dedicated_z") else r["strategy"]): r["nodes"]
                  for r in rows}
            print(f"| {group} | {ntb} | " + " | ".join(str(by.get(n, "-")) for n in names) + " |")


if __name__ == "__main__":
    main()
