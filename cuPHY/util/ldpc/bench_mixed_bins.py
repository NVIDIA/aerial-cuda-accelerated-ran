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

"""Profile whole mixed-bin graphs and confirm the fewest-bin plan within a latency budget."""

import argparse
from collections.abc import Iterator
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
from typing import Any


def family(algo: int, z: int, p: int) -> tuple[int, int, int]:
    band = 0
    if algo == 205:
        band = 0 if p <= 21 else 1 if p <= 29 else 2
    elif algo == 212:
        band = 0 if p <= 12 else 1 if p <= 22 else 2 if p <= 32 else 3
    zone = int(z >= 256) if algo == 204 else 0
    # Match the synthetic generator's Kb; production uses the TB descriptor's Kb.
    kb = (10 if z > 64 else 9 if z > 56 else 8 if z > 24 else 6) if algo in (205, 212) else 22
    return band, zone, kb


PARTIAL_LAYOUTS = ("pairs", "pairs_reverse", "triples", "triples_reverse", "leave_light", "leave_heavy")


def partial_partitions(case: dict[str, Any]) -> Iterator[tuple[str, list[int]]]:
    z, p, n, algo = (case[k] for k in ("z", "p", "n", "algo"))
    families = [family(algo, zi, pi) for zi, pi in zip(z, p)]
    if "kb" in case:
        families = [(band, zone, case["kb"]) for band, zone, _ in families]
    configs = {}
    for i in range(len(z)):
        configs.setdefault((families[i], z[i], p[i]), []).append(i)
    order = sorted(configs)
    work = {key: sum(math.ceil(n[i] / (2 * (32 // z[i]) if algo >= 211 else 2)) * z[i] * p[i]
                     for i in members) for key, members in configs.items()}
    for name in PARTIAL_LAYOUTS:
        isolated = {}
        if name.startswith("leave_"):
            for key in order:
                previous = isolated.get(key[0])
                if previous is None or (work[key] < work[previous] if name == "leave_light" else work[key] > work[previous]):
                    isolated[key[0]] = key
        limit = 2 if name.startswith("pairs") else 3
        groups = []
        for key in reversed(order) if name.endswith("reverse") else order:
            group = next((group for group in groups if group[0][0] == key[0] and
                          isolated.get(key[0]) not in group and key != isolated.get(key[0]) and
                          (isolated or len(group) < limit) and len({k[1] for k in group} | {key[1]}) <= 4), None)
            if group is None:
                group = []
                groups.append(group)
            group.append(key)
        groups.sort(key=min)
        ids = [-1] * len(z)
        for b, group in enumerate(groups):
            for key in group:
                for i in configs[key]:
                    ids[i] = b
        yield name, ids


def partitions(case: dict[str, Any], deduplicate: bool = True,
               include_partial: bool = False) -> dict[str, dict[str, Any]]:
    z, p, algo = case["z"], case["p"], case["algo"]
    families = [family(algo, zi, pi) for zi, pi in zip(z, p)]
    if "kb" in case:
        families = [(band, zone, case["kb"]) for band, zone, _ in families]
    plans = {}
    for name in ("strict", "p_only", "z5", "z10", "z25", "geometry", "capacity", "capacity8"):
        groups = []
        ids = [-1] * len(z)
        order = range(len(z)) if name == "strict" else sorted(range(len(z)), key=lambda i: (families[i], z[i], p[i]))
        for i in order:
            def fits(group: list[int]) -> bool:
                first = group[0]
                if families[first] != families[i]:
                    return False
                values = {z[j] for j in group} | {z[i]}
                if len(values) > (8 if name == "capacity8" else 4):
                    return False
                if name == "strict":
                    return (z[first], p[first]) == (z[i], p[i])
                if name == "p_only":
                    return z[first] == z[i]
                if name == "geometry":
                    bucket = (lambda zi: 32 // zi) if algo >= 211 else (lambda zi: (zi + 31) // 32)
                    return bucket(z[first]) == bucket(z[i])
                if name in ("capacity", "capacity8"):
                    return True
                return 100 * (max(values) / min(values) - 1) <= int(name[1:]) + 1e-8

            group_id = next((j for j, group in enumerate(groups) if fits(group)), len(groups))
            if group_id == len(groups):
                groups.append([])
            groups[group_id].append(i)
            ids[i] = group_id
        # Equivalent memberships need only one measurement.
        canonical = tuple(sorted(tuple(i for i, b in enumerate(ids) if b == j) for j in set(ids)))
        if not deduplicate or not any(plan["membership"] == canonical for plan in plans.values()):
            plans[name] = {"ids": ids, "membership": canonical}
    if include_partial:
        for name, ids in partial_partitions(case):
            canonical = tuple(sorted(tuple(i for i, b in enumerate(ids) if b == j) for j in set(ids)))
            if not deduplicate or not any(plan["membership"] == canonical for plan in plans.values()):
                plans[name] = {"ids": ids, "membership": canonical}
    return plans


def measure(args: argparse.Namespace, case: dict[str, Any], ids: list[int],
            stem: str, seed: int, samples: int) -> dict[str, Any]:
    path = args.output / f"{stem}.csv"
    command = [str(args.binary.resolve()), "-a", str(case["algo"]),
               "--mixed-order", "descending", "--mixed-bins", ",".join(map(str, ids)),
               "--iterations", str(args.iterations), "--runs", str(args.runs),
               "--samples", str(samples), "--seed", str(seed), "--csv", str(path)]
    for flag, key in (("--Z", "z"), ("--parities", "p"), ("--codewords", "n")):
        command += [flag, ",".join(map(str, case[key]))]
    if "kb" in case:
        command += ["--kb", str(case["kb"])]
    with (args.output / f"{stem}.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows or any(int(row["mismatch_bits"]) for row in rows):
        raise RuntimeError(f"Invalid decoder results: {path}")
    selected = {mode: {int(row["sample"]): row for row in rows if row["mode"] == mode}
                for mode in ("mixed", "exact_parallel")}
    if any(len(values) != samples for values in selected.values()):
        raise RuntimeError(f"Incomplete samples: {path}")
    medians = {mode: statistics.median(float(row["gpu_us"]) for row in values.values())
               for mode, values in selected.items()}
    paired = [100 * (float(selected["mixed"][s]["gpu_us"]) /
                     float(selected["exact_parallel"][s]["gpu_us"]) - 1) for s in range(samples)]
    feed = max(float(row["submit_us"]) / float(row["gpu_us"])
               for values in selected.values() for row in values.values())
    return {"bins": ids, "num_bins": len(set(ids)), "mixed_us": medians["mixed"],
            "exact_parallel_us": medians["exact_parallel"],
            "delta_pct": 100 * (medians["mixed"] / medians["exact_parallel"] - 1),
            "paired_max_pct": max(paired), "submit_gpu_ratio_max": feed,
            "csv": path.name, "seed": seed}


def default_cases() -> list[dict[str, Any]]:
    bands = ((201, 4, 11), (202, 12, 21), (203, 22, 34), (204, 35, 46),
             (205, 4, 21), (205, 22, 29), (205, 30, 42), (211, 4, 13),
             (212, 4, 12), (212, 13, 22), (212, 23, 32), (212, 33, 42))
    cases = []
    for algo, lo, hi in bands:
        near = [18, 20, 22, 24] if algo >= 211 else [104, 112, 120, 128]
        wide = [2, 8, 16, 30 if algo == 211 else 24] if algo >= 211 else [32, 128, 256, 384]
        if algo == 205:
            wide = [72, 128, 256, 384]
        if algo == 204:
            wide = [32, 80, 128, 192]
        for zs in (near, wide):
            for n in (8, 64):
                cases.append({"algo": algo, "z": [z for z in zs for _ in range(2)],
                              "p": [p for _ in zs for p in (lo, hi)], "n": [n] * 8})
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, help="JSON list of {algo, z:[...], p:[...], n:[...]} TB batches; default: 48 band/load cases")
    parser.add_argument("--budget", type=float, default=2.0, help="Maximum confirmed GPU regression in percent")
    parser.add_argument("--partial", action="store_true", help="Also profile bounded partial-merge candidates")
    parser.add_argument("--margin", type=float, default=0.5, help="Calibration headroom in percentage points")
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--confirm-samples", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if any(value <= 0 for value in (args.runs, args.samples, args.confirm_samples, args.iterations, args.timeout)):
        parser.error("Counts and timeout must be positive")
    if not all(math.isfinite(v) and v >= 0 for v in (args.budget, args.margin)):
        parser.error("Budget and margin must be finite and nonnegative")
    cases = json.loads(args.cases.read_text()) if args.cases else default_cases()
    for case in cases:
        if not (1 <= len(case["z"]) <= 32) or len(case["z"]) != len(case["p"]) or len(case["z"]) != len(case["n"]):
            parser.error("Each case requires matching z/p/n lists with 1..32 TBs")
        if case["algo"] not in (201, 202, 203, 204, 205, 211, 212):
            parser.error("ALGO 103 is excluded; use a supported explicit band algorithm")
        if any(not isinstance(v, int) or v <= 0 for key in ("z", "p", "n") for v in case[key]):
            parser.error("TB values must be positive integers")
        if case["algo"] in (211, 212) and any(z >= 32 for z in case["z"]):
            parser.error("ALGO 211/212 require Z < 32")
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for i, case in enumerate(cases):
        measured = []
        for name, plan in partitions(case, include_partial=args.partial).items():
            row = measure(args, case, plan["ids"], f"case-{i:03}-{name}", 0, args.samples)
            measured.append({"plan": name, **row})
        eligible = sorted((row for row in measured if row["plan"] != "strict" and
                           row["delta_pct"] <= args.budget - args.margin and
                           row["paired_max_pct"] <= args.budget and row["submit_gpu_ratio_max"] < 0.8),
                          key=lambda row: (row["num_bins"], row["mixed_us"]))
        confirmations = []
        chosen = next(row for row in measured if row["plan"] == "strict")
        for row in eligible:
            confirmed = measure(args, case, row["bins"], f"case-{i:03}-confirm-{row['plan']}", 7, args.confirm_samples)
            confirmations.append({"plan": row["plan"], **confirmed})
            if (confirmed["delta_pct"] <= args.budget and confirmed["paired_max_pct"] <= args.budget and
                    confirmed["submit_gpu_ratio_max"] < 0.8):
                chosen = confirmations[-1]
                break
        results.append({"case": case, "calibration": measured, "confirmations": confirmations,
                        "chosen": chosen, "budget_pct": args.budget})
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"case {i}: ALGO {case['algo']}, {len(set(zip(case['z'], case['p'])))} exact configs -> "
              f"{chosen['num_bins']} bins ({chosen['plan']}), {chosen['delta_pct']:+.2f}%", flush=True)
    print("Selections apply only to the measured shapes, device and software; unseen shapes retain strict grouping.")


if __name__ == "__main__":
    main()
