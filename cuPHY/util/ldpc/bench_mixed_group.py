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

"""Time one LDPC config group as a multi-node plan with cuphy_ex_ldpc_mixed.

A group is one ALGO, base graph, parity band and Z range (README band table).
The script makes one TB per (Z, p) of the group, all with the same codeword
count, and runs each plan once per repeat. One plan node = one mixed bin, at
most 32 TBs and 8 distinct Z; node order is creation order. Every run also times
exact_parallel (one node per config, original kernels) in the same process.
By default the harness holds the stream until all launches are queued
(--hold-launch), so gpu_us excludes host submission; submit_us still has it.

--groups runs several groups as sibling nodes of one graph, as in a PUSCH slot
(TB = (group, Z, p); per-group plans are concatenated in group order). The
rule_blocks and rule_z plans let the harness rule planner bin all TBs at once.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ldpc_bench_common import resolve_bin  # noqa: E402

TB_CAP = 32  # CUPHY_LDPC_DECODE_DESC_MAX_TB
Z_CAP = 8    # ldpc2::mixed_lifting_capacity
LEGAL_Z = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 26, 28, 30,
           32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104, 112, 120, 128, 144, 160, 176,
           192, 208, 224, 240, 256, 288, 320, 352, 384)
# name: (ALGO, BG, p_lo, p_hi, z_lo, z_hi); ALGO 204 splits Z < 256 from Z >= 256.
GROUPS = {
    "201": (201, 1, 4, 11, 32, 384),
    "202": (202, 1, 12, 21, 32, 384),
    "203": (203, 1, 22, 34, 32, 384),
    "204-lowZ": (204, 1, 35, 46, 32, 255),
    "204-highZ": (204, 1, 35, 46, 256, 384),
    "205-a": (205, 2, 4, 21, 32, 384),
    "205-b": (205, 2, 22, 29, 32, 384),
    "205-c": (205, 2, 30, 42, 32, 384),
    "211": (211, 1, 4, 13, 2, 30),
    "212-a": (212, 2, 4, 12, 2, 30),
    "212-b": (212, 2, 13, 22, 2, 30),
    "212-c": (212, 2, 23, 32, 2, 30),
    "212-d": (212, 2, 33, 42, 2, 30),
}
PLANS = ("exact", "max_merge", "per_z")
RULE_PLANS = ("rule_blocks", "rule_z")  # harness --rule-planner --rule-order blocks|z
FIELDS = ("group", "algo", "bg", "plan", "cbs", "tbs", "nodes", "exact_nodes", "repeat",
          "gpu_us", "gpu_min_us", "gpu_max_us", "exact_gpu_us", "delta_pct",
          "submit_us", "exact_submit_us", "prepare_us", "exact_prepare_us",
          "graph_update_us", "exact_graph_update_us", "graph_create_us", "exact_graph_create_us",
          "mismatch_bits", "reference_block_errors", "submit_gpu_max", "mixed_kernel_on_exact", "hold_launch",
          "runs", "samples", "iterations", "seed", "wall_s", "csv")


def group_tbs(name: str, z_filter: list[int] | None, p_filter: list[int] | None) -> list[tuple[int, int]]:
    """(Z, p) of every config in the group, Z-major ascending."""
    _, _, p_lo, p_hi, z_lo, z_hi = GROUPS[name]
    zs = [z for z in LEGAL_Z if z_lo <= z <= z_hi and (z_filter is None or z in z_filter)]
    ps = [p for p in range(p_lo, p_hi + 1) if p_filter is None or p in p_filter]
    if not zs or not ps:
        raise SystemExit(f"Group {name}: filters leave no TB")
    return [(z, p) for z in zs for p in ps]


def to_ids(tbs: list[tuple], nodes: list[list[tuple]]) -> list[int]:
    """Bin ID per TB from node membership; check the per-node limits. A TB is (Z, p) or (group, Z, p)."""
    ids = [-1] * len(tbs)
    index = {tb: i for i, tb in enumerate(tbs)}
    for b, node in enumerate(nodes):
        if not node or len(node) > TB_CAP or len({tb[-2] for tb in node}) > Z_CAP or len({tb[:-2] for tb in node}) > 1:
            raise SystemExit(f"Node {b}: needs 1..{TB_CAP} TBs of one group and at most {Z_CAP} distinct Z")
        for tb in node:
            if tb not in index or ids[index[tb]] >= 0:
                raise SystemExit(f"Node {b}: TB {tb} is not in the group or is used twice")
            ids[index[tb]] = b
    if -1 in ids:
        raise SystemExit("The plan leaves TBs without a node")
    return ids


def plan_nodes(plan: str, tbs: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Return TB lists per launch node for exact, per_z or sequential-fill max_merge plans."""
    if plan == "exact":
        return [[tb] for tb in tbs]
    if plan == "per_z":
        return [[tb for tb in tbs if tb[0] == z] for z in sorted({z for z, _ in tbs})]
    if plan == "max_merge":
        # Fill bins in Z order up to the TB and Z limits. A Z class may span two bins.
        nodes: list[list[tuple[int, int]]] = [[]]
        for tb in sorted(tbs):
            node = nodes[-1]
            if len(node) == TB_CAP or (tb[0] not in {z for z, _ in node} and len({z for z, _ in node}) == Z_CAP):
                nodes.append([])
            nodes[-1].append(tb)
        floor = max(math.ceil(len(tbs) / TB_CAP), math.ceil(len({z for z, _ in tbs}) / Z_CAP))
        if len(nodes) > floor:
            print(f"warning: max_merge uses {len(nodes)} nodes; lower bound {floor}", file=sys.stderr)
        return nodes
    raise ValueError(plan)


def multi_plan_nodes(plan: str, tbs: list[tuple[str, int, int]]) -> list[list[tuple[str, int, int]]]:
    """Per-group plan of each group, concatenated in group order."""
    groups = list(dict.fromkeys(g for g, _, _ in tbs))
    return [[(g, z, p) for z, p in node] for g in groups
            for node in plan_nodes(plan, [(z, p) for h, z, p in tbs if h == g])]


def load_json_plan(path: Path) -> list[list[tuple[int, int]]]:
    """JSON: list of nodes in launch order; each node a list of [Z, p] pairs."""
    data = json.loads(path.read_text())
    return [[(int(z), int(p)) for z, p in node] for node in data]


def harness_command(args: argparse.Namespace, binary: str, group: str, plan: str, tbs: list[tuple],
                    ids: list[int] | None, path: Path) -> list[str]:
    """Harness call. One group: -a/--kb; several (TB = (group, Z, p)): --algos/--kbs per TB.
    ids None: rule plan (harness rule planner)."""
    if len(tbs[0]) == 3:
        kbs = ["22" if GROUPS[g][1] == 1 else "10" for g, _, _ in tbs]
        command = [binary, "--algos", ",".join(str(GROUPS[g][0]) for g, _, _ in tbs), "--kbs", ",".join(kbs)]
    else:
        algo, bg = GROUPS[group][:2]
        command = [binary, "-a", str(algo), "--kb", "22" if bg == 1 else "10"]
    command += ["--Z", ",".join(str(tb[-2]) for tb in tbs), "--parities", ",".join(str(tb[-1]) for tb in tbs),
                "--codewords", str(args.cbs)]
    command += ["--rule-planner", "--rule-order", plan.split("_")[1]] if ids is None else ["--mixed-bins", ",".join(map(str, ids))]
    command += ["--mixed-order", args.mixed_order, "--iterations", str(args.iterations),
                "--runs", str(args.runs), "--samples", str(args.samples), "--seed", str(args.seed),
                "--skip-serial", "--csv", str(path)]
    if args.mixed_kernel_on_exact:
        command.append("--mixed-kernel-on-exact")
    if args.hold_launch:
        command.append("--hold-launch")
    return command


def run(args: argparse.Namespace, binary: str, group: str, plan: str, tbs: list[tuple],
        ids: list[int] | None, repeat: int) -> dict:
    algo, bg = GROUPS[group][:2] if group in GROUPS else (0, 0)
    stem = f"{group}-{plan}-cb{args.cbs}-r{repeat}"
    path = args.output / f"{stem}.csv"
    command = harness_command(args, binary, group, plan, tbs, ids, path)
    begin = time.monotonic()
    with (args.output / f"{stem}.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
    wall = time.monotonic() - begin
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    by_mode = {mode: [row for row in rows if row["mode"] == mode] for mode in ("mixed", "exact_parallel")}
    if any(len(values) != args.samples for values in by_mode.values()):
        raise RuntimeError(f"Incomplete samples: {path}")

    def med(mode: str, key: str) -> float:
        return statistics.median(float(row[key]) for row in by_mode[mode])

    gpu = [float(row["gpu_us"]) for row in by_mode["mixed"]]
    first, base = by_mode["mixed"][0], by_mode["exact_parallel"][0]
    return {
        "group": group, "algo": algo, "bg": bg, "plan": plan, "cbs": args.cbs, "tbs": len(tbs),
        "nodes": int(first["nodes"]), "exact_nodes": int(base["nodes"]), "repeat": repeat,
        "gpu_us": round(med("mixed", "gpu_us"), 3), "gpu_min_us": round(min(gpu), 3),
        "gpu_max_us": round(max(gpu), 3), "exact_gpu_us": round(med("exact_parallel", "gpu_us"), 3),
        "delta_pct": round(100 * (med("mixed", "gpu_us") / med("exact_parallel", "gpu_us") - 1), 3),
        "submit_us": round(med("mixed", "submit_us"), 3),
        "exact_submit_us": round(med("exact_parallel", "submit_us"), 3),
        "prepare_us": float(first["prepare_us"]), "exact_prepare_us": float(base["prepare_us"]),
        "graph_update_us": float(first["graph_update_us"]), "exact_graph_update_us": float(base["graph_update_us"]),
        "graph_create_us": float(first["graph_create_us"]), "exact_graph_create_us": float(base["graph_create_us"]),
        "mismatch_bits": int(first["mismatch_bits"]), "reference_block_errors": int(first["reference_block_errors"]),
        "submit_gpu_max": round(max(float(r["submit_us"]) / float(r["gpu_us"]) for r in rows), 3),
        "mixed_kernel_on_exact": int(args.mixed_kernel_on_exact),
        "hold_launch": int(args.hold_launch), "runs": args.runs, "samples": args.samples,
        "iterations": args.iterations, "seed": args.seed, "wall_s": round(wall, 1), "csv": path.name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--group", choices=sorted(GROUPS))
    which.add_argument("--groups", help="comma list of groups, or all: one graph for all their TBs")
    parser.add_argument("--configs-json", type=Path,
                        help="with --groups: JSON object {group: [[Z, p], ...]}; keep only these configs")
    parser.add_argument("--plans", default=",".join(PLANS),
                        help=f"comma list of {', '.join(PLANS + RULE_PLANS)} (default: {', '.join(PLANS)}); "
                             "ignored with --plan-json")
    parser.add_argument("--plan-json", type=Path,
                        help="explicit plan: JSON list of nodes in launch order, each a list of [Z, p]; "
                             "its TBs replace the group TB list")
    parser.add_argument("--cbs", type=int, default=1, choices=(1, 4, 16), help="codewords per TB")
    parser.add_argument("--z", help="comma list: keep only these Z of the group")
    parser.add_argument("--p", help="comma list: keep only these p of the group")
    parser.add_argument("--mixed-kernel-on-exact", action="store_true",
                        help="mixed kernel also on single-config nodes (A/B against the original kernel)")
    parser.add_argument("--hold-launch", action=argparse.BooleanOptionalAction, default=True,
                        help="exclude host submission from gpu_us (default: on)")
    parser.add_argument("--mixed-order", default="descending", choices=("given", "descending"))
    parser.add_argument("--repeats", type=int, default=1, help="processes per plan (spread check)")
    parser.add_argument("--runs", type=int, default=1, help="graph replays per sample")
    parser.add_argument("--samples", type=int, default=101)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=900, help="seconds per harness run")
    parser.add_argument("--bin", help="cuphy_ex_ldpc_mixed path (default: auto-detect)")
    parser.add_argument("--output", type=Path, required=True, help="directory for per-run CSV/log files")
    parser.add_argument("--summary", type=Path, help="summary CSV (default: <output>/summary.csv); rows are appended")
    args = parser.parse_args()
    if min(args.repeats, args.runs, args.samples, args.iterations, args.timeout) <= 0:
        parser.error("Counts and timeout must be positive")
    if args.hold_launch and args.runs != 1:
        parser.error("--hold-launch requires --runs 1")
    binary = resolve_bin(args.bin, "cuphy_ex_ldpc_mixed")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = args.summary or args.output / "summary.csv"

    to_list = (lambda text: [int(v) for v in text.split(",")] if text else None)
    names = args.plans.split(",")
    if any(name not in PLANS + RULE_PLANS for name in names):
        parser.error(f"Plans must be in {PLANS + RULE_PLANS}")
    if args.groups:
        groups = list(GROUPS) if args.groups == "all" else args.groups.split(",")
        if any(g not in GROUPS for g in groups) or args.plan_json:
            parser.error(f"--groups takes names in {sorted(GROUPS)} or all, and no --plan-json")
        keep = json.loads(args.configs_json.read_text()) if args.configs_json else None
        z_keep, p_keep = to_list(args.z), to_list(args.p)
        tbs = [(g, z, p) for g in groups for z, p in group_tbs(g, None, None)
               if (z_keep is None or z in z_keep) and (p_keep is None or p in p_keep) and (keep is None or [z, p] in keep.get(g, []))]
        if not tbs:
            parser.error("No TB left")
        label = "all" if args.groups == "all" else "+".join(groups)
        plans = {name: None if name in RULE_PLANS else multi_plan_nodes(name, tbs) for name in names}
    elif args.configs_json:
        parser.error("--configs-json needs --groups")
    elif args.plan_json:
        nodes = load_json_plan(args.plan_json)
        tbs = sorted(tb for node in nodes for tb in node)
        allowed = set(group_tbs(args.group, None, None))
        if any(tb not in allowed for tb in tbs):
            parser.error("The JSON plan has TBs outside the group")
        plans = {args.plan_json.stem: nodes}
        label = args.group
    else:
        tbs = group_tbs(args.group, to_list(args.z), to_list(args.p))
        plans = {name: None if name in RULE_PLANS else plan_nodes(name, tbs) for name in names}
        label = args.group

    new_file = not summary.exists()
    with summary.open("a", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for repeat in range(args.repeats):
            for name, nodes in plans.items():
                row = run(args, binary, label, name, tbs, None if nodes is None else to_ids(tbs, nodes), repeat)
                writer.writerow(row)
                sink.flush()
                print(f"{row['group']} {row['plan']:>10} cb{row['cbs']} r{repeat}: {row['nodes']:4d} nodes "
                      f"{row['gpu_us']:9.1f} us vs exact {row['exact_gpu_us']:9.1f} us ({row['delta_pct']:+.1f}%), "
                      f"mismatch {row['mismatch_bits']}, {row['wall_s']} s", flush=True)


if __name__ == "__main__":
    main()
