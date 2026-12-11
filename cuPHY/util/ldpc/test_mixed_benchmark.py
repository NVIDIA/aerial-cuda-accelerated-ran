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

"""GPU regressions. Run: python3 test_mixed_benchmark.py /path/to/cuphy_ex_ldpc_mixed"""

import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

from bench_mixed_bins import measure


def check_case(args: argparse.Namespace, case: dict, stem: str) -> None:
    result = measure(args, case, [0] * len(case["z"]), stem, 0, 2)
    with (args.output / result["csv"]).open(newline="") as source:
        if any(int(row["reference_block_errors"]) for row in csv.DictReader(source)):
            raise RuntimeError(f"Reference decode errors: {stem}")
    print(f"pass {stem}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    args.iterations, args.runs, args.timeout = 10, 1, 120
    with tempfile.TemporaryDirectory() as directory:
        args.output = Path(directory)
        for count in (32, 33, 65):
            for mode in ("explicit", "rule"):
                path = args.output / f"{count}-{mode}.csv"
                options = (["--mixed-bins", ",".join(str(i // 32) for i in range(count))]
                           if mode == "explicit" else ["--rule-planner", "--mixed-kernel-on-exact"])
                command = [str(args.binary), "--Z", "64", "--parities", ",".join(["4"] * count),
                           "--codewords", "1", "--samples", "2", "--runs", "1", "--hold-launch",
                           "--skip-serial", "--csv", str(path), *options]
                result = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
                if result.returncode:
                    raise RuntimeError(result.stdout + result.stderr)
                with path.open(newline="") as source:
                    rows = list(csv.DictReader(source))
                if (len(rows) != 4 or any(int(row["mismatch_bits"]) or int(row["reference_block_errors"])
                                          or int(row["nodes"]) != (count + 31) // 32 for row in rows)):
                    raise RuntimeError(f"Bad repeated-config result: {rows}")
                print(f"pass {count} identical TBs, {mode}")
        # Include both ALGO 204 shared-memory and global-scratch paths.
        bands = ((201, 4, 11, 64), (202, 12, 21, 64), (203, 22, 34, 64),
                 (204, 35, 46, 64), (204, 35, 46, 256),
                 (205, 4, 21, 128), (205, 22, 29, 128), (205, 30, 42, 128),
                 (211, 4, 13, 16), (212, 4, 12, 16), (212, 13, 22, 16),
                 (212, 23, 32, 16), (212, 33, 42, 16))
        for algo, low, high, z in bands:
            case = {"algo": algo, "z": [z] * 3, "p": [low, high, low], "n": [1, 3, 2]}
            check_case(args, case, f"same-z-{algo}-p{low}-{high}-z{z}")
        # Z=64 normally derives Kb=9, Z=72 Kb=10; this bin requires the override.
        case = {"algo": 205, "z": [64, 72], "p": [4, 8], "n": [1, 1], "kb": 10}
        check_case(args, case, "BG2-Kb-override-across-Z64")

        path = args.output / "shared-graph.csv"
        command = [str(args.binary), "--Z", "64,128", "--parities", "4,8",
                   "--codewords", "1,3", "--shared-graph", "--samples", "2",
                   "--runs", "1", "--csv", str(path)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        with path.open(newline="") as source:
            rows = list(csv.DictReader(source))
        if len(rows) != 6 or any(int(row["mismatch_bits"]) or int(row["reference_block_errors"]) for row in rows):
            raise RuntimeError(f"Bad shared-graph result: {rows}")
        if any(int(row["shared_graph"]) != 1 or
               int(row["nodes"]) != (1 if row["mode"] == "mixed" else 2) for row in rows):
            raise RuntimeError(f"Bad shared-graph node counts: {rows}")
        print("pass common parent with shared graph")


if __name__ == "__main__":
    main()
