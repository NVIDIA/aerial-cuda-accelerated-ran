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

"""Run paired ALGO 201 mixed-configuration graph comparisons and retain every sample."""

import argparse
import csv
import pathlib
import statistics
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--suite", choices=("quick", "coverage", "scaling", "waterfall", "lifting", "lifting-coverage", "lifting-waterfall"), default="quick")
    parser.add_argument("--mixed-mode", choices=("auto", "p", "pz"), default="auto")
    parser.add_argument("--mixed-order", choices=("given", "descending"), default="given")
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    liftings = (32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104,
                112, 120, 128, 144, 160, 176, 192, 208, 224, 240, 256,
                288, 320, 352, 384)
    if args.suite == "quick":
        cases = [(128, p, str(w), 10, 10.0) for w in (1, 3, 8, 128, 1024)
                 for p in ("4", "8", "11", "4,8,11")]
    elif args.suite == "coverage":
        cases = [(z, "4,5,6,7,8,9,10,11", "1,2,3,4,5,6,7,9", iterations, snr)
                 for z in liftings for iterations, snr in ((1, 20.0), (10, 4.0), (10, 20.0))]
    elif args.suite == "waterfall":
        cases = [(128, "4,8,11", "512", 10, float(snr)) for snr in range(1, 13)]
    elif args.suite == "lifting-waterfall":
        cases = [("104,112,120,128", "4,8,11,8", "512", 10, float(snr)) for snr in range(1, 13)]
    elif args.suite == "lifting-coverage":
        cohorts = [liftings[index:index + 4] for index in range(0, len(liftings), 4)]
        cohorts += [(32, 384), (384, 32), (104, 208), (352, 384), (104, 112, 120, 128)]
        cases = []
        for zs in cohorts:
            z_list = ",".join(str(z) for z in zs for _ in range(8))
            ps = ",".join(str(p) for _ in zs for p in range(4, 12))
            counts = ",".join(str(w) for _ in zs for w in (1, 2, 3, 4, 5, 6, 7, 9))
            cases += [(z_list, ps, counts, iterations, snr)
                      for iterations, snr in ((1, 20.0), (10, 4.0), (10, 20.0))]
    elif args.suite == "lifting":
        cases = [("104,112,120,128", "8,8,8,8", str(w), 10, 10.0)
                 for w in (1, 3, 8, 32, 128, 1024)]
        cases += [(zs, ps, str(w), 10, 10.0)
                  for zs, ps in (("32,384", "8,8"), ("104,208", "8,8"), ("352,384", "8,8"),
                                 ("104,112,120,128", "4,8,11,8"), ("32,384", "11,4"), ("384,32", "4,11"))
                  for w in (1, 8, 128, 1024)]
        cases += [(128, str(p), str(w), 10, 10.0) for p in (4, 8, 11) for w in (1, 128, 1024)]
        cases += [("104,104,104,112,112,112,120,120,120,128,128,128", "4,8,11,4,8,11,4,8,11,4,8,11", str(w), 10, 10.0)
                  for w in (1, 8, 128)]
        args.mixed_mode = "pz"
    else:
        cases = [(z, "4,8,11", str(w), 10, 10.0)
                 for z in (32, 104, 128, 256, 384) for w in (1, 3, 8, 32, 128, 1024)]
        cases += [(128, "4,8,11", counts, 10, 10.0)
                  for counts in ("1,1,128", "128,1,1", "1,128,1")]
        cases += [(128, "4,5,6,7,8,9,10,11", str(w), 10, 10.0) for w in (1, 8, 128)]
        cases += [(128, ",".join(["4", "8", "11", "8"] * 8), "1", 10, 10.0)]
        cases += [(128, "11,8,4", str(w), 10, 10.0) for w in (1, 128, 1024)]

    summary_path = args.output / "summary.csv"
    with summary_path.open("w", newline="") as summary:
        writer = csv.DictWriter(summary, fieldnames=(
            "Z", "parities", "codewords", "iterations", "snr", "mixed_kind", "mixed_order", "mode", "nodes",
            "median_us", "min_us", "max_us", "mixed_vs_exact_parallel_pct",
            "mixed_regs", "mixed_smem", "mixed_residency", "mismatch_bits",
            "reference_block_errors"))
        writer.writeheader()
        for index, (z, parities, counts, iterations, snr) in enumerate(cases):
            stem = f"case-{index:03d}"
            sample_path = args.output / f"{stem}.csv"
            command = [str(args.binary.resolve()), "--Z", str(z), "--parities", parities,
                       "--codewords", counts, "--iterations", str(iterations), "--snr", str(snr),
                       "--runs", str(args.runs), "--samples", str(args.samples), "--csv", str(sample_path)]
            command += ["--mixed-mode", args.mixed_mode, "--mixed-order", args.mixed_order]
            with (args.output / f"{stem}.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=args.timeout)
            with sample_path.open(newline="") as samples:
                rows = list(csv.DictReader(samples))
            medians = {mode: statistics.median(float(row["gpu_us"]) for row in rows if row["mode"] == mode)
                       for mode in ("exact_serial", "exact_parallel", "mixed")}
            delta = 100 * (medians["mixed"] / medians["exact_parallel"] - 1)
            for mode, median in medians.items():
                selected = [row for row in rows if row["mode"] == mode]
                first = selected[0]
                writer.writerow({
                    **{key: first[key] for key in ("Z", "parities", "codewords", "iterations", "snr", "mixed_kind", "mixed_order",
                                                   "nodes", "mixed_regs", "mixed_smem", "mixed_residency",
                                                   "mismatch_bits", "reference_block_errors")},
                    "mode": mode, "median_us": median,
                    "min_us": min(float(row["gpu_us"]) for row in selected),
                    "max_us": max(float(row["gpu_us"]) for row in selected),
                    "mixed_vs_exact_parallel_pct": delta,
                })
            summary.flush()
            print(f"{stem}: Z={z}, p={parities}, CW={counts}, mixed vs independent nodes {delta:+.2f}%", flush=True)
    print(summary_path)


if __name__ == "__main__":
    main()
