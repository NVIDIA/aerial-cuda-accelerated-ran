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

"""Plot GPU/memory utilization from a *_power_graphs_*.json capture.

Companion to testBenches/perf/power.py / memory_plot.py / temperature_plot.py,
which leave the utilization columns (row indices 4 and 5) unplotted. Same CLI
(--filenames/--cells/--short_legend) and same input schema; writes
utilization.png to the current directory.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Reuse the shared row helpers from testBenches/perf/util.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "perf"))
from util import to_float, well_formed_samples  # noqa: E402

def plot_series(series: Sequence[float], ylabel: str) -> None:
    plt.grid(True)
    valid_points = [(i, v) for i, v in enumerate(series) if not np.isnan(v)]
    if valid_points:
        idx = [i for i, _ in valid_points]
        vals = [v for _, v in valid_points]
        plt.plot(np.array(idx) * 10e-3, vals)
    else:
        plt.text(0.5, 0.5, "N/A", ha="center", va="center", transform=plt.gca().transAxes)
    plt.xlabel("Time [s]")
    plt.ylabel(ylabel)


def main() -> None:
    base = argparse.ArgumentParser()
    base.add_argument(
        "--filenames",
        type=str,
        nargs="+",
        dest="filenames",
        help="Specifies the files containing the results",
        required=True,
    )
    base.add_argument(
        "--cells",
        type=str,
        dest="cells",
        help="Specifies the number of cells to focus analysis on",
        required=True,
    )
    base.add_argument(
        "--short_legend",
        action="store_true",
        default=False,
        dest="is_short_legend",
        help="whether add platform and nSlots in each legend",
    )
    args = base.parse_args()

    gpu_util_series = []
    mem_util_series = []
    testConfig = []

    if "+" in args.cells:
        cells = "+".join([str(x).zfill(2) for x in args.cells.split("+")])
    else:
        cells = str(args.cells).zfill(2)

    for filename in args.filenames:

        with open(filename, "r") as ifile:
            data = json.load(ifile)

        samples = data.get(cells)
        if samples is None:
            print(f"  [{filename}] missing cell key '{cells}', skipping")
            continue

        # Utilization lives at indices 4 (GPU) and 5 (memory), so rows need >= 6 fields.
        well_formed, skipped = well_formed_samples(samples, min_fields=6)
        if skipped:
            print(f"  [{filename}] {skipped} malformed sample row(s) skipped (need >=6 fields)")

        gpu_util_series.append([to_float(x[4]) for x in well_formed])
        mem_util_series.append([to_float(x[5]) for x in well_formed])
        testConfig.append(data['testConfig']['gpuName'] + ' ' + str(data['testConfig']['sweeps']) + ' slots')

    valid_gpu = [v for s in gpu_util_series for v in s if not np.isnan(v)]
    valid_mem = [v for s in mem_util_series for v in s if not np.isnan(v)]
    parts = []
    parts.append(f"Maximum GPU util.: {np.max(valid_gpu)} %" if valid_gpu else "Maximum GPU util.: N/A")
    parts.append(f"Maximum mem util.: {np.max(valid_mem)} %" if valid_mem else "Maximum mem util.: N/A")
    print(", ".join(parts))

    plt.subplots(1, 2, figsize=(2 * 7.2, 4.8))
    plt.subplot(1, 2, 1)
    for series in gpu_util_series:
        plot_series(series, "GPU Utilization [%]")

    plt.subplot(1, 2, 2)
    for series in mem_util_series:
        plot_series(series, "Memory Utilization [%]")

    if not args.is_short_legend:
        plt.legend(testConfig)  # one label per file

    plt.savefig("utilization.png")


if __name__ == "__main__":
    main()
