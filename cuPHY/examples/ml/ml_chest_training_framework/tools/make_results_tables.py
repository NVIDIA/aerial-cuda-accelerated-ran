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

"""Markdown tables (SNR x model) from the outputs of ``tools/eval_modes.sh``.

    python tools/make_results_tables.py --col "reference=evals/reference" \\
        --col "two-stage=evals/two_stage" --delta 1-0 > tables.md

Each ``--col LABEL=DIR`` is the output directory of one ``eval_modes.sh`` call (it holds ``simo/``, ``cdm/`` and
``fdm/`` with ``per_prb_per_snr.csv`` and ``per_prb_per_snr_n.csv``). ``--delta A-B`` adds a column
``column A - column B`` in dB (negative: A has the lower NMSE) and, in the summary, the same difference.
Output: a summary table per mode (mean over the SNR bins, over 20..30 dB and over -10..0 dB; the mean is the
unweighted mean of the bin values in dB) and, for every mode and PRB, the table of SNR bins.
"""
import argparse
import csv
import os
from typing import Dict, List, Tuple

MODES = (("simo", "SIMO"), ("cdm", "CDM"), ("fdm", "FDM"))


def read_table(path: str) -> Dict[int, Dict[int, float]]:
    """``{prb: {snr_bin: value}}`` of a per-SNR csv (empty cells are left out)."""
    out: Dict[int, Dict[int, float]] = {}
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    snrs = [int(h.split("_", 1)[1]) for h in rows[0][1:]]
    for row in rows[1:]:
        out[int(row[0])] = {s: float(v) for s, v in zip(snrs, row[1:]) if v != ""}
    return out


def mean(vals: List[float]) -> float:
    return sum(vals) / len(vals)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--col", action="append", required=True, help="LABEL=DIR (repeat)")
    p.add_argument("--delta", action="append", default=[], help="A-B: add the column (col A) - (col B), indices from 0")
    p.add_argument("--modes", default="simo,cdm,fdm")
    p.add_argument("--summary_only", action="store_true")
    p.add_argument("--detail_prbs", default="", help="comma-separated PRBs that get a per-SNR table (default: all)")
    a = p.parse_args()
    cols: List[Tuple[str, str]] = [tuple(c.split("=", 1)) for c in a.col]  # type: ignore[misc]
    deltas = [tuple(int(i) for i in d.split("-")) for d in a.delta]
    for key, name in MODES:
        if key not in a.modes.split(","):
            continue
        mean_t = [read_table(os.path.join(d, key, "per_prb_per_snr.csv")) for _, d in cols]
        cnt_t = read_table(os.path.join(cols[0][1], key, "per_prb_per_snr_n.csv"))
        prbs = sorted(mean_t[0])
        for (label, _), t in zip(cols, mean_t):
            if sorted(t) != prbs:
                raise SystemExit(f"{name}: column '{label}' has PRBs {sorted(t)}, but '{cols[0][0]}' has {prbs}; "
                                 f"evaluate every column with the same PRB list")
        if sorted(cnt_t) != prbs:
            raise SystemExit(f"{name}: the entry counts of '{cols[0][0]}' cover PRBs {sorted(cnt_t)}, not {prbs}")
        for prb in prbs:
            bins = sorted(mean_t[0][prb])
            for (label, _), t in zip(cols, mean_t):
                if sorted(t[prb]) != bins:
                    raise SystemExit(f"{name}, {prb} PRB: column '{label}' has SNR bins {sorted(t[prb])}, but "
                                     f"'{cols[0][0]}' has {bins}; evaluate every column with the same --snr_step and data")
            if sorted(cnt_t[prb]) != bins:
                raise SystemExit(f"{name}, {prb} PRB: the entry counts have SNR bins {sorted(cnt_t[prb])}, not {bins}")
        head = [label for label, _ in cols] + [f"{cols[i][0]} - {cols[j][0]}" for i, j in deltas]

        def line(vals: List[float]) -> str:
            vals = vals + [vals[i] - vals[j] for i, j in deltas]
            return " | ".join("n/a" if v != v else f"{v:.3f}" for v in vals)

        print(f"### {name}: summary (NMSE dB)\n")
        print("| PRB | stat | " + " | ".join(head) + " |")
        print("|---:|---|" + "---:|" * len(head))
        for prb in prbs:
            for stat, sel in (("mean all", None), ("20..30 dB", range(20, 31)), ("-10..0 dB", range(-10, 1))):
                vals = []
                for t in mean_t:
                    bins = [v for s, v in sorted(t[prb].items()) if sel is None or s in sel]
                    vals.append(mean(bins) if bins else float("nan"))
                print(f"| {prb} | {stat} | {line(vals)} |")
        print()
        if a.summary_only:
            continue
        detail = {int(v) for v in a.detail_prbs.split(",") if v} or set(prbs)
        for prb in (p_ for p_ in prbs if p_ in detail):
            n = sum(cnt_t[prb].values())
            print(f"### {name}, {prb} PRB (NMSE dB; {int(n)} sub-band entries)\n")
            print("| SNR (dB) | " + " | ".join(head) + " | entries |")
            print("|---:|" + "---:|" * (len(head) + 1))
            for s in sorted(mean_t[0][prb]):
                vals = [t[prb][s] for t in mean_t]
                print(f"| {s} | {line(vals)} | {int(cnt_t[prb][s])} |")
            print()


if __name__ == "__main__":
    main()
