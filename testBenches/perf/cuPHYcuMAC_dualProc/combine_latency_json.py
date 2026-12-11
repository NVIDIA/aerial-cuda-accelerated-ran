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

"""Parse role-local dual-process logs and emit compare.py-compatible F08 JSON."""

from __future__ import annotations

import argparse
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any


ROOT = Path(__file__).resolve().parent
CUBB = ROOT.parents[2]
PERF = CUBB / "testBenches/perf"

sys.path.insert(0, str(PERF))
from measure.TDD.sweep import parse  # noqa: E402


def parser_args(role: str) -> SimpleNamespace:
    """Return the subset of measure.py arguments consumed by the F08 parser."""
    is_cuphy = role == "cuphy"
    return SimpleNamespace(
        uc="uc_avg_F08_TDD.json",
        pattern="dddsuudddd",
        is_pusch_cascaded=True,
        is_rec_bf=False,
        is_prach=is_cuphy,
        is_pdcch=is_cuphy,
        is_pucch=is_cuphy,
        is_ssb=False,
        is_csirs=is_cuphy,
        is_mac=not is_cuphy,
        mac2=0,
    )


def load_run_summary(runs_dir: Path, mode: str) -> dict[str, Any]:
    with (runs_dir / mode / "run_summary.json").open(encoding="utf-8") as stream:
        summary = json.load(stream)
    if not isinstance(summary, dict):
        raise ValueError(f"{mode}: run_summary.json must be a mapping")
    return summary


def latency_buffer_path(
    runs_dir: Path, mode: str, role: str, cells: int,
    summary: dict[str, Any] | None = None,
) -> Path:
    """Select the recorded latency buffer even when older run files remain."""
    if summary is None:
        summary = load_run_summary(runs_dir, mode)
    if summary.get("power_iterations") is not None:
        raise ValueError(f"{mode}: selected run summary describes a power run, not latency")
    if summary.get("cells", cells) != cells:
        raise ValueError(f"{mode}: requested cell count differs from the selected run summary")
    buffers = summary.get("buffers")
    if not isinstance(buffers, dict) or not isinstance(buffers.get(role), str):
        raise ValueError(f"{mode}: run summary must record the {role} buffer path")
    name = Path(buffers[role]).name
    if not name:
        raise ValueError(f"{mode}: recorded {role} buffer path is empty")
    # Artifacts may move between a host and its SDK mount. Keep the recorded
    # filename, resolved under the role directory chosen by the caller.
    buffer_path = runs_dir / mode / role / name
    if not buffer_path.is_file():
        raise FileNotFoundError(f"{mode}: recorded {role} buffer is missing: {buffer_path}")
    return buffer_path


def parse_role(
    runs_dir: Path, mode: str, role: str, cells: int,
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    buffer_path = latency_buffer_path(runs_dir, mode, role, cells, summary)
    with buffer_path.open("r", encoding="utf-8") as buffer_file:
        return parse(parser_args(role), buffer_file.readlines())


def applied_target(
    runs_dir: Path, mode: str, cells: int,
    summary: dict[str, Any] | None = None,
) -> list[int] | None:
    buffer_path = latency_buffer_path(runs_dir, mode, "cuphy", cells, summary)
    text = buffer_path.read_text(encoding="utf-8")
    counts = {
        channel: int(count)
        for channel, count in re.findall(
            r"^\s+(PRACH|PDCCH|PUCCH|PDSCH|PUSCH)\s+ctx\[\d+\]"
            r"\s+SM allocated:\s+(\d+)",
            text,
            re.MULTILINE,
        )
    }
    order = ("PRACH", "PDCCH", "PUCCH", "PDSCH", "PUSCH")
    if not all(channel in counts for channel in order):
        return None
    return [counts[channel] for channel in order]


def combine(
    runs_dir: Path,
    mode: str,
    slots: int,
    cells: int,
    template_path: Path | None,
) -> dict:
    if template_path is not None:
        with template_path.open("r", encoding="utf-8") as template_file:
            template = json.load(template_file)
    else:
        metadata_path = runs_dir / mode / "cuphy/prepared_test_config.json"
        with metadata_path.open("r", encoding="utf-8") as metadata_file:
            template = {"testConfig": json.load(metadata_file)}

    summary = load_run_summary(runs_dir, mode)
    return_codes = summary.get("return_codes")
    if not isinstance(return_codes, dict) or any(
        type(return_codes.get(role)) is not int or return_codes[role] != 0
        for role in ("cuphy", "cumac")
    ):
        raise ValueError(f"{mode}: both workloads must exit successfully; return_codes={return_codes!r}")
    cuphy = parse_role(runs_dir, mode, "cuphy", cells, summary)
    cumac = parse_role(runs_dir, mode, "cumac", cells, summary)
    if len(cumac.get("MAC", [])) != slots:
        raise ValueError(
            f"{mode}: expected {slots} MAC samples, found {len(cumac.get('MAC', []))}"
        )

    combined = copy.deepcopy(template)
    for key in list(combined):
        if key not in ("testConfig", "constraints"):
            del combined[key]
    cell_key = f"{cells:02d}+00"
    combined[cell_key] = cuphy
    combined[cell_key]["MAC"] = cumac["MAC"]

    test_config = combined["testConfig"]
    test_config["yaml"] = str(
        runs_dir / mode / "cuphy" / "effective_config.yaml"
    )
    test_config["sweeps"] = slots
    test_config["start"] = cells
    test_config["cap"] = cells
    test_config["freq"] = summary.get("frequency_mhz", test_config.get("freq"))
    test_config["ldpc_algorithm_index"] = summary.get("ldpc_algorithm_index")
    # Saved measurements keep their execution identity when analyzed elsewhere.
    # Older summaries can only provide the revision captured during preparation.
    test_config["git_commit"] = (
        summary.get("execution_git_commit") or test_config.get("git_commit") or "unknown"
    )
    test_config["is_mac"] = True
    test_config["is_mac_timer"] = True
    test_config["is_use_green_contexts"] = mode == "green"
    mps = summary.get("mps", {})
    test_config["mps"] = mps
    test_config["static_partition_sms"] = mps.get("static_sm_counts")
    test_config["mps_policy"] = summary.get("mps_policy")
    test_config["process_modes"] = {"cuphy": "graphs", "cumac": "streams"}

    requested_target = summary.get("cuphy_target")
    measured_target = applied_target(runs_dir, mode, cells, summary)
    cuphy_requested = [int(value) for value in test_config.get("target", [])]
    cumac_config_path = runs_dir / mode / "cumac/prepared_test_config.json"
    with cumac_config_path.open("r", encoding="utf-8") as metadata_file:
        cumac_config = json.load(metadata_file)
    cumac_target = [int(value) for value in cumac_config["target"]]
    if len(cumac_target) != 1:
        raise ValueError("expected one cuMAC SM target")
    target = [*(measured_target or cuphy_requested), *cumac_target]
    if requested_target is not None:
        test_config["requestedTarget"] = [*requested_target, *cumac_target]
    test_config["target"] = target
    test_config["smAllocation"] = str(target)
    if "constraints" not in combined:
        # Reuse the established cuPHY budgets and YAML overrides.
        from measure.TDD.check_cell_capacity import check_cell_capacity
        budget_input = copy.deepcopy(combined)
        # The helper infers its usecase from a legacy filename suffix. Inline
        # YAML configurations have a different filename; this tool parses F08.
        budget_input["testConfig"]["config"] = "example_cubb_F08.json"
        budget_input[cell_key].pop("MAC", None)
        with redirect_stdout(io.StringIO()):
            check_cell_capacity(budget_input)
        combined["constraints"] = budget_input["constraints"]
    # No cuMAC deadline has been established for this workload.
    combined.setdefault("constraints", {}).pop("MAC", None)
    combined["constraints"].pop("MAC2", None)

    return combined


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slots", type=int, default=300)
    parser.add_argument("--cells", type=int, default=17)
    parser.add_argument("--template", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--mode",
        choices=("all", "static", "green"),
        default="all",
    )
    args = parser.parse_args()
    if args.slots <= 0 or args.cells <= 0:
        parser.error("--slots and --cells must be positive")

    modes = ("static", "green") if args.mode == "all" else (args.mode,)
    runs_dir = args.runs_dir.resolve()
    for mode in modes:
        output = runs_dir / mode / f"{mode}_combined_sweep_graphs_avg_F08.json"
        data = combine(runs_dir, mode, args.slots, args.cells, args.template)
        with output.open("w", encoding="utf-8") as output_file:
            json.dump(data, output_file, indent=2)
            output_file.write("\n")
        print(output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
