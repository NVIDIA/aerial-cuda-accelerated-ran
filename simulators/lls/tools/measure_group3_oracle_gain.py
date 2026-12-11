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

"""Measure oracle constellation-gain statistics for a six-PRB MMSE run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from aerial_lls.pusch import PuschPerformancePlan
from aerial_lls.pusch import receiver_performance as receiver_module
from aerial_lls.regression.applications.performance.group3_mcs_search import (
    _resolved_config,
)
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.numerical_policy import RuntimeConfig

original = receiver_module._data_post_eq_evm_energies
observed: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []


def measure(config, equalized_symbols, reference_symbols):
    signal, error = original(config, equalized_symbols, reference_symbols)
    values = equalized_symbols
    first = 12 * (config.allocation.start_prb_one_based - 1)
    count = 12 * config.allocation.rb_size
    frequency = torch.arange(
        first, first + count, dtype=torch.int64, device=values.device
    )
    if config.transform_precoding:
        values = values.clone()
        values[frequency] = count**0.5 * torch.fft.ifft(values[frequency], dim=0)
    occupied = []
    for position, symbol in enumerate(config.receiver_symbols):
        if symbol in config.dmrs.symbols:
            if config.dmrs.cdm_groups_without_data == 1:
                occupied.append(values[frequency[1::2], position, :])
        else:
            occupied.append(values[frequency, position, :])
    estimates = torch.cat(occupied, dim=0)
    references = reference_symbols.to(dtype=estimates.dtype)
    cross = torch.sum(estimates * torch.conj(references)).real
    estimate_energy = torch.sum(torch.abs(estimates) ** 2).real
    observed.append(
        (signal.detach(), error.detach(), cross.detach(), estimate_energy.detach())
    )
    return signal, error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--post-sinr-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    source = json.loads(args.post_sinr_json.read_text(encoding="utf-8"))
    if (
        source["schema"] != "lls.group3-post-sinr.v1"
        or source["configuration"]["pusch_allocation_prbs"] != 6
        or {case["case_id"] for case in source["cases"]} != set(range(7911, 7919))
    ):
        raise ValueError("Expected eight six-PRB Group 3 post-SINR cases")
    receiver_module._data_post_eq_evm_energies = measure
    runtime = RuntimeConfig.create(
        device=args.device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=1,
        workload="performance",
        backend="prepared",
    )
    policy = ExecutionPolicy(
        device=args.device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=1,
        optimization_backend="prepared",
    )
    rows = []
    with runtime.activated():
        for case in source["cases"]:
            case_id = case["case_id"]
            for snr in (-6, 0):
                observed.clear()
                config = _resolved_config(
                    case_id,
                    snr,
                    0,
                    2,
                    estimated_channel_estimator=1,
                    allocation_resource_blocks=6,
                )
                plan = PuschPerformancePlan(config, policy)
                try:
                    result = plan.run(None)
                    raw_db = float(result.data_evm_post_eq_sinr_db)
                finally:
                    plan.close()
                sums = [
                    sum(float(entry[index]) for entry in observed) for index in range(4)
                ]
                expected_db = next(
                    point["data_evm_post_eq_sinr_db"]
                    for point in case["snr_results"]
                    if point["snr_db"] == snr
                )
                if len(observed) != 40 or abs(raw_db - expected_db) > 0.03:
                    raise ValueError(
                        f"TC{case_id} @ {snr}: slots={len(observed)}, "
                        f"eager={raw_db:.5f}, graph={expected_db:.5f}"
                    )
                reconstructed_db = 10 * math.log10(sums[0] / sums[1])
                if abs(reconstructed_db - raw_db) > 0.001:
                    raise ValueError(f"Raw energy mismatch at TC{case_id} @ {snr}")
                rows.append(
                    {
                        "case_id": case_id,
                        "snr_db": snr,
                        "signal_energy": sums[0],
                        "error_energy": sums[1],
                        "cross_energy": sums[2],
                        "estimate_energy": sums[3],
                        "raw_db": raw_db,
                        "graph_db": expected_db,
                    }
                )
                print(
                    f"TC{case_id} @ {snr:>3}: raw {raw_db:.3f} dB, "
                    f"graph {expected_db:.3f} dB, cross/signal "
                    f"{sums[2] / sums[0]:.4f}",
                    flush=True,
                )

    group_gains = {}
    for group, ids in (
        ("one_layer", range(7911, 7915)),
        ("two_layer", range(7915, 7919)),
    ):
        for snr in (-6, 0):
            selected = [
                row for row in rows if row["case_id"] in ids and row["snr_db"] == snr
            ]
            group_gains[f"{group}_{snr}"] = sum(
                row["cross_energy"] for row in selected
            ) / sum(row["signal_energy"] for row in selected)
    for row in rows:
        group = "one_layer" if row["case_id"] < 7915 else "two_layer"
        gain = group_gains[f"{group}_{row['snr_db']}"]
        corrected_error = (
            row["estimate_energy"] / gain**2
            - 2 * row["cross_energy"] / gain
            + row["signal_energy"]
        )
        row["gain_adjusted_db"] = 10 * math.log10(
            row["signal_energy"] / corrected_error
        )

    payload = {
        "allocation_prbs": 6,
        "frames_per_point": 2,
        "estimator": "MMSE",
        "group_gains": group_gains,
        "points": rows,
        "method": (
            "10log10(S / (H/g^2 - 2C/g + S)), g=sum(C)/sum(S) by layer group and SNR"
        ),
    }
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Group gains:", group_gains, flush=True)


if __name__ == "__main__":
    main()
