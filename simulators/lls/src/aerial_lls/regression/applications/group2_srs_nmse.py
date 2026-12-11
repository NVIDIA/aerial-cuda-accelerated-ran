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

"""One-slot Group-2 PDSCH SRS NMSE versus the physical CDL channel."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import torch

from aerial_lls.channel.genie import genieChannel
from aerial_lls.pdsch.performance_config import (
    build_performance_system,
    performance_row,
)
from aerial_lls.regression.parallel_cases import worker_device
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.numerical_policy import RuntimeConfig
from aerial_lls.sim.runsim.configuration import resolve_runsim_configuration
from aerial_lls.sim.runsim.executor import (
    RunSimWorkflow,
    RunSimWorkflowDriver,
    execute_prepared_runsim_campaign,
    prepare_runsim_campaign,
)
from aerial_lls.sim.session.session import SimulationSession

GROUP2_SRS_NMSE_CASES = frozenset({3704, 3720, 3736, 3752})
SRS_ESTIMATORS = {"mmse": 0, "rkhs": 1, "dft": 2}


def _srs_prg_energy(
    estimate: torch.Tensor,
    channel: torch.Tensor,
    pdu: object,
    output: object,
) -> tuple[float, float]:
    """Compare each sounding PRG and port with the same physical SRS REs."""

    prg = int(output.prgSize)
    n_prbs = int(output.nPrbsPerHop)
    start_prb = int(output.hopStartPrbs[0])
    if prg < 1 or n_prbs < 1 or n_prbs % prg:
        raise ValueError("SRS NMSE requires a complete PRG allocation")
    comb = int(pdu.combSize)
    offset = int(pdu.combOffset)
    if comb not in (2, 4) or not 0 <= offset < comb:
        raise ValueError("invalid SRS comb for NMSE measurement")
    count = n_prbs // prg
    first = int(output.startValidPrg)
    measured = estimate[first : first + count]
    if measured.shape != (count, channel.shape[2], channel.shape[3]):
        raise ValueError("SRS estimate and physical channel dimensions differ")
    device = channel.device
    prbs = start_prb + torch.arange(n_prbs, device=device)
    tones = 12 * prbs[:, None] + offset + comb * torch.arange(12 // comb, device=device)
    indices = tones.reshape(count, prg * (12 // comb))
    symbol = int(pdu.timeStartPosition)
    if indices.max().item() >= channel.shape[0] or not 0 <= symbol < channel.shape[1]:
        raise ValueError("SRS sounding REs are outside the physical channel")
    truth = channel[indices, symbol].mean(dim=1)
    error_energy = torch.sum(torch.abs(measured - truth) ** 2)
    reference_energy = torch.sum(torch.abs(truth) ** 2)
    error = float(error_energy.item())
    reference = float(reference_energy.item())
    if not math.isfinite(error) or not math.isfinite(reference) or reference <= 0:
        raise ValueError("SRS NMSE energy must be finite and nonzero")
    return error, reference


def _db(error: float, reference: float) -> float:
    return 10.0 * math.log10(error / reference) if error > 0 else -math.inf


def _measure_slot(accepted: object) -> dict[str, Any]:
    system = accepted.SysPar
    states = accepted.gNB.Phy.srsState
    current_time = (
        (int(system.SimCtrl.global_idxSlot) - 1) * 0.001 / (2 ** int(system.carrier.mu))
    )
    rows = []
    noisy_error = clean_error = reference_total = 0.0
    for ue, pdu in enumerate(system.srs):
        state = states[f"rnti_{int(pdu.RNTI)}"]
        if not hasattr(state, "srsOutput_noNoise"):
            raise RuntimeError("SRS NMSE requires the clean SRS receiver pass")
        physical = genieChannel(
            system.Chan_UL[ue],
            system.SimCtrl,
            current_time,
            system.carrier,
        )
        if not isinstance(physical, torch.Tensor):
            physical = torch.as_tensor(physical)
        noisy_output = state.srsOutput
        clean_output = state.srsOutput_noNoise
        noisy, reference = _srs_prg_energy(
            noisy_output.HestPhysical,
            physical,
            pdu,
            noisy_output,
        )
        clean, clean_reference = _srs_prg_energy(
            clean_output.HestPhysical,
            physical,
            pdu,
            clean_output,
        )
        if not math.isclose(reference, clean_reference, rel_tol=1e-6):
            raise RuntimeError("noisy and clean SRS reference energies differ")
        rows.append(
            {
                "ue": ue,
                "rnti": int(pdu.RNTI),
                "symbol": int(pdu.timeStartPosition),
                "sounding_prbs": int(noisy_output.nPrbsPerHop),
                "prg_size": int(noisy_output.prgSize),
                "ports": int(noisy_output.HestPhysical.shape[-1]),
                "nmse_db": _db(noisy, reference),
                "clean_nmse_db": _db(clean, reference),
                "error_energy": noisy,
                "clean_error_energy": clean,
                "reference_energy": reference,
            }
        )
        noisy_error += noisy
        clean_error += clean
        reference_total += reference
    if not rows:
        raise RuntimeError("SRS NMSE received no sounding UEs")
    return {
        "per_user": rows,
        "nmse_db": _db(noisy_error, reference_total),
        "clean_nmse_db": _db(clean_error, reference_total),
        "ue_mean_nmse_db": sum(row["nmse_db"] for row in rows) / len(rows),
        "error_energy": noisy_error,
        "clean_error_energy": clean_error,
        "reference_energy": reference_total,
    }


def run_group2_case_srs_nmse(
    case_id: int,
    snr_db_values: Sequence[float],
    runtime: dict[str, Any],
) -> dict[str, Any]:
    """Run independent one-slot trials at absolute SNR points for one case.

    Args:
        case_id: Group 2 PDSCH case identifier.
        snr_db_values: Absolute SNR values in dB.
        runtime: Device, backend, graph, and estimator settings.

    Returns:
        Per-SNR SRS NMSE measurements and elapsed runtime.

    Raises:
        ValueError: If the case, estimator, or SNR values are unsupported.
    """

    if case_id not in GROUP2_SRS_NMSE_CASES:
        raise ValueError(f"SRS NMSE does not support case {case_id}")
    estimator = str(runtime["srs_channel_estimator"])
    if estimator not in SRS_ESTIMATORS:
        raise ValueError(f"unsupported SRS estimator {estimator}")
    values = tuple(float(value) for value in snr_db_values)
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("SRS NMSE needs finite SNR values")
    device = worker_device(str(runtime["device"]))
    backend = str(runtime["backend"])
    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=int(runtime["torch_threads"]),
        workload="performance",
        backend=backend,
        graph_scope="stage",
        graph_warmup=int(runtime["graph_warmup"]),
        plan_cache_mib=int(runtime["plan_cache_mib"]),
        require_graph=bool(runtime["require_graph"]),
        report_backend_decisions=bool(runtime["report_backend_decisions"]),
    )
    policy = ExecutionPolicy(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=int(runtime["torch_threads"]),
        optimization_backend=backend,  # type: ignore[arg-type]
        graph_warmup=int(runtime["graph_warmup"]),
        plan_cache_mib=int(runtime["plan_cache_mib"]),
        require_graph=bool(runtime["require_graph"]),
        report_backend_decisions=bool(runtime["report_backend_decisions"]),
    )
    case = performance_row(case_id)
    rows = []
    started = time.perf_counter()
    with runtime_config.activated():
        for snr_db in values:
            point_started = time.perf_counter()
            system = build_performance_system(
                case.as_sequence(),
                frames=1,
                offset=snr_db - float(case.required_snr_db),
            )
            system.SimCtrl.N_slot_run = 1
            system.SimCtrl.alg.srs_chEst_alg_selector = SRS_ESTIMATORS[estimator]
            system.SimCtrl.reportSrsPhysicalHest = True
            system.SimCtrl.checkSrsHestErr = 1
            resolved = resolve_runsim_configuration(system, source="pdsch-performance")
            workflow = RunSimWorkflow(
                configuration=resolved,
                signature_key=resolved.signature_sha256,
                numerology=resolved.numerology,
                logical_slot_count=resolved.logical_slot_count,
                ue_count=resolved.ue_count,
            )
            with SimulationSession(
                policy,
                topology=resolved.topology,
                channel_drivers=(RunSimWorkflowDriver(),),
                rng_shadow_validation=False,
            ) as session:
                prepared = prepare_runsim_campaign(session, workflow, reusable=False)
                accepted = execute_prepared_runsim_campaign(
                    session, prepared
                ).accepted.raw
                measurement = _measure_slot(accepted)
            rows.append(
                {
                    "snr_db": snr_db,
                    **measurement,
                    "runtime_seconds": time.perf_counter() - point_started,
                }
            )
    return {
        "case_id": case_id,
        "channel": "pdsch",
        "propagation_channel": case.channel,
        "users": len(rows[0]["per_user"]),
        "device": device,
        "snr_results": rows,
        "runtime_seconds": time.perf_counter() - started,
    }


__all__ = ["GROUP2_SRS_NMSE_CASES", "run_group2_case_srs_nmse"]
