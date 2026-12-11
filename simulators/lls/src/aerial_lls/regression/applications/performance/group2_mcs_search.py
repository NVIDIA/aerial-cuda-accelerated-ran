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

"""Find per-UE or UE-group Mode-7 MCS-table-2 TBER boundaries."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import torch

from aerial_lls.pdsch.performance import execute_performance_system
from aerial_lls.pdsch.performance_config import (
    build_performance_system,
    performance_row,
)
from aerial_lls.pusch import mmimo_performance_config
from aerial_lls.regression.applications.performance.group3_mcs_search import (
    CONFIRMATION_FRAMES,
    MCS_MAX,
    MCS_MIN,
    MCS_TABLE_INTERNAL,
    MCS_TABLE_NUMBER,
    SEARCH_FRAMES,
    TBER_TARGET,
)
from aerial_lls.regression.parallel_cases import worker_device
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.numerical_policy import RuntimeConfig
from aerial_lls.sim.measurements import mean_reported_db
from aerial_lls.sim.slots.pusch_mmimo import PuschMmimoPerformancePlan

GROUP2_DEFAULT_SNR_DB = tuple(float(value) for value in range(-6, 31, 6))
GROUP2_REQUIRED_SNR_STEPS_DB = (1.0, 0.5, 0.25)
# Group-4 AWGN Mode-11 boundaries reported in run_perfsim_validation.md
# Section 7. Each value is the interpolated SNR where TBER reaches 0.3 for
# the corresponding table-2 MCS index.
MCS_TABLE2_AWGN_SNR_AT_TBER_0P3_DB = (
    -4.68,
    -2.99,
    -0.60,
    1.31,
    3.01,
    5.07,
    6.17,
    7.02,
    7.90,
    8.84,
    9.31,
    10.67,
    11.74,
    12.75,
    13.58,
    14.29,
    15.34,
    16.21,
    17.09,
    18.12,
    19.34,
    19.88,
    21.17,
    22.09,
    22.91,
    23.80,
    24.45,
    26.59,
)
GROUP2_SECTION_5_1_MCS = {
    3704: (10, 17, 23, 27, 27, 27, 27),
    3720: (6, 16, 23, 27, 27, 27, 27),
    3736: (3, 13, 17, 18, 19, 19, 19),
    3752: (0, 5, 10, 11, 11, 11, 11),
    7704: (4, 10, 16, 23, 27, 27, 27),
    7720: (6, 14, 19, 25, 27, 27, 27),
    7736: (3, 10, 17, 23, 27, 27, 27),
}


def _per_user_projection(
    *,
    case_id: int,
    channel: str,
    snr_db: float,
    mcs: int,
    frames: int,
    transport_blocks: Sequence[int],
    transport_block_errors: Sequence[int],
    runtime_seconds: float,
    equation_post_eq_snr_db: Sequence[float | None] | None = None,
    dmrs_evm_post_eq_snr_db: Sequence[float | None] | None = None,
    data_evm_post_eq_snr_db: Sequence[float | None] | None = None,
) -> dict[str, Any]:
    blocks = tuple(int(value) for value in transport_blocks)
    errors = tuple(int(value) for value in transport_block_errors)
    if not blocks or len(blocks) != len(errors) or any(value <= 0 for value in blocks):
        raise ValueError("per-UE transport-block counters must be aligned and positive")
    per_user_tber = tuple(error / total for error, total in zip(errors, blocks))
    maximum = max(per_user_tber)
    mean = sum(per_user_tber) / len(per_user_tber)
    result = {
        "case_id": int(case_id),
        "channel": channel,
        "snr_db": float(snr_db),
        "mcs": int(mcs),
        "mcs_table": MCS_TABLE_NUMBER,
        "frames": int(frames),
        "per_user_transport_blocks": list(blocks),
        "per_user_transport_block_errors": list(errors),
        "per_user_tber": list(per_user_tber),
        "max_per_user_tber": maximum,
        "mean_per_user_tber": mean,
        # The shared search contract deliberately uses the worst UE rather
        # than an aggregate that could conceal one failing UE.
        "tber": maximum,
        "passed": all(value < TBER_TARGET for value in per_user_tber),
        "runtime_seconds": float(runtime_seconds),
    }
    if equation_post_eq_snr_db is not None:
        result["per_user_equation_post_eq_snr_db"] = list(equation_post_eq_snr_db)
    if dmrs_evm_post_eq_snr_db is not None:
        result["per_user_dmrs_evm_post_eq_snr_db"] = list(dmrs_evm_post_eq_snr_db)
    if data_evm_post_eq_snr_db is not None:
        result["per_user_data_evm_post_eq_snr_db"] = list(data_evm_post_eq_snr_db)
    return result


def _apply_required_snr_acceptance(
    trial: dict[str, Any],
    tber_reduction: str,
) -> dict[str, Any]:
    """Apply the selected per-UE reduction to one required-SNR trial."""

    if tber_reduction == "worst-ue":
        acceptance_tber = float(trial["max_per_user_tber"])
    elif tber_reduction == "mean-ue":
        acceptance_tber = float(trial["mean_per_user_tber"])
    else:
        raise ValueError("required-SNR TBER reduction must be worst-ue or mean-ue")
    trial["required_snr_tber_reduction"] = tber_reduction
    trial["required_snr_acceptance_tber"] = acceptance_tber
    trial["passed"] = acceptance_tber < TBER_TARGET
    return trial


def _run_pusch_trial(
    case_id: int,
    snr_db: float,
    mcs: int,
    frames: int,
    policy: ExecutionPolicy,
    srs_channel_estimator: int | None = None,
) -> dict[str, Any]:
    base = mmimo_performance_config(case_id)
    config = mmimo_performance_config(
        case_id,
        frame_count=frames,
        snr_offset_db=float(snr_db) - float(base.spec.required_snr_db),
        mcs_table=MCS_TABLE_INTERNAL,
        mcs_index=mcs,
    )
    if srs_channel_estimator is not None:
        config = replace(
            config,
            srs=replace(
                config.srs,
                algorithm=replace(
                    config.srs.algorithm,
                    estimator=srs_channel_estimator,
                ),
            ),
        )
    plan = PuschMmimoPerformancePlan(config, policy)
    started = time.perf_counter()
    try:
        result = plan.run()
        blocks = result.per_user_transport_blocks.tolist()
        errors = result.per_user_transport_block_errors.tolist()
        equation = result.per_user_equation_post_eq_snr_db.tolist()
        dmrs_evm = result.per_user_dmrs_evm_post_eq_snr_db.tolist()
        data_evm = result.per_user_data_evm_post_eq_snr_db.tolist()
    finally:
        plan.close()
    return _per_user_projection(
        case_id=case_id,
        channel="pusch",
        snr_db=snr_db,
        mcs=mcs,
        frames=frames,
        transport_blocks=blocks,
        transport_block_errors=errors,
        runtime_seconds=time.perf_counter() - started,
        equation_post_eq_snr_db=equation,
        dmrs_evm_post_eq_snr_db=dmrs_evm,
        data_evm_post_eq_snr_db=data_evm,
    )


def _resolved_pdsch_system(
    case_id: int,
    snr_db: float,
    mcs: int,
    frames: int,
    srs_channel_estimator: int | None = None,
) -> object:
    row = performance_row(case_id)
    system = build_performance_system(
        row.as_sequence(),
        frames=frames,
        offset=float(snr_db) - float(row.required_snr_db),
    )
    for pdu in system.pdsch:
        pdu.mcsTable = MCS_TABLE_INTERNAL
        pdu.mcsIndex = int(mcs)
    if srs_channel_estimator is not None:
        system.SimCtrl.alg.srs_chEst_alg_selector = srs_channel_estimator
    system.SimCtrl.collectDmrsEvm = 1
    system.SimCtrl.collectDataEvm = 1
    return system


def _mean_equation_snr_db(values: Sequence[float]) -> float | None:
    """Average last-DMRS per-slot equation SINR reports directly in dB."""

    if not values:
        return None
    return float(mean_reported_db(values).item())


def _mean_complete_reported_db(
    values: Sequence[float | None],
) -> float | None:
    """Average every UE in dB, or report missing when any UE is missing."""

    if not values or any(value is None for value in values):
        return None
    return float(mean_reported_db([float(value) for value in values]).item())


def _run_pdsch_trial(
    case_id: int,
    snr_db: float,
    mcs: int,
    frames: int,
    srs_channel_estimator: int | None = None,
) -> dict[str, Any]:
    system = _resolved_pdsch_system(
        case_id=case_id,
        snr_db=snr_db,
        mcs=mcs,
        frames=frames,
        srs_channel_estimator=srs_channel_estimator,
    )
    started = time.perf_counter()
    accepted = execute_performance_system(system)
    values = accepted.SysPar.SimCtrl.results.pdsch
    equation_post_eq_snr_db = []
    dmrs_evm_post_eq_snr_db = []
    data_evm_post_eq_snr_db = []
    for value in values:
        equation_values = tuple(float(item) for item in value.equationPostEqSinrDb)
        equation_post_eq_snr_db.append(_mean_equation_snr_db(equation_values))
        signal_energy = float(value.dmrsEvmSignalEnergy)
        error_energy = float(value.dmrsEvmErrorEnergy)
        dmrs_evm_post_eq_snr_db.append(
            None
            if signal_energy <= 0.0 or error_energy <= 0.0
            else 10.0
            * torch.log10(
                torch.as_tensor(signal_energy / error_energy, dtype=torch.float64)
            ).item()
        )
        data_signal_energy = float(value.dataEvmSignalEnergy)
        data_error_energy = float(value.dataEvmErrorEnergy)
        data_evm_post_eq_snr_db.append(
            None
            if data_signal_energy <= 0.0 or data_error_energy <= 0.0
            else 10.0
            * torch.log10(
                torch.as_tensor(
                    data_signal_energy / data_error_energy,
                    dtype=torch.float64,
                )
            ).item()
        )
    return _per_user_projection(
        case_id=case_id,
        channel="pdsch",
        snr_db=snr_db,
        mcs=mcs,
        frames=frames,
        transport_blocks=[int(value.tbCnt) for value in values],
        transport_block_errors=[int(value.tbErrorCnt) for value in values],
        runtime_seconds=time.perf_counter() - started,
        equation_post_eq_snr_db=equation_post_eq_snr_db,
        dmrs_evm_post_eq_snr_db=dmrs_evm_post_eq_snr_db,
        data_evm_post_eq_snr_db=data_evm_post_eq_snr_db,
    )


def _screen_group2_per_user_mcs_bounds(
    user_count: int,
    lows: list[int],
    highs: list[int],
    run: Callable[[int, int, str], dict[str, Any]],
    target: float,
) -> None:
    """Screen shared midpoint trials while updating each UE's MCS bounds."""
    while True:
        probes: dict[int, list[int]] = {}
        for ue in range(user_count):
            if highs[ue] - lows[ue] > 1:
                midpoint = (lows[ue] + highs[ue]) // 2
                probes.setdefault(midpoint, []).append(ue)
        if not probes:
            break
        for midpoint in sorted(probes):
            trial = run(midpoint, SEARCH_FRAMES, "binary-screen")
            rates = trial["per_user_tber"]
            for ue in probes[midpoint]:
                if float(rates[ue]) < target:
                    lows[ue] = midpoint
                else:
                    highs[ue] = midpoint


def _append_confirmed_group2_user_mcs(
    ue: int,
    screened: int,
    run: Callable[[int, int, str], dict[str, Any]],
    target: float,
    selected: list[int | None],
) -> None:
    """Append the confirmed MCS for one UE, including downward and upward probes."""
    candidate = max(MCS_MIN, screened)
    confirmation = run(candidate, CONFIRMATION_FRAMES, "confirm")
    if float(confirmation["per_user_tber"][ue]) >= target:
        while candidate > MCS_MIN:
            candidate -= 1
            confirmation = run(candidate, CONFIRMATION_FRAMES, "confirm-down")
            if float(confirmation["per_user_tber"][ue]) < target:
                break
        if float(confirmation["per_user_tber"][ue]) >= target:
            selected.append(None)
            return
    while candidate < MCS_MAX:
        upper = run(candidate + 1, CONFIRMATION_FRAMES, "confirm-up")
        if float(upper["per_user_tber"][ue]) >= target:
            break
        candidate += 1
    selected.append(candidate)


def _project_group2_confirmation_rows(
    selected: Sequence[int | None], trials: Sequence[dict[str, Any]]
) -> list[dict[str, Any] | None]:
    """Project each selected UE's latest confirmation trial into the existing report."""
    confirmations = []
    for ue, mcs in enumerate(selected):
        trial = next(
            (
                trial
                for trial in reversed(trials)
                if mcs is not None
                and int(trial["mcs"]) == mcs
                and (int(trial["frames"]) == CONFIRMATION_FRAMES)
            ),
            None,
        )
        confirmations.append(
            None
            if trial is None
            else {
                "ue": ue,
                "mcs": mcs,
                "tber": trial["per_user_tber"][ue],
                "equation_post_eq_snr_db": trial.get(
                    "per_user_equation_post_eq_snr_db", [None] * len(selected)
                )[ue],
                "dmrs_evm_post_eq_snr_db": trial.get(
                    "per_user_dmrs_evm_post_eq_snr_db", [None] * len(selected)
                )[ue],
                "data_evm_post_eq_snr_db": trial.get(
                    "per_user_data_evm_post_eq_snr_db", [None] * len(selected)
                )[ue],
            }
        )
    return confirmations


def _validate_group2_required_snr_search(
    channel: str,
    frames: int,
    search_limit_db: float,
    mcs_override: int | None,
    tber_reduction: str,
) -> None:
    """Validate the existing channel, frame, search-range, MCS and reduction contract."""
    if channel not in {"pusch", "pdsch"}:
        raise ValueError("Group-2 required-SNR search supports PUSCH/PDSCH")
    if frames < 1:
        raise ValueError("required-SNR search frame count must be positive")
    if search_limit_db < GROUP2_REQUIRED_SNR_STEPS_DB[0]:
        raise ValueError("required-SNR search limit must be at least 1 dB")
    if mcs_override is not None and (not MCS_MIN <= mcs_override <= MCS_MAX):
        raise ValueError(f"required-SNR MCS must be in [{MCS_MIN}, {MCS_MAX}]")
    if tber_reduction not in {"worst-ue", "mean-ue"}:
        raise ValueError("required-SNR TBER reduction must be worst-ue or mean-ue")


def _bracket_group2_required_snr_downward(
    evaluate: Callable[[float, str], dict[str, Any]],
    authored_snr_db: float,
    baseline: dict[str, Any],
    coarse_step: float,
    search_limit_db: float,
    lower_failed: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Probe downwards from a passing baseline until the first failed bound or limit."""
    upper_passed = baseline
    offset = coarse_step
    while offset <= search_limit_db + 1e-09:
        trial = evaluate(authored_snr_db - offset, "coarse-down")
        if bool(trial["passed"]):
            upper_passed = trial
            offset += coarse_step
        else:
            lower_failed = trial
            break
    return (lower_failed, upper_passed)


def _bracket_group2_required_snr_upward(
    evaluate: Callable[[float, str], dict[str, Any]],
    authored_snr_db: float,
    baseline: dict[str, Any],
    coarse_step: float,
    search_limit_db: float,
    upper_passed: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Probe upwards from a failing baseline until the first passing bound or limit."""
    lower_failed = baseline
    offset = coarse_step
    while offset <= search_limit_db + 1e-09:
        trial = evaluate(authored_snr_db + offset, "coarse-up")
        if bool(trial["passed"]):
            upper_passed = trial
            break
        lower_failed = trial
        offset += coarse_step
    return (lower_failed, upper_passed)


def _refine_group2_required_snr_bracket(
    evaluate: Callable[[float, str], dict[str, Any]],
    lower_failed: dict[str, Any],
    upper_passed: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Refine the existing failed/passed SNR bracket in the configured step order."""
    for step in GROUP2_REQUIRED_SNR_STEPS_DB[1:]:
        probe_snr = float(lower_failed["snr_db"]) + step
        if probe_snr >= float(upper_passed["snr_db"]) - 1e-09:
            continue
        trial = evaluate(probe_snr, f"refine-{step:g}dB")
        if bool(trial["passed"]):
            upper_passed = trial
        else:
            lower_failed = trial
    return (lower_failed, upper_passed)


def search_per_user_one_snr(
    evaluate,
    *,
    user_count: int,
    previous_mcs: Sequence[int | None],
    target: float = TBER_TARGET,
) -> tuple[list[int | None], list[dict[str, Any]]]:
    """Find an independent MCS boundary for every UE with shared trials."""

    if user_count < 1 or len(previous_mcs) != user_count:
        raise ValueError("previous per-UE MCS values must match the UE count")
    trials: list[dict[str, Any]] = []
    caches: dict[int, dict[int, dict[str, Any]]] = {
        SEARCH_FRAMES: {},
        CONFIRMATION_FRAMES: {},
    }

    def run(mcs: int, frames: int, phase: str) -> dict[str, Any]:
        cache = caches[frames]
        if mcs not in cache:
            trial = evaluate(mcs, frames, phase)
            trial["phase"] = phase
            cache[mcs] = trial
            trials.append(trial)
        return cache[mcs]

    lows = [MCS_MIN - 1 if value is None else int(value) for value in previous_mcs]
    highs = [MCS_MAX + 1] * user_count
    _screen_group2_per_user_mcs_bounds(
        user_count=user_count, lows=lows, highs=highs, run=run, target=target
    )

    selected: list[int | None] = []
    for ue, screened in enumerate(lows):
        _append_confirmed_group2_user_mcs(
            ue=ue, screened=screened, run=run, target=target, selected=selected
        )
    return selected, trials


def search_group_one_snr(
    evaluate,
    *,
    previous_mcs: int | None,
    target: float = TBER_TARGET,
) -> tuple[int | None, list[dict[str, Any]]]:
    """Find one common MCS whose TBER is below target for every UE."""

    trials: list[dict[str, Any]] = []
    caches: dict[int, dict[int, dict[str, Any]]] = {
        SEARCH_FRAMES: {},
        CONFIRMATION_FRAMES: {},
    }

    def run(mcs: int, frames: int, phase: str) -> dict[str, Any]:
        cache = caches[frames]
        if mcs not in cache:
            trial = evaluate(mcs, frames, phase)
            trial["phase"] = phase
            cache[mcs] = trial
            trials.append(trial)
        return cache[mcs]

    low = MCS_MIN - 1 if previous_mcs is None else int(previous_mcs)
    high = MCS_MAX + 1
    while high - low > 1:
        midpoint = (low + high) // 2
        trial = run(midpoint, SEARCH_FRAMES, "binary-screen")
        if bool(trial["passed"]):
            low = midpoint
        else:
            high = midpoint

    candidate = max(MCS_MIN, low)
    confirmation = run(candidate, CONFIRMATION_FRAMES, "confirm")
    if not bool(confirmation["passed"]):
        while candidate > MCS_MIN:
            candidate -= 1
            confirmation = run(candidate, CONFIRMATION_FRAMES, "confirm-down")
            if bool(confirmation["passed"]):
                break
        if not bool(confirmation["passed"]):
            return None, trials
    while candidate < MCS_MAX:
        upper = run(candidate + 1, CONFIRMATION_FRAMES, "confirm-up")
        if not bool(upper["passed"]):
            break
        candidate += 1
    return candidate, trials


def run_group2_case_search(
    channel: str,
    case_id: int,
    snr_db_values: Sequence[float],
    runtime: dict[str, Any],
    search_scope: str = "per-ue",
) -> dict[str, Any]:
    """Search one Group-2 case per UE or with one MCS for the UE group."""

    if channel not in {"pusch", "pdsch"}:
        raise ValueError("Group-2 MCS search supports only PUSCH and PDSCH")
    if search_scope not in {"per-ue", "ue-group"}:
        raise ValueError("Group-2 MCS search scope must be per-ue or ue-group")
    values = tuple(float(value) for value in snr_db_values)
    if tuple(sorted(values)) != values or len(set(values)) != len(values):
        raise ValueError("MCS-search SNR values must be unique and ascending")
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
    if channel == "pusch":
        base = mmimo_performance_config(case_id)
        user_count = base.user_count
    else:
        row = performance_row(case_id)
        base = build_performance_system(row.as_sequence())
        user_count = int(base.SimCtrl.N_UE)
    rows: list[dict[str, Any]] = []
    all_trials: list[dict[str, Any]] = []
    previous_mcs: list[int | None] = [None] * user_count
    previous_group_mcs: int | None = None
    started = time.perf_counter()

    with runtime_config.activated():
        for snr_db in values:

            def evaluate(mcs: int, frames: int, phase: str) -> dict[str, Any]:
                trial = (
                    _run_pusch_trial(
                        case_id=case_id,
                        snr_db=snr_db,
                        mcs=mcs,
                        frames=frames,
                        policy=policy,
                    )
                    if channel == "pusch"
                    else _run_pdsch_trial(
                        case_id=case_id, snr_db=snr_db, mcs=mcs, frames=frames
                    )
                )
                trial["phase"] = phase
                return trial

            if search_scope == "ue-group":
                selected_group_mcs, trials = search_group_one_snr(
                    evaluate,
                    previous_mcs=previous_group_mcs,
                )
                selected = [selected_group_mcs] * user_count
            else:
                selected, trials = search_per_user_one_snr(
                    evaluate,
                    user_count=len(previous_mcs),
                    previous_mcs=previous_mcs,
                )
                selected_group_mcs = None
            all_trials.extend(trials)
            confirmations = _project_group2_confirmation_rows(selected, trials)
            rows.append(
                {
                    "case_id": case_id,
                    "channel": channel,
                    "snr_db": snr_db,
                    "selected_mcs_per_user": selected,
                    "selected_group_mcs": (
                        selected_group_mcs if search_scope == "ue-group" else None
                    ),
                    "confirmations_per_user": confirmations,
                    "trial_count": len(trials),
                }
            )
            previous_mcs = selected
            if search_scope == "ue-group":
                previous_group_mcs = selected_group_mcs

    if channel == "pusch":
        layers_per_user = base.pusch[0].allocation.layers
        propagation_channel = base.spec.channel
    else:
        row = performance_row(case_id)
        layers_per_user = int(base.pdsch[0].nrOfLayers)
        propagation_channel = row.channel
    return {
        "case_id": case_id,
        "channel": channel,
        "propagation_channel": propagation_channel,
        "users": user_count,
        "layers_per_user": layers_per_user,
        "device": device,
        "search_scope": search_scope,
        "snr_results": rows,
        "trials": all_trials,
        "runtime_seconds": time.perf_counter() - started,
    }


def _read_group2_boundary_measurement(
    boundary: dict[str, Any] | None, field: str
) -> float | None:
    """Read one optional required-SNR boundary measurement with the existing float conversion."""
    return None if boundary is None else float(boundary[field])


def run_group2_case_required_snr_search(
    channel: str,
    case_id: int,
    authored_snr_db: float,
    frames: int,
    runtime: dict[str, Any],
    search_limit_db: float = 10.0,
    mcs_override: int | None = None,
    tber_reduction: str = "worst-ue",
) -> dict[str, Any]:
    """Find the lowest 0.25 dB point satisfying the selected TBER rule."""

    _validate_group2_required_snr_search(
        channel=channel,
        frames=frames,
        search_limit_db=search_limit_db,
        mcs_override=mcs_override,
        tber_reduction=tber_reduction,
    )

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
    if channel == "pusch":
        base = mmimo_performance_config(case_id)
        authored_mcs = int(base.pusch[0].coding.mcs_index)
        users = base.user_count
        layers_per_user = base.pusch[0].allocation.layers
        propagation_channel = base.spec.channel
    else:
        row = performance_row(case_id)
        base = build_performance_system(row.as_sequence())
        authored_mcs = int(base.pdsch[0].mcsIndex)
        users = int(base.SimCtrl.N_UE)
        layers_per_user = int(base.pdsch[0].nrOfLayers)
        propagation_channel = row.channel
    mcs = authored_mcs if mcs_override is None else int(mcs_override)

    attempts: list[dict[str, Any]] = []
    cache: dict[float, dict[str, Any]] = {}
    started = time.perf_counter()
    srs_channel_estimator = runtime.get("srs_channel_estimator")

    def evaluate(snr_db: float, phase: str) -> dict[str, Any]:
        key = round(float(snr_db), 8)
        if key not in cache:
            trial = (
                _run_pusch_trial(
                    case_id=case_id,
                    snr_db=key,
                    mcs=mcs,
                    frames=frames,
                    policy=policy,
                    srs_channel_estimator=srs_channel_estimator,
                )
                if channel == "pusch"
                else _run_pdsch_trial(
                    case_id=case_id,
                    snr_db=key,
                    mcs=mcs,
                    frames=frames,
                    srs_channel_estimator=srs_channel_estimator,
                )
            )
            _apply_required_snr_acceptance(trial, tber_reduction)
            trial["phase"] = phase
            cache[key] = trial
            attempts.append(trial)
        return cache[key]

    lower_failed: dict[str, Any] | None = None
    upper_passed: dict[str, Any] | None = None
    with runtime_config.activated():
        baseline = evaluate(authored_snr_db, "authored")
        coarse_step = GROUP2_REQUIRED_SNR_STEPS_DB[0]
        if bool(baseline["passed"]):
            (lower_failed, upper_passed) = _bracket_group2_required_snr_downward(
                evaluate=evaluate,
                authored_snr_db=authored_snr_db,
                baseline=baseline,
                coarse_step=coarse_step,
                search_limit_db=search_limit_db,
                lower_failed=lower_failed,
            )
        else:
            (lower_failed, upper_passed) = _bracket_group2_required_snr_upward(
                evaluate=evaluate,
                authored_snr_db=authored_snr_db,
                baseline=baseline,
                coarse_step=coarse_step,
                search_limit_db=search_limit_db,
                upper_passed=upper_passed,
            )

        if lower_failed is not None and upper_passed is not None:
            (lower_failed, upper_passed) = _refine_group2_required_snr_bracket(
                evaluate, lower_failed, upper_passed
            )

    status = (
        "bounded"
        if lower_failed is not None and upper_passed is not None
        else "below-search-range"
        if upper_passed is not None
        else "above-search-range"
    )
    return {
        "case_id": case_id,
        "channel": channel,
        "propagation_channel": propagation_channel,
        "users": users,
        "layers_per_user": layers_per_user,
        "device": device,
        "mcs": mcs,
        "authored_mcs": authored_mcs,
        "mcs_table": MCS_TABLE_NUMBER,
        "tber_reduction": tber_reduction,
        "frames": frames,
        "authored_snr_db": float(authored_snr_db),
        "status": status,
        "required_snr_db": _read_group2_boundary_measurement(upper_passed, "snr_db"),
        "required_snr_worst_ue_tber": _read_group2_boundary_measurement(
            upper_passed, "max_per_user_tber"
        ),
        "required_snr_mean_ue_tber": _read_group2_boundary_measurement(
            upper_passed, "mean_per_user_tber"
        ),
        "required_snr_acceptance_tber": _read_group2_boundary_measurement(
            upper_passed, "required_snr_acceptance_tber"
        ),
        "adjacent_failed_snr_db": _read_group2_boundary_measurement(
            lower_failed, "snr_db"
        ),
        "adjacent_failed_worst_ue_tber": _read_group2_boundary_measurement(
            lower_failed, "max_per_user_tber"
        ),
        "adjacent_failed_mean_ue_tber": _read_group2_boundary_measurement(
            lower_failed, "mean_per_user_tber"
        ),
        "adjacent_failed_acceptance_tber": _read_group2_boundary_measurement(
            lower_failed, "required_snr_acceptance_tber"
        ),
        "attempts": attempts,
        "runtime_seconds": time.perf_counter() - started,
    }


def run_group2_case_post_snr(
    channel: str,
    case_id: int,
    snr_db_values: Sequence[float],
    frames: int,
    runtime: dict[str, Any],
    mcs: int = 0,
) -> dict[str, Any]:
    """Measure fixed-MCS post-SNR metrics averaged over every UE."""

    if channel not in {"pusch", "pdsch"}:
        raise ValueError("Group-2 post-SNR measurement supports PUSCH/PDSCH")
    values = tuple(float(value) for value in snr_db_values)
    if not values or tuple(sorted(values)) != values or len(set(values)) != len(values):
        raise ValueError("post-SNR values must be unique and ascending")
    if frames < 1:
        raise ValueError("post-SNR frame count must be positive")
    if not MCS_MIN <= mcs <= MCS_MAX:
        raise ValueError(f"post-SNR MCS must be in [{MCS_MIN}, {MCS_MAX}]")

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
    rows = []
    srs_channel_estimator = runtime.get("srs_channel_estimator")
    started = time.perf_counter()
    with runtime_config.activated():
        for snr_db in values:
            trial = (
                _run_pusch_trial(
                    case_id,
                    snr_db,
                    mcs,
                    frames,
                    policy,
                    srs_channel_estimator=srs_channel_estimator,
                )
                if channel == "pusch"
                else _run_pdsch_trial(
                    case_id,
                    snr_db,
                    mcs,
                    frames,
                    srs_channel_estimator=srs_channel_estimator,
                )
            )
            rates = trial["per_user_tber"]
            equation_values = trial["per_user_equation_post_eq_snr_db"]
            dmrs_values = trial["per_user_dmrs_evm_post_eq_snr_db"]
            data_values = trial["per_user_data_evm_post_eq_snr_db"]

            rows.append(
                {
                    "case_id": case_id,
                    "channel": channel,
                    "snr_db": snr_db,
                    "mcs": mcs,
                    "awgn_snr_at_tber_0p3_db": (
                        MCS_TABLE2_AWGN_SNR_AT_TBER_0P3_DB[mcs]
                    ),
                    "frames": frames,
                    "equation_post_eq_snr_db": _mean_complete_reported_db(
                        equation_values
                    ),
                    "dmrs_evm_post_eq_snr_db": _mean_complete_reported_db(dmrs_values),
                    "data_evm_post_eq_snr_db": _mean_complete_reported_db(data_values),
                    "per_user_tber": rates,
                    "per_user_equation_post_eq_snr_db": equation_values,
                    "per_user_dmrs_evm_post_eq_snr_db": dmrs_values,
                    "per_user_data_evm_post_eq_snr_db": data_values,
                    "runtime_seconds": trial["runtime_seconds"],
                }
            )

    if channel == "pusch":
        base = mmimo_performance_config(case_id)
        users = base.user_count
        layers_per_user = base.pusch[0].allocation.layers
        propagation_channel = base.spec.channel
    else:
        row = performance_row(case_id)
        base = build_performance_system(row.as_sequence())
        users = int(base.SimCtrl.N_UE)
        layers_per_user = int(base.pdsch[0].nrOfLayers)
        propagation_channel = row.channel
    return {
        "case_id": case_id,
        "channel": channel,
        "propagation_channel": propagation_channel,
        "users": users,
        "layers_per_user": layers_per_user,
        "device": device,
        "snr_results": rows,
        "runtime_seconds": time.perf_counter() - started,
    }


__all__ = [
    "GROUP2_DEFAULT_SNR_DB",
    "GROUP2_REQUIRED_SNR_STEPS_DB",
    "GROUP2_SECTION_5_1_MCS",
    "MCS_TABLE2_AWGN_SNR_AT_TBER_0P3_DB",
    "run_group2_case_search",
    "run_group2_case_required_snr_search",
    "run_group2_case_post_snr",
    "search_group_one_snr",
]
