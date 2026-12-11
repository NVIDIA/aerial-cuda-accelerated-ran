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

"""Find Group-3 PUSCH MCS-table-2 TBER boundaries over ascending SNR."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from aerial_lls.pusch import (
    PuschCaseConfig,
    PuschPerformancePlan,
    performance_manifest,
)
from aerial_lls.regression.parallel_cases import worker_device
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.numerical_policy import RuntimeConfig

MCS_TABLE_NUMBER = 2
MCS_TABLE_INTERNAL = 1
MCS_MIN = 0
MCS_MAX = 27
SEARCH_FRAMES = 1
CONFIRMATION_FRAMES = 5
TBER_TARGET = 0.3
POST_SINR_FRAMES = 2
REQUIRED_FRAMES = 5
REQUIRED_SNR_DELTA_DB = 0.25
GROUP3_REQUIRED_BOUNDARIES: dict[int, tuple[tuple[int, float], ...]] = {
    7911: (
        (0, -9.25),
        (3, -4.00),
        (6, 0.50),
        (9, 3.00),
        (12, 5.75),
        (15, 8.25),
        (18, 11.25),
        (21, 14.00),
        (24, 17.00),
        (27, 20.75),
    ),
    7912: (
        (0, -9.75),
        (3, -4.00),
        (6, 0.75),
        (9, 3.25),
        (12, 6.50),
        (15, 9.50),
        (18, 13.25),
        (21, 16.25),
        (24, 19.75),
        (27, 24.25),
    ),
    7913: (
        (0, -8.75),
        (3, -3.00),
        (6, 1.50),
        (9, 4.25),
        (12, 7.50),
        (15, 10.25),
        (18, 15.25),
        (21, 20.00),
        (24, 26.25),
    ),
    7914: (
        (0, -8.75),
        (3, -3.00),
        (6, 1.50),
        (9, 4.00),
        (12, 7.00),
        (15, 10.00),
        (18, 13.75),
        (21, 16.75),
        (24, 20.75),
        (27, 27.00),
    ),
    7915: (
        (0, -6.00),
        (3, -0.25),
        (6, 4.50),
        (9, 7.00),
        (12, 10.00),
        (15, 12.50),
        (18, 15.50),
        (21, 18.25),
        (24, 21.25),
        (27, 25.00),
    ),
    7916: (
        (0, -5.25),
        (3, 1.00),
        (6, 6.00),
        (9, 9.25),
        (12, 12.25),
        (15, 15.00),
        (18, 18.50),
        (21, 20.75),
        (24, 24.50),
        (27, 29.75),
    ),
    7917: (
        (0, -5.25),
        (3, 1.00),
        (6, 6.25),
        (9, 9.25),
        (12, 13.25),
        (15, 19.00),
        (18, 31.75),
        (21, 38.00),
    ),
    7918: (
        (0, -5.50),
        (3, 0.75),
        (6, 5.75),
        (9, 9.25),
        (12, 12.50),
        (15, 16.00),
        (18, 20.50),
        (21, 25.00),
    ),
}
GROUP3_REQUIRED_MCS = tuple(
    sorted(
        {
            mcs
            for boundaries in GROUP3_REQUIRED_BOUNDARIES.values()
            for mcs, _snr_db in boundaries
        }
    )
)

# Five-frame RKHS boundaries qualified at the same MCS points as the MMSE set.
GROUP3_RKHS_REQUIRED_SNR_DB: dict[int, tuple[float, ...]] = {
    7911: (-11.75, -5.00, -0.25, 2.50, 5.50, 8.00, 10.75, 13.50, 16.75, 20.25),
    7912: (-11.75, -4.75, 0.50, 2.75, 6.25, 9.50, 13.00, 16.00, 19.50, 24.25),
    7913: (-10.25, -3.75, 1.25, 4.00, 7.25, 10.25, 15.00, 19.75, 26.50),
    7914: (-10.50, -4.00, 1.00, 3.75, 6.75, 9.75, 13.00, 16.25, 20.00, 25.25),
    7915: (-8.50, -1.50, 3.75, 6.25, 9.25, 12.00, 14.75, 17.50, 20.50, 24.25),
    7916: (-7.50, 0.00, 5.50, 8.50, 11.75, 14.50, 18.00, 20.50, 24.25, 29.50),
    7917: (-7.25, 0.25, 5.75, 9.00, 13.00, 18.75, 32.00, 38.50),
    7918: (-7.50, -0.25, 5.25, 8.25, 11.75, 15.00, 19.00, 22.50),
}

# Five-frame DFT and perfect-channel boundaries at the same MCS points.
GROUP3_DFT_REQUIRED_SNR_DB: dict[int, tuple[float, ...]] = {
    7911: (-11.75, -5.00, 0.00, 2.75, 5.75, 8.25, 11.25, 14.00, 17.25, 21.00),
    7912: (-11.75, -4.75, 0.50, 3.00, 6.50, 9.50, 13.00, 16.00, 19.50, 24.25),
    7913: (-10.75, -3.75, 1.25, 4.00, 7.25, 10.25, 15.25, 20.25, 26.50),
    7914: (-10.75, -4.00, 1.00, 3.50, 6.75, 9.50, 12.75, 15.50, 18.75, 23.50),
    7915: (-8.50, -1.50, 3.75, 6.50, 9.75, 12.25, 15.50, 18.50, 21.50, 26.00),
    7916: (-7.50, -0.25, 5.50, 8.75, 11.75, 14.50, 18.00, 20.50, 24.00, 29.50),
    7917: (-7.50, 0.00, 5.75, 9.00, 13.00, 19.00, 32.75, 39.00),
    7918: (-7.50, -0.25, 5.00, 8.25, 11.50, 14.50, 17.75, 20.75),
}
GROUP3_PERFECT_REQUIRED_SNR_DB: dict[int, tuple[float, ...]] = {
    7911: (-11.75, -5.00, -0.25, 2.50, 5.50, 8.00, 10.75, 13.50, 16.75, 20.25),
    7912: (-12.25, -4.75, 0.50, 2.75, 6.25, 9.25, 13.00, 16.00, 19.50, 24.00),
    7913: (-11.00, -3.75, 1.50, 4.25, 7.25, 9.75, 13.25, 16.00, 20.50),
    7914: (-11.50, -4.25, 0.75, 3.50, 6.50, 9.25, 12.50, 15.25, 18.50, 23.00),
    7915: (-8.75, -1.50, 3.75, 6.25, 9.25, 12.00, 14.75, 17.50, 20.50, 24.25),
    7916: (-8.00, -0.25, 5.25, 8.50, 11.50, 14.25, 18.00, 20.25, 23.75, 29.25),
    7917: (-7.75, 0.25, 6.00, 9.00, 12.50, 15.75, 20.00, 24.50),
    7918: (-8.25, -0.50, 5.00, 8.00, 11.00, 14.00, 17.25, 20.00),
}


def group3_required_boundaries(
    estimator: str | None,
) -> dict[int, tuple[tuple[int, float], ...]]:
    """Select the qualified SNR points for the requested PUSCH estimator.

    Args:
        estimator: ``None``/``mmse``, ``rkhs``, ``dft``, or ``perfect``.

    Returns:
        MCS/SNR boundaries keyed by Group-3 case number.

    Raises:
        ValueError: If the estimator is unsupported.

    Examples:
        ``group3_required_boundaries("rkhs")[7911]``
    """

    if estimator in (None, "mmse"):
        return GROUP3_REQUIRED_BOUNDARIES
    tables = {
        "rkhs": GROUP3_RKHS_REQUIRED_SNR_DB,
        "dft": GROUP3_DFT_REQUIRED_SNR_DB,
        "perfect": GROUP3_PERFECT_REQUIRED_SNR_DB,
    }
    if estimator not in tables:
        raise ValueError(f"Unsupported Group-3 estimator: {estimator}")
    selected = tables[estimator]
    return {
        case_id: tuple(
            (mcs, snr_db)
            for (mcs, _mmse_snr_db), snr_db in zip(
                boundaries, selected[case_id], strict=True
            )
        )
        for case_id, boundaries in GROUP3_REQUIRED_BOUNDARIES.items()
    }


TrialEvaluator = Callable[[int, int, str], dict[str, Any]]
SnrTrialEvaluator = Callable[[float], dict[str, Any]]


def _passes(trial: dict[str, Any], target: float = TBER_TARGET) -> bool:
    """Apply the strict 3GPP PUSCH-throughput TBER boundary."""

    return float(trial["tber"]) < target


def required_boundary_passes(
    required_tber: float,
    lower_tber: float,
    target: float = TBER_TARGET,
) -> bool:
    """Apply the strict two-sided Group-3 boundary qualification."""

    return float(required_tber) < target < float(lower_tber)


def search_snr_downward(
    evaluate: SnrTrialEvaluator,
    *,
    starting_snr_db: float,
    step_db: float = REQUIRED_SNR_DELTA_DB,
    max_steps: int = 400,
    _initial_trial: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bracket downward and refine to the lowest passing SNR.

    Args:
        evaluate: Trial callback returning ``snr_db`` and ``tber``.
        starting_snr_db: Initially passing SNR in dB.
        step_db: Final refinement resolution in dB.
        max_steps: Maximum coarse bracketing trials.
        _initial_trial: Internal pre-evaluated starting point to avoid a
            duplicate trial when handing off from the upward search.

    Returns:
        Boundary status, SNR, TBER, and all attempted trials.

    Raises:
        ValueError: If the search step or limit is invalid.

    Examples:
        ``search_snr_downward(evaluate, starting_snr_db=2.0)``
    """

    if step_db <= 0 or max_steps < 1:
        raise ValueError("SNR search needs a positive step and at least one step")
    coarse_step_db = 4 * step_db
    trials = [
        _initial_trial
        if _initial_trial is not None
        else evaluate(round(starting_snr_db, 6))
    ]
    if not _passes(trials[0]):
        return {
            "status": "starting_point_failed",
            "qualified_snr_db": None,
            "qualified_tber": None,
            "lower_snr_db": float(trials[0]["snr_db"]),
            "lower_tber": float(trials[0]["tber"]),
            "trials": trials,
        }

    passing = trials[0]
    failing = None
    for index in range(1, max_steps + 1):
        trial = evaluate(round(starting_snr_db - index * coarse_step_db, 6))
        trials.append(trial)
        if not _passes(trial):
            failing = trial
            break
        passing = trial
    if failing is None:
        return {
            "status": "search_limit_reached",
            "qualified_snr_db": None,
            "qualified_tber": None,
            "lower_snr_db": None,
            "lower_tber": None,
            "trials": trials,
        }

    for refinement_step in (2 * step_db, step_db):
        snr_db = round(float(failing["snr_db"]) + refinement_step, 6)
        trial = evaluate(snr_db)
        trials.append(trial)
        if _passes(trial):
            passing = trial
        else:
            failing = trial

    return {
        "status": "qualified",
        "qualified_snr_db": float(passing["snr_db"]),
        "qualified_tber": float(passing["tber"]),
        "lower_snr_db": float(failing["snr_db"]),
        "lower_tber": float(failing["tber"]),
        "trials": trials,
    }


def search_snr_upward(
    evaluate: SnrTrialEvaluator,
    *,
    starting_snr_db: float,
    step_db: float = REQUIRED_SNR_DELTA_DB,
    max_steps: int = 400,
) -> dict[str, Any]:
    """Recover a failed start by bracketing upward, then refining.

    Args:
        evaluate: Trial callback returning ``snr_db`` and ``tber``.
        starting_snr_db: Initial SNR, which may fail or pass.
        step_db: Final refinement resolution in dB.
        max_steps: Maximum coarse bracketing trials.

    Returns:
        Boundary status, SNR, TBER, and all attempted trials.

    Raises:
        ValueError: If the search step or limit is invalid.

    Examples:
        ``search_snr_upward(evaluate, starting_snr_db=0.0)``
    """

    if step_db <= 0 or max_steps < 1:
        raise ValueError("SNR search needs a positive step and at least one step")
    coarse_step_db = 4 * step_db
    trials = [evaluate(round(starting_snr_db, 6))]
    if _passes(trials[0]):
        # A passing start is an upper bracket; reuse its trial when searching
        # downward so the progress log and returned history stay identical.
        return search_snr_downward(
            evaluate,
            starting_snr_db=starting_snr_db,
            step_db=step_db,
            max_steps=max_steps,
            _initial_trial=trials[0],
        )

    failing = trials[0]
    passing = None
    for index in range(1, max_steps + 1):
        trial = evaluate(round(starting_snr_db + index * coarse_step_db, 6))
        trials.append(trial)
        if _passes(trial):
            passing = trial
            break
        failing = trial
    if passing is None:
        return {
            "status": "search_limit_reached",
            "qualified_snr_db": None,
            "qualified_tber": None,
            "lower_snr_db": None,
            "lower_tber": None,
            "trials": trials,
        }

    for refinement_step in (2 * step_db, step_db):
        trial = evaluate(round(float(failing["snr_db"]) + refinement_step, 6))
        trials.append(trial)
        if _passes(trial):
            passing = trial
        else:
            failing = trial
    return {
        "status": "qualified",
        "qualified_snr_db": float(passing["snr_db"]),
        "qualified_tber": float(passing["tber"]),
        "lower_snr_db": float(failing["snr_db"]),
        "lower_tber": float(failing["tber"]),
        "trials": trials,
    }


def _select_snr_search(
    estimator: int | None,
    direction: str | None,
) -> Callable[..., dict[str, Any]]:
    """Alternative estimators may need a higher SNR than the MMSE boundary."""

    return (
        search_snr_upward
        if estimator in (2, 4) or direction == "up"
        else search_snr_downward
    )


def _bracket_group3_mcs_screen(
    previous_mcs: int, run: TrialEvaluator, target: float
) -> tuple[int, int]:
    """Establish the passing MCS floor and bracket it with clamped +8 probes."""
    low = previous_mcs
    if low < MCS_MIN:
        if _passes(run(MCS_MIN, SEARCH_FRAMES, "screen-base"), target):
            low = MCS_MIN
        else:
            low = -1
    # Clamp +8 ascent at MCS 27 so the table endpoint is never skipped.
    high = MCS_MAX + 1
    while low >= MCS_MIN and low < MCS_MAX:
        probe = min(low + 8, MCS_MAX)
        if _passes(run(probe, SEARCH_FRAMES, "screen+8"), target):
            low = probe
            if low == MCS_MAX:
                break
        else:
            high = probe
            break
    return (low, high)


def _refine_group3_mcs_screen(
    run: TrialEvaluator, target: float, low: int, high: int
) -> tuple[int, int]:
    """Refine the screened MCS bracket with the original +4, +2, +1 probes."""
    for step in (4, 2, 1):
        if low < MCS_MIN or low == MCS_MAX:
            break
        probe = low + step
        if probe >= high or probe > MCS_MAX:
            continue
        if _passes(run(probe, SEARCH_FRAMES, f"screen+/-{step}"), target):
            low = probe
        else:
            high = probe
    return (low, high)


def search_one_snr(
    evaluate: TrialEvaluator,
    *,
    previous_mcs: int,
    target: float = TBER_TARGET,
) -> tuple[int | None, list[dict[str, Any]]]:
    """Search and confirm one monotonic MCS boundary.

    One-frame screening advances by +8 and resolves the final bracket with
    +/-4, +/-2, and +/-1 decisions.  Five-frame confirmation checks the
    screened candidate and moves locally until the first failing MCS.  A
    previously confirmed MCS is the lower bound at the next (higher) SNR.
    """

    if previous_mcs < -1 or previous_mcs > MCS_MAX:
        raise ValueError("previous_mcs must be -1 or a table-2 MCS index")
    trials: list[dict[str, Any]] = []
    screen_cache: dict[int, dict[str, Any]] = {}
    confirm_cache: dict[int, dict[str, Any]] = {}

    def run(mcs: int, frames: int, phase: str) -> dict[str, Any]:
        cache = screen_cache if frames == SEARCH_FRAMES else confirm_cache
        if mcs not in cache:
            trial = evaluate(mcs, frames, phase)
            trial["phase"] = phase
            cache[mcs] = trial
            trials.append(trial)
        return cache[mcs]

    # Establish the first passing floor.  At later SNR points the previous
    # five-frame result is the monotonic floor and does not need re-screening.
    low, high = _bracket_group3_mcs_screen(previous_mcs, run, target)

    # Successive +/-4, +/-2, +/-1 decisions resolve the last eight-index
    # bracket.  A pass raises the floor; a failure lowers the ceiling.
    low, high = _refine_group3_mcs_screen(run=run, target=target, low=low, high=high)
    screened = low

    # If one frame rejected every MCS, give MCS 0 its statistically stronger
    # five-frame opportunity before declaring that no table entry qualifies.
    candidate = max(MCS_MIN, screened)
    confirmed = run(candidate, CONFIRMATION_FRAMES, "confirm")
    if not _passes(confirmed, target):
        while candidate > max(MCS_MIN, previous_mcs):
            candidate -= 1
            confirmed = run(candidate, CONFIRMATION_FRAMES, "confirm-down")
            if _passes(confirmed, target):
                break
        if not _passes(confirmed, target):
            if previous_mcs >= MCS_MIN:
                raise RuntimeError(
                    "ascending-SNR monotonicity violated: the previously "
                    f"confirmed MCS {previous_mcs} no longer has TBER < {target}"
                )
            return None, trials

    # Recover from a pessimistic one-frame screen, then establish the first
    # confirmed failure immediately above the returned boundary.
    while candidate < MCS_MAX:
        upper = run(candidate + 1, CONFIRMATION_FRAMES, "confirm-up")
        if not _passes(upper, target):
            break
        candidate += 1
    return candidate, trials


def _resolved_config(
    case_id: int,
    snr_db: float,
    mcs: int,
    frames: int,
    *,
    perfect_channel: bool = False,
    estimated_channel_estimator: int | None = None,
    allocation_resource_blocks: int | None = None,
):
    if estimated_channel_estimator not in (None, 1, 2, 4):
        raise ValueError(
            "estimated-channel estimator must be MMSE (1), RKHS (2), or DFT (4)"
        )
    manifest = performance_manifest(
        case_id,
        frame_count=frames,
        snr_offset_db=snr_db,
    )
    configuration = manifest["configuration"]
    pusch = configuration["pusch"]
    pusch["mcsTable"] = MCS_TABLE_INTERNAL
    pusch["mcsIndex"] = mcs
    if allocation_resource_blocks is not None:
        if (
            not 1
            <= allocation_resource_blocks
            <= int(configuration["carrier"]["N_grid_size_mu"])
        ):
            raise ValueError("PUSCH allocation must fit in the carrier grid")
        pusch["rbSize"] = allocation_resource_blocks
    if not perfect_channel and estimated_channel_estimator is not None:
        configuration["simulation"]["alg"]["ChEst_alg_selector"] = (
            estimated_channel_estimator
        )
    if perfect_channel:
        # Match TC7992's perfect-known-channel receiver while preserving the
        # selected Group-3 case's channel, allocation, layers, and RNG state.
        simulation = configuration["simulation"]
        algorithm = simulation["alg"]
        simulation["enable_get_genie_channel_matrix"] = 1
        algorithm["enable_use_genie_channel_for_equalizer"] = 1
        algorithm["TdiMode"] = 2
        algorithm["enableCfoCorrection"] = 0
    return PuschCaseConfig.from_semantic_manifest(manifest)


def run_group3_case_search(
    case_id: int,
    snr_db_values: Sequence[float],
    runtime: dict[str, Any],
    perfect_channel: bool = False,
) -> dict[str, Any]:
    """Worker entry point: search all ascending SNRs for one Group-3 case."""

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
    rows: list[dict[str, Any]] = []
    all_trials: list[dict[str, Any]] = []
    previous_mcs = -1
    estimated_channel_estimator = runtime.get("estimated_channel_estimator")
    started = time.perf_counter()

    with runtime_config.activated():
        for snr_db in values:

            def evaluate(mcs: int, frames: int, phase: str) -> dict[str, Any]:
                config = _resolved_config(
                    case_id=case_id,
                    snr_db=snr_db,
                    mcs=mcs,
                    frames=frames,
                    perfect_channel=perfect_channel,
                    estimated_channel_estimator=estimated_channel_estimator,
                )
                plan = PuschPerformancePlan(config, policy)
                trial_started = time.perf_counter()
                try:
                    result = plan.run(None)
                    errors = int(result.transport_block_errors)
                    transport_blocks = int(result.transport_blocks)
                    tber = float(result.tber)
                finally:
                    plan.close()
                return {
                    "case_id": case_id,
                    "snr_db": snr_db,
                    "mcs": mcs,
                    "mcs_table": MCS_TABLE_NUMBER,
                    "modulation_order": config.coding.modulation_order,
                    "target_code_rate_x1024": config.coding.target_code_rate,
                    "transport_block_size": config.coding.transport_block_size,
                    "frames": frames,
                    "transport_blocks": transport_blocks,
                    "transport_block_errors": errors,
                    "tber": tber,
                    "passed": tber < TBER_TARGET,
                    "runtime_seconds": time.perf_counter() - trial_started,
                    "phase": phase,
                }

            selected, trials = search_one_snr(
                evaluate,
                previous_mcs=previous_mcs,
            )
            all_trials.extend(trials)
            selected_trial = next(
                (
                    trial
                    for trial in reversed(trials)
                    if selected is not None
                    and int(trial["mcs"]) == selected
                    and int(trial["frames"]) == CONFIRMATION_FRAMES
                ),
                None,
            )
            rows.append(
                {
                    "case_id": case_id,
                    "snr_db": snr_db,
                    "selected_mcs": selected,
                    "confirmation": selected_trial,
                    "trial_count": len(trials),
                }
            )
            if selected is not None:
                previous_mcs = selected

    base = _resolved_config(
        case_id=case_id,
        snr_db=values[0],
        mcs=MCS_MIN,
        frames=SEARCH_FRAMES,
        perfect_channel=perfect_channel,
        estimated_channel_estimator=estimated_channel_estimator,
    )
    return {
        "case_id": case_id,
        "channel": getattr(base.channel, "profile", "AWGN"),
        "layers": base.allocation.layers,
        "device": device,
        "channel_knowledge": "perfect" if perfect_channel else "estimated",
        "snr_results": rows,
        "trials": all_trials,
        "runtime_seconds": time.perf_counter() - started,
    }


def run_group3_case_required(
    case_id: int,
    boundaries: Sequence[tuple[int, float]],
    runtime: dict[str, Any],
) -> dict[str, Any]:
    """Qualify fixed MCS/SNR boundaries for one Group-3 case."""

    points = tuple((int(mcs), float(snr_db)) for mcs, snr_db in boundaries)
    if not points:
        raise ValueError("Group-3 required campaign needs at least one boundary")
    if any(not MCS_MIN <= mcs <= MCS_MAX for mcs, _snr_db in points):
        raise ValueError("Group-3 required MCS must be in the table-2 range")
    if len({mcs for mcs, _snr_db in points}) != len(points):
        raise ValueError("Group-3 required MCS values must be unique per case")

    device = worker_device(str(runtime["device"]))
    backend = str(runtime["backend"])
    estimated_channel_estimator = runtime.get("estimated_channel_estimator")
    perfect_channel = bool(runtime.get("perfect_channel", False))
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
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()

    def evaluate(mcs: int, snr_db: float, phase: str) -> dict[str, Any]:
        config = _resolved_config(
            case_id=case_id,
            snr_db=snr_db,
            mcs=mcs,
            frames=REQUIRED_FRAMES,
            perfect_channel=perfect_channel,
            estimated_channel_estimator=estimated_channel_estimator,
        )
        plan = PuschPerformancePlan(config, policy)
        trial_started = time.perf_counter()
        try:
            result = plan.run(None)
            transport_blocks = int(result.transport_blocks)
            transport_block_errors = int(result.transport_block_errors)
            tber = float(result.tber)
        finally:
            plan.close()
        return {
            "snr_db": snr_db,
            "mcs": mcs,
            "mcs_table": MCS_TABLE_NUMBER,
            "frames": REQUIRED_FRAMES,
            "phase": phase,
            "transport_blocks": transport_blocks,
            "transport_block_errors": transport_block_errors,
            "tber": tber,
            "runtime_seconds": time.perf_counter() - trial_started,
        }

    with runtime_config.activated():
        for mcs, required_snr_db in points:
            required = evaluate(mcs, required_snr_db, "required")
            lower = evaluate(
                mcs,
                required_snr_db - REQUIRED_SNR_DELTA_DB,
                "lower",
            )
            rows.append(
                {
                    "mcs": mcs,
                    "mcs_table": MCS_TABLE_NUMBER,
                    "frames": REQUIRED_FRAMES,
                    "required_snr_db": required_snr_db,
                    "required_tber": float(required["tber"]),
                    "lower_snr_db": float(lower["snr_db"]),
                    "lower_tber": float(lower["tber"]),
                    "passed": required_boundary_passes(
                        float(required["tber"]),
                        float(lower["tber"]),
                    ),
                    "required": required,
                    "lower": lower,
                    "runtime_seconds": (
                        float(required["runtime_seconds"])
                        + float(lower["runtime_seconds"])
                    ),
                }
            )

    first_mcs, first_snr_db = points[0]
    base = _resolved_config(
        case_id=case_id,
        snr_db=first_snr_db,
        mcs=first_mcs,
        frames=REQUIRED_FRAMES,
        perfect_channel=perfect_channel,
        estimated_channel_estimator=estimated_channel_estimator,
    )
    return {
        "case_id": case_id,
        "channel": getattr(base.channel, "profile", "AWGN"),
        "layers": base.allocation.layers,
        "device": device,
        "boundaries": rows,
        "passed": all(bool(row["passed"]) for row in rows),
        "runtime_seconds": time.perf_counter() - started,
    }


def run_group3_case_snr_search(
    case_id: int,
    boundaries: Sequence[tuple[int, float]],
    runtime: dict[str, Any],
) -> dict[str, Any]:
    """Search both sides of each characterized SNR using the chosen estimator.

    Args:
        case_id: Group-3 PUSCH test case.
        boundaries: Starting MCS/SNR points from the MMSE grid.
        runtime: Worker device, backend, estimator selector, step size,
            progress path, and optional coarse-step limit.

    Returns:
        Per-MCS qualified boundaries and runtime details.

    Raises:
        ValueError: If the starting points are empty or duplicate an MCS.

    Examples:
        ``run_group3_case_snr_search(7911, points, runtime)``
    """

    points = tuple((int(mcs), float(snr_db)) for mcs, snr_db in boundaries)
    if not points or len({mcs for mcs, _ in points}) != len(points):
        raise ValueError("Group-3 SNR search needs unique, nonempty MCS points")
    step_db = float(runtime["snr_step_db"])
    estimator = runtime.get("estimated_channel_estimator")
    perfect_channel = bool(runtime.get("perfect_channel", False))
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
    progress_path = Path(str(runtime["progress_dir"])) / f"TC{case_id}.jsonl"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text("", encoding="utf-8")
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with runtime_config.activated():
        for mcs, starting_snr_db in points:

            def evaluate(snr_db: float) -> dict[str, Any]:
                config = _resolved_config(
                    case_id,
                    snr_db,
                    mcs,
                    REQUIRED_FRAMES,
                    perfect_channel=perfect_channel,
                    estimated_channel_estimator=estimator,
                )
                plan = PuschPerformancePlan(config, policy)
                trial_started = time.perf_counter()
                try:
                    result = plan.run(None)
                    trial = {
                        "case_id": case_id,
                        "mcs": mcs,
                        "snr_db": snr_db,
                        "frames": REQUIRED_FRAMES,
                        "transport_blocks": int(result.transport_blocks),
                        "transport_block_errors": int(result.transport_block_errors),
                        "tber": float(result.tber),
                        "runtime_seconds": time.perf_counter() - trial_started,
                    }
                    del result
                finally:
                    plan.close()
                with progress_path.open("a", encoding="utf-8") as progress:
                    progress.write(json.dumps(trial) + "\n")
                return trial

            # A characterized MMSE boundary need not pass with RKHS or DFT. The
            # upward search falls back to downward refinement when it does.
            search = _select_snr_search(estimator, runtime.get("direction"))
            outcome = search(
                evaluate,
                starting_snr_db=starting_snr_db,
                step_db=step_db,
                max_steps=int(runtime.get("max_steps", 12)),
            )
            rows.append(
                {
                    "mcs": mcs,
                    "starting_snr_db": starting_snr_db,
                    **outcome,
                }
            )

    base = _resolved_config(
        case_id,
        points[0][1],
        points[0][0],
        REQUIRED_FRAMES,
        perfect_channel=perfect_channel,
        estimated_channel_estimator=estimator,
    )
    return {
        "case_id": case_id,
        "channel": getattr(base.channel, "profile", "AWGN"),
        "layers": base.allocation.layers,
        "device": device,
        "estimator": "perfect"
        if perfect_channel
        else {1: "mmse", 2: "rkhs", 4: "dft"}.get(estimator, "mmse"),
        "boundaries": rows,
        "progress_file": str(progress_path),
        "runtime_seconds": time.perf_counter() - started,
    }


def run_group3_case_post_sinr(
    case_id: int,
    snr_db_values: Sequence[float],
    frames: int,
    runtime: dict[str, Any],
    estimated_channel_estimator: int | None = None,
    channel_knowledge: str = "both",
) -> dict[str, Any]:
    """Measure the selected channel-knowledge profiles for one Group-3 case."""

    values = tuple(float(value) for value in snr_db_values)
    if tuple(sorted(values)) != values or len(set(values)) != len(values):
        raise ValueError("post-SINR values must be unique and ascending")
    if frames < 1:
        raise ValueError("post-SINR frame count must be positive")
    if channel_knowledge not in ("both", "estimated", "perfect"):
        raise ValueError(
            "post-SINR channel knowledge must be both, estimated, or perfect"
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
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    allocation_kwargs = (
        {"allocation_resource_blocks": runtime["allocation_resource_blocks"]}
        if runtime.get("allocation_resource_blocks") is not None
        else {}
    )
    with runtime_config.activated():
        for perfect_channel in (
            (False, True)
            if channel_knowledge == "both"
            else (channel_knowledge == "perfect",)
        ):
            knowledge = "perfect" if perfect_channel else "estimated"
            for snr_db in values:
                config = _resolved_config(
                    case_id=case_id,
                    snr_db=snr_db,
                    mcs=MCS_MIN,
                    frames=frames,
                    perfect_channel=perfect_channel,
                    estimated_channel_estimator=estimated_channel_estimator,
                    **allocation_kwargs,
                )
                plan = PuschPerformancePlan(config, policy)
                trial_started = time.perf_counter()
                try:
                    result = plan.run(None)
                    rows.append(
                        {
                            "case_id": case_id,
                            "channel_knowledge": knowledge,
                            "snr_db": snr_db,
                            "mcs": MCS_MIN,
                            "mcs_table": MCS_TABLE_NUMBER,
                            "frames": frames,
                            "pre_eq_snr_db": float(result.sinr_measurement_db),
                            "equation_post_eq_sinr_db": float(
                                result.post_eq_sinr_measurement_db
                            ),
                            "dmrs_evm_post_eq_sinr_db": float(
                                result.dmrs_evm_post_eq_sinr_db
                            ),
                            "data_evm_post_eq_sinr_db": float(
                                result.data_evm_post_eq_sinr_db
                            ),
                            "runtime_seconds": time.perf_counter() - trial_started,
                        }
                    )
                finally:
                    plan.close()

    base = _resolved_config(
        case_id=case_id,
        snr_db=values[0],
        mcs=MCS_MIN,
        frames=frames,
        **allocation_kwargs,
    )
    return {
        "case_id": case_id,
        "channel": getattr(base.channel, "profile", "AWGN"),
        "layers": base.allocation.layers,
        "device": device,
        "estimated_channel_estimator": (
            None if channel_knowledge == "perfect" else estimated_channel_estimator or 1
        ),
        "snr_results": rows,
        "runtime_seconds": time.perf_counter() - started,
    }


__all__ = [
    "CONFIRMATION_FRAMES",
    "GROUP3_DFT_REQUIRED_SNR_DB",
    "GROUP3_PERFECT_REQUIRED_SNR_DB",
    "GROUP3_REQUIRED_BOUNDARIES",
    "GROUP3_REQUIRED_MCS",
    "GROUP3_RKHS_REQUIRED_SNR_DB",
    "MCS_MAX",
    "MCS_TABLE_NUMBER",
    "POST_SINR_FRAMES",
    "REQUIRED_FRAMES",
    "REQUIRED_SNR_DELTA_DB",
    "SEARCH_FRAMES",
    "TBER_TARGET",
    "required_boundary_passes",
    "run_group3_case_required",
    "run_group3_case_snr_search",
    "run_group3_case_search",
    "run_group3_case_post_sinr",
    "search_one_snr",
    "search_snr_downward",
    "search_snr_upward",
]
