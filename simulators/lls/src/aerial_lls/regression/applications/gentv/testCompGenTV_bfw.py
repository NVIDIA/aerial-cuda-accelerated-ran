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

"""LLS BFW Level-1 GenTV CLI."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import torch as torch

from aerial_lls.bfw import (
    gentv_case_ids,
    requires_dependency_estimates,
    resolve_gentv_case,
)
from aerial_lls.bfw.catalogs.gentv import bfw_gentv_case
from aerial_lls.regression.applications.gentv.testCompGenTV_pucch import _Tee as _Tee
from aerial_lls.regression.gentv import (
    GentvObserverRole,
    aggregate_gentv_counts,
    artifact_metrics,
    catalog_projection_adapter,
    detection_metrics,
    emit_projected_artifacts,
    execute_gentv_case,
    gentv_disposition_projection,
    lifecycle_observer,
)
from aerial_lls.regression.gentv_runner import GentvCampaignRunner
from aerial_lls.regression.parallel_cases import (
    add_gpu_cli_arguments as add_gpu_cli_arguments,
)
from aerial_lls.regression.parallel_cases import (
    configure_gpu_cli_arguments as configure_gpu_cli_arguments,
)
from aerial_lls.regression.parallel_cases import (
    replay_output,
    run_case_calls,
    validate_workers,
    worker_device,
)
from aerial_lls.runtime import ExecutionPolicy


def _flags(mode):
    if mode != "genTV":
        raise ValueError("BFW supports genTV only; independent compliance is disabled")
    return 1, 0


def _header(g, c, label) -> None:
    print(f"BFW computation: genTV = {g}, testCompliance = {c}, caseSet = {label}")
    print("TC#   placement groups  minSinr  PASS")
    print("-" * 43)


def _summary(n, e, t, d) -> None:
    print("-" * 43)
    print(
        f"Total Compliance TC = {n}, PASS = {n - e}, FAIL = {e}, Total TV generated = {t}, det-FAIL = {d}\n"
    )


def _run_case(case, args):
    target_snr_db = getattr(args, "target_snr_db", None)
    config = resolve_gentv_case(case, target_snr_db=target_snr_db)
    policy = ExecutionPolicy(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
    )
    if requires_dependency_estimates(config) and args.dependency_tv_dir is None:
        raise FileNotFoundError(
            f"BFW TC{case} requires accepted SRS/ULMIX TVs; pass --dependency-tv-dir"
        )
    case_contract = bfw_gentv_case(case)
    accepted_case = execute_gentv_case(
        case_contract,
        run_arguments={
            "policy": policy,
            "target_snr_db": target_snr_db,
            "dependency_tv_dir": args.dependency_tv_dir,
        },
    )
    execution = accepted_case.execution
    result = execution.accepted
    generate, _compliance = _flags(args.mode)
    observers = []
    if generate:
        observers.append(
            lifecycle_observer(
                "artifacts",
                GentvObserverRole.ARTIFACT,
                emit_projected_artifacts,
                project_metrics=lambda _value: artifact_metrics(tv=1),
            )
        )
    observers.append(
        lifecycle_observer(
            "detection",
            GentvObserverRole.DISPOSITION,
            lambda value: bool(gentv_disposition_projection(value)),
            project_metrics=detection_metrics,
        )
    )
    outcome = accepted_case.complete(
        tuple(observers),
        host_snapshot_factory=catalog_projection_adapter(
            case_contract,
            args.output_root,
            include_artifacts=bool(generate),
            compliance_projector=None,
            disposition_projector=lambda _execution, accepted: bool(accepted.passed),
            summary_projector=lambda _execution, accepted: (
                bool(accepted.passed),
                len(accepted.groups),
            ),
        ),
    )
    passed = int(result.passed)
    minimum = min(float(value.minimum_sinr_db) for value in result.groups)
    placements = "/".join(sorted(set(result.placements)))
    print(
        f"{case:4d}   {placements:<9} {len(result.groups):3d} {minimum:8.2f} {passed:5d}"
    )
    return outcome.metrics.standard_counts()


def _worker(case, arguments):
    args = argparse.Namespace(**arguments)
    args.device = worker_device(args.device)
    return _run_case(case, args)


def _dependency_worker(tv_id, arguments):
    args = argparse.Namespace(**arguments)
    args.device = worker_device(args.device)
    return _run_source_dependency(tv_id, args)


def _run_source_dependency(tv_id, args):
    if 8000 <= tv_id < 9000:
        from aerial_lls.regression.applications.gentv.testCompGenTV_srs import (
            testCompGenTV_srs,
        )

        return testCompGenTV_srs(
            tv_id,
            "genTV",
            workers=1,
            _emit_summary=False,
            _device=args.device,
            _fidelity=args.fidelity,
            _precision=args.precision,
            _noise_backend=args.noise_backend,
            _torch_threads=args.torch_threads,
            _output_root=args.output_root,
        )

    # This is an internal donor-compatible dependency path.  The public ULMIX
    # CLI remains intentionally bounded to 500..999 and PERF pattern 103,
    # while every authored row stays resolvable.
    from aerial_lls.catalogs.mixed_uplink import build_ulmix_case_config
    from aerial_lls.regression.ulmix_recipe import complete_ulmix_case
    from aerial_lls.sim.slots.uplink import run_ulmix_tvs

    return run_ulmix_tvs(
        (tv_id,),
        args.output_root,
        accepted_consumer=complete_ulmix_case,
        case_producer=build_ulmix_case_config,
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        post_update_carrier_ports_for_high=True,
    )


def _worker_arguments(args):
    selected = {
        name: getattr(args, name)
        for name in (
            "mode",
            "device",
            "fidelity",
            "precision",
            "noise_backend",
            "torch_threads",
            "output_root",
        )
    }
    if hasattr(args, "dependency_tv_dir"):
        selected["dependency_tv_dir"] = args.dependency_tv_dir
    selected["target_snr_db"] = getattr(args, "target_snr_db", None)
    return selected


def _execute_expanded_campaign(cases, args):
    """Project the standalone BFW API over the shared dependency DAG."""

    from aerial_lls.regression.campaign import CampaignScheduler
    from aerial_lls.regression.gentv_campaign import gentv_completion
    from aerial_lls.regression.regression_profile import (
        CoverageProfile,
        PerformanceProfile,
    )
    from aerial_lls.regression.runregression_gentv import (
        build_runregression_gentv_plan,
    )

    policy = ExecutionPolicy(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
    )
    profile = CoverageProfile(
        level=3,
        name="standalone BFW",
        target_runtime="command",
        tv={"bfw": tuple(cases)},
        perf=PerformanceProfile(),
    )
    resolved = build_runregression_gentv_plan(
        profile,
        selected_channels=("bfw",),
        selected_modes=("gentv",),
        policy=policy,
        workdir=args.output_root,
        dependency_tv_dir=args.dependency_tv_dir,
    )
    campaign = resolved.campaign
    target_snr_db = getattr(args, "target_snr_db", None)
    if target_snr_db is not None:
        campaign = replace(
            campaign,
            items=tuple(
                replace(
                    item,
                    resolved=replace(
                        item.resolved,
                        mapping_argument=(
                            *item.resolved.mapping_argument,
                            ("target_snr_db", target_snr_db),
                        ),
                    ),
                )
                if item.stage == "bfw"
                else item
                for item in campaign.items
            ),
        )
    outcome = CampaignScheduler(args.workers, native_threads=args.torch_threads).run(
        campaign
    )
    metrics = None
    for work in outcome.work:
        if work.stage != "bfw":
            continue
        replay_output(work.output)
        if work.status != "PASS":
            raise RuntimeError(
                f"BFW work {work.identity} failed: {work.error or work.status}"
            )
        current = gentv_completion(work.observations).metrics
        metrics = current if metrics is None else metrics.combine(current)
    if metrics is None:
        raise RuntimeError("BFW dependency campaign produced no requested case")
    return metrics.standard_counts()


def _execute(args, emit_report=True):
    validate_workers(args.workers)
    if args.precision != "fp64" or args.noise_backend != "threefry":
        raise ValueError("BFW GenTV requires fp64 and Threefry")
    configured = set(gentv_case_ids(include_disabled=True, include_load_only=True))
    missing = sorted(set(args.caseSet) - configured)
    if missing:
        raise ValueError("BFW cases not configured: " + " ".join(map(str, missing)))
    runner = GentvCampaignRunner()
    selected = runner.select_numeric_cases(
        gentv_case_ids(include_disabled=True, include_load_only=True),
        tuple(args.caseSet),
        tuple(args.subset),
    )
    started = time.perf_counter()
    g, c = _flags(args.mode)
    if emit_report:
        _header(g, c, args.label)
    if args.expand_dependencies:
        totals = _execute_expanded_campaign(selected, args)
    else:
        compatibility_dispatcher = (
            (
                lambda calls, workers: run_case_calls(
                    calls, workers, native_threads=args.torch_threads, chunksize=1
                )
            )
            if run_case_calls.__module__ != "aerial_lls.regression.parallel_cases"
            else None
        )
        dispatch = runner.dispatch_numeric_cases(
            selected,
            workers=args.workers,
            native_threads=args.torch_threads,
            local_runner=lambda case: _run_case(case, args),
            worker_module=__name__,
            worker_function="_worker",
            worker_arguments=_worker_arguments(args),
            chunksize=1,
            case_call_dispatcher=compatibility_dispatcher,
            force_dispatch=args.workers > 1,
            detection_is_failure=False,
        )
        totals = aggregate_gentv_counts(
            tuple(tuple(map(int, result)) for result in dispatch.case_results)
        )
    if emit_report:
        _summary(*totals)
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    return totals


def _parse(tokens):
    if (
        not tokens
        or tokens == ["full"]
        or tokens == ["compact"]
        or tokens == ["selected"]
    ):
        return list(gentv_case_ids())
    output = []
    for token in tokens:
        for part in token.split(","):
            if "-" in part:
                a, b = map(int, part.split("-", 1))
                output.extend(range(a, b + 1))
            else:
                output.append(int(part))
    return output


def testCompGenTV_bfw(
    caseSet="full",
    compTvMode="genTV",
    subSetMod=(0, 1),
    relNum=10000,
    targetSnrDb=None,
    *,
    workers=1,
    _emit_summary=True,
    _device="cuda:0",
    _fidelity="exact",
    _precision="fp64",
    _noise_backend="threefry",
    _torch_threads=1,
    _output_root=None,
    _dependency_tv_dir=None,
    _expand_dependencies=False,
):
    del relNum
    cases = _parse(
        [caseSet]
        if isinstance(caseSet, str)
        else [str(x) for x in ([caseSet] if isinstance(caseSet, int) else caseSet)]
    )
    args = argparse.Namespace(
        caseSet=cases,
        label=str(caseSet),
        mode=compTvMode,
        subset=tuple(map(int, subSetMod)),
        workers=workers,
        device=_device,
        fidelity=_fidelity,
        precision=_precision,
        noise_backend=_noise_backend,
        torch_threads=_torch_threads,
        output_root=Path.cwd() if _output_root is None else Path(_output_root),
        dependency_tv_dir=None
        if _dependency_tv_dir is None
        else Path(_dependency_tv_dir),
        expand_dependencies=bool(_expand_dependencies),
        target_snr_db=targetSnrDb,
    )
    return _execute(args, _emit_summary)


__all__ = ["testCompGenTV_bfw"]
