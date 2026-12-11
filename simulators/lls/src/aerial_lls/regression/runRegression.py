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

"""Unified aerial_lls regression CLI preserving the LLS user contract."""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
import traceback
from collections.abc import Mapping
from contextlib import (
    ExitStack,
    contextmanager,
    nullcontext,
    redirect_stderr,
    redirect_stdout,
)
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterator

from aerial_lls.project_paths import resolve_workspace as _resolve_workspace
from aerial_lls.regression import output as _command_output

from .parallel_cases import (
    configure_gpu_ids as configure_gpu_ids,
)
from .parallel_cases import (
    iter_case_calls,
    persistent_case_pool,
    recycle_active_case_pool,
    replay_output,
    run_case_calls,
    selector_context,
    validate_native_threads,
    validate_workers,
)
from .parallel_cases import (
    resolve_cli_device as resolve_cli_device,
)
from .regression_profile import CaseSelection, CoverageProfile, coverage_profile

_Tee = _command_output.Tee

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CHANNEL_ORDER = (
    "runsim",
    "ssb",
    "pdcch",
    "pdsch",
    "csirs",
    "dlmix",
    "prach",
    "pucch",
    "pusch",
    "srs",
    "ulmix",
    "bfw",
)
COMPLIANCE_CHANNELS = frozenset(
    {"ssb", "pdcch", "pdsch", "csirs", "prach", "pucch", "pusch", "srs"}
)
MODE_ORDER = ("gentv", "compliance", "performance")
PERFORMANCE_GROUP_ORDER = ("normal", "bler", "mmimo")
PERFORMANCE_CHANNEL_ORDER = ("pusch", "pucch", "prach", "srs", "pdsch")
_HIGH_MEMORY_GENTV_CHANNELS = frozenset({"pusch", "srs", "ulmix", "bfw"})


def _requires_case_pool_recycle(
    channel: str,
    selected_mode: str,
    args: argparse.Namespace,
    *,
    previous_channel: str | None = None,
) -> bool:
    """Return whether a channel needs fresh worker CUDA contexts.

    Graph-private pools require a process boundary for every graph family.
    The full Level-1 GenTV campaign can also retain several GiB from earlier
    families.  A later high-memory family can therefore fail despite fitting
    in a fresh pool, even when only one worker owns each GPU.  Compliance has
    a fresh mode-local pool and benefits from retaining its warmed workers
    across channels.  Smaller coverage levels likewise reuse their mode-local
    pool: forcing every representative channel cold adds compilation time
    without reducing an observed memory risk.
    """

    if getattr(args, "backend", "original") == "graph":
        return True
    if selected_mode != "gentv":
        return False
    context_density = int(getattr(args, "contexts_per_gpu", 1))
    if context_density > 1 and (
        previous_channel == "runsim"
        or channel == "dlmix"
        or (context_density > 2 and previous_channel == "dlmix")
    ):
        # RUNSIM exercises both directions, while DLMIX prepares a composite
        # downlink plan. With multiple contexts sharing one device, isolate
        # its preparation from earlier families. At higher density, also tear
        # down DLMIX before PRACH: four retained downlink contexts can leave
        # process-local CUDA state unsafe for the following channel runtime.
        return True
    return (
        int(getattr(args, "level", 1)) == 1 and channel in _HIGH_MEMORY_GENTV_CHANNELS
    )


def _release_parent_cuda_memory(args: argparse.Namespace) -> None:
    """Release unreachable parent CUDA allocations between channel stages.

    Channel runners own independent sessions, but several translated result
    trees contain reference cycles.  Waiting for Python's opportunistic cycle
    collection lets those dead tensors accumulate in a long multi-channel
    campaign.  This boundary is outside numerical execution and graph capture,
    so collect deterministically and return inactive allocator blocks to CUDA
    for every backend.
    """

    from aerial_lls.runtime.channel_graph_cache import (
        reset_active_channel_graph_cache,
    )

    # This boundary is outside numerical execution.  Destroy graph
    # executables first so their private pools become allocator-reclaimable;
    # collecting Python cycles and emptying inactive blocks alone cannot
    # release a still-live CUDAGraph pool.
    reset_active_channel_graph_cache()

    import torch

    if not torch.cuda.is_initialized():
        return
    device = torch.device(args.device)
    if device.type != "cuda":
        return
    gc.collect()
    with torch.cuda.device(device):
        torch.cuda.empty_cache()


@dataclass(frozen=True, slots=True)
class StageResult:
    channel: str
    mode: str
    status: str
    elapsed_seconds: float
    details: str = ""


@dataclass(frozen=True, slots=True)
class PhaseTiming:
    """End-to-end wall time for one command-level campaign phase."""

    name: str
    elapsed_seconds: float
    scheduler_seconds: float | None = None
    details: str = ""


@dataclass(frozen=True, slots=True)
class RegressionResult:
    level: int
    requested_channels: tuple[str, ...]
    requested_mode: str
    stages: tuple[StageResult, ...]
    elapsed_seconds: float
    phase_timings: tuple[PhaseTiming, ...] = ()

    @property
    def passed(self) -> bool:
        return all(stage.status != "FAIL" for stage in self.stages)


StageRunner = Callable[[CaseSelection, str, argparse.Namespace], str]
CHANNEL_RUNNERS: dict[str, StageRunner] = {}


def _artifact_output_root(workdir: Path) -> Path:
    """Return the LLS directory for generated TV artifacts."""

    return workdir / "GPU_test_input"


def _cleanup_disabled_gentv_files(workdir: Path, level: int, mode: str) -> int:
    """Remove excluded Level-0/1 GenTV files, tolerating concurrent cleanup."""

    if level not in (0, 1) or mode != "gentv":
        return 0
    tv_root = _artifact_output_root(workdir)
    if not tv_root.is_dir():
        return 0
    deleted = 0
    for path in tv_root.glob("disabled_*"):
        if path.is_file() or path.is_symlink():
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            deleted += 1
    # Remove configurations left by earlier runs that included retired
    # aerial_lls-only DFT cases. They have no MATLAB Level-0/1 TV peer.
    for case_id in (7377, 7378):
        path = tv_root / f"Cfg_{case_id:04d}.yaml"
        if path.is_file() or path.is_symlink():
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            deleted += 1
    return deleted


def _selection_tokens(selection: CaseSelection) -> list[str]:
    if isinstance(selection, tuple):
        return [str(case) for case in selection]
    return [str(selection)]


def _run_pusch(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    if mode == "performance":
        raise RuntimeError("performance uses the profile's mode/case groups")
    from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
        testCompGenTV_pusch,
    )

    cli_mode = "genTV" if mode == "gentv" else "testCompliance"
    raw_result = testCompGenTV_pusch(
        selection,
        cli_mode,
        workers=args.workers,
        complianceBackend="matlab" if mode == "compliance" else "none",
        _device=args.device,
        _fidelity=args.fidelity,
        _precision=args.precision,
        _noise_backend=args.noise_backend,
        _torch_threads=args.torch_threads,
        _output_root=args.workdir,
    )
    checks, failures, generated_tvs, detection_errors = (
        int(value) for value in raw_result[:4]
    )
    args.stage_failures = failures
    if mode == "compliance":
        if generated_tvs:
            raise RuntimeError(f"generated {generated_tvs} TV(s) in compliance mode")
        return f"checks={checks} failures={failures} det_errors={detection_errors}"
    return f"tvs={generated_tvs} det_errors={detection_errors}"


def _run_prach(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    if mode == "performance":
        raise RuntimeError("performance uses the profile's mode/case groups")
    from aerial_lls.regression.applications.gentv.testCompGenTV_prach import (
        testCompGenTV_prach,
    )

    cli_mode = "genTV" if mode == "gentv" else "testCompliance"
    checks, failures, generated_tvs, detection_errors = testCompGenTV_prach(
        selection,
        cli_mode,
        workers=args.workers,
        complianceBackend="matlab" if mode == "compliance" else "none",
        _device=args.device,
        _fidelity=args.fidelity,
        _precision=args.precision,
        _noise_backend=args.noise_backend,
        _torch_threads=args.torch_threads,
        _output_root=args.workdir,
    )
    args.stage_failures = failures + detection_errors
    if mode == "compliance":
        return f"checks={checks} failures={failures} det_errors={detection_errors}"
    return f"tvs={generated_tvs} det_errors={detection_errors}"


def _run_pucch(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    if mode == "performance":
        raise RuntimeError("performance uses the profile's mode/case groups")
    from aerial_lls.regression.applications.gentv.testCompGenTV_pucch import (
        testCompGenTV_pucch,
    )

    cli_mode = "genTV" if mode == "gentv" else "testCompliance"
    checks, failures, generated_tvs, detection_errors = testCompGenTV_pucch(
        selection,
        cli_mode,
        workers=args.workers,
        complianceBackend="matlab" if mode == "compliance" else "none",
        _device=args.device,
        _fidelity=args.fidelity,
        _precision=args.precision,
        _noise_backend=args.noise_backend,
        _torch_threads=args.torch_threads,
        _output_root=args.workdir,
    )
    args.stage_failures = failures + detection_errors
    if mode == "compliance":
        return f"checks={checks} failures={failures} det_errors={detection_errors}"
    return f"tvs={generated_tvs} det_errors={detection_errors}"


def _run_pdsch(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    if mode == "performance":
        raise RuntimeError("performance uses the profile's mMIMO case group")
    from aerial_lls.regression.applications.gentv.testCompGenTV_pdsch import (
        testCompGenTV_pdsch,
    )

    cli_mode = "genTV" if mode == "gentv" else "testCompliance"
    checks, failures, generated_tvs, detection_errors = testCompGenTV_pdsch(
        selection,
        cli_mode,
        selectorContext=selector_context(selection),
        workers=args.workers,
        complianceBackend="matlab" if mode == "compliance" else "none",
        _device=args.device,
        _fidelity=args.fidelity,
        _precision=args.precision,
        _noise_backend=args.noise_backend,
        _torch_threads=args.torch_threads,
        _output_root=_artifact_output_root(args.workdir),
    )
    args.stage_failures = failures + detection_errors
    if mode == "compliance":
        return f"checks={checks} failures={failures} det_errors={detection_errors}"
    return f"tvs={generated_tvs} det_errors={detection_errors}"


def _run_ssb(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    if mode == "performance":
        raise RuntimeError("SSB has no independent performance suite")
    from aerial_lls.regression.applications.gentv.testCompGenTV_ssb import (
        testCompGenTV_ssb,
    )

    cli_mode = "genTV" if mode == "gentv" else "testCompliance"
    checks, failures, generated_tvs, detection_errors = testCompGenTV_ssb(
        selection,
        cli_mode,
        selectorContext=selector_context(selection),
        workers=args.workers,
        complianceBackend="matlab" if mode == "compliance" else "none",
        _device=args.device,
        _fidelity=args.fidelity,
        _precision=args.precision,
        _noise_backend=args.noise_backend,
        _torch_threads=args.torch_threads,
        _output_root=_artifact_output_root(args.workdir),
    )
    args.stage_failures = failures + detection_errors
    if mode == "compliance":
        return f"checks={checks} failures={failures} det_errors={detection_errors}"
    return f"tvs={generated_tvs} det_errors={detection_errors}"


def _run_pdcch(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    if mode == "performance":
        raise RuntimeError("PDCCH has no independent performance suite")
    from aerial_lls.regression.applications.gentv.testCompGenTV_pdcch import (
        testCompGenTV_pdcch,
    )

    cli_mode = "genTV" if mode == "gentv" else "testCompliance"
    checks, failures, generated_tvs, detection_errors = testCompGenTV_pdcch(
        selection,
        cli_mode,
        selectorContext=selector_context(selection),
        workers=args.workers,
        complianceBackend="matlab" if mode == "compliance" else "none",
        _device=args.device,
        _fidelity=args.fidelity,
        _precision=args.precision,
        _noise_backend=args.noise_backend,
        _torch_threads=args.torch_threads,
        _output_root=_artifact_output_root(args.workdir),
    )
    args.stage_failures = failures + detection_errors
    if mode == "compliance":
        return f"checks={checks} failures={failures} det_errors={detection_errors}"
    return f"tvs={generated_tvs} det_errors={detection_errors}"


def _run_csirs(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    if mode == "performance":
        raise RuntimeError("CSI-RS has no independent performance suite")
    from aerial_lls.regression.applications.gentv.testCompGenTV_csirs import (
        testCompGenTV_csirs,
    )

    cli_mode = "genTV" if mode == "gentv" else "testCompliance"
    checks, failures, generated_tvs, detection_errors = testCompGenTV_csirs(
        selection,
        cli_mode,
        selectorContext=selector_context(selection),
        workers=args.workers,
        complianceBackend="matlab" if mode == "compliance" else "none",
        _device=args.device,
        _fidelity=args.fidelity,
        _precision=args.precision,
        _noise_backend=args.noise_backend,
        _torch_threads=args.torch_threads,
        _output_root=_artifact_output_root(args.workdir),
    )
    args.stage_failures = failures + detection_errors
    if mode == "compliance":
        return f"checks={checks} failures={failures} det_errors={detection_errors}"
    return f"tvs={generated_tvs} det_errors={detection_errors}"


def _run_srs(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    if mode == "performance":
        raise RuntimeError("performance uses the profile's groups")
    from aerial_lls.regression.applications.gentv.testCompGenTV_srs import (
        testCompGenTV_srs,
    )

    cli_mode = "genTV" if mode == "gentv" else "testCompliance"
    checks, failures, generated_tvs, detection_errors = testCompGenTV_srs(
        selection,
        cli_mode,
        workers=args.workers,
        complianceBackend="matlab" if mode == "compliance" else "none",
        _device=args.device,
        _fidelity=args.fidelity,
        _precision=args.precision,
        _noise_backend=args.noise_backend,
        _torch_threads=args.torch_threads,
        _output_root=args.workdir,
    )
    args.stage_failures = failures + detection_errors
    return (
        f"checks={checks} failures={failures} det_errors={detection_errors}"
        if mode == "compliance"
        else f"tvs={generated_tvs} det_errors={detection_errors}"
    )


def _run_bfw(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    if mode == "performance":
        raise RuntimeError("BFW has no independent performance suite")
    if mode != "gentv":
        raise RuntimeError(
            "BFW supports GenTV only; it has no independent compliance backend"
        )
    from aerial_lls.bfw import (
        dependency_tv_ids,
        gentv_case_ids,
        resolve_gentv_case,
    )
    from aerial_lls.regression.applications.gentv.testCompGenTV_bfw import (
        testCompGenTV_bfw,
    )

    cli_mode = "genTV"
    dependency_root = args.dependency_tv_dir
    if dependency_root is None:
        selected = (
            gentv_case_ids()
            if selection == "full"
            else tuple(
                int(value)
                for value in (
                    selection if isinstance(selection, tuple) else (selection,)
                )
            )
        )
        required = {
            tv_id
            for case_id in selected
            for tv_id in dependency_tv_ids(resolve_gentv_case(case_id))
        }
        directory = args.workdir / "GPU_test_input"
        if required and all(
            any(
                directory.glob(
                    f"{'TVnr_ULMIX_' if tv_id > 21000 else 'TVnr_'}"
                    f"{tv_id:04d}_gNB_FAPI_s*.h5"
                )
            )
            for tv_id in required
        ):
            # In an all-channel run, ULMIX/SRS owns these already-emitted
            # artifacts. Reuse them so BFW cannot overwrite their direct-TV
            # metadata while still expanding the load-only BFW rows.
            dependency_root = args.workdir
    checks, failures, generated_tvs, detection_errors = testCompGenTV_bfw(
        selection,
        cli_mode,
        workers=args.workers,
        _device=args.device,
        _fidelity=args.fidelity,
        _precision=args.precision,
        _noise_backend=args.noise_backend,
        _torch_threads=args.torch_threads,
        _output_root=args.workdir,
        _dependency_tv_dir=dependency_root,
        _expand_dependencies=True,
    )
    args.stage_failures = failures
    return f"tvs={generated_tvs} det_errors={detection_errors}"


def _mixed_regression_case_ids(
    selection: CaseSelection,
    available: set[int],
    full_case_ids: Callable[[], tuple[int, ...]],
    compact_case_ids: Callable[[], tuple[int, ...]],
    channel: str,
) -> tuple[int, ...]:
    """Resolve the selected mixed-channel cases and retain profile validation errors."""
    if selection == "full":
        requested = full_case_ids()
    elif selection == "compact":
        requested = compact_case_ids()
    else:
        requested = tuple(
            (
                int(value)
                for value in (
                    selection if isinstance(selection, tuple) else (selection,)
                )
            )
        )
        unavailable = tuple((value for value in requested if value not in available))
        if unavailable:
            raise RuntimeError(
                f"the selected profile contains unconfigured {channel} TVs: "
                + ", ".join((str(value) for value in unavailable))
            )
    if not requested:
        raise RuntimeError(f"the selected profile contains no executable {channel} TVs")
    return requested


def _ulmix_regression_case_call(
    case_id: int,
    selection: CaseSelection,
    args: argparse.Namespace,
    pattern_103_cases: set[int],
    pattern_107_cases: set[int],
    pattern_cases: set[int],
):
    """Build one ordered ULMIX task with its original profile, pattern and selector flags."""
    return (
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix",
        "testCompGenTV_ulmix",
        (case_id, "genTV"),
        {
            "workers": 1,
            "output_root": args.workdir,
            "_device": args.device,
            "_fidelity": args.fidelity,
            "_precision": args.precision,
            "_noise_backend": args.noise_backend,
            "_torch_threads": args.torch_threads,
            "_perf_pattern": None
            if selection == "compact"
            else 103
            if case_id in pattern_103_cases
            else 107
            if case_id in pattern_107_cases
            else None,
            "_profile_cases": selection != "compact" and case_id not in pattern_cases,
            "_post_update_carrier_ports_for_high": selection != "compact"
            and case_id not in pattern_cases,
            **(
                {"_selector_context": selection}
                if selection in {"compact", "full"}
                else {}
            ),
            "_emit_summary": False,
        },
    )


def _consume_ordinary_performance_receipt(receipt, console) -> tuple[int, float, float]:
    """Await one observation, retain failure diagnostics and replay its console output."""
    observed = receipt.result()
    if observed.failures:
        failure = observed.failures[0]
        raise RuntimeError(
            f"performance observation failed: {failure.error_type}: {failure.message}"
        )
    (failed_case, case_started, case_finished, output) = dict(observed.values)[
        "performance-report"
    ]
    if output:
        print(output, end="" if output.endswith("\n") else "\n", file=console)
    return (failed_case, case_started, case_finished)


def _run_ulmix_regression_groups(args, selection, groups, testCompGenTV_ulmix, totals):
    """Run ordered serial ULMIX family groups with the existing selector and profile flags."""
    for cases, perf_pattern in groups:
        if not cases:
            continue
        values = testCompGenTV_ulmix(
            cases,
            "genTV",
            workers=args.workers,
            output_root=args.workdir,
            _device=args.device,
            _fidelity=args.fidelity,
            _precision=args.precision,
            _noise_backend=args.noise_backend,
            _torch_threads=args.torch_threads,
            _perf_pattern=perf_pattern,
            _profile_cases=selection != "compact" and perf_pattern is None,
            _post_update_carrier_ports_for_high=selection != "compact"
            and perf_pattern is None,
            **(
                {"_selector_context": selection}
                if selection in {"compact", "full"}
                else {}
            ),
            _emit_summary=False,
        )
        totals = [left + right for (left, right) in zip(totals, values, strict=True)]
    return totals


def _run_pusch_bler_performance_group(args, profile, stages) -> None:
    """Run the selected BLER curves in the existing report and worker contexts and append their stage result."""
    dispatch_started = time.perf_counter()
    report_path = (
        _artifact_output_root(Path(getattr(args, "workdir", Path.cwd())))
        / "refPuschBler.txt"
    )
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as report:
            with (
                redirect_stdout(_Tee(sys.stdout, report)),
                redirect_stderr(_Tee(sys.stderr, report)),
            ):
                calls = []
                for case_id, performance_mode, offsets in profile.perf.pusch_bler:
                    arguments = argparse.Namespace(
                        case_set=[case_id],
                        mode=performance_mode,
                        frames=10,
                        snr_offsets=[float(value) for value in offsets],
                        margin_target=None,
                        rel_num=10000,
                        workers=1,
                        device=args.device,
                        fidelity=args.fidelity,
                        precision=args.precision,
                        noise_backend=args.noise_backend,
                        torch_threads=args.torch_threads,
                        legacy_slot_channel=False,
                    )
                    calls.append(
                        (
                            "aerial_lls.regression.runRegression",
                            "_run_pusch_bler_curve_timed",
                            (arguments,),
                            {},
                        )
                    )
                results = run_case_calls(
                    calls, args.workers, native_threads=args.torch_threads
                )
                worker_busy_seconds: dict[int, float] = {}
                for ((exit_code, worker_pid, point_elapsed), output), (
                    case_id,
                    _performance_mode,
                    _offsets,
                ) in zip(results, profile.perf.pusch_bler, strict=True):
                    replay_output(output)
                    worker_busy_seconds[worker_pid] = (
                        worker_busy_seconds.get(worker_pid, 0.0) + point_elapsed
                    )
                    if exit_code:
                        raise RuntimeError(
                            f"PUSCH BLER TC{case_id} returned exit status {exit_code}"
                        )
    except (Exception, SystemExit) as error:
        if isinstance(error, SystemExit) and (not isinstance(error.code, str)):
            error = RuntimeError(f"PUSCH BLER exited with {error.code}")
        stages.append(
            _failed_stage(
                channel="pusch",
                mode="performance",
                started=dispatch_started,
                error=error,
            )
        )
    else:
        curves = len(profile.perf.pusch_bler)
        points = sum(
            (len(offsets) for (_case, _mode, offsets) in profile.perf.pusch_bler)
        )
        dispatch_elapsed = time.perf_counter() - dispatch_started
        worker_busy_max = max(worker_busy_seconds.values(), default=0.0)
        startup_dispatch_overhead = max(0.0, dispatch_elapsed - worker_busy_max)
        stages.append(
            StageResult(
                channel="pusch",
                mode="performance",
                status="PASS",
                elapsed_seconds=worker_busy_max,
                details=f"BLER curves={curves} points={points} transport_blocks={points * 200} worker_busy_max={worker_busy_max:.3f}s dispatch_wall={dispatch_elapsed:.3f}s startup_dispatch_overhead={startup_dispatch_overhead:.3f}s report={report_path}",
            )
        )


def _run_pusch_mmimo_performance_group(
    profile,
    args,
    _report_title,
    _HEADER,
    _SEPARATOR,
    stages,
    worker_arguments,
    _point_failed,
) -> None:
    """Run the selected mMIMO cases in the existing report and worker contexts and append their stage result."""
    cases = tuple(profile.perf.mmimo.pusch_cases)
    report_path = _artifact_output_root(args.workdir) / "refMmimoPerf.txt"
    calls = [
        (
            "aerial_lls.regression.applications.performance.testPerformance_pusch",
            "_run_pusch_performance_case_timed",
            (case_id, worker_arguments),
            {},
        )
        for case_id in cases
    ]
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as report:
            with (
                redirect_stdout(_Tee(sys.stdout, report)),
                redirect_stderr(_Tee(sys.stderr, report)),
            ):
                results = run_case_calls(
                    calls, args.workers, native_threads=args.torch_threads
                )
                print(_report_title(7))
                print(f"\n{_HEADER}")
                print(_SEPARATOR)
                failed = 0
                group_started = float("inf")
                group_finished = 0.0
                for (points, started, finished), output in results:
                    replay_output(output)
                    failed += int(any((_point_failed(point) for point in points)))
                    group_started = min(group_started, started)
                    group_finished = max(group_finished, finished)
                elapsed = group_finished - group_started
                print(_SEPARATOR)
                print(
                    f"Total TC = {len(cases)}, PASS = {len(cases) - failed}, FAIL = {failed}\n"
                )
                print(f"Elapsed time is {elapsed:.6f} seconds.\n")
    except (Exception, SystemExit) as error:
        stages.append(
            _failed_stage(
                channel="pusch",
                mode="performance",
                started=time.perf_counter(),
                error=error,
            )
        )
    else:
        stages.append(
            StageResult(
                channel="pusch",
                mode="performance",
                status="PASS" if failed == 0 else "FAIL",
                elapsed_seconds=elapsed,
                details="mMIMO mode=7 cases="
                + ",".join((str(value) for value in cases))
                + f" report={report_path}",
            )
        )


def _run_ulmix_parallel_regression_cases(
    args,
    requested,
    selection,
    pattern_103_cases,
    pattern_107_cases,
    pattern_cases,
    totals,
):
    """Submit the ordered scalar ULMIX worker wave, replay output and aggregate TV counters."""
    calls = [
        _ulmix_regression_case_call(
            case_id=case_id,
            selection=selection,
            args=args,
            pattern_103_cases=pattern_103_cases,
            pattern_107_cases=pattern_107_cases,
            pattern_cases=pattern_cases,
        )
        for case_id in requested
    ]
    for values, output in run_case_calls(calls, args.workers):
        replay_output(output)
        totals = [left + right for (left, right) in zip(totals, values, strict=True)]
    return totals


def _scheduled_performance_channel_order(
    selected_channels, profile, performance_groups
):
    """Return enabled performance channels in the existing scheduler order."""
    ordered_channels = tuple(
        (
            channel
            for channel in PERFORMANCE_CHANNEL_ORDER
            if channel in selected_channels
            and _performance_available(profile, channel, performance_groups)
        )
    )
    return ordered_channels


def _ordinary_performance_channel_set(selected_channels, performance_groups, profile):
    """Return selected channels with a nonempty ordinary performance campaign."""
    ordinary_channels = frozenset(
        (
            channel
            for channel in selected_channels
            if "normal" in performance_groups
            and (
                channel == "pusch"
                and profile.perf.pusch
                or (channel == "pucch" and profile.perf.pucch)
                or (channel == "prach" and profile.perf.prach)
                or (channel == "srs" and profile.perf.srs)
            )
        )
    )
    return ordinary_channels


def _performance_campaign_diagnostics(projected, outcome):
    """Project campaign status and diagnostic text while retaining the caller-owned outcome."""
    status = "FAIL" if any((value[1] == "FAIL" for value in projected)) else "PASS"
    details = "; ".join((value[3] for value in projected))
    details += (
        f"; campaign_items={len(outcome.work)} scheduler={outcome.elapsed_seconds:.3f}s"
    )
    return (status, details)


def _print_performance_group_reports(
    performance_groups, destinations, initialized_groups
) -> None:
    """Replay initialized performance report files after the scheduler scope has closed."""
    for group in performance_groups:
        path = destinations[group]
        if group in initialized_groups and path.exists():
            print(path.read_text(encoding="utf-8"), end="")


def _run_legacy_pusch_bler_group(recycle_graph_workers, supplemental_profile, args):
    """Run the legacy PUSCH BLER group with its runtime scope and worker recycle."""
    recycle_graph_workers()
    bler_profile = replace(
        supplemental_profile,
        perf=replace(
            supplemental_profile.perf,
            mmimo=replace(
                supplemental_profile.perf.mmimo, pusch_cases=(), pdsch_cases=()
            ),
        ),
    )
    with _performance_group_scope(args, "bler") as bler_args:
        _print_runtime_policy("performance/bler", bler_args)
        results = _run_pusch_performance(bler_profile, bler_args)
    return results


def _cleanup_scheduled_runsim_outputs(
    args: argparse.Namespace, profile: CoverageProfile, channel: str, selected_mode: str
) -> None:
    """Remove transient RUNSIM files after scheduled writers finish or raise."""
    if channel == "runsim" and selected_mode == "gentv":
        from .runsim_regression import (
            _cleanup_generated_runsim_files,
            runsim_profile,
        )

        # Wait for campaign writers before cleaning transient RUNSIM
        # files, including when generation or projection fails.
        _cleanup_generated_runsim_files(args.workdir, runsim_profile(profile.level))


def _run_scheduled_regression_mode(
    args,
    selected_channels,
    selected_mode,
    selected_all,
    mode,
    stages,
    campaign_scheduler,
    profile,
    phase_timings,
    aborted,
):
    """Run scheduled TV or compliance channels while the caller owns scheduler and runtime scopes."""
    from aerial_lls.regression.runregression_gentv import (
        build_runregression_gentv_plan,
        project_runregression_gentv,
    )
    from aerial_lls.runtime import ExecutionPolicy

    policy = ExecutionPolicy(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        optimization_backend=args.backend,
        graph_scope=args.graph_scope,
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=args.require_graph,
        report_backend_decisions=args.report_backend_decisions,
    )
    phase_started = time.perf_counter()
    scheduler_seconds = 0.0
    phase_items = 0
    previous_channel: str | None = None
    for channel in selected_channels:
        if selected_mode == "compliance" and channel not in COMPLIANCE_CHANNELS:
            aborted = _record_unavailable_compliance_stage(
                channel=channel,
                selected_mode=selected_mode,
                selected_all=selected_all,
                mode=mode,
                stages=stages,
            )
            if aborted:
                break
            continue
        if previous_channel is not None and _requires_case_pool_recycle(
            channel, selected_mode, args, previous_channel=previous_channel
        ):
            campaign_scheduler.recycle_workers()
        resolved = build_runregression_gentv_plan(
            profile,
            selected_channels=(channel,),
            selected_modes=(selected_mode,),
            policy=policy,
            workdir=args.workdir,
            dependency_tv_dir=args.dependency_tv_dir,
        )
        unit_started = time.perf_counter()
        try:
            try:
                outcome = campaign_scheduler.run(resolved.campaign)
                projected = project_runregression_gentv(resolved, outcome)
            finally:
                _cleanup_scheduled_runsim_outputs(args, profile, channel, selected_mode)
        except (Exception, SystemExit) as error:
            stages.append(
                _failed_stage(
                    channel=channel,
                    mode=selected_mode,
                    started=unit_started,
                    error=error,
                )
            )
            _release_parent_cuda_memory(args)
            aborted = True
            break
        unit_elapsed = time.perf_counter() - unit_started
        scheduler_seconds += outcome.elapsed_seconds
        phase_items += len(outcome.work)
        if len(projected) != 1:
            raise RuntimeError(
                f"single mode/channel campaign produced {len(projected)} summaries"
            )
        summary = projected[0]
        stages.append(
            StageResult(
                channel=channel,
                mode=selected_mode,
                status=summary.status,
                elapsed_seconds=unit_elapsed,
                details=f"{summary.details} scheduler={outcome.elapsed_seconds:.3f}s",
            )
        )
        previous_channel = channel
        _release_parent_cuda_memory(args)
        if summary.status == "FAIL":
            aborted = True
            break
    phase_timings.append(
        PhaseTiming(
            name=selected_mode,
            elapsed_seconds=time.perf_counter() - phase_started,
            scheduler_seconds=scheduler_seconds,
            details=f"units={sum((stage.mode == selected_mode for stage in stages))} items={phase_items}",
        )
    )
    if selected_mode == "gentv":
        deleted = _cleanup_disabled_gentv_files(
            args.workdir, profile.level, selected_mode
        )
        if profile.level in (0, 1):
            print(f"Removed {deleted} disabled GenTV files.")
    if selected_mode == "compliance":
        from aerial_lls.compliance import close_shared_matlab_session

        close_shared_matlab_session()
    return aborted


def _run_legacy_regression_channels(
    selected_channels, selected_mode, args, selected_all, mode, stages, profile, aborted
):
    """Run direct channel runners with the existing shared-pool lifetime and first-failure stop."""
    with ExitStack() as stage_stack:
        shared_case_pool = False
        for channel in selected_channels:
            if _needs_legacy_regression_case_pool(
                selected_mode=selected_mode,
                args=args,
                shared_case_pool=shared_case_pool,
                channel=channel,
            ):
                stage_stack.enter_context(
                    persistent_case_pool(
                        args.workers, native_threads=args.native_threads
                    )
                )
                shared_case_pool = True
            if selected_mode == "compliance" and channel not in COMPLIANCE_CHANNELS:
                aborted = _record_unavailable_compliance_stage(
                    channel=channel,
                    selected_mode=selected_mode,
                    selected_all=selected_all,
                    mode=mode,
                    stages=stages,
                )
                if aborted:
                    break
                continue
            runner = CHANNEL_RUNNERS.get(channel)
            if runner is None:
                stages.append(
                    StageResult(
                        channel=channel,
                        mode=selected_mode,
                        status="FAIL",
                        elapsed_seconds=0.0,
                        details=f"{channel.upper()} {selected_mode} runner is not migrated",
                    )
                )
                aborted = True
                break
            if _requires_case_pool_recycle(channel, selected_mode, args):
                recycle_active_case_pool()
            aborted = _run_legacy_regression_channel(
                channel=channel,
                selected_mode=selected_mode,
                args=args,
                profile=profile,
                runner=runner,
                stages=stages,
            )
            if aborted:
                break
    if selected_mode == "gentv":
        deleted = _cleanup_disabled_gentv_files(
            args.workdir, profile.level, selected_mode
        )
        if profile.level in (0, 1):
            print(f"Removed {deleted} disabled GenTV files.")
    return aborted


def _needs_legacy_regression_case_pool(
    selected_mode, args, shared_case_pool, channel
) -> bool:
    """Check whether the direct channel runner needs the shared case pool."""
    return (
        selected_mode in {"gentv", "compliance"}
        and args.workers > 1
        and (not shared_case_pool)
        and (selected_mode != "compliance" or channel in COMPLIANCE_CHANNELS)
    )


def _has_legacy_pusch_bler_cases(
    performance_groups, selected_channels, supplemental_profile
) -> bool:
    """Check the selected legacy PUSCH BLER coverage."""
    return (
        "bler" in performance_groups
        and "pusch" in selected_channels
        and supplemental_profile.perf.pusch_bler
    )


def _has_legacy_pusch_mmimo_cases(selected_channels, mmimo_profile) -> bool:
    """Check the selected legacy PUSCH massive-MIMO coverage."""
    return "pusch" in selected_channels and mmimo_profile.perf.mmimo.pusch_cases


def _has_legacy_pdsch_mmimo_cases(selected_channels, mmimo_profile) -> bool:
    """Check the selected legacy PDSCH massive-MIMO coverage."""
    return "pdsch" in selected_channels and mmimo_profile.perf.mmimo.pdsch_cases


def _record_unavailable_compliance_stage(
    channel, selected_mode, selected_all, mode, stages
) -> bool:
    """Record the existing skip or failure for a channel without a compliance backend."""
    status = "SKIP" if selected_all or mode == "all" else "FAIL"
    stages.append(
        StageResult(
            channel=channel,
            mode=selected_mode,
            status=status,
            elapsed_seconds=0.0,
            details="no compliance backend",
        )
    )
    return status == "FAIL"


def _run_legacy_regression_channel(
    channel, selected_mode, args, profile, runner, stages
) -> bool:
    """Execute one direct channel runner, record its result and release parent CUDA memory."""
    started = time.perf_counter()
    args.stage_failures = 0
    try:
        selection = "full" if channel == "runsim" else profile.tv[channel]
        details = runner(selection, selected_mode, args)
    except (Exception, SystemExit) as error:
        stages.append(
            _failed_stage(
                channel=channel, mode=selected_mode, started=started, error=error
            )
        )
        _release_parent_cuda_memory(args)
        aborted = True
        return aborted
    stage_failed = bool(getattr(args, "stage_failures", 0))
    stages.append(
        StageResult(
            channel=channel,
            mode=selected_mode,
            status="FAIL" if stage_failed else "PASS",
            elapsed_seconds=time.perf_counter() - started,
            details=details,
        )
    )
    _release_parent_cuda_memory(args)
    return stage_failed


def _performance_group_has_failures(results) -> bool:
    """Check whether a completed performance group requests the existing first-failure stop."""
    return any((result.status == "FAIL" for result in results))


def _run_ulmix(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    """Run the profile's configured direct, PERF-pattern, and BFW ULMIX rows."""

    if mode != "gentv":
        raise RuntimeError("ULMIX supports GenTV only; it has no compliance backend")
    from aerial_lls.catalogs.mixed_uplink import (
        compact_ulmix_case_ids,
        configured_ulmix_case_ids,
        full_ulmix_case_ids,
        pattern_103_ulmix_tv_case_ids,
        pattern_107_ulmix_tv_case_ids,
    )
    from aerial_lls.regression.applications.gentv.testCompGenTV_ulmix import (
        _print_header,
        _print_summary,
        testCompGenTV_ulmix,
    )

    available = set(configured_ulmix_case_ids())
    requested = _mixed_regression_case_ids(
        selection=selection,
        available=available,
        full_case_ids=full_ulmix_case_ids,
        compact_case_ids=compact_ulmix_case_ids,
        channel="ULMIX",
    )
    pattern_103_cases = set(pattern_103_ulmix_tv_case_ids())
    pattern_107_cases = set(pattern_107_ulmix_tv_case_ids())
    pattern_cases = pattern_103_cases | pattern_107_cases
    groups = (
        ((("compact",), None),)
        if selection == "compact"
        else (
            (tuple(value for value in requested if value not in pattern_cases), None),
            (tuple(value for value in requested if value in pattern_103_cases), 103),
            (tuple(value for value in requested if value in pattern_107_cases), 107),
        )
    )
    totals = [0, 0, 0, 0, 0]
    started = time.perf_counter()
    _print_header(selection)
    if args.workers > 1 and len(requested) > 1:
        # Direct and PERF-pattern cases have independent output names. Submit
        # one ordered wave so a slow direct-case tail cannot leave GPUs idle
        # before the pattern family starts. Scalar tasks retain fine-grained
        # load balancing across the heterogeneous direct inventory.
        totals = _run_ulmix_parallel_regression_cases(
            args=args,
            requested=requested,
            selection=selection,
            pattern_103_cases=pattern_103_cases,
            pattern_107_cases=pattern_107_cases,
            pattern_cases=pattern_cases,
            totals=totals,
        )
    else:
        totals = _run_ulmix_regression_groups(
            args=args,
            selection=selection,
            groups=groups,
            testCompGenTV_ulmix=testCompGenTV_ulmix,
            totals=totals,
        )
    _checks, failures, cuphy_tvs, fapi_tvs, detection_errors = totals
    _print_summary(cuphy_tvs, fapi_tvs, detection_errors)
    print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    args.stage_failures = int(failures)
    return (
        f"cases={len(requested)} failures={int(failures)} "
        f"cuPHY={int(cuphy_tvs)} FAPI={int(fapi_tvs)}"
    )


def _dlmix_regression_groups(
    selection: CaseSelection,
    requested: tuple[int, ...],
    direct_cases: set[int],
    pattern_103_cases: set[int],
    pattern_107_cases: set[int],
) -> tuple[tuple[str | tuple[int, ...], int | None], ...]:
    """Group full, compact and explicit DLMIX selections by PERF pattern."""
    groups = (
        (("compact", None),)
        if selection == "compact"
        else (("full", None),)
        if selection == "full"
        else (
            (tuple(value for value in requested if value in direct_cases), None),
            (tuple(value for value in requested if value in pattern_103_cases), 103),
            (tuple(value for value in requested if value in pattern_107_cases), 107),
        )
    )
    return groups


def _run_dlmix(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    """Run the profile's configured direct and PERF-pattern DLMIX TV rows."""

    if mode != "gentv":
        raise RuntimeError("DLMIX supports GenTV only; it has no compliance backend")
    from aerial_lls.catalogs.mixed_downlink import (
        compact_dlmix_case_ids,
        executable_dlmix_tv_case_ids,
        full_dlmix_case_ids,
        pattern_103_dlmix_tv_case_ids,
        pattern_107_dlmix_tv_case_ids,
    )
    from aerial_lls.regression.applications.gentv.testCompGenTV_dlmix import (
        _print_header,
        _print_summary,
        testCompGenTV_dlmix,
    )

    direct_cases = set(executable_dlmix_tv_case_ids())
    pattern_103_cases = set(pattern_103_dlmix_tv_case_ids())
    pattern_107_cases = set(pattern_107_dlmix_tv_case_ids())
    pattern_cases = pattern_103_cases | pattern_107_cases
    available = direct_cases | pattern_cases
    requested = _mixed_regression_case_ids(
        selection=selection,
        available=available,
        full_case_ids=full_dlmix_case_ids,
        compact_case_ids=compact_dlmix_case_ids,
        channel="DLMIX",
    )
    groups = _dlmix_regression_groups(
        selection, requested, direct_cases, pattern_103_cases, pattern_107_cases
    )
    totals = [0, 0, 0, 0, 0]
    started = time.perf_counter()
    _print_header(selection)
    with persistent_case_pool(
        args.workers,
        native_threads=getattr(args, "native_threads", args.torch_threads),
    ):
        for cases, perf_pattern in groups:
            if not cases:
                continue
            values = testCompGenTV_dlmix(
                cases,
                "genTV",
                workers=args.workers,
                output_root=_artifact_output_root(args.workdir),
                _device=args.device,
                _fidelity=args.fidelity,
                _precision=args.precision,
                _noise_backend=args.noise_backend,
                _torch_threads=args.torch_threads,
                _perf_pattern=perf_pattern,
                _generate_ue_tv=False,
                _enable_ue_rx=False,
                _generate_yaml=False,
                **(
                    {"selectorContext": selection}
                    if selection in {"compact", "full"}
                    else {}
                ),
                _emit_summary=False,
            )
            totals = [left + right for left, right in zip(totals, values, strict=True)]
    _checks, failures, cuphy_tvs, fapi_tvs, detection_errors = totals
    _print_summary(cuphy_tvs, fapi_tvs, detection_errors)
    print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    # LLS's numeric regression selection does not run DLMIX UE RX, and
    # detection diagnostics are not promoted to GenTV regression failures.
    args.stage_failures = int(failures)
    return (
        f"cases={len(requested)} failures={int(failures)} "
        f"cuPHY={int(cuphy_tvs)} FAPI={int(fapi_tvs)} "
        f"det_errors={int(detection_errors)}"
    )


def _run_runsim(selection: CaseSelection, mode: str, args: argparse.Namespace) -> str:
    """Run the profile-level LLS RUNSIM generator wave."""

    del selection
    if mode != "gentv":
        raise RuntimeError("RUNSIM supports the profile GenTV wave only")
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    from .runsim_regression import run_runsim_profile

    runtime = RuntimeConfig.create(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        workload="gentv",
    )
    with runtime.activated():
        result = run_runsim_profile(
            args.level,
            workers=args.workers,
            native_threads=getattr(args, "native_threads", args.torch_threads),
            output_root=args.workdir,
        )
    args.stage_failures = result.failures
    return f"generators={len(result.stages)} failures={result.failures}"


def _ordinary_performance_groups(
    profile: CoverageProfile,
    selected_channels: frozenset[str],
) -> list[tuple[str, tuple[object, ...], CaseSelection, list[int]]]:
    """Expand donor-ordered ordinary performance selections into cases."""

    groups: list[tuple[str, tuple[object, ...], CaseSelection, list[int]]] = []
    if "pusch" in selected_channels:
        from aerial_lls.regression.applications.performance.testPerformance_pusch import (
            _parse_cases,
        )

        for mode, selection in profile.perf.pusch:
            groups.append(
                (
                    "pusch",
                    (mode,),
                    selection,
                    _parse_cases(_selection_tokens(selection), mode),
                )
            )
    if "pucch" in selected_channels:
        from aerial_lls.regression.applications.performance.testPerformance_pucch import (
            _parse_cases,
        )

        for fmt, mode, selection in profile.perf.pucch:
            groups.append(
                (
                    "pucch",
                    (fmt, mode),
                    selection,
                    _parse_cases(selection, fmt, mode),
                )
            )
    if "prach" in selected_channels:
        from aerial_lls.regression.applications.performance.testPerformance_prach import (
            _parse_cases,
        )

        for false_detection, selection in profile.perf.prach:
            groups.append(
                (
                    "prach",
                    (false_detection,),
                    selection,
                    _parse_cases(selection),
                )
            )
    if "srs" in selected_channels:
        from aerial_lls.regression.applications.performance.testPerformance_srs import (
            _parse,
        )

        for channel_type, selection in profile.perf.srs:
            groups.append(
                (
                    "srs",
                    (channel_type,),
                    selection,
                    _parse(selection),
                )
            )
    return groups


def _ordinary_performance_arguments(
    channel: str,
    parameters: tuple[object, ...],
    args: argparse.Namespace,
) -> dict[str, object]:
    common: dict[str, object] = {
        "frames": 1,
        "device": args.device,
        "fidelity": args.fidelity,
        "precision": args.precision,
        "noise_backend": args.noise_backend,
        "torch_threads": args.torch_threads,
        "legacy_slot_channel": bool(getattr(args, "legacy_slot_channel", False)),
    }
    if channel == "pusch":
        common["snr_offsets"] = (0.0,)
    elif channel == "pucch":
        common.update(
            {
                "format": int(parameters[0]),
                "mode": int(parameters[1]),
                "offset": 0.0,
                "version": "38.104.v16.4",
            }
        )
    elif channel == "prach":
        common.update(
            {
                "false_detection": bool(parameters[0]),
                "snr_offsets": (0.0,),
            }
        )
    elif channel == "srs":
        common["channel"] = str(parameters[0])
    else:
        raise ValueError(f"unsupported ordinary performance channel {channel!r}")
    return common


def _run_ordinary_performance_case(
    channel: str,
    case_id: int,
    arguments: dict[str, object],
) -> tuple[object, float, float]:
    """Execute one ordinary case through its established channel worker."""

    started = time.perf_counter()
    if channel == "pusch":
        from aerial_lls.regression.applications.performance.testPerformance_pusch import (
            _run_pusch_performance_case,
        )

        result = _run_pusch_performance_case(case_id, arguments)
    elif channel == "pucch":
        from aerial_lls.regression.applications.performance.testPerformance_pucch import (
            _run_point,
        )

        result = _run_point(case_id, arguments)
    elif channel == "prach":
        from aerial_lls.regression.applications.performance.testPerformance_prach import (
            _run_prach_performance_case,
        )

        result = _run_prach_performance_case(case_id, arguments)
    elif channel == "srs":
        from aerial_lls.regression.applications.performance.testPerformance_srs import (
            _worker,
        )

        result = _worker(case_id, 0.0, arguments)
    else:
        raise ValueError(f"unsupported ordinary performance channel {channel!r}")
    return result, started, time.perf_counter()


def _ordinary_performance_failed(
    channel: str,
    parameters: tuple[object, ...],
    result: object,
) -> bool:
    if channel == "pusch":
        from aerial_lls.regression.applications.performance.testPerformance_pusch import (
            _point_failed,
        )

        return any(_point_failed(point) for point in result)  # type: ignore[arg-type]
    if channel == "pucch":
        from aerial_lls.regression.applications.performance.testPerformance_pucch import (
            _allowed,
        )

        mode = int(parameters[1])
        return bool(
            result.error_rate > _allowed(int(parameters[0]), mode)  # type: ignore[attr-defined]
            or (
                mode not in (1, 6) and math.isnan(float(result.timing_rmse_seconds))  # type: ignore[attr-defined]
            )
        )
    if channel == "prach":
        return any(
            point.pfd > 0.01 or point.pmd > 0.001
            for point in result  # type: ignore[union-attr]
        )
    return bool(result)


def _print_ordinary_performance_header(
    channel: str,
    parameters: tuple[object, ...],
) -> str:
    if channel == "pusch":
        from aerial_lls.regression.applications.performance.testPerformance_pusch import (
            _HEADER,
            _SEPARATOR,
            _report_title,
        )

        print(_report_title(int(parameters[0])))
        print(f"\n{_HEADER}")
        print(_SEPARATOR)
        return _SEPARATOR
    if channel == "pucch":
        from aerial_lls.regression.applications.performance.testPerformance_pucch import (
            _HEADER,
            _SEP,
            _title,
        )

        print(_title(int(parameters[0]), int(parameters[1])))
        print(f"\n{_HEADER}")
        print(_SEP)
        return _SEP
    if channel == "prach":
        from aerial_lls.regression.applications.performance.testPerformance_prach import (
            _HEADER,
            _SEPARATOR,
        )

        print(
            "Test PRACH false detection rate:"
            if parameters[0]
            else "Test PRACH miss detection rate:"
        )
        print(f"\n{_HEADER}")
        print(_SEPARATOR)
        return _SEPARATOR
    print("Test SRS detection:")
    print(
        "TC#  rnti  Nap nSym  Nrep sym0 cfgIdx seqId bwIdx cmbSz "
        "cmbOffset cs  SNR det SNRoffset snrErrDb toErrUs hestErrDb"
    )
    return ""


def _run_ordinary_performance(
    profile: CoverageProfile,
    args: argparse.Namespace,
    selected_channels: frozenset[str],
) -> tuple[StageResult, ...]:
    """Run all selected ordinary groups in one donor-ordered worker wave."""

    groups = _ordinary_performance_groups(profile, selected_channels)
    if not groups:
        return ()
    calls = [
        (
            __name__,
            "_run_ordinary_performance_case",
            (
                channel,
                case_id,
                _ordinary_performance_arguments(channel, parameters, args),
            ),
            {},
        )
        for channel, parameters, _selection, cases in groups
        for case_id in cases
    ]
    report_path = _artifact_output_root(args.workdir) / "refPerf.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    from aerial_lls.runtime import (
        AcceptedResultPipeline,
        CallableObservationConsumer,
        ObservationKind,
        ObservationSpec,
    )

    observation = ObservationSpec(
        kinds=(ObservationKind.PERFORMANCE,),
        host_materialize=True,
        queue_capacity=max(2, 2 * int(args.workers)),
        destinations_managed_by_consumers=True,
    )
    console = sys.stdout
    with report_path.open("w", encoding="utf-8") as report:
        with (
            redirect_stdout(_Tee(sys.stdout, report)),
            redirect_stderr(_Tee(sys.stderr, report)),
            AcceptedResultPipeline(observation, ()) as pipeline,
        ):
            # Consume ordered host results as they arrive. The GPU pool
            # refills a freed executor before yielding, so aggregation and
            # report I/O here overlap later numerical cases.
            results = iter_case_calls(
                calls,
                args.workers,
                native_threads=args.torch_threads,
            )

            channel_order: list[str] = []
            channel_totals: dict[str, int] = {}
            channel_failures: dict[str, int] = {}
            channel_started: dict[str, float] = {}
            channel_finished: dict[str, float] = {}
            for channel, parameters, _selection, cases in groups:
                separator = _print_ordinary_performance_header(channel, parameters)
                failed = 0
                group_started = float("inf")
                group_finished = 0.0
                receipts = []
                for case_id in cases:
                    host_result = next(results)

                    def consume_case(
                        accepted,
                        selected_channel=channel,
                        selected_parameters=parameters,
                    ):
                        (
                            (
                                case_result,
                                case_started,
                                case_finished,
                            ),
                            output,
                        ) = accepted.host_snapshot
                        report.write(output)
                        return (
                            int(
                                _ordinary_performance_failed(
                                    selected_channel,
                                    selected_parameters,
                                    case_result,
                                )
                            ),
                            float(case_started),
                            float(case_finished),
                            output,
                        )

                    receipts.append(
                        pipeline.submit_host_snapshot(
                            host_result,
                            identity=(channel, case_id),
                            consumers=(
                                CallableObservationConsumer(
                                    "performance-report",
                                    ObservationKind.PERFORMANCE,
                                    consume_case,
                                ),
                            ),
                        )
                    )
                for receipt in receipts:
                    failed_case, case_started, case_finished = (
                        _consume_ordinary_performance_receipt(receipt, console)
                    )
                    failed += failed_case
                    group_started = min(group_started, case_started)
                    group_finished = max(group_finished, case_finished)
                elapsed = (
                    0.0
                    if group_started == float("inf")
                    else group_finished - group_started
                )
                if separator:
                    print(separator)
                print(
                    f"Total TC = {len(cases)}, "
                    f"PASS = {len(cases) - failed}, FAIL = {failed}\n"
                )
                print(f"Elapsed time is {elapsed:.6f} seconds.\n")
                if channel not in channel_totals:
                    channel_order.append(channel)
                    channel_totals[channel] = 0
                    channel_failures[channel] = 0
                    channel_started[channel] = float("inf")
                    channel_finished[channel] = 0.0
                channel_totals[channel] += len(cases)
                channel_failures[channel] += failed
                channel_started[channel] = min(channel_started[channel], group_started)
                channel_finished[channel] = max(
                    channel_finished[channel], group_finished
                )
            print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    return tuple(
        StageResult(
            channel=channel,
            mode="performance",
            status="PASS" if channel_failures[channel] == 0 else "FAIL",
            elapsed_seconds=0.0
            if channel_started[channel] == float("inf")
            else channel_finished[channel] - channel_started[channel],
            details=f"ordinary tests={channel_totals[channel]} pass={channel_totals[channel] - channel_failures[channel]} fail={channel_failures[channel]} report={report_path}",
        )
        for channel in channel_order
    )


def _run_pusch_performance_in_pool(
    profile: CoverageProfile, args: argparse.Namespace
) -> tuple[StageResult, ...]:
    from aerial_lls.regression.applications.performance.testPerformance_pusch import (
        _HEADER,
        _SEPARATOR,
        _parse_cases,
        _point_failed,
        _report_title,
    )

    stages = []
    ordinary_groups = tuple(profile.perf.pusch)
    worker_arguments = {
        "frames": 1,
        "snr_offsets": (0.0,),
        "device": args.device,
        "fidelity": args.fidelity,
        "precision": args.precision,
        "noise_backend": args.noise_backend,
        "torch_threads": args.torch_threads,
    }
    group_cases = [
        _parse_cases(_selection_tokens(selection), performance_mode)
        for performance_mode, selection in ordinary_groups
    ]
    calls = [
        (
            "aerial_lls.regression.applications.performance.testPerformance_pusch",
            "_run_pusch_performance_case_timed",
            (case_id, worker_arguments),
            {},
        )
        for cases in group_cases
        for case_id in cases
    ]
    try:
        case_results = run_case_calls(
            calls,
            args.workers,
            native_threads=args.torch_threads,
        )
    except (Exception, SystemExit) as error:
        stages.append(
            _failed_stage(
                channel="pusch",
                mode="performance",
                started=time.perf_counter(),
                error=error,
            )
        )
    else:
        result_index = 0
        for (performance_mode, selection), cases in zip(
            ordinary_groups, group_cases, strict=True
        ):
            print(_report_title(performance_mode))
            print(f"\n{_HEADER}")
            print(_SEPARATOR)
            failed = 0
            group_started = float("inf")
            group_finished = 0.0
            for case_id in cases:
                (points, started, finished), output = case_results[result_index]
                result_index += 1
                replay_output(output)
                failed += int(any(_point_failed(point) for point in points))
                group_started = min(group_started, started)
                group_finished = max(group_finished, finished)
            elapsed = (
                0.0 if group_started == float("inf") else group_finished - group_started
            )
            print(_SEPARATOR)
            print(
                f"Total TC = {len(cases)}, PASS = {len(cases) - failed}, "
                f"FAIL = {failed}\n"
            )
            print(f"Elapsed time is {elapsed:.6f} seconds.\n")
            stages.append(
                StageResult(
                    channel="pusch",
                    mode="performance",
                    status="PASS" if failed == 0 else "FAIL",
                    elapsed_seconds=elapsed,
                    details=f"ordinary mode={performance_mode} cases={selection}",
                )
            )
    if profile.perf.pusch_bler:
        _run_pusch_bler_performance_group(args, profile, stages)
    if profile.perf.mmimo.pusch_cases:
        _run_pusch_mmimo_performance_group(
            profile=profile,
            args=args,
            _report_title=_report_title,
            _HEADER=_HEADER,
            _SEPARATOR=_SEPARATOR,
            stages=stages,
            worker_arguments=worker_arguments,
            _point_failed=_point_failed,
        )
    return tuple(stages)


def _run_pusch_bler_curve(arguments: argparse.Namespace) -> int:
    """Execute one resolved BLER curve through its application service."""

    from aerial_lls.regression.applications.performance.testPerformance_pusch import (
        _run,
    )
    from aerial_lls.regression.parallel_cases import resolve_cli_device

    arguments.device, _gpu_ids = resolve_cli_device(
        arguments.device, None, workers=arguments.workers
    )
    return _run(arguments)


def _run_pusch_bler_curve_timed(
    arguments: argparse.Namespace,
) -> tuple[int, int, float]:
    """Run one curve and return worker identity plus busy time."""

    started = time.perf_counter()
    result = _run_pusch_bler_curve(arguments)
    return result, os.getpid(), time.perf_counter() - started


def _run_pusch_performance(
    profile: CoverageProfile, args: argparse.Namespace
) -> tuple[StageResult, ...]:
    """Reuse spawned GPU workers across all ordinary and BLER case groups."""

    with persistent_case_pool(
        args.workers,
        native_threads=getattr(args, "native_threads", args.torch_threads),
    ):
        return _run_pusch_performance_in_pool(profile, args)


def _run_prach_performance(
    profile: CoverageProfile, args: argparse.Namespace
) -> tuple[StageResult, ...]:
    """Run both LLS PRACH false/miss groups in one persistent GPU pool."""

    from aerial_lls.regression.applications.performance.testPerformance_prach import (
        _HEADER,
        _SEPARATOR,
        _parse_cases,
    )

    groups = tuple(profile.perf.prach)
    calls = []
    group_cases: list[list[int]] = []
    for false_detection, selection in groups:
        cases = _parse_cases(selection)
        group_cases.append(cases)
        arguments = {
            "frames": 1,
            "false_detection": bool(false_detection),
            "snr_offsets": (0.0,),
            "device": args.device,
            "fidelity": args.fidelity,
            "precision": args.precision,
            "noise_backend": args.noise_backend,
            "torch_threads": args.torch_threads,
        }
        calls.extend(
            (
                "aerial_lls.regression.applications.performance.testPerformance_prach",
                "_run_prach_performance_case_timed",
                (case_id, arguments),
                {},
            )
            for case_id in cases
        )
    stages: list[StageResult] = []
    with persistent_case_pool(
        args.workers,
        native_threads=getattr(args, "native_threads", args.torch_threads),
    ):
        try:
            results = run_case_calls(
                calls,
                args.workers,
                native_threads=args.torch_threads,
            )
        except (Exception, SystemExit) as error:
            return (
                _failed_stage(
                    channel="prach",
                    mode="performance",
                    started=time.perf_counter(),
                    error=error,
                ),
            )
    result_index = 0
    for (false_detection, selection), cases in zip(groups, group_cases, strict=True):
        print(
            "Test PRACH false detection rate:"
            if false_detection
            else "Test PRACH miss detection rate:"
        )
        print(f"\n{_HEADER}")
        print(_SEPARATOR)
        failed = 0
        group_started = float("inf")
        group_finished = 0.0
        for _case in cases:
            (points, started, finished), output = results[result_index]
            result_index += 1
            replay_output(output)
            failed += int(
                any(point.pfd > 0.01 or point.pmd > 0.001 for point in points)
            )
            group_started = min(group_started, started)
            group_finished = max(group_finished, finished)
        elapsed = (
            0.0 if group_started == float("inf") else group_finished - group_started
        )
        print(_SEPARATOR)
        print(
            f"Total TC = {len(cases)}, PASS = {len(cases) - failed}, FAIL = {failed}\n"
        )
        print(f"Elapsed time is {elapsed:.6f} seconds.\n")
        stages.append(
            StageResult(
                channel="prach",
                mode="performance",
                status="PASS" if failed == 0 else "FAIL",
                elapsed_seconds=elapsed,
                details=f"false_detection={int(bool(false_detection))} cases={selection}",
            )
        )
    return tuple(stages)


def _run_pucch_performance(
    profile: CoverageProfile, args: argparse.Namespace
) -> tuple[StageResult, ...]:
    from aerial_lls.regression.applications.performance.testPerformance_pucch import (
        testPerformance_pucch,
    )

    stages = []
    with persistent_case_pool(
        args.workers,
        native_threads=getattr(args, "native_threads", args.torch_threads),
    ):
        for fmt, test_mode, selection in profile.perf.pucch:
            started = time.perf_counter()
            try:
                total, failed, _points = testPerformance_pucch(
                    caseSet=selection,
                    SNRoffset=0,
                    Nframe=1,
                    pucchFormat=fmt,
                    pucchTestMode=test_mode,
                    workers=args.workers,
                    _device=args.device,
                    _fidelity=args.fidelity,
                    _precision=args.precision,
                    _noise_backend=args.noise_backend,
                    _torch_threads=args.torch_threads,
                    _legacy_slot_channel=bool(
                        getattr(args, "legacy_slot_channel", False)
                    ),
                )
            except (Exception, SystemExit) as error:
                stages.append(
                    _failed_stage(
                        channel="pucch",
                        mode="performance",
                        started=started,
                        error=error,
                    )
                )
                break
            stages.append(
                StageResult(
                    channel="pucch",
                    mode="performance",
                    status="PASS" if failed == 0 else "FAIL",
                    elapsed_seconds=time.perf_counter() - started,
                    details=f"format={fmt} mode={test_mode} cases={selection}",
                )
            )
            if failed:
                break
    return tuple(stages)


def _run_srs_performance(
    profile: CoverageProfile, args: argparse.Namespace
) -> tuple[StageResult, ...]:
    from aerial_lls.regression.applications.performance.testPerformance_srs import (
        testPerformance_srs,
    )

    stages = []
    for channel_type, selection in profile.perf.srs:
        started = time.perf_counter()
        try:
            total, failed = testPerformance_srs(
                caseSet=selection,
                chanType=channel_type,
                N_frame=1,
                SNR_offset=0,
                workers=args.workers,
                _device=args.device,
                _fidelity=args.fidelity,
                _precision=args.precision,
                _noise_backend=args.noise_backend,
                _torch_threads=args.torch_threads,
            )
        except (Exception, SystemExit) as error:
            stages.append(
                _failed_stage(
                    channel="srs", mode="performance", started=started, error=error
                )
            )
            break
        stages.append(
            StageResult(
                channel="srs",
                mode="performance",
                status="PASS" if failed == 0 else "FAIL",
                elapsed_seconds=time.perf_counter() - started,
                details=f"channel={channel_type} cases={selection}",
            )
        )
        if failed:
            break
    return tuple(stages)


def _run_pdsch_performance(
    profile: CoverageProfile, args: argparse.Namespace
) -> tuple[StageResult, ...]:
    from aerial_lls.regression.applications.performance.testPerformance_pdsch import (
        testPerformance_pdsch,
    )
    from aerial_lls.runtime.numerical_policy import RuntimeConfig as DonorRuntimeConfig

    cases = tuple(profile.perf.mmimo.pdsch_cases)
    if not cases:
        return ()
    runtime = DonorRuntimeConfig.create(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        workload="performance",
    )
    started = time.perf_counter()
    report_path = _artifact_output_root(args.workdir) / "refMmimoPerf.txt"
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        activated = getattr(runtime, "activated", None)
        scope = activated() if callable(activated) else runtime.activate()
        with scope if hasattr(scope, "__enter__") else nullcontext():
            with report_path.open("a", encoding="utf-8") as report:
                with (
                    redirect_stdout(_Tee(sys.stdout, report)),
                    redirect_stderr(_Tee(sys.stderr, report)),
                ):
                    total, failed, *_ = testPerformance_pdsch(
                        cases,
                        0,
                        profile.perf.mmimo.frames,
                        profile.perf.mmimo.mode,
                        workers=args.workers,
                        _worker_runtime={
                            "device": args.device,
                            "fidelity": args.fidelity,
                            "precision": args.precision,
                            "noise_backend": args.noise_backend,
                            "torch_threads": args.torch_threads,
                        },
                    )
    except (Exception, SystemExit) as error:
        return (
            _failed_stage(
                channel="pdsch", mode="performance", started=started, error=error
            ),
        )
    return (
        StageResult(
            channel="pdsch",
            mode="performance",
            status="PASS" if failed == 0 else "FAIL",
            elapsed_seconds=time.perf_counter() - started,
            details=f"mMIMO cases={','.join(map(str, cases))} total={total} report={report_path}",
        ),
    )


@contextmanager
def _performance_group_scope(
    args: argparse.Namespace, group: str
) -> Iterator[argparse.Namespace]:
    group_args = argparse.Namespace(**vars(args))
    configs = getattr(args, "performance_runtime_configs", None)
    config = configs.get(group) if isinstance(configs, Mapping) else None
    if config is not None:
        for name in (
            "device",
            "fidelity",
            "precision",
            "noise_backend",
            "torch_threads",
        ):
            if hasattr(config, name):
                setattr(group_args, name, getattr(config, name))
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    runtime = RuntimeConfig.create(
        device=group_args.device,
        fidelity=group_args.fidelity,
        precision=group_args.precision,
        noise_backend=group_args.noise_backend,
        torch_threads=group_args.torch_threads,
        workload="performance",
    )
    with runtime.activated():
        yield group_args


def _run_legacy_performance_groups(
    profile: CoverageProfile,
    args: argparse.Namespace,
    selected_channels: tuple[str, ...],
    performance_groups: tuple[str, ...],
    ordinary_channels: frozenset[str],
    supplemental_profile: CoverageProfile,
    stages: list[StageResult],
    recycle_graph_workers: Callable[[], None],
) -> tuple[StageResult, ...]:
    """Run legacy performance groups with the existing shared pool and first-failure returns."""
    with persistent_case_pool(
        args.workers, native_threads=getattr(args, "native_threads", args.torch_threads)
    ):
        if ordinary_channels:
            recycle_graph_workers()
            with _performance_group_scope(args, "normal") as normal_args:
                _print_runtime_policy("performance/normal", normal_args)
                results = _run_ordinary_performance(
                    profile, normal_args, ordinary_channels
                )
            stages.extend(results)
            if _performance_group_has_failures(results):
                return tuple(stages)
        if _has_legacy_pusch_bler_cases(
            performance_groups, selected_channels, supplemental_profile
        ):
            results = _run_legacy_pusch_bler_group(
                recycle_graph_workers, supplemental_profile, args
            )
            stages.extend(results)
            if _performance_group_has_failures(results):
                return tuple(stages)
        if "mmimo" in performance_groups:
            recycle_graph_workers()
            mmimo_profile = replace(
                supplemental_profile,
                perf=replace(supplemental_profile.perf, pusch_bler=()),
            )
            with _performance_group_scope(args, "mmimo") as mmimo_args:
                _print_runtime_policy("performance/mmimo", mmimo_args)
                if _has_legacy_pusch_mmimo_cases(selected_channels, mmimo_profile):
                    results = _run_pusch_performance(mmimo_profile, mmimo_args)
                    stages.extend(results)
                    if _performance_group_has_failures(results):
                        return tuple(stages)
                if _has_legacy_pdsch_mmimo_cases(selected_channels, mmimo_profile):
                    stages.extend(_run_pdsch_performance(mmimo_profile, mmimo_args))
    return tuple(stages)


def _run_performance_profile(
    profile: CoverageProfile,
    args: argparse.Namespace,
    selected_channels: tuple[str, ...],
    performance_groups: tuple[str, ...] = PERFORMANCE_GROUP_ORDER,
    *,
    scheduler: object | None = None,
) -> tuple[StageResult, ...]:
    """Run one channel at a time while reusing the process/GPU pool."""

    # The argument-light branch is retained only for direct compatibility
    # tests of the pre-campaign private helpers.  Every command-created
    # request carries ``backend`` and uses the immutable campaign path.
    if hasattr(args, "backend"):
        from aerial_lls.regression.campaign import CampaignScheduler
        from aerial_lls.regression.runregression_performance import (
            build_runregression_performance_plan,
            project_runregression_performance,
        )
        from aerial_lls.runtime import ExecutionPolicy

        def policy_from(value: object) -> ExecutionPolicy:
            return ExecutionPolicy(
                device=str(getattr(value, "device", args.device)),
                fidelity=str(getattr(value, "fidelity", args.fidelity)),
                precision=str(getattr(value, "precision", args.precision)),
                noise_backend=str(getattr(value, "noise_backend", args.noise_backend)),
                torch_threads=int(getattr(value, "torch_threads", args.torch_threads)),
                optimization_backend=str(getattr(value, "backend", args.backend)),
                graph_scope=str(getattr(value, "graph_scope", args.graph_scope)),
                graph_warmup=int(getattr(value, "graph_warmup", args.graph_warmup)),
                plan_cache_mib=int(
                    getattr(value, "plan_cache_mib", args.plan_cache_mib)
                ),
                require_graph=bool(getattr(value, "require_graph", args.require_graph)),
                report_backend_decisions=bool(
                    getattr(
                        value,
                        "report_backend_decisions",
                        args.report_backend_decisions,
                    )
                ),
            )

        policy = policy_from(args)
        configs = getattr(args, "performance_runtime_configs", None)
        group_policies = (
            {name: policy_from(value) for name, value in configs.items()}
            if isinstance(configs, Mapping)
            else {}
        )
        report_root = _artifact_output_root(args.workdir)
        destinations = {
            "normal": report_root / "refPerf.txt",
            "bler": report_root / "refPuschBler.txt",
            "mmimo": report_root / "refMmimoPerf.txt",
        }
        report_root.mkdir(parents=True, exist_ok=True)
        initialized_groups: set[str] = set()

        scheduler_scope = (
            nullcontext(scheduler)
            if scheduler is not None
            else CampaignScheduler(
                args.workers,
                native_threads=getattr(args, "native_threads", args.torch_threads),
            )
        )
        stages: list[StageResult] = []
        with scheduler_scope as active_scheduler:
            assert active_scheduler is not None
            ordered_channels = _scheduled_performance_channel_order(
                selected_channels, profile, performance_groups
            )
            for channel in ordered_channels:
                resolved = build_runregression_performance_plan(
                    profile,
                    selected_channels=(channel,),
                    performance_groups=performance_groups,
                    execution_policy=policy,
                    group_policies=group_policies,
                    report_root=report_root,
                    legacy_slot_channel=bool(args.legacy_slot_channel),
                )
                resolved_groups = {
                    item.stage.split(":", 1)[0] for item in resolved.campaign.items
                }
                for group in resolved_groups - initialized_groups:
                    destinations[group].write_text("", encoding="utf-8")
                    initialized_groups.add(group)
                started = time.perf_counter()
                outcome = active_scheduler.run(resolved.campaign)
                projected = project_runregression_performance(
                    resolved, outcome, append_reports=True
                )
                elapsed = time.perf_counter() - started
                status, details = _performance_campaign_diagnostics(projected, outcome)
                stages.append(
                    StageResult(
                        channel=channel,
                        mode="performance",
                        status=status,
                        elapsed_seconds=elapsed,
                        details=details,
                    )
                )
        _print_performance_group_reports(
            performance_groups, destinations, initialized_groups
        )
        return tuple(stages)

    def recycle_graph_workers() -> None:
        if getattr(args, "backend", "original") != "graph":
            return
        from aerial_lls.regression.parallel_cases import recycle_active_case_pool

        recycle_active_case_pool()

    stages: list[StageResult] = []
    ordinary_channels = _ordinary_performance_channel_set(
        selected_channels, performance_groups, profile
    )
    supplemental_profile = replace(
        profile,
        perf=replace(
            profile.perf,
            pusch=(),
            pucch=(),
            prach=(),
            srs=(),
        ),
    )
    return _run_legacy_performance_groups(
        profile=profile,
        args=args,
        selected_channels=selected_channels,
        performance_groups=performance_groups,
        ordinary_channels=ordinary_channels,
        supplemental_profile=supplemental_profile,
        stages=stages,
        recycle_graph_workers=recycle_graph_workers,
    )


CHANNEL_RUNNERS["pusch"] = _run_pusch
CHANNEL_RUNNERS["pdsch"] = _run_pdsch
CHANNEL_RUNNERS["ssb"] = _run_ssb
CHANNEL_RUNNERS["pdcch"] = _run_pdcch
CHANNEL_RUNNERS["csirs"] = _run_csirs
CHANNEL_RUNNERS["prach"] = _run_prach
CHANNEL_RUNNERS["pucch"] = _run_pucch
CHANNEL_RUNNERS["srs"] = _run_srs
CHANNEL_RUNNERS["bfw"] = _run_bfw
CHANNEL_RUNNERS["ulmix"] = _run_ulmix
CHANNEL_RUNNERS["dlmix"] = _run_dlmix
CHANNEL_RUNNERS["runsim"] = _run_runsim
DEFAULT_CHANNEL_RUNNERS = dict(CHANNEL_RUNNERS)


def _normalize_channels(
    values: list[str] | tuple[str, ...] | str,
) -> tuple[tuple[str, ...], bool]:
    raw_values = [values] if isinstance(values, str) else list(values)
    tokens = [
        token.strip().lower().replace("-", "")
        for value in raw_values
        for token in value.split(",")
        if token.strip()
    ]
    aliases = {"csi_rs": "csirs", "csi rs": "csirs"}
    tokens = [aliases.get(token, token) for token in tokens]
    if not tokens:
        raise ValueError("channel selection must not be empty")
    if "all" in tokens:
        if len(tokens) != 1:
            raise ValueError("channel 'all' cannot be combined with other channels")
        return CHANNEL_ORDER, True
    unknown = sorted(set(tokens) - set(CHANNEL_ORDER))
    if unknown:
        raise ValueError(f"unknown channel selection(s): {', '.join(unknown)}")
    return tuple(channel for channel in CHANNEL_ORDER if channel in tokens), False


def _selected_modes(mode: str) -> tuple[str, ...]:
    normalized = mode.lower()
    if normalized == "all":
        return MODE_ORDER
    if normalized not in MODE_ORDER:
        raise ValueError(f"unsupported mode {mode!r}")
    return (normalized,)


def _normalize_performance_groups(
    values: list[str] | tuple[str, ...] | str,
) -> tuple[str, ...]:
    raw_values = [values] if isinstance(values, str) else list(values)
    tokens = [
        token.strip().lower()
        for value in raw_values
        for token in value.split(",")
        if token.strip()
    ]
    tokens = ["normal" if token == "ordinary" else token for token in tokens]
    if not tokens:
        raise ValueError("performance-group selection must not be empty")
    if "all" in tokens:
        if len(tokens) != 1:
            raise ValueError(
                "performance group 'all' cannot be combined with other groups"
            )
        return PERFORMANCE_GROUP_ORDER
    unknown = sorted(set(tokens) - set(PERFORMANCE_GROUP_ORDER))
    if unknown:
        raise ValueError("unknown performance group(s): " + ", ".join(unknown))
    return tuple(group for group in PERFORMANCE_GROUP_ORDER if group in tokens)


def _failed_stage(
    channel: str, mode: str, started: float, error: BaseException
) -> StageResult:
    if isinstance(error, Exception):
        traceback.print_exc()
    else:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
    return StageResult(
        channel=channel,
        mode=mode,
        status="FAIL",
        elapsed_seconds=time.perf_counter() - started,
        details=f"{type(error).__name__}: {error}",
    )


def _print_summary(result: RegressionResult) -> None:
    print("\nUnified runRegression timing/result summary:")
    print(f"  Level: {result.level}")
    print(f"  Channels: {','.join(result.requested_channels)}")
    print(f"  Mode: {result.requested_mode}")
    print("  Channel  Mode         Result  Wall span (s)  Details")
    print("  -------  -----------  ------  -------------  -------")
    for stage in result.stages:
        print(
            f"  {stage.channel.upper():<7}  {stage.mode:<11}  "
            f"{stage.status:<6}  {stage.elapsed_seconds:>13.1f}  {stage.details}"
        )
    if result.phase_timings:
        print("  Phase wall-time summary:")
        print("  Phase                 End-to-end (s)  Scheduler (s)  Details")
        print("  --------------------  --------------  -------------  -------")
        for phase in result.phase_timings:
            scheduler = (
                "—"
                if phase.scheduler_seconds is None
                else f"{phase.scheduler_seconds:.1f}"
            )
            print(
                f"  {phase.name:<20}  {phase.elapsed_seconds:>14.1f}  "
                f"{scheduler:>13}  {phase.details}"
            )
    print(f"Total elapsed time: {result.elapsed_seconds:.1f} s")
    print(f"Overall result: {'PASS' if result.passed else 'FAIL'}")


@contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _normal_performance_cases(
    profile: CoverageProfile, channel: str
) -> tuple[object, ...] | bool:
    """Return the selected normal campaign rows without eager channel lookups."""
    return (
        channel == "pusch"
        and profile.perf.pusch
        or (channel == "pucch" and profile.perf.pucch)
        or (channel == "prach" and profile.perf.prach)
        or (channel == "srs" and profile.perf.srs)
    )


def _mmimo_performance_cases(
    profile: CoverageProfile, channel: str
) -> tuple[int, ...] | bool:
    """Return the selected mmimo campaign rows without eager channel lookups."""
    return (
        channel == "pusch"
        and profile.perf.mmimo.pusch_cases
        or (channel == "pdsch" and profile.perf.mmimo.pdsch_cases)
    )


def _performance_available(
    profile: CoverageProfile,
    channel: str,
    groups: tuple[str, ...] = PERFORMANCE_GROUP_ORDER,
) -> bool:
    return bool(
        "normal" in groups
        and _normal_performance_cases(profile, channel)
        or ("bler" in groups and channel == "pusch" and profile.perf.pusch_bler)
        or ("mmimo" in groups and _mmimo_performance_cases(profile, channel))
    )


def _print_runtime_policy(mode: str, args: argparse.Namespace) -> None:
    """Print the resolved per-stage policy using LLS's console contract."""

    print(
        f"Runtime policy ({mode}): "
        f"fidelity={args.fidelity} precision={args.precision} "
        f"noise={args.noise_backend} device={args.device} "
        f"backend={getattr(args, 'backend', 'original')} "
        f"graph_scope={getattr(args, 'graph_scope', 'stage')} "
        f"plan_cache_mib={getattr(args, 'plan_cache_mib', 1024)}"
    )


def _configure_regression_stage_arguments(
    selected_mode: str,
    runtime_stack: ExitStack,
    base_args: argparse.Namespace,
    runtime_configs: Mapping[str, object] | argparse.Namespace | None,
) -> argparse.Namespace:
    """Apply stage policy and register activation with the caller-owned runtime stack."""
    args = argparse.Namespace(**vars(base_args))
    config: object | None = runtime_configs
    if isinstance(runtime_configs, Mapping):
        config = runtime_configs.get(selected_mode)
    if config is not None:
        for name in (
            "device",
            "fidelity",
            "precision",
            "noise_backend",
            "torch_threads",
            "backend",
            "graph_scope",
            "graph_warmup",
            "plan_cache_mib",
            "require_graph",
            "report_backend_decisions",
        ):
            if hasattr(config, name):
                setattr(args, name, getattr(config, name))
        activated = getattr(config, "activated", None)
        activate = getattr(config, "activate", None)
        if callable(activated):
            runtime_stack.enter_context(activated())
        elif callable(activate):
            scope = activate()
            if hasattr(scope, "__enter__"):
                runtime_stack.enter_context(scope)
        else:
            from aerial_lls.runtime.numerical_policy import RuntimeConfig

            runtime_stack.enter_context(
                RuntimeConfig.create(
                    device=args.device,
                    fidelity=args.fidelity,
                    precision=args.precision,
                    noise_backend=args.noise_backend,
                    torch_threads=args.torch_threads,
                    workload=selected_mode,
                    backend=args.backend,
                    graph_scope=args.graph_scope,
                    graph_warmup=args.graph_warmup,
                    plan_cache_mib=args.plan_cache_mib,
                    require_graph=args.require_graph,
                    report_backend_decisions=args.report_backend_decisions,
                ).activated()
            )
    return args


@dataclass(frozen=True, slots=True)
class _RegressionPerformanceResult:
    """Published performance rows/timing and the scheduler state after this phase."""

    stages: tuple[StageResult, ...]
    phase_timings: tuple[PhaseTiming, ...]
    failed: bool
    scheduler_mode: str | None


def _run_regression_performance_mode(
    selected_channels,
    profile,
    selected_performance_groups,
    selected_all,
    mode,
    args,
    campaign_scheduler,
    campaign_scheduler_mode,
):
    """Run the performance phase and return its rows, timing and scheduler outcome."""
    stages = []
    phase_timings = []
    aborted = False
    unavailable = tuple(
        (
            channel
            for channel in selected_channels
            if not _performance_available(profile, channel, selected_performance_groups)
        )
    )
    for channel in unavailable:
        status = "SKIP" if selected_all or mode == "all" else "FAIL"
        stages.append(
            StageResult(
                channel,
                "performance",
                status,
                0.0,
                f"no Level {profile.level} performance selection",
            )
        )
        aborted = aborted or status == "FAIL"
    if aborted:
        return _RegressionPerformanceResult(
            tuple(stages), tuple(phase_timings), aborted, campaign_scheduler_mode
        )
    available_channels = tuple(
        (channel for channel in selected_channels if channel not in unavailable)
    )
    if not available_channels:
        return _RegressionPerformanceResult(
            tuple(stages), tuple(phase_timings), aborted, campaign_scheduler_mode
        )
    started = time.perf_counter()
    try:
        if campaign_scheduler is not None and campaign_scheduler_mode != "performance":
            campaign_scheduler.recycle_workers()
            campaign_scheduler_mode = "performance"
        results = _run_performance_profile(
            profile,
            args,
            available_channels,
            selected_performance_groups,
            scheduler=campaign_scheduler,
        )
    except (Exception, SystemExit) as error:
        stages.append(_failed_stage("performance", "performance", started, error))
        _release_parent_cuda_memory(args)
        phase_timings.append(
            PhaseTiming(
                "performance",
                time.perf_counter() - started,
                details="failed before campaign completion",
            )
        )
        aborted = True
        return _RegressionPerformanceResult(
            tuple(stages), tuple(phase_timings), aborted, campaign_scheduler_mode
        )
    stages.extend(results)
    _release_parent_cuda_memory(args)
    phase_timings.append(
        PhaseTiming(
            "performance", time.perf_counter() - started, details=f"rows={len(results)}"
        )
    )
    aborted = any((result.status == "FAIL" for result in results))
    return _RegressionPerformanceResult(
        tuple(stages), tuple(phase_timings), aborted, campaign_scheduler_mode
    )


def runRegression(
    level: int = 3,
    *,
    channels: list[str] | tuple[str, ...] | str = "all",
    mode: str = "all",
    workers: int = 8,
    native_threads: int = 1,
    workdir: str | Path | None = None,
    dependency_tv_dir: str | Path | None = None,
    runtime_configs: Mapping[str, object] | argparse.Namespace | None = None,
    performance_groups: list[str] | tuple[str, ...] | str = "all",
    performance_runtime_configs: Mapping[str, object] | None = None,
    backend: str = "original",
    graph_scope: str = "stage",
    graph_warmup: int = 3,
    plan_cache_mib: int = 1024,
    require_graph: bool = False,
    report_backend_decisions: bool = False,
    legacy_slot_channel: bool = True,
) -> RegressionResult:
    """Run selected aerial_lls work from the MATLAB-aligned coverage profile."""

    validate_workers(workers)
    validate_native_threads(native_threads)
    profile = coverage_profile(level)
    selected_channels, selected_all = _normalize_channels(channels)
    selected_modes = _selected_modes(mode)
    selected_performance_groups = _normalize_performance_groups(performance_groups)
    output_root = _resolve_workspace(workdir)
    output_root.mkdir(parents=True, exist_ok=True)
    base_args = argparse.Namespace(
        level=profile.level,
        workers=workers,
        native_threads=native_threads,
        workdir=output_root,
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=native_threads,
        dependency_tv_dir=None
        if dependency_tv_dir is None
        else Path(dependency_tv_dir).resolve(),
        performance_runtime_configs=performance_runtime_configs,
        backend=backend,
        graph_scope=graph_scope,
        graph_warmup=graph_warmup,
        plan_cache_mib=plan_cache_mib,
        require_graph=require_graph,
        report_backend_decisions=report_backend_decisions,
        legacy_slot_channel=bool(legacy_slot_channel),
    )

    def stage_arguments(
        selected_mode: str, runtime_stack: ExitStack
    ) -> argparse.Namespace:
        return _configure_regression_stage_arguments(
            selected_mode=selected_mode,
            runtime_stack=runtime_stack,
            base_args=base_args,
            runtime_configs=runtime_configs,
        )

    print("\n============================================================")
    print(f"runRegression: Level {profile.level} - {profile.name}")
    print(f"Selected channels: {','.join(selected_channels)}")
    print(f"Selected mode: {mode.lower()}")
    if "performance" in selected_modes:
        print("Selected performance groups: " + ",".join(selected_performance_groups))
    print(f"Channel/performance case workers: {workers}")
    print(f"Native numerical threads per worker: {native_threads}")
    print(f"Output workdir: {output_root}")
    print("RUNSIM selects the profile's runSimGenTV orchestration/configuration wave.")
    print("============================================================")

    stages: list[StageResult] = []
    phase_timings: list[PhaseTiming] = []
    run_started = time.perf_counter()
    aborted = False
    with _working_directory(output_root), ExitStack() as runtime_stack:
        campaign_modes = tuple(
            value for value in selected_modes if value in {"gentv", "compliance"}
        )
        campaign_path = bool(campaign_modes) and all(
            CHANNEL_RUNNERS.get(channel) is DEFAULT_CHANNEL_RUNNERS.get(channel)
            for channel in selected_channels
        )
        campaign_scheduler = None
        campaign_scheduler_mode: str | None = None
        for selected_mode in selected_modes:
            if aborted:
                break
            if selected_mode in {"gentv", "compliance"} and campaign_path:
                args = stage_arguments(selected_mode, runtime_stack)
                _print_runtime_policy(selected_mode, args)
                if campaign_scheduler is None:
                    from aerial_lls.regression.campaign import CampaignScheduler

                    campaign_scheduler = runtime_stack.enter_context(
                        CampaignScheduler(
                            workers,
                            native_threads=native_threads,
                        )
                    )
                elif campaign_scheduler_mode != selected_mode:
                    # A mode is an independent campaign and resource-lifetime
                    # boundary.  Reuse workers within the mode, but never let
                    # GenTV graph pools and allocator state leak into
                    # compliance (or compliance state into performance).
                    campaign_scheduler.recycle_workers()
                campaign_scheduler_mode = selected_mode
                assert campaign_scheduler is not None
                aborted = _run_scheduled_regression_mode(
                    args=args,
                    selected_channels=selected_channels,
                    selected_mode=selected_mode,
                    selected_all=selected_all,
                    mode=mode,
                    stages=stages,
                    campaign_scheduler=campaign_scheduler,
                    profile=profile,
                    phase_timings=phase_timings,
                    aborted=aborted,
                )
                continue
            args = stage_arguments(selected_mode, runtime_stack)
            _print_runtime_policy(selected_mode, args)
            if selected_mode == "performance":
                performance = _run_regression_performance_mode(
                    selected_channels,
                    profile,
                    selected_performance_groups,
                    selected_all,
                    mode,
                    args,
                    campaign_scheduler,
                    campaign_scheduler_mode,
                )
                stages.extend(performance.stages)
                phase_timings.extend(performance.phase_timings)
                aborted = performance.failed
                campaign_scheduler_mode = performance.scheduler_mode
                continue
            aborted = _run_legacy_regression_channels(
                selected_channels=selected_channels,
                selected_mode=selected_mode,
                args=args,
                selected_all=selected_all,
                mode=mode,
                stages=stages,
                profile=profile,
                aborted=aborted,
            )
            if selected_mode == "compliance":
                from aerial_lls.compliance import close_shared_matlab_session

                close_shared_matlab_session()

    result = RegressionResult(
        level=profile.level,
        requested_channels=selected_channels,
        requested_mode=mode.lower(),
        stages=tuple(stages),
        elapsed_seconds=time.perf_counter() - run_started,
        phase_timings=tuple(phase_timings),
    )
    _print_summary(result)
    return result


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


__all__ = [
    "CHANNEL_ORDER",
    "COMPLIANCE_CHANNELS",
    "PhaseTiming",
    "RegressionResult",
    "StageResult",
    "runRegression",
]
