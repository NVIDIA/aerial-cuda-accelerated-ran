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

"""LLS ULMIX configuration and bounded GenTV entry point."""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any as _Any

from aerial_lls.catalogs.mixed_uplink import (
    compact_ulmix_case_ids,
    compact_ulmix_fapi_only_case_ids,
    configured_ulmix_case_ids,
    executable_ulmix_tv_case_ids,
    full_ulmix_case_ids,
    full_ulmix_fapi_only_case_ids,
    write_ulmix_configs,
)
from aerial_lls.catalogs.mixed_uplink import (
    resolve_ulmix_case as resolve_ulmix_case,
)
from aerial_lls.catalogs.patterns import (
    configured_pattern_tv_case_ids,
    select_executable_perf_patterns,
)
from aerial_lls.regression import output as _command_output
from aerial_lls.regression.gentv import aggregate_mixed_gentv_counts
from aerial_lls.regression.gentv_runner import GentvCampaignRunner
from aerial_lls.regression.parallel_cases import (
    replay_output as replay_output,
)
from aerial_lls.regression.parallel_cases import (
    resolve_cli_device,
    run_case_calls,
    validate_workers,
    worker_device,
)


def _case_set_string(case_set: object) -> str:
    if isinstance(case_set, (str, int)):
        return str(case_set)
    return " ".join(str(int(value)) for value in case_set)


def _print_header(case_set: object) -> None:
    print(
        f"ULMIX: genTV = 1, testCompliance = 0, caseSet = {_case_set_string(case_set)}"
    )
    print("TC#  slotIdx cell  prach  pucch  pusch   srs")
    print("-" * 44)


def _print_summary(cuphy: int, fapi: int, detection_errors: int) -> None:
    print("-" * 44)
    print(
        f"Total cuPHY TV generated = {cuphy}, "
        f"total FAPI TV generated = {fapi}, "
        f"det-FAIL = {detection_errors}, \n"
    )


def _worker(case_id: int, **arguments: object):
    return testCompGenTV_ulmix(case_id, **arguments)


_Tee = _command_output.Tee


def _ulmix_selector_available_case_ids(
    pattern_id: str | None,
    normalized: tuple[str, ...],
    selector_context: str | None,
    config_only: bool,
    profile_cases: bool,
) -> tuple[int, ...]:
    """Resolve the authored case catalog for a ULMIX selector context."""
    if pattern_id is not None:
        # Authored pattern ranges may contain empty schedule slots; retain only
        # configured ULMIX rows, matching the existing genPerfPattern boundary.
        configured = set(configured_ulmix_case_ids())
        available = tuple(
            (
                case_id
                for case_id in configured_pattern_tv_case_ids(pattern_id, "ULMIX")
                if case_id in configured
            )
        )
    elif normalized == ("compact",) or selector_context == "compact":
        available = compact_ulmix_case_ids()
    elif normalized == ("full",):
        available = full_ulmix_case_ids()
    elif config_only or profile_cases:
        available = configured_ulmix_case_ids()
    else:
        available = executable_ulmix_tv_case_ids()
    return available


def _append_ulmix_case_selection_part(selected: list[int], item: str) -> None:
    """Append a numeric ULMIX case token while preserving empty-token handling."""
    item = item.strip()
    if not item:
        return
    if "-" in item:
        (start, stop) = (int(value) for value in item.split("-", 1))
        selected.extend(range(start, stop + 1))
    else:
        selected.append(int(item))


def _parse_case_tokens(
    tokens: list[str],
    *,
    config_only: bool,
    perf_pattern: object | None = None,
    profile_cases: bool = False,
    selector_context: str | None = None,
) -> tuple[int, ...]:
    pattern_id = (
        select_executable_perf_patterns((perf_pattern,))[0]
        if perf_pattern is not None
        else None
    )
    normalized = tuple(token.strip().lower() for token in tokens)
    available = _ulmix_selector_available_case_ids(
        pattern_id=pattern_id,
        normalized=normalized,
        selector_context=selector_context,
        config_only=config_only,
        profile_cases=profile_cases,
    )
    if not tokens or normalized == ("full",) or normalized == ("compact",):
        return available
    if any(value in {"full", "compact"} for value in normalized):
        raise ValueError("symbolic ULMIX selectors cannot be combined")
    selected = []
    for token in tokens:
        for item in token.split(","):
            _append_ulmix_case_selection_part(selected, item)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("ULMIX selection must contain unique case IDs")
    available_set = set(available)
    unsupported = tuple(value for value in selected if value not in available_set)
    if unsupported:
        scope = (
            f"PERF pattern {perf_pattern}"
            if perf_pattern is not None
            else "configuration"
            if config_only
            else "executable TV"
        )
        raise ValueError(f"ULMIX case {unsupported[0]} is outside the {scope} catalog")
    return tuple(selected)


def _resolve_selector_context(case_set: object, inherited: str | None) -> str:
    if inherited is not None:
        if inherited not in {"numeric", "compact", "full"}:
            raise ValueError(f"unsupported ULMIX selector context {inherited!r}")
        return inherited
    if isinstance(case_set, str):
        return (
            case_set.lower() if case_set.lower() in {"compact", "full"} else "numeric"
        )
    values = tuple(case_set) if not isinstance(case_set, int) else ()
    if len(values) == 1 and str(values[0]).lower() == "compact":
        return "compact"
    return "numeric"


def _artifact_emission(
    case_id: int,
    selector_context: str,
    default_cuphy: bool,
    default_fapi: bool,
) -> tuple[bool, bool]:
    """Apply MATLAB's selector-dependent ULMIX artifact policy."""

    if selector_context == "compact":
        return case_id not in compact_ulmix_fapi_only_case_ids(), True
    if selector_context == "full":
        return case_id not in full_ulmix_fapi_only_case_ids(), True
    return bool(default_cuphy), bool(default_fapi)


def _resolve_ulmix_entry_selection(
    comp_tv_mode: _Any,
    case_set: _Any,
    subset: tuple[int, int],
    emit_summary: bool,
    selector_context: str | None,
    perf_pattern: object | None,
    profile_cases: bool,
) -> tuple[str, tuple[int, ...], str]:
    """Validate the ULMIX mode, resolve its case selector and apply the authored subset filter."""
    mode = str(comp_tv_mode)
    if mode == "testCompliance":
        raise RuntimeError("ULMIX waveform compliance is out of contract")
    if mode not in {"both", "genTV", "genCfg"}:
        raise ValueError("ULMIX mode must be genTV, genCfg, or testCompliance")
    if mode == "both":
        if emit_summary:
            print("only support 'genTV' ")
        mode = "genTV"
    tokens = (
        [str(case_set)]
        if isinstance(case_set, (str, int))
        else [str(value) for value in case_set]
    )
    resolved_selector_context = _resolve_selector_context(case_set, selector_context)
    cases = _parse_case_tokens(
        tokens,
        config_only=mode == "genCfg",
        perf_pattern=perf_pattern,
        profile_cases=profile_cases,
        selector_context=resolved_selector_context,
    )
    modulus, remainder = (int(subset[1]), int(subset[0]))
    cases = tuple((value for value in cases if value % modulus == remainder))
    return (mode, cases, resolved_selector_context)


def testCompGenTV_ulmix(
    caseSet="full",
    compTvMode="genTV",
    subSetMod=(0, 1),
    relNum=10000,
    algSel=None,
    VARY_PRB_NUM=-1,
    *,
    workers=1,
    output_root: Path | str | None = None,
    _device: str | None = None,
    _fidelity="exact",
    _precision="fp64",
    _noise_backend="threefry",
    _torch_threads=1,
    _perf_pattern: object | None = None,
    _profile_cases: bool = False,
    _phase_timing: bool = False,
    _post_update_carrier_ports_for_high: bool = False,
    _selector_context: str | None = None,
    gpu_ids: str | None = None,
    contexts_per_gpu: int = 1,
    _campaign_worker: bool = False,
    _emit_summary=True,
):
    """Programmatic compatibility surface with an added ``genCfg`` mode."""

    started = time.perf_counter()
    validate_workers(int(workers))
    if _campaign_worker:
        resolved_device = str(_device or worker_device("cpu"))
    else:
        resolved_device, _configured_gpus = resolve_cli_device(
            _device,
            gpu_ids,
            workers=int(workers),
            contexts_per_gpu=int(contexts_per_gpu),
        )
    mode, cases, resolved_selector_context = _resolve_ulmix_entry_selection(
        comp_tv_mode=compTvMode,
        case_set=caseSet,
        subset=subSetMod,
        emit_summary=_emit_summary,
        selector_context=_selector_context,
        perf_pattern=_perf_pattern,
        profile_cases=_profile_cases,
    )
    root = Path.cwd() if output_root is None else Path(output_root)
    if mode == "genCfg":
        paths = write_ulmix_configs(cases, root)
        return len(cases), 0, 0, 0, tuple(paths)
    if _emit_summary:
        _print_header(caseSet)
    if not _campaign_worker:
        arguments = {
            "compTvMode": mode,
            "subSetMod": (0, 1),
            "relNum": relNum,
            "algSel": algSel,
            "VARY_PRB_NUM": VARY_PRB_NUM,
            "workers": 1,
            "output_root": root,
            "_device": resolved_device,
            "_fidelity": _fidelity,
            "_precision": _precision,
            "_noise_backend": _noise_backend,
            "_torch_threads": _torch_threads,
            "_perf_pattern": _perf_pattern,
            "_profile_cases": _profile_cases,
            "_phase_timing": _phase_timing,
            "_post_update_carrier_ports_for_high": _post_update_carrier_ports_for_high,
            "_selector_context": resolved_selector_context,
            "_campaign_worker": True,
            "_emit_summary": False,
        }
        compatibility_dispatcher = (
            run_case_calls
            if run_case_calls.__module__ != "aerial_lls.regression.parallel_cases"
            else None
        )
        dispatch = GentvCampaignRunner().dispatch_numeric_cases(
            cases,
            workers=int(workers),
            native_threads=int(_torch_threads),
            local_runner=lambda case_id: _worker(case_id, **arguments),
            worker_module=__name__,
            worker_function="_worker",
            worker_arguments=arguments,
            case_call_dispatcher=compatibility_dispatcher,
            worker_arguments_as_kwargs=True,
            detection_is_failure=False,
        )
        totals = aggregate_mixed_gentv_counts(
            tuple(tuple(map(int, result)) for result in dispatch.case_results)
        )
        if _emit_summary:
            _print_summary(totals[2], totals[3], totals[4])
            print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
        return tuple(totals)
    # Numerical execution is imported lazily so configuration generation is
    # CPU-only and never initializes CUDA.
    # Preserve compatibility initialization and rebinding order.
    # isort: off
    from aerial_lls.regression.ulmix_recipe import complete_ulmix_case
    from aerial_lls.sim.slots.uplink import run_ulmix_tvs
    from aerial_lls.catalogs.mixed_uplink import build_ulmix_case_config
    # isort: on

    def case_producer(case_id: int):
        config = build_ulmix_case_config(case_id)
        emit_cuphy, emit_fapi = _artifact_emission(
            case_id=case_id,
            selector_context=resolved_selector_context,
            default_cuphy=config.emit_cuphy,
            default_fapi=config.emit_fapi,
        )
        yaml_configuration = deepcopy(config.yaml_configuration)
        if yaml_configuration is not None:
            yaml_configuration["SimCtrl"]["genTV"]["cuPHY"] = int(emit_cuphy)
            yaml_configuration["SimCtrl"]["genTV"]["FAPI"] = int(emit_fapi)
        return replace(
            config,
            emit_cuphy=emit_cuphy,
            emit_fapi=emit_fapi,
            yaml_configuration=yaml_configuration,
        )

    result = run_ulmix_tvs(
        cases,
        root,
        accepted_consumer=complete_ulmix_case,
        case_producer=case_producer,
        workers=int(workers),
        device=worker_device(resolved_device),
        fidelity=str(_fidelity),
        precision=str(_precision),
        noise_backend=str(_noise_backend),
        torch_threads=int(_torch_threads),
        rel_num=int(relNum),
        algorithm_overrides=algSel,
        vary_prb_num=int(VARY_PRB_NUM),
        emit_rows=True,
        phase_timing=_phase_timing,
        post_update_carrier_ports_for_high=(_post_update_carrier_ports_for_high),
    )
    if _emit_summary:
        _print_summary(result[2], result[3], result[4])
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    return result


__all__ = ["testCompGenTV_ulmix"]
