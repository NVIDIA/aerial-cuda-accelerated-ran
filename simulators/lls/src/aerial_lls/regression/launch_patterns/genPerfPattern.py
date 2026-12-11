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

"""Configure and execute PERF-pattern TVs from the live MATLAB registry."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerial_lls.catalogs.patterns import (
    PerfPatternConfig,
    configured_pattern_tv_case_ids,
    resolve_perf_pattern,
    select_configurable_perf_patterns,
    select_executable_perf_patterns,
    write_perf_pattern_configs,
)
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.regression import output as _command_output
from aerial_lls.regression.parallel_cases import (
    configure_gpu_ids as configure_gpu_ids,
)
from aerial_lls.regression.parallel_cases import (
    validate_native_threads,
    validate_workers,
)

_Tee = _command_output.Tee

_MISSING = object()
_VALID_CHANNELS = (
    "ulmix",
    "allUL",
    "dlmix",
    "allDL",
    "launchPatternFile",
    "bfw",
    "all",
    "allChannels",
)


def _parse_cli_case_set(tokens: Sequence[str]):
    if not tokens:
        return "full"
    if len(tokens) == 1 and tokens[0].lower() in {"full", "compact", "selected"}:
        return tokens[0].lower()
    values: list[str] = []
    for argument in tokens:
        values.extend(token for token in argument.replace(",", " ").split() if token)
    if any(value.lower() in {"full", "compact", "selected"} for value in values):
        raise ValueError("symbolic PERF-pattern selectors cannot be combined")
    return values


def _channel_result(channel: str):
    if channel == "bfw":
        return struct(nTC=0, err=0, nTV=0, detErr=0, pattern=[])
    return struct(nTC=0, err=0, nCuphyTV=0, nFapiTV=0, detErr=0, pattern=[])


def _channels(channel_set: object) -> tuple[str, ...]:
    values = [channel_set] if isinstance(channel_set, str) else list(channel_set)
    values = ["allChannels" if value == "all" else str(value) for value in values]
    invalid = tuple(value for value in values if value not in _VALID_CHANNELS)
    if invalid:
        raise ValueError(
            f"Invalid channelSet: {invalid[0]}. Must be one of: "
            + ", ".join(_VALID_CHANNELS)
        )
    if "allChannels" in values:
        values = ["ulmix", "allUL", "dlmix", "allDL", "launchPatternFile", "bfw"]
    return tuple(values)


def _aggregate(target: object, values: tuple[object, ...], pattern_id: str) -> None:
    fields = (
        ("nTC", "err", "nTV", "detErr")
        if "nTV" in target
        else ("nTC", "err", "nCuphyTV", "nFapiTV", "detErr")
    )
    for field, value in zip(fields, values, strict=True):
        target[field] += value
    target.pattern.append(
        struct(pattern=pattern_id, **dict(zip(fields, values, strict=True)))
    )


def _record_perf_pattern_commands(
    commands: dict[str, list[str]],
    config: PerfPatternConfig,
    generate_launch_pattern: bool,
    generate_dlmix: bool,
    generate_ulmix: bool,
    generate_bfw: bool,
) -> None:
    """Record all pattern commands and print the selected channel commands."""
    commands["dlmix"].append(config.dlmix_command)
    commands["ulmix"].append(config.ulmix_command)
    commands["bfw"].append(config.bfw_command)
    if generate_launch_pattern and config.poc2_pattern:
        print(f"LP Command: genLP_POC2({config.pattern_number:.10g})")
    if generate_dlmix:
        print(f"DL MIX Command: {config.dlmix_command}")
    if generate_ulmix:
        print(f"UL MIX Command: {config.ulmix_command}")
    if generate_bfw and config.bfw_command:
        print(f"BFW Command: {config.bfw_command}")


@dataclass(frozen=True)
class _PerfPatternExecutionOptions:
    """Unvalidated execution arguments shared by the selected pattern channels."""

    workers: Any
    root: Path
    device: Any
    fidelity: Any
    precision: Any
    noise_backend: Any
    torch_threads: Any


def _execute_perf_pattern_generation(
    config: PerfPatternConfig,
    generate_launch_pattern: bool,
    generate_dlmix: bool,
    generate_ulmix: bool,
    generate_bfw: bool,
    results: Any,
    options: _PerfPatternExecutionOptions,
) -> None:
    """Generate the selected pattern channels in launch, downlink, uplink, BFW order."""
    perf_pattern = config.pattern_id
    if generate_launch_pattern and config.poc2_pattern:
        from aerial_lls.regression.launch_patterns.genLP_POC2 import genLP_POC2

        genLP_POC2(
            config.pattern_number,
            workers=options.workers,
            tv_dir=options.root / "GPU_test_input",
        )
    if generate_dlmix and config.dlmix_command:
        from aerial_lls.regression.applications.gentv.testCompGenTV_dlmix import (
            testCompGenTV_dlmix,
        )

        values = testCompGenTV_dlmix(
            "full",
            "genTV",
            workers=options.workers,
            # DLMIX accepts the TV directory; ULMIX accepts its parent.
            # Preserve the combined PERF-pattern layout.
            output_root=options.root / "GPU_test_input",
            _device=options.device,
            _fidelity=options.fidelity,
            _precision=options.precision,
            _noise_backend=options.noise_backend,
            _torch_threads=options.torch_threads,
            _perf_pattern=perf_pattern,
        )
        _aggregate(results.dlmix, values, config.pattern_id)
    if generate_ulmix and config.ulmix_command:
        from aerial_lls.regression.applications.gentv.testCompGenTV_ulmix import (
            testCompGenTV_ulmix,
        )

        values = testCompGenTV_ulmix(
            "full",
            "genTV",
            workers=options.workers,
            output_root=options.root,
            _device=options.device,
            _fidelity=options.fidelity,
            _precision=options.precision,
            _noise_backend=options.noise_backend,
            _torch_threads=options.torch_threads,
            _perf_pattern=perf_pattern,
        )
        _aggregate(results.ulmix, values, config.pattern_id)
    if generate_bfw and config.bfw_command:
        from aerial_lls.regression.applications.gentv.testCompGenTV_bfw import (
            testCompGenTV_bfw,
        )

        cases = configured_pattern_tv_case_ids(config.pattern_id, "BFW")
        values = testCompGenTV_bfw(
            cases,
            "genTV",
            workers=options.workers,
            _device=options.device,
            _fidelity=options.fidelity,
            _precision=options.precision,
            _noise_backend=options.noise_backend,
            _torch_threads=options.torch_threads,
            _output_root=options.root,
            _expand_dependencies=True,
        )
        _aggregate(results.bfw, values, config.pattern_id)


def _print_perf_pattern_summary(
    exec_cmd: Any,
    configs: tuple[PerfPatternConfig, ...],
    selected_mode: str,
    results: Any,
    started: float,
) -> None:
    """Print pattern and channel totals and the elapsed generation time."""
    print("--------------------------------------------\n")
    print(f"Total patterns = {len(configs)}")
    if exec_cmd and selected_mode != "genCfg":
        print(
            f"Total DLMIX: nTC={results.dlmix.nTC}, err={results.dlmix.err}, "
            f"nCuphyTV={results.dlmix.nCuphyTV}, "
            f"nFapiTV={results.dlmix.nFapiTV}, detErr={results.dlmix.detErr}"
        )
        print(
            f"Total ULMIX: nTC={results.ulmix.nTC}, err={results.ulmix.err}, "
            f"nCuphyTV={results.ulmix.nCuphyTV}, "
            f"nFapiTV={results.ulmix.nFapiTV}, detErr={results.ulmix.detErr}"
        )
        print(
            f"Total BFW:   nTC={results.bfw.nTC}, err={results.bfw.err}, "
            f"nTV={results.bfw.nTV}, detErr={results.bfw.detErr}"
        )
    print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    print("--------------------------------------------\n")


def _resolve_perf_pattern_call_defaults(
    caseSet: Any, channelSet: Any, exec_cmd: Any
) -> tuple[Any, Any, Any]:
    """Resolve omitted positional arguments with the original GenPERF defaults."""
    if caseSet is _MISSING:
        (caseSet, channelSet, exec_cmd) = ("full", "allChannels", 1)
    elif channelSet is _MISSING:
        (channelSet, exec_cmd) = ("allChannels", 1)
    elif exec_cmd is _MISSING:
        exec_cmd = 1
    return (caseSet, channelSet, exec_cmd)


def genPerfPattern(
    caseSet=_MISSING,
    channelSet=_MISSING,
    exec_cmd=_MISSING,
    *,
    workers=1,
    mode: str | None = None,
    native_threads: int = 1,
    workdir: str | os.PathLike[str] | None = None,
    device="cuda:0",
    fidelity="exact",
    precision="fp64",
    noise_backend="threefry",
    torch_threads: int = 1,
    gpu_ids=None,
):
    """Match MATLAB/LLS GenPERF selection and execution semantics."""
    started = time.perf_counter()
    caseSet, channelSet, exec_cmd = _resolve_perf_pattern_call_defaults(
        caseSet, channelSet, exec_cmd
    )
    validate_workers(int(workers))
    validate_native_threads(int(native_threads))
    selected_mode = "genTV" if mode is None else str(mode)
    if selected_mode not in {"genTV", "genCfg", "both"}:
        raise ValueError("mode must be one of: genTV, genCfg, both")
    if selected_mode == "both":
        selected_mode = "genTV"
    channels = _channels(channelSet)
    generate_ulmix = "ulmix" in channels or "allUL" in channels
    generate_dlmix = "dlmix" in channels or "allDL" in channels
    generate_bfw = "bfw" in channels or "allUL" in channels or "allDL" in channels
    generate_launch_pattern = "launchPatternFile" in channels
    root = Path.cwd() if workdir is None else Path(workdir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if selected_mode == "genCfg" or not exec_cmd:
        pattern_ids = select_configurable_perf_patterns(caseSet)
    else:
        pattern_ids = select_executable_perf_patterns(caseSet)
    configs = tuple((resolve_perf_pattern(pattern_id) for pattern_id in pattern_ids))
    if selected_mode == "genCfg":
        write_perf_pattern_configs(pattern_ids, root)
    results = struct(
        dlmix=_channel_result("dlmix"),
        ulmix=_channel_result("ulmix"),
        bfw=_channel_result("bfw"),
    )
    commands = {"dlmix": [], "ulmix": [], "bfw": []}
    for config in configs:
        print("----------------------------------------")
        print(f"Pattern {config.pattern_id}:")
        if config.base_tv_only:
            print(
                f"Pattern {config.pattern_number:.10g} is a base TV only pattern; skipping direct generation."
            )
            continue
        _record_perf_pattern_commands(
            commands=commands,
            config=config,
            generate_launch_pattern=generate_launch_pattern,
            generate_dlmix=generate_dlmix,
            generate_ulmix=generate_ulmix,
            generate_bfw=generate_bfw,
        )
        if not exec_cmd or selected_mode == "genCfg":
            continue
        _execute_perf_pattern_generation(
            config=config,
            generate_launch_pattern=generate_launch_pattern,
            generate_dlmix=generate_dlmix,
            generate_ulmix=generate_ulmix,
            generate_bfw=generate_bfw,
            results=results,
            options=_PerfPatternExecutionOptions(
                workers=workers,
                root=root,
                device=device,
                fidelity=fidelity,
                precision=precision,
                noise_backend=noise_backend,
                torch_threads=torch_threads,
            ),
        )
    _print_perf_pattern_summary(
        exec_cmd=exec_cmd,
        configs=configs,
        selected_mode=selected_mode,
        results=results,
        started=started,
    )
    return (results, commands["dlmix"], commands["ulmix"], commands["bfw"])


__all__ = ["genPerfPattern"]
