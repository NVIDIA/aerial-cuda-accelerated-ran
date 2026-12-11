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

"""Complete LLS RUNSIM configuration/TV orchestration wave."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class RunSimProfile:
    level: int
    run_multi_slot: bool = True
    pcap: tuple[str, ...] = ()
    run_perf_ss_json: bool = False
    run_perf_ss_bwc: bool = False
    perf_bands: tuple[str, ...] = ()
    vf_ueg_sheets: tuple[str, ...] = ()
    run_perf_example: bool = False
    run_perf_vf: bool = False
    run_ch_est_coeffs: bool = False
    run_cuphycp: bool = False
    run_demo: bool = False
    run_lp_cuphycp: bool = False
    run_lp_poc2: bool = False
    lp_poc2_case_set: str = "compact"
    launch_pattern_cases: tuple[int, ...] = ()
    run_nvbug: bool = False


@dataclass(frozen=True, slots=True)
class GeneratorResult:
    name: str
    errors: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class RunSimRegressionResult:
    level: int
    stages: tuple[GeneratorResult, ...]

    @property
    def failures(self) -> int:
        return sum(stage.errors for stage in self.stages)


_PCAP_CASES = {
    "pusch": (
        "PUSCH",
        "cfg_pusch_pcap_example.yaml",
        "pusch_pcap_example",
    ),
    "uciOnPusch": (
        "UCI on PUSCH",
        "cfg_UciOnPusch_pcap_example.yaml",
        "UciOnPusch_pcap_example",
    ),
    "prach": ("PRACH", "cfg_prach_pcap_example.yaml", "prach_pcap_example"),
    "ssb": ("SSB", "cfg_ssb_pcap_example.yaml", "ssb_pcap_example"),
    "pdcch": ("PDCCH", "cfg_pdcch_pcap_example.yaml", "pdcch_pcap_example"),
    "pdsch": ("PDSCH", "cfg_pdsch_pcap_example.yaml", "pdsch_pcap_example"),
}


def runsim_profile(level: int) -> RunSimProfile:
    """Return the MATLAB-aligned RUNSIM selection for Levels 0, 1, 2, and 3."""

    if level in (0, 1):
        return RunSimProfile(
            level=level,
            pcap=tuple(_PCAP_CASES),
            run_ch_est_coeffs=True,
            run_demo=True,
            run_lp_poc2=True,
            lp_poc2_case_set="full" if level == 0 else "compact",
            launch_pattern_cases=tuple(range(1, 2008)),
            run_nvbug=True,
        )
    if level == 2:
        return RunSimProfile(
            level=2,
            pcap=tuple(_PCAP_CASES),
            run_demo=True,
            run_lp_poc2=True,
            lp_poc2_case_set="compact",
            launch_pattern_cases=tuple(range(1, 15)),
        )
    if level == 3:
        return RunSimProfile(
            level=3,
            run_multi_slot=False,
            pcap=("pusch", "pdsch"),
            launch_pattern_cases=(2, 7, 11, 12),
        )
    raise ValueError("RUNSIM level must be 0, 1, 2, or 3")


def _error_count(result: Any) -> int:
    if result is None:
        return 0
    if isinstance(result, tuple):
        return int(result[0]) if result else 0
    if isinstance(result, bool):
        return int(result)
    if isinstance(result, int):
        return result
    return 0


def _cleanup_runsim_stem(
    tv_root: Path,
    cuphy_channels: tuple[str, ...],
    stem: str,
) -> None:
    """Preserve one bounded stage of the existing calculation."""
    suffixes = ["gNB_FAPI", "DL_gNB_FAPI", "UL_gNB_FAPI"]
    suffixes.extend(
        f"{direction}{channel}_{side}_CUPHY"
        for channel in cuphy_channels
        for side in ("gNB", "UE")
        for direction in ("", "DL_", "UL_")
    )
    for suffix in suffixes:
        for path in tv_root.glob(f"{stem}_{suffix}_s*.h5"):
            if path.is_file() or path.is_symlink():
                path.unlink()
    for suffix in ("gNB_FAPI", "DL_gNB_FAPI", "UL_gNB_FAPI"):
        for path in tv_root.glob(f"{stem}_{suffix}_s*.yaml"):
            if path.is_file() or path.is_symlink():
                path.unlink()


def _cleanup_generated_runsim_files(output_root: Path, profile: RunSimProfile) -> None:
    """Discard the transient RUNSIM outputs removed by MATLAB runRegression."""

    for name in ("cfg_template_DL.yaml", "cfg_template_UL.yaml"):
        (output_root / name).unlink(missing_ok=True)

    stems = ["template_DL", "template_UL"]
    if profile.run_multi_slot:
        stems.append("cfg_list")
    stems.extend(_PCAP_CASES[key][2] for key in profile.pcap)
    tv_root = output_root / "GPU_test_input"
    if not tv_root.is_dir():
        return
    # Enumerate the RUNSIM artifact schema, not arbitrary stem prefixes:
    # reused output roots may contain retained references or notes.
    cuphy_channels = (
        "SSB",
        "PDCCH",
        "PDSCH",
        "CSIRS",
        "PRACH",
        "PUCCH",
        "PUSCH",
        "SRS",
        "BFW",
        "PUCCH_F0",
        "PUCCH_F1",
        "PUCCH_F2",
        "PUCCH_F3",
        "PUCCH_F4",
    )
    for stem in stems:
        _cleanup_runsim_stem(tv_root, cuphy_channels, stem)


def run_runsim_profile(
    level: int,
    *,
    workers: int = 1,
    native_threads: int = 1,
    execution_policy=None,
    output_root: Path | None = None,
) -> RunSimRegressionResult:
    """Project the RUNSIM campaign outcome through the legacy facade."""

    from aerial_lls.regression.campaign import CampaignScheduler
    from aerial_lls.regression.parallel_cases import replay_output
    from aerial_lls.regression.runsim_campaign import (
        build_runsim_campaign_plan,
        runsim_completion,
    )
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.runtime.numerical_policy import active_runtime_config

    if execution_policy is None:
        runtime = active_runtime_config()
        execution_policy = ExecutionPolicy(
            device="cpu" if runtime is None else str(runtime.device),
            fidelity="exact" if runtime is None else runtime.fidelity,
            precision="fp64" if runtime is None else runtime.precision,
            noise_backend="auto" if runtime is None else runtime.noise_backend,
            torch_threads=native_threads,
        )
    if not isinstance(execution_policy, ExecutionPolicy):
        raise TypeError("RUNSIM execution_policy must be ExecutionPolicy")
    root = (Path.cwd() if output_root is None else Path(output_root)).resolve()
    profile = runsim_profile(level)
    plan = build_runsim_campaign_plan(
        level,
        execution_policy=execution_policy,
        output_root=root,
    )
    try:
        outcome = CampaignScheduler(workers, native_threads=native_threads).run(plan)
    finally:
        # The DAG may run independent RUNSIM cases concurrently. Clean up only
        # after every case has finished writing its artifacts.
        _cleanup_generated_runsim_files(root, profile)
    results: list[GeneratorResult] = []
    for work in outcome.work:
        replay_output(work.output)
        completion = runsim_completion(work.observations)
        errors = max(completion.errors, int(work.status != "PASS"))
        name = work.identity.removeprefix("runsim:").replace("-", " ")
        print(
            f"RUNSIM: {name} {'FAIL' if errors else 'PASS'} "
            f"({work.runtime_seconds:.3f} s)"
        )
        results.append(GeneratorResult(name, errors, work.runtime_seconds))
    return RunSimRegressionResult(level, tuple(results))


__all__ = [
    "GeneratorResult",
    "RunSimProfile",
    "RunSimRegressionResult",
    "run_runsim_profile",
    "runsim_profile",
]
