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

"""RUNSIM numerical and generator work expressed through the campaign engine."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from pathlib import Path

from aerial_lls.project_paths import RUNSIM_CONFIG_ROOT
from aerial_lls.runtime import (
    ExecutionPolicy,
    FilesystemArtifactSink,
    GentvArtifactProjection,
    ObservationKind,
    ObservationSpec,
)

from .campaign import (
    CAMPAIGN_ADAPTERS,
    AcceptanceSpec,
    CampaignExecution,
    CampaignKind,
    CampaignObserverRef,
    CampaignPlan,
    CampaignRngStart,
    CampaignWorkItem,
    CaptureSpec,
    FailureMode,
    GeneratorRequest,
    NumericalOutcome,
    SweepSpec,
)
from .runsim_application import RunSimCampaignResult
from .runsim_regression import RunSimProfile, runsim_profile


@dataclass(frozen=True, slots=True)
class RunSimRequest:
    multi_slot: bool
    configuration: Path | None
    tv_name: str | None = None
    capture_name: str | None = None


@dataclass(frozen=True, slots=True)
class RunSimGeneratorResult:
    """Typed envelope preventing legacy tuples from crossing Block 2."""

    value: object
    errors: int


@dataclass(frozen=True, slots=True)
class RunSimCompletion:
    errors: int
    artifact_paths: tuple[str, ...]
    message: str = ""

    @property
    def campaign_passed(self) -> bool:
        return self.errors == 0


@dataclass(frozen=True, slots=True)
class RunSimArtifactCompletion:
    artifact_paths: tuple[str, ...]

    @property
    def campaign_passed(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class RunSimDispositionCompletion:
    errors: int
    message: str = ""

    @property
    def campaign_passed(self) -> bool:
        return self.errors == 0


def _error_count(result: object) -> int:
    if result is None:
        return 0
    if isinstance(result, tuple):
        return int(result[0]) if result else 0
    if isinstance(result, bool):
        return int(result)
    if isinstance(result, int):
        return result
    return 0


def execute_runsim_generator(
    resolved: object,
    execution_policy: ExecutionPolicy,
    sweep: SweepSpec | None,
    capture: CaptureSpec,
) -> NumericalOutcome:
    del execution_policy, sweep, capture
    if not isinstance(resolved, GeneratorRequest):
        raise TypeError("RUNSIM generator requires GeneratorRequest")
    callback = getattr(importlib.import_module(resolved.module), resolved.function)
    value = callback(*resolved.args, **dict(resolved.kwargs))
    errors = _error_count(value)
    return NumericalOutcome(RunSimGeneratorResult(value, errors), float(errors))


def execute_runsim_case(
    resolved: object,
    execution_policy: ExecutionPolicy,
    sweep: SweepSpec | None,
    capture: CaptureSpec,
) -> NumericalOutcome:
    del sweep, capture
    if not isinstance(resolved, RunSimRequest):
        raise TypeError("RUNSIM numerical adapter requires RunSimRequest")
    from .runsim_application import runSim_campaign, runSim_multiSlot_campaign

    if resolved.multi_slot:
        if resolved.configuration is None:
            raise ValueError("multi-slot RUNSIM requires a configuration list")
        value = runSim_multiSlot_campaign(
            resolved.configuration,
            resolved.tv_name,
            policy=execution_policy,
        )
    else:
        value = runSim_campaign(
            resolved.configuration,
            resolved.tv_name,
            resolved.capture_name,
            policy=execution_policy,
        )
    return NumericalOutcome(value, float(value.errors))


GENERATOR_ADAPTER = CAMPAIGN_ADAPTERS.register(
    "runsim.generator", __name__, "execute_runsim_generator"
)
COMPOSITE_GENERATOR_ADAPTER = CAMPAIGN_ADAPTERS.register(
    "runsim.composite-generator", __name__, "execute_runsim_generator"
)
RUNSIM_ADAPTER = CAMPAIGN_ADAPTERS.register(
    "runsim.case", __name__, "execute_runsim_case"
)


def _value(execution: CampaignExecution) -> object:
    if not execution.succeeded or execution.outcome is None:
        raise RuntimeError(
            f"RUNSIM execution failed: {execution.error_type}: "
            f"{execution.error_message}"
        )
    return execution.outcome.value


def complete_runsim_artifacts(
    item: CampaignWorkItem[object], execution: CampaignExecution
) -> RunSimArtifactCompletion:
    value = _value(execution)
    if not isinstance(value, RunSimCampaignResult):
        raise TypeError("RUNSIM artifact observer requires a numerical result")
    paths: tuple[str, ...] = ()
    if value.artifacts is not None:
        root = item.observation.output_root
        if root is None:
            raise ValueError("RUNSIM artifact observation requires output_root")
        source = value.artifacts
        if any(
            declaration.path.is_absolute()
            for declaration in source.inventory.declarations
        ) or any(artifact.path.is_absolute() for artifact in source.artifacts):
            raise ValueError("Block 2 returned an absolute RUNSIM destination")
        declarations = tuple(
            replace(
                declaration,
                path=Path(root) / declaration.path,
            )
            for declaration in source.inventory.declarations
        )
        artifacts = tuple(
            replace(
                artifact,
                path=Path(root) / artifact.path,
            )
            for artifact in source.artifacts
        )
        projection = GentvArtifactProjection(
            source.provenance,
            replace(source.inventory, declarations=declarations),
            artifacts,
        )
        paths = tuple(str(path) for path in FilesystemArtifactSink().emit(projection))
    return RunSimArtifactCompletion(paths)


def complete_runsim_disposition(
    item: CampaignWorkItem[object], execution: CampaignExecution
) -> RunSimDispositionCompletion:
    del item
    value = _value(execution)
    errors = (
        value.errors
        if isinstance(value, RunSimCampaignResult)
        else value.errors
        if isinstance(value, RunSimGeneratorResult)
        else _error_count(value)
    )
    return RunSimDispositionCompletion(
        errors,
        "" if errors == 0 else f"RUNSIM detection errors={errors}",
    )


RUNSIM_ARTIFACT_OBSERVER = CampaignObserverRef(
    name="runsim-artifact",
    kind=ObservationKind.TEST_VECTOR,
    module=__name__,
    function="complete_runsim_artifacts",
)
RUNSIM_DISPOSITION_OBSERVER = CampaignObserverRef(
    name="runsim-disposition",
    kind=ObservationKind.LOG,
    module=__name__,
    function="complete_runsim_disposition",
)
RUNSIM_OBSERVER = RUNSIM_DISPOSITION_OBSERVER


def runsim_completion(
    observations: tuple[tuple[str, object], ...],
) -> RunSimCompletion:
    values = dict(observations)
    disposition = values.get("runsim-disposition")
    artifacts = values.get("runsim-artifact")
    errors = (
        disposition.errors
        if isinstance(disposition, RunSimDispositionCompletion)
        else 0
    )
    paths = (
        artifacts.artifact_paths
        if isinstance(artifacts, RunSimArtifactCompletion)
        else ()
    )
    message = (
        disposition.message
        if isinstance(disposition, RunSimDispositionCompletion)
        else ""
    )
    return RunSimCompletion(errors, paths, message)


def _generator(
    name: str,
    module: str,
    function: str,
    *args: object,
    dependencies: tuple[str, ...] = (),
    rng_start: CampaignRngStart | None = None,
    **kwargs: object,
) -> tuple[str, GeneratorRequest, tuple[str, ...]]:
    return (
        name,
        GeneratorRequest(
            module=module,
            function=function,
            args=tuple(args),
            kwargs=tuple(kwargs.items()),
            rng_start=rng_start,
        ),
        dependencies,
    )


def _generator_requests(
    profile: RunSimProfile,
) -> list[tuple[str, GeneratorRequest, tuple[str, ...]]]:
    values = [
        _generator(
            "generate-generic-template",
            "aerial_lls.sim.runsim.config_template",
            "genCfgTemplate",
        ),
        _generator(
            "generate-dl-template",
            "aerial_lls.sim.runsim.config_template",
            "genCfgTemplate",
            "cfg_template_DL.yaml",
            "DL",
        ),
        _generator(
            "generate-ul-template",
            "aerial_lls.sim.runsim.config_template",
            "genCfgTemplate",
            "cfg_template_UL.yaml",
            "UL",
        ),
    ]
    if profile.run_perf_ss_json:
        values.append(
            _generator(
                "performance-json-configurations",
                "aerial_lls.regression.launch_patterns.genCfgTV_perf_ss_json",
                "genCfgTV_perf_ss_json",
                RUNSIM_CONFIG_ROOT / "performance.xlsm",
                RUNSIM_CONFIG_ROOT / "testcases.json",
                0,
                workers=1,
            )
        )
    if profile.run_perf_ss_bwc:
        from aerial_lls.regression.launch_patterns.genCfgTV_perf_ss_bwc import (
            LLS_F09_BWC_INITIAL_RNG_OFFSET,
        )

        values.append(
            _generator(
                "performance-bwc-configurations",
                "aerial_lls.regression.launch_patterns.genCfgTV_perf_ss_bwc",
                "genCfgTV_perf_ss_bwc",
                RUNSIM_CONFIG_ROOT / "performance-avg.xlsm",
                workers=1,
                rng_start=CampaignRngStart(
                    seed=0,
                    generator="threefry",
                    offset=LLS_F09_BWC_INITIAL_RNG_OFFSET,
                ),
            )
        )
    if profile.perf_bands:
        band_generators = (
            ("pdcch", "genCfgTV_perf_pdcch", profile.perf_bands),
            ("pucch", "genCfgTV_perf_pucch", profile.perf_bands),
            ("prach", "genCfgTV_perf_prach", profile.perf_bands),
            (
                "srs",
                "genCfgTV_perf_srs",
                tuple(value for value in profile.perf_bands if value in {"F09", "F14"}),
            ),
            ("csirs", "genCfgTV_perf_csirs", profile.perf_bands),
            ("ssb", "genCfgTV_perf_ssb", profile.perf_bands),
        )
        values.extend(
            _generator(
                f"performance-{channel}-configurations",
                f"aerial_lls.regression.launch_patterns.{function}",
                function,
                selected,
                workers=1,
            )
            for channel, function, selected in band_generators
            if selected
        )
    if profile.vf_ueg_sheets:
        values.append(
            _generator(
                "vf-ue-group-configurations",
                "aerial_lls.regression.launch_patterns.genCfgTV_perf_ss_vf_ueg",
                "genCfgTV_perf_ss_vf_ueg",
                RUNSIM_CONFIG_ROOT / "performance-avg-fdm.xlsm",
                profile.vf_ueg_sheets,
                0,
                workers=1,
            )
        )
    optional = (
        (
            profile.run_perf_example,
            "performance-example-configurations",
            "aerial_lls.regression.launch_patterns.genCfgTV_perf_ss",
            "genCfgTV_perf_ss",
            (RUNSIM_CONFIG_ROOT / "performance_example.xlsm", [], 1),
            {"workers": 1},
        ),
        (
            profile.run_perf_vf,
            "vf-performance-configurations",
            "aerial_lls.regression.launch_patterns.genCfgTV_perf_ss_vf",
            "genCfgTV_perf_ss_vf",
            (RUNSIM_CONFIG_ROOT / "performance-vf.clean.xlsx", [], 1),
            {"workers": 1},
        ),
        (
            profile.run_ch_est_coeffs,
            "channel-estimation-coefficients",
            "aerial_lls.artifacts.channel_estimation_coefficients",
            "genCuPhyChEstCoeffs",
            (),
            {},
        ),
        (
            profile.run_cuphycp,
            "cuphycp-configurations",
            "aerial_lls.regression.launch_patterns.genCfgTV_cuphycp",
            "genCfgTV_cuphycp",
            ("full",),
            {"workers": 1},
        ),
        (
            profile.run_demo,
            "demo-configurations",
            "aerial_lls.regression.launch_patterns.genCfgTV_demo",
            "genCfgTV_demo",
            (profile.lp_poc2_case_set,),
            {"workers": 1},
        ),
        (
            profile.run_lp_cuphycp,
            "cuphycp-launch-patterns",
            "aerial_lls.regression.launch_patterns.genLP_cuphycp",
            "genLP_cuphycp",
            ("full",),
            {"workers": 1},
        ),
        (
            profile.run_lp_poc2,
            "poc2-launch-patterns",
            "aerial_lls.regression.launch_patterns.genLP_POC2",
            "genLP_POC2",
            (profile.lp_poc2_case_set,),
            {"workers": 1},
        ),
        (
            bool(profile.launch_pattern_cases),
            "general-launch-patterns",
            "aerial_lls.regression.launch_patterns.genLaunchPatternFile",
            "genLaunchPatternFile",
            (profile.launch_pattern_cases,),
            {"workers": 1},
        ),
        (
            profile.run_nvbug,
            "nvbug-harq-configurations",
            "aerial_lls.regression.launch_patterns.genCfgTV_nvbug",
            "genCfgTV_nvbug",
            (profile.lp_poc2_case_set,),
            {},
        ),
    )
    for enabled, name, module, function, args, kwargs in optional:
        if enabled:
            # performance_example.xlsm deliberately republishes a subset of
            # performance.xlsm paths with FAPI capture enabled.  Preserve that
            # producer order explicitly so concurrent campaign scheduling
            # cannot let the earlier FAPI-disabled producer win the overwrite.
            dependencies = (
                ("performance-json-configurations",)
                if name == "performance-example-configurations"
                and profile.run_perf_ss_json
                else ()
            )
            values.append(
                _generator(
                    name,
                    module,
                    function,
                    *args,
                    dependencies=dependencies,
                    **kwargs,
                )
            )
    return values


def build_runsim_campaign_plan(
    level: int,
    *,
    execution_policy: ExecutionPolicy,
    output_root: Path,
) -> CampaignPlan:
    profile = runsim_profile(level)
    observation = ObservationSpec(
        kinds=(ObservationKind.LOG, ObservationKind.TEST_VECTOR),
        # RUNSIM numerical projections use filename-only declarations, while
        # the accepted regression ABI places them in ``GPU_test_input``.
        output_root=output_root / "GPU_test_input",
        host_materialize=True,
        queue_capacity=8,
        destinations_managed_by_consumers=True,
    )
    items: list[CampaignWorkItem[object]] = []
    gpu_generators = frozenset(
        {
            "performance-json-configurations",
            "performance-bwc-configurations",
            "performance-pdcch-configurations",
            "performance-pucch-configurations",
            "performance-prach-configurations",
            "performance-srs-configurations",
            "performance-csirs-configurations",
            "performance-ssb-configurations",
            "vf-ue-group-configurations",
            "performance-example-configurations",
            "vf-performance-configurations",
            "cuphycp-configurations",
            "demo-configurations",
            "nvbug-harq-configurations",
        }
    )

    def add(
        identity: str,
        resolved: object,
        *,
        kind: CampaignKind,
        adapter: object,
        resource: str,
        dependencies: tuple[str, ...] = (),
    ) -> None:
        items.append(
            CampaignWorkItem(
                identity=f"runsim:{identity}",
                stage="runsim",
                channel="runsim",
                kind=kind,
                resolved=resolved,
                execution_policy=execution_policy,
                observation=(
                    observation
                    if kind == CampaignKind.GENTV
                    else replace(observation, kinds=(ObservationKind.LOG,))
                ),
                sweep=None,
                capture=CaptureSpec(artifact_requests=kind == CampaignKind.GENTV),
                acceptance=AcceptanceSpec(metric="errors", threshold=0.0),
                dependencies=tuple(f"runsim:{value}" for value in dependencies),
                affinity_key=f"runsim:{identity}",
                resource_class=resource,
                presentation_index=len(items),
                adapter=adapter,
                observers=(
                    (RUNSIM_DISPOSITION_OBSERVER, RUNSIM_ARTIFACT_OBSERVER)
                    if kind == CampaignKind.GENTV
                    else (RUNSIM_DISPOSITION_OBSERVER,)
                ),
            )
        )

    generators = _generator_requests(profile)
    for name, request, dependencies in generators[:3]:
        add(
            name,
            request,
            kind=CampaignKind.GENERATOR,
            adapter=(
                COMPOSITE_GENERATOR_ADAPTER
                if name in gpu_generators
                else GENERATOR_ADAPTER
            ),
            resource="runsim" if name in gpu_generators else "cpu",
            dependencies=dependencies,
        )
    add(
        "execute-dl-template",
        RunSimRequest(False, Path("cfg_template_DL.yaml"), "template_DL"),
        kind=CampaignKind.GENTV,
        adapter=RUNSIM_ADAPTER,
        resource="runsim",
        dependencies=("generate-dl-template",),
    )
    add(
        "execute-ul-template",
        RunSimRequest(False, Path("cfg_template_UL.yaml"), "template_UL"),
        kind=CampaignKind.GENTV,
        adapter=RUNSIM_ADAPTER,
        resource="runsim",
        dependencies=("generate-ul-template",),
    )
    if profile.run_multi_slot:
        add(
            "execute-multi-slot",
            RunSimRequest(True, RUNSIM_CONFIG_ROOT / "cfg_list.yaml", "cfg_list"),
            kind=CampaignKind.GENTV,
            adapter=RUNSIM_ADAPTER,
            resource="runsim",
        )
    for key in profile.pcap:
        from .runsim_regression import _PCAP_CASES

        _label, config_name, stem = _PCAP_CASES[key]
        add(
            f"pcap-{key}",
            RunSimRequest(
                multi_slot=False,
                configuration=RUNSIM_CONFIG_ROOT / config_name,
                tv_name=stem,
                capture_name=str(RUNSIM_CONFIG_ROOT / f"{stem}.txt"),
            ),
            kind=CampaignKind.GENTV,
            adapter=RUNSIM_ADAPTER,
            resource="runsim",
        )
    for name, request, dependencies in generators[3:]:
        add(
            name,
            request,
            kind=CampaignKind.GENERATOR,
            adapter=(
                COMPOSITE_GENERATOR_ADAPTER
                if name in gpu_generators
                else GENERATOR_ADAPTER
            ),
            resource="runsim" if name in gpu_generators else "cpu",
            dependencies=dependencies,
        )
    return CampaignPlan(f"runsim-level-{level}", tuple(items), FailureMode.COLLECT_ALL)


__all__ = [
    "COMPOSITE_GENERATOR_ADAPTER",
    "GENERATOR_ADAPTER",
    "RUNSIM_ADAPTER",
    "RUNSIM_ARTIFACT_OBSERVER",
    "RUNSIM_DISPOSITION_OBSERVER",
    "RUNSIM_OBSERVER",
    "RunSimArtifactCompletion",
    "RunSimCompletion",
    "RunSimDispositionCompletion",
    "RunSimGeneratorResult",
    "RunSimRequest",
    "build_runsim_campaign_plan",
    "complete_runsim_artifacts",
    "complete_runsim_disposition",
    "execute_runsim_case",
    "execute_runsim_generator",
    "runsim_completion",
]
