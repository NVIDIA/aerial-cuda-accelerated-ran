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

"""Typed PUSCH GenTV catalog backed by real-time CFG resolution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Callable, Literal

import torch

from aerial_lls.catalogs.model import CaseProvenance, CaseStatus
from aerial_lls.pusch import (
    PuschCaseConfig,
    PuschWorkflowSpec,
    with_pusch_runtime_overrides,
)
from aerial_lls.pusch.config_catalog import DISABLED_CASES
from aerial_lls.pusch.gentv_catalog import (
    CATALOG_SHA256,
    SOURCE_BLOB,
    completed_gentv_case_ids,
    gentv_manifest,
)
from aerial_lls.pusch.gentv_registry import (
    DFT_GENTV_CASE_IDS,
    dft_gentv_manifest,
    registered_gentv_case_ids,
)
from aerial_lls.runtime import (
    ArtifactInventory,
    ExecutionPolicy,
    ResolvedGentvConfiguration,
    ResolvedTestCase,
)
from aerial_lls.sim import SimulationSession
from aerial_lls.sim.topology.mapping import scenario_from_pusch_configs

COMPLIANCE_BYPASS_CASES = frozenset(
    {
        *range(7251, 7258),
        *range(7324, 7327),
        *range(7354, 7358),
        7710,
        7711,
        7713,
        7895,
        7897,
        7898,
        7899,
        7910,
    }
)
DETECTION_BYPASS_CASES = frozenset(
    {
        7417,
        *range(7324, 7327),
        7348,
        7349,
        *range(7354, 7358),
        7531,
        7532,
        7625,
        7710,
        7711,
        7713,
        7895,
        7898,
        7899,
        7910,
        *range(7950, 7954),
        7956,
        *range(7958, 7961),
        7962,
        7963,
    }
)
HARQ_TRANSMISSIONS = {
    7324: 4,
    7325: 2,
    7354: 2,
    7355: 2,
    7356: 2,
    7357: 2,
    7710: 4,
    7711: 4,
    7895: 4,
    7898: 7,
    7910: 4,
}
HARQ_TV_WIDTH = {
    7324: 4,
    7325: 2,
    7354: 2,
    7355: 2,
    7356: 2,
    7357: 2,
    7710: 4,
    7711: 4,
    7895: 4,
    7898: 4,
    7910: 4,
}
HARQ_PROCESS_IDS = {
    7324: 1,
    7325: 2,
    7354: 1,
    7355: 1,
    7356: 1,
    7357: 1,
    7710: 1,
    7711: 1,
    7895: 1,
    7898: 1,
    7910: 1,
}
HARQ_SCHEDULE_OVERRIDES: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
MULTI_UE_HARQ_TRANSMISSIONS = {7326: 2, 7899: 4}
MULTI_UE_HARQ_TV_WIDTH = {7326: 2, 7899: 4}
HARQ_PROCESS_INCREMENT_CASES = frozenset({7899})
MULTI_UE_PERSISTENT_TRANSMISSIONS = {7897: (4, 15.0)}


@dataclass(frozen=True, slots=True)
class PuschGentvCasePolicy:
    workflow_kind: Literal["single", "multi_ue", "harq", "multi_ue_harq", "persistent"]
    compliance_bypass: bool = False
    detection_bypass: bool = False
    transmissions: int = 1
    tv_width: int = 1
    harq_process_id: int = 0
    increment_harq_process_on_success: bool = False
    persistent_snr_decrement_db: float = 0.0
    redundancy_versions: tuple[int, ...] = ()
    new_data_indicators: tuple[int, ...] = ()
    adaptive_overrides: tuple[tuple[int, int, int, int, int] | None, ...] = ()
    forced_schedule: bool = False


def _resolve_case_policy(case_id: int, config_count: int) -> PuschGentvCasePolicy:
    common = dict(
        compliance_bypass=case_id in COMPLIANCE_BYPASS_CASES,
        detection_bypass=case_id in DETECTION_BYPASS_CASES,
    )
    if case_id in MULTI_UE_PERSISTENT_TRANSMISSIONS:
        slots, decrement = MULTI_UE_PERSISTENT_TRANSMISSIONS[case_id]
        return PuschGentvCasePolicy(
            "persistent",
            transmissions=slots,
            tv_width=slots,
            persistent_snr_decrement_db=decrement,
            **common,
        )
    if case_id in MULTI_UE_HARQ_TRANSMISSIONS:
        return PuschGentvCasePolicy(
            "multi_ue_harq",
            transmissions=MULTI_UE_HARQ_TRANSMISSIONS[case_id],
            tv_width=MULTI_UE_HARQ_TV_WIDTH[case_id],
            increment_harq_process_on_success=(case_id in HARQ_PROCESS_INCREMENT_CASES),
            **common,
        )
    if case_id in HARQ_TRANSMISSIONS:
        transmissions = HARQ_TRANSMISSIONS[case_id]
        default_rvs = ((0, 2, 3, 1) * ((transmissions + 3) // 4))[:transmissions]
        default_ndis = (1,) + (0,) * (transmissions - 1)
        rvs, ndis = HARQ_SCHEDULE_OVERRIDES.get(case_id, (default_rvs, default_ndis))
        adaptive = {
            7356: (None, (29, 2, 6, 1200, 34)),
            7357: (None, (31, 6, 10, 9480, 800)),
            7910: (
                None,
                (31, 6, 105, 9480, 27141),
                (31, 6, 270, 9480, 27141),
                (31, 6, 50, 9480, 27141),
            ),
        }
        return PuschGentvCasePolicy(
            "harq",
            transmissions=transmissions,
            tv_width=HARQ_TV_WIDTH[case_id],
            harq_process_id=HARQ_PROCESS_IDS[case_id],
            redundancy_versions=rvs,
            new_data_indicators=ndis,
            adaptive_overrides=adaptive.get(case_id, ()),
            forced_schedule=case_id in HARQ_SCHEDULE_OVERRIDES,
            **common,
        )
    return PuschGentvCasePolicy("multi_ue" if config_count > 1 else "single", **common)


def _case_configs(manifest: dict[str, Any]) -> tuple[PuschCaseConfig, ...]:
    configuration = manifest["configuration"]
    if not isinstance(configuration, dict):
        raise TypeError("PUSCH manifest configuration must be mutable")
    pusch_all = configuration.get("pusch_all")
    if not isinstance(pusch_all, list) or len(pusch_all) <= 1:
        return (PuschCaseConfig.from_semantic_manifest(manifest),)
    channel_all = configuration.get("channel_all", [])
    if not isinstance(channel_all, list):
        raise TypeError("PUSCH manifest channel list must be a list")
    if len(channel_all) not in {0, 1, len(pusch_all)}:
        raise ValueError("PUSCH channel count must be one or match the PDU count")
    configs = []
    for index, pusch in enumerate(pusch_all):
        if not isinstance(pusch, dict):
            raise TypeError("PUSCH manifest PDU list must contain mappings")
        value = deepcopy(manifest)
        resolved = value["configuration"]
        assert isinstance(resolved, dict)
        resolved["pusch"] = deepcopy(pusch)
        if channel_all:
            resolved["channel"] = deepcopy(
                channel_all[0] if len(channel_all) == 1 else channel_all[index]
            )
        configs.append(PuschCaseConfig.from_semantic_manifest(value))
    return tuple(configs)


def _harq_transmission_configs(
    manifest: dict[str, Any],
    redundancy_versions: tuple[int, ...],
    overrides: tuple[tuple[int, int, int, int, int] | None, ...],
) -> tuple[PuschCaseConfig, ...]:
    if not overrides:
        return ()
    configs = []
    for rv, override in zip(redundancy_versions, overrides, strict=True):
        value = deepcopy(manifest)
        configuration = value["configuration"]
        assert isinstance(configuration, dict)
        pusch = configuration["pusch"]
        assert isinstance(pusch, dict)
        pusch["rvIndex"] = rv
        if override is not None:
            mcs, qam, rb_size, target_code_rate, tb_size = override
            pusch.update(
                {
                    "mcsIndex": mcs,
                    "qamModOrder": qam,
                    "rbSize": rb_size,
                    "targetCodeRate": target_code_rate,
                    "TBSize": tb_size,
                }
            )
        configs.append(PuschCaseConfig.from_semantic_manifest(value))
    return tuple(configs)


@dataclass(frozen=True, slots=True)
class PuschGentvExecution:
    case: PuschGentvCase
    accepted: object
    detected: bool
    configs: tuple[PuschCaseConfig, ...]
    workflow: PuschWorkflowSpec

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self.accepted, channel="pusch")


@dataclass(frozen=True)
class PuschGentvCase:
    case_id: int

    def __post_init__(self) -> None:
        if self.case_id not in registered_gentv_case_ids():
            raise ValueError(f"PUSCH GenTV case {self.case_id} is not in the catalog")

    @cached_property
    def manifest(self) -> dict[str, Any]:
        if self.case_id in DFT_GENTV_CASE_IDS:
            return dft_gentv_manifest(self.case_id)
        return gentv_manifest(self.case_id)

    @cached_property
    def configs(self) -> tuple[PuschCaseConfig, ...]:
        return _case_configs(self.manifest)

    @cached_property
    def scenario(self) -> object:
        return scenario_from_pusch_configs(self.configs)

    @cached_property
    def policy(self) -> PuschGentvCasePolicy:
        return _resolve_case_policy(self.case_id, len(self.configs))

    @cached_property
    def workflow(self) -> PuschWorkflowSpec:
        return self.workflow_for(self.configs)

    def runtime_configs(
        self,
        *,
        snr_db: float | None = None,
        seed: int | None = None,
    ) -> tuple[PuschCaseConfig, ...]:
        """Resolve immutable run-scoped link/RNG overrides."""

        return tuple(
            with_pusch_runtime_overrides(config, snr_db=snr_db, seed=seed)
            for config in self.configs
        )

    def scenario_with(
        self,
        *,
        snr_db: float | None = None,
        seed: int | None = None,
    ) -> object:
        return scenario_from_pusch_configs(
            self.runtime_configs(snr_db=snr_db, seed=seed)
        )

    def workflow_for(self, configs: tuple[PuschCaseConfig, ...]) -> PuschWorkflowSpec:
        case_policy = self.policy
        if case_policy.workflow_kind == "persistent":
            return PuschWorkflowSpec.persistent(
                configs,
                slots=case_policy.transmissions,
                snr_decrement_db=case_policy.persistent_snr_decrement_db,
            )
        if case_policy.workflow_kind == "multi_ue_harq":
            return PuschWorkflowSpec.multi_ue_harq(
                configs,
                transmissions=case_policy.transmissions,
                increment_harq_process_on_success=case_policy.increment_harq_process_on_success,
            )
        if case_policy.workflow_kind == "harq":
            rvs = case_policy.redundancy_versions
            ndis = case_policy.new_data_indicators
            transmission_configs = _harq_transmission_configs(
                self.manifest, rvs, case_policy.adaptive_overrides
            )
            if transmission_configs:
                runtime_channel = configs[0].channel
                transmission_configs = tuple(
                    with_pusch_runtime_overrides(
                        value,
                        snr_db=runtime_channel.snr_db,
                        seed=runtime_channel.rng_seed,
                    )
                    for value in transmission_configs
                )
            return PuschWorkflowSpec.harq(
                configs[0],
                redundancy_versions=rvs,
                new_data_indicators=ndis,
                transmission_configs=transmission_configs,
                forced_schedule=case_policy.forced_schedule,
            )
        if case_policy.workflow_kind == "multi_ue":
            return PuschWorkflowSpec.multi_ue(configs)
        return PuschWorkflowSpec.single(configs[0])

    @property
    def provenance(self) -> CaseProvenance:
        return CaseProvenance(
            source_model="LLS",
            source_revision=SOURCE_BLOB,
            catalog_sha256=CATALOG_SHA256,
            builder="PuschConfigBuilder",
        )

    @cached_property
    def resolved_configuration(
        self,
    ) -> ResolvedGentvConfiguration[tuple[PuschCaseConfig, ...]]:
        resolved = self.resolved_test_case
        return ResolvedGentvConfiguration(resolved.value, resolved.provenance)

    @cached_property
    def resolved_test_case(self) -> ResolvedTestCase[tuple[PuschCaseConfig, ...]]:
        from .cases import PUSCH_DFT_TEST_FAMILY, PUSCH_TEST_FAMILY

        family = (
            PUSCH_DFT_TEST_FAMILY
            if self.case_id in DFT_GENTV_CASE_IDS
            else PUSCH_TEST_FAMILY
        )
        return family.resolve(self.case_id)

    def artifact_inventory(
        self,
        output_root: Path | str,
    ) -> ArtifactInventory:
        from .artifacts import pusch_artifact_inventory

        return pusch_artifact_inventory(self, output_root)

    @property
    def status(self) -> CaseStatus:
        if self.case_id in DISABLED_CASES:
            return CaseStatus("disabled", reason="disabled by the PUSCH GenTV policy")
        if self.case_id in DFT_GENTV_CASE_IDS:
            return CaseStatus("accepted")
        if self.case_id not in set(completed_gentv_case_ids()):
            return CaseStatus("blocked", reason="migration acceptance gates are open")
        return CaseStatus("accepted")

    def run(
        self,
        *,
        policy: ExecutionPolicy | None = None,
        device: str = "cuda:0",
        session_factory: Callable[..., object] = SimulationSession,
        snr_db: float | None = None,
        seed: int | None = None,
    ) -> PuschGentvExecution:
        selected = policy or ExecutionPolicy(
            device=device,
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        )
        torch.set_num_threads(selected.torch_threads)
        configs = self.runtime_configs(snr_db=snr_db, seed=seed)
        workflow = self.workflow_for(configs)
        ue_count = max(config.ue_index for config in configs) + 1
        session = session_factory(selected, ue_count=ue_count)
        try:
            request = configs[0] if workflow.kind == "single" else workflow
            accepted = session.run_pusch(request).accepted
        finally:
            session.close()
        if self.policy.detection_bypass or workflow.kind in {"harq", "multi_ue_harq"}:
            detected = True
        elif workflow.kind == "persistent":
            final = accepted.slots[-1]
            detected = all(
                not bool(user.receiver.transport_block_error.item())
                for user in final.users
            )
        elif workflow.kind == "multi_ue":
            detected = all(
                not bool(user.receiver.transport_block_error.item())
                for user in accepted.users
            )
        else:
            detected = not bool(accepted.receiver.transport_block_error.item())
        return PuschGentvExecution(
            case=self,
            accepted=accepted,
            detected=detected,
            configs=configs,
            workflow=workflow,
        )

    def emit_tv(
        self,
        execution: PuschGentvExecution,
        output_root: Path | str,
    ):
        if execution.case.case_id != self.case_id:
            raise ValueError("PUSCH execution belongs to a different test case")
        if execution.configs != self.configs:
            raise ValueError(
                "run-scoped SNR/seed overrides are analysis inputs, not "
                "catalog GenTV authoring; emit from an authored CFG row instead"
            )
        from .artifacts import emit_pusch_gentv

        return emit_pusch_gentv(execution, output_root)

    def check_compliance(self, execution: PuschGentvExecution):
        if execution.case.case_id != self.case_id:
            raise ValueError("PUSCH execution belongs to a different test case")
        if self.policy.compliance_bypass:
            return None
        from aerial_lls.compliance import check_pusch, check_pusch_multi

        if execution.workflow.kind in {"multi_ue", "multi_ue_harq", "persistent"}:
            accepted = execution.accepted
            if execution.workflow.kind in {"multi_ue_harq", "persistent"}:
                accepted = accepted.slots[-1]
            return check_pusch_multi(execution.configs, accepted)
        accepted = execution.accepted
        if execution.workflow.kind == "harq":
            accepted = accepted.slots[-1]
        return check_pusch(execution.configs[0], accepted)


@lru_cache(maxsize=None)
def pusch_gentv_case(case_id: int) -> PuschGentvCase:
    return PuschGentvCase(int(case_id))


def pusch_gentv_cases() -> tuple[PuschGentvCase, ...]:
    return tuple(pusch_gentv_case(case_id) for case_id in registered_gentv_case_ids())


__all__ = [
    "COMPLIANCE_BYPASS_CASES",
    "DETECTION_BYPASS_CASES",
    "HARQ_PROCESS_IDS",
    "HARQ_TRANSMISSIONS",
    "HARQ_TV_WIDTH",
    "MULTI_UE_HARQ_TV_WIDTH",
    "PuschGentvCase",
    "PuschGentvCasePolicy",
    "PuschGentvExecution",
    "pusch_gentv_case",
    "pusch_gentv_cases",
]
