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

"""Typed PUSCH performance catalog and SNR-sweep execution."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from typing import Callable

import torch

from aerial_lls.case_policy import (
    PerformanceAcceptancePolicy,
    resolve_pusch_performance_policy,
)
from aerial_lls.catalogs.model import CaseProvenance, CaseStatus
from aerial_lls.pusch import (
    FULL_PERFORMANCE_CASES,
    RUNNABLE_MMIMO_PERFORMANCE_CASES,
    PuschWorkflowSpec,
    mmimo_performance_config,
    performance_case_config,
    performance_case_spec,
    with_pusch_runtime_overrides,
)
from aerial_lls.pusch import (
    PuschPerformanceResult as PuschPerformanceExecutionResult,
)
from aerial_lls.runtime import (
    CallablePerformancePointExecutor,
    ConfigurationOverride,
    ExecutionPolicy,
    PerformanceExecutionPoint,
    PerformanceSweepContract,
    PerformanceSweepRunner,
    PerformanceSweepStrategy,
    PlanSignature,
)
from aerial_lls.runtime import (
    PerformanceSweepPoint as RuntimePerformanceSweepPoint,
)
from aerial_lls.sim import SimulationSession
from aerial_lls.sim.errors import UnsupportedConfigurationError
from aerial_lls.sim.topology.mapping import scenario_from_pusch_configs

PERFORMANCE_SOURCE_BLOB = "39bd7c390519da4938f571a1bf00e2302cf9e730"
PERFORMANCE_CATALOG_SHA256 = (
    "78ce7b9c3a16a5ab223767c7de61d77db340e027562a8deb25bf0d113b06e07d"
)


SESSION_PERFORMANCE_SWEEP_CONTRACT = PerformanceSweepContract(
    strategy=PerformanceSweepStrategy.SESSION,
    plan_lifetime="signature",
    mutable_state_reset="retain the case-affine session across ordered SNR points",
    rng_lifetime="sweep",
    entity_binding="PUSCH UE allocation(s) and one PHY-DU receiver session",
    telemetry="SimulationSession and PuschWorkflowDriver telemetry",
    result_projection="PuschPerformancePoint",
)


MMIMO_PERFORMANCE_SWEEP_CONTRACT = PerformanceSweepContract(
    strategy=PerformanceSweepStrategy.DIRECT_PLAN,
    plan_lifetime="point",
    mutable_state_reset="reconstruct the mMIMO SRS/BFW/PUSCH plan per SNR point",
    rng_lifetime="point",
    entity_binding="multi-UE PUSCH, SRS producers, BFW state, and one PHY-DU",
    telemetry="PuschMmimoPerformancePlan telemetry",
    result_projection="PuschPerformancePoint",
)


@dataclass(frozen=True, slots=True)
class PuschPerformancePoint:
    case_id: int
    snr_offset_db: float
    snr_db: float
    accepted: PuschPerformanceExecutionResult
    per_user_transport_blocks: torch.Tensor | None = None
    per_user_transport_block_errors: torch.Tensor | None = None

    @property
    def tber(self) -> torch.Tensor:
        return self.accepted.tber

    @property
    def cber(self) -> torch.Tensor:
        return self.accepted.cber

    @property
    def csi1_ber(self) -> torch.Tensor:
        return self.accepted.csi1_ber

    @property
    def csi2_ber(self) -> torch.Tensor:
        return self.accepted.csi2_ber

    @property
    def channel_estimation_nmse_db(self) -> torch.Tensor:
        return self.accepted.channel_estimation_nmse_db

    @property
    def cfo_error_hz(self) -> torch.Tensor:
        return self.accepted.cfo_error_hz

    @property
    def timing_error_microseconds(self) -> torch.Tensor:
        return self.accepted.timing_error_microseconds

    @property
    def sinr_measurement_db(self) -> torch.Tensor:
        return self.accepted.sinr_measurement_db

    @property
    def post_eq_sinr_measurement_db(self) -> torch.Tensor:
        return self.accepted.post_eq_sinr_measurement_db

    @property
    def dmrs_evm_post_eq_sinr_db(self) -> torch.Tensor:
        return self.accepted.dmrs_evm_post_eq_sinr_db

    @property
    def data_evm_post_eq_sinr_db(self) -> torch.Tensor:
        return self.accepted.data_evm_post_eq_sinr_db

    @property
    def sinr_error_db(self) -> torch.Tensor:
        return self.accepted.sinr_error_db

    @property
    def post_eq_sinr_error_db(self) -> torch.Tensor:
        return self.accepted.post_eq_sinr_error_db

    @property
    def code_blocks(self) -> torch.Tensor:
        return self.accepted.code_blocks

    @property
    def code_block_errors(self) -> torch.Tensor:
        return self.accepted.code_block_errors

    @property
    def transport_blocks(self) -> torch.Tensor:
        return self.accepted.transport_blocks

    @property
    def transport_block_errors(self) -> torch.Tensor:
        return self.accepted.transport_block_errors

    @property
    def iq_samples(self) -> tuple[torch.Tensor, ...]:
        """Device-resident received IQ for each executed slot."""

        return tuple(slot.raw_receive_samples for slot in self.accepted.slots)

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="pusch")


@dataclass(frozen=True, slots=True)
class PuschPerformanceResult:
    case: PuschPerformanceCase
    frames: int
    points: tuple[PuschPerformancePoint, ...]

    @property
    def bler_curve(self) -> tuple[torch.Tensor, ...]:
        return tuple(point.tber for point in self.points)

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_snr_sweep

        return analyze_snr_sweep(self.points, channel="pusch")

    def snr_margin(self, target_rate: float):
        """Materialize the LLS SNR-margin report boundary."""

        from aerial_lls.regression.performance_snr_margin import (
            margin_result,
            validate_margin_request,
        )

        offsets = [point.snr_offset_db for point in self.points]
        target = validate_margin_request(float(target_rate), offsets)
        assert target is not None
        metric = self.case.acceptance.metric
        rates = [
            float(
                (
                    point.csi1_ber
                    if metric == "CSI1 BER"
                    else point.csi2_ber
                    if metric == "CSI2 BER"
                    else point.tber
                ).item()
            )
            for point in self.points
        ]
        return margin_result(
            case=self.case.case_id,
            metric=metric,
            required_rate=target,
            required_snr=self.case.spec.required_snr_db,
            offsets=offsets,
            rates=rates,
        )


@dataclass(frozen=True)
class PuschPerformanceCase:
    case_id: int

    def __post_init__(self) -> None:
        if self.case_id not in set(FULL_PERFORMANCE_CASES):
            raise ValueError(
                f"PUSCH performance case {self.case_id} is not in the catalog"
            )

    @cached_property
    def spec(self):
        return performance_case_spec(self.case_id)

    @cached_property
    def acceptance(self) -> PerformanceAcceptancePolicy:
        return resolve_pusch_performance_policy(self.case_id)

    @cached_property
    def scenario(self) -> object:
        if self.spec.mode == 7:
            return mmimo_performance_config(self.case_id)
        config = performance_case_config(self.case_id)
        return scenario_from_pusch_configs((config,))

    @property
    def provenance(self) -> CaseProvenance:
        return CaseProvenance(
            source_model="LLS",
            source_revision=PERFORMANCE_SOURCE_BLOB,
            catalog_sha256=PERFORMANCE_CATALOG_SHA256,
            builder="PuschPerformanceConfigBuilder",
        )

    @property
    def status(self) -> CaseStatus:
        if self.spec.mode is None:
            return CaseStatus(
                "blocked",
                reason="source row is not selected by the donor performance mode table",
            )
        if self.spec.mode == 7:
            if self.case_id in RUNNABLE_MMIMO_PERFORMANCE_CASES:
                return CaseStatus("accepted")
            return CaseStatus(
                "blocked",
                reason="mMIMO execution is not enabled for this source row",
            )
        return CaseStatus("accepted")

    @cached_property
    def resolved_test_case(self):
        from .cases import PUSCH_PERFORMANCE_FAMILY

        return PUSCH_PERFORMANCE_FAMILY.resolve(self.case_id)

    def performance_point(self, *, frames: int = 1, snr_offset_db: float = 0.0):
        return PerformanceExecutionPoint(
            self.resolved_test_case,
            f"frames={frames}:snr={snr_offset_db}",
            (
                ConfigurationOverride(
                    "workload.frames", int(frames), "performance-request"
                ),
                ConfigurationOverride(
                    "workload.snr_offset_db",
                    float(snr_offset_db),
                    "performance-request",
                ),
            ),
        )

    def _validate_config_overrides(
        self,
        channel_estimator: int | None,
        srs_channel_estimator: int | None,
        mcs_index: int | None,
    ) -> None:
        """Preserve one bounded stage of the existing calculation."""
        if channel_estimator not in (None, 1, 2, 4):
            raise ValueError(
                "PUSCH channel estimator must be MMSE (1), RKHS (2), or DFT (4)"
            )
        if srs_channel_estimator is not None:
            if self.spec.mode != 7:
                raise ValueError("SRS estimator override requires mMIMO PUSCH")
            if srs_channel_estimator not in (0, 1, 2):
                raise ValueError("SRS estimator must be MMSE (0), RKHS (1), or DFT (2)")
        if mcs_index is not None:
            if self.spec.mode != 7:
                raise ValueError("MCS override requires mMIMO PUSCH")
            if not 0 <= mcs_index <= 27:
                raise ValueError("MCS index must be in [0, 27]")

    def config(
        self,
        *,
        frame_count: int = 1,
        snr_offset_db: float = 0.0,
        resource_blocks: int | None = None,
        allocation_resource_blocks: int | None = None,
        seed: int | None = None,
        legacy_slot_channel: bool = False,
        channel_estimator: int | None = None,
        srs_channel_estimator: int | None = None,
        mcs_index: int | None = None,
    ):
        """Resolve this case with optional runtime and estimator overrides.

        Args:
            frame_count: Frames to simulate.
            snr_offset_db: Offset from the authored SNR in dB.
            resource_blocks: Optional PRB override for non-Mode-7 cases.
            allocation_resource_blocks: PUSCH allocation width; retain the carrier grid and BWP.
            seed: Optional random seed override.
            legacy_slot_channel: Use the legacy per-slot channel realization.
            channel_estimator: ``1`` for MMSE, ``2`` for RKHS, or ``4`` for
                DFT PUSCH estimation. Mode 7 accepts DFT only.
            srs_channel_estimator: ``0`` for MMSE, ``1`` for RKHS, or ``2`` for DFT SRS
                estimation in Mode 7 mMIMO only.
            mcs_index: Optional table-2 MCS override for Mode 7 mMIMO.

        Returns:
            A resolved single-UE or mMIMO performance configuration.

        Raises:
            ValueError: If the estimator choice is invalid for this mode.

        Examples:
            ``PuschPerformanceCase(7911).config(channel_estimator=2)``
        """
        self._validate_config_overrides(
            channel_estimator, srs_channel_estimator, mcs_index
        )
        if self.spec.mode == 7:
            if allocation_resource_blocks is not None:
                raise ValueError("allocation_resource_blocks requires non-Mode-7 PUSCH")
            if channel_estimator is not None and channel_estimator != 4:
                raise ValueError(
                    "channel-estimator override is not supported for mMIMO"
                )
            config = mmimo_performance_config(
                self.case_id,
                frame_count=frame_count,
                snr_offset_db=snr_offset_db,
                mcs_table=1 if mcs_index is not None else None,
                mcs_index=mcs_index,
            )
            if channel_estimator == 4:
                config = replace(
                    config,
                    pusch=tuple(
                        replace(
                            value, receiver=replace(value.receiver, channel_estimator=4)
                        )
                        for value in config.pusch
                    ),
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
            if seed is None:
                return config
            pusch = tuple(
                with_pusch_runtime_overrides(value, seed=seed) for value in config.pusch
            )
            srs = replace(
                config.srs,
                rng_seed=seed,
                channels=tuple(
                    replace(value, rng_seed=seed) for value in config.srs.channels
                ),
            )
            return replace(config, pusch=pusch, srs=srs)
        config = with_pusch_runtime_overrides(
            performance_case_config(
                self.case_id,
                frame_count=frame_count,
                snr_offset_db=snr_offset_db,
                resource_blocks=resource_blocks,
                allocation_resource_blocks=allocation_resource_blocks,
                legacy_slot_channel=legacy_slot_channel,
            ),
            seed=seed,
        )
        if channel_estimator is not None:
            config = replace(
                config,
                receiver=replace(config.receiver, channel_estimator=channel_estimator),
            )
        return config

    def run(
        self,
        *,
        frames: int = 1,
        snr_offsets_db: tuple[float, ...] | list[float] = (0.0,),
        policy: ExecutionPolicy | None = None,
        device: str = "cuda:0",
        session_factory: Callable[..., object] = SimulationSession,
        plan_observer: Callable[[object], None] | None = None,
        resource_blocks: int | None = None,
        allocation_resource_blocks: int | None = None,
        seed: int | None = None,
        legacy_slot_channel: bool = False,
        channel_estimator: int | None = None,
        srs_channel_estimator: int | None = None,
        mcs_index: int | None = None,
    ) -> PuschPerformanceResult:
        """Run every requested PUSCH performance SNR point.

        Args:
            frames: Frames per SNR point.
            snr_offsets_db: Offsets from the authored SNR in dB.
            policy: Optional execution policy.
            device: Device used when no policy is supplied.
            session_factory: Session constructor for execution.
            plan_observer: Optional callback receiving the prepared plan.
            resource_blocks: Optional PRB override for non-Mode-7 cases.
            allocation_resource_blocks: PUSCH allocation width; retain the carrier grid and BWP.
            seed: Optional random seed override.
            legacy_slot_channel: Use the legacy per-slot channel realization.
            channel_estimator: ``1`` for MMSE, ``2`` for RKHS, or ``4`` for
                DFT PUSCH estimation. Mode 7 accepts DFT only.
            srs_channel_estimator: ``0`` for MMSE, ``1`` for RKHS, or ``2`` for DFT SRS
                estimation in Mode 7 mMIMO only.
            mcs_index: Optional table-2 MCS override for Mode 7 mMIMO.

        Returns:
            Performance results for the requested SNR points.

        Raises:
            ValueError: If SNR points or estimator overrides are invalid.
            UnsupportedConfigurationError: If this case is not runnable.

        Examples:
            ``PuschPerformanceCase(7911).run(frames=2, channel_estimator=2)``
        """
        if not self.status.runnable:
            dependencies = ", ".join(self.status.dependencies)
            raise UnsupportedConfigurationError(
                f"TC{self.case_id} requires accepted {dependencies} state"
            )
        offsets = tuple(float(value) for value in snr_offsets_db)
        if not offsets:
            raise ValueError("performance execution requires at least one SNR point")
        selected = policy or ExecutionPolicy(
            device=device,
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        )
        torch.set_num_threads(selected.torch_threads)
        configs = tuple(
            self.config(
                frame_count=frames,
                snr_offset_db=offset,
                resource_blocks=resource_blocks,
                allocation_resource_blocks=allocation_resource_blocks,
                seed=seed,
                legacy_slot_channel=legacy_slot_channel,
                channel_estimator=channel_estimator,
                srs_channel_estimator=srs_channel_estimator,
                mcs_index=mcs_index,
            )
            for offset in offsets
        )

        def project_point(
            value,
            accepted,
            *,
            per_user_transport_blocks=None,
            per_user_transport_block_errors=None,
        ) -> PuschPerformancePoint:
            offset, config = value
            return PuschPerformancePoint(
                case_id=self.case_id,
                snr_offset_db=offset,
                snr_db=float(
                    config.pusch[0].channel.snr_db
                    if self.spec.mode == 7
                    else config.channel.snr_db
                ),
                accepted=accepted,
                per_user_transport_blocks=per_user_transport_blocks,
                per_user_transport_block_errors=per_user_transport_block_errors,
            )

        if self.spec.mode == 7:
            from aerial_lls.sim.slots.pusch_mmimo import PuschMmimoPerformancePlan

            bootstrap_session = session_factory(selected)
            bootstrap_session.close()
            work = tuple(
                RuntimePerformanceSweepPoint(
                    identity=f"pusch-mmimo-{self.case_id}-snr-{index}",
                    signature=f"pusch-mmimo-point-{self.case_id}-{index}",
                    value=(offset, config),
                )
                for index, (offset, config) in enumerate(
                    zip(offsets, configs, strict=True)
                )
            )

            def executor_factory(point):
                _offset, config = point.value
                plan = PuschMmimoPerformancePlan(config, selected)

                def execute(value):
                    execution = plan.run()
                    projected = project_point(
                        value,
                        execution.metrics,
                        per_user_transport_blocks=(execution.per_user_transport_blocks),
                        per_user_transport_block_errors=(
                            execution.per_user_transport_block_errors
                        ),
                    )
                    if plan_observer is not None:
                        plan_observer(plan)
                    return projected

                return CallablePerformancePointExecutor(
                    execute,
                    close_state=plan.close,
                )

            points = PerformanceSweepRunner(MMIMO_PERFORMANCE_SWEEP_CONTRACT).run(
                work, executor_factory
            )
        else:
            signature = PlanSignature.create(
                "pusch.performance.session",
                {
                    "case_id": self.case_id,
                    "frames": int(frames),
                    "seed": seed,
                },
                selected,
            ).cache_key
            work = tuple(
                RuntimePerformanceSweepPoint(
                    identity=f"pusch-{self.case_id}-snr-{index}",
                    signature=signature,
                    value=(offset, config),
                )
                for index, (offset, config) in enumerate(
                    zip(offsets, configs, strict=True)
                )
            )

            def executor_factory(point):
                session = session_factory(selected)
                prepare = getattr(session, "prepare_channel", None)
                return CallablePerformancePointExecutor(
                    lambda value: project_point(
                        value,
                        session.run_pusch(
                            PuschWorkflowSpec.performance(value[1])
                        ).accepted,
                    ),
                    close_state=session.close,
                    prepare_state=(
                        lambda: (
                            prepare(
                                "pusch",
                                PuschWorkflowSpec.performance(point.value[1]),
                                preflight=False,
                            )
                            if callable(prepare)
                            else lambda: None
                        )
                    ),
                )

            points = PerformanceSweepRunner(SESSION_PERFORMANCE_SWEEP_CONTRACT).run(
                work, executor_factory
            )
        return PuschPerformanceResult(self, int(frames), tuple(points))


@lru_cache(maxsize=None)
def pusch_performance_case(case_id: int) -> PuschPerformanceCase:
    return PuschPerformanceCase(int(case_id))


def pusch_performance_cases() -> tuple[PuschPerformanceCase, ...]:
    return tuple(pusch_performance_case(case_id) for case_id in FULL_PERFORMANCE_CASES)


__all__ = [
    "MMIMO_PERFORMANCE_SWEEP_CONTRACT",
    "PuschPerformanceCase",
    "PuschPerformancePoint",
    "PuschPerformanceResult",
    "SESSION_PERFORMANCE_SWEEP_CONTRACT",
    "pusch_performance_case",
    "pusch_performance_cases",
]
