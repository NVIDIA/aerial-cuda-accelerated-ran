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

"""Minimal Phase-1 SimulationSession ownership tests."""

from __future__ import annotations

import gc
import json
import weakref
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.pusch import (
    PuschCaseConfig,
    PuschHarqResult,
    PuschPerformanceRuntimeState,
    PuschWorkflowSpec,
)
from aerial_lls.runtime import (
    EntityIds,
    ExecutionPolicy,
    ExecutionSignature,
    PlanSignature,
    PreparedPlan,
    WorkflowMetadata,
)
from aerial_lls.sim import (
    ChannelEstimateState,
    Phase1Topology,
    SessionLifecycle,
    SharedStateUpdate,
    SimulationSession,
    SlotCommitCandidate,
)
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def _config() -> PuschCaseConfig:
    return PuschCaseConfig.from_semantic_manifest(
        json.loads(
            (
                ROOT / "tests/fixtures/tc7201/tc7201_lls_semantic_manifest.json"
            ).read_text()
        )
    )


def _runsim_workflow(seed: int):
    from aerial_lls.interop.matlab.structure import struct
    from aerial_lls.sim.configuration.initSysPar import initSysPar
    from aerial_lls.sim.runsim.configuration import resolve_runsim_configuration
    from aerial_lls.sim.runsim.executor import RunSimWorkflow

    system = initSysPar(
        struct(
            dl=0,
            ul=1,
            ssb=0,
            pdcch=0,
            pdsch=0,
            csirs=0,
            prach=0,
            pucch=0,
            pusch=1,
            srs=0,
            bfw=0,
        )
    )
    system.SimCtrl.seed = seed
    resolved = resolve_runsim_configuration(system, source="fixture")
    return RunSimWorkflow(
        resolved,
        resolved.signature_sha256,
        ue_count=resolved.ue_count,
        simulator=lambda value: value,
    ).logical_slots()[0]


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_seal_rejects_evicted_required_signature_cleanly(device: str) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.sim.runsim.executor import RunSimWorkflowDriver

    first, second = _runsim_workflow(0), _runsim_workflow(1)
    with SimulationSession(
        ExecutionPolicy(device=device),
        max_plan_entries=1,
        topology=first.configuration.topology,
        channel_drivers=(RunSimWorkflowDriver(),),
        rng_shadow_validation=False,
    ) as session:
        session.prepare_channel("runsim", first, preflight=False)
        session.prepare_channel("runsim", second, preflight=False)
        before = session.device_runtime.telemetry.snapshot().counters.get(
            "preparation_count", 0
        )
        with pytest.raises(ValueError, match="evict|missing|capacity"):
            session.seal()
        assert not session.sealed and not session.device_runtime.resources.sealed
        assert (
            session.device_runtime.telemetry.snapshot().counters.get(
                "preparation_count", 0
            )
            == before
        )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_seal_preserves_complete_resident_workload_and_reset(device: str) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.sim.runsim.executor import RunSimWorkflowDriver

    first, second = _runsim_workflow(0), _runsim_workflow(1)
    with SimulationSession(
        ExecutionPolicy(device=device),
        max_plan_entries=2,
        topology=first.configuration.topology,
        channel_drivers=(RunSimWorkflowDriver(),),
        rng_shadow_validation=False,
    ) as session:
        session.prepare_channel("runsim", first, preflight=False)
        session.prepare_channel("runsim", second, preflight=False)
        session.seal()
        for workflow in (first, second, first):
            session.run_channel("runsim", workflow)
        assert session.clock.absolute_slot == 3
        assert len(session.device_runtime.plan_cache) == 2
        session.reset(clear_plans=True)
        assert len(session.device_runtime.plan_cache) == 0
        session.prepare_channel("runsim", first, preflight=False)
        session.seal()
        session.run_channel("runsim", first)
        assert session.clock.absolute_slot == 1


def test_seal_budget_failure_preserves_required_plans() -> None:
    _CachedFakeAdapter.accepted = None
    first = _config()
    second = replace(first, coding=replace(first.coding, redundancy_version=2))
    with SimulationSession(
        ExecutionPolicy(),
        max_plan_entries=2,
        workflow_adapter_factory=_CachedFakeAdapter,
        rng_shadow_validation=False,
    ) as session:
        session.prepare_channel("pusch", first, preflight=False)
        session.prepare_channel("pusch", second, preflight=False)
        # Both cold plans reserve one int64 each during seal. Each eight-byte
        # buffer fits, while their combined sixteen bytes exceed this budget.
        session.device_runtime.resources.max_bytes = 12
        with pytest.raises(MemoryError, match="budget"):
            session.seal()
        assert not session.sealed and not session.device_runtime.resources.sealed
        assert len(session.device_runtime.plan_cache) == 2
        assert all(
            record.pin_count == 0 for record in session.device_runtime.resources.records
        )


class _FakeAdapter:
    requests = []
    restores = []
    accepted = None
    plan_state = "committed-plan-state"

    def __init__(self, runtime, spec: PuschWorkflowSpec, *, stage_hook=None) -> None:
        self.signature = PlanSignature.create(f"fake-{spec.kind}", spec, runtime.policy)
        self.stage_hook = stage_hook
        self.plan = SimpleNamespace(
            snapshot_runtime_state=lambda: self.plan_state,
            restore_runtime_state=lambda snapshot: self.restores.append(snapshot),
        )

    def prepare(self, request=None):
        self.requests.append(request)
        return SimpleNamespace(plan=self.plan, request=request)

    @classmethod
    def apply(cls, _prepared):
        return cls.accepted or SimpleNamespace(
            rng_final_offset=torch.zeros((), dtype=torch.int64)
        )

    def assemble(self, _prepared, accepted):
        if self.stage_hook is not None:
            for stage in (
                "stage.ue_phy",
                "stage.radio_link",
                "stage.phy_ru",
                "stage.fronthaul",
                "stage.phy_du",
            ):
                self.stage_hook(stage)
        return SimpleNamespace(signature=self.signature, accepted=accepted)


class _LifecyclePlan(PreparedPlan):
    def _prepare(self):
        self.workspace.reserve("state", (1,), dtype=torch.int64)

    def _run(self, inputs):
        return inputs


class _CachedFakeAdapter(_FakeAdapter):
    def __init__(self, runtime, spec, *, stage_hook=None):
        super().__init__(runtime, spec, stage_hook=stage_hook)
        self.plan = runtime.plan_cache.resolve(
            self.signature,
            lambda context, telemetry: _LifecyclePlan(
                runtime.policy,
                context=context,
                telemetry=telemetry,
            ),
        )


class _FalseyPlan(_LifecyclePlan):
    def __bool__(self):
        return False


class _ConstantPlan(_LifecyclePlan):
    def _prepare(self):
        from aerial_lls.runtime.device_constants import device_tuple

        if getattr(self, "_discover_during_prepare", False):
            for value in (17, 18):
                device_tuple((value,), torch.int64, str(self.context.device))
        else:
            super()._prepare()

    def _run(self, inputs):
        from aerial_lls.runtime.device_constants import device_tuple

        return device_tuple((17,), torch.int64, str(self.context.device))


def test_seal_accepts_falsey_resident_plan() -> None:
    with SimulationSession(ExecutionPolicy()) as session:
        signature = PlanSignature.create("falsey", {}, session.policy)
        plan = session.device_runtime.plan_cache.resolve(
            signature,
            lambda context, telemetry: _FalseyPlan(
                session.policy,
                context=context,
                telemetry=telemetry,
            ),
        )
        session._remember_prepared_plan(signature, plan)
        session.seal()
        assert session.sealed and plan.sealed


def test_cache_admission_cannot_cross_seal_validation() -> None:
    entered, resume, sealing_started = Event(), Event(), Event()
    with SimulationSession(ExecutionPolicy(), max_plan_entries=1) as session:
        cache = session.device_runtime.plan_cache
        signature = PlanSignature.create("first", {}, session.policy)
        first = cache.resolve(
            signature,
            lambda context, telemetry: _LifecyclePlan(
                session.policy,
                context=context,
                telemetry=telemetry,
            ),
        )
        session._remember_prepared_plan(signature, first)
        unknown = PlanSignature.create("second", {}, session.policy)

        def factory(context, telemetry):
            entered.set()
            assert resume.wait(5)
            return _LifecyclePlan(session.policy, context=context, telemetry=telemetry)

        def seal():
            sealing_started.set()
            session.seal()

        with ThreadPoolExecutor(max_workers=2) as workers:
            admission = workers.submit(cache.resolve, unknown, factory)
            assert entered.wait(5)
            sealing = workers.submit(seal)
            assert sealing_started.wait(5)
            try:
                # Validation must wait while the earlier admission is in flight.
                with pytest.raises(TimeoutError):
                    sealing.result(timeout=0.1)
            finally:
                resume.set()
            admission.result(timeout=5)
            with pytest.raises(ValueError, match="evict|missing"):
                sealing.result(timeout=5)
        assert not session.sealed and not session.device_runtime.resources.sealed


@pytest.mark.parametrize("deferred", [False, True])
def test_seal_preserves_discovered_dependencies_or_rejects_budget(
    deferred: bool,
) -> None:
    with SimulationSession(ExecutionPolicy()) as session:
        signature = PlanSignature.create("constants", {}, session.policy)
        plan = session.device_runtime.plan_cache.resolve(
            signature,
            lambda context, telemetry: _ConstantPlan(
                session.policy,
                context=context,
                telemetry=telemetry,
            ),
        )
        session._remember_prepared_plan(signature, plan)
        if deferred:
            plan._discover_during_prepare = True
        else:
            plan.preflight(lambda: plan.run(None))
        session.device_runtime.resources.max_bytes = 8
        with pytest.raises(MemoryError, match="budget"):
            session.seal()
        assert not session.sealed and not session.device_runtime.resources.sealed
        assert all(
            record.pin_count == 0 for record in session.device_runtime.resources.records
        )
        session.device_runtime.resources.max_bytes = 1024
        session.seal()
        assert plan.run(None).tolist() == [17]


@pytest.mark.parametrize("eviction", ["entry", "invalidation", "resource"])
def test_native_plan_eviction_releases_session_reference(eviction: str) -> None:
    with SimulationSession(
        ExecutionPolicy(),
        max_plan_entries=1,
        workflow_adapter_factory=_CachedFakeAdapter,
        rng_shadow_validation=False,
    ) as session:
        first = _config()
        signature = session.prepare_channel("pusch", first, preflight=False)
        cache = session.device_runtime.plan_cache
        plan = cache.resolve(
            signature, lambda *_: pytest.fail("resident plan recreated")
        )
        plan.prepare()
        reference = weakref.ref(plan)
        del plan
        if eviction == "entry":
            second = replace(first, coding=replace(first.coding, redundancy_version=2))
            session.prepare_channel("pusch", second, preflight=False)
        elif eviction == "invalidation":
            cache.invalidate_cache_keys((signature.cache_key,))
        else:
            session.device_runtime.resources.max_bytes = 8
            session.device_runtime.resources.admit(8, family="fixture")
        gc.collect()
        assert reference() is None


def test_sealed_cache_rejects_unknown_plan_before_factory_or_eviction() -> None:
    with SimulationSession(
        ExecutionPolicy(),
        max_plan_entries=1,
        workflow_adapter_factory=_CachedFakeAdapter,
        rng_shadow_validation=False,
    ) as session:
        signature = session.prepare_channel("pusch", _config(), preflight=False)
        session.seal()
        cache = session.device_runtime.plan_cache
        before = session.device_runtime.resources.records
        unknown = PlanSignature.create("unknown", {"shape": 1}, session.policy)
        with pytest.raises(RuntimeError, match="sealed"):
            cache.resolve(unknown, lambda *_: pytest.fail("unknown factory called"))
        assert cache.signatures == (signature,)
        assert session.device_runtime.resources.records == before


@pytest.mark.parametrize("admission", ["own", "estimate", "execution"])
def test_sealed_resource_admission_preserves_declared_plan(admission: str) -> None:
    with SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_CachedFakeAdapter,
        rng_shadow_validation=False,
    ) as session:
        signature = session.prepare_channel("pusch", _config(), preflight=False)
        session.seal()
        resources = session.device_runtime.resources
        resources.max_bytes = 8
        before = resources.records
        with pytest.raises(RuntimeError, match="sealed"):
            if admission == "own":
                resources.own(
                    "extra",
                    torch.ones(1, dtype=torch.int64),
                    kind="fixture",
                    family="fixture",
                )
            elif admission == "estimate":
                resources.admit(8, family="fixture")
            else:
                session.device_runtime.execution_plan_cache.resolve(
                    ExecutionSignature.create(signature, device="cpu"),
                    lambda: pytest.fail("unknown execution factory called"),
                )
        assert resources.records == before
        assert session.device_runtime.plan_cache.signatures == (signature,)


def test_sealed_resource_growth_cannot_evict_another_declared_plan() -> None:
    with SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_CachedFakeAdapter,
        rng_shadow_validation=False,
    ) as session:
        first = _config()
        second = replace(first, coding=replace(first.coding, redundancy_version=2))
        signature = session.prepare_channel("pusch", first, preflight=False)
        session.prepare_channel("pusch", second, preflight=False)
        session.seal()
        resources = session.device_runtime.resources
        resources.max_bytes = resources.total_bytes
        before = resources.records
        key = f"plan:{signature.cache_key}"
        prior = next(record.byte_count for record in before if record.key == key)
        with pytest.raises(MemoryError, match="budget"):
            resources.update(key, byte_count=prior + 8)
        assert resources.records == before
        assert len(session.device_runtime.plan_cache) == 2


def test_sealed_configuration_switch_retains_declared_signatures() -> None:
    _CachedFakeAdapter.accepted = None
    first = _config()
    second = replace(first, coding=replace(first.coding, redundancy_version=2))
    with SimulationSession(
        ExecutionPolicy(),
        max_plan_entries=2,
        workflow_adapter_factory=_CachedFakeAdapter,
        rng_shadow_validation=False,
    ) as session:
        session.prepare_channel("pusch", first, preflight=False)
        session.prepare_channel("pusch", second, preflight=False)
        session.seal()
        for configuration in (first, second, first):
            session.run_pusch(configuration)
        assert session.clock.absolute_slot == 3
        assert len(session.device_runtime.plan_cache) == 2


class _GenericAdapter:
    def __init__(self, runtime, stage_hook=None) -> None:
        self.signature = PlanSignature.create(
            "fake-prach", {"format": 0}, runtime.policy
        )
        self.request = None
        self.plan = SimpleNamespace(
            snapshot_runtime_state=lambda: None,
            restore_runtime_state=lambda _snapshot: None,
        )
        self.stage_hook = stage_hook

    def prepare(self, request=None):
        self.request = request
        return SimpleNamespace(plan=self.plan)

    @staticmethod
    def apply(_prepared):
        return SimpleNamespace(rng_final_offset=torch.zeros((), dtype=torch.int64))

    def assemble(self, _prepared, accepted):
        if self.stage_hook is not None:
            self.stage_hook("stage.prach_detector")
        return SimpleNamespace(signature=self.signature, accepted=accepted)


class _GenericPrachDriver:
    channel = "prach"

    def __init__(self) -> None:
        self.adapter = None

    @staticmethod
    def initial_state():
        return 0

    @staticmethod
    def reset_state(committed):
        return int(committed) + 1

    @staticmethod
    def state_version(state):
        return int(state)

    @staticmethod
    def metadata(workflow):
        return WorkflowMetadata(
            channel="prach",
            kind="detection",
            logical_slot_count=1,
            numerology=1,
            ue_indices=(0,),
            case_ids=(int(workflow),),
        )

    def create_adapter(self, runtime, workflow, *, stage_hook=None):
        del workflow
        self.adapter = _GenericAdapter(runtime, stage_hook)
        return self.adapter

    @staticmethod
    def create_request(workflow, payload, entities_for_ue):
        return SimpleNamespace(
            case_id=int(workflow),
            payload=payload,
            entities=entities_for_ue(0),
        )

    @staticmethod
    def final_rng_offset(accepted):
        return accepted.rng_final_offset

    @staticmethod
    def candidate_state(committed, workflow, accepted, signature, plan_state):
        del workflow, accepted, signature, plan_state
        return int(committed) + 1

    @staticmethod
    def shared_state_update(workflow, accepted, plan_state, entities):
        del accepted, plan_state
        entity = entities[0]
        return SharedStateUpdate(
            channel_estimates=(
                ChannelEstimateState(
                    estimate_id=f"estimate-{workflow}",
                    ue_id=entity.ue_id,
                    cell_id=entity.cell_id,
                    source_channel="prach",
                    source_state_version=1,
                    value=torch.ones(1),
                ),
            )
        )


def test_session_owns_topology_clock_runtime_and_stable_result_records() -> None:
    _FakeAdapter.requests = []
    _FakeAdapter.accepted = None
    _FakeAdapter.plan_state = "committed-plan-state"
    session = SimulationSession(
        ExecutionPolicy(),
        topology=Phase1Topology.with_ues(2),
        workflow_adapter_factory=_FakeAdapter,
        rng_shadow_validation=False,
    )
    config = _config()
    first = session.run_pusch(config)
    second = session.run_pusch(PuschWorkflowSpec.single(config))
    assert first.signature == second.signature
    assert session.clock.absolute_slot == 2
    assert session.clock.slots_per_frame == 20
    assert len(session.results.records) == 2
    assert session.results.records[0].start_absolute_slot == 0
    assert session.results.records[1].end_absolute_slot == 2
    assert _FakeAdapter.requests[0].entities.ue_id == "ue-0"
    assert session.device_runtime.context is session.device_runtime.plan_cache.context

    session.reset()
    assert session.clock.absolute_slot == 0
    assert session.results.records == ()
    session.close()
    assert session.closed
    with pytest.raises(RuntimeError, match="closed"):
        session.run_pusch(config)


def test_channel_neutral_driver_uses_common_transaction_and_history() -> None:
    driver = _GenericPrachDriver()
    session = SimulationSession(
        ExecutionPolicy(),
        channel_drivers=(driver,),
        rng_shadow_validation=False,
    )
    execution = session.run_channel("prach", 8401)
    assert execution.signature.workflow == "fake-prach"
    assert session.registered_channels == ("pusch", "prach")
    assert session.channel_state("prach") == 1
    assert session.state_versions.channel_version("prach") == 1
    assert session.results.records[-1].channel == "prach"
    assert session.results.records[-1].workflow == "detection"
    assert session.results.records[-1].case_ids == (8401,)
    assert session.clock.absolute_slot == 1
    assert driver.adapter.request.entities == EntityIds()
    counters = session.device_runtime.telemetry.snapshot().counters
    assert counters["simulation_session_run_count.prach"] == 1
    assert session.shared_state.version == 1
    assert session.shared_state.radio_link("link-ue-0-cell-0-ru-0").version == 1
    ru_state = session.shared_state.radio_unit("ru-0")
    assert ru_state.noise_version == 1
    assert ru_state.rng_offset == session.rng_state.offset
    assert session.shared_state.channel_estimates[0].estimate_id == "estimate-8401"


def test_session_rejects_ue_outside_topology_before_execution() -> None:
    config = _config()
    invalid = PuschWorkflowSpec.multi_ue((config, replace(config, ue_index=1)))
    session = SimulationSession(
        ExecutionPolicy(),
        ue_count=1,
        workflow_adapter_factory=_FakeAdapter,
        rng_shadow_validation=False,
    )
    with pytest.raises(ValueError, match="outside the session topology"):
        session.run_pusch(invalid)
    assert session.clock.absolute_slot == 0
    assert session.results.records == ()


@pytest.mark.parametrize(
    "failure_point",
    [
        "transaction.after_prepare",
        "transaction.after_apply",
        "transaction.after_rng_validation",
        "transaction.after_shared_state",
        "stage.ue_phy",
        "stage.radio_link",
        "stage.phy_ru",
        "stage.fronthaul",
        "stage.phy_du",
        "transaction.after_assemble",
        "transaction.before_commit",
    ],
)
def test_failure_injection_aborts_every_candidate_state(
    failure_point: str,
) -> None:
    _FakeAdapter.restores = []
    _FakeAdapter.accepted = None
    _FakeAdapter.plan_state = "committed-plan-state"

    def inject(point: str) -> None:
        if point == failure_point:
            raise RuntimeError(f"injected at {point}")

    session = SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_FakeAdapter,
        failure_injector=inject,
        rng_shadow_validation=False,
    )
    before = session.state_versions
    with pytest.raises(RuntimeError, match="injected"):
        session.run_pusch(_config())
    assert session.state_versions == before
    assert session.clock.absolute_slot == 0
    assert session.results.records == ()
    assert session.pusch_state.version == 0
    assert session.rng_state.version == 0
    assert session.shared_state.version == 0
    assert _FakeAdapter.restores == ["committed-plan-state"]
    assert (
        session.device_runtime.telemetry.snapshot().counters[
            "slot_transaction_abort_count"
        ]
        == 1
    )


def test_successful_commit_publishes_owned_harq_and_fading_candidates() -> None:
    config = _config()
    llrs = torch.arange(8, dtype=torch.float64)
    receiver = SimpleNamespace(
        trace={"derate_matched_llrs": llrs},
        equalizer=SimpleNamespace(
            fo_compensation_buffer_output=torch.ones(1, dtype=torch.complex128)
        ),
    )
    slot = SimpleNamespace(
        receiver=receiver,
        rng_final_offset=torch.tensor(8, dtype=torch.int64),
    )
    _FakeAdapter.accepted = PuschHarqResult(
        slots=(slot,),
        redundancy_versions=(0,),
        new_data_indicators=(1,),
        rng_final_offset=slot.rng_final_offset,
        configs=(config,),
    )
    _FakeAdapter.plan_state = "committed-plan-state"
    session = SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_FakeAdapter,
        rng_shadow_validation=False,
    )
    session.run_pusch(
        PuschWorkflowSpec.harq(
            config,
            redundancy_versions=(0,),
            new_data_indicators=(1,),
        )
    )
    assert session.pusch_state.version == 1
    committed = session.pusch_state.harq_buffers[0]
    assert torch.equal(committed.values, llrs)
    assert committed.values.data_ptr() != llrs.data_ptr()

    _FakeAdapter.accepted = SimpleNamespace(
        rng_final_offset=torch.tensor(0, dtype=torch.int64)
    )
    fading = torch.arange(4, dtype=torch.float64)
    _FakeAdapter.plan_state = PuschPerformanceRuntimeState(fading, None, None)
    session.run_pusch(PuschWorkflowSpec.performance(config))
    assert len(session.pusch_state.fading) == 1
    assert torch.equal(
        session.pusch_state.fading[0].runtime_state.cdl_filter_state,
        fading,
    )
    shared_fading = session.shared_state.radio_link(
        "link-ue-0-cell-0-ru-0"
    ).fading_state
    assert isinstance(shared_fading, PuschPerformanceRuntimeState)
    assert torch.equal(shared_fading.cdl_filter_state, fading)


def test_entity_candidate_failure_leaves_one_committed_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Entity derivation is exception-capable but operates only on a clone."""

    _FakeAdapter.restores = []
    _FakeAdapter.accepted = None
    _FakeAdapter.plan_state = "committed-plan-state"
    session = SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_FakeAdapter,
        rng_shadow_validation=False,
    )
    committed_root = session.state_root
    committed_entities = repr(session.entities.snapshot_committed_state())

    def reject(*_args: object, **_kwargs: object) -> object:
        raise ValueError("injected entity candidate rejection")

    monkeypatch.setattr(session._drivers["pusch"], "candidate_entity_state", reject)
    with pytest.raises(ValueError, match="entity candidate rejection"):
        session.run_pusch(_config())
    assert session.state_root is committed_root
    assert repr(session.entities.snapshot_committed_state()) == committed_entities
    assert session.clock.absolute_slot == 0
    assert session.results.records == ()
    assert session.rng_state.version == 0
    assert _FakeAdapter.restores == ["committed-plan-state"]


def test_atomic_root_generation_conflict_fails_closed() -> None:
    session = SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_FakeAdapter,
        rng_shadow_validation=False,
    )
    committed = session.state_root
    stale = replace(committed, generation=committed.generation + 1)
    candidate = SlotCommitCandidate(
        expected_generation=committed.generation - 1,
        root=stale,
        execution=None,
    )
    with pytest.raises(RuntimeError, match="generation conflict"):
        session._publish_candidate(candidate)
    assert session.state_root is committed


def test_successful_slot_publishes_all_correlated_versions_once() -> None:
    _FakeAdapter.accepted = None
    session = SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_FakeAdapter,
        rng_shadow_validation=False,
    )
    before = session.state_root
    session.run_pusch(_config())
    after = session.state_root
    assert after.generation == before.generation + 1
    assert after.clock.absolute_slot == before.clock.absolute_slot + 1
    assert after.result_version == before.result_version + 1
    assert after.rng_state.version == before.rng_state.version + 1
    assert (
        after.entity_state.shared_state.version
        == before.entity_state.shared_state.version + 1
    )
    assert after.entity_state.version == before.entity_state.version + 1


def test_prepare_seal_lifecycle_accepts_only_prepared_signatures() -> None:
    session = SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_FakeAdapter,
        rng_shadow_validation=False,
    )
    signature = session.prepare_channel("pusch", _config())
    assert session.lifecycle is SessionLifecycle.PREPARED
    assert signature.cache_key in session._prepared_signature_keys
    session.seal()
    assert session.sealed
    session.run_pusch(_config())
    assert session.lifecycle is SessionLifecycle.RUNNING

    with pytest.raises(RuntimeError, match="sealed session"):
        session.run_pusch(PuschWorkflowSpec.performance(_config()))
    session.reset(clear_plans=True)
    assert not session.sealed
    assert session.lifecycle is SessionLifecycle.RESET


class _TransactionPlan(PreparedPlan):
    def _prepare(self):
        self.workspace.reserve("state", (1,), dtype=torch.int64)

    def _run(self, value):
        return value

    def close(self):
        self._close_calls = getattr(self, "_close_calls", 0) + 1
        super().close()


class _CachedAdapter(_FakeAdapter):
    def __init__(self, runtime, spec, *, stage_hook=None):
        super().__init__(runtime, spec, stage_hook=stage_hook)
        self.plan = runtime.plan_cache.resolve(
            self.signature,
            lambda context, telemetry: _TransactionPlan(
                runtime.policy,
                context=context,
                telemetry=telemetry,
            ),
        )

    def prepare(self, request=None):
        self.plan.prepare()
        return super().prepare(request)


@pytest.mark.parametrize("prior_slot", [False, True])
@pytest.mark.parametrize(
    "failure_point",
    [
        "transaction.after_prepare",
        "stage.phy_du",
        "transaction.before_commit",
    ],
)
def test_failed_slot_preserves_scheduler_configuration(
    prior_slot: bool,
    failure_point: str,
) -> None:
    failing = False

    def inject(point):
        if failing and point == failure_point:
            raise RuntimeError("candidate rejected")

    _CachedAdapter.accepted = None
    with SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_CachedAdapter,
        failure_injector=inject,
        rng_shadow_validation=False,
    ) as session:
        first = _config()
        if prior_slot:
            session.run_pusch(first)
        scheduler = session.entities.dus[0].mac.scheduler
        lifecycle = scheduler.configuration_lifecycle
        bundle = None if lifecycle is None else lifecycle.bundle
        pending = scheduler.last_configuration_decision
        plan_keys = dict(session._fapi_plan_keys)
        root = session.state_root
        changed = replace(first, coding=replace(first.coding, redundancy_version=2))
        failing = True
        with pytest.raises(RuntimeError, match="candidate rejected"):
            session.run_pusch(changed)
        assert session.state_root is root
        assert scheduler.configuration_lifecycle is lifecycle
        if lifecycle is not None:
            assert lifecycle.bundle is bundle
        assert scheduler.last_configuration_decision is pending
        assert session._fapi_plan_keys == plan_keys
        failing = False
        session.run_pusch(first)
        assert session.clock.absolute_slot == int(prior_slot) + 1


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_failed_reconfiguration_keeps_prior_native_plan_usable(
    capacity: int, device: str
) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    failing = False

    def inject(point):
        if failing and point == "transaction.after_prepare":
            raise RuntimeError("candidate rejected")

    _CachedAdapter.accepted = None
    with SimulationSession(
        ExecutionPolicy(device=device),
        max_plan_entries=capacity,
        workflow_adapter_factory=_CachedAdapter,
        failure_injector=inject,
        rng_shadow_validation=False,
    ) as session:
        first = _config()
        execution = session.run_pusch(first)
        cache = session.device_runtime.plan_cache
        plan = cache.resolve(
            execution.signature, lambda *_: pytest.fail("prior plan missing")
        )
        pointer = plan.workspace.tensor("state").data_ptr()
        changed = replace(first, coding=replace(first.coding, redundancy_version=2))
        failing = True
        with pytest.raises(RuntimeError, match="candidate rejected"):
            session.run_pusch(changed)
        assert execution.signature in cache.signatures
        assert plan.prepared
        assert plan.workspace.tensor("state").data_ptr() == pointer
        failing = False
        session.run_pusch(first)
        assert plan.workspace.tensor("state").data_ptr() == pointer


def test_accepted_reconfiguration_retires_old_plan_once_at_capacity_one() -> None:
    _CachedAdapter.accepted = None
    with SimulationSession(
        ExecutionPolicy(),
        max_plan_entries=1,
        workflow_adapter_factory=_CachedAdapter,
        rng_shadow_validation=False,
    ) as session:
        first = _config()
        initial = session.run_pusch(first)
        cache = session.device_runtime.plan_cache
        old = cache.resolve(
            initial.signature, lambda *_: pytest.fail("prior plan missing")
        )
        changed = replace(first, coding=replace(first.coding, redundancy_version=2))
        accepted = session.run_pusch(changed)
        assert cache.signatures == (accepted.signature,)
        assert not old.prepared
        assert old._close_calls == 1
        assert all(
            record.key != f"plan:{initial.signature.cache_key}"
            for record in session.device_runtime.resources.records
        )
        session.close()
        assert old._close_calls == 1


@pytest.mark.parametrize(
    "reject,rollback", [(False, True), (True, True), (False, False)]
)
def test_reconfiguration_preserves_external_pin_and_retires_after_release(
    reject: bool,
    rollback: bool,
) -> None:
    failing = False

    def inject(point):
        if failing and point == "transaction.before_commit":
            raise RuntimeError("candidate rejected")

    _CachedAdapter.accepted = None
    with SimulationSession(
        ExecutionPolicy(),
        max_plan_entries=1 if rollback else 2,
        workflow_adapter_factory=_CachedAdapter,
        failure_injector=inject,
        rng_shadow_validation=False,
    ) as session:
        first = _config()
        initial = session.run_pusch(first)
        cache = session.device_runtime.plan_cache
        old = cache.resolve(
            initial.signature, lambda *_: pytest.fail("prior plan missing")
        )
        key = old._runtime_resource_key
        resources = session.device_runtime.resources
        resources.acquire(key)
        try:
            changed = replace(first, coding=replace(first.coding, redundancy_version=2))
            failing = reject
            if reject:
                with pytest.raises(RuntimeError, match="candidate rejected"):
                    session.run_pusch(changed)
                assert session.clock.absolute_slot == 1
                assert initial.signature in cache.signatures
            else:
                session.run_channel("pusch", changed, rollback_on_failure=rollback)
                assert session.clock.absolute_slot == 2
                assert initial.signature not in cache.signatures
            assert old.prepared
            assert getattr(old, "_close_calls", 0) == 0
        finally:
            resources.release(key)
        if reject:
            assert old.prepared
            assert key in {record.key for record in resources.records}
        else:
            assert not old.prepared and old._close_calls == 1
            assert all(record.key != key for record in resources.records)
        session.close()
        assert old._close_calls == 1


def test_native_cache_reset_closes_multiple_plans_once() -> None:
    _CachedAdapter.accepted = None
    with SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_CachedAdapter,
        rng_shadow_validation=False,
    ) as session:
        plans = []
        for case_id in (7201, 7202):
            execution = session.run_pusch(replace(_config(), case_id=case_id))
            plans.append(
                session.device_runtime.plan_cache.resolve(
                    execution.signature,
                    lambda *_: pytest.fail("resident plan missing"),
                )
            )
        session.reset(clear_plans=True)
        assert len(session.device_runtime.plan_cache) == 0
        assert all(plan._close_calls == 1 for plan in plans)
        session.close()
        assert all(plan._close_calls == 1 for plan in plans)


def test_scheduler_candidate_rejects_stale_publication() -> None:
    _FakeAdapter.accepted = None
    with SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_FakeAdapter,
        rng_shadow_validation=False,
    ) as session:
        session.run_pusch(_config())
        scheduler = session.entities.dus[0].mac.scheduler
        candidate = scheduler._candidate()
        changed = replace(
            _config(), coding=replace(_config().coding, redundancy_version=2)
        )
        session.run_pusch(changed)
        bundle = scheduler.configuration_lifecycle.bundle
        with pytest.raises(ValueError, match="stale"):
            scheduler._publish_candidate(candidate)
        assert scheduler.configuration_lifecycle.bundle is bundle


def test_invalid_entity_publication_rejects_before_scheduler_and_root_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _CachedAdapter.accepted = None
    with SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_CachedAdapter,
        rng_shadow_validation=False,
    ) as session:
        first = _config()
        session.run_pusch(first)
        root = session.state_root
        scheduler = session.entities.dus[0].mac.scheduler
        bundle = scheduler.configuration_lifecycle.bundle
        driver = session._drivers["pusch"]
        derive = driver.candidate_entity_state

        def invalid(*args):
            snapshot = derive(*args)
            return replace(
                snapshot,
                component_states=(
                    *snapshot.component_states,
                    ("phy-du", "unknown-du", ()),
                ),
            )

        monkeypatch.setattr(driver, "candidate_entity_state", invalid)
        changed = replace(first, coding=replace(first.coding, redundancy_version=2))
        with pytest.raises(KeyError, match="unknown-du"):
            session.run_pusch(changed)
        assert session.state_root is root
        assert scheduler.configuration_lifecycle.bundle is bundle


@pytest.mark.parametrize("rollback", [True, False])
def test_executor_rejects_stale_scheduler_before_rng_commit(rollback: bool) -> None:
    armed = False

    def inject(point):
        if armed and point == "transaction.before_commit":
            session.entities.dus[0].mac.scheduler.consume_configuration_decision()

    _CachedAdapter.accepted = None
    with SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_CachedAdapter,
        failure_injector=inject,
        rng_shadow_validation=False,
    ) as session:
        first = _config()
        session.run_pusch(first)
        root = session.state_root
        bundle = session.entities.dus[0].mac.scheduler.configuration_lifecycle.bundle
        armed = True
        changed = replace(first, coding=replace(first.coding, redundancy_version=2))
        with pytest.raises(ValueError, match="stale scheduler"):
            session.run_channel("pusch", changed, rollback_on_failure=rollback)
        assert session.state_root is root
        assert (
            session.entities.dus[0].mac.scheduler.configuration_lifecycle.bundle
            is bundle
        )
        assert session.closed is (not rollback)


def test_executor_rejects_root_changed_since_slot_started() -> None:
    armed = False
    competing_root = None

    def inject(point):
        nonlocal competing_root
        if armed and point == "transaction.before_commit":
            current = session.state_root
            competing_root = replace(current, generation=current.generation + 1)
            session._publish_candidate(
                SlotCommitCandidate(
                    expected_generation=current.generation,
                    root=competing_root,
                    execution=None,
                )
            )

    _CachedAdapter.accepted = None
    with SimulationSession(
        ExecutionPolicy(),
        workflow_adapter_factory=_CachedAdapter,
        failure_injector=inject,
        rng_shadow_validation=False,
    ) as session:
        first = _config()
        session.run_pusch(first)
        bundle = session.entities.dus[0].mac.scheduler.configuration_lifecycle.bundle
        armed = True
        changed = replace(first, coding=replace(first.coding, redundancy_version=2))
        with pytest.raises(RuntimeError, match="generation conflict"):
            session.run_pusch(changed)
        assert session.state_root is competing_root
        assert (
            session.entities.dus[0].mac.scheduler.configuration_lifecycle.bundle
            is bundle
        )


def test_real_pusch_reconfiguration_retry_matches_clean_session() -> None:
    failing = False

    def inject(point):
        if failing and point == "transaction.before_commit":
            raise RuntimeError("candidate rejected")

    policy = ExecutionPolicy(noise_backend="threefry")
    first = _config()
    changed = replace(first, coding=replace(first.coding, redundancy_version=2))
    with SimulationSession(policy, failure_injector=inject) as session:
        session.run_pusch(first)
        scheduler = session.entities.dus[0].mac.scheduler
        bundle = scheduler.configuration_lifecycle.bundle
        failing = True
        with pytest.raises(RuntimeError, match="candidate rejected"):
            session.run_pusch(changed)
        assert scheduler.configuration_lifecycle.bundle is bundle
        failing = False
        retry = session.run_pusch(changed).accepted
        with SimulationSession(policy) as clean:
            clean.run_pusch(first)
            expected = clean.run_pusch(changed).accepted
            assert session.clock == clean.clock
            assert scheduler.configuration_lifecycle.bundle.generation == (
                clean.entities.dus[
                    0
                ].mac.scheduler.configuration_lifecycle.bundle.generation
            )
            for actual, reference in (
                (retry.raw_receive_grid, expected.raw_receive_grid),
                (retry.receiver.equalized_symbols, expected.receiver.equalized_symbols),
                (
                    retry.receiver.decoded_transport_block,
                    expected.receiver.decoded_transport_block,
                ),
                (
                    retry.receiver.transport_block_error,
                    expected.receiver.transport_block_error,
                ),
                (retry.rng_final_offset, expected.rng_final_offset),
            ):
                torch.testing.assert_close(
                    actual, reference, rtol=0, atol=0, equal_nan=True
                )
            assert retry.receiver.trace.keys() == expected.receiver.trace.keys()
            for name in retry.receiver.trace:
                torch.testing.assert_close(
                    retry.receiver.trace[name],
                    expected.receiver.trace[name],
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )


def test_configuration_ids_are_owned_independently_by_each_du() -> None:
    from aerial_lls.sim import resolve_scenario
    from aerial_lls.sim.control.fapi import UeGrant
    from tests.integration.sim.test_phase2_topology import _two_site_spec

    class DomainAdapter(_GenericAdapter):
        def __init__(self, runtime, workflow, stage_hook=None):
            super().__init__(runtime, stage_hook)
            self.signature = PlanSignature.create(
                "fake-prach", workflow, runtime.policy
            )
            self.plan = runtime.plan_cache.resolve(
                self.signature,
                lambda context, telemetry: _TransactionPlan(
                    runtime.policy,
                    context=context,
                    telemetry=telemetry,
                ),
            )

        def prepare(self, request=None):
            self.plan.prepare()
            return super().prepare(request)

    class DomainDriver(_GenericPrachDriver):
        @staticmethod
        def metadata(workflow):
            return WorkflowMetadata("prach", "detection", 1, 1, (workflow[0],), (8401,))

        def create_adapter(self, runtime, workflow, *, stage_hook=None):
            return DomainAdapter(runtime, workflow, stage_hook)

        @staticmethod
        def create_request(workflow, payload, resolver):
            return SimpleNamespace(entities=resolver(workflow[0]), payload=payload)

        @staticmethod
        def create_slot_control(workflow, payload, resolver, *, scheduler=None):
            return scheduler.schedule(
                1,
                lambda _: UeGrant(
                    "allocation",
                    "prach",
                    workflow,
                    resolver(workflow[0]),
                    configuration_id="same-id",
                ),
            )

        @staticmethod
        def shared_state_update(*_args):
            return SharedStateUpdate()

    failing = False

    def inject(point):
        if failing and point == "transaction.after_prepare":
            raise RuntimeError("candidate rejected")

    with SimulationSession(
        ExecutionPolicy(),
        topology=resolve_scenario(_two_site_spec()),
        max_plan_entries=2,
        channel_drivers=(DomainDriver(),),
        failure_injector=inject,
        rng_shadow_validation=False,
    ) as session:
        first = session.run_channel("prach", (0, 0))
        old = session.device_runtime.plan_cache.resolve(
            first.signature,
            lambda *_: pytest.fail("prior plan missing"),
        )
        pointer = old.workspace.tensor("state").data_ptr()
        session.run_channel("prach", (1, 0))
        root = session.state_root
        bundles = tuple(
            du.mac.scheduler.configuration_lifecycle.bundle
            for du in session.entities.dus
        )
        keys = dict(session._fapi_plan_keys)
        failing = True
        with pytest.raises(RuntimeError, match="candidate rejected"):
            session.run_channel("prach", (0, 1))
        assert session.state_root is root
        assert session._fapi_plan_keys == keys
        assert len(keys) == 2
        assert all(
            du.mac.scheduler.configuration_lifecycle.bundle is bundle
            for du, bundle in zip(session.entities.dus, bundles, strict=True)
        )
        assert {
            signature.cache_key
            for signature in session.device_runtime.plan_cache.signatures
        } == set(keys.values())
        assert old.prepared and old.workspace.tensor("state").data_ptr() == pointer
        assert getattr(old, "_close_calls", 0) == 0
