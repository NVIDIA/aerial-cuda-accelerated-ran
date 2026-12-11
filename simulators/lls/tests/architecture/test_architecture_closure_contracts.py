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

"""Focused gates for the architecture-gap closure contracts."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest
import torch

from aerial_lls.artifacts.simulation import (
    ArtifactBinding,
    CallableArtifactSink,
    ImmutableTraceView,
    TracePolicy,
    emit_artifact_sequence,
    emit_to_sinks_observed,
)
from aerial_lls.fronthaul import (
    FronthaulEndpointBinding,
    FronthaulSection,
    FronthaulTransfer,
    PlaneKind,
    TransferMode,
)
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime import EntityIds, ExecutionPolicy, RuntimeTelemetry
from aerial_lls.runtime.host_boundary import (
    activate_host_numerical_policy,
    enter_registered_host_numerical_boundary,
)
from aerial_lls.sim.control.fapi import (
    FapiConfigBundle,
    FapiConfigurationDelta,
    FapiDlTtiRequest,
    FapiRequestBundle,
    FapiTxDataRequest,
    FapiUlTtiRequest,
    MacFapiAdapter,
    MacFapiConfigurationLifecycle,
    SchedulerRuntime,
    UeGrant,
)
from aerial_lls.sim.control.fapi_artifact import FapiArtifactSnapshot
from aerial_lls.sim.errors import CapabilityError
from aerial_lls.sim.topology.model import FronthaulSplitProfile


@dataclass(frozen=True, slots=True)
class _TypedConfig:
    case_id: int


def test_fapi_supports_symmetric_direction_and_independent_tx_data() -> None:
    entities = EntityIds()
    ul = UeGrant(
        allocation_id="ul-1",
        channel="pusch",
        workflow=_TypedConfig(7201),
        entities=entities,
        direction="ul",
    )
    dl = UeGrant(
        allocation_id="dl-1",
        channel="pdsch",
        workflow=_TypedConfig(3201),
        entities=entities,
        payload=torch.ones(4),
        direction="dl",
    )
    bundle = MacFapiAdapter.build_bundle((ul, dl))
    assert len(bundle.ul_tti_requests) == 1
    assert isinstance(bundle.ul_tti_requests[0], FapiUlTtiRequest)
    assert len(bundle.dl_tti_requests) == 1
    assert isinstance(bundle.dl_tti_requests[0], FapiDlTtiRequest)
    assert tuple(value.request_id for value in bundle.tx_data_requests) == ("dl-1",)

    reversed_bundle = MacFapiAdapter.build_bundle((dl, ul))
    assert tuple(value.request_id for value in reversed_bundle.scheduling_requests) == (
        "dl-1",
        "ul-1",
    )

    with pytest.raises(ValueError, match="TX_DATA"):
        FapiRequestBundle(
            configurations=bundle.configurations,
            ul_tti_requests=bundle.ul_tti_requests,
            tx_data_requests=(FapiTxDataRequest("missing", entities, None),),
            dl_tti_requests=bundle.dl_tti_requests,
        )


def test_fronthaul_identity_transfer_is_zero_copy_and_explicit() -> None:
    tensor = torch.zeros((12, 14, 2), dtype=torch.complex64)
    transfer = FronthaulTransfer.logical_identity(
        tensor,
        direction="ul",
        axes=("subcarrier", "symbol", "antenna"),
    )
    assert transfer.tensor is tensor
    assert transfer.receive_grid is tensor
    assert transfer.mode is TransferMode.LOGICAL_IDENTITY
    assert transfer.plane is PlaneKind.RU_PORT
    assert transfer.shape == (12, 14, 2)
    assert transfer.strides == tensor.stride()


def test_fronthaul_consumer_validates_endpoints_and_section_bounds() -> None:
    tensor = torch.zeros((24, 14, 2), dtype=torch.complex64)
    binding = FronthaulEndpointBinding(
        association_id="fh-du-0-ru-0",
        du_endpoint_id="du-0",
        ru_endpoint_id="ru-0",
        cell_id="cell-0",
    )
    transfer = FronthaulTransfer.logical_identity(
        tensor,
        direction="ul",
        axes=("subcarrier", "symbol", "antenna"),
    )
    transfer.validate_for(binding)
    bounded = replace(
        transfer,
        sections=(
            FronthaulSection(
                section_id=0, start_prb=1, prb_count=1, start_symbol=0, symbol_count=14
            ),
        ),
    )
    bounded.validate_for(binding)
    with pytest.raises(ValueError, match="subcarrier"):
        replace(
            transfer,
            sections=(FronthaulSection(0, 1, 2),),
        ).validate_for(binding)


def test_fronthaul_profile_fields_fail_closed_and_affect_identity() -> None:
    supported = FronthaulSplitProfile()
    supported.require_supported()
    assert supported.profile_id == "logical_fd_du_port"
    with pytest.raises(CapabilityError, match="supports only"):
        FronthaulSplitProfile(dl_ofdm_owner="phy_du").require_supported()
    assert FronthaulSplitProfile(dl_plane_kind="layer") != supported


def test_fapi_configuration_generation_is_persistent_across_requests() -> None:
    entities = EntityIds()
    configuration = _TypedConfig(7201)
    grants = (
        UeGrant(
            allocation_id="ul-1",
            channel="pusch",
            workflow=configuration,
            entities=entities,
        ),
        UeGrant(
            allocation_id="ul-2",
            channel="pusch",
            workflow=configuration,
            entities=entities,
        ),
    )
    persistent = MacFapiAdapter.build_configuration_bundle(grants, generation=7)
    assert isinstance(persistent, FapiConfigBundle)
    assert len(persistent.configurations) == 1
    bundle = MacFapiAdapter.build_bundle(grants, configuration_bundle=persistent)
    assert bundle.configuration_generation == 7
    assert {value.configuration_id for value in bundle.scheduling_requests} == {
        persistent.configurations[0].config_id
    }
    later = (
        UeGrant(
            allocation_id="ul-3",
            channel="pusch",
            workflow=_TypedConfig(7201),
            entities=entities,
            configuration_id=persistent.configurations[0].config_id,
        ),
    )
    reused = MacFapiAdapter.build_bundle(later, configuration_bundle=persistent)
    assert reused.configuration_generation == 7


def test_fapi_lifecycle_publishes_typed_plan_invalidation() -> None:
    entities = EntityIds()
    initial_grant = UeGrant(
        allocation_id="ul-1",
        channel="pusch",
        workflow=_TypedConfig(7201),
        entities=entities,
        configuration_id="pusch-cell-0",
    )
    initial = MacFapiAdapter.build_configuration_bundle((initial_grant,), generation=7)
    lifecycle = MacFapiConfigurationLifecycle(initial)
    assert lifecycle.schedule((initial_grant,)).configuration_generation == 7
    replacement_grant = UeGrant(
        allocation_id="ul-2",
        channel="pusch",
        workflow=_TypedConfig(7202),
        entities=entities,
        configuration_id="pusch-cell-0",
    )
    replacement = MacFapiAdapter.build_configuration_bundle(
        (replacement_grant,), generation=8
    )
    decision = lifecycle.apply(
        replacement,
        FapiConfigurationDelta(
            prior_generation=7,
            next_generation=8,
            changed_config_ids=("pusch-cell-0",),
            invalidates_plan_signature=True,
            reason="numerology changed",
        ),
    )
    assert decision.invalidated_config_ids == ("pusch-cell-0",)
    assert lifecycle.schedule((replacement_grant,)).configuration_generation == 8


def test_scheduler_reuses_generation_and_invalidates_changed_configuration() -> None:
    scheduler = SchedulerRuntime()
    entities = EntityIds()

    def grant(case_id: int):
        return lambda _index: UeGrant(
            allocation_id=f"ul-{case_id}",
            channel="pusch",
            workflow=_TypedConfig(case_id),
            entities=entities,
        )

    first = scheduler.schedule(1, grant(7201))
    repeated = scheduler.schedule(1, grant(7201))
    assert first.fapi.configuration_generation == 1
    assert repeated.fapi.configuration_generation == 1
    changed = scheduler.schedule(1, grant(7202))
    assert changed.fapi.configuration_generation == 2
    assert scheduler.last_configuration_decision is not None
    assert scheduler.last_configuration_decision.invalidated_config_ids == (
        "cfg-pusch-cell-0-ue-0",
    )


def test_artifact_observer_failure_does_not_change_accepted_trace() -> None:
    binding = ArtifactBinding(
        name="grid",
        producer="phy-du",
        consumer="cuphy-tv",
        axes=("subcarrier",),
        comparison_policy="exact",
    )
    policy = TracePolicy((binding,), retain_for_retry=True)
    trace = ImmutableTraceView(3, ((binding, torch.arange(4)),))
    before = trace.values[0][1].clone()
    outcomes = emit_to_sinks_observed(
        trace,
        (
            CallableArtifactSink(lambda _value: "ok"),
            CallableArtifactSink(
                lambda _value: (_ for _ in ()).throw(RuntimeError("disk full"))
            ),
        ),
    )
    assert policy.retain_for_retry
    assert tuple(value.succeeded for value in outcomes) == (True, False)
    assert "disk full" in (outcomes[1].error or "")
    assert torch.equal(trace.values[0][1], before)


def test_empty_deferred_artifact_sequence_is_a_valid_post_commit_batch() -> None:
    assert emit_artifact_sequence(()) == ()


def test_fapi_artifact_snapshot_freezes_metadata_without_cloning_iq() -> None:
    grid = torch.ones((12, 14, 2), dtype=torch.complex64)
    gen_tv = struct(
        tvDirName="GPU_test_input", TVname="original", FAPIyaml=0, fhMsgMode=0
    )
    pdu = struct(type="ssb", value=1)
    config = struct(
        carrier=struct(idxFrame=0),
        SimCtrl=struct(BFPforCuphy=0, results=struct(value=7)),
        prach=[],
    )
    table = struct(PM_W=[])

    snapshot = FapiArtifactSnapshot.capture(
        gen_tv=gen_tv,
        fapi_pdus=[pdu],
        config=config,
        x_tf_uncomp=grid,
        x_tf=grid,
        xtf_remap=[],
        xtf_remap_transpose=[],
        fh_messages=[],
        fh_messages_new=[],
        slot_index=0,
        node="gNB",
        table=table,
        sim_is_uplink=0,
    )
    gen_tv.TVname = "mutated"
    pdu.value = 2
    config.carrier.idxFrame = 1
    config.SimCtrl.BFPforCuphy = 9

    assert snapshot.gen_tv.TVname == "original"
    assert snapshot.fapi_pdus[0].value == 1
    assert snapshot.config.carrier.idxFrame == 0
    assert snapshot.config.SimCtrl.BFPforCuphy == 0
    assert "results" not in snapshot.config.SimCtrl
    assert snapshot.x_tf is grid
    assert snapshot.x_tf_uncomp is grid


def test_fast_policy_rejects_named_host_numerical_island() -> None:
    with pytest.raises(ValueError, match="fast execution forbids"):
        ExecutionPolicy(
            fidelity="fast",
            precision="fp32",
            host_numerical_compatibility="legacy-exact-ofdm",
        )


def test_registered_host_boundary_is_policy_enforced_and_counted() -> None:
    telemetry = RuntimeTelemetry()
    exact = ExecutionPolicy(fidelity="exact")
    with activate_host_numerical_policy(exact, telemetry):
        with enter_registered_host_numerical_boundary(
            "reference-flat-channel-reduction"
        ):
            pass
    assert (
        telemetry.snapshot().counters[
            "host_numerical_boundary_count.reference-flat-channel-reduction"
        ]
        == 1
    )
    fast = ExecutionPolicy(fidelity="fast", precision="fp32")
    with activate_host_numerical_policy(fast, RuntimeTelemetry()):
        with pytest.raises(RuntimeError, match="forbids host numerical"):
            with enter_registered_host_numerical_boundary(
                "reference-flat-channel-reduction"
            ):
                pass


def test_fast_runsim_wrappers_do_not_claim_the_host_ofdm_boundary(
    monkeypatch,
) -> None:
    from aerial_lls.sim.runsim import uplink_receiver, uplink_transmitter

    ue = object()
    gnb = object()
    monkeypatch.setattr(
        uplink_transmitter,
        "_ue_transmitter_reference",
        lambda value, _index=None: value,
    )
    monkeypatch.setattr(
        uplink_receiver,
        "_gnb_receiver_reference",
        lambda value, *_samples: value,
    )

    fast = ExecutionPolicy(fidelity="fast", precision="fp32")
    with activate_host_numerical_policy(fast, RuntimeTelemetry()):
        assert uplink_transmitter.UEtransmitter(ue) is ue
        assert (
            uplink_receiver.gNBreceiver(
                gNB=gnb,
                rxSamp=None,
                rxSamp_prach=None,
                rxSamp_noNoise=None,
                rxSamp_prach_noNoise=None,
            )
            is gnb
        )


def test_fast_runsim_rejects_actual_numpy_ofdm_fallbacks() -> None:
    from aerial_lls.sim.runsim import uplink_receiver, uplink_transmitter

    fast = ExecutionPolicy(fidelity="fast", precision="fp32")
    with activate_host_numerical_policy(fast, RuntimeTelemetry()):
        with pytest.raises(RuntimeError, match="forbids host numerical"):
            uplink_transmitter._ue_ul_gen_time_domain_sig_numpy(None)
        with pytest.raises(RuntimeError, match="forbids host numerical"):
            uplink_receiver.gNbUlGenFreqDomainSig(None, "host-samples")


def test_fapi_snapshot_preserves_scalar_list_aliases_and_subclass_hooks() -> None:
    class TaggedList(list):
        def __deepcopy__(self, memo):
            copied = TaggedList(self)
            copied.tag = "copied"
            memo[id(self)] = copied
            return copied

    shared = [None, True, 7, 0.5, 2j, "entry", b"bytes"]
    tagged = TaggedList([3, 4])
    nested = [shared, {"shared": shared}]
    nested.append(nested)
    grid = torch.ones(1)
    config = struct(carrier=struct(), SimCtrl=struct(), prach=[])
    snapshot = FapiArtifactSnapshot.capture(
        gen_tv=struct(tvDirName="GPU_test_input", TVname="test"),
        fapi_pdus=[
            struct(
                first=shared, second=shared, tensor=grid, tagged=tagged, nested=nested
            )
        ],
        config=config,
        x_tf_uncomp=grid,
        x_tf=grid,
        xtf_remap=[],
        xtf_remap_transpose=[],
        fh_messages=[],
        fh_messages_new=[],
        slot_index=0,
        node="gNB",
        table=struct(),
        sim_is_uplink=0,
    )
    copied = snapshot.fapi_pdus[0]
    assert copied.first == shared
    assert copied.first is copied.second
    assert copied.first is not shared
    assert copied.tensor is grid
    assert copied.nested[0] is copied.first
    assert copied.nested[1]["shared"] is copied.first
    assert copied.nested[2] is copied.nested
    assert copied.tagged is not tagged
    assert copied.tagged.tag == "copied"
    shared.append("mutated")
    assert len(copied.first) == 7
    copied.first.append("snapshot-only")
    assert shared[-1] == "mutated"
