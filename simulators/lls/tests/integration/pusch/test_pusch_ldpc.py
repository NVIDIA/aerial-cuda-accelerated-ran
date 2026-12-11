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

"""PUSCH stopping policies, numerical decoder parity, and graph eligibility."""

from dataclasses import replace

import pytest
import torch

from aerial_lls.catalogs.mixed_uplink.model import build_ulmix_case_config
from aerial_lls.fec.ldpc import decode_ldpc, prepare_ldpc_decoder
from aerial_lls.pusch import PuschCaseConfig, PuschMultiUePlan
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.pusch.receiver import _decode_pusch_transport
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.sim.slots.uplink import UlMixCasePlan


def _small_config(
    *, enabled: bool = True, per_ue: bool = True, maximum: int = 4
) -> PuschCaseConfig:
    base = pusch_gentv_case(7201).configs[0]
    coding = replace(
        base.coding,
        transport_block_size=4,
        transport_crc="16",
        base_graph=2,
        code_blocks=1,
        lifting_size=2,
        lifting_set_index=1,
        code_block_size=20,
        code_block_payload_size=20,
        filler_bits=0,
        rate_matched_bits=100,
        nref=0,
    )
    receiver = replace(
        base.receiver,
        ldpc_early_termination_enabled=enabled,
        ldpc_early_termination_per_ue_enabled=per_ue,
        ldpc_dmi_method=2,
        ldpc_max_iterations=20,
        ldpc_max_iterations_per_ue=maximum,
    )
    return replace(
        base,
        coding=coding,
        receiver=receiver,
        allocation=replace(base.allocation, layers=1),
    )


@pytest.mark.parametrize(
    "enabled,per_ue,expected", [(True, True, 1), (True, False, 1), (False, True, 4)]
)
def test_receiver_uses_global_safeet_policy_and_emits_actual_iterations(
    enabled: bool, per_ue: bool, expected: int
) -> None:
    config = _small_config(enabled=enabled, per_ue=per_ue)
    decoded = _decode_pusch_transport(
        config,
        True,
        torch.full((100,), 20.0, dtype=torch.float64),
        None,
        None,
        None,
        torch.empty(0),
        False,
        "tb",
    )
    assert decoded.ldpc_iterations.tolist() == [[expected]]
    assert decoded.ldpc_iterations.dtype == torch.float64
    assert not torch.any(decoded.decoded_transport_block)
    assert not decoded.transport_block_error


def test_public_decode_ldpc_keeps_fixed_iteration_default() -> None:
    state = prepare_ldpc_decoder(
        base_graph=2, lifting_set_index=1, lifting_size=2, parity_nodes=4, device="cpu"
    )
    decoded, iterations = decode_ldpc(
        torch.full((100, 1), 20.0), state, maximum_iterations=4, base_graph=2
    )
    assert iterations.tolist() == [[4]]
    assert not torch.any(decoded)


@pytest.mark.parametrize(
    "base_graph,lifting,parity,expected",
    [(2, 2, 4, [10, 20, 7]), (2, 8, 12, [10, 7, 9]), (1, 2, 8, [10, 8, 6])],
)
def test_safeet_counts_and_decisions_match_independent_numpy_reference(
    base_graph: int, lifting: int, parity: int, expected: list[int]
) -> None:
    import numpy as np

    from aerial_lls.fec.ldpc.decoder import LDPC_decode, LdpcDecoderOptions
    from aerial_lls.fec.ldpc.typed import _decode_ldpc_with_options
    from aerial_lls.interop.matlab.structure import struct

    systematic = 22 if base_graph == 1 else 10
    llrs = np.random.default_rng(109).normal(
        size=((systematic + parity - 2) * lifting, 3)
    )
    table = struct(
        SimCtrl=struct(
            alg=struct(
                LDPC_enableEarlyTerm=1,
                LDPC_earlyTermAlg="SAFEET",
                LDPC_earlyTerm_SAFEET_badItrThres=2,
            )
        )
    )
    numpy_bits, numpy_iterations, bad = LDPC_decode(
        llrs, parity, table, lifting, 3, base_graph, 1, systematic * lifting, "16", 20
    )
    assert numpy_iterations.reshape(-1).tolist() == expected
    state = prepare_ldpc_decoder(
        base_graph=base_graph,
        lifting_set_index=1,
        lifting_size=lifting,
        parity_nodes=parity,
        device="cpu",
    )
    bits, counts = _decode_ldpc_with_options(
        torch.from_numpy(llrs),
        state,
        maximum_iterations=20,
        base_graph=base_graph,
        fast=True,
        decoder_options=LdpcDecoderOptions(1, "SAFEET", 2, 2),
        code_block_payload_size=systematic * lifting,
        crc_name="16",
    )
    assert counts.reshape(-1).tolist() == expected
    np.testing.assert_array_equal(bits.numpy(), numpy_bits)
    assert torch.any(bits)


@pytest.mark.gpu
@pytest.mark.parametrize("enabled", [False, True])
def test_selected_safeet_is_excluded_from_workflow_graphs(enabled: bool) -> None:
    from aerial_lls.pusch.workflow import PuschCasePlan, PuschMultiUePlan
    from aerial_lls.runtime import ExecutionPolicy

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = _small_config(enabled=enabled)
    policy = ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64")
    for plan in (
        PuschCasePlan(config, policy),
        PuschMultiUePlan((config, config), policy),
    ):
        try:
            assert plan.graph_supported == (not enabled)
            assert bool(plan.graph_blockers) == enabled
        finally:
            plan.close()


@pytest.mark.parametrize("maximum", [4, 8, 20, 6])
def test_per_ue_iteration_budget_keeps_numpy_safeet_decisions(maximum: int) -> None:
    import numpy as np

    from aerial_lls.fec.ldpc.decoder import LDPC_decode
    from aerial_lls.interop.matlab.structure import struct

    config = _small_config(maximum=maximum)
    llrs = torch.from_numpy(np.random.default_rng(110).normal(size=100))
    actual = _decode_pusch_transport(
        config, True, llrs, None, None, None, torch.empty(0), False, "cb"
    )
    table = struct(
        SimCtrl=struct(
            alg=struct(
                LDPC_enableEarlyTerm=1,
                LDPC_earlyTermAlg="SAFEET",
                LDPC_earlyTerm_SAFEET_badItrThres=2,
            )
        )
    )
    expected_bits, expected_counts, _ = LDPC_decode(
        actual.decoder_llrs.numpy(), 42, table, 2, 1, 2, 1, 20, "16", maximum
    )
    np.testing.assert_array_equal(actual.decoded_code_blocks.numpy(), expected_bits)
    np.testing.assert_array_equal(actual.ldpc_iterations.numpy(), expected_counts)
    assert actual.ldpc_iterations.item() <= maximum


@pytest.mark.gpu
def test_selected_safeet_rejects_capture_before_host_syndrome_read() -> None:
    from aerial_lls.fec.ldpc.decoder import LdpcDecoderOptions
    from aerial_lls.fec.ldpc.typed import _decode_ldpc_with_options

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    llrs = torch.ones((100, 1), dtype=torch.float64, device="cuda:0")
    state = prepare_ldpc_decoder(
        base_graph=2,
        lifting_set_index=1,
        lifting_size=2,
        parity_nodes=4,
        device="cuda:0",
    )
    graph = torch.cuda.CUDAGraph()
    # Rejection occurs before any graph nodes are submitted.
    with pytest.warns(UserWarning, match="The CUDA Graph is empty"):
        with pytest.raises(RuntimeError, match="requires eager execution"):
            with torch.cuda.graph(graph):
                _decode_ldpc_with_options(
                    llrs,
                    state,
                    maximum_iterations=4,
                    base_graph=2,
                    decoder_options=LdpcDecoderOptions(1, "SAFEET", 2, 2),
                    code_block_payload_size=20,
                    crc_name="16",
                )


@pytest.mark.gpu
@pytest.mark.parametrize("enabled", (False, True))
def test_same_group_users_decode_and_report_actual_stopping_counts(
    enabled: bool,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    configs = tuple(
        replace(
            config,
            receiver=replace(
                config.receiver,
                ldpc_early_termination_enabled=enabled,
                ldpc_dmi_method=0,
                ldpc_max_iterations=20,
                ldpc_max_iterations_per_ue=20,
            ),
        )
        for config in _case_configs(_manifest(7851))
    )
    plan = PuschMultiUePlan(
        configs,
        ExecutionPolicy(
            device="cuda:0",
            fidelity="exact",
            precision="fp64",
            mode="eager",
            optimization_backend="prepared",
        ),
    )
    try:
        result = plan.run(None)
    finally:
        plan.close()
    assert len(result.group_frontends) == 1
    for user in result.users:
        assert torch.equal(user.receiver.decoded_transport_block, user.payload)
        assert not user.receiver.transport_block_error
        counts = user.receiver.trace["ldpc_iterations"]
        assert counts.dtype == torch.float64
        assert torch.all((counts >= 1) & (counts <= 20))
        if enabled:
            assert torch.any(counts < 20)
        else:
            assert torch.all(counts == 20)


@pytest.mark.parametrize(
    "device", ("cpu", pytest.param("cuda:0", marks=pytest.mark.gpu))
)
@pytest.mark.parametrize("enabled", (False, True))
def test_mixed_slot_excludes_early_termination_from_graph_capture(
    device: str, enabled: bool
) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    base = build_ulmix_case_config(9076)
    config = replace(
        base,
        pusch=tuple(
            replace(
                pusch,
                receiver=replace(
                    pusch.receiver, ldpc_early_termination_enabled=enabled
                ),
            )
            for pusch in base.pusch
        ),
    )
    plan = UlMixCasePlan(
        config, ExecutionPolicy(device=device, fidelity="exact", precision="fp64")
    )
    try:
        assert plan.graph_supported == (device.startswith("cuda") and not enabled)
        if enabled:
            assert any("LDPC" in reason for reason in plan.graph_blockers)
        else:
            assert not plan.graph_blockers
    finally:
        plan.close()
