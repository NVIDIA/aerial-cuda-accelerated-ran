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

"""Selected LDPC stopping must return the stopped block and real iteration count."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from aerial_lls.fec.ldpc import (
    LDPC_decode,
    LdpcDecoderOptions,
    prepare_ldpc_decoder,
    typed,
)
from aerial_lls.interop.matlab.structure import struct

if TYPE_CHECKING:
    from aerial_lls.pusch.config import PuschReceiverConfig

_CUDA_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"
)
_DEVICES = ("cpu", pytest.param("cuda:0", marks=(pytest.mark.gpu, _CUDA_ONLY)))


def _options(receiver: PuschReceiverConfig) -> LdpcDecoderOptions:
    return LdpcDecoderOptions(
        int(receiver.ldpc_early_termination_enabled),
        receiver.ldpc_early_termination_algorithm,
        receiver.ldpc_early_termination_consecutive_iterations,
        receiver.ldpc_early_termination_bad_iteration_threshold,
    )


def _reference(
    llrs: torch.Tensor,
    options: LdpcDecoderOptions,
    *,
    zc: int = 2,
    crc: str = "16",
) -> tuple[NDArray[np.int16], NDArray[np.int64], NDArray[np.int64]]:
    alg = struct(
        LDPC_enableEarlyTerm=options.early_term,
        LDPC_earlyTermAlg=options.early_algorithm,
        LDPC_earlyTerm_NBF_num_consecutive_itr=options.consecutive_iterations,
        LDPC_earlyTerm_SAFEET_badItrThres=options.safeet_bad_threshold,
    )
    return LDPC_decode(
        llrs.cpu().numpy(),
        4,
        struct(SimCtrl=struct(alg=alg)),
        zc,
        llrs.shape[1],
        2,
        1,
        10 * zc,
        crc,
        10,
    )


def _decode(
    llrs: torch.Tensor,
    options: LdpcDecoderOptions,
    *,
    zc: int = 2,
    crc: str = "16",
    fast: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    state = prepare_ldpc_decoder(
        base_graph=2,
        lifting_set_index=1,
        lifting_size=zc,
        parity_nodes=4,
        device=llrs.device,
    )
    return typed._decode_ldpc_with_options(
        llrs,
        state,
        maximum_iterations=10,
        base_graph=2,
        fast=fast,
        decoder_options=options,
        code_block_payload_size=10 * zc,
        crc_name=crc,
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("algorithm", ["PCE", "CRC", "NBF", "CPCE", "SAFEET"])
def test_selected_stopping_matches_numpy_reference(device: str, algorithm: str) -> None:
    llrs = torch.randn(
        (24, 1), generator=torch.Generator().manual_seed(1), dtype=torch.float64
    ).to(device)
    options = LdpcDecoderOptions(1, algorithm, 2, 0)
    expected, iterations, _ = _reference(llrs, options)
    actual, count = _decode(llrs, options, fast=device.startswith("cuda"))
    np.testing.assert_array_equal(actual.cpu().numpy(), expected)
    np.testing.assert_array_equal(count.cpu().numpy(), iterations)
    if algorithm == "SAFEET":
        assert count.item() == 3
        maximum, _ = _decode(llrs, replace(options, early_term=0))
        assert not torch.equal(actual, maximum)


@pytest.mark.parametrize("algorithm", ["PCE", "CRC", "NBF", "CPCE", "SAFEET"])
def test_stopped_blocks_are_independent_across_batch_boundary(algorithm: str) -> None:
    llrs = torch.randn(
        (48, 18), generator=torch.Generator().manual_seed(4), dtype=torch.float64
    )
    llrs[:, 0] = 100
    options = LdpcDecoderOptions(1, algorithm, 2, 0)
    expected, counts, _ = _reference(llrs, options, zc=4, crc="24B")
    actual, count = _decode(llrs, options, zc=4, crc="24B")
    np.testing.assert_array_equal(actual.numpy(), expected)
    np.testing.assert_array_equal(count.numpy(), counts)
    if algorithm in ("PCE", "CPCE", "SAFEET"):
        assert count[0].item() == 1
        assert count.max().item() > 1


@pytest.mark.parametrize("algorithm", ["PCE", "CRC", "NBF", "CPCE", "SAFEET"])
def test_disabled_stopping_keeps_public_default(algorithm: str) -> None:
    llrs = torch.randn(
        (24, 2), generator=torch.Generator().manual_seed(2), dtype=torch.float64
    )
    options = LdpcDecoderOptions(0, algorithm, 2, 0)
    actual, counts = _decode(llrs, options)
    state = prepare_ldpc_decoder(
        base_graph=2, lifting_set_index=1, lifting_size=2, parity_nodes=4, device="cpu"
    )
    expected, expected_counts = typed.decode_ldpc(
        llrs, state, maximum_iterations=10, base_graph=2
    )
    assert torch.equal(actual, expected)
    assert torch.equal(counts, expected_counts)


@pytest.mark.parametrize(
    "options",
    [
        LdpcDecoderOptions(1, "unknown", 2, 2),
        LdpcDecoderOptions(1, "NBF", 0, 2),
        LdpcDecoderOptions(1, "SAFEET", 2, -1),
    ],
)
def test_invalid_selected_options_fail_before_execution(
    options: LdpcDecoderOptions,
) -> None:
    with pytest.raises(ValueError):
        _decode(torch.ones((24, 1), dtype=torch.float64), options)


@pytest.mark.parametrize("algorithm", ["PCE", "CRC", "NBF", "CPCE", "SAFEET"])
def test_authored_stopping_options_keep_copy_and_plan_identity(algorithm: str) -> None:
    import copy
    import pickle

    from aerial_lls.pusch import PuschCaseConfig
    from aerial_lls.pusch.gentv_catalog import gentv_manifest
    from aerial_lls.runtime import ExecutionPolicy, PlanSignature

    manifest = gentv_manifest(7208)
    manifest["configuration"]["simulation"]["alg"].update(
        {
            "LDPC_enableEarlyTerm": 1,
            "LDPC_earlyTermAlg": algorithm,
            "LDPC_earlyTerm_NBF_num_consecutive_itr": 3,
            "LDPC_earlyTerm_SAFEET_badItrThres": 0,
        }
    )
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    expected = LdpcDecoderOptions(1, algorithm, 3, 0)
    for candidate in (
        config,
        copy.deepcopy(config),
        pickle.loads(pickle.dumps(config)),
        replace(config, rnti=config.rnti + 1),
    ):
        assert _options(candidate.receiver) == expected
    assert _options(replace(config.receiver, irc_enabled=False)) == expected
    disabled = replace(
        config,
        receiver=replace(config.receiver, ldpc_early_termination_enabled=False),
    )
    assert _options(disabled.receiver).early_term == 0
    assert (
        PlanSignature.create("pusch", config, ExecutionPolicy()).cache_key
        != PlanSignature.create("pusch", disabled, ExecutionPolicy()).cache_key
    )


@pytest.mark.gpu
@_CUDA_ONLY
@pytest.mark.parametrize(
    "plan_kind", ["case", "performance", "harq", "multi", "multi-harq", "persistent"]
)
def test_forced_graph_rejects_selected_stopping_during_preparation(
    plan_kind: str,
) -> None:
    from aerial_lls.pusch import PuschCaseConfig
    from aerial_lls.pusch.gentv_catalog import gentv_manifest
    from aerial_lls.pusch.harq import (
        PuschHarqPlan,
        PuschMultiUeHarqPlan,
        PuschMultiUePersistentPlan,
    )
    from aerial_lls.pusch.performance import PuschPerformancePlan
    from aerial_lls.pusch.workflow import PuschCasePlan, PuschMultiUePlan
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    manifest = gentv_manifest(7208)
    manifest["configuration"]["simulation"]["alg"]["LDPC_enableEarlyTerm"] = 1
    config = PuschCaseConfig.from_semantic_manifest(manifest)

    config = replace(
        config,
        receiver=replace(config.receiver, weighted_average_cfo_enabled=True),
        harq=replace(config.harq, enabled=True),
    )
    policy = ExecutionPolicy(
        device="cuda:0", mode="graph", precision="fp64", noise_backend="threefry"
    )
    runtime = RuntimeConfig.create(device="cuda:0", backend="graph", require_graph=True)
    with runtime.activated():
        factory = {
            "case": lambda: PuschCasePlan(config, policy),
            "performance": lambda: PuschPerformancePlan(config, policy),
            "harq": lambda: PuschHarqPlan(config, policy),
            "multi": lambda: PuschMultiUePlan((config, config), policy),
            "multi-harq": lambda: PuschMultiUeHarqPlan(
                (config, config), policy, transmissions=1
            ),
            "persistent": lambda: PuschMultiUePersistentPlan(
                (config, config), policy, slots=1, snr_decrement_db=0
            ),
        }
        plan = factory[plan_kind]()
        assert not plan.graph_supported
        with pytest.raises(RuntimeError, match="graph|early termination"):
            plan.prepare()
        assert not plan._prepared
        plan.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_receiver_exports_actual_stopped_iterations_and_bits(device: str) -> None:
    from aerial_lls.pusch import PuschCaseConfig
    from aerial_lls.pusch.gentv_catalog import gentv_manifest
    from aerial_lls.pusch.workflow import PuschCasePlan
    from aerial_lls.runtime import ExecutionPolicy

    manifest = gentv_manifest(7208)
    algorithms = manifest["configuration"]["simulation"]["alg"]
    algorithms.update(
        {
            "LDPC_enableEarlyTerm": 1,
            "LDPC_earlyTermAlg": "NBF",
            "LDPC_earlyTerm_NBF_num_consecutive_itr": 3,
        }
    )
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    plan = PuschCasePlan(
        config,
        ExecutionPolicy(
            device=device,
            fidelity="exact",
            precision="fp64",
            mode="eager",
            noise_backend="threefry",
        ),
    )
    result = plan.run(None)
    coding = config.coding
    expected, iterations, _ = LDPC_decode(
        result.receiver.trace["decoder_llrs"].cpu().numpy(),
        plan._ldpc_decoder.check_count,
        struct(SimCtrl=struct(alg=struct(**algorithms))),
        coding.lifting_size,
        coding.code_blocks,
        coding.base_graph,
        coding.lifting_set_index,
        coding.code_block_payload_size,
        coding.transport_crc,
        int(result.receiver.trace["ldpc_iterations"].max().item()) + 7,
    )
    np.testing.assert_array_equal(
        result.receiver.trace["decoded_code_blocks"].cpu().numpy(), expected
    )
    np.testing.assert_array_equal(
        result.receiver.trace["ldpc_iterations"].cpu().numpy(), iterations
    )
    assert iterations.max() == 3
    plan.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_performance_selected_stopping_batch_matches_independent_opportunities(
    device: str,
) -> None:
    from aerial_lls.common import scramble
    from aerial_lls.pusch import PuschCaseConfig
    from aerial_lls.pusch.gentv_catalog import gentv_manifest
    from aerial_lls.pusch.receiver_performance import (
        PuschPerformanceDecodeInput,
        _decode,
        decode_pusch_performance_batch,
    )
    from aerial_lls.pusch.workflow import PuschCasePlan
    from aerial_lls.runtime import ExecutionPolicy

    manifest = gentv_manifest(7208)
    manifest["configuration"]["simulation"]["alg"].update(
        {"LDPC_enableEarlyTerm": 1, "LDPC_earlyTermAlg": "CRC"}
    )
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    plan = PuschCasePlan(
        config,
        ExecutionPolicy(
            device=device,
            fidelity="exact",
            precision="fp64",
            mode="eager",
            noise_backend="threefry",
        ),
    )
    result = plan.run(None)
    scrambled = result.receiver.trace["scrambled_llrs"]
    sequence, _ = scramble(
        torch.zeros(scrambled.numel(), dtype=torch.uint8, device=device),
        config.data_scrambling_identity,
        config.rnti,
    )
    sign = 1 - 2 * sequence.reshape(-1).to(scrambled.dtype)
    values = (scrambled, -scrambled, torch.zeros_like(scrambled))
    empty = torch.empty(0, dtype=torch.uint8, device=device)
    inputs = tuple(
        PuschPerformanceDecodeInput(value * sign, empty, empty) for value in values
    )
    actual = decode_pusch_performance_batch(
        config,
        inputs,
        ldpc_decoder=plan._ldpc_decoder,
        fast_decoder=device.startswith("cuda"),
    )
    for index, value in enumerate(values):
        expected = _decode(
            config,
            value,
            ldpc_decoder=plan._ldpc_decoder,
            fast_decoder=device.startswith("cuda"),
        )
        assert torch.equal(actual[0][:, index], expected[0])
        for field in range(1, 5):
            assert torch.equal(actual[field][index], expected[field])
    plan.close()


@pytest.mark.gpu
@_CUDA_ONLY
def test_adaptive_harq_admission_uses_each_authored_receiver_configuration() -> None:
    from aerial_lls.pusch import PuschCaseConfig
    from aerial_lls.pusch.gentv_catalog import gentv_manifest
    from aerial_lls.pusch.harq import PuschHarqPlan
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    baseline = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7208))
    selected_manifest = gentv_manifest(7208)
    selected_manifest["configuration"]["simulation"]["alg"]["LDPC_enableEarlyTerm"] = 1
    selected = PuschCaseConfig.from_semantic_manifest(selected_manifest)
    with RuntimeConfig.create(
        device="cuda:0", backend="graph", require_graph=True
    ).activated():
        plan = PuschHarqPlan(
            baseline,
            ExecutionPolicy(device="cuda:0", precision="fp64", mode="graph"),
            redundancy_versions=(0,),
            new_data_indicators=(1,),
            transmission_configs=(selected,),
            forced_schedule=True,
        )
        assert not plan.graph_supported
        assert "early termination" in plan.graph_blockers[0]
        with pytest.raises(RuntimeError, match="graph|early termination"):
            plan.prepare()
        assert not plan._prepared
        plan.close()
