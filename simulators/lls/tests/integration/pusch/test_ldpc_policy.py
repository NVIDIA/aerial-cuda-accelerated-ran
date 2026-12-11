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

"""PUSCH stopping policy, direct decoder guards and exported algorithm settings."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.fec.ldpc import (
    LDPC_decode,
    LDPC_decode_torch,
    LdpcDecoderOptions,
    prepare_ldpc_decoder,
    typed,
)
from aerial_lls.interop.matlab.structure import MatlabStruct, struct
from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.pusch.gentv_catalog import gentv_manifest


def _options_table(options: LdpcDecoderOptions) -> MatlabStruct:
    return struct(
        SimCtrl=struct(
            alg=struct(
                LDPC_enableEarlyTerm=options.early_term,
                LDPC_earlyTermAlg=options.early_algorithm,
                LDPC_earlyTerm_NBF_num_consecutive_itr=options.consecutive_iterations,
                LDPC_earlyTerm_SAFEET_badItrThres=options.safeet_bad_threshold,
            )
        )
    )


@pytest.mark.parametrize("iterations,payload", [(0, 20), (10, 0)])
def test_selected_decoder_rejects_nonpositive_work(
    iterations: int, payload: int
) -> None:
    llrs = torch.ones((24, 1), dtype=torch.float64)
    state = prepare_ldpc_decoder(
        base_graph=2, lifting_set_index=1, lifting_size=2, parity_nodes=4, device="cpu"
    )
    with pytest.raises(ValueError, match="positive iterations and payload"):
        typed._decode_ldpc_with_options(
            llrs,
            state,
            maximum_iterations=iterations,
            base_graph=2,
            decoder_options=LdpcDecoderOptions(1, "PCE", 2, 2),
            code_block_payload_size=payload,
            crc_name="16",
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("entry", ["typed", "legacy"])
def test_direct_selected_decoder_rejects_capture_state(
    monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    options = LdpcDecoderOptions(1, "PCE", 2, 2)
    llrs = torch.ones((24, 1), dtype=torch.float64, device="cuda:0")
    state = prepare_ldpc_decoder(
        base_graph=2,
        lifting_set_index=1,
        lifting_size=2,
        parity_nodes=4,
        device="cuda:0",
    )
    # Simulate only CUDA's capture-state predicate: execute the real decoder
    # guard without invalidating a live CUDA graph on the expected exception.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="early termination requires eager"):
        if entry == "typed":
            typed._decode_ldpc_with_options(
                llrs,
                state,
                maximum_iterations=10,
                base_graph=2,
                decoder_options=options,
                code_block_payload_size=20,
                crc_name="16",
            )
        else:
            LDPC_decode_torch(
                llrs,
                4,
                _options_table(options),
                2,
                1,
                2,
                1,
                20,
                "16",
                10,
                decoder_options=options,
            )


@pytest.mark.parametrize("algorithm,count", [("PCE", 10), ("CPCE", 2)])
def test_partial_syndrome_stops_before_full_syndrome(
    algorithm: str, count: int
) -> None:
    # Eight checks distinguish CPCE's four-check prefix from all-check PCE.
    llrs = torch.randn(
        (32, 1), generator=torch.Generator().manual_seed(10), dtype=torch.float64
    )
    options = LdpcDecoderOptions(1, algorithm, 2, 2)
    expected, counts, _ = LDPC_decode(
        llrs.numpy(),
        8,
        _options_table(options),
        2,
        1,
        2,
        1,
        20,
        "16",
        10,
    )
    assert counts.item() == count
    state = prepare_ldpc_decoder(
        base_graph=2, lifting_set_index=1, lifting_size=2, parity_nodes=8, device="cpu"
    )
    actual, iterations = typed._decode_ldpc_with_options(
        llrs,
        state,
        maximum_iterations=10,
        base_graph=2,
        decoder_options=options,
        code_block_payload_size=20,
        crc_name="16",
    )
    np.testing.assert_array_equal(actual.numpy(), expected)
    assert iterations.item() == count


@pytest.mark.parametrize("blocks,crc", [(1, "16"), (2, "24B")])
def test_pusch_decoder_selects_transport_or_segment_crc(blocks: int, crc: str) -> None:
    from aerial_lls.fec.crc import add_crc_batch
    from aerial_lls.pusch.receiver import _decode_pusch_ldpc

    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7208))
    config = replace(
        config,
        coding=replace(
            config.coding,
            base_graph=2,
            lifting_set_index=1,
            lifting_size=4,
            code_blocks=blocks,
            code_block_payload_size=40,
            transport_crc="16",
        ),
        receiver=replace(
            config.receiver,
            ldpc_early_termination_enabled=True,
            ldpc_early_termination_algorithm="CRC",
        ),
    )
    options = LdpcDecoderOptions(1, "CRC", 2, 2)
    # Real encoded nonzero codewords whose CRC fits precisely in 40 bits.
    payload_bits = 40 - (16 if blocks == 1 else 24)
    payload = torch.randint(
        0,
        2,
        (payload_bits, blocks),
        generator=torch.Generator().manual_seed(12),
        dtype=torch.uint8,
    )
    code_blocks = add_crc_batch(payload, crc)
    encoded = typed.encode_ldpc(
        code_blocks,
        blocks=blocks,
        block_size=40,
        filler_bits=0,
        base_graph=2,
        lifting_set_index=1,
        lifting_size=4,
    )
    llrs = (1 - 2 * encoded.to(torch.float64)) * 100
    state = prepare_ldpc_decoder(
        base_graph=2, lifting_set_index=1, lifting_size=4, parity_nodes=42, device="cpu"
    )
    expected, expected_iterations, _ = LDPC_decode(
        llrs.numpy(),
        42,
        _options_table(options),
        4,
        blocks,
        2,
        1,
        40,
        crc,
        5,
    )
    actual, iterations = _decode_pusch_ldpc(
        config, llrs, state, maximum_iterations=5, fast=False
    )
    np.testing.assert_array_equal(actual.numpy(), expected)
    np.testing.assert_array_equal(iterations.numpy(), expected_iterations)
    assert torch.equal(actual, code_blocks.to(torch.uint8))
    assert torch.all(iterations == 1)


@pytest.mark.parametrize(
    "enabled,algorithm,encoded,consecutive,bad",
    [
        (1, "PCE", [80, 67, 69], 3, 0),
        (1, "NBF", [78, 66, 70], 3, 0),
        (1, "SAFEET", [83, 65, 70, 69, 69, 84], 3, 0),
        (0, "PCE", [80, 67, 69], 3, 0),
    ],
)
def test_fapi_exports_authored_stopping_fields(
    tmp_path: Path,
    enabled: int,
    algorithm: str,
    encoded: list[int],
    consecutive: int,
    bad: int,
) -> None:
    from aerial_lls.artifacts.pusch_fapi import write_pusch_fapi_core
    from aerial_lls.pusch.workflow import PuschCasePlan
    from aerial_lls.runtime import ExecutionPolicy

    manifest = gentv_manifest(7208)
    manifest["configuration"]["simulation"]["alg"].update(
        {
            "LDPC_enableEarlyTerm": enabled,
            "LDPC_earlyTermAlg": algorithm,
            "LDPC_earlyTerm_NBF_num_consecutive_itr": 3,
            "LDPC_earlyTerm_SAFEET_badItrThres": 0,
        }
    )
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    plan = PuschCasePlan(
        config,
        ExecutionPolicy(
            device="cpu",
            fidelity="exact",
            precision="fp64",
            mode="eager",
            noise_backend="threefry",
        ),
    )
    try:
        result = plan.run(None)
        path = write_pusch_fapi_core(tmp_path / "fapi.h5", config, result)
    finally:
        plan.close()
    with h5py.File(path) as artifact:
        fields = artifact["Alg_Config"][0]
        assert fields["LDPC_enableEarlyTerm"] == enabled
        np.testing.assert_array_equal(fields["LDPC_earlyTermAlg"], encoded)
        assert fields["LDPC_earlyTerm_NBF_num_consecutive_itr"] == consecutive
        assert fields["LDPC_earlyTerm_SAFEET_badItrThres"] == bad


@pytest.mark.gpu
@pytest.mark.parametrize("enabled", [0, 1])
def test_same_group_users_apply_and_export_ldpc_policy(
    tmp_path: Path, enabled: int
) -> None:
    from aerial_lls.artifacts import write_pusch_gnb_core_multi
    from aerial_lls.pusch import PuschMultiUePlan
    from aerial_lls.pusch.receiver import _ldpc_iteration_limit
    from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
        _case_configs,
        _manifest,
    )
    from aerial_lls.runtime import ExecutionPolicy

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    manifest = _manifest(7851)
    manifest["configuration"]["simulation"]["alg"].update(
        LDPC_enableEarlyTerm=enabled,
        LDPC_earlyTermAlg="NBF",
        LDPC_earlyTerm_NBF_num_consecutive_itr=3,
    )
    configs = _case_configs(manifest)
    plan = PuschMultiUePlan(
        configs,
        ExecutionPolicy(
            device="cuda:0",
            fidelity="exact",
            precision="fp64",
            mode="eager",
            noise_backend="threefry",
        ),
    )
    try:
        result = plan.run(None)
        assert len(result.group_frontends) == 1
        assert len(result.users) == 4
        path = write_pusch_gnb_core_multi(tmp_path / "gnb.h5", configs, result)
        with h5py.File(path) as artifact:
            for index, (config, user) in enumerate(zip(configs, result.users)):
                assert torch.equal(user.receiver.decoded_transport_block, user.payload)
                assert int(user.receiver.transport_block_error) == 0
                expected = 3 if enabled else _ldpc_iteration_limit(config)
                counts = user.receiver.trace["ldpc_iterations"]
                assert torch.all(counts == expected)
                np.testing.assert_array_equal(
                    artifact["reference_ldpcNumItr"][
                        : counts.shape[0], index : index + 1
                    ],
                    counts.cpu().numpy(),
                )
    finally:
        plan.close()
