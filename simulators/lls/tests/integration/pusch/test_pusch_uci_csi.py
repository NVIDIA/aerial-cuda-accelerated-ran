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

"""Frozen LLS equivalence checks for CSI-on-PUSCH control and coding."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import torch

from aerial_lls.artifacts.pusch import _padded_fapi_v3_csi2_fields
from aerial_lls.fec.uci.polar import encode_uci_polar
from aerial_lls.fec.uci.polar_decoder import (
    decode_uci_polar,
    decode_uci_polar_batch,
    prepare_uci_polar_decoder,
)
from aerial_lls.pusch import PuschCaseConfig, performance_case_config
from aerial_lls.pusch.uci import (
    apply_csi_rank_bits,
    calculate_uci_segment_lengths,
    configured_receiver_csi2_bit_length,
    decode_uci,
    decode_uci_batch,
    effective_harq_ack_bit_length,
    encode_uci,
    prepare_uci_route,
)
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import _manifest


def test_tc7625_uci_lengths_and_route_match_lls() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7625))
    assert calculate_uci_segment_lengths(config) == (0, 40, 704, 0, 4288)
    route = prepare_uci_route(config, device=torch.device("cpu"))
    assert route is not None
    assert route.csi1_indices.numel() == 704
    assert route.ulsch_indices.numel() == 4288
    assert route.ulsch_puncture_indices.numel() == 40
    assert hashlib.sha256(route.gather_indices.numpy().tobytes()).hexdigest() == (
        "d84b567419777c3cc00eedba49211fc1f00aed4370e0b4ba57191360be2340ff"
    )


def test_tc7625_polar_encoding_matches_lls() -> None:
    payload = (torch.arange(100, dtype=torch.uint8) * 7 + 3) % 2
    encoded = encode_uci(payload, 704).to(torch.uint8)
    assert encoded.shape == (704, 1)
    assert hashlib.sha256(encoded.numpy().tobytes()).hexdigest() == (
        "e6565d56e83600f5ec0c3fd296858b44c5615f8dbacbee288c3f5a00a474aa41"
    )


def test_tc7052_polar_decoder_roundtrip_matches_gpu_csi_dimensions() -> None:
    config = performance_case_config(7052)
    route = prepare_uci_route(config, device=torch.device("cpu"))
    assert route is not None
    assert route.csi1_rate_matched_bits == 296
    payload = (torch.arange(20, dtype=torch.uint8) * 5 + 1) % 2
    encoded = encode_uci(
        payload,
        route.csi1_rate_matched_bits,
        config.coding.modulation_order,
    ).reshape(-1)
    llrs = (1 - 2 * encoded.to(torch.float64)) * 20
    decoded, confidence = decode_uci(
        llrs, payload.numel(), config.coding.modulation_order
    )
    torch.testing.assert_close(decoded, payload)
    assert confidence.item() == 1.0


def test_batched_polar_decoder_matches_independent_scalar_lists() -> None:
    batch_size, payload_bits, encoded_bits = 5, 22, 256
    payloads = torch.stack(
        [
            (torch.arange(payload_bits, dtype=torch.uint8) + row) % 2
            for row in range(batch_size)
        ]
    )
    llrs = torch.stack(
        [
            (
                1
                - 2
                * encode_uci_polar(payload, encoded_bits).reshape(-1).to(torch.float64)
            )
            * 10
            for payload in payloads
        ]
    )
    prepared = prepare_uci_polar_decoder(payload_bits, encoded_bits, device="cpu")
    batch_payloads, batch_errors = decode_uci_polar_batch(
        llrs,
        payload_bits,
        encoded_bits,
        prepared=prepared,
    )
    scalar = [
        decode_uci_polar(
            row,
            payload_bits,
            encoded_bits,
            prepared=prepared,
        )
        for row in llrs
    ]
    torch.testing.assert_close(
        batch_payloads,
        torch.stack([payload.reshape(-1) for payload, _error in scalar]),
    )
    torch.testing.assert_close(
        batch_errors, torch.stack([error for _payload, error in scalar])
    )


def test_batched_uci_decoders_match_scalar_paths() -> None:
    for payload_bits, encoded_bits in ((1, 48), (2, 20), (5, 48), (20, 296)):
        payloads = torch.stack(
            [
                (torch.arange(payload_bits, dtype=torch.uint8) + row) % 2
                for row in range(4)
            ]
        )
        llrs = torch.stack(
            [
                (
                    1
                    - 2
                    * encode_uci(payload, encoded_bits, 4).reshape(-1).to(torch.float64)
                )
                * 10
                for payload in payloads
            ]
        )
        batched, _confidence = decode_uci_batch(llrs, payload_bits, modulation_order=4)
        scalar = torch.stack(
            [decode_uci(row, payload_bits, modulation_order=4)[0] for row in llrs]
        )
        torch.testing.assert_close(batched, scalar)


def test_all_pending_csi_case_lengths_are_frozen() -> None:
    expected = {
        7528: (484, 0, 212, 152, 84328),
        7555: (1652, 0, 680, 0, 14516),
        7587: (52, 52, 37388, 0, 0),
        7599: (968, 0, 304, 152, 83752),
        7600: (968, 0, 304, 726, 83178),
        7623: (968, 0, 304, 938, 82966),
        7624: (968, 0, 304, 242, 83662),
        7625: (0, 40, 704, 0, 4288),
    }
    for case_id, lengths in expected.items():
        config = PuschCaseConfig.from_semantic_manifest(_manifest(case_id))
        assert calculate_uci_segment_lengths(config) == lengths


def test_tc7587_promotes_absent_harq_and_routes_all_uci_on_gpu() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7587))
    assert effective_harq_ack_bit_length(config) == 2
    assert effective_harq_ack_bit_length(replace(config, harq_ack_bit_length=1)) == 2
    route = prepare_uci_route(config, device=torch.device("cpu"))
    assert route is not None
    assert route.harq_indices.numel() == 52
    assert route.csi1_indices.numel() == 37388
    assert route.ulsch_indices.numel() == 0


def test_tc7502_one_bit_harq_restores_punctured_ulsch_route() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7502))
    assert config.harq_ack_bit_length == 1
    assert config.csi_part2_bit_length == 0
    assert calculate_uci_segment_lengths(config) == (98, 194, 304, 0, 84872)
    route = prepare_uci_route(config, device=torch.device("cpu"))
    assert route is not None
    assert route.harq_indices.numel() == 98
    assert route.csi1_indices.numel() == 304
    assert route.ulsch_indices.numel() == 84872
    assert route.ulsch_puncture_indices.numel() == 98


def test_tc7520_absent_harq_zeroes_reserved_csi2_llrs() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7520))
    route = prepare_uci_route(config, device=torch.device("cpu"))
    assert route is not None
    assert route.csi2_indices.numel() == 81494
    assert route.csi2_puncture_indices.numel() == 214


def test_tc7561_legacy_csi2_length_is_derived_from_rank() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7561))
    assert config.pdu_bitmap == 35
    assert config.csi_rank == 1
    assert config.csi_part2_bit_length == 5


def test_graph_receiver_csi2_length_is_fixed_by_configured_rank() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7561))
    assert configured_receiver_csi2_bit_length(config) == 5
    assert configured_receiver_csi2_bit_length(replace(config, csi_rank=2)) == 5
    assert configured_receiver_csi2_bit_length(replace(config, csi_rank=3)) == 4
    assert configured_receiver_csi2_bit_length(replace(config, csi_rank=4)) == 4


def test_tc7568_one_bit_harq_preserves_full_csi2_receive_buffer() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7568))
    assert calculate_uci_segment_lengths(config) == (60, 108, 492, 50052, 0)
    route = prepare_uci_route(config, device=torch.device("cpu"))
    assert route is not None
    assert route.harq_indices.numel() == 60
    assert route.csi2_indices.numel() == 50052
    assert route.csi2_puncture_indices.numel() == 60


def test_tc7590_mapping_b_zero_harq_routes_first_reserved_re_to_sch() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7590))
    route = prepare_uci_route(config, device=torch.device("cpu"))
    assert route is not None
    assert route.ulsch_indices.numel() == 37344
    assert route.ulsch_indices[:4].tolist() == [4, 5, 6, 7]
    assert route.ulsch_puncture_indices.numel() == 44


def test_tc7594_mapping_b_one_bit_harq_punctures_full_reserved_csi2() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7594))
    route = prepare_uci_route(config, device=torch.device("cpu"))
    assert route is not None
    assert route.csi2_indices.numel() == 37340
    assert route.csi2_puncture_indices.numel() == 52


def test_lls_sch_workspace_routes_cover_punctured_and_cdm1_uci() -> None:
    expected = {
        7550: (
            648,
            "26d3b13af0b13b9fe4b8f6d59bb14346021e13eb8ca905627d80690c2ccbfc84",
            "26d3b13af0b13b9fe4b8f6d59bb14346021e13eb8ca905627d80690c2ccbfc84",
        ),
        7553: (
            1440,
            "c9f0c51a86d4c9f0c4c3c4d58f37829d60e88c49c68416aa4a1315c7b759278b",
            "a5ce472bb8b5d6fd0f3596fc88673c9e49aeb0ae1dfe2a27473e7661d2ae23d7",
        ),
        7586: (
            336,
            "a6a3f1a8c1baa3a3536451324e2571294b60ffbd900e4e713a18821a1f3fa8dc",
            "85e913b12391ebf6fa3d17b651993415b3c6bd80fa612f2adf7a9fd44202c2ba",
        ),
    }
    for case_id, (length, source_hash, destination_hash) in expected.items():
        config = PuschCaseConfig.from_semantic_manifest(_manifest(case_id))
        route = prepare_uci_route(config, device=torch.device("cpu"))
        assert route is not None
        assert route.sch_length == length
        assert (
            hashlib.sha256(route.sch_source_indices.numpy().tobytes()).hexdigest()
            == source_hash
        )
        assert (
            hashlib.sha256(route.sch_destination_indices.numpy().tobytes()).hexdigest()
            == destination_hash
        )


def test_tc7532_uses_lls_crc_failure_polar_list_length() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest(7532))
    assert config.receiver.uci_list_length == 1


def test_fapi_v3_csi_part2_descriptors_match_lls() -> None:
    expected = {
        7599: ((0,), (1,), (0,), (2,), (0,), 5),
        7600: (
            (0, 0, 0, 0),
            (1, 1, 1, 1),
            (0, 2, 4, 6),
            (2, 2, 2, 2),
            (0, 2, 1, 3),
            18,
        ),
        7623: ((1,), (2,), (3, 7), (1, 2), (1, 2), 20),
        7624: ((0, 2), (1, 1), (0, 6), (2, 2), (0, 3), 8),
    }
    for case_id, values in expected.items():
        config = PuschCaseConfig.from_semantic_manifest(_manifest(case_id))
        assert config.csi2_fapi_v3_enabled
        assert (
            config.csi2_map_indices,
            config.csi2_part1_parameter_counts,
            config.csi2_parameter_offsets,
            config.csi2_parameter_sizes,
            config.csi2_parameter_values,
            config.csi_part2_bit_length,
        ) == values


def test_fapi_v3_csi_part2_descriptors_use_fixed_report_stride() -> None:
    expected = {
        7600: (
            [1, 1, 1, 1, *([0] * 12)],
            [2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, *([0] * 51)],
            [0, 0, 0, 0, 2, 0, 0, 0, 4, 0, 0, 0, 6, *([0] * 51)],
            [0] * 16,
        ),
        7624: (
            [1, 1, *([0] * 14)],
            [2, 0, 0, 0, 2, *([0] * 59)],
            [0, 0, 0, 0, 6, *([0] * 59)],
            [0, 2, *([0] * 14)],
        ),
    }
    for case_id, fields in expected.items():
        config = PuschCaseConfig.from_semantic_manifest(_manifest(case_id))
        assert _padded_fapi_v3_csi2_fields(config) == fields


def test_fapi_v3_csi_part1_selector_fields_match_lls() -> None:
    cases = {
        7599: (
            [0, 1, 1, 1, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 0, 1, 0, 1, 0, 0],
        ),
        7600: (
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 1, 1, 1, 0, 0],
        ),
        7623: (
            [0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 0, 1, 0, 0],
        ),
        7624: (
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
        ),
    }
    for case_id, (raw, expected) in cases.items():
        config = PuschCaseConfig.from_semantic_manifest(_manifest(case_id))
        actual = apply_csi_rank_bits(torch.tensor(raw, dtype=torch.uint8), config)
        assert actual.tolist() == expected
