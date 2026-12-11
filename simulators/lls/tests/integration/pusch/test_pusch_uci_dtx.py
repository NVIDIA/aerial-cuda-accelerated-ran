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


"""Source-derived short-UCI confidence and DTX regressions from UL109."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.catalogs.mixed_uplink.model import build_ulmix_case_config
from aerial_lls.pusch.indications import receiver_uci_output
from aerial_lls.pusch.uci import decode_uci, decode_uci_batch

# Frozen MATLAB UL109/9081 UE3 reference_harqLLRs3 and decoded HARQ payload.
# Source FecRmObj metric=57.612060546875; normalized, QAM-scaled confidence
# is 0.5266636911807845, below the 8-LLR/4-bit threshold 0.5656854249492381.
HARQ_9081 = [
    -3.35546875,
    -12.7109375,
    -8.921875,
    0.432373046875,
    5.47265625,
    -25.015625,
    -16.1875,
    3.359375,
]


def test_rm_decoder_reports_actual_normalized_confidence() -> None:
    llrs = torch.tensor(HARQ_9081, dtype=torch.float64)
    bits, confidence = decode_uci(llrs, 4, modulation_order=4)
    assert bits.tolist() == [1, 0, 0, 1]
    assert confidence.item() == pytest.approx(0.5266636911807845, abs=1e-14)
    batch_bits, batch_confidences = decode_uci_batch(llrs[None], 4, modulation_order=4)
    assert batch_bits.tolist() == [[1, 0, 0, 1]]
    assert batch_confidences.item() == pytest.approx(0.5266636911807845, abs=1e-14)


def test_low_confidence_rm_harq_projects_to_dtx_instead_of_success() -> None:
    config = build_ulmix_case_config(9081).pusch[3]
    bits, confidence = decode_uci(torch.tensor(HARQ_9081, dtype=torch.float64), 4, 4)
    result = SimpleNamespace(
        receiver=SimpleNamespace(
            effective_csi_part2_bit_length=0,
            trace={
                "decoded_harq_payload": bits,
                "harq_confidence": confidence,
                "noise_variance": torch.tensor([0.01]),
            },
        )
    )
    output = receiver_uci_output(config, result)
    assert output["statuses"][0] == 3
    assert output["dtxs"].tolist() == [1, 0, 0]


@pytest.mark.parametrize(
    "enabled, threshold_scale, confidence, expected",
    [
        (True, 1.0, 0.199, 3),
        (True, 1.0, 0.2, 4),
        (True, 2.0, 0.3, 3),
        (False, 1.0, 0.0, 0),
    ],
)
def test_single_bit_uci_uses_authored_dtx_mode_and_scaled_threshold(
    enabled: bool, threshold_scale: float, confidence: float, expected: int
) -> None:
    base = build_ulmix_case_config(9081).pusch[3]
    config = replace(
        base,
        harq_ack_bit_length=1,
        csi_part1_bit_length=0,
        receiver=replace(
            base.receiver, uci_dtx_enabled=enabled, uci_dtx_threshold=threshold_scale
        ),
    )
    result = SimpleNamespace(
        receiver=SimpleNamespace(
            effective_csi_part2_bit_length=0,
            trace={
                "decoded_harq_payload": torch.tensor([0], dtype=torch.uint8),
                "harq_confidence": torch.tensor(confidence, dtype=torch.float64),
                "noise_variance": torch.tensor([0.01]),
            },
        )
    )
    output = receiver_uci_output(config, result)
    assert output["statuses"][0] == expected
    assert output["dtxs"][0] == int(expected == 3)


@pytest.mark.parametrize("confidence, status", ((0.79, 3), (0.8, 4), (1.0, 4)))
def test_zero_allocated_rm_bits_use_matlab_infinite_threshold_cap(
    confidence: float, status: int
) -> None:
    from aerial_lls.pusch import PuschCaseConfig
    from aerial_lls.pusch.gentv_catalog import gentv_manifest
    from aerial_lls.pusch.indications import _resolve_uci_detection_statuses

    base = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7208))
    config = replace(
        base, harq_ack_bit_length=4, csi_part1_bit_length=100, csi_part2_bit_length=4
    )
    statuses = _resolve_uci_detection_statuses(
        config, (4, 100, 4), (1.0, 1.0, confidence), 0.01
    )
    assert statuses == [4, 1, status]
