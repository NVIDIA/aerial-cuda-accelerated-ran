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


from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
import torch

from aerial_sls.feedback.process import (
    CsiDirection,
    CsiFeedbackReport,
    CsiSource,
    SchedulerReport,
)

COMPLEX = torch.complex64
REAL = torch.float32


def _report(
    *,
    source: CsiSource = "srs",
    measured_direction: CsiDirection = "ul",
) -> CsiFeedbackReport:
    channel = torch.tensor(
        [
            [1.0 + 0.5j, 0.2 - 0.1j],
            [0.3 + 0.7j, -0.4 + 0.6j],
            [0.8 - 0.2j, 0.5 + 0.9j],
        ],
        dtype=COMPLEX,
    )
    precoder = torch.tensor([[1.0 + 0.0j], [0.0 + 0.0j]], dtype=COMPLEX)
    return CsiFeedbackReport(
        source=source,
        measured_direction=measured_direction,
        updated_slot=5,
        channel_estimate=channel,
        reported_precoder=precoder,
        effective_channel=channel @ precoder,
        reported_rank=torch.tensor([1.0], dtype=REAL),
    )


def _sounded_report() -> tuple[CsiFeedbackReport, torch.Tensor]:
    """An SRS report in the layout consumers index, plus its channel.

    ``_report`` keeps its channel as a bare matrix, which is fine for the
    direct branch because that one only repackages tensors. The reciprocal
    branch has to know which axis holds ports, so it needs the real
    ``(port, layer, PRB, allocation)`` shape.
    """
    channel = torch.tensor(
        [
            [1.0 + 0.5j, 0.2 - 0.1j],
            [0.3 + 0.7j, -0.4 + 0.6j],
            [0.8 - 0.2j, 0.5 + 0.9j],
        ],
        dtype=COMPLEX,
    )
    u, sv, vh = torch.linalg.svd(channel, full_matrices=False)
    rank = 1
    # (port, layer) -> (port, layer, one PRB, one allocation)
    vectors = vh.mH[:, :rank][..., None, None]
    beams = (u[:, :rank] * sv[:rank])[..., None, None]
    return (
        CsiFeedbackReport(
            source="srs",
            measured_direction="ul",
            updated_slot=5,
            channel_estimate=None,
            reported_precoder=vectors,
            effective_channel=beams,
            reported_rank=torch.tensor([1.0], dtype=REAL),
            singular_values=(sv[:rank])[..., None, None],
            singular_vectors=vectors,
            singular_channel=beams,
        ),
        channel,
    )


def test_direct_report_conversion_reuses_native_tensors() -> None:
    report = _report(source="srs", measured_direction="ul")
    converted = SchedulerReport.from_report(report, direction="ul")
    assert converted.reported_precoder is report.reported_precoder
    assert converted.effective_channel is report.effective_channel
    assert converted.reported_rank is report.reported_rank


def _sounding(ranks: tuple[float, ...] = (1.0, 2.0)) -> CsiFeedbackReport:
    """A sounding report: factors for every layer, no masked pair beside them.

    Laid out ``(port, layer, PRB, allocation)`` with two of each, so one
    allocation reports rank 1 while the other reports rank 2 — a trim, if the
    conversion still made one, would bite in one column and not the other.
    """
    shape = (2, 2, 2, len(ranks))
    step = torch.arange(1, 1 + 2 * 2 * 2 * len(ranks), dtype=REAL).reshape(shape)
    return CsiFeedbackReport(
        source="srs",
        measured_direction="ul",
        updated_slot=5,
        channel_estimate=None,
        reported_rank=torch.tensor(ranks, dtype=REAL),
        singular_vectors=(step + 1j * step).to(COMPLEX),
        singular_channel=(step - 1j * step).to(COMPLEX),
    )


def test_a_sounding_hands_its_factors_over_as_candidates() -> None:
    """The same-direction view is the stored factor itself, every layer of it.

    Conversion used to trim these to ``reported_rank``, which made one dataclass
    mean two things: the reciprocal view retained the layers a sounding declined
    while the same-direction view dropped them. Reading two layers off a rank-1
    allocation is the whole point of storing factors, so neither direction trims
    now. Identity rather than equality, because a copy here would be a per-slot
    allocation over the whole UE set to no purpose.
    """
    report = _sounding()
    converted = SchedulerReport.from_report(report, direction="ul")

    assert converted.reported_precoder is report.singular_vectors
    assert converted.effective_channel is report.singular_channel

    # The allocation that reported rank 1 still describes its second layer.
    assert int(report.reported_rank[0]) == 1
    assert converted.reported_precoder[:, 1:, :, 0].count_nonzero()
    assert converted.effective_channel is not None
    assert converted.effective_channel[:, 1:, :, 0].count_nonzero()


def test_both_directions_retain_the_layers_the_sounding_declined() -> None:
    """One dataclass, one rule about what its precoder holds.

    The regression worth guarding is the asymmetry rather than either side of
    it: the reciprocal view retained declined layers from the start while the
    same-direction view trimmed them, so nothing about the type told a consumer
    which of the two it had been handed.
    """
    report = _sounding(ranks=(1.0, 1.0))

    for direction in ("ul", "dl"):
        view = SchedulerReport.from_report(report, direction=direction)
        assert view.reported_precoder[:, 1:].count_nonzero(), direction
        assert view.effective_channel is not None
        assert view.effective_channel[:, 1:].count_nonzero(), direction


def test_a_sounding_keeps_its_factors_unmasked_through_conversion() -> None:
    """Converting must not mask in place: the stored factors are still every layer."""
    report = _sounding(ranks=(1.0, 1.0))
    assert report.singular_vectors is not None
    before = report.singular_vectors.clone()
    SchedulerReport.from_report(report, direction="ul")

    assert torch.equal(report.singular_vectors, before)
    assert report.singular_vectors[:, 1:].count_nonzero()


def test_conversion_names_a_report_carrying_no_precoder_at_all() -> None:
    report = CsiFeedbackReport(
        source="srs",
        measured_direction="ul",
        updated_slot=5,
        channel_estimate=None,
        reported_rank=torch.tensor([1.0], dtype=REAL),
    )
    with pytest.raises(ValueError, match="neither a reported precoder"):
        SchedulerReport.from_report(report, direction="ul")


def test_ideal_reciprocal_conversion_inverts_the_sounding() -> None:
    """``H = U S V^H`` measured one way means ``H^T = conj(V) S conj(U)^H``.

    So the precoder is ``conj(U)`` and the effective channel ``conj(V) S``, and
    applying the reciprocal channel to the former must reproduce the latter.
    """
    report, channel = _sounded_report()
    converted = SchedulerReport.from_report(report, direction="dl")

    assert converted.direction == "dl"
    assert converted.reported_sinr is None
    # Ports at -4, as every consumer indexes them.
    precoder = converted.reported_precoder.permute(3, 2, 0, 1)
    assert converted.effective_channel is not None
    effective = converted.effective_channel.permute(3, 2, 0, 1)
    assert precoder.shape[-2] == channel.shape[0], "precoder spans the sounding's receive ports"
    assert effective.shape[-2] == channel.shape[1], "effective channel spans the other end"

    torch.testing.assert_close(
        channel.transpose(-2, -1) @ precoder, effective, rtol=1e-6, atol=1e-7
    )


def test_reciprocal_conversion_without_factors_names_the_source() -> None:
    """A report whose generator stored no factors cannot be viewed the other way.

    ``_report`` is exactly that case, so it stands in for any source — CSI-RS
    today — whose generator does not retain an SVD.
    """
    with pytest.raises(NotImplementedError, match="'srs'.*SVD factors"):
        SchedulerReport.from_report(_report().persisted(), direction="dl")


def test_report_metadata_is_immutable() -> None:
    report = _report()

    with pytest.raises(FrozenInstanceError):
        report.updated_slot = 8  # ty: ignore[invalid-assignment] - Exercise frozen report protection.


@pytest.mark.parametrize("source", ["foo", ""])
def test_report_rejects_unknown_source(source: CsiSource) -> None:
    with pytest.raises(ValueError, match="unsupported CSI source"):
        _report(source=source)


@pytest.mark.parametrize("direction", ["sideways", ""])
def test_report_rejects_unknown_measured_direction(direction: CsiDirection) -> None:
    with pytest.raises(ValueError, match="unsupported CSI direction"):
        _report(measured_direction=direction)


def test_conversion_rejects_unknown_direction() -> None:
    with pytest.raises(ValueError, match="unsupported CSI direction"):
        SchedulerReport.from_report(_report(), direction="sideways")  # ty: ignore[invalid-argument-type] - Exercise invalid direction validation.


def test_conversion_rejects_unknown_reciprocity() -> None:
    with pytest.raises(ValueError, match="unsupported reciprocity mode"):
        SchedulerReport.from_report(_report(), direction="dl", reciprocity="calibrated")  # ty: ignore[invalid-argument-type] - Exercise unsupported reciprocity validation.
