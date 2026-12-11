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

"""Periodic feedback timing."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import torch

from .config import Csi

CsiSource = Literal["csirs", "srs", "perfect"]

# Updates are keyed first by feedback source, then by global UE ID.
type _FeedbackUpdates = dict[str, dict[int, CsiFeedbackReport]]
CsiDirection = Literal["dl", "ul"]
ReciprocityMode = Literal["ideal"]

_SOURCES = {"csirs", "srs", "perfect"}
_DIRECTIONS = {"dl", "ul"}

_DEFAULT_SLOT_TYPES = {
    "csirs": ("D",),
    "srs": ("U",),
    "perfect": ("D", "U"),
}


def normalize_csi_processes(value: Csi | Sequence[Csi]) -> tuple[Csi, ...]:
    """Return an immutable, non-empty set of uniquely named CSI processes."""
    processes = (value,) if isinstance(value, Csi) else tuple(value)
    if not processes:
        raise ValueError("at least one CSI feedback process is required")
    if not all(isinstance(process, Csi) for process in processes):
        raise TypeError("csi must contain only Csi instances")
    sources = [process.type for process in processes]
    if len(sources) != len(set(sources)):
        raise ValueError("at most one feedback process per CSI source is supported")
    return processes


@dataclass(frozen=True)
class FeedbackProcess:
    """Resolved timing for one CSI source."""

    source: CsiSource
    max_rank: int
    period_slots: int
    offset_slots: int
    slot_types: tuple[str, ...]
    cqi_granularity: str = "per_allocation"

    @classmethod
    def from_config(
        cls,
        csi: Csi,
        *,
        slot_duration: float,
        frame: tuple[str, ...],
        default_cqi_granularity: str = "per_allocation",
    ) -> FeedbackProcess:
        """Resolve a CSI process against a slot frame.

        `default_cqi_granularity` supplies the form the consuming algorithm wants
        when the config leaves `cqi_granularity` unset. The mapping from algorithm
        to form belongs to the caller: this layer cannot see the scheduler.
        """
        exact_period = csi.availability_rate_ms * 1e-3 / slot_duration
        period = round(exact_period)
        if exact_period < 1:
            raise NotImplementedError("sub-slot feedback periodicity is not implemented")
        if not math.isclose(exact_period, period, rel_tol=0, abs_tol=1e-9):
            raise ValueError("feedback periodicity must be a whole number of slots")

        eligible = tuple(csi.slot_types or _DEFAULT_SLOT_TYPES[csi.type])
        cycle_occasions = len(frame) // math.gcd(period, len(frame))

        def phase_is_valid(offset: int) -> bool:
            return all(
                frame[(offset + occurrence * period) % len(frame)] in eligible
                for occurrence in range(cycle_occasions)
            )

        if csi.offset_slots is None:
            candidates = dict.fromkeys(
                slot % period for slot, slot_type in enumerate(frame) if slot_type in eligible
            )
            offset = next((candidate for candidate in candidates if phase_is_valid(candidate)), -1)
            if offset < 0:
                raise ValueError(f"no schedulable slot phase exists for {csi.type}")
        else:
            offset = csi.offset_slots % period
            if not phase_is_valid(offset):
                raise ValueError("feedback occasion lands on an incompatible slot type")

        granularity = "per_allocation"
        if csi.type == "csirs":
            granularity = csi.cqi_granularity or default_cqi_granularity
        source = _validate_source(csi.type)
        return cls(source, csi.max_rank, period, offset, eligible, granularity)

    def is_due(self, slot: int, slot_type: str) -> bool:
        """Return whether a zero-based slot is a feedback occasion."""
        return slot_type in self.slot_types and (slot - self.offset_slots) % self.period_slots == 0


@dataclass(frozen=True)
class CsiFeedbackReport:
    """Persistent source-native CSI report emitted by a feedback generator.

    ``singular_values`` is indexed ``(rank, PRB within the allocation,
    allocation)``, and so is ``reported_sinr`` on an uplink report. The other
    tensors prepend a port axis — transmit ports for ``reported_precoder`` and
    ``singular_vectors``, receive ports for ``effective_channel`` and
    ``singular_channel``. The batched generators prepend a UE axis to all of
    them.

    A downlink report carries a trailing axis of candidate ranks instead, entry
    ``r - 1`` holding the report for ``r`` layers: ``reported_sinr`` is
    ``(layer, allocation, candidate_rank)`` and ``reported_precoder`` is
    ``(port, layer, allocation, candidate_rank)``. Its SINR is averaged over the
    allocation's subcarriers, so it has no PRB axis. That layout follows the
    measured direction rather than the source — `csirs.py` emits it for
    ``"csirs"``, ``"srs"`` and ``"perfect"`` alike — while how much of the axis
    is filled follows the source: the SVD branches score every rank and fill
    every column, the codebook branch scores only the rank it reports and
    leaves the rest at their zero initialization. For codebook feedback, read
    column ``reported_rank - 1``; the other columns contain no reported SINR.
    An uplink sounding also retains SINR only for its reported rank, without a
    separate axis of candidate ranks. Adjusting either of these reports to
    another rank requires a model of how SINR changes with the layer count.

    ``reported_rank`` has no single layout either. A sounding scores every
    allocation, so the scalar uplink generator reports ``(allocation,)`` and the
    batched one ``(UE, allocation)``. A downlink codebook report chooses one
    rank for the whole band, so it is 0-dim. The downlink SVD branches report
    the configured cap rather than a decision, and spell it both ways —
    ``(allocation,)`` for ``"srs"`` and 0-dim for ``"perfect"``.
    `merge_reports` stacks a per-UE report, so a 0-dim rank reaches a scheduler
    as ``(UE,)`` and the rest as ``(UE, allocation)``. Index the field by source
    rather than by axis position; a consumer combining sources has to normalize
    the two first.

    ``reported_sinr`` and ``singular_values`` are masked past ``reported_rank``
    or not by the same rule that decides which of the other fields a generator
    fills — on a downlink report each candidate rank's column is filled to that
    rank instead. The mask records the rank decision; the ``singular_*`` fields
    describe the channel, so they are filled for every layer. A rank-1 UE still
    reports its second singular value, and a consumer comparing the leading two
    sees both rather than a zero.

    A generator fills **one** of the two representations, never both, because
    the masked one is the unmasked one zeroed past ``reported_rank`` — storing
    both would persist the same prefix twice, and every retained snapshot would
    carry the duplicate again. Which one it fills says what the source knows:

    - A codebook source reports a choice, so it fills ``reported_precoder``
      (and ``effective_channel``). Nothing derives a PMI, so it is stored.
    - A sounding source measures a channel, so it fills ``singular_vectors``
      and ``singular_channel`` out to every layer. `SchedulerReport.from_report`
      carries them to every layer in both directions, so a policy may ask for a
      layer this source did not choose.

    ``singular_vectors`` therefore holds what ``reported_precoder`` would have
    held, out to every layer rather than to the reported rank, and
    ``singular_channel`` is the channel resolved onto those vectors — the left
    singular vectors scaled by ``singular_values``. Normalizing a layer's
    columns recovers that beam at the measuring end without dividing by a value
    the caller has not chosen to use.
    """

    source: CsiSource
    measured_direction: CsiDirection
    updated_slot: int
    channel_estimate: torch.Tensor | None
    reported_rank: torch.Tensor
    reported_precoder: torch.Tensor | None = None
    reported_sinr: torch.Tensor | None = None
    effective_channel: torch.Tensor | None = None
    singular_values: torch.Tensor | None = None
    singular_vectors: torch.Tensor | None = None
    singular_channel: torch.Tensor | None = None

    def __post_init__(self) -> None:
        """Validate the report source and measured direction."""
        _validate_source(self.source)
        _validate_direction(self.measured_direction)

    def persisted(self) -> CsiFeedbackReport:
        """Return a copy without the generation-only channel estimate."""
        return replace(self, channel_estimate=None)


@dataclass(frozen=True)
class SchedulerReport:
    """Transient directional view of CSI for scheduler scoring.

    Field layouts follow `CsiFeedbackReport`. The precoder and effective channel
    are *candidates*, not a selected view: they carry every layer the source
    generated, in both directions, so a policy taking its rank from one source
    and its beams from another can ask for a layer this source did not choose.

    ``reported_rank`` is accordingly a recommendation and not a decision — the
    rank actually scheduled is recorded separately, as
    ``SchedulerDecisionHistory.rank``. A consumer slices to the rank it means to
    use; RAT 0 slices to ``reported_rank`` and so reads the same numbers either
    way.

    ``reported_sinr`` depends on the candidate rank. A source that retains only
    the selected rank's SINR leaves the other candidates' SINR values unavailable.
    Retained SRS vectors and effective-channel columns are nested: the rank-1
    candidate uses the first column of the rank-2 candidate. A policy borrowing
    a rank from another source therefore borrows that source's SINR with it.
    """

    direction: CsiDirection
    reported_precoder: torch.Tensor
    reported_rank: torch.Tensor
    reported_sinr: torch.Tensor | None = None
    effective_channel: torch.Tensor | None = None
    singular_values: torch.Tensor | None = None

    def __post_init__(self) -> None:
        """Validate the scheduler direction."""
        _validate_direction(self.direction)

    @classmethod
    def from_report(
        cls,
        report: CsiFeedbackReport,
        *,
        direction: CsiDirection,
        reciprocity: ReciprocityMode = "ideal",
    ) -> SchedulerReport:
        """Return a stateless directional scheduler view of ``report``.

        Reciprocal conversion reads the stored SVD factors rather than the channel
        estimate, so it preserves the singular values but not ``reported_sinr``:
        that was measured against the other direction's interference, so the view
        drops it rather than carry a figure that no longer describes the link.

        Reading the factors is what makes the reciprocal view reachable at all:
        `CsiFeedbackReport.persisted` strips the channel estimate, so by the time
        a sounding reaches a scheduler the estimate is gone while the factors
        remain. ``reciprocity`` still names the physical assumption — the
        transpose holds exactly — not where the numbers come from.
        """
        _validate_direction(direction)
        if reciprocity != "ideal":
            raise ValueError(f"unsupported reciprocity mode {reciprocity!r}")
        if direction == report.measured_direction:
            precoder = _candidate_view(report.reported_precoder, report.singular_vectors)
            if precoder is None:
                raise ValueError(
                    f"a {report.source!r} report carries neither a reported precoder "
                    "nor the singular vectors to stand in for one"
                )
            return cls(
                direction,
                precoder,
                report.reported_rank,
                report.reported_sinr,
                _candidate_view(report.effective_channel, report.singular_channel),
                report.singular_values,
            )
        if report.singular_vectors is None or report.singular_channel is None:
            raise NotImplementedError(
                f"reciprocal conversion of a {report.source!r} report needs its SVD factors"
            )
        # For H = U S V^H measured one way, the other way is H^T = conj(V) S conj(U)^H,
        # so the reciprocal precoder is conj(U) and the effective channel conj(V) S.
        # Both come out of the stored factors: `singular_channel` is U S, so its
        # per-layer norms are S. Reading S back that way rather than from
        # `singular_values` keeps the two sides of the product consistent even
        # though the batched generator reaches them by different routes.
        gains = report.singular_channel.norm(dim=-4, keepdim=True)
        tiny = torch.finfo(gains.dtype).tiny
        return cls(
            direction,
            (report.singular_channel / gains.clamp_min(tiny)).conj(),
            report.reported_rank,
            reported_sinr=None,
            effective_channel=report.singular_vectors.conj() * gains,
            singular_values=report.singular_values,
        )


class SchedulerFeedback(Mapping[CsiSource, SchedulerReport]):
    """Every feedback source a scheduler may read in one slot, keyed by source.

    This mapping is the whole feedback interface. A policy wanting the configured
    source indexes it with ``params.dl_report_source``; one combining sources —
    RAT 1 takes its SINR from CSI-RS and its beams from SRS — names each. Holding
    only the mapping is what stops a selected report from drifting away from the
    source it was selected from.
    """

    def __init__(self, reports: Mapping[CsiSource, SchedulerReport] | None = None) -> None:
        """Take a snapshot of ``reports``, rejecting keys that name no source."""
        self._reports: dict[CsiSource, SchedulerReport] = dict(reports or {})
        unknown = sorted(set(self._reports) - _SOURCES)
        if unknown:
            raise ValueError(f"unknown feedback source(s) {', '.join(repr(u) for u in unknown)}")

    @classmethod
    def from_reports(
        cls,
        reports: Mapping[str, CsiFeedbackReport],
        *,
        direction: CsiDirection,
    ) -> SchedulerFeedback:
        """Return the view of a whole feedback store in one direction, converted once.

        This is the batch counterpart to `SchedulerReport.from_report`, and the
        only way a scheduler is given source-native feedback. A process measured
        the other way is carried too, which is the point: a TDD policy takes its
        SINR from CSI-RS and its beams from the SRS sounding, and the sounding is
        measured the other way. That conversion reads the SVD factors a generator
        retains past `CsiFeedbackReport.persisted`, so a source whose generator
        stores none raises rather than yielding a view built on nothing.

        Converting every source makes the mapping complete, so whichever source a
        policy is configured to read is present by construction.
        """
        _validate_direction(direction)
        return cls(
            {
                _validate_source(source): SchedulerReport.from_report(report, direction=direction)
                for source, report in reports.items()
            }
        )

    def __getitem__(self, source: CsiSource) -> SchedulerReport:
        """The report for one source, or a failure naming what is available."""
        try:
            return self._reports[source]
        except KeyError:
            available = ", ".join(sorted(self._reports)) or "none"
            raise KeyError(f"no {source!r} feedback in this slot; available: {available}") from None

    def __iter__(self) -> Iterator[CsiSource]:
        """Iterate the source names present."""
        return iter(self._reports)

    def __len__(self) -> int:
        """How many sources are present."""
        return len(self._reports)

    def __repr__(self) -> str:
        """Name the sources, not the tensors behind them."""
        return f"{type(self).__name__}({sorted(self._reports)})"


def _validate_source(source: str) -> CsiSource:
    if source not in ("csirs", "srs", "perfect"):
        raise ValueError(f"unsupported CSI source {source!r}")
    return source


def _validate_direction(direction: str) -> None:
    if direction not in _DIRECTIONS:
        raise ValueError(f"unsupported CSI direction {direction!r}")


def _candidate_view(
    stored: torch.Tensor | None,
    factor: torch.Tensor | None,
) -> torch.Tensor | None:
    """Whichever of the two representations the generator filled, unmasked.

    `CsiFeedbackReport` forbids filling both, so this picks the one that is
    there: a codebook source's reported choice, or a sounding's factors. Neither
    is trimmed to ``reported_rank`` — that is what makes the field a candidate
    set, and it is the same tensor the report stores rather than a copy.
    """
    return stored if stored is not None else factor


def _validate_feedback_updates(
    previous: CsiFeedbackReport | None,
    updates: Mapping[int, CsiFeedbackReport],
    source: CsiSource,
    slot: int,
    num_ues: int,
) -> CsiDirection:
    """Validate coverage and per-UE report identity before merging tensors."""
    if not updates:
        raise ValueError("at least one per-UE feedback update is required")
    if previous is None and set(updates) != set(range(num_ues)):
        raise ValueError("initial feedback must cover every UE")
    if previous is not None and previous.source != source:
        raise ValueError(f"cannot update {source} from a {previous.source} report")

    measured_direction = next(iter(updates.values())).measured_direction
    for ue, report in updates.items():
        if ue < 0 or ue >= num_ues:
            raise ValueError(f"UE {ue} is outside a {num_ues}-UE report")
        if report.source != source:
            raise ValueError(f"{source} update contains a {report.source} report")
        if report.measured_direction != measured_direction:
            raise ValueError("feedback updates must share one measured direction")
        if report.updated_slot != slot:
            raise ValueError(f"feedback report slot must be {slot}, got {report.updated_slot}")
    return measured_direction


def _merge_feedback_field(
    previous: CsiFeedbackReport | None,
    updates: Mapping[int, CsiFeedbackReport],
    name: str,
    num_ues: int,
) -> torch.Tensor | None:
    """Stack initial UE values or clone and update the previous field."""
    values = {ue: getattr(report, name) for ue, report in updates.items()}
    if all(value is None for value in values.values()):
        return None if previous is None else getattr(previous, name)
    if any(value is None for value in values.values()):
        raise ValueError(f"feedback field {name} must be present for every updated UE")
    if previous is None:
        return torch.stack([values[ue] for ue in range(num_ues)])
    prior = getattr(previous, name)
    if prior is None:
        raise ValueError(f"feedback field {name} is absent from the previous report")
    merged = prior.clone()
    for ue, value in values.items():
        merged[ue] = value
    return merged


def merge_feedback_reports(
    previous: CsiFeedbackReport | None,
    updates: Mapping[int, CsiFeedbackReport],
    *,
    source: CsiSource,
    slot: int,
    num_ues: int,
) -> CsiFeedbackReport:
    """Merge per-UE updates into one source report.

    Args:
        previous: Previous UE-batched report with the same measured direction
            as the updates, or ``None`` for initial coverage.
        updates: Source-native per-UE reports keyed by zero-based UE index.
        source: CSI source shared by the previous report and all updates.
        slot: Zero-based reporting slot, or ``-1`` for warmup.
        num_ues: Size of the leading UE axis in the merged report.

    Returns:
        CsiFeedbackReport: UE-batched fields with their source-native trailing
        shapes, units, dtype, and device preserved; refreshed tensors are cloned
        and fields omitted by every update retain the previous tensor.

    Raises:
        ValueError: Updates are empty, initial coverage is incomplete, UE or
            report identity is invalid, or optional field presence is inconsistent.
    """
    measured_direction = _validate_feedback_updates(previous, updates, source, slot, num_ues)
    if previous is not None and previous.measured_direction != measured_direction:
        raise ValueError("feedback updates must match the previous measured direction")

    reported_rank = _merge_feedback_field(previous, updates, "reported_rank", num_ues)
    assert reported_rank is not None
    return CsiFeedbackReport(
        source=source,
        measured_direction=measured_direction,
        updated_slot=slot,
        channel_estimate=_merge_feedback_field(previous, updates, "channel_estimate", num_ues),
        reported_precoder=_merge_feedback_field(previous, updates, "reported_precoder", num_ues),
        reported_rank=reported_rank,
        reported_sinr=_merge_feedback_field(previous, updates, "reported_sinr", num_ues),
        effective_channel=_merge_feedback_field(previous, updates, "effective_channel", num_ues),
        singular_values=_merge_feedback_field(previous, updates, "singular_values", num_ues),
        singular_vectors=_merge_feedback_field(previous, updates, "singular_vectors", num_ues),
        singular_channel=_merge_feedback_field(previous, updates, "singular_channel", num_ues),
    )


FeedbackGenerator = Callable[[FeedbackProcess, int], CsiFeedbackReport]


def _generate_report(
    process: FeedbackProcess,
    slot: int,
    generate: FeedbackGenerator,
) -> CsiFeedbackReport:
    report = generate(process, slot)
    if report.source != process.source:
        raise ValueError(f"{process.source} process returned a {report.source} report")
    if report.updated_slot != slot:
        raise ValueError(f"feedback report slot must be {slot}, got {report.updated_slot}")
    return report


def warmup_feedback_reports(
    processes: Iterable[FeedbackProcess],
    generate: FeedbackGenerator,
) -> dict[str, CsiFeedbackReport]:
    """Generate an initial report for every configured source."""
    return {process.source: _generate_report(process, -1, generate) for process in processes}


def due_feedback_processes(
    processes: Iterable[FeedbackProcess],
    slot: int,
    slot_type: str,
) -> tuple[FeedbackProcess, ...]:
    """Return the feedback processes due in one wall-clock slot."""
    return tuple(process for process in processes if process.is_due(slot, slot_type))


def run_due_feedback(
    processes: Iterable[FeedbackProcess],
    reports: MutableMapping[str, CsiFeedbackReport],
    *,
    slot: int,
    slot_type: str,
    generate: FeedbackGenerator,
) -> tuple[CsiSource, ...]:
    """Replace reports due after data processing in one wall-clock slot."""
    updated = []
    for process in due_feedback_processes(processes, slot, slot_type):
        reports[process.source] = _generate_report(process, slot, generate)
        updated.append(process.source)
    return tuple(updated)


__all__ = [
    "CsiDirection",
    "CsiFeedbackReport",
    "CsiSource",
    "FeedbackGenerator",
    "FeedbackProcess",
    "ReciprocityMode",
    "SchedulerFeedback",
    "SchedulerReport",
    "due_feedback_processes",
    "merge_feedback_reports",
    "normalize_csi_processes",
    "run_due_feedback",
    "warmup_feedback_reports",
]
