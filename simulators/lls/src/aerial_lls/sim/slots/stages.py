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

"""Channel-neutral GPU stage products for future mixed-slot composition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from aerial_lls.fronthaul import ContentKind, FronthaulTransfer


@dataclass(frozen=True, slots=True)
class ChannelTxOutput:
    allocation_id: str
    channel: str
    ue_id: str
    regular_grid: torch.Tensor | None = None
    prach_grid: torch.Tensor | None = None
    time_waveform: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class UeComposedSignal:
    ue_id: str
    allocation_ids: tuple[str, ...]
    regular_grid: torch.Tensor | None = None
    prach_grid: torch.Tensor | None = None
    time_waveform: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class RadioLinkOutput:
    link_id: str
    ue_id: str
    regular_grid: torch.Tensor | None = None
    prach_grid: torch.Tensor | None = None
    time_waveform: torch.Tensor | None = None
    channel_truth: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class RuAggregate:
    radio_unit_id: str
    link_ids: tuple[str, ...]
    regular_grid: torch.Tensor | None = None
    prach_grid: torch.Tensor | None = None
    time_waveform: torch.Tensor | None = None
    clean_regular_grid: torch.Tensor | None = None
    clean_prach_grid: torch.Tensor | None = None
    clean_time_waveform: torch.Tensor | None = None
    noise: torch.Tensor | None = None
    fronthaul_transfers: tuple[FronthaulTransfer, ...] = ()


def uplink_fronthaul_transfers(
    *,
    regular_grid: torch.Tensor | None = None,
    prach_grid: torch.Tensor | None = None,
    time_waveform: torch.Tensor | None = None,
) -> tuple[FronthaulTransfer, ...]:
    """Build explicit zero-copy transfers for each populated UL plane."""

    values: list[FronthaulTransfer] = []
    for tensor, plane, axes in (
        (regular_grid, ContentKind.USER, ("subcarrier", "symbol", "antenna")),
        (prach_grid, ContentKind.PRACH, ("sample", "antenna")),
        (time_waveform, ContentKind.USER, ("sample", "antenna")),
    ):
        if tensor is None:
            continue
        selected_axes = (
            axes
            if len(axes) == tensor.ndim
            else tuple(f"axis-{index}" for index in range(tensor.ndim))
        )
        values.append(
            FronthaulTransfer.logical_identity(
                tensor,
                direction="ul",
                content=plane,
                axes=selected_axes,
            )
        )
    return tuple(values)


@dataclass(frozen=True, slots=True)
class ChannelRxInput:
    allocation_id: str
    channel: str
    regular_grid: torch.Tensor | None = None
    prach_grid: torch.Tensor | None = None
    time_waveform: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class ChannelStageContext:
    """Resolved identities required to project one accepted allocation."""

    allocation_id: str
    channel: str
    ue_ids: tuple[str, ...]
    radio_link_ids: tuple[str, ...]
    radio_unit_id: str
    ue_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.allocation_id or not self.channel or not self.radio_unit_id:
            raise ValueError("stage context identities must not be empty")
        if not self.ue_ids or len(self.ue_ids) != len(self.radio_link_ids):
            raise ValueError("stage context requires one radio link per UE")
        if self.ue_indices and len(self.ue_indices) != len(self.ue_ids):
            raise ValueError("stage context UE indices do not match UE identities")


@dataclass(frozen=True, slots=True)
class ChannelStageView:
    """Channel-neutral view over an accepted composite TX/channel/RX run.

    This compatibility projection creates no tensors and performs no numerical
    work.  It is the stable seam used while independently prepared stages are
    extracted behind the same public channel APIs.
    """

    context: ChannelStageContext
    tx_outputs: tuple[ChannelTxOutput, ...]
    link_outputs: tuple[RadioLinkOutput, ...]
    ru_aggregate: RuAggregate
    rx_inputs: tuple[ChannelRxInput, ...]


@dataclass(frozen=True, slots=True)
class DlPduIntent:
    """One ordered compatibility PDU exposed at the typed DL boundary."""

    allocation_id: str
    channel: str
    pdu_index: int
    ue_indices: tuple[int, ...]
    compatibility_pdu: object


@dataclass(frozen=True, slots=True)
class DlDuTransmit:
    """DU-owned ordered PDU intent and composed frequency-domain grid."""

    pdus: tuple[DlPduIntent, ...]
    frequency_grid: torch.Tensor


@dataclass(frozen=True, slots=True)
class DlRuTransmit:
    """RU-owned transmit products after the logical fronthaul boundary."""

    frequency_grid: torch.Tensor
    time_waveform: torch.Tensor | None
    fronthaul: FronthaulTransfer | None = None


@dataclass(frozen=True, slots=True)
class DlRadioLinkOutput:
    """One DL radio-link product before and after receiver noise."""

    ue_index: int
    clean_signal: torch.Tensor | None
    received_signal: torch.Tensor | None
    time_domain: bool


@dataclass(frozen=True, slots=True)
class DlUeRxInput:
    """One UE's accepted receive input and detector-facing PDU inventory."""

    ue_index: int
    clean_signal: torch.Tensor | None
    received_signal: torch.Tensor | None
    pdus: tuple[object, ...]
    time_domain: bool


@dataclass(frozen=True, slots=True)
class DownlinkSlotStages:
    """Direction-correct typed view of one accepted legacy DL execution.

    The projection is intentionally zero-copy. It makes the current numerical
    products explicit without changing their owner, lifetime, or execution
    order; later ``MixedDlSlotPlan`` tranches can replace each field behind the
    same contract.
    """

    du_transmit: DlDuTransmit
    ru_transmit: DlRuTransmit
    link_outputs: tuple[DlRadioLinkOutput, ...]
    ue_rx_inputs: tuple[DlUeRxInput, ...]


@dataclass(frozen=True, slots=True)
class DownlinkStageView:
    """Accepted DL slot projected onto the stable session boundary.

    ``stages`` contains real device-resident products from the current
    composite. The convenience properties retain the previous transitional
    API while callers migrate to the complete direction-specific view.
    """

    context: ChannelStageContext
    stages: DownlinkSlotStages

    @property
    def phy_du_grid(self) -> torch.Tensor:
        return self.stages.du_transmit.frequency_grid

    @property
    def radio_link_output(self) -> torch.Tensor | None:
        if not self.stages.link_outputs:
            return None
        return self.stages.link_outputs[0].clean_signal

    @property
    def ue_rx_input(self) -> torch.Tensor | None:
        if not self.stages.ue_rx_inputs:
            return None
        return self.stages.ue_rx_inputs[0].received_signal

    @property
    def du_transmit(self) -> DlDuTransmit:
        return self.stages.du_transmit

    @property
    def ru_transmit(self) -> DlRuTransmit:
        return self.stages.ru_transmit

    @property
    def link_outputs(self) -> tuple[DlRadioLinkOutput, ...]:
        return self.stages.link_outputs

    @property
    def ue_rx_inputs(self) -> tuple[DlUeRxInput, ...]:
        return self.stages.ue_rx_inputs


@runtime_checkable
class ChannelStageProjector(Protocol):
    def project_stages(
        self, context: ChannelStageContext, execution: object
    ) -> object: ...


__all__ = [
    "ChannelRxInput",
    "ChannelStageContext",
    "ChannelStageProjector",
    "ChannelStageView",
    "ChannelTxOutput",
    "DlDuTransmit",
    "DlPduIntent",
    "DlRadioLinkOutput",
    "DlRuTransmit",
    "DlUeRxInput",
    "DownlinkSlotStages",
    "DownlinkStageView",
    "RadioLinkOutput",
    "RuAggregate",
    "UeComposedSignal",
    "uplink_fronthaul_transfers",
]
