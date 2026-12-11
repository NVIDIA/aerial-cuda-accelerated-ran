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

"""Typed Phase-A stage extraction over accepted PUSCH result tensors."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping

import torch

from aerial_lls.fronthaul import FronthaulTransfer

from .config import PuschCaseConfig as PuschCaseConfig
from .contracts import (
    FronthaulEndpointProduct,
    LogicalFronthaulProduct,
    PhyDuRxProduct,
    PhyRuProduct,
    PuschIndication,
    PuschPerformanceRadioLinkProduct,
    PuschPerformanceSlotExecutionView,
    PuschStageProducts,
    RadioLinkProduct,
    UeHighPhyProduct,
    UeLowPhyProduct,
)
from .performance import PuschPerformanceSlotResult
from .workflow import PuschCaseResult

StageHook = Callable[[str], None]


def _checkpoint(hook: StageHook | None, name: str) -> None:
    if hook is not None:
        hook(name)


class PuschUePhyStageAdapter:
    """Expose existing transmitter products at UE high/low-PHY boundaries."""

    @staticmethod
    def bind(result: PuschCaseResult | PuschPerformanceSlotResult):
        return (
            UeHighPhyProduct(result.transmit.resource_grid, result.transmit),
            UeLowPhyProduct(result.transmit.time_waveform),
        )


class PuschRadioLinkStageAdapter:
    """Expose accepted clean/noise/raw link tensors without recomputation."""

    @staticmethod
    def bind(result: PuschCaseResult) -> RadioLinkProduct:
        return RadioLinkProduct(
            channel_truth=result.channel_matrix,
            clean_receive_grid=result.clean_receive_grid,
            channel_noise=result.channel_noise,
            raw_receive_grid=result.raw_receive_grid,
        )

    @staticmethod
    def bind_performance(
        result: PuschPerformanceSlotResult,
    ) -> PuschPerformanceRadioLinkProduct:
        return PuschPerformanceRadioLinkProduct(
            clean_receive_samples=result.clean_receive_samples,
            channel_noise=result.channel_noise,
            raw_receive_samples=result.raw_receive_samples,
            raw_receive_grid=result.raw_receive_grid,
        )


class PuschPhyRuStageAdapter:
    """Bind the existing post-RU/pre-DU receive-grid view."""

    @staticmethod
    def bind(receive_grid: torch.Tensor) -> PhyRuProduct:
        return PhyRuProduct(receive_grid)


@dataclass(frozen=True, slots=True)
class PuschFronthaulStageProducts:
    ru: FronthaulEndpointProduct
    transport: LogicalFronthaulProduct
    du: FronthaulEndpointProduct


class PuschLogicalFronthaulStageAdapter:
    """Identity logical-FD RU endpoint -> transport -> DU endpoint chain."""

    @staticmethod
    def bind(receive_grid: torch.Tensor) -> PuschFronthaulStageProducts:
        transfer = FronthaulTransfer.logical_identity(
            receive_grid,
            direction="ul",
            axes=("subcarrier", "symbol", "antenna"),
        )
        return PuschFronthaulStageProducts(
            transfer,
            transfer,
            transfer,
        )


class PuschPhyDuStageAdapter:
    """Bind the accepted receiver and typed PUSCH indication."""

    @staticmethod
    def bind(receiver) -> tuple[PhyDuRxProduct, PuschIndication]:
        return (
            PhyDuRxProduct(receiver),
            PuschIndication(
                receiver.decoded_transport_block,
                receiver.transport_block_error,
            ),
        )


@dataclass(frozen=True, slots=True)
class PuschAcceptedStageProjection:
    stages: PuschStageProducts
    indication: PuschIndication
    trace_bindings: Mapping[str, torch.Tensor]


class PuschAcceptedStagePipeline:
    """Compose extracted stage adapters around one accepted single-PDU result."""

    def __init__(self, hook: StageHook | None = None) -> None:
        self.hook = hook

    def project(self, result: PuschCaseResult) -> PuschAcceptedStageProjection:
        high, low = PuschUePhyStageAdapter.bind(result)
        _checkpoint(self.hook, "stage.ue_phy")
        link = PuschRadioLinkStageAdapter.bind(result)
        _checkpoint(self.hook, "stage.radio_link")
        receive_grid = result.receiver.receive_grid
        phy_ru = PuschPhyRuStageAdapter.bind(receive_grid)
        _checkpoint(self.hook, "stage.phy_ru")
        fronthaul = PuschLogicalFronthaulStageAdapter.bind(receive_grid)
        _checkpoint(self.hook, "stage.fronthaul")
        phy_du, indication = PuschPhyDuStageAdapter.bind(result.receiver)
        _checkpoint(self.hook, "stage.phy_du")
        bindings = MappingProxyType(
            {
                "ue_high_phy.resource_grid": result.transmit.resource_grid,
                "ue_low_phy.time_waveform": result.transmit.time_waveform,
                "radio_link.channel_truth": result.channel_matrix,
                "radio_link.clean_receive_grid": result.clean_receive_grid,
                "radio_link.channel_noise": result.channel_noise,
                "radio_link.raw_receive_grid": result.raw_receive_grid,
                "phy_ru.receive_grid": receive_grid,
                "ru_fronthaul.receive_grid": receive_grid,
                "transport.receive_grid": receive_grid,
                "du_fronthaul.receive_grid": receive_grid,
                "phy_du.decoded_transport_block": (
                    result.receiver.decoded_transport_block
                ),
                "rng.final_offset": result.rng_final_offset,
            }
        )
        return PuschAcceptedStageProjection(
            PuschStageProducts(
                ue_high_phy=high,
                ue_low_phy=low,
                radio_link=link,
                phy_ru=phy_ru,
                ru_fronthaul=fronthaul.ru,
                transport=fronthaul.transport,
                du_fronthaul=fronthaul.du,
                phy_du=phy_du,
            ),
            indication,
            bindings,
        )

    def project_performance(
        self, result: PuschPerformanceSlotResult
    ) -> PuschPerformanceSlotExecutionView:
        high, low = PuschUePhyStageAdapter.bind(result)
        _checkpoint(self.hook, "stage.ue_phy")
        link = PuschRadioLinkStageAdapter.bind_performance(result)
        _checkpoint(self.hook, "stage.radio_link")
        receive_grid = result.receiver.receive_grid
        phy_ru = PuschPhyRuStageAdapter.bind(receive_grid)
        _checkpoint(self.hook, "stage.phy_ru")
        fronthaul = PuschLogicalFronthaulStageAdapter.bind(receive_grid)
        _checkpoint(self.hook, "stage.fronthaul")
        phy_du, indication = PuschPhyDuStageAdapter.bind(result.receiver)
        _checkpoint(self.hook, "stage.phy_du")
        return PuschPerformanceSlotExecutionView(
            accepted=result,
            ue_high_phy=high,
            ue_low_phy=low,
            radio_link=link,
            phy_ru=phy_ru,
            ru_fronthaul=fronthaul.ru,
            transport=fronthaul.transport,
            du_fronthaul=fronthaul.du,
            phy_du=phy_du,
            indication=indication,
        )


__all__ = [
    "PuschAcceptedStagePipeline",
    "PuschAcceptedStageProjection",
    "PuschFronthaulStageProducts",
    "PuschLogicalFronthaulStageAdapter",
    "PuschPhyDuStageAdapter",
    "PuschPhyRuStageAdapter",
    "PuschRadioLinkStageAdapter",
    "PuschUePhyStageAdapter",
    "StageHook",
]
