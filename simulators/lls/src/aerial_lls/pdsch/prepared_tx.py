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

"""Prepared eager and CUDA-graph PDSCH transmit core for fixed signatures."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.common import ofdm_modulate
from aerial_lls.common.pxsch.dmrs_sequence import gen_dmrs_sym_torch
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime import (
    DeviceContext,
    ExecutionPolicy,
    ExecutionSignature,
    GraphInputArena,
    PlanSignature,
    RuntimeTelemetry,
    SlotExecutionPlan,
    TensorArena,
)
from aerial_lls.runtime.numerical_policy import (
    active_graph_warmup,
    active_optimization_backend,
    active_runtime_config,
)

from .embed_dmrs_DL import PreparedDmrsMapping, prepare_dmrs_mapping
from .embed_qams_DL import PreparedQamMapping, prepare_qam_mapping
from .transmitter import PdschTxResult
from .waveform import genPdsch_cuphy


class PreparedPdschTxCore:
    """Hoist fixed case data and provide allocation-stable repeated execution."""

    def __init__(
        self,
        bootstrap: PdschTxResult,
        table: Any,
        carrier: Any,
        policy: ExecutionPolicy,
        telemetry: RuntimeTelemetry,
        context: DeviceContext,
        arena: TensorArena,
        case_id: int,
    ) -> None:
        if len(bootstrap.params) != 1 or len(bootstrap.payloads) != 1:
            raise ValueError("prepared PDSCH core requires one PDU")
        self.policy = policy
        self.telemetry = telemetry
        self.table = table
        self.carrier = carrier
        self.bootstrap = bootstrap
        self.context = context
        self.arena = arena
        self.params = struct(PdschParams=list(bootstrap.params))
        self.default_payload = bootstrap.payloads[0]
        self.inputs = GraphInputArena(context, telemetry)
        self.payload_input = self.inputs.reserve(
            "payload",
            tuple(self.default_payload.shape),
            self.default_payload.dtype,
            cpu_producer=False,
        )
        self.payload_input.load(self.default_payload)
        self.inputs.seal()
        self.device_payload = self.payload_input.source
        self.grid_template = arena.reserve(
            "pdsch.grid_work",
            bootstrap.resource_grid.shape,
            dtype=bootstrap.resource_grid.dtype,
            zero=True,
        )
        self.remap = torch.as_tensor(
            bootstrap.remapped_grid,
            dtype=torch.bool,
            device=bootstrap.resource_grid.device,
        )
        param = bootstrap.params[0]
        self.qam_mappings: tuple[PreparedQamMapping, ...] = (
            prepare_qam_mapping(
                grid=self.grid_template,
                portIdx=param.portIdx,
                n_scid=param.n_scid,
                nlAbove16=param.nlAbove16,
                nPrb=param.nPrb,
                BWPStart=param.BWPStart,
                startPrb=param.startPrb,
                symIdx_data=param.symIdx_data,
                symIdx_dmrs=param.symIdx_dmrs,
                remap=self.remap,
                numDmrsCdmGrpsNoData=param.numDmrsCdmGrpsNoData,
                enablePrcdBf=param.enablePrcdBf,
                PM_W=param.PM_W,
                resourceAlloc=param.resourceAlloc,
                rbBitmap=param.rbBitmap,
            ),
        )
        dmrs_key = (
            int(param.slotNumber),
            int(param.Nf),
            int(param.Nt),
            int(param.N_dmrs_id),
        )
        self.dmrs_cache = {
            dmrs_key: gen_dmrs_sym_torch(
                *dmrs_key, device=bootstrap.resource_grid.device
            )
        }
        self.dmrs_mappings: tuple[PreparedDmrsMapping, ...] = (
            prepare_dmrs_mapping(
                grid=self.grid_template,
                dmrs=self.dmrs_cache[dmrs_key][0],
                symIdx_dmrs=param.symIdx_dmrs,
                Nt_dmrs=param.Nt_dmrs,
                nPrb=param.nPrb,
                BWPStart=param.BWPStart,
                startPrb=param.startPrb,
                refPoint=param.refPoint,
                enablePrcdBf=param.enablePrcdBf,
                PM_W=param.PM_W,
                resourceAlloc=param.resourceAlloc,
                rbBitmap=param.rbBitmap,
            ),
        )
        plan_signature = PlanSignature.create(
            "pdsch.tx.prepared",
            {
                "case_id": int(case_id),
                "grid_shape": tuple(bootstrap.resource_grid.shape),
                "payload_shape": tuple(self.default_payload.shape),
            },
            policy,
        )
        requested_backend = (
            active_optimization_backend()
            if active_runtime_config() is not None
            else "graph"
            if policy.mode in ("graph", "cuda_graph")
            else "prepared"
        )
        graph_enabled = policy.mode in ("graph", "cuda_graph") or requested_backend in (
            "graph",
            "auto",
        )
        warmup = active_graph_warmup()
        self._grid_plan = SlotExecutionPlan(
            ExecutionSignature.create(
                plan_signature,
                device=context.device,
                stream_assignment=(("pdsch_tx", "worker-private"),),
                rng_schedule=("payload-prepared",),
                trace_storage=("resource_grid",),
                implementation_version="lls.pdsch.tx.v2",
            ),
            self._grid_eager,
            graph_enabled=graph_enabled,
            telemetry=telemetry,
            warmup=warmup,
            stream=context.stream,
            stable_inputs=True,
        )
        self._waveform_plan = SlotExecutionPlan(
            ExecutionSignature.create(
                plan_signature,
                device=context.device,
                stream_assignment=(("pdsch_tx_ofdm", "worker-private"),),
                rng_schedule=("payload-prepared",),
                trace_storage=("waveform",),
                implementation_version="lls.pdsch.waveform.v2",
            ),
            self._waveform_eager,
            graph_enabled=graph_enabled,
            telemetry=telemetry,
            warmup=warmup,
            stream=context.stream,
            stable_inputs=True,
        )

    def _grid_eager(self, payload: torch.Tensor) -> torch.Tensor:
        grid, _tx_data = genPdsch_cuphy(
            Xtf=self.grid_template.zero_(),
            pdsch_payload_ueg=[payload],
            PdschParamsUeg=self.params,
            pdschTable=self.table,
            Xtf_remap=self.remap,
            Chan_DL=[],
            prepared_qam_mappings=self.qam_mappings,
            prepared_dmrs_mappings=self.dmrs_mappings,
            dmrs_cache=self.dmrs_cache,
        )
        return grid

    def _waveform_eager(self, payload: torch.Tensor) -> torch.Tensor:
        carrier = self.carrier
        cp_long = int(
            round(
                (144 * 2 ** (-int(carrier.mu)) + 16)
                * 64
                * float(carrier.T_c)
                / float(carrier.T_samp)
            )
        )
        cp_short = int(
            round(
                144
                * 2 ** (-int(carrier.mu))
                * 64
                * float(carrier.T_c)
                / float(carrier.T_samp)
            )
        )
        return ofdm_modulate(
            self._grid_eager(payload),
            fft_size=int(carrier.Nfft),
            cp_long=cp_long,
            cp_short=cp_short,
            numerology=int(carrier.mu),
            slot_index=int(carrier.idxSlot),
            samples_per_slot=int(carrier.N_samp_slot),
            batched=False,
        )

    def _payload(self, payload: torch.Tensor | None) -> torch.Tensor:
        selected = self.default_payload if payload is None else payload
        if selected.device.type == "cpu":
            if not selected.is_pinned():
                raise ValueError(
                    "CPU PDSCH payloads must use pinned memory for asynchronous staging"
                )
            if (
                selected.shape != self.default_payload.shape
                or selected.dtype != self.default_payload.dtype
            ):
                raise ValueError(
                    "prepared PDSCH payload shape and dtype must remain fixed"
                )
            self.device_payload.copy_(selected, non_blocking=True)
            return self.device_payload
        if (
            selected.shape != self.default_payload.shape
            or selected.dtype != self.default_payload.dtype
            or selected.device != self.default_payload.device
        ):
            raise ValueError(
                "prepared PDSCH payload shape, dtype, and device must remain fixed"
            )
        self.payload_input.load(selected)
        return self.device_payload

    def run_grid(self, payload: torch.Tensor | None = None) -> torch.Tensor:
        selected = self._payload(payload)
        requested = (
            active_optimization_backend()
            if active_runtime_config() is not None
            else "graph"
            if self.policy.mode in ("graph", "cuda_graph")
            else "prepared"
        )
        backend = (
            "auto"
            if requested == "auto"
            else "graph"
            if requested == "graph"
            else "eager"
        )
        return self._grid_plan.execute(selected, backend=backend)

    def run_waveform(self, payload: torch.Tensor | None = None) -> torch.Tensor:
        selected = self._payload(payload)
        requested = (
            active_optimization_backend()
            if active_runtime_config() is not None
            else "graph"
            if self.policy.mode in ("graph", "cuda_graph")
            else "prepared"
        )
        backend = (
            "auto"
            if requested == "auto"
            else "graph"
            if requested == "graph"
            else "eager"
        )
        return self._waveform_plan.execute(selected, backend=backend)

    @property
    def graph_captured(self) -> bool:
        return self._grid_plan.graph_captured

    @property
    def waveform_graph_captured(self) -> bool:
        return self._waveform_plan.graph_captured

    def reset(self) -> None:
        self._grid_plan.reset()
        self._waveform_plan.reset()


__all__ = ["PreparedPdschTxCore"]
