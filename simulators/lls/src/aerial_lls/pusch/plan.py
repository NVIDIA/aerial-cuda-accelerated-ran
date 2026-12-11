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

"""Prepared PUSCH transmit execution."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import torch

from aerial_lls.runtime import (
    CudaGraphRunner,
    DeviceContext,
    ExecutionPolicy,
    PreparedPlan,
    RuntimeTelemetry,
    ThreefryStream,
    rng_draw_site,
)
from aerial_lls.runtime.numerical_policy import (
    active_graph_warmup,
    active_optimization_backend,
)

from .config import PuschCaseConfig
from .transmitter import (
    TRACE_ORDER,
    PuschTxResult,
    _generate_pusch_dmrs,
    transmit_eager,
)
from .uci import (
    PuschUciRoute,
    apply_csi_rank_bits,
    effective_harq_ack_bit_length,
    prepare_uci_route,
)


class PuschTxPlan(PreparedPlan[torch.Tensor, PuschTxResult]):
    """Prepare immutable references and return stable workspace-backed results."""

    def __init__(
        self,
        config: PuschCaseConfig,
        policy: ExecutionPolicy,
        *,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
        prepared_uci_route: PuschUciRoute | None = None,
        reuse_prepared_uci_route: bool = False,
    ) -> None:
        if policy.fidelity == "exact" and policy.precision != "fp64":
            raise ValueError("exact PUSCH transmit requires fp64 policy")
        if policy.mode == "compiled":
            raise ValueError("compiled execution is not accepted")
        resolved_context = context or DeviceContext.create(policy, create_stream=True)
        super().__init__(policy, context=resolved_context, telemetry=telemetry)
        self.config = config
        self._prepared_dmrs: torch.Tensor | None = None
        self._uci_route: PuschUciRoute | None = None
        self._prepared_uci_route = prepared_uci_route
        self._reuse_prepared_uci_route = bool(reuse_prepared_uci_route)
        self._harq_payload: torch.Tensor | None = None
        self._csi1_payload: torch.Tensor | None = None
        self._csi2_payload: torch.Tensor | None = None
        self._graph_runner: CudaGraphRunner[PuschTxResult] | None = None
        self._graph_signature: tuple[object, ...] | None = None

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda"

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        return ()

    def _generate_dmrs(self) -> torch.Tensor:
        return _generate_pusch_dmrs(
            self.config, self.context.device, self.policy.complex_dtype
        )

    def _prepare(self) -> None:
        config = self.config
        coding = config.coding
        allocation = config.allocation
        carrier = config.carrier
        self._prepared_dmrs = self._generate_dmrs()
        self._uci_route = (
            self._prepared_uci_route
            if self._reuse_prepared_uci_route
            else prepare_uci_route(config, device=self.context.device)
        )
        if self._uci_route is not None:
            stream = ThreefryStream(config.channel.rng_seed, device=self.context.device)
            # A data PUSCH resets the MATLAB Threefry stream immediately
            # before creating its transport block.  A UCI-only PUSCH does
            # not: it inherits the 24 SSB-MIB, 45 PDCCH-DCI, and UL/DL AWGN
            # matrix draws made before UEtransmitter runs.
            stream.seek(
                config.coding.transport_block_size
                if int(config.pdu_bitmap) & 1
                else (
                    24
                    + 45
                    + 2 * config.channel.input_antennas * config.channel.output_antennas
                )
            )
            effective_harq = effective_harq_ack_bit_length(config)
            if effective_harq:
                configured_harq = int(config.harq_ack_bit_length)
                with rng_draw_site("pusch.uci.harq_ack.prepare"):
                    generated = stream.payload_bits(configured_harq)
                self._harq_payload = torch.cat(
                    (
                        generated,
                        torch.zeros(
                            effective_harq - configured_harq,
                            dtype=torch.uint8,
                            device=self.context.device,
                        ),
                    )
                )
            if config.csi_part1_bit_length:
                with rng_draw_site("pusch.uci.csi_part1.prepare"):
                    self._csi1_payload = apply_csi_rank_bits(
                        stream.payload_bits(config.csi_part1_bit_length), config
                    )
            if config.csi_part2_bit_length:
                with rng_draw_site("pusch.uci.csi_part2.prepare"):
                    self._csi2_payload = stream.payload_bits(
                        config.csi_part2_bit_length
                    )
        specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
            "payload": ((coding.transport_block_size,), torch.uint8),
            "transport_block_crc": (
                (
                    coding.transport_block_size
                    + (16 if coding.transport_crc == "16" else 24),
                ),
                torch.uint8,
            ),
            "code_block_segments": (
                (coding.code_block_size, coding.code_blocks),
                torch.int16,
            ),
            "ldpc_encoded_blocks": (
                (
                    ((68 if coding.base_graph == 1 else 52) - 2) * coding.lifting_size,
                    coding.code_blocks,
                ),
                torch.int16,
            ),
            "rate_matched_bits": ((coding.rate_matched_bits, 1), torch.int16),
            "scrambled_bits": ((coding.rate_matched_bits, 1), torch.uint8),
            "layer_mapped_bits": ((coding.rate_matched_bits, 1), torch.uint8),
            "modulated_symbols": (
                (
                    coding.rate_matched_bits
                    // coding.modulation_order
                    // allocation.layers,
                    allocation.layers,
                ),
                self.policy.complex_dtype,
            ),
            "precoded_symbols": (
                (
                    coding.rate_matched_bits
                    // coding.modulation_order
                    // allocation.layers,
                    (
                        carrier.tx_antennas
                        if config.precoding_enabled
                        else allocation.layers
                    ),
                ),
                self.policy.complex_dtype,
            ),
            "data_resource_indices": (
                (
                    allocation.data_resource_elements
                    * (
                        carrier.tx_antennas
                        if config.precoding_enabled
                        else allocation.layers
                    ),
                    3,
                ),
                torch.int64,
            ),
            "data_mapped_grid": (
                (carrier.subcarriers, carrier.symbols_per_slot, carrier.tx_antennas),
                self.policy.complex_dtype,
            ),
            "transform_precoding_enabled": ((1,), torch.uint8),
            "dmrs_sequence": (
                tuple(self._prepared_dmrs.shape),
                self.policy.complex_dtype,
            ),
            "dmrs_mapped_indices": (
                (
                    allocation.rb_size
                    * 6
                    * len(config.dmrs.symbols)
                    * allocation.layers
                    * (carrier.tx_antennas if config.precoding_enabled else 1),
                    3,
                ),
                torch.int64,
            ),
            "resource_grid": (
                (carrier.subcarriers, carrier.symbols_per_slot, carrier.tx_antennas),
                self.policy.complex_dtype,
            ),
            "ofdm_frequency_input": (
                (carrier.subcarriers, carrier.symbols_per_slot, carrier.tx_antennas),
                self.policy.complex_dtype,
            ),
            "ofdm_time_waveform": (
                (carrier.samples_per_slot, carrier.tx_antennas),
                self.policy.complex_dtype,
            ),
        }
        for name, (shape, dtype) in specs.items():
            self.workspace.reserve(name, shape, dtype=dtype)

    def _run(self, inputs: torch.Tensor) -> PuschTxResult:
        value = torch.as_tensor(inputs, dtype=torch.uint8, device=self.context.device)
        value = value.reshape(-1)
        if value.shape != self.workspace.tensor("payload").shape:
            raise ValueError(
                "prepared PUSCH payload shape does not match the plan: "
                f"actual={tuple(value.shape)} "
                f"expected={tuple(self.workspace.tensor('payload').shape)} "
                f"case={self.config.case_id} ue={self.config.ue_index}"
            )
        payload = self.workspace.copy_from("payload", value)

        def transmit(value: torch.Tensor) -> PuschTxResult:
            return transmit_eager(
                self.config,
                value,
                device=self.context.device,
                prepared_dmrs=self._prepared_dmrs,
                prepared_uci_route=self._uci_route,
                harq_payload=self._harq_payload,
                csi1_payload=self._csi1_payload,
                csi2_payload=self._csi2_payload,
                complex_dtype=self.policy.complex_dtype,
            )

        backend = active_optimization_backend()
        if backend in ("graph", "auto") and payload.is_cuda:
            carrier = self.config.carrier
            graph_key = (
                int(
                    carrier.slot_index
                    if carrier.frame_slot_index is None
                    else carrier.frame_slot_index
                ),
                int(self.config.coding.redundancy_version),
                tuple(payload.shape),
                None
                if self._harq_payload is None
                else (tuple(self._harq_payload.shape), self._harq_payload.data_ptr()),
                None
                if self._csi1_payload is None
                else (tuple(self._csi1_payload.shape), self._csi1_payload.data_ptr()),
                None
                if self._csi2_payload is None
                else (tuple(self._csi2_payload.shape), self._csi2_payload.data_ptr()),
            )
            if self._graph_signature != graph_key:
                if self._graph_runner is not None:
                    self._graph_runner.reset()
                self._graph_runner = None
                self._graph_signature = graph_key
            if self._graph_runner is None:
                self._graph_runner = CudaGraphRunner(
                    transmit,
                    telemetry=self.telemetry,
                    warmup=active_graph_warmup(),
                    allow_fallback=False,
                    stream=self.context.stream,
                    stable_inputs=True,
                )
            eager = self._graph_runner(payload)
        else:
            eager = transmit(payload)
        stable_trace = {
            name: self.workspace.copy_from(name, eager.trace[name])
            for name in TRACE_ORDER
        }
        return PuschTxResult(
            resource_grid=stable_trace["resource_grid"],
            time_waveform=stable_trace["ofdm_time_waveform"],
            trace=MappingProxyType(stable_trace),
        )

    def set_uci_payloads(
        self,
        harq: torch.Tensor | None,
        csi1: torch.Tensor | None,
        csi2: torch.Tensor | None,
    ) -> None:
        """Bind payloads generated at the owning workflow's RNG boundary."""

        self._harq_payload = harq
        self._csi1_payload = csi1
        self._csi2_payload = csi2

    def configure_slot(self, frame_slot_index: int) -> None:
        """Advance slot-dependent PUSCH references without rebuilding state."""

        slots_per_subframe = 2**self.config.carrier.numerology
        slots_per_frame = 10 * slots_per_subframe
        frame_slot = int(frame_slot_index) % slots_per_frame
        self.config = replace(
            self.config,
            carrier=replace(
                self.config.carrier,
                slot_index=frame_slot % slots_per_subframe,
                frame_slot_index=frame_slot,
            ),
        )
        self._prepared_dmrs = self._generate_dmrs()

    def _reset(self) -> None:
        if self._graph_runner is not None:
            self._graph_runner.reset()
        self._graph_runner = None
        self._graph_signature = None
        self._prepared_dmrs = None
        self._uci_route = None
        self._harq_payload = None
        self._csi1_payload = None
        self._csi2_payload = None
