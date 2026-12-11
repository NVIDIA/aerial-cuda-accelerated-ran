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

"""Prepared GPU PDSCH workflows backed by pinned, package-local kernels."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

import torch

from aerial_lls.common.table_loader import loadTable
from aerial_lls.csirs.pdu import build_csirs_pdu
from aerial_lls.interop.matlab.payload import MatlabRngStream
from aerial_lls.interop.matlab.structure import from_plain, struct
from aerial_lls.pdsch.pdu import build_pdsch_pdu
from aerial_lls.runtime import (
    DeviceContext,
    DownlinkOwnerComponents,
    ExecutionPolicy,
    PreparedPlan,
    RuntimeTelemetry,
)
from aerial_lls.sim.slots.native_downlink import (
    OWNED_PDSCH_NUMERICAL_OPS,
    NativeDownlinkState,
    execute_native_downlink,
    prepare_native_downlink,
    project_native_downlink_stages,
)
from aerial_lls.sim.slots.stages import DownlinkSlotStages

from .config import PdschCaseConfig, config_manifest, resolve_case
from .prepared_tx import PreparedPdschTxCore
from .transmitter import PdschTxResult, transmit_pdsch


@dataclass(frozen=True, slots=True)
class PdschCaseResult:
    """Accepted end-to-end PDSCH TX/channel/RX result.

    Numerical tensors remain owned by the package-local simulator structures;
    the named fields expose the stable aerial_lls boundary used by CLIs and future
    UE/gNB entity orchestration.
    """

    case_id: int
    passed: bool
    detected: bool
    detection_error_count: int
    resource_grid: torch.Tensor
    simulator_result: Any
    rng_final_offset: int
    stages: DownlinkSlotStages | None = None

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="pdsch")


def _derive_carrier(configuration: Any, case_id: int) -> Any:
    carrier = configuration.carrier
    carrier.N_sc_RB = 12
    carrier.N_sc = int(carrier.N_grid_size_mu) * carrier.N_sc_RB
    carrier.N_symb_slot = 14
    carrier.N_slot_frame_mu = 10 * 2 ** int(carrier.mu)
    carrier.N_slot_subframe_mu = 2 ** int(carrier.mu)
    carrier.idxSlotInFrame = int(config_manifest(case_id)["case_table_row"]["slotIdx"])
    carrier.idxSlot = carrier.idxSlotInFrame % carrier.N_slot_subframe_mu
    carrier.idxSubframe = carrier.idxSlotInFrame // carrier.N_slot_subframe_mu
    carrier.idxFrame = 0
    carrier.numTxPort = 4
    carrier.numRxPort = 4
    carrier.numTxAnt = 4
    carrier.numRxAnt = 4
    carrier.T_c = 1 / (480e3 * 4096)
    carrier.T_s = 1 / (15e3 * 2048)
    carrier.k_const = 64
    carrier.N_subframe = 10
    carrier.T_subframe = 1e-3
    carrier.delta_f = 15e3 * 2 ** int(carrier.mu)
    carrier.Nfft = 2 ** math.ceil(math.log2(carrier.N_sc))
    carrier.f_samp = carrier.delta_f * carrier.Nfft
    carrier.T_samp = 1 / carrier.f_samp
    slot_seconds = carrier.T_subframe / carrier.N_slot_subframe_mu
    carrier.N_samp_slot = int(round(slot_seconds * carrier.f_samp))
    carrier.N_samp_subframe = int(round(carrier.T_subframe * carrier.f_samp))
    return carrier


def _prepare_case(
    case_id: int, _legacy_output_root: str | None = None
) -> tuple[Any, Any, Any]:
    # The second positional argument is retained for older internal tests.  It
    # no longer configures a numerical destination; artifact paths belong to
    # Block 3.
    del _legacy_output_root
    manifest = config_manifest(case_id)
    configuration = from_plain(deepcopy(manifest["configuration"]))
    configuration.carrier = _derive_carrier(configuration, case_id)
    if not isinstance(configuration.SimCtrl.genTV.slotIdx, list):
        configuration.SimCtrl.genTV.slotIdx = [int(configuration.SimCtrl.genTV.slotIdx)]
    stream = MatlabRngStream(manifest["rng"]["seed"], generator="threefry")
    stream.offset = int(manifest["rng"]["configuration_offset"])
    configuration.SimCtrl.matlabRngStream = stream
    table = loadTable()
    table.SimCtrl = configuration.SimCtrl
    configuration.table = table
    mac = struct(Config=configuration)
    return manifest, configuration, mac


def _apply_case_mode(
    configuration: Any,
    *,
    generate_tv: bool,
    enable_ue_rx: bool,
    generate_ue_tv: bool | None = None,
) -> None:
    """Apply LLS's mode-specific PDSCH simulation controls."""

    control = configuration.SimCtrl
    control.genTV.enable = int(generate_tv)
    control.enableUeRx = int(enable_ue_rx)
    if generate_ue_tv is not None:
        control.genTV.enableUE = bool(generate_ue_tv)
    if not generate_tv:
        # LLS expands through the authored TV slot only in GenTV mode.
        # Compliance starts from the default single-slot control state.
        control.N_slot_run = 1
        control.genTV.slotIdx = [0]


class PdschTxPlan(PreparedPlan[None, PdschTxResult]):
    """Prepare one resolved PDSCH case and execute GPU TX repeatedly."""

    def __init__(
        self,
        case_id: int | PdschCaseConfig,
        policy: ExecutionPolicy,
        *,
        capture_artifacts: bool = False,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        if policy.fidelity == "exact" and policy.precision != "fp64":
            raise ValueError("exact PDSCH TX requires fp64 precision")
        resolved_case = resolve_case(case_id) if isinstance(case_id, int) else case_id
        if policy.mode == "compiled":
            raise ValueError("PDSCH compiled execution is not accepted yet")
        if policy.mode in ("graph", "cuda_graph") and capture_artifacts:
            raise ValueError(
                "PDSCH TX graph execution excludes in-capture GenTV output"
            )
        resolved_context = context or DeviceContext.create(policy, create_stream=True)
        super().__init__(policy, context=resolved_context, telemetry=telemetry)
        self.config = resolved_case
        self.case_id = self.config.case_id
        self.capture_artifacts = bool(capture_artifacts)
        self._configuration: Any = None
        self._pdus: tuple[Any, ...] = ()
        self._csirs_pdus: tuple[Any, ...] = ()
        self.owner_components: DownlinkOwnerComponents | None = None
        self._optimized_core: PreparedPdschTxCore | None = None
        self._bootstrap_result: PdschTxResult | None = None

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda" and not self.capture_artifacts

    def _prepare(self) -> None:
        _manifest, configuration, mac = _prepare_case(self.case_id)
        _apply_case_mode(
            configuration,
            generate_tv=self.capture_artifacts,
            enable_ue_rx=False,
        )
        pdus: list[Any] = []
        for index in range(len(configuration.pdsch)):
            pdu = build_pdsch_pdu(mac, index + 1, generate_payload=True)
            pdu.pdschPduIdx = index + 1
            pdu.lastPdschPdu = int(index + 1 == len(configuration.pdsch))
            pdus.append(pdu)
        csirs_pdus: list[Any] = []
        if int(configuration.testAlloc.csirs):
            for index in range(len(configuration.csirs)):
                pdu = build_csirs_pdu(mac, index + 1, generate_payload=True)
                pdu.csirsPduIdx = index + 1
                pdu.lastCsirsPdu = int(index + 1 == len(configuration.csirs))
                csirs_pdus.append(pdu)
        self._configuration = configuration
        self._pdus = tuple(pdus)
        self._csirs_pdus = tuple(csirs_pdus)
        self.owner_components = DownlinkOwnerComponents.create(
            int(configuration.SimCtrl.N_UE)
        )
        from aerial_lls.runtime.numerical_policy import active_optimization_backend

        if not self.capture_artifacts and active_optimization_backend() != "original":
            carrier = configuration.carrier
            grid = torch.zeros(
                (carrier.N_sc, carrier.N_symb_slot, carrier.numTxPort),
                dtype=self.policy.complex_dtype,
                device=self.context.device,
            )
            self._bootstrap_result = transmit_pdsch(
                list(self._pdus),
                configuration.table,
                carrier,
                grid,
                csirs_pdu_list=list(self._csirs_pdus),
                downlink_channels=list(configuration.Chan),
            )
            if len(self._bootstrap_result.params) == 1:
                self._optimized_core = PreparedPdschTxCore(
                    bootstrap=self._bootstrap_result,
                    table=configuration.table,
                    carrier=carrier,
                    policy=self.policy,
                    telemetry=self.telemetry,
                    context=self.context,
                    arena=self.arena,
                    case_id=self.case_id,
                )
            elif active_optimization_backend() == "graph":
                raise ValueError(
                    "PDSCH TX graph currently requires a single-PDU signature; "
                    f"case {self.case_id} has {len(self._bootstrap_result.params)} PDUs"
                )

    def _run(self, inputs: None) -> PdschTxResult:
        del inputs
        if self._configuration is None or not self._pdus:
            raise RuntimeError("PDSCH TX plan was not prepared")
        carrier = self._configuration.carrier
        if self._optimized_core is not None:
            assert self._bootstrap_result is not None
            resource_grid = self._optimized_core.run_grid()
            if self.policy.mode == "eager" and self.result_generation == 1:
                # Preserve the immutable first accepted result. Repeated eager
                # calls use the arena work buffer, while the bootstrap result
                # remains a compatibility snapshot for observers.
                resource_grid = self._bootstrap_result.resource_grid
            state = self._bootstrap_result.compatibility_state
            state.Xtf = resource_grid
            state.Xtf1 = resource_grid
            return replace(
                self._bootstrap_result,
                case_id=self.case_id,
                resource_grid=resource_grid,
                component_grid=resource_grid,
                rng_final_offset=int(
                    self._configuration.SimCtrl.matlabRngStream.offset
                ),
            )
        grid = torch.zeros(
            (carrier.N_sc, carrier.N_symb_slot, carrier.numTxPort),
            dtype=self.policy.complex_dtype,
            device=self.context.device,
        )
        assert self.owner_components is not None
        result = self.owner_components.phy_du.run(
            "transmit",
            transmit_pdsch,
            list(self._pdus),
            self._configuration.table,
            carrier,
            grid,
            csirs_pdu_list=list(self._csirs_pdus),
            downlink_channels=list(self._configuration.Chan),
        )
        resource_grid = self.owner_components.project_network_grid(result.resource_grid)
        return replace(
            result,
            case_id=self.case_id,
            resource_grid=resource_grid,
            rng_final_offset=int(self._configuration.SimCtrl.matlabRngStream.offset),
        )

    def run_waveform(self, payload: torch.Tensor | None = None) -> torch.Tensor:
        """Run the prepared single-PDU TB-to-OFDM boundary."""

        self.prepare()
        if self._optimized_core is None:
            raise ValueError(
                "prepared waveform execution requires a single-PDU signature"
            )
        with self._policy_activation():
            return self._optimized_core.run_waveform(payload)

    def run_grid(self, payload: torch.Tensor | None = None) -> torch.Tensor:
        """Run the prepared single-PDU TB-to-grid boundary."""

        self.prepare()
        if self._optimized_core is None:
            raise ValueError("prepared grid execution requires a single-PDU signature")
        with self._policy_activation():
            return self._optimized_core.run_grid(payload)

    def _reset(self) -> None:
        self._configuration = None
        self._pdus = ()
        self._csirs_pdus = ()
        self.owner_components = None
        if self._optimized_core is not None:
            self._optimized_core.reset()
        self._optimized_core = None
        self._bootstrap_result = None


class PdschCasePlan(PreparedPlan[None, PdschCaseResult]):
    """Prepare and execute one complete GPU PDSCH TX/channel/RX case."""

    def __init__(
        self,
        case_id: int | PdschCaseConfig,
        policy: ExecutionPolicy,
        *,
        capture_artifacts: bool = False,
        enable_ue_rx: bool = True,
        generate_ue_tv: bool | None = None,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        if policy.fidelity == "exact" and policy.precision != "fp64":
            raise ValueError("exact PDSCH execution requires fp64 precision")
        if policy.mode == "compiled":
            raise ValueError("PDSCH compiled execution is not accepted")
        resolved_context = context or DeviceContext.create(policy, create_stream=True)
        super().__init__(policy, context=resolved_context, telemetry=telemetry)
        self.config = resolve_case(case_id) if isinstance(case_id, int) else case_id
        self.case_id = self.config.case_id
        self.capture_artifacts = bool(capture_artifacts)
        self.enable_ue_rx = bool(enable_ue_rx)
        self.generate_ue_tv = generate_ue_tv
        self._configuration: Any = None
        self._native_state: NativeDownlinkState | None = None
        self.owner_components: DownlinkOwnerComponents | None = None

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda"

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        return ()

    def _prepare(self) -> None:
        _manifest, configuration, _mac = _prepare_case(self.case_id)
        _apply_case_mode(
            configuration,
            generate_tv=self.capture_artifacts,
            enable_ue_rx=self.enable_ue_rx,
            generate_ue_tv=self.generate_ue_tv,
        )
        self._configuration = configuration
        self._native_state = prepare_native_downlink(
            configuration,
            copy_configuration=False,
            numerical_ops=OWNED_PDSCH_NUMERICAL_OPS,
        )
        self.owner_components = DownlinkOwnerComponents.create(
            int(configuration.SimCtrl.N_UE)
        )

    def _run(self, inputs: None) -> PdschCaseResult:
        del inputs
        if self._configuration is None or self._native_state is None:
            raise RuntimeError("PDSCH case plan was not prepared")
        assert self.owner_components is not None
        result = execute_native_downlink(self._native_state, self.owner_components)
        grid = result.gNB.Phy.tx.Xtf
        if not isinstance(grid, torch.Tensor):
            grid = torch.as_tensor(
                grid,
                dtype=self.policy.complex_dtype,
                device=self.context.device,
            )
        return PdschCaseResult(
            case_id=self.case_id,
            passed=bool(result.passFlag),
            detected=bool(result.detErr),
            detection_error_count=int(result.detectionErrorCount),
            resource_grid=grid,
            stages=project_native_downlink_stages(self._native_state),
            simulator_result=result,
            rng_final_offset=int(result.SysPar.SimCtrl.matlabRngStream.offset),
        )

    def _reset(self) -> None:
        self._configuration = None
        self._native_state = None
        self.owner_components = None


__all__ = [
    "PdschCasePlan",
    "PdschCaseResult",
    "PdschTxPlan",
    "PdschTxResult",
]
