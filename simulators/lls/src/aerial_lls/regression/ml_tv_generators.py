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

"""Generate ML/custom test vectors through the existing case workflows."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch

from aerial_lls.artifacts.bfw import write_bfw_ml_reference
from aerial_lls.bfw.catalogs.gentv import (
    BfwGentvCase,
    BfwGentvExecution,
    BfwTvArtifacts,
)
from aerial_lls.bfw.config import BfwCaseConfig
from aerial_lls.bfw.dependencies import (
    load_dependency_estimates,
    requires_dependency_estimates,
)
from aerial_lls.bfw.workflow import BfwCasePlan, BfwEstimateInput
from aerial_lls.pusch.catalogs.artifacts import PuschTvArtifacts
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.contracts import AcceptedPuschWorkflowAdapter, PuschWorkflowSpec
from aerial_lls.runtime import DeviceRuntime, ExecutionPolicy
from aerial_lls.sim.session.session import SimulationSession


def _previous_custom_case(metadata: Path) -> int | None:
    if not metadata.exists():
        return None
    try:
        case_id = json.loads(metadata.read_text())["base_case_id"]
        if type(case_id) is not int:
            raise ValueError("base_case_id must be an integer")
        return case_id
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid generation metadata at {metadata}; use a separate output_dir"
        ) from error


def gen_ml_tv_pusch(
    case_id: int,
    *,
    output_dir: Path | str,
    channel_estimator: Callable[..., torch.Tensor | None] | None = None,
    device: str = "cuda:0",
) -> PuschTvArtifacts:
    """Generate a PUSCH test vector with an optional channel estimator.

    Reuses the catalog case's configuration, seed, payload, and radio inputs.
    Custom runs record the base case and callback in ``generation.json``;
    the HDF5 case ID and native algorithm selector remain unchanged. Returning
    None selects the configured built-in estimator for that position. Callback
    errors propagate without falling back.
    See ``docs/channel_estimation_interface.md`` for the full callback contract.

    Args:
        case_id: Existing PUSCH GenTV catalog case ID, such as 7201.
        output_dir: Output root; vectors are written under ``GPU_test_input``.
            Use a separate directory for each variant. Reusing the same case
            overwrites its vectors; a baseline run removes its custom metadata.
        channel_estimator: Optional function or bound ``model.estimate`` method
            called as ``estimate(ls_pilots, *, config)`` once per DMRS position.
            Receives read-only complex least-squares (LS) pilots
            [6 * n_prb, n_layers, n_rx] after DMRS descrambling and OCC
            combination, plus the resolved PuschCaseConfig for that position.
            Returns a finite,
            physical-scale complex tensor [n_rx, n_layers, n_subcarriers] with
            matching dtype/device and zeros outside the allocation. Return
            None to use the configured built-in estimator for that position.
            Custom estimation applies to every existing GenTV workflow,
            including HARQ and persistent slots. Custom tensors need type-1,
            maxLength-1 DMRS without transform precoding or per-PRG estimation.
            Omitting the callback uses the configured built-in estimator.
            Custom callbacks use the prepared
            Python receiver path without graph capture.
        device: Execution device, such as ``"cpu"`` or ``"cuda:0"``. Defaults
            to ``"cuda:0"``; the callback must return its tensor on this device.

    Returns:
        PuschTvArtifacts containing paths to the generated UE/cuPHY,
        gNB/cuPHY, and gNB/FAPI HDF5 files and any enabled configuration YAML.

    Raises:
        TypeError: The supplied channel_estimator is not callable, or returns
            a value other than a torch.Tensor or None.
        ValueError: The case ID is not in the catalog, the custom case uses an
            unsupported configuration, existing generation metadata is invalid
            or identifies another case, or the returned tensor violates the
            shape, dtype, device, finiteness, or allocation-padding contract.
    """
    case = pusch_gentv_case(case_id)
    output = Path(output_dir)
    metadata = output / "generation.json"
    previous_case = _previous_custom_case(metadata)
    if previous_case is not None and previous_case != case.case_id:
        raise ValueError(
            f"output_dir already identifies custom case {previous_case}; "
            "use a separate output_dir for another case"
        )
    session_factory: Callable[..., SimulationSession] = SimulationSession
    outcomes: list[dict[str, object]] = []
    workflow_slot_index = -1
    if channel_estimator is not None:
        if not callable(channel_estimator):
            raise TypeError("channel_estimator must be callable")

        def estimate(
            pilots: torch.Tensor, *, config: PuschCaseConfig
        ) -> torch.Tensor | None:
            value = channel_estimator(pilots, config=config)
            outcomes.append(
                {
                    "ue_index": config.ue_index,
                    "ue_group_index": config.ue_group_index,
                    "slot_index": config.carrier.slot_index,
                    "frame_slot_index": config.carrier.frame_slot_index,
                    "workflow_slot_index": workflow_slot_index,
                    "dmrs_symbols": list(config.dmrs.symbols),
                    "layers": config.allocation.layers,
                    "used": "builtin" if value is None else "custom",
                    "builtin_selector": config.receiver.channel_estimator
                    if value is None
                    else None,
                }
            )
            return value

        def adapter(
            runtime: DeviceRuntime,
            workflow: PuschCaseConfig | PuschWorkflowSpec,
            *,
            stage_hook: Callable[[str], None] | None = None,
        ) -> AcceptedPuschWorkflowAdapter:
            def stage(name: str) -> None:
                nonlocal workflow_slot_index
                if name == "stage.ue_phy":
                    workflow_slot_index += 1
                if stage_hook is not None:
                    stage_hook(name)

            return AcceptedPuschWorkflowAdapter(
                runtime, workflow, channel_estimator=estimate, stage_hook=stage
            )

        session_factory = partial(SimulationSession, workflow_adapter_factory=adapter)
    execution = case.run(device=device, session_factory=session_factory)
    artifacts = case.emit_tv(execution, output)
    if channel_estimator is not None:
        module = getattr(
            channel_estimator, "__module__", type(channel_estimator).__module__
        )
        name = getattr(
            channel_estimator, "__qualname__", type(channel_estimator).__qualname__
        )
        output.mkdir(parents=True, exist_ok=True)
        metadata.write_text(
            json.dumps(
                {
                    "base_case_id": case.case_id,
                    "variant": output.resolve().name,
                    "channel_estimator": f"{module}.{name}",
                    "channel_estimator_outcomes": outcomes,
                },
                indent=2,
            )
            + "\n"
        )
    elif previous_case == case.case_id:
        metadata.unlink()
    return artifacts


def _bfw_estimates(
    config: BfwCaseConfig,
    policy: ExecutionPolicy,
    estimates: BfwEstimateInput | None,
    dependency_tv_dir: str | Path | None,
) -> BfwEstimateInput | None:
    if estimates is not None and dependency_tv_dir is not None:
        raise ValueError("pass estimates or dependency_tv_dir, not both")
    if (
        estimates is None
        and dependency_tv_dir is None
        and requires_dependency_estimates(config)
    ):
        raise ValueError(
            f"BFW case {config.case_id} requires captured SRS estimates; "
            "pass estimates or dependency_tv_dir"
        )
    if dependency_tv_dir is not None:
        return load_dependency_estimates(config, dependency_tv_dir, policy)
    return estimates


def _validate_bfw_output_dir(output: Path, case_id: int) -> None:
    """Reject directories already identifying or containing another BFW case."""
    if _previous_custom_case(output / "generation.json") not in (None, case_id):
        raise ValueError("output directory belongs to another base case")
    for path in (output / "GPU_test_input").glob("TVnr_*_*.h5"):
        match = re.match(r"TVnr_(\d+)_", path.name)
        if match and int(match[1]) != case_id:
            raise ValueError("output directory contains another base case")


def gen_ml_tv_bfw(
    case_id: int,
    *,
    output_dir: str | Path,
    beamformer: Callable[..., torch.Tensor] | None = None,
    device: str = "cuda:0",
    configuration: BfwCaseConfig | None = None,
    estimates: BfwEstimateInput | None = None,
    dependency_tv_dir: str | Path | None = None,
) -> BfwTvArtifacts:
    """Generate a baseline or callable variant in a dedicated output root.

    The callback applies to DL MU groups; other groups retain ordinary BFW.
    Custom runs retain the case configuration and report coefficients without
    enforcing its classical minimum-SINR gate. Supplying an explicit configuration
    enforces its acceptance policy. Baseline runs use the ordinary catalog path.
    Custom runs also append uncompressed learned DL MU references as
    ``bfwMlUeGrp<group>`` without changing the existing coefficient datasets.

    Args:
        case_id: Existing BFW catalog identity.
        output_dir: Dedicated directory for this case variant.
        beamformer: Optional ``estimate(channel, *, config, group)`` function or
            bound method for DL MU groups. Receives read-only complex channels
            [PRG, antenna, layer]; returns finite, normalized coefficients
            [antenna, layer, PRG] with matching dtype/device. Other groups
            retain classical BFW. None uses the baseline estimator.
        device: Execution device, such as ``"cpu"`` or ``"cuda:0"``.
        configuration: Optional authored configuration with matching case identity.
        estimates: Optional captured SRS channel estimates.
        dependency_tv_dir: Existing dependency TVs, mutually exclusive with estimates.

    Returns:
        Paths to the standard BFW and FAPI HDF5 artifacts.

    Raises:
        TypeError: The beamformer is not callable or returns a non-tensor value.
        ValueError: Case/configuration identities conflict, dependency inputs
            are missing or mutually exclusive, the output directory identifies
            another case, or callback output violates the tensor contract.
        RuntimeError: A baseline or explicitly configured run fails acceptance.
    """
    case = BfwGentvCase(int(case_id))
    config = case.config if configuration is None else configuration
    if config.case_id != case.case_id:
        raise ValueError("BFW configuration case does not match catalog identity")
    if beamformer is not None and not callable(beamformer):
        raise TypeError("beamformer must be callable")
    output = Path(output_dir).expanduser().resolve()
    sidecar = output / "generation.json"
    # Both custom and baseline runs must respect an existing variant identity.
    _validate_bfw_output_dir(output, case.case_id)
    if beamformer is None and configuration is None:
        execution = case.run(
            device=device, estimates=estimates, dependency_tv_dir=dependency_tv_dir
        )
    else:
        policy = ExecutionPolicy(
            device=device, fidelity="exact", precision="fp64", noise_backend="threefry"
        )
        inputs = _bfw_estimates(config, policy, estimates, dependency_tv_dir)
        plan = BfwCasePlan(
            config, policy, beamformer=beamformer, external_estimates=inputs is not None
        )
        try:
            execution = BfwGentvExecution(case, plan.run(inputs))
        finally:
            plan.close()
    if (beamformer is None or configuration is not None) and not execution.passed:
        raise RuntimeError("BFW reference did not satisfy its acceptance policy")
    ml_reference = execution.accepted if beamformer is not None else None
    artifacts = case.emit_tv(execution, output)
    if ml_reference is not None:
        write_bfw_ml_reference(artifacts.gnb_cuphy, ml_reference)
    if beamformer is None:
        sidecar.unlink(missing_ok=True)
    else:
        owner = beamformer if hasattr(beamformer, "__qualname__") else type(beamformer)
        metadata = {
            "base_case_id": case.case_id,
            "variant": output.name,
            "beamformer": f"{owner.__module__}.{owner.__qualname__}",
        }
        temporary = sidecar.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, indent=2) + "\n")
        temporary.replace(sidecar)
    return artifacts
