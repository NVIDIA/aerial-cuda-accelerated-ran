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

"""Owned scheduling and state helpers shared by DL and RUNSIM."""

from __future__ import annotations

import os as os
import threading
from copy import deepcopy as deepcopy

import torch

from aerial_lls.channel.interference import addInterference
from aerial_lls.channel.noise import addNoise
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pdsch.receiver import write_pdsch_artifact_snapshot
from aerial_lls.runtime.artifact_request import request_artifact
from aerial_lls.runtime.host_snapshot import lazy_numpy
from aerial_lls.runtime.numerical_policy import active_fidelity_mode
from aerial_lls.runtime.numerical_policy import resolve_device as resolve_device
from aerial_lls.sim.control.detection import checkDetError
from aerial_lls.sim.slots.downlink_receiver import UEreceiver


def _couple_reciprocal_channel(uplink, downlink) -> None:
    """Make the downlink use the transpose of the uplink realization.

    CUDA CDL generation retains device-side channel state.  Updating only the
    MATLAB-visible ``chanMatrix`` leaves that cache pointing at the separately
    generated downlink realization, so SRS beamforming and PDSCH propagation
    see different channels.
    """

    matrix_torch = getattr(uplink, "chanMatrix_torch", None)
    if isinstance(matrix_torch, torch.Tensor):
        reciprocal = matrix_torch.transpose(0, 1).contiguous()
        downlink.chanMatrix_torch = reciprocal
        downlink.chanMatrix = lazy_numpy(
            reciprocal, enabled=active_fidelity_mode() == "fast"
        )
    else:
        matrix = _import_numpy().asarray(uplink.chanMatrix)
        downlink.chanMatrix = (
            _import_numpy().transpose(matrix, (1, 0, 2, 3))
            if matrix.ndim == 4
            else matrix.T
        )

    # The continuous-ray runtime does not consume chanMatrix.  Couple its
    # retained physical realization as well so reciprocity remains correct for
    # CDL update modes other than the current per-symbol mMIMO tests.
    for field in ("CDL2_pathFilters", "CDL2_rayDopplerHz"):
        torch_field = f"{field}_torch"
        values_torch = getattr(uplink, torch_field, None)
        if isinstance(values_torch, torch.Tensor):
            downlink[torch_field] = values_torch
            downlink[field] = lazy_numpy(
                values_torch, enabled=active_fidelity_mode() == "fast"
            )
        elif hasattr(uplink, field):
            downlink[field] = uplink[field]

    for field in ("CDL2_rayInitialCoefficients", "CDL2_pathGains"):
        torch_field = f"{field}_torch"
        values_torch = getattr(uplink, torch_field, None)
        if isinstance(values_torch, torch.Tensor):
            reciprocal = values_torch.transpose(-2, -1).contiguous()
            downlink[torch_field] = reciprocal
            downlink[field] = lazy_numpy(
                reciprocal, enabled=active_fidelity_mode() == "fast"
            )
        elif hasattr(uplink, field):
            values = _import_numpy().asarray(uplink[field])
            downlink[field] = _import_numpy().swapaxes(values, -2, -1)

    for field in (
        "CDL2_filterState",
        "CDL2_filterState_torch",
        "CDL2_nextTime",
    ):
        downlink.pop(field, None)


def _use_fast_pdsch_ue_batch(control, test_alloc, users, signal=None) -> bool:
    """Select the guarded CUDA batch only for independent PDSCH-only UEs."""

    if active_fidelity_mode() != "fast" or resolve_simulator_device().type != "cuda":
        return False
    if signal is not None and (
        not isinstance(signal, torch.Tensor) or signal.device.type != "cuda"
    ):
        return False
    if int(getattr(control, "N_UE", 0)) < 2 or bool(control.timeDomainSim):
        return False
    if bool(getattr(control, "usePuschRxForPdsch", 0)):
        return False
    if bool(getattr(control, "enable_EVM_calculation", 0)):
        return False
    if int(getattr(test_alloc, "pdsch", 0) or 0) < 1:
        return False
    if any(
        int(getattr(test_alloc, channel, 0) or 0)
        for channel in ("ssb", "pdcch", "csirs")
    ):
        return False
    return all(
        user.Mac.rx.alloc
        and all(allocation.type == "pdsch" for allocation in user.Mac.rx.alloc)
        for user in users
    )


def _skip_fast_pdsch_detection_slot(control, test_alloc, users) -> bool:
    """Skip state-free PDSCH detection before the requested TV slot."""

    if active_fidelity_mode() != "fast" or not bool(control.genTV.enable):
        return False
    if bool(control.genTV.forceSlotIdxFlag) or bool(control.timeDomainSim):
        return False
    if not bool(control.genTV.enableUE) or not users:
        return False
    if int(getattr(test_alloc, "pdsch", 0) or 0) < 1:
        return False
    if any(
        int(getattr(test_alloc, channel, 0) or 0)
        for channel in ("ssb", "pdcch", "csirs")
    ):
        return False
    raw_slots = control.genTV.slotIdx
    slot_values = (
        raw_slots
        if isinstance(raw_slots, (list, tuple, set))
        else raw_slots.reshape(-1).tolist()
        if hasattr(raw_slots, "reshape")
        else [raw_slots]
    )
    target_slots = {int(value) for value in slot_values}
    current_slot = int(users[0].Mac.Config.carrier.idxSlotInFrame)
    return current_slot not in target_slots


def resolve_simulator_device():
    """Resolve the active tensor device without importing policy at call sites."""

    from aerial_lls.runtime.numerical_policy import resolve_device

    return resolve_device()


def _receive_pdsch_users_batched(users, receive_inputs, *, pdsch_data_references=None):
    """Run compatible UE PDSCH receivers in one process and one CUDA context.

    The translated loop writes the same observable UE artifact once per UE and
    leaves the last overwrite on disk.  Fast mode instead defers only the last
    UE snapshot and writes it once after all independent receivers complete.
    The measured batch selector is one, so execute on the plan owner's already
    active explicit stream.  Creating a thread and a fresh CUDA stream per slot
    added launch jitter without any concurrency benefit.
    """

    if len(users) != len(receive_inputs):
        raise ValueError("PDSCH UE batch inputs must match the UE count")
    if not users:
        return users

    final_index = len(users) - 1
    shared_cache = {"lock": threading.Lock()}
    for index, (noisy, clean) in enumerate(receive_inputs):
        mode = "defer" if index == final_index else "skip"
        users[index] = UEreceiver(
            users[index],
            noisy,
            clean,
            pdsch_artifact_mode=mode,
            pdsch_shared_cache=shared_cache,
            pdsch_data_references=pdsch_data_references,
        )

    pdsch_state = users[final_index].Phy.Config.pdsch
    snapshot = getattr(pdsch_state, "tvArtifactSnapshot", None)
    if snapshot is not None:
        if write_pdsch_artifact_snapshot(snapshot):
            snapshot.SimCtrl.genTV.idx += 1
        pdsch_state.pop("tvArtifactSnapshot", None)
    return users


def _set_global_sim_ctrl(control) -> None:
    """Publish MATLAB's global ``SimCtrl`` before translated initializers run."""

    from aerial_lls.runtime.configuration_context import setSimCtrl

    setSimCtrl(control)


def L2Scheduler_UpdateSlotConfigBeforeTx(SimCtrl, gNB, UE):
    """Apply MATLAB's automatic PUSCH HARQ NDI/RV/retransmission update."""
    if not SimCtrl.puschHARQ.EnableAutoHARQ:
        return gNB, UE
    rv_table = list(SimCtrl.puschHARQ.rvTable)
    harq_state = gNB.Phy.Config.pusch[0].harqState
    for ue in UE:
        for pusch in ue.Mac.Config.pusch:
            key = f"hpid_{int(pusch.harqProcessID)}_rnti_{int(pusch.RNTI)}"
            attempts = int(getattr(harq_state.get(key, struct()), "rxAttemptCount", 0))
            ndi, rv = int(attempts == 0), rv_table[attempts % len(rv_table)]
            pusch.newDataIndicator, pusch.rvIndex = ndi, rv
            gnb_pusch = _scheduled_gnb_pusch(gNB.Mac.Config.pusch, pusch)
            if gnb_pusch is None:
                # updateUE intentionally retains a UE's last PUSCH config on
                # slots where that UE has no PUSCH allocation.  MATLAB's cell
                # indices keep those stale entries aligned with the current
                # gNB list; after zero-based YAML normalization, identify the
                # active entry by RNTI and skip a stale unscheduled UE.
                continue
            gnb_pusch.newDataIndicator, gnb_pusch.rvIndex = ndi, rv
            if attempts > 0 and "mcsIndex_retx" in pusch:
                index = attempts - 1
                for name in (
                    "mcsIndex",
                    "qamModOrder",
                    "rbSize",
                    "targetCodeRate",
                    "TBSize",
                ):
                    value = _scalar_or_sequence(pusch[f"{name}_retx"])[index]
                    pusch[name] = value
                    gnb_pusch[name] = value
    return gNB, UE


def _scheduled_gnb_pusch(gnb_pusch_list, ue_pusch):
    raw_index = int(getattr(ue_pusch, "gNB_idxPusch", -1))
    rnti = int(getattr(ue_pusch, "RNTI", -1))
    for index in (raw_index, raw_index - 1):
        if 0 <= index < len(gnb_pusch_list):
            candidate = gnb_pusch_list[index]
            if int(getattr(candidate, "RNTI", -2)) == rnti:
                return candidate
    return next(
        (
            candidate
            for candidate in gnb_pusch_list
            if int(getattr(candidate, "RNTI", -2)) == rnti
        ),
        None,
    )


def _initialize_optional_python(control, SysPar) -> None:
    import importlib

    source = SysPar.Chan[0].model_source if getattr(SysPar, "Chan", []) else "custom"
    if not (getattr(control.ml, "enable", 0) or source == "sionna"):
        return
    importlib.import_module("numpy")
    # Preserve MATLAB's dependency import order.  Mitsuba configures plugins
    # used by Sionna and must precede TensorFlow/Sionna initialization.
    importlib.import_module("matplotlib")
    importlib.import_module("mitsuba")
    tensorflow = importlib.import_module("tensorflow")
    stream = getattr(control, "matlabRngStream", None)
    tensorflow.random.set_seed(
        int(getattr(stream, "seed", getattr(control, "seed", 0)))
    )
    if source == "sionna":
        importlib.import_module("sionna")
    if getattr(control.alg, "LDPC_DMI_method", "") == "ML":
        control.ML.models.model_LDPC_DMI = tensorflow.keras.models.load_model(
            control.alg.LDPC_DMI_ML_model_path
        )


def _initialize_rf(SysPar) -> None:
    if getattr(SysPar.SimCtrl, "enable_UL_Rx_RF_impairments", 0):
        from aerial_lls.sim.configuration.initRF_UL_Rx import initRF_UL_Rx

        SysPar.RF = initRF_UL_Rx(SysPar)
    if getattr(SysPar.SimCtrl, "enable_DL_Tx_RF_impairments", 0):
        from aerial_lls.sim.configuration.initRF_DL_Tx import initRF_DL_Tx

        SysPar.RF = initRF_DL_Tx(SysPar)


def _collect_referenced_srs_tv_ids(bfw):
    """Collect referenced SRS TV identifiers in deduplicated numeric order."""
    all_tvs = sorted(
        {
            int(tv)
            for item in bfw
            for tv in _scalar_or_sequence(getattr(item, "srsTv", []))
        }
    )
    return all_tvs


def _convert_ul_receive_samples_to_numpy(rx, rx_prach):
    """Cross the existing host boundary for uplink compatibility samples."""
    if isinstance(rx, torch.Tensor):
        rx = rx.detach().cpu().numpy()
    if isinstance(rx_prach, torch.Tensor):
        rx_prach = rx_prach.detach().cpu().numpy()
    return (rx, rx_prach)


def _decode_srs_bfw_estimate(raw):
    """Decode compound complex values and restore MATLAB estimate dimensions."""
    import numpy as np

    estimate = (
        raw["re"] + 1j * raw["im"]
        if getattr(raw.dtype, "fields", None) and "re" in raw.dtype.fields
        else raw
    )
    # HDF5 dimensions are reversed relative to MATLAB arrays.
    if estimate.ndim > 1:
        estimate = np.transpose(estimate, tuple(reversed(range(estimate.ndim))))
    return estimate


def _resolve_srs_bfw_valid_prg_span(field, bw_table, indication, handle):
    """Resolve the slot-zero valid PRG span for one SRS indication."""
    config = int(field("configIndex"))
    bandwidth = int(field("bandwidthIndex"))
    position = int(field("frequencyPosition"))
    shift = int(field("frequencyShift"))
    _unused_hopping = int(field("frequencyHopping"))
    prg_l2 = int(field("prgSize"))
    prg = 2 if prg_l2 > 4 else prg_l2
    hop_start = shift
    for level in range(bandwidth + 1):
        m_srs = int(bw_table[config, 2 * level])
        n_b = int(bw_table[config, 2 * level + 1])
        # MATLAB's slot-zero expression is identical on both
        # sides of its frequency-hopping branch.
        n_index = (4 * position // m_srs) % n_b
        hop_start += m_srs * n_index
    start_valid = hop_start // prg
    l2_name = f"IND{indication}_HestToL2"
    n_valid = (
        int(handle[l2_name].shape[-1])
        if l2_name in handle and prg_l2 <= 4
        else int(bw_table[config, 2 * bandwidth]) // prg
    )
    return (start_valid, n_valid)


def _extend_srs_bfw_estimate_edges(n_valid, count, start_valid, target) -> None:
    """Extend valid SRS boundary estimates into the retained BFW buffer."""
    if n_valid > 0 and count:
        end_valid = start_valid + n_valid - 1
        if start_valid > 0:
            target[:start_valid] = target[start_valid]
        if end_valid < count - 1:
            target[end_valid + 1 : count] = target[end_valid]
    if count and count < target.shape[0]:
        target[count:] = target[count - 1]


def _resolve_ul_receive_compatibility_dispatch(rx_tensor, allocation):
    """Select the existing NumPy compatibility and mixed tensor receive paths."""
    mixed_tensor_dispatch = bool(
        rx_tensor is not None
        and int(getattr(allocation, "pusch", 0))
        and (
            int(getattr(allocation, "pucch", 0))
            or int(getattr(allocation, "srs", 0))
            or int(getattr(allocation, "prach", 0))
        )
        and (active_fidelity_mode() == "exact")
    )
    exact_numpy_ul_rx = (
        int(getattr(allocation, "pucch", 0))
        and (not int(getattr(allocation, "pusch", 0)))
        and (not int(getattr(allocation, "srs", 0)))
        or (
            int(getattr(allocation, "srs", 0))
            and (not int(getattr(allocation, "pusch", 0)))
            and (not int(getattr(allocation, "pucch", 0)))
            and (active_fidelity_mode() == "exact")
        )
        or mixed_tensor_dispatch
    )
    return (mixed_tensor_dispatch, exact_numpy_ul_rx)


def _load_combined_srs_bfw(SysPar) -> None:
    """Load referenced SRS estimates into BFW buffers for combined TVs."""
    import re
    from pathlib import Path

    import h5py
    import numpy as np

    bfw = getattr(SysPar, "bfw", [])
    if not bfw or "srsTv" not in bfw[0]:
        return
    dependency_root = getattr(SysPar.SimCtrl.genTV, "bfwDependencyTvDir", None)
    all_tvs = _collect_referenced_srs_tv_ids(bfw)
    directory = Path(dependency_root or SysPar.SimCtrl.genTV.tvDirName)
    for tv in all_tvs:
        prefix = "TVnr_ULMIX_" if tv > 21000 else "TVnr_"
        matches = sorted(directory.glob(f"{prefix}{tv:04d}_gNB_FAPI_s*.h5"))
        if not matches:
            raise FileNotFoundError(f"SRS TV for BFW {tv} was not found in {directory}")
        with h5py.File(matches[0], "r") as handle:
            # Match hdf5_load_chEst_map.m: only IND<n>_Hest (not normalized
            # or L2 projections), with buffer selection through PDU<n>.RNTI.
            fields = sorted(
                (name for name in handle if re.fullmatch(r"IND\d+_Hest", name)),
                key=lambda name: int(re.search(r"\d+", name).group()),
            )
            from aerial_lls.common.table_loader import loadTable

            bw_table = np.asarray(loadTable().srs_BW_table)
            for name in fields:
                indication = int(re.search(r"\d+", name).group())
                pdu_name = f"PDU{indication}"
                if pdu_name not in handle:
                    continue
                pdu = handle[pdu_name][()]

                def field(key):
                    return np.asarray(pdu[key]).reshape(-1)[0]

                raw = handle[name][()]
                estimate = _decode_srs_bfw_estimate(raw)
                buffer_index = int(field("RNTI")) - 1
                # MATLAB cell assignment may extend chan_BF for ULMIX RNTIs
                # beyond N_SRS_CHEST_BUFF; initgNB subsequently consumes only
                # the configured prefix, so those extra estimates are ignored.
                if buffer_index >= len(SysPar.chan_BF):
                    continue
                target = SysPar.chan_BF[buffer_index]
                count = min(target.shape[0], estimate.shape[0])
                target[:count, : estimate.shape[1], : estimate.shape[2]] = estimate[
                    :count
                ]
                start_valid, n_valid = _resolve_srs_bfw_valid_prg_span(
                    field=field, bw_table=bw_table, indication=indication, handle=handle
                )
                _extend_srs_bfw_estimate_edges(
                    n_valid=n_valid, count=count, start_valid=start_valid, target=target
                )
    SysPar.SimCtrl.genTV.srsTv = all_tvs


def _scalar_or_sequence(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return value
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.reshape(-1).tolist()
    except ModuleNotFoundError:
        pass
    return [value]


def _apply_freeze_state(control, frame, subframe, slot) -> None:
    stream = getattr(control, "matlabRngStream", None)
    if stream is None or not (
        getattr(control, "enable_freeze_tx", 0)
        or getattr(control, "enable_freeze_tx_and_channel", 0)
    ):
        return
    first = frame == subframe == slot == 0
    if first:
        control._freeze_rng_offset = stream.offset
    else:
        control._freeze_rng_resume_offset = stream.offset
        stream.offset = int(control._freeze_rng_offset)


def _restore_freeze_state(control) -> None:
    """Restore the pre-freeze RNG point before MATLAB's AWGN stage."""

    if not (
        getattr(control, "enable_freeze_tx", 0)
        or getattr(control, "enable_freeze_tx_and_channel", 0)
    ):
        return
    stream = getattr(control, "matlabRngStream", None)
    if stream is not None and "_freeze_rng_resume_offset" in control:
        stream.offset = int(control._freeze_rng_resume_offset)


def _prepare_ul_receive(SysPar, gNB, rx, rx_prach, channels, interferers):
    import math

    control, snr = SysPar.SimCtrl, channels[0].SNR
    allocation = SysPar.testAlloc
    rx_tensor = rx if isinstance(rx, torch.Tensor) else None
    prach_tensor = rx_prach if isinstance(rx_prach, torch.Tensor) else None
    mixed_tensor_dispatch, exact_numpy_ul_rx = (
        _resolve_ul_receive_compatibility_dispatch(rx_tensor, allocation)
    )
    if exact_numpy_ul_rx:
        # PUCCH and parity-lane SRS retain exact NumPy receive compatibility
        # islands.  Cross the host boundary before deterministic noise
        # injection so fp16 threshold cases reproduce the frozen LLS
        # artifacts bit for bit.  UE generation and channel transport remain
        # in Torch; the SRS performance lane uses its CUDA-native receiver.
        rx, rx_prach = _convert_ul_receive_samples_to_numpy(rx, rx_prach)
    scale = math.sqrt(10 ** (float(control.UL_Rx_power_scaling_dB) / 10))
    if control.timeDomainSim:
        clean = rx
        if control.enable_UL_Rx_RF_impairments:
            from aerial_lls.rf.receiver import addRfImpairments_UL_Rx

            rx = addRfImpairments_UL_Rx(SysPar, channels[0], rx)
        else:
            rx = addNoise(rx, snr, control)
            if interferers:
                rx, updated = addInterference(
                    rxSamp=rx,
                    SIR=interferers[0].SIR,
                    Chan_UL_interference=interferers,
                    carrier=SysPar.carrier,
                    SimCtrl=control,
                )
                interferers[:] = updated
                gNB.Phy.interfChan_UL = updated
        noisy = rx * scale
        if mixed_tensor_dispatch:
            noisy = torch.as_tensor(
                noisy, dtype=rx_tensor.dtype, device=rx_tensor.device
            )
            clean = torch.as_tensor(
                clean, dtype=rx_tensor.dtype, device=rx_tensor.device
            )
        return noisy, [], clean, []
    if control.enable_UL_Rx_RF_impairments:
        raise ValueError("timeDomainSim is needed for RF impairments simulations!")
    clean, prach_clean = rx * scale, rx_prach * scale
    if interferers:
        rx, updated = addInterference(
            rxSamp=rx,
            SIR=interferers[0].SIR,
            Chan_UL_interference=interferers,
            carrier=SysPar.carrier,
            SimCtrl=control,
        )
        interferers[:] = updated
        gNB.Phy.interfChan_UL = updated
    noisy = addNoise(rx, snr, control) * scale
    noisy_prach = addNoise(rx_prach, snr, control) * scale
    if mixed_tensor_dispatch:
        noisy = torch.as_tensor(noisy, dtype=rx_tensor.dtype, device=rx_tensor.device)
        clean = torch.as_tensor(clean, dtype=rx_tensor.dtype, device=rx_tensor.device)
        if prach_tensor is not None:
            noisy_prach = torch.as_tensor(
                noisy_prach, dtype=prach_tensor.dtype, device=prach_tensor.device
            )
            prach_clean = torch.as_tensor(
                prach_clean, dtype=prach_tensor.dtype, device=prach_tensor.device
            )
    return noisy, noisy_prach, clean, prach_clean


def _check_detection(allocation, control):
    if getattr(control, "printCheckDet", 0):
        return int(bool(checkDetError(allocation, control, 1)))
    return 0


def _sum_channel_outputs(accumulated, current):
    """Accumulate mixed NumPy/Torch UE channel outputs on the live device."""

    if accumulated is None:
        return current
    if isinstance(accumulated, torch.Tensor) and not isinstance(current, torch.Tensor):
        current = torch.as_tensor(
            current, dtype=accumulated.dtype, device=accumulated.device
        )
    elif isinstance(current, torch.Tensor) and not isinstance(
        accumulated, torch.Tensor
    ):
        accumulated = torch.as_tensor(
            accumulated, dtype=current.dtype, device=current.device
        )
    return accumulated + current


def _import_numpy():
    import numpy as np

    return np


def _write_debug_tx_channel_sidecar(SysPar, UE, Chan_UL) -> None:
    import os

    if not _debug_sidecar_enabled(os.getenv("LLS_DEBUG_TX_XTF_CASE"), SysPar):
        return
    path = f"{SysPar.SimCtrl.genTV.tvDirName}/{SysPar.SimCtrl.genTV.TVname}_debug_txSamp.h5"
    if not request_artifact("runsim.debug_tx", path, tuple(UE), tuple(Chan_UL)):
        raise RuntimeError("RUNSIM debug TX sidecar requires an artifact collector")


def _write_debug_rx_sidecar(SysPar, rxSamp_noNoise, rxSamp) -> None:
    import os

    if not _debug_sidecar_enabled(os.getenv("LLS_DEBUG_TX_XTF_CASE"), SysPar):
        return
    path = f"{SysPar.SimCtrl.genTV.tvDirName}/{SysPar.SimCtrl.genTV.TVname}_debug_rxSamp.h5"
    if not request_artifact("runsim.debug_rx", path, rxSamp_noNoise, rxSamp):
        raise RuntimeError("RUNSIM debug RX sidecar requires an artifact collector")


def _capture_ul_side_effects(control, UE, Chan_UL, Chan_DL, interferers) -> None:
    """Preserve MATLAB's optional per-slot logging and ML-dataset snapshots."""

    if getattr(control.genTV, "enable_logging_carrier_and_channel_info", 0):
        if "channel_info" not in control:
            control.channel_info = struct()
        control.channel_info.Chan_UL = Chan_UL
        control.channel_info.Chan_DL = Chan_DL
    dataset = getattr(getattr(control, "ml", struct()), "dataset", struct())
    if not getattr(dataset, "enable_save_dataset", 0):
        return
    dataset.Gtruth = [ue.Phy.Gtruth for ue in UE]
    dataset.Xtf = [ue.Phy.tx.Xtf for ue in UE]
    dataset.channel_model = Chan_UL[0]
    if interferers:
        dataset.interference_channel_model = interferers[0]


def _debug_sidecar_enabled(value, SysPar):
    import math

    if not getattr(SysPar.SimCtrl.genTV, "enable", 0):
        return False
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return False
    return not math.isnan(parsed)


# Public scheduler vocabulary used by the entity-owned executors.  The
# leading underscores above preserve the exact translated helper bodies;
# these aliases make the production boundary explicit and stable.
apply_freeze_state = _apply_freeze_state
capture_ul_side_effects = _capture_ul_side_effects
check_detection = _check_detection
couple_reciprocal_channel = _couple_reciprocal_channel
initialize_optional_python = _initialize_optional_python
initialize_rf = _initialize_rf
load_combined_srs_bfw = _load_combined_srs_bfw
prepare_ul_receive = _prepare_ul_receive
receive_pdsch_users_batched = _receive_pdsch_users_batched
restore_freeze_state = _restore_freeze_state
set_global_sim_ctrl = _set_global_sim_ctrl
skip_fast_pdsch_detection_slot = _skip_fast_pdsch_detection_slot
sum_channel_outputs = _sum_channel_outputs
use_fast_pdsch_ue_batch = _use_fast_pdsch_ue_batch
write_debug_rx_sidecar = _write_debug_rx_sidecar
write_debug_tx_channel_sidecar = _write_debug_tx_channel_sidecar
