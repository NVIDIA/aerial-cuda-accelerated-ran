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

"""CSI-RS measurements with an SRS-derived reciprocal MRT beam."""

from __future__ import annotations

from dataclasses import asdict, replace

import torch

from aerial_lls.channel.uma import UmaArray, uma_frequency_response
from aerial_lls.common.antenna_arrays import canonical_ue_panel
from aerial_lls.common.table_loader import _csirs_tables
from aerial_lls.csirs.detector import detCsirs_cuphy
from aerial_lls.csirs.mapping import compile_csirs_plan
from aerial_lls.csirs.waveform import genCsirs_cuphy
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables

from .channels import prepare_srs_links, sounding_time
from .measurement import curve_key, energies, gaussian
from .srs import _physical_estimates, _slot_inputs, make_srs_case, srs_profile


def _prepare(campaign, device, bs, rb):
    config = replace(
        replace(campaign, device=device, bs_rx=(bs,), cyclic_shifts=(1,)),
        srs_estimators=("mmse",),
        estimator_backend="eager",
    )
    case = make_srs_case(
        config, rx_antennas=bs, cyclic_shifts=1, estimator="mmse", slot=0
    )
    table = derive_srs_receiver_tables()
    ctable = _csirs_tables()
    prm = struct(
        StartRB=0,
        NrOfRBs=rb,
        CSIType=1,
        Row=2,
        FreqDomain=1,
        SymbL0=2,
        SymbL1=10,
        CDMType=0,
        FreqDensity=2,
        ScrambId=0,
        beta=1.0,
        idxSlotInFrame=1,
        N_symb_slot=14,
        enablePrcdBf=0,
        PM_W=None,
        enable_csirs_compression=0,
    )
    remap = torch.zeros((3276, 14), dtype=torch.uint8, device=device)
    tx, remap = genCsirs_cuphy(
        torch.zeros((3276, 14, 1), dtype=config.complex_dtype, device=device),
        [prm],
        ctable,
        remap,
    )
    plan = compile_csirs_plan(prm, ctable)
    return config, case, table, ctable, prm, tx, remap, plan


def _evaluate(cache, bs, rx, drop, snrs, rb):
    cfg, case, table, ctable, prm, tx, remap, plan = cache
    states, metadata = prepare_srs_links(cfg, bs, 1, drop)
    # Sound one UE port to form the beam; the reciprocal CSI-RS then reaches the full UE panel.
    clean_srs, noise_srs, _, _ = _slot_inputs(cfg, case, states, drop, 0)
    outputs = _physical_estimates(case, clean_srs + 0.1 * noise_srs, "mmse", table)
    out = outputs[0]
    first = int(out.startValidPrg)
    estimate = out.HestPhysical[first : first + rb // 4, :, 0]
    norms = torch.linalg.vector_norm(estimate, dim=1, keepdim=True)
    if bool((norms <= 0).any()):
        raise ValueError("zero SRS beam estimate")
    weights = (estimate.conj() / norms).repeat_interleave(48, dim=0)
    um, un, pol = canonical_ue_panel(rx)
    sounding_state = states[0]
    if sounding_state is None:
        raise ValueError("CSI-RS requires a physical UMa realization")
    state = replace(
        sounding_state,
        config=replace(
            sounding_state.config,
            ue_array=UmaArray(
                m=um, n=un, polarization_deg=(0.0,) if pol == 1 else (0.0, 90.0)
            ),
        ),
    )
    frequency = (
        torch.arange(3276, device=cfg.device, dtype=cfg.real_dtype) - 3276 // 2
    ) * 30e3
    csi_time = sounding_time(case.carrier, 1, 2)
    physical = uma_frequency_response(
        state,
        frequencies_hz=frequency,
        times_seconds=[csi_time],
        remove_large_scale_gain=True,
    )[..., 0]
    effective = torch.einsum("buk,kb->ku", physical[:, :, : 12 * rb], weights)
    padded = torch.zeros((3276, rx), dtype=cfg.complex_dtype, device=cfg.device)
    padded[: 12 * rb] = effective
    clean = tx * padded[:, None, :]
    power = clean[remap.bool()].abs().square().mean(dtype=torch.float64)
    scale = power.rsqrt().to(cfg.real_dtype)
    clean = clean * scale
    truth = (padded[torch.tensor(plan.k.copy(), device=cfg.device)] * scale).reshape(
        plan.group_count, 1, rx
    )
    control, _ = detCsirs_cuphy(clean, [prm], ctable, torch.zeros_like(remap))
    ce, cr = energies((control[0].Hest - truth).abs().square(), truth.abs().square())
    if ce / cr > 1e-10:
        raise ValueError(f"CSI-RS noiseless recovery failed {ce / cr}")
    noise = gaussian(clean.shape, cfg, drop, "csi-noise")
    rows = []
    for snr in snrs:
        added = noise * 10 ** (-snr / 20)
        output, _ = detCsirs_cuphy(
            clean + added, [prm], ctable, torch.zeros_like(remap)
        )
        e, r = energies((output[0].Hest - truth).abs().square(), truth.abs().square())
        rows.append(
            dict(
                key=curve_key(
                    "csirs",
                    bs_tx=bs,
                    ue_rx=rx,
                    csirs_ports=1,
                    symbols=(2,),
                    estimator="ls-despreading",
                    precoder="per-PRG-normalized-MRT-from-SRS-MMSE",
                    srs_received_snr_db=20,
                ),
                drop=drop,
                snr_db=snr,
                received_pilot_power=float(power * scale.double().square()),
                pilot_sample_count=int(remap.bool().sum()) * rx,
                error_energy=e,
                reference_energy=r,
                measured_noise_power=float(
                    added[remap.bool()].abs().square().mean(dtype=torch.float64)
                ),
                clean_nmse_linear=ce / cr,
            )
        )
    return rows, dict(
        drop=drop,
        channel=metadata[0],
        physical_config=asdict(state.config),
        srs_snr_db=20,
        srs_time_seconds=sounding_time(case.carrier, 0, 13),
        csirs_time_seconds=csi_time,
        received_pilot_power_before_normalization=float(power),
        clean_nmse_linear=ce / cr,
    )


def prepare(config, group):
    return _prepare(config, config.device, group.parameter, config.resource_blocks)


def evaluate(owner, cache, group, drop):
    return _evaluate(
        cache,
        group.parameter,
        group.rx,
        drop,
        cache[0].snr_db,
        cache[0].resource_blocks,
    )


def profiles(cache, group):
    config, case, _table, _ctable, prm, _tx, _remap, _plan = cache
    return [
        dict(
            srs=srs_profile(config, group.parameter, 1, case=case)[1],
            csirs=dict(
                start_prb=prm.StartRB,
                resource_blocks=prm.NrOfRBs,
                row=prm.Row,
                symbols_zero_based=[prm.SymbL0],
                slot=prm.idxSlotInFrame,
                density=1,
                cdm="none",
                scrambling_id=prm.ScrambId,
                ports=1,
                srs_received_snr_db=20,
                ue_rx=group.rx,
            ),
        )
    ]
