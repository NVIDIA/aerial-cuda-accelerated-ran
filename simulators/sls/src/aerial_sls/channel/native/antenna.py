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

"""Antenna element radiation patterns + UPA steering / array factors.

Four antenna helpers:

- :func:`ut_array_factor` (UE / Rx side; LCS->GCS rotation + isotropic element
  pattern + per-element ULA steering, ``kron``).
- :func:`upa_array_factor` (BS / Tx side; 3GPP TR 38.901 sectorised element
  pattern + UPA steering with TXRU sub-array partitioning).

The 3GPP Table 7.5-2 / 7.5-4 angle-spread scaling constants (``C_phi`` /
``C_theta``) are re-exported here from :mod:`aerial_sls.shared.angle_spread`,
their single source of truth — they are shared with the small-scale-parameter
draw in :mod:`aerial_sls.channel.native.ssp`.

These are pure functions of antenna geometry + angles. Everything is fully
vectorized: ``phi`` / ``theta`` may be scalars or arbitrarily-shaped tensors and
the returned array factors are **batch-first** (a leading batch shape, then the
``2x2`` polarization block / the element axis), matching the README §4
convention (``A(m,n,p)`` -> torch ``(p,m,n)``).

Steering vectors have unit-modulus entries without ``1/sqrt(N)`` normalization.
The ``(Ny, repNum)`` TXRU array is flattened in column-major order using
``transpose(-2,-1).reshape(...)``.

:func:`upa_array_factor` derives its panel-local angles with the exact
TR 38.901 Clause 7.1.3 transform and uses them for the element pattern and phase ramps.
That is the same frame the inline NLOS transmit arrays in
:mod:`aerial_sls.channel.native.generation` use, so the LOS spike and the NLOS
clusters see one antenna geometry. Consequently the TXRU sub-array weights are
uniform (see :func:`_subarray_block`) rather than steered to ``90 + downtilt``.
"""

from __future__ import annotations

import math

import torch

from ...runtime import RuntimeContext
from ...shared.math import c_phi, c_theta

__all__ = [
    "_gcs_to_lcs_trig",
    "c_phi",
    "c_theta",
    "gcs_to_lcs",
    "upa_array_factor",
    "ut_array_factor",
]


def _as_real(x: torch.Tensor | float, runtime: RuntimeContext) -> torch.Tensor:
    return torch.as_tensor(x, dtype=runtime.real_dtype, device=runtime.device)


def _gcs_to_lcs_trig(
    theta: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    cb: torch.Tensor,
    sb: torch.Tensor,
    cg: torch.Tensor,
    sg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TR 38.901 Clause 7.1.3 GCS->LCS transform with pre-computed trig.

    Core implementation taking pre-computed cos/sin of beta and gamma.
    Returns ``(theta_lcs, phi_lcs, psi)`` in radians.
    """
    dphi = phi - alpha
    c_dphi, s_dphi = torch.cos(dphi), torch.sin(dphi)
    c_th, s_th = torch.cos(theta), torch.sin(theta)
    theta_lcs = torch.acos(cb * cg * c_th + (sb * cg * c_dphi - sg * s_dphi) * s_th)  # 7.1-7
    phi_lcs = torch.angle(  # 7.1-8
        torch.complex(
            cb * s_th * c_dphi - sb * c_th,
            cb * sg * c_th + (sb * sg * c_dphi + cg * s_dphi) * s_th,
        )
    )
    psi = torch.angle(  # 7.1-15
        torch.complex(
            sg * c_th * s_dphi + cg * (cb * s_th - sb * c_th * c_dphi),
            sg * c_dphi + sb * cg * s_dphi,
        )
    )
    return theta_lcs, phi_lcs, psi


def gcs_to_lcs(
    theta: torch.Tensor,
    phi: torch.Tensor,
    alpha: float | torch.Tensor,
    beta: float | torch.Tensor,
    gamma: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TR 38.901 Clause 7.1.3 GCS->LCS transform. All angles in radians.

    Maps a GCS direction ``(theta, phi)`` into the local frame of a panel with
    orientation ``alpha`` (bearing), ``beta`` (downtilt), ``gamma`` (slant), and
    returns the polarization basis rotation ``psi`` that (7.1-11) applies to the
    LCS field to express it in the GCS. Returns ``(theta_lcs, phi_lcs, psi)``.
    """
    runtime = RuntimeContext(device=theta.device, dtype=theta.dtype)
    alpha_t = _as_real(alpha, runtime)
    # Match codebase convention: for scalars, use math trig → _as_real; for tensors, use torch trig.
    if isinstance(beta, float):
        cb, sb = _as_real(math.cos(beta), runtime), _as_real(math.sin(beta), runtime)
    else:
        cb, sb = torch.cos(_as_real(beta, runtime)), torch.sin(_as_real(beta, runtime))
    if isinstance(gamma, float):
        cg, sg = _as_real(math.cos(gamma), runtime), _as_real(math.sin(gamma), runtime)
    else:
        cg, sg = torch.cos(_as_real(gamma, runtime)), torch.sin(_as_real(gamma, runtime))
    return _gcs_to_lcs_trig(theta, phi, alpha_t, cb, sb, cg, sg)


def _subarray_block(
    n: int, subarray: int, *, runtime: RuntimeContext | None = None
) -> torch.Tensor:
    """TXRU sub-array partition matrix ``(n, repNum)`` (``repNum = n/subarray``).

    TR 36.897 Clause 5.2.2 option-1: each element feeds exactly one TXRU, so the
    matrix is block-diagonal — ``repNum`` copies of a length-``subarray`` weight
    vector, entry ``(r, r // subarray)``. ``subarray = 1`` is exactly the identity.

    One function serves both axes. The weights are a **uniform**
    ``1/sqrt(subarray)`` either way: the element positions and phase ramps are
    already in the panel-local frame, whose boresight is theta' = 90 deg by
    construction, so the mechanical downtilt is carried entirely by the GCS->LCS
    transform (steering the sub-array by a further ``90 + downtilt`` cancels
    the tilt), and the model carries no
    electrical azimuth steering at all.

    Shared by :func:`upa_array_factor` (LOS spike) and the inline NLOS Tx array
    in :mod:`aerial_sls.channel.native.generation`.
    """
    runtime = runtime or RuntimeContext(device="cpu")
    complex_dtype, device = runtime.complex_dtype, runtime.device
    rep_num = n // subarray
    rows = torch.arange(n, device=device)
    blk = torch.zeros(n, rep_num, dtype=complex_dtype, device=device)
    blk[rows, rows // subarray] = 1.0 / math.sqrt(subarray)
    return blk


def ut_array_factor(
    ny: int,
    nz: int,
    phi: torch.Tensor | float,
    theta: torch.Tensor | float,
    ut_or: tuple[float, float, float] | torch.Tensor,
    pol: int,
    *,
    runtime: RuntimeContext | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """UE-side array factor.

    Args:
        ny: UE planar array dimension ``Nry``.
        nz: UE planar array dimension ``Nrz``.
        phi: arrival azimuth (rad), scalar or broadcastable tensor.
        theta: arrival zenith (rad), scalar or broadcastable tensor.
        ut_or: UE orientation ``(alpha, beta, gamma)`` = (bearing, tilt, slant),
            radians.
        pol: 1 (single) or 2 (cross-pol, 0/+90 deg slant).
        runtime: Placement and precision; inferred from angle tensors, or CPU float32.

    Returns:
        ``(Fr, f)`` where for batch shape ``B`` (``= broadcast(phi, theta)``):
        ``Fr`` is ``B`` (``pol == 1``) or ``(*B, 2, 2)`` (``pol == 2``), real;
        ``f`` is ``(*B, nz*ny)`` complex (``kron(steer_z, steer_y)``, unscaled).
    """
    reference = phi if torch.is_tensor(phi) else theta
    runtime = runtime or (
        RuntimeContext(device=reference.device, dtype=reference.dtype)
        if torch.is_tensor(reference)
        else RuntimeContext(device="cpu")
    )
    real_dtype, device = runtime.real_dtype, runtime.device
    if pol not in (1, 2):
        raise NotImplementedError(f"pol={pol!r} unsupported; UT_Array_Factor handles 1 or 2.")

    phi, theta = torch.broadcast_tensors(_as_real(phi, runtime), _as_real(theta, runtime))
    alpha, beta, gamma = (float(v) for v in ut_or)
    cb, sb = math.cos(beta), math.sin(beta)
    cg, sg = math.cos(gamma), math.sin(gamma)
    dphi = phi - alpha
    c_dphi, s_dphi = torch.cos(dphi), torch.sin(dphi)
    c_th, s_th = torch.cos(theta), torch.sin(theta)

    # LCS -> GCS rotation (3GPP TR 38.901 eq. 7.1-7/7.1-8) + polarisation angle.
    theta_1 = torch.acos(cb * cg * c_th + (sb * cg * c_dphi - sg * s_dphi) * s_th)
    phi_1 = torch.angle(
        torch.complex(
            cb * s_th * c_dphi - sb * c_th,
            cb * sg * c_th + (sb * sg * c_dphi + cg * s_dphi) * s_th,
        )
    )
    psi = torch.angle(
        torch.complex(
            sg * c_th * s_dphi + cg * (cb * s_th - sb * c_th * c_dphi),
            sg * c_dphi + sb * cg * s_dphi,
        )
    )

    if pol == 1:
        fr = torch.cos(psi)
    else:
        # 0/+90-degree slants form the identity, so Fr = U.
        cps, sps = torch.cos(psi), torch.sin(psi)
        fr = torch.stack(
            [torch.stack([cps, -sps], dim=-1), torch.stack([sps, cps], dim=-1)],
            dim=-2,
        )  # (*B, 2, 2)

    index_y = torch.arange(ny, dtype=real_dtype, device=device)
    index_z = torch.arange(nz, dtype=real_dtype, device=device)
    phase_y = math.pi * index_y * (torch.sin(theta_1) * torch.sin(phi_1))[..., None]
    phase_z = math.pi * index_z * torch.cos(theta_1)[..., None]
    steer_y = torch.polar(torch.ones_like(phase_y), phase_y)  # (*B, ny)
    steer_z = torch.polar(torch.ones_like(phase_z), phase_z)  # (*B, nz)
    # f = kron(steer_z, steer_y): f[..., iz*ny + iy] = steer_z[iz] * steer_y[iy].
    f = (steer_z[..., :, None] * steer_y[..., None, :]).reshape(*phi.shape, nz * ny)
    return fr, f


# Cross-pol slant matrix [cos(+pi/4) cos(-pi/4); sin(+pi/4) sin(-pi/4)]: port 0 is +45 deg,
# port 1 -45 deg, the order of gpu3gppchan's BS ant_polar_angles.
def _slant_pmat(*, runtime: RuntimeContext | None = None) -> torch.Tensor:
    runtime = runtime or RuntimeContext(device="cpu")
    real_dtype, device = runtime.real_dtype, runtime.device
    r = math.sqrt(0.5)
    return torch.tensor([[r, r], [r, -r]], dtype=real_dtype, device=device)


def upa_array_factor(
    ny: int,
    nz: int,
    phi: torch.Tensor | float,
    theta: torch.Tensor | float,
    th_o: float,
    pol: int,
    downtilt_deg: float,
    subarray_v: int,
    spacingz: float,
    subarray_h: int = 1,
    *,
    runtime: RuntimeContext | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BS-side array factor with TXRU sub-array partitioning.

    Args:
        ny: BS planar array dimension ``Nty``.
        nz: BS planar array dimension ``Ntz``.
        phi: departure azimuth (rad), scalar or broadcastable.
        theta: departure zenith (rad), scalar or broadcastable.
        th_o: cell azimuth orientation / boresight (rad).
        pol: 1 (single) or 2 (cross-pol, +45/-45 deg slant).
        downtilt_deg: mechanical/electrical downtilt (deg).
        subarray_v: vertical sub-array length (must divide ``nz``).
        spacingz: vertical element spacing (wavelengths).
        subarray_h: horizontal sub-array length (must divide ``ny``); ``1`` = none.
        runtime: Placement and precision; inferred from angle tensors, or CPU float32.

    Returns:
        ``(Ft, f)`` where for batch shape ``B``: ``Ft`` is ``B`` (``pol == 1``)
        or ``(*B, 2, 2)`` (``pol == 2``), real; ``f`` is ``(*B, repY*repZ)``
        complex (column-major ``tmpM_virt(:)``, unscaled), for
        ``repY = ny/subarray_h`` and ``repZ = nz/subarray_v``.
    """
    reference = phi if torch.is_tensor(phi) else theta
    runtime = runtime or (
        RuntimeContext(device=reference.device, dtype=reference.dtype)
        if torch.is_tensor(reference)
        else RuntimeContext(device="cpu")
    )
    real_dtype, device = runtime.real_dtype, runtime.device
    if pol not in (1, 2):
        raise NotImplementedError(f"pol={pol!r} unsupported; UPA_Array_Factor handles 1 or 2.")
    if nz % subarray_v != 0:
        raise ValueError(f"subarray_v={subarray_v} must divide nz={nz}.")
    if ny % subarray_h != 0:
        raise ValueError(f"subarray_h={subarray_h} must divide ny={ny}.")

    phi, theta = torch.broadcast_tensors(_as_real(phi, runtime), _as_real(theta, runtime))
    th_o = float(th_o)

    # TR 38.901 Clause 7.1.3: the panel-local angles drive the Table 7.3-1 element
    # pattern and the array phase alike (the element positions are in the panel
    # frame), and psi (7.1-11) rotates the LCS field into the GCS.
    theta_1, phi_1, psi = gcs_to_lcs(theta, phi, th_o, math.radians(downtilt_deg), 0.0)
    theta_3db = 65.0
    sla = 30.0
    phi_3db = 65.0
    a_max = 30.0
    g_max_el = 8.0
    a1 = -torch.clamp(12.0 * ((torch.rad2deg(theta_1) - 90.0) / theta_3db) ** 2, max=sla)
    a2 = -torch.clamp(12.0 * (torch.rad2deg(phi_1) / phi_3db) ** 2, max=a_max)
    pattern_db = -torch.clamp(-(a1 + a2), max=a_max)
    amp = 10.0 ** (0.05 * (pattern_db + g_max_el))

    if pol == 1:
        ft = amp
    else:
        ft = amp[..., None, None] * _slant_pmat(runtime=runtime)  # (*B, 2, 2)
        cps, sps = torch.cos(psi), torch.sin(psi)
        rot = torch.stack(
            [torch.stack([cps, -sps], dim=-1), torch.stack([sps, cps], dim=-1)], dim=-2
        )
        ft = torch.matmul(rot, ft)

    index_y = torch.arange(ny, dtype=real_dtype, device=device)
    index_z = torch.arange(nz, dtype=real_dtype, device=device)
    phase_y = math.pi * index_y * (torch.sin(theta_1) * torch.sin(phi_1))[..., None]
    phase_z = 2.0 * math.pi * spacingz * index_z * torch.cos(theta_1)[..., None]
    steer_y = torch.polar(torch.ones_like(phase_y), phase_y)  # (*B, ny)
    steer_z = torch.polar(torch.ones_like(phase_z), phase_z)  # (*B, nz)
    # tmpM = steer_y * steer_z.' (non-conjugate outer product): (*B, ny, nz).
    tmp_m = steer_y[..., :, None] * steer_z[..., None, :]

    # Sub-array partition: right-multiply combines columns (vertical), the
    # left-multiply combines rows (horizontal); subarray_h = 1 leaves tmp_m alone.
    rep_z = nz // subarray_v
    rep_y = ny // subarray_h
    sub_blk_v = _subarray_block(nz, subarray_v, runtime=runtime)
    sub_blk_h = _subarray_block(ny, subarray_h, runtime=runtime)

    tmp_m_virt = sub_blk_h.transpose(-2, -1) @ torch.matmul(tmp_m, sub_blk_v)  # (*B, repY, repZ)
    # f = tmpM_virt(:) (column-major): f[..., j*repY + iy] = tmpM_virt[..., iy, j].
    f = tmp_m_virt.transpose(-2, -1).reshape(*phi.shape, rep_y * rep_z)
    return ft, f
