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

"""Clamp sites of the deployed network and the clamp-mode configuration.

The deployed network replaces the smooth saturations of the trained model by cheaper clamps at a fixed set of *clamp
sites*. Each site belongs to a family and runs in one mode:

* families: ``pn`` (saturation after a power normalisation), ``guard`` (residual guard of a windowed-attention block,
  applied after the attention and after the feed-forward, site name ``<block>#attn`` / ``<block>#ffn``), ``gmc``
  (upper clamp of the gated feed-forward), ``tanh`` (soft clamp of the dense stages, kept as is);
* modes: ``smooth`` (square-root form, constants exported as ``sm_*`` tensors), ``hard`` (``max(min(v, hi), lo)`` with
  calibrated per-channel bounds) and ``poly`` (quadratic polynomial corners).
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F

# pn sites: name -> (channels, consumer operator, consumer kind, space-to-depth factor to the consumer, stage index)
PN_SAT: Dict[str, Tuple[int, Optional[str], str, int, int]] = {
    "embed.proj.v4_dn": (16, "embed.proj.v4_dconv1", "conv_zero", 1, 0),
    "enc_stages.1.swin.blocks.0.norm": (64, "enc_stages.1.swin.blocks.0.dense", "bd", 1, 2),
    "bottleneck.swin.blocks.0.norm": (128, "bottleneck.swin.blocks.0.dense", "bd", 1, 4),
    "dec_stages.0.up.skip_norm": (256, "dec_stages.0.up.skip_geglu_dw.0", "bd", 1, 5),
    "dec_stages.1.up.skip_norm": (128, "dec_stages.1.up.cg_reduce", "bd", 4, 7),
    "dec_stages.1.swin.blocks.0.norm": (64, "dec_stages.1.swin.blocks.0.dense", "bd", 1, 8),
    "dec_stages.2.up.skip_norm": (64, "dec_stages.2.up.cg_reduce", "bd", 4, 9),
    "embed_skip_feat.direct_norm._pw": (32, None, "gelu", 1, 11),
}
# windowed-attention blocks: prefix -> (channels, feed-forward kind, stage index)
SWIN_BLOCKS: Dict[str, Tuple[int, str, int]] = {
    "enc_stages.0.swin.block": (32, "gelu", 1),
    "enc_stages.2.swin.block": (128, "gelu", 3),
    "dec_stages.0.swin.block": (128, "gelu", 6),
    "dec_stages.2.swin.block": (32, "geglu", 10),
}
# gated feed-forward upper clamp: prefix -> (gated width, stage index)
GMC_SITES: Dict[str, Tuple[int, int]] = {"dec_stages.2.swin.block.feed_forward": (64, 10)}
# soft-clamp sites: name of the beta parameter -> (module prefix holding the optional hc_tanh_* tensors, stage index)
TANH_SITES: Dict[str, Tuple[str, int]] = {
    "enc_stages.1.swin.blocks.0.beta": ("enc_stages.1.swin.blocks.0", 2),
    "bottleneck.swin.blocks.0.beta": ("bottleneck.swin.blocks.0", 4),
    "dec_stages.0.up.soft_clamp_beta": ("dec_stages.0.up", 5),
    "dec_stages.1.up.cg_geglu_beta": ("dec_stages.1.up", 7),
    "dec_stages.1.swin.blocks.0.beta": ("dec_stages.1.swin.blocks.0", 8),
}

SMOOTH_FORMULA = (
    "fp32 RN, ops in this order (torch): smin(v,b,t): d=v-b; q=d*d; t2=t*t; q=q+t2; r=sqrt(q) [correctly rounded]; "
    "s=v+b; y=s-r; y=0.5*y.  smax(v,a,t): d=v-a; q=d*d; t2=t*t; q=q+t2; r=sqrt(q); s=v+a; y=s+r; y=0.5*y.  "
    "clamp = smax(smin(v, hi, thi), lo, tlo).  pn_sat: v = x*s + b with s = rsqrt(sq+1e-3)*w (two roundings: mul then "
    "add, no fma).  hi/lo/thi/tlo exported as <site>.sm_hi/sm_lo/sm_thi/sm_tlo (thi = softplus(clamp_tb)+1e-4 etc. in "
    "fp32 torch); guard: hi = clamp_a + softplus(clamp_gap); gmc: smin(h, gmc_b, softplus(gmc_log_tau)+1e-4).  "
    "Power-of-two scalings of (v, a, b, t) commute exactly.")
POLY_FORMULA = (
    "fp32 RN: d=v-b; t=k-|d|; t=max(t,0); m=min(v,b) [smax: max(v,a)]; u=t*t; y=fma(-u,c,m) [smax: fma(u,c,m)], "
    "single-rounding fma; c=fp32_RN(0.25/k) from float64; clamp=smax(smin(v,hi,khi),lo,klo)")
FORMULA = {
    "hard": "max(min(alpha*v+beta, hi), lo)  (alpha/beta only where hc_*alpha/beta exist)",
    "poly": ("smax(smin(v, hi; khi), lo; klo); smin(v,b;k) = min(v,b) - k*h*h/4, smax(v,a;k) = max(v,a) + k*h*h/4, "
             "h = max(k - |v-b|, 0)/k; k = hc_*klo/khi (else poly_k * tau)"),
    "smooth": "original sqrt smooth clamp: smax(smin(v, sm_hi; sm_thi), sm_lo; sm_tlo), see smooth_formula",
}
FORMULA_GMC = {
    "hard": "min(alpha*h+beta, hi)",
    "poly": "smin(h, hi; khi) (upper only)",
    "smooth": "original sqrt: smin(h, sm_hi; sm_thi) (upper only), see smooth_formula",
}


@dataclass
class ClampConfig:
    """Clamp mode per family with per-site overrides.

    Attributes:
        pn: Mode of the ``pn`` family.
        guard: Mode of the ``guard`` family.
        gmc: Mode of the ``gmc`` family.
        site: Per-site mode overrides, ``{site: mode}``.
        tanh: Mode of the soft-clamp family.
        poly_k: Corner width factor of the ``poly`` mode.
    """

    pn: str = "smooth"
    guard: str = "smooth"
    gmc: str = "smooth"
    site: Dict[str, str] = field(default_factory=dict)
    tanh: str = "tanh"
    poly_k: float = 2.0

    @classmethod
    def from_meta(cls, cfg: Optional[Mapping[str, Any]]) -> "ClampConfig":
        """Build the configuration from the ``cfg`` dictionary of a deploy bundle (all-smooth defaults + overrides)."""
        out = cls()
        for key, value in (cfg or {}).items():
            if not hasattr(out, key):
                raise KeyError(f"unknown clamp configuration field {key!r}")
            setattr(out, key, dict(value) if key == "site" else value)
        return out

    def mode_of(self, family: str, site: str) -> str:
        """Mode of a site: its override, else the mode of its family."""
        return self.site.get(site, getattr(self, family))

    def to_dict(self) -> Dict[str, Any]:
        """Dictionary form (the ``cfg`` field of ``hc_numerics.json``) as it was given, without the defaults."""
        return {"pn": self.pn, "guard": self.guard, "gmc": self.gmc, "site": dict(self.site)}


def all_sites() -> List[str]:
    """Names of the pn, guard and gmc clamp sites in export order."""
    sites = list(PN_SAT)
    for block in SWIN_BLOCKS:
        sites += [block + "#attn", block + "#ffn"]
    return sites + list(GMC_SITES)


def site_family(site: str) -> str:
    """Family of a clamp site: ``pn``, ``guard`` or ``gmc``."""
    if site in PN_SAT:
        return "pn"
    return "guard" if "#" in site else "gmc"


def _softplus_eps(t: torch.Tensor) -> torch.Tensor:
    """``softplus(t) + 1e-4``: the width of a smooth corner."""
    return F.softplus(t) + 1e-4


def smooth_params(params: Mapping[str, torch.Tensor], pn: str) -> Dict[str, torch.Tensor]:
    """fp32 scalars ``lo``, ``hi``, ``tlo``, ``thi`` of a smooth (square-root) pn site."""
    return dict(lo=params[pn + ".clamp_a"].float().reshape(()), hi=params[pn + ".clamp_b"].float().reshape(()),
                tlo=_softplus_eps(params[pn + ".clamp_ta"]).float().reshape(()),
                thi=_softplus_eps(params[pn + ".clamp_tb"]).float().reshape(()))


def smooth_tensors(params: Mapping[str, torch.Tensor], clamp: ClampConfig) -> Dict[str, torch.Tensor]:
    """Explicit fp32 constants of every smooth (square-root) clamp site.

    Args:
        params: Trained parameters of the deployed network.
        clamp: Clamp configuration.

    Returns:
        ``<pn>.sm_{lo,hi,tlo,thi}``, ``<block>.sm_{attn,ffn}_{lo,hi,tlo,thi}`` and ``<ff>.sm_{hi,thi}`` tensors; empty
        when no site is smooth.
    """
    out: Dict[str, torch.Tensor] = {}
    for site in all_sites():
        family = site_family(site)
        if family == "pn":
            if clamp.mode_of("pn", site) != "smooth" or site + ".fold_lo" in params:
                continue
            out.update({site + ".sm_lo": params[site + ".clamp_a"], site + ".sm_hi": params[site + ".clamp_b"],
                        site + ".sm_tlo": _softplus_eps(params[site + ".clamp_ta"]),
                        site + ".sm_thi": _softplus_eps(params[site + ".clamp_tb"])})
        elif family == "guard":
            if clamp.mode_of("guard", site) != "smooth":
                continue
            block, which = site.split("#")
            lo = params[block + ".clamp_a"]
            out.update({
                f"{block}.sm_{which}_lo": lo,
                f"{block}.sm_{which}_hi": lo + F.softplus(params[block + ".clamp_gap"]),
                f"{block}.sm_{which}_tlo": _softplus_eps(params[block + ".clamp_ta"]),
                f"{block}.sm_{which}_thi": _softplus_eps(params[block + ".clamp_tb"])})
        else:
            if clamp.mode_of("gmc", site) != "smooth":
                continue
            out.update({site + ".sm_hi": params[site + ".gmc_b"],
                        site + ".sm_thi": _softplus_eps(params[site + ".gmc_log_tau"].float())})
    return {k: v.detach().float() for k, v in out.items()}


def site_table(params: Mapping[str, torch.Tensor], clamp: ClampConfig) -> Dict[str, Dict[str, Any]]:
    """Per-site description written to ``hc_numerics.json`` (the runtime reads the ``mode`` of each site).

    Args:
        params: Trained parameters of the deployed network.
        clamp: Clamp configuration.

    Returns:
        ``{site: {stage, family, mode, folded, consumer, tensors, formula}}`` (soft-clamp and affine-norm sites carry
        fewer fields).
    """
    rows: Dict[str, Dict[str, Any]] = {}
    for site in all_sites():
        family = site_family(site)
        if family == "pn":
            _, consumer, _, _, stage = PN_SAT[site]
            mode = clamp.mode_of("pn", site)
            folded = site + ".fold_lo" in params
            names = [k for k in params if k.startswith(site + ".")]
            if mode == "smooth" and not folded:
                names += [site + ".sm_" + x for x in ("lo", "hi", "tlo", "thi")]
        elif family == "guard":
            block, which = site.split("#")
            stage = SWIN_BLOCKS[block][2]
            mode = clamp.mode_of("guard", site)
            folded, consumer = False, None
            names = [k for k in params if k.startswith(f"{block}.hc_{which}_")] or (
                [block + n for n in (".clamp_a", ".clamp_gap", ".clamp_ta", ".clamp_tb")]
                + [f"{block}.sm_{which}_{x}" for x in ("lo", "hi", "tlo", "thi")])
        else:
            stage = GMC_SITES[site][1]
            mode = clamp.mode_of("gmc", site)
            folded, consumer = False, None
            names = [k for k in params if k.startswith(site + ".hc_")] or [
                site + ".gmc_b", site + ".gmc_log_tau", site + ".sm_hi", site + ".sm_thi"]
        formula = FORMULA_GMC if family == "gmc" else FORMULA
        rows[site] = dict(stage=stage, family=family, mode=mode, folded=folded, consumer=consumer,
                          tensors=sorted(names), formula=formula.get(mode, mode))
    for site, (prefix, stage) in TANH_SITES.items():
        names = sorted(k for k in params if k.startswith(prefix + ".hc_tanh_"))
        mode = clamp.site.get(site, clamp.tanh)
        if not names and site not in params:
            continue
        rows[site] = dict(stage=stage, family="tanh", mode=mode, folded=False, consumer=None,
                          formula="max(min(alpha*clamp(x,+-64)+beta, hi), lo)" if mode == "hard" else "bf*tanh(x/bf)",
                          tensors=names + [site])
    for block, (_, _, stage) in SWIN_BLOCKS.items():
        for norm in ("window_norm", "ff_norm"):
            rows[f"{block}.{norm}"] = dict(stage=stage, family="pn_plain", mode="affine",
                                           folded=f"{block}.{norm}.folded" in params)
    return rows
