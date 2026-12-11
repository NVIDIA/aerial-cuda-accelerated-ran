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


"""Boundary format of the activations exchanged between the fused kernel stages of the runtime.

The activations at the stage boundaries are stored as FP8 (E4M3FN) codes. Each boundary has a *mode*:

* ``pt``: one power-of-two scale per tensor, ``T^ = e4m3(T / s) * s``;
* ``qop``: *consumer-native* codes: the producer emits exactly the FP8 input of its consumer, so the consumer reads the
  codes directly. Depending on the boundary the code domain is the raw tensor (``raw``: ``S0``, ``S1``, ``S2``), the
  tensor after the affine and the hard clamp of the consumer's normalisation (``pn_hard``: ``PS0``, and ``PS1`` /
  ``PS2`` for hard sites), after its square-root clamp (``pn_smooth``: ``PS1`` / ``PS2`` for smooth sites) or after its
  plain affine (``pn_plain``: ``E``, ``U0``; the residual path rebuilds ``T^ = e4m3(code) * sA / a - b / a``).

``make_boundary_specs`` turns a modes string and the calibrated scales into one spec per boundary;
``boundary_params`` turns the specs into the ``<boundary>.abi_*`` tensors of the weight file.
"""
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import torch

from quant.clamp import ClampConfig, smooth_params
from quant.fp8 import act_key, e4m3_round, e4m3_round_ste

BOUNDARIES: List[str] = ["E", "D", "S0", "S1", "S2", "PS0", "U0", "PS1", "PS2", "DS2"]

# consumer-native ("qop") definitions that exist for every numerics recipe
QOP: Dict[str, Dict[str, Any]] = {
    "S0": dict(kind="raw", qop="enc_stages.0.pool.linear"),
    "S1": dict(kind="raw", qop="enc_stages.1.pool.linear"),
    "S2": dict(kind="raw", qop="enc_stages.2.pool.linear"),
    "PS0": dict(kind="pn_hard", qop="dec_stages.0.up.skip_geglu_dw.0", pn="dec_stages.0.up.skip_norm", ch=(0, 128)),
    "E": dict(kind="pn_plain", qop="enc_stages.0.swin.block.window_attention.to_qkv",
              pn="enc_stages.0.swin.block.window_norm"),
    "U0": dict(kind="pn_plain", qop="dec_stages.0.swin.block.window_attention.to_qkv",
               pn="dec_stages.0.swin.block.window_norm"),
}
# consumer-native codes that need a hard or smooth (and unfolded) normalisation clamp at the consumer
QOP_CLAMPED: Dict[str, Dict[str, Any]] = {
    "PS1": dict(kind="pn_hard", qop="dec_stages.1.up.cg_reduce", pn="dec_stages.1.up.skip_norm", ch=(0, 64),
                need_hard=True),
    "PS2": dict(kind="pn_hard", qop="dec_stages.2.up.cg_reduce", pn="dec_stages.2.up.skip_norm", ch=(0, 32),
                need_hard=True),
}
PN_EPS = 1e-3
SMOOTH_BOUND_LIMIT = 64.0      # the consumer's guard on a smooth-clamped value (``max(hi, lo) + tlo / 2`` and ``lo``)


def smooth_bounds_ok(smooth: Mapping[str, torch.Tensor]) -> bool:
    """True if the consumer's +-64 guard is a no-op on the clamped value of a smooth normalisation site."""
    return (max(smooth["hi"].item(), smooth["lo"].item()) + smooth["tlo"].item() / 2 <= SMOOTH_BOUND_LIMIT
            and smooth["lo"].item() >= -SMOOTH_BOUND_LIMIT)


@torch.no_grad()
def limit_smooth_bounds(params: Dict[str, torch.Tensor], clamp: ClampConfig, margin: float = 0.01) -> List[str]:
    """Pull the smooth clamp bounds of the sites that the consumer-native boundaries read inside the guard range.

    The bounds ``clamp_b`` / ``clamp_a`` start at +-64 and only move towards the activation range while the network
    trains, so a network that has not trained long has bounds that the consumer's +-64 guard rejects (``max(hi, lo) +
    tlo / 2`` is above 64). A bound that far from the activations does not saturate, so moving it just inside the
    range keeps the function of the network. ``params`` is changed in place.

    Args:
        params: Parameters of the network (the tensors of the changed bounds are replaced, not edited).
        clamp: Clamp configuration (only sites in smooth mode are looked at).
        margin: Distance kept from the limit.

    Returns:
        The changed sites with their old and new bounds, as text lines (empty if nothing had to move).
    """
    changed: List[str] = []
    for spec in QOP_CLAMPED.values():
        site = spec["pn"]
        if clamp.mode_of("pn", site) != "smooth" or site + ".clamp_b" not in params:
            continue
        smooth = smooth_params(params, site)
        if smooth_bounds_ok(smooth):
            continue
        top = SMOOTH_BOUND_LIMIT - smooth["tlo"].item() / 2 - margin
        hi = min(smooth["hi"].item(), top)
        lo = min(max(smooth["lo"].item(), -SMOOTH_BOUND_LIMIT + margin), top)
        params[site + ".clamp_b"] = torch.full_like(params[site + ".clamp_b"], hi)
        params[site + ".clamp_a"] = torch.full_like(params[site + ".clamp_a"], lo)
        changed.append(f"{site}: hi {smooth['hi'].item():.3f} -> {hi:.3f}, lo {smooth['lo'].item():.3f} -> {lo:.3f}")
    return changed
PS_LINEAR = "dec_stages.2.up.linear"
PRESETS: Dict[str, str] = {
    "body_cr": "S0:qop,S1:qop,S2:qop,PS0:qop,U0:pt,PS1:qop,PS2:qop",   # all-hard numerics
    "body": "S0:qop,S1:qop,S2:qop,PS0:qop,U0:pt,PS1:pt,PS2:pt",         # hybrid numerics (smooth skip norms)
    "body_cheap": "S0:qop,S2:qop,PS0:qop,U0:pt,PS1:pt",
    "all": "E:pt,D:pt,DS2:pt,S0:qop,S1:qop,S2:qop,PS0:qop,U0:pt,PS1:pt,PS2:pt",
    "none": "none",
}


def parse_modes(spec: Union[str, Mapping[str, str]], default: str = "pt") -> Dict[str, str]:
    """Parse a modes string such as ``"S0:qop,U0:pt,PS1"``, a preset name or a dictionary into ``{boundary: mode}``."""
    if isinstance(spec, Mapping):
        return dict(spec)
    spec = PRESETS.get(spec, spec)
    out: Dict[str, str] = {}
    for token in filter(None, spec.split(",")):
        if token == "none":
            continue
        name, mode = (token.split(":") + [default])[:2]
        if name == "all":
            out.update({b: mode for b in BOUNDARIES})
        else:
            if name not in BOUNDARIES:
                raise ValueError(f"unknown boundary {name!r}")
            out[name] = mode
    return out


def _qop_available(name: str, params: Mapping[str, torch.Tensor], clamp: ClampConfig) -> bool:
    """Whether the ``qop`` mode is defined for a boundary under the clamp configuration and the parameters."""
    if name in QOP:
        return True
    if name not in QOP_CLAMPED:
        return False
    pn = QOP_CLAMPED[name]["pn"]
    mode = clamp.mode_of("pn", pn)
    if pn + ".fold_lo" in params:
        return False
    return (mode in ("hard", "poly") and pn + ".hc_lo" in params) or mode == "smooth"


def pn_affine_params(params: Mapping[str, torch.Tensor], pn: str, channels: Optional[Tuple[int, int]] = None
                     ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Affine ``a * x + b`` of a power normalisation and its calibrated bounds, optionally of a channel range.

    Returns:
        ``(a, b, lo, hi)``; ``lo`` / ``hi`` are ``None`` when the site has no calibrated bounds.
    """
    a = torch.rsqrt(params[pn + ".running_sqmean"].float() + PN_EPS) * params[pn + ".weight"].float()
    b = params[pn + ".bias"].float()
    lo, hi = params.get(pn + ".hc_lo"), params.get(pn + ".hc_hi")
    if channels is not None:
        a, b = a[channels[0]:channels[1]], b[channels[0]:channels[1]]
        lo = lo[channels[0]:channels[1]] if lo is not None else None
        hi = hi[channels[0]:channels[1]] if hi is not None else None
    return a, b, lo, hi


def qop_spec(name: str, params: Mapping[str, torch.Tensor], act_scales: Mapping[str, float],
             clamp: ClampConfig) -> Dict[str, Any]:
    """Describe the consumer-native code domain of a boundary."""
    if name in QOP:
        spec = dict(QOP[name])
    else:
        if not _qop_available(name, params, clamp):
            raise ValueError(f"{name}: qop needs a hard or smooth, unfolded {QOP_CLAMPED[name]['pn']}")
        spec = dict(QOP_CLAMPED[name])
        pn_mode = clamp.mode_of("pn", spec["pn"])
        if pn_mode == "poly":
            raise NotImplementedError(f"{name}: consumer-native codes of a poly clamp site are not supported")
        if pn_mode == "smooth":
            spec["kind"] = "pn_smooth"
    spec["sA"] = float(act_scales[act_key(spec["qop"])])
    if spec["kind"] in ("pn_plain", "pn_hard", "pn_smooth"):
        a, b, lo, hi = pn_affine_params(params, spec["pn"], spec.get("ch"))
        spec.update(a=a, b=b)
        if spec["kind"] == "pn_smooth":
            smooth = smooth_params(params, spec["pn"])
            spec.update(smooth)
            # the consumer's +-64 guard must be a no-op on the clamped value
            if not smooth_bounds_ok(smooth):
                raise ValueError(
                    f"{name}: sqrt-clamp bounds outside +-{SMOOTH_BOUND_LIMIT:g} at {spec['pn']} (hi "
                    f"{smooth['hi'].item():.3f}, lo {smooth['lo'].item():.3f}, tlo {smooth['tlo'].item():.3f}; "
                    f"max(hi, lo) + tlo / 2 must be <= {SMOOTH_BOUND_LIMIT:g}). The bounds start at +-64 and tighten "
                    "while the network trains: set quant.limit_smooth_bounds true or train longer")
        elif spec["kind"] == "pn_hard":
            if lo is None:
                raise ValueError(f"{name}: qop needs a hard normalisation clamp with calibrated bounds")
            spec.update(lo=lo.float(), hi=hi.float())
            if spec.get("need_hard") and not (hi.max().item() <= 64 and lo.min().item() >= -64):
                raise ValueError(f"{name}: normalisation bounds outside +-64")
    return spec


def make_boundary_specs(modes: Union[str, Mapping[str, str]], scales: Mapping[str, Mapping[str, Any]],
                        params: Mapping[str, torch.Tensor], act_scales: Mapping[str, float], clamp: ClampConfig,
                        p2_fold: bool = True) -> Dict[str, Dict[str, Any]]:
    """Build the spec of every boundary that is not ``off``.

    Args:
        modes: Modes string, preset name or ``{boundary: mode}``.
        scales: Calibrated scales ``{boundary: {mode: scale}}`` for the modes other than ``qop``.
        params: Trained parameters (fp32, on the export device).
        act_scales: Activation scales of the quantised operators ``{operator key: scale}``.
        clamp: Clamp configuration.
        p2_fold: Whether the producer of ``PS2`` folds the linear epilogue and the encode affine into one fma.

    Returns:
        ``{boundary: spec}`` in the order of ``modes``.
    """
    specs: Dict[str, Dict[str, Any]] = {}
    for name, mode in parse_modes(modes).items():
        if mode == "off":
            continue
        spec: Dict[str, Any] = dict(mode=mode)
        if mode == "qop":
            spec["qop"] = qop_spec(name, params, act_scales, clamp)
            if name == "PS2" and spec["qop"]["kind"] == "pn_hard":
                spec["p2_fold"] = bool(p2_fold)
                spec["ps_bias"] = params[PS_LINEAR + ".bias"].float()
            elif name == "PS2":
                spec["p2_fold"] = False
        else:
            scale = scales[name][mode]
            spec["scale"] = torch.as_tensor(scale, dtype=torch.float32) if torch.is_tensor(scale) else float(scale)
        specs[name] = spec
    return specs


def deq_affine(qop: Mapping[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-channel constants ``(mul, add)`` of a ``pn_plain`` boundary: ``x = e4m3(code) * mul + add``."""
    a, b = qop["a"].float(), qop["b"].float()
    return qop["sA"] / a, -b / a


def boundary_params(specs: Mapping[str, Mapping[str, Any]]) -> Dict[str, torch.Tensor]:
    """Weight-file tensors ``<boundary>.abi_*`` of the boundary specs.

    Returns:
        ``{name: tensor}`` in boundary order: ``abi_scale`` for every boundary; ``abi_deq_mul`` / ``abi_deq_add`` for
        ``pn_plain``; ``abi_enc_{mul,add,lo,hi}`` (and ``tlo`` / ``thi`` for ``pn_smooth``) for the clamped producers.
    """
    out: Dict[str, torch.Tensor] = {}
    for name, spec in specs.items():
        if spec["mode"] != "qop":
            scale = spec["scale"]
            out[name + ".abi_scale"] = scale.float().cpu() if torch.is_tensor(scale) \
                else torch.tensor(float(scale), dtype=torch.float32)
            continue
        q = spec["qop"]
        s = q["sA"]
        out[name + ".abi_scale"] = torch.tensor(s, dtype=torch.float32)
        if q["kind"] == "pn_plain":
            mul, add = deq_affine(q)
            out[name + ".abi_deq_mul"], out[name + ".abi_deq_add"] = mul.float(), add.float()
        elif q["kind"] == "pn_smooth":
            channels = q["a"].numel()
            out[name + ".abi_enc_mul"], out[name + ".abi_enc_add"] = (q["a"] / s).float(), (q["b"] / s).float()
            for key in ("lo", "hi", "tlo", "thi"):
                out[name + ".abi_enc_" + key] = (q[key].float().cpu() / s).expand(channels).contiguous()
        elif q["kind"] == "pn_hard":
            out[name + ".abi_enc_mul"], out[name + ".abi_enc_add"] = (q["a"] / s).float(), (q["b"] / s).float()
            out[name + ".abi_enc_lo"], out[name + ".abi_enc_hi"] = (q["lo"] / s).float(), (q["hi"] / s).float()
    return out


# ------------------------------------------------------------------------------------------------ fake quantisation
def _per_channel(value: Any, device: torch.device) -> Any:
    """Scalar or [C] constant as a float that broadcasts against a [B, C, H] tensor."""
    if not torch.is_tensor(value):
        return value
    value = value.to(device=device, dtype=torch.float32)
    return value if value.dim() == 0 else value.reshape(1, -1, 1)


def _smooth_clamp(v: torch.Tensor, q: Mapping[str, Any]) -> torch.Tensor:
    """Two-sided square-root clamp of a ``pn_smooth`` boundary: upper side first, then the lower side."""
    dev = v.device
    hi, thi, lo, tlo = (q[k].to(dev) for k in ("hi", "thi", "lo", "tlo"))
    v = 0.5 * (v + hi - torch.sqrt((v - hi) ** 2 + thi * thi))
    return 0.5 * (v + lo + torch.sqrt((v - lo) ** 2 + tlo * tlo))


def quantize_boundary(tensor: torch.Tensor, spec: Optional[Mapping[str, Any]], ste: bool = False) -> torch.Tensor:
    """Fake-quantise a stage boundary to the value its consumers continue with.

    Args:
        tensor: Boundary tensor ``[B, C, H]``, fp32.
        spec: Boundary spec from ``make_boundary_specs`` (``None`` or mode ``off``: the tensor is returned as is).
        ste: Use the straight-through gradient of the rounding (quantisation-aware training).

    Returns:
        The dequantised tensor. For the clamped consumer-native boundaries (``pn_hard``, ``pn_smooth``) the consumer
        quantises exactly ``clamp(affine(T)) / sA`` itself, so the tensor is returned unchanged.
    """
    if spec is None or spec["mode"] == "off":
        return tensor
    dev = tensor.device
    rnd = e4m3_round_ste if ste else e4m3_round
    if spec["mode"] != "qop":
        scale = _per_channel(spec["scale"], dev)
        return rnd(tensor / scale) * scale
    q = spec["qop"]
    if spec.get("p2_fold"):
        raise NotImplementedError("the folded epilogue of the PS2 producer is not supported in the fake-quant chain")
    kind, scale = q["kind"], q["sA"]
    if kind == "raw":
        return rnd(tensor / scale) * scale
    if kind in ("pn_hard", "pn_smooth"):
        return tensor
    if kind == "pn_plain":
        a, b = _per_channel(q["a"], dev), _per_channel(q["b"], dev)
        mul, add = deq_affine(q)
        return rnd((tensor * a + b) / scale) * _per_channel(mul, dev) + _per_channel(add, dev)
    raise NotImplementedError(f"boundary kind {kind!r}")
