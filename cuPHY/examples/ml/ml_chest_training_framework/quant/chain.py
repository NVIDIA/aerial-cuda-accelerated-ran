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


"""Flat fake-quantised reference of the deployed network (docs/QAT.md).

``QuantizedChain`` evaluates the deployed network as twelve explicit stages on the flat parameter dictionary of a deploy
bundle, with the numerics of the runtime: clamp sites in their hard / smooth form, FP8 rounding (E4M3) of the inputs and
weights of the quantised operators with their calibrated scales, the operators of the fp16 split left unquantised,
the FP8 boundary formats between the fused kernel stages, replicate padding of the attention windows and the
per-sample key mask of the allocation. Arithmetic is fp32 (the "specification" numerics); the bit-exact emulation of the
runtime is not part of the framework.

Stage layout (channels @ tokens for a grid of ``H`` rows)::

    0 embed   x[8@H]                      -> E[32@H/2], D[16@H/2]
    1 enc0    E                           -> S0[32@H/2]
    2 enc1    S0 (merge 4 inside)         -> S1[64@H/8]
    3 enc2    S1 (merge 4 inside)         -> S2[128@H/32]
    4 bottleneck S2 (merge 2, split 2)    -> PS0[128@H/32]
    5 skip0   PS0, S2                     -> U0[128@H/32]
    6 dec0    U0 (split 4)                -> PS1[64@H/8]
    7 skip1   PS1, S1                     -> U1[64@H/8]
    8 dec1    U1 (split 4)                -> PS2[32@H/2]
    9 skip2   PS2, S0                     -> U2[32@H/2]
    10 dec2   U2                          -> DS2[32@H/2]
    11 head   DS2, E, D                   -> Y[8@H]
"""
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from quant import fp8
from quant.boundary import make_boundary_specs, quantize_boundary
from quant.bundle import DeployBundle
from quant.clamp import ClampConfig

LIMIT = 64.0            # residual / activation guard of the network
NORM_EPS = 1e-3         # epsilon of the power normalisations
GRID_ALIGN = 64         # the input height is padded to a multiple of the total down-sampling


def _softplus_eps(t: torch.Tensor) -> torch.Tensor:
    """Corner width of a smooth clamp: ``softplus(t) + 1e-4``."""
    return F.softplus(t) + 1e-4


def _channels(t: torch.Tensor, dim: int, ndim: int) -> torch.Tensor:
    """Per-channel constant as a tensor that broadcasts along dimension ``dim`` of an ``ndim``-D activation."""
    t = t.float()
    if t.dim() == 0:
        return t
    shape = [1] * ndim
    shape[dim] = -1
    return t.reshape(shape)


def _smin(v: torch.Tensor, bound: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
    """Smooth minimum (square-root form)."""
    return 0.5 * (v + bound - torch.sqrt((v - bound) ** 2 + width * width))


def _smax(v: torch.Tensor, bound: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
    """Smooth maximum (square-root form)."""
    return 0.5 * (v + bound + torch.sqrt((v - bound) ** 2 + width * width))


def _clamp_two_sided(v: torch.Tensor, mode: str, lo: torch.Tensor, hi: torch.Tensor, tlo: torch.Tensor,
                     thi: torch.Tensor, alpha: Optional[torch.Tensor] = None,
                     beta: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Two-sided clamp, upper side first: ``smooth`` (square-root corners) or ``hard`` (optional affine, min / max)."""
    if mode == "smooth":
        return _smax(_smin(v, hi, thi), lo, tlo)
    if mode == "hard":
        if alpha is not None:
            v = v * alpha + beta
        return torch.maximum(torch.minimum(v, hi), lo)
    raise NotImplementedError(f"clamp mode {mode!r}")


def _guard(x: torch.Tensor) -> torch.Tensor:
    """Hard guard of the activations to +-64."""
    return x.clamp(-LIMIT, LIMIT)


def _gelu_approx(x: torch.Tensor) -> torch.Tensor:
    """Polynomial GELU of the runtime."""
    y = x.clamp(-2, 2)
    return x * (0.5 + y * (61.0 / 4.0 / 37.0 - 3.0 / 37.0 * y.abs()))


def _hard_swish(x: torch.Tensor) -> torch.Tensor:
    """x * clamp((x + 3) / 6, 0, 1)."""
    return x * torch.clamp((x + 3.0) / 6.0, 0.0, 1.0)


def _soft_clamp(x: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """beta * tanh(x / beta) with the input guarded to +-64 (``beta`` per channel)."""
    b = beta.abs().float().view(1, -1, 1) + 1e-4
    return b * torch.tanh(x.float().clamp(-LIMIT, LIMIT) / b)


def _space_to_depth(x: torch.Tensor, f: int) -> torch.Tensor:
    """[B, C, H] -> [B, C*f, H/f]; channel = c*f + i."""
    b, c, h = x.shape
    return x.reshape(b, c, h // f, f).permute(0, 1, 3, 2).reshape(b, c * f, h // f)


def _depth_to_space(x: torch.Tensor, f: int) -> torch.Tensor:
    """[B, C*f, H] -> [B, C, H*f]; channel = c*f + i."""
    b, cf, h = x.shape
    return x.reshape(b, cf // f, f, h).permute(0, 1, 3, 2).reshape(b, cf // f, h * f)


def _approx_exp(s: torch.Tensor) -> torch.Tensor:
    """Bit-level fp16 approximation of exp() of the attention softmax (no row maximum); returns fp16."""
    t = (s.half() * 0.044921875 + 1.30078125).clamp(1.03125, 1.5693359375)
    return ((t.view(torch.int16) - 15360) << 5).view(torch.float16)


def _exact_softmax(scores: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
    """Softmax over the keys (last dimension) with masked keys excluded; rows without a valid key give zeros."""
    if valid is not None:
        scores = scores.masked_fill(valid <= 0, float("-inf"))
    peak = scores.amax(dim=-1, keepdim=True)
    peak = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
    weights = torch.nan_to_num(torch.exp(scores - peak))
    return weights / weights.sum(-1, keepdim=True).clamp_min(6.2e-5)


def window_padding(length: int, window: int, shift: int) -> Tuple[int, int]:
    """(rows added above, rows added below) of an attention stage whose windows are shifted by ``shift`` rows."""
    windows = -(-(length + shift) // window)
    return shift, windows * window - length - shift


def key_range(reliability: torch.Tensor, pad_top: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """First and last allocated row of every sample, in rows of the padded grid.

    Args:
        reliability: ``[B, 1, F]`` or ``[B, F]`` reliability (allocated where > 0.5).
        pad_top: Rows added above the input by the grid padding.
    """
    valid = reliability.reshape(reliability.shape[0], -1) > 0.5
    idx = torch.arange(valid.shape[1], device=valid.device).view(1, -1)
    big = torch.full_like(idx, 1 << 30)
    first = torch.where(valid, idx, big).amin(1) + pad_top
    last = torch.where(valid, idx, -big).amax(1) + pad_top
    if not bool((last >= first).all()):
        raise ValueError("every sample needs at least one allocated row")
    return first, last


class QuantizedChain:
    """Fake-quantised twelve-stage network on a deploy-bundle parameter dictionary.

    Args:
        params: Trained fp32 parameters ``{name: tensor}`` (folded blocks, calibrated clamp bounds).
        clamp: Clamp configuration of the parameters.
        act_scales: Activation scales ``{operator key: float}`` of the quantised operators.
        headroom: Accumulator headroom ``{operator: [C] power-of-two factors}``.
        boundary_specs: Boundary specs from ``make_boundary_specs``.
        fp16_ops: Operators that stay unquantised.
        quantize: ``False`` evaluates the network without any FP8 rounding (activations, weights and boundaries);
            used to collect the statistics of the calibration.
        differentiable: Quantisation-aware mode: ``params`` are used as given (they may require gradients), the
            weights are rounded to FP8 at every evaluation with the scales of their current values (and the fixed
            ``headroom``), the roundings pass gradients straight through, and the approximate softmax of the
            attention uses the gradient of the exact softmax.

    Attributes:
        observer: Optional object whose ``clamp_site``, ``operator_input``, ``accumulator`` and ``boundary`` methods are
            called during the evaluation (see ``quant.calibrate``).
        weight_scales: Per-output-channel weight scales ``{operator: [C]}`` of every FP8 operator.
    """

    def __init__(self, params: Mapping[str, torch.Tensor], clamp: ClampConfig, act_scales: Mapping[str, float],
                 headroom: Mapping[str, torch.Tensor], boundary_specs: Mapping[str, Mapping],
                 fp16_ops: Sequence[str] = (), quantize: bool = True, differentiable: bool = False) -> None:
        self._check_supported(params, clamp)
        self.quantize = quantize
        self.differentiable = differentiable
        self.headroom = dict(headroom)
        self.observer: Optional[Any] = None
        self.weight_scales: Dict[str, torch.Tensor] = {}
        self.clamp = clamp
        self.act_scales = dict(act_scales)
        self.boundaries = dict(boundary_specs)
        self.fp16_ops: Set[str] = set(fp16_ops)
        self.params: Dict[str, torch.Tensor] = dict(params)
        # weights of the quantised operators are replaced by their dequantised FP8 values
        for name in fp8.QNAMES if (quantize and not differentiable) else ():
            weight = self.params[name + ".weight"].float()
            codes, scale = fp8.quantize_weight(weight, fp8.OP_KIND[name], headroom.get(name))
            self.weight_scales[name] = scale.float()
            if name not in self.fp16_ops:
                decoded = codes.view(torch.float8_e4m3fn).float()
                self.params[name + ".weight"] = decoded * fp8.broadcast_scale(scale, weight, fp8.OP_KIND[name])
        self._mask: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None

    @classmethod
    def from_bundle(cls, bundle: DeployBundle) -> "QuantizedChain":
        """Chain of a deploy bundle (parameters on the device of the bundle)."""
        specs = make_boundary_specs(bundle.boundary_modes, bundle.boundary_scales, bundle.params, bundle.act_scales,
                                    bundle.clamp, bundle.p2_fold)
        return cls(bundle.params, bundle.clamp, bundle.act_scales, bundle.headroom, specs, bundle.fp16_ops)

    @staticmethod
    def _check_supported(params: Mapping[str, torch.Tensor], clamp: ClampConfig) -> None:
        """Reject parameter sets whose numerics this chain does not implement."""
        for key in params:
            if key.endswith(".fold_lo") or key.endswith(".folded"):
                raise NotImplementedError("folded normalisations are not supported")
            if ".hc_tanh_" in key:
                raise NotImplementedError("hard replacements of the soft-clamp sites are not supported")
        modes = {clamp.pn, clamp.guard, clamp.gmc, *clamp.site.values()}
        if "poly" in modes:
            raise NotImplementedError("poly clamp sites are not supported")
        if clamp.tanh != "tanh":
            raise NotImplementedError("only the tanh form of the soft-clamp sites is supported")

    # ------------------------------------------------------------------------------------------- quantised operators
    def _quantize_input(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Fake-quantise the input of operator ``name`` with its calibrated activation scale."""
        if self.observer is not None:
            self.observer.operator_input(name, x)
        if not self.quantize or name in self.fp16_ops:
            return x
        scale = self.act_scales[fp8.act_key(name)]
        rnd = fp8.e4m3_round_ste if self.differentiable else fp8.e4m3_round
        return rnd(x.float() / scale) * scale

    def _weight(self, name: str) -> torch.Tensor:
        """Weight of operator ``name`` as the operator uses it (dequantised FP8 for the quantised operators)."""
        weight = self.params[name + ".weight"]
        if not (self.differentiable and self.quantize) or name in self.fp16_ops:
            return weight
        kind = fp8.OP_KIND[name]
        scale = fp8.weight_scale(weight.detach().float(), kind, self.headroom.get(name))
        scale = fp8.broadcast_scale(scale, weight, kind)
        return fp8.e4m3_round_ste(weight.float() / scale) * scale

    def _operator(self, name: str, x: torch.Tensor, core: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                  channel_dim: int) -> torch.Tensor:
        """Fake-quantised input -> bias-free ``core`` -> bias along ``channel_dim``."""
        y = core(self._quantize_input(name, x), self._weight(name))
        if self.observer is not None and self.quantize:
            self.observer.accumulator(name, y, channel_dim)
        bias = self.params.get(name + ".bias")
        if bias is not None:
            shape = [1] * y.dim()
            shape[channel_dim] = -1
            y = y + bias.view(shape)
        return y

    def _linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Quantised linear layer on [B, H, C]."""
        return self._operator(name, x, lambda a, w: a @ w.t(), -1)

    def _pointwise(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Quantised 1x1 convolution on [B, C, H]."""
        return self._operator(name, x, lambda a, w: torch.einsum("oi,bih->boh", w.reshape(w.shape[0], -1), a), 1)

    def _block_dense(self, name: str, x: torch.Tensor, dilation: int = 1, pad: Optional[int] = None) -> torch.Tensor:
        """Quantised block-dense convolution on [B, C, H]."""
        return self._operator(name, x, lambda a, w: _block_dense_core(a, w, dilation, pad), 1)

    def _grouped_conv(self, name: str, x: torch.Tensor, groups: int) -> torch.Tensor:
        """Quantised grouped zero-padded convolution on [B, C, H]."""
        def core(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return F.conv2d(a.unsqueeze(-1), w, None, padding=(w.shape[2] // 2, 0), groups=groups).squeeze(-1)
        return self._operator(name, x, core, 1)

    # ------------------------------------------------------------------------------------------- plain (fp32) layers
    def _pointwise_fp(self, prefix: str, x: torch.Tensor) -> torch.Tensor:
        """Unquantised 1x1 convolution (embedding and head)."""
        w = self.params[prefix + ".weight"]
        return torch.einsum("oi,bih->boh", w.reshape(w.shape[0], -1), x) + self.params[prefix + ".bias"].view(1, -1, 1)

    def _conv_fp(self, prefix: str, x: torch.Tensor, replicate: bool = False) -> torch.Tensor:
        """Unquantised k-tap convolution along the frequency axis with zero or replicate padding."""
        w, b = self.params[prefix + ".weight"], self.params[prefix + ".bias"]
        xx = x.unsqueeze(-1)
        if replicate:
            xx = F.pad(xx, (0, 0, w.shape[2] // 2, w.shape[2] // 2), mode="replicate")
            return F.conv2d(xx, w, b).squeeze(-1)
        return F.conv2d(xx, w, b, padding=(w.shape[2] // 2, 0)).squeeze(-1)

    # ------------------------------------------------------------------------------------------- normalisations
    def _norm_clamp(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        """Power normalisation of [B, C, H] followed by its two-sided clamp (``pn`` family)."""
        p = self.params
        scale = (torch.rsqrt(p[prefix + ".running_sqmean"] + NORM_EPS) * p[prefix + ".weight"]).view(1, -1, 1)
        v = x * scale + p[prefix + ".bias"].view(1, -1, 1)
        mode = self.clamp.mode_of("pn", prefix)
        lo, hi = p[prefix + ".clamp_a"], p[prefix + ".clamp_b"]
        if mode != "smooth":
            if prefix + ".hc_lo" in p:
                lo = _channels(p[prefix + ".hc_lo"], 1, 3)
            if prefix + ".hc_hi" in p:
                hi = _channels(p[prefix + ".hc_hi"], 1, 3)
        out = _clamp_two_sided(v, mode, lo, hi, _softplus_eps(p[prefix + ".clamp_ta"]),
                               _softplus_eps(p[prefix + ".clamp_tb"]))
        if self.observer is not None:
            self.observer.clamp_site(prefix, v, out, 1)
        return out

    def _norm_plain(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        """Power normalisation of [B, H, C] without clamp (inside the attention blocks)."""
        p = self.params
        return x * torch.rsqrt(p[prefix + ".running_sqmean"] + NORM_EPS) * p[prefix + ".weight"] + p[prefix + ".bias"]

    def _residual_guard(self, v: torch.Tensor, block: str, which: str) -> torch.Tensor:
        """Residual guard of an attention block (``guard`` family); ``which`` is ``attn`` or ``ffn``."""
        p = self.params
        lo = p[block + ".clamp_a"]
        hi = lo + F.softplus(p[block + ".clamp_gap"])
        mode = self.clamp.mode_of("guard", block + "#" + which)
        alpha = beta = None
        if mode != "smooth":
            key = block + ".hc_" + which + "_"
            if key + "lo" in p:
                lo = _channels(p[key + "lo"], -1, 3)
            if key + "hi" in p:
                hi = _channels(p[key + "hi"], -1, 3)
            if key + "alpha" in p:
                alpha, beta = _channels(p[key + "alpha"], -1, 3), _channels(p[key + "beta"], -1, 3)
        out = _clamp_two_sided(v.float(), mode, lo, hi, _softplus_eps(p[block + ".clamp_ta"]),
                               _softplus_eps(p[block + ".clamp_tb"]), alpha, beta)
        if self.observer is not None:
            self.observer.clamp_site(block + "#" + which, v.float(), out, -1)
        return out

    # ------------------------------------------------------------------------------------------- blocks
    def _key_valid(self, batch: int, length: int, pad_top: int, pad_bot: int, window: int) -> Optional[torch.Tensor]:
        """[B, 1, windows, 1, window] 1 where the key row is inside the allocation (``None`` without a mask)."""
        if self._mask is None:
            return None
        first, last, grid = self._mask
        f = grid // length
        j = torch.arange(-pad_top, length + pad_bot, device=first.device).clamp(0, length - 1)
        start = (j * f).view(1, -1)
        valid = (start <= last.view(-1, 1)) & (start + f - 1 >= first.view(-1, 1))
        return valid.float().view(batch, 1, (length + pad_top + pad_bot) // window, 1, window)

    def _attention_block(self, x: torch.Tensor, prefix: str, heads: int, window: int, shift: int,
                         gated_ffn: bool = False) -> torch.Tensor:
        """Windowed-attention block on [B, C, H]: norm, attention, guarded residual, norm, feed-forward, residual."""
        p = self.params
        batch, _, length = x.shape
        xt = x.permute(0, 2, 1)
        block = prefix + ".block"
        attn = block + ".window_attention"
        pad_top, pad_bot = window_padding(length, window, shift)
        normed = self._norm_plain(xt, block + ".window_norm")
        padded = F.pad(normed.permute(0, 2, 1), (pad_top, pad_bot), mode="replicate").permute(0, 2, 1) \
            if (pad_top or pad_bot) else normed
        windows = padded.shape[1] // window
        qkv = self._linear(attn + ".to_qkv", padded)
        inner = qkv.shape[-1] // 3
        depth = inner // heads

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(batch, windows, window, heads, depth).permute(0, 3, 1, 2, 4)
        q, k, v = (split(t) for t in (qkv[..., :inner], qkv[..., inner:2 * inner], qkv[..., 2 * inner:]))
        q = q * p[attn + ".query_scale"].view(1, heads, 1, 1, 1)
        index = p[attn + ".relative_indices"].long()
        bias = p[attn + ".pos_embedding"][:, index[..., 0], index[..., 1]]
        bias = bias - bias.amax(dim=(-2, -1), keepdim=True).clamp_min(0.0)
        scores = q @ k.transpose(-1, -2) + bias.view(1, heads, 1, window, window).to(q.dtype)
        valid = self._key_valid(batch, length, pad_top, pad_bot, window)
        with torch.no_grad():
            weights = _approx_exp(scores.detach())
            if valid is not None:
                weights = weights * valid.to(weights.dtype)
            weights = weights.to(scores.dtype)
            probs = weights / weights.sum(-1, keepdim=True).clamp_min(6.2e-5)
        if self.differentiable and scores.requires_grad:
            exact = _exact_softmax(scores, valid)
            probs = probs + (exact - exact.detach())            # value: the approximation, gradient: the exact softmax
        out = (probs @ v).permute(0, 2, 3, 1, 4).reshape(batch, windows * window, inner)[:, pad_top:pad_top + length]
        out = self._linear(attn + ".to_out", out)
        x1 = self._residual_guard(out + xt, block, "attn")
        normed = self._norm_plain(x1, block + ".ff_norm")
        ff = block + ".feed_forward"
        if not gated_ffn:
            h = self._linear(ff + ".net.2", _gelu_approx(self._linear(ff + ".net.0", normed)))
        else:
            value = self._linear(ff + ".value_proj", normed)
            gate = self._linear(ff + ".gate_proj", normed)
            h = _guard(_guard(value) * _gelu_approx(_guard(gate)))
            tau = _softplus_eps(p[ff + ".gmc_log_tau"].float())
            bound = p[ff + ".gmc_b"]
            mode = self.clamp.mode_of("gmc", ff)
            if mode != "smooth":
                bound = p.get(ff + ".hc_hi", bound)
            gated = h
            if mode == "smooth":
                h = _smin(h, bound, tau)
            else:
                if ff + ".hc_alpha" in p:
                    h = h * p[ff + ".hc_alpha"] + p[ff + ".hc_beta"]
                h = torch.minimum(h, bound)
            if self.observer is not None:
                self.observer.clamp_site(ff, gated, h, -1)
            h = self._linear(ff + ".fc2", _guard(h))
        return self._residual_guard(h + x1, block, "ffn").permute(0, 2, 1)

    def _dense_block(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        """Block-dense gated block on [B, C, H]: norm, block-dense, point-wise, gated activation, residual."""
        p = self.params
        h = self._norm_clamp(x, prefix + ".norm")
        h = _guard(self._block_dense(prefix + ".dense", h))
        h = _guard(self._pointwise(prefix + ".pw", h))
        half = h.shape[1] // 2
        out = _soft_clamp(h[:, :half] * _gelu_approx(h[:, half:]), p[prefix + ".beta"])
        return _guard(x + _guard(self._pointwise(prefix + ".out_pw", out)))

    # ------------------------------------------------------------------------------------------- stages
    def _embed(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stage 0: [B, 8, H] -> E [B, 32, H/2], D [B, 16, H/2]."""
        b, c, h = x.shape
        d0 = x.reshape(b, c, h // 2, 2).permute(0, 1, 3, 2).reshape(b, c * 2, h // 2)
        p = "embed.proj."
        d = self._norm_clamp(d0, p + "v4_dn")
        d = _guard(self._conv_fp(p + "v4_dconv1", d))
        d = _guard(self._pointwise_fp(p + "v4_dpw", d))
        d = _guard(d0 + _hard_swish(d))
        e = _guard(_block_dense_core(d, self.params[p + "v4_body_bd.weight"], 1, None)
                   + self.params[p + "v4_body_bd.bias"].view(1, -1, 1))
        e = _guard(self._pointwise_fp(p + "v4_body_pw", e))
        return _guard(_hard_swish(e)), d

    def _head(self, ds2: torch.Tensor, e: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Stage 11: DS2, E, D -> Y [B, 8, H]."""
        p = "embed_skip_feat"
        x = ds2 + self.params[p + ".direct_scale"].view(1, -1, 1) * e
        x = F.gelu(self._norm_clamp(x, p + ".direct_norm._pw"))
        h2 = self._pointwise_fp("split_ffr.head_2x", x)
        cat = torch.cat([d, h2], dim=1)
        v = self._conv_fp("split_ffr.fuse_v", cat, replicate=True)
        g = self._conv_fp("split_ffr.fuse_g", cat, replicate=True)
        return _depth_to_space(self._pointwise_fp("split_ffr.up.linear", v * _gelu_approx(g)), 2)

    def _merge(self, x: torch.Tensor, prefix: str, f: int) -> torch.Tensor:
        """Patch merging: space-to-depth by ``f`` then a quantised 1x1 convolution."""
        return self._pointwise(prefix + ".linear", _space_to_depth(x, f))

    def _split(self, x: torch.Tensor, prefix: str, f: int) -> torch.Tensor:
        """Patch splitting: a quantised 1x1 convolution then depth-to-space by ``f``."""
        return _depth_to_space(self._pointwise(prefix + ".linear", x), f)

    def _skip0(self, ps0: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        """Stage 5: skip connection of the deepest decoder stage."""
        p = "dec_stages.0.up"
        x = self._norm_clamp(torch.cat([ps0, s2], dim=1), p + ".skip_norm")
        x = self._block_dense(p + ".skip_geglu_dw.0", x, dilation=2, pad=32)
        o = self._pointwise(p + ".skip_geglu_v", x) * _gelu_approx(self._pointwise(p + ".skip_geglu_g", x))
        o = _soft_clamp(o, self.params[p + ".soft_clamp_beta"])
        return self._grouped_conv(p + ".skip_post_conv", o, groups=4)

    def _skip1(self, ps1: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        """Stage 7: skip connection of the middle decoder stage."""
        p = "dec_stages.1.up"
        x = _guard(_space_to_depth(self._norm_clamp(torch.cat([ps1, s1], dim=1), p + ".skip_norm"), 4))
        r = _guard(self._block_dense(p + ".cg_reduce", x, pad=16))
        h = _guard(self._pointwise(p + ".cg_geglu_pw", r))
        half = h.shape[1] // 2
        o = _soft_clamp(h[:, :half] * _gelu_approx(h[:, half:]), self.params[p + ".cg_geglu_beta"])
        return _guard(_depth_to_space(_guard(self._block_dense(p + ".cg_expand", o)), 4))

    def _skip2(self, ps2: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        """Stage 9: skip connection of the last decoder stage."""
        p = "dec_stages.2.up"
        x = _guard(_space_to_depth(self._norm_clamp(torch.cat([ps2, s0], dim=1), p + ".skip_norm"), 4))
        r = _guard(self._block_dense(p + ".cg_reduce", x, pad=7))
        r = _guard(self._pointwise(p + ".cg_pw", r))
        return _guard(_depth_to_space(_guard(self._block_dense(p + ".cg_expand", r)), 4))

    # ------------------------------------------------------------------------------------------- forward
    def __call__(self, x0: torch.Tensor, keys: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                 ) -> Dict[str, torch.Tensor]:
        """Run the twelve stages.

        Args:
            x0: Normalised input ``[B, 8, H]`` on the padded grid (``H`` a multiple of 64), fp32.
            keys: Optional ``(first, last)`` allocated row per sample on the padded grid (see ``key_range``); the
                attention keys outside are masked.

        Returns:
            Stage boundaries ``E, D, S0, S1, S2, PS0, U0, PS1, U1, PS2, U2, DS2, Y`` (the FP8 boundaries as the
            consumers see them).
        """
        if x0.shape[-1] % GRID_ALIGN:
            raise ValueError(f"grid height {x0.shape[-1]} is not a multiple of {GRID_ALIGN}")
        self._mask = None if keys is None else (keys[0].long(), keys[1].long(), x0.shape[-1])
        try:
            def q(name: str, t: torch.Tensor) -> torch.Tensor:
                """Observe a raw boundary, then fake-quantise it."""
                if self.observer is not None:
                    self.observer.boundary(name, t)
                return quantize_boundary(t, self.boundaries.get(name), self.differentiable) if self.quantize else t

            e, d = self._embed(x0.float())
            e, d = q("E", e), q("D", d)
            s0 = q("S0", self._attention_block(e, "enc_stages.0.swin", 2, 16, 0))
            s1 = q("S1", self._dense_block(self._merge(s0, "enc_stages.0.pool", 4), "enc_stages.1.swin.blocks.0"))
            s2 = q("S2", self._attention_block(self._merge(s1, "enc_stages.1.pool", 4), "enc_stages.2.swin", 6, 16, 0))
            ps0 = q("PS0", self._split(self._dense_block(self._merge(s2, "enc_stages.2.pool", 2),
                                                         "bottleneck.swin.blocks.0"), "dec_stages.0.up", 2))
            u0 = q("U0", self._skip0(ps0, s2))
            ps1 = q("PS1", self._split(self._attention_block(u0, "dec_stages.0.swin", 6, 32, 16),
                                       "dec_stages.1.up", 4))
            u1 = self._skip1(ps1, s1)
            ps2 = q("PS2", self._split(self._dense_block(u1, "dec_stages.1.swin.blocks.0"), "dec_stages.2.up", 4))
            u2 = self._skip2(ps2, s0)
            ds2 = q("DS2", self._attention_block(u2, "dec_stages.2.swin", 2, 16, 8, gated_ffn=True))
            y = self._head(ds2, e, d)
        finally:
            self._mask = None
        return dict(E=e, D=d, S0=s0, S1=s1, S2=s2, PS0=ps0, U0=u0, PS1=ps1, U1=u1, PS2=ps2, U2=u2, DS2=ds2, Y=y)

    def forward_core(self, x: torch.Tensor, reliability_mask: Optional[torch.Tensor] = None,
                     allocation_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Drop-in for the network core of ``ChestEstimator``: normalised ``[B, 8, F, T]`` -> ``[B, 8, F, T]``.

        The symbols ``T`` are processed independently (folded into the batch); see ``prepare_input`` for the padding
        and the key range. The mask is ``allocation_mask`` if given, else ``reliability_mask`` (allocated where > 0.5).
        """
        x0, keys, top, orig = prepare_input(x, allocation_mask if allocation_mask is not None else reliability_mask)
        batch, channels, _, symbols = x.shape
        y = self(x0, keys)["Y"][:, :, top:top + orig]
        return y.reshape(batch, symbols, channels, orig).permute(0, 2, 3, 1)


def prepare_input(x: torch.Tensor, mask: Optional[torch.Tensor] = None
                  ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], int, int]:
    """Input of the chain from the normalised network input ``[B, 8, F, T]``.

    The input is rounded to fp16, the symbols are folded into the batch, the grid is padded to a multiple of 64 rows
    (replicate, zeros beyond ``F - 1`` rows per side) and the key range is derived from the mask.

    Args:
        x: Normalised input ``[B, 8, F, T]``.
        mask: Optional ``[B, 1, F]`` / ``[B, F]`` mask (allocated where > 0.5).

    Returns:
        ``(x0 [B*T, 8, H], keys, pad_top, F)``; ``keys`` is ``None`` without a mask.
    """
    batch, channels, orig, symbols = x.shape
    pad = (GRID_ALIGN - orig % GRID_ALIGN) % GRID_ALIGN
    top, bot = pad // 2, pad - pad // 2
    rep_top, rep_bot = min(top, orig - 1), min(bot, orig - 1)
    x0 = x.detach().half().permute(0, 3, 1, 2).reshape(batch * symbols, channels, orig).float()
    if rep_top or rep_bot:
        x0 = F.pad(x0, (rep_top, rep_bot), mode="replicate")
    if top - rep_top or bot - rep_bot:
        x0 = F.pad(x0, (top - rep_top, bot - rep_bot))
    keys = None
    if mask is not None:
        keys = key_range(mask.reshape(batch, -1).repeat_interleave(symbols, dim=0), top)
    return x0, keys, top, orig


def _block_dense_core(x: torch.Tensor, weight: torch.Tensor, dilation: int, pad: Optional[int]) -> torch.Tensor:
    """Bias-free block-dense convolution on [B, C, H] with replicate padding; weight ``[k, groups, in, out]``."""
    b, c, h = x.shape
    k, groups, block, out_block = weight.shape
    p = (k // 2) * dilation if pad is None else pad
    xp = F.pad(x.unsqueeze(-1), (0, 0, p, p), mode="replicate")
    q = F.unfold(xp, kernel_size=(k, 1), dilation=(dilation, 1))
    m = q.shape[-1]
    q = q.reshape(b, c, k, m).reshape(b, groups, block, k, m).permute(0, 4, 3, 1, 2)
    y = torch.einsum("bmtgc,tgcn->bmgn", q.float(), weight.float())
    return y.reshape(b, m, groups * out_block).to(x.dtype).permute(0, 2, 1)


__all__ = ["QuantizedChain", "key_range", "prepare_input", "window_padding"]
