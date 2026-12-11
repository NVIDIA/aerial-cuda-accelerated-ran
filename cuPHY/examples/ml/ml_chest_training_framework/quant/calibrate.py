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


"""Post-training calibration of the deployed network (docs/QAT.md).

Starting from the folded parameters of a trained network and a set of calibration batches, three things are
calibrated, each with the fake-quantised chain (``quant.chain``) as the model of the deployed network:

1. *Clamp bounds*: the smooth (square-root) clamps of the trained network are replaced by hard per-channel clamps
   whose bounds (and, for the linear sites, an affine pre-scaling) are fitted to the smooth output; the sites whose
   corners matter (``nonlinear_sites``) keep their smooth form, the final normalisation keeps its original bounds.
2. *FP8 scales*: a power-of-two activation scale per quantised operator input (minimum quantisation MSE), and a
   power-of-two accumulator headroom per output channel of every operator so that the fp16 accumulator of the runtime
   stays in range; the headroom is balanced between the activation and the weight scales.
3. *Boundary scales*: MSE-optimal scales of the FP8 stage boundaries that are not consumer-native.

Calibration batches are ``CalibrationBatch`` objects: normalised inputs ``[B, 8, H]`` on the padded grid of height
``H`` and the allocated key range of every row.
"""
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from quant import fp8
from quant.boundary import BOUNDARIES, limit_smooth_bounds
from quant.chain import QuantizedChain
from quant.clamp import GMC_SITES, PN_SAT, SWIN_BLOCKS, ClampConfig, all_sites, site_family

# Sites that keep their smooth clamp (the corner shape of these sites is part of the trained function).
NONLINEAR_SITES: List[str] = [
    "dec_stages.1.up.skip_norm", "dec_stages.2.up.skip_norm", "enc_stages.0.swin.block#attn",
    "enc_stages.0.swin.block#ffn", "dec_stages.2.swin.block#attn", "dec_stages.2.swin.block#ffn",
    "dec_stages.2.swin.block.feed_forward",
]
HEAD_SITE = "embed_skip_feat.direct_norm._pw"


@dataclass
class CalibrationBatch:
    """One calibration batch on a padded grid.

    Attributes:
        x0: Normalised input ``[B, 8, H]`` (fp32, ``H`` a multiple of 64).
        keys: ``(first, last)`` allocated row per sample on the padded grid, or ``None`` for no key mask.
    """

    x0: torch.Tensor
    keys: Optional[Tuple[torch.Tensor, torch.Tensor]] = None


@dataclass
class CalibrationConfig:
    """Settings of the post-training calibration.

    Attributes:
        fp16_ops: Operators that stay unquantised (the mixed-precision split).
        boundary_modes: Boundary modes string of the deployed network.
        nonlinear_sites: Clamp sites that keep their smooth form.
        head_site: Normalisation that keeps its original bounds as hard bounds.
        clamp_samples_per_call: Elements per channel sampled from every clamp-site call.
        clamp_fit_steps: Adam steps of the per-site fit.
        clamp_fit_lr: Learning rate of the fit (scaled by the output RMS, cosine schedule).
        clamp_fit_max_samples: Maximum elements per channel used by the fit.
        activation_rule: ``mse`` (minimum quantisation MSE) or ``amax`` (no saturation) activation scale.
        accumulator_target: Largest accumulator magnitude the headroom allows on the calibration set.
        headroom_iterations: Maximum fixed-point iterations of the headroom search.
        balance: Share the headroom between activation and weight scales.
        balance_min_ratio: Smallest ``amax / scale`` the balance may leave an activation with.
        seed: Seed of the random subsampling.
        limit_smooth_bounds: Pull the smooth clamp bounds that exceed the consumer's guard inside it (docs/TRAINING.md).
    """

    fp16_ops: Sequence[str] = ()
    boundary_modes: str = "S2:qop,PS0:qop,U0:pt,PS1:qop,PS2:qop"
    nonlinear_sites: Sequence[str] = field(default_factory=lambda: list(NONLINEAR_SITES))
    head_site: str = HEAD_SITE
    clamp_samples_per_call: int = 4096
    clamp_fit_steps: int = 600
    clamp_fit_lr: float = 0.02
    clamp_fit_max_samples: int = 65536
    activation_rule: str = "mse"
    accumulator_target: float = 2048.0
    headroom_iterations: int = 8
    balance: bool = True
    balance_min_ratio: float = 8.0
    seed: int = 0
    limit_smooth_bounds: bool = True


@dataclass
class CalibrationResult:
    """Output of ``calibrate``.

    Attributes:
        params: Parameters with the calibrated clamp tensors added (``hc_*``) and the linear sites' affine folded in.
        clamp: Clamp configuration of ``params``.
        act_scales: Activation scales ``{operator key: float}``.
        headroom: Accumulator headroom ``{operator: [C]}``.
        boundary_scales: ``{boundary: {mode: scale}}`` (modes ``pt`` / ``pc`` / ``pc2``).
        report: Fit errors and scale statistics.
    """

    params: Dict[str, torch.Tensor]
    clamp: ClampConfig
    act_scales: Dict[str, float]
    headroom: Dict[str, torch.Tensor]
    boundary_scales: Dict[str, Dict[str, Any]]
    report: Dict[str, Any] = field(default_factory=dict)


def site_channels(site: str, params: Mapping[str, torch.Tensor]) -> int:
    """Number of channels of a clamp site."""
    if site in PN_SAT:
        return PN_SAT[site][0]
    if "#" in site:
        return SWIN_BLOCKS[site.split("#")[0]][0]
    return GMC_SITES[site][0]


def _run(chain: QuantizedChain, batches: Sequence[CalibrationBatch]) -> None:
    """Evaluate the chain on every batch (observers collect the statistics)."""
    with torch.no_grad():
        for batch in batches:
            keys = None if batch.keys is None else (batch.keys[0].cuda(), batch.keys[1].cuda())
            chain(batch.x0.cuda(), keys)


# ------------------------------------------------------------------------------------------------ clamp bounds
class _ClampSampler:
    """Observer that keeps a random subsample of the input of every clamp site."""

    def __init__(self, per_call: int, seed: int) -> None:
        self.per_call = per_call
        self.generator = torch.Generator(device="cuda").manual_seed(seed)
        self.samples: Dict[str, List[torch.Tensor]] = {}

    def clamp_site(self, site: str, vin: torch.Tensor, vout: torch.Tensor, dim: int) -> None:
        """Record up to ``per_call`` random elements per channel of the site input."""
        u = vin.detach().float().movedim(dim, 0)
        u = u.reshape(u.shape[0], -1)
        if u.shape[1] > self.per_call:
            u = u[:, torch.randint(0, u.shape[1], (self.per_call,), device=u.device, generator=self.generator)]
        self.samples.setdefault(site, []).append(u.cpu())

    def operator_input(self, name: str, x: torch.Tensor) -> None:
        """Not used."""

    def accumulator(self, name: str, y: torch.Tensor, dim: int) -> None:
        """Not used."""

    def boundary(self, name: str, t: torch.Tensor) -> None:
        """Not used."""

    def get(self) -> Dict[str, torch.Tensor]:
        """Samples ``{site: [C, N]}``."""
        return {k: torch.cat(v, 1) for k, v in self.samples.items()}


def _site_bounds(params: Mapping[str, torch.Tensor], site: str) -> Dict[str, Optional[torch.Tensor]]:
    """Original smooth-clamp parameters of a site: bounds and corner widths (``None`` for the one-sided gated clamp)."""
    eps = lambda t: F.softplus(t) + 1e-4  # noqa: E731
    if site in PN_SAT:
        return dict(lo=params[site + ".clamp_a"], hi=params[site + ".clamp_b"], tlo=eps(params[site + ".clamp_ta"]),
                    thi=eps(params[site + ".clamp_tb"]))
    if "#" in site:
        block = site.split("#")[0]
        a = params[block + ".clamp_a"]
        return dict(lo=a, hi=a + F.softplus(params[block + ".clamp_gap"]), tlo=eps(params[block + ".clamp_ta"]),
                    thi=eps(params[block + ".clamp_tb"]))
    return dict(lo=None, hi=params[site + ".gmc_b"], tlo=None, thi=eps(params[site + ".gmc_log_tau"].float()))


def _per_channel(t: Optional[torch.Tensor], channels: int) -> Optional[torch.Tensor]:
    """Scalar or per-channel constant as a ``[C, 1]`` fp32 cuda tensor."""
    if t is None:
        return None
    t = t.detach().float().cuda()
    return (t.expand(channels) if t.numel() == 1 else t.reshape(channels)).clone().view(channels, 1)


def _smooth_reference(u: torch.Tensor, sp: Mapping[str, Optional[torch.Tensor]]) -> torch.Tensor:
    """The smooth clamp of samples ``u [C, N]``."""
    y = 0.5 * (u + sp["hi"] - torch.sqrt((u - sp["hi"]) ** 2 + sp["thi"] ** 2))
    if sp["lo"] is None:
        return y
    return 0.5 * (y + sp["lo"] + torch.sqrt((y - sp["lo"]) ** 2 + sp["tlo"] ** 2))


def fit_affine_bounds(params: Mapping[str, torch.Tensor], samples: Mapping[str, torch.Tensor], sites: Sequence[str],
                      cfg: CalibrationConfig) -> Dict[str, Dict[str, Any]]:
    """Per-site, per-channel fit of ``max(min(alpha * u + beta, hi), lo)`` to the smooth clamp of the samples.

    The squared error to the smooth output is minimised with Adam, initialised at the trained bounds with the identity
    affine.

    Returns:
        ``{site: {lo, hi, alpha, beta, rel_v1, rel_fit}}``; the tensors are ``[C]`` on the cpu; ``rel_*`` are the
        relative RMS errors of the original bounds used as a hard clamp and of the fit.
    """
    generator = torch.Generator().manual_seed(cfg.seed)
    out: Dict[str, Dict[str, Any]] = {}
    for site in sites:
        u = samples[site]
        channels = u.shape[0]
        if u.shape[1] > cfg.clamp_fit_max_samples:
            u = u[:, torch.randperm(u.shape[1], generator=generator)[:cfg.clamp_fit_max_samples]]
        u = u.cuda()
        sp = {k: _per_channel(v, channels) for k, v in _site_bounds(params, site).items()}
        y = _smooth_reference(u, sp)
        two_sided = sp["lo"] is not None
        hi = sp["hi"].clone().requires_grad_(True)
        lo = sp["lo"].clone().requires_grad_(True) if two_sided else None
        alpha = torch.ones(channels, 1, device="cuda", requires_grad=True)
        beta = torch.zeros(channels, 1, device="cuda", requires_grad=True)
        optimiser = torch.optim.Adam([t for t in (hi, lo, alpha, beta) if t is not None], lr=cfg.clamp_fit_lr)
        scale = y.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6)

        def hard() -> torch.Tensor:
            z = torch.minimum(u * alpha + beta, hi)
            return torch.maximum(z, lo) if two_sided else z
        with torch.no_grad():
            z = torch.minimum(u, sp["hi"])
            mse0 = ((torch.maximum(z, sp["lo"]) if two_sided else z) - y).pow(2).mean(1)
        for step in range(cfg.clamp_fit_steps):
            for group in optimiser.param_groups:
                group["lr"] = cfg.clamp_fit_lr * scale.mean().item() * (
                    0.5 * (1 + math.cos(math.pi * step / cfg.clamp_fit_steps)) + 0.02)
            loss = (((hard() - y) / scale) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        with torch.no_grad():
            mse1 = ((hard() - y) ** 2).mean(1)
        denominator = (y ** 2).mean(1).sum()
        flat = lambda t: None if t is None else t.detach().view(channels).cpu()  # noqa: E731
        out[site] = dict(lo=flat(lo), hi=flat(hi), alpha=flat(alpha), beta=flat(beta),
                         rel_v1=(mse0.sum() / denominator).sqrt().item(),
                         rel_fit=(mse1.sum() / denominator).sqrt().item())
    return out


def apply_bounds(params: Mapping[str, torch.Tensor], fits: Mapping[str, Mapping[str, Any]]) -> Dict[str, torch.Tensor]:
    """Add fitted bounds to a copy of the parameters as ``hc_*`` tensors.

    The affine of a normalisation site is folded into its weight and bias; the affine of a residual guard or of the
    gated clamp is stored as ``hc_*_alpha`` / ``hc_*_beta``.
    """
    out = dict(params)
    device = next(iter(params.values())).device
    cast = lambda t: t.to(device).float()  # noqa: E731
    for site, fit in fits.items():
        family = site_family(site)
        if family == "pn":
            out[site + ".weight"] = params[site + ".weight"] * cast(fit["alpha"])
            out[site + ".bias"] = params[site + ".bias"] * cast(fit["alpha"]) + cast(fit["beta"])
            prefix = site + ".hc_"
        elif family == "guard":
            block, which = site.split("#")
            prefix = block + ".hc_" + which + "_"
            out[prefix + "alpha"], out[prefix + "beta"] = cast(fit["alpha"]), cast(fit["beta"])
        else:
            prefix = site + ".hc_"
            out[prefix + "alpha"], out[prefix + "beta"] = cast(fit["alpha"]), cast(fit["beta"])
        if fit.get("lo") is not None:
            out[prefix + "lo"] = cast(fit["lo"])
        out[prefix + "hi"] = cast(fit["hi"])
    return out


def calibrate_clamps(params: Mapping[str, torch.Tensor], batches: Sequence[CalibrationBatch], cfg: CalibrationConfig
                     ) -> Tuple[Dict[str, torch.Tensor], ClampConfig, Dict[str, Any]]:
    """Fit the hard clamp bounds of the linear sites; see the module documentation."""
    sampler = _ClampSampler(cfg.clamp_samples_per_call, cfg.seed)
    chain = QuantizedChain(params, ClampConfig(), {}, {}, {}, quantize=False)
    chain.observer = sampler
    _run(chain, batches)
    samples = sampler.get()
    sites = [s for s in all_sites() if s not in cfg.nonlinear_sites and s != cfg.head_site]
    fits = fit_affine_bounds(params, samples, sites, cfg)
    out = apply_bounds(params, fits)
    head = _site_bounds(params, cfg.head_site)        # the final normalisation keeps its trained bounds, as hard bounds
    channels = site_channels(cfg.head_site, params)
    out[cfg.head_site + ".hc_lo"] = _per_channel(head["lo"], channels).view(channels)
    out[cfg.head_site + ".hc_hi"] = _per_channel(head["hi"], channels).view(channels)
    clamp = ClampConfig(pn="hard", guard="hard", gmc="smooth", site={s: "smooth" for s in cfg.nonlinear_sites})
    report = {site: dict(rel_v1=f["rel_v1"], rel_fit=f["rel_fit"]) for site, f in fits.items()}
    return out, clamp, report


# ------------------------------------------------------------------------------------------------ FP8 scales
class _ActivationCollector:
    """Observer that records the largest magnitude and a random subsample of the input of every operator."""

    def __init__(self, seed: int, per_call: int = 200000) -> None:
        self.generator = torch.Generator(device="cuda").manual_seed(seed)
        self.per_call = per_call
        self.amax: Dict[str, float] = {}
        self.samples: Dict[str, List[torch.Tensor]] = {}

    def operator_input(self, name: str, x: torch.Tensor) -> None:
        """Record the input of operator ``name`` under its activation key."""
        key = fp8.act_key(name)
        a = x.detach().float().abs()
        self.amax[key] = max(self.amax.get(key, 0.0), a.max().item())
        flat = a.flatten()
        if flat.numel() > self.per_call:
            flat = flat[torch.randint(0, flat.numel(), (self.per_call,), device=flat.device, generator=self.generator)]
        self.samples.setdefault(key, []).append(flat.cpu())

    def clamp_site(self, site: str, vin: torch.Tensor, vout: torch.Tensor, dim: int) -> None:
        """Not used."""

    def accumulator(self, name: str, y: torch.Tensor, dim: int) -> None:
        """Not used."""

    def boundary(self, name: str, t: torch.Tensor) -> None:
        """Not used."""


class _AccumulatorRecorder:
    """Observer that records the largest accumulator magnitude of every output channel of every operator."""

    def __init__(self, chain: QuantizedChain) -> None:
        self.chain = chain
        self.peak: Dict[str, torch.Tensor] = {}

    def accumulator(self, name: str, y: torch.Tensor, dim: int) -> None:
        """``|y| / (activation scale * weight scale)`` per output channel; ``y`` is the bias-free operator output."""
        scale = self.chain.act_scales[fp8.act_key(name)] * self.chain.weight_scales[name].to(y.device)
        shape = [1] * y.dim()
        shape[dim] = -1
        acc = (y.float() / scale.view(shape)).abs()
        peak = acc.amax(dim=[d for d in range(y.dim()) if d != dim % y.dim()]).cpu()
        self.peak[name] = torch.maximum(self.peak[name], peak) if name in self.peak else peak

    def operator_input(self, name: str, x: torch.Tensor) -> None:
        """Not used."""

    def clamp_site(self, site: str, vin: torch.Tensor, vout: torch.Tensor, dim: int) -> None:
        """Not used."""

    def boundary(self, name: str, t: torch.Tensor) -> None:
        """Not used."""


def choose_activation_scales(collector: _ActivationCollector, rule: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Power-of-two activation scale per operator input: the exponent below the no-saturation one that minimises the
    quantisation MSE of the sampled activations (``mse``), or the no-saturation exponent (``amax``)."""
    scales: Dict[str, float] = {}
    amax: Dict[str, float] = {}
    for key, peak in collector.amax.items():
        sample = torch.cat(collector.samples[key])
        top = math.ceil(math.log2(max(peak, 1e-12) / fp8.E4M3_MAX))
        if rule == "amax":
            exponent = top
        else:
            best = None
            for e in range(top - 6, top + 1):
                scale = 2.0 ** e
                err = ((fp8.e4m3_round(sample / scale) * scale - sample) ** 2).sum().item()
                if best is None or err < best[0]:
                    best = (err, e)
            exponent = best[1]
        scales[key] = 2.0 ** exponent
        amax[key] = peak
    return scales, amax


def _channel_count(params: Mapping[str, torch.Tensor], name: str) -> int:
    """Output channels of an operator."""
    weight = params[name + ".weight"]
    return weight.shape[1] * weight.shape[3] if fp8.OP_KIND[name] == "bd" else weight.shape[0]


def search_headroom(params: Mapping[str, torch.Tensor], batches: Sequence[CalibrationBatch], clamp: ClampConfig,
                    act_scales: Mapping[str, float], cfg: CalibrationConfig) -> Dict[str, torch.Tensor]:
    """Power-of-two accumulator headroom per output channel: raised until the largest accumulator on the calibration
    batches stays below ``accumulator_target`` (fixed-point iteration)."""
    headroom = {n: torch.ones(_channel_count(params, n), device="cuda") for n in fp8.QNAMES}
    for _ in range(cfg.headroom_iterations):
        chain = QuantizedChain(params, clamp, act_scales, headroom, {}, cfg.fp16_ops)
        recorder = _AccumulatorRecorder(chain)
        chain.observer = recorder
        _run(chain, batches)
        changed = False
        for name in fp8.QNAMES:
            peak = recorder.peak[name].to("cuda")
            steps = torch.clamp(torch.ceil(torch.log2((peak / cfg.accumulator_target).clamp_min(1e-9))), min=0)
            changed = changed or bool((steps > 0).any())
            headroom[name] = headroom[name] * torch.pow(2.0, steps)
        if not changed:
            break
    return headroom


def calibrate_fp8(params: Mapping[str, torch.Tensor], batches: Sequence[CalibrationBatch], clamp: ClampConfig,
                  cfg: CalibrationConfig) -> Tuple[Dict[str, float], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Activation scales and accumulator headroom of the FP8 operators.

    Returns:
        ``(act_scales, headroom, report)``.
    """
    chain = QuantizedChain(params, clamp, {}, {}, {}, quantize=False)
    collector = _ActivationCollector(cfg.seed)
    chain.observer = collector
    _run(chain, batches)
    act_scales, amax = choose_activation_scales(collector, cfg.activation_rule)
    headroom = search_headroom(params, batches, clamp, act_scales, cfg)
    if cfg.balance:
        for key in [n for n in fp8.QNAMES if n not in fp8.ACT_ALIAS]:
            members = [n for n in fp8.QNAMES if fp8.act_key(n) == key]
            mean_log = torch.cat([torch.log2(headroom[n]) for n in members]).mean().item()
            ratio = amax[key] / act_scales[key]
            shift = max(0, round(0.5 * (math.log2(ratio / fp8.E4M3_MAX) + mean_log)))
            shift = min(shift, max(0, int(math.floor(math.log2(ratio / cfg.balance_min_ratio)))))
            act_scales[key] = act_scales[key] * 2.0 ** shift
        headroom = search_headroom(params, batches, clamp, act_scales, cfg)
    report = {key: dict(amax=amax[key], amax_over_scale=amax[key] / act_scales[key]) for key in act_scales}
    return act_scales, headroom, report


# ------------------------------------------------------------------------------------------------ boundary scales
class _BoundaryCollector:
    """Observer that keeps the raw tensor of every boundary, flattened to ``[C, N]``."""

    def __init__(self) -> None:
        self.parts: Dict[str, List[torch.Tensor]] = {}

    def boundary(self, name: str, t: torch.Tensor) -> None:
        """Record the producer output of boundary ``name``."""
        if name in BOUNDARIES:
            self.parts.setdefault(name, []).append(t.detach().float().permute(1, 0, 2).reshape(t.shape[1], -1).cpu())

    def operator_input(self, name: str, x: torch.Tensor) -> None:
        """Not used."""

    def clamp_site(self, site: str, vin: torch.Tensor, vout: torch.Tensor, dim: int) -> None:
        """Not used."""

    def accumulator(self, name: str, y: torch.Tensor, dim: int) -> None:
        """Not used."""


def _mse_power_of_two(x: torch.Tensor, top: int, low: int = -6, high: int = 1) -> float:
    """Power-of-two scale with exponent in ``[top + low, top + high)`` that minimises the quantisation MSE of ``x``."""
    best = None
    for e in range(top + low, top + high):
        scale = 2.0 ** e
        err = ((fp8.e4m3_round(x / scale) * scale - x) ** 2).sum().item()
        if best is None or err < best[0]:
            best = (err, e)
    return 2.0 ** best[1]


def boundary_scales_of(t: torch.Tensor, generator: torch.Generator) -> Dict[str, Any]:
    """Per-tensor (``pt``), per-channel (``pc``) and per-channel power-of-two (``pc2``) scales of a boundary tensor.

    Args:
        t: Boundary samples ``[C, N]`` (cuda).
        generator: Generator of the subsampling.
    """
    top = math.ceil(math.log2(max(t.abs().max().item(), 1e-12) / fp8.E4M3_MAX))
    flat = t.flatten()
    if flat.numel() > 4_000_000:
        flat = flat[torch.randint(0, flat.numel(), (4_000_000,), device=flat.device, generator=generator)]
    pt = _mse_power_of_two(flat, top)
    x = t
    if x.shape[1] > 400_000:
        x = x[:, torch.randint(0, x.shape[1], (400_000,), device=x.device, generator=generator)]
    amax = x.abs().amax(1).clamp_min(1e-12)

    def best(candidates: List[torch.Tensor]) -> torch.Tensor:
        errors = torch.stack([((fp8.e4m3_round(x / c[:, None]) * c[:, None] - x) ** 2).sum(1) for c in candidates])
        return torch.stack(candidates).gather(0, errors.argmin(0)[None]).squeeze(0)
    grid = [1.0, 0.875, 0.75, 0.625, 0.5, 0.4375, 0.375, 0.3125, 0.25]
    pc = best([amax / fp8.E4M3_MAX * g for g in grid])
    exponent = torch.ceil(torch.log2(amax / fp8.E4M3_MAX))
    pc2 = best([torch.pow(2.0, exponent + k) for k in range(-6, 1)])
    return dict(pt=pt, pc=pc.cpu(), pc2=pc2.cpu())


def calibrate_boundaries(params: Mapping[str, torch.Tensor], batches: Sequence[CalibrationBatch], clamp: ClampConfig,
                         act_scales: Mapping[str, float], headroom: Mapping[str, torch.Tensor],
                         cfg: CalibrationConfig) -> Dict[str, Dict[str, Any]]:
    """MSE-optimal boundary scales, from the raw boundary tensors of the FP8 network without boundary quantisation."""
    chain = QuantizedChain(params, clamp, act_scales, headroom, {}, cfg.fp16_ops)
    collector = _BoundaryCollector()
    chain.observer = collector
    _run(chain, batches)
    generator = torch.Generator(device="cuda").manual_seed(cfg.seed)
    return {name: boundary_scales_of(torch.cat(parts, 1).cuda(), generator) for name, parts in collector.parts.items()}


# ------------------------------------------------------------------------------------------------ driver
def calibrate_network(params: Mapping[str, torch.Tensor], batches: Sequence[CalibrationBatch],
                      cfg: CalibrationConfig) -> CalibrationResult:
    """Post-training calibration: clamp bounds, FP8 scales and boundary scales.

    Args:
        params: Folded fp32 parameters on the GPU (``quant.fold.folded_parameters``).
        batches: Calibration batches (several grid heights are fine).
        cfg: Calibration settings.
    """
    hard_params, clamp, clamp_report = calibrate_clamps(params, batches, cfg)
    if cfg.limit_smooth_bounds:
        for line in limit_smooth_bounds(hard_params, clamp):
            print(f"[calibration] smooth clamp bound pulled inside the guard range: {line}")
    act_scales, headroom, scale_report = calibrate_fp8(hard_params, batches, clamp, cfg)
    boundary = calibrate_boundaries(hard_params, batches, clamp, act_scales, headroom, cfg)
    return CalibrationResult(hard_params, clamp, act_scales, headroom, boundary,
                             report=dict(clamp=clamp_report, activations=scale_report))
