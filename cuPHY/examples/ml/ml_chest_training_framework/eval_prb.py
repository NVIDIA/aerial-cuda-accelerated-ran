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

"""Per-PRB evaluation with dynamic padding (the deployment inference mode).

For every allocation width N (PRB) in ``--prb_list`` the full-band test samples are cut
into 1638 // (6N) non-overlapping sub-bands of 6N DMRS sub-carriers. Each sub-band is
placed in an inference grid Fb at the whole-PRB start of the CUDA runtime, ``((Fb - 6N) // 12) * 6``
(see ``band_start``), and padded (``--pad_mode``: replicate, reflect, edge_pair or type_aware); the model
gets the matching edge-ramp ``reliability_mask`` (which also drives the attention key
mask) and the NMSE is scored on the band only, on the DMRS comb of the row (the clean-channel
source stores one comb; ``H_gt`` holds a copy on the other comb).

Grid Fb per PRB:
    default            : 6N rounded up to a multiple of --align_sc (64), at most 1638,
                         optionally floored to --min_bucket_prb PRB
    --grid_plan v2     : the strat4 training buckets: N <= 32 -> 192, <= 64 -> 384,
                         <= 128 -> 768, else 1664   (aliases: --grid_plan strat4, --strat4_bucket)
    --grid_plan v1     : routing table N <= 32 -> 256, <= 48 -> 384, <= 116 -> 768, else 1664

Reported metric: mean over samples of the per-sample NMSE in dB (per PRB and per SNR), next to the
NMSE of the least-squares baseline on the same bands (``ls_nmse_db``: the LS input divided by
``--ls_gain``; ``--ls_despread`` averages adjacent pilot pairs, to be used with CDM data).

    python eval_prb.py --run_dir experiments/<run> --ckpt latest_epoch.ckpt \\
        --data_version uma --prb_list 4,16,64,128,273 [--grid_plan v2]
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from dataclasses import asdict
from typing import List, Mapping, Optional, Sequence, Union

import numpy as np
import torch
from tqdm import tqdm

from configs import ModelConfig, get_data_registration, update_dataclass_from_dict
from dataset import MLWirelessDataModule
from dataset.offline_dataset import DMRS_LS_GAIN
from models import ChestEstimator, load_weights
from models.layers import set_fp16_islands
from models.pad import PAD_MODES, cdm_mask_from_flag, edge_pair_src_index, normalize_pad_mode
from utils.precision import enable_full_fp16_accumulation

DMRS_SC_PER_PRB = 6
FULL_SC_PER_PRB = 12
TOTAL_DMRS_SC = 1638
EDGE_TAU = 8.0
# grid plans: ((PRB ceiling, grid size in DMRS sub-carriers), ...); the first ceiling >= N wins
GRID_PLANS = {
    "v1": ((32, 256), (48, 384), (116, 768), (273, 1664)),   # inference routing table v1
    "v2": ((32, 192), (64, 384), (128, 768), (273, 1664)),   # = strat4 training buckets
}
GRID_PLANS["strat4"] = GRID_PLANS["v2"]


def parse_args() -> argparse.Namespace:
    """Command-line arguments of the per-PRB evaluation."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", default=None, help="training run directory (config_full.json + checkpoints/)")
    p.add_argument("--config", default=None, help="config JSON (default: <run_dir>/config_full.json)")
    p.add_argument("--ckpt", default="best.ckpt",
                   help="checkpoint path, or a file name inside <run_dir>/checkpoints/")
    p.add_argument("--no_ema", action="store_true", help="use the raw instead of the EMA weights")
    p.add_argument("--data_version", default="uma")
    p.add_argument("--data_root", default=None)
    p.add_argument("--data_registry", default=None, help="JSON file of additional data versions (docs/DATA.md)")
    p.add_argument("--prb_list", default="4,16,64,128,273")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_batches", type=int, default=0, help="0 = whole test set")
    p.add_argument("--snr_step", type=int, default=1, help="SNR bin width (dB) of the per-SNR table")
    p.add_argument("--align_sc", type=int, default=64)
    p.add_argument("--min_bucket_prb", type=int, default=0, help="floor the grid to this PRB width (0 = off)")
    p.add_argument("--grid_plan", default=None, choices=sorted(GRID_PLANS), help="fixed grid per PRB range")
    p.add_argument("--strat4_bucket", action="store_true", help="alias of --grid_plan v2")
    p.add_argument("--pad_mode", default="replicate", type=normalize_pad_mode, choices=list(PAD_MODES),
                   help="band-edge padding; edge_pair repeats the edge PAIR of sub-carriers (keeps the CDM FD-OCC "
                        "pattern), type_aware does so for CDM samples only (batch key cdm_flag) and replicates the "
                        "others (edge_pair_cdm is the old name of type_aware)")
    p.add_argument("--fp16_accum", action="store_true",
                   help="FP16 GEMM accumulation + fp16 eval islands (deployment numerics)")
    p.add_argument("--bundle", default=None,
                   help="evaluate the fake-quantised network of a deploy bundle (docs/QAT.md) instead of a checkpoint; "
                        "the model configuration comes from --config / --run_dir")
    p.add_argument("--ls_gain", type=float, default=DMRS_LS_GAIN,
                   help="gain of the LS input relative to the channel (DMRS power boost), divided out of the baseline")
    p.add_argument("--ls_despread", action="store_true",
                   help="LS baseline: average adjacent pilot pairs (removes the OCC of a CDM group; use with CDM data)")
    p.add_argument("--out_dir", default=None, help="default: <run_dir>/prb_eval (without --run_dir: next to the checkpoint)")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def band_start(grid: int, band: int) -> int:
    """First grid row of a band of ``band`` DMRS sub-carriers in an inference grid of ``grid`` rows.

    The centred start rounded down to a whole PRB, ``((grid - band) // 12) * 6``: the placement of the CUDA
    runtime. A start that is a multiple of 6 rows keeps the even / odd pilot phase of a CDM group (an exactly
    centred start is odd for odd PRB counts); the padding remainder lies on the right.

    Args:
        grid: rows of the inference grid (``Fb``).
        band: DMRS sub-carriers of the band (``6 * N`` for N PRB).

    Returns:
        The start row.
    """
    return ((grid - band) // 12) * 6


def grid_size(n_prb: int, args: argparse.Namespace) -> int:
    """Inference grid (DMRS sub-carriers) for an ``n_prb`` band: grid plan, or 6N aligned up."""
    plan = args.grid_plan or ("v2" if args.strat4_bucket else None)
    if plan:
        return next(rows for ceiling, rows in GRID_PLANS[plan] if n_prb <= ceiling)
    dsc = n_prb * DMRS_SC_PER_PRB
    if args.min_bucket_prb > 0:
        dsc = max(dsc, args.min_bucket_prb * DMRS_SC_PER_PRB)
    Fb = int(math.ceil(dsc / args.align_sc) * args.align_sc)
    return min(max(Fb, dsc), TOTAL_DMRS_SC)


def pad_band(band: torch.Tensor, start: int, Fb: int, pad_mode: str,
             cdm_rows: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Place band [B, L, ...] at [start, start + L) of an Fb grid and pad both sides.

    ``replicate`` / ``reflect`` / the edge-pair modes are done for the whole batch at once; the edge-pair modes use
    ``models.pad.edge_pair_src_index`` (``cdm_rows`` [B] bool: the samples padded edge-pair under
    ``type_aware``; the others are replicate-padded). The edge-pair modes need an even ``start`` and band width.
    """
    B, L = band.shape[0], band.shape[1]
    pad_mode = normalize_pad_mode(pad_mode)
    if pad_mode in ("edge_pair", "type_aware"):
        # same source index as models.pad.pad_row, for the whole batch at once
        pair = band[:, edge_pair_src_index(L, start, Fb, band.device)]
        if pad_mode == "edge_pair":
            return pair
        rep = pad_band(band, start, Fb, "replicate")
        is_cdm = (cdm_rows if cdm_rows is not None else torch.zeros(B, dtype=torch.bool)).to(band.device)
        return torch.where(is_cdm.view(B, *([1] * (band.ndim - 1))), pair, rep)
    out = torch.empty(B, Fb, *band.shape[2:], device=band.device, dtype=band.dtype)
    out[:, start:start + L] = band
    if pad_mode == "reflect" and L > 1:
        period = 2 * (L - 1)
        if start > 0:
            r = torch.arange(start, 0, -1, device=band.device) % period
            out[:, :start] = band[:, torch.where(r <= L - 1, r, period - r)]
        rp = Fb - (start + L)
        if rp > 0:
            r = torch.arange(1, rp + 1, device=band.device) % period
            out[:, start + L:] = band[:, (L - 1) - torch.where(r <= L - 1, r, period - r)]
    else:
        if start > 0:
            out[:, :start] = band[:, :1]
        if start + L < Fb:
            out[:, start + L:] = band[:, -1:]
    return out


def edge_ramp_mask(Fb: int, lo: int, hi: int, device: torch.device) -> torch.Tensor:
    """[Fb] reliability: fraction of the +-tau neighbourhood inside [lo, hi]; -1 outside."""
    pos = torch.arange(Fb, device=device, dtype=torch.float32)
    m = torch.clamp(torch.clamp(pos + EDGE_TAU, max=float(hi)) - torch.clamp(pos - EDGE_TAU, min=float(lo)),
                    0.0, 2.0 * EDGE_TAU) / (2.0 * EDGE_TAU)
    inband = (pos >= lo) & (pos <= hi)
    return torch.where(inband, m, torch.full_like(m, -1.0))


def allocation_key_mask(Fb: int, start: int, dsc: int, device: torch.device) -> torch.Tensor:
    """[Fb] binary attention key mask of a band of ``dsc`` sub-carriers at ``start``.

    Rows ``start + 1 .. start + dsc - 2`` are valid. This equals ``edge_ramp_mask > 0.5``
    (the key mask the model derives from the reliability mask) for every band of 2 PRB
    or more, and keeps 4 valid keys for a 1-PRB band, where the ramp never exceeds 0.5."""
    m = torch.zeros(Fb, device=device)
    m[start + 1:start + dsc - 1] = 1.0
    return m


def ls_baseline(band: torch.Tensor, gain: float, despread: bool) -> torch.Tensor:
    """Least-squares baseline of a sub-band: the model input with the DMRS power boost removed.

    Args:
        band: LS input of the band, ``[B, 6N, P, R, T]`` (one value per DMRS sub-carrier).
        gain: gain of the LS relative to the channel, divided out.
        despread: average adjacent pilot pairs (removes the OCC of a CDM group at the cost of a
            slightly smoothed estimate); needs an even number of pilots.

    Returns:
        Complex64 ``[B, P, R, 6N, T]``, the layout of the scored targets.
    """
    est = band.to(torch.complex64).permute(0, 2, 3, 1, 4) / gain
    if despread:
        b, p, r, n, t = est.shape
        est = est.reshape(b, p, r, n // 2, 2, t).mean(dim=4, keepdim=True).expand(b, p, r, n // 2, 2, t)
        est = est.reshape(b, p, r, n, t)
    return est


def build_model(config_path: str, ckpt_path: Optional[str], use_ema: bool, device: torch.device) -> ChestEstimator:
    """ChestEstimator from the ``model`` section of a config JSON, weights strictly loaded, fp16, eval mode."""
    cfg = json.load(open(config_path))
    mc = ModelConfig()
    update_dataclass_from_dict(mc, cfg.get("model", {}), "model")
    kw = asdict(mc)
    for k in ("pretrain_path", "pretrain_use_ema", "pretrain_reinit"):
        kw.pop(k)
    model = ChestEstimator(**kw)
    # a network trained with train.normalize_input false must see the input the way it was trained
    model.normalize_raw_input = bool(cfg.get("train", {}).get("normalize_input", True))
    if ckpt_path is None:                       # structure only (input normalisation / output assembly)
        return model.eval().to(device)
    load_weights(model, ckpt_path, use_ema=use_ema)
    return model.half().eval().to(device)


def per_snr_rows(prb_list: Sequence[int], snr_acc: Mapping[int, Mapping[int, Sequence[float]]],
                 snrs: Sequence[int], kind: str) -> List[List[Union[int, float, str]]]:
    """Rows of the per-SNR table: header ``prb, snr_<bin>...``, then one row per PRB.

    Args:
        prb_list: PRB widths, in output order.
        snr_acc: ``{prb: {snr_bin: [sum of NMSE dB, entries]}}``.
        snrs: sorted SNR bins (columns).
        kind: ``"mean"`` (mean NMSE in dB, 3 decimals, empty for a bin without entries) or ``"count"``
            (number of (row, sub-band) entries of the bin).
    """
    rows = [["prb"] + [f"snr_{s}" for s in snrs]]
    for n in prb_list:
        cells = []
        for s in snrs:
            total, cnt = snr_acc[n][s] if s in snr_acc[n] else (0.0, 0)
            cells.append(cnt if kind == "count" else (round(total / cnt, 3) if cnt else ""))
        rows.append([n] + cells)
    return rows


@torch.no_grad()
def main() -> None:
    """Run the per-PRB evaluation and write per_prb.csv / per_prb_per_snr.csv."""
    args = parse_args()
    if args.fp16_accum:
        enable_full_fp16_accumulation()
        set_fp16_islands(True)
    if args.bundle is None and args.run_dir is None and (args.config is None or not os.path.isfile(args.ckpt)):
        raise SystemExit("without --run_dir, pass --config and a checkpoint file path as --ckpt")
    config_path = args.config or os.path.join(args.run_dir, "config_full.json")
    dev = torch.device(args.device)
    if args.bundle is not None:
        from quant.estimator import BundleEstimator
        ckpt = args.bundle
        out_dir = args.out_dir or os.path.join(args.run_dir or args.bundle, "prb_eval")
        model = BundleEstimator(args.bundle, build_model(config_path, None, False, dev), args.device)
    else:
        ckpt = args.ckpt if os.path.isfile(args.ckpt) else os.path.join(args.run_dir, "checkpoints", args.ckpt)
        out_dir = args.out_dir or os.path.join(args.run_dir or os.path.dirname(os.path.abspath(ckpt)), "prb_eval")
        model = build_model(config_path, ckpt, not args.no_ema, dev)
    os.makedirs(out_dir, exist_ok=True)
    prb_list = [int(x) for x in args.prb_list.split(",")]
    snr_bin = lambda v: int(round(float(v) / args.snr_step) * args.snr_step)  # noqa: E731

    dm = MLWirelessDataModule(get_data_registration(args.data_version, args.data_root, args.data_registry),
                              batch_size=args.batch_size, num_workers=args.num_workers)
    dm.setup("test")
    acc = {n: [0.0, 0] for n in prb_list}
    ls_acc = {n: [0.0, 0] for n in prb_list}               # baseline: the least-squares input itself, same bands
    snr_acc = {n: defaultdict(lambda: [0.0, 0]) for n in prb_list}
    grids = {n: grid_size(n, args) for n in prb_list}
    print(f"[per-PRB eval] ckpt={ckpt} data={args.data_version} grids={grids} pad={args.pad_mode}")

    for bi, batch in enumerate(tqdm(dm.test_dataloader(), desc="batches")):
        if 0 < args.max_batches <= bi:
            break
        ci, gt = batch["clean_input"], batch["H_gt"]           # [B, F, P, R, T], [B, P, R, 2F, T]
        bins = [snr_bin(s) for s in batch["snr"]]
        parity = batch["pilot_sc_parity"].to(dev)
        cdm_rows = cdm_mask_from_flag(batch.get("cdm_flag"), ci.shape[0], dev) if args.pad_mode == "type_aware" else None
        for n in prb_list:
            dsc, fsc, Fb = n * DMRS_SC_PER_PRB, n * FULL_SC_PER_PRB, grids[n]
            start = band_start(Fb, dsc)
            for j in range(TOTAL_DMRS_SC // dsc):
                x = pad_band(ci[:, j * dsc:(j + 1) * dsc].to(dev), start, Fb, args.pad_mode, cdm_rows)
                # the network folds the P layers into the batch: one mask row per (sample, layer)
                rows = x.shape[0] * x.shape[2]
                rel = edge_ramp_mask(Fb, start, start + dsc - 1, dev).view(1, 1, Fb).expand(rows, 1, Fb).contiguous()
                alloc = allocation_key_mask(Fb, start, dsc, dev).view(1, Fb).expand(rows, Fb).contiguous()
                with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda" and args.bundle is None):
                    pred = model(x, raw_input=True, pilot_sc_parity=parity, reliability_mask=rel,
                                 allocation_mask=alloc)
                pred = pred.permute(0, 2, 1, 3, 4).to(torch.complex64)    # [B, P, R, 2Fb, T]
                pb = pred[:, :, :, 2 * start:2 * start + fsc]
                yb = gt[:, :, :, j * fsc:(j + 1) * fsc].to(dev).to(torch.complex64)
                # score the row's DMRS comb only (the source stores one comb; the other is a copy)
                k = parity.view(-1, 1) + 2 * torch.arange(dsc, device=dev).view(1, -1)        # [B, 6N]
                idx = k.view(-1, 1, 1, dsc, 1).expand(-1, pb.shape[1], pb.shape[2], dsc, pb.shape[4])
                d = torch.gather(pb, 3, idx) - torch.gather(yb, 3, idx)
                yc = torch.gather(yb, 3, idx)
                err = (d.real.double() ** 2 + d.imag.double() ** 2).sum(dim=(1, 2, 3, 4))
                sig = (yc.real.double() ** 2 + yc.imag.double() ** 2).sum(dim=(1, 2, 3, 4))
                ndb = (10 * torch.log10(err / (sig + 1e-10) + 1e-10)).cpu().numpy()
                ls = ls_baseline(ci[:, j * dsc:(j + 1) * dsc].to(dev), args.ls_gain, args.ls_despread)
                dl = ls - yc
                lerr = (dl.real.double() ** 2 + dl.imag.double() ** 2).sum(dim=(1, 2, 3, 4))
                ls_acc[n][0] += float((10 * torch.log10(lerr / (sig + 1e-10) + 1e-10)).sum())
                ls_acc[n][1] += len(ndb)
                acc[n][0] += float(np.sum(ndb)); acc[n][1] += len(ndb)
                for s, v in zip(bins, ndb):
                    snr_acc[n][s][0] += float(v); snr_acc[n][s][1] += 1

    print("\n  PRB    Fb   NMSE(dB)   LS NMSE(dB)   samples")
    rows = []
    for n in prb_list:
        s, c = acc[n]
        ls_s, ls_c = ls_acc[n]
        rows.append({"prb": n, "grid_sc": grids[n], "nmse_db": s / max(c, 1),
                     "ls_nmse_db": ls_s / max(ls_c, 1), "n_samples": c})
        print(f"  {n:>3}  {grids[n]:>4}  {s / max(c, 1):8.3f}  {ls_s / max(ls_c, 1):11.3f}   {c}")
    with open(os.path.join(out_dir, "per_prb.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    snrs = sorted({s for n in prb_list for s in snr_acc[n]})
    for name, rows_snr in (("per_prb_per_snr.csv", per_snr_rows(prb_list, snr_acc, snrs, "mean")),
                           ("per_prb_per_snr_n.csv", per_snr_rows(prb_list, snr_acc, snrs, "count"))):
        with open(os.path.join(out_dir, name), "w", newline="") as f:
            csv.writer(f).writerows(rows_snr)
    print(f"[saved] {out_dir}/per_prb.csv, per_prb_per_snr.csv, per_prb_per_snr_n.csv")


if __name__ == "__main__":
    main()
