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

"""Checkpoint loading (warm start / inference) and the legacy-key whitelist.

Checkpoints written by the original implementation carry a few tensors that the network
never used. They are dropped by ``load_state_dict_from_ckpt`` (fixed whitelist below);
every other missing or unexpected key still makes a strict load fail.
"""
import json
import os
import re
from typing import Any, Dict, Optional, Sequence

import torch

# Unused output head of the original implementation (parameters + buffers).
LEGACY_UNUSED_HEAD_KEYS = (
    "head.gmc_b",
    "head.gmc_log_tau",
    "head.expand.dw.weight",
    "head.expand.dw.bias",
    "head.expand.pw_v.weight",
    "head.expand.pw_v.bias",
    "head.expand.pw_g.weight",
    "head.expand.pw_g.bias",
    "head.hidden_norm._pw.weight",
    "head.hidden_norm._pw.bias",
    "head.hidden_norm._pw.clamp_b",
    "head.hidden_norm._pw.clamp_a",
    "head.hidden_norm._pw.clamp_tb",
    "head.hidden_norm._pw.clamp_ta",
    "head.hidden_norm._pw.running_sqmean",
    "head.hidden_norm._pw._pn_init",
    "head.upsample.linear.weight",
    "head.upsample.linear.bias",
)
# Unused per-attention scalar of the original implementation.
LEGACY_UNUSED_KEY_PATTERN = re.compile(r"^(enc_stages|dec_stages)\.\d+\.swin\.block\.window_attention\.cross_kv_alpha$")
# Buffer of the original LightningModule (only in the raw Lightning ``state_dict``).
LEGACY_LIGHTNING_KEYS = ("snr_loss_ema",)


def is_legacy_key(key: str) -> bool:
    """True for a known-unused key of older checkpoints."""
    return (key in LEGACY_UNUSED_HEAD_KEYS or key in LEGACY_LIGHTNING_KEYS
            or LEGACY_UNUSED_KEY_PATTERN.match(key) is not None)


def _strip_prefixes(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remove the `model.` and `_orig_mod.` prefixes from state_dict keys."""
    out = {}
    for k, v in sd.items():
        k = k.replace("_orig_mod.", "")
        if k.startswith("model."):
            k = k[len("model."):]
        out[k] = v
    return out


def safe_load(path: str) -> Any:
    """``torch.load`` with ``weights_only=True`` (no arbitrary pickle code execution).

    Checkpoints written before the logger was excluded from the saved hyper-parameters hold one
    instance of this framework's ``utils.logger.CSVLogger``; that class (plain attributes only) is
    the single extra type allowed."""
    from utils.logger import CSVLogger
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals([CSVLogger]):
            return torch.load(path, map_location="cpu", weights_only=True)
    torch.serialization.add_safe_globals([CSVLogger])
    return torch.load(path, map_location="cpu", weights_only=True)


def load_state_dict_from_ckpt(path: str, use_ema: bool = False, verbose: bool = True) -> Dict[str, torch.Tensor]:
    """Network state_dict from a Lightning checkpoint (``state_dict_ema`` if ``use_ema`` and
    present, else ``state_dict``) or from a plain state_dict file.

    ``model.`` / ``_orig_mod.`` prefixes are removed; the EMA copy that a raw Lightning
    ``state_dict`` also holds (``ema_model.*``) is not part of the network weights; known
    unused legacy keys (see module constants) are dropped."""
    ck = safe_load(path)
    if use_ema and isinstance(ck, dict) and "state_dict_ema" in ck:
        if verbose:
            print(f"Loading EMA weights (epoch={ck.get('epoch')}, global_step={ck.get('global_step')})")
        sd = ck["state_dict_ema"]
    elif isinstance(ck, dict) and "state_dict" in ck:
        sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith("ema_model.")}
    else:
        sd = ck
    sd = _strip_prefixes(sd)
    dropped = [k for k in sd if is_legacy_key(k)]
    for k in dropped:
        del sd[k]
    if verbose:
        print(f"[checkpoint] dropped {len(dropped)} known-unused legacy keys")
    return sd


def read_qat_parameters(path: str) -> Optional[Dict[str, torch.Tensor]]:
    """Folded parameters of a quantisation-aware training result, or ``None`` if ``path`` is something else.

    ``path`` is the parameter file of a deploy bundle (a ``.pt`` file with the keys ``P`` and ``meta``, written by
    ``quant.bundle.write_bundle``) or a deploy bundle directory (its ``deploy_meta.json`` names that file). The
    parameters carry the names and shapes of the folded network (docs/QAT.md); the extra clamp bounds of the
    quantised network are ignored when they are loaded into the network (``quant.fold.unfold_parameters``)."""
    if os.path.isdir(path):
        meta_path = os.path.join(path, "deploy_meta.json")
        if not os.path.isfile(meta_path):
            return None
        with open(meta_path, "r", encoding="utf-8") as handle:
            path = os.path.join(path, json.load(handle)["files"]["P_file"])
    elif not path.endswith(".pt"):
        return None
    content = safe_load(path)
    if not (isinstance(content, dict) and "P" in content and "meta" in content):
        return None
    return dict(content["P"])


def state_dict_for_model(model: torch.nn.Module, path: str, use_ema: bool = False, verbose: bool = True
                         ) -> Dict[str, torch.Tensor]:
    """State dict of ``model`` from a checkpoint (``load_state_dict_from_ckpt``) or from the parameters of a deploy
    bundle (``read_qat_parameters``: the folded parameters are put into the unfolded network)."""
    folded = read_qat_parameters(path)
    if folded is None:
        return load_state_dict_from_ckpt(path, use_ema=use_ema, verbose=verbose)
    from quant.fold import unfold_parameters   # imported here: quant imports models
    if verbose:
        print(f"[checkpoint] folded parameters of a deploy bundle ({len(folded)} tensors) put into the network")
    return unfold_parameters(model, folded)


def load_weights(model: torch.nn.Module, path: str, use_ema: bool = True) -> None:
    """Strict load (every key must match, apart from the dropped legacy keys). ``path`` can also be the parameter
    file or the directory of a deploy bundle."""
    model.load_state_dict(state_dict_for_model(model, path, use_ema=use_ema), strict=True)
    print(f"Loaded {sum(p.numel() for p in model.parameters())} parameters from {path} (strict)")


def init_from_ckpt(model: torch.nn.Module, path: str, ignore_keys: Optional[Sequence[str]] = None, strict: bool = False,
                   use_ema: bool = False) -> None:
    """Warm start: copy every parameter/buffer of ``model`` that exists in the checkpoint
    with the same shape. With ``strict=True`` this is a strict ``load_state_dict`` (any
    missing or unexpected key fails). Otherwise parameters that are not transferred
    (missing, shape mismatch, or matching an ``ignore_keys`` substring) keep their
    initialisation and are recorded in ``model._fresh_param_names`` (used by the
    fresh-parameter LR group). ``path`` can also be the parameter file or the directory of a deploy
    bundle (the result of the quantisation-aware training, docs/QAT.md)."""
    print("Loading from", path)
    sd = state_dict_for_model(model, path, use_ema=use_ema)
    if strict and not ignore_keys:
        model.load_state_dict(sd, strict=True)
        model._fresh_param_names = set()
        print(f"Transferred all {len(list(model.parameters()))} parameters from {path} (strict)")
        return
    ignore_keys = ignore_keys or []
    loaded, total, missing, mismatch, reinit = 0, 0, [], [], []
    with torch.no_grad():
        for name, param in model.named_parameters():
            if any(k in name for k in ignore_keys):
                reinit.append(name)          # kept at its initialisation: a fresh parameter
                continue
            total += 1
            if name not in sd:
                missing.append(name)
            elif sd[name].shape != param.shape:
                print(f"Shape mismatch for {name}: expected {tuple(param.shape)}, got {tuple(sd[name].shape)}")
                mismatch.append(name)
            else:
                param.copy_(sd[name])
                loaded += 1
        for name, buf in model.named_buffers():
            if any(k in name for k in ignore_keys):
                continue
            if name in sd and sd[name].shape == buf.shape:
                buf.copy_(sd[name])
    if strict:
        assert loaded == total, f"Loaded {loaded}/{total} parameters from {path}, missing {missing + mismatch}"
    model._fresh_param_names = set(missing) | set(mismatch) | set(reinit)
    print(f"Transferred {loaded}/{total} parameters from {path}"
          + (f"; re-initialised {len(reinit)} (ignore_keys)" if reinit else ""))
    if missing:
        print(f"Missing {len(missing)} params: {missing[:5]}{'...' if len(missing) > 5 else ''}")
