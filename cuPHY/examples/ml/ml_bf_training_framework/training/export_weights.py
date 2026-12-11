#!/usr/bin/env python3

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

"""Export an M3 checkpoint (.pt) to the ML-BFW runtime weight pack (.bin).

The CUDA runtime (cuPHY/src/cuphy/ml_bfw) links one MLBFWPK1 weight pack into
lib_ml_bfw_runtime.so, chosen with the CMake option ML_BFW_MODEL_WEIGHT_FILE.
This script writes that pack from a trainer checkpoint. The container format
lives in ../../common/weight_pack.py, which every cuPHY ML runtime shares;
this file holds only what is specific to M3: which 38 tensors the kernels bind
(model/ml_bfw_weights_io.h), in which order, and with which shapes.

Every tensor is the PyTorch parameter cast to FP16 as is: nn.Linear weights
stay [out, in], and the runtime does any padding or restaging itself.

Usage (from training/):
    python3 export_weights.py --ckpt /data/runs/m3_alpha/m3_alpha.pt --out m3_alpha.bin
    python3 export_weights.py --ckpt /data/runs/m3/best_model.pt --out m3.bin --weights ema
    python3 export_weights.py --ckpt new.pt --out new.bin \\
        --compare ../../../../src/cuphy/ml_bfw/weights/ml_bfw_weights_conv_h_p4.bin

--weights raw (the default) exports model_state_dict, the weights the shipped
pack holds; --weights ema exports the EMA weights the trainer scores (README
section 7.2).
"""

import argparse
import contextlib
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import weight_pack  # noqa: E402

MAGIC = weight_pack.MAGIC_ML_BFW
FP16_MAX = 65504.0

# The deployed rZF in model/rzf_chol.h uses lambda = 0.5 K / ||H||_F^2, which
# is the trainer's default (--rzf_lambda_c unset, recorded as None). Any value
# selects the trainer's other form, lambda = rzf_lambda_c * K / P_total, so even
# an explicit 0.5 trains against a different initial precoder.

# The runtime's GELU (gelu_erf in model/m1_transformer.h, despite its name) is
# the tanh approximation, the trainer's --gelu tanh. A model trained with the
# exact erf form runs slightly differently there; that is a numerical
# difference, not another architecture, so it is a warning, not an error.
DEPLOYED_GELU = "tanh"

# Kernel tensor name -> (PyTorch parameter, shape), in the order
# model/ml_bfw_weights_io.h binds them. The shapes are the deployed M3 config
# point (d_ue 32, 4 query heads over 1 KV head, d_ffn 32, local_hidden 32,
# output_hidden 64, t_per_ue 2, h_conv_channels 8); the runtime rejects any
# other element count at load, so a mismatch is caught here first.
TENSORS = [
    ("hconv_w", "h_conv.weight", (8, 8)),
    ("hconv_b", "h_conv.bias", (8,)),
    ("le0_w", "local_encoder.0.weight", (32, 77)),
    ("le0_b", "local_encoder.0.bias", (32,)),
    ("le2_w", "local_encoder.2.weight", (64, 32)),
    ("le2_b", "local_encoder.2.bias", (64,)),
    ("g0_w", "snr_film.gamma_net.0.weight", (8, 1)),
    ("g0_b", "snr_film.gamma_net.0.bias", (8,)),
    ("g2_w", "snr_film.gamma_net.2.weight", (32, 8)),
    ("g2_b", "snr_film.gamma_net.2.bias", (32,)),
    ("b0_w", "snr_film.beta_net.0.weight", (8, 1)),
    ("b0_b", "snr_film.beta_net.0.bias", (8,)),
    ("b2_w", "snr_film.beta_net.2.weight", (32, 8)),
    ("b2_b", "snr_film.beta_net.2.bias", (32,)),
    ("q_w", "encoder.layers.0.self_attn.q_proj.weight", (32, 32)),
    ("q_b", "encoder.layers.0.self_attn.q_proj.bias", (32,)),
    ("k_w", "encoder.layers.0.self_attn.k_proj.weight", (8, 32)),
    ("k_b", "encoder.layers.0.self_attn.k_proj.bias", (8,)),
    ("v_w", "encoder.layers.0.self_attn.v_proj.weight", (8, 32)),
    ("v_b", "encoder.layers.0.self_attn.v_proj.bias", (8,)),
    ("o_w", "encoder.layers.0.self_attn.out_proj.weight", (32, 32)),
    ("o_b", "encoder.layers.0.self_attn.out_proj.bias", (32,)),
    ("l1_w", "encoder.layers.0.linear1.weight", (32, 32)),
    ("l1_b", "encoder.layers.0.linear1.bias", (32,)),
    ("l2_w", "encoder.layers.0.linear2.weight", (32, 32)),
    ("l2_b", "encoder.layers.0.linear2.bias", (32,)),
    ("n1_w", "encoder.layers.0.norm1.weight", (32,)),
    ("n1_b", "encoder.layers.0.norm1.bias", (32,)),
    ("n2_w", "encoder.layers.0.norm2.weight", (32,)),
    ("n2_b", "encoder.layers.0.norm2.bias", (32,)),
    ("oh0_w", "ue_output_head.0.weight", (64, 64)),
    ("oh0_b", "ue_output_head.0.bias", (64,)),
    ("oh2_w", "ue_output_head.2.weight", (48, 64)),
    ("oh2_b", "ue_output_head.2.bias", (48,)),
    ("mu0_w", "mu_head.0.weight", (16, 32)),
    ("mu0_b", "mu_head.0.bias", (16,)),
    ("mu2_w", "mu_head.2.weight", (1, 16)),
    ("mu2_b", "mu_head.2.bias", (1,)),
]

# Architecture arguments the runtime is built for, as the trainer records them
# in a checkpoint's args. Some change no tensor shape (n_stages is the number
# of unfolded WMMSE stages, ML_BFW_MODEL_STAGES in model/ml_bfw_model_impl.cu),
# so the tensors alone cannot catch a mismatch. Older checkpoints record only
# some of these; the ones a checkpoint lacks are not checked.
DEPLOYED_ARGS = {
    "input_mode": "conv_h",
    "d_max": 4,
    "d_ue": 32,
    "n_heads": 4,
    "n_kv_heads": 1,
    "n_tx_layers": 1,
    "d_ffn": 32,
    "t_per_ue": 2,
    "local_hidden": 32,
    "output_hidden": 64,
    "h_conv_channels": 8,
    "h_pool": "mean",
    "n_stages": 2,
    # The mu head computes sigmoid(x) * mu_max + mu_min; the runtime fixes both
    # (kMuMin, kMuMax in model/include/transformer_m3/m3_shared.h).
    "mu_min": 0.01,
    "mu_max": 1.0,
}

# Wrappers that prefix parameter names (DataParallel, torch.compile).
STRIP_PREFIXES = ("module.", "_orig_mod.")


class ExportError(Exception):
    """The checkpoint cannot be exported to the deployed M3 layout."""


def load_state_dict(path: Path,
                    which: str) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None]:
    """Load the raw or EMA weights of a checkpoint.

    Args:
        path: A trainer checkpoint (best_model.pt, m3_alpha.pt,
            checkpoint_ep*.pt) or a bare state_dict.
        which: "raw" for model_state_dict, "ema" for the EMA shadow weights.

    Returns:
        (state_dict, args): parameter name to tensor with wrapper prefixes
        removed, and the checkpoint's training arguments as a dict (None for
        a bare state_dict).

    Raises:
        ExportError: If the file is not a checkpoint, EMA weights are asked
            for and the checkpoint has none, or two parameter names are the
            same once wrapper prefixes are removed.
    """
    ck = torch.load(path, map_location="cpu", weights_only=True)
    args = None
    if isinstance(ck, dict) and "model_state_dict" in ck:
        args = ck.get("args")
        if which == "ema":
            ema = ck.get("ema_state_dict")
            if ema is None:
                raise ExportError(f"{path} has no ema_state_dict; use --weights raw")
            sd = ema.get("shadow", ema)
        else:
            sd = ck["model_state_dict"]
    elif isinstance(ck, dict):
        if which == "ema":
            raise ExportError(f"{path} is a bare state_dict with no EMA weights")
        sd = ck
    else:
        raise ExportError(f"{path} is not a checkpoint dict or state_dict")

    clean = {}
    for name, value in sd.items():
        # Wrappers nest (torch.compile over DataParallel gives
        # "_orig_mod.module."), so strip until no known prefix is left.
        while name.startswith(STRIP_PREFIXES):
            name = name[len(next(p for p in STRIP_PREFIXES if name.startswith(p))):]
        if name in clean:
            raise ExportError(f"{path} holds {name} under two wrapper prefixes; "
                              "cannot tell which one to export")
        clean[name] = value
    if args is not None and not isinstance(args, dict):
        args = vars(args)
    return clean, args


def check_architecture(train_args: dict[str, Any] | None) -> None:
    """Check the architecture a checkpoint records against the deployed one.

    Args:
        train_args: The checkpoint's training arguments, or None for a bare
            state_dict (nothing to check).

    Raises:
        ExportError: Listing every recorded argument that differs from
            DEPLOYED_ARGS.
    """
    if not train_args:
        return
    errors = [f"--{k} {train_args[k]}, deployed is {v}"
              for k, v in DEPLOYED_ARGS.items()
              if train_args.get(k) is not None and train_args[k] != v]
    if errors:
        raise ExportError("checkpoint was trained for another architecture than the runtime:\n  "
                          + "\n  ".join(errors))


def runtime_warnings(train_args: dict[str, Any] | None) -> list[str]:
    """List how the runtime will differ from training without failing the export.

    Args:
        train_args: The checkpoint's training arguments, or None.

    Returns:
        One message per difference: any explicit --rzf_lambda_c (even 0.5,
        which selects lambda_c K / P_total, not the runtime's
        0.5 K / ||H||_F^2), and a GELU form other than the runtime's.
    """
    if not train_args:
        return []
    warnings = []
    lam = train_args.get("rzf_lambda_c")
    if lam is not None:
        warnings.append(
            f"trained with --rzf_lambda_c {lam}, i.e. an rZF regularizer of {lam} K / P_total, "
            f"but the runtime (model/rzf_chol.h) uses 0.5 K / ||H||_F^2 (the trainer's "
            f"default); the CUDA initial precoder differs from training unless the runtime "
            f"is changed to match.")
    gelu = train_args.get("gelu")
    if gelu is not None and gelu != DEPLOYED_GELU:
        warnings.append(f"trained with --gelu {gelu}, but the runtime computes the "
                        f"{DEPLOYED_GELU} form; expect small differences from the trainer's "
                        f"scores.")
    return warnings


def to_fp16(sd: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """Check every deployed tensor and cast it to FP16.

    Args:
        sd: Parameter name to tensor, as load_state_dict returns it.

    Returns:
        An ordered dict of kernel tensor name to a flat FP16 array, in the
        order the runtime binds them.

    Raises:
        ExportError: Listing every tensor that is missing, has another shape,
            holds non-finite values or overflows FP16, and every parameter
            the runtime has no slot for (a model with more layers than the
            deployed one would otherwise lose them silently).
    """
    out, errors = {}, []
    deployed = {key for _, key, _ in TENSORS}
    for key in sorted(set(sd) - deployed):
        errors.append(f"{key}: not part of the deployed M3 model")
    for name, key, shape in TENSORS:
        t = sd.get(key)
        if t is None:
            errors.append(f"{name}: missing {key}")
            continue
        if tuple(t.shape) != shape:
            errors.append(f"{name}: {key} has shape {tuple(t.shape)}, deployed is {shape}")
            continue
        a = t.detach().cpu().double().numpy()
        if not np.isfinite(a).all():
            errors.append(f"{name}: {key} has non-finite values")
            continue
        if np.abs(a).max() > FP16_MAX:
            errors.append(f"{name}: {key} exceeds the FP16 range (max |x| = {np.abs(a).max():.4g})")
            continue
        out[name] = a.astype(np.float32).astype(np.float16).ravel()
    if errors:
        raise ExportError("checkpoint does not match the deployed M3 layout:\n  "
                          + "\n  ".join(errors))
    return out


def max_rounding_error(sd: dict[str, torch.Tensor], tensors: dict[str, np.ndarray]) -> float:
    """Measure what the FP16 cast lost.

    Args:
        sd: Parameter name to the original tensor, as load_state_dict returns it.
        tensors: Kernel tensor name to its FP16 array, as to_fp16 returns it.

    Returns:
        The largest absolute rounding error over all tensors, each relative to
        the largest magnitude in its own tensor.
    """
    worst = 0.0
    for name, key, _ in TENSORS:
        a = sd[key].detach().cpu().double().numpy().ravel()
        scale = max(np.abs(a).max(initial=0.0), 1e-30)
        err = np.abs(a - tensors[name].astype(np.float64)).max(initial=0.0)
        worst = max(worst, float(err / scale))
    return worst


def write_atomically(path: Path, data: bytes) -> None:
    """Write data to path so that path is either untouched or complete.

    The bytes go to a temporary file in the same directory, which then
    replaces path, so a failed write never leaves a truncated pack behind.

    Args:
        path: The file to write; its directory is created if needed.
        data: The bytes to write.

    Raises:
        OSError: If the directory, the temporary file or the replace fails;
            the temporary file is removed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        # After a successful replace tmp no longer exists, so this only
        # removes the leftover of a failed (or interrupted) write.
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: The arguments to parse; None parses sys.argv.

    Returns:
        The parsed arguments: ckpt, out, weights and compare.
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True,
                    help="best_model.pt, m3_alpha.pt, checkpoint_ep*.pt or a state_dict")
    ap.add_argument("--out", type=Path, required=True, help="output .bin weight pack")
    ap.add_argument("--weights", choices=("raw", "ema"), default="raw",
                    help="model_state_dict (raw, default) or the EMA shadow weights")
    ap.add_argument("--compare", type=Path, metavar="BIN",
                    help="also report the difference against an existing weight pack")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Export a checkpoint and report on it.

    Args:
        argv: The command line arguments; None uses sys.argv.

    Returns:
        0 when the pack was written, 1 when the checkpoint or the reference
        pack could not be used (nothing is written then).
    """
    args = parse_args(argv)
    try:
        sd, train_args = load_state_dict(args.ckpt, args.weights)
        check_architecture(train_args)
        tensors = to_fp16(sd)
        reference = (weight_pack.unpack(args.compare.read_bytes(), MAGIC)
                     if args.compare else None)
    except (ExportError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    blob = weight_pack.pack(MAGIC, tensors)
    back = weight_pack.unpack(blob, MAGIC)
    assert all(np.array_equal(tensors[n], a) for n, a in back.items())
    try:
        write_atomically(args.out, blob)
    except OSError as e:
        print(f"error: cannot write {args.out}: {e}", file=sys.stderr)
        return 1

    n_params = sum(t.size for t in tensors.values())
    print(f"wrote {args.out}  ({len(TENSORS)} tensors, {n_params} params, {len(blob)} bytes)")
    print(f"  source: {args.ckpt} [{args.weights}], "
          f"max FP16 rounding {max_rounding_error(sd, tensors):.2e} of tensor max")
    if train_args:
        keys = ("loss", "alpha", "physics_mode", "rzf_lambda_c")
        recorded = [f"{k} {train_args[k]}" for k in keys if train_args.get(k) is not None]
        if recorded:
            print(f"  trained: {', '.join(recorded)}")
    for warning in runtime_warnings(train_args):
        print(f"  warning: {warning}")
    if reference is not None:
        rows = weight_pack.compare(tensors, reference)
        print(f"compare with {args.compare}:")
        for name, diff in rows:
            if diff is None:
                print(f"  {name:6s}  absent or a different size in the reference")
            elif diff:
                print(f"  {name:6s}  max |diff| {diff:.4g}")
        same = sum(diff == 0.0 for _, diff in rows)
        extra = sorted(set(reference) - set(tensors))
        print(f"  {same}/{len(TENSORS)} tensors identical"
              + (f"; reference also holds {', '.join(extra)}" if extra else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
