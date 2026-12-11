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

"""Generate randomly-initialized DNN checkpoints for the cuMAC ``trtEngine``
latency benchmark.

Given a ``modelConfig.yaml`` describing one or more MLPs (e.g. ``mlp_4x512``:
input 512, four hidden layers ``[512, 512, 512, 512]``, output 32), this script
builds each network, randomizes its parameters, and writes one ``<name>.pt``
checkpoint per model. Each run first wipes prior artifacts from the output
directory, then (by default) also pre-exports the cached ``<name>.onnx`` and a
ready-to-run ``<name>.infConfig.yaml`` next to the checkpoint -- so the model
benchmarks immediately even where the runtime python lacks the ``onnx`` package
(e.g. inside the Aerial build container) -- a ``<name>.mlp`` file with the same
network for the cumacAiranInference engines (direct CUDA and TensorRT; see
``cumacAiranSubcontext/cumacAiranInference/airan_mlp.py``), and a single
``model_summary.pdf`` describing every generated model (layer structure,
activation, parameter counts).

The checkpoints are *bit-for-bit compatible* with the bundled ``pt_to_onnx.py``
exporter that ``trtEngine`` invokes on a ``.pt`` cache miss: each network is the
deployable actor path ``actor(encoder(obs)) -> logits``, where (``act`` is the
configurable ``activation``: SiLU by default, or ReLU)

    encoder = mlp(input_dim, encoder_layers, act) + LayerNorm(hidden) + act
    actor   = mlp(hidden, [*actor_head_layers, output_dim], act)

and the saved file is ``{"policy": state_dict, "model_config": {...}}`` -- the
same structure produced by the DRL trainer. By default every hidden layer goes
into the encoder trunk and the actor is a single output projection, so the
network is exactly ``input -> hidden_layers -> output``.

Typical usage::

    python3 gen_models.py                       # uses ./modelConfig.yaml
    python3 gen_models.py -c modelConfig.yaml -o generatedModels
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import importlib.util
import math
import os
import subprocess
import sys
import uuid
from types import ModuleType
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:  # NumPy comes with the MLP writer and is not needed at run time otherwise
    import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception as exc:  # pragma: no cover - clearer error than a raw traceback
    sys.stderr.write(
        "ERROR: gen_models.py requires PyTorch. Install it with "
        "'python3 -m pip install torch'.\n"
        f"Import error: {exc}\n"
    )
    raise SystemExit(2)

try:
    import yaml
except Exception as exc:  # pragma: no cover
    sys.stderr.write(
        "ERROR: gen_models.py requires PyYAML. Install it with "
        "'python3 -m pip install pyyaml'.\n"
        f"Import error: {exc}\n"
    )
    raise SystemExit(2)


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# pt_to_onnx.py lives one directory up (examples/ml/pt_to_onnx.py).
_PT_TO_ONNX = os.path.normpath(os.path.join(_THIS_DIR, os.pardir, "pt_to_onnx.py"))
# The MLP file writer of the cumacAiranInference module.
_AIRAN_MLP = os.path.normpath(os.path.join(
    _THIS_DIR, os.pardir, "cumacAiranSubcontext", "cumacAiranInference", "airan_mlp.py"))

# Artifact patterns this script (and the trtEngine cache it feeds) produce. Used
# to wipe a previous run's output so each generation starts from a clean slate.
# MLP files are removed only when the manifest records them (see clean_output_dir).
_GENERATED_GLOBS = ("*.pt", "*.onnx", "*.engine", "*.trt", "*.plan", "*.infConfig.yaml", "*.pdf")
# The MLP files this script wrote into an output directory, one file name per line.
_MLP_MANIFEST = "gen_models_mlp_manifest.txt"


def _load_module(path: str, name: str) -> ModuleType:
    """Import a Python file as a module."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"could not find {os.path.basename(path)} (looked at {path})")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = module  # dataclasses look their module up while it executes
    spec.loader.exec_module(module)
    return module


def _load_pt_to_onnx_module():
    """Import the sibling ``pt_to_onnx.py`` as a module.

    Reusing the exporter's own network definition (``ActorLogitsModule``) and
    helpers (``activation_class``) guarantees the generated ``state_dict``
    keys/shapes and activation choices always match what the exporter rebuilds,
    even if the architecture there changes.
    """
    return _load_module(_PT_TO_ONNX, "cumac_pt_to_onnx")


def mlp_layers(model: nn.Module, airan_mlp: ModuleType) -> list[Any]:
    """The deployable network (``encoder`` then ``actor``) as cumacAiranInference MLP layers.

    Every ``nn.Linear`` opens a layer; a following ``nn.LayerNorm`` and
    activation belong to it. The observation normalizer clamps its output,
    which an MLP file cannot express, so a model with one has no MLP file.

    Args:
        model: The actor module ``build_checkpoint()`` returns.
        airan_mlp: The loaded ``airan_mlp.py`` module, whose ``MlpLayer`` the
            layers are and whose ``write_mlp()`` writes them.

    Returns:
        The ``airan_mlp.MlpLayer`` list, in order.

    Raises:
        ValueError: The model has an observation normalizer, a Linear layer
            without bias, a LayerNorm that is not affine or has another
            epsilon, two activations after one Linear layer, or a module the
            MLP file cannot express.
    """
    if getattr(model, "obs_normalizer", None) is not None:
        raise ValueError("the observation normalizer cannot be expressed in an MLP file")

    def numpy(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().cpu().float().numpy()

    layers: list[Any] = []
    for module in [*model.encoder, *model.actor]:
        if isinstance(module, nn.Linear):
            if module.bias is None:
                raise ValueError("a Linear layer without bias")
            layers.append(airan_mlp.MlpLayer(weight=numpy(module.weight), bias=numpy(module.bias)))
        elif not layers:
            raise ValueError(f"{type(module).__name__} before the first Linear layer")
        elif isinstance(module, nn.LayerNorm):
            if (layers[-1].gamma is not None or layers[-1].activation != "none"
                    or not module.elementwise_affine or module.bias is None
                    or abs(module.eps - airan_mlp.LAYER_NORM_EPS) > 1e-12):
                raise ValueError(
                    "a LayerNorm that is not affine, has another epsilon or follows an activation")
            layers[-1].gamma = numpy(module.weight)
            layers[-1].beta = numpy(module.bias)
        elif isinstance(module, (nn.SiLU, nn.ReLU)):
            if layers[-1].activation != "none":
                raise ValueError("two activations after one Linear layer")
            layers[-1].activation = "silu" if isinstance(module, nn.SiLU) else "relu"
        else:
            raise ValueError(f"unsupported module {type(module).__name__}")
    return layers


def is_plain_file_name(name: str) -> bool:
    """Whether ``name`` can name a model's output files as is: printable (no line
    break or other control character), with no directory part and no surrounding
    spaces. The manifest records one file name per line, and its reader strips
    each line."""
    return (name != "" and name.isprintable() and os.path.basename(name) == name
            and name == name.strip())


def read_mlp_manifest(output_dir: str) -> list[str]:
    """Return the MLP file names that the manifest of ``output_dir`` records.

    Only plain ``*.mlp`` file names count: an entry with a directory part is
    ignored, so the manifest can never name a file outside ``output_dir``.
    """
    try:
        with open(os.path.join(output_dir, _MLP_MANIFEST), encoding="utf-8") as f:
            entries = [line.strip() for line in f]
    except FileNotFoundError:
        return []
    names = [e for e in entries if e.endswith(".mlp") and os.path.basename(e) == e]
    return list(dict.fromkeys(names))


def mlp_write_mode(output_dir: str, file_name: str) -> bool | None:
    """How this script may write ``file_name`` into ``output_dir``.

    True: replace it, since the manifest records the name and it is not a link.
    False: the name is not recorded and is free, so create it only while it
    stays free. None: leave it, since a link or a file the manifest does not
    record holds the name.
    """
    path = os.path.join(output_dir, file_name)
    if os.path.islink(path):
        return None
    if file_name in read_mlp_manifest(output_dir):
        return True
    return None if os.path.lexists(path) else False


def publish_file(output_dir: str, file_name: str, data: bytes, *, replace: bool) -> bool:
    """Write ``data`` as ``file_name`` in ``output_dir`` without following a link.

    The bytes go to a new file in ``output_dir`` (created exclusively, so never
    through a link), which then takes over the name. With ``replace`` it takes
    the name from whatever holds it (a link of that name is replaced, its target
    left untouched). Without, the name must still be free: False means another
    file took it in the meantime, and that file is kept.
    """
    tmp = os.path.join(output_dir, f".gen_models.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        path = os.path.join(output_dir, file_name)
        if replace:
            os.replace(tmp, path)
            return True
        try:
            os.link(tmp, path)  # fails when the name is taken
        except FileExistsError:
            return False
        except OSError:  # no hard links on this file system: create the name exclusively
            try:
                out = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            except FileExistsError:
                return False
            try:
                with os.fdopen(out, "wb") as f:
                    f.write(data)
            except BaseException:
                os.remove(path)  # the incomplete file this call created
                raise
        return True
    finally:
        if os.path.lexists(tmp):
            os.remove(tmp)


def publish_mlp(output_dir: str, file_name: str, data: bytes) -> None:
    """Publish ``data`` as this script's MLP file ``file_name`` and record it.

    Raises ValueError when the name belongs to someone else (a link, or a file
    the manifest does not record, also one created meanwhile) and OSError when
    writing fails. Either way the call leaves no unrecorded file behind: later
    runs would keep such a file and never regenerate it.
    """
    path = os.path.join(output_dir, file_name)
    replace = mlp_write_mode(output_dir, file_name)
    if replace is None:
        raise ValueError(f"{path} is a link or a file gen_models.py did not write")
    if not publish_file(output_dir, file_name, data, replace=replace):
        raise ValueError(f"{path} was created by another writer; it is kept")
    try:
        write_mlp_manifest(output_dir, [*read_mlp_manifest(output_dir), file_name])
    except (OSError, ValueError):
        if not replace:  # a replaced name is recorded already
            with contextlib.suppress(OSError):
                os.remove(path)
        raise


def lock_output_dir(output_dir: str) -> int:
    """Hold an exclusive lock on ``output_dir`` for the rest of the run.

    Concurrent runs on the same directory take turns, so they never race over
    the manifest or over who publishes a file. Returns the lock's descriptor,
    which stays open until the process exits.
    """
    import fcntl  # POSIX only, like the rest of the toolchain

    fd = os.open(os.path.join(output_dir, ".gen_models.lock"),
                 os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o666)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def write_mlp_manifest(output_dir: str, names: Sequence[str]) -> None:
    """Record ``names`` as the MLP files this script owns in ``output_dir``;
    an empty list removes the manifest."""
    path = os.path.join(output_dir, _MLP_MANIFEST)
    if not names:
        if os.path.lexists(path):
            os.remove(path)
        return
    text = "".join(f"{name}\n" for name in dict.fromkeys(names))
    publish_file(output_dir, _MLP_MANIFEST, text.encode("utf-8"), replace=True)


def clean_output_dir(output_dir: str) -> int:
    """Delete previously-generated artifacts (.pt/.onnx/.engine/.infConfig.yaml,
    plus the trtEngine engine cache) from ``output_dir``, and the MLP files that
    the manifest records as written by this script.

    Only the known generated file types are removed, so an accidentally shared
    output directory keeps any unrelated files. An MLP file that the manifest
    does not record is kept, even when its name matches a configured model (and
    the run does not overwrite it either; see publish_mlp).
    A recorded file that cannot be removed stays recorded. Returns the count
    removed.
    """
    if not os.path.isdir(output_dir):
        return 0
    paths = [path for pattern in _GENERATED_GLOBS
             for path in sorted(glob.glob(os.path.join(output_dir, pattern)))]
    removed = 0
    for path in paths:
        try:
            os.remove(path)
            removed += 1
        except OSError as err:
            sys.stderr.write(f"WARNING: could not remove {path}: {err}\n")
    kept: list[str] = []
    for name in read_mlp_manifest(output_dir):
        path = os.path.join(output_dir, name)
        try:
            os.remove(path)
            removed += 1
        except FileNotFoundError:
            pass
        except OSError as err:
            sys.stderr.write(f"WARNING: could not remove {path}: {err}\n")
            kept.append(name)
    write_mlp_manifest(output_dir, kept)
    return removed


def onnx_sidecar_path(output_dir: str, name: str, obs_normalize: bool) -> str:
    """Path of the cached ONNX the trtEngine benchmark looks for next to a .pt.

    Mirrors trtEngine's ``ensureOnnxFromPt`` naming: ``<stem>.onnx``, with a
    ``.obsnorm`` infix when the observation normalizer is folded into the graph.
    """
    stem = f"{name}.obsnorm" if obs_normalize else name
    return os.path.join(output_dir, f"{stem}.onnx")


def export_onnx(pt_path: str, onnx_path: str, *, include_obs_normalizer: bool,
                input_name: str = "obs", output_name: str = "logits") -> None:
    """Export ``pt_path`` to ``onnx_path`` via the bundled pt_to_onnx.py exporter.

    Runs the exact same command the trtEngine benchmark would, but in this
    script's interpreter -- so the cached ONNX is produced wherever ``onnx`` is
    installed (e.g. on the host), letting the benchmark run even where its own
    python lacks the ``onnx`` package (e.g. inside the build container).
    """
    cmd = [
        sys.executable, _PT_TO_ONNX,
        "--checkpoint", pt_path,
        "--output", onnx_path,
        "--input-name", input_name,
        "--output-name", output_name,
    ]
    if include_obs_normalizer:
        cmd.append("--include-obs-normalizer")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(onnx_path):
        raise RuntimeError((result.stderr or result.stdout or "").strip()
                           or f"pt_to_onnx.py exited with code {result.returncode}")


def _as_int_list(values: Sequence[Any]) -> list[int]:
    return [int(v) for v in values]


def resolve_layers(spec: dict[str, Any]) -> tuple[list[int], list[int], list[int]]:
    """Resolve (hidden_layers, encoder_layers, actor_head_layers) for one model.

    ``hidden_layers`` is the full list of hidden widths. It can be given
    directly, or via the ``hidden`` + ``depth`` shorthand. The actor-critic
    split defaults to "all hidden layers in the encoder, actor is just the
    output projection"; it can be overridden with explicit ``encoder_layers``
    and/or ``actor_head_layers``.
    """
    hidden_layers = spec.get("hidden_layers")
    if hidden_layers is None:
        hidden = spec.get("hidden")
        depth = spec.get("depth")
        if hidden is None or depth is None:
            raise ValueError(
                "each model needs 'hidden_layers' (a list) or both 'hidden' and 'depth'"
            )
        hidden_layers = [int(hidden)] * int(depth)
    hidden_layers = _as_int_list(hidden_layers)
    if not hidden_layers:
        raise ValueError("'hidden_layers' must contain at least one layer")

    enc = spec.get("encoder_layers")
    act = spec.get("actor_head_layers")
    if enc is None and act is None:
        encoder_layers = list(hidden_layers)
        actor_head_layers: list[int] = []
    else:
        encoder_layers = _as_int_list(enc) if enc is not None else list(hidden_layers)
        actor_head_layers = _as_int_list(act) if act is not None else []
    if not encoder_layers:
        raise ValueError("'encoder_layers' must contain at least one layer")
    return hidden_layers, encoder_layers, actor_head_layers


def randomize_parameters(model: nn.Module, seed: int) -> None:
    """Deterministically (re)initialize every parameter from a random source.

    Linear layers get the standard Kaiming-uniform weight init; LayerNorm gains
    a randomized (rather than identity) affine transform so the saved model is
    genuinely random end-to-end. The seed makes the result reproducible.
    """
    torch.manual_seed(int(seed))
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
            if module.bias is not None:
                fan_in = module.weight.size(1)
                bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
                nn.init.uniform_(module.bias, -bound, bound)
        elif isinstance(module, nn.LayerNorm):
            if module.elementwise_affine:
                nn.init.normal_(module.weight, mean=1.0, std=0.05)
                nn.init.normal_(module.bias, mean=0.0, std=0.02)


def build_checkpoint(
    actor_module_cls,
    *,
    input_dim: int,
    output_dim: int,
    hidden_layers: list[int],
    encoder_layers: list[int],
    actor_head_layers: list[int],
    obs_normalize: bool,
    seed: int,
    activation: str,
) -> tuple[dict[str, Any], nn.Module]:
    """Build one randomized actor network.

    Returns the trainer-style checkpoint dict and the built ``nn.Module`` (the
    latter so callers can introspect the exact layer structure for reporting).
    """
    model = actor_module_cls(
        obs_dim=input_dim,
        action_dim=output_dim,
        encoder_layers=encoder_layers,
        actor_head_layers=actor_head_layers,
        include_obs_normalizer=False,
        activation=activation,
    )
    randomize_parameters(model, seed)
    model.eval()

    state = dict(model.state_dict())  # encoder.* and actor.* tensors

    # Always store the running-observation normalizer buffers so the checkpoint
    # works whether or not the benchmark folds the normalizer into the graph
    # (this mirrors the real trainer checkpoints, which always carry them).
    if obs_normalize:
        torch.manual_seed(int(seed) + 9973)
        state["obs_normalizer.rms.mean"] = torch.randn(input_dim)
        state["obs_normalizer.rms.var"] = torch.rand(input_dim) + 0.5
        state["obs_normalizer.rms.count"] = torch.tensor(1.0e4)
    else:
        state["obs_normalizer.rms.mean"] = torch.zeros(input_dim)
        state["obs_normalizer.rms.var"] = torch.ones(input_dim)
        state["obs_normalizer.rms.count"] = torch.tensor(0.0)

    model_config = {
        "obs_dim": int(input_dim),
        "action_dim": int(output_dim),
        "hidden": int(hidden_layers[0]) if hidden_layers else 0,
        "depth": len(encoder_layers),
        "hidden_layers": list(hidden_layers),
        "encoder_layers": list(encoder_layers),
        "actor_head_layers": list(actor_head_layers),
        "obs_normalize": bool(obs_normalize),
        "activation": str(activation),
        "generated_by": "gen_models.py",
    }
    return {"policy": state, "model_config": model_config}, model


def describe_model(model: nn.Module) -> list[tuple[str, str, int]]:
    """Ordered ``(label, detail, num_params)`` rows for the deployable policy.

    Walks the actual ``encoder``/``actor`` submodules (and the optional folded
    observation normalizer) so the reported structure always matches the graph
    that gets exported to ONNX -- including the activation modules and the
    LayerNorm at the end of the encoder trunk.
    """
    rows: list[tuple[str, str, int]] = []

    def _detail(m: nn.Module) -> str:
        if isinstance(m, nn.Linear):
            tail = "" if m.bias is not None else "  (no bias)"
            return f"{m.in_features} -> {m.out_features}{tail}"
        if isinstance(m, nn.LayerNorm):
            return f"normalized_shape={tuple(m.normalized_shape)}"
        return ""  # parameterless activation

    if getattr(model, "obs_normalizer", None) is not None:
        rows.append(("obs_normalizer", "folds raw obs (non-trainable)", 0))
    for seq_name in ("encoder", "actor"):
        seq = getattr(model, seq_name, None)
        if seq is None:
            continue
        for idx, layer in enumerate(seq):
            n_params = sum(t.numel() for t in layer.parameters())
            rows.append((f"{seq_name}.{idx} {type(layer).__name__}", _detail(layer), n_params))
    return rows


def write_summary_pdf(path: str, summaries: list[dict[str, Any]]) -> str:
    """Write a single PDF summarizing every generated model.

    Prefers ``reportlab`` (rich tables); falls back to ``matplotlib`` so the
    summary still renders wherever either package is installed. Returns the name
    of the backend used; raises RuntimeError if neither package is available.
    """
    try:
        _write_pdf_reportlab(path, summaries)
        return "reportlab"
    except ImportError:
        pass
    try:
        _write_pdf_matplotlib(path, summaries)
        return "matplotlib"
    except ImportError as exc:
        raise RuntimeError(
            "needs the 'reportlab' or 'matplotlib' package "
            f"(e.g. 'python3 -m pip install reportlab'): {exc}"
        ) from exc


def _summary_facts(s: dict[str, Any]) -> list[tuple[str, str]]:
    """The per-model key/value facts shown above the layer table (both backends)."""
    return [
        ("Structure", s["structure"]),
        ("Activation", str(s["activation"])),
        ("Encoder layers", str(s["encoder_layers"])),
        ("Actor head layers", str(s["actor_head_layers"]) if s["actor_head_layers"] else "[] (output projection only)"),
        ("LayerNorm", "yes (after encoder trunk)"),
        ("Obs normalizer", "on (folded into graph)" if s["obs_normalize"] else "off"),
        ("Engine precision", str(s["precision"])),
        ("RNG seed", str(s["seed"])),
        ("Trainable params (policy)", f"{s['num_params']:,}"),
    ]


def _write_pdf_reportlab(path: str, summaries: list[dict[str, Any]]) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
    )

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(
        path, pagesize=LETTER, title="cuMAC trtEngine model summary",
        leftMargin=0.7 * inch, rightMargin=0.7 * inch,
        topMargin=0.7 * inch, bottomMargin=0.7 * inch,
    )
    story: list[Any] = [
        Paragraph("cuMAC trtEngine - generated model summary", styles["Title"]),
        Paragraph(
            f"{len(summaries)} model(s); each network is actor(encoder(obs)) -> logits.",
            styles["Normal"],
        ),
        Spacer(1, 0.2 * inch),
    ]

    for i, s in enumerate(summaries):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(str(s["name"]), styles["Heading1"]))

        facts = Table(
            [[k, v] for k, v in _summary_facts(s)],
            colWidths=[2.0 * inch, 4.6 * inch], hAlign="LEFT",
        )
        facts.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.whitesmoke, colors.white]),
        ]))
        story.append(facts)
        story.append(Spacer(1, 0.18 * inch))

        story.append(Paragraph("Layer structure", styles["Heading2"]))
        rows: list[list[str]] = [["#", "Module", "Detail", "Params"]]
        for j, (label, detail, n_params) in enumerate(s["layers"]):
            rows.append([str(j), label, detail, f"{n_params:,}" if n_params else "-"])
        rows.append(["", "Total trainable params", "", f"{s['num_params']:,}"])
        layer_tbl = Table(
            rows, colWidths=[0.4 * inch, 2.5 * inch, 2.7 * inch, 1.0 * inch], hAlign="LEFT",
        )
        layer_tbl.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe6f3")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
            ("BACKGROUND", (0, -1), (-1, -1), colors.whitesmoke),
            ("ALIGN", (0, 0), (0, -1), "RIGHT"),
            ("ALIGN", (3, 0), (3, -1), "RIGHT"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(layer_tbl)

    doc.build(story)


def _write_pdf_matplotlib(path: str, summaries: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        for s in summaries:
            fig = plt.figure(figsize=(8.5, 11))
            ax = fig.add_subplot(111)
            ax.axis("off")
            lines = [f"Model: {s['name']}", ""]
            for k, v in _summary_facts(s):
                lines.append(f"{k + ':':28s}{v}")
            lines += ["", "Layer structure:",
                      f"  {'#':>2}  {'Module':26.26s} {'Detail':26.26s} {'Params':>12s}",
                      "  " + "-" * 70]
            for j, (label, detail, n_params) in enumerate(s["layers"]):
                shown = f"{n_params:,}" if n_params else "-"
                lines.append(f"  {j:>2}  {label:26.26s} {detail:26.26s} {shown:>12s}")
            lines += ["  " + "-" * 70,
                      f"  {'':>2}  {'Total trainable params':26s} {'':26s} {s['num_params']:>12,}"]
            ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left",
                    family="monospace", fontsize=9, transform=ax.transAxes)
            pdf.savefig(fig)
            plt.close(fig)


def _bool_str(value: bool) -> str:
    return "true" if value else "false"


def write_inf_config(
    path: str,
    *,
    pt_name: str,
    script_path: str,
    input_dim: int,
    output_dim: int,
    obs_normalize: bool,
    precision: str,
    use_cuda_graph: bool,
    workspace_mib: int,
    batch_size: int,
    max_batch_size: int,
    warmup_iters: int,
    timing_iters: int,
    copy_input_each_iter: bool,
) -> None:
    """Emit an infConfig.yaml (minimal-YAML dialect the C++ benchmark parses).

    ``script_path`` (the pt_to_onnx.py exporter) is written relative to this
    config file so the config stays valid regardless of where the source tree is
    mounted (e.g. on the host vs. inside the Aerial build container).
    """
    text = f"""# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Auto-generated by gen_models.py for model '{pt_name}'. Run with:
#   ./trtEngine -c {os.path.basename(path)}

model:
  path: {pt_name}
  inputName: obs
  outputName: logits
  obsDim: {int(input_dim)}
  actionDim: {int(output_dim)}
  includeObsNormalizer: {_bool_str(obs_normalize)}

precision: {precision}

engine:
  useCudaGraph: {_bool_str(use_cuda_graph)}
  workspaceMiB: {int(workspace_mib)}
  cache: true
  cacheDir: ""
  forceRebuild: false

conversion:
  python: python3
  script: {script_path}

runtime:
  gpuId: 0
  batchSize: {int(batch_size)}
  maxBatchSize: {int(max_batch_size)}

latency:
  warmupIters: {int(warmup_iters)}
  timingIters: {int(timing_iters)}
  copyInputEachIter: {_bool_str(copy_input_each_iter)}

verbose: true
"""
    with open(path, "w") as f:
        f.write(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-c",
        "--config",
        default=os.path.join(_THIS_DIR, "modelConfig.yaml"),
        help="Path to modelConfig.yaml (default: alongside this script).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Override the output directory from the config.",
    )
    parser.add_argument(
        "--no-inf-config",
        action="store_true",
        help="Do not emit the companion infConfig.<name>.yaml files.",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Keep existing artifacts instead of wiping the output directory first.",
    )
    parser.add_argument(
        "--no-onnx",
        action="store_true",
        help="Do not pre-export the cached .onnx next to each .pt (the benchmark "
        "would then convert the .pt at runtime, which needs 'onnx' in its python).",
    )
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Do not write the model_summary.pdf describing the generated models.",
    )
    parser.add_argument(
        "--no-mlp",
        action="store_true",
        help="Do not write the <name>.mlp file of each model for the cumacAiranInference engines.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    config_path = os.path.abspath(args.config)
    if not os.path.exists(config_path):
        sys.stderr.write(f"ERROR: model config not found: {config_path}\n")
        return 2
    config_dir = os.path.dirname(config_path)

    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}

    models = cfg.get("models")
    if not models:
        sys.stderr.write(f"ERROR: '{config_path}' has no 'models' list.\n")
        return 2

    defaults = dict(cfg.get("defaults", {}))
    emit_inf_config = bool(cfg.get("emit_inf_config", True)) and not args.no_inf_config
    emit_onnx = bool(cfg.get("emit_onnx", True)) and not args.no_onnx
    emit_pdf = bool(cfg.get("emit_pdf", True)) and not args.no_pdf
    emit_mlp = bool(cfg.get("emit_mlp", True)) and not args.no_mlp
    airan_mlp = None
    if emit_mlp:
        try:
            airan_mlp = _load_module(_AIRAN_MLP, "cumac_airan_mlp")
        except (ImportError, FileNotFoundError) as err:  # the writer needs NumPy
            sys.stderr.write(f"WARNING: no MLP files are written: {err}\n")
            emit_mlp = False

    out_dir_rel = args.output_dir or cfg.get("output_dir", "generatedModels")
    output_dir = out_dir_rel if os.path.isabs(out_dir_rel) else os.path.join(config_dir, out_dir_rel)
    os.makedirs(output_dir, exist_ok=True)
    lock_output_dir(output_dir)

    pt_module = _load_pt_to_onnx_module()
    actor_module_cls = pt_module.ActorLogitsModule

    print(f"[gen_models] config:      {config_path}")
    print(f"[gen_models] output dir:  {output_dir}")
    print(f"[gen_models] exporter:    {_PT_TO_ONNX}")
    if not args.no_clean:
        removed = clean_output_dir(output_dir)
        print(f"[gen_models] cleaned:     removed {removed} existing artifact(s)")
    print(f"[gen_models] {len(models)} model(s) to generate")
    print("-" * 72)

    seen_names: set[str] = set()
    summaries: list[dict[str, Any]] = []
    mlp_runs: list[tuple[str, str]] = []  # (infConfig, MLP file) pairs that this run wrote
    for index, raw in enumerate(models):
        spec = dict(defaults)
        spec.update(raw or {})

        name = spec.get("name")
        if not name:
            sys.stderr.write(f"ERROR: model #{index} is missing 'name'.\n")
            return 2
        name = str(name)
        if not is_plain_file_name(name):
            sys.stderr.write(f"ERROR: model name {name!r} must be a plain file name (printable, "
                             "no directory part, no surrounding spaces).\n")
            return 2
        if name in seen_names:
            sys.stderr.write(f"ERROR: duplicate model name '{name}'.\n")
            return 2
        seen_names.add(name)

        input_dim = int(spec.get("input_dim", spec.get("obs_dim", 0)))
        output_dim = int(spec.get("output_dim", spec.get("action_dim", 0)))
        if input_dim <= 0 or output_dim <= 0:
            sys.stderr.write(
                f"ERROR: model '{name}' needs positive 'input_dim' and 'output_dim'.\n"
            )
            return 2

        try:
            hidden_layers, encoder_layers, actor_head_layers = resolve_layers(spec)
        except ValueError as err:
            sys.stderr.write(f"ERROR: model '{name}': {err}\n")
            return 2

        obs_normalize = bool(spec.get("obs_normalize", False))
        seed = int(spec.get("seed", 0)) + index

        activation = str(spec.get("activation", "silu")).strip().lower()
        try:
            pt_module.activation_class(activation)  # validate early for a clear error
        except ValueError as err:
            sys.stderr.write(f"ERROR: model '{name}': {err}\n")
            return 2

        checkpoint, model = build_checkpoint(
            actor_module_cls,
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_layers=hidden_layers,
            encoder_layers=encoder_layers,
            actor_head_layers=actor_head_layers,
            obs_normalize=obs_normalize,
            seed=seed,
            activation=activation,
        )

        pt_name = f"{name}.pt"
        pt_path = os.path.join(output_dir, pt_name)
        torch.save(checkpoint, pt_path)

        num_params = sum(t.numel() for k, t in checkpoint["policy"].items()
                         if not k.startswith("obs_normalizer."))
        trunk = " -> ".join(str(w) for w in hidden_layers)
        summaries.append({
            "name": name,
            "structure": f"{input_dim} -> [{trunk}] -> {output_dim}",
            "activation": activation,
            "encoder_layers": encoder_layers,
            "actor_head_layers": actor_head_layers,
            "obs_normalize": obs_normalize,
            "precision": str(spec.get("precision", "fp16")),
            "seed": seed,
            "num_params": num_params,
            "layers": describe_model(model),
        })
        print(f"[{index}] {name}")
        print(f"      structure:  {input_dim} -> [{trunk}] -> {output_dim}  ({activation.upper()}, LayerNorm trunk)")
        print(f"      split:      encoder_layers={encoder_layers} actor_head_layers={actor_head_layers}")
        print(f"      obs_norm:   {obs_normalize}   seed={seed}   params={num_params:,}")
        print(f"      saved:      {pt_path}")

        if emit_onnx:
            onnx_path = onnx_sidecar_path(output_dir, name, obs_normalize)
            try:
                export_onnx(pt_path, onnx_path, include_obs_normalizer=obs_normalize)
                print(f"      onnx:       {onnx_path}")
            except Exception as err:  # noqa: BLE001 - keep the .pt; ONNX is a cache
                sys.stderr.write(
                    f"WARNING: ONNX pre-export for '{name}' failed: {err}\n"
                    f"         The .pt was still written; the benchmark will try to convert it\n"
                    f"         at runtime (needs the 'onnx' package in that python).\n"
                )

        mlp_written = None
        if emit_mlp:
            mlp_path = os.path.join(output_dir, f"{name}.mlp")
            try:
                if obs_normalize:
                    raise ValueError(
                        "the observation normalizer cannot be expressed in an MLP file")
                data = airan_mlp.to_bytes(mlp_layers(model, airan_mlp))
                publish_mlp(output_dir, f"{name}.mlp", data)
                mlp_written = mlp_path
                print(f"      mlp:        {mlp_path}")
            except (ValueError, OSError) as err:
                sys.stderr.write(f"WARNING: no MLP file for '{name}': {err}\n")

        if emit_inf_config:
            inf_path = os.path.join(output_dir, f"{name}.infConfig.yaml")
            # Path to the exporter, relative to the emitted config's directory,
            # so the config resolves identically on the host and in the container.
            script_path = os.path.relpath(_PT_TO_ONNX, output_dir)
            write_inf_config(
                inf_path,
                pt_name=pt_name,
                script_path=script_path,
                input_dim=input_dim,
                output_dim=output_dim,
                obs_normalize=obs_normalize,
                precision=str(spec.get("precision", "fp16")),
                use_cuda_graph=bool(spec.get("use_cuda_graph", True)),
                workspace_mib=int(spec.get("workspace_mib", 1024)),
                batch_size=int(spec.get("batch_size", 32)),
                max_batch_size=int(spec.get("max_batch_size", spec.get("batch_size", 32))),
                warmup_iters=int(spec.get("warmup_iters", 200)),
                timing_iters=int(spec.get("timing_iters", 2000)),
                copy_input_each_iter=bool(spec.get("copy_input_each_iter", False)),
            )
            print(f"      infConfig:  {inf_path}")
            if mlp_written is not None:
                mlp_runs.append((inf_path, mlp_written))
        print()

    if emit_pdf and summaries:
        pdf_path = os.path.join(output_dir, "model_summary.pdf")
        try:
            backend = write_summary_pdf(pdf_path, summaries)
            print(f"[gen_models] model summary PDF ({backend}): {pdf_path}")
        except Exception as err:  # noqa: BLE001 - PDF is a convenience artifact
            sys.stderr.write(f"WARNING: model summary PDF not written: {err}\n")

    print("-" * 72)
    print(f"[gen_models] done: {len(models)} checkpoint(s) written to {output_dir}")
    if emit_inf_config:
        first = models[0].get("name")
        print("[gen_models] benchmark one with, e.g.:")
        print(f"    ./trtEngine -c {os.path.join(output_dir, first + '.infConfig.yaml')}")
    if mlp_runs:  # only a config and an MLP file that this run wrote
        inf_path, mlp_path = mlp_runs[0]
        print("[gen_models] or run one on the cumacAiranInference engines "
              "(-b cuda or -b tensorrt), e.g.:")
        print(f"    ./cumacAiranSubcontext -c {inf_path} -b cuda -m {mlp_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
