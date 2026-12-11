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

"""Human-readable formatting helpers for ``__repr__`` of public data objects.

Keeps the pretty-print logic for :class:`~aerial_sls.api.scene.Scene`,
:class:`~aerial_sls.channel.model.ChannelDrop`, and
:class:`~aerial_sls.results.SimResults` in one place. The reprs summarize large
tensors (shape + min/mean/max) rather than dumping them; :func:`set_print_options`
additionally keeps any *raw* tensor/array print truncated.
"""

from __future__ import annotations

import sys

import torch

__all__ = ["MeanReport", "set_print_options", "shape_str", "stat_line"]


def shape_str(t: torch.Tensor) -> str:
    """Render a tensor shape as ``"21×210"`` (or ``"scalar"`` for 0-d)."""
    return "×".join(str(s) for s in t.shape) if t.ndim else "scalar"


def stat_line(label: str, t: torch.Tensor, *, unit: str = "", label_w: int = 19) -> str:
    """One aligned summary line: ``label (shape)  min .. mean .. max [unit]``."""
    f = t.detach().float()
    unit_s = f" {unit}" if unit else ""
    shape = f"({shape_str(t)})"
    return (
        f"  {label:<{label_w}}{shape:<12}"
        f"min {f.min().item():8.2f}  mean {f.mean().item():8.2f}  "
        f"max {f.max().item():8.2f}{unit_s}"
    )


class MeanReport(dict):
    """A ``{field: mean}`` mapping that pretty-prints one entry per line.

    Still a plain ``dict`` (subscriptable, iterable), so it composes with the
    rest of the code while displaying nicely in a notebook or via ``print``.
    """

    def __repr__(self) -> str:  # noqa: D105
        if not self:
            return "MeanReport(empty)"
        w = max(len(k) for k in self)
        body = "\n".join(f"  {k:<{w}} : {v:9.3f}" for k, v in self.items())
        return f"mean of each field:\n{body}"


def set_print_options() -> None:
    """Keep raw tensor/array prints truncated and readable (call once on import).

    Sets torch's print options (torch is always imported) and, only if NumPy is
    already loaded, NumPy's — we never import NumPy just for this, honoring the
    no-NumPy-in-compute-paths convention in :mod:`aerial_sls.runtime`.
    """
    torch.set_printoptions(precision=4, threshold=1000, edgeitems=3, linewidth=120)
    np = sys.modules.get("numpy")
    if np is not None:
        np.set_printoptions(precision=4, threshold=1000, edgeitems=3, linewidth=120, suppress=True)


set_print_options()
