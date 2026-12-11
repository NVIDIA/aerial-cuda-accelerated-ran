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

"""Channel-backend selection and construction.

Each backend builds a :class:`~aerial_sls.channel.model.ChannelModel`; the rest
of the simulator consumes only that interface.
"""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .native.uma import NativeUMaModel

if TYPE_CHECKING:
    from ..sim_params import SimParams
    from .model import ChannelModel

__all__ = [
    "CAPABILITIES",
    "CHANNEL_BACKENDS",
    "CHANNEL_MODELS",
    "BackendCapability",
    "ChannelBackend",
    "ChannelBackendError",
    "NativeChannelBackend",
    "get_channel_backend",
    "require_supported_granularity",
    "resolve_backend_name",
]


class ChannelBackendError(RuntimeError):
    """Requested channel backend cannot run in the current environment."""


class ChannelBackend(ABC):
    """Factory for a concrete channel model."""

    #: Stable backend identifier (matches the ``channel.backend`` config value).
    name: str = "abstract"

    @abstractmethod
    def make_channel_model(
        self,
        p: SimParams,
        *,
        generator: torch.Generator | None = None,
    ) -> ChannelModel:
        """Construct the :class:`~aerial_sls.channel.model.ChannelModel` for ``p``.

        Args:
            p: derived simulation parameters (carries antenna geometry, FFT size,
                carrier/scenario, the per-UE/cell counts, …).
            generator: RNG threaded through the channel draws (so a seeded run is
                reproducible). Backends that do not draw from a torch generator
                (e.g. gpu3gpp, which has its own internal RNG) may use it only to
                derive a deterministic seed.
        """
        raise NotImplementedError  # pragma: no cover


class NativeChannelBackend(ChannelBackend):
    """Native TR 38.901 UMa backend."""

    name = "native"

    def make_channel_model(
        self,
        p: SimParams,
        *,
        generator: torch.Generator | None = None,
    ) -> ChannelModel:
        """Return a :class:`~aerial_sls.channel.native.uma.NativeUMaModel` for ``p``."""
        require_supported_granularity(p, "native")
        _require_cpu_generator("native", generator)
        return NativeUMaModel.from_params(p)


@dataclass(frozen=True)
class BackendCapability:
    """Supported models and runtime requirements for a backend."""

    models: tuple[str, ...]
    granularities: tuple[str, ...]
    needs_cuda: bool = False
    cpu_generator_only: bool = False


CAPABILITIES: dict[str, BackendCapability] = {
    "native": BackendCapability(
        models=("UMa",),
        granularities=("subcarrier",),
        cpu_generator_only=True,
    ),
    "gpu3gpp": BackendCapability(
        models=("UMa", "UMi"),
        granularities=("subcarrier", "prb", "prbg"),
        needs_cuda=True,
    ),
}

#: Concrete backend names. The config also accepts the meta-value ``"auto"``,
#: resolved by :func:`resolve_backend_name`.
CHANNEL_BACKENDS: tuple[str, ...] = tuple(CAPABILITIES)

#: Every recognized ``channel.model`` selector, in first-declared order.
CHANNEL_MODELS: tuple[str, ...] = tuple(
    dict.fromkeys(m for cap in CAPABILITIES.values() for m in cap.models)
)


def require_supported_granularity(p: SimParams, backend: str) -> None:
    """Raise unless the backend supports the configured frequency granularity."""
    gran = getattr(p, "freq_granularity", "subcarrier")
    allowed = CAPABILITIES[backend].granularities
    if gran not in allowed:
        raise NotImplementedError(
            f"the {backend!r} channel backend supports freq_granularity {allowed}, got {gran!r}"
        )


def _require_cpu_generator(backend: str, generator: torch.Generator | None) -> None:
    """Raise if a CUDA generator is handed to a backend whose draws are CPU-side."""
    if not CAPABILITIES[backend].cpu_generator_only:
        return
    if generator is not None and generator.device.type != "cpu":
        raise NotImplementedError(
            f"the {backend!r} channel backend needs a CPU generator (got "
            f"{generator.device}); its per-link CIR draws are CPU-side. Build one "
            'with make_generator(seed, device="cpu") -- this also keeps the channel '
            "realisation identical on CPU and GPU -- or use the gpu3gpp backend."
        )


def gpu3gpp_is_available() -> bool:
    """Check whether CUDA and the GPU3GPP module are present.

    Requires both a CUDA device and the ``gpu3gppchan`` package. Kept separate from
    :func:`resolve_backend_name` so callers can report *why* a run fell back.

    Returns:
        bool: Whether CUDA is visible and ``gpu3gppchan`` is discoverable; this
        probe does not validate the extension API or driver compatibility.
    """
    if not torch.cuda.is_available():
        return False
    return importlib.util.find_spec("gpu3gppchan") is not None


def resolve_backend_name(name: str | None, *, model: str | None = None) -> str:
    """Resolve the configured backend, defaulting to capability-based selection.

    Args:
        name: Backend name, or ``None``/empty for ``"auto"``.
        model: Propagation scenario, defaulting to ``"UMa"``.

    Returns:
        str: Concrete backend name, ``"native"`` or ``"gpu3gpp"`` for known
        inputs. Automatic selection prefers GPU3GPP when CUDA and its package
        are available, otherwise native for UMa. UMi always needs GPU3GPP.
        Explicit names are normalized to lowercase and validated by the factory.

    Pin a concrete backend for reproducible comparisons across machines, since
    the backends use different models. The resolved name is recorded in
    ``SimParams.channel_backend``.
    """
    key = (name or "auto").lower()
    if key != "auto":
        return key
    if gpu3gpp_is_available():
        return "gpu3gpp"
    return "native" if (model or "UMa") in CAPABILITIES["native"].models else "gpu3gpp"


def get_channel_backend(name: str | None, *, model: str | None = None) -> ChannelBackend:
    """Resolve a ``channel.backend`` name (+ model) to a :class:`ChannelBackend`.

    Args:
        name: ``"auto"`` (the default), ``"native"`` or ``"gpu3gpp"``.
            ``None``/empty -> ``"auto"``. See :func:`resolve_backend_name` for
            how ``"auto"`` resolves.
        model: the ``channel.model`` selector (defaults to ``"UMa"``). Threaded
            into the gpu3gpp backend so it builds the requested model. The config
            value on ``p.channel_model`` is the runtime source of truth; this
            is the fallback for direct/API construction.

    Returns:
        The backend instance.

    Raises:
        ValueError: on an unknown backend name.
        ChannelBackendError: if the selected backend cannot run in the current
            environment, including a missing backend dependency.
    """
    mdl = model or "UMa"
    key = resolve_backend_name(name, model=mdl)
    cap = CAPABILITIES.get(key)
    if cap is None:
        raise ValueError(
            f"unknown channel backend {name!r}; valid backends are {['auto', *CHANNEL_BACKENDS]}."
        )
    if cap.needs_cuda and not torch.cuda.is_available():
        raise ChannelBackendError(
            "channel.backend='gpu3gpp' needs a CUDA device and none is visible. "
            "Set channel.backend='auto' to fall back to native wherever gpu3gpp "
            "cannot run, or 'native' to pin the CPU-capable backend (UMa only). "
            "The two backends use different channel models."
        )
    if key == "native":
        return NativeChannelBackend()
    # Import the CUDA backend only when selected.
    try:
        from .gpu3gpp._backend import Gpu3gppChannelBackend  # noqa: PLC0415

        return Gpu3gppChannelBackend(model=mdl)
    except ImportError as exc:
        raise ChannelBackendError(str(exc)) from exc
