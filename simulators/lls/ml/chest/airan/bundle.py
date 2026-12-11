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

"""Self-contained ML channel-estimator model bundle.

The bundle is this package directory: ``manifest.json`` (schema version 2)
plus the payload files it names, each with its SHA-256. Runtime loading
checks runtime assets and pinned source hashes. The manifest names the
vendored source snapshot (the ``vendor`` subpackage) that executes the model, the numerics configuration it needs, and the
input/output, key-mask, wrapper and routing contract the wrapper must honour.
Nothing here depends on the training repository.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = 2
BACKEND = "airan_qat_spec"
DEFAULT_BUNDLE = "airan_bucketF10_mx2c_qat_79a421fe"
BUNDLE_ROOT = Path(__file__).resolve().parent
QAT_SPEC = "qat_spec"
MXKN = "mxkn"
ENGINES = (QAT_SPEC, MXKN)
_log = logging.getLogger(__name__)


class EngineUnavailable(RuntimeError):
    """The requested execution engine cannot run here (e.g. MXKN without nvcc)."""


@dataclass(frozen=True, slots=True)
class Plan:
    """One fixed-shape model plan: physical PRB ceiling, rows, routing ceiling."""

    max_prb: int
    frequency_extent: int
    routing_max_prb: int


@dataclass(frozen=True, slots=True)
class InputContract:
    """How least-squares pilots are mapped onto the model window."""

    n_symbols: int
    rx_antennas: int
    plans: tuple[Plan, ...]
    placement: str
    padding: str
    input_scale: float
    normalization: str
    normalization_eps: float
    empty_mask_max_pilots: int


@dataclass(frozen=True, slots=True)
class OutputContract:
    """How the model output is mapped back onto the physical channel."""

    interpolation_window: str


@dataclass(frozen=True, slots=True)
class RoutingRules:
    """Allocations the model supports; anything else falls back to MMSE."""

    max_layers: int
    rx_antennas: tuple[int, ...]
    max_dmrs_occasions: int
    max_length: tuple[int, ...]
    configuration_type: tuple[int, ...]
    max_prb: int
    min_prb: int
    transform_precoding: bool
    per_prg: bool


@dataclass(frozen=True, slots=True)
class ModelBundle:
    name: str
    path: Path
    manifest: dict[str, Any]
    vendor: str
    input: InputContract
    output: OutputContract
    routing: RoutingRules

    def file(self, key: str) -> Path:
        return self.path / self.manifest["files"][key]["path"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode_fp8_state(flat: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    """Tensor-only ``{'sA/<op>': scalar, 'adj/<op>': tensor}`` -> ``{'sA', 'adj'}``."""

    state: dict[str, dict[str, Any]] = {"sA": {}, "adj": {}}
    for key, value in flat.items():
        group, name = key.split("/", 1)
        state[group][name] = float(value) if group == "sA" else value
    return state


def decode_abi8_scales(flat: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    """Tensor-only ``{'<boundary>/<mode>': tensor}``; ``pt`` scales become floats."""

    scales: dict[str, dict[str, Any]] = {}
    for key, value in flat.items():
        boundary, mode = key.split("/", 1)
        scales.setdefault(boundary, {})[mode] = float(value) if mode == "pt" else value
    return scales


def resolve_bundle_path(name_or_path: str | Path | None) -> Path:
    """Map ``None``, the bundle name, a directory or a manifest path to the bundle directory."""

    if name_or_path is None or str(name_or_path) in ("", DEFAULT_BUNDLE):
        return BUNDLE_ROOT
    candidate = Path(name_or_path).expanduser()
    if candidate.name == MANIFEST_NAME:
        candidate = candidate.parent
    if not (candidate / MANIFEST_NAME).is_file():
        raise FileNotFoundError(
            f"ML channel-estimator bundle {str(name_or_path)!r} not found; "
            f"the packaged bundle is {DEFAULT_BUNDLE!r}"
        )
    return candidate.resolve()


def read_bundle(name_or_path: str | Path | None = None) -> ModelBundle:
    """Parse and validate a bundle manifest without building the model."""

    path = resolve_bundle_path(name_or_path)
    manifest = json.loads((path / MANIFEST_NAME).read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{path}: unsupported ML bundle schema {manifest.get('schema_version')!r}"
        )
    if manifest.get("backend") != BACKEND:
        raise ValueError(f"{path}: unsupported ML backend {manifest.get('backend')!r}")
    if manifest.get("device") != "cuda":
        raise ValueError(f"{path}: unsupported ML device {manifest.get('device')!r}")
    contract = manifest["contract"]
    wrapper = manifest["wrapper"]
    routing = manifest["routing"]
    bundle = ModelBundle(
        name=manifest["name"],
        path=path,
        manifest=manifest,
        vendor=manifest["vendor_package"],
        input=InputContract(
            n_symbols=int(contract["n_symbols"]),
            rx_antennas=int(contract["rx_antennas"]),
            plans=tuple(
                Plan(
                    max_prb=int(plan["max_prb"]),
                    frequency_extent=int(plan["frequency_extent"]),
                    routing_max_prb=int(plan["routing_max_prb"]),
                )
                for plan in manifest["plans"]
            ),
            placement=str(wrapper["placement"]),
            padding=str(wrapper["padding"]),
            input_scale=float(wrapper["input_scale"]),
            normalization=str(wrapper["normalization"]["kind"]),
            normalization_eps=float(wrapper["normalization"]["eps"]),
            empty_mask_max_pilots=int(manifest["key_mask"]["empty_when_nsc_at_most"]),
        ),
        output=OutputContract(
            interpolation_window=str(wrapper["output"]["interpolation_window"]),
        ),
        routing=RoutingRules(
            max_layers=int(routing["max_layers"]),
            rx_antennas=tuple(routing["rx_antennas"]),
            max_dmrs_occasions=int(routing["max_dmrs_occasions"]),
            max_length=tuple(routing["max_length"]),
            configuration_type=tuple(routing["configuration_type"]),
            max_prb=int(routing["max_prb"]),
            min_prb=int(routing["min_prb"]),
            transform_precoding=bool(routing["transform_precoding"]),
            per_prg=bool(routing["per_prg"]),
        ),
    )
    if bundle.input.n_symbols != 1:
        raise NotImplementedError(
            f"{bundle.name}: only one-symbol ML channel-estimator models are "
            "supported by the lls wrapper"
        )
    if (
        bundle.input.placement != "center_floor_prb_aligned"
        or bundle.input.padding not in ("replicate", "type_aware")
    ):
        raise ValueError(
            f"{bundle.name}: unknown placement/padding "
            f"{bundle.input.placement!r}/{bundle.input.padding!r}"
        )
    if bundle.input.normalization != "rms_over_padded_window":
        raise ValueError(
            f"{bundle.name}: unknown normalization {bundle.input.normalization!r}"
        )
    if bundle.output.interpolation_window != "band":
        raise ValueError(
            f"{bundle.name}: unknown interpolation window "
            f"{bundle.output.interpolation_window!r}"
        )
    plans = bundle.input.plans
    if (
        not plans
        or any(
            not 0 < plan.routing_max_prb <= plan.max_prb
            or plan.frequency_extent < 6 * plan.max_prb
            for plan in plans
        )
        or any(
            lower.max_prb >= upper.max_prb
            or lower.routing_max_prb >= upper.routing_max_prb
            for lower, upper in zip(plans, plans[1:])
        )
    ):
        raise ValueError(f"{bundle.name}: malformed plan table {plans}")
    return bundle


def verify_bundle_files(bundle: ModelBundle) -> None:
    """Verify runtime assets and pinned sources."""
    for key, entry in bundle.manifest["files"].items():
        actual = _sha256(bundle.file(key))
        if actual != entry["sha256"]:
            raise ValueError(
                f"{bundle.name}: {entry['path']} sha256 {actual} "
                f"does not match manifest {entry['sha256']}"
            )

    for name, expected in bundle.manifest["source_sha256"].items():
        source = (BUNDLE_ROOT / name).resolve()
        if not source.is_relative_to(BUNDLE_ROOT.resolve()):
            raise ValueError(f"{bundle.name}: source path escapes the package: {name}")
        if _sha256(source) != expected:
            raise ValueError(f"{bundle.name}: source checksum mismatch: {name}")


def _load_tensors(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=True)


def cuda_unavailable_reason(device: torch.device | str) -> str | None:
    """Why ``device`` cannot run the CUDA-only backend; ``None`` when it can."""

    device = torch.device(device)
    if device.type != "cuda":
        return f"device {device} (the {BACKEND} backend runs on CUDA only)"
    if not torch.cuda.is_available():
        return f"device {device} (CUDA is unavailable)"
    return None


def vendor_module(bundle: ModelBundle, engine: str = QAT_SPEC) -> Any:
    """Import the vendored module that executes ``bundle`` with ``engine``."""

    if engine not in ENGINES:
        raise ValueError(
            f"unknown ML channel-estimator engine {engine!r}; use {ENGINES}"
        )
    if engine == QAT_SPEC:
        return _import_vendored(bundle, bundle.vendor, "vendor package")
    entry = bundle.manifest.get("engines", {}).get(engine)
    if entry is None:
        raise ValueError(f"{bundle.name}: the bundle provides no {engine} engine")
    return _import_vendored(bundle, entry["module"], "engine module")


def _import_vendored(bundle: ModelBundle, module: Any, kind: str) -> Any:
    # A leading dot or an empty part would make the relative import escape
    # this package.
    if not isinstance(module, str) or not all(
        part.isidentifier() for part in module.split(".")
    ):
        raise ValueError(f"{bundle.name}: invalid {kind} {module!r}")
    return importlib.import_module(f".{module}", __package__)


def build_network(
    bundle: ModelBundle, device: torch.device | str, engine: str = QAT_SPEC
) -> Any:
    """Verify the bundle files and build ``engine`` for it on a CUDA device.

    Raises :class:`EngineUnavailable` when MXKN cannot be built or run here.
    """

    reason = cuda_unavailable_reason(device)
    if reason is not None:
        raise RuntimeError(f"{bundle.name}: unsupported {reason}")
    verify_bundle_files(bundle)
    vendor = vendor_module(bundle, engine)
    spec = bundle.manifest["spec"]
    if engine != MXKN:
        return _build(vendor, bundle, spec, device)
    try:
        network = _build(vendor, bundle, spec, device)
    except vendor.MxknUnavailable as error:
        raise EngineUnavailable(f"{bundle.name}: MXKN unavailable: {error}") from error
    _log.info(
        "%s: MXKN backend on %s (sm_%s)", bundle.name, network.device, network.arch
    )
    if not network.bit_exact_expected:
        _log.warning(
            "%s: MXKN runs on sm_%s; bit-exact equality to the CUDA chain is only "
            "expected on compute capability 12.x",
            bundle.name,
            network.arch,
        )
    return network


def _build(vendor: Any, bundle: ModelBundle, spec: dict[str, Any], device: Any) -> Any:
    return vendor.build(
        _load_tensors(bundle.file("hc_params")),
        decode_fp8_state(_load_tensors(bundle.file("fp8_state"))),
        decode_abi8_scales(_load_tensors(bundle.file("abi8_scales"))),
        abi8=spec["abi8"],
        fp16_ops=tuple(spec["fp16_ops"]),
        p2_fold=spec["p2_fold"],
        hc_config=spec["hc_config"],
        device=device,
    )


_cache: dict[tuple[Path, str, str], Any] = {}
_failures: dict[tuple[Path, str, str], EngineUnavailable] = {}
_lock = threading.Lock()


def load_network(
    bundle: ModelBundle, device: torch.device | str, engine: str = QAT_SPEC
) -> Any:
    """Return a cached ``engine`` handle for ``bundle`` on ``device``.

    An :class:`EngineUnavailable` failure is cached too, so the MXKN build is
    attempted once per process and device.
    """

    device = torch.device(device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    key = (bundle.path, str(device), engine)
    with _lock:
        if key in _failures:
            raise _failures[key]
        network = _cache.get(key)
        if network is None:
            try:
                network = build_network(bundle, device, engine)
            except EngineUnavailable as error:
                _failures[key] = error
                raise
            _cache[key] = network
        return network


__all__ = [
    "BACKEND",
    "BUNDLE_ROOT",
    "DEFAULT_BUNDLE",
    "ENGINES",
    "EngineUnavailable",
    "InputContract",
    "MXKN",
    "QAT_SPEC",
    "MANIFEST_NAME",
    "ModelBundle",
    "OutputContract",
    "Plan",
    "RoutingRules",
    "SCHEMA_VERSION",
    "build_network",
    "cuda_unavailable_reason",
    "decode_abi8_scales",
    "decode_fp8_state",
    "load_network",
    "read_bundle",
    "resolve_bundle_path",
    "vendor_module",
    "verify_bundle_files",
]
