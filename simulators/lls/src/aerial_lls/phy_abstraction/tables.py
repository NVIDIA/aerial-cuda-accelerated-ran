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

"""Flat measured-count AWGN and channel-beta tables shared with Aerial-SLS."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .curves import reconstruct_curve

if TYPE_CHECKING:
    from aerial_lls.pusch.config import PuschCaseConfig

KEY_FIELDS = ("mcs_table", "mcs", "layers", "base_graph", "cbs")
ESTIMATOR = {"name": "count-weighted-isotonic-jeffreys", "synthetic_points": False}


def freeze(value: Any) -> Any:
    """Detach and recursively freeze JSON-shaped metadata."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


@dataclass(frozen=True, order=True, slots=True)
class CurveKey:
    mcs_table: int
    mcs: int
    layers: int
    base_graph: int
    cbs: int

    def __post_init__(self) -> None:
        values = tuple(getattr(self, field) for field in KEY_FIELDS)
        if any(type(value) is not int for value in values):
            raise TypeError("curve key coordinates must be built-in integers")
        if self.mcs_table != 2 or not 0 <= self.mcs <= 27:
            raise ValueError("only standardized Table 2, MCS 0--27 is supported")
        if self.layers not in (1, 2, 3, 4) or self.base_graph not in (1, 2):
            raise ValueError("invalid layer count or base graph")
        if not 0 < self.cbs <= (8448 if self.base_graph == 1 else 3840):
            raise ValueError("CBS is outside base-graph information capacity")

    @classmethod
    def from_mapping(cls, value: Mapping[str, int]) -> "CurveKey":
        if set(value) != set(KEY_FIELDS):
            raise ValueError("invalid exact key field set")
        return cls(*(value[field] for field in KEY_FIELDS))


@dataclass(frozen=True, slots=True)
class CurveRecord:
    key: CurveKey
    snr_db: tuple[float, ...]
    n_errors: tuple[int, ...]
    n_trials: tuple[int, ...]
    bler: tuple[float, ...]
    provenance: Mapping[str, Any]
    signature: Mapping[str, int]


def _json_value(value):
    if is_dataclass(value):
        # asdict deep-copies non-dataclass members; immutable mapping proxies
        # deliberately cannot be pickled. Traverse without thawing/copying.
        return {
            field.name: _json_value(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unserializable measurement identity type: {type(value).__name__}")


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            _json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def key_from_pusch(config: PuschCaseConfig) -> CurveKey:
    """Map a native Table-2 allocation to its segmented-CBS lookup identity."""
    if config.coding.mcs_table != 1:
        raise ValueError("only internal table 1 (standardized Table 2) is supported")
    return CurveKey(
        mcs_table=2,
        mcs=config.coding.mcs_index,
        layers=config.allocation.layers,
        base_graph=config.coding.base_graph,
        cbs=config.coding.code_block_payload_size,
    )


def awgn_document(rows):
    """Build the consumer schema, retaining the caller's measured counts."""
    rows = sorted(rows, key=lambda row: CurveKey.from_mapping(row["key"]))
    result = dict(
        schema_version=1,
        kind="py6g-phy-abs-awgn-curves",
        mcs_table=2,
        estimator=ESTIMATOR.copy(),
        curve_count=len(rows),
        curves=rows,
    )
    parse_awgn(result)
    return result


def _signature(key, provenance):
    # Diagnostic metadata only, not an extra lookup coordinate. Old donor
    # rows used a two-RE/PRB overhead; new measurements retain G explicitly.
    lengths = provenance.get("rate_matched_lengths")
    if lengths:
        if any(type(value) is not int or value <= 0 for value in lengths):
            raise ValueError("invalid measured rate-matching lengths")
        return freeze(dict(e_min=min(lengths), e_max=max(lengths)))
    prbs, qm, blocks = (
        provenance.get(name) for name in ("n_prb", "qm", "n_code_blocks")
    )
    symbols, dmrs = provenance.get("n_symbols"), provenance.get("n_dmrs_symbols")
    if (
        any(type(v) is not int or v <= 0 for v in (prbs, qm, blocks, symbols))
        or type(dmrs) is not int
    ):
        return freeze({})
    data_re = provenance.get(
        "data_resource_elements", (12 * (symbols - dmrs) - 2) * prbs
    )
    unit = qm * key.layers
    short, remainder = divmod(data_re, blocks)
    return freeze(dict(e_min=unit * short, e_max=unit * (short + bool(remainder))))


def parse_awgn(document):
    """Validate all stored curves, including unactivated higher-rank records."""
    if (
        not isinstance(document, dict)
        or type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
        or document.get("kind") != "py6g-phy-abs-awgn-curves"
        or document.get("mcs_table") != 2
        or document.get("estimator") != ESTIMATOR
    ):
        raise ValueError("unsupported AWGN schema, table or estimator")
    rows = document.get("curves")
    if (
        not isinstance(rows, list)
        or type(document.get("curve_count")) is not int
        or document["curve_count"] != len(rows)
    ):
        raise ValueError("AWGN curve count mismatch")
    records = {}
    for row in rows:
        key = CurveKey.from_mapping(row["key"])
        if key in records:
            raise ValueError(f"duplicate AWGN curve key: {key}")
        raw, provenance = row.get("curve"), row.get("provenance")
        if not isinstance(raw, dict) or not isinstance(provenance, dict):
            raise TypeError("each curve needs counts and provenance objects")
        snr, errors, trials = (
            tuple(raw.get(name, ())) for name in ("snr_db", "n_errors", "n_trials")
        )
        probabilities = reconstruct_curve(snr, errors, trials)
        records[key] = CurveRecord(
            key=key,
            snr_db=snr,
            n_errors=errors,
            n_trials=trials,
            bler=probabilities,
            provenance=freeze(provenance),
            signature=_signature(key, provenance),
        )
    return records


def read_awgn(path):
    return parse_awgn(json.loads(path.read_text(encoding="utf-8")))


def read_beta(path):
    return parse_beta(json.loads(path.read_text(encoding="utf-8")))


def parse_beta(document):
    if (
        type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
        or document.get("kind")
        not in ("py6g-phy-abs-beta", "phy_abs_uma_scalar_beta_table")
    ):
        raise ValueError("unsupported beta schema")
    rows = document.get("records")
    if not isinstance(rows, list) or len(rows) != 28:
        raise ValueError("beta table requires all 28 MCS records")
    values = {}
    for row in rows:
        mcs, beta = row.get("mcs"), row.get("beta_linear")
        if (
            row.get("mcs_table") != 2
            or type(mcs) is not int
            or not 0 <= mcs < 28
            or mcs in values
            or type(beta) not in (int, float)
            or not math.isfinite(beta)
            or beta <= 0
        ):
            raise ValueError(
                "beta records require unique MCS keys and finite positive linear values"
            )
        values[mcs] = float(beta)
    return tuple(values[mcs] for mcs in range(28))


def runtime_keys():
    """Derive the 142-RE/PRB rank-1/2 envelope with native host coding."""
    from types import SimpleNamespace

    from aerial_lls.pusch.config import _derive_coding

    keys = set()
    for prbs in range(1, 274):
        for layers in (1, 2):
            budget = SimpleNamespace(
                rb_size=prbs, data_resource_elements=142 * prbs, layers=layers
            )
            for mcs in range(28):
                coding = _derive_coding(
                    {"mcsTable": 1, "mcsIndex": mcs, "rvIndex": 0}, budget
                )
                keys.add(
                    CurveKey(
                        mcs_table=2,
                        mcs=mcs,
                        layers=layers,
                        base_graph=coding.base_graph,
                        cbs=coding.code_block_payload_size,
                    )
                )
    return frozenset(keys)


def write_json(path, document) -> None:
    """Publish atomically without replacing an existing measurement/table."""
    path = Path(path)
    encoded = (
        json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            staging = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staging, path)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def curve_row(record):
    """Return portable raw counts, without native-only index/qualification data."""

    return dict(
        key=asdict(record.key),
        curve=dict(
            snr_db=list(record.snr_db),
            n_errors=list(record.n_errors),
            n_trials=list(record.n_trials),
        ),
        provenance=_json_value(record.provenance),
    )


@dataclass(frozen=True, slots=True)
class CurveBundle:
    curves: Mapping[CurveKey, CurveRecord]
    metadata: Mapping[str, Any]

    @classmethod
    def from_document(cls, document):
        """Load the same flat AWGN schema used by generation and Aerial-SLS."""
        curves = parse_awgn(document)
        metadata = {k: v for k, v in document.items() if k != "curves"}
        return cls(MappingProxyType(curves), freeze(metadata))


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def load_bundle() -> CurveBundle:
    """Load flat Aerial-SLS tables; higher-rank stored curves stay unactivated."""
    from aerial_lls.package_data import (
        read_binary_resource,
        resource_path,
        resource_spec,
    )

    from .tables import parse_awgn, parse_beta, runtime_keys

    documents = {}
    for name in ("awgn_curves.json", "beta_tdl_a.json", "beta_uma.json"):
        path = resource_path(name)
        if getattr(path, "is_symlink", lambda: False)():
            raise ValueError("table resources must not be symlinks")
        encoded = read_binary_resource(name)
        if hashlib.sha256(encoded).hexdigest() != resource_spec(name).sha256:
            raise ValueError(
                "checksum mismatch for the exact table bytes being decoded"
            )
        documents[name] = json.loads(encoded, object_pairs_hook=_unique_object)
    curves = parse_awgn(documents["awgn_curves.json"])
    required = runtime_keys()
    missing = required - curves.keys()
    if missing:
        raise ValueError(
            f"missing required AWGN curve: {min(missing)} ({len(missing)} missing)"
        )
    betas = {
        profile: parse_beta(documents[name])
        for profile, name in (("tdl_a", "beta_tdl_a.json"), ("uma", "beta_uma.json"))
    }
    return CurveBundle(
        MappingProxyType({key: curves[key] for key in sorted(required)}),
        freeze(
            dict(
                schema_version=1,
                kind="py6g-phy-abs-awgn-curves",
                stored_curve_count=len(curves),
                runtime_key_count=len(required),
                beta_tables=betas,
                calibration=dict(
                    status="imported_py6g_reference", production_eligible=False
                ),
                uma_policy="shared_500m_isd_6deg_reference_not_validation_of_other_deployments",
            )
        ),
    )
