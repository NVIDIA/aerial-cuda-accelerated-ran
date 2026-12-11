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

"""Load and validate the NVIDIA cuPHY AWGN measurements and EESM beta tables."""

from __future__ import annotations

import functools
import hashlib
import json
import math
from dataclasses import dataclass
from importlib.resources import files
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from .mcs_tables import MCS_TABLE
from .segmentation import segment_transport_block, transport_block_size

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable

_BUNDLE_ID = "phy_abs_cuphy_all_prb"
_KEY_FIELDS = ("mcs_table", "mcs", "layers", "base_graph", "cbs")
_EXPECTED_ESTIMATOR = {
    "name": "count-weighted-isotonic-jeffreys",
    "synthetic_points": False,
}


@dataclass(frozen=True, order=True, slots=True)
class AwgnCurveKey:
    """Exact identity of one AWGN code-BLER curve.

    Attributes:
        mcs_table: Standard MCS table identifier; packaged measurements use ``2``.
        mcs: Zero-based standard MCS index, 0-27 for the packaged table.
        layers: Number of spatial transmission layers.
        base_graph: LDPC base graph identifier, ``1`` or ``2``.
        cbs: Segmented code-block size in bits, before LDPC filler bits.
    """

    mcs_table: int
    mcs: int
    layers: int
    base_graph: int
    cbs: int


@dataclass(frozen=True, slots=True)
class RawAwgnCurve:
    """Measured AWGN counts and runtime-selection status.

    Attributes:
        key: Five-field identity of the measured code-block configuration.
        snr_db: Finite, strictly increasing measured SNR support in dB.
        n_errors: Failed decode counts aligned with ``snr_db``.
        n_trials: Positive decode trial counts aligned with ``snr_db``.
        supported: Whether the key belongs to the derived rank-1/2 runtime set;
            other stored records remain available as measurement evidence.
    """

    key: AwgnCurveKey
    snr_db: tuple[float, ...]
    n_errors: tuple[int, ...]
    n_trials: tuple[int, ...]
    supported: bool


@dataclass(frozen=True, slots=True)
class BetaRecord:
    """One EESM beta indexed by table and zero-based MCS.

    Attributes:
        mcs_table: Standard MCS table identifier, ``2`` for packaged records.
        mcs: Zero-based standard MCS index, 0-27.
        beta_linear: Finite positive EESM calibration parameter in linear units,
            used with linear input SINRs.
    """

    mcs_table: int
    mcs: int
    beta_linear: float


@dataclass(frozen=True, slots=True)
class BetaTable:
    """One named EESM beta family.

    Attributes:
        path: JSON filename relative to the packaged tables directory.
        profile: Runtime profile identifier, ``"tdl_a"`` or ``"uma"``.
        records: Tuple of 28 beta records in the source file's order.
    """

    path: str
    profile: str
    records: tuple[BetaRecord, ...]


@dataclass(frozen=True, slots=True)
class PhyAbstractionBundle:
    """Parsed numerical evidence with a derived runtime-key index.

    Attributes:
        bundle_id: Identifier of the packaged measurement bundle.
        curves: All measured records in source order, including validation-only
            records outside the rank-1/2 runtime set.
        runtime_keys: Exact keys derived from standardized sizing for the
            supported MCS, rank, and physical-PRB envelope.
        runtime_curve_indices: Sorted pairs mapping runtime keys to zero-based
            record indices in ``curves``.
        beta_tables: Parsed TDL-A and shared UMa beta families.
        awgn_file_sha256: Hexadecimal SHA-256 digest of packaged AWGN file bytes.
        awgn_canonical_content_sha256: Digest of those same plain JSON bytes;
            retained for compatibility with comparison reports.
    """

    bundle_id: str
    curves: tuple[RawAwgnCurve, ...]
    runtime_keys: frozenset[AwgnCurveKey]
    runtime_curve_indices: tuple[tuple[AwgnCurveKey, int], ...]
    beta_tables: tuple[BetaTable, ...]
    awgn_file_sha256: str
    awgn_canonical_content_sha256: str

    def beta_table(self, profile: str) -> BetaTable:
        """Return the beta table for one runtime profile.

        Args:
            profile: Profile identifier stored with the beta table.

        Returns:
            The matching beta table.

        Raises:
            ValueError: If the profile is absent from the bundle.
        """
        for table in self.beta_tables:
            if table.profile == profile:
                return table
        raise ValueError(f"unknown EESM beta profile: {profile!r}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Traversable) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path.name} must contain a JSON object")
    return value


def _require_int(value: object, field: str, *, positive: bool = False) -> int:
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{field} must be positive")
    return value


def _parse_key(value: object) -> AwgnCurveKey:
    if not isinstance(value, dict) or set(value) != set(_KEY_FIELDS):
        raise TypeError("AWGN curve key must contain the exact five-field identity")
    key = AwgnCurveKey(
        mcs_table=_require_int(value["mcs_table"], "mcs_table"),
        mcs=_require_int(value["mcs"], "mcs"),
        layers=_require_int(value["layers"], "layers", positive=True),
        base_graph=_require_int(value["base_graph"], "base_graph"),
        cbs=_require_int(value["cbs"], "cbs", positive=True),
    )
    if key.mcs_table != 2 or not 0 <= key.mcs <= 27 or key.layers > 4:
        raise ValueError(f"unsupported AWGN table/MCS/layers in {key}")
    if key.base_graph not in (1, 2):
        raise ValueError(f"invalid base graph in {key}")
    return key


def _parse_curve_points(
    raw_curve: dict[str, Any], key: AwgnCurveKey
) -> tuple[tuple[float, ...], tuple[int, ...], tuple[int, ...]]:
    snr_db = tuple(float(item) for item in raw_curve.get("snr_db", ()))
    n_errors = tuple(raw_curve.get("n_errors", ()))
    n_trials = tuple(raw_curve.get("n_trials", ()))
    if not snr_db or not (len(snr_db) == len(n_errors) == len(n_trials)):
        raise ValueError(f"unequal or empty AWGN arrays for {key}")
    if any(not math.isfinite(item) for item in snr_db) or any(
        left >= right for left, right in pairwise(snr_db)
    ):
        raise ValueError(f"SNR support must be finite and strictly increasing for {key}")
    for error, trial in zip(n_errors, n_trials, strict=True):
        if type(error) is not int or type(trial) is not int:
            raise ValueError(f"AWGN counts must be integers for {key}")
        if trial <= 0 or error < 0 or error > trial:
            raise ValueError(f"invalid AWGN counts for {key}")
    return snr_db, n_errors, n_trials


def _parse_curves(
    payload: dict[str, Any], runtime_keys: frozenset[AwgnCurveKey]
) -> tuple[RawAwgnCurve, ...]:
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != 1
        or payload.get("kind") != "py6g-phy-abs-awgn-curves"
        or payload.get("mcs_table") != 2
    ):
        raise ValueError("unsupported AWGN schema or MCS table")
    if payload.get("estimator") != _EXPECTED_ESTIMATOR:
        raise ValueError("unexpected AWGN estimator")
    rows = payload.get("curves")
    if not isinstance(rows, list) or payload.get("curve_count") != len(rows):
        raise ValueError("AWGN curve count mismatch")
    curves = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("curve"), dict):
            raise TypeError("AWGN curve row must contain a curve object")
        key = _parse_key(row.get("key"))
        if key in seen:
            raise ValueError(f"duplicate AWGN curve key: {key}")
        seen.add(key)
        snr_db, n_errors, n_trials = _parse_curve_points(row["curve"], key)
        provenance = row.get("provenance")
        if not isinstance(provenance, dict):
            raise TypeError(f"missing AWGN provenance for {key}")
        curves.append(
            RawAwgnCurve(
                key=key,
                snr_db=snr_db,
                n_errors=n_errors,
                n_trials=n_trials,
                supported=key in runtime_keys,
            )
        )
    missing = runtime_keys - seen
    if missing:
        raise ValueError(f"missing required AWGN curve: {min(missing)} ({len(missing)} missing)")
    return tuple(curves)


def _parse_beta_table(root: Traversable, relative: str) -> BetaTable:
    payload = _read_json(root.joinpath(relative))
    kind = payload.get("kind")
    if payload.get("schema_version") != 1 or kind not in {
        "py6g-phy-abs-beta",
        "phy_abs_uma_scalar_beta_table",
    }:
        raise ValueError(f"unsupported beta schema in {relative}")
    profile = "uma" if kind == "phy_abs_uma_scalar_beta_table" else "tdl_a"
    rows = payload.get("records")
    if not isinstance(rows, list) or len(rows) != 28:
        raise ValueError(f"beta record count mismatch for {relative}")
    records = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError(f"beta record must be an object in {relative}")
        table = _require_int(row.get("mcs_table"), "mcs_table")
        mcs = _require_int(row.get("mcs"), "mcs")
        raw_beta = row.get("beta_linear")
        if isinstance(raw_beta, bool) or not isinstance(raw_beta, (int, float)):
            raise TypeError("beta_linear must be a finite positive number")
        beta = float(raw_beta)
        if table != 2 or not 0 <= mcs <= 27 or mcs in seen:
            raise ValueError(f"invalid or duplicate beta key in {relative}")
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError("beta_linear must be a finite positive number")
        seen.add(mcs)
        records.append(BetaRecord(table, mcs, beta))
    return BetaTable(relative, profile, tuple(records))


def _expected_runtime_keys() -> frozenset[AwgnCurveKey]:
    result = set()
    for n_prb in range(1, 274):
        for layers in (1, 2):
            for mcs, row in enumerate(MCS_TABLE):
                code_rate = row[2] / 1024
                n_info = layers * 142 * n_prb * int(row[1]) * code_rate
                tbs = transport_block_size(n_info, code_rate)
                segmentation = segment_transport_block(tbs, code_rate)
                result.add(
                    AwgnCurveKey(2, mcs, layers, segmentation.base_graph, segmentation.cbs_bits)
                )
    return frozenset(result)


def _load_phy_abstraction_bundle(resource_root: Traversable) -> PhyAbstractionBundle:
    bundle_root = resource_root
    runtime_keys = _expected_runtime_keys()
    canonical = bundle_root.joinpath("awgn_curves.json").read_bytes()
    curves = _parse_curves(json.loads(canonical), runtime_keys)
    runtime_indices = tuple(
        sorted((curve.key, index) for index, curve in enumerate(curves) if curve.supported)
    )

    beta_paths = sorted(
        path.name
        for path in bundle_root.iterdir()
        if path.is_file() and path.name.startswith("beta_") and path.name.endswith(".json")
    )
    beta_tables = tuple(_parse_beta_table(bundle_root, path) for path in beta_paths)
    expected_profiles = {"tdl_a", "uma"}
    if (
        len(beta_tables) != len(expected_profiles)
        or {table.profile for table in beta_tables} != expected_profiles
    ):
        raise ValueError("bundle must contain the TDL-A and UMa beta tables")

    return PhyAbstractionBundle(
        bundle_id=_BUNDLE_ID,
        curves=curves,
        runtime_keys=runtime_keys,
        runtime_curve_indices=runtime_indices,
        beta_tables=beta_tables,
        awgn_file_sha256=_sha256(canonical),
        awgn_canonical_content_sha256=_sha256(canonical),
    )


def _default_resource_root() -> Traversable:
    return files("aerial_sls.phy").joinpath("tables")


@functools.cache
def load_phy_abstraction_bundle() -> PhyAbstractionBundle:
    """Load, validate, and cache the curves and their derived runtime-key index.

    Returns:
        Cached bundle of packaged AWGN measurements, runtime keys and record
        indices, TDL-A and UMa linear beta tables, and computed SHA-256 digests.
        Runtime keys cover MCS Table 2 indices 0-27, ranks 1-2, and 1-273 PRBs
        at 142 data REs per PRB. The same object is returned on subsequent calls.

    Raises:
        OSError: If a packaged JSON resource cannot be read.
        TypeError: If a JSON record has an invalid structure or beta value type.
        ValueError: If JSON cannot be decoded, schemas or metadata are invalid,
            curve keys are duplicated or required keys are absent, measured
            support or counts are invalid, or beta profiles or records are invalid.
    """
    return _load_phy_abstraction_bundle(_default_resource_root())
