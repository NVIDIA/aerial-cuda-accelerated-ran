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

"""Bounded held-out UMa independent-sampling qualification against GPU wheel.

Run inside an Aerial environment with optional gpu3gppchan/CuPy installed:
python tools/qualify_uma.py --drops 4096 --output result.json \
  --source-revision SOURCE_COMMIT --wheel-sha256 WHEEL_SHA256

Every reference drop constructs a new seeded model: neither repeated UTs at
one point nor reset() supplies independent geometry/penetration draws. The
normal-sized reference CRN domain is set by its 500 m ISD. Source revision and
wheel artifact hash are explicit provenance inputs, never inferred from the
package version. No deployment identifiers are written to the report.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import stats

from aerial_lls.channel.uma.config import UmaConfig
from aerial_lls.channel.uma.reference import realization_from_reference
from aerial_lls.channel.uma.sampling import sample_uma
from aerial_lls.channel.uma.state import UmaRealization
from aerial_lls.channel.uma.synthesis import uma_cir
from aerial_lls.channel.uma.wheel import _reference_model

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
QualificationResult = dict[str, Any]


class QualificationPolicy(TypedDict):
    familywise_alpha: float
    receive_power_fraction_absolute_error_max: float
    pathloss_decimal_quantization: int
    retained_cluster_power_decimal_quantization: int
    diagnostic_only_features: list[str]
    delay_comparison_transform: str
    standardized_mean_absolute_max: float
    standard_deviation_relative_error_max: float
    lsp_correlation_absolute_error_max: float
    cdf_distance_confidence_upper_max: float
    spatial_correlation_absolute_error_max: float
    temporal_correlation_absolute_error_max: float
    constant_absolute_tolerances: dict[str, float]


# Declared before held-out evaluation. Moment and correlation caps come from
# the approved plan. CDF .15 is a conservative confidence-UPPER effect cap;
# the observed KS statistic and familywise p-value are also reported.
POLICY: QualificationPolicy = {
    "familywise_alpha": 0.01,
    "receive_power_fraction_absolute_error_max": 0.08,
    "pathloss_decimal_quantization": 4,
    "retained_cluster_power_decimal_quantization": 6,
    "diagnostic_only_features": [
        "mean_cluster_delay_ns",
        "power_weighted_delay_ns",
        "raw_retained_cluster_power",
        "raw_pathloss_db",
    ],
    "delay_comparison_transform": "log10(max(delay_ns,1e-12)); 1e-12 ns zero-delay floor",
    "standardized_mean_absolute_max": 0.1,
    "standard_deviation_relative_error_max": 0.1,
    "lsp_correlation_absolute_error_max": 0.08,
    "cdf_distance_confidence_upper_max": 0.15,
    "spatial_correlation_absolute_error_max": 0.08,
    "temporal_correlation_absolute_error_max": 0.08,
    "constant_absolute_tolerances": {
        "pathloss_db": 2e-4,
        "h_e_m": 1e-6,
        "indoor_distance_m": 1e-5,
    },
}
CONDITIONS = {
    "los": (True, True),
    "nlos": (True, False),
    "o2i": (False, False),
    "mixed": (True, None),
}
FEATURE_NAMES = frozenset(
    (
        "SF_db",
        "log10_DS_ns",
        "log10_ASD_deg",
        "log10_ASA_deg",
        "log10_ZSD_deg",
        "log10_ZSA_deg",
        "pathloss_db",
        "raw_pathloss_db",
        "LOS_indicator",
        "K_db",
        "h_e_m",
        "indoor_distance_m",
        "cluster_count",
        "mean_cluster_delay_ns",
        "power_weighted_delay_ns",
        "log10_mean_cluster_delay_ns",
        "log10_power_weighted_delay_ns",
        "maximum_cluster_power",
        "retained_cluster_power",
        "raw_retained_cluster_power",
        "cluster_power_concentration",
        "mean_ray_XPR_db",
        "std_ray_XPR_db",
        "mean_ray_phase_rad",
        "mean_squared_ray_phase",
        "channel_power",
        "channel_power_db",
    )
)

TIMES = torch.tensor([0.0, 0.0005, 0.001], dtype=torch.float64)


# Pinned reference: max(128*256/1024, other one-link workloads)*1024.
REFERENCE_STATE_BUDGET = 32768
REFERENCE_SNAPSHOTS = 1


def reference_seed_for_drop(
    index: int,
    *,
    state_budget: int = REFERENCE_STATE_BUDGET,
    n_snapshot_per_slot: int = REFERENCE_SNAPSHOTS,
    block_offset: int = 10,
) -> int:
    """Reserve disjoint initializer seeds for every reference model instance.

    The pinned wheel initializes thread t with uint32(base_seed+1000*t).
    Consecutive model seeds collide at drop lag 1000. Our blocks reserve all
    32768 thread seeds per drop, while distinct residues modulo 1000 separate
    the other drops. This is specific to one link and one snapshot.
    """
    if state_budget != REFERENCE_STATE_BUDGET or n_snapshot_per_slot != 1:
        raise ValueError(
            "pinned reference state budget requires one snapshot and 32768 states"
        )
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("drop index must be a nonnegative integer")
    if not isinstance(block_offset, int) or block_offset < 0:
        raise ValueError("block offset must be a nonnegative integer")
    seed = (block_offset + index // 1000) * state_budget * 1000 + index % 1000
    if seed + (state_budget - 1) * 1000 > 2**32 - 1:
        raise ValueError("reference state initializer seed would wrap uint32")
    return seed


def rng_independence_audit(
    results: Sequence[QualificationResult],
) -> list[dict[str, Any]]:
    audit = []
    for result in results:
        for backend in ("native", "reference"):
            for feature in ("SF_db", "log10_ASA_deg"):
                values = np.array([row[feature] for row in result["data"][backend]])
                if len(values) <= 1000:
                    continue
                audit.append(
                    {
                        "condition": result["condition"],
                        "backend": backend,
                        "feature": feature,
                        "lag": 1000,
                        "correlation": float(
                            np.corrcoef(values[:-1000], values[1000:])[0, 1]
                        ),
                    }
                )
    return audit


def features(
    realization: UmaRealization,
) -> tuple[dict[str, float], ComplexArray, ComplexArray, FloatArray]:
    """Per-drop LSP/cluster moments and gain-removed physical CIR diagnostics."""
    link, c = realization.link, realization.clusters
    p = c.powers.detach().cpu().numpy()
    delay_ns = c.delays.detach().cpu().numpy() * 1e9
    xpr = 10 * torch.log10(c.xpr)
    phase = c.randomPhases
    values = {
        "SF_db": link.SF,
        "log10_DS_ns": math.log10(link.DS),
        "log10_ASD_deg": math.log10(link.ASD),
        "log10_ASA_deg": math.log10(link.ASA),
        "log10_ZSD_deg": math.log10(link.ZSD),
        "log10_ZSA_deg": math.log10(link.ZSA),
        "pathloss_db": round(link.pathloss, 4),
        "raw_pathloss_db": link.pathloss,
        "LOS_indicator": float(link.losInd),
        "K_db": link.K,
        "h_e_m": link.h_e,
        "indoor_distance_m": link.d2d_in,
        "cluster_count": c.nCluster,
        "mean_cluster_delay_ns": float(delay_ns.mean()),
        "power_weighted_delay_ns": float(np.dot(p, delay_ns) / p.sum()),
        "log10_mean_cluster_delay_ns": math.log10(max(float(delay_ns.mean()), 1e-12)),
        "log10_power_weighted_delay_ns": math.log10(
            max(float(np.dot(p, delay_ns) / p.sum()), 1e-12)
        ),
        "maximum_cluster_power": float(p.max()),
        "retained_cluster_power": round(float(p.sum()), 6),
        "raw_retained_cluster_power": float(p.sum()),
        "cluster_power_concentration": float(np.dot(p, p) / p.sum() ** 2),
        "mean_ray_XPR_db": float(xpr.mean()),
        "std_ray_XPR_db": float(xpr.std(unbiased=False)),
        "mean_ray_phase_rad": float(phase.mean()),
        "mean_squared_ray_phase": float(phase.square().mean()),
    }
    cir = uma_cir(realization, times_seconds=TIMES, remove_large_scale_gain=True)
    h = cir.coefficients.detach().cpu().numpy()
    # Combine transmit port and delay coordinates for physical receive covariance.
    a = h[..., 0].reshape(h.shape[0], -1)
    covariance = a @ a.conj().T
    temporal = np.array(
        [np.sum(h[..., j] * h[..., 0].conj()) for j in range(h.shape[-1])]
    )
    energies = np.sum(np.abs(h) ** 2, axis=(0, 1, 2))
    values["channel_power"] = float(energies[0] / (h.shape[0] * h.shape[1]))
    values["channel_power_db"] = 10 * math.log10(values["channel_power"])
    return values, covariance, temporal, energies


def collect(
    condition: str,
    drops: int,
    progress_path: Path,
    *,
    native_seed_start: int = 500000,
    reference_seed_start: int = 0,
    reference_seed_block_offset: int = 10,
    device_id: int = 0,
) -> QualificationResult:
    import cupy as cp

    torch.set_num_threads(1)

    outdoor, los = CONDITIONS[condition]
    config = UmaConfig(outdoor=outdoor, los=los, velocity_mps=(3 / 3.6, 0.0, 0.0))
    data = {"native": [], "reference": []}
    covariances = {"native": [], "reference": []}
    temporal = {"native": [], "reference": []}
    energies = {"native": [], "reference": []}
    started = time.perf_counter()
    version = None
    with cp.cuda.Device(device_id):
        for index in range(drops):
            native = sample_uma(config, seed=native_seed_start + index)
            model, version = _reference_model(
                config,
                reference_seed_for_drop(
                    reference_seed_start + index,
                    block_offset=reference_seed_block_offset,
                ),
            )
            model.run(
                ref_time=0.0,
                continuous_fading=1,
                active_cell=[0],
                active_ut=[[0]],
                ut_new_velocity=np.array([config.velocity_mps], dtype=np.float32),
            )
            model._stream.synchronize()
            reference = realization_from_reference(
                config,
                model.get_link_params_host()[0],
                model.get_cluster_params_host()[0],
            )
            for backend, realization in (("native", native), ("reference", reference)):
                values, cov, corr, energy = features(realization)
                data[backend].append(values)
                covariances[backend].append(cov)
                temporal[backend].append(corr)
                energies[backend].append(energy)
            del model
            if (index + 1) % 128 == 0 or index + 1 == drops:
                status = {
                    "condition": condition,
                    "drops": index + 1,
                    "requested_drops": drops,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                progress_path.write_text(json.dumps(status), encoding="utf-8")
                print(json.dumps(status), flush=True)
    return {
        "condition": condition,
        "config": asdict(config),
        "version": version,
        "elapsed_seconds": time.perf_counter() - started,
        "native_seed_start": native_seed_start,
        "reference_seed_start": reference_seed_start,
        "reference_seed_protocol": {
            "name": "disjoint-initializer-blocks",
            "block_offset": reference_seed_block_offset,
            "state_budget": REFERENCE_STATE_BUDGET,
            "n_snapshot_per_slot": REFERENCE_SNAPSHOTS,
        },
        "data": data,
        "covariances": covariances,
        "temporal": temporal,
        "energies": energies,
    }


def _holm(p_values: Sequence[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.0] * len(p_values)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = min(1.0, max(previous, (len(order) - rank) * p_values[index]))
        adjusted[index] = previous
    return adjusted


def _standard_deviation_ratio_interval(
    a: FloatArray, b: FloatArray, critical: float
) -> list[float] | None:
    std_a, std_b = float(a.std(ddof=1)), float(b.std(ddof=1))
    if min(std_a, std_b) == 0:
        return None
    # Delta method for log(sigma_A/sigma_B) using empirical fourth moments.
    # The Gaussian-only standard error would understate heavy-tail uncertainty.
    kurt_a = float(stats.kurtosis(a, fisher=False, bias=False))
    kurt_b = float(stats.kurtosis(b, fisher=False, bias=False))
    se = math.sqrt(
        max(0.0, kurt_a - 1) / (4 * len(a)) + max(0.0, kurt_b - 1) / (4 * len(b))
    )
    ratio = std_a / std_b
    return [ratio * math.exp(-critical * se), ratio * math.exp(critical * se)]


def _finite_correlation(values: FloatArray) -> FloatArray:
    centered = values - values.mean(axis=0)
    cross = centered.T @ centered
    norm = np.sqrt(np.diag(cross))
    denominator = norm[:, None] * norm[None, :]
    return np.divide(
        cross, denominator, out=np.zeros_like(cross), where=denominator > 0
    )


def evaluate(collected: Sequence[QualificationResult]) -> dict[str, Any]:
    """Familywise tests plus effect sizes and finite-sample uncertainty."""
    comparisons = []
    for result in collected:
        names = list(result["data"]["native"][0])
        for name in names:
            a = np.array([x[name] for x in result["data"]["native"]])
            b = np.array([x[name] for x in result["data"]["reference"]])
            comparisons.append((result["condition"], name, a, b))
    family = len(comparisons)
    alpha = POLICY["familywise_alpha"]
    critical = float(stats.norm.ppf(1 - alpha / (2 * family)))
    p_values = []
    rows = []
    for condition, name, a, b in comparisons:
        mean_a, mean_b = float(a.mean()), float(b.mean())
        std_a, std_b = float(a.std(ddof=1)), float(b.std(ddof=1))
        tolerance = POLICY["constant_absolute_tolerances"].get(name, 1e-12)
        constant = max(float(np.ptp(a)), float(np.ptp(b))) <= tolerance
        row: dict[str, Any] = {
            "condition": condition,
            "feature": name,
            "count_native": len(a),
            "count_reference": len(b),
            "native_mean": mean_a,
            "reference_mean": mean_b,
            "native_std": std_a,
            "reference_std": std_b,
        }
        if constant:
            row.update(
                {
                    "constant": True,
                    "absolute_difference": abs(mean_a - mean_b),
                    "absolute_tolerance": tolerance,
                    "effect_sizes_pass": abs(mean_a - mean_b) <= tolerance,
                    "ks_p_value": 1.0,
                    "ks_distance": 0.0,
                    "cdf_distance_confidence_upper": 0.0,
                }
            )
        else:
            pooled = math.sqrt((std_a**2 + std_b**2) / 2)
            standardized = (mean_a - mean_b) / pooled
            std_relative = (std_a - std_b) / std_b if std_b > 0 else None
            ratio_interval = _standard_deviation_ratio_interval(a, b, critical)
            mean_se = math.sqrt(std_a**2 / len(a) + std_b**2 / len(b)) / pooled
            ks = stats.ks_2samp(a, b, method="asymp")
            # Union bound on each empirical CDF's DKW error, simultaneous over
            # the entire family and both backends. Valid without normality.
            epsilon = math.sqrt(
                math.log(4 * family / alpha) / (2 * len(a))
            ) + math.sqrt(math.log(4 * family / alpha) / (2 * len(b)))
            upper = min(1.0, float(ks.statistic) + epsilon)
            effects_pass = (
                abs(standardized) <= POLICY["standardized_mean_absolute_max"]
                and std_relative is not None
                and abs(std_relative) <= POLICY["standard_deviation_relative_error_max"]
                and upper <= POLICY["cdf_distance_confidence_upper_max"]
            )
            row.update(
                {
                    "constant": False,
                    "standardized_mean_difference": standardized,
                    "standardized_mean_simultaneous_interval": [
                        standardized - critical * mean_se,
                        standardized + critical * mean_se,
                    ],
                    "standard_deviation_relative_error": std_relative,
                    "standard_deviation_ratio_approx_interval": ratio_interval,
                    "variance_degenerate_in_one_population": (std_a == 0)
                    != (std_b == 0),
                    "ks_distance": float(ks.statistic),
                    "ks_p_value": float(ks.pvalue),
                    "cdf_distance_confidence_upper": upper,
                    "effect_sizes_pass": effects_pass,
                }
            )
        rows.append(row)
        p_values.append(row["ks_p_value"])
    adjusted = _holm(p_values)
    for row, p in zip(rows, adjusted):
        row["ks_holm_adjusted_p_value"] = p
        row["distribution_rejected"] = p < alpha
        row["qualification_metric"] = (
            row["feature"] not in POLICY["diagnostic_only_features"]
        )
        row["passed"] = not row["qualification_metric"] or (
            row["effect_sizes_pass"] and not row["distribution_rejected"]
        )
    joint = []
    for result in collected:
        condition = result["condition"]
        lsp_names = [
            name
            for name in result["data"]["native"][0]
            if name
            in (
                "log10_DS_ns",
                "log10_ASD_deg",
                "log10_ASA_deg",
                "log10_ZSD_deg",
                "log10_ZSA_deg",
                "SF_db",
                "K_db",
            )
        ]
        a, b = [
            np.array([[r[n] for n in lsp_names] for r in result["data"][backend]])
            for backend in ("native", "reference")
        ]
        active = (a.std(axis=0) > 0) | (b.std(axis=0) > 0)
        lsp_names = [n for n, keep in zip(lsp_names, active) if keep]
        a, b = a[:, active], b[:, active]
        corr_a, corr_b = _finite_correlation(a), _finite_correlation(b)
        normalized_cov = {}
        normalized_time = {}
        power_fractions = {}
        for backend in ("native", "reference"):
            cov = np.mean(result["covariances"][backend], axis=0)
            port_power = np.diag(cov).real
            power_fractions[backend] = port_power / port_power.sum()
            d = np.sqrt(port_power)
            denominator = d[:, None] * d[None, :]
            normalized_cov[backend] = np.divide(
                cov, denominator, out=np.zeros_like(cov), where=denominator > 0
            )
            energy = np.mean(result["energies"][backend], axis=0)
            normalized_time[backend] = np.mean(
                result["temporal"][backend], axis=0
            ) / np.sqrt(energy * energy[0])
        spatial = float(
            np.max(np.abs(normalized_cov["native"] - normalized_cov["reference"]))
        )
        temporal = float(
            np.max(np.abs(normalized_time["native"] - normalized_time["reference"]))
        )
        corr_gap = float(np.max(np.abs(corr_a - corr_b))) if corr_a.size else 0.0
        fraction_gap = float(
            np.max(np.abs(power_fractions["native"] - power_fractions["reference"]))
        )
        count = len(a)
        fisher_uncertainty = critical * math.sqrt(2 / (count - 3))
        joint.append(
            {
                "condition": condition,
                "lsp_names": lsp_names,
                "native_receive_power_fractions": power_fractions["native"].tolist(),
                "reference_receive_power_fractions": power_fractions[
                    "reference"
                ].tolist(),
                "receive_power_fraction_max_absolute_difference": fraction_gap,
                "native_lsp_correlation": corr_a.tolist(),
                "reference_lsp_correlation": corr_b.tolist(),
                "lsp_correlation_max_absolute_difference": corr_gap,
                "fisher_z_difference_simultaneous_half_width": fisher_uncertainty,
                "native_receive_correlation_real": normalized_cov[
                    "native"
                ].real.tolist(),
                "native_receive_correlation_imag": normalized_cov[
                    "native"
                ].imag.tolist(),
                "reference_receive_correlation_real": normalized_cov[
                    "reference"
                ].real.tolist(),
                "reference_receive_correlation_imag": normalized_cov[
                    "reference"
                ].imag.tolist(),
                "spatial_correlation_max_absolute_difference": spatial,
                "native_temporal_correlation_real": normalized_time[
                    "native"
                ].real.tolist(),
                "native_temporal_correlation_imag": normalized_time[
                    "native"
                ].imag.tolist(),
                "reference_temporal_correlation_real": normalized_time[
                    "reference"
                ].real.tolist(),
                "reference_temporal_correlation_imag": normalized_time[
                    "reference"
                ].imag.tolist(),
                "temporal_correlation_max_absolute_difference": temporal,
                "passed": corr_gap <= 0.08
                and spatial <= 0.08
                and temporal <= 0.08
                and fraction_gap <= POLICY["receive_power_fraction_absolute_error_max"],
            }
        )
    return {
        "feature_family_size": family,
        "features": rows,
        "joint_statistics": joint,
        "passed": all(row["passed"] for row in rows)
        and all(row["passed"] for row in joint),
    }


def save_raw_result(result: QualificationResult, path: str | Path) -> None:
    """Save a raw population as a compressed NumPy archive without overwriting.

    The ``.npz`` contains scalar JSON ``metadata`` for all non-array fields and
    ``feature_names`` of shape ``(features,)``. For each ``native``/``reference``
    backend, ``<backend>_features`` has shape ``(drops, features)``,
    ``<backend>_covariances`` has shape ``(drops, rx_ports, rx_ports)``, and
    ``<backend>_temporal`` and ``<backend>_energies`` have shape
    ``(drops, len(TIMES))``. Feature columns follow ``feature_names`` order.
    The destination is opened exclusively with ``Path(path).open("xb")``.

    Args:
        result: Collected population with metadata and both backends' arrays.
        path: Destination archive path; must not already exist.

    Raises:
        FileExistsError: If the destination already exists.
    """
    names = list(result["data"]["native"][0])
    arrays: dict[str, Any] = {
        "metadata": np.array(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k not in ("data", "covariances", "temporal", "energies")
                }
            )
        ),
        "feature_names": np.array(names),
    }
    for backend in ("native", "reference"):
        arrays[backend + "_features"] = np.array(
            [[row[n] for n in names] for row in result["data"][backend]]
        )
        for name in ("covariances", "temporal", "energies"):
            arrays[backend + "_" + name] = np.asarray(result[name][backend])
    with Path(path).open("xb") as output:
        np.savez_compressed(output, **arrays)


def load_raw_result(path: str | Path) -> QualificationResult:
    """Restore a raw population from a ``save_raw_result`` NumPy archive.

    Reads scalar JSON ``metadata`` and ``feature_names`` of shape ``(features,)``.
    For each ``native``/``reference`` backend, the ``.npz`` supplies
    ``<backend>_features`` of shape ``(drops, features)``,
    ``<backend>_covariances`` of shape ``(drops, rx_ports, rx_ports)``, and
    ``<backend>_temporal``/``<backend>_energies`` of shape
    ``(drops, len(TIMES))``. Loading disables pickle.

    Args:
        path: Existing raw population archive to read.

    Returns:
        Metadata augmented with per-drop feature dictionaries under ``data``
        and copied backend arrays under ``covariances``, ``temporal``, and
        ``energies``. Population validation is left to ``validate_raw_results``.
    """
    with np.load(path, allow_pickle=False) as saved:
        result = json.loads(saved["metadata"].item())
        names = saved["feature_names"].tolist()
        result["data"] = {
            backend: [dict(zip(names, row)) for row in saved[backend + "_features"]]
            for backend in ("native", "reference")
        }
        for name in ("covariances", "temporal", "energies"):
            result[name] = {
                backend: saved[backend + "_" + name].copy()
                for backend in ("native", "reference")
            }
    return result


def validate_raw_results(
    results: Sequence[QualificationResult],
    *,
    conditions: Sequence[str],
    drops: int,
    source_revision: str,
    wheel_sha256: str,
    native_seed_start: int,
    reference_seed_start: int,
    reference_seed_protocol: dict[str, str | int],
) -> None:
    """Require a complete, uniquely identified population family before reuse."""
    actual: list[Any] = [result.get("condition") for result in results]
    expected = list(conditions)
    if (
        len(expected) != len(set(expected))
        or len(actual) != len(set(actual))
        or sorted(actual) != sorted(expected)
    ):
        raise ValueError(
            "raw inputs must contain every requested condition exactly once"
        )
    if (
        reference_seed_protocol.get("name") != "disjoint-initializer-blocks"
        or reference_seed_protocol.get("state_budget") != REFERENCE_STATE_BUDGET
        or reference_seed_protocol.get("n_snapshot_per_slot") != REFERENCE_SNAPSHOTS
    ):
        raise ValueError(
            "reference RNG protocol does not match the pinned state budget"
        )
    for result in results:
        if (
            result.get("source_revision") != source_revision
            or result.get("wheel_sha256") != wheel_sha256
            or result.get("native_seed_start") != native_seed_start
            or result.get("reference_seed_start") != reference_seed_start
            or result.get("reference_seed_protocol") != reference_seed_protocol
        ):
            raise ValueError(
                "raw population provenance or RNG protocol disagrees with requested inputs"
            )
        for backend in ("native", "reference"):
            if len(result["data"][backend]) != drops:
                raise ValueError(
                    f"{backend} feature population count must equal requested drops"
                )
            if any(set(row) != FEATURE_NAMES for row in result["data"][backend]):
                raise ValueError(
                    f"{backend} feature schema must contain exactly the qualification features"
                )
            covariance = np.asarray(result["covariances"][backend])
            if (
                covariance.ndim != 3
                or covariance.shape[0] != drops
                or covariance.shape[1] != covariance.shape[2]
            ):
                raise ValueError(
                    f"{backend} covariance shape/count must match requested drops"
                )
            for name in ("temporal", "energies"):
                if np.asarray(result[name][backend]).shape != (drops, len(TIMES)):
                    raise ValueError(
                        f"{backend} {name} shape/count must match requested drops and times"
                    )


def main(argv: Sequence[str] | None = None) -> int:
    """Collect or reuse raw UMa populations and write a qualification report.

    Args:
        argv: CLI arguments excluding the program name. Defaults to process
            arguments when ``None``.

    Returns:
        CLI exit status: 0 if all qualification checks pass, or 1 if any fail.

    Raises:
        SystemExit: If argument parsing or CLI input validation fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drops", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reuse-raw", type=Path, nargs="+")
    parser.add_argument("--device-ids", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--seed-set", choices=("development", "heldout"), default="heldout"
    )
    parser.add_argument(
        "--conditions", nargs="+", choices=tuple(CONDITIONS), default=list(CONDITIONS)
    )
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--wheel-sha256", required=True)
    args = parser.parse_args(argv)
    if len(args.conditions) != len(set(args.conditions)):
        parser.error("conditions must be unique")
    if args.drops < 4 or args.workers < 1:
        parser.error("drops must be >=4 and workers >=1")
    if args.output.exists():
        parser.error("output already exists; choose a fresh report path")
    if not args.reuse_raw:
        for condition in args.conditions:
            for suffix in ("raw.npz", "progress.json"):
                artifact = args.output.with_suffix("." + condition + "." + suffix)
                if artifact.exists():
                    parser.error(
                        f"collection artifact already exists: {artifact}; "
                        "choose a fresh report stem or reuse saved raw inputs"
                    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    started = time.perf_counter()
    results = []
    native_seed_start, reference_seed_start = (
        (0, 0) if args.seed_set == "development" else (500000, 0)
    )
    reference_seed_block_offset = 2 if args.seed_set == "development" else 10
    if args.seed_set == "development" and args.drops > 8000:
        parser.error("development seed blocks allow at most 8000 drops")
    # Validate the complete initializer range before any GPU work.
    reference_seed_for_drop(args.drops - 1, block_offset=reference_seed_block_offset)
    protocol = {
        "name": "disjoint-initializer-blocks",
        "block_offset": reference_seed_block_offset,
        "state_budget": REFERENCE_STATE_BUDGET,
        "n_snapshot_per_slot": REFERENCE_SNAPSHOTS,
    }
    if args.reuse_raw:
        results = [load_raw_result(path) for path in args.reuse_raw]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            pending = {
                pool.submit(
                    collect,
                    name,
                    args.drops,
                    args.output.with_suffix("." + name + ".progress.json"),
                    native_seed_start=native_seed_start,
                    reference_seed_start=reference_seed_start,
                    reference_seed_block_offset=reference_seed_block_offset,
                    device_id=args.device_ids[
                        list(CONDITIONS).index(name) % len(args.device_ids)
                    ],
                ): name
                for name in args.conditions
            }
            for future in as_completed(pending):
                result = future.result()
                result.update(
                    source_revision=args.source_revision, wheel_sha256=args.wheel_sha256
                )
                save_raw_result(
                    result,
                    args.output.with_suffix("." + result["condition"] + ".raw.npz"),
                )
                results.append(result)
    try:
        validate_raw_results(
            results,
            conditions=args.conditions,
            drops=args.drops,
            source_revision=args.source_revision,
            wheel_sha256=args.wheel_sha256,
            native_seed_start=native_seed_start,
            reference_seed_start=reference_seed_start,
            reference_seed_protocol=protocol,
        )
    except ValueError as error:
        parser.error(str(error))
    summary = evaluate(results)
    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "independent_sampling_qualification",
        "policy": POLICY,
        "seeds": {
            "native_start": native_seed_start,
            "reference_drop_index_start": reference_seed_start,
            "reference_protocol": protocol,
            "reference_seed_formula": "(block_offset+i//1000)*32768*1000+i%1000",
            "set": args.seed_set,
            "count_per_condition": args.drops,
            "policy": "one reference constructor per disjoint initializer block; owned Torch generator per native seed; same namespaces across conditions",
        },
        "reference": {
            "source_revision": args.source_revision,
            "wheel_sha256": args.wheel_sha256,
            "package_version": results[0]["version"],
            "backend": "GPU",
            "lsp_domain": "single site; ISD 500 m; finite normalized spatial CRN grid",
        },
        "native": {
            "torch_version": torch.__version__,
            "sampling_device": "cpu",
            "dtype": "float64",
        },
        "synthesis": {
            "times_seconds": TIMES.tolist(),
            "domain": "sample-quantized CIR; common large-scale gain removed; directional physical arrays retained",
        },
        "conditions": [
            {
                "name": r["condition"],
                "config": r["config"],
                "elapsed_seconds": r["elapsed_seconds"],
            }
            for r in results
        ],
        "elapsed_seconds": time.perf_counter() - started,
        **summary,
        "rng_independence_audit": rng_independence_audit(results),
        "prior_protocol_audit": {
            "consecutive_reference_seeds_invalid_for_independence": True,
            "cause": "curand_init(baseSeed+tid*1000,0,0) reuses starting RNG states between drops separated by1000 seeds",
            "consecutive_seed_reports": "preserved as audit only; KS p-values and confidence bounds do not establish independent statistical parity",
        },
        "limitations": [
            "No spatial-consistency or moving-geometry qualification; fixed-link Doppler only.",
            "Native population Gaussian LSPs are compared with reference finite-domain RMS-normalized spatial grids.",
            "Reference CPU sampler differs in LOS pruning order and is not the sampling oracle.",
            "Mean and variance intervals use asymptotic empirical moment estimates; SD-ratio intervals use fourth moments. CDF bounds use distribution-free DKW.",
            "Mixed LOS probability is qualified at one fixed geometry. Mixed geometry/topology, indoor/outdoor topology ratios and spatial consistency are not qualified.",
            "Correlation and channel covariance checks report effect sizes; no inference of equivalence from non-rejection alone.",
        ],
    }
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    failures = [
        r["condition"] + ":" + r["feature"]
        for r in report["features"]
        if not r["passed"]
    ]
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "failed_features": failures,
                "elapsed_seconds": report["elapsed_seconds"],
            }
        ),
        flush=True,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
