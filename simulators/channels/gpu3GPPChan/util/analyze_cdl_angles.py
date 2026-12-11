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

"""Verify CDL angle realization and optional external-pathloss scaling.

The verifier checks the complete angle chain specified by 3GPP TR 38.901:

* Annex A.4 power-weighted circular cluster means;
* Annex A.3 RMS cluster angular spreads;
* Clause 7.7.5.1 equations (7.7-5b)--(7.7-5d), including the Annex A.5
  scale factor; and
* the final 20 per-cluster ray angles after ray coupling and the prescribed
  azimuth wrap / zenith clip operation.

The CDL HDF5 writer stores angle components in ``[AOA, AOD, ZOA, ZOD]`` order
and in degrees. ``NaN`` in a requested-angle dataset means that the matching
control was not supplied, so the tabulated CDL value is expected.

Usage:
    python analyze_cdl_angles.py cdlChan_*.h5 --strict
    python analyze_cdl_angles.py attenuated.h5 --reference-h5 zero_pathloss.h5 --strict
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np


COMPONENTS = ("AOA", "AOD", "ZOA", "ZOD")
AZIMUTH_COMPONENTS = frozenset((0, 1))
# H5 ray-coupling dimension order is [AOD, AOA, ZOD, ZOA].
COUPLING_COMPONENT = np.asarray((1, 0, 3, 2), dtype=np.intp)
MAX_ANGLE_SCALE = 64.0
SCALE_SEARCH_STEPS = 4096
SCALE_BISECTION_ITERATIONS = 32

REQUIRED_DATASETS = frozenset(
    (
        "cdlAngleSchemaVersion",
        "cdlAngleControlsEnabled",
        "cdlModelClusterAnglesDeg",
        "cdlClusterPowersLinear",
        "cdlRayOffsetAnglesDeg",
        "cdlRaySpreadFactorsDeg",
        "cdlRequestedClusterMeansDeg",
        "cdlRequestedClusterSpreadsDeg",
        "cdlScaledClusterAnglesDeg",
        "cdlRayAngleScales",
        "cdlRayAnglesDeg",
    )
)


@dataclass(frozen=True)
class ComponentResult:
    """Verification result for one link and one angle component."""

    link: int
    component: str
    expected_mean_deg: float
    observed_mean_deg: float
    mean_error_deg: float
    expected_spread_deg: float
    observed_spread_deg: float
    spread_error_deg: float
    expected_scale: float
    observed_scale: float
    scale_error: float
    max_cluster_error_deg: float
    max_ray_error_deg: float
    passed: bool


@dataclass(frozen=True)
class PathlossResult:
    """Verification result for one link's external pathloss scaling."""

    link: int
    requested_pathloss_db: float
    expected_gain: float
    max_abs_error: float
    passed: bool


def _wrap_to_180(angle_deg: np.ndarray | float) -> np.ndarray | float:
    """Wrap to (-180, 180], matching the CUDA implementation."""
    wrapped = np.fmod(np.asarray(angle_deg) + 180.0, 360.0)
    wrapped = np.where(wrapped <= 0.0, wrapped + 360.0, wrapped)
    result = wrapped - 180.0
    return float(result) if np.ndim(result) == 0 else result


def _azimuth_error(actual_deg: np.ndarray | float, expected_deg: np.ndarray | float) -> np.ndarray | float:
    return _wrap_to_180(np.asarray(actual_deg) - np.asarray(expected_deg))


def _component_error(
    actual_deg: np.ndarray, expected_deg: np.ndarray, component_index: int
) -> np.ndarray:
    if component_index in AZIMUTH_COMPONENTS:
        return np.asarray(_azimuth_error(actual_deg, expected_deg), dtype=np.float64)
    return np.asarray(actual_deg - expected_deg, dtype=np.float64)


def _weighted_circular_mean(angles_deg: np.ndarray, powers: np.ndarray) -> float:
    weighted_phasor = np.sum(powers * np.exp(1j * np.deg2rad(angles_deg)))
    return float(np.rad2deg(np.angle(weighted_phasor)))


def _cluster_spread(angles_deg: np.ndarray, powers: np.ndarray) -> float:
    """Annex A.3 RMS angular spread for non-LOS CDL profiles A--C."""
    weighted_phasor = np.sum(powers * np.exp(1j * np.deg2rad(angles_deg)))
    resultant_length = abs(weighted_phasor) / np.sum(powers)
    if resultant_length <= np.finfo(np.float64).tiny:
        return math.inf
    return float(np.rad2deg(np.sqrt(-2.0 * np.log(min(1.0, resultant_length)))))


def _spread_at_scale(model_angles_deg: np.ndarray, powers: np.ndarray, scale: float) -> float:
    model_mean = _weighted_circular_mean(model_angles_deg, powers)
    scaled = scale * _wrap_to_180(model_angles_deg - model_mean) + model_mean
    return _cluster_spread(np.asarray(scaled), powers)


def _scale_for_desired_spread(
    model_angles_deg: np.ndarray, powers: np.ndarray, desired_spread_deg: float
) -> float:
    """Reproduce the Annex A.5 minimum-scale search used by the CDL source."""
    if desired_spread_deg < 0.0:
        raise ValueError("Requested cluster angular spread must be non-negative")
    if desired_spread_deg == 0.0:
        return 0.0

    lower_scale = 0.0
    for step_index in range(1, SCALE_SEARCH_STEPS + 1):
        upper_scale = MAX_ANGLE_SCALE * step_index / SCALE_SEARCH_STEPS
        if _spread_at_scale(model_angles_deg, powers, upper_scale) >= desired_spread_deg:
            for _ in range(SCALE_BISECTION_ITERATIONS):
                middle_scale = (lower_scale + upper_scale) * 0.5
                if _spread_at_scale(model_angles_deg, powers, middle_scale) < desired_spread_deg:
                    lower_scale = middle_scale
                else:
                    upper_scale = middle_scale
            return upper_scale
        lower_scale = upper_scale
    raise ValueError(
        f"Requested spread {desired_spread_deg:g} degrees is not reachable with scale <= {MAX_ANGLE_SCALE:g}"
    )


def _require_datasets(h5_file: h5py.File) -> None:
    missing = sorted(name for name in REQUIRED_DATASETS if name not in h5_file)
    if missing:
        raise ValueError(
            "H5 file has no CDL angle-dump schema (missing: " + ", ".join(missing) + ")"
        )
    if int(np.asarray(h5_file["cdlAngleSchemaVersion"])[0]) != 1:
        raise ValueError("Unsupported CDL angle-dump schema version")


def _validate_shapes(
    model_angles: np.ndarray,
    powers: np.ndarray,
    ray_offsets: np.ndarray,
    ray_spreads: np.ndarray,
    requested_means: np.ndarray,
    requested_spreads: np.ndarray,
    scaled_angles: np.ndarray,
    scales: np.ndarray,
    ray_angles: np.ndarray,
) -> tuple[int, int, int]:
    if model_angles.ndim != 2 or model_angles.shape[1] != len(COMPONENTS):
        raise ValueError("cdlModelClusterAnglesDeg must have shape [nTap, 4]")
    n_taps = model_angles.shape[0]
    if powers.shape != (n_taps,):
        raise ValueError("cdlClusterPowersLinear must have shape [nTap]")
    if ray_spreads.shape != (len(COMPONENTS),):
        raise ValueError("cdlRaySpreadFactorsDeg must have shape [4]")
    if scaled_angles.ndim != 3 or scaled_angles.shape[1:] != (n_taps, len(COMPONENTS)):
        raise ValueError("cdlScaledClusterAnglesDeg must have shape [nLink, nTap, 4]")
    n_links = scaled_angles.shape[0]
    expected_link_shape = (n_links, len(COMPONENTS))
    if requested_means.shape != expected_link_shape:
        raise ValueError("cdlRequestedClusterMeansDeg must have shape [nLink, 4]")
    if requested_spreads.shape != expected_link_shape:
        raise ValueError("cdlRequestedClusterSpreadsDeg must have shape [nLink, 4]")
    if scales.shape != expected_link_shape:
        raise ValueError("cdlRayAngleScales must have shape [nLink, 4]")
    n_rays = ray_offsets.size
    if ray_angles.shape != (n_links, n_taps, n_rays, len(COMPONENTS)):
        raise ValueError("cdlRayAnglesDeg must have shape [nLink, nTap, nRay, 4]")
    if n_rays != 20:
        raise ValueError(f"3GPP CDL angle verification requires 20 rays, got {n_rays}")
    if not np.all(np.isfinite(powers)) or np.any(powers <= 0.0):
        raise ValueError("cdlClusterPowersLinear must contain positive finite values")
    return n_links, n_taps, n_rays


def _ray_coupling(h5_file: h5py.File, link: int, n_taps: int, n_rays: int) -> np.ndarray:
    dataset_name = f"rayCouplingRandLink{link}"
    if dataset_name not in h5_file:
        raise ValueError(f"Missing {dataset_name}")
    coupling = np.asarray(h5_file[dataset_name], dtype=np.intp)
    expected_size = n_taps * len(COMPONENTS) * n_rays
    if coupling.size != expected_size:
        raise ValueError(
            f"{dataset_name} has {coupling.size} entries; expected {expected_size}"
        )
    coupling = coupling.reshape(n_taps, len(COMPONENTS), n_rays)
    if np.any(coupling < 0) or np.any(coupling >= n_rays):
        raise ValueError(f"{dataset_name} contains an invalid ray-offset index")
    return coupling


def _max_abs_error(error: np.ndarray) -> float:
    return float(np.max(np.abs(error))) if error.size else 0.0


def analyze_file(
    h5_path: Path, angle_tolerance_deg: float, scale_tolerance: float, links: Iterable[int] | None = None
) -> list[ComponentResult]:
    """Load and check every selected CDL link in an HDF5 dump."""
    with h5py.File(h5_path, "r") as h5_file:
        _require_datasets(h5_file)
        model_angles = np.asarray(h5_file["cdlModelClusterAnglesDeg"], dtype=np.float64)
        powers = np.asarray(h5_file["cdlClusterPowersLinear"], dtype=np.float64)
        ray_offsets = np.asarray(h5_file["cdlRayOffsetAnglesDeg"], dtype=np.float64)
        ray_spreads = np.asarray(h5_file["cdlRaySpreadFactorsDeg"], dtype=np.float64)
        requested_means = np.asarray(h5_file["cdlRequestedClusterMeansDeg"], dtype=np.float64)
        requested_spreads = np.asarray(h5_file["cdlRequestedClusterSpreadsDeg"], dtype=np.float64)
        scaled_angles = np.asarray(h5_file["cdlScaledClusterAnglesDeg"], dtype=np.float64)
        scales = np.asarray(h5_file["cdlRayAngleScales"], dtype=np.float64)
        ray_angles = np.asarray(h5_file["cdlRayAnglesDeg"], dtype=np.float64)
        controls_enabled = bool(np.asarray(h5_file["cdlAngleControlsEnabled"])[0])
        los = False
        if "cdlCfg" in h5_file:
            profile = np.asarray(h5_file["cdlCfg"]["delayProfile"]).ravel()[0]
            if isinstance(profile, (int, np.integer)):
                profile = chr(int(profile))
            elif isinstance(profile, bytes):
                profile = profile.decode("ascii")
            los = profile in ("D", "E")

        n_links, n_taps, n_rays = _validate_shapes(
            model_angles, powers, ray_offsets, ray_spreads, requested_means,
            requested_spreads, scaled_angles, scales, ray_angles,
        )
        selected_links = range(n_links) if links is None else links
        results: list[ComponentResult] = []
        model_means = np.asarray(
            [_weighted_circular_mean(model_angles[:, index], powers)
             for index in range(len(COMPONENTS))]
        )
        model_spreads = np.asarray(
            [_cluster_spread(model_angles[:, index], powers)
             for index in range(len(COMPONENTS))]
        )

        for link in selected_links:
            if link < 0 or link >= n_links:
                raise ValueError(f"Requested link {link} is outside [0, {n_links - 1}]")
            coupling = _ray_coupling(h5_file, link, n_taps, n_rays)
            for component_index, component in enumerate(COMPONENTS):
                model_component = model_angles[:, component_index]
                requested_mean = requested_means[link, component_index]
                requested_spread = requested_spreads[link, component_index]
                expected_mean = (
                    requested_mean if np.isfinite(requested_mean) else model_means[component_index]
                )
                expected_spread = (
                    requested_spread
                    if np.isfinite(requested_spread)
                    else model_spreads[component_index]
                )
                expected_scale = (
                    _scale_for_desired_spread(model_component, powers, requested_spread)
                    if np.isfinite(requested_spread)
                    else 1.0
                )
                observed_scale = scales[link, component_index]
                model_mean = model_means[component_index]
                intermediate = (
                    observed_scale * _wrap_to_180(model_component - model_mean) + model_mean
                )
                intermediate_mean = _weighted_circular_mean(np.asarray(intermediate), powers)
                expected_centers = intermediate - intermediate_mean + expected_mean
                observed_centers = scaled_angles[link, :, component_index]
                observed_mean = _weighted_circular_mean(observed_centers, powers)
                observed_spread = _cluster_spread(observed_centers, powers)

                ray_offset_indices = coupling[:, COUPLING_COMPONENT[component_index], :]
                expected_rays = (
                    observed_centers[:, np.newaxis]
                    + ray_spreads[component_index] * ray_offsets[ray_offset_indices]
                )
                if los:
                    # TR 38.901 D/E have one specular ray at the first center.
                    expected_rays[0, :] = observed_centers[0]
                if controls_enabled:
                    if component_index in AZIMUTH_COMPONENTS:
                        expected_rays = _wrap_to_180(expected_rays)
                    else:
                        expected_rays = np.clip(expected_rays, 0.0, 180.0)
                observed_rays = ray_angles[link, :, :, component_index]

                mean_error = float(_azimuth_error(observed_mean, expected_mean))
                center_error = _max_abs_error(
                    _component_error(observed_centers, np.asarray(expected_centers), component_index)
                )
                ray_error = _max_abs_error(
                    _component_error(observed_rays, np.asarray(expected_rays), component_index)
                )
                spread_error = float(observed_spread - expected_spread)
                scale_error = float(observed_scale - expected_scale)
                passed = (
                    abs(mean_error) <= angle_tolerance_deg
                    and abs(spread_error) <= angle_tolerance_deg
                    and abs(scale_error) <= scale_tolerance
                    and center_error <= angle_tolerance_deg
                    and ray_error <= angle_tolerance_deg
                )
                results.append(
                    ComponentResult(
                        link=link,
                        component=component,
                        expected_mean_deg=float(expected_mean),
                        observed_mean_deg=observed_mean,
                        mean_error_deg=mean_error,
                        expected_spread_deg=float(expected_spread),
                        observed_spread_deg=observed_spread,
                        spread_error_deg=spread_error,
                        expected_scale=expected_scale,
                        observed_scale=float(observed_scale),
                        scale_error=scale_error,
                        max_cluster_error_deg=center_error,
                        max_ray_error_deg=ray_error,
                        passed=passed,
                    )
                )
    return results


def analyze_pathloss(
    h5_path: Path, reference_h5_path: Path, relative_tolerance: float,
    absolute_tolerance: float,
) -> list[PathlossResult]:
    """Compare attenuated CIRs with an otherwise identical zero-pathloss run.

    Args:
        h5_path: Path to an H5 dump generated with external pathloss enabled.
        reference_h5_path: Path to the matching zero-pathloss H5 dump.
        relative_tolerance: Relative tolerance for the complex CIR comparison.
        absolute_tolerance: Absolute tolerance for the complex CIR comparison.

    Returns:
        One pathloss verification result for each channel link.

    Raises:
        OSError: If either H5 file cannot be opened.
        ValueError: If required datasets are missing, malformed, or incompatible.

    Examples:
        results = analyze_pathloss(
            Path("pathloss.h5"), Path("reference.h5"), 1e-5, 1e-6
        )
    """
    with h5py.File(h5_path, "r") as h5_file, h5py.File(reference_h5_path, "r") as reference:
        if "cdlRequestedExternalPathlossDb" not in h5_file:
            raise ValueError("H5 file has no cdlRequestedExternalPathlossDb dataset")
        requested_db = np.asarray(h5_file["cdlRequestedExternalPathlossDb"], dtype=np.float64)
        if requested_db.ndim != 1 or requested_db.size == 0 or not np.all(np.isfinite(requested_db)):
            raise ValueError("cdlRequestedExternalPathlossDb must contain one finite value per link")
        if "timeChan" not in h5_file or "timeChan" not in reference:
            raise ValueError("Both H5 files must contain timeChan")

        time_chan = np.asarray(h5_file["timeChan"]["re"], dtype=np.float64) + 1j * np.asarray(
            h5_file["timeChan"]["im"], dtype=np.float64)
        reference_chan = np.asarray(reference["timeChan"]["re"], dtype=np.float64) + 1j * np.asarray(
            reference["timeChan"]["im"], dtype=np.float64)
        if time_chan.shape != reference_chan.shape or time_chan.size % requested_db.size != 0:
            raise ValueError("Pathloss and reference timeChan datasets have incompatible shapes")

        samples_per_link = time_chan.size // requested_db.size
        results: list[PathlossResult] = []
        for link, pathloss_db in enumerate(requested_db):
            start = link * samples_per_link
            stop = start + samples_per_link
            gain = 10.0 ** (-pathloss_db / 20.0)
            expected = reference_chan[start:stop] * gain
            actual = time_chan[start:stop]
            max_abs_error = _max_abs_error(actual - expected)
            passed = bool(np.allclose(
                actual, expected, rtol=relative_tolerance, atol=absolute_tolerance))
            results.append(PathlossResult(
                link=link,
                requested_pathloss_db=float(pathloss_db),
                expected_gain=float(gain),
                max_abs_error=max_abs_error,
                passed=passed,
            ))
    return results


def _print_results(h5_path: Path, results: list[ComponentResult]) -> None:
    print(f"CDL angle verification: {h5_path}")
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(
            f"{status} link={result.link:3d} {result.component}: "
            f"mean={result.observed_mean_deg:9.5f} (target {result.expected_mean_deg:9.5f}, "
            f"error {result.mean_error_deg:+.3e})  "
            f"AS={result.observed_spread_deg:8.5f} (target {result.expected_spread_deg:8.5f}, "
            f"error {result.spread_error_deg:+.3e})  "
            f"scale={result.observed_scale:.7f} (error {result.scale_error:+.3e})  "
            f"max center/ray error={result.max_cluster_error_deg:.3e}/{result.max_ray_error_deg:.3e} deg"
        )
    passed = sum(result.passed for result in results)
    print(f"Summary: {passed}/{len(results)} link-component checks passed")


def _print_pathloss_results(results: list[PathlossResult]) -> None:
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(
            f"{status} link={result.link:3d} pathloss={result.requested_pathloss_db:6.2f} dB "
            f"gain={result.expected_gain:.7f} max CIR error={result.max_abs_error:.3e}"
        )
    passed = sum(result.passed for result in results)
    print(f"Pathloss summary: {passed}/{len(results)} links passed")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify the saved CDL angles against 3GPP TR 38.901 Clause 7.7.5.1."
    )
    parser.add_argument("h5_file", type=Path, help="CDL HDF5 file written by save_cdl_chan_to_h5_file")
    parser.add_argument(
        "--atol-deg", type=float, default=1e-3,
        help="Absolute tolerance for mean, spread, center, and ray angle checks in degrees (default: 1e-3)",
    )
    parser.add_argument(
        "--scale-atol", type=float, default=1e-4,
        help="Absolute tolerance for Annex A.5 scale factors (default: 1e-4)",
    )
    parser.add_argument(
        "--link", dest="links", action="append", type=int,
        help="Check only this link index; may be supplied more than once",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable results")
    parser.add_argument(
        "--reference-h5", type=Path,
        help="Zero-pathloss H5 run used to verify per-link external pathloss scaling",
    )
    parser.add_argument("--pathloss-rtol", type=float, default=5e-5)
    parser.add_argument("--pathloss-atol", type=float, default=5e-6)
    parser.add_argument(
        "--strict", action="store_true",
        help="Exit with status 1 if any requested check fails",
    )
    args = parser.parse_args()

    if (args.atol_deg <= 0.0 or args.scale_atol <= 0.0
            or args.pathloss_rtol <= 0.0 or args.pathloss_atol <= 0.0):
        parser.error("angle, scale, and pathloss tolerances must be positive")
    h5_path = args.h5_file.resolve()
    if not h5_path.is_file():
        parser.error(f"H5 file not found: {h5_path}")

    try:
        results = analyze_file(h5_path, args.atol_deg, args.scale_atol, args.links)
        pathloss_results = []
        if args.reference_h5 is not None:
            reference_h5_path = args.reference_h5.resolve()
            if not reference_h5_path.is_file():
                parser.error(f"Reference H5 file not found: {reference_h5_path}")
            pathloss_results = analyze_pathloss(
                h5_path, reference_h5_path, args.pathloss_rtol, args.pathloss_atol)
    except (OSError, KeyError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    if args.json:
        payload: object = [asdict(result) for result in results]
        if pathloss_results:
            payload = {
                "angles": payload,
                "pathloss": [asdict(result) for result in pathloss_results],
            }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _print_results(h5_path, results)
        if pathloss_results:
            _print_pathloss_results(pathloss_results)
    passed = all(result.passed for result in results) and all(
        result.passed for result in pathloss_results)
    return 1 if args.strict and not passed else 0


if __name__ == "__main__":
    sys.exit(main())
