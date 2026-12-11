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

"""Run and verify a deterministic GPU wrap-around trajectory experiment.

The default experiment uses the built-in UMi ring-1 layout (7 sites, 21
sectors) with 210 UEs for 10,000 30-kHz TTIs.  Every UE has a seeded-random
heading, and the plan covers every outer physical site-service-hexagon edge
at least once.  Each UE crosses one edge exactly once.  The native coordinate
is always in the original cluster's union of seven site service hexagons.
Locations are not supplied to ``run()`` after construction: doing so would
select the intentional external-teleport path rather than continuous mobility.

The script records native canonical UE locations at every TTI, independently
reproduces the original-cluster service-map canonicalization, verifies every
site--UE d2d/d3d and UMi LOS path-loss value at sampled TTIs, verifies
cluster/ray reuse in per-TTI-LSP mode 1, and writes plots and machine-readable
artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

import gpu3gppchan as chan


ISD_M: Final[np.float32] = np.float32(200.0)
UE_HEIGHT_M: Final[np.float32] = np.float32(1.5)
BS_HEIGHT_M: Final[np.float32] = np.float32(10.0)
UMI_EFFECTIVE_ENVIRONMENT_HEIGHT_M: Final[np.float32] = np.float32(1.0)
CENTER_FREQUENCY_GHZ: Final[np.float32] = np.float32(3.0)
TTI_DURATION_S: Final[np.float32] = np.float32(0.0005)
N_SITES: Final[int] = 7
N_SECTORS_PER_SITE: Final[int] = 3
N_CELLS: Final[int] = N_SITES * N_SECTORS_PER_SITE
MIN_EXPECTED_CLEARANCE_M: Final[float] = 25.0
LOCATION_TOLERANCE_M: Final[float] = 2.0e-3
DISTANCE_TOLERANCE_M: Final[float] = 2.0e-2
PATHLOSS_TOLERANCE_DB: Final[float] = 5.0e-2
SERVICE_HEX_CIRCUMRADIUS_M: Final[np.float32] = ISD_M / np.float32(math.sqrt(3.0))


def lattice_vectors() -> tuple[np.ndarray, np.ndarray]:
    """Return the ring-1 A/B lattice vectors used by the native model."""
    half_sqrt3 = np.float32(0.8660254037844386)
    vector_a = np.array([ISD_M * half_sqrt3, ISD_M * np.float32(2.5)], dtype=np.float32)
    vector_b = np.array([ISD_M * np.float32(math.sqrt(3.0)), -ISD_M * np.float32(2.0)],
                        dtype=np.float32)
    return vector_a, vector_b


def built_in_site_locations() -> np.ndarray:
    """Return built-in UMi ring-1 site centers in native float precision."""
    sites = np.zeros((N_SITES, 2), dtype=np.float32)
    for site_id in range(1, N_SITES):
        # ``sls_chan_topology.cu`` stores this angle as float before calling
        # ``cos``/``sin``.  Preserve that float rounding so edge-membership
        # decisions agree even for a randomly angled path within micrometres
        # of a service boundary.
        angle = np.float32((site_id - 1) * math.pi / 3.0 + math.pi / 6.0)
        sites[site_id] = (
            np.float32(np.cos(angle) * ISD_M),
            np.float32(np.sin(angle) * ISD_M),
        )
    return sites


def round_half_away_from_zero(values: np.ndarray) -> np.ndarray:
    """Match C++ ``std::lround`` for finite float lattice coordinates."""
    return np.where(values >= 0.0, np.floor(values + 0.5), np.ceil(values - 0.5)).astype(
        np.int32
    )


def is_within_original_cluster_service_map(
    locations: np.ndarray,
    site_locations: np.ndarray | None = None,
) -> np.ndarray:
    """Return whether each point belongs to one original-cluster site hexagon.

    A built-in site service hexagon has circumradius ``ISD / sqrt(3)`` and
    vertices at 0, 60, ..., 300 degrees.  This is the original cluster area
    used for mobile locations in the ITU-R / MathWorks toroidal model; it is
    deliberately not the Wigner--Seitz hexagon of the A/B translation lattice.
    """
    points = np.asarray(locations, dtype=np.float32)
    if points.shape[-1] != 2:
        raise ValueError("locations must have a final XY dimension of length two")
    sites = built_in_site_locations() if site_locations is None else np.asarray(site_locations, dtype=np.float32)
    if sites.ndim != 2 or sites.shape[1] != 2:
        raise ValueError("site_locations must have shape (n_site, 2)")

    # Keep the independent oracle numerically identical to the native three
    # Voronoi-strip test: C++ promotes stored float coordinates to double and
    # compares the three strip projections with an ISD-scaled tolerance.
    flat_points = points.reshape(-1, 2).astype(np.float64)
    local = flat_points[:, np.newaxis, :] - sites[np.newaxis, :, :].astype(np.float64)
    site_spacing = float(ISD_M)
    half_spacing_squared = 0.5 * site_spacing * site_spacing
    # Match the native expression exactly: the scale is computed as float in
    # C++, then promoted before multiplication by the double site spacing.
    # This matters for a point that lands within a few float ulps of an outer
    # service edge during a randomly angled crossing.
    boundary_scale = np.maximum(
        np.float32(1.0e-3), np.float32(site_spacing) * np.float32(1.0e-4)
    )
    boundary_tolerance = site_spacing * float(boundary_scale)
    e1_projection = local[..., 0] * (0.5 * math.sqrt(3.0) * site_spacing) + local[..., 1] * (
        0.5 * site_spacing
    )
    e2_projection = local[..., 1] * site_spacing
    e3_projection = local[..., 0] * (-0.5 * math.sqrt(3.0) * site_spacing) + local[..., 1] * (
        0.5 * site_spacing
    )
    inside_one_hexagon = (
        (np.abs(e1_projection) <= half_spacing_squared + boundary_tolerance)
        & (np.abs(e2_projection) <= half_spacing_squared + boundary_tolerance)
        & (np.abs(e3_projection) <= half_spacing_squared + boundary_tolerance)
    )
    return np.any(inside_one_hexagon, axis=1).reshape(points.shape[:-1])


def site_hex_vertices(site_location: np.ndarray) -> np.ndarray:
    """Return one physical service hexagon's six vertices in counter-clockwise order."""
    angles = np.arange(6, dtype=np.float32) * np.float32(math.pi / 3.0)
    return np.asarray(site_location, dtype=np.float32) + SERVICE_HEX_CIRCUMRADIUS_M * np.stack(
        (np.cos(angles), np.sin(angles)), axis=1
    )


def canonicalize_locations(
    locations: np.ndarray, vector_a: np.ndarray, vector_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Match service-map ``applyWrapAroundToUe`` for origin-centered points.

    A UE stays untouched while it remains in the union of original physical
    site-service hexagons.  Once it leaves that union, search nearby A/B
    lattice translations for the equivalent point in the original cluster.
    Translation norm followed by A/B coefficients makes boundary ties stable.
    """
    locations = np.asarray(locations, dtype=np.float32)
    if locations.ndim != 2 or locations.shape[1] != 2:
        raise ValueError("locations must have shape (n_location, 2)")
    determinant = np.float32(vector_a[0] * vector_b[1] - vector_a[1] * vector_b[0])
    lattice_u = (locations[:, 0] * vector_b[1] - locations[:, 1] * vector_b[0]) / determinant
    lattice_v = (vector_a[0] * locations[:, 1] - vector_a[1] * locations[:, 0]) / determinant
    rounded_u = round_half_away_from_zero(lattice_u)
    rounded_v = round_half_away_from_zero(lattice_v)

    canonical = locations.copy()
    in_service_map = is_within_original_cluster_service_map(locations)
    best_translation_squared = np.full(len(locations), np.inf, dtype=np.float32)
    best_u = np.zeros(len(locations), dtype=np.int32)
    best_v = np.zeros(len(locations), dtype=np.int32)
    found = in_service_map.copy()
    for search_radius in (1, 2):
        unresolved = ~found
        if not np.any(unresolved):
            break
        for delta_u in range(-search_radius, search_radius + 1):
            candidate_u = rounded_u + delta_u
            for delta_v in range(-search_radius, search_radius + 1):
                candidate_v = rounded_v + delta_v
                translation = (
                    candidate_u.astype(np.float32)[:, np.newaxis] * vector_a
                    + candidate_v.astype(np.float32)[:, np.newaxis] * vector_b
                )
                candidate = locations - translation
                candidate_in_service_map = is_within_original_cluster_service_map(candidate)
                translation_squared = np.sum(translation * translation, axis=1)
                same_translation = np.isclose(
                    translation_squared, best_translation_squared, rtol=0.0, atol=1.0e-3
                )
                lexicographically_first = (candidate_u < best_u) | (
                    (candidate_u == best_u) & (candidate_v < best_v)
                )
                is_better = unresolved & candidate_in_service_map & (
                    ~found
                    | (translation_squared < best_translation_squared)
                    | (same_translation & lexicographically_first)
                )
                canonical[is_better] = candidate[is_better]
                best_translation_squared[is_better] = translation_squared[is_better]
                best_u[is_better] = candidate_u[is_better]
                best_v[is_better] = candidate_v[is_better]
                found[is_better] = True

    if not np.all(found):
        raise RuntimeError("could not translate a UE into the original-cluster service map")

    selected = np.stack((best_u, best_v), axis=1)
    return canonical, selected


def virtual_site_offsets(vector_a: np.ndarray, vector_b: np.ndarray) -> np.ndarray:
    """Return the physical plus six virtual-site translations used by the model."""
    return np.asarray(
        (
            (0.0, 0.0),
            vector_a,
            -vector_a,
            vector_b,
            -vector_b,
            vector_a + vector_b,
            -(vector_a + vector_b),
        ),
        dtype=np.float32,
    )


def nearest_virtual_site_distances(
    locations: np.ndarray,
    site_locations: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    """Return min-image 2D distance for every physical site and UE."""
    virtual_sites = site_locations[:, np.newaxis, :] + offsets[np.newaxis, :, :]
    delta = locations[np.newaxis, :, np.newaxis, :] - virtual_sites[:, np.newaxis, :, :]
    return np.sqrt(np.min(np.sum(delta * delta, axis=-1), axis=2)).astype(np.float32)


def minimum_segment_clearance(
    start: np.ndarray,
    end: np.ndarray,
    site_locations: np.ndarray,
    offsets: np.ndarray,
) -> float:
    """Return the closest point-to-site-image distance along a trajectory segment."""
    line = end - start
    denominator = float(np.dot(line, line))
    if denominator <= 0.0:
        raise ValueError("trajectory segment must have nonzero length")
    virtual_sites = (site_locations[:, np.newaxis, :] + offsets[np.newaxis, :, :]).reshape(-1, 2)
    fractions = np.clip(np.sum((virtual_sites - start) * line, axis=1) / denominator, 0.0, 1.0)
    closest = start + fractions[:, np.newaxis] * line
    return float(np.min(np.linalg.norm(virtual_sites - closest, axis=1)))


def outer_service_edge_templates(
    vector_a: np.ndarray,
    vector_b: np.ndarray,
    site_locations: np.ndarray,
) -> dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Find original-cluster outer edges and their periodic re-entry shifts.

    An outer edge belongs to one physical site-service hexagon and has no
    neighbouring site-service hexagon directly outside it.  The returned
    translation is the A/B shift removed from a point just outside that edge.
    """
    templates: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for site in site_locations:
        vertices = site_hex_vertices(site)
        for vertex_index in range(len(vertices)):
            first_vertex = vertices[vertex_index]
            second_vertex = vertices[(vertex_index + 1) % len(vertices)]
            midpoint = (first_vertex + second_vertex) * np.float32(0.5)
            outward_normal = midpoint - site
            outward_normal /= np.linalg.norm(outward_normal)
            # One metre is well outside the numerical service-boundary tolerance
            # while remaining close enough to identify this specific edge.
            probe = midpoint + np.float32(1.0) * outward_normal
            if bool(is_within_original_cluster_service_map(probe[np.newaxis, :], site_locations)[0]):
                continue
            _, lattice_shift = canonicalize_locations(probe[np.newaxis, :], vector_a, vector_b)
            shift = (int(lattice_shift[0, 0]), int(lattice_shift[0, 1]))
            if shift == (0, 0):
                continue
            tangent = second_vertex - first_vertex
            tangent /= np.linalg.norm(tangent)
            templates.setdefault(shift, []).append((midpoint, outward_normal, tangent))
    return templates


def make_crossing_plan(
    n_ut: int, n_tti: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Create seeded-random headings that cover every outer service-map edge."""

    vector_a, vector_b = lattice_vectors()
    offsets = virtual_site_offsets(vector_a, vector_b)
    site_locations = built_in_site_locations()
    lattice_targets = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))
    cohort_names = ["remove +A", "remove -A", "remove +B", "remove -B", "remove +A+B", "remove -A-B"]
    edge_templates = outer_service_edge_templates(vector_a, vector_b, site_locations)
    missing_targets = [target for target in lattice_targets if target not in edge_templates]
    if missing_targets:
        raise RuntimeError(f"could not find original-cluster outer edges for {missing_targets}")
    total_outer_edges = sum(len(edge_templates[target]) for target in lattice_targets)
    if n_ut < total_outer_edges:
        raise ValueError(
            f"n_ut must be at least {total_outer_edges} so every outer service edge is represented"
        )
    groups = np.array_split(np.arange(n_ut, dtype=np.int32), len(lattice_targets))
    duration_s = np.float32(n_tti) * TTI_DURATION_S
    rng = np.random.default_rng(seed)
    inward_distance = np.float32(2.0)
    max_tangential_jitter = np.float32(0.24) * SERVICE_HEX_CIRCUMRADIUS_M
    max_heading_deviation_rad = np.float32(math.radians(28.0))
    min_travel_distance = np.float32(28.0)
    max_travel_distance = np.float32(36.0)

    starts = np.empty((n_ut, 2), dtype=np.float32)
    velocities = np.empty((n_ut, 2), dtype=np.float32)
    cohort_ids = np.empty(n_ut, dtype=np.int8)
    clearances = np.empty(n_ut, dtype=np.float32)
    heading_degrees = np.empty(n_ut, dtype=np.float32)
    outer_edge_ids = np.empty(n_ut, dtype=np.int8)

    for cohort_id, (lattice_target, uids) in enumerate(zip(lattice_targets, groups, strict=True)):
        templates = edge_templates[lattice_target]
        required_template_ids = rng.permutation(len(templates))
        for uid_index, uid in enumerate(uids):
            for _ in range(10_000):
                if uid_index < len(templates):
                    template_id = int(required_template_ids[uid_index])
                else:
                    template_id = int(rng.integers(len(templates)))
                midpoint, outward_normal, tangent = templates[template_id]
                jitter = np.float32(rng.uniform(-max_tangential_jitter, max_tangential_jitter))
                start = midpoint + jitter * tangent - inward_distance * outward_normal
                heading_offset = np.float32(
                    rng.uniform(-max_heading_deviation_rad, max_heading_deviation_rad)
                )
                direction = (
                    np.cos(heading_offset) * outward_normal +
                    np.sin(heading_offset) * tangent
                ).astype(np.float32)
                travel_distance = np.float32(rng.uniform(min_travel_distance, max_travel_distance))
                end = start + travel_distance * direction
                velocity = (end - start) / duration_s
                canonical_start, start_shift = canonicalize_locations(start[np.newaxis, :], vector_a, vector_b)
                _, end_shift = canonicalize_locations(end[np.newaxis, :], vector_a, vector_b)
                clearance = minimum_segment_clearance(start, end, site_locations, offsets)
                if (
                    np.array_equal(start_shift[0], (0, 0))
                    and np.array_equal(end_shift[0], lattice_target)
                    and bool(is_within_original_cluster_service_map(canonical_start)[0])
                    and clearance >= MIN_EXPECTED_CLEARANCE_M
                ):
                    starts[uid] = start
                    velocities[uid] = velocity
                    cohort_ids[uid] = cohort_id
                    clearances[uid] = np.float32(clearance)
                    heading_degrees[uid] = np.float32(math.degrees(math.atan2(direction[1], direction[0])))
                    outer_edge_ids[uid] = np.int8(sum(
                        len(edge_templates[previous_target])
                        for previous_target in lattice_targets[:cohort_id]
                    ) + template_id)
                    break
            else:
                raise RuntimeError(f"could not place collision-free UE {uid}")

    return starts, velocities, cohort_ids, cohort_names, clearances, heading_degrees, outer_edge_ids


def simulate_expected_motion(
    starts: np.ndarray,
    velocities: np.ndarray,
    n_tti: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce the continuous host-side mobility update using float32 steps."""
    vector_a, vector_b = lattice_vectors()
    n_ut = len(starts)
    canonical = np.empty((n_tti + 1, n_ut, 2), dtype=np.float32)
    unwrapped = np.empty_like(canonical)
    cumulative_lattice = np.zeros((n_tti + 1, n_ut, 2), dtype=np.int16)
    wrapped = np.zeros((n_tti + 1, n_ut), dtype=bool)
    canonical[0] = starts
    unwrapped[0] = starts

    previous_ref_time = np.float32(0.0)
    for tti in range(1, n_tti + 1):
        ref_time = np.float32(tti) * TTI_DURATION_S
        delta_t = np.float32(ref_time - previous_ref_time)
        unwrapped[tti] = unwrapped[tti - 1] + velocities * delta_t
        candidate = canonical[tti - 1] + velocities * delta_t
        canonical[tti], step_lattice = canonicalize_locations(candidate, vector_a, vector_b)
        cumulative_lattice[tti] = cumulative_lattice[tti - 1] + step_lattice.astype(np.int16)
        wrapped[tti] = np.any(step_lattice != 0, axis=1)
        previous_ref_time = ref_time

    return canonical, unwrapped, cumulative_lattice, wrapped


def lift_canonical_coordinates(
    canonical: np.ndarray, cumulative_lattice: np.ndarray
) -> np.ndarray:
    """Return the exact unwrapped periodic lift of native canonical coordinates."""
    if canonical.shape[:-1] != cumulative_lattice.shape[:-1]:
        raise ValueError("canonical locations and lattice translations have incompatible shapes")
    vector_a, vector_b = lattice_vectors()
    translations = (
        cumulative_lattice[..., 0, np.newaxis].astype(np.float32) * vector_a
        + cumulative_lattice[..., 1, np.newaxis].astype(np.float32) * vector_b
    )
    return canonical + translations


def make_single_antenna_panel() -> chan.AntPanelConfig:
    """Return a 1x1 isotropic panel to focus the long run on mobility geometry."""
    return chan.AntPanelConfig(
        n_ant=1,
        ant_size=[1, 1, 1, 1, 1],
        ant_spacing=[0.0, 0.0, 0.5, 0.5],
        ant_polar_angles=[0.0, 90.0],
        ant_model=0,
    )


def make_channel(
    starts: np.ndarray,
    velocities: np.ndarray,
    n_tti_lsp_mode: int,
    seed: int,
) -> chan.StatisticalChannel:
    """Build the GPU-backed UMi ring-1 channel with externally seeded UEs."""
    sim_config = chan.SimConfig(
        link_sim_ind=0,
        center_freq_hz=float(CENTER_FREQUENCY_GHZ * 1.0e9),
        bandwidth_hz=20.0e6,
        sc_spacing_hz=30.0e3,
        fft_size=1024,
        n_prb=1,
        n_prbg=1,
        n_snapshot_per_slot=1,
        run_mode=0,
        internal_memory_mode=1,
        freq_convert_type=1,
        sc_sampling=1,
        proc_sig_freq=0,
        optional_cfr_dim=0,
        cpu_only_mode=0,
    )
    system_config = chan.SystemLevelConfig(
        scenario=chan.Scenario.UMi,
        n_site=N_SITES,
        n_sector_per_site=N_SECTORS_PER_SITE,
        n_ut=len(starts),
        isd=float(ISD_M),
    )
    system_config.o2i_building_penetr_loss_ind = 0
    system_config.o2i_car_penetr_loss_ind = 0
    system_config.force_indoor_ratio = 0.0
    # Both entries are one so the implementation's indoor/outdoor index order
    # cannot affect this all-outdoor deterministic validation.
    system_config.force_los_prob = [1.0, 1.0]
    system_config.disable_pl_shadowing = 0
    system_config.disable_small_scale_fading = 0
    system_config.enable_per_tti_lsp = n_tti_lsp_mode
    system_config.enable_propagation_delay = 0
    system_config.enable_ue_mobility_wraparound = 1

    link_config = chan.LinkLevelConfig(
        fast_fading_type=0,
        delay_profile="A",
        delay_spread=30.0,
    )
    external_config = chan.ExternalConfig()
    panel = make_single_antenna_panel()
    external_config.ant_panel_config = [panel, panel]
    external_config.ut_config = [
        chan.UtParamCfg(
            int(uid),
            chan.Coordinate(float(start[0]), float(start[1]), float(UE_HEIGHT_M)),
            1,
            1,
            [90.0, math.degrees(math.atan2(float(velocity[1]), float(velocity[0]))), 0.0],
            [float(velocity[0]), float(velocity[1]), 0.0],
            chan.UeType.TERRESTRIAL,
        )
        for uid, (start, velocity) in enumerate(zip(starts, velocities, strict=True))
    ]
    return chan.StatisticalChannel(
        sim_config=sim_config,
        system_level_config=system_config,
        link_level_config=link_config,
        external_config=external_config,
        rand_seed=seed,
    )


def mobility_snapshot_arrays(
    channel: chan.StatisticalChannel, n_ut: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Copy ordered canonical XY positions, velocities, and seam flags from native state."""
    snapshots = channel.get_ut_mobility_snapshots()
    if len(snapshots) != n_ut:
        raise RuntimeError(f"expected {n_ut} mobility snapshots, got {len(snapshots)}")
    snapshots = sorted(snapshots, key=lambda snapshot: snapshot.uid)
    if [snapshot.uid for snapshot in snapshots] != list(range(n_ut)):
        raise RuntimeError("mobility snapshots do not contain contiguous UE IDs")
    positions = np.asarray([(snapshot.loc.x, snapshot.loc.y) for snapshot in snapshots], dtype=np.float32)
    velocities = np.asarray([snapshot.velocity[:2] for snapshot in snapshots], dtype=np.float32)
    wrapped = np.asarray([bool(snapshot.wrapped_this_run) for snapshot in snapshots], dtype=bool)
    return positions, velocities, wrapped


def umi_los_pathloss(d2d: np.ndarray) -> np.ndarray:
    """Return the UMi LOS path loss from 3GPP TR 38.901 Table 7.4.1-1."""
    vertical_delta = BS_HEIGHT_M - UE_HEIGHT_M
    d3d = np.sqrt(d2d * d2d + vertical_delta * vertical_delta)
    effective_bs_height = BS_HEIGHT_M - UMI_EFFECTIVE_ENVIRONMENT_HEIGHT_M
    effective_ue_height = UE_HEIGHT_M - UMI_EFFECTIVE_ENVIRONMENT_HEIGHT_M
    breakpoint = (
        np.float32(4.0)
        * effective_bs_height
        * effective_ue_height
        * CENTER_FREQUENCY_GHZ
        * np.float32(10.0 / 3.0)
    )
    pl1 = np.float32(32.4) + np.float32(21.0) * np.log10(d3d) + np.float32(20.0) * np.log10(CENTER_FREQUENCY_GHZ)
    pl2 = (
        np.float32(32.4)
        + np.float32(40.0) * np.log10(d3d)
        + np.float32(20.0) * np.log10(CENTER_FREQUENCY_GHZ)
        - np.float32(9.5) * np.log10(breakpoint * breakpoint + vertical_delta * vertical_delta)
    )
    return np.where(d2d <= breakpoint, pl1, pl2).astype(np.float32)


def validate_large_scale_snapshot(
    channel: chan.StatisticalChannel,
    locations: np.ndarray,
    n_ut: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Check all 7xN UE min-image distances and forced-LOS path losses."""
    links = channel.get_link_params_host()
    expected_link_count = N_SITES * n_ut
    if len(links) != expected_link_count:
        raise RuntimeError(f"expected {expected_link_count} site-UE links, got {len(links)}")
    site_locations = built_in_site_locations()
    vector_a, vector_b = lattice_vectors()
    expected_d2d = nearest_virtual_site_distances(
        locations, site_locations, virtual_site_offsets(vector_a, vector_b)
    )
    observed_d2d = np.asarray([link.d2d for link in links], dtype=np.float32).reshape(N_SITES, n_ut)
    observed_d3d = np.asarray([link.d3d for link in links], dtype=np.float32).reshape(N_SITES, n_ut)
    observed_pathloss = np.asarray([link.pathloss for link in links], dtype=np.float32).reshape(N_SITES, n_ut)
    observed_los = np.asarray([link.losInd for link in links], dtype=np.uint8).reshape(N_SITES, n_ut)
    expected_d3d = np.sqrt(expected_d2d * expected_d2d + (BS_HEIGHT_M - UE_HEIGHT_M) ** 2)
    expected_pathloss = umi_los_pathloss(expected_d2d)
    d2d_error = float(np.max(np.abs(observed_d2d - expected_d2d)))
    d3d_error = float(np.max(np.abs(observed_d3d - expected_d3d)))
    pathloss_error = float(np.max(np.abs(observed_pathloss - expected_pathloss)))
    if d2d_error > DISTANCE_TOLERANCE_M or d3d_error > DISTANCE_TOLERANCE_M:
        raise RuntimeError(
            f"virtual-site distance mismatch: d2d={d2d_error:.6f} m, d3d={d3d_error:.6f} m"
        )
    if pathloss_error > PATHLOSS_TOLERANCE_DB:
        raise RuntimeError(f"UMi LOS path-loss mismatch: {pathloss_error:.6f} dB")
    if not np.all(observed_los == 1):
        raise RuntimeError("forced all-LOS configuration produced a NLOS site-UE link")
    return observed_d2d, observed_pathloss, max(d2d_error, d3d_error), pathloss_error


def cluster_fingerprint(channel: chan.StatisticalChannel) -> str:
    """Hash all public cluster/ray values without depending on object identity."""
    hasher = hashlib.sha256()
    float_attributes = (
        "delays",
        "powers",
        "phi_n_AoA",
        "phi_n_AoD",
        "theta_n_ZOD",
        "theta_n_ZOA",
        "xpr",
        "phi_n_m_AoA",
        "phi_n_m_AoD",
        "theta_n_m_ZOD",
        "theta_n_m_ZOA",
    )
    for params in channel.get_cluster_params_host():
        hasher.update(np.asarray((params.nCluster, params.nRayPerCluster), dtype=np.uint16).tobytes())
        hasher.update(np.asarray(params.strongest2clustersIdx, dtype=np.uint16).tobytes())
        for attribute in float_attributes:
            hasher.update(np.asarray(getattr(params, attribute), dtype=np.float32).tobytes())
        for sector_phases in params.randomPhases:
            hasher.update(np.asarray(sector_phases, dtype=np.float32).tobytes())
    return hasher.hexdigest()


def write_events(
    output_path: Path,
    events: list[dict[str, float | int | str]],
) -> None:
    """Write native pre-/post-seam coordinates for inspection outside Python."""
    fields = (
        "uid",
        "cohort",
        "heading_deg",
        "tti",
        "time_s",
        "pre_x_m",
        "pre_y_m",
        "mirror_x_m",
        "mirror_y_m",
        "post_x_m",
        "post_y_m",
        "lattice_a",
        "lattice_b",
    )
    with output_path.open("w", encoding="utf-8", newline="") as event_file:
        writer = csv.DictWriter(event_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(events)


def draw_topology(ax: plt.Axes, site_locations: np.ndarray) -> None:
    """Draw the original-cluster site-service map and three-sector guides."""
    for site_id, site in enumerate(site_locations):
        ax.add_patch(
            Polygon(
                site_hex_vertices(site),
                closed=True,
                edgecolor="0.45",
                facecolor="0.94",
                linewidth=0.8,
                zorder=0,
            )
        )
        for angle in (math.pi / 6.0, math.pi / 6.0 + 2.0 * math.pi / 3.0,
                      math.pi / 6.0 + 4.0 * math.pi / 3.0):
            ax.plot(
                (float(site[0]), float(site[0] + 0.5 * ISD_M * math.cos(angle))),
                (float(site[1]), float(site[1] + 0.5 * ISD_M * math.sin(angle))),
                color="0.78",
                linewidth=0.55,
                zorder=0,
            )
        ax.scatter(site[0], site[1], marker="^", s=34, color="black", zorder=3)
        ax.text(site[0] + 4.0, site[1] + 4.0, f"S{site_id}", fontsize=7, color="black")


def plot_results(
    output_path: Path,
    actual_canonical: np.ndarray,
    expected_unwrapped: np.ndarray,
    wrapped: np.ndarray,
    cohort_ids: np.ndarray,
    cohort_names: list[str],
    sample_ttis: np.ndarray,
    sampled_d2d: np.ndarray,
    sampled_pathloss: np.ndarray,
    expected_sampled_pathloss: np.ndarray,
) -> None:
    """Plot all 210 unwrapped/canonical paths and sampled large-scale evidence."""
    colors = plt.get_cmap("tab10")(np.arange(len(cohort_names)))
    site_locations = built_in_site_locations()
    times_s = sample_ttis * float(TTI_DURATION_S)
    figure, axes = plt.subplots(2, 2, figsize=(16, 13), constrained_layout=True)
    unwrapped_axis, canonical_axis, pathloss_axis, distance_axis = axes.flat

    for cohort_id, name in enumerate(cohort_names):
        uids = np.flatnonzero(cohort_ids == cohort_id)
        for uid in uids:
            seam_indices = np.flatnonzero(wrapped[:, uid])
            if len(seam_indices) == 0:
                unwrapped_axis.plot(
                    expected_unwrapped[:, uid, 0],
                    expected_unwrapped[:, uid, 1],
                    color=colors[cohort_id],
                    alpha=0.22,
                    linewidth=0.65,
                )
                continue
            first_seam = int(seam_indices[0])
            unwrapped_axis.plot(
                expected_unwrapped[:first_seam, uid, 0],
                expected_unwrapped[:first_seam, uid, 1],
                color=colors[cohort_id],
                alpha=0.22,
                linewidth=0.65,
            )
            unwrapped_axis.plot(
                expected_unwrapped[first_seam - 1:, uid, 0],
                expected_unwrapped[first_seam - 1:, uid, 1],
                color=colors[cohort_id],
                alpha=0.22,
                linewidth=0.65,
                linestyle="--",
            )
        if len(uids):
            unwrapped_axis.plot([], [], color=colors[cohort_id], label=name)

    draw_topology(unwrapped_axis, site_locations)
    unwrapped_axis.set_title("Seeded-random headings: solid service map, dashed external mirror")
    unwrapped_axis.set_xlabel("x (m)")
    unwrapped_axis.set_ylabel("y (m)")
    unwrapped_axis.set_aspect("equal", adjustable="box")
    unwrapped_axis.legend(title="Removed lattice translation", ncols=3, fontsize=8)
    unwrapped_axis.grid(alpha=0.2)

    draw_topology(canonical_axis, site_locations)
    for uid in range(actual_canonical.shape[1]):
        color = colors[cohort_ids[uid]]
        seam_indices = np.flatnonzero(wrapped[:, uid])
        segment_start = 0
        for seam_index in seam_indices:
            if seam_index > segment_start:
                canonical_axis.plot(
                    actual_canonical[segment_start:seam_index, uid, 0],
                    actual_canonical[segment_start:seam_index, uid, 1],
                    color=color,
                    alpha=0.25,
                    linewidth=0.65,
                )
            canonical_axis.scatter(
                actual_canonical[seam_index, uid, 0],
                actual_canonical[seam_index, uid, 1],
                marker="x",
                s=11,
                color=color,
                linewidths=0.7,
                zorder=4,
            )
            segment_start = seam_index
        canonical_axis.plot(
            actual_canonical[segment_start:, uid, 0],
            actual_canonical[segment_start:, uid, 1],
            color=color,
            alpha=0.25,
            linewidth=0.65,
        )
    canonical_axis.set_title("Native trajectories in the original-cluster site service map")
    canonical_axis.set_xlabel("x (m)")
    canonical_axis.set_ylabel("y (m)")
    canonical_axis.set_aspect("equal", adjustable="box")
    canonical_axis.grid(alpha=0.2)

    for cohort_id, name in enumerate(cohort_names):
        uid = int(np.flatnonzero(cohort_ids == cohort_id)[0])
        pathloss_axis.plot(
            times_s,
            sampled_pathloss[:, 0, uid],
            color=colors[cohort_id],
            linewidth=1.25,
            label=f"UE {uid} {name} native",
        )
        pathloss_axis.plot(
            times_s,
            expected_sampled_pathloss[:, 0, uid],
            color=colors[cohort_id],
            linestyle="--",
            linewidth=0.8,
        )
    pathloss_axis.set_title("Site-0 path loss: native solid, independent UMi LOS formula dashed")
    pathloss_axis.set_xlabel("time (s)")
    pathloss_axis.set_ylabel("path loss (dB)")
    pathloss_axis.grid(alpha=0.25)
    pathloss_axis.legend(fontsize=7, ncols=2)

    for cohort_id, name in enumerate(cohort_names):
        uids = np.flatnonzero(cohort_ids == cohort_id)
        distance_axis.plot(
            times_s,
            sampled_d2d[:, 0, uids],
            color=colors[cohort_id],
            alpha=0.18,
            linewidth=0.55,
        )
        distance_axis.plot([], [], color=colors[cohort_id], label=name)
    distance_axis.set_title("All-UE site-0 minimum-image d2d")
    distance_axis.set_xlabel("time (s)")
    distance_axis.set_ylabel("d2d (m)")
    distance_axis.grid(alpha=0.25)
    distance_axis.legend(title="Cohort", ncols=3, fontsize=8)

    figure.suptitle(
        "GPU UMi wrap-around verification: 7 sites / 21 cells / 210 UEs\n"
        "Seeded-random headings cover every outer physical service edge"
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_seam_map(
    output_path: Path,
    actual_canonical: np.ndarray,
    wrapped: np.ndarray,
    cohort_ids: np.ndarray,
    cohort_names: list[str],
) -> None:
    """Draw every native exit-to-re-entry coordinate jump explicitly.

    Physical motion is continuous and is therefore straight in the unwrapped
    frame.  This figure deliberately draws the discontinuous *canonical*
    coordinate mapping as dashed arrows, so a torus seam crossing is visible
    instead of appearing as two unrelated line segments.
    """
    colors = plt.get_cmap("tab10")(np.arange(len(cohort_names)))
    figure, axis = plt.subplots(figsize=(11, 10), constrained_layout=True)
    draw_topology(axis, built_in_site_locations())

    for uid in range(actual_canonical.shape[1]):
        color = colors[cohort_ids[uid]]
        for seam_tti in np.flatnonzero(wrapped[:, uid]):
            exit_location = actual_canonical[seam_tti - 1, uid]
            reentry_location = actual_canonical[seam_tti, uid]
            axis.add_patch(
                FancyArrowPatch(
                    tuple(exit_location),
                    tuple(reentry_location),
                    arrowstyle="-|>",
                    linestyle="--",
                    linewidth=0.75,
                    color=color,
                    alpha=0.42,
                    mutation_scale=8,
                    zorder=2,
                )
            )
            axis.scatter(
                exit_location[0],
                exit_location[1],
                marker="o",
                s=17,
                facecolors="none",
                edgecolors=color,
                linewidths=0.7,
                zorder=4,
            )
            axis.scatter(
                reentry_location[0],
                reentry_location[1],
                marker="x",
                s=17,
                color=color,
                linewidths=0.75,
                zorder=5,
            )

    for cohort_id, name in enumerate(cohort_names):
        axis.plot(
            [], [], color=colors[cohort_id], linestyle="--", linewidth=1.2, label=name
        )
    axis.plot([], [], "o", markerfacecolor="none", markeredgecolor="black", label="exit")
    axis.plot([], [], "x", color="black", label="re-entry")
    axis.set_title(
        "All 210 native toroidal coordinate jumps\n"
        "Dashed arrow = canonical exit → re-entry; physical motion remains continuous"
    )
    axis.set_xlabel("canonical x (m)")
    axis.set_ylabel("canonical y (m)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.2)
    axis.legend(title="Cohort / marker", ncols=4, fontsize=8)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def nearest_virtual_site(
    location: np.ndarray,
    site_locations: np.ndarray,
    offsets: np.ndarray,
) -> tuple[int, int, np.ndarray, float]:
    """Return physical site ID, image ID, image location, and min-image d2d."""
    virtual_sites = site_locations[:, np.newaxis, :] + offsets[np.newaxis, :, :]
    distances = np.linalg.norm(virtual_sites - location, axis=2)
    site_id, image_id = np.unravel_index(np.argmin(distances), distances.shape)
    return int(site_id), int(image_id), virtual_sites[site_id, image_id], float(distances[site_id, image_id])


def sector_for_location(location: np.ndarray, site_location: np.ndarray) -> int:
    """Return the built-in three-sector index whose boresight is nearest to ``location``."""
    angle = math.degrees(math.atan2(float(location[1] - site_location[1]), float(location[0] - site_location[0])))
    boresights = np.asarray((30.0, 150.0, 270.0))
    separation = np.abs((angle - boresights + 180.0) % 360.0 - 180.0)
    return int(np.argmin(separation))


def plot_single_ue_wrap(
    output_path: Path,
    native_canonical: np.ndarray,
    unwrapped: np.ndarray,
    wrapped: np.ndarray,
    uid: int,
) -> None:
    """Explain one real exit/re-entry event using physical and virtual BS views."""
    if uid < 0 or uid >= native_canonical.shape[1]:
        raise ValueError(f"highlight UID {uid} is outside [0, {native_canonical.shape[1] - 1}]")
    event_ttis = np.flatnonzero(wrapped[:, uid])
    if len(event_ttis) == 0:
        raise ValueError(f"UE {uid} did not cross a toroidal seam")
    event_tti = int(event_ttis[0])
    exit_location = native_canonical[event_tti - 1, uid]
    unwrapped_location = unwrapped[event_tti, uid]
    reentry_location = native_canonical[event_tti, uid]
    site_locations = built_in_site_locations()
    vector_a, vector_b = lattice_vectors()
    offsets = virtual_site_offsets(vector_a, vector_b)
    exit_site, _, exit_virtual_site, exit_distance = nearest_virtual_site(
        exit_location, site_locations, offsets
    )
    reentry_site, reentry_image, reentry_virtual_site, reentry_distance = nearest_virtual_site(
        reentry_location, site_locations, offsets
    )
    exit_sector = sector_for_location(exit_location, exit_virtual_site)
    reentry_sector = sector_for_location(reentry_location, reentry_virtual_site)
    removed_translation = unwrapped_location - reentry_location

    figure, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    for axis in axes:
        draw_topology(axis, site_locations)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("x (m)")
        axis.set_ylabel("y (m)")
        axis.grid(alpha=0.2)

    axes[0].plot(
        (exit_virtual_site[0], exit_location[0]),
        (exit_virtual_site[1], exit_location[1]),
        color="tab:blue",
        linewidth=1.4,
    )
    axes[0].scatter(exit_location[0], exit_location[1], s=60, color="tab:blue", zorder=5)
    axes[0].scatter(exit_virtual_site[0], exit_virtual_site[1], marker="^", s=70, color="tab:blue", zorder=5)
    axes[0].annotate(
        f"UE {uid} exit\n({exit_location[0]:.3f}, {exit_location[1]:.3f})",
        xy=exit_location,
        xytext=(22, 18),
        textcoords="offset points",
        color="tab:blue",
        arrowprops={"arrowstyle": "->", "color": "tab:blue"},
    )
    axes[0].annotate(
        f"physical S{exit_site}, sector {exit_sector}\ncell {exit_site * 3 + exit_sector}\nd2d={exit_distance:.3f} m",
        xy=exit_virtual_site,
        xytext=(-86, -58),
        textcoords="offset points",
        color="tab:blue",
    )
    axes[0].set_title("Before crossing: original-cluster site service map")

    axes[1].plot(
        (reentry_virtual_site[0], reentry_location[0]),
        (reentry_virtual_site[1], reentry_location[1]),
        color="tab:red",
        linewidth=1.4,
    )
    axes[1].add_patch(
        FancyArrowPatch(
            tuple(unwrapped_location),
            tuple(reentry_location),
            arrowstyle="->",
            linestyle="--",
            linewidth=1.2,
            color="tab:red",
            mutation_scale=10,
            zorder=4,
        )
    )
    axes[1].scatter(
        unwrapped_location[0],
        unwrapped_location[1],
        marker="s",
        s=52,
        facecolors="none",
        edgecolors="tab:red",
        linewidths=1.2,
        zorder=5,
    )
    axes[1].scatter(reentry_location[0], reentry_location[1], marker="x", s=74,
                    color="tab:red", linewidths=1.7, zorder=6)
    axes[1].scatter(reentry_virtual_site[0], reentry_virtual_site[1], marker="^", s=78,
                    facecolors="none", edgecolors="tab:red", linewidths=1.4, zorder=6)
    axes[1].annotate(
        f"UE {uid} re-entry\n({reentry_location[0]:.3f}, {reentry_location[1]:.3f})",
        xy=reentry_location,
        xytext=(22, 18),
        textcoords="offset points",
        color="tab:red",
        arrowprops={"arrowstyle": "->", "color": "tab:red"},
    )
    axes[1].annotate(
        "external/mirror point",
        xy=unwrapped_location,
        xytext=(8, -18),
        textcoords="offset points",
        color="tab:red",
    )
    axes[1].annotate(
        f"virtual S{reentry_site}, image {reentry_image}\nsector {reentry_sector}, cell {reentry_site * 3 + reentry_sector}\nd2d={reentry_distance:.3f} m",
        xy=reentry_virtual_site,
        xytext=(-72, 34),
        textcoords="offset points",
        color="tab:red",
    )
    axes[1].set_title("After crossing: re-entry in the original-cluster service map")
    figure.suptitle(
        f"UE {uid} at TTI {event_tti}: unwrapped minus canonical = "
        f"({removed_translation[0]:.3f}, {removed_translation[1]:.3f}) m"
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_single_ue_long_run(
    output_path: Path,
    native_canonical: np.ndarray,
    unwrapped: np.ndarray,
    wrapped: np.ndarray,
    uid: int,
) -> None:
    """Plot the complete continuous and canonical trajectory for one UE."""
    if uid < 0 or uid >= native_canonical.shape[1]:
        raise ValueError(f"highlight UID {uid} is outside [0, {native_canonical.shape[1] - 1}]")
    event_ttis = np.flatnonzero(wrapped[:, uid])
    if len(event_ttis) == 0:
        raise ValueError(f"UE {uid} did not cross a toroidal seam")

    event_tti = int(event_ttis[0])
    time_s = np.arange(native_canonical.shape[0], dtype=np.float32) * TTI_DURATION_S
    site_locations = built_in_site_locations()
    start = native_canonical[0, uid]
    exit_location = native_canonical[event_tti - 1, uid]
    mirror_entry = unwrapped[event_tti, uid]
    reentry_location = native_canonical[event_tti, uid]
    final_unwrapped = unwrapped[-1, uid]
    final_canonical = native_canonical[-1, uid]

    figure, axes = plt.subplots(1, 3, figsize=(23, 8))
    unwrapped_axis, canonical_axis, coordinate_axis = axes
    for axis in (unwrapped_axis, canonical_axis):
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("x (m)")
        axis.set_ylabel("y (m)")
        axis.grid(alpha=0.2)

    draw_topology(unwrapped_axis, site_locations)
    unwrapped_axis.plot(
        unwrapped[:event_tti, uid, 0],
        unwrapped[:event_tti, uid, 1],
        color="tab:blue",
        linewidth=2.0,
        label="actual UE inside service map",
    )
    unwrapped_axis.plot(
        unwrapped[event_tti - 1:, uid, 0],
        unwrapped[event_tti - 1:, uid, 1],
        color="tab:blue",
        linestyle="--",
        linewidth=2.0,
        label="external/mirror continuation",
    )
    unwrapped_axis.scatter(start[0], start[1], marker="o", s=48, color="tab:green", zorder=5)
    unwrapped_axis.scatter(
        final_unwrapped[0], final_unwrapped[1], marker="s", s=48, facecolors="none",
        edgecolors="tab:blue", linewidths=1.5, zorder=5,
    )
    unwrapped_axis.scatter(
        unwrapped[event_tti, uid, 0], unwrapped[event_tti, uid, 1],
        marker="x", s=72, linewidths=1.8, color="tab:red", zorder=6,
    )
    unwrapped_axis.annotate("start", xy=start, xytext=(7, -18), textcoords="offset points", color="tab:green")
    unwrapped_axis.annotate(
        f"seam at {time_s[event_tti]:.3f} s", xy=unwrapped[event_tti, uid],
        xytext=(10, 10), textcoords="offset points", color="tab:red",
    )
    unwrapped_axis.annotate(
        "mirror final", xy=final_unwrapped, xytext=(7, 8), textcoords="offset points", color="tab:blue",
    )
    path_min = np.min(unwrapped[:, uid], axis=0)
    path_max = np.max(unwrapped[:, uid], axis=0)
    path_padding = max(3.0, 0.25 * float(np.max(path_max - path_min)))
    unwrapped_axis.set_xlim(path_min[0] - path_padding, path_max[0] + path_padding)
    unwrapped_axis.set_ylim(path_min[1] - path_padding, path_max[1] + path_padding)
    unwrapped_axis.set_title("Reference plane: solid service-map path; dashed external continuation")
    unwrapped_axis.legend(fontsize=8, loc="best")

    draw_topology(canonical_axis, site_locations)
    canonical_axis.plot(
        native_canonical[:event_tti, uid, 0], native_canonical[:event_tti, uid, 1],
        color="tab:blue", linewidth=2.0, label="actual UE path in original service map",
    )
    canonical_axis.plot(
        native_canonical[event_tti:, uid, 0], native_canonical[event_tti:, uid, 1],
        color="tab:blue", linewidth=2.0,
    )
    canonical_axis.plot(
        unwrapped[event_tti - 1:, uid, 0], unwrapped[event_tti - 1:, uid, 1],
        color="tab:blue", linestyle="--", linewidth=2.0, label="external/mirror continuation",
    )
    canonical_axis.add_patch(
        FancyArrowPatch(
            mirror_entry,
            reentry_location,
            arrowstyle="->",
            linestyle="--",
            linewidth=1.5,
            color="tab:red",
            mutation_scale=12,
            zorder=4,
        )
    )
    wrap_translation = mirror_entry - reentry_location
    mapping_midpoint = (mirror_entry + reentry_location) * np.float32(0.5)
    canonical_axis.annotate(
        f"subtract ({wrap_translation[0]:.1f}, {wrap_translation[1]:.1f}) m",
        xy=mapping_midpoint,
        xytext=(8, 0),
        textcoords="offset points",
        color="tab:red",
    )
    canonical_axis.scatter(start[0], start[1], marker="o", s=48, color="tab:green", zorder=5)
    canonical_axis.scatter(exit_location[0], exit_location[1], marker="o", s=48, color="tab:blue", zorder=5)
    canonical_axis.scatter(reentry_location[0], reentry_location[1], marker="x", s=74,
                           linewidths=1.8, color="tab:red", zorder=6)
    canonical_axis.scatter(final_canonical[0], final_canonical[1], marker="s", s=48,
                           color="tab:blue", zorder=5)
    canonical_axis.scatter(final_unwrapped[0], final_unwrapped[1], marker="s", s=48,
                           facecolors="none", edgecolors="tab:blue", linewidths=1.5, zorder=5)
    canonical_axis.annotate("start", xy=start, xytext=(7, -18), textcoords="offset points", color="tab:green")
    canonical_axis.annotate("exit", xy=exit_location, xytext=(8, 8), textcoords="offset points", color="tab:blue")
    canonical_axis.annotate("re-entry", xy=reentry_location, xytext=(8, 8), textcoords="offset points", color="tab:red")
    canonical_axis.annotate("final", xy=final_canonical, xytext=(7, 8), textcoords="offset points", color="tab:blue")
    canonical_axis.annotate(
        "mirror final", xy=final_unwrapped, xytext=(7, 8), textcoords="offset points", color="tab:blue"
    )
    canonical_axis.set_title("Original-cluster service map: solid UE path; dashed external mirror")
    canonical_axis.legend(fontsize=8, loc="lower right")

    coordinate_axis.plot(time_s, native_canonical[:, uid, 0], color="tab:blue", linewidth=1.7,
                         label="actual canonical x")
    coordinate_axis.plot(time_s, native_canonical[:, uid, 1], color="tab:orange", linewidth=1.7,
                         label="actual canonical y")
    coordinate_axis.plot(time_s, unwrapped[:, uid, 0], color="tab:blue", linestyle="--", linewidth=1.5,
                         label="mirror x")
    coordinate_axis.plot(time_s, unwrapped[:, uid, 1], color="tab:orange", linestyle="--", linewidth=1.5,
                         label="mirror y")
    coordinate_axis.axvline(time_s[event_tti], color="tab:red", linestyle=":", linewidth=1.5)
    coordinate_axis.annotate(
        "seam", xy=(time_s[event_tti], reentry_location[1]), xytext=(6, 10),
        textcoords="offset points", color="tab:red",
    )
    coordinate_axis.set_title("Coordinates over the full 5-second run")
    coordinate_axis.set_xlabel("time (s)")
    coordinate_axis.set_ylabel("coordinate (m)")
    coordinate_axis.grid(alpha=0.2)
    coordinate_axis.legend(fontsize=8, ncols=2, loc="best")

    figure.suptitle(
        f"UE {uid}: {len(time_s) - 1:,} TTIs ({time_s[-1]:.3f} s), "
        f"one toroidal re-entry at TTI {event_tti}"
    )
    figure.subplots_adjust(left=0.05, right=0.985, bottom=0.11, top=0.88, wspace=0.28)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    """Parse reproducible experiment parameters."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n-tti", type=int, default=10_000, help="Number of 0.5-ms TTIs to run")
    parser.add_argument("--n-ut", type=int, default=210, help="Number of deterministic mobile UEs")
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=25,
        help="TTI stride for all site-UE large-scale snapshots",
    )
    parser.add_argument(
        "--lsp-mode",
        type=int,
        choices=(1, 2),
        default=1,
        help="Per-TTI LSP mode; mode 1 is the production small-scale-reuse case",
    )
    parser.add_argument("--seed", type=int, default=23_581, help="Deterministic UE/channel seed")
    parser.add_argument(
        "--highlight-uid",
        type=int,
        default=0,
        help="UE ID for the physical/virtual single-UE wrap explanation plot",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("wraparound_7site_210ue"),
        help="Directory for NPZ, CSV, JSON, and PNG artifacts",
    )
    return parser.parse_args()


def main() -> None:
    """Run the GPU model, compare native motion with the service-map oracle, and persist evidence."""
    args = parse_args()
    if args.n_tti <= 0:
        raise ValueError("n_tti must be positive")
    if args.sample_stride <= 0:
        raise ValueError("sample_stride must be positive")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (
        starts,
        velocities,
        cohort_ids,
        cohort_names,
        clearances,
        heading_degrees,
        outer_edge_ids,
    ) = make_crossing_plan(args.n_ut, args.n_tti, args.seed)
    if len(np.unique(outer_edge_ids)) != 18:
        raise RuntimeError("the random test plan did not cover all 18 outer service edges")
    if not np.all(is_within_original_cluster_service_map(starts)):
        raise RuntimeError("the deterministic plan placed a UE outside the original-cluster service map")
    expected_canonical, expected_unwrapped, cumulative_lattice, expected_wrapped = (
        simulate_expected_motion(starts, velocities, args.n_tti)
    )
    if not np.all(is_within_original_cluster_service_map(expected_canonical.reshape(-1, 2))):
        raise RuntimeError("the service-map oracle produced a canonical UE outside the original cluster")
    expected_wrap_counts = np.sum(expected_wrapped, axis=0)
    if not np.all(expected_wrap_counts == 1):
        raise RuntimeError("the deterministic test plan must cross exactly one seam per UE")

    sample_tti_set = set(range(0, args.n_tti + 1, args.sample_stride))
    sample_tti_set.add(args.n_tti)
    expected_event_ttis = np.flatnonzero(np.any(expected_wrapped, axis=1))
    for event_tti in expected_event_ttis:
        sample_tti_set.add(int(event_tti))
        if event_tti > 0:
            sample_tti_set.add(int(event_tti - 1))
    sample_ttis = np.asarray(sorted(sample_tti_set), dtype=np.int32)
    sample_index = {int(tti): index for index, tti in enumerate(sample_ttis)}

    print(
        "Starting GPU wrap-around validation: "
        f"{N_SITES} sites, {N_CELLS} cells, {args.n_ut} UEs, {args.n_tti} TTIs, "
        f"{N_CELLS * args.n_ut} active sector-UE CIR links per TTI."
    )
    print(
        "Continuous built-in mobility only: no per-TTI ut_new_loc or ut_new_velocity is supplied."
    )
    channel = make_channel(starts, velocities, args.lsp_mode, args.seed)
    lattice_vector_a, lattice_vector_b = lattice_vectors()
    start_wall_time = time.perf_counter()
    channel.run(ref_time=0.0, continuous_fading=1)
    initial_native, initial_velocity, initial_wrapped = mobility_snapshot_arrays(channel, args.n_ut)
    if np.max(np.abs(initial_native - expected_canonical[0])) > LOCATION_TOLERANCE_M:
        raise RuntimeError("initial native UE locations differ from the deterministic plan")
    if not np.all(is_within_original_cluster_service_map(initial_native)):
        raise RuntimeError("initial native UE locations are outside the original-cluster service map")
    if np.max(np.abs(initial_velocity - velocities)) > 1.0e-5:
        raise RuntimeError("initial native UE velocities differ from the deterministic plan")
    if np.any(initial_wrapped):
        raise RuntimeError("a UE wrapped during the zero-duration initialization run")

    actual_canonical = np.empty_like(expected_canonical)
    actual_canonical[0] = initial_native
    native_wrapped = np.zeros_like(expected_wrapped)
    sampled_d2d = np.empty((len(sample_ttis), N_SITES, args.n_ut), dtype=np.float32)
    sampled_pathloss = np.empty_like(sampled_d2d)
    sampled_expected_pathloss = np.empty_like(sampled_d2d)
    max_location_error = 0.0
    max_distance_error = 0.0
    max_pathloss_error = 0.0

    def capture_large_scale(tti: int) -> None:
        nonlocal max_distance_error, max_pathloss_error
        d2d, pathloss, distance_error, pathloss_error = validate_large_scale_snapshot(
            channel, actual_canonical[tti], args.n_ut
        )
        index = sample_index[tti]
        sampled_d2d[index] = d2d
        sampled_pathloss[index] = pathloss
        sampled_expected_pathloss[index] = umi_los_pathloss(d2d)
        max_distance_error = max(max_distance_error, distance_error)
        max_pathloss_error = max(max_pathloss_error, pathloss_error)

    capture_large_scale(0)
    initial_cluster_hash = cluster_fingerprint(channel)
    events: list[dict[str, float | int | str]] = []
    previous_native = initial_native.copy()

    for tti in range(1, args.n_tti + 1):
        channel.run(ref_time=float(np.float32(tti) * TTI_DURATION_S), continuous_fading=1)
        native_locations, native_velocities, wrapped_this_tti = mobility_snapshot_arrays(channel, args.n_ut)
        location_error = float(np.max(np.abs(native_locations - expected_canonical[tti])))
        max_location_error = max(max_location_error, location_error)
        if location_error > LOCATION_TOLERANCE_M:
            raise RuntimeError(
                f"TTI {tti}: native canonical UE location mismatch {location_error:.6f} m"
            )
        if not np.all(is_within_original_cluster_service_map(native_locations)):
            raise RuntimeError(f"TTI {tti}: native UE escaped the original-cluster service map")
        if np.max(np.abs(native_velocities - velocities)) > 1.0e-5:
            raise RuntimeError(f"TTI {tti}: UE velocity changed; collision redirection occurred")
        if not np.array_equal(wrapped_this_tti, expected_wrapped[tti]):
            raise RuntimeError(f"TTI {tti}: native seam-event flags differ from lattice prediction")
        actual_canonical[tti] = native_locations
        native_wrapped[tti] = wrapped_this_tti
        for uid in np.flatnonzero(wrapped_this_tti):
            lattice_a, lattice_b = cumulative_lattice[tti, uid]
            native_mirror = (
                native_locations[uid]
                + np.float32(lattice_a) * lattice_vector_a
                + np.float32(lattice_b) * lattice_vector_b
            )
            events.append(
                {
                    "uid": int(uid),
                    "cohort": cohort_names[int(cohort_ids[uid])],
                    "heading_deg": float(heading_degrees[uid]),
                    "tti": tti,
                    "time_s": float(tti * TTI_DURATION_S),
                    "pre_x_m": float(previous_native[uid, 0]),
                    "pre_y_m": float(previous_native[uid, 1]),
                    "mirror_x_m": float(native_mirror[0]),
                    "mirror_y_m": float(native_mirror[1]),
                    "post_x_m": float(native_locations[uid, 0]),
                    "post_y_m": float(native_locations[uid, 1]),
                    "lattice_a": int(lattice_a),
                    "lattice_b": int(lattice_b),
                }
            )
        previous_native = native_locations
        if tti in sample_index:
            capture_large_scale(tti)
        if tti % 1_000 == 0 or tti == args.n_tti:
            print(f"  completed {tti:5d}/{args.n_tti} TTIs")

    elapsed_s = time.perf_counter() - start_wall_time
    final_cluster_hash = cluster_fingerprint(channel)
    actual_wrap_counts = np.sum(native_wrapped, axis=0)
    if not np.array_equal(actual_wrap_counts, expected_wrap_counts):
        raise RuntimeError("native UE seam-event counts differ from the deterministic plan")
    small_scale_preserved = initial_cluster_hash == final_cluster_hash
    if args.lsp_mode == 1 and not small_scale_preserved:
        raise RuntimeError("per-TTI LSP mode 1 unexpectedly changed cluster/ray state")

    native_unwrapped = lift_canonical_coordinates(actual_canonical, cumulative_lattice)
    write_events(output_dir / "wrap_events.csv", events)
    time_s = np.arange(args.n_tti + 1, dtype=np.float32) * TTI_DURATION_S
    np.savez_compressed(
        output_dir / "wraparound_trajectory.npz",
        tti=np.arange(args.n_tti + 1, dtype=np.int32),
        time_s=time_s,
        native_canonical_xy=actual_canonical,
        expected_canonical_xy=expected_canonical,
        unwrapped_xy=native_unwrapped,
        analytic_unwrapped_xy=expected_unwrapped,
        cumulative_lattice_ab=cumulative_lattice,
        wrapped_this_tti=native_wrapped,
        velocity_xy_mps=velocities,
        heading_degrees=heading_degrees,
        cohort_id=cohort_ids,
        outer_service_edge_id=outer_edge_ids,
        sample_tti=sample_ttis,
        sampled_d2d_m=sampled_d2d,
        sampled_pathloss_db=sampled_pathloss,
        sampled_expected_pathloss_db=sampled_expected_pathloss,
    )
    plot_results(
        output_dir / "wraparound_trajectories.png",
        actual_canonical,
        native_unwrapped,
        native_wrapped,
        cohort_ids,
        cohort_names,
        sample_ttis,
        sampled_d2d,
        sampled_pathloss,
        sampled_expected_pathloss,
    )
    plot_seam_map(
        output_dir / "wraparound_seam_map.png",
        actual_canonical,
        native_wrapped,
        cohort_ids,
        cohort_names,
    )
    plot_single_ue_wrap(
        output_dir / f"wraparound_single_ue_{args.highlight_uid}.png",
        actual_canonical,
        native_unwrapped,
        native_wrapped,
        args.highlight_uid,
    )
    plot_single_ue_long_run(
        output_dir / f"wraparound_single_ue_{args.highlight_uid}_long_run.png",
        actual_canonical,
        native_unwrapped,
        native_wrapped,
        args.highlight_uid,
    )
    summary = {
        "scenario": "UMi",
        "gpu_channel_generation": True,
        "mobility_execution": "host canonicalization + GPU LSP/CIR generation",
        "canonical_domain": "union of original-cluster physical site service hexagons",
        "n_site": N_SITES,
        "n_cell": N_CELLS,
        "n_ut": args.n_ut,
        "n_tti": args.n_tti,
        "tti_duration_s": float(TTI_DURATION_S),
        "simulated_duration_s": float(args.n_tti * TTI_DURATION_S),
        "active_sector_ue_links_per_tti": N_CELLS * args.n_ut,
        "site_ue_lsp_links_per_tti": N_SITES * args.n_ut,
        "lsp_mode": args.lsp_mode,
        "seed": args.seed,
        "motion_plan": "seeded-random headings; all outer physical service edges covered",
        "outer_service_edges_covered": int(len(np.unique(outer_edge_ids))),
        "min_heading_degrees": float(np.min(heading_degrees)),
        "max_heading_degrees": float(np.max(heading_degrees)),
        "minimum_planned_virtual_site_clearance_m": float(np.min(clearances)),
        "expected_wrap_event_count": int(np.sum(expected_wrap_counts)),
        "native_wrap_event_count": int(np.sum(actual_wrap_counts)),
        "max_native_vs_expected_location_error_m": max_location_error,
        "max_virtual_distance_error_m": max_distance_error,
        "max_pathloss_formula_error_db": max_pathloss_error,
        "initial_cluster_fingerprint": initial_cluster_hash,
        "final_cluster_fingerprint": final_cluster_hash,
        "small_scale_cluster_ray_state_preserved": small_scale_preserved,
        "elapsed_wall_time_s": elapsed_s,
        "throughput_tti_per_s": args.n_tti / elapsed_s,
    }
    with (output_dir / "validation_summary.json").open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, sort_keys=True)
        summary_file.write("\n")

    print("GPU wrap-around validation passed.")
    print(
        f"  seam events: {summary['native_wrap_event_count']} (one per UE), "
        f"max location error: {max_location_error:.6g} m"
    )
    print(
        f"  max virtual d2d/d3d error: {max_distance_error:.6g} m, "
        f"max UMi LOS PL error: {max_pathloss_error:.6g} dB"
    )
    print(
        f"  small-scale cluster/ray state preserved: {small_scale_preserved}; "
        f"elapsed: {elapsed_s:.2f} s ({args.n_tti / elapsed_s:.2f} TTI/s)"
    )
    print(f"  artifacts: {output_dir}")


if __name__ == "__main__":
    main()
