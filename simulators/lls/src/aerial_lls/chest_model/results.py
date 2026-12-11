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

"""Canonical v2 campaign results and strict archive validation.

All families use the same raw-energy envelope. Earlier experimental v1/v3
execution formats are intentionally not accepted. Archives validate the saved
producer hashes, without requiring equality with the installed implementation.
A summary lacks the evidence needed to recompute drop statistics and must be
explicitly requested with ``summary=True``; it can never pass full validation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from .config import DMRS_ESTIMATORS, CampaignConfig, CampaignGroup, canonical
from .statistics import summarize_drop_statistics

SCHEMA = "lls.chest-campaign.v2"


def _number(value, name, *, positive=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(f"invalid campaign {name}")
    return value


def _count(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"invalid campaign {name}")
    return value


def validate_row(row: dict[str, Any], family: str, config: CampaignConfig) -> None:
    """Validate one native raw record before aggregation or checkpoint reuse."""
    if family not in ("srs", "dmrs", "csirs"):
        raise ValueError("unsupported campaign family")
    coordinate = json.loads(row["key"])
    if canonical(coordinate) != row["key"] or coordinate["family"] != family:
        raise ValueError("noncanonical raw coordinate")
    if type(row["drop"]) is not int or row["drop"] not in range(config.drops):
        raise ValueError("invalid independent drop coordinate")
    if type(row["snr_db"]) not in (int, float) or row["snr_db"] not in config.snr_db:
        raise ValueError("invalid raw SNR coordinate")
    for name in ("reference_energy", "measured_noise_power", "received_pilot_power"):
        _number(row[name], name, positive=True)
    for name in ("error_energy", "clean_nmse_linear"):
        _number(row[name], name)
    _count(row["pilot_sample_count"], "pilot_sample_count")
    _validate_row_budget(row, coordinate, family, config)
    if getattr(config, "snr_reference", "received") == "received" and not math.isclose(
        row["received_pilot_power"], 1.0, rel_tol=1e-5, abs_tol=0.0
    ):
        raise ValueError("received pilot power was not normalized")
    if family == "dmrs":
        _number(row["data_reference_energy"], "data_reference_energy", positive=True)
        for name in ("data_error_energy", "data_clean_nmse_linear"):
            _number(row[name], name)
        _count(row["data_sample_count"], "data_sample_count")
    elif any(name.startswith("data_") for name in row):
        raise ValueError("data metric is only defined for DMRS")


def _validate_row_budget(row, coordinate, family, config):
    slots = getattr(config, "slots_per_drop", 1)
    if family == "srs":
        expected_pilots = 816 * coordinate["bs_rx"] * slots
        expected_measurements = (
            68 * coordinate["bs_rx"] * coordinate["cyclic_shifts"] * slots
        )
        if (
            _count(row["measurement_sample_count"], "measurement_sample_count")
            != expected_measurements
        ):
            raise ValueError(
                "SRS measurement sample count disagrees with physical PRG/UE budget"
            )
    elif family == "dmrs":
        expected_pilots = (
            6
            * config.resource_blocks
            * len(coordinate["symbols"])
            * coordinate["bs_rx"]
        )
    else:
        expected_pilots = config.resource_blocks * coordinate["ue_rx"]
    if row["pilot_sample_count"] != expected_pilots:
        raise ValueError("pilot sample count disagrees with physical RE/Rx budget")


def _statistics(
    rows: list[dict[str, Any]], config: CampaignConfig, prefix: str = ""
) -> dict[str, Any]:
    return summarize_drop_statistics(
        [
            dict(
                error_energy=r[prefix + "error_energy"],
                reference_energy=r[prefix + "reference_energy"],
            )
            for r in rows
        ],
        seed=(4410 + config.seed) % 2**63,
        bootstrap_replicates=config.bootstrap_replicates,
    )


def _aggregate_point(rows, snr, config):
    rows = sorted(rows, key=lambda r: r["drop"])
    if [r["drop"] for r in rows] != list(range(config.drops)):
        raise ValueError("aggregate requires each independent drop exactly once")
    errors = math.fsum(r["error_energy"] for r in rows)
    reference = math.fsum(r["reference_energy"] for r in rows)
    count = sum(r["pilot_sample_count"] for r in rows)
    noise = math.fsum(r["measured_noise_power"] * r["pilot_sample_count"] for r in rows)
    signal = math.fsum(
        r["received_pilot_power"] * r["pilot_sample_count"] for r in rows
    )
    clean = math.fsum(r["clean_nmse_linear"] * r["reference_energy"] for r in rows)
    point = dict(
        input_snr_db=snr,
        statistics=_statistics(rows, config),
        per_drop=rows,
        error_energy=errors,
        reference_energy=reference,
        clean_error_energy=clean,
        clean_nmse_linear=clean / reference,
        measured_rx_snr_db=10 * math.log10(signal / noise),
        noise_energy=noise,
        signal_energy=signal,
        pilot_sample_count=count,
        drop_count=len(rows),
        **(
            {
                "measurement_sample_count": sum(
                    r["measurement_sample_count"] for r in rows
                )
            }
            if "measurement_sample_count" in rows[0]
            else {}
        ),
    )
    if "data_error_energy" in rows[0]:
        data_reference = math.fsum(r["data_reference_energy"] for r in rows)
        data_clean = math.fsum(
            r["data_clean_nmse_linear"] * r["data_reference_energy"] for r in rows
        )
        point.update(
            data_symbol_statistics=_statistics(rows, config, "data_"),
            data_error_energy=math.fsum(r["data_error_energy"] for r in rows),
            data_reference_energy=data_reference,
            data_clean_error_energy=data_clean,
            data_clean_nmse_linear=data_clean / data_reference,
            data_sample_count=sum(r["data_sample_count"] for r in rows),
        )
    return point


def aggregate_group(
    records: list[dict[str, Any]], config: CampaignConfig
) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for row in records:
        validate_row(row, json.loads(row["key"])["family"], config)
        grouped[row["key"], row["snr_db"]].append(row)
    tables = defaultdict(list)
    for (key, snr), rows in sorted(grouped.items()):
        point = _aggregate_point(rows, snr, config)
        tables[key].append(point)
    return [
        dict(
            coordinates=json.loads(key),
            points=sorted(points, key=lambda p: p["input_snr_db"]),
        )
        for key, points in sorted(tables.items())
    ]


def _same(actual, expected, path="result"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"{path} fields disagree")
        for name, value in expected.items():
            _same(actual[name], value, f"{path}.{name}")
    elif isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise ValueError(f"{path} length disagrees")
        for a, e in zip(actual, expected, strict=True):
            _same(a, e, path)
    else:
        _same_scalar(actual, expected, path)


def _same_scalar(actual, expected, path):
    if type(expected) is int:
        if type(actual) is not int or actual != expected:
            raise ValueError(f"{path} count disagrees")
    elif type(expected) is float:
        if (
            type(actual) not in (int, float)
            or not math.isfinite(actual)
            or not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=0.0)
        ):
            raise ValueError(f"{path} disagrees with raw energies")
    elif type(expected) is bool:
        if type(actual) is not bool or actual != expected:
            raise ValueError(f"{path} boolean disagrees")
    elif actual != expected:
        raise ValueError(f"{path} disagrees")


def _hashes(hashes):
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("nonempty implementation hashes are required")
    for name, value in hashes.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(value, str)
            or re.fullmatch(r"[0-9a-f]{64}", value) is None
        ):
            raise ValueError("invalid implementation SHA256")


def _profile_hashes(value):
    if isinstance(value, dict):
        for name, child in value.items():
            if name == "implementation_sha256":
                _hashes(child)
            else:
                _profile_hashes(child)
    elif isinstance(value, list):
        for child in value:
            _profile_hashes(child)


def validate_data_count(row, group, profiles):
    """Tie the DMRS diagnostic count to the native data RE mask in its profile."""
    if group.family != "dmrs":
        return
    coordinate = json.loads(row["key"])
    profile = next(
        p
        for p in profiles
        if p["estimator"] == coordinate["estimator"]
        and tuple(p["symbols_zero_based"]) == tuple(coordinate["symbols"])
    )
    expected = profile["data_RE_count"] * group.rx * group.parameter
    if row["data_sample_count"] != expected:
        raise ValueError("data sample count disagrees with actual native data RE mask")


def _without_hashes(value):
    if isinstance(value, dict):
        return {
            k: _without_hashes(v)
            for k, v in value.items()
            if k != "implementation_sha256"
        }
    if isinstance(value, list):
        return [_without_hashes(v) for v in value]
    return value


def validate_profiles(profiles, group, config):
    """Check saved receiver coordinates, retaining historical producer hashes."""
    if (
        not isinstance(profiles, list)
        or not profiles
        or any(not isinstance(p, dict) or not p for p in profiles)
    ):
        raise ValueError("nonempty receiver profile list is required")
    _profile_hashes(profiles)
    if group.family == "srs":
        _validate_srs_profile(profiles, group, config)
    elif group.family == "dmrs":
        _validate_dmrs_profiles(profiles, group, config)
    else:
        _validate_csirs_profile(profiles, group, config)


def _validate_srs_profile(profiles, group, config):
    from .srs import srs_profile

    expected = srs_profile(config, group.rx, group.parameter)[1]
    _same(
        _without_hashes(profiles),
        [_without_hashes(expected)],
        "SRS receiver profile",
    )


def _validate_dmrs_profiles(profiles, group, config):
    from .dmrs import ul_case

    expected = {
        (e, tuple(p)) for e in config.dmrs_estimators for p in config.dmrs_patterns
    }
    seen = set()
    for profile in profiles:
        key = (profile["estimator"], tuple(profile["symbols_zero_based"]))
        if key not in expected or key in seen:
            raise ValueError("DMRS receiver profile coverage mismatch")
        seen.add(key)
        for name in ("native_dmrs_parameters", "carrier", "allocation", "receiver"):
            if not isinstance(profile[name], dict) or not profile[name]:
                raise ValueError("complete native DMRS receiver profile is required")
        case = ul_case(group.parameter, key[1], key[0], config.resource_blocks)
        _same(
            profile["data_RE_count"],
            case.allocation.data_resource_elements,
            "DMRS profile.data_RE_count",
        )
        for name, values in (
            ("native_dmrs_parameters", asdict(case.dmrs)),
            ("allocation", asdict(case.allocation)),
            ("carrier", dict(asdict(case.carrier), fronthaul_uplink_ports=group.rx)),
        ):
            _same(_without_hashes(profile[name]), values, f"DMRS profile.{name}")
        _same(
            profile["receiver"]["channel_estimator"],
            DMRS_ESTIMATORS[key[0]],
            "DMRS profile.receiver.channel_estimator",
        )
        _same(profile["native_dmrs_symbol_indices"], "one-based", "DMRS symbol indices")
        _same(
            profile["normalize_power_over_layers"],
            case.normalize_power_over_layers,
            "DMRS layer power normalization",
        )
    if seen != expected:
        raise ValueError("incomplete DMRS receiver profile coverage")


def _validate_csirs_profile(profiles, group, config):
    if len(profiles) != 1:
        raise ValueError("CSI-RS receiver profile coverage mismatch")
    csi = profiles[0]["csirs"]
    for name, expected in dict(
        resource_blocks=config.resource_blocks,
        row=2,
        symbols_zero_based=[2],
        slot=1,
        density=1,
        cdm="none",
        ports=1,
        srs_received_snr_db=20,
        ue_rx=group.rx,
    ).items():
        _same(csi[name], expected, f"CSI-RS profile.{name}")
    # CSI-RS intentionally uses one sounding UE and its own BS panel.
    from dataclasses import replace

    from .srs import srs_profile

    sounding = replace(
        config,
        bs_rx=(group.parameter,),
        cyclic_shifts=(1,),
        srs_estimators=("mmse",),
        estimator_backend="eager",
    )
    expected = srs_profile(sounding, group.parameter, 1)[1]
    _same(
        _without_hashes(profiles[0]["srs"]),
        _without_hashes(expected),
        "CSI-RS sounding profile",
    )


def _validate_uma_link(row, profile):
    from dataclasses import asdict

    from aerial_lls.channel.uma import UmaArray, UmaConfig
    from aerial_lls.phy_abstraction.uma import (
        UMA_BORESIGHTS_DEG,
        UMA_REFERENCE,
        sample_serving_link,
    )

    saved = row["config"]
    if set(saved) != {f.name for f in fields(UmaConfig)}:
        raise ValueError("complete UMa realization configuration is required")
    values: dict[str, Any] = dict(
        saved,
        bs_array=UmaArray(**saved["bs_array"]),
        ue_array=UmaArray(**saved["ue_array"]),
    )
    uma = UmaConfig(**values)
    _number(row["pathloss_db"], "pathloss_db")
    if type(row["shadow_fading_db"]) not in (int, float) or not math.isfinite(
        row["shadow_fading_db"]
    ):
        raise ValueError("invalid shadow fading")
    _number(row["delay_spread_ns"], "delay_spread_ns", positive=True)
    actual = json.loads(json.dumps(asdict(uma)))
    fixed = profile["uma_fixed_configuration"]
    for key, expected in fixed.items():
        if key not in ("ue_height_m", "bs_pattern"):
            _same(actual[key], expected, f"UMa {key}")
    for key, expected in dict(
        carrier_frequency_hz=profile["carrier_frequency_hz"],
        sample_rate_hz=profile["sample_rate_hz"],
        fft_size=profile["fft_size"],
        bs_orientation_deg=profile["bs_orientation_deg"],
        velocity_mps=[profile["speed_kmph"] / 3.6, 0.0, 0.0],
    ).items():
        _same(actual[key], expected, f"UMa {key}")
    _same(actual["ue_xyz_m"][2], fixed["ue_height_m"], "UMa UE height")
    _same(actual["bs_array"]["pattern"], fixed["bs_pattern"], "UMa BS pattern")
    for key, expected in profile["rx_array"].items():
        _same(actual["bs_array"][key], expected, f"UMa BS array.{key}")
    geometry = sample_serving_link(
        UMA_REFERENCE, geometry_seed=row["seeds"]["geometry"]
    )
    angle = math.radians(UMA_BORESIGHTS_DEG[0] - UMA_BORESIGHTS_DEG[geometry.sector])
    x, y = geometry.ue_xyz_m[:2]
    expected = (
        x * math.cos(angle) - y * math.sin(angle),
        x * math.sin(angle) + y * math.cos(angle),
    )
    for value, target in zip(uma.ue_xyz_m[:2], expected, strict=True):
        if not math.isclose(value, target, rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError("UMa UE position disagrees with geometry seed")


def _validate_srs_link(row, config, rx, users, drop, profile, *, power_control=True):
    from .srs import study_seed

    expected_identity = hashlib.sha256(canonical(profile).encode()).hexdigest()
    for name, expected in dict(
        drop=drop,
        rx_antennas=rx,
        cyclic_shift_count=users,
        channel_model=config.channel_model,
        profile_id=expected_identity,
    ).items():
        _same(row[name], expected, f"SRS provenance.{name}")
    ue = row["ue"]
    if type(ue) is not int or ue not in range(users):
        raise ValueError("unexpected sounding UE coordinate")
    for name in ("channel", "geometry"):
        _same(
            row["seeds"][name],
            study_seed(config, name, drop=drop, ue=ue),
            f"SRS {name} seed",
        )
    entries = row["power_control"] if power_control else []
    if not isinstance(entries, list) or (
        power_control and len(entries) != config.slots_per_drop
    ):
        raise ValueError("SRS power control requires complete slot coverage")
    if (
        power_control
        and [e["slot"] for e in entries] != list(range(config.slots_per_drop))
    ) or any(type(e["slot"]) is not int for e in entries):
        raise ValueError("SRS power control slot coverage is invalid")
    for entry in entries:
        before = _number(
            entry["sounding_power_before"], "sounding_power_before", positive=True
        )
        scale = _number(entry["channel_scale"], "channel_scale", positive=True)
        after = _number(
            entry["sounding_power_after"], "sounding_power_after", positive=True
        )
        _same(
            scale,
            before**-0.5 if config.snr_reference == "received" else 1.0,
            "channel_scale",
        )
        if not math.isclose(
            after, before * scale**2, rel_tol=1e-5, abs_tol=0.0
        ) or not math.isclose(
            after,
            1.0 if config.snr_reference == "received" else before,
            rel_tol=1e-5,
            abs_tol=0.0,
        ):
            raise ValueError("sounding power disagrees with configured SNR reference")
    if config.channel_model in ("uma-nlos", "uma-los", "uma-o2i"):
        _validate_uma_link(row, profile)


def _validate_dmrs_condition(channel: dict[str, Any], config: CampaignConfig) -> None:
    if not config.channel_model.startswith("uma"):
        return
    realizations = [channel]
    if "physical_config" in channel:
        realizations.append(channel["physical_config"])
    for realized in realizations:
        _same(
            realized.get("building_penetration_loss"),
            0,
            "DMRS building penetration loss",
        )
        if config.channel_model == "uma":
            continue
        _same(realized["outdoor"], config.channel_model != "uma-o2i", "DMRS outdoor")
        _same(realized["los"], config.channel_model == "uma-los", "DMRS LOS")
        _same(realized["ue_xyz_m"][2], 1.5, "DMRS UE height")


def validate_metadata(
    row: dict[str, Any],
    group: CampaignGroup,
    config: CampaignConfig,
    profiles: list[dict[str, Any]],
) -> None:
    """Validate channel provenance without resampling propagation or running L1."""
    drop = row["drop"]
    if type(drop) is not int or drop not in range(config.drops):
        raise ValueError("invalid provenance drop coordinate")
    if group.family == "srs":
        links = row["links"]
        if (
            not isinstance(links, list)
            or len(links) != group.parameter
            or sorted(r["ue"] for r in links) != list(range(group.parameter))
        ):
            raise ValueError("SRS provenance requires every independent UE")
        for link in links:
            _validate_srs_link(
                link, config, group.rx, group.parameter, drop, profiles[0]
            )
    elif group.family == "csirs":
        from dataclasses import replace

        sounding = replace(
            config,
            bs_rx=(group.parameter,),
            cyclic_shifts=(1,),
            srs_estimators=("mmse",),
            estimator_backend="eager",
        )
        _validate_srs_link(
            row["channel"],
            sounding,
            group.parameter,
            1,
            drop,
            profiles[0]["srs"],
            power_control=False,
        )
        _same(row["srs_snr_db"], 20, "CSI-RS sounding SNR")
        if not row["csirs_time_seconds"] > row["srs_time_seconds"] >= 0:
            raise ValueError("CSI-RS must follow its SRS sounding")
    else:
        from .config import seed_for

        channel = row["channel"]
        for name, expected in dict(drop=drop, channel=config.channel_model).items():
            _same(channel[name], expected, f"DMRS provenance.{name}")
        for name in ("channel", "geometry"):
            _same(
                channel["seeds"][name],
                seed_for(config, name, channel=config.channel_model, drop=drop),
                f"DMRS {name} seed",
            )
        _validate_dmrs_condition(channel, config)


def _validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("unsupported chest campaign schema")
    content = {k: v for k, v in manifest.items() if k != "identity"}
    if (
        manifest.get("identity")
        != hashlib.sha256(canonical(content).encode()).hexdigest()
    ):
        raise ValueError("manifest identity disagrees with content hash")
    configuration = manifest["configuration"]
    if not isinstance(configuration, dict) or set(configuration) != {
        f.name for f in fields(CampaignConfig)
    }:
        raise ValueError("complete campaign configuration is required")
    config = CampaignConfig(**configuration)
    # Recreate declared radio semantics, never the installed producer hashes.
    for name, value in json.loads(canonical(config.manifest())).items():
        if name != "schema":
            _same(manifest[name], value, f"manifest.{name}")
    _hashes(manifest["implementation_sha256"])
    runtime = manifest["runtime"]
    if not isinstance(runtime, dict) or any(
        not isinstance(runtime.get(k), str) or not runtime[k]
        for k in ("python", "torch", "numpy", "device_type")
    ):
        raise ValueError("complete producer runtime identity is required")
    if runtime["device_type"] not in ("cpu", "cuda"):
        raise ValueError("unsupported producer device type")
    if runtime["device_type"] == "cuda" and (
        not runtime.get("cuda") or not runtime.get("gpu_models")
    ):
        raise ValueError("CUDA producer runtime identity is incomplete")
    _count(manifest["checkpoint_chunk_drops"], "checkpoint_chunk_drops")
    return config


def _validate_dispersion(dispersion, count, ratio):
    bounds = [
        dispersion["minimum"],
        *[dispersion["quantiles"][q] for q in ("p05", "p25", "p50", "p75", "p95")],
        dispersion["maximum"],
    ]
    for value in bounds:
        _number(value, "drop NMSE bound")
    mean = _number(dispersion["mean"], "mean drop NMSE")
    if bounds != sorted(bounds):
        raise ValueError("drop NMSE dispersion bounds disagree")
    _same(mean, min(max(mean, bounds[0]), bounds[-1]), "mean NMSE bounds")
    variance = (
        None
        if count == 1
        else _number(dispersion["sample_variance"], "sample variance")
    )
    _same(dispersion["sample_variance"], variance, "sample variance")
    _same(
        dispersion["sample_standard_deviation"],
        math.sqrt(variance) if variance is not None else None,
        "sample standard deviation",
    )
    if count == 1 or ratio == 0:
        _same(mean, ratio, "constant drop NMSE mean")
        _same(bounds, [ratio] * len(bounds), "constant drop NMSE bounds")
        _same(variance, 0.0 if count > 1 else None, "constant drop NMSE variance")


def _validate_uncertainty(u, count, ratio):
    _same(
        u["status"],
        "insufficient_drops" if count == 1 else "available",
        "uncertainty status",
    )
    relative_status = "available" if ratio else "undefined_zero_aggregate"
    _same(
        u["relative_sem_status"],
        "insufficient_drops" if count == 1 else relative_status,
        "relative SEM status",
    )
    _same(u["target_relative_sem"], 0.05, "target relative SEM")
    if count == 1:
        for key in (
            "delta_method_sem_linear",
            "relative_sem",
            "projected_sample_count_for_target_relative_sem",
            "bootstrap_ci_95_linear",
            "bootstrap_ci_95_db",
        ):
            _same(u[key], None, key)
        return
    sem = _number(u["delta_method_sem_linear"], "delta method SEM")
    relative = sem / ratio if ratio else None
    _same(u["relative_sem"], relative, "relative SEM")
    projection = count * (relative / 0.05) ** 2 if relative is not None else None
    _same(
        u["projected_sample_count_for_target_relative_sem"],
        projection,
        "projected drop count",
    )
    interval = u["bootstrap_ci_95_linear"]
    if not isinstance(interval, list) or len(interval) != 2:
        raise ValueError("bootstrap interval requires two bounds")
    for value in interval:
        _number(value, "bootstrap NMSE bound")
    if interval[0] > interval[1]:
        raise ValueError("bootstrap interval bounds are reversed")
    _same(
        u["bootstrap_ci_95_db"],
        [10 * math.log10(v) if v else None for v in interval],
        "bootstrap dB bounds",
    )
    if ratio == 0:
        _same(sem, 0.0, "zero-error SEM")
        _same(interval, [0.0, 0.0], "zero-error bootstrap interval")


def _validate_summary_point(point, config, coordinate):
    family = coordinate["family"]
    for name in ("drop_count", "pilot_sample_count"):
        _count(point[name], name)
    if point["drop_count"] != config.drops:
        raise ValueError("summary independent drop count disagrees")
    if family == "srs":
        pilots = 816 * coordinate["bs_rx"] * config.slots_per_drop
        measurements = (
            68
            * coordinate["bs_rx"]
            * coordinate["cyclic_shifts"]
            * config.slots_per_drop
        )
        _same(
            point["measurement_sample_count"],
            measurements * config.drops,
            "measurement_sample_count",
        )
    elif family == "dmrs":
        pilots = (
            6
            * config.resource_blocks
            * len(coordinate["symbols"])
            * coordinate["bs_rx"]
        )
    else:
        pilots = config.resource_blocks * coordinate["ue_rx"]
    _same(point["pilot_sample_count"], pilots * config.drops, "pilot_sample_count")
    for name in ("reference_energy", "signal_energy", "noise_energy"):
        _number(point[name], name, positive=True)
    for name in ("error_energy", "clean_error_energy", "clean_nmse_linear"):
        _number(point[name], name)
    _same(
        point["clean_nmse_linear"],
        point["clean_error_energy"] / point["reference_energy"],
        "clean_nmse_linear",
    )
    _same(
        point["measured_rx_snr_db"],
        10 * math.log10(point["signal_energy"] / point["noise_energy"]),
        "measured_rx_snr_db",
    )
    for prefix, statistic_name in (
        ("", "statistics"),
        *((("data_", "data_symbol_statistics"),) if family == "dmrs" else ()),
    ):
        error = _number(point[prefix + "error_energy"], prefix + "error_energy")
        reference = _number(
            point[prefix + "reference_energy"],
            prefix + "reference_energy",
            positive=True,
        )
        statistic = point[statistic_name]
        ratio = error / reference
        _same(statistic["aggregate_nmse_linear"], ratio, "aggregate_nmse_linear")
        _same(
            statistic["aggregate_nmse_db"],
            10 * math.log10(ratio) if ratio else None,
            "aggregate_nmse_db",
        )
        _same(statistic["sample_count"], config.drops, "sample_count")
        _same(statistic["status"], "finite" if ratio else "zero_error", "status")
        uncertainty = statistic["aggregate_uncertainty"]
        _validate_dispersion(statistic["per_drop_nmse_linear"], config.drops, ratio)
        _validate_uncertainty(uncertainty, config.drops, ratio)
        _same(
            uncertainty["bootstrap_seed"],
            (4410 + config.seed) % 2**63,
            "bootstrap_seed",
        )
        _same(
            uncertainty["bootstrap_replicates"],
            config.bootstrap_replicates,
            "bootstrap_replicates",
        )
    if family == "dmrs":
        _count(point["data_sample_count"], "data_sample_count")
        _number(point["data_clean_error_energy"], "data_clean_error_energy")
        _same(
            point["data_clean_nmse_linear"],
            point["data_clean_error_energy"] / point["data_reference_energy"],
            "data_clean_nmse_linear",
        )


def _validate_full_point(point, coordinate, snr, config, groups, profiles):
    rows = point["per_drop"]
    if not isinstance(rows, list) or len(rows) != config.drops:
        raise ValueError("raw independent drop coverage mismatch")
    key = canonical(coordinate)
    group = None
    if coordinate["family"] == "dmrs":
        group = next(
            g
            for g in groups.values()
            if g.family == "dmrs"
            and g.rx == coordinate["bs_rx"]
            and g.parameter == coordinate["layers"]
        )
    for row in rows:
        if row["key"] != key or row["snr_db"] != snr:
            raise ValueError("raw row disagrees with enclosing coordinate")
        validate_row(row, coordinate["family"], config)
        if group is not None:
            validate_data_count(row, group, profiles[group.name])
    _same(point, _aggregate_point(rows, snr, config), "point")


def _validate_result(result, *, summary):
    if not isinstance(result, dict):
        raise ValueError("campaign result must be an object")
    json.dumps(result, allow_nan=False)
    if summary != (result.get("summary_only") is True):
        raise ValueError(
            "summary validation must be explicitly requested for a marked summary"
        )
    config = _validate_manifest(result["manifest"])
    groups = {g.name: g for g in config.groups()}
    profiles = result["profiles"]
    if not isinstance(profiles, dict) or set(profiles) != set(groups):
        raise ValueError("receiver profile group coverage mismatch")
    for name, profile in profiles.items():
        validate_profiles(profile, groups[name], config)
    _validate_tables(result["tables"], config, groups, profiles, summary=summary)
    _validate_channel_drops(result, config, groups, profiles, summary=summary)


def _validate_tables(tables, config, groups, profiles, *, summary):
    expected = {canonical(c) for c in config.curve_coordinates()}
    seen = set()
    if not isinstance(tables, list):
        raise ValueError("campaign tables must be a list")
    for table in tables:
        key = canonical(table["coordinates"])
        if key not in expected or key in seen:
            raise ValueError("duplicate or unexpected curve coordinate")
        seen.add(key)
        _validate_table_points(table, config, groups, profiles, summary=summary)
    if seen != expected:
        raise ValueError("incomplete campaign curve coverage")


def _validate_table_points(table, config, groups, profiles, *, summary):
    points = table["points"]
    if not isinstance(points, list) or len(points) != len(config.snr_db):
        raise ValueError("incomplete campaign SNR coverage")
    snrs = set()
    for point in points:
        snr = point["input_snr_db"]
        if type(snr) not in (int, float) or snr not in config.snr_db or snr in snrs:
            raise ValueError("duplicate or unexpected campaign SNR")
        snrs.add(snr)
        if summary:
            if "per_drop" in point:
                raise ValueError("summary must not contain raw drops")
            _validate_summary_point(point, config, table["coordinates"])
        else:
            _validate_full_point(
                point, table["coordinates"], snr, config, groups, profiles
            )


def _validate_channel_drops(result, config, groups, profiles, *, summary):
    if summary:
        if "channel_drops" in result:
            raise ValueError("summary must not contain channel drops")
    else:
        metadata = result["channel_drops"]
        if not isinstance(metadata, dict) or set(metadata) != set(groups):
            raise ValueError("channel provenance group coverage mismatch")
        for name, records in metadata.items():
            if (
                not isinstance(records, list)
                or [r["drop"] for r in records] != list(range(config.drops))
                or any(type(r["drop"]) is not int for r in records)
            ):
                raise ValueError("channel provenance drop coverage mismatch")
            for record in records:
                validate_metadata(record, groups[name], config, profiles[name])


def validate_result(result: dict[str, Any], *, summary=False) -> None:
    """Validate a full portable archive, or an explicitly marked summary."""
    try:
        _validate_result(result, summary=summary)
    except (KeyError, TypeError, OverflowError, AttributeError) as error:
        raise ValueError(f"malformed campaign result: {error}") from error


def _reject_constant(value):
    raise ValueError(f"nonfinite JSON token {value}")


def read_result(path: Path | str, *, summary: bool = False) -> dict[str, Any]:
    """Read and validate an archive without running measurements.

    Args:
        path: Path to a saved campaign JSON archive.
        summary: Explicitly accept a summary lacking raw drops and provenance.

    Returns:
        The validated saved data, retaining its original manifest and identity.

    Raises:
        ValueError: The JSON, manifest or saved measurements are invalid.
    """
    result = json.loads(
        Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant
    )
    validate_result(result, summary=summary)
    return result


def write_results(
    result: dict[str, Any],
    output_dir: Path | str,
    *,
    overwrite: bool = False,
    summary: bool = False,
) -> dict[str, Path]:
    """Validate and publish through the shared artifact owner.

    Args:
        result: Full campaign data, or a summary when explicitly requested.
        output_dir: Destination directory for JSON, CSV and PNG/SVG artifacts.
        overwrite: Permit replacing existing artifacts after validation.
        summary: Write summary artifacts without creating a full results archive.

    Returns:
        Paths keyed by ``summary``, ``csv``, ``png`` and ``svg``; full archives
        also include ``json``.

    Raises:
        ValueError: The result is invalid or conflicts with an existing archive.
        FileExistsError: An output exists or another publisher owns the directory.
    """
    from .artifacts import write_results as publish

    return publish(result, output_dir, overwrite=overwrite, summary=summary)
