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

"""Offline EESM beta fitting against measured AWGN support."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from .curves import effective_sinr, interpolate_bler, reconstruct_curve
from .tables import CurveRecord, _digest, _json_value, read_awgn, write_json


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    channel_id: str
    channel_seed: int
    split: str
    cbs_role: str
    curve: CurveRecord
    sinr_linear: tuple[float, ...]
    errors: int
    trials: int
    physical_code_blocks: int

    def __post_init__(self) -> None:
        if not isinstance(self.channel_id, str) or not self.channel_id:
            raise ValueError("calibration bin requires explicit channel identity")
        if type(self.channel_seed) is not int or not 0 <= self.channel_seed < 2**63:
            raise ValueError("calibration bin channel seed is invalid")
        if self.split not in ("train", "validation", "test") or self.cbs_role not in (
            "fit",
            "heldout",
        ):
            raise ValueError("calibration bin split/CBS role is invalid")
        if not isinstance(self.curve, CurveRecord):
            raise TypeError("calibration bin requires an exact measured AWGN curve")
        if self.curve.bler != reconstruct_curve(
            self.curve.snr_db, self.curve.n_errors, self.curve.n_trials
        ):
            raise ValueError("calibration AWGN probabilities disagree with raw counts")
        if (
            type(self.errors) is not int
            or type(self.trials) is not int
            or self.trials <= 0
            or not 0 <= self.errors <= self.trials
        ):
            raise ValueError("calibration raw CB counts are invalid")
        if (
            type(self.physical_code_blocks) is not int
            or self.physical_code_blocks <= 0
            or self.trials % self.physical_code_blocks
        ):
            raise ValueError("CB counts must preserve full physical transport batches")
        sinr = tuple(self.sinr_linear)
        if not sinr or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in sinr
        ):
            raise ValueError(
                "calibration SINR must be explicit finite nonnegative linear values"
            )
        object.__setattr__(self, "sinr_linear", tuple(float(v) for v in sinr))

    @property
    def digest(self):
        encoded = json.dumps(
            _json_value(self), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class ObjectiveResult:
    loss: float
    used: int
    censored: int


@dataclass(frozen=True, slots=True)
class BetaFit:
    beta_linear: float
    objective: float
    used: int
    censored: int
    boundary_seeking: bool
    selected_bin_ids: tuple[str, ...]


def eq5_objective(beta_linear: float, bins) -> ObjectiveResult:
    """Mean squared log10-CB-BLER mismatch with Jeffreys raw observations.

    Counts are CB outcomes, not TB outcomes or averaged channel realizations.
    Tail coordinates are counted as censored, never clipped/extrapolated.
    Completion/publication must separately verify source-bound sample parents.
    """
    beta = float(beta_linear)
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    terms = []
    censored = 0
    for item in bins:
        if not isinstance(item, CalibrationBin):
            raise TypeError("Eq5 requires typed raw calibration bins")
        effective = effective_sinr(item.sinr_linear, beta)
        query = 10 * math.log10(effective) if effective > 0 else -math.inf
        if not item.curve.snr_db[0] <= query <= item.curve.snr_db[-1]:
            censored += 1
            continue
        predicted = interpolate_bler(item.curve.snr_db, item.curve.bler, query)
        observed = (item.errors + 0.5) / (item.trials + 1.0)
        terms.append((math.log10(observed) - math.log10(predicted)) ** 2)
    return ObjectiveResult(
        math.fsum(terms) / len(terms) if terms else math.inf, len(terms), censored
    )


def _training_bins(bins):
    bins = tuple(bins)
    if not bins or any(
        not isinstance(b, CalibrationBin) or b.split != "train" or b.cbs_role != "fit"
        for b in bins
    ):
        raise ValueError("beta training requires fitting bins, never held-out samples")
    families = {
        (b.curve.key.mcs_table, b.curve.key.mcs, b.curve.key.layers) for b in bins
    }
    if len(families) != 1:
        raise ValueError("one beta fit cannot mix MCS or rank families")
    return bins


def continuous_fit(bins, *, beta_bounds=(0.02, 1000.0), scan_points=401):
    """Globally scan and locally refine, preserving every training bin."""
    from scipy.optimize import minimize_scalar

    bins = _training_bins(bins)
    low, high = tuple(float(v) for v in beta_bounds)
    if (
        not bins
        or not math.isfinite(low)
        or not math.isfinite(high)
        or not 0 < low < high
        or type(scan_points) is not int
        or scan_points < 3
    ):
        raise ValueError(
            "continuous beta fit requires bins and valid finite search bounds"
        )
    log_low, log_high = math.log(low), math.log(high)
    logs = [
        log_low + (log_high - log_low) * i / (scan_points - 1)
        for i in range(scan_points)
    ]
    trace = []
    for value in logs:
        beta = math.exp(value)
        result = eq5_objective(beta, bins)
        if result.censored or result.used != len(bins):
            raise ValueError(
                "candidate-dependent measured support is forbidden; retain every bin"
            )
        trace.append(
            dict(
                beta_linear=beta,
                loss=result.loss,
                used=result.used,
                censored=result.censored,
            )
        )
    best = min(range(scan_points), key=lambda i: (trace[i]["loss"], i))

    def objective(value):
        result = eq5_objective(math.exp(value), bins)
        if result.censored or result.used != len(bins):
            raise ValueError(
                "continuous refinement encountered candidate-dependent support"
            )
        return result.loss

    best_log = logs[best]
    if best not in (0, scan_points - 1):
        refined = minimize_scalar(
            objective,
            method="bounded",
            bounds=(logs[best - 1], logs[best + 1]),
            options=dict(xatol=1e-12, maxiter=300),
        )
        if not refined.success or not math.isfinite(refined.fun):
            raise RuntimeError("continuous beta refinement did not converge")
        best_log = float(refined.x)
    beta = math.exp(best_log)
    details = eq5_objective(beta, bins)
    margin = 0.01 * (log_high - log_low)
    return BetaFit(
        beta_linear=beta,
        objective=details.loss,
        used=details.used,
        censored=details.censored,
        boundary_seeking=best_log <= log_low + margin or best_log >= log_high - margin,
        selected_bin_ids=tuple(sorted(item.digest for item in bins)),
    ), trace


def fit_beta_table(bins, *, channel, beta_bounds=(0.02, 1000.0)):
    """Fit 28 ordered MCS records; never publish an incomplete beta family."""

    if channel not in ("tdl-a", "uma"):
        raise ValueError("choose tdl-a or the single shared uma calibration")
    bins = tuple(bins)
    if {item.curve.key.mcs for item in bins if item.split == "train"} != set(range(28)):
        raise ValueError("a consumer beta table requires all 28 MCS training families")
    if any(item.curve.key.layers != 1 for item in bins):
        raise ValueError(
            "scalar reference beta calibration is SISO; no rank transfer validation is claimed"
        )
    records = []
    diagnostics = []
    for mcs in range(28):
        family = [item for item in bins if item.curve.key.mcs == mcs]
        training = [item for item in family if item.split == "train"]
        fit, _ = continuous_fit(training, beta_bounds=beta_bounds, scan_points=129)
        if fit.boundary_seeking:
            raise ValueError(
                f"MCS {mcs} fit is boundary-seeking; broaden the measurements"
            )
        records.append(dict(mcs_table=2, mcs=mcs, beta_linear=fit.beta_linear))
        heldout = [item for item in family if item.split == "validation"]
        validation = eq5_objective(fit.beta_linear, heldout) if heldout else None
        diagnostics.append(
            dict(
                mcs=mcs,
                objective=fit.objective,
                used=fit.used,
                validation_used=validation.used if validation else 0,
                validation_censored=validation.censored if validation else 0,
                validation_rmse=math.sqrt(validation.loss)
                if validation and validation.used
                else None,
            )
        )
    return dict(
        schema_version=1,
        mcs_table=2,
        model="scalar_eesm",
        records=records,
        kind="phy_abs_uma_scalar_beta_table"
        if channel == "uma"
        else "py6g-phy-abs-beta",
        condition_id="uma_isd500_tilt6" if channel == "uma" else "tdl_a",
        production_eligible=False,
        status="native_calibration_not_full_campaign_qualification",
        validation=dict(status="diagnostic", per_mcs=diagnostics),
    )


def calibration_config(mcs, prbs, symbols=13):
    """Native SISO/30-kHz/RV0 allocation, retaining its actual waveform budget."""
    from aerial_lls.pusch.config_catalog import gentv_cfg_row, gentv_manifest
    from aerial_lls.pusch.gentv_config import PuschConfigBuilder

    row = replace(gentv_cfg_row(7201), mcs=mcs, Nrb=prbs, Nsym=symbols)
    config = PuschConfigBuilder(gentv_manifest(7201)).resolve(row)
    return replace(
        config,
        carrier=replace(config.carrier, tx_antennas=1),
        channel=replace(config.channel, input_antennas=1, output_antennas=1),
        precoding_enabled=False,
        normalize_power_over_layers=False,
        receiver=replace(
            config.receiver,
            irc_enabled=False,
            ldpc_max_iterations=8,
            ldpc_max_iterations_per_ue=8,
        ),
    )


def select_calibration_configs(curves, *, prbs=None, symbols=13):
    """Choose one native allocation per MCS using exact CBS, never nearest CBS."""
    from .tables import key_from_pusch

    candidates = tuple(prbs) if prbs is not None else tuple(range(24, 274))
    configs = []
    for mcs in range(28):
        for width in candidates:
            config = calibration_config(mcs, width, symbols)
            curve = curves.get(key_from_pusch(config))
            if curve is not None and _calibration_signature(config) == dict(
                curve.signature
            ):
                configs.append(config)
                break
        else:
            raise ValueError(
                f"missing matching native calibration AWGN key/rate-matching budget for MCS {mcs}; "
                "generate its native data-RE budget (144 RE/PRB for 13 symbols) first"
            )
    return tuple(configs)


def _calibration_signature(config):
    coding = config.coding
    unit = config.allocation.layers * coding.modulation_order
    short, remainder = divmod(coding.rate_matched_bits // unit, coding.code_blocks)
    return dict(e_min=unit * short, e_max=unit * (short + bool(remainder)))


def measure_calibration_profile(
    config,
    curve,
    *,
    channel,
    channel_seed,
    split,
    snr_db,
    trials=128,
    device="cuda:0",
    seed=20261003,
    delay_spread_ns=30.0,
):
    """Measure a fixed fading realization and pair it with its exact AWGN key."""
    from .measurement import PreparedNativeTrial
    from .tables import key_from_pusch

    if key_from_pusch(config) != curve.key:
        raise ValueError("channel allocation does not match the AWGN five-field key")
    if _calibration_signature(config) != dict(curve.signature):
        raise ValueError(
            "calibration rate-matching budget differs from the measured AWGN curve; "
            "generate the native allocation's AWGN curve first"
        )
    if type(trials) is not int or trials <= 0:
        raise ValueError("transport trials must be positive")
    if channel == "tdl-a":
        from .tdl import TdlAProfile, generate_tdl_a_parent

        parent = generate_tdl_a_parent(
            config,
            TdlAProfile(delay_spread_ns),
            channel_seed=channel_seed,
            device=device,
        )
        cfr = parent.genie_cfr(config)
        kwargs = dict(tdl_config=parent.channel_config, tdl_matrix=parent.matrix)
    elif channel == "uma":
        from .uma import UMA_REFERENCE, generate_uma_parent, sample_serving_link

        condition = UMA_REFERENCE
        geometry = sample_serving_link(condition, geometry_seed=channel_seed)
        parent = generate_uma_parent(
            condition, geometry, channel_seed=channel_seed, device=device
        )
        cfr = parent.native_cfr(config)
        kwargs = {}
    else:
        raise ValueError("choose tdl-a or uma")
    bins, observations = [], []
    mode = "eager" if torch.device(device).type == "cpu" else "graph"
    for ordinal, snr in enumerate(snr_db):
        if channel == "tdl-a":
            kwargs["tdl_config"] = replace(parent.channel_config, snr_db=float(snr))
        trial = PreparedNativeTrial(
            config, cfr, noise_variance=10 ** (-snr / 10), numerical_mode=mode, **kwargs
        )
        errors = counts = 0
        sinr = None
        try:
            for index in range(trials):
                coordinate = (
                    seed,
                    channel,
                    channel_seed,
                    delay_spread_ns,
                    curve.key,
                    ordinal,
                    index,
                )
                trial_seed = int(_digest(coordinate)[:16], 16) % 2**63
                result = trial.run(trial_seed)
                errors += result["counts"]["errors"]
                counts += result["counts"]["trials"]
                sinr = tuple(
                    value for row in result["post_eq_rb_sinr_linear"] for value in row
                )
        finally:
            trial.close()
        item = CalibrationBin(
            channel_id=parent.digest,
            channel_seed=channel_seed,
            split=split,
            cbs_role="fit",
            curve=curve,
            sinr_linear=sinr,
            errors=errors,
            trials=counts,
            physical_code_blocks=config.coding.code_blocks,
        )
        bins.append(item)
        observations.append(
            dict(
                key=asdict(curve.key),
                channel_seed=channel_seed,
                split=split,
                snr_db=snr,
                sinr_linear=sinr,
                errors=errors,
                trials=counts,
                physical_code_blocks=config.coding.code_blocks,
                channel_parent=parent.report(),
                native_rate_matched_bits=config.coding.rate_matched_bits,
                awgn_rate_matching=dict(curve.signature),
            )
        )
    return bins, observations


def _validate_calibration_outputs_and_counts(
    output, evidence, awgn, channels, validation_channels, trials
) -> None:
    """Validate distinct create-only output paths and positive channel and trial counts in their existing order."""
    if evidence is not None and evidence.absolute() in (
        output.absolute(),
        Path(awgn).absolute(),
    ):
        raise ValueError(
            "measurement report must be separate from AWGN and beta tables"
        )
    if any(
        (
            path.exists() or path.is_symlink()
            for path in (output, evidence)
            if path is not None
        )
    ):
        raise FileExistsError("use new beta and measurement output paths")
    if any(
        (
            type(value) is not int or value <= 0
            for value in (channels, validation_channels, trials)
        )
    ):
        raise ValueError("channel and trial counts must be positive")


def _retain_calibration_bins(bins, split, all_bins, excluded):
    """Retain all validation bins and supported training bins, accumulating excluded training tails."""
    for item in bins:
        # Retain one fixed training set throughout the beta scan; report excluded tails.
        supported = all(
            (eq5_objective(beta, (item,)).used == 1 for beta in (0.02, 1000.0))
        )
        if split == "validation" or supported:
            all_bins.append(item)
        else:
            excluded += 1
    return excluded


def _require_calibration_training_support(
    all_bins, evidence, channel, measurements, excluded, curve
) -> None:
    """Require this MCS training support and preserve its optional measurement-only failure report."""
    if not any(
        (
            item.split == "train" and item.curve.key.mcs == curve.key.mcs
            for item in all_bins
        )
    ):
        if evidence is not None:
            write_json(
                evidence,
                dict(
                    schema_version=1,
                    channel=channel,
                    status="insufficient_awgn_support",
                    observations=measurements,
                    excluded_training_tail_bins=excluded,
                ),
            )
        raise ValueError(
            f"MCS {curve.key.mcs} has no supported training bins; "
            "regenerate AWGN with wider measured SNR support"
        )


def _fit_and_publish_calibration_table(
    output, evidence, channel, measurements, excluded, all_bins, awgn
):
    """Write requested diagnostics, fit beta coefficients, and publish the original consumer table."""
    # Optional diagnostics are not a required consumer artifact.
    if evidence is not None:
        write_json(
            evidence,
            dict(
                schema_version=1,
                channel=channel,
                observations=measurements,
                excluded_training_tail_bins=excluded,
            ),
        )
    table = fit_beta_table(all_bins, channel=channel)
    table["source"] = dict(
        awgn_file=Path(awgn).name,
        measurement_channel="PUSCH",
        precision="fp64",
        decoder_iterations=8,
    )
    if evidence is not None:
        table["source"]["measurements_file"] = str(evidence)
    if channel == "uma":
        table["shared_calibration_approximation"] = (
            "500m ISD / 6deg; other deployments not revalidated"
        )
    write_json(output, table)
    return table


def calibrate(
    output,
    *,
    awgn,
    channel,
    prbs=None,
    symbols=13,
    channels=8,
    validation_channels=4,
    trials=128,
    seed=20261003,
    device="cuda:0",
    report=None,
):
    """Measure, fit, and publish one channel beta JSON in a single invocation."""
    from .tables import key_from_pusch

    output = Path(output)
    evidence = Path(report) if report is not None else None
    _validate_calibration_outputs_and_counts(
        output=output,
        evidence=evidence,
        awgn=awgn,
        channels=channels,
        validation_channels=validation_channels,
        trials=trials,
    )
    curves = read_awgn(Path(awgn))
    configs = select_calibration_configs(curves, prbs=prbs, symbols=symbols)
    all_bins, measurements, excluded = [], [], 0
    for config in configs:
        curve = curves[key_from_pusch(config)]
        indices = {
            min(range(len(curve.bler)), key=lambda i: abs(curve.bler[i] - target))
            for target in (0.9, 0.7, 0.5, 0.3, 0.1)
        }
        snr = tuple(curve.snr_db[i] for i in sorted(indices))
        for split, count, offset in (
            ("train", channels, 0),
            ("validation", validation_channels, channels),
        ):
            for index in range(count):
                for delay in (30.0, 100.0) if channel == "tdl-a" else (30.0,):
                    bins, points = measure_calibration_profile(
                        config,
                        curve,
                        channel=channel,
                        channel_seed=seed + offset + index,
                        split=split,
                        snr_db=snr,
                        trials=trials,
                        device=device,
                        seed=seed,
                        delay_spread_ns=delay,
                    )
                    measurements.extend(points)
                    excluded = _retain_calibration_bins(
                        bins=bins, split=split, all_bins=all_bins, excluded=excluded
                    )
        _require_calibration_training_support(
            all_bins=all_bins,
            evidence=evidence,
            channel=channel,
            measurements=measurements,
            excluded=excluded,
            curve=curve,
        )
        print(f"measured {channel}, MCS {curve.key.mcs}", flush=True)
    # Optional diagnostics are not a required consumer artifact.
    return _fit_and_publish_calibration_table(
        output=output,
        evidence=evidence,
        channel=channel,
        measurements=measurements,
        excluded=excluded,
        all_bins=all_bins,
        awgn=awgn,
    )
