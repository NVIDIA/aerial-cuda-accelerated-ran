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

"""Probe three native AWGN curves without replacing tables or recalibrating.

Counts and confidence intervals are diagnostics, not a full-envelope release
gate. The existing donor budgets use 142 data RE per PRB and standard Table 2
(internal LLS table 1). Expose one assigned GPU through CUDA_VISIBLE_DEVICES.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from scipy.stats import beta

from aerial_lls.package_data import resource_spec
from aerial_lls.phy_abstraction import CurveKey, load_bundle
from aerial_lls.phy_abstraction.awgn import (
    AwgnCodingSpec,
    _AccountingBudget,
    awgn_numerical_source_digest,
    measure_curve,
)
from aerial_lls.pusch.config import _derive_coding


def binomial_interval(errors: int, trials: int) -> tuple[float, float]:
    """Two-sided 95% Clopper--Pearson interval, including boundary counts."""
    if type(errors) is not int or type(trials) is not int:
        raise TypeError("raw binomial counts must be built-in integers")
    if trials <= 0 or not 0 <= errors <= trials:
        raise ValueError("counts must satisfy 0 <= errors <= positive trials")
    lower = 0.0 if errors == 0 else float(beta.ppf(0.025, errors, trials - errors + 1))
    upper = (
        1.0 if errors == trials else float(beta.ppf(0.975, errors + 1, trials - errors))
    )
    return lower, upper


def select_snr_support(snr_db, bler):
    """Select up to five existing support points near the donor waterfall."""
    indices = {
        min(range(len(snr_db)), key=lambda i: abs(bler[i] - target))
        for target in (0.9, 0.7, 0.5, 0.3, 0.1)
    }
    return tuple(snr_db[i] for i in sorted(indices))


def make_specs(bundle, *, trials=4096, numerical_mode="graph"):
    source_digest = awgn_numerical_source_digest()
    bundle_digest = resource_spec("awgn_curves.json").sha256
    specs = []
    for mcs, prbs, layers in ((0, 1, 1), (10, 1, 1), (27, 144, 2)):
        budget = _AccountingBudget(prbs, 142 * prbs, layers)
        coding = _derive_coding({"mcsTable": 1, "mcsIndex": mcs, "rvIndex": 0}, budget)
        key = CurveKey(
            mcs_table=2,
            mcs=mcs,
            layers=layers,
            base_graph=coding.base_graph,
            cbs=coding.code_block_payload_size,
        )
        reference = bundle.curves[key]
        spec = AwgnCodingSpec(
            coding=coding,
            key=key,
            rb_size=prbs,
            data_resource_elements=budget.data_resource_elements,
            layers=layers,
            profile_id="lls-compatibility-smoke-v1",
            snr_db=select_snr_support(reference.snr_db, reference.bler),
            seed_epoch=20261003,
            replicas_per_batch=16,
            target_errors=trials + 1,
            max_trials=trials,
            timeout_seconds=120.0,
            source_digest=source_digest,
            bundle_digest=bundle_digest,
            numerical_mode=numerical_mode,
            decoder_iterations=8,
        )
        if spec.rate_match_signature != tuple(
            reference.signature[f] for f in ("e_min", "e_max")
        ):
            raise ValueError(
                "smoke budget differs from the measured donor rate matching"
            )
        specs.append(spec)
    return tuple(specs)


def compare_point(snr, native_errors, native_trials, donor_errors, donor_trials):
    native_interval = binomial_interval(native_errors, native_trials)
    donor_interval = binomial_interval(donor_errors, donor_trials)
    native_bler, donor_bler = native_errors / native_trials, donor_errors / donor_trials
    return dict(
        snr_db=snr,
        native_errors=native_errors,
        native_trials=native_trials,
        donor_errors=donor_errors,
        donor_trials=donor_trials,
        native_bler=native_bler,
        donor_bler=donor_bler,
        absolute_bler_difference=abs(native_bler - donor_bler),
        native_95pct_interval=native_interval,
        donor_95pct_interval=donor_interval,
        intervals_overlap=max(native_interval[0], donor_interval[0])
        <= min(native_interval[1], donor_interval[1]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=("eager", "graph"), default="graph")
    parser.add_argument("--trials", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; retain previous measurements")
    bundle = load_bundle()
    results = []
    for spec in make_specs(bundle, trials=args.trials, numerical_mode=args.mode):
        report = measure_curve(spec, args.device)
        if report["status"] != "complete":
            raise RuntimeError("bounded AWGN probe timed out; no completion claim")
        reference = bundle.curves[spec.key]
        donor = dict(zip(reference.snr_db, zip(reference.n_errors, reference.n_trials)))
        points = [
            compare_point(snr, error, trial, *donor[snr])
            for snr, error, trial in zip(
                report["curve"]["snr_db"],
                report["curve"]["n_errors"],
                report["curve"]["n_trials"],
                strict=True,
            )
        ]
        results.append(
            dict(key=asdict(spec.key), measurement=report, comparison=points)
        )
        print(json.dumps(dict(key=asdict(spec.key), comparison=points)), flush=True)
    document = dict(
        schema_version=1,
        kind="lls.phy-abstraction.compatibility-smoke",
        status="complete",
        interpretation="diagnostic_only_not_full_envelope_validation",
        tables_modified=False,
        results=results,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(document, output, sort_keys=True, allow_nan=False, indent=2)
        output.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
