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

"""The public workflow publishes measured counts, not campaign contracts."""

import importlib
import json

import pytest


def test_installed_phy_tables_are_only_the_three_flat_consumer_files():
    from aerial_lls.package_data import resource_directory
    from aerial_lls.phy_abstraction import load_bundle

    directory = resource_directory("phy_abstraction")
    assert {path.name for path in directory.iterdir() if path.is_file()} == {
        "awgn_curves.json",
        "beta_tdl_a.json",
        "beta_uma.json",
    }
    assert len(load_bundle().curves) == 4807


def api():
    try:
        return importlib.import_module("aerial_lls.phy_abstraction.tables")
    except ModuleNotFoundError:
        pytest.fail("flat Aerial-SLS table interface is missing")


def workflow():
    try:
        return importlib.import_module("aerial_lls.phy_abstraction.workflow")
    except ModuleNotFoundError:
        pytest.fail("two-step PHY generation workflow is missing")


def document():
    return {
        "schema_version": 1,
        "kind": "py6g-phy-abs-awgn-curves",
        "mcs_table": 2,
        "estimator": {
            "name": "count-weighted-isotonic-jeffreys",
            "synthetic_points": False,
        },
        "curve_count": 1,
        "curves": [
            {
                "key": {
                    "mcs_table": 2,
                    "mcs": 0,
                    "layers": 1,
                    "base_graph": 2,
                    "cbs": 48,
                },
                "curve": {
                    "snr_db": [0.0, 2.0],
                    "n_errors": [8, 2],
                    "n_trials": [10, 10],
                },
                "provenance": {
                    "n_prb": 1,
                    "n_symbols": 13,
                    "n_dmrs_symbols": 1,
                    "qm": 2,
                    "n_code_blocks": 1,
                },
            }
        ],
    }


def test_flat_table_reconstructs_counts_without_manifest_or_index():
    curves = api().parse_awgn(document())
    curve = next(iter(curves.values()))
    assert curve.key.cbs == 48
    assert curve.bler == pytest.approx((8.5 / 11, 2.5 / 11))
    assert curve.signature == {"e_min": 284, "e_max": 284}


def test_prediction_bundle_accepts_the_same_flat_awgn_document():
    from aerial_lls.phy_abstraction import CurveBundle, CurveKey, code_block_bler

    bundle = CurveBundle.from_document(document())
    assert code_block_bler(
        bundle, CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=48), 1.0
    ) == pytest.approx(0.5)
    assert bundle.curves[
        CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=48)
    ].n_trials == (10, 10)


@pytest.mark.parametrize(
    "mutation", ["duplicate", "count", "snr", "trials", "errors", "provenance"]
)
def test_invalid_measurements_are_rejected(mutation):
    doc = document()
    if mutation == "duplicate":
        doc["curves"].append(doc["curves"][0])
        doc["curve_count"] = 2
    elif mutation == "count":
        doc["curve_count"] = 2
    elif mutation == "provenance":
        doc["curves"][0].pop("provenance")
    else:
        field, value = {
            "snr": ("snr_db", [2.0, 0.0]),
            "trials": ("n_trials", [0, 10]),
            "errors": ("n_errors", [11, 2]),
        }[mutation]
        doc["curves"][0]["curve"][field] = value
    with pytest.raises((ValueError, TypeError)):
        api().parse_awgn(doc)


def test_installed_flat_bank_keeps_all_measurements_but_runtime_rank_is_not_expanded():
    from aerial_lls.package_data import resource_path
    from aerial_lls.phy_abstraction import load_bundle

    curves = api().read_awgn(resource_path("awgn_curves.json"))
    assert len(curves) == 6899
    assert {key.layers for key in curves} == {1, 2, 3, 4}
    bundle = load_bundle()
    assert len(bundle.curves) == 4807
    assert {key.layers for key in bundle.curves} == {1, 2}
    assert api().read_beta(resource_path("beta_uma.json"))[0] == 1.0533802953832299
    assert api().read_beta(resource_path("beta_tdl_a.json"))[0] == 0.5881094014219229


def test_publish_is_create_only_and_contains_no_extra_runtime_files(tmp_path):
    target = tmp_path / "awgn_curves.json"
    api().write_json(target, document())
    with pytest.raises(FileExistsError):
        api().write_json(target, document())
    assert json.loads(target.read_text()) == document()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["awgn_curves.json"]


def test_generation_derives_key_and_coding_from_user_coordinates():
    specs = workflow().make_awgn_specs(
        mcs=(0, 10),
        prbs=(1,),
        layers=(1,),
        snr_db=(0.0, 100.0),
        max_trials=4,
        replicas=2,
        device="cpu",
    )
    assert [s.key.cbs for s in specs] == [48, 384]
    assert [s.coding.rate_matched_bits for s in specs] == [284, 568]
    assert all(s.max_trials == 4 and s.numerical_mode == "eager" for s in specs)


def test_cpu_generation_writes_ready_to_read_counts_in_one_step(tmp_path):
    output = tmp_path / "awgn_curves.json"
    workflow().generate_awgn(
        output,
        mcs=(0,),
        prbs=(1,),
        layers=(1,),
        snr_db=(100.0,),
        max_trials=4,
        replicas=2,
        device="cpu",
    )
    doc = json.loads(output.read_text())
    assert doc["kind"] == "py6g-phy-abs-awgn-curves"
    assert doc["curves"][0]["curve"] == {
        "snr_db": [100.0],
        "n_errors": [0],
        "n_trials": [4],
    }
    assert doc["curves"][0]["provenance"]["measurement_channel"] == "PUSCH"
    assert len(api().read_awgn(output)) == 1


def test_calibration_emits_one_shared_uma_table_with_ordered_linear_values():
    # Each MCS has the same hand-derived synthetic fit: at beta=1,
    # EESM(1,2)=1.379885493..., corresponding to 1.398430798 dB.
    # A wide 0--20 dB curve prevents candidate-dependent support changes.
    from aerial_lls.phy_abstraction import CurveKey
    from aerial_lls.phy_abstraction.calibration import CalibrationBin

    curves = {}
    bins = []
    for mcs in range(28):
        doc = document()
        doc["curves"][0]["key"]["mcs"] = mcs
        doc["curves"][0]["curve"] = {
            "snr_db": [-20.0, 30.0],
            "n_errors": [99, 0],
            "n_trials": [100, 100],
        }
        curve = api().parse_awgn(doc)[
            CurveKey(mcs_table=2, mcs=mcs, layers=1, base_graph=2, cbs=48)
        ]
        curves[curve.key] = curve
        bins.append(
            CalibrationBin(
                channel_id="unit-channel",
                channel_seed=1,
                split="train",
                cbs_role="fit",
                curve=curve,
                sinr_linear=(1.0, 2.0),
                errors=55,
                trials=100,
                physical_code_blocks=1,
            )
        )
    table = workflow().fit_beta_table(bins, channel="uma")
    assert table["kind"] == "phy_abs_uma_scalar_beta_table"
    assert table["condition_id"] == "uma_isd500_tilt6"
    assert [r["mcs"] for r in table["records"]] == list(range(28))
    assert all(r["beta_linear"] > 0 for r in table["records"])
    assert table["production_eligible"] is False


def test_partial_calibration_does_not_masquerade_as_a_complete_beta_table():
    with pytest.raises(ValueError, match="28|MCS"):
        workflow().fit_beta_table((), channel="tdl-a")


def test_beta_loader_rejects_missing_mcs_and_nonpositive_values(tmp_path):
    payload = {
        "schema_version": 1,
        "kind": "py6g-phy-abs-beta",
        "records": [{"mcs_table": 2, "mcs": i, "beta_linear": 1.0} for i in range(28)],
    }
    path = tmp_path / "beta.json"
    path.write_text(json.dumps(payload))
    assert api().read_beta(path) == (1.0,) * 28
    payload["records"][27]["beta_linear"] = 0.0
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        api().read_beta(path)


def test_cli_help_exposes_only_the_two_workflow_steps(capsys):
    with pytest.raises(SystemExit) as stopped:
        importlib.import_module("aerial_lls.test.phy_abstraction").main(["--help"])
    assert stopped.value.code == 0
    help_text = capsys.readouterr().out
    assert "generate" in help_text and "calibrate" in help_text
    assert "export" not in help_text and "protocol" not in help_text


def test_snr_range_is_inclusive_and_does_not_require_point_by_point_input():
    assert importlib.import_module("aerial_lls.test.phy_abstraction")._snrs(
        "-2:2:1"
    ) == (
        -2.0,
        -1.0,
        0.0,
        1.0,
        2.0,
    )
    assert importlib.import_module("aerial_lls.test.phy_abstraction")._snrs(
        "0:1:.3"
    ) == (
        0.0,
        0.3,
        0.6,
        pytest.approx(0.9),
    )


@pytest.mark.parametrize("value", ["1:0:1", "0:1:0", "0:1:nan", "0:1:-1", "0:1:1e-12"])
def test_invalid_or_unbounded_snr_ranges_reject_before_measurement(value):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        importlib.import_module("aerial_lls.test.phy_abstraction")._snrs(value)


def test_worker_uses_the_users_visible_gpu_without_a_host_specific_uuid_allowlist(
    monkeypatch,
):
    from types import SimpleNamespace

    import torch

    from aerial_lls.phy_abstraction.awgn import _device

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(uuid="test-device"),
    )
    target, uuid = _device("cuda:0", allow_gpu5_overflow=False)
    assert str(target) == "cuda:0"
    assert uuid == "GPU-test-device"


def test_calibration_selects_all_mcs_with_matching_coding_and_rate_matching():
    from aerial_lls.phy_abstraction.tables import key_from_pusch

    curves = calibration_curves()
    configs = workflow().select_calibration_configs(curves, prbs=(24,))
    assert len(configs) == 28
    assert [c.coding.mcs_index for c in configs] == list(range(28))
    assert all(key_from_pusch(c) in curves for c in configs)
    assert all(
        c.allocation.data_resource_elements == 144 * c.allocation.rb_size
        for c in configs
    )


def calibration_curves():
    from dataclasses import asdict

    specs = workflow().make_awgn_specs(
        mcs=tuple(range(28)),
        prbs=(24,),
        layers=(1,),
        snr_db=(-20.0, 30.0),
        data_re_per_prb=144,
        device="cpu",
    )
    return api().parse_awgn(
        api().awgn_document(
            [
                dict(
                    key=asdict(spec.key),
                    curve=dict(
                        snr_db=[-20.0, 30.0], n_errors=[99, 0], n_trials=[100, 100]
                    ),
                    provenance=dict(
                        rate_matched_lengths=list(spec.rate_matched_lengths),
                        source="synthetic numerical test fixture",
                    ),
                )
                for spec in specs
            ]
        )
    )


def test_calibration_budget_mismatch_is_rejected_before_channel_generation():
    from aerial_lls.package_data import resource_path
    from aerial_lls.phy_abstraction import CurveKey

    curve = api().read_awgn(resource_path("awgn_curves.json"))[
        CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=48)
    ]
    config = workflow().calibration_config(0, 1)
    with pytest.raises(ValueError, match="rate.match"):
        workflow().measure_calibration_profile(
            config,
            curve,
            channel="tdl-a",
            channel_seed=101,
            split="train",
            snr_db=(0.0,),
            trials=1,
            device="cpu",
        )


@pytest.mark.parametrize(
    "prbs,mcs,tbs,cbs",
    [
        (179, 1, 18976, 3824),
        (229, 0, 15112, 3808),
        (250, 1, 26632, 3832),
        (251, 1, 26632, 3832),
    ],
)
def test_low_rate_tbs_uses_quantized_information_for_segment_count(prbs, mcs, tbs, cbs):
    (spec,) = workflow().make_awgn_specs(
        mcs=(mcs,), prbs=(prbs,), layers=(2,), snr_db=(0.0,), device="cpu"
    )
    assert spec.coding.transport_block_size == tbs
    assert spec.key.cbs == cbs


def measured_calibration_stub(
    config, curve, *, channel, channel_seed, split, **settings
):
    """Replace only expensive GPU trials; retain real fits, schemas and publication."""
    from aerial_lls.phy_abstraction.calibration import CalibrationBin

    item = CalibrationBin(
        channel_id=f"unit-{channel_seed}-{settings.get('delay_spread_ns')}",
        channel_seed=channel_seed,
        split=split,
        cbs_role="fit",
        curve=curve,
        sinr_linear=(1.0, 2.0),
        errors=55,
        trials=100,
        physical_code_blocks=1,
    )
    return [item], [
        dict(
            errors=55,
            trials=100,
            sinr_linear=[1.0, 2.0],
            source="synthetic orchestration fixture",
            split=split,
        )
    ]


def test_calibrate_measures_and_fits_without_extra_runtime_files(tmp_path, monkeypatch):
    from aerial_lls.phy_abstraction.tables import curve_row

    module = workflow()
    awgn = tmp_path / "awgn_curves.json"
    api().write_json(
        awgn, api().awgn_document(curve_row(c) for c in calibration_curves().values())
    )
    monkeypatch.setattr(
        importlib.import_module("aerial_lls.phy_abstraction.calibration"),
        "measure_calibration_profile",
        measured_calibration_stub,
    )
    module.calibrate(
        tmp_path / "beta_uma.json",
        awgn=awgn,
        channel="uma",
        prbs=(24,),
        channels=1,
        validation_channels=1,
        trials=1,
        device="cpu",
    )
    assert len(api().read_beta(tmp_path / "beta_uma.json")) == 28
    assert sorted(p.name for p in tmp_path.glob("*.json")) == [
        "awgn_curves.json",
        "beta_uma.json",
    ]
    assert not (tmp_path / "reports").exists()


def test_calibration_raw_report_is_an_explicit_optional_output(tmp_path, monkeypatch):
    from aerial_lls.phy_abstraction.tables import curve_row

    module = workflow()
    awgn = tmp_path / "awgn_curves.json"
    report = tmp_path / "diagnostics" / "measurements.json"
    api().write_json(
        awgn, api().awgn_document(curve_row(c) for c in calibration_curves().values())
    )
    monkeypatch.setattr(
        importlib.import_module("aerial_lls.phy_abstraction.calibration"),
        "measure_calibration_profile",
        measured_calibration_stub,
    )
    module.calibrate(
        tmp_path / "beta_uma.json",
        awgn=awgn,
        channel="uma",
        prbs=(24,),
        channels=1,
        validation_channels=1,
        trials=1,
        device="cpu",
        report=report,
    )
    assert len(api().read_beta(tmp_path / "beta_uma.json")) == 28
    evidence = json.loads(report.read_text())
    assert len(evidence["observations"]) == 56
    assert all(point["trials"] == 100 for point in evidence["observations"])
    assert not (tmp_path / "reports").exists()


def test_empty_supported_family_fails_early_and_keeps_measurements_not_beta(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    from aerial_lls.phy_abstraction.tables import curve_row

    module = workflow()
    awgn = tmp_path / "awgn_curves.json"
    api().write_json(
        awgn, api().awgn_document(curve_row(c) for c in calibration_curves().values())
    )
    calls = []

    def outside_support(config, curve, **settings):
        calls.append(curve.key.mcs)
        bins, points = measured_calibration_stub(config, curve, **settings)
        return [replace(b, sinr_linear=(1.0e6, 2.0e6)) for b in bins], points

    monkeypatch.setattr(
        importlib.import_module("aerial_lls.phy_abstraction.calibration"),
        "measure_calibration_profile",
        outside_support,
    )
    with pytest.raises(ValueError, match="wider.*SNR support"):
        module.calibrate(
            tmp_path / "beta_uma.json",
            awgn=awgn,
            channel="uma",
            prbs=(24,),
            channels=1,
            validation_channels=1,
            trials=1,
            device="cpu",
            report=tmp_path / "measurements.json",
        )
    assert set(calls) == {0}
    assert not (tmp_path / "beta_uma.json").exists()
    assert (tmp_path / "measurements.json").is_file()


@pytest.mark.gpu
def test_real_tdl_calibration_point_binds_its_snr_and_retains_whole_transports():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires an assigned GPU")
    config = workflow().calibration_config(0, 24)
    from aerial_lls.phy_abstraction.tables import key_from_pusch

    curve = calibration_curves()[key_from_pusch(config)]
    bins, points = workflow().measure_calibration_profile(
        config,
        curve,
        channel="tdl-a",
        channel_seed=101,
        split="train",
        snr_db=(100.0,),
        trials=2,
        device="cuda:0",
    )
    assert [(b.errors, b.trials) for b in bins] == [(0, 2)]
    assert points[0]["native_rate_matched_bits"] == 6912
