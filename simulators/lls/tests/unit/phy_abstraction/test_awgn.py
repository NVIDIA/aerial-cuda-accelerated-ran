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

"""Native AWGN coding, whole-transport counts and eager/graph parity."""

import importlib
from dataclasses import replace

import pytest
import torch

from aerial_lls.phy_abstraction import CurveKey
from aerial_lls.pusch.config import CodingConfig


def _api():
    try:
        return importlib.import_module("aerial_lls.phy_abstraction.awgn")
    except ModuleNotFoundError as error:
        if error.name == "aerial_lls.phy_abstraction.awgn":
            pytest.fail("explicit QAM accounting contract is not implemented")
        raise


def _driver():
    try:
        return importlib.import_module("aerial_lls.phy_abstraction.awgn")
    except ModuleNotFoundError as error:
        if error.name == "aerial_lls.phy_abstraction.awgn":
            pytest.fail("native measurement driver is not implemented")
        raise


def test_awgn_source_digest_tracks_each_native_numerical_family(tmp_path, monkeypatch):
    module = _driver()
    package = tmp_path / "aerial_lls"
    wrapper = package / "phy_abstraction" / "awgn.py"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text("# AWGN wrapper\n")
    native_files = []
    for family in ("fec", "pusch", "runtime", "common"):
        source = package / family / "numerics.py"
        source.parent.mkdir()
        source.write_text("# native numerical implementation\n")
        native_files.append(source)
    monkeypatch.setattr(module, "__file__", str(wrapper))
    previous = module.awgn_numerical_source_digest()
    assert module.awgn_numerical_source_digest() == previous
    for source in native_files:
        source.write_text("# changed native numerical implementation\n")
        updated = module.awgn_numerical_source_digest()
        assert updated != previous, f"source digest omitted {source.parent.name}"
        previous = updated


def _arguments(e=284):
    # Both budgets quantize to TBS32. BG2 uses Kb6 for this payload;
    # Z8 gives K80, K-prime48 and 32 filler bits. Internal table1=Table2.
    coding = CodingConfig(
        mcs_table=1,
        mcs_index=0,
        modulation_order=2,
        modulation="QPSK",
        target_code_rate=120.0,
        transport_block_size=32,
        transport_crc="16",
        base_graph=2,
        code_blocks=1,
        lifting_size=8,
        lifting_set_index=1,
        code_block_size=80,
        code_block_payload_size=48,
        filler_bits=32,
        redundancy_version=0,
        rate_matched_bits=e,
        lbrm_enabled=False,
        nref=0,
    )
    return dict(
        coding=coding,
        key=CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=48),
        rb_size=1,
        data_resource_elements=e // 2,
        layers=1,
        profile_id="qam-accounting-test-v1",
        snr_db=(-100.0, 100.0),
        seed_epoch=20261001,
        replicas_per_batch=4,
        target_errors=5,
        max_trials=8,
        timeout_seconds=60.0,
        source_digest="1" * 64,
        bundle_digest="2" * 64,
        numerical_mode="eager",
        decoder_iterations=8,
    )


def test_qam_budget_is_not_a_full_grid_allocation():
    spec = _api().AwgnCodingSpec(**_arguments())
    spec.verify_structure()
    assert spec.measurement_path == "qam_accounting"
    assert spec.key.cbs == 48 and spec.coding.code_block_size == 80
    assert spec.data_resource_elements == 142
    assert not hasattr(spec, "config")


def test_same_payload_accepts_explicit_e284_and_e288():
    first = _api().AwgnCodingSpec(**_arguments(284))
    second = _api().AwgnCodingSpec(**_arguments(288))
    assert first.key == second.key
    assert first.rate_matched_lengths == (284,)
    assert second.rate_matched_lengths == (288,)
    assert first.rate_match_signature == (284, 284)
    assert second.rate_match_signature == (288, 288)
    assert first.digest != second.digest


def test_replicas_do_not_change_physical_cb_count():
    spec = _api().AwgnCodingSpec(**_arguments())
    assert spec.code_blocks_per_transport == 1
    assert spec.batch_trial_capacity == 4
    assert spec.batch_axes.names == ("replica",)
    assert spec.batch_axes.shape == (4,)


@pytest.mark.parametrize(
    "field,value",
    [
        ("base_graph", 1),
        ("transport_block_size", 40),
        ("filler_bits", 31),
        ("code_block_payload_size", 49),
        ("lifting_size", 12),
        ("lifting_set_index", 2),
        ("modulation_order", 4),
        ("target_code_rate", 121.0),
        ("rate_matched_bits", 286),
    ],
)
def test_coding_structure_rejected_before_cuda(monkeypatch, field, value):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid QAM structure reached CUDA initialization")

    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch.cuda, "init", forbidden)
    args = _arguments()
    args["coding"] = replace(args["coding"], **{field: value})
    with pytest.raises(ValueError):
        _api().AwgnCodingSpec(**args)


@pytest.mark.parametrize(
    "field,value",
    [
        ("layers", 0),
        ("layers", True),
        ("rb_size", 0),
        ("data_resource_elements", 143),
        ("profile_id", ""),
        ("snr_db", (0.0, 0.0)),
        ("max_trials", 0),
        ("target_errors", True),
        ("timeout_seconds", float("inf")),
        ("source_digest", "bad"),
        ("bundle_digest", "bad"),
        ("precision", "fp32"),
        ("noise_backend", "torch"),
        ("decoder_iterations", 0),
        ("decoder_iterations", True),
        ("seed_epoch", -1),
    ],
)
def test_invalid_budget_statistics_and_policy_cannot_start(field, value):
    args = _arguments()
    args[field] = value
    with pytest.raises((ValueError, TypeError)):
        _api().AwgnCodingSpec(**args)


def test_scrambling_coordinates_are_frozen_and_reported():
    args = _arguments() | dict(rnti=42, data_scrambling_identity=7)
    spec = _api().AwgnCodingSpec(**args)
    assert replace(spec, rnti=43).digest != spec.digest
    result = _driver().measure_curve(spec, "cpu")
    assert result["provenance"]["scrambling"] == {
        "rnti": 42,
        "data_scrambling_identity": 7,
    }
    assert result["curve"]["n_errors"][1] == 0


def test_multi_cb_rate_match_lengths_repeat_per_transport_not_per_batch():
    args = _arguments()
    args.update(
        coding=CodingConfig(
            mcs_table=1,
            mcs_index=1,
            modulation_order=2,
            modulation="QPSK",
            target_code_rate=193.0,
            transport_block_size=16136,
            transport_crc="24A",
            base_graph=2,
            code_blocks=5,
            lifting_size=352,
            lifting_set_index=6,
            code_block_size=3520,
            code_block_payload_size=3256,
            filler_bits=264,
            redundancy_version=0,
            rate_matched_bits=85176,
            lbrm_enabled=False,
            nref=0,
        ),
        key=CurveKey(mcs_table=2, mcs=1, layers=1, base_graph=2, cbs=3256),
        rb_size=273,
        data_resource_elements=42588,
        max_trials=40,
    )
    spec = _api().AwgnCodingSpec(**args)
    assert spec.rate_matched_lengths == (17034, 17034, 17036, 17036, 17036)
    assert spec.code_blocks_per_transport == 5
    assert spec.batch_trial_capacity == 20


def _reserved_pdsch_arguments():
    # TC3327 PDSCH-derived surrogate: TBS uses 80*156 nominal RE;
    # CSI-RS reserves544 RE, leaving11936 actually transmitted RE.
    return _arguments() | dict(
        coding=CodingConfig(
            mcs_table=1,
            mcs_index=1,
            modulation_order=2,
            modulation="QPSK",
            target_code_rate=193.0,
            transport_block_size=18976,
            transport_crc="24A",
            base_graph=2,
            code_blocks=5,
            lifting_size=384,
            lifting_set_index=2,
            code_block_size=3840,
            code_block_payload_size=3824,
            filler_bits=16,
            redundancy_version=0,
            rate_matched_bits=95488,
            lbrm_enabled=False,
            nref=0,
        ),
        key=CurveKey(mcs_table=2, mcs=1, layers=4, base_graph=2, cbs=3824),
        rb_size=80,
        layers=4,
        data_resource_elements=11936,
        tbs_resource_elements=12480,
        profile_id="pdsch-csirs-reserved-pusch-surrogate-v1",
        max_trials=40,
    )


def test_reserved_pdsch_preserves_nominal_tbs_and_actual_transmitted_e():
    spec = _api().AwgnCodingSpec(**_reserved_pdsch_arguments())
    assert spec.coding.transport_block_size == 18976
    assert spec.rate_matched_lengths == (19096, 19096, 19096, 19096, 19104)
    assert spec.key.cbs == 3824
    # Removing the explicit nominal budget must not silently retain this TBS.
    with pytest.raises(ValueError):
        replace(spec, tbs_resource_elements=None)


@pytest.mark.parametrize("nominal", [11935, 12400, True, 0])
def test_reserved_pdsch_nominal_budget_cannot_forge_transport_structure(nominal):
    with pytest.raises(ValueError):
        _api().AwgnCodingSpec(
            **(_reserved_pdsch_arguments() | dict(tbs_resource_elements=nominal))
        )


def test_cpu_measurement_retains_counts_and_stopping_evidence():
    spec = _api().AwgnCodingSpec(**_arguments())
    result = _driver().measure_curve(spec, "cpu")
    assert result["status"] == "complete"
    assert result["curve"]["snr_db"] == [-100.0, 100.0]
    assert result["curve"]["n_trials"] == [8, 8]
    assert 5 <= result["curve"]["n_errors"][0] <= 8
    assert result["curve"]["n_errors"][1] == 0
    assert result["points"][0]["stopping_reason"] == "target_errors"
    assert result["points"][1]["stopping_reason"] == "max_trials"
    assert result["provenance"]["source_digest"] == spec.source_digest
    assert result["provenance"]["decoder_iterations"] == 8


@pytest.mark.parametrize("errors,transport_errors", [(0, 1), (2, 1)])
def test_impossible_cb_and_transport_error_counts_are_rejected(
    monkeypatch, errors, transport_errors
):
    module = _driver()
    spec = module.AwgnCodingSpec(**_arguments())
    monkeypatch.setattr(
        module._QamBatch,
        "run",
        lambda self, seed, variance: dict(
            errors=errors,
            trials=4,
            transport_errors=transport_errors,
            transport_trials=4,
            rng_offset=0,
        ),
    )
    with pytest.raises(ValueError, match="counts"):
        module.measure_curve(spec, "cpu")


def test_unrepresentable_noise_power_rejected_before_device_admission(monkeypatch):
    driver = _driver()
    spec = _api().AwgnCodingSpec(**(_arguments() | dict(snr_db=(10000.0,))))

    def forbidden(*args, **kwargs):
        pytest.fail("invalid noise power reached device admission")

    monkeypatch.setattr(driver, "_device", forbidden)
    with pytest.raises(ValueError, match="noise power"):
        driver.measure_curve(spec, "cuda:0")


def test_ambiguous_worker_gpu_assignment_rejected_before_cuda(monkeypatch):
    driver = _driver()
    spec = _api().AwgnCodingSpec(**_arguments())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,6")

    def forbidden(*args, **kwargs):
        pytest.fail("ambiguous worker assignment reached CUDA")

    monkeypatch.setattr(torch.cuda, "device_count", forbidden)
    with pytest.raises(ValueError, match="one visible GPU"):
        driver.measure_curve(spec, "cuda:0")


@pytest.mark.gpu
def test_gpu_changed_snr_eager_graph_raw_counts_and_seed_parity():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        pytest.skip("requires exactly one visible GPU")
    spec = _api().AwgnCodingSpec(
        **(_arguments() | dict(max_trials=16, target_errors=12))
    )
    eager = _driver().measure_curve(spec, "cuda:0")
    graph = _driver().measure_curve(replace(spec, numerical_mode="graph"), "cuda:0")
    assert eager["curve"] == graph["curve"]
    assert graph["curve"]["n_errors"][1] == 0
    assert graph["telemetry"]["graph_capture_count"] > 0
    assert graph["telemetry"].get("graph_fallback_count", 0) == 0
    assert eager["rng_batches"] == graph["rng_batches"]


@pytest.mark.gpu
@pytest.mark.parametrize("multi_cb", [False, True])
def test_gpu_noiseless_native_coding_and_physical_cb_counts(multi_cb):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        pytest.skip("requires exactly one visible GPU")
    from aerial_lls.runtime import RuntimeTelemetry
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    args = _arguments() | dict(replicas_per_batch=2, numerical_mode="graph")
    if multi_cb:
        args.update(
            coding=CodingConfig(
                mcs_table=1,
                mcs_index=1,
                modulation_order=2,
                modulation="QPSK",
                target_code_rate=193.0,
                transport_block_size=16136,
                transport_crc="24A",
                base_graph=2,
                code_blocks=5,
                lifting_size=352,
                lifting_set_index=6,
                code_block_size=3520,
                code_block_payload_size=3256,
                filler_bits=264,
                redundancy_version=0,
                rate_matched_bits=85176,
                lbrm_enabled=False,
                nref=0,
            ),
            key=CurveKey(mcs_table=2, mcs=1, layers=1, base_graph=2, cbs=3256),
            rb_size=273,
            data_resource_elements=42588,
            max_trials=40,
        )
    spec = _api().AwgnCodingSpec(**args)
    runtime = RuntimeConfig.create(
        device="cuda:0", precision="fp64", noise_backend="threefry"
    )
    with runtime.activated(), torch.inference_mode():
        engine = _driver()._QamBatch(
            spec=spec,
            replicas=2,
            device=torch.device("cuda:0"),
            telemetry=RuntimeTelemetry(),
        )
        try:
            counts = engine.run(20261001, 0.0)
        finally:
            engine.close()
    assert counts["trials"] == (10 if multi_cb else 2)
    assert counts["transport_trials"] == 2
    assert counts["errors"] == counts["transport_errors"] == 0


@pytest.mark.gpu
def test_gpu_reserved_pdsch_surrogate_noiseless_decode_preserves_physical_cbs():
    if not torch.cuda.is_available():
        pytest.skip("requires the admitted GPU6 worker")
    from aerial_lls.runtime import RuntimeTelemetry
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    spec = _api().AwgnCodingSpec(
        **(_reserved_pdsch_arguments() | dict(numerical_mode="graph"))
    )
    runtime = RuntimeConfig.create(
        device="cuda:0", precision="fp64", noise_backend="threefry"
    )
    with runtime.activated(), torch.inference_mode():
        engine = _driver()._QamBatch(
            spec=spec,
            replicas=2,
            device=torch.device("cuda:0"),
            telemetry=RuntimeTelemetry(),
        )
        try:
            counts = engine.run(20261001, 0.0)
        finally:
            engine.close()
    assert counts["trials"] == 10
    assert counts["transport_trials"] == 2
    assert counts["errors"] == counts["transport_errors"] == 0
