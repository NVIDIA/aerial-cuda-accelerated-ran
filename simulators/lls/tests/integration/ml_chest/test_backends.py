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

"""ML channel-estimator backends and fallbacks through the lls interface."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.pusch.channel_estimator import PuschChannelEstimator
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_pusch
from ml.chest.airan import (
    MXKN,
    QAT_SPEC,
    BackendRecord,
    EngineUnavailable,
    EstimatorModel,
    MlChannelEstimator,
    MlChestBackendFallbackWarning,
    MlChestDeviceFallbackWarning,
    generate,
    read_bundle,
)
from ml.chest.airan import bundle as bundle_module
from ml.chest.airan.bundle import vendor_module

CUDA = torch.cuda.is_available()


def _position(case_id: int = 7994) -> PuschCaseConfig:
    config = pusch_gentv_case(case_id).configs[0]
    symbols = config.dmrs.symbols[: config.dmrs.max_length]
    return replace(config, dmrs=replace(config.dmrs, symbols=symbols))


def _mxkn() -> ModuleType:
    return vendor_module(read_bundle(), MXKN)


@pytest.fixture
def no_nvcc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_mxkn(), "find_nvcc", lambda: None)
    monkeypatch.setattr(bundle_module, "_failures", {})
    monkeypatch.setattr(
        bundle_module,
        "_cache",
        {key: value for key, value in bundle_module._cache.items() if key[2] != MXKN},
    )


def test_manifest_declares_both_engines() -> None:
    engines = read_bundle().manifest["engines"]
    assert engines[QAT_SPEC]["default"] and not engines[MXKN]["default"]
    assert engines[MXKN]["module"].endswith(".mxkn")
    assert (Path(_mxkn().__file__).parent / "mxkn_prims.cu").is_file()


def test_model_defaults_to_qat_spec_and_rejects_unknown_backends() -> None:
    assert EstimatorModel(device="cpu").backend == QAT_SPEC
    with pytest.raises(ValueError, match="unknown ML channel-estimator backend"):
        EstimatorModel(backend="trt")


def test_cpu_estimation_requires_the_mmse_fallback_opt_in() -> None:
    model = EstimatorModel(backend=MXKN, device="cpu")
    with pytest.raises(RuntimeError, match="allow_mmse_fallback"):
        model.estimate(torch.zeros(1, device="cpu"), config=_position())
    assert model.records == []


def test_cpu_estimator_falls_back_to_the_builtin_mmse() -> None:
    model = EstimatorModel(backend=MXKN, device="cpu", allow_mmse_fallback=True)
    estimator = PuschChannelEstimator(
        _position(), device="cpu", ext_estimate_func=model.estimate
    )
    grid = torch.ones((_position().carrier.subcarriers, 14, 4), dtype=torch.complex128)
    sequence = torch.ones((6 * _position().allocation.rb_size, 1), dtype=grid.dtype)
    with pytest.warns(MlChestDeviceFallbackWarning, match="falls back to MMSE"):
        actual = estimator.run(grid, sequence)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reference = PuschChannelEstimator(_position(), device="cpu")
    expected = reference.run(grid, sequence)
    assert torch.equal(actual.estimate, expected.estimate)
    assert torch.equal(actual.delay_mean, expected.delay_mean)
    assert [record.used for record in model.records] == ["mmse"]
    assert model.used_backend == "mmse"


@pytest.mark.parametrize(
    "selector,used", [(0, "mmse"), (1, "mmse"), (2, "builtin:2"), (4, "builtin:4")]
)
def test_fallback_records_the_configured_builtin(selector: int, used: str) -> None:
    config = _position()
    config = replace(
        config, receiver=replace(config.receiver, channel_estimator=selector)
    )
    model = EstimatorModel(device="cpu", allow_mmse_fallback=True)
    with pytest.warns(RuntimeWarning):
        assert model.estimate(torch.zeros(1), config=config) is None
    assert model.records[0].used == model.used_backend == used


def test_routing_rejections_use_the_group_occasion_count() -> None:
    model = EstimatorModel(device="cpu", allow_mmse_fallback=True)
    with pytest.warns(RuntimeWarning, match="DMRS occasions 3 > 2"):
        assert model.estimate(torch.zeros(1), config=_position(7999)) is None
    assert "DMRS occasions 3 > 2" in model.records[0].reason


def test_estimate_returns_none_outside_the_routing_rules() -> None:
    config = _position()
    config = replace(config, allocation=replace(config.allocation, layers=3))
    pilots = torch.zeros(6 * config.allocation.rb_size, 3, 4, dtype=torch.complex128)
    with pytest.warns(RuntimeWarning, match="layers 3 > 2"):
        assert (
            EstimatorModel(device="cpu", allow_mmse_fallback=True).estimate(
                pilots, config=config
            )
            is None
        )


def test_generate_writes_the_record_and_the_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gnb = tmp_path / "GPU_test_input" / "TVnr_7999_PUSCH_gNB_CUPHY_s0p7.h5"
    gnb.parent.mkdir()
    with h5py.File(gnb, "w") as artifact:
        for suffix in ("0", "3"):
            artifact.create_dataset(
                "reference_ChEst_w_delay_est_H_LS_est_save" + suffix,
                data=[float(suffix), 2.0],
            )
    calls: dict[str, Any] = {}

    def fake_generation(case_id: int, **kwargs: Any) -> SimpleNamespace:
        calls.update(kwargs, case_id=case_id)
        model = kwargs["channel_estimator"].__self__
        model.records += [BackendRecord(MXKN, "mmse", "DMRS occasions 3 > 2")] * 3
        model.records += [BackendRecord(MXKN, QAT_SPEC, "nvcc not found")] * 11
        return SimpleNamespace(gnb_cuphy=(gnb,), paths=(gnb,))

    monkeypatch.setattr(generate, "gen_ml_tv_pusch", fake_generation)
    generate.main(
        ["7999", "--output-dir", str(tmp_path), "--backend", MXKN, "--device", "cpu"]
    )
    assert calls["case_id"] == 7999 and calls["device"] == "cpu"
    assert calls["channel_estimator"].__name__ == "estimate"
    with h5py.File(gnb) as artifact:
        assert artifact["ml_chest_backend"][()].decode() == QAT_SPEC
        for suffix in ("0", "3"):
            expected = artifact["reference_ChEst_w_delay_est_H_LS_est_save" + suffix]
            actual = artifact["reference_ml_chest_H_LS_est" + suffix]
            assert actual.dtype == expected.dtype and actual.shape == expected.shape
            assert actual[()].tobytes() == expected[()].tobytes()
    record = json.loads((tmp_path / "ml_chest_generation/TC7999.json").read_text())
    identity = record["model"]
    manifest = read_bundle().manifest
    assert identity["name"] == manifest["name"]
    assert identity["version"] == manifest["version"] == "F10-epcdm-mx2cqat-ep25"
    assert identity["source_sha256"] == manifest["source_sha256"]
    assert identity["files_sha256"] == {
        key: entry["sha256"] for key, entry in manifest["files"].items()
    }
    assert identity["native_commit"] == manifest["mr_reference"]["commit"]
    assert (
        identity["native_params_sha256"]
        == manifest["mr_reference"]["params_bin_sha256"]
    )
    assert identity["wrapper_padding"] == "type_aware"
    assert identity["native_compatibility"]["status"] == "unqualified"
    assert record["requested_backend"] == MXKN
    assert not record["strict"] and not record["allow_mmse_fallback"]
    assert [(entry["used"], entry["count"]) for entry in record["estimators"]] == [
        ("mmse", 3),
        (QAT_SPEC, 11),
    ]


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
def test_mxkn_without_nvcc_falls_back_to_qat_spec(no_nvcc: None) -> None:
    with pytest.raises(EngineUnavailable, match="nvcc not found"):
        MlChannelEstimator(read_bundle(), device="cuda", backend=MXKN)
    model = EstimatorModel(backend=MXKN, device="cuda")
    with pytest.warns(MlChestBackendFallbackWarning, match="using qat_spec"):
        assert (
            model.estimate(
                torch.zeros(
                    (
                        6 * _position().allocation.rb_size,
                        _position().allocation.layers,
                        4,
                    ),
                    dtype=torch.complex128,
                    device="cuda",
                ),
                config=_position(),
            )
            is not None
        )
    assert model.records == [BackendRecord(MXKN, QAT_SPEC, model.records[0].reason)]
    assert "nvcc not found" in (model.records[0].reason or "")
    strict = EstimatorModel(backend=MXKN, device="cuda", strict=True)
    with pytest.raises(EngineUnavailable, match="nvcc not found"):
        strict.estimate(
            torch.zeros(
                (6 * _position().allocation.rb_size, _position().allocation.layers, 4),
                dtype=torch.complex128,
                device="cuda",
            ),
            config=_position(),
        )


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
def test_tc7999_routes_each_ue_group_like_cuphy(tmp_path: Path) -> None:
    model = EstimatorModel(device="cuda:0")
    with pytest.warns(RuntimeWarning, match="DMRS occasions 3 > 2"):
        artifacts = gen_ml_tv_pusch(
            7999,
            output_dir=tmp_path,
            channel_estimator=model.estimate,
        )
    assert [record.used for record in model.records].count("mmse") == 3
    assert [record.used for record in model.records].count(QAT_SPEC) == 11
    with h5py.File(artifacts.gnb_cuphy[0]) as artifact:
        groups = {
            name
            for name in artifact
            if name.startswith("reference_ChEst_w_delay_est_H_LS_est_save")
        }
        assert not any(name.startswith("reference_ml_chest") for name in artifact)
    assert len(groups) == len(
        {config.ue_group_index for config in pusch_gentv_case(7999).configs}
    )


@pytest.fixture
def converted_mxkn_params() -> dict[str, torch.Tensor]:
    bundle = read_bundle()
    spec = bundle.manifest["spec"]
    return _mxkn().convert(
        bundle_module._load_tensors(bundle.file("hc_params")),
        bundle_module.decode_fp8_state(
            bundle_module._load_tensors(bundle.file("fp8_state"))
        ),
        bundle_module.decode_abi8_scales(
            bundle_module._load_tensors(bundle.file("abi8_scales"))
        ),
        abi8=spec["abi8"],
        fp16_ops=spec["fp16_ops"],
        p2_fold=spec["p2_fold"],
        hc_config=spec["hc_config"],
        device="cuda",
    )


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
def test_mxkn_conversion_matches_upstream_f10(
    converted_mxkn_params: dict[str, torch.Tensor],
) -> None:
    bundle = read_bundle()
    reference_path = bundle.path.parents[2] / "tests/fixtures/ml_chest/golden.pt"
    reference = torch.load(reference_path, weights_only=True)["cuda_params"]
    assert tuple(converted_mxkn_params) == tuple(reference)
    for name, actual in converted_mxkn_params.items():
        expected = reference[name]
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0, msg=name)
    # The upstream export and the pinned native deployment use this exact layout.
    blob = bytearray()
    for tensor in converted_mxkn_params.values():
        blob.extend(b"\0" * (-len(blob) % 4))
        blob.extend(tensor.detach().cpu().contiguous().numpy().tobytes())
    native = bundle.manifest["mr_reference"]
    assert len(blob) == native["params_bin_size"]
    assert hashlib.sha256(blob).hexdigest() == native["params_bin_sha256"]


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
@pytest.mark.parametrize("n_prb,ports", [(16, (0, 1)), (16, (0, 2)), (32, (0, 2))])
def test_mxkn_tracks_qat_spec_on_a_smooth_channel(
    n_prb: int, ports: tuple[int, ...]
) -> None:
    if _mxkn().find_nvcc() is None:
        pytest.skip("nvcc is unavailable")
    bundle = read_bundle()
    mxkn = MlChannelEstimator(bundle, device="cuda", backend=MXKN)
    qat = MlChannelEstimator(bundle, device="cuda")
    generator = torch.Generator().manual_seed(1)
    tones = torch.arange(6 * n_prb, dtype=torch.float64)
    channel = torch.zeros(6 * n_prb, 2, 4, dtype=torch.complex128)
    for _ in range(6):
        delay = float(torch.rand(1, generator=generator)) * 0.02
        gain = torch.randn(2, 4, 2, generator=generator, dtype=torch.float64)
        channel += torch.exp(-2j * math.pi * delay * tones)[
            :, None, None
        ] * torch.complex(gain[..., 0], gain[..., 1])
    pilots = channel.to(torch.complex64)
    arguments = dict(ports=ports, start_prb_one_based=3, n_subcarriers=12 * (n_prb + 4))
    estimate = mxkn.run(pilots, **arguments)
    reference = qat.run(pilots, **arguments)
    band = slice(24, 24 + 12 * n_prb)
    assert torch.count_nonzero(estimate[..., :24]) == 0
    assert torch.count_nonzero(estimate[..., band.stop :]) == 0
    error = (estimate[..., band] - reference[..., band]).abs().pow(2).sum()
    assert 10 * math.log10(reference[..., band].abs().pow(2).sum() / error) > 30


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
def test_mxkn_packed_weights_follow_model_lifetime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _mxkn()
    if backend.find_nvcc() is None:
        pytest.skip("nvcc is unavailable")
    tail = backend.enhb_mxkn.mxkn_chain.mxkn_g4b
    original_pack = tail.pack
    packed_weights: list[weakref.ReferenceType[torch.Tensor]] = []

    def capture(*args: Any, **kwargs: Any) -> dict[str, Any]:
        packed = original_pack(*args, **kwargs)
        packed_weights.append(weakref.ref(packed["wqkv"]))
        return packed

    monkeypatch.setattr(tail, "pack", capture)
    bundle = read_bundle()
    first = bundle_module.build_network(bundle, "cuda", MXKN)
    second = bundle_module.build_network(bundle, "cuda", MXKN)
    signal = torch.ones((1, 8, 64), device="cuda", dtype=torch.float16)
    expected = first.run(signal, None, None, 64)
    assert torch.equal(first.run(signal, None, None, 64), expected)
    assert len(packed_weights) == 1
    assert torch.equal(second.run(signal, None, None, 64), expected)
    assert len(packed_weights) == 2
    assert packed_weights[0]() is not packed_weights[1]()
    del first
    gc.collect()
    assert packed_weights[0]() is None
    assert packed_weights[1]() is not None
    del second
    gc.collect()
    assert packed_weights[1]() is None


@pytest.mark.parametrize(
    "site",
    [
        "dec_stages.2.up.skip_norm",
        "dec_stages.2.swin.block#attn",
        "dec_stages.2.swin.block#ffn",
        "dec_stages.2.swin.block.feed_forward",
    ],
)
@pytest.mark.parametrize("mode,expected", [("smooth", "sqrt"), ("poly", "poly")])
def test_g4_checks_each_configured_site(site: str, mode: str, expected: str) -> None:
    config: dict[str, Any] = dict(pn=mode, guard=mode, gmc=mode)
    modes = _mxkn().enhb_mxkn.mxkn_g4b.site_modes
    assert modes(config) == expected
    config["site"] = {site: "poly" if mode == "smooth" else "smooth"}
    with pytest.raises(ValueError, match="mixed"):
        modes(config)
    config["site"] = {site: "hard"}
    with pytest.raises(ValueError, match="hard"):
        modes(config)


def test_fp16_wrapper_taps_match_the_same_fp32_values() -> None:
    wrapper = _mxkn().mxkn_infer.wrapper_out
    values = torch.randn((2, 8, 64), generator=torch.Generator().manual_seed(42)).half()
    arguments = (torch.tensor([1.0, 2.0]), 12, 16, torch.tensor([0, 1]))
    expected = wrapper(values.float(), *arguments)
    assert torch.equal(wrapper(values, *arguments), expected)


def test_nonpositive_polynomial_widths_use_hard_clamps() -> None:
    chain = _mxkn().enhb_mxkn.mxkn_chain
    widths = np.array([-2.0, 0.0, 0.5, 2.0], dtype=np.float32)
    with np.errstate(divide="raise", invalid="raise"):
        coefficients = chain.mxkn_k78b.M.poly_c(widths)
        scalar_coefficients = np.array([chain.mxkn_g4b.poly_c(k) for k in widths])
    np.testing.assert_array_equal(coefficients, [0.0, 0.0, 0.5, 0.125])
    np.testing.assert_array_equal(scalar_coefficients, coefficients)
    values = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    for width in (-2.0, 0.0):
        k = torch.tensor(width)
        c = torch.as_tensor(chain.mxkn_k78b.M.poly_c(width))
        result = chain.mxkn_k78b.M.clamp_poly(
            values, torch.tensor(-1.0), torch.tensor(1.0), k, k, c, c
        )
        assert torch.equal(result, values.clamp(-1, 1))


def test_qat_nonpositive_polynomial_widths_use_hard_clamps() -> None:
    spec = vendor_module(read_bundle(), QAT_SPEC).ref12_hc
    widths = torch.tensor([-2.0, 0.0, 0.5, 2.0])
    assert torch.equal(spec.poly_c(widths), torch.tensor([0.0, 0.0, 0.5, 0.125]))
    values = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    lo, hi = torch.tensor(-1.0), torch.tensor(1.0)
    for width in (-2.0, 0.0):
        k = torch.tensor(width)
        result = spec.clamp2(values, "poly", lo, hi, 1.0, 1.0, klo=k, khi=k)
        assert torch.equal(result, values.clamp(-1, 1))
    spec.HC.poly_k, previous = 0.0, spec.HC.poly_k
    try:
        result = spec.clamp2(values, "poly", lo, hi, 1.0, 1.0)
    finally:
        spec.HC.poly_k = previous
    assert torch.equal(result, values.clamp(-1, 1))


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
@pytest.mark.parametrize("exported", [False, True])
def test_k78_smooth_width_fallback_is_lazy(
    exported: bool, converted_mxkn_params: dict[str, torch.Tensor]
) -> None:
    converted = converted_mxkn_params
    pack = _mxkn().enhb_mxkn.mxkn_chain.mxkn_k78b.pack
    expected = pack(converted)
    prefix = "dec_stages.1.up.skip_norm"
    for suffix in (".clamp_ta", ".clamp_tb"):
        converted[prefix + suffix] = torch.full_like(
            converted[prefix + suffix], 1000.0 if exported else 0.0
        )
    if not exported:
        del converted[prefix + ".sm_tlo"], converted[prefix + ".sm_thi"]
    actual = pack(converted)
    for key in ("pn_tlo2", "pn_thi2"):
        target = (
            expected[key]
            if exported
            else np.full(
                64, np.float32(np.float32(math.log(2) + 1e-4) ** 2), np.float32
            )
        )
        np.testing.assert_array_equal(actual[key], target)


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
def test_mxkn_runner_serializes_shared_state(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _mxkn()
    if backend.find_nvcc() is None:
        pytest.skip("nvcc is unavailable")
    tail = backend.enhb_mxkn.mxkn_g4b
    original_pack = tail.pack

    def other_thread_can_acquire() -> bool:
        acquired = backend._RUN_LOCK.acquire(blocking=False)
        if acquired:
            backend._RUN_LOCK.release()
        return acquired

    def capture(*args: Any, **kwargs: Any) -> dict[str, Any]:
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert not executor.submit(other_thread_can_acquire).result(timeout=10)
        return original_pack(*args, **kwargs)

    monkeypatch.setattr(tail, "pack", capture)
    model = bundle_module.build_network(read_bundle(), "cuda", MXKN)
    signal = torch.ones((1, 8, 64), device="cuda", dtype=torch.float16)
    assert torch.isfinite(model.run(signal, None, None, 64)).all()


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
@pytest.mark.parametrize("tensor_position", [0, 1, 2])
def test_fma_python_scalars_follow_the_cuda_tensor(tensor_position: int) -> None:
    spec = vendor_module(read_bundle(), QAT_SPEC).ref12_hc
    values = torch.tensor([0.125, 1.25, -2.5], device="cuda")
    arguments = [1.5, -2.25, 0.75]
    arguments[tensor_position] = values
    expected = spec.fma32(
        *(v if torch.is_tensor(v) else torch.full_like(values, v) for v in arguments)
    )
    actual = spec.fma32(*arguments)
    assert actual.device == values.device and torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
@pytest.mark.parametrize(
    "site",
    [
        "dec_stages.2.up.skip_norm",
        "dec_stages.2.swin.block#attn",
        "dec_stages.2.swin.block#ffn",
        "dec_stages.2.swin.block.feed_forward",
    ],
)
def test_mxkn_build_rejects_a_mixed_g4_bundle(site: str) -> None:
    backend = _mxkn()
    if backend.find_nvcc() is None:
        pytest.skip("nvcc is unavailable")
    bundle = read_bundle()
    spec = dict(bundle.manifest["spec"])
    config = dict(spec["hc_config"])
    config["site"] = {**config["site"], site: "poly"}
    spec["hc_config"] = config
    with pytest.raises(ValueError, match="mixed"):
        bundle_module._build(backend, bundle, spec, "cuda")
