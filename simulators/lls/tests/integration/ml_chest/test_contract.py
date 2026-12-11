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

"""F10 wrapper contract, payload identity and independent reference outputs."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from aerial_lls.pusch import PuschCaseConfig
from ml.chest.airan.bundle import (
    BUNDLE_ROOT,
    DEFAULT_BUNDLE,
    MANIFEST_NAME,
    MXKN,
    read_bundle,
    vendor_module,
    verify_bundle_files,
)
from ml.chest.airan.estimator import (
    MlChannelEstimator,
    _catmull_rom_x2,
    network_input,
    restore_output,
    routing_rejections,
    select_plan,
)
from tests._paths import PROJECT_ROOT

BUNDLE = read_bundle()
CONTRACT = BUNDLE.input
AIRAN_COMMIT = "79a421feed416334d24d23601b5287007669d7ec"
GOLDEN = PROJECT_ROOT / "tests/fixtures/ml_chest/golden.pt"
GOLDEN_SHA256 = "ac858e6dcf71f1ebf718de92137208f4d7464b9ec3e9e15a24a37c0f077f3e4c"


def _pilots(n_prb: int, n_layers: int = 2, *, seed: int = 0, dtype=torch.complex64):
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(
        (6 * n_prb, n_layers, 4), generator=generator, dtype=torch.complex128
    )
    return (3 * values).to(dtype)


def _tc7201() -> PuschCaseConfig:
    return PuschCaseConfig.from_semantic_manifest(
        json.loads(
            (
                PROJECT_ROOT / "tests/fixtures/tc7201/tc7201_lls_semantic_manifest.json"
            ).read_text()
        )
    )


def _identity_estimator() -> MlChannelEstimator:
    """Estimator whose model returns its input, for CPU wrapper tests."""

    estimator = MlChannelEstimator.__new__(MlChannelEstimator)
    estimator.bundle = BUNDLE
    estimator.network = None
    estimator.device = torch.device("cpu")
    estimator._run_network = lambda model, x, vlo, vhi: x.clone()
    return estimator


def test_plan_table_is_read_from_the_bundle() -> None:
    assert [
        (plan.max_prb, plan.frequency_extent, plan.routing_max_prb)
        for plan in CONTRACT.plans
    ] == [(32, 192, 32), (64, 384, 64), (128, 768, 128), (273, 1664, 273)]
    assert select_plan(CONTRACT, 274) is None


@pytest.mark.parametrize(
    "n_prb, plan_index",
    [(1, 0), (32, 0), (33, 1), (64, 1), (65, 2), (128, 2), (129, 3), (273, 3)],
)
def test_plan_routing_boundaries(n_prb: int, plan_index: int) -> None:
    plan = select_plan(CONTRACT, n_prb)
    assert plan == CONTRACT.plans[plan_index]
    prepared = network_input(_pilots(n_prb, 1), CONTRACT)
    assert prepared.plan == plan
    assert prepared.x.shape == (1, plan.frequency_extent, 8)


@pytest.mark.parametrize(
    "n_prb, start",
    [
        (1, 90),
        (2, 90),
        (32, 0),
        (33, 90),
        (64, 0),
        (65, 186),
        (128, 0),
        (129, 444),
        (144, 396),
        (273, 12),
    ],
)
def test_band_starts_at_the_centred_offset_rounded_down_to_a_prb(
    n_prb: int, start: int
) -> None:
    prepared = network_input(_pilots(n_prb, 1), CONTRACT)
    extent = prepared.plan.frequency_extent
    assert prepared.start == start == (extent - 6 * n_prb) // 12 * 6
    assert prepared.start % 6 == 0
    assert prepared.start <= extent - prepared.start - 6 * n_prb


@pytest.mark.parametrize("n_prb", [1, 5, 31, 117])
def test_padding_replicates_the_band_edges(n_prb: int) -> None:
    prepared = network_input(_pilots(n_prb), CONTRACT)
    x, start, nsc = prepared.x, prepared.start, 6 * n_prb
    assert torch.equal(x[:, :start], x[:, start : start + 1].expand(-1, start, -1))
    tail = x.shape[1] - start - nsc
    assert tail > 0
    assert torch.equal(
        x[:, start + nsc :], x[:, start + nsc - 1 : start + nsc].expand(-1, tail, -1)
    )
    assert bool((x[:, start : start + nsc] != 0).any())


@pytest.mark.parametrize("n_prb", [1, 2, 4, 16, 32, 33, 64, 65, 128, 129, 273])
def test_type_aware_padding_and_rms_for_mixed_cdm_fdm(n_prb: int) -> None:
    """Only OCC partners continue the alternating edge pair, including in RMS."""
    pilots = _pilots(n_prb, 4, seed=n_prb)
    prepared = network_input(pilots, CONTRACT, ports=(0, 1, 2, 4))
    start, extent, count = prepared.start, prepared.plan.frequency_extent, 6 * n_prb
    expected = []
    for layer in range(4):
        band = pilots[:, layer]
        if layer < 2:
            left = band[:2].repeat(start // 2, 1)
            right = band[-2:].repeat((extent - start - count) // 2, 1)
        else:
            left = band[:1].expand(start, -1)
            right = band[-1:].expand(extent - start - count, -1)
        expected.append(torch.cat((left, band, right)))
    padded = torch.stack(expected)
    signal = torch.cat((padded.real, padded.imag), dim=-1)
    scaled = signal * CONTRACT.input_scale
    norm = (scaled.square().sum(dim=(1, 2)) / (4 * extent)).sqrt()
    torch.testing.assert_close(prepared.norm, norm, rtol=0, atol=0)
    expected_x = (
        signal
        * (CONTRACT.input_scale / (norm + CONTRACT.normalization_eps))[:, None, None]
    ).half()
    torch.testing.assert_close(prepared.x, expected_x, rtol=0, atol=0)


@pytest.mark.parametrize("ports", [(0,), (1,), (0, 2), (1, 3)])
def test_simo_and_fdm_keep_replication(ports: tuple[int, ...]) -> None:
    pilots = _pilots(16, len(ports))
    actual = network_input(pilots, CONTRACT, ports=ports)
    replicate = network_input(
        pilots, replace(CONTRACT, padding="replicate"), ports=ports
    )
    assert torch.equal(actual.x, replicate.x)
    assert torch.equal(actual.norm, replicate.norm)


@pytest.mark.parametrize("n_prb", [1, 2, 25, 48, 273])
def test_rms_runs_over_the_whole_padded_window(n_prb: int) -> None:
    pilots = _pilots(n_prb, seed=n_prb, dtype=torch.complex128)
    prepared = network_input(pilots, CONTRACT)
    extent, start, nsc = prepared.plan.frequency_extent, prepared.start, 6 * n_prb
    energy = (pilots / math.sqrt(2)).abs().square().sum(dim=2)
    weight = torch.ones(nsc, 1, dtype=torch.float64)
    weight[0] += start
    weight[-1] += extent - start - nsc
    expected = torch.sqrt((weight * energy).sum(dim=0) / (4 * extent))
    assert prepared.norm.dtype == torch.float32
    torch.testing.assert_close(prepared.norm.double(), expected, rtol=1e-5, atol=0)
    band_only = torch.sqrt(energy.sum(dim=0) / (4 * nsc))
    if start:
        assert not torch.allclose(prepared.norm.double(), band_only, rtol=1e-5)


def test_input_is_fp16_contract_layout_and_channel_order() -> None:
    pilots = _pilots(25)
    prepared = network_input(pilots, CONTRACT)
    assert prepared.x.dtype == torch.float16
    assert prepared.x.shape == (2, 192, 8)
    band = prepared.x[:, prepared.start : prepared.start + 150]
    scale = torch.tensor(CONTRACT.input_scale, dtype=torch.float32) * (
        1 / (prepared.norm + CONTRACT.normalization_eps)
    )
    values = pilots.permute(1, 0, 2)
    for rx in range(4):
        expected_re = (values[..., rx].real * scale[:, None]).half()
        expected_im = (values[..., rx].imag * scale[:, None]).half()
        assert torch.equal(band[..., rx], expected_re)
        assert torch.equal(band[..., 4 + rx], expected_im)


@pytest.mark.parametrize(
    "n_prb, bounds",
    [
        (1, (192, -1)),
        (2, (91, 100)),
        (32, (1, 190)),
        (117, (31, 730)),
        (273, (13, 1648)),
    ],
)
def test_key_mask_excludes_the_band_edges(n_prb: int, bounds: tuple[int, int]) -> None:
    prepared = network_input(_pilots(n_prb), CONTRACT)
    assert prepared.vlo.dtype == prepared.vhi.dtype == torch.int64
    assert prepared.vlo.tolist() == [bounds[0]] * 2
    assert prepared.vhi.tolist() == [bounds[1]] * 2
    if n_prb > 1:
        assert bounds == (prepared.start + 1, prepared.start + 6 * n_prb - 2)


def test_output_is_cropped_and_denormalized_by_rms_without_eps() -> None:
    generator = torch.Generator().manual_seed(1)
    output = torch.randn((2, 256, 8), generator=generator).half()
    norm = torch.tensor([1e-9, 2.5])
    restored = restore_output(output, norm, start=113, n_pilots=30)
    assert restored.shape == (2, 4, 30)
    band = output[:, 113:143].float()
    expected = torch.complex(band[..., :4], band[..., 4:]) * norm[:, None, None]
    torch.testing.assert_close(restored, expected.transpose(1, 2), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_identity_round_trip_scatters_onto_the_carrier(dtype: torch.dtype) -> None:
    estimator = _identity_estimator()
    pilots = _pilots(10, dtype=dtype)
    estimate = estimator.run(
        pilots,
        ports=(0, 2),
        start_prb_one_based=5,
        n_subcarriers=12 * 52,
    )
    assert estimate.shape == (4, 2, 12 * 52)
    assert estimate.dtype == dtype
    first, stop = 12 * 4, 12 * 14
    assert bool((estimate[..., :first] == 0).all())
    assert bool((estimate[..., stop:] == 0).all())
    expected = pilots.permute(2, 1, 0) / math.sqrt(2)
    torch.testing.assert_close(
        estimate[:, 0, first:stop:2], expected[:, 0], rtol=2e-3, atol=2e-3
    )
    torch.testing.assert_close(
        estimate[:, 1, first + 1 : stop : 2], expected[:, 1], rtol=2e-3, atol=2e-3
    )


def _mr_catmull_rom(pilots: torch.Tensor, parity: int) -> torch.Tensor:
    """Literal transcription of cuPHY's band-window stencil and output offsets."""

    n = pilots.shape[-1]
    output = pilots.new_zeros((*pilots.shape[:-1], 2 * n))

    def clamp(row: int) -> int:
        return min(max(row, 0), n - 1)

    for k in range(n):
        midpoint = max(k - parity, 0)
        p0, p1, p2, p3 = (clamp(midpoint + offset) for offset in (-1, 0, 1, 2))
        value = (
            9 * (pilots[..., p1] + pilots[..., p2])
            - (pilots[..., p0] + pilots[..., p3])
        ) / 16
        output[..., 2 * k + parity] = pilots[..., k]
        output[..., 2 * k + 1 - parity] = value
    return output


@pytest.mark.parametrize("parity", [0, 1])
@pytest.mark.parametrize("n", [1, 2, 3, 6, 13])
def test_catmull_rom_matches_the_cuphy_stencil(parity: int, n: int) -> None:
    pilots = _pilots(1, 1, seed=n).reshape(-1)[:n].to(torch.complex128)
    pilots = pilots.repeat(3, 1)
    torch.testing.assert_close(
        _catmull_rom_x2(pilots, parity), _mr_catmull_rom(pilots, parity)
    )


@pytest.mark.parametrize("parity", [0, 1])
def test_catmull_rom_places_pilots_on_the_port_comb(parity: int) -> None:
    pilots = torch.arange(12, dtype=torch.float64).to(torch.complex128)
    output = _catmull_rom_x2(pilots, parity)
    tones = torch.arange(24, dtype=torch.float64)
    expected = (tones - parity) / 2
    assert torch.equal(output[parity::2].real, pilots.real)
    interior = slice(4, 20)
    assert torch.allclose(output.real[interior], expected[interior])
    if parity == 1:
        assert output[0] == output[2]


def test_port_parity_selects_the_comb() -> None:
    estimator = _identity_estimator()
    pilots = _pilots(3, 4)
    kwargs = dict(start_prb_one_based=1, n_subcarriers=36)
    estimate = estimator.run(pilots, ports=(0, 1, 2, 3), **kwargs)
    for layer, parity in enumerate((0, 0, 1, 1)):
        on_comb = estimate[:, layer, parity::2]
        expected = pilots[:, layer].T / math.sqrt(2)
        torch.testing.assert_close(on_comb, expected, rtol=2e-3, atol=2e-3)


def test_routing_rejections_follow_the_bundle_rules() -> None:
    config = _tc7201()
    assert routing_rejections(config, BUNDLE) == ()
    cases = {
        "layers 3 > 2": replace(
            config, allocation=replace(config.allocation, layers=3)
        ),
        "rx antennas 2": replace(
            config, channel=replace(config.channel, output_antennas=2)
        ),
        "DMRS occasions 3 > 2": replace(
            config,
            dmrs=replace(config.dmrs, symbols=(3, 8, 12), additional_position=2),
        ),
        "DMRS maxLength 2": replace(config, dmrs=replace(config.dmrs, max_length=2)),
        "DMRS configuration type 1": replace(
            config, dmrs=replace(config.dmrs, configuration_type=1)
        ),
        "274 PRBs": replace(config, allocation=replace(config.allocation, rb_size=274)),
        "transform precoding": replace(config, transform_precoding=True),
        "per-PRG channel estimation": replace(
            config, per_prg_channel_estimation_enabled=True
        ),
    }
    for reason, rejected in cases.items():
        assert routing_rejections(rejected, BUNDLE) == (reason,)
    two_occasions = replace(
        config, dmrs=replace(config.dmrs, symbols=(3, 12), additional_position=1)
    )
    assert routing_rejections(two_occasions, BUNDLE) == ()
    assert routing_rejections(config, BUNDLE, dmrs_occasions=3) == (
        "DMRS occasions 3 > 2",
    )
    assert routing_rejections(two_occasions, BUNDLE, dmrs_occasions=1) == ()


def test_routing_rejects_non_cuda_devices() -> None:
    (reason,) = routing_rejections(_tc7201(), BUNDLE, device="cpu")
    assert "CUDA only" in reason


def test_cpu_device_cannot_build_the_model() -> None:
    with pytest.raises(RuntimeError, match="CUDA only"):
        MlChannelEstimator(device="cpu")


def test_deployment_head_bound_matches_cuda_gelu_domain() -> None:
    from ml.chest.airan.bundle import _load_tensors

    params = _load_tensors(BUNDLE.file("hc_params"))
    upper = params["embed_skip_feat.direct_norm._pw.hc_hi"]
    torch.testing.assert_close(upper, torch.full((32,), 4.25), rtol=0, atol=0)


def test_default_bundle_hashes_and_provenance() -> None:
    assert BUNDLE.name == DEFAULT_BUNDLE and BUNDLE.path == BUNDLE_ROOT
    assert read_bundle(DEFAULT_BUNDLE).path == read_bundle(BUNDLE_ROOT).path
    verify_bundle_files(BUNDLE)
    manifest = BUNDLE.manifest
    provenance = json.loads((BUNDLE.path / "PROVENANCE.json").read_text())
    assert provenance["model_commit"] == manifest["upstream"]["commit"] == AIRAN_COMMIT
    assert manifest["native_compatibility"]["status"] == "unqualified"
    assert (
        manifest["mr_reference"]["commit"] == "70810d6ef030ff705f37e653f9beb6d55f4d85e1"
    )
    assert manifest["wrapper"]["padding"] == "type_aware"
    assert manifest["contract"]["version"] == 5
    assert manifest["wrapper"]["normalization"]["eps"] == CONTRACT.normalization_eps
    assert "cdm_groups_without_data_1_scale" not in manifest["wrapper"]["output"]
    assert set(manifest["files"]) == {
        "hc_params",
        "fp8_state",
        "abi8_scales",
    }
    assert not (BUNDLE.path / "launch_config.json").exists()
    assert not (BUNDLE.path / "golden.pt").exists()
    assert hashlib.sha256(GOLDEN.read_bytes()).hexdigest() == GOLDEN_SHA256
    for entry in manifest["files"].values():
        assert Path(entry["path"]).name == entry["path"]
    for name in provenance["files"]:
        assert (BUNDLE.path / "vendor" / name).is_file(), name


@pytest.mark.parametrize(
    "asset", ["fp8_state", "vendor/ref12_hc.py", "vendor/mxkn/__init__.py"]
)
def test_tampered_bundle_files_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asset: str
) -> None:
    copy = tmp_path / BUNDLE.name
    shutil.copytree(BUNDLE.path, copy)
    from ml.chest.airan import bundle as bundle_module

    monkeypatch.setattr(bundle_module, "BUNDLE_ROOT", copy)
    payload = copy / (
        BUNDLE.manifest["files"][asset]["path"]
        if asset in BUNDLE.manifest["files"]
        else asset
    )
    data = bytearray(payload.read_bytes())
    data[-1] ^= 1
    payload.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="sha256|source checksum"):
        verify_bundle_files(read_bundle(copy))


def test_unsupported_manifest_schema_is_rejected(tmp_path: Path) -> None:
    copy = tmp_path / BUNDLE.name
    shutil.copytree(BUNDLE.path, copy)
    manifest = json.loads((copy / MANIFEST_NAME).read_text())
    manifest["schema_version"] = 1
    (copy / MANIFEST_NAME).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="schema"):
        read_bundle(copy)


@pytest.mark.parametrize("module", ["..lls", ".vendor", "vendor..mxkn", "vendor."])
def test_vendored_imports_cannot_escape_the_bundle_package(module: str) -> None:
    with pytest.raises(ValueError, match="invalid vendor package"):
        vendor_module(replace(BUNDLE, vendor=module))
    engines = {MXKN: {**BUNDLE.manifest["engines"][MXKN], "module": module}}
    bundle = replace(BUNDLE, manifest={**BUNDLE.manifest, "engines": engines})
    with pytest.raises(ValueError, match="invalid engine module"):
        vendor_module(bundle, MXKN)


def test_unknown_bundle_lists_available_bundles() -> None:
    with pytest.raises(FileNotFoundError, match=DEFAULT_BUNDLE):
        read_bundle("no_such_bundle")


# ----------------------------------------------------------------------------- CUDA

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"
)


def _golden() -> dict[str, dict[str, torch.Tensor]]:
    assert hashlib.sha256(GOLDEN.read_bytes()).hexdigest() == GOLDEN_SHA256
    reference = torch.load(GOLDEN, weights_only=True)
    assert reference["provenance"]["upstream_commit"] == AIRAN_COMMIT
    assert reference["provenance"]["device"] == "cuda"
    assert reference["provenance"]["payload_sha256"] == {
        key: value["sha256"] for key, value in BUNDLE.manifest["files"].items()
    }
    return reference["cases"]


@pytest.mark.parametrize("reference", ["missing", "corrupt"])
def test_invalid_golden_fixture_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference: str
) -> None:
    fixture = tmp_path / "golden.pt"
    if reference == "corrupt":
        fixture.write_bytes(b"corrupt reference data")
    monkeypatch.setitem(globals(), "GOLDEN", fixture)
    with pytest.raises((FileNotFoundError, AssertionError)):
        _golden()


def test_golden_fixture_covers_every_plan_and_the_narrow_bands() -> None:
    golden = _golden()
    extents = {int(case["x"].shape[1]) for case in golden.values()}
    assert extents == {plan.frequency_extent for plan in CONTRACT.plans}
    assert {"plan0_1prb", "plan0_2prb"} <= set(golden)
    assert golden["plan0_1prb"]["vhi"].tolist() == [-1]
    for case in golden.values():
        prepared = network_input(
            case["pilots"], CONTRACT, ports=tuple(case["ports"].tolist())
        )
        assert prepared.start == int(case["start"])
        assert torch.equal(prepared.vlo, case["vlo"])
        assert torch.equal(prepared.vhi, case["vhi"])
        torch.testing.assert_close(prepared.norm, case["norm"], rtol=1e-6, atol=0)
        torch.testing.assert_close(
            prepared.x.float(), case["x"].float(), rtol=1e-3, atol=1e-3
        )


def test_mxkn_preprocessing_matches_upstream_f10_on_cpu() -> None:
    """Check padding, CUDA-order RMS and FP16 scaling against upstream goldens."""
    from ml.chest.airan.padding import cdm_layers

    wrapper = vendor_module(BUNDLE, MXKN).mxkn_infer.wrapper_in
    for name, case in _golden().items():
        pilots = case["pilots"]
        ports = tuple(case["ports"].tolist())
        x, norm, start, vlo, vhi = wrapper(
            pilots.permute(1, 0, 2),
            case["x"].shape[1],
            padding=CONTRACT.padding,
            cdm=cdm_layers(ports, pilots.device),
        )
        torch.testing.assert_close(
            x.transpose(1, 2).half(), case["x"], rtol=0, atol=0, msg=name
        )
        assert torch.equal(norm, case["norm"]), name
        assert start == int(case["start"]), name
        assert torch.equal(vlo, case["vlo"]) and torch.equal(vhi, case["vhi"]), name


@pytest.mark.gpu
@requires_cuda
def test_golden_fixture_reproduces_on_cuda() -> None:
    estimator = MlChannelEstimator(device="cuda")
    for name, case in _golden().items():
        prepared = estimator.network_input(
            case["pilots"], ports=tuple(case["ports"].tolist())
        )
        torch.testing.assert_close(
            prepared.x.cpu().float(), case["x"].float(), rtol=1e-3, atol=1e-3
        )
        golden_input = replace(
            prepared,
            x=case["x"].cuda(),
            vlo=case["vlo"].cuda(),
            vhi=case["vhi"].cuda(),
        )
        with torch.no_grad():
            output = estimator.forward(golden_input)
            again = estimator.forward(golden_input)
        assert torch.equal(output, again), name
        assert output.shape == case["y"].shape
        error = (output.cpu().float() - case["y"].float()).square().mean().sqrt()
        reference = case["y"].float().square().mean().sqrt()
        assert float(error / reference) < 5e-3, name


@pytest.mark.gpu
@requires_cuda
def test_prepared_estimator_supports_runtime_resource_accounting() -> None:
    from aerial_lls.runtime.resources import resource_bytes

    estimator = MlChannelEstimator(device="cuda")
    storages = {
        tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
        for tensor in estimator.network.params.values()
        if isinstance(tensor, torch.Tensor)
    }
    assert resource_bytes(estimator) >= sum(storages.values()) > 0


@pytest.mark.gpu
@requires_cuda
@pytest.mark.parametrize("n_prb", [1, 2, 33])
def test_cuda_run_is_finite_and_graph_capturable(n_prb: int) -> None:
    estimator = MlChannelEstimator(device="cuda")
    pilots = _pilots(n_prb).cuda()
    kwargs = dict(
        ports=(0, 1),
        start_prb_one_based=3,
        n_subcarriers=12 * 40,
    )
    eager = estimator.run(pilots, **kwargs)
    assert bool(torch.isfinite(eager).all())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        estimator.run(pilots, **kwargs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = estimator.run(pilots, **kwargs)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)
