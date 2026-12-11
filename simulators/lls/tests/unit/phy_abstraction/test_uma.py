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


"""The shared UMa physical reference and retained parent behavior."""

import importlib
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.phy_abstraction.uma import UMA_REFERENCE, sample_serving_link
from tests.support.phy_abstraction import small_native_siso_config as _native_config


def test_optional_uma_versions_are_provenance_not_a_record_file_gate(monkeypatch):
    versions = {"gpu3gppchan": "0.1.6", "cupy-cuda13x": "14.2.0"}
    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: SimpleNamespace(version=versions[name], read_text=lambda _: None),
    )
    assert _adapter()._software_identity() == versions


def test_missing_optional_distribution_metadata_does_not_gate_uma(monkeypatch):
    def absent(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "distribution", absent)
    assert _adapter()._software_identity() == {
        "gpu3gppchan": "unknown",
        "cupy-cuda13x": "unknown",
    }


def test_frozen_legacy_uma_identity_retains_its_original_package_check(monkeypatch):
    versions = {
        "cu3gppchan": "0.1.3",
        "gpu3gppchan": "0.1.6",
        "cupy-cuda13x": "14.2.0",
    }
    monkeypatch.setattr(importlib.metadata, "version", versions.__getitem__)
    parent = _fixture_parent()
    metadata = parent.report()
    metadata["software_identity"] = {
        "cu3gppchan": "0.1.3",
        "cupy-cuda13x": "14.2.0",
    }
    parent = replace(parent, metadata=metadata)
    parent.validate()
    versions["cu3gppchan"] = "0.1.4"
    with pytest.raises(ValueError, match="stack changed"):
        parent.validate()


def test_current_uma_identity_rejects_changed_generator_stack(monkeypatch):
    versions = {"gpu3gppchan": "0.1.6", "cupy-cuda13x": "14.2.0"}
    monkeypatch.setattr(importlib.metadata, "version", versions.__getitem__)
    parent = _fixture_parent()
    metadata = parent.report()
    metadata["software_identity"] = dict(versions)
    parent = replace(parent, metadata=metadata)
    parent.validate()
    versions["gpu3gppchan"] = "0.1.7"
    with pytest.raises(ValueError, match="stack changed"):
        parent.validate()


def test_frozen_siso_configuration_constructs_with_current_optional_wheel():
    module = pytest.importorskip("gpu3gppchan")
    geometry = sample_serving_link(UMA_REFERENCE, geometry_seed=22)
    config = _adapter().build_uma_config(
        module, UMA_REFERENCE, geometry, channel_seed=101
    )
    panels = config["external_config"].ant_panel_config
    assert [panel.n_ant for panel in panels] == [1, 1]
    assert all(list(panel.ant_size) == [1, 1, 1, 1, 1] for panel in panels)
    assert all(list(panel.ant_polar_angles) == [0.0, 0.0] for panel in panels)
    with pytest.raises(ValueError, match="capacity"):
        panels[1].ant_polar_angles = [0.0]
    assert list(panels[1].ant_polar_angles) == [0.0, 0.0]


def test_physical_uma_generation_imports_current_optional_package(monkeypatch):
    from contextlib import nullcontext

    from aerial_lls.phy_abstraction import awgn

    module = _adapter()
    api = _external_config_api()

    class ConstructorReached(RuntimeError):
        pass

    def construct(**_config):
        raise ConstructorReached

    api.StatisticalChannel = construct
    optional = {
        "gpu3gppchan": api,
        "cupy": SimpleNamespace(cuda=SimpleNamespace(Device=lambda _: nullcontext())),
    }
    monkeypatch.setattr(importlib, "import_module", optional.__getitem__)
    monkeypatch.setattr(module, "_software_identity", lambda: {})
    monkeypatch.setattr(awgn, "_device", lambda *a, **k: (torch.device("cuda:0"), None))
    with pytest.raises(ConstructorReached):
        module.generate_uma_parent(
            UMA_REFERENCE,
            sample_serving_link(UMA_REFERENCE, geometry_seed=22),
            channel_seed=101,
        )


def _uma():
    try:
        return importlib.import_module("aerial_lls.phy_abstraction.uma")
    except ModuleNotFoundError:
        pytest.fail("native UMa preparation is missing")


def test_uma_removes_only_reported_gain_and_preserves_fading_variation():
    module = _uma()
    raw = torch.tensor([10.0 + 0j, 20.0 + 0j], dtype=torch.complex64)
    result = module.remove_reported_large_scale_gain(raw, 20.0)
    assert result.dtype == torch.complex64 and torch.equal(
        raw, torch.tensor([10.0 + 0j, 20.0 + 0j], dtype=torch.complex64)
    )
    assert result.tolist() == pytest.approx([1.0 + 0j, 2.0 + 0j])
    assert module.remove_reported_large_scale_gain(
        raw * 2, 20.0
    ).tolist() == pytest.approx([2.0 + 0j, 4.0 + 0j])
    with pytest.raises(ValueError):
        module.remove_reported_large_scale_gain(raw, float("nan"))
    with pytest.raises(ValueError):
        module.remove_reported_large_scale_gain(raw.real, 20.0)


def _adapter():
    name = "aerial_lls.phy_abstraction.uma"
    assert importlib.util.find_spec(name) is not None, (
        "native cu3gpp configuration adapter missing"
    )
    return importlib.import_module(name)


def _external_config_api():
    # Only external configuration constructors are substituted: the real
    # adapter must supply their values. No CUDA simulation is faked.
    names = (
        "AntPanelConfig",
        "CellParam",
        "UtParamCfg",
        "SimConfig",
        "SystemLevelConfig",
        "LinkLevelConfig",
        "ExternalConfig",
    )
    api = SimpleNamespace(**{name: SimpleNamespace for name in names})
    api.Coordinate = lambda x, y, z: (x, y, z)
    api.Scenario = SimpleNamespace(UMa="UMa")
    return api


@pytest.mark.parametrize("condition", (UMA_REFERENCE,))
def test_native_uma_config_preserves_full_three_sector_topology(condition):
    geometry = sample_serving_link(condition, geometry_seed=123456)
    config = _adapter().build_uma_config(
        _external_config_api(), condition, geometry, channel_seed=4294967295
    )
    assert config["rand_seed"] == 4294967295
    sim = config["sim_config"]
    assert (sim.center_freq_hz, sim.bandwidth_hz, sim.sc_spacing_hz) == (
        3.5e9,
        100e6,
        30e3,
    )
    assert (sim.fft_size, sim.n_prb, sim.n_prbg) == (4096, 273, 273)
    assert (sim.run_mode, sim.internal_memory_mode, sim.freq_convert_type) == (4, 1, 1)
    assert (sim.n_snapshot_per_slot, sim.sc_sampling, sim.cpu_only_mode) == (1, 1, 0)
    system = config["system_level_config"]
    assert (system.scenario, system.n_site, system.n_sector_per_site, system.n_ut) == (
        "UMa",
        1,
        3,
        1,
    )
    assert system.isd == condition.isd_m
    external = config["external_config"]
    assert [cell.cid for cell in external.cell_config] == [0, 1, 2]
    assert [cell.ant_panel_orientation[1] for cell in external.cell_config] == [
        30.0,
        150.0,
        270.0,
    ]
    assert all(
        cell.ant_panel_orientation[0] == condition.downtilt_deg
        for cell in external.cell_config
    )
    assert all(cell.loc == (0.0, 0.0, 25.0) for cell in external.cell_config)
    assert [panel.n_ant for panel in external.ant_panel_config] == [1, 1]
    assert [panel.ant_model for panel in external.ant_panel_config] == [1, 0]
    assert all(
        panel.ant_size == [1, 1, 1, 1, 1] and panel.ant_polar_angles == [0.0, 0.0]
        for panel in external.ant_panel_config
    )
    ue = external.ut_config[0]
    assert ue.loc == geometry.ue_xyz_m
    assert ue.outdoor_ind == int(geometry.outdoor)
    assert ue.velocity == [3.0 / 3.6, 0.0, 0.0]
    assert config["link_level_config"].fast_fading_type == 0


@pytest.mark.parametrize("seed", [-1, 2**32, 2**63 - 1, True, 1.0])
def test_native_uma_rejects_non_uint32_physical_seed_before_external_construction(seed):
    condition = UMA_REFERENCE
    geometry = sample_serving_link(condition, geometry_seed=22)
    # An object without constructors proves validation happens first.
    with pytest.raises(ValueError, match="uint32"):
        _adapter().build_uma_config(object(), condition, geometry, channel_seed=seed)


@pytest.mark.parametrize("mutation", ["position", "sector", "seed"])
def test_native_uma_rejects_geometry_not_bound_to_declared_condition(mutation):
    condition = UMA_REFERENCE
    geometry = sample_serving_link(condition, geometry_seed=22)
    if mutation == "position":
        geometry = replace(geometry, ue_xyz_m=(0.0, 0.0, 1.5))
    elif mutation == "sector":
        geometry = replace(geometry, sector=(geometry.sector + 1) % 3)
    elif mutation == "seed":
        geometry = replace(geometry, geometry_seed=23)
    else:
        raise AssertionError("unexpected mutation")
    with pytest.raises(ValueError, match="geometry"):
        _adapter().build_uma_config(object(), condition, geometry, channel_seed=101)


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_physical_uma_generation_refuses_unadmitted_device_before_optional_import(
    device,
):
    module = _adapter()
    assert hasattr(module, "generate_uma_parent"), "physical UMa entry point missing"
    condition = UMA_REFERENCE
    with pytest.raises(ValueError, match="cuda:0"):
        module.generate_uma_parent(
            condition,
            sample_serving_link(condition, geometry_seed=22),
            channel_seed=101,
            device=device,
        )


def test_physical_uma_invalid_seed_is_rejected_before_cuda_admission(monkeypatch):
    from aerial_lls.phy_abstraction import awgn as measurement

    def forbidden_admission(*args, **kwargs):
        raise AssertionError("invalid physical inputs reached CUDA admission")

    monkeypatch.setattr(measurement, "_device", forbidden_admission)
    condition = UMA_REFERENCE
    with pytest.raises(ValueError, match="uint32"):
        _adapter().generate_uma_parent(
            condition,
            sample_serving_link(condition, geometry_seed=22),
            channel_seed=2**32,
            device="cuda:0",
        )


def _fixture_parent():
    module = _adapter()
    assert hasattr(module, "_seal_uma_parent"), "UMa raw parent sealing missing"
    condition = UMA_REFERENCE
    # Synthetic CPU CFR tests retention only, not generator physics.
    raw = torch.complex(
        torch.arange(1, 4097, dtype=torch.float32),
        torch.ones(4096, dtype=torch.float32),
    )
    return module._seal_uma_parent(
        condition,
        sample_serving_link(condition, geometry_seed=22),
        channel_seed=101,
        raw_cfr=raw,
        gain_db=20.0,
        los=True,
        software_identity={"fixture": "synthetic-cpu-not-physical-evidence"},
        device_uuid=None,
    )


def test_uma_parent_retains_raw_precision_and_gain_without_unit_power_normalization():
    parent = _fixture_parent()
    parent.validate()
    assert parent.raw_cfr.dtype == parent.decoder_cfr.dtype == torch.complex64
    assert parent.raw_cfr[0] == complex(1.0, 1.0)
    assert parent.decoder_cfr[0].item() == pytest.approx(complex(0.1, 0.1))
    assert parent.decoder_cfr[-1].item() == pytest.approx(complex(409.6, 0.1))
    assert parent.report()["runtime_eligibility"] == "not_granted"
    assert parent.report()["generator_precision"] == "complex64"


@pytest.mark.parametrize("mutation", ["raw", "decoder", "gain", "source", "seed"])
def test_uma_parent_rejects_mutable_or_substituted_parents(mutation):
    parent = _fixture_parent()
    if mutation == "raw":
        parent.raw_cfr.mul_(2.0)
    elif mutation == "decoder":
        parent.decoder_cfr.mul_(2.0)
    elif mutation == "gain":
        parent = replace(parent, gain_db=10.0)
    elif mutation == "seed":
        parent = replace(parent, channel_seed=102)
    else:
        metadata = parent.report()
        metadata["source_digest"] = "0" * 64
        parent = replace(parent, metadata=metadata)
    with pytest.raises(ValueError):
        parent.validate()


def test_uma_native_grid_preserves_centered_full_carrier_tones_and_generator_precision():
    parent = _fixture_parent()
    assert hasattr(parent, "native_cfr"), "explicit UMa native carrier mapping missing"
    cfr = parent.native_cfr(_native_config())
    # 4096 FFT minus 273*12 occupied tones leaves 410 tones on each side.
    # This is the FULL carrier, not a crop centered independently per grant.
    assert cfr.shape == (1, 1, 3276, 14) and cfr.dtype == torch.complex128
    assert cfr[0, 0, 0, 0].item() == pytest.approx(complex(41.1, 0.1))
    assert cfr[0, 0, 1638, 0].item() == pytest.approx(complex(204.9, 0.1))
    assert cfr[0, 0, -1, -1].item() == pytest.approx(complex(368.6, 0.1))
    assert parent.raw_cfr.dtype == parent.decoder_cfr.dtype == torch.complex64
    cfr.zero_()
    parent.validate()  # No returned-grid alias can modify retained parents.


@pytest.mark.parametrize("mutation", ["rank", "fft", "numerology", "slot"])
def test_uma_native_grid_rejects_undeclared_physical_carrier_or_rank(mutation):
    parent = _fixture_parent()
    assert hasattr(parent, "native_cfr"), "explicit UMa native carrier mapping missing"
    config = _native_config()
    if mutation == "rank":
        config = replace(config, allocation=replace(config.allocation, layers=2))
    elif mutation == "fft":
        config = replace(config, carrier=replace(config.carrier, fft_size=2048))
    elif mutation == "slot":
        config = replace(config, carrier=replace(config.carrier, slot_index=1))
    else:
        config = replace(config, carrier=replace(config.carrier, numerology=0))
    with pytest.raises(ValueError, match="carrier|SISO|snapshot"):
        parent.native_cfr(config)
