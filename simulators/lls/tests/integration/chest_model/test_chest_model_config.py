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

"""Campaign presets retain donor behavior and independent RNG coordinates."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from aerial_lls.chest_model.config import CampaignConfig, make_pusch_config, seed_for
from aerial_lls.pusch.performance_config import performance_case_config


def _config(**changes: Any) -> CampaignConfig:
    options = dict(families=("dmrs",), bs_rx=(4,), drops=1, bootstrap_replicates=32)
    options.update(changes)
    return CampaignConfig(**options)


def test_defaults_and_case_variants_preserve_layer_power_and_slot_identity() -> None:
    defaults = CampaignConfig()
    assert defaults.snr_db == (-10, -5, 0, 5, 10, 15, 20, 25, 30)
    assert defaults.drops == 1000 and defaults.slots_per_drop == 1
    assert defaults.actual_slots_per_drop == 1
    study = _config(slots_per_drop=21)
    assert study.frames == 2
    donor = performance_case_config(7915)
    for name, selector in [("ms-mmse", 1), ("dft", 4), ("rkhs", 2)]:
        case = make_pusch_config(study, layers=2, estimator=name, slot_index=21)
        assert case.receiver.channel_estimator == selector
        assert case.normalize_power_over_layers
        assert case.allocation.layers == case.carrier.tx_antennas == 2
        assert case.channel.output_antennas == 4
        assert case.carrier.slot_index == 1
        assert case.carrier.frame_slot_index == 1
    assert performance_case_config(7915) == donor


@pytest.mark.parametrize(
    "changes",
    [
        dict(families=()),
        dict(families=("bad",)),
        dict(families=("dmrs", "dmrs")),
        dict(dmrs_estimators=("mmse",)),
        dict(channel_model="bad"),
        dict(layers=(True,)),
        dict(layers=(3,)),
        dict(snr_db=(0.0, float("nan"))),
        dict(snr_db=(0.0, 0.0)),
        dict(drops=True),
        dict(slots_per_drop=0),
        dict(seed=-1),
        dict(precision="fp16"),
        dict(backend="bad"),
        dict(speed_kmph=-1.0),
        dict(resource_blocks=0),
        dict(device="invalid"),
    ],
)
def test_invalid_or_ambiguous_campaign_inputs_fail(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _config(**changes)


def test_seed_namespaces_are_stable_disjoint_and_independent_of_order() -> None:
    first = _config(
        channel_model="uma-los", dmrs_estimators=("rkhs", "dft"), snr_db=(30.0, 0.0)
    )
    second = replace(first, dmrs_estimators=("dft",), snr_db=(0.0,))
    seeds = [
        seed_for(
            first,
            name,
            channel="uma-los",
            drop=2,
            slot=3 if name in ("payload", "noise") else None,
        )
        for name in ("geometry", "channel", "payload", "noise")
    ]
    assert len(set(seeds)) == 4
    for name, seed in zip(
        ("geometry", "channel", "payload", "noise"), seeds, strict=True
    ):
        assert seed == seed_for(
            second,
            name,
            channel="uma-los",
            drop=2,
            slot=3 if name in ("payload", "noise") else None,
        )
        assert 0 <= seed < 2**63
    assert seed_for(first, "payload", channel="awgn", drop=0, slot=0) != seed_for(
        first, "payload", channel="awgn", drop=0, slot=1
    )
    assert seed_for(first, "channel", channel="awgn", drop=0) != seed_for(
        first, "channel", channel="uma-los", drop=0
    )


def test_cuda_alias_is_canonicalized_before_tensor_device_comparison() -> None:
    assert _config(device="cuda").device == "cuda:0"
    assert _config(device="cpu:0").device == "cpu"


@pytest.mark.parametrize("snr", [-4000.0, 4000.0])
def test_snr_rejects_unrepresentable_noise_variance(snr: float) -> None:
    with pytest.raises(ValueError):
        _config(snr_db=(snr,))


def test_reference_wheel_cannot_silently_use_native_large_panel() -> None:
    with pytest.raises(ValueError, match="four-port"):
        _config(bs_rx=(16,), backend="gpu3gppchan")


def test_reference_binary_change_invalidates_resume_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.metadata

    from aerial_lls.chest_model import campaign, channels

    monkeypatch.setattr(
        importlib.metadata, "version", lambda name: "synthetic-reference-stack"
    )
    state = {"binary": "a" * 64}
    monkeypatch.setattr(
        channels,
        "_wheel_identity",
        lambda: dict(version="0.1.6", binaries={"synthetic.so": state["binary"]}),
    )
    config = _config(backend="gpu3gppchan")
    before = campaign._manifest(config, 1, ("cpu",))
    campaign._prepare_manifest(tmp_path, before, False)
    state["binary"] = "b" * 64
    after = campaign._manifest(config, 1, ("cpu",))
    assert before["identity"] != after["identity"]
    with pytest.raises(ValueError, match="mismatch"):
        campaign._prepare_manifest(tmp_path, after, True)
