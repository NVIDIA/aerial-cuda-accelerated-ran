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

"""LLS exports retain physical totals when TDD slots are inactive."""

from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pytest
import torch

import aerial_sls as sls


class _PortOverrides(TypedDict, total=False):
    downlink_fronthaul_ports: int
    uplink_fronthaul_ports: int
    srs_fronthaul_ports: int


@pytest.mark.slow
@pytest.mark.parametrize(
    "ports",
    [
        {"downlink_fronthaul_ports": 4, "uplink_fronthaul_ports": 4, "srs_fronthaul_ports": 8},
        {"downlink_fronthaul_ports": 4},
        {"srs_fronthaul_ports": 4},
        {},
    ],
)
def test_tdd_median_cell_uses_delivered_bits_from_active_slots(
    tmp_path: Path, ports: _PortOverrides
) -> None:
    """Check median selection over active slots and integer interface metadata.

    Both NPZ archives carry only the explicitly configured interface counts.

    Args:
        tmp_path: Temporary directory for the real simulation export.
        ports: Interface counts configured for this export.
    """
    simulation = sls.Simulation(
        sls.Scene(
            num_tiers=0,
            num_ues_cell=2,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 2),
        ),
        channel=sls.Channel(backend="native"),
        phy=sls.Phy(
            bandwidth_mhz=10,
            receiver_num_threads=1,
            **ports,
        ),
        scheduler=sls.Scheduler(num_threads=1, max_mu_ues=2),
        sim=sls.SimConfig(duplex="TDD", num_slots=5, seed=3),
        runtime=sls.RuntimeContext(device="cpu"),
    )
    directory = tmp_path / "lls"
    results = simulation.dump_lls(directory, cells="median")
    assert results.downlink is not None
    active = results.downlink.active_slot_mask
    assert not active.all()
    assert torch.isnan(results.downlink.cell_tbs[0, :, ~active]).all()
    totals = results.downlink.cell_tbs[0, :, active].sum(dim=-1)
    cell = int(torch.argsort(totals, stable=True)[(len(totals) - 1) // 2]) + 1

    for archive in ("channel.npz", "bfw.npz"):
        with np.load(directory / archive, allow_pickle=False) as exported:
            assert exported["metadata/schema_version"] == 1
            for name in (
                "downlink_fronthaul_ports",
                "uplink_fronthaul_ports",
                "srs_fronthaul_ports",
            ):
                key = f"metadata/{name}"
                if name not in ports:
                    assert key not in exported
                    continue
                value = exported[key].tolist()
                assert type(value) is int
                assert value == ports[name]
            np.testing.assert_array_equal(exported["metadata/cell_delivered_bits"], totals.numpy())
            np.testing.assert_array_equal(exported["metadata/cell_indices"], [cell])
            np.testing.assert_array_equal(exported["metadata/slot_indices"], [1, 2, 3])


@pytest.mark.parametrize(
    "field", ["downlink_fronthaul_ports", "uplink_fronthaul_ports", "srs_fronthaul_ports"]
)
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_export_interface_counts_require_positive_integers(field: str, value: Any) -> None:
    """Reject invalid target counts rather than silently selecting a consumer default."""
    with pytest.raises(ValueError, match="positive integer"):
        sls.Phy(**{field: value})


def test_unspecified_export_interfaces_remain_unspecified() -> None:
    """The default configuration leaves interface counts to the dump consumer."""
    phy = sls.Phy()
    assert phy.downlink_fronthaul_ports is None
    assert phy.uplink_fronthaul_ports is None
    assert phy.srs_fronthaul_ports is None
