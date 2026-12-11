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

"""Mixed-channel diagnostics reject bad maps and display actual grid magnitudes."""

import importlib
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

_DL = "aerial_lls.catalogs.mixed_downlink._generated_compatibility_builder"
_UL = "aerial_lls.catalogs.mixed_uplink._generated_compatibility_builder"


@pytest.mark.parametrize("kind", ["trs", "zp"])
def test_bad_beam_map_reports_values_without_mutating_config(kind: str) -> None:
    builder = importlib.import_module(_DL)
    holder = NS(beamIdx=np.asarray([77]))
    system = NS(csirs={1: holder})
    helper = getattr(builder, f"_apply_dlmix_{kind}_beam_map")
    with pytest.raises(RuntimeError, match=r"mapping error:.*3.*100.*\[\s*9\s+11\]"):
        helper(system, 1, 100, lambda case: builder.matlabarray([9, 11]), 3, 4)
    np.testing.assert_array_equal(holder.beamIdx, [77])


@pytest.mark.parametrize("kind", ["trs", "zp"])
def test_valid_beam_map_retains_authored_offset(kind: str) -> None:
    builder = importlib.import_module(_DL)
    holder = NS()
    helper = getattr(builder, f"_apply_dlmix_{kind}_beam_map")
    helper(
        NS(csirs={1: holder}), 1, 100, lambda case: builder.matlabarray([9, 11]), 2, 4
    )
    np.testing.assert_array_equal(np.asarray(holder.beamIdx), [[13, 15]])


def test_insufficient_nzp_slice_reports_requested_and_available_beams() -> None:
    builder = importlib.import_module(_DL)
    with pytest.raises(RuntimeError, match=r"need 3 beams.*100.*2.*0"):
        builder._apply_dlmix_nzp_beam_slice(
            SysPar=NS(),
            idxUe=1,
            caseNum=100,
            digBFInterfaces=3,
            nzpReadOffset=1,
            fullCsiBeamIdx=builder.matlabarray([9, 11]),
            beamIdx_static_offset=4,
        )


def test_unconsumed_nzp_map_reports_used_and_available_beams() -> None:
    builder = importlib.import_module(_DL)
    with pytest.raises(RuntimeError, match=r"100.*2 entries.*1"):
        builder._validate_dlmix_nzp_beam_consumption(
            CsiBeamIdxMap=NS(isKey=lambda case: True),
            caseNum=100,
            nzpReadOffset=2,
            fullCsiBeamIdx=builder.matlabarray([9, 11]),
        )


def _run_grid_diagnostic(direction: str, grid, *, enabled: bool) -> None:
    system = NS(SimCtrl=NS(plotFigure=NS(tfGrid=enabled)))
    if direction == "downlink":
        builder = importlib.import_module(_DL)
        builder._plot_dlmix_time_frequency_grid(system, NS(Phy=NS(tx=NS(Xtf=grid))))
    else:
        builder = importlib.import_module(_UL)
        cells = np.empty((1, 7), dtype=object)
        cells[0] = [504, 0, 1, [], [], [], []]
        builder._report_ulmix_case_diagnostics(
            False,
            builder.cellarray(cells),
            1,
            NS(negTV=NS(enable=0)),
            system,
            NS(Phy=NS(rx=NS(Xtf=grid))),
        )


@pytest.mark.parametrize("direction", ["downlink", "uplink"])
@pytest.mark.parametrize("tensor", [False, True])
def test_enabled_grid_plot_uses_first_antenna_without_mutating_input(
    direction: str, tensor: bool, monkeypatch
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    values = np.arange(24).reshape(3, 4, 2).astype(np.complex128) + 2j
    values[:, :, 1] += 100
    grid = torch.from_numpy(values.copy()) if tensor else values.copy()
    original = grid.clone() if tensor else grid.copy()
    shown = []
    monkeypatch.setattr(plt, "show", lambda *, block: shown.append(block))
    existing = set(plt.get_fignums())
    try:
        _run_grid_diagnostic(direction, grid, enabled=True)
        created = set(plt.get_fignums()) - existing
        assert len(created) == 1
        figure = plt.figure(created.pop())
        axis = figure.axes[0]
        np.testing.assert_array_equal(
            axis.collections[0].get_array(), np.abs(values[:, :, 0])
        )
        assert axis.get_xlabel() == "OFDM symbol"
        assert axis.get_ylabel() == "Subcarrier"
        assert direction.capitalize() in axis.get_title()
        assert shown == [False]
        if tensor:
            assert torch.equal(grid, original)
        else:
            np.testing.assert_array_equal(grid, original)
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


@pytest.mark.parametrize("direction", ["downlink", "uplink"])
def test_disabled_grid_plot_does_not_materialize_input(direction: str) -> None:
    class UnavailableGrid:
        def __array__(self, *args, **kwargs):
            raise AssertionError("disabled plot read the grid")

    _run_grid_diagnostic(direction, UnavailableGrid(), enabled=False)


@pytest.mark.parametrize("direction", ["downlink", "uplink"])
@pytest.mark.parametrize("shape", [(3, 4), (0, 4, 1), (3, 0, 1), (3, 4, 0)])
def test_enabled_plot_rejects_missing_grid_axes(
    direction: str, shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="nonempty subcarrier, symbol and antenna"):
        _run_grid_diagnostic(direction, np.zeros(shape), enabled=True)


def test_invalid_mimo_carrier_reports_the_authored_minimum() -> None:
    builder = importlib.import_module(_DL)
    absent_map = NS(isKey=lambda case: False)
    with pytest.raises(
        RuntimeError, match="Case 100: Nant_UE must be greater than or equal to 32"
    ):
        builder._apply_dlmix_carrier_fields(
            SysPar=NS(carrier=NS()),
            CFG_Cell=builder.matlabarray([[1, 273, 0, 64, 4]]),
            idxCfg=1,
            CellIdxInPatternMap=absent_map,
            caseNum=100,
            DuplexModeMap=absent_map,
            MIMO_64TR_TC=builder.matlabarray([100]),
        )
