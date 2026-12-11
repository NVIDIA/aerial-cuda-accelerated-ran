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

"""Mixed-pattern inventory, scheduling, and resolved radio configurations."""

import pytest

from aerial_lls.catalogs.mixed_downlink import config_catalog as dl
from aerial_lls.catalogs.mixed_uplink import config_catalog as ul
from aerial_lls.catalogs.patterns import (
    configured_pattern_tv_case_ids,
    resolve_perf_pattern,
)

SEED_OFFSETS = {
    9076: 100,
    9116: 200,
    9154: 300,
    9156: 500,
    9196: 200,
    9236: 1500,
    9249: 800,
    9273: 900,
    9276: 400,
    9285: 391,
    9316: 100,
    9356: 2700,
    9097: 200,
    **dict.fromkeys(
        (9080, 9085, 9103, 9104, 9155, 9166, 9271, 9355, 9388, 9390, 9393), 100
    ),
}


@pytest.mark.parametrize(
    "pattern,dl_start,dl_stop,ul_start,ul_stop",
    [
        (109, 8872, 8992, 9076, 9236),
        (110, 8992, 9112, 9236, 9396),
        (203, 13967, 14012, 9016, 9076),
    ],
)
def test_pattern_inventory_contains_every_required_mixed_case(
    pattern: int, dl_start: int, dl_stop: int, ul_start: int, ul_stop: int
) -> None:
    from aerial_lls.catalogs.mixed_downlink import configured_dlmix_case_ids
    from aerial_lls.catalogs.mixed_uplink import configured_ulmix_case_ids

    assert set(range(dl_start, dl_stop)) <= set(configured_dlmix_case_ids())
    assert set(range(ul_start, ul_stop)) <= set(configured_ulmix_case_ids())


@pytest.mark.parametrize(
    "pattern,ds,de,us,ue,cells,keep",
    [
        (109, 8872, 8992, 9076, 9236, 40, 1),
        (110, 8992, 9112, 9236, 9396, 40, 1),
        (203, 13967, 14012, 9016, 9076, 15, 6),
    ],
)
def test_patterns_ranges_stride_and_membership(
    pattern: int, ds: int, de: int, us: int, ue: int, cells: int, keep: int
) -> None:
    from aerial_lls.catalogs.mixed_downlink.config import (
        compact_dlmix_case_ids,
        full_dlmix_case_ids,
    )
    from aerial_lls.catalogs.mixed_uplink.config import (
        compact_ulmix_case_ids,
        full_ulmix_case_ids,
    )

    assert resolve_perf_pattern(pattern).pattern_id == str(pattern)
    assert configured_pattern_tv_case_ids(pattern, "dlmix") == tuple(range(ds, de))
    assert configured_pattern_tv_case_ids(pattern, "ulmix") == tuple(range(us, ue))
    for start, stop, compact, full in [
        (ds, de, compact_dlmix_case_ids(), full_dlmix_case_ids()),
        (us, ue, compact_ulmix_case_ids(), full_ulmix_case_ids()),
    ]:
        required = {
            base + offset
            for base in range(start, stop, cells)
            for offset in range(keep)
        }
        curated = {
            8872: {8872, 8918, 8950},
            8992: {9008, 9010, 9019},
            13967: {13986, 13985, 13967},
            9016: {9020, 9035, 9050, 9065, 9046, 9059, 9075},
            9076: {9152, 9154, 9156},
            9236: {9249, 9273, 9285},
        }[start]
        assert set(range(start, stop)) & set(compact) == required | curated
        assert set(range(start, stop)) & set(full) == required | curated


@pytest.mark.parametrize("case", (9076, 9116, 9156, 9196, 9236, 9276, 9316, 9356))
def test_heterogeneous_ul_per_ue_limits_snr_and_p2p(case: int) -> None:
    system = ul.build_system(case)
    assert system.carrier.N_grid_size_mu == 273
    assert [p.nrOfLayers for p in system.pusch] == [1, 1, 2, 2, 2, 2, 4, 4]
    assert [p.mcsIndex for p in system.pusch] == [4, 4, 10, 10, 18, 18, 25, 25]
    assert [p.ldpcMaxNumItrPerUe for p in system.pusch] == [4, 4, 8, 8, 20, 20, 6, 6]
    assert all(p.ldpcEarlyTerminationPerUe == 1 for p in system.pusch)
    assert system.SimCtrl.alg.LDPC_DMI_method == "per_UE"
    assert system.SimCtrl.alg.LDPC_maxItr == 20
    assert system.SimCtrl.alg.LDPC_enableEarlyTerm == 1
    snrs = (
        [5.5, 5.5, 10.25, 10.25, 17.4, 17.4, 26, 26]
        if case < 9236
        else [5.6, 5.6, 10.25, 10.25, 17.5, 17.5, 26.2, 26.2]
    )
    for channel, snr in zip(system.Chan, snrs, strict=False):
        assert channel.type == "P2P"
        assert channel.gain == pytest.approx(10 ** ((snr - system.Chan[0].SNR) / 20))
    from aerial_lls.catalogs.mixed_uplink.model import build_ulmix_case_config

    configs = build_ulmix_case_config(case).pusch
    assert [p.receiver.ldpc_max_iterations_per_ue for p in configs] == [
        4,
        4,
        8,
        8,
        20,
        20,
        6,
        6,
    ]
    assert all(p.receiver.ldpc_early_termination_per_ue_enabled for p in configs)
    assert all(p.channel.channel_type == "P2P" for p in configs)
    if case >= 9236:
        assert max(p.rbStart + p.rbSize for p in system.pusch) <= 136
        assert all(p.BWPSize == 273 for p in system.pusch)
        assert all(p.type != "P2P" for p in system.Chan[8:])


@pytest.mark.parametrize("case,offset", SEED_OFFSETS.items())
def test_each_validated_pusch_seed_exception_reaches_channel(
    case: int, offset: int
) -> None:
    assert {p.seed for p in ul.build_system(case).pusch} == {case + offset}


@pytest.mark.parametrize("case", (8872, 8912, 8952, 8992, 9032, 9072))
def test_heterogeneous_dl_per_ue_snr_and_precoding(case: int) -> None:
    system = dl.build_system(case)
    assert system.carrier.N_grid_size_mu == 273
    assert [p.nrOfLayers for p in system.pdsch] == [1, 1, 2, 2, 2, 4]
    assert [p.prcdBf for p in system.pdsch] == [4, 4, 8, 8, 8, 14]
    snrs = (
        [5.5, 5.5, 10.25, 10.25, 17.4, 26]
        if case < 8992
        else [5.6, 5.6, 10.25, 10.25, 17.5, 26.2]
    )
    assert [channel.SNR for channel in system.Chan[:6]] == snrs
    assert [p.dciUL for p in system.pdcch] == [1, 0, 0]
    if case >= 8992:
        assert max(p.rbStart + p.rbSize for p in system.pdsch) == 136
        assert max(len(p.coresetMap) for p in system.pdcch) == 22
        if case < 9072:
            assert all(p.NrOfRBs == 136 for p in system.csirs)


@pytest.mark.parametrize("case", (9016, 9031, 9046, 9061))
def test_pattern_203_ul_mu_mimo(case: int) -> None:
    system = ul.build_system(case)
    assert len(system.pusch) == 8
    assert [p.portIdx for p in system.pusch] == list(range(8))
    assert all(
        p.nrOfLayers == 1 and p.idxUeg == 0 and p.digBFInterfaces == 0
        for p in system.pusch
    )
    assert system.SimCtrl.alg.LDPC_maxItr == 10
    assert system.SimCtrl.alg.LDPC_DMI_method == "fixed"


@pytest.mark.parametrize("case", (13967, 13968, 13982, 13997))
def test_pattern_203_dl_mu_mimo_and_trs(case: int) -> None:
    system = dl.build_system(case)
    assert len(system.pdsch) == 16
    assert all(
        p.nrOfLayers == 1 and p.idxUeg == 0 and p.digBFInterfaces == 0
        for p in system.pdsch
    )
    if case < 13997:
        assert [p.SymbL0 for p in system.csirs[:2]] == (
            [4, 8] if (case - 13967) % 15 % 2 == 0 else [5, 9]
        )


@pytest.mark.parametrize(
    "case,physical_cell_id,trs_symbols",
    [
        (8873, 42, [5, 9]),
        (8911, 80, [5, 9]),
        (8991, 80, []),
        (8993, 42, [5, 9]),
        (9031, 80, [5, 9]),
        (9111, 80, []),
        (13981, 55, [4, 8]),
        (14011, 55, []),
    ],
)
def test_downlink_cell_boundaries_preserve_identity_and_trs(
    case: int, physical_cell_id: int, trs_symbols: list[int]
) -> None:
    system = dl.build_system(case)
    assert system.carrier.N_ID_CELL == physical_cell_id
    active_csirs = system.csirs[: int(system.testAlloc.csirs)]
    assert [p.SymbL0 for p in active_csirs[:2]] == trs_symbols


@pytest.mark.parametrize(
    "case,physical_cell_id,first_rnti",
    [
        (9115, 80, 631),
        (9235, 80, 655),
        (9275, 80, 631),
        (9395, 80, 655),
        # Dynamic beamforming shares the BFW RNTIs across cells.
        (9030, 55, 7),
        (9075, 55, 31),
    ],
)
def test_uplink_cell_boundaries_preserve_identity_and_rnti(
    case: int, physical_cell_id: int, first_rnti: int
) -> None:
    system = ul.build_system(case)
    assert system.carrier.N_ID_CELL == physical_cell_id
    assert system.pusch[0].RNTI == first_rnti


def test_shifted_srs_763_rntis() -> None:
    assert [p.RNTI for p in ul.build_system(763).srs] == list(range(9, 17))
