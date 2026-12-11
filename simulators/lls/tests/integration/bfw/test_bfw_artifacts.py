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

"""BFW FAPI and cuPHY serialization and public generation contracts."""

from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from aerial_lls.artifacts.bfw import write_bfw_fapi, write_bfw_gnb_cuphy
from aerial_lls.bfw import dependency_tv_ids, gentv_case_ids, resolve_gentv_case
from aerial_lls.runtime import ExecutionPolicy


@pytest.mark.parametrize(
    "case,source,rntis",
    [
        (9285, 783, (121, 122)),
        (9287, 803, (241,)),
        (9827, 763, (7,)),
        (9829, 763, (61,)),
        (9831, 763, (67,)),
        (9833, 783, (127, 128)),
        (9835, 783, (181, 182)),
        (9837, 783, (187, 188)),
        (9839, 803, (247,)),
        (9841, 803, (301,)),
        (9843, 803, (307,)),
    ],
)
def test_slot_bfw_preserves_chest_indices_with_shifted_rntis(
    case: int, source: int, rntis: tuple[int, ...], tmp_path: Path
) -> None:
    config = resolve_gentv_case(case)
    assert dependency_tv_ids(config) == (source,)
    assert config.groups[0].load_only
    path = write_bfw_fapi(
        tmp_path / "fapi.h5",
        SimpleNamespace(config=config, groups=(), estimate_buffers=()),
    )
    with h5py.File(path) as artifact:
        pdu = artifact["PDU1"][0]
        assert np.asarray(pdu["RNTI"]).reshape(-1).tolist() == list(rntis)
        assert np.asarray(pdu["srsChestBufferIndex"]).reshape(-1).tolist() == list(
            range(len(rntis))
        )


@pytest.mark.parametrize(
    "case,ranks,targets",
    [
        (9890, (2,) * 8, (-20, -10, 0, 10, 20, 30, 40, 50)),
        (
            9892,
            (2,) * 16,
            (-10, -5, 0, 5, 10, 15, 20, 25, 30, 35, 40, -10, 0, 10, 20, 30),
        ),
        (9894, (1, 2, 1, 2, 1, 2, 1, 2), (-10, 0, 10, 20, 30, 40, 5, 15)),
        (9896, (4, 4, 4, 4, 2, 2, 2, 2), (-10, 0, 10, 20, 30, 40, 5, 15)),
        (9898, (2,) * 8, None),
    ],
)
def test_ml_cases_emit_exact_layer_maps_and_optional_snr(
    case: int, ranks: tuple[int, ...], targets: tuple[float, ...] | None, tmp_path: Path
) -> None:
    config = resolve_gentv_case(case)
    group = config.groups[0]
    assert group.ue_indices == tuple(
        ue for ue, rank in enumerate(ranks) for _ in range(rank)
    )
    assert group.ue_layer_indices == tuple(
        layer for rank in ranks for layer in range(rank)
    )
    assert group.layer_count == sum(ranks)
    assert group.prb_group_count == 137
    assert group.target_snr_db == targets
    assert case in gentv_case_ids()
    result = SimpleNamespace(config=config, groups=(), estimate_buffers=())
    paths = (
        write_bfw_fapi(tmp_path / "fapi.h5", result),
        write_bfw_gnb_cuphy(tmp_path / "cuphy.h5", result),
    )
    for path, dataset in zip(paths, ("PDU1", "cuphyBfwUeGrpPrm")):
        with h5py.File(path) as artifact:
            data = artifact[dataset]
            assert ("snrDb" in data.dtype.names) == (targets is not None)
            if targets is not None:
                np.testing.assert_array_equal(data[0]["snrDb"], targets)
                assert data.dtype["snrDb"].base == np.dtype("<f4")


@pytest.mark.parametrize(
    "case,indices,prgs,starts,snr_counts",
    [
        (
            9900,
            ((0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7), (8, 8), (9, 9)),
            (137, 4, 3),
            (0, 0, 40),
            (8, 1, 1),
        ),
        (
            9902,
            (
                (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7),
                (10, 10, 11, 11),
                (8, 8),
            ),
            (137, 137, 4),
            (0, 0, 0),
            (8, 2, 1),
        ),
        (9904, ((8, 8), (9, 9)), (4, 3), (0, 40), (1, 1)),
    ],
)
def test_routing_case_layout_and_variable_length_snr(
    case: int,
    indices: tuple[tuple[int, ...], ...],
    prgs: tuple[int, ...],
    starts: tuple[int, ...],
    snr_counts: tuple[int, ...],
    tmp_path: Path,
) -> None:
    config = resolve_gentv_case(case)
    assert tuple(g.ue_indices for g in config.groups) == indices
    assert tuple(g.prb_group_count for g in config.groups) == prgs
    assert tuple(g.start_prb for g in config.groups) == starts
    assert config.rng_seed == 9900
    result = SimpleNamespace(config=config, groups=(), estimate_buffers=())
    path = write_bfw_gnb_cuphy(tmp_path / "cuphy.h5", result)
    with h5py.File(path) as artifact:
        for row, count in zip(artifact["cuphyBfwUeGrpPrm"], snr_counts):
            np.testing.assert_array_equal(
                np.asarray(row["snrDb"]).reshape(-1), [10] * count
            )


@pytest.mark.slow
@pytest.mark.parametrize("case,targets", [(9000, [-3.5] * 8), (9898, None)])
def test_target_snr_override_reaches_real_gentv_execution(
    tmp_path: Path, case: int, targets: list[float] | None
) -> None:
    from aerial_lls.bfw.catalogs.gentv import bfw_gentv_case, emit_bfw_gentv

    execution = bfw_gentv_case(case).run(
        policy=ExecutionPolicy(
            device="cpu", precision="fp64", noise_backend="threefry"
        ),
        target_snr_db=-3.5,
    )
    artifacts = emit_bfw_gentv(execution, tmp_path)
    with h5py.File(artifacts.gnb_fapi) as artifact:
        assert ("snrDb" in artifact["PDU1"].dtype.names) == (targets is not None)
        if targets is not None:
            np.testing.assert_array_equal(artifact["PDU1"][0]["snrDb"], targets)


@pytest.mark.parametrize(
    "case,targets",
    [(9890, (-20, -10, 0, 10, 20, 30, 40, 50)), (9898, None), (9904, (10,))],
)
def test_runtime_bfw_projections_preserve_signed_target_snr(
    case: int, targets: tuple[float, ...] | None, tmp_path: Path
) -> None:
    from aerial_lls.artifacts.bfw import write_legacy_bfw_gnb_cuphy
    from aerial_lls.artifacts.fapi import savePdu
    from aerial_lls.bfw.catalogs.yaml_config import bfw_yaml_configuration
    from aerial_lls.bfw.generator import _append_bfw_channel_parameters
    from aerial_lls.bfw.pdu import build_bfw_pdu
    from aerial_lls.interop.matlab.structure import from_plain, struct

    config = resolve_gentv_case(case)
    system = from_plain(bfw_yaml_configuration(config))
    pdu = build_bfw_pdu(struct(Config=system), 1)
    assert ("snrDb" in pdu) == (targets is not None)
    if targets is not None:
        np.testing.assert_array_equal(pdu.snrDb, targets)
    with h5py.File(tmp_path / "runtime-fapi.h5", "w") as artifact:
        savePdu(artifact, pdu, 1, system.SimCtrl)
    with h5py.File(tmp_path / "runtime-fapi.h5") as artifact:
        assert ("snrDb" in artifact["PDU1"].dtype.names) == (targets is not None)
        if targets is not None:
            assert artifact["PDU1"].dtype["snrDb"].base == np.dtype("<f4")
            np.testing.assert_array_equal(artifact["PDU1"][0]["snrDb"], targets)
    typed_path = write_bfw_fapi(
        tmp_path / "typed-fapi.h5",
        SimpleNamespace(config=config, groups=(), estimate_buffers=()),
    )
    with (
        h5py.File(typed_path) as typed,
        h5py.File(tmp_path / "runtime-fapi.h5") as legacy,
    ):
        assert ("snrDb" in typed["PDU1"].dtype.names) == (targets is not None)
        if targets is not None:
            expected_shape = () if len(targets) == 1 else (len(targets),)
            assert typed["PDU1"].dtype["snrDb"].shape == expected_shape
            assert typed["PDU1"].dtype["snrDb"] == legacy["PDU1"].dtype["snrDb"]
            np.testing.assert_array_equal(
                typed["PDU1"][0]["snrDb"], targets[0] if len(targets) == 1 else targets
            )
    params = []
    _append_bfw_channel_parameters(pdu, 0, params)
    database = struct(
        srsChEstBuff=[], prbGrpSize=2, startPrbGrps=[], startValidPrg=[], nValidPrg=[]
    )
    write_legacy_bfw_gnb_cuphy(
        tmp_path, "runtime-cuphy", params, database, [], [], system.SimCtrl
    )
    with h5py.File(tmp_path / "runtime-cuphy.h5") as artifact:
        assert ("snrDb" in artifact["cuphyBfwUeGrpPrm"].dtype.names) == (
            targets is not None
        )
        if targets is not None:
            np.testing.assert_array_equal(
                artifact["cuphyBfwUeGrpPrm"][0]["snrDb"], targets
            )
