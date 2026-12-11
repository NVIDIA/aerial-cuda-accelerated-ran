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

"""Mixed-slot FAPI metadata, grid projection and negative-field contracts."""

from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.artifacts.ulmix_fapi import apply_ulmix_fapi_context_document


def _context(**overrides):
    values = dict(
        negative_mode=0,
        negative_pdu_fields=(),
        negative_ro_fields=(),
        n_antennas_srs=None,
        cell_config_ports=None,
        enable_dynamic_beamforming=False,
        num_tx_ports=None,
        num_rx_ports=None,
        physical_gnb_antennas=64,
        dmrs_type_a_position=None,
        slot_index=45,
        bfp_for_cuphy=9,
        enable_static_dynamic_beamforming=False,
        receive_rng_seed=1,
        receive_rng_offset=0,
        num_static_beam_idx=2,
        num_trx_beamforming=64,
        alg_overrides=(),
    )
    values.update(overrides)
    carrier = SimpleNamespace(slots_per_frame=20, sfn_start=12)
    return SimpleNamespace(
        scenario=SimpleNamespace(**values),
        pucch=SimpleNamespace(config=SimpleNamespace(carrier=carrier)),
        srs=SimpleNamespace(
            config=SimpleNamespace(
                carrier=SimpleNamespace(slots_per_frame=10, sfn_start=23)
            )
        ),
        pusch=object(),
        post_update_carrier_ports=False,
        static_beam_table=None,
    )


def _write_document(handle):
    cell_fields = (
        "negTV_enable",
        "numRxAntSrs",
        "numTxPort",
        "numRxPort",
        "enable_dynamic_BF",
        "numTxAnt",
        "numRxAnt",
        "dmrsTypeAPos",
        "enable_static_dynamic_beamforming",
    )
    handle["Cell_Config"] = np.full(
        (1, 1), 3, dtype=[(name, "<u4") for name in cell_fields]
    )
    handle["Alg_Config"] = np.array(
        [(5, 7)],
        dtype=[
            ("staticPuschSlotNum", "<i4"),
            ("kept", "<i4"),
        ],
    )
    handle["PDU0"] = np.array(
        [(4, 2, 1)],
        dtype=[
            ("prcdBf", "<u4"),
            ("digBFInterfaces", "<u4"),
            ("known", "<u4"),
        ],
    )
    handle["PDU_aux"] = handle["PDU0"][()]
    handle["IND0"] = np.array([(99,)], dtype=[("SlotIndex", "<u4")])
    handle["IND_aux"] = handle["IND0"][()]
    handle["RO_Config_0"] = np.array([(0,)], dtype=[("roField", "<u4")])
    handle["SFN"] = np.array([[0]], dtype=np.uint32)
    handle["BFPforCuphy"] = np.array([[14]], dtype=np.uint32)
    grid = np.arange(128, dtype=np.float32).reshape(64, 2)
    for name in ("X_tf", "X_tf_fp16", "X_tf_cSamples_bfp14", "X_tf_cSamples_bfp9"):
        handle[name] = grid
    handle["X_tf_fx"] = np.arange(256, dtype=np.int16).reshape(2, 128)
    handle["X_tf_srs"] = grid


def test_slot_and_negative_fields_preserve_metadata_and_store_matlab_doubles(
    tmp_path: Path,
) -> None:
    result = _context(
        negative_pdu_fields=(("known", 8), ("added", 2**32 - 1)),
        negative_ro_fields=(("roField", 12), ("missing", 1)),
        alg_overrides=(("kept", 11), ("unknown", 99)),
    )
    with h5py.File(tmp_path / "metadata.h5", "w") as handle:
        _write_document(handle)
        apply_ulmix_fapi_context_document(handle, result)
        assert handle["Cell_Config"][()]["negTV_enable"].item() == 1
        assert handle["IND0"][()]["SlotIndex"].item() == 5
        assert handle["IND_aux"][()]["SlotIndex"].item() == 99
        assert handle["SFN"][()].item() == 23
        assert handle["BFPforCuphy"][()].item() == 9
        row = handle["PDU0"][()]
        assert row.dtype.names == ("prcdBf", "digBFInterfaces", "known", "added")
        assert row.dtype["known"] == row.dtype["added"] == np.dtype("<f8")
        assert row.dtype["prcdBf"] == np.dtype("<u4")
        assert row["known"].item() == 8 and row["added"].item() == 2**32 - 1
        assert "added" not in handle["PDU_aux"].dtype.names
        ro = handle["RO_Config_0"][()]
        assert ro.dtype["roField"] == np.dtype("<f8")
        assert ro["roField"].item() == 12
        assert "missing" not in ro.dtype.names
        assert handle["Alg_Config"].dtype.names == ("kept",)
        assert handle["Alg_Config"][()]["kept"].item() == 11


def test_authored_algorithm_slot_field_and_failed_conversion_are_preserved(tmp_path):
    result = _context(alg_overrides=(("staticPuschSlotNum", 4), ("kept", "invalid")))
    with h5py.File(tmp_path / "algorithm.h5", "w") as handle:
        _write_document(handle)
        apply_ulmix_fapi_context_document(handle, result)
        assert handle["Alg_Config"].dtype.names == ("staticPuschSlotNum", "kept")
        assert handle["Alg_Config"][()]["staticPuschSlotNum"].item() == 4
        assert handle["Alg_Config"][()]["kept"].item() == 7


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "dynamic,post_update,ports",
    [
        (False, False, (16, 16)),
        (False, True, (64, 64)),
        (True, False, (8, 4)),
    ],
)
def test_static_beam_tables_preserve_carrier_ports_and_main_grid_projection(
    tmp_path, device, dynamic, post_update, ports
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = _context(
        enable_static_dynamic_beamforming=True,
        enable_dynamic_beamforming=dynamic,
        num_tx_ports=8,
        num_rx_ports=4,
    )
    result.post_update_carrier_ports = post_update
    real = torch.arange(128, device=device, dtype=torch.float32).reshape(64, 2)
    result.static_beam_table = torch.complex(real, -real)
    with h5py.File(tmp_path / "beamforming.h5", "w") as handle:
        _write_document(handle)
        apply_ulmix_fapi_context_document(handle, result)
        cell = handle["Cell_Config"][()]
        assert (cell["numTxPort"].item(), cell["numRxPort"].item()) == ports
        assert cell["numTxAnt"].item() == cell["numRxAnt"].item() == 64
        assert cell["numRxAntSrs"].item() == 64
        assert handle["DBT_real"].dtype == np.float16
        np.testing.assert_array_equal(
            handle["DBT_real"][()], np.arange(128).reshape(64, 2)
        )
        np.testing.assert_array_equal(
            handle["DBT_imag"][()], -np.arange(128).reshape(64, 2)
        )
        main_ports = 4 if dynamic else 64
        assert handle["X_tf"].shape == (main_ports, 2)
        assert handle["X_tf_fx"].shape == (2, main_ports * 2)
        assert handle["X_tf_srs"].shape == (64, 2)
        assert handle["PDU0"][()]["digBFInterfaces"].item() == (0 if dynamic else 2)


@pytest.mark.parametrize(
    "patches",
    [
        (("known", 9),),
        (("added", 7), ("known", 9)),
        (("known", 9), ("added", 7), ("added", 11)),
    ],
)
def test_negative_pdu_projection_returns_detached_ordered_fields(patches):
    from aerial_lls.artifacts.ulmix_fapi import _overlay_ulmix_fapi_pdu_fields

    source = np.array([(1, 2)], dtype=[("kept", "u1"), ("known", "<u4")])
    projected = _overlay_ulmix_fapi_pdu_fields(
        source, SimpleNamespace(negative_pdu_fields=patches)
    )
    assert source.dtype.names == ("kept", "known")
    assert source["known"].item() == 2
    assert projected["known"].item() == 9
    assert projected["kept"].item() == 1
    if any(name == "added" for name, _value in patches):
        assert projected.dtype.names == ("kept", "known", "added")
        assert projected["added"].item() == dict(patches)["added"]
    projected["kept"] = 99
    assert source["kept"].item() == 1
