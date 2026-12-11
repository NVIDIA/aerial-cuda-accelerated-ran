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

"""Source integrity, layout caching and custom architecture coverage."""

from __future__ import annotations

import hashlib
import json
import shutil
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def model_package() -> SimpleNamespace:
    """Load the current model modules for source and bundle checks."""
    return SimpleNamespace(
        **{
            name: import_module(f"ml.bf.m3.{name}")
            for name in ("bundle", "estimator", "model", "solver", "utils")
        }
    )


def test_reused_layout_identity_does_not_reuse_different_ue_features(
    monkeypatch: pytest.MonkeyPatch, model_package: SimpleNamespace
) -> None:
    """Keep cached UE features tied to their layout across model inputs."""
    model, utils = model_package.model, model_package.utils
    # Simulate Python reusing a released layout's ID deterministically.
    monkeypatch.setattr(model, "id", lambda _: 1, raising=False)
    channel = (
        torch.arange(1, 7, dtype=torch.float32).to(torch.complex64).reshape(1, 1, 6)
    )
    cases = [
        ([1, 2, 3], [[1, 0, 0, 0], [2, 3, 0, 0], [4, 5, 6, 0]]),
        ([3, 2, 1], [[1, 2, 3, 0], [4, 5, 0, 0], [6, 0, 0, 0]]),
        ([1, 2, 3], [[1, 0, 0, 0], [2, 3, 0, 0], [4, 5, 6, 0]]),
    ]
    model.clear_feature_cache()
    try:
        for ranks, expected in cases:
            layout = utils.BatchConfig.from_ranks(3, ranks)
            packed_h, packed_v = model.pack_ue_blocks(channel, channel, layout, 1, 4)
            expected_h = torch.tensor(expected, dtype=torch.complex64).reshape(
                1, 3, 1, 4
            )
            torch.testing.assert_close(packed_h, expected_h, rtol=0, atol=0)
            torch.testing.assert_close(packed_v, expected_h, rtol=0, atol=0)
            assert model.get_rank_onehot(layout, 4, "cpu").argmax(-1).tolist() == [
                rank - 1 for rank in ranks
            ]
            del layout
    finally:
        model.clear_feature_cache()


@pytest.mark.parametrize("name", ("model.py", "solver.py", "utils.py"))
def test_runtime_bundle_loading_rejects_changed_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    model_package: SimpleNamespace,
) -> None:
    """Exercise source integrity at the runtime bundle-loading boundary."""
    bundle_module = model_package.bundle
    path = tmp_path / "bundle"
    shutil.copytree(bundle_module.BUNDLE_ROOT, path)
    source = path / name
    source.write_bytes(source.read_bytes() + b"\n# changed source\n")
    monkeypatch.setattr(bundle_module, "BUNDLE_ROOT", path)
    with pytest.raises(ValueError, match=f"source checksum mismatch: {name}"):
        bundle_module.read_bundle(path)


@pytest.mark.parametrize(
    "overrides,model_type",
    [
        ({"input_mode": "full", "n_kv_heads": 0}, "PackedTokenPrecoder"),
        ({"input_mode": "full", "n_kv_heads": 1}, "PackedTokenPrecoderGQA"),
        (
            {"input_mode": "full", "n_kv_heads": 0, "encoder_rank": 8},
            "PackedTokenPrecoderLowRank",
        ),
        ({"input_mode": "conv_h", "n_kv_heads": 0}, "PackedTokenPrecoderDropGQA"),
        ({"input_mode": "conv_h", "n_kv_heads": 1}, "PackedTokenPrecoderDropGQA"),
    ],
    ids=["full", "gqa", "lowrank", "conv-mha", "conv-gqa"],
)
def test_custom_bundles_reload_and_reuse_the_shared_encoder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, str | int],
    model_type: str,
    model_package: SimpleNamespace,
) -> None:
    """Preserve supported architecture round trips and both inference stages."""
    model, solver, utils = (
        model_package.model,
        model_package.solver,
        model_package.utils,
    )
    bundle_root = model_package.bundle.BUNDLE_ROOT
    torch.manual_seed(2026)
    kwargs = json.loads((bundle_root / "model_kwargs.json").read_text()) | overrides
    network, _ = model.build_model("m1", kwargs, "cpu")
    assert type(network) is getattr(model, model_type)
    torch.save(network.state_dict(), tmp_path / "weights.pt")
    (tmp_path / "model_kwargs.json").write_text(json.dumps(kwargs))
    manifest = json.loads((bundle_root / "manifest.json").read_text())
    for key in ("weights", "model_kwargs"):
        manifest["sha256"][key] = hashlib.sha256(
            (tmp_path / manifest["files"][key]).read_bytes()
        ).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    estimator = model_package.estimator.MlBfwEstimator(tmp_path, device="cpu")
    calls = []
    shared_encoder = estimator.network._run_encoder

    def run_encoder(tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Count calls to the shared encoder across inference stages."""
        calls.append(1)
        return shared_encoder(tokens, mask)

    monkeypatch.setattr(estimator.network, "_run_encoder", run_encoder)
    channel = torch.randn(2, 64, 3, dtype=torch.complex64)
    actual = estimator.predict(channel, [0, 10], [1, 2])
    assert len(calls) == 2
    assert actual.shape == channel.shape
    assert bool(torch.isfinite(actual).all())
    network.configure_tanh_gelu()
    network.rzf_lambda_c = kwargs["rzf_lambda_c"]
    network.physics = solver.WMMSEPhysicsLayerSpd(n_ant=64, d_max=4)
    network.eval().requires_grad_(False)
    expected = model_package.estimator.infer_precoder(
        network,
        solver,
        utils,
        channel,
        torch.tensor([[0, 10], [0, 10]], dtype=torch.float32),
        utils.BatchConfig.from_ranks(2, [1, 2]),
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
