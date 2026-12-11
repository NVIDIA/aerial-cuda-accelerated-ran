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

"""Direct dataset-projection and single-emission artifact contracts."""

import pickle
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from aerial_lls.artifacts import pusch_multi
from aerial_lls.artifacts.fapi_compositor import MixedSlotFapiCompositor
from aerial_lls.artifacts.h5_projection import (
    MemoryH5Document,
    capture_h5_documents,
)
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    capture_h5_artifacts,
    create_h5_file,
)
from aerial_lls.runtime import (
    ArtifactDeclaration,
    ArtifactInventory,
    ArtifactKind,
    ArtifactOmission,
    AuthoredGentvConfiguration,
    DeferredGentvArtifactProjection,
    materialize_workflow_host_projection,
)


def _component(path: Path, value: int) -> Path:
    with create_h5_file(path) as document:
        document.attrs["owner"] = "component"
        document.create_dataset("value", data=np.asarray([[value]], dtype="<u4"))
    return path


def test_compositor_keeps_components_typed_and_emits_one_h5() -> None:
    with capture_h5_artifacts() as artifacts:
        with MixedSlotFapiCompositor(
            "mixed.h5",
            base_role="base",
            render_base=lambda path: _component(path, 1),
        ) as compositor:
            assert isinstance(compositor.document, MemoryH5Document)
            with compositor.component(
                "second", lambda path: _component(path, 2)
            ) as second:
                second.copy("value", compositor.document, name="second")

    assert len(artifacts) == 1
    with h5py.File(BytesIO(artifacts[0].payload), "r") as document:
        assert document.attrs["owner"] == "component"
        assert int(document["value"][0, 0]) == 1
        assert int(document["second"][0, 0]) == 2


def test_memory_document_capture_does_not_serialize() -> None:
    with capture_h5_documents() as documents:
        _component(Path("component.h5"), 7)
    assert len(documents) == 1
    assert documents[0]["value"][()].tolist() == [[7]]


def test_multi_pusch_parts_emit_only_the_final_document(monkeypatch) -> None:
    def write_part(path, config, user, **options):
        del config, user, options
        with create_h5_file(path) as document:
            document.create_dataset("nPdu", data=np.ones((1, 1), dtype="<u4"))
            document.create_dataset("PDU1", data=np.asarray([1], dtype="<u4"))
        return path

    monkeypatch.setattr(pusch_multi, "write_pusch_fapi_core", write_part)
    configs = tuple(
        SimpleNamespace(
            harq_process_id=0,
            channel=SimpleNamespace(time_domain=False),
        )
        for _index in range(2)
    )
    result = SimpleNamespace(users=(object(), object()))

    with capture_h5_artifacts() as artifacts:
        with pusch_multi._pusch_parts(
            Path("multi.h5"),
            configs,
            result,
            (1, 1),
            kind="fapi",
        ) as (parts, output):
            assert all(isinstance(part, MemoryH5Document) for part in parts)
            assert isinstance(output, MemoryH5Document)
            output.create_dataset("merged", data=np.asarray([2], dtype="<u4"))

    assert len(artifacts) == 1
    with h5py.File(BytesIO(artifacts[0].payload), "r") as document:
        assert int(document["merged"][0]) == 2


def test_ulmix_artifact_rendering_can_cross_as_a_cpu_request() -> None:
    authored = AuthoredGentvConfiguration(
        family="ulmix",
        case_id=504,
        value={"case_id": 504},
        authored_source="test",
        authored_identity="ulmix-504",
    )
    resolved = authored.resolve({"case_id": 504}, resolver="test")
    inventory = ArtifactInventory(
        family="ulmix",
        case_id=504,
        declarations=(ArtifactDeclaration(ArtifactKind.FAPI, Path("mixed.h5")),),
        omissions=tuple(
            ArtifactOmission(kind, "not requested")
            for kind in ArtifactKind
            if kind is not ArtifactKind.FAPI
        ),
    )
    accepted = SimpleNamespace(value=torch.ones(2))
    observation = SimpleNamespace(
        execution=SimpleNamespace(accepted=accepted), accepted=accepted
    )

    projection = materialize_workflow_host_projection(
        observation,
        case_id=504,
        resolved=resolved,
        inventory=inventory,
        include_artifacts=True,
        renderer=lambda _execution, _accepted: None,
        deferred_renderer=("aerial_lls.artifacts.ulmix", "write_ulmix_artifacts"),
    )

    assert isinstance(projection.artifacts, DeferredGentvArtifactProjection)
    assert isinstance(projection.artifacts.payload, bytes)
    restored = pickle.loads(projection.artifacts.payload)
    assert restored.value.device.type == "cpu"
    assert restored.value.data_ptr() != accepted.value.data_ptr()
