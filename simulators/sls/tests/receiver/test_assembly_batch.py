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

"""Grouped allocation assembly preserves receiver pages and process metadata."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.receiver import receive_batch
from aerial_sls.receiver.receive_batch import _ProcessOutcome, _ProcMeta
from aerial_sls.state import LinkState


class _MatrixProducts(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func in (torch.ops.aten.bmm.default, torch.ops.aten.mm.default):
            self.count += 1
        return func(*args, **(kwargs or {}))


def _fixture(
    dtype: torch.dtype, nsub: int, device: str = "cpu", repeats: int = 1
) -> tuple[SimpleNamespace, dict[str, Any]]:
    served = torch.tensor(
        [
            [[0, 0, 0, 2, -1], [1, -1, 1, -1, -1], [2, 1, -1, -1, -1]],
            [[3, 3, -1, -1, -1], [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]],
        ]
    ).repeat(1, 1, repeats)
    ranks = torch.tensor(
        [
            [[1, 1, 1, 2, 0], [2, 0, 2, 0, 0], [1, 2, 0, 0, 0]],
            [[1, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
        ]
    ).repeat(1, 1, repeats)[:, None]
    processes = torch.tensor(
        [
            [[1, 0, 1, 1, -1], [0, -1, 2, -1, -1], [0, 0, -1, -1, -1]],
            [[0, 0, -1, -1, -1], [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]],
        ]
    ).repeat(1, 1, repeats)
    n_alloc = served.shape[-1]
    generator = torch.Generator().manual_seed(734)
    precoder = torch.randn(2, 4, 4, n_alloc, dtype=dtype, generator=generator).to(device)
    tables = receive_batch._CpuTables(
        served_ues=served,
        served_processes=processes,
        rnk=ranks,
        mcs=torch.where(ranks > 0, ranks + 4, -1),
        tbs=torch.full_like(ranks, 100),
        harq_allocation_mask=torch.zeros(4, 3, n_alloc, dtype=torch.bool),
        harq_num_attempts=torch.zeros(4, 3, dtype=torch.long),
        harq_sinr_rows=torch.zeros(4, 3, dtype=torch.long),
        harq_sinr_cols=torch.zeros(4, 3, dtype=torch.long),
        harq_coded_tbs=torch.full((4, 3), 100.0),
        harq_payload_bits=torch.full((4, 3), 90.0),
        harq_initial_slot=torch.full((4, 3), -1),
        mcs_table=torch.zeros(28, 4),
    )
    link = SimpleNamespace(
        tx_precoder=precoder,
        schedule=SimpleNamespace(frequency_instances=None, prb_length=None),
        harq=SimpleNamespace(sinr_buffer=torch.zeros(4, 3, n_alloc * nsub, 2, device=device)),
    )
    eligible, servings = [2, 0, 3, 1], [0, 0, 1, 0]
    cfr = torch.randn(4, n_alloc * nsub, 2, 4, dtype=dtype, generator=generator).to(device)
    rcov = torch.randn(4, n_alloc * nsub, 2, 2, dtype=dtype, generator=generator).to(device)
    kwargs = dict(
        eligible=eligible,
        servings=servings,
        cfr_serv=cfr,
        rcov=rcov,
        n_alloc=n_alloc,
        nsub=nsub,
        num_tx=4,
        eye=torch.eye(2, dtype=dtype, device=device),
        noisefloor=0.125,
        tables=tables,
        scheduled_precoders=receive_batch._build_scheduled_precoders(cast(LinkState, link), tables),
    )
    return link, kwargs


def _assemble(
    kwargs: dict[str, Any],
) -> dict[tuple[int, int], tuple[list[int], list[torch.Tensor], list[torch.Tensor], int, int]]:
    assembler = getattr(receive_batch, "_batch_proc_alloc_matrices", None)
    assert callable(assembler), "receiver allocations are still assembled individually"
    return assembler(**kwargs)


def _legacy(
    link: SimpleNamespace, kwargs: dict[str, Any], ue: int, curr: int, row: int
) -> tuple[list[int], list[torch.Tensor], list[torch.Tensor], int, int]:
    return receive_batch._proc_alloc_matrices(
        ue=ue,
        curr=curr,
        serving=kwargs["servings"][row],
        cfr_serv=kwargs["cfr_serv"][row],
        rcov=kwargs["rcov"][row],
        link=cast(LinkState, link),
        n_alloc=kwargs["n_alloc"],
        nsub=kwargs["nsub"],
        num_tx=kwargs["num_tx"],
        eye=kwargs["eye"],
        noisefloor=kwargs["noisefloor"],
        tables=kwargs["tables"],
        served_ues_cell=kwargs["tables"].served_ues[kwargs["servings"][row]],
        served_proc_cell=kwargs["tables"].served_processes[kwargs["servings"][row]],
        scheduled_precoders=kwargs["scheduled_precoders"],
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("nsub", [1, 3])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
        ),
    ],
)
def test_grouped_allocations_match_legacy_for_mixed_rank_mu_and_processes(
    dtype: torch.dtype, nsub: int, device: str
) -> None:
    link, kwargs = _fixture(dtype, nsub, device)
    assembled = _assemble(kwargs)
    assert set(assembled) == {(2, 0), (2, 1), (0, 0), (0, 1), (3, 0), (1, 0), (1, 2)}
    for row, ue in enumerate(kwargs["eligible"]):
        for curr in (0, 1, 2):
            expected = _legacy(link, kwargs, ue, curr, row)
            if not expected[0]:
                assert (ue, curr) not in assembled
                continue
            actual = assembled[ue, curr]
            assert actual[0] == expected[0]
            assert actual[3:] == expected[3:]
            for got, want in zip(actual[1] + actual[2], expected[1] + expected[2], strict=True):
                assert got.dtype == want.dtype and got.device == want.device
                torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_grouped_matrix_products_do_not_grow_with_repeated_allocations() -> None:
    counts = []
    for repeats in (1, 4):
        _, kwargs = _fixture(torch.complex64, 1, repeats=repeats)
        with _MatrixProducts() as products:
            result = _assemble(kwargs)
        counts.append(products.count)
        assert sum(len(value[0]) for value in result.values()) == 10 * repeats
    assert counts[1] == counts[0]


def test_empty_eligible_set_has_no_pages_or_matrix_products() -> None:
    _, kwargs = _fixture(torch.complex64, 1)
    kwargs["eligible"], kwargs["servings"] = [], []
    with _MatrixProducts() as products:
        assert _assemble(kwargs) == {}
    assert products.count == 0


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_weak_co_ue_covariance_survives_a_strong_desired_channel(dtype: torch.dtype) -> None:
    link, kwargs = _fixture(dtype, 1)
    kwargs["eligible"], kwargs["servings"] = [0], [0]
    kwargs["cfr_serv"] = torch.ones(1, 5, 2, 4, dtype=dtype)
    kwargs["rcov"] = torch.zeros(1, 5, 2, 2, dtype=dtype)
    kwargs["noisefloor"] = 0.0
    for layout in kwargs["scheduled_precoders"].values():
        layout.zero_()
        layout[:, 0, 0] = 1e8
        layout[:, 0, 1:] = 1e-4
    expected = _legacy(link, kwargs, 0, 1, 0)
    actual = _assemble(kwargs)[0, 1]
    assert bool((actual[2][0].real > 0).all())
    for got, want in zip(actual[2], expected[2], strict=True):
        torch.testing.assert_close(got, want, rtol=1e-6, atol=0)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_preassembled_pages_keep_process_metadata_and_stored_harq_slices(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    """Preserve process metadata and retained SINR during batched assembly."""
    link, kwargs = _fixture(dtype, 3)
    tables = kwargs["tables"]
    tables.harq_allocation_mask[0, 1, [0, 2]] = True
    tables.harq_num_attempts[0, 1] = 2
    tables.harq_sinr_rows[0, 1], tables.harq_sinr_cols[0, 1] = 6, 1
    reference = []
    for row, ue in enumerate(kwargs["eligible"]):
        inputs: dict[str, Any] = dict(
            ue=ue,
            slot=7,
            serving=kwargs["servings"][row],
            cfr_serv=kwargs["cfr_serv"][row],
            rcov=kwargs["rcov"][row],
            link=link,
            n_alloc=kwargs["n_alloc"],
            nsub=kwargs["nsub"],
            num_tx=kwargs["num_tx"],
            eye=kwargs["eye"],
            noisefloor=kwargs["noisefloor"],
            tables=tables,
            scheduled_precoders=kwargs["scheduled_precoders"],
        )
        reference.append((inputs, receive_batch._ue_proc_matrices(**inputs)))
    assembled = _assemble(kwargs)

    def reject_legacy_allocation_loop(**kwargs: Any) -> None:
        raise AssertionError("preassembled pages were recomputed per allocation")

    monkeypatch.setattr(receive_batch, "_proc_alloc_matrices", reject_legacy_allocation_loop)
    identities = []
    for inputs, (expected_h, expected_r, expected_metas) in reference:
        actual_h, actual_r, actual_metas = receive_batch._ue_proc_matrices(
            **inputs, allocation_matrices=assembled
        )
        for actual, expected in zip(actual_h + actual_r, expected_h + expected_r, strict=True):
            torch.testing.assert_close(
                actual, expected, rtol=1.3e-6 if dtype == torch.complex64 else 1e-7, atol=1e-7
            )
        for actual, expected in zip(actual_metas, expected_metas, strict=True):
            identities.append((actual.ue, actual.cp))
            for name, expected_value in vars(expected).items():
                actual_value = getattr(actual, name)
                if isinstance(expected_value, torch.Tensor):
                    assert actual_value.data_ptr() == expected_value.data_ptr()
                    assert actual_value.shape == expected_value.shape
                else:
                    assert actual_value == expected_value
    assert identities == [(2, 0), (2, 1), (0, 0), (0, 1), (3, 0), (1, 0), (1, 2)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_grouped_pass1_preserves_due_feedback_and_harq_draw_order(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch, record_property: Callable[[str, object], None]
) -> None:
    from dataclasses import fields  # noqa: PLC0415

    import aerial_sls.receiver.pass1_batch as pass1  # noqa: PLC0415
    from aerial_sls import sim  # noqa: PLC0415
    from receiver.test_pass1_golden import collect_slot_pages  # noqa: PLC0415

    original_collect = pass1._collect_one_ue_matrices
    original_apply = sim._apply_procs
    legacy_h, legacy_r, legacy_metas = [], [], []
    feedback_ues, applied_slots, rounding, relevant_rounding = [], [], [], []

    def compare(actual: HarqStepInput | _ProcMeta, expected: HarqStepInput | _ProcMeta) -> None:
        for field in fields(expected):
            got, want = getattr(actual, field.name), getattr(expected, field.name)
            if field.name == "sinr_f":
                assert bool(torch.isfinite(got).all()) and bool(torch.isfinite(want).all())
                assert bool((got > 0).all()) and bool((want > 0).all())
                got_db, want_db = 10 * got.log10(), 10 * want.log10()
                difference = (got_db - want_db).abs()
                relevant = want_db < 40
                rounding.append(float(difference.max()))
                if bool(relevant.any()):
                    relevant_rounding.append(float(difference[relevant].max()))
                    assert bool((difference[relevant] < 0.005).all())
                # Sparse near-singular FP32 covariance amplifies rounding at very high SINR.
                assert bool((difference[~relevant] < 0.1).all())
            elif isinstance(want, torch.Tensor):
                torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5, msg=field.name)
            else:
                assert got == want

    def collect_both(
        **kwargs: Any,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[_ProcMeta], LinkState]:
        assert kwargs["allocation_matrices"] is not None
        generator = kwargs["generator"]
        before = generator.get_state()
        actual = original_collect(**kwargs)
        after = generator.get_state()
        reports = {
            process.source: kwargs["feedback_updates"][process.source][kwargs["ue"]]
            for process in kwargs["feedback_processes"]
        }
        generator.set_state(before)
        expected_kwargs = kwargs.copy()
        expected_kwargs["allocation_matrices"] = None
        expected = original_collect(**expected_kwargs)
        assert torch.equal(generator.get_state(), after)
        for source, report in reports.items():
            compare(report, kwargs["feedback_updates"][source][kwargs["ue"]])
            kwargs["feedback_updates"][source][kwargs["ue"]] = report
        if reports:
            feedback_ues.append(kwargs["ue"])
        for got, want in zip(actual[0] + actual[1], expected[0] + expected[1], strict=True):
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
        for got, want in zip(actual[2], expected[2], strict=True):
            compare(got, want)
        legacy_h.extend(expected[0])
        legacy_r.extend(expected[1])
        legacy_metas.extend(expected[2])
        return actual

    def apply_both(*args: Any, **kwargs: Any) -> list[_ProcessOutcome]:
        generator = kwargs.get("generator", args[4] if len(args) > 4 else None)
        before = generator.get_state()
        actual = original_apply(*args, **kwargs)
        after = generator.get_state()
        generator.set_state(before)
        expected = original_apply(
            legacy_metas,
            sim._batch_all_mmse(legacy_h, legacy_r, args[2].num_rx),
            args[2],
            args[3],
            generator,
        )
        assert torch.equal(generator.get_state(), after)
        for got, want in zip(actual, expected, strict=True):
            compare(got.harq, want.harq)
            assert got.olla == want.olla
        legacy_h.clear()
        legacy_r.clear()
        legacy_metas.clear()
        applied_slots.append(1)
        return actual

    monkeypatch.setattr(pass1, "_collect_one_ue_matrices", collect_both)
    monkeypatch.setattr(sim, "_apply_procs", apply_both)
    collect_slot_pages("cuda", "prbg", "gpu3gpp", ue_cell=2, slots=2, receiver_threads=1)
    assert feedback_ues == list(range(6))
    assert len(applied_slots) == 2
    record_property("max_sinr_rounding_db", max(rounding))
    record_property("max_sinr_rounding_below_40db", max(relevant_rounding))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_dynamic_allocations_use_frequency_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from aerial_sls.receiver import pass1_batch  # noqa: PLC0415
    from aerial_sls.runtime import RuntimeContext  # noqa: PLC0415
    from aerial_sls.scheduler.offload import move_tensors_to_device  # noqa: PLC0415
    from receiver.test_frequency_allocations import _fixture as frequency_fixture  # noqa: PLC0415

    params, link, cache = frequency_fixture("prb")
    params.runtime = RuntimeContext(device="cuda", dtype=params.runtime.real_dtype)
    move_tensors_to_device(params, "cuda")
    move_tensors_to_device(link, "cuda")
    cache = {ue: (block, channel.to("cuda")) for ue, (block, channel) in cache.items()}
    serving = torch.zeros(params.num_ues, dtype=torch.long, device="cuda")
    prefetch = receive_batch._make_slot_prefetch(link, params, serving)
    assert prefetch.scheduled_precoders == {}

    def reject_fixed_grid_assembly(**kwargs: Any) -> None:
        raise AssertionError("dynamic frequency instances entered fixed-grid assembly")

    monkeypatch.setattr(pass1_batch, "_batch_proc_alloc_matrices", reject_fixed_grid_assembly)
    channels, covariances, metadata, returned = pass1_batch.collect_slot_pass1_batched(
        1,
        params,
        link,
        serving,
        torch.zeros(params.num_cells, params.num_ues, device="cuda"),
        0,
        [0],
        [0],
        [torch.tensor([1])] * params.num_ues,
        cache,
        prefetch,
    )
    assert returned is link
    assert [block.shape[0] for block in channels] == [8, 16, 8]
    assert all(block.device.type == "cuda" for block in channels + covariances)
    assert metadata[0].physical_prbs == 32
    expected = torch.zeros(32, 2, 1, dtype=channels[0].dtype, device="cuda")
    expected[:8, 0, 0] = expected[24:, 0, 0] = 1
    expected[8:24, 1, 0] = 3
    torch.testing.assert_close(torch.cat(channels), expected)
