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

"""Priority queue scheduler visualization tests."""

from __future__ import annotations

from typing import cast

import matplotlib
import pytest
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from aerial_sls.results import SimResults

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .test_scheduler_grid_plot import _results_with_decisions


def _candidate_results() -> SimResults:
    results = _results_with_decisions()
    assert results.scheduler is not None
    results.scheduler.transmission_state = torch.tensor([[1], [3]], dtype=torch.int8)
    return results


def _table_rows(ax: Axes) -> list[list[str]]:
    cells = ax.tables[0].get_celld()
    columns = sorted({column for _, column in cells})
    return [
        [cells[row, column].get_text().get_text() for column in columns]
        for row in sorted({row for row, _ in cells})
    ]


def test_scheduler_priority_plot_preserves_promoted_order_without_resorting_scores() -> None:
    results = _candidate_results()
    assert results.scheduler is not None
    assert results.scheduler.priority is not None
    results.scheduler.priority[:, 0] = results.scheduler.priority.new_tensor([2.0, 0.5])

    ax = results.plot_scheduler_priorities(slot=0, cell=0)

    assert _table_rows(ax) == [
        ["Position", "UE", "Raw priority", "Buffer", "Transmissions"],
        ["0", "UE 1", "0.5000", "2.00 kbit", "Initial + RETX"],
        ["1", "UE 0", "2.000", "1.00 kbit", "Initial"],
    ]
    plt.close(cast(Figure, ax.figure))


def test_scheduler_priority_and_grid_plots_share_exact_ue_colors() -> None:
    results = _results_with_decisions()
    priority_ax = results.plot_scheduler_priorities(slot=0, cell=0)
    grid_ax = results.plot_scheduler_grid(slot=0, cell=0)

    cells = priority_ax.tables[0].get_celld()
    priority_colors = {
        int(cells[row, 1].get_text().get_text().split()[-1]): cells[row, 1].get_facecolor()
        for row in (1, 2)
    }
    grid_colors = {
        int(cast(str, patch.get_gid()).rsplit("-", 1)[1]): patch.get_facecolor()
        for patch in grid_ax.patches
    }
    assert priority_colors == grid_colors
    plt.close(cast(Figure, priority_ax.figure))
    plt.close(cast(Figure, grid_ax.figure))


def test_scheduler_priority_plot_preserves_custom_axes() -> None:
    fig, ax = plt.subplots()

    result = _results_with_decisions().plot_scheduler_priorities(slot=0, cell=0, ax=ax)

    assert result is ax
    plt.close(fig)


def test_scheduler_priority_formatter_reports_only_candidate_inputs() -> None:
    report = _candidate_results().format_scheduler_priorities(slot=0, cell=0)

    assert report.splitlines()[2:] == [
        "pos  ue  priority     buffer  tx",
        "  0   1     2.000  2.00 kbit  initial + retx",
        "  1   0     1.000  1.00 kbit  initial",
    ]
    assert "scheduled=" not in report
    assert "mcs" not in report
    assert "/p" not in report


@pytest.mark.parametrize("single_link_wrapper", [False, True])
def test_scheduler_priority_print_emits_report_without_a_returned_string(
    capsys: pytest.CaptureFixture[str], single_link_wrapper: bool
) -> None:
    results = _candidate_results()
    assert results.scheduler is not None
    assert results.scheduler.buffer_bits is not None
    results.scheduler.buffer_bits.fill_(float("inf"))
    consumer = results if single_link_wrapper else results.downlink

    assert consumer is not None
    returned = consumer.print_scheduler_priorities(slot=0, cell=0)

    assert returned is None
    assert capsys.readouterr().out == (
        "scheduler candidate order · slot 0 · cell 0 · greedy\n\n"
        "pos  ue  priority  buffer  tx\n"
        "  0   1     2.000    full  initial + retx\n"
        "  1   0     1.000    full  initial\n"
    )


def test_scheduler_priority_print_does_not_emit_partial_output_for_invalid_slot(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValueError, match="outside"):
        _candidate_results().print_scheduler_priorities(slot=1, cell=0)

    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("single_link_wrapper", [False, True])
def test_scheduler_priority_print_uses_the_public_formatter(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, single_link_wrapper: bool
) -> None:
    results = _candidate_results()
    results = results if single_link_wrapper else results.downlink
    monkeypatch.setattr(
        type(results),
        "format_scheduler_priorities",
        lambda _self, slot, cell: f"custom report for slot {slot}, cell {cell}",
    )

    assert results is not None
    assert results.print_scheduler_priorities(slot=0, cell=0) is None
    assert capsys.readouterr().out == "custom report for slot 0, cell 0\n"


def test_scheduler_priority_plot_shows_slot_mix_and_padded_precision() -> None:
    results = _candidate_results()
    assert results.scheduler is not None
    assert results.scheduler.transmission_state is not None
    results.scheduler.transmission_state[1, 0] = 4
    assert results.scheduler.priority is not None
    results.scheduler.priority[:, 0] = results.scheduler.priority.new_tensor([0.034, 12000000])

    ax = results.plot_scheduler_priorities(slot=0, cell=0)
    report = results.format_scheduler_priorities(slot=0, cell=0)

    assert _table_rows(ax)[1:] == [
        ["0", "UE 1", "1.200e+07", "2.00 kbit", "2× RETX"],
        ["1", "UE 0", "0.03400", "1.00 kbit", "Initial"],
    ]
    assert "2× retx" in report
    assert "1.200e+07" in report
    assert "0.03400" in report
    plt.close(cast(Figure, ax.figure))


@pytest.mark.parametrize(
    ("state", "label"),
    [
        (1, "Initial"),
        (2, "RETX"),
        (3, "Initial + RETX"),
        (4, "2× RETX"),
        (5, "Initial + 2× RETX"),
        (6, "3× RETX"),
        (32, "16× RETX"),
        (127, "Initial + 63× RETX"),
        (0, "None"),
        (-1, "—"),
    ],
)
def test_candidate_mix_uses_prepared_selections_not_occupied_count_or_priority_class(
    state: int, label: str
) -> None:
    results = _candidate_results()
    assert results.scheduler is not None
    assert results.scheduler.transmission_state is not None
    results.scheduler.transmission_state[1, 0] = state
    assert results.scheduler.harq_pending is not None
    results.scheduler.harq_pending[1, 0] = False

    ax = results.plot_scheduler_priorities(slot=0, cell=0)

    assert _table_rows(ax)[1][-1] == label
    assert (
        results.format_scheduler_priorities(slot=0, cell=0).splitlines()[3].endswith(label.lower())
    )
    plt.close(cast(Figure, ax.figure))


def test_legacy_candidate_plot_does_not_invent_a_transmission_mix() -> None:
    results = _results_with_decisions()

    ax = results.plot_scheduler_priorities(slot=0, cell=0)

    assert [row[-1] for row in _table_rows(ax)[1:]] == ["—", "—"]
    plt.close(cast(Figure, ax.figure))


def test_candidate_text_aligns_columns_and_preserves_si_units_with_lowercase_words() -> None:
    results = _candidate_results()
    assert results.scheduler is not None
    assert results.scheduler.priority is not None
    results.scheduler.priority[:, 0] = results.scheduler.priority.new_tensor([12000000, 0.034])
    assert results.scheduler.buffer_bits is not None
    results.scheduler.buffer_bits[:, 0] = results.scheduler.buffer_bits.new_tensor(
        [float("inf"), 4190000]
    )

    report = results.format_scheduler_priorities(slot=0, cell=0)
    first, second = report.splitlines()[3:]

    assert "4.19 Mbit" in report
    assert "mbit" not in report
    assert first.index("0.03400") + 7 == second.index("1.200e+07") + 9
    assert first.index("4.19 Mbit") + 9 == second.index("full") + 4
    assert first.index("initial") == second.index("initial")
    assert "full buffer" not in report


@pytest.mark.parametrize(
    ("bits", "expected"),
    [
        (999_995.0, "1.00 Mbit"),
        (999_999.0, "1.00 Mbit"),
        (999.9996, "1.00 kbit"),
        (999_994.0, "999.99 kbit"),
        (999.9, "999.9 bit"),
    ],
)
def test_candidate_consumers_promote_rounded_buffer_units(bits: float, expected: str) -> None:
    results = _candidate_results()
    assert results.scheduler is not None
    assert results.scheduler.buffer_bits is not None
    results.scheduler.buffer_bits[1, 0] = bits

    report = results.format_scheduler_priorities(slot=0, cell=0)
    ax = results.plot_scheduler_priorities(slot=0, cell=0)

    assert expected in report
    assert _table_rows(ax)[1][3] == expected
    plt.close(cast(Figure, ax.figure))


def test_scheduler_priority_consumers_do_not_require_completed_allocations() -> None:
    results = _results_with_decisions()
    for field in ("spatial_position", "process_id", "is_retransmission", "rank", "mcs", "tbs"):
        setattr(results.scheduler, field, None)

    ax = results.plot_scheduler_priorities(slot=0, cell=0)
    report = results.format_scheduler_priorities(slot=0, cell=0)

    assert [row[1] for row in _table_rows(ax)[1:]] == ["UE 1", "UE 0"]
    assert "scheduled=" not in report
    plt.close(cast(Figure, ax.figure))


def test_scheduler_priority_plot_lists_only_retained_candidates() -> None:
    results = _results_with_decisions()
    assert results.scheduler is not None
    assert results.scheduler.queue_position is not None
    results.scheduler.queue_position[0, 0] = -1

    ax = results.plot_scheduler_priorities(slot=0, cell=0)

    assert [row[1] for row in _table_rows(ax)[1:]] == ["UE 1"]
    plt.close(cast(Figure, ax.figure))


def test_scheduler_priority_plot_handles_an_empty_queue() -> None:
    results = _results_with_decisions()
    assert results.scheduler is not None
    assert results.scheduler.queue_position is not None
    results.scheduler.queue_position.fill_(-1)

    ax = results.plot_scheduler_priorities(slot=0, cell=0)

    assert not ax.patches
    assert not ax.tables
    assert "queue is empty" in ax.texts[0].get_text()
    plt.close(cast(Figure, ax.figure))


def test_scheduler_priority_plot_requires_decision_metadata() -> None:
    results = _results_with_decisions()
    assert results.scheduler is not None
    results.scheduler.queue_position = None

    with pytest.raises(ValueError, match="scheduler decision metadata"):
        results.plot_scheduler_priorities(slot=0, cell=0)


@pytest.mark.parametrize(("slot", "cell"), [(-1, 0), (1, 0), (0, -1), (0, 1)])
def test_scheduler_priority_plot_checks_selectors_without_using_grid_validation(
    slot: int, cell: int
) -> None:
    with pytest.raises(ValueError, match="outside"):
        _results_with_decisions().plot_scheduler_priorities(slot=slot, cell=cell)


@pytest.mark.parametrize("method", ["plot_scheduler_grid", "plot_scheduler_priorities"])
def test_scheduler_views_require_serving_cells(method: str) -> None:
    results = _results_with_decisions().downlink
    assert results is not None
    results.serving_cell = None

    with pytest.raises(ValueError, match="serving-cell metadata"):
        getattr(results, method)(slot=0, cell=0)
