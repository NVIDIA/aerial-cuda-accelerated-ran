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

"""One-plot duration timeline for compare_logs HTML reports.

Samples are reduced to 1-second bins (p50/p90/p99) before they are embedded.
A single figure plus two selectors swaps series in the browser, so the report
does not instantiate one plot per metric.
"""

import argparse
import os
import sys

import numpy as np
from bokeh.io import output_file, save
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, CustomJS, Div, HoverTool, Select
from bokeh.plotting import figure

L2_ADVANCE_US = 1500.0
MIN_SAMPLES = 20

# Shown first in the metric selector. Everything else is alphabetical.
_METRIC_PRIORITY = [
    "t0_to_pusch_completion",
    "t0_to_pusch_eh_completion",
    "pusch_gpu_run_duration",
    "pusch_gpu_run_eh_duration",
    "pusch_gpu_run_noneh_duration",
    "pusch_gpu_run_gap_duration",
    "pusch_gpu_total_duration",
    "t0_to_pucch_completion",
    "pucch_gpu_run_duration",
    "t0_to_prach_completion",
    "prach_gpu_run_duration",
    "t0_to_order_kernel_completion",
    "t0_to_ulpia_order_kernel_completion",
    "tick_to_dlu_completion",
    "tick_to_dlc_completion",
    "tick_to_ulc_completion",
    "pdsch_gpu_total_duration",
    "pdsch_gpu_run_duration",
]

_GPU_PREFIX = {
    "PDSCH Aggr": "pdsch",
    "Aggr PDCCH DL": "pdcch",
    "Aggr CSI-RS": "csirs",
    "Aggr PBCH": "pbch",
    "COMPRESSION DL": "compression",
    "PUSCH Aggr": "pusch",
    "PUCCH Aggr": "pucch",
    "PRACH Aggr": "prach",
    "SRS Aggr": "srs",
    "Aggr DL_BFW": "dlbfw",
    "UL_BFW Aggr": "ulbfw",
    "ORDER": "order",
}

# (metric name, task, subtask, value column, added offset in microseconds)
_TI_SPECS = [
    ("t0_to_order_kernel_completion", "UL Task UL AGGR 3", "Wait Order", "end_deadline", 0.0),
    ("t0_to_ulpia_order_kernel_completion", "UL Task UL AGGR 3", "Wait ULPI-A Order", "end_deadline", 0.0),
    ("t0_to_pucch_completion", "UL Task UL AGGR 3", "Callback PUCCH", "end_deadline", 0.0),
    ("t0_to_pusch_eh_completion", "UL Task AGGR3 Early UCI IND", "Run PUSCH_RUN_FULL_SLOT_COPY", "start_deadline", 0.0),
    ("t0_to_pusch_completion", "UL Task UL AGGR 3", "Callback PUSCH", "end_deadline", 0.0),
    ("t0_to_prach_completion", "UL Task UL AGGR 3", "Callback PRACH", "end_deadline", 0.0),
    ("tick_to_dlbfw_completion", "DL Task BFW", "Wait Run Completion", "end_deadline", L2_ADVANCE_US),
    ("tick_to_fhcb_completion", "DL Task FH Callback", "Full Task", "end_deadline", L2_ADVANCE_US),
]


def _finite(tir, values):
    tir = np.asarray(tir, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(tir) & np.isfinite(values)
    return tir[mask], values[mask]


def bin_percentiles(tir, values, bin_sec):
    """Return 1-bin-per-bin_sec p50/p90/p99, or None when the series is empty."""
    tir, values = _finite(tir, values)
    if values.size < MIN_SAMPLES:
        return None
    bin_index = np.floor(tir / bin_sec).astype(np.int64, copy=False)
    order = np.argsort(bin_index, kind="mergesort")
    bin_index = bin_index[order]
    values = values[order]
    cuts = np.flatnonzero(np.diff(bin_index)) + 1
    starts = np.empty(cuts.size + 1, dtype=np.int64)
    starts[0] = 0
    if cuts.size:
        starts[1:] = cuts
    ends = np.empty_like(starts)
    if cuts.size:
        ends[:-1] = cuts
    ends[-1] = values.size
    n_bins = int(starts.size)
    xs = np.empty(n_bins, dtype=np.float64)
    p50 = np.empty(n_bins, dtype=np.float64)
    p90 = np.empty(n_bins, dtype=np.float64)
    p99 = np.empty(n_bins, dtype=np.float64)
    for i in range(n_bins):
        sl = values[starts[i]:ends[i]]
        xs[i] = bin_index[starts[i]] * bin_sec
        p50[i], p90[i], p99[i] = np.percentile(sl, [50, 90, 99])
    return {
        "x": np.round(xs, 3).tolist(),
        "p50": np.round(p50, 1).tolist(),
        "p90": np.round(p90, 1).tolist(),
        "p99": np.round(p99, 1).tolist(),
    }


def _put(series, name, tir, values, bin_sec):
    binned = bin_percentiles(tir, values, bin_sec)
    if binned is not None:
        series[name] = binned


def _ti_rows(df_ti, task, subtask):
    if df_ti is None or len(df_ti) == 0:
        return None
    matched = df_ti[(df_ti.task == task) & (df_ti.subtask == subtask)]
    if len(matched) == 0:
        return None
    return matched


def _first_ti(df_ti, tasks, subtask):
    for task in tasks:
        matched = _ti_rows(df_ti, task, subtask)
        if matched is not None:
            return matched
    return None


def collect_duration_series(df_ti, df_gpu, df_l2, df_testmac, df_tick, bin_sec):
    """Bin every duration series present in one parsed run."""
    series = {}

    if df_ti is not None and len(df_ti) > 0 and "tir" in df_ti.columns:
        for name, task, subtask, column, offset in _TI_SPECS:
            matched = _ti_rows(df_ti, task, subtask)
            if matched is None or column not in matched.columns:
                continue
            _put(series, name, matched["tir"], matched[column].to_numpy() + offset, bin_sec)

        srs = _first_ti(df_ti, ("UL Task UL AGGR 3 SRS", "UL Task UL AGGR 3"), "Callback SRS")
        if srs is not None:
            _put(series, "t0_to_srs_completion", srs["tir"], srs["end_deadline"], bin_sec)

        ulbfw = _first_ti(df_ti, ("UL Task UL AGGR 3 ULBFW", "UL Task UL AGGR 3"), "Callback ULBFW")
        if ulbfw is not None:
            _put(series, "tick_to_ulbfw_completion", ulbfw["tir"], ulbfw["end_deadline"].to_numpy() + L2_ADVANCE_US, bin_sec)

        trigger = _ti_rows(df_ti, "Debug Task", "Trigger synchronize")
        if trigger is not None:
            _put(series, "tick_to_dlu_completion", trigger["tir"], trigger["end_deadline"].to_numpy() + L2_ADVANCE_US, bin_sec)

        full = df_ti.loc[df_ti.subtask == "Full Task", ["task", "tir", "duration", "end_deadline"]]
        if len(full) > 0:
            dlc = full[full.task.str.startswith("DL Task C-Plane")]
            if len(dlc) > 0:
                _put(series, "tick_to_dlc_completion", dlc["tir"], dlc["end_deadline"].to_numpy() + L2_ADVANCE_US, bin_sec)
            ulc = full[full.task.str.startswith("UL Task C-Plane")]
            if len(ulc) > 0:
                _put(series, "tick_to_ulc_completion", ulc["tir"], ulc["end_deadline"].to_numpy() + L2_ADVANCE_US, bin_sec)
            for task, group in full.groupby("task", sort=False):
                _put(series, "cpu_duration:%s" % task, group["tir"], group["duration"], bin_sec)

    if df_gpu is not None and len(df_gpu) > 0 and "tir" in df_gpu.columns:
        duration_cols = [col for col in df_gpu.columns if col.endswith("_duration")]
        for task, group in df_gpu.groupby("task", sort=False):
            prefix = _GPU_PREFIX.get(task, str(task).replace(" ", "_"))
            for col in duration_cols:
                _put(series, "%s_%s" % (prefix, col), group["tir"], group[col], bin_sec)

    if df_l2 is not None and len(df_l2) > 0 and "tir" in df_l2.columns:
        _put(series, "l2a_start", df_l2["tir"], df_l2["start_deadline"].to_numpy() + L2_ADVANCE_US, bin_sec)
        _put(series, "l2a_end", df_l2["tir"], df_l2["end_deadline"].to_numpy() + L2_ADVANCE_US, bin_sec)
        _put(series, "l2a_duration", df_l2["tir"], df_l2["end_deadline"].to_numpy() - df_l2["start_deadline"].to_numpy(), bin_sec)

    if df_testmac is not None and len(df_testmac) > 0 and "tir" in df_testmac.columns:
        if "fapi2_stop_timestamp" in df_testmac.columns and "fapi2_start_timestamp" in df_testmac.columns:
            _put(
                series,
                "testmac_duration",
                df_testmac["tir"],
                (df_testmac["fapi2_stop_timestamp"].to_numpy() - df_testmac["fapi2_start_timestamp"].to_numpy()) / 1000.0,
                bin_sec,
            )
            _put(
                series,
                "testmac_end",
                df_testmac["tir"],
                (df_testmac["fapi2_stop_timestamp"].to_numpy() - df_testmac["t0_timestamp"].to_numpy()) / 1000.0 + L2_ADVANCE_US,
                bin_sec,
            )
            _put(
                series,
                "testmac_start",
                df_testmac["tir"],
                (df_testmac["fapi2_start_timestamp"].to_numpy() - df_testmac["t0_timestamp"].to_numpy()) / 1000.0 + L2_ADVANCE_US,
                bin_sec,
            )

    if df_tick is not None and len(df_tick) > 0 and "t0_timestamp" in df_tick.columns:
        t0 = df_tick["t0_timestamp"].to_numpy(dtype=np.float64)
        tir = (t0 - np.nanmin(t0)) / 1e9
        _put(
            series,
            "tick_to_l2_start",
            tir,
            (df_tick["cpu_timestamp"].to_numpy(dtype=np.float64) - df_tick["tick_timestamp"].to_numpy(dtype=np.float64)) / 1000.0,
            bin_sec,
        )

    return series


def _sort_metrics(names):
    rank = {name: index for index, name in enumerate(_METRIC_PRIORITY)}
    return sorted(names, key=lambda name: (rank.get(name, len(_METRIC_PRIORITY)), name))


def metric_timeline_layout(df_ti_list, df_gpu_list, df_l2_list, df_testmac_list, df_tick_list, labels, bin_sec=1.0):
    """Build the selector plot. Returns None when no run has a duration series."""
    payload = {}
    n_runs = len(df_ti_list)
    for index in range(n_runs):
        label = labels[index] if labels is not None and index < len(labels) else "run %d" % (index + 1)
        df_gpu = df_gpu_list[index] if df_gpu_list is not None and index < len(df_gpu_list) else None
        df_l2 = df_l2_list[index] if df_l2_list is not None and index < len(df_l2_list) else None
        df_testmac = df_testmac_list[index] if df_testmac_list is not None and index < len(df_testmac_list) else None
        df_tick = df_tick_list[index] if df_tick_list is not None and index < len(df_tick_list) else None
        series = collect_duration_series(df_ti_list[index], df_gpu, df_l2, df_testmac, df_tick, bin_sec)
        if series:
            payload[str(label)] = series
            print("metric-timeline: %s has %d duration series (%ss bins)" % (label, len(series), bin_sec))

    if not payload:
        print("metric-timeline: no duration samples found")
        return None

    run_names = list(payload.keys())
    default_run = run_names[0]
    metric_names = _sort_metrics(payload[default_run].keys())
    default_metric = "t0_to_pusch_completion" if "t0_to_pusch_completion" in payload[default_run] else metric_names[0]
    initial = payload[default_run][default_metric]
    source = ColumnDataSource(data={"x": initial["x"], "p50": initial["p50"], "p90": initial["p90"], "p99": initial["p99"]})

    fig = figure(
        width=1100,
        height=420,
        title="%s  (%s, %ss bins)" % (default_metric, default_run, bin_sec),
        x_axis_label="Seconds into run",
        y_axis_label="microseconds",
        tools="pan,wheel_zoom,box_zoom,reset,save",
    )
    fig.line("x", "p50", source=source, color="#1f77b4", line_width=2, legend_label="p50")
    fig.line("x", "p90", source=source, color="#ff7f0e", line_width=2, legend_label="p90")
    fig.line("x", "p99", source=source, color="#d62728", line_width=2, legend_label="p99")
    fig.legend.location = "top_left"
    fig.legend.click_policy = "hide"
    fig.add_tools(HoverTool(
        tooltips=[("t (s)", "@x{0.0}"), ("p50", "@p50{0.0}"), ("p90", "@p90{0.0}"), ("p99", "@p99{0.0}")],
        mode="vline",
    ))

    run_select = Select(title="Run", value=default_run, options=run_names, width=280)
    metric_select = Select(title="Metric", value=default_metric, options=metric_names, width=420)
    callback = CustomJS(
        args=dict(source=source, payload=payload, run_select=run_select, metric_select=metric_select, fig=fig, bin_sec=bin_sec),
        code="""
            const run = run_select.value;
            const metrics = Object.keys(payload[run]).sort();
            const priority = %s;
            metrics.sort(function(a, b) {
                const ia = priority.indexOf(a);
                const ib = priority.indexOf(b);
                const ra = ia < 0 ? priority.length : ia;
                const rb = ib < 0 ? priority.length : ib;
                if (ra !== rb) return ra - rb;
                return a < b ? -1 : (a > b ? 1 : 0);
            });
            metric_select.options = metrics;
            let metric = metric_select.value;
            if (!Object.prototype.hasOwnProperty.call(payload[run], metric)) {
                metric = metrics[0];
                metric_select.value = metric;
            }
            const series = payload[run][metric];
            source.data = {x: series.x, p50: series.p50, p90: series.p90, p99: series.p99};
            source.change.emit();
            fig.title.text = metric + "  (" + run + ", " + bin_sec + "s bins)";
        """ % _METRIC_PRIORITY,
    )
    run_select.js_on_change("value", callback)
    metric_select.js_on_change("value", callback)

    note = Div(text=(
        "<b>Duration vs simulation time</b> "
        "(%ss bins of every sample in that second: p50, p90, p99). "
        "This is not the CICD per-slot 99th percentile. "
        "Headroom and on-time percentages are omitted."
    ) % bin_sec)
    return column(note, row(run_select, metric_select), fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write a duration-vs-time HTML report from parsed PerfMetrics binaries")
    parser.add_argument("input_data_list", nargs="+", help="Parsed binary folder(s), one per run")
    parser.add_argument("-l", "--labels", nargs="+", help="Label for each input folder")
    parser.add_argument("-o", "--out_filename", default="duration_timeline.html", help="Output HTML path")
    parser.add_argument("-m", "--max_duration", "--max-duration", type=float, default=999999999.0, help="Trim samples after this many seconds")
    parser.add_argument("-i", "--ignore_duration", "--ignore-duration", type=float, default=0.0, help="Drop samples before this many seconds")
    parser.add_argument("--timeline-bin-sec", type=float, default=1.0, help="Bin width in seconds")
    args = parser.parse_args(argv)

    from aerial_postproc.parsenator_formats import parse_all_PerfMetricsIO, parse_labels
    loaded = parse_all_PerfMetricsIO(args.input_data_list, args.ignore_duration, args.max_duration, num_proc=1)
    if not loaded:
        print("ERROR :: failed to load input")
        return 1
    df_ti_list, df_l2_list, df_gpu_list, _compression, df_tick_list, df_testmac_list, _slots = loaded
    labels = parse_labels(args.labels, len(df_ti_list))
    layout = metric_timeline_layout(
        df_ti_list, df_gpu_list, df_l2_list, df_testmac_list, df_tick_list,
        labels, bin_sec=args.timeline_bin_sec)
    if layout is None:
        print("ERROR :: no duration series to plot")
        return 1
    out_filename = args.out_filename
    output_file(filename=out_filename, title=os.path.splitext(os.path.basename(out_filename))[0])
    save(layout)
    print("Writing output to %s" % out_filename)
    return 0


if __name__ == "__main__":
    sys.exit(main())
