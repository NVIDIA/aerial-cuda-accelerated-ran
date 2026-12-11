# Benchmarks

Hand-run measurement scripts. **None of these is a CI gate.** Each one pins a
fixed configuration chosen to make one effect visible, so its absolute numbers
are not comparable with a full simulation — read the configuration below, or
the script's module docstring, before quoting a number from it. See
`docs/performance/profiling.md` for the measurement guidance these scripts
apply (which profiler to trust for what, and why cupy allocations sit outside
`torch.cuda` accounting).

Three kinds of script live here, and the distinction matters when deciding
whether to extend one or write a new one:

- **Documented reference.** `bench_slot_breakdown.py` only. Its scenario is
  published in `docs/performance/profiling.md` and *asserted* by
  `tests/test_bench_slot_breakdown.py`, so changing any fixed value breaks a
  test and invalidates a recorded profile. Add a variant or an option rather
  than editing the reference scenario in place.
- **Reusable diagnostics** answer a standing question and are worth keeping
  current. Re-run them when the thing they measure changes.
- **One-off decision evidence** answered a question that is now settled. It is
  kept so a recorded decision can be re-derived, not because anyone should run
  it routinely. Don't build on these; if the question reopens, prefer
  extending the matching reusable diagnostic.

| Script | Answers | Kind |
| --- | --- | --- |
| `bench_backend_alignment.py` | How do native and gpu3gpp statistics compare on matched UE drops? | Reusable |
| `bench_channel_scaling.py` | How do channel runtime and memory scale with cells, backend and device — and where is the memory wall? | Reusable |
| `bench_file_results.py` | Does retained file-result memory scale with arrivals rather than wall-clock slots? | Reusable |
| `bench_phy_tables.py` | How long do cuPHY loading, cold construction, cached access, and warm configuration sweeps take? | Reusable |
| `bench_scheduler_profile.py` | Which functions dominate one greedy scheduling call, and how does that shift with UE count? | Reusable |
| `bench_scheduler_metadata.py` | What runtime and host-memory cost does retained per-slot scheduler metadata add? | Reusable |
| `bench_slot_breakdown.py` | How is a complete large-scale run's time split across channel generation, receiver and CSI processing, and the scheduler? | Reference |
| `bench_ul_srs_feedback.py` | Is batched UL SRS feedback generation faster than scalar, and at what memory cost? | Reusable |
| [`bench_srs_signaling.py`](../docs/performance/alternatives.md#srs-signaling-without-uplink-payload) | What runtime and memory cost does enabling SRS add to a downlink-only TDD run? | Reusable |
| `bench_writeback_grid.py` | What does a one-RB scheduler writeback grid cost in state memory? | One-off |

## Running them

`bench_backend_alignment.py` compares native and gpu3gpp on the same seeded UE
placements and indoor flags. Channel RNGs are independent, so LOS, shadow fading
and rays need not match. Both arms use float32; native defaults to Rel-19.
Placement uses `seed`; channel generation uses `(seed + 100003) % 2**64`, with
`placement_seed` and `channel_seed` recorded in CSV and raw NPZ files.
`--device cpu|cuda` selects native compute and output tensor placement;
gpu3gpp always computes on CUDA. Run one seed per process to bound CUDA/CuPy
allocations. `--stage channel` measures serving-link coupling loss, geometry
SINR and signed-IFFT delay spread; `--stage full` also runs greedy downlink
throughput with `--csi perfect|csirs` and full-buffer traffic. Delay spread
includes FFT discretisation/leakage and can wrap long absolute delays; this
script does not establish ray-level or Doppler agreement.

```bash
for s in $(seq 0 49); do
  uv run python benchmarks/bench_backend_alignment.py collect --out run/ --seed $s \
    --device cuda --bandwidth-mhz 20 --ues-cell 10 --o2i match
done
uv run python benchmarks/bench_backend_alignment.py report --run run/ --plot
```

Use `--o2i outdoor|indoor` to force all UE flags and the GPU drop's indoor
ratio, or `match` for the placement's mixed indoor population. Per-UE flag
support during GPU loss generation depends on the installed wheel.
`--backends native` or `--backends gpu3gpp` collects one arm separately.
`--num-tiers`, `--ue-speed-kmh`, `--release` and `--slots` control the other
comparison settings. `--wrap-around` enables wrap-around geometry (the default
is `--no-wrap-around`); `--carrier-frequency-ghz 7` selects 7 GHz instead of
the default 3.5 GHz. Use a separate output directory for each configuration.
Each run directory records configuration, source revision,
package versions and available wheel installation hashes in `metadata.json`,
and rejects incompatible resumptions. Raw NPZ files retain per-UE metrics,
serving cells, positions and indoor flags. Reports pair drops, print confidence
intervals and descriptive pooled KS distances; a CI containing zero does not
prove equivalence. Retain the wheel's checksum separately when installation
metadata does not include it.

`bench_channel_scaling.py` — sweeps `num_tiers` 0, 1, 2 (3, 21 and 57 cells) at
`num_ues_cell=10` and 10 MHz (FFT 512), across native on CPU and CUDA and
gpu3gpp on CUDA. Each combo runs in its own subprocess because host-RAM
exhaustion is a `SIGKILL` that cannot be caught in-process; combos that OOM are
recorded as rows rather than crashing the sweep.

```bash
uv run python benchmarks/bench_channel_scaling.py
```

```bash
uv run python benchmarks/bench_file_results.py --repeats 3
```

`bench_phy_tables.py` — fresh-process samples for float32, ranks 1–2 and 1–273
PRBs. JSON reports loading and construction separately, repeated parameter
construction with cached curves, and average cached-default access. It excludes
imports and CUDA initialization, not filesystem caching, and synchronizes CUDA
construction/transfer timing.

The configuration sweep uses physical widths 48/80/128/160/216/272 PRBs,
ranks 1/2, and nominal allocation widths 4/8/16 PRBs: 36 configurations and
48 distinct TBS sizing keys. Each sample primes the sweep once, then times five
warm passes. `warm_configuration_sweep` reports the median time for one complete
pass; the parent aggregates these medians across fresh-process samples.
`sizing_cache` reports the installed LRU limit, retained entry count, and warm
hits/misses. The current 64-entry sizing cache holds the entire sweep, yielding
360 hits and zero misses across its five warm passes. The curve-bank and
cached-default caches retain their separate four-entry limits.

```bash
uv run python benchmarks/bench_phy_tables.py --samples 5 --threads 1
uv run python benchmarks/bench_phy_tables.py --samples 5 --threads 1 --device cuda
```

Reference-server measurements with the 64-entry sizing cache use the hardware
listed in `docs/performance/profiling.md`, float32, one PyTorch thread, and three
fresh-process samples per device. The sweep reports the median of each sample's
five warm-pass timings, aggregated across those three samples.

| PHY table phase | CPU median (ms) | CUDA median (ms) |
|---|---:|---:|
| Cold load and construction | 518.20 | 593.34 |
| Repeated parameter construction | 2.59 | 2.78 |
| Warm 36-configuration sweep | 41.29 | 45.61 |

Both devices retained all 48 sweep keys and recorded 360 warm hits with zero
misses. These timings measure PHY table work; the complete simulation profile
is recorded in `docs/performance/profiling.md`.

`bench_scheduler_profile.py` — `cProfile` over exactly one scheduling call
(slot 1, all 3 cells) at 10 and 30 UEs/cell, Tier 0, CPU float64, after a CSI
warm-up.

```bash
uv run python benchmarks/bench_scheduler_profile.py
```

`bench_scheduler_metadata.py` — repeated one-slot scheduling passes at 10 and
30 UEs/cell, with an exact size report for the preallocated CPU history. Use
the same sample count in the candidate and baseline checkouts; enable capture
only for the candidate.

```bash
uv run python benchmarks/bench_scheduler_metadata.py --samples 20 --slots 1000
uv run python benchmarks/bench_scheduler_metadata.py --capture-decisions --samples 20 --slots 1000
```

`bench_slot_breakdown.py` — nested exclusive timing for one complete run,
reconciling each component to its parent: `gen_drop()` and `run()` under the
complete run, then channel generation, receiver and CSI processing, scheduler
and remaining orchestration under the active slots. Needs a GPU: the reference
scenario is `num_tiers=1` (21 cells) at 10 UEs/cell on the gpu3gpp UMa channel
with PRBG granularity, 100 MHz, FDD downlink, 10 slots, seed 0, CUDA float32.

`docs/performance/profiling.md` owns the recorded numbers and the pre-flight
steps (confirm the GPU is idle first). Every scenario value above is asserted
by `tests/test_bench_slot_breakdown.py`, so treat them as fixed.

```bash
uv sync
uv run python benchmarks/bench_slot_breakdown.py
```

The zero-argument command remains the fixed reference. Its `scaling` command
runs one primary axis at a time, with every repetition in a fresh subprocess:

```bash
uv run python benchmarks/bench_slot_breakdown.py scaling frequency --repeats 3
uv run python benchmarks/bench_slot_breakdown.py scaling bandwidth --repeats 3
uv run python benchmarks/bench_slot_breakdown.py scaling bs_ports --repeats 3
uv run python benchmarks/bench_slot_breakdown.py scaling ue_ports --repeats 3
uv run python benchmarks/bench_slot_breakdown.py scaling ue_density --repeats 3
uv run python benchmarks/bench_slot_breakdown.py scaling topology --repeats 3
uv run python benchmarks/bench_slot_breakdown.py scaling run_length --repeats 3
uv run python benchmarks/bench_slot_breakdown.py scaling receiver_threads --repeats 3
```

The parent samples the child process through `nvidia-smi`, aggregates medians,
and prints a Markdown-ready table. Run one axis per command so interrupted
measurements do not discard unrelated results.

The receiver-worker sweep compares automatic selection with 1, 3, 6 and 8
explicit workers. Automatic selection remains three workers without the GIL
and one with the GIL; receiver workers are separate from scheduler workers.
On the documented server, three interleaved fresh-process samples per setting
measured 17.14 s for the complete reference with automatic selection, 16.18 s
with six receiver workers, and 16.07 s with eight (6.25% lower complete-run
time). All 21 returned tensors matched exactly. Tune this on the target
machine; reducing the reference's 21 scheduler workers slowed scheduling.

The `placement` command compares native UMa and GPU3GPP UMa with CPU and CUDA
simulation tensors across four workloads: 3 or 21 cells, 9–210 total UEs,
and 10 or 20 MHz. All arms use float32/complex64 and subcarrier resolution;
GPU3GPP still computes on CUDA when its output tensors reside on CPU. The
scheduler is configured for 21 workers, capped by the number of cells, while
PyTorch uses one intra-op thread. The command rotates execution-arm order over
three fresh-process repetitions, saves every sample immediately, and records
errors/timeouts. Detailed instrumentation lives in `_placement.py`; see
[CPU–GPU split](../docs/performance/cpu-gpu.md) for component boundaries,
complete-run and active-slot tables, and memory observations.

```bash
uv run python benchmarks/bench_slot_breakdown.py placement --repeats 3 --slots 5 \
  --scheduler-threads 21 --torch-threads 1 --output placement.json
uv run python benchmarks/render_placement_report.py --input placement.json
```

Use the same command with `--resume` to continue saved measurements; settings,
simulator revision, helper source, and CPU/GPU environment must match. Use
`--workloads small dense` or `--arms native-cpu native-cuda` to restrict the matrix. The default sample
timeout is 900 seconds. This command reports instrumented timings and writes
JSON; medians and Markdown table output belong to the separate `scaling` command.
The renderer validates all phase totals and regenerates the documentation and
seven SVG figures from the completed three-repeat matrix, including host-RSS and
GPU-memory comparisons. Run-length tabs project complete-run time from the
measured mean active-slot time, charging setup once and converting radio
duration with the benchmark numerology; they do not run longer simulations.
The plot toggle shares one duration/slot-count table, from 10 ms to one minute.
JSON measurements remain local inputs; the published
page and figures do not load them. Keep measurement outputs out of commits
(for example, under the ignored `tmp/` directory).

The `receiver-check` command reuses that instrumentation for one Large GPU3GPP / GPU
diagnostic at 20 MHz, five slots, 21 scheduler workers, and one PyTorch intra-op
thread. Run each resolution in a fresh process to compare the serial subcarrier
receiver with the batched PRBG path; `_receiver_check.py` records the worker counts
actually passed to the receiver pool. These single runs remain separate from the
three-repeat placement averages.

```bash
uv run python benchmarks/bench_slot_breakdown.py receiver-check subcarrier --output receiver-subcarrier.json
uv run python benchmarks/bench_slot_breakdown.py receiver-check prbg --output receiver-prbg.json
uv run python benchmarks/render_placement_report.py --input placement.json \
  --receiver-checks receiver-subcarrier.json receiver-prbg.json
```

The optional `--capacity-check results.json` appends a collapsible question about
memory limits, with a comparison of 21 cells, 50 UEs/cell, 100 MHz, and ten measured
active slots per configuration. It reports medians from individual slot timings, complete-run
times, and memory peaks for PyTorch UMa/CPU and GPU3GPP/GPU. Keep those samples
separate from the three-repeat matrix and its run-length projections. Each sample
must record `bs_ports=64`, `ue_ports=4`, `dtype="float32"`, `host_ram_gib=503` and
`gpu_vram_gib=95.6` to match the documented tensor size and comparison hardware.
The report rejects other values or missing metadata.

Additional reference profiling found about 0.52 s in no-HARQ process cleanup,
0.08 s in repeated PHY host copies, and 3.47 s in receiver allocation assembly
across ten slots. The batched MMSE solve itself took only 0.12 s. Temporary
probes reduced no-HARQ cleanup to 0.02 s and recovered scheduler worker setup
cost by keeping its pool alive across slots. These component measurements
identify optimization targets; they do not replace the published machine
profiles or establish the speedup of the final implementation.

A serial one-cell greedy profile attributed about 47% of its 0.26 s to EESM.
A temporary logit-cache probe did not establish a complete-run improvement,
and increasing the TBS sizing cache beyond 64 entries gave no additional
benefit in the measured configuration sweep. The native channel constructor
regression remains an optimization target.

`bench_ul_srs_feedback.py` — scalar vs batched UL SRS feedback, with the device
and UE count as flags.

```bash
uv run python benchmarks/bench_ul_srs_feedback.py --device cuda --ues 10
```

```bash
uv run python benchmarks/bench_srs_signaling.py --device cpu --repeats 3
uv run python benchmarks/bench_srs_signaling.py --device cuda --repeats 3
uv run python benchmarks/bench_srs_signaling.py --scenario reference-21 --device cuda --seed 0 --repeats 3
```

`bench_writeback_grid.py` — per-tensor DL link-state growth from the shipped
16-RB PRBG grid to a 1-RB grid at `num_tiers=1`, 100 MHz. Evidence for the RAT 1
writeback-grid decision, which rejected `allocation_size_rbs=1`.

```bash
uv run python benchmarks/bench_writeback_grid.py
```

## Writing a new one

Check whether an existing script already answers a nearby question first;
per-component run timing belongs in `bench_slot_breakdown.py` and per-combo
scaling in `bench_channel_scaling.py` rather than in a new script that
reimplements their harness. For `bench_slot_breakdown.py`, extend it with a
variant or an option — its reference scenario is asserted, so editing those
values in place breaks a test.

Conventions are not uniform, so follow the closer precedent rather than
inventing a third style. Scripts with user-facing options use `argparse`
(`bench_ul_srs_feedback.py`, and `bench_backend_alignment.py` for its
`collect`/`report` subcommands). Scripts that re-exec themselves per
measurement, to keep allocator and cache state from leaking between arms, use a
bare `sys.argv` marker for that internal entry point and parse the child's
stdout in the parent (`bench_channel_scaling.py`).

State the fixed configuration and the run command in the module docstring, and
say which of the two kinds above the script is.

## How these are checked

`tests/test_benchmarks_smoke.py` imports every `*.py` here through
`runpy.run_path` under a non-`__main__` name, so each script must be
import-safe: keep work behind `if __name__ == "__main__"`. That glob also picks
up any shared helper module added to this folder. Import-safety is all it
checks, so a mistake inside a function body will not be caught.

`bench_slot_breakdown.py` is the exception and has real coverage in
`tests/test_bench_slot_breakdown.py`: its reference scenario, that its timing
rows reconcile to their parents, that overlapping component timings are
rejected, and that it restores the runtime functions it patches.

Ruff's linter is switched off for this folder (`lint.exclude` in
`pyproject.toml`) — printing a table, and importing inside functions so
instrumentation lands first, put these scripts at odds with the rule set for
library code. The **formatter still applies**, so run `uv run ruff format .`
before committing and expect no other lint feedback. `noqa` directives here are
inert; don't add them.
