# GPU Perf Profile — Methodology

> **This document is the authoritative methodology reference for humans**, and
> the `(src: methodology sec N)` reference target
> cited throughout the tool's own output.

Goal: a **repeatable methodology** to measure how fully a low-latency,
deadline-driven GPU workload (e.g. 5G PHY / RAN) uses the hardware — per
functional unit (CUDA & Tensor cores) and the memory bus — and how that
use moves with load, with the per-slot latency tails and the board power
draw measured alongside it. The method is workload-agnostic and
reproducible on your own workload with NVIDIA tools; the results shipped
alongside it are one **illustrative example**, not a benchmark.

A single "utilization %" is not enough to say what a workload is doing
with a GPU: the same number comes out of a machine that is busy half the
time and working hard as out of one that is always busy and barely
working. Sec 1 measures those as separate quantities instead of
collapsing them into one.

---


## 1. What is measured: duty cycle, % of peak, occupancy

Three quantities, measured per operating point. The first two are
independent — a workload can fill the slot without driving the machine hard,
or drive it hard in a short burst — so they are measured and reported
separately rather than collapsed into a single "GPU-Util %". The third
explains the second.

- **Duty cycle**: the fraction of the slot the GPU is actually busy
  ("am I using the *time*?"). Computed per slot, scoped to the
  `CUPHY_PHY_CHANNELS` NVTX range, from the CUPTI kernel intervals
  (`measure/nsys_slot_metrics.py`). Counts **work kernels only**: the test bench's
  single-warp pacing kernels (`delay_kernel_us`, `delay_ns_wait_until`) occupy
  one warp on one SM while every engine idles, so charging them as busy
  inflated the figure several-fold. The pacing-inclusive figure is retained as
  `duty_cycle_incl_pacing` for traceability only.
- **Speed-of-light (% of peak)**: how hard the functional units / memory
  are driven *while busy* ("when working, how hard am I pushing?"). Expressed
  as `.pct_of_peak_sustained_elapsed` (see sec 4).
- **Occupancy**: resident warps vs the architectural maximum; explains
  *why* the % of peak is low when it is (small grids, latency-bound, stalls).


## 2. Source of truth: nsys (live) vs NCU (counterfactual)

**Nsight Systems (nsys) is the source of truth.** It measures the real,
concurrent, multi-channel system *as deployed* — CUDA-graph launches,
MPS / green-context SM partitioning, and true cross-channel DRAM/L2
contention. Every headline number and plot comes from nsys.

**Nsight Compute (NCU) is a microscope on a counterfactual** — each kernel
replayed in isolation and serialized — used **only** to explain the *why*
(roofline, occupancy limiters, warp-stall reasons). NCU's isolated replay
removes cross-channel contention, so it is never used as the live-system
number.

Both express SOL as the same `.pct_of_peak_sustained_elapsed` composites, so
the live nsys timeline and the NCU roofline are directly comparable
(apples-to-apples).

**Scope boundary.** Device-wide nsys is ground truth for *shared* resources
(DRAM / L2 — the binding resource near the cliff). But a channel pinned to a
few SMs looks idle GPU-wide while busy on its own slice; that is where NCU's
allocation-aware per-channel SM-SOL is the necessary caveat (device-wide
under-counts it). Real-time latency truth comes from the application itself,
not a profiler (NCU perturbs timing).

---


## 3. nsys-only reason attribution (no NCU)

The *root-cause label* for a busy period (`memory-latency-bound` vs
`memory-bandwidth-bound` vs `compute-bound` vs `latency-bound`) is normally
read from NCU's per-kernel warp-stall mix — `long_scoreboard` = memory
*latency* (counter
`smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`),
vs `mio_throttle` / `lg_throttle` / `tex_throttle` = memory *bandwidth*
(`smsp__average_warps_issue_stalled_{mio_throttle,lg_throttle,tex_throttle}_per_issue_active.ratio`);
the live CUPTI PC-sampling equivalents are
`smsp__pcsamp_warps_issue_stalled_<reason>` (see sec 5.1). NCU is not always
available — it needs profiling
permissions, serialized replay, and a scope-ON build — so this section
documents how far the **Nsight-Systems capture alone** can take the
attribution, and where it must stop.

**Update (GB203 / nsys 2026.2.1): nsys *can* sample the 17 warp-stall reasons
directly.** The `gb20x-wsr-*.config` GPU-metric sets sample
`smsp__average_warps_issue_stalled_<reason>_per_issue_active` device-wide,
concurrently, across the real all-channels run (5 PMU-budget passes,
`pass7`–`pass11` in `experiments/experiment.du.gb203-rtxpro4500.72a.json`; confirmed collectable —
333k samples/series on GB203). The analyzer ingests them
(`nsys_slot_metrics._METRIC_CATALOG` → `stall_*`), normalises them into a
`concurrent_stalls` breakdown (`utilization_analyzer._concurrent_stall_breakdown`):
the **concurrent** counterpart of the NCU (isolated) mix.
This is the ground-truth latency-vs-bandwidth discriminator and supersedes the
old assumption that "only NCU computes the warp-stall ratios". See §3.3.

When the wsr passes are **not** in the capture set, the device-wide
GPU-metric sampling still drives a three-step *proxy* chain over counters the
analyzer reads in `measure/nsys_slot_metrics.py`. The relevant signals: SM Active
(`sm__cycles_active`, resident warps), SM Issue Throughput %
(`sm__inst_executed_realtime`, issuing per *elapsed* cycle), SM Issue IPC
(active) (issuing per *active* cycle), warp-slot occupancy (`live_occupancy`),
and the per-engine SOL tails/means for DRAM, L2, L1TEX and the SM pipes.

1. **Latency- vs throughput-bound.** If, on the slot *average*, no engine SOL
   sits near its roofline yet the SMs hold resident warps (SM Active /
   warp-slot occupancy non-trivial) while *issuing little* (SM Issue
   Throughput % low), the SMs are stalled with work resident → **latency-bound**,
   not throughput-bound. (Use SM Issue Throughput % per *elapsed* cycle as the
   "not issuing" signal; IPC (active) can stay near peak even while stalled,
   because it only counts *active* cycles — so a low elapsed-cycle issue rate
   is the reliable stall indicator on this workload.)

2. **Memory-side vs compute-side.** Among the stalled cycles, split on what the
   memory system is doing: *not issuing while memory is busy* (DRAM/L2/L1TEX SOL
   elevated) is a **memory-side** stall; *not issuing while memory is idle* is a
   latency/occupancy stall (dependency chains or too few resident warps). This
   is exactly the **memory-contention index** (memory-busy × SM-not-issuing) and
   the three-way **execution-regime decomposition** (compute-bound / memory-bound
   / latency-occupancy-bound) on the dashboard's Time series tab ("Timeline & regime") — both computed
   from nsys only.

3. **Memory-latency vs memory-bandwidth (the limit of nsys).** A
   bandwidth-bound workload sits near the ~85–90% achievable DRAM roofline *on
   the slot average* and scales super-linearly (α > 1). This workload
   instead shows DRAM near peak only at the *tail* with a low slot-average
   (≈86% P99 vs ≈12% mean) and near-linear scaling (α ≈ 0.98) — the bus is not
   the limiter on average, so the memory-side stalls of step 2 are
   **latency**, not bandwidth. Without the wsr passes this is corroborating
   evidence, **not** a direct measurement (this proxy chain alone cannot
   separate `long_scoreboard` from `mio_throttle` at the warp level). **With the
   `gb20x-wsr-*.config` passes captured, nsys now measures that split directly
   and concurrently** (§3.3) — `concurrent_stalls.stall_latency_pct` vs
   `stall_bandwidth_pct` — so the latency-vs-bandwidth distinction no longer
   requires NCU. NCU (sec 5.1) and CUPTI PC sampling remain alternative/finer
   sources; the latter is **not available for this workload** (see §3.2).

Net: steps 1–2 are genuinely nsys-only and quantified (Time series tab). Step 3
is an nsys-grounded inference from mean-vs-tail SOL plus the scaling exponent —
strong enough to call a deadline-driven workload like this memory-latency-bound,
but the per-warp latency-vs-bandwidth split remains an NCU/PC-sampling
confirmation. With NCU absent, the nsys warp-slot occupancy (`live_occupancy`)
stands in for the NCU occupancy (`occupancy_fraction`).

### 3.1 Evidence hierarchy: concurrent ground truth first

The claim "the workload is memory-latency-bound" must be **proven from the
concurrent multi-channel run** — that is the real workload, with all the
cross-channel CUDA-graph launches, MPS/exec-affinity SM partitioning, and
DRAM/L2 contention. Standalone single-channel runs and isolated NCU replays are
*additional* evidence only; they remove the very contention that defines the
deployed system, so they can corroborate but never establish the headline.

Rank the sources accordingly:

1. **Concurrent, ground truth (primary proof):**
   - **nsys device-wide GPM** over the `CUPHY_PHY_CHANNELS` range — the
     execution-regime decomposition + memory-contention index (steps 1–2) and
     the mean-vs-tail SOL + scaling α (step 3). This already contains the real
     concurrency; it needs no warp-stall reasons.
   - **nsys concurrent warp-stall sampling** (`gb20x-wsr-*.config`, `pass7`–
     `pass11` → `concurrent_stalls`) — the per-warp stall mix
     (`long_scoreboard` = latency ≫ `mio/lg/tex_throttle` = bandwidth) measured
     **device-wide on the same concurrent run**. This is the concurrent
     per-reason source that *does* work for this workload (§3.3).
   - **CUPTI continuous PC sampling** of the same concurrent run
     (`live_stalls` → `live_stall_breakdown` / `live_stall_memory_pct`) is a
     finer (per-PC) concurrent source than the device-wide nsys mix. **It is unavailable for this workload**
     (the workload's kernel launches never surface to the CUPTI Callback API and the
     work runs on green/MPS-server contexts the injector never sees — see
     §3.2), so for this workload the concurrent per-warp split comes from the nsys wsr
     passes above.
2. **Additional evidence (counterfactual / isolated):**
   - **NCU `--set full`** per kernel — the 17 stall ratios and roofline, but
     each kernel replayed *alone, serialized* (no contention). Used only as
     corroboration; the attribution is labeled `[isolated (NCU counterfactual)]`
     when this is the best available stall source.
   - **Standalone per-channel runs** — attribute *which* channel binds; never
     the headline number (sec 5).

The attribution follows this order: CUPTI PC
sampling → **nsys concurrent warp-stall sampling** → NCU (isolated) → pure-nsys
device-wide inference, and stamps the chosen source into every place the
attribution is shown, so the audience can see whether the proof is concurrent
or counterfactual. For this workload (PC sampling unavailable) the effective top source is
the nsys wsr passes — concurrent ground truth.

### 3.2 Can warp-stall reasons come from CUPTI PC sampling? (No, for this workload)

CUPTI continuous PC sampling is the *finest* (per-PC) concurrent source of
warp-stall reasons — but for this workload it is **not** the only one: nsys GPU-metric
warp-stall sampling (§3.3) also captures the reasons concurrently and *does*
work here. PC sampling **does not work for the integrated workload testbench** — the injected sampler
(`CUDA_INJECTION64_PATH`, `capture/pc_sampling_pass.py`) collects **zero** samples — and
the pass is therefore **disabled by default** (`experiments/experiment.du.gb203-rtxpro4500.72a.json` →
`pc_sampling.enabled=false`). Confirmed by injected runtime logs across 6 runs
(CUDA 13.x, RTX PRO 4500 Blackwell):

- **Launches are invisible to the CUPTI Callback API.** Our subscriber receives
  **only** RESOURCE callbacks (`CONTEXT_CREATED`, `MODULE_LOADED`) — never a single
  `DRIVER_API` or `RUNTIME_API` launch callback, even after subscribing
  `cuLaunchKernel(Ex)` / `cuGraphLaunch(WithArguments)` and the runtime
  `cudaLaunchKernel(ExC)` / `cudaGraphLaunch`. The workload launches kernels through CUDA's
  **internal / device-graph path** (the `CUPTI_ACTIVITY_KIND_INTERNAL_LAUNCH_API`
  its own the workload's own CUPTI helper handles), so the **lazy
  enable-on-launch never fires**.
- **The enabled context is idle.** The process creates exactly one CUcontext that
  fires `CONTEXT_CREATED`; PC sampling is successfully enabled on it and the workload's
  modules load on it — but the **kernels do not run there**. Under green contexts
  they execute on **green-derived sub-contexts that never fire `CONTEXT_CREATED`**;
  under MPS they execute inside the **`nvidia-cuda-mps-server`** process the
  in-process injector never enters. So the one enabled context drains zero samples.
- **Why the workload's CUPTI-under-MPS success does not transfer:** that uses the CUPTI
  **Activity API**, whose records are proxied to the client. PC sampling
  (`cupti_pcsampling.h`) is a different subsystem that samples **SMs where the work
  physically executes**, which under MPS is the server process.

> **Correction (2026-09-09).** The two environmental causes in "the enabled context
> is idle" above were recorded as a pair and, once separated by probe, neither
> holds. **MPS does not block PC sampling** (10,156,266 samples as a
> server-log-verified MPS client), and **green partitioning does not either** —
> 9.09M samples from work on a 24-of-48-SM partition, as long as sampling is
> enabled on the *primary* context rather than the green-derived handle, which is
> the only thing that genuinely fails (and hangs on disable; hence injector patch
> (7)). The surviving explanation is the launch-callback bullet immediately above
> it. Details: §3.4 below.

The sampler/decoder and the `_patch_mps_lazy_enable` robustness (non-fatal
per-context enable, lifecycle guards, modern-launch CBID subscriptions) are
**retained as opt-in** for future workloads/GPUs whose launches DO surface to the
Callback API (set `pc_sampling.enabled=true`). For the integrated PHY the
concurrent per-reason split comes from the nsys warp-stall passes (§3.3),
backed by the execution-regime decomposition + memory-contention index (steps
1–2) and live occupancy, with NCU (isolated) as corroboration.

### 3.3 Concurrent warp-stall reasons from nsys GPU-metric sampling (works for this workload)

Although CUPTI PC sampling is dark for this workload (§3.2), **nsys can sample the
warp-stall reasons directly** as device-wide GPU metrics — concurrently, across
the real all-channels run, with no kernel replay. Verified on GB203 /
nsys 2026.2.1: each reason produced ~333k samples at 200 kHz.

- **What is sampled.** `smsp__average_warps_issue_stalled_<reason>_per_issue_active`
  for all 17 reasons, exposed by the `gb20x-wsr-*.config` GPU-metric sets. The
  17 reasons exceed the per-pass PMU budget, so they are split into **5 passes**
  (`pass7`–`pass11` in `experiments/experiment.du.gb203-rtxpro4500.72a.json`):
  `1of5-scoreboard-lg` (long_scoreboard, short_scoreboard, lg_throttle),
  `2of5-throttle-mio-tex-math`, `3of5-barrier-drain-noinst`,
  `4of5-dispatch-branch-misc`, `5of5-wait-select`. All profile the same
  deterministic workload, so they align post-hoc.
- **How it is reduced.** `nsys_slot_metrics._METRIC_CATALOG` maps each series to
  a `stall_<reason>` logical metric (kind `stall`, raw per-issue-active ratio,
  no sector scaling). `utilization_analyzer._concurrent_stall_breakdown` takes each
  reason's mean over the in-kernel (busy) samples and normalises across reasons
  (excluding the `selected`/`not_selected` scheduler-state accounting) into a %
  breakdown: `stall_breakdown`, `stall_memory_pct`, and the
  latency-vs-bandwidth split `stall_latency_pct` (= `long_scoreboard`) vs
  `stall_bandwidth_pct` (= `mio` + `lg` + `tex` throttle).
- **Where it shows.** Stored per load point as `concurrent_stalls`; rendered as
  the dashboard **"Warp stall-reason breakdown (CONCURRENT, nsys warp-stall
  sampling)"** panel (Tab 3, above the NCU and live panels).
- **Caveats.** The value is a per-issue-active warps-stalled *ratio* (relative
  shares across reasons), not a PC-sample count — compare shapes against the NCU
  bars, not absolute percentages. In sparse standalone captures the reasons are
  non-zero only in the brief active-kernel windows (hence the busy-sample mean).
  The split is across 5 captures; align them on the deterministic workload.

### 3.4 NSYS↔NCU warp-stall parity (standalone per channel)

The CONCURRENT nsys panel (§3.3) is **device-wide, all-channels**, while the
NCU panel is **per-kernel, isolated** — two intentionally different views that
are *not* directly comparable. Before the concurrent nsys numbers are trusted as
ground truth, we validate the nsys warp-stall sampling against NCU with an
**apples-to-apples** check: run nsys **standalone for each physical-layer
channel** (isolated) under the same `gb20x-wsr-*.config` passes and compare
against NCU's per-kernel breakdown **grouped to that channel** (NCU is already
isolated). Both sides are then isolated, so they should agree.

- **Capture (opt-in).** Enabled by the `stall_parity` block in
  `experiments/experiment.du.gb203-rtxpro4500.72a.json` (`enabled`, `channels`, `cells`, `wsr_passes`,
  `channel_overrides`). It requires `driver: measure`. For each channel,
  `run_capture_sweep._write_isolation_yaml` **generates a single-channel measure
  YAML** that turns every other channel OFF — necessary because the channel
  toggles are `store_true` on the measure CLI (a YAML `true` injects the flag,
  `false` injects nothing, and the CLI cannot turn a YAML-enabled channel off),
  so YAML is the only robust way to isolate one channel. The per-channel
  `--target` SM cap is derived from `sm_allocation`. The `wsr_passes` (default
  `pass7`–`pass11`) are then captured per channel under
  `<cells>C/parity/<CHANNEL>/pass*.{nsys-rep,sqlite}`. Defaults bound the cost to
  the peak cell only (5 channels × 5 wsr passes = 25 extra nsys runs/cell).
- **Analysis.** `utilization_analyzer.analyze_stall_parity` computes, per channel,
  (a) the isolated **nsys** breakdown via `_concurrent_stall_breakdown` over that
  channel's standalone passes, and (b) the isolated **NCU** breakdown via
  `_ncu_stall_breakdown` over the kernels attributed to that channel
  (`_attribute_channels`). Both use the *same* normalisation base (reasons
  excluding `selected`/`not_selected`) so they are directly comparable. Parity
  metrics (`_stall_parity_metrics`): **cosine** similarity of the per-reason
  shares, **L1** distance (percentage points), **top-reason match**, and the
  `mem_latency_pct` / `mem_bandwidth_pct` deltas. A channel **PASSES** when
  `cosine ≥ 0.90 AND the top reason matches`.
- **Where it shows.** Stored per load point as `stall_parity` (and summarised
  top-level as `report['stall_parity']`); rendered in the dashboard **Bottleneck
  tab** as per-channel grouped nsys-vs-NCU bars plus a PASS/FAIL parity table.
  All of it
  is presence-gated: a report without `stall_parity` renders exactly as before.
- **Why it matters.** Agreement validates that the nsys warp-stall sampling
  reproduces NCU per channel, which underwrites trusting the **device-wide
  CONCURRENT** numbers (§3.3) for the headline latency-vs-bandwidth split. A
  FAIL flags a per-channel discrepancy (attribution, isolation, or sampling) to
  investigate before quoting the concurrent mix.

#### When the check has to be withheld

The apples-to-apples claim above holds only if the nsys side actually measured
the channel, and on such workloads it frequently does not. Two independent
effects break it, and either one is enough:

1. **The isolated capture is not the channel.** Isolating a channel does not
   isolate the *GPU work*: the standalone run still loads and converts its test
   vectors and still paces itself with delay kernels. On a ULPIA 22-cell PDSCH
   parity capture, PDSCH's own kernels were **1.1%** of the busy window; 80% was
   `convert_bits_to_bits_kernel` and ~15% was `delay_kernel_us` /
   `delay_ns_wait_until`. `_concurrent_stall_breakdown` averages over the whole
   window, so the "PDSCH" mix was overwhelmingly the mix of a bit-conversion
   kernel and a spin loop. The NCU side does not have this problem: it groups
   only the kernels attributed to the channel.
2. **The sampler cannot see kernels that short.** nsys samples GPU metrics on a
   fixed device-wide period — measured at **5.01 µs** on GB203 — while these
   kernels run 11–110 µs, and each stall reason is collected in just *one* of
   the five wsr passes. In the same capture only **132 of 1,973,798** samples
   landed inside real PDSCH kernels, roughly **62 per reason**.

The failure mode is dangerous because it is quiet. Averaging a handful of
samples over an unrelated window yields a *plausible* near-uniform mix: the
five passes each contribute their dominant reason at 13–16%, summing to a tidy
100%. The observed ULPIA/7-2a numbers were `cosine ≈ 0.41` (PDSCH) and `≈ 0.82`
(PRACH), reproducible to two decimals across independent runs — reproducible
because the setup work that dominates the captures is the same regardless of
test case. Restricting the busy mask to the channel's own kernels does *not*
rescue it: the top reason becomes correct but the mix goes flatter still
(discrimination 1.36, cosine 0.335), because it is then pure sampling noise.
Neither variant can validate NCU, so a disagreement is not evidence.

The measurement layer therefore publishes the two counts that condemn the
comparison, under `stall_parity.channels[<CH>].nsys.resolution`:
`channel_time_frac`, `channel_kernel_mean_ns`, `n_channel_launches`,
`metric_sample_period_ns` and `est_samples_per_reason`. Attribution there is by
kernel name on the **demangled** name — several workload kernels are their channel
only by a parameter type (`fused_dmrs` is PDSCH solely via `pdschDmrsDescr`) —
the same basis the NCU side uses, so the two remain comparable.

A channel that took too small a share of the busy time, or where too few
samples landed in each stall reason, cannot discriminate at all, and its
comparison should be read as withheld rather than failed. The measurement
records the distances and the `resolution` counts that tell the two apart,
and does not itself judge the comparison. A capture with no `resolution`
block predates them.

> The pre-existing `degenerate` guard in `_concurrent_stall_breakdown`
> (`discrimination < 2.0`, where discrimination is the top share over the
> uniform share) does **not** catch this: the ULPIA PDSCH mix scored 2.48 and
> passed, while NCU's equivalent was 14.0. That guard was tuned for a different
> symptom — `lg_throttle` reading equal to `long_scoreboard` — and a threshold
> loose enough to admit a 2.48 is loose enough to admit a flat mix.

#### Channels the check never attempts

Withholding is not the only way a channel is missing from the parity chart. Two
of the five requested channels are dropped before any capture runs, so they are
absent for a completely different reason and must not be read as agreement.

`run_capture_sweep._resolve_parity` filters the requested channel list through
`workload_adapters.isolable_channels`, which rejects the members of
`_NON_ISOLABLE_PARITY_CHANNELS` = {`PDCCH`, `PUCCH`, `CSIRS`}: the harness's `measure.py`
requires PDSCH present to run PDCCH or CSIRS, and PUSCH present to run PUCCH, so
none of the three has a standalone configuration to capture. On the default
workload channel list this leaves **PDSCH, PUSCH, PRACH** actually captured out of
**PDSCH, PUSCH, PDCCH, PUCCH, PRACH** requested.

Isolability is the near cause, not the interesting one. Even with a standalone
configuration these two would land in the withheld bucket above, because they
are the *shortest* work in the frame: in the ULPIA 22-cell integrated capture
PDCCH kernels average **24.9 µs** and PUCCH **60.8 µs**, over few launches, against
the same 5.01 µs device-wide sampling period. They fail the resolution test for
the same reason PDSCH does, so fixing the driver restriction alone would buy a
`not_measurable` result rather than a real one.

Because a dropped channel leaves no other trace in the report — it has no entry
under `stall_parity.channels`, so its absence is indistinguishable from a channel
that agreed — the measurement layer records the drop explicitly. `_config_block`
writes `stall_parity_coverage` (requested / isolable / skipped / reason) into the
manifest, and `_parity_coverage` turns it into
`stall_parity.per_cell[].coverage`, splitting the requested channels four ways:
`compared_channels`, `one_sided_channels` (captured, but only one of nsys/NCU
produced a breakdown), `not_captured_channels` with `not_captured_reason`, and a
`remedy`, which is what stops anything reading the report from treating
these channels as validated.

#### Per-channel attribution is available; per-channel attribution *under live concurrency* is not

Two different things were being conflated, and separating them moves most of the
problem off the blocked path.

Per-channel warp-stall attribution is **not** blocked and never needed the parity
check to deliver it. `_ncu_channel_stalls_from_df` groups the integrated NCU
report's kernels by channel, and because NCU attributes per kernel it needs no
channel isolation — which is precisely why it covers the two channels the parity
chart cannot show. It is published for every channel present as
`ncu.channel_stall_breakdowns`, from captures already taken (7-2a @ 18 cells):

| channel | kernels | memory-side stalls | top reasons |
|---|---|---|---|
| PDSCH | 793 | 94.5% | long_scoreboard 93.2, wait 2.7 |
| PUSCH | 24 | 44.6% | long_scoreboard 35.3, wait 18.7 |
| PDCCH | 22 | 25.9% | wait 28.1, short_scoreboard 24.5 |
| PUCCH | 15 | 22.3% | wait 29.6, barrier 22.4 |
| PRACH | 4 | 17.6% | wait 48.5, no_instruction 16.9 |

The spread is the point: PDSCH is overwhelmingly memory-bound while PDCCH, PUCCH
and PRACH sit at 18–26% with `wait` and `barrier` on top. Those are latency and
synchronisation bottlenecks, not bandwidth ones, and a device-aggregate figure of
90.8% hides all of it. Channels with few kernels are marked noisy in the dashboard; PRACH's four kernels are an
indication, not a measurement.

> **LIMITATION — per-channel warp stalls under live concurrency cannot currently
> be measured by this pipeline, by any of its three instruments.**
>
> The table above is measured with kernels **serialized**, so it says how each
> channel stalls when profiled, not how it stalls while the other channels
> compete with it. That distinction matters most exactly where the deployment
> question lives: contention. The three candidate instruments and the specific
> defect in each:
>
> 1. **Nsight Compute** — attributes per kernel, so channel attribution is exact,
>    but it obtains its counters by **replaying each kernel in isolation**. The
>    concurrency is destroyed by the act of measuring. No configuration avoids
>    this; it is how kernel replay works.
> 2. **Nsight Systems GPU metrics** — runs on the live concurrent workload, but
>    samples **device-wide hardware counters on a fixed period with no per-warp or
>    per-kernel tag**. When two channels' kernels are co-resident, one sample
>    covers both and the mixture is unrecoverable — two unknowns, one measurement.
>    The period is capped at **200 kHz (5.01 µs)** by nsys itself
>    (`--gpu-metrics-frequency`, "Maximum supported frequency is '200000'"), and we
>    already run at that cap, so it cannot be bought out with a faster sample rate.
> 3. **CUPTI PC sampling** — the only instrument that would work in principle: it
>    samples warp PCs per scheduler at instruction granularity, correlates them to
>    a kernel, and requires neither isolation nor replay. On this workload it collects
>    **zero samples** — 10 `pcsampling_stalls.csv` files, zero in every one. The
>    blocker has been narrowed, and neither environmental
>    cause originally recorded survives:
>    - *Not MPS.* An in-app probe collected **10,156,266 samples** while the MPS
>      server log showed it connected and ACTIVE with the device associated, so it
>      was genuinely a client. A second, independent check: a control workload
>      collected normally under MPS through `CONTEXT_CREATED` alone, so that
>      callback does fire for an ordinary app under MPS on CUDA 13.3. The recorded
>      "kernels run inside `nvidia-cuda-mps-server`" reasoning describes the
>      injection model and does not carry over to a process holding its own handle.
>    - *Not green contexts.* Work on a 24-of-48-SM green partition samples fine
>      (**9.09M samples**) provided sampling is enabled on the **primary** context;
>      only enabling on the green-derived handle fails, and it hangs on disable.
>      Injector patch (7) enforces primary-only for that reason. Our runs set
>      `use_green_contexts: false` in any case.
>
>    What remains is that **the workload launches kernels through CUDA's
>    internal/device-graph path, which raises no CUPTI Callback API launch
>    callback**, so the injected sampler never learns a context to enable on. A
>    workaround that acquires the context directly (`pcs_attach_watch`, patch (6))
>    works on a synthetic workload but has now been **disproven on this workload**: the
>    attach fires, sampling enables, the workload completes, and the decode is
>    still zero samples. The workload's kernels do not run in the device primary context
>    the workaround grabs, and no `CONTEXT_CREATED` fires for the contexts they do
>    run in. The `use_green_contexts: true` /
>    `enable_mps_for_green_contexts: false` configuration — attractive because it
>    drops MPS while keeping the SM caps — **was run and deadlocks**, not in
>    the workload and not in green-context handling, but in the shipped CUPTI sample's
>    context-destroy handler, which re-enters CUPTI from inside a CUPTI callback
>    dispatch. The deployed MPS configuration is unaffected.
>
> Until item 3 is resolved, treat every per-channel stall share as a
> serialized-profile shape. Do not quote it as the contended live mix, and do not
> infer a channel's behaviour under load from it.

**To make the parity check itself meaningful**, the nsys side needs an instrument that
resolves individual short kernels rather than a 5 µs device-wide tick — CUPTI
PC sampling, which the pipeline already supports (`pc_sampling` in the
experiment JSON, consumed by `utilization_analyzer.analyze_pcsampling`) but which is disabled by
default and has never been exercised for parity. It addresses both failures at
once: it attributes samples per warp at instruction granularity, so a 25 µs
kernel is resolvable, and because attribution no longer depends on owning the
whole device it removes the need to isolate a channel at all — which is what
makes PDCCH and PUCCH measurable despite the harness refusing to run them standalone.
Until then, treat the concurrent nsys stall mix (§3.3) as **uncorroborated**
and prefer NCU's per-kernel breakdown for the latency-vs-bandwidth call.

---


## 4. Metric derivation (from raw counters to % of peak)

Every percentage is a measured rate divided by the hardware's **peak sustained
rate** over the sample window — the `.pct_of_peak_sustained_elapsed` rollup,
the same definition Nsight Systems and Nsight Compute use.

**Rollup convention (NVIDIA Nsight Compute — Metrics Structure):**
`.pct_of_peak_sustained_elapsed` is the counter's achieved rate as a percentage
of its peak sustained rate over the *elapsed* cycles in the window (the % of
peak / speed-of-light form). `.avg` averages across unit instances; the
`_active` variant uses *active* rather than elapsed cycles as the denominator.

**Compute metrics:**
- **SM throughput / compute SOL** — `sm__throughput.avg.pct_of_peak_sustained_elapsed`:
  the SM speed-of-light, the highest-utilized SM sub-pipeline as a % of peak
  (a composite/max over the SM sub-throughputs).
- **SM Active** — `sm__cycles_active.avg.pct_of_peak_sustained_elapsed`:
  cycles with ≥1 warp in flight ÷ cycles (0% = all SMs idle).
- **SM Issue** — `sm__inst_executed_realtime.avg.pct_of_peak_sustained_elapsed`:
  cycles a warp scheduler issued an instruction ÷ cycles (4 instr/cycle/SM,
  1 per SMSP).
- **FMA / ALU / XU pipes** — `sm__inst_executed_pipe_{fma,alu,xu}` (and
  `<pipe>__cycles_active ÷ sm__cycles_elapsed`): how busy each math pipe is as
  a % of that pipe's peak.
- **Tensor-core %** — `sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed`:
  cycles the tensor pipes were active ÷ cycles.
- **Tensor HMMA / IMMA subpipe %** (DGX Spark / N1X only) —
  `sm__inst_executed_pipe_tensor_subpipe_{hmma,imma}_realtime.avg.pct_of_peak_sustained_elapsed`:
  splits the tensor pipe into its floating-point (HMMA: FP16/BF16/TF32/FP8)
  and integer (IMMA: INT8/INT4) paths. These are instruction-*issue* rates
  while the parent Tensor-core % above is an active-*cycles* rate, so read the
  two subpipes against each other rather than against the parent. GB20x does
  not expose these counters, so pass 6 carries two extra rows on GB20y.

**Memory metrics:**
- **DRAM (global) bandwidth %** — `dram__bytes` → GB/s = bytes ÷ time, then
  % = GB/s ÷ peak DRAM GB/s (GB20x DRAM is sector-based, ×32 B). nsys sampled
  equivalents: `dramc__{read,write}_throughput.avg.pct_of_peak_sustained_elapsed`.
  **On DGX Spark / N1X (chip `GB20B`) this number is a proxy — see the C2C
  caveat below.**
- **L2 bandwidth %** — `lts__throughput.avg.pct_of_peak_sustained_elapsed`
  (L2/LTS speed-of-light).
- **L1TEX bandwidth %** — `l1tex__throughput.avg.pct_of_peak_sustained_elapsed`
  (L1/TEX speed-of-light).

Sources: Nsight Systems User Guide — GPU Metrics (SM Active, SM Issue, Tensor
Active, DRAM Read/Write Bandwidth definitions); Nsight Compute Kernel Profiling
Guide — Metrics Structure / Speed-of-Light. These are the same
`.pct_of_peak_sustained_elapsed` composites NCU reports per kernel, so the live
nsys timeline and the NCU roofline are apples-to-apples.

### 4.1 DRAM bandwidth on DGX Spark / N1X is a C2C proxy

On the DGX Spark GB10 part (chip `GB20B`, config set `nsys_config/gb20y/`) the
GPU die has **no attached DRAM and exposes no `dram__` counter at all** — nor
`pcie__`. Memory is the companion CPU die's LPDDR, reached over the
chip-to-chip (C2C) link. The DRAM rows in the `gb20y-pass*` configs are
therefore fed from the C2C counters, and the analyzer's `dram_read_gbps` /
`dram_write_gbps` are that traffic:

| Logical metric | GB20x (discrete) | GB20B (DGX Spark) |
|---|---|---|
| `dram_read_gbps` | `dram__sectors_op_read.sum.per_second` × 32 B | `ctc__rx_bytes_data_user.sum.per_second` (bytes) |
| `dram_write_gbps` | `dram__sectors_op_write.sum.per_second` × 32 B | `ctc__tx_bytes_data_user.sum.per_second` (bytes) |

RX is read-response payload arriving at the GPU, so it maps to *reads*; TX is
write + atomic request payload leaving it, so it maps to *writes*.

**What the proxy is not.** It measures C2C link traffic, not LPDDR traffic:

- Anything served from L2 never crosses C2C, so real DRAM traffic is
  **undercounted by exactly the L2 hit volume**. Read the number as a lower
  bound, and read it alongside the L2 hit rate, which says how large the gap is.
- LPDDR traffic generated by the **CPU side is invisible**, so it is not the
  memory system's total load either.
- **Atomics** are counted in the write counter, so writes are not pure writes.
- The counter resolves in **4 KB steps**, so short bursts quantize.
- `[Throughput %]` on these rows is a fraction of the **C2C link peak**, not
  the LPDDR peak. Dividing the GB/s by an LPDDR peak (`peak_dram_bw_gbps`)
  instead gives a lower bound on DRAM utilization. These are two different
  ceilings and must not be mixed in one sentence.

Anything that turns on DRAM bandwidth — calling a workload memory-bound,
reading a bandwidth cliff, concluding that more bandwidth would not help —
must carry this caveat on this platform. The analyzer detects the situation automatically and both sets
`dram_is_c2c_proxy: true` in the measurement document and emits a warning;
see §4.2.

### 4.2 How the proxy is wired (and the ×32 trap)

The rows are deliberately named `DRAM Read Bandwidth (C2C)` /
`DRAM Write Bandwidth (C2C)`. Both halves of that name carry load:

- **`DRAM ... Bandwidth`** is what makes `_METRIC_CATALOG` resolve them to
  `dram_read_gbps` / `dram_write_gbps`, so one analysis path serves both
  platforms.
- **`(C2C)`** is what stops them being multiplied by 32. `is_sector_based()`
  is chip-name based (`GB*` → true) and `_scale_value` keys the sector
  conversion off `dram`/`sector`/`l1`/`l2`/`lts` substrings, so a row named
  "DRAM" on a `GB`-prefixed chip would otherwise be silently scaled ×32 —
  reporting 65.5 GB/s where the truth is 2.05 GB/s. `nsm.is_c2c_proxy()` looks
  for that `(C2C)` token and suppresses it; `nsm.dram_bytes_metric_ids()` does
  the same for the `[Bytes]` consumers.

`TARGET_INFO_GPU_METRICS` carries only `metricName` — no unit or description
column — so the name is the only in-band channel for this signal. **Renaming
these rows without updating `measure/nsys_slot_metrics.py` reintroduces a
silent 32× error.**

Requires **nsys ≥ 2026.7**. An older nsys does not reject these counters: it
accepts the config, runs the capture and returns nothing for those rows,
emitting no warning of its own. So the capture checks the version before it
asks. `capture/nsys_caps.py` reads `nsys --version` and reads which metrics
each pass config declares; when a config wants `ctc__` counters this nsys
cannot deliver, `build_plan` writes the config into the run directory without
them and records that under `config.dram_c2c` in the manifest.

Asking for nothing rather than asking for silence is what makes the resulting
document honest: the DRAM axis falls back to L2 lookup-miss sectors
(`engines['dram_l2miss']`, aggregate only — see §4.2), the analyzer's warning
names both the version that ran and the version needed, and the dashboard's
DRAM tab says the same where the absent panels would have been. Preflight
says it before the run starts.

**Configuration caveat.** Performance limiters are a function of three things
*together*: the hardware configuration (GPU SKU, clocks, memory, power cap),
the workload (channels, cells, PRBs, layers, TDD pattern), and the software
implementation (kernels, graphs, scheduling). Change any one and the binding
resource can move (DRAM-bound at one config becomes SM-bound at another).
Always report the full config and compare like-for-like; co-tenancy, the
feeding system, and thermal/DVFS state all matter.

### 4.3 Per-channel DRAM traffic in the time series is attributed by time

**In plain terms.** The GPU reports how much DRAM traffic it carried in each
short sampling window, but not which channel caused it. Picture roommates
sharing one electricity meter that is read every few seconds: each reading
says how much power was used, not by whom, but you know when each roommate's
appliances were on. Split each reading among whoever was running during it,
in proportion to how long each ran within it, and add up each roommate's
shares. That is the whole rule. The meter is the `GPU_METRICS` window, the
roommates are the channels, and the appliances are their kernels.

The dashboard's per-channel DRAM read and write stacks come from
`utilization_analyzer._extract_dram_traffic`. Each `GPU_METRICS` DRAM window's
measured bytes are split among the work kernels overlapping that window, by
overlap time, and each kernel's total is drawn as a flat plateau over its
lifetime. The stack's total equals the measured bytes; how it is divided
among channels is an estimate, for two reasons:

- **Concurrency.** Kernels that overlap a window share its bytes in
  proportion to time, not to what each actually moved.
- **Write-back timing.** For the memory these panels measure, L2 writes are
  write-back: a kernel's output can reach memory after the kernel ends, when
  other traffic evicts it, and is then counted against whichever kernels are
  running at that moment. Which writes are write-back depends on the
  platform:
  - *dGPU (GB203, RTX 5080).* Writes to local vidmem, which the DRAM panels
    count, are write-back to board DRAM. Writes to sysmem are generally
    write-through: they leave over PCIe as they are written and never
    appear as DRAM traffic.
  - *iGPU (GB10 / GB20B).* The GPU shares LPDDR system memory, and writes to
    it are generally write-back. The DRAM panels there are the C2C proxy
    (§4.1), so the same lag applies to that traffic.

  Measured on an RTX PRO 4500 (GB203, driver 610.43, NCU 2026.2, Sep 2026)
  with a probe kernel writing buffers of known size:
  - A 4 MiB vidmem write stays in the 64 MiB L2 (almost no DRAM writes in
    its own replay); a 256 MiB one sends 90% of its sectors to DRAM, the
    rest being about what the L2 holds.
  - With `--cache-control none`, a kernel whose own 4 MiB fits in L2 still
    recorded DRAM writes equal to 1.9x its buffer: earlier kernels' dirty
    lines being evicted during it. With `all` (flush before each pass) it
    recorded none. This is the effect described above, seen directly.
  - Writes to pinned host memory are counted by the system L2 slice
    (`syslts__t_sectors_aperture_sysmem_op_write`), to within 0.1%, and
    cross PCIe during the kernel; `lts__t_sectors_op_write` does not include
    them.

  On the GB203 and RTX 5080 DU captures checked, live DRAM writes were about
  46-76% of the bytes the same kernels wrote to L2 in isolated NCU replay,
  while NCU's own per-kernel DRAM write count saw almost none of them at low
  load: small outputs stay in L2 for the whole replay. The shortfall is not
  sysmem traffic: live PCIe TX, which bounds every GPU write to host memory,
  stays at 5-10 MB per work window while the shortfall grows with load to
  169 MB. `--cache-control` does not recover these writes; it only decides
  whether caches are flushed before each replay pass.

Read per-channel shares, writes especially, as approximate. The device-wide
line and the conserved total are measurements; the split is not.

**Split confidence.** For each direction, `timeseries.dram_split_confidence`
gives `single_channel_share`: the fraction of the attributed DRAM bytes that
fell in windows where every overlapping work kernel belonged to one channel,
so no split between channels was needed. It is the only part of the
per-channel view free of the concurrency estimate (not of write-back lag:
evicted writes can still land in another channel's single-channel window).
The dashboard states it in one sentence in each DRAM panel's caption. It
qualifies the share only against two reference lines, and only when both are
set (`--reference-line split_share_ok=... --reference-line split_share_low=...`):
at or above `split_share_ok` the share is stated alone, from
`split_share_low` up to it the caption calls per-channel shares approximate,
and below `split_share_low` it calls the split dominated by concurrency.
Without both lines the share is stated and not judged. The field is `null`
when no per-channel view is drawn, and the share is `null` when no bytes were
attributed; reports made before this field existed render without the
sentence.

**Which channel a kernel belongs to.** Each work kernel is labelled by its
CUDA context, since a channel's graph runs in its own sub-context. Where the
bench's per-channel NVTX ranges are in the capture, they decide the
context's channel; otherwise its kernels' name fingerprints vote, preferring
a channel with an SM-allocation cap. This catches unnamed decoder kernels a
name match alone would miss. A kernel in a context with no vote falls back to
its own name fingerprint, and one that matches nothing is drawn as `other`.
Pacing (delay) kernels are dropped before the split, so they never receive
bytes.

**Reading the panel.** Each channel is one coloured band. Its thickness at a
given time is that channel's estimated GB/s, and the top of the stack is the
estimated device total. The black line is the raw `GPU_METRICS` measurement,
with no attribution. The two are not expected to agree point by point:
each kernel's share is spread evenly over its whole run, so the stack is
built from flat plateaus, while the line moves window by window. What should
agree is the area. The caption's **Cross-validation** figure compares the
attributed megabytes with the measured megabytes over the work window. It
can differ from 100% for two reasons: bytes measured in a window where no
work kernel was running are left unattributed, and the window straddling the
end of the work window is attributed but not in the raw total. The stack is
drawn on a 10 µs grid, so a kernel that starts and ends between two grid
points is in the Cross-validation total but not in the drawing. Read a
band's position as when the channel ran, and its height as the estimate
this section qualifies.

**Compute and SM-pipe panels.** The per-channel compute-unit and SM
execution-pipe panels ("Compute functional units — per-channel attribution",
"SM execution pipes — per-channel attribution") use the same rule on a
different quantity. Their metric is a percentage of peak, which cannot be
split directly, so each window's percentage is first turned into busy time
(40% of a 5 µs window is 2 µs). That time is split among the overlapping
kernels by overlap, and each kernel's total is shown again as a flat
percentage over its run. Their Cross-validation figure compares attributed
busy time with measured busy time. The concurrency caveat applies to them as
it does to DRAM; the write-back caveat does not, being a memory effect. The
split-confidence share is computed for DRAM only.

---


## 5. Experiment design

Two-part design, with the integrated run as the primary source of truth:

1. **Integrated multi-channel (primary).** Run the full TDD pattern via the
   canonical config and sweep cells upward. Every headline result —
   duty cycle, % of peak, occupancy, and everything read off them
   — is grounded here, in the
   whole-GPU view of the workload *as it really runs* (concurrent contention
   included); the P99.9 tails vs the per-slot deadline are what the deadline
   analysis is built on.
2. **Per-channel isolation (diagnostic only).** Isolate each channel (PUSCH,
   PDSCH, PDCCH, PUCCH, PRACH, SSB, CSI-RS) with single-channel binaries
   and scale cells / PRBs / layers until the latency budget is exceeded — tight
   isolation exposes each channel's own demand. It is used to *attribute* the
   integrated result, never to produce the headline numbers.

The comparison that matters: the **sum of per-channel demand vs the whole-GPU
peak** shows where capacity is additive and where it becomes
contention-limited. Use long (~10,000-slot) runs so the P99.9 tails vs the
deadline are trustworthy.

### 5.1 Capture recipe

**Nsight Systems** samples GPU PM (PerfWorks) counters device-wide at
**200 kHz** on every pass, nsys's maximum, scoped to the
`CUPHY_PHY_CHANNELS` NVTX range so duty cycle is per-slot, not whole-process.
`--gpu-metrics-frequency HZ` on `run_all` / `run_capture_sweep` (else the
experiment's `gpu_metrics_frequency`) sets the rate for every pass; a pass in
the experiment's `pass_frequency` map keeps its own rate.
Because no single pass can hold every counter group, we loop multiple passes:

- **Pass 1 (mandatory)** — core SM / DRAM / PCIe + L2 R/W (headline duty cycle).
- **Pass 2 (mandatory)** — L1 + L2-from-L1TEX (L1/L2 demand).
- **Pass 3–4 (optional)** — composite SM SOL, composite L1TEX+L2 SOL
  (NCU-roofline parity).
- **Pass 5–6 (optional)** — SM pipe groups FMA / ALU / XU / Tensor
  (per-pipe instruction throughput; these feed neither the S axis nor resource
  binding).

**Nsight Compute** runs `--set full` per kernel for roofline, occupancy
limiters, coalescing, and the 17 warp-stall ratios — using the same % of peak
composites. Concurrency caveat: NCU's isolated replay removes cross-channel
contention.

Every pass is scoped to the `CUPHY_PHY_CHANNELS` NVTX range;
`capture/run_capture_sweep.py` orchestrates the loop and exports SQLite, and
`capture/run_all.py` drives capture → analysis → dashboard end to end.


## Toolchain map

| Component | Role |
|-----------|------|
| `capture/run_all.py` | End-to-end orchestration: preflight → captures → analysis → dashboard. The optional CUPTI PC-sampling pass is **off by default** for the integrated PHY (see §3.2); when re-enabled (`pc_sampling.enabled=true`) the sampler is **built in preflight** (`--force-build` forces a rebuild), the per-cell pass is part of captures, and it honors `--resume` (skips a cell whose `pcsampling_stalls.csv` exists) and `--rerun-cells N --rerun pc_sampling` (re-runs only that pass, leaving nsys/ncu in place). |
| `capture/run_capture_sweep.py` | The 4(+2)-pass nsys + NCU capture sweep per experiment / cell count. |
| `capture/pc_sampling_pass.py` | Builds + drives the CUPTI continuous PC-sampling injector and decodes `pcsampling_stalls.csv` (live warp-stall reasons). **Off by default**: collects zero samples on this workload (launches invisible to the Callback API; work runs on green/MPS-server contexts — see §3.2). Retained as opt-in for workloads/GPUs whose launches surface to the Callback API. |
| `measure/utilization_analyzer.py` | Parses nsys SQLite + NCU reports → duty cycle / % of peak / occupancy, engines/pipes, warp-stall mix, scaling series, power → `measurement_<label>.json`. Measures; concludes nothing. |
| `measure/nsys_slot_metrics.py` | nsys metric time-series extraction, duty-cycle / idle-split computation (uniform-in-time sampling). |
| `common/stats_ladder.py` | The single shared statistics ladder (percentiles, CoV) used across the toolchain. |
| `measure/viz/plot_measurement.py` | Interactive Bokeh dashboard from `measurement_<label>.json` alone: the measurement tabs, annotated only with customer-supplied `config.reference_lines`. |
| `capture/power_sampler.py` / `measure/power_model.py` | Concurrent board-power sampling and the load-factor power-frequency model. |
