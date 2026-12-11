# ldpc — LDPC decoder, GH200 / ALGO 103

An ASLO optimization task targeting the NVIDIA Aerial cuPHY **LDPC decoder**.
ASLO's evolutionary worker/manager loop is driven against the cuPHY codebase to
make the decoder faster while preserving error-correction quality.

> **Tree pairing.** This task ships inside the cuPHY tree it optimizes (ACAR
> 26.3). The agent image is built from this checkout on the Aerial devel
> container that `cuPHY-CP/container/setup.sh` names, and the frozen baseline
> in `eval/` was measured on that image. A frozen baseline is only comparable
> against the tree and base image it was measured on, so re-establish it (see
> [Establishing the baseline](#establishing-the-baseline)) after the LDPC
> sources or the base image change.
>
> The task first shipped in the ASLO repository as `acar_ldpc`, paired with
> the ACAR 26.2.0 release.

**Goal:** improve **ALGO 103** (`LDPC_ALGO_BG1_Z384_P4_X2`, the BG1/Z384/p4
point kernel `ldpc2::bg1_z384_p4_x2`) **in place** on **GH200 / sm90**,
reducing decode latency at a realistic ~10% BLER operating point with
**equivalent-or-better BLER** across the SNR waterfall (down into the gated
error floor). The decoder is exercised through the standalone `cuphy_ex_ldpc`
benchmark, which synthesizes random codewords, adds AWGN, decodes, and
self-checks against the known source bits (no external golden reference).

**Metric:** `speedup = 1 / geomean_over_configs(candidate_latency / baseline_latency)`
— higher is better; `1.0` == baseline. Latency is timed at the config's ~10%
BLER operating point. A candidate scores **only if** its BLER is
equivalent-or-better at every swept SNR (**BLER is the only quality gate**;
BER is recorded but not gated) and the CUDA-graph and multi-transport-block
launch paths decode exactly like the direct call (see *Launch-path gate*).

## Regime

| | |
|---|---|
| Platform | GH200 Grace Hopper — H100, **sm90** (CC 9.0), aarch64 host |
| Source tree | this checkout (ACAR 26.3) |
| Base image | the Aerial devel image that `cuPHY-CP/container/setup.sh` names (CUDA 13.4) |
| Build archs | `--cuda-archs 90` only |
| Config | BG1 / Z=384 / mb=4 (R≈0.92), QPSK, fp16 LLRs, punctured, 10 BP iterations |
| Interface | transport-block (the benchmark's only interface) → `ldpc2_BG1_algo103_tb` |
| Kernel selection | forced `-a 103` (dispatcher bypassed) |
| Gate | BLER waterfall only: candidate ≤ baseline × (1 + `quality_tolerance` 0.20) at every swept SNR, gated through BLER ≈ 1e-4 |
| Image | `agent_ldpc` |

Scored invocation:

```
cuphy_ex_ldpc -g 1 -Z 384 -p 4 -n 10 -S <snr> -a 103 -f fp16 -P
```

### History: why algo 103, not algo 56

This task originally targeted **algo 56** (`LDPC_ALGO_INDEX_BP_X2_LOWP`, the
low-precision index-BP kernel, 151.1 us on ACAR 26.2.0). An earlier ASLO
campaign on that target is what produced algo 103, which shipped in ACAR
26.2.0. The prompt invites reuse of in-tree kernels, so the first algo-56 run
on that tree (2026-10-01) simply wrapped the algo-103 body under algo 56's
kernel name in generation 0 and scored 2.66x -- a rediscovery, not new work.
Retargeting to algo 103 made the baseline the best kernel that tree had for
this config (`ldpc.cpp` credits it ~19% over the general band kernel that also
covers it), so any score above 1.0 was new. That still holds on ACAR 26.3
(see *Other kernels for this config*).

### Why the algo index is forced

In this tree the transport-block dispatcher (`choose_band_algo_tb` in
`ldpc.cpp`) routes this config to algo 103 on its own, but the scored run does
not rely on it: `-a 103` pins the kernel, so a candidate can neither score by
rerouting the config nor lose its score to a dispatcher change. Algo 103 is
registered for compute capability 8.0, 8.6, 8.9, 9.0, 10.0 and 12.x in
`ldpc.cpp`; its `can_decode_config` accepts
only BG1/Kb22/Z384/p4 fp16 hard-output with `max_iterations >= 1`. It declares
`CUPHY_LDPC_ALGO_REQUIRES_PUNCTURED_INPUT`, and `cuphy_ex_ldpc` enforces it, so
`-P` is mandatory. Scoring is entirely self-relative to the frozen algo-103
baseline.

### Other kernels for this config

Besides algo 103, two in-tree kernels decode BG1/Z384/p4: algo 62
(`LDPC_ALGO_BG1_SHUFFLED_Z384_P4_X2`, `ldpc2_shuffled.cu`), a shuffled-schedule
point kernel for the same config built around QAM256 and new in ACAR 26.3, and
the band decoder algo 201 (BG1, p 4-11; it existed in 26.2.0 under a Z256UP
name). Band decoders 202-205 and the Z<32 decoders 211/212 do not cover this
config. A faster in-tree body would let a candidate score by transplanting it,
as happened with algo 56, so each was measured against algo 103 at the
operating point (6.861 dB, 10 iterations, the harness's timing and quality
flags):

| Algo | Latency (`-w 1056 -r 100`) | BLER (`-w 384 -e 500`) |
|---|---|---|
| 103 (`-a 103`, and auto-select `-t`) | 57.4 us | 0.101 |
| 201 | 70.2 us | 0.101 |
| 55 | 121.6 us | 0.101 |
| 56 | 151.2 us | 0.101 |
| 62 | 220.3 us | 0.0078 |

Algo 62 does four sub-iterations per iteration, so it is not comparable
iteration for iteration, but cutting its iterations does not make it a donor
body either: at `-n 2` it takes 52.3 us with BLER 0.998, and at `-n 3` 73.3 us
with BLER 0.78. Auto-select lands on algo 103 (same latency and the same 504
block errors in 4992), as `choose_band_algo_tb` says it should.

### Baseline measurements (ACAR 26.3)

Waterfall (algo 103, `-e 500`; every point stopped on its 500-error target, so
the block cap does not affect these numbers):

| SNR (dB) | 6.673 | 6.861 | 7.002 | 7.084 | 7.166 |
|----------|-------|-------|-------|-------|-------|
| BLER | 0.591 | **0.101** (operating point) | 8.00e-3 | 1.04e-3 | 1.06e-4 (gate) |

Latency at 6.861 dB with `-w 1056 -r 100`: **57.5 us** reported by
`event_timer` (155.1 Gbps), against 57.5 us of nsys GPU kernel time (21
instances). The reported metric is essentially pure kernel time, so a kernel
improvement of X% shows up as approximately X% on the metric.

Algo 103's device code is unchanged from ACAR 26.2.0, and so are its numerics:
calibration lands on the same five SNRs and the waterfall's BER and BLER
agree with the 26.2.0 baseline to every printed digit. Only the toolchain
moved (CUDA 13.3 to 13.4), and the kernel still compiles to the same 1,872
SASS instructions. The 26.2.0 operating point timed at 57.4 us; a frozen
baseline is still only comparable to the tree and image it was measured on.

The cliff is extremely sharp -- all five scored targets fall inside ~0.5 dB --
so SNR steps during calibration must stay at or below 0.05 dB.

### Quality gate

At every swept SNR the candidate passes if its BLER is at most
`baseline_BLER × (1 + quality_tolerance)` = 1.2× baseline. There is no absolute
slack term, so the gate is equally strict at the error floor as on the
shoulder.

A purely relative gate is only sound if every baseline BLER is well resolved.
`find_operating_points.py` guarantees that: it refuses to emit `sweep.json`
unless every gated point's **measured** BLER × `quality_max_block_cnt` ≥
`quality_min_block_errors`, i.e. each gated baseline point stops on its error
target (~500 errors, ~±4.5% relative) rather than on the block cap. The cap is
1e7, 2× headroom over the 1e-4 gate. If a recalibration trips the check, raise
`quality_max_block_cnt` in the spec.

### Launch-path gate

The quality sweep and the timing call `decode_tb()` directly with one
transport block holding an even number of codewords. At the operating SNR,
`run_evaluation` (once BLER passes) and `establish_baseline` also decode 345
codewords per batch directly, through the CUDA-graph path (`--graph`, which
launches through `get_launch_config`), spread over many transport blocks
(`-d`: 31 of 11 codewords and one of 4, so CTAs end half-filled and codewords
pair differently than in the direct run), and with both, and require exactly
the same bit and block error counts on every path. Each codeword decodes
independently from the same RNG stream, so the counts match exactly on a
correct tree; a difference is a launch-path bug. On the pristine tree all four
runs report 23500 bit / 518 block errors in 5175 blocks at 6.861 dB, about
0.5 s each.

Eval cost: `run_evaluation` holds the GPU lock for about 25 s: the quality
sweep is ~23 s, dominated by the 7.166 dB point (~18 s, ~4.7M blocks), and the
launch-path gate and the timing run take about a second each. Error-limited
runs stop at 500 errors, so the 1e7 cap only lengthens runs for candidates
better than ~5e-5 at the deepest point.

### Which kernel is timed

Algo 103 has a single kernel, **`ldpc2_BG1_algo103_tb`** in
`error_correction/ldpc2_algo103.cu` (168 registers, no spills, 1 CTA/SM). There is
no accessory/no-accessory twin (unlike algo 56's `LDPC_LAUNCH_TB_KERNEL_X2`
pair). It has two launch entry points: `bg1_z384_p4_x2::decode_tb`, the direct
call the benchmark times, and `get_launch_config`, the launch descriptor
cuPHY's PUSCH pipeline turns into a CUDA-graph kernel node. In this tree the
transport-block dispatcher can route BG1/Z384/p4 to algo 103 in production
(when PUSCH's LDPC decode flags allow it), so both must launch the same
configuration; the launch-path gate (above) checks it. Nearly all device code lives in `ldpc2_algo103.cuh`, which
`ldpc2_algo201.cu` also includes -- `prompt.md` warns agents about that.

Measure on an idle GPU. Two concurrent workloads on the same device inflate the
event-timed average substantially, and nothing in the harness detects it.

## `cuphy_ex_ldpc` notes

- **Transport-block interface only.** `-b` is deprecated and has no effect
  (the benchmark prints a note when it is given). The harness does not pass it
  and rejects a sweep config that sets `tb`.
- **No `--bicm`.** `cuphy_ex_ldpc` has no BICM bit-interleaver option. The
  harness raises if a config sets `bicm`.
- **No APP-fidelity gate.** The tree ships `cuphy_ex_ldpc_rm`, but the
  harness does not use it; BLER is the only quality gate.
- **`-f` takes a value.** `-f,--fptype` is an option with a
  `CheckedTransformer`, so the harness passes `-f fp16`; a bare `-f` would
  swallow the following token and fail validation.
- **`cppcheck` is not needed.** `ENABLE_CPPCHECK` defaults to `OFF` and the
  phase 4 `perf` preset this image builds with leaves it off (on ACAR 26.2.0 it
  defaulted to `ON` and cmake required cppcheck at configure time).

## Layout

```
ldpc/
├── task_config.json   # ASLO run config (models, evolution loop, constraints)
├── prompt.md          # the task prompt
├── eval/              # MCP eval harness (scoring)
├── docker/            # agent container build
└── baseline/          # operating-point calibration + baseline tooling
```

### `task_config.json`

The ASLO run definition: container image/resources, worker & manager models,
the evolution loop (population size, ideas per generation, generations,
parallelism), and the `constraint_checks` that keep optimizations honest — full
iteration count, no benchmark gaming, and no editing what measures the
candidate.

### `prompt.md`

Frames the optimization problem, hardware, metric, and degrees of freedom for
the worker. Agents are told to work inside the algo-103 sources
(`ldpc2_algo103.{cu,cuh,hpp}`), what algo 103 already does (so they don't
re-implement it), and that `ldpc2_algo103.cuh` is shared with algo 201. The
prompt deliberately carries no results from earlier campaigns, so workers
explore the lever space without inherited "this didn't help" priors.

### `eval/` — scoring harness

- `mcp_server.py` — MCP server exposing the eval tools the worker calls
  (`run_evaluation`, `run_measurement_only`, `run_on_gpu`, `run_nsys_profile`,
  `run_ncu_profile`, `run_ncu_source`, `run_cuda_disasm`, `get_metric_info`).
  `run_on_gpu` runs an ad-hoc shell command (e.g. a by-hand `cuphy_ex_ldpc`)
  under the shared GPU lock, capped at 15 s. `run_evaluation` refuses to
  evaluate while the tree has untracked source files, which
  `solution.patch` (`git diff HEAD`) would leave out. `establish_baseline` is
  registered only when `LDPC_BASELINE_REF` is set, which `baseline/worker.py`'s
  baseline mode does; campaign workers never see it. Imports `mcp_utils` from
  the ASLO checkout, which ASLO mounts at `/workspace/mcp_utils`.
- `build.sh` — rebuilds `cuphy_ldpc`, `cuphy`, and the standalone
  `cuphy_ex_ldpc` benchmark after source edits.
- `configs/sweep.json` — the swept config, its operating point, and quality-gate
  parameters. **Generated** from `baseline/sweep_spec.json` (do not hand-edit).
- `baseline_ref.json` — the frozen baseline candidates are scored against.
  Produced by the re-baseline flow below.

### `docker/` — agent container

- `dockerfile_agent_container` — builds the cuBB SDK (single `build.perf.*`
  configuration) on top of the Aerial build devel image, with the agent CLIs
  and tooling. The eval harness is mounted at `/workspace/eval` at runtime, not
  baked in.
- `build_agent_container.sh` — image build entrypoint. The SDK root defaults
  to the enclosing checkout:

```bash
./docker/build_agent_container.sh [/path/to/cubb_sdk]
```

The base image comes from `cuPHY-CP/container/setup.sh`
(`$AERIAL_REPO$AERIAL_IMAGE_NAME:$AERIAL_VERSION_TAG`, each overridable from
the environment as with `run_aerial.sh`); an empty `AERIAL_REPO` names a
locally built image, which `cuPHY-CP/container/build_base.sh` and
`build_devel.sh` produce. Set `BASE_IMAGE` to use a specific image instead,
for example one pinned by digest. The task image records its base in the
`aslo.base_image` and `aslo.base_image_id` labels
(`docker image inspect agent_ldpc`).

The build copies into the image what the SDK root `.dockerignore` allows,
without what `../agent_container_exclude.dockerignore` lists: `.git` and
top-level `build*` folders, so neither (nor any credential in `.git/config`)
reaches an image layer. Untracked files inside the allowed
folders are still copied, so build from a clean checkout. The image creates
its own synthetic git baseline and `build.perf.*` tree.

### `baseline/` — calibration & baseline tooling

- `sweep_spec.json` — the hand-authored spec; the **source of truth** for
  `eval/configs/sweep.json`, including the quality-run settings
  (`quality_min_block_errors`, `quality_max_block_cnt`, `quality_w`) that both
  calibration and the eval gate use.
- `find_operating_points.py` / `.sh` — calibrate the config's SNR waterfall and
  emit the generated `sweep.json`. The bracket auto-extends from `snr_hint` to
  the actual cliff, so no SNR grid is maintained by hand. Fails without writing
  `sweep.json` if a gated point would not be error-limited (see *Quality gate*).
- `worker.py`, `run_baseline.sh`, `run_profile.sh` — drive the eval MCP server
  through `agent_wrappers` in the same container candidates run in, to freeze
  the baseline and to profile/score a patch.

Every `baseline/` tool writes its output to `baseline/runs/<label>/`
(gitignored), like the other tasks here. Without `--label`, `run_baseline.sh`
and `run_profile.sh` name the run `<mode>_<backend>_<YYYYMMDD_HHMMSS>` and
`find_operating_points.sh` names it `operating_points_<YYYYMMDD_HHMMSS>`. The
results that matter are promoted into `eval/`.

## Establishing the baseline

Requires the `agent_ldpc` image, an ASLO checkout with the
`agent_wrappers` package installed in its `.venv` (see the ASLO README), and a
token file for the backend (`--claude-token-file`, or `--codex-token-file`
with `--backend codex`; see "Credentials" in the ASLO README). `ASLO_ROOT`
must point at the ASLO checkout, because `mcp_utils/` lives there rather than
in this tree.

```bash
# From this task directory (agentic_workflows/aslo_tasks/ldpc/)
export ASLO_ROOT=/path/to/aslo

# 1. calibrate + promote the generated sweep.json
./baseline/find_operating_points.sh --label op1 --freeze

# 2. freeze the baseline reference (writes eval/baseline_ref.json)
./baseline/run_baseline.sh --label op1_ref --backend claude \
    --claude-token-file ~/tokens/claude.token --freeze

# 3. confirm the algo-103 kernel actually ran and exercise every tool
#    (nsys.txt should show ldpc2_BG1_algo103_tb)
./baseline/run_profile.sh --label op1_profile --backend claude \
    --claude-token-file ~/tokens/claude.token --ncu --ncu-source
```

Re-run this whenever `sweep_spec.json` changes, the LDPC sources move, or the
image is rebuilt on a different base.

## Running the task

```bash
# From the ASLO checkout
python3 orchestrator.py /path/to/aerial_sdk/agentic_workflows/aslo_tasks/ldpc \
    --claude-token-file ~/tokens/claude.token
```

Campaign output lands in `workspaces/` in this task directory (gitignored).
