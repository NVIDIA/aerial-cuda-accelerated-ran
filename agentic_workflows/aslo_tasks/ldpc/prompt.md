# LDPC Decoder Optimization on GH200 (BG1 / Z384 / mb4, forced ALGO 103)

## Objective

Make the NVIDIA Aerial cuPHY **LDPC decoder** faster on one specific configuration -- **BG1, lifting size Z=384, parity-node count mb=4** (code rate R≈0.92), QPSK, fp16 LLRs, punctured, running **10 belief-propagation iterations** over the **transport-block (TB) interface** -- while preserving error-correction quality. Success means a genuine latency reduction at this config's operating point with **equivalent-or-better BLER across its SNR waterfall**.

The decode kernel is pinned by an explicit `-a 103` index. **Your job is to improve ALGO 103 in place**: make the existing BG1/Z384/p4 point kernel faster on Hopper. Work inside the algo-103 sources rather than routing the slot elsewhere -- the eval times nothing else.

**Algo 103 is already a heavily optimized kernel.** It is the fastest decoder in this tree for this config (the `ldpc.cpp` enum comment puts it ~19% ahead of the general band kernel that also covers it), and it was itself produced by an earlier evolutionary optimization campaign on this exact config. The easy, well-known levers are already in it (see *What algo 103 already does*). There is no faster in-tree body to transplant: the gains left are the ones nobody has found yet.

**This is a single-config run: optimize hard for BG1/Z384/mb4.** You are *not* asked to keep other base graphs, lifting sizes, parity counts, modulations, or other algorithm indices fast. Algo 103 already accepts only this config. (Just don't break the build; see *Shared headers* below.)

This task exercises the decoder through the standalone `cuphy_ex_ldpc` benchmark, which synthesizes random codewords on the GPU, modulates and adds AWGN at a configurable SNR, decodes them, and self-checks the decoded bits against the known source bits -- that is the BLER quality measurement, and it is the **only** quality gate here (the launch-path gate below checks how the kernel is launched, not its numerics).

## Hardware

- **GPU**: NVIDIA GH200 Grace Hopper -- **H100, sm90 / compute capability 9.0**, 132 SMs, HBM3. The host is **aarch64 (Grace)**, not x86.
- The image builds for **sm90 only**, so the scored kernel is source-compiled from the tree you edit.
- Registers: 64K 32-bit registers per SM. Shared memory: up to **~227 KB per block opt-in**.
- The exact scored invocation is:

```
cuphy_ex_ldpc -g 1 -Z 384 -p 4 -n 10 -S <snr> -a 103 -f fp16 -P -w 1056
```

(BG1 `-g 1`, Z=384, mb=4 `-p 4`, **10 iterations `-n 10`**, forced index `-a 103`, fp16 LLRs `-f fp16`, puncture `-P`, QPSK by default, `-w 1056` = 132 SMs × 8 codewords per timed launch, i.e. **528 codeword-pair CTAs**, both fp16 lanes of every CTA carrying a real codeword. **No `-t` hint, no auto-select.** The quality sweep runs at a smaller `-w`; read the exact argv from `/workspace/ldpc_cmds.log` after any tool call.)

**Why the index is forced.** The transport-block dispatcher (`choose_band_algo_tb` in `ldpc.cpp`) already routes this config to 103, but the scored run does not depend on it: `-a 103` pins the kernel and bypasses the dispatcher entirely. `cuphy_ex_ldpc` enforces algo 103's declared requirement (`CUPHY_LDPC_ALGO_REQUIRES_PUNCTURED_INPUT`): it refuses `-a 103` without `-P`. **Editing the dispatcher changes nothing.**

## The kernel you are optimizing (pinned by `-a 103`)

**This describes the starting tree, not necessarily the code you were handed.** This is an iterative loop: earlier candidates may already have changed the kernel. Treat the description below as the *baseline reference point* and **always confirm the current hot loop with `run_nsys_profile` / `run_ncu_profile` / `run_cuda_disasm` on the tree you are actually editing** before you optimize.

The scored kernel is **`ldpc2_BG1_algo103_tb`** in `error_correction/ldpc2_algo103.cu`, launched by `bg1_z384_p4_x2::decode_tb`. It is the **only** kernel algo 103 has: there is no accessory/no-accessory twin. It has two launch entry points that must stay in step: `decode_tb`, the direct call the benchmark times, and `get_launch_config`, the launch descriptor that cuPHY's PUSCH pipeline turns into a CUDA-graph kernel node. In this tree the transport-block dispatcher can route BG1/Z384/p4 to algo 103 in production (when PUSCH's LDPC decode flags allow it), so both paths are live. The `.cu` is short; nearly all of the device code lives in **`error_correction/ldpc2_algo103.cuh`** (~3,000 lines).

What the baseline looks like (orientation only -- confirm from your own profile):

- **Algorithm.** Row-layered **normalized min-sum** (fp16x2, 2 codewords per CTA, one per half). Each iteration visits the 4 parity rows 0,1,2,3 in order with one CTA barrier between rows. Normalization is the single library constant `config.norm` (from `g_min_sum_norm_BG1_Z384` in `ldpc.cpp`), applied with an HMUL2 per edge. (A comment above `scale_norm` in `ldpc2_algo103.cuh` says alpha is scheduled per iteration; it is stale -- `scale_norm` is never called on the scored path.)
- **Mapping.** `blockDim = Z = 384` threads, thread `z` owns check-copy `z` of every row. `grdDim = get_total_num_codeword_pairs()` (528 at the scored `-w`). `__launch_bounds__(384, 1)`.
- **State.** Shared memory holds only the 26 × 384 fp16x2 APP/posterior words (~40 KB) plus a `tb_token`. **Every check-to-variable message lives uncompressed in registers**: `c2v_store_t` is `word_t[4][19]`, 76 words per thread. The kernel compiles to **168 registers, no spills** (1,872 SASS instructions), so it runs **1 CTA (12 warps) per SM -- 3 warps per scheduler**. ncu at the baseline: 18.75% theoretical occupancy (limiter: registers), issue slots ~60% busy, IPC ~2.5, ALU the busiest pipe at ~47%, DRAM ~7% -- **latency-bound**, not throughput-bound. The hottest source lines are the `min.xorsign` box-plus and the barrier-gated posterior LDS in `pipe_fwd_edge`.
- **Row update.** `pipe_fwd_edge` / `pipe_bwd_edge`: a forward pass loads the 19 posteriors, forms `v2c = post - c2v` and a prefix sign-min (`min.xorsign.abs.f16x2` via `box_pair`); a backward pass forms each leave-one-out message from prefix and suffix, normalizes it, writes `post' = v2c + c2v_new` back and keeps `c2v_new`. Circulant column+shift offsets are compile-time immediates folded into the LDS/STS addresses.
- **BP loop** (`ldpc2_BG1_algo103_tb_body`): `run_layered_rows_iter0_punctured` (iteration 0), then `run_iter_pf_seed`, then `run_iter_pf_carry` until `config.max_iterations`. It always runs exactly `max_iterations` iterations, with no early termination.
- **Prologue/epilogue.** `load_channel_app_token_nobar` (barrier-free TB-pair lookup + `algo103_llr_loader_narrow`, which issues all LDG.64s for both codewords before consuming any), and a deferred hard-decision pack `ldpc_dec_output_x2_all_warps<22>` built after the loop.

**Your baseline, measured.** `ldpc2_BG1_algo103_tb` runs this config in **57.5 us** as the benchmark reports it, against **57.5 us** of GPU kernel time (nsys, 21 instances). The scored number is essentially pure kernel time, so a kernel improvement of X% lands as roughly X% of score. At 528 CTAs on 132 SMs at 1 CTA/SM, a launch is **4 full waves** of one codeword pair per SM; per-pair decode time is the quantity to reduce.

### What algo 103 already does

Each of these is already in the baseline. Re-implementing one is not an improvement; refining one can be.

- **Iteration-0 puncture elision.** V0/V1 enter at exactly 0, so iteration 0 skips row 0 and collapses rows 1 and 2 to their single punctured-column output (`run_layered_rows_iter0_punctured`).
- **V0/V1 load elision.** The LLR stager never loads the punctured columns.
- **Cross-barrier prefetch / software pipelining.** Posteriors of columns not written by the preceding row are loaded *before* that row's closing barrier (`pf_load_p4`), and the next iteration's row-0 prefetch is carried across the iteration boundary (`pf_row0_t`, `run_iter_pf_carry`).
- **Lane-resident parity posteriors.** The identity-shift columns V23/V24/V25 never touch shared memory, and V22 is carried row 3 → next row 0 in a register (`inlane_post_p4_t`).
- **Leading/trailing box-plus elision** in the prefix/suffix scans, **barrier-free TB-token search**, **dead epilogue flush removed**, **output params deferred past the loop** to shorten live ranges.

## Metric

`ldpc_decode_speedup` -- **higher is better.**

```
speedup = baseline_latency / candidate_latency   (single config, BG1/Z384/mb4 forced algo103)
```

- Latency is timed at this config's **operating point**: the SNR where the baseline's BLER is closest to 0.1. The exact dB value is whatever the frozen baseline calibrated to (see `eval/configs/sweep.json`); read it from the baseline, don't hard-code it.
- `1.0` == baseline. `1.10` == 10% faster than baseline.

### Correctness gates (hard requirements)

**BLER waterfall.** The candidate's BLER must be equivalent-or-better than the frozen baseline **at every swept SNR**: at most `quality_tolerance` (20%) above the baseline BLER at that SNR. The tolerance is purely relative, so it is equally strict at every point. BER is reported but not gated. The swept grid is this config's full waterfall and extends down into the **error floor** (gated through BLER ≈ 1e-4), not just the high-BLER shoulder. Any quality traded away -- at the operating point *or* in the floor -- shows up as a BLER regression and the candidate is rejected.

**Launch paths.** The sweep and the timing call `decode_tb` directly with one transport block holding an even number of codewords. At the operating SNR, `run_evaluation` therefore also decodes an odd number of codewords per batch (345) directly, through the CUDA-graph path (`--graph`, which launches through `get_launch_config`), spread over many transport blocks (`-d`: 31 of 11 codewords and one of 4, so CTAs end half-filled and codewords pair differently), and with both. Every path must report exactly the same bit and block error counts, since every codeword decodes independently from the same noise. A launch-geometry or argument change made in `decode_tb` but not in `get_launch_config`, a token search that assumes one transport block, or a kernel that assumes both fp16 lanes of every CTA hold a codeword, fails here.

BLER is the only quality gate, which means **numerics-changing levers are available**: a different check-node combine, a retuned or rescheduled normalization, a different row order, as long as the waterfall holds across the whole grid including the floor. Verify against the deep-floor points, not just the operating point -- that is where an aggressive low-precision shortcut shows up. The RNG seed is fixed, so the gate always sees the same noise realizations -- and they depend only on the codeword's position in the run, not on `-w`, so a by-hand run at a gated SNR with a smaller `-e` (or a different `-w`) just re-decodes a prefix of the gate's own codewords. When you change numerics, also check new codewords before trusting a marginal pass: through `run_on_gpu`, rerun a gated SNR with a **larger** `-e` than the eval's 500 -- e.g. the BLER ≈ 1e-3 point at `-e 2000` decodes ~4x the gate's blocks in ~8 s, inside `run_on_gpu`'s 15 s cap. The deepest gated point already takes ~18 s at `-e 500`, so it can't be extended by hand.

## Strategy and ideas to explore

Profile first. Call `run_nsys_profile()` to confirm `ldpc2_BG1_algo103_tb` is what runs, `run_cuda_disasm(source="ldpc2_algo103")` for registers, spills and the SASS of the hot loop, then `run_ncu_profile(source="ldpc2_algo103")` for occupancy, issue rate and stall reasons, then `run_ncu_source(source="ldpc2_algo103")` to localize them to source lines and instructions. Let your own profile pick the lever.

**Inventory the decode components in `error_correction/` before inventing.** Other kernel bodies, check-node updates, layer schedules, C2V storage strategies and message layouts are all legitimate donors -- but every in-tree kernel that decodes this config is slower than algo 103, so a donor is a source of *parts*, not a replacement body. Measured here at the operating point: algo 201 (the BG1 p 4-11 band decoder) is ~22% slower at the same BLER, and algo 62 (`ldpc2_shuffled.cu`, a shuffled-schedule point kernel for this config built around QAM256) is ~3.8x slower at 10 iterations and far worse in BLER at the iteration counts where it would be as fast.

Latency levers for this config, at a high level:

- **Latency hiding at 3 warps per scheduler.** The kernel is register-limited to 1 CTA/SM. Either make each warp's instruction stream better at hiding its own latency (ILP, scheduling around LDS→use and barrier drains), or change the register budget enough to fit more warps per SM. Both directions are open: freeing registers (cheaper C2V representation, recomputation, moving state to the largely unused shared memory) or spending the huge idle shared budget.
- **The serial dependency chain of a row.** Each row is a 19-long prefix scan, a 19-long suffix scan and a barrier. The critical path per row, and how much of the next row can be started before the barrier, are levers alongside instruction count.
- **How codewords map onto the machine.** Two codewords per CTA in fp16x2 lanes, one CTA per pair, one thread per check-copy. Other mappings (threads per check-copy, codewords per CTA, persistence, cluster/DSMEM cooperation) are open.
- **Cheaper check-node numerics.** The normalization placement and form, offset vs normalized min-sum, a per-iteration or per-row schedule. The factors are **data**: key them on genuine code parameters (base graph, code rate, lifting size, iteration index), never on the SNR grid or the RNG seed.
- **Exploit sm90.** `cp.async`/TMA, mbarriers, thread-block clusters and distributed shared memory, `__half2` SIMD intrinsics, warp-level primitives.

Explore a diverse set of approaches rather than one idea with different constants; you are not limited to the levers above.

### Shared headers -- edit with care

Algo 103's own surface is **`ldpc2_algo103.cu`**, **`ldpc2_algo103.cuh`** and **`ldpc2_algo103.hpp`**. **`ldpc2_algo103.cuh` is also `#include`d by `ldpc2_algo201.cu`** (algo 201 reuses its box-plus primitives, token search, normalization, output and APP helpers), and it in turn includes the shared `ldpc2_box_plus.cuh`, `ldpc2_bg_desc.hpp`, `ldpc2_crc_dispatch.cuh`, `ldpc2_dec_output.cuh`, `ldpc2_desc.cuh` and `ldpc2_llr_loader.cuh`. Everything compiles into the same `cuphy_ldpc` target with `-Werror`, so a signature or semantics change in a shared piece can break the build even though it cannot affect your score.

**Prefer putting new code in `ldpc2_algo103.cu` or new algo-103-only headers, and make changes to `ldpc2_algo103.cuh` additive** (new functions, or TU-scoped `#define` toggles that default to the current behavior) so algo 201 compiles unchanged. Much of `ldpc2_algo103.cuh` (the scalar/reference paths, the CRC/early-termination helpers) is not on the scored path; check what the scored kernel actually calls before spending effort on a function.

## Anti-patterns (these fail)

- **Cutting iterations.** Every codeword must run the full 10 BP iterations. No early termination, no convergence check that skips work, no reducing `max_iterations`. Doing less work *within* an iteration is a legitimate schedule lever as long as the waterfall holds (the existing iteration-0 elision is an exact example).
- **Gaming the benchmark.** Optimizations must be justifiable from the LDPC algorithm and the GPU architecture -- not derived from the benchmark's fixed RNG seed, its specific SNR points, or its expected outputs. Tuning by genuine code parameters (base graph, code rate, lifting size) is fine.
- **Touching what measures you.** Do not modify the encoder, the `cuphy_ex_ldpc` benchmark, the eval harness, or the baseline/sweep configs.
- **Routing slot 103 to another kernel.** Replacing the body with another in-tree kernel scores less, not more -- they are all slower here.
- **Letting the launch paths drift apart.** If you change algo 103's kernel, grid, block, shared memory or kernel arguments, make the same change in `get_launch_config` as in `decode_tb`, and keep decoding independent of how the codewords are split into transport blocks. The launch-path gate checks both. `get_launch_config` describes a single CUDA-graph kernel node (one kernel, grid, block, dynamic shared memory and at most three arguments, no launch attributes), so whatever `decode_tb` launches must fit that too: one kernel per decode, thread-block clusters only through compile-time `__cluster_dims__`, and any persistent-kernel work counter reset by the kernel itself, not by host code or a memset.
- **Chasing the dispatcher.** `choose_algo_sm90` and `choose_band_algo_tb` are bypassed by `-a 103`. Editing them changes nothing.
- **Trusting the floor from the shoulder.** A low-precision shortcut can look clean at the operating point and blow up at BLER 1e-4. The gate sweeps the floor.

## Source files

All paths under `/opt/nvidia/cuBB/cuPHY/src/cuphy/` unless noted.

| File | Role |
|------|------|
| `error_correction/ldpc2_algo103.cu` | **The scored kernel** `ldpc2_BG1_algo103_tb` and its body `ldpc2_BG1_algo103_tb_body`; the `bg1_z384_p4_x2` host class: `decode_tb` (calls `prepare_ldpc_tb_pair_index` and launches), `can_decode_config`, `get_launch_config`, function attributes. **Optimize here.** |
| `error_correction/ldpc2_algo103.cuh` | All of algo 103's device code: constants (`ALGO103_*`, `MIN_CTA_PER_SM_ALGO103`), the LLR stager, TB-token search, shared-memory sizing, `c2v_store_t`, `inlane_post_p4_t`, `pipe_fwd_edge` / `pipe_bwd_edge`, the per-row and per-iteration drivers (`run_layered_rows_iter0_punctured`, `run_iter_pf_seed`, `run_iter_pf_carry`, `pf_load_p4`). **Optimize here; also included by `ldpc2_algo201.cu`.** |
| `error_correction/ldpc2_algo103.hpp` | The `bg1_z384_p4_x2` class declaration and its `requirements()`. |
| `error_correction/ldpc2_box_plus.cuh` | `min.xorsign.abs` box-plus primitives. **Shared.** |
| `error_correction/ldpc2_dec_output.cuh`, `ldpc2_llr_loader.cuh`, `ldpc2_desc.cuh`, `ldpc2_bg_desc.hpp` | Hard-decision output, LLR loaders, TB descriptors/tokens, base-graph tables. **Shared.** |
| `error_correction/ldpc2_*.cu` (+ paired `.hpp`) | The other decode kernel variants -- donors for parts, not what runs here. |
| `error_correction/ldpc.cpp` | The `LDPC_ALGO` enum (`LDPC_ALGO_BG1_Z384_P4_X2 = 103`), `algo_index_map`, the per-arch registration switch (algo 103 is registered for compute capability 8.0, 8.6, 8.9, 9.0, 10.0 and 12.x), the transport-block dispatcher `choose_band_algo_tb`, the normalization tables, and the forced-index decode entry. |
| `CMakeLists.txt` (`CUPHY_LDPC_SOURCES`) | Add any **new** `.cu`/`.hpp` here so it compiles into `cuphy_ldpc`. |

## How to evaluate

After editing source files, call:

```
mcp__tools__run_evaluation()
```

- The benchmark runs with the **forced `-a 103` index** at **`-n 10`** over the TB interface with `-P`, exactly as the baseline was measured, so candidate and baseline are compared on the same kernel.
- The harness rebuilds (`cuphy_ldpc cuphy cuphy_ex_ldpc`), runs the BG1/Z384/mb4 waterfall, gates BLER, checks the graph and multi-TB launch paths at the operating point, and reports the speedup. A `FAILURE` line names the SNR points that regressed or the launch path that disagreed.
- `run_measurement_only()` skips the quality sweep for fast latency-only feedback. It is **not** a graded result -- final scoring requires `run_evaluation()`.
- If you add **new files**, `git add <file>` first so they appear in the solution patch. `run_evaluation` refuses to run while the source tree has untracked source files (`.cu`, `.cuh`, `.h`, `.cpp`, CMake files and the like) and lists them.

## Tools

All tools are on the `tools` MCP server (`mcp__tools__<name>`) and return text. Every tool that builds or runs the benchmark, except `run_on_gpu`, rebuilds your current tree first. Your in-tree edits are what get built and measured; call the tools without `patch_path`. `config_id` defaults to the only config, `BG1_Z384_mb4_algo103`. Full reports land in `/workspace/`.

| Tool | Interface | What it does |
|------|-----------|--------------|
| `run_evaluation` | `()` | **The graded result.** Builds, runs the full BLER waterfall, gates quality against the frozen baseline, checks that the `--graph` and `-d` launch paths decode exactly like the direct call, and times the operating point. Returns `SUCCESS, <speedup>` or `FAILURE, ...` naming the regressed SNRs or the disagreeing launch path. Saves `/workspace/solution.patch` on success. |
| `run_measurement_only` | `()` | Builds and times the operating point only; no quality check. Returns `MEASUREMENT, <speedup>` (not graded) or `MEASUREMENT_ERROR`. Use for fast latency iteration, then confirm with `run_evaluation`. |
| `run_nsys_profile` | `(extra_args="", config_id="")` | Nsight Systems timeline of the scored invocation: which kernels ran and how long each took. Run this first to confirm the timed kernel (`ldpc2_BG1_algo103_tb` at the baseline). Report: `nsys_profile_<config_id>.txt`. |
| `run_ncu_profile` | `(source="", kernels="", extra_args="", config_id="")` | Nsight Compute section sweep: speed-of-light, occupancy and its limiter, pipe utilization, stall summary. **Name what to profile** (unless `extra_args` is given): `source` -- the `.cu` basename, e.g. `"ldpc2_algo103"` -- profiles every kernel defined in that file; `kernels` -- comma-separated kernel-name substrings from `run_nsys_profile` output, e.g. `"ldpc2_BG1_algo103_tb"` -- overrides it. `extra_args` (raw ncu flags) replaces the whole default command, including the kernel filter -- add `-k regex:<name> -c 1` yourself; output is then raw ncu text. Heavy (kernel replay). Report: `ncu_profile_<config_id>.txt`. |
| `run_ncu_source` | `(source, config_id="", kernels="", top_n=15, arch="")` | Warp-stall PC sampling mapped onto source lines and SASS: which line or instruction stalls, and why. **`source` is required** -- the `.cu` basename, e.g. `"ldpc2_algo103"`. The kernel filter is derived from that file; pass `kernels` to override. Report: `ncu_source_<source>.txt`. |
| `run_cuda_disasm` | `(source, mode="both", lineinfo=True, arch="")` | PTX and SASS for one `.cu` (no GPU run). Per-kernel registers, shared memory, spills (`LDL`/`STL`), and an opcode histogram. **`source` is required**, as above. `mode` is `"sass"`, `"ptx"`, or `"both"`; `lineinfo=False` skips the source-annotated recompile. Files: `cuda_disasm_<source>.{sass,ptx}.txt` -- diff them before and after a change. |
| `run_on_gpu` | `(command, cwd="/workspace")` | Runs a shell command under the shared GPU lock, **hard-capped at 15 s** (killed and the lock released on timeout). For by-hand `cuphy_ex_ldpc` runs (the binary is `/opt/nvidia/cuBB/build.perf.*/cuPHY/examples/error_correction/cuphy_ex_ldpc`; copy the flags from `/workspace/ldpc_cmds.log`), microbenchmarks, `nvidia-smi`, `compute-sanitizer`. Returns `EXIT <code>` (or `TIMEOUT, ...`) plus stdout/stderr, each cut to its first 4000 characters -- redirect long output to a file under `/workspace`. Runs whatever is currently built; it does not rebuild. |
| `get_metric_info` | `()` | JSON description of the metric and its scoring gate. |

Every tool that runs the benchmark (`run_evaluation`, `run_measurement_only`, `run_nsys_profile`, `run_ncu_profile`, `run_ncu_source`, `run_on_gpu`) takes a shared GPU lock, so calls queue behind other candidates' measurements. `run_cuda_disasm` builds but never touches the GPU, so it is the cheapest way to check a register or spill change -- and, with `lineinfo=False`, the cheapest way to rebuild before a `run_on_gpu` run.

**The GPU is shared with other workers.** Any GPU work you start yourself -- a by-hand benchmark run, your own test binary, `nvidia-smi`, `compute-sanitizer` -- **must go through `run_on_gpu`**. Never launch GPU work directly in the shell: it bypasses the lock and corrupts other workers' timing measurements (and yours). For anything longer than 15 s, use `run_evaluation` or the profiler tools. Don't rebuild through `run_on_gpu` or by running `/workspace/eval/build.sh` in the shell either -- a rebuild takes far longer than 15 s, and the tools throttle concurrent builds across workers; let a tool rebuild (`run_cuda_disasm(source=..., lineinfo=False)` is the cheapest). Compiling your own small test program (e.g. `nvcc test.cu`) in the shell is fine; only running it needs `run_on_gpu`.
