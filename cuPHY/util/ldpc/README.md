# LDPC decoder test bench

Tools for the LDPC example binaries (`cuphy_ex_ldpc`, `cuphy_ex_ldpc_rm`,
`cuphy_ex_ldpc_mixed`) to check correctness and decoding performance:

- **Does it compute the right beliefs?** — per-iteration APP (LLR) fidelity
  against a reference, checked every iteration rather than only at the output.
- **Does it actually decode?** — transport-block BLER against SNR.
- **Can fewer launches help?** — [mixed-configuration benchmarks](#mixed-configuration-benchmarks)
  compare explicit bin layouts and an experimental CPU planner.

## Scripts

```text
script                     via ldpc_test.py     what it does
-------------------------  -------------------  ---------------------------------------------
ldpc_test.py               (entry)              Thin dispatcher for everything below.
llr_diff_sweep.py          llr-diff             Per-iteration APP vs a REFERENCE DECODER
                                                (default algo40 box-plus). TV-free: generates
                                                its own input. Sweeps the Z x p grid, BG1+BG2,
                                                prints a heatmap + PASS/FAIL. --csv records
                                                per-cell metrics.
llr_check_sweep.py         llr-check            Per-iteration APP vs the MATLAB GOLDEN
                                                (/APP_history in a test-vector .h5), one vector
                                                per p. Naming rules below.
ldpc_rm.py                 find-snr             BLER over the full PUSCH rate-matching path;
                           find-bler            UCI on PUSCH not supported. find-snr searches
                                                for the SNR at a target TB BLER, find-bler
                                                measures it over a fixed range. Both report
                                                per-point latency.
plot_ldpc_app.py           (standalone)         Plots APP trajectories from a ref/DUT .h5 pair.
                                                --llr_check writes ldpc_dut.h5 on every run;
                                                --llr_diff needs --dump-h5.
ldpc_bench_common.py       (library)            Not a test: locates the example binary under
                                                the usual build-dir names.
```

`ldpc2_decoder_bands.yaml` is the scope list for `llr-check`: which decoders,
over which p.

The binaries used by the above .py scripts live in `cuPHY/examples/error_correction/`:

```text
cuphy_ex_ldpc.cpp            LDPC CB-based unit test, driven by codeblock params
                             such as {Z, p, filler bits, puncture}, accepting SNR
                             and modulation. No BICM support.
cuphy_ex_ldpc_rm.cpp         LDPC TB-based unit test, driven by PUSCH allocation
                             parameters such as {num_PRB, layer, MCS, MCS table},
                             accepting SNR. Contains PUSCH rate-matching;
                             data-only, no UCI.
cuphy_ex_ldpc_util.{hpp,cu}  PUSCH rate-match / de-rate-match, CRC and MCS math
                             for the bench. The header depends only on public
                             cuphy.h / cuphy.hpp; the .cu reuses the product
                             rate-matching and ldpc_params headers.
ldpc_interm_check.{hpp,cpp}  The comparison engine shared by both
                             "cuphy_ex_ldpc" and "cuphy_ex_ldpc_rm":
                             check_APP, the gates, the TV /params reader, and the
                             DUT .h5 writer.
```

## Quick start

```bash
cd cuPHY/util/ldpc

python3 ldpc_test.py --help               # list commands

# APP fidelity: full BG1 Z x p grid vs the algo40 reference (~3 s, 1247 cells)
python3 ldpc_test.py llr-diff  --algos 35 --bg 1 --z 32-384 --p 4-46

# APP fidelity vs the MATLAB golden, one vector per p
python3 ldpc_test.py llr-check --algo 40 --testvectors-dir <dir>

# BLER: find the SNR at 10% TB BLER (bisects; ~6 s at --min-error-tb 20)
python3 ldpc_test.py find-snr  --n-prb 151 --nl 1 --mcs 27 --mcs-table 2 \
    --algo 40 -n 10 --target-bler 0.10 --min-error-tb 20

# BLER: waterfall over a fixed SNR range, START,STEP,END (~8 s)
python3 ldpc_test.py find-bler --n-prb 151 --nl 1 --mcs 27 --mcs-table 2 \
    --algo 40 -n 10 --snr-range 24.6,0.4,26.6 --num-tbs 500
```

Both BLER commands take `-o <file.csv>` for machine-readable output and
`--log-dir <dir>` for the per-point decoder logs.

`find-snr` derives its transport-block count as
`ceil(--min-error-tb / --target-bler)`, so the default `--min-error-tb 100`
means 1000 TBs per point at a 10% target. Lower it for a quick check.
`--target-bler` also takes a list (`0.2,0.1,0.01`), giving one operating point
per value in a single run.

### Early termination

`--et` turns on CRC-based early termination, so a codeblock stops when CRC
passes. `--iter-count` reports the per-CB iteration spread.

```bash
python3 ldpc_test.py find-bler --n-prb 151 --nl 1 --mcs 27 --mcs-table 2 \
    --algo 35 -n 10 --snr-range 25.4,1,25.4 --num-tbs 100 --et
```

The `iter` column then shows `min/mean/max` instead of `NA`:

```text
   SNR    TB_BLER   TB errors      iter
 25.400   0.00000     0/100      5/6.44/9
 25.400   0.00000     0/100         NA
```

In the `-o` CSV, `--et` also fills `cb_bler` / `cb_err` / `cb_total` from the
decoder's own CRC results; they are empty without it.

### Test-vector requirements for `llr-check`

`llr-check` discovers vectors **by filename**. Yours must be named

```text
<anything>_bg<BG>_Z<Z>_p<p>.h5        e.g. mytv_bg1_Z384_p21.h5
```

and sit directly in `--testvectors-dir`.
`BG` and `Z` come from `ldpc2_decoder_bands.yaml`; `p` is the parity-node
count. Vectors produced by the `genTV_ldpc.m` flow already follow this.

If **no** p finds a vector the sweep exits non-zero and names the pattern it
looked for, rather than reporting an empty pass. If only *some* p are missing
they are listed as `NO-TV` in the summary and the sweep still exits 0 — check
that line before reading a `PASS` count as full coverage.

The name is also checked against the file's own `/params`, so a mislabelled
vector is reported as `ERR` (and exits non-zero).

To check an arbitrarily-named vector, skip the sweep and call the binary
directly — it reads BG/Z/p from the file, not the name:

```bash
cuphy_ex_ldpc_rm -i /path/to/anything.h5 --llr_check -a 40 -n 10
```

The binary is auto-detected under `build.aarch64`, `build-minimal-arm`,
`build-minimal-x86` or `build/`. `llr-diff` and `llr-check` take `--bin` to
override; `find-snr` / `find-bler` always autodetect.

## Build prerequisite for the APP checks

`llr-diff` and `llr-check` read the decoder's per-iteration APP, which only
exists if that decoder's ET-free dump twin was compiled in:

```bash
cmake --preset <preset> -DCUPHY_LDPC_SPLIT_DUMP_KERNELS=ON   # OFF by default
```

Which decoders carry a twin is listed in `ldpc2_decoder_bands.yaml`.
`find-snr` / `find-bler` do not need the flag.

- No dump twin: `llr-check` reports `ERR`, exits non-zero.
- No dump twin: `llr-diff` reports `NO-DUMP`, exits non-zero.
- Config not supported by the decoder: `N/A`, stays a non-failure.
- Config not supported by the ref decoder: `REF-N/A`.

## Pass criteria (APP checks)

A cell passes when all three hold: `p99err_rms <= 0.07`, `SNR >= 30 dB`, no sign
flips in the last 3 iterations. Gates live in `ldpc_interm_check.hpp`; the
scripts use its defaults.

Only the core columns `(Kb+4)*Z` are compared; the kernels do not update the
extension-parity columns during iterations. These checks are a per-iteration
APP sanity check, not a substitute for BLER verification.

## Mixed-configuration benchmarks

`cuphy_ex_ldpc_mixed` compares fewer mixed-configuration graph nodes against
independent original-decoder nodes (`exact_parallel`), using identical generated
inputs. It checks decoded bits and output guards. This is an experimental
benchmark; production PUSCH setup does not use its planner.

Mixed launches also require decoder-library support: per-TB parity and lifting
metadata in `cuphyLDPCDecodeDesc_t`, initialized by descriptor setup and consumed
by the mixed-capable ALGO 201-205 and 211/212 kernels.

| ALGO | Base graph | Legal Z range | Parity band per bin |
|------|------------|---------------|---------------------|
| 201 | BG1 | 32..384 | 4..11 |
| 202 | BG1 | 32..384 | 12..21 |
| 203 | BG1 | 32..384 | 22..34 |
| 204 | BG1 | 32..384 | 35..46; separate Z < 256 from Z >= 256 |
| 205 | BG2 | 32..384 | 4..21, 22..29, or 30..42 |
| 211 | BG1 | 2..30 | 4..13 |
| 212 | BG2 | 2..30 | 4..12, 13..22, 23..32, or 33..42 |

Use legal 5G NR lifting sizes, at most 32 transport blocks (TBs) and at most
eight distinct Z values per bin, and at most 32 TBs per exact p/Z node (repeated
configurations split into additional exact nodes). Without `--mixed-bins` or a
planner the whole batch is one bin. Mixed decoding requires common Kb within
each bin, common policy, punctured FP16 input and hard output, without ET.
Each exact node also holds one Kb. Kb sets the hard-output length (`Kb * Z` bits);
the BG2 parity-check graph still has ten information columns. Kb remains common
within a bin in this interface. For single-algorithm BG2 runs, the generator
derives Kb from Z (6/8/9/10), so pass `--kb 10` to mix BG2 Z values across 64. ALGO 204's high-Z path requires one resident CTA per SM.

### Build and run

From the repository root, inside the configured Aerial container:

```bash
CCACHE_DISABLE=1 cmake --build <build-dir> --target cuphy_ex_ldpc_mixed

# Explicit layout: two mixed-p nodes versus four exact p/Z nodes.
<build-dir>/cuPHY/examples/error_correction/cuphy_ex_ldpc_mixed \
  -a 201 --Z 128,128,384,384 --parities 4,8,4,8 --codewords 64 \
  --mixed-bins 0,0,1,1 --mixed-order descending --csv mixed.csv

# Planner v2: choose bins and node creation order with the measured rule.
<build-dir>/cuPHY/examples/error_correction/cuphy_ex_ldpc_mixed \
  -a 201 --Z 128,384 --parities 4,8 --codewords 4 \
  --rule-planner --csv planned.csv

# GPU regression checks for exact-node splitting, rule A/B mode and Kb overrides.
python3 cuPHY/util/ldpc/test_mixed_benchmark.py \
  <build-dir>/cuPHY/examples/error_correction/cuphy_ex_ldpc_mixed
```

`--parities` has one entry per TB; `--Z` and `--codewords` take one value or
matching lists. Bin IDs are dense, zero-based and follow input order.
Omit `--mixed-bins` and `--rule-planner` to use one bin for the batch.
`--mixed-mode auto` chooses mixed-p for common Z and mixed-p/Z otherwise;
explicit or planned exact p/Z bins use the original kernel. See `--help`
for other controls.

The planner returns a bin ID per TB and an ALGO per bin. The harness gathers
each bin's descriptors, then calls its `prepare_*_mixed_launch` helper. That
helper selects the concrete function from the bin's Z values, parity band and
launch geometry: common-Z `_mixed_p`, mixed-Z `_mixed_pz`, pinned-Z variants,
ALGO 204's `_lowz` storage path, or ALGO 205's register variant. Thus the planner
influences the function choice through bin contents; it does not return a kernel.

Each mixed launch reserves the maximum dynamic shared-memory image required by
any TB in its bin. This is a capacity rule, not an occupancy guarantee: resident
CTAs depend on shared memory, registers and the GPU. Recheck occupancy when
changing the bin rules or target GPU.

### Production integration boundary

A PUSCH cell group batches cells processed by one PUSCH instance, with one LDPC
graph capacity. Integration should plan the active TBs of one cell group for one
slot, using the instance's configured TB and LDPC-node limits. A whole-slot
benchmark containing several cell groups is not a plan for one such instance.

`rule_max_tbs` (32) limits TBs **per bin**, not per cell group. The production
cell-group TB limit (`MAX_N_TBS_PER_CELL_GROUP_SUPPORTED`, normally 256;
320 with `ENABLE_64C`) and configured
LDPC-node limit (`pusch_nMaxLdpcHetConfigs`) are separate bounds. This benchmark
planner accepts arbitrary batch sizes and has no node-budget input. Its result
must not be submitted to a fixed production graph without checking available
nodes. Integration must define how an over-budget batch is handled; further
merging cannot always fit a budget because ALGO, Kb and descriptor limits still
apply, and relaxing the measured Z rules can increase decoding latency.

The per-Z adjacency tables are passed by value in the mixed kernel parameter
block. They require no device-table allocation, upload or lifetime management.
Moving them to device memory would reduce the parameter block but add pointer
loads and storage ownership; that change needs a measured comparison.

### Reading results

`gpu_us` measures whole-graph completion; CSV retains every sample. It starts
at an event recorded before `cuGraphLaunch`, so by default it includes host
submission when the GPU waits for it (about 1 us per node; see `submit_us`).
`--hold-launch` holds the stream until all launches are queued and removes it. The default
`--runs 1 --samples 101` measures isolated launches after warm-up. Larger
`--runs` measures replay throughput. `--shared-graph` changes the timing topology;
compare results with the same topology. CPU planning, preparation and graph-update
costs are reported separately, excluding upstream grouping. Do not add
isolated-bin timings to estimate a whole layout.

### Planner v2

The rule planner ([`ldpc_mixed_rule_planner.hpp`](../../examples/error_correction/ldpc_mixed_rule_planner.hpp))
takes any number of TBs of all groups in one call. It has no cost model. It splits
the TBs by group, Kb and a part key, and fills each split in (Z, p) order up to
32 TBs and eight Z per bin. The part key uses the largest CB count per TB in the
group, computed before splitting by Kb. Up to 16 CBs per TB, ALGO 201/204 keep
one Z per bin, ALGO 202/203/205 use 32-wide Z intervals, and ALGO 211/212 allow
the group's supported Z values to mix. Intervals are (0, 32], (32, 64], and so on;
Z=36/64 can mix for ALGO 205, but Z=64/72 cannot. Above 16 CBs per TB every
group uses one Z per bin. The full 3,456-configuration sweep uses 180 bins at
1, 4 and 16 CBs per TB.

These GB203 measurements include sparse and uneven batches; a full-group sweep
can hide the overhead of mixed kernels. The restrictions reduce known risks,
but some tested batches still exceed a 5% or 10% slowdown versus exact launches.
A TB outside the band table (for example BG1 Z < 32, p >= 14) gets its
own bin. Bin IDs set kernel-node creation order. By default, bins use descending
workload over all groups: sum of ceil(CBs / 2) per bin, with fill-order ties.
This key differs from the CTA count at Z < 32. `rule_order::z` keeps fill order.
There is no connection-count input or node remapping. CUDA chooses actual start
order; this policy does not impose execution dependencies.
`cuphy_ex_ldpc_mixed --rule-planner [--rule-order blocks|z]` uses it for one run.
With `--algos` (one ALGO per TB) and `--kbs` (one Kb per TB) the harness runs TBs of
several ALGOs as sibling kernel nodes behind one common kernel parent. The parent
is one thread writing a token, and its execution is included in graph timing.
Both exact-parallel and mixed graphs use this topology, including with
`--shared-graph`; exact-serial chains its LDPC nodes after the same kind of parent.
Reported node counts count LDPC launches only, excluding the parent. This models
PUSCH's parent-to-LDPC relationship; standalone timings do not establish full-slot
performance. Each bin and each exact node holds one ALGO and one Kb.

For offline sweeps use `bench_mixed_p.py` (ALGO 201) or `bench_mixed_bins.py`
(layouts across supported bands). `bench_mixed_group.py` times one full config
group (one TB per (Z, p), up to 522 TBs) as exact, maximum-merge, one-node-per-Z
or JSON plans, with `--hold-launch`; `--mixed-kernel-on-exact` gives the
mixed-capable kernel on exact nodes for an A/B. `--groups all` (or a list, optionally
with `--configs-json`) puts the groups in one graph; plans `rule_blocks` and `rule_z`
use the rule planner. See each script's `--help`. Revalidate the heuristics
after changing the GPU, kernels or decoding policy; they do not guarantee a latency budget.
With `ENABLE_TESTS=ON`, CMake builds `test_mixed_rule_planner` and registers the
CPU planner, Python oracle, packing-strategy tests and GPU decode regressions.
Run them with:

```bash
CCACHE_DISABLE=1 cmake --build <build-dir> --target test_mixed_rule_planner cuphy_ex_ldpc_mixed
ctest --test-dir <build-dir> --output-on-failure -R 'test_mixed_'
```

The GPU regression checks cover repeated configurations and same-Z mixed parity
in every band, including odd CB counts and both ALGO 204 storage paths.
Alternatively, run the standalone CPU planner checks from the repository root:

```bash
c++ -std=c++20 -O2 -Wall -Wextra -Werror -Wconversion -Wsign-conversion \
  -IcuPHY/examples/error_correction cuPHY/util/ldpc/test_mixed_rule_planner.cpp \
  -o /tmp/test_mixed_rule_planner
/tmp/test_mixed_rule_planner
python3 cuPHY/util/ldpc/check_rule_planner.py --bin /tmp/test_mixed_rule_planner
```

`--time` prints the CPU time per call; `--dump` reads `Z p BG Kb codewords`
lines and prints one bin ID per line (`--dump z` for fill order). `check_rule_planner.py --bin <test binary>`
compares the bins in both orders with sequential fill from `mixed_plan_strategies.py`.
Subset files use `[p, Z]` or `[Z, p]` pairs; `--pair-order pz|zp` selects the format.
Automatic detection rejects ambiguous inputs. Minimum-node packing is tested
separately by `test_mixed_plan_strategies.py`.
