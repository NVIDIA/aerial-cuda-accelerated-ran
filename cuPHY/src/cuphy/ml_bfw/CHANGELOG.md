# MLBF changelog

The v3.6 through v3.6.2 comparison was reviewed on 14 October 2026 against
three historical workspace snapshots. Later updates have separate entries. This
changelog covers the ML-BFW runtime, BFC integration for graph selection and
capture, Body/Physics/AUX kernels, and validation tools. It does not cover
the entire Aerial SDK.

The version names identify workspace snapshots; they do not establish official
release tags. Changes are attributed by comparing the actual source trees.
The v3.6.2 changes are described relative to v3.6.1.
The v3.6.3 entry identifies the initial kernel-fusion snapshot relative to the
v3.6.2 integration baseline and notes subsequent dispatch and scheduling updates.

## Integration merge layout

The stack-5 integration keeps the v3.6.2 behavior described below while adopting
the refactored runtime, CUDA Driver API launch helpers, and full-rank build option
`ACAR_ML_BFW_FULL_RANK`. The four canvases, two standard fused graphs, smallest
fitting-canvas selection, N4/N8/N16 masked Body and raw S/T paths, Physics/AUX
optimizations, and masked follower allocation remain part of the runtime.

Numerical test sources now live under `cuPHY/test/ml_bfw`, and all retained
verification scripts live under `cuPHY/test/ml_bfw/scripts`. Production CMake
builds the runtime independently of these harnesses. The test CMake builds
parity and latency executables from the delivered model sources, with benchmark
core-only instrumentation isolated from the production runtime. The persisting
L2 policy is now disabled by default through `ACAR_ML_BFW_L2_PERSIST`; explicit
opt-in remains available for A/B testing and qualified deployments. The source
fallback also defaults to disabled. Existing build directories must explicitly
set `-DACAR_ML_BFW_L2_PERSIST=OFF` and rebuild to replace a cached `ON` setting.

The historical comparisons below retain their original snapshot scope. Fresh
merge verification results are separate artifacts; the merge does not make the
historical measurements a result for the newly built runtime.

## 1. Version comparison

`UxR` denotes UE slots × rank/block width of a canvas. N4/N8/N16 are Body
configurations with 4/8/16 UE slots and 2 tokens per UE; they do not denote
rank or the number of canvases. For mixed-rank workloads, each UE's actual
rank may be smaller than the block width.

| Area | v3.6 | v3.6.1 | v3.6.2 |
| --- | --- | --- | --- |
| Default canvas graphs, with rank-4 and 32-stream build capacity | **2:** `16x2`, `8x4` | **4:** `8x2`, `16x2`, `4x4`, `8x4` | Same four canvases as v3.6.1 |
| Two standard full-point fused graphs | `8x2`, `16x2` | Unchanged | Unchanged |
| Canvas selection | Widest canvas for each block width | Smallest canvas that fits the UE group, considering block width and the 16/32-stream bucket | Same selection as v3.6.1 |
| Body partial-fill | Fallback attention and mean pooling | Runtime-masked fused attention and mu head enabled for **N4/N8/N16**, subject to dispatch conditions | Retained; adds raw S/T mask fusion on supported paths |
| Physics/AUX fusion | Fused Physics and direct AUX-to-Body feature writes already present | Retained, with execution-path optimizations | Further optimizes D4/mixed Physics and mixed AUX; fixes packed-sample offsets |
| Masked split | Restricts splitting to the default point's pool; guards follower instances | Some cases lack allocated masked follower Body instances | Allocates masked followers and checks them before enqueueing |

**Build conditions:** the two/four-canvas counts assume capacities of
`MAX_STREAMS=32`, `MAX_UES=16`, and `MAX_RANK=4`. For builds capped at rank 2,
v3.6 has the `16x2` canvas; v3.6.1/v3.6.2 have `8x2` and `16x2`.
The two standard fused graphs are not a hard limit: the model's configured
point and `pGraphPoints` can request additional graphs. The number of graphs
also does not represent the total number of topologies supported by the
runtime. [S1–S3]

## 2. v3.6 — baseline

- Captures the two widest canvases, `16x2` and `8x4`, in the full-rank
  configuration, alongside full-point fused graphs `8x2` and `16x2` when
  supported by the registry.
- For Body partial-fill, disables the corresponding fused attention/mu flags
  and uses `k_mqa_attention` and `k_masked_meanpool`. The baseline can still
  process topologies that do not fill the canvas. [S1, S4]
- Already includes `pg::phys_fused`, `pg::phys_fused_mixed`, and an AUX path
  that writes S/T features directly into the Body buffer. Physics/AUX fusion
  therefore predates v3.6.2. [S6]

## 3. v3.6.1 — expanded canvases and masked fused Body

### Canvases and routing

- Expands the canvas graph set from two to four: **`8x2`, `16x2`, `4x4`,
  `8x4`**. The added canvases, `8x2` and `4x4`, use the 16-stream bucket.
- Captures canvases from the topology registry. The runtime selects the
  smallest canvas that accommodates the required UE count and block width,
  so smaller groups no longer always collapse onto a 32-stream canvas.
  The standard full-point fused graphs `8x2` and `16x2` are retained. [S2, S3]

### Runtime-masked fused Body N4/N8/N16

- Adds runtime active-token counts, including counts that differ between
  samples, to fused tensor-core attention and the fused mu head. Attention
  considers only valid keys and zeros padding; the mu head averages over
  active tokens.
- Extends this path to **N4, N8, and N16**, with `TIN_MASK_FUSED` defaulting
  to **1**. Setting `TIN_MASK_FUSED=0` restores the partial-fill fallback path.
- Selects fused partial-fill only when the batch and current flags permit
  tensor-core attention (`useTC`). Otherwise, the fallback remains in use.
  The head-fold megakernel remains disabled for partial-fill. [S5]

Masked partial-fill first covered N16, then became the default and expanded
to N4/N8. These changes concern execution paths; the two standard fused graphs
should not be interpreted as a limit of two fused kernels across the runtime.

### Other execution-path optimizations

- Adds `ML_BFW_L2_PERSIST`, enabled by default, to retain channel data in
  persisting L2. It can be disabled at build time with
  `-DML_BFW_L2_PERSIST=OFF`. This historical snapshot uses the original option
  name; the current name and capture-only policy are documented under v3.6.3.
- Skips inactive-entry sanitization/masking when the binding has been
  compacted to contain only active entries. Avoids S/T zero-padding when
  the Body reads `auxFeats` directly and does not use those padded rows. [S13]

## 4. v3.6.2 — Physics/AUX optimizations and masked split safety

In this section, “mixed” refers to the kernel path that uses per-sample
offsets. This path also serves some partial/collapsed cases and uniform
rank-3 workloads, in addition to groups whose UEs have different ranks.

### Physics

- **D4 uniform fused Physics:** increases from one to **two samples/CTA**
  for `4x4` and `8x4`. Rank 1 retains the one-sample/CTA path; this change
  does not apply to every rank.
- **Mixed Physics:** uses two samples/CTA. On `4x4`/`8x4` canvases, assigns
  decode work by rank 1/2/3/4 to reduce branching within a warp.
- **Packed-sample offset fix:** decode reads the offset table for the sample
  being decoded (`ss`), rather than the solver group (`s`). This is necessary
  when two samples sharing a CTA have different layouts/ranks. The final
  sample of an odd-sized batch is handled as well.
- These mixed/D4 paths retain scalar FP32; the D2 TF32 path is not extended
  to mixed/D4. [S7]

### AUX

- Mixed AUX uses **four warps/CTA at K32**, down from eight. K16 retains eight.
- On mixed `4x4`/`8x4` canvases, assigns solve work by each UE's actual rank.
- For **mixed `8x4` (K32, N8), actual rank ≥ 3**, uses a direct Cholesky
  right solve to obtain `UW` from `UW × E = U`, instead of materializing
  `E⁻¹` and multiplying. Uniform kernels that do not use mixed-offset
  dispatch, the `4x4` canvas, and actual ranks ≤ 2 retain the previous
  inverse path. This changes the FP32 arithmetic order, not the precision. [S8]

### Body: raw S/T mask fusion

- Fuses zeroing of dead raw S/T rows and columns into the output projection
  epilogue on supported tensor-core paths. Rank descriptors identify each
  UE's live region; absent UEs are zeroed.
- Skips the separate mask kernel only when the projection has actually fused
  the mask with the matching descriptor/stride. Other paths retain the
  separate mask as a fallback.
- **Split N4 retains the separate mask**; the code records a P95 regression
  when fusion is used in that case.
- Adds `__syncwarp()` after the WMMA store, before the epilogue reads results
  across lanes. This raw S/T mask fusion is separate from the masked
  attention/mu head enabled in v3.6.1. [S9]

### Fix: make masked split safe

In v3.6.1, follower Body instances were created only for the default point's
variant. If the default point filled the canvas, its followers belonged to
the full/fused pool. However, a region formed by collapsing multiple
topologies could select the **masked pool** of the same default point,
whose masked followers had not been allocated. Based on the source flow,
this could lead to using a null Body handle during split execution.

v3.6.2 fixes this in two steps:

1. Allocates **masked follower Body instances** during split initialization,
   even when the default point normally uses the full variant.
2. Checks every active follower before enqueueing any subset. If a Body
   instance is missing, returns `ModelStatus::kUnsupported`.

The fix accompanies the mixed Physics/AUX optimizations. The split planner and
split thresholds already existed and are unchanged by this fix. [S10]

This is a fix relative to **v3.6.1**. The v3.6 snapshot already had a different
safeguard: it restricted splitting to the default point's pool and checked
followers before use. The same defect should therefore not be attributed to
both earlier versions. [S14]

### Tools and regression coverage

- Adds raw S/T mask tests covering NaNs in absent UEs, guard buffers,
  N4/N8/N16, and rank descriptor changes across graph replays.
- Adds a mixed Physics test for samples with different layouts packed into
  the same CTA.
- Adds four masked split CTests for `8x2`, `16x2`, `4x4`, and `8x4`. The K32
  cases use 813 samples in total to exercise an odd final subset.
- Adds `test_masked_split.py`, comparing graph/eager outputs for full,
  partial, mixed, and reverse workloads across batch/capacity combinations,
  including partially used capacity.
- Adds canvas benchmarking, a generalized latency campaign, per-phase
  profiling, rZF/MLBF comparisons, in-process MI parity, and report
  renderers. [S11, S12]

The changes between v3.6.1 and v3.6.2 cover:

| Area | Changes |
| --- | --- |
| D4 reconstruction | Optimizes D4 Physics for `4x4` and `8x4` |
| Mixed-layout execution | Optimizes mixed Physics/AUX, fuses raw S/T masking, and fixes offsets, masked followers, and warp synchronization |
| Validation tooling | Adds latency/profiling/MI tools and the masked split regression script |

## 5. Verification scope

- Source code, dispatch paths, registered tests, and commit history were
  compared. **No build or GPU test/benchmark was rerun while preparing this
  changelog.** “Adds tests” above describes coverage present in the source,
  not newly obtained test results.
- The weights file `ml_bfw_weights_conv_h_p4.bin` is identical across all
  three snapshots. SHA-256:
  `f90d38dea27956668d209132eb9811c7ebac38ac39de995e24db1f7a043bc99c`.
- No percentage speedup is attributed to a release without confirming
  comparable binaries, GPU, workload, and measurement conditions.
- The Body canvas decoupling/N2 reports under `reports/` describe an
  experimental branch that differs from the current source. The reviewed
  v3.6.2 snapshot has `kBodyPoints = {4, 8, 16}` and no
  `TIN_BODY_CANVAS_DECOUPLE` in the implementation. Those experimental
  results are not included in this release's changelog.

## 6. Source evidence

Line references correspond to the snapshots listed at the beginning of this document;
function names help locate the relevant code as the source continues to change.

| ID | Source and inspection points |
| --- | --- |
| S1 | v3.6 `ml_based_bfw_module.cpp`: `captureGraphs`, lines 891–899; `canvasBlocks`, lines 1013–1018 |
| S2 | v3.6.1 `ml_based_bfw_module.cpp`: canvases from the registry, lines 647–660; smallest-graph selection, lines 746–757 |
| S3 | v3.6.1 `ml_bfw_model_impl.cu`: registry by width/bucket, lines 1042–1051; `canvasFor`, lines 3430–3437. Full-rank conditions: v3.6.2 `cuphy/CMakeLists.txt`, lines 502–510 |
| S4 | v3.6 `m3_body_pipeline.h`: `set_active`, lines 377–383 |
| S5 | v3.6.1 `m3_body_pipeline.h`: `TIN_MASK_FUSED`, `select_partial_path`, lines 355–406; runtime mu head, lines 1407–1417. `ml_bfw_body.cu`: path selection per launch, lines 291–304; N4/N8/N16, lines 385–388 |
| S6 | v3.6 `ml_bfw_model_impl.cu`: AUX→Body, lines 3133–3136; fused Physics, lines 3233–3238 |
| S7 | v3.6.2 `pg_phys.cu`: rank decode and sample offsets, lines 1122–1156; D4 SPB=2, lines 2160–2180; mixed SPB=2, lines 2459–2484 |
| S8 | v3.6.2 `pg_aux.cu`: rank mapping, lines 302–332; warp count, lines 677–690. `wmmse_aux.h`: direct right solve, lines 107–133; applicability conditions, lines 535–543 |
| S9 | v3.6.2 `m1_transformer.h`: mask helpers, lines 377–394; synchronization, lines 485–487. `m3_body_pipeline.h`: `masked_raw_projection`, lines 1372–1420. `ml_bfw_body.cu`: fallback mask, lines 317–329 |
| S10 | v3.6.2 `ml_bfw_model_impl.cu`: masked follower allocation, lines 1457–1467; preflight, lines 2925–2935; split N4 retains a separate mask, lines 3057–3068 |
| S11 | v3.6.2 `ml_bfw/CMakeLists.txt`: raw mask test, lines 331–336; mixed Physics test, lines 429–433; four masked split tests, lines 519–538. `test_masked_split.py`: workload, batch/capacity, graph/eager comparison, lines 26–59 |
| S12 | v3.6.2 `scripts`: `benchmark_canvas_latency.py`, `generalized_latency_campaign.py`, `profile_canvas_phases.py`, `profile_rzf_vs_mlbf.py`, `mi_parity_inprocess.py` and the `render_*` scripts |
| S13 | v3.6.1 `ml_bfw/CMakeLists.txt`: L2 persist, lines 144–150. `ml_bfw_model_impl.cu`: skip inactive work, lines 2487–2546; skip S/T zero-pad, lines 3184–3193 |
| S14 | v3.6 `ml_bfw_model_impl.cu`: split limits by pool, lines 2839–2846; follower guard, lines 2867–2872 |

## 2026-10-17 — Repository cleanup

- Stop tracking 55 optional research, checkpoint-import, profiling and extended
  numerical validation files under `cuPHY/test/ml_bfw`, retaining existing
  copies on disk as local tools. A clean checkout no longer includes them.
- Keep the production runtime/model sources, embedded weight blob, build-time
  weight wrapper template and deployment configuration. This cleanup does not
  change their executable behavior or the weight payload.
- Retain 16 CTest entries for configuration, loading, runtime/module contracts,
  BFW API integration, uniform/mixed routing, rank recovery and kernel
  compilation. Test registration no longer depends on the local tools.
- Replace the runtime README with the current architecture, build, deployment
  and retained-test instructions. References above to removed tools and their
  test registrations describe historical snapshots, not the current shipped
  file set. No new numerical or latency result is claimed by this cleanup.

## v3.6.3: Kernel fusion and sample scheduling (2026-11-02)

This version adds kernel fusion and sample-scheduling optimizations relative to
the v3.6.2 integration baseline. It also renames tuning identifiers and updates
license headers. These are changes within the MLBF model runtime. The public model/runtime
ABI, embedded weights, YAML, BFC routing and legacy rZF module are unchanged.

### Fewer kernel boundaries

| Area | Change |
| --- | --- |
| Body | Adds a per-sample kernel that combines feature assembly, local encoding, FiLM, attention/FFN, output heads, mu prediction and dead-lane masking on supported paths. AUX remains outside this kernel. |
| Channel embedding | Combines the channel embedding with stage-invariant feature assembly when the fused Body can consume those features. |
| Input preparation | Combines SRS gathering/conversion, SNR/active-entry preparation, sanitization, Gram calculation and Frobenius normalization. Also produces the optional FP16 channel copy. |
| Final Physics/output | Combines the final mixed-offset Physics solve with inactive/dead-column handling, normalization, beta scaling and BFP9 packing. Retains the native FP32 weight output and skips the separate output-adaptation launch on this path. |

The implementations are in `m1_transformer.h`/`body_all_helpers.inc`,
`m3_transformer.h`, `ml_bfw_input_fusion.cuh`, and `pg_phys_pack_impl.cuh`.
Shared packing descriptors and helpers move into `ml_bfw_pack_layout.cuh`
and `ml_bfw_pack_internal.cuh` so the standalone and fused output paths can
use the same descriptor layout.

### Dispatch limits and overrides

- The new default fusion requests retain hardware checks for compute capability
  12.0 with 82 SMs. Other hardware continues through the existing kernel paths.
- The initial fused paths target the masked canvases `8x2`, `16x2`, `4x4` and
  `8x4`, at configured capacities 137, 411 and 822. Subsequent changes extend
  Body and input fusion to supported baseline-capacity paths at 136, 408 and
  812. Body fusion also checks the selected numerical kernel signature and
  feature/tuning flags. An enable request alone does not force fusion.
- At capacities 137, 411 and 822, fused input and final packing require one
  masked, collapsed, full-capacity region starting at the window origin.
  Final packing also requires mixed offsets. Baseline-capacity input fusion
  retains the original uniform or masked binding; final Physics and BFP9 packing
  remain separate at 136, 408 and 812. Regions may contain inactive entries;
  fixed-capacity graph replay uses descriptor flags to identify them. Input
  fusion additionally requires the reference WMMA Gram dispatch. Cases outside
  these conditions retain separate launches.
- `ML_LOCAL_BODY_MEGA_ALL`, `ML_BFW_HEMB_INV`, `ML_BFW_INPUT_FUSE` and
  `ML_BFW_PHYS_PACK_FUSED` request their respective fusions by default. Set a
  flag to `0` before runtime creation to disable it. Only an absent value or
  the exact string `1` requests fusion; graph replay does not reread the flags.
- Body/rZF tuning environment variables renamed in this change use the `ML_`
  prefix, for example `TIN_MASK_FUSED` becomes `ML_MASK_FUSED`, and
  `TIN_RZF_NARROW` becomes `ML_RZF_NARROW`. Existing tuning scripts must use
  the new names. Historical entries above retain the names used by their snapshots.

### Sample scheduling

The initial fusion snapshot adds the following capture-time sample partitions
for masked canvases on the same hardware. In the current branch, extra canvas
partitions require explicit overrides; the baseline bucket/SM planner remains
the default. The table gives sample counts per subset, not UE counts or new
model capacities.

| Canvas | Capacity 137 | Capacity 411 | Capacity 822 |
| --- | --- | --- | --- |
| `8x2` | Existing schedule | Existing `247+164` | Existing `256+283+283` |
| `16x2` | No extra split | `205+206`, stagger after rZF | `256+283+283`, stagger after Gram |
| `4x4` | No extra split | No extra split | `256+283+283`, stagger after Gram |
| `8x4` | No extra split | `247+164`, stagger after Gram | `330+492`, stagger after Gram |

The new schedules pin arithmetic-dispatch decisions to the reference extent
while bounding each launch to its subset. This prevents a shorter subset from
implicitly selecting different Gram, rZF, Body or Physics arithmetic. Follower
Body buffers, streams and events are prepared before capture; per-subset FP16
channel-ready events protect independent ranges. The existing default-point
split schedule is retained.

The initial snapshot selected an extra map when all four
`ML_BFW_SAMPLE_SPLIT_*` variables (`PLAN`, `CANVAS`, `STAGGER`, `MAP`) were absent.
Subsequent updates remove that implicit map. With no overrides, the current
branch preserves baseline partitions and stagger events. Explicit settings
request extra partitions; malformed maps fail configuration. Setting
`ML_BFW_SAMPLE_SPLIT_PLAN=off` with the map unset retains baseline scheduling.
See [fusion defaults](fusion-defaults.md) for baseline partition counts and the
override syntax.

### Integration follow-ups

- Renames the public L2 option to `ACAR_ML_BFW_L2_PERSIST`, now disabled by
  default. Opt-in cache hints use the caller's existing context reservation, capped by
  the channel size and device window limit; MLBF does not resize the shared
  reservation. Set `-DACAR_ML_BFW_L2_PERSIST=OFF` to disable those hints. Stream
  access-policy updates occur only during initialization-time graph capture;
  eager per-slot execution leaves the caller's stream attributes unchanged.
- Guards fused embedding instantiation by its compile-time layout requirements,
  retaining the unfused embedding for rank-1-only builds.

### Supporting fixes and verification scope

- Adds warp synchronization before the internal rZF Cholesky diagonal owner
  overwrites shared data that other lanes read.
- Uses an explicit descriptor-local PRG index for packing, including beam IDs,
  rather than deriving ownership from the kernel block index. This allows
  packing inside paired Physics CTAs and split subsets.
- Initializes the complete native FP32 weight buffer once so buffer queries
  expose initialized storage even when mixed K16/K32 regions leave a tail unused.
- Adds CPU fusion-policy coverage for default partitions, explicit overrides,
  invalid maps and hardware/route guards. Updates the Physics compile target
  for shared packing dependencies and matching model-capacity definitions.
- This entry records source changes only. No GPU parity, kernel-count or latency
  measurement was run while preparing it. Kernel count depends on dispatch and
  sample partitioning; a fixed count or speedup is not claimed for all workloads.

## 2026-11-08 — Rank-2 K16 reconstruction precision

- Rank-2 K=16 Physics reconstruction (`V = H^H * inner`) now splits `inner`
  into two TF32 terms (2xTF32) instead of rounding it once. This applies to one
  sample per CTA and to two samples per CTA; the second case previously used the
  block-scaled FP16 reconstruction. H is FP16-origin and already exact in TF32.
- Why: TF32/FP16 rounding of `inner` (~2^-11) is amplified 14-19x by the
  stage-1 WMMSE chain at 25 dB and was the dominant source of rank-2 final-V
  parity error against the PyTorch m3 reference.
- Measured (L2 parity campaign, PyTorch reference with FP32 reconstruction):
  8x2 SNR 25 final V 6.3-6.5% -> 1.0-1.1% for 1, 3 and 6 cells. K16 rank-2
  failures at the 1% bar drop from 39 to 18 of 144 cases; the MI delta stays
  within +/-0.015%.
- Latency (`ml_bfw_solve_bench` A/B): 0% at B136; +2.5-3% for 8x2 and
  +3-5.5% for 2x2/4x2 at B264-B812. K=32 is unchanged (single TF32).

## 2026-11-08 — Rank-2 K32 reconstruction precision

- Extends the 2xTF32 reconstruction above to K=32 on its TF32 path (batch below
  256). K=32 at batch >= 256 still uses the block-scaled FP16 reconstruction;
  rerouting it to TF32 would cost +8-10%.
- Why: against a PyTorch reference with FP32 reconstruction, single TF32 cost
  K32 rank-2 0.17-0.35% MI at SNR 25 and gave 7.4-9.2% final-V parity error.
- Measured at 1 cell (B136): MI delta within +/-0.02% for 9x2-16x2; SNR 25
  final V 0.8-3.7%; K32 rank-2 cases failing the 1% bar drop from 31 to 25 of
  48. A residual of ~2% at SNR 15 is not from TF32 and remains.
- Latency (`ml_bfw_solve_bench` A/B): K=32 +1.1% at B136 and +3.1-3.6% at
  B200-B255; unchanged at batch >= 256 and for K=16.

## 2026-11-08 — Rank-2 K32 large-batch reconstruction: 2xFP16

- The FP16 tensor-core reconstruction used for K=32 at two samples per CTA
  (batch >= 256) now splits the block-scaled `inner` operand into hi and lo FP16
  planes and accumulates both products in FP32 (eight FP16 MMAs per k-tile
  instead of four). H is FP16-origin and exact.
- Why: single FP16 rounding of `inner` cost 11x2..16x2 at 3/6 cells 0.24-0.44%
  MI at 25 dB against the PyTorch reference, and it was the only remaining MI
  gap after the 2xTF32 change for batch < 256.
- Shared memory is unchanged: the hi/lo planes are unpadded (ldm = K) so all
  four fit the dead inner-matrix scratch, and both warps' Hr|Hi planes move
  into the dead Cholesky scratch. A first attempt with a separate 10 KB buffer
  dropped residency from 3 to 2 CTA/SM and cost +21% at B408.
- Measured (3/6 cells): MI delta within +/-0.05% (was -0.44%), 9x2 SNR 25
  final V 7.1% -> 0.9%, 16x2 14.5% -> 11.5% (the remainder is the FP16 rZF
  Zs store). Latency (`ml_bfw_solve_bench` A/B): +2.2-2.5% at B264-B408,
  +1.6-1.8% at B812 for K=32 rank 2; K=16, rank 4 and B136 unchanged.

## 2026-11-08 — Optional FP32 rZF solve scratch for K32 large batch

- New compile-time switch `ML_BFW_RZF_ZS_FP16` in `rzf_chol.h` (default `1`,
  unchanged behaviour). `0` keeps the rZF solve scratch Zs in FP32 on the
  K32 STAGE=false path (batch >= 256); the triangular Lc packing is unchanged.
- Why: the m3 stage-1 WMMSE chain amplifies an rZF-output perturbation 40-50x
  at K32 (about 1x at K16). The FP16 Zs store gives rzf.V 0.22% instead of
  0.022%, which is the remaining 9-12% final-V parity error for 16x2 and 8x4
  at 3/6 cells and SNR 20-25.
- Measured with `0` (L2 gate, 20 topologies with K > 16, 360 cases): failing
  cases 225 -> 182, worst final V 11.8% -> 3.8%; 16x2 c3 median 7.1% -> 2.3%,
  8x4 c6 max 11.8% -> 3.8%; 1-cell cases bit-identical.
- Cost with `0`: the larger scratch drops one CTA/SM. Integration latency
  +5.5% at B408 and +2.5% at B812 for K=32 (model-only +3.6% / +1.0%); K=16
  and B136 unchanged. Kept opt-in for that reason.

## 2026-11-09 — Regression tests for the v3.6.4 parity fixes

- `ml_bfw_numerics_tests` checks each fix against an independent reference:
  the softmax row max for every butterfly width with high, partially masked and
  fully masked rows (host max, bounded shifted exp); the SPD projection for
  ranks 1-4 with eigenvalues around the 1e-4 floor (FP64 eigen-clamp); the
  2xTF32 and 2xFP16 reconstruction arithmetic (FP64 GEMM, and the split must
  beat the single-pass operand by at least 10x); rank-2 K16/K32 Physics at
  batch 255/256 against the FP32 scalar reconstruction (<= 5e-6; measured ~2e-7
  with the split, ~2.5e-4 without); and K32 rZF at batch 136/256/408 (FP64 rZF).
- `ml_bfw_numerics_rzf_fp32_scratch_tests` rebuilds rZF with
  `ML_BFW_RZF_ZS_FP16=0` and requires FP32 accuracy (<= 1e-5) at batch >= 256,
  where the default FP16 scratch measures ~4.5e-4.
- `ml_bfw_weight_set_tests` toggles `ACAR_ML_BFW_ALPHA_FAIRNESS` OFF->ON->OFF in
  one build tree and checks the blob and the rZF regularizer as a pair, and that
  an explicit `ML_BFW_MODEL_WEIGHT_FILE` survives the toggles. The selection
  moved into `ml_bfw_weight_set.cmake` for this, and the regularizer is now a
  target-scoped generator expression (`ML_BFW_RZF_DEFINITIONS`) instead of a
  configure-time branch.
- The reconstruction split helpers moved from `pg_phys.cu` into
  `recon_split.cuh` so they can be tested directly; the Physics output is
  unchanged (same relative L2 to the scalar route before and after the move).
- Style: `softmax_pair_rowmax` uses the typed `__half2` warp shuffle instead of
  reinterpreting the value as `unsigned`; `recon_inner_tf32` braces both
  branches; the unused rZF Frobenius reduction in alpha mode is
  `[[maybe_unused]]` instead of a `(void)` cast (the call is kept for its
  barrier sequence).

## 2026-11-10 — Alpha-fairness weights are the only embedded set

- `ACAR_ML_BFW_ALPHA_FAIRNESS` is removed. The runtime always embeds
  `weights/ml_bfw_weights_conv_h_p4_alpha.bin` (the conv_h_p4 checkpoint
  fine-tuned with an alpha-fair per-UE rate loss, alpha = 0.1) and compiles rZF
  with its regularizer, `ML_BFW_RZF_LAMBDA_C=0.3f` (lam = 0.3 * K). The original
  `ml_bfw_weights_conv_h_p4.bin` is deleted.
- Existing build trees reconfigure onto the new pair: a cached path to the
  deleted blob moves to the alpha blob, and a leftover
  `ACAR_ML_BFW_ALPHA_FAIRNESS` entry is dropped with a warning. An explicit
  `ML_BFW_MODEL_WEIGHT_FILE` is still kept.
- `ml_bfw_weight_set_tests` now checks the default pair, both migrations and the
  explicit-path override instead of the option toggles.
- Expected outputs change with the weights: test vectors whose reference
  coefficients came from the original m3 weights (for example the ML TV9890
  generated by LLS `m3_v362_da07`) must be regenerated with the alpha-fairness
  reference (`m3_alpha_v364_766b`).

## 2026-12-01 — Per-UE SNR rescale of the model input; selectable rZF regularizer

- `ACAR_ML_BFW_INPUT_SNR_SCALE` (default `ON`) defines
  `ML_BFW_INPUT_SNR_SCALE` for the runtime. `scaleChannelToSnrKernel` rescales
  each UE's gathered SRS channel columns, per PRG, to a mean per-element power
  of `10^(snr_db/10)` before rZF, WMMSE aux and the model. `snr_db` is the
  model's saturated SNR: the reported `ue_snr_db` clamped to
  [`ML_BFW_SNR_MIN_DB`, `ML_BFW_SNR_MAX_DB`] (-10 to 40 dB) by the input
  adaptation, so an out-of-range report rescales to the nearest bound. A UE
  with an all-zero estimate is left unchanged.
- Motivation: the checkpoint was trained with noise variance 1 and channel
  power equal to the SNR, while the SRS estimate is not noise-normalized.
- The rescale bypasses the fused input kernel. `-DACAR_ML_BFW_INPUT_SNR_SCALE=OFF`
  restores the previous unscaled input.
- `ACAR_ML_BFW_RZF_LAMBDA_C` (default `0.3f`, the previous fixed
  `lam = 0.3 * K`) selects the initial rZF regularizer; an empty value selects
  the adaptive v3.6.2 form. It defines `ML_BFW_RZF_LAMBDA_C` for the runtime
  and for the tests that recompute rZF. Configuration rejects a value that is
  not a strictly positive float literal, and rejects the adaptive form with the
  rescale on, where it rounds away against the FP32 Gram diagonal.
- Test vectors whose reference coefficients were generated without the
  rescale must be regenerated with it. `ml.bf.m3.generate` now applies the
  rescale and the bundle's regularizer by default, takes
  `--no-input-snr-scale` and `--rzf-lambda-c`, and records both settings in
  `generation.json`.
- The rescale reads the UE of each column from the binder's `offsets` prefix.
- Tests: `ml_bfw_input_snr_scale_tests` (kernel), a separate
  `ml_bfw_input_snr_saturation_tests` (host clamp) and
  `ml_bfw_input_snr_scale_runtime_tests` (stream run, graph replay and partial
  replay through the runtime).
