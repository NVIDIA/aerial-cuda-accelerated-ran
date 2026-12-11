# In-tree ML ChEst model: attention-only key-masked plan model

`model/ml_chest_model.cu` (runtime library `libml_chest_runtime.so`) implements the one-symbol `IModel`
contract with the attention-only key-masked model: an mx2c chain whose window attentions take an
allocation key mask ("mx2c": the second mixed-precision deployment split of the model's 12 stages, variant c -- FP8 Q-ops except the FP16 ones of the
enc0 swin (K1), the K7 cg path (fp16 PS1 boundary), the K8 PS projection, the K9 cg path (fp16 PS2 boundary) and the K10 FFN), with FP8 QAT weights (`model/weights/qat_bucket` = model F10, the CDM-fix
fine-tune of model T that needs the wrapper's type-aware padding, params sha256 `b85069f08eb2bc74a3fc1664bc1c78b9ddd7c62026b3820a2386727e6080c062`, see `PROVENANCE.md` there). `README.md` in this directory describes the
contract, the native windows and the wrapper; this file covers the vendored chain, the supported GPUs,
the capacity limits, how to build and how the model was verified.

## The vendored chain

Kernel functions: exactly four, `g12_kernel`, `g2_kernel`, `k78_kernel`, `g4_kernel`; their template instances are
the plan grids' geometries / params modes / work-list modes (G2's one-cluster-per-sample split mode at F 1664 is the instance
`g2_kernel<g2split::SplitMode, ..>`; G4's modes are `kG4Item / kG4Multi / kG4Whole / kG4WholeHalf / kG4Wide`). Every chain is
four launches, at every plan, B and mode. The families' entry points are in `model/ml_chest_model_{g12,g2,k78,g4}.cu`, included
by `ml_chest_model.cu` (one CUDA module; `ACAR_ML_CHEST_SPLIT_UNITS=ON` compiles them as units of their own for development, at a
latency cost of separate modules).

`model/third_party/chain/plan_chain.h` is the chain: four PDL-chained launches per plan,
`G12 -> G2 -> K78 -> G4`, one launch path per plan grid
`F = 192 / 384 / 768 / 1664` (`k = F / 64 = 3 / 6 / 12 / 26`; the k 3 grid replaced the former F 256 / k 4 one: G12 two-piece /
whole-sample units, G2 one to four samples per CTA, K78 hot / multi-wave groups, G4 work-list items 6 / 3 / 2 / 1), batch-size-free:

* every launch takes the plan context `mlc::PlanCtx {km, flags, g4desc, g4grid}` by value
  (`model/third_party/chain/chain_common.cuh`); each `mlchest_plan::Chain` owns its plan contexts and
  G4 work-list buffers, so several model instances (cells) can share a process and a library file;
* inactive entries (entry flags, active entries are the prefix) are skipped by every launch; inactive K78 CTAs
  still wait for G2 (`griddepcontrol.wait`) before exiting, because G4 reads the planner's work list before its own
  wait and relies on K78 completing after G2 (an all-inactive K78 grid otherwise let G4 run the previous launch's list);
* G4 runs a device-built work list of (entry, window-start segment) items, made in every launch by a planner
  warp of G2's CTA 0 that runs alongside that CTA's sample (no extra CTA, so a batch of up to one CTA per SM
  stays one wave).
* a batch above one wave of CTAs runs, at every plan grid, as ONE multi-wave chain of the same four launches in the
  throughput geometry (G12 whole samples per unit, G2 whole samples per CTA, K78 groups packed to one wave of clusters,
  G4 whole-entry / pair items; at F 1664 half-entry items with the last round's halves); "Multi-wave chain" below.

The vendored sources are compiled for exactly one configuration (key mask, replicate Swin pad, padded plan
I/O, per-instance plan context, device G4 work list, hybrid-sqrt clamp mode); there are no compile
switches for other variants and no environment overrides of the launch policies. Development hooks:
`ML_CHEST_PARAMS=<dir>` loads the weights from a directory instead of the embedded copy (a pack of the shipped model's clamp
recipe only: smooth enc0 guards, smooth PS1 / PS2 encodes and skip_norm1, hybrid-sqrt G4; any other recipe fails `mlbasedLoad`
with `MLBASED_STATUS_MODEL_DATA_ERROR`), and
`ML_CHEST_SM_LIMIT=<n>` (tests) plans the launch geometry for `min(n, the context's SMs)` SMs ("Execution resources" below).

### Source layout (tensor dataflow)

```
model/third_party/core/       vendored core library (namespace mlbased_core) + ML ChEst extensions:
  ptx_ops.hpp                 the PTX wrappers (PDL, mbarriers, 1D TMA / cp.async / DSMEM copies, cluster, named barriers,
                              coherent loads, setmaxnreg; approximate MUFU forms, e4m3 conversions, MMA / ldmatrix)
  dataflow.hpp                what the upstream classes cannot express (the reason is in the header, per class):
                              SmemArena / SmemRegion layouts (> 48 KB, overlapping phases), SmemObject, MBarrierSet
                              (expect_tx, cluster addresses), SharedParamBuffer (one TMA copy), async copies (global -> smem
                              TMA / cp.async of structs and rows, smem -> peer smem)
  staging_buffer.h            upstream StagingBuffer (host -> device parameter blocks)
model/third_party/chain/
  plan_chain.h                chain orchestration (plans, one-wave / multi-wave geometry, PDL order)
  chain_common.cuh            work / extent seam (SampleExtent, UniformWork / TableWork, TilePool), plan context, launch
                              configuration, execution resources, arch switches, probes (off by default)
  chain_blocks.cuh            block library of every kernel: spec numerics (skip-norm / ABI encode clamps, GELU / GEGLU,
                              e4m3 / fp16 quantisers, fragment steps), FP16 window fragments, skip-fusion element helpers
  blocks/                     the layer blocks of one kernel family each:
    k78.cuh                   K78 register tensors (K7 HMMA tap weights / f32 accumulators, s2d input rows, U1 residual,
                              tap-triple sums, PS2 encode): the lane mapping, so the layer reads as model math
    g12.cuh                   enc0 swin window, embed stages, K2 FP8 engine, G1 / K2 / G12 smem layouts and geometry
    g2.cuh                    FP8 core, weight stream, K3 / K6 swin, K4 bottleneck, K5 skip, G2 layouts / context
    g4.cuh                    dec2 swin window (tiles as HTensorA), K9 conv-GEGLU up, K11 head, G4 parameters / layout
  chain_params.h              host parameter packing (ParamBuffers through the core tile loaders)
  common/                     host I/O, entry activity, harness, varh geometry
  kernels/                    one header per chain kernel (configuration, parameters, smem layout, layer with its stages
    k78.cuh g4.cuh g12.cuh    as methods, __global__, host launch, public API; G12 geometry policy in chain_params.h)
    g2.cuh
```

A kernel header declares its configuration (compile-time extent K, warps), its parameters (ParamBuffer weights, F32
ParamBuffer constants, fp16 ParamBuffer fragments), its shared-memory layout as `SmemRegion`s built with `SmemAfter` /
`SmemMaxEnd` (overlapping regions = phases that reuse bytes) and a layer struct whose `forward()` calls the stages in
dataflow order; every address is formed inside a view class: global activations through `TensorView`s with the upstream
out-of-bounds policies (`InputTensorOOB` Clamp = the sample-edge replicate, `OutputTensorOOB` Mask = rows past the
sample), windowed to the sample (`window`), smem rows through `RowMappedView` (row maps / swizzle), weights through
`ParamView` / `ParamSharedView` (`load_from_lane`), per-warp register tiles as `HTensorA`, plus `MBarrierSet`.  The `__global__` function builds the layer object and calls it.  Thread / block ids are read in the
`__global__` and passed in (an inlined block reading them loses the launch-bound value ranges: +1300 instructions in K78).
Ragged batches plug in at `chain_common.cuh`: a kernel instantiated with `TableWork` and `SampleExtent<0>` reads every
sample's k and row base from the work table (`rows_of`, `extent(e)`); the per-k uniform instances keep `UniformWork<K>`.
What is still uniform-only: the G1 / G12 window -> sample search and the K2 unit decomposition (one L1 per launch), the K78
multi-sample CTA packing, and G2's samples-per-CTA packing (ragged: one sample per CTA or equal-length groups).
Parameter blocks are uploaded with fixed device footprints (K78: a `StagingBuffer` of a 252.9 KiB block, the v3.3.2
layout): the in-chain latency depends on where the activation buffers allocated after them land (a 68 KB smaller K78 block
moved them and cost +1.2 us at F 384, B 40 with identical kernels).  Per-load branches and loops on the pre-wait path
cost in-chain: a PS1 / S1 branch inside the K78 load loops (+0.5 us at F 1664) and a `while` search of the G4 tap item
(+0.35 us at B 1: G4's pre-wait phase A is on the critical path when K78 finishes first) were replaced by a hoisted
branch and a closed form.

### Kernel source structure (layer style)

Every chain kernel follows the upstream core library's layer form of its standard samples (`samples/brilliant_sidewinder`,
`samples/crazy_cuckoo`, `samples/include`, `samples/common` and the `layers/include` headers they use):

| Kernel | Config (compile-time shapes) | Params (device block, ParamBuffers) | Layer | Roles / context |
|---|---|---|---|---|
| K78 (`kernels/k78.cuh`) | `K78Config` | `K78Params` | `K78Layer` | `WarpRoles` (named accessors) |
| G4 (`kernels/g4.cuh`) | `G4Config` | `G4Params` | `G4Layer` | `G4Roles`, `PdlSchedule` |
| G12 (G1 + K2 phases, `kernels/g12.cuh`) | `G12Config`, `k2phase::Cfg`, `g1phase::G1Layout` | `G1Dev`, `k2phase::Params` | `G12Layer` (blocks: `enc0::Window`, `k2phase::K2Block`) | `Enc0Roles` |
| G2 (`kernels/g2.cuh`) | `g2::Layout<MAXR, NSLOT>`, `g2split::SLay` | `G2Params` (whole), `G2sParams` (split) | `G2WholeLayer`, `G2SplitLayer` | `Ctx<L>` (whole), `SCtx` (split) |

`forward()` is a list of named steps, one per model op or pipeline phase (each method about 40 lines or less):

- `K78Layer`: `bind_rows`, `load_inputs`, `cg_reduce`, `exchange_reduce`, `cg_geglu_pw`, `cg_expand`, `window_pads`,
  `swin_block8` (an inactive entry waits for G2 and returns first).
- `G4Layer`: `bind_item`, `init_barriers`, `cg_reduce` (or `cg_reduce_split`), `cg_pw`, `cg_expand`, `dec2_swin`, `head`.
- `G1Layer`: `bind_work`, `load_x0`, `init_pipeline`, `embed_stages`, then `store_d_rows` (spare warps) or `window`.
- `G12Layer`: `bind_work`, `load_x0`, `init_pipeline`, `embed_stages`, `prefetch_k2_params`, `enc0_windows`, `k2_weights`, `k2`.
- `K2Layer`: `geometry`, `active_unit`, `s0_rows` / `s1_rows`, `prologue`, `stage_first_unit`, `run_units`.
- `G2WholeLayer`: `bind_samples`, `start_streams`, `produce` (producer warp), `load_ps1_encoder`, then the blocks
  `Enc2Swin` (enc_stages.2), `Bottleneck`, `Skip0` (dec skip 0), `Dec0Swin` (dec_stages.0).
- `G2SplitLayer`: `init_barriers`, `produce` / `entry_source` (producer warp), `Enc2Swin`, `send_s2`, `Bottleneck`,
  `send_ps0`, `Skip0`, `load_v6`, `Dec0Swin` (the vector blocks by `cp_async_v4` / `cp_async_v5`).
- The G2 blocks run one method per op: `Enc2Swin` = `load_s1`, `patch_merging`, `window_attention` (`to_qkv`), `to_out`,
  `ffn_net0`, `ffn_net2`; `Bottleneck` = `patch_merging`, `block_dense`, `pw_geglu`, `out_pw`, `patch_split`; `Skip0` =
  `block_dense`, `value_gate`, `post_conv`; `Dec0Swin` = `window_norm`, `to_qkv`, `window_attention`, `to_out`, `ffn_net0`,
  `ffn_net2`, `patch_split`.

Warp roles are named accessors computed where they are used (an eager role struct lengthened K78's pre-wait path), and
pipeline / sync steps sit behind named helpers (`gsync` / `csync`, `ring_qb` / `ring_skip`, `send_s2`, `k2_weights`).
Geometry, arenas and blocks that several steps use are locals of `forward()` passed to the steps, or copied into the
block (`G2` split `Bottleneck` holds `SCtx` by value): a layer member referenced across the steps kept the layer object in
local memory (K2: +2100 instructions), and a reference context let ptxas rematerialise ids from special registers (G2 split:
+26 S2R per instance).

The lane and fragment mapping lives in `blocks/<kernel>.cuh` as register-tensor helpers, so the layers read as model math:
`HTapWeights`, `TapAcc`, `S2dGroupRows`, `U1Residual` (K78); `Up4::load_s0`, `RowSlideA::load`,
`Dec2Swin::load_window` / `store_window` (G4); `embed::LaneTokenRow`, `g12::store_x1` /
`load_x1` (G12); `acc8_for_each`, `LaneCols4`, `PsCols`, `d2s_quad`, `StagingTile16`, `MtRows`, `tile_epilogue` (G2).

Host packing (`chain_params.h`) follows the crazy_cuckoo pattern: a blob splitter collects a kernel's tensors from the
params blob once (`k78_sources`, `g4_sources`, `g1_sources`, `k2_sources`, `g2_sources`), and the Params struct fills
each module's ParamBuffers with a host method named after the PyTorch module: `K78Params::copy_block8_from_blob`,
`copy_skip_norm1_from_blob`, `copy_up_from_blob`, `copy_ps2_encoder_from_blob`; `G4Params::copy_attention_from_blob`,
`copy_feed_forward_from_blob`, `copy_clamps_from_blob`, `copy_up_from_blob`, `copy_head_from_blob`;
`G1Dev::copy_embed_from_blob`, `copy_enc0_from_blob`, `copy_enc0_guards_from_blob`; `k2phase::Params::
copy_patch_merging_from_blob`, `copy_norm_from_blob`, `copy_dense_from_blob`, `copy_pw_from_blob`, `copy_out_pw_from_blob`,
`fold_scales`; `G2sParams` / `G2Params::copy_enc2_from_blob`, `copy_bottleneck_from_blob`, `copy_skip0_from_blob`,
`copy_dec0_from_blob`, `copy_clamps_from_blob` (whole mode writes its weight stream through `G2Stream`).  The packed bytes
are identical to the previous free-function packers.  FP8 weights are `ParamBufferB / ParamBufferA<DType::F8, ...>`
(= upstream `QParamBufferB / A`, the same type).

Local changes to the vendored core (later integration fixes are in Git history):

| ML ChEst class / mechanism | Upstream counterpart | Why it is extended |
|---|---|---|
| `MBarrierSet`, bulk copies (`copy_async`, `copy_async_cta`, `copy_bytes_async_nx`), the G2 weight rings (`SeqRing`, `PairedRing`) | upstream: the `ml_ptx.h` mbarrier wrappers + `conv1d_1x1` TMA weight pipeline, extended with 1D bulk copies of packed parameter blocks (no tensor maps), `.shared::cta` / `.shared::cluster` destination forms, counted arrivals, cluster (DSMEM) barrier addresses and a weight stream of variable-size entries | the chain streams pre-packed parameter blocks (not 2D weight tiles) and exchanges rows between the CTAs of a cluster; ptxas drops `setmaxnreg` next to the `.shared::cluster` form |
| `SmemArena` / `SmemRegion` / `SmemObject` | static `__shared__` arrays | > 48 KB dynamic smem and phases that reuse the same bytes |
| DSMEM row exchange (`store_async_to_peer`, `store_rows_async_to_peer`, `copy_rows_to_peer`) | none | 2-CTA cluster kernels (G12 K2 halo, G2 split) |
| PDL (`griddepcontrol.wait` / `launch_dependents`, `PdlSchedule`) | none (upstream layers are ordered by `completion_buffer.h`, not vendored) | the four chain kernels overlap their prologues with the predecessor |
| `ptx_ops.hpp`, `ml_ptx.h` (the upstream PTX header, renamed) | the upstream PTX header | additional PTX wrappers (mapa, st.async, cp.async.cg, coherent v4 loads); the chain's own inline asm is in these two headers (besides upstream `mma.hpp` / `native_view.hpp` and the two `griddepcontrol` lines of the host-test helper `common/entry_activity.h`) |
| `copy_cg16` / `copy_cp16` (per-thread cp.async of a struct or rows) | `copy_gtos` (per-thread cp.async of tile views) | parameter structs and row-major rows rather than tile views |

## Core tile-layout views

The weight operands of the chain are read through the vendored core views (`model/third_party/core/native_view.hpp`,
core tile layout: one 16x16 fp16 / 32x16 e4m3 B / 16x32 e4m3 A tile = 512 B, tile-row-major, one 16 B load per lane, no
swizzle, FP8 scales outside the view). Each view carries the logical extents of the buffer it covers (outer dims, then
[K][N] for B, [M][K] for A), static_asserted against the packed tile counts; call sites index by logical coordinates
instead of tile numbers.

| kernel | operand | view |
|---|---|---|
| G1, G12 (G1 phase) | K1 to_qkv Q/K, to_out, net.0, net.2 | `HParamSharedViewB` [4][32][16], [2][32][16], [4][32][16], [2][64][16] |
| | K1 V^T weights, attention bias (C) | `HParamSharedViewA` [2][16][32], [2][16][16] |
| | embed dconv taps, dpw, BlockDense taps, pw2 | `HParamSharedViewB` [3][16][16], [16][16], [3][16][32], [32][32] |
| K2, G12 (K2 engine) | PM, BlockDense, pw (value / gate), out_pw | `QParamSharedViewB` [128][64], [416][64], [64][128], [64][64] |
| G2 (whole-sample and split) | K4 ring entries (PM / BD / pw / out / PS pairs) | `QParamSharedViewB` [8][2][32][16] (split BD / VG [8][64][16]) |
| | K5 BlockDense / v-g / post-conv ring entries | `QParamSharedViewB` [16][32][16], [2][2][3][32][16] |
| | K3 / K6 to_qkv, to_out, FFN, PS ring slots (`f8c::load_qb`, relaxed load) | `QParamSharedViewB` [32][16] |
| | split K3 / K6 fragment-native A buffers (PM in, N, ATT, HID, N1, N2, X2): MMA loads (relaxed) and code stores (`store_packed_to`, accumulator cursor `frag_c_base` + `frag_c_byte(i)`) | `MMAAlignedView` F8 A, shared, rank 2, run-time rows |
| K2, G12 (K2 engine), K78 | row-major staging / D / O / Y activation rows, BlockDense tap pairs (MMA A) | `RowLdsmViewA` F8 (ldmatrix.x4) |
| G1 | embed dconv / residual tap rows; BlockDense tap rows (sample-edge replicate) | `RowLdsmViewA`; `RowMappedView<F16, RowClamp>` |
| G2 (whole-sample) | K5 BlockDense k33 d2 tap rows, K4 BlockDense k19 tap rows, enc2 / dec0 window rows (replicate pad) | `RowMappedView<F8, RowClamp>` (load_row / lane_offset + load_at) |
| K78 | K7 cg_reduce tap-triple rows (xrow), cg_geglu_pw R rows (2 planes), cg_expand O rows (prow), PS Y rows; PS1 / S1 / PS2 global rows | `RowMappedView<F16, map, None / Xor16B>` (`with_map`, `plane`); `TensorView` + `InputTensorOOB` / `OutputTensorOOB` |
| G4 | cg_pw R rows, cg_expand P rows (prow), K11 head / fuse cat rows; S0 / PS2h coarse rows, E / D fine rows, Y rows | `RowMappedView<F16, RowClampHi / prow / identity, Xor16B>`; `TensorView` + Clamp / `HTensorViewWr` |
| K78 | BD, pw, out_pw (FP8, `ParamBufferB<DType::F8>` staged per CTA as `SharedParamBuffer`); K7 / PS fp16 B fragments | `QParamSharedViewB` [416][64], [64][128], [64][64]; `HParamBufferB` (`load_from_lane`) |
| G4 | dec2 to_qkv Q/K, to_out | `QParamSharedViewB` [4][32][16], [2][32][16] |
| | dec2 V^T weights | `QParamSharedViewA` [2][16][32] |
| | dec2 FFN value / gate, fc2; K11 head, up, fuse_v / fuse_g | `HParamSharedViewB` [4][32][16], [2][64][16]; [32][16], [16][16], [5][32][16] |
| | K9 cg_reduce / cg_pw / cg_expand m16n8k16 B fragments, two per tile (column halves) | `HParamSharedViewB` [4][4], [8][2], [4], [3][2][8] x [16][16] |

Loads: the views keep the core API; two additions in the vendored core keep the generated code of the
hand-written loads they replace. Against the previous library every deployed kernel instance keeps its registers, shared
memory and LOCAL 0; stack frames only shrink (the G2 L64 kernel drops its 8-byte spill slot); instruction counts
change by 0 .. +48 (address arithmetic and scheduling; G1, K2, G12 F 384 / 768, K78 F 768 and G4 F 768 / 1664 identical or
reordered only); output bit-identical; kernel and chain latency within +-0.5 us (G12 F 1664 0.3 - 1.6 us faster):

* `SharedRd::Relaxed` (template argument of `load_from`, default `Ordered` = the original asm-volatile load with a memory
  clobber): a plain 16 B load the compiler schedules like any shared load. The ordered load added ~300 MOVs to the G2
  kernels; ring ordering comes from the mbarrier wait / release asm around the loads, as before (G2).
* `load_from_lane(coord, lane)` (shared views): the relaxed load at the caller's lane index. In the register-capped
  kernels (G12 / G1 / G4 at 72 registers) a `%laneid` read inside the view added a live register (SR_TID
  rematerialisation, a new stack spill in one G12 instance); the kernels already hold their lane value (K2, G12, G1,
  G4, K78).

Packed addressing: `MMAMatrix::packed_word / elem_byte` give the closed form of the tile layout for packed element groups
(unsigned in-tile math); `MMAAlignedView` builds its packed / element / fragment-cursor stores on them with non-negative
(and, for the cursor, 16-aligned) coordinate assumptions, so a view store costs what the hand-written fragment-native
store cost (the split G2 lost 32 instructions, mostly SR_TID rematerialisation). `RowMappedView<T, Map, RowSwizzle>` reads
row-major shared rows as A fragments with ldmatrix.x4 (padded pitch, XOR 16 B-chunk swizzle of 64 B rows, or chunk ^ (row & 7)),
every lane's row passed through a row-map functor first: `RowIdentity` (`RowLdsmViewA` is this case), `RowClamp` (edge replicate,
halo, band clamp), `RowClampHi` (fragment tails), `RowReflect`, `RowSegClamp` (sample-local halo) or any callable (the G4 / K78
prow tap and segment maps). `load_row` folds K over rows (lanes 16..31 read the odd tap's row at the same 16 B column);
`lane_offset` + `load_at` keep per-lane bases hoisted. The int address expression matches the hand-written ldmatrix code.

Activation edges (producer -> consumer), with the form each one uses (MMAAlignedView where a buffer is tile-shaped, RowMappedView
where the consumer needs a row map, registers where one warp owns the whole chain):

* already register-chained: the G1 embed / BlockDense / pw2 and the whole K1 window, the G2 attention internals, the K2 / K7 /
  K8 / G4 GEGLUs, the G4 dec2 window and fuse -> up; new: G4 dec2 output -> phase C (single-item CTAs: the window warp's output
  is exactly its cat tile, kept in registers, no U write-back / reload, no window barrier; multi-item CTAs keep the round trip:
  with the extra live state they spilled 200 - 270 B more);
* cross-warp, so through shared memory: every dense GEMM of G2 / K2 / K78 (their K is spread over 4 - 8 warps' N panels),
  the attention windows of G2 (not aligned to row groups), PM -> BlockDense of K2 (taps cross quads); the split G2 keeps these
  buffers fragment-native (MMAAlignedView), the whole-sample G2 row-major (same LDS / STS counts: one ldmatrix.x4 or one 16 B
  tile load per fragment, the producers' 16-bit epilogue stores either way);
* tap convolutions (row shifts of 1 - 32 rows, sample-edge replicate, segment remaps): RowMappedView (a fragment-native layout
  cannot shift rows by less than a tile).

Profile-driven round (nsys per-launch chain increments, ncu with dense warp sampling, ring timestamps of the G2 weight
stream): G2 is 35 - 50 % of the chain at every plan and batch; at one sample per CTA it is a latency chain (IPC 0.9,
barrier / scoreboard / instruction-fetch stalls), its stream alone takes 15 us and its arithmetic alone 18 us of 22 us at
F 256, so the ring depth and every instruction on the per-entry path count. G4 is issue-bound in its window phase (IPC 2.1),
G12 / K78 by their fixed fp32 / tensor arithmetic; shared-memory bank conflicts are 3 - 6 % of the wavefronts (no swizzle
target). Kept (all bit-identical):

* G2 paired ring: the second entry of a slot pair at a compile-time offset (`entry_bytes`, checked against the packed entry
  table) instead of a shared-memory table load after every wait; one full-barrier wait per pair (every consumer walks the
  ring in order). F 256 / 384: G2 -0.4 .. -1.1 us, chain graph single -0.8 .. -2.0 us.
* G2 32-row layout (F 768): the K6 PS1 staging moved into the row group's dead HID rows of RA, which frees the 8 KB for an
  eighth ring slot, i.e. the paired ring: G2 and chain -2.0 us at F 768.
* relaxed view loads for the K3 / K6 ring B tiles (`QParamSharedViewB`) and the split G2's fragment-native A buffers
  (`MMAAlignedView`): -16 .. -96 instructions; split G2 (F 1664) -0.3 .. -0.7 us b2b.
* G4 K9 m16n8 fragments in native 16x16 tiles (table above): -72 .. -240 instructions, LDS.64 -152 .. -304; neutral.

Measured and not kept: per-warp ring release (neutral), deeper G4 phase-A changes (the E-row loads are off the critical
path: removing their wait changes nothing); the K78 K7 m16n8 fragments through a global `HParamViewBRd` with a read-only
(`ld.global.nc`) policy (-8 .. -16 instructions, but K78 +0.2 us at F 1664); the G12 embed tap / BlockDense rows through the
row views (+0.1 .. +0.2 us at F 1664) and the G4 T(S0) rows through the `Xor16BRow8` view (+24 .. +96 instructions).

Not converted (no view-compatible formulation that is bit-exact and latency-neutral):

* the split G2's cold replicate-pad row loop (`st_qa2`): `store_elems_to<uint16_t>` unrolls it to +56 instructions;
* G4 T(S0) xh rows (the G12 embed tap / BlockDense rows went through the views in the core-class round below, with the shared base);
* the G2 K5 post-conv rows (out-of-sample taps read a separate zero block, not a row of the same buffer);
* K78 m16n8 `uint2` fragments (red16 / ex16, paired pw16v): K78 is bound by its fixed fp32 tap chains (FADD 18 % of the
  executed instructions, ncu), its fragment loads are ~5 % of the instructions; K11 / W2G `__ldg` register-pinned global
  weights: not used by any deployed instance;
* halos, replicate pad and the inter-launch skip tensors S0 / S1 / S2 (global activations in the chain's own layouts);
* bias / scale vectors and the C bias registers (not MMA operands).

Core-class round (rejected-variant removal, kernels through the core classes; all bit-identical, gates as below):

* core: `RowMappedView` ldmatrix / stmatrix from a 32-bit shared base (`sbase()` once, 32-bit byte offsets: the generic ->
  shared conversion per access cost spills in G2 and G4); `from_row(srow)` (a sub-tensor of whole rows: per-warp staging
  tiles, global row tensors rebased with a 64-bit row offset); the element / cursor accessors also address global rows
  (`Rows32` / `Rows16` epilogues of G1 / G12); `FragColPairs::at` (one register's column constants);
  `TensorView::word_data` (address of a coordinate for the caller's own load / store / copy).
* G1 / G12 phase A-C: `StRows` / `StClamp` (48 B staging rows P / H / D and the per-warp output tiles), stage-2
  `store_to` (stmatrix), `stage16` / `store_rows` through the row views; K2 and the G12 K2 phase share one
  `Engine<KIND>` (PM / BlockDense / pw / out_pw MMAs, accumulator-cursor epilogues, `FragColPairs` constants).
* G2: window rows with a compile-time pitch, the split K4 Q8 / BDI / XD / XO operands (`BdiRow`: sample clamp, then
  CTA-row shift and clamp), PS0 / X8 staging, Z8 pads, U0 rows; G4: X halves (`RowClampHi` + `Xor16BRow8`), T, R / P /
  cat (`Xor16B`), U staging (`Xor16BRow4`) rows, `MMAAccF32` accumulators, `TensorViewRd / Wr` global rows.
* K78 and the rejected compile-time variants of K78 / G4 / G1 / G2 are gone (deployed code only).

Kept hand-written, with the measurement: the K2 S0 input loads and X residual store (the view form spilled 56 B in the FULL
kind at 128 registers); the K78 phase B through the views (-4030 instructions, kernel neutral, but in-chain b2b +0.4 ..
+0.55 us at F 256 B 8 / 16) and its phase A (static_for MMA loops +2400 instructions; global weight views changed the
k = 4..6 register allocation, +0.3 .. +0.5 us at F 384); G2 pgemm A operands, the K3 / K6 epilogue stores, the body K4 /
K5 rows, the PS1 staging and the split Y8 swizzled store (+28 .. +460 instructions each); the G2 ring (shared with the
linear-in-B work), the K5 zero-row select and the DSMEM copies; the G4 register-built T(PS2) / U fragments (producer K
order) and the shuffle row slide.

## Supported GPUs and build

| GPU | Compute capability | SMs | Status |
|---|---|---|---|
| RTX PRO Blackwell (e.g. RTX PRO 4500 Blackwell Server Edition) | 12.0 (`sm_120`) | 82 on the RTX PRO 4500 | built and tested (all gates below) |
| DGX Spark (GB10, unified LPDDR5x memory) | 12.1 (`sm_121`) | 48 | built and linked; not run on hardware (none available) |

`ml_chest_runtime` is built as one `sm_120f` family cubin (`CUDA_ARCHITECTURES=120f-real`, cache variable
`ML_CHEST_CUDA_ARCHITECTURES`), independent of the SDK's `CMAKE_CUDA_ARCHITECTURES`:

* the family target runs on every compute capability 12.x device, so RTX PRO and DGX Spark load the same
  cubin, the one the gates below run on;
* it keeps `setmaxnreg` (G12's 16-warp K2 engine); the baseline `sm_120` target does not have it
  (`plan_arch.cuh`: G12 then runs its 28-warp engine, bit-identical);
* it needs CUDA 12.9 or newer; CMake 3.28 (the Aerial container) passes the `f` suffix through.

Rejected alternatives: `120a-real;121a-real` (two device compiles, and the `sm_121a` cubin could not be run
anywhere here) and `120-real` (one cubin for both too, but without `setmaxnreg`). The `sm_120f` SASS equals the
`sm_120a` SASS except for 22 G12 instances (instruction scheduling); latency is unchanged (table below).

The CMake gate builds the target when `CMAKE_CUDA_ARCHITECTURES` contains a `120` or `121` entry (`120`,
`120a`, `120f`, `121`, `121a`, `121f`, optional `-real` / `-virtual`), the plan table is `32;64;128;273` and the LFS weights are hydrated; otherwise it reports why it skips the target.

```bash
# Aerial container (nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran, CMake 3.28, CUDA 13.x)
git lfs pull --include='cuPHY/src/cuphy/ml_chest/model/weights/*/params.bin'
# RTX PRO and DGX Spark: the same build, one sm_120f cubin
bash testBenches/phase4_test_scripts/build_aerial_sdk.sh --build_dir build --cuda-archs 120 \
    --targets cuphy_ex_pusch_rx_multi_pipe ml_chest_runtimes -- -DACAR_ENABLE_ML_CHEST=ON
# a DGX Spark SDK build (--cuda-archs 121) builds the same runtime cubin
# check build of a Spark-specific cubin (does not load on CC 12.0):
cmake -S . -B build -DML_CHEST_CUDA_ARCHITECTURES=121a-real && ninja -C build ml_chest_runtime
```

The kernels fit both devices: compute capability 12.0 and 12.1 have the same 101,376 B (99 KB) per-block
shared-memory opt-in limit, every dynamic request of the chain is within it (G12 uses 100,144 B; all of them run on
the RTX PRO), static shared memory is at most 17,024 B per kernel (sm_121a build), and the clusters are 2 CTAs
(G12 piece pairs, the G2 split path).

## Capacity

The batch capacity `C` (`mlbasedStaticConfig::max_samples_capacity`, the YAML `max_batch_size`) has no fixed
maximum (the only bound is the G4 item encoding, `g4::max_cap`: segment ids `b * 2k + start` < 2^24, i.e.
C <= 322,638 at F 1664), on any SM count. cuPHY's own envelope is `kMlBasedMaxSamples = 32`
(`ch_est/ml_chest/ml_chest_wrapper.hpp`); raise it together with the YAML value to use more.

The G4 work list of each plan is allocated at initialisation for the capacity (`Chain::set_plan_ctx(F, km, flags, C)`,
`g4::list_items` = max(#SMs, C x items per full-band entry at the largest segment size; 2 at F 768 / 1664, 1 at
F 256 / 384), at least 128 items). For B <= 64 the planner is one warp of the extra G2 CTA / cluster (2 entries per lane) and
G4 is unchanged. Above `short_max_b(k)` (1260 / 2730 / 5461 / 8191 entries at k 26 / 12 / 6 / 4) the same planner warp writes the
wide-encoded list (`plan_warp_mc`: the same size choice and item order, chunks of 64 entries with running totals, 24-bit
segment ids; only the G2 instances that can run such a batch carry it) and G4 runs its `kG4Wide` mode (multi-item, after
griddepcontrol.wait), compiled in `model/ml_chest_model_wide.cu`, a separate CUDA module. The G4 grid is fixed at `#SMs` CTAs (the SMs of the chain's context, "Execution resources"):

* while `C` full-band entries fit the grid (C <= 41 at F 768 / 1664 on 82 SMs, C <= 24 on 48 SMs), CTA `c`
  runs item `c`, exactly as before (same SASS);
* otherwise the planner's item budget is raised to `C x items per entry` and the host launches the MI
  instance of the G4 kernel, in which CTA `c` runs items `c, c + grid, ...` one after the other. On a DGX
  Spark this is the path of C = 32 at F 768 / 1664 when more than 24 entries are active; at large C every
  plan takes it (latency grows linearly with the active entries, about one G4 item per SM per round).

No kernel of the chain waits for another CTA: G12 / G2 / K78 use 2-CTA clusters. Batches above one wave of CTAs run as one
multi-wave chain (next section).
`ML_CHEST_SM_LIMIT=48` makes all these policies plan for 48 SMs, which the gates below use to exercise the
DGX Spark geometry on an RTX PRO.

## Multi-wave chain (B above one wave)

Every kernel runs 1 CTA per SM (91 - 100 KB of shared memory) and has a large fixed per-CTA cost, so latency is
flat within one wave and steps at the first CTA of the next: on 82 SMs G12 / G2 / K78 run 2 CTAs per entry
at F 768 / 1664 in the one-wave geometry, which holds 41 entries.

`Chain::run` (`plan_chain.h`) runs every batch as one chain of the four launches on the caller's stream. A batch above
the one-wave batch `bw` (co-resident 2-CTA clusters, at most `#SMs / 2`: 41 on 82 SMs) takes the multi-wave geometry
of the chain: G12 whole samples per unit, G2 whole samples per CTA (one 52-row sample per CTA at F 1664
instead of the 2-CTA cluster), K78 groups packed to one wave of clusters in the 192-row window, G4 whole-entry items (k
<= 6: pairs of whole entries; F 1664: half-entry items, since an entry's 52 windows exceed one CTA, and the last round's
items split again into halves). Above `short_max_b(k)` entries (1260 at F 1664) G2's planner warp writes the wide
work list and G4 runs its wide instance. Per entry the numerics are those of the one-wave geometry (band rows
bit-identical; the unspecified out-of-band rows of `band_only_output` may differ between geometries).

The geometry is chosen from the launch's batch B, which is the capacity C of a captured graph: n active entries of a
graph captured at C > `bw` run the multi-wave geometry (inactive entries exit at their first instruction).

Why not finer tiles per kernel (measured, kernel alone at B = 40 = one wave, b2b us; t = a + b x rows per CTA):

| kernel | fixed a per CTA | per 64 rows | t at half a sample | finer tiles at B = 64 (S pieces per entry) |
|---|---|---|---|---|
| G12 | 6.2 | 1.03 | 19.7 | S = 2: 2 waves 38.1 (measured); S = 3: 45, S = 4: 52, S = 5: 46 (+ K2 halo 12 S1 rows / side) |
| G2 | 35.3 (rows ~free) | ~0 | 35.3 | any split adds waves of a 35 us weight stream; whole samples (S = 1) 55.1 us |
| K78 | 6.8 | 0.76 | 16.7 | S = 2: 32.0 (measured); S = 3: 40, S = 5: 43 (+ cg_reduce k33 / BD halos) |
| G4 | ~11 per item | 0.72 per window | 30.0 (26 windows) | n = 26 x 2 items: 57.8; n = 13 x 4: ~75; n = 18 x 3: 65.7 (measured per-item cost) |

The per-CTA fixed cost (prologue, weight staging, pipeline fill, cluster handshake; G2: the per-CTA weight
stream) is 32 - 41 % of a half-sample CTA in G12 / K78 / G4 and nearly all of G2, so pieces smaller than half
an entry lose more to fixed cost and halo than they gain from wave fill. The G4 multi-item loop reloads its
parameters per item (the smem is reused), so it does not amortise either.

## Execution resources (SM count of the context)

No SM count is compiled in. `Chain::init` queries the execution resources of the CUDA context the model is
loaded in once (`model/third_party/chain/chain_common.cuh`) and every launch policy is a function of them:

* `mlc::exec_sm_count()` = min(device SMs, MPS execution-affinity SM count (`cuCtxGetExecAffinity`), the
  context's SM resource (`cuCtxGetDevResource`, a green context's partition)). Measured on the RTX PRO 4500:
  native 82; green contexts of 48 / 64 / 80 SMs -> 48 / 64 / 80; MPS contexts created with an SM-count affinity
  of 80 / 48 (the cubb_gpu_test_bench `--M` path) -> 80 / 48; an MPS client with
  `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50` -> 40. `ML_CHEST_SM_LIMIT` lowers it further (tests only).
* the one-wave batch (one-wave / multi-wave geometry) = `mlc::one_wave_clusters(sms)` = min(sms / 2,
  `cudaOccupancyMaxActiveClusters` of a 2-CTA cluster, 1 CTA / SM kernel): 41 / 24 / 32 / 40 for the contexts
  above (equal to sms / 2 on this GPU; the occupancy query also covers GPC shapes that do not pair every SM).
* the G4 grid and item budget, K2's persistent grid, G2's samples per CTA and cluster path, K78's groups and G1's
  windows per CTA (`g1_geom` took a constant 82 / 41) use the same count.

Audit of the SM-count assumptions of the chain (before -> now):

| place | before | now |
|---|---|---|
| `plan_mask.cuh` `device_sm_count` / `sm_count` | device attribute (82 if the query failed) | `exec_sm_count` of the context (MPS / green) |
| `Chain::init` (`hc.sms`) | device SMs unless `ML_CHEST_SM_LIMIT` | context SMs, `ML_CHEST_SM_LIMIT` on top |
| `plan_chain.h` `one_wave_batch` | `#SMs / 2` | co-resident 2-CTA clusters (occupancy query), at most `#SMs / 2` |
| `plan_chain.h` G1 windows per CTA (F 256) | `g1_geom(41, H)` with target 82 | `g1_geom(bw, H, ..., sms)` (same W = 4 at 82 / 48 SMs) |
| `chain_params.h` `g1_geom` | target 82, whole samples when `B <= 41` | target and threshold from `sms` |
| `chain_common.cuh` G4 grid / item budget (`g4_grid_max`) | `#SMs` of the device | SMs of the context (80 under `--M 80`) |
| `chain_params.h` / `kernels/k78.cuh` `make_geo(..., sms = 82)` | default argument 82 | always called with the context's count (default unused) |
| `kernels/g2.cuh` samples per CTA / split path | `sm_count` | `sm_count` (context) |
| `MXG4B_OVL_MINGRID 41` | comment-only constant (the role is fixed per plan grid) | removed with the rejected G4 variants |
| former `kernels/legacy/` (G1 / G4 work-list planners and embed debug arrays of earlier kernel generations: 82) | not built | removed |
| cuPHY `kMlBasedMaxSamples = 32` | adapter capacity | unchanged (a capacity, not an SM count; above `bw` the multi-wave chain applies) |

No kernel changed for this (SASS identical except one empty kernel for the occupancy query, since removed: the query uses the G2
split-mode instance). Model only,
graph b2b, us, v3.3.1 3c30243d / before (7cd6a0c3) / now, real partitions (green contexts):

| context | plan F | n = C | v3.3.1 | before | now |
|---|---|---|---|---|---|
| green 48 SMs | 1664 | 32 | 187.5 | 187.2 | **149.9** |
| green 48 SMs | 1664 | 41 | 190.8 | 190.6 | **180.8** |
| green 48 SMs | 768 | 32 | 107.3 | 104.5 | **94.6** |
| green 64 SMs | 1664 | 41 | 188.4 | 187.9 | **149.8** |
| green 64 SMs | 768 | 41 | 108.2 | 105.2 | **94.1** |
| green 80 SMs | 768 | 41 | 107.9 | 105.9 | **92.1** |
| green 48 SMs | 384 | 41 | 74.5 | 73.8 | 83.1 |
| green 48 SMs | 256 | 41 | 63.5 | 65.6 | 74.6 |

Before, a batch of 32 - 41 on a 48 / 64-SM partition ran as one chain whose 2 CTAs per entry took two waves;
that change split it at the partition's one-wave batch (the former sub-chains; every plan now runs a batch above
the one-wave batch as one multi-wave chain, "Multi-wave chain"). Native 82 SMs: unchanged (same launch sequence).

### G4 under a shared GPU: adaptive item budget

The G4 planner fills the item budget (the G4 grid = the context's SMs) with the finest segments that fit: fastest
when every SM takes an item at once, but any item that finds no free SM runs a second round, and finer items
cost more SM time in total (~11 us fixed per item). In Phase-3 (20 cells, 1 sample per cell, `--M 80`) the G4s of
the two UL slots' PUSCH pipelines overlap, so the slot-1 G4 (80 items of 13 windows) took two rounds: 41.9 vs 21.6 us
(v3.3.1: 64 coarse items, 28.8 us); `ML_CHEST_SM_LIMIT=80` did not help because the items, not the grid, were the
problem. G4 (`kernels/g4.cuh`) now measures it on the device: each G4 item records its start time and the first finished
item its end time (one globaltimer read, one store, one reduction per item); the next launch's planner (loads
issued before its `griddepcontrol.wait`) counts the items that started after the first one finished and lowers
its budget to the items of the first round, so it picks coarser items that fit the SMs actually free; after 32
launches without a late item the full budget is tried again. On an idle GPU no item is late and the plan is the
full-grid plan. The planner (`mlc::g4_plan`) is a non-inlined call in G2, so its contents no longer move G2's
code (G2 at F 256 / 384 is instruction-fetch bound and moved by +-1 us with every planner edit while inlined).

Tried and not adopted (measured): a fixed reserve of SMs in the budget (Phase-3 +11 us: coarser items still took
two rounds); dynamic claiming of G4 items from an atomic counter for the multi-item / wide instances (+2 .. +5 us
solo from the claim round trip, -16 .. -21 us only with >= 2 items per CTA and 8 - 20 SMs held, a path the batch
split does not reach on <= 128 SMs; with in-order CTA dispatch the static `c, c + grid, ...` order already gives
late CTAs no more items than early ones); the adaptive accounting with atomics in G4 (+2 us solo) or with the
planner inlined in G2 (+1 .. +1.8 us solo at F 384 / 1664, n = 40 / 41).

## Verification (RTX PRO 4500 Blackwell, GPU 1, SM clock 1605 - 1612 MHz)

Each gate ran at the native 82 SMs and with `ML_CHEST_SM_LIMIT=48`; all pass in both:

* golden bit-exact through the Aerial wrapper and the C ABI (`ml_chest_plan_tool golden`, QAT goldens of
  PRB 4 / 53 / 117 / 273 in plans 0 - 3): C = 16 / 32 / 40, graph shape (batch C, inactive rows NaN), stream
  shape (batch n), early HARQ prefix then all: 12 / 12;
* capacity beyond the old limit (model only, flags and key mask written directly, golden rows cycled):
  C = 41 / 48 / 64 with 1, 2, C/4, C/2, C-1 and C active entries, every plan: 12 / 12 (C = 64 at F 768 / 1664
  runs the MI G4 instance natively; at 48 SMs every C above 24 does);
* two instances: two cells in one process through the full plan graph, 30 interleaved rounds at C = 16 / 32 / 40,
  and two copies of the library file: bit-identical to the solo runs;
* compute-sanitizer memcheck (golden plan 0 and 3 at C = 16, C = 64 at F 768 / 1664): 0 errors;
* `ctest -R ml_chest`: 10 / 10 built tests pass (`ml_chest_tensor_tests` does not compile with the
  container's nvcc 13.3, unrelated to this model); wrapper numerics 7 / 7;
* e2e `cuphy_ex_pusch_rx_multi_pipe -m 0 / -m 1` with `examples/ch_est/chest_mlbased.yaml`: BLER 0.0000 on
  TC 7202 7205 7208 7215 7217 7218 7318 and on the 7 manual TVs (7994 - 7999, ULMIX 8605).

The `sm_121a` check build compiles and links (295 kernels); it was not run.

### Latency

Plan graph [wrapper-in, model, wrapper-out] captured at C = 32, `ml_chest_plan_tool bench`, back-to-back
median of 3 interleaved runs, us. "before": the previous `sm_120a` build with the 41-entry G4; "after": this
`sm_120f` build. The one-item G4 path is the same code, so the differences are run-to-run noise (F 384 varies by
about +-0.7 us between runs of the same build).

| plan F (PRB) | n = 1 before / after | n = 8 before / after | n = 32 before / after |
|---|---|---|---|
| 256 (32) | 55.37 / 55.37 | 57.38 / 57.38 | 61.50 / 61.51 |
| 384 (48) | 59.42 / 59.42 | 60.43 / 60.09 | 68.95 / 69.40 (6 more runs: 69.35 / 69.04) |
| 768 (116) | 67.60 / 67.61 | 69.60 / 69.66 | 80.15 / 80.04 |
| 1664 (273) | 86.03 / 85.80 | 94.13 / 94.12 | 112.59 / 112.22 |

With `ML_CHEST_SM_LIMIT=48` on the same GPU (more G4 rounds; the other kernels still use 82 SMs, so this is
not a DGX Spark latency): F 768 n = 1 / 8 / 32: 69.5 / 71.7 / 98.8 us, F 1664: 86.4 / 96.3 / 142.2 us; F 256 / 384
unchanged.
