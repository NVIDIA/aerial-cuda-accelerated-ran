# Changelog — ML DMRS Channel Estimator

This document tracks the architecture, design decisions, measured results and deployment status of
each release of the ML DMRS channel estimator (a U-Net + Swin-attention denoiser that takes the
noisy LS pilot estimate and outputs the per-RE channel). Versions are newest-first; each entry
anchors to its reference experiment directory.

## Summary

| Version | Symbols | Headline change | NMSE v2 / v5 / v6 (dB)¹ | CUDA impl |
|---|---|---|---|---|
| **v3.3.3** | 1 (deploy) | v3.3.2 + Kernel Factor Optimization + PRB-aligned wrapper padding | post-fix CUDA validation pending | yes (four-plan CUDA chain; aligned input placement and output crop) |
| **v3.3.2** | 1 (deploy) | Swin attention key-mask (padding never attended); deploy on an allocation-sized grid | high-SNR small-PRB ↑ (see below) | ✅ yes (attention key-mask model on the v3.3.1 FP8 chain; plan grids, active-entry-only and ragged execution; Aerial `namng/ml-chest-int-v3.3.2`) |
| **v3.3.1** | 1 | Arch + CUDA co-optimization (NMSE ↔ latency) | −24.10 / −21.69 / −21.88 | ✅ yes (fused FP8 mx2c chain, st0gelu; Aerial `namng/ml-chest-int-v3.3.1`) |
| **v3.2** | 2 | Even/odd RE split, FLOPs reduction | −24.29 / −22.00 / −22.23 | ❌ **no** |
| **v2** | 2 | 2-symbol + CDM-flag conditioning | −24.10 / −21.58 / −22.08 | ✅ yes (per-stage FP16 kernels, Aerial MR !5979) |

¹ Mean per-sample NMSE (dB), full-band 273-PRB, v2_simo / v5_cdm / v6_fdm test sets. Notably v3.3.1 is
**T=1** yet matches the T=2 rows on v2_simo (−24.10) at ~**half the compute** — that is the NMSE↔latency
win. v3.3.2 shares v3.3.1's backbone; its gain is at high-SNR small-PRB, not the full-band aggregate
(see its section).

---

## [v3.3.3] - Kernel Factor Optimization and PRB-aligned padding

v3.3.3 builds on v3.3.2's one-symbol attention-key-masked model, adding Kernel
Factor Optimization in the CUDA implementation and PRB-aligned wrapper padding.

### CUDA execution
- Kernel Factor Optimization retains the native FP16 input/output and attention
  key-mask contract.
- The current four plans use native extents 192 / 384 / 768 / 1664 rows, with
  one `G12 -> G2 -> K78 -> G4` chain per plan.

### Wrapper padding
The cuPHY wrappers place each band at `((F - PRBs * 6) / 12) * 6`, rounding
the centered offset down to a whole-PRB pilot-row boundary to preserve CDM phase.
Input placement, normalization edge weights, key-mask boundaries and output
cropping use the same offset. For 273 PRBs in 1664 rows, the replicated padding
is 12 rows on the left and 14 on the right. The padding change requires no
model or weight changes.

### Results
The NMSE figures in earlier release entries retain their original evaluation
placement and are not post-fix CUDA results. The team reports 0.7-1.3 dB lower
NMSE on odd-PRB CDM allocations in its alignment sweep; that gain still needs
validation through the updated cuPHY wrappers. No post-fix CUDA NMSE figures
are recorded here yet.

---

## [v3.3.2] — Swin attention key-mask, variable-PRB deploy

Same backbone as v3.3.1 (0.871M params folded), plus one parameter-free mask: Swin window attention
never attends to padding REs. This lets one model run on a grid sized to the allocation instead of
always padding to and running over 273 PRB. Model: `enhB_mask_attnonly`.

### Architecture / mechanism
- **Swin attention key-mask** — REs outside the allocated band (and the band's two edge REs) are masked
  out as attention *keys* (`masked_fill(-inf)` before the softmax, NaN-safe) in every Swin window
  attention. Queries are not masked; convolutions, norms and the other stages are unchanged.
- **Input placement** — the band of N PRB (6N DMRS SC) is placed in a larger frequency grid and the
  padding is filled by **replicate** padding (edge values), so the convolutions see a continuous band.
- The mask is derived from the allocation (reliability > 0.5); it adds no parameters and ~0 FLOPs.

Not part of v3.3.2 (evaluated on this line, not adopted): input-zero of the padding at the stem,
edge-replicate gating of every U-Net stage output, and a masked (valid-RE-only) training loss.

### Training
- Warm start from the enhB checkpoint (same architecture, no mask; loss 0.005·logNMSE + MSE); the
  mask is parameter-free, so all tensors transfer and nothing is re-initialised.
- Fine-tune: per-sample random frequency crops of 4–273 PRB (log-uniform), replicate padding, grid
  aligned to 64 SC; lr 6e-4, 2 warm-up epochs, cosine schedule; same loss as enhB. Release
  checkpoint: epoch 9.

### Design rationale
- Small allocations spend most of a 273-PRB grid on padding. With padding excluded from attention the
  model (a) does not dilute its estimate with padding context and (b) can run on a grid sized to the
  band, which cuts compute at small PRB.
- The key-mask is the gentle op: at warm start it barely perturbs the no-mask model (validation
  per-sample NMSE ≈ −20.9 dB at epoch 0), unlike full masking (≈ −11.5 dB).
- Evaluation grid (PyTorch): `min33+1pad` (allocations below 33 PRB use the 33-PRB grid, +1 PRB pad
  for mid sizes, full band otherwise). The CUDA / Aerial deploy uses 4 fixed plan grids instead (see CUDA).

### Results
- **Goal: better NMSE at high SNR with small PRB.** The key-mask gives a small, consistent small-PRB
  edge over the no-mask enhB (≈ +0.1–0.45 dB at PRB 4, growing toward high SNR); full-band aggregate
  ≈ enhB.
- Pre-fix NMSE (v2_simo, per sample, FP16, original centred replicate-padded band): −18.33 / −22.34 / −23.71 dB at
  PRB 4 / 64 / 273.
- **FLOPs** on the smaller deploy grid: PRB 4 ≈ 56M vs ≈ 338M at full 273 (T=1).

### Insights (research findings this line produced)
- The benefit is real but **small**; the attention key-mask alone is the sweet spot. Heavier masking
  (input-zero + edge-replicate gating, or the strict gate that top-aligns and zeros padding) is
  **counterproductive** — it starves a tiny band of context and floors at small PRB (a gated model
  loses 5–9 dB zero-shot and still trails by ~5 dB at PRB 4 after a short fine-tune).
- Replicate padding (keeping edge context) ≥ zero-padding under a gate. Per-stage ablation showed the
  gating cost is distributed, not localized to one stage.

### CUDA
- ✅ Same model as above (attention key-mask only).
  The band of N PRB is placed **centred** in the plan grid and replicate-padded; the key mask is
  `{start+1, start+6N−2}` (N = 1: empty mask).
- **Numerics:** same mx2c split as v3.3.1 (FP8 E4M3 Q-ops, embed / head / fc2 FP16, ABI8
  `S2:qop,PS0:qop,U0:pt,PS1:qop,PS2:qop`), **QAT** weights; the k11 GELU clamp `hc_hi` is clipped to
  4.25 (polynomial domain). Pre-fix NMSE of the CUDA chain (v2_simo, per sample): **−18.22 / −22.12 / −23.30 dB**
  at PRB 4 / 64 / 273 (PTQ −18.13 / −22.00 / −23.12, FP16 PyTorch −18.33 / −22.34 / −23.71).
- **Kernels:** the v3.3.1 fused FP8 chain (G12 → G2 → K78 → G4, PDL) with the key mask applied before
  the approximate softmax in every Swin window attention, plus a **plan model**:
  - 4 plan grids F = 256 / 384 / 768 / 1664 (plan table 42;64;128;273 PRB; routing ceilings
    32;48;116;273 PRB, chosen so the NMSE cost vs the largest plan is ≤ 0.23 dB FDM, 0.3–0.5 dB 2-layer CDM);
  - one CUDA graph per plan captured at capacity C serves 0..C active entries; **inactive entries are
    skipped in every kernel** (their inputs may be NaN);
  - G4 runs a fixed grid over a device-built work list of the **active bands only**; on F 1664 two exact
    **ragged** levers (G4 window-segment skip with a device plan, K78 cone trim; output bit-identical to dense);
  - per-instance plan context (kernel argument): several cells in one process, bit-identical to solo;
  - G4 capacity independent of the SM count and without a fixed maximum (work list sized from C, chunked
    planner; any C on any GPU).
  - **batch split above one wave** (B > 41 on 82 SMs): the batch runs as concurrent sub-chains of fixed
    41-entry blocks (fork / join, graph-capturable). Same kernels (SASS unchanged), band rows bit-identical;
    F 1664 model-only graph b2b at C = n = 64 / 128: 201 / ~400 → **172 / 317 µs**; B ≤ 41 unchanged.
    **Latency follows the active count, not the capacity:** with the active prefix in fixed blocks, n ≤ 41
    active entries run exactly as a 41-entry batch for any C (graph captured at C, F 1664: within +0.0..+2 µs
    of C = n for n ≤ 32 and ≤ +9 µs at n = 40 / 41, C = 128, from the empty sub-chains' exiting CTAs; was
    up to +36 µs). Finer per-kernel tiles were measured not to pay (per-CTA fixed cost 32–41 % of a
    half-sample CTA in G12 / K78 / G4, ~all of G2); see `MODEL.md` "Batch split".
  - **launch geometry from the context's SMs** (no compiled-in SM count): the device's, an MPS execution-affinity
    SM count or a green context's partition, queried at init; the batch-split block from the co-resident 2-CTA
    clusters (occupancy query). Same kernels; green contexts of 48 / 64 / 80 SMs, F 1664 / 768 at 32 - 41
    entries: up to -38 µs (e.g. 64 SMs, F 1664, n = 41: 188 → 150 µs); see `MODEL.md` "Execution resources".
- **Fix (all-inactive K78 grid):** inactive K78 CTAs wait for G2 before exiting. Before this, an entirely inactive K78
  grid (an all-inactive slot or batch-split sub-chain) could finish before the G2 planner CTA, so G4 ran the previous launch's
  work list. The result was a warp-barrier exception (error 719) or a hang in the sibling-plan device-graph test, and
  inactive-row writes at `ML_CHEST_SM_LIMIT=48`.
  - **G4 adaptive item budget:** G4 records when its items start and when the first one finishes; the next
    launch's planner lowers its item budget to the items that ran in the first round, so G4 picks coarser items
    when other work holds SMs (two UL slots' pipelines, MPS clients, timer kernels) and the full-grid plan on an
    idle GPU. Phase-3 20 cells × 1 sample, `--M 80`, PUSCH graph / stream: 468 / 453 → 456 / 441 µs (v3.3.1:
    462 / 454). Solo B ≤ 41 within −2.0 … +0.4 µs (the G4 planner is now a non-inlined call in G2).
- **Core tile-layout views:** the weight operands of G1 / G12 / K2 / G2 / K78 / G4 are read through the vendored core views
  (`HParamSharedView` / `QParamSharedView` A and B with the buffers' logical extents, `MMAAlignedView` F8 A for the split G2's
  fragment-native activation buffers, `ParamSharedView` for the G2 ring tiles as before) instead of tile-index pointer
  arithmetic and hand-filled fragments. Two core additions keep the generated code: `SharedRd::Relaxed` (plain, schedulable
  shared fragment load; the default stays the ordered asm load) and `load_from_lane` (the same at the caller's lane, for the
  72-register kernels). Deployed kernels keep registers, shared memory and LOCAL 0 (stack only shrinks; instructions
  0 .. +48); output bit-identical; kernel / chain latency within ±0.5 µs (G12 at F 1664 0.3–1.6 µs faster). Activation
  `ldmatrix` operands, m16n8 `uint2` fragments, `__ldg`-pinned weights and the A-buffer code stores stay hand-addressed
  (see `MODEL.md` "Core tile-layout views"). Follow-up: closed-form packed addressing in the core (`MMAAlignedView` stores and an
  accumulator-fragment store cursor at hand-written cost: the split G2's activation stores go through the view, −32
  instructions), `RowLdsmViewA` (ldmatrix view of row-major rows) for the K2 / G12 / K78 A operands, `ParamView::size()`
  fixed for tiled layouts.
- **Profile-driven G2 / G4 round (layouts and views):** the G2 weight ring locates paired entries at compile-time offsets
  and waits once per pair; the F 768 instances get the paired 8-slot ring (PS1 staging moved into dead activation rows); the
  K3 / K6 ring tiles and the split G2's fragment-native A buffers use the relaxed view loads (the compat wrapper is gone); the
  G4 K9 m16n8 fragments sit in native 16x16 `HParamSharedViewB` tiles. Bit-identical; chain -2.0 us at F 768, -0.8 .. -2.0 us
  graph single at F 256 / 384 (n = 1 / 8), F 1664 split G2 -0.3 .. -0.7 us; see `MODEL.md` "Core tile-layout views".
- **Row-mapped views, G4 register chain:** `RowMappedView<T, Map, Swizzle>` (row-map functors for clamp / halo, reflect,
  segment and tap maps) replaces the hand-written ldmatrix row addressing of G1, G2 (whole-sample), K78 and G4 phase A / C, and
  the raw ldmatrix helpers of K2 / K78; G4 keeps the dec2 output of single-item CTAs in registers for the head (no U round
  trip, no window barrier: -216 .. -560 instructions, G4 up to -0.5 us). K78's host-only fragment staging leaves the device
  parameters (-114 KB). Bit-identical; see `MODEL.md` "Core tile-layout views".
- **Tensor-view cleanup:** the rejected compile-time variants of K78 / G4 / G1 / G2 removed (deployed code only), and G1 / G12 / K2
  / G2 / G4 address their staging, tap and epilogue rows through the core row views (`RowMappedView` with a 32-bit shared
  base, `from_row`, accumulator cursors, `MMAAccF32` / `FragColPairs`; K2 and the G12 K2 phase share one engine). Whole
  chain -4900 instructions (G2 -1870, G4 -2570, K2 -480), registers within the caps; bit-identical; chain b2b -0.05 ..
  -0.67 us at F 768 / 1664, within +0.07 elsewhere except F 256 B 8 (+0.34). K78 stays hand-addressed (its view form was
  slower in-chain); see `MODEL.md` "Core tile-layout views".
- **Tensor-view dataflow, K78:** `kernels/k78.cuh` is one tensor-view layer (configuration, ParamBuffer / ParamVector /
  LaneFragBuffer parameters, an `SmemRegion` layout, stage methods `load_inputs` / `reduce` / `exchange` / `geglu_pw` /
  `expand` / `pads` / `block8`, host launch) without reinterpret_cast or hand-formed addresses: every access goes through
  a view (`RowMappedView` rows with row maps / swizzle / planes, `GlobalRows`, `ArrayView`, `ParamSharedView`,
  `MBarrierSet`, async / DSMEM copies of `core/dataflow.hpp`); shared blocks in `chain_blocks.cuh` (skip-norm / ABI encode
  clamps, conv-GEGLU taps, FP8 BlockDense swin block), packing in `chain_params.h`, PTX wrappers in `core/ptx_ops.hpp`,
  infrastructure in `chain_common.cuh`.  Bit-identical (goldens, dumps, sanitizer, ctest, BLER); K78 SASS -3.3 % (every
  instance at or below the previous count, LOCAL 0); chain graph b2b vs the previous layout (1605 - 1612 MHz): per-plan
  medians -0.6 .. +0.2 us.
- **Tensor-view dataflow, K78 on the upstream classes:** K78 global I/O through `InputTensorOOB` / `OutputTensorOOB` views
  (windowed per sample), fp32 constants as `ParamBufferA<F32>`, fp16 fragments as `HParamBufferB` read by `load_from_lane`
  into the core `mma`, the transpose buffer as `TensorView` regions, and the device parameter block uploaded through the
  vendored `staging_buffer.h` (fixed device footprint kept); `GlobalRows` / `ArrayView` / `ParamVector` / `LaneFragBuffer`
  left `core/dataflow.hpp`.  Bit-identical (goldens, dumps, sanitizer, ctest, BLER; packed parameters byte-identical);
  chain graph b2b (1605 - 1612 MHz) per-plan medians -1.15 .. +0.15 us vs the previous layout.
- **Tensor-view dataflow, G4:** `kernels/g4.cuh` is one layer (configuration, parameters, `SmemRegion` layout, `G4Layer` with stage
  methods `phase_a_split` / `phase_a_seq` / `pw_expand` / `windows` / `head`, work-list kernels, launch) on the upstream classes:
  global S0 / PS2h / E / D rows as `TensorView`s with the Clamp read policy (sample-edge replicate) windowed to the sample, Y as a
  write view, every weight / fragment block a ParamBuffer (`QParamBufferB/A`, `HParamBufferB/A`, F32 `ParamBufferA` constants)
  read through `ParamSharedView::load_from_lane`, the dec2 window tiles as `HTensorA`, the device parameter block through
  `StagingBuffer`; blocks in `chain_blocks.cuh`, packing in `chain_params.h` (byte-identical), the work-list planner in
  `chain_common.cuh`.  Phase A: the K9 tap item is a closed form (a `while` search cost +0.35 us in-chain at B 1) and the
  parameter copies are issued before the S0 loads.  Bit-identical (goldens, dumps, sanitizer, ctest, BLER).
- **Tensor-view dataflow, G12 / G1 / K2:** `kernels/g12.cuh` holds the three kernels and their launch on the upstream classes: X0 / E / D /
  S0 / S1 / S0-input as `TensorView`s (windowed per sample / unit), K1 / embed weights as fp16 ParamBuffers and the K2 layers as
  `QParamBufferB` (staged as `SharedParamBuffer` images) with F32 `ParamBufferA` vectors, the enc0 / embed register tiles as
  `HTensorA`, the parameter segments as `SmemObject`s copied per segment, the smem layouts as `SmemRegion` chains, mbarriers as
  `MBarrierSet` and the K2 halo pushes as DSMEM element stores; blocks in `chain_blocks.cuh`, packing (byte-identical) and the
  G1 / K2 / G12 geometry policies in `chain_params.h`.  Bit-identical (goldens, dumps, sanitizer, ctest, BLER).
- **Layer structure, G12 / G1 / K2:** `G12Config`; `MxG1Dev` host methods `copy_embed_from_blob` / `copy_enc0_from_blob` /
  `copy_enc0_guards_from_blob` (blob splitter `g1_sources`) and K2 `Params` host methods `copy_patch_merging_from_blob` /
  `copy_norm_from_blob` / `copy_dense_from_blob` / `copy_pw_from_blob` / `copy_out_pw_from_blob` / `fold_scales` (`k2_sources`).
  `G12Layer` stages: `g1_embed`, `enc0_windows` (= `spare_warp` / `window_warp` with the named `Enc0Roles`: window map, split
  FFN halves), `s0_epilogue` (on `embed::LaneTokenRow`), `k2`; the X1 hand-off through the staging pad bytes is
  `mxg12::store_x1` / `load_x1`; the standalone K2 kernel is `mxk2f8::K2Layer` (`prologue`, `stage_first_unit`, `next_unit`;
  its unit geometry / arena / block stay locals of forward(): references into the layer object kept it in local memory).
  Packed parameters byte-identical; bit-identical (goldens, dumps, sanitizer, ctest, BLER).
- **Internal activation buffers in one arena:** `alloc_bufs` places the six internal tensors of a (capacity, plan) (E, D, S0, S1,
  PS1, PS2) in one allocation, each at a 2 MB-aligned offset, so their placement no longer depends on the sizes of the allocations
  made before them (parameter blocks); the published input / output (X0, Y) stay whole allocations of their own (runtime API
  contract `PublishesIndependentPlanWindows`).  Chain graph F 384 B 40 (cap = n) vs the v3.3.2 final build: +0.59 / +0.29 us b2b /
  single before, +0.21 / 0.00 after (7 interleaved rounds, 1612 MHz); the other points of plans 0-3 x B 1 / 7 / 14 / 22-27 / 40
  (cap = n and 128) stay 0.1 - 3 us faster than that build.  Kernels and outputs unchanged.
- **FP8 parameter buffers spelled `ParamBufferB<DType::F8, ...>` / `ParamBufferA<DType::F8, ...>`** (K78, G4, G12 / K2, host
  `put_q8`) instead of the `QParamBufferB/A` aliases: the same upstream `ParamBuffer<F8, layout, ...>` type, SASS identical on
  all 198 chain functions.
- **Layer structure, G12 forward():** `G1Layer` / `G12Layer` / `K2Layer::forward()` are named steps only: `bind_work` (active
  entry, guard-family trap), `load_x0`, `init_pipeline` (mbarriers, embed / K1 weights, halo tx), `embed_stages`, then
  `store_d_rows` / `window` (G1) or `prefetch_k2_params`, `enc0_windows`, `k2_weights`, `k2` (G12); K2: `geometry`,
  `active_unit`, `s0_rows` / `s1_rows`, `prologue`, `stage_first_unit`, `run_units`.  Geometry, arena and block stay locals passed
  to the steps.  SASS identical on every G12 / G1 / K2 instance; bit-identical (goldens, dumps, sanitizer, ctest, BLER).
- **Layer structure, G2:** the K3 / K4 / K5 / K6 blocks of both work mappings are module structs whose `run()` calls one method
  per model op (`Enc2Swin`: `load_s1`, `patch_merging`, `window_attention` / `to_qkv`, `to_out`, `ffn_net0`, `ffn_net2`;
  `Bottleneck`: `patch_merging`, `block_dense`, `pw_geglu`, `out_pw`, `patch_split`; `Skip0`: `block_dense`, `value_gate`,
  `post_conv`; `Dec0Swin`: `window_norm`, `to_qkv`, `window_attention`, `to_out`, `ffn_net0`, `ffn_net2`, `patch_split`), with the
  lane / fragment maps as register-tile helpers (`acc8_for_each`, `LaneCols4`, `PsCols`, `d2s_quad`, `StagingTile16`, `MtRows`).
  Kernels: `G2WholeLayer` (`bind_samples`, `start_streams`, `produce`, `load_ps1_encoder`, the four blocks) and `G2SplitLayer`
  (`init_barriers`, `produce` / `entry_source`, `send_s2`, `send_ps0`, vector-block loads, the four blocks) on the split-mode
  context `SCtx`.  Parameters: the blob splitter `g2_sources` (the K3 / K4 / K5 / K6 layer packs, computed once) feeds
  `G2sParams` / `G2v6Params` host methods `copy_enc2_from_blob` / `copy_bottleneck_from_blob` / `copy_skip0_from_blob` /
  `copy_dec0_from_blob` / `copy_clamps_from_blob` (whole mode through the stream writer `G2Stream`); packed bytes identical.
  `store_rows_async_to_peer` keeps its DSMEM store loop rolled (`#pragma unroll 1`: the inlining context of the layer otherwise
  unrolled it, +190 .. +296 instructions in the split kernels); the split `Bottleneck` holds its `SCtx` by value (with a
  reference ptxas rematerialised the work entry and thread ids from SR_CTAID / SR_TID, +26 S2R per instance, +0.6 .. +0.8 us
  chain at F 1664 B 1).  SASS vs the previous layout: whole-sample kernels -8928 instructions over the 25 instances, split
  kernels -3088 over 15; bit-identical (goldens, dumps, sanitizer, ctest, BLER).
- **Layer structure, G4:** `G4Config` (instance shapes), `G4Params` (ParamBuffers + host methods `copy_attention_from_blob` /
  `copy_feed_forward_from_blob` / `copy_clamps_from_blob` / `copy_up_from_blob` / `copy_head_from_blob`, fed by the blob splitter
  `g4_sources`), `G4Roles` (named per-stage roles derived at their use), `PdlSchedule` (the instance's pre-wait work / trigger
  point by name) and `G4Layer::forward()` = `bind_item`, `init_barriers`, `cg_reduce` (or `cg_reduce_split`: S0 / PS2 warp
  groups), `cg_pw`, `cg_expand`, `dec2_swin`, `head`.  The lane mapping of the S0 items, the PS2 A rows and the dec2 window rows
  is in `blocks/g4.cuh` (`Up4::load_s0`, `RowSlideA::load`, `Dec2Swin::load_window` / `store_window`).  Packed parameters
  byte-identical; bit-identical (goldens, dumps, sanitizer, ctest, BLER).
- **Layer structure, K78 pilot:** `kernels/k78.cuh` follows the tensor-layout layer form (FusedSwin2d1H): `K78Config` (shapes),
  `K78Params` (ParamBuffers + host methods `copy_block8_from_blob` / `copy_skip_norm1_from_blob` / `copy_up_from_blob` /
  `copy_ps2_encoder_from_blob` fed by the blob splitter `k78_sources`), `WarpRoles` (the documented warp roles, computed once) and
  `K78Layer` whose `forward()` calls one method per model operation (`load_inputs`, `cg_reduce`, `exchange_reduce`, `cg_geglu_pw`,
  `cg_expand`, `window_pads`, `swin_block8`), each <= 42 lines; pipeline steps are named helpers (`init_pipeline`,
  `issue_block8_weights`, `wait_predecessor`, `trigger_at`).  The lane / fragment mapping moved into register tensors in
  `blocks/k78.cuh` (`HTapWeights`, `TapAcc`, `S2dGroupRows`, `U1Residual`, `tap_triple_sum`, `encode_store_ps2`).  Packed
  parameters byte-identical; bit-identical (goldens, dumps, sanitizer, ctest, BLER); K78 SASS +0.3 %.
- **Tensor-view dataflow, G12 layer / block library split:** `G12Layer::forward()` calls the stages `g1_embed` / `enc0_windows` /
  `s0_epilogue` / `k2` (and `G1Layer` likewise); the `__global__` functions only build the layer.  Every mbarrier of G1 / K2 / G12
  is a region of its `SmemArena` layout, and the MXDB / E2E12_X0_WAIT experiments are removed.  `chain_blocks.cuh` keeps the
  blocks shared by all kernels; the per-family blocks, parameters and smem layouts are in `blocks/g12.cuh`, `blocks/g2.cuh` and
  `blocks/g4.cuh`, each included only by its kernel.  `kernels/legacy/` (not built) is removed.  Bit-identical (goldens, dumps,
  sanitizer, ctest, BLER); SASS identical except the standalone K2 prologue (H < 320).
- **Tensor-view dataflow layout:** the chain is four kernel headers (`kernels/g12.cuh`, `g2.cuh`, `k78.cuh`, `g4.cuh`, a few
  hundred lines each: configuration, tensor / view declarations, `forward()` as block calls), their host sides in
  `host/`, and shared tensor blocks (PTX wrappers `sync.cuh` / `num.cuh` as the only inline asm, the work / extent seam
  `work.cuh` for ragged batches, layer blocks `blk_*.cuh`); the pre-v3.3.1 kernels are in `kernels/legacy/` (not built) and
  the dead compile switches are gone (G4 keeps its run-time pre-wait schedule switch and parameter layout: removing them
  cost +0.4 .. +1.0 us in-chain at n = 1). Bit-identical; whole-chain SASS -13 % (removed dead instances included). Chain
  graph b2b vs the previous layout (1605 - 1612 MHz): per-plan medians -0.3 .. 0.0 us, plan 0 up to -2.0 us faster; plan 1
  (F 384) +0.2 .. +0.5 us at n = 7 .. 25 (G12 in-chain) and +0.7 us at C = 128, n = 1 (G4 in-chain) remain (see `MODEL.md`
  "Source layout").
- **Aerial wrapper:** centred placement, band-only output, no-op graph clones for empty plans.
- **Build:** one `sm_120f` cubin runs on RTX PRO Blackwell (CC 12.0) and DGX Spark (CC 12.1); needs
  CUDA ≥ 12.9. DGX Spark is not yet verified on hardware.
- **Latency vs v3.3.1** (Aerial ML ChEst slot graph = wrapper-in + model + wrapper-out, capacity 32,
  RTX PRO 4500 Blackwell at 1610 MHz, b2b µs):

  | case | v3.3.1 | v3.3.2 |
  |---|---|---|
  | 273 PRB, 1 UE | 102.1 | **88.4** (−13 %) |
  | 16 × 4 PRB + 1 × 273 PRB | 103.4 | **89.9** |
  | 4 UEs 8/40/100/200 PRB, 2 layers | 102.8 | **90.2** |
  | 40 PRB, 1 UE | 69.3 | **60.9** |
  | 273 PRB, 32 UEs | 117.9 | 119.9 |
  | 128 PRB, 32 UEs (routed to the 273 plan) | 86.2 | 106.9 |

  Gains come from active-entry-only / ragged execution at low occupancy; none at full capacity. The
  regressions at 64 PRB and 117–128 PRB come from the accuracy-driven routing ceilings. TC 7202 (1 UE,
  273 PRB) PUSCH GPU time in graph mode: 195.3 → 181.3 µs (MMSE 95.5 µs).
- **Validation:** bit-exact goldens through the wrapper and C ABI, two-cell and capacity gates,
  compute-sanitizer clean, PUSCH BLER 0 on TC 7202 / 7205 / 7208 / 7215 / 7217 / 7218 / 7318.
- **Aerial:** `namng/ml-chest-int-v3.3.2`; details in `MODEL.md` and `README.md` next to this file.

---

## [v3.3.1] — Architecture + CUDA co-optimization (NMSE ↔ latency)

**Reference:** `experiments/blend_T1_embds2_blockdense_skip_bdgeglu_embedonly_v4_winAsym_bnMlp2_stage0_s2d4_ds442_sh2h16mid4h16dp4h16_midRk25geglu_encwin16all_mid2h16_rk33_deep6h_mid_convgeglu_bd16k25_noqknorm_ftvarprb_bnConvGeglu_bd16k19_st0gelu_repBD_nowarmupFT`

The architecture and its CUDA implementation were optimized **in parallel** so every accuracy choice
was weighed against its deploy latency — the "champion" trade-off.

### Architecture
- **Single-symbol (T=1)** deploy: the model estimates each DMRS symbol independently (dataset explodes
  each 2-symbol sample into per-symbol rows), halving the per-estimate compute vs the T=2 line.
- **U-Net** with **embed freq-downsample ×2** and a **redistributed downsample schedule
  `stage_downsample [2,4,2]`** (keeps more frequency resolution at the shallow, high-signal stages).
- **Block-dense local-mix skip connections** with **GeGLU** (`bdgeglu`) — cross-channel mixing the
  decoder needs, over a tuned receptive field (DW kernels at the channel-coherence bandwidth).
- **Swin window-attention** at the encoder-0 / encoder-2 / bottleneck / decoder backbone stages
  (asymmetric windows, `noqknorm`, approximate softmax), convolution/block-dense at the others.
- Point-wise-foldable norms: **BatchNorm / PowerNorm fold to a point-wise affine at deploy**
  (`bnConvGeglu`, `st0gelu` stage-0 activation).

### Design rationale / key techniques
- **Reparameterised block-dense (`repBD`)**: train several parallel block-dense kernels, then fold them
  **exactly** into one kernel at deploy → accuracy gain at **zero deploy cost**. Same idea for the
  BN/affine folds — training-time flexibility that disappears at inference.
- **No-warmup variable-PRB finetune**: a converged full-band model is finetuned without an LR-warmup
  ramp over log-uniform PRB so it works across the deployed variable-bandwidth regime.
- Receptive-field sweet spot tuned to the channel coherence bandwidth (bigger DGC/DW RF hurt).

### Results
- Full-band 273-PRB per-sample NMSE: **−24.10 (v2_simo) / −21.69 (v5_cdm) / −21.88 (v6_fdm)** — matches
  the T=2 v2 (−24.10) and is within ~0.2 dB of v3.2 (−24.29) on v2_simo, **at ~half the compute (T=1)**.
- **≈ 0.871M params folded**; **T=1 full-273 ≈ 169M FLOPs (84.6M MAC)** — roughly half the T=2 line.

### Insights
- The lever for the NMSE↔latency balance was **depth/representation moved off the critical path**
  (reparam + fold) rather than raw width; the deployed single-conv/single-kernel form is cheap while the
  trained multi-branch form carries the accuracy.

### CUDA
- ✅ Full end-to-end kernel port of the `st0gelu` model: per-layer reference kernels (K0–K11) and the
  deployed **fused chain** of 4 PDL launches, G12 → G2 → K78 → G4 (5 below H 320: G1 + K2).
- **Numerics:** mx2c split, 28 FP8 E4M3 Q-ops (tensor-core MMA, FP16 accumulate for attention logits and
  nonlinearities), embed / head / fc2 kept FP16, hybrid sqrt in the norms, ABI8
  `S2:qop,PS0:qop,U0:pt,PS1:qop,PS2:qop`. **QAT** weights. NMSE of the CUDA chain at PRB 273 (v2_simo):
  −23.48 dB.
- **Shapes:** any H that is a multiple of 64 up to 1664, batch up to 41. No input mask: padding rows are
  computed like valid rows.
- **Latency** (chain alone, B = 40, RTX PRO 4500 Blackwell at 1610 MHz): 54.4 / 69.6 / 87.3 / 99.7 µs at
  H = 256 / 576 / 1088 / 1664.
- **Aerial** (`namng/ml-chest-int-v3.3.1`): one-symbol contract, FP16 I/O `[B][F][8]`, per-entry
  active flags, 4 plans 32/64/128/273 PRB → F 192/384/768/1664, capacity 32, band top-aligned with edge
  replication; inactive entries are skipped only per whole CTA / cluster group. Full ML ChEst slot graph
  (wrapper-in + model + wrapper-out): 102.1 µs at 273 PRB, 1 UE; 117.9 µs at 273 PRB, 32 UEs. PUSCH BLER 0
  on TC 7202.

---

## [v3.2] — Even/odd RE split, FLOPs reduction

**Reference:** `experiments/repffr_splitffr_s2_persample`

### Architecture
- **2 DMRS symbols (T=2).**
- **Split feed-forward-refine (`splitffr`) along the frequency / channel axis into even-comb and
  odd-comb paths**, with a **reparameterised FFR (`repffr`)** at stage 2 (`s2`), per-sample variable-PRB
  cropping (`persample`).

### Design rationale
- CDM and FDM pilots place different ports / layers on **alternating (even/odd) comb** positions.
  Splitting the refine into even/odd paths lets the network process each comb's structure natively,
  instead of forcing one path to disentangle the interleaved combs — improving CDM/FDM handling.
- `repffr` keeps the split cheap at deploy (reparam fold), contributing to a **net FLOPs reduction**
  vs v2 while holding accuracy.

### Results
- Full-band 273-PRB per-sample NMSE: **−24.29 (v2_simo) / −22.00 (v5_cdm) / −22.23 (v6_fdm)** — on par
  with / slightly better than v2 at lower FLOPs.

### Insights / forward-looking
- The even/odd split is the **structural groundwork for outputting 2 spatial layers**: the two layers
  map naturally onto the even/odd comb partition, so a future 2-layer head reuses this split.

### CUDA
- ❌ **No CUDA implementation.** (Research/accuracy milestone; the deployed CUDA line continues from the
  v3.3.1 backbone.)

---

## [v2] — 2 symbols + CDM-flag conditioning

**Reference:** `experiments/3s_opt_full_ultralight_combo_smbn128_joint_cfg2_prblist_ft_v2_cdmflag_onehot_fullprb_v4`

### Architecture
- **2 DMRS symbols (T=2).**
- **3-stage optimized "ultralight combo"** backbone (`3s_opt_full_ultralight_combo`, small-BN-128,
  joint cfg2) — the first deployed ML DMRS estimator in this line.

### Design rationale
- **CDM-flag conditioning (one-hot)**: the model is told the CDM group of the allocation as an input
  flag, so a single network can separate code-division-multiplexed pilot ports.
- **Variable-PRB finetune** (`prblist_ft`, `fullprb_v4`) over the full PRB range so the estimator
  generalizes across allocation sizes.

### Results
- Full-band 273-PRB per-sample NMSE: **−24.10 (v2_simo) / −21.58 (v5_cdm) / −22.08 (v6_fdm)**.

### CUDA
- ✅ First Aerial integration (MR !5979, cuDNN-free runtime library loaded by cuPHY with `dlopen`, model
  contract version 4).
- Two-symbol model: input `[F][T=2]` with 10 channels (8 signal + 2 CDM one-hot), 8 output channels,
  feature width 32.
- Per-stage kernels (embed, Swin blocks and stages, U-Net body, decoder, head), FP16 native I/O, FP8 E4M3
  tensor-core MMA inside the Swin block; a single-stream forward with fixed launch geometry per plan,
  capturable in a CUDA graph.
- 4 compile-time plans 32/64/128/273 PRB, band top-aligned with edge-replicate padding; one child graph
  per plan as sibling branches of the PUSCH graph.
- Superseded by the one-symbol fused chain of v3.3.1.
