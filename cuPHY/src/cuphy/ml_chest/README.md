# One-Symbol ML ChEst Model

`model/ml_chest_model.cu` adapts the delivered attention-only key-masked model
(mx2c plan chain, FP8 QAT weights) to `mlbased::IModel`.
The model is built as `libml_chest_runtime.so` when `ACAR_ENABLE_ML_CHEST=ON`.
The contract and C ABI are in this directory. This is the only model
implementation used by the ML ChEst integration.

The model is trained and evaluated with the open-source PyTorch framework in
[`cuPHY/examples/ml/ml_chest_training_framework`](../../../examples/ml/ml_chest_training_framework/README.md).

The Phase4 `perf_mlchest` build profile enables the in-tree runtime; build it
with the `ml_chest_runtimes` target after hydrating the weight pack below.

## Native Windows

Each sample represents one layer at one DMRS occasion:

```text
input:  FP16 [B][F][8]
output: FP16 [B][F][8]
channels: Re0 Re1 Re2 Re3 Im0 Im1 Im2 Im3
```

The wrapper places each sample at `((F - PRBs * 6) / 12) * 6`, rounding the centered
offset down to a whole-PRB pilot-row boundary to preserve CDM phase. It repeats
the first/last pair of rows for CDM and the single edge rows for FDM/SIMO to fill
the native window, then writes normalized FP16 LS data.
The padding can be asymmetric: 273 PRBs in 1664 rows have 12 replicated rows on
the left and 14 on the right. This model requests
RMS normalization over all `F` rows, with multiplicities matching the selected
edge-pair or single-edge replication. It exposes an
attention key mask and writes only the real sample's output band. Wrapper-out
crops that band, clamps its interpolation stencil at the band ends, and
de-normalizes and scatters FP32 channel estimates. Padding mode is derived per UE
group and copied to each layer/occasion descriptor; there are no CDM/FDM one-hot
channels. Weights and PyTorch preprocessing must match this type-aware padding.

The in-tree model (model T) requires these compile-time windows:

| Plan | Physical PRB ceiling | Native rows `F` | Routing (PRBs) |
| --- | --- | --- | --- |
| P0 | 32 | 192 | 1-32 |
| P1 | 64 | 384 | 33-64 |
| P2 | 128 | 768 | 65-128 |
| P3 | 273 | 1664 | 129-273 |

These are the grids model T was trained and evaluated on: each plan routes up to its
physical ceiling (no edge margin), so a 32 / 64 / 128 PRB band fills its window (start 0,
key mask rows 1 .. F - 2), as in training.

Native extents are `alignUp(PRBs * 6, 64)`. cuPHY and the runtime share
`ml_chest_plan_config.hpp`, populated by `ACAR_ML_CHEST_PLAN_MAX_PRBS`.
`ACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS` controls effective routing ceilings separately
(`AUTO`: the routing above); each UE group goes to the first plan whose routing
ceiling covers its allocation.

Weights are shared; each plan owns independent mutable buffers at full batch
capacity. Stream execution skips empty plans and passes the active count. Graph
capture uses capacity and retains all four sibling branches on ML slots.

The current cuPHY integration fixes that capacity at `kMlBasedMaxSamples = 32`
in `ch_est/ml_chest/ml_chest_slot_staging.hpp`, also exposed as
`MlBasedBatchAssembler::kMaxSamples`; the YAML `max_batch_size` must match it.
Raising the deployment envelope requires changing that constant and the YAML
together. This is not a learned model limit or a fixed 64-entry ceiling: the
model accepts capacities within `ra_g4_available`'s G4 item-encoding bound
(`g4::max_cap(F / 64)`) and available device memory.

## Inactive Entries

Wrapper-in writes nonzero flags for the active prefix `[0, count)` and zero flags
for the remaining entries. Initialization binds each flag buffer to its own
`mlc::PlanCtx`; kernels receive that context by value in both stream and graph
execution.

G12, G2 and K78 skip wholly inactive work groups. The G4 planner creates
segments only for active bands. Packed groups containing both active and inactive
entries can still perform shared computation, so the filtering does not eliminate
every inactive lane's work. Captured kernels retain dispatch, flag-check and
planning overhead on empty plans. Active entries must be a contiguous prefix;
arbitrary holes in the flags are not supported by the packed-group guards.
Inactive outputs are unspecified and wrapper-out never scatters them.

## Compute And Weights

`model/third_party/` contains the delivered kernels and tensor utilities. The chain
runs `G12 -> G2 -> K78 -> G4`, one chain of four launches of four kernel functions at
every plan and batch size (a batch above one wave of CTAs in the multi-wave geometry), with
PDL enabled. Its first launch
follows ordinary stream dependencies so wrapper-in completes before input reads.
Subsequent PDL attributes are preserved through graph capture and cloning.

`ml_chest_runtime` builds one `sm_120f` family cubin (`CUDA_ARCHITECTURES=120f-real`,
CUDA 12.9 or newer), which runs on every compute capability 12.x device: RTX PRO
Blackwell (`sm_120`, tested) and DGX Spark / GB10 (`sm_121`, built but not run on
hardware). Its CMake gate requires a `120` or `121` entry (`120`, `120a`, `120f`, `121`,
`121a`, `121f`, optional `-real` / `-virtual`) anywhere in the SDK's
`CMAKE_CUDA_ARCHITECTURES` list; lists such as `80-real;90-real;100-real;120-real`
are accepted. A list without a supported entry skips the runtime target with an
explanation. Other SDK targets retain their configured architecture lists.
`MODEL.md` describes the architecture choice, the capacity limits and the gates.

The default build keeps the short-batch chain in one CUDA module with whole-program
compilation; the wide-batch G4 variant is in `model/ml_chest_model_wide.cu`, a
separate module. `ACAR_ML_CHEST_SPLIT_UNITS=ON` splits the kernel families into
separate modules for development, with the latency cost described in `MODEL.md`.
Neither mode enables separable compilation. Debug and RelWithDebInfo builds
include CUDA line information; Release builds include it with `ENABLE_LINE_INFO=ON`.

`model/ml_chest_embedded_weights.cpp` embeds the three files under `model/weights/qat_bucket/`:
`params.bin`, `params.idx`, and `hc_numerics.json`; `ML_CHEST_WEIGHTS_DIR` overrides the
directory. Only `params.bin` uses Git LFS; hydrate it with
`git lfs pull --include='cuPHY/src/cuphy/ml_chest/model/weights/*/params.bin'`.
The chain's file-only loader performs file I/O during initialization:
`model/ml_chest_staged_params.hpp` creates a private directory under `/dev/shm`,
falling back to `/tmp` if directory creation fails, then writes and reads the
embedded pack. The selected location must be writable with enough free space.
No external weight files are required by default; staged files are removed when
initialization returns. No weight loading, allocation or capture is added to
slot execution. `ML_CHEST_PARAMS` can select
a parameter directory during development instead of staging (the shipped index
schema and clamp recipe are required; incompatible packs are rejected at load).

The chain plans its launch geometry for the SMs of the CUDA context it is loaded in
(the device's, an MPS execution-affinity SM count, or a green context's partition).
`ML_CHEST_SM_LIMIT=<n>` (tests only) lowers that to `min(n, context SMs)`, e.g. 48 to
exercise the DGX Spark grid on a larger GPU.

Early HARQ uses compact first-occasion selections. Early and full-slot graphs
share model buffers and therefore execute in the existing PUSCH phase order.
Front-loaded-DMRS processing and rejected groups retain MMSE fallback.

## Imported Core Surface

`model/third_party/core/` retains generic upstream tensor, layout and MMA helpers
beyond those used by the deployed chain. Their presence preserves the import
surface; it does not advertise unused helper APIs as locally supported SDK
features. The supported integration is the model and runtime contract described
here, not every retained generic template or operation. `MODEL.md` documents
provenance; git history records the imported code and subsequent integration fixes.
