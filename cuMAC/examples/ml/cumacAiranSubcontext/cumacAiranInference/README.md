# cumacAiranInference

Slot-based model inference for cuMAC AI-RAN workloads: library `cumac_airan_inference`, namespace `cumac_ml::airan`.

- A bounded ring of slots in flight, with typed leases and tickets.
- An I/O arena that the CPU and the GPU share, in one of three modes.
- One prebuilt CUDA graph per ring entry, and no allocation on the slot path.
- Two engines behind one interface: a direct CUDA engine (FP16 tensor cores) and TensorRT.

Every call returns a typed `Status`. Nothing aborts. The subcontext's model kind `airan_inference`
(`../../airanInferenceWorkload.h`) runs the module inside `cumacAiranSubcontext`. In `cubb_gpu_test_bench` GPU-sharing
runs, `cumac_options.airan.model_kind: airan_inference` selects it, with `inference_backend` and `io_mode` (see
`testBenches/perf/cubb_gpu_test_config.yaml`).

## Slot lifecycle

```text
initialize(config, spec)                 once: arena, ring, engine, graphs (blocks)
per slot:
  acquire(slotId, &view)                 lease a ring entry; BUSY when every entry is in flight
  fill view.header->numRows, deadlineMonoNs (0 = none), view.rows[r], view.tensors[i].extent[0] = numRows
  writeInput(lease, view.inputs[i], src, bytes)   once per input tensor
  setup(lease)                           validate and freeze the metadata
  run(lease)                             Accepted: a ticket; Rejected: cancel(lease)
  collect(ticket, &result)               NOT_READY, READY, EXPIRED or FAILED; polls the slot without waiting for
                                         its GPU work, but in IoMode::Device its result transfer blocks
  release(ticket) or expire(ticket)
close()                                  drain the stream and free everything (blocks); frees nothing if the drain fails
```

One owner thread makes every call; the class is not thread-safe. The slots run on a stream that the session owns, or on
the caller's stream (`StreamMode::CallerOwned`, for example a stream of a Green Context). A CUDA fault quarantines the ring
entry and stops admission: then `close()` and `initialize()` again.

## Inputs and outputs

- A model has 1 to 4 input tensors and 1 to 4 output tensors (`TensorSpec`), each `[rows, width]` in FP16 or FP32.
- The model always runs at the session's row capacity. The first `numRows` rows of a slot carry data.
- Each row has a `RowRecord` (`contextId`, `generation`, `groupId`, `flags`). A row without `ROW_FLAG_ACTIVE` gets the
  status `Inactive` and no argmax.
- The result block of a slot holds a `ResultHeader`, one `RowResult` per row and the output tensors.
  - A `RowResult` echoes the row's identifiers.
  - It carries the argmax of one output tensor (`ModelSpec::argmaxOutput`; lowest index on ties).
  - It carries a status: `Ok`, `Inactive`, `NonFiniteInput` or `NonFiniteOutput`.
- The slot layout (`airanAbi.h`) is fixed-width and uses byte offsets, not pointers. `collect()` validates every result
  against the slot it belongs to.

## I/O modes

| `IoMode` | Arena | CPU access |
|---|---|---|
| `GdrCopy` | device memory mapped into the CPU with GDRCopy | direct; libgdrapi is loaded at run time |
| `PinnedHost` | one page-locked host buffer and a device mirror | copy kernels in the slot's graph |
| `Device` | device memory | synchronous CUDA copies in `writeInput()`, `run()` and `collect()` |

`GdrCopy` needs the `gdrapi.h` header at build time (`GDRCOPY_HOME` or `/usr/local/gdrcopy`). The library loads
`libgdrapi.so.2`, `libgdrapi.so` or the library found at build time. Without the header the mode reports
`UNSUPPORTED_PROFILE`. `-DACAR_AIRAN_REQUIRE_GDRCOPY=ON` makes a missing header a configure error.

## Engines

| `Backend` | Models | Notes |
|---|---|---|
| `CudaKernel` | MLP files | FP16 weights and activations, FP32 accumulation (`mma.sync`), LayerNorm in FP32; compute capability 8.0 or newer |
| `TensorRt` | `.onnx` and MLP files (built at load), serialized engines (`.engine`, `.plan`, `.trt`) | one execution context per ring entry; built engines are cached |

The engine cache is next to the model or in `ModelSpec::engineCacheDir`. Its file names hold the model's SHA-256, the
rows, the precision, the tensor types and the TensorRT version. `ModelSpec::sha256` pins the model file.

The CUDA engine runs a model in one of two ways (`ModelSpec::cudaPath`; the default `Auto` picks the fused kernel when
the model fits it):

- **Fused kernel:** one launch per slot, one thread block per 16 rows. The block stages every layer's weights and
  parameters in shared memory with `cp.async`, keeps the activations on chip, reads tensor-core operands with
  `ldmatrix`, computes LayerNorms from registers and writes the result block itself, so the slot needs no separate
  result kernel. It needs every layer to have at most 1024 outputs, and the FP16 weights plus two 16-row activation
  tiles to fit in the shared memory of one block: 163 KB on A100, 227 KB on H100 and GH200, 99 KB on compute capability
  12.0 GPUs such as RTX PRO Blackwell. That is roughly 40,000 to 100,000 parameters, depending on the GPU.
- **Per-layer kernels:** a conversion kernel, one kernel per layer and per LayerNorm with the activations in device
  memory, then the result kernel. Used for larger models.

`bench_cumacAiranInference` (built with the tests) measures the GPU time of a slot on TensorRT and on both CUDA paths for
a few synthetic models; run it on an otherwise idle GPU:

```bash
./build.$(arch)/cuMAC/examples/ml/cumacAiranSubcontext/cumacAiranInference/test/bench_cumacAiranInference -g 0 -r 16,24,100
```

## Model files

An MLP file (`airanMlp.h`) is a stack of `y = act(W x + b)` layers. A layer can apply a LayerNorm before its activation,
as `torch.nn.LayerNorm`. The activations are none, ReLU and SiLU. Both engines run the same file.

To produce MLP files:

- `airan_mlp.py` writes, reads and evaluates MLP files with NumPy.
- `../../trtEngine/gen_models.py` writes `<name>.mlp` next to a generated benchmark model when MLP emission is enabled
  (not with `--no-mlp` or `emit_mlp: false`) and the model fits the format (not with `obs_normalize: true`).
- `makeSyntheticMlp()` and `writeMlpFile()` create seeded test models in C++.

## Build and test

```bash
cmake --build build.$(arch) --target cumac_airan_inference test_cumacAiranInference cumacAiranSubcontext
ctest --test-dir build.$(arch) -R "test_cumacAiranInference|test_airan_mlp_py|cumacAiranSubcontext_inference" --output-on-failure
```

- `test_cumacAiranInference` is the GoogleTest suite: layout, I/O plan, ring, arenas with fake memory, MLP files, the
  CUDA engine's fused and per-layer kernels against a CPU reference and each other, and sessions on both engines (both
  CUDA paths) in every I/O mode. The GPU cases skip without a suitable CUDA device.
- `test_airan_mlp_py` tests `airan_mlp.py`. It skips without NumPy.
- `cumacAiranSubcontext_inference_*` run the subcontext with both engines at 16 and 100 rows in every I/O mode. Each
  checks a synthetic model against a CPU reference. A case that the platform cannot run skips: no CUDA device, GDRCopy
  unusable, or compute capability below 8.0 for the CUDA engine.

## Limits

| Limit | Value |
|---|---|
| Input and output tensors of a model | 4 each (`MAX_TENSORS`) |
| Rows of a slot | 4096 (`MAX_ROWS`) |
| Slots in flight | 64 (`MAX_RING_DEPTH`) |
| Values per row of a tensor | 65536 (`MAX_TENSOR_WIDTH`) |
| MLP layers and width | 16 layers (`MLP_MAX_LAYERS`), 4096 values (`MLP_MAX_WIDTH`) |
| CUDA engine tensors | one input, one output |
| CUDA engine fused kernel | layers of at most 1024 outputs whose weights fit in the shared memory of one block |
