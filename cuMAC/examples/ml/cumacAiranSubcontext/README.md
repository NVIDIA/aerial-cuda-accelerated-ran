# cumacAiranSubcontext unit test

Stand-alone test of `cumac_ml::cumacAiranSubcontext` (see the guide PDF in this directory). It runs the subcontext
through the cuMAC test worker's lifecycle (construct one pipe per MAC slot from an H5 test vector (TV), `setup()`, `run()`,
per-call GPU timing), the same lifecycle `cubb_gpu_test_bench` uses for its cuPHY + cuMAC GPU-sharing runs.

## Workloads

The subcontext owns one model-inference workload (`airanWorkload.h`), chosen by the TV's `modelKind`:

| `modelKind` | Workload |
|---|---|
| (absent) | one `trtEngine` model (FP32 in, FP32 out) built from the TV's model file (`.onnx`, `.engine`/`.trt`/`.plan`, or `.pt`) |
| `airan_inference` | the slot-based `cumacAiranInference` module (`cumacAiranInference/README.md`, `../airanInferenceWorkload.h`) with its direct CUDA or TensorRT engine |
| any other | the workload registered for that kind with `registerAiranWorkload()` |

For `airan_inference` the TV's `inferenceBackend` selects the engine (`cuda` or `tensorrt`, the default). The
subcontext's `ioMode` argument selects the I/O mode (`host`, the default, `device` or `gdr`). Each `run()` is one slot
of the TV's batch size. The results of completed slots are collected without waiting for the GPU.

## Run

```bash
# build (inside the Aerial container)
cmake --build build.<arch> --target cumacAiranSubcontext

./cumacAiranSubcontext -c infConfig.yaml -g 0 -s 4          # trtEngine workload of the config's model
./cumacAiranSubcontext -b cuda -i host -B 100               # airan_inference on a synthetic model
./cumacAiranSubcontext -c <name>.infConfig.yaml -b tensorrt -m <name>.mlp   # a model of trtEngine/gen_models.py
```

The test authors a TV from `infConfig.yaml` (`airanTvParamsFromInfConfig()`, `createAiranTv()`), builds the pipes from it,
times them and checks that the output is finite. With `-b` it runs model kind `airan_inference`. By default the model is
a synthetic multilayer perceptron (Linear, SiLU, Linear, LayerNorm, SiLU, Linear; 100 inputs, two hidden layers of 128,
20 outputs) written next to the TV; it is small enough for the CUDA engine's fused kernel. The test checks each row's
status and argmax, and checks the output against a CPU reference when the model is a multilayer perceptron file.

| Option | Meaning |
|---|---|
| `-c` | `infConfig.yaml` (default: `./infConfig.yaml`, then next to the binary, then the one in `examples/ml`) |
| `-t` | path of the generated TV (default `./airan_unit_tv.h5`) |
| `-g` | GPU index (overrides `runtime.gpuId`) |
| `-s` | number of pipes (MAC slots), default 4 |
| `-n` | timing iterations (default `latency.timingIters`) |
| `-b` | run model kind `airan_inference` with engine `cuda` or `tensorrt` |
| `-i` | I/O mode of `-b`: `host` (default), `device` or `gdr` |
| `-B` | rows per slot of `-b` (default: the config's batch size) |
| `-m` | model of `-b`: a multilayer perceptron file, or for `tensorrt` an ONNX or engine file with the config's tensor names and widths (default: the synthetic model) |
| `-k` | exit with code 77 (skip) when the platform cannot run the configuration |

## CTests

`cumacAiranSubcontext_inference_{cuda,tensorrt}_b{16,100}_{device,host,gdr}` run `-b` with both engines at 16 and 100
rows in every I/O mode, with `-k`. A case skips without a CUDA device, when GDRCopy is unusable (`gdr`), or on a GPU
below compute capability 8.0 (`cuda`).

```bash
ctest --test-dir build.<arch> -R cumacAiranSubcontext_inference -j4 --output-on-failure
```
