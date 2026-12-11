# BFW callable interface

Pass a plain function or bound method to replace coefficient generation.
With no callable, aerial_lls uses its existing classical BFW behavior. The
caller owns model construction and reuse; aerial_lls loads no weights and
invokes no native cuPHY model.

## Coefficient contract

```python
import torch
from aerial_lls.bfw import BfwCaseConfig, BfwGroupConfig


def estimate(
    channel: torch.Tensor, *, config: BfwCaseConfig, group: BfwGroupConfig
) -> torch.Tensor:
    # channel: [PRG, antenna, layer], complex, without conjugation
    return normalized_coefficients  # [antenna, layer, PRG]
```

Treat the input and configuration as read-only. Preserve dtype and device;
strided outputs are allowed. aerial_lls validates type, shape, dtype, device,
finiteness and power normalization, applies its existing coefficient projection,
checks finiteness and positive power for every layer/PRG again, and copies the
result to owned workspace. A layer erased by quantization is rejected before
export. Exceptions propagate. The callable applies independently to DL MU groups.
SU and UL groups retain the existing classical computation.

Before projection, each active layer must have positive power in every PRG.
Coefficients must satisfy `config.power_normalization_algorithm` independently
for each PRG: algorithm 0 requires unit total power (unit Frobenius norm);
algorithm 1 requires equal layer powers and unit peak antenna power.
Power comparisons use a relative tolerance of `1e-4` with no absolute tolerance
to accommodate FP32 reduction error. Invalid outputs are rejected without
rescaling or modifying the callback's tensor.

## Generate a variant

From `simulators/lls/` inside the Aerial container:

```bash
uv sync --locked --extra dev
uv run --no-sync python -m ml.bf.example.generate --device cpu --output-dir /tmp/bfw-example
```

The [minimal example](../ml/bf/example/README.md) implements regularized ZF
using Torch linear algebra. It needs no trained model or model artifacts.

```python
from ml.bf.example.generate import estimate
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_bfw

artifacts = gen_ml_tv_bfw(
    9054, beamformer=estimate, device="cpu", output_dir="vectors/9054-custom"
)
```

`BfwCasePlan(..., beamformer=estimate)` exposes the same coefficient contract.
The generator owns custom plan setup; catalog APIs and configuration defaults
are unchanged. A typed `configuration` passed to `gen_ml_tv_bfw` can supply
group ownership, geometry, target SNR and explicit acceptance criteria.
Dependency-backed cases need `estimates` or `dependency_tv_dir`.

Generation uses the catalog seed and existing channel gathering, coefficient
projection, compression and BFW/FAPI HDF5 writers. Custom generation reports
quality without enforcing the classical minimum-SINR gate unless an explicit
configuration is supplied; it does not rewrite the case's acceptance settings.
A learned model is responsible for its own input constraints.

Outputs are the standard `GPU_test_input/TVnr_<case>_BFW_gNB_CUPHY_s0.h5`
and `TVnr_<case>_gNB_FAPI_s0.h5`. Coefficients from the selected beamformer
occupy the existing `bfwBuf*` and `bfwCompBuf*` datasets. Custom generation also
appends one uncompressed learned DL MU reference per group as
`bfwMlUeGrp<group>`, matching the complex dtype, layout and values of `bfwBuf<group>`.
For MI validation, reference MI uses those uncompressed weights;
received MI uses decompressed CUDA weights with the same channel inputs,
UE/layer mapping and PRG allocation. The allowed relative MI loss is at most 1%.
SU and UL groups have no additional learned reference dataset. No additional
classical BFW pass is performed.
`generation.json` records case identity, output
variant name and callable name. Another case's output directory is rejected
before execution; successful same-case baseline regeneration clears the sidecar.
The ordinary multi-case GenTV CLI remains classical.

Models can read existing `BfwGroupConfig.target_snr_db` values or carry their
own settings. The existing catalog SNR resolution and CLI behavior are unchanged.

Custom coefficient callables require prepared execution and reject forced
CUDA graph execution. Model selection and native cuPHY comparison remain
responsibilities of the caller and separate TV consumer.

## Validate the interface

```bash
uv run --no-sync pytest tests/integration/ml_bfw/test_callable_interface.py tests/integration/ml_bfw/test_example.py
```

These tests run independently of optional learned-model packages.
