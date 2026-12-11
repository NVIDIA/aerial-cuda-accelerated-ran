# Channel-estimation interface example

Run from the aerial_lls project directory with aerial_lls installed:

```bash
python -m ml.chest.example.generate --device cuda:0 --output-dir vectors/7201-custom
```

Or pass the function directly:

```python
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_pusch
from ml.chest.example.generate import estimate

artifacts = gen_ml_tv_pusch(
    7201,
    channel_estimator=estimate,
    output_dir="vectors/7201-custom",
    device="cuda:0",
)
```

`generate.py` defines a small nearest-neighbor pilot interpolator and generates
an existing case through aerial_lls's normal UE/gNB/FAPI HDF5 writers. This example
shows the callable interface; it needs no trained model, weights, vendor code,
or golden fixture. It is not an accuracy benchmark for channel estimation.

Files are written under `vectors/7201-custom/GPU_test_input/`, with a
`generation.json` sidecar identifying the replacement. The numeric case ID,
case parameters, and seed come from the existing catalog. No YAML change or
new algorithm number is required.

To try your own estimator, copy this directory and replace `estimate` in
`generate.py`. You can also pass a model's bound `estimate` method through the
same argument, without inheriting from an aerial_lls base class. Keep any model-specific
code and assets alongside your own example, outside `src/`.

The [interface documentation](../../../docs/channel_estimation_interface.md) defines
the LS input, physical output scale, tensor layout, supported cases, and explicit
error behavior. The optional learned-model implementation is supplied separately
from this interface example.
