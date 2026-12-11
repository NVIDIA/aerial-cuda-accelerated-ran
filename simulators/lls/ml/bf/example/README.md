# BFW interface example

This small regularized-ZF function demonstrates the coefficient callable.
It requires no trained model, weights, manifest or golden fixtures.

From `simulators/lls/` inside the Aerial container, with aerial_lls installed:

```bash
python -m ml.bf.example.generate --device cpu --output-dir /tmp/bfw-example
```

The default case is 9054. An optional positional case ID selects another
catalog case; dependency-backed cases also need `--dependency-tv-dir`.
The output uses the standard BFW/FAPI HDF5 writers and a `generation.json`
sidecar. This is an analytic interface demonstration, not an ML reference.

```python
from ml.bf.example.generate import estimate
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_bfw

gen_ml_tv_bfw(
    9054,
    beamformer=estimate,
    device="cpu",
    output_dir="vectors/9054-custom",
)
```

The callable accepts channels `[PRG, antenna, layer]` and returns normalized
coefficients `[antenna, layer, PRG]` with matching dtype and device. It uses
the group's regularization and the case's power-normalization algorithm.
See [the interface guide](../../../docs/bfw_interface.md) for the full contract.
