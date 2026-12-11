# Replace the PUSCH channel estimator

Use an existing case ID and pass an estimate function to generate a derived test
vector. No aerial_lls source edit, YAML file, or new algorithm number is required.
From an installed aerial_lls environment, this is a complete deterministic example:

```python
import math
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_pusch


def estimate(pilots, *, config):
    # A small nearest-neighbor example, not a learned estimator.
    output = pilots.new_zeros(
        (pilots.shape[2], pilots.shape[1], config.carrier.subcarriers)
    )
    first = 12 * (config.allocation.start_prb_one_based - 1)
    band = pilots.permute(2, 1, 0).repeat_interleave(2, dim=-1)
    scale = 1 if config.dmrs.cdm_groups_without_data == 1 else 1 / math.sqrt(2)
    output[..., first : first + band.shape[-1]] = band * scale
    return output


gen_ml_tv_pusch(7201, channel_estimator=estimate, output_dir="vectors/7201-custom")
```

The helper returns the existing `PuschTvArtifacts` object containing the written
paths. Files are under `vectors/7201-custom/GPU_test_input/`. The base case ID
and normal UE/gNB/FAPI HDF5 schema remain unchanged; the directory names the
variant. Reuse the same catalog case to keep its seed, payload, and radio inputs.
Calling the helper without `channel_estimator` runs the configured built-in path.

## Callable contract

```python
estimate(ls_pilots, *, config) -> torch.Tensor | None
```

- `ls_pilots`: complex `[6 * n_prb, n_layers, n_rx]`, after DMRS descrambling and
  OCC combination, for one DMRS position. Treat this input as read-only.
- `config`: the existing resolved `PuschCaseConfig`, with `dmrs.symbols` scoped
  to that position. It supplies allocation, DMRS ports, antenna counts, and
  receiver parameters. PRB starts and DMRS ports use their existing one-based
  conventions; `dmrs.configuration_type == 0` denotes type-1 DMRS internally.
- Return complex `[n_rx, n_layers, n_subcarriers]`, with the same dtype/device as
  the pilots. Return the physical channel scale expected by the equalizer,
  including model-specific LS normalization/denormalization. Allocate the output
  for the whole carrier, placing the estimate at
  `12 * (config.allocation.start_prb_one_based - 1)` and filling zeros outside
  its `12 * config.allocation.rb_size` tones.
- Return finite values. Each position's returned tensor must remain valid while
  the receiver uses it; do not overwrite an earlier result through reused scratch
  storage. aerial_lls checks shape, dtype, device, finiteness, and allocation padding.

The replacement takes precedence over the built-in selector. aerial_lls retains LS
extraction and shared r0/r1 reporting, then uses the returned estimate directly.
Conventional delay estimation/correction is bypassed and its reported delay is
zero. When sharing moments across DMRS positions, aerial_lls reuses each custom
estimate without invoking it again.

Choose any existing PUSCH GenTV case ID: single-UE, multi-UE, single-UE HARQ,
multi-UE HARQ, or persistent multi-slot workflows. No model-specific case list
or new catalog entry is needed. Custom tensors require type-1, maxLength-1 DMRS
without transform precoding or per-PRG estimation. Multiple DMRS positions are
supported. In multi-UE cases the callback replaces every
PDU's estimator and the joint estimator of each multi-PDU UE group; in HARQ
and persistent workflows it applies to every transmission or slot.

A model handles its own configuration limits inside `estimate`. Return `None`
to select the configured built-in estimator for that position; the receiver
then uses it for subsequent calls and shared-moment recalculation. Returning a
tensor replaces that position's estimate. Exceptions stop generation. This
keeps one callback and requires no separate support-check method or argument.
A valid custom estimate does not guarantee decode success.

Custom callbacks execute through the prepared Python receiver path. They need
not support CUDA graph capture. Ordinary built-in generation keeps its graph
behavior; explicitly requesting graph execution with a custom plan is rejected.
The generation helper defaults to `device="cuda:0"`; pass the same explicit device
to your model and helper. Model loading and mutable model state belong to the
user's implementation.

## Passing a model method

A class is optional. If your model already defines an `estimate` method, pass it:

```python
model = MyEstimator(...)  # Your class; no aerial_lls base class is needed.
gen_ml_tv_pusch(
    case_id,  # Any caller-selected existing PUSCH GenTV case.
    channel_estimator=model.estimate,
    output_dir=f"vectors/{case_id}-ML",
    device="cuda:0",
)
```

Keep each generated variant in its own output directory. The base case ID,
catalog configuration, seed and radio inputs remain under the ordinary case
workflow. Different models can support different allocations, antennas or DMRS
layouts; return None for a built-in estimate, or raise to require model coverage.

The runnable [interface example](../ml/chest/example/README.md) defines a small
estimate function directly in `generate.py`. It needs no trained model, weights,
vendor code, or golden fixture. Copy that directory to try another implementation.
Learned model implementations and their assets can be supplied separately under
`ml/`, outside `src/` and the installed aerial_lls wheel; see
[`ml/chest/airan`](../ml/chest/airan/README.md) for a learned
model that handles its routing limits inside `estimate`.

## Configuration and identification

Custom runs write `generation.json` at the output root, recording the numeric
base case, variant directory name, callable module/qualified name, and
`channel_estimator_outcomes` for each invocation (UE/group, slot, DMRS symbols,
layer count, custom/built-in choice and configured fallback selector).
`workflow_slot_index` is the zero-based execution ordinal; the separate carrier
`slot_index` and optional `frame_slot_index` retain their configured meanings.
Execution ordinals distinguish persistent slots even when carrier slots repeat.
The sidecar identifies the Python replacement; it is not a checkpoint digest or
a complete reproduction manifest. Keep model provenance and settings with your example.
A later baseline run of the same case removes the custom sidecar after replacing
the vectors. Use a separate output root for a different custom case; aerial_lls rejects
that conflict before generation to preserve the existing case identity.

The helper reuses the existing catalog configuration and leaves native HDF5
selector fields unchanged. The sidecar records that a Python replacement was
used. cuPHY selects and loads its corresponding model independently. No native
model selector is inferred from a Python function, and no new YAML schema is
introduced. If your model reads configuration, it can live alongside the example
or at an explicit external path; it need not be installed inside aerial_lls source.
