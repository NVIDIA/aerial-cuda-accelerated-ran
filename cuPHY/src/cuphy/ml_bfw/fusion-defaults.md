# ML-BFW fusion defaults

The runtime enables the qualified Body, embedding/invariant-feature, input/Gram/Frobenius,
and final Physics/BFP9 fusions by default. Dispatch retains the hardware (compute
capability 12.0, 82 SM), masked-canvas, capacity, subset and output-ownership checks.
Other configurations use the existing implementation. Auto-routing and the public
API are unchanged. AUX remains outside the Body fusion.

## GPU qualification policy

The CC 12.0 / 82-SM gate identifies the currently qualified RTX PRO 4500
Blackwell profile. It is a qualification boundary for these optimizations,
not an algorithmic requirement that beamforming needs exactly 82 SMs. The
fallback implementation remains selected on other devices. Bit-identical
arithmetic within a qualified configuration does not establish correctness or
latency on a different compiler/target binary.

`model/device_policy.h` owns the named hardware profile and qualification
predicate. The model queries its current context's device once at initialization
and passes that policy to Body and Physics. Attribute-query failures fail
initialization rather than substituting 82 SMs. Grid-fullness decisions use the
queried SM count; shape, capacity, precision, subset and output-ownership guards
remain independent requirements. The Gram scalar/WMMA arithmetic reference is
unchanged by this policy refactor.

Qualifying another GPU, such as GH200, requires output parity against its
unfused path, Compute Sanitizer checks, verification of the selected dispatch,
and paired end-to-end latency measurements on the final target binary. Include
uniform/mixed layouts, partial windows, supported capacities and precision
fallbacks. Acceptance is a qualification exercise; it does not inherently
require rewriting the kernels. After acceptance, extend the central profile
policy and its tests. Existing fusion flags cannot bypass this policy, and
kernel/tuning changes are still required if validation exposes a limitation.

The runtime emits one `ML-BFW fusion init` NVLOG record with CC, SM count and
per-feature eligibility reasons. During initialization-time graph capture,
`ML-BFW fusion capture` records the selected Body signature (zero means the
staged path), Body fallback reason, embedding/input fusion and Physics/pack
selection per point/subset. Eligibility at init alone is not evidence that a
particular graph fused. Eager execution may select different shapes per call;
no per-slot diagnostic logging is added.

Configuration is read before allocation and graph capture. Set overrides before
creating the runtime; rebinding an existing instance does not change its graph.
For each flag below, an absent value or the exact string `1` requests fusion;
`0` disables it. Other explicit values also disable it, preserving the existing
flag parser semantics. An enable request does not bypass dispatch guards.

| Override | Fusion |
|---|---|
| `ML_LOCAL_BODY_MEGA_ALL` | Local encoder through FiLM, attention/FFN, heads and mu |
| `ML_BFW_HEMB_INV` | Embedding plus invariant features; qualified Body or uniform rank-two AUX fold |
| `ML_BFW_INPUT_FUSE` | Input adaptation/sanitize, Gram and Frobenius |
| `ML_BFW_PHYS_PACK_FUSED` | Final Physics plus mask/BFP9 |

For model-only measurements, set `ML_BFW_INPUT_FUSE=0` and
`ML_BFW_PHYS_PACK_FUSED=0` before capture. Do not remove a fused I/O node from an
existing graph: it also computes model outputs.

## Sample scheduling

The default uses the baseline bucket/SM sample planner, including its original
stream partitions and Gram/rZF stagger events. No extra masked-canvas schedule is
selected implicitly. Fusion never changes that partition or substitutes a
whole-capacity arithmetic reference for a legacy subset's execution count.

With 82 SMs and batch equal to capacity, the baseline partitions are:

| Bucket | Capacity 136 | Capacity 408 | Capacity 812 |
|---|---|---|---|
| 16 | 136 | 244+164, after rZF | 256+278+278, after Gram |
| 32 | 136 | 408 | 320+492, after Gram |

The region must match the configured default point for legacy splitting.
Baseline-sized fusion dispatch retains the original uniform or masked binding.
Full-body fusion has separate half and FP32 head-fold variants. The latter
reuses the reference small-batch attention, softmax, output heads and FiLM cache
arithmetic, including the intermediate half rounding. It allows the one-cell
native path to fuse the body without changing that arithmetic. This internal
FP32 head-fold does not enable `ML_M3_ACC_FP32` or `ML_M3_REDUCE_FP32`: either
global precision override still disables full-body dispatch and retains all
fallback stages. Uniform rank-two AUX features may use embedding/invariant
fusion when full-body fusion falls back.

The full-body dispatch table is also used at initialization to resolve and load
both stages and their supported full/masked variants. CUDA graph instantiation
and the caller's eager warm-up must finish before the latency-critical phase.
`bind` and `run` do not tune launch shapes or allocate scratch for these variants.

Packing independent samples into one Body CTA is separate from splitting a
graph into subsets. The current internal launch policy is:

| Body arithmetic/layout | Execution window | Samples/CTA | Warps/sample |
|---|---|---|---|
| FP32 head-fold | Any supported window | 1 | 8 |
| Half, N4/packed rank 4 | B=136 | 2 | 8 |
| Half, N4/packed rank 4 | Even B>136 | 2 | 4 |
| Other qualified half paths | Remaining windows | 1 | 8 |

Each sample retains its own attention, softmax and mu reduction. Paired N4 linear
projections share separate rows of one WMMA tile; N8 and N16 keep one sample
per CTA. Packed samples reuse one CTA operand arena for the local and output
projections. Their attention scratch remains disjoint, and the existing CTA
joins separate the lifetimes of these views. The four-warps-per-sample N4 path
also reuses inactive Q scratch for projection partials and the final mu head;
each reuse follows the barrier that retires the preceding readers.
These choices preserve the stream
partitions, stagger events and joins above. Selection is fixed in source and
requires qualification on the final binary; kernel count and individual kernel
duration are diagnostics rather than acceptance criteria.

For capacities 136/408/812, final Physics and BFP9 remain separate kernels.
The masked Physics/pack specialization is retained only on its previously supported
137/411/822 routes; it must not replace a uniform baseline solve. Unsupported
arithmetic signatures fall back without changing the schedule.

Uniform rank-four calls with no reconstruction planes and all native mixed
calls use scalar Physics specializations without unused WMMA scratch or code.
Calls that supply reconstruction planes retain the WMMA fallback. Initialization
preloads the scalar variants; the choice does not change sample packing, buffer
ownership or reduction order.

Scalar K32 Physics uses one sample per CTA only for a complete 136-sample window
in a model configured with capacity 136. A subset of 136 in a larger-capacity
model retains its existing launch. Initialization preloads the uniform rank-four
and both mixed-layout variants. These native one-cell variants require the
qualified SM 120 device with 82 SMs.

The uniform K32 scalar path uses four warps for reconstruction in that complete
136-sample window. The original two warps perform the solve and power reduction,
including the scalar path's original multiply/FMA order. CTA barriers publish
the solve and reconstructed values before each consumer. Mixed layouts retain
their existing scalar reconstruction. Initialization preloads the same uniform
specialization selected at execution time.

The rank-two TF32 path uses four reconstruction warps for the same full native
136-sample window when prestaged channel planes and both FP32 reconstruction
buffers are available. The original two warps perform the solve and replay the
original power-reduction order after reconstruction. The other two warps stage
the channel while the solver runs; a full CTA join publishes those operands
before reconstruction. Initialization preloads both
K16 and K32 variants supported by the model capacity. Other devices, capacities,
subsets and arithmetic overrides retain the previous dispatch. Accumulator
store/reload identity, output parity and sanitizer coverage must be qualified on
the final compiler/target binary before acceptance. Physics sample packing does
not change graph sample partitions.

Experimental canvas maps remain explicit overrides through
`ML_BFW_SAMPLE_SPLIT_PLAN`, `ML_BFW_SAMPLE_SPLIT_CANVAS`,
`ML_BFW_SAMPLE_SPLIT_STAGGER`, or `ML_BFW_SAMPLE_SPLIT_MAP`.
`ML_BFW_SAMPLE_SPLIT_PLAN=off` disables extra scheduling while retaining the
baseline planner. Empty or malformed maps are errors.

For an ablation without these fusions, disable all four fusion flags and disable
extra scheduling as above. This retains the separately applied correctness fixes
and is not a substitute for the original baseline binary.

`ml_bfw_fusion_policy_tests` covers default partitions, explicit overrides,
invalid maps and hardware/route guards without requiring a GPU. Runtime acceptance
also requires output parity, actual dispatch checks and paired latency measurements.
