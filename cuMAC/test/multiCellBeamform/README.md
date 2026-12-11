# test_multiCellBeamform

Unit tests for `cumac::multiCellBeamform`
(`src/64T64R/multiCellBeamform.cu`): the GPU regularized zero-forcing (RZF)
beamformer for 64T64R DL, single kernel
`multiCellBeamformKernel_rzf_dl`, plus the constructor's four
configuration guards.

**Outputs under test:**

| Output | Type | Contract |
|---|---|---|
| `prdMat` | `cuComplex[]` | per-PRG RZF precoding matrix (`nBsAnt × nLayersGrp`) for each scheduled group |
| `beamformGainCurrTx[u]` | `float` | wideband beamforming gain achieved by UE `u` |
| `bfGainPrgCurrTx[u][g]` | `float` | per-PRG beamforming gain |

## Test objectives

1. Verify all four constructor guards reject their invalid configuration
   with `std::runtime_error` and without allocating or launching:
   `nBsAnt == 4` (4T4R unsupported), `allocType == 0`, `dlSchInd == 0` (UL
   unsupported), and `bfPowAllocScheme ∉ {0, 1}`.
2. Verify both power-allocation schemes (`bfPowAllocScheme` 0 and 1)
   execute and produce demonstrably different gains.
3. Verify the SRS-availability branch: UEs with a valid SRS estimate take
   the RZF path (`beamformFeasible == 1`); UEs whose `srsUeMap` entry is
   `-1` take the SU-MIMO identity-fallback path.
4. Verify the layer-count domain — zero layers, one layer, and the maximum
   `maxNumLayerPerGrpDL_` — including the Gauss-Jordan matrix inverse that
   only runs for multi-layer groups.
5. Verify the scheduler-input guards: empty UE slots (`0xFFFF`), PRGs
   inside vs outside a UE's `allocSol` range, and matching vs mismatching
   `ueOrderInGrp`.
6. Verify multi-cell grids from the minimum to a large configuration.

## Test design

26 fixture-based cases:

| Test group | Cases | Intent |
|---|---|---|
| Constructor guards | `CtorThrow4T4R`, `CtorThrowAllocType0`, `CtorThrowUL`, `CtorThrowInvalidBfPowScheme` | each of the four rejects, no launch |
| Power schemes | `KernelBfPowScheme0{Minimal,MultiLayer,MultiCell}`, `KernelBfPowScheme1{Minimal,MultiLayer}`, `BfPowSchemesDiffer` | both branches, plus a differential check that they are not aliases |
| SRS availability | `SuMimoWithSrs`, `SuMimoWithoutSrs`, `MixedSrsAndNoSrs` | RZF path, identity-fallback path, and both in one launch |
| Layer domain | `ZeroLayersGroup`, `SingleLayerGroup`, `MaxLayersGroup`, `WideUeGroup`, `KernelGaussJordanFull` | including a well-conditioned Gram matrix that drives the full inverse |
| Scheduler inputs | `EmptyUeSlot`, `AllUeSlotsEmpty`, `RbgInsideAndOutsideAlloc`, `UeOrderMatch`, `UeOrderMismatch` | every guard on the scheduler-supplied arrays |
| Scale | `MultiCellMinimal`, `MultiCellTypical`, `MultiCellLarge` | grid sizing |

## Test framework and flow

The suite follows the common fixture flow described in
[`test/README.md`](../README.md#test-framework-and-flow). The
suite-specific part is the verdict stage — **no CPU reference exists for
this module**, so correctness is judged by numerical health plus
scheme-specific physical properties:

```mermaid
flowchart TD
    A["run kernel, sync, D2H<br/>prdMat + beamformGainCurrTx + bfGainPrgCurrTx"] --> B["allFinite:<br/>no NaN / Inf anywhere in the outputs"]
    A --> C["anyNonZero:<br/>the kernel actually wrote precoding weights<br/>(anti-vacuous guard)"]
    A --> D["gain sanity:<br/>every gain finite and non-negative"]
    A --> E["scheme 0: per-layer power equal within tolerance<br/>scheme 1: per-layer power may vary, total bounded"]
    A --> F["sentinel:<br/>empty slots / out-of-alloc PRGs untouched"]
    A --> G["BfPowSchemesDiffer:<br/>same inputs, two schemes -> different gains"]
```

## Correctness criteria

### How correctness is judged

1. **Numerical health (`allFinite`)**: every element of `prdMat` and every
   gain must be finite. A singular Gram matrix, an unguarded division, or
   an uninitialised shared-memory read all surface here as NaN/Inf.
2. **Anti-vacuous guard (`anyNonZero`)**: at least one precoding weight
   must be non-zero wherever the kernel reached an active UE. Without this
   a kernel that launched but wrote nothing would satisfy every other check.
3. **Scheme-specific physical property**: for `bfPowAllocScheme == 0` the
   per-layer transmit powers must be equal within float tolerance (that is
   what equal-power allocation *means*); for scheme 1 they may differ but
   the total is bounded. This is the closest thing to a functional
   assertion available without an oracle.
4. **Differential dispatch check** (`BfPowSchemesDiffer`): the two schemes
   are run on identical inputs and their gain vectors must differ —
   proving the dispatch actually selects different code, not just different
   constants.
5. **Identity-fallback shape**: in the no-SRS case `prdMat` must follow the
   diagonal pattern the fallback writes, distinguishing "took the fallback"
   from "took RZF and happened to produce something finite".
6. **Sentinel checks**: slots and PRGs outside the kernel's contract retain
   their seeded values.
7. **Throw checks**: all four constructor guards via
   `try` / `catch (const std::runtime_error&)`, with the message inspected
   to confirm *which* guard fired — so reordering two guards in production
   would be caught.

### Verdict rationale

This module falls under verdict rule 3 of
[`test/README.md`](../README.md#correctness-verdict-methodology)
(*discrete decision from float metrics → demote exact compare to structural
invariants*), with rule 5 carrying most of the weight:

- **The output is a float matrix, not a discrete decision**, and no CPU
  reference exists. Writing one would mean re-implementing a Gauss-Jordan
  complex matrix inverse in the test — a second implementation of the same
  hard numerical routine, which would test the test rather than the kernel.
- **An `EXPECT_NEAR` against hand-computed RZF weights is not viable**
  either: the weights depend on the inverse of a channel-dependent Gram
  matrix, so a hand expectation would only be tractable for a trivial
  1×1 case that exercises none of the interesting code.
- **Physical properties are the strongest available oracle.** Equal-power
  allocation implies equal per-layer power; a beamformer must not emit
  NaN; the identity fallback has a known shape; two different power
  schemes must produce different results. Together these pin down the
  parts of the contract that a wrong implementation would most plausibly
  violate.
- **The anti-vacuous and sentinel checks close the remaining hole** — they
  are what stop a no-op kernel from passing a suite made of "must be
  finite" assertions.

### Notes on three defensive constructs

Three branch directions in the kernel are not exercisable from a test, and
the suite deliberately does not chase them:

- the `else if (bfPowAllocScheme == 1)` false side — the constructor
  already rejects everything outside `{0, 1}`, so by the time the kernel
  runs the value is one of the two;
- the UE-order search loop's natural exit — `ueOrderInGrp` is a permutation
  by the scheduler's contract, so the inner `break` always fires first.
  Reaching the exit would need a non-permutation input, which makes the
  following `srsUeMap` / `stackedChann` reads go out of bounds;
- the `ns < 256` spin-backoff cap in the grid-wide completion barrier —
  the kernel body drains in a few microseconds, so the waiting block never
  reaches the sixth backoff. The iteration count is set by hardware block
  scheduling, not by any host-settable input.
