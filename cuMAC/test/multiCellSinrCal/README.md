# test_multiCellSinrCal

Unit tests for `cumac::multiCellSinrCal`
(`src/tools/multiCellSinrCal.cu`): the GPU post-equalizer SINR calculator,
five kernels — `multiCellSinrCalKernel_noPrdMmseIrc_cm` / `_rm` (DL, no
precoding, column- / row-major channel access),
`multiCellSinrCalKernel_svdPrdMmseIrc_cm` (DL, SVD precoding),
`multiCellSinrCalKernel_svdPrdMmse_UL` (UL), and
`multiCellWideBandSinrCalKernel` (wideband, reached only via
`setup_wbSinr()`).

**Outputs under test** (both floating point):

| Output | Type | Contract |
|---|---|---|
| `postEqSinr[u][l][g]` | `float` | post-equalizer SINR of UE `u`, layer `l`, PRG `g` — linear scale |
| `wbSinr[u][l]` | `float` | wideband SINR — the mean of that UE/layer's per-PRG SINRs |

## Test objectives

1. Verify all seven `kernelSelect()` outcomes: the four launchable kernels
   plus the three rejected configurations (DL + SVD precoding + row-major,
   DL + invalid precoding scheme, UL + no precoding), which print an error
   and return without configuring a launch.
2. Verify the wideband entry point `setup_wbSinr()` and its contract that
   `wbSinr` equals the arithmetic mean of the per-PRG `postEqSinr`.
3. Verify the MMSE-IRC SINR value itself against a closed-form expectation
   on inputs where the algebra is exactly solvable.
4. Verify the per-cell association filter, the multi-round UE batching
   (`nMaxUeSinrCalPerRnd`), and cross-cell interference accumulation.
5. Verify SINR responds monotonically to the noise variance `sigmaSqrd`.
6. Verify grid sizing from a minimal single-cell/single-PRG configuration
   up to a stress grid, and the `debugLog()` path.

## Test design

26 fixture-based cases:

| Test group | Cases | Intent |
|---|---|---|
| Dispatch | `DispatchDlNoPrd{ColMajor,RowMajor}ExactSinr`, `DispatchDlSvdPrdColMajorExactSinr`, `DispatchUlSvdPrdExactSinr` | the four launchable kernels, each with an exact SINR check |
| Rejections | `DispatchDlSvdPrdRowMajorRejected`, `DispatchDlInvalidPrecodingRejected`, `DispatchUlNoPrdRejected` | the three error-return paths; outputs must stay at their sentinels |
| Wideband | `WidebandSinrEqualsPrgMean`, `WidebandSingleUe`, `WidebandMultiBlockGrid`, `WidebandZeroActiveSetupOnly` | the mean contract, tail thread block, multi-block grid, zero-UE corner |
| Association / batching | `NoPrdCm{AllAssociated,MixedAssociation,EmptyCell,MultiRound}`, `NoPrdRmMultiRound`, `SvdPrdCmMultiRound`, `UlSvd{MixedAssociation,MultiRound}` | filter and `nMaxUeSinrCalPerRnd` batching on every kernel |
| Interference | `NoPrdCmCrossCellInterference`, `NoPrdRmCrossCellInterference`, `SvdPrdCmCrossCellInterference` | self-cell exclusion + interference accumulation |
| Physics | `NoPrdCmSinrMonotonicWithNoise` | SINR decreases as `sigmaSqrd` rises |
| Scale / misc | `MultiCellMinimalGrid`, `MultiCellStressGrid`, `DebugLogWritesSinrFile` | grid extremes and the debug dump |

## Test framework and flow

The suite follows the common fixture flow described in
[`test/README.md`](../README.md#test-framework-and-flow). The
suite-specific part is the verdict stage — **no CPU reference exists for
this module**, so the oracle is closed-form algebra on deliberately
solvable inputs:

```mermaid
flowchart TD
    A["seed identity / orthonormal channels,<br/>zero cross-cell interference"] --> B["run kernel, sync, D2H postEqSinr"]
    B --> C["expectExactSinr:<br/>EXPECT_NEAR(sinr, 1/sigmaSqrd, 1e-3 relative)"]
    D["seed interfering cells"] --> E["run; assert SINR strictly below<br/>the interference-free value"]
    F["two runs differing only in sigmaSqrd"] --> G["assert SINR strictly decreases"]
    H["narrowband run then setup_wbSinr()"] --> I["EXPECT_NEAR(wbSinr, mean(postEqSinr), 1e-4)"]
    B --> J["sentinel: unassociated UEs and<br/>rejected configs keep their seeded values"]
```

## Correctness criteria

### How correctness is judged

1. **Closed-form SINR check.** The four dispatch tests seed an identity (or
   orthonormal) channel with no cross-cell interference. Under MMSE-IRC the
   post-equalizer SINR then collapses analytically to `1 / sigmaSqrd`, and
   the test asserts that with `EXPECT_NEAR(..., 1e-3 * expected)` — a
   *relative* tolerance, so the check keeps its strength across magnitudes.
2. **Wideband mean contract.** `WidebandSinrEqualsPrgMean` runs a
   narrowband pass, computes the per-PRG mean on the host, then runs
   `setup_wbSinr()` and asserts `EXPECT_NEAR(wbSinr, mean, 1e-4)`. This is
   an exact algebraic identity, not an approximation.
3. **Interference direction.** With interfering cells seeded, the SINR must
   be strictly *below* the interference-free value — an inequality that
   holds regardless of the exact interference algebra, so it stays valid
   without hand-computing the full IRC covariance.
4. **Monotonicity in noise.** Two runs identical except for `sigmaSqrd`
   must produce strictly decreasing SINR. This checks the noise term is
   wired into the denominator with the right sign, which a
   single-point numeric check cannot distinguish from a coincidence.
5. **Rejected-dispatch sentinels.** For the three error-return paths the
   test calls `setup()` and then verifies the output buffers still hold
   their pre-seeded sentinel — proving `run()` launched nothing. (These
   scenarios deliberately do *not* call `run()`, which would dereference an
   unconfigured kernel pointer.)
6. **Association sentinels.** UEs not associated to a cell must retain
   their seeded values.

### Verdict rationale

This module combines verdict rules 4 and 5 of
[`test/README.md`](../README.md#correctness-verdict-methodology)
(*float contract output → `EXPECT_NEAR` with a physically justified
tolerance*, layered with invariants):

- **The output is a genuine float contract**, so rule 4 applies: a
  tolerance is required, and it must be justified rather than tuned. The
  `1e-3` relative bound on the SINR checks is set by fp32 accumulation over
  the Gram-matrix and inverse steps; `1e-4` on the wideband mean is tighter
  because that path is a single-pass average with far less accumulation.
- **No CPU reference exists**, and writing one would mean re-implementing
  the MMSE-IRC covariance inverse in the test — the same objection as in
  `multiCellBeamform`.
- **The escape from that is input design.** Rather than accept "any finite
  number", the suite seeds channels for which the SINR has a closed form
  (`1 / sigmaSqrd`), turning an unverifiable float into an exactly known
  one. That is what makes rule 4 usable here at full strength.
- **Directional checks cover what the closed form cannot.** Interference
  and noise monotonicity are asserted as strict inequalities, which remain
  valid on inputs too complex to solve by hand and catch sign or wiring
  errors that a single well-chosen point would not.
