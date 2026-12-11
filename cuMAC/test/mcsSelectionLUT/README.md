# test_mcsSelectionLUT

Unit tests for `cumac::mcsSelectionLUT`
(`src/4T4R/mcsSelectionLUT.cu`): the GPU look-up-table MCS selector,
kernels `mcsSelSinrRepKernel_type0_cqi`, `mcsSelSinrRepKernel_type0_wbSinr`,
`mcsSelSinrRepKernel_type1_cqi`, `mcsSelSinrRepKernel_type1_wbSinr`, and the
`kernelSelect` dispatch (`allocType` × SINR-source).

**Outputs under test:**

| Output | Type | Contract |
|---|---|---|
| `mcsSelSol[u]` | `int8_t` | MCS index chosen for UE `u`; `-1` = not scheduled |
| `mcsSelSolLastTx[u]` | `int8_t` | on a HARQ re-transmission the previous MCS is reproduced verbatim, never re-derived |

## Test objectives

1. Verify all four kernel dispatch paths (`allocType` 0/1 × CQI-driven /
   wideband-SINR-driven) and both throw paths — the constructor's
   `allocType == 0 && nBsAnt != 4` guard and `kernelSelect`'s invalid
   `allocType`.
2. Verify the CQI input domain end to end: negative CQI (invalid), CQI 0
   (below the lowest usable rank), the normal 1–14 range, and CQI 15 (top
   of the table).
3. Verify the wideband-SINR path including the beamforming-gain input in
   its three states — a valid gain, the sentinel value, and a null pointer
   — plus the SINR saturation cap.
4. Verify HARQ semantics on every kernel: an all-re-TX batch, a mixed
   new-TX / re-TX batch, and re-TX combined with beamforming gain.
5. Verify the not-scheduled contract: UEs with `setSchdUePerCellTTI ==
   0xFFFF` and UEs with an empty PRG allocation both receive `-1`.
6. Verify the 64TR (`nBsAnt == 64`) variants of every reachable
   combination alongside the 4TR ones.

## Test design

41 fixture-based cases, grouped by the axis they exercise:

| Test group | Cases | Intent |
|---|---|---|
| Dispatch / throws | `dispatch_type{0,1}_{cqi,wbSinr}`, `ctor_throw_type0_64TR`, `dispatch_throw_invalid_allocType` | all four kernels plus both validation guards |
| CQI domain | `type{0,1}_cqi_{negative,zero,max}_cqi` | full input domain on both alloc types |
| Wideband SINR | `type{0,1}_wbSinr_lutType1`, `..._sinr_cap` | LUT variant selection and saturation |
| Beamforming gain | `type{0,1}_wbSinr_beamformGain_{valid,sentinel}` | all three gain-pointer states |
| HARQ | `type{0,1}_{cqi,wbSinr}_harq_retx_all`, `type1_wbSinr_harq_mixed`, `..._harq_retx_with_bf` | re-TX reservation on every kernel |
| Unscheduled | `type1_wbSinr_unscheduled_ues`, `type{0,1}_{cqi,wbSinr}_empty_alloc_some_ues` | both routes to `-1` |
| 64TR | `type1_{cqi,wbSinr}_64TR*` (7 cases) | 64TR variants of each reachable combination |

## Test framework and flow

The suite follows the common fixture flow described in
[`test/README.md`](../README.md#test-framework-and-flow). The
suite-specific part is the oracle: the test target links the production CPU
reference `src/4T4R/mcsSelectionLUTCpu.cpp`.

```mermaid
flowchart TD
    A["build cellGrpPrms / UeStatus / schdSol<br/>for the target (allocType, sinrSource, nBsAnt)"] --> B["mcsSelectionLUTCpu:<br/>production CPU reference"]
    A --> C["H2D; setup(); run(stream); cudaStreamSynchronize"]
    C --> D["D2H mcsSelSol"]
    B --> E["per-UE EXPECT_EQ over the whole active set"]
    D --> E
    E --> F["anyWritten guard:<br/>at least one MCS actually written<br/>(scenario cannot pass vacuously)"]
```

## Correctness criteria

### How correctness is judged

1. **Exact comparison against the production CPU reference.** For every
   active UE the GPU's `mcsSelSol[u]` must equal the value
   `mcsSelectionLUTCpu` derives from the same inputs — the LUT lookup is a
   deterministic table index, so no tolerance is involved.
2. **Anti-vacuous guard.** Output buffers are pre-filled with a `-42`
   sentinel and the verdict additionally requires that *some* MCS was
   written. Without it, a kernel that launched but wrote nothing would
   compare equal on every element that legitimately stays `-1` and pass
   silently.
3. **Sentinel semantics.** UEs that are legitimately unscheduled must hold
   exactly `-1` — distinguished from the `-42` pre-fill, so "kernel wrote
   the not-scheduled marker" and "kernel never touched this slot" are
   separable outcomes.
4. **Throw checks.** Both validation guards are exercised with
   `try` / `catch (const std::runtime_error&)`, and the outputs are then
   verified to still hold their pre-fill — proving no kernel launched.

### Verdict rationale

This module satisfies verdict rule 1 of
[`test/README.md`](../README.md#correctness-verdict-methodology)
(*discrete output + deterministic kernel → exact compare against an
oracle*):

- **The output is a table index**, not a computed float. Even on the
  wideband-SINR path the float SINR only selects a row; the asserted output
  is the resulting `int8_t`.
- **The kernel is deterministic and per-UE independent** — no atomics, no
  cross-UE competition — so one input has exactly one correct output.
- **Test SINR values are placed away from LUT row boundaries**, so fp32
  drift between the GPU and the CPU reference cannot select an adjacent
  row. The saturation case is the deliberate exception: it is driven far
  past the cap, where the clamp makes the answer unambiguous.
- **Rule 5 is layered on top** via the sentinel and anti-vacuous checks,
  which cover the failure modes an element-wise comparison alone would
  miss.

### Note on the `type0_*` kernels

The constructor rejects `allocType == 0 && nBsAnt != 4`, so inside the
`type0_*` kernels `nBsAnt == 4` is a static invariant. Those kernels still
carry `if (nBsAnt == 4) { … } else { … }` blocks mirroring the type-1
kernels; the 64TR `else` side cannot execute in this build, which is why the
suite exercises the 64TR combinations on the `type1_*` kernels only.
