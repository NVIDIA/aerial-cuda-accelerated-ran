# test_roundRobinUeSel

Unit tests for `cumac::multiCellRRUeSel`
(`src/4T4R/roundRobinUeSel.cu`): the GPU multi-cell round-robin UE
*selector* (which UEs are scheduled this TTI, as opposed to
`roundRobinScheduler`, which allocates PRGs to already-selected UEs).
Kernels `multiCellRRUeSelKernel` (non-HARQ) and
`multiCellRRUeSelKernel_harq`, plus the `kernelSelect` dispatch on
`harqEnabledInd`.

**Outputs under test** (both discrete):

| Output | Type | Contract |
|---|---|---|
| `setSchdUePerCellTTI[c*K + i]` | `uint16_t` | global ids of the up-to-`K` UEs selected for cell `c` this TTI, in priority order; `0xFFFF` = empty slot |
| `prioWeightActUe[u]` | `uint16_t` | associated-but-not-selected UEs are bumped by `prioWeightStep`, saturating at `0xFFFF`; selected UEs keep their weight for the caller to reset |

## Test objectives

1. Verify both `kernelSelect()` outcomes and that the HARQ kernel gives
   re-transmitting UEs absolute priority (internally by assigning them the
   `0xFFFF` sort key).
2. Verify the association filter and the optional buffer-size filter: UEs
   not associated to the cell, and UEs with an empty buffer, are excluded.
3. Verify the priority-weight lifecycle — bump for dropped UEs, saturation
   at `0xFFFF`, and no bump when every associated UE fits.
4. Verify the internal sort helpers indirectly through their observable
   effect: `smallestPow2(1)` (exactly one associated UE) and multi-element
   `bitonicSort` including the equal-priority tie-break path.
5. Verify the `setup()` branch on `cellGrpUeStatus->bufferSize` being null
   vs present.
6. Verify multi-cell grids from a single cell up to the maximum cell count.

## Test design

24 fixture-based cases:

| Test group | Cases | Intent |
|---|---|---|
| Dispatch | `DispatchNonHarq`, `DispatchHarq` | both kernels selected and launched |
| Setup branches | `SetupBufferSizeNull`, `SetupBufferSizePresent` | the optional-buffer branch in `setup()` |
| Association | `NonHarqAllUesAssociated`, `NonHarqMixedAssociation`, `HarqNoAssocUe` | include / exclude / empty-cell |
| Buffer filter | `NonHarqEmptyBuffer`, `NonHarqAllEmptyBuffer`, `HarqNewTxEmptyBuffer` | skip path on both kernels, plus the all-skipped corner |
| Sort helpers | `NonHarqSingleAssocUe`, `NonHarqManyAssocUes`, `NonHarqPrioWeightTies` | `smallestPow2(1)`, multi-element sort, equal-key tie-break |
| Priority lifecycle | `NonHarqPrioWeightClamp`, `HarqPrioWeightClamp`, `NonHarqOverflowAssocUes`, `NonHarqExactSchdCount` | saturation, bump-on-drop, no-bump-when-all-fit |
| HARQ | `HarqAllNewData`, `HarqAllReTx`, `HarqMixedNewDataAndReTx`, `HarqRetxPriorityWins` | new-TX / re-TX / mixed, and re-TX precedence |
| Scale | `MultiCellMinimal`, `MultiCellTypical`, `MultiCellMax` | 1 cell → maximum cell count |

## Test framework and flow

The suite follows the common fixture flow described in
[`test/README.md`](../README.md#test-framework-and-flow). The
suite-specific part is the oracle: the test target links the production CPU
reference `src/4T4R/roundRobinUeSelCpu.cpp` and drives it with the *same*
input buffers in the same TTI.

```mermaid
flowchart TD
    A["build cellGrpPrms / UeStatus / schdSol"] --> B["roundRobinUeSelCpu:<br/>setup() + run() on a host copy<br/>of the same inputs"]
    A --> C["multiCellRRUeSel: setup(); run(stream);<br/>cudaStreamSynchronize"]
    C --> D["D2H setSchdUePerCellTTI + prioWeightActUe"]
    B --> E["EXPECT_EQ on the selected-UE list<br/>(element-wise, order included)"]
    D --> E
    B --> F["EXPECT_EQ on the post-run<br/>prioWeightActUe of every active UE"]
    D --> F
```

## Correctness criteria

### How correctness is judged

1. **Exact comparison of the selected-UE list.** Every scenario asserts
   `setSchdUePerCellTTI` matches the CPU oracle element by element,
   including position — the list is ordered by priority, so position
   carries meaning.
2. **Exact comparison of the priority state.** The post-run
   `prioWeightActUe` of every active UE is compared against the oracle,
   which covers the bump, the saturation clamp, and the no-bump cases in
   one assertion.
3. **Empty-slot semantics.** Slots the kernel must leave unselected must
   hold `0xFFFF`, matching the oracle rather than merely "not a valid id".
4. **Dispatch differentiation.** `DispatchHarq` / `DispatchNonHarq` seed
   inputs that make the two kernels produce *different* selections, so a
   dispatch that silently picked the wrong kernel would fail rather than
   pass by coincidence.

### Verdict rationale

This module satisfies verdict rule 1 of
[`test/README.md`](../README.md#correctness-verdict-methodology)
(*discrete output + deterministic kernel → exact compare against an
oracle*) — and it is worth contrasting with `roundRobinScheduler`, which
uses rule 2 despite sharing the same `bitonicSort` helper:

- **The sort key is a total order here.** `bitonicSort`'s comparator breaks
  equal-priority ties on the UE id (`idArr[pos] < idArr[pos + stride]`), so
  the sorted list is uniquely determined even when priorities collide. The
  `NonHarqPrioWeightTies` case exercises exactly that path and still
  asserts an exact order.
- **The UE-discovery `atomicAdd` does not leak into the output.** Threads
  pack associated UEs into shared memory in a racy order, but the packed
  set is then fully sorted by a total order, so the *final* list is
  order-independent — unlike `roundRobinScheduler`, where the atomic order
  decides which UE receives the remainder PRG and therefore does reach the
  output.
- **A production CPU reference exists** (`roundRobinUeSelCpu`) and
  implements the same total order, making an exact comparison well-posed on
  both outputs.

### Note on the two kernels' sentinel guard

The `ueIds[uIdx] != 0xFFFF` guard appears byte-identically in both kernels,
but only the HARQ one can observe its false side. The HARQ kernel bumps
`nAssocUeFound` *before* the empty-buffer `continue`, so a skipped UE leaves
a `0xFFFF` hole inside the scanned range; the non-HARQ kernel bumps it
*after*, so its range is hole-free by construction. `HarqNewTxEmptyBuffer`
is the case that plants such a hole.
