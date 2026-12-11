# test_multiCellLayerSel

Unit tests for `cumac::multiCellLayerSel`
(`src/4T4R/multiCellLayerSel.cu`): the GPU multi-cell MIMO layer selector
that assigns a transmission rank (layer count) to every scheduled UE.

`kernelSelect()` has eight outcomes — six kernel launches across five
distinct kernels, plus two configurations it rejects with a diagnostic and
an early return:

| `Asim` | `enableHarq` | `RI` | `allocType` | Outcome |
|---|---|---|---|---|
| 1 | — | — | 0 | rejected: "only supported for type-1 allocation" |
| 1 | 1 | 1 | 1 | `mcLayerSelKernel_ri_harq` |
| 1 | 1 | 0 | 1 | `mcLayerSelKernel_type1_harq` |
| 1 | 0 | 1 | 1 | `mcLayerSelKernel_ri` |
| 1 | 0 | 0 | 1 | `mcLayerSelKernel_type1` |
| 0 | 1 | — | — | rejected: "not supported for HARQ" |
| 0 | 0 | — | 0 | `mcLayerSelKernel_type0` |
| 0 | 0 | — | 1 | `mcLayerSelKernel_type1` |

(`mcLayerSelKernel_type1_cfr` and `mcLayerSelKernel_type1_cfr_harq` are
defined in the module but their dispatch sites are commented out, so no
configuration reaches them.)

**Outputs under test:**

| Output | Type | Contract |
|---|---|---|
| `layerSelSol[u]` | `uint8_t` | number of spatial layers granted to UE `u`; `0` = not scheduled / no valid rank |
| `layerSelSolLastTx[u]` | `uint8_t` | on a HARQ re-transmission the rank is reproduced from the previous transmission rather than re-derived |

## Test objectives

1. Verify all six launchable dispatch outcomes produce the rank their
   variant prescribes, on both the standard and the Aerial-Sim
   (`Asim == 1`) channel source.
2. Verify RI handling: a valid reported rank indicator caps the granted
   layer count; an invalid RI falls back to the non-RI path.
3. Verify HARQ semantics on the Asim path: a re-transmitting UE keeps its
   previous rank, and a mixed new-data / re-transmission batch resolves
   per UE.
4. Verify the zero-allocation edge case — a UE with an empty PRG
   allocation must be granted zero layers regardless of its RI — on the
   type-1, HARQ, and RI paths.
5. Verify partial singular-value input (`sinVal` populated for only part of
   the rank range) on the type-0, type-1, and HARQ paths.
6. Verify the UE-indexing boundaries: the `uIdx` upper bound and UEs left
   unselected by cell association.

## Test design

19 scenarios run inside a single GoogleTest case
(`MultiCellLayerSel.CoverageScenarios`); each prints
`COVERAGE TEST PASSED: <name>` on success:

| Scenario | Dispatch reached | Intent |
|---|---|---|
| `type0_no_harq` | `type0` | non-Asim type-0 allocation (default 1-arg ctor) |
| `type1_no_harq` | `type1` | non-Asim type-1 allocation |
| `Asim_type1_no_harq` | `type1` (Asim) | Aerial-Sim channel source, RI off |
| `Asim_ri_no_harq` | `ri` | Aerial-Sim, RI-aware |
| `Asim_type1_harq` | `type1_harq` | Aerial-Sim, HARQ on, RI off |
| `Asim_ri_harq` | `ri_harq` | Aerial-Sim, HARQ on, RI-aware |
| `ri_invalid` | `ri` | RI outside the valid range — non-RI fallback |
| `ri_zeroAllocPrg` | `ri` | valid RI but zero allocated PRGs — rank must be 0 |
| `ri_invalid_zeroAlloc` | `ri` | both guards at once |
| `ri_harq_full_mix` | `ri_harq` | mixed new-TX / re-TX with a spread of RI values |
| `harq_newData_mix` | `type1_harq` | per-UE new-data vs re-transmission resolution |
| `harq_zeroAllocPrg` | `type1_harq` | zero allocation on the HARQ path |
| `harq_partial_sinVal` | `type1_harq` | partial `sinVal` on the HARQ path |
| `type1_zeroAllocPrg` | `type1` | zero allocation on the plain type-1 path |
| `type1_partialSinVal` | `type1` | partial `sinVal` on the type-1 path |
| `type0_partial_sinVal` | `type0` | partial `sinVal` on the type-0 path |
| `uIdx_boundary` | `type1` | UE index at the upper bound of the active set |
| `cellAssoc_unselected` | `type1` | UEs not selected by cell association stay untouched |
| `ul_path` | `type1` | uplink direction |

## Test framework and flow

The suite follows the common fixture flow described in
[`test/README.md`](../README.md#test-framework-and-flow). The
suite-specific part is the oracle: the test target links the production CPU
reference `src/4T4R/multiCellLayerSelCpu.cpp` and runs it on the same
inputs.

```mermaid
flowchart TD
    A["build cumacCellGrpPrms / UeStatus / SchdSol<br/>for the target (Asim, HARQ, RI, allocType)"] --> B["multiCellLayerSelCpu:<br/>production CPU reference"]
    A --> C["H2D; multiCellLayerSel.setup(); run(stream);<br/>cudaStreamSynchronize"]
    C --> D["D2H layerSelSol"]
    B --> E["element-wise EXPECT_EQ over all active UEs"]
    D --> E
    E --> F["print COVERAGE TEST PASSED/FAILED"]
```

## Correctness criteria

### How correctness is judged

1. **Exact comparison against the production CPU reference.**
   `multiCellLayerSelCpu` is the module's own host-side twin; every
   scenario asserts `layerSelSol[u]` matches for the whole active UE set.
2. **Per-dispatch-outcome comparison.** The oracle is re-run for each
   dispatch configuration rather than once globally, so a configuration
   that silently fell through to another variant's behaviour is caught.
3. **Explicit edge-case expectations.** The zero-allocation and invalid-RI
   scenarios additionally assert the specific contract value (rank `0`,
   non-RI fallback) rather than relying on the oracle alone — those are the
   cases where a matching-but-wrong oracle would be least visible.
4. **Untouched-memory checks.** `cellAssoc_unselected` verifies UEs outside
   the selected set keep their seeded values, proving the kernel writes
   nothing outside its contract.

### Verdict rationale

This module satisfies verdict rule 1 of
[`test/README.md`](../README.md#correctness-verdict-methodology)
(*discrete output + deterministic kernel → exact compare against an
oracle*):

- **The output is a small integer per UE** — the granted layer count. There
  is no floating-point contract output, so no tolerance is needed.
- **The kernel is deterministic.** Rank selection is a pure function of the
  UE's channel, its RI, its allocation and its HARQ state; there is no
  atomic-order dependence and no cross-UE competition, so one input has
  exactly one correct output.
- **A production CPU reference already exists** and is the natural oracle:
  it encodes the same specification and is independently maintained, so
  agreement between the two is meaningful rather than tautological.
- **Rule 5 is layered on top**: the RI and zero-allocation scenarios carry
  hand-derived expectations taken from the layer-selection specification,
  so a shared misunderstanding between the kernel and its CPU twin would
  still be caught at those points.
