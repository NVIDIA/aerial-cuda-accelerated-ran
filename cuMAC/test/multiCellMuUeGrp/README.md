# test_multiCellMuUeGrp

Unit tests for `cumac::multiCellMuUeGrp`
(`src/64T64R/multiCellMuUeGrp.cu`): the GPU MU-MIMO UE grouping module for
64T64R, kernels `multiCellMuUeGrpKernel_dl_dynPerTTI`,
`multiCellMuUeGrpKernel_ul_dynPerTTI`,
`multiCellMuUeGrpKernel_dl_semiStatic`, and the `kernelSelect` dispatch
(`ueGrpMode` × `dlSchInd`).

**Outputs under test:**

| Output | Type | Contract |
|---|---|---|
| `muGrpList` | `multiCellMuGrpList` | per-cell list of MU groups; each group holds the global ids of its member UEs and the layer count assigned to each |
| `muMimoInd[u]` | `uint8_t` | `1` if UE `u` is eligible for MU pairing (SRS wideband SNR above threshold), `0` otherwise |
| `layerSelSol[u]` | `uint8_t` | layers granted to UE `u` inside its group |

## Test objectives

1. Verify all four `kernelSelect()` outcomes: DL dynamic-per-TTI, UL
   dynamic-per-TTI, DL semi-static, and the `std::runtime_error` thrown for
   the unsupported UL semi-static combination.
2. Verify the eligibility gate: UEs whose SRS wideband SNR falls below
   `srsSnrThr` get `muMimoInd == 0` and are never paired.
3. Verify the pairing decision: UE pairs whose channel correlation exceeds
   `chanCorrThr` are *not* grouped together; pairs below it are.
4. Verify the semi-static path's own switches — `muGrpUpdate` (recompute vs
   reuse) and `semiStatFreqAlloc` (semi-static vs dynamic frequency
   allocation).
5. Verify HARQ re-transmission handling, RI-aware layer counts, null
   `riActUe`, and the SRS sentinel (UE with no SRS estimate).
6. Verify the constructor and `setup()` validation guards
   (`allocType == 0`, `numUeForGrpPerCell`, `numUeSchdPerCellTTI`).

## Test design

41 fixture-based cases. The grouping-behaviour cases build their channels
with `makeDftOrthogonalChannels`, a helper that synthesizes UE channels
from a DFT basis so that inter-UE correlation is *exactly* 0 or 1 by
construction rather than approximately so:

| Test group | Cases | Intent |
|---|---|---|
| Dispatch | `dl_dynPerTTI`, `ul_dynPerTTI`, `dl_semiStatic`, `dispatch_throw` | all four `kernelSelect()` outcomes |
| Validation | `ctor_throw_allocType0`, `setup_throw_numUeForGrp`, `setup_throw_numUeSchd` | guards reject invalid configs before any launch |
| Eligibility | `srs_below_thr`, `srs_above_thr_and_split`, `srs_sentinel`, `*_srs_sentinel`, `dl_semiStatic_su_srs_null` | SRS SNR gate, the no-estimate sentinel, and a null SRS pointer |
| Correlation | `corr_below_thr`, `corr_above_thr` | the grouping decision itself |
| Orthogonality | `orthogonal_*_snr_split`, `orthogonal_*_gap_break`, `orthogonal_*_layer_full` | DFT-orthogonal channels drive deterministic group composition on all three kernels |
| Semi-static switches | `semiStatic_muGrpUpdate_off`, `semiStatic_freqAlloc_off`, `semiStatic_uneven_prg`, `semiStatic_full_mix` | both semi-static flags, both directions |
| HARQ | `harq_on`, `harq_off`, `harq_retx_dl_dynPerTTI`, `harq_retx_ul_dynPerTTI` | re-TX reservation on both dynamic kernels |
| RI / layers | `ri_mix`, `*_riActUe_null`, `dl_semiStatic_su_ri_mix` | RI-aware layer counts and the null-RI fallback |
| Buffers / scale | `bufferSize_on`, `bufferSize_off`, `multi_cell`, `dl_dynPerTTI_mixed_muMimoInd` | optional buffers and multi-cell grids |

## Test framework and flow

The suite follows the common fixture flow described in
[`test/README.md`](../README.md#test-framework-and-flow). The
suite-specific part is the verdict stage — **there is no CPU reference for
this module on disk**, so correctness is judged structurally:

```mermaid
flowchart TD
    A["makeDftOrthogonalChannels:<br/>channels with correlation exactly 0 or 1"] --> B["run kernel, sync, D2H<br/>muGrpList + muMimoInd + layerSelSol"]
    B --> C["disjointness:<br/>each UE appears in at most one group"]
    B --> D["membership:<br/>every grouped UE is associated to that cell<br/>and has muMimoInd == 1"]
    B --> E["capacity:<br/>group size <= numUeForGrpPerCell;<br/>sum of layers <= nMaxLayerPerGrpDl"]
    B --> F["eligibility:<br/>muMimoInd matches the SRS-SNR threshold<br/>computed on the host from the same inputs"]
    B --> G["orthogonality cases:<br/>expected group composition asserted exactly<br/>(correlation is 0/1 by construction)"]
    B --> H["sentinel:<br/>UEs the kernel must not touch keep their seeded values"]
```

## Correctness criteria

### How correctness is judged

1. **Disjointness and membership invariants**: every UE appears in at most
   one group; every grouped UE is associated to the cell that owns the
   group and passed the eligibility gate. This proves no UE is
   double-booked and no ineligible UE is paired.
2. **Capacity invariants**: group size never exceeds
   `numUeForGrpPerCell`, and the summed layer count of a group never
   exceeds `nMaxLayerPerGrpDl`.
3. **Eligibility recomputation**: `muMimoInd[u]` is recomputed on the host
   from the same `srsWbSnr` / `srsSnrThr` inputs and compared exactly —
   this part of the contract *is* a deterministic function, so it gets an
   exact check.
4. **Exact group composition on the orthogonality cases.** Because
   `makeDftOrthogonalChannels` produces correlations that are exactly 0 or
   exactly 1, the grouping decision has no float margin at all: the
   expected member set is known in advance and asserted exactly.
5. **Sentinel checks**: UEs outside the scheduled set retain their seeded
   values, proving the kernel writes nothing outside its contract.
6. **Throw checks**: the three validation guards are exercised with
   `try` / `catch (const std::runtime_error&)`, asserting both that the
   throw happens and that no output buffer was modified.

### Verdict rationale

This module sits at the boundary between verdict rules 3 and 5 of
[`test/README.md`](../README.md#correctness-verdict-methodology), and the
suite is designed to move as much of it as possible into rule 1 territory:

- **No CPU reference exists on disk** for `multiCellMuUeGrp`, so a
  golden-comparison verdict is not available without writing a second
  implementation — which would only test the test.
- **The pairing decision is a discrete choice driven by a float metric**
  (`corrVal` against `chanCorrThr`). With arbitrary channels the margins
  are small and an exact expectation would be fragile against fp32 drift —
  rule 3 says demote to invariants.
- **The orthogonality cases sidestep that.** Building the channels from a
  DFT basis makes the correlation exactly 0 or exactly 1, i.e. the margin
  becomes maximal rather than small. For those cases the discrete decision
  is fully determined and the expected group composition is asserted
  exactly, recovering rule-1 strength for the paths that matter most.
- **The remaining cases carry the invariant set**, which pins down every
  promise the grouping contract makes (disjoint, eligible, within capacity,
  nothing else touched) while leaving free the parts the specification does
  not fix — notably which of several equally-valid groups a UE lands in.
