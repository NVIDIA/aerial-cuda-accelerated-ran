# test_pfmSort

Unit tests for `cumac::pfmSort` (`src/pfmSort/pfmSort.cu`): the GPU
proportional-fairness metric (PFM) sorter that ranks each cell's logical
channels by PF metric for every QoS bucket, on both the DL (per-LC) and UL
(per-LCG) paths.

**Outputs under test** (per cell, per QoS bucket):

| Output | Type | Contract |
|---|---|---|
| `output_cell_info.dl_sorted_lc[q][i]` | `{rnti, lc_id}` | DL logical channels of QoS bucket `q`, sorted by descending PF metric; `rnti == CUMAC_INVALID_RNTI` terminates the list |
| `output_cell_info.ul_sorted_lcg[q][i]` | `{rnti, lcg_id}` | UL logical-channel groups of QoS bucket `q`, same ordering contract |
| `num_output_sorted_lc[q]` | `uint16_t` | number of valid entries written into bucket `q` |
| `ue_info[u].dl_lc_info[l].ravg` | `float` | IIR-filtered average rate; reset on slot 0, accumulated afterwards |

## Test objectives

1. Verify the PF metric computation and the IIR average-rate update: the
   reset path (first slot) and the accumulation path (subsequent slots)
   produce the rates the PF formula prescribes.
2. Verify the flag-filtering contract: UEs inactive on DL, UEs inactive on
   UL, logical channels marked inactive, and logical-channel groups marked
   inactive are all excluded from their respective sorted lists.
3. Verify that every QoS bucket is filled independently and that the
   per-bucket counts (`num_output_sorted_lc`) agree with the number of
   surviving channels.
4. Verify multi-cell operation (up to 40 cells in one dispatch) and the
   maximum supported configuration (512 UEs × 4 LCs / 4 LCGs per UE).

## Test design

All scenarios run inside a single GoogleTest case
(`PfmSort.CoverageScenarios`). Each is validated by `cov_validate`, which
prints `COVERAGE TEST PASSED: <name>` on success. Six single-cell
scenarios carry explicit names:

| Scenario | Intent |
|---|---|
| `slot0_reset` | first slot — IIR reset path, `ravg` initialised rather than accumulated |
| `slot1_IIR` | second slot — IIR accumulation path over the slot-0 state |
| `UE_DL_inactive` | UE with the DL activity flag clear — excluded from every DL bucket |
| `UE_UL_inactive` | UE with the UL activity flag clear — excluded from every UL bucket |
| `LC_inactive` | active UE with an inactive logical channel — that LC only is dropped |
| `LCG_inactive` | active UE with an inactive logical-channel group — that LCG only is dropped |

Six further blocks validate every cell of a multi-cell batch individually
(the scenario name is generated per cell):

| Block | Configuration | Intent |
|---|---|---|
| all-QoS, slot 0 | 40 cells, every QoS type active | reset path across the full cell grid and all buckets |
| all-QoS, slot 1 | same 40 cells | IIR accumulation across the full cell grid |
| mixed inactivity | 6 cells; cells 2–3 have UE0 DL-inactive, cell 5 has UE2 UL-inactive | per-cell flag filtering inside one batch |
| all-inactive cell | 4 cells, cell 0 has every UE inactive | a cell that produces no output at all |
| max config, slot 0 | 40 cells × 512 UEs × 4 LCs × 4 LCGs | maximum supported dimensions, reset path |
| max config, slot 1 | same | maximum dimensions, IIR path |

## Test framework and flow

The suite follows the common fixture flow described in
[`test/README.md`](../README.md#test-framework-and-flow). The
suite-specific part is that the oracle is an **inline CPU reference**
implemented in the test file itself:

```mermaid
flowchart TD
    A["cov_build_cell*: synthesize cumac_pfm_cell_info_t"] --> B["cov_cpu_pfm_sort:<br/>CPU reference — flag filter, IIR ravg,<br/>PF metric, descending sort"]
    A --> C["H2D copy; pfmSort.setup(); pfmSort.run();<br/>cudaStreamSynchronize"]
    C --> D["D2H copy of output_cell_info"]
    B --> E["cov_validate:<br/>per QoS bucket, element-by-element<br/>compare (rnti, lc_id/lcg_id)"]
    D --> E
    E --> F["print COVERAGE TEST PASSED/FAILED"]
```

## Correctness criteria

### How correctness is judged

1. **Exact GPU-vs-CPU comparison.** `cov_cpu_dl_sort` / `cov_cpu_ul_sort`
   re-implement the PFM pipeline on the host — the same flag filtering, the
   same IIR average-rate recurrence, the same PF metric, and the same
   descending sort. `cov_validate` then compares the GPU's sorted list
   against the CPU's element by element: both the `rnti` and the
   `lc_id` / `lcg_id` of every entry must match, in order.
2. **Per-bucket independence.** Each of the DL and UL QoS buckets is
   compared separately, so a channel leaking into the wrong bucket is
   caught even when the global multiset happens to match.
3. **Termination sentinel.** The comparison walks each list until the CPU
   reference emits `CUMAC_INVALID_RNTI`, which simultaneously checks that
   the GPU wrote the same number of entries and terminated the list.

### Verdict rationale

This module satisfies verdict rule 1 of
[`test/README.md`](../README.md#correctness-verdict-methodology)
(*discrete output + deterministic kernel → exact compare against an
oracle*):

- **The output is discrete.** The PF metric is a float, but the *output*
  is the resulting permutation of `{rnti, lc_id}` pairs — a discrete
  ranking. Nothing floating-point is asserted directly.
- **The sort is a total order.** The kernel's comparator breaks metric ties
  deterministically, so a given input has exactly one valid output ordering
  and an exact comparison is well-posed.
- **Test inputs are constructed with well-separated metrics** so that fp32
  rounding differences between the GPU and the host reference can never
  flip a comparison — the ordering is decided by margins far larger than
  float drift.
- **The reference is independent of the implementation.** The CPU path is
  written from the PF specification (filter → IIR → metric → sort) rather
  than transcribed from the kernel, so a kernel bug cannot leak into the
  expectation.
