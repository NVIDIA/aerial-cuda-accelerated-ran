# test_svdPrecoding

Unit tests for `cumac::svdPrecoding` (`src/4T4R/svdPrecoding.cu`): the
batched SVD precoder. Unlike the other cuMAC modules this one contains
**no CUDA kernels of its own** — all decomposition work is delegated to
cuSOLVER's `cusolverDnCgesvdjBatched` (batched one-sided Jacobi SVD). The
module's own code is the host-side lifecycle: handle creation, DL/UL
dimension selection, workspace sizing, and the batched launch.

**Outputs under test** (per channel matrix in the batch):

| Output | Type | Contract |
|---|---|---|
| `sinVal_actUe` | `float[min(M,N)]` | singular values, non-negative, sorted descending |
| `detMat_actUe` | `cuComplex[M×M]` | left singular vectors `U`, unitary |
| `prdMat_actUe` | `cuComplex[N×N]` | right singular vectors `V`, unitary — used as the precoding matrix |

`M`/`N` are chosen by direction: DL uses `M = nUeAnt`, `N = nBsAnt`; UL
swaps them.

## Test objectives

1. Verify the DL and UL branches of `setup()` select the right `M`/`N` and
   that the full `ctor → setup → run → destroy` lifecycle completes on both.
2. Verify the decomposition is mathematically correct — reconstruction,
   unitarity, and singular-value ordering.
3. Verify the batched path with `nChanMat > 1` (batch = `nActiveUe ×
   nPrbGrp`) on both directions.
4. Verify that a seeded matrix with *known* singular values yields those
   values back within the fp32 Jacobi tolerance.
5. Verify `setup()` can be re-invoked on a live object and `run()` still
   produces a correct decomposition.
6. Verify the square-matrix case (`M == N`), where `U` and `V` have the
   same shape.

## Test design

7 fixture-based cases:

| Test | Intent |
|---|---|
| `DlSetupRunDestroy` | DL dimension branch; full lifecycle; decomposition validated |
| `UlSetupRunDestroy` | UL dimension branch (M/N swapped) |
| `DlKnownSingularValues` | diagonal-dominant matrix seeded so row `i` is `sigma_i * e_i` — `S` must come back equal to the seeded sigmas, descending |
| `DlBatchedSvd` | `nChanMat > 1` — every matrix in the batch independently validated |
| `UlBatchedSvd` | batched UL variant |
| `DlSetupTwiceRerun` | `setup()` called twice on one object, then `run()` — no state corruption |
| `DlSquareMatrix` | `M == N` |

## Test framework and flow

The suite follows the common fixture flow described in
[`test/README.md`](../README.md#test-framework-and-flow). The
suite-specific part is the verdict: a **first-principles check of the SVD
identity itself**, applied to every matrix in the batch.

```mermaid
flowchart TD
    A["seed estH_fr_actUe_prd (column-major)"] --> B["setup(); run(); cudaStreamSynchronize"]
    B --> C["D2H U (detMat), S (sinVal), V (prdMat)"]
    C --> D["reconstruction:<br/>|| U diag(S) V^H - H ||_F small"]
    C --> E["unitarity:<br/>U^H U ~ I and V^H V ~ I"]
    C --> F["singular values:<br/>S[i] >= 0 and sorted descending"]
    C --> G["DlKnownSingularValues:<br/>S == seeded sigmas within tolerance"]
```

## Correctness criteria

### How correctness is judged

1. **Reconstruction identity.** For every matrix in the batch, the test
   recomposes `U · diag(S) · Vᴴ` on the host and requires its Frobenius
   distance from the original `H` to be small. This is the definitive SVD
   check: it fails if any of `U`, `S`, `V` is wrong, if the batch stride is
   miscomputed, or if DL/UL dimensions were swapped.
2. **Unitarity.** `Uᴴ U` and `Vᴴ V` must each be within tolerance of the
   identity. Reconstruction alone can be satisfied by a non-orthogonal
   factorisation, so this pins down that the returned factors really are
   singular-vector bases.
3. **Singular-value contract.** `EXPECT_GE(S[i], 0)` for every value, and
   descending order across `i` — the ordering is part of the API contract
   and downstream rank selection depends on it.
4. **Known-sigma case.** `DlKnownSingularValues` seeds a matrix whose
   singular values are known in closed form by construction and asserts `S`
   matches them within tolerance. This is the one case where the expectation
   is fully independent of the returned factors.
5. **Lifecycle checks.** Every case runs `destroy()` and then asserts
   `cudaGetLastError() == cudaSuccess`, so an invalid free or any other CUDA
   error raised during teardown surfaces as a test failure instead of being
   swallowed. This checks teardown *errors* only — it does not detect a
   leaked workspace, which would need an allocation-accounting harness the
   module's private buffers are not reachable from.

### Verdict rationale

This module falls under verdict rule 4 of
[`test/README.md`](../README.md#correctness-verdict-methodology)
(*float contract output → `EXPECT_NEAR` with a physically justified
tolerance*), with an unusually strong oracle:

- **The SVD has a defining identity**, so no reference implementation is
  needed: `H = U diag(S) Vᴴ` with `U`, `V` unitary *is* the specification.
  Checking the identity is strictly better than comparing against a second
  implementation, because it cannot share a bug with the code under test.
- **The tolerance is set by the algorithm, not tuned.** cuSOLVER is
  configured here for fp32 with `maxSweeps = 15` (`svdPrecoding.cu:26,33`),
  so the residual is bounded by Jacobi convergence at single precision.
  The bounds used are chosen to sit comfortably above that and would need
  to be *loosened*, not tightened, to hide a real error.
- **Only the module's own code is under test.** The decomposition itself is
  cuSOLVER's; what this suite verifies is that `svdPrecoding` hands
  cuSOLVER the right dimensions, leading dimensions, batch count, workspace
  and stream — and every one of those mistakes shows up as a reconstruction
  failure. That is why the reconstruction check is applied per batch
  element rather than once.

### Notes on the error and cleanup paths

Three groups of constructs in this module are not exercisable from a test,
and the suite deliberately does not chase them:

- the `CUSOLVER_CHECK` error legs. Unlike `CUDA_CHECK_ERR`, this macro is
  not wrapped in `vcast_dont_instrument` pragmas, so its
  `exit(EXIT_FAILURE)` leg is visible — but it only fires on a cuSOLVER
  library fault, which the public API cannot induce. Even a death test
  would not help: the child exits before any coverage dump runs.
- the destructor's `if (solver_handle)` / `if (gesvdj_params)` false sides.
  The constructor exits on failure and nothing nulls the handles
  afterwards, so every object reaching the destructor has both set.
- `destroy()`'s three pointer guards. The members have no in-class
  initialisers, so calling `destroy()` before `setup()` would read
  indeterminate pointers — undefined behaviour rather than a valid
  scenario. Adding `= nullptr` initialisers in the header (and nulling
  after `cudaFree`) would make a pre-setup and a repeated `destroy()`
  well-defined; worth doing as a separate production change.
