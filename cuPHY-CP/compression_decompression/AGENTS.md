# compression_decompression - IQ Compression/Decompression Library

## Purpose

Self-contained C/C++/CUDA library for O-RAN IQ compression and decompression
(own `project(comp_decomp)`). It implements the
compression schemes used on the fronthaul C/U-plane path: block floating
point, block scaling, fixed point, uLaw, and QAM packing/compression.

## Layout

- `comp_decomp_lib/` - the library. It is an **INTERFACE (header-only)
  target**: headers under `include/` (`gpu_blockFP.h`, `gpu_blockScaling.h`,
  `gpu_fixed.h`, `gpu_uLaw.h`, `gpu_packing.h`, `QAM_comp.cuh`,
  `QAM_decomp.cuh`, `QAM_packing.cuh`, `QAM_param.cuh`). Nothing is built
  here; consumers compile the headers, so rebuild scope follows who includes
  a header, not who links the library. `QAM_param.cuh` has the widest reach:
  cuphydriver's public `cuphydriver_api.hpp` includes it, so an edit
  recompiles `cuphydriver` and everything that includes that header (nvphy,
  scf_5g_fapi, the C-plane and DLC test benches, and the QAM examples) -
  treat it as part of the cuphydriver API. The `gpu_*` and other `QAM_*`
  headers reach only cuphydriver internals, the order-kernel test bench, and
  the examples in this directory, and some have no in-tree consumer at all.
  Before assuming scope, start with `grep -rl '<header>' cuPHY-CP`, then
  trace indirect includes too: the `gpu_*` headers all include
  `gpu_packing.h`, and the `QAM_*` headers chain through `QAM_param.cuh`, so
  a source can compile a header without naming it.
- `comp_decomp_examples/` - standalone CUDA example/test binaries
  (`qam_test`, `qam_param_test`, `modcomp_test`; `oran.cu`, `packets.cu`,
  `barsync.cu` are commented out in the CMakeLists). Not CTest-registered.

## Build

The INTERFACE target propagates `CUDA::cuda_driver` + `cuda_driver_utils` and
`${AERIAL_ARCH_TUNE_FLAGS}` to consumers. Being header-only, the headers are
compiled under each consumer's warning flags, so keep them warning-clean for
consumers that link `sdk::warnings`. Prefer
`target_link_libraries(<tgt> PRIVATE comp_decomp_lib)` over a raw include path
so the CUDA deps and tune flags come along; there is no install step.
