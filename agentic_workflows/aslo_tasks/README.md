# ASLO tasks

Task definitions for [ASLO](https://github.com/NVIDIA/aslo), the agentic
optimization loop. Each task points an LLM agent at a cuPHY hotspot in this
repo, lets it edit the source in place, and scores the result against the
benchmark harness.

Three tasks live here:

| Task | Target | Benchmark binary |
| --- | --- | --- |
| `pusch_gpu_run` | PUSCH receiver GPU run phase | `cuphy_ex_pusch_rx_multi_pipe` |
| `pdsch_cpu_setup` | PDSCH transmitter CPU setup phase | `cuphy_ex_pdsch_tx_multi_cell` |
| `ldpc` | LDPC decoder algo 103 (BG1/Z384/p4) on GH200 | `cuphy_ex_ldpc` |

All three run in `inplace` mode: the agent modifies the tree at
`/opt/nvidia/cuBB` inside its container and the solution is emitted as
`solution.patch`.

`ldpc` differs from the other two in a few ways; its
[README](ldpc/README.md) has the details. It scores a speedup (higher is
better) against a frozen baseline in `ldpc/eval/`, measured on this tree
and base image, so that baseline must be re-established when the LDPC sources
or the base image change. It needs no test vectors and targets GH200 (sm90)
only.

## Layout

Each task directory holds:

- `task_config.json` — container, model, evolution-loop, and constraint-check settings
- `prompt.md` — the campaign prompt selected by `task_config.json`
- `docker/` — image definition and build script
- `eval/` — MCP server exposing build/eval/profile tools to the agent, plus test configs
- `baseline/` — standalone single-agent runner for establishing a baseline

## Building the image

The build context is the SDK root, which defaults to this checkout:

```bash
./pusch_gpu_run/docker/build_agent_container.sh
./pdsch_cpu_setup/docker/build_agent_container.sh
./ldpc/docker/build_agent_container.sh
```

The PUSCH and PDSCH tasks need test vectors under `testVectors/`; see
[Generating test vectors](#generating-test-vectors). `ldpc` needs none: its
benchmark generates its own codewords.

Every image builds on the Aerial devel image that
`cuPHY-CP/container/setup.sh` names (`$AERIAL_REPO$AERIAL_IMAGE_NAME:$AERIAL_VERSION_TAG`,
each overridable from the environment as with `run_aerial.sh`). When
`AERIAL_REPO` is empty, as in the public release, build that image first with
`cuPHY-CP/container/build_base.sh` and `build_devel.sh`. Set `BASE_IMAGE` to
use another image, for example one pinned by digest; each image records its
base in its `aslo.base_image*` labels.

Each image copies in what the SDK's root `.dockerignore` allows, so a folder
the SDK build starts to need reaches the task images without a change here.
`agent_container_exclude.dockerignore` lists what the task images leave out of
that: `.git` and top-level `build*` folders. The build scripts join the two for
each build and need Docker BuildKit, which is what applies the result.

## Generating test vectors

The PUSCH and PDSCH tasks read cuPHY test vectors from the SDK's top-level
`testVectors/` directory. Generate them with LLS, the Python implementation
of the 5GModel generators in `simulators/lls`. It needs Python 3.12 and
[uv](https://docs.astral.sh/uv/getting-started/installation/), and uses a CUDA
GPU when one is available; `simulators/lls/docs/lls_command_reference.md` is
the full reference.

Both tasks score Pattern 103 by default (`FOCUS_PATTERNS`, see
[Running](#running)), and their build scripts require only its vectors.
Pattern 79's vectors are needed only to evaluate the Pattern 79 configs; the
build scripts warn when they are missing.

From the SDK root, set up LLS (`uv sync` is needed only once; the other two
lines are needed in each new shell):

```bash
cd simulators/lls
uv sync --locked --extra dev
source .venv/bin/activate
export TV_OUT=/tmp/aslo-tvs    # any disk-backed directory
```

Pattern 103:

```bash
python -m aerial_lls.test.testCompGenTV_ulmix $(seq 8792 8811) --perf-pattern 103 \
    --mode genTV --output-root "$TV_OUT" --output "$TV_OUT/ulmix_103.log"
python -m aerial_lls.test.testCompGenTV_dlmix 7520-7539 7560-7579 7600-7619 \
    --perf-pattern 103 \
    --mode genTV --output-root "$TV_OUT" --output "$TV_OUT/dlmix_103.log"
```

Pattern 79, only if you need it:

```bash
python -m aerial_lls.test.testCompGenTV_ulmix $(seq 7215 7220) --perf-pattern 79 \
    --mode genTV --output-root "$TV_OUT" --output "$TV_OUT/ulmix_79.log"
python -m aerial_lls.test.testCompGenTV_dlmix \
    13067-13072 13082-13087 13097-13102 13112-13117 13127-13132 \
    --perf-pattern 79 \
    --mode genTV --output-root "$TV_OUT" --output "$TV_OUT/dlmix_79.log"
```

Then copy the PUSCH and PDSCH cuPHY vectors into `testVectors/`, keeping
their filenames:

```bash
cd ../..    # back to the SDK root
cp "$TV_OUT"/GPU_test_input/TVnr_ULMIX_*_PUSCH_gNB_CUPHY_*.h5 \
   "$TV_OUT"/GPU_test_input/TVnr_DLMIX_*_PDSCH_gNB_CUPHY_*.h5 testVectors/
```

The `.h5` files are ignored by Git. Things to know:

- `--perf-pattern` is required. Without it, `--mode genTV` accepts only
  LLS's small direct-execution catalog and rejects these IDs as "outside the
  executable TV catalog". `--mode genCfg` accepts the IDs either way; it
  writes only the YAML configs, on the CPU, so it is a quick way to check a
  list of IDs.
- The DLMIX generator takes single IDs, `start-end` ranges and MATLAB-style
  `start:end`. The ULMIX generator rejects `start:end`, and with `--mode genTV`
  it also fails on a `start-end` range (`invalid literal for int()`), although
  `--mode genCfg` accepts one. The ULMIX commands above therefore list every
  ID with `seq`.
- Each run should end with matching nonzero cuPHY and FAPI totals and
  `det-FAIL = 0`, for example
  `Total cuPHY TV generated = 20, total FAPI TV generated = 20, det-FAIL = 0`.
- On an idle GH200, the Pattern 103 ULMIX and DLMIX commands each took about
  5 minutes. The first DLMIX run on a machine can take a few minutes longer.
  The output is deterministic: repeated runs produce byte-identical files.
- `$TV_OUT/GPU_test_input/` also receives FAPI vectors and other channels'
  cuPHY vectors (PUCCH, PDCCH, CSI-RS, SSB). The tasks do not use them.
- The MATLAB generators in `5GModel/nr_matlab` take the same IDs, for example
  `testCompGenTV_ulmix(8792:8811)` and
  `testCompGenTV_dlmix([7520:7539, 7560:7579, 7600:7619])`, run after
  `startup` at the MATLAB prompt. They write to
  `5GModel/nr_matlab/GPU_test_input/`.

The numeric arguments are test-case IDs from the generator catalogs, not the
pattern number. They fall inside the ranges that LLS's PERF-pattern registry,
`simulators/lls/src/aerial_lls/data/perf_pattern/`, assigns to patterns 103 and 79;
each task uses only a subset of those ranges.

The Pattern 103 ULMIX IDs select:

- `8792-8811`: slot 14 without PRACH, 20 cells, 8 FDM UE groups per cell,
  2 layers, and 252 allocated PUSCH PRBs per cell.

The Pattern 103 DLMIX subsets select 20 cells from each required slot shape:

- `7520-7539`: SFN-even D slot, PDSCH symbols 1–12 with TRS and CQI CSI-RS.
- `7560-7579`: SFN-odd D slot, PDSCH symbols 1–13 with TRS.
- `7600-7619`: S slot, PDSCH symbols 1–5.

The Pattern 79 ULMIX IDs select:

- `7215-7220`: slot 15, 6 cells, 8 mMIMO UE groups per cell and 1 layer.

The Pattern 79 DLMIX subsets select 6 cells from each required slot shape:

- `13067-13072`: slot 0 with SSB, 253 PDSCH PRBs.
- `13082-13087`: slots 1–2, PDSCH symbols 2–13.
- `13097-13102`: slot 3, short PDSCH symbols 1–5.
- `13112-13117`: bulk DL slots 6–9, PDSCH symbols 1–13.
- `13127-13132`: slot 10 with the additional control-channel UE.

The task intentionally uses 20 runtime cells to preserve the established
120-TB PDSCH workload. The `F08_12C_103` case in the Docker scripts only
selects compatible build parameters; it does not set the benchmark cell count.

## Running

Drive a full evolution loop from an ASLO checkout, passing the task directory:

```bash
cd /path/to/aslo
python3 orchestrator.py /path/to/aerial_sdk/agentic_workflows/aslo_tasks/pusch_gpu_run
```

To run a single agent and collect profiles instead, use the baseline runner.
It needs `ASLO_ROOT` because these tasks sit in the SDK tree rather than the
ASLO checkout that supplies `mcp_utils/`. The runner activates the
`agent_wrappers` venv in that checkout (`$ASLO_ROOT/.venv`; see the ASLO
README):

```bash
ASLO_ROOT=/path/to/aslo \
    /path/to/aerial_sdk/agentic_workflows/aslo_tasks/pusch_gpu_run/baseline/run_profile.sh \
    --label my_label --backend claude \
    --claude-token-file ~/tokens/claude.token
```

Full evolution runs write output under `<task>/workspaces/`. Baseline runners
write each labeled run under `<task>/baseline/runs/<label>/`. If no label is
supplied, the runner generates `<pattern>_<backend>_<YYYYMMDD_HHMMSS>` (PUSCH,
PDSCH) or, for `ldpc`, `<mode>_<backend>_<YYYYMMDD_HHMMSS>`
(`operating_points_<YYYYMMDD_HHMMSS>` for its calibration script). Both
locations are gitignored because a single run can reach several gigabytes.

For the PUSCH and PDSCH tasks, Pattern 103 is selected by default through
`FOCUS_PATTERNS` in each `task_config.json`. To run the retained Pattern 79 configs, set that task
environment value to `79` before starting a new orchestration run. The test
vectors are copied into the image, so first generate the Pattern 79 vectors
(see [Generating test vectors](#generating-test-vectors)) and rebuild the
image. For PDSCH,
the family values `103` and `79` select all three or all five slot variants,
respectively; exact names such as `103_a` select one variant.
