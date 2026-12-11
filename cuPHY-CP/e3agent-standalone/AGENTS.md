# e3agent-standalone - Standalone E3 Agent Harness

## Purpose

Runs the production E3 agent (`e3_agent.cpp/.hpp` from `../data_lake/`,
unmodified) without the RAN: a local feeder replaces cuPHY/FAPI as the data
source while the dApp-facing side (ZMQ ports, KPM service model, indication
JSON) stays production-identical. Use it to exercise dApp subscription,
indication, and inference flows without a live L1. The ABI contract being
exercised belongs to `data_lake` - see `data_lake/AGENTS.md` before touching
`e3::StreamType` / `SharedMemoryHeader`.

## Build

Self-contained CMake project; configure it directly, not from the repo root:

```bash
cmake -B build -S cuPHY-CP/e3agent-standalone
```

The direct configure needs `yaml-cpp`, `fmt`, `nlohmann_json`, and `libzmq`,
none of which ship in a default environment. The `Dockerfile` (see Run) is
the verified path; prefer it unless your host already provides those
packages.

The build stages `e3_agent.{cpp,hpp}` from `AERIAL_DATA_LAKE_DIR` (default
`../data_lake`; override with `-DAERIAL_DATA_LAKE_DIR=<path>`) into the build
tree and compiles the staged copy. That staging is load-bearing: the local
`include/data_lake.hpp` stub only shadows the real header because the staged
`e3_agent.cpp`'s quoted `#include "data_lake.hpp"` no longer sits beside the
real one. Never compile `e3_agent.cpp` from its original location here.

A drift guard (`check_drift` target, every build) diffs the vendored
`include/e3_types.hpp` against the canonical structs; disable with
`-DE3SA_CHECK_DRIFT=OFF`. The harness is not built by CI, so the guard only
fires when someone builds it locally.

## Run

Containerized via `Dockerfile` + `compose.yml`; drive it with
`./restart_e3agent_standalone.sh` (`-b` to rebuild after C++ or staged
data_lake changes, `-c` to pick a config). `config/` and `data/` are mounted
into the container, so config- or trace-only edits need no rebuild. A dApp
attaches by pointing its `ipc_mode` at `container:e3agent-standalone`.

Config is a single YAML (`config/e3agent-standalone.example.yaml`); its `mode`
key selects the data source:

- **synth**: built-in generator, needs no database or capture; ticks a slot
  clock and fills PUSCH/SRS/FH buffers with deterministic patterned data.
  Good for exercising the full subscription path; the IQ is not physically
  meaningful.
- **replay**: plays back a trace file, paced by the recorded `ts_tai`.
  Generate one from a Data Lake capture with
  `scripts/clickhouse_to_trace.py`.

Both modes can emit more than one cell per slot (`synth.n_cells`; replay
regroups the per-cell trace records that share a `ts_tai` into one
multi-cell indication). Every `rows.*` ring depth must be at least the
number of cells per slot, or replay fails fast with an error naming
`rows.*`.

## Replay trace format

Single self-describing binary (`include/replay_format.hpp`, magic `E3RT`),
shared by the C++ reader (`src/replay.cpp`) and the offline generator;
`docs/trace_format.md` documents the layout for writing your own producer
(math model, Sionna, AODT, ...). On a layout change, bump `VERSION` in
`replay_format.hpp` and in `scripts/clickhouse_to_trace.py` (it hardcodes
`MAGIC`/`VERSION`/`SHM_LAYOUT_VERSION`) together; the reader only warns on a
version or SHM-layout mismatch, so a stale trace still loads.
