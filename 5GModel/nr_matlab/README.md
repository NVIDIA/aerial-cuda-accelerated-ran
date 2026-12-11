# nr_matlab

`nr_matlab` is the maintained MATLAB 5G NR reference implementation. It
generates cuPHY/FAPI test vectors, validates transmitted waveforms against
MATLAB 5G Toolbox, and runs receiver performance simulations through a unified
Level 0/1/2/3 coverage model.

## Requirements

- MATLAB R2024a
- MATLAB 5G Toolbox for compliance validation
- Parallel Computing Toolbox for process-worker execution

Run `startup` before using the model. YAML reading and writing use the
tracked MATLAB implementations in `yaml_util/`; no `yamlmatlab` checkout or
SnakeYAML download is required.

```bash
cd 5GModel/nr_matlab
/usr/local/MATLAB/R2024a/bin/matlab -batch "startup"
```

## Run a regression profile

`runRegression2` is the maintained unified entry point. It supports:

- Level 0: Level-1 coverage with `full` case-set selectors
- Level 1: compact case-set selectors
- Level 2: daily coverage
- Level 3: smoke coverage
- modes `all`, `gentv`, `compliance`, and `performance`
- all channels or a selected channel list
- explicit process-worker, native-thread, work-directory, and log controls

Example Level 3 smoke run:

```matlab
startup
runRegression2( ...
    Level=3, Channel="all", Mode="all", ...
    WorkDir="/tmp/nr_matlab_L3", ...
    Output="validation/matlab_level3.log");
```

The defaults are 32 process workers and `ThreadsPerWorker=0`, which preserves
MATLAB's automatic native-thread policy. Level-0/1 mMIMO performance retains its
dedicated four-process, 32-native-thread profile. Set either option explicitly
when a controlled CPU allocation is required.

The supported channel names are `runsim`, `ssb`, `pdcch`, `pdsch`, `csirs`,
`dlmix`, `prach`, `pucch`, `pusch`, `srs`, `ulmix`, and `bfw`. Compliance is
available for SSB, PDCCH, PDSCH, CSI-RS, PRACH, PUCCH, PUSCH, and SRS.
Performance coverage is profile-dependent and includes ordinary
PUSCH/PUCCH/PRACH/SRS and mMIMO PUSCH/PDSCH.

## Run specific test cases

`runRegression2` selects regression levels and channels, not individual case
IDs. To run one case or a short list, call the corresponding
`testCompGenTV_<channel>` function from `5GModel/nr_matlab/` after `startup`:

```matlab
startup
testCompGenTV_pusch(7204, 'genTV');              % one PUSCH TV
testCompGenTV_pusch([7204 7205], 'genTV');       % two PUSCH TVs
testCompGenTV_pusch(7204, 'testCompliance');     % one compliance check
testCompGenTV_bfw(9890, 'genTV');                % one BFW reference TV
```

Use `'both'` as the second argument to generate TVs and run compliance for a
channel that supports it. The BFW example produces classical reference
coefficients; it does not run the Python ML-BF model. Generated H5 files are
written under `GPU_test_input/` in the current working directory. Select case
IDs defined in that channel's `test/testCompGenTV_<channel>.m` configuration
table.

## Run one YAML simulation

Generate or update the canonical template with `genCfgTemplate`, edit a copy,
and pass it to `runSim`:

```matlab
startup
genCfgTemplate
runSim("custom_cfg.yaml", "custom_tv");
```

Use `runSim_multiSlot` for a schedule YAML containing a top-level `SCHED` list.
