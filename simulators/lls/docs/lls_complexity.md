# Source complexity

The maximum cognitive complexity is **20** for every function and module body,
including private helpers and translated compatibility code. ComplexiPy is
pinned in the optional `quality` extra.

From the aerial_lls directory, run:

```bash
python tools/check_complexity.py --mode check --output-root /tmp/aerial_lls-complexity
```

The checker scans every Python file in `src` and writes `complexity.json`
outside the component directory. Exit codes are 0 for success, 1 for complexity
violations and 2 for invalid inputs or analysis errors. `--mode report` retains
violations without failing; analysis errors still fail.

The checked-in mixed-channel builders and launch-pattern engines are maintained
Python source. The generator scripts mentioned in their historical headers are
absent from this tree; do not overwrite the maintained code with older
translator output. Preserve their MATLAB source mappings when extracting helpers.
