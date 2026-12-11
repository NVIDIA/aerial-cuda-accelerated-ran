# scheduler

Scheduler configuration, the runtime model contract, the algorithm factory,
and the greedy scheduler and baseline scheduler allocation algorithms. `Scheduler.algorithm` selects
the policy, and `Scheduler.parameters` contains only that policy's resolved settings.
See the [scheduler guide](../guide/scheduler.md) for algorithm behavior and a
[Advanced tutorial](../tutorials/baseline_scheduler.ipynb).

::: aerial_sls.scheduler.config.Scheduler

::: aerial_sls.scheduler.model

::: aerial_sls.scheduler.factory

::: aerial_sls.scheduler.greedy

::: aerial_sls.scheduler.greedy.config.GreedyParameters

## Baseline scheduler runtime

::: aerial_sls.scheduler.baseline.config.BaselineParameters

::: aerial_sls.scheduler.baseline.scheduler.BaselinePfScheduler

::: aerial_sls.scheduler.baseline.scheduler.FrequencySearchState

The frequency-domain records separate geometry, calculated estimates and search
state:

| Record | Contents |
| --- | --- |
| `FrequencyLayout` | Physical PRB ranges, allocation members and deferred retries. |
| `FrequencyLayoutEvaluation` | A physical `layout`, aligned allocation-local estimates, and optional whole-TB estimates for new transmissions. |
| `FrequencySearchState` | The allocation search, its current `evaluation` and the initially deferred retries. |

The search state preserves the original retry checkpoint through finalization.
Pruning and finalization return a new evaluation with `new_tb_evaluations`
populated. `None` means these estimates have not been calculated; an empty tuple
means calculation completed with no new TBs, including retry-only layouts.
Allocation estimates retain local precoders and SINRs; whole-TB estimates supply
one common MCS and total TBS per new transmission. Retransmissions use their
retained HARQ parameters. Changes to the layout or allocation estimates clear or
recompute the whole-TB estimates. Callers must still run finalization before
writeback to remove unsupported transmissions; populated estimates alone do not
establish usability.

## Baseline scheduler allocation search

::: aerial_sls.scheduler.baseline.pairing.AllocationSearch
    options:
      merge_init_into_class: true

::: aerial_sls.scheduler.baseline.frequency_evaluation.FrequencyLayoutEvaluation

::: aerial_sls.scheduler.baseline.tb_eval.TransportBlockEvaluation
