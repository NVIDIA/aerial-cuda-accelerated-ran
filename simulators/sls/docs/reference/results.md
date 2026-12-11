# Results

Simulation outputs are split between run-wide metadata, directional link
results, and optional scheduler statistics. Start with `SimResults`, then select
`downlink` or `uplink` to access a `LinkResults` instance.

| Need | Type |
|---|---|
| Select a direction and inspect run timing | [`SimResults`](#simresults) |
| Read KPIs, tensors, and plots for one link | [`LinkResults`](#linkresults) |
| Inspect packet outcomes and completion latency | [`TrafficResults`](#trafficresults), [`FileResult`](#fileresult) |
| Inspect completed scheduling decisions | [`SchedulerStats`](#schedulerstats) |
| Inspect timing and feedback occasions | [`RunMetadata`](#runmetadata), [`FeedbackStats`](#feedbackstats) |
| Extend trial aggregation | [`TrialStats`](#trialstats) |

## Primary results

### SimResults

::: aerial_sls.results.SimResults
    options:
      show_root_heading: false
      heading_level: 4
      filters: ["!^_", "!^format_scheduler_priorities$"]

### LinkResults

::: aerial_sls.results.LinkResults
    options:
      show_root_heading: false
      heading_level: 4
      filters: ["!^_", "!^format_scheduler_priorities$"]

## Supporting data

### TrafficResults

::: aerial_sls.results.TrafficResults
    options:
      show_root_heading: false
      heading_level: 4

### FileResult

::: aerial_sls.results.FileResult
    options:
      show_root_heading: false
      heading_level: 4

### TrafficHistory

::: aerial_sls.results.TrafficHistory
    options:
      show_root_heading: false
      heading_level: 4

### TrafficContext

::: aerial_sls.results.TrafficContext
    options:
      show_root_heading: false
      heading_level: 4

### SchedulerStats

::: aerial_sls.results.SchedulerStats
    options:
      show_root_heading: false
      heading_level: 4

### RunMetadata

::: aerial_sls.results.RunMetadata
    options:
      show_root_heading: false
      heading_level: 4

### FeedbackStats

::: aerial_sls.results.FeedbackStats
    options:
      show_root_heading: false
      heading_level: 4

### TrialStats

::: aerial_sls.results.TrialStats
    options:
      show_root_heading: false
      heading_level: 4
