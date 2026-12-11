# Aerial LLS documentation

Start with the [LLS README](../README.md) for installation and working examples.
The guides here provide the full command and Python API details.

## Run and extend LLS

| Guide | Use it for |
|---|---|
| [Command reference](lls_command_reference.md) | Selecting GenTV, MATLAB compliance, validation, and performance campaigns |
| [User API](lls_user_api.md) | Authoring scenarios, running catalog cases, emitting TVs, and inspecting results |
| [Software architecture](lls_software_architecture.md) | Understanding resolution, execution, observers, and state ownership |
| [Channel-estimation interface](channel_estimation_interface.md) | Generating PUSCH TVs with a custom estimator callback |
| [BFW interface](bfw_interface.md) | Generating beamforming TVs with a custom coefficient callback |

TV generation writes inputs for cuPHY/FAPI consumers. MATLAB compliance checks
transmitter behavior against 5G Toolbox. Link-level performance measures
receiver behavior over frames and SNR points. Record separate evidence for
each workflow.

## Specialized model guides

- [Channel-estimation model study](chest_model.md)
- [Channel-estimation runtime export](chest_runtime_export.md)
- [UMa channel](UMa.md)
- [PHY abstraction workflow](phy_abstraction_workflow.md)
- [Source complexity policy](lls_complexity.md)

## Validation records

- [runRegression validation](runRegression_validation.md) records the dated
  MATLAB and aerial_lls GenTV, compliance, performance, and runtime comparison.
- [run_perfsim validation](run_perfsim_validation.md) records the dated Group
  1–4 qualification campaigns and numerical results.

These reports describe measured campaigns at their stated dates and policies;
they are not instructions to rerun every campaign.
