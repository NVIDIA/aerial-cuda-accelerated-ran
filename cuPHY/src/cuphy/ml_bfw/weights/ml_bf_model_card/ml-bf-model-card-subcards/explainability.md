# Explainability Subcard

## Intended Task/Domain:

Research

## Model Type:

Transformer

## Intended Users:

Telecom researchers and gNB PHY developers who call this model in place of a classical downlink beamformer.

## Output:

Other: complex downlink precoder weights. Each call is stateless. The model maps one preprocessed SRS channel to precoder weights for the co-scheduled users. It does not answer text questions and it does not remember previous calls.

## Describe how the model works:

A token transformer reads a preprocessed SRS channel and writes downlink precoder weights. Self-attention mixes the co-scheduled users so the precoder can reduce inter-user interference. The network was trained from scratch. It is not a language model.

## List the groups (or group characteristics) for which this was tested to produce comparable outcomes:

Not applicable. Inputs are synthetic radio channel matrices. Demographic and protected-class attributes are not model inputs, and the model was not tested for comparable outcomes across those groups.

## Technical Limitations and Mitigation:

Precoder quality drops when the deployment channel is outside the synthetic training distribution, for example a different antenna count, user or layer loading, delay spread, or a noisier SRS estimate than the model saw in training. Mitigation: run the model only in the antenna and loading configurations that were evaluated, and fall back to a classical precoder (regularized zero-forcing or WMMSE) if a sanity check on the model weights fails.

## Verified to have met prescribed NVIDIA quality standards:

Yes

## Performance Metrics:

Sum-rate mutual information (180 bps/Hz on the evaluation set in the main model card). Throughput and latency depend on the GPU and the number of scheduled users.

## Potential Known Risks:

If the model does not work as intended, it may return downlink precoders that leave residual inter-user interference. Throughput on that spectrum is then lower than with a classical beamformer. The failure shows up as a rate and interference error. It does not by itself create a physical safety hazard.

## Licensing:

NVIDIA Licensing/Terms and conditions
