% SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
% SPDX-License-Identifier: Apache-2.0
%
% Licensed under the Apache License, Version 2.0 (the "License");
% you may not use this file except in compliance with the License.
% You may obtain a copy of the License at
%
% http://www.apache.org/licenses/LICENSE-2.0
%
% Unless required by applicable law or agreed to in writing, software
% distributed under the License is distributed on an "AS IS" BASIS,
% WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
% See the License for the specific language governing permissions and
% limitations under the License.

function test_genCDL2_deterministic
% Stage-by-stage deterministic comparison of genCDL2 and nrCDLChannel.

testDir = fileparts(mfilename('fullpath'));
modelDir = fileparts(testDir);
channelDir = fullfile(modelDir, 'channel');
addpath(channelDir);

profileData = load(fullfile(channelDir, 'CDLparam.mat'), 'CDLparam');
DPA = double(profileData.CDLparam.DPA_A);
PCP = double(profileData.CDLparam.PCP_A);
fixture = makeRandomFixture(size(DPA, 1), 20, 7801);

base = makeStageConfig;
compareTdlProfileAliases;
compareArrayGeometryValidation(base, fixture);
comparePathGains('static isotropic SISO', base, fixture, DPA, PCP);

doppler = base;
doppler.maximumDopplerShift = 10;
doppler.updateRateHz = 1e3;
doppler.numSnapshots = 5;
comparePathGains('Doppler isotropic SISO', doppler, fixture, DPA, PCP);

polarized = doppler;
polarized.txPolarizationAngles = 45;
comparePathGains('Doppler polarized-Tx SISO', ...
    polarized, fixture, DPA, PCP);

polarizedTx90 = doppler;
polarizedTx90.txPolarizationAngles = 90;
comparePathGains('Doppler 90deg-Tx SISO', ...
    polarizedTx90, fixture, DPA, PCP);

polarizedRx90 = doppler;
polarizedRx90.rxPolarizationAngles = 90;
comparePathGains('Doppler 90deg-Rx SISO', ...
    polarizedRx90, fixture, DPA, PCP);

directional = doppler;
directional.txPattern = '38.901';
directional.txPolarizationAngles = 45;
comparePathGains('Doppler directional-Tx SISO', ...
    directional, fixture, DPA, PCP);

directionalRx = doppler;
directionalRx.rxPattern = '38.901';
directionalRx.rxPolarizationAngles = -45;
comparePathGains('Doppler directional-Rx SISO', ...
    directionalRx, fixture, DPA, PCP);

mimo = doppler;
mimo.txArraySize = [1, 2, 2];
mimo.txPattern = '38.901';
mimo.txPolarizationAngles = [45, -45];
mimo.rxArraySize = [1, 2, 1];
mimo.rxPattern = 'isotropic';
mimo.rxPolarizationAngles = 0;
comparePathGains('Doppler directional 4x2 MIMO', ...
    mimo, fixture, DPA, PCP);
uplinkMimo = mimo;
uplinkMimo.linkDirection = 'Uplink';
comparePathGains('Doppler directional 2x4 UL', ...
    uplinkMimo, fixture, DPA, PCP);

compareFilteringAndWaveform(base, fixture, DPA, PCP);
compareDynamicMimoWaveform(mimo, fixture, DPA, PCP);
comparePerSampleDynamicMimoWaveform(mimo, fixture, DPA, PCP);
comparePerSampleDynamicMimoWaveform(uplinkMimo, fixture, DPA, PCP);
compareGenieObservation;
compareDeterministicLos(channelDir);

fprintf(['All exact deterministic CDL-A and LOS stages passed; ', ...
    'legacy fadingChan gaps are reported above.\n']);

end

function compareTdlProfileAliases
% The custom default must accept the simplified 38.141 TDL profile names.

savedRng = rng;
restoreRng = onCleanup(@() rng(savedRng)); %#ok<NASGU>
sysPar.SimCtrl.N_frame = 0.001;
channel.type = 'TDL';
channel.f_samp = 1e6;
channel.T_samp = 1e-6;
channel.Nin = 1;
channel.Nout = 1;
channel.MaximumDopplerShift = 100;
channel.MIMOCorrelation = 'Low';

profilePairs = {'TDL-A', 'TDLA30'; ...
    'TDL-B', 'TDLB100'; ...
    'TDL-C', 'TDLC300'};
for pairIndex = 1:size(profilePairs, 1)
    channel.DelayProfile = profilePairs{pairIndex, 1};
    rng(7803, 'twister');
    reference = genTDL(channel, sysPar);
    channel.DelayProfile = profilePairs{pairIndex, 2};
    rng(7803, 'twister');
    simplified = genTDL(channel, sysPar);
    assert(isequal(reference.chanMatrix, simplified.chanMatrix) && ...
        reference.lenFir == simplified.lenFir && ...
        reference.NbatchSamp == simplified.NbatchSamp, ...
        'Simplified TDL profile differs from its custom PDP.');
end

end

function compareArrayGeometryValidation(config, fixture)

[channel, ~] = makeCustomChannel(config, fixture, 1);
channel.Nout = channel.Nout + 1;
sysPar.SimCtrl.N_frame = 0.001;
assertThrows(@() genCDL2(channel, sysPar), ...
    'genCDL2:AntennaCountMismatch');

end

function compareGenieObservation

carrier.mu = 0;
carrier.T_c = 1 / (480e3 * 4096);
carrier.T_samp = 1 / (15e3 * 128);
carrier.Nfft = 128;
carrier.N_sc = 72;
carrier.N_symb_slot = 14;
carrier.N_slot_subframe_mu = 1;

channel.type = 'CDL';
channel.model_source = 'custom';
channel.CDL_updateRateType = 'perSymbol';
channel.Nin = 1;
channel.Nout = 1;
channel.lenFir = 1;
channel.NbatchSamp = 128;
channel.T_samp = carrier.T_samp;
channel.gain = 1.7;
channel.delay = 0;
channel.CFO = 0;
channel.chanMatrix = reshape(complex(0:16), 1, 1, 1, 17);

waveform = complex(ones(1920, 1));
simCtrl.global_idxSlot = 1;
simCtrl.timeDomainSim = true;
simCtrl.alg.enable_get_genie_meas = false;
simCtrl.enable_get_genie_channel_matrix = false;
[expected, ~] = Channel(waveform, channel, simCtrl, carrier);

simCtrl.enable_get_genie_channel_matrix = true;
[actual, observedChannel] = Channel(waveform, channel, simCtrl, carrier);
assert(isequal(actual, expected), ...
    'Genie observation changed the time-domain channel waveform.');
assert(abs(actual(129) - channel.gain) < 1e-12, ...
    'CDL waveform must apply the same gain as the genie observation.');
assert(isequal(size(observedChannel.chanMatrix_FD_oneSlot), [72, 14]), ...
    'Genie channel matrix has unexpected dimensions.');
assert(all(isfinite(observedChannel.chanMatrix_FD_oneSlot), 'all'), ...
    'Genie channel matrix contains non-finite values.');
assert(abs(observedChannel.chanMatrix_FD_oneSlot(1, 2) - ...
    channel.gain) < 1e-12, ...
    'Per-symbol genie observation must use the waveform FIR batch.');

channel.CDL2_runtimeModel = 'continuous-rays';
[legacyWaveform, legacyObservation] = Channel( ...
    waveform, channel, simCtrl, carrier);
assert(isequal(legacyWaveform, actual) && ...
    isequal(legacyObservation.chanMatrix_FD_oneSlot, ...
    observedChannel.chanMatrix_FD_oneSlot), ...
    'Per-symbol CDL routed waveform and genie observation differently.');

channel.CDL_updateRateType = 'perSample';
channel = rmfield(channel, 'CDL2_runtimeModel');
[sampleWaveform, sampleObservation] = Channel( ...
    waveform, channel, simCtrl, carrier);
assert(abs(sampleWaveform(129) - channel.gain) < 1e-12 && ...
    abs(sampleObservation.chanMatrix_FD_oneSlot(1, 2) - ...
    channel.gain) < 1e-12, ...
    'Snapshot genie observation must use the waveform FIR batch without interpolation.');

end

function compareDeterministicLos(channelDir)

profileData = load(fullfile(channelDir, 'CDLparam.mat'), 'CDLparam');
config = makeStageConfig;
config.losInitialPhase = 37;
savedRandomState = rng;
restoreRandomState = onCleanup(@() rng(savedRandomState));

for profile = {'CDL-D', 'CDL-E'}
    profileName = profile{1};
    profileLetter = profileName(end);
    DPA = double(profileData.CDLparam.(['DPA_' profileLetter]));
    fixture = makeRandomFixture(size(DPA, 1), 20, 7802);

    rng(11);
    [first, ~] = makeCustomChannel( ...
        config, fixture, 1, profileName);
    rng(23);
    [second, ~] = makeCustomChannel( ...
        config, fixture, 1, profileName);
    assert(isequal(first.chanMatrix, second.chanMatrix) && ...
        isequal(first.CDL2_pathGains, second.CDL2_pathGains), ...
        'Explicit %s LOS realization changed with the global RNG.', ...
        profileName);

    waveform = exp(1j * 2 * pi * (0:511).' / 17);
    [firstWaveform, ~] = fadingChanCDL2( ...
        waveform, first, struct, 0);
    [secondWaveform, ~] = fadingChanCDL2( ...
        waveform, second, struct, 0);
    assert(isequal(firstWaveform, secondWaveform), ...
        'Explicit %s LOS waveform changed with the global RNG.', ...
        profileName);

    sysPar.SimCtrl.N_frame = 0.1;
    missingPhase = rmfield(first, 'CDL2_LOSInitialPhase');
    assertThrows(@() genCDL2(missingPhase, sysPar), ...
        'genCDL2:MissingLosInitialPhase');
    complexPhase = first;
    complexPhase.CDL2_LOSInitialPhase = 37 + 1i;
    assertThrows(@() genCDL2(complexPhase, sysPar), ...
        'genCDL2:InvalidOptionalControl');

    if strcmp(profileName, 'CDL-D')
        customized = first;
        customized.DelayProfile = 'CDL_customized';
        customized.CDL_DPA = DPA;
        customized.CDL_PCP = ...
            double(profileData.CDLparam.PCP_D);
        customized.CDL_LOSPathIndex = 1;
        customLos = genCDL2(customized, sysPar);
        assert(isequal(customLos.chanMatrix, first.chanMatrix), ...
            'Customized LOS realization differs from CDL-D source.');

        customized.type = 'CDL';
        customized.model_source = 'MATLAB5Gtoolbox';
        sysPar.Chan = {customized};
        sysPar.carrier.T_samp = customized.T_samp;
        sysPar.carrier.f_samp = customized.f_samp;
        sysPar.SimCtrl.gNB.Nant = 1;
        sysPar.SimCtrl.UE = {struct('Nant', 1)};
        assertThrows(@() initChan(sysPar, 1, 'DL'), ...
            'initChan:UnsupportedCustomCdlLos');
    end
end

clear restoreRandomState

end

function assertThrows(action, expectedIdentifier)

try
    action();
catch exception
    assert(strcmp(exception.identifier, expectedIdentifier), ...
        'Expected %s, got %s.', expectedIdentifier, ...
        exception.identifier);
    return;
end
error('Expected error %s was not raised.', expectedIdentifier);

end

function comparePerSampleDynamicMimoWaveform( ...
    config, fixture, DPA, PCP)

config.sampleRate = 1.92e6;
config.delaySpread = 300e-9;
config.maximumDopplerShift = 400;
config.updateRateHz = config.sampleRate;
config.numSnapshots = 4097;
if strcmp(config.linkDirection, 'Downlink')
    antennaLabel = '4x2 DL';
else
    antennaLabel = '2x4 UL';
end

[customChannel, ~] = makeCustomChannel( ...
    config, fixture, config.numSnapshots);
toolboxChannel = makeToolboxChannel(config, fixture, DPA, PCP);
waveformLength = config.numSnapshots;
sampleIndex = (0:waveformLength-1).';
numTxAntennas = getNumChannelInputs(config);
waveform = complex(zeros(waveformLength, numTxAntennas));
for tx = 1:numTxAntennas
    waveform(:, tx) = exp(1j * 2 * pi * ...
        ((0.017 * tx) * sampleIndex + ...
         (0.0000013 * tx) * sampleIndex.^2));
end

toolboxWaveform = toolboxChannel(waveform);
customWaveform = fadingChan(waveform, customChannel, struct, 0);
[runtimeWaveform, ~] = fadingChanCDL2( ...
    waveform, customChannel, struct, 0);
release(toolboxChannel);

[splitChannel, ~] = makeCustomChannel( ...
    config, fixture, config.numSnapshots);
splitIndex = 1733;
[firstPart, splitChannel] = fadingChanCDL2( ...
    waveform(1:splitIndex, :), splitChannel, struct, 0);
[secondPart, ~] = fadingChanCDL2( ...
    waveform(splitIndex+1:end, :), splitChannel, struct, ...
    splitIndex / config.sampleRate);
splitWaveform = [firstPart; secondPart];

[dispatchChannel, ~] = makeCustomChannel( ...
    config, fixture, config.numSnapshots);
dispatchChannel.type = 'CDL';
dispatchChannel.model_source = 'custom';
dispatchChannel.gain = 1;
dispatchChannel.delay = 0;
dispatchChannel.CFO = 0;
SimCtrl = struct;
SimCtrl.alg.enable_get_genie_meas = false;
SimCtrl.enable_get_genie_channel_matrix = false;
SimCtrl.timeDomainSim = true;
SimCtrl.global_idxSlot = 1;
carrier.mu = 0;
[dispatchWaveform, ~] = Channel( ...
    waveform, dispatchChannel, SimCtrl, carrier);

[relativeRms, maximumAbsoluteError, bestShift] = ...
    alignedResidual(customWaveform, toolboxWaveform, 16);
fprintf(['per-sample fadingChan %-6s relRMS=%9.3g  ', ...
    'maxAbs=%9.3g  shift=%d samples\n'], antennaLabel, ...
    relativeRms, maximumAbsoluteError, bestShift);
[runtimeRelativeRms, runtimeMaximumAbsoluteError, runtimeBestShift] = ...
    alignedResidual(runtimeWaveform, toolboxWaveform, 16);
fprintf(['per-sample fadingChanCDL2 %-6s relRMS=%9.3g  ', ...
    'maxAbs=%9.3g  shift=%d samples\n'], antennaLabel, ...
    runtimeRelativeRms, runtimeMaximumAbsoluteError, runtimeBestShift);
assert(relativeRms > 1e-3, ...
    'Expected the localized test to expose fadingChan state handling.');
assert(runtimeBestShift == 0 && runtimeRelativeRms < 1e-12, ...
    ['Per-sample genCDL2 waveform through fadingChanCDL2 ', ...
     'does not match nrCDLChannel.']);
assert(relativeRmsDifference(splitWaveform, runtimeWaveform) < 1e-12, ...
    'fadingChanCDL2 does not preserve FIR state across consecutive calls.');
assert(relativeRmsDifference(dispatchWaveform, runtimeWaveform) < 1e-12, ...
    'Channel does not dispatch custom genCDL2 channels correctly.');

end

function compareDynamicMimoWaveform(config, fixture, DPA, PCP)

[customChannel, ~] = makeCustomChannel( ...
    config, fixture, config.numSnapshots);
toolboxChannel = makeToolboxChannel(config, fixture, DPA, PCP);
samplesPerSnapshot = round(config.sampleRate / config.updateRateHz);
waveformLength = (config.numSnapshots - 1) * samplesPerSnapshot + 1;
sampleIndex = (0:waveformLength-1).';
numTxAntennas = prod(config.txArraySize);
waveform = complex(zeros(waveformLength, numTxAntennas));
for tx = 1:numTxAntennas
    waveform(:, tx) = exp(1j * 2 * pi * ...
        ((0.017 * tx) * sampleIndex + ...
         (0.0000013 * tx) * sampleIndex.^2));
end

toolboxWaveform = toolboxChannel(waveform);
customWaveform = fadingChan(waveform, customChannel, struct, 0);
interpolatedWaveform = applyInterpolatedBatchedFir( ...
    waveform, customChannel, 0);
release(toolboxChannel);
[relativeRms, maximumAbsoluteError, bestShift] = ...
    alignedResidual(customWaveform, toolboxWaveform, 16);
fprintf(['legacy gap: per-symbol ZOH 4x2 relRMS=%9.3g  ', ...
    'maxAbs=%9.3g  shift=%d samples\n'], ...
    relativeRms, maximumAbsoluteError, bestShift);
[interpolatedRelativeRms, interpolatedMaximumAbsoluteError, ...
    interpolatedBestShift] = alignedResidual( ...
        interpolatedWaveform, toolboxWaveform, 16);
fprintf(['diagnostic: linear interp 4x2 relRMS=%9.3g  ', ...
    'maxAbs=%9.3g  shift=%d samples\n'], ...
    interpolatedRelativeRms, interpolatedMaximumAbsoluteError, ...
    interpolatedBestShift);
assert(relativeRms > 1e-3, ...
    'Expected the localized test to expose the per-symbol ZOH gap.');

end

function rxSampSum = applyInterpolatedBatchedFir( ...
    txSamp, Chan, currentTime)

txSamp = txSamp.';
[~, lenSamp] = size(txSamp);
numBatches = ceil(lenSamp / Chan.NbatchSamp);
startBatch = floor(currentTime / (Chan.T_samp * Chan.NbatchSamp));
rxSampSum = complex(zeros(Chan.Nout, lenSamp));

for idxIn = 1:Chan.Nin
    inputHistory = complex(zeros(1, Chan.lenFir - 1));
    for idxBatch = 1:numBatches
        startSample = (idxBatch - 1) * Chan.NbatchSamp + 1;
        endSample = min(idxBatch * Chan.NbatchSamp, lenSamp);
        inputBlock = txSamp(idxIn, startSample:endSample);
        extendedInput = [inputHistory, inputBlock];
        alpha = (0:numel(inputBlock)-1) / Chan.NbatchSamp;
        currentMatrixIndex = idxBatch + startBatch;
        nextMatrixIndex = min(currentMatrixIndex + 1, ...
            size(Chan.chanMatrix, 4));
        for idxOut = 1:Chan.Nout
            currentCoefficients = reshape(Chan.chanMatrix( ...
                idxIn, idxOut, :, currentMatrixIndex), ...
                [1, Chan.lenFir]);
            nextCoefficients = reshape(Chan.chanMatrix( ...
                idxIn, idxOut, :, nextMatrixIndex), ...
                [1, Chan.lenFir]);
            currentFiltered = filter( ...
                currentCoefficients, 1, extendedInput);
            nextFiltered = filter(nextCoefficients, 1, extendedInput);
            currentFiltered = currentFiltered(Chan.lenFir:end);
            nextFiltered = nextFiltered(Chan.lenFir:end);
            filteredBlock = (1 - alpha) .* currentFiltered + ...
                alpha .* nextFiltered;
            rxSampSum(idxOut, startSample:endSample) = ...
                rxSampSum(idxOut, startSample:endSample) + filteredBlock;
        end
        inputHistory = extendedInput(end-Chan.lenFir+2:end);
    end
end

rxSampSum = rxSampSum.';

end

function compareFilteringAndWaveform(config, fixture, DPA, PCP)

config.numSnapshots = 1;
[customChannel, ~] = makeCustomChannel(config, fixture, 1);
toolboxChannel = makeToolboxChannel(config, fixture, DPA, PCP);

impulseLength = 256;
impulse = complex(zeros(impulseLength, 1));
impulse(1) = 1;
toolboxImpulse = toolboxChannel(impulse);
[customImpulse, customChannel] = fadingChanCDL2( ...
    impulse, customChannel, struct, 0);
release(toolboxChannel);
[impulseRelativeRms, impulseMaxAbs, bestShift] = ...
    alignedResidual(customImpulse, toolboxImpulse, 64);
fprintf(['delay-filtered SISO impulse      relRMS=%9.3g  ', ...
    'maxAbs=%9.3g  shift=%d samples\n'], ...
    impulseRelativeRms, impulseMaxAbs, bestShift);
assert(bestShift == 0 && impulseRelativeRms < 1e-12, ...
    'genCDL2 impulse response does not match nrCDLChannel.');

toolboxChannel = makeToolboxChannel(config, fixture, DPA, PCP);
waveformLength = 8192;
sampleIndex = (0:waveformLength-1).';
waveform = exp(1j * 2 * pi * (0.071 * sampleIndex + ...
    0.000013 * sampleIndex.^2));
toolboxWaveform = toolboxChannel(waveform);
[customWaveform, ~] = fadingChanCDL2( ...
    waveform, customChannel, struct, 0);
release(toolboxChannel);
[waveformRelativeRms, waveformMaxAbs, waveformShift] = ...
    alignedResidual(customWaveform, toolboxWaveform, 64);
fprintf(['delay-filtered SISO waveform     relRMS=%9.3g  ', ...
    'maxAbs=%9.3g  shift=%d samples\n'], ...
    waveformRelativeRms, waveformMaxAbs, waveformShift);
assert(waveformShift == 0 && waveformRelativeRms < 1e-12, ...
    'genCDL2 static waveform does not match nrCDLChannel.');

end

function [bestRelativeRms, bestMaximumAbsoluteError, bestShift] = ...
    alignedResidual(candidate, reference, maximumShift)

bestRelativeRms = inf;
bestMaximumAbsoluteError = inf;
bestShift = 0;
for shift = -maximumShift:maximumShift
    if shift >= 0
        candidateAligned = candidate(1+shift:end, :);
        referenceAligned = reference(1:end-shift, :);
    else
        candidateAligned = candidate(1:end+shift, :);
        referenceAligned = reference(1-shift:end, :);
    end
    residual = candidateAligned - referenceAligned;
    relativeRms = norm(residual(:)) / ...
        max(norm(referenceAligned(:)), realmin);
    if relativeRms < bestRelativeRms
        bestRelativeRms = relativeRms;
        bestMaximumAbsoluteError = max(abs(residual(:)));
        bestShift = shift;
    end
end

end

function value = relativeRmsDifference(candidate, reference)

value = norm(candidate(:) - reference(:)) / ...
    max(norm(reference(:)), realmin);

end

function fixture = makeRandomFixture(numClusters, numRays, seed)

randomStream = RandStream('Threefry', 'Seed', seed);
fixture.initialPhasesDeg = 360 * ...
    (rand(randomStream, numClusters, numRays, 4) - 0.5);
fixture.rayCoupling = zeros(numClusters, numRays, 3);
for n = 1:numClusters
    for couplingType = 1:3
        fixture.rayCoupling(n, :, couplingType) = ...
            randperm(randomStream, numRays);
    end
end

end

function config = makeStageConfig

config.sampleRate = 30.72e6;
config.delaySpread = 30e-9;
config.maximumDopplerShift = 0;
config.updateRateHz = 1e3;
config.numSnapshots = 1;
config.txArraySize = [1, 1, 1];
config.txSpacing = [0.5, 0.5];
config.txPolarizationAngles = 0;
config.txPattern = 'isotropic';
config.rxArraySize = [1, 1, 1];
config.rxSpacing = [0.5, 0.5];
config.rxPolarizationAngles = 0;
config.rxPattern = 'isotropic';
config.linkDirection = 'Downlink';

end

function comparePathGains(stageName, config, fixture, DPA, PCP)

[customChannel, customTimes] = makeCustomChannel( ...
    config, fixture, config.numSnapshots);
toolboxChannel = makeToolboxChannel(config, fixture, DPA, PCP);

samplesPerSnapshot = round(config.sampleRate / config.updateRateHz);
numInputSamples = (config.numSnapshots - 1) * samplesPerSnapshot + 1;
numTxAntennas = getNumChannelInputs(config);
[~, toolboxPathGains, toolboxTimes] = toolboxChannel( ...
    complex(zeros(numInputSamples, numTxAntennas)));
release(toolboxChannel);

assert(size(toolboxPathGains, 1) >= config.numSnapshots, ...
    'nrCDLChannel returned fewer path-gain snapshots than expected.');
toolboxPathGains = toolboxPathGains(1:config.numSnapshots, :, :, :);
toolboxTimes = toolboxTimes(1:config.numSnapshots);
customPathGains = customChannel.CDL2_pathGains( ...
    1:config.numSnapshots, :, :, :);

timeError = max(abs(toolboxTimes(:) - customTimes(:)));
residual = customPathGains - toolboxPathGains;
relativeRms = norm(residual(:)) / ...
    max(norm(toolboxPathGains(:)), realmin);
maximumAbsoluteError = max(abs(residual(:)));

fprintf(['%-32s relRMS=%9.3g  maxAbs=%9.3g  ', ...
    'timeErr=%9.3g s\n'], stageName, relativeRms, ...
    maximumAbsoluteError, timeError);
assert(timeError < 32 * eps(max(1, max(abs(toolboxTimes)))), ...
    'genCDL2 snapshot times do not match nrCDLChannel.');
assert(relativeRms < 1e-12, ...
    'genCDL2 deterministic path gains do not match nrCDLChannel.');

end

function [customChannel, timeSequence] = makeCustomChannel( ...
    config, fixture, numSnapshots, delayProfile)

if nargin < 4
    delayProfile = 'CDL-A';
end

Chan = struct;
Chan.DelayProfile = delayProfile;
Chan.DelaySpread = config.delaySpread;
Chan.MaximumDopplerShift = config.maximumDopplerShift;
Chan.f_samp = config.sampleRate;
Chan.T_samp = 1 / config.sampleRate;
Chan.UE_AntArraySize = config.rxArraySize;
Chan.UE_AntSpacing = config.rxSpacing;
Chan.UE_AntPolarizationAngles = config.rxPolarizationAngles;
Chan.UE_AntPattern = config.rxPattern;
Chan.gNB_AntArraySize = config.txArraySize;
Chan.gNB_AntSpacing = config.txSpacing;
Chan.gNB_AntPolarizationAngles = config.txPolarizationAngles;
Chan.gNB_AntPattern = config.txPattern;
Chan.link_direction = config.linkDirection;
if strcmp(config.linkDirection, 'Downlink')
    Chan.Nin = prod(config.txArraySize);
    Chan.Nout = prod(config.rxArraySize);
else
    Chan.Nin = prod(config.rxArraySize);
    Chan.Nout = prod(config.txArraySize);
end
Chan.CDL2_updateRateHz = config.updateRateHz;
Chan.CDL2_InitialPhases = fixture.initialPhasesDeg;
Chan.CDL2_RayCoupling = fixture.rayCoupling;
if isfield(config, 'losInitialPhase')
    Chan.CDL2_LOSInitialPhase = config.losInitialPhase;
end
Chan.CDL2_savePathGains = true;
Chan.UE_VelocityDirection = [90, 0];

samplesPerSnapshot = round(config.sampleRate / config.updateRateHz);
duration = numSnapshots * samplesPerSnapshot / config.sampleRate;
SysPar = struct;
SysPar.SimCtrl.N_frame = duration / 10e-3;
customChannel = genCDL2(Chan, SysPar);
timeSequence = (0:numSnapshots-1).' * ...
    customChannel.NbatchSamp / config.sampleRate;

end

function cdl = makeToolboxChannel(config, fixture, DPA, PCP)

cdl = nrCDLChannel;
cdl.DelayProfile = 'Custom';
cdl.PathDelays = DPA(:, 1).' * config.delaySpread;
cdl.AveragePathGains = DPA(:, 2).';
cdl.AnglesAoA = DPA(:, 3).';
cdl.AnglesAoD = DPA(:, 4).';
cdl.AnglesZoA = DPA(:, 5).';
cdl.AnglesZoD = DPA(:, 6).';
cdl.AngleSpreads = [PCP(2), PCP(1), PCP(4), PCP(3)];
cdl.XPR = PCP(5);
cdl.RayCoupling = fixture.rayCoupling;
cdl.InitialPhases = fixture.initialPhasesDeg;
cdl.HasLOSCluster = false;
cdl.NumStrongestClusters = 0;
cdl.MaximumDopplerShift = config.maximumDopplerShift;
cdl.UTDirectionOfTravel = [0; 90];
cdl.SampleRate = config.sampleRate;
if config.maximumDopplerShift > 0
    cdl.SampleDensity = config.updateRateHz / ...
        (2 * config.maximumDopplerShift);
end
cdl.NormalizePathGains = true;
cdl.NormalizeChannelOutputs = false;

cdl.TransmitAntennaArray.Size = [config.txArraySize, 1, 1];
cdl.TransmitAntennaArray.ElementSpacing = [config.txSpacing, 1, 1];
cdl.TransmitAntennaArray.PolarizationAngles = ...
    config.txPolarizationAngles;
cdl.TransmitAntennaArray.Element = config.txPattern;
cdl.TransmitAntennaArray.PolarizationModel = 'Model-2';
cdl.ReceiveAntennaArray.Size = [config.rxArraySize, 1, 1];
cdl.ReceiveAntennaArray.ElementSpacing = [config.rxSpacing, 1, 1];
cdl.ReceiveAntennaArray.PolarizationAngles = ...
    config.rxPolarizationAngles;
cdl.ReceiveAntennaArray.Element = config.rxPattern;
cdl.ReceiveAntennaArray.PolarizationModel = 'Model-2';
if strcmp(config.linkDirection, 'Uplink')
    swapTransmitAndReceive(cdl);
end

end

function numInputs = getNumChannelInputs(config)

if strcmp(config.linkDirection, 'Downlink')
    numInputs = prod(config.txArraySize);
else
    numInputs = prod(config.rxArraySize);
end

end
