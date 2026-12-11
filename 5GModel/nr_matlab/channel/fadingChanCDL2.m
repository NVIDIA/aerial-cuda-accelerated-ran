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

function [rxSampSum, Chan] = fadingChanCDL2( ...
    txSamp, Chan, ~, currentTime)
%FADINGCHANCDL2 Apply the continuous-time ray realization from genCDL2.
%
% Fixed fractional-delay filters are evaluated before the per-sample CDL
% path gains.  FIR states are retained in Chan so consecutive Channel calls
% preserve the input history without mixing states from changing filters.

validateRuntimeState(txSamp, Chan, currentTime);

numSamples = size(txSamp, 1);
numPaths = size(Chan.CDL2_pathFilters, 2);
stateLength = max(Chan.lenFir - 1, 0);
expectedStateSize = [stateLength, numPaths, Chan.Nin];
timeTolerance = 64 * eps(max(1, abs(currentTime)));
isContinuousCall = isfield(Chan, 'CDL2_nextTime') && ...
    isscalar(Chan.CDL2_nextTime) && ...
    abs(double(Chan.CDL2_nextTime) - currentTime) <= timeTolerance;
hasValidState = isfield(Chan, 'CDL2_filterState') && ...
    isequal(size(Chan.CDL2_filterState), expectedStateSize);

if isContinuousCall && hasValidState
    filterState = Chan.CDL2_filterState;
else
    filterState = complex(zeros(expectedStateSize));
end

rxSampSum = complex(zeros(numSamples, Chan.Nout));
sampleTimes = currentTime + (0:numSamples-1).' * Chan.T_samp;
chunkLength = 4096;

for idxIn = 1:Chan.Nin
    inputSignal = txSamp(:, idxIn);
    for pathIndex = 1:numPaths
        numerator = Chan.CDL2_pathFilters(:, pathIndex).';
        initialState = reshape(filterState(:, pathIndex, idxIn), ...
            [stateLength, 1]);
        [delayedSignal, finalState] = filter( ...
            numerator, 1, inputSignal, initialState);
        filterState(:, pathIndex, idxIn) = finalState;

        rayCoefficients = reshape( ...
            Chan.CDL2_rayInitialCoefficients( ...
                pathIndex, :, idxIn, :), [], Chan.Nout);
        activeRays = any(rayCoefficients ~= 0, 2);
        if ~any(activeRays)
            continue
        end
        rayCoefficients = rayCoefficients(activeRays, :);
        rayDopplerHz = Chan.CDL2_rayDopplerHz( ...
            pathIndex, activeRays);

        for firstSample = 1:chunkLength:numSamples
            lastSample = min(firstSample + chunkLength - 1, numSamples);
            sampleRange = firstSample:lastSample;
            rayPhasors = exp(1j * 2 * pi * ...
                sampleTimes(sampleRange) * rayDopplerHz);
            pathGains = rayPhasors * rayCoefficients;
            rxSampSum(sampleRange, :) = rxSampSum(sampleRange, :) + ...
                delayedSignal(sampleRange) .* pathGains;
        end
    end
end

Chan.CDL2_filterState = filterState;
Chan.CDL2_nextTime = currentTime + numSamples * Chan.T_samp;

end

function validateRuntimeState(txSamp, Chan, currentTime)

requiredFields = {'Nin', 'Nout', 'lenFir', 'T_samp', ...
    'CDL2_pathFilters', 'CDL2_rayInitialCoefficients', ...
    'CDL2_rayDopplerHz'};
for fieldIndex = 1:numel(requiredFields)
    if ~isfield(Chan, requiredFields{fieldIndex})
        error('fadingChanCDL2:MissingField', ...
            'Chan.%s is required.', requiredFields{fieldIndex});
    end
end
if ~ismatrix(txSamp) || size(txSamp, 2) ~= Chan.Nin
    error('fadingChanCDL2:InvalidInput', ...
        'txSamp must have one column per channel input antenna.');
end
if ~isscalar(currentTime) || ~isfinite(currentTime) || currentTime < 0
    error('fadingChanCDL2:InvalidTime', ...
        'currentTime must be a finite nonnegative scalar.');
end
if size(Chan.CDL2_pathFilters, 1) ~= Chan.lenFir
    error('fadingChanCDL2:InvalidPathFilters', ...
        'CDL2_pathFilters must contain Chan.lenFir rows.');
end
numPaths = size(Chan.CDL2_pathFilters, 2);
rayStateSize = [size(Chan.CDL2_rayInitialCoefficients, 1), ...
    size(Chan.CDL2_rayInitialCoefficients, 2), ...
    size(Chan.CDL2_rayInitialCoefficients, 3), ...
    size(Chan.CDL2_rayInitialCoefficients, 4)];
if rayStateSize(1) ~= numPaths || ...
        rayStateSize(3) ~= Chan.Nin || rayStateSize(4) ~= Chan.Nout
    error('fadingChanCDL2:InvalidRayState', ...
        'CDL2 ray coefficient dimensions do not match the channel.');
end
if ~isequal(size(Chan.CDL2_rayDopplerHz), rayStateSize(1:2))
    error('fadingChanCDL2:InvalidDopplerState', ...
        'CDL2_rayDopplerHz dimensions do not match the ray coefficients.');
end

end
