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

function channelMatrix = genieChannel(Chan, SimCtrl, currentTime, carrier)
%GENIECHANNEL Sample the configured channel at OFDM-symbol centers.
%
% This function observes the channel realization only.  It does not filter
% waveform samples or modify the fading-channel runtime state.

centers = symbolCenters(carrier, SimCtrl);
perSymbol = isfield(Chan, 'CDL_updateRateType') && ...
    strcmp(Chan.CDL_updateRateType, 'perSymbol');
if isfield(Chan, 'CDL2_runtimeModel') && ...
        strcmp(Chan.CDL2_runtimeModel, 'continuous-rays') && ~perSymbol
    symbolFirs = continuousRayFirs(Chan, currentTime, centers);
else
    symbolFirs = snapshotFirs(Chan, currentTime, centers);
end

response = fftshift(fft(symbolFirs, carrier.Nfft, 3), 3);
nSc = carrier.N_sc;
first = carrier.Nfft / 2 - nSc / 2 + 1;
selected = response(:, :, first:first+nSc-1, :);
channelMatrix = permute(selected, [3, 4, 2, 1]);

delaySamples = round(Chan.delay / Chan.T_samp);
subcarriers = (-nSc/2:nSc/2-1).';
delayPhase = exp(-1j * 2 * pi * delaySamples * subcarriers / carrier.Nfft);
channelMatrix = Chan.gain * channelMatrix .* delayPhase;

end

function symbolFirs = snapshotFirs(Chan, currentTime, centers)

absoluteStart = round(currentTime / Chan.T_samp);
positions = (absoluteStart + centers) / Chan.NbatchSamp;
floors = floor(positions);
lower = min(floors + 1, size(Chan.chanMatrix, 4));

nSymbols = numel(centers);
symbolFirs = zeros(Chan.Nin, Chan.Nout, Chan.lenFir, nSymbols, ...
    'like', Chan.chanMatrix);
for symbolIndex = 1:nSymbols
    symbolFirs(:, :, :, symbolIndex) = ...
        Chan.chanMatrix(:, :, :, lower(symbolIndex));
end

end

function symbolFirs = continuousRayFirs(Chan, currentTime, centers)

nSymbols = numel(centers);
nPaths = size(Chan.CDL2_pathFilters, 2);
symbolFirs = complex(zeros( ...
    Chan.Nin, Chan.Nout, Chan.lenFir, nSymbols));
times = currentTime + centers * Chan.T_samp;
for symbolIndex = 1:nSymbols
    for pathIndex = 1:nPaths
        rayCoefficients = reshape( ...
            Chan.CDL2_rayInitialCoefficients(pathIndex, :, :, :), ...
            [], Chan.Nin * Chan.Nout);
        rayPhasors = exp(1j * 2 * pi * times(symbolIndex) * ...
            Chan.CDL2_rayDopplerHz(pathIndex, :));
        pathGain = reshape(rayPhasors * rayCoefficients, ...
            Chan.Nin, Chan.Nout);
        symbolFirs(:, :, :, symbolIndex) = ...
            symbolFirs(:, :, :, symbolIndex) + ...
            pathGain .* reshape( ...
                Chan.CDL2_pathFilters(:, pathIndex), ...
                1, 1, Chan.lenFir);
    end
end

end

function centers = symbolCenters(carrier, SimCtrl)

kappa = 64;
lenCp0 = round((144*2^(-carrier.mu)+16) * ...
    kappa * carrier.T_c / carrier.T_samp);
lenCp1 = round(144*2^(-carrier.mu) * ...
    kappa * carrier.T_c / carrier.T_samp);
nSymbols = carrier.N_symb_slot;
slotInSubframe = mod( ...
    SimCtrl.global_idxSlot - 1, carrier.N_slot_subframe_mu);

centers = zeros(1, nSymbols);
nextStart = 0;
for symbolIndex = 1:nSymbols
    symbolInSubframe = slotInSubframe*nSymbols + symbolIndex;
    if symbolInSubframe == 1 || ...
            symbolInSubframe == 1 + 7*2^carrier.mu
        lenCp = lenCp0;
    else
        lenCp = lenCp1;
    end
    centers(symbolIndex) = nextStart + lenCp + (carrier.Nfft - 1)/2;
    nextStart = nextStart + lenCp + carrier.Nfft;
end

end
