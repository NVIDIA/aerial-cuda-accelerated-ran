% SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

% demo_tdl.m — Generate and visualize a GPU-accelerated TDL channel.

%% Parameters
nCell         = 1;
nUe           = 1;
nBsAnt        = 4;
nUeAnt        = 4;
nTti          = 10;
delayProfile  = 'A';     % Supported profiles: TDL-A through TDL-C
delaySpread   = 30;      % ns
maxDopplerShift = 5;     % Hz
scSpacingHz   = 30e3;    % 30 kHz (numerology 1)
randSeed      = 0;

%% Use the configured MEX first; otherwise find a local fallback build.
if exist('mex_tdl_chan', 'file') == 0
    componentRoot = fullfile(fileparts(mfilename('fullpath')), '..', '..');
    mexMatches = dir(fullfile(componentRoot, 'build.*', 'matlab'));
    mexCandidates = [{fullfile(componentRoot, 'build', 'matlab')}; ...
                     fullfile({mexMatches.folder}, {mexMatches.name})'];
    mexDirIndex = find(cellfun(@isfolder, mexCandidates), 1);
    if ~isempty(mexDirIndex)
        mexDir = mexCandidates{mexDirIndex};
        addpath(mexDir);
        fprintf('Added MEX directory: %s\n', mexDir);
    else
        warning('MEX build directory not found under %s — make sure the MEX is on your path.', componentRoot);
    end
else
    fprintf('Using MEX already on the path: %s\n', which('mex_tdl_chan'));
end

%% Create TDL channel (expensive — done once)
fprintf('--- TDL channel generation ---\n');
tStart = tic;
h = mex_tdl_chan('create', nCell, nUe, nBsAnt, nUeAnt, ...
                 delayProfile, delaySpread, maxDopplerShift, scSpacingHz, randSeed);

%% Run channel for each TTI
ttiLen = 0.001 / (scSpacingHz / 15e3);
cirAll = [];

cirDims = [];
for t = 0:nTti-1
    [cir, info] = mex_tdl_chan('run', h, t * ttiLen);
    if isempty(cirDims)
        cirDims = [info.firNzLen, info.nBsAnt, info.nUeAnt, info.nBatch, info.nLink];
        cirAll = zeros([cirDims, nTti]);
    end
    cirAll(:,:,:,:,:, t+1) = reshape(cir, cirDims);
end

tTotal = toc(tStart);

%% Save to H5 (uncomment to enable)
% mex_tdl_chan('save_h5', h);
% mex_tdl_chan('save_h5', h, '_mytest');

%% Cleanup
mex_tdl_chan('destroy', h);

fprintf('MATLAB wall time : %.3f s\n', tTotal);
fprintf('CIR array size   : %s\n', mat2str(size(cirAll)));
fprintf('  Dimensions: cir(tap, bsAnt, ueAnt, batch, link, tti)\n');

%% Plot — CIR magnitude for first link, first batch, first antenna pair
cirSlice = squeeze(cirAll(:, 1, 1, 1, 1, :));  % [firNzLen x nTti]

figure('Name', sprintf('TDL-%c Channel Impulse Response', delayProfile), ...
       'NumberTitle', 'off', 'Position', [100 100 900 600]);

subplot(2, 1, 1);
cirMagDb = 20 * log10(abs(cirSlice) + eps);
imagesc(1:nTti, 1:size(cirSlice, 1), cirMagDb);
xlabel('TTI index');
ylabel('Tap index');
title(sprintf('TDL-%c  |CIR| (dB) — %dT%dR, DS = %g ns, f_D = %g Hz', ...
      delayProfile, nBsAnt, nUeAnt, delaySpread, maxDopplerShift));
colorbar;
set(gca, 'YDir', 'normal');

subplot(2, 1, 2);
stem(abs(cirSlice(:, 1)), 'filled', 'MarkerSize', 4);
xlabel('Tap index');
ylabel('|h|');
title('CIR magnitude — TTI 1');
grid on;

fprintf('Done.\n');
