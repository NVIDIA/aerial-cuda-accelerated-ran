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

% demo_cdl.m — Generate and visualize a GPU-accelerated CDL channel.

%% Parameters
nCell         = 1;
nUe           = 1;
bsAntSize     = [1 1 1 2 2];   % [M_g, N_g, M, N, P] => 4 BS antennas
ueAntSize     = [1 1 2 2 1];   % [M_g, N_g, M, N, P] => 4 UE antennas
nTti          = 10;
delayProfile  = 'A';            % Supported profiles: CDL-A through CDL-C
delaySpread   = 30;             % ns
maxDopplerShift = 10;           % Hz
scSpacingHz   = 30e3;           % 30 kHz (numerology 1)
randSeed      = 0;

nBsAnt = prod(bsAntSize);
nUeAnt = prod(ueAntSize);

%% Use the configured MEX first; otherwise find a local fallback build.
if exist('mex_cdl_chan', 'file') == 0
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
    fprintf('Using MEX already on the path: %s\n', which('mex_cdl_chan'));
end

%% Create CDL channel (expensive — done once)
fprintf('--- CDL channel generation ---\n');
tStart = tic;
h = mex_cdl_chan('create', nCell, nUe, bsAntSize, ueAntSize, ...
                 delayProfile, delaySpread, maxDopplerShift, scSpacingHz, randSeed);

%% Run channel for each TTI
ttiLen = 0.001 / (scSpacingHz / 15e3);
cirAll = [];

cirDims = [];
for t = 0:nTti-1
    [cir, info] = mex_cdl_chan('run', h, t * ttiLen);
    if isempty(cirDims)
        cirDims = [info.firNzLen, info.nBsAnt, info.nUeAnt, info.nBatch, info.nLink];
        cirAll = zeros([cirDims, nTti]);
    end
    cirAll(:,:,:,:,:, t+1) = reshape(cir, cirDims);
end

tTotal = toc(tStart);

%% Save to H5 (uncomment to enable)
% mex_cdl_chan('save_h5', h);
% mex_cdl_chan('save_h5', h, '_mytest');

%% Cleanup
mex_cdl_chan('destroy', h);

fprintf('MATLAB wall time : %.3f s\n', tTotal);
fprintf('CIR array size   : %s\n', mat2str(size(cirAll)));
fprintf('  Dimensions: cir(tap, bsAnt, ueAnt, batch, link, tti)\n');

%% Plot — CIR magnitude for first link, first batch, first antenna pair
cirSlice = squeeze(cirAll(:, 1, 1, 1, 1, :));  % [firNzLen x nTti]

figureCir = figure('Name', sprintf('CDL-%c Channel Impulse Response', delayProfile), ...
                   'NumberTitle', 'off', 'Position', [100 100 900 600]);

subplot(2, 1, 1);
cirMagDb = 20 * log10(abs(cirSlice) + eps);
imagesc(1:nTti, 1:size(cirSlice, 1), cirMagDb);
xlabel('TTI index');
ylabel('Tap index');
title(sprintf('CDL-%c  |CIR| (dB) — %dT[%s] / %dR[%s], DS = %g ns, f_D = %g Hz', ...
      delayProfile, nBsAnt, num2str(bsAntSize), nUeAnt, num2str(ueAntSize), ...
      delaySpread, maxDopplerShift));
colorbar;
set(gca, 'YDir', 'normal');

subplot(2, 1, 2);
stem(abs(cirSlice(:, 1)), 'filled', 'MarkerSize', 4);
xlabel('Tap index');
ylabel('|h|');
title('CIR magnitude — TTI 1');
grid on;

outputDir = get_demo_output_dir();
print(figureCir, fullfile(outputDir, 'cdl_cir.png'), '-dpng', '-r150');
fprintf('Saved figure: %s\n', fullfile(outputDir, 'cdl_cir.png'));

%% Antenna-pair heatmap for first tap, first TTI
if nBsAnt > 1 && nUeAnt > 1
    figureAntenna = figure('Name', 'CDL Antenna Pair CIR (tap 1, TTI 1)', ...
                           'NumberTitle', 'off', 'Position', [150 150 600 500]);
    antCir = squeeze(cirAll(1, :, :, 1, 1, 1));  % [nBsAnt x nUeAnt]
    imagesc(1:nUeAnt, 1:nBsAnt, 20 * log10(abs(antCir) + eps));
    xlabel('UE antenna');
    ylabel('BS antenna');
    title(sprintf('CDL-%c  |h(tap=1)| (dB) across antenna pairs — TTI 1', delayProfile));
    colorbar;
    set(gca, 'YDir', 'normal');
    print(figureAntenna, fullfile(outputDir, 'cdl_antenna_pairs.png'), '-dpng', '-r150');
    fprintf('Saved figure: %s\n', fullfile(outputDir, 'cdl_antenna_pairs.png'));
end

fprintf('Done.\n');

function outputDir = get_demo_output_dir()
    outputDir = getenv('GPU3GPPCHAN_DEMO_OUTPUT_DIR');
    if isempty(outputDir)
        outputDir = fullfile(pwd, 'gpu3gppchan_demo_output');
    end
    if ~exist(outputDir, 'dir')
        mkdir(outputDir);
    end
end
