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

% demo_sls.m — Run GPU-accelerated SLS channel model and visualize pathloss + shadowing.
%
% Usage:
%   demo_sls                          % uses default config path
%   demo_sls('path/to/config.yaml')   % specify custom config

function demo_sls(configFile)

%% Defaults
if nargin < 1 || isempty(configFile)
    configFile = fullfile(fileparts(mfilename('fullpath')), ...
                          '..', '..', 'config', 'statistic_channel_config.yaml');
end
nTti     = 10;
randSeed = 0;

%% Use the configured MEX first; otherwise find a local fallback build.
if exist('mex_sls_chan', 'file') == 0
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
    fprintf('Using MEX already on the path: %s\n', which('mex_sls_chan'));
end

%% Create SLS channel (expensive — done once)
fprintf('--- SLS channel simulation ---\n');
fprintf('Config: %s\n', configFile);
tStart = tic;
h = mex_sls_chan('create', configFile, randSeed);

%% Run channel for each TTI
info = [];
for t = 0:nTti-1
    ttiLen = 0.001;
    if ~isempty(info)
        ttiLen = info.ttiLenSec;
    end
    [cir_coe, cir_delay, cir_ntaps, info] = mex_sls_chan('run', h, t * ttiLen);
end

%% Dump pathloss + shadowing (separate from run)
pl_sf = mex_sls_chan('dump_pl_sf', h);

%% Dump pathloss + shadowing + antenna gain (uncomment to enable)
% pl_sf_ant_gain = mex_sls_chan('dump_pl_sf_ant_gain', h);

%% Save to H5 (uncomment to enable)
% mex_sls_chan('save_h5', h);
% mex_sls_chan('save_h5', h, '_mytest');

tTotal = toc(tStart);

%% Cleanup
mex_sls_chan('destroy', h);

%% Display info
fprintf('\n--- Results ---\n');
fprintf('Scenario         : %s\n', info.scenario);
fprintf('Total cells      : %d\n', info.nCell);
fprintf('UTs              : %d\n', info.nUt);
fprintf('TTIs simulated   : %d\n', nTti);
fprintf('TTI length       : %.6f s\n', info.ttiLenSec);
fprintf('Last run time    : %.2f ms\n', info.runMs);
fprintf('MATLAB wall time : %.3f s\n', tTotal);
fprintf('PL+SF matrix     : %s\n', mat2str(size(pl_sf)));
fprintf('CIR coe size     : %s\n', mat2str(size(cir_coe)));
fprintf('CIR delay size   : %s\n', mat2str(size(cir_delay)));
fprintf('Active links     : %d\n', info.nActiveLinks);
fprintf('Max taps         : %d\n', info.maxTaps);
fprintf('Antennas         : %dT x %dR\n', info.nBsAnt, info.nUeAnt);
if ~isempty(info.cfr_prbg)
    fprintf('CFR PRBG size    : %s\n', mat2str(size(info.cfr_prbg)));
end
if ~isempty(info.cfr_sc)
    fprintf('CFR SC size      : %s\n', mat2str(size(info.cfr_sc)));
end

%% CDF statistics
plVec = pl_sf(:);
fprintf('\n--- Pathloss + Shadowing CDF (dB) ---\n');
fprintf('  Min    : %8.2f dB\n', min(plVec));
fprintf('  5th %%  : %8.2f dB\n', prctile_compat(plVec, 5));
fprintf('  Median : %8.2f dB\n', median(plVec));
fprintf('  Mean   : %8.2f dB\n', mean(plVec));
fprintf('  95th %% : %8.2f dB\n', prctile_compat(plVec, 95));
fprintf('  Max    : %8.2f dB\n', max(plVec));

%% Plot heatmap
figureHeatmap = figure('Name', sprintf('SLS %s — Pathloss + Shadowing', info.scenario), ...
                       'NumberTitle', 'off', 'Position', [100 100 900 500]);

imagesc(1:info.nUt, 1:info.nCell, pl_sf);
xlabel('UT index');
ylabel('Cell index');
title(sprintf('%s — Pathloss + Shadowing (dB)  [%d cells, %d UTs]', ...
      info.scenario, info.nCell, info.nUt));
colorbar;
set(gca, 'YDir', 'normal');

if info.nCell <= 20
    set(gca, 'YTick', 1:info.nCell);
end
if info.nUt <= 30
    set(gca, 'XTick', 1:info.nUt);
end

outputDir = get_demo_output_dir();
print(figureHeatmap, fullfile(outputDir, 'sls_pathloss_shadowing.png'), '-dpng', '-r150');
fprintf('Saved figure: %s\n', fullfile(outputDir, 'sls_pathloss_shadowing.png'));

%% Plot CDF
figureCdf = figure('Name', sprintf('SLS %s — PL+SF CDF', info.scenario), ...
                   'NumberTitle', 'off', 'Position', [150 150 700 500]);

plSorted = sort(plVec);
cdfY = (1:numel(plSorted))' / numel(plSorted);
plot(plSorted, cdfY, 'b-', 'LineWidth', 1.5);
xlabel('Pathloss + Shadowing (dB)');
ylabel('CDF');
title(sprintf('%s — PL+SF CDF  [%d cells x %d UTs]', ...
      info.scenario, info.nCell, info.nUt));
grid on;
print(figureCdf, fullfile(outputDir, 'sls_pathloss_shadowing_cdf.png'), '-dpng', '-r150');
fprintf('Saved figure: %s\n', fullfile(outputDir, 'sls_pathloss_shadowing_cdf.png'));

fprintf('\nDone.\n');

end

%% Helper: select an output directory shared by MATLAB and Octave.
function outputDir = get_demo_output_dir()
    outputDir = getenv('GPU3GPPCHAN_DEMO_OUTPUT_DIR');
    if isempty(outputDir)
        outputDir = fullfile(pwd, 'gpu3gppchan_demo_output');
    end
    if ~exist(outputDir, 'dir')
        mkdir(outputDir);
    end
end

%% Helper: prctile that works in both MATLAB and Octave
function val = prctile_compat(x, p)
    xs = sort(x(:));
    n  = numel(xs);
    r  = (p / 100) * (n - 1) + 1;
    lo = floor(r);
    hi = ceil(r);
    if lo < 1, lo = 1; end
    if hi > n, hi = n; end
    frac = r - lo;
    val  = xs(lo) * (1 - frac) + xs(hi) * frac;
end
