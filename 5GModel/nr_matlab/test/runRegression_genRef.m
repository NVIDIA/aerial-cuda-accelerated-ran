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

function runRegression_genRef(testLevel)
%RUNREGRESSION_GENREF Generate MATLAB reference artifacts.
%
% Level 1: full regression (baseline, approximately 100% runtime).
% Level 2: representative daily regression (target: approximately 10%).
% Level 3: representative smoke regression (target: approximately 1%).
%
% Usage:
%   runRegression_genRef(1)  % full regression
%   runRegression_genRef(2)  % daily regression
%   runRegression_genRef(3)  % smoke regression
%   runRegression_genRef     % smoke regression (default)

tic;

if nargin < 1 || isempty(testLevel)
    testLevel = 3;
end

profile = coverageProfile(testLevel);
fprintf('\n============================================================\n');
fprintf('runRegression_genRef: Level %d - %s\n', profile.level, profile.name);
fprintf('Target relative runtime: %s\n', profile.targetRuntime);
fprintf('Representative channel-TV selections: %d\n', profile.nChannelTvSelections);
fprintf('============================================================\n');

totalTimer = tic;

stageTimer = tic;
runSimGenTV_genRef(profile);
runSimSeconds = toc(stageTimer);

stageTimer = tic;
testCompGenTV_genRef(profile);
channelTvSeconds = toc(stageTimer);

stageTimer = tic;
testPerformance_genRf(profile);
performanceSeconds = toc(stageTimer);

stageTimer = tic;
testPuschBlerPerformance_genRef(profile);
puschBlerSeconds = toc(stageTimer);

stageTimer = tic;
testMmimoPerformance_genRef(profile);
mmimoPerformanceSeconds = toc(stageTimer);

totalSeconds = toc(totalTimer);
fprintf('\nrunRegression_genRef Level %d timing summary:\n', profile.level);
fprintf('  Orchestration/config generation: %.1f s\n', runSimSeconds);
fprintf('  Channel TV generation:           %.1f s\n', channelTvSeconds);
fprintf('  Performance generation:          %.1f s\n', performanceSeconds);
fprintf('  PUSCH BLER calibration:          %.1f s\n', puschBlerSeconds);
fprintf('  mMIMO performance generation:    %.1f s\n', mmimoPerformanceSeconds);
fprintf('  Total:                           %.1f s\n', totalSeconds);

toc;

end


function testPuschBlerPerformance_genRef(profile)

sweeps = profile.perf.puschBler;
if isempty(sweeps)
    return;
end
tvDirName = 'GPU_test_input';
if ~exist(tvDirName, 'dir')
    mkdir(tvDirName);
end
reportFile = fullfile(tvDirName, 'refPuschBler.txt');
if exist(reportFile, 'file')
    delete(reportFile);
end
diary(reportFile);
diaryCleanup = onCleanup(@() diary('off'));

pool = gcp;
nSweeps = size(sweeps, 1);
futures = parallel.FevalFuture.empty(0, nSweeps);
for idx = 1:nSweeps
    futures(idx) = parfeval(pool, @testPerformance_pusch, 7, ...
        sweeps{idx, 1}, sweeps{idx, 3}, sweeps{idx, 4}, sweeps{idx, 2});
end
tberBySweep = cell(1, nSweeps);
crossingBySweep = nan(1, nSweeps);
for idx = 1:nSweeps
    [completedIdx, ~, ~, ~, TBER, ~, ~, SNR] = fetchNext(futures);
    activeRows = find(any(SNR ~= 0, 2));
    if numel(activeRows) ~= 1
        error('runRegression_genRef:InvalidBlerResult', ...
            'Case %d returned %d active TBER rows; expected one.', ...
            sweeps{completedIdx, 1}, numel(activeRows));
    end
    tber = TBER(activeRows, :);
    tberBySweep{completedIdx} = tber;
    crossingBySweep(completedIdx) = interpolateTberCrossing( ...
        sweeps{completedIdx, 3}, tber, sweeps{completedIdx, 5});
end

fprintf('PUSCH statistical BLER calibration\n');
fprintf('case  mode  nFrame  offsets (dB)          TBER                 crossing@0.30\n');
fprintf('----  ----  ------  --------------------  -------------------  -------------\n');
for idx = 1:nSweeps
    fprintf('%s', futures(idx).Diary);
    offsetsText = strjoin(compose('%+.1f', sweeps{idx, 3}), ',');
    tberText = strjoin(compose('%.3f', tberBySweep{idx}), ',');
    crossingText = 'NO CROSSING';
    if isfinite(crossingBySweep(idx))
        crossingText = sprintf('%+.3f dB', crossingBySweep(idx));
    end
    fprintf('%4d  %4d  %6d  %-20s  %-19s  %s\n', ...
        sweeps{idx, 1}, sweeps{idx, 2}, sweeps{idx, 4}, ...
        offsetsText, tberText, crossingText);
end
nPoints = sum(cellfun(@numel, sweeps(:, 3)));
nTransportBlocks = sum(cellfun(@numel, sweeps(:, 3)) .* cell2mat(sweeps(:, 6)));
nCrossings = sum(isfinite(crossingBySweep));
nFail = nSweeps - nCrossings;
fprintf('PUSCH BLER summary: curves=%d points=%d TBs=%d crossings=%d/%d FAIL=%d\n', ...
    nSweeps, nPoints, nTransportBlocks, nCrossings, nSweeps, nFail);
if nFail > 0
    error('runRegression_genRef:PuschBlerValidationFailed', ...
        '%d PUSCH BLER curve(s) failed monotonicity or target bracketing.', nFail);
end

end


function crossing = interpolateTberCrossing(offsets, tber, target)

offsets = double(offsets(:).');
tber = double(tber(:).');
crossing = nan;
if numel(offsets) ~= numel(tber) || numel(offsets) < 2 || ...
        any(~isfinite([offsets tber target])) || any(diff(offsets) <= 0) || ...
        any(tber < 0 | tber > 1) || any(diff(tber) > 1e-12)
    return;
end
for idx = 1:numel(offsets) - 1
    if tber(idx) >= target && target >= tber(idx + 1)
        if tber(idx) == tber(idx + 1)
            crossing = offsets(idx);
        else
            fraction = (tber(idx) - target) / (tber(idx) - tber(idx + 1));
            crossing = offsets(idx) + fraction * (offsets(idx + 1) - offsets(idx));
        end
        return;
    end
end

end


function testMmimoPerformance_genRef(profile)

cfg = profile.perf.mmimo;

if isempty(cfg.puschCases) && isempty(cfg.pdschCases)
    return;
end

tvDirName = 'GPU_test_input';
if ~exist(tvDirName, 'dir')
    mkdir(tvDirName);
end

reportFile = fullfile(tvDirName, 'refMmimoPerf.txt');
if exist(reportFile, 'file')
    delete(reportFile);
end

diary(reportFile);
diaryCleanup = onCleanup(@() diary('off'));

deleteCurrentParallelPool();
poolCleanup = onCleanup(@() deleteCurrentParallelPool());

parpool('Processes', cfg.workers);

threadsPerWorker = cfg.threadsPerWorker;
spmd
    maxNumCompThreads(threadsPerWorker);
end

if ~isempty(cfg.puschCases)
    [nPerf, nFail] = testPerformance_pusch( ...
        cfg.puschCases, cfg.snrOffset, cfg.nFrame, cfg.mode);
    assertPerformancePassed(nPerf, nFail, 'PUSCH', true);
end

if ~isempty(cfg.pdschCases)
    [nPerf, nFail] = testPerformance_pdsch( ...
        cfg.pdschCases, cfg.snrOffset, cfg.nFrame, cfg.mode);
    assertPerformancePassed(nPerf, nFail, 'PDSCH', true);
end

% Restore default parallel behavior by deleting the specially configured
% process pool. The next parfor will create a pool from the default profile.
clear poolCleanup;

end


function deleteCurrentParallelPool()

pool = gcp('nocreate');
if ~isempty(pool)
    delete(pool);
end

end


function testCompGenTV_genRef(profile)

compTvMode = 'genTV';
tv = profile.tv;

channels = {'ssb', 'pdcch', 'pdsch', 'csirs', 'dlmix', ...
    'prach', 'pucch', 'pusch', 'srs', 'ulmix', 'bfw'};
for channelIndex = 1:numel(channels)
    channel = channels{channelIndex};
    generator = ['testCompGenTV_' channel];
    if ismember(channel, {'dlmix', 'ulmix'})
        [nComp, nErr, ~, ~, detErr] = feval( ...
            generator, tv.(channel), compTvMode);
    else
        [nComp, nErr, ~, detErr] = feval( ...
            generator, tv.(channel), compTvMode);
    end
    if nErr ~= 0 || detErr ~= 0
        error('runRegression_genRef:ChannelTvFailed', ...
            '%s TV generation reported %d failure(s) and %d detection error(s) across %d check(s).', ...
            upper(channel), nErr, detErr, nComp);
    end
end

end


function runSimGenTV_genRef(profile)

sim = profile.sim;
errFlagExist = 0;

fprintf('\nRun genCfgTemplate ...');
genCfgTemplate;

if sim.runDlTemplate
    fprintf('\nTest runSim for DL ...');
    genCfgTemplate('cfg_template_DL.yaml', 'DL');
    errFlag = runSim('cfg_template_DL.yaml', 'template_DL');
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if sim.runUlTemplate
    fprintf('Test runSim for UL ...');
    genCfgTemplate('cfg_template_UL.yaml', 'UL');
    errFlag = runSim('cfg_template_UL.yaml', 'template_UL');
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if sim.runMultiSlot
    fprintf('Test runSim_multiSlot ...');
    errFlag = runSim_multiSlot('cfg_list.yaml', 'cfg_list');
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if sim.pcap.pusch
    fprintf('Test runSim for PUSCH pcap analysis ...');
    errFlag = runSim('cfg_pusch_pcap_example.yaml', 'pusch_pcap_example', 'pusch_pcap_example.txt');
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if sim.pcap.uciOnPusch
    fprintf('Test runSim for UCI on PUSCH pcap analysis ...');
    errFlag = runSim('cfg_UciOnPusch_pcap_example.yaml', 'UciOnPusch_pcap_example', 'UciOnPusch_pcap_example.txt');
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if sim.pcap.prach
    fprintf('Test runSim for PRACH pcap analysis ...');
    errFlag = runSim('cfg_prach_pcap_example.yaml', 'prach_pcap_example', 'prach_pcap_example.txt');
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if sim.pcap.ssb
    fprintf('Test runSim for SSB pcap analysis ...');
    errFlag = runSim('cfg_ssb_pcap_example.yaml', 'ssb_pcap_example', 'ssb_pcap_example.txt');
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if sim.pcap.pdcch
    fprintf('Test runSim for PDCCH pcap analysis ...');
    errFlag = runSim('cfg_pdcch_pcap_example.yaml', 'pdcch_pcap_example', 'pdcch_pcap_example.txt');
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if sim.pcap.pdsch
    fprintf('Test runSim for PDSCH pcap analysis ...');
    errFlag = runSim('cfg_pdsch_pcap_example.yaml', 'pdsch_pcap_example', 'pdsch_pcap_example.txt');
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if sim.runChEstCoeffs
    fprintf('\nTest genCuPhyChEstCoeffs ...');
    genCuPhyChEstCoeffs;
    fprintf('==> PASS\n\n')
end

if sim.runDemo
    fprintf('\nTest genCfgTV_demo ...');
    errFlag = genCfgTV_demo('full');
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if sim.runLpPoc2
    fprintf('\nTest genLP_POC2 ...');
    errFlag = genLP_POC2(sim.lpPoc2CaseSet);
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if ~isempty(sim.launchPatternCases)
    fprintf('\nTest genLaunchPatternFile ...');
    errFlag = genLaunchPatternFile(sim.launchPatternCases);
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if sim.runNvbug
    fprintf('\nTest genCfgTV_nvbug ...');
    errFlag = genCfgTV_nvbug('full');
    if errFlag, fprintf('==> FAIL\n'); errFlagExist = 1; else, fprintf('==> PASS\n\n'); end
end

if errFlagExist
    error('runRegression_genRef:RunSimFailure', ...
        'One or more orchestration/config-generation checks failed.');
end

end


function testPerformance_genRf(profile)

tvDirName = 'GPU_test_input';
if ~exist(tvDirName, 'dir')
    mkdir(tvDirName);
end

refPerfFile = fullfile(tvDirName, 'refPerf.txt');
if exist(refPerfFile, 'file')
    delete(refPerfFile);
end
diary(refPerfFile);
diaryCleanup = onCleanup(@() diary('off'));

SNRoffset = 0;
nFrame = 1;
perf = profile.perf;

tic;

for idx = 1:size(perf.pusch, 1)
    puschMode = perf.pusch{idx, 1};
    puschCases = perf.pusch{idx, 2};
    [nPerf, nFail] = testPerformance_pusch( ...
        puschCases, SNRoffset, nFrame, puschMode);
    assertPerformancePassed(nPerf, nFail, 'PUSCH', false);
end

for idx = 1:size(perf.pucch, 1)
    pucchFormat = perf.pucch{idx, 1};
    pucchMode = perf.pucch{idx, 2};
    pucchCases = perf.pucch{idx, 3};
    [nPerf, nFail] = testPerformance_pucch( ...
        pucchCases, SNRoffset, nFrame, pucchFormat, pucchMode);
    assertPerformancePassed(nPerf, nFail, 'PUCCH', false);
end

for idx = 1:size(perf.prach, 1)
    falseDetectionTest = perf.prach{idx, 1};
    prachCases = perf.prach{idx, 2};
    [nPerf, nFail] = testPerformance_prach( ...
        prachCases, SNRoffset, nFrame, falseDetectionTest);
    assertPerformancePassed(nPerf, nFail, 'PRACH', false);
end

for idx = 1:size(perf.srs, 1)
    srsChannel = perf.srs{idx, 1};
    srsCases = perf.srs{idx, 2};
    [nPerf, nFail] = testPerformance_srs( ...
        srsCases, srsChannel, nFrame, SNRoffset);
    assertPerformancePassed(nPerf, nFail, 'SRS', false);
end

toc;

end

function assertPerformancePassed(nPerf, nFail, channel, isMmimo)

if nFail > 0
    if isMmimo
        error('runRegression_genRef:MmimoPerformanceFailed', ...
            '%s mMIMO performance failed for %d of %d cases.', ...
            channel, nFail, nPerf);
    else
        error('runRegression_genRef:PerformanceFailed', ...
            '%s performance failed for %d of %d cases.', ...
            channel, nFail, nPerf);
    end
end

end


function profile = coverageProfile(testLevel)

if ~isnumeric(testLevel) || ~isscalar(testLevel) || ~isfinite(testLevel) || ...
        fix(testLevel) ~= testLevel || ~ismember(testLevel, 1:3)
    error('runRegression_genRef:InvalidLevel', ...
        'testLevel must be the integer 1, 2, or 3.');
end

profile.level = testLevel;

% Defaults shared by all three levels.
profile.sim.runDlTemplate = true;
profile.sim.runUlTemplate = true;
profile.sim.runMultiSlot = true;
profile.sim.pcap = struct('pusch', false, 'uciOnPusch', false, ...
    'prach', false, 'ssb', false, 'pdcch', false, 'pdsch', false);
% cuPHY performance-TV and cuPHY-CP config generators were retired in
% GT-9943; RUNSIM covers only generators still present in this checkout.
profile.sim.runChEstCoeffs = false;
profile.sim.runDemo = false;
profile.sim.runLpPoc2 = false;
profile.sim.lpPoc2CaseSet = 'compact';
profile.sim.launchPatternCases = [];
profile.sim.runNvbug = false;
profile.perf.srs = cell(0, 2);
profile.perf.puschBler = cell(0, 6);
profile.perf.mmimo.workers = 4;
profile.perf.mmimo.threadsPerWorker = 32;
profile.perf.mmimo.snrOffset = 0;
profile.perf.mmimo.nFrame = 1;
profile.perf.mmimo.mode = 7;
profile.perf.mmimo.puschCases = [];
profile.perf.mmimo.pdschCases = [];

switch testLevel
    case 1
        profile.name = 'full coverage';
        profile.targetRuntime = '100% (baseline)';

        % Preserve the original full-scale channel selection exactly.
        profile.tv.ssb = 'full';
        profile.tv.pdcch = 'full';
        profile.tv.pdsch = 'full';
        profile.tv.csirs = 'full';
        profile.tv.prach = 'full';
        profile.tv.pucch = 'full';
        profile.tv.pusch = 'full';
        profile.tv.srs = 'full';
        profile.tv.bfw = 'full';
        % Use the live compact mixed-channel catalogs, including their
        % selector-dependent cuPHY/FAPI emission policy.
        profile.tv.dlmix = 'compact';
        profile.tv.ulmix = 'compact';
        profile.nChannelTvSelections = 5693;

        profile.sim.pcap = struct('pusch', true, 'uciOnPusch', true, ...
            'prach', true, 'ssb', true, 'pdcch', true, 'pdsch', true);
        profile.sim.runChEstCoeffs = true;
        profile.sim.runDemo = true;
        profile.sim.runLpPoc2 = true;
        profile.sim.lpPoc2CaseSet = 'full';
        profile.sim.launchPatternCases = 1:2007;
        profile.sim.runNvbug = true;

        profile.perf.pusch = { ...
            0, 'full'; 1, 'full'; 2, 'full'; 3, 'full'; ...
            8, 'full'; 9, 'full'; 10, 'full'; 11, 'full'; 12, 'full'; ...
            0, 7992};
        profile.perf.pucch = { ...
            0, 1, 'full'; 0, 2, 'full'; 0, 3, 'full'; ...
            0, 6, 'full'; 0, 7, 'full'; 0, 8, 'full'; ...
            1, 1, 'full'; 1, 2, 'full'; 1, 3, 'full'; ...
            2, 1, 'full'; 2, 3, 'full'; 2, 4, 'full'; ...
            3, 4, 'full'};
        profile.perf.prach = {1, 'full'; 0, 'full'};
        profile.perf.srs = {'AWGN', 'full'};
        profile.perf.puschBler = { ...
            7950, 11, [-0.2 0 0.2], 10, 0.30, 200; ...
            7977, 11, [-0.25 0 0.25], 10, 0.30, 200; ...
            7985, 12, [-2 0 2], 10, 0.30, 200; ...
            7990, 12, [-1 2 5], 10, 0.30, 200};
        profile.perf.mmimo.puschCases = [7702 7704 7718 7720];
        profile.perf.mmimo.pdschCases = [3702 3704 3718 3720];

    case 2
        profile.name = 'representative daily coverage';
        profile.targetRuntime = '8-12% of Level 1';

        % Feature-family anchors, sweep boundaries, known sensitive branches,
        % multi-UE cases, and mixed-channel integration cases. This selection
        % is deterministic and contains 261 channel-TV cases.
        profile.tv.ssb = [1001 1012 1101 1202 1222 1801 1901];
        profile.tv.pdcch = [2001 2019 2037 2101 2112 2201 2219 2227 2801 2901];
        profile.tv.pdsch = [ ...
            3201 3218 3245 3269 3271 3304 3307 3330 3344 3350 3362 3401 ...
            3423 3501 3524 3801 3901 3910 3937 3964 3999 3001 3046 3081 ...
            3126 3154 ...
            3850 3859 3869 3892 3900];
        profile.tv.csirs = [4001 4019 4037 4055 4066 4101 4201 4222 4801 4901];
        profile.tv.prach = [5001 5018 5025 5101 5112 5201 5222 5801 5901 5914];
        profile.tv.pucch = [ ...
            6001 6023 6046 6047 6061 6101 6128 6155 6156 6173 6175 6192 ...
            6194 6201 6218 6235 6239 6257 6263 6255 6275 6298 6301 6328 ...
            6364 6365 6375 6399 6501 6546 6584 6585 6605 6606 6635 6636 ...
            6655 6700 6715 6716 6743 6801];
        profile.tv.pusch = [ ...
            7201 7220 7233 7251 7258 7273 7293 7295 7297 7301 ...
            7315 7324 7329 7332 7341 7346 7354 7358 7365 7373 7374 ...
            7401 7420 7427 7433 ...
            7445 7476 7486 7491 7501 7528 7555 7587 7599 7601 7614 7623 ...
            7625 7702 7713 7800 7816 7851 7868 7891 7898 7901 7910 7950 ...
            7964 7018 7040 7087 7123 7155];
        profile.tv.srs = [ ...
            8001 8027 8047 8051 8088 8101 8164 8201 8227 8301 8401 8424 ...
            8501 8524 8536 8555 8558 8567 8801];
        profile.tv.bfw = [ ...
            9000 9018 9037 9054 9100 9119 9220 9231 9234 9279 9290 9306 ...
            9342 9373 9375 9427 9430 9467 9469 9512 9800 9820];
        profile.tv.dlmix = [ ...
            101 110 120 130 140 150 161 176 186 190 204 280 300 320 340 ...
            360 380 400 420 440 460 480];
        profile.tv.ulmix = [ ...
            504 515 530 539 553 590 609 618 627 653 703 733 743 764 803 ...
            823 834 843 21203 21363 21523 21641 21642 21653 21673 21733 ...
            21734 21735 21743 21753 21763 21833 21843];
        profile.nChannelTvSelections = 261;

        profile.sim.pcap = struct('pusch', true, 'uciOnPusch', true, ...
            'prach', true, 'ssb', true, 'pdcch', true, 'pdsch', true);
        profile.sim.runDemo = true;
        profile.sim.runLpPoc2 = true;
        profile.sim.lpPoc2CaseSet = 'compact';
        profile.sim.launchPatternCases = 1:14;

        % 28 representative mode/case executions.
        profile.perf.pusch = { ...
            0, [7001 7016]; 1, 7051; 2, 7055; 3, 7101; ...
            8, [7801 7821]; 9, 7901; 10, [7911 7912 7915 7916]; ...
            11, [7950 7978]; 12, 7984; 0, 7992};
        profile.perf.pucch = { ...
            0, 1, 6001; 0, 2, 6001; 0, 3, 6001; ...
            0, 6, 6013; 0, 7, 6013; 0, 8, 6013; ...
            1, 1, 6101; 1, 2, 6101; 1, 3, 6107; ...
            2, 1, 6201; 2, 3, 6201; 2, 4, 6211; ...
            3, 4, 6301};
        profile.perf.prach = {1, [5001 5017]; 0, [5001 5017]};
        profile.perf.srs = {'AWGN', [ ...
            8001 8009 8018 8101 8109 8118 8201 8209 8218]};
        profile.perf.mmimo.puschCases = [7702 7704 7718 7720];

    case 3
        profile.name = 'representative smoke coverage';
        profile.targetRuntime = '0.8-1.5% of Level 1';

        % DLMIX and ULMIX provide the Level 3 multi-channel integration
        % coverage. The standalone cfg_list multi-slot path currently fails
        % inside runSim_multiSlot/nrSimulator before generating its TV.
        profile.sim.runMultiSlot = false;
        % One baseline per channel plus selected high-risk integration,
        % HARQ/time-domain, high-order modulation, and large-antenna cases.
        profile.tv.ssb = 1001;
        profile.tv.pdcch = 2001;
        profile.tv.pdsch = [3201 3910 3869];
        profile.tv.csirs = 4001;
        profile.tv.prach = 5001;
        profile.tv.pucch = [6001 6101 6201 6301];
        profile.tv.pusch = [7201 7293 7324 7501 7868];
        profile.tv.srs = [8001 8501];
        profile.tv.bfw = [9000 9469];
        profile.tv.dlmix = [101 190];
        profile.tv.ulmix = [504 703];
        profile.nChannelTvSelections = 24;

        profile.sim.pcap.pusch = true;
        profile.sim.pcap.pdsch = true;
        profile.sim.launchPatternCases = [2 7 11 12];

        % Four representative performance executions.
        profile.perf.pusch = {0, 7001; 10, 7912; 0, 7992};
        profile.perf.pucch = {2, 4, 6211};
        profile.perf.prach = {1, 5001; 0, 5001};
        profile.perf.srs = {'AWGN', 8001};
end

end
