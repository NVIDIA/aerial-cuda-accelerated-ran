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

function result = runRegression2(options)
%RUNREGRESSION2 Unified, selectable MATLAB regression driver.
%
% This driver owns the Level 0/1/2/3 coverage definitions and supports
% channel and workload selection.
%
% Examples:
%   runRegression2
%   runRegression2(Level=2, Mode="gentv", Workers=32)
%   runRegression2(Level=3, Channel="pdsch,pusch", Mode="compliance")
%   runRegression2(Level=1, Channel=["pusch","pucch"], ...
%       Mode="performance", Workers=32, ThreadsPerWorker=8)
%   runRegression2(Level=2, Mode="gentv", ...
%       WorkDir="/dev/shm/nr_matlab_L2", ...
%       Output="validation/matlab_gentv_level2.log")
%
% Name-value options:
%   Level              0=full selectors, 1=compact selectors,
%                      2=daily, 3=smoke (default: 3)
%   Channel            "all", a channel name, a comma-separated string, or
%                      a string/cell array. Supported names are runsim, ssb,
%                      pdcch, pdsch, csirs, dlmix, prach, pucch, pusch, srs,
%                      ulmix, and bfw (default: "all").
%   Mode               "all", "gentv", "compliance", or "performance"
%                      (default: "all").
%   Workers            Process-pool size. Zero preserves MATLAB's default
%                      pool behavior (default: 32). Level-1 mMIMO
%                      performance temporarily uses its dedicated 4-process
%                      pool regardless of this setting.
%   ThreadsPerWorker   Native numerical threads per process worker. Zero
%                      preserves MATLAB's default (default: 0). Level-1
%                      mMIMO performance uses 32 threads per worker.
%   WorkDir            Generated configs, TVs, and performance reports are
%                      written here. Default is the nr_matlab directory.
%   Output             Optional console transcript file. A relative path is
%                      resolved against the caller's current directory.
%
% Compliance is supported for SSB, PDCCH, PDSCH, CSI-RS, PRACH, PUCCH,
% PUSCH, and SRS. Performance selections are profile-dependent and cover
% ordinary PUSCH/PUCCH/PRACH/SRS plus mMIMO PUSCH/PDSCH. BFW, DLMIX, ULMIX,
% and RUNSIM are skipped in unsupported modes when Channel="all".

arguments
    options.Level (1, 1) double = 3
    options.Channel = "all"
    options.Mode (1, 1) string = "all"
    options.Workers (1, 1) double = 32
    options.ThreadsPerWorker (1, 1) double = 0
    options.WorkDir (1, 1) string = ""
    options.Output (1, 1) string = ""
end

validateIntegerOption(options.Level, 0, 3, 'Level');
validateIntegerOption(options.Workers, 0, inf, 'Workers');
validateIntegerOption(options.ThreadsPerWorker, 0, inf, 'ThreadsPerWorker');

modelRoot = fileparts(mfilename('fullpath'));
testRoot = fullfile(modelRoot, 'test');
callerDir = pwd;
addModelPath(modelRoot);

[selectedChannels, selectedAll] = normalizeChannels(options.Channel);
selectedModes = normalizeModes(options.Mode);
profile = coverageProfile2(options.Level);

workDir = resolvePath(options.WorkDir, modelRoot, callerDir);
if ~isfolder(workDir)
    mkdir(workDir);
end
prepareWorkDirAssets(testRoot, workDir);

outputFile = "";
if strlength(options.Output) > 0
    outputFile = resolvePath(options.Output, "", callerDir);
    outputParent = fileparts(outputFile);
    if ~isempty(outputParent) && ~isfolder(outputParent)
        mkdir(outputParent);
    end
    diary(char(outputFile));
end
diaryCleanup = onCleanup(@() stopDiary(outputFile));

previousDir = pwd;
cd(workDir);
directoryCleanup = onCleanup(@() cd(previousDir));

poolCleanup = configureParallelPool(options.Workers, options.ThreadsPerWorker); %#ok<NASGU>

fprintf('\n============================================================\n');
fprintf('runRegression2: Level %d - %s\n', profile.level, profile.name);
fprintf('Selected channels: %s\n', strjoin(selectedChannels, ','));
fprintf('Selected mode: %s\n', lower(options.Mode));
if options.Workers == 0
    fprintf('Process workers: MATLAB default\n');
else
    fprintf('Process workers: %d\n', options.Workers);
end
if options.ThreadsPerWorker == 0
    fprintf('Native numerical threads per worker: MATLAB default\n');
else
    fprintf('Native numerical threads per worker: %d\n', options.ThreadsPerWorker);
end
fprintf('Output workdir: %s\n', workDir);
fprintf('RUNSIM selects the profile''s runSimGenTV orchestration/configuration wave.\n');
fprintf('============================================================\n');

stages = emptyStages();
runTimer = tic;
aborted = false;

if ismember("gentv", selectedModes)
    for channel = selectedChannels
        if channel == "runsim"
            [stage, failed] = executeRunSim(profile);
        else
            [stage, failed] = executeChannelTv(channel, profile.tv.(channel), 'genTV');
        end
        stages(end + 1) = stage; %#ok<AGROW>
        if failed
            aborted = true;
            break;
        end
    end
    if ismember(profile.level, [0 1])
        nDeleted = deleteGeneratedFiles(fullfile( ...
            'GPU_test_input', 'disabled_*'));
        fprintf('Removed %d disabled GenTV files.\n', nDeleted);
    end
end

if ~aborted && ismember("compliance", selectedModes)
    complianceChannels = ["ssb", "pdcch", "pdsch", "csirs", ...
        "prach", "pucch", "pusch", "srs"];
    unsupported = setdiff(selectedChannels, complianceChannels, 'stable');
    if ~selectedAll && lower(options.Mode) == "compliance" && ~isempty(unsupported)
        details = "compliance is unavailable for " + strjoin(unsupported, ',');
        fprintf('\n%s\n', details);
        stages(end + 1) = makeStage(unsupported(1), "compliance", ...
            "FAIL", 0, details);
        aborted = true;
    else
        for channel = selectedChannels
            if ~ismember(channel, complianceChannels)
                stages(end + 1) = makeStage(channel, "compliance", ...
                    "SKIP", 0, "no compliance backend"); %#ok<AGROW>
                continue;
            end
            [stage, failed] = executeChannelTv( ...
                channel, profile.tv.(channel), 'testCompliance');
            stages(end + 1) = stage; %#ok<AGROW>
            if failed
                aborted = true;
                break;
            end
        end
    end
end

if ~aborted && ismember("performance", selectedModes)
    available = performanceChannels(profile);
    runnable = intersect(selectedChannels, available, 'stable');
    unsupported = setdiff(selectedChannels, available, 'stable');
    if ~selectedAll && lower(options.Mode) == "performance" && ~isempty(unsupported)
        details = sprintf('Level %d has no performance selection for %s', ...
            profile.level, strjoin(unsupported, ','));
        fprintf('\n%s\n', details);
        stages(end + 1) = makeStage(unsupported(1), "performance", ...
            "FAIL", 0, details);
    else
        for channel = unsupported
            stages(end + 1) = makeStage(channel, "performance", "SKIP", 0, ...
                sprintf('no Level %d performance selection', profile.level)); %#ok<AGROW>
        end
        if ~isempty(runnable)
            filteredProfile = filterPerformanceProfile(profile, runnable);
            [performanceStages, ~] = executePerformance(filteredProfile, runnable, ...
                options.Workers, options.ThreadsPerWorker, outputFile);
            stages = [stages performanceStages];
        end
    end
end

result = struct( ...
    'level', profile.level, ...
    'requestedChannels', selectedChannels, ...
    'requestedMode', lower(options.Mode), ...
    'stages', stages, ...
    'elapsedSeconds', toc(runTimer), ...
    'passed', ~any([stages.status] == "FAIL"));

printSummary(result);

if nargout == 0 && ~result.passed
    error('runRegression2:RegressionFailed', ...
        'One or more selected regression stages failed.');
end

end


function [stage, failed] = executeRunSim(profile)

fprintf('\nRun RUNSIM TV generation ...\n');
stageTimer = tic;
try
    errFlag = runSimGenTV2(profile);
    if errFlag
        error('runRegression2:RunSimFailure', ...
            'One or more orchestration/config-generation checks failed.');
    end
    stage = makeStage("runsim", "gentv", "PASS", toc(stageTimer), ...
        "runSimGenTV profile");
    failed = false;
catch exception
    reportException(exception);
    stage = makeStage("runsim", "gentv", "FAIL", toc(stageTimer), ...
        exceptionDetails(exception));
    failed = true;
end

end


function [stage, failed] = executeChannelTv(channel, caseSet, compTvMode)

modeName = "gentv";
if strcmp(compTvMode, 'testCompliance')
    modeName = "compliance";
end
fprintf('\nRun %s %s ...\n', upper(channel), modeName);
stageTimer = tic;

try
    if ismember(channel, ["dlmix", "ulmix"])
        [nComp, nErr, nCuphyTv, nFapiTv, detErr] = ...
            feval("testCompGenTV_" + channel, caseSet, compTvMode);
        if modeName == "gentv"
            details = sprintf('cuPHY_tvs=%d FAPI_tvs=%d det_errors=%d', ...
                nCuphyTv, nFapiTv, detErr);
        else
            details = sprintf('checks=%d failures=%d det_errors=%d', ...
                nComp, nErr, detErr);
        end
        generatedTv = nCuphyTv + nFapiTv;
    else
        [nComp, nErr, generatedTv, detErr] = ...
            feval("testCompGenTV_" + channel, caseSet, compTvMode);
        if modeName == "gentv"
            details = sprintf('tvs=%d det_errors=%d', generatedTv, detErr);
        else
            details = sprintf('checks=%d failures=%d det_errors=%d', ...
                nComp, nErr, detErr);
        end
    end

    if modeName == "compliance" && generatedTv ~= 0
        error('runRegression2:UnexpectedComplianceTv', ...
            'Generated %d TV(s) in compliance mode.', generatedTv);
    end
    status = "PASS";
    if nErr > 0 || detErr > 0
        status = "FAIL";
    end
    stage = makeStage(channel, modeName, status, toc(stageTimer), details);
    failed = status == "FAIL";
catch exception
    reportException(exception);
    stage = makeStage(channel, modeName, "FAIL", toc(stageTimer), ...
        exceptionDetails(exception));
    failed = true;
end

end


function [stages, failed] = executePerformance(profile, channels, workers, threads, outputFile)

label = strjoin(channels, ',');
fprintf('\nRun performance simulation for %s ...\n', upper(label));
overallTimer = tic;
stages = emptyStages();
failed = false;

try
    hasOrdinary = ~isempty(profile.perf.pusch) || ...
        ~isempty(profile.perf.pucch) || ~isempty(profile.perf.prach) || ...
        ~isempty(profile.perf.srs);
    hasPuschBler = ~isempty(profile.perf.puschBler);
    hasMmimo = ~isempty(profile.perf.mmimo.puschCases) || ...
        ~isempty(profile.perf.mmimo.pdschCases);
    if hasOrdinary
        [ordinaryStages, ordinaryFailed] = testPerformance2(profile, outputFile);
        stages = [stages ordinaryStages];
        failed = failed || ordinaryFailed;
    end
    if hasPuschBler
        [blerStage, blerFailed] = testPuschBlerPerformance2(profile, outputFile);
        stages(end + 1) = blerStage;
        failed = failed || blerFailed;
    end
    if hasMmimo
        [mmimoStages, mmimoFailed] = ...
            testMmimoPerformance2(profile, workers, threads, outputFile);
        stages = [stages mmimoStages];
        failed = failed || mmimoFailed;
    end
catch exception
    reportException(exception);
    stages(end + 1) = makeStage(label, "performance", "FAIL", ...
        toc(overallTimer), exceptionDetails(exception));
    failed = true;
end

end


function [stage, failed] = testPuschBlerPerformance2(profile, outputFile)

sweeps = profile.perf.puschBler;
tvDirName = fullfile(pwd, 'GPU_test_input');
if ~isfolder(tvDirName)
    mkdir(tvDirName);
end
reportFile = fullfile(tvDirName, 'refPuschBler.txt');
resetDiary(reportFile);
diaryCleanup = onCleanup(@() restoreDiary(outputFile, reportFile));
stageTimer = tic;

try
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
            error('runRegression2:InvalidBlerResult', ...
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
    failed = nFail > 0;
    status = "PASS";
    if failed
        status = "FAIL";
    end
    details = sprintf('bler curves=%d points=%d TBs=%d crossings=%d/%d fail=%d', ...
        nSweeps, nPoints, nTransportBlocks, nCrossings, nSweeps, nFail);
    stage = makeStage("pusch", "performance", status, toc(stageTimer), details);
catch exception
    reportException(exception);
    stage = makeStage("pusch", "performance", "FAIL", toc(stageTimer), ...
        "bler " + exceptionDetails(exception));
    failed = true;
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


function [stages, failed] = testPerformance2(profile, outputFile)

tvDirName = fullfile(pwd, 'GPU_test_input');
if ~isfolder(tvDirName)
    mkdir(tvDirName);
end
reportFile = fullfile(tvDirName, 'refPerf.txt');
resetDiary(reportFile);
cleanup = onCleanup(@() restoreDiary(outputFile, reportFile));

SNRoffset = 0;
nFrame = 1;
perf = profile.perf;
stages = emptyStages();
failed = false;

if ~isempty(perf.pusch)
    stageTimer = tic;
    nPerfTotal = 0;
    nFailTotal = 0;
    try
        for idx = 1:size(perf.pusch, 1)
            [nPerf, nFail] = testPerformance_pusch( ...
                perf.pusch{idx, 2}, SNRoffset, nFrame, perf.pusch{idx, 1});
            nPerfTotal = nPerfTotal + nPerf;
            nFailTotal = nFailTotal + nFail;
        end
        [stage, stageFailed] = makePerformanceStage( ...
            "pusch", "ordinary", toc(stageTimer), nPerfTotal, nFailTotal);
    catch exception
        reportException(exception);
        stage = makeStage("pusch", "performance", "FAIL", ...
            toc(stageTimer), "ordinary " + exceptionDetails(exception));
        stageFailed = true;
    end
    stages(end + 1) = stage;
    failed = failed || stageFailed;
end

if ~isempty(perf.pucch)
    stageTimer = tic;
    nPerfTotal = 0;
    nFailTotal = 0;
    try
        for idx = 1:size(perf.pucch, 1)
            [nPerf, nFail] = testPerformance_pucch( ...
                perf.pucch{idx, 3}, SNRoffset, nFrame, ...
                perf.pucch{idx, 1}, perf.pucch{idx, 2});
            nPerfTotal = nPerfTotal + nPerf;
            nFailTotal = nFailTotal + nFail;
        end
        [stage, stageFailed] = makePerformanceStage( ...
            "pucch", "ordinary", toc(stageTimer), nPerfTotal, nFailTotal);
    catch exception
        reportException(exception);
        stage = makeStage("pucch", "performance", "FAIL", ...
            toc(stageTimer), "ordinary " + exceptionDetails(exception));
        stageFailed = true;
    end
    stages(end + 1) = stage;
    failed = failed || stageFailed;
end

if ~isempty(perf.prach)
    stageTimer = tic;
    nPerfTotal = 0;
    nFailTotal = 0;
    try
        for idx = 1:size(perf.prach, 1)
            [nPerf, nFail] = testPerformance_prach( ...
                perf.prach{idx, 2}, SNRoffset, nFrame, perf.prach{idx, 1});
            nPerfTotal = nPerfTotal + nPerf;
            nFailTotal = nFailTotal + nFail;
        end
        [stage, stageFailed] = makePerformanceStage( ...
            "prach", "ordinary", toc(stageTimer), nPerfTotal, nFailTotal);
    catch exception
        reportException(exception);
        stage = makeStage("prach", "performance", "FAIL", ...
            toc(stageTimer), "ordinary " + exceptionDetails(exception));
        stageFailed = true;
    end
    stages(end + 1) = stage;
    failed = failed || stageFailed;
end

if ~isempty(perf.srs)
    stageTimer = tic;
    nPerfTotal = 0;
    nFailTotal = 0;
    try
        for idx = 1:size(perf.srs, 1)
            [nPerf, nFail] = testPerformance_srs( ...
                perf.srs{idx, 2}, perf.srs{idx, 1}, nFrame, SNRoffset);
            nPerfTotal = nPerfTotal + nPerf;
            nFailTotal = nFailTotal + nFail;
        end
        [stage, stageFailed] = makePerformanceStage( ...
            "srs", "ordinary", toc(stageTimer), nPerfTotal, nFailTotal);
    catch exception
        reportException(exception);
        stage = makeStage("srs", "performance", "FAIL", ...
            toc(stageTimer), "ordinary " + exceptionDetails(exception));
        stageFailed = true;
    end
    stages(end + 1) = stage;
    failed = failed || stageFailed;
end

end


function [stages, failed] = testMmimoPerformance2(profile, workers, threads, outputFile)

cfg = profile.perf.mmimo;
stages = emptyStages();
failed = false;
if isempty(cfg.puschCases) && isempty(cfg.pdschCases)
    return;
end

tvDirName = fullfile(pwd, 'GPU_test_input');
if ~isfolder(tvDirName)
    mkdir(tvDirName);
end
reportFile = fullfile(tvDirName, 'refMmimoPerf.txt');
resetDiary(reportFile);
diaryCleanup = onCleanup(@() restoreDiary(outputFile, reportFile));

% Level-1 mMIMO is sized independently from the general regression pool. Its
% four cases per channel map directly to four process workers, while each
% memory-heavy case retains the native numerical parallelism used by the
% reference driver. Preserve the historical no-override behavior at other
% levels as well.
useDedicatedPool = ismember(profile.level, [0 1]) || (workers == 0 && threads == 0);
if useDedicatedPool
    deleteCurrentParallelPool2();
    mmimoPoolCleanup = onCleanup(@() deleteCurrentParallelPool2());
    fprintf('Configure mMIMO pool: %d processes x %d native threads\n', ...
        cfg.workers, cfg.threadsPerWorker);
    parpool('Processes', cfg.workers);
    threadsPerWorker = cfg.threadsPerWorker;
    spmd
        maxNumCompThreads(threadsPerWorker);
    end
end

if ~isempty(cfg.puschCases)
    stageTimer = tic;
    try
        [nPerf, nFail] = testPerformance_pusch( ...
            cfg.puschCases, cfg.snrOffset, cfg.nFrame, cfg.mode);
        [stage, stageFailed] = makePerformanceStage( ...
            "pusch", "mMIMO", toc(stageTimer), nPerf, nFail);
    catch exception
        reportException(exception);
        stage = makeStage("pusch", "performance", "FAIL", ...
            toc(stageTimer), "mMIMO " + exceptionDetails(exception));
        stageFailed = true;
    end
    stages(end + 1) = stage;
    failed = failed || stageFailed;
end
if ~isempty(cfg.pdschCases)
    stageTimer = tic;
    try
        [nPerf, nFail] = testPerformance_pdsch( ...
            cfg.pdschCases, cfg.snrOffset, cfg.nFrame, cfg.mode);
        [stage, stageFailed] = makePerformanceStage( ...
            "pdsch", "mMIMO", toc(stageTimer), nPerf, nFail);
    catch exception
        reportException(exception);
        stage = makeStage("pdsch", "performance", "FAIL", ...
            toc(stageTimer), "mMIMO " + exceptionDetails(exception));
        stageFailed = true;
    end
    stages(end + 1) = stage;
    failed = failed || stageFailed;
end

end


function [stage, failed] = makePerformanceStage(channel, scope, elapsed, nPerf, nFail)

validCounters = isscalar(nPerf) && isscalar(nFail) && ...
    isfinite(nPerf) && isfinite(nFail) && ...
    fix(nPerf) == nPerf && fix(nFail) == nFail && ...
    nPerf >= 0 && nFail >= 0;
if validCounters
    failed = nFail > 0;
    status = "PASS";
    if failed
        status = "FAIL";
    end
    details = sprintf('%s tests=%d pass=%d fail=%d', ...
        scope, nPerf, nPerf - nFail, nFail);
else
    failed = true;
    status = "FAIL";
    details = sprintf('%s invalid counters: tests=%g fail=%g', ...
        scope, nPerf, nFail);
end
stage = makeStage(channel, "performance", status, elapsed, details);

end


function errFlagExist = runSimGenTV2(profile)

sim = profile.sim;
errFlagExist = 0;
fprintf('\nRun genCfgTemplate ...');
genCfgTemplate;

if sim.runDlTemplate
    fprintf('\nTest runSim for DL ...');
    genCfgTemplate('cfg_template_DL.yaml', 'DL');
    errFlagExist = recordRunSimResult( ...
        runSim('cfg_template_DL.yaml', 'template_DL'), errFlagExist);
    deleteGeneratedFiles('cfg_template_DL.yaml');
    deleteGeneratedFiles(fullfile('GPU_test_input', 'template_DL*'));
end
if sim.runUlTemplate
    fprintf('Test runSim for UL ...');
    genCfgTemplate('cfg_template_UL.yaml', 'UL');
    errFlagExist = recordRunSimResult( ...
        runSim('cfg_template_UL.yaml', 'template_UL'), errFlagExist);
    deleteGeneratedFiles('cfg_template_UL.yaml');
    deleteGeneratedFiles(fullfile('GPU_test_input', 'template_UL*'));
end
if sim.runMultiSlot
    fprintf('Test runSim_multiSlot ...');
    errFlagExist = recordRunSimResult( ...
        runSim_multiSlot('cfg_list.yaml', 'cfg_list'), errFlagExist);
    deleteGeneratedFiles(fullfile('GPU_test_input', 'cfg_list*'));
end

pcapRuns = { ...
    sim.pcap.pusch, 'PUSCH', 'cfg_pusch_pcap_example.yaml', ...
        'pusch_pcap_example', 'pusch_pcap_example.txt'; ...
    sim.pcap.uciOnPusch, 'UCI on PUSCH', 'cfg_UciOnPusch_pcap_example.yaml', ...
        'UciOnPusch_pcap_example', 'UciOnPusch_pcap_example.txt'; ...
    sim.pcap.prach, 'PRACH', 'cfg_prach_pcap_example.yaml', ...
        'prach_pcap_example', 'prach_pcap_example.txt'; ...
    sim.pcap.ssb, 'SSB', 'cfg_ssb_pcap_example.yaml', ...
        'ssb_pcap_example', 'ssb_pcap_example.txt'; ...
    sim.pcap.pdcch, 'PDCCH', 'cfg_pdcch_pcap_example.yaml', ...
        'pdcch_pcap_example', 'pdcch_pcap_example.txt'; ...
    sim.pcap.pdsch, 'PDSCH', 'cfg_pdsch_pcap_example.yaml', ...
        'pdsch_pcap_example', 'pdsch_pcap_example.txt'};
for idx = 1:size(pcapRuns, 1)
    if pcapRuns{idx, 1}
        fprintf('Test runSim for %s pcap analysis ...', pcapRuns{idx, 2});
        errFlagExist = recordRunSimResult(runSim( ...
            pcapRuns{idx, 3}, pcapRuns{idx, 4}, pcapRuns{idx, 5}), errFlagExist);
        deleteGeneratedFiles(fullfile( ...
            'GPU_test_input', [pcapRuns{idx, 4} '*']));
    end
end

if sim.runChEstCoeffs
    fprintf('\nTest genCuPhyChEstCoeffs ...');
    genCuPhyChEstCoeffs;
    fprintf('==> PASS\n\n');
end
if sim.runDemo
    fprintf('\nTest genCfgTV_demo ...');
    errFlagExist = recordRunSimResult( ...
        genCfgTV_demo(sim.lpPoc2CaseSet), errFlagExist);
end
if sim.runLpPoc2
    fprintf('\nTest genLP_POC2 ...');
    errFlagExist = recordRunSimResult( ...
        genLP_POC2(sim.lpPoc2CaseSet), errFlagExist);
end
if ~isempty(sim.launchPatternCases)
    fprintf('\nTest genLaunchPatternFile ...');
    errFlagExist = recordRunSimResult( ...
        genLaunchPatternFile(sim.launchPatternCases), errFlagExist);
end
if sim.runNvbug
    fprintf('\nTest genCfgTV_nvbug ...');
    errFlagExist = recordRunSimResult( ...
        genCfgTV_nvbug(sim.lpPoc2CaseSet), errFlagExist);
end

end


function nDeleted = deleteGeneratedFiles(pattern)

matches = dir(pattern);
nDeleted = 0;
for idx = 1:numel(matches)
    if ~matches(idx).isdir
        delete(fullfile(matches(idx).folder, matches(idx).name));
        nDeleted = nDeleted + 1;
    end
end

end


function currentError = recordRunSimResult(errFlag, currentError)

if errFlag
    fprintf('==> FAIL\n');
    currentError = 1;
else
    fprintf('==> PASS\n\n');
end

end


function profile = filterPerformanceProfile(profile, channels)

if ~ismember("pusch", channels)
    profile.perf.pusch = cell(0, 2);
    profile.perf.puschBler = cell(0, 6);
    profile.perf.mmimo.puschCases = [];
end
if ~ismember("pucch", channels)
    profile.perf.pucch = cell(0, 3);
end
if ~ismember("prach", channels)
    profile.perf.prach = cell(0, 2);
end
if ~ismember("srs", channels)
    profile.perf.srs = cell(0, 2);
end
if ~ismember("pdsch", channels)
    profile.perf.mmimo.pdschCases = [];
end

end


function channels = performanceChannels(profile)

channels = strings(1, 0);
if ~isempty(profile.perf.pusch) || ~isempty(profile.perf.puschBler) || ...
        ~isempty(profile.perf.mmimo.puschCases)
    channels(end + 1) = "pusch";
end
if ~isempty(profile.perf.pucch)
    channels(end + 1) = "pucch";
end
if ~isempty(profile.perf.prach)
    channels(end + 1) = "prach";
end
if ~isempty(profile.perf.srs)
    channels(end + 1) = "srs";
end
if ~isempty(profile.perf.mmimo.pdschCases)
    channels(end + 1) = "pdsch";
end

end


function [channels, selectedAll] = normalizeChannels(value)

order = ["runsim", "ssb", "pdcch", "pdsch", "csirs", "dlmix", ...
    "prach", "pucch", "pusch", "srs", "ulmix", "bfw"];
values = string(value);
tokens = strings(1, 0);
for valueIdx = 1:numel(values)
    pieces = split(values(valueIdx), ',');
    tokens = [tokens, strip(lower(pieces(:).'))]; %#ok<AGROW>
end
tokens(tokens == "") = [];
tokens = replace(tokens, ["csi-rs", "csi_rs", "csi rs"], "csirs");
if isempty(tokens)
    error('runRegression2:InvalidChannel', 'Channel selection must not be empty.');
end
if any(tokens == "all")
    if numel(tokens) ~= 1
        error('runRegression2:InvalidChannel', ...
            'Channel "all" cannot be combined with other channels.');
    end
    channels = order;
    selectedAll = true;
    return;
end
unknown = setdiff(unique(tokens), order);
if ~isempty(unknown)
    error('runRegression2:InvalidChannel', ...
        'Unknown channel selection(s): %s.', strjoin(unknown, ','));
end
channels = order(ismember(order, tokens));
selectedAll = false;

end


function modes = normalizeModes(value)

value = lower(value);
if value == "all"
    modes = ["gentv", "compliance", "performance"];
elseif ismember(value, ["gentv", "compliance", "performance"])
    modes = value;
else
    error('runRegression2:InvalidMode', ...
        'Mode must be all, gentv, compliance, or performance.');
end

end


function workPath = resolvePath(value, defaultPath, basePath)

if strlength(value) == 0
    workPath = string(defaultPath);
elseif isAbsolutePath(value)
    workPath = value;
else
    workPath = string(fullfile(basePath, value));
end
workPath = string(char(java.io.File(char(workPath)).getCanonicalPath()));

end


function absolute = isAbsolutePath(value)

value = char(value);
if ispc
    absolute = ~isempty(regexp(value, '^[A-Za-z]:[\\/]|^\\\\', 'once'));
else
    absolute = startsWith(value, '/');
end

end


function prepareWorkDirAssets(testRoot, workDir)

entries = dir(testRoot);
for idx = 1:numel(entries)
    entry = entries(idx);
    if entry.isdir || startsWith(entry.name, '.')
        continue;
    end
    [~, ~, extension] = fileparts(entry.name);
    if strcmpi(extension, '.m')
        continue;
    end
    copyfile(fullfile(testRoot, entry.name), fullfile(workDir, entry.name));
end

end


function addModelPath(modelRoot)

modelPath = genpath(modelRoot);
addpath(modelPath);
generatedDirs = {fullfile(modelRoot, 'bin'), fullfile(modelRoot, 'CompilerSDKOutput')};
for idx = 1:numel(generatedDirs)
    if isfolder(generatedDirs{idx})
        rmpath(genpath(generatedDirs{idx}));
    end
end

end


function cleanup = configureParallelPool(workers, threads)

cleanup = [];
if workers == 0 && threads == 0
    return;
end
deleteCurrentParallelPool2();
if workers > 0
    parpool('Processes', workers);
else
    parpool('Processes');
end
if threads > 0
    threadsPerWorker = threads;
    spmd
        maxNumCompThreads(threadsPerWorker);
    end
end
cleanup = onCleanup(@() deleteCurrentParallelPool2());

end


function deleteCurrentParallelPool2()

pool = gcp('nocreate');
if ~isempty(pool)
    delete(pool);
end

end


function resetDiary(reportFile)

diary off;
if exist(reportFile, 'file')
    delete(reportFile);
end
diary(reportFile);

end


function restoreDiary(outputFile, reportFile)

diary off;
if strlength(outputFile) > 0
    reportText = fileread(reportFile);
    outputId = fopen(outputFile, 'a');
    if outputId < 0
        error('runRegression2:OutputOpenFailed', ...
            'Could not append performance output to %s.', outputFile);
    end
    outputCleanup = onCleanup(@() fclose(outputId));
    fprintf(outputId, '%s', reportText);
    clear outputCleanup;
    diary(char(outputFile));
end

end


function stopDiary(outputFile)

if strlength(outputFile) > 0
    diary off;
end

end


function stages = emptyStages()

stages = struct('channel', {}, 'mode', {}, 'status', {}, ...
    'elapsedSeconds', {}, 'details', {});

end


function stage = makeStage(channel, mode, status, elapsedSeconds, details)

stage = struct( ...
    'channel', string(channel), ...
    'mode', string(mode), ...
    'status', string(status), ...
    'elapsedSeconds', elapsedSeconds, ...
    'details', string(details));

end


function details = exceptionDetails(exception)

details = string(class(exception)) + ": " + string(exception.message);
details = replace(details, newline, ' ');

end


function reportException(exception)

fprintf(2, '%s\n', getReport(exception, 'extended', 'hyperlinks', 'off'));

end


function printSummary(result)

fprintf('\nUnified runRegression2 timing/result summary:\n');
fprintf('  Level: %d\n', result.level);
fprintf('  Channels: %s\n', strjoin(result.requestedChannels, ','));
fprintf('  Mode: %s\n', result.requestedMode);
fprintf('  Channel  Mode         Result  Time (s)  Details\n');
fprintf('  -------  -----------  ------  --------  -------\n');
for idx = 1:numel(result.stages)
    stage = result.stages(idx);
    fprintf('  %-7s  %-11s  %-6s  %8.1f  %s\n', upper(stage.channel), ...
        stage.mode, stage.status, stage.elapsedSeconds, stage.details);
end
fprintf('Total elapsed time: %.1f s\n', result.elapsedSeconds);
if result.passed
    fprintf('Overall result: PASS\n');
else
    fprintf('Overall result: FAIL\n');
end

end


function validateIntegerOption(value, minimum, maximum, name)

if ~isfinite(value) || fix(value) ~= value || value < minimum || value > maximum
    error('runRegression2:InvalidOption', ...
        '%s must be an integer in the range [%g, %g].', name, minimum, maximum);
end

end


function profile = coverageProfile2(testLevel)

profile.level = testLevel;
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
    case {0, 1}
        caseSet = 'compact';
        if testLevel == 0
            caseSet = 'full';
        end
        profile.name = 'full coverage';
        profile.targetRuntime = '100% (baseline)';
        profile.tv.ssb = caseSet;
        profile.tv.pdcch = caseSet;
        profile.tv.pdsch = caseSet;
        profile.tv.csirs = caseSet;
        profile.tv.prach = caseSet;
        profile.tv.pucch = caseSet;
        profile.tv.pusch = caseSet;
        profile.tv.srs = caseSet;
        profile.tv.bfw = caseSet;
        % Use the live mixed-channel catalogs, including their
        % selector-dependent cuPHY/FAPI emission policy.
        profile.tv.dlmix = caseSet;
        profile.tv.ulmix = caseSet;
        profile.sim.pcap = struct('pusch', true, 'uciOnPusch', true, ...
            'prach', true, 'ssb', true, 'pdcch', true, 'pdsch', true);
        profile.sim.runChEstCoeffs = true;
        profile.sim.runDemo = true;
        profile.sim.runLpPoc2 = true;
        profile.sim.lpPoc2CaseSet = caseSet;
        profile.sim.launchPatternCases = 1:2007;
        profile.sim.runNvbug = true;
        profile.perf.pusch = { ...
            0, caseSet; 1, caseSet; 2, caseSet; 3, caseSet; ...
            8, caseSet; 9, caseSet; 10, caseSet; 11, caseSet; 12, caseSet; ...
            0, 7992};
        profile.perf.pucch = { ...
            0, 1, caseSet; 0, 2, caseSet; 0, 3, caseSet; ...
            0, 6, caseSet; 0, 7, caseSet; 0, 8, caseSet; ...
            1, 1, caseSet; 1, 2, caseSet; 1, 3, caseSet; ...
            2, 1, caseSet; 2, 3, caseSet; 2, 4, caseSet; ...
            3, 4, caseSet};
        profile.perf.prach = {1, caseSet; 0, caseSet};
        profile.perf.srs = {'AWGN', caseSet};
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
        profile.tv.ssb = [1001 1012 1101 1202 1222 1801 1901];
        profile.tv.pdcch = [2001 2019 2037 2101 2112 2201 2219 2227 2801 2901];
        profile.tv.pdsch = [ ...
            3201 3218 3245 3269 3271 3304 3307 3330 3344 3350 3362 3401 ...
            3423 3501 3524 3801 3901 3910 3937 3964 3999 3001 3046 3081 ...
            3126 3154 3850 3859 3869 3892 3900];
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
            7401 7420 7427 7433 7445 7476 7486 7491 7501 7528 7555 ...
            7587 7599 7601 7614 7623 7625 7702 7713 7800 7816 7851 ...
            7868 7891 7898 7901 7910 7950 7964 7018 7040 7087 7123 7155];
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
        profile.sim.pcap = struct('pusch', true, 'uciOnPusch', true, ...
            'prach', true, 'ssb', true, 'pdcch', true, 'pdsch', true);
        profile.sim.runDemo = true;
        profile.sim.runLpPoc2 = true;
        profile.sim.lpPoc2CaseSet = 'compact';
        profile.sim.launchPatternCases = 1:14;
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
        profile.sim.runMultiSlot = false;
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
        profile.sim.pcap.pusch = true;
        profile.sim.pcap.pdsch = true;
        profile.sim.launchPatternCases = [2 7 11 12];
        profile.perf.pusch = {0, 7001; 10, 7912; 0, 7992};
        profile.perf.pucch = {2, 4, 6211};
        profile.perf.prach = {1, 5001; 0, 5001};
        profile.perf.srs = {'AWGN', 8001};
end

end
