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

function Chan = genCDL2(Chan, SysPar)
%GENCDL2 Generate a custom 3GPP TR 38.901 CDL channel realization.
%
%   Chan = genCDL2(Chan, SysPar) has the same interface and output contract
%   as genCDL.  It generates Chan.chanMatrix with dimensions
%   [Nin, Nout, lenFir, Nbatch], together with Chan.lenFir and
%   Chan.NbatchSamp.  It also retains compact ray and fixed-delay-filter
%   state for exact waveform application by fadingChanCDL2.
%
%   Compared with genCDL, this implementation:
%     * treats the first paths of CDL-D and CDL-E as deterministic LOS paths;
%     * couples rays per physical cluster, rather than per quantized FIR tap;
%     * normalizes azimuth and zenith ray angles before evaluating patterns;
%     * centers antenna arrays at their phase centers and supports both the
%       3-element and 5-element array-size conventions used by 5GModel;
%     * represents fractional path delays with MATLAB-compatible FIR kernels
%       by default, with causal Lagrange kernels available as an option;
%     * chooses a Doppler-aware channel update rate.
%
%   CDL-A through CDL-E use the frozen 3GPP parameter tables in CDLparam.mat.
%   CDL_customized retains the genCDL convention that column 1 of CDL_DPA is
%   normalized delay and columns 2:6 are power, AOA, AOD, ZOA, and ZOD.
%
%   Optional custom-model controls, when present in Chan:
%     CDL2_updateRateHz          requested coefficient update rate in Hz
%     CDL2_fractionalDelayMethod 'matlab' (default) or 'lagrange'
%     CDL2_fractionalDelayOrder  even Lagrange interpolation order (default 8)
%     CDL2_InitialPhases         N-by-20-by-4 initial phases in degrees
%     CDL2_RayCoupling          N-by-20-by-3 nrCDLChannel ray coupling
%     CDL2_LOSInitialPhase      LOS initial phase in degrees; required when
%                               explicit initial phases describe LOS
%     CDL2_savePathGains        save pre-delay path gains for diagnostics
%     UE_VelocityDirection      [zenith, azimuth] in degrees (default [90 0])
%     CDL_LOSPathIndex          LOS row for CDL_customized (default 0: NLOS)

validateRequiredInputs(Chan, SysPar);

delayProfile = char(Chan.DelayProfile);
delaySpread = double(Chan.DelaySpread);
dopplerHz = double(Chan.MaximumDopplerShift);
fSamp = double(Chan.f_samp);
tSamp = double(Chan.T_samp);
nFrame = double(SysPar.SimCtrl.N_frame);
lenSamp = round(nFrame * 10e-3 * fSamp);

[DPA, PCP, losPathIndex] = loadProfile(Chan, delayProfile);

pathDelays = double(DPA(:, 1).') * delaySpread;
averagePathGains = double(DPA(:, 2).');
anglesAoA = double(DPA(:, 3).');
anglesAoD = double(DPA(:, 4).');
anglesZoA = double(DPA(:, 5).');
anglesZoD = double(DPA(:, 6).');

cASA = double(PCP(1));
cASD = double(PCP(2));
cZSA = double(PCP(3));
cZSD = double(PCP(4));
xprDb = double(PCP(5));

rayOffsetAngles = [0.0447, -0.0447, 0.1413, -0.1413, ...
    0.2492, -0.2492, 0.3715, -0.3715, 0.5129, -0.5129, ...
    0.6797, -0.6797, 0.8844, -0.8844, 1.1481, -1.1481, ...
    1.5195, -1.5195, 2.1551, -2.1551];

numClusters = numel(pathDelays);
numRays = numel(rayOffsetAngles);
pathPower = 10.^(averagePathGains / 10);
pathPower = pathPower / sum(pathPower);

fractionalDelayMethod = 'matlab';
if isfield(Chan, 'CDL2_fractionalDelayMethod')
    fractionalDelayMethod = char(Chan.CDL2_fractionalDelayMethod);
end
switch lower(fractionalDelayMethod)
    case 'matlab'
        [pathFirIndices, pathFirWeights, lenFir] = ...
            buildMatlabCompatibleDelayFilters(pathDelays / tSamp);
    case 'lagrange'
        fractionalDelayOrder = getOptionalScalar(Chan, ...
            'CDL2_fractionalDelayOrder', 8);
        if fractionalDelayOrder ~= round(fractionalDelayOrder) || ...
                fractionalDelayOrder < 2 || ...
                mod(fractionalDelayOrder, 2) ~= 0
            error('genCDL2:InvalidFractionalDelayOrder', ...
                ['CDL2_fractionalDelayOrder must be a positive even ', ...
                 'integer >= 2.']);
        end
        [pathFirIndices, pathFirWeights, lenFir] = ...
            buildLagrangeDelayFilters( ...
                pathDelays / tSamp, round(fractionalDelayOrder));
    otherwise
        error('genCDL2:InvalidFractionalDelayMethod', ...
            ['CDL2_fractionalDelayMethod must be ''matlab'' or ', ...
             '''lagrange''.']);
end

if isfield(Chan, 'CDL2_updateRateHz')
    requestedUpdateRate = getOptionalScalar( ...
        Chan, 'CDL2_updateRateHz', 0);
elseif strcmp(Chan.CDL_updateRateType, 'perSymbol')
    requestedUpdateRate = 1e3 * SysPar.carrier.N_slot_frame_mu * ...
        SysPar.carrier.N_symb_slot;
else
    requestedUpdateRate = max(15e3, 100 * abs(dopplerHz));
end
if requestedUpdateRate <= 0
    error('genCDL2:InvalidUpdateRate', ...
        'CDL2_updateRateHz must be positive.');
end
nBatchSamp = max(1, round(fSamp / requestedUpdateRate));
nBatch = ceil(lenSamp / nBatchSamp);
timeSeq = (0:nBatch-1) * nBatchSamp * tSamp;

[ueAntLocs, ueAntPolarAngles] = buildArrayGeometry( ...
    Chan.UE_AntArraySize, Chan.UE_AntSpacing, ...
    Chan.UE_AntPolarizationAngles);
[bsAntLocs, bsAntPolarAngles] = buildArrayGeometry( ...
    Chan.gNB_AntArraySize, Chan.gNB_AntSpacing, ...
    Chan.gNB_AntPolarizationAngles);

numUeAnt = size(ueAntLocs, 2);
numBsAnt = size(bsAntLocs, 2);
if strcmpi(Chan.link_direction, 'Downlink')
    geometryInputAnt = numBsAnt;
    geometryOutputAnt = numUeAnt;
else
    geometryInputAnt = numUeAnt;
    geometryOutputAnt = numBsAnt;
end
if isfield(Chan, 'Nin') && isfield(Chan, 'Nout') && ...
        (Chan.Nin ~= geometryInputAnt || Chan.Nout ~= geometryOutputAnt)
    error('genCDL2:AntennaCountMismatch', ...
        ['CDL array geometry yields %d input and %d output antennas, ', ...
         'but Chan.Nin=%d and Chan.Nout=%d.'], ...
        geometryInputAnt, geometryOutputAnt, Chan.Nin, Chan.Nout);
end

[initialPhases, rayCoupling] = resolveRandomState( ...
    Chan, numClusters, numRays);

velocityDirection = [90, 0];
if isfield(Chan, 'UE_VelocityDirection')
    velocityDirection = double(Chan.UE_VelocityDirection(:).');
end
if numel(velocityDirection) ~= 2
    error('genCDL2:InvalidVelocityDirection', ...
        'UE_VelocityDirection must be [zenith, azimuth] in degrees.');
end
velocityUnitVector = sphericalUnitVector( ...
    velocityDirection(2), velocityDirection(1));

kappaInvSqrt = 10^(-xprDb / 20);
H = complex(zeros(numUeAnt, numBsAnt, lenFir, nBatch));
pathFilters = complex(zeros(lenFir, numClusters));
for n = 1:numClusters
    pathFilters(pathFirIndices{n} + 1, n) = pathFirWeights{n};
end
rayInitialDownlink = complex(zeros( ...
    numClusters, numRays, numBsAnt, numUeAnt));
rayDopplerHz = zeros(numClusters, numRays);
savePathGains = isfield(Chan, 'CDL2_savePathGains') && ...
    isscalar(Chan.CDL2_savePathGains) && logical(Chan.CDL2_savePathGains);
if savePathGains
    pathGainsDownlink = complex(zeros( ...
        nBatch, numClusters, numBsAnt, numUeAnt));
end

% A common phase represents the unknown absolute propagation phase of the
% deterministic LOS component. The CDL table already contains the desired
% LOS and diffuse powers, so no additional K-factor scaling is used.
losInitialPhase = 0;
if losPathIndex > 0
    if isfield(Chan, 'CDL2_LOSInitialPhase')
        losInitialPhase = getOptionalScalar( ...
            Chan, 'CDL2_LOSInitialPhase', 0) * pi / 180;
    elseif isfield(Chan, 'CDL2_InitialPhases')
        error('genCDL2:MissingLosInitialPhase', ...
            'CDL2_LOSInitialPhase is required for deterministic LOS realizations.');
    else
        losInitialPhase = 2 * pi * (rand - 0.5);
    end
end

for u = 1:numUeAnt
    rxPosition = ueAntLocs(:, u);
    ueSlantAngle = ueAntPolarAngles(u);

    for s = 1:numBsAnt
        txPosition = bsAntLocs(:, s);
        bsSlantAngle = bsAntPolarAngles(s);

        for n = 1:numClusters
            if n == losPathIndex
                [pathCoefficient, initialRayCoefficient, ...
                    initialRayDopplerHz] = generateLosPath( ...
                    anglesAoD(n), anglesAoA(n), anglesZoD(n), anglesZoA(n), ...
                    Chan.gNB_AntPattern, Chan.UE_AntPattern, ...
                    bsSlantAngle, ueSlantAngle, txPosition, rxPosition, ...
                    velocityUnitVector, dopplerHz, timeSeq, losInitialPhase);
                rayInitial = complex(zeros(1, numRays));
                rayDoppler = zeros(1, numRays);
                rayInitial(1) = initialRayCoefficient;
                rayDoppler(1) = initialRayDopplerHz;
            else
                [pathCoefficient, rayInitial, rayDoppler] = ...
                    generateDiffuseCluster( ...
                    n, rayCoupling, initialPhases, rayOffsetAngles, ...
                    cASD, cASA, cZSD, cZSA, kappaInvSqrt, ...
                    anglesAoD(n), anglesAoA(n), anglesZoD(n), anglesZoA(n), ...
                    Chan.gNB_AntPattern, Chan.UE_AntPattern, ...
                    bsSlantAngle, ueSlantAngle, txPosition, rxPosition, ...
                    velocityUnitVector, dopplerHz, timeSeq);
                pathCoefficient = pathCoefficient / sqrt(numRays);
                rayInitial = rayInitial / sqrt(numRays);
            end

            pathCoefficient = sqrt(pathPower(n)) * pathCoefficient;
            rayInitial = sqrt(pathPower(n)) * rayInitial;
            rayInitialDownlink(n, :, s, u) = rayInitial;
            if s == 1 && u == 1
                rayDopplerHz(n, :) = rayDoppler;
            end
            if savePathGains
                pathGainsDownlink(:, n, s, u) = pathCoefficient(:);
            end
            indices = pathFirIndices{n};
            weights = pathFirWeights{n};
            for tap = 1:numel(indices)
                firIndex = indices(tap) + 1;
                H(u, s, firIndex, :) = H(u, s, firIndex, :) + ...
                    reshape(weights(tap) * pathCoefficient, ...
                    [1, 1, 1, nBatch]);
            end
        end
    end
end

% The CDL tables describe the downlink.  TDD reciprocity gives the uplink
% channel by transposing the antenna dimensions without conjugation.
if strcmpi(Chan.link_direction, 'Downlink')
    Chan.chanMatrix = permute(H, [2, 1, 3, 4]);
    Chan.CDL2_rayInitialCoefficients = rayInitialDownlink;
    if savePathGains
        Chan.CDL2_pathGains = pathGainsDownlink;
    end
elseif strcmpi(Chan.link_direction, 'Uplink')
    Chan.chanMatrix = H;
    Chan.CDL2_rayInitialCoefficients = permute( ...
        rayInitialDownlink, [1, 2, 4, 3]);
    if savePathGains
        Chan.CDL2_pathGains = permute(pathGainsDownlink, [1, 2, 4, 3]);
    end
else
    error('genCDL2:InvalidLinkDirection', ...
        'Chan.link_direction must be Downlink or Uplink.');
end

Chan.lenFir = lenFir;
Chan.NbatchSamp = nBatchSamp;
Chan.CDL2_pathFilters = pathFilters;
Chan.CDL2_rayDopplerHz = rayDopplerHz;
Chan.CDL2_runtimeModel = 'continuous-rays';

end

function [initialPhases, rayCoupling] = resolveRandomState( ...
    Chan, numClusters, numRays)

if isfield(Chan, 'CDL2_InitialPhases')
    initialPhasesDeg = double(Chan.CDL2_InitialPhases);
    expectedSize = [numClusters, numRays, 4];
    if ~isequal(size(initialPhasesDeg), expectedSize) || ...
            any(~isfinite(initialPhasesDeg), 'all')
        error('genCDL2:InvalidInitialPhases', ...
            'CDL2_InitialPhases must be a finite N-by-20-by-4 array.');
    end
    initialPhases = initialPhasesDeg * pi / 180;
else
    % Four independent initial phases are required for each diffuse ray.
    initialPhases = 2 * pi * ...
        (rand(numClusters, numRays, 4) - 0.5);
end

if isfield(Chan, 'CDL2_RayCoupling')
    toolboxCoupling = double(Chan.CDL2_RayCoupling);
    expectedSize = [numClusters, numRays, 3];
    if ~isequal(size(toolboxCoupling), expectedSize) || ...
            any(~isfinite(toolboxCoupling), 'all')
        error('genCDL2:InvalidRayCoupling', ...
            'CDL2_RayCoupling must be a finite N-by-20-by-3 array.');
    end

    rayCoupling = zeros(4, numClusters, numRays);
    referenceRayIndices = 1:numRays;
    for n = 1:numClusters
        for couplingType = 1:3
            indices = reshape(toolboxCoupling(n, :, couplingType), ...
                [1, numRays]);
            if ~isequal(sort(indices), referenceRayIndices)
                error('genCDL2:InvalidRayCoupling', ...
                    ['Every CDL2_RayCoupling row must be a permutation ', ...
                     'of the ray indices 1:20.']);
            end
        end

        idxAoD = referenceRayIndices;
        idxAoA = reshape(toolboxCoupling(n, :, 1), [1, numRays]);
        idxZoD = reshape(toolboxCoupling(n, :, 3), [1, numRays]);
        zoDToZoA = reshape(toolboxCoupling(n, :, 2), [1, numRays]);
        idxZoA = zoDToZoA(idxZoD);

        rayCoupling(1, n, :) = idxAoD;
        rayCoupling(2, n, :) = idxAoA;
        rayCoupling(3, n, :) = idxZoD;
        rayCoupling(4, n, :) = idxZoA;
    end
else
    % Preserve the original random behavior when no deterministic fixture
    % is supplied.
    rayCoupling = zeros(4, numClusters, numRays);
    for n = 1:numClusters
        for angleType = 1:4
            rayCoupling(angleType, n, :) = randperm(numRays);
        end
    end
end

end

function [pathCoefficient, rayInitial, rayDopplerHz] = ...
    generateDiffuseCluster( ...
    n, rayCoupling, initialPhases, rayOffsetAngles, ...
    cASD, cASA, cZSD, cZSA, kappaInvSqrt, ...
    clusterAoD, clusterAoA, clusterZoD, clusterZoA, ...
    bsPattern, uePattern, bsSlantAngle, ueSlantAngle, ...
    txPosition, rxPosition, velocityUnitVector, dopplerHz, timeSeq)

numRays = numel(rayOffsetAngles);
pathCoefficient = complex(zeros(1, numel(timeSeq)));
rayInitial = complex(zeros(1, numRays));
rayDopplerHz = zeros(1, numRays);

idxASD = squeeze(rayCoupling(1, n, :));
idxASA = squeeze(rayCoupling(2, n, :));
idxZSD = squeeze(rayCoupling(3, n, :));
idxZSA = squeeze(rayCoupling(4, n, :));

for m = 1:numRays
    rayAoD = clusterAoD + cASD * rayOffsetAngles(idxASD(m));
    rayAoA = clusterAoA + cASA * rayOffsetAngles(idxASA(m));
    rayZoD = clusterZoD + cZSD * rayOffsetAngles(idxZSD(m));
    rayZoA = clusterZoA + cZSA * rayOffsetAngles(idxZSA(m));

    [rayAoD, rayZoD] = normalizeSphericalAngles(rayAoD, rayZoD);
    [rayAoA, rayZoA] = normalizeSphericalAngles(rayAoA, rayZoA);

    [rxTheta, rxPhi] = calcField(uePattern, rayZoA, rayAoA, ueSlantAngle);
    [txTheta, txPhi] = calcField(bsPattern, rayZoD, rayAoD, bsSlantAngle);

    phase = squeeze(initialPhases(n, m, :));
    polarization = [exp(1j * phase(1)), ...
        kappaInvSqrt * exp(1j * phase(2)); ...
        kappaInvSqrt * exp(1j * phase(3)), ...
        exp(1j * phase(4))];

    rxDirection = sphericalUnitVector(rayAoA, rayZoA);
    txDirection = sphericalUnitVector(rayAoD, rayZoD);

    fieldTerm = [rxTheta, rxPhi] * polarization * [txTheta; txPhi];
    rxSpatialTerm = exp(1j * 2 * pi * (rxDirection.' * rxPosition));
    txSpatialTerm = exp(1j * 2 * pi * (txDirection.' * txPosition));
    rayInitial(m) = fieldTerm * rxSpatialTerm * txSpatialTerm;
    rayDopplerHz(m) = ...
        (rxDirection.' * velocityUnitVector) * dopplerHz;
    dopplerTerm = exp(1j * 2 * pi * rayDopplerHz(m) .* timeSeq);

    pathCoefficient = pathCoefficient + ...
        rayInitial(m) .* dopplerTerm;
end

end

function [pathCoefficient, rayInitial, rayDopplerHz] = generateLosPath( ...
    rayAoD, rayAoA, rayZoD, rayZoA, bsPattern, uePattern, ...
    bsSlantAngle, ueSlantAngle, txPosition, rxPosition, ...
    velocityUnitVector, dopplerHz, timeSeq, initialPhase)

[rayAoD, rayZoD] = normalizeSphericalAngles(rayAoD, rayZoD);
[rayAoA, rayZoA] = normalizeSphericalAngles(rayAoA, rayZoA);

[rxTheta, rxPhi] = calcField(uePattern, rayZoA, rayAoA, ueSlantAngle);
[txTheta, txPhi] = calcField(bsPattern, rayZoD, rayAoD, bsSlantAngle);

% TR 38.901 equation 7.5-29: the LOS polarization matrix reverses the
% vertical-to-horizontal phase relationship.
losPolarization = [1, 0; 0, -1];
rxDirection = sphericalUnitVector(rayAoA, rayZoA);
txDirection = sphericalUnitVector(rayAoD, rayZoD);

fieldTerm = [rxTheta, rxPhi] * losPolarization * [txTheta; txPhi];
rxSpatialTerm = exp(1j * 2 * pi * (rxDirection.' * rxPosition));
txSpatialTerm = exp(1j * 2 * pi * (txDirection.' * txPosition));
rayInitial = fieldTerm * rxSpatialTerm * txSpatialTerm * ...
    exp(1j * initialPhase);
rayDopplerHz = (rxDirection.' * velocityUnitVector) * dopplerHz;
dopplerTerm = exp(1j * 2 * pi * rayDopplerHz .* timeSeq);

pathCoefficient = rayInitial .* dopplerTerm;

end

function [DPA, PCP, losPathIndex] = loadProfile(Chan, delayProfile)

losPathIndex = 0;
if strcmp(delayProfile, 'CDL_customized')
    if ~isfield(Chan, 'CDL_DPA') || ~isfield(Chan, 'CDL_PCP')
        error('genCDL2:MissingCustomizedProfile', ...
            'CDL_customized requires Chan.CDL_DPA and Chan.CDL_PCP.');
    end
    DPA = double(Chan.CDL_DPA);
    PCP = double(Chan.CDL_PCP);
    if isfield(Chan, 'CDL_LOSPathIndex')
        losPathIndex = double(Chan.CDL_LOSPathIndex);
    end
else
    parameterFile = fullfile(fileparts(mfilename('fullpath')), 'CDLparam.mat');
    parameterData = load(parameterFile, 'CDLparam');
    switch delayProfile
        case 'CDL-A'
            DPA = parameterData.CDLparam.DPA_A;
            PCP = parameterData.CDLparam.PCP_A;
        case 'CDL-B'
            DPA = parameterData.CDLparam.DPA_B;
            PCP = parameterData.CDLparam.PCP_B;
        case 'CDL-C'
            DPA = parameterData.CDLparam.DPA_C;
            PCP = parameterData.CDLparam.PCP_C;
        case 'CDL-D'
            DPA = parameterData.CDLparam.DPA_D;
            PCP = parameterData.CDLparam.PCP_D;
            losPathIndex = 1;
        case 'CDL-E'
            DPA = parameterData.CDLparam.DPA_E;
            PCP = parameterData.CDLparam.PCP_E;
            losPathIndex = 1;
        otherwise
            error('genCDL2:UnsupportedProfile', ...
                'Unsupported CDL delay profile: %s.', delayProfile);
    end
end

if size(DPA, 2) ~= 6 || isempty(DPA)
    error('genCDL2:InvalidDPA', ...
        'CDL DPA must be a nonempty N-by-6 matrix.');
end
if numel(PCP) < 5 || any(~isfinite(PCP(:)))
    error('genCDL2:InvalidPCP', ...
        'CDL PCP must contain finite [cASA cASD cZSA cZSD XPR] values.');
end
if any(DPA(:, 1) < 0) || any(~isfinite(DPA), 'all')
    error('genCDL2:InvalidDPA', ...
        'CDL DPA delays must be nonnegative and all values must be finite.');
end
if ~isscalar(losPathIndex) || ~isfinite(losPathIndex) || ...
        losPathIndex ~= round(losPathIndex) || ...
        losPathIndex < 0 || losPathIndex > size(DPA, 1)
    error('genCDL2:InvalidLosPathIndex', ...
        'CDL_LOSPathIndex is outside the CDL DPA table.');
end

end

function [locations, polarAngles] = buildArrayGeometry( ...
    arraySize, arraySpacing, polarizationAngles)

arraySize = double(arraySize(:).');
arraySpacing = double(arraySpacing(:).');
polarizationAngles = double(polarizationAngles(:).');

if numel(arraySize) == 3
    numPanelRows = 1;
    numPanelColumns = 1;
    numRows = arraySize(1);
    numColumns = arraySize(2);
    numPolarizations = arraySize(3);
    if numel(arraySpacing) ~= 2
        error('genCDL2:InvalidArraySpacing', ...
            'A 3-element array size requires [vertical horizontal] spacing.');
    end
    panelHorizontalSpacing = 0;
    panelVerticalSpacing = 0;
    verticalSpacing = arraySpacing(1);
    horizontalSpacing = arraySpacing(2);
elseif numel(arraySize) == 5
    numPanelRows = arraySize(1);
    numPanelColumns = arraySize(2);
    numRows = arraySize(3);
    numColumns = arraySize(4);
    numPolarizations = arraySize(5);
    if numel(arraySpacing) ~= 4
        error('genCDL2:InvalidArraySpacing', ...
            ['A 5-element array size requires ', ...
             '[panelHorizontal panelVertical horizontal vertical] spacing.']);
    end
    panelHorizontalSpacing = arraySpacing(1);
    panelVerticalSpacing = arraySpacing(2);
    horizontalSpacing = arraySpacing(3);
    verticalSpacing = arraySpacing(4);
else
    error('genCDL2:InvalidArraySize', ...
        'Antenna array size must contain either 3 or 5 elements.');
end

dimensions = [numPanelRows, numPanelColumns, numRows, ...
    numColumns, numPolarizations];
if any(dimensions < 1) || any(dimensions ~= round(dimensions))
    error('genCDL2:InvalidArraySize', ...
        'Antenna array dimensions must be positive integers.');
end
if numel(polarizationAngles) < numPolarizations
    error('genCDL2:InvalidPolarizationAngles', ...
        'One polarization angle is required for every polarization element.');
end

numAntennas = prod(dimensions);
locations = zeros(3, numAntennas);
polarAngles = zeros(1, numAntennas);

index = 0;
% Match MATLAB linear indexing of [M, N, P, Mg, Ng]: row is the
% fastest-changing index, followed by column, polarization, panel row, and
% panel column.
for panelColumn = 1:numPanelColumns
    for panelRow = 1:numPanelRows
        for polarization = 1:numPolarizations
            for column = 1:numColumns
                for row = 1:numRows
                    index = index + 1;
                    y = (panelColumn - (numPanelColumns + 1) / 2) * ...
                        panelHorizontalSpacing + ...
                        (column - (numColumns + 1) / 2) * horizontalSpacing;
                    z = (panelRow - (numPanelRows + 1) / 2) * ...
                        panelVerticalSpacing + ...
                        (row - (numRows + 1) / 2) * verticalSpacing;
                    locations(:, index) = [0; y; z];
                    polarAngles(index) = polarizationAngles(polarization);
                end
            end
        end
    end
end

end

function [indices, weights, lenFir] = ...
    buildMatlabCompatibleDelayFilters(delaySamples)

% Match the R2024a comm.ChannelFilter design used by nrCDLChannel:
% 50 fractional phases, 16 taps per phase, 0.01-sample delay resolution,
% 70 dB stopband attenuation, and a fixed seven-sample filter delay.
numPhases = 50;
filterLength = 16;
filterDelay = 7;
stopbandAttenuation = 70;
phaseGrid = [0, (numPhases-1:-1:1) / numPhases, 1];

polyphaseFir = designMultirateFIR( ...
    numPhases, 1, filterLength / 2, stopbandAttenuation);
polyphaseMatrix = reshape(polyphaseFir, numPhases, []);

numPaths = numel(delaySamples);
indices = cell(1, numPaths);
weights = cell(1, numPaths);
maxIndex = 0;
for n = 1:numPaths
    integerDelay = floor(delaySamples(n));
    fractionalDelay = mod(delaySamples(n), 1);
    [~, phaseIndex] = min(abs(fractionalDelay - phaseGrid));

    if phaseIndex == 1 || phaseIndex == numPhases + 1
        integerDelay = integerDelay + (phaseIndex == numPhases + 1);
        pathIndices = integerDelay + filterDelay;
        pathWeights = 1;
    else
        pathIndices = integerDelay + (0:filterLength-1);
        pathWeights = polyphaseMatrix(phaseIndex, :);
    end

    indices{n} = pathIndices;
    weights{n} = pathWeights;
    maxIndex = max(maxIndex, pathIndices(end));
end
lenFir = maxIndex + 1;

end

function [indices, weights, lenFir] = buildLagrangeDelayFilters( ...
    delaySamples, interpolationOrder)

numPaths = numel(delaySamples);
indices = cell(1, numPaths);
weights = cell(1, numPaths);
maxIndex = 0;

for n = 1:numPaths
    delay = delaySamples(n);
    nearestInteger = round(delay);
    if abs(delay - nearestInteger) < 32 * eps(max(1, abs(delay)))
        pathIndices = nearestInteger;
        pathWeights = 1;
    else
        firstIndex = max(0, floor(delay) - interpolationOrder / 2);
        pathIndices = firstIndex + (0:interpolationOrder);
        pathWeights = ones(1, interpolationOrder + 1);
        for k = 1:numel(pathIndices)
            other = [1:k-1, k+1:numel(pathIndices)];
            pathWeights(k) = prod((delay - pathIndices(other)) ./ ...
                (pathIndices(k) - pathIndices(other)));
        end

        % Preserve the average power assigned to the physical path.
        pathWeights = pathWeights / norm(pathWeights);
    end

    indices{n} = pathIndices;
    weights{n} = pathWeights;
    maxIndex = max(maxIndex, max(pathIndices));
end

lenFir = maxIndex + 1;

end

function [azimuth, zenith] = normalizeSphericalAngles(azimuth, zenith)
% Preserve the propagation direction while mapping zenith to [0, 180].

zenith = mod(zenith, 360);
if zenith > 180
    zenith = 360 - zenith;
    azimuth = azimuth + 180;
end
azimuth = mod(azimuth + 180, 360) - 180;

end

function direction = sphericalUnitVector(azimuth, zenith)

azimuth = azimuth * pi / 180;
zenith = zenith * pi / 180;
direction = [sin(zenith) * cos(azimuth); ...
             sin(zenith) * sin(azimuth); ...
             cos(zenith)];

end

function [fieldTheta, fieldPhi] = calcField( ...
    antennaPattern, zenith, azimuth, slantAngle)

switch char(antennaPattern)
    case '38.901'
        elementGainDb = 8 + calcElementAttenuation(zenith, azimuth);
        amplitude = sqrt(10^(elementGainDb / 10));
    case 'isotropic'
        amplitude = 1;
    otherwise
        error('genCDL2:UnsupportedAntennaPattern', ...
            'Unsupported antenna pattern: %s.', char(antennaPattern));
end

slantAngle = slantAngle * pi / 180;
fieldTheta = amplitude * cos(slantAngle);
fieldPhi = amplitude * sin(slantAngle);

end

function attenuationDb = calcElementAttenuation(zenith, azimuth)

verticalAttenuation = -min(12 * ((zenith - 90) / 65)^2, 30);
horizontalAttenuation = -min(12 * (azimuth / 65)^2, 30);
attenuationDb = -min(-(verticalAttenuation + horizontalAttenuation), 30);

end

function value = getOptionalScalar(inputStruct, fieldName, defaultValue)

if isfield(inputStruct, fieldName)
    value = double(inputStruct.(fieldName));
else
    value = double(defaultValue);
end
if ~isscalar(value) || ~isreal(value) || ~isfinite(value)
    error('genCDL2:InvalidOptionalControl', ...
        '%s must be a finite real scalar.', fieldName);
end

end

function validateRequiredInputs(Chan, SysPar)

requiredChanFields = {'DelayProfile', 'DelaySpread', ...
    'MaximumDopplerShift', 'f_samp', 'T_samp', ...
    'UE_AntArraySize', 'UE_AntSpacing', 'UE_AntPolarizationAngles', ...
    'UE_AntPattern', 'gNB_AntArraySize', 'gNB_AntSpacing', ...
    'gNB_AntPolarizationAngles', 'gNB_AntPattern', 'link_direction'};
for index = 1:numel(requiredChanFields)
    if ~isfield(Chan, requiredChanFields{index})
        error('genCDL2:MissingField', ...
            'Chan.%s is required.', requiredChanFields{index});
    end
end
if ~isfield(SysPar, 'SimCtrl') || ~isfield(SysPar.SimCtrl, 'N_frame')
    error('genCDL2:MissingField', ...
        'SysPar.SimCtrl.N_frame is required.');
end

positiveScalars = [double(Chan.DelaySpread), double(Chan.f_samp), ...
    double(Chan.T_samp), double(SysPar.SimCtrl.N_frame)];
if any(~isfinite(positiveScalars)) || any(positiveScalars <= 0)
    error('genCDL2:InvalidScalar', ...
        'DelaySpread, f_samp, T_samp, and N_frame must be positive.');
end
if ~isscalar(Chan.MaximumDopplerShift) || ...
        ~isfinite(double(Chan.MaximumDopplerShift))
    error('genCDL2:InvalidDoppler', ...
        'MaximumDopplerShift must be a finite scalar.');
end

end
