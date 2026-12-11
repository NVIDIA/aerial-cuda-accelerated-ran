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

function [prachSym5g, NSlot, LRA] = hPRACHGen(prach, carrier, prachTable)
%HPRACHGEN Generate the independent MATLAB 5G Toolbox PRACH oracle.
%
% This is the lls state adapter for LLS's hPRACHGen flow.  lls derives
% the table-selected first opportunity before crossing the compliance
% boundary; MATLAB independently constructs nrPRACHConfig and nrPRACH.

% Retain the LLS call signature so all channel oracles share one interface.
if nargin < 3
    prachTable = struct();
end
clear prachTable;

carrier5g = nrCarrierConfig;
carrier5g.NFrame = prach.oracleFrame;
carrier5g.NSlot = prach.oracleCarrierSlot;
carrier5g.SubcarrierSpacing = 15 * 2^carrier.mu;

prach5g = nrPRACHConfig;
prach5g.NPRACHSlot = prach.oraclePrachSlot;
prach5g.SubcarrierSpacing = prach.oracleDeltaFraHz * 1e-3;
prach5g.FrequencyRange = ['FR', num2str(carrier.FR)];
if carrier.duplex == 0
    prach5g.DuplexMode = 'FDD';
else
    prach5g.DuplexMode = 'TDD';
end
prach5g.ConfigurationIndex = prach.configurationIndex;
prach5g.ActivePRACHSlot = prach.oracleActivePrachSlot;
switch prach.restrictedSet
    case 0
        prach5g.RestrictedSet = 'UnrestrictedSet';
    case 1
        prach5g.RestrictedSet = 'RestrictedSetTypeA';
    case 2
        prach5g.RestrictedSet = 'RestrictedSetTypeB';
    otherwise
        error('restrictedSet is not supported');
end
prach5g.SequenceIndex = prach.rootSequenceIndex;
prach5g.ZeroCorrelationZone = prach.zeroCorrelationZone;
prach5g.PreambleIndex = prach.prmbIdx;

prachSym5g = nrPRACH(carrier5g, prach5g);
NSlot = carrier5g.NSlot;
LRA = prach5g.LRA;
end
