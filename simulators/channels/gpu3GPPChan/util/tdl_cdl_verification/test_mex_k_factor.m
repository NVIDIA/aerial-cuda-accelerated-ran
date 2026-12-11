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

function tests = test_mex_k_factor
% Validate K-factor narrowing in both MEX wrappers; requires built MEX files and a GPU.
% Run: runtests('test_mex_k_factor.m')
tests = functiontests(localfunctions);
end

function testTdlOutOfRange(testCase)
checkInvalidValues(testCase, 'tdl');
end

function testCdlOutOfRange(testCase)
checkInvalidValues(testCase, 'cdl');
end

function testTdlNegativeK(testCase)
assumeTrue(testCase, exist('mex_tdl_chan', 'file') == 3, 'Build the TDL MEX first.');
createAndDestroy('tdl', -10);
end

function testCdlNegativeK(testCase)
assumeTrue(testCase, exist('mex_cdl_chan', 'file') == 3, 'Build the CDL MEX first.');
createAndDestroy('cdl', -10);
end

function checkInvalidValues(testCase, model)
assumeTrue(testCase, exist(['mex_' model '_chan'], 'file') == 3, 'Build the MEX first.');
for value = [1e300, -1e300, Inf, -Inf, NaN]
    verifyError(testCase, @() createAndDestroy(model, value), ['gpu3gppchan:' model ':input']);
end
end

function createAndDestroy(model, kFactorDb)
if strcmp(model, 'tdl')
    handle = mex_tdl_chan('create', 1, 1, 1, 1, 'D', 30, 5, 30e3, 0, kFactorDb);
    cleanup = onCleanup(@() mex_tdl_chan('destroy', handle)); %#ok<NASGU>
else
    handle = mex_cdl_chan('create', 1, 1, [1 1 1 1 1], [1 1 1 1 1], ...
                          'D', 30, 5, 30e3, 0, kFactorDb);
    cleanup = onCleanup(@() mex_cdl_chan('destroy', handle)); %#ok<NASGU>
end
end
