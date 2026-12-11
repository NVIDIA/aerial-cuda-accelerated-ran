#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import aerial_mcore as NRSimulator
import matlab
import time
import argparse
from typing import List, Union

PatternValue = Union[int, float, str]


def parse_pattern(value: str) -> Union[PatternValue, List[PatternValue]]:
    """Parses a pattern CLI argument into MATLAB-ready values.

    Splits the input on commas and converts each token to an int or float
    when possible, otherwise leaves it as a string (e.g. a named case set
    like 'compact'). A single token is returned as a scalar; multiple
    tokens are returned as a list.

    Args:
        value: Raw command-line argument, e.g. '69', '81.1', or '59.3,79'.

    Returns:
        A single int/float/str for one token, or a list of int/float/str
        for a comma-separated list of tokens.

    Raises:
        None: unparseable tokens fall back to str rather than raising.

    Examples:
        >>> parse_pattern('69')
        69
        >>> parse_pattern('59.3,79')
        [59.3, 79]
        >>> parse_pattern('compact')
        'compact'
    """
    patterns: List[PatternValue] = []
    for token in value.split(','):
        token = token.strip()
        try:
            patterns.append(int(token))
        except ValueError:
            try:
                patterns.append(float(token))
            except ValueError:
                patterns.append(token)  # e.g. 'compact', 'full', 'selected'
    return patterns[0] if len(patterns) == 1 else patterns


def parse_num_cells(value: str) -> int:
    """Require a positive integer, matching MATLAB's num_cells argument."""
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('num_cells must be a positive integer') from exc
    if count <= 0:
        raise argparse.ArgumentTypeError('num_cells must be a positive integer')
    return count


# Parse command line arguments
parser = argparse.ArgumentParser(description='Generate performance test vectors')
parser.add_argument('pattern', type=parse_pattern, nargs='?', default=69,
                    help="Pattern number to generate (default: 69). Accepts a comma-separated "
                         "list to generate multiple patterns at once, e.g. '59.3,79'.")
# Match genPerfPattern(caseSet, channelSet, exec_cmd, num_cells) in MATLAB.
# channel_set's choices must match genPerfPattern's validChannels list.
parser.add_argument('channel_set', nargs='?', default='allChannels',
                    choices=['ulmix', 'allUL', 'dlmix', 'allDL', 'launchPatternFile', 'bfw', 'allChannels'],
                    help="Channel set to generate (default: allChannels). Use launchPatternFile for launch files only.")
parser.add_argument('exec_cmd', type=int, nargs='?', default=1, help='Execute commands (1) or just print them (0)')
parser.add_argument('num_cells', type=parse_num_cells, nargs='?', default=None,
                    help='Override the cell count for single-band patterns. Defaults to compact_cells; '
                         'counts above config_cells are rejected.')
args = parser.parse_args()

print("Configuration:")
print(f"  Pattern number: {args.pattern}")
print(f"  Channel set: {args.channel_set}")
print(f"  Cell count: {args.num_cells if args.num_cells is not None else 'compact default'}")
print(f"  MATLAB command execution: {'Enabled' if args.exec_cmd else 'Print only'}")

# The compiled bridge marshals a plain Python list as a MATLAB cell array, not a
# numeric array. genPerfPattern does `if iscell(caseSet); caseSet =
# caseSet{1}; end`, silently keeping only the first requested pattern. Wrap numeric
# multi-pattern lists in matlab.double(...) so every pattern is actually generated
# (matches the convention in example_testCompGenTV_pusch.py).
if isinstance(args.pattern, list) and all(isinstance(p, (int, float)) for p in args.pattern):
    args.pattern = matlab.double(args.pattern)

eng = NRSimulator.initialize()
# Use a thread-based parallel pool (8 workers) instead of the default process-based
# pool: process-based auto-creation fails under the compiled/Python-invoked bridge
# ("No Local MVM available for id: 0"), since it needs pool workers to attach back
# to a local MATLAB session that doesn't exist in this context.
eng.cfg_parfor(1, 8, nargout=0)

tic = time.time()

matlab_args = [args.pattern, args.channel_set, args.exec_cmd]
if args.num_cells is not None:
    matlab_args.append(args.num_cells)
eng.genPerfPattern(*matlab_args)

# Alternative method to generate perf pattern using runRegression
# eng.runRegression(['PerfPattern'], args.pattern, ['AllChannels'])

toc = time.time()
print(f"Elapsed time: {toc-tic} seconds")
