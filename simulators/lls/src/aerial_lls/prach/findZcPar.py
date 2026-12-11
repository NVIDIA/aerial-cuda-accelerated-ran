# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Translation of all restricted-set branches in ``prach/findZcPar.m``."""

from __future__ import annotations

import math

import numpy as np

from aerial_lls.prach.findDu import findDu


def _search_restricted_prach_root(
    preamble_index: int,
    logical_root_index: int,
    length: int,
    restricted_set: int,
    n_cs: int,
    logical_roots: np.ndarray,
) -> tuple[int, int, bool, dict[str, int | tuple[int, ...]] | None]:
    """Search restricted-set roots in order until the requested preamble is reached."""
    v = 0
    in_range = True
    parameters = None
    counter = 0
    for _ in range(length):
        u = int(logical_roots[logical_root_index])
        (d_u, _q) = findDu(u, length)
        parameters = (
            _type_a_parameters(d_u, length, n_cs)
            if restricted_set == 1
            else _type_b_parameters(d_u, length, n_cs)
        )
        in_range = parameters is not None
        if in_range:
            count_cs = sum(parameters["counts"])
            counter += count_cs
            if counter - 1 >= preamble_index:
                v = preamble_index - (counter - count_cs)
                break
        else:
            counter += 1
            v = 0
            if counter - 1 >= preamble_index:
                break
        logical_root_index = (logical_root_index + 1) % (length - 1)
    return (logical_root_index, v, in_range, parameters)


def findZcPar(prmbIdx, rootSequenceIndex, L_RA, restrictedSet, N_CS, logIdx2u_table):
    preamble_index = int(prmbIdx)
    log_index = int(rootSequenceIndex)
    length = int(L_RA)
    restricted_set = int(restrictedSet)
    n_cs = int(N_CS)
    roots = np.asarray(logIdx2u_table).reshape(-1, order="F")
    if roots.size < length - 1:
        raise ValueError(f"logIdx2u_table must contain at least {length - 1} roots")
    v = 0
    in_range = True
    parameters = None
    if restricted_set == 0:
        if n_cs == 0:
            log_index = (log_index + preamble_index) % (length - 1)
        else:
            count_cs = length // n_cs
            if count_cs == 0:
                raise ValueError("N_CS exceeds L_RA")
            root_offset = preamble_index // count_cs
            log_index = (log_index + root_offset) % (length - 1)
            v = preamble_index - root_offset * count_cs
    elif restricted_set in (1, 2):
        (log_index, v, in_range, parameters) = _search_restricted_prach_root(
            preamble_index=preamble_index,
            logical_root_index=log_index,
            length=length,
            restricted_set=restricted_set,
            n_cs=n_cs,
            logical_roots=roots,
        )
    else:
        raise ValueError("restricted set type is not supported ...")
    u = int(roots[log_index])
    if restricted_set == 0:
        if n_cs == 0:
            cyclic_shift = 0
        elif v <= length // n_cs - 1:
            cyclic_shift = v * n_cs
        else:
            raise ValueError("v of unrestricated set is out of range ...")
    elif not in_range:
        cyclic_shift = 0
    elif restricted_set == 1:
        cyclic_shift = _restricted_shift(
            v=v,
            n_cs=n_cs,
            parameters=parameters,
            error_message="v of type A is out of range ...",
        )
    else:
        cyclic_shift = _restricted_shift(
            v=v,
            n_cs=n_cs,
            parameters=parameters,
            error_message="v of type B is out of range ...",
        )
    return (u, cyclic_shift)


def _type_a_parameters(d_u, length, n_cs):
    if n_cs <= 0:
        return None
    if n_cs <= d_u < length / 3:
        n_shift = d_u // n_cs
        d_start = 2 * d_u + n_shift * n_cs
        n_group = length // d_start
        n1 = max((length - 2 * d_u - n_group * d_start) // n_cs, 0)
    elif length / 3 <= d_u <= (length - n_cs) / 2:
        n_shift = (length - 2 * d_u) // n_cs
        d_start = length - 2 * d_u + n_shift * n_cs
        n_group = d_u // d_start
        n1 = min(max((d_u - n_group * d_start) // n_cs, 0), n_shift)
    else:
        return None
    return {
        "n_shift": n_shift,
        "d_start": d_start,
        "starts": (),
        "counts": (n_shift * n_group + n1,),
    }


def _type_b_parameters(d_u, length, n_cs):
    if n_cs <= 0:
        return None
    d2_start = d3_start = 0
    n2 = n3 = 0
    if n_cs <= d_u < length / 5:
        n_shift = d_u // n_cs
        d_start = 4 * d_u + n_shift * n_cs
        n_group = length // d_start
        n1 = max((length - 4 * d_u - n_group * d_start) // n_cs, 0)
    elif length / 5 <= d_u <= (length - n_cs) / 4:
        n_shift = (length - 4 * d_u) // n_cs
        d_start = length - 4 * d_u + n_shift * n_cs
        n_group = d_u // d_start
        n1 = min(max((d_u - n_group * d_start) // n_cs, 0), n_shift)
    elif (length + n_cs) / 4 <= d_u < 2 * length / 7:
        n_shift = (4 * d_u - length) // n_cs
        d_start = 4 * d_u - length + n_shift * n_cs
        n_group = d_u // d_start
        n1 = max((length - 3 * d_u - n_group * d_start) // n_cs, 0)
        d2_start = length - 3 * d_u + n_group * d_start + n1 * n_cs
        n2 = math.floor(
            min(d_u - n_group * d_start, 4 * d_u - length - n1 * n_cs) / n_cs
        )
        d3_start = length - 2 * d_u + n_group * d_start + n2 * n_cs
        n3 = (
            math.floor(
                (
                    (1 - min(1, n1)) * (d_u - n_group * d_start)
                    + min(1, n1) * (4 * d_u - length - n1 * n_cs)
                )
                / n_cs
            )
            - n2
        )
    elif 2 * length / 7 <= d_u <= (length - n_cs) / 3:
        n_shift = (length - 3 * d_u) // n_cs
        d_start = length - 3 * d_u + n_shift * n_cs
        n_group = d_u // d_start
        n1 = max((4 * d_u - length - n_group * d_start) // n_cs, 0)
        d2_start = d_u + n_group * d_start + n1 * n_cs
        n2 = math.floor(
            min(d_u - n_group * d_start, length - 3 * d_u - n1 * n_cs) / n_cs
        )
    elif (length + n_cs) / 3 <= d_u < 2 * length / 5:
        n_shift = (3 * d_u - length) // n_cs
        d_start = 3 * d_u - length + n_shift * n_cs
        n_group = d_u // d_start
        n1 = max((length - 2 * d_u - n_group * d_start) // n_cs, 0)
    elif 2 * length / 5 <= d_u <= (length - n_cs) / 2:
        n_shift = (length - 2 * d_u) // n_cs
        d_start = 2 * (length - 2 * d_u) + n_shift * n_cs
        n_group = (length - d_u) // d_start
        n1 = max((3 * d_u - length - n_group * d_start) // n_cs, 0)
    else:
        return None
    return {
        "n_shift": n_shift,
        "d_start": d_start,
        "starts": (d2_start, d3_start),
        "counts": (n_shift * n_group + n1, n2, n3),
    }


def _restricted_shift(v, n_cs, parameters, error_message):
    first, second, third = (*parameters["counts"], 0, 0)[:3]
    if v <= first - 1:
        n_shift = parameters["n_shift"]
        if n_shift == 0:
            raise ValueError(error_message)
        return parameters["d_start"] * (v // n_shift) + (v % n_shift) * n_cs
    if v <= first + second - 1:
        return parameters["starts"][0] + (v - first) * n_cs
    if v <= first + second + third - 1:
        return parameters["starts"][1] + (v - first - second) * n_cs
    raise ValueError(error_message)
