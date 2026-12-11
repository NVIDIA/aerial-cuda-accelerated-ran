# SPDX-FileCopyrightText: Copyright (c) 2014-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Minimal SMOP-derived runtime for the line-to-line launch-pattern translations.
# Copyright 2014 Victor Leikehman

# MIT license

# Preserve compatibility initialization and rebinding order.
# isort: off
from collections.abc import Mapping
from typing import Any

from aerial_lls.interop.matlab.structure import MatlabStruct

import builtins as __builtin__
from copy import deepcopy
from pathlib import Path
import shutil
import warnings

import numpy
from numpy import (
    sqrt,
    prod as prod,
    exp as exp,
    log as log,
    dot as dot,
    multiply as multiply,
    inf as inf,
)
from numpy.fft import fft2 as fft2
from numpy.linalg import inv as inv
from numpy.linalg import qr as _qr
from scipy.io import loadmat as _loadmat
from scipy.linalg import schur as _schur
import numpy as np

import os
import sys
import time
from sys import stdin as stdin, stdout, stderr as stderr
import unittest as unittest
from math import gamma as gamma
from numpy import rint as fix
# isort: on


def isvector_or_scalar(a):
    """
    one-dimensional arrays having shape [N],
    row and column matrices having shape [1 N] and
    [N 1] correspondingly, and their generalizations
    having shape [1 1 ... N ... 1 1 1].
    Scalars have shape [1 1 ... 1].
    Empty arrays dont count
    """
    try:
        return a.size and a.ndim - a.shape.count(1) <= 1
    except (AttributeError, TypeError):
        return False


def isvector(a):
    """
    one-dimensional arrays having shape [N],
    row and column matrices having shape [1 N] and
    [N 1] correspondingly, and their generalizations
    having shape [1 1 ... N ... 1 1 1]
    """
    try:
        return a.ndim - a.shape.count(1) == 1
    except (AttributeError, TypeError):
        return False


class _Colon:
    pass


_COLON = _Colon()


def _unwrap_scalar(value):
    for _depth in range(16):
        if not isinstance(value, np.ndarray) or value.size != 1:
            break
        candidate = np.asarray(value).item()
        if candidate is value:
            break
        value = candidate
    return value


def _append_matlab_slice_index(array, indices, selector, dimension, linear) -> None:
    """Append the zero-based index range for a MATLAB inclusive slice."""
    if array.size == 0 and selector.stop is None:
        raise IndexError
    if linear:
        n = array.size
    else:
        n = array.shape[dimension]
    indices.append(
        np.arange(
            (selector.start or 1) - 1, selector.stop or n, selector.step or 1, dtype=int
        )
    )


def _append_matlab_numeric_index(indices, selector) -> None:
    """Append scalar, numeric-array or logical-mask indices with the owner runtime coercion rules."""
    if isinstance(selector, np.ndarray):
        if selector.size == 1:
            indices.append(int(_unwrap_scalar(selector)) - 1)
        elif selector.dtype == bool:
            indices.append(np.flatnonzero(selector))
        else:
            indices.append(selector.astype("int32") - 1)
        return
    try:
        indices.append(int(selector) - 1)
    except (TypeError, ValueError):
        values = np.asarray(selector)
        if values.dtype == bool:
            indices.append(np.flatnonzero(values))
        else:
            indices.append(values.astype("int32") - 1)


def _resize_matlab_array_assignment(array, indices, value) -> None:
    """Retry an out-of-bounds assignment using the original vector/matrix growth rules."""
    if not array.size:
        new_shape = [array.sizeof(s) for s in indices]
        array.resize(new_shape, refcheck=0)
        np.asarray(array).__setitem__(indices, value)
    elif len(indices) == 1:
        _resize_matlab_vector_assignment(array, indices, value)
    else:
        new_shape = list(array.shape)
        if array.flags["C_CONTIGUOUS"]:
            new_shape[0] = array.sizeof(indices[0])
        elif array.flags["F_CONTIGUOUS"]:
            new_shape[-1] = array.sizeof(indices[-1])
        array.resize(new_shape, refcheck=0)
        np.asarray(array).__setitem__(indices, value)


def _resize_matlab_vector_assignment(array, indices, value) -> None:
    """Grow one-dimensional assignments while preserving scalar, row or column orientation."""
    if array.size and (not isvector_or_scalar(array)):
        raise IndexError(
            "One-dimensional resize works only on vectors, and row and column matrices"
        )
    n = array.sizeof(indices[0])
    if max(array.shape) == 1:
        new_shape = list(array.shape)
        new_shape[-1] = n
    else:
        new_shape = [1 if s == 1 else n for s in array.shape]
    array.resize(new_shape, refcheck=0)
    np.asarray(array).reshape(-1, order="F").__setitem__(indices, value)


class matlabarray(np.ndarray):
    """
    >>> matlabarray()
    matlabarray([], shape=(0, 0), dtype=float64)
    >>> matlabarray([arange(1,5), arange(1,5)])
    matlabarray([1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
    >>> matlabarray(["hello","world"])
    matlabarray("helloworld")
    """

    def __new__(cls, a=[], dtype=None):
        obj = (
            np.array(a, dtype=dtype, copy=True, order="F", ndmin=2)
            .view(cls)
            .copy(order="F")
        )
        if obj.size == 0:
            obj.resize((0, 0), refcheck=False)
        return obj

    # def __array_finalize__(self,obj):

    def __copy__(self):
        return np.ndarray.copy(self, order="F")

    def __iter__(self):
        """must define iter or char won't work"""
        return np.asarray(self).__iter__()

    def compute_indices(self, index):
        if not isinstance(index, tuple):
            index = (index,)
        if len(index) != 1 and len(index) != self.ndim:
            raise IndexError
        indices = []
        for i, ix in enumerate(index):
            if ix.__class__ is end:
                indices.append(self.shape[i] - 1 + ix.n)
            elif isinstance(ix, _Colon):
                indices.append(slice(None))
            elif ix.__class__ is slice:
                _append_matlab_slice_index(
                    array=self,
                    indices=indices,
                    selector=ix,
                    dimension=i,
                    linear=len(index) == 1,
                )
            else:
                _append_matlab_numeric_index(indices, ix)
        if len(indices) == 2 and isvector(indices[0]) and isvector(indices[1]):
            indices[0].shape = (-1, 1)
            indices[1].shape = (-1,)
        return tuple(indices)

    def __getslice__(self, i, j):
        if i == 0 and j == sys.maxsize:
            return self.reshape(-1, 1, order="F")
        return self.__getitem__(slice(i, j))

    def __getitem__(self, index):
        return matlabarray(self.get(index))

    def __call__(self, *index):
        return self.__getitem__(index if len(index) != 1 else index[0])

    def get(self, index):
        # import pdb; pdb.set_trace()
        indices = self.compute_indices(index)
        if len(indices) == 1:
            return np.ndarray.__getitem__(self.reshape(-1, order="F"), indices)
        else:
            return np.ndarray.__getitem__(self, indices)

    def __setslice__(self, i, j, value) -> None:
        if i == 0 and j == sys.maxsize:
            index = slice(None, None)
        else:
            index = slice(i, j)
        self.__setitem__(index, value)

    def sizeof(self, ix) -> int:
        if isinstance(ix, int):
            n = ix + 1
        elif isinstance(ix, slice):
            n = ix.stop
        elif isinstance(ix, (list, np.ndarray)):
            n = int(np.max(ix)) + 1
        else:
            assert 0, ix
        return int(n)

    def __setitem__(self, index, value) -> None:
        # import pdb; pdb.set_trace()
        indices = self.compute_indices(index)
        value = _unwrap_scalar(value)
        try:
            if len(indices) == 1:
                np.asarray(self).reshape(-1, order="F").__setitem__(indices, value)
            else:
                np.asarray(self).__setitem__(indices, value)
        except (ValueError, IndexError):
            # import pdb; pdb.set_trace()
            _resize_matlab_array_assignment(self, indices, value)

    def __repr__(self):
        return self.__class__.__name__ + repr(np.asarray(self))[5:]

    def __str__(self) -> str:
        return str(np.asarray(self))

    def __add__(self, other):
        return matlabarray(np.asarray(self) + np.asarray(other))

    def __neg__(self):
        return matlabarray(np.asarray(self).__neg__())


class end(object):
    def __add__(self, n):
        self.n = n
        return self

    def __sub__(self, n):
        self.n = -n
        return self


####
class cellarray(matlabarray):
    """
    Cell array corresponds to matlab ``{}``


    """

    def __new__(cls, a=[]):
        """
        Create a cell array and initialize it with a.
        Without arguments, create an empty cell array.

        Parameters:
        a : list, ndarray, matlabarray, etc.

        >>> a=cellarray([123,"hello"])
        >>> print a.shape
        (1, 2)

        >>> print a[1]
        123

        >>> print a[2]
        hello
        """
        if isinstance(a, np.ndarray):
            source = np.asarray(a, dtype=object)
            obj = np.empty(source.shape, dtype=object, order="F")
            for index, value in np.ndenumerate(source):
                obj[index] = value
        else:
            values = list(a) if isinstance(a, (list, tuple)) else [a]
            obj = np.empty((1, len(values)), dtype=object, order="F")
            for index, value in enumerate(values):
                obj[0, index] = value
        obj = obj.view(cls).copy(order="F")
        if obj.size == 0:
            obj.resize((0, 0), refcheck=False)
        return obj

    def __getitem__(self, index):
        return self.get(index)

    def __call__(self, *index):
        return self.__getitem__(index if len(index) != 1 else index[0])

    def __setitem__(self, index, value) -> None:
        selectors = self.compute_indices(index)
        if len(selectors) == 1:
            selector = selectors[0]
            positions = (
                np.arange(self.size)[selector]
                if isinstance(selector, slice)
                else np.asarray(selector).reshape(-1)
            )
            if positions.size == 0:
                return
            required = int(np.max(positions)) + 1
            if required > self.size:
                self.resize((1, required), refcheck=False)
        else:
            rows = np.asarray(selectors[0]).reshape(-1)
            cols = np.asarray(selectors[1]).reshape(-1)
            required_rows = int(np.max(rows)) + 1
            required_cols = int(np.max(cols)) + 1
            if required_rows > self.shape[0] or required_cols > self.shape[1]:
                self.resize(
                    (
                        __builtin__.max(required_rows, self.shape[0]),
                        __builtin__.max(required_cols, self.shape[1]),
                    ),
                    refcheck=False,
                )
            positions = np.asarray(
                [row + self.shape[0] * col for col in cols for row in rows]
            )
        base = np.asarray(self)

        def assign_at(position, item) -> None:
            coordinate = np.unravel_index(int(position), self.shape, order="F")
            base[coordinate] = item

        if positions.size == 1:
            assign_at(positions[0], value)
            return
        values = _cell_assignment_values(value, positions)
        for position, item in zip(positions, values):
            assign_at(position, item)


#    def __str__(self):
#        if self.ndim == 0:
#            return ""
#        if self.ndim == 1:
#            return "".join(s for s in self)
#        if self.ndim == 2:
#            return "\n".join("".join(s) for s in self)
#        raise NotImplementedError


class _AutoCell:
    """Autovivifying, 1-based cell container for translated struct fields."""

    def __init__(self) -> None:
        self._values = {}

    def __getitem__(self, index):
        index = int(index)
        if index not in self._values:
            self._values[index] = struct()
        return self._values[index]

    def __setitem__(self, index, value) -> None:
        indices = np.asarray(index).reshape(-1, order="F")
        if indices.size == 1:
            if isinstance(value, (list, tuple)) and len(value) == 1:
                value = value[0]
            self._values[int(indices[0])] = value
            return
        values = (
            list(value) if isinstance(value, (list, tuple)) else [value] * indices.size
        )
        for key, item in zip(indices, values):
            self._values[int(key)] = item

    def values(self):
        if not self._values:
            return []
        return [
            self._values.get(i, struct())
            for i in range(1, __builtin__.max(self._values) + 1)
        ]


class struct(object):
    def __init__(self, *args) -> None:
        for i in range(0, len(args), 2):
            setattr(self, str(args[i]), args[i + 1])

    def __getattr__(self, name):
        value = _AutoCell()
        setattr(self, name, value)
        return value


NA = numpy.nan


def abs(a):
    return numpy.abs(a)


def all(a):
    return numpy.all(a)


def any(a):
    return numpy.any(a)


def arange(start=None, stop=None, step=1, **kwargs):
    """
    >>> a=arange(1,10) # 1:10
    >>> size(a)
    matlabarray([[ 1, 10]])
    """
    if start is None and stop is None:
        return _COLON
    if stop is None:
        stop = start
        start = 1
    start = int(np.asarray(start).reshape(-1)[0])
    stop = int(np.asarray(stop).reshape(-1)[0])
    step = int(np.asarray(step).reshape(-1)[0])
    expand_value = 1 if step > 0 else -1
    return matlabarray(
        np.arange(start, stop + expand_value, step, **kwargs).reshape(1, -1), **kwargs
    )


def concat(args):
    """
    >>> concat([1,2,3,4,5] , [1,2,3,4,5]])
    [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    """
    if args and __builtin__.all(isinstance(a, str) for a in args):
        return "".join(args)
    if args and __builtin__.all(isinstance(a, (list, tuple)) for a in args):
        widths = [len(a) for a in args]
        if widths and len(set(widths)) == 1:
            return matlabarray(np.asarray(args))
    use_cells = __builtin__.any(isinstance(a, cellarray) for a in args)
    values = []
    for value in args:
        if isinstance(value, cellarray):
            values.extend(value.reshape(-1, order="F").tolist())
        elif isinstance(value, matlabarray):
            values.extend(np.asarray(value).reshape(-1, order="F").tolist())
        elif isinstance(value, (list, tuple)):
            values.extend(value)
        elif use_cells and value == 0:
            continue
        else:
            values.append(value)
    return cellarray(values) if use_cells else matlabarray(values)


def ceil(a):
    return numpy.ceil(a)


def cell(*args):
    if len(args) == 1:
        args += args
    return cellarray(np.zeros(args, dtype=object, order="F"))


def clc():
    pass


def copy(a):
    if isinstance(a, cellarray):
        return cellarray(np.asanyarray(a).copy(order="F"))
    if isinstance(a, matlabarray):
        return a.__class__(np.asanyarray(a).copy(order="F"))
    return deepcopy(a)


def deal(a, **kwargs):
    # A one-element cell slice is returned by ``cellarray`` as the contained
    # Python scalar.  MATLAB still permits that value as the single input to
    # deal(), so normalize both scalar and array inputs before distributing.
    return tuple(np.asarray(a, dtype=object).reshape(-1, order="F").tolist())


def disp(*args) -> None:
    print(args)


def eig(a):
    u, v = np.linalg.eig(a)
    return u.T


def logical_not(a):
    return numpy.logical_not(a)


def logical_and(a, b):
    return numpy.logical_and(a, b)


def logical_or(a, b):
    return numpy.logical_or(a, b)


def exist(a, b=None):
    if b is None:
        return int(os.path.exists(str(a)))
    if str(b) == "builtin":
        return str(a) in globals()
    if str(b) == "file":
        return os.path.exists(str(a))
    raise NotImplementedError


def find(a, n=None, d=None, nargout=1):
    if d:
        raise NotImplementedError
    # Convert array subclasses first so their indexing behavior cannot
    # affect the positions returned by NumPy flatnonzero.
    indices = np.flatnonzero(np.asarray(a).reshape(-1, order="F")) + 1
    if n is not None:
        indices = indices[: int(n)]
    return matlabarray(indices)


def floor(a) -> int:
    return int(numpy.floor(a))


def fopen(*args):
    try:
        fp = open(*args)
        assert fp != -1
        return fp
    except (OSError, ValueError, TypeError):
        return -1


def fflush(fp) -> None:
    fp.flush()


def fprintf(fp, fmt, *args) -> None:
    if not hasattr(fp, "write"):
        fp = stdout
    fp.write(str(fmt) % args)


def fullfile(*args):
    return os.path.join(*args)


# implemented in "scripts/set/intersect.m"
# def intersect(a,b,nargout=1):
#    if nargout == 1:
#        c = sorted(set(a) & set(b))
#        if isinstance(a,str):
#            return "".join(c)
#        elif isinstance(a,list):
#            return c
#        else:
#            # FIXME: the result is a column vector if
#            # both args are column vectors; otherwise row vector
#            return np.array(c)
#    raise NotImplementedError
#
def iscellstr(a):
    # TODO return isinstance(a,cellarray) and all(ischar(t) for t in a.flat)
    return isinstance(a, cellarray) and all(isinstance(t, str) for t in a.flat)


def iscell(a):
    return isinstance(a, cellarray)


def ischar(a):
    try:
        return a.dtype == "|S1"
    except AttributeError:
        return False


# ----------------------------------------------------
def isempty(a):
    try:
        return 0 in np.asarray(a).shape
    except AttributeError:
        return False


def isequal(a, b):
    return np.array_equal(np.asanyarray(a), np.asanyarray(b))


def isfield(a, b):
    return str(b) in a.__dict__.keys()


def ismatrix(a) -> bool:
    return True


def isnumeric(a):
    if isinstance(a, (str, bytes, cellarray, struct, _AutoCell)):
        return False
    return np.issubdtype(np.asarray(a).dtype, np.number)


def isscalar(a):
    """np.isscalar returns True if a.__class__ is a scalar
    type (i.e., int, and also immutable containers str and
    tuple, but not list.) Our requirements are different"""
    try:
        return a.size == 1
    except AttributeError:
        return np.isscalar(a)


def length(a):
    try:
        return __builtin__.max(np.asarray(a).shape)
    except ValueError:
        return 1


def load(a):
    return _loadmat(a)


def max(a, d=0, nargout=0):
    if d or nargout:
        raise NotImplementedError
    return np.amax(a)


def min(a, d=0, nargout=0):
    if d or nargout:
        raise NotImplementedError
    return np.amin(a)


def mod(a, b):
    try:
        return a % b
    except ZeroDivisionError:
        return a


def ndims(a):
    return np.asarray(a).ndim


def numel(a):
    return np.asarray(a).size


def ones(*args, **kwargs):
    if not args:
        return 1
    if len(args) == 1:
        args += args
    return matlabarray(np.ones(args, order="F", **kwargs))


# def primes2(upto):
#    primes=np.arange(2,upto+1)
#    isprime=np.ones(upto-1,dtype=bool)
#    for factor in primes[:int(math.sqrt(upto))]:
#        if isprime[factor-2]: isprime[factor*2-2::factor]=0
#    return primes[isprime]
#
# def primes(*args):
#    return _primes.primes(*args)


def qr(a):
    return matlabarray(_qr(np.asarray(a)))


def assert_(a, b=None, c=None) -> None:
    if c:
        if c >= 0:
            assert (abs(a - b) < c).all()
        else:
            assert (abs(a - b) < abs(b * c)).all()
    elif b is None:
        assert a
    else:
        # assert isequal(a,b),(a,b)
        # assert not any(a-b == 0)
        assert (a == b).all()


def shared(a):
    pass


def rand(*args, **kwargs):
    """from core aka libsmop.py"""
    return np.random.rand()
    # if not args:
    #     return np.random.rand()
    # if len(args) == 1:
    #     args += args
    # try:
    #     return np.random.rand(np.prod(args)).reshape(args,order="F")
    # except:
    #     pass


def randn(*args, **kwargs):
    if not args:
        return np.random.randn()
    if len(args) == 1:
        args += args
    try:
        return np.random.randn(np.prod(args)).reshape(args, order="F")
    except (ValueError, TypeError):
        pass


def ravel(a):
    return np.asanyarray(a).reshape(-1, 1)


def roots(a):

    return matlabarray(np.roots(np.asarray(a).ravel()))


def round(a):
    return np.round(np.asanyarray(a))


def rows(a):
    return np.asarray(a).shape[0]


def schur(a):
    """Return the single-output Schur form, retaining the runtime array wrapper."""
    form, _basis = _schur(np.asarray(a))
    return matlabarray(form)


def size(a, b=0, nargout=1):
    """
    >>> size(zeros(3,3)) + 1
    matlabarray([[4, 4]])
    """
    s = np.asarray(a).shape
    if s == ():
        return 1 if b else (1,) * nargout
    # a is not a scalar
    try:
        if b:
            return s[b - 1]
        else:
            return matlabarray(s) if nargout <= 1 else s
    except IndexError:
        return 1


def size_equal(a, b) -> bool:
    if a.size != b.size:
        return False
    for i in range(len(a.shape)):
        if a.shape[i] != b.shape[i]:
            return False
    return True


sort = __builtin__.sorted


def strcmp(a, b):
    return str(a) == str(b)


def strread(s, format="", nargout=1):
    if format == "":
        a = [float(x) for x in s.split()]
        return tuple(a) if nargout > 1 else np.asanyarray([a])
    raise NotImplementedError


def strrep(a, b, c):
    return str(a).replace(str(b), str(c))


def sum(a, dim=None):
    if dim is None:
        return np.asanyarray(a).sum()
    else:
        return np.asanyarray(a).sum(dim - 1)


def toupper(a):
    return char(str(a.data).upper())


def tic():
    return time.clock()


def toc(t):
    return time.clock() - t


def version():
    return char("0.29")


def zeros(*args, **kwargs):
    if not args:
        return 0.0
    if len(args) == 1:
        args += args
    return matlabarray(np.zeros(args, **kwargs))


def isa(a, b) -> bool:
    return True


def print_usage() -> None:
    raise Exception


def function(f):
    def helper(*args, **kwargs):
        helper.nargin = len(args)
        helper.varargin = cellarray(args)
        return f(*args, **kwargs)

    return helper


def error(s) -> None:
    raise RuntimeError(str(s))


def isreal(a) -> bool:
    return True


eps = np.finfo(float).eps
# print(np.finfo(np.float32).eps)


# Project-specific helpers required by the mechanically translated generators.
filesep = os.sep
_output_dir = None


def set_launch_output_dir(path) -> None:
    global _output_dir
    _output_dir = Path(path)


def _scalar(value):
    if isinstance(value, np.ndarray) and value.size == 1:
        return value.reshape(-1)[0].item()
    return value


def reshape(value, *shape):
    dims = []
    for dim in shape:
        if dim == []:
            dims.append(-1)
        else:
            dims.append(int(_scalar(np.asarray(dim))))
    array = np.asarray(value, dtype=object if isinstance(value, cellarray) else None)
    result = array.reshape(tuple(dims), order="F")
    return cellarray(result) if isinstance(value, cellarray) else matlabarray(result)


def sprintf(fmt, *values):
    cooked = tuple(_scalar(value) for value in values)
    return str(fmt) % cooked


def string(value) -> str:
    value = _scalar(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def strcat(*values):
    return "".join(string(value) for value in values)


def char(value=""):
    return string(value)


def cellstr(value):
    if isinstance(value, cellarray):
        return value
    if isinstance(value, str):
        return cellarray([value])
    return cellarray(
        [string(item) for item in np.asarray(value).reshape(-1, order="F")]
    )


def cellfun(function, value, *args, **kwargs):
    items = np.asarray(value, dtype=object).reshape(-1, order="F").tolist()
    return matlabarray([function(item) for item in items])


def flatten_cell(value):
    result = []
    pending = np.asarray(value, dtype=object).reshape(-1, order="F").tolist()
    while pending:
        item = pending.pop(0)
        if isinstance(item, cellarray):
            pending[0:0] = (
                np.asarray(item, dtype=object).reshape(-1, order="F").tolist()
            )
        else:
            result.append(item)
    return cellarray(result)


def ismember(value, collection):
    values = np.asarray(collection).reshape(-1, order="F")
    candidate = np.asarray(value)
    result = np.isin(candidate, values)
    return bool(result.reshape(-1)[0]) if result.size == 1 else result


def contains(value, needle):
    return str(needle) in str(value)


def intersect(left, right):
    right_values = set(np.asarray(right).reshape(-1).tolist())
    values = [v for v in np.asarray(left).reshape(-1).tolist() if v in right_values]
    return matlabarray(values)


def unique(value, *args):
    result = []
    pending = np.asarray(value, dtype=object).reshape(-1, order="F").tolist()
    while pending:
        item = pending.pop(0)
        if isinstance(item, (cellarray, matlabarray, np.ndarray)):
            pending[0:0] = (
                np.asarray(item, dtype=object).reshape(-1, order="F").tolist()
            )
            continue
        if not __builtin__.any(item == existing for existing in result):
            result.append(item)
    return cellarray(result) if isinstance(value, cellarray) else matlabarray(result)


def cell2mat(value):
    if isempty(value):
        return matlabarray([])
    array = np.asarray(value, dtype=object)
    converted = np.empty(array.shape, dtype=float)
    for index, item in np.ndenumerate(array):
        converted[index] = float(_scalar(np.asarray(item)))
    return matlabarray(converted)


def mkdir(path, *args, **kwargs):
    target = (
        _output_dir if str(path) == "GPU_test_input" and _output_dir else Path(path)
    )
    target.mkdir(parents=True, exist_ok=True)
    if kwargs.get("nargout", 1) == 2:
        return 1, ""
    return 1


def copyfile(source, target) -> None:
    shutil.copyfile(source, target)


def warning(*args) -> None:
    if not args:
        return
    if len(args) >= 2 and "%" in str(args[1]):
        message = sprintf(args[1], *args[2:])
    else:
        message = str(args[-1])
    warnings.warn(message, RuntimeWarning, stacklevel=2)


class containers:
    @staticmethod
    def Map(*args, **kwargs):
        return {}


def _plain_auto_cell_values(value):
    """Convert autovivified cell entries in index order, unwrapping singleton values."""
    result = []
    for item in value.values():
        if isinstance(item, (list, tuple)) and len(item) == 1:
            item = item[0]
        if isinstance(item, cellarray) and item.size == 1:
            item = np.asarray(item, dtype=object).reshape(-1)[0]
        result.append(_plain(item))
    return result


def _plain_array_rows(array):
    """Convert vectors in column-major order and matrices as nested row lists."""
    if array.ndim <= 1 or 1 in array.shape:
        return [_plain(item) for item in array.reshape(-1, order="F").tolist()]
    return [[_plain(item) for item in row] for row in array.tolist()]


def _cell_assignment_values(value, positions):
    """Normalize and broadcast cell values, validating the selected element count."""
    if isinstance(value, (cellarray, np.ndarray)):
        values = np.asarray(value, dtype=object).reshape(-1, order="F").tolist()
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        values = [value]
    if len(values) == 1:
        values *= positions.size
    if len(values) != positions.size:
        raise ValueError("cell assignment size mismatch")
    return values


def _plain(value):
    if isinstance(value, struct):
        return {key: _plain(item) for key, item in value.__dict__.items()}
    if isinstance(value, _AutoCell):
        return _plain_auto_cell_values(value)
    if isinstance(value, cellarray):
        array = np.asarray(value, dtype=object)
        if array.size == 1 and isinstance(array.reshape(-1)[0], cellarray):
            return _plain(array.reshape(-1)[0])
        return _plain_array_rows(array)
    if isinstance(value, (matlabarray, np.ndarray)):
        array = np.asarray(value, dtype=object)
        if array.size == 1:
            return _plain(array.reshape(-1)[0])
        return _plain_array_rows(array)
    if isinstance(value, np.generic):
        return value.item()
    return value


def WriteYaml(path, value) -> None:
    from aerial_lls.interop.matlab.yaml_io import WriteYaml as _write_yaml

    target = Path(path)
    if _output_dir is not None and target.parts and target.parts[0] == "GPU_test_input":
        target = _output_dir.joinpath(*target.parts[1:])
    target.parent.mkdir(parents=True, exist_ok=True)
    _write_yaml(target, _plain(value))


def _yaml_patterns():
    # Preserve compatibility initialization and rebinding order.
    # isort: off
    import yaml
    from aerial_lls.project_paths import PERF_PATTERN_ROOT
    # isort: on

    root = PERF_PATTERN_ROOT
    helper = yaml.safe_load((root / "perf_pattern_helper.yaml").read_text())
    patterns = list(helper.get("patterns", []) or [])
    for filename in helper.get("pattern_files", []) or []:
        patterns.extend(
            (yaml.safe_load((root / filename).read_text()) or {}).get("patterns", [])
            or []
        )
    patterns.sort(key=lambda entry: float(entry.get("pattern", float("inf"))))
    return helper, patterns


def _row(value):
    if isinstance(value, list):
        return matlabarray(value)
    return matlabarray([value])


def _main_tv(entry, side, field):
    if field in entry:
        return entry[field]
    side_cfg = (entry.get("ranges") or {}).get(side)
    if not side_cfg:
        raise RuntimeError(f"Pattern {entry['pattern']} has no {field} or {side} range")
    ranges = side_cfg.get("tvs", side_cfg) if isinstance(side_cfg, dict) else side_cfg
    if not isinstance(ranges, list):
        ranges = [ranges]
    selected = next(
        (item for item in ranges if isinstance(item, dict) and "main" in item),
        ranges[0],
    )
    selected = (
        selected.get(
            "main",
            selected.get("additional", selected.get("tv", selected.get("range"))),
        )
        if isinstance(selected, dict)
        else selected
    )
    return selected[0] if isinstance(selected, list) else selected


def _numeric(value):
    if value is None:
        return matlabarray([])
    if isinstance(value, str):
        values = []
        for token in value.replace(" ", "").split(","):
            if not token:
                continue
            parts = [int(part) for part in token.split(":")]
            if len(parts) == 1:
                values.append(parts[0])
            elif len(parts) == 2:
                values.extend(range(parts[0], parts[1] + 1))
            elif len(parts) == 3:
                values.extend(
                    range(parts[0], parts[2] + (1 if parts[1] > 0 else -1), parts[1])
                )
            else:
                raise ValueError(f"Invalid numeric specification {value}")
        value = values
    return _row(value)


def _genperf_pattern_number(pattern_id):
    text = str(pattern_id)
    if len(text) > 1 and text[-1].lower() in "abcdef":
        try:
            return float(text[:-1]) + (ord(text[-1].lower()) - ord("a") + 1) / 10
        except ValueError:
            return None
    try:
        return float(text)
    except ValueError:
        return None


def _genperf_entry(patterns, pattern_id):
    text = str(pattern_id)
    match = next(
        (entry for entry in patterns if str(entry.get("id")).lower() == text.lower()),
        None,
    )
    if match is None:
        number = _genperf_pattern_number(text)
        if number is not None:
            match = next(
                (
                    entry
                    for entry in patterns
                    if abs(float(entry.get("pattern", float("inf"))) - number) < 1e-6
                ),
                None,
            )
    if match is None:
        raise RuntimeError(
            f'Pattern id "{text}" is not defined in patterns loaded by perf_pattern/perf_pattern_helper.yaml.'
        )
    return match


def _genperf_range_entries(value):
    if value is None:
        return []
    if isinstance(value, dict) and "tvs" in value:
        value = value["tvs"]
    if isinstance(value, list):
        if not value:
            return []
        if len(value) == 2 and __builtin__.all(
            isinstance(item, (int, float)) for item in value
        ):
            return [value]
        return value
    return [value]


def _genperf_range_value(entry):
    if not isinstance(entry, dict):
        return entry
    for field in ("main", "additional", "tv", "range"):
        if field in entry:
            return entry[field]
    return None


def _genperf_range_expr(value):
    entries = _genperf_range_entries(value)
    parts = []
    for entry in entries:
        row = _genperf_range_value(entry)
        if not isinstance(row, list):
            row = [row]
        if len(row) == 1:
            parts.append(f"{float(row[0]):.10g}")
        elif len(row) == 2:
            start, end = map(float, row)
            parts.append(
                f"{start:.10g}" if start == end else f"{start:.10g}:{end:.10g}"
            )
        else:
            raise RuntimeError(
                "genperf range entries must be scalar TVs or [start,end] pairs."
            )
    return f"[{' '.join(parts)}]" if parts else ""


def _genperf_command(entry, side, function_name):
    ranges = entry.get("ranges") or {}
    value = ranges.get(side)
    if value is None:
        return ""
    expression = value.get("command_expr") if isinstance(value, dict) else None
    if expression is None:
        expression = _genperf_range_expr(value)
    if not expression:
        return ""
    argument = (entry.get("command_args") or {}).get(side)
    if argument is None:
        return f"{function_name}({expression})"
    return f"{function_name}({expression}, '{argument}')"


def _genperf_pattern_names(helper, patterns, args):
    """Select full or compact genPerf pattern names and validate the case-set argument."""
    if len(args) > 1:
        raise RuntimeError(
            "perfPatternTvYaml('genperf_pattern_names', caseSet) expects zero or one caseSet argument."
        )
    case_set = str(args[0]).lower() if args else "full"
    if case_set == "full":
        return [
            str(entry["id"]) for entry in patterns if bool(entry.get("genperf", False))
        ]
    if case_set in {"compact", "selected"}:
        return [str(value) for value in helper["genperf"]["compact_patterns"]]
    raise RuntimeError(f"Unknown genPerfPattern caseSet string: {case_set}")


def _genperf_pattern_query(action, patterns, args):
    """Resolve one genPerf pattern and return its commands, base-TV flag or number."""
    if len(args) != 1:
        raise RuntimeError(
            f"perfPatternTvYaml('{action}', patternId) expects one pattern id argument."
        )
    entry = _genperf_entry(patterns, args[0])
    if action == "base_tv_only":
        return bool(entry.get("base_tv_only", False))
    if action == "pattern_number":
        return float(entry["pattern"])
    return (
        _genperf_command(entry, "DLMIX", "testCompGenTV_dlmix"),
        _genperf_command(entry, "ULMIX", "testCompGenTV_ulmix"),
        _genperf_command(entry, "BFW", "testCompGenTV_bfw"),
    )


def _poc2_pattern_query(action, patterns, args):
    """Resolve a POC2 pattern by literal id or exact numeric alias."""
    text = str(args[0])
    match = next((entry for entry in patterns if str(entry.get("id")) == text), None)
    if match is None:
        number = float(text)
        match = next(
            (
                entry
                for entry in patterns
                if abs(float(entry["pattern"]) - number) < 1e-09
            ),
            None,
        )
    if match is None:
        raise RuntimeError(f"Unknown PERF pattern {text}")
    return "pattern_type" in match if action == "poc2_pattern" else str(match["id"])


def _poc2_configuration_rows(patterns, channel_map):
    """Build configuration, full/compact, S-slot, BFW, binding and override rows in registry order."""
    entries = [entry for entry in patterns if "pattern_type" in entry]
    cfg = []
    full = []
    compact = []
    s_slot = []
    bfw = []
    bind = []
    overrides = []
    for entry in entries:
        config = entry["config_cells"]
        generated_full = entry.get("full_cells", config)
        generated_compact = entry.get("compact_cells", generated_full)
        dl = _main_tv(entry, "DLMIX", "dl_tv")
        dl_cell = (
            cellarray([_row(item) for item in dl])
            if entry["pattern_type"] == "CA"
            else cellarray([_row(dl)])
        )
        cfg.append(
            [
                float(entry["pattern"]),
                _row(config),
                entry["pattern_type"],
                dl_cell,
                _row(entry.get("dl_tv_delta", 0)),
                _row(_main_tv(entry, "ULMIX", "ul_tv")),
                channel_map[entry["channel"]],
            ]
        )
        full.append(_row(generated_full))
        compact.append(_row(generated_compact))
        if "s_slot" in entry:
            s_slot.append(
                [float(entry["pattern"]), _row(config), _numeric(entry["s_slot"]["tv"])]
            )
        if "bfw" in entry:
            bfw.append(
                [
                    float(entry["pattern"]),
                    _numeric(entry["bfw"]["dl_tv"]),
                    _numeric(entry["bfw"]["ul_tv"]),
                ]
            )
        for row in entry.get("bfw_srs_bind", []) or []:
            bind.append(
                [
                    float(entry["pattern"]),
                    _numeric(row["srs_tv"]),
                    _numeric(row["srs_slot"]),
                    _numeric(row["srs_name_slot"]),
                    _numeric(row["bfw_dl_tv"]),
                    _numeric(row["bfw_dl_slots"]),
                    _numeric(row["bfw_ul_tv"]),
                    _numeric(row["bfw_ul_slots"]),
                    _numeric(row.get("cell_idx", [])),
                ]
            )
        for row in entry.get("overrides", []) or []:
            overrides.append(
                [
                    float(entry["pattern"]),
                    _numeric(row["base_pattern"]),
                    _numeric(row["cell_idx"]),
                    _numeric(row["tv"]),
                    _numeric(row["tv_increments"]),
                    _numeric(row["slot"]),
                    _numeric(row["tv_name_slot"]),
                    _numeric(row["mix_tv"]),
                    _numeric(row["target_dl"]),
                    _numeric(row["verbose"]),
                ]
            )
    return (cfg, full, compact, s_slot, bfw, bind, overrides)


def perfPatternTvYaml(action, *args, **kwargs):
    helper, patterns = _yaml_patterns()
    action = str(action).lower()
    if action == "genperf_pattern_names":
        return _genperf_pattern_names(helper, patterns, args)
    if action in {"genperf_commands", "base_tv_only", "pattern_number"}:
        return _genperf_pattern_query(action, patterns, args)
    if action == "compact_case_set":
        return _row(helper["poc2"]["compact_patterns"])
    if action in {"poc2_pattern", "pattern_id"}:
        return _poc2_pattern_query(action, patterns, args)
    if action != "poc2_cfg":
        raise RuntimeError(f"Unsupported perfPatternTvYaml action {action}")
    channel_map = args[0]
    cfg, full, compact, s_slot, bfw, bind, overrides = _poc2_configuration_rows(
        patterns, channel_map
    )

    def cells(rows, cols):
        return cellarray(
            np.asarray(rows, dtype=object).reshape((len(rows), cols))
            if rows
            else np.empty((0, cols), dtype=object)
        )

    return (
        cells(cfg, 7),
        cellarray(full),
        cellarray(compact),
        cells(s_slot, 3),
        cells(bfw, 3),
        cells(bind, 9),
        cells(overrides, 10),
    )


# The translated sources use bare MATLAB logical constants, not constructors.
false = False
true = True

if __name__ == "__main__":
    import doctest

    doctest.testmod()

# vim:et:sw=4:si:tw=60


# Retain the historical compatibility export order independently of definition order.
__all__ = [
    "deepcopy",
    "Path",
    "shutil",
    "warnings",
    "numpy",
    "sqrt",
    "prod",
    "exp",
    "log",
    "dot",
    "multiply",
    "inf",
    "fft2",
    "inv",
    "np",
    "os",
    "sys",
    "copy",
    "time",
    "stdin",
    "stdout",
    "stderr",
    "unittest",
    "gamma",
    "fix",
    "isvector_or_scalar",
    "isvector",
    "matlabarray",
    "end",
    "cellarray",
    "cellstr",
    "char",
    "struct",
    "NA",
    "abs",
    "all",
    "any",
    "arange",
    "concat",
    "ceil",
    "cell",
    "clc",
    "deal",
    "disp",
    "eig",
    "logical_not",
    "logical_and",
    "logical_or",
    "exist",
    "false",
    "find",
    "floor",
    "fopen",
    "fflush",
    "fprintf",
    "fullfile",
    "iscellstr",
    "iscell",
    "ischar",
    "isempty",
    "isequal",
    "isfield",
    "ismatrix",
    "isnumeric",
    "isscalar",
    "length",
    "load",
    "max",
    "min",
    "mod",
    "ndims",
    "numel",
    "ones",
    "qr",
    "rand",
    "assert_",
    "shared",
    "randn",
    "ravel",
    "roots",
    "round",
    "rows",
    "schur",
    "size",
    "size_equal",
    "sort",
    "strcmp",
    "strread",
    "strrep",
    "sum",
    "toupper",
    "true",
    "tic",
    "toc",
    "version",
    "zeros",
    "isa",
    "print_usage",
    "function",
    "error",
    "isreal",
    "eps",
    "filesep",
    "set_launch_output_dir",
    "reshape",
    "sprintf",
    "string",
    "strcat",
    "cellfun",
    "flatten_cell",
    "ismember",
    "contains",
    "intersect",
    "unique",
    "cell2mat",
    "mkdir",
    "copyfile",
    "warning",
    "containers",
    "WriteYaml",
    "perfPatternTvYaml",
]


def _scalar_key(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        value = np.asarray(value).reshape(-1, order="F")[0]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _mapping_to_smop(value: Mapping, top_level: bool) -> Any:
    """Convert mapping fields while preserving top-level channel auto-cell overrides."""
    result = struct()
    for key, item in value.items():
        converted = _to_smop(item)
        if (
            top_level
            and isinstance(item, list)
            and (
                key
                in {
                    "pdcch",
                    "pdsch",
                    "csirs",
                    "prach",
                    "pucch",
                    "pusch",
                    "srs",
                    "bfw",
                    "Chan",
                    "Interf_Chan",
                }
            )
        ):
            converted = _to_auto_cell(item)
        setattr(result, str(key), converted)
    return result


def _array_to_lls(value: Any) -> Any:
    """Convert array empties, scalars, vectors and matrices with the established layouts."""
    array = np.asarray(value)
    if array.size == 0:
        return []
    if array.size == 1:
        return _scalar_key(array)
    if array.ndim <= 1 or 1 in array.shape:
        return [_to_lls(item) for item in array.reshape(-1, order="F").tolist()]
    return [[_to_lls(item) for item in row] for row in array.tolist()]


def _to_smop(value: Any, *, top_level: bool = False) -> Any:
    if isinstance(value, Mapping):
        return _mapping_to_smop(value, top_level)
    if isinstance(value, list):
        if value and __builtin__.all(isinstance(item, Mapping) for item in value):
            return _to_auto_cell(value)
        if value and __builtin__.all(isinstance(item, str) for item in value):
            return cellarray(value)
        converted = [_to_smop(item) for item in value]
        try:
            return matlabarray(converted)
        except ValueError:
            return cellarray(converted)
    if isinstance(value, tuple):
        return matlabarray([_to_smop(item) for item in value])
    return value


def _to_auto_cell(values: Any):
    result = _AutoCell()
    for index, item in enumerate(values, start=1):
        result[index] = _to_smop(item)
    return result


def _to_lls(value: Any) -> Any:
    if isinstance(value, struct):
        return MatlabStruct({key: _to_lls(item) for key, item in vars(value).items()})
    if isinstance(value, _AutoCell):
        return [_to_lls(item) for item in value.values()]
    if isinstance(value, cellarray):
        return [
            _to_lls(item)
            for item in np.asarray(value, dtype=object).reshape(-1, order="F").tolist()
        ]
    if isinstance(value, (matlabarray, np.ndarray)):
        return _array_to_lls(value)
    if isinstance(value, Mapping):
        return MatlabStruct({str(key): _to_lls(item) for key, item in value.items()})
    if isinstance(value, np.generic):
        return value.item()
    return value
