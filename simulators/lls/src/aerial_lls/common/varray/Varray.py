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

"""Structural Python translation of the MATLAB ``Varray`` value class."""

from __future__ import annotations

import importlib
import warnings

import numpy as np


def _value(obj):
    return obj.getValue() if isinstance(obj, Varray) else obj


class Varray:
    __array_priority__ = 1000

    def __init__(self, val, fp_flag=None) -> None:
        if fp_flag is None:
            self.fp = 0
            warnings.warn(
                "No floating point format specified; using fp64", stacklevel=2
            )
        else:
            self.fp = fp_flag
        if self.fp == 0:
            self.value = np.asarray(
                val, dtype=np.complex128 if np.iscomplexobj(val) else np.float64
            )
        elif self.fp == 1:
            dtype = np.complex64 if np.iscomplexobj(val) else np.float32
            self.value = np.asarray(val, dtype=dtype).astype(
                np.complex128 if np.iscomplexobj(val) else np.float64
            )
        else:
            exponent, mantissa = {
                2: (8, 10),
                3: (5, 10),
                4: (8, 7),
                5: (4, 3),
                6: (5, 2),
            }[self.fp]
            quantize = getattr(
                importlib.import_module("aerial_lls.common.varray.util_quant_fp"),
                "util_quant_fp",
            )
            self.value = quantize(val, exponent, mantissa)

    def getValue(self):
        return np.asarray(
            self.value,
            dtype=np.complex128 if np.iscomplexobj(self.value) else np.float64,
        )

    def _new(self, value):
        return Varray(value, self.fp)

    def __array__(self, dtype=None):
        return np.asarray(self.value, dtype=dtype)

    def __add__(self, other):
        return self._new(self.getValue() + _value(other))

    def __radd__(self, other):
        return self._new(_value(other) + self.getValue())

    def __sub__(self, other):
        return self._new(self.getValue() - _value(other))

    def __rsub__(self, other):
        return self._new(_value(other) - self.getValue())

    def __neg__(self):
        return self._new(-self.getValue())

    def __pos__(self):
        return self._new(+self.getValue())

    def __mul__(self, other):
        return self._new(self.getValue() * _value(other))

    def __rmul__(self, other):
        return self._new(_value(other) * self.getValue())

    def __matmul__(self, other):
        return self._new(self.getValue() @ _value(other))

    def __rmatmul__(self, other):
        return self._new(_value(other) @ self.getValue())

    def __truediv__(self, other):
        return self._new(self.getValue() / _value(other))

    def __rtruediv__(self, other):
        return self._new(_value(other) / self.getValue())

    def __pow__(self, other):
        return self._new(self.getValue() ** _value(other))

    def __lt__(self, other):
        return self._new(self.getValue() < _value(other))

    def __gt__(self, other):
        return self._new(self.getValue() > _value(other))

    def __le__(self, other):
        return self._new(self.getValue() <= _value(other))

    def __ge__(self, other):
        return self._new(self.getValue() >= _value(other))

    def __ne__(self, other):
        return self._new(self.getValue() != _value(other))

    def __eq__(self, other):
        return self._new(self.getValue() == _value(other))

    def __and__(self, other):
        return self._new(self.value & other.value)

    def __or__(self, other):
        return self._new(self.value | other.value)

    def __invert__(self):
        return self._new(~self.value)

    def __getitem__(self, index):
        return self._new(self.getValue()[index])

    def __setitem__(self, index, assigned) -> None:
        self.value[index] = _value(assigned)

    def __len__(self):
        return len(self.value)

    def __abs__(self):
        return self._new(np.abs(self.getValue()))

    def pagemtimes(self, *args):
        if len(args) == 1:
            return self._new(np.matmul(self.getValue(), _value(args[0])))
        if len(args) == 3:
            op_a, obj2, op_b = args
            a, b = self.getValue(), _value(obj2)
            if op_a in ("transpose", "ctranspose"):
                a = np.swapaxes(a.conj() if op_a == "ctranspose" else a, -1, -2)
            if op_b in ("transpose", "ctranspose"):
                b = np.swapaxes(b.conj() if op_b == "ctranspose" else b, -1, -2)
            return self._new(np.matmul(a, b))
        raise TypeError("pagemtimes accepts 2 or 4 MATLAB arguments")

    def mrdivide(self, other):
        return self._new(np.linalg.solve(_value(other).T, self.getValue().T).T)

    def mldivide(self, other):
        return self._new(np.linalg.solve(self.getValue(), _value(other)))

    def sqrt(self):
        return self._new(np.sqrt(self.getValue()))

    def log2(self):
        return self._new(np.log2(self.getValue()))

    def log10(self):
        return self._new(np.log10(self.getValue()))

    def real(self):
        return self._new(np.real(self.getValue()))

    def imag(self):
        return self._new(np.imag(self.getValue()))

    def floor(self):
        return self._new(np.floor(self.getValue()))

    def ceil(self):
        return self._new(np.ceil(self.getValue()))

    def round(self):
        return self._new(np.round(self.getValue()))

    def diag(self):
        return self._new(np.diag(self.getValue()))

    def tril(self, val=0):
        return self._new(np.tril(self.getValue(), val))

    def conj(self):
        return self._new(np.conj(self.getValue()))

    def sum(self, dim=None):
        return self._new(np.sum(self.getValue(), axis=_axis(dim)))

    def mean(self, dim=None):
        return self._new(np.mean(self.getValue(), axis=_axis(dim)))

    def len(self):
        return Varray(max(self.value.shape))

    def reshape(self, dim):
        return self._new(np.reshape(self.getValue(), tuple(dim), order="F"))

    def permute(self, dim):
        return self._new(np.transpose(self.getValue(), tuple(int(x) - 1 for x in dim)))

    def repmat(self, dim):
        return self._new(np.tile(self.getValue(), tuple(dim)))

    def circshift(self, shiftValue):
        return self._new(np.roll(self.getValue(), shiftValue))

    def ctranspose(self):
        return self._new(np.conj(self.getValue()).T)

    def pagectranspose(self):
        return self._new(np.swapaxes(np.conj(self.getValue()), -1, -2))

    def transpose(self):
        return self._new(self.getValue().T)

    def horzcat(self, other):
        return self._new(np.hstack((self.getValue(), _value(other))))

    def vertcat(self, other):
        return self._new(np.vstack((self.getValue(), _value(other))))

    # MATLAB operator method names retained as callable aliases for structural
    # fidelity and for translated code that invokes methods explicitly.
    def plus(self, other):
        return self + other

    def minus(self, other):
        return self - other

    def uminus(self):
        return -self

    def uplus(self):
        return +self

    def times(self, other):
        return self * other

    def mtimes(self, other):
        return self @ other

    def rdivide(self, other):
        return self / other

    def ldivide(self, other):
        return self._new(_value(other) / self.getValue())

    def power(self, other):
        return self**other

    def lt(self, other):
        return self < other

    def gt(self, other):
        return self > other

    def le(self, other):
        return self <= other

    def ge(self, other):
        return self >= other

    def ne(self, other):
        return self != other

    def eq(self, other):
        return self == other

    def and_(self, other):
        return self & other

    def not_(self):
        return ~self

    def subsref(self, index):
        return self[index]

    def subsasgn(self, index, value):
        self[index] = value
        return self

    def chol(self, tri_flag, fp_flag):
        return _dependency("Varray_util_chol_3d")(self, tri_flag, fp_flag)

    def ldl(self, fp_flag):
        return _dependency("Varray_util_LDL_3d")(self, fp_flag)

    def forward_sub(self, other, fp_flag):
        return _dependency("Varray_util_forward_sub_3d")(self, other, fp_flag)

    def backward_sub(self, other, fp_flag):
        return _dependency("Varray_util_backward_sub_3d")(self, other, fp_flag)

    def inv_tri(self, tri_flag, fp_flag):
        return _dependency("Varray_util_inv_tri_3d")(self, tri_flag, fp_flag)

    @staticmethod
    def colon(start, *args):
        if len(args) == 1:
            stop, step = _value(args[0]), 1
        elif len(args) == 2:
            step, stop = _value(args[0]), _value(args[1])
        else:
            raise TypeError("colon expects stop or step, stop")
        return Varray(np.arange(_value(start), stop + step, step))


def _axis(dim):
    return None if dim is None else int(dim) - 1


def _dependency(name):
    return getattr(importlib.import_module(f"aerial_lls.common.varray.{name}"), name)
