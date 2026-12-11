/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef PYAERIAL_KEEP_RESULT_ELEMENTS_ALIVE_HPP
#define PYAERIAL_KEEP_RESULT_ELEMENTS_ALIVE_HPP

#include <nanobind/nanobind.h>

namespace pycuphy::detail {

inline void keep_result_elements_alive(PyObject* result, PyObject* owner) {
    if (PyList_Check(result)) {
        const Py_ssize_t size = PyList_Size(result);
        for (Py_ssize_t index = 0; index < size; ++index) {
            keep_result_elements_alive(PyList_GetItem(result, index), owner);
        }
        return;
    }

    if (PyTuple_Check(result)) {
        const Py_ssize_t size = PyTuple_Size(result);
        for (Py_ssize_t index = 0; index < size; ++index) {
            keep_result_elements_alive(PyTuple_GetItem(result, index), owner);
        }
        return;
    }

    if (PyDict_Check(result)) {
        Py_ssize_t position = 0;
        PyObject* key{};
        PyObject* value{};
        while (PyDict_Next(result, &position, &key, &value)) {
            keep_result_elements_alive(value, owner);
        }
        return;
    }

    nanobind::detail::keep_alive(result, owner);
}

struct KeepAliveResultElements final {
    template <typename NArgs>
    static void precall(PyObject**, NArgs, nanobind::detail::cleanup_list*) {}

    template <typename NArgs>
    static void postcall(PyObject** args, NArgs, PyObject* result) {
        static_assert(NArgs::value >= 1, "Result ownership requires an owner argument");
        if (result != nullptr) {
            keep_result_elements_alive(result, args[0]);
        }
    }
};

} // namespace pycuphy::detail

#endif // PYAERIAL_KEEP_RESULT_ELEMENTS_ALIVE_HPP
