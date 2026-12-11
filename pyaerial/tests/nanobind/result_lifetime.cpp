// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "keep_result_elements_alive.hpp"

#include <memory>
#include <stdexcept>

namespace nb = nanobind;

namespace {
struct Owner final {
    /** Construct the producer whose lifetime is tracked by its outputs.
     * @param[in] value Value shared with each output element.
     */
    explicit Owner(int value) : value_{std::make_shared<int>(value)} {}
    std::shared_ptr<int> value_;
};

struct Element final {
    std::weak_ptr<int> value_{};

    /** Read the value while the output still retains its producer.
     * @return Shared value; the return value must be checked.
     * @throws std::runtime_error If the producer has already been released.
     */
    [[nodiscard]] int read() const {
        const auto value{value_.lock()};
        if (!value) {
            throw std::runtime_error("Producer was released before its output");
        }
        return *value;
    }
};
} // namespace

NB_MODULE(_pyaerial_result_lifetime_test, module) {
    nb::class_<Element>(module, "Element").def("read", &Element::read);
    nb::class_<Owner>(module, "Owner", nb::is_weak_referenceable())
        .def(nb::init<int>())
        .def("list", [](const Owner& owner) {
            nb::list result;
            result.append(Element{owner.value_});
            return result;
        }, nb::call_policy<pycuphy::detail::KeepAliveResultElements>())
        .def("tuple", [](const Owner& owner) {
            return nb::make_tuple(Element{owner.value_});
        }, nb::call_policy<pycuphy::detail::KeepAliveResultElements>())
        .def("nested", [](const Owner& owner) {
            nb::dict result;
            result["elements"] = nb::make_tuple(Element{owner.value_});
            return result;
        }, nb::call_policy<pycuphy::detail::KeepAliveResultElements>());
}
