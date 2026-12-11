/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef CUPHY_ML_CHEST_MODEL_CORE_OOB_H
#define CUPHY_ML_CHEST_MODEL_CORE_OOB_H

#include "common.hpp"

namespace mlbased_core {

enum class OutOfBoundsPolicyRd { Clamp, Mirror, Zero, None };
enum class OutOfBoundsPolicyWr { Mask, None };

template <OutOfBoundsPolicyRd... Policies>
struct OOBRd {
    static constexpr int rank() { return sizeof...(Policies); }

private:
    template <OutOfBoundsPolicyRd First, OutOfBoundsPolicyRd... Rest>
    DEVICE_HOST static constexpr OutOfBoundsPolicyRd get_at(int index) {
        if (index == 0) {
            return First;
        }
        if constexpr (sizeof...(Rest) == 0) {
            return OutOfBoundsPolicyRd::None;
        } else {
            return get_at<Rest...>(index - 1);
        }
    }

public:
    DEVICE_HOST static constexpr OutOfBoundsPolicyRd get(int index) {
        if (index < 0 || index >= rank()) {
            return OutOfBoundsPolicyRd::None;
        }
        if constexpr (sizeof...(Policies) == 0) {
            return OutOfBoundsPolicyRd::None;
        } else {
            return get_at<Policies...>(index);
        }
    }
};

template <OutOfBoundsPolicyWr... Policies>
struct OOBWr {
    static constexpr int rank() { return sizeof...(Policies); }

private:
    template <OutOfBoundsPolicyWr First, OutOfBoundsPolicyWr... Rest>
    DEVICE_HOST static constexpr OutOfBoundsPolicyWr get_at(int index) {
        if (index == 0) {
            return First;
        }
        if constexpr (sizeof...(Rest) == 0) {
            return OutOfBoundsPolicyWr::None;
        } else {
            return get_at<Rest...>(index - 1);
        }
    }

public:
    DEVICE_HOST static constexpr OutOfBoundsPolicyWr get(int index) {
        if (index < 0 || index >= rank()) {
            return OutOfBoundsPolicyWr::None;
        }
        if constexpr (sizeof...(Policies) == 0) {
            return OutOfBoundsPolicyWr::None;
        } else {
            return get_at<Policies...>(index);
        }
    }
};

template <int Dim, OutOfBoundsPolicyRd Policy>
struct DimOOBRd {
    static constexpr int dim = Dim;
    static constexpr OutOfBoundsPolicyRd policy = Policy;
};

template <int Dim, OutOfBoundsPolicyWr Policy>
struct DimOOBWr {
    static constexpr int dim = Dim;
    static constexpr OutOfBoundsPolicyWr policy = Policy;
};

template <typename... Overrides>
struct UniqueDimsRd : std::true_type {};

template <typename First, typename... Rest>
struct UniqueDimsRd<First, Rest...>
    : std::bool_constant<((First::dim != Rest::dim) && ...) && UniqueDimsRd<Rest...>::value> {};

template <typename... Overrides>
struct UniqueDimsWr : std::true_type {};

template <typename First, typename... Rest>
struct UniqueDimsWr<First, Rest...>
    : std::bool_constant<((First::dim != Rest::dim) && ...) && UniqueDimsWr<Rest...>::value> {};

template <int Rank, typename... Overrides>
struct OOBRdByDim {
    static_assert(((Overrides::dim >= 0 && Overrides::dim < int(Rank)) && ...),
                  "Out-of-bounds read override dim is out of range");
    static_assert(UniqueDimsRd<Overrides...>::value,
                  "Duplicate out-of-bounds read override dims are not allowed");

    static constexpr int rank() { return Rank; }

private:
    template <typename First, typename... Rest>
    DEVICE_HOST static constexpr OutOfBoundsPolicyRd get_override(int index) {
        if (index == First::dim) {
            return First::policy;
        }
        if constexpr (sizeof...(Rest) == 0) {
            return OutOfBoundsPolicyRd::None;
        } else {
            return get_override<Rest...>(index);
        }
    }

public:
    DEVICE_HOST static constexpr OutOfBoundsPolicyRd get(int index) {
        if constexpr (sizeof...(Overrides) == 0) {
            return OutOfBoundsPolicyRd::None;
        } else {
            return get_override<Overrides...>(index);
        }
    }
};

template <int Rank, typename... Overrides>
struct OOBWrByDim {
    static_assert(((Overrides::dim >= 0 && Overrides::dim < int(Rank)) && ...),
                  "Out-of-bounds write override dim is out of range");
    static_assert(UniqueDimsWr<Overrides...>::value,
                  "Duplicate out-of-bounds write override dims are not allowed");

    static constexpr int rank() { return Rank; }

private:
    template <typename First, typename... Rest>
    DEVICE_HOST static constexpr OutOfBoundsPolicyWr get_override(int index) {
        if (index == First::dim) {
            return First::policy;
        }
        if constexpr (sizeof...(Rest) == 0) {
            return OutOfBoundsPolicyWr::None;
        } else {
            return get_override<Rest...>(index);
        }
    }

public:
    DEVICE_HOST static constexpr OutOfBoundsPolicyWr get(int index) {
        if constexpr (sizeof...(Overrides) == 0) {
            return OutOfBoundsPolicyWr::None;
        } else {
            return get_override<Overrides...>(index);
        }
    }
};

template <int Rank>
struct DefaultOutOfBoundsPoliciesRd {
    using type = OOBRdByDim<Rank>;
};

template <int Rank>
struct DefaultOutOfBoundsPoliciesWr {
    using type = OOBWrByDim<Rank>;
};

template <int Rank,
          typename Read_ = typename DefaultOutOfBoundsPoliciesRd<Rank>::type,
          typename Write_ = typename DefaultOutOfBoundsPoliciesWr<Rank>::type>
struct LayerOutputOOB {
    using ReadPolicy = Read_;
    using WritePolicy = Write_;
};

} // namespace mlbased_core

#endif // CUPHY_ML_CHEST_MODEL_CORE_OOB_H
