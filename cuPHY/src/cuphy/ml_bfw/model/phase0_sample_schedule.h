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

#ifndef CUPHY_ML_BFW_MODEL_PHASE0_SAMPLE_SCHEDULE_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_PHASE0_SAMPLE_SCHEDULE_H_INCLUDED_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <string_view>

namespace ml_bfw_phase0
{

// Experimental, capture-time schedule selection. No arithmetic selector is
// inferred from these shorter launch ranges; callers pin the reference extent.
enum class PlanKind
{
    Off,
    BalancedPair,
    Pair247,
    Pair330,
    Triple256
};
enum class Canvas
{
    All,
    N16Pd2,
    N4Pd4,
    N8Pd4
};
enum class Stagger
{
    Automatic,
    Gram,
    Rzf
};

struct MapEntry final
{
    Canvas canvas = Canvas::All; //!< Canvas selected by this map entry.
    int capacity = 0; //!< Whole-model sample capacity matched by this entry.
    PlanKind plan = PlanKind::Off; //!< Partition requested for the matched point.
    Stagger stagger = Stagger::Automatic; //!< Follower-subset launch milestone.
};

/** Fixed map of unique canvas/capacity pairs; only initialized entries are exposed. */
class ScheduleMap final
{
public:
    /** Insert a unique pair, or leave the map unchanged when full or duplicated. */
    [[nodiscard]] bool insert(const MapEntry& entry) noexcept
    {
        for(const auto& existing : *this)
        {
            if(existing.canvas == entry.canvas && existing.capacity == entry.capacity)
            {
                return false;
            }
        }
        if(size_ == storage_.size())
        {
            return false;
        }
        storage_[size_++] = entry;
        return true;
    }

    /** Start of the read-only initialized range. */
    [[nodiscard]] const MapEntry* begin() const noexcept
    {
        return storage_.data();
    }
    /** End of the read-only initialized range. */
    [[nodiscard]] const MapEntry* end() const noexcept
    {
        return storage_.data() + size_;
    }

private:
    std::array<MapEntry, 9> storage_{};
    std::size_t size_ = 0;
};

struct Policy final
{
    PlanKind plan = PlanKind::Off; //!< Global partition when no map is supplied.
    Canvas canvas = Canvas::All; //!< Canvas filter for the global partition.
    Stagger stagger = Stagger::Automatic; //!< Global follower launch milestone.
    bool mapped = false; //!< Select per-point map entries instead of the global policy.
    ScheduleMap map{}; //!< Bounded unique canvas/capacity overrides.
};

struct Plan final
{
    int subsets = 1; //!< Number of independent sample subsets.
    int count[3] = {0, 0, 0}; //!< Sample counts per subset; unused entries are zero.
    bool afterRzf = false; //!< Launch followers after rZF rather than Gram.

    /**
     * Return the sample offset of a subset.
     * @param[in] index Prefix length in [0, 3]; 3 gives the total sample count.
     * @return Sum of count entries before index.
     */
    [[nodiscard]] int origin(int index) const noexcept
    {
        int result = 0;
        for(int i = 0; i < index; ++i)
        {
            result += count[i];
        }
        return result;
    }
};

enum class RegionPartition
{
    Unsplit,
    Legacy,
    Pinned
};

struct RegionScheduleInput final
{
    int capacity = 0; //!< Fixed whole-model sample capacity.
    int count = 0; //!< Active execution extent of this region.
    int origin = 0; //!< Window-relative region origin.
    int regionCount = 0; //!< Number of regions sharing this invocation.
    bool defaultPoint = false; //!< Region selects the configured operating point.
    bool collapsed = false; //!< Region uses a collapsed canvas.
    bool masked = false; //!< Region uses the masked Body variant.
    Plan legacy{}; //!< Default-point partition established at initialization.
    Plan extra{}; //!< Qualified canvas partition established at initialization.
};

struct SampleRange final
{
    int origin = 0; //!< Region-local sample origin, fixed across partial windows.
    int count = 0; //!< Samples to execute; zero for an inactive follower.
    int arithmeticBatch = 0; //!< Pinned reference extent, or zero for subset-local arithmetic.
};

struct ResolvedRegionSchedule final
{
    RegionPartition partition = RegionPartition::Unsplit; //!< Selected numerical ownership.
    int subsets = 1; //!< Number of initialized ranges, including inactive followers.
    std::array<SampleRange, 3> ranges{}; //!< Fixed-storage execution ranges.
};

/**
 * Resolve execution and arithmetic ownership without CUDA state or allocation.
 * @param[in] input Validated region and initialization-time plans, each with at most three subsets.
 * @return Region-local ranges preserving the configured partition and reference arithmetic.
 */
[[nodiscard]] inline ResolvedRegionSchedule resolveRegionSchedule(const RegionScheduleInput& input) noexcept
{
    ResolvedRegionSchedule result;
    result.ranges[0].count = input.count;
    if(input.regionCount != 1 || input.origin != 0)
    {
        return result;
    }

    // Only full collapsed windows inherit whole-capacity reference arithmetic.
    const bool pinned = input.extra.subsets > 1 && input.collapsed && input.masked
                        && input.count == input.capacity;
    if(!pinned && !(input.legacy.subsets > 1 && input.defaultPoint))
    {
        return result;
    }

    result.partition = pinned ? RegionPartition::Pinned : RegionPartition::Legacy;
    const Plan& plan = pinned ? input.extra : input.legacy;
    result.subsets = plan.subsets;
    // Short eager windows retain initialized boundaries and deactivate unused followers.
    for(int index = 0; index < result.subsets; ++index)
    {
        auto& range = result.ranges[static_cast<std::size_t>(index)];
        range.origin = plan.origin(index);
        range.count = std::clamp(input.count - range.origin, 0, plan.count[index]);
        range.arithmeticBatch = pinned ? input.capacity : 0;
    }
    return result;
}

// The legacy default point can already split. Its arithmetic reference then
// belongs to the old subsets, not to the whole model capacity. Keep that path
// until a separately qualified reference mapping exists.
/**
 * Check whether an additional capture-time partition may be applied.
 * @param[in] qualifiedHardware Whether the hardware supports the extra schedule.
 * @param[in] canvas Whether the selected route is a masked canvas.
 * @param[in] defaultPoint Whether this is the legacy default operating point.
 * @param[in] legacySubsets Number of subsets already selected by the legacy route.
 * @return True if the extra schedule preserves the legacy arithmetic ownership.
 */
[[nodiscard]] inline bool canPlanExtra(bool qualifiedHardware, bool canvas, bool defaultPoint,
                                       int legacySubsets) noexcept
{
    return qualifiedHardware && canvas && !(defaultPoint && legacySubsets > 1);
}

// Strict, fixed-storage capture-time map: canvas:capacity=plan@stagger[;...].
// No allocation, whitespace normalization, duplicate override or silent fallback.
/**
 * Parse a strict fixed-storage canvas:capacity=plan@stagger map.
 * @param[in] text Null to keep value unchanged, or a null-terminated map string.
 * @param[in,out] value Global policy to extend; committed only on success.
 * @return False for malformed, duplicate, conflicting or unsupported entries.
 */
[[nodiscard]] inline bool parseMap(const char* text, Policy& value) noexcept
{
    if(text == nullptr)
    {
        return true;
    }
    if(value.plan != PlanKind::Off || value.canvas != Canvas::All ||
       value.stagger != Stagger::Automatic)
    {
        return false;
    }
    const std::string_view map(text);
    if(map.empty() || map.size() > 512)
    {
        return false;
    }
    Policy parsed = value;
    parsed.mapped = true;
    parsed.map = ScheduleMap{};
    size_t start = 0;
    while(start < map.size())
    {
        const size_t separator = map.find(';', start);
        const size_t end = separator == std::string_view::npos ? map.size() : separator;
        const std::string_view entry = map.substr(start, end - start);
        const size_t colon = entry.find(':');
        const size_t equals = entry.find('=');
        const size_t at = entry.find('@');
        if(colon == std::string_view::npos || equals == std::string_view::npos ||
           at == std::string_view::npos || !(colon < equals && equals < at))
        {
            return false;
        }
        const auto canvas = entry.substr(0, colon);
        const auto capacity = entry.substr(colon + 1, equals - colon - 1);
        const auto plan = entry.substr(equals + 1, at - equals - 1);
        const auto stagger = entry.substr(at + 1);
        MapEntry selected;
        if(canvas == "16x2")
        {
            selected.canvas = Canvas::N16Pd2;
        }
        else if(canvas == "4x4")
        {
            selected.canvas = Canvas::N4Pd4;
        }
        else if(canvas == "8x4")
        {
            selected.canvas = Canvas::N8Pd4;
        }
        else
        {
            return false;
        }
        if(capacity == "137")
        {
            selected.capacity = 137;
        }
        else if(capacity == "411")
        {
            selected.capacity = 411;
        }
        else if(capacity == "822")
        {
            selected.capacity = 822;
        }
        else
        {
            return false;
        }
        if(plan == "off")
        {
            selected.plan = PlanKind::Off;
        }
        else if(plan == "pair-balanced")
        {
            selected.plan = PlanKind::BalancedPair;
        }
        else if(plan == "pair-247")
        {
            selected.plan = PlanKind::Pair247;
        }
        else if(plan == "pair-330")
        {
            selected.plan = PlanKind::Pair330;
        }
        else if(plan == "triple-256")
        {
            selected.plan = PlanKind::Triple256;
        }
        else
        {
            return false;
        }
        if(stagger == "auto")
        {
            selected.stagger = Stagger::Automatic;
        }
        else if(stagger == "gram")
        {
            selected.stagger = Stagger::Gram;
        }
        else if(stagger == "rzf")
        {
            selected.stagger = Stagger::Rzf;
        }
        else
        {
            return false;
        }
        if(selected.plan == PlanKind::Off)
        {
            if(selected.stagger != Stagger::Automatic)
            {
                return false;
            }
        }
        else if(selected.capacity == 137 ||
                (selected.plan == PlanKind::Pair247 && selected.capacity != 411) ||
                ((selected.plan == PlanKind::Pair330 || selected.plan == PlanKind::Triple256) &&
                 selected.capacity != 822))
        {
            return false;
        }
        if(!parsed.map.insert(selected))
        {
            return false;
        }
        if(separator == std::string_view::npos)
        {
            break;
        }
        start = separator + 1;
        if(start == map.size())
        {
            return false;
        }
    }
    value = parsed;
    return true;
}

/**
 * Parse explicit capture-time scheduling controls without allocating.
 * @param[in] plan Null or an accepted partition name.
 * @param[in] canvas Null or an accepted canvas filter.
 * @param[in] stagger Null or an accepted follower launch milestone.
 * @param[out] out Parsed policy; unchanged on failure.
 * @param[in] map Optional strict per-point map, mutually exclusive with nondefault globals.
 * @return True if all supplied controls are valid.
 */
[[nodiscard]] inline bool parsePolicy(const char* plan, const char* canvas, const char* stagger,
                                      Policy& out, const char* map = nullptr) noexcept
{
    Policy value;
    if(plan == nullptr || std::strcmp(plan, "off") == 0)
    {
        value.plan = PlanKind::Off;
    }
    else if(std::strcmp(plan, "pair-balanced") == 0)
    {
        value.plan = PlanKind::BalancedPair;
    }
    else if(std::strcmp(plan, "pair-247") == 0)
    {
        value.plan = PlanKind::Pair247;
    }
    else if(std::strcmp(plan, "pair-330") == 0)
    {
        value.plan = PlanKind::Pair330;
    }
    else if(std::strcmp(plan, "triple-256") == 0)
    {
        value.plan = PlanKind::Triple256;
    }
    else
    {
        return false;
    }

    if(canvas == nullptr || std::strcmp(canvas, "all") == 0)
    {
        value.canvas = Canvas::All;
    }
    else if(std::strcmp(canvas, "16x2") == 0)
    {
        value.canvas = Canvas::N16Pd2;
    }
    else if(std::strcmp(canvas, "4x4") == 0)
    {
        value.canvas = Canvas::N4Pd4;
    }
    else if(std::strcmp(canvas, "8x4") == 0)
    {
        value.canvas = Canvas::N8Pd4;
    }
    else
    {
        return false;
    }

    if(stagger == nullptr || std::strcmp(stagger, "auto") == 0)
    {
        value.stagger = Stagger::Automatic;
    }
    else if(std::strcmp(stagger, "gram") == 0)
    {
        value.stagger = Stagger::Gram;
    }
    else if(std::strcmp(stagger, "rzf") == 0)
    {
        value.stagger = Stagger::Rzf;
    }
    else
    {
        return false;
    }
    if(!parseMap(map, value))
    {
        return false;
    }
    out = value;
    return true;
}

/**
 * Resolve a policy for one model capacity and padded canvas.
 * @param[in] policy Validated global or per-point scheduling policy.
 * @param[in] capacity Whole-model sample capacity; nonnegative.
 * @param[in] nUe Canvas UE extent.
 * @param[in] paddedRank Canvas slots per UE, including rank padding.
 * @return Partition counts covering capacity; unsupported points remain unsplit.
 */
[[nodiscard]] inline Plan planFor(const Policy& policy, int capacity, int nUe,
                                  int paddedRank) noexcept
{
    Plan result;
    result.count[0] = capacity;
    const bool n16 = nUe == 16 && paddedRank == 2;
    const bool n4 = nUe == 4 && paddedRank == 4;
    const bool n8 = nUe == 8 && paddedRank == 4;
    PlanKind kind = policy.mapped ? PlanKind::Off : policy.plan;
    Canvas canvas = policy.canvas;
    Stagger stagger = policy.stagger;
    if(policy.mapped)
    {
        for(const auto& entry : policy.map)
        {
            if(entry.capacity == capacity &&
               ((n16 && entry.canvas == Canvas::N16Pd2) || (n4 && entry.canvas == Canvas::N4Pd4) ||
                (n8 && entry.canvas == Canvas::N8Pd4)))
            {
                kind = entry.plan;
                canvas = entry.canvas;
                stagger = entry.stagger;
                break;
            }
        }
    }
    const bool selected = (n16 && (canvas == Canvas::All || canvas == Canvas::N16Pd2)) ||
                          (n4 && (canvas == Canvas::All || canvas == Canvas::N4Pd4)) ||
                          (n8 && (canvas == Canvas::All || canvas == Canvas::N8Pd4));
    if(!selected || (capacity != 411 && capacity != 822))
    {
        return result;
    }

    switch(kind)
    {
    case PlanKind::BalancedPair:
        result.subsets = 2;
        result.count[0] = capacity / 2;
        result.count[1] = capacity - result.count[0];
        break;
    case PlanKind::Pair247:
        if(capacity == 411)
        {
            result.subsets = 2;
            result.count[0] = 247;
            result.count[1] = 164;
        }
        break;
    case PlanKind::Pair330:
        if(capacity == 822)
        {
            result.subsets = 2;
            result.count[0] = 330;
            result.count[1] = 492;
        }
        break;
    case PlanKind::Triple256:
        if(capacity == 822)
        {
            result.subsets = 3;
            result.count[0] = 256;
            result.count[1] = 283;
            result.count[2] = 283;
        }
        break;
    case PlanKind::Off:
        break;
    }
    result.afterRzf = stagger == Stagger::Rzf || (stagger == Stagger::Automatic && capacity < 512);
    return result;
}

} // namespace ml_bfw_phase0
#endif // CUPHY_ML_BFW_MODEL_PHASE0_SAMPLE_SCHEDULE_H_INCLUDED_
