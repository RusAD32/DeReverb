#pragma once
#include <RoomLearning.h>
#include <array>
#include <cstddef>
#include <string_view>

namespace dereverb
{
// Indexed by the *persisted host parameter*, including its automation
// endpoints. Neither the engine slot nor the display order is a host ID.
struct ModelInfo
{
    RoomModel slot;
    const char* savedId;
    const char* label;
    const char* cpuCost;
};

inline constexpr std::array<ModelInfo, 4> hostModels {{
    { RoomModel::wide,      "B", "Quality A",           "Medium" },
    { RoomModel::large,     "D", "Maximum (very slow)", "Very high" },
    { RoomModel::alternate, "C", "Quality B",           "Medium" },
    { RoomModel::fast,      "A", "Fast",                "Low" }
}};

inline constexpr int embeddedModelCount = int (hostModels.size());
using ModelLatencies = std::array<int, hostModels.size()>;
inline constexpr std::array menuOrder { RoomModel::fast, RoomModel::wide, RoomModel::alternate, RoomModel::large };

inline constexpr const ModelInfo& modelForChoice (int choice) noexcept
{
    return choice >= 0 && choice < embeddedModelCount
        ? hostModels[static_cast<std::size_t> (choice)] : hostModels.front();
}

inline constexpr int modelSlotForChoice (int choice) noexcept
{
    return int (modelForChoice (choice).slot);
}

// Invalid external IDs must be rejected, never silently mapped to Quality A.
inline constexpr int modelChoiceForId (std::string_view id) noexcept
{
    for (std::size_t i = 0; i < hostModels.size(); ++i)
        if (hostModels[i].savedId == id) return int (i);
    return -1;
}

inline constexpr int modelChoiceForSlot (int slot) noexcept
{
    for (std::size_t i = 0; i < hostModels.size(); ++i)
        if (int (hostModels[i].slot) == slot) return int (i);
    return 0;
}

// JUCE menu item IDs are one-based, even though choices are zero-based.
inline constexpr int modelMenuId (RoomModel slot) noexcept
{
    return modelChoiceForSlot (int (slot)) + 1;
}

static_assert ([]
{
    for (int i = 0; i < embeddedModelCount; ++i)
        if (modelChoiceForSlot (modelSlotForChoice (i)) != i
            || modelChoiceForId (modelForChoice (i).savedId) != i) return false;
    return true;
}());
}
