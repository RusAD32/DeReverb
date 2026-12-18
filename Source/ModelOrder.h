#pragma once
#include <RoomLearning.h>
#include <array>
#include <cstddef>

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

inline constexpr std::array menuOrder { RoomModel::fast, RoomModel::wide, RoomModel::alternate, RoomModel::large };

inline constexpr int modelSlotForChoice (int choice) noexcept
{
    return choice >= 0 && choice < int (hostModels.size())
        ? int (hostModels[static_cast<std::size_t> (choice)].slot) : int (RoomModel::wide);
}

inline constexpr int modelChoiceForSlot (int slot) noexcept
{
    for (std::size_t i = 0; i < hostModels.size(); ++i)
        if (int (hostModels[i].slot) == slot) return int (i);
    return 0;
}

static_assert ([]
{
    for (int i = 0; i < int (hostModels.size()); ++i)
        if (modelChoiceForSlot (modelSlotForChoice (i)) != i) return false;
    return true;
}());
}
