#pragma once
#include "EnhancementBackend.h"
#include "UvrInference.h"
#include <functional>

namespace dereverb
{
// Experimental unchanged UVR weights, 160-frame windows. Both output selections
// share one PDC and one inference call per 32 frames for aligned audio A/B.
int defaultUvrThreads() noexcept;
std::unique_ptr<EnhancementBackend> makeUvr (
    UvrModelData models, std::function<int()> mode, int threads = 0);
}
