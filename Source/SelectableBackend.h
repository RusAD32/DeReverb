#pragma once
#include "EnhancementBackend.h"
#include <functional>
#include <vector>

namespace dereverb
{
// Construct both models outside processing. Selection is read only by the
// inference worker; it never loads a session or allocates on the audio thread.
std::unique_ptr<EnhancementBackend> makeSelectableBackend (
    std::unique_ptr<EnhancementBackend> economy,
    std::unique_ptr<EnhancementBackend> cpu,
    std::function<int()> requestedMode);
std::unique_ptr<EnhancementBackend> makeSelectableBackend (
    std::vector<std::unique_ptr<EnhancementBackend>> models,
    std::function<int()> requestedMode);
}
