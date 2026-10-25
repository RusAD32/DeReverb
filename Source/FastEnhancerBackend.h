#pragma once
#include "EnhancementBackend.h"

namespace dereverb
{
std::unique_ptr<EnhancementBackend> makeFastEnhancer (
    const void* model, std::size_t bytes, int step, int threads = 0);
}
