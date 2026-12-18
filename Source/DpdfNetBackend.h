#pragma once
#include "EnhancementBackend.h"
namespace dereverb
{
std::unique_ptr<EnhancementBackend> makeDpdfNet (const void* model, std::size_t bytes, int variant, int threads = 0);
inline std::unique_ptr<EnhancementBackend> makeDpdfNet2 (const void* model, std::size_t bytes, int threads = 0)
{
    return makeDpdfNet (model, bytes, 2, threads);
}
}
