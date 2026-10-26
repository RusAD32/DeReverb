#pragma once
#include "EnhancementBackend.h"
#include <functional>

namespace dereverb
{
// Milliseconds of zero-valued analysis frames before pausing inference.
// An empty callback or zero selects continuous processing.
using SilenceTail = std::function<int()>;
std::unique_ptr<EnhancementBackend> makeFastEnhancer (
    const void* model, std::size_t bytes, int step, int threads = 0, SilenceTail = {});
// Create the session outside processing, then make independent stream state
// for each channel. Session runs are serialized by that engine's worker.
using FastEnhancerFactory = std::function<std::unique_ptr<EnhancementBackend>()>;
FastEnhancerFactory makeFastEnhancerFactory (
    const void* model, std::size_t bytes, int step, int threads = 0, SilenceTail = {});
FastEnhancerFactory makeMediumEnhancerFactory (
    const void* model, std::size_t bytes, int step, int threads = 0, SilenceTail = {});
std::unique_ptr<EnhancementBackend> makeAlignedFastEnhancer (std::unique_ptr<EnhancementBackend>);
}
