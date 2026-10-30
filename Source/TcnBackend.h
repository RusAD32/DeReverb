#pragma once
#include "FastEnhancerBackend.h"
namespace dereverb
{
FastEnhancerFactory makeTcnFactory (const void* model, std::size_t bytes, int step,
                                  int threads = 0, SilenceTail tail = {});
}
