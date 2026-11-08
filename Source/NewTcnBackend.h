#pragma once
#include "FastEnhancerBackend.h"
namespace dereverb {
FastEnhancerFactory makeNewTcnFactory(const void* data, std::size_t bytes, bool openvino,
                                      const char* label, int modelHop, int hidden, int threads=0, SilenceTail tail={});
}
