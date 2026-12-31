#pragma once

#include "GpuInference.h"
#include <stdexcept>
#include <string_view>

namespace dereverb
{
// Explicit test requests must not silently select the first detected GPU,
// especially on a machine with both integrated and discrete graphics.
inline GpuProvider requestedDevice (std::string_view name)
{
    if (name == "cuda") return GpuProvider::cuda;
    if (name == "directml") return GpuProvider::directML;
    if (name == "coreml") return GpuProvider::coreML;
    if (name == "migraphx") return GpuProvider::migraphX;
    if (name == "openvino-gpu") return GpuProvider::openVino;
    throw std::invalid_argument ("Expected cuda, directml, coreml, migraphx or openvino-gpu");
}
}
