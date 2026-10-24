#pragma once
#include "UvrBackend.h"
#include <DeReverbUvrModel.h>

namespace dereverb
{
inline std::unique_ptr<EnhancementBackend> makeEmbeddedUvr (std::function<int()> mode, int threads = 0)
{
#if DEREVERB_UVR_OPENVINO
    UvrModelData models {
        { DeReverbUvrModel::uvr_analysis_onnx, static_cast<std::size_t> (DeReverbUvrModel::uvr_analysis_onnxSize) },
        { DeReverbUvrModel::uvr_mask_onnx, static_cast<std::size_t> (DeReverbUvrModel::uvr_mask_onnxSize) },
        { DeReverbUvrModel::uvr_synthesis_onnx, static_cast<std::size_t> (DeReverbUvrModel::uvr_synthesis_onnxSize) }
    };
#else
    UvrModelData models { {},
        { DeReverbUvrModel::uvr_dereverb_44100_wave_onnx, static_cast<std::size_t> (DeReverbUvrModel::uvr_dereverb_44100_wave_onnxSize) }, {} };
#endif
    return makeUvr (models, std::move (mode), threads);
}
}
