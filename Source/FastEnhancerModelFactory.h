#pragma once
#include "FastEnhancerBackend.h"
#include "SelectableBackend.h"
#include <DeReverbFastModel.h>

namespace dereverb
{
inline std::unique_ptr<EnhancementBackend> makeEmbeddedFastEnhancerModel (int mode, int threads = 0)
{
    return mode == 0
        ? makeFastEnhancer (DeReverbFastModel::fastenhancer_best_103000_onnx,
            static_cast<std::size_t> (DeReverbFastModel::fastenhancer_best_103000_onnxSize), 103000, threads)
        : makeFastEnhancer (DeReverbFastModel::fastenhancer_latest_128000_onnx,
            static_cast<std::size_t> (DeReverbFastModel::fastenhancer_latest_128000_onnxSize), 128000, threads);
}
inline std::unique_ptr<EnhancementBackend> makeEmbeddedFastEnhancer (std::function<int()> mode, int threads = 0)
{
    return makeSelectableBackend (makeEmbeddedFastEnhancerModel (0, threads),
                                 makeEmbeddedFastEnhancerModel (1, threads), std::move (mode));
}
}
