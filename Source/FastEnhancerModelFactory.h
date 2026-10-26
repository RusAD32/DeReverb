#pragma once
#include "FastEnhancerBackend.h"
#include "SelectableBackend.h"
#include <DeReverbFastModel.h>
#include <array>
#include <stdexcept>

namespace dereverb
{
// Stable mapping: Small Best/Latest retain indices 0/1; Medium uses 2/3.
inline FastEnhancerFactory makeEmbeddedFastEnhancerModelFactory (int mode, int threads = 0, SilenceTail tail = {})
{
    FastEnhancerFactory core;
    switch (mode)
    {
        case 0: core = makeFastEnhancerFactory (DeReverbFastModel::fastenhancer_best_3000_onnx,
            static_cast<std::size_t> (DeReverbFastModel::fastenhancer_best_3000_onnxSize), 3000, threads, tail); break;
        case 1: core = makeFastEnhancerFactory (DeReverbFastModel::fastenhancer_latest_7750_onnx,
            static_cast<std::size_t> (DeReverbFastModel::fastenhancer_latest_7750_onnxSize), 7750, threads, tail); break;
        case 2: core = makeMediumEnhancerFactory (DeReverbFastModel::fastenhancer_medium_best_36000_onnx,
            static_cast<std::size_t> (DeReverbFastModel::fastenhancer_medium_best_36000_onnxSize), 36000, threads, tail); break;
        case 3: core = makeMediumEnhancerFactory (DeReverbFastModel::fastenhancer_medium_latest_46750_onnx,
            static_cast<std::size_t> (DeReverbFastModel::fastenhancer_medium_latest_46750_onnxSize), 46750, threads, tail); break;
        default: throw std::runtime_error ("Unknown FastEnhancer model");
    }
    return [core = std::move (core)] { return makeAlignedFastEnhancer (core()); };
}
inline std::unique_ptr<EnhancementBackend> makeEmbeddedFastEnhancerModel (int mode, int threads = 0, SilenceTail tail = {})
{
    return makeEmbeddedFastEnhancerModelFactory (mode, threads, std::move (tail))();
}
inline FastEnhancerFactory makeEmbeddedFastEnhancerFactory (std::function<int()> selection, int threads = 0, SilenceTail tail = {})
{
    std::array<FastEnhancerFactory, 4> factories;
    for (int i = 0; i < 4; ++i) factories[static_cast<std::size_t> (i)] = makeEmbeddedFastEnhancerModelFactory (i, threads, tail);
    return [factories = std::move (factories), selection = std::move (selection)]
    {
        std::vector<std::unique_ptr<EnhancementBackend>> models;
        for (const auto& factory : factories) models.push_back (factory());
        return makeSelectableBackend (std::move (models), selection);
    };
}
inline std::unique_ptr<EnhancementBackend> makeEmbeddedFastEnhancer (std::function<int()> selection, int threads = 0, SilenceTail tail = {})
{
    return makeEmbeddedFastEnhancerFactory (std::move (selection), threads, std::move (tail))();
}
}
