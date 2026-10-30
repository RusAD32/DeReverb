#pragma once
#include "FastEnhancerBackend.h"
#include "TcnBackend.h"
#include "SelectableBackend.h"
#include <DeReverbFastModel.h>
#include <array>
#include <stdexcept>
namespace dereverb
{
inline FastEnhancerFactory makeEmbeddedFastEnhancerModelFactory(int mode,int threads=0,SilenceTail tail={})
{
    FastEnhancerFactory core;
    if (mode==0)
    {
#if DEREVERB_FASTENHANCER_INT8
        core=makeFastEnhancerFactory(DeReverbFastModel::fastenhancer_best_64000_int8_dynamic_onnx,
            DeReverbFastModel::fastenhancer_best_64000_int8_dynamic_onnxSize,64000,threads,tail);
#else
        core=makeFastEnhancerFactory(DeReverbFastModel::fastenhancer_best_64000_onnx,
            DeReverbFastModel::fastenhancer_best_64000_onnxSize,64000,threads,tail);
#endif
    }
    else if (mode==1)
        core=makeTcnFactory(DeReverbFastModel::tcn_final_96000_onnx,DeReverbFastModel::tcn_final_96000_onnxSize,96000,threads,tail);
    else throw std::runtime_error("Unknown model: expected Fresh Small or final TCN");
    return [core=std::move(core)] {return makeAlignedFastEnhancer(core());};
}
inline std::unique_ptr<EnhancementBackend> makeEmbeddedFastEnhancerModel(int mode,int threads=0,SilenceTail tail={})
{return makeEmbeddedFastEnhancerModelFactory(mode,threads,std::move(tail))();}
inline FastEnhancerFactory makeEmbeddedFastEnhancerFactory(std::function<int()> selection,int threads=0,SilenceTail tail={})
{
    std::array<FastEnhancerFactory,2> factories;
    for (int i=0;i<2;++i) factories[i]=makeEmbeddedFastEnhancerModelFactory(i,threads,tail);
    return [factories=std::move(factories),selection=std::move(selection)]
    {
        std::vector<std::unique_ptr<EnhancementBackend>> models;
        for (const auto& factory:factories) models.push_back(factory());
        return makeSelectableBackend(std::move(models),selection);
    };
}
inline std::unique_ptr<EnhancementBackend> makeEmbeddedFastEnhancer(std::function<int()> selection,int threads=0,SilenceTail tail={})
{return makeEmbeddedFastEnhancerFactory(std::move(selection),threads,std::move(tail))();}
}
