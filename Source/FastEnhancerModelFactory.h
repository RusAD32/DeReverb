#pragma once
#include "FastEnhancerBackend.h"
#include "NewTcnBackend.h"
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
#if defined(__APPLE__)
        core=makeNewTcnFactory(DeReverbFastModel::model_b_quality_onnx,
            DeReverbFastModel::model_b_quality_onnxSize,false,"Model B (Quality), 95k ORT INT8",512,384,threads,tail);
#else
        core=makeNewTcnFactory(DeReverbFastModel::model_b_quality_onnx,
            DeReverbFastModel::model_b_quality_onnxSize,true,"Model B (Quality), 95k OpenVINO INT8",512,384,threads,tail);
#endif
    else if (mode==1)
#if defined(__APPLE__)
        core=makeNewTcnFactory(DeReverbFastModel::model_a_fast_onnx,
            DeReverbFastModel::model_a_fast_onnxSize,false,"Model A (Fast), 130k pruned 1024-hop ORT INT8",1024,288,threads,tail);
#else
        core=makeNewTcnFactory(DeReverbFastModel::model_a_fast_onnx,
            DeReverbFastModel::model_a_fast_onnxSize,true,"Model A (Fast), 130k pruned 1024-hop OpenVINO INT8",1024,288,threads,tail);
#endif
    else throw std::runtime_error("Unknown model: expected Model B or Model A");
    return core;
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
