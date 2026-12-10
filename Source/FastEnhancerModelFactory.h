#pragma once
#include "FastEnhancerBackend.h"
#include "NewTcnBackend.h"
#include "SelectableBackend.h"
#include <DeReverbFastModel.h>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace dereverb
{
#if DEREVERB_LOCAL_MODEL_SET
inline constexpr int embeddedModelCount=3;
#else
inline constexpr int embeddedModelCount=2;
#endif

#if DEREVERB_LOCAL_MODEL_SET
struct EmbeddedModel
{
    const void* data;
    std::size_t bytes;
    const char* name;
    int hidden;
    SpectrumLayout layout;
};

inline EmbeddedModel embeddedModel(int index)
{
    using namespace DeReverbFastModel;
    switch(index)
    {
        case 0: return {mcrsn_wide_120000_onnx, mcrsn_wide_120000_onnxSize,
                        "Wide MCRSN 120k", 128, SpectrumLayout::lookaheadMel};
        case 1: return {tcn_paired_room_int8_onnx, tcn_paired_room_int8_onnxSize,
                        "Paired-room TCN", 384, SpectrumLayout::plainTcn};
        case 2: return {mcrsn_compact_110000_onnx, mcrsn_compact_110000_onnxSize,
                        "Compact MCRSN 110k", 48, SpectrumLayout::mel};
        default: throw std::runtime_error("Unknown embedded model");
    }
}
#endif

inline FastEnhancerFactory makeCpuModelFactory(int mode,int threads,SilenceTail tail)
{
#if defined(__APPLE__)
    constexpr bool openvino=false;
#else
    constexpr bool openvino=true;
#endif
#if DEREVERB_LOCAL_MODEL_SET
    const auto model=embeddedModel(mode);
    return makeNewTcnFactory(model.data,model.bytes,openvino,model.name,512,model.hidden,threads,tail,
                             GpuProvider::none,{},{},model.layout);
#else
    if(mode==0)
        return makeNewTcnFactory(DeReverbFastModel::tcn_118000_onnx,DeReverbFastModel::tcn_118000_onnxSize,
            openvino,"Model B (Quality), Level-matched TCN118k INT8",512,384,threads,tail,
            GpuProvider::none,{},{},SpectrumLayout::plainTcn);
    if(mode==1)
        return makeNewTcnFactory(DeReverbFastModel::mel_95000_onnx,DeReverbFastModel::mel_95000_onnxSize,
            openvino,"Model A (Fast), Mel95k FP32",512,48,threads,tail,
            GpuProvider::none,{},{},SpectrumLayout::mel);
    throw std::runtime_error("Unknown CPU model");
#endif
}

inline FastEnhancerFactory makeEmbeddedFastEnhancerModelFactory(int mode,int threads=0,SilenceTail tail={})
{
    return makeCpuModelFactory(mode,threads,tail);
}


inline std::unique_ptr<EnhancementBackend> makeEmbeddedFastEnhancerModel(int mode,int threads=0,SilenceTail tail={})
{
    return makeEmbeddedFastEnhancerModelFactory(mode,threads,std::move(tail))();
}

inline FastEnhancerFactory makeEmbeddedGpuTcnFactory(int mode,GpuProvider provider,int threads=0,SilenceTail tail={},
    TcnGpuOptions options={},bool folded=false)
{
    if(folded || provider==GpuProvider::tensorRT) throw std::runtime_error("No derived GPU graph for these checkpoints");
    if(const auto* graph=std::getenv("DEREVERB_GPU_GRAPHS")) options.cudaGraph=std::string(graph)=="1";
    if(const auto* blocking=std::getenv("DEREVERB_CUDA_BLOCKING_WAIT"))
        options.cudaBlockingWait = options.cudaBlockingWait && std::string_view(blocking) != "0";
#if DEREVERB_LOCAL_MODEL_SET
    const auto model=embeddedModel(mode);
    const auto label=std::string(model.name)+" ("+gpuProviderName(provider)+")";
#if defined(__linux__)
    if(provider==GpuProvider::cuda && options.cudaBlockingWait && options.residentState &&
       (model.layout==SpectrumLayout::mel || model.layout==SpectrumLayout::lookaheadMel) &&
       !std::getenv("DEREVERB_GPU_GRAPHS")) {
        auto graphOptions=options;
        graphOptions.cudaGraph=true;
        try {
            return makeNewTcnFactory(model.data,model.bytes,false,label.c_str(),512,model.hidden,threads,tail,
                                     provider,{model.data,model.bytes},graphOptions,model.layout);
        } catch(const std::exception&) {
            // Drivers without graph support can still run the eager CUDA path.
        }
    }
#endif
    return makeNewTcnFactory(model.data,model.bytes,false,label.c_str(),512,model.hidden,threads,tail,
                             provider,{model.data,model.bytes},std::move(options),model.layout);
#else
    if(mode!=0 && mode!=1) throw std::runtime_error("GPU toggle applies to Models A and B");
    const bool mel=mode==1;
    const auto layout=mel?SpectrumLayout::mel:SpectrumLayout::plainTcn;
    const auto* data=mel?DeReverbFastModel::mel_95000_onnx:DeReverbFastModel::tcn_118000_onnx;
    const auto bytes=static_cast<size_t>(mel?DeReverbFastModel::mel_95000_onnxSize:DeReverbFastModel::tcn_118000_onnxSize);
    const TcnStreamIdentity identity{data,bytes};
    const auto label=std::string(mel?"Mel95k FP32 (":"TCN118k INT8 (")+gpuProviderName(provider)+")";
    return makeNewTcnFactory(data,bytes,false,label.c_str(),512,mel?48:384,threads,tail,
        provider,identity,std::move(options),layout);
#endif
}

inline FastEnhancerFactory makeEmbeddedFastEnhancerFactory(std::function<int()> selection,int threads=0,
    SilenceTail tail={},std::shared_ptr<GpuController> gpu={})
{
#if DEREVERB_LOCAL_MODEL_SET
    // The processor rebuilds this factory whenever the selected model changes,
    // allowing each model to report its own delay to the DAW.
    const auto index=selection();
    return [factory=makeCpuModelFactory(index,threads,tail),index,gpu,threads,tail] {
        auto backend=factory();
        if(gpu && gpu->provider!=GpuProvider::none)
        {
            auto deviceFactory=[index,provider=gpu->provider,threads,tail] {
                return makeEmbeddedGpuTcnFactory(index,provider,threads,tail)();
            };
            backend=makeGpuSwitchingBackend(std::move(backend),std::move(deviceFactory),gpu);
        }
        return backend;
    };
#else
    std::array<FastEnhancerFactory,2> factories;
    for(int i=0;i<2;++i) factories[i]=makeCpuModelFactory(i,threads,tail);
    return [factories=std::move(factories),selection=std::move(selection),gpu,threads,tail] {
        std::vector<std::unique_ptr<EnhancementBackend>> models;
        for(int i=0;i<2;++i)
        {
            auto backend=factories[static_cast<size_t>(i)]();
            if(gpu && gpu->provider!=GpuProvider::none)
            {
                auto deviceFactory=[i,provider=gpu->provider,threads,tail] {
                    return makeEmbeddedGpuTcnFactory(i,provider,threads,tail)();
                };
                backend=makeGpuSwitchingBackend(std::move(backend),std::move(deviceFactory),gpu);
            }
            models.push_back(std::move(backend));
        }
        return makeSelectableBackend(std::move(models),selection);
    };
#endif
}

inline std::unique_ptr<EnhancementBackend> makeEmbeddedFastEnhancer(std::function<int()> selection,int threads=0,
    SilenceTail tail={},std::shared_ptr<GpuController> gpu={})
{
    return makeEmbeddedFastEnhancerFactory(std::move(selection),threads,std::move(tail),std::move(gpu))();
}
}
