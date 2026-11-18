#pragma once
#include "FastEnhancerBackend.h"
#include "NewTcnBackend.h"
#include "SelectableBackend.h"
#include <DeReverbFastModel.h>
#include <array>
#include <cstdlib>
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
inline FastEnhancerFactory makeEmbeddedGpuTcnFactory(int mode,GpuProvider provider,int threads=0,SilenceTail tail={},
    TcnGpuOptions options={},bool folded=false)
{
    const bool a=mode==1;
    if(const auto* graph=std::getenv("DEREVERB_GPU_GRAPHS"))options.cudaGraph=std::string(graph)=="1";
    if(options.engineCachePath.empty())if(const auto* path=std::getenv("DEREVERB_GPU_CACHE"))options.engineCachePath=path;
    if(options.engineCachePath.empty())if(const auto* path=std::getenv("DEREVERB_TRT_CACHE"))options.engineCachePath=path;
    const auto* canonical=a?DeReverbFastModel::model_a_fast_onnx:DeReverbFastModel::model_b_quality_onnx;
    const auto canonicalBytes=static_cast<size_t>(a?DeReverbFastModel::model_a_fast_onnxSize:DeReverbFastModel::model_b_quality_onnxSize);
    const void* data=canonical;auto bytes=canonicalBytes;
#if DEREVERB_CUDA_FOLDED_MODELS
    if(folded && provider==GpuProvider::cuda){
        data=a?DeReverbFastModel::model_a_gpu_onnx:DeReverbFastModel::model_b_gpu_onnx;
        bytes=static_cast<size_t>(a?DeReverbFastModel::model_a_gpu_onnxSize:DeReverbFastModel::model_b_gpu_onnxSize);
    }
#else
    if(folded)throw std::runtime_error("Experimental folded CUDA models are not embedded");
#endif
#if DEREVERB_TENSORRT
    if(provider==GpuProvider::tensorRT){
        data=a?DeReverbFastModel::model_a_trt_onnx:DeReverbFastModel::model_b_trt_onnx;
        bytes=static_cast<size_t>(a?DeReverbFastModel::model_a_trt_onnxSize:DeReverbFastModel::model_b_trt_onnxSize);
        options.cachePrefix=a?DEREVERB_TRT_A_SHA:DEREVERB_TRT_B_SHA;
    }
#endif
#if DEREVERB_COREML_MODELS
    if(provider==GpuProvider::coreML && options.preparedCoreML){
        data=a?DeReverbFastModel::model_a_coreml_onnx:DeReverbFastModel::model_b_coreml_onnx;
        bytes=static_cast<size_t>(a?DeReverbFastModel::model_a_coreml_onnxSize:DeReverbFastModel::model_b_coreml_onnxSize);
        options.cachePrefix=a?DEREVERB_COREML_A_SHA:DEREVERB_COREML_B_SHA;
    }
#endif
    const auto label=std::string(a?"Model A GPU (":"Model B GPU (")+gpuProviderName(provider)+(options.cudaGraph?" graph)":provider==GpuProvider::coreML && data!=canonical?" prepared)":")");
    return makeNewTcnFactory(data,bytes,false,label.c_str(),a?1024:512,a?288:384,threads,tail,
        provider,{canonical,canonicalBytes},std::move(options));
}
inline FastEnhancerFactory makeEmbeddedFastEnhancerFactory(std::function<int()> selection,int threads=0,SilenceTail tail={}, std::shared_ptr<GpuController> gpu={})
{
    std::array<FastEnhancerFactory,2> factories;
    for (int i=0;i<2;++i) factories[i]=makeEmbeddedFastEnhancerModelFactory(i,threads,tail);
    return [factories=std::move(factories),selection=std::move(selection),gpu,threads,tail]
    {
        std::vector<std::unique_ptr<EnhancementBackend>> models;
        for (int i=0;i<2;++i)
        {
            auto backend=factories[static_cast<size_t>(i)]();
            if(gpu && gpu->provider!=GpuProvider::none)
            {
                // Called only by the loader after explicit user activation.
                auto deviceFactory=[i,provider=gpu->provider,cache=gpu->cacheDirectory,threads,tail]
                {
                    TcnGpuOptions options;options.engineCachePath=cache;options.cudaGraph=provider==GpuProvider::tensorRT;
                    try{return makeEmbeddedGpuTcnFactory(i,provider,threads,tail,options)();}
                    catch(const std::exception&){
                        if(provider==GpuProvider::coreML){options.preparedCoreML=false;
                            return makeEmbeddedGpuTcnFactory(i,provider,threads,tail,options)();}
                        if(provider!=GpuProvider::tensorRT)throw;
                        options.cudaGraph=false;
                        try{return makeEmbeddedGpuTcnFactory(i,GpuProvider::tensorRT,threads,tail,options)();}
                        catch(const std::exception&){return makeEmbeddedGpuTcnFactory(i,GpuProvider::cuda,threads,tail,options)();}}

                };
                backend=makeGpuSwitchingBackend(std::move(backend),std::move(deviceFactory),gpu);
            }
            models.push_back(std::move(backend));
        }
        return makeSelectableBackend(std::move(models),selection);
    };
}
inline std::unique_ptr<EnhancementBackend> makeEmbeddedFastEnhancer(std::function<int()> selection,int threads=0,SilenceTail tail={}, std::shared_ptr<GpuController> gpu={})
{return makeEmbeddedFastEnhancerFactory(std::move(selection),threads,std::move(tail),std::move(gpu))();}
}
