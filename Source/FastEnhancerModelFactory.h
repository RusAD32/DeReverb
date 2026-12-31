#pragma once
#include "CpuRuntime.h"
#include "RoomLearning.h"
#include "FastEnhancerBackend.h"
#include <mcrnet/Inference.h>
#include <mcrnet/MCRNetHistory.h>
#include "SelectableBackend.h"
#include <DeReverbFastModel.h>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace dereverb
{
#if DEREVERB_LOCAL_MODEL_SET
inline constexpr int embeddedModelCount=4;
#else
inline constexpr int embeddedModelCount=2;
#endif

#if DEREVERB_LOCAL_MODEL_SET
static_assert (LargeHistory::preview == 94, "Maximum needs the 94-hop MCRNet streaming engine");
inline RoomWeights embeddedRoomWeights()
{
    using namespace DeReverbFastModel;
    return { { room_broad_bin, room_broad_binSize }, { room_delay_bin, room_delay_binSize },
             { room_adaptive_bin, room_adaptive_binSize },
             { room_delay_quality_a_bin, room_delay_quality_a_binSize },
             { room_delay_quality_b_bin, room_delay_quality_b_binSize } };
}

inline mcrnet::Model embeddedModel(int index)
{
    using namespace DeReverbFastModel;
    switch(index)
    {
        case 0: return { RoomModel::wide, { mcrsn_wide_127500_onnx, mcrsn_wide_127500_onnxSize },
                         "Wide MCRNet RIR 127.5k" };
        case 1: return { RoomModel::alternate, { mcrsn_wide_alt_122500_onnx, mcrsn_wide_alt_122500_onnxSize },
                         "Wide MCRNet RIR 144/256 122.5k" };
        case 2: return { RoomModel::fast, { mcrsn_compact_140000_onnx, mcrsn_compact_140000_onnxSize },
                         "Compact MCRNet RIR 140k" };
        case 3: return { RoomModel::large, { mcrsn_large_rir_77500_onnx, mcrsn_large_rir_77500_onnxSize },
                         "Large MCRNet RIR 77.5k" };
        default: throw std::runtime_error("Unknown embedded model");
    }
}
#endif

inline FastEnhancerFactory makeCpuModelFactory(int mode,int threads,SilenceTail tail,
                                                CpuRuntime runtime=defaultCpuRuntime)
{
#if DEREVERB_LOCAL_MODEL_SET
    return mcrnet::makeFactory (embeddedModel (mode), runtime, threads, std::move (tail));
#else
    const bool openvino=supportedRuntime(runtime)==CpuRuntime::openVino;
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
#if DEREVERB_LOCAL_MODEL_SET
    return mcrnet::makeDeviceFactory (embeddedModel (mode), provider, threads, std::move (tail), std::move (options));
#else
    if(const auto* graph=std::getenv("DEREVERB_GPU_GRAPHS")) options.cudaGraph=std::string(graph)=="1";
    if(const auto* blocking=std::getenv("DEREVERB_CUDA_BLOCKING_WAIT"))
        options.cudaBlockingWait = options.cudaBlockingWait && std::string_view(blocking) != "0";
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

// The user thread budget applies only to CPU inference (including fallback).
// Keep GPU sessions on their original host-thread setting.
inline FastEnhancerFactory makeEmbeddedFastEnhancerFactory(std::function<int()> selection,int threads=0,
    SilenceTail tail={},std::shared_ptr<GpuController> gpu={},CpuRuntime runtime=defaultCpuRuntime,
    std::shared_ptr<CpuSharing> sharing={})
{
#if DEREVERB_LOCAL_MODEL_SET
    return mcrnet::makeFactory (embeddedModel (selection()), runtime, threads, std::move (tail), std::move (gpu),
                                std::move (sharing));
#else
    std::array<FastEnhancerFactory,2> factories;
    for(int i=0;i<2;++i) factories[i]=makeCpuModelFactory(i,threads,tail,runtime);
    return [factories=std::move(factories),selection=std::move(selection),gpu,tail] {
        std::vector<std::unique_ptr<EnhancementBackend>> models;
        for(int i=0;i<2;++i)
        {
            auto backend=factories[static_cast<size_t>(i)]();
            if(gpu && gpu->provider!=GpuProvider::none)
            {
                auto deviceFactory=[i,provider=gpu->provider,tail] {
                    return makeEmbeddedGpuTcnFactory(i,provider,0,tail)();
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
