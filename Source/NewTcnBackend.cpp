#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include "NewTcnBackend.h"
#include "CudaStateIo.h"
#include "TensorRtRuntime.h"
#include <cstdlib>
#include "GpuProfiling.h"
#include "OnnxRuntime.h"
#include "RealFFT.h"
#include <onnxruntime_cxx_api.h>
#if !defined(__APPLE__)
#include <openvino/openvino.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <vector>
#include <map>
#include <mutex>
#include <tuple>
#include <atomic>
#include <limits>
#include <filesystem>
#if defined(__APPLE__)
#include <sys/utsname.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#endif

#ifndef DEREVERB_CUDA_CONCURRENT_RUNS
#define DEREVERB_CUDA_CONCURRENT_RUNS 1
#endif

#ifndef DEREVERB_CUDA_MEMORY_MB
#define DEREVERB_CUDA_MEMORY_MB 256
#endif

namespace dereverb {
namespace {
constexpr int n=4096, externalHop=512, bins=n/2+1, slots=25, ringSize=8192;
struct Resources {
    std::mutex inferenceMutex;
    bool gpu=false;
    bool serializeGpu=true;
    bool resident=false;
    bool cudaGraph=false;
    const void* modelIdentity=nullptr;
    std::size_t modelBytes=0;
    const char* expectedProvider="";
    std::atomic<bool> gpuNodesAssigned{false},fullyTensorRt{false};
    static void ORT_API_CALL log(void* context,OrtLoggingLevel,const char*,const char*,const char*,const char* message) noexcept
    {
        auto* resource=static_cast<Resources*>(context);
        if(message && std::strstr(message,"All nodes placed on [TensorrtExecutionProvider]"))resource->fullyTensorRt.store(true);
        if(message && std::strstr(message,"placed on [") && std::strstr(message,resource->expectedProvider))
            resource->gpuNodesAssigned.store(true);
    }
    // Own the runtime lifetime together with its sessions on every platform.
    // CUDA must release its environment before process/driver exit handlers.
    Ort::Env env=makeOnnxEnvironment(ORT_LOGGING_LEVEL_WARNING,"DeReverbTcn");
    Resources() {env.DisableTelemetryEvents();}
    std::shared_ptr<CudaTransfers> transfers;
    std::shared_ptr<TensorRtRuntime> tensorRt;
#if defined(_WIN32)
    ov::Core core;
#endif
    Ort::Session ort{nullptr};
#if !defined(__APPLE__)
    ov::CompiledModel ovModel;
#endif
};
#if !defined(_WIN32)
#if !defined(__APPLE__)
ov::Core& ovCore() { static ov::Core core; return core; }
#endif
#endif
class Backend final : public EnhancementBackend {
public:
    Backend(std::shared_ptr<Resources> shared, bool useOv, int internalHop, int hidden,
            std::string label, SilenceTail tail)
      : resources(std::move(shared)), openvino(useOv), modelHop(internalHop), name(std::move(label)),
        silenceTail(std::move(tail)), fft(n),
        description{name,48000,externalHop,7*externalHop,4*externalHop,2*externalHop},
        memory(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault)) {
        description.handlesSilenceInternally=true;
        runOptions.SetRunLogSeverityLevel(ORT_LOGGING_LEVEL_WARNING);
        for(int i=0;i<n;++i) window[i]=.5f-.5f*std::cos(2*std::numbers::pi*i/n);
        for(int i=0;i<slots;++i) {
            auto shape=i<24 ? std::vector<int64_t>{1,hidden,2*(1<<(i%4))} : std::vector<int64_t>{1,342,2,4};
            auto count=std::size_t{1};for(auto d:shape)count*=static_cast<std::size_t>(d);
            cacheShapes[i]=shape;for(auto& b:cache) b[i].resize(count);
            inNames[i+1]="cache_"+std::to_string(i);outNames[i+1]="next_"+std::to_string(i);
        }
        inNames[0]="spectrum";outNames[0]="estimate";
#if !defined(__APPLE__)
        if(openvino) {
            for (auto& request : requests) request=resources->ovModel.create_infer_request();
            if(resources->ovModel.inputs().size()!=slots+1 || resources->ovModel.outputs().size()!=slots+1)
                throw std::runtime_error("Unexpected OpenVINO model state count");
            for(int i=0;i<slots;++i) {
                ov::Shape shape;for(auto d:cacheShapes[i])shape.push_back(static_cast<size_t>(d));
                if(resources->ovModel.input(inNames[i+1]).get_shape()!=shape || resources->ovModel.output(outNames[i+1]).get_shape()!=shape)
                    throw std::runtime_error("OpenVINO TCN cache shape mismatch");
                for(int b=0;b<2;++b) {
                    ovInputs[b][i]=ov::Tensor(ov::element::f32,shape,cache[b][i].data());
                    ovOutputs[b][i]=ov::Tensor(ov::element::f32,shape,cache[1-b][i].data());
                }
            }
            if(resources->ovModel.input("spectrum").get_shape()!=ov::Shape{1,bins,1,2})
                throw std::runtime_error("OpenVINO TCN spectrum shape mismatch");
            // Bind each ping-pong state bank once, outside the audio/inference loop.
            for (int b=0;b<2;++b) {
                requests[b].set_tensor("spectrum",ov::Tensor(ov::element::f32,{1,bins,1,2},inputSpectrum.data()));
                requests[b].set_tensor("estimate",ov::Tensor(ov::element::f32,{1,bins,1,2},outputSpectrum.data()));
                for (int i=0;i<slots;++i) {
                    requests[b].set_tensor(inNames[i+1],ovInputs[b][i]);
                    requests[b].set_tensor(outNames[i+1],ovOutputs[b][i]);
                }
            }
        } else
#endif
        {
            auto& session=resources->ort;
            if(session.GetInputCount()!=slots+1 || session.GetOutputCount()!=slots+1)
                throw std::runtime_error("Unexpected ORT model state count");
            for(int i=0;i<slots+1;++i) {
                Ort::AllocatorWithDefaultOptions allocator;
                if(std::string(session.GetInputNameAllocated(i,allocator).get())!=inNames[i] ||
                   std::string(session.GetOutputNameAllocated(i,allocator).get())!=outNames[i])
                    throw std::runtime_error("ORT TCN tensor order mismatch");
                auto expected=i==0 ? std::vector<int64_t>{1,bins,1,2} : cacheShapes[i-1];
                if(session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape()!=expected ||
                   session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape()!=expected)
                    throw std::runtime_error("ORT TCN tensor shape mismatch");
            }
            for(int b=0;b<2;++b) {
                ortInputs[b].reserve(slots+1);ortOutputs[b].reserve(slots+1);
                for(int i=0;i<slots+1;++i) {
                    auto shape=i==0 ? std::vector<int64_t>{1,bins,1,2} : cacheShapes[i-1];
                    auto count=i==0 ? static_cast<size_t>(bins*2) : cache[b][i-1].size();
                    auto* in=i==0 ? inputSpectrum.data() : cache[b][i-1].data();
                    auto* out=i==0 ? outputSpectrum.data() : cache[1-b][i-1].data();
                    ortInputs[b].push_back(Ort::Value::CreateTensor<float>(memory,in,count,shape.data(),shape.size()));
                    ortOutputs[b].push_back(Ort::Value::CreateTensor<float>(memory,out,count,shape.data(),shape.size()));
                }
            }
            for(auto& s:inNames) inPointers.push_back(s.c_str());
            for(auto& s:outNames) outPointers.push_back(s.c_str());
            if(resources->resident){
                std::vector<std::vector<int64_t>> shapes{{1,bins,1,2}};
                shapes.insert(shapes.end(),cacheShapes.begin(),cacheShapes.end());
                cudaIo=std::make_unique<CudaStateIo>(session,resources->transfers,shapes,
                    std::vector<std::string>(inNames.begin(),inNames.end()),std::vector<std::string>(outNames.begin(),outNames.end()),resources->cudaGraph);
            }
        }
        reset();
    }
    const BackendInfo& info() const noexcept override {return description;}
    void reset() override {
        for(auto& b:cache)for(auto& s:b)std::fill(s.begin(),s.end(),0.f);
        if(cudaIo)cudaIo->reset();
        inputRing.fill(0);sum.fill(0);weight.fill(0);received=0;nextFrame=0;nextOutput=0;bank=0;silentFrames=0;
    }
    bool copyStateFrom(const EnhancementBackend& source) override {
        auto* s=dynamic_cast<const Backend*>(&source);
        if(!s || modelHop!=s->modelHop || cache[0][0].size()!=s->cache[0][0].size()
           || resources->modelIdentity!=s->resources->modelIdentity || resources->modelBytes!=s->resources->modelBytes) return false;
        for(int b=0;b<2;++b)for(int i=0;i<slots;++i){
            const auto* from=s->cudaIo?s->cudaIo->state(b,i):s->cache[b][i].data();
            std::copy_n(from,cache[b][i].size(),cache[b][i].data());
            if(cudaIo)std::copy_n(from,cache[b][i].size(),cudaIo->mutableState(b,i));
        }
        inputRing=s->inputRing;sum=s->sum;weight=s->weight;received=s->received;nextFrame=s->nextFrame;
        nextOutput=s->nextOutput;bank=s->bank;silentFrames=s->silentFrames;return true;
    }
    void processHop(const float* input,float* output) override {
        for(int j=0;j<externalHop;++j)inputRing[(received+j)%ringSize]=input[j];
        received+=externalHop;
        while(nextFrame+n/2<=received) { runFrame(nextFrame);nextFrame+=modelHop; }
        if(received<n) {std::fill_n(output,externalHop,0.f);return;}
        for(int j=0;j<externalHop;++j) {
            auto pos=nextOutput+j;auto index=pos%ringSize;
            output[j]=weight[index]>1e-12f ? sum[index]/weight[index] : 0.f;
            if(!std::isfinite(output[j]))throw std::runtime_error("Nonfinite TCN output");
            sum[index]=weight[index]=0;
        }
        nextOutput+=externalHop;
    }
private:
    void runFrame(int64_t center) {
        bool zero=true;
        { DEREVERB_PROFILE_SCOPE(window);
        for(int i=0;i<n;++i) {
            auto source=center+i-n/2;
            if(source<0)source=-source;
            auto sample=inputRing[source%ringSize];
            zero=zero && sample==0;
            time[i]=sample*window[i];
        }
        }
        silentFrames=zero?silentFrames+1:0;
        auto ms=silenceTail?std::max(0,silenceTail()):0;
        auto tailFrames=(static_cast<int64_t>(ms)*48000+1000*modelHop-1)/(1000*modelHop);
        if(zero && tailFrames>0 && silentFrames>tailFrames)return;
        {DEREVERB_PROFILE_SCOPE(fftForward);fft.forward(time.data(),spectrum.data());}
        {DEREVERB_PROFILE_SCOPE(pack);
        for(int i=0;i<bins;++i){inputSpectrum[2*i]=spectrum[i].r;inputSpectrum[2*i+1]=spectrum[i].i;}}
#if !defined(__APPLE__)
        if(openvino) {
            requests[bank].infer();
        } else
#endif
        {
            // CUDA uses independent per-thread execution contexts. Serializing
            // it here caused multi-instance deadline misses. DirectML requires
            // serialization; other providers retain the conservative guard.
            std::unique_lock lock(resources->inferenceMutex,std::defer_lock);
            {DEREVERB_PROFILE_SCOPE(mutexWait);if(resources->gpu && resources->serializeGpu)lock.lock();}
            DEREVERB_PROFILE_SCOPE(ortRun);
            if(cudaIo)cudaIo->run(bank,inputSpectrum.data(),outputSpectrum.data());
            else resources->ort.Run(runOptions,inPointers.data(),ortInputs[bank].data(),slots+1,
                                   outPointers.data(),ortOutputs[bank].data(),slots+1);
        }
        bank^=1;
        {DEREVERB_PROFILE_SCOPE(unpack);
        for(int i=0;i<bins;++i){spectrum[i].r=outputSpectrum[2*i];spectrum[i].i=outputSpectrum[2*i+1];}}
        {DEREVERB_PROFILE_SCOPE(fftInverse);fft.inverse(spectrum.data(),time.data());}
        DEREVERB_PROFILE_SCOPE(overlapAdd);
        for(int i=0;i<n;++i) {
            auto position=center+i-n/2;
            if(position<0)continue;
            auto index=position%ringSize;
            sum[index]+=time[i]*window[i]/n;weight[index]+=window[i]*window[i];
        }
    }
    std::shared_ptr<Resources> resources;bool openvino;int modelHop;std::string name;SilenceTail silenceTail;
    RealFFT fft;BackendInfo description;Ort::MemoryInfo memory;
    Ort::RunOptions runOptions;
#if !defined(__APPLE__)
    std::array<ov::InferRequest,2> requests;
#endif
    std::array<float,n> window{},time{};std::array<RealFFT::Complex,bins> spectrum{};
    std::array<float,bins*2> inputSpectrum{},outputSpectrum{};
    std::array<float,ringSize> inputRing{},sum{},weight{};
    std::array<std::array<std::vector<float>,slots>,2> cache;
    std::array<std::vector<int64_t>,slots> cacheShapes;
#if !defined(__APPLE__)
    std::array<std::array<ov::Tensor,slots>,2> ovInputs,ovOutputs;
#endif
    std::array<std::vector<Ort::Value>,2> ortInputs,ortOutputs;
    std::array<std::string,slots+1> inNames,outNames;
    std::vector<const char*> inPointers,outPointers;
    int64_t received=0,nextFrame=0,nextOutput=0,silentFrames=0;int bank=0;
    std::unique_ptr<CudaStateIo> cudaIo;
};
}
FastEnhancerFactory makeNewTcnFactory(const void* data,std::size_t bytes,bool openvino,
                                      const char* label,int modelHop,int hidden,int threads,SilenceTail tail,GpuProvider gpu,TcnStreamIdentity identity,TcnGpuOptions gpuOptions) {
    if(threads==0)threads=defaultInferenceThreads();
    if(threads!=1&&threads!=2&&threads!=4)throw std::runtime_error("Invalid TCN thread count");
    if(gpu!=GpuProvider::none)openvino=gpu==GpuProvider::openVino;
    // Embedded model identity + configuration. Weak entries release VRAM when
    // the last instance is destroyed. Stream buffers never enter this cache.
    using Key=std::tuple<const void*,std::size_t,const void*,std::size_t,int,int,bool,bool,std::string,std::string>;
    static std::mutex cacheMutex;
    static std::map<Key,std::weak_ptr<Resources>> cache;
    std::unique_lock cacheLock(cacheMutex,std::defer_lock);
    std::shared_ptr<Resources> resources;
    if(!identity.data)identity={data,bytes};
    const Key key{data,bytes,identity.data,identity.bytes,threads,static_cast<int>(gpu),gpuOptions.residentState,gpuOptions.cudaGraph,gpuOptions.engineCachePath,gpuOptions.cachePrefix};
    const bool shareSession=gpu!=GpuProvider::none && (gpu!=GpuProvider::coreML || gpuOptions.shareCoreMLSession);
    if(shareSession) {
        cacheLock.lock();
        for(auto i=cache.begin();i!=cache.end();)if(i->second.expired())i=cache.erase(i);else ++i;
        resources=cache[key].lock();
    } else if(gpu==GpuProvider::coreML) {
        // Private prediction models still reuse one converted asset path.
        // Serialize setup so simultaneous instance activation cannot read a
        // partially written CoreML package. Steady-state Run takes no such lock.
        cacheLock.lock();
    }
    if(!resources) {
    resources=std::make_shared<Resources>();resources->gpu=gpu!=GpuProvider::none;
    resources->cudaGraph=(gpu==GpuProvider::cuda || gpu==GpuProvider::tensorRT) && gpuOptions.cudaGraph;
    // CoreML protects each native model's Predict/output-copy operation inside
    // ORT. A second whole-Run lock prevents independent partitions from pipelining.
    resources->serializeGpu=gpu==GpuProvider::coreML?false:
        gpu!=GpuProvider::cuda || !DEREVERB_CUDA_CONCURRENT_RUNS || resources->cudaGraph;
    if(resources->cudaGraph && !gpuOptions.residentState)throw std::runtime_error("CUDA Graphs require resident device I/O");
    resources->modelIdentity=identity.data;resources->modelBytes=identity.bytes;
    resources->resident=gpuOptions.residentState && (gpu==GpuProvider::cuda || gpu==GpuProvider::tensorRT);
    if(gpu==GpuProvider::tensorRT && !resources->resident)
        throw std::runtime_error("TensorRT requires resident device I/O");
    if(resources->resident)resources->transfers=std::make_shared<CudaTransfers>(gpu==GpuProvider::tensorRT);
#if !defined(__APPLE__)
    if(openvino) {
#if defined(_WIN32)
        auto& core=resources->core;
#else
        auto& core=ovCore();
#endif
        auto graph=core.read_model(std::string(static_cast<const char*>(data),bytes),ov::Tensor{});
        if(gpu==GpuProvider::openVino)
            resources->ovModel=core.compile_model(graph,"GPU",ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
                ov::num_streams(1),ov::hint::inference_precision(ov::element::f32));
        else resources->ovModel=core.compile_model(graph,"CPU",ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
            ov::num_streams(1),ov::inference_num_threads(threads),ov::hint::inference_precision(ov::element::f32),
            ov::hint::enable_cpu_pinning(false));
    } else
#endif
    {
        Ort::SessionOptions options;options.SetIntraOpNumThreads(threads);options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.AddConfigEntry("session.intra_op.allow_spinning","0");options.AddConfigEntry("session.inter_op.allow_spinning","0");
        if(gpu!=GpuProvider::none) {
            // Observe graph placement without GPU profiling/CUPTI or temporary
            // files. Unsupported all-CPU partitioning is rejected after warmup.
            resources->expectedProvider=gpu==GpuProvider::cuda?"CUDAExecutionProvider":
                gpu==GpuProvider::directML?"DmlExecutionProvider":gpu==GpuProvider::migraphX?
                "MIGraphXExecutionProvider":gpu==GpuProvider::tensorRT?"TensorrtExecutionProvider":"CoreMLExecutionProvider";
            options.SetLogSeverityLevel(0);
            Ort::ThrowOnError(Ort::GetApi().SetSessionLogVerbosityLevel(options,1));
            Ort::ThrowOnError(Ort::GetApi().SetUserLoggingFunction(options,&Resources::log,resources.get()));
            if(gpu==GpuProvider::tensorRT){
                resources->tensorRt=std::make_shared<TensorRtRuntime>();
                Ort::TensorRTProviderOptions trt;
                std::unordered_map<std::string,std::string> settings{{"device_id","0"},{"trt_fp16_enable","0"},
                    {"trt_int8_enable","0"},{"trt_max_workspace_size","268435456"},{"trt_builder_optimization_level","3"},
                    {"trt_cuda_graph_enable","0"}};
                if(!gpuOptions.engineCachePath.empty()){
                    const auto policy=std::getenv("NVIDIA_TF32_OVERRIDE");
                    const auto scope="ort-"+std::string(OrtGetApiBase()->GetVersionString())+"-trt-"+resources->tensorRt->version+
                        "-"+resources->transfers->cacheKey()+(policy && std::string(policy)=="0"?"-tf32-off":"-tf32-default");
                    const auto path=std::filesystem::u8path(gpuOptions.engineCachePath)/scope;
                    std::filesystem::create_directories(path);
                    settings["trt_engine_cache_enable"]="1";settings["trt_engine_cache_path"]=path.string();
                    settings["trt_timing_cache_enable"]="1";settings["trt_timing_cache_path"]=path.string();
                    settings["trt_engine_cache_prefix"]=gpuOptions.cachePrefix;
                }
                trt.Update(settings);
                if(resources->transfers && resources->transfers->nativeStream())trt.UpdateWithValue("user_compute_stream",resources->transfers->nativeStream());
                options.AppendExecutionProvider_TensorRT_V2(*trt);
            }
            if(gpu==GpuProvider::cuda || gpu==GpuProvider::tensorRT) {
                Ort::CUDAProviderOptions cuda;
                cuda.Update({{"device_id","0"},{"gpu_mem_limit",std::to_string(
                    static_cast<size_t>(DEREVERB_CUDA_MEMORY_MB)*1024*1024)},
                    {"arena_extend_strategy","kSameAsRequested"},{"cudnn_conv_algo_search","HEURISTIC"},
                    {"cudnn_conv_use_max_workspace","0"},{"do_copy_in_default_stream","1"},{"use_tf32","0"},
                    {"enable_cuda_graph",resources->cudaGraph && gpu==GpuProvider::cuda?"1":"0"}});
                if(resources->transfers && resources->transfers->nativeStream())cuda.UpdateWithValue("user_compute_stream",resources->transfers->nativeStream());
                options.AppendExecutionProvider_CUDA_V2(*cuda);
            } else if(gpu==GpuProvider::coreML) {
                std::unordered_map<std::string,std::string> settings{{"MLComputeUnits","CPUAndGPU"},
                    {"ModelFormat","MLProgram"},{"RequireStaticInputShapes","1"},{"AllowLowPrecisionAccumulationOnGPU","0"}};
#if defined(__APPLE__)
                if(!gpuOptions.engineCachePath.empty() && !gpuOptions.cachePrefix.empty()){
                    utsname system{};
                    if(uname(&system)!=0)throw std::runtime_error("Cannot identify CoreML cache platform");
                    const auto scope="ort-"+std::string(OrtGetApiBase()->GetVersionString())+"-coreml-"+
                        system.machine+"-"+system.release+"-cpuandgpu-f32acc";
                    const auto path=std::filesystem::u8path(gpuOptions.engineCachePath)/scope/gpuOptions.cachePrefix;
                    std::filesystem::create_directories(path);
                    settings["ModelCacheDirectory"]=path.string();
                }
#endif
                options.AppendExecutionProvider("CoreML",settings);
            } else if(gpu==GpuProvider::migraphX) {
                OrtMIGraphXProviderOptions migraph{};migraph.device_id=0;
                migraph.migraphx_mem_limit=std::numeric_limits<size_t>::max();
                options.AppendExecutionProvider_MIGraphX(migraph);
            } else if(gpu==GpuProvider::directML) {
#if defined(_WIN32)
                options.DisableMemPattern();options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
                HMODULE runtime=nullptr;
                GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                    reinterpret_cast<LPCWSTR>(OrtGetApiBase()->GetApi),&runtime);
                using Append=OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*,int);
                auto append=reinterpret_cast<Append>(GetProcAddress(runtime,"OrtSessionOptionsAppendExecutionProvider_DML"));
                if(!append)throw std::runtime_error("ONNX Runtime does not export the DirectML provider");
                Ort::ThrowOnError(append(options,0));
#else
                throw std::runtime_error("DirectML requires Windows");
#endif
            }
        }
        resources->ort=Ort::Session(resources->env,data,bytes,options);
        if(gpu==GpuProvider::tensorRT && resources->cudaGraph && !resources->fullyTensorRt.load())
            throw std::runtime_error("Manual graph replay requires all compute nodes to be fused into TensorRT");
    }
    if(gpu!=GpuProvider::none && gpu!=GpuProvider::openVino) {
        // Exercise device execution before publishing this shared session.
        auto probe=std::make_unique<Backend>(resources,false,modelHop,hidden,label,SilenceTail{});
        std::array<float,externalHop> input{},output{};input.fill(.001f);
        for(int i=0;i<12;++i)probe->processHop(input.data(),output.data());
        if(!resources->gpuNodesAssigned.load())throw std::runtime_error("No model nodes were assigned to the GPU provider");
    }
    if(shareSession)cache[key]=resources;
    }
    return [resources,openvino,modelHop,hidden,label=std::string(label),tail=std::move(tail)] {
        return std::make_unique<Backend>(resources,openvino,modelHop,hidden,label,tail);
    };
}
}
