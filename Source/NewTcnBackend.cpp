#include "NewTcnBackend.h"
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

namespace dereverb {
namespace {
constexpr int n=4096, externalHop=512, bins=n/2+1, slots=25, ringSize=8192;
struct Resources {
#if defined(_WIN32)
    Ort::Env env=makeOnnxEnvironment(ORT_LOGGING_LEVEL_WARNING,"DeReverbTcn");
    ov::Core core;
#else
    Resources()=default;
#endif
    Ort::Session ort{nullptr};
#if !defined(__APPLE__)
    ov::CompiledModel ovModel;
#endif
};
#if !defined(_WIN32)
Ort::Env& ortEnv() { static Ort::Env env=makeOnnxEnvironment(ORT_LOGGING_LEVEL_WARNING,"DeReverbTcn"); return env; }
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
        }
        reset();
    }
    const BackendInfo& info() const noexcept override {return description;}
    void reset() override {
        for(auto& b:cache)for(auto& s:b)std::fill(s.begin(),s.end(),0.f);
        inputRing.fill(0);sum.fill(0);weight.fill(0);received=0;nextFrame=0;nextOutput=0;bank=0;silentFrames=0;
    }
    bool copyStateFrom(const EnhancementBackend& source) override {
        auto* s=dynamic_cast<const Backend*>(&source);
        if(!s || name!=s->name) return false;
        for(int b=0;b<2;++b)for(int i=0;i<slots;++i)std::copy(s->cache[b][i].begin(),s->cache[b][i].end(),cache[b][i].begin());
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
        for(int i=0;i<n;++i) {
            auto source=center+i-n/2;
            if(source<0)source=-source;
            auto sample=inputRing[source%ringSize];
            zero=zero && sample==0;
            time[i]=sample*window[i];
        }
        silentFrames=zero?silentFrames+1:0;
        auto ms=silenceTail?std::max(0,silenceTail()):0;
        auto tailFrames=(static_cast<int64_t>(ms)*48000+1000*modelHop-1)/(1000*modelHop);
        if(zero && tailFrames>0 && silentFrames>tailFrames)return;
        fft.forward(time.data(),spectrum.data());
        for(int i=0;i<bins;++i){inputSpectrum[2*i]=spectrum[i].r;inputSpectrum[2*i+1]=spectrum[i].i;}
#if !defined(__APPLE__)
        if(openvino) {
            requests[bank].infer();
        } else
#endif
        resources->ort.Run(Ort::RunOptions{nullptr},inPointers.data(),ortInputs[bank].data(),slots+1,
                                  outPointers.data(),ortOutputs[bank].data(),slots+1);
        bank^=1;
        for(int i=0;i<bins;++i){spectrum[i].r=outputSpectrum[2*i];spectrum[i].i=outputSpectrum[2*i+1];}
        fft.inverse(spectrum.data(),time.data());
        for(int i=0;i<n;++i) {
            auto position=center+i-n/2;
            if(position<0)continue;
            auto index=position%ringSize;
            sum[index]+=time[i]*window[i]/n;weight[index]+=window[i]*window[i];
        }
    }
    std::shared_ptr<Resources> resources;bool openvino;int modelHop;std::string name;SilenceTail silenceTail;
    RealFFT fft;BackendInfo description;Ort::MemoryInfo memory;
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
};
}
FastEnhancerFactory makeNewTcnFactory(const void* data,std::size_t bytes,bool openvino,
                                      const char* label,int modelHop,int hidden,int threads,SilenceTail tail) {
    if(threads==0)threads=defaultInferenceThreads();
    if(threads!=1&&threads!=2&&threads!=4)throw std::runtime_error("Invalid TCN thread count");
    auto resources=std::make_shared<Resources>();
#if !defined(__APPLE__)
    if(openvino) {
#if defined(_WIN32)
        auto& core=resources->core;
#else
        auto& core=ovCore();
#endif
        auto graph=core.read_model(std::string(static_cast<const char*>(data),bytes),ov::Tensor{});
        resources->ovModel=core.compile_model(graph,"CPU",ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
            ov::num_streams(1),ov::inference_num_threads(threads),ov::hint::inference_precision(ov::element::f32),
            ov::hint::enable_cpu_pinning(false));
    } else
#endif
    {
        Ort::SessionOptions options;options.SetIntraOpNumThreads(threads);options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.AddConfigEntry("session.intra_op.allow_spinning","0");options.AddConfigEntry("session.inter_op.allow_spinning","0");
#if defined(_WIN32)
        resources->env.DisableTelemetryEvents();resources->ort=Ort::Session(resources->env,data,bytes,options);
#else
        resources->ort=Ort::Session(ortEnv(),data,bytes,options);
#endif
    }
    return [resources,openvino,modelHop,hidden,label=std::string(label),tail=std::move(tail)] {
        return std::make_unique<Backend>(resources,openvino,modelHop,hidden,label,tail);
    };
}
}
