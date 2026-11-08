#include "TcnBackend.h"
#include "RealFFT.h"
#include <openvino/openvino.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace dereverb
{
namespace
{
constexpr int fftSize = 1024, hop = 512, bins = 513, blocks = 24, hidden = 312;
using Caches = std::array<std::vector<float>, blocks>;
#if defined(_WIN32)
// Release OpenVINO before FreeLibrary enters DllMain's loader lock. Its Core
// teardown may wait for worker threads, so it cannot be a DLL static destructor.
// The aliasing model pointer keeps Core alive until the last backend/factory
// releases the compiled model, with the model destroyed before Core.
struct TcnRuntime
{
    ov::Core core;
    ov::CompiledModel model;
};
#else
ov::Core& core() { static ov::Core instance; return instance; }
#endif
class TcnBackend final : public EnhancementBackend
{
public:
    TcnBackend (std::shared_ptr<ov::CompiledModel> shared, int step, SilenceTail tail, bool quantized)
        : network (std::move (shared)), request (network->create_infer_request()),
          description { "TCN refinement step " + std::to_string (step)
                        + (quantized ? " (OpenVINO partial INT8)" : " (OpenVINO FP32)"), 48000, hop, hop, 4*hop, 2*hop },
          silenceTail (std::move (tail)), fft (fftSize)
    {
        description.handlesSilenceInternally = true;
        if (network->inputs().size() != blocks+1 || network->outputs().size() != blocks+1)
            throw std::runtime_error ("TCN requires spectrum plus 24 caches");
        const ov::Shape spectrumShape {1,bins,1,2};
        if (network->input("spec_in").get_shape() != spectrumShape || network->output("spec_out").get_shape() != spectrumShape)
            throw std::runtime_error ("Unexpected TCN spectrum shape");
        for (int i=0; i<blocks; ++i)
        {
            inputNames[i] = "cache_in_" + std::to_string(i);
            outputNames[i] = "cache_out_" + std::to_string(i);
            const ov::Shape shape {1,hidden,static_cast<std::size_t>(2*(1 << (i%4)))};
            if (network->input(inputNames[i]).get_shape() != shape || network->output(outputNames[i]).get_shape() != shape)
                throw std::runtime_error ("Unexpected TCN cache shape");
            for (auto& cache : caches) cache[i].resize(shape[1]*shape[2]);
            for (int bank=0; bank<2; ++bank)
            {
                inputs[bank][i] = ov::Tensor(ov::element::f32,shape,caches[bank][i].data());
                outputs[bank][i] = ov::Tensor(ov::element::f32,shape,caches[1-bank][i].data());
            }
        }
        request.set_tensor("spec_in",ov::Tensor(ov::element::f32,spectrumShape,inputSpectrum.data()));
        request.set_tensor("spec_out",ov::Tensor(ov::element::f32,spectrumShape,outputSpectrum.data()));
        for(int i=0;i<blocks;++i){request.set_tensor(inputNames[i],inputs[0][i]);request.set_tensor(outputNames[i],outputs[0][i]);}
        for (int i=0; i<fftSize; ++i) window[i]=static_cast<float>(.5-.5*std::cos(2*std::numbers::pi*i/fftSize));
        for (int i=0; i<hop; ++i) normalization[i]=window[i]*window[i]+window[i+hop]*window[i+hop];
        reset();
    }
    const BackendInfo& info() const noexcept override { return description; }
    void reset() override
    {
        for (auto& bank : caches) for (auto& cache : bank) std::fill(cache.begin(),cache.end(),0.f);
        previous.fill(0);overlap.fill(0);started=primed=false;silentFrames=0;current=0;
    }
    bool copyStateFrom(const EnhancementBackend& source) override
    {
        const auto* other=dynamic_cast<const TcnBackend*>(&source);
        if (!other || description.name!=other->description.name) return false;
        for (int bank=0; bank<2; ++bank) for (int i=0; i<blocks; ++i)
            std::copy(other->caches[bank][i].begin(),other->caches[bank][i].end(),caches[bank][i].begin());
        current=other->current;previous=other->previous;overlap=other->overlap;
        started=other->started;primed=other->primed;silentFrames=other->silentFrames;
        return true;
    }
    void processHop(const float* input,float* output) override
    {
        if (!started)
        {
            std::copy_n(input,hop,previous.begin());std::fill_n(output,hop,0.f);started=true;return;
        }
        if (!primed)
        {
            // Same reflected centered prefix as torch.stft and deployed Fresh Small.
            for (int i=0; i<hop; ++i)
            {
                time[i]=(i==0 ? input[0] : previous[hop-i])*window[i];
                time[i+hop]=previous[i]*window[i+hop];
            }
            infer();
            for (int i=0; i<hop; ++i) overlap[i]=time[i+hop]*window[i+hop]/fftSize;
            primed=true;
        }
        for (int i=0; i<hop; ++i) {time[i]=previous[i]*window[i];time[i+hop]=input[i]*window[i+hop];}
        std::copy_n(input,hop,previous.begin());infer();
        for (int i=0; i<hop; ++i)
        {
            output[i]=(overlap[i]+time[i]*window[i]/fftSize)/normalization[i];
            overlap[i]=time[i+hop]*window[i+hop]/fftSize;
            if (!std::isfinite(output[i])) throw std::runtime_error("Nonfinite TCN output");
        }
    }
private:
    void infer()
    {
        const bool zero=std::all_of(time.begin(),time.end(),[](float x){return x==0;});
        silentFrames=zero ? silentFrames+1 : 0;
        const auto ms=silenceTail ? std::max(0,silenceTail()) : 0;
        const auto tailFrames=(static_cast<int64_t>(ms)*48000+1000*hop-1)/(1000*hop);
        if (zero && tailFrames>0 && silentFrames>tailFrames) {time.fill(0);return;}
        fft.forward(time.data(),spectrum.data());
        for (int i=0; i<bins; ++i) {inputSpectrum[2*i]=spectrum[i].r;inputSpectrum[2*i+1]=spectrum[i].i;}
        request.infer();
        for(int i=0;i<blocks;++i)std::copy(caches[1][i].begin(),caches[1][i].end(),caches[0][i].begin());
        for (int i=0; i<bins; ++i) {spectrum[i].r=outputSpectrum[2*i];spectrum[i].i=outputSpectrum[2*i+1];}
        fft.inverse(spectrum.data(),time.data());
    }
    std::shared_ptr<ov::CompiledModel> network;
    ov::InferRequest request;
    BackendInfo description;
    SilenceTail silenceTail;
    RealFFT fft;
    std::array<float,fftSize> window{},time{};
    std::array<float,hop> previous{},overlap{},normalization{};
    std::array<float,bins*2> inputSpectrum{},outputSpectrum{};
    std::array<RealFFT::Complex,bins> spectrum{};
    std::array<Caches,2> caches;
    std::array<std::array<ov::Tensor,blocks>,2> inputs,outputs;
    std::array<std::string,blocks> inputNames,outputNames;
    int current=0;int64_t silentFrames=0;bool started=false,primed=false;
};
}
FastEnhancerFactory makeTcnFactory(const void* model,std::size_t bytes,int step,int threads,SilenceTail tail,
                                  const void* weights,std::size_t weightBytes)
{
    if (threads==0) threads=defaultInferenceThreads();
    if (threads!=1 && threads!=2 && threads!=4) throw std::runtime_error("Invalid TCN inference thread count");
    const bool quantized=weights!=nullptr;
    if (quantized != (weightBytes>0)) throw std::runtime_error("TCN IR requires nonempty weights");
    ov::Tensor packedWeights;
    if (quantized)
    {
        packedWeights=ov::Tensor(ov::element::u8,ov::Shape{weightBytes});
        std::memcpy(packedWeights.data(),weights,weightBytes);
    }
#if defined(_WIN32)
    auto runtime=std::make_shared<TcnRuntime>();
    auto& inferenceCore=runtime->core;
    auto compiled=std::shared_ptr<ov::CompiledModel>(runtime,&runtime->model);
#else
    auto& inferenceCore=core();
    auto compiled=std::make_shared<ov::CompiledModel>();
#endif
    auto graph=inferenceCore.read_model(std::string(static_cast<const char*>(model),bytes),packedWeights);
    *compiled=inferenceCore.compile_model(graph,"CPU",
        ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),ov::num_streams(1),
        ov::inference_num_threads(threads),ov::hint::inference_precision(ov::element::f32),ov::hint::enable_cpu_pinning(false));
    return [compiled=std::move(compiled),step,tail=std::move(tail),quantized] {return std::make_unique<TcnBackend>(compiled,step,tail,quantized);};
}
}
