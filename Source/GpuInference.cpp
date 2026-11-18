#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include "GpuInference.h"
#include "GpuProfiling.h"
#include "OnnxRuntime.h"
#include <algorithm>
#include <stdexcept>
#if DEREVERB_FASTENHANCER_PROTOTYPE && !defined(__APPLE__)
#include <openvino/openvino.hpp>
#endif
#if defined(_WIN32)
#include <windows.h>
#include <dxgi1_2.h>
#else
#include <dlfcn.h>
#endif

namespace dereverb
{
namespace
{
#if !defined(__APPLE__)
bool hasCudaDevice()
{
#if defined(_WIN32)
    auto library=LoadLibraryW(L"nvcuda.dll");
    if(!library)return false;
    auto init=reinterpret_cast<int(WINAPI*)(unsigned)>(GetProcAddress(library,"cuInit"));
    auto count=reinterpret_cast<int(WINAPI*)(int*)>(GetProcAddress(library,"cuDeviceGetCount"));
#else
    auto library=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
    if(!library)return false;
    auto init=reinterpret_cast<int(*)(unsigned)>(dlsym(library,"cuInit"));
    auto count=reinterpret_cast<int(*)(int*)>(dlsym(library,"cuDeviceGetCount"));
#endif
    int devices=0;
    // Driver enumeration only; no CUDA context, allocation or kernels.
    const bool found=init && count && init(0)==0 && count(&devices)==0 && devices>0;
#if defined(_WIN32)
    FreeLibrary(library);
#else
    dlclose(library);
#endif
    return found;
}
#endif
#if defined(_WIN32)
bool hasDirectMLDevice()
{
    IDXGIFactory1* factory=nullptr;
    if(FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1),reinterpret_cast<void**>(&factory))))return false;
    bool found=false;
    for(UINT index=0;!found;++index)
    {
        IDXGIAdapter1* adapter=nullptr;
        if(factory->EnumAdapters1(index,&adapter)!=S_OK)break;
        DXGI_ADAPTER_DESC1 description{};
        if(SUCCEEDED(adapter->GetDesc1(&description)))found=(description.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)==0;
        adapter->Release();
    }
    factory->Release();return found;
}
#endif
}
GpuProvider availableGpuProvider() noexcept
{
    try
    {
        // Also initializes ORT's API in delay-loaded Windows builds.
        auto env=makeOnnxEnvironment(ORT_LOGGING_LEVEL_ERROR,"DeReverbGpuDiscovery");
        env.DisableTelemetryEvents();
        const auto providers=Ort::GetAvailableProviders();
        auto has=[&](const char* name){return std::find(providers.begin(),providers.end(),name)!=providers.end();};
#if !defined(__APPLE__)
        if(has("CUDAExecutionProvider") && hasCudaDevice()){
#if DEREVERB_TENSORRT
            if(has("TensorrtExecutionProvider"))return GpuProvider::tensorRT;
#endif
            return GpuProvider::cuda;
        }
#endif
#if defined(_WIN32)
        if(has("DmlExecutionProvider") && hasDirectMLDevice())return GpuProvider::directML;
#elif defined(__APPLE__)
        if(has("CoreMLExecutionProvider"))return GpuProvider::coreML;
#endif
#if defined(__linux__)
        if(has("MIGraphXExecutionProvider"))
        {
            auto library=dlopen("libamdhip64.so",RTLD_NOW|RTLD_LOCAL);
            if(library)
            {
                auto count=reinterpret_cast<int(*)(int*)>(dlsym(library,"hipGetDeviceCount"));
                int devices=0;const bool found=count && count(&devices)==0 && devices>0;
                dlclose(library);if(found)return GpuProvider::migraphX;
            }
        }
#endif
#if DEREVERB_FASTENHANCER_PROTOTYPE && !defined(__APPLE__)
        ov::Core core;
        for(const auto& device:core.get_available_devices())
            if(device=="GPU" || device.rfind("GPU.",0)==0)return GpuProvider::openVino;
#endif
    }
    catch(...) {}
    return GpuProvider::none;
}
const char* gpuProviderName(GpuProvider p) noexcept
{
    switch(p) {case GpuProvider::cuda:return "CUDA";case GpuProvider::directML:return "DirectML";
        case GpuProvider::coreML:return "CoreML";case GpuProvider::migraphX:return "MIGraphX";
        case GpuProvider::openVino:return "OpenVINO GPU";case GpuProvider::tensorRT:return "TensorRT";default:return "CPU";}
}
struct GpuController::Slot
{
    explicit Slot(FastEnhancerFactory f):factory(std::move(f)){}
    FastEnhancerFactory factory;
    std::unique_ptr<EnhancementBackend> backend;
    std::atomic<int> state{0}; // pending, loading, ready, failed
};
GpuController::GpuController(GpuProvider p,std::string cache):provider(p),cacheDirectory(std::move(cache)){}
GpuController::~GpuController()
{
    {const std::lock_guard lock(mutex);stopping=true;}
    wake.notify_one();if(loader.joinable())loader.join();
}
void GpuController::setEnabled(bool enabled)
{
    {const std::lock_guard lock(mutex);
        if(enabled && provider==GpuProvider::none)return;
        if(enabled && failed.exchange(false))
            for(auto& weak:slots)if(auto slot=weak.lock())if(slot->state.load()==3)slot->state.store(0);
        requested.store(enabled);error.clear();
        if(enabled && !loader.joinable())
        {
            try {loader=std::thread([this]{run();});}
            catch(const std::exception& e){requested.store(false);failed.store(true);error=e.what();}
        }
    }
    wake.notify_one();
}
std::shared_ptr<GpuController::Slot> GpuController::add(FastEnhancerFactory factory)
{
    auto slot=std::make_shared<Slot>(std::move(factory));
    {const std::lock_guard lock(mutex);
        slots.erase(std::remove_if(slots.begin(),slots.end(),[](auto& s){return s.expired();}),slots.end());
        slots.push_back(slot);}
    wake.notify_one();return slot;
}
bool GpuController::isLoading() const noexcept
{
    const std::lock_guard lock(mutex);
    if(!requested.load())return false;
    for(const auto& weak:slots)if(auto slot=weak.lock())if(slot->state.load()<2)return true;
    return false;
}
std::string GpuController::status() const
{
    const std::lock_guard lock(mutex);
    if(failed.load())return "GPU unavailable: "+error+". CPU processing continues.";
    if(requested.load()){
        std::string initialized;
        for(const auto& weak:slots)if(auto slot=weak.lock())if(slot->state.load()==2){
            const auto& name=slot->backend->info().name;
            if(initialized.find(name)==std::string::npos){if(!initialized.empty())initialized+="; ";initialized+=name;}
        }
        if(!initialized.empty())return initialized;
    }
    return std::string(gpuProviderName(provider))+(requested.load()?" requested":" available; click to enable");
}
void GpuController::fail(const std::string& message)
{
    const std::lock_guard lock(mutex);error=message;failed.store(true);requested.store(false);
}
void GpuController::run()
{
    std::unique_lock lock(mutex);
    while(!stopping)
    {
        std::shared_ptr<Slot> pending;
        if(requested.load())for(auto& weak:slots)if(auto slot=weak.lock())
            if(slot->state.load()==0){pending=std::move(slot);break;}
        if(!pending){wake.wait(lock);continue;}
        pending->state.store(1);lock.unlock();
        try
        {
            auto backend=pending->factory();
            std::vector<float> input(static_cast<size_t>(backend->info().hopSize),0.001f),output(input.size());
            // Validate actual device execution before handing ownership to the worker.
            for(int i=0;i<12;++i)backend->processHop(input.data(),output.data());
            backend->reset();pending->backend=std::move(backend);pending->state.store(2);
        }
        catch(const std::exception& e){pending->state.store(3);fail(e.what());}
        catch(...){pending->state.store(3);fail("Device initialization failed");}
        lock.lock();
    }
}
namespace
{
class SwitchingBackend final:public EnhancementBackend
{
public:
    SwitchingBackend(std::unique_ptr<EnhancementBackend> backend,FastEnhancerFactory factory,
                     std::shared_ptr<GpuController> control)
      :cpu(std::move(backend)),controller(std::move(control)),slot(controller->add(std::move(factory))),
       scratch(static_cast<size_t>(cpu->info().hopSize)){}
    const BackendInfo& info()const noexcept override{return cpu->info();}
    void reset()override
    {
        cpu->reset();if(slot->state.load()==2)slot->backend->reset();mix=0;
    }
    bool copyStateFrom(const EnhancementBackend& other)override
    {
        auto* source=dynamic_cast<const SwitchingBackend*>(&other);
        if(!source)return false;
        // Each mono stream has independent caches, even when sessions are shared.
        const bool sourceReady=source->slot->state.load()==2;
        const bool targetReady=slot->state.load()==2;
        const auto& active=source->mix==1 && sourceReady ? *source->slot->backend : *source->cpu;
        if(!cpu->copyStateFrom(active))return false;
        if(targetReady && !slot->backend->copyStateFrom(sourceReady && source->mix>0
            ? *source->slot->backend : *cpu))return false;
        mix=sourceReady && targetReady ? source->mix : 0;return true;
    }
    void processHop(const float* input,float* output)override
    {
        if(slot->state.load()!=2){cpu->processHop(input,output);return;}
        auto& gpu=*slot->backend;
        const bool requested=controller->isRequested();
        if(mix==0 && !requested){cpu->processHop(input,output);return;}
        bool cpuProduced=false;
        try
        {
            if(mix==0)
            {
                const auto& a=cpu->info();const auto& b=gpu.info();
                if(a.sampleRate!=b.sampleRate || a.hopSize!=b.hopSize || a.intrinsicLatency!=b.intrinsicLatency
                   || a.schedulingAllowance!=b.schedulingAllowance || a.additionalTail!=b.additionalTail
                   || a.resamplingPhaseReference!=b.resamplingPhaseReference
                   || a.handlesSilenceInternally!=b.handlesSilenceInternally || !gpu.copyStateFrom(*cpu))
                    throw std::runtime_error("GPU stream state/timing mismatch");
            }
            // Keep a pre-inference checkpoint on CPU. A failed GPU call cannot
            // poison it; CPU resumes this very hop with the same stream history.
            else {DEREVERB_PROFILE_SCOPE(checkpoint);
                if(!cpu->copyStateFrom(gpu))throw std::runtime_error("GPU state transfer failed");}
            if(!requested || mix<1){cpu->processHop(input,output);cpuProduced=true;}
            gpu.processHop(input,scratch.data());
            const auto step=1.f/static_cast<float>(std::max(1,info().sampleRate/10));
            for(int i=0;i<info().hopSize;++i)
            {
                mix=std::clamp(mix+(requested?step:-step),0.f,1.f);
                output[i]=mix==1 ? scratch[static_cast<size_t>(i)]
                    : output[i]+mix*(scratch[static_cast<size_t>(i)]-output[i]);
            }
        }
        catch(const std::exception& e)
        {
            // During a crossfade CPU already produced this hop.
            if(!cpuProduced)cpu->processHop(input,output);
            mix=0;controller->fail(e.what());
        }
    }
private:
    std::unique_ptr<EnhancementBackend> cpu;
    std::shared_ptr<GpuController> controller;
    std::shared_ptr<GpuController::Slot> slot;
    std::vector<float> scratch;
    float mix=0;
};
}
std::unique_ptr<EnhancementBackend> makeGpuSwitchingBackend(std::unique_ptr<EnhancementBackend> cpu,
    FastEnhancerFactory factory,std::shared_ptr<GpuController> control)
{return std::make_unique<SwitchingBackend>(std::move(cpu),std::move(factory),std::move(control));}
}
