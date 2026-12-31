#include "GpuInference.h"
#include "GpuProviderArgs.h"
#include "MCRNetHistory.h"
#include "MCRNetBackend.h"
#include "StreamingEngine.h"
#if defined(_WIN32)
#include "WindowsHost.h"
#endif
#include "OnnxRuntime.h"
#include <DeReverbModels.h>
#include "MCRNetModelFactory.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace dereverb;
namespace
{
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
struct Fake final:EnhancementBackend
{
    BackendInfo description{"fake",1000,10,10,40,20};
    std::shared_ptr<std::atomic<bool>> crash;
    int position=0,copies=0;
    bool retryable=false, rejectCopy=false, rejectReset=false;
    explicit Fake(std::shared_ptr<std::atomic<bool>> fail={},bool retry=false):crash(std::move(fail)),retryable(retry){}
    const BackendInfo& info()const noexcept override{return description;}
    void reset()override
    {
        if(rejectReset)throw std::runtime_error("injected device reset failure");
        position=0;
    }
    bool copyStateFrom(const EnhancementBackend& other)override
    {
        auto* fake=dynamic_cast<const Fake*>(&other);
        if(!fake || rejectCopy)return false;
        ++copies;position=fake->position;return true;
    }
    bool canRetryFailedHop()const noexcept override{return retryable;}
    void processHop(const float* input,float* output)override
    {
        if(crash && crash->load()){if(!retryable)++position;throw std::runtime_error("injected device loss");}
        for(int i=0;i<10;++i)output[i]=input[i]+static_cast<float>(position++);
    }
};
template<class Condition>void waitFor(Condition condition,int timeoutSeconds=5)
{
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(timeoutSeconds);
    while(!condition())
    {
        require(std::chrono::steady_clock::now()<deadline,"GPU loader timeout");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
void switchingTests(bool retryable)
{
    auto controller=std::make_shared<GpuController>(GpuProvider::cuda);
    std::atomic<int> loads{0};auto crash=std::make_shared<std::atomic<bool>>(false);
    using Route=GpuController::Route;
    auto factory=[&]{
        require(controller->route()==Route::loading,"GPU reported ready before device warm-up");
        ++loads;return std::make_unique<Fake>(crash,retryable);
    };
    auto cpu=std::make_unique<Fake>();
    auto* standby=cpu.get();
    auto backend=makeGpuSwitchingBackend(std::move(cpu),factory,controller);
    auto second=makeGpuSwitchingBackend(std::make_unique<Fake>(),factory,controller);
    std::array<float,10> input{},output{};int expected=0;
    auto process=[&]
    {
        backend->processHop(input.data(),output.data());
        for(float sample:output)require(std::abs(sample-static_cast<float>(expected++))<0.001f,"Switch lost stream state");
    };
    for(int i=0;i<5;++i)process();
    require(loads==0 && controller->route()==Route::cpu,"GPU initialized without consent");
    controller->setEnabled(true);
    waitFor([&]{return !controller->isLoading();});
    require(loads==2 && controller->route()==Route::gpu,"Independent channels were not initialized");
    for(int i=0;i<30;++i)process();
    const auto copies=standby->copies;
    for(int i=0;i<10;++i)process();
    require(standby->copies==copies+(retryable?0:10),"Incorrect steady-state CPU backup policy");
    // Preserve stereo divergence state, including an already active GPU path.
    require(second->copyStateFrom(*backend),"Dual-mono state copy failed");
    std::array<float,10> right{};
    second->processHop(input.data(),right.data());process();
    for(int i=0;i<10;++i)require(std::abs(right[i]-output[i])<.001f,"Stereo stream copy differs");
    crash->store(true);process();
    require(controller->hasFailed() && !controller->isRequested() && controller->route()==Route::fallback,
            "Device loss did not select CPU");
    for(int i=0;i<10;++i)process();
    crash->store(false);controller->setEnabled(true);
    require(controller->route()==Route::gpu,"Retry did not clear the fallback indicator");
    for(int i=0;i<25;++i)process();
    controller->setEnabled(false);
    for(int i=0;i<25;++i)process();
    require(loads==2 && controller->route()==Route::cpu,"Toggle did not return to CPU with a cached GPU model");
    // Failure while fading must not advance the CPU checkpoint twice.
    controller->setEnabled(true);process();crash->store(true);process();
    backend->reset();expected=0;process();
    require(!controller->isRequested(),"Reset reenabled GPU after failure");
}
void readyAtStartTest()
{
    auto controller=std::make_shared<GpuController>(GpuProvider::cuda);
    auto crash=std::make_shared<std::atomic<bool>>(false);
    auto factory=[crash] {
        auto backend=std::make_unique<Fake>(crash,true);
        backend->description.intrinsicLatency=100;
        return backend;
    };
    auto cpu=std::make_unique<Fake>();
    cpu->description.intrinsicLatency=100;
    auto* standby=cpu.get();
    auto backend=makeGpuSwitchingBackend(std::move(cpu),factory,controller);
    controller->setEnabled(true);
    waitFor([&]{return !controller->isLoading();});
    std::array<float,10> input{},output{};
    backend->processHop(input.data(),output.data());
    require(standby->position==0 && output.back()==9,"Unnecessary CPU inference at stream start");
    backend->reset();
    backend->processHop(input.data(),output.data());
    require(standby->position==0 && output.back()==9,"Unnecessary CPU inference after stream reset");
    crash->store(true);
    backend->processHop(input.data(),output.data());
    require(controller->hasFailed() && standby->position==20 && output.front()==10 && output.back()==19,
            "Early failure after an immediate switch lost stream state");
}
void deviceStateFailureTest()
{
    // Both channels start as dual mono. The CPU checkpoint must remain
    // usable if the second device stream cannot import the first one's state.
    auto control=std::make_shared<GpuController>(GpuProvider::directML);
    Fake* device=nullptr;
    auto left=makeGpuSwitchingBackend(std::make_unique<Fake>(),
        [] { return std::make_unique<Fake>(); },control);
    auto right=makeGpuSwitchingBackend(std::make_unique<Fake>(),[&] {
        auto backend=std::make_unique<Fake>();
        device=backend.get();
        return backend;
    },control);
    control->setEnabled(true);
    waitFor([&]{return control->route()==GpuController::Route::gpu;});
    std::array<float,10> in{},out{};
    for(int i=0;i<20;++i)left->processHop(in.data(),out.data());
    device->rejectCopy=true;
    require(right->copyStateFrom(*left),"A rejected GPU stereo fork discarded a valid CPU checkpoint");
    require(control->route()==GpuController::Route::fallback,"A failed GPU fork did not select CPU");
    in.fill(1);
    right->processHop(in.data(),out.data());
    require(out.front()==201 && out.back()==210,"CPU lost position on a failed GPU fork");
    device->rejectCopy=false;
    control->setEnabled(true);
    device->rejectReset=true;
    right->reset();
    right->processHop(in.data(),out.data());
    require(control->route()==GpuController::Route::fallback && out.front()==1 && out.back()==10,
            "GPU reset failure stopped CPU playback");
}
void finalHopTest()
{
    auto controller=std::make_shared<GpuController>(GpuProvider::cuda);
    auto make=[&] {
        return makeGpuSwitchingBackend(std::make_unique<Fake>(),
            []{return std::make_unique<Fake>(nullptr,true);},controller);
    };
    auto backend=make();
    std::atomic<int> count=0;
    auto task=[](void* c)noexcept { ++*static_cast<std::atomic<int>*>(c); };
    require(!backend->tryStartFinalHop(task,&count),"CPU path tried to submit to a device");
    controller->setEnabled(true);
    waitFor([&]{return !controller->isLoading();});
    // Busy or loading controllers may decline. An accepted task must run
    // exactly once, even if GPU is switched off before the next callback.
    for(int i=1;i<=16;++i)
    {
        waitFor([&]{return backend->tryStartFinalHop(task,&count);});
        if(i==16)controller->setEnabled(false);
        backend->waitForFinalHop();
        require(count==i,"Submitted work was lost or repeated");
    }

    controller->setEnabled(true);
    StreamingEngine reference([]{return std::make_unique<Fake>();},2,false,20,0,true);
    StreamingEngine overlap(make,2,true,20,0,true);
    waitFor([&]{return !controller->isLoading();});
    require(overlap.latencySamples()==reference.latencySamples(),"Device changed Sync latency");
    std::array<float,20> left{},right{},expectedL{},expectedR{};
    float* src[]={left.data(),right.data()};
    float* expected[]={expectedL.data(),expectedR.data()};
    int block=0;
    for(int round=0;round<40;++round)
    {
        if(round%7==3){overlap.requestReset();reference.requestReset();}
        for(int n:{3,7,10,20,8,2})
        {
            std::fill_n(left.begin(),n,float(block%4));
            std::fill_n(right.begin(),n,block<9 ? left[0] : -1.f);
            expectedL=left;expectedR=right;
            const auto offline=block%7==0;
            overlap.process(src,n,1,1,offline);
            reference.process(expected,n,1,1,offline);
            for(int i=0;i<n;++i)
                require(left[i]==expectedL[i] && right[i]==expectedR[i],"Sync GPU boundary changed audio");
            ++block;
        }
    }
    require(!overlap.hasFailed() && !overlap.missedDeadlines() && !overlap.droppedInputs(),
            "Sync GPU boundary missed a block");
    // The last call ended on a hop boundary. Destruction must also wait.
}
void historyTests()
{
    LargeHistory source, backup;
    std::vector<float> row(96 * 448);
    const auto push=[&](LargeHistory& history,int id){
        std::fill(row.begin(),row.end(),float(id));
        history.advance(row.data(),[&](int){return row.data();});
    };
    using Packet=std::array<std::vector<float>,23>;
    Packet a,b;
    for(auto* packet:{&a,&b})
        for(int i=0;i<23;++i)
            (*packet)[i].resize(i==0?1537*2:i==1?1537*16:i==2?96*448:96*128);
    const auto compare=[&]{
        source.prepare([&](int i){return a[i].data();});
        backup.prepare([&](int i){return b[i].data();});
        require(a==b,"Incremental room history differs from the active stream");
    };
    for(int i=1;i<=760;++i)
    {
        push(source,i);
        if(i%11==0)push(backup,-i); // both paths wrote a frame during a fade
        backup.copyFrom(source);
        if(i%19==0 || i==LargeHistory::preview+192 || i==LargeHistory::preview+193)compare();
    }
    // Equal write positions do not imply shared history.
    backup.reset();
    for(int i=1;i<=760;++i)push(backup,-i);
    backup.copyFrom(source);
    compare();
    source.reset();
    backup.copyFrom(source);
    compare();
    push(source,42);
    backup.copyFrom(source);
    compare();
}
void initializationFailureTest()
{
    auto controller=std::make_shared<GpuController>(GpuProvider::cuda);
    std::atomic<int> attempts{0};
    auto backend=makeGpuSwitchingBackend(std::make_unique<Fake>(),[&]()->std::unique_ptr<EnhancementBackend>
    {++attempts;throw std::runtime_error("injected unsupported model");},controller);
    controller->setEnabled(true);waitFor([&]{return controller->hasFailed();});
    require(!controller->isRequested() && controller->route()==GpuController::Route::fallback,
            "Initialization failure kept GPU enabled");
    std::array<float,10> input{},output{};backend->processHop(input.data(),output.data());
    require(output[9]==9,"Initialization failure interrupted CPU");
    controller->setEnabled(true);waitFor([&]{return controller->hasFailed();});
    require(attempts==2,"Explicit retry did not retry initialization");
    controller->setEnabled(false);
    require(!controller->hasFailed() && controller->route()==GpuController::Route::cpu,
            "Explicit CPU selection kept the GPU failure indicator");
}
void cancelledLoadTest(bool replace)
{
    // Hold device compilation open while the user changes models or disables GPU.
    std::atomic<bool> started{false},finish{false};
    auto controller=std::make_shared<GpuController>(GpuProvider::directML);
    auto old=controller->add([&]()->std::unique_ptr<EnhancementBackend>{
        started=true;
        waitFor([&]{return finish.load();});
        throw std::runtime_error("retired model failed to compile");
    });
    std::weak_ptr<GpuController::Slot> retired=old;
    controller->setEnabled(true);
    waitFor([&]{return started.load();});
    auto next=controller->add([]{return std::make_unique<Fake>();});
    if(!replace)controller->setEnabled(false);
    old.reset();
    finish=true;
    waitFor([&]{return retired.expired();});
    require(!controller->hasFailed() && controller->isRequested()==replace,
            "Old GPU compilation failure overrode a newer selection");
    if(replace)waitFor([&]{return controller->route()==GpuController::Route::gpu;});
}
GpuProvider providerOverride=GpuProvider::none;
GpuProvider testProvider(){return providerOverride==GpuProvider::none?availableGpuProvider():providerOverride;}

// Exercise the real provider factory on a machine without that device or SDK.
// Compare the entire stream, including work processed while the loader runs.
void unavailableDeviceTest(GpuProvider provider)
{
    const int model=int(RoomModel::fast);
    auto control=std::make_shared<GpuController>(provider);
    auto stream=makeEmbeddedFactory(model,1,{},control,CpuRuntime::onnxRuntime)();
    auto reference=makeEmbeddedFactory(model,1,{},{},CpuRuntime::onnxRuntime)();
    std::array<float,512> input{},actual{},expected{};
    int position=0;
    double energy=0;
    auto process=[&] {
        for(int hop=0;hop<24;++hop) {
            for(float& x:input)x=.05f*std::sin(.03f*static_cast<float>(position++));
            reference->processHop(input.data(),expected.data());
            stream->processHop(input.data(),actual.data());
            require(actual==expected,"Device failure changed the CPU stream");
            for(float x:actual)energy+=x*x;
        }
    };
    process();
    for(int attempt=0;attempt<2;++attempt) {
        control->setEnabled(true);
        process();
        waitFor([&]{return !control->isLoading();},180);
        require(control->route()==GpuController::Route::fallback && !control->isRequested(),
                "Expected unavailable device to select CPU fallback");
        process();
    }
    require(energy>1.e-10,"CPU comparison was silent");
    std::cout<<gpuProviderName(provider)<<" unavailable, CPU audio identical through activation and retry\n";
}

// Exercise the exact host I/O layout used by non-resident GPU providers
// without depending on a particular GPU or driver being present in CI.
void previewQueueTests()
{
    for (auto slot : { RoomModel::wide, RoomModel::alternate })
    {
        const auto model = embeddedModel(int(slot));
        require(model.previewDimensions.front() != 0, "Regenerate Wide preview metadata");
        MCRNetGpuOptions options;
        options.previewDimensions = model.previewDimensions;
        auto create = [&](bool reduced)
        {
            return makeMCRNetFactory(model.onnx.data(), model.onnx.size(), false, "Preview test",
                512, slot == RoomModel::wide ? 128 : 144, 1, {}, GpuProvider::none, {},
                reduced ? options : MCRNetGpuOptions{}, SpectrumLayout::lookaheadMel);
        };
        auto full = create(false)();
        auto single = create(true);
        auto stream = single();
        auto fork = single();
        std::array<float, 512> input{}, output{}, expected{}, copy{};
        double energy = 0;
        for (int frame = 0; frame < 88; ++frame)
        {
            if (frame == 17) { stream->reset(); require(stream->copyStateFrom(*full), "Preview import failed"); }
            if (frame == 30) require(fork->copyStateFrom(*stream), "Preview fork failed");
            if (frame == 45) { full->reset(); require(full->copyStateFrom(*stream), "Preview export failed"); }
            if (frame == 61) { full->reset(); stream->reset(); fork->reset(); }
            for (int i = 0; i < 512; ++i)
                input[i] = .08f * std::sin(float(frame*512+i)*.047f) + .002f * float(frame % 9);
            full->processHop(input.data(), expected.data());
            stream->processHop(input.data(), output.data());
            if (frame >= 30) fork->processHop(input.data(), copy.data());
            for (int i = 0; i < 512; ++i)
            {
                energy += expected[i]*expected[i];
                require(std::abs(output[i]-expected[i]) < 1.e-5f, "Preview timing or output mismatch");
                if (frame >= 30) require(std::abs(copy[i]-expected[i]) < 1.e-5f, "Preview fork mismatch");
            }
        }
        require(energy > 1.e-10, "Preview comparison was silent");
    }
}

void deviceTest(bool correctnessOnly)
{
    const auto provider=testProvider();
    std::cout<<"Testing provider: "<<gpuProviderName(provider)<<std::endl;
    require(provider!=GpuProvider::none,"No compatible GPU/provider detected");
    for(const auto& info:hostModels)
    {
        const auto model=int(info.slot);
        auto cpuFactory=makeEmbeddedFactory(model,1,{});
        auto cpu=cpuFactory();auto otherCpu=cpuFactory();
        auto factory=makeEmbeddedGpuFactory(model,provider);
        auto gpu=factory();
        std::cout<<gpu->info().name<<std::endl;
        if (info.slot == RoomModel::wide && gpu->info().name.find("single-row preview") != std::string::npos)
        {
            // Force a compact-graph rejection. A compatible device should
            // still process the original graph without switching to CPU.
            auto invalid = embeddedModel(model);
            invalid.previewDimensions.back() = invalid.onnx.size();
            auto fallback = mcrnet::makeDeviceFactory(invalid, provider, 1)();
            require(fallback->info().name.find("single-row preview") == std::string::npos,
                    "Invalid preview dimensions reused the reduced session");
            std::cout<<"Full preview fallback passed"<<std::endl;
        }
        auto anotherFactory=makeEmbeddedGpuFactory(model,provider);
        auto other=anotherFactory();
        std::array<float,512> input{},output{},reference{},independent{};
        double error=0,energy=0,cpuSeconds=0,gpuSeconds=0;
        const int frames=cpu->info().intrinsicLatency/512+(correctnessOnly?64:100);
        double otherError=0,otherEnergy=0;std::exception_ptr concurrentFailure;
        // Two factory clients submit independent streams concurrently to the
        // shared GPU model. No audio/cache tensors may leak across clients.
        std::jthread concurrent([&]
        {
            try
            {
                std::array<float,512> samples{},expected{};
                for(int frame=0;frame<frames;++frame)
                {
                    for(int i=0;i<512;++i)samples[i]=.04f*std::sin(static_cast<float>(frame*512+i)*.07f);
                    otherCpu->processHop(samples.data(),expected.data());
                    other->processHop(samples.data(),independent.data());
                    for(int i=0;i<512;++i)
                    {
                        require(std::isfinite(independent[i]),"Nonfinite concurrent GPU stream");
                        otherError+=(independent[i]-expected[i])*(independent[i]-expected[i]);
                        otherEnergy+=expected[i]*expected[i];
                    }
                }
            }
            catch(...){concurrentFailure=std::current_exception();}
        });
        // Keep optional timing output free of competing test-client work.
        // Correctness mode deliberately exercises simultaneous submissions.
        if(!correctnessOnly)concurrent.join();
        for(int frame=0;frame<frames;++frame)
        {
            for(int i=0;i<512;++i)input[i]=.05f*std::sin(static_cast<float>(frame*512+i)*.03f);
            if(frame==frames/2)require(gpu->copyStateFrom(*cpu),"CPU->GPU state transfer failed");
            auto start=std::chrono::steady_clock::now();
            cpu->processHop(input.data(),reference.data());
            cpuSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            start=std::chrono::steady_clock::now();gpu->processHop(input.data(),output.data());
            gpuSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            for(int i=0;i<512;++i)
            {
                require(std::isfinite(output[i]),"Nonfinite GPU render");
                error+=(output[i]-reference[i])*(output[i]-reference[i]);energy+=reference[i]*reference[i];
            }
        }
        if(concurrent.joinable())concurrent.join();
        if(concurrentFailure)std::rethrow_exception(concurrentFailure);
        require(energy>1.e-10 && otherEnergy>1.e-10,"Device comparison contained no output");
        std::cout<<"Model "<<info.savedId<<" independent stream relative RMS: "<<std::sqrt(otherError/std::max(otherEnergy,1.e-20))<<std::endl;
        require(std::sqrt(otherError/std::max(otherEnergy,1.e-20))<.05,"Concurrent GPU streams differ excessively from independent CPU states");
        std::cout<<"Model "<<info.savedId<<" GPU vs CPU relative RMS: "<<std::sqrt(error/std::max(energy,1.e-20))<<std::endl;
        if(!correctnessOnly)std::cout<<"CPU "<<cpuSeconds<<" s, GPU "<<gpuSeconds<<" s for "<<(frames*512./48000)<<" s mono audio (FFT/OLA included)"<<std::endl;
        require(std::sqrt(error/std::max(energy,1.e-20))<.05,"GPU output differs excessively from CPU");
        // Check both packed checkpoint banks after device execution. A fork
        // must import them lazily without retaining the source's device buffers.
        require(other->copyStateFrom(*gpu),"GPU->GPU snapshot transfer failed");
        require(otherCpu->copyStateFrom(*gpu),"GPU->CPU recovery snapshot failed");
        error=energy=0;
        for(int frame=0;frame<24;++frame)
        {
            for(int i=0;i<512;++i)input[i]=.03f*std::cos(static_cast<float>(frame*512+i)*.053f);
            gpu->processHop(input.data(),output.data());
            other->processHop(input.data(),independent.data());
            otherCpu->processHop(input.data(),reference.data());
            for(int i=0;i<512;++i){
                require(output[i]==independent[i],"GPU fork differs from source after snapshot import");
                error+=(output[i]-reference[i])*(output[i]-reference[i]);energy+=reference[i]*reference[i];
            }
        }
        require(std::sqrt(error/std::max(energy,1.e-20))<.05,"CPU recovery from GPU snapshot differs excessively");
        gpu->reset();other->reset();
        for(int frame=0;frame<16+cpu->info().intrinsicLatency/512;++frame){
            gpu->processHop(input.data(),output.data());other->processHop(input.data(),independent.data());
            for(int i=0;i<512;++i)require(output[i]==independent[i],"Reset did not clear resident GPU state");
        }
        std::cout<<"GPU snapshot recovery, fork and resident reset passed"<<std::endl;
    }
}
void concurrencyStress(bool compareStockCuda=false)
{
    constexpr int clients=8,hop=512;
    const auto provider=testProvider();
    if(compareStockCuda)require(provider==GpuProvider::cuda,"Blocking wait parity requires CUDA");
    for(const auto& info:hostModels)
    {
        const auto model=int(info.slot);
        auto factory=makeEmbeddedGpuFactory(model,provider);
        const int frames=64+(info.slot==RoomModel::large?LargeHistory::preview+5:0);
        mcrnet::GpuOptions stockOptions;
        stockOptions.cudaBlockingWait=false;
        auto stockFactory=compareStockCuda?makeEmbeddedGpuFactory(model,provider,1,{},stockOptions):BackendFactory{};
        std::array<std::unique_ptr<EnhancementBackend>,clients> streams;
        std::array<std::vector<float>,clients> input,reference;
        for(int client=0;client<clients;++client)
        {
            // Each production CoreML stream gets its own native prediction model;
            // CUDA continues to exercise its shared-session cache.
            streams[client]=provider==GpuProvider::coreML?makeEmbeddedGpuFactory(model,provider)():factory();input[client].resize(frames*hop);reference[client].resize(frames*hop);
            for(int i=0;i<frames*hop;++i)input[client][i]=.04f*std::sin(i*(.027f+client*.003f))+.02f*std::cos(i*.091f);
            auto stock=compareStockCuda?stockFactory():nullptr;
            auto& serial=stock?*stock:*streams[client];
            if(compareStockCuda)require(streams[client]->info().name.find("blocking waits")!=std::string::npos,
                                       "Parity check did not activate CUDA blocking waits");
#if defined(__linux__)
            if(compareStockCuda && model!=1 && !std::getenv("DEREVERB_GPU_GRAPHS"))
                require(streams[client]->info().name.find("CUDA graph")!=std::string::npos,
                        "CUDA graph parity test fell back to eager execution");
#endif
            for(int frame=0;frame<frames;++frame)serial.processHop(input[client].data()+frame*hop,reference[client].data()+frame*hop);
            streams[client]->reset();
        }
        std::array<double,clients> errors{};std::array<std::exception_ptr,clients> failures{};
        std::vector<std::jthread> workers;
        for(int client=0;client<clients;++client)workers.emplace_back([&,client]
        {
            try
            {
                double error=0,energy=0;std::array<float,hop> output{};
                for(int frame=0;frame<frames;++frame)
                {
                    streams[client]->processHop(input[client].data()+frame*hop,output.data());
                    for(int i=0;i<hop;++i){const auto expected=reference[client][frame*hop+i];
                        require(std::isfinite(output[i]),"Concurrent stream became nonfinite");
                        error+=(output[i]-expected)*(output[i]-expected);energy+=expected*expected;}
                }
                errors[client]=std::sqrt(error/std::max(energy,1.e-20));
            }
            catch(...){failures[client]=std::current_exception();}
        });
        for(auto& worker:workers)worker.join();
        for(int client=0;client<clients;++client){if(failures[client])std::rethrow_exception(failures[client]);
            require(errors[client]<1.e-5,"Concurrent GPU output differs from serial GPU reference");}
        if(compareStockCuda)
        {
            // Compare both wait modes on the same live recurrent state, then
            // check that reset removes that state from both host and device.
            auto stock=stockFactory();
            require(stock->copyStateFrom(*streams[0]),"Blocking-to-stock CUDA fork failed");
            std::array<float,hop> expected{},actual{};
            for(int pass=0;pass<2;++pass)
            {
                if(pass==1){stock->reset();streams[0]->reset();}
                for(int frame=0;frame<frames;++frame)
                {
                    const auto* samples=input[1].data()+frame*hop;
                    stock->processHop(samples,expected.data());
                    streams[0]->processHop(samples,actual.data());
                    require(actual==expected,"CUDA wait modes differ after fork or reset");
                }
            }
        }
        std::cout<<"Eight-stream "<<info.savedId<<" max relative RMS vs "
                 <<(compareStockCuda?"stock CUDA: ":"serial GPU: ")<<*std::max_element(errors.begin(),errors.end())<<std::endl;
    }
}
void pluginFactoryTest()
{
    auto control=std::make_shared<GpuController>(testProvider());int selection=0;
    auto backend=makeEmbeddedFactory(selection,1,{},control)();
    std::array<float,512> input{},output{};input.fill(.01f);
    auto process=[&]{for(int frame=0;frame<64;++frame){backend->processHop(input.data(),output.data());
        for(auto sample:output)require(std::isfinite(sample),"Plugin factory produced nonfinite output");}};
    process();require(!control->isRequested(),"Plugin factory enabled GPU without consent");
    control->setEnabled(true);waitFor([&]{return !control->isLoading();},180);
    require(!control->hasFailed(),"Plugin GPU factory initialization failed");
    std::cout<<"Plugin initialized backends: "<<control->status()<<std::endl;
    process();
    require(!control->hasFailed(),"Model B could not switch to GPU");
    selection=int(RoomModel::fast);
    backend=makeEmbeddedFactory(selection,1,{},control)();
    waitFor([&]{return !control->isLoading();},180);
    process();
    require(!control->hasFailed(),"Model A could not switch to GPU");
    control->setEnabled(false);process();backend->reset();process();
    std::cout<<"Plugin factory opt-in, model switch, CPU return and reset passed"<<std::endl;
}
}
int main(int argc,char** argv)
{
    try
    {
        switchingTests(false);switchingTests(true);readyAtStartTest();deviceStateFailureTest();finalHopTest();
        cancelledLoadTest(true);cancelledLoadTest(false);initializationFailureTest();historyTests();
        auto environment=makeOnnxEnvironment(ORT_LOGGING_LEVEL_ERROR,"GpuTest");
        environment.DisableTelemetryEvents();
        previewQueueTests();
        std::cout<<"ORT providers:";
        for(const auto& provider:Ort::GetAvailableProviders())std::cout<<" "<<provider;
        const auto detected=availableGpuProvider();
        std::cout<<"\nDetected route: "<<gpuProviderName(detected)<<std::endl;
#if defined(_WIN32)
        const int adapter=directMLAdapterIndex();
        std::cout<<"DX12 hardware adapter index (-1 if unavailable): "<<adapter<<std::endl;
        require(detected!=GpuProvider::directML || adapter>=0,"DirectML selected without a hardware DX12 adapter");
        if(isRunningUnderWine())
        {
            std::cout<<"Wine provider: "<<gpuProviderName(detected)<<std::endl;
            require(detected!=GpuProvider::openVino,"Wine's OpenCL bridge is unsafe for OpenVINO GPU inference");
        }
#endif
        bool device=false,correctnessOnly=false,stress=false,blockingParity=false,expectUnavailable=false;
        for(int i=1;i<argc;++i)
        {
            const std::string_view argument(argv[i]);
            if(argument=="--device")device=true;
            else if(argument=="--expect-unavailable")expectUnavailable=true;
            else if(argument=="--stress"){device=true;correctnessOnly=true;stress=true;}
            else if(argument=="--correctness"){device=true;correctnessOnly=true;}
            else if(argument=="--blocking-parity")blockingParity=true;
            else if(argument.starts_with("--") && providerOverride==GpuProvider::none)
                providerOverride=requestedDevice(argument.substr(2));
            else throw std::runtime_error("Use --device, --correctness or --stress with one optional GPU provider");
        }
        if(blockingParity) {
            require(providerOverride==GpuProvider::none || providerOverride==GpuProvider::cuda,
                    "Blocking wait parity requires CUDA");
            providerOverride=GpuProvider::cuda;
        }
        if(expectUnavailable) {
            require(!device && !blockingParity && providerOverride!=GpuProvider::none,
                    "Use --expect-unavailable with one explicit provider and no other tests");
            unavailableDeviceTest(providerOverride);
        }
        require(device || blockingParity || expectUnavailable || providerOverride==GpuProvider::none,
                "A provider alone does not run device tests. Specify --correctness, --device or --stress");
        if(device)deviceTest(correctnessOnly);
        if(stress)concurrencyStress();
        if(blockingParity)concurrencyStress(true);
        if(device)pluginFactoryTest();
        std::cout<<"GPU switching tests passed\n";return 0;
    }
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
