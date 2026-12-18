#include <pluginterfaces/base/ipluginbase.h>
#include <pluginterfaces/vst/ivstaudioprocessor.h>
#include <pluginterfaces/vst/ivstcomponent.h>
#include <pluginterfaces/vst/ivsteditcontroller.h>
#include <pluginterfaces/vst/ivstmessage.h>
#include <pluginterfaces/vst/ivstunits.h>
#include <pluginterfaces/vst/ivstparameterchanges.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <chrono>
#include <ctime>
#include <thread>

#if defined(_WIN32)
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
#elif defined(__APPLE__)
 #include <CoreFoundation/CoreFoundation.h>
#elif defined(__linux__) || defined(__FreeBSD__)
 #include <dlfcn.h>
#endif

namespace
{
using GetPluginFactoryFn = Steinberg::IPluginFactory* (PLUGIN_API*)();

class Vst3Module final
{
public:
    bool open (const std::string& modulePath)
    {
       #if defined(_WIN32)
        std::cout << "Loading Windows module\n";
        handle = LoadLibraryExW (std::filesystem::absolute (modulePath).wstring().c_str(),
                                nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);

        std::cout << "Windows module load returned " << (handle != nullptr)
                  << "; error=" << (handle == nullptr ? GetLastError() : 0) << '\n';

        if (handle == nullptr)
            return false;

        entry = reinterpret_cast<ModuleEntryFn> (GetProcAddress (handle, "InitDll"));
        exit = reinterpret_cast<ModuleExitFn> (GetProcAddress (handle, "ExitDll"));
        getFactory = reinterpret_cast<GetPluginFactoryFn> (
            GetProcAddress (handle, "GetPluginFactory"));

        if (entry == nullptr || exit == nullptr || getFactory == nullptr || ! entry())
        {
            close();
            return false;
        }
       #elif defined(__APPLE__)
        const auto bundleDirectory = std::filesystem::path (modulePath)
                                         .parent_path().parent_path().parent_path();
        const auto bundlePath = bundleDirectory.string();
        auto* url = CFURLCreateFromFileSystemRepresentation (
            kCFAllocatorDefault,
            reinterpret_cast<const UInt8*> (bundlePath.c_str()),
            static_cast<CFIndex> (bundlePath.size()),
            true);

        if (url != nullptr)
        {
            handle = CFBundleCreate (kCFAllocatorDefault, url);
            CFRelease (url);
        }

        if (handle == nullptr || ! CFBundleLoadExecutable (handle))
        {
            close();
            return false;
        }

        entry = reinterpret_cast<ModuleEntryFn> (
            CFBundleGetFunctionPointerForName (handle, CFSTR ("bundleEntry")));
        exit = reinterpret_cast<ModuleExitFn> (
            CFBundleGetFunctionPointerForName (handle, CFSTR ("bundleExit")));
        getFactory = reinterpret_cast<GetPluginFactoryFn> (
            CFBundleGetFunctionPointerForName (handle, CFSTR ("GetPluginFactory")));

        if (entry == nullptr || exit == nullptr || getFactory == nullptr
            || ! entry (handle))
        {
            close();
            return false;
        }
       #elif defined(__linux__) || defined(__FreeBSD__)
        handle = dlopen (modulePath.c_str(), RTLD_NOW | RTLD_LOCAL);

        if (handle == nullptr)
            return false;

        entry = reinterpret_cast<ModuleEntryFn> (dlsym (handle, "ModuleEntry"));
        exit = reinterpret_cast<ModuleExitFn> (dlsym (handle, "ModuleExit"));
        getFactory = reinterpret_cast<GetPluginFactoryFn> (
            dlsym (handle, "GetPluginFactory"));

        if (entry == nullptr || exit == nullptr || getFactory == nullptr
            || ! entry (handle))
        {
            close();
            return false;
        }
       #else
        (void) modulePath;
        return false;
       #endif

        initialised = true;
        return true;
    }

    Steinberg::IPluginFactory* createFactory() const
    {
        return getFactory != nullptr ? getFactory() : nullptr;
    }

    bool close()
    {
        auto ok = true;

        if (initialised && exit != nullptr)
        {
            std::cout << "Calling module exit\n";
            ok = exit();
            std::cout << "Module exit returned\n";
        }

        initialised = false;
        entry = nullptr;
        exit = nullptr;
        getFactory = nullptr;

       #if defined(_WIN32)
        if (handle != nullptr)
        {
            std::cout << "Unloading Windows module\n";
            FreeLibrary (std::exchange (handle, nullptr));
            std::cout << "Windows module unloaded\n";
        }
       #elif defined(__APPLE__)
        if (handle != nullptr)
        {
            CFBundleUnloadExecutable (handle);
            CFRelease (handle);
            handle = nullptr;
        }
       #elif defined(__linux__) || defined(__FreeBSD__)
        if (handle != nullptr)
        {
            dlclose (handle);
            handle = nullptr;
        }
       #endif

        return ok;
    }

    ~Vst3Module()
    {
        close();
    }

private:
   #if defined(_WIN32)
    using ModuleEntryFn = bool (*)();
    using ModuleExitFn = bool (*)();
    HMODULE handle = nullptr;
   #elif defined(__APPLE__)
    using ModuleEntryFn = bool (*) (CFBundleRef);
    using ModuleExitFn = bool (*)();
    CFBundleRef handle = nullptr;
   #elif defined(__linux__) || defined(__FreeBSD__)
    using ModuleEntryFn = bool (*) (void*);
    using ModuleExitFn = bool (*)();
    void* handle = nullptr;
   #endif

    ModuleEntryFn entry = nullptr;
    ModuleExitFn exit = nullptr;
    GetPluginFactoryFn getFactory = nullptr;
    bool initialised = false;
};

std::string toAscii (const Steinberg::Vst::TChar* text)
{
    std::string result;

    while (*text != 0)
        result.push_back (static_cast<char> (*text++));

    return result;
}

#if DEREVERB_LOCAL_MODEL_SET
struct RoomParameters
{
    Steinberg::Vst::ParamID change = 0, learn = 0, filter = 0, fastFilter = 0;
};
RoomParameters roomParameters;

// Host-owned read-only automation data. A pulse that returns to the same
// parameter value inside one block must still produce a room change.
struct RoomEvents final : Steinberg::Vst::IParameterChanges, Steinberg::Vst::IParamValueQueue
{
    Steinberg::Vst::ParamID id = 0;
    std::vector<std::pair<int, double>> points;
    Steinberg::tresult PLUGIN_API queryInterface (const Steinberg::TUID, void** p) override
        { *p = nullptr; return Steinberg::kNoInterface; }
    Steinberg::uint32 PLUGIN_API addRef() override { return 1; }
    Steinberg::uint32 PLUGIN_API release() override { return 1; }
    Steinberg::int32 PLUGIN_API getParameterCount() override { return 1; }
    Steinberg::Vst::IParamValueQueue* PLUGIN_API getParameterData (Steinberg::int32 i) override
        { return i == 0 ? this : nullptr; }
    Steinberg::Vst::IParamValueQueue* PLUGIN_API addParameterData (const Steinberg::Vst::ParamID&, Steinberg::int32&) override
        { return nullptr; }
    Steinberg::Vst::ParamID PLUGIN_API getParameterId() override { return id; }
    Steinberg::int32 PLUGIN_API getPointCount() override { return static_cast<Steinberg::int32> (points.size()); }
    Steinberg::tresult PLUGIN_API getPoint (Steinberg::int32 i, Steinberg::int32& offset, double& value) override
    {
        if (i < 0 || i >= getPointCount()) return Steinberg::kInvalidArgument;
        const auto& point = points[static_cast<std::size_t> (i)];
        offset = point.first;
        value = point.second;
        return Steinberg::kResultTrue;
    }
    Steinberg::tresult PLUGIN_API addPoint (Steinberg::int32, double, Steinberg::int32&) override
        { return Steinberg::kNotImplemented; }
};
#endif

// Read the actual host-facing program list. A blank program is invalid
// even for a plug-in that exposes just a single factory default.
bool checkPrograms (Steinberg::Vst::IEditController& controller)
{
    using namespace Steinberg;
    using namespace Steinberg::Vst;
    void* raw = nullptr;
    if (controller.queryInterface (IUnitInfo::iid, &raw) != kResultOk || raw == nullptr)
        return false;
    auto* units = static_cast<IUnitInfo*> (raw);
    ProgramListInfo list {};
    String128 name {};
    const bool valid = units->getProgramListCount() == 1
        && units->getProgramListInfo (0, list) == kResultOk && list.programCount == 1
        && units->getProgramName (list.id, 0, name) == kResultOk && name[0] != 0;
    units->release();
    return valid;
}

bool checkController (Steinberg::IPluginFactory& factory,
                      Steinberg::Vst::IComponent& component)
{
    Steinberg::TUID controllerCid {};
    void* controllerObject = nullptr;

    if (component.getControllerClassId (controllerCid) != Steinberg::kResultOk
        || factory.createInstance (controllerCid,
                                   Steinberg::Vst::IEditController::iid,
                                   &controllerObject) != Steinberg::kResultOk
        || controllerObject == nullptr)
    {
        std::cerr << "Could not create the VST3 edit controller\n";
        return false;
    }

    auto* controller = static_cast<Steinberg::Vst::IEditController*> (
        controllerObject);
    auto ok = controller->initialize (nullptr) == Steinberg::kResultOk;
    auto namedProgram = false;
    auto foundStrength = false;
    auto foundOutput = false;
    auto foundMode = false;
    auto foundClean = false;
    auto foundReverb = false;
    auto foundSafeMode = false;
    Steinberg::Vst::IConnectionPoint* componentConnection = nullptr;
    Steinberg::Vst::IConnectionPoint* controllerConnection = nullptr;

    if (ok)
    {
        void* componentConnectionObject = nullptr;
        void* controllerConnectionObject = nullptr;
        const auto haveConnections = component.queryInterface (
                Steinberg::Vst::IConnectionPoint::iid,
                &componentConnectionObject) == Steinberg::kResultOk
            && componentConnectionObject != nullptr
            && controller->queryInterface (
                Steinberg::Vst::IConnectionPoint::iid,
                &controllerConnectionObject) == Steinberg::kResultOk
            && controllerConnectionObject != nullptr;
        componentConnection = static_cast<Steinberg::Vst::IConnectionPoint*> (
            componentConnectionObject);
        controllerConnection = static_cast<Steinberg::Vst::IConnectionPoint*> (
            controllerConnectionObject);

        ok = haveConnections
          && componentConnection->connect (controllerConnection) == Steinberg::kResultOk
          && controllerConnection->connect (componentConnection) == Steinberg::kResultOk;

        if (! ok)
            std::cerr << "Could not connect the VST3 component and controller\n";

        namedProgram = ok && checkPrograms (*controller);
        for (Steinberg::int32 index = 0;
             index < controller->getParameterCount();
             ++index)
        {
            Steinberg::Vst::ParameterInfo info {};

            if (controller->getParameterInfo (index, info) != Steinberg::kResultOk)
                continue;

            const auto title = toAscii (info.title);
#if DEREVERB_LOCAL_MODEL_SET
            if (title == "Room filter" && info.stepCount == 2 && info.defaultNormalizedValue == 1.
                && (info.flags & Steinberg::Vst::ParameterInfo::kCanAutomate) == 0)
                roomParameters.filter = info.id;
            if (title == "Fast room filter" && info.stepCount == 2 && info.defaultNormalizedValue == .5
                && (info.flags & Steinberg::Vst::ParameterInfo::kCanAutomate) == 0)
                roomParameters.fastFilter = info.id;
            if ((info.flags & Steinberg::Vst::ParameterInfo::kCanAutomate) != 0)
            {
                if (title == "Room Change" && info.stepCount == 255 && info.defaultNormalizedValue == 0.)
                    roomParameters.change = info.id;
                if (title == "Auto Learn" && info.stepCount == 1 && info.defaultNormalizedValue == 1.)
                    roomParameters.learn = info.id;
            }
#endif
            foundStrength = foundStrength || title == "Strength";
            foundOutput = foundOutput || title == "Output";
#if DEREVERB_FASTENHANCER_PROTOTYPE
#if DEREVERB_LOCAL_MODEL_SET
            constexpr int modelSteps = 3;
#else
            constexpr int modelSteps = 1;
#endif
            if (title == "Model" && info.stepCount == modelSteps)
            {
                Steinberg::Vst::String128 first {}, second {};
                foundMode = controller->getParamStringByValue(info.id,0.,first)==Steinberg::kResultOk
                    && controller->getParamStringByValue(info.id,1.0/modelSteps,second)==Steinberg::kResultOk
                    && info.defaultNormalizedValue == 0.0
#if DEREVERB_LOCAL_MODEL_SET
                    && toAscii(first)=="Quality A" && toAscii(second)=="Maximum (very slow)"
                    && (info.flags & Steinberg::Vst::ParameterInfo::kCanAutomate) == 0;
                Steinberg::Vst::String128 third {}, fourth {};
                foundMode = foundMode && controller->getParamStringByValue(info.id,2.0/3.0,third)==Steinberg::kResultOk
                            && toAscii(third)=="Quality B"
                            && controller->getParamStringByValue(info.id,1.0,fourth)==Steinberg::kResultOk
                            && toAscii(fourth)=="Fast";
#else
                    && toAscii(first)=="Model B - Quality" && toAscii(second)=="Model A - Fast";
#endif
            }
#else
            foundMode = foundMode || title == "Model";
#endif
            foundClean = foundClean || title == "Clean level";
            foundReverb = foundReverb || title == "Reverb level";
            foundSafeMode = foundSafeMode || (title == "Safe mode" && info.stepCount == 1
                && info.defaultNormalizedValue == 0.0 && (info.flags & Steinberg::Vst::ParameterInfo::kCanAutomate) == 0);
        }

        if (componentConnection != nullptr && controllerConnection != nullptr)
        {
            controllerConnection->disconnect (componentConnection);
            componentConnection->disconnect (controllerConnection);
        }

        if (controllerConnection != nullptr)
            controllerConnection->release();

        if (componentConnection != nullptr)
            componentConnection->release();

        controller->terminate();
    }

    if (! ok)
        std::cerr << "Could not initialize the VST3 edit controller\n";
    else if (! namedProgram)
        std::cerr << "The VST3 controller must expose one named factory program\n";
    else if (! foundStrength || ! foundOutput || ! foundMode || ! foundClean || ! foundReverb || ! foundSafeMode)
        std::cerr << "Expected Strength, Output, model choice, Clean level and Reverb level parameters were not exposed\n";

    controller->release();
    return ok && namedProgram && foundStrength && foundOutput && foundMode && foundClean && foundReverb && foundSafeMode;
}

bool checkMonoBusNegotiation (Steinberg::Vst::IComponent& component,
                              Steinberg::Vst::IAudioProcessor& processor)
{
    using namespace Steinberg::Vst;

    SpeakerArrangement monoInput = SpeakerArr::kMono;
    SpeakerArrangement monoOutput = SpeakerArr::kMono;
    const auto acceptedMono = processor.setBusArrangements (
        &monoInput, 1, &monoOutput, 1) == Steinberg::kResultOk;

    SpeakerArrangement actualInput = SpeakerArr::kEmpty;
    SpeakerArrangement actualOutput = SpeakerArr::kEmpty;
    BusInfo inputInfo {};
    BusInfo outputInfo {};
    const auto exposedMono = processor.getBusArrangement (kInput, 0,
                                                          actualInput)
                                  == Steinberg::kResultOk
                          && processor.getBusArrangement (kOutput, 0,
                                                          actualOutput)
                                  == Steinberg::kResultOk
                          && actualInput == SpeakerArr::kMono
                          && actualOutput == SpeakerArr::kMono
                          && component.getBusInfo (kAudio, kInput, 0, inputInfo)
                                  == Steinberg::kResultOk
                          && component.getBusInfo (kAudio, kOutput, 0, outputInfo)
                                  == Steinberg::kResultOk
                          && inputInfo.channelCount == 1
                          && outputInfo.channelCount == 1;

    SpeakerArrangement mismatchedInput = SpeakerArr::kMono;
    SpeakerArrangement mismatchedOutput = SpeakerArr::kStereo;
    const auto rejectedMismatch = processor.setBusArrangements (
        &mismatchedInput, 1, &mismatchedOutput, 1) != Steinberg::kResultOk;

    SpeakerArrangement stereoInput = SpeakerArr::kStereo;
    SpeakerArrangement stereoOutput = SpeakerArr::kStereo;
    const auto restoredStereo = processor.setBusArrangements (
        &stereoInput, 1, &stereoOutput, 1) == Steinberg::kResultOk;

    if (! acceptedMono || ! exposedMono)
        std::cerr << "VST3 component did not negotiate one mono input/output bus\n";

    if (! rejectedMismatch)
        std::cerr << "VST3 component accepted mismatched mono/stereo buses\n";

    if (! restoredStereo)
        std::cerr << "VST3 component could not restore its stereo layout\n";

    return acceptedMono && exposedMono && rejectedMismatch && restoredStereo;
}

std::vector<float> renderMode (Steinberg::Vst::IComponent& component,
                               Steinberg::Vst::IAudioProcessor& processor,
                               Steinberg::int32 mode, bool profile = false, bool digitalZero = false,
                               int roomMarker = -1)
{
    using namespace Steinberg;
    using namespace Steinberg::Vst;
    ProcessSetup setup {};
    setup.processMode = mode;
    setup.symbolicSampleSize = kSample32;
    setup.maxSamplesPerBlock = 257;
    setup.sampleRate = 48000;
    component.activateBus (kAudio, kInput, 0, true);
    component.activateBus (kAudio, kOutput, 0, true);
    if (processor.setupProcessing (setup) != kResultOk
        || component.setActive (true) != kResultOk
        || processor.setProcessing (true) != kResultOk)
        throw std::runtime_error ("Could not activate mode comparison");
    std::vector<float> result (profile ? 240000 : static_cast<int> (processor.getLatencySamples()) + 48000);
    std::vector<float> left (257), right (257);
    float* channels[] { left.data(), right.data() };
    AudioBusBuffers bus {};
    bus.numChannels = 2;
    bus.channelBuffers32 = channels;
    double callbackSeconds = 0;
#if DEREVERB_LOCAL_MODEL_SET
    RoomEvents events;
    events.id = roomParameters.change;
#endif
    const auto cpuBegin = std::clock();
    const auto wallBegin = std::chrono::steady_clock::now();
    for (int pos = 0; pos < static_cast<int> (result.size()); pos += 257)
    {
        const auto n = std::min (257, static_cast<int> (result.size()) - pos);
        for (int i = 0; i < n; ++i)
        {
            const auto t = (pos + i) / 48000.0;
            double voice = 0;
            for (int k = 1; k < 24; ++k)
                voice += std::sin (2 * std::numbers::pi * (130 * k * t
                    + 0.15 * std::sin (2 * std::numbers::pi * 2 * t))) / k;
            const auto envelope = std::max (0.0, std::sin (2 * std::numbers::pi * 1.4 * t));
            left[static_cast<std::size_t> (i)] = right[static_cast<std::size_t> (i)]
                = digitalZero ? 0.0f : static_cast<float> (0.12 * voice * envelope * envelope);
        }
        ProcessData data {};
        bus.silenceFlags = 0;
        data.processMode = mode;
        data.symbolicSampleSize = kSample32;
        data.numSamples = n;
        data.numInputs = data.numOutputs = 1;
        data.inputs = data.outputs = &bus;
#if DEREVERB_LOCAL_MODEL_SET
        if (pos <= roomMarker && roomMarker + 1 < pos + n)
        {
            events.points = { { roomMarker - pos, 1. / 255 }, { roomMarker + 1 - pos, 0. } };
            data.inputParameterChanges = &events;
        }
#endif
        const auto callBegin = std::chrono::steady_clock::now();
        const auto status = processor.process (data);
        callbackSeconds += std::chrono::duration<double> (std::chrono::steady_clock::now() - callBegin).count();
        if (status != kResultOk)
            throw std::runtime_error ("VST3 mode comparison processing failed");
        std::copy_n (left.data(), n, result.data() + pos);
        if (profile && mode == kRealtime)
            std::this_thread::sleep_until (wallBegin + std::chrono::duration_cast<std::chrono::steady_clock::duration> (
                std::chrono::duration<double> ((pos + n) / setup.sampleRate)));
    }
    processor.setProcessing (false);
    component.setActive (false);
    if (profile)
    {
        const auto processCpu = static_cast<double> (std::clock() - cpuBegin) / CLOCKS_PER_SEC;
        std::cout << "Profile mode=" << (mode == kRealtime ? "realtime-paced" : mode == kPrefetch ? "prefetch-unpaced" : "offline-unpaced")
                  << " audio_s=" << result.size() / setup.sampleRate
                  << " callback_wall_s=" << callbackSeconds
                  << " process_cpu_s=" << processCpu << '\n';
    }
    return result;
}

bool checkPrefetch (Steinberg::Vst::IComponent& component,
                    Steinberg::Vst::IAudioProcessor& processor)
{
    try
    {
        const auto offline = renderMode (component, processor, Steinberg::Vst::kOffline);
        const auto prefetch = renderMode (component, processor, Steinberg::Vst::kPrefetch);
        double maximumError = 0;
        double maximumOutput = 0;
        for (std::size_t i = 0; i < offline.size(); ++i)
        {
            maximumError = std::max (maximumError, static_cast<double> (std::abs (offline[i] - prefetch[i])));
            maximumOutput = std::max (maximumOutput, static_cast<double> (std::abs (offline[i])));
        }
        std::cout << "Unpaced VST3 prefetch vs offline peak error: " << maximumError
                  << "; offline peak: " << maximumOutput << '\n';
        const auto initialSilence = std::all_of (offline.begin(), offline.begin() + 1000,
                                                [] (float x) { return std::abs (x) < 1e-5f; });
        if (! initialSilence) std::cerr << "Initial latency padding was not silent\n";
        // A denoiser can heavily reject this synthetic harmonic fixture.
        // Still reject a silent/no-op test: output must be nonzero, and the
        // initial scheduler padding must show that processing actually ran.
        return maximumError < 1e-7 && maximumOutput > 1e-7 && initialSilence;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return false;
    }
}

bool checkComponent (Steinberg::IPluginFactory& factory,
                     const Steinberg::PClassInfo2& classInfo, bool profile, bool digitalZero)
{
    void* object = nullptr;

    if (factory.createInstance (classInfo.cid,
                                Steinberg::Vst::IComponent::iid,
                                &object) != Steinberg::kResultOk
        || object == nullptr)
    {
        std::cerr << "Could not create the VST3 audio component\n";
        return false;
    }

    auto* component = static_cast<Steinberg::Vst::IComponent*> (object);

    if (component->initialize (nullptr) != Steinberg::kResultOk)
    {
        std::cerr << "Could not initialize the VST3 audio component\n";
        component->release();
        return false;
    }

    Steinberg::Vst::BusInfo inputInfo {};
    Steinberg::Vst::BusInfo outputInfo {};
    const auto busContractOk = component->getBusCount (Steinberg::Vst::kAudio,
                                      Steinberg::Vst::kInput) == 1
           && component->getBusCount (Steinberg::Vst::kAudio,
                                      Steinberg::Vst::kOutput) == 1
           && component->getBusInfo (Steinberg::Vst::kAudio,
                                     Steinberg::Vst::kInput,
                                     0,
                                     inputInfo) == Steinberg::kResultOk
           && component->getBusInfo (Steinberg::Vst::kAudio,
                                     Steinberg::Vst::kOutput,
                                     0,
                                     outputInfo) == Steinberg::kResultOk
           && inputInfo.channelCount == 2
           && outputInfo.channelCount == 2;
    const auto controllerOk = profile || checkController (factory, *component);
    auto ok = busContractOk && controllerOk;

    if (! busContractOk)
        std::cerr << "Expected one stereo input and one stereo output bus\n";

    void* processorObject = nullptr;
    const auto gotProcessor = component->queryInterface (
        Steinberg::Vst::IAudioProcessor::iid,
        &processorObject) == Steinberg::kResultOk
                           && processorObject != nullptr;
    auto* processor = static_cast<Steinberg::Vst::IAudioProcessor*> (
        processorObject);
    ok = ok && gotProcessor;

    if (! gotProcessor)
        std::cerr << "Component did not expose IAudioProcessor\n";

    if (processor != nullptr)
    {
        ok = checkMonoBusNegotiation (*component, *processor) && ok;

        if (profile)
        {
            const auto offline = renderMode (*component, *processor, Steinberg::Vst::kOffline, true, digitalZero);
            const auto prefetch = renderMode (*component, *processor, Steinberg::Vst::kPrefetch, true, digitalZero);
            const auto realtime = renderMode (*component, *processor, Steinberg::Vst::kRealtime, true, digitalZero);
            double prefetchError = 0, realtimeError = 0;
            for (std::size_t i = 0; i < offline.size(); ++i)
            {
                prefetchError = std::max (prefetchError, static_cast<double> (std::abs (offline[i] - prefetch[i])));
                realtimeError = std::max (realtimeError, static_cast<double> (std::abs (offline[i] - realtime[i])));
            }
            std::cout << "Profile peak differences vs offline: prefetch=" << prefetchError << " realtime=" << realtimeError << '\n';
            processor->release();
            component->terminate();
            component->release();
            return ok;
        }

        Steinberg::Vst::ProcessSetup setup {};
        setup.processMode = Steinberg::Vst::kRealtime;
        setup.symbolicSampleSize = Steinberg::Vst::kSample32;
        setup.maxSamplesPerBlock = 512;
        for (const auto rate : { 48000.0, 44100.0, 96000.0, 192000.0 })
        {
            setup.sampleRate = rate;
            if (processor->setupProcessing (setup) != Steinberg::kResultOk
                || component->setActive (true) != Steinberg::kResultOk)
            {
                std::cerr << "Component could not activate at " << rate << " Hz\n";
                ok = false;
            }
            else
            {
#if DEREVERB_FASTENHANCER_PROTOTYPE
                const auto latency = processor->getLatencySamples();
#if DEREVERB_LOCAL_MODEL_SET
                constexpr int latency48 = 8192;
#else
                constexpr int latency48 = 4096;
#endif
                const auto scaledModelLatency = rate * latency48 / 48000.0;
                const auto processingContractOk = (rate == 48000 ? latency == latency48
                    : latency >= scaledModelLatency && latency < scaledModelLatency + rate * 0.11)
                    && processor->getTailSamples() >= latency + rate * (2.0 + 1024.0 / 48000.0) - 1
                    && processor->getTailSamples() < latency + rate * 3;
#elif DEREVERB_UVR_PROTOTYPE
                const auto latency = processor->getLatencySamples();
                const auto processingContractOk = latency >= rate * 1.67 && latency < rate * 1.75
                                               && processor->getTailSamples() >= latency + rate * 2.22
                                               && processor->getTailSamples() < latency + rate * 2.3;
#else
                const auto latency = processor->getLatencySamples();
                const auto processingContractOk = (rate == 48000 ? latency == 2880
                    : latency > rate * 0.06 && latency < rate * 0.19)
                    && processor->getTailSamples() >= latency + rate * 0.04
                    && processor->getTailSamples() < latency + rate;
#endif
                if (! processingContractOk)
                    std::cerr << "Unexpected VST3 latency/tail at " << rate << " Hz: "
                              << latency << "/" << processor->getTailSamples() << " samples\n";
                ok = processingContractOk && ok;
                component->setActive (false);
            }
        }

        ok = checkPrefetch (*component, *processor) && ok;
#if DEREVERB_LOCAL_MODEL_SET
        if (! roomParameters.change || ! roomParameters.learn || ! roomParameters.filter || ! roomParameters.fastFilter)
        {
            std::cerr << "Auto Learn, Room filter or stepped Room Change VST3 parameter missing\n";
            ok = false;
        }
        else
        {
            constexpr int marker = 46 * 512 + 7;
            const auto plain = renderMode (*component, *processor, Steinberg::Vst::kOffline);
            const auto reset = renderMode (*component, *processor, Steinberg::Vst::kOffline, false, false, marker);
            const auto boundary = 47 * 512 + 8192;
            if (! std::equal (plain.begin(), plain.begin() + boundary, reset.begin())
                || std::equal (plain.begin() + boundary, plain.end(), reset.begin() + boundary))
            {
                std::cerr << "Room automation lost its offset, changed earlier audio or disappeared\n";
                ok = false;
            }
        }
#endif
        processor->release();
    }

    component->terminate();
    component->release();
    return ok;
}
} // namespace

int main (int argc, char** argv)
{
    std::cout << std::unitbuf;
    const auto digitalZero = argc == 3 && std::string (argv[2]) == "--profile-zero";
    const auto profile = digitalZero || (argc == 3 && std::string (argv[2]) == "--profile");
    if (argc != 2 && ! profile)
    {
        std::cerr << "Expected the VST3 module binary path\n";
        return 1;
    }

    constexpr auto expectedName = "DeReverb";
    // The latency and reset checks below describe B in synchronous mode.
    // Ignore the user's local preferences only in this test process.
   #if defined(_WIN32)
    if (! SetEnvironmentVariableW (L"DEREVERB_IGNORE_SETTINGS", L"1")) return 1;
   #else
    if (setenv ("DEREVERB_IGNORE_SETTINGS", "1", 1) != 0) return 1;
   #endif
    Vst3Module module;

    if (! module.open (argv[1]))
    {
        std::cerr << "Could not load the DeReverb VST3 module\n";
        return 1;
    }

    auto* factory = module.createFactory();
    void* factory2Object = nullptr;
    auto ok = factory != nullptr
           && factory->queryInterface (Steinberg::IPluginFactory2::iid,
                                       &factory2Object) == Steinberg::kResultOk
           && factory2Object != nullptr;
    auto* factory2 = static_cast<Steinberg::IPluginFactory2*> (factory2Object);
    std::vector<Steinberg::PClassInfo2> audioClasses;

    if (factory2 != nullptr)
    {
        for (Steinberg::int32 index = 0; index < factory2->countClasses(); ++index)
        {
            Steinberg::PClassInfo2 info {};

            if (factory2->getClassInfo2 (index, &info) == Steinberg::kResultOk
                && std::string (info.category) == kVstAudioEffectClass)
                audioClasses.push_back (info);
        }
    }

    if (audioClasses.size() != 1)
        std::cerr << "Expected exactly one VST3 audio class\n";
    else if (std::string (audioClasses.front().name) != expectedName
             || std::string (audioClasses.front().vendor) != "RusAD")
        std::cerr << "Unexpected VST3 audio class metadata\n";

    ok = ok
      && audioClasses.size() == 1
      && std::string (audioClasses.front().name) == expectedName
      && std::string (audioClasses.front().vendor) == "RusAD"
      && checkComponent (*factory2, audioClasses.front(), profile, digitalZero);

    if (factory2 != nullptr)
        factory2->release();

    if (factory != nullptr)
        factory->release();

    ok = module.close() && ok;

    if (ok)
        std::cout << (profile ? "DeReverb VST3 profile completed\n" : "DeReverb VST3 factory contract passed\n");
    else
        std::cerr << "DeReverb VST3 factory contract failed\n";

    return ok ? 0 : 1;
}
