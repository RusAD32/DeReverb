#include "FastEnhancerBackend.h"
#include <onnxruntime_cxx_api.h>
#include <kiss_fftr.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace dereverb
{
namespace
{
constexpr int fftSize = 1024, hop = 320, bins = 513, cacheSize = 72 * 72;
constexpr int ringSize = 4096, latency = 960, tensors = 5;
using Values = std::array<Ort::Value, tensors>;
Values emptyValues()
{
    return { Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr },
             Ort::Value { nullptr }, Ort::Value { nullptr } };
}
Ort::Env& mediumEnvironment()
{
    static Ort::Env environment (ORT_LOGGING_LEVEL_WARNING, "DeReverbMedium");
    static const bool disabled = [&] { environment.DisableTelemetryEvents(); return true; }();
    (void) disabled;
    return environment;
}
class MediumBackend final : public EnhancementBackend
{
public:
    MediumBackend (std::shared_ptr<Ort::Session> shared, int step, SilenceTail tail)
        : session (std::move (shared)), memory (Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault)),
          description { "FastEnhancer Medium step " + std::to_string (step) + " (CPU)", 48000, hop, latency, 4*hop, 2048 },
          silenceTail (std::move (tail))
    {
        description.handlesSilenceInternally = true;
        if (session->GetInputCount() != tensors || session->GetOutputCount() != tensors)
            throw std::runtime_error ("Expected Medium spectrum and four GRU caches");
        Ort::AllocatorWithDefaultOptions allocator;
        for (std::size_t i = 0; i < tensors; ++i)
        {
            const auto expected = i == 0 ? std::vector<int64_t> { 1, bins, 1, 2 } : std::vector<int64_t> { 1, 72, 72 };
            if (session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape() != expected
                || session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape() != expected
                || std::string (session->GetInputNameAllocated (i, allocator).get()) != inputNames[i]
                || std::string (session->GetOutputNameAllocated (i, allocator).get()) != outputNames[i])
                throw std::runtime_error ("Unexpected Medium tensor layout");
        }
        analysis.reset (kiss_fftr_alloc (fftSize, 0, nullptr, nullptr));
        synthesis.reset (kiss_fftr_alloc (fftSize, 1, nullptr, nullptr));
        if (! analysis || ! synthesis) throw std::bad_alloc();
        for (int i = 0; i < fftSize; ++i)
            window[i] = static_cast<float> (.5-.5*std::cos (2*std::numbers::pi*i/fftSize));
        for (auto& value : state) value.resize (cacheSize);
        for (auto& value : nextState) value.resize (cacheSize);
        const std::array<int64_t, 4> specShape { 1, bins, 1, 2 };
        const std::array<int64_t, 3> cacheShape { 1, 72, 72 };
        for (std::size_t bank = 0; bank < 2; ++bank)
        {
            inputs[bank][0] = Ort::Value::CreateTensor<float> (memory, inputSpectrum.data(), inputSpectrum.size(), specShape.data(), specShape.size());
            outputs[bank][0] = Ort::Value::CreateTensor<float> (memory, outputSpectrum.data(), outputSpectrum.size(), specShape.data(), specShape.size());
            for (std::size_t i = 0; i < state.size(); ++i)
            {
                auto& in = bank == 0 ? state[i] : nextState[i];
                auto& out = bank == 0 ? nextState[i] : state[i];
                inputs[bank][i+1] = Ort::Value::CreateTensor<float> (memory, in.data(), cacheSize, cacheShape.data(), cacheShape.size());
                outputs[bank][i+1] = Ort::Value::CreateTensor<float> (memory, out.data(), cacheSize, cacheShape.data(), cacheShape.size());
            }
        }
        reset();
    }
    const BackendInfo& info() const noexcept override { return description; }
    void reset() override
    {
        for (auto& value : state) std::fill (value.begin(), value.end(), 0.f);
        history.fill (0); accumulation.fill (0); weights.fill (0);
        received = nextCenter = 0;
        silentFrames = 0;
    }
    bool copyStateFrom (const EnhancementBackend& other) override
    {
        const auto* source = dynamic_cast<const MediumBackend*> (&other);
        if (! source || source->description.name != description.name) return false;
        for (std::size_t i = 0; i < state.size(); ++i)
            std::copy (source->state[i].begin(), source->state[i].end(), state[i].begin());
        history = source->history; accumulation = source->accumulation; weights = source->weights;
        received = source->received; nextCenter = source->nextCenter;
        silentFrames = source->silentFrames;
        return true;
    }
    void processHop (const float* input, float* output) override
    {
        for (int i = 0; i < hop; ++i) history[static_cast<std::size_t> ((received+i) % ringSize)] = input[i];
        received += hop;
        // Centered STFT uses a 512-sample reflected prefix. With hop 320,
        // some frames overlap three/four windows; a two-hop OLA is insufficient.
        while (nextCenter+fftSize/2 <= received && (nextCenter != 0 || received > fftSize/2))
        {
            for (int i = 0; i < fftSize; ++i)
            {
                auto sample = nextCenter-fftSize/2+i;
                if (sample < 0) sample = -sample;
                time[i] = history[static_cast<std::size_t> (sample % ringSize)]*window[i];
            }
            infer();
            for (int i = 0; i < fftSize; ++i)
            {
                const auto sample = nextCenter-fftSize/2+i;
                if (sample < 0) continue;
                const auto index = static_cast<std::size_t> (sample % ringSize);
                accumulation[index] += time[i]*window[i]/fftSize;
                weights[index] += window[i]*window[i];
            }
            nextCenter += hop;
        }
        const auto first = received-hop-latency;
        for (int i = 0; i < hop; ++i)
        {
            if (first < 0) { output[i] = 0; continue; }
            const auto index = static_cast<std::size_t> ((first+i) % ringSize);
            if (weights[index] < 1e-10f) throw std::runtime_error ("Medium OLA underrun");
            output[i] = accumulation[index]/weights[index];
            accumulation[index] = weights[index] = 0;
            if (! std::isfinite (output[i])) throw std::runtime_error ("Nonfinite Medium output");
        }
    }
private:
    void infer()
    {
        const bool zeroFrame = std::all_of (time.begin(), time.end(), [] (float x) { return x == 0; });
        silentFrames = zeroFrame ? silentFrames + 1 : 0;
        const auto tailMs = silenceTail ? std::max (0, silenceTail()) : 0;
        const auto tailFrames = (static_cast<int64_t> (tailMs) * 48000 + 1000 * hop - 1) / (1000 * hop);
        if (zeroFrame && tailFrames > 0 && silentFrames > tailFrames)
        {
            time.fill (0);
            return;
        }
        kiss_fftr (analysis.get(), time.data(), spectrum.data());
        for (int i = 0; i < bins; ++i) { inputSpectrum[2*i] = spectrum[i].r; inputSpectrum[2*i+1] = spectrum[i].i; }
        session->Run (Ort::RunOptions { nullptr }, inputNames.data(), inputs[tensorBank].data(), tensors,
                      outputNames.data(), outputs[tensorBank].data(), tensors);
        tensorBank ^= 1;
        for (std::size_t i = 0; i < state.size(); ++i) state[i].swap (nextState[i]);
        for (int i = 0; i < bins; ++i) { spectrum[i].r = outputSpectrum[2*i]; spectrum[i].i = outputSpectrum[2*i+1]; }
        kiss_fftri (synthesis.get(), spectrum.data(), time.data());
    }
    struct FftDeleter { void operator() (kiss_fftr_state* value) const { std::free (value); } };
    std::shared_ptr<Ort::Session> session;
    Ort::MemoryInfo memory;
    BackendInfo description;
    SilenceTail silenceTail;
    std::unique_ptr<kiss_fftr_state, FftDeleter> analysis, synthesis;
    std::array<float, fftSize> window {}, time {};
    std::array<float, ringSize> history {}, accumulation {}, weights {};
    std::array<float, bins*2> inputSpectrum {}, outputSpectrum {};
    std::array<kiss_fft_cpx, bins> spectrum {};
    std::array<std::vector<float>, 4> state, nextState;
    int64_t silentFrames = 0;
    std::array<Values, 2> inputs { emptyValues(), emptyValues() }, outputs { emptyValues(), emptyValues() };
    std::size_t tensorBank = 0;
    int64_t received = 0, nextCenter = 0;
    static constexpr std::array<const char*, tensors> inputNames { "spec_in", "cache_in_0", "cache_in_1", "cache_in_2", "cache_in_3" };
    static constexpr std::array<const char*, tensors> outputNames { "spec_out", "cache_out_0", "cache_out_1", "cache_out_2", "cache_out_3" };
};

class AlignedBackend final : public EnhancementBackend
{
public:
    explicit AlignedBackend (std::unique_ptr<EnhancementBackend> core) : backend (std::move (core)), description (backend->info())
    {
        description.hopSize = 512; description.intrinsicLatency = 1536;
        description.schedulingAllowance = 2048; description.additionalTail = 2048;
        description.resamplingPhaseReference = 2560; // Retain the deployed Small input phase.
        chunk.resize (static_cast<std::size_t> (backend->info().hopSize));
        scratch.resize (chunk.size());
        reset();
    }
    const BackendInfo& info() const noexcept override { return description; }
    void reset() override
    {
        backend->reset(); chunkPosition = read = 0;
        count = description.intrinsicLatency-backend->info().intrinsicLatency;
        if (count < 512 || count >= static_cast<int> (fifo.size())-1024) throw std::runtime_error ("Unsupported aligned backend latency");
        write = count; fifo.fill (0); std::fill (chunk.begin(), chunk.end(), 0.f);
    }
    bool copyStateFrom (const EnhancementBackend& other) override
    {
        const auto* source = dynamic_cast<const AlignedBackend*> (&other);
        if (! source || ! backend->copyStateFrom (*source->backend)) return false;
        chunk = source->chunk; fifo = source->fifo; chunkPosition = source->chunkPosition;
        read = source->read; write = source->write; count = source->count;
        return true;
    }
    void processHop (const float* input, float* output) override
    {
        for (int i = 0; i < 512; ++i)
        {
            chunk[static_cast<std::size_t> (chunkPosition++)] = input[i];
            if (chunkPosition != static_cast<int> (chunk.size())) continue;
            backend->processHop (chunk.data(), scratch.data());
            for (auto value : scratch) { fifo[static_cast<std::size_t> (write)] = value; write = (write+1)%4096; }
            count += static_cast<int> (scratch.size()); chunkPosition = 0;
        }
        if (count < 512 || count > 4096) throw std::runtime_error ("Aligned backend FIFO underrun/overflow");
        for (int i = 0; i < 512; ++i) { output[i] = fifo[static_cast<std::size_t> (read)]; read = (read+1)%4096; }
        count -= 512;
    }
private:
    std::unique_ptr<EnhancementBackend> backend;
    BackendInfo description;
    std::vector<float> chunk, scratch;
    std::array<float, 4096> fifo {};
    int chunkPosition = 0, read = 0, write = 0, count = 0;
};
}
FastEnhancerFactory makeMediumEnhancerFactory (const void* model, std::size_t bytes, int step, int threads, SilenceTail tail)
{
    if (threads == 0) threads = defaultInferenceThreads();
    if (threads != 1 && threads != 2 && threads != 4) throw std::runtime_error ("Invalid inference threads");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads (threads); options.SetInterOpNumThreads (1);
    options.SetGraphOptimizationLevel (GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.AddConfigEntry ("session.intra_op.allow_spinning", "0");
    options.AddConfigEntry ("session.inter_op.allow_spinning", "0");
    auto session = std::make_shared<Ort::Session> (mediumEnvironment(), model, bytes, options);
    return [session = std::move (session), step, tail = std::move (tail)] { return std::make_unique<MediumBackend> (session, step, tail); };
}
std::unique_ptr<EnhancementBackend> makeAlignedFastEnhancer (std::unique_ptr<EnhancementBackend> backend)
{
    return std::make_unique<AlignedBackend> (std::move (backend));
}
}
