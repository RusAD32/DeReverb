#include "FastEnhancerBackend.h"
#include "OnnxRuntime.h"
#include "RealFFT.h"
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
constexpr int fftSize = 1024, hop = 512, bins = 513, stateSize = 48 * 48;
#if defined(_WIN32)
// Keep runtime teardown outside DllMain, after the last session is released.
struct FastEnhancerRuntime
{
    Ort::Env env = makeOnnxEnvironment (ORT_LOGGING_LEVEL_WARNING, "DeReverbFastEnhancer");
    Ort::Session session { nullptr };
    FastEnhancerRuntime() { env.DisableTelemetryEvents(); }
};
#else
Ort::Env& environment()
{
    static Ort::Env env = makeOnnxEnvironment (ORT_LOGGING_LEVEL_WARNING, "DeReverbFastEnhancer");
    static const bool disabled = [&] { env.DisableTelemetryEvents(); return true; }();
    (void) disabled;
    return env;
}
#endif
Ort::SessionOptions options (int threads)
{
    if (threads == 0) threads = defaultInferenceThreads();
    if (threads != 1 && threads != 2 && threads != 4) throw std::runtime_error ("Invalid inference threads");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads (threads);
    opts.SetInterOpNumThreads (1);
    opts.SetGraphOptimizationLevel (GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.AddConfigEntry ("session.intra_op.allow_spinning", "0");
    opts.AddConfigEntry ("session.inter_op.allow_spinning", "0");
    return opts;
}

class FastEnhancerBackend final : public EnhancementBackend
{
public:
    FastEnhancerBackend (std::shared_ptr<Ort::Session> sharedSession, int step, SilenceTail tail)
        : session (std::move (sharedSession)),
          memory (Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault)),
          description { "FastEnhancer step " + std::to_string (step) + " (CPU)", 48000, hop, hop, 4 * hop, 2 * hop },
          silenceTail (std::move (tail))
    {
        description.handlesSilenceInternally = true;
        if (session->GetInputCount() != 4 || session->GetOutputCount() != 4)
            throw std::runtime_error ("Expected spectrum and three FastEnhancer GRU caches");
        Ort::AllocatorWithDefaultOptions allocator;
        for (std::size_t i = 0; i < 4; ++i)
        {
            const auto expected = i == 0 ? std::vector<int64_t> { 1, bins, 1, 2 }
                                         : std::vector<int64_t> { 1, 48, 48 };
            if (session->GetInputTypeInfo (i).GetTensorTypeAndShapeInfo().GetShape() != expected
                || session->GetOutputTypeInfo (i).GetTensorTypeAndShapeInfo().GetShape() != expected)
                throw std::runtime_error ("Unexpected FastEnhancer tensor shape");
            const auto in = session->GetInputNameAllocated (i, allocator);
            const auto out = session->GetOutputNameAllocated (i, allocator);
            if (std::string (in.get()) != inputNames[i] || std::string (out.get()) != outputNames[i])
                throw std::runtime_error ("Unexpected FastEnhancer tensor names");
        }
        fft = std::make_unique<RealFFT> (fftSize);
        for (int i = 0; i < fftSize; ++i)
            window[i] = static_cast<float> (0.5 - 0.5 * std::cos (2.0 * std::numbers::pi * i / fftSize));
        for (int i = 0; i < hop; ++i)
            normalization[i] = window[i] * window[i] + window[i + hop] * window[i + hop];
        for (auto& s : state) s.resize (stateSize);
        for (auto& s : nextState) s.resize (stateSize);
        const std::array<int64_t, 4> specShape { 1, bins, 1, 2 };
        const std::array<int64_t, 3> cacheShape { 1, 48, 48 };
        for (std::size_t bank = 0; bank < 2; ++bank)
        {
            const auto offset = bank * 4;
            boundInputs[offset] = Ort::Value::CreateTensor<float> (memory, inputSpectrum.data(), inputSpectrum.size(), specShape.data(), specShape.size());
            boundOutputs[offset] = Ort::Value::CreateTensor<float> (memory, outputSpectrum.data(), outputSpectrum.size(), specShape.data(), specShape.size());
            for (std::size_t i = 0; i < state.size(); ++i)
            {
                auto& in = bank == 0 ? state[i] : nextState[i];
                auto& out = bank == 0 ? nextState[i] : state[i];
                boundInputs[offset+i+1] = Ort::Value::CreateTensor<float> (memory, in.data(), stateSize, cacheShape.data(), cacheShape.size());
                boundOutputs[offset+i+1] = Ort::Value::CreateTensor<float> (memory, out.data(), stateSize, cacheShape.data(), cacheShape.size());
            }
        }
        reset();
    }
    const BackendInfo& info() const noexcept override { return description; }
    void reset() override
    {
        for (auto& s : state) std::fill (s.begin(), s.end(), 0.0f);
        previous.fill (0);
        overlap.fill (0);
        started = primed = false;
        silentFrames = 0;
    }
    bool copyStateFrom (const EnhancementBackend& source) override
    {
        const auto* other = dynamic_cast<const FastEnhancerBackend*> (&source);
        if (! other || description.name != other->description.name) return false;
        for (std::size_t i = 0; i < state.size(); ++i)
            std::copy (other->state[i].begin(), other->state[i].end(), state[i].begin());
        previous = other->previous;
        overlap = other->overlap;
        started = other->started;
        primed = other->primed;
        silentFrames = other->silentFrames;
        return true;
    }
    void processHop (const float* input, float* output) override
    {
        if (! started)
        {
            std::copy_n (input, hop, previous.begin());
            std::fill_n (output, hop, 0.0f);
            started = true;
            return;
        }
        if (! primed)
        {
            // Reproduce torch.stft(center=True, pad_mode="reflect") exactly
            // at startup. x[512] is available when the second hop arrives.
            for (int i = 0; i < hop; ++i)
            {
                time[i] = (i == 0 ? input[0] : previous[hop - i]) * window[i];
                time[i + hop] = previous[i] * window[i + hop];
            }
            infer();
            for (int i = 0; i < hop; ++i) overlap[i] = time[i + hop] * window[i + hop] / fftSize;
            primed = true;
        }
        for (int i = 0; i < hop; ++i)
        {
            time[i] = previous[i] * window[i];
            time[i + hop] = input[i] * window[i + hop];
        }
        std::copy_n (input, hop, previous.begin());
        infer();
        for (int i = 0; i < hop; ++i)
        {
            output[i] = (overlap[i] + time[i] * window[i] / fftSize) / normalization[i];
            overlap[i] = time[i + hop] * window[i + hop] / fftSize;
            if (! std::isfinite (output[i])) throw std::runtime_error ("Non-finite FastEnhancer output");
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
            // Keep the existing GRU state. Only neural inference is paused;
            // processHop still advances analysis history and overlap-add.
            time.fill (0);
            return;
        }
        fft->forward (time.data(), spectrum.data());
        for (int i = 0; i < bins; ++i)
        {
            inputSpectrum[2 * i] = spectrum[i].r;
            inputSpectrum[2 * i + 1] = spectrum[i].i;
        }
        session->Run (Ort::RunOptions { nullptr }, inputNames.data(), boundInputs.data() + tensorBank * 4, 4,
                     outputNames.data(), boundOutputs.data() + tensorBank * 4, 4);
        tensorBank ^= 1;
        for (std::size_t i = 0; i < state.size(); ++i) state[i].swap (nextState[i]);
        for (int i = 0; i < bins; ++i)
        {
            spectrum[i].r = outputSpectrum[2 * i];
            spectrum[i].i = outputSpectrum[2 * i + 1];
        }
        fft->inverse (spectrum.data(), time.data());
    }
    std::shared_ptr<Ort::Session> session;
    Ort::MemoryInfo memory;
    BackendInfo description;
    SilenceTail silenceTail;
    std::unique_ptr<RealFFT> fft;
    std::array<float, fftSize> window {}, time {};
    std::array<float, hop> previous {}, overlap {}, normalization {};
    std::array<float, bins * 2> inputSpectrum {}, outputSpectrum {};
    std::array<RealFFT::Complex, bins> spectrum {};
    std::array<std::vector<float>, 3> state, nextState;
    int64_t silentFrames = 0;
    std::array<Ort::Value, 8> boundInputs { Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr } };
    std::array<Ort::Value, 8> boundOutputs { Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr }, Ort::Value { nullptr } };
    std::size_t tensorBank = 0;
    bool started = false, primed = false;
    static constexpr std::array<const char*, 4> inputNames { "spec_in", "cache_in_0", "cache_in_1", "cache_in_2" };
    static constexpr std::array<const char*, 4> outputNames { "spec_out", "cache_out_0", "cache_out_1", "cache_out_2" };
};
}
std::unique_ptr<EnhancementBackend> makeFastEnhancer (const void* model, std::size_t bytes, int step, int threads, SilenceTail tail)
{
    return makeFastEnhancerFactory (model, bytes, step, threads, std::move (tail))();
}
FastEnhancerFactory makeFastEnhancerFactory (const void* model, std::size_t bytes, int step, int threads, SilenceTail tail)
{
#if defined(_WIN32)
    auto runtime = std::make_shared<FastEnhancerRuntime>();
    runtime->session = Ort::Session (runtime->env, model, bytes, options (threads));
    auto session = std::shared_ptr<Ort::Session> (runtime, &runtime->session);
#else
    auto session = std::make_shared<Ort::Session> (environment(), model, bytes, options (threads));
#endif
    return [session = std::move (session), step, tail = std::move (tail)]
    {
        return std::make_unique<FastEnhancerBackend> (session, step, tail);
    };
}
}
