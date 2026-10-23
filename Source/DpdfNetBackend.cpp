#include "EnhancementBackend.h"

#include <onnxruntime_cxx_api.h>
#include <kiss_fftr.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace dereverb
{
namespace
{
Ort::Env& environment()
{
    static Ort::Env env (ORT_LOGGING_LEVEL_WARNING, "DeReverb");
    static const auto disabled = [&] { env.DisableTelemetryEvents(); return true; }();
    (void) disabled;
    return env;
}

Ort::SessionOptions cpuOptions (int threads)
{
    if (threads == 0) threads = defaultInferenceThreads();
    if (threads != 1 && threads != 2 && threads != 4)
        throw std::runtime_error ("Inference threads must be 1, 2 or 4");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads (threads);
    options.SetInterOpNumThreads (1);
    options.SetExecutionMode (ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel (GraphOptimizationLevel::ORT_ENABLE_ALL);
    // Parallelism is within an operator only. Brief spinning avoids a sleep/
    // wake cycle between this graph's many small operators. Stop immediately
    // at Run() completion so idle models/instances do not consume whole cores.
    options.AddConfigEntry ("session.intra_op.allow_spinning", threads > 1 ? "1" : "0");
    options.AddConfigEntry ("session.intra_op.spin_duration_us", "200");
    options.AddConfigEntry ("session.force_spinning_stop", "1");
    options.AddConfigEntry ("session.inter_op.allow_spinning", "0");
    // No GPU execution provider is registered: this is explicitly CPU-only.
    return options;
}

class DpdfNetBackend final : public EnhancementBackend
{
public:
    DpdfNetBackend (const void* model, std::size_t bytes, int variant, int threads)
        : session (environment(), model, bytes, cpuOptions (threads)),
          memory (Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault))
    {
        const auto metadata = session.GetModelMetadata();
        auto text = [&] (const char* key)
        {
            const auto value = metadata.LookupCustomMetadataMapAllocated (key, allocator);
            if (! value) throw std::runtime_error (std::string ("Missing model metadata: ") + key);
            return std::string (value.get());
        };
        if (session.GetInputCount() != 2 || session.GetOutputCount() != 2)
            throw std::runtime_error ("Expected a two-input streaming DPDFNet model");
        const auto shape = session.GetInputTypeInfo (0).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() != 4 || shape[0] != 1 || shape[1] != 1 || shape[3] != 2)
            throw std::runtime_error ("Unexpected DPDFNet spectrum shape");
        bins = static_cast<int> (shape[2]);
        fftSize = (bins - 1) * 2;
        hop = fftSize / 2;
        if (std::stoi (text ("sample_rate")) != 48000 || fftSize != 960)
            throw std::runtime_error ("Only the pinned 48 kHz / 960-point DPDFNet HR models are supported");

        const auto stateSize = std::stoi (text ("state_size"));
        initialState.resize (static_cast<std::size_t> (stateSize), 0.0f);
        const auto erbSize = std::stoi (text ("erb_norm_state_size"));
        const auto specSize = std::stoi (text ("spec_norm_state_size"));
        auto populate = [&] (const char* key, int offset, int count)
        {
            if (offset < 0 || count < 0 || offset + count > stateSize)
                throw std::runtime_error ("Invalid normalization state bounds");
            auto values = text (key);
            std::replace (values.begin(), values.end(), ',', ' ');
            std::istringstream stream (values);
            for (int i = 0; i < count; ++i)
                if (! (stream >> initialState[static_cast<std::size_t> (offset + i)]))
                    throw std::runtime_error ("Invalid normalization state metadata");
        };
        populate ("erb_norm_init", 0, erbSize);
        populate ("spec_norm_init", erbSize, specSize);
        for (std::size_t i = 0; i < 2; ++i)
        {
            inputNames[i] = session.GetInputNameAllocated (i, allocator).get();
            outputNames[i] = session.GetOutputNameAllocated (i, allocator).get();
        }
        // The model delays the spectrum by four hops. Analysis/overlap-add
        // adds one more hop with the previous-hop + current-hop convention.
        // The five-tap deep filter and overlap-add can emit audio beyond the
        // nominal delay. Four hops conservatively include arbitrary hop phase.
        description = { "DPDFNet-" + std::to_string (variant) + " 48 kHz (CPU)", 48000, hop, 5 * hop, 7 * hop, 4 * hop };
        analysis.reset (kiss_fftr_alloc (fftSize, 0, nullptr, nullptr));
        synthesis.reset (kiss_fftr_alloc (fftSize, 1, nullptr, nullptr));
        if (! analysis || ! synthesis) throw std::bad_alloc();
        window.resize (static_cast<std::size_t> (fftSize));
        for (int n = 0; n < fftSize; ++n)
        {
            const auto s = std::sin (std::numbers::pi * (n + 0.5) / fftSize);
            window[static_cast<std::size_t> (n)] = static_cast<float> (std::sin (0.5 * std::numbers::pi * s * s));
        }
        time.resize (static_cast<std::size_t> (fftSize));
        previous.resize (static_cast<std::size_t> (hop));
        overlap.resize (static_cast<std::size_t> (hop));
        spectrum.resize (static_cast<std::size_t> (bins));
        inputSpectrum.resize (static_cast<std::size_t> (bins * 2));
        outputSpectrum.resize (inputSpectrum.size());
        state.resize (initialState.size());
        nextState.resize (initialState.size());
        reset();
    }

    const BackendInfo& info() const noexcept override { return description; }

    void reset() override
    {
        state = initialState;
        std::fill (previous.begin(), previous.end(), 0.0f);
        std::fill (overlap.begin(), overlap.end(), 0.0f);
    }

    bool copyStateFrom (const EnhancementBackend& source) override
    {
        const auto* other = dynamic_cast<const DpdfNetBackend*> (&source);
        if (! other || description.name != other->description.name || state.size() != other->state.size())
            return false;
        std::copy (other->state.begin(), other->state.end(), state.begin());
        std::copy (other->previous.begin(), other->previous.end(), previous.begin());
        std::copy (other->overlap.begin(), other->overlap.end(), overlap.begin());
        return true;
    }

    void processHop (const float* input, float* output) override
    {
        for (int n = 0; n < hop; ++n)
        {
            const auto i = static_cast<std::size_t> (n);
            time[i] = previous[i] * window[i];
            time[i + static_cast<std::size_t> (hop)] = input[n] * window[i + static_cast<std::size_t> (hop)];
            previous[i] = input[n];
        }
        kiss_fftr (analysis.get(), time.data(), spectrum.data());
        for (int f = 0; f < bins; ++f)
        {
            inputSpectrum[static_cast<std::size_t> (2 * f)] = spectrum[static_cast<std::size_t> (f)].r;
            inputSpectrum[static_cast<std::size_t> (2 * f + 1)] = spectrum[static_cast<std::size_t> (f)].i;
        }
        const std::array<int64_t, 4> specShape { 1, 1, bins, 2 };
        const std::array<int64_t, 1> stateShape { static_cast<int64_t> (state.size()) };
        std::array<Ort::Value, 2> inputs {
            Ort::Value::CreateTensor<float> (memory, inputSpectrum.data(), inputSpectrum.size(), specShape.data(), specShape.size()),
            Ort::Value::CreateTensor<float> (memory, state.data(), state.size(), stateShape.data(), stateShape.size())
        };
        std::array<Ort::Value, 2> outputs {
            Ort::Value::CreateTensor<float> (memory, outputSpectrum.data(), outputSpectrum.size(), specShape.data(), specShape.size()),
            Ort::Value::CreateTensor<float> (memory, nextState.data(), nextState.size(), stateShape.data(), stateShape.size())
        };
        const char* inNames[] { inputNames[0].c_str(), inputNames[1].c_str() };
        const char* outNames[] { outputNames[0].c_str(), outputNames[1].c_str() };
        session.Run (Ort::RunOptions { nullptr }, inNames, inputs.data(), 2, outNames, outputs.data(), 2);
        state.swap (nextState);
        for (int f = 0; f < bins; ++f)
        {
            spectrum[static_cast<std::size_t> (f)].r = outputSpectrum[static_cast<std::size_t> (2 * f)];
            spectrum[static_cast<std::size_t> (f)].i = outputSpectrum[static_cast<std::size_t> (2 * f + 1)];
        }
        kiss_fftri (synthesis.get(), spectrum.data(), time.data());
        const auto scale = 1.0f / static_cast<float> (fftSize);
        for (int n = 0; n < hop; ++n)
        {
            const auto i = static_cast<std::size_t> (n);
            output[n] = overlap[i] + time[i] * window[i] * scale;
            overlap[i] = time[i + static_cast<std::size_t> (hop)] * window[i + static_cast<std::size_t> (hop)] * scale;
            if (! std::isfinite (output[n])) throw std::runtime_error ("Non-finite model output");
        }
    }

private:
    struct FftDeleter { void operator() (kiss_fftr_state* p) const { std::free (p); } };
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::Session session;
    Ort::MemoryInfo memory;
    BackendInfo description;
    std::array<std::string, 2> inputNames, outputNames;
    int bins = 0, fftSize = 0, hop = 0;
    std::unique_ptr<kiss_fftr_state, FftDeleter> analysis, synthesis;
    std::vector<float> window, time, previous, overlap, inputSpectrum, outputSpectrum;
    std::vector<float> initialState, state, nextState;
    std::vector<kiss_fft_cpx> spectrum;
};
}

int defaultInferenceThreads() noexcept { return DEREVERB_INFERENCE_THREADS; }

std::unique_ptr<EnhancementBackend> makeDpdfNet (const void* model, std::size_t bytes, int variant, int threads)
{
    return std::make_unique<DpdfNetBackend> (model, bytes, variant, threads);
}
}
