#include "UvrBackend.h"
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace dereverb
{
namespace
{
constexpr int frame = 576, block = 32 * frame, hop = 4 * frame, margin = 5 * frame;
constexpr int inputSize = 159 * frame + 2 * margin;
constexpr int outputSize = block + frame;
constexpr int intrinsic = 3 * block;

Ort::Env& environment()
{
    static Ort::Env env (ORT_LOGGING_LEVEL_WARNING, "DeReverb UVR");
    static const auto disabled = [&] { env.DisableTelemetryEvents(); return true; }();
    (void) disabled;
    return env;
}

Ort::SessionOptions options (int threads)
{
    if (threads == 0) threads = DEREVERB_UVR_THREADS;
    if (threads != 1 && threads != 2 && threads != 4)
        throw std::runtime_error ("Inference threads must be 1, 2 or 4");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads (threads);
    opts.SetInterOpNumThreads (1);
    opts.SetGraphOptimizationLevel (GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.AddConfigEntry ("session.intra_op.allow_spinning", "0");
    opts.AddConfigEntry ("session.inter_op.allow_spinning", "0");
    return opts;
}

class UvrBackend final : public EnhancementBackend
{
public:
    UvrBackend (const void* model, std::size_t bytes, std::function<int()> selection, int threads)
        : session (environment(), model, bytes, options (threads)),
          memory (Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault)),
          selected (std::move (selection)), history (10 * block), wave (inputSize), prediction (outputSize), previousTail (frame), cleanBlock (block)
    {
        if (session.GetInputCount() != 2 || session.GetOutputCount() != 1)
            throw std::runtime_error ("Unexpected UVR waveform graph interface");
        const std::vector<int64_t> expected { 1, inputSize };
        if (session.GetInputTypeInfo (0).GetTensorTypeAndShapeInfo().GetShape() != expected)
            throw std::runtime_error ("Unexpected UVR waveform window size");
        description = { "UVR De-Reverb 44.1 kHz (CPU A/B)", 44100, hop,
                        intrinsic, block, 160 * frame + 2 * margin };
        reset();
    }

    const BackendInfo& info() const noexcept override { return description; }

    void reset() override
    {
        std::fill (history.begin(), history.end(), 0.0f);
        std::fill (previousTail.begin(), previousTail.end(), 0.0f);
        std::fill (cleanBlock.begin(), cleanBlock.end(), 0.0f);
        inputEnd = 0;
        hasPrevious = false;
    }

    bool copyStateFrom (const EnhancementBackend& source) override
    {
        const auto* other = dynamic_cast<const UvrBackend*> (&source);
        if (! other) return false;
        history = other->history;
        previousTail = other->previousTail;
        cleanBlock = other->cleanBlock;
        inputEnd = other->inputEnd;
        hasPrevious = other->hasPrevious;
        return true;
    }

    void processHop (const float* input, float* output) override
    {
        for (int i = 0; i < hop; ++i)
            history[static_cast<std::size_t> ((inputEnd + i) % static_cast<int64_t> (history.size()))] = input[i];
        inputEnd += hop;
        const auto target = inputEnd - hop - intrinsic;
        if (target < 0)
        {
            std::fill_n (output, hop, 0.0f);
            return;
        }
        // Smaller scheduler packets expose a complete window before its
        // playback deadline. Inference still runs once per 32 output frames.
        const int offset = static_cast<int> (target % block);
        if (offset != 0)
        {
            std::copy_n (cleanBlock.data() + offset, hop, output);
            return;
        }
        int64_t crop = selected() == 0 ? 112 : 64;
        const auto start = target - crop * frame - margin;
        bool nonzero = false;
        for (int i = 0; i < inputSize; ++i)
        {
            const auto index = start + i;
            if (index >= inputEnd || (index >= 0 && index < inputEnd - static_cast<int64_t> (history.size())))
                throw std::runtime_error ("UVR audio history/latency accounting failed");
            const auto value = index < 0 ? 0.0f : history[static_cast<std::size_t> (index % static_cast<int64_t> (history.size()))];
            wave[static_cast<std::size_t> (i)] = value;
            nonzero = nonzero || value != 0.0f;
        }
        if (nonzero)
        {
            const std::array<int64_t, 2> inputShape { 1, inputSize }, outputShape { 1, outputSize };
            const std::array<int64_t, 1> cropShape { 1 };
            std::array<Ort::Value, 2> inputs {
                Ort::Value::CreateTensor<float> (memory, wave.data(), wave.size(), inputShape.data(), 2),
                Ort::Value::CreateTensor<int64_t> (memory, &crop, 1, cropShape.data(), 1)
            };
            auto result = Ort::Value::CreateTensor<float> (memory, prediction.data(), prediction.size(), outputShape.data(), 2);
            const char* names[] { "wave", "crop" };
            const char* outNames[] { "clean" };
            session.Run (Ort::RunOptions { nullptr }, names, inputs.data(), 2, outNames, &result, 1);
        }
        else std::fill (prediction.begin(), prediction.end(), 0.0f);
        for (int i = 0; i < outputSize; ++i)
            if (! std::isfinite (prediction[static_cast<std::size_t> (i)]))
                throw std::runtime_error ("Non-finite UVR model output");
        std::copy_n (prediction.data(), block, cleanBlock.data());
        // One-frame waveform overlap joins successive estimates (also when the
        // selection changes). Previous tail is aligned to this block's head.
        if (hasPrevious)
            for (int i = 0; i < frame; ++i)
            {
                const auto alpha = static_cast<float> (i + 1) / static_cast<float> (frame);
                cleanBlock[static_cast<std::size_t> (i)] = previousTail[static_cast<std::size_t> (i)] * (1.0f - alpha) + cleanBlock[static_cast<std::size_t> (i)] * alpha;
            }
        std::copy_n (prediction.data() + block, frame, previousTail.data());
        hasPrevious = true;
        std::copy_n (cleanBlock.data(), hop, output);
    }

private:
    Ort::Session session;
    Ort::MemoryInfo memory;
    BackendInfo description;
    std::function<int()> selected;
    std::vector<float> history, wave, prediction, previousTail, cleanBlock;
    int64_t inputEnd = 0;
    bool hasPrevious = false;
};
}

int defaultUvrThreads() noexcept { return DEREVERB_UVR_THREADS; }

std::unique_ptr<EnhancementBackend> makeUvr (const void* model, std::size_t bytes,
                                           std::function<int()> mode, int threads)
{
    return std::make_unique<UvrBackend> (model, bytes, std::move (mode), threads);
}
}
