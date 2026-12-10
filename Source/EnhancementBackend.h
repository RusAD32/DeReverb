#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace dereverb
{
// The scheduler owns host buffering. Backends own model state, transforms and
// model-specific lookahead. A future GPU backend implements this same contract;
// it may advertise a different hop, intrinsic delay and scheduling allowance.
struct BackendInfo
{
    std::string name;
    int sampleRate;
    int hopSize;
    int intrinsicLatency;
    int schedulingAllowance;
    // Output support beyond the nominal signal delay (e.g. deep-filter taps).
    int additionalTail = 0;
    // Preserve the input resampler/FFT phase when a wrapper adds output delay.
    int resamplingPhaseReference = 0;
    // Keep the audio/resampler timeline running through zeros. This backend
    // owns any neural pause/resume policy; the processor must not reset it.
    bool handlesSilenceInternally = false;
};

class EnhancementBackend
{
public:
    virtual ~EnhancementBackend() = default;
    virtual const BackendInfo& info() const noexcept = 0;
    virtual void reset() = 0;
    // Optional exact stream-state copy between instances of the same model.
    // Called on the inference worker, before processing a diverging stereo hop.
    // Returning false disables the dual-mono optimization for this backend.
    virtual bool copyStateFrom (const EnhancementBackend&) { return false; }
    // Called on the worker before crossfading to an asynchronously loaded model.
    virtual bool readyForSelection() { return true; }
    // One mono hop in/out; called only on a worker or during offline rendering.
    // Output has the fixed intrinsicLatency advertised above.
    virtual void processHop (const float* input, float* output) = 0;
};

int defaultInferenceThreads() noexcept;
std::unique_ptr<EnhancementBackend> makeDpdfNet (const void* model, std::size_t bytes, int variant, int threads = 0);
inline std::unique_ptr<EnhancementBackend> makeDpdfNet2 (const void* model, std::size_t bytes, int threads = 0)
{
    return makeDpdfNet (model, bytes, 2, threads);
}
}
