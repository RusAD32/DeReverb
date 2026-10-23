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
};

class EnhancementBackend
{
public:
    virtual ~EnhancementBackend() = default;
    virtual const BackendInfo& info() const noexcept = 0;
    virtual void reset() = 0;
    // One mono hop in/out; called only on a worker or during offline rendering.
    // Output has the fixed intrinsicLatency advertised above.
    virtual void processHop (const float* input, float* output) = 0;
};

std::unique_ptr<EnhancementBackend> makeDpdfNet (const void* model, std::size_t bytes, int variant);
inline std::unique_ptr<EnhancementBackend> makeDpdfNet2 (const void* model, std::size_t bytes)
{
    return makeDpdfNet (model, bytes, 2);
}
}
