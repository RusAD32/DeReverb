#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace dereverb
{
struct ModelBytes { const void* data = nullptr; std::size_t size = 0; };
struct UvrModelData { ModelBytes analysis, mask, synthesis; };

// CPU-only execution, prepared off the audio thread. No streaming state here.
class UvrInference
{
public:
    UvrInference (UvrModelData, int threads);
    ~UvrInference();
    void run (float* wave, int64_t crop, float* clean);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
const char* uvrRuntimeName() noexcept;
}
