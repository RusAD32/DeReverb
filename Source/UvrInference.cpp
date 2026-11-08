#include "UvrInference.h"
#include "UvrBackend.h"
#include "OnnxRuntime.h"
#if DEREVERB_UVR_OPENVINO
#include <openvino/openvino.hpp>
#endif
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace dereverb
{
namespace
{
constexpr int inputSize = 97344, outputSize = 19008;
Ort::Env& environment()
{
    static Ort::Env env = makeOnnxEnvironment (ORT_LOGGING_LEVEL_WARNING, "DeReverb UVR");
    static const auto disabled = [&] { env.DisableTelemetryEvents(); return true; }();
    (void) disabled;
    return env;
}
Ort::SessionOptions options (int threads)
{
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads (threads);
    opts.SetInterOpNumThreads (1);
    opts.SetGraphOptimizationLevel (GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.AddConfigEntry ("session.intra_op.allow_spinning", "0");
    opts.AddConfigEntry ("session.inter_op.allow_spinning", "0");
    return opts;
}
int checkedThreads (int threads)
{
    if (threads == 0) threads = defaultUvrThreads();
    if (threads != 1 && threads != 2 && threads != 4)
        throw std::runtime_error ("Inference threads must be 1, 2 or 4");
    return threads;
}
#if DEREVERB_UVR_OPENVINO
ov::Core& core() { static ov::Core instance; return instance; }
#endif
}

struct UvrInference::Impl
{
    explicit Impl (UvrModelData models, int threads)
#if DEREVERB_UVR_OPENVINO
        : analysis (environment(), models.analysis.data, models.analysis.size, options (1)),
          synthesis (environment(), models.synthesis.data, models.synthesis.size, options (1)),
          network (core().compile_model (
              core().read_model (std::string (static_cast<const char*> (models.mask.data), models.mask.size), ov::Tensor {}),
              "CPU", ov::hint::performance_mode (ov::hint::PerformanceMode::LATENCY),
              ov::num_streams (1), ov::inference_num_threads (threads),
              ov::hint::inference_precision (ov::element::f32), ov::hint::enable_cpu_pinning (false))),
          request (network.create_infer_request())
#else
        : session (environment(), models.mask.data, models.mask.size, options (threads))
#endif
    {
#if DEREVERB_UVR_OPENVINO
        if (analysis.GetInputCount() != 1 || analysis.GetOutputCount() != 5
            || synthesis.GetInputCount() != 6 || synthesis.GetOutputCount() != 1
            || network.input().get_shape() != ov::Shape { 1, 2, 897, 160 }
            || network.output().get_shape() != ov::Shape { 1, 2, 897, 160 })
            throw std::runtime_error ("Unexpected partitioned UVR graph interface");
#else
        if (session.GetInputCount() != 2 || session.GetOutputCount() != 1
            || session.GetInputTypeInfo (0).GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t> { 1, inputSize })
            throw std::runtime_error ("Unexpected UVR waveform graph interface");
#endif
    }

    void run (float* wave, int64_t crop, float* clean)
    {
        const std::array<int64_t,2> waveShape { 1, inputSize }, cleanShape { 1, outputSize };
        const std::array<int64_t,1> cropShape { 1 };
        auto input = Ort::Value::CreateTensor<float> (memory, wave, inputSize, waveShape.data(), 2);
        auto cropTensor = Ort::Value::CreateTensor<int64_t> (memory, &crop, 1, cropShape.data(), 1);
        auto output = Ort::Value::CreateTensor<float> (memory, clean, outputSize, cleanShape.data(), 2);
        const char* outputNames[] { "clean" };
#if DEREVERB_UVR_OPENVINO
        const char* waveNames[] { "wave" };
        const char* analysisNames[] { "features", "spec0", "spec1", "spec2", "spec3" };
        auto spectra = analysis.Run (Ort::RunOptions { nullptr }, waveNames, &input, 1, analysisNames, 5);
        request.set_input_tensor (ov::Tensor (ov::element::f32, { 1, 2, 897, 160 }, spectra[0].GetTensorMutableData<float>()));
        request.infer();
        auto mask = request.get_output_tensor();
        const std::array<int64_t,4> maskShape { 1, 2, 897, 160 };
        std::array<Ort::Value,6> inputs {
            std::move (cropTensor),
            Ort::Value::CreateTensor<float> (memory, mask.data<float>(), mask.get_size(), maskShape.data(), 4),
            std::move (spectra[1]), std::move (spectra[2]), std::move (spectra[3]), std::move (spectra[4])
        };
        const char* names[] { "crop", "mask", "spec0", "spec1", "spec2", "spec3" };
        synthesis.Run (Ort::RunOptions { nullptr }, names, inputs.data(), 6, outputNames, &output, 1);
#else
        std::array<Ort::Value,2> inputs { std::move (input), std::move (cropTensor) };
        const char* names[] { "wave", "crop" };
        session.Run (Ort::RunOptions { nullptr }, names, inputs.data(), 2, outputNames, &output, 1);
#endif
    }

    Ort::MemoryInfo memory { Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault) };
#if DEREVERB_UVR_OPENVINO
    Ort::Session analysis, synthesis;
    ov::CompiledModel network;
    ov::InferRequest request;
#else
    Ort::Session session;
#endif
};

UvrInference::UvrInference (UvrModelData data, int threads) : impl (std::make_unique<Impl> (data, checkedThreads (threads)))
{
#if DEREVERB_UVR_OPENVINO
    // Populate primitive caches before the first realtime deadline. The model
    // is stateless, and inference on zeros does not change stream history.
    std::vector<float> wave (inputSize), clean (outputSize);
    impl->run (wave.data(), 112, clean.data());
#endif
}
UvrInference::~UvrInference() = default;
void UvrInference::run (float* wave, int64_t crop, float* clean) { impl->run (wave, crop, clean); }
const char* uvrRuntimeName() noexcept
{
#if DEREVERB_UVR_OPENVINO
    return "OpenVINO CPU FP32";
#else
    return "ONNX Runtime CPU FP32";
#endif
}
}
