#include "DpdfNetBackend.h"
#include "HostRateEngine.h"
#if !DEREVERB_FASTENHANCER_PROTOTYPE
#include <DeReverbModel.h>
#endif
#if DEREVERB_FASTENHANCER_PROTOTYPE
#include "FastEnhancerModelFactory.h"
#endif
#if DEREVERB_UVR_PROTOTYPE
#include <DeReverbUvrModel.h>
#include "UvrModelFactory.h"
#endif
#include <juce_audio_formats/juce_audio_formats.h>
#include <chrono>
#include <iostream>
#include <thread>
#include <ctime>

namespace
{
// Benchmark/reference wrapper: preserve independent processing even for equal
// input channels, so optimized state forks can be checked against the old path.
class IndependentBackend final : public dereverb::EnhancementBackend
{
public:
    explicit IndependentBackend (std::unique_ptr<dereverb::EnhancementBackend> p) : backend (std::move (p)) {}
    const dereverb::BackendInfo& info() const noexcept override { return backend->info(); }
    void reset() override { backend->reset(); }
    void processHop (const float* input, float* output) override { backend->processHop (input, output); }
private:
    std::unique_ptr<dereverb::EnhancementBackend> backend;
};
}

int main (int argc, char** argv)
{
    try
    {
        if (argc < 3) throw std::runtime_error ("Usage: DeReverbRender input.wav output.wav [block-size=257] [realtime=0] [strength=1] [model=130|120|115|75, or 95|118|12 on GPU Test] [clean-gain=1] [reverb-gain=0] [force-independent=0] [threads=build-default] [float-output=0] [provider=cpu|cuda_legacy|cuda|cuda_folded|tensorrt|coreml|coreml_legacy]");
        const auto blockSize = argc > 3 ? std::stoi (argv[3]) : 257;
        const bool realtime = argc > 4 && std::stoi (argv[4]) != 0;
        const float strength = argc > 5 ? std::stof (argv[5]) : 1.0f;
        const int variant = argc > 6 ? std::stoi (argv[6]) :
#if DEREVERB_LOCAL_MODEL_SET
            120;
#elif DEREVERB_FASTENHANCER_PROTOTYPE
            95;
#elif DEREVERB_UVR_PROTOTYPE
            112;
#else
            2;
#endif
        const float clean = argc > 7 ? std::stof (argv[7]) : 1.0f;
        const float reverb = argc > 8 ? std::stof (argv[8]) : 0.0f;
        const bool independent = argc > 9 && std::stoi (argv[9]) != 0;
        const int threads = argc > 10 ? std::stoi (argv[10]) : 0;
        const bool floatOutput = argc > 11 && std::stoi (argv[11]) != 0;
        const std::string provider=argc>12?argv[12]:"cpu";
        if (! std::isfinite (clean) || ! std::isfinite (reverb) || clean < 0 || reverb < 0)
            throw std::runtime_error ("Stem gains must be finite and non-negative");
#if DEREVERB_FASTENHANCER_PROTOTYPE
#if DEREVERB_LOCAL_MODEL_SET
        const auto modelMode=variant==130 ? 2 : variant==120 ? 0 : variant==115 ? 1 : variant==75 ? 3 : -1;
#else
        const auto modelMode=variant==95 || variant==130 ? 1 : variant==118 ? 0 :
                             -1;
#endif
        if(modelMode<0) throw std::runtime_error("Unknown model for this build");
#elif ! DEREVERB_UVR_PROTOTYPE
        if (variant != 2 && variant != 8) throw std::runtime_error ("This build only includes models 2 and 8");
#endif
#if !DEREVERB_FASTENHANCER_PROTOTYPE
        if (variant != 2 && variant != 8 && variant != 112 && variant != 64)
            throw std::runtime_error ("Unknown model variant");
#endif
        if (blockSize < 1 || blockSize > 65536) throw std::runtime_error ("Invalid block size");
        juce::AudioFormatManager formats; formats.registerBasicFormats();
        const auto inputFile = juce::File::getCurrentWorkingDirectory().getChildFile (argv[1]);
        const auto outputFile = juce::File::getCurrentWorkingDirectory().getChildFile (argv[2]);
        std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (inputFile));
        if (! reader || ! dereverb::HostRateEngine::supportsSampleRate (reader->sampleRate) || reader->numChannels < 1 || reader->numChannels > 2)
            throw std::runtime_error ("Input must be a mono/stereo WAV at a supported session rate");
        const auto sampleRate = reader->sampleRate;
        const auto count = static_cast<int> (reader->lengthInSamples);
        const auto channels = static_cast<int> (reader->numChannels);
#if DEREVERB_FASTENHANCER_PROTOTYPE
        dereverb::FastEnhancerFactory fastFactory;
        if (modelMode >= 0)
        {
            if(provider=="cpu"
              )fastFactory=dereverb::makeEmbeddedFastEnhancerModelFactory(modelMode,threads);
            else {
                if(provider!="cuda" && provider!="cuda_legacy" && provider!="cuda_folded" && provider!="tensorrt" && provider!="coreml" && provider!="coreml_legacy")
                    throw std::runtime_error("Unknown render provider");
                dereverb::TcnGpuOptions options;options.preparedCoreML=provider!="coreml_legacy";options.residentState=provider!="cuda_legacy" && provider!="cuda_folded";
                auto gpuFactory=dereverb::makeEmbeddedGpuTcnFactory(modelMode,provider=="tensorrt"?dereverb::GpuProvider::tensorRT:provider.rfind("coreml",0)==0?dereverb::GpuProvider::coreML:dereverb::GpuProvider::cuda,
                    threads,{},options,provider=="cuda_folded");
                fastFactory=std::move(gpuFactory);
            }
        }
#endif
        dereverb::HostRateEngine engine ([=]() -> std::unique_ptr<dereverb::EnhancementBackend>
        {
            std::unique_ptr<dereverb::EnhancementBackend> backend;
#if DEREVERB_FASTENHANCER_PROTOTYPE
            if (modelMode >= 0)
                backend = fastFactory();
            else throw std::runtime_error("Invalid model");
#else
#if DEREVERB_UVR_PROTOTYPE
            if (variant == 112 || variant == 64)
                backend = dereverb::makeEmbeddedUvr ([variant] { return variant == 112 ? 0 : 1; }, threads);
            else
#endif
            backend = variant == 2
                ? dereverb::makeDpdfNet2 (DeReverbModel::dpdfnet2_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet2_48khz_hr_onnxSize), threads)
                : dereverb::makeDpdfNet (DeReverbModel::dpdfnet8_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet8_48khz_hr_onnxSize), 8, threads);
#endif
            if (independent) return std::make_unique<IndependentBackend> (std::move (backend));
            return backend;
        }, channels, sampleRate, realtime, blockSize);
        juce::AudioBuffer<float> data (channels, count + engine.latencySamples());
        data.clear(); reader->read (&data, 0, count, 0, true, true);
        const auto begin = std::chrono::steady_clock::now();
        const auto cpuBegin = std::clock();
        for (int pos = 0; pos < data.getNumSamples(); pos += blockSize)
        {
            const auto n = std::min (blockSize, data.getNumSamples() - pos);
            float* pointers[2] { data.getWritePointer (0, pos), channels == 2 ? data.getWritePointer (1, pos) : nullptr };
            engine.process (pointers, n, strength, 1.0f, ! realtime, clean, reverb);
            if (realtime)
                std::this_thread::sleep_until (begin + std::chrono::duration_cast<std::chrono::steady_clock::duration> (
                    std::chrono::duration<double> ((pos + n) / sampleRate)));
        }
        const auto elapsed = std::chrono::duration<double> (std::chrono::steady_clock::now() - begin).count();
        const auto processCpu = static_cast<double> (std::clock() - cpuBegin) / CLOCKS_PER_SEC;
        if (engine.hasFailed()) throw std::runtime_error (engine.error());
        outputFile.deleteFile();
        std::unique_ptr<juce::OutputStream> stream = outputFile.createOutputStream();
        juce::WavAudioFormat wav;
        auto writer = wav.createWriterFor (stream, juce::AudioFormatWriterOptions()
            .withSampleRate (sampleRate).withNumChannels (channels).withBitsPerSample (floatOutput ? 32 : 24)
            .withSampleFormat (floatOutput ? juce::AudioFormatWriterOptions::SampleFormat::floatingPoint
                                          : juce::AudioFormatWriterOptions::SampleFormat::automatic));
        if (! writer) throw std::runtime_error ("Cannot write output WAV");
        if (! writer->writeFromAudioSampleBuffer (data, engine.latencySamples(), count))
            throw std::runtime_error ("Failed while writing output WAV");
        std::cout << "{\"seconds\":" << elapsed << ",\"channels\":" << channels
                  << ",\"process_cpu_seconds\":" << processCpu
                  << ",\"inference_threads\":" << (threads == 0 ?
#if DEREVERB_UVR_PROTOTYPE
                      ((variant == 112 || variant == 64) ? dereverb::defaultUvrThreads() : dereverb::defaultInferenceThreads())
#else
                      dereverb::defaultInferenceThreads()
#endif
                     : threads)
                  << ",\"sample_rate\":" << sampleRate
                  << ",\"latency_samples\":" << engine.latencySamples()
                  << ",\"tail_samples\":" << engine.tailSamples()
                  << ",\"cpu_load\":" << engine.cpuLoad()
                  << ",\"max_hop_ms\":" << engine.maxHopMilliseconds()
                  << ",\"missed_hops\":" << engine.missedDeadlines()
                  << ",\"dropped_hops\":" << engine.droppedInputs() << "}\n";
        return engine.missedDeadlines() == 0 && engine.droppedInputs() == 0 ? 0 : 2;
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
