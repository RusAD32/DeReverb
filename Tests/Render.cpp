#include "HostRateEngine.h"
#include <DeReverbModel.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <chrono>
#include <iostream>
#include <thread>

int main (int argc, char** argv)
{
    try
    {
        if (argc < 3) throw std::runtime_error ("Usage: DeReverbRender input.wav output.wav [block-size=257] [realtime=0] [strength=1] [model=2|8] [clean-gain=1] [reverb-gain=0]");
        const auto blockSize = argc > 3 ? std::stoi (argv[3]) : 257;
        const bool realtime = argc > 4 && std::stoi (argv[4]) != 0;
        const float strength = argc > 5 ? std::stof (argv[5]) : 1.0f;
        const int variant = argc > 6 ? std::stoi (argv[6]) : 2;
        const float clean = argc > 7 ? std::stof (argv[7]) : 1.0f;
        const float reverb = argc > 8 ? std::stof (argv[8]) : 0.0f;
        if (! std::isfinite (clean) || ! std::isfinite (reverb) || clean < 0 || reverb < 0)
            throw std::runtime_error ("Stem gains must be finite and non-negative");
        if (variant != 2 && variant != 8) throw std::runtime_error ("Model must be 2 or 8");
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
        dereverb::HostRateEngine engine ([variant]
        {
            return variant == 2
                ? dereverb::makeDpdfNet2 (DeReverbModel::dpdfnet2_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet2_48khz_hr_onnxSize))
                : dereverb::makeDpdfNet (DeReverbModel::dpdfnet8_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet8_48khz_hr_onnxSize), 8);
        }, channels, sampleRate, realtime);
        juce::AudioBuffer<float> data (channels, count + engine.latencySamples());
        data.clear(); reader->read (&data, 0, count, 0, true, true);
        const auto begin = std::chrono::steady_clock::now();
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
        if (engine.hasFailed()) throw std::runtime_error (engine.error());
        outputFile.deleteFile();
        std::unique_ptr<juce::OutputStream> stream = outputFile.createOutputStream();
        juce::WavAudioFormat wav;
        auto writer = wav.createWriterFor (stream, juce::AudioFormatWriterOptions()
            .withSampleRate (sampleRate).withNumChannels (channels).withBitsPerSample (24));
        if (! writer) throw std::runtime_error ("Cannot write output WAV");
        if (! writer->writeFromAudioSampleBuffer (data, engine.latencySamples(), count))
            throw std::runtime_error ("Failed while writing output WAV");
        std::cout << "{\"seconds\":" << elapsed << ",\"channels\":" << channels
                  << ",\"sample_rate\":" << sampleRate
                  << ",\"latency_samples\":" << engine.latencySamples()
                  << ",\"cpu_load\":" << engine.cpuLoad()
                  << ",\"max_hop_ms\":" << engine.maxHopMilliseconds()
                  << ",\"missed_hops\":" << engine.missedDeadlines()
                  << ",\"dropped_hops\":" << engine.droppedInputs() << "}\n";
        return engine.missedDeadlines() == 0 && engine.droppedInputs() == 0 ? 0 : 2;
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
