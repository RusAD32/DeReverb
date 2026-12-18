// Run independent plug-in processors in the same process, with a different
// 12-second 48 kHz mono float32 input per channel. No host or sound card needed.
#include "PluginProcessor.h"
#include <algorithm>
#include <barrier>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <thread>

namespace
{
using Clock = std::chrono::steady_clock;
constexpr int rate = 48000, count = rate * 12;
double seconds (Clock::duration d) { return std::chrono::duration<double> (d).count(); }
void check (bool ok, const std::string& msg) { if (! ok) throw std::runtime_error (msg); }
double cpuTime() { return double (std::clock()) / CLOCKS_PER_SEC; }

struct Track
{
    DeReverbProcessor plugin;
    juce::AudioBuffer<float> data;
    juce::MidiBuffer midi;
    std::vector<double> calls;
    int delay = 0;
    void prepare (int first, int slot, bool device, bool live, int block, int channels, bool linked)
    {
        auto layout = plugin.getBusesLayout();
        layout.inputBuses.set (0, channels == 1 ? juce::AudioChannelSet::mono() : juce::AudioChannelSet::stereo());
        layout.outputBuses.set (0, layout.inputBuses[0]);
        check (plugin.setBusesLayout (layout), "Layout rejected");
        auto set = [&] (const char* id, float value)
        {
            auto* p = plugin.parameters.getParameter (id);
            p->setValueNotifyingHost (p->convertTo0to1 (value));
        };
        set ("mode", float (dereverb::modelChoiceForSlot (slot)));
        set (slot == 2 ? "fastRoomQuality" : "roomQuality", 2);
        set ("autoLearn", 1);
        set ("syncMode", 1);
        plugin.setNonRealtime (! live);
        plugin.setRateAndBufferSizeDetails (rate, block);
        plugin.prepareToPlay (rate, block);
        check (plugin.isReady() && ! plugin.hasRoomProfile(), "Invalid initial state");
        if (device)
        {
            check (plugin.hasGpuAcceleration(), "No GPU");
            plugin.setGpuEnabled (true);
        }
        delay = plugin.getLatencySamples();
        data.setSize (channels, count + delay);
        data.clear();
        for (int c = 0; c < channels; ++c)
        {
            const auto path = "input/" + std::to_string (first + (linked ? 0 : c)) + ".f32";
            std::ifstream in (path, std::ios::binary);
            check (bool (in.read (reinterpret_cast<char*> (data.getWritePointer (c)), count * sizeof (float))), path);
        }
    }
    void verify (bool device)
    {
        check (plugin.isReady() && plugin.getLatencySamples() == delay, "Processor failed or PDC changed");
        if (device)
            check (plugin.isGpuRequested() && ! plugin.hasGpuFailed() &&
                   plugin.processingInfo()->route == dereverb::GpuController::Route::gpu,
                   plugin.gpuStatus().toStdString());
    }
    void process (int start, int n)
    {
        juce::AudioBuffer<float> chunk (data.getArrayOfWritePointers(), data.getNumChannels(), start, n);
        plugin.processBlock (chunk, midi);
    }
    juce::MemoryBlock state()
    {
        juce::MemoryBlock memory;
        plugin.getStateInformation (memory);
        return memory;
    }
    void save (const std::string& prefix, bool linked)
    {
        if (linked)
            check (std::equal (data.getReadPointer (0) + delay, data.getReadPointer (0) + count + delay, data.getReadPointer (1) + delay),
                   "Dual mono diverged");
        const auto memory = state();
        check (bool (std::ofstream (prefix + ".state", std::ios::binary).write (
               static_cast<const char*> (memory.getData()), std::streamsize (memory.getSize()))), "State write failed");
        for (int c = 0; c < data.getNumChannels(); ++c)
        {
            const auto* samples = data.getReadPointer (c) + delay;
            check (std::all_of (samples, samples + count, [] (float x) { return std::isfinite (x); }), "Invalid audio");
            check (bool (std::ofstream (prefix + "." + std::to_string (c) + ".f32", std::ios::binary).write (
                   reinterpret_cast<const char*> (samples), count * sizeof (float))), "Audio write failed");
        }
    }
};
}

int main (int argc, char** argv) try
{
    check (argc == 9, "usage: benchmark A|B|C|D cpu|gpu parallel|serial|live|isolate tracks mono|dual|stereo block first prefix|-");
    juce::ScopedJuceInitialiser_GUI gui;
    const auto model = std::string (argv[1]), mode = std::string (argv[3]), layout = std::string (argv[5]);
    const bool device = std::string (argv[2]) == "gpu", live = mode == "live", linked = layout == "dual";
    const int tracks = std::stoi (argv[4]), channels = layout == "mono" ? 1 : 2;
    const int block = std::stoi (argv[6]), first = std::stoi (argv[7]);
    const std::string prefix = argv[8];
    const int slot = model == "A" ? 2 : model == "B" ? 0 : model == "C" ? 1 : 3;
    check (model.size() == 1 && model[0] >= 'A' && model[0] <= 'D', "Invalid model");
    check (device || std::string (argv[2]) == "cpu", "Invalid device");
    check (linked || layout == "mono" || layout == "stereo", "Invalid layout");
    const bool isolate = mode == "isolate";
    check (mode == "parallel" || mode == "serial" || live || isolate, "Invalid mode");
    check (tracks > 0 && tracks <= 32 && block > 0 && block <= 8192 && first >= 0, "Invalid sizes");
    check (! isolate || tracks >= 2, "Isolation test needs two learning instances");
    auto started = Clock::now();
    std::vector<std::unique_ptr<Track>> group;
    for (int i = 0; i < tracks; ++i)
    {
        auto track = std::make_unique<Track>();
        track->prepare (first + i * (linked ? 1 : channels), slot, device, live, block, channels, linked);
        group.push_back (std::move (track));
    }
    for (auto& t : group)
    {
        for (int j = 0; j < 6000 && t->plugin.isGpuLoading(); ++j) std::this_thread::sleep_for (std::chrono::milliseconds (10));
        t->verify (device);
    }
    const auto setup = seconds (Clock::now() - started);
    const int n = count + group.front()->delay, loops = (n + block - 1) / block;
    const int warm = (6 * rate + block - 1) / block;
    const double duration = double (n - warm * block) / rate;
    for (auto& t : group) t->calls.resize (size_t (loops));
    std::vector<double> batch (size_t (loops), 0.);
    const int workers = mode == "serial" ? 1 : tracks;
    std::barrier gate (workers + 1);
    std::vector<std::thread> pool;
    Clock::time_point begin, middle, end;
    double cpu0 = 0, cpu1 = 0;
    for (int j = 0; j < workers; ++j)
        pool.emplace_back ([&, j]
        {
            gate.arrive_and_wait();
            for (int b = 0; b < loops; ++b)
            {
                if (b == warm || live) gate.arrive_and_wait();
                const int start = b * block;
                for (int k = j; k < tracks; k += workers)
                {
                    auto& t = *group[size_t (k)];
                    auto before = Clock::now();
                    t.process (start, std::min (n - start, block));
                    t.calls[size_t (b)] = seconds (Clock::now() - before);
                }
                if (b + 1 == warm || live) gate.arrive_and_wait();
            }
            gate.arrive_and_wait();
        });
    begin = Clock::now();
    gate.arrive_and_wait();
    bool resetIsolated = true;
    for (int b = 0; b < loops; ++b)
    {
        auto due = begin + std::chrono::duration_cast<Clock::duration> (std::chrono::duration<double> (b * block / double (rate)));
        if (live) std::this_thread::sleep_until (due);
        if (b == warm)
        {
            // Both barriers keep all audio workers quiescent during the edit.
            if (isolate)
            {
                auto& a = group[0]->plugin;
                auto& other = group[1]->plugin;
                const auto before = group[1]->state();
                a.freezeRoom (true);
                resetIsolated = a.isRoomFrozen() && ! other.isRoomFrozen() && before == group[1]->state();
                a.resetRoomMemory();
                resetIsolated &= ! a.hasRoomProfile() && other.hasRoomProfile() && before == group[1]->state();
            }
            middle = Clock::now();
            cpu0 = cpuTime();
        }
        if (b == warm || live) gate.arrive_and_wait();
        if (b + 1 == warm || live) gate.arrive_and_wait();
        if (live) batch[size_t (b)] = seconds (Clock::now() - due);
    }
    gate.arrive_and_wait();
    end = Clock::now();
    cpu1 = cpuTime();
    for (auto& th : pool) th.join();
    check (resetIsolated, "Failed mid-render room isolation check");
    double callback = 0;
    int profiles = 0;
    for (int j = 0; j < tracks; ++j)
    {
        auto& t = *group[size_t (j)];
        t.verify (device);
        profiles += t.plugin.hasRoomProfile();
        for (int b = warm; b < loops; ++b) callback += t.calls[size_t (b)];
        if (prefix != "-") t.save (prefix + std::to_string (first + j * (linked ? 1 : channels)), linked);
    }
    std::sort (batch.begin() + warm, batch.end());
    const auto late = std::count_if (batch.begin() + warm, batch.end(), [block] (double v) { return v > double (block) / rate; });
    std::cout << "RESULT " << model << ' ' << argv[2] << ' ' << mode << ' ' << tracks << ' ' << layout << ' ' << block
              << ' ' << first << ' ' << setup << ' ' << seconds (end - begin) << ' ' << seconds (end - middle) / duration
              << ' ' << (cpu1 - cpu0) / duration << ' ' << callback / tracks / duration
              << ' ' << batch[size_t (warm + (loops - warm) * 99 / 100)] * 1000 << ' ' << batch.back() * 1000
              << ' ' << late << ' ' << loops - warm << ' ' << profiles << ' ' << group.front()->delay << ' '
              << group.front()->plugin.gpuStatus() << std::endl;
    if (tracks >= 2 && !live && !isolate)
    {
        check (profiles == tracks, "Not all tracks learned a profile");
        auto& a = group[0]->plugin;
        auto& b = group[1]->plugin;
        const auto before = group[1]->state();
        a.freezeRoom (true);
        check (a.isRoomFrozen() && ! b.isRoomFrozen() && before == group[1]->state(), "Lock leaked");
        a.resetRoomMemory();
        check (! a.hasRoomProfile() && b.hasRoomProfile() && before == group[1]->state(), "Reset leaked");
    }
    return 0;
}
catch (const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
