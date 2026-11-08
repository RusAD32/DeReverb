#pragma once
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

namespace dereverb
{
// Audio thread: bounded SPSC publication only. Formatting, file writes and
// flushes belong to the dedicated consumer. Enable/disable are UI-only calls.
class RealtimeDebugLog final
{
public:
    struct Snapshot
    {
        uint64_t callback = 0, samples = 0, late = 0, dropped = 0, resets = 0;
        int block = 0, channels = 0, model = 0, latency = 0;
        double rate = 0, callbackMs = 0, steadyMs = 0, inferenceLoad = 0, maxHopMs = 0, schedulingMs = 0;
        float cleanDb = 0, reverbDb = 0, strength = 0, outputDb = 0, outputPeak = 0, inputPeak = 0;
        bool cleanEnabled = false, reverbEnabled = false, bypassed = false, offline = false;
        int64_t hostSample = -1;
    };
    ~RealtimeDebugLog() { stop(); }
    bool start (const std::filesystem::path&, const char* build);
    void stop();
    bool isEnabled() const noexcept { return enabled.load (std::memory_order_acquire); }
    // Exactly one producer: processBlock. Never call from parameter listeners.
    void submit (const Snapshot&) noexcept;
private:
    struct Record { Snapshot value; uint64_t generation = 0; unsigned flags = 0; };
    static constexpr uint32_t capacity = 512;
    std::array<Record, capacity> records {};
    alignas(64) std::atomic<uint32_t> write {0}, read {0};
    std::atomic<bool> enabled {false}, stopping {false};
    std::atomic<uint64_t> generation {0}, lost {0};
    // Producer-owned state, including across enable/disable transitions.
    Snapshot previous {}; uint64_t previousGeneration = 0, heartbeatSample = 0;
    std::ofstream stream; std::thread consumer;
    std::mutex waitMutex; std::condition_variable wake;
    void run (uint64_t);
};
}
