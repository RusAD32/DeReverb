#pragma once

#include "EnhancementBackend.h"
#include "SignalMeters.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace dereverb
{
static_assert (std::atomic<uint32_t>::is_always_lock_free);
static_assert (std::atomic<uint64_t>::is_always_lock_free);
static_assert (std::atomic<double>::is_always_lock_free);
class StreamingEngine final
{
public:
    using Factory = std::function<std::unique_ptr<EnhancementBackend>()>;
    StreamingEngine (Factory factory, int channels, bool startWorker = true,
                     int maximumBlockSamples = 0, int minimumSchedulingSamples = 0,
                     bool synchronous = false);
    ~StreamingEngine();
    StreamingEngine (const StreamingEngine&) = delete;
    StreamingEngine& operator= (const StreamingEngine&) = delete;

    void process (float* const* audio, int samples, float strength, float gain,
                  bool offline, float cleanLevel = 1.0f, float reverbLevel = 0.0f,
                  SignalPeaks* peaks = nullptr) noexcept;
    int latencySamples() const noexcept { return latency; }
    int hopSize() const noexcept { return hop; }
    const BackendInfo& backendInfo() const noexcept { return backends.front()->info(); }
    double cpuLoad() const noexcept { return load.load(); }
    double maxHopMilliseconds() const noexcept { return maxHopMs.load(); }
    uint64_t missedDeadlines() const noexcept { return misses.load(); }
    uint64_t droppedInputs() const noexcept { return drops.load(); }
    bool hasFailed() const noexcept { return failed.load(); }
    std::string error() const;
    void requestReset() noexcept { resetRequests.fetch_add (1, std::memory_order_release); }

private:
    struct Packet
    {
        int64_t sequence = 0;
        uint64_t epoch = 0;
        std::vector<float> audio;
    };
    // The audio callback owns both ends in Sync mode. Otherwise the worker
    // and offline callback serialize access to the inference side.
    struct Queue
    {
        explicit Queue (int valuesPerPacket, int minimumPackets);
        Packet* beginWrite() noexcept;
        void endWrite() noexcept;
        Packet* beginRead() noexcept;
        void endRead() noexcept;
        const uint32_t capacity;
        std::vector<Packet> packets;
        alignas (64) std::atomic<uint32_t> write { 0 };
        alignas (64) std::atomic<uint32_t> read { 0 };
    };

    void processPending();
    void wakeWorker() noexcept;
    void selectOutput (bool offline) noexcept;
    std::vector<std::unique_ptr<EnhancementBackend>> backends;
    const bool synchronous;
    int channelCount, hop, latency, paddingHops;
    Queue inputQueue, outputQueue;
    std::vector<float> inputHop, outputHop, dryDelay;
    // Only used at a missing-output transition. On-time output is untouched.
    std::vector<float> lastCorrection, transitionAnchor;
    int transitionRemaining = 0;
    const int transitionSamples;
    bool haveReachedOutputTimeline = false;
    int hopPosition = 0, dryPosition = 0;
    int64_t timelineHop = 0, nextWorkerSequence = 0;
    uint64_t audioEpoch = 0, workerEpoch = 0;
    std::atomic<uint64_t> resetRequests { 0 };
    bool validOutput = false;
    bool dualMonoLinked = false;
    float smoothedStrength = 1.0f, smoothedGain = 1.0f;
    float smoothedClean = 1.0f, smoothedReverb = 0.0f;
    std::atomic<bool> stopping { false }, failed { false };
    std::atomic<uint64_t> workGeneration { 0 };
    std::atomic<uint64_t> misses { 0 }, drops { 0 };
    std::atomic<double> load { 0.0 }, maxHopMs { 0.0 };
    mutable std::mutex processingMutex, errorMutex;
    std::string errorMessage;
    std::thread worker;
};
}
