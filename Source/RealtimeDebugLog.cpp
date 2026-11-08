#include "RealtimeDebugLog.h"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <locale>

namespace dereverb
{
bool RealtimeDebugLog::start (const std::filesystem::path& path, const char* build)
{
    stop();
    try
    {
        stream.open (path, std::ios::out | std::ios::app);
        if (! stream) { stream.clear(); return false; }
        stream.imbue (std::locale::classic()); stream << std::setprecision (10);
        const auto session = generation.fetch_add (1, std::memory_order_acq_rel) + 1;
        stream << "{\"event\":\"start\",\"schema\":1,\"build\":\"" << build
               << "\",\"session\":" << session
               << ",\"audio_samples_recorded\":false,\"transition_ms\":2}\n";
        stream.flush(); stopping.store (false, std::memory_order_release);
        consumer = std::thread ([this, session] { run (session); });
        enabled.store (true, std::memory_order_release);
        return true;
    }
    catch (...) { stop(); return false; }
}
void RealtimeDebugLog::stop()
{
    enabled.store (false, std::memory_order_release);
    stopping.store (true, std::memory_order_release); wake.notify_one();
    if (consumer.joinable()) consumer.join();
    if (stream.is_open()) { stream << "{\"event\":\"stop\"}\n"; stream.close(); }
    stream.clear();
}
void RealtimeDebugLog::submit (const Snapshot& s) noexcept
{
    if (! isEnabled()) return;
    const auto session = generation.load (std::memory_order_acquire);
    const auto first = session != previousGeneration;
    unsigned flags = 0;
    if (first || s.cleanEnabled != previous.cleanEnabled || s.reverbEnabled != previous.reverbEnabled
        || s.cleanDb != previous.cleanDb || s.reverbDb != previous.reverbDb
        || s.strength != previous.strength || s.outputDb != previous.outputDb
        || s.bypassed != previous.bypassed || s.model != previous.model) flags |= 1;
    if (s.late != previous.late) flags |= 2;
    if (s.dropped != previous.dropped) flags |= 4;
    if (! s.offline && s.rate > 0 && s.callbackMs > 1000.0 * s.block / s.rate) flags |= 8;
    if (first || s.samples - heartbeatSample >= static_cast<uint64_t> (s.rate > 0 ? s.rate : 48000))
    { flags |= 16; heartbeatSample = s.samples; }
    if (first || s.rate != previous.rate || s.block != previous.block
        || s.channels != previous.channels || s.offline != previous.offline
        || s.latency != previous.latency) flags |= 32;
    if (s.resets != previous.resets) flags |= 64;
    if ((s.outputPeak >= 1.0f) != (previous.outputPeak >= 1.0f)) flags |= 128;
    previous = s; previousGeneration = session;
    if (! flags) return;
    const auto w = write.load (std::memory_order_relaxed);
    if (w - read.load (std::memory_order_acquire) >= capacity)
    { lost.fetch_add (1, std::memory_order_relaxed); return; }
    records[w % capacity] = {s, session, flags};
    write.store (w + 1, std::memory_order_release);
}
void RealtimeDebugLog::run (uint64_t session)
{
    uint64_t reportedLost = lost.load();
    const auto number = [] (double x) { return std::isfinite (x) ? x : 0.0; };
    for (;;)
    {
        auto r = read.load (std::memory_order_relaxed);
        const auto w = write.load (std::memory_order_acquire);
        for (; r != w; ++r)
        {
            const auto record = records[r % capacity];
            read.store (r + 1, std::memory_order_release);
            if (record.generation != session) continue;
            const auto& s = record.value;
            stream << "{\"event\":\"callback\",\"flags\":" << record.flags
                   << ",\"callback\":" << s.callback << ",\"sample_counter\":" << s.samples
                   << ",\"host_sample\":" << s.hostSample << ",\"sample_rate\":" << number(s.rate)
                   << ",\"block\":" << s.block << ",\"channels\":" << s.channels
                   << ",\"model\":" << s.model << ",\"latency_samples\":" << s.latency
                   << ",\"offline\":" << s.offline << ",\"bypassed\":" << s.bypassed
                   << ",\"clean_enabled\":" << s.cleanEnabled << ",\"reverb_enabled\":" << s.reverbEnabled
                   << ",\"clean_db\":" << number(s.cleanDb) << ",\"reverb_db\":" << number(s.reverbDb)
                   << ",\"strength\":" << number(s.strength) << ",\"output_db\":" << number(s.outputDb)
                   << ",\"output_peak\":" << number(s.outputPeak)
                   << ",\"input_peak\":" << number(s.inputPeak)
                   << ",\"steady_ms\":" << number(s.steadyMs)
                   << ",\"callback_ms\":" << number(s.callbackMs)
                   << ",\"callback_budget_ms\":" << number(1000.0*s.block/(s.rate > 0?s.rate:48000.0))
                   << ",\"inference_load\":" << number(s.inferenceLoad)
                   << ",\"max_hop_ms\":" << number(s.maxHopMs)
                   << ",\"requested_scheduling_ms\":" << number(s.schedulingMs)
                   << ",\"late_hops\":" << s.late << ",\"dropped_inputs\":" << s.dropped
                   << ",\"transport_resets\":" << s.resets << "}\n";
        }
        const auto missing = lost.load();
        if (missing != reportedLost)
        { stream << "{\"event\":\"log_overflow\",\"lost_records\":" << missing << "}\n"; reportedLost=missing; }
        stream.flush();
        if (stopping.load (std::memory_order_acquire)
            && read.load (std::memory_order_relaxed) == write.load (std::memory_order_acquire)) break;
        std::unique_lock lock (waitMutex);
        wake.wait_for (lock, std::chrono::milliseconds(100), [this] { return stopping.load(); });
    }
}
}
