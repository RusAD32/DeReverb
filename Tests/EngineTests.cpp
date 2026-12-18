#include "StreamingEngine.h"
#include "SelectableBackend.h"
#include "ProcessingWarning.h"
#include "PeakHold.h"
#include "TransportClock.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{
void require (bool ok, const char* message) { if (! ok) throw std::runtime_error (message); }

struct WarningClock
{
    using duration = std::chrono::milliseconds;
    using time_point = std::chrono::time_point<WarningClock, duration>;
    static inline duration elapsed { 0 };
    static time_point now() noexcept { return time_point (elapsed); }
};

void testTransportClock()
{
    dereverb::TransportClock clock;
    require (! clock.needsReset (false, 0, 512, false), "Stopped callback reset the stream");
    require (clock.needsReset (true, 0, 512, false), "Play must prime the stream");
    require (clock.needsReset (true, 1024, 256, false), "First rate change must be treated as a possible seek");
    require (! clock.needsReset (true, 1536, 1024, false), "2x playback did not settle with variable buffers");
    require (! clock.needsReset (true, 3584, 512, false), "Repeated reset at 2x");
    require (! clock.needsReset (true, 50000, 512, true), "Auto-bypassed silence lost the stream");
    require (clock.needsReset (true, 1, 512, true), "Backward seek through silence was ignored");
    require (! clock.needsReset (true, std::nullopt, 256, false), "Missing timeline forced a reset");
    require (! clock.needsReset (true, 0, 256, false), "Stale timeline caused a false seek");
    require (! clock.needsReset (true, 8192, 0, false) && clock.nextSampleForLog() == 256,
             "Parameter-only flush moved the transport clock");
    require (clock.needsReset (true, 4096, 512, false), "Forward seek before drain was ignored");
    require (! clock.needsReset (false, std::nullopt, 512, false)
             && clock.needsReset (true, std::nullopt, 512, false), "Restart without time information was ignored");
    clock.clearPosition();
    for (int i = 0; i < 20; ++i)
        require (clock.needsReset (true, (i * 257) / 2, 257, false) == (i == 1),
                 "Rounded half-speed timeline did not settle");
}

void testPeakHold()
{
    PeakHold peak;
    peak.update (0.25f, 0);
    peak.update (1.25f, 100);
    require (peak.value() == 1.25f, "a louder transient must appear immediately");
    peak.update (0.5f, 2900);
    peak.update (0, 3099);
    require (peak.value() == 1.25f, "peak expired before three seconds");
    peak.update (0, 3100);
    require (peak.value() == 0.5f, "lost a quieter peak when the loudest expired");
    peak.update (0.5f, 5000);
    peak.update (0, 6000);
    require (peak.value() == 0.5f, "an equal peak must refresh the hold");
    peak.update (0.0001f, 8000);
    require (peak.value() == 0, "readout should clear after silence");
    peak.update (1, 9000);
    peak.update (0.5f, 9100);
    peak.clear();
    require (peak.value() == 0, "manual reset should clear all recent peaks");
}

void testProcessingWarning()
{
    dereverb::ProcessingWarning<WarningClock> warning;
    const auto at = [&] (int ms) { WarningClock::elapsed = WarningClock::duration (ms); return warning.state(); };
    require (! at (0).message && ! warning.state().lamp, "Fresh processor showed a load warning");
    warning.observe (1, 0, true);
    require (warning.state().message && warning.state().lamp, "Missed deadline did not light the warning");
    require (at (1999).lamp && ! at (2000).lamp && warning.state().message, "Bulb hold must be shorter than text hold");
    warning.observe (1, 0, true); // A cumulative counter must not extend the hold every callback.
    require (at (29999).message && ! at (30000).message, "Warning text did not expire after 30 seconds");
    warning.observe (2, 0, true);
    require (at (31000).lamp, "New miss did not restart the bulb hold");
    warning.observe (2, 1, true);
    require (warning.state().inputDropped && warning.state().late == 2 && warning.state().drops == 1,
             "Separate failure counts or latest reason were incorrect");
    warning.clearCounts();
    warning.observe (2, 1, true);
    require (! warning.state().late && ! warning.state().drops && warning.state().message,
             "Clearing counts suppressed a warning or recounted previous failures");
    require (at (32999).lamp && ! at (33000).lamp && warning.state().message, "Dropped input did not restart both holds");
    require (at (60999).message && ! at (61000).message, "Repeated failure did not extend the text hold");
    warning.observe (3, 1, false);
    require (! warning.state().message, "Offline processing caused a CPU warning");
    warning.observe (3, 1, true);
    require (! warning.state().message, "Returning to realtime replayed an old offline event");
    warning.observe (4, 1, true);
    warning.reset();
    require (! warning.state().message && ! warning.state().lamp, "Prepare/reset left a stale warning");
    warning.observe (0, 0, true);
    require (! warning.state().message, "Counter reset triggered a warning");
}

class DelayedIdentity final : public dereverb::EnhancementBackend
{
public:
    explicit DelayedIdentity (bool fail = false) : shouldFail (fail) {}
    const dereverb::BackendInfo& info() const noexcept override { return description; }
    void reset() override { std::fill (delay.begin(), delay.end(), 0); position = 0; }
    void processHop (const float* input, float* output) override
    {
        if (shouldFail) throw std::runtime_error ("Deliberate test failure");
        for (int i = 0; i < 48; ++i)
        {
            output[i] = delay[static_cast<std::size_t> (position)];
            delay[static_cast<std::size_t> (position)] = input[i];
            position = (position + 1) % 240;
        }
    }
private:
    const dereverb::BackendInfo description { "test", 48000, 48, 240, 336 };
    std::vector<float> delay = std::vector<float> (240);
    int position = 0;
    bool shouldFail;
};

class WarmupGain final : public dereverb::EnhancementBackend
{
public:
    explicit WarmupGain (float value) : gain (value) {}
    const dereverb::BackendInfo& info() const noexcept override { return description; }
    void reset() override { hops = 0; }
    void processHop (const float*, float* output) override
    {
        std::fill_n (output, 480, ++hops > 5 ? gain : 0.0f);
    }
private:
    const dereverb::BackendInfo description { "warmup test", 48000, 480, 2400, 3360 };
    float gain;
    int hops = 0;
};

class CopyableRecurrent final : public dereverb::EnhancementBackend
{
public:
    CopyableRecurrent (bool canCopy, std::shared_ptr<int> count) : copyEnabled (canCopy), calls (std::move (count)) {}
    const dereverb::BackendInfo& info() const noexcept override { return description; }
    void reset() override { memory = 0; }
    bool copyStateFrom (const dereverb::EnhancementBackend& source) override
    {
        const auto* other = dynamic_cast<const CopyableRecurrent*> (&source);
        if (! copyEnabled || ! other) return false;
        memory = other->memory;
        return true;
    }
    void processHop (const float* input, float* output) override
    {
        ++*calls;
        for (int i = 0; i < 480; ++i)
        {
            memory = 0.9999f * memory + 0.0001f * input[i];
            output[i] = memory;
        }
    }
private:
    const dereverb::BackendInfo description { "copyable recurrent", 48000, 480, 0, 3360 };
    bool copyEnabled;
    std::shared_ptr<int> calls;
    float memory = 0;
};

void testDualMono()
{
    constexpr int hops = 120, hop = 480;
    for (const bool diverge : { false, true })
    {
        auto fastCalls = std::make_shared<int> (0), referenceCalls = std::make_shared<int> (0);
        dereverb::StreamingEngine fast ([&] { return std::make_unique<CopyableRecurrent> (true, fastCalls); }, 2, false);
        dereverb::StreamingEngine reference ([&] { return std::make_unique<CopyableRecurrent> (false, referenceCalls); }, 2, false);
        const auto run = [&] (dereverb::StreamingEngine& engine)
        {
            std::vector<float> left (hops * hop), right (left.size());
            for (int i = 0; i < hops * hop; ++i)
            {
                left[static_cast<std::size_t> (i)] = static_cast<float> (0.2 * std::sin (0.017 * i));
                right[static_cast<std::size_t> (i)] = left[static_cast<std::size_t> (i)]
                    + (diverge && i >= 47 * hop + 13 && i < 80 * hop ? 0.1f : 0.0f);
            }
            for (int pos = 0; pos < hops * hop; pos += 257)
            {
                const auto n = std::min (257, hops * hop - pos);
                float* pointers[] { left.data() + pos, right.data() + pos };
                engine.process (pointers, n, 1, 1, true);
            }
            return std::pair { left, right };
        };
        require (run (fast) == run (reference), "Dual-mono fork changed recurrent audio history");
        require (*referenceCalls == 2 * hops, "Reference did not process both channels");
        require (*fastCalls == (diverge ? hops + (hops - 47) : hops),
                 "Dual-mono did not skip the duplicate network or relinked after divergence");
        fast.requestReset(); reference.requestReset();
        require (run (fast) == run (reference), "Dual-mono reset leaked an old channel state");
    }
}

void testModeSwitching()
{
    int mode = 0;
    auto backend = dereverb::makeSelectableBackend (
        std::make_unique<WarmupGain> (0.25f), std::make_unique<WarmupGain> (0.75f), [&] { return mode; });
    std::vector<float> input (480), output (480);
    for (int i = 0; i < 40; ++i) backend->processHop (input.data(), output.data());
    require (output.back() == 0.25f, "Economy not selected by default");
    for (const int next : { 1, 0, 1 })
    {
        const auto before = output.back();
        mode = next;
        auto previous = before;
        for (int hop = 0; hop < 40; ++hop)
        {
            backend->processHop (input.data(), output.data());
            for (const auto value : output)
            {
                require (value >= 0.25f && value <= 0.75f, "Mode switch inserted startup silence");
                require (std::abs (value - previous) < 0.001f, "Mode switch was discontinuous");
                previous = value;
            }
        }
        require (output.back() == (mode == 0 ? 0.25f : 0.75f), "Mode switch did not finish");
    }
    // Reset selects the requested model immediately at a new stream boundary.
    mode = 0;
    backend->reset();
    for (int i = 0; i < 6; ++i) backend->processHop (input.data(), output.data());
    require (output.back() == 0.25f, "Reset ignored mode selection");
}

std::vector<std::vector<float>> render (dereverb::StreamingEngine& engine, bool offline,
                                       int channels, int count, bool nonFinite = false)
{
    std::vector<std::vector<float>> data (static_cast<std::size_t> (channels), std::vector<float> (static_cast<std::size_t> (count)));
    for (int ch = 0; ch < channels; ++ch)
        for (int i = 0; i < count; ++i)
            data[static_cast<std::size_t> (ch)][static_cast<std::size_t> (i)] = static_cast<float> (std::sin (0.017 * i + ch));
    if (nonFinite) data[0][100] = std::numeric_limits<float>::quiet_NaN();
    const int blocks[] { 1, 17, 64, 511, 1024, 7, 128 };
    int position = 0, index = 0;
    while (position < count)
    {
        const auto n = std::min (blocks[index++ % 7], count - position);
        float* pointers[2] { data[0].data() + position, channels == 2 ? data[1].data() + position : nullptr };
        engine.process (pointers, 0, 1, 1, offline);
        engine.process (pointers, n, 1, 1, offline);
        position += n;
    }
    return data;
}
}

namespace
{
class HalfGainDelay final : public dereverb::EnhancementBackend
{
    const dereverb::BackendInfo description {"fault probe", 48000, 512, 3584, 2048};
    std::vector<float> history = std::vector<float> (3584);
    int position = 0;
public:
    const dereverb::BackendInfo& info() const noexcept override { return description; }
    void reset() override { std::fill (history.begin(), history.end(), 0); position = 0; }
    void processHop (const float* in, float* out) override
    {
        for (int i = 0; i < 512; ++i)
        { out[i] = .5f * history[position]; history[position] = in[i]; position = (position + 1) % 3584; }
    }
};
void testUnderrunTransitions()
{
    for (int block : {16, 32, 64, 128, 257, 512})
    {
        std::vector<std::vector<float>> stems;
        for (int stem = 0; stem < 3; ++stem)
        {
            dereverb::StreamingEngine engine ([] { return std::make_unique<HalfGainDelay>(); }, 2, false, block);
            std::vector<float> result (48000);
            for (int pos = 0; pos < 48000; pos += block)
            {
                int n = std::min (block, 48000-pos); std::vector<float> a(n,.25f), b(n,-.125f);
                float* channels[] {a.data(),b.data()};
                engine.process (channels,n,1,1,!(pos>=16384 && pos<21504),stem==1?0.f:1.f,stem==0?0.f:1.f);
                std::copy (a.begin(),a.end(),result.begin()+pos);
                for (int i=0;i<n;++i) require (std::abs (b[i]+.5f*a[i])<1e-7f,"Stereo concealment lost channel relationship");
            }
            require (engine.missedDeadlines()>0 && engine.droppedInputs()==0,"Fault injection did not miss a deadline");
            float jump=0;
            for (int i=10000;i<47000;++i) jump=std::max(jump,std::abs(result[i]-result[i-1]));
            require (jump<.0014f,"Underrun/recovery still makes a hard step");
            require (std::abs (result[46000]-(stem==2?.25f:.125f))<1e-7f,"Concealment did not recover exact on-time output");
            stems.push_back (std::move (result));
            engine.requestReset(); std::vector<float>a(64),b(64); float* pointers[]{a.data(),b.data()};
            engine.process (pointers,64,1,1,false);
            require (std::all_of(a.begin(),a.end(),[](float v){return v==0;}) && std::all_of(b.begin(),b.end(),[](float v){return v==0;}),"Reset leaked concealment history");
        }
        for (int i=10000;i<47000;++i)
            require (std::abs(stems[0][i]+stems[1][i]-.25f)<1e-7f && stems[2][i]==.25f,"Stem complementarity failed during underrun");
    }
    // Recovery must also fade if the very first usable inference output was late.
    {
        dereverb::StreamingEngine engine ([] { return std::make_unique<HalfGainDelay>(); },1,false,32);
        float previous=.25f,maximum=0;
        for(int pos=0;pos<30000;pos+=32)
        {
            float audio[32];std::fill_n(audio,32,.25f);float* p=audio;
            engine.process(&p,32,1,1,pos>=16384);
            for(int i=0;i<32;++i){if(pos+i>=10000)maximum=std::max(maximum,std::abs(audio[i]-previous));previous=audio[i];}
        }
        require(engine.missedDeadlines()>0 && maximum<.0014f,"First late-output recovery clicked");
    }
    // Added headroom prevents this shorter stall, not just its audible step.
    for (int headroom : {0,4096})
    {
        dereverb::StreamingEngine engine ([] { return std::make_unique<HalfGainDelay>(); },1,false,32,headroom);
        require (engine.latencySamples()==3584+(headroom?4096:2048),"Extra headroom not included in PDC");
        for(int pos=0;pos<30000;pos+=32)
        { float audio[32];std::fill_n(audio,32,.25f);float* p=audio;engine.process(&p,32,1,1,!(pos>=16384&&pos<19456)); }
        require (headroom?engine.missedDeadlines()==0:engine.missedDeadlines()>0,"Scheduling headroom did not prevent injected short stall");
    }
    // Safe mode's 256 ms reserve must absorb a 234.7 ms inference stall,
    // representative of the long stalls seen under real CPU contention.
    for (int headroom : { 0, 12288 })
    {
        dereverb::StreamingEngine engine ([] { return std::make_unique<HalfGainDelay>(); }, 1, false, 32, headroom);
        for (int pos = 0; pos < 65536; pos += 32)
        {
            float audio[32]; std::fill_n (audio, 32, .25f); float* pointer = audio;
            engine.process (&pointer, 32, 1, 1, ! (pos >= 32768 && pos < 44032));
            if (headroom && pos > engine.latencySamples() + 512)
                for (auto sample : audio) require (sample == .125f, "Safe reserve failed to preserve processing through a transient stall");
        }
        require (headroom ? engine.missedDeadlines() == 0 : engine.missedDeadlines() > 0,
                 "Safe reserve must prevent the injected long-stall deadline misses");
        require (engine.droppedInputs() == 0, "Safe reserve input queue overflowed");
    }
}
}

int main()
{
    try
    {
        testTransportClock();
        testPeakHold();
        testProcessingWarning();
        testUnderrunTransitions();
        testModeSwitching();
        testDualMono();
        {
            dereverb::StreamingEngine engine ([] { return std::make_unique<HalfGainDelay>(); },
                                             2, true, 4096, 12288, true);
            const auto output = render (engine, false, 2, 12000);
            require (engine.latencySamples() == 4096, "Sync must retain just one hop beyond intrinsic delay");
            require (engine.missedDeadlines() == 0 && engine.droppedInputs() == 0, "Sync lost work");
            for (int ch = 0; ch < 2; ++ch)
                for (int n = 0; n < 12000; ++n)
                {
                    const auto expected = n < 4096 ? 0.f
                        : 0.5f * static_cast<float> (std::sin (0.017 * (n - 4096) + ch));
                    require (std::abs (output[static_cast<std::size_t> (ch)][static_cast<std::size_t> (n)] - expected) < 1e-6f,
                             "Sync wet audio differs from the reported latency");
                }
        }
        // A complete large callback must fit in the asynchronous allowance,
        // including the >64-hop queues exercised by this small-hop backend.
        {
            constexpr int block = 4096, count = block * 8;
            dereverb::StreamingEngine engine ([] { return std::make_unique<DelayedIdentity>(); }, 1, true, block);
            require (engine.latencySamples() >= block + 240, "Large callback not covered by PDC");
            std::vector<float> audio (count);
            for (int i = 0; i < count; ++i) audio[static_cast<std::size_t> (i)] = static_cast<float> (std::sin (.017 * i));
            const auto begin = std::chrono::steady_clock::now();
            for (int pos = 0; pos < count; pos += block)
            {
                float* pointer = audio.data() + pos;
                engine.process (&pointer, block, 1, 1, false);
                std::this_thread::sleep_until (begin + std::chrono::microseconds ((pos + block) * 1000000LL / 48000));
            }
            require (engine.missedDeadlines() == 0 && engine.droppedInputs() == 0, "Large realtime callback lost work");
            for (int i = 0; i < count; ++i)
            {
                const auto expected = i < engine.latencySamples() ? 0.f : static_cast<float> (std::sin (.017 * (i - engine.latencySamples())));
                require (audio[static_cast<std::size_t> (i)] == expected, "Realtime large-block output was shifted");
            }
        }
        // Destruction must wake a parked worker, including an epoch reset with
        // no complete input hop. No periodic poll is available to rescue it.
        for (int i = 0; i < 20; ++i)
        {
            dereverb::StreamingEngine parked ([] { return std::make_unique<DelayedIdentity>(); }, 1, true);
            parked.requestReset();
            std::this_thread::sleep_for (std::chrono::microseconds (100));
        }
        for (const int channels : { 1, 2 })
        {
            dereverb::StreamingEngine engine ([] { return std::make_unique<DelayedIdentity>(); }, channels, false);
            const auto output = render (engine, true, channels, 12000);
            require (engine.latencySamples() == 576, "Latency metadata mismatch");
            require (engine.missedDeadlines() == 0 && engine.droppedInputs() == 0, "Offline scheduler lost data");
            for (int ch = 0; ch < channels; ++ch)
                for (int n = 0; n < 12000; ++n)
                {
                    const auto expected = n < 576 ? 0.0f : static_cast<float> (std::sin (0.017 * (n - 576) + ch));
                    require (std::abs (output[static_cast<std::size_t> (ch)][static_cast<std::size_t> (n)] - expected) < 1e-6f,
                             "Wet/dry signal alignment or block-size independence failed");
                }
            engine.requestReset();
            const auto resetOutput = render (engine, true, channels, 4000);
            dereverb::StreamingEngine fresh ([] { return std::make_unique<DelayedIdentity>(); }, channels, false);
            require (resetOutput == render (fresh, true, channels, 4000), "Reset leaked old audio or recurrent state");
        }
        for (bool fail : { false, true })
        {
            dereverb::StreamingEngine engine ([fail] { return std::make_unique<DelayedIdentity> (fail); }, 1, false);
            const auto data = render (engine, fail, 1, 12000, true);
            for (int n = 0; n < 12000; ++n)
            {
                const auto expected = n < 576 || n == 676 ? 0.0f : static_cast<float> (std::sin (0.017 * (n - 576)));
                require (std::abs (data[0][static_cast<std::size_t> (n)] - expected) < 1e-6f,
                         "Starvation/failure fallback changed time alignment or produced NaN");
            }
            require (fail ? engine.hasFailed() : engine.droppedInputs() > 0, "Failure/overflow was not recorded");
        }
        std::cout << "PASS: mono/stereo, arbitrary and empty blocks, exact delay, reset epochs, starvation, overflow, inference failure, NaN input\n";
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
