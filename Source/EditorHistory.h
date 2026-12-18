#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <deque>
#include <vector>

namespace dereverb
{
// Stored on the processor so closing the editor does not lose its history.
// Only explicit editor gestures open an Edit. Audio, automation and profile
// updates never visit the stacks. Values use JUCE's normalised host units.
class EditorHistory
{
    using Parameter = juce::RangedAudioParameter;
    struct Change
    {
        Parameter* parameter;
        float before, after;
    };
    struct Step
    {
        juce::String name;
        std::vector<Change> changes;
    };

public:
    class Edit
    {
    public:
        Edit (EditorHistory& h, juce::String name)
            : history (h), generation (h.stateGeneration.load()), step { std::move (name), {} }
        {
            ++history.activeEdits;
        }
        Edit (EditorHistory& h, Parameter& p, juce::String name = {})
            : Edit (h, name.isEmpty() ? p.getName (80) : std::move (name)) { watch (p); }
        Edit (const Edit&) = delete;
        Edit& operator= (const Edit&) = delete;

        void watch (Parameter& p) { step.changes.push_back ({ &p, p.getValue(), 0.f }); }

        ~Edit()
        {
            --history.activeEdits;
            history.sync();
            if (generation != history.currentGeneration || history.replaying) return;
            for (auto& change : step.changes) change.after = change.parameter->getValue();
            std::erase_if (step.changes, [] (const Change& change)
            {
                return juce::approximatelyEqual (change.before, change.after);
            });
            if (step.changes.empty()) return;
            history.redoSteps.clear();
            history.undoSteps.push_back (std::move (step));
            if (history.undoSteps.size() > 128) history.undoSteps.pop_front();
            ++history.version;
        }

    private:
        EditorHistory& history;
        uint64_t generation;
        Step step;
    };

    // State replacement can run on a host thread. Discard old edits on the
    // message thread, including a gesture that straddled a project change.
    void invalidate() noexcept { ++stateGeneration; }
    uint64_t revision() { sync(); return version; }

    juce::String nextName (bool redo)
    {
        sync();
        const auto& steps = redo ? redoSteps : undoSteps;
        return steps.empty() ? juce::String{} : steps.back().name;
    }

    bool apply (bool redo)
    {
        sync();
        auto& from = redo ? redoSteps : undoSteps;
        auto& to = redo ? undoSteps : redoSteps;
        if (from.empty() || activeEdits != 0 || replaying) return false;

        const juce::ScopedValueSetter<bool> guard (replaying, true);
        auto step = std::move (from.back());
        from.pop_back();
        const auto generation = currentGeneration;
        for (const auto& change : step.changes)
        {
            if (generation != stateGeneration.load()) return false;
            auto& p = *change.parameter;
            const auto target = redo ? change.after : change.before;
            if (juce::approximatelyEqual (target, p.getValue())) continue;
            p.beginChangeGesture();
            p.setValueNotifyingHost (target);
            p.endChangeGesture();
        }
        to.push_back (std::move (step));
        ++version;
        return true;
    }

private:
    void sync()
    {
        const auto next = stateGeneration.load();
        if (currentGeneration == next) return;
        currentGeneration = next;
        undoSteps.clear();
        redoSteps.clear();
        ++version;
    }

    std::atomic<uint64_t> stateGeneration { 0 };
    uint64_t currentGeneration = 0, version = 1;
    int activeEdits = 0;
    bool replaying = false;
    std::deque<Step> undoSteps, redoSteps;
};
}
