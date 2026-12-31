#pragma once

#include <JuceHeader.h>
#include "EditorHistory.h"
#include "RealFFT.h"
#include "SpectrumFeed.h"

class DeReverbProcessor;

class SpectrumPanel final : public juce::Component
{
public:
    explicit SpectrumPanel (DeReverbProcessor&);
    ~SpectrumPanel() override;
    void updateSpectrum();
    void visibilityChanged() override;
    void paint (juce::Graphics&) override;
    void resized() override;
    void mouseMove (const juce::MouseEvent&) override;
    void mouseExit (const juce::MouseEvent&) override;
    void mouseDown (const juce::MouseEvent&) override;
    void mouseDrag (const juce::MouseEvent&) override;
    void mouseUp (const juce::MouseEvent&) override;

private:
    static constexpr int bins = 224;
    static constexpr float floorDb = -72.0f;
    static constexpr float firstHz = 30.0f;
    using Trace = std::array<float, bins>;
    static constexpr int bandCount = 3, crossoverCount = 2, handleCount = bandCount + crossoverCount;
    using BandEdges = std::array<float, bandCount + 1>;

    juce::Rectangle<float> plot() const;
    float lastHz() const noexcept;
    float frequencyToX (float frequency, juce::Rectangle<float> bounds) const noexcept;
    float dbToY (float value, juce::Rectangle<float> bounds) const noexcept;
    juce::Path makeSpectrumPath (const Trace&, juce::Rectangle<float>) const;
    void prepareBins();
    void updateTrace (Trace&, int lane);
    BandEdges bandEdges (juce::Rectangle<float>) const;
    juce::Rectangle<float> strengthRange (juce::Rectangle<float>) const;
    float strengthY (int band, juce::Rectangle<float>) const;
    int handleAt (juce::Point<float>) const;
    void setHovered (int handle);
    void openEntry (int handle, juce::Point<int>);
    void closeEntry (bool commit);

    DeReverbProcessor& processor;
    std::optional<dereverb::EditorHistory::Edit> dragEdit;
    dereverb::SpectrumFeed::Frame frame;
    dereverb::RealFFT fft { dereverb::SpectrumFeed::fftSize };
    std::array<float, dereverb::SpectrumFeed::fftSize> window {}, scratch {};
    std::array<dereverb::RealFFT::Complex, dereverb::SpectrumFeed::fftSize / 2 + 1> transformed {};
    std::array<float, dereverb::SpectrumFeed::fftSize / 2 + 1> power {};
    struct Bin
    {
        int lower, upper, first, last;
        float fraction;
    };
    std::array<Bin, bins> binMap {};
    double mappedRate = 0;
    Trace inputDb {}, outputDb {};
    std::array<juce::RangedAudioParameter*, handleCount> parameters {};
    juce::TextEditor valueEntry;
    std::array<juce::Label, crossoverCount> crossoverLabels, crossoverFields;
    std::array<std::unique_ptr<juce::ParameterAttachment>, crossoverCount> crossoverAttachments;
    juce::TextButton reset { "Reset" };
    int hovered = -1, dragging = -1, editing = -1;
    float dragOffset = 0.0f;
    float windowSum = 0.0f;
    std::array<float, handleCount> displayedValues {};
    double lastFrame = 0.0;
};
