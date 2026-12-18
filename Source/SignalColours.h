#pragma once

#include <JuceHeader.h>

namespace dereverb::signalColours
{
// SmartDucking (d258872f) uses pale main signals, a lime voice meter,
// violet crossovers and amber spectral reduction. Keep both plots and
// their keys in sync. The extracted stem is audio, not a reduction meter.
inline const auto secondary = juce::Colour (0xffd7c7e9);
inline const auto muted = juce::Colour (0xffb8a6cc);
inline const auto violet = juce::Colour (0xffa85aff);
inline const auto voice = juce::Colour (0xff84e22c);
inline const auto spectral = juce::Colour (0xfffbbf24);
inline const auto monitor = juce::Colour (0xffffc564);

// Bake the tint into opaque strokes so meter rails and plot fills don't
// change the signal's colour when it crosses another element.
inline const auto original = secondary.interpolatedWith (juce::Colour (0xff1b0f2d), 0.28f);
inline const auto processed = secondary.interpolatedWith (juce::Colours::white, 0.5f);
inline const auto grid = juce::Colours::white.withAlpha (0.12f);
inline const auto plotBackground = juce::Colours::black.withAlpha (0.26f);
inline const auto inputFill = juce::Colour (0xff8a2be2).withAlpha (0.13f);

inline void drawLegend (juce::Graphics& g, int x, int y)
{
    g.setFont (juce::FontOptions { 14.0f });
    const auto item = [&] (int left, juce::Colour colour, const juce::String& name)
    {
        g.setColour (colour);
        g.fillRoundedRectangle (float (left), float (y + 9), 15, 3, 1.5f);
        g.drawText (name, left + 21, y, 80, 20, juce::Justification::centredLeft);
    };
    item (x, original, "Original");
    item (x + 95, processed, "Processed");
}
}
