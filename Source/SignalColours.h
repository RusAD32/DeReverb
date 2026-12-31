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
inline const auto voice = juce::Colour (0xffa0d969);
inline const auto spectral = juce::Colour (0xffffc36b);
inline const auto monitor = juce::Colour (0xffffc564);

// Bake the tint into opaque strokes so meter rails and plot fills don't
// change the signal's colour when it crosses another element.
inline const auto original = secondary.interpolatedWith (juce::Colour (0xff1b0f2d), 0.28f);
// Inline variables may initialise before JUCE's translation-unit local
// Colours. Use explicit ARGB so the processed stroke and grid never sample
// a zero-initialised (transparent black) white swatch.
inline const auto processed = juce::Colour (0xffebe3f4);
inline const auto grid = juce::Colour (0x1fffffff);
inline const auto plotBackground = juce::Colour (0xff160823);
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
