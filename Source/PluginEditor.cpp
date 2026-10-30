#include "PluginEditor.h"
#include <DeReverbArtwork.h>
#include <cmath>

namespace
{
const auto background = juce::Colour::fromRGB (36, 16, 58);
const auto surface = juce::Colour::fromRGB (47, 23, 71);
const auto primary = juce::Colour::fromRGB (138, 43, 226);
const auto accent = juce::Colour::fromRGB (168, 90, 255);
const auto text = juce::Colours::white;
const auto secondary = juce::Colour::fromRGB (215, 199, 233);
const auto muted = juce::Colour::fromRGB (184, 166, 204);
const auto border = juce::Colours::white.withAlpha (0.10f);

juce::NormalisableRange<double> dialRange()
{
    // Logarithmic dB readout over a continuous gain taper. Unity is exactly
    // halfway around the dial; the minimum is the processor's true mute.
    const auto maxGain = juce::Decibels::decibelsToGain (6.0);
    auto range = juce::NormalisableRange<double> (-60.0, 6.0,
        [maxGain] (double, double, double position)
        {
            const auto gain = position <= 0.5 ? 2.0 * position
                : 1.0 + (maxGain - 1.0) * (2.0 * position - 1.0);
            return juce::Decibels::gainToDecibels (gain, -60.0);
        },
        [maxGain] (double, double, double db)
        {
            const auto gain = juce::Decibels::decibelsToGain (db, -60.0);
            return gain <= 1.0 ? gain * 0.5 : 0.5 + (gain - 1.0) / (2.0 * (maxGain - 1.0));
        });
    range.interval = 0.1;
    return range;
}
}

struct DeReverbEditor::LookAndFeel final : juce::LookAndFeel_V4
{
    LookAndFeel()
    {
        setColour (juce::PopupMenu::backgroundColourId, background);
        setColour (juce::PopupMenu::textColourId, text);
        setColour (juce::PopupMenu::highlightedBackgroundColourId, primary.withAlpha (0.35f));
        setColour (juce::PopupMenu::highlightedTextColourId, text);
        setColour (juce::ComboBox::textColourId, text);
        setColour (juce::Slider::textBoxTextColourId, text);
        setColour (juce::Slider::textBoxBackgroundColourId, juce::Colours::transparentBlack);
        setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
        setColour (juce::Slider::textBoxHighlightColourId, primary.withAlpha (0.4f));
        setColour (juce::TooltipWindow::backgroundColourId, surface);
        setColour (juce::TooltipWindow::textColourId, text);
        setColour (juce::TooltipWindow::outlineColourId, border);
    }

    void drawRotarySlider (juce::Graphics& g, int x, int y, int width, int height,
                           float position, float start, float end, juce::Slider&) override
    {
        const auto bounds = juce::Rectangle<float> (static_cast<float> (x), static_cast<float> (y),
                                                   static_cast<float> (width), static_cast<float> (height));
        const auto centre = bounds.getCentre();
        const auto radius = juce::jmin (bounds.getWidth(), bounds.getHeight()) * 0.5f - 26.0f;
        const auto angle = start + position * (end - start);
        g.setColour (juce::Colours::black.withAlpha (0.18f));
        g.fillEllipse (juce::Rectangle<float> (2 * radius, 2 * radius).withCentre (centre).translated (0, 3));
        g.setGradientFill (juce::ColourGradient (surface.brighter (0.1f), centre.x, centre.y - radius,
                                                background, centre.x, centre.y + radius, false));
        g.fillEllipse (juce::Rectangle<float> (2 * radius, 2 * radius).withCentre (centre));
        g.setColour (border);
        g.drawEllipse (juce::Rectangle<float> (2 * radius, 2 * radius).withCentre (centre), 1.0f);
        juce::Path track, value;
        track.addCentredArc (centre.x, centre.y, radius + 6, radius + 6, 0, start, end, true);
        value.addCentredArc (centre.x, centre.y, radius + 6, radius + 6, 0, start, angle, true);
        g.setColour (juce::Colours::white.withAlpha (0.12f));
        g.strokePath (track, juce::PathStrokeType (4, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        g.setColour (accent);
        g.strokePath (value, juce::PathStrokeType (4, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        juce::Path pointer;
        pointer.addRoundedRectangle (-1.5f, -radius + 10.0f, 3.0f, radius * 0.35f, 1.5f);
        pointer.applyTransform (juce::AffineTransform::rotation (angle).translated (centre.x, centre.y));
        g.setColour (text);
        g.fillPath (pointer);
        g.setFont (juce::FontOptions { 11.0f });
        const auto drawMark = [&] (float tickAngle, const juce::String& label)
        {
            const auto r = radius + 21.0f;
            const auto point = centre + juce::Point<float> (std::sin (tickAngle) * r, -std::cos (tickAngle) * r);
            g.setColour (muted);
            g.drawText (label, juce::Rectangle<float> (42, 16).withCentre (point), juce::Justification::centred);
        };
        drawMark (start, juce::String::fromUTF8 ("−∞"));
        drawMark ((start + end) * 0.5f, "0");
        drawMark (end, "+6");
    }

    void drawToggleButton (juce::Graphics& g, juce::ToggleButton& button, bool hover, bool) override
    {
        const auto on = button.getToggleState();
        auto bounds = button.getLocalBounds().toFloat().reduced (1);
        g.setColour (on ? primary.withAlpha (0.24f) : juce::Colours::white.withAlpha (0.035f));
        g.fillRoundedRectangle (bounds, 7);
        g.setColour (on ? accent.withAlpha (0.78f) : border);
        g.drawRoundedRectangle (bounds, 7, 1);
        auto dot = bounds.removeFromLeft (32).withSizeKeepingCentre (9, 9).translated (3, 0);
        g.setColour (on ? accent : muted.withAlpha (0.4f));
        g.fillEllipse (dot);
        g.setColour (on || hover ? text : muted);
        g.setFont (juce::FontOptions { 13.0f, juce::Font::bold });
        g.drawText (button.getButtonText(), bounds.reduced (0, 2).translated (-2, 0), juce::Justification::centredLeft);
    }

    void drawComboBox (juce::Graphics& g, int width, int height, bool, int, int, int, int,
                        juce::ComboBox&) override
    {
        const auto bounds = juce::Rectangle<float> (0, 0, static_cast<float> (width), static_cast<float> (height)).reduced (0.5f);
        g.setColour (surface); g.fillRoundedRectangle (bounds, 7);
        g.setColour (border); g.drawRoundedRectangle (bounds, 7, 1);
        juce::Path arrow;
        arrow.startNewSubPath (static_cast<float> (width) - 23, static_cast<float> (height) * 0.5f - 2);
        arrow.lineTo (static_cast<float> (width) - 18, static_cast<float> (height) * 0.5f + 3);
        arrow.lineTo (static_cast<float> (width) - 13, static_cast<float> (height) * 0.5f - 2);
        g.setColour (secondary); g.strokePath (arrow, juce::PathStrokeType (1.5f));
    }

    juce::Font getComboBoxFont (juce::ComboBox&) override { return juce::Font (juce::FontOptions { 14.0f }); }
    juce::Font getPopupMenuFont() override { return juce::Font (juce::FontOptions { 14.0f }); }
};

DeReverbEditor::DeReverbEditor (DeReverbProcessor& p)
    : AudioProcessorEditor (p), theme (std::make_unique<LookAndFeel>())
{
    setLookAndFeel (theme.get());
    logo = juce::Drawable::createFromImageData (DeReverbArtwork::RusADLogo_svg, DeReverbArtwork::RusADLogo_svgSize);
    configureDial (clean, cleanLabel, "Clean");
    configureDial (reverb, reverbLabel, "Reverb");
    clean.setTooltip ("Level of the cleaned signal. Double-click to reset to 0 dB.");
    reverb.setTooltip ("Level of what is removed. Double-click to reset to 0 dB.");
    for (auto* button : { &cleanEnable, &reverbEnable })
    {
        addAndMakeVisible (*button);
        button->onStateChange = [this] { updateStemAppearance(); };
    }
    cleanEnable.setName ("Enable Clean");
    reverbEnable.setName ("Enable Reverb");
    cleanAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.parameters, "cleanLevel", clean);
    reverbAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.parameters, "reverbLevel", reverb);
    // Keep the host's dB parameter independent of the physical dial taper.
    for (auto* slider : { &clean, &reverb })
    {
        slider->setNormalisableRange (dialRange());
        slider->setDoubleClickReturnValue (true, 0.0);
    }
    cleanEnableAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (p.parameters, "cleanEnabled", cleanEnable);
    reverbEnableAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (p.parameters, "reverbEnabled", reverbEnable);
    modelLabel.setText ("Model", juce::dontSendNotification);
    modelLabel.setColour (juce::Label::textColourId, secondary);
    modelLabel.setJustificationType (juce::Justification::centredRight);
    addAndMakeVisible (modelLabel);
    // Internal values remain 0=FastEnhancer, 1=TCN for existing sessions.
    // Item IDs map directly to those values; visual order is independently A/B.
    model.addItem ("Model A", 2);
    model.addItem ("Model B", 1);
    model.setName ("Model");
    model.setJustificationType (juce::Justification::centredLeft);
    addAndMakeVisible (model);
    modelAttachment = std::make_unique<juce::ParameterAttachment> (*p.parameters.getParameter ("mode"),
        [this] (float value) { model.setSelectedId (juce::roundToInt (value) + 1, juce::dontSendNotification); }, nullptr);
    model.onChange = [this] { modelAttachment->setValueAsCompleteGesture (static_cast<float> (model.getSelectedId() - 1)); };
    modelAttachment->sendInitialUpdate();
    updateStemAppearance();
    setSize (640, 440);
}

DeReverbEditor::~DeReverbEditor() { setLookAndFeel (nullptr); }

void DeReverbEditor::configureDial (juce::Slider& slider, juce::Label& label, const juce::String& name)
{
    slider.setName (name);
    slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
    slider.setRotaryParameters (juce::MathConstants<float>::pi * 1.25f,
                                juce::MathConstants<float>::pi * 2.75f, true);
    slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 112, 30);
    slider.setScrollWheelEnabled (false);
    label.setText (name, juce::dontSendNotification);
    label.setFont (juce::FontOptions { 18.0f, juce::Font::bold });
    label.setColour (juce::Label::textColourId, text);
    label.setJustificationType (juce::Justification::centred);
    addAndMakeVisible (slider); addAndMakeVisible (label);
}

void DeReverbEditor::updateStemAppearance()
{
    clean.setAlpha (cleanEnable.getToggleState() ? 1.0f : 0.45f);
    reverb.setAlpha (reverbEnable.getToggleState() ? 1.0f : 0.45f);
}

void DeReverbEditor::paint (juce::Graphics& g)
{
    g.setGradientFill (juce::ColourGradient (background, 0, 0, juce::Colour::fromRGB (18, 0, 34),
                                            static_cast<float> (getWidth()), static_cast<float> (getHeight()), false));
    g.fillAll();
    g.setColour (juce::Colours::black.withAlpha (0.16f));
    g.fillRect (getLocalBounds().removeFromTop (64));
    g.setColour (border); g.drawHorizontalLine (63, 0, static_cast<float> (getWidth()));
    if (logo) logo->drawWithin (g, { 16, 12, 36, 36 }, juce::RectanglePlacement::centred, 1.0f);
    g.setColour (text); g.setFont (juce::FontOptions { 20.0f, juce::Font::bold });
    g.drawFittedText ("DEREVERB", { 59, 14, 140, 34 }, juce::Justification::centredLeft, 1);
    // Small echo mark follows the product-specific marks in the other plugins.
    g.setColour (accent.withAlpha (0.65f));
    for (int i = 0; i < 3; ++i)
    {
        const auto radius = 5.0f + static_cast<float> (i) * 5.0f;
        juce::Path arc;
        arc.addCentredArc (205, 31, radius, radius, 0,
                           juce::MathConstants<float>::pi * 0.22f,
                           juce::MathConstants<float>::pi * 0.78f, true);
        g.strokePath (arc, juce::PathStrokeType (1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }
    const juce::Rectangle<float> card { 16, 80, 608, 292 };
    g.setColour (juce::Colours::white.withAlpha (0.045f)); g.fillRoundedRectangle (card, 10);
    g.setColour (border); g.drawRoundedRectangle (card.reduced (0.5f), 10, 1);
    g.drawVerticalLine (320, 102, 348);
}

void DeReverbEditor::resized()
{
    cleanLabel.setBounds (48, 99, 256, 26);
    reverbLabel.setBounds (336, 99, 256, 26);
    clean.setBounds (66, 126, 220, 177);
    reverb.setBounds (354, 126, 220, 177);
    cleanEnable.setBounds (120, 321, 112, 32);
    reverbEnable.setBounds (408, 321, 112, 32);
    modelLabel.setBounds (213, 390, 62, 32);
    model.setBounds (287, 390, 140, 32);
}
