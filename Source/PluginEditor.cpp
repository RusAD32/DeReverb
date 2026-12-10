#include "PluginEditor.h"
#include <DeReverbArtwork.h>
#include <cmath>
#if JUCE_WINDOWS
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
#endif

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
constexpr int editorWidth = 640;
constexpr int collapsedHeight = 380;
constexpr int expandedHeight = 442;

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
        setColour (juce::TextButton::textColourOffId, secondary);
        setColour (juce::TextButton::textColourOnId, text);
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
        g.setColour (on ? primary.withAlpha (hover ? 0.32f : 0.24f) : juce::Colours::white.withAlpha (0.035f));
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

    juce::Font getTextButtonFont (juce::TextButton&, int) override
    {
        return juce::Font (juce::FontOptions { 13.0f, juce::Font::bold });
    }

    void drawButtonBackground (juce::Graphics& g, juce::Button& button, const juce::Colour&,
                               bool hover, bool down) override
    {
        const auto bounds = button.getLocalBounds().toFloat().reduced (0.5f);
        const auto on = button.getToggleState();
        auto fill = on ? surface.interpolatedWith (primary, 0.30f) : surface;
        if (button.isEnabled() && (hover || down))
            fill = fill.interpolatedWith (accent, down ? 0.24f : 0.13f);

        g.setColour (fill.withMultipliedAlpha (button.isEnabled() ? 1.0f : 0.55f));
        g.fillRoundedRectangle (bounds, 7.0f);
        const auto outline = on && button.isEnabled() ? accent.withAlpha (0.78f) : border;
        g.setColour (button.hasKeyboardFocus (false) ? accent : outline);
        g.drawRoundedRectangle (bounds, 7.0f, 1.0f);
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

struct DeReverbEditor::LevelMeter final : juce::Component, juce::SettableTooltipClient
{
    explicit LevelMeter (bool header, juce::Colour fill) : inHeader (header), colour (fill) {}

    void update (float peak, double elapsed)
    {
        const auto seconds = static_cast<float> (elapsed);
        const auto fall = std::pow (10.0f, -24.0f * seconds / 20.0f);
        level = juce::jmax (peak, level * fall);
        holdSeconds -= seconds;
        if (peak >= held) { held = peak; holdSeconds = 0.7f; }
        else if (holdSeconds <= 0) held = juce::jmax (level, held * fall);
        clipSeconds = peak > 1.0f ? 0.8f : juce::jmax (0.0f, clipSeconds - seconds);
        if (level < 0.001f) level = 0;
        if (held < 0.001f) held = 0;
        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        auto area = getLocalBounds().toFloat();
        if (inHeader)
        {
            g.setColour (muted);
            g.setFont (juce::FontOptions { 10.0f, juce::Font::bold });
            g.drawText ("INPUT", area.removeFromLeft (43), juce::Justification::centredLeft);
            auto value = area.removeFromRight (65);
            g.setFont (juce::FontOptions { 10.5f });
            const auto db = level > 0 ? juce::String (juce::Decibels::gainToDecibels (level), 1) + " dBFS"
                                      : juce::String::fromUTF8 ("−∞");
            g.drawText (db, value, juce::Justification::centredRight);
            area.reduce (2, 0);
        }
        auto clip = area.removeFromRight (8).withSizeKeepingCentre (4, 4);
        area.removeFromRight (3);
        const auto bar = area.withHeight (6).withCentre (area.getCentre());
        g.setColour (juce::Colours::white.withAlpha (0.10f));
        g.fillRoundedRectangle (bar, 3);
        const auto proportion = [] (float gain)
        {
            return juce::jlimit (0.0f, 1.0f, (juce::Decibels::gainToDecibels (gain, -60.0f) + 60.0f) / 66.0f);
        };
        if (level > 0)
        {
            g.setColour (colour);
            g.fillRoundedRectangle (bar.withWidth (bar.getWidth() * proportion (level)), 3);
        }
        // Unity tick and held peak make brief transients visible without
        // turning the compact meter into another numeric level control.
        g.setColour (juce::Colours::white.withAlpha (0.35f));
        const auto unityX = bar.getX() + bar.getWidth() * (60.0f / 66.0f);
        g.drawVerticalLine (juce::roundToInt (unityX), bar.getY() - 1, bar.getBottom() + 1);
        if (held > 0)
        {
            const auto peakX = bar.getX() + bar.getWidth() * proportion (held);
            g.setColour (text.withAlpha (0.8f));
            g.fillRect (peakX - 0.5f, bar.getY(), 1.0f, bar.getHeight());
        }
        g.setColour (clipSeconds > 0 ? juce::Colour::fromRGB (239, 68, 68)
                                    : juce::Colours::white.withAlpha (0.09f));
        g.fillEllipse (clip);
    }

    bool inHeader;
    juce::Colour colour;
    float level = 0, held = 0, holdSeconds = 0, clipSeconds = 0;
};

DeReverbEditor::DeReverbEditor (DeReverbProcessor& p)
    : AudioProcessorEditor (p), owner (p), theme (std::make_unique<LookAndFeel>())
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
    auto& modelParameter = static_cast<juce::AudioParameterChoice&> (*p.parameters.getParameter ("mode"));
#if DEREVERB_LOCAL_MODEL_SET
    model.addItem (modelParameter.choices[2], 3);
#else
    model.addItem (modelParameter.choices[1], 2);
#endif
    model.addItem (modelParameter.choices[0], 1);
#if DEREVERB_LOCAL_MODEL_SET
    model.addItem (modelParameter.choices[1], 2);
#endif
    model.setName ("Model");
    model.setJustificationType (juce::Justification::centredLeft);
    addAndMakeVisible (model);
    modelAttachment = std::make_unique<juce::ParameterAttachment> (modelParameter,
        [this] (float value)
        {
            model.setSelectedId (juce::roundToInt (value) + 1, juce::dontSendNotification);
        }, nullptr);
    model.onChange = [this]
    {
        modelAttachment->setValueAsCompleteGesture (static_cast<float> (model.getSelectedId() - 1));
#if DEREVERB_LOCAL_MODEL_SET
        owner.applyProcessingOptions();
#endif
    };
    modelAttachment->sendInitialUpdate();
    debugEnable.setClickingTogglesState (true);
    debugEnable.setToggleState (owner.isDebugLogging(), juce::dontSendNotification);
    debugEnable.setTooltip ("Record control changes, late inference results and callback timing. No audio is recorded.");
    debugEnable.onClick = [this]
    {
        if (! owner.setDebugLogging (debugEnable.getToggleState()))
        {
            debugEnable.setToggleState (false, juce::dontSendNotification);
            debugEnable.setTooltip ("Could not create a debug log in Documents/DeReverbLogs.");
        }
        showDebugLog.setEnabled (owner.getDebugLogFile().existsAsFile());
    };
    showDebugLog.onClick = [this] { owner.getDebugLogFile().revealToUser(); };
    showDebugLog.setEnabled (owner.getDebugLogFile().existsAsFile());
    advancedSettings.setClickingTogglesState (true);
    advancedSettings.onClick = [this]
    {
        const auto expanded = advancedSettings.getToggleState();
        for (auto* button : { &asyncMode, &safeMode, &debugEnable, &showDebugLog })
            button->setVisible (expanded);
        gpuEnable.setVisible (expanded && owner.hasGpuAcceleration());
        setSize (editorWidth, expanded ? expandedHeight : collapsedHeight);
    };
    addAndMakeVisible (advancedSettings);
    asyncMode.setClickingTogglesState (true);
    asyncMode.setTooltip ("Use the inference worker. Turn off to process on the audio thread with lower latency. Switch with playback stopped.");
    addChildComponent (asyncMode);
    safeMode.setName ("Safe mode");
    safeMode.setClickingTogglesState (true);
    safeMode.setTooltip ("In Async mode, keep a 256 ms reserve to tolerate short inference stalls. Switch with playback stopped.");
    safeModeAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (p.parameters, "safeMode", safeMode);
    safeMode.onClick = [this] { owner.applyProcessingOptions(); };
    addChildComponent (safeMode);
    syncModeAttachment = std::make_unique<juce::ParameterAttachment> (*p.parameters.getParameter ("syncMode"),
        [this] (float value) { updateAsyncMode (value); }, nullptr);
    asyncMode.onClick = [this]
    {
        syncModeAttachment->setValueAsCompleteGesture (asyncMode.getToggleState() ? 0.f : 1.f);
        owner.applyProcessingOptions();
    };
    syncModeAttachment->sendInitialUpdate();
    gpuEnable.setName("GPU acceleration");
    gpuEnable.setClickingTogglesState(true);
    gpuEnable.onClick=[this]{owner.setGpuEnabled(gpuEnable.getToggleState());};
    addChildComponent(gpuEnable);
    addChildComponent (debugEnable);
    addChildComponent (showDebugLog);
    for (auto* button : { &advancedSettings, &asyncMode, &safeMode, &gpuEnable, &debugEnable, &showDebugLog })
        button->setMouseClickGrabsKeyboardFocus (false);
    warningLamp.setName ("Processing overload indicator");
    warningLamp.setText (juce::String::fromUTF8 ("●"), juce::dontSendNotification);
    warningLamp.setFont (juce::FontOptions { 18.0f });
    warningLamp.setColour (juce::Label::textColourId, juce::Colour::fromRGB (255, 70, 70));
    warningLamp.setJustificationType (juce::Justification::centred);
    warningText.setName ("Processing overload warning");
    warningText.setText ("Plugin cannot keep up\nPossibly high CPU load", juce::dontSendNotification);
    warningText.setFont (juce::FontOptions { 12.0f, juce::Font::bold });
    warningText.setColour (juce::Label::textColourId, juce::Colour::fromRGB (255, 145, 145));
    warningText.setJustificationType (juce::Justification::centredLeft);
    for (auto* label : { &warningLamp, &warningText })
    {
        label->setTooltip ("A processing deadline was missed or audio input was dropped. Try reducing FX load or increasing the audio buffer. The bulb holds for 2 seconds; this message holds for 30 seconds after the last failure.");
        addChildComponent (*label);
    }
    updateProcessingWarning();
    updateStemAppearance();
    inputMeter = std::make_unique<LevelMeter> (true, secondary);
    cleanMeter = std::make_unique<LevelMeter> (false, juce::Colour::fromRGB (132, 226, 44));
    reverbMeter = std::make_unique<LevelMeter> (false, accent);
    inputMeter->setName ("Input level");
    cleanMeter->setName ("Clean level meter");
    reverbMeter->setName ("Reverb level meter");
    inputMeter->setTooltip ("Input peak level. All meters span -60 to +6 dBFS; the tick marks 0 dBFS.");
    cleanMeter->setTooltip ("Clean signal before its level and Enable controls. Peak hold and overload indicator.");
    reverbMeter->setTooltip ("Removed signal before its level and Enable controls. Remains visible when Reverb monitoring is off.");
    for (auto* meter : { inputMeter.get(), cleanMeter.get(), reverbMeter.get() }) addAndMakeVisible (*meter);
    owner.levelMeters.setActive (true);
    lastMeterUpdate = juce::Time::getMillisecondCounterHiRes();
    startTimerHz (30);
    setSize (editorWidth, collapsedHeight);
}

DeReverbEditor::~DeReverbEditor()
{
    stopTimer();
    owner.levelMeters.setActive (false);
    setLookAndFeel (nullptr);
}

void DeReverbEditor::parentHierarchyChanged()
{
#if JUCE_WINDOWS
    // JUCE 8 defaults to Direct2D. Wine's implementation can corrupt clipped
    // paths and gradients; select the software backend once the host attaches
    // the editor to a native peer. Native Windows keeps its default renderer.
    const auto ntdll = GetModuleHandleW (L"ntdll.dll");
    if (ntdll != nullptr && GetProcAddress (ntdll, "wine_get_version") != nullptr)
        if (auto* peer = getPeer())
        {
            const auto software = peer->getAvailableRenderingEngines().indexOf ("Software Renderer");
            if (software >= 0 && peer->getCurrentRenderingEngine() != software)
                peer->setCurrentRenderingEngine (software);
        }
#endif
}

void DeReverbEditor::updateAsyncMode (float syncValue)
{
    constexpr bool forcedAsync = false;
    const auto async = forcedAsync || syncValue < 0.5f;
    if (asyncMode.getToggleState() != async)
    {
        // JUCE only applies toggle changes to an enabled button.
        asyncMode.setEnabled (true);
        asyncMode.setToggleState (async, juce::dontSendNotification);
    }
    asyncMode.setEnabled (! forcedAsync);
    safeMode.setEnabled (async);
}

void DeReverbEditor::timerCallback()
{
    gpuEnable.setToggleState(owner.isGpuRequested(),juce::dontSendNotification);
    gpuEnable.setButtonText (owner.hasGpuFailed() ? "Retry GPU" : owner.isGpuLoading() ? "Loading GPU" : "GPU acceleration");
    gpuEnable.setTooltip(owner.gpuStatus());
    updateProcessingWarning();
    const auto now = juce::Time::getMillisecondCounterHiRes();
    const auto elapsed = juce::jlimit (0.0, 0.25, (now - lastMeterUpdate) / 1000.0);
    lastMeterUpdate = now;
    const auto peaks = owner.levelMeters.readAndReset();
    inputMeter->update (peaks.input, elapsed);
    cleanMeter->update (peaks.clean, elapsed);
    reverbMeter->update (peaks.reverb, elapsed);
}

void DeReverbEditor::updateProcessingWarning()
{
    const auto state = owner.processingWarningState();
    const bool changed = warningText.isVisible() != state.message;
    warningLamp.setVisible (state.lamp);
    warningText.setVisible (state.message);
    if (changed) repaint (0, 0, 395, 55);
}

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
    g.fillRect (getLocalBounds().removeFromTop (56));
    g.setColour (border); g.drawHorizontalLine (55, 0, static_cast<float> (getWidth()));
    if (! warningText.isVisible())
    {
        if (logo) logo->drawWithin (g, { 16, 8, 36, 36 }, juce::RectanglePlacement::centred, 1.0f);
        g.setColour (text); g.setFont (juce::FontOptions { 20.0f, juce::Font::bold });
        const auto titleFont = g.getCurrentFont();
        const auto titleWidth = juce::GlyphArrangement::getStringWidth (titleFont, "DEREVERB");
        g.drawFittedText ("DEREVERB", { 59, 10, juce::roundToInt (titleWidth) + 2, 34 }, juce::Justification::centredLeft, 1);
        const auto echoX = 59.0f + titleWidth + 9.0f;
        // Small echo mark follows the product-specific marks in the other plugins.
        g.setColour (accent.withAlpha (0.65f));
        for (int i = 0; i < 3; ++i)
        {
            const auto radius = 5.0f + static_cast<float> (i) * 5.0f;
            juce::Path arc;
            arc.addCentredArc (echoX, 27, radius, radius, 0,
                               juce::MathConstants<float>::pi * 0.22f,
                               juce::MathConstants<float>::pi * 0.78f, true);
            g.strokePath (arc, juce::PathStrokeType (1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }
    }
    const juce::Rectangle<float> card { 16, 64, 608, 258 };
    g.setColour (juce::Colours::white.withAlpha (0.045f)); g.fillRoundedRectangle (card, 10);
    g.setColour (border); g.drawRoundedRectangle (card.reduced (0.5f), 10, 1);
    g.drawVerticalLine (320, 82, 306);
    if (advancedSettings.getToggleState())
    {
        const juce::Rectangle<float> panel { 16, 378, 608, 48 };
        g.setColour (juce::Colours::white.withAlpha (0.045f));
        g.fillRoundedRectangle (panel, 8);
        g.setColour (border);
        g.drawRoundedRectangle (panel.reduced (0.5f), 8, 1);
    }
}

void DeReverbEditor::resized()
{
    cleanLabel.setBounds (48, 72, 256, 26);
    reverbLabel.setBounds (336, 72, 256, 26);
    clean.setBounds (66, 96, 220, 165);
    reverb.setBounds (354, 96, 220, 165);
    cleanMeter->setBounds (104, 268, 144, 10);
    reverbMeter->setBounds (392, 268, 144, 10);
    cleanEnable.setBounds (120, 286, 112, 28);
    reverbEnable.setBounds (408, 286, 112, 28);
    inputMeter->setBounds (399, 12, 225, 30);
    warningLamp.setBounds (16, 17, 18, 22);
    warningText.setBounds (38, 8, 350, 40);
    model.setBounds (16, 334, 224, 30);
    advancedSettings.setBounds (488, 334, 136, 30);
    asyncMode.setBounds (26, 387, 104, 30);
    safeMode.setBounds (138, 387, 108, 30);
    gpuEnable.setBounds (254, 387, 142, 30);
    debugEnable.setBounds (430, 387, 88, 30);
    showDebugLog.setBounds (526, 387, 88, 30);
}
