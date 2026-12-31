#include "PluginEditor.h"
#include "SignalColours.h"
#include "PeakHold.h"
#include "HistoryPanel.h"
#include "SpectrumPanel.h"
#include <DeReverbArtwork.h>
#if DEREVERB_LOCAL_MODEL_SET
 #include <DeReverbNotices.h>
#endif
#include <cmath>
#if JUCE_WINDOWS
 #include "WindowsHost.h"
#endif

namespace
{
namespace palette = dereverb::signalColours;
const auto background = juce::Colour::fromRGB (36, 16, 58);
const auto surface = juce::Colour::fromRGB (47, 23, 71);
const auto primary = juce::Colour::fromRGB (138, 43, 226);
const auto faceplate = juce::Colour (0xff2a163e);
const auto ink = juce::Colour (0xfff3eafd);
const auto engraving = juce::Colour (0xffd0bce8);
const auto hairline = juce::Colour (0x21ffffff);
const auto& accent = palette::violet;
const auto text = juce::Colours::white;
using palette::secondary;
const auto& amber = palette::monitor;
const auto teal = juce::Colour (0xff7cddc6);
const auto red = juce::Colour::fromRGB (255, 121, 131);
using palette::muted;
const auto border = juce::Colours::white.withAlpha (0.10f);
constexpr int editorWidth = 640;
constexpr int historyTop = 104;
constexpr int historySpace = 172;
constexpr int dialTop = historyTop + historySpace;
constexpr int dialHeight = 158;
constexpr int simpleHeight = dialTop + dialHeight + 58;
constexpr int advancedHeight = simpleHeight + 48;
constexpr int margin = 16;
constexpr int controlHeight = 32;
constexpr int controlGap = 8;
constexpr int bandsWidth = 504;
#if DEREVERB_LOCAL_MODEL_SET

constexpr int qualityAId = dereverb::modelChoiceForSlot (int (dereverb::RoomModel::wide)) + 1;
constexpr int qualityBId = dereverb::modelChoiceForSlot (int (dereverb::RoomModel::alternate)) + 1;
constexpr int bestModelId = dereverb::modelChoiceForSlot (int (dereverb::RoomModel::large)) + 1;
const char* modelCost (int id)
{
    return id > 0 && id <= int (dereverb::hostModels.size())
        ? dereverb::hostModels[static_cast<size_t> (id - 1)].cpuCost : "Medium";
}
juce::String milliseconds (int ms)
{
    if (ms < 0) return juce::String::fromUTF8 ("—");
    auto value = juce::String (ms);
    if (ms >= 1000) value = value.dropLastCharacters (3) + "," + value.getLastCharacters (3);
    return value + " ms";
}
const auto adviceColour = juce::Colour::fromRGB (255, 202, 112);
#endif
const juce::Identifier headerIcon { "headerIcon" };
enum HeaderIcon { noIcon, deltaIcon, bypassIcon, settingsIcon };
constexpr int captionHeight = 16;
constexpr int headerButtonTop = 5;
const juce::Identifier lockIcon { "lockIcon" };
const juce::Identifier powerIcon { "powerIcon" };
const juce::Identifier monitorIcon { "monitorIcon" };
const juce::Identifier stageTab { "stageTab" };
constexpr int openVinoItem = 1, onnxItem = 2;
const auto saveTooltip = "Use this view, scale, model, Auto Learn, room filter, CPU runtime, CPU threads, both Save RAM preferences, Async, Safe and GPU for new instances on this computer. The learned room and signal levels stay with this project.";

void drawCheck (juce::Graphics& g, juce::Point<float> centre, juce::Colour colour)
{
    juce::Path check;
    check.startNewSubPath (centre.x - 5, centre.y);
    check.lineTo (centre.x - 1.5f, centre.y + 3.5f);
    check.lineTo (centre.x + 5, centre.y - 4);
    g.setColour (colour);
    g.strokePath (check, juce::PathStrokeType (1.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
}

// Bypass symbol adapted from SmartDucking (RusAD32/SmartDucking, d258872f).
void drawBypassIcon (juce::Graphics& graphics,
                     juce::Rectangle<float> bounds,
                     juce::Colour colour)
{
    const auto size = juce::jmin (18.0f, juce::jmin (bounds.getWidth(), bounds.getHeight()));
    bounds = bounds.withSizeKeepingCentre (size, size * 0.72f);
    const auto left = bounds.getX();
    const auto right = bounds.getRight();
    const auto centreY = bounds.getCentreY();
    const auto splitX = left + bounds.getWidth() * 0.27f;
    const auto mergeX = left + bounds.getWidth() * 0.73f;
    const auto upperY = bounds.getY() + 1.0f;
    const auto lowerY = bounds.getBottom() - 1.0f;

    juce::Path signal;
    signal.startNewSubPath (left, centreY);
    signal.lineTo (splitX, centreY);
    signal.cubicTo (splitX + 1.5f, upperY,
                    mergeX - 1.5f, upperY,
                    mergeX, centreY);
    signal.lineTo (right, centreY);
    signal.startNewSubPath (splitX, centreY);
    signal.cubicTo (splitX + 1.5f, lowerY,
                    mergeX - 1.5f, lowerY,
                    mergeX, centreY);

    graphics.setColour (colour);
    graphics.strokePath (signal, juce::PathStrokeType (1.8f,
                                                        juce::PathStrokeType::curved,
                                                        juce::PathStrokeType::rounded));
    graphics.fillEllipse (juce::Rectangle<float> (3.4f, 3.4f).withCentre ({ splitX, centreY }));
    graphics.fillEllipse (juce::Rectangle<float> (3.4f, 3.4f).withCentre ({ mergeX, centreY }));
}

void drawSettingsIcon (juce::Graphics& g, juce::Rectangle<float> bounds, juce::Colour colour)
{
    const auto centre = bounds.getCentre();
    auto gear = juce::Path();
    for (int tooth = 0; tooth < 8; ++tooth)
    {
        constexpr std::array<float, 4> radii { 6.0f, 8.5f, 8.5f, 6.0f };
        for (std::size_t edge = 0; edge < radii.size(); ++edge)
        {
            const auto angle = juce::MathConstants<float>::twoPi
                             * (static_cast<float> (tooth) + 0.25f * static_cast<float> (edge)) / 8.0f;
            const auto point = centre.getPointOnCircumference (radii[edge], angle);
            if (tooth == 0 && edge == 0) gear.startNewSubPath (point);
            else gear.lineTo (point);
        }
    }
    gear.closeSubPath();
    gear.setUsingNonZeroWinding (false);
    gear.addEllipse (juce::Rectangle<float> (6.6f, 6.6f).withCentre (centre));
    g.setColour (colour);
    g.fillPath (gear);
}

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
    bool keyboardNavigation = false;

    void showKeyboardFocus (bool show)
    {
        // JUCE can give a button focus when a popup closes, even when the
        // button itself never grabs focus on click. Only highlight keyboard use.
        if (keyboardNavigation == show) return;
        keyboardNavigation = show;
        if (auto* focused = juce::Component::getCurrentlyFocusedComponent())
            if (editor.isParentOf (focused)) focused->repaint();
    }

    explicit LookAndFeel (DeReverbEditor& parent) : editor (parent)
    {
        setColour (juce::PopupMenu::backgroundColourId, background);
        setColour (juce::PopupMenu::textColourId, text);
        setColour (juce::PopupMenu::highlightedBackgroundColourId, primary.withAlpha (0.35f));
        setColour (juce::PopupMenu::highlightedTextColourId, text);
        setColour (juce::ComboBox::textColourId, text);
        setColour (juce::ScrollBar::thumbColourId, accent);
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

    juce::Slider::SliderLayout getSliderLayout (juce::Slider& slider) override
    {
        auto layout = LookAndFeel_V4::getSliderLayout (slider);
        if (slider.getSliderStyle() == juce::Slider::RotaryHorizontalVerticalDrag)
        {
            // Mirror each pair so the knobs flank the live bypass. The outer
            // columns hold a label, precise entry and (on Neural) a mute button.
            const bool left = slider.getName() == "Clean Voice" || slider.getName() == "Spectral Strength";
            const bool stem = slider.getName() == "Clean Voice" || slider.getName() == "Extracted Reverb";
            const int half = slider.getWidth() / 2;
            layout.sliderBounds = { left ? half : 0, 0, half, slider.getHeight() };
            layout.textBoxBounds = { (left ? 0 : half) + (half - 112) / 2, stem ? 38 : 57, 112, 30 };
        }
        return layout;
    }

    void drawLabel (juce::Graphics& g, juce::Label& label) override
    {
        if (dynamic_cast<juce::Slider*> (label.getParentComponent()) != nullptr && ! label.isBeingEdited())
        {
            const auto r = label.getLocalBounds().toFloat().reduced (0.5f);
            const bool hot = label.isEnabled() && label.isMouseOver();
            g.setColour (juce::Colour (0xff20102f));
            g.fillRoundedRectangle (r, 4);
            g.setColour (hot ? primary : hairline);
            g.drawRoundedRectangle (r, 4, 1);
            g.setColour (ink);
            g.setFont (juce::FontOptions { 17.0f });
            g.drawFittedText (label.getText(), label.getLocalBounds().reduced (3, 0), juce::Justification::centred, 1);
            return;
        }
        LookAndFeel_V4::drawLabel (g, label);
    }

    void drawRotarySlider (juce::Graphics& g, int x, int y, int width, int height,
                           float position, float start, float end, juce::Slider& slider) override
    {
        const auto bounds = juce::Rectangle<float> (static_cast<float> (x), static_cast<float> (y),
                                                   static_cast<float> (width), static_cast<float> (height));
        const auto centre = bounds.getCentre();
        const float radius = 32.f;
        const auto angle = start + position * (end - start);
        const auto disc = [centre] (float r) { return juce::Rectangle<float> (2 * r, 2 * r).withCentre (centre); };
        const auto pointAt = [centre] (float a, float r)
        {
            return centre + juce::Point<float> (std::sin (a) * r, -std::cos (a) * r);
        };
        // Engraved graduations follow the actual angular taper.
        const int divisions = 32;
        for (int i = 1; i < divisions; ++i)
        {
            if (i == divisions / 2) continue;
            const auto a = start + (end - start) * float (i) / float (divisions);
            const bool major = i % 4 == 0;
            g.setColour (engraving.withAlpha (major ? 0.84f : 0.45f));
            g.drawLine ({ pointAt (a, 42), pointAt (a, major ? 47 : 44.5f) }, major ? 1.3f : 1.0f);
        }
        juce::Path track, value;
        track.addCentredArc (centre.x, centre.y, 37.5f, 37.5f, 0, start, end, true);
        value.addCentredArc (centre.x, centre.y, 37.5f, 37.5f, 0, start, angle, true);
        const auto stroke = juce::PathStrokeType (4.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded);
        g.setColour (juce::Colour (0xff52396a));
        g.strokePath (track, stroke);
        if (slider.isEnabled())
        {
            g.setGradientFill (juce::ColourGradient (juce::Colour (0xff9138ff), centre.x, centre.y + radius,
                                                    juce::Colour (0xffdb9bff), centre.x, centre.y - radius, false));
        }
        else g.setColour (engraving.withAlpha (0.65f));
        g.strokePath (value, stroke);

        g.setColour (juce::Colours::black.withAlpha (0.32f));
        g.fillEllipse (disc (radius + 1).translated (0, 2.0f));
        g.setColour (juce::Colour (0xff140922));
        g.fillEllipse (disc (radius + 1));
        juce::ColourGradient rim (juce::Colour (0xffa480d0), centre.x, centre.y - radius,
                                  juce::Colour (0xff291639), centre.x, centre.y + radius, false);
        rim.addColour (0.24, juce::Colour (0xff6a4990));
        rim.addColour (0.78, juce::Colour (0xff46276a));
        g.setGradientFill (rim);
        g.fillEllipse (disc (radius));
        g.setGradientFill (juce::ColourGradient (juce::Colour (0xff5a337f), centre.x, centre.y - radius,
                                                juce::Colour (0xff29103f), centre.x, centre.y + radius, false));
        g.fillEllipse (disc (radius - 3.0f));
        g.setColour (juce::Colours::black.withAlpha (0.36f));
        g.drawEllipse (disc (radius - 3.0f), 1.0f);
        g.setColour (text);
        g.drawLine ({ pointAt (angle, 13), pointAt (angle, 30) }, 3.0f);
        g.setFont (juce::FontOptions { 12.5f });
        const auto drawMark = [&] (float tickAngle, const juce::String& label)
        {
            const auto r = radius + 18.0f;
            const auto point = centre + juce::Point<float> (std::sin (tickAngle) * r, -std::cos (tickAngle) * r);
            g.setColour (engraving);
            g.drawText (label, juce::Rectangle<float> (42, 16).withCentre (point), juce::Justification::centred);
        };
        const auto percent = slider.getName() == "Spectral Strength";
        const auto time = slider.getName() == "Tail Time";
        drawMark (start, time ? juce::String ("100") : percent ? juce::String ("0") : juce::String::fromUTF8 ("−∞"));
        drawMark ((start + end) * 0.5f, time ? "450" : percent ? "50" : "0");
        drawMark (end, time ? "1500" : percent ? "100" : "+6");
    }

    void drawToggleButton (juce::Graphics& g, juce::ToggleButton& button, bool hover, bool) override
    {
        const auto on = button.getToggleState();
        auto bounds = button.getLocalBounds().toFloat().reduced (1);
        if (button.getName() == "Save RAM")
        {
            const auto tick = juce::Rectangle<float> (10, bounds.getCentreY() - 7, 14, 14);
            g.setColour (on ? accent : hover ? secondary : engraving);
            if (on) g.fillRoundedRectangle (tick, 3);
            else g.drawRoundedRectangle (tick, 3, 1.25f);
            if (on)
            {
                juce::Path check;
                check.startNewSubPath (tick.getX() + 3, tick.getY() + 7);
                check.lineTo (tick.getX() + 6, tick.getY() + 10);
                check.lineTo (tick.getX() + 11, tick.getY() + 4);
                g.setColour (juce::Colour (0xff21132d));
                g.strokePath (check, juce::PathStrokeType (1.8f));
            }
            if (keyboardNavigation && button.hasKeyboardFocus (false))
            {
                g.setColour (accent);
                g.drawRoundedRectangle (bounds, 4, 1);
            }
            g.setColour (on || hover ? text : secondary);
            g.setFont (juce::FontOptions { 13.5f });
            g.drawText (button.getButtonText(), bounds.withTrimmedLeft (31), juce::Justification::centredLeft);
            return;
        }
        g.setColour (on ? juce::Colour (0xff412933)
                        : ink.withAlpha (hover ? 0.13f : 0.04f));
        g.fillRoundedRectangle (bounds, 4);
        g.setColour (keyboardNavigation && button.hasKeyboardFocus (false) ? accent
                     : on ? amber.withAlpha (0.28f) : hover ? engraving : hairline);
        g.drawRoundedRectangle (bounds, 4, 1);
        const auto c = bounds.getCentre();
        g.setColour (on ? amber : engraving.withAlpha (0.6f));
        g.fillEllipse (c.x - 30, c.y - 3, 6, 6);
        g.setColour (on ? amber : secondary);
        g.setFont (juce::FontOptions { 13.5f });
        g.drawText (on ? "Muted" : button.getButtonText(), bounds.translated (6, 0), juce::Justification::centred);
    }

    juce::Font getTextButtonFont (juce::TextButton&, int) override
    {
        return juce::Font (juce::FontOptions { 13.5f });
    }

    // Keep the entire hit area stationary while the icon moves up to make
    // room for its caption. Moving the component would retrigger mouse exit.
    static juce::Rectangle<float> headerFace (const juce::Button& button, bool caption)
    {
        return button.getLocalBounds().withSizeKeepingCentre (controlHeight, controlHeight)
                     .withY (caption ? 0 : 12 - headerButtonTop).toFloat();
    }

    void drawButtonText (juce::Graphics& g, juce::TextButton& button, bool hover, bool down) override
    {
        const bool monitoring = button.getProperties().getWithDefault (monitorIcon, false);
        const auto colour = monitoring && button.getToggleState() ? amber : button.getToggleState() || hover ? text : secondary;
        if (static_cast<bool> (button.getProperties().getWithDefault (lockIcon, false)))
        {
            const auto c = button.getLocalBounds().toFloat().getCentre();
            const auto x = c.x + (button.getToggleState() ? 0.f : 4.f);
            g.setColour (button.isEnabled() ? colour : muted.withAlpha (0.65f));
            g.drawRoundedRectangle (c.x - 7, c.y - 1, 14, 10, 2, 1.65f);
            g.fillEllipse (c.x - 1.5f, c.y + 2.5f, 3, 3);
            juce::Path shackle;
            shackle.startNewSubPath (x - 4, c.y - 1);
            shackle.lineTo (x - 4, c.y - 5);
            shackle.addCentredArc (x, c.y - 5, 4, 4, 0, -juce::MathConstants<float>::halfPi,
                                   juce::MathConstants<float>::halfPi);
            shackle.lineTo (x + 4, c.y - (button.getToggleState() ? 1.f : 4.f));
            g.strokePath (shackle, juce::PathStrokeType (1.7f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
            return;
        }
        if (static_cast<bool> (button.getProperties().getWithDefault (powerIcon, false)))
        {
            const auto c = button.getLocalBounds().toFloat().getCentre();
            g.setColour (button.getToggleState() ? muted.withAlpha (0.68f) : juce::Colour (0xffbe88ff));
            juce::Path power;
            power.addCentredArc (c.x, c.y + 0.8f, 7, 7, 0, 0.64f, 5.64f, true);
            power.startNewSubPath (c.x, c.y - 8);
            power.lineTo (c.x, c.y);
            g.strokePath (power, juce::PathStrokeType (1.9f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
            return;
        }
        const int icon = button.getProperties().getWithDefault (headerIcon, noIcon);
        if (icon == noIcon)
        {
            if (monitoring)
            {
                g.setColour (button.getToggleState() ? amber : ink.withMultipliedAlpha (button.isEnabled() ? 1.f : 0.6f));
                g.setFont (juce::FontOptions { 13.5f });
                g.drawText (button.getButtonText(), button.getLocalBounds(), juce::Justification::centred);
                return;
            }
            juce::LookAndFeel_V4::drawButtonText (g, button, hover, down);
            return;
        }

        const auto face = headerFace (button, hover || down);
        if (icon == bypassIcon)
            drawBypassIcon (g, face, colour);
        else if (icon == settingsIcon)
            drawSettingsIcon (g, face, colour);
        else
        {
            const auto c = face.getCentre();
            juce::Path symbol;
            symbol.addTriangle (c.x, c.y - 8.0f, c.x + 8.5f, c.y + 7.0f, c.x - 8.5f, c.y + 7.0f);
            g.setColour (colour);
            g.strokePath (symbol, juce::PathStrokeType (2.2f, juce::PathStrokeType::curved));
        }
        if (hover || down)
        {
            g.setColour (colour);
            g.setFont (juce::FontOptions { 12.0f });
            g.drawFittedText (button.getButtonText(), button.getLocalBounds().removeFromBottom (captionHeight),
                              juce::Justification::centred, 1);
        }
    }

    void drawButtonBackground (juce::Graphics& g, juce::Button& button, const juce::Colour&,
                               bool hover, bool down) override
    {
        const auto face = button.getProperties().contains (headerIcon) ? headerFace (button, hover || down)
                                                                      : button.getLocalBounds().toFloat();
        const auto bounds = face.reduced (0.5f);
        const bool on = button.getToggleState();
        const bool focus = keyboardNavigation && button.hasKeyboardFocus (false);
        if (button.getProperties().contains (stageTab))
        {
            if (on || hover || down)
            {
                g.setColour (accent.withAlpha (down ? 0.20f : 0.10f));
                g.fillRect (bounds);
            }
            if (on)
            {
                g.setColour (accent);
                g.fillRect (0, button.getHeight() - 2, button.getWidth(), 2);
            }
            if (focus) { g.setColour (accent); g.drawRect (bounds); }
            return;
        }
        const bool power = button.getProperties().contains (powerIcon);
        const bool monitor = button.getProperties().contains (monitorIcon);
        const bool comparison = monitor && ! button.getProperties().contains (headerIcon);
        const bool tool = power || button.getProperties().contains (headerIcon) || button.getProperties().contains (lockIcon);
        const bool active = on && ! power;
        if (tool && ! active && ! focus && ! hover && ! down) return;
        const auto lit = monitor && active;
        auto fill = lit ? juce::Colour (0xff513423) : comparison ? ink.withAlpha (0.045f)
                        : active ? primary.withAlpha (0.27f) : secondary.withAlpha (0.065f);
        if (button.isEnabled() && (hover || down)) fill = fill.interpolatedWith (accent, down ? 0.35f : 0.16f);
        g.setColour (fill.withMultipliedAlpha (button.isEnabled() ? 1.0f : 0.55f));
        g.fillRoundedRectangle (bounds, 4.0f);
        g.setColour (focus ? accent : lit ? amber : active ? accent.withAlpha (0.45f) : comparison ? hairline : border);
        g.drawRoundedRectangle (bounds, 4.0f, 1.0f);
    }

    void drawComboBox (juce::Graphics& g, int width, int height, bool, int, int, int, int,
                        juce::ComboBox&) override
    {
        const auto bounds = juce::Rectangle<float> (0, 0, static_cast<float> (width), static_cast<float> (height)).reduced (0.5f);
        g.setColour (palette::plotBackground); g.fillRoundedRectangle (bounds, 4);
        g.setColour (secondary.withAlpha (0.16f)); g.drawRoundedRectangle (bounds, 4, 1);
        juce::Path arrow;
        arrow.startNewSubPath (static_cast<float> (width) - 23, static_cast<float> (height) * 0.5f - 2);
        arrow.lineTo (static_cast<float> (width) - 18, static_cast<float> (height) * 0.5f + 3);
        arrow.lineTo (static_cast<float> (width) - 13, static_cast<float> (height) * 0.5f - 2);
        g.setColour (secondary); g.strokePath (arrow, juce::PathStrokeType (1.5f));
    }

    DeReverbEditor& editor;
#if DEREVERB_LOCAL_MODEL_SET
    std::array<int, 4> menuLatency {};
    using MenuOptions = juce::PopupMenu::Options;
    MenuOptions getOptionsForComboBoxPopupMenu (juce::ComboBox& box, juce::Label& label) override
    {
        auto options = LookAndFeel_V4::getOptionsForComboBoxPopupMenu (box, label);
        if (&box != &editor.model) return options;
        menuLatency = editor.owner.modelLatencyMs();
        // Keep all four rows visible near a screen edge. JUCE's default
        // overlay aligns the selected item with the box and can clip the rest.
        return options.withItemThatMustBeVisible (0).withMinimumWidth (326).withStandardItemHeight (32);
    }

    void drawPopupMenuSectionHeaderWithOptions (juce::Graphics& g, const juce::Rectangle<int>& area,
                                                 const juce::String& name, const MenuOptions& options) override
    {
        if (options.getTargetComponent() != &editor.model)
            return LookAndFeel_V4::drawPopupMenuSectionHeaderWithOptions (g, area, name, options);
        const auto header = name == "Model";
        g.setColour (border);
        g.fillRect (area.withHeight (1).withY (header ? area.getBottom() - 1 : area.getY()));
        g.setColour (secondary);
        g.setFont (juce::FontOptions { 13.0f });
        if (! header)
        {
            g.drawText (name, area, juce::Justification::centred);
            return;
        }
        auto row = area.reduced (14, 0).withTrimmedLeft (14);
        g.drawText (name, row.removeFromLeft (108), juce::Justification::centredLeft);
        g.drawText ("CPU demand", row.removeFromLeft (92), juce::Justification::centredLeft);
        g.drawText ("Latency", row, juce::Justification::centredRight);
    }

    void drawPopupMenuItemWithOptions (juce::Graphics& g, const juce::Rectangle<int>& area, bool highlight,
                                       const juce::PopupMenu::Item& item, const MenuOptions& options) override
    {
        if (options.getTargetComponent() != &editor.model || item.itemID < 1 || item.itemID > 4)
            return LookAndFeel_V4::drawPopupMenuItemWithOptions (g, area, highlight, item, options);
        if (highlight) g.fillAll (primary.withAlpha (0.38f));
        auto row = area.reduced (14, 0).withTrimmedLeft (14);
        if (item.isTicked) drawCheck (g, { float (area.getX() + 14), float (area.getCentreY()) }, teal);
        g.setFont (juce::FontOptions { 14.0f, juce::Font::bold });
        g.setColour (text);
        g.drawText (item.itemID == bestModelId ? juce::String ("Maximum") : item.text,
                    row.removeFromLeft (108), juce::Justification::centredLeft);
        g.setFont (juce::FontOptions { 14.0f });
        g.setColour (item.itemID == bestModelId ? adviceColour : secondary);
        g.drawText (modelCost (item.itemID), row.removeFromLeft (92), juce::Justification::centredLeft);
        g.drawText (milliseconds (menuLatency[static_cast<size_t> (item.itemID - 1)]), row, juce::Justification::centredRight);
    }
#endif
    juce::Font getComboBoxFont (juce::ComboBox&) override { return juce::Font (juce::FontOptions { 14.0f }); }
    juce::Font getPopupMenuFont() override { return juce::Font (juce::FontOptions { 14.0f }); }
};

struct DeReverbEditor::SettingsPanel : juce::Component
{
    void paint (juce::Graphics& g) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (0.5f);
        g.setColour (surface.darker (0.36f));
        g.fillRoundedRectangle (bounds, 9.0f);
        g.setColour (accent.withAlpha (0.45f));
        g.drawRoundedRectangle (bounds, 9.0f, 1.0f);
    }
};

#if DEREVERB_LOCAL_MODEL_SET
// Created on demand on the message thread. Reading the notices needs neither
// a browser nor filesystem access, even if the host moved the module.
struct DeReverbEditor::LicensePanel final : SettingsPanel
{
    struct Document { const char* title; const char* resource; };
    static constexpr Document documents[] {
        { "Model terms & training credits", "TrainingData_txt" },
        { "Langswap Dialogs OpenRAIL", "LangswapOpenRAIL_md" },
        { "Copyright concerns", "CopyrightContact_txt" },
        { "Third-party notices", "THIRD_PARTY_NOTICES_md" },
        { "CC0 1.0", "CC0_txt" },
        { "CC BY 4.0", "CCBY40_txt" },
        { "CC BY-SA 4.0", "CCBYSA40_txt" },
        { "CC BY-NC 4.0", "CCBYNC40_txt" },
        { "CC BY-NC-SA 4.0", "CCBYNCSA40_txt" },
        { "Hi-Fi TTS", "HiFiTTS_txt" },
        { "Aachen AIR", "AachenAIR_txt" },
        { "BRUDEX", "BRUDEX_txt" },
        { "RIR Generator", "RIRGenerator_txt" }
    };
    static_assert (std::size (documents) == DeReverbNotices::namedResourceListSize);

    LicensePanel()
    {
        setName ("Licenses & credits");
        setWantsKeyboardFocus (true);
        title.setText (getName(), juce::dontSendNotification);
        title.setColour (juce::Label::textColourId, text);
        title.setFont (juce::FontOptions { 17.0f, juce::Font::bold });
        addAndMakeVisible (title);
        selector.setName ("Choose a notice");
        for (auto& doc : documents) selector.addItem (doc.title, selector.getNumItems() + 1);
        selector.onChange = [this]
        {
            const auto index = selector.getSelectedItemIndex();
            if (! juce::isPositiveAndBelow (index, (int) std::size (documents))) return;
            int size = 0;
            const auto* data = DeReverbNotices::getNamedResource (documents[index].resource, size);
            jassert (data && size > 0);
            auto content = juce::String::fromUTF8 (data, size).replace ("\r\n", "\n");
            // Hide Markdown styling in the reader only. The bundled copy is verbatim.
            if (content.startsWith ("# "))
                content = content.substring (2).replace ("\n## ", "\n").replace ("\n### ", "\n")
                                 .replace ("**", "").replace ("`", "");
            reader.setText (content, false);
            reader.setCaretPosition (0);
            reader.scrollEditorToPositionCaret (0, reader.getHeight() / 2);
        };
        addAndMakeVisible (selector);
        reader.setName ("Notice text");
        reader.setMultiLine (true, true);
        reader.setReadOnly (true);
        reader.setCaretVisible (false);
        reader.setFont (juce::FontOptions { 15.0f });
        reader.setLineSpacing (1.12f);
        reader.setIndents (10, 7);
        reader.setScrollBarThickness (12);
        reader.setColour (juce::TextEditor::backgroundColourId, background);
        reader.setColour (juce::TextEditor::textColourId, text);
        reader.setColour (juce::TextEditor::outlineColourId, border);
        reader.setColour (juce::TextEditor::focusedOutlineColourId, accent);
        reader.setColour (juce::TextEditor::highlightColourId, primary);
        addAndMakeVisible (reader);
        for (auto* button : { &back, &terms, &contact, &files })
        {
            button->setMouseClickGrabsKeyboardFocus (false);
            addAndMakeVisible (*button);
        }
        terms.onClick = [this] { selector.setSelectedId (2, juce::sendNotificationSync); };
        contact.onClick = [this] { selector.setSelectedId (3, juce::sendNotificationSync); };
        auto base = juce::File::getSpecialLocation (juce::File::currentExecutableFile).getParentDirectory();
       #if ! JUCE_WINDOWS
        base = base.getParentDirectory().getChildFile ("Resources");
       #endif
        const auto folder = base.getChildFile ("Licenses");
        files.setVisible (folder.getChildFile ("TrainingData/TrainingData.txt").existsAsFile());
        files.onClick = [folder] { folder.revealToUser(); };
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        // JUCE's read-only editor handles copy/select-all but passes navigation
        // keys to its parent. Keep long notices accessible without a mouse.
        if (key == juce::KeyPress::pageDownKey) return reader.pageDown (false);
        if (key == juce::KeyPress::pageUpKey) return reader.pageUp (false);
        if (key == juce::KeyPress::endKey) return reader.moveCaretToEnd (false);
        if (key == juce::KeyPress::homeKey) return reader.moveCaretToTop (false);
        return false;
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (12);
        auto top = area.removeFromTop (controlHeight);
        back.setBounds (top.removeFromRight (72));
        top.removeFromRight (controlGap);
        title.setBounds (top.removeFromLeft (168));
        selector.setBounds (top);
        auto footer = area.removeFromBottom (controlHeight);
        terms.setBounds (footer.removeFromLeft (156));
        footer.removeFromLeft (controlGap);
        contact.setBounds (footer.removeFromLeft (164));
        files.setBounds (footer.removeFromRight (156));
        reader.setBounds (area.reduced (0, controlGap));
    }

    juce::Label title;
    juce::ComboBox selector;
    juce::TextEditor reader;
    juce::TextButton back { "Back" }, terms { "OpenRAIL terms" },
                     contact { "Copyright concerns" }, files { "Show license files" };
};
#endif

struct DeReverbEditor::LevelMeter final : juce::Component, juce::SettableTooltipClient
{
    explicit LevelMeter (juce::Colour fill) : colour (fill) { setMouseCursor (juce::MouseCursor::PointingHandCursor); }

    void mouseDown (const juce::MouseEvent&) override
    {
        readout.clear();
        held = holdSeconds = 0;
        repaint();
    }

    void update (float peak, double elapsed, double nowMs)
    {
        const auto oldPeak = readout.value();
        const auto oldLevel = level, oldHeld = held;
        readout.update (peak, nowMs);
        const auto seconds = static_cast<float> (elapsed);
        const auto fall = std::pow (10.0f, -24.0f * seconds / 20.0f);
        level = juce::jmax (peak, level * fall);
        holdSeconds -= seconds;
        if (peak >= held) { held = peak; holdSeconds = 0.7f; }
        else if (holdSeconds <= 0) held = juce::jmax (level, held * fall);
        if (level < 0.001f) level = 0;
        if (held < 0.001f) held = 0;
        // Keep the 30 Hz ballistics. The scale is static and the three-second
        // readout rarely changes. Settled meters need no paint at all.
        if (std::abs (oldPeak - readout.value()) > 0.f)
            repaint (getWidth() - 60, 0, 60, getHeight());
        if (std::abs (oldLevel - level) > 0.f || std::abs (oldHeld - held) > 0.f)
            repaint (0, 2, getWidth() - 66, 13);
    }

    void paint (juce::Graphics& g) override
    {
        auto area = getLocalBounds().toFloat();
        auto number = area.removeFromRight (60);
        area.removeFromRight (8);
        const auto bar = area.withHeight (9).translated (0, 4);
        const auto proportion = [] (float gain)
        {
            return juce::jlimit (0.0f, 1.0f, (juce::Decibels::gainToDecibels (gain, -60.0f) + 60.0f) / 66.0f);
        };
        g.setColour (juce::Colours::white.withAlpha (0.15f));
        g.fillRoundedRectangle (bar, 1.5f);
        if (level > 0)
        {
            g.setColour (colour);
            g.fillRoundedRectangle (bar.withWidth (bar.getWidth() * proportion (level)), 1.5f);
        }
        g.setFont (juce::FontOptions { 11.5f });
        for (const int db : { -48, -36, -24, -12, 0 })
        {
            const auto x = juce::roundToInt (bar.getWidth() * (float (db) + 60) / 66);
            g.setColour (juce::Colours::black.withAlpha (0.45f));
            g.drawVerticalLine (x, 4, 13);
            if (g.clipRegionIntersects ({ 0, 15, getWidth(), 15 }))
            {
                g.setColour (engraving);
                g.drawText (juce::String (db), x - 12, 15, 24, 14, juce::Justification::centred);
            }
        }
        if (held > 0)
        {
            const auto peakX = bar.getWidth() * proportion (held);
            g.setColour (background);
            g.fillRect (peakX - 2, 3.0f, 4.0f, 11.0f);
            g.setColour (text);
            g.fillRect (peakX - 1, 3.0f, 2.0f, 11.0f);
        }
        if (! g.clipRegionIntersects (number.toNearestInt())) return;
        g.setColour (ink);
        g.setFont (juce::FontOptions { 13.5f });
        const auto maximum = readout.value();
        g.drawText (maximum > 0 ? juce::String (juce::Decibels::gainToDecibels (maximum), 1) : juce::String ("--"),
                    number.withHeight (16), juce::Justification::centred);
        g.setFont (juce::FontOptions { 11.5f });
        g.setColour (engraving);
        g.drawText ("dBFS", number.withTop (15), juce::Justification::centred);
    }

    const juce::Colour colour;
    PeakHold readout;
    float level = 0, held = 0, holdSeconds = 0;
};

void DeReverbEditor::DeltaButton::mouseDown (const juce::MouseEvent& e)
{
    previous = getToggleState();
    pressedAt = juce::Time::getMillisecondCounterHiRes();
    juce::TextButton::mouseDown (e);
}

void DeReverbEditor::DeltaButton::restoreIfHeld (double now)
{
    if (pressedAt < 0) return;
    const bool held = now - pressedAt >= 300.0;
    pressedAt = -1;
    if (held) setToggleState (previous, juce::sendNotificationSync);
}

void DeReverbEditor::DeltaButton::mouseUp (const juce::MouseEvent& e)
{
    juce::TextButton::mouseUp (e);
    restoreIfHeld (juce::Time::getMillisecondCounterHiRes());
}

DeReverbEditor::EditButton::EditButton (bool redo)
    : juce::TextButton (redo ? "Redo" : "Undo"), forwards (redo)
{
    setName (getButtonText());
    setMouseClickGrabsKeyboardFocus (false);
}

void DeReverbEditor::EditButton::paintButton (juce::Graphics& g, bool hover, bool down)
{
    if (isEnabled() && (hover || down))
    {
        g.setColour (down ? primary.withAlpha (0.5f) : surface);
        g.fillRoundedRectangle (getLocalBounds().toFloat().reduced (1), 6);
    }
    const auto c = getLocalBounds().toFloat().getCentre();
    juce::Path arrow;
    arrow.startNewSubPath (-3, -8);
    arrow.lineTo (-8, -3);
    arrow.lineTo (-3, 2);
    arrow.startNewSubPath (-8, -3);
    arrow.lineTo (2, -3);
    arrow.cubicTo (10, -3, 10, 7, 2, 7);
    arrow.lineTo (-1, 7);
    arrow.applyTransform (juce::AffineTransform::scale (forwards ? -1.f : 1.f, 1.f).translated (c.x, c.y));
    g.setColour (isEnabled() ? (hover ? ::text : secondary) : muted.withAlpha (0.43f));
    g.strokePath (arrow, juce::PathStrokeType (1.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
}

void DeReverbEditor::updateEditButtons()
{
    auto& edits = owner.editorHistory;
    const auto revision = edits.revision();
    if (revision == editRevision) return;
    editRevision = revision;
    for (auto* button : { &undoButton, &redoButton })
    {
        const auto name = edits.nextName (button->forwards);
        button->setEnabled (name.isNotEmpty());
        button->setTooltip (name.isEmpty() ? "Nothing to " + button->getName().toLowerCase()
                                           : button->getName() + " " + name);
    }
}

void DeReverbEditor::applyEdit (bool redo)
{
    if (owner.editorHistory.apply (redo))
    {
        owner.applyProcessingOptions();
        updateRoutingLabels();
        updateProcessingWarning();
        updatePresetName();
        if (bandsPanel) bandsPanel->repaint();
    }
    updateEditButtons();
}

std::unique_ptr<juce::ParameterAttachment> DeReverbEditor::bindToggle (
    juce::TextButton& button, const char* id, const char* name, bool rebuild)
{
    button.setClickingTogglesState (true);
    auto& param = *owner.parameters.getParameter (id);
    // Keep host updates out of onClick, even when the editor is open.
    auto binding = std::make_unique<juce::ParameterAttachment> (param, [&button] (float value)
    {
        // JUCE otherwise ignores host or history changes while a stage is off.
        if (button.getToggleState() == (value >= 0.5f)) return;
        const bool enabled = button.isEnabled();
        if (! enabled) button.setEnabled (true);
        button.setToggleState (value >= 0.5f, juce::dontSendNotification);
        if (! enabled) button.setEnabled (false);
    });
    button.onClick = [this, &button, &param, name, rebuild, attachment = binding.get()]
    {
        dereverb::EditorHistory::Edit edit (owner.editorHistory, param, name);
        attachment->setValueAsCompleteGesture (button.getToggleState() ? 1.f : 0.f);
        if (rebuild) owner.applyProcessingOptions();
        if (&button == &autoLearn) clearSaveMessage();
        updateRoutingLabels();
    };
    binding->sendInitialUpdate();
    return binding;
}

DeReverbEditor::DeReverbEditor (DeReverbProcessor& p)
    : AudioProcessorEditor (p), owner (p), theme (std::make_unique<LookAndFeel> (*this))
{
    setLookAndFeel (theme.get());
    setOpaque (true);
    addAndMakeVisible (canvas);
    for (auto* button : { &undoButton, &redoButton })
    {
        canvas.addAndMakeVisible (*button);
        button->onClick = [this, button] { applyEdit (button->forwards); };
    }
    updateEditButtons();
    for (auto* l : { &routeStatus, &cost, &flow })
    {
        l->setFont (juce::FontOptions { 13.5f });
        l->setColour (juce::Label::textColourId, secondary);
        canvas.addAndMakeVisible (*l);
    }
    routeStatus.setName ("Signal path");
    routeStatus.setJustificationType (juce::Justification::centredRight);
    routeStatus.setInterceptsMouseClicks (false, false);
    flow.setColour (juce::Label::textColourId, engraving);
    cost.setName ("Model cost");
#if DEREVERB_LOCAL_MODEL_SET
    latencyLabel.setName ("Plug-in latency");
    latencyLabel.setFont (juce::FontOptions { 12.5f });
    latencyLabel.setBorderSize ({ 0, 5, 0, 0 });
    latencyLabel.setColour (juce::Label::textColourId, muted);
    canvas.addAndMakeVisible (latencyLabel);
#endif
    flow.setName ("Processing order");
    logo = juce::Drawable::createFromImageData (DeReverbArtwork::RusADLogo_svg, DeReverbArtwork::RusADLogo_svgSize);
    setupStems();
    setupModel();
    setupLogging();
    setupRouting();
    setupSettings();
    setupWarnings();
    setupMeters();
    owner.levelMeters.setActive (true);
    lastMeterUpdate = juce::Time::getMillisecondCounterHiRes();
    startTimerHz (30);
    updateView();
}

void DeReverbEditor::setupStems()
{
    configureDial (clean, cleanLabel, "Clean Voice", "cleanLevel");
    configureDial (reverb, reverbLabel, "Extracted Reverb", "reverbLevel");
    clean.setTooltip ("Level of the voice after neural processing. Double-click for 0 dB.");
    reverb.setTooltip ("Blend back what the neural stage removed. With both signals unmuted at 0 dB their sum restores the neural input.");
    cleanMute.setName ("Mute Clean Voice");
    reverbMute.setName ("Mute Extracted Reverb");
    // Invert only the editor. Host envelopes and project values still mean enabled.
    auto bindMute = [this] (juce::ToggleButton& button, juce::Slider& level, const char* id)
    {
        canvas.addAndMakeVisible (button);
        button.setTooltip ("Mute locks this level in the editor. Automation and the meter stay active.");
        auto attachment = std::make_unique<juce::ParameterAttachment> (*owner.parameters.getParameter (id),
            [this, &button, &level] (float enabled)
            {
                const bool isMuted = enabled < 0.5f;
                button.setToggleState (isMuted, juce::dontSendNotification);
                // Discard unfinished text before an automated mute moves focus.
                // Keep the level attachment live so host automation still displays.
                if (isMuted) level.hideTextBox (true);
                level.setEnabled (! isMuted);
                updateStemAppearance();
            }, nullptr);
        button.onClick = [this, &button, &level, id, binding = attachment.get()]
        {
            dereverb::EditorHistory::Edit edit (owner.editorHistory, *owner.parameters.getParameter (id),
                                                level.getName() + " mute");
            binding->setValueAsCompleteGesture (button.getToggleState() ? 0.0f : 1.0f);
        };
        attachment->sendInitialUpdate();
        return attachment;
    };
    cleanMuteAttachment = bindMute (cleanMute, clean, "cleanEnabled");
    reverbMuteAttachment = bindMute (reverbMute, reverb, "reverbEnabled");
    cleanAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (owner.parameters, "cleanLevel", clean);
    reverbAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (owner.parameters, "reverbLevel", reverb);
    // Keep the host's dB parameter independent of the physical dial taper.
    for (auto* slider : { &clean, &reverb })
    {
        slider->setNormalisableRange (dialRange());
        slider->setDoubleClickReturnValue (true, 0.0);
    }
}

#if DEREVERB_LOCAL_MODEL_SET
void DeReverbEditor::bindRoomFilter()
{
    const bool fast = model.getSelectedId() == dereverb::modelChoiceForSlot (int (dereverb::RoomModel::fast)) + 1;
    auto& quality = *owner.parameters.getParameter (fast ? "fastRoomQuality" : "roomQuality");
    roomQualityAttachment = std::make_unique<juce::ParameterAttachment> (quality, [this] (float value)
    {
        roomQuality.setSelectedId (juce::roundToInt (value) + 1, juce::dontSendNotification);
    }, nullptr);
    roomQuality.onChange = [this, &quality]
    {
        dereverb::EditorHistory::Edit edit (owner.editorHistory, quality);
        clearSaveMessage();
        roomQualityAttachment->setValueAsCompleteGesture (float (roomQuality.getSelectedId() - 1));
        owner.applyProcessingOptions();
        updateRoutingLabels();
    };
    roomQualityAttachment->sendInitialUpdate();
}
#endif

void DeReverbEditor::setupModel()
{
    auto& modelParameter = static_cast<juce::AudioParameterChoice&> (*owner.parameters.getParameter ("mode"));
#if DEREVERB_LOCAL_MODEL_SET
    model.addSectionHeading ("Model");
    for (auto slot : dereverb::menuOrder)
    {
        const auto choice = dereverb::modelChoiceForSlot (int (slot));
        model.addItem (modelParameter.choices[choice], choice + 1);
    }
    model.addSectionHeading ("Stop playback before switching");
    model.setTooltip ("Compare Quality A and B on your recording. Each model and filter recalls its own saved room. "
                      "The menu shows relative CPU demand and total latency with Neural active. Stop playback before switching.");
    swapQuality.setMouseClickGrabsKeyboardFocus (false);
    swapQuality.setName ("Compare quality models");
    swapQuality.setTooltip ("Switch between Quality A and B. Stop playback first. Each recalls its own saved room when available.");
    swapQuality.onClick = [this]
    {
        model.setSelectedId (model.getSelectedId() == qualityAId ? qualityBId : qualityAId, juce::sendNotificationSync);
    };
    canvas.addChildComponent (swapQuality);
#else
    model.addItem (modelParameter.choices[1], 2);
    model.addItem (modelParameter.choices[0], 1);
#endif
    model.setName ("Model");
    model.setScrollWheelEnabled (false);
    model.setJustificationType (juce::Justification::centredLeft);
    canvas.addAndMakeVisible (model);
#if DEREVERB_LOCAL_MODEL_SET
    for (auto* control : { &autoLearn, &resetMemory, &freezeRoom })
    {
        control->setMouseClickGrabsKeyboardFocus (false);
        canvas.addChildComponent (*control);
    }
    autoLearn.setTooltip ("Learn the room from about four seconds of usable audio. The project saves the profile. Turn off to hear the neural model alone without forgetting the room.");
    autoLearnAttachment = bindToggle (autoLearn, "autoLearn", "Auto Learn");
    auto& quality = static_cast<juce::AudioParameterChoice&> (*owner.parameters.getParameter ("roomQuality"));
    roomQuality.setName ("Room filter");
    roomQuality.setScrollWheelEnabled (false);
    roomQuality.addItemList (quality.choices, 1);
    roomQuality.setJustificationType (juce::Justification::centredLeft);
    roomQuality.setTooltip ("Fast remembers its filter separately and defaults to Light. Standard uses the original phase filter. Light adds a small learned correction. Full also models reflection delays and uses adaptive weighting on Maximum. Each filter recalls its own room when available.");
    canvas.addChildComponent (roomQuality);
    resetMemory.setButtonText ("Reset Room");
    resetMemory.setName ("Reset Room");
    resetMemory.setTooltip ("Clear all filters and channels for this model only. Automate Room Change at edits.");
    resetMemory.onClick = [this] { owner.resetRoomMemory(); updateRoutingLabels(); };
    freezeRoom.getProperties().set (lockIcon, true);
    freezeRoom.onClick = [this]
    {
        owner.freezeRoom (! freezeRoom.getToggleState());
        updateRoutingLabels();
    };
    roomStatus.setName ("Room learning status");
    roomStatus.setTooltip ("Neural processing works while Auto Learn listens. Play about four seconds of voice for the first estimate. Each model and filter remembers its own room. Reset Room clears only this model.");
    roomStatus.setColour (juce::Label::textColourId, secondary);
    roomStatus.setFont (juce::FontOptions { 13.0f });
    roomStatus.setJustificationType (juce::Justification::centred);
    canvas.addChildComponent (roomStatus);
#endif
    modelAttachment = std::make_unique<juce::ParameterAttachment> (modelParameter,
        [this] (float value)
        {
            model.setSelectedId (juce::roundToInt (value) + 1, juce::dontSendNotification);
#if DEREVERB_LOCAL_MODEL_SET
            bindRoomFilter();
            if (modelNoticeUntil > 0 && model.getSelectedId() != bestModelId)
                updateProcessingWarning();
#endif
            updateRoutingLabels();
            if (canvas.getHeight() > 0 && canvas.getHeight() != (hasFooter() ? advancedHeight : simpleHeight))
                updateCanvasSize();
        }, nullptr);
    model.onChange = [this]
    {
        clearSaveMessage();
        modelAttachment->setValueAsCompleteGesture (static_cast<float> (model.getSelectedId() - 1));
#if DEREVERB_LOCAL_MODEL_SET
        const bool wait = isShowing() && owner.getSampleRate() > 0 && ! neuralBypass.getToggleState();
        if (wait)
        {
            juce::MouseCursor::showWaitCursor();
            displayedInfo.reset();
            cost.setColour (juce::Label::textColourId, secondary);
            cost.setText (juce::String::fromUTF8 ("Loading…"), juce::dontSendNotification);
            latencyLabel.setText ({}, juce::dontSendNotification);
            roomStatus.setVisible (false);
            // Model construction is synchronous on the message thread.
            if (auto* peer = getPeer()) peer->performAnyPendingRepaintsNow();
        }
        owner.applyProcessingOptions();
        if (wait) juce::MouseCursor::hideWaitCursor();
        updateRoutingLabels();
        // Only a deliberate selection in the editor should trigger the advice.
        // Session recall, saved defaults and host automation stay quiet.
        if (model.getSelectedId() == bestModelId && ! owner.isGpuRequested() && ! neuralBypass.getToggleState())
        {
            modelNotice.setText (owner.hasGpuAcceleration() && ! owner.hasGpuFailed()
                                     ? "Render offline or use GPU."
                                     : "Prefer offline rendering.",
                                 juce::dontSendNotification);
            modelNoticeUntil = juce::Time::getMillisecondCounterHiRes() + 10000.0;
        }
        updateProcessingWarning();
#endif
    };
    modelAttachment->sendInitialUpdate();
}

void DeReverbEditor::setupLogging()
{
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
}

void DeReverbEditor::setupRouting()
{
    advancedSettings.setClickingTogglesState (true);
    advancedSettings.setName ("Advanced settings");
    advancedSettings.setTooltip ("Show stage, room and band controls. Closing Advanced leaves processing unchanged.");
    advancedSettings.onClick = [this]
    {
        owner.setAdvancedView (advancedSettings.getToggleState());
        updateView();
    };
    canvas.addAndMakeVisible (advancedSettings);
    bandsButton.setName ("Per-band strength panel");
    bandsButton.setTooltip ("Shape the whole chain. An asterisk means a band is below 100%. Closing the display leaves adjustments on.");
    bandsButton.setClickingTogglesState (true);
    bandsButton.setMouseClickGrabsKeyboardFocus (false);
    bandsButton.onClick = [this] { updateView(); };
    historyPanel = std::make_unique<HistoryPanel>();
    canvas.addAndMakeVisible (*historyPanel);
    owner.history.setEnabled (true);
    canvas.addChildComponent (bandsButton);
    for (auto* button : { &neuralTab, &spectralTab, &neuralBypass, &spectralBypass, &neuralLiveBypass, &spectralLiveBypass,
                          &spectralAfter, &globalBypass, static_cast<juce::TextButton*> (&delta) })
    {
        canvas.addChildComponent (*button);
        button->setMouseClickGrabsKeyboardFocus (false);
    }
    for (auto* tab : { &neuralTab, &spectralTab })
        tab->getProperties().set (stageTab, true);
    neuralTab.onClick = [this] { showingSpectral = false; updateView(); };
    spectralTab.onClick = [this] { showingSpectral = true; updateView(); };
    neuralBypassAttachment = bindToggle (neuralBypass, "neuralBypass", "Neural power", true);
    spectralBypassAttachment = bindToggle (spectralBypass, "spectralBypass", "Spectral power", true);
    neuralLiveBypass.setName ("Neural bypass");
    spectralLiveBypass.setName ("Spectral bypass");
    neuralLiveBypassAttachment = bindToggle (neuralLiveBypass, "neuralLiveBypass", "Neural bypass");
    spectralLiveBypassAttachment = bindToggle (spectralLiveBypass, "spectralLiveBypass", "Spectral bypass");
    spectralAfterAttachment = bindToggle (spectralAfter, "spectralAfter", "Processing order", true);
    globalBypassAttachment = bindToggle (globalBypass, "chainBypass", "Global bypass");
    delta.setClickingTogglesState (true);
    deltaAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (owner.parameters, "chainDelta", delta);
    neuralBypass.setName ("Neural power");
    spectralBypass.setName ("Spectral power");
    for (auto* button : { &neuralLiveBypass, &spectralLiveBypass })
    {
        button->setTooltip ("Temporarily bypass this stage for comparison. Processing continues in the background without changing latency.");
        button->getProperties().set (monitorIcon, true);
        button->setColour (juce::TextButton::textColourOnId, amber);
    }
    spectralAfter.setTooltip ("Before Neural changes the input to the model. After Neural cleans up the combined stems. Stop playback before changing order.");
    for (auto* button : { &neuralBypass, &spectralBypass })
    {
        button->setTooltip ("Disable this processing stage to release its processing resources and latency. Stop playback before switching.");
        button->getProperties().set (powerIcon, true);
    }
    for (auto* button : { &globalBypass, static_cast<juce::TextButton*> (&delta) })
    {
        button->getProperties().set (monitorIcon, true);
        button->onStateChange = [this] { updateRoutingLabels(); updateProcessingWarning(); };
    }
    globalBypass.getProperties().set (headerIcon, bypassIcon);
    globalBypass.setName ("Global bypass");
    globalBypass.setTooltip ("Hear the latency-compensated original. Global bypass takes priority over Delta.");
    delta.getProperties().set (headerIcon, deltaIcon);
    delta.setName ("Delta");
    delta.setTooltip ("Delta lets you hear what the plug-in removes, including changes from Spectral and Bands. "
                      "Click to toggle. Hold to compare, then release to return.");

    configureDial (spectralStrength, spectralStrengthLabel, "Spectral Strength", "spectralStrength");
    spectralStrengthLabel.setText ("Strength", juce::dontSendNotification);
    spectralStrength.setTextValueSuffix (" %");
    spectralStrength.setDoubleClickReturnValue (true, dereverb::SpectralTail::defaultStrengthPercent);
    spectralStrength.setTooltip ("Blend in the spectral tail reduction. Higher amounts can suppress quiet voice.");
    spectralStrengthAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>
        (owner.parameters, "spectralStrength", spectralStrength);
    configureDial (spectralTailTime, spectralTailTimeLabel, "Tail Time", "spectralTailTime");
    spectralTailTime.setTextValueSuffix (" ms");
    spectralTailTime.setDoubleClickReturnValue (true, dereverb::SpectralTail::defaultTailTimeMs);
    spectralTailTime.setTooltip ("Expected reverb decay time. Longer settings let earlier sound contribute to the tail estimate for longer.");
    spectralTailTimeAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>
        (owner.parameters, "spectralTailTime", spectralTailTime);
    presetLabel.setText ("Preset", juce::dontSendNotification);
    presetLabel.setColour (juce::Label::textColourId, secondary);
    presetSelector.setName ("Spectral preset");
    presetSelector.setScrollWheelEnabled (false);
    presetSelector.setTooltip ("Presets change only Strength and Tail Time.");
    presetSelector.onChange = [this] { selectPreset(); };
    savePresetButton.setMouseClickGrabsKeyboardFocus (false);
    savePresetButton.setTooltip ("Store only these two spectral values in a local slot. Other plug-in settings stay untouched.");
    savePresetButton.onClick = [this]
    {
        refreshPresets();
        juce::PopupMenu menu;
        for (int i = 1; i <= 3; ++i)
            menu.addItem (i, juce::String (presets[std::size_t (i)].strength < 0 ? "Save as User " : "Replace User ") + juce::String (i));
        menu.showMenuAsync (juce::PopupMenu::Options().withTargetComponent (&savePresetButton),
            [safe = juce::Component::SafePointer<DeReverbEditor> (this)] (int i)
            {
                if (safe && i > 0) safe->savePreset (i);
            });
    };
    canvas.addChildComponent (presetLabel);
    canvas.addChildComponent (presetSelector);
    canvas.addChildComponent (savePresetButton);
    routingLabel.setText ("Position", juce::dontSendNotification);
    routingLabel.setColour (juce::Label::textColourId, secondary);
    routingLabel.setFont (juce::FontOptions { 13.0f });
    canvas.addChildComponent (routingLabel);
}

void DeReverbEditor::setupSettings()
{
    settingsPanel = std::make_unique<SettingsPanel>();
    settingsPanel->setName ("Processing settings");
    diagnosticsLink.setColour (juce::HyperlinkButton::textColourId, juce::Colour::fromRGB (210, 170, 255));
    diagnosticsLink.setFont (juce::Font { juce::FontOptions { 14.5f, juce::Font::underlined } }, false);
    diagnosticsLink.setTooltip ("Show playback buffering, missed deadlines and support logging.");
    diagnosticsLink.onClick = [this]
    {
        showDiagnostics = ! showDiagnostics;
        updateDiagnostics();
        resized();
    };
    settingsPanel->addAndMakeVisible (diagnosticsLink);
    scaleLabel.setText ("UI scale", juce::dontSendNotification);
    scaleLabel.setColour (juce::Label::textColourId, secondary);
    settingsPanel->addAndMakeVisible (scaleLabel);
    zoom.setName ("Interface scale");
    zoom.setScrollWheelEnabled (false);
    for (int pct = 100; pct <= 200; pct += 25)
        zoom.addItem (juce::String (pct) + "%", pct);
    zoom.setSelectedId (owner.editorScale, juce::dontSendNotification);
    zoom.setTooltip ("Save settings to remember the scale and view for new instances. Scaling is limited to the available display area.");
    zoom.onChange = [this]
    {
        owner.editorScale = zoom.getSelectedId();
        clearSaveMessage();
        updateCanvasSize();
    };
    settingsPanel->addAndMakeVisible (zoom);
    settingsPanel->setWantsKeyboardFocus (true);
    settingsButton.getProperties().set (headerIcon, settingsIcon);
    settingsButton.setTooltip ("Processing settings");
    settingsButton.setClickingTogglesState (true);
    settingsButton.onClick = [this]
    {
        if (! settingsButton.getToggleState()) { closeSettings(); return; }
        showDiagnostics = false;
        updateDiagnostics();
        resized();
        settingsPanel->setVisible (true);
        layoutModelInfo();
        settingsPanel->toFront (false);
        if (settingsPanel->isShowing()) settingsPanel->grabKeyboardFocus();
    };
    canvas.addChildComponent (settingsButton);
    canvas.addChildComponent (*settingsPanel);
#if DEREVERB_FASTENHANCER_PROTOTYPE
    cpuRuntimeLabel.setText ("CPU runtime", juce::dontSendNotification);
    cpuRuntimeLabel.setColour (juce::Label::textColourId, secondary);
    cpuRuntimeLabel.setFont (juce::FontOptions { 14.0f });
    settingsPanel->addAndMakeVisible (cpuRuntimeLabel);
    runtimeSelector.setName ("CPU runtime");
    runtimeSelector.setScrollWheelEnabled (false);
    if (dereverb::hasOpenVinoCpu)
        runtimeSelector.addItem (dereverb::cpuRuntimeName (dereverb::CpuRuntime::openVino), openVinoItem);
    runtimeSelector.addItem (dereverb::cpuRuntimeName (dereverb::CpuRuntime::onnxRuntime), onnxItem);
    runtimeSelector.setEnabled (runtimeSelector.getNumItems() > 1);
    runtimeSelector.setTooltip (dereverb::hasOpenVinoCpu
        ? "Choose the CPU implementation, also used during GPU loading and fallback. Stop playback before switching. Turn GPU off to compare CPU performance."
        : "This build uses ONNX Runtime for CPU processing.");
    runtimeSelector.onChange = [this]
    {
        owner.setCpuRuntime (runtimeSelector.getSelectedId() == openVinoItem
                             ? dereverb::CpuRuntime::openVino : dereverb::CpuRuntime::onnxRuntime);
        updateRuntime();
    };
    settingsPanel->addAndMakeVisible (runtimeSelector);

    cpuThreadsLabel.setText ("CPU threads", juce::dontSendNotification);
    cpuThreadsLabel.setColour (juce::Label::textColourId, secondary);
    cpuThreadsLabel.setFont (juce::FontOptions { 14.0f });
    threadSelector.setName ("CPU threads");
    threadSelector.setScrollWheelEnabled (false);
    for (int count = 1; count <= owner.maxCpuThreads(); ++count)
        threadSelector.addItem (juce::String (count), count);
    threadSelector.onChange = [this]
    {
        owner.setCpuThreads (threadSelector.getSelectedId());
        updateRuntime();
    };
    settingsPanel->addAndMakeVisible (cpuThreadsLabel);
    settingsPanel->addAndMakeVisible (threadSelector);
    saveRam.setName ("Save RAM");
    saveRam.setMouseClickGrabsKeyboardFocus (false);
    saveRam.onClick = [this]
    {
        owner.setSaveRam (saveRam.getToggleState());
        updateRuntime();
    };
    settingsPanel->addAndMakeVisible (saveRam);
#endif
    settingsHint.setFont (juce::FontOptions { 13.0f });
    settingsHint.setJustificationType (juce::Justification::centred);
    settingsHint.setTooltip (saveTooltip);
    settingsPanel->addAndMakeVisible (settingsHint);
    clearCounts.setName ("Reset processing counters");
    clearCounts.setTooltip ("Real-time misses and dropped input since opening this instance or the last reset. Click to reset the counts.");
    clearCounts.setMouseClickGrabsKeyboardFocus (false);
    clearCounts.onClick = [this] { owner.clearProcessingCounts(); updateDiagnostics(); };
    settingsPanel->addChildComponent (clearCounts);
    saveSettings.setTooltip (saveTooltip);
    saveSettings.setMouseClickGrabsKeyboardFocus (false);
    saveSettings.onClick = [this]
    {
        const auto result = owner.saveSettings();
        saveSettings.setButtonText (result.wasOk() ? "Settings saved" : "Save failed");
        saveSettings.setTooltip (result.wasOk() ? juce::String (saveTooltip) : result.getErrorMessage());
        saveSettings.setColour (juce::TextButton::textColourOffId, result.wasOk()
            ? juce::Colour::fromRGB (170, 239, 154) : juce::Colour::fromRGB (255, 145, 145));
        saveMessageUntil = juce::Time::getMillisecondCounterHiRes() + (result.wasOk() ? 2000.0 : 6000.0);
    };
    settingsPanel->addAndMakeVisible (saveSettings);
    updateRuntime();
    asyncMode.setClickingTogglesState (true);
    asyncMode.setTooltip ("Use the inference worker. Turn off to process on the audio thread with lower latency. Switch with playback stopped.");
    safeMode.setName ("Safe mode");
    safeMode.setClickingTogglesState (true);
    safeMode.setTooltip ("In Async mode, keep a 256 ms reserve to tolerate short inference stalls. Switch with playback stopped.");
    safeModeAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (owner.parameters, "safeMode", safeMode);
    safeMode.onClick = [this] { clearSaveMessage(); owner.applyProcessingOptions(); };
    syncModeAttachment = std::make_unique<juce::ParameterAttachment> (*owner.parameters.getParameter ("syncMode"),
        [this] (float value) { updateAsyncMode (value); }, nullptr);
    asyncMode.onClick = [this]
    {
        clearSaveMessage();
        syncModeAttachment->setValueAsCompleteGesture (asyncMode.getToggleState() ? 0.f : 1.f);
        owner.applyProcessingOptions();
    };
    syncModeAttachment->sendInitialUpdate();
    gpuEnable.setName("GPU acceleration");
    gpuEnable.setClickingTogglesState(true);
    gpuEnable.setToggleState (owner.isGpuRequested(), juce::dontSendNotification);
    gpuEnable.onClick = [this]
    {
        clearSaveMessage();
        owner.setGpuEnabled (gpuEnable.getToggleState());
        updateDiagnostics();
        updateProcessingWarning();
    };
    for (auto* button : { &asyncMode, &safeMode, &gpuEnable, &debugEnable, &showDebugLog })
        settingsPanel->addAndMakeVisible (*button);
    for (auto* button : { &advancedSettings, &settingsButton, &asyncMode, &safeMode, &gpuEnable, &debugEnable, &showDebugLog })
        button->setMouseClickGrabsKeyboardFocus (false);
#if DEREVERB_LOCAL_MODEL_SET
    licenseHint.setText ("Model use restrictions apply", juce::dontSendNotification);
    licenseHint.setColour (juce::Label::textColourId, secondary);
    licenseHint.setFont (juce::FontOptions { 13.5f });
    licenseHint.setJustificationType (juce::Justification::centred);
    settingsPanel->addAndMakeVisible (licenseHint);
    licensesLink.setColour (juce::HyperlinkButton::textColourId, juce::Colour::fromRGB (210, 170, 255));
    licensesLink.setFont (juce::Font { juce::FontOptions { 14.5f, juce::Font::underlined } }, false);
    licensesLink.setTooltip ("Read model use restrictions, training credits and copyright contact details offline.");
    licensesLink.setMouseClickGrabsKeyboardFocus (false);
    licensesLink.onClick = [this] { showLicenses (true); };
    settingsPanel->addAndMakeVisible (licensesLink);
#endif
}

void DeReverbEditor::setupWarnings()
{
    addMouseListener (this, true);
    warningLamp.setName ("Processing overload indicator");
    warningLamp.setText (juce::String::fromUTF8 ("●"), juce::dontSendNotification);
    warningLamp.setFont (juce::FontOptions { 18.0f });
    warningLamp.setColour (juce::Label::textColourId, juce::Colour::fromRGB (255, 70, 70));
    warningLamp.setJustificationType (juce::Justification::centred);
    warningText.setName ("Processing overload warning");
    warningText.setText ("Processing deadline missed\nTry a larger audio buffer", juce::dontSendNotification);
    warningText.setFont (juce::FontOptions { 12.0f, juce::Font::bold });
    warningText.setColour (juce::Label::textColourId, juce::Colour::fromRGB (255, 145, 145));
    warningText.setJustificationType (juce::Justification::centredLeft);
    for (auto* label : { &warningLamp, &warningText })
    {
        label->setTooltip ("A processing deadline was missed or audio input was dropped. Try reducing FX load or increasing the audio buffer. The bulb holds for 2 seconds; this message holds for 30 seconds after the last failure.");
        canvas.addChildComponent (*label);
    }
#if DEREVERB_LOCAL_MODEL_SET
    modelNoticeTitle.setName ("Model D processing notice");
    modelNoticeTitle.setText ("Processing may be slow", juce::dontSendNotification);
    modelNoticeTitle.setFont (juce::FontOptions { 14.0f, juce::Font::bold });
    modelNoticeTitle.setColour (juce::Label::textColourId, adviceColour);
    modelNotice.setName ("Model D processing advice");
    modelNotice.setFont (juce::FontOptions { 13.0f });
    modelNotice.setColour (juce::Label::textColourId, text);
    for (auto* label : { &modelNoticeTitle, &modelNotice })
    {
        label->setBorderSize (juce::BorderSize<int> (0));
        label->setJustificationType (juce::Justification::centredLeft);
        label->setInterceptsMouseClicks (false, false);
        canvas.addChildComponent (*label);
    }
#endif
    updateProcessingWarning();
    updateStemAppearance();
}

void DeReverbEditor::setupMeters()
{
    cleanMeter = std::make_unique<LevelMeter> (palette::voice);
    reverbMeter = std::make_unique<LevelMeter> (accent);
    cleanMeter->setName ("Clean level meter");
    reverbMeter->setName ("Reverb level meter");
    const juce::String meterHint = " Click to clear the 3-second peak.";
    cleanMeter->setTooltip ("Clean Voice before gain and mute." + meterHint);
    reverbMeter->setTooltip ("Extracted Reverb before gain and mute." + meterHint);
    for (auto* meter : { cleanMeter.get(), reverbMeter.get() }) canvas.addAndMakeVisible (*meter);
}

DeReverbEditor::~DeReverbEditor()
{
    stopTimer();
    delta.restoreIfHeld (juce::Time::getMillisecondCounterHiRes());
    removeMouseListener (this);
    owner.spectrum.setEnabled (false);
    owner.history.setEnabled (false);
    owner.levelMeters.setActive (false);
    setLookAndFeel (nullptr);
}

void DeReverbEditor::parentHierarchyChanged()
{
#if JUCE_WINDOWS
    // JUCE 8 defaults to Direct2D. Wine's implementation can corrupt clipped
    // paths and gradients; select the software backend once the host attaches
    // the editor to a native peer. Native Windows keeps its default renderer.
    if (dereverb::isRunningUnderWine())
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

void DeReverbEditor::updateRuntime()
{
    clearSaveMessage();
    displayedRuntime = owner.cpuRuntime();
    displayedFallback = owner.didRuntimeFallback();
#if DEREVERB_FASTENHANCER_PROTOTYPE
    updateSharing();
    threadSelector.setSelectedId (owner.cpuThreads(), juce::dontSendNotification);
    runtimeSelector.setSelectedId (displayedRuntime == dereverb::CpuRuntime::openVino ? openVinoItem : onnxItem,
                                   juce::dontSendNotification);
#endif
    settingsHint.setText (displayedFallback ? "CPU runtime failed. Using fallback." : "Defaults for new instances",
                          juce::dontSendNotification);
    settingsHint.setColour (juce::Label::textColourId, displayedFallback ? juce::Colours::orange : secondary);
}

void DeReverbEditor::clearSaveMessage()
{
    if (saveMessageUntil <= 0) return;
    saveMessageUntil = 0;
    saveSettings.setButtonText ("Save settings");
    saveSettings.setTooltip (saveTooltip);
    saveSettings.removeColour (juce::TextButton::textColourOffId);
}

void DeReverbEditor::timerCallback()
{
    updateEditButtons();
    if (advancedSettings.getToggleState() != owner.isAdvancedView()) updateView();
    updateRoutingLabels();
    if (bandsPanel && bandsPanel->isVisible()) bandsPanel->updateSpectrum();
    // Keep every 10 ms column. Batch scrolls at 15 Hz while the smaller
    // level meters retain their faster response.
    if (historyPanel && historyPanel->isVisible())
    {
        refreshHistory = ! refreshHistory;
        if (refreshHistory) historyPanel->refresh (owner.history);
    }
    updateProcessingWarning();
    const auto now = juce::Time::getMillisecondCounterHiRes();
    if (displayedRuntime != owner.cpuRuntime() || displayedFallback != owner.didRuntimeFallback()
        || (threadSelector.getNumItems() > 0 && threadSelector.getSelectedId() != owner.cpuThreads()))
        updateRuntime();
    if (saveMessageUntil > 0 && now >= saveMessageUntil) clearSaveMessage();
    const auto elapsed = juce::jlimit (0.0, 0.25, (now - lastMeterUpdate) / 1000.0);
    lastMeterUpdate = now;
    const auto peaks = owner.levelMeters.readAndReset();
    cleanMeter->update (peaks.clean, elapsed, now);
    reverbMeter->update (peaks.reverb, elapsed, now);
    if (settingsPanel->isVisible()) updateDiagnostics();
    if (presetSelector.isVisible()) updatePresetName();
}

void DeReverbEditor::updateView()
{
    const auto advanced = owner.isAdvancedView();
    const auto showNeural = ! advanced || ! showingSpectral;
    advancedSettings.setToggleState (advanced, juce::dontSendNotification);
    // Expand once on entry. Switching tabs should respect a collapsed panel.
    if (advanced && ! bandsButton.isVisible())
        bandsButton.setToggleState (true, juce::dontSendNotification);
    const auto showBands = advanced && bandsButton.getToggleState();
    bandsButton.setVisible (advanced);
    closeSettings();
    if (showBands && ! bandsPanel)
    {
        bandsPanel = std::make_unique<SpectrumPanel> (owner);
        canvas.addChildComponent (*bandsPanel);
    }
    if (bandsPanel) bandsPanel->setVisible (showBands);
    owner.spectrum.setEnabled (showBands);
    neuralTab.setToggleState (! showingSpectral, juce::dontSendNotification);
    spectralTab.setToggleState (showingSpectral, juce::dontSendNotification);
    for (auto* component : std::initializer_list<juce::Component*> {
             &clean, &reverb, &cleanLabel, &reverbLabel, &cleanMute, &reverbMute,
             cleanMeter.get(), reverbMeter.get() })
        component->setVisible (showNeural);
    for (auto* component : std::initializer_list<juce::Component*> {
             &settingsButton, &globalBypass, &delta })
        component->setVisible (true);
    for (auto* button : { &neuralTab, &spectralTab, &neuralBypass, &spectralBypass })
        button->setVisible (advanced);
    neuralLiveBypass.setVisible (advanced && showNeural);
    spectralLiveBypass.setVisible (advanced && ! showNeural);
    routeStatus.setVisible (! advanced);
    flow.setVisible (advanced && showingSpectral);
    gpuEnable.setVisible (owner.hasGpuAcceleration());
    for (auto* component : std::initializer_list<juce::Component*> {
             &spectralStrength, &spectralStrengthLabel, &spectralTailTime, &spectralTailTimeLabel,
             &spectralAfter, &routingLabel, &presetLabel, &presetSelector, &savePresetButton })
        component->setVisible (advanced && showingSpectral);
    if (presetSelector.isVisible()) refreshPresets();
    updateRoutingLabels();
    updateCanvasSize();
}

bool DeReverbEditor::hasFooter() const
{
    return owner.isAdvancedView();
}

void DeReverbEditor::updateCanvasSize()
{
    const int width = editorWidth + ((bandsButton.isVisible() && bandsButton.getToggleState()) ? bandsWidth : 0);
    const int height = hasFooter() ? advancedHeight : simpleHeight;
    scale = float (owner.editorScale) / 100.0f;
    if (const auto* display = juce::Desktop::getInstance().getDisplays().getDisplayForRect (getScreenBounds()))
    {
        const auto room = display->userArea;
        // Leave space for the DAW frame. Never take away the 100% layout.
        const float fit = juce::jmin (float (room.getWidth() - 24) / float (width),
                                      float (room.getHeight() - 90) / float (height));
        scale = juce::jlimit (1.0f, scale, fit);
    }
    canvas.setSize (width, height);
    canvas.setTransform (juce::AffineTransform::scale (scale));
    setSize (juce::roundToInt (width * scale), juce::roundToInt (height * scale));
    resized();
    repaint();
}

void DeReverbEditor::refreshPresets()
{
    presets = {};
    presets[0] = { dereverb::SpectralTail::defaultStrengthPercent, dereverb::SpectralTail::defaultTailTimeMs };
    presetSelector.clear (juce::dontSendNotification);
    presetSelector.addItem ("Default", 1);
    for (int slot = 1; slot <= 3; ++slot)
    {
        const auto file = owner.spectralPresetFile (slot);
        if (! file.existsAsFile() || file.getSize() > 1024) continue;
        const auto data = juce::JSON::parse (file);
        if (! data["amount"].isInt() || ! data["ms"].isInt()) continue;
        const int amount = data["amount"], ms = data["ms"];
        if (amount < 0 || amount > 1000 || ms < 100 || ms > 1500) continue;
        presets[std::size_t (slot)] = { amount / 10.0, double (ms) };
        presetSelector.addItem ("User " + juce::String (slot), slot + 1);
    }
    presetSelector.setTextWhenNothingSelected ("Custom");
    updatePresetName();
}

void DeReverbEditor::savePreset (int slot)
{
    if (! owner.saveSpectralPreset (slot))
    {
        savePresetButton.setButtonText ("Save failed");
        return;
    }
    savePresetButton.setButtonText ("Save...");
    refreshPresets();
    presetSelector.setSelectedId (slot + 1, juce::dontSendNotification);
}

void DeReverbEditor::selectPreset()
{
    const auto index = presetSelector.getSelectedId() - 1;
    if (! juce::isPositiveAndBelow (index, int (presets.size()))) return;
    const auto preset = presets[std::size_t (index)];
    if (preset.strength < 0) return;
    dereverb::EditorHistory::Edit edit (owner.editorHistory, "Spectral preset");
    const auto set = [&] (const char* id, double value)
    {
        auto& param = *owner.parameters.getParameter (id);
        edit.watch (param);
        const auto next = param.convertTo0to1 (static_cast<float> (value));
        if (juce::approximatelyEqual (next, param.getValue())) return;
        param.beginChangeGesture();
        param.setValueNotifyingHost (next);
        param.endChangeGesture();
    };
    set ("spectralStrength", preset.strength);
    set ("spectralTailTime", preset.tail);
}

void DeReverbEditor::updatePresetName()
{
    const auto matches = [this] (const Preset& p)
    {
        return std::abs (spectralStrength.getValue() - p.strength) < 0.05
            && std::abs (spectralTailTime.getValue() - p.tail) < 0.5;
    };
    const int current = presetSelector.getSelectedId() - 1;
    if (juce::isPositiveAndBelow (current, int (presets.size())) && matches (presets[std::size_t (current)])) return;
    int id = 0;
    for (std::size_t i = 0; i < presets.size(); ++i)
        if (matches (presets[i])) { id = int (i + 1); break; }
    presetSelector.setSelectedId (id, juce::dontSendNotification);
}

void DeReverbEditor::updateSharing()
{
    const bool gpu = owner.isGpuRequested();
    // JUCE ignores setToggleState on disabled buttons. Clear before
    // disabling and restore only after enabling the control again.
    if (! gpu) saveRam.setEnabled (true);
    saveRam.setToggleState (! gpu && owner.saveRam(), juce::dontSendNotification);
    if (gpu) saveRam.setEnabled (false);
    saveRam.setAlpha (gpu ? 0.5f : 1.f);
    saveRam.setTooltip (gpu ? "Turn off GPU acceleration to edit Save RAM. Your CPU preferences are retained."
        : owner.cpuRuntime() == dereverb::CpuRuntime::openVino
        ? "Share OpenVINO models with matching CPU thread counts. Streams adjust when idle. Stop playback before toggling. Sharing may slow playback."
        : "Share one ONNX Runtime session per model and CPU thread count. Stop playback before toggling. Sharing may slow playback.");
}

void DeReverbEditor::updateDiagnostics()
{
    gpuEnable.setToggleState (owner.isGpuRequested(), juce::dontSendNotification);
    gpuEnable.setButtonText (owner.hasGpuFailed() ? "Retry GPU" : owner.isGpuLoading() ? "Loading GPU" : "GPU acceleration");
    gpuEnable.setTooltip (owner.gpuStatus());
#if DEREVERB_FASTENHANCER_PROTOTYPE
    if (saveRam.isEnabled() == owner.isGpuRequested()
        || saveRam.getToggleState() != (! owner.isGpuRequested() && owner.saveRam()))
        updateSharing();
    const bool gpuActive = owner.isGpuRequested() && ! owner.hasGpuFailed();
    const bool canSelect = ! gpuActive && threadSelector.getNumItems() > 1;
    if (threadSelector.isEnabled() != canSelect || cpuThreadsLabel.getTooltip().isEmpty())
    {
        threadSelector.setEnabled (canSelect);
        cpuThreadsLabel.setAlpha (canSelect ? 1.f : 0.65f);
        cpuThreadsLabel.setTooltip (gpuActive
            ? "Turn off GPU acceleration to change CPU threads. The saved count applies during GPU loading and CPU fallback."
            : "Stop playback before changing CPU threads. Start with one per instance. More threads may speed up Maximum but leave less CPU for other tracks.");
        threadSelector.setTooltip (cpuThreadsLabel.getTooltip());
    }
#endif
    const auto counts = owner.processingWarningState();
    const auto issues = counts.late != 0 || counts.drops != 0;
    diagnosticsLink.setButtonText (showDiagnostics ? "Hide diagnostics" : issues ? "Diagnostics (!)" :
                                   owner.isDebugLogging() ? "Diagnostics (logging)" :
                                   asyncMode.getToggleState() ? "Diagnostics (Async)" : "Diagnostics");
    for (auto* control : { &asyncMode, &safeMode, &debugEnable, &showDebugLog, &clearCounts })
        control->setVisible (showDiagnostics);
    clearCounts.setEnabled (issues);
    if (showDiagnostics)
        clearCounts.setButtonText ("Late " + juce::String (counts.late) + "   /   Dropped " + juce::String (counts.drops)
                                   + (issues ? "   Reset" : ""));
}

void DeReverbEditor::layoutModelInfo()
{
    const bool comparable = swapQuality.isVisible();
    juce::Rectangle<int> area (comparable ? 282 : 201, simpleHeight - margin - controlHeight,
                               comparable ? 90 : 115, controlHeight);
    const bool visible = ! settingsPanel || ! settingsPanel->isVisible()
                       || ! settingsPanel->getBounds().intersects (area);
    cost.setVisible (visible);
#if DEREVERB_LOCAL_MODEL_SET
    cost.setBounds (area.removeFromTop (17));
    latencyLabel.setBounds (area);
    latencyLabel.setVisible (visible);
#else
    cost.setBounds (area);
#endif
}

#if DEREVERB_LOCAL_MODEL_SET
void DeReverbEditor::updateModelInfo()
{
    const auto info = owner.processingInfo();
    if (! info || info == displayedInfo) return;
    displayedInfo = info;
    if (info->failure.isNotEmpty())
    {
        cost.setColour (juce::Label::textColourId, red);
        cost.setText (info->samples < 0 ? "Setup failed" : "Neural error", juce::dontSendNotification);
        latencyLabel.setText (info->samples < 0 ? "Passing dry" : "Using dry", juce::dontSendNotification);
        cost.setTooltip (info->failure);
        latencyLabel.setTooltip (info->failure);
        return;
    }
    using Route = dereverb::GpuController::Route;
    const juce::String cpu = modelCost (info->modelId);
    const auto label = ! info->neural ? "Neural off" : info->route == Route::gpu ? "GPU"
                     : info->route == Route::loading ? "Loading GPU" : info->route == Route::fallback ? "CPU fallback" : cpu + " CPU";
    cost.setColour (juce::Label::textColourId, info->route == Route::gpu ? teal
                                             : info->route == Route::fallback ? amber : secondary);
    cost.setText (label, juce::dontSendNotification);

    juce::String tip;
    if (! info->neural) tip = "Neural processing is off.";
    else
    {
        if (info->route == Route::gpu) tip = juce::String ("GPU acceleration via ") + owner.gpuName() + ". ";
        if (info->route == Route::loading) tip = "The CPU processes audio while the GPU initializes. ";
        if (info->route == Route::fallback) tip = "GPU acceleration failed. Processing continues on CPU. Retry in Settings. ";
        tip += "This model has " + cpu.toLowerCase() + " relative CPU cost.";
    }
    juce::String delay;
    if (info->samples >= 0 && info->rate > 0)
    {
        const auto ms = juce::roundToInt (1000.0 * info->samples / info->rate);
        delay = "Latency: " + milliseconds (ms);
        tip += " Total plug-in latency is " + juce::String (info->samples) + " samples at "
             + juce::String (info->rate, 0) + " Hz, including all enabled stages and buffering.";
    }
    else tip += " Latency is available once the host prepares audio.";
    latencyLabel.setText (delay, juce::dontSendNotification);
    cost.setTooltip (tip);
    latencyLabel.setTooltip (tip);
}
#endif

void DeReverbEditor::RoomStatus::update (int value, bool retained, bool frozen)
{
    const int nextProgress = retained ? 0 : value;
    if (progress == nextProgress && learned == retained && locked == (frozen && retained)) return;
    progress = nextProgress;
    learned = retained;
    locked = frozen && retained;
    setColour (juce::Label::textColourId, retained ? teal : secondary);
    setText (locked ? juce::String ("Room locked")
             : learned ? juce::String ("Room learned")
             : value == 100 ? juce::String ("Adapting")
             : value < 0 ? juce::String::fromUTF8 ("Learning room…")
             : value == 0 ? juce::String ("Waiting for audio")
                          : juce::String::fromUTF8 ("Learning · ") + juce::String (value) + "%",
             juce::dontSendNotification);
}

void DeReverbEditor::RoomStatus::paint (juce::Graphics& g)
{
    auto bounds = getLocalBounds();
    if (learned)
    {
        const auto width = juce::GlyphArrangement::getStringWidth (getFont(), getText());
        const auto c = bounds.toFloat().getCentre().translated (-0.5f * width - 3, 0);
        if (locked)
        {
            g.setColour (teal);
            g.drawRoundedRectangle (c.x - 4.5f, c.y - 1, 9, 7, 1.5f, 1.4f);
            juce::Path shackle;
            shackle.startNewSubPath (c.x - 3, c.y - 1);
            shackle.addCentredArc (c.x, c.y - 2, 3, 4, 0, -juce::MathConstants<float>::halfPi,
                                   juce::MathConstants<float>::halfPi);
            shackle.lineTo (c.x + 3, c.y - 1);
            g.strokePath (shackle, juce::PathStrokeType (1.4f));
        }
        else drawCheck (g, c, teal);
        bounds.removeFromLeft (18);
    }
    else if (progress > 0 && progress < 100)
    {
        const auto track = bounds.toFloat().withSizeKeepingCentre (94, 3).translated (0, 10);
        g.setColour (::border);
        g.fillRoundedRectangle (track, 1.5f);
        g.setColour (accent);
        g.fillRoundedRectangle (track.withWidth (track.getWidth() * float (progress) / 100), 1.5f);
        bounds.removeFromBottom (6);
    }
    g.setFont (getFont());
    g.setColour (findColour (juce::Label::textColourId));
    g.drawText (getText(), bounds, juce::Justification::centred);
}

void DeReverbEditor::updateRoutingLabels()
{
    const auto neural = ! neuralBypass.getToggleState();
    const auto spectral = ! spectralBypass.getToggleState();
    const bool bypass = globalBypass.getToggleState();
    const bool monitoring = ! bypass && delta.getToggleState();
    neuralLiveBypass.setEnabled (neural);
    spectralLiveBypass.setEnabled (spectral);
    for (auto* button : { &neuralLiveBypass, &spectralLiveBypass })
        button->setButtonText (button->getToggleState() ? "Bypassed" : "Bypass");
    const bool bypassN = neural && neuralLiveBypass.getToggleState();
    const bool bypassS = spectral && spectralLiveBypass.getToggleState();
    juce::String summary;
    if (bypassN || bypassS)
        summary = bypassN && bypassS ? "Both stages bypassed" : bypassN ? "Neural bypassed" : "Spectral bypassed";
    else if (! neural)
        summary = spectral ? "Spectral only" : "Both stages off";
    else if (spectral)
        summary = spectralAfter.getToggleState() ? "Neural then Spectral" : "Spectral then Neural";
    routeStatus.setColour (juce::Label::textColourId, ! neural || bypassN || bypassS ? amber : secondary);
    flow.setText (! spectral ? "Spectral off"
                   : bypassS && bypassN ? "Both stages bypassed"
                   : bypassS ? "Spectral bypassed"
                   : bypassN ? "Neural bypassed"
                   : ! neural ? "Spectral only"
                   : spectralAfter.getToggleState() ? "Neural   >   Spectral"
                                                    : "Spectral   >   Neural", juce::dontSendNotification);
    flow.setJustificationType (juce::Justification::centred);
    delta.setAlpha (bypass ? 0.56f : 1.0f);
    if (monitoring != wasMonitoring || bypass != wasBypassed)
    {
        wasMonitoring = monitoring;
        wasBypassed = bypass;
        repaint();
    }
    updateStemAppearance();
    for (auto* s : { &spectralStrength, &spectralTailTime }) s->setAlpha (spectral ? 1.0f : 0.56f);
    const auto bandsChanged = [this]
    {
        for (auto id : { "bandLow", "bandMid", "bandHigh" })
            if (owner.parameters.getRawParameterValue (id)->load() < 100.0f) return true;
        return false;
    }();
    bandsButton.setButtonText (bandsChanged ? "Bands *" : "Bands");
    if (bandsChanged) summary += (summary.isEmpty() ? "Bands" : "   /   Bands");
    routeStatus.setText (summary, juce::dontSendNotification);
    neuralTab.setButtonText (! neural ? "Neural (off)" : bypassN && showingSpectral ? "Neural (bypassed)" : "Neural");
    spectralTab.setButtonText (! spectral ? "Spectral (off)" : bypassS && ! showingSpectral ? "Spectral (bypassed)" : "Spectral");
    spectralAfter.setButtonText (spectralAfter.getToggleState() ? "After Neural" : "Before Neural");
#if DEREVERB_LOCAL_MODEL_SET
    const int id = model.getSelectedId();
    const bool comparable = id == qualityAId || id == qualityBId;
    if (swapQuality.isVisible() != comparable)
    {
        swapQuality.setVisible (comparable);
        layoutModelInfo();
    }
    swapQuality.setButtonText (id == qualityAId ? "Try B" : "Try A");
    updateModelInfo();
    const bool show = owner.isAdvancedView() && ! showingSpectral && model.getSelectedId() > 0;
    autoLearn.setVisible (show);
    roomQuality.setVisible (show);
    roomQuality.setEnabled (neural && autoLearn.getToggleState());
    resetMemory.setVisible (show);
    autoLearn.setEnabled (neural);
    resetMemory.setEnabled (neural);
    const auto retained = owner.hasRoomProfile();
    const auto frozen = owner.isRoomFrozen();
    // Keep an unlock shortcut on the Spectral tab and in Simple.
    freezeRoom.setVisible (show || frozen);
    if (show) freezeRoom.setBounds (454, advancedHeight - margin - controlHeight, 32, controlHeight);
    else if (owner.isAdvancedView()) freezeRoom.setBounds (373, simpleHeight - margin - controlHeight, 32, controlHeight);
    else freezeRoom.setBounds (592, 64, 32, controlHeight);
    // JUCE ignores setToggleState on a disabled button. Reset, preset
    // recall and automation can change the state even with Auto Learn off.
    if (freezeRoom.getToggleState() != frozen)
    {
        freezeRoom.setEnabled (true);
        freezeRoom.setToggleState (frozen, juce::dontSendNotification);
    }
    freezeRoom.setEnabled (frozen || (show && neural && autoLearn.getToggleState() && retained));
    const auto lockTip = ! frozen ? "Lock the saved rooms. New selections will lock after their first reliable estimate."
                       : retained ? "Unlock all saved rooms to resume adaptation when Auto Learn is on."
                                  : "Unlock all saved rooms. This setup learns its own room when Auto Learn is on.";
    if (freezeRoom.getTooltip() != lockTip) freezeRoom.setTooltip (lockTip);
    roomStatus.setVisible ((show || ! owner.isAdvancedView()) && neural && autoLearn.getToggleState());
    if (roomStatus.isVisible()) roomStatus.update (owner.roomProgress(), retained, frozen);
#endif
}

#if DEREVERB_LOCAL_MODEL_SET
void DeReverbEditor::showLicenses (bool show)
{
    if (! licensePanel)
    {
        licensePanel = std::make_unique<LicensePanel>();
        canvas.addChildComponent (*licensePanel);
        licensePanel->back.onClick = [this] { showLicenses (false); };
        resized();
    }
    if (show)
    {
        licensePanel->selector.setSelectedId (1, juce::dontSendNotification);
        licensePanel->selector.onChange();
    }
    settingsPanel->setVisible (! show);
    licensePanel->setVisible (show);
    SettingsPanel* panel = show ? licensePanel.get() : settingsPanel.get();
    panel->toFront (false);
    if (panel->isShowing()) panel->grabKeyboardFocus();
}
#endif

void DeReverbEditor::closeSettings()
{
    clearSaveMessage();
#if DEREVERB_LOCAL_MODEL_SET
    if (licensePanel) licensePanel->setVisible (false);
#endif
    settingsPanel->setVisible (false);
    layoutModelInfo();
    settingsButton.setToggleState (false, juce::dontSendNotification);
}

void DeReverbEditor::mouseDown (const juce::MouseEvent& event)
{
    theme->showKeyboardFocus (false);
    auto* panel = settingsPanel.get();
#if DEREVERB_LOCAL_MODEL_SET
    if (licensePanel && licensePanel->isVisible()) panel = licensePanel.get();
#endif
    if (! panel->isVisible()) return;
    const auto* clicked = event.eventComponent;
    if (clicked != &settingsButton && clicked != panel && ! panel->isParentOf (clicked))
        closeSettings();
}

bool DeReverbEditor::keyPressed (const juce::KeyPress& key)
{
    if (key.isKeyCode (juce::KeyPress::tabKey) || key.isKeyCode (juce::KeyPress::escapeKey))
        theme->showKeyboardFocus (true);
#if DEREVERB_LOCAL_MODEL_SET
    if (licensePanel && licensePanel->isVisible() && key == juce::KeyPress::escapeKey)
    {
        showLicenses (false);
        return true;
    }
#endif
    if (settingsPanel->isVisible() && key == juce::KeyPress::escapeKey)
    {
        closeSettings();
        if (settingsButton.isShowing()) settingsButton.grabKeyboardFocus();
        return true;
    }
    return false;
}

void DeReverbEditor::updateProcessingWarning()
{
    const auto state = owner.processingWarningState();
    bool changed = warningText.isVisible() != state.message;
    if (state.message)
        warningText.setText (state.inputDropped ? "Audio input dropped\nTry Fast or Safe mode"
                                                : "Processing deadline missed\nTry a larger audio buffer", juce::dontSendNotification);
    warningLamp.setVisible (state.lamp);
    warningText.setVisible (state.message);
#if DEREVERB_LOCAL_MODEL_SET
    // A real overload takes priority over the temporary CPU cost advisory.
    if (modelNoticeUntil > 0 && (state.message || model.getSelectedId() != bestModelId || neuralBypass.getToggleState()
                                 || (displayedInfo && displayedInfo->failure.isNotEmpty())
                                 || owner.isGpuRequested() || juce::Time::getMillisecondCounterHiRes() >= modelNoticeUntil))
        modelNoticeUntil = 0;
    const bool showNotice = modelNoticeUntil > 0 && ! delta.getToggleState() && ! globalBypass.getToggleState();
    changed |= modelNotice.isVisible() != showNotice;
    modelNoticeTitle.setVisible (showNotice);
    modelNotice.setVisible (showNotice);
#endif
    if (changed) repaint();
}

bool DeReverbEditor::Dial::keyPressed (const juce::KeyPress& key)
{
    if (! isEnabled() || key.getModifiers().isAnyModifierKeyDown()) return false;
    if (key != juce::KeyPress::upKey && key != juce::KeyPress::downKey
        && key != juce::KeyPress::leftKey && key != juce::KeyPress::rightKey) return false;
    const ScopedDragNotification gesture (*this);
    return juce::Slider::keyPressed (key);
}

void DeReverbEditor::configureDial (Dial& slider, juce::Label& label, const juce::String& name, const char* id)
{
    slider.setName (name);
    slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
    slider.setRotaryParameters (juce::MathConstants<float>::pi * 1.25f,
                                juce::MathConstants<float>::pi * 2.75f, true);
    slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 112, 30);
    slider.setScrollWheelEnabled (true);
    slider.onDragStart = [this, &slider, id]
    {
        slider.edit.emplace (owner.editorHistory, *owner.parameters.getParameter (id), slider.getName());
        slider.setMouseDragSensitivity (juce::ModifierKeys::getCurrentModifiers().isShiftDown() ? 1000 : 250);
    };
    slider.onDragEnd = [&slider] { slider.edit.reset(); };
    label.setText (name, juce::dontSendNotification);
    const bool stem = &slider == &clean || &slider == &reverb;
    label.setFont (juce::FontOptions { stem ? 15.0f : 16.0f, juce::Font::bold });
    label.setColour (juce::Label::textColourId, ink);
    label.setJustificationType (juce::Justification::centred);
    canvas.addAndMakeVisible (slider); canvas.addAndMakeVisible (label);
}

void DeReverbEditor::updateStemAppearance()
{
    const bool bypass = neuralBypass.getToggleState();
    clean.setAlpha (bypass ? 0.52f : cleanMute.getToggleState() ? 0.72f : 1.0f);
    reverb.setAlpha (bypass ? 0.52f : reverbMute.getToggleState() ? 0.72f : 1.0f);
}

void DeReverbEditor::paint (juce::Graphics& g)
{
    g.addTransform (juce::AffineTransform::scale (scale));
    g.setGradientFill (juce::ColourGradient (background, 0, 0, juce::Colour::fromRGB (18, 0, 34),
                                            static_cast<float> (canvas.getWidth()), static_cast<float> (canvas.getHeight()), false));
    g.fillAll();
    if (g.clipRegionIntersects ({ 0, 0, canvas.getWidth(), 56 })) paintHeader (g);
    if (! g.clipRegionIntersects ({ 0, dialTop, editorWidth, advancedHeight - dialTop })) return;
    g.setColour (faceplate);
    g.fillRect (0, dialTop, editorWidth, dialHeight);
    g.setColour (hairline);
    g.drawHorizontalLine (dialTop, 0, editorWidth);
    g.drawHorizontalLine (dialTop + dialHeight - 1, 0, editorWidth);
    if (owner.isAdvancedView())
    {
        g.drawVerticalLine (320, dialTop + 12, dialTop + 36);
        g.drawVerticalLine (320, dialTop + 88, dialTop + (showingSpectral ? 113 : dialHeight - 12));
        g.setColour (border);
        if (hasFooter()) g.drawHorizontalLine (simpleHeight - 6, 16, 624);
    }
    else g.drawVerticalLine (320, dialTop + 12, dialTop + dialHeight - 12);
}

void DeReverbEditor::paintHeader (juce::Graphics& g)
{
    g.setColour (juce::Colours::black.withAlpha (0.16f));
    g.fillRect (canvas.getLocalBounds().removeFromTop (56));
    g.setColour (border); g.drawHorizontalLine (55, 0, static_cast<float> (canvas.getWidth()));
#if DEREVERB_LOCAL_MODEL_SET
    if (modelNotice.isVisible())
    {
        g.setColour (adviceColour);
        juce::Path triangle;
        triangle.addTriangle (26.0f, 17.0f, 36.0f, 36.0f, 16.0f, 36.0f);
        g.strokePath (triangle, juce::PathStrokeType (1.6f, juce::PathStrokeType::curved));
        g.fillRoundedRectangle (25.0f, 23.0f, 2.0f, 6.0f, 1.0f);
        g.fillEllipse (24.9f, 31.0f, 2.2f, 2.2f);
    }
    else
#endif
    if (! warningText.isVisible() && (globalBypass.getToggleState() || delta.getToggleState()))
    {
        const auto bypass = globalBypass.getToggleState();
        g.setColour (amber);
        g.setFont (juce::FontOptions { 16.0f, juce::Font::bold });
        g.drawText (bypass ? "BYPASSED" : "DELTA MONITOR", 18, 7, 240, 21, juce::Justification::centredLeft);
        g.setColour (secondary);
        g.setFont (juce::FontOptions { 13.0f });
        g.drawText (bypass ? "Delay-matched original" : "Original minus processed",
                    18, 28, 175, 19, juce::Justification::centredLeft);
    }
    else if (! warningText.isVisible())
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
}

void DeReverbEditor::layoutSettings (int right)
{
    // Spend the available height on whitespace. Only the compact GPU
    // layout needs the tightest spacing when Diagnostics is expanded.
    const bool compact = ! owner.isAdvancedView() && (gpuEnable.isVisible() || saveRam.isVisible());
    const int rowGap = showDiagnostics ? (compact ? 4 : 8) : 12;
    const int sectionGap = rowGap + rowGap / 2;
    const int verticalPadding = 8 + rowGap;
    constexpr int panelPadding = 14;
    constexpr int settingWidth = 146;
    const int settingStep = controlHeight + rowGap;
    constexpr int contentWidth = settingWidth * 2 + controlGap;
    constexpr int panelWidth = panelPadding * 2 + contentWidth;
    constexpr int labelWidth = 120;
    constexpr int fieldX = panelPadding + labelWidth + controlGap;
    constexpr int fieldWidth = contentWidth - labelWidth - controlGap;
    int settingY = verticalPadding;
#if DEREVERB_FASTENHANCER_PROTOTYPE
    cpuRuntimeLabel.setBounds (panelPadding, settingY, labelWidth, controlHeight);
    runtimeSelector.setBounds (fieldX, settingY, fieldWidth, controlHeight);
    settingY += settingStep;
    cpuThreadsLabel.setBounds (panelPadding, settingY, labelWidth, controlHeight);
    threadSelector.setBounds (fieldX, settingY, fieldWidth, controlHeight);
    settingY += settingStep;
#endif
    if (saveRam.isVisible() || gpuEnable.isVisible())
    {
        saveRam.setBounds (panelPadding, settingY, settingWidth, controlHeight);
        gpuEnable.setBounds (panelPadding + settingWidth + controlGap, settingY, settingWidth, controlHeight);
        settingY += settingStep;
    }
    scaleLabel.setBounds (panelPadding, settingY, labelWidth, 30);
    zoom.setBounds (fieldX, settingY, fieldWidth, 30);
    settingY = zoom.getBottom() + sectionGap;
    saveSettings.setBounds (panelPadding, settingY, contentWidth, controlHeight);
    settingsHint.setBounds (panelPadding, saveSettings.getBottom() + rowGap / 2, contentWidth, 18);
    settingY = settingsHint.getBottom() + rowGap;
    diagnosticsLink.setBounds (panelPadding, settingY, showDiagnostics ? 118 : contentWidth, 28);
    clearCounts.setBounds (panelPadding + 122, settingY, contentWidth - 122, 28);
    settingY = diagnosticsLink.getBottom() + rowGap;
    const int secondColumn = panelPadding + settingWidth + controlGap;
    asyncMode.setBounds (panelPadding, settingY, settingWidth, controlHeight);
    safeMode.setBounds (secondColumn, settingY, settingWidth, controlHeight);
    debugEnable.setBounds (panelPadding, settingY + settingStep, settingWidth, controlHeight);
    showDebugLog.setBounds (secondColumn, debugEnable.getY(), settingWidth, controlHeight);
    if (showDiagnostics) settingY = debugEnable.getBottom() + sectionGap;
    auto panelHeight = settingY + verticalPadding;
#if DEREVERB_LOCAL_MODEL_SET
    licensesLink.changeWidthToFitText();
    licenseHint.setBounds (panelPadding, settingY, contentWidth - licensesLink.getWidth() - controlGap, 22);
    licensesLink.setBounds (panelWidth - panelPadding - licensesLink.getWidth(), licenseHint.getY(), licensesLink.getWidth(), 22);
    panelHeight = licensesLink.getBottom() + verticalPadding;
    if (licensePanel)
        licensePanel->setBounds (margin, 60, editorWidth - 2 * margin, canvas.getHeight() - 70);
#endif
    settingsPanel->setBounds (right - panelWidth, 58, panelWidth, panelHeight);
}

void DeReverbEditor::resized()
{
    // Keep the headings centred on the gain fields with room at each card edge.
    cleanLabel.setBounds (23, dialTop + 11, 132, 23);
    reverbLabel.setBounds (485, dialTop + 11, 132, 23);
    clean.setBounds (28, dialTop + 6, 244, 112);
    reverb.setBounds (368, dialTop + 6, 244, 112);
    cleanMeter->setBounds (34, dialTop + 121, 238, 30);
    reverbMeter->setBounds (368, dialTop + 121, 238, 30);
    cleanMute.setBounds (32, dialTop + 80, 114, 32);
    reverbMute.setBounds (494, dialTop + 80, 114, 32);
    neuralLiveBypass.setBounds (276, dialTop + 46, 88, controlHeight);
    spectralLiveBypass.setBounds (neuralLiveBypass.getBounds());
    routeStatus.setBounds (244, 62, 303, 32);
    undoButton.setBounds (201, 12, 32, 32);
    redoButton.setBounds (235, 12, 32, 32);
    warningLamp.setBounds (16, 17, 18, 22);
    warningText.setBounds (38, 8, 162, 40);
#if DEREVERB_LOCAL_MODEL_SET
    modelNoticeTitle.setBounds (43, 8, 157, 19);
    modelNotice.setBounds (43, 28, 157, 18);
#endif
    const auto right = editorWidth - margin;
    const auto modelY = simpleHeight - margin - controlHeight;
    const auto toolsY = advancedHeight - margin - controlHeight;
    model.setBounds (margin, modelY, 180, controlHeight);
    swapQuality.setBounds (204, modelY, 72, controlHeight);
    advancedSettings.setBounds (right - 104, modelY, 104, controlHeight);
    bandsButton.setBounds (412, modelY, 100, controlHeight);
    neuralBypass.setBounds (16, 64, 32, controlHeight);
    neuralTab.setBounds (54, 64, 256, controlHeight);
    spectralBypass.setBounds (330, 64, 32, controlHeight);
    spectralTab.setBounds (368, 64, 256, controlHeight);
    autoLearn.setBounds (16, toolsY, 106, controlHeight);
    roomQuality.setBounds (130, toolsY, 106, controlHeight);
    resetMemory.setBounds (510, toolsY, 114, controlHeight);
    if (owner.isAdvancedView()) roomStatus.setBounds (254, toolsY, 192, controlHeight);
    else roomStatus.setBounds (390, modelY, 126, controlHeight);
    const int extra = owner.isAdvancedView() ? 0 : 36;
    if (historyPanel) historyPanel->setBounds (margin, historyTop - extra, editorWidth - 2 * margin, historySpace - 8 + extra);
    if (bandsPanel) bandsPanel->setBounds (editorWidth, 0, bandsWidth, canvas.getHeight());

    spectralStrengthLabel.setBounds (cleanLabel.getBounds().withSizeKeepingCentre (144, 23).translated (0, 19));
    spectralStrength.setBounds (clean.getBounds());
    spectralTailTimeLabel.setBounds (reverbLabel.getBounds().withSizeKeepingCentre (144, 23).translated (0, 19));
    spectralTailTime.setBounds (reverb.getBounds());
    routingLabel.setBounds (16, toolsY, 68, 32);
    spectralAfter.setBounds (88, toolsY, 152, controlHeight);
    flow.setBounds (16, showingSpectral ? dialTop + 118 : toolsY, 608, 32);
    presetLabel.setBounds (285, toolsY, 60, 32);
    presetSelector.setBounds (348, toolsY, 174, 32);
    savePresetButton.setBounds (530, toolsY, 94, 32);

    layoutSettings (right);
    layoutModelInfo();

    constexpr int cellWidth = controlHeight + controlGap;
    int edge = right + controlGap / 2;
    for (auto* button : { &settingsButton, &globalBypass, static_cast<juce::TextButton*> (&delta) })
    {
        edge -= cellWidth;
        button->setBounds (edge, headerButtonTop, cellWidth, controlHeight + captionHeight);
    }
}
